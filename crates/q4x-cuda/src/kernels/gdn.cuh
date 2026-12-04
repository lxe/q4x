// Qwen4-35B-A3B Gated DeltaNet (GDN) with FP16 Recurrent State (`S[32, 128, 128]`).
//
// Exact forward equations (verified against qwen4exp.cpp & exllamav3/modules/gated_delta_net.py):
//   nk = 16, nv = 32, hd = 128, conv_ch = (2*nk + nv)*hd = 8192, conv_k = 4, hist_len = 3.
//   Projections (computed via Q8_0/BF16 GEMV or cuBLAS):
//     qkv = in_proj_qkv(x)  [T, 8192]  (Q: 0..2048, K: 2048..4096, V: 4096..8192)
//     z   = in_proj_z(x)    [T, 4096]
//     a   = in_proj_a(x)    [T, 32]
//     b   = in_proj_b(x)    [T, 32]
//   1. Causal depthwise conv1d (k=4, d=1) on qkv + silu, updating conv_hist[3, 8192]
//      (optionally snapshotting per-token conv_hist for speculative rollback).
//   2. L2-norm per 128-dim head on Q (16 heads) and K (16 heads); scale Q by 1/sqrt(128).
//   3. Decay & beta (per value head hv in 0..32, key head kh = hv / 2):
//        g    = exp(-exp(A_log[hv]) * softplus(a[t, hv] + dt_bias[hv]))   (double-precision exp)
//        beta = sigmoid(b[t, hv])
//   4. Delta-rule recurrence in FP32 registers, persistent state stored in FP16 (`__half`):
//        S *= g
//        kv_mem[dv] = sum_{dk=0..127} S[dk, dv] * k[dk]
//        delta[dv]  = (v[dv] - kv_mem[dv]) * beta
//        S[dk, dv] += k[dk] * delta[dv]
//        o[dv]      = sum_{dk=0..127} S[dk, dv] * q[dk]
//      State S is loaded ONCE from FP16 into registers across all T tokens (M=1..16 or prefill chunk),
//      then stored ONCE back to FP16 — keeping S completely in-register across multi-token steps!
//      When `snap_S != nullptr` (speculative verify), writes FP16 state after each token t < T.
//   5. Gated RMSNorm (output_gate_type = "sigmoid", constant_bias = 0.0):
//        y[t, hv, d] = rms_norm(o[t, hv, :], eps) * norm_w[d] * sigmoid(z[t, hv, d])
//   6. out = out_proj(y) [T, 2048].
#pragma once

#include "common.cuh"

constexpr int GDN_NK = 16;
constexpr int GDN_NV = 32;
constexpr int GDN_HD = 128;
constexpr int GDN_CONV_CH = (2 * GDN_NK + GDN_NV) * GDN_HD; // 8192
constexpr int GDN_CONV_K = 4;
constexpr int GDN_CONV_HIST = GDN_CONV_K - 1; // 3

// Step 1: Causal depthwise conv1d (k=4) + silu on qkv [T, 8192], updating conv_hist [3, 8192]
// (and optional per-token conv_hsnap [T, 3, 8192] for speculative rollback).
// Note: conv_w is [8192, 4] BF16 (from HF [8192, 1, 4]).
// grid (ceil(8192 / 256)), block 256
extern "C" __global__ void gdn_conv1d_silu(
    const float* __restrict__ qkv_in,       // [T, 8192] f32
    const uint16_t* __restrict__ conv_w,    // [8192, 4] bf16
    float* __restrict__ conv_hist,          // [3, 8192] f32 (in/out)
    float* __restrict__ qkv_out,            // [T, 8192] f32
    float* __restrict__ conv_hsnap,         // [T, 3, 8192] f32 or nullptr
    int T
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= GDN_CONV_CH) return;

    const float w0 = bf16_to_f32(conv_w[(size_t)ch * 4 + 0]);
    const float w1 = bf16_to_f32(conv_w[(size_t)ch * 4 + 1]);
    const float w2 = bf16_to_f32(conv_w[(size_t)ch * 4 + 2]);
    const float w3 = bf16_to_f32(conv_w[(size_t)ch * 4 + 3]);

    float h0 = conv_hist[0 * GDN_CONV_CH + ch];
    float h1 = conv_hist[1 * GDN_CONV_CH + ch];
    float h2 = conv_hist[2 * GDN_CONV_CH + ch];

    for (int t = 0; t < T; ++t) {
        const float x = qkv_in[(size_t)t * GDN_CONV_CH + ch];
        const float sum = fmaf(w3, x, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
        qkv_out[(size_t)t * GDN_CONV_CH + ch] = siluf(sum);
        // Shift ring history forward by 1 token
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (conv_hsnap) {
            float* sn = conv_hsnap + (size_t)t * 3 * GDN_CONV_CH;
            sn[0 * GDN_CONV_CH + ch] = h0;
            sn[1 * GDN_CONV_CH + ch] = h1;
            sn[2 * GDN_CONV_CH + ch] = h2;
        }
    }

    conv_hist[0 * GDN_CONV_CH + ch] = h0;
    conv_hist[1 * GDN_CONV_CH + ch] = h1;
    conv_hist[2 * GDN_CONV_CH + ch] = h2;
}

// Fused Step 1+2: Causal depthwise conv1d (k=4) + silu + per-head L2-norm on Q (heads 0..15, scaled 1/sqrt(128))
// and K (heads 16..31), writing final `qkv_out[T, 8192]` ONCE (eliminates `gdn_l2norm_qk` launch + 4096*T HBM round-trip!).
// grid (64 = 8192 / 128), block 128
extern "C" __global__ void __launch_bounds__(128) gdn_conv1d_silu_l2norm(
    const float* __restrict__ qkv_in,       // [T, 8192] f32
    const uint16_t* __restrict__ conv_w,    // [8192, 4] bf16
    float* __restrict__ conv_hist,          // [3, 8192] f32 (in/out)
    float* __restrict__ qkv_out,            // [T, 8192] f32
    float* __restrict__ conv_hsnap,         // [T, 3, 8192] f32 or nullptr
    int T,
    float eps
) {
    __shared__ float sh[2][4];
    const int h = blockIdx.x;    // 0..15 = Q, 16..31 = K, 32..63 = V
    const int d = threadIdx.x;   // 0..127
    const int ch = h * GDN_HD + d;

    const float w0 = bf16_to_f32(conv_w[(size_t)ch * 4 + 0]);
    const float w1 = bf16_to_f32(conv_w[(size_t)ch * 4 + 1]);
    const float w2 = bf16_to_f32(conv_w[(size_t)ch * 4 + 2]);
    const float w3 = bf16_to_f32(conv_w[(size_t)ch * 4 + 3]);

    float h0 = conv_hist[0 * GDN_CONV_CH + ch];
    float h1 = conv_hist[1 * GDN_CONV_CH + ch];
    float h2 = conv_hist[2 * GDN_CONV_CH + ch];

    const bool is_qk = (h < 2 * GDN_NK);
    const bool is_q = (h < GDN_NK);
    const float q_scale = rsqrtf((float)GDN_HD);

    for (int t = 0; t < T; ++t) {
        const float x = qkv_in[(size_t)t * GDN_CONV_CH + ch];
        const float sum = fmaf(w3, x, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
        float v = siluf(sum);
        if (is_qk) {
            const int b = t & 1;
            float ss = warp_sum(v * v);
            if ((d & 31) == 0) sh[b][d >> 5] = ss;
            __syncthreads();
            float scale = rsqrtf(sh[b][0] + sh[b][1] + sh[b][2] + sh[b][3] + eps);
            if (is_q) scale *= q_scale;
            v *= scale;
        }
        qkv_out[(size_t)t * GDN_CONV_CH + ch] = v;
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (conv_hsnap && t + 1 < T) {
            float* sn = conv_hsnap + (size_t)t * 3 * GDN_CONV_CH;
            sn[0 * GDN_CONV_CH + ch] = h0;
            sn[1 * GDN_CONV_CH + ch] = h1;
            sn[2 * GDN_CONV_CH + ch] = h2;
        }
    }

    conv_hist[0 * GDN_CONV_CH + ch] = h0;
    conv_hist[1 * GDN_CONV_CH + ch] = h1;
    conv_hist[2 * GDN_CONV_CH + ch] = h2;
}

// Step 2: Per-head L2-norm on Q (16 heads) and K (16 heads) in qkv_conv [T, 8192],
// scaling Q by 1/sqrt(128). Done in-place on qkv_conv.
// grid (T, 2 * GDN_NK = 32), block 128
extern "C" __global__ void gdn_l2norm_qk(
    float* __restrict__ qkv_conv, // [T, 8192] f32
    float eps
) {
    __shared__ float sh[4];
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..15 = Q, 16..31 = K
    const int d = threadIdx.x; // 0..127
    float* p = qkv_conv + (size_t)t * GDN_CONV_CH + h * GDN_HD;
    const float v = p[d];
    float ss = warp_sum(v * v);
    if ((d & 31) == 0) sh[d >> 5] = ss;
    __syncthreads();
    const float tot = sh[0] + sh[1] + sh[2] + sh[3];
    float scale = rsqrtf(tot + eps);
    if (h < GDN_NK) {
        scale *= rsqrtf((float)GDN_HD); // q_scale = 1 / sqrt(128)
    }
    p[d] = v * scale;
}

// Step 3 & 4: FP16-state Gated DeltaNet Recurrence (`T >= 1` tokens in a single launch!).
//
// Parallelism: 4 blocks per value head (`GDN_NV * 4 = 128` blocks total on 82 SMs!).
// Each block owns 32 value columns (`col = 0..31`) and uses 128 threads:
//   `col = tid >> 2` (0..31), `part = tid & 3` (0..3 -> key rows `[part*32 .. part*32+31]`).
// Every thread holds its 32 state elements `s[0..31]` in FP32 registers across ALL `T` tokens!
// Reductions over the 4 parts of each column take only 2 warp shuffles (`xor 1`, `xor 2`) — ZERO smem!
//
// State layout: `S[hv][dk][dv]` stored as `__half` (`[32, 128, 128]`), 1 MB per layer.
// When `snap_S != nullptr` (speculative verify, `T <= Q4X_MAXT`), writes FP16 state after each
// token `t` to `snap_S[t][32][128][128]`.
//
// grid (GDN_NV * 4 = 128), block 128
extern "C" __global__ void __launch_bounds__(128) gdn_recurrent_f16(
    const float* __restrict__ qkv_conv,   // [T, 8192] f32 (Q L2-normed+scaled, K L2-normed, V)
    const float* __restrict__ a_proj,     // [T, 32] f32
    const float* __restrict__ b_proj,     // [T, 32] f32
    const uint16_t* __restrict__ A_log,   // [32] bf16
    const uint16_t* __restrict__ dt_bias, // [32] bf16
    __half* __restrict__ S,               // [32, 128, 128] f16 (in/out)
    float* __restrict__ o_out,            // [T, 4096] f32
    __half* __restrict__ snap_S,          // [T, 32, 128, 128] f16 or nullptr
    int T
) {
    const int hv = blockIdx.x >> 2;          // 0..31
    const int q_blk = blockIdx.x & 3;        // 0..3
    const int kh = hv >> 1;                  // 0..15 (repeat_interleave 2)
    const int tid = threadIdx.x;             // 0..127
    const int part = tid >> 5;               // 0..3 (warp id -> 32 key rows!)
    const int col_local = tid & 31;          // 0..31 (lane id -> 32 consecutive dv cols = 100% coalesced!)
    const int dv = q_blk * 32 + col_local;   // 0..127
    const int dk0 = part * 32;               // 0, 32, 64, 96

    __shared__ float q_sh[GDN_HD];
    __shared__ float k_sh[GDN_HD];
    __shared__ float v_sh[32];
    __shared__ float red_sh_k[4][32];
    __shared__ float red_sh_o[4][32];
    __shared__ float gb_sh[2];

    // Hoist FP64 transcendentals to tid==0 (128x fewer FP64 ops on SM86 1/64-rate FP64 pipes!)
    double neg_exp_a = 0.0;
    float dtb = 0.0f;
    if (tid == 0) {
        neg_exp_a = -exp((double)bf16_to_f32(A_log[hv]));
        dtb = bf16_to_f32(dt_bias[hv]);
    }

    // Coalesced 64-byte warp loads of 32 state rows of columns `q_blk*32..+32` from FP16 into FP32 regs!
    __half* S_hv = S + (size_t)hv * GDN_HD * GDN_HD;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        s[r] = __half2float(S_hv[(dk0 + r) * GDN_HD + dv]);
    }

    for (int t = 0; t < T; ++t) {
        const float* qkv_t = qkv_conv + (size_t)t * GDN_CONV_CH;
        // Cooperative load of q[kh, 0..127], k[kh, 0..127], and v[hv, q_blk*32..+32]
        q_sh[tid] = qkv_t[kh * GDN_HD + tid];
        k_sh[tid] = qkv_t[(GDN_NK + kh) * GDN_HD + tid];
        if (tid < 32) {
            v_sh[tid] = qkv_t[(2 * GDN_NK + hv) * GDN_HD + q_blk * 32 + tid];
        }
        if (tid == 0) {
            const float ax = a_proj[(size_t)t * GDN_NV + hv] + dtb;
            const double sp = (ax > 20.0f) ? (double)ax : log1p(exp((double)ax));
            gb_sh[0] = (float)exp(neg_exp_a * sp);
            gb_sh[1] = sigmoidf(b_proj[(size_t)t * GDN_NV + hv]);
        }
        __syncthreads();

        const float g = gb_sh[0];
        const float beta = gb_sh[1];

        // 1. Decay S and compute kv_mem[dv] = sum_dk S[dk, dv] * k[dk]
        float kv_part = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            s[r] *= g;
            kv_part = fmaf(s[r], k_sh[dk0 + r], kv_part);
        }
        red_sh_k[part][col_local] = kv_part;
        __syncthreads();
        const float kv_mem = red_sh_k[0][col_local] + red_sh_k[1][col_local]
                           + red_sh_k[2][col_local] + red_sh_k[3][col_local];

        const float delta = (v_sh[col_local] - kv_mem) * beta;

        // 2. Rank-1 state update + output projection o[dv] = sum_dk S[dk, dv] * q[dk]
        float o_part = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            s[r] = fmaf(k_sh[dk0 + r], delta, s[r]);
            o_part = fmaf(s[r], q_sh[dk0 + r], o_part);
        }
        red_sh_o[part][col_local] = o_part;
        __syncthreads();

        if (part == 0) {
            const float o_tot = red_sh_o[0][col_local] + red_sh_o[1][col_local]
                              + red_sh_o[2][col_local] + red_sh_o[3][col_local];
            o_out[(size_t)t * (GDN_NV * GDN_HD) + hv * GDN_HD + dv] = o_tot;
        }

        // Snapshot only t < T - 1 (when all T tokens are accepted, final S is already kept!)
        if (snap_S && t + 1 < T) {
            __half* dst_sn = snap_S + ((size_t)t * GDN_NV + hv) * GDN_HD * GDN_HD;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                dst_sn[(dk0 + r) * GDN_HD + dv] = __float2half_rn(s[r]);
            }
        }
        if (t + 1 < T) __syncthreads();
    }

    // Coalesced 64-byte warp stores of updated FP16 state ONCE!
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        S_hv[(dk0 + r) * GDN_HD + dv] = __float2half_rn(s[r]);
    }
}

// High-throughput Prefill Gated DeltaNet Key-Head Grouped Kernel (`T >= 16`, `snap_S == nullptr`)!
//   Inspired by Strata's `gdn_keyhead`:
//   - Groups BOTH V-heads (`hv0 = 2*kh`, `hv1 = 2*kh + 1`) sharing K-head `kh` in ONE CTA -> 2x less Q/K traffic!
//   - 16 K-heads x 8 col-blocks (16 cols each) = 128 CTAs saturating all 82 SMs (4 CTAs/SM, ~20 KB smem)!
//   - Double-buffered `cp.async.ca.shared.global` (16B vectorized) prefetch of `GDN_TB = 8` tokens!
//   - 8 k-parts (16 rows/thread) x 2 V-heads = 32 state regs/thread (zero register spill!), warp-shuffle
//     pair reduction (`xor 16`) + 4-warp smem combine + 4-way split FMA chains -> ONLY 2 `__syncthreads()`/token!
//
// grid (GDN_NK * 8 = 128), block 128
extern "C" __global__ void __launch_bounds__(128, 4) gdn_keyhead_f16(
    const float* __restrict__ qkv_conv,   // [T, 8192] f32
    const float* __restrict__ a_proj,     // [T, 32] f32
    const float* __restrict__ b_proj,     // [T, 32] f32
    const uint16_t* __restrict__ A_log,   // [32] bf16
    const uint16_t* __restrict__ dt_bias, // [32] bf16
    __half* __restrict__ S,               // [32, 128, 128] f16 (in/out)
    float* __restrict__ o_out,            // [T, 4096] f32
    int T
) {
    constexpr int GDN_TB = 8;
    const int kh = blockIdx.x >> 3;          // 0..15
    const int col_blk = blockIdx.x & 7;      // 0..7
    const int hv0 = kh * 2;
    const int hv1 = kh * 2 + 1;
    const int dv0 = col_blk * 16;            // 0, 16, ..., 112

    const int tid = threadIdx.x;             // 0..127
    const int warp = tid >> 5;               // 0..3
    const int lane = tid & 31;               // 0..31
    const int part = tid >> 4;               // 0..7 (8 k-parts of 16 rows each)
    const int col_local = tid & 15;          // 0..15
    const int dv = dv0 + col_local;          // 0..127
    const int dk0 = part * 16;               // 0, 16, ..., 112

    __shared__ __align__(16) float q_buf[2][GDN_TB][GDN_HD]; // 8 KB
    __shared__ __align__(16) float k_buf[2][GDN_TB][GDN_HD]; // 8 KB
    __shared__ __align__(16) float v0_buf[2][GDN_TB][16];    // 1 KB
    __shared__ __align__(16) float v1_buf[2][GDN_TB][16];    // 1 KB
    __shared__ float g_buf[2][GDN_TB][2];                    // 128 B
    __shared__ float b_buf[2][GDN_TB][2];                    // 128 B
    __shared__ float red_k0[2][4][16];                       // 512 B
    __shared__ float red_k1[2][4][16];                       // 512 B
    __shared__ float red_o0[2][4][16];                       // 512 B
    __shared__ float red_o1[2][4][16];                       // 512 B

    double neg_exp_a0 = 0.0, neg_exp_a1 = 0.0;
    float dtb0 = 0.0f, dtb1 = 0.0f;
    if (tid >= 64 && tid < 80) {
        neg_exp_a0 = -exp((double)bf16_to_f32(A_log[hv0]));
        neg_exp_a1 = -exp((double)bf16_to_f32(A_log[hv1]));
        dtb0 = bf16_to_f32(dt_bias[hv0]);
        dtb1 = bf16_to_f32(dt_bias[hv1]);
    }

    // Load both V-heads' 16x16 state slices ONCE from FP16 into FP32 registers (32 regs/thread!)
    __half* S_hv0 = S + (size_t)hv0 * GDN_HD * GDN_HD;
    __half* S_hv1 = S + (size_t)hv1 * GDN_HD * GDN_HD;
    float s0[16], s1[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        s0[r] = __half2float(S_hv0[(dk0 + r) * GDN_HD + dv]);
        s1[r] = __half2float(S_hv1[(dk0 + r) * GDN_HD + dv]);
    }

    auto prefetch_block = [&](int t_base, int stage) {
        // 256 float4s for Q[8][128] and 256 float4s for K[8][128] (2 cp.async/thread each)
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = it * 128 + tid;
            const int bt = idx >> 5;
            const int c4 = (idx & 31) << 2;
            const int t = t_base + bt;
            if (t < T) {
                const float* qkv_t = qkv_conv + (size_t)t * GDN_CONV_CH;
                const uint32_t q_dst = __cvta_generic_to_shared(&q_buf[stage][bt][c4]);
                const uint32_t k_dst = __cvta_generic_to_shared(&k_buf[stage][bt][c4]);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                             : : "r"(q_dst), "l"(qkv_t + kh * GDN_HD + c4));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                             : : "r"(k_dst), "l"(qkv_t + (GDN_NK + kh) * GDN_HD + c4));
            }
        }
        // 32 float4s for V0[8][16] (tid 0..31) and 32 float4s for V1[8][16] (tid 32..63)
        if (tid < 32) {
            const int bt = tid >> 2;
            const int c4 = (tid & 3) << 2;
            const int t = t_base + bt;
            if (t < T) {
                const float* src = qkv_conv + (size_t)t * GDN_CONV_CH + (2 * GDN_NK + hv0) * GDN_HD + dv0 + c4;
                const uint32_t dst = __cvta_generic_to_shared(&v0_buf[stage][bt][c4]);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(dst), "l"(src));
            }
        } else if (tid < 64) {
            const int idx = tid - 32;
            const int bt = idx >> 2;
            const int c4 = (idx & 3) << 2;
            const int t = t_base + bt;
            if (t < T) {
                const float* src = qkv_conv + (size_t)t * GDN_CONV_CH + (2 * GDN_NK + hv1) * GDN_HD + dv0 + c4;
                const uint32_t dst = __cvta_generic_to_shared(&v1_buf[stage][bt][c4]);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(dst), "l"(src));
            }
        } else if (tid < 80) {
            // 16 threads compute all 8 x 2 exact FP64 decay + beta scalars in parallel!
            const int idx = tid - 64;
            const int bt = idx >> 1;
            const int vi = idx & 1;
            const int t = t_base + bt;
            if (t < T) {
                const int hv = vi ? hv1 : hv0;
                const double neg_ea = vi ? neg_exp_a1 : neg_exp_a0;
                const float dtb = vi ? dtb1 : dtb0;
                const float ax = a_proj[(size_t)t * GDN_NV + hv] + dtb;
                const double sp = (ax > 20.0f) ? (double)ax : log1p(exp((double)ax));
                g_buf[stage][bt][vi] = (float)exp(neg_ea * sp);
                b_buf[stage][bt][vi] = sigmoidf(b_proj[(size_t)t * GDN_NV + hv]);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (T <= 0) return;
    prefetch_block(0, 0);

    int step_idx = 0;
    for (int t_base = 0, blk = 0; t_base < T; t_base += GDN_TB, ++blk) {
        const int cur = blk & 1;
        const int nxt = cur ^ 1;
        const int tb_rem = min(GDN_TB, T - t_base);
        if (t_base + GDN_TB < T) {
            prefetch_block(t_base + GDN_TB, nxt);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        for (int bt = 0; bt < tb_rem; ++bt, ++step_idx) {
            const int p = step_idx & 1;
            const float g0 = g_buf[cur][bt][0];
            const float g1 = g_buf[cur][bt][1];
            const float4* kp4 = reinterpret_cast<const float4*>(&k_buf[cur][bt][dk0]);

            // 1. Decay S0 & S1 + 4-way split FMA dot with shared k[dk0..dk0+15]
            float kv0_0 = 0.0f, kv0_1 = 0.0f, kv0_2 = 0.0f, kv0_3 = 0.0f;
            float kv1_0 = 0.0f, kv1_1 = 0.0f, kv1_2 = 0.0f, kv1_3 = 0.0f;
#pragma unroll
            for (int r4 = 0; r4 < 4; ++r4) {
                const float4 kv = kp4[r4];
                const int r = r4 << 2;
                s0[r + 0] *= g0; s0[r + 1] *= g0; s0[r + 2] *= g0; s0[r + 3] *= g0;
                s1[r + 0] *= g1; s1[r + 1] *= g1; s1[r + 2] *= g1; s1[r + 3] *= g1;
                kv0_0 = fmaf(s0[r + 0], kv.x, kv0_0);
                kv0_1 = fmaf(s0[r + 1], kv.y, kv0_1);
                kv0_2 = fmaf(s0[r + 2], kv.z, kv0_2);
                kv0_3 = fmaf(s0[r + 3], kv.w, kv0_3);
                kv1_0 = fmaf(s1[r + 0], kv.x, kv1_0);
                kv1_1 = fmaf(s1[r + 1], kv.y, kv1_1);
                kv1_2 = fmaf(s1[r + 2], kv.z, kv1_2);
                kv1_3 = fmaf(s1[r + 3], kv.w, kv1_3);
            }
            float kv0 = (kv0_0 + kv0_1) + (kv0_2 + kv0_3);
            float kv1 = (kv1_0 + kv1_1) + (kv1_2 + kv1_3);
            kv0 += __shfl_xor_sync(0xffffffffu, kv0, 16);
            kv1 += __shfl_xor_sync(0xffffffffu, kv1, 16);
            if (lane < 16) {
                red_k0[p][warp][col_local] = kv0;
                red_k1[p][warp][col_local] = kv1;
            }
            __syncthreads(); // Barrier #1

            const float kv_mem0 = (red_k0[p][0][col_local] + red_k0[p][1][col_local])
                                + (red_k0[p][2][col_local] + red_k0[p][3][col_local]);
            const float kv_mem1 = (red_k1[p][0][col_local] + red_k1[p][1][col_local])
                                + (red_k1[p][2][col_local] + red_k1[p][3][col_local]);
            const float delta0 = (v0_buf[cur][bt][col_local] - kv_mem0) * b_buf[cur][bt][0];
            const float delta1 = (v1_buf[cur][bt][col_local] - kv_mem1) * b_buf[cur][bt][1];

            // 2. Rank-1 state update + 4-way split FMA output dot with shared q[dk0..dk0+15]
            const float4* qp4 = reinterpret_cast<const float4*>(&q_buf[cur][bt][dk0]);
            float o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
            float o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;
#pragma unroll
            for (int r4 = 0; r4 < 4; ++r4) {
                const float4 kv = kp4[r4];
                const float4 qv = qp4[r4];
                const int r = r4 << 2;
                s0[r + 0] = fmaf(kv.x, delta0, s0[r + 0]);
                s0[r + 1] = fmaf(kv.y, delta0, s0[r + 1]);
                s0[r + 2] = fmaf(kv.z, delta0, s0[r + 2]);
                s0[r + 3] = fmaf(kv.w, delta0, s0[r + 3]);
                s1[r + 0] = fmaf(kv.x, delta1, s1[r + 0]);
                s1[r + 1] = fmaf(kv.y, delta1, s1[r + 1]);
                s1[r + 2] = fmaf(kv.z, delta1, s1[r + 2]);
                s1[r + 3] = fmaf(kv.w, delta1, s1[r + 3]);
                o0_0 = fmaf(s0[r + 0], qv.x, o0_0);
                o0_1 = fmaf(s0[r + 1], qv.y, o0_1);
                o0_2 = fmaf(s0[r + 2], qv.z, o0_2);
                o0_3 = fmaf(s0[r + 3], qv.w, o0_3);
                o1_0 = fmaf(s1[r + 0], qv.x, o1_0);
                o1_1 = fmaf(s1[r + 1], qv.y, o1_1);
                o1_2 = fmaf(s1[r + 2], qv.z, o1_2);
                o1_3 = fmaf(s1[r + 3], qv.w, o1_3);
            }
            float oo0 = (o0_0 + o0_1) + (o0_2 + o0_3);
            float oo1 = (o1_0 + o1_1) + (o1_2 + o1_3);
            oo0 += __shfl_xor_sync(0xffffffffu, oo0, 16);
            oo1 += __shfl_xor_sync(0xffffffffu, oo1, 16);
            if (lane < 16) {
                red_o0[p][warp][col_local] = oo0;
                red_o1[p][warp][col_local] = oo1;
            }
            __syncthreads(); // Barrier #2

            // Warp 0 writes both V-heads' 16 outputs (16 threads each = coalesced 64B writes!)
            if (warp == 0) {
                const int t = t_base + bt;
                const size_t base = (size_t)t * (GDN_NV * GDN_HD);
                if (lane < 16) {
                    const float tot = (red_o0[p][0][col_local] + red_o0[p][1][col_local])
                                    + (red_o0[p][2][col_local] + red_o0[p][3][col_local]);
                    o_out[base + hv0 * GDN_HD + dv] = tot;
                } else {
                    const float tot = (red_o1[p][0][col_local] + red_o1[p][1][col_local])
                                    + (red_o1[p][2][col_local] + red_o1[p][3][col_local]);
                    o_out[base + hv1 * GDN_HD + dv] = tot;
                }
            }
        }
    }

    // Store updated FP16 states ONCE back to HBM!
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        S_hv0[(dk0 + r) * GDN_HD + dv] = __float2half_rn(s0[r]);
        S_hv1[(dk0 + r) * GDN_HD + dv] = __float2half_rn(s1[r]);
    }
}

// Step 5: Gated RMSNorm with `output_gate_type = "sigmoid"` and `constant_bias = 0.0`
//   + Optional In-Place Q8 Activation Quantization (`Q8_INPLACE`, eliminates `quantize_f32_to_q8`
//   launch and `gdn_y` FP32 HBM round-trip before `out_proj`!).
//   y[t, hv, d] = rms_norm(o[t, hv, :], eps) * norm_w[d] * sigmoid(z[t, hv, d])
// grid (T, GDN_NV = 32), block 128
extern "C" __global__ void __launch_bounds__(128) gdn_gated_rmsnorm_sigmoid(
    const float* __restrict__ o_in,      // [T, 4096] f32
    const float* __restrict__ z_in,      // [T, 4096] f32
    const uint16_t* __restrict__ norm_w, // [128] bf16
    float* __restrict__ y_out,           // [T, 4096] f32 (may be nullptr if y_q8 != nullptr)
    int8_t* __restrict__ y_q8,           // [T, 4096] i8 or nullptr
    float* __restrict__ y_d8,            // [T, 128] f32 or nullptr
    float eps
) {
    __shared__ float sh[4];
    const int t = blockIdx.x;
    const int hv = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    const size_t off = (size_t)t * (GDN_NV * GDN_HD) + hv * GDN_HD + d;
    const float ov = o_in[off];
    float ss = warp_sum(ov * ov);
    if ((d & 31) == 0) sh[d >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / (float)GDN_HD + eps);
    const float w = bf16_to_f32(norm_w[d]);
    const float gate = sigmoidf(z_in[off]);
    const float y = ov * inv * w * gate;
    if (y_out) y_out[off] = y;
    if (y_q8) {
        const float amax = warp_max(fabsf(y));
        const float sc = amax * (1.0f / 127.0f);
        const float inv_sc = amax > 0.0f ? __fdividef(127.0f, amax) : 0.0f;
        int q = __float2int_rn(y * inv_sc);
        q = max(-127, min(127, q));
        y_q8[off] = (int8_t)q;
        if ((d & 31) == 0) {
            y_d8[off >> 5] = sc;
        }
    }
}
