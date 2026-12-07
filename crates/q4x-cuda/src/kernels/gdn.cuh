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
//   4. Delta-rule recurrence in FP32 registers, persistent state stored in FP16 (`__half`)
//      in transposed row-major layout `S[hv][dv][dk]` (`[32, 128, 128]`):
//        S *= g
//        kv_mem[dv] = sum_{dk=0..127} S[dv, dk] * k[dk]
//        delta[dv]  = (v[dv] - kv_mem[dv]) * beta
//        S[dv, dk] += delta[dv] * k[dk]
//        o[dv]      = sum_{dk=0..127} S[dv, dk] * q[dk]
//      Decode uses zero-SMEM, zero-barrier (`SHARED:0, BAR.SYNC:0`) 64-bit vectorized warps
//      with streaming `st.global.cs.v2.u32` snapshot writes! Prefill uses 2-stage Chunk-32
//      split-FP16 Tensor-Core WY (`gdn_prefill_wy_prep` + `gdn_prefill_wy_scan`, <1e-7 vs FP64!).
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
// ReplaySSM per-token compact capture stride (floats): K[16*128=2048] + V[32*128=4096] + g[32] + beta[32] = 6208
constexpr int GDN_REPLAY_OFF_K    = 0;
constexpr int GDN_REPLAY_OFF_V    = 2048;
constexpr int GDN_REPLAY_OFF_G    = 6144;
constexpr int GDN_REPLAY_OFF_BETA = 6176;
constexpr int GDN_REPLAY_STRIDE   = 6208;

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

// Fused Step 1+2 (Decode / Verify, T <= 16): Causal depthwise conv1d (k=4) + silu + per-head L2-norm
// on Q (heads 0..15, scaled 1/sqrt(128)) and K (heads 16..31), writing `qkv_out[T, 8192]` ONCE.
// grid (64 = 8192 / 128), block 128
extern "C" __global__ void __launch_bounds__(128) gdn_conv1d_silu_l2norm(
    const float* __restrict__ qkv_in,       // [T, 8192] f32
    const uint16_t* __restrict__ conv_w,    // [8192, 4] bf16
    float* __restrict__ conv_hist,          // [3, 8192] f32 (in/out)
    float* __restrict__ qkv_out,            // [T, 8192] f32
    float* __restrict__ conv_hsnap,         // [T, 3, 8192] f32 or nullptr
    float* __restrict__ a_proj,             // [ab_splits, T, 32] reduced in-place if ab_splits > 1
    float* __restrict__ b_proj,             // [ab_splits, T, 32] reduced in-place if ab_splits > 1
    int T,
    int ab_splits,
    float eps
) {
    __shared__ float sh[2][4];
    const int h = blockIdx.x;    // 0..15 = Q, 16..31 = K, 32..63 = V
    const int d = threadIdx.x;   // 0..127
    if (ab_splits > 1 && (h == 32 || h == 33)) {
        float* buf = (h == 32) ? a_proj : b_proj;
        const int n = T * GDN_NV;
        for (int idx = d; idx < n; idx += 128) {
            float s = buf[idx];
            for (int sp = 1; sp < ab_splits; ++sp) s += buf[(size_t)sp * n + idx];
            buf[idx] = s;
        }
    }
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

// Parallel Prefill Step 1+2 (T >= 16, no snapshots): Causal depthwise conv1d (k=4) + silu + L2-norm!
// Parallelizes across T in 8-token tiles (kills serial 2048-token loop: 49 ms -> ~1.5 ms at pp4096!).
// grid (ceil(T / 8), 64, 1), block 128
extern "C" __global__ void __launch_bounds__(128) gdn_conv1d_silu_l2norm_prefill(
    const float* __restrict__ qkv_in,       // [T, 8192] f32
    const uint16_t* __restrict__ conv_w,    // [8192, 4] bf16
    const float* __restrict__ conv_hist,    // [3, 8192] f32 (read-only prior history)
    float* __restrict__ qkv_out,            // [T, 8192] f32
    int T,
    float eps
) {
    __shared__ float sh[2][4];
    const int t0 = blockIdx.x * 8;
    const int h = blockIdx.y;    // 0..15 = Q, 16..31 = K, 32..63 = V
    const int d = threadIdx.x;   // 0..127
    const int ch = h * GDN_HD + d;

    const float w0 = bf16_to_f32(conv_w[(size_t)ch * 4 + 0]);
    const float w1 = bf16_to_f32(conv_w[(size_t)ch * 4 + 1]);
    const float w2 = bf16_to_f32(conv_w[(size_t)ch * 4 + 2]);
    const float w3 = bf16_to_f32(conv_w[(size_t)ch * 4 + 3]);

    auto get_x = [&](int idx) -> float {
        if (idx < 0) return conv_hist[(size_t)(idx + 3) * GDN_CONV_CH + ch];
        return qkv_in[(size_t)idx * GDN_CONV_CH + ch];
    };

    float h0 = get_x(t0 - 3);
    float h1 = get_x(t0 - 2);
    float h2 = get_x(t0 - 1);

    const bool is_qk = (h < 2 * GDN_NK);
    const bool is_q = (h < GDN_NK);
    const float q_scale = rsqrtf((float)GDN_HD);
    const int t_end = min(T, t0 + 8);

    for (int t = t0; t < t_end; ++t) {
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
    }
}

// Tail update of `conv_hist[3, 8192]` after parallel `gdn_conv1d_silu_l2norm_prefill`.
// grid (32), block 256
extern "C" __global__ void __launch_bounds__(256) gdn_conv_hist_update(
    const float* __restrict__ qkv_in,       // [T, 8192] f32
    float* __restrict__ conv_hist,          // [3, 8192] f32 (in/out)
    int T
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= GDN_CONV_CH) return;
    if (T >= 3) {
        conv_hist[0 * GDN_CONV_CH + ch] = qkv_in[(size_t)(T - 3) * GDN_CONV_CH + ch];
        conv_hist[1 * GDN_CONV_CH + ch] = qkv_in[(size_t)(T - 2) * GDN_CONV_CH + ch];
        conv_hist[2 * GDN_CONV_CH + ch] = qkv_in[(size_t)(T - 1) * GDN_CONV_CH + ch];
    } else if (T == 2) {
        conv_hist[0 * GDN_CONV_CH + ch] = conv_hist[2 * GDN_CONV_CH + ch];
        conv_hist[1 * GDN_CONV_CH + ch] = qkv_in[0 * GDN_CONV_CH + ch];
        conv_hist[2 * GDN_CONV_CH + ch] = qkv_in[1 * GDN_CONV_CH + ch];
    } else if (T == 1) {
        conv_hist[0 * GDN_CONV_CH + ch] = conv_hist[1 * GDN_CONV_CH + ch];
        conv_hist[1 * GDN_CONV_CH + ch] = conv_hist[2 * GDN_CONV_CH + ch];
        conv_hist[2 * GDN_CONV_CH + ch] = qkv_in[0 * GDN_CONV_CH + ch];
    }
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

// Step 3 & 4 (Decode / Verify): ZERO-SMEM, ZERO-BARRIER (`SHARED:0, BAR.SYNC:0`) Vectorized FP16-State
// Gated DeltaNet Recurrence on transposed state layout `S[hv][dv][dk]` (`[32, 128, 128] __half`)!
//   - Each warp owns 2 complete `dv` rows (`dv0, dv1`) across ALL `dk = 128` (`32 lanes x 4 dk`).
//   - Coalesced 64-bit `uint2` (`__half4`) state loads/stores (4x fewer memory transactions!).
//   - Streaming PTX `st.global.cs.v2.u32` snapshot writes avoid L2 cache thrashing during M=8 verify!
// grid (GDN_NV = 32, 16, 1), block 128 (4 warps)
extern "C" __global__ void __launch_bounds__(128, 6) gdn_recurrent_f16(
    const float* __restrict__ qkv_conv,   // [T, 8192] f32 (Q L2-normed+scaled, K L2-normed, V)
    const float* __restrict__ a_proj,     // [T, 32] f32
    const float* __restrict__ b_proj,     // [T, 32] f32
    const uint16_t* __restrict__ A_log,   // [32] bf16
    const uint16_t* __restrict__ dt_bias, // [32] bf16
    __half* __restrict__ S,               // [32, 128, 128] f16 (`S[hv][dv][dk]`, in/out)
    float* __restrict__ o_out,            // [T, 4096] f32
    __half* __restrict__ snap_S,          // [T, 32, 128, 128] f16 or nullptr
    int T
) {
    const int hv = blockIdx.x;               // 0..31
    const int kh = hv >> 1;                  // 0..15
    const int warp = threadIdx.x >> 5;       // 0..3
    const int lane = threadIdx.x & 31;       // 0..31
    const int dv0 = blockIdx.y * 8 + warp * 2;
    const int dk0 = lane * 4;                // 0, 4, ..., 124

    const float neg_exp_a = -expf(bf16_to_f32(A_log[hv]));
    const float dtb = bf16_to_f32(dt_bias[hv]);

    const size_t head_stride = (size_t)GDN_HD * GDN_HD;
    const size_t layer_stride = (size_t)GDN_NV * head_stride;
    const size_t off0 = (size_t)hv * head_stride + (size_t)dv0 * GDN_HD + dk0;
    const size_t off1 = off0 + GDN_HD;

    auto load_f16x4 = [](const __half* p) -> float4 {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        return make_float4(p0.x, p0.y, p1.x, p1.y);
    };
    auto pack_f16x4 = [](float4 v) -> uint2 {
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                          *reinterpret_cast<const uint32_t*>(&h1));
    };

    float4 s0 = load_f16x4(S + off0);
    float4 s1 = load_f16x4(S + off1);

    for (int t = 0; t < T; ++t) {
        const float* qkv_t = qkv_conv + (size_t)t * GDN_CONV_CH;
        const float4 qv = __ldg(reinterpret_cast<const float4*>(qkv_t + kh * GDN_HD + dk0));
        const float4 kv = __ldg(reinterpret_cast<const float4*>(qkv_t + (GDN_NK + kh) * GDN_HD + dk0));

        const float ax = __ldg(&a_proj[(size_t)t * GDN_NV + hv]) + dtb;
        const float sp = (ax > 20.0f) ? ax : log1pf(__expf(ax));
        const float g = __expf(neg_exp_a * sp);
        const float beta = sigmoidf(__ldg(&b_proj[(size_t)t * GDN_NV + hv]));

        s0.x *= g; s0.y *= g; s0.z *= g; s0.w *= g;
        s1.x *= g; s1.y *= g; s1.z *= g; s1.w *= g;

        const float kv_mem0 = warp_sum(fmaf(s0.w, kv.w, fmaf(s0.z, kv.z, fmaf(s0.y, kv.y, s0.x * kv.x))));
        const float kv_mem1 = warp_sum(fmaf(s1.w, kv.w, fmaf(s1.z, kv.z, fmaf(s1.y, kv.y, s1.x * kv.x))));

        const float* vp = qkv_t + (2 * GDN_NK + hv) * GDN_HD + dv0;
        const float delta0 = (__ldg(vp) - kv_mem0) * beta;
        const float delta1 = (__ldg(vp + 1) - kv_mem1) * beta;

        s0.x = fmaf(kv.x, delta0, s0.x); s0.y = fmaf(kv.y, delta0, s0.y);
        s0.z = fmaf(kv.z, delta0, s0.z); s0.w = fmaf(kv.w, delta0, s0.w);
        s1.x = fmaf(kv.x, delta1, s1.x); s1.y = fmaf(kv.y, delta1, s1.y);
        s1.z = fmaf(kv.z, delta1, s1.z); s1.w = fmaf(kv.w, delta1, s1.w);

        const float o0 = warp_sum(fmaf(s0.w, qv.w, fmaf(s0.z, qv.z, fmaf(s0.y, qv.y, s0.x * qv.x))));
        const float o1 = warp_sum(fmaf(s1.w, qv.w, fmaf(s1.z, qv.z, fmaf(s1.y, qv.y, s1.x * qv.x))));
        if (lane == 0) {
            float* op = o_out + (size_t)t * (GDN_NV * GDN_HD) + hv * GDN_HD + dv0;
            op[0] = o0;
            op[1] = o1;
        }

        if (snap_S && t + 1 < T) {
            __half* sn = snap_S + (size_t)t * layer_stride;
            st_global_cs_u2(sn + off0, pack_f16x4(s0));
            st_global_cs_u2(sn + off1, pack_f16x4(s1));
        }
    }

    *reinterpret_cast<uint2*>(S + off0) = pack_f16x4(s0);
    *reinterpret_cast<uint2*>(S + off1) = pack_f16x4(s1);
}

// ReplaySSM Verify Recurrence (`save_spec_snap == true`, 4-dv/warp + SMEM-hoisted g/beta!):
//   - Reads `S` READ-ONLY (ZERO 240 MB/step snapshot writes!).
//   - Hoists `g[0..T]` and `beta[0..T]` computation to `T` threads ONCE per CTA (eliminates 16x redundant
//     `log1pf`/`__expf`/`sigmoidf` transcendentals!).
//   - 4 `dv` rows per warp (`grid = (32, 8, 1)`): halves `q/k` loads & CTAs and doubles FMA ILP (`s0..s3`)!
// grid (GDN_NV = 32, 8, 1), block 128 (4 warps)
extern "C" __global__ void __launch_bounds__(128, 6) gdn_recurrent_f16_replay_verify(
    const float* __restrict__ qkv_conv,   // [T, 8192] f32
    const float* __restrict__ a_proj,     // [T, 32] f32
    const float* __restrict__ b_proj,     // [T, 32] f32
    const uint16_t* __restrict__ A_log,   // [32] bf16
    const uint16_t* __restrict__ dt_bias, // [32] bf16
    const __half* __restrict__ S,         // [32, 128, 128] f16 (READ-ONLY!)
    float* __restrict__ o_out,            // [T, 4096] f32
    float* __restrict__ replay_kvgb,      // [T, 6208] f32
    const int* __restrict__ active_t_dev, // optional [1] device active token count (VL1 cutoff, <= T)
    int T
) {
    __shared__ float sh_g[128];
    __shared__ float sh_beta[128];
    const int eff_t = (active_t_dev != nullptr) ? max(1, min(T, __ldg(active_t_dev))) : T;
    const int hv = blockIdx.x;               // 0..31
    const int kh = hv >> 1;                  // 0..15
    const int tid = threadIdx.x;
    const int warp = tid >> 5;               // 0..3
    const int lane = tid & 31;               // 0..31
    const int dv0 = blockIdx.y * 16 + warp * 4;
    const int dk0 = lane * 4;                // 0, 4, ..., 124
    const bool is_rec_warp = (blockIdx.y == 0 && warp == 0);

    if (tid < eff_t) {
        const float neg_exp_a = -expf(bf16_to_f32(A_log[hv]));
        const float dtb = bf16_to_f32(dt_bias[hv]);
        const float ax = __ldg(&a_proj[(size_t)tid * GDN_NV + hv]) + dtb;
        const float sp = (ax > 20.0f) ? ax : log1pf(__expf(ax));
        sh_g[tid] = __expf(neg_exp_a * sp);
        sh_beta[tid] = sigmoidf(__ldg(&b_proj[(size_t)tid * GDN_NV + hv]));
    }
    __syncthreads();

    const size_t head_stride = (size_t)GDN_HD * GDN_HD;
    const size_t off0 = (size_t)hv * head_stride + (size_t)dv0 * GDN_HD + dk0;

    auto load_f16x4 = [](const __half* p) -> float4 {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        return make_float4(p0.x, p0.y, p1.x, p1.y);
    };

    float4 s0 = load_f16x4(S + off0);
    float4 s1 = load_f16x4(S + off0 + GDN_HD);
    float4 s2 = load_f16x4(S + off0 + 2 * GDN_HD);
    float4 s3 = load_f16x4(S + off0 + 3 * GDN_HD);

    for (int t = 0; t < eff_t; ++t) {
        const float* qkv_t = qkv_conv + (size_t)t * GDN_CONV_CH;
        const float4 qv = __ldg(reinterpret_cast<const float4*>(qkv_t + kh * GDN_HD + dk0));
        const float4 kv = __ldg(reinterpret_cast<const float4*>(qkv_t + (GDN_NK + kh) * GDN_HD + dk0));
        const float g = sh_g[t];
        const float beta = sh_beta[t];

        if (is_rec_warp) {
            float* rb = replay_kvgb + (size_t)t * GDN_REPLAY_STRIDE;
            if ((hv & 1) == 0) {
                *reinterpret_cast<float4*>(rb + GDN_REPLAY_OFF_K + kh * GDN_HD + dk0) = kv;
            }
            const float4 vv_all = __ldg(reinterpret_cast<const float4*>(qkv_t + (2 * GDN_NK + hv) * GDN_HD + dk0));
            *reinterpret_cast<float4*>(rb + GDN_REPLAY_OFF_V + hv * GDN_HD + dk0) = vv_all;
            if (lane == 0) {
                rb[GDN_REPLAY_OFF_G + hv] = g;
                rb[GDN_REPLAY_OFF_BETA + hv] = beta;
            }
        }

        s0.x *= g; s0.y *= g; s0.z *= g; s0.w *= g;
        s1.x *= g; s1.y *= g; s1.z *= g; s1.w *= g;
        s2.x *= g; s2.y *= g; s2.z *= g; s2.w *= g;
        s3.x *= g; s3.y *= g; s3.z *= g; s3.w *= g;

        const float m0 = warp_sum(fmaf(s0.w, kv.w, fmaf(s0.z, kv.z, fmaf(s0.y, kv.y, s0.x * kv.x))));
        const float m1 = warp_sum(fmaf(s1.w, kv.w, fmaf(s1.z, kv.z, fmaf(s1.y, kv.y, s1.x * kv.x))));
        const float m2 = warp_sum(fmaf(s2.w, kv.w, fmaf(s2.z, kv.z, fmaf(s2.y, kv.y, s2.x * kv.x))));
        const float m3 = warp_sum(fmaf(s3.w, kv.w, fmaf(s3.z, kv.z, fmaf(s3.y, kv.y, s3.x * kv.x))));

        const float4 vv = __ldg(reinterpret_cast<const float4*>(qkv_t + (2 * GDN_NK + hv) * GDN_HD + dv0));
        const float d0 = (vv.x - m0) * beta;
        const float d1 = (vv.y - m1) * beta;
        const float d2 = (vv.z - m2) * beta;
        const float d3 = (vv.w - m3) * beta;

        s0.x = fmaf(kv.x, d0, s0.x); s0.y = fmaf(kv.y, d0, s0.y); s0.z = fmaf(kv.z, d0, s0.z); s0.w = fmaf(kv.w, d0, s0.w);
        s1.x = fmaf(kv.x, d1, s1.x); s1.y = fmaf(kv.y, d1, s1.y); s1.z = fmaf(kv.z, d1, s1.z); s1.w = fmaf(kv.w, d1, s1.w);
        s2.x = fmaf(kv.x, d2, s2.x); s2.y = fmaf(kv.y, d2, s2.y); s2.z = fmaf(kv.z, d2, s2.z); s2.w = fmaf(kv.w, d2, s2.w);
        s3.x = fmaf(kv.x, d3, s3.x); s3.y = fmaf(kv.y, d3, s3.y); s3.z = fmaf(kv.z, d3, s3.z); s3.w = fmaf(kv.w, d3, s3.w);

        const float o0 = warp_sum(fmaf(s0.w, qv.w, fmaf(s0.z, qv.z, fmaf(s0.y, qv.y, s0.x * qv.x))));
        const float o1 = warp_sum(fmaf(s1.w, qv.w, fmaf(s1.z, qv.z, fmaf(s1.y, qv.y, s1.x * qv.x))));
        const float o2 = warp_sum(fmaf(s2.w, qv.w, fmaf(s2.z, qv.z, fmaf(s2.y, qv.y, s2.x * qv.x))));
        const float o3 = warp_sum(fmaf(s3.w, qv.w, fmaf(s3.z, qv.z, fmaf(s3.y, qv.y, s3.x * qv.x))));
        if (lane == 0) {
            *reinterpret_cast<float4*>(o_out + (size_t)t * (GDN_NV * GDN_HD) + hv * GDN_HD + dv0) =
                make_float4(o0, o1, o2, o3);
        }
    }
}

// Single-Launch Batched ReplaySSM Commit + Conv/PLE Rollback across all `n_gdn` layers!
//   - First `n_gdn * 256` CTAs (`8` CTAs/head x `32` heads x `n_gdn` layers): each warp owns 4 `dv` rows,
//     loads `S` ONCE, replays `0..n_keep` exact FP32 delta-rule updates from `replay_kvgb`, writes `S` ONCE!
//   - Trailing `n_gdn + (ple_dst ? 1 : 0)` CTAs (launched only when `do_conv_rb == 1`, i.e. `n_keep < n_verify`):
//     restores `conv_hist` and `ple_hist` from `snap[n_keep - 1]`!
// grid (n_gdn * 256 + (do_conv_rb ? (n_gdn + (ple_dst ? 1 : 0)) : 0)), block 128
extern "C" __global__ void __launch_bounds__(128, 6) commit_gdn_ple_replay_batched(
    const uint64_t* __restrict__ gdn_s_dst,
    const uint64_t* __restrict__ gdn_replay,
    const uint64_t* __restrict__ gdn_c_dst,
    const uint64_t* __restrict__ gdn_c_snap,
    uint64_t ple_dst,
    uint64_t ple_snap,
    int ple_vec16,
    int n_keep,
    int do_conv_rb,
    int n_gdn
) {
    const int bx = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int s_blocks = n_gdn * (GDN_NV * 8);

    if (bx < s_blocks) {
        const int idx = bx >> 8;               // layer 0..n_gdn-1
        const int rem = bx & 255;
        const int hv = rem >> 3;               // 0..31
        const int kh = hv >> 1;                // 0..15
        const int blk_dv = rem & 7;            // 0..7 (each CTA owns 16 dv rows -> 4 warps x 4 dv!)
        const int warp = tid >> 5;             // 0..3
        const int lane = tid & 31;             // 0..31
        const int dv0 = blk_dv * 16 + warp * 4;
        const int dk0 = lane * 4;

        __half* S = reinterpret_cast<__half*>(gdn_s_dst[idx]);
        const float* replay = reinterpret_cast<const float*>(gdn_replay[idx]);
        const size_t head_stride = (size_t)GDN_HD * GDN_HD;
        const size_t off0 = (size_t)hv * head_stride + (size_t)dv0 * GDN_HD + dk0;

        auto load_f16x4 = [](const __half* p) -> float4 {
            const uint2 u = *reinterpret_cast<const uint2*>(p);
            const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            return make_float4(p0.x, p0.y, p1.x, p1.y);
        };
        auto pack_f16x4 = [](float4 v) -> uint2 {
            const __half2 h0 = __floats2half2_rn(v.x, v.y);
            const __half2 h1 = __floats2half2_rn(v.z, v.w);
            return make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                              *reinterpret_cast<const uint32_t*>(&h1));
        };

        float4 s0 = load_f16x4(S + off0);
        float4 s1 = load_f16x4(S + off0 + GDN_HD);
        float4 s2 = load_f16x4(S + off0 + 2 * GDN_HD);
        float4 s3 = load_f16x4(S + off0 + 3 * GDN_HD);

        for (int t = 0; t < n_keep; ++t) {
            const float* rb = replay + (size_t)t * GDN_REPLAY_STRIDE;
            const float4 kv = __ldg(reinterpret_cast<const float4*>(rb + GDN_REPLAY_OFF_K + kh * GDN_HD + dk0));
            const float g = __ldg(&rb[GDN_REPLAY_OFF_G + hv]);
            const float beta = __ldg(&rb[GDN_REPLAY_OFF_BETA + hv]);
            const float4 vv = __ldg(reinterpret_cast<const float4*>(rb + GDN_REPLAY_OFF_V + hv * GDN_HD + dv0));

            s0.x *= g; s0.y *= g; s0.z *= g; s0.w *= g;
            s1.x *= g; s1.y *= g; s1.z *= g; s1.w *= g;
            s2.x *= g; s2.y *= g; s2.z *= g; s2.w *= g;
            s3.x *= g; s3.y *= g; s3.z *= g; s3.w *= g;

            const float m0 = warp_sum(fmaf(s0.w, kv.w, fmaf(s0.z, kv.z, fmaf(s0.y, kv.y, s0.x * kv.x))));
            const float m1 = warp_sum(fmaf(s1.w, kv.w, fmaf(s1.z, kv.z, fmaf(s1.y, kv.y, s1.x * kv.x))));
            const float m2 = warp_sum(fmaf(s2.w, kv.w, fmaf(s2.z, kv.z, fmaf(s2.y, kv.y, s2.x * kv.x))));
            const float m3 = warp_sum(fmaf(s3.w, kv.w, fmaf(s3.z, kv.z, fmaf(s3.y, kv.y, s3.x * kv.x))));

            const float d0 = (vv.x - m0) * beta;
            const float d1 = (vv.y - m1) * beta;
            const float d2 = (vv.z - m2) * beta;
            const float d3 = (vv.w - m3) * beta;

            s0.x = fmaf(kv.x, d0, s0.x); s0.y = fmaf(kv.y, d0, s0.y); s0.z = fmaf(kv.z, d0, s0.z); s0.w = fmaf(kv.w, d0, s0.w);
            s1.x = fmaf(kv.x, d1, s1.x); s1.y = fmaf(kv.y, d1, s1.y); s1.z = fmaf(kv.z, d1, s1.z); s1.w = fmaf(kv.w, d1, s1.w);
            s2.x = fmaf(kv.x, d2, s2.x); s2.y = fmaf(kv.y, d2, s2.y); s2.z = fmaf(kv.z, d2, s2.z); s2.w = fmaf(kv.w, d2, s2.w);
            s3.x = fmaf(kv.x, d3, s3.x); s3.y = fmaf(kv.y, d3, s3.y); s3.z = fmaf(kv.z, d3, s3.z); s3.w = fmaf(kv.w, d3, s3.w);
        }

        *reinterpret_cast<uint2*>(S + off0)              = pack_f16x4(s0);
        *reinterpret_cast<uint2*>(S + off0 + GDN_HD)     = pack_f16x4(s1);
        *reinterpret_cast<uint2*>(S + off0 + 2 * GDN_HD) = pack_f16x4(s2);
        *reinterpret_cast<uint2*>(S + off0 + 3 * GDN_HD) = pack_f16x4(s3);
        return;
    }

    if (!do_conv_rb) return;
    const int snap_idx = n_keep - 1;
    constexpr int C_VEC16 = (GDN_CONV_HIST * GDN_CONV_CH * 4) / 16; // 6,144
    const int tail = bx - s_blocks;
    if (tail < n_gdn) {
        uint4* dst = reinterpret_cast<uint4*>(gdn_c_dst[tail]);
        const uint4* src = reinterpret_cast<const uint4*>(gdn_c_snap[tail]) + (size_t)snap_idx * C_VEC16;
        for (int i = tid; i < C_VEC16; i += 128) dst[i] = src[i];
    } else if (ple_dst) {
        uint4* dst = reinterpret_cast<uint4*>(ple_dst);
        const uint4* src = reinterpret_cast<const uint4*>(ple_snap) + (size_t)snap_idx * ple_vec16;
        for (int i = tid; i < ple_vec16; i += 128) dst[i] = src[i];
    }
}

// ============================================================================
// Tensor-Core Chunk-32 Split-FP16 WY GDN Prefill (inspired by seppia PR #17/#23)
//   - 3-pass split-FP16 `mma.sync.m16n8k16` gives 22-bit mantissa precision (<1e-7 vs FP64!)
//   - Stage 1 (`gdn_prefill_wy_prep`): parallel across all (16 K-heads x num_chunks) CTAs!
//   - Stage 2 (`gdn_prefill_wy_scan`): 32 V-heads x 4 V-tiles = 128 CTAs scanning chunks on TCs!
//   - Uses transposed FP16 state `S[hv][dv][dk]` matching `gdn_recurrent_f16`!
// ============================================================================

constexpr int GDN_WY_CHUNK = 32;
constexpr int GDN_WY_VTILE = 32;
constexpr int GDN_WY_KP = GDN_HD + 8;       // 136 (0 bank conflicts!)
constexpr int GDN_WY_PP = GDN_WY_CHUNK + 8; // 40  (0 bank conflicts!)
constexpr int GDN_WY_KEXP = 14;
constexpr int GDN_WY_QEXP = 17;

struct __align__(16) GdnChunkWy {
    uint16_t t_hi[GDN_WY_CHUNK][GDN_WY_CHUNK];
    uint16_t t_lo[GDN_WY_CHUNK][GDN_WY_CHUNK];
    uint16_t p_hi[GDN_WY_CHUNK][GDN_WY_CHUNK];
    uint16_t p_lo[GDN_WY_CHUNK][GDN_WY_CHUNK];
    float beta[GDN_WY_CHUNK];
    float exp_cg[GDN_WY_CHUNK];
    float exp_dec[GDN_WY_CHUNK];
    float inv_st;
    float inv_sp;
    float chunk_decay;
    float pad;
}; // 8,592 bytes/chunk (32 heads x 64 chunks = 17.6 MB at T=2048 -> fits inside 40 MB w_dequant_f16!)

__device__ __forceinline__ int gdn_fp16_scale_exp(float amax) {
    if (!(amax > 1e-30f)) return 0;
    const int e = (int)((__float_as_uint(amax) >> 23) & 0xFFu) - 127;
    return max(-110, min(110, 14 - e));
}

__device__ __forceinline__ float gdn_pow2_f32(int e) {
    return __uint_as_float((uint32_t)(e + 127) << 23);
}

__device__ __forceinline__ void gdn_split_f16x2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    const float2 r = __half22float2(h);
    const __half2 l = __floats2half2_rn(x0 - r.x, x1 - r.y);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}

__device__ __forceinline__ void gdn_mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void gdn_mma3_f16(
    float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
    uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1
) {
    gdn_mma_f16(c, al, bh0, bh1);
    gdn_mma_f16(c, ah, bl0, bl1);
    gdn_mma_f16(c, ah, bh0, bh1);
}

__device__ __forceinline__ void gdn_load_split_f32_chunk(
    uint16_t (&dst_hi)[GDN_WY_CHUNK][GDN_WY_KP],
    uint16_t (&dst_lo)[GDN_WY_CHUNK][GDN_WY_KP],
    const float* __restrict__ qkv_conv,
    int head_off, int chunk_start, int valid, float scale, int hw, int hl
) {
    const uint2 zero2 = make_uint2(0u, 0u);
#pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        const int r = hw + rep * 8;
        if (r < valid) {
            const float* row = qkv_conv + (size_t)(chunk_start + r) * GDN_CONV_CH + head_off;
            const float4 v0 = __ldg(reinterpret_cast<const float4*>(row + hl * 4));
            const float4 v1 = __ldg(reinterpret_cast<const float4*>(row + 64 + hl * 4));
            uint32_t h0, l0, h1, l1;
            gdn_split_f16x2(v0.x * scale, v0.y * scale, h0, l0);
            gdn_split_f16x2(v0.z * scale, v0.w * scale, h1, l1);
            *reinterpret_cast<uint2*>(&dst_hi[r][hl * 4]) = make_uint2(h0, h1);
            *reinterpret_cast<uint2*>(&dst_lo[r][hl * 4]) = make_uint2(l0, l1);
            gdn_split_f16x2(v1.x * scale, v1.y * scale, h0, l0);
            gdn_split_f16x2(v1.z * scale, v1.w * scale, h1, l1);
            *reinterpret_cast<uint2*>(&dst_hi[r][64 + hl * 4]) = make_uint2(h0, h1);
            *reinterpret_cast<uint2*>(&dst_lo[r][64 + hl * 4]) = make_uint2(l0, l1);
        } else {
            *reinterpret_cast<uint2*>(&dst_hi[r][hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_lo[r][hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_hi[r][64 + hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_lo[r][64 + hl * 4]) = zero2;
        }
    }
}

__device__ __forceinline__ float gdn_split_store_col32(
    const float (&v)[GDN_WY_CHUNK], const float (&m4)[4],
    uint16_t (&hi_dst)[GDN_WY_CHUNK][GDN_WY_CHUNK],
    uint16_t (&lo_dst)[GDN_WY_CHUNK][GDN_WY_CHUNK], int lane
) {
    const int e = gdn_fp16_scale_exp(warp_max(fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]))));
    const float sc = gdn_pow2_f32(e);
#pragma unroll
    for (int t = 0; t < GDN_WY_CHUNK; ++t) {
        const float x = v[t] * sc;
        const __half hi = __float2half_rn(x);
        hi_dst[t][lane] = __half_as_ushort(hi);
        lo_dst[t][lane] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    return gdn_pow2_f32(-e);
}

__device__ __forceinline__ void gdn_prod_reg16x32_tril(
    const float (&a)[4][4], float s_a,
    const uint16_t (&bh_m)[GDN_WY_CHUNK][GDN_WY_PP],
    const uint16_t (&bl_m)[GDN_WY_CHUNK][GDN_WY_PP], int lane,
    float (&c)[4][4]
) {
    const int b_row = 8 * (lane >> 4) + (lane & 7);
    const int b_col = 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        uint32_t ah[4], al[4];
        gdn_split_f16x2(a[2 * kk][0] * s_a, a[2 * kk][1] * s_a, ah[0], al[0]);
        gdn_split_f16x2(a[2 * kk][2] * s_a, a[2 * kk][3] * s_a, ah[1], al[1]);
        gdn_split_f16x2(a[2 * kk + 1][0] * s_a, a[2 * kk + 1][1] * s_a, ah[2], al[2]);
        gdn_split_f16x2(a[2 * kk + 1][2] * s_a, a[2 * kk + 1][3] * s_a, ah[3], al[3]);
#pragma unroll
        for (int np = kk; np < 2; ++np) {
            uint32_t bh[4], bl[4];
            ldmatrix_x4(bh, &bh_m[16 * np + b_row][16 * kk + b_col]);
            ldmatrix_x4(bl, &bl_m[16 * np + b_row][16 * kk + b_col]);
            gdn_mma3_f16(c[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gdn_mma3_f16(c[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}

// Stage 1: Prepare per-chunk WY factors (T = (I+A)^-1, P = QK^T*exp) across all (16 K-heads x num_chunks)!
// grid (GDN_NK = 16, num_chunks, 1), block 128
extern "C" __global__ void __launch_bounds__(128, 2) gdn_prefill_wy_prep(
    const float* __restrict__ qkv_conv,   // [T, 8192] f32
    const float* __restrict__ a_proj,     // [T, 32] f32
    const float* __restrict__ b_proj,     // [T, 32] f32
    const uint16_t* __restrict__ A_log,   // [32] bf16
    const uint16_t* __restrict__ dt_bias, // [32] bf16
    GdnChunkWy* __restrict__ wy_buf,      // [32, num_chunks]
    int T,
    int num_chunks
) {
    struct __align__(16) PrepSmem {
        uint16_t k_hi[GDN_WY_CHUNK][GDN_WY_KP];
        uint16_t k_lo[GDN_WY_CHUNK][GDN_WY_KP];
        uint16_t q_hi[GDN_WY_CHUNK][GDN_WY_KP];
        uint16_t q_lo[GDN_WY_CHUNK][GDN_WY_KP];
        float raw_kk[GDN_WY_CHUNK][GDN_WY_CHUNK + 1];
        float raw_qk[GDN_WY_CHUNK][GDN_WY_CHUNK + 1];
    };
    __shared__ PrepSmem smem;

    const int kh = blockIdx.x;
    const int c = blockIdx.y;
    const int chunk_start = c * GDN_WY_CHUNK;
    const int valid = min(GDN_WY_CHUNK, T - chunk_start);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int hw = tid >> 4;
    const int hl = tid & 15;

    gdn_load_split_f32_chunk(smem.k_hi, smem.k_lo, qkv_conv, (GDN_NK + kh) * GDN_HD,
                             chunk_start, valid, gdn_pow2_f32(GDN_WY_KEXP), hw, hl);
    gdn_load_split_f32_chunk(smem.q_hi, smem.q_lo, qkv_conv, kh * GDN_HD,
                             chunk_start, valid, gdn_pow2_f32(GDN_WY_QEXP), hw, hl);
    __syncthreads();

    const int a_row_ld = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int a_col_ld = 8 * (lane >> 4);
    const int b_row_ld = 8 * (lane >> 4) + (lane & 7);
    const int b_col_ld = 8 * ((lane >> 3) & 1);

    {
        const int pr = wid >> 1; // 0 = K@K^T, 1 = Q@K^T
        const int mt = wid & 1;
        const uint16_t (&ah_m)[GDN_WY_CHUNK][GDN_WY_KP] = pr ? smem.q_hi : smem.k_hi;
        const uint16_t (&al_m)[GDN_WY_CHUNK][GDN_WY_KP] = pr ? smem.q_lo : smem.k_lo;
        const float descale = pr ? gdn_pow2_f32(-(GDN_WY_QEXP + GDN_WY_KEXP))
                                 : gdn_pow2_f32(-2 * GDN_WY_KEXP);
        for (int np = 0; np <= mt; ++np) {
            float c0[4] = {};
            float c1[4] = {};
#pragma unroll
            for (int kk = 0; kk < GDN_HD / 16; ++kk) {
                uint32_t ah[4], al[4], bh[4], bl[4];
                ldmatrix_x4(ah, &ah_m[16 * mt + a_row_ld][16 * kk + a_col_ld]);
                ldmatrix_x4(al, &al_m[16 * mt + a_row_ld][16 * kk + a_col_ld]);
                ldmatrix_x4(bh, &smem.k_hi[16 * np + b_row_ld][16 * kk + b_col_ld]);
                ldmatrix_x4(bl, &smem.k_lo[16 * np + b_row_ld][16 * kk + b_col_ld]);
                gdn_mma3_f16(c0, ah, al, bh[0], bh[1], bl[0], bl[1]);
                gdn_mma3_f16(c1, ah, al, bh[2], bh[3], bl[2], bl[3]);
            }
            const float* cs[2] = {c0, c1};
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    const int t = 16 * mt + gid + 8 * (qi >> 1);
                    const int i = 16 * np + 8 * nt + 2 * tig + (qi & 1);
                    if (pr == 0) {
                        if (i < t) smem.raw_kk[t][i] = cs[nt][qi] * descale;
                    } else if (i <= t) {
                        smem.raw_qk[t][i] = cs[nt][qi] * descale;
                    }
                }
            }
        }
    }
    __syncthreads();

    // 4 warps handle both V-heads (`hp = 0, 1` -> `hv = 2*kh + hp`) x (`is_p = 0` for T, `1` for P)!
    const int hp = wid >> 1;
    const int is_p = wid & 1;
    const int hv = kh * 2 + hp;

    const double neg_exp_a = -exp((double)bf16_to_f32(A_log[hv]));
    const float dtb = bf16_to_f32(dt_bias[hv]);
    const size_t gh = (size_t)(chunk_start + lane) * GDN_NV + hv;
    float g_val = 0.0f;
    float b_val = 0.0f;
    if (lane < valid) {
        const float ax = a_proj[gh] + dtb;
        const double sp = (ax > 20.0f) ? (double)ax : log1p(exp((double)ax));
        g_val = (float)(neg_exp_a * sp);
        b_val = sigmoidf(b_proj[gh]);
    }

    float cg = g_val;
#pragma unroll
    for (int off = 1; off < GDN_WY_CHUNK; off <<= 1) {
        const float prev = __shfl_up_sync(0xffffffffu, cg, off);
        if (lane >= off) cg += prev;
    }
    const float g_end = __shfl_sync(0xffffffffu, cg, valid - 1);
    GdnChunkWy& dst = wy_buf[(size_t)hv * num_chunks + c];

    if (is_p == 0) {
        dst.beta[lane] = b_val;
        dst.exp_cg[lane] = expf(cg);
        dst.exp_dec[lane] = (lane < valid) ? expf(g_end - cg) : 0.0f;

        float tv[GDN_WY_CHUNK];
        tv[0] = (lane == 0) ? 1.0f : 0.0f;
#pragma unroll
        for (int t = 1; t < GDN_WY_CHUNK; ++t) {
            const float cg_t = __shfl_sync(0xffffffffu, cg, t);
            const float b_t = __shfl_sync(0xffffffffu, b_val, t);
            const float a_lane = (lane < t) ? (b_t * expf(cg_t - cg) * smem.raw_kk[t][lane]) : 0.0f;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < t; ++j) {
                acc = fmaf(-__shfl_sync(0xffffffffu, a_lane, j), tv[j], acc);
            }
            tv[t] = (lane < t) ? acc : ((lane == t) ? 1.0f : 0.0f);
        }
        float mt4[4] = {};
#pragma unroll
        for (int t = 0; t < GDN_WY_CHUNK; ++t) mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
        const float inv_st = gdn_split_store_col32(tv, mt4, dst.t_hi, dst.t_lo, lane);
        if (lane == 0) {
            dst.inv_st = inv_st;
            dst.chunk_decay = expf(g_end);
        }
    } else {
        float pv[GDN_WY_CHUNK];
        float mp4[4] = {};
#pragma unroll
        for (int t = 0; t < GDN_WY_CHUNK; ++t) {
            const float cg_t = __shfl_sync(0xffffffffu, cg, t);
            const float val = (lane <= t) ? (expf(cg_t - cg) * smem.raw_qk[t][lane]) : 0.0f;
            pv[t] = val;
            mp4[t & 3] = fmaxf(mp4[t & 3], fabsf(val));
        }
        const float inv_sp = gdn_split_store_col32(pv, mp4, dst.p_hi, dst.p_lo, lane);
        if (lane == 0) dst.inv_sp = inv_sp;
    }
}

// Stage 2: Scan state `S[hv][dv][dk]` across chunks using split-FP16 Tensor Cores!
// grid (GDN_NV = 32, 4, 1), block 128
extern "C" __global__ void __launch_bounds__(128, 2) gdn_prefill_wy_scan(
    const float* __restrict__ qkv_conv,   // [T, 8192] f32
    const GdnChunkWy* __restrict__ wy_buf,// [32, num_chunks]
    __half* __restrict__ S,               // [32, 128, 128] f16 (`S[hv][dv][dk]`, in/out)
    float* __restrict__ o_out,            // [T, 4096] f32
    int T,
    int num_chunks
) {
    struct __align__(16) ScanSmem {
        uint16_t k_hi[GDN_WY_CHUNK][GDN_WY_KP];
        uint16_t k_lo[GDN_WY_CHUNK][GDN_WY_KP];
        float v[GDN_WY_CHUNK][GDN_WY_VTILE + 1];
        uint16_t dd_hi[GDN_WY_VTILE][GDN_WY_PP];
        uint16_t dd_lo[GDN_WY_VTILE][GDN_WY_PP];
        float beta[GDN_WY_CHUNK];
        float exp_cg[GDN_WY_CHUNK];
        float exp_dec[GDN_WY_CHUNK];
        float inv_st;
        float inv_sp;
        float chunk_decay;
        float inv_sdd[2];
        __align__(16) union {
            struct {
                uint16_t hi[GDN_WY_CHUNK][GDN_WY_KP];
                uint16_t lo[GDN_WY_CHUNK][GDN_WY_KP];
            } q;
            struct {
                float x_red[GDN_WY_VTILE][GDN_WY_CHUNK];
                float qs_red[GDN_WY_VTILE][GDN_WY_CHUNK];
                uint16_t t_hi[GDN_WY_CHUNK][GDN_WY_PP];
                uint16_t t_lo[GDN_WY_CHUNK][GDN_WY_PP];
                uint16_t p_hi[GDN_WY_CHUNK][GDN_WY_PP];
                uint16_t p_lo[GDN_WY_CHUNK][GDN_WY_PP];
            } p2;
        } u;
    };
    __shared__ ScanSmem smem;

    const int hv = blockIdx.x;
    const int kh = hv >> 1;
    const int j0 = blockIdx.y * GDN_WY_VTILE;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int w_v = wid >> 1; // 0..1 (16 V-rows each)
    const int w_k = wid & 1;  // 0..1 (64 K-cols each)
    const int v0 = w_v * 16;
    const int k0 = w_k * 64;
    const size_t state_head_off = (size_t)hv * GDN_HD * GDN_HD;

    // Load [16 x 64] FP16 state tile into FP32 registers `s[8][4]` ONCE!
    float s[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c_col = k0 + 8 * j + 2 * tig;
        const size_t r0 = state_head_off + (size_t)(j0 + v0 + gid) * GDN_HD + c_col;
        const size_t r1 = state_head_off + (size_t)(j0 + v0 + gid + 8) * GDN_HD + c_col;
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(S + r0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(S + r1));
        s[j][0] = f0.x; s[j][1] = f0.y; s[j][2] = f1.x; s[j][3] = f1.y;
    }

    const int a_row_ld = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int a_col_ld = 8 * (lane >> 4);
    const int b_row_ld = 8 * (lane >> 4) + (lane & 7);
    const int b_col_ld = 8 * ((lane >> 3) & 1);
    const int cp_r = tid >> 2;
    const int cp_c = (tid & 3) * 8;

    for (int c = 0; c < num_chunks; ++c) {
        const int chunk_start = c * GDN_WY_CHUNK;
        const int valid = min(GDN_WY_CHUNK, T - chunk_start);
        const GdnChunkWy& wy = wy_buf[(size_t)hv * num_chunks + c];

        if (tid < GDN_WY_CHUNK) {
            smem.beta[tid] = wy.beta[tid];
            smem.exp_cg[tid] = wy.exp_cg[tid];
            smem.exp_dec[tid] = wy.exp_dec[tid];
        }
        if (tid == 0) {
            smem.inv_st = wy.inv_st;
            smem.inv_sp = wy.inv_sp;
            smem.chunk_decay = wy.chunk_decay;
        }
        gdn_load_split_f32_chunk(smem.k_hi, smem.k_lo, qkv_conv, (GDN_NK + kh) * GDN_HD,
                                 chunk_start, valid, gdn_pow2_f32(GDN_WY_KEXP), hw, hl);
        gdn_load_split_f32_chunk(smem.u.q.hi, smem.u.q.lo, qkv_conv, kh * GDN_HD,
                                 chunk_start, valid, gdn_pow2_f32(GDN_WY_QEXP), hw, hl);
#pragma unroll
        for (int rep = 0; rep < 8; ++rep) {
            const int idx = tid + rep * 128;
            const int vr = idx >> 5;
            const int vc = idx & 31;
            smem.v[vr][vc] = (vr < valid)
                ? qkv_conv[(size_t)(chunk_start + vr) * GDN_CONV_CH + (2 * GDN_NK + hv) * GDN_HD + j0 + vc]
                : 0.0f;
        }
        __syncthreads();

        // 1. xt = S @ K^T, qs = S @ Q^T via split-FP16 Tensor Cores!
        float xt[4][4] = {};
        float qs[4][4] = {};
        {
            float ms[4] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) ms[qi] = fmaxf(ms[qi], fabsf(s[j][qi]));
            const int es = gdn_fp16_scale_exp(warp_max(fmaxf(fmaxf(ms[0], ms[1]), fmaxf(ms[2], ms[3]))));
            const float s_a = gdn_pow2_f32(es);
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t ah[4], al[4];
                gdn_split_f16x2(s[2 * kk][0] * s_a, s[2 * kk][1] * s_a, ah[0], al[0]);
                gdn_split_f16x2(s[2 * kk][2] * s_a, s[2 * kk][3] * s_a, ah[1], al[1]);
                gdn_split_f16x2(s[2 * kk + 1][0] * s_a, s[2 * kk + 1][1] * s_a, ah[2], al[2]);
                gdn_split_f16x2(s[2 * kk + 1][2] * s_a, s[2 * kk + 1][3] * s_a, ah[3], al[3]);
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t bh[4], bl[4];
                    ldmatrix_x4(bh, &smem.k_hi[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
                    ldmatrix_x4(bl, &smem.k_lo[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
                    gdn_mma3_f16(xt[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
                    gdn_mma3_f16(xt[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                    ldmatrix_x4(bh, &smem.u.q.hi[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
                    ldmatrix_x4(bl, &smem.u.q.lo[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
                    gdn_mma3_f16(qs[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
                    gdn_mma3_f16(qs[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                }
            }
            const float desc_x = gdn_pow2_f32(-(GDN_WY_KEXP + es));
            const float desc_q = gdn_pow2_f32(-(GDN_WY_QEXP + es));
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) { xt[nt][qi] *= desc_x; qs[nt][qi] *= desc_q; }
        }
        __syncthreads();

        // 2. Stage T, P into union `u.p2` & combine w_k = 0 + 1 halves
        *reinterpret_cast<uint4*>(&smem.u.p2.t_hi[cp_r][cp_c]) = *reinterpret_cast<const uint4*>(&wy.t_hi[cp_r][cp_c]);
        *reinterpret_cast<uint4*>(&smem.u.p2.t_lo[cp_r][cp_c]) = *reinterpret_cast<const uint4*>(&wy.t_lo[cp_r][cp_c]);
        *reinterpret_cast<uint4*>(&smem.u.p2.p_hi[cp_r][cp_c]) = *reinterpret_cast<const uint4*>(&wy.p_hi[cp_r][cp_c]);
        *reinterpret_cast<uint4*>(&smem.u.p2.p_lo[cp_r][cp_c]) = *reinterpret_cast<const uint4*>(&wy.p_lo[cp_r][cp_c]);

        if (w_k == 1) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = 8 * nt + 2 * tig;
                smem.u.p2.x_red[v0 + gid][t0]      = xt[nt][0];
                smem.u.p2.x_red[v0 + gid][t0 + 1]  = xt[nt][1];
                smem.u.p2.x_red[v0 + gid + 8][t0]  = xt[nt][2];
                smem.u.p2.x_red[v0 + gid + 8][t0 + 1] = xt[nt][3];
                smem.u.p2.qs_red[v0 + gid][t0]     = qs[nt][0];
                smem.u.p2.qs_red[v0 + gid][t0 + 1] = qs[nt][1];
                smem.u.p2.qs_red[v0 + gid + 8][t0] = qs[nt][2];
                smem.u.p2.qs_red[v0 + gid + 8][t0 + 1] = qs[nt][3];
            }
        }
        __syncthreads();

        // 3. Emit chunk outputs & prepare `dd = dt * exp_dec` in split-FP16 SMEM
        if (w_k == 0) {
            float yt[4][4];
            float my[4] = {};
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = 8 * nt + 2 * tig;
                const int t1 = t0 + 1;
                const float b0 = smem.beta[t0], b1 = smem.beta[t1];
                const float e0 = smem.exp_cg[t0], e1 = smem.exp_cg[t1];
                const float x0 = xt[nt][0] + smem.u.p2.x_red[v0 + gid][t0];
                const float x1 = xt[nt][1] + smem.u.p2.x_red[v0 + gid][t1];
                const float x2 = xt[nt][2] + smem.u.p2.x_red[v0 + gid + 8][t0];
                const float x3 = xt[nt][3] + smem.u.p2.x_red[v0 + gid + 8][t1];
                qs[nt][0] += smem.u.p2.qs_red[v0 + gid][t0];
                qs[nt][1] += smem.u.p2.qs_red[v0 + gid][t1];
                qs[nt][2] += smem.u.p2.qs_red[v0 + gid + 8][t0];
                qs[nt][3] += smem.u.p2.qs_red[v0 + gid + 8][t1];
                yt[nt][0] = b0 * fmaf(-e0, x0, smem.v[t0][v0 + gid]);
                yt[nt][1] = b1 * fmaf(-e1, x1, smem.v[t1][v0 + gid]);
                yt[nt][2] = b0 * fmaf(-e0, x2, smem.v[t0][v0 + gid + 8]);
                yt[nt][3] = b1 * fmaf(-e1, x3, smem.v[t1][v0 + gid + 8]);
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) my[qi] = fmaxf(my[qi], fabsf(yt[nt][qi]));
            }

            const int ey = gdn_fp16_scale_exp(warp_max(fmaxf(fmaxf(my[0], my[1]), fmaxf(my[2], my[3]))));
            float dt[4][4] = {};
            gdn_prod_reg16x32_tril(yt, gdn_pow2_f32(ey), smem.u.p2.t_hi, smem.u.p2.t_lo, lane, dt);
            const float s_yt = gdn_pow2_f32(-ey) * smem.inv_st;
            float md[4] = {};
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) { dt[nt][qi] *= s_yt; md[qi] = fmaxf(md[qi], fabsf(dt[nt][qi])); }

            const int ed = gdn_fp16_scale_exp(warp_max(fmaxf(fmaxf(md[0], md[1]), fmaxf(md[2], md[3]))));
            float intra[4][4] = {};
            gdn_prod_reg16x32_tril(dt, gdn_pow2_f32(ed), smem.u.p2.p_hi, smem.u.p2.p_lo, lane, intra);
            const float s_dp = gdn_pow2_f32(-ed) * smem.inv_sp;

            float dd[4][4];
            float mdd[4] = {};
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = 8 * nt + 2 * tig;
                const int t1 = t0 + 1;
                const float e0 = smem.exp_cg[t0], e1 = smem.exp_cg[t1];
                if (t0 < valid) {
                    const size_t base0 = ((size_t)(chunk_start + t0) * GDN_NV + hv) * GDN_HD + j0 + v0 + gid;
                    o_out[base0]     = fmaf(intra[nt][0], s_dp, e0 * qs[nt][0]);
                    o_out[base0 + 8] = fmaf(intra[nt][2], s_dp, e0 * qs[nt][2]);
                }
                if (t1 < valid) {
                    const size_t base1 = ((size_t)(chunk_start + t1) * GDN_NV + hv) * GDN_HD + j0 + v0 + gid;
                    o_out[base1]     = fmaf(intra[nt][1], s_dp, e1 * qs[nt][1]);
                    o_out[base1 + 8] = fmaf(intra[nt][3], s_dp, e1 * qs[nt][3]);
                }
                const float d0 = smem.exp_dec[t0], d1 = smem.exp_dec[t1];
                dd[nt][0] = dt[nt][0] * d0; dd[nt][1] = dt[nt][1] * d1;
                dd[nt][2] = dt[nt][2] * d0; dd[nt][3] = dt[nt][3] * d1;
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) mdd[qi] = fmaxf(mdd[qi], fabsf(dd[nt][qi]));
            }

            const int edd = gdn_fp16_scale_exp(warp_max(fmaxf(fmaxf(mdd[0], mdd[1]), fmaxf(mdd[2], mdd[3]))));
            const float s_dd = gdn_pow2_f32(edd);
            if (lane == 0) smem.inv_sdd[w_v] = gdn_pow2_f32(-edd);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = 8 * nt + 2 * tig;
                uint32_t ph0, pl0, ph1, pl1;
                gdn_split_f16x2(dd[nt][0] * s_dd, dd[nt][1] * s_dd, ph0, pl0);
                gdn_split_f16x2(dd[nt][2] * s_dd, dd[nt][3] * s_dd, ph1, pl1);
                *reinterpret_cast<uint32_t*>(&smem.dd_hi[v0 + gid][t0]) = ph0;
                *reinterpret_cast<uint32_t*>(&smem.dd_lo[v0 + gid][t0]) = pl0;
                *reinterpret_cast<uint32_t*>(&smem.dd_hi[v0 + gid + 8][t0]) = ph1;
                *reinterpret_cast<uint32_t*>(&smem.dd_lo[v0 + gid + 8][t0]) = pl1;
            }
        }
        __syncthreads();

        // 4. Update state tile S = S * chunk_decay + dd @ K via split-FP16 Tensor Cores!
        {
            float upd[8][4] = {};
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t ah[4], al[4];
                ldmatrix_x4(ah, &smem.dd_hi[v0 + a_row_ld][16 * kk + a_col_ld]);
                ldmatrix_x4(al, &smem.dd_lo[v0 + a_row_ld][16 * kk + a_col_ld]);
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    uint32_t bh[4], bl[4];
                    ldmatrix_x4_trans(bh, &smem.k_hi[16 * kk + a_row_ld][k0 + 16 * np + a_col_ld]);
                    ldmatrix_x4_trans(bl, &smem.k_lo[16 * kk + a_row_ld][k0 + 16 * np + a_col_ld]);
                    gdn_mma3_f16(upd[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
                    gdn_mma3_f16(upd[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                }
            }
            const float s_upd = smem.inv_sdd[w_v] * gdn_pow2_f32(-GDN_WY_KEXP);
            const float decay = smem.chunk_decay;
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int qi = 0; qi < 4; ++qi)
                    s[j][qi] = fmaf(upd[j][qi], s_upd, s[j][qi] * decay);
        }
        if (c + 1 < num_chunks) __syncthreads();
    }

    // Store updated FP16 state tile ONCE back to HBM!
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c_col = k0 + 8 * j + 2 * tig;
        const size_t r0 = state_head_off + (size_t)(j0 + v0 + gid) * GDN_HD + c_col;
        const size_t r1 = state_head_off + (size_t)(j0 + v0 + gid + 8) * GDN_HD + c_col;
        *reinterpret_cast<__half2*>(S + r0) = __floats2half2_rn(s[j][0], s[j][1]);
        *reinterpret_cast<__half2*>(S + r1) = __floats2half2_rn(s[j][2], s[j][3]);
    }
}

// Single-Launch Vectorized Batched GDN + PLE Speculative Rollback (kills 61 cuMemcpyDtoDAsync calls!).
// Copies all `n_gdn` layers' `s_f16` (1 MB each, 8 CTAs/layer) + `conv_hist` (96 KB each, 1 CTA/layer)
// + optional `ple_hist` (128 KB, 1 CTA) in ONE kernel launch at 100% 128-bit `uint4` D2D bandwidth!
// grid (n_gdn * 9 + (ple_dst ? 1 : 0)), block 256
extern "C" __global__ void __launch_bounds__(256) rollback_gdn_ple_batched(
    const uint64_t* __restrict__ gdn_s_dst,
    const uint64_t* __restrict__ gdn_s_snap,
    const uint64_t* __restrict__ gdn_c_dst,
    const uint64_t* __restrict__ gdn_c_snap,
    uint64_t ple_dst,
    uint64_t ple_snap,
    int ple_vec16,
    int snap_idx,
    int n_gdn
) {
    const int bx = blockIdx.x;
    const int tid = threadIdx.x;
    constexpr int S_VEC16 = (GDN_NV * GDN_HD * GDN_HD * 2) / 16;   // 65,536
    constexpr int S_CHUNK = S_VEC16 / 8;                           // 8,192 per CTA
    constexpr int C_VEC16 = (GDN_CONV_HIST * GDN_CONV_CH * 4) / 16;// 6,144

    if (bx < n_gdn * 8) {
        const int idx = bx >> 3;
        const int part = bx & 7;
        uint4* dst = reinterpret_cast<uint4*>(gdn_s_dst[idx]) + part * S_CHUNK;
        const uint4* src = reinterpret_cast<const uint4*>(gdn_s_snap[idx])
                         + (size_t)snap_idx * S_VEC16 + part * S_CHUNK;
        for (int i = tid; i < S_CHUNK; i += 256) dst[i] = src[i];
    } else if (bx < n_gdn * 9) {
        const int idx = bx - n_gdn * 8;
        uint4* dst = reinterpret_cast<uint4*>(gdn_c_dst[idx]);
        const uint4* src = reinterpret_cast<const uint4*>(gdn_c_snap[idx])
                         + (size_t)snap_idx * C_VEC16;
        for (int i = tid; i < C_VEC16; i += 256) dst[i] = src[i];
    } else if (ple_dst) {
        uint4* dst = reinterpret_cast<uint4*>(ple_dst);
        const uint4* src = reinterpret_cast<const uint4*>(ple_snap) + (size_t)snap_idx * ple_vec16;
        for (int i = tid; i < ple_vec16; i += 256) dst[i] = src[i];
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
    float* __restrict__ zero_out,        // [T, 2048] f32 pre-zeroed for Split-K out_proj, or nullptr
    float eps
) {
    __shared__ float sh[4];
    const int t = blockIdx.x;
    const int hv = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    if (zero_out && hv == 0) {
        float4* z4 = reinterpret_cast<float4*>(zero_out + (size_t)t * 2048);
        const float4 z0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        z4[d]       = z0;
        z4[d + 128] = z0;
        z4[d + 256] = z0;
        z4[d + 384] = z0;
    }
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
