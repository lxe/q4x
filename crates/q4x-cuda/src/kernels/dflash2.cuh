// RadixArk DFlash2 (`Qwen4-35B-A3B-Dflash2`) 5-Layer Block-Size-8 Drafter Kernels.
//
// Exact architecture (verified against `Qwen4-35B-A3B-Dflash2/config.json` & Strata `dflash2.cu`):
//   - Target hook layers: `[19, 23, 27, 31, 35]` -> concatenated `[B, 5 * 2048 = 10240]` ->
//     `fc [2048, 10240]` -> `hidden_norm [2048]` -> target context `ctx[B, 2048]`.
//   - 5 Qwen3-style sliding-window layers (`window = 2048`, `16 Q / 2 KV`, `head_dim = 128`,
//     `full RoPE theta = 1e7`, `inter = 6144`):
//     Each layer has dynamic grouped depthwise conv (`k = 2`, `group = 16`, `groups = 128`):
//       `base_kernel [2, 2, 2048]` (`[0]` = pre-op conv, `[1]` = post-op conv),
//       `kernel_projection [512, 2048]` (produces `dyn_pre [2, 128]` and `dyn_post [2, 128]`).
//   - Draft block `B = 8`: position 0 = accepted token embedding, positions 1..7 = `<|MASK|>` (248077).
//   - Cross-attends to sliding-window KV cache of prior target context + bidirectional within the 8-token block!
//   - Output: `norm [2048]` -> shared target `lm_head` truncated to HyperQwen's calibrated 40K draft vocab!
#pragma once

#include "common.cuh"

constexpr int DF2_HD = 128;
constexpr int DF2_NH = 16;
constexpr int DF2_NKV = 2;
constexpr int DF2_GQA = DF2_NH / DF2_NKV; // 8
constexpr int DF2_CONV_GRP = 16;

// Dynamic grouped conv1d (kernel_size = 2, group_size = 16) + optional residual add + optional inline Q8_0 emit!
//   `out[b, c] = (resid ? resid[b, c] : 0) + sum_{o=0..1, b-o>=0} (base[o*H + c] + dyn[b, o*G + c/16]) * x[b-o, c]`
// grid (ceil(rows * H / 256)), block 256
extern "C" __global__ void df2_dyn_conv(
    const float* __restrict__ x,          // [rows, H]
    const float* __restrict__ dyn,        // [rows, dyn_stride] (offset by 0 for pre, 256 for post)
    const uint16_t* __restrict__ base_bf16, // [2, H] bf16
    const float* __restrict__ resid,      // [rows, H] or nullptr
    float* __restrict__ out,              // [rows, H] (may be nullptr if out_xq != nullptr)
    int8_t* __restrict__ out_xq,          // [rows, H] i8 or nullptr
    float* __restrict__ out_xd,           // [rows, H/32] f32 or nullptr
    int rows,
    int H,
    int dyn_stride,
    int dyn_offset
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * H) return;
    const int b = idx / H;
    const int c = idx % H;
    const int groups = H / DF2_CONV_GRP;

    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = bf16_to_f32(base_bf16[o * H + c])
                      + dyn[(size_t)b * dyn_stride + dyn_offset + o * groups + (c / DF2_CONV_GRP)];
        acc = fmaf(k, x[(size_t)(b - o) * H + c], acc);
    }
    const float val = resid ? (resid[idx] + acc) : acc;
    if (out) out[idx] = val;
    if (out_xq) q8_emit_warp(val, out_xq, out_xd, (size_t)idx >> 5);
}

// Fused DFlash2 Post-Op Dynamic Conv + Residual + Next RMSNorm (+ optional Q8 emit of rows 1..B-1 for draft head!):
// Kills 10 `rmsnorm_f32_bf16w` launches + 10 `df2_h` HBM round-trips + 1 `quantize_f32_to_q8` launch!
// grid (B), block 256 (H == 2048: 8 warps x 8 blocks of 32 consecutive channels!)
extern "C" __global__ void __launch_bounds__(256) df2_dyn_conv_resid_rmsnorm(
    const float* __restrict__ x,            // [B, 2048]
    const float* __restrict__ dyn,          // [B, dyn_stride]
    const uint16_t* __restrict__ base_bf16, // [2, 2048] bf16
    float* __restrict__ resid_h,            // [B, 2048] in/out
    const uint16_t* __restrict__ norm_w,    // [2048] bf16
    float* __restrict__ norm_out,           // [B, 2048] f32
    int8_t* __restrict__ draft_xq,          // [B-1, 2048] i8 (for b >= 1) or nullptr
    float* __restrict__ draft_xd,           // [B-1, 64] f32 (for b >= 1) or nullptr
    int dyn_stride,
    int dyn_offset,
    float eps
) {
    __shared__ float sh[32];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int H = 2048;
    constexpr int G = H / DF2_CONV_GRP; // 128

    float h_vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = warp * 256 + i * 32 + lane;
        float acc = 0.0f;
        {
            const float k0 = bf16_to_f32(base_bf16[c])
                           + dyn[(size_t)b * dyn_stride + dyn_offset + (c >> 4)];
            acc = fmaf(k0, x[(size_t)b * H + c], acc);
        }
        if (b > 0) {
            const float k1 = bf16_to_f32(base_bf16[H + c])
                           + dyn[(size_t)b * dyn_stride + dyn_offset + G + (c >> 4)];
            acc = fmaf(k1, x[(size_t)(b - 1) * H + c], acc);
        }
        const float hv = resid_h[(size_t)b * H + c] + acc;
        resid_h[(size_t)b * H + c] = hv;
        h_vals[i] = hv;
        ss = fmaf(hv, hv, ss);
    }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss * (1.0f / 2048.0f) + eps);
    const bool emit_q8 = (draft_xq != nullptr && b >= 1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = warp * 256 + i * 32 + lane;
        const float y = h_vals[i] * inv * bf16_to_f32(norm_w[c]);
        norm_out[(size_t)b * H + c] = y;
        if (emit_q8) {
            q8_emit_warp(y, draft_xq, draft_xd, ((size_t)(b - 1) * H + c) >> 5);
        }
    }
}

// DFlash2 per-head RMSNorm (weight bias = 0.0 — Qwen3 style!) + full 128-dim split-half RoPE!
// When `ring_cap > 0`, writes FP16 into `out_ring_f16[(pos0+r)%ring_cap]` (2x less HBM/VRAM);
// when `ring_cap == 0`, writes FP32 into contiguous `out_f32[rows, n_heads, 128]`.
// grid (rows, n_heads), block 128
extern "C" __global__ void df2_norm_rope(
    const float* __restrict__ in,       // [rows, n_heads * 128]
    const uint16_t* __restrict__ nw,    // [128] bf16
    void* __restrict__ out,             // f32* (ring_cap == 0) or __half* (ring_cap > 0)
    int pos0,
    int n_heads,
    int ring_cap,                       // 0 = contiguous f32; >0 = ring[(pos0+r)%ring_cap] f16
    float theta,
    float eps,
    const int* __restrict__ df2_params  // optional [4]: {pos0, ctx_start, ctx_len, anchor} for CUDA graph
) {
    __shared__ float sh[4];
    __shared__ float y_sh[DF2_HD];
    if (df2_params != nullptr) pos0 = df2_params[0];
    const int r = blockIdx.x;
    if (ring_cap > 0 && df2_params != nullptr && r >= df2_params[1]) return;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..127

    const float v = in[((size_t)r * n_heads + h) * DF2_HD + d];
    float ss = warp_sum(v * v);
    if ((d & 31) == 0) sh[d >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / (float)DF2_HD + eps);
    const float y = v * inv * bf16_to_f32(nw[d]);
    y_sh[d] = y;
    __syncthreads();

    const int pair = d & 63;
    // Exact 1e7^(-2*pair/128) using QSA_INV_FREQ_1E7[pair>>1] * (pair&1 ? 10^(-7/64) : 1) — ZERO FP64 pow()!
    const double inv_f = (theta == 1.0e7f)
        ? (QSA_INV_FREQ_1E7[pair >> 1] * ((pair & 1) ? 0.77736503023877580 : 1.0))
        : pow((double)theta, -(double)(2 * pair) / (double)DF2_HD);
    double ang = (double)(pos0 + r) * inv_f;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);
    float s, c;
    sincosf((float)ang, &s, &c);
    const float rot = (d < 64) ? (y * c - y_sh[d + 64] * s) : (y * c + y_sh[d - 64] * s);

    if (ring_cap > 0) {
        const int dst_row = (pos0 + r) % ring_cap;
        reinterpret_cast<__half*>(out)[((size_t)dst_row * n_heads + h) * DF2_HD + d] = __float2half_rn(rot);
    } else {
        reinterpret_cast<float*>(out)[((size_t)r * n_heads + h) * DF2_HD + d] = rot;
    }
}

// Copy V rows into DFlash2 sliding-window FP16 ring cache
// grid (ceil(rows * nkv * 128 / 256)), block 256
extern "C" __global__ void df2_store_v_ring(
    const float* __restrict__ v_in,
    __half* __restrict__ v_ring,
    int pos0,
    int rows,
    int nkv,
    int ring_cap,
    const int* __restrict__ pos_dev     // optional [1] device pos0 for CUDA graph
) {
    if (pos_dev != nullptr) pos0 = pos_dev[0];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int row_elems = nkv * DF2_HD;
    if (idx >= rows * row_elems) return;
    const int r = idx / row_elems;
    if (pos_dev != nullptr && r >= pos_dev[1]) return;
    const int col = idx % row_elems;
    const int dst_row = (pos0 + r) % ring_cap;
    v_ring[(size_t)dst_row * row_elems + col] = __float2half_rn(v_in[idx]);
}

// DFlash2 Block-Size-8 GQA-8 Shared-KV Split-KV Attention Pass 1 (SM86 FP16 Tensor Core `mma.sync.m16n8k16`!):
//   One 128-thread (4-warp) block handles 2 block tokens x 8 GQA heads = 16 Q rows (`M=16`) sharing
//   KV head `kvh` for one split `sp`, loading FP16 K[16,128] & V[16,128] ONCE per 16 Q rows (16x less
//   KV traffic!) and computing both `Q*K^T` and `P*V` at 100% SM86 Tensor Core utilization!
// grid (n_splits, DF2_NKV = 2, ceil(B / 2)), block 128 (4 warps)
extern "C" __global__ void __launch_bounds__(128, 4) df2_block_attn(
    const float* __restrict__ q_blk,    // [B, 16, 128]
    const __half* __restrict__ k_ring,  // [ring_cap, 2, 128] f16
    const __half* __restrict__ v_ring,  // [ring_cap, 2, 128] f16
    const float* __restrict__ k_blk,    // [B, 2, 128]
    const float* __restrict__ v_blk,    // [B, 2, 128]
    float* __restrict__ part_o,         // [B, 16, n_splits, 128]
    float* __restrict__ part_m,         // [B, 16, n_splits]
    float* __restrict__ part_l,         // [B, 16, n_splits]
    int ctx_start,                      // oldest valid position in ring
    int ctx_len,                        // number of context positions in ring (<= window)
    int ring_cap,
    int B,
    int n_splits,
    int is_causal,
    const int* __restrict__ df2_params  // optional [4]: {pos0, ctx_start, ctx_len, anchor} for CUDA graph
) {
    __shared__ __align__(16) __half s_q[16][DF2_HD];  // 4 KB
    __shared__ __align__(16) __half s_k[16][DF2_HD];  // 4 KB
    __shared__ __align__(16) __half s_v[16][DF2_HD];  // 4 KB
    __shared__ float s_scores[4][16][16];             // 4 KB
    __shared__ __align__(16) __half s_p[16][16];      // 512 B
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    if (df2_params != nullptr) {
        ctx_start = df2_params[1];
        ctx_len   = df2_params[2];
    }

    const int sp = blockIdx.x;
    const int kvh = blockIdx.y;        // 0..1
    const int b0 = blockIdx.z * 2;     // 0, 2, 4, 6
    const int b_cnt = min(2, B - b0);
    const int q_cnt = b_cnt * DF2_GQA; // 8 or 16
    const int tid = threadIdx.x;       // 0..127
    const int warp = tid >> 5;         // 0..3
    const int lane = tid & 31;         // 0..31
    const int gid = lane >> 2;         // 0..7
    const int tig = lane & 3;          // 0..3
    const int h0 = kvh * DF2_GQA;

    const int total = ctx_len + B;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int k_start = sp * chunk;
    const int k_end = min(total, k_start + chunk);

    if (k_start >= k_end) {
        if (tid < q_cnt) {
            const int bi = b0 + (tid >> 3);
            const int g = tid & 7;
            const size_t meta_idx = ((size_t)bi * DF2_NH + (h0 + g)) * n_splits + sp;
            part_m[meta_idx] = -INFINITY;
            part_l[meta_idx] = 0.0f;
        }
        for (int idx = tid; idx < q_cnt * DF2_HD; idx += 128) {
            const int qi = idx >> 7;
            const int d = idx & 127;
            const int bi = b0 + (qi >> 3);
            const int g = qi & 7;
            const size_t meta_idx = ((size_t)bi * DF2_NH + (h0 + g)) * n_splits + sp;
            part_o[meta_idx * DF2_HD + d] = 0.0f;
        }
        return;
    }

    const float scale = rsqrtf((float)DF2_HD);
    for (int idx = tid; idx < 16 * DF2_HD; idx += 128) {
        const int qi = idx >> 7;
        const int d = idx & 127;
        float v = 0.0f;
        if (qi < q_cnt) {
            const int bi = b0 + (qi >> 3);
            const int g = qi & 7;
            v = q_blk[((size_t)bi * DF2_NH + (h0 + g)) * DF2_HD + d] * scale;
        }
        s_q[qi][d] = __float2half_rn(v);
    }
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    __syncthreads();

    // Each warp owns 32 cols of D=128 (4 tiles of n=8: `d_base = warp*32 + nt*8`)
    float o0[4], o1[4], o2[4], o3[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f;
    }

    const int ring_mask = ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : 0;
    const int d_start = warp * 32;

    for (int base = k_start; base < k_end; base += 16) {
        const int k_rem = min(16, k_end - base);

        // 1. Cooperatively load 16 KV tokens (128 dims each) into FP16 smem (1 elem/thread per row!)
        for (int ki = 0; ki < 16; ++ki) {
            if (ki < k_rem) {
                const int idx = base + ki;
                if (idx < ctx_len) {
                    const int slot = ring_mask ? ((ctx_start + idx) & ring_mask) : ((ctx_start + idx) % ring_cap);
                    const size_t off = ((size_t)slot * DF2_NKV + kvh) * DF2_HD + tid;
                    s_k[ki][tid] = __ldg(&k_ring[off]);
                    s_v[ki][tid] = __ldg(&v_ring[off]);
                } else {
                    const int bj = idx - ctx_len;
                    const size_t off = ((size_t)bj * DF2_NKV + kvh) * DF2_HD + tid;
                    s_k[ki][tid] = __float2half_rn(k_blk[off]);
                    s_v[ki][tid] = __float2half_rn(v_blk[off]);
                }
            } else {
                s_k[ki][tid] = __float2half_rn(0.0f);
                s_v[ki][tid] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        // 2. Tensor Core Score GEMM: S[16, 16] = Q[16, 128] * K[16, 128]^T (4 warps split D=128!)
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f;
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int db = d_start + kt * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][db + tig * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][db + tig * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[gid][db + 8 + tig * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][db + 8 + tig * 2]);

            const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&s_k[gid][db + tig * 2]);
            const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&s_k[gid][db + 8 + tig * 2]);
            const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][db + tig * 2]);
            const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][db + 8 + tig * 2]);

            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(sd0), "+f"(sd1), "+f"(sd2), "+f"(sd3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(se0), "+f"(se1), "+f"(se2), "+f"(se3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi)
            );
        }
        s_scores[warp][gid][tig * 2]             = sd0;
        s_scores[warp][gid][tig * 2 + 1]         = sd1;
        s_scores[warp][gid + 8][tig * 2]         = sd2;
        s_scores[warp][gid + 8][tig * 2 + 1]     = sd3;
        s_scores[warp][gid][8 + tig * 2]         = se0;
        s_scores[warp][gid][8 + tig * 2 + 1]     = se1;
        s_scores[warp][gid + 8][8 + tig * 2]     = se2;
        s_scores[warp][gid + 8][8 + tig * 2 + 1] = se3;
        __syncthreads();

        // 3. Online Softmax across 16 KV tokens (16 threads = 16 Q rows)
        if (tid < 16) {
            const int qi = tid;
            const int bi = b0 + (qi >> 3);
            const int k_max_idx = is_causal ? (ctx_len + bi) : (total - 1);
            float row_s[16];
            float rmax = -INFINITY;
#pragma unroll
            for (int ki = 0; ki < 16; ++ki) {
                if (qi < q_cnt && ki < k_rem && (base + ki) <= k_max_idx) {
                    const float sc = s_scores[0][qi][ki] + s_scores[1][qi][ki]
                                   + s_scores[2][qi][ki] + s_scores[3][qi][ki];
                    row_s[ki] = sc;
                    rmax = fmaxf(rmax, sc);
                } else {
                    row_s[ki] = -INFINITY;
                }
            }
            const float m_old = s_m[qi];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old == -INFINITY) ? 0.0f : __expf(m_old - m_new);
            float l_add = 0.0f;
#pragma unroll
            for (int ki = 0; ki < 16; ++ki) {
                const float p = (row_s[ki] == -INFINITY) ? 0.0f : __expf(row_s[ki] - m_new);
                s_p[qi][ki] = __float2half_rn(p);
                l_add += p;
            }
            s_m[qi] = m_new;
            s_l[qi] = fmaf(s_l[qi], alpha, l_add);
            s_alpha[qi] = alpha;
        }
        __syncthreads();

        // 4. Tensor Core Output GEMM: O[16, 128] = alpha * O[16, 128] + P[16, 16] * V[16, 128]
        const float alpha_lo = s_alpha[gid];
        const float alpha_hi = s_alpha[gid + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tig * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][tig * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][8 + tig * 2]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][8 + tig * 2]);

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o0[nt] *= alpha_lo;
            o1[nt] *= alpha_lo;
            o2[nt] *= alpha_hi;
            o3[nt] *= alpha_hi;

            const int col = d_start + nt * 8 + gid;
            const __half2 h_lo = __halves2half2(s_v[tig * 2][col], s_v[tig * 2 + 1][col]);
            const __half2 h_hi = __halves2half2(s_v[8 + tig * 2][col], s_v[8 + tig * 2 + 1][col]);
            const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&h_lo);
            const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&h_hi);

            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(o0[nt]), "+f"(o1[nt]), "+f"(o2[nt]), "+f"(o3[nt])
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1)
            );
        }
        __syncthreads();
    }

    // 5. Write split-KV partials `part_m`, `part_l`, `part_o`
    if (tid < q_cnt) {
        const int bi = b0 + (tid >> 3);
        const int g = tid & 7;
        const size_t meta_idx = ((size_t)bi * DF2_NH + (h0 + g)) * n_splits + sp;
        part_m[meta_idx] = s_m[tid];
        part_l[meta_idx] = s_l[tid];
    }
    const size_t meta_lo = ((size_t)b0 * DF2_NH + (h0 + gid)) * n_splits + sp;
    float* dst_lo = part_o + meta_lo * DF2_HD;
    const bool has_hi = (b0 + 1) < B;
    float* dst_hi = has_hi ? (part_o + (((size_t)(b0 + 1) * DF2_NH + (h0 + gid)) * n_splits + sp) * DF2_HD) : nullptr;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int c0 = d_start + nt * 8 + tig * 2;
        dst_lo[c0]     = o0[nt];
        dst_lo[c0 + 1] = o1[nt];
        if (has_hi) {
            dst_hi[c0]     = o2[nt];
            dst_hi[c0 + 1] = o3[nt];
        }
    }
}

// DFlash2 Split-KV Reduce Pass 2: merges `n_splits` partials into `out[B, 16, 128]` (+ optional inline Q8 emit!).
// grid (B, DF2_NH = 16), block 128
extern "C" __global__ void __launch_bounds__(128) df2_block_attn_reduce(
    const float* __restrict__ part_o, // [B, 16, n_splits, 128]
    const float* __restrict__ part_m, // [B, 16, n_splits]
    const float* __restrict__ part_l, // [B, 16, n_splits]
    float* __restrict__ out,          // [B, 16, 128] (may be nullptr if out_xq != nullptr)
    int8_t* __restrict__ out_xq,      // [B, 2048] i8 or nullptr
    float* __restrict__ out_xd,       // [B, 64] f32 or nullptr
    int n_splits
) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    const size_t base_meta = ((size_t)b * DF2_NH + h) * n_splits;

    float m_max = -INFINITY;
    for (int sp = 0; sp < n_splits; ++sp) {
        m_max = fmaxf(m_max, part_m[base_meta + sp]);
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float ls = part_l[base_meta + sp];
        if (ls <= 0.0f) continue;
        const float w = expf(part_m[base_meta + sp] - m_max);
        l_sum += ls * w;
        o_sum = fmaf(part_o[(base_meta + sp) * DF2_HD + d], w, o_sum);
    }
    const float val = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
    const size_t out_off = ((size_t)b * DF2_NH + h) * DF2_HD + d;
    if (out) out[out_off] = val;
    if (out_xq) q8_emit_warp(val, out_xq, out_xd, out_off >> 5);
}

// Tap mean of 4 HC streams `streams[T, 4, D]` into slot `slot_idx` of `taps[T, 5 * D]`!
// grid (ceil(D / 256), T), block 256
extern "C" __global__ void df2_tap_streams_mean(
    const float* __restrict__ streams, // [T, 4, D]
    float* __restrict__ taps,          // [T, 5 * D]
    int slot_idx,                      // 0..4
    int D,
    int HC
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= D) return;
    const float* st = streams + (size_t)t * HC * D + d;
    float s = 0.0f;
    for (int c = 0; c < HC; ++c) s += st[c * D];
    taps[(size_t)t * (5 * D) + (size_t)slot_idx * D + d] = s / (float)HC;
}

// Initialize DFlash2 draft block FP32 hidden state `[B, D]` directly on GPU:
//   row 0 = `anchor_bf16[D]`, rows 1..B-1 = pre-cached `mask_bf16[D]` (7x less host gather & HtoD!).
// grid (ceil(B * D / 256)), block 256
extern "C" __global__ void __launch_bounds__(256) df2_init_block_embed(
    const uint16_t* __restrict__ anchor_bf16, // [D] bf16
    const uint16_t* __restrict__ mask_bf16,   // [D] bf16
    float* __restrict__ out_f32,              // [B, D] f32
    int B,
    int D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    const int b = idx / D;
    const int d = idx - b * D;
    const uint16_t bits = (b == 0) ? anchor_bf16[d] : mask_bf16[d];
    out_f32[idx] = bf16_to_f32(bits);
}

// ============================================================================
// RadixArk DFlash2 Candidate Selector (Markov Walk) + INT4-g128 Codebooks
// ============================================================================

// Symmetric INT4-g128 quantization of BF16 codebook `[rows, cols]` (cols % 128 == 0):
//   q = clamp(round(x / (amax / 7.0)) + 8, 0, 15), 8 nibbles packed per u32, FP16 scale per 128 elems.
// grid (ceil(rows * (cols / 128) / 4)), block 128 (4 warps = 4 groups/CTA)
extern "C" __global__ void __launch_bounds__(128) df2_quantize_int4_g128(
    const uint16_t* __restrict__ w_bf16,
    int rows,
    int cols,
    uint32_t* __restrict__ out_qwords,
    uint16_t* __restrict__ out_scales_f16
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_groups = cols >> 7;
    const int gidx = blockIdx.x * 4 + warp;
    if (gidx >= rows * num_groups) return;

    const int row = gidx / num_groups;
    const int grp = gidx - row * num_groups;
    const uint16_t* src = w_bf16 + (size_t)row * cols + (size_t)grp * 128 + (size_t)lane * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float local_max = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    const float amax = warp_max(local_max);
    const __half s_h = __float2half_rn(amax * (1.0f / 7.0f));
    const float s_q = __half2float(s_h);
    const float inv_s = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;

    const uint32_t q0 = (uint32_t)max(0, min(15, __float2int_rn(f0.x * inv_s) + 8));
    const uint32_t q1 = (uint32_t)max(0, min(15, __float2int_rn(f0.y * inv_s) + 8));
    const uint32_t q2 = (uint32_t)max(0, min(15, __float2int_rn(f1.x * inv_s) + 8));
    const uint32_t q3 = (uint32_t)max(0, min(15, __float2int_rn(f1.y * inv_s) + 8));
    const uint32_t lo16 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
    const uint32_t hi16 = __shfl_down_sync(0xffffffffu, lo16, 1);

    if ((lane & 1) == 0) {
        const size_t out_w = (size_t)row * (size_t)(cols >> 3) + (size_t)grp * 16 + (size_t)(lane >> 1);
        out_qwords[out_w] = lo16 | (hi16 << 16);
    }
    if (lane == 0) {
        out_scales_f16[gidx] = __half_as_ushort(s_h);
    }
}

// Merge `n_blocks * K` partial top-K candidates from `sampler_topk_p1` (64) or `gemv_q8r_subset_mma_topk16_t8` (128)
// (`K <= 32`) into global `cand_ids[T, K]` and `unary_logits[T, K]`.
// grid (T), block 256
extern "C" __global__ void __launch_bounds__(256) df2_topk_merge(
    const float* __restrict__ part_vals, // [T, n_blocks, K]
    const int* __restrict__ part_ids,    // [T, n_blocks, K]
    const int* __restrict__ row_map,     // optional [n_sub] global token ids (nullptr if full vocab or pre-mapped)
    int* __restrict__ cand_ids_out,      // [T, K]
    float* __restrict__ unary_logits_out,// [T, K]
    int n_blocks,
    int K,
    float output_multiplier,
    float pre_softcap
) {
    __shared__ float top_v[32];
    __shared__ int top_i[32];
    __shared__ float w_best_v[8];
    __shared__ int w_best_i[8];

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total = n_blocks * K;

    float lv[8];
    int li[8];
    int count = 0;
    const float* pv = part_vals + (size_t)t * total;
    const int* pi = part_ids + (size_t)t * total;
    for (int idx = tid; idx < total && count < 8; idx += 256) {
        lv[count] = pv[idx];
        li[count] = pi[idx];
        ++count;
    }

    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        int bpos = -1;
        for (int j = 0; j < count; ++j) {
            if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) {
                bv = lv[j];
                bi = li[j];
                bpos = j;
            }
        }
        float rv = bv;
        int ri = bi;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, rv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, ri, off);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0) {
            w_best_v[warp] = rv;
            w_best_i[warp] = ri;
        }
        __syncthreads();
        if (tid == 0) {
            float mv = w_best_v[0];
            int mi = w_best_i[0];
            for (int w = 1; w < 8; ++w) {
                if (w_best_v[w] > mv || (w_best_v[w] == mv && w_best_i[w] < mi)) {
                    mv = w_best_v[w];
                    mi = w_best_i[w];
                }
            }
            top_v[k] = mv;
            top_i[k] = mi;
        }
        __syncthreads();
        if (bpos >= 0 && li[bpos] == top_i[k]) {
            lv[bpos] = -INFINITY;
        }
    }

    if (tid < K) {
        float v = top_v[tid] * output_multiplier;
        if (pre_softcap > 0.0f) v = pre_softcap * tanhf(v / pre_softcap);
        int tok = top_i[tid];
        if (row_map != nullptr && tok >= 0 && tok != 0x7fffffff) {
            tok = __ldg(row_map + tok);
        }
        const size_t out_idx = (size_t)t * K + tid;
        cand_ids_out[out_idx] = tok;
        unary_logits_out[out_idx] = v;
    }
}

// RadixArk DFlash2 Candidate Selector Markov Walk (INT4-g128 codebooks, FP32 `h_sel`):
//   Walks `slot = 0..slots-1` starting from `pred_tok = anchor_token`, rescoring top-K candidates
//   with `score[c] = unary_logits[slot, c] + dot(pred_cb[pred_tok] * h_sel[slot], succ_cb[cand_ids[slot, c]])`
//   and chaining `pred_tok = chosen` to break parallel-draft independence!
// grid (1), block 512 (16 warps, 1 warp per candidate for top_k <= 16)
extern "C" __global__ void __launch_bounds__(512) df2_selector_walk_i4(
    const int* __restrict__ cand_ids,          // [slots, top_k] global token ids
    const float* __restrict__ unary_logits,    // [slots, top_k]
    const float* __restrict__ h_sel,           // [slots, rank] f32
    const uint32_t* __restrict__ pred_qwords,  // [vocab_size, rank/8] u32
    const uint16_t* __restrict__ pred_scales,  // [vocab_size, rank/128] f16
    const uint32_t* __restrict__ succ_qwords,  // [vocab_size, rank/8] u32
    const uint16_t* __restrict__ succ_scales,  // [vocab_size, rank/128] f16
    const int* __restrict__ df2_params,        // optional [4]: {pos0, ctx_start, ctx_len, anchor}
    int anchor_scalar,
    int slots,
    int top_k,
    int rank,
    int vocab_size,
    float post_softcap,
    float vl1_tau,                             // <= 0 disables adaptive VL1 cutoff (always verify all slots+1)
    int vl1_min_draft,                         // minimum draft tokens to verify when vl1_tau > 0 (e.g. 2)
    int* __restrict__ out_tokens               // [slots + 1]: tokens[0..slots-1], verify_len at [slots]
) {
    __shared__ __align__(16) float sm_ph[1024];
    __shared__ float sm_scores[32];
    __shared__ int sm_pred_tok;
    __shared__ float sm_cum_prob;
    __shared__ int sm_verify_len;
    __shared__ int sm_vl_active;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        sm_pred_tok = (df2_params != nullptr) ? df2_params[3] : anchor_scalar;
        sm_cum_prob = 1.0f;
        sm_verify_len = 1;
        sm_vl_active = 1;
    }

    for (int slot = 0; slot < slots; ++slot) {
        __syncthreads();
        const int pred_tok = sm_pred_tok;
        const size_t h_off = (size_t)slot * rank;

        if (pred_tok >= 0 && pred_tok < vocab_size) {
            const uint32_t* prow = pred_qwords + (size_t)pred_tok * (rank >> 3);
            const uint16_t* psc  = pred_scales + (size_t)pred_tok * (rank >> 7);
            for (int r = tid * 8; r < rank; r += 512 * 8) {
                const uint32_t w = __ldg(prow + (r >> 3));
                const float ps = f16_to_f32(__ldg(psc + (r >> 7)));
                const float4 h0 = *reinterpret_cast<const float4*>(h_sel + h_off + r);
                const float4 h1 = *reinterpret_cast<const float4*>(h_sel + h_off + r + 4);
                *reinterpret_cast<float4*>(sm_ph + r) = make_float4(
                    (float)((int)(w & 0xFu) - 8) * ps * h0.x,
                    (float)((int)((w >> 4) & 0xFu) - 8) * ps * h0.y,
                    (float)((int)((w >> 8) & 0xFu) - 8) * ps * h0.z,
                    (float)((int)((w >> 12) & 0xFu) - 8) * ps * h0.w
                );
                *reinterpret_cast<float4*>(sm_ph + r + 4) = make_float4(
                    (float)((int)((w >> 16) & 0xFu) - 8) * ps * h1.x,
                    (float)((int)((w >> 20) & 0xFu) - 8) * ps * h1.y,
                    (float)((int)((w >> 24) & 0xFu) - 8) * ps * h1.z,
                    (float)((int)((w >> 28) & 0xFu) - 8) * ps * h1.w
                );
            }
        } else {
            for (int r = tid; r < rank; r += 512) sm_ph[r] = 0.0f;
        }
        __syncthreads();

        const size_t c_base = (size_t)slot * top_k;
        for (int c = warp; c < top_k; c += 16) {
            const int cand_tok = __ldg(cand_ids + c_base + c);
            float acc = 0.0f;
            if (cand_tok >= 0 && cand_tok < vocab_size) {
                const uint32_t* srow = succ_qwords + (size_t)cand_tok * (rank >> 3);
                const uint16_t* ssc  = succ_scales + (size_t)cand_tok * (rank >> 7);
                for (int r = lane * 8; r < rank; r += 256) {
                    const uint32_t w = __ldg(srow + (r >> 3));
                    const float ss = f16_to_f32(__ldg(ssc + (r >> 7)));
                    const float4 ph0 = *reinterpret_cast<const float4*>(sm_ph + r);
                    const float4 ph1 = *reinterpret_cast<const float4*>(sm_ph + r + 4);
                    float g = ph0.x * (float)((int)(w & 0xFu) - 8);
                    g = fmaf(ph0.y, (float)((int)((w >> 4) & 0xFu) - 8), g);
                    g = fmaf(ph0.z, (float)((int)((w >> 8) & 0xFu) - 8), g);
                    g = fmaf(ph0.w, (float)((int)((w >> 12) & 0xFu) - 8), g);
                    g = fmaf(ph1.x, (float)((int)((w >> 16) & 0xFu) - 8), g);
                    g = fmaf(ph1.y, (float)((int)((w >> 20) & 0xFu) - 8), g);
                    g = fmaf(ph1.z, (float)((int)((w >> 24) & 0xFu) - 8), g);
                    g = fmaf(ph1.w, (float)((int)((w >> 28) & 0xFu) - 8), g);
                    acc = fmaf(g, ss, acc);
                }
            }
            const float dot = warp_sum(acc);
            if (lane == 0) {
                float s = __ldg(unary_logits + c_base + c) + dot;
                if (post_softcap > 0.0f) s = post_softcap * tanhf(s / post_softcap);
                sm_scores[c] = s;
            }
        }
        __syncthreads();

        if (warp == 0) {
            float best_val = (lane < top_k) ? sm_scores[lane] : -INFINITY;
            int best_idx = lane;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best_val, off);
                const int oi = __shfl_xor_sync(0xffffffffu, best_idx, off);
                if (ov > best_val || (ov == best_val && oi < best_idx)) {
                    best_val = ov;
                    best_idx = oi;
                }
            }
            const float ex = (lane < top_k) ? __expf(sm_scores[lane] - best_val) : 0.0f;
            const float sum_ex = warp_sum(ex);
            if (lane == 0) {
                const int chosen = cand_ids[c_base + best_idx];
                out_tokens[slot] = chosen;
                sm_pred_tok = chosen;
                if (vl1_tau > 0.0f) {
                    const float p_chosen = __fdividef(1.0f, fmaxf(sum_ex, 1.0f));
                    const float next_cum = sm_cum_prob * p_chosen;
                    sm_cum_prob = next_cum;
                    if (sm_vl_active && (slot < vl1_min_draft || next_cum >= vl1_tau)) {
                        sm_verify_len = slot + 2;
                    } else {
                        sm_vl_active = 0;
                    }
                }
            }
        }
    }
    if (tid == 0) {
        out_tokens[slots] = (vl1_tau > 0.0f) ? sm_verify_len : (slots + 1);
    }
}
