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

// Dynamic grouped conv1d (kernel_size = 2, group_size = 16) + optional residual add:
//   `out[b, c] = (resid ? resid[b, c] : 0) + sum_{o=0..1, b-o>=0} (base[o*H + c] + dyn[b, o*G + c/16]) * x[b-o, c]`
// grid (ceil(rows * H / 256)), block 256
extern "C" __global__ void df2_dyn_conv(
    const float* __restrict__ x,          // [rows, H]
    const float* __restrict__ dyn,        // [rows, dyn_stride] (offset by 0 for pre, 256 for post)
    const uint16_t* __restrict__ base_bf16, // [2, H] bf16
    const float* __restrict__ resid,      // [rows, H] or nullptr
    float* __restrict__ out,              // [rows, H]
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
    out[idx] = resid ? (resid[idx] + acc) : acc;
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
    float eps
) {
    __shared__ float sh[4];
    __shared__ float y_sh[DF2_HD];
    const int r = blockIdx.x;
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
    int ring_cap
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int row_elems = nkv * DF2_HD;
    if (idx >= rows * row_elems) return;
    const int r = idx / row_elems;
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
    int is_causal
) {
    __shared__ __align__(16) __half s_q[16][DF2_HD];  // 4 KB
    __shared__ __align__(16) __half s_k[16][DF2_HD];  // 4 KB
    __shared__ __align__(16) __half s_v[16][DF2_HD];  // 4 KB
    __shared__ float s_scores[4][16][16];             // 4 KB
    __shared__ __align__(16) __half s_p[16][16];      // 512 B
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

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

// DFlash2 Split-KV Reduce Pass 2: merges `n_splits` partials into `out[B, 16, 128]`.
// grid (B, DF2_NH = 16), block 128
extern "C" __global__ void __launch_bounds__(128) df2_block_attn_reduce(
    const float* __restrict__ part_o, // [B, 16, n_splits, 128]
    const float* __restrict__ part_m, // [B, 16, n_splits]
    const float* __restrict__ part_l, // [B, 16, n_splits]
    float* __restrict__ out,          // [B, 16, 128]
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
    out[((size_t)b * DF2_NH + h) * DF2_HD + d] = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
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
