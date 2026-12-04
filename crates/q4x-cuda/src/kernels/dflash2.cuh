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
// grid (rows, n_heads), block 128
extern "C" __global__ void df2_norm_rope(
    const float* __restrict__ in,       // [rows, n_heads * 128]
    const uint16_t* __restrict__ nw,    // [128] bf16
    float* __restrict__ out,            // [rows, n_heads * 128] (or ring cache if ring_cap > 0)
    int pos0,
    int n_heads,
    int ring_cap,                       // 0 = contiguous [rows, n_heads, 128]; >0 = ring[(pos0+r)%ring_cap]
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
    const double inv_f = pow((double)theta, -(double)(2 * pair) / (double)DF2_HD);
    double ang = (double)(pos0 + r) * inv_f;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);
    float s, c;
    sincosf((float)ang, &s, &c);
    const float rot = (d < 64) ? (y * c - y_sh[d + 64] * s) : (y * c + y_sh[d - 64] * s);

    const int dst_row = (ring_cap > 0) ? ((pos0 + r) % ring_cap) : r;
    out[((size_t)dst_row * n_heads + h) * DF2_HD + d] = rot;
}

// Copy V rows into DFlash2 sliding-window ring cache
// grid (ceil(rows * nkv * 128 / 256)), block 256
extern "C" __global__ void df2_store_v_ring(
    const float* __restrict__ v_in,
    float* __restrict__ v_ring,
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
    v_ring[(size_t)dst_row * row_elems + col] = v_in[idx];
}

// DFlash2 Block-Size-8 Attention (attends to `n_ctx` sliding-window context K/V in ring +
// `B` current block K/V bidirectionally within the draft block!).
// grid (B, DF2_NH = 16), block 128
extern "C" __global__ void df2_block_attn(
    const float* __restrict__ q_blk,   // [B, 16, 128]
    const float* __restrict__ k_ring,  // [ring_cap, 2, 128]
    const float* __restrict__ v_ring,  // [ring_cap, 2, 128]
    const float* __restrict__ k_blk,   // [B, 2, 128]
    const float* __restrict__ v_blk,   // [B, 2, 128]
    float* __restrict__ out,           // [B, 16, 128]
    int ctx_start,                     // oldest valid position in ring
    int ctx_len,                       // number of context positions in ring (<= window)
    int ring_cap,
    int B
) {
    __shared__ float sh[4];
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    const int kvh = h / DF2_GQA;
    const float scale = rsqrtf((float)DF2_HD);
    const float qv = q_blk[((size_t)b * DF2_NH + h) * DF2_HD + d] * scale;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_i = 0.0f;

    // 1. Attend over sliding-window context K/V
    for (int i = 0; i < ctx_len; ++i) {
        const int slot = (ctx_start + i) % ring_cap;
        const size_t off = ((size_t)slot * DF2_NKV + kvh) * DF2_HD + d;
        float dot = warp_sum(qv * k_ring[off]);
        if ((d & 31) == 0) sh[d >> 5] = dot;
        __syncthreads();
        const float score = sh[0] + sh[1] + sh[2] + sh[3];
        __syncthreads();
        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        const float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        o_i = o_i * alpha + p * v_ring[off];
        m_i = m_new;
    }

    // 2. Attend bidirectionally over all B positions of the current draft block
    for (int j = 0; j < B; ++j) {
        const size_t off = ((size_t)j * DF2_NKV + kvh) * DF2_HD + d;
        float dot = warp_sum(qv * k_blk[off]);
        if ((d & 31) == 0) sh[d >> 5] = dot;
        __syncthreads();
        const float score = sh[0] + sh[1] + sh[2] + sh[3];
        __syncthreads();
        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        const float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        o_i = o_i * alpha + p * v_blk[off];
        m_i = m_new;
    }

    out[((size_t)b * DF2_NH + h) * DF2_HD + d] = (l_i > 0.0f) ? (o_i / l_i) : 0.0f;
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
