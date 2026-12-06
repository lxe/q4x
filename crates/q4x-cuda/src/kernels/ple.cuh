// Qwen4-35B-A3B Layer-1 Per-Layer Embedding (PLE) Post-Ops.
//
// Exact forward equations (verified against qwen4exp.cpp & exllamav3/modules/ple.py):
//   Input:
//     emb:     [T, 2048] BF16 (host-gathered from 128-shard lossless BF16 N-gram table)
//     streams: [T, 4, 2048] FP32 (output of Layer 0, before Layer 1 attn_hyper_connection)
//   Projections (computed via BF16 GEMV / cuBLAS BF16 GEMM):
//     key   = emb @ key_proj^T     -> [T, 8192] FP32
//     value = emb @ value_proj^T   -> [T, 2048] FP32
//   Post-ops (this file):
//     1. k_norm[t, c, :] = rms_norm(key[t, c, :]) * (1.0 + norm_key[c, :])
//     2. q_norm[t, c, :] = rms_norm(streams[t, c, :]) * (1.0 + norm_query[c, :])
//     3. s[t, c]         = dot(k_norm[t, c], q_norm[t, c]) / sqrt(D)
//     4. gate[t, c]      = sigmoid(copysign(sqrt(max(|s[t, c]|, 1e-6)), s[t, c]))
//     5. gated[t, c, d]  = value[t, d] * gate[t, c]
//     6. conv_in[t, c,:] = rms_norm(gated[t, c, :]) * (1.0 + norm_conv[c, :])
//     7. Depthwise dilated causal conv1d (kernel=4, dilation=ngram_size=3, hist_len=9):
//        conv_out[t, ch] = silu(sum_{k=0..3} conv1d_w[ch, k] * conv_in[t - (3 - k)*3, ch])
//        where negative indices read from ple_hist[ch, 9 + idx]
//     8. streams[t, c, d] += gated[t, c, d] + conv_out[t, c*D + d]
//     9. Update ple_hist[ch, 0..9] (and optionally snapshot per-token histories for spec rollback!)
#pragma once

#include "common.cuh"

constexpr int PLE_KERN = 4;
constexpr int PLE_DIL = 3;
constexpr int PLE_HIST = (PLE_KERN - 1) * PLE_DIL; // 9

// Fused Steps 1..6: grouped norm on key & query -> signed-sqrt sigmoid gate -> broadcast value*gate
// -> grouped norm on gated -> writes `gated` [T, HCD] and `conv_in` [T, HCD].
// grid (T, HC), block 256
extern "C" __global__ void ple_gate_and_norm(
    const float* __restrict__ key,           // [T, HC, D]
    const float* __restrict__ value,         // [T, D]
    const float* __restrict__ streams,       // [T, HC, D]
    const uint16_t* __restrict__ norm_key,   // [HC, D] bf16
    const uint16_t* __restrict__ norm_query, // [HC, D] bf16
    const uint16_t* __restrict__ norm_conv,  // [HC, D] bf16
    float* __restrict__ gated_out,           // [T, HC, D] f32
    float* __restrict__ conv_in_out,         // [T, HC, D] f32
    int D,
    int HC,
    float eps
) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int c = blockIdx.y;
    const size_t base = ((size_t)t * HC + c) * D;
    const float* kp = key + base;
    const float* qp = streams + base;
    const float* vp = value + (size_t)t * D;
    const uint16_t* wk = norm_key + (size_t)c * D;
    const uint16_t* wq = norm_query + (size_t)c * D;
    const uint16_t* wc = norm_conv + (size_t)c * D;

    // Pass 1: RMS square sums for key, query, and value
    float sk2 = 0.0f, sq2 = 0.0f, sv2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float kv = kp[d], qv = qp[d], vv = vp[d];
        sk2 += kv * kv;
        sq2 += qv * qv;
        sv2 += vv * vv;
    }
    sk2 = block_sum(sk2, sh);
    sq2 = block_sum(sq2, sh);
    sv2 = block_sum(sv2, sh);

    const float inv_k = rsqrtf(sk2 / (float)D + eps);
    const float inv_q = rsqrtf(sq2 / (float)D + eps);

    // Pass 2: dot product of normalized key & query
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float kn = kp[d] * inv_k * (1.0f + bf16_to_f32(wk[d]));
        float qn = qp[d] * inv_q * (1.0f + bf16_to_f32(wq[d]));
        dot = fmaf(kn, qn, dot);
    }
    dot = block_sum(dot, sh);

    // Signed-sqrt sigmoid gate
    const float s = dot * rsqrtf((float)D);
    const float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(s), 1e-6f)), s);
    const float gate = sigmoidf(signed_sqrt);

    // Notice gated[d] = value[d] * gate, so mean(gated^2) = gate^2 * mean(value^2)!
    const float inv_g = rsqrtf((gate * gate) * (sv2 / (float)D) + eps);

    float* go = gated_out + base;
    float* co = conv_in_out + base;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float gv = vp[d] * gate;
        go[d] = gv;
        co[d] = gv * inv_g * (1.0f + bf16_to_f32(wc[d]));
    }
}

// Steps 7 & 8: Dilated depthwise causal conv1d (kernel=4, dilation=3, hist=9) + silu + residual add
// into streams[t, ch] += gated[t, ch] + silu(conv).
// grid (ceil(T * HCD / 256)), block 256
extern "C" __global__ void ple_dilated_conv_residual(
    const float* __restrict__ history,    // [HCD, PLE_HIST] f32
    const float* __restrict__ conv_in,    // [T, HCD] f32
    const uint16_t* __restrict__ conv_w,  // [HCD, PLE_KERN] bf16
    const float* __restrict__ gated,      // [T, HCD] f32
    float* __restrict__ streams,          // [T, HCD] f32 (updated in place)
    int T,
    int HCD
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)T * HCD) return;
    const int t = (int)(idx / HCD);
    const int ch = (int)(idx % HCD);

    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < PLE_KERN; ++k) {
        const int p = t - (PLE_KERN - 1 - k) * PLE_DIL; // t-9, t-6, t-3, t
        const float x = (p >= 0)
            ? conv_in[(size_t)p * HCD + ch]
            : history[(size_t)ch * PLE_HIST + (PLE_HIST + p)];
        const float w = bf16_to_f32(conv_w[(size_t)ch * PLE_KERN + k]);
        sum = fmaf(x, w, sum);
    }
    streams[idx] += gated[idx] + siluf(sum);
}

// Step 9: Advance PLE dilated conv history by T tokens, optionally recording per-token snapshots
// `snap[t, HCD, PLE_HIST]` for O(1) speculative rollback!
// grid (ceil(HCD / 256)), block 256
extern "C" __global__ void ple_history_advance(
    float* __restrict__ history,       // [HCD, PLE_HIST] f32
    const float* __restrict__ conv_in, // [T, HCD] f32
    float* __restrict__ snap,          // [T, HCD, PLE_HIST] f32 or nullptr
    int T,
    int HCD
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= HCD) return;
    float h0[PLE_HIST];
#pragma unroll
    for (int r = 0; r < PLE_HIST; ++r) {
        h0[r] = history[(size_t)ch * PLE_HIST + r];
    }
    if (snap) {
        for (int t = 0; t < T; ++t) {
            float* out = snap + ((size_t)t * HCD + ch) * PLE_HIST;
#pragma unroll
            for (int r = 0; r < PLE_HIST; ++r) {
                int p = t + 1 - PLE_HIST + r;
                out[r] = (p >= 0) ? conv_in[(size_t)p * HCD + ch] : h0[PLE_HIST + p];
            }
        }
    }
    float* dst = history + (size_t)ch * PLE_HIST;
#pragma unroll
    for (int r = 0; r < PLE_HIST; ++r) {
        int p = T - PLE_HIST + r;
        dst[r] = (p >= 0) ? conv_in[(size_t)p * HCD + ch] : h0[PLE_HIST + p];
    }
}

// Unpack raw Q8_0 PLE rows ([T, D/32] x 34B: 2B f16 scale + 32B i8 qs) directly to FP32!
// Eliminates the ~500 us scalar CPU Q8_0 -> f32 -> bf16 dequant loop on every decode step.
// grid (T * (D / 32)), block 32
extern "C" __global__ void ple_q8_to_f32(
    const uint8_t* __restrict__ in_q8,
    float* __restrict__ out_f32,
    int n_blocks
) {
    const int blk = blockIdx.x;
    if (blk >= n_blocks) return;
    const int lane = threadIdx.x;
    const uint8_t* bp = in_q8 + (size_t)blk * 34u;
    const uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
    const float d = f16_to_f32(d_bits);
    const int8_t q = (int8_t)bp[2 + lane];
    out_f32[(size_t)blk * 32u + lane] = (float)q * d;
}
