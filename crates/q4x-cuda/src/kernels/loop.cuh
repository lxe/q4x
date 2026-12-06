#pragma once
#include "common.cuh"

// ============================================================================
// Looped-Qwen4-35B-A3B Open-Channel 4-Stream Recurrent-Depth Kernels (v4)
// Matches `looped_qwen_next/loop_math.py` bit-for-bit in FP32 (`eps = 1e-6`,
// zero-centered `(1.0f + w)` per-stream RMSNorm, per-stream `rms_match`).
// ============================================================================

// Step 1 of HCWorkspaceEntry:
// Computes per-(token, stream) RMSNorm `(1 + w)` of `s_prev` -> `ns` and `anchor` -> `na`,
// plus `rms_out[(t*4 + h)*2 + 0] = rms(anchor)` and `rms_out[(t*4 + h)*2 + 1] = s_scale`
// where `s_scale = rms(anchor) / rms(ns)` (`s_hat_mode == rms_match`) or `rms(anchor)` (`mul_ref_rms`).
// grid (T, 4, 1), block 256 (D = 2048 -> 8 floats/thread)
extern "C" __global__ void __launch_bounds__(256) loop_workspace_prep(
    const float* __restrict__ anchor,   // [T, 4, 2048]
    const float* __restrict__ s_prev,   // [T, 4, 2048]
    const float* __restrict__ norm_a_w, // [4, 2048] (zero-centered: 1 + w)
    const float* __restrict__ norm_s_w, // [4, 2048] (zero-centered: 1 + w)
    float* __restrict__ ns_out,         // [T, 4, 2048]
    float* __restrict__ na_out,         // [T, 4, 2048]
    float* __restrict__ rms_out,        // [T, 4, 2] -> {rms_a, s_scale}
    int s_hat_mul_ref
) {
    __shared__ float sh[8];
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    constexpr int D = 2048;
    constexpr float EPS = 1e-6f;
    const size_t base = ((size_t)t * 4 + h) * D;
    const size_t wbase = (size_t)h * D;

    float av[8], sv[8];
    float ss_a = 0.0f, ss_s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + tid;
        const float a = anchor[base + c];
        const float s = s_prev[base + c];
        av[i] = a;
        sv[i] = s;
        ss_a = fmaf(a, a, ss_a);
        ss_s = fmaf(s, s, ss_s);
    }
    const float rms_a = sqrtf(block_sum(ss_a, sh) * (1.0f / 2048.0f) + EPS);
    const float rms_s = sqrtf(block_sum(ss_s, sh) * (1.0f / 2048.0f) + EPS);
    const float inv_a = 1.0f / rms_a;
    const float inv_s = 1.0f / rms_s;

    float ss_ns = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + tid;
        const float ns = sv[i] * inv_s * (1.0f + norm_s_w[wbase + c]);
        const float na = av[i] * inv_a * (1.0f + norm_a_w[wbase + c]);
        ns_out[base + c] = ns;
        na_out[base + c] = na;
        ss_ns = fmaf(ns, ns, ss_ns);
    }
    const float rms_ns = s_hat_mul_ref ? 1.0f : sqrtf(block_sum(ss_ns, sh) * (1.0f / 2048.0f) + EPS);
    if (tid == 0) {
        const size_t ro = ((size_t)t * 4 + h) * 2;
        rms_out[ro + 0] = rms_a;
        rms_out[ro + 1] = s_hat_mul_ref ? rms_a : (rms_a / rms_ns);
    }
}

// Elementwise add `dst[i] += src[i]` (used to sum `mid_s + mid_a` of shape `[T, rank]`).
// grid (ceil(n / 256)), block 256
extern "C" __global__ void __launch_bounds__(256) loop_add_inplace(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// Step 2 of HCWorkspaceEntry:
// `out = anchor + gs_eff * (ns * s_scale - anchor) + gm_eff * (delta * d_scale)`
// where `d_scale = rms_a / rms(delta)` if `delta_rms_match != 0` else `1.0f`.
// grid (T, 4, 1), block 256
extern "C" __global__ void __launch_bounds__(256) loop_workspace_apply(
    const float* __restrict__ anchor,  // [T, 4, 2048]
    const float* __restrict__ ns,      // [T, 4, 2048]
    const float* __restrict__ delta,   // [T, 4, 2048]
    const float* __restrict__ rms_in,  // [T, 4, 2]
    const float* __restrict__ gs_eff,  // [4, 2048]
    const float* __restrict__ gm_eff,  // [4, 2048]
    float* __restrict__ out,           // [T, 4, 2048]
    int delta_rms_match
) {
    __shared__ float sh[8];
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    constexpr int D = 2048;
    constexpr float EPS = 1e-6f;
    const size_t base = ((size_t)t * 4 + h) * D;
    const size_t wbase = (size_t)h * D;
    const size_t ro = ((size_t)t * 4 + h) * 2;
    const float rms_a = rms_in[ro + 0];
    const float s_scale = rms_in[ro + 1];

    float dv[8];
    float ss_d = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + tid;
        const float d = delta[base + c];
        dv[i] = d;
        ss_d = fmaf(d, d, ss_d);
    }
    const float d_scale = delta_rms_match
        ? (rms_a / sqrtf(block_sum(ss_d, sh) * (1.0f / 2048.0f) + EPS))
        : 1.0f;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + tid;
        const float a = anchor[base + c];
        const float s_hat = ns[base + c] * s_scale;
        const float gs = gs_eff[wbase + c];
        const float gm = gm_eff[wbase + c];
        out[base + c] = fmaf(gm, dv[i] * d_scale, fmaf(gs, s_hat - a, a));
    }
}

// Step 1 of HCCrossPassMixer:
// Grouped per-stream RMSNorm `(1 + w)` with `eps = 1e-6`.
// grid (T, 4, 1), block 256
extern "C" __global__ void __launch_bounds__(256) loop_grouped_rmsnorm(
    const float* __restrict__ x,      // [T, 4, 2048]
    const float* __restrict__ norm_w, // [4, 2048] (zero-centered: 1 + w)
    float* __restrict__ out           // [T, 4, 2048]
) {
    __shared__ float sh[8];
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    constexpr int D = 2048;
    constexpr float EPS = 1e-6f;
    const size_t base = ((size_t)t * 4 + h) * D;
    const size_t wbase = (size_t)h * D;

    float xv[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + tid;
        const float v = x[base + c];
        xv[i] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, sh) * (1.0f / 2048.0f) + EPS);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + tid;
        out[base + c] = xv[i] * inv * (1.0f + norm_w[wbase + c]);
    }
}

// Step 2 of HCCrossPassMixer:
// `x = one_plus_dk * x + gamma * (delta * d_scale)` (in-place on `x`).
// grid (T, 4, 1), block 256
extern "C" __global__ void __launch_bounds__(256) loop_mixer_apply(
    float* __restrict__ x,                 // [T, 4, 2048] in/out
    const float* __restrict__ delta,       // [T, 4, 2048]
    const float* __restrict__ one_plus_dk, // [4, 2048]
    const float* __restrict__ gamma,       // [4, 2048]
    int delta_rms_match
) {
    __shared__ float sh[8];
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    constexpr int D = 2048;
    constexpr float EPS = 1e-6f;
    const size_t base = ((size_t)t * 4 + h) * D;
    const size_t wbase = (size_t)h * D;

    float xv[8], dv[8];
    float ss_x = 0.0f, ss_d = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + tid;
        const float v = x[base + c];
        const float d = delta[base + c];
        xv[i] = v;
        dv[i] = d;
        ss_x = fmaf(v, v, ss_x);
        ss_d = fmaf(d, d, ss_d);
    }
    float d_scale = 1.0f;
    if (delta_rms_match) {
        const float rms_x = sqrtf(block_sum(ss_x, sh) * (1.0f / 2048.0f) + EPS);
        const float rms_d = sqrtf(block_sum(ss_d, sh) * (1.0f / 2048.0f) + EPS);
        d_scale = rms_x / rms_d;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + tid;
        x[base + c] = fmaf(gamma[wbase + c], dv[i] * d_scale, one_plus_dk[wbase + c] * xv[i]);
    }
}

// Optional ratio-preserving LoopCD-Hidden across all 4 Hyper-Connection streams (in-place on `m_final`):
// `h = m_final + omega * (m_final - m_ref)`
// `m_final = h * (rms(m_final) / rms(h))` per (token, stream)
// grid (T, 4, 1), block 256
extern "C" __global__ void __launch_bounds__(256) loop_cd_hidden(
    float* __restrict__ m_final,      // [T, 4, 2048] in/out
    const float* __restrict__ m_ref,  // [T, 4, 2048]
    float omega
) {
    __shared__ float sh[8];
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    constexpr int D = 2048;
    constexpr float EPS = 1e-6f;
    const size_t base = ((size_t)t * 4 + h) * D;

    float hv[8];
    float ss_f = 0.0f, ss_h = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + tid;
        const float ff = m_final[base + c];
        const float rf = m_ref[base + c];
        const float y = fmaf(omega, ff - rf, ff);
        hv[i] = y;
        ss_f = fmaf(ff, ff, ss_f);
        ss_h = fmaf(y, y, ss_h);
    }
    const float ratio = sqrtf(block_sum(ss_f, sh) * (1.0f / 2048.0f) + EPS)
                      / sqrtf(block_sum(ss_h, sh) * (1.0f / 2048.0f) + EPS);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 256 + tid;
        m_final[base + c] = hv[i] * ratio;
    }
}
