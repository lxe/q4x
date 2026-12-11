// Qwen4-35B-A3B Qwen Sparse Attention (QSA) + 4-Head MQA Indexer + Split-KV Verify Attention.
//
// Exact architecture (verified against qwen4exp.cpp & exllamav3/modules/qsa_indexer.py):
//   - Main attention: 16 Q heads, 2 KV heads (GQA ratio 8), head_dim = 256, partial RoPE = 64
//     (split-half pairs (i, i+32), theta = 1e7).
//   - `q_proj` outputs [T, 8192] = 16 heads * [Q_h (256), gate_h (256)] interleaved!
//   - `q_norm` [256] and `k_norm` [256] have `constant_bias = 1.0` (`(1 + w) * rms_norm`).
//   - KV Cache supports BOTH:
//       kv_mode == 0: FP16 KV (`__half`, [max_ctx, 2, 256])
//       kv_mode == 1: INT8 symmetric per-(pos, head) KV (`int8_t` [max_ctx, 2, 256] + `__half` scale [max_ctx, 2])
//                     -> 1.008 B/elem (11.5 GB at 1M context, 7 mantissa bits!)
//   - 4-head MQA Indexer (`compress_ratio = 4`, `budget = 2048` -> `top_blocks = 512`, `idx_dim = 128`):
//       `index_qk_proj` [T, 640] = 4 Q heads (512) + 1 raw K head (128).
//       `q_layernorm` [128] & `k_layernorm` [128] have `constant_bias = 1.0`!
//       Raw K is cached in FP16; every complete 4-token block `[4b..4b+3]` is mean-pooled in FP32,
//       RMSNorm'd (`1+w`), and partial-RoPE'd (`rot=64`) at block start `4*b` -> cached in `pooled_k[b]`.
//       Score(t, b) = sum_{h=0..3} max(0, dot(iq[t, h], pooled_k[b])) / sqrt(128).
//       When `n_complete(pos) <= 512`, attend densely to `0..=pos`; otherwise select top-512 blocks
//       + always attend to the incomplete tail `[4*n_complete ..= pos]`.
//   - Split-KV multi-query attention (`M=1..16` & prefill): splits KV range across `n_splits` blocks
//     per `(token, q_head)` to keep all 82 SMs on RTX 3090 busy, then reduces + applies `sigmoid(gate_h)`!
#pragma once

#include "common.cuh"

constexpr int QSA_NH = 16;
constexpr int QSA_NKV = 2;
constexpr int QSA_GQA = QSA_NH / QSA_NKV; // 8
constexpr int QSA_HD = 256;
constexpr int QSA_ROT = 64;
constexpr int QSA_ROT_HALF = 32;

constexpr int QSA_IDX_NH = 4;
constexpr int QSA_IDX_HD = 128;
constexpr int QSA_POOL = 4;
constexpr int QSA_TOP_BLOCKS = 512; // budget 2048 / compress_ratio 4

// Exact OCP/NVFP4 E2M1 4-bit float encode & decode (`±{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`).
__device__ __forceinline__ uint8_t f32_to_e2m1(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t mag = (a < 0.25f) ? 0u
                : (a < 0.75f) ? 1u
                : (a < 1.25f) ? 2u
                : (a < 1.75f) ? 3u
                : (a < 2.50f) ? 4u
                : (a < 3.50f) ? 5u
                : (a < 5.00f) ? 6u
                :               7u;
    return sign | mag;
}

__device__ __forceinline__ float e2m1_to_f32(uint8_t code) {
    const uint32_t m = code & 7u;
    // Exact E2M1 magnitudes: 0->0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0
    float v = (m <= 4u) ? (0.5f * (float)m)
            : (m == 5u) ? 3.0f
            : (m == 6u) ? 4.0f
            :             6.0f;
    return (code & 8u) ? -v : v;
}

// Pure-ALU branchless OCP/NVFP4 E2M1 -> IEEE-754 FP16 bit conversion (ZERO constant-cache serialization!).
//   Exact mapping: m=0 -> 0x0000; m=1 -> 0x3800 (0.5); m=2..7 -> 0x3800 + (m << 9) (1.0,1.5,2.0,3.0,4.0,6.0)!
__device__ __forceinline__ uint32_t e2m1_to_f16_bits(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t mag = (m > 1u) ? (0x3800u + (m << 9)) : (m * 0x3800u);
    return mag | ((c & 8u) << 12);
}

__device__ __forceinline__ __half2 e2m1_byte_to_h2(uint32_t b) {
    const uint32_t packed = e2m1_to_f16_bits(b & 15u) | (e2m1_to_f16_bits((b >> 4) & 15u) << 16);
    return *reinterpret_cast<const __half2*>(&packed);
}

// Exact branchless INT8x2 -> __half2 conversion via byte bias (`^0x80`) + FP16 1024+b - 1152.
__device__ __forceinline__ __half2 i8x2_to_h2_qsa(uint32_t u, uint32_t sel) {
    const uint32_t r = __byte_perm(u, 0x64646464u, sel);
    const __half2 h = *reinterpret_cast<const __half2*>(&r);
    return __hsub2(h, __half2half2(__ushort_as_half((unsigned short)0x6480)));
}

// Warp-coalesced 16-row K & V tile loader into FP16 shared memory (`s_k[16][256]`, `s_v[16][256]`)!
//   Each warp loads 1 full 256-dim KV row per iteration (4 iterations across 4 warps = 16 rows):
//   - NVFP4 (`kv_mode == 2`): 128B coalesced `uint32_t` warp load + pure-ALU `e2m1_byte_to_h2` + `__hmul2` + `uint4` smem store!
//   - INT8  (`kv_mode == 1`): 256B coalesced `uint2` warp load + FP16 scale + `uint4` smem store!
//   - FP16  (`kv_mode == 0`): 512B coalesced `uint4` warp load + `uint4` smem store!
template <int S_STRIDE = QSA_HD>
__device__ __forceinline__ void qsa_load_kv_tile16(
    __half (*s_k)[S_STRIDE],
    __half (*s_v)[S_STRIDE],
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int* __restrict__ my_sel, // nullptr for dense
    int base,
    int k_rem,
    int kvh,
    int kv_mode,
    int warp,
    int lane
) {
    const int d8 = lane << 3;     // 0, 8, ..., 248 (8 elements/thread)
    const int d_grp = lane >> 1;  // 0..15 (exact NVFP4 16-elem scale group!)
    const uint32_t* kc_u32 = reinterpret_cast<const uint32_t*>(k_cache);
    const uint32_t* vc_u32 = reinterpret_cast<const uint32_t*>(v_cache);
    const uint2* kc_u2 = reinterpret_cast<const uint2*>(k_cache);
    const uint2* vc_u2 = reinterpret_cast<const uint2*>(v_cache);
    const uint4* kc_u4 = reinterpret_cast<const uint4*>(k_cache);
    const uint4* vc_u4 = reinterpret_cast<const uint4*>(v_cache);

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int ki = warp + (it << 2);
        if (ki < k_rem) {
            const int kp = my_sel ? __ldg(&my_sel[base + ki]) : (base + ki);
            const size_t row = (size_t)kp * QSA_NKV + kvh;
            if (kv_mode == 2) {
                const uint32_t kb4 = __ldg(&kc_u32[row * 32 + lane]);
                const uint32_t vb4 = __ldg(&vc_u32[row * 32 + lane]);
                const __half2 sk2 = __half2half2(__ldg(&k_scales[row * 16 + d_grp]));
                const __half2 sv2 = __half2half2(__ldg(&v_scales[row * 16 + d_grp]));

                const __half2 kh0 = __hmul2(e2m1_byte_to_h2(kb4), sk2);
                const __half2 kh1 = __hmul2(e2m1_byte_to_h2(kb4 >> 8), sk2);
                const __half2 kh2 = __hmul2(e2m1_byte_to_h2(kb4 >> 16), sk2);
                const __half2 kh3 = __hmul2(e2m1_byte_to_h2(kb4 >> 24), sk2);
                *reinterpret_cast<uint4*>(&s_k[ki][d8]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&kh0),
                    *reinterpret_cast<const uint32_t*>(&kh1),
                    *reinterpret_cast<const uint32_t*>(&kh2),
                    *reinterpret_cast<const uint32_t*>(&kh3)
                );

                const __half2 vh0 = __hmul2(e2m1_byte_to_h2(vb4), sv2);
                const __half2 vh1 = __hmul2(e2m1_byte_to_h2(vb4 >> 8), sv2);
                const __half2 vh2 = __hmul2(e2m1_byte_to_h2(vb4 >> 16), sv2);
                const __half2 vh3 = __hmul2(e2m1_byte_to_h2(vb4 >> 24), sv2);
                *reinterpret_cast<uint4*>(&s_v[ki][d8]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&vh0),
                    *reinterpret_cast<const uint32_t*>(&vh1),
                    *reinterpret_cast<const uint32_t*>(&vh2),
                    *reinterpret_cast<const uint32_t*>(&vh3)
                );
            } else if (kv_mode == 1) {
                const __half2 sk2 = __half2half2(__ldg(&k_scales[row]));
                const __half2 sv2 = __half2half2(__ldg(&v_scales[row]));
                const uint2 k8 = __ldg(&kc_u2[row * 32 + lane]);
                const uint2 v8 = __ldg(&vc_u2[row * 32 + lane]);
                const uint32_t ku0 = k8.x ^ 0x80808080u, ku1 = k8.y ^ 0x80808080u;
                const uint32_t vu0 = v8.x ^ 0x80808080u, vu1 = v8.y ^ 0x80808080u;
                const __half2 kh0 = __hmul2(i8x2_to_h2_qsa(ku0, 0x4140u), sk2);
                const __half2 kh1 = __hmul2(i8x2_to_h2_qsa(ku0, 0x4342u), sk2);
                const __half2 kh2 = __hmul2(i8x2_to_h2_qsa(ku1, 0x4140u), sk2);
                const __half2 kh3 = __hmul2(i8x2_to_h2_qsa(ku1, 0x4342u), sk2);
                *reinterpret_cast<uint4*>(&s_k[ki][d8]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&kh0),
                    *reinterpret_cast<const uint32_t*>(&kh1),
                    *reinterpret_cast<const uint32_t*>(&kh2),
                    *reinterpret_cast<const uint32_t*>(&kh3)
                );
                const __half2 vh0 = __hmul2(i8x2_to_h2_qsa(vu0, 0x4140u), sv2);
                const __half2 vh1 = __hmul2(i8x2_to_h2_qsa(vu0, 0x4342u), sv2);
                const __half2 vh2 = __hmul2(i8x2_to_h2_qsa(vu1, 0x4140u), sv2);
                const __half2 vh3 = __hmul2(i8x2_to_h2_qsa(vu1, 0x4342u), sv2);
                *reinterpret_cast<uint4*>(&s_v[ki][d8]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&vh0),
                    *reinterpret_cast<const uint32_t*>(&vh1),
                    *reinterpret_cast<const uint32_t*>(&vh2),
                    *reinterpret_cast<const uint32_t*>(&vh3)
                );
            } else {
                *reinterpret_cast<uint4*>(&s_k[ki][d8]) = __ldg(&kc_u4[row * 32 + lane]);
                *reinterpret_cast<uint4*>(&s_v[ki][d8]) = __ldg(&vc_u4[row * 32 + lane]);
            }
        } else {
            *reinterpret_cast<uint4*>(&s_k[ki][d8]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_v[ki][d8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// Precomputed double-precision inv_freq = 1e7^(-2*i / 64) for Qwen4 QSA partial RoPE (ZERO FP64 pow() calls!)
__device__ __constant__ double QSA_INV_FREQ_1E7[32] = {
    1.0000000000000000e+00, 6.0429639023813275e-01, 3.6517412725483770e-01, 2.2067340690845900e-01,
    1.3335214321633240e-01, 8.0584218776148188e-02, 4.8696752516586307e-02, 2.9427271762092817e-02,
    1.7782794100389229e-02, 1.0746078283213176e-02, 6.4938163157621125e-03, 3.9241897584845360e-03,
    2.3713737056616554e-03, 1.4330125702369628e-03, 8.6596432336006535e-04, 5.2329911468149468e-04,
    3.1622776601683794e-04, 1.9109529749704407e-04, 1.1547819846894583e-04, 6.9783058485986646e-05,
    4.2169650342858226e-05, 2.5482967479793464e-05, 1.5399265260594920e-05, 9.3057204092969900e-06,
    5.6234132519034912e-06, 3.3982083289425590e-06, 2.0535250264571461e-06, 1.2409377607517195e-06,
    7.4989420933245588e-07, 4.5315836376008180e-07, 2.7384196342643612e-07, 1.6548170999431816e-07,
};

// Compute partial RoPE cos/sin for angle = pos * theta^(-2*i / 64) in double precision (no 1M-ctx drift)
__device__ __forceinline__ void qsa_rope_sincos(int pos, int i, float theta, float& c, float& s) {
    const double inv = (theta == 1.0e7f)
        ? QSA_INV_FREQ_1E7[i]
        : pow((double)theta, -(double)(2 * i) / (double)QSA_ROT);
    double ang = (double)pos * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);
    sincosf((float)ang, &s, &c);
}

// Exact Qwen4 interleaved 3D M-RoPE (`mrope_section = [11, 11, 10]`):
//   H (axis 1): pair % 3 == 1 (11 pairs: 1, 4, ..., 31)
//   W (axis 2): pair % 3 == 2 && pair < 30 (10 pairs: 2, 5, ..., 29)
//   T (axis 0): remaining 11 pairs (0, 3, ..., 30)
__device__ __forceinline__ int qsa_mrope_pos(
    int t, int pair, int rope_pos0, const int* __restrict__ mrope_pos
) {
    if (!mrope_pos) return rope_pos0 + t;
    const int rem = pair % 3;
    const int axis = (rem == 1) ? 1 : ((rem == 2 && pair < 30) ? 2 : 0);
    return mrope_pos[(size_t)t * 3 + axis];
}

// Prepare Q: extract Q_h from interleaved [T, 16, 2, 256], apply RMSNorm(1+w) + 64-dim split-half RoPE/M-RoPE,
// and write contiguous `q_out [T, 16, 256]` (f32). Gate stays in `q_full` for fused output gating!
// When `pos_ptr != nullptr`, reads `pos0 = pos_ptr[0]` and `rope_delta = pos_ptr[2]`.
// When `mrope_pos != nullptr`, uses per-token `[T, 3]` (T, H, W) positions directly!
// grid (T, QSA_NH = 16), block 256
extern "C" __global__ void qsa_prep_q(
    const float* __restrict__ q_full,   // [T, 8192] f32 (interleaved Q_h, gate_h)
    const uint16_t* __restrict__ q_nw,  // [256] bf16
    float* __restrict__ q_out,          // [T, 16, 256] f32
    int pos0,
    const int* __restrict__ pos_ptr,    // optional device [pos0, active_t, rope_delta] for CUDA Graph capture
    int rope_delta,
    const int* __restrict__ mrope_pos,  // optional [T, 3] i32 (T, H, W)
    float theta,
    float eps
) {
    if (pos_ptr) {
        pos0 = pos_ptr[0];
        rope_delta = pos_ptr[2];
    }
    const int rope_pos0 = pos0 + rope_delta;
    __shared__ float sh[8];
    volatile float* vsh = sh;
    __shared__ float q_rot[QSA_ROT];
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    const float* q_in = q_full + (size_t)t * (QSA_NH * 2 * QSA_HD) + (size_t)h * (2 * QSA_HD);

    const float v = q_in[d];
    float ss = warp_sum(v * v);
    if ((d & 31) == 0) vsh[d >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    if (d < 8) tot = vsh[d];
    if (d < 32) {
        tot = warp_sum(tot);
        if (d == 0) vsh[0] = tot;
    }
    __syncthreads();
    const float inv = rsqrtf(vsh[0] / (float)QSA_HD + eps);
    float y = v * inv * (1.0f + bf16_to_f32(q_nw[d]));

    if (d < QSA_ROT) q_rot[d] = y;
    __syncthreads();

    if (d < QSA_ROT) {
        const int pair = d & (QSA_ROT_HALF - 1);
        const int rpos = qsa_mrope_pos(t, pair, rope_pos0, mrope_pos);
        float c, s;
        qsa_rope_sincos(rpos, pair, theta, c, s);
        y = (d < QSA_ROT_HALF)
            ? (q_rot[pair] * c - q_rot[pair + QSA_ROT_HALF] * s)
            : (q_rot[pair + QSA_ROT_HALF] * c + q_rot[pair] * s);
    }
    q_out[((size_t)t * QSA_NH + h) * QSA_HD + d] = y;
}

// Prepare K & V and append to KV cache at positions `pos0 .. pos0 + T - 1` (with optional 3D M-RoPE!).
// Supports FP16 (`kv_mode == 0`), INT8 (`kv_mode == 1`), and NVFP4 (`kv_mode == 2`).
// grid (T, QSA_NKV = 2), block 256
extern "C" __global__ void qsa_append_kv(
    const float* __restrict__ k_in,      // [T, 512] f32
    const float* __restrict__ v_in,      // [T, 512] f32
    const uint16_t* __restrict__ k_nw,   // [256] bf16
    void* __restrict__ k_cache,          // [max_ctx, 2, 256] f16, i8, or nvfp4
    void* __restrict__ v_cache,          // [max_ctx, 2, 256] f16, i8, or nvfp4
    __half* __restrict__ k_scales,       // [max_ctx, 2] or [max_ctx, 2, 16] f16
    __half* __restrict__ v_scales,       // [max_ctx, 2] or [max_ctx, 2, 16] f16
    int pos0,
    const int* __restrict__ pos_ptr,     // optional device [pos0, active_t, rope_delta]
    int rope_delta,
    const int* __restrict__ mrope_pos,   // optional [T, 3] i32 (T, H, W)
    int max_ctx,
    int kv_mode,                         // 0 = FP16, 1 = INT8, 2 = NVFP4
    float theta,
    float eps
) {
    if (pos_ptr) {
        pos0 = pos_ptr[0];
        rope_delta = pos_ptr[2];
    }
    const int rope_pos0 = pos0 + rope_delta;
    __shared__ float sh[8];
    volatile float* vsh = sh;
    __shared__ float k_rot[QSA_ROT];
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..1
    const int d = threadIdx.x; // 0..255
    const int pos = pos0 + t;
    if (pos >= max_ctx) return;

    const size_t in_off = ((size_t)t * QSA_NKV + h) * QSA_HD + d;
    const float kv = k_in[in_off];
    const float vv = v_in[in_off];

    // RMSNorm(1+w) on K
    float ss = warp_sum(kv * kv);
    if ((d & 31) == 0) vsh[d >> 5] = ss;
    __syncthreads();
    float tot = (d < 8) ? vsh[d] : 0.0f;
    if (d < 32) {
        tot = warp_sum(tot);
        if (d == 0) vsh[0] = tot;
    }
    __syncthreads();
    const float inv = rsqrtf(vsh[0] / (float)QSA_HD + eps);
    float ky = kv * inv * (1.0f + bf16_to_f32(k_nw[d]));

    if (d < QSA_ROT) k_rot[d] = ky;
    __syncthreads();
    if (d < QSA_ROT) {
        const int pair = d & (QSA_ROT_HALF - 1);
        const int rpos = qsa_mrope_pos(t, pair, rope_pos0, mrope_pos);
        float c, s;
        qsa_rope_sincos(rpos, pair, theta, c, s);
        ky = (d < QSA_ROT_HALF)
            ? (k_rot[pair] * c - k_rot[pair + QSA_ROT_HALF] * s)
            : (k_rot[pair + QSA_ROT_HALF] * c + k_rot[pair] * s);
    }

    const size_t dst_off = ((size_t)pos * QSA_NKV + h) * QSA_HD + d;
    if (kv_mode == 0) {
        reinterpret_cast<__half*>(k_cache)[dst_off] = __float2half_rn(ky);
        reinterpret_cast<__half*>(v_cache)[dst_off] = __float2half_rn(vv);
    } else if (kv_mode == 1) {
        // Symmetric per-(pos, head) INT8 quantization (race-free reductions!)
        __shared__ float sh_v[8];
        float ak = warp_max(fabsf(ky));
        float av = warp_max(fabsf(vv));
        __syncthreads();
        if ((d & 31) == 0) {
            sh[d >> 5] = ak;
            sh_v[d >> 5] = av;
        }
        __syncthreads();
        float amax_k = (d < 8) ? sh[d] : 0.0f;
        float amax_v = (d < 8) ? sh_v[d] : 0.0f;
        if (d < 32) {
            amax_k = warp_max(amax_k);
            amax_v = warp_max(amax_v);
            if (d == 0) {
                sh[0] = amax_k;
                sh_v[0] = amax_v;
            }
        }
        __syncthreads();
        amax_k = sh[0];
        amax_v = sh_v[0];

        const float sk = amax_k > 0.0f ? (amax_k / 127.0f) : 1.0f;
        const float sv = amax_v > 0.0f ? (amax_v / 127.0f) : 1.0f;
        if (d == 0) {
            k_scales[(size_t)pos * QSA_NKV + h] = __float2half_rn(sk);
            v_scales[(size_t)pos * QSA_NKV + h] = __float2half_rn(sv);
        }
        int qk = __float2int_rn(ky / sk);
        int qv = __float2int_rn(vv / sv);
        qk = max(-127, min(127, qk));
        qv = max(-127, min(127, qv));
        reinterpret_cast<int8_t*>(k_cache)[dst_off] = (int8_t)qk;
        reinterpret_cast<int8_t*>(v_cache)[dst_off] = (int8_t)qv;
    } else {
        // kv_mode == 2: QAT-native block-16 E2M1 NVFP4 (zero smem, pure half-warp shuffle!)
        float ak = fabsf(ky);
        float av = fabsf(vv);
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, off));
            av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off));
        }
        const float sk = fmaxf(ak / 6.0f, 1e-6f);
        const float sv = fmaxf(av / 6.0f, 1e-6f);
        const int g = d >> 4; // 0..15
        if ((d & 15) == 0) {
            const size_t sc_off = ((size_t)pos * QSA_NKV + h) * (QSA_HD >> 4) + g;
            k_scales[sc_off] = __float2half_rn(sk);
            v_scales[sc_off] = __float2half_rn(sv);
        }
        const uint8_t nk = f32_to_e2m1(ky / sk);
        const uint8_t nv = f32_to_e2m1(vv / sv);
        const uint8_t nk_hi = (uint8_t)__shfl_xor_sync(0xffffffffu, (int)nk, 1);
        const uint8_t nv_hi = (uint8_t)__shfl_xor_sync(0xffffffffu, (int)nv, 1);
        if ((d & 1) == 0) {
            const size_t byte_off = ((size_t)pos * QSA_NKV + h) * (QSA_HD >> 1) + (d >> 1);
            reinterpret_cast<uint8_t*>(k_cache)[byte_off] = (uint8_t)((nk & 15u) | ((nk_hi & 15u) << 4));
            reinterpret_cast<uint8_t*>(v_cache)[byte_off] = (uint8_t)((nv & 15u) | ((nv_hi & 15u) << 4));
        }
    }
}

// Indexer Step 1: Norm+RoPE/M-RoPE the 4 indexer Q heads -> `iq_out [T, 4, 128]` (f32),
// store raw K [T, 128] into `idx_raw_k[pos0..pos0+T]` (f16), and record group-start 3D M-RoPE
// coordinates into `block_mrope[pos/4]` whenever `(pos & 3) == 0`.
// grid (T, 5), block 128 (y=0..3 are Q heads, y=4 is raw K store)
extern "C" __global__ void qsa_indexer_prep_qk(
    const float* __restrict__ qk_in,     // [T, 640] f32 (4*128 Q, 1*128 K)
    const uint16_t* __restrict__ q_lnw,  // [128] bf16
    float* __restrict__ iq_out,          // [T, 4, 128] f32
    __half* __restrict__ idx_raw_k,      // [max_ctx, 128] f16
    int* __restrict__ block_mrope,       // optional [max_blocks, 3] i32
    int pos0,
    const int* __restrict__ pos_ptr,     // optional device [pos0, active_t, rope_delta]
    int rope_delta,
    const int* __restrict__ mrope_pos,   // optional [T, 3] i32 (T, H, W)
    int max_ctx,
    float theta,
    float eps
) {
    if (pos_ptr) {
        pos0 = pos_ptr[0];
        rope_delta = pos_ptr[2];
    }
    const int rope_pos0 = pos0 + rope_delta;
    __shared__ float sh[4];
    __shared__ float rot_sh[QSA_ROT];
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..3 = Q, 4 = K
    const int d = threadIdx.x; // 0..127
    const int pos = pos0 + t;
    const float* src = qk_in + (size_t)t * (5 * QSA_IDX_HD) + h * QSA_IDX_HD;

    if (h == 4) {
        if (pos < max_ctx) {
            idx_raw_k[(size_t)pos * QSA_IDX_HD + d] = __float2half_rn(src[d]);
            if (block_mrope && (pos & 3) == 0 && d < 3) {
                block_mrope[(size_t)(pos >> 2) * 3 + d] =
                    mrope_pos ? mrope_pos[(size_t)t * 3 + d] : (rope_pos0 + t);
            }
        }
        return;
    }

    const float v = src[d];
    float ss = warp_sum(v * v);
    if ((d & 31) == 0) sh[d >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / (float)QSA_IDX_HD + eps);
    float y = v * inv * (1.0f + bf16_to_f32(q_lnw[d]));

    if (d < QSA_ROT) rot_sh[d] = y;
    __syncthreads();
    if (d < QSA_ROT) {
        const int pair = d & (QSA_ROT_HALF - 1);
        const int rpos = qsa_mrope_pos(t, pair, rope_pos0, mrope_pos);
        float c, s;
        qsa_rope_sincos(rpos, pair, theta, c, s);
        y = (d < QSA_ROT_HALF)
            ? (rot_sh[pair] * c - rot_sh[pair + QSA_ROT_HALF] * s)
            : (rot_sh[pair + QSA_ROT_HALF] * c + rot_sh[pair] * s);
    }
    iq_out[((size_t)t * QSA_IDX_NH + h) * QSA_IDX_HD + d] = y;
}

// Indexer Step 2: Pool every newly completed 4-token block `b in [b_start .. b_end)`:
//   mean(idx_raw_k[4b..4b+3]) -> RMSNorm(1+k_lnw) -> 64-dim RoPE/M-RoPE at block start `4*b` -> `idx_pooled_k[b]` (f16).
// grid (b_end - b_start), block 128
extern "C" __global__ void qsa_indexer_pool_blocks(
    const __half* __restrict__ idx_raw_k, // [max_ctx, 128] f16
    const uint16_t* __restrict__ k_lnw,   // [128] bf16
    __half* __restrict__ idx_pooled_k,    // [max_blocks, 128] f16
    const int* __restrict__ block_mrope,  // optional [max_blocks, 3] i32
    int b_start,
    const int* __restrict__ pos_ptr,      // optional device [pos0, active_t, rope_delta]
    int rope_delta,
    int T_graph,                          // used only when pos_ptr != nullptr
    float theta,
    float eps
) {
    __shared__ float sh[4];
    __shared__ float rot_sh[QSA_ROT];
    int b;
    if (pos_ptr) {
        const int gp0 = pos_ptr[0];
        rope_delta = pos_ptr[2];
        const int bs = gp0 / QSA_POOL;
        const int be = (gp0 + T_graph) / QSA_POOL;
        b = bs + (int)blockIdx.x;
        if (b >= be) return;
    } else {
        b = b_start + (int)blockIdx.x;
    }
    const int d = threadIdx.x; // 0..127
    const int p0 = b * QSA_POOL;

    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < QSA_POOL; ++j) {
        sum += __half2float(idx_raw_k[(size_t)(p0 + j) * QSA_IDX_HD + d]);
    }
    const float mean = 0.25f * sum;

    float ss = warp_sum(mean * mean);
    if ((d & 31) == 0) sh[d >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / (float)QSA_IDX_HD + eps);
    float y = mean * inv * (1.0f + bf16_to_f32(k_lnw[d]));

    if (d < QSA_ROT) rot_sh[d] = y;
    __syncthreads();
    if (d < QSA_ROT) {
        const int pair = d & (QSA_ROT_HALF - 1);
        const int rpos = block_mrope
            ? qsa_mrope_pos(b, pair, 0, block_mrope)
            : (p0 + rope_delta);
        float c, s;
        qsa_rope_sincos(rpos, pair, theta, c, s);
        y = (d < QSA_ROT_HALF)
            ? (rot_sh[pair] * c - rot_sh[pair + QSA_ROT_HALF] * s)
            : (rot_sh[pair + QSA_ROT_HALF] * c + rot_sh[pair] * s);
    }
    idx_pooled_k[(size_t)b * QSA_IDX_HD + d] = __float2half_rn(y);
}

// Indexer Step 3: Coalesced Warp-per-Block Scoring for `T in 1..=3` decode!
//   score[t, b] = sum_{h=0..3} max(0, dot(iq[t, h], pooled_k[b])) / sqrt(128).
//   1 warp (32 lanes) loads all 128 FP16 dims of `pooled_k[b]` in ONE coalesced 256B transaction
//   (`uint2` = 4 halfs/lane -> kills 8x memory amplification of 1-thread-per-block strided reads!),
//   keeping `q[0..3]` in 16 registers/lane (zero SMEM, zero __syncthreads()!).
// grid (min(256, ceil(max_blocks_vis / 4)), T), block 128 (4 warps)
extern "C" __global__ void __launch_bounds__(128) qsa_indexer_score(
    const float* __restrict__ iq,            // [T, 4, 128] f32
    const __half* __restrict__ idx_pooled_k, // [max_blocks, 128] f16
    float* __restrict__ scores,              // [T, score_stride] f32
    int pos0,
    const int* __restrict__ pos_ptr,         // optional device pos0 for CUDA Graph capture
    int score_stride
) {
    if (pos_ptr) pos0 = *pos_ptr;
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    const int n_comp = (pos + 1) / QSA_POOL;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (n_comp <= QSA_TOP_BLOCKS || (int)(blockIdx.x * 4) >= n_comp) return;

    const float* q_t = iq + (size_t)t * (QSA_IDX_NH * QSA_IDX_HD) + lane * 4;
    const float4 q0 = __ldg(reinterpret_cast<const float4*>(q_t + 0 * QSA_IDX_HD));
    const float4 q1 = __ldg(reinterpret_cast<const float4*>(q_t + 1 * QSA_IDX_HD));
    const float4 q2 = __ldg(reinterpret_cast<const float4*>(q_t + 2 * QSA_IDX_HD));
    const float4 q3 = __ldg(reinterpret_cast<const float4*>(q_t + 3 * QSA_IDX_HD));

    const float w = rsqrtf((float)QSA_IDX_HD);
    const int stride = (int)(gridDim.x * 4);
    for (int b = (int)(blockIdx.x * 4 + warp); b < n_comp; b += stride) {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(idx_pooled_k + (size_t)b * QSA_IDX_HD + lane * 4));
        const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));

        float d0 = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k1.x, q0.w * k1.y)));
        float d1 = fmaf(q1.x, k0.x, fmaf(q1.y, k0.y, fmaf(q1.z, k1.x, q1.w * k1.y)));
        float d2 = fmaf(q2.x, k0.x, fmaf(q2.y, k0.y, fmaf(q2.z, k1.x, q2.w * k1.y)));
        float d3 = fmaf(q3.x, k0.x, fmaf(q3.y, k0.y, fmaf(q3.z, k1.x, q3.w * k1.y)));

        d0 = warp_sum(d0);
        d1 = warp_sum(d1);
        d2 = warp_sum(d2);
        d3 = warp_sum(d3);
        if (lane == 0) {
            scores[(size_t)t * score_stride + b] =
                (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * w;
        }
    }
}

// Indexer Step 3 (Tensor Core Fast Path, T >= 4):
//   Tiles `16 queries x 64 pooled-K blocks` per CTA using SM86 FP16 `mma.sync.m16n8k16` + `ldmatrix.x4`!
//   Loads `idx_pooled_k[64, 128]` ONCE across all 16 queries x 4 heads (16x less GMEM traffic!).
// grid (ceil(max_blocks_vis / 64), ceil(T / 16), 1), block 128 (4 warps)
extern "C" __global__ void __launch_bounds__(128, 3) qsa_indexer_score_tc(
    const float* __restrict__ iq,            // [T, 4, 128] f32
    const __half* __restrict__ idx_pooled_k, // [max_blocks, 128] f16
    float* __restrict__ scores,              // [T, score_stride] f32
    int pos0,
    const int* __restrict__ pos_ptr,         // optional device pos0 for CUDA Graph capture
    int T,
    int score_stride
) {
    if (pos_ptr) pos0 = *pos_ptr;
    const int t0 = blockIdx.y * 16;
    const int t_rem = min(16, T - t0);
    if (t_rem <= 0) return;

    const int max_pos = pos0 + t0 + t_rem - 1;
    const int max_comp = (max_pos + 1) / QSA_POOL;
    if (max_comp <= QSA_TOP_BLOCKS) return;

    constexpr int KP = QSA_IDX_HD + 8; // 136 -> 0 bank conflicts for ldmatrix.x4!
    __shared__ __align__(16) __half s_k[64][KP]; // 17,408 B
    __shared__ __align__(16) __half s_q[16][KP]; //  4,352 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const float w_scale = rsqrtf((float)QSA_IDX_HD);
    const int a_row_ld = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int a_col_ld = 8 * (lane >> 4);
    const int b_row_ld = 8 * (lane >> 4) + (lane & 7);
    const int b_col_ld = 8 * ((lane >> 3) & 1);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int b0 = (int)blockIdx.x * 64; b0 < max_comp; b0 += (int)gridDim.x * 64) {
        const int b_rem = min(64, max_comp - b0);
#pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int idx = pass * 128 + tid;
            const int bi = idx >> 4;
            const int d8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&s_k[bi][d8]) = (bi < b_rem)
                ? __ldg(reinterpret_cast<const uint4*>(idx_pooled_k + (size_t)(b0 + bi) * QSA_IDX_HD + d8))
                : zero4;
        }

        float tot0[4] = {}, tot1[4] = {};

#pragma unroll
        for (int h = 0; h < QSA_IDX_NH; ++h) {
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int idx = pass * 128 + tid;
                const int ti = idx >> 5;
                const int d4 = (idx & 31) << 2;
                if (ti < t_rem) {
                    const float4 qv = __ldg(reinterpret_cast<const float4*>(
                        iq + ((size_t)(t0 + ti) * QSA_IDX_NH + h) * QSA_IDX_HD + d4));
                    const __half2 h0 = __floats2half2_rn(qv.x * w_scale, qv.y * w_scale);
                    const __half2 h1 = __floats2half2_rn(qv.z * w_scale, qv.w * w_scale);
                    *reinterpret_cast<uint2*>(&s_q[ti][d4]) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&h0),
                        *reinterpret_cast<const uint32_t*>(&h1));
                } else {
                    *reinterpret_cast<uint2*>(&s_q[ti][d4]) = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            float c0[4] = {}, c1[4] = {};
#pragma unroll
            for (int kk = 0; kk < QSA_IDX_HD / 16; ++kk) {
                uint32_t a[4], b[4];
                ldmatrix_x4(a, &s_q[a_row_ld][16 * kk + a_col_ld]);
                ldmatrix_x4(b, &s_k[warp * 16 + b_row_ld][16 * kk + b_col_ld]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c0[0]), "+f"(c0[1]), "+f"(c0[2]), "+f"(c0[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c1[0]), "+f"(c1[1]), "+f"(c1[2]), "+f"(c1[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[2]), "r"(b[3])
                );
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                tot0[q] += fmaxf(c0[q], 0.0f);
                tot1[q] += fmaxf(c1[q], 0.0f);
            }
            __syncthreads();
        }

        const int t_lo = t0 + gid;
        const int t_hi = t0 + gid + 8;
        const int b_base = b0 + warp * 16 + tig * 2;

        if (t_lo < T) {
            const int nc = (pos0 + t_lo + 1) / QSA_POOL;
            if (nc > QSA_TOP_BLOCKS) {
                float* dst = scores + (size_t)t_lo * score_stride;
                if (b_base < nc)     dst[b_base]     = tot0[0];
                if (b_base + 1 < nc) dst[b_base + 1] = tot0[1];
                if (b_base + 8 < nc) dst[b_base + 8] = tot1[0];
                if (b_base + 9 < nc) dst[b_base + 9] = tot1[1];
            }
        }
        if (t_hi < T) {
            const int nc = (pos0 + t_hi + 1) / QSA_POOL;
            if (nc > QSA_TOP_BLOCKS) {
                float* dst = scores + (size_t)t_hi * score_stride;
                if (b_base < nc)     dst[b_base]     = tot0[2];
                if (b_base + 1 < nc) dst[b_base + 1] = tot0[3];
                if (b_base + 8 < nc) dst[b_base + 8] = tot1[2];
                if (b_base + 9 < nc) dst[b_base + 9] = tot1[3];
            }
        }
    }
}

// Indexer Step 4: Radix-select top-512 blocks (scores >= 0, so IEEE-754 float bits order identically
// to uint32!) + emit sorted token positions `sel_pos[t, 0..n_sel]` including incomplete tail.
// Sets `n_sel[t] = -1` when `n_comp <= 512` (dense attention over `0..=pos`).
// grid (T), block 256
extern "C" __global__ void qsa_indexer_select(
    const float* __restrict__ scores, // [T, score_stride]
    int* __restrict__ sel_pos,        // [T, 2052] (512*4 + up to 3 tail tokens)
    int* __restrict__ n_sel,          // [T]
    int pos0,
    const int* __restrict__ pos_ptr,  // optional device pos0 for CUDA Graph capture
    int score_stride
) {
    if (pos_ptr) pos0 = *pos_ptr;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = pos0 + t;
    const int n_comp = (pos + 1) / QSA_POOL;
    const int n_tail = (pos + 1) % QSA_POOL;

    if (n_comp <= QSA_TOP_BLOCKS) {
        if (tid == 0) n_sel[t] = -1; // dense mode
        return;
    }

    const float* sc = scores + (size_t)t * score_stride;
    __shared__ unsigned int hist[256];
    __shared__ unsigned int prefix;
    __shared__ int rem;
    __shared__ int write_cnt;

    if (tid == 0) {
        prefix = 0u;
        rem = QSA_TOP_BLOCKS;
    }
    __syncthreads();

    // 4-pass 8-bit MSB radix select to find exact 512th-largest threshold uint32 key
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const unsigned int mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
        hist[tid] = 0u;
        __syncthreads();

        for (int b = tid; b < n_comp; b += blockDim.x) {
            unsigned int key = __float_as_uint(sc[b]);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 255u], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int r = rem;
            for (int bucket = 255; bucket >= 0; --bucket) {
                int c = (int)hist[bucket];
                if (c >= r) {
                    prefix |= ((unsigned int)bucket << shift);
                    rem = r;
                    break;
                }
                r -= c;
            }
        }
        __syncthreads();
    }

    const unsigned int thresh = prefix;
    const int ties_needed = rem; // how many blocks with key == thresh to keep

    // Emit blocks strictly > thresh, plus first `ties_needed` blocks == thresh, in deterministic ascending order!
    // Uses warp+block ballot prefix scans (ZERO atomics, 100% deterministic tie-breaking).
    __shared__ int tie_used;
    __shared__ int tie_sum[8];
    __shared__ int chunk_sum[8];
    if (tid == 0) {
        write_cnt = 0;
        tie_used = 0;
    }
    __syncthreads();

    int* out = sel_pos + (size_t)t * (QSA_TOP_BLOCKS * QSA_POOL + QSA_POOL);
    const int warp = tid >> 5, lane = tid & 31;
    for (int base = 0; base < n_comp; base += 256) {
        const int b = base + tid;
        int is_gt = 0, is_eq = 0;
        if (b < n_comp) {
            unsigned int key = __float_as_uint(sc[b]);
            if (key > thresh) {
                is_gt = 1;
            } else if (key == thresh) {
                is_eq = 1;
            }
        }
        unsigned int eq_ballot = __ballot_sync(0xffffffffu, is_eq != 0);
        int eq_off = __popc(eq_ballot & ((1u << lane) - 1u));
        int eq_tot = __popc(eq_ballot);
        if (lane == 0) tie_sum[warp] = eq_tot;
        __syncthreads();
        if (tid == 0) {
            int acc = tie_used;
            for (int w = 0; w < 8; ++w) {
                int tmp = tie_sum[w];
                tie_sum[w] = acc;
                acc += tmp;
            }
            tie_used = acc;
        }
        __syncthreads();
        const int take = is_gt || (is_eq && (tie_sum[warp] + eq_off < ties_needed));

        // Warp + block prefix sum for compacting taken blocks in ascending order
        unsigned int ballot = __ballot_sync(0xffffffffu, take != 0);
        int w_off = __popc(ballot & ((1u << lane) - 1u));
        int w_tot = __popc(ballot);
        if (lane == 0) chunk_sum[warp] = w_tot;
        __syncthreads();
        if (tid == 0) {
            int acc = write_cnt;
            for (int w = 0; w < 8; ++w) {
                int tmp = chunk_sum[w];
                chunk_sum[w] = acc;
                acc += tmp;
            }
            write_cnt = acc;
        }
        __syncthreads();
        if (take) {
            int blk_idx = chunk_sum[warp] + w_off;
            if (blk_idx < QSA_TOP_BLOCKS) {
                int p0 = b * QSA_POOL;
                out[blk_idx * 4 + 0] = p0 + 0;
                out[blk_idx * 4 + 1] = p0 + 1;
                out[blk_idx * 4 + 2] = p0 + 2;
                out[blk_idx * 4 + 3] = p0 + 3;
            }
        }
        __syncthreads();
    }

    // Append incomplete tail tokens `[4*n_comp ..= pos]`
    if (tid < n_tail) {
        int base_tok = min(write_cnt, QSA_TOP_BLOCKS) * QSA_POOL;
        out[base_tok + tid] = n_comp * QSA_POOL + tid;
    }
    if (tid == 0) {
        n_sel[t] = min(write_cnt, QSA_TOP_BLOCKS) * QSA_POOL + n_tail;
    }
}

// Sparse Indexer Reuse for MTP Draft Steps (`index_share_for_mtp_iteration`, T == 1):
//   Reuses Step 0's top-512 selected block list and simply appends the new draft token's position `pos`!
//   Eliminates 4 out of 5 full indexer block scorings + 4-pass radix selects at 10K-256K+ context.
// grid (1, 1, 1), block 1
extern "C" __global__ void qsa_indexer_append_pos(
    int* __restrict__ sel_pos,      // [>= 2064] i32
    int* __restrict__ n_sel,        // [1] i32 (-1 if dense)
    int pos0,
    const int* __restrict__ pos_ptr
) {
    if (pos_ptr) pos0 = *pos_ptr;
    const int ns = n_sel[0];
    if (ns < 0) return;
    sel_pos[ns] = pos0;
    n_sel[0] = ns + 1;
}

// Split-KV GQA-8 Shared-KV Multi-Query Attention Pass 1 (SM86 FP16 Tensor Core `mma.sync.m16n8k16`!):
//   One 128-thread (4-warp) block handles ALL 8 Q heads sharing KV head `kvh` (`h = kvh*8 .. kvh*8+7`)
//   for one split `sp` and one query token `t`, tiling `BK = 16` KV tokens per iteration:
//     - Cooperatively dequantizes FP16 / INT8 / NVFP4 K[16,256] & V[16,256] ONCE into smem (`16 KB`)
//     - Computes `K[16, 256] * Q[8, 256]^T` at 100% Tensor Core utilization (`M=16, N=8, K=16`, 4 MMAs/warp!)
//     - 8-thread online softmax over all 16 KV tokens (1 rescale per 16 tokens!)
//     - Computes `P[8, 16] * V[16, 256]` on Tensor Cores (8 MMAs/warp, zero warp shuffles!)
//
// grid (n_splits, QSA_NKV = 2, T), block 128 (4 warps)
extern "C" __global__ void __launch_bounds__(128, 3) qsa_attn_splitkv(
    const float* __restrict__ q,          // [T, 16, 256] f32
    const void* __restrict__ k_cache,     // [max_ctx, 2, 256] f16, i8, or packed u8 (nvfp4)
    const void* __restrict__ v_cache,     // [max_ctx, 2, 256] f16, i8, or packed u8 (nvfp4)
    const __half* __restrict__ k_scales,  // [max_ctx, 2] or [max_ctx, 2, 16] f16
    const __half* __restrict__ v_scales,  // [max_ctx, 2] or [max_ctx, 2, 16] f16
    const int* __restrict__ sel_pos,      // [T, 2052] or nullptr (dense)
    const int* __restrict__ n_sel,        // [T] or nullptr (dense)
    float* __restrict__ part_o,           // [T, 16, n_splits, 256] f32
    float* __restrict__ part_m,           // [T, 16, n_splits] f32
    float* __restrict__ part_l,           // [T, 16, n_splits] f32
    int pos0,
    const int* __restrict__ pos_ptr,      // optional device pos0 for CUDA Graph capture
    int n_splits,
    int kv_mode                           // 0 = FP16, 1 = INT8, 2 = NVFP4
) {
    if (pos_ptr) pos0 = *pos_ptr;
    __shared__ __align__(16) __half s_q[QSA_GQA][264]; // 4.2 KB (conflict-free stride 528B)
    __shared__ __align__(16) __half s_k[16][264];      // 8.4 KB (conflict-free stride 528B)
    __shared__ __align__(16) __half s_v[16][264];      // 8.4 KB (conflict-free stride 528B)
    __shared__ float s_scores[4][QSA_GQA][16];         // 2.0 KB
    __shared__ __align__(16) __half s_p[QSA_GQA][16];     // 256 B
    __shared__ float s_m[QSA_GQA];
    __shared__ float s_l[QSA_GQA];
    __shared__ float s_alpha[QSA_GQA];

    const int sp = blockIdx.x;
    const int kvh = blockIdx.y; // 0..1
    const int t = blockIdx.z;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int gid = lane >> 2;   // 0..7
    const int tig = lane & 3;    // 0..3
    const int h0 = kvh * QSA_GQA;

    const int pos = pos0 + t;
    const int ns = n_sel ? n_sel[t] : -1;
    const bool sparse = (ns >= 0);
    const int total_keys = sparse ? ns : (pos + 1);

    const int chunk = (total_keys + n_splits - 1) / n_splits;
    const int k_start = sp * chunk;
    const int k_end = min(total_keys, k_start + chunk);

    if (k_start >= k_end) {
        if (tid < QSA_GQA) {
            const size_t meta_idx = ((size_t)t * QSA_NH + (h0 + tid)) * n_splits + sp;
            part_m[meta_idx] = -INFINITY;
            part_l[meta_idx] = 0.0f;
        }
        for (int idx = tid; idx < QSA_GQA * QSA_HD; idx += 128) {
            const int g = idx >> 8;
            const int d = idx & 255;
            const size_t meta_idx = ((size_t)t * QSA_NH + (h0 + g)) * n_splits + sp;
            part_o[meta_idx * QSA_HD + d] = 0.0f;
        }
        return;
    }

    const float scale = rsqrtf((float)QSA_HD); // 1/16
    for (int idx = tid; idx < QSA_GQA * QSA_HD; idx += 128) {
        const int g = idx >> 8;
        const int d = idx & 255;
        s_q[g][d] = __float2half_rn(q[((size_t)t * QSA_NH + (h0 + g)) * QSA_HD + d] * scale);
    }
    if (tid < QSA_GQA) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    __syncthreads();

    // Per-warp output accumulators: warp owns 64 cols (8 tiles of n=8: `d_base = warp*64 + nt*8`)
    float o0[8], o1[8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o0[nt] = 0.0f;
        o1[nt] = 0.0f;
    }

    const int* my_sel = sparse ? (sel_pos + (size_t)t * (QSA_TOP_BLOCKS * QSA_POOL + QSA_POOL)) : nullptr;
    const int d_start = warp * 64;

    if (kv_mode == 2) {
        // Software-pipelined NVFP4 fast path:
        // Prefetches next tile's KV + scales into registers behind QK^T + Softmax + PV, 3 syncs/tile!
        const int d8 = lane << 3;
        const int d_grp = lane >> 1;
        const uint32_t* kc_u32 = reinterpret_cast<const uint32_t*>(k_cache);
        const uint32_t* vc_u32 = reinterpret_cast<const uint32_t*>(v_cache);

        uint32_t kb[4], vb[4];
        __half sk[4], sv[4];
        auto prefetch_nvfp4 = [&](int b0, int rem) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int ki = warp + (it << 2);
                if (ki < rem) {
                    const int kp = my_sel ? __ldg(&my_sel[b0 + ki]) : (b0 + ki);
                    const size_t row = (size_t)kp * QSA_NKV + kvh;
                    kb[it] = __ldg(&kc_u32[row * 32 + lane]);
                    vb[it] = __ldg(&vc_u32[row * 32 + lane]);
                    sk[it] = __ldg(&k_scales[row * 16 + d_grp]);
                    sv[it] = __ldg(&v_scales[row * 16 + d_grp]);
                } else {
                    kb[it] = 0u;
                    vb[it] = 0u;
                    sk[it] = __ushort_as_half(0);
                    sv[it] = __ushort_as_half(0);
                }
            }
        };
        auto unpack_nvfp4 = [&](__half (*s_dst)[264], const uint32_t (&b4)[4], const __half (&sc)[4]) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int ki = warp + (it << 2);
                const __half2 s2 = __half2half2(sc[it]);
                const uint32_t w = b4[it];
                const __half2 h0 = __hmul2(e2m1_byte_to_h2(w), s2);
                const __half2 h1 = __hmul2(e2m1_byte_to_h2(w >> 8), s2);
                const __half2 h2 = __hmul2(e2m1_byte_to_h2(w >> 16), s2);
                const __half2 h3 = __hmul2(e2m1_byte_to_h2(w >> 24), s2);
                *reinterpret_cast<uint4*>(&s_dst[ki][d8]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3)
                );
            }
        };

        prefetch_nvfp4(k_start, min(16, k_end - k_start));
        for (int base = k_start; base < k_end; base += 16) {
            const int k_rem = min(16, k_end - base);

            unpack_nvfp4(s_k, kb, sk);
            __syncthreads(); // Sync #1

            unpack_nvfp4(s_v, vb, sv);
            if (base + 16 < k_end) {
                prefetch_nvfp4(base + 16, min(16, k_end - base - 16));
            }

            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int db = d_start + kt * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_k[gid][db + tig * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][db + tig * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_k[gid][db + 8 + tig * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][db + 8 + tig * 2]);

                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][db + tig * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_q[gid][db + 8 + tig * 2]);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(sd0), "+f"(sd1), "+f"(sd2), "+f"(sd3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
            s_scores[warp][tig * 2][gid]         = sd0;
            s_scores[warp][tig * 2 + 1][gid]     = sd1;
            s_scores[warp][tig * 2][gid + 8]     = sd2;
            s_scores[warp][tig * 2 + 1][gid + 8] = sd3;
            __syncthreads(); // Sync #2

            if (tid < QSA_GQA) {
                const int g = tid;
                float row_s[16];
                float rmax = -INFINITY;
#pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    if (ki < k_rem) {
                        const float sc = s_scores[0][g][ki] + s_scores[1][g][ki]
                                       + s_scores[2][g][ki] + s_scores[3][g][ki];
                        row_s[ki] = sc;
                        rmax = fmaxf(rmax, sc);
                    } else {
                        row_s[ki] = -INFINITY;
                    }
                }
                const float m_old = s_m[g];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old == -INFINITY) ? 0.0f : __expf(m_old - m_new);
                float l_add = 0.0f;
#pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    const float p = (row_s[ki] == -INFINITY) ? 0.0f : __expf(row_s[ki] - m_new);
                    s_p[g][ki] = __float2half_rn(p);
                    l_add += p;
                }
                s_m[g] = m_new;
                s_l[g] = fmaf(s_l[g], alpha, l_add);
                s_alpha[g] = alpha;
            }
            __syncthreads(); // Sync #3

            const float alpha_g = s_alpha[gid];
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tig * 2]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][8 + tig * 2]);
            const uint32_t zero_u = 0u;

#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o0[nt] *= alpha_g;
                o1[nt] *= alpha_g;
                float d2 = 0.0f, d3 = 0.0f;

                const int col = d_start + nt * 8 + gid;
                const __half2 h_lo = __halves2half2(s_v[tig * 2][col], s_v[tig * 2 + 1][col]);
                const __half2 h_hi = __halves2half2(s_v[8 + tig * 2][col], s_v[8 + tig * 2 + 1][col]);
                const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&h_lo);
                const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&h_hi);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(o0[nt]), "+f"(o1[nt]), "+f"(d2), "+f"(d3)
                    : "r"(pa0), "r"(zero_u), "r"(pa2), "r"(zero_u), "r"(vb0), "r"(vb1)
                );
            }
        }
    } else if (kv_mode == 1) {
        // Software-pipelined INT8 fast path:
        // Prefetches next tile's INT8 KV (`uint2`, 256B/warp) + scales behind QK^T + Softmax + PV, 3 syncs/tile!
        const int d8 = lane << 3;
        const uint2* kc_u2 = reinterpret_cast<const uint2*>(k_cache);
        const uint2* vc_u2 = reinterpret_cast<const uint2*>(v_cache);

        uint2 kb[4], vb[4];
        __half sk[4], sv[4];
        auto prefetch_int8 = [&](int b0, int rem) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int ki = warp + (it << 2);
                if (ki < rem) {
                    const int kp = my_sel ? __ldg(&my_sel[b0 + ki]) : (b0 + ki);
                    const size_t row = (size_t)kp * QSA_NKV + kvh;
                    kb[it] = __ldg(&kc_u2[row * 32 + lane]);
                    vb[it] = __ldg(&vc_u2[row * 32 + lane]);
                    sk[it] = __ldg(&k_scales[row]);
                    sv[it] = __ldg(&v_scales[row]);
                } else {
                    kb[it] = make_uint2(0u, 0u);
                    vb[it] = make_uint2(0u, 0u);
                    sk[it] = __ushort_as_half(0);
                    sv[it] = __ushort_as_half(0);
                }
            }
        };
        auto unpack_int8 = [&](__half (*s_dst)[264], const uint2 (&b4)[4], const __half (&sc)[4]) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int ki = warp + (it << 2);
                const __half2 s2 = __half2half2(sc[it]);
                const uint32_t u0 = b4[it].x ^ 0x80808080u;
                const uint32_t u1 = b4[it].y ^ 0x80808080u;
                const __half2 h0 = __hmul2(i8x2_to_h2_qsa(u0, 0x4140u), s2);
                const __half2 h1 = __hmul2(i8x2_to_h2_qsa(u0, 0x4342u), s2);
                const __half2 h2 = __hmul2(i8x2_to_h2_qsa(u1, 0x4140u), s2);
                const __half2 h3 = __hmul2(i8x2_to_h2_qsa(u1, 0x4342u), s2);
                *reinterpret_cast<uint4*>(&s_dst[ki][d8]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3)
                );
            }
        };

        prefetch_int8(k_start, min(16, k_end - k_start));
        for (int base = k_start; base < k_end; base += 16) {
            const int k_rem = min(16, k_end - base);

            unpack_int8(s_k, kb, sk);
            __syncthreads(); // Sync #1

            unpack_int8(s_v, vb, sv);
            if (base + 16 < k_end) {
                prefetch_int8(base + 16, min(16, k_end - base - 16));
            }

            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int db = d_start + kt * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_k[gid][db + tig * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][db + tig * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_k[gid][db + 8 + tig * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][db + 8 + tig * 2]);

                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][db + tig * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_q[gid][db + 8 + tig * 2]);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(sd0), "+f"(sd1), "+f"(sd2), "+f"(sd3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
            s_scores[warp][tig * 2][gid]         = sd0;
            s_scores[warp][tig * 2 + 1][gid]     = sd1;
            s_scores[warp][tig * 2][gid + 8]     = sd2;
            s_scores[warp][tig * 2 + 1][gid + 8] = sd3;
            __syncthreads(); // Sync #2

            if (tid < QSA_GQA) {
                const int g = tid;
                float row_s[16];
                float rmax = -INFINITY;
#pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    if (ki < k_rem) {
                        const float sc = s_scores[0][g][ki] + s_scores[1][g][ki]
                                       + s_scores[2][g][ki] + s_scores[3][g][ki];
                        row_s[ki] = sc;
                        rmax = fmaxf(rmax, sc);
                    } else {
                        row_s[ki] = -INFINITY;
                    }
                }
                const float m_old = s_m[g];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old == -INFINITY) ? 0.0f : __expf(m_old - m_new);
                float l_add = 0.0f;
#pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    const float p = (row_s[ki] == -INFINITY) ? 0.0f : __expf(row_s[ki] - m_new);
                    s_p[g][ki] = __float2half_rn(p);
                    l_add += p;
                }
                s_m[g] = m_new;
                s_l[g] = fmaf(s_l[g], alpha, l_add);
                s_alpha[g] = alpha;
            }
            __syncthreads(); // Sync #3

            const float alpha_g = s_alpha[gid];
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tig * 2]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][8 + tig * 2]);
            const uint32_t zero_u = 0u;

#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o0[nt] *= alpha_g;
                o1[nt] *= alpha_g;
                float d2 = 0.0f, d3 = 0.0f;

                const int col = d_start + nt * 8 + gid;
                const __half2 h_lo = __halves2half2(s_v[tig * 2][col], s_v[tig * 2 + 1][col]);
                const __half2 h_hi = __halves2half2(s_v[8 + tig * 2][col], s_v[8 + tig * 2 + 1][col]);
                const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&h_lo);
                const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&h_hi);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(o0[nt]), "+f"(o1[nt]), "+f"(d2), "+f"(d3)
                    : "r"(pa0), "r"(zero_u), "r"(pa2), "r"(zero_u), "r"(vb0), "r"(vb1)
                );
            }
        }
    } else {
        for (int base = k_start; base < k_end; base += 16) {
            const int k_rem = min(16, k_end - base);

            qsa_load_kv_tile16<264>(s_k, s_v, k_cache, v_cache, k_scales, v_scales, my_sel, base, k_rem, kvh, kv_mode, warp, lane);
            __syncthreads();

            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int db = d_start + kt * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_k[gid][db + tig * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][db + tig * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_k[gid][db + 8 + tig * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][db + 8 + tig * 2]);

                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][db + tig * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_q[gid][db + 8 + tig * 2]);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(sd0), "+f"(sd1), "+f"(sd2), "+f"(sd3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
            s_scores[warp][tig * 2][gid]         = sd0;
            s_scores[warp][tig * 2 + 1][gid]     = sd1;
            s_scores[warp][tig * 2][gid + 8]     = sd2;
            s_scores[warp][tig * 2 + 1][gid + 8] = sd3;
            __syncthreads();

            if (tid < QSA_GQA) {
                const int g = tid;
                float row_s[16];
                float rmax = -INFINITY;
#pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    if (ki < k_rem) {
                        const float sc = s_scores[0][g][ki] + s_scores[1][g][ki]
                                       + s_scores[2][g][ki] + s_scores[3][g][ki];
                        row_s[ki] = sc;
                        rmax = fmaxf(rmax, sc);
                    } else {
                        row_s[ki] = -INFINITY;
                    }
                }
                const float m_old = s_m[g];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old == -INFINITY) ? 0.0f : __expf(m_old - m_new);
                float l_add = 0.0f;
#pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    const float p = (row_s[ki] == -INFINITY) ? 0.0f : __expf(row_s[ki] - m_new);
                    s_p[g][ki] = __float2half_rn(p);
                    l_add += p;
                }
                s_m[g] = m_new;
                s_l[g] = fmaf(s_l[g], alpha, l_add);
                s_alpha[g] = alpha;
            }
            __syncthreads();

            const float alpha_g = s_alpha[gid];
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tig * 2]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][8 + tig * 2]);
            const uint32_t zero_u = 0u;

#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o0[nt] *= alpha_g;
                o1[nt] *= alpha_g;
                float d2 = 0.0f, d3 = 0.0f;

                const int col = d_start + nt * 8 + gid;
                const __half2 h_lo = __halves2half2(s_v[tig * 2][col], s_v[tig * 2 + 1][col]);
                const __half2 h_hi = __halves2half2(s_v[8 + tig * 2][col], s_v[8 + tig * 2 + 1][col]);
                const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&h_lo);
                const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&h_hi);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(o0[nt]), "+f"(o1[nt]), "+f"(d2), "+f"(d3)
                    : "r"(pa0), "r"(zero_u), "r"(pa2), "r"(zero_u), "r"(vb0), "r"(vb1)
                );
            }
            __syncthreads();
        }
    }

    // 5. Write split-KV partials `part_m`, `part_l`, `part_o`
    if (tid < QSA_GQA) {
        const size_t meta_idx = ((size_t)t * QSA_NH + (h0 + tid)) * n_splits + sp;
        part_m[meta_idx] = s_m[tid];
        part_l[meta_idx] = s_l[tid];
    }
    const size_t meta_g = ((size_t)t * QSA_NH + (h0 + gid)) * n_splits + sp;
    float* dst_o = part_o + meta_g * QSA_HD;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c0 = d_start + nt * 8 + tig * 2;
        dst_o[c0]     = o0[nt];
        dst_o[c0 + 1] = o1[nt];
    }
}

// Split-KV Reduce + Fused Q Sigmoid Output Gate + Optional In-Place Q8 Activation Quantization!
//   When `attn_q8 != nullptr`, each warp of 32 consecutive channels directly quantizes its
//   32-element block into `attn_q8`/`attn_d8` in registers (ZERO extra `quantize_f32_to_q8` launch
//   and ZERO `attn_out` FP32 HBM round-trip before `o_proj`!).
// grid (T, QSA_NH = 16), block 256
extern "C" __global__ void __launch_bounds__(256) qsa_attn_reduce_gate(
    const float* __restrict__ part_o, // [T, 16, n_splits, 256]
    const float* __restrict__ part_m, // [T, 16, n_splits]
    const float* __restrict__ part_l, // [T, 16, n_splits]
    const float* __restrict__ q_full, // [T, 8192] (gate_h at offset h*512 + 256)
    float* __restrict__ attn_out,     // [T, 4096] (may be nullptr if attn_q8 != nullptr)
    int8_t* __restrict__ attn_q8,     // [T, 4096] or nullptr
    float* __restrict__ attn_d8,      // [T, 128] or nullptr
    float* __restrict__ zero_out,     // [T, 2048] f32 pre-zeroed for Split-K o_proj, or nullptr
    int n_splits
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    if (zero_out && h == 0) {
        float4* z4 = reinterpret_cast<float4*>(zero_out + (size_t)t * 2048);
        const float4 z0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        z4[d]       = z0;
        z4[d + 256] = z0;
    }

    const size_t base_meta = ((size_t)t * QSA_NH + h) * n_splits;
    float m_max = -INFINITY;
    for (int sp = 0; sp < n_splits; ++sp) {
        m_max = fmaxf(m_max, part_m[base_meta + sp]);
    }

    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float ls = part_l[base_meta + sp];
        if (ls <= 0.0f) continue;
        const float w = __expf(part_m[base_meta + sp] - m_max);
        l_sum += ls * w;
        o_sum = fmaf(part_o[(base_meta + sp) * QSA_HD + d], w, o_sum);
    }

    const float val = (l_sum > 0.0f) ? __fdividef(o_sum, l_sum) : 0.0f;
    const float gate = q_full[(size_t)t * (QSA_NH * 2 * QSA_HD) + (size_t)h * (2 * QSA_HD) + QSA_HD + d];
    const float y = val * sigmoidf(gate);
    const size_t out_off = ((size_t)t * QSA_NH + h) * QSA_HD + d;
    if (attn_out) attn_out[out_off] = y;
    if (attn_q8) {
        const float amax = warp_max(fabsf(y));
        const float sc = amax * (1.0f / 127.0f);
        const float inv_sc = amax > 0.0f ? __fdividef(127.0f, amax) : 0.0f;
        int q = __float2int_rn(y * inv_sc);
        q = max(-127, min(127, q));
        attn_q8[out_off] = (int8_t)q;
        if ((d & 31) == 0) {
            attn_d8[out_off >> 5] = sc;
        }
    }
}

// SM86 FP16 Tensor Core (`mma.sync.m16n8k16.f16`) Tiled FlashAttention for Dense Causal QSA Prefill!
//   Tiles `BQ = 16` query tokens x `BK = 16` KV tokens per CTA, dequantizing FP16 / INT8 / NVFP4 K & V
//   into shared memory ONCE per 16 queries (16x less KV traffic!) and computing BOTH `Q*K^T` AND `P*V`
//   on Ampere Tensor Cores, plus fused Q-sigmoid output gate directly into `attn_out` (ZERO `part_o`!).
//   Cuts `qsa_attn_splitkv` during prefill by ~15-20x (`75 ms` -> `~3.5 ms` at ctx=2048!).
// grid (ceil(T / 16), QSA_NH = 16), block 128 (4 warps)
extern "C" __global__ void __launch_bounds__(128, 3) qsa_attn_prefill_mma(
    const float* __restrict__ q,          // [T, 16, 256] f32
    const float* __restrict__ q_full,     // [T, 8192] f32 (gate_h at offset h*512 + 256)
    const void* __restrict__ k_cache,     // [max_ctx, 2, 256] f16, i8, or packed u8 (nvfp4)
    const void* __restrict__ v_cache,     // [max_ctx, 2, 256] f16, i8, or packed u8 (nvfp4)
    const __half* __restrict__ k_scales,  // [max_ctx, 2] or [max_ctx, 2, 16] f16
    const __half* __restrict__ v_scales,  // [max_ctx, 2] or [max_ctx, 2, 16] f16
    float* __restrict__ attn_out,         // [T, 16, 256] f32
    int pos0,
    int T,
    int kv_mode                           // 0 = FP16, 1 = INT8, 2 = NVFP4
) {
    __shared__ __align__(16) __half s_q[16][264];
    __shared__ __align__(16) __half s_k[16][264];
    __shared__ __align__(16) __half s_v[16][264];
    __shared__ float s_scores[4][16][16];
    __shared__ __align__(16) __half s_p[16][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    const int q_blk = blockIdx.x;
    const int h = blockIdx.y;        // 0..15
    const int kvh = h / QSA_GQA;     // 0..1
    const int tid = threadIdx.x;     // 0..127
    const int warp = tid >> 5;       // 0..3
    const int lane = tid & 31;       // 0..31
    const int gid = lane >> 2;       // 0..7
    const int tig = lane & 3;        // 0..3

    const int t0 = q_blk * 16;
    const int q_rem = min(16, T - t0);
    if (q_rem <= 0) return;

    const float scale = rsqrtf((float)QSA_HD); // 1/16

    // 1. Load pre-scaled Q[16, 256] -> s_q[16][256] (FP16)
    for (int idx = tid; idx < 16 * 256; idx += 128) {
        const int qi = idx >> 8;
        const int d = idx & 255;
        float v = (qi < q_rem) ? (q[((size_t)(t0 + qi) * QSA_NH + h) * QSA_HD + d] * scale) : 0.0f;
        s_q[qi][d] = __float2half_rn(v);
    }
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    __syncthreads();

    // Per-warp output accumulators: warp owns 64 cols (8 tiles of n=8: `d_base = warp*64 + nt*8`)
    float o0[8], o1[8], o2[8], o3[8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f;
    }

    const int k_max_blk = pos0 + t0 + q_rem; // strictly causal upper bound for this 16-query block!

    for (int k0 = 0; k0 < k_max_blk; k0 += 16) {
        const int k_rem = min(16, k_max_blk - k0);

        // 2. Warp-coalesced load & 1-cycle LUT dequantize of K[16, 256] and V[16, 256]!
        qsa_load_kv_tile16(s_k, s_v, k_cache, v_cache, k_scales, v_scales, nullptr, k0, k_rem, kvh, kv_mode, warp, lane);
        __syncthreads();

        // 3. Tensor Core Score GEMM: S[16, 16] = Q[16, 256] * K[16, 256]^T (4 warps split D=256!)
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f; // n = 0..7
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f; // n = 8..15
        const int d_start = warp * 64;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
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
        s_scores[warp][gid][tig * 2]          = sd0;
        s_scores[warp][gid][tig * 2 + 1]      = sd1;
        s_scores[warp][gid + 8][tig * 2]      = sd2;
        s_scores[warp][gid + 8][tig * 2 + 1]  = sd3;
        s_scores[warp][gid][8 + tig * 2]      = se0;
        s_scores[warp][gid][8 + tig * 2 + 1]  = se1;
        s_scores[warp][gid + 8][8 + tig * 2]  = se2;
        s_scores[warp][gid + 8][8 + tig * 2 + 1] = se3;
        __syncthreads();

        // 4. Exact Causal Mask + Online Softmax (16 threads = 16 Q rows)
        if (tid < 16) {
            const int qi = tid;
            const int q_pos = pos0 + t0 + qi;
            float row_s[16];
            float rmax = -INFINITY;
#pragma unroll
            for (int ki = 0; ki < 16; ++ki) {
                if (qi < q_rem && ki < k_rem && (k0 + ki) <= q_pos) {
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

        // 5. Tensor Core Output GEMM: O[16, 256] = alpha * O[16, 256] + P[16, 16] * V[16, 256]
        const float alpha_lo = s_alpha[gid];
        const float alpha_hi = s_alpha[gid + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tig * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][tig * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][8 + tig * 2]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][8 + tig * 2]);

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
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

    // 6. Final normalize + fused Q sigmoid output gate -> attn_out[T, 16, 256]
    const int d_start = warp * 64;
    const float inv_l_lo = (gid < q_rem && s_l[gid] > 0.0f) ? __fdividef(1.0f, s_l[gid]) : 0.0f;
    const float inv_l_hi = (gid + 8 < q_rem && s_l[gid + 8] > 0.0f) ? __fdividef(1.0f, s_l[gid + 8]) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c0 = d_start + nt * 8 + tig * 2;
        const int c1 = c0 + 1;
        if (gid < q_rem) {
            const int t = t0 + gid;
            const size_t gbase = (size_t)t * (QSA_NH * 2 * QSA_HD) + (size_t)h * (2 * QSA_HD) + QSA_HD;
            const size_t obase = ((size_t)t * QSA_NH + h) * QSA_HD;
            attn_out[obase + c0] = (o0[nt] * inv_l_lo) * sigmoidf(q_full[gbase + c0]);
            attn_out[obase + c1] = (o1[nt] * inv_l_lo) * sigmoidf(q_full[gbase + c1]);
        }
        if (gid + 8 < q_rem) {
            const int t = t0 + gid + 8;
            const size_t gbase = (size_t)t * (QSA_NH * 2 * QSA_HD) + (size_t)h * (2 * QSA_HD) + QSA_HD;
            const size_t obase = ((size_t)t * QSA_NH + h) * QSA_HD;
            attn_out[obase + c0] = (o2[nt] * inv_l_hi) * sigmoidf(q_full[gbase + c0]);
            attn_out[obase + c1] = (o3[nt] * inv_l_hi) * sigmoidf(q_full[gbase + c1]);
        }
    }
}

// SM86 FP16 Tensor Core (`mma.sync.m16n8k16.f16`) Sparse QSA Prefill Attention (`> 2048` ctx)!
//   Replaces split-KV + reduce fallback during long-context prefill:
//   - 1 CTA per `(query token t, KV head kvh)` -> `grid = (T, 2)` (up to 4,096 CTAs saturating 82 SMs!)
//   - Handles ALL 8 Q heads sharing `kvh` simultaneously -> dequantizes NVFP4/INT8/FP16 K & V ONCE!
//   - Fuses final softmax normalization + Q-sigmoid output gate directly into `attn_out[T, 16, 256]`!
//   - Eliminates `qsa_part_o` / `qsa_part_m` / `qsa_part_l` HBM round-trip (shrinks VRAM by 124 MB at C=2048!)
//     and eliminates `qsa_attn_reduce_gate` launch!
//
// grid (T, QSA_NKV = 2), block 128 (4 warps)
extern "C" __global__ void __launch_bounds__(128, 3) qsa_attn_sparse_prefill_mma(
    const float* __restrict__ q,          // [T, 16, 256] f32
    const float* __restrict__ q_full,     // [T, 8192] f32 (gate_h at offset h*512 + 256)
    const void* __restrict__ k_cache,     // [max_ctx, 2, 256] f16, i8, or packed u8 (nvfp4)
    const void* __restrict__ v_cache,     // [max_ctx, 2, 256] f16, i8, or packed u8 (nvfp4)
    const __half* __restrict__ k_scales,  // [max_ctx, 2] or [max_ctx, 2, 16] f16
    const __half* __restrict__ v_scales,  // [max_ctx, 2] or [max_ctx, 2, 16] f16
    const int* __restrict__ sel_pos,      // [T, 2052]
    const int* __restrict__ n_sel,        // [T] (-1 means dense 0..=pos0+t)
    float* __restrict__ attn_out,         // [T, 16, 256] f32
    int pos0,
    int kv_mode                           // 0 = FP16, 1 = INT8, 2 = NVFP4
) {
    __shared__ __align__(16) __half s_q[QSA_GQA][264]; // 4.2 KB (conflict-free stride 528B)
    __shared__ __align__(16) __half s_k[16][264];      // 8.4 KB (conflict-free stride 528B)
    __shared__ __align__(16) __half s_v[16][264];      // 8.4 KB (conflict-free stride 528B)
    __shared__ float s_scores[4][QSA_GQA][16];         // 2.0 KB
    __shared__ __align__(16) __half s_p[QSA_GQA][16];  // 256 B
    __shared__ float s_m[QSA_GQA];
    __shared__ float s_l[QSA_GQA];
    __shared__ float s_alpha[QSA_GQA];

    const int t = blockIdx.x;
    const int kvh = blockIdx.y; // 0..1
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int gid = lane >> 2;   // 0..7
    const int tig = lane & 3;    // 0..3
    const int h0 = kvh * QSA_GQA;

    const int ns = n_sel[t];
    const bool sparse = (ns >= 0);
    const int total_keys = sparse ? ns : (pos0 + t + 1);

    const float scale = rsqrtf((float)QSA_HD); // 1/16
    for (int idx = tid; idx < QSA_GQA * QSA_HD; idx += 128) {
        const int g = idx >> 8;
        const int d = idx & 255;
        s_q[g][d] = __float2half_rn(q[((size_t)t * QSA_NH + (h0 + g)) * QSA_HD + d] * scale);
    }
    if (tid < QSA_GQA) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    __syncthreads();

    float o0[8], o1[8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o0[nt] = 0.0f;
        o1[nt] = 0.0f;
    }

    const int* my_sel = sparse ? (sel_pos + (size_t)t * (QSA_TOP_BLOCKS * QSA_POOL + QSA_POOL)) : nullptr;
    const int d_start = warp * 64;

    if (kv_mode == 2) {
        // Software-pipelined NVFP4 fast path:
        // - Prefetches next tile's scattered NVFP4 K/V + scales into registers behind QK^T + Softmax + PV!
        // - Splits K and V unpack across barriers -> 3 `__syncthreads()` per tile instead of 4 (-25% syncs)!
        const int d8 = lane << 3;
        const int d_grp = lane >> 1;
        const uint32_t* kc_u32 = reinterpret_cast<const uint32_t*>(k_cache);
        const uint32_t* vc_u32 = reinterpret_cast<const uint32_t*>(v_cache);

        uint32_t kb[4], vb[4];
        __half sk[4], sv[4];
        auto prefetch_nvfp4 = [&](int b0, int rem) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int ki = warp + (it << 2);
                if (ki < rem) {
                    const int kp = my_sel ? __ldg(&my_sel[b0 + ki]) : (b0 + ki);
                    const size_t row = (size_t)kp * QSA_NKV + kvh;
                    kb[it] = __ldg(&kc_u32[row * 32 + lane]);
                    vb[it] = __ldg(&vc_u32[row * 32 + lane]);
                    sk[it] = __ldg(&k_scales[row * 16 + d_grp]);
                    sv[it] = __ldg(&v_scales[row * 16 + d_grp]);
                } else {
                    kb[it] = 0u;
                    vb[it] = 0u;
                    sk[it] = __ushort_as_half(0);
                    sv[it] = __ushort_as_half(0);
                }
            }
        };
        auto unpack_nvfp4 = [&](__half (*s_dst)[264], const uint32_t (&b4)[4], const __half (&sc)[4]) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int ki = warp + (it << 2);
                const __half2 s2 = __half2half2(sc[it]);
                const uint32_t w = b4[it];
                const __half2 h0 = __hmul2(e2m1_byte_to_h2(w), s2);
                const __half2 h1 = __hmul2(e2m1_byte_to_h2(w >> 8), s2);
                const __half2 h2 = __hmul2(e2m1_byte_to_h2(w >> 16), s2);
                const __half2 h3 = __hmul2(e2m1_byte_to_h2(w >> 24), s2);
                *reinterpret_cast<uint4*>(&s_dst[ki][d8]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3)
                );
            }
        };

        if (total_keys > 0) {
            prefetch_nvfp4(0, min(16, total_keys));
        }

        for (int base = 0; base < total_keys; base += 16) {
            const int k_rem = min(16, total_keys - base);

            // 1. Unpack K into s_k (safe: QK^T of prev tile finished 2 syncs ago)
            unpack_nvfp4(s_k, kb, sk);
            __syncthreads(); // Sync #1: s_k ready & prev PV done reading s_v

            // 2. Unpack V into s_v, then immediately issue GMEM prefetch for next tile!
            unpack_nvfp4(s_v, vb, sv);
            if (base + 16 < total_keys) {
                prefetch_nvfp4(base + 16, min(16, total_keys - base - 16));
            }

            // 3. Tensor Core Score GEMM: S_T[16, 8] = K[16, 256] * Q[8, 256]^T
            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int db = d_start + kt * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_k[gid][db + tig * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][db + tig * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_k[gid][db + 8 + tig * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][db + 8 + tig * 2]);

                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][db + tig * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_q[gid][db + 8 + tig * 2]);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(sd0), "+f"(sd1), "+f"(sd2), "+f"(sd3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
            s_scores[warp][tig * 2][gid]         = sd0;
            s_scores[warp][tig * 2 + 1][gid]     = sd1;
            s_scores[warp][tig * 2][gid + 8]     = sd2;
            s_scores[warp][tig * 2 + 1][gid + 8] = sd3;
            __syncthreads(); // Sync #2: s_scores & s_v both ready

            // 4. Online Softmax across 16 KV tokens (8 threads = 8 Q heads)
            if (tid < QSA_GQA) {
                const int g = tid;
                float row_s[16];
                float rmax = -INFINITY;
#pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    if (ki < k_rem) {
                        const float sc = s_scores[0][g][ki] + s_scores[1][g][ki]
                                       + s_scores[2][g][ki] + s_scores[3][g][ki];
                        row_s[ki] = sc;
                        rmax = fmaxf(rmax, sc);
                    } else {
                        row_s[ki] = -INFINITY;
                    }
                }
                const float m_old = s_m[g];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old == -INFINITY) ? 0.0f : __expf(m_old - m_new);
                float l_add = 0.0f;
#pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    const float p = (row_s[ki] == -INFINITY) ? 0.0f : __expf(row_s[ki] - m_new);
                    s_p[g][ki] = __float2half_rn(p);
                    l_add += p;
                }
                s_m[g] = m_new;
                s_l[g] = fmaf(s_l[g], alpha, l_add);
                s_alpha[g] = alpha;
            }
            __syncthreads(); // Sync #3: s_p & s_alpha ready

            // 5. Tensor Core Output GEMM: O[8, 256] = alpha * O[8, 256] + P[8, 16] * V[16, 256]
            const float alpha_g = s_alpha[gid];
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tig * 2]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][8 + tig * 2]);
            const uint32_t zero_u = 0u;

#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o0[nt] *= alpha_g;
                o1[nt] *= alpha_g;
                float d2 = 0.0f, d3 = 0.0f;

                const int col = d_start + nt * 8 + gid;
                const __half2 h_lo = __halves2half2(s_v[tig * 2][col], s_v[tig * 2 + 1][col]);
                const __half2 h_hi = __halves2half2(s_v[8 + tig * 2][col], s_v[8 + tig * 2 + 1][col]);
                const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&h_lo);
                const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&h_hi);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(o0[nt]), "+f"(o1[nt]), "+f"(d2), "+f"(d3)
                    : "r"(pa0), "r"(zero_u), "r"(pa2), "r"(zero_u), "r"(vb0), "r"(vb1)
                );
            }
        }
    } else if (kv_mode == 1) {
        // Software-pipelined INT8 sparse prefill fast path (3 syncs/tile + register prefetch)!
        const int d8 = lane << 3;
        const uint2* kc_u2 = reinterpret_cast<const uint2*>(k_cache);
        const uint2* vc_u2 = reinterpret_cast<const uint2*>(v_cache);

        uint2 kb[4], vb[4];
        __half sk[4], sv[4];
        auto prefetch_int8 = [&](int b0, int rem) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int ki = warp + (it << 2);
                if (ki < rem) {
                    const int kp = my_sel ? __ldg(&my_sel[b0 + ki]) : (b0 + ki);
                    const size_t row = (size_t)kp * QSA_NKV + kvh;
                    kb[it] = __ldg(&kc_u2[row * 32 + lane]);
                    vb[it] = __ldg(&vc_u2[row * 32 + lane]);
                    sk[it] = __ldg(&k_scales[row]);
                    sv[it] = __ldg(&v_scales[row]);
                } else {
                    kb[it] = make_uint2(0u, 0u);
                    vb[it] = make_uint2(0u, 0u);
                    sk[it] = __ushort_as_half(0);
                    sv[it] = __ushort_as_half(0);
                }
            }
        };
        auto unpack_int8 = [&](__half (*s_dst)[264], const uint2 (&b4)[4], const __half (&sc)[4]) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int ki = warp + (it << 2);
                const __half2 s2 = __half2half2(sc[it]);
                const uint32_t u0 = b4[it].x ^ 0x80808080u;
                const uint32_t u1 = b4[it].y ^ 0x80808080u;
                const __half2 h0 = __hmul2(i8x2_to_h2_qsa(u0, 0x4140u), s2);
                const __half2 h1 = __hmul2(i8x2_to_h2_qsa(u0, 0x4342u), s2);
                const __half2 h2 = __hmul2(i8x2_to_h2_qsa(u1, 0x4140u), s2);
                const __half2 h3 = __hmul2(i8x2_to_h2_qsa(u1, 0x4342u), s2);
                *reinterpret_cast<uint4*>(&s_dst[ki][d8]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3)
                );
            }
        };

        if (total_keys > 0) {
            prefetch_int8(0, min(16, total_keys));
        }

        for (int base = 0; base < total_keys; base += 16) {
            const int k_rem = min(16, total_keys - base);

            unpack_int8(s_k, kb, sk);
            __syncthreads(); // Sync #1

            unpack_int8(s_v, vb, sv);
            if (base + 16 < total_keys) {
                prefetch_int8(base + 16, min(16, total_keys - base - 16));
            }

            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int db = d_start + kt * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_k[gid][db + tig * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][db + tig * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_k[gid][db + 8 + tig * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][db + 8 + tig * 2]);

                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][db + tig * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_q[gid][db + 8 + tig * 2]);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(sd0), "+f"(sd1), "+f"(sd2), "+f"(sd3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
            s_scores[warp][tig * 2][gid]         = sd0;
            s_scores[warp][tig * 2 + 1][gid]     = sd1;
            s_scores[warp][tig * 2][gid + 8]     = sd2;
            s_scores[warp][tig * 2 + 1][gid + 8] = sd3;
            __syncthreads(); // Sync #2

            if (tid < QSA_GQA) {
                const int g = tid;
                float row_s[16];
                float rmax = -INFINITY;
#pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    if (ki < k_rem) {
                        const float sc = s_scores[0][g][ki] + s_scores[1][g][ki]
                                       + s_scores[2][g][ki] + s_scores[3][g][ki];
                        row_s[ki] = sc;
                        rmax = fmaxf(rmax, sc);
                    } else {
                        row_s[ki] = -INFINITY;
                    }
                }
                const float m_old = s_m[g];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old == -INFINITY) ? 0.0f : __expf(m_old - m_new);
                float l_add = 0.0f;
#pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    const float p = (row_s[ki] == -INFINITY) ? 0.0f : __expf(row_s[ki] - m_new);
                    s_p[g][ki] = __float2half_rn(p);
                    l_add += p;
                }
                s_m[g] = m_new;
                s_l[g] = fmaf(s_l[g], alpha, l_add);
                s_alpha[g] = alpha;
            }
            __syncthreads(); // Sync #3

            const float alpha_g = s_alpha[gid];
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tig * 2]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][8 + tig * 2]);
            const uint32_t zero_u = 0u;

#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o0[nt] *= alpha_g;
                o1[nt] *= alpha_g;
                float d2 = 0.0f, d3 = 0.0f;

                const int col = d_start + nt * 8 + gid;
                const __half2 h_lo = __halves2half2(s_v[tig * 2][col], s_v[tig * 2 + 1][col]);
                const __half2 h_hi = __halves2half2(s_v[8 + tig * 2][col], s_v[8 + tig * 2 + 1][col]);
                const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&h_lo);
                const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&h_hi);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(o0[nt]), "+f"(o1[nt]), "+f"(d2), "+f"(d3)
                    : "r"(pa0), "r"(zero_u), "r"(pa2), "r"(zero_u), "r"(vb0), "r"(vb1)
                );
            }
        }
    } else {
        for (int base = 0; base < total_keys; base += 16) {
            const int k_rem = min(16, total_keys - base);

            qsa_load_kv_tile16<264>(s_k, s_v, k_cache, v_cache, k_scales, v_scales, my_sel, base, k_rem, kvh, kv_mode, warp, lane);
            __syncthreads();

            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int db = d_start + kt * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_k[gid][db + tig * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][db + tig * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_k[gid][db + 8 + tig * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][db + 8 + tig * 2]);

                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][db + tig * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_q[gid][db + 8 + tig * 2]);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(sd0), "+f"(sd1), "+f"(sd2), "+f"(sd3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
            s_scores[warp][tig * 2][gid]         = sd0;
            s_scores[warp][tig * 2 + 1][gid]     = sd1;
            s_scores[warp][tig * 2][gid + 8]     = sd2;
            s_scores[warp][tig * 2 + 1][gid + 8] = sd3;
            __syncthreads();

            if (tid < QSA_GQA) {
                const int g = tid;
                float row_s[16];
                float rmax = -INFINITY;
#pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    if (ki < k_rem) {
                        const float sc = s_scores[0][g][ki] + s_scores[1][g][ki]
                                       + s_scores[2][g][ki] + s_scores[3][g][ki];
                        row_s[ki] = sc;
                        rmax = fmaxf(rmax, sc);
                    } else {
                        row_s[ki] = -INFINITY;
                    }
                }
                const float m_old = s_m[g];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old == -INFINITY) ? 0.0f : __expf(m_old - m_new);
                float l_add = 0.0f;
#pragma unroll
                for (int ki = 0; ki < 16; ++ki) {
                    const float p = (row_s[ki] == -INFINITY) ? 0.0f : __expf(row_s[ki] - m_new);
                    s_p[g][ki] = __float2half_rn(p);
                    l_add += p;
                }
                s_m[g] = m_new;
                s_l[g] = fmaf(s_l[g], alpha, l_add);
                s_alpha[g] = alpha;
            }
            __syncthreads();

            const float alpha_g = s_alpha[gid];
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tig * 2]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][8 + tig * 2]);
            const uint32_t zero_u = 0u;

#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o0[nt] *= alpha_g;
                o1[nt] *= alpha_g;
                float d2 = 0.0f, d3 = 0.0f;

                const int col = d_start + nt * 8 + gid;
                const __half2 h_lo = __halves2half2(s_v[tig * 2][col], s_v[tig * 2 + 1][col]);
                const __half2 h_hi = __halves2half2(s_v[8 + tig * 2][col], s_v[8 + tig * 2 + 1][col]);
                const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&h_lo);
                const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&h_hi);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(o0[nt]), "+f"(o1[nt]), "+f"(d2), "+f"(d3)
                    : "r"(pa0), "r"(zero_u), "r"(pa2), "r"(zero_u), "r"(vb0), "r"(vb1)
                );
            }
            __syncthreads();
        }
    }

    // 5. Final normalize + fused Q sigmoid output gate directly into `attn_out[t, h, 256]`!
    const int h = h0 + gid;
    const float inv_l = (s_l[gid] > 0.0f) ? __fdividef(1.0f, s_l[gid]) : 0.0f;
    const size_t gbase = (size_t)t * (QSA_NH * 2 * QSA_HD) + (size_t)h * (2 * QSA_HD) + QSA_HD;
    const size_t obase = ((size_t)t * QSA_NH + h) * QSA_HD;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c0 = d_start + nt * 8 + tig * 2;
        const int c1 = c0 + 1;
        attn_out[obase + c0] = (o0[nt] * inv_l) * sigmoidf(q_full[gbase + c0]);
        attn_out[obase + c1] = (o1[nt] * inv_l) * sigmoidf(q_full[gbase + c1]);
    }
}
