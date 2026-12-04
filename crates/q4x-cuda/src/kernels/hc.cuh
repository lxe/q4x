// Qwen4-35B-A3B GatedResidual Hyper-Connections (`hc_count=4`, `hc_lowrank=256`, `D=2048`).
//
// Exact forward equations (verified against qwen4exp.cpp & exllamav3/modules/hyperconnections.py):
//   streams: [T, 4, D] FP32
//   1. normed[t, c, d] = rms_norm(streams[t, c, :], eps) * (1.0 + hc_norm[c, d])
//   2. flat[t, 0..4D]  = flatten(normed[t])
//   3. lo[t, r]        = silu((flat[t] . down[r]) / 4.0)                    (r = 0..256)
//   4. gate[t, c, d]   = sigmoid(lo[t] . up[c*D + d])                       (c = 0..3, d = 0..D)
//   5. mixed[t, d]     = 0.25 * sum_{c=0..3} gate[t, c, d] * normed[t, c, d]
//   6. post[t, c]      = 2.0 * sigmoid((flat[t] . inject[c]) / 4.0)         (site form only)
//   Combine after sublayer:
//   7. streams[t, c, d] += post[t, c] * sublayer_out[t, d]
//
// Decode (`T <= 16`) uses fast dedicated BF16 GEMV kernels + fused norm/gate/mix so each HC site
// takes only 3 ultra-light launches with zero cuBLAS overhead. Prefill (`T > 16`) uses `hc_norm_bf16`
// + cuBLAS BF16 GEMMs for `down`/`up`/`inject` + `hc_mix_apply`.
#pragma once

#include "common.cuh"

// Expand [T, D] BF16 token embeddings into [T, HC, D] FP32 residual streams.
// grid (ceil(T * D / 256)), block 256
extern "C" __global__ void hc_expand_streams_bf16(
    const uint16_t* __restrict__ embed_bf16,
    float* __restrict__ streams,
    int T,
    int D,
    int HC
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    const int t = idx / D;
    const int d = idx % D;
    const float v = bf16_to_f32(embed_bf16[idx]);
    float* dst = streams + (size_t)t * HC * D + d;
    for (int c = 0; c < HC; ++c) {
        dst[c * D] = v;
    }
}

// Grouped per-stream RMSNorm with (1.0 + hc_norm) weight:
//   streams: [T, HC, D] f32 -> normed_f32: [T, HC * D] f32, optional normed_bf16: [T, HC * D] bf16
// grid (T, HC), block 256
extern "C" __global__ void hc_grouped_norm(
    const float* __restrict__ streams,
    const uint16_t* __restrict__ hc_norm_w,
    float* __restrict__ normed_f32,
    uint16_t* __restrict__ normed_bf16, // may be nullptr
    int D,
    int HC,
    float eps
) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int c = blockIdx.y;
    const size_t base = ((size_t)t * HC + c) * D;
    const float* x = streams + base;
    const uint16_t* w = hc_norm_w + (size_t)c * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = x[d];
        ss += v * v;
    }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / (float)D + eps);
    float* out_f = normed_f32 + base;
    uint16_t* out_b = normed_bf16 ? (normed_bf16 + base) : nullptr;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float y = x[d] * inv * (1.0f + bf16_to_f32(w[d]));
        out_f[d] = y;
        if (out_b) out_b[d] = f32_to_bf16(y);
    }
}

template <int MT>
__device__ __forceinline__ void hc_down_inject_impl(
    const float* __restrict__ normed,
    const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inject,
    float* __restrict__ lo,
    float* __restrict__ post,
    int T,
    int HCD,
    int LR,
    int HC
) {
    // 1 row per block, 256 threads (8 warps) -> 260 blocks across 82 SMs (3.2 blocks/SM!)
    __shared__ float sh[8][MT];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_rows = LR + (w_inject ? HC : 0);
    if (row >= total_rows) return;

    const bool is_inj = row >= LR;
    const uint16_t* wrow = is_inj
        ? (w_inject + (size_t)(row - LR) * HCD)
        : (w_down + (size_t)row * HCD);

    float acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.0f;

    for (int k = tid * 8; k < HCD; k += 2048) {
        const uint4 raw = *(const uint4*)(wrow + k);
        const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float wv[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f2 = __bfloat1622float2(bw[j]);
            wv[2 * j] = f2.x;
            wv[2 * j + 1] = f2.y;
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < T) {
                const float4* xp = reinterpret_cast<const float4*>(normed + (size_t)t * HCD + k);
                float4 x0 = xp[0], x1 = xp[1];
                acc[t] = fmaf(wv[0], x0.x, acc[t]);
                acc[t] = fmaf(wv[1], x0.y, acc[t]);
                acc[t] = fmaf(wv[2], x0.z, acc[t]);
                acc[t] = fmaf(wv[3], x0.w, acc[t]);
                acc[t] = fmaf(wv[4], x1.x, acc[t]);
                acc[t] = fmaf(wv[5], x1.y, acc[t]);
                acc[t] = fmaf(wv[6], x1.z, acc[t]);
                acc[t] = fmaf(wv[7], x1.w, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < T) {
            float s = warp_sum(acc[t]);
            if (lane == 0) sh[warp][t] = s;
        }
    }
    __syncthreads();

    if (tid < T) {
        const float inv_hc = 1.0f / (float)HC;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += sh[w][tid];
        if (is_inj) {
            post[(size_t)tid * HC + (row - LR)] = 2.0f * sigmoidf(s * inv_hc);
        } else {
            lo[(size_t)tid * LR + row] = siluf(s * inv_hc);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) hc_down_inject_decode(
    const float* __restrict__ normed,
    const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inject,
    float* __restrict__ lo,
    float* __restrict__ post,
    int T,
    int HCD,
    int LR,
    int HC
) {
    if (T == 1)      hc_down_inject_impl<1>(normed, w_down, w_inject, lo, post, 1, HCD, LR, HC);
    else if (T <= 8) hc_down_inject_impl<8>(normed, w_down, w_inject, lo, post, T, HCD, LR, HC);
    else             hc_down_inject_impl<16>(normed, w_down, w_inject, lo, post, T, HCD, LR, HC);
}

// Zero-loop-barrier 2-row-in-registers `hc_down_inject` for `T in 2..=8` (speculative verify M=8):
// 2 rows per CTA (130 blocks saturating all 82 SMs on RTX 3090), 256 threads, full 16B `uint4`
// weight loads, ZERO `__syncthreads()` inside the 4-iteration K-loop, 2x fewer L2 reads of `normed`.
extern "C" __global__ void __launch_bounds__(256) hc_down_inject_t8(
    const float* __restrict__ normed,
    const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inject,
    float* __restrict__ lo,
    float* __restrict__ post,
    int T,
    int HCD,
    int LR,
    int HC
) {
    __shared__ float sh0[8][8];
    __shared__ float sh1[8][8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_rows = LR + (w_inject ? HC : 0);
    const int row0 = blockIdx.x * 2;
    const int row1 = row0 + 1;
    if (row0 >= total_rows) return;
    const bool valid1 = (row1 < total_rows);

    const bool is_inj0 = row0 >= LR;
    const bool is_inj1 = row1 >= LR;
    const uint16_t* wrow0 = is_inj0
        ? (w_inject + (size_t)(row0 - LR) * HCD)
        : (w_down + (size_t)row0 * HCD);
    const uint16_t* wrow1 = valid1
        ? (is_inj1 ? (w_inject + (size_t)(row1 - LR) * HCD) : (w_down + (size_t)row1 * HCD))
        : nullptr;

    float acc0[8], acc1[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    for (int k = tid * 8; k < HCD; k += 2048) {
        const uint4 raw0 = *(const uint4*)(wrow0 + k);
        const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
        float w0[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f2 = __bfloat1622float2(bw0[j]);
            w0[2 * j] = f2.x;
            w0[2 * j + 1] = f2.y;
        }
        float w1[8];
        if (valid1) {
            const uint4 raw1 = *(const uint4*)(wrow1 + k);
            const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __bfloat1622float2(bw1[j]);
                w1[2 * j] = f2.x;
                w1[2 * j + 1] = f2.y;
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < T) {
                const float4* xp = reinterpret_cast<const float4*>(normed + (size_t)t * HCD + k);
                const float4 x0 = xp[0], x1 = xp[1];
                acc0[t] = fmaf(w0[0], x0.x, acc0[t]);
                acc0[t] = fmaf(w0[1], x0.y, acc0[t]);
                acc0[t] = fmaf(w0[2], x0.z, acc0[t]);
                acc0[t] = fmaf(w0[3], x0.w, acc0[t]);
                acc0[t] = fmaf(w0[4], x1.x, acc0[t]);
                acc0[t] = fmaf(w0[5], x1.y, acc0[t]);
                acc0[t] = fmaf(w0[6], x1.z, acc0[t]);
                acc0[t] = fmaf(w0[7], x1.w, acc0[t]);
                if (valid1) {
                    acc1[t] = fmaf(w1[0], x0.x, acc1[t]);
                    acc1[t] = fmaf(w1[1], x0.y, acc1[t]);
                    acc1[t] = fmaf(w1[2], x0.z, acc1[t]);
                    acc1[t] = fmaf(w1[3], x0.w, acc1[t]);
                    acc1[t] = fmaf(w1[4], x1.x, acc1[t]);
                    acc1[t] = fmaf(w1[5], x1.y, acc1[t]);
                    acc1[t] = fmaf(w1[6], x1.z, acc1[t]);
                    acc1[t] = fmaf(w1[7], x1.w, acc1[t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < T) {
            float s0 = warp_sum(acc0[t]);
            if (lane == 0) sh0[warp][t] = s0;
            if (valid1) {
                float s1 = warp_sum(acc1[t]);
                if (lane == 0) sh1[warp][t] = s1;
            }
        }
    }
    __syncthreads();

    if (tid < T) {
        const float inv_hc = 1.0f / (float)HC;
        float s0 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s0 += sh0[w][tid];
        if (is_inj0) post[(size_t)tid * HC + (row0 - LR)] = 2.0f * sigmoidf(s0 * inv_hc);
        else         lo[(size_t)tid * LR + row0] = siluf(s0 * inv_hc);
    } else if (valid1 && tid >= 32 && tid < 32 + T) {
        const int t = tid - 32;
        const float inv_hc = 1.0f / (float)HC;
        float s1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s1 += sh1[w][t];
        if (is_inj1) post[(size_t)t * HC + (row1 - LR)] = 2.0f * sigmoidf(s1 * inv_hc);
        else         lo[(size_t)t * LR + row1] = siluf(s1 * inv_hc);
    }
}

template <int MT>
__device__ __forceinline__ void hc_up_mix_impl(
    const float* __restrict__ lo,
    const float* __restrict__ normed,
    const uint16_t* __restrict__ w_up,
    float* __restrict__ mixed,
    float* __restrict__ s_lo,
    int T,
    int D,
    int LR,
    int HC
) {
    const int d = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;

    // Cache `lo[0..T, 0..LR]` in shared memory ONCE per block (LR == 256 -> 1 KB for T=1!)
    if (LR == 256) {
        for (int idx = threadIdx.x; idx < T * 256; idx += 128) {
            s_lo[idx] = lo[idx];
        }
        __syncthreads();
    }
    if (d >= D) return;

    if (LR == 256 && HC == 4) {
        // Fast 4-way MLP path: issue ALL 4 1MB-strided stream uint4 loads in flight together!
        const int r = lane * 8;
        const uint4 raw0 = *(const uint4*)(w_up + (size_t)(0 * D + d) * 256 + r);
        const uint4 raw1 = *(const uint4*)(w_up + (size_t)(1 * D + d) * 256 + r);
        const uint4 raw2 = *(const uint4*)(w_up + (size_t)(2 * D + d) * 256 + r);
        const uint4 raw3 = *(const uint4*)(w_up + (size_t)(3 * D + d) * 256 + r);

        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&raw3);

        float2 w00 = __bfloat1622float2(b0[0]), w01 = __bfloat1622float2(b0[1]), w02 = __bfloat1622float2(b0[2]), w03 = __bfloat1622float2(b0[3]);
        float2 w10 = __bfloat1622float2(b1[0]), w11 = __bfloat1622float2(b1[1]), w12 = __bfloat1622float2(b1[2]), w13 = __bfloat1622float2(b1[3]);
        float2 w20 = __bfloat1622float2(b2[0]), w21 = __bfloat1622float2(b2[1]), w22 = __bfloat1622float2(b2[2]), w23 = __bfloat1622float2(b2[3]);
        float2 w30 = __bfloat1622float2(b3[0]), w31 = __bfloat1622float2(b3[1]), w32 = __bfloat1622float2(b3[2]), w33 = __bfloat1622float2(b3[3]);

#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < T) {
                const float4* lp = reinterpret_cast<const float4*>(s_lo + t * 256 + r);
                const float4 l0 = lp[0], l1 = lp[1];
                float a0 = fmaf(w00.x, l0.x, fmaf(w00.y, l0.y, fmaf(w01.x, l0.z, fmaf(w01.y, l0.w,
                           fmaf(w02.x, l1.x, fmaf(w02.y, l1.y, fmaf(w03.x, l1.z, w03.y * l1.w)))))));
                float a1 = fmaf(w10.x, l0.x, fmaf(w10.y, l0.y, fmaf(w11.x, l0.z, fmaf(w11.y, l0.w,
                           fmaf(w12.x, l1.x, fmaf(w12.y, l1.y, fmaf(w13.x, l1.z, w13.y * l1.w)))))));
                float a2 = fmaf(w20.x, l0.x, fmaf(w20.y, l0.y, fmaf(w21.x, l0.z, fmaf(w21.y, l0.w,
                           fmaf(w22.x, l1.x, fmaf(w22.y, l1.y, fmaf(w23.x, l1.z, w23.y * l1.w)))))));
                float a3 = fmaf(w30.x, l0.x, fmaf(w30.y, l0.y, fmaf(w31.x, l0.z, fmaf(w31.y, l0.w,
                           fmaf(w32.x, l1.x, fmaf(w32.y, l1.y, fmaf(w33.x, l1.z, w33.y * l1.w)))))));
                a0 = warp_sum(a0);
                a1 = warp_sum(a1);
                a2 = warp_sum(a2);
                a3 = warp_sum(a3);
                if (lane == 0) {
                    const size_t base = (size_t)t * 4 * D + d;
                    float sm = sigmoidf(a0) * normed[base + 0 * D]
                             + sigmoidf(a1) * normed[base + 1 * D]
                             + sigmoidf(a2) * normed[base + 2 * D]
                             + sigmoidf(a3) * normed[base + 3 * D];
                    mixed[(size_t)t * D + d] = sm * 0.25f;
                }
            }
        }
        return;
    }

    float sum_mixed[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) sum_mixed[t] = 0.0f;

    for (int c = 0; c < HC; ++c) {
        const uint16_t* wrow = w_up + (size_t)(c * D + d) * LR;
        float acc[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.0f;

        for (int r = lane * 8; r < LR; r += 256) {
            const uint4 raw = *(const uint4*)(wrow + r);
            const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float wv[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __bfloat1622float2(bw[j]);
                wv[2 * j] = f2.x;
                wv[2 * j + 1] = f2.y;
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t < T) {
                    const float4* lp = reinterpret_cast<const float4*>(lo + (size_t)t * LR + r);
                    float4 l0 = lp[0], l1 = lp[1];
                    acc[t] = fmaf(wv[0], l0.x, acc[t]);
                    acc[t] = fmaf(wv[1], l0.y, acc[t]);
                    acc[t] = fmaf(wv[2], l0.z, acc[t]);
                    acc[t] = fmaf(wv[3], l0.w, acc[t]);
                    acc[t] = fmaf(wv[4], l1.x, acc[t]);
                    acc[t] = fmaf(wv[5], l1.y, acc[t]);
                    acc[t] = fmaf(wv[6], l1.z, acc[t]);
                    acc[t] = fmaf(wv[7], l1.w, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < T) {
                float dot = warp_sum(acc[t]);
                if (lane == 0) {
                    sum_mixed[t] = fmaf(sigmoidf(dot), normed[(size_t)(t * HC + c) * D + d], sum_mixed[t]);
                }
            }
        }
    }

    if (lane == 0) {
        const float inv_hc = 1.0f / (float)HC;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < T) mixed[(size_t)t * D + d] = sum_mixed[t] * inv_hc;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) hc_up_mix_decode(
    const float* __restrict__ lo,
    const float* __restrict__ normed,
    const uint16_t* __restrict__ w_up,
    float* __restrict__ mixed,
    int T,
    int D,
    int LR,
    int HC
) {
    __shared__ float s_lo[Q4X_MAXT * 256];
    if (T == 1)      hc_up_mix_impl<1>(lo, normed, w_up, mixed, s_lo, 1, D, LR, HC);
    else if (T <= 8) hc_up_mix_impl<8>(lo, normed, w_up, mixed, s_lo, T, D, LR, HC);
    else             hc_up_mix_impl<16>(lo, normed, w_up, mixed, s_lo, T, D, LR, HC);
}

// Prefill helper: apply silu(x / HC) and convert to bf16 for cuBLAS up-GEMM
extern "C" __global__ void hc_silu_div_bf16(
    const float* __restrict__ in_f32,
    uint16_t* __restrict__ out_bf16,
    int n,
    float inv_hc
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out_bf16[i] = f32_to_bf16(siluf(in_f32[i] * inv_hc));
}

// Generic helper: apply silu(x / HC) in place (for Q8_0 HC weights)
extern "C" __global__ void hc_silu_div_f32(
    float* __restrict__ buf,
    int n,
    float inv_hc
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = siluf(buf[i] * inv_hc);
}

// Prefill helper: apply 2 * sigmoid(x / HC) in place on post[T, HC]
extern "C" __global__ void hc_post_act_inplace(float* __restrict__ post, int n, float inv_hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) post[i] = 2.0f * sigmoidf(post[i] * inv_hc);
}

// Prefill helper: given up_logits[T, HC * D] and normed[T, HC * D], compute mixed[T, D]
// grid (ceil(T * D / 256)), block 256
extern "C" __global__ void hc_apply_up_mix(
    const float* __restrict__ up_logits,
    const float* __restrict__ normed,
    float* __restrict__ mixed,
    int T,
    int D,
    int HC
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    const int t = idx / D;
    const int d = idx % D;
    float s = 0.0f;
    for (int c = 0; c < HC; ++c) {
        const size_t off = ((size_t)t * HC + c) * D + d;
        s = fmaf(sigmoidf(up_logits[off]), normed[off], s);
    }
    mixed[idx] = s / (float)HC;
}

// HC combine: streams[t, c, d] += post[t, c] * sublayer_out[t, d]
// grid (ceil(T * D / 256)), block 256
extern "C" __global__ void hc_combine(
    float* __restrict__ streams,
    const float* __restrict__ sublayer_out,
    const float* __restrict__ post,
    int T,
    int D,
    int HC
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    const int t = idx / D;
    const int d = idx % D;
    const float y = sublayer_out[idx];
    float* st = streams + (size_t)t * HC * D + d;
    const float* pt = post + (size_t)t * HC;
    for (int c = 0; c < HC; ++c) {
        st[c * D] = fmaf(pt[c], y, st[c * D]);
    }
}

// MTP input fusion:
//   norm_emb = rms_norm(emb, 1+pre_fc_norm_emb)   [T, D]
//   norm_hid = grouped_rms_norm(streams, 1+pre_fc_norm_hid) [T, 4, D]
//   out_stream[t, c, d] = fc_embedding(norm_emb)[t, d] + fc_hidden(norm_hid[t, c])[t, d]
// (Uses standard norm kernels + matmuls; this helper adds broadcast emb_proj to each stream.)
extern "C" __global__ void mtp_add_emb_to_streams(
    float* __restrict__ streams,          // [T, HC, D] (already holds fc_hidden(norm_hid))
    const float* __restrict__ emb_proj,   // [T, D] (holds fc_embedding(norm_emb))
    int T,
    int D,
    int HC
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    const int t = idx / D;
    const int d = idx % D;
    const float e = emb_proj[idx];
    float* st = streams + (size_t)t * HC * D + d;
    for (int c = 0; c < HC; ++c) {
        st[c * D] += e;
    }
}
