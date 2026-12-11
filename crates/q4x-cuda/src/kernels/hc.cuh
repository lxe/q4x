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

// Grouped per-stream RMSNorm with (1.0 + hc_norm) weight, optionally zeroing `lo_zero`
// for MMA Split-K accumulation in `hc_down_inject_mma_t8`!
// grid (T, HC), block 256
extern "C" __global__ void __launch_bounds__(256) hc_grouped_norm(
    const float* __restrict__ streams,
    const uint16_t* __restrict__ hc_norm_w,
    float* __restrict__ normed_f32,
    uint16_t* __restrict__ normed_bf16, // may be nullptr
    float* __restrict__ lo_zero,        // [T, 256] or nullptr (zeroed by block (0,0))
    __half* __restrict__ normed_f16,    // [T, 4 * D] f16 or nullptr (weight-only Q8 HC decode)
    int T,
    int D,
    int HC,
    float eps
) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int c = blockIdx.y;
    if (t == 0 && c == 0 && lo_zero) {
        const int n_lo = T * (Q4X_LR + Q4X_HC); // lo [T, 256] + post_raw [T, 4]
        for (int i = threadIdx.x; i < n_lo; i += blockDim.x) lo_zero[i] = 0.0f;
    }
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
    float* out_f = normed_f32 ? (normed_f32 + base) : nullptr;
    uint16_t* out_b = normed_bf16 ? (normed_bf16 + base) : nullptr;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float y = x[d] * inv * (1.0f + bf16_to_f32(w[d]));
        if (out_f) out_f[d] = y;
        if (out_b) out_b[d] = f32_to_bf16(y);
        if (normed_f16) normed_f16[base + d] = __float2half_rn(y);
    }
}

// Fused HC Combine + Next HC Grouped Norm (kills 40 `hc_combine` launches + 40 `streams` HBM reads/step!):
//   1. `streams[t, c, d] += post_in[t, c] * sublayer_out[t, d]`
//   2. `normed[t, c, d]   = rms_norm(streams[t, c, :]) * (1.0 + next_hc_norm_w[c, d])`
//   3. Optionally writes `normed_bf16` and zeros `lo_zero` (100% disjoint from `post_in`!) for MMA Split-K!
// grid (T, HC), block 256
extern "C" __global__ void __launch_bounds__(256) hc_combine_and_norm(
    float* __restrict__ streams,
    const float* __restrict__ sublayer_out,
    const float* __restrict__ post_in,
    const uint16_t* __restrict__ next_hc_norm_w,
    float* __restrict__ normed_f32,
    uint16_t* __restrict__ normed_bf16, // may be nullptr
    float* __restrict__ lo_zero,        // [T, 256] or nullptr
    __half* __restrict__ normed_f16,    // [T, 4 * D] f16 or nullptr (weight-only Q8 HC decode)
    int T,
    int D,
    int HC,
    float eps
) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int c = blockIdx.y;
    if (t == 0 && c == 0 && lo_zero) {
        const int n_lo = T * (Q4X_LR + Q4X_HC); // lo [T, 256] + post_raw [T, 4]
        for (int i = threadIdx.x; i < n_lo; i += blockDim.x) lo_zero[i] = 0.0f;
    }
    const size_t base = ((size_t)t * HC + c) * D;
    float* st = streams + base;
    const float* sub = sublayer_out + (size_t)t * D;
    const uint16_t* w = next_hc_norm_w + (size_t)c * D;
    const float p = post_in[(size_t)t * HC + c];

    // Pass 1: update streams in place + accumulate sum-of-squares in registers (D=2048 -> 8 vals/thread!)
    float vals[8];
    float ss = 0.0f;
    if (D == 2048) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = threadIdx.x + i * 256;
            const float v = fmaf(p, sub[d], st[d]);
            st[d] = v;
            vals[i] = v;
            ss = fmaf(v, v, ss);
        }
        ss = block_sum(ss, sh);
        const float inv = rsqrtf(ss * (1.0f / 2048.0f) + eps);
        float* out_f = normed_f32 ? (normed_f32 + base) : nullptr;
        uint16_t* out_b = normed_bf16 ? (normed_bf16 + base) : nullptr;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = threadIdx.x + i * 256;
            const float y = vals[i] * inv * (1.0f + bf16_to_f32(w[d]));
            if (out_f) out_f[d] = y;
            if (out_b) out_b[d] = f32_to_bf16(y);
            if (normed_f16) normed_f16[base + d] = __float2half_rn(y);
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float v = fmaf(p, sub[d], st[d]);
            st[d] = v;
            ss = fmaf(v, v, ss);
        }
        ss = block_sum(ss, sh);
        const float inv = rsqrtf(ss / (float)D + eps);
        float* out_f = normed_f32 ? (normed_f32 + base) : nullptr;
        uint16_t* out_b = normed_bf16 ? (normed_bf16 + base) : nullptr;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float y = st[d] * inv * (1.0f + bf16_to_f32(w[d]));
            if (out_f) out_f[d] = y;
            if (out_b) out_b[d] = f32_to_bf16(y);
            if (normed_f16) normed_f16[base + d] = __float2half_rn(y);
        }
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

// Fast 2-row-per-CTA T=1 HC Down+Inject with bit-shift BF16 decode & 2x fewer L2 reads of `normed`!
// grid (ceil((LR + (w_inject ? HC : 0)) / 2) = 130), block 256
extern "C" __global__ void __launch_bounds__(256, 6) hc_down_inject_t1(
    const float* __restrict__ normed,
    const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inject,
    float* __restrict__ lo,
    float* __restrict__ post,
    int HCD,
    int LR,
    int HC
) {
    __shared__ float sh[8][2];
    const int r0 = blockIdx.x * 2;
    const int r1 = r0 + 1;
    const int total_rows = LR + (w_inject ? HC : 0);
    if (r0 >= total_rows) return;
    const bool has_r1 = (r1 < total_rows);

    const uint16_t* w0 = (r0 >= LR) ? (w_inject + (size_t)(r0 - LR) * HCD) : (w_down + (size_t)r0 * HCD);
    const uint16_t* w1 = has_r1
        ? ((r1 >= LR) ? (w_inject + (size_t)(r1 - LR) * HCD) : (w_down + (size_t)r1 * HCD))
        : nullptr;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float a0 = 0.0f, a1 = 0.0f;

    for (int k = tid * 8; k < HCD; k += 2048) {
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(normed + k));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(normed + k + 4));
        const uint4 raw0 = __ldg(reinterpret_cast<const uint4*>(w0 + k));
        a0 = fmaf(__uint_as_float(raw0.x << 16), x0.x, a0);
        a0 = fmaf(__uint_as_float(raw0.x & 0xffff0000u), x0.y, a0);
        a0 = fmaf(__uint_as_float(raw0.y << 16), x0.z, a0);
        a0 = fmaf(__uint_as_float(raw0.y & 0xffff0000u), x0.w, a0);
        a0 = fmaf(__uint_as_float(raw0.z << 16), x1.x, a0);
        a0 = fmaf(__uint_as_float(raw0.z & 0xffff0000u), x1.y, a0);
        a0 = fmaf(__uint_as_float(raw0.w << 16), x1.z, a0);
        a0 = fmaf(__uint_as_float(raw0.w & 0xffff0000u), x1.w, a0);
        if (has_r1) {
            const uint4 raw1 = __ldg(reinterpret_cast<const uint4*>(w1 + k));
            a1 = fmaf(__uint_as_float(raw1.x << 16), x0.x, a1);
            a1 = fmaf(__uint_as_float(raw1.x & 0xffff0000u), x0.y, a1);
            a1 = fmaf(__uint_as_float(raw1.y << 16), x0.z, a1);
            a1 = fmaf(__uint_as_float(raw1.y & 0xffff0000u), x0.w, a1);
            a1 = fmaf(__uint_as_float(raw1.z << 16), x1.x, a1);
            a1 = fmaf(__uint_as_float(raw1.z & 0xffff0000u), x1.y, a1);
            a1 = fmaf(__uint_as_float(raw1.w << 16), x1.z, a1);
            a1 = fmaf(__uint_as_float(raw1.w & 0xffff0000u), x1.w, a1);
        }
    }
    const float s0 = warp_sum(a0);
    const float s1 = has_r1 ? warp_sum(a1) : 0.0f;
    if (lane == 0) {
        sh[warp][0] = s0;
        sh[warp][1] = s1;
    }
    __syncthreads();
    if (tid < 2) {
        const int row = r0 + tid;
        if (row < total_rows) {
            float tot = sh[0][tid] + sh[1][tid] + sh[2][tid] + sh[3][tid]
                      + sh[4][tid] + sh[5][tid] + sh[6][tid] + sh[7][tid];
            const float inv_hc = 1.0f / (float)HC;
            if (row >= LR) post[row - LR] = 2.0f * sigmoidf(tot * inv_hc);
            else           lo[row] = siluf(tot * inv_hc);
        }
    }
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

// Dedicated T=1 `hc_up_mix` with only 1 KB shared memory (vs 16 KB!) for 2x+ SM occupancy!
// grid (ceil(D / 4)), block 128
extern "C" __global__ void __launch_bounds__(128) hc_up_mix_t1(
    const float* __restrict__ lo,
    const float* __restrict__ normed,
    const uint16_t* __restrict__ w_up,
    float* __restrict__ mixed,
    int D,
    int LR,
    int HC
) {
    __shared__ float s_lo[256];
    hc_up_mix_impl<1>(lo, normed, w_up, mixed, s_lo, 1, D, LR, HC);
}

// SM86 BF16 Tensor Core `hc_down_inject` for `T in 2..=8` (speculative verify!):
//   - Double-buffered 128-bit coalesced `cp.async.cg.shared.global` (L1-bypass streaming weights)
//     loading `16 rows x 32 BF16` (`64B`/row = 4 consecutive lanes/row = 100% coalesced!) +
//     zero-bank-conflict `ldmatrix.x4` (`stride = 40` BF16 = 80B -> all 8 rows hit distinct banks!)
//   - `blockIdx.x == 16, blockIdx.y == 0`: computes all 4 `w_inject` rows directly (ZERO atomics on `post`).
// grid (17, 5, 1), block 128
extern "C" __global__ void __launch_bounds__(128, 4) hc_down_inject_mma_t8(
    const uint16_t* __restrict__ normed_bf16, // [T, 8192] bf16
    const uint16_t* __restrict__ w_down,      // [256, 8192] bf16
    const uint16_t* __restrict__ w_inject,    // [4, 8192] bf16 or nullptr
    float* __restrict__ lo,                   // [T, 256] f32 (pre-zeroed by hc_grouped_norm!)
    float* __restrict__ post,                 // [T, 4] f32 or nullptr
    int T,
    int HCD,
    int LR,
    int HC
) {
    const int tile_m = blockIdx.x;
    const int split_blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;        // 0..7
    const int tig = lane & 3;         // 0..3
    const int k_chunks = HCD >> 5;    // 256 chunks of 32 BF16

    // Handle 4 `w_inject` rows in parallel across 4 CTAs (`split_blk = 0..HC-1`), 1 CTA per row, ZERO atomics!
    // Each CTA uses 128 threads x vectorized `uint4` (8 BF16/thread -> 8 iterations for HCD=8192 -> ~2.5 us vs 17.4 us!).
    if (tile_m == (LR >> 4)) {
        if (split_blk >= HC || !w_inject || !post) return;
        __shared__ float sh_inj[4][8];
        const int c = split_blk;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_inject + (size_t)c * HCD);
        const int n8 = HCD >> 3; // 1024
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = tid; j < n8; j += 128) {
            const uint4 wv = __ldg(w4 + j);
            const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 wf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 wf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < T) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(normed_bf16 + (size_t)t * HCD) + j);
                    const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    const float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                    const float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                    float a = acc[t];
                    a = fmaf(wf0.x, xf0.x, a); a = fmaf(wf0.y, xf0.y, a);
                    a = fmaf(wf1.x, xf1.x, a); a = fmaf(wf1.y, xf1.y, a);
                    a = fmaf(wf2.x, xf2.x, a); a = fmaf(wf2.y, xf2.y, a);
                    a = fmaf(wf3.x, xf3.x, a); a = fmaf(wf3.y, xf3.y, a);
                    acc[t] = a;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < T) {
                const float ws = warp_sum(acc[t]);
                if (lane == 0) sh_inj[warp][t] = ws;
            }
        }
        __syncthreads();
        if (tid < T) {
            const float s = sh_inj[0][tid] + sh_inj[1][tid] + sh_inj[2][tid] + sh_inj[3][tid];
            post[(size_t)tid * HC + c] = 2.0f * sigmoidf(s * (1.0f / (float)HC));
        }
        return;
    }

    // Main 16-row `w_down` tile: double-buffered `cp.async.cg` + zero-bank-conflict `ldmatrix.x4`!
    __shared__ __align__(16) uint16_t s_w[4][2][16][40]; // 10 KB
    __shared__ float sh_red[4][16][8];                    // 2 KB
    const int n_splits_tot = gridDim.y * 4;
    const int ks = split_blk * 4 + warp;
    const int r_base = tile_m * 16;

    const int ld_row0 = lane >> 2;        // 0..7
    const int ld_col  = (lane & 3) * 8;   // 0, 8, 16, 24 (4 consecutive lanes -> 64B coalesced!)
    const int m_row   = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int m_col   = 8 * (lane >> 4);
    const uint16_t* x_row = (gid < T) ? (normed_bf16 + (size_t)gid * HCD) : nullptr;

    auto issue_chunk = [&](int kc, int stage) {
        const int k0 = kc << 5;
        cp_async16_cg(&s_w[warp][stage][ld_row0][ld_col],
                      w_down + (size_t)(r_base + ld_row0) * HCD + k0 + ld_col);
        cp_async16_cg(&s_w[warp][stage][ld_row0 + 8][ld_col],
                      w_down + (size_t)(r_base + ld_row0 + 8) * HCD + k0 + ld_col);
        cp_async_commit();
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (ks < k_chunks) {
        issue_chunk(ks, 0);
        int step = 0;
        for (int kc = ks; kc < k_chunks; kc += n_splits_tot, ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            const int kc_next = kc + n_splits_tot;
            if (kc_next < k_chunks) {
                issue_chunk(kc_next, nxt);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();

            const int k0 = kc << 5;
            uint32_t a[4];
            uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
            if (x_row) {
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(x_row + k0);
                b0 = __ldg(xp + tig);
                b1 = __ldg(xp + tig + 4);
                b2 = __ldg(xp + tig + 8);
                b3 = __ldg(xp + tig + 12);
            }
            ldmatrix_x4(a, &s_w[warp][cur][m_row][m_col]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
            );
            ldmatrix_x4(a, &s_w[warp][cur][m_row][16 + m_col]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b2), "r"(b3)
            );
        }
    }

    sh_red[warp][gid][tig * 2]         = d0;
    sh_red[warp][gid][tig * 2 + 1]     = d1;
    sh_red[warp][gid + 8][tig * 2]     = d2;
    sh_red[warp][gid + 8][tig * 2 + 1] = d3;
    __syncthreads();

    const int rl = tid >> 3; // 0..15
    const int t = tid & 7;   // 0..7
    if (t < T) {
        const float s = sh_red[0][rl][t] + sh_red[1][rl][t] + sh_red[2][rl][t] + sh_red[3][rl][t];
        atomicAdd(&lo[(size_t)t * LR + r_base + rl], s);
    }
}

// SM86 BF16 Tensor Core `hc_up_mix` for `T in 2..=8` (speculative verify!):
//   - Double-buffered 128-bit coalesced `cp.async.cg` + zero-bank-conflict `ldmatrix.x4` on `w_up`!
//   - 4 warps = 4 streams `c = 0..3`, staging `lo` into `s_lo_bf16[8][256]` (4 KB) while streaming
//     `w_up` chunks of 32 BF16 (64B coalesced/row) through SMEM (10 KB -> 4+ CTAs/SM!).
// grid (D / 16 = 128), block 128
extern "C" __global__ void __launch_bounds__(128, 4) hc_up_mix_mma_t8(
    const float* __restrict__ lo,      // [T, 256] f32 (raw dot products from hc_down_inject_mma_t8!)
    const float* __restrict__ normed,  // [T, 4, D] f32
    const uint16_t* __restrict__ w_up, // [4 * D, 256] bf16
    float* __restrict__ mixed,         // [T, D] f32
    int T,
    int D,
    int LR,
    int HC
) {
    __shared__ __align__(16) uint16_t s_lo_bf16[8][256]; // 4 KB
    __shared__ __align__(16) uint16_t s_w[4][2][16][40]; // 10 KB
    __shared__ float sh_mix[4][16][8];                   // 2 KB
    const int tid = threadIdx.x;
    const int warp = tid >> 5; // 0..3 = stream c!
    const int lane = tid & 31;
    const int gid = lane >> 2; // 0..7
    const int tig = lane & 3;  // 0..3
    const int d0_blk = blockIdx.x * 16;
    const float inv_hc = 1.0f / (float)HC;

    const int r_base = warp * D + d0_blk;
    const int ld_row0 = lane >> 2;        // 0..7
    const int ld_col  = (lane & 3) * 8;   // 0, 8, 16, 24
    const int m_row   = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int m_col   = 8 * (lane >> 4);

    auto issue_chunk = [&](int kc, int stage) {
        const int k0 = kc << 5;
        cp_async16_cg(&s_w[warp][stage][ld_row0][ld_col],
                      w_up + (size_t)(r_base + ld_row0) * 256 + k0 + ld_col);
        cp_async16_cg(&s_w[warp][stage][ld_row0 + 8][ld_col],
                      w_up + (size_t)(r_base + ld_row0 + 8) * 256 + k0 + ld_col);
        cp_async_commit();
    };

    // Overlap first `w_up` prefetch with cooperative `silu(lo * 0.25)` -> BF16 staging!
    issue_chunk(0, 0);
    for (int idx = tid; idx < T * 256; idx += 128) {
        const int t = idx >> 8;
        const int r = idx & 255;
        s_lo_bf16[t][r] = f32_to_bf16(siluf(lo[idx] * inv_hc));
    }
    __syncthreads();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        const int cur = kc & 1;
        const int nxt = cur ^ 1;
        if (kc + 1 < 8) {
            issue_chunk(kc + 1, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();

        const int k0 = kc << 5;
        uint32_t a[4];
        uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
        if (gid < T) {
            const uint32_t* xp = reinterpret_cast<const uint32_t*>(&s_lo_bf16[gid][k0]);
            b0 = xp[tig];
            b1 = xp[tig + 4];
            b2 = xp[tig + 8];
            b3 = xp[tig + 12];
        }
        ldmatrix_x4(a, &s_w[warp][cur][m_row][m_col]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
        );
        ldmatrix_x4(a, &s_w[warp][cur][m_row][16 + m_col]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b2), "r"(b3)
        );
    }

    const int t0 = tig * 2;
    const int t1 = t0 + 1;
    if (t0 < T) {
        sh_mix[warp][gid][t0]     = sigmoidf(d0) * normed[((size_t)t0 * HC + warp) * D + d0_blk + gid];
        sh_mix[warp][gid + 8][t0] = sigmoidf(d2) * normed[((size_t)t0 * HC + warp) * D + d0_blk + gid + 8];
    }
    if (t1 < T) {
        sh_mix[warp][gid][t1]     = sigmoidf(d1) * normed[((size_t)t1 * HC + warp) * D + d0_blk + gid];
        sh_mix[warp][gid + 8][t1] = sigmoidf(d3) * normed[((size_t)t1 * HC + warp) * D + d0_blk + gid + 8];
    }
    __syncthreads();

    const int dl = tid >> 3; // 0..15
    const int t = tid & 7;   // 0..7
    if (t < T) {
        const float sm = sh_mix[0][dl][t] + sh_mix[1][dl][t] + sh_mix[2][dl][t] + sh_mix[3][dl][t];
        mixed[(size_t)t * D + d0_blk + dl] = sm * inv_hc;
    }
}

// Load-time BF16 -> planar Q8_0 (`qs [rows, K] i8`, `d [rows, K/32] f16`) quantizer for HC `down`/`up`
// (halves their decode DRAM traffic and frees ~300 MiB of GPU0 VRAM with zero `.q4x` repack).
// `q = round(w / d_f16)` uses the f16-rounded scale so dequant `q * d` is self-consistent.
// grid (ceil(nblk / 8)), block 256 (one warp per 32-element block)
extern "C" __global__ void __launch_bounds__(256) quantize_bf16_to_q8r(
    const uint16_t* __restrict__ w,
    int8_t* __restrict__ qs,
    __half* __restrict__ d,
    int nblk
) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (blk >= nblk) return; // warp-uniform
    const int lane = threadIdx.x & 31;
    const float v = bf16_to_f32(w[(size_t)blk * 32 + lane]);
    const float amax = warp_max(fabsf(v));
    const __half dh = __float2half_rn(amax / 127.0f);
    const float df = __half2float(dh);
    const float inv = df > 0.0f ? (1.0f / df) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    qs[(size_t)blk * 32 + lane] = (int8_t)q;
    if (lane == 0) d[blk] = dh;
}

// Exact INT8 -> FP16 conversion of 2 bytes of `u = q ^ 0x80808080` (biased to 0..255):
// `f16(0x6400 | b) = 1024 + b` is exact, then `- 1152` yields `q` exactly. `sel` = 0x4140 (bytes 0,1) / 0x4342 (2,3).
__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t u, uint32_t sel) {
    const uint32_t r = __byte_perm(u, 0x64646464u, sel);
    __half2 h = *reinterpret_cast<const __half2*>(&r);
    h = __hsub2(h, __half2half2(__ushort_as_half((unsigned short)0x6480))); // 1152.0
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma_f16_16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Weight-only Q8_0 Tensor Core tile: 16 rows x 256 K of INT8 weights in SMEM `s_w [16][272]` (exactly
// converted to FP16 in registers) against FP16 activations, FP32 accumulation, per-32 weight scales
// applied per block. K is permuted identically in A and B (`k = tig*4 + {0,1,2,3}` <-> mma slots
// `{tig*2, tig*2+1, tig*2+8, tig*2+9}`), so A comes from the same conflict-free u32 SMEM loads as
// the INT8 MMA and B is one 8-byte load of 4 consecutive FP16 activations.
// `q8w_load_x` fetches a lane's whole B operand (8 blocks x 2 x uint2 per n-tile) up front so the
// activation loads overlap the weight `cp.async` instead of serializing behind each MMA.
//   `xrow[n]`: FP16 activation row base (at this tile's K offset) for token `n * 8 + gid` (nullptr if >= T)
template <int NT>
__device__ __forceinline__ void q8w_load_x(const __half* const (&xrow)[NT], uint2 (&x)[NT][8][2]) {
    const int tig = threadIdx.x & 3;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            if (xrow[n]) {
                x[n][kb][0] = *reinterpret_cast<const uint2*>(xrow[n] + (kb << 5) + tig * 4);
                x[n][kb][1] = *reinterpret_cast<const uint2*>(xrow[n] + (kb << 5) + 16 + tig * 4);
            } else {
                x[n][kb][0] = make_uint2(0u, 0u);
                x[n][kb][1] = make_uint2(0u, 0u);
            }
        }
    }
}

//   `wd0/wd1`: weight scale pointers for rows `gid`, `gid + 8` at the tile's first block
//   `f[n][0..3]`: C fragments for n-tile `n` (tokens `n * 8 + tig * 2 + {0,1}`)
template <int NT>
__device__ __forceinline__ void q8w_tile16_k256_f16(
    const int8_t (*s_w)[272],
    const uint2 (&x)[NT][8][2],
    const __half* __restrict__ wd0,
    const __half* __restrict__ wd1,
    float (&f)[NT][4]
) {
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        const int scol = kb << 5;
        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&s_w[gid][scol + tig * 4]) ^ 0x80808080u;
        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&s_w[gid + 8][scol + tig * 4]) ^ 0x80808080u;
        const uint32_t w2 = *reinterpret_cast<const uint32_t*>(&s_w[gid][scol + 16 + tig * 4]) ^ 0x80808080u;
        const uint32_t w3 = *reinterpret_cast<const uint32_t*>(&s_w[gid + 8][scol + 16 + tig * 4]) ^ 0x80808080u;
        const uint32_t a00 = i8x2_to_h2(w0, 0x4140u), a02 = i8x2_to_h2(w0, 0x4342u);
        const uint32_t a01 = i8x2_to_h2(w1, 0x4140u), a03 = i8x2_to_h2(w1, 0x4342u);
        const uint32_t a10 = i8x2_to_h2(w2, 0x4140u), a12 = i8x2_to_h2(w2, 0x4342u);
        const uint32_t a11 = i8x2_to_h2(w3, 0x4140u), a13 = i8x2_to_h2(w3, 0x4342u);
        const float ws0 = __half2float(wd0[kb]);
        const float ws1 = __half2float(wd1[kb]);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_f16_16816(c, a00, a01, a02, a03, x[n][kb][0].x, x[n][kb][0].y);
            mma_f16_16816(c, a10, a11, a12, a13, x[n][kb][1].x, x[n][kb][1].y);
            f[n][0] = fmaf(ws0, c[0], f[n][0]);
            f[n][1] = fmaf(ws0, c[1], f[n][1]);
            f[n][2] = fmaf(ws1, c[2], f[n][2]);
            f[n][3] = fmaf(ws1, c[3], f[n][3]);
        }
    }
}

// SM86 weight-only Q8_0 Tensor Core `hc_down_inject` for `T in 1..=16` (NT = 1: T <= 8, NT = 2: T <= 16):
//   - `w_down` Q8_0 `[256, 8192]` (2.1 MB vs 4 MB BF16) x FP16 `normed` emitted inline by the HC norm
//     kernels (`hc_grouped_norm` / `hc_combine_and_norm` / `moe_combine_hc_and_norm`).
//   - Split-K: grid.y = 8 CTAs x 4 warps = 32 slices of 256 K; each warp issues its whole 16 x 256 B
//     INT8 tile with `cp.async.cg` at once and prefetches its FP16 activations into registers.
//   - `blockIdx.x == LR/16`: the 4 BF16 `w_inject` rows, split-K over the same 8 x 4 slices, atomically
//     accumulated as RAW dots into `post_raw = lo + T * LR` (pre-zeroed with `lo`); `hc_up_mix_q8w_mma`
//     applies `2 * sigmoid(x / HC)` -> `post`. (A 4-CTA full-K inject was the critical path: +4.3 us.)
// grid (LR/16 + 1, 8), block 128. Requires HCD == 8192.
template <int NT>
__device__ __forceinline__ void hc_down_inject_q8w_impl(
    const __half* __restrict__ xh, const int8_t* __restrict__ w_qs, const __half* __restrict__ w_d,
    const uint16_t* __restrict__ w_inject, float* __restrict__ lo, int T, int HCD, int LR, int HC
) {
    const int tile_m = blockIdx.x;
    const int split_blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nb = HCD >> 5;
    const int k_base = (split_blk * 4 + warp) * 256;

    if (tile_m == (LR >> 4)) {
        if (!w_inject) return;
        // lane owns 8 consecutive K of this warp's 256-K slice; 4 rows x T tokens partial dots.
        __shared__ float sh_inj[4][4][NT * 8];
        const int k = k_base + lane * 8;
        float wf[4][8];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_inject + (size_t)c * HCD + k));
            const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu[e]));
                wf[c][e * 2] = f2.x;
                wf[c][e * 2 + 1] = f2.y;
            }
        }
#pragma unroll
        for (int t = 0; t < NT * 8; ++t) {
            if (t < T) { // T is block-uniform
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + (size_t)t * HCD + k));
                const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
                float xf[8];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xu[e]));
                    xf[e * 2] = x2.x;
                    xf[e * 2 + 1] = x2.y;
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float a = 0.0f;
#pragma unroll
                    for (int e = 0; e < 8; ++e) a = fmaf(wf[c][e], xf[e], a);
                    a = warp_sum(a);
                    if (lane == 0) sh_inj[warp][c][t] = a;
                }
            }
        }
        __syncthreads();
        if (tid < T * 4) {
            const int t = tid >> 2;
            const int c = tid & 3;
            const size_t stride_s = (size_t)T * (LR + HC);
            lo[(size_t)split_blk * stride_s + (size_t)T * LR + (size_t)t * HC + c] =
                sh_inj[0][c][t] + sh_inj[1][c][t] + sh_inj[2][c][t] + sh_inj[3][c][t];
        }
        return;
    }

    __shared__ __align__(16) int8_t s_w[4][16][272]; // 17 KB
    __shared__ float sh_red[4][16][NT * 8];          // 2-4 KB
    const int r_base = tile_m * 16;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int row = it * 2 + (lane >> 4);
        const int col = (lane & 15) * 16;
        cp_async16_cg(&s_w[warp][row][col], w_qs + (size_t)(r_base + row) * HCD + k_base + col);
    }
    cp_async_commit();
    const __half* xrow[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int t = n * 8 + gid;
        xrow[n] = (t < T) ? (xh + (size_t)t * HCD + k_base) : nullptr;
    }
    uint2 x[NT][8][2];
    q8w_load_x<NT>(xrow, x);
    const int b0 = k_base >> 5;
    const __half* wd0 = w_d + (size_t)(r_base + gid) * nb + b0;
    const __half* wd1 = w_d + (size_t)(r_base + gid + 8) * nb + b0;
    cp_async_wait<0>();
    __syncwarp();

    float f[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) f[n][0] = f[n][1] = f[n][2] = f[n][3] = 0.0f;
    q8w_tile16_k256_f16<NT>(s_w[warp], x, wd0, wd1, f);

#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int t0 = n * 8 + tig * 2;
        sh_red[warp][gid][t0]         = f[n][0];
        sh_red[warp][gid][t0 + 1]     = f[n][1];
        sh_red[warp][gid + 8][t0]     = f[n][2];
        sh_red[warp][gid + 8][t0 + 1] = f[n][3];
    }
    __syncthreads();

    const int rl = tid >> 3; // 0..15
    const size_t stride_s = (size_t)T * (LR + HC);
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int t = n * 8 + (tid & 7);
        if (t < T) {
            const float sum = sh_red[0][rl][t] + sh_red[1][rl][t] + sh_red[2][rl][t] + sh_red[3][rl][t];
            lo[(size_t)split_blk * stride_s + (size_t)t * LR + r_base + rl] = sum;
        }
    }
}

#define Q4X_HC_DOWN_Q8W_KERNEL(NAME, NT)                                                              \
    extern "C" __global__ void __launch_bounds__(128, 4) NAME(                                        \
        const __half* __restrict__ xh, const int8_t* __restrict__ w_qs, const __half* __restrict__ w_d, \
        const uint16_t* __restrict__ w_inject, float* __restrict__ lo,                                 \
        int T, int HCD, int LR, int HC) {                                                              \
        hc_down_inject_q8w_impl<NT>(xh, w_qs, w_d, w_inject, lo, T, HCD, LR, HC);                      \
    }
// xh [T, HCD] f16 normed | w_qs [LR, HCD] | w_d [LR, HCD/32] | w_inject [HC, HCD] bf16 or nullptr |
// lo [T, LR] f32 followed by post_raw [T, HC] f32 (both pre-zeroed by the norm kernel!)
Q4X_HC_DOWN_Q8W_KERNEL(hc_down_inject_q8w_mma_t8, 1)
Q4X_HC_DOWN_Q8W_KERNEL(hc_down_inject_q8w_mma_t16, 2)

__device__ __forceinline__ float dot_i8x4_h2x2(uint32_t w4, uint32_t x01, uint32_t x23) {
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&x01));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&x23));
    const int8_t b0 = (int8_t)(w4 & 0xffu);
    const int8_t b1 = (int8_t)((w4 >> 8) & 0xffu);
    const int8_t b2 = (int8_t)((w4 >> 16) & 0xffu);
    const int8_t b3 = (int8_t)(w4 >> 24);
    return fmaf((float)b0, f01.x, fmaf((float)b1, f01.y, fmaf((float)b2, f23.x, (float)b3 * f23.y)));
}

__device__ __forceinline__ float dot_i8x4_f32x4(uint32_t w4, float4 x) {
    const int8_t b0 = (int8_t)(w4 & 0xffu);
    const int8_t b1 = (int8_t)((w4 >> 8) & 0xffu);
    const int8_t b2 = (int8_t)((w4 >> 16) & 0xffu);
    const int8_t b3 = (int8_t)(w4 >> 24);
    return fmaf((float)b0, x.x, fmaf((float)b1, x.y, fmaf((float)b2, x.z, (float)b3 * x.w)));
}

// High-bandwidth coalesced T=1 Q8_0 HC Down + Inject GEMV:
//   - 1 row/CTA -> 260 CTAs across 82 SMs (3.17 CTAs/SM), 256 threads (8 warps), 32 B SMEM, 0 atomics!
//   - Each lane reads 16 contiguous INT8 weights (`uint4`, 512 B/warp = 100% coalesced) + 16 FP16 `xh`.
//   - Writes activated `lo[row] = silu(dot / HC)` and `post[c] = 2 * sigmoid(dot / HC)` directly!
// grid (LR + (w_inject ? HC : 0), 1, 1), block 256. Requires HCD % 4096 == 0 (8192).
extern "C" __global__ void __launch_bounds__(256, 4) hc_down_inject_q8w_t1(
    const __half* __restrict__ xh,         // [HCD] f16 normed
    const int8_t* __restrict__ w_qs,       // [LR, HCD] i8
    const __half* __restrict__ w_d,        // [LR, HCD/32] f16
    const uint16_t* __restrict__ w_inject, // [HC, HCD] bf16 or nullptr
    float* __restrict__ lo,                // [LR] f32 activated silu(dot / HC)
    float* __restrict__ post,              // [HC] f32 activated 2*sigmoid(dot / HC) or nullptr
    int HCD,
    int LR,
    int HC
) {
    __shared__ float sh[8];
    volatile float* vsh = sh;
    const int row = blockIdx.x;
    const int total_rows = LR + (w_inject ? HC : 0);
    if (row >= total_rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_hc = 1.0f / (float)HC;
    float acc = 0.0f;

    if (row >= LR) {
        const uint16_t* wrow = w_inject + (size_t)(row - LR) * HCD;
        for (int k = tid * 8; k < HCD; k += 2048) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow + k));
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + k));
            const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
            const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu[e]));
                const float2 xf = __half22float2(*reinterpret_cast<const __half2*>(&xu[e]));
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
        }
    } else {
        const int8_t* wrow = w_qs + (size_t)row * HCD;
        const __half* drow = w_d + (size_t)row * (HCD >> 5);
        for (int k = warp * 512 + lane * 16; k < HCD; k += 4096) {
            const uint4 wq = __ldg(reinterpret_cast<const uint4*>(wrow + k));
            const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xh + k));
            const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xh + k + 8));
            const float ws = __half2float(__ldg(drow + (k >> 5)));
            const float sub = dot_i8x4_h2x2(wq.x, x0.x, x0.y)
                            + dot_i8x4_h2x2(wq.y, x0.z, x0.w)
                            + dot_i8x4_h2x2(wq.z, x1.x, x1.y)
                            + dot_i8x4_h2x2(wq.w, x1.z, x1.w);
            acc = fmaf(ws, sub, acc);
        }
    }

    const float ws_sum = warp_sum(acc);
    if (lane == 0) vsh[warp] = ws_sum;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += vsh[w];
        if (row >= LR) {
            if (post) post[row - LR] = 2.0f * sigmoidf(tot * inv_hc);
        } else {
            lo[row] = siluf(tot * inv_hc);
        }
    }
}

// High-bandwidth coalesced T=1 Q8_0 HC Up + Mix GEMV:
//   - 64 CTAs (32 output dims each), 1024 threads (32 warps = 4 streams x 8 groups of 4 dims).
//   - Only 512 B SMEM (75x less than MMA!), 1 __syncthreads(), 4x ILP per warp, 100% coalesced 256 B/warp loads!
//   - Keeps `lo[256]` in full FP32 registers (0 truncation!) and fuses optional `q8_emit_warp` into warp 0.
// grid (D / 32, 1, 1), block 1024. Requires LR == 256, HC == 4.
extern "C" __global__ void __launch_bounds__(1024, 1) hc_up_mix_q8w_t1(
    const float* __restrict__ lo,          // [256] f32 silu(dot / HC)
    const float* __restrict__ normed,      // [4, D] f32
    const int8_t* __restrict__ w_qs,       // [4 * D, 256] i8
    const __half* __restrict__ w_d,        // [4 * D, 8] f16
    float* __restrict__ mixed,             // [D] f32
    int8_t* __restrict__ mixed_xq,         // [D] i8 or nullptr
    float* __restrict__ mixed_xd,          // [D/32] f32 or nullptr
    int D,
    int HC
) {
    __shared__ float sh_mix[4][32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..31
    const int lane = tid & 31;   // 0..31
    const int c = warp >> 3;     // 0..3 (HC stream)
    const int g = warp & 7;      // 0..7 (4 dims per warp)
    const int d0 = blockIdx.x * 32;
    const int d_base = d0 + g * 4;
    const int r_base = c * D + d_base;
    const int blk = lane >> 2;   // 0..7 (Q8 block within K=256)

    const float4 x0 = __ldg(reinterpret_cast<const float4*>(lo + lane * 8));
    const float4 x1 = __ldg(reinterpret_cast<const float4*>(lo + lane * 8 + 4));

    const uint2 w0 = __ldg(reinterpret_cast<const uint2*>(w_qs + (size_t)(r_base + 0) * 256 + lane * 8));
    const uint2 w1 = __ldg(reinterpret_cast<const uint2*>(w_qs + (size_t)(r_base + 1) * 256 + lane * 8));
    const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(w_qs + (size_t)(r_base + 2) * 256 + lane * 8));
    const uint2 w3 = __ldg(reinterpret_cast<const uint2*>(w_qs + (size_t)(r_base + 3) * 256 + lane * 8));

    const float s0 = __half2float(__ldg(w_d + (size_t)(r_base + 0) * 8 + blk));
    const float s1 = __half2float(__ldg(w_d + (size_t)(r_base + 1) * 8 + blk));
    const float s2 = __half2float(__ldg(w_d + (size_t)(r_base + 2) * 8 + blk));
    const float s3 = __half2float(__ldg(w_d + (size_t)(r_base + 3) * 8 + blk));

    float a0 = warp_sum(s0 * (dot_i8x4_f32x4(w0.x, x0) + dot_i8x4_f32x4(w0.y, x1)));
    float a1 = warp_sum(s1 * (dot_i8x4_f32x4(w1.x, x0) + dot_i8x4_f32x4(w1.y, x1)));
    float a2 = warp_sum(s2 * (dot_i8x4_f32x4(w2.x, x0) + dot_i8x4_f32x4(w2.y, x1)));
    float a3 = warp_sum(s3 * (dot_i8x4_f32x4(w3.x, x0) + dot_i8x4_f32x4(w3.y, x1)));

    if (lane == 0) {
        const float4 nr = __ldg(reinterpret_cast<const float4*>(normed + (size_t)c * D + d_base));
        sh_mix[c][g * 4 + 0] = sigmoidf(a0) * nr.x;
        sh_mix[c][g * 4 + 1] = sigmoidf(a1) * nr.y;
        sh_mix[c][g * 4 + 2] = sigmoidf(a2) * nr.z;
        sh_mix[c][g * 4 + 3] = sigmoidf(a3) * nr.w;
    }
    __syncthreads();

    if (warp == 0) {
        const float v = (sh_mix[0][lane] + sh_mix[1][lane] + sh_mix[2][lane] + sh_mix[3][lane])
                      * (1.0f / (float)HC);
        mixed[d0 + lane] = v;
        if (mixed_xq) q8_emit_warp(v, mixed_xq, mixed_xd, (size_t)blockIdx.x);
    }
}

// SM86 weight-only Q8_0 Tensor Core `hc_up_mix` for `T in 1..=16`:
//   - 8 warps = 4 streams x 2 row-halves over 32 output dims; `w_up` Q8_0 `[4D, 256]` (each warp's
//     16 x 256 B INT8 tile issued at once with `cp.async.cg`), `silu(lo / HC)` staged as FP16 in SMEM
//     while the weights stream in.
//   - Epilogue: one warp per token writes 32 consecutive `mixed` dims AND (optionally) their Q8_0
//     block `mixed_xq/xd` for the next Q8 projection (bit-identical to `quantize_f32_to_q8`).
// grid (D / 32), block 256. Requires LR == 256, HC == 4.
template <int NT>
__device__ __forceinline__ void hc_up_mix_q8w_impl(
    const float* __restrict__ lo, const float* __restrict__ normed, const int8_t* __restrict__ w_qs,
    const __half* __restrict__ w_d, float* __restrict__ mixed, int8_t* __restrict__ mixed_xq,
    float* __restrict__ mixed_xd, float* __restrict__ post, int T, int D, int HC
) {
    __shared__ __align__(16) int8_t s_w[8][16][272];    // 34 KB (reused as `sh_mix` after the MMAs)
    __shared__ __align__(16) __half s_x[NT * 8][272];   // 4.25-8.5 KB (544 B stride -> conflict-free B loads)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int c = warp >> 1;
    const int h = warp & 1;
    const int d0 = blockIdx.x * 32;
    const int r_base = c * D + d0 + h * 16;
    const float inv_hc = 1.0f / (float)HC;

#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int row = it * 2 + (lane >> 4);
        const int col = (lane & 15) * 16;
        cp_async16_cg(&s_w[warp][row][col], w_qs + (size_t)(r_base + row) * 256 + col);
    }
    cp_async_commit();

    const size_t stride_s = (size_t)T * (256 + HC);
    for (int idx = tid; idx < T * 256; idx += 256) {
        const int t = idx >> 8;
        const int r = idx & 255;
        float sum = 0.0f;
#pragma unroll
        for (int sp = 0; sp < 8; ++sp) sum += lo[(size_t)sp * stride_s + idx];
        s_x[t][r] = __float2half_rn(siluf(sum * inv_hc));
    }
    // `post = 2 * sigmoid(post_raw / HC)` (raw split-K inject dots live right after `lo` in each split slice).
    if (post && blockIdx.x == 0 && tid < T * HC) {
        float sum = 0.0f;
#pragma unroll
        for (int sp = 0; sp < 8; ++sp) sum += lo[(size_t)sp * stride_s + (size_t)T * 256 + tid];
        post[tid] = 2.0f * sigmoidf(sum * inv_hc);
    }
    cp_async_wait<0>();
    __syncthreads();

    const __half* xrow[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int t = n * 8 + gid;
        xrow[n] = (t < T) ? &s_x[t][0] : nullptr;
    }
    uint2 x[NT][8][2];
    q8w_load_x<NT>(xrow, x);
    float f[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) f[n][0] = f[n][1] = f[n][2] = f[n][3] = 0.0f;
    q8w_tile16_k256_f16<NT>(s_w[warp], x, w_d + (size_t)(r_base + gid) * 8,
                            w_d + (size_t)(r_base + gid + 8) * 8, f);
    __syncthreads(); // all warps done reading s_w -> reuse it as sh_mix

    float (*sh_mix)[16][NT * 8] = reinterpret_cast<float (*)[16][NT * 8]>(&s_w[0][0][0]); // [8][16][NT*8]
    const int dl0 = d0 + h * 16 + gid;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int t = n * 8 + tig * 2 + j;
            if (t < T) {
                const float* nr = normed + ((size_t)t * HC + c) * D;
                sh_mix[warp][gid][t]     = sigmoidf(f[n][j]) * nr[dl0];
                sh_mix[warp][gid + 8][t] = sigmoidf(f[n][2 + j]) * nr[dl0 + 8];
            }
        }
    }
    __syncthreads();

    const int hh = lane >> 4;
    const int rr = lane & 15;
    for (int t = warp; t < T; t += 8) { // one warp per token (warp-uniform)
        const float sm = sh_mix[0 + hh][rr][t] + sh_mix[2 + hh][rr][t]
                       + sh_mix[4 + hh][rr][t] + sh_mix[6 + hh][rr][t];
        const float v = sm * inv_hc;
        mixed[(size_t)t * D + d0 + lane] = v;
        if (mixed_xq) q8_emit_warp(v, mixed_xq, mixed_xd, ((size_t)t * D + d0) >> 5);
    }
}

#define Q4X_HC_UP_Q8W_KERNEL(NAME, NT)                                                                 \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                            \
        const float* __restrict__ lo, const float* __restrict__ normed, const int8_t* __restrict__ w_qs, \
        const __half* __restrict__ w_d, float* __restrict__ mixed, int8_t* __restrict__ mixed_xq,       \
        float* __restrict__ mixed_xd, float* __restrict__ post, int T, int D, int LR, int HC) {         \
        hc_up_mix_q8w_impl<NT>(lo, normed, w_qs, w_d, mixed, mixed_xq, mixed_xd, post, T, D, HC);       \
    }
// lo [T, 256] raw dots + post_raw [T, 4] | normed [T, 4, D] f32 | w_qs [4D, 256] | w_d [4D, 8] |
// mixed [T, D] f32 | mixed_xq [T, D] / mixed_xd [T, D/32] (optional Q8_0 of `mixed`) | post [T, 4] or nullptr
Q4X_HC_UP_Q8W_KERNEL(hc_up_mix_q8w_mma_t8, 1)
Q4X_HC_UP_Q8W_KERNEL(hc_up_mix_q8w_mma_t16, 2)

// SM86 Grid-Filled Weight-Only Q8_0 Tensor Core `hc_up_mix` for `!emit_q8` (`T in 2..=16`):
//   - Fixes SM86 grid underfill: `D / 16 = 128` CTAs across 82 SMs (0 idle SMs vs 18 idle at 64 CTAs!),
//     4 warps (128 threads), 17 KB SMEM (half of 34 KB -> 2+ CTAs/SM co-resident!).
// grid (D / 16, 1, 1), block 128. Requires LR == 256, HC == 4.
template <int NT>
__device__ __forceinline__ void hc_up_mix_q8w_16_impl(
    const float* __restrict__ lo, const float* __restrict__ normed, const int8_t* __restrict__ w_qs,
    const __half* __restrict__ w_d, float* __restrict__ mixed, float* __restrict__ post,
    int T, int D, int HC
) {
    __shared__ __align__(16) int8_t s_w[4][16][272];    // 17 KB (reused as `sh_mix` after MMAs!)
    __shared__ __align__(16) __half s_x[NT * 8][272];   // 4.25-8.5 KB
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3 == HC stream `c`!
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int c = warp;
    const int d0 = blockIdx.x * 16;
    const int r_base = c * D + d0;
    const float inv_hc = 1.0f / (float)HC;

#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int row = it * 2 + (lane >> 4);
        const int col = (lane & 15) * 16;
        cp_async16_cg(&s_w[warp][row][col], w_qs + (size_t)(r_base + row) * 256 + col);
    }
    cp_async_commit();

    const size_t stride_s = (size_t)T * (256 + HC);
    for (int idx = tid; idx < T * 256; idx += 128) {
        const int t = idx >> 8;
        const int r = idx & 255;
        float sum = 0.0f;
#pragma unroll
        for (int sp = 0; sp < 8; ++sp) sum += lo[(size_t)sp * stride_s + idx];
        s_x[t][r] = __float2half_rn(siluf(sum * inv_hc));
    }
    if (post && blockIdx.x == 0 && tid < T * HC) {
        float sum = 0.0f;
#pragma unroll
        for (int sp = 0; sp < 8; ++sp) sum += lo[(size_t)sp * stride_s + (size_t)T * 256 + tid];
        post[tid] = 2.0f * sigmoidf(sum * inv_hc);
    }
    cp_async_wait<0>();
    __syncthreads();

    const __half* xrow[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int t = n * 8 + gid;
        xrow[n] = (t < T) ? &s_x[t][0] : nullptr;
    }
    uint2 x[NT][8][2];
    q8w_load_x<NT>(xrow, x);
    float f[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) f[n][0] = f[n][1] = f[n][2] = f[n][3] = 0.0f;
    q8w_tile16_k256_f16<NT>(s_w[warp], x, w_d + (size_t)(r_base + gid) * 8,
                            w_d + (size_t)(r_base + gid + 8) * 8, f);
    __syncthreads();

    float (*sh_mix)[16][NT * 8] = reinterpret_cast<float (*)[16][NT * 8]>(&s_w[0][0][0]); // [4][16][NT*8]
    const int dl0 = d0 + gid;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int t = n * 8 + tig * 2 + j;
            if (t < T) {
                const float* nr = normed + ((size_t)t * HC + c) * D;
                sh_mix[c][gid][t]     = sigmoidf(f[n][j]) * nr[dl0];
                sh_mix[c][gid + 8][t] = sigmoidf(f[n][2 + j]) * nr[dl0 + 8];
            }
        }
    }
    __syncthreads();

    // 128 threads = 8 tokens x 16 dims in parallel!
    const int t_base = tid >> 4; // 0..7
    const int rr = tid & 15;     // 0..15
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int t = n * 8 + t_base;
        if (t < T) {
            const float sm = sh_mix[0][rr][t] + sh_mix[1][rr][t]
                           + sh_mix[2][rr][t] + sh_mix[3][rr][t];
            mixed[(size_t)t * D + d0 + rr] = sm * inv_hc;
        }
    }
}

#define Q4X_HC_UP_Q8W_16_KERNEL(NAME, NT)                                                              \
    extern "C" __global__ void __launch_bounds__(128, 3) NAME(                                         \
        const float* __restrict__ lo, const float* __restrict__ normed, const int8_t* __restrict__ w_qs, \
        const __half* __restrict__ w_d, float* __restrict__ mixed, float* __restrict__ post,           \
        int T, int D, int LR, int HC) {                                                                \
        hc_up_mix_q8w_16_impl<NT>(lo, normed, w_qs, w_d, mixed, post, T, D, HC);                       \
    }
Q4X_HC_UP_Q8W_16_KERNEL(hc_up_mix_q8w_mma_16_t8, 1)
Q4X_HC_UP_Q8W_16_KERNEL(hc_up_mix_q8w_mma_16_t16, 2)

// Fused Prefill SM86 Weight-Only Q8_0 Tensor Core `hc_up_mix` (`T > 16`):
//   - Eliminates `dequant_q8r_f16(w_up)`, `hc_up_out [T, 8192]` FP32 (134 MB/call!),
//     `hc_normed [T, 8192]` FP32 (134 MB/call!), and `hc_apply_up_mix`!
//   - Each CTA loads its `w_up` tile (`8 warps x 16 rows x 256 INT8 = 32 KB`) ONCE into SMEM
//     and amortizes it across 64 tokens (8 substeps of 8 tokens), reading FP16 `normed_f16`.
// grid (D / 32, ceil(T / 64), 1), block 256. Requires LR == 256, HC == 4.
extern "C" __global__ void __launch_bounds__(256, 2) hc_up_mix_q8w_prefill(
    const __half* __restrict__ lo_f16,     // [T, 256] f16 silu(lo / 4)
    const __half* __restrict__ normed_f16, // [T, 4, D] f16
    const int8_t* __restrict__ w_qs,       // [4 * D, 256] i8
    const __half* __restrict__ w_d,        // [4 * D, 8] f16
    float* __restrict__ mixed,             // [T, D] f32
    int T,
    int D,
    int HC
) {
    __shared__ __align__(16) int8_t s_w[8][16][272]; // 34 KB (persistent across all 64 tokens!)
    __shared__ __align__(16) __half s_x[8][272];     // 4.35 KB
    __shared__ float sh_mix[8][16][8];               // 4 KB
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int c = warp >> 1;
    const int h = warp & 1;
    const int d0 = blockIdx.x * 32;
    const int r_base = c * D + d0 + h * 16;
    const float inv_hc = 1.0f / (float)HC;

#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int row = it * 2 + (lane >> 4);
        const int col = (lane & 15) * 16;
        cp_async16_cg(&s_w[warp][row][col], w_qs + (size_t)(r_base + row) * 256 + col);
    }
    cp_async_commit();
    const __half* wd0 = w_d + (size_t)(r_base + gid) * 8;
    const __half* wd1 = w_d + (size_t)(r_base + gid + 8) * 8;
    cp_async_wait<0>();
    __syncwarp();

    const int lt_ld = tid >> 5;       // 0..7
    const int lc_ld = (tid & 31) * 8; // 0..248
    const int hh = lane >> 4;
    const int rr = lane & 15;
    const int t_cta = (int)blockIdx.y * 64;

    for (int sub = 0; sub < 8; ++sub) {
        const int t_base = t_cta + sub * 8;
        if (t_base >= T) break;
        const int t_rem = min(8, T - t_base);

        if (lt_ld < t_rem) {
            *reinterpret_cast<uint4*>(&s_x[lt_ld][lc_ld]) =
                __ldg(reinterpret_cast<const uint4*>(lo_f16 + (size_t)(t_base + lt_ld) * 256 + lc_ld));
        } else {
            *reinterpret_cast<uint4*>(&s_x[lt_ld][lc_ld]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const __half* xrow[1] = { (gid < t_rem) ? &s_x[gid][0] : nullptr };
        uint2 x[1][8][2];
        q8w_load_x<1>(xrow, x);
        float f[1][4];
        f[0][0] = 0.0f; f[0][1] = 0.0f; f[0][2] = 0.0f; f[0][3] = 0.0f;
        q8w_tile16_k256_f16<1>(s_w[warp], x, wd0, wd1, f);

#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int lt = tig * 2 + j;
            if (lt < t_rem) {
                sh_mix[warp][gid][lt]     = sigmoidf(f[0][j]);
                sh_mix[warp][gid + 8][lt] = sigmoidf(f[0][2 + j]);
            }
        }
        __syncthreads();

        if (warp < t_rem) {
            const int t = t_base + warp;
            const __half* nr = normed_f16 + (size_t)t * ((size_t)HC * D) + d0 + lane;
            const float sm = sh_mix[0 + hh][rr][warp] * __half2float(__ldg(&nr[0]))
                           + sh_mix[2 + hh][rr][warp] * __half2float(__ldg(&nr[(size_t)D]))
                           + sh_mix[4 + hh][rr][warp] * __half2float(__ldg(&nr[(size_t)2 * D]))
                           + sh_mix[6 + hh][rr][warp] * __half2float(__ldg(&nr[(size_t)3 * D]));
            mixed[(size_t)t * D + d0 + lane] = sm * inv_hc;
        }
        __syncthreads();
    }
}

// Prefill helper: split fused `[T, 260]` (down+inject) raw dots into `lo_f16 [T, 256]` + `post [T, 4]`.
// grid (T, 1, 1), block 256
extern "C" __global__ void __launch_bounds__(256) hc_silu_post_split_f16(
    const float* __restrict__ in_260,
    __half* __restrict__ lo_f16,
    float* __restrict__ post,
    int T,
    float inv_hc
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = in_260 + (size_t)t * 260;
    lo_f16[(size_t)t * 256 + tid] = __float2half_rn(siluf(row[tid] * inv_hc));
    if (tid < 4) {
        post[(size_t)t * 4 + tid] = 2.0f * sigmoidf(row[256 + tid] * inv_hc);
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

// Prefill helper (weight-only Q8 HC): apply silu(x / HC) and convert to f16 for the cuBLAS FP16 up-GEMM
extern "C" __global__ void hc_silu_div_f16(
    const float* __restrict__ in_f32,
    __half* __restrict__ out_f16,
    int n,
    float inv_hc
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out_f16[i] = __float2half_rn(siluf(in_f32[i] * inv_hc));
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

// Runtime steering / refusal control vector applied in place to all HC residual streams.
// Reads `*scale_dev` from device memory so per-request enable/disable/scaling works inside
// captured CUDA graphs with zero re-capture.
//   mode == 0 (Project): x <- x - (*scale_dev) * (x . v_hat) * v_hat
//   mode == 1 (Add):     x <- x + (*scale_dev) * v
// grid (HC, T, 1), block 256
extern "C" __global__ void __launch_bounds__(256) cvec_apply_streams(
    float* __restrict__ streams,
    const float* __restrict__ dir,
    const float* __restrict__ scale_dev,
    int D,
    int HC,
    int mode
) {
    const float scale = *scale_dev;
    if (scale == 0.0f) return;
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    float* x = streams + ((size_t)t * HC + c) * D;
    if (mode == 1) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            x[d] = fmaf(scale, dir[d], x[d]);
        }
        return;
    }
    __shared__ float sh[32];
    if (D == 2048) {
        float xv[8], vv[8];
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = threadIdx.x + i * 256;
            xv[i] = x[d];
            vv[i] = dir[d];
            dot = fmaf(xv[i], vv[i], dot);
        }
        dot = block_sum(dot, sh);
        const float coeff = -scale * dot;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = threadIdx.x + i * 256;
            x[d] = fmaf(coeff, vv[i], xv[i]);
        }
    } else {
        float dot = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            dot = fmaf(x[d], dir[d], dot);
        }
        dot = block_sum(dot, sh);
        const float coeff = -scale * dot;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            x[d] = fmaf(coeff, dir[d], x[d]);
        }
    }
}

// =============================================================================
// Runtime Writer-Projection Overlays (exact equivalence to W' = W - s * B B^T W)
// =============================================================================
// Shared C-ABI descriptors (matched by #[repr(C)] structs in Rust) so switching
// between Base, AtomicChat rank-1 LoRA, and OpenUncensored rank-2 edit.safetensors
// (or changing scale per request) requires ZERO CUDA graph re-capture!

#define Q4X_MAX_WRITER_OVERLAYS 8

struct WriterSiteDesc {
    uint64_t ptrs[Q4X_MAX_WRITER_OVERLAYS];
    int32_t  ranks[Q4X_MAX_WRITER_OVERLAYS];
    float    base_s[Q4X_MAX_WRITER_OVERLAYS];
};

struct WriterOverlayControl {
    int32_t active_idx; // -1 = disabled, 0..N-1 = active writer overlay
    float   scale;      // user multiplier (0.0 = disabled)
};

// Apply y <- y - (scale * base_s) * B (B^T y) in place to 8 register values (D == 2048, blockDim == 256).
// Exact even for non-orthogonal B because all dots are computed against the original `vals`.
__device__ __forceinline__ void apply_writer_proj_regs8(
    float vals[8],
    float* __restrict__ sh,
    const WriterSiteDesc* __restrict__ site,
    const WriterOverlayControl* __restrict__ ctrl,
    int D
) {
    if (!site || !ctrl) return;
    const int ov = ctrl->active_idx;
    const float mult = ctrl->scale;
    if (ov < 0 || ov >= Q4X_MAX_WRITER_OVERLAYS || mult == 0.0f) return;
    const int rank = site->ranks[ov];
    const float eff_s = mult * site->base_s[ov];
    if (rank <= 0 || eff_s == 0.0f) return;
    const float* B = reinterpret_cast<const float*>(site->ptrs[ov]);
    if (!B) return;

    float delta[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) delta[i] = 0.0f;

    for (int r = 0; r < rank; ++r) {
        const float* br = B + (size_t)r * D;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = threadIdx.x + i * 256;
            dot = fmaf(vals[i], br[d], dot);
        }
        dot = block_sum(dot, sh);
        const float coeff = -eff_s * dot;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = threadIdx.x + i * 256;
            delta[i] = fmaf(coeff, br[d], delta[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) vals[i] += delta[i];
}

// In-place writer projection on a [T, D] f32 activation buffer (e.g. `ple_val`, `sub_out`).
// grid (T, 1, 1), block 256
extern "C" __global__ void __launch_bounds__(256) writer_proj_f32(
    float* __restrict__ x_all,
    const WriterSiteDesc* __restrict__ site,
    const WriterOverlayControl* __restrict__ ctrl,
    int D
) {
    if (!site || !ctrl) return;
    const int ov = ctrl->active_idx;
    const float mult = ctrl->scale;
    if (ov < 0 || ov >= Q4X_MAX_WRITER_OVERLAYS || mult == 0.0f) return;
    const int rank = site->ranks[ov];
    const float eff_s = mult * site->base_s[ov];
    if (rank <= 0 || eff_s == 0.0f) return;

    const int t = blockIdx.x;
    float* x = x_all + (size_t)t * D;
    __shared__ float sh[32];
    if (D == 2048) {
        float vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] = x[threadIdx.x + i * 256];
        apply_writer_proj_regs8(vals, sh, site, ctrl, D);
#pragma unroll
        for (int i = 0; i < 8; ++i) x[threadIdx.x + i * 256] = vals[i];
    } else {
        const float* B = reinterpret_cast<const float*>(site->ptrs[ov]);
        if (!B) return;
        for (int r = 0; r < rank; ++r) {
            const float* br = B + (size_t)r * D;
            float dot = 0.0f;
            for (int d = threadIdx.x; d < D; d += blockDim.x) dot = fmaf(x[d], br[d], dot);
            dot = block_sum(dot, sh);
            const float coeff = -eff_s * dot;
            for (int d = threadIdx.x; d < D; d += blockDim.x) x[d] = fmaf(coeff, br[d], x[d]);
        }
    }
}

// In-place writer projection on [T, HC, D] f32 streams (used for `embed_tokens` after expand).
// grid (HC, T, 1), block 256
extern "C" __global__ void __launch_bounds__(256) writer_proj_streams(
    float* __restrict__ streams,
    const WriterSiteDesc* __restrict__ site,
    const WriterOverlayControl* __restrict__ ctrl,
    int D,
    int HC
) {
    if (!site || !ctrl) return;
    const int ov = ctrl->active_idx;
    const float mult = ctrl->scale;
    if (ov < 0 || ov >= Q4X_MAX_WRITER_OVERLAYS || mult == 0.0f) return;
    const int rank = site->ranks[ov];
    const float eff_s = mult * site->base_s[ov];
    if (rank <= 0 || eff_s == 0.0f) return;

    const int c = blockIdx.x;
    const int t = blockIdx.y;
    float* x = streams + ((size_t)t * HC + c) * D;
    __shared__ float sh[32];
    if (D == 2048) {
        float vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] = x[threadIdx.x + i * 256];
        apply_writer_proj_regs8(vals, sh, site, ctrl, D);
#pragma unroll
        for (int i = 0; i < 8; ++i) x[threadIdx.x + i * 256] = vals[i];
    } else {
        const float* B = reinterpret_cast<const float*>(site->ptrs[ov]);
        if (!B) return;
        for (int r = 0; r < rank; ++r) {
            const float* br = B + (size_t)r * D;
            float dot = 0.0f;
            for (int d = threadIdx.x; d < D; d += blockDim.x) dot = fmaf(x[d], br[d], dot);
            dot = block_sum(dot, sh);
            const float coeff = -eff_s * dot;
            for (int d = threadIdx.x; d < D; d += blockDim.x) x[d] = fmaf(coeff, br[d], x[d]);
        }
    }
}
