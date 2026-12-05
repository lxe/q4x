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
    int T,
    int D,
    int HC,
    float eps
) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int c = blockIdx.y;
    if (t == 0 && c == 0 && lo_zero) {
        const int n_lo = T * Q4X_LR;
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
    float* out_f = normed_f32 + base;
    uint16_t* out_b = normed_bf16 ? (normed_bf16 + base) : nullptr;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float y = x[d] * inv * (1.0f + bf16_to_f32(w[d]));
        out_f[d] = y;
        if (out_b) out_b[d] = f32_to_bf16(y);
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
    int T,
    int D,
    int HC,
    float eps
) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int c = blockIdx.y;
    if (t == 0 && c == 0 && lo_zero) {
        const int n_lo = T * Q4X_LR;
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
        float* out_f = normed_f32 + base;
        uint16_t* out_b = normed_bf16 ? (normed_bf16 + base) : nullptr;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = threadIdx.x + i * 256;
            const float y = vals[i] * inv * (1.0f + bf16_to_f32(w[d]));
            out_f[d] = y;
            if (out_b) out_b[d] = f32_to_bf16(y);
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float v = fmaf(p, sub[d], st[d]);
            st[d] = v;
            ss = fmaf(v, v, ss);
        }
        ss = block_sum(ss, sh);
        const float inv = rsqrtf(ss / (float)D + eps);
        float* out_f = normed_f32 + base;
        uint16_t* out_b = normed_bf16 ? (normed_bf16 + base) : nullptr;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float y = st[d] * inv * (1.0f + bf16_to_f32(w[d]));
            out_f[d] = y;
            if (out_b) out_b[d] = f32_to_bf16(y);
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
