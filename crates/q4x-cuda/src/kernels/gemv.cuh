// High-bandwidth GEMV, dequantization, and repacking kernels for SM86 (RTX 3090).
//
// Supports:
//   - Repacked Q8_0 (`qs: [N, K] i8`, `d: [N, K/32] f16`) -> ~800 GB/s on RTX 3090!
//     (Uses 16B `int4` vectorized loads + `dp4a` / FMA for `M = 1..16` tokens)
//   - Standard Q8_0 -> Repacked Q8_0 GPU conversion (`repack_q8_0_to_planar`)
//   - Repacked Q8_0 -> FP16 dequant (`dequant_q8r_f16`) for cuBLAS tensor-core prefill
//   - BF16 GEMV (`M = 1..16`, `uint4` 8-bf16 vectorized loads)
//   - INT4_G128 (`qweight: [N, K/2] u8`, `scales: [N, K/128] f16`) GEMV & FP16 dequant
//   - Vocab-truncated 40K draft head GEMV (`gemv_q8r_subset`) for HyperQwen DFlash2!
#pragma once

#include "common.cuh"

// Repack standard ggml Q8_0 blocks (34 B/block: 2B f16 d + 32B i8 qs) into planar GPU layout:
//   qs_out: [rows, K] i8 contiguous
//   d_out:  [rows, K/32] __half contiguous
// grid (ceil(rows * (K/32) / 256)), block 256
extern "C" __global__ void repack_q8_0_to_planar(
    const uint8_t* __restrict__ src_blocks,
    int8_t* __restrict__ qs_out,
    __half* __restrict__ d_out,
    int rows,
    int K
) {
    const int nb_row = K >> 5;
    const size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)rows * nb_row;
    if (blk >= total) return;

    const uint8_t* src = src_blocks + blk * 34;
    uint16_t d_bits = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
    d_out[blk] = __ushort_as_half(d_bits);

    int8_t* dst = qs_out + blk * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        dst[i] = (int8_t)src[2 + i];
    }
}

// Dequantize planar Q8_0 (`qs [rows, K]`, `d [rows, K/32]`) to FP16 `[rows, K]` for cuBLAS GEMM.
// grid (ceil((rows * K / 16) / 256)), block 256 (each thread dequants 16 weights)
extern "C" __global__ void dequant_q8r_f16(
    const int8_t* __restrict__ qs,
    const __half* __restrict__ d,
    __half* __restrict__ out_f16,
    int rows,
    int K
) {
    const size_t vec = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t nvecs = ((size_t)rows * K) >> 4;
    if (vec >= nvecs) return;

    const size_t base = vec << 4;
    const int4 raw = *(const int4*)(qs + base);
    const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
    const float sc = __half2float(d[base >> 5]);

    uint32_t out_u32[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        __half h0 = __float2half_rn((float)q[2 * i] * sc);
        __half h1 = __float2half_rn((float)q[2 * i + 1] * sc);
        out_u32[i] = (uint32_t)__half_as_ushort(h0) | ((uint32_t)__half_as_ushort(h1) << 16);
    }
    uint4* dst = reinterpret_cast<uint4*>(out_f16 + base);
    dst[0] = make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
    dst[1] = make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]);
}

// Quantize FP32 activations `x[T, K]` -> planar symmetric INT8 `xq[T, K]` + `xd[T, K/32]` f32
// for 71-TOPS SM86 `__dp4a` GEMV & MoE kernels!
// One warp per 32-element block, 4 warps per CTA.
// grid (ceil((T * (K/32)) / 4)), block 128
extern "C" __global__ void __launch_bounds__(128) quantize_f32_to_q8(
    const float* __restrict__ x,
    int8_t* __restrict__ xq,
    float* __restrict__ xd,
    int T,
    int K
) {
    const int nb_row = K >> 5;
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= T * nb_row) return;

    const float v = x[(size_t)blk * 32 + lane];
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    q = max(-127, min(127, q));
    xq[(size_t)blk * 32 + lane] = (int8_t)q;
    if (lane == 0) xd[blk] = d;
}

// High-bandwidth SM86 `__dp4a` Q8_0 GEMV (templated on `MT` so `acc[MT]` stays 100% in registers!).
// For `MT > 1` (speculative verify M=8 / M=16), all 4 warps in the CTA cooperatively stage the
// 512-byte `xq` activation tile + 16 `xd` scales into `__shared__` memory ONCE per K-step,
// cutting global/L1 activation load traffic by 4x!
template <int MT>
__device__ __forceinline__ void gemv_q8r_dp4a_impl(
    const int8_t* __restrict__ qs,
    const __half* __restrict__ d,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ y,
    int rows,
    int K,
    int T,
    int ldx,
    int ldy
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * 4 + warp;
    const bool valid_row = (r < rows);

    const int8_t* qr = valid_row ? (qs + (size_t)r * K) : nullptr;
    const __half* dr = valid_row ? (d + (size_t)r * (K >> 5)) : nullptr;
    const int nb_x = ldx >> 5;

    float acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.0f;

    if constexpr (MT == 1) {
        if (!valid_row) return;
        for (int i = lane * 16; i < K; i += 512) {
            const int4 w_raw = *(const int4*)(qr + i);
            const float w_sc = __half2float(dr[i >> 5]);
            const int4 x_raw = *(const int4*)(xq + i);
            int isum = 0;
            isum = __dp4a(w_raw.x, x_raw.x, isum);
            isum = __dp4a(w_raw.y, x_raw.y, isum);
            isum = __dp4a(w_raw.z, x_raw.z, isum);
            isum = __dp4a(w_raw.w, x_raw.w, isum);
            acc[0] = fmaf(w_sc * xd[i >> 5], (float)isum, acc[0]);
        }
    } else {
        // Shared-memory tile for all MT tokens: 512 bytes * MT (4 KB @ MT=8, 8 KB @ MT=16) + scales
        __shared__ int4 s_xq[MT][32];
        __shared__ float s_xd[MT][16];

        for (int k0 = 0; k0 < K; k0 += 512) {
            // Cooperative load of xq[0..T][k0..k0+512] across all 128 threads (each thread loads int4 = 16 B)
            const int total_vecs = T * 32;
            for (int idx = tid; idx < total_vecs; idx += 128) {
                const int t = idx >> 5;
                const int v = idx & 31;
                const int col = k0 + v * 16;
                s_xq[t][v] = (col < K) ? *(const int4*)(xq + (size_t)t * ldx + col) : make_int4(0, 0, 0, 0);
            }
            const int total_sc = T * 16;
            for (int idx = tid; idx < total_sc; idx += 128) {
                const int t = idx >> 4;
                const int b = idx & 15;
                const int blk_col = (k0 >> 5) + b;
                s_xd[t][b] = (blk_col < (K >> 5)) ? xd[(size_t)t * nb_x + blk_col] : 0.0f;
            }
            __syncthreads();

            const int col = k0 + lane * 16;
            if (valid_row && col < K) {
                const int4 w_raw = *(const int4*)(qr + col);
                const float w_sc = __half2float(dr[col >> 5]);
                const int b = lane >> 1; // 16 weights/lane -> 2 lanes share one 32-elem scale block
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    if (t < T) {
                        const int4 x_raw = s_xq[t][lane];
                        int isum = 0;
                        isum = __dp4a(w_raw.x, x_raw.x, isum);
                        isum = __dp4a(w_raw.y, x_raw.y, isum);
                        isum = __dp4a(w_raw.z, x_raw.z, isum);
                        isum = __dp4a(w_raw.w, x_raw.w, isum);
                        acc[t] = fmaf(w_sc * s_xd[t][b], (float)isum, acc[t]);
                    }
                }
            }
            __syncthreads();
        }
        if (!valid_row) return;
    }

#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < T) {
            float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t)t * ldy + r] = s;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) gemv_q8r_dp4a_t1(
    const int8_t* __restrict__ qs, const __half* __restrict__ d,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, int rows, int K, int T, int ldx, int ldy
) {
    gemv_q8r_dp4a_impl<1>(qs, d, xq, xd, y, rows, K, T, ldx, ldy);
}

extern "C" __global__ void __launch_bounds__(128) gemv_q8r_dp4a_t8(
    const int8_t* __restrict__ qs, const __half* __restrict__ d,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, int rows, int K, int T, int ldx, int ldy
) {
    gemv_q8r_dp4a_impl<8>(qs, d, xq, xd, y, rows, K, T, ldx, ldy);
}

extern "C" __global__ void __launch_bounds__(128) gemv_q8r_dp4a_t16(
    const int8_t* __restrict__ qs, const __half* __restrict__ d,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, int rows, int K, int T, int ldx, int ldy
) {
    gemv_q8r_dp4a_impl<16>(qs, d, xq, xd, y, rows, K, T, ldx, ldy);
}

// Vocab-truncated 40K draft head `__dp4a` Q8_0 GEMV (`T <= 8`, zero register spill!)
extern "C" __global__ void __launch_bounds__(128) gemv_q8r_subset_dp4a(
    const int8_t* __restrict__ qs,
    const __half* __restrict__ d,
    const int* __restrict__ row_ids,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ y,
    int n_sub,
    int K,
    int T,
    int ldx,
    int ldy
) {
    const int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (idx >= n_sub) return;
    const int r = row_ids[idx];

    const int8_t* qr = qs + (size_t)r * K;
    const __half* dr = d + (size_t)r * (K >> 5);
    const int nb_x = ldx >> 5;

    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;

    for (int i = lane * 16; i < K; i += 512) {
        const int4 w_raw = *(const int4*)(qr + i);
        const float w_sc = __half2float(dr[i >> 5]);
        const int blk_col = i >> 5;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < T) {
                const int4 x_raw = *(const int4*)(xq + (size_t)t * ldx + i);
                int isum = 0;
                isum = __dp4a(w_raw.x, x_raw.x, isum);
                isum = __dp4a(w_raw.y, x_raw.y, isum);
                isum = __dp4a(w_raw.z, x_raw.z, isum);
                isum = __dp4a(w_raw.w, x_raw.w, isum);
                acc[t] = fmaf(w_sc * xd[(size_t)t * nb_x + blk_col], (float)isum, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < T) {
            float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t)t * ldy + idx] = s;
        }
    }
}

// Repacked Q8_0 GEMV for M = 1..16 tokens (legacy FP32-activation path kept for tests)
//   y[t, r] = sum_k (qs[r, k] * d[r, k/32]) * x[t, k]
// One warp per output row, 4 warps (4 rows) per block.
// grid (ceil(rows / 4)), block 128
extern "C" __global__ void __launch_bounds__(128) gemv_q8r(
    const int8_t* __restrict__ qs,
    const __half* __restrict__ d,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int K,
    int T,
    int ldx,
    int ldy
) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= rows) return;

    const int8_t* qr = qs + (size_t)r * K;
    const __half* dr = d + (size_t)r * (K >> 5);

    float acc[Q4X_MAXT];
#pragma unroll
    for (int t = 0; t < Q4X_MAXT; ++t) acc[t] = 0.0f;

    // 32 lanes * 16 bytes = 512 weights per warp iteration!
    for (int i = lane * 16; i < K; i += 512) {
        const int4 raw = *(const int4*)(qr + i);
        const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
        const float sc = __half2float(dr[i >> 5]);

        for (int t = 0; t < T; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t)t * ldx + i);
            float4 a = xp[0], b = xp[1], c = xp[2], e = xp[3];
            float s = (float)q[0] * a.x + (float)q[1] * a.y + (float)q[2] * a.z + (float)q[3] * a.w
                    + (float)q[4] * b.x + (float)q[5] * b.y + (float)q[6] * b.z + (float)q[7] * b.w
                    + (float)q[8] * c.x + (float)q[9] * c.y + (float)q[10] * c.z + (float)q[11] * c.w
                    + (float)q[12] * e.x + (float)q[13] * e.y + (float)q[14] * e.z + (float)q[15] * e.w;
            acc[t] = fmaf(sc, s, acc[t]);
        }
    }

    for (int t = 0; t < T; ++t) {
        float s = warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * ldy + r] = s;
    }
}

// Vocab-truncated repacked Q8_0 GEMV (HyperQwen 40K draft head):
// Computes only rows listed in `row_ids[0..n_sub]`, writing `y[t, idx]`!
// grid (ceil(n_sub / 4)), block 128
extern "C" __global__ void __launch_bounds__(128) gemv_q8r_subset(
    const int8_t* __restrict__ qs,
    const __half* __restrict__ d,
    const int* __restrict__ row_ids,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_sub,
    int K,
    int T,
    int ldx,
    int ldy
) {
    const int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (idx >= n_sub) return;
    const int r = row_ids[idx];

    const int8_t* qr = qs + (size_t)r * K;
    const __half* dr = d + (size_t)r * (K >> 5);

    float acc[Q4X_MAXT];
#pragma unroll
    for (int t = 0; t < Q4X_MAXT; ++t) acc[t] = 0.0f;

    for (int i = lane * 16; i < K; i += 512) {
        const int4 raw = *(const int4*)(qr + i);
        const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
        const float sc = __half2float(dr[i >> 5]);

        for (int t = 0; t < T; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t)t * ldx + i);
            float4 a = xp[0], b = xp[1], c = xp[2], e = xp[3];
            float s = (float)q[0] * a.x + (float)q[1] * a.y + (float)q[2] * a.z + (float)q[3] * a.w
                    + (float)q[4] * b.x + (float)q[5] * b.y + (float)q[6] * b.z + (float)q[7] * b.w
                    + (float)q[8] * c.x + (float)q[9] * c.y + (float)q[10] * c.z + (float)q[11] * c.w
                    + (float)q[12] * e.x + (float)q[13] * e.y + (float)q[14] * e.z + (float)q[15] * e.w;
            acc[t] = fmaf(sc, s, acc[t]);
        }
    }

    for (int t = 0; t < T; ++t) {
        float s = warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * ldy + idx] = s;
    }
}

template <int MT>
__device__ __forceinline__ void gemv_bf16_impl(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int K,
    int T,
    int ldx,
    int ldy
) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= rows) return;

    const uint16_t* wr = w_bf16 + (size_t)r * K;
    float acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.0f;

    for (int i = lane * 8; i < K; i += 256) {
        const uint4 raw = *(const uint4*)(wr + i);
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
                const float4* xp = reinterpret_cast<const float4*>(x + (size_t)t * ldx + i);
                float4 a = xp[0], b = xp[1];
                acc[t] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w
                        + wv[4] * b.x + wv[5] * b.y + wv[6] * b.z + wv[7] * b.w;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < T) {
            float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t)t * ldy + r] = s;
        }
    }
}

// BF16 GEMV for M = 1..16 tokens (Tier-0 sensitive weights: routers, indexer, PLE proj, in_proj_a/b, etc.)
// grid (ceil(rows / 4)), block 128
extern "C" __global__ void __launch_bounds__(128) gemv_bf16(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int K,
    int T,
    int ldx,
    int ldy
) {
    if (T == 1)      gemv_bf16_impl<1>(w_bf16, x, y, rows, K, 1, ldx, ldy);
    else if (T <= 8) gemv_bf16_impl<8>(w_bf16, x, y, rows, K, T, ldx, ldy);
    else             gemv_bf16_impl<16>(w_bf16, x, y, rows, K, T, ldx, ldy);
}

template <int MT>
__device__ __forceinline__ void gemv_int4_g128_impl(
    const uint8_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    const __half* __restrict__ zeros,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int K,
    int T,
    int ldx,
    int ldy
) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= rows) return;

    const uint8_t* wr = qweight + (size_t)r * (K >> 1);
    const __half* sr = scales + (size_t)r * (K >> 7);
    const __half* zr = zeros ? (zeros + (size_t)r * (K >> 7)) : nullptr;

    float acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.0f;

    for (int i = lane * 16; i < K; i += 512) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(wr + (i >> 1)));
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&raw);
        const int g = i >> 7;
        const float sc = __half2float(__ldg(&sr[g]));
        const float zp = zr ? __half2float(__ldg(&zr[g])) : 8.0f;
        float w[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            w[2 * j]     = (float)(b[j] & 0x0f) - zp;
            w[2 * j + 1] = (float)(b[j] >> 4)   - zp;
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < T) {
                const float4* xp = reinterpret_cast<const float4*>(x + (size_t)t * ldx + i);
                float4 a = __ldg(&xp[0]), bv = __ldg(&xp[1]), c = __ldg(&xp[2]), e = __ldg(&xp[3]);
                float sub = fmaf(w[0], a.x, fmaf(w[1], a.y, fmaf(w[2], a.z, w[3] * a.w)))
                          + fmaf(w[4], bv.x, fmaf(w[5], bv.y, fmaf(w[6], bv.z, w[7] * bv.w)))
                          + fmaf(w[8], c.x, fmaf(w[9], c.y, fmaf(w[10], c.z, w[11] * c.w)))
                          + fmaf(w[12], e.x, fmaf(w[13], e.y, fmaf(w[14], e.z, w[15] * e.w)));
                acc[t] = fmaf(sc, sub, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < T) {
            float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t)t * ldy + r] = s;
        }
    }
}

// INT4_G128 GEMV (DFlash2 W4 & Marlin/GPTQ ablation format)
extern "C" __global__ void __launch_bounds__(128) gemv_int4_g128(
    const uint8_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    const __half* __restrict__ zeros,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int K,
    int T,
    int ldx,
    int ldy
) {
    if (T == 1)      gemv_int4_g128_impl<1>(qweight, scales, zeros, x, y, rows, K, 1, ldx, ldy);
    else if (T <= 8) gemv_int4_g128_impl<8>(qweight, scales, zeros, x, y, rows, K, T, ldx, ldy);
    else             gemv_int4_g128_impl<16>(qweight, scales, zeros, x, y, rows, K, T, ldx, ldy);
}

// Dequantize INT4_G128 -> FP16 [rows, K] for cuBLAS prefill
// grid (ceil((rows * K / 16) / 256)), block 256
extern "C" __global__ void dequant_int4_g128_f16(
    const uint8_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    const __half* __restrict__ zeros,
    __half* __restrict__ out_f16,
    int rows,
    int K
) {
    const size_t vec = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t nvecs = ((size_t)rows * K) >> 4;
    if (vec >= nvecs) return;
    const size_t base = vec << 4;
    const size_t g = base >> 7;
    const uint2 raw = *(const uint2*)(qweight + (base >> 1));
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&raw);
    const float sc = __half2float(scales[g]);
    const float zp = zeros ? __half2float(zeros[g]) : 8.0f;

    uint32_t out_u32[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        __half h0 = __float2half_rn(((float)(b[j] & 0x0f) - zp) * sc);
        __half h1 = __float2half_rn(((float)(b[j] >> 4)   - zp) * sc);
        out_u32[j] = (uint32_t)__half_as_ushort(h0) | ((uint32_t)__half_as_ushort(h1) << 16);
    }
    uint4* dst = reinterpret_cast<uint4*>(out_f16 + base);
    dst[0] = make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
    dst[1] = make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]);
}

// ============================================================================
// SM86 INT8 Tensor Core Q8_0 GEMM (`mma.sync.aligned.m16n8k32.s8`, T in 2..=8)
// + Fused Multi-Matrix Q8/BF16 Projections & 2-Kernel Fused Shared Expert!
// ============================================================================

// Device helper: 4-way Split-K (128 threads = 4 warps) INT8 Tensor Core tile [16 rows x T<=8 tokens]
// on planar Q8_0 (`qs [rows, K]`, `d [rows, K/32]`) x (`xq [T, ldx]`, `xd [T, ldx/32]`).
// Compact 10 KB SMEM (`s_w[4][2][16][80]`, reused as `sh[4][16][8]`) keeps 4 CTAs/SM occupancy on SM86!
__device__ __forceinline__ void gemv_q8r_mma_tile16_t8(
    const int8_t* __restrict__ qs,
    const __half* __restrict__ d,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ y,
    int8_t (*s_w)[2][16][80], // [4][2][16][80] = 10 KB (80B stride -> 0 bank conflicts, reused as sh!)
    int r0,
    int rows,
    int K,
    int T,
    int ldx,
    int ldy
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..3 (4-way Split-K)
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;   // 0..3
    const int nb_k = K >> 5;
    const int nb_x = ldx >> 5;
    const int n_pairs = (nb_k + 1) >> 1;
    const int r_lo = r0 + gid;
    const int r_hi = r_lo + 8;
    const bool valid_lo = (r_lo < rows);
    const bool valid_hi = (r_hi < rows);
    const int t0 = tig * 2;
    const int t1 = t0 + 1;

    const __half* dr0 = valid_lo ? (d + (size_t)r_lo * nb_k) : nullptr;
    const __half* dr1 = valid_hi ? (d + (size_t)r_hi * nb_k) : nullptr;
    const int8_t* xqt = (gid < T) ? (xq + (size_t)gid * ldx) : nullptr;

    const int ld_row0 = lane >> 2;        // 0..7
    const int ld_col  = (lane & 3) * 16;  // 0, 16, 32, 48 (4 consecutive lanes -> 64B coalesced!)
    const bool v_ld0 = (r0 + ld_row0) < rows;
    const bool v_ld1 = (r0 + ld_row0 + 8) < rows;
    const int8_t* g_ld0 = v_ld0 ? (qs + (size_t)(r0 + ld_row0) * K) : qs;
    const int8_t* g_ld1 = v_ld1 ? (qs + (size_t)(r0 + ld_row0 + 8) * K) : qs;

    auto issue_pair = [&](int p, int stage) {
        const int col0 = p << 6;
        const bool in_k = (col0 + ld_col) < K;
        cp_async16_cg_z(&s_w[warp][stage][ld_row0][ld_col], g_ld0 + (in_k ? (col0 + ld_col) : 0),
                        (v_ld0 && in_k) ? 16 : 0);
        cp_async16_cg_z(&s_w[warp][stage][ld_row0 + 8][ld_col], g_ld1 + (in_k ? (col0 + ld_col) : 0),
                        (v_ld1 && in_k) ? 16 : 0);
        cp_async_commit();
    };

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    if (warp < n_pairs) {
        issue_pair(warp, 0);
        int step = 0;
        for (int p = warp; p < n_pairs; p += 4, ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            const int p_next = p + 4;
            if (p_next < n_pairs) {
                issue_pair(p_next, nxt);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int b = p * 2 + sub;
                if (b >= nb_k) break;
                const int col0 = b << 5;
                const int scol = sub << 5;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid][scol + tig * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid][scol + 16 + tig * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid + 8][scol + tig * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid + 8][scol + 16 + tig * 4]);
                const uint32_t b0 = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + tig * 4)) : 0u;
                const uint32_t b1 = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + 16 + tig * 4)) : 0u;

                int32_t c0, c1, c2, c3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(0), "r"(0), "r"(0), "r"(0)
                );

                const float ws0 = valid_lo ? __half2float(__ldg(dr0 + b)) : 0.0f;
                const float ws1 = valid_hi ? __half2float(__ldg(dr1 + b)) : 0.0f;
                const float xs0 = (t0 < T) ? __ldg(xd + (size_t)t0 * nb_x + b) : 0.0f;
                const float xs1 = (t1 < T) ? __ldg(xd + (size_t)t1 * nb_x + b) : 0.0f;
                f0 = fmaf(ws0 * xs0, (float)c0, f0);
                f1 = fmaf(ws0 * xs1, (float)c1, f1);
                f2 = fmaf(ws1 * xs0, (float)c2, f2);
                f3 = fmaf(ws1 * xs1, (float)c3, f3);
            }
        }
    }
    __syncthreads(); // all warps finished reading s_w -> reuse s_w as sh[4][16][8]!

    float (*sh)[16][8] = reinterpret_cast<float (*)[16][8]>(&s_w[0][0][0][0]);
    sh[warp][gid][t0]     = f0;
    sh[warp][gid][t1]     = f1;
    sh[warp][gid + 8][t0] = f2;
    sh[warp][gid + 8][t1] = f3;
    __syncthreads();

    const int rl = tid >> 3; // 0..15
    const int t = tid & 7;   // 0..7
    const int r_out = r0 + rl;
    if (t < T && r_out < rows) {
        y[(size_t)t * ldy + r_out] = sh[0][rl][t] + sh[1][rl][t] + sh[2][rl][t] + sh[3][rl][t];
    }
}

// Standalone SM86 INT8 Tensor Core Q8_0 GEMM for `T in 2..=8`!
// grid (ceil(rows / 16)), block 128
extern "C" __global__ void __launch_bounds__(128, 4) gemv_q8r_mma_t8(
    const int8_t* __restrict__ qs, const __half* __restrict__ d,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, int rows, int K, int T, int ldx, int ldy
) {
    __shared__ __align__(16) int8_t s_w[4][2][16][80];
    gemv_q8r_mma_tile16_t8(qs, d, xq, xd, y, s_w, blockIdx.x * 16, rows, K, T, ldx, ldy);
}

// High-throughput SM86 INT8 Tensor Core (`mma.sync.m16n8k32.s8`) Q8_0 Prefill GEMM (`T > 16`)!
//   - Replaces `f32_to_f16` + `dequant_q8r_f16` (up to 32 MB HBM write/read!) + FP16 cuBLAS (142 TFLOPS)
//     with direct block-32 INT8 IMMA (284 TOPS SM86 peak, zero `w_dequant_f16` roundtrip!).
//   - 64x64 output tile per CTA (2x2 warps -> 32x32/warp = 2x4 m16n8k32 MMAs per Q8 block),
//     double-buffered 128-bit coalesced `cp.async.cg`, conflict-free 80B SMEM stride, 21.5 KB SMEM -> 3-4 CTAs/SM!
//   - Exact per-32-block scale multiply `fmaf(ws * xs, (float)c, acc)` matching `gemv_q8r_mma_t8`.
//   - Coalesced `[T, rows]` epilogue via in-place SMEM transpose (`s_out[64][65]` reusing `s_w + s_x`).
// grid (ceil(rows / 64), ceil(T / 64), 1), block 128. Requires `K % 64 == 0`.
extern "C" __global__ void __launch_bounds__(128, 3) gemm_q8r_imma_prefill(
    const int8_t* __restrict__ qs,  // [rows, K] i8
    const __half* __restrict__ d,   // [rows, K/32] f16
    const int8_t* __restrict__ xq,  // [T, K] i8
    const float* __restrict__ xd,   // [T, K/32] f32
    float* __restrict__ y,          // [T, rows] f32
    int rows,
    int K,
    int T
) {
    __shared__ __align__(16) union {
        struct {
            int8_t s_w[2][64][80]; // 10,240 B
            int8_t s_x[2][64][80]; // 10,240 B
        } k;
        float s_out[64][65];       // 16,640 B (reused for coalesced epilogue)
    } smem;
    __shared__ __half s_wd[2][64][2]; // 512 B
    __shared__ float  s_xd[2][64][2]; // 1,024 B

    const int r0 = (int)blockIdx.x * 64;
    const int t0 = (int)blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int wr = warp >> 1;    // 0..1 (rows wr*32 .. wr*32+31)
    const int wt = warp & 1;     // 0..1 (toks wt*32 .. wt*32+31)
    const int gid = lane >> 2;   // 0..7
    const int tig = lane & 3;    // 0..3

    const int nb_k = K >> 5;
    const int n_k64 = K >> 6;
    const int ld_row0 = tid >> 2;       // 0..31
    const int ld_row1 = ld_row0 + 32;   // 32..63
    const int ld_col  = (tid & 3) * 16; // 0, 16, 32, 48
    const bool vr0 = (r0 + ld_row0) < rows;
    const bool vr1 = (r0 + ld_row1) < rows;
    const bool vt0 = (t0 + ld_row0) < T;
    const bool vt1 = (t0 + ld_row1) < T;
    const int8_t* gw0 = vr0 ? (qs + (size_t)(r0 + ld_row0) * K) : qs;
    const int8_t* gw1 = vr1 ? (qs + (size_t)(r0 + ld_row1) * K) : qs;
    const int8_t* gx0 = vt0 ? (xq + (size_t)(t0 + ld_row0) * K) : xq;
    const int8_t* gx1 = vt1 ? (xq + (size_t)(t0 + ld_row1) * K) : xq;

    auto issue_k64 = [&](int p, int stage) {
        const int col0 = p << 6;
        cp_async16_cg_z(&smem.k.s_w[stage][ld_row0][ld_col], gw0 + col0 + ld_col, vr0 ? 16 : 0);
        cp_async16_cg_z(&smem.k.s_w[stage][ld_row1][ld_col], gw1 + col0 + ld_col, vr1 ? 16 : 0);
        cp_async16_cg_z(&smem.k.s_x[stage][ld_row0][ld_col], gx0 + col0 + ld_col, vt0 ? 16 : 0);
        cp_async16_cg_z(&smem.k.s_x[stage][ld_row1][ld_col], gx1 + col0 + ld_col, vt1 ? 16 : 0);
        cp_async_commit();
        const int b0 = p << 1;
        if (tid < 64) {
            const int rr = r0 + tid;
            if (rr < rows) {
                s_wd[stage][tid][0] = __ldg(&d[(size_t)rr * nb_k + b0]);
                s_wd[stage][tid][1] = __ldg(&d[(size_t)rr * nb_k + b0 + 1]);
            } else {
                s_wd[stage][tid][0] = __ushort_as_half(0);
                s_wd[stage][tid][1] = __ushort_as_half(0);
            }
        } else {
            const int ti = tid - 64;
            const int tt = t0 + ti;
            if (tt < T) {
                s_xd[stage][ti][0] = __ldg(&xd[(size_t)tt * nb_k + b0]);
                s_xd[stage][ti][1] = __ldg(&xd[(size_t)tt * nb_k + b0 + 1]);
            } else {
                s_xd[stage][ti][0] = 0.0f;
                s_xd[stage][ti][1] = 0.0f;
            }
        }
    };

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    if (n_k64 > 0) {
        issue_k64(0, 0);
    }
    const int r_w = wr * 32;
    const int t_w = wt * 32;

    for (int p = 0; p < n_k64; ++p) {
        const int cur = p & 1;
        const int nxt = cur ^ 1;
        if (p + 1 < n_k64) {
            issue_k64(p + 1, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int scol = sub << 5;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            float ws0[2], ws1[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r_lo = r_w + mi * 16 + gid;
                const int r_hi = r_lo + 8;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&smem.k.s_w[cur][r_lo][scol + tig * 4]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&smem.k.s_w[cur][r_hi][scol + tig * 4]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&smem.k.s_w[cur][r_lo][scol + 16 + tig * 4]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&smem.k.s_w[cur][r_hi][scol + 16 + tig * 4]);
                ws0[mi] = __half2float(s_wd[cur][r_lo][sub]);
                ws1[mi] = __half2float(s_wd[cur][r_hi][sub]);
            }

#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int t_b = t_w + ni * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][t_b][scol + tig * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][t_b][scol + 16 + tig * 4]);
                const float xs0 = s_xd[cur][t_w + ni * 8 + tig * 2][sub];
                const float xs1 = s_xd[cur][t_w + ni * 8 + tig * 2 + 1][sub];

#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int32_t c0, c1, c2, c3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1),
                          "r"(0), "r"(0), "r"(0), "r"(0)
                    );
                    acc[mi][ni][0] = fmaf(ws0[mi] * xs0, (float)c0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(ws0[mi] * xs1, (float)c1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(ws1[mi] * xs0, (float)c2, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(ws1[mi] * xs1, (float)c3, acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    // Coalesced epilogue via in-place SMEM transpose `s_out[t_local][r_local]`!
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r_lo = r_w + mi * 16 + gid;
        const int r_hi = r_lo + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int t_lo = t_w + ni * 8 + tig * 2;
            smem.s_out[t_lo][r_lo]     = acc[mi][ni][0];
            smem.s_out[t_lo + 1][r_lo] = acc[mi][ni][1];
            smem.s_out[t_lo][r_hi]     = acc[mi][ni][2];
            smem.s_out[t_lo + 1][r_hi] = acc[mi][ni][3];
        }
    }
    __syncthreads();

    // 128 threads write 64x64 floats with 100% coalesced row-major stores to `y[t, r]`!
    const int rl = tid & 63; // 0..63
    const int t_off = tid >> 6; // 0..1
    const int r_out = r0 + rl;
    if (r_out < rows) {
#pragma unroll
        for (int tl = t_off; tl < 64; tl += 2) {
            const int t_out = t0 + tl;
            if (t_out < T) {
                y[(size_t)t_out * rows + r_out] = smem.s_out[tl][rl];
            }
        }
    }
}

// Fused SM86 INT8 Tensor Core Q8_0 Draft-Head GEMM + Per-CTA Exact Top-16 for `T in 1..=8`!
// Eliminates `df2_draft_logits` [7, 40000] HBM write+read (2.24 MB) AND `sampler_topk_p1` (~38 us)!
// Each CTA strides across `rows` in 16-row tiles, maintains exact descending top-16 per token in SMEM
// using a fast-skip 32-lane warp bitonic merge, and writes `part_vals/part_ids [T, gridDim.x, 16]`
// directly for `df2_topk_merge(n_blocks = gridDim.x, K = 16)`.
// grid (128), block 128
extern "C" __global__ void __launch_bounds__(128, 4) gemv_q8r_mma_topk16_t8(
    const int8_t* __restrict__ qs, const __half* __restrict__ d,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ part_vals, int* __restrict__ part_ids,
    int rows, int K, int T, int ldx
) {
    __shared__ __align__(16) int8_t s_w[4][2][16][80]; // 10 KB (reused as sh[4][16][8] after each tile)
    __shared__ float top_v[8][16];
    __shared__ int   top_i[8][16];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int nb_k = K >> 5;
    const int nb_x = ldx >> 5;
    const int n_pairs = (nb_k + 1) >> 1;
    const int t0 = tig * 2;
    const int t1 = t0 + 1;
    const int8_t* xqt = (gid < T) ? (xq + (size_t)gid * ldx) : nullptr;
    const int ld_row0 = lane >> 2;
    const int ld_col  = (lane & 3) * 16;

    if (tid < 128) {
        top_v[tid >> 4][tid & 15] = -INFINITY;
        top_i[tid >> 4][tid & 15] = 0x7fffffff;
    }
    __syncthreads();

    for (int r0 = (int)blockIdx.x * 16; r0 < rows; r0 += (int)gridDim.x * 16) {
        const int r_lo = r0 + gid;
        const int r_hi = r_lo + 8;
        const bool valid_lo = (r_lo < rows);
        const bool valid_hi = (r_hi < rows);
        const __half* dr0 = valid_lo ? (d + (size_t)r_lo * nb_k) : nullptr;
        const __half* dr1 = valid_hi ? (d + (size_t)r_hi * nb_k) : nullptr;
        const bool v_ld0 = (r0 + ld_row0) < rows;
        const bool v_ld1 = (r0 + ld_row0 + 8) < rows;
        const int8_t* g_ld0 = v_ld0 ? (qs + (size_t)(r0 + ld_row0) * K) : qs;
        const int8_t* g_ld1 = v_ld1 ? (qs + (size_t)(r0 + ld_row0 + 8) * K) : qs;

        auto issue_pair = [&](int p, int stage) {
            const int col0 = p << 6;
            const bool in_k = (col0 + ld_col) < K;
            cp_async16_cg_z(&s_w[warp][stage][ld_row0][ld_col], g_ld0 + (in_k ? (col0 + ld_col) : 0),
                            (v_ld0 && in_k) ? 16 : 0);
            cp_async16_cg_z(&s_w[warp][stage][ld_row0 + 8][ld_col], g_ld1 + (in_k ? (col0 + ld_col) : 0),
                            (v_ld1 && in_k) ? 16 : 0);
            cp_async_commit();
        };

        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        if (warp < n_pairs) {
            issue_pair(warp, 0);
            int step = 0;
            for (int p = warp; p < n_pairs; p += 4, ++step) {
                const int cur = step & 1;
                const int nxt = cur ^ 1;
                const int p_next = p + 4;
                if (p_next < n_pairs) {
                    issue_pair(p_next, nxt);
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncwarp();
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int b = p * 2 + sub;
                    if (b >= nb_k) break;
                    const int col0 = b << 5;
                    const int scol = sub << 5;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid][scol + tig * 4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid][scol + 16 + tig * 4]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid + 8][scol + tig * 4]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid + 8][scol + 16 + tig * 4]);
                    const uint32_t b0 = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + tig * 4)) : 0u;
                    const uint32_t b1 = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + 16 + tig * 4)) : 0u;

                    int32_t c0, c1, c2, c3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                          "r"(0), "r"(0), "r"(0), "r"(0)
                    );

                    const float ws0 = valid_lo ? __half2float(__ldg(dr0 + b)) : 0.0f;
                    const float ws1 = valid_hi ? __half2float(__ldg(dr1 + b)) : 0.0f;
                    const float xs0 = (t0 < T) ? __ldg(xd + (size_t)t0 * nb_x + b) : 0.0f;
                    const float xs1 = (t1 < T) ? __ldg(xd + (size_t)t1 * nb_x + b) : 0.0f;
                    f0 = fmaf(ws0 * xs0, (float)c0, f0);
                    f1 = fmaf(ws0 * xs1, (float)c1, f1);
                    f2 = fmaf(ws1 * xs0, (float)c2, f2);
                    f3 = fmaf(ws1 * xs1, (float)c3, f3);
                }
            }
        }
        __syncthreads();

        float (*sh)[16][8] = reinterpret_cast<float (*)[16][8]>(&s_w[0][0][0][0]);
        sh[warp][gid][t0]     = f0;
        sh[warp][gid][t1]     = f1;
        sh[warp][gid + 8][t0] = f2;
        sh[warp][gid + 8][t1] = f3;
        __syncthreads();

        for (int t = warp; t < T; t += 4) {
            const float min_top = top_v[t][15];
            float mv;
            int mi;
            if (lane < 16) {
                const int r = r0 + lane;
                mv = (r < rows) ? ((sh[0][lane][t] + sh[1][lane][t]) + (sh[2][lane][t] + sh[3][lane][t])) : -INFINITY;
                mi = (r < rows) ? r : 0x7fffffff;
            } else {
                mv = top_v[t][lane - 16];
                mi = top_i[t][lane - 16];
            }
            if (__any_sync(0xffffffffu, (lane < 16) && (mv > min_top || (mv == min_top && mi < top_i[t][15])))) {
#pragma unroll
                for (int size = 2; size <= 32; size <<= 1) {
                    const bool dir = ((lane & size) == 0);
#pragma unroll
                    for (int stride = size >> 1; stride > 0; stride >>= 1) {
                        const float ov = __shfl_xor_sync(0xffffffffu, mv, stride);
                        const int   oi = __shfl_xor_sync(0xffffffffu, mi, stride);
                        const bool is_lo = (lane & stride) == 0;
                        const bool o_better = (ov > mv) || (ov == mv && oi < mi);
                        const bool take_o = (dir == is_lo) ? o_better : (!o_better && (ov != mv || oi != mi));
                        if (take_o) { mv = ov; mi = oi; }
                    }
                }
                if (lane < 16) {
                    top_v[t][lane] = mv;
                    top_i[t][lane] = mi;
                }
            }
        }
        __syncthreads();
    }

    const int n_blocks = (int)gridDim.x;
    for (int t = warp; t < T; t += 4) {
        if (lane < 16) {
            const size_t out_idx = ((size_t)t * n_blocks + blockIdx.x) * 16 + lane;
            part_vals[out_idx] = top_v[t][lane];
            part_ids[out_idx]  = top_i[t][lane];
        }
    }
}

// Split-K SM86 INT8 Tensor Core Q8_0 GEMM for `T in 2..=8` (`K % 256 == 0`, pre-zeroed `y`)!
// Eliminates wave quantization on `[2048, 4096]` (`GDN out_proj`, `QSA o_proj`): with `grid = (128, 4)`,
// each warp issues ONE 16x256B `cp.async.cg` burst (2 full cache lines/row), overlaps activation
// register prefetch, runs 8 unrolled MMAs, and does 1 atomicAdd per output!
// grid (ceil(rows / 16), k_splits), block 128
extern "C" __global__ void __launch_bounds__(128, 3) gemv_q8r_mma_splitk_t8(
    const int8_t* __restrict__ qs, const __half* __restrict__ d,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, int rows, int K, int T, int ldx, int ldy
) {
    __shared__ __align__(16) int8_t s_w[4][16][272]; // 17 KB (reused as sh[4][16][8])
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int r0 = blockIdx.x * 16;
    const int r_lo = r0 + gid;
    const int r_hi = r_lo + 8;
    const bool valid_lo = (r_lo < rows);
    const bool valid_hi = (r_hi < rows);
    const int nb_k = K >> 5;
    const int nb_x = ldx >> 5;
    const int n_slices = K >> 8; // 256-byte slices
    const int stride_s = gridDim.y * 4;
    const int t0 = tig * 2;
    const int t1 = t0 + 1;
    const int8_t* xqt = (gid < T) ? (xq + (size_t)gid * ldx) : nullptr;
    const __half* dr0 = valid_lo ? (d + (size_t)r_lo * nb_k) : nullptr;
    const __half* dr1 = valid_hi ? (d + (size_t)r_hi * nb_k) : nullptr;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int s = (int)blockIdx.y * 4 + warp; s < n_slices; s += stride_s) {
        const int k_base = s << 8;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int row = it * 2 + (lane >> 4);
            const int col = (lane & 15) * 16;
            const int rg = r0 + row;
            cp_async16_cg_z(&s_w[warp][row][col],
                            qs + (size_t)(rg < rows ? rg : 0) * K + k_base + col,
                            (rg < rows) ? 16 : 0);
        }
        cp_async_commit();

        // Prefetch 8 blocks of activation xq into registers while cp.async.cg streams 4 KB weights!
        uint32_t xb0[8], xb1[8];
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int col0 = k_base + (kb << 5);
            xb0[kb] = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + tig * 4)) : 0u;
            xb1[kb] = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + 16 + tig * 4)) : 0u;
        }
        cp_async_wait<0>();
        __syncwarp();

        const int b0 = s << 3;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int scol = kb << 5;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[warp][gid][scol + tig * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[warp][gid][scol + 16 + tig * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[warp][gid + 8][scol + tig * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[warp][gid + 8][scol + 16 + tig * 4]);
            int32_t c0, c1, c2, c3;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(xb0[kb]), "r"(xb1[kb]),
                  "r"(0), "r"(0), "r"(0), "r"(0)
            );
            const int b = b0 + kb;
            const float ws0 = valid_lo ? __half2float(__ldg(dr0 + b)) : 0.0f;
            const float ws1 = valid_hi ? __half2float(__ldg(dr1 + b)) : 0.0f;
            const float xs0 = (t0 < T) ? __ldg(xd + (size_t)t0 * nb_x + b) : 0.0f;
            const float xs1 = (t1 < T) ? __ldg(xd + (size_t)t1 * nb_x + b) : 0.0f;
            f0 = fmaf(ws0 * xs0, (float)c0, f0);
            f1 = fmaf(ws0 * xs1, (float)c1, f1);
            f2 = fmaf(ws1 * xs0, (float)c2, f2);
            f3 = fmaf(ws1 * xs1, (float)c3, f3);
        }
    }
    __syncthreads();

    float (*sh)[16][8] = reinterpret_cast<float (*)[16][8]>(&s_w[0][0][0]);
    sh[warp][gid][t0]     = f0;
    sh[warp][gid][t1]     = f1;
    sh[warp][gid + 8][t0] = f2;
    sh[warp][gid + 8][t1] = f3;
    __syncthreads();

    const int rl = tid >> 3;
    const int t = tid & 7;
    const int r_out = r0 + rl;
    if (t < T && r_out < rows) {
        const float sum = sh[0][rl][t] + sh[1][rl][t] + sh[2][rl][t] + sh[3][rl][t];
        atomicAdd(&y[(size_t)t * ldy + r_out], sum);
    }
}

// Fused Dual Q8_0 Projection (e.g. GDN `in_proj_qkv` + `in_proj_z`) for `T = 1` (`dp4a`) and `T in 2..=8` (INT8 MMA)!
// grid (ceil((rows_a + rows_b) / 4)) for T=1, block 128
extern "C" __global__ void __launch_bounds__(128) gemv_q8r_dual_t1(
    const int8_t* __restrict__ qs_a, const __half* __restrict__ d_a, float* __restrict__ y_a, int rows_a,
    const int8_t* __restrict__ qs_b, const __half* __restrict__ d_b, float* __restrict__ y_b, int rows_b,
    const int8_t* __restrict__ xq, const float* __restrict__ xd, int K
) {
    const int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const bool is_b = (idx >= rows_a);
    const int r = is_b ? (idx - rows_a) : idx;
    if (is_b && r >= rows_b) return;

    const int8_t* qr = (is_b ? qs_b : qs_a) + (size_t)r * K;
    const __half* dr = (is_b ? d_b : d_a) + (size_t)r * (K >> 5);
    float* y = is_b ? y_b : y_a;

    float acc = 0.0f;
    for (int i = lane * 16; i < K; i += 512) {
        const int4 w_raw = *(const int4*)(qr + i);
        const int4 x_raw = *(const int4*)(xq + i);
        int isum = 0;
        isum = __dp4a(w_raw.x, x_raw.x, isum);
        isum = __dp4a(w_raw.y, x_raw.y, isum);
        isum = __dp4a(w_raw.z, x_raw.z, isum);
        isum = __dp4a(w_raw.w, x_raw.w, isum);
        acc = fmaf(__half2float(dr[i >> 5]) * xd[i >> 5], (float)isum, acc);
    }
    const float s = warp_sum(acc);
    if (lane == 0) y[r] = s;
}

// grid (ceil(rows_a / 16) + ceil(rows_b / 16)), block 128
extern "C" __global__ void __launch_bounds__(128, 4) gemv_q8r_dual_mma_t8(
    const int8_t* __restrict__ qs_a, const __half* __restrict__ d_a, float* __restrict__ y_a, int rows_a,
    const int8_t* __restrict__ qs_b, const __half* __restrict__ d_b, float* __restrict__ y_b, int rows_b,
    const int8_t* __restrict__ xq, const float* __restrict__ xd, int K, int T
) {
    __shared__ __align__(16) int8_t s_w[4][2][16][80];
    const int ta = (rows_a + 15) >> 4;
    if ((int)blockIdx.x < ta) {
        gemv_q8r_mma_tile16_t8(qs_a, d_a, xq, xd, y_a, s_w, blockIdx.x * 16, rows_a, K, T, K, rows_a);
    } else {
        gemv_q8r_mma_tile16_t8(qs_b, d_b, xq, xd, y_b, s_w, (blockIdx.x - ta) * 16, rows_b, K, T, K, rows_b);
    }
}

// Fused Triple Q8_0 Projection (e.g. QSA `q_proj` + `k_proj` + `v_proj`) for T=1 and T=2..=8!
// grid (ceil((rows_a + rows_b + rows_c) / 4)), block 128
extern "C" __global__ void __launch_bounds__(128) gemv_q8r_triple_t1(
    const int8_t* __restrict__ qs_a, const __half* __restrict__ d_a, float* __restrict__ y_a, int rows_a,
    const int8_t* __restrict__ qs_b, const __half* __restrict__ d_b, float* __restrict__ y_b, int rows_b,
    const int8_t* __restrict__ qs_c, const __half* __restrict__ d_c, float* __restrict__ y_c, int rows_c,
    const int8_t* __restrict__ xq, const float* __restrict__ xd, int K
) {
    const int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int8_t* qs;
    const __half* d;
    float* y;
    int r;
    if (idx < rows_a) {
        qs = qs_a; d = d_a; y = y_a; r = idx;
    } else if (idx < rows_a + rows_b) {
        qs = qs_b; d = d_b; y = y_b; r = idx - rows_a;
    } else {
        r = idx - rows_a - rows_b;
        if (r >= rows_c) return;
        qs = qs_c; d = d_c; y = y_c;
    }
    const int8_t* qr = qs + (size_t)r * K;
    const __half* dr = d + (size_t)r * (K >> 5);
    float acc = 0.0f;
    for (int i = lane * 16; i < K; i += 512) {
        const int4 w_raw = *(const int4*)(qr + i);
        const int4 x_raw = *(const int4*)(xq + i);
        int isum = 0;
        isum = __dp4a(w_raw.x, x_raw.x, isum);
        isum = __dp4a(w_raw.y, x_raw.y, isum);
        isum = __dp4a(w_raw.z, x_raw.z, isum);
        isum = __dp4a(w_raw.w, x_raw.w, isum);
        acc = fmaf(__half2float(dr[i >> 5]) * xd[i >> 5], (float)isum, acc);
    }
    const float s = warp_sum(acc);
    if (lane == 0) y[r] = s;
}

// grid (ceil(rows_a/16) + ceil(rows_b/16) + ceil(rows_c/16)), block 128
extern "C" __global__ void __launch_bounds__(128, 4) gemv_q8r_triple_mma_t8(
    const int8_t* __restrict__ qs_a, const __half* __restrict__ d_a, float* __restrict__ y_a, int rows_a,
    const int8_t* __restrict__ qs_b, const __half* __restrict__ d_b, float* __restrict__ y_b, int rows_b,
    const int8_t* __restrict__ qs_c, const __half* __restrict__ d_c, float* __restrict__ y_c, int rows_c,
    const int8_t* __restrict__ xq, const float* __restrict__ xd, int K, int T
) {
    __shared__ __align__(16) int8_t s_w[4][2][16][80];
    const int ta = (rows_a + 15) >> 4;
    const int tb = (rows_b + 15) >> 4;
    const int bx = blockIdx.x;
    if (bx < ta) {
        gemv_q8r_mma_tile16_t8(qs_a, d_a, xq, xd, y_a, s_w, bx * 16, rows_a, K, T, K, rows_a);
    } else if (bx < ta + tb) {
        gemv_q8r_mma_tile16_t8(qs_b, d_b, xq, xd, y_b, s_w, (bx - ta) * 16, rows_b, K, T, K, rows_b);
    } else {
        gemv_q8r_mma_tile16_t8(qs_c, d_c, xq, xd, y_c, s_w, (bx - ta - tb) * 16, rows_c, K, T, K, rows_c);
    }
}

// Fused Shared Expert Gate + Up + SwiGLU (single pass reading `xq` ONCE, kills `up` launch + `swiglu_f32`!)
// T=1: grid (ceil(inter / 4) = 128), block 128
extern "C" __global__ void __launch_bounds__(128) shared_gu_swiglu_q8_t1(
    const int8_t* __restrict__ qs_g, const __half* __restrict__ d_g,
    const int8_t* __restrict__ qs_u, const __half* __restrict__ d_u,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ h_out, int inter, int K
) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= inter) return;
    const int8_t* qg = qs_g + (size_t)r * K;
    const __half* dg = d_g + (size_t)r * (K >> 5);
    const int8_t* qu = qs_u + (size_t)r * K;
    const __half* du = d_u + (size_t)r * (K >> 5);
    float ag = 0.0f, au = 0.0f;
    for (int i = lane * 16; i < K; i += 512) {
        const int4 wg = *(const int4*)(qg + i);
        const int4 wu = *(const int4*)(qu + i);
        const int4 xr = *(const int4*)(xq + i);
        const int b = i >> 5;
        const float xsc = xd[b];
        int ig = 0, iu = 0;
        ig = __dp4a(wg.x, xr.x, ig); ig = __dp4a(wg.y, xr.y, ig);
        ig = __dp4a(wg.z, xr.z, ig); ig = __dp4a(wg.w, xr.w, ig);
        iu = __dp4a(wu.x, xr.x, iu); iu = __dp4a(wu.y, xr.y, iu);
        iu = __dp4a(wu.z, xr.z, iu); iu = __dp4a(wu.w, xr.w, iu);
        ag = fmaf(__half2float(dg[b]) * xsc, (float)ig, ag);
        au = fmaf(__half2float(du[b]) * xsc, (float)iu, au);
    }
    const float g = warp_sum(ag);
    const float u = warp_sum(au);
    if (lane == 0) h_out[r] = siluf(g) * u;
}

// Fused Shared Expert / DFlash2 Gate + Up + SwiGLU for T in 2..=8 using 8-warp double-buffered
// 128B full-cache-line `cp.async.cg` SM86 INT8 Tensor Cores (`mma.sync.m16n8k32`)!
// Alternates `gate` (stage 0) and `up` (stage 1) in `s_w[8][2][16][144]` (36 KB, reused as sh_g/sh_u!).
// grid (ceil(inter / 16)), block 256
extern "C" __global__ void __launch_bounds__(256, 1) shared_gu_swiglu_q8_mma_t8(
    const int8_t* __restrict__ qs_g, const __half* __restrict__ d_g,
    const int8_t* __restrict__ qs_u, const __half* __restrict__ d_u,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ h_out, int inter, int K, int T
) {
    __shared__ __align__(16) int8_t s_w[8][2][16][144]; // 36 KB (reused as sh_g + sh_u!)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int r0 = blockIdx.x * 16;
    const int r_lo = r0 + gid;
    const int r_hi = r_lo + 8;
    const int nb_k = K >> 5;
    const int n_quads = (nb_k + 3) >> 2;
    const int t0 = tig * 2, t1 = t0 + 1;
    const int8_t* xqt = (gid < T) ? (xq + (size_t)gid * K) : nullptr;

    const int ld_r0  = lane >> 3;       // 0..3
    const int ld_col = (lane & 7) * 16; // 0..112 (128B full cache line!)

    auto issue_quad = [&](const int8_t* qs, int q, int stage) {
        const int col = (q << 7) + ld_col;
        const bool in_k = col < K;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int row = it * 4 + ld_r0;
            const int rg = r0 + row;
            const bool vr = rg < inter;
            cp_async16_cg_z(&s_w[warp][stage][row][ld_col],
                            qs + (size_t)(vr ? rg : 0) * K + (in_k ? col : 0),
                            (vr && in_k) ? 16 : 0);
        }
        cp_async_commit();
    };

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    if (warp < n_quads) {
        issue_quad(qs_g, warp, 0);
        issue_quad(qs_u, warp, 1);
        for (int q = warp; q < n_quads; q += 8) {
            const int q_next = q + 8;
            const bool has_next = (q_next < n_quads);

            uint32_t xb0[4], xb1[4];
            float xs0[4], xs1[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int b = q * 4 + sub;
                if (b < nb_k) {
                    const int col0 = b << 5;
                    xb0[sub] = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + tig * 4)) : 0u;
                    xb1[sub] = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + 16 + tig * 4)) : 0u;
                    xs0[sub] = (t0 < T) ? __ldg(xd + (size_t)t0 * nb_k + b) : 0.0f;
                    xs1[sub] = (t1 < T) ? __ldg(xd + (size_t)t1 * nb_k + b) : 0.0f;
                }
            }

            // 1. Gate MMA from stage 0
            cp_async_wait<1>();
            __syncwarp();
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int b = q * 4 + sub;
                if (b >= nb_k) break;
                const int scol = sub << 5;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[warp][0][gid][scol + tig * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[warp][0][gid][scol + 16 + tig * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[warp][0][gid + 8][scol + tig * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[warp][0][gid + 8][scol + 16 + tig * 4]);
                int32_t c0, c1, c2, c3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(xb0[sub]), "r"(xb1[sub]),
                      "r"(0), "r"(0), "r"(0), "r"(0)
                );
                const float ws0 = (r_lo < inter) ? __half2float(__ldg(d_g + (size_t)r_lo * nb_k + b)) : 0.0f;
                const float ws1 = (r_hi < inter) ? __half2float(__ldg(d_g + (size_t)r_hi * nb_k + b)) : 0.0f;
                g0 = fmaf(ws0 * xs0[sub], (float)c0, g0);
                g1 = fmaf(ws0 * xs1[sub], (float)c1, g1);
                g2 = fmaf(ws1 * xs0[sub], (float)c2, g2);
                g3 = fmaf(ws1 * xs1[sub], (float)c3, g3);
            }
            if (has_next) {
                issue_quad(qs_g, q_next, 0);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();

            // 2. Up MMA from stage 1
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int b = q * 4 + sub;
                if (b >= nb_k) break;
                const int scol = sub << 5;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[warp][1][gid][scol + tig * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[warp][1][gid][scol + 16 + tig * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[warp][1][gid + 8][scol + tig * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[warp][1][gid + 8][scol + 16 + tig * 4]);
                int32_t c0, c1, c2, c3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(xb0[sub]), "r"(xb1[sub]),
                      "r"(0), "r"(0), "r"(0), "r"(0)
                );
                const float ws0 = (r_lo < inter) ? __half2float(__ldg(d_u + (size_t)r_lo * nb_k + b)) : 0.0f;
                const float ws1 = (r_hi < inter) ? __half2float(__ldg(d_u + (size_t)r_hi * nb_k + b)) : 0.0f;
                u0 = fmaf(ws0 * xs0[sub], (float)c0, u0);
                u1 = fmaf(ws0 * xs1[sub], (float)c1, u1);
                u2 = fmaf(ws1 * xs0[sub], (float)c2, u2);
                u3 = fmaf(ws1 * xs1[sub], (float)c3, u3);
            }
            if (has_next) {
                issue_quad(qs_u, q_next, 1);
            }
        }
    }
    __syncthreads(); // all warps done reading s_w -> reuse as sh_g + sh_u (8 KB total!)

    float (*sh_g)[16][8] = reinterpret_cast<float (*)[16][8]>(&s_w[0][0][0][0]);
    float (*sh_u)[16][8] = sh_g + 8;
    sh_g[warp][gid][t0] = g0; sh_g[warp][gid][t1] = g1;
    sh_g[warp][gid + 8][t0] = g2; sh_g[warp][gid + 8][t1] = g3;
    sh_u[warp][gid][t0] = u0; sh_u[warp][gid][t1] = u1;
    sh_u[warp][gid + 8][t0] = u2; sh_u[warp][gid + 8][t1] = u3;
    __syncthreads();

    if (tid < 128) {
        const int rl = tid >> 3; // 0..15
        const int t = tid & 7;   // 0..7
        const int r = r0 + rl;
        if (t < T && r < inter) {
            const float gs = sh_g[0][rl][t] + sh_g[1][rl][t] + sh_g[2][rl][t] + sh_g[3][rl][t]
                           + sh_g[4][rl][t] + sh_g[5][rl][t] + sh_g[6][rl][t] + sh_g[7][rl][t];
            const float us = sh_u[0][rl][t] + sh_u[1][rl][t] + sh_u[2][rl][t] + sh_u[3][rl][t]
                           + sh_u[4][rl][t] + sh_u[5][rl][t] + sh_u[6][rl][t] + sh_u[7][rl][t];
            h_out[(size_t)t * inter + r] = siluf(gs) * us;
        }
    }
}

// Fused Shared Expert Down from FP32 `h[T, 512]`: quantizes `h` into shared memory ONCE per block
// (eliminates `quantize_f32_to_q8` launch for `sh_h`!) and computes `down_proj [2048, 512]`!
// grid (D / 4 = 512) for T=1, block 128
extern "C" __global__ void __launch_bounds__(128) shared_down_q8_t1(
    const int8_t* __restrict__ qs, const __half* __restrict__ d,
    const float* __restrict__ h_f32, float* __restrict__ y_out, int D
) {
    __shared__ int8_t s_hq[512];
    __shared__ float s_hd[16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int b = iter * 4 + warp;
        const float v = h_f32[b * 32 + lane];
        const float amax = warp_max(fabsf(v));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? __fdividef(127.0f, amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * inv)));
        s_hq[b * 32 + lane] = (int8_t)q;
        if (lane == 0) s_hd[b] = sc;
    }
    __syncthreads();

    const int r = blockIdx.x * 4 + warp;
    if (r >= D) return;
    const int4 w_raw = *(const int4*)(qs + (size_t)r * 512 + lane * 16);
    const int4 x_raw = *(const int4*)(s_hq + lane * 16);
    int isum = 0;
    isum = __dp4a(w_raw.x, x_raw.x, isum);
    isum = __dp4a(w_raw.y, x_raw.y, isum);
    isum = __dp4a(w_raw.z, x_raw.z, isum);
    isum = __dp4a(w_raw.w, x_raw.w, isum);
    const int b = lane >> 1;
    const float s = warp_sum(__half2float(d[(size_t)r * 16 + b]) * s_hd[b] * (float)isum);
    if (lane == 0) y_out[r] = s;
}

// Fast Shared Expert Down for T in 2..=8 (`K == 512`): reads pre-quantized `hq/hd` (`quantize_f32_to_q8`
// once per layer, NOT 128x!) with ONE 16x128B full-cache-line `cp.async.cg` burst per warp + register
// prefetch of `hq/hd` -> 4 unrolled `m16n8k32` MMAs, 9 KB SMEM (6 CTAs/SM!), ZERO atomics!
// grid (D / 16 = 128), block 128
extern "C" __global__ void __launch_bounds__(128, 6) shared_down_q8_mma_t8(
    const int8_t* __restrict__ qs, const __half* __restrict__ d,
    const int8_t* __restrict__ hq, const float* __restrict__ hd,
    float* __restrict__ y_out, int D, int T
) {
    __shared__ __align__(16) int8_t s_w[4][16][144]; // 9 KB (reused as sh_red[4][16][8])
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int r0 = blockIdx.x * 16;

    const int ld_r0  = lane >> 3;       // 0..3
    const int ld_col = (lane & 7) * 16; // 0..112 (128B full cache line!)
    const int k_base = warp << 7;       // 0, 128, 256, 384
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int row = it * 4 + ld_r0;
        const int rg = r0 + row;
        cp_async16_cg_z(&s_w[warp][row][ld_col],
                        qs + (size_t)(rg < D ? rg : 0) * 512 + k_base + ld_col,
                        (rg < D) ? 16 : 0);
    }
    cp_async_commit();

    // Prefetch 4 blocks of pre-quantized hq/hd into registers while weights stream from DRAM!
    const int8_t* xqt = (gid < T) ? (hq + (size_t)gid * 512 + k_base) : nullptr;
    const int t0 = tig * 2;
    const int t1 = t0 + 1;
    const int b0 = warp * 4;
    uint32_t xb0[4], xb1[4];
    float xs0[4], xs1[4];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int scol = sub << 5;
        xb0[sub] = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + scol + tig * 4)) : 0u;
        xb1[sub] = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + scol + 16 + tig * 4)) : 0u;
        xs0[sub] = (t0 < T) ? __ldg(hd + (size_t)t0 * 16 + b0 + sub) : 0.0f;
        xs1[sub] = (t1 < T) ? __ldg(hd + (size_t)t1 * 16 + b0 + sub) : 0.0f;
    }
    cp_async_wait<0>();
    __syncwarp();

    const int r_lo = r0 + gid;
    const int r_hi = r_lo + 8;
    const bool valid_lo = (r_lo < D);
    const bool valid_hi = (r_hi < D);
    const __half* dr0 = valid_lo ? (d + (size_t)r_lo * 16 + b0) : nullptr;
    const __half* dr1 = valid_hi ? (d + (size_t)r_hi * 16 + b0) : nullptr;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int scol = sub << 5;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[warp][gid][scol + tig * 4]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[warp][gid][scol + 16 + tig * 4]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[warp][gid + 8][scol + tig * 4]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[warp][gid + 8][scol + 16 + tig * 4]);
        int32_t c0, c1, c2, c3;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
            : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(xb0[sub]), "r"(xb1[sub]),
              "r"(0), "r"(0), "r"(0), "r"(0)
        );
        const float ws0 = valid_lo ? __half2float(__ldg(dr0 + sub)) : 0.0f;
        const float ws1 = valid_hi ? __half2float(__ldg(dr1 + sub)) : 0.0f;
        f0 = fmaf(ws0 * xs0[sub], (float)c0, f0);
        f1 = fmaf(ws0 * xs1[sub], (float)c1, f1);
        f2 = fmaf(ws1 * xs0[sub], (float)c2, f2);
        f3 = fmaf(ws1 * xs1[sub], (float)c3, f3);
    }
    __syncthreads();

    float (*sh)[16][8] = reinterpret_cast<float (*)[16][8]>(&s_w[0][0][0]);
    sh[warp][gid][t0]     = f0;
    sh[warp][gid][t1]     = f1;
    sh[warp][gid + 8][t0] = f2;
    sh[warp][gid + 8][t1] = f3;
    __syncthreads();

    const int rl = tid >> 3;
    const int t = tid & 7;
    const int r_out = r0 + rl;
    if (t < T && r_out < D) {
        y_out[(size_t)t * D + r_out] = sh[0][rl][t] + sh[1][rl][t] + sh[2][rl][t] + sh[3][rl][t];
    }
}

// Fused GDN `in_proj_a [32, 2048]` + `in_proj_b [32, 2048]` in 1 launch (64 blocks = 1 row/block!)
// with Strata-style unrolled K=2048 `__ldg` BF16 bit-shift decode (ZERO extra kernel launch, 8x SM occupancy!).
// grid (rows_a + rows_b = 64), block 32
template <int MT>
__device__ __forceinline__ void gemv_bf16_dual_k2048_impl(
    const uint16_t* __restrict__ wa, float* __restrict__ ya, int rows_a,
    const uint16_t* __restrict__ wb, float* __restrict__ yb, int rows_b,
    const float* __restrict__ x, int T
) {
    const int bx = blockIdx.x;
    const int lane = threadIdx.x;
    const bool is_b = (bx >= rows_a);
    const int r = is_b ? (bx - rows_a) : bx;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_b ? wb : wa) + (size_t)r * 2048);
    float* y = is_b ? yb : ya;
    const int ldy = is_b ? rows_b : rows_a;

    float acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.0f;

#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
        const int j = lane + 32 * jj;
        const uint4 wv = __ldg(w4 + j);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < T) {
                const float* xt = x + (size_t)t * 2048 + j * 8;
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xt));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + 4));
                float a = acc[t];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[t] = a;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < T) {
            float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t)t * ldy + r] = s;
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) gemv_bf16_dual_k2048(
    const uint16_t* __restrict__ wa, float* __restrict__ ya, int rows_a,
    const uint16_t* __restrict__ wb, float* __restrict__ yb, int rows_b,
    const float* __restrict__ x, int T
) {
    if (T == 1)      gemv_bf16_dual_k2048_impl<1>(wa, ya, rows_a, wb, yb, rows_b, x, 1);
    else if (T <= 8) gemv_bf16_dual_k2048_impl<8>(wa, ya, rows_a, wb, yb, rows_b, x, T);
    else             gemv_bf16_dual_k2048_impl<16>(wa, ya, rows_a, wb, yb, rows_b, x, T);
}

// Fused Router (`[256, 2048]` BF16) + Shared Expert Gate Scalar (`[1, 2048]` BF16) — Strata LFUSE trick!
// grid (ceil((rows_a + 1) / 4) = 65), block 128
template <int MT>
__device__ __forceinline__ void gemv_bf16_aux1_k2048_impl(
    const uint16_t* __restrict__ wa, float* __restrict__ ya, int rows_a,
    const uint16_t* __restrict__ w_aux, float* __restrict__ y_aux,
    const float* __restrict__ x, int T
) {
    const int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (idx > rows_a) return;
    const bool is_aux = (idx == rows_a);
    const uint4* w4 = reinterpret_cast<const uint4*>(is_aux ? w_aux : (wa + (size_t)idx * 2048));

    float acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.0f;

#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
        const int j = lane + 32 * jj;
        const uint4 wv = __ldg(w4 + j);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < T) {
                const float* xt = x + (size_t)t * 2048 + j * 8;
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xt));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + 4));
                float a = acc[t];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[t] = a;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < T) {
            float s = warp_sum(acc[t]);
            if (lane == 0) {
                if (is_aux) y_aux[t] = s;
                else        ya[(size_t)t * rows_a + idx] = s;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) gemv_bf16_aux1_k2048(
    const uint16_t* __restrict__ wa, float* __restrict__ ya, int rows_a,
    const uint16_t* __restrict__ w_aux, float* __restrict__ y_aux,
    const float* __restrict__ x, int T
) {
    if (T == 1)      gemv_bf16_aux1_k2048_impl<1>(wa, ya, rows_a, w_aux, y_aux, x, 1);
    else if (T <= 8) gemv_bf16_aux1_k2048_impl<8>(wa, ya, rows_a, w_aux, y_aux, x, T);
    else             gemv_bf16_aux1_k2048_impl<16>(wa, ya, rows_a, w_aux, y_aux, x, T);
}

// ============================================================================
// SM86 BF16 Tensor Core (`mma.sync.m16n8k16`) GEMV for T in 2..=8!
// 128B full-cache-line double-buffered `cp.async.cg` + zero-bank-conflict `ldmatrix.x4`
// plus zero-atomic Split-K variants for small-M projections (router+gate, GDN a+b)!
// ============================================================================
__device__ __forceinline__ void gemv_bf16_mma_tile16_t8(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out,
    uint16_t (&s_w)[4][2][16][40], // 10 KB (80B stride -> 0 bank conflicts, 4 CTAs/SM!, reused as sh_red!)
    int r0,
    int rows,
    int K,
    int T,
    int ldx,
    int ldy
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int k_chunks = K >> 5; // 32 BF16 per chunk

    const int ld_row0 = lane >> 2;
    const int ld_col  = (lane & 3) * 8;
    const int m_row   = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int m_col   = 8 * (lane >> 4);
    const int rg0 = r0 + ld_row0;
    const int rg1 = rg0 + 8;
    const float* x_row = (gid < T) ? (x_f32 + (size_t)gid * ldx) : nullptr;

    auto issue_chunk = [&](int kc, int stage) {
        const int k0 = kc << 5;
        cp_async16_cg_z(&s_w[warp][stage][ld_row0][ld_col],
                        w_bf16 + (size_t)(rg0 < rows ? rg0 : 0) * K + k0 + ld_col,
                        (rg0 < rows) ? 16 : 0);
        cp_async16_cg_z(&s_w[warp][stage][ld_row0 + 8][ld_col],
                        w_bf16 + (size_t)(rg1 < rows ? rg1 : 0) * K + k0 + ld_col,
                        (rg1 < rows) ? 16 : 0);
        cp_async_commit();
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (warp < k_chunks) {
        issue_chunk(warp, 0);
        int step = 0;
        for (int kc = warp; kc < k_chunks; kc += 4, ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            const int kc_next = kc + 4;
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
                const float2 f0 = __ldg(reinterpret_cast<const float2*>(x_row + k0 + tig * 2));
                const float2 f1 = __ldg(reinterpret_cast<const float2*>(x_row + k0 + 8 + tig * 2));
                const float2 f2 = __ldg(reinterpret_cast<const float2*>(x_row + k0 + 16 + tig * 2));
                const float2 f3 = __ldg(reinterpret_cast<const float2*>(x_row + k0 + 24 + tig * 2));
                const __nv_bfloat162 h0 = __float22bfloat162_rn(f0);
                const __nv_bfloat162 h1 = __float22bfloat162_rn(f1);
                const __nv_bfloat162 h2 = __float22bfloat162_rn(f2);
                const __nv_bfloat162 h3 = __float22bfloat162_rn(f3);
                b0 = *reinterpret_cast<const uint32_t*>(&h0);
                b1 = *reinterpret_cast<const uint32_t*>(&h1);
                b2 = *reinterpret_cast<const uint32_t*>(&h2);
                b3 = *reinterpret_cast<const uint32_t*>(&h3);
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
    __syncthreads();

    float (*sh_red)[16][8] = reinterpret_cast<float (*)[16][8]>(&s_w[0][0][0][0]);
    sh_red[warp][gid][tig * 2]         = d0;
    sh_red[warp][gid][tig * 2 + 1]     = d1;
    sh_red[warp][gid + 8][tig * 2]     = d2;
    sh_red[warp][gid + 8][tig * 2 + 1] = d3;
    __syncthreads();

    const int rl = tid >> 3;
    const int t = tid & 7;
    const int r = r0 + rl;
    if (t < T && r < rows) {
        y_out[(size_t)t * ldy + r] = sh_red[0][rl][t] + sh_red[1][rl][t] + sh_red[2][rl][t] + sh_red[3][rl][t];
    }
}

// Split-K helper for small-M BF16 Tensor Core GEMV (`K % 64 == 0`, zero atomics!):
// Each CTA `(tile_m, split_blk)` accumulates its strided 64-BF16 (128B full-cache-line) slices and
// writes directly into `y_out[(split_blk * T + t) * ldy + r]` for the consumer kernel to sum!
__device__ __forceinline__ void gemv_bf16_mma_tile16_splitk_t8(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out,
    uint16_t (&s_w)[4][16][72], // 9 KB (reused as sh_red)
    int r0,
    int rows,
    int K,
    int T,
    int ldx,
    int ldy,
    int split_blk,
    int k_splits
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int k_chunks64 = K >> 6;
    const int stride = k_splits * 4;

    const int ld_r0  = lane >> 3;
    const int ld_col = (lane & 7) * 8;
    const int m_row  = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int m_col  = 8 * (lane >> 4);
    const float* x_row = (gid < T) ? (x_f32 + (size_t)gid * ldx) : nullptr;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int kc = split_blk * 4 + warp; kc < k_chunks64; kc += stride) {
        const int col = (kc << 6) + ld_col;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int row = it * 4 + ld_r0;
            const int rg = r0 + row;
            const bool vr = rg < rows;
            cp_async16_cg_z(&s_w[warp][row][ld_col],
                            w_bf16 + (size_t)(vr ? rg : 0) * K + col,
                            vr ? 16 : 0);
        }
        cp_async_commit();

        // Prefetch 64 BF16 activations (4 sub-tiles x 2 bfloat162) into registers while weights fly!
        const int k_base = kc << 6;
        uint32_t xb0[4], xb1[4];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k0 = k_base + (sub << 4);
            if (x_row) {
                const __nv_bfloat162 h0 = __float22bfloat162_rn(__ldg(reinterpret_cast<const float2*>(x_row + k0 + tig * 2)));
                const __nv_bfloat162 h1 = __float22bfloat162_rn(__ldg(reinterpret_cast<const float2*>(x_row + k0 + 8 + tig * 2)));
                xb0[sub] = *reinterpret_cast<const uint32_t*>(&h0);
                xb1[sub] = *reinterpret_cast<const uint32_t*>(&h1);
            } else {
                xb0[sub] = 0u;
                xb1[sub] = 0u;
            }
        }
        cp_async_wait<0>();
        __syncwarp();

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            uint32_t a[4];
            ldmatrix_x4(a, &s_w[warp][m_row][(sub << 4) + m_col]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(xb0[sub]), "r"(xb1[sub])
            );
        }
    }
    __syncthreads();

    float (*sh_red)[16][8] = reinterpret_cast<float (*)[16][8]>(&s_w[0][0][0]);
    sh_red[warp][gid][tig * 2]         = d0;
    sh_red[warp][gid][tig * 2 + 1]     = d1;
    sh_red[warp][gid + 8][tig * 2]     = d2;
    sh_red[warp][gid + 8][tig * 2 + 1] = d3;
    __syncthreads();

    const int rl = tid >> 3;
    const int t = tid & 7;
    const int r = r0 + rl;
    if (t < T && r < rows) {
        y_out[(size_t)(split_blk * T + t) * ldy + r] =
            sh_red[0][rl][t] + sh_red[1][rl][t] + sh_red[2][rl][t] + sh_red[3][rl][t];
    }
}

// General BF16 Tensor Core GEMV for T in 2..=8 (K % 32 == 0):
// grid (ceil(rows / 16)), block 128
extern "C" __global__ void __launch_bounds__(128, 4) gemv_bf16_mma_t8(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int K,
    int T,
    int ldx,
    int ldy
) {
    __shared__ __align__(16) uint16_t s_w[4][2][16][40];
    gemv_bf16_mma_tile16_t8(w_bf16, x, y, s_w, blockIdx.x * 16, rows, K, T, ldx, ldy);
}

// 8-warp (256-thread) double-buffered 128B full-cache-line `cp.async.cg` BF16 Tensor Core GEMV for
// small-N (`rows <= 1024`, `grid <= 64 <= 82 SMs`, `K % 64 == 0`, `T in 2..=8`) with ZERO atomics!
// Doubles HBM parallelism on under-occupied small-N projections (`df2.*_conv_proj`, `qsa.wq_b/wk`, `df2.hidden_proj`).
// grid (ceil(rows / 16)), block 256
extern "C" __global__ void __launch_bounds__(256, 1) gemv_bf16_mma_w8_t8(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int K,
    int T,
    int ldx,
    int ldy
) {
    __shared__ __align__(16) uint16_t s_w[8][2][16][72]; // 36 KB (reused as sh_red[8][16][8])
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2;   // 0..7
    const int tig = lane & 3;    // 0..3
    const int r0 = blockIdx.x * 16;
    const int k_chunks64 = K >> 6; // 64 BF16 = 128B per chunk

    const int ld_row0 = lane >> 3;      // 0..3 (8 threads per row x 16B = 128B!)
    const int ld_col  = (lane & 7) * 8; // 0, 8, ..., 56 BF16
    const int m_row = lane & 15;
    const int m_col = (lane >> 4) * 8;

    const float* x_row = (gid < T) ? (x + (size_t)gid * ldx) : nullptr;
    const bool vr0 = (r0 + ld_row0) < rows;
    const bool vr1 = (r0 + ld_row0 + 4) < rows;
    const bool vr2 = (r0 + ld_row0 + 8) < rows;
    const bool vr3 = (r0 + ld_row0 + 12) < rows;
    const uint16_t* gw0 = vr0 ? (w_bf16 + (size_t)(r0 + ld_row0) * K) : w_bf16;
    const uint16_t* gw1 = vr1 ? (w_bf16 + (size_t)(r0 + ld_row0 + 4) * K) : w_bf16;
    const uint16_t* gw2 = vr2 ? (w_bf16 + (size_t)(r0 + ld_row0 + 8) * K) : w_bf16;
    const uint16_t* gw3 = vr3 ? (w_bf16 + (size_t)(r0 + ld_row0 + 12) * K) : w_bf16;

    auto issue64 = [&](int kc, int stage) {
        const int k0 = kc << 6;
        cp_async16_cg_z(&s_w[warp][stage][ld_row0][ld_col],      gw0 + k0 + ld_col, vr0 ? 16 : 0);
        cp_async16_cg_z(&s_w[warp][stage][ld_row0 + 4][ld_col],  gw1 + k0 + ld_col, vr1 ? 16 : 0);
        cp_async16_cg_z(&s_w[warp][stage][ld_row0 + 8][ld_col],  gw2 + k0 + ld_col, vr2 ? 16 : 0);
        cp_async16_cg_z(&s_w[warp][stage][ld_row0 + 12][ld_col], gw3 + k0 + ld_col, vr3 ? 16 : 0);
        cp_async_commit();
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (warp < k_chunks64) {
        issue64(warp, 0);
        int step = 0;
        for (int kc = warp; kc < k_chunks64; kc += 8, ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            const int kc_next = kc + 8;
            if (kc_next < k_chunks64) {
                issue64(kc_next, nxt);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();

            const int k0 = kc << 6;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int kb = k0 + (sub << 4);
                uint32_t a[4];
                uint32_t b0 = 0u, b1 = 0u;
                if (x_row) {
                    const float2 f0 = __ldg(reinterpret_cast<const float2*>(x_row + kb + tig * 2));
                    const float2 f1 = __ldg(reinterpret_cast<const float2*>(x_row + kb + 8 + tig * 2));
                    const __nv_bfloat162 h0 = __float22bfloat162_rn(f0);
                    const __nv_bfloat162 h1 = __float22bfloat162_rn(f1);
                    b0 = *reinterpret_cast<const uint32_t*>(&h0);
                    b1 = *reinterpret_cast<const uint32_t*>(&h1);
                }
                ldmatrix_x4(a, &s_w[warp][cur][m_row][(sub << 4) + m_col]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
                );
            }
        }
    }
    __syncthreads();

    float (*sh_red)[16][8] = reinterpret_cast<float (*)[16][8]>(&s_w[0][0][0][0]);
    sh_red[warp][gid][tig * 2]         = d0;
    sh_red[warp][gid][tig * 2 + 1]     = d1;
    sh_red[warp][gid + 8][tig * 2]     = d2;
    sh_red[warp][gid + 8][tig * 2 + 1] = d3;
    __syncthreads();

    if (tid < 128) {
        const int rl = tid >> 3;
        const int t = tid & 7;
        const int r = r0 + rl;
        if (t < T && r < rows) {
            y[(size_t)t * ldy + r] = sh_red[0][rl][t] + sh_red[1][rl][t]
                                   + sh_red[2][rl][t] + sh_red[3][rl][t]
                                   + sh_red[4][rl][t] + sh_red[5][rl][t]
                                   + sh_red[6][rl][t] + sh_red[7][rl][t];
        }
    }
}

// Fused GDN `in_proj_a [32, 2048]` + `in_proj_b [32, 2048]` Split-K BF16 Tensor Core GEMV for T in 2..=8!
// grid (ceil(rows_a / 16) + ceil(rows_b / 16), k_splits), block 128 (`k_splits = 8` -> 32 CTAs, 0 atomics!)
extern "C" __global__ void __launch_bounds__(128, 4) gemv_bf16_dual_mma_t8(
    const uint16_t* __restrict__ wa, float* __restrict__ ya, int rows_a,
    const uint16_t* __restrict__ wb, float* __restrict__ yb, int rows_b,
    const float* __restrict__ x, int K, int T
) {
    __shared__ __align__(16) uint16_t s_w[4][16][72];
    const int ta = (rows_a + 15) >> 4;
    if ((int)blockIdx.x < ta) {
        gemv_bf16_mma_tile16_splitk_t8(wa, x, ya, s_w, blockIdx.x * 16, rows_a, K, T, K, rows_a, blockIdx.y, gridDim.y);
    } else {
        gemv_bf16_mma_tile16_splitk_t8(wb, x, yb, s_w, (blockIdx.x - ta) * 16, rows_b, K, T, K, rows_b, blockIdx.y, gridDim.y);
    }
}

// Fused Router (`[256, 2048]` BF16) + Shared Gate Scalar (`[1, 2048]` BF16) Split-K BF16 Tensor Core GEMV!
// grid (ceil(rows_a / 16) + 1 = 17, k_splits = 4 -> 68 CTAs!), block 128 (0 atomics!)
extern "C" __global__ void __launch_bounds__(128, 4) gemv_bf16_aux1_mma_t8(
    const uint16_t* __restrict__ wa, float* __restrict__ ya, int rows_a,
    const uint16_t* __restrict__ w_aux, float* __restrict__ y_aux,
    const float* __restrict__ x, int K, int T
) {
    const int ta = (rows_a + 15) >> 4;
    if ((int)blockIdx.x < ta) {
        __shared__ __align__(16) uint16_t s_w[4][16][72];
        gemv_bf16_mma_tile16_splitk_t8(wa, x, ya, s_w, blockIdx.x * 16, rows_a, K, T, K, rows_a, blockIdx.y, gridDim.y);
        return;
    }
    // Single auxiliary row `w_aux[1, K]` split across `gridDim.y` CTAs (for K=2048, gridDim.y=4 -> 512 BF16/CTA!)
    __shared__ float sh_aux[4][8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_aux);
    const int n8 = K >> 3;
    const int split_blk = blockIdx.y;
    const int k_splits = gridDim.y;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = split_blk * 128 + tid; j < n8; j += k_splits * 128) {
        const uint4 wv = __ldg(w4 + j);
        const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 wf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 wf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < T) {
                const float* xt = x + (size_t)t * K + j * 8;
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xt));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + 4));
                float a = acc[t];
                a = fmaf(wf0.x, xa.x, a); a = fmaf(wf0.y, xa.y, a);
                a = fmaf(wf1.x, xa.z, a); a = fmaf(wf1.y, xa.w, a);
                a = fmaf(wf2.x, xb.x, a); a = fmaf(wf2.y, xb.y, a);
                a = fmaf(wf3.x, xb.z, a); a = fmaf(wf3.y, xb.w, a);
                acc[t] = a;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < T) {
            const float ws = warp_sum(acc[t]);
            if (lane == 0) sh_aux[warp][t] = ws;
        }
    }
    __syncthreads();
    if (tid < T) {
        y_aux[split_blk * T + tid] = sh_aux[0][tid] + sh_aux[1][tid] + sh_aux[2][tid] + sh_aux[3][tid];
    }
}

// SM86 INT8 Tensor Core (`mma.sync.m16n8k32`) Vocab-Truncated Draft Head (40K vocab, T in 2..=8)
// with 4-warp double-buffered 128-bit `cp.async.cg` + FUSED per-CTA argmax!
// Eliminates writing/reading 1.12 MB of draft logits AND kills `sampler_argmax_p1`!
// Writes `[T, gridDim.x]` partial max values & GLOBAL token IDs directly for `sampler_argmax_p2`.
// grid (128), block 128
extern "C" __global__ void __launch_bounds__(128, 4) gemv_q8r_subset_mma_argmax_t8(
    const int8_t* __restrict__ qs,
    const __half* __restrict__ d,
    const int* __restrict__ row_ids,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ part_v, // [T, gridDim.x]
    int* __restrict__ part_i,   // [T, gridDim.x] (global token IDs!)
    int n_sub,
    int K,
    int T
) {
    __shared__ __align__(16) int8_t s_w[4][2][16][80]; // 10 KB
    __shared__ float sh_red[4][16][8];                 // 2 KB
    __shared__ int s_rids[16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;   // 0..3
    const int nb_k = K >> 5;
    const int n_pairs = (nb_k + 1) >> 1;
    const int t0 = tig * 2;
    const int t1 = t0 + 1;
    const int8_t* xqt = (gid < T) ? (xq + (size_t)gid * K) : nullptr;
    const int ld_row0 = lane >> 2;
    const int ld_col  = (lane & 3) * 16;

    // Each thread `tid` tracks running best for `(rl = tid >> 3, t = tid & 7)` across tiles!
    const int my_rl = tid >> 3; // 0..15
    const int my_t  = tid & 7;  // 0..7
    float best_v = -3.402823466e+38f;
    int best_id = 0;

    for (int idx0 = (int)blockIdx.x * 16; idx0 < n_sub; idx0 += (int)gridDim.x * 16) {
        if (tid < 16) {
            const int ii = idx0 + tid;
            s_rids[tid] = (ii < n_sub) ? row_ids[ii] : -1;
        }
        __syncthreads();

        const int r_ld0 = s_rids[ld_row0];
        const int r_ld1 = s_rids[ld_row0 + 8];
        const int8_t* g_ld0 = (r_ld0 >= 0) ? (qs + (size_t)r_ld0 * K) : qs;
        const int8_t* g_ld1 = (r_ld1 >= 0) ? (qs + (size_t)r_ld1 * K) : qs;
        const int r_lo = s_rids[gid];
        const int r_hi = s_rids[gid + 8];
        const __half* d_lo = (r_lo >= 0) ? (d + (size_t)r_lo * nb_k) : nullptr;
        const __half* d_hi = (r_hi >= 0) ? (d + (size_t)r_hi * nb_k) : nullptr;

        auto issue_pair = [&](int p, int stage) {
            const int col0 = p << 6;
            const bool in_k = (col0 + ld_col) < K;
            cp_async16_cg_z(&s_w[warp][stage][ld_row0][ld_col], g_ld0 + (in_k ? (col0 + ld_col) : 0),
                            (r_ld0 >= 0 && in_k) ? 16 : 0);
            cp_async16_cg_z(&s_w[warp][stage][ld_row0 + 8][ld_col], g_ld1 + (in_k ? (col0 + ld_col) : 0),
                            (r_ld1 >= 0 && in_k) ? 16 : 0);
            cp_async_commit();
        };

        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        if (warp < n_pairs) {
            issue_pair(warp, 0);
            int step = 0;
            for (int p = warp; p < n_pairs; p += 4, ++step) {
                const int cur = step & 1;
                const int nxt = cur ^ 1;
                const int p_next = p + 4;
                if (p_next < n_pairs) {
                    issue_pair(p_next, nxt);
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncwarp();
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int b = p * 2 + sub;
                    if (b >= nb_k) break;
                    const int col0 = b << 5;
                    const int scol = sub << 5;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid][scol + tig * 4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid][scol + 16 + tig * 4]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid + 8][scol + tig * 4]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid + 8][scol + 16 + tig * 4]);
                    const uint32_t b0 = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + tig * 4)) : 0u;
                    const uint32_t b1 = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + 16 + tig * 4)) : 0u;

                    int32_t c0, c1, c2, c3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                          "r"(0), "r"(0), "r"(0), "r"(0)
                    );

                    const float xs0 = (t0 < T) ? __ldg(xd + (size_t)t0 * nb_k + b) : 0.0f;
                    const float xs1 = (t1 < T) ? __ldg(xd + (size_t)t1 * nb_k + b) : 0.0f;
                    const float ws0 = d_lo ? __half2float(__ldg(d_lo + b)) : 0.0f;
                    const float ws1 = d_hi ? __half2float(__ldg(d_hi + b)) : 0.0f;
                    f0 = fmaf(ws0 * xs0, (float)c0, f0);
                    f1 = fmaf(ws0 * xs1, (float)c1, f1);
                    f2 = fmaf(ws1 * xs0, (float)c2, f2);
                    f3 = fmaf(ws1 * xs1, (float)c3, f3);
                }
            }
        }

        sh_red[warp][gid][t0]     = f0;
        sh_red[warp][gid][t1]     = f1;
        sh_red[warp][gid + 8][t0] = f2;
        sh_red[warp][gid + 8][t1] = f3;
        __syncthreads();

        const int my_rid = s_rids[my_rl];
        if (my_t < T && my_rid >= 0) {
            const float val = sh_red[0][my_rl][my_t] + sh_red[1][my_rl][my_t]
                            + sh_red[2][my_rl][my_t] + sh_red[3][my_rl][my_t];
            if (val > best_v || (val == best_v && my_rid < best_id)) {
                best_v = val;
                best_id = my_rid;
            }
        }
        __syncthreads();
    }

    // Reduce 16 `my_rl` lanes per token `my_t` into 1 CTA max per token!
    __shared__ float sb_v[16][8];
    __shared__ int sb_i[16][8];
    sb_v[my_rl][my_t] = best_v;
    sb_i[my_rl][my_t] = best_id;
    __syncthreads();

    if (tid < T) {
        float bv = sb_v[0][tid];
        int bi = sb_i[0][tid];
#pragma unroll
        for (int rl = 1; rl < 16; ++rl) {
            const float ov = sb_v[rl][tid];
            const int oi = sb_i[rl][tid];
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        part_v[(size_t)tid * gridDim.x + blockIdx.x] = bv;
        part_i[(size_t)tid * gridDim.x + blockIdx.x] = bi;
    }
}

// Legacy non-argmax subset MMA (4-warp cp.async.cg upgrade)
// grid (ceil(n_sub / 16)), block 128
extern "C" __global__ void __launch_bounds__(128, 4) gemv_q8r_subset_mma_t8(
    const int8_t* __restrict__ qs,
    const __half* __restrict__ d,
    const int* __restrict__ row_ids,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ y,
    int n_sub,
    int K,
    int T
) {
    __shared__ __align__(16) int8_t s_w[4][2][16][80];
    __shared__ float sh_red[4][16][8];
    __shared__ int s_rids[16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int idx0 = blockIdx.x * 16;
    if (tid < 16) {
        const int ii = idx0 + tid;
        s_rids[tid] = (ii < n_sub) ? row_ids[ii] : -1;
    }
    __syncthreads();

    const int nb_k = K >> 5;
    const int n_pairs = (nb_k + 1) >> 1;
    const int t0 = tig * 2;
    const int t1 = t0 + 1;
    const int8_t* xqt = (gid < T) ? (xq + (size_t)gid * K) : nullptr;
    const int ld_row0 = lane >> 2;
    const int ld_col  = (lane & 3) * 16;
    const int r_ld0 = s_rids[ld_row0];
    const int r_ld1 = s_rids[ld_row0 + 8];
    const int8_t* g_ld0 = (r_ld0 >= 0) ? (qs + (size_t)r_ld0 * K) : qs;
    const int8_t* g_ld1 = (r_ld1 >= 0) ? (qs + (size_t)r_ld1 * K) : qs;
    const int r_lo = s_rids[gid];
    const int r_hi = s_rids[gid + 8];
    const __half* d_lo = (r_lo >= 0) ? (d + (size_t)r_lo * nb_k) : nullptr;
    const __half* d_hi = (r_hi >= 0) ? (d + (size_t)r_hi * nb_k) : nullptr;

    auto issue_pair = [&](int p, int stage) {
        const int col0 = p << 6;
        const bool in_k = (col0 + ld_col) < K;
        cp_async16_cg_z(&s_w[warp][stage][ld_row0][ld_col], g_ld0 + (in_k ? (col0 + ld_col) : 0),
                        (r_ld0 >= 0 && in_k) ? 16 : 0);
        cp_async16_cg_z(&s_w[warp][stage][ld_row0 + 8][ld_col], g_ld1 + (in_k ? (col0 + ld_col) : 0),
                        (r_ld1 >= 0 && in_k) ? 16 : 0);
        cp_async_commit();
    };

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    if (warp < n_pairs) {
        issue_pair(warp, 0);
        int step = 0;
        for (int p = warp; p < n_pairs; p += 4, ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            const int p_next = p + 4;
            if (p_next < n_pairs) {
                issue_pair(p_next, nxt);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int b = p * 2 + sub;
                if (b >= nb_k) break;
                const int col0 = b << 5;
                const int scol = sub << 5;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid][scol + tig * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid][scol + 16 + tig * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid + 8][scol + tig * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid + 8][scol + 16 + tig * 4]);
                const uint32_t b0 = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + tig * 4)) : 0u;
                const uint32_t b1 = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + 16 + tig * 4)) : 0u;

                int32_t c0, c1, c2, c3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(0), "r"(0), "r"(0), "r"(0)
                );

                const float xs0 = (t0 < T) ? __ldg(xd + (size_t)t0 * nb_k + b) : 0.0f;
                const float xs1 = (t1 < T) ? __ldg(xd + (size_t)t1 * nb_k + b) : 0.0f;
                const float ws0 = d_lo ? __half2float(__ldg(d_lo + b)) : 0.0f;
                const float ws1 = d_hi ? __half2float(__ldg(d_hi + b)) : 0.0f;
                f0 = fmaf(ws0 * xs0, (float)c0, f0);
                f1 = fmaf(ws0 * xs1, (float)c1, f1);
                f2 = fmaf(ws1 * xs0, (float)c2, f2);
                f3 = fmaf(ws1 * xs1, (float)c3, f3);
            }
        }
    }

    sh_red[warp][gid][t0]     = f0;
    sh_red[warp][gid][t1]     = f1;
    sh_red[warp][gid + 8][t0] = f2;
    sh_red[warp][gid + 8][t1] = f3;
    __syncthreads();

    const int rl = tid >> 3;
    const int t = tid & 7;
    const int ii = idx0 + rl;
    if (t < T && ii < n_sub) {
        y[(size_t)t * n_sub + ii] = sh_red[0][rl][t] + sh_red[1][rl][t] + sh_red[2][rl][t] + sh_red[3][rl][t];
    }
}

// High-bandwidth 100%-coalesced `int4` `__dp4a` Shared Expert Gate+Up+SwiGLU for T in 2..=8!
// Launches `inter / 4 = 128` CTAs (vs 32 CTAs in MMA) with 512B/warp coalesced loads (~5 us vs 18 us!).
// grid (ceil(inter / 4)), block 128
extern "C" __global__ void __launch_bounds__(128) shared_gu_swiglu_q8_t8(
    const int8_t* __restrict__ qs_g, const __half* __restrict__ d_g,
    const int8_t* __restrict__ qs_u, const __half* __restrict__ d_u,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ h_out, int inter, int K, int T
) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= inter) return;
    const int nb_k = K >> 5;
    const int8_t* qg = qs_g + (size_t)r * K;
    const __half* dg = d_g + (size_t)r * nb_k;
    const int8_t* qu = qs_u + (size_t)r * K;
    const __half* du = d_u + (size_t)r * nb_k;

    float ag[8], au[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (int i = lane * 16; i < K; i += 512) {
        const int4 wg = __ldg(reinterpret_cast<const int4*>(qg + i));
        const int4 wu = __ldg(reinterpret_cast<const int4*>(qu + i));
        const int b = i >> 5;
        const float wdg = __half2float(__ldg(dg + b));
        const float wdu = __half2float(__ldg(du + b));
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < T) {
                const int4 xr = __ldg(reinterpret_cast<const int4*>(xq + (size_t)t * K + i));
                const float xsc = __ldg(xd + (size_t)t * nb_k + b);
                int ig = 0, iu = 0;
                ig = __dp4a(wg.x, xr.x, ig); ig = __dp4a(wg.y, xr.y, ig);
                ig = __dp4a(wg.z, xr.z, ig); ig = __dp4a(wg.w, xr.w, ig);
                iu = __dp4a(wu.x, xr.x, iu); iu = __dp4a(wu.y, xr.y, iu);
                iu = __dp4a(wu.z, xr.z, iu); iu = __dp4a(wu.w, xr.w, iu);
                ag[t] = fmaf(wdg * xsc, (float)ig, ag[t]);
                au[t] = fmaf(wdu * xsc, (float)iu, au[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < T) {
            const float g = warp_sum(ag[t]);
            const float u = warp_sum(au[t]);
            if (lane == 0) h_out[(size_t)t * inter + r] = siluf(g) * u;
        }
    }
}

// ============================================================================
// SM86 INT8xINT4 Tensor Core W4 (`INT4_G128` symmetric signed `q - 8`) GEMMs
// for DFlash2 (`T in 2..=8`): 2x less weight HBM traffic than Q8_0 with full
// `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` Tensor Core throughput!
// ============================================================================

// Unpack 2 packed INT4 bytes `u = (q0 | q1<<4) | ((q2 | q3<<4) << 8)` into 4 signed int8 bytes
// `[q0-8, q1-8, q2-8, q3-8]` in a single u32 (branchless, zero carry across byte boundaries!).
__device__ __forceinline__ uint32_t unpack_i4_pair_to_s8x4(uint16_t u) {
    const uint32_t v = (uint32_t)u;
    const uint32_t packed = (v & 0x000Fu)
                          | ((v & 0x00F0u) << 4)
                          | ((v & 0x0F00u) << 8)
                          | ((v & 0xF000u) << 12);
    // For nibble q in 0..7 (bit3==0): (q & 7) | 0xF8 = q - 8 (signed int8).
    // For nibble q in 8..15 (bit3==1): (q & 7) | 0x00 = q - 8 (signed int8).
    return (packed & 0x07070707u) | (((~packed) & 0x08080808u) * 31u);
}

// Device helper: 4-way Split-K (128 threads = 4 warps) INT8 Tensor Core tile [16 rows x T<=8 tokens]
// on symmetric INT4_G128 (`qweight [rows, K/2]`, `scales [rows, K/128]`) x Q8_0 activations.
// Each warp loads 16 rows x 64B (1 full group of 128 INT4 weights) per step via `cp.async.cg`.
__device__ __forceinline__ void gemv_i4g128_mma_tile16_t8(
    const uint8_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ y,
    uint8_t (*s_w)[2][16][80], // [4][2][16][80] = 10 KB (reused as float sh[4][16][8])
    int r0,
    int rows,
    int K,
    int T,
    int ldx,
    int ldy
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nb_x = ldx >> 5;
    const int ng = K >> 7;        // 128-element groups
    const int half_k = K >> 1;    // packed bytes per row
    const int r_lo = r0 + gid;
    const int r_hi = r_lo + 8;
    const bool valid_lo = (r_lo < rows);
    const bool valid_hi = (r_hi < rows);
    const int t0 = tig * 2;
    const int t1 = t0 + 1;

    const __half* sr0 = valid_lo ? (scales + (size_t)r_lo * ng) : nullptr;
    const __half* sr1 = valid_hi ? (scales + (size_t)r_hi * ng) : nullptr;
    const int8_t* xqt = (gid < T) ? (xq + (size_t)gid * ldx) : nullptr;

    const int ld_row0 = lane >> 2;        // 0..7
    const int ld_col  = (lane & 3) * 16;  // 0, 16, 32, 48 -> 64B/row = 128 INT4 weights!
    const bool v_ld0 = (r0 + ld_row0) < rows;
    const bool v_ld1 = (r0 + ld_row0 + 8) < rows;
    const uint8_t* g_ld0 = v_ld0 ? (qweight + (size_t)(r0 + ld_row0) * half_k) : qweight;
    const uint8_t* g_ld1 = v_ld1 ? (qweight + (size_t)(r0 + ld_row0 + 8) * half_k) : qweight;

    auto issue_grp = [&](int g, int stage) {
        const int boff = (g << 6) + ld_col;
        cp_async16_cg_z(&s_w[warp][stage][ld_row0][ld_col], g_ld0 + boff, v_ld0 ? 16 : 0);
        cp_async16_cg_z(&s_w[warp][stage][ld_row0 + 8][ld_col], g_ld1 + boff, v_ld1 ? 16 : 0);
        cp_async_commit();
    };

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    if (warp < ng) {
        issue_grp(warp, 0);
        int step = 0;
        for (int g = warp; g < ng; g += 4, ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            const int g_next = g + 4;
            if (g_next < ng) {
                issue_grp(g_next, nxt);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();

            const float ws0 = valid_lo ? __half2float(__ldg(sr0 + g)) : 0.0f;
            const float ws1 = valid_hi ? __half2float(__ldg(sr1 + g)) : 0.0f;
            const int b_base = g << 2;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int b = b_base + sub;
                const int col0 = b << 5;
                const int sboff = sub << 4; // 16 packed bytes = 32 INT4 weights
                const uint32_t a0 = unpack_i4_pair_to_s8x4(
                    *reinterpret_cast<const uint16_t*>(&s_w[warp][cur][gid][sboff + tig * 2]));
                const uint32_t a2 = unpack_i4_pair_to_s8x4(
                    *reinterpret_cast<const uint16_t*>(&s_w[warp][cur][gid][sboff + 8 + tig * 2]));
                const uint32_t a1 = unpack_i4_pair_to_s8x4(
                    *reinterpret_cast<const uint16_t*>(&s_w[warp][cur][gid + 8][sboff + tig * 2]));
                const uint32_t a3 = unpack_i4_pair_to_s8x4(
                    *reinterpret_cast<const uint16_t*>(&s_w[warp][cur][gid + 8][sboff + 8 + tig * 2]));
                const uint32_t b0 = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + tig * 4)) : 0u;
                const uint32_t b1 = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + 16 + tig * 4)) : 0u;

                int32_t c0, c1, c2, c3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(0), "r"(0), "r"(0), "r"(0)
                );

                const float xs0 = (t0 < T) ? __ldg(xd + (size_t)t0 * nb_x + b) : 0.0f;
                const float xs1 = (t1 < T) ? __ldg(xd + (size_t)t1 * nb_x + b) : 0.0f;
                f0 = fmaf(ws0 * xs0, (float)c0, f0);
                f1 = fmaf(ws0 * xs1, (float)c1, f1);
                f2 = fmaf(ws1 * xs0, (float)c2, f2);
                f3 = fmaf(ws1 * xs1, (float)c3, f3);
            }
        }
    }
    __syncthreads();

    float (*sh)[16][8] = reinterpret_cast<float (*)[16][8]>(&s_w[0][0][0][0]);
    sh[warp][gid][t0]     = f0;
    sh[warp][gid][t1]     = f1;
    sh[warp][gid + 8][t0] = f2;
    sh[warp][gid + 8][t1] = f3;
    __syncthreads();

    const int rl = tid >> 3;
    const int t = tid & 7;
    const int r_out = r0 + rl;
    if (t < T && r_out < rows) {
        y[(size_t)t * ldy + r_out] = sh[0][rl][t] + sh[1][rl][t] + sh[2][rl][t] + sh[3][rl][t];
    }
}

// Standalone SM86 INT8xINT4 Tensor Core GEMM for `T in 2..=8`, `K % 128 == 0`, symmetric INT4_G128.
// grid (ceil(rows / 16)), block 128
extern "C" __global__ void __launch_bounds__(128, 4) gemv_i4g128_mma_t8(
    const uint8_t* __restrict__ qweight, const __half* __restrict__ scales,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, int rows, int K, int T, int ldx, int ldy
) {
    __shared__ __align__(16) uint8_t s_w[4][2][16][80];
    gemv_i4g128_mma_tile16_t8(qweight, scales, xq, xd, y, s_w, (int)blockIdx.x * 16, rows, K, T, ldx, ldy);
}

// Fused Triple INT4_G128 Projection (DFlash2 Q+K+V in 1 launch!) for `T in 2..=8`.
// grid (ceil(rows_a/16) + ceil(rows_b/16) + ceil(rows_c/16)), block 128
extern "C" __global__ void __launch_bounds__(128, 4) gemv_i4g128_triple_mma_t8(
    const uint8_t* __restrict__ qa, const __half* __restrict__ sa, float* __restrict__ ya, int rows_a,
    const uint8_t* __restrict__ qb, const __half* __restrict__ sb, float* __restrict__ yb, int rows_b,
    const uint8_t* __restrict__ qc, const __half* __restrict__ sc, float* __restrict__ yc, int rows_c,
    const int8_t* __restrict__ xq, const float* __restrict__ xd, int K, int T
) {
    __shared__ __align__(16) uint8_t s_w[4][2][16][80];
    const int ta = (rows_a + 15) >> 4;
    const int tb = (rows_b + 15) >> 4;
    const int bx = (int)blockIdx.x;
    if (bx < ta) {
        gemv_i4g128_mma_tile16_t8(qa, sa, xq, xd, ya, s_w, bx * 16, rows_a, K, T, K, rows_a);
    } else if (bx < ta + tb) {
        gemv_i4g128_mma_tile16_t8(qb, sb, xq, xd, yb, s_w, (bx - ta) * 16, rows_b, K, T, K, rows_b);
    } else {
        gemv_i4g128_mma_tile16_t8(qc, sc, xq, xd, yc, s_w, (bx - ta - tb) * 16, rows_c, K, T, K, rows_c);
    }
}

// Fused DFlash2 Gate + Up + SwiGLU for `T in 2..=8` on symmetric INT4_G128 (8 warps, 20 KB SMEM!).
// grid (ceil(inter / 16)), block 256
extern "C" __global__ void __launch_bounds__(256, 2) shared_gu_swiglu_i4g128_mma_t8(
    const uint8_t* __restrict__ qg, const __half* __restrict__ sg,
    const uint8_t* __restrict__ qu, const __half* __restrict__ su,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ h_out, int inter, int K, int T
) {
    __shared__ __align__(16) uint8_t s_w[8][2][16][80]; // 20 KB (reused as sh_g + sh_u = 8 KB!)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int r0 = (int)blockIdx.x * 16;
    const int r_lo = r0 + gid;
    const int r_hi = r_lo + 8;
    const bool valid_lo = (r_lo < inter);
    const bool valid_hi = (r_hi < inter);
    const int nb_k = K >> 5;
    const int ng = K >> 7;
    const int half_k = K >> 1;
    const int t0 = tig * 2, t1 = t0 + 1;
    const int8_t* xqt = (gid < T) ? (xq + (size_t)gid * K) : nullptr;

    const int ld_r0  = lane >> 2;       // 0..7
    const int ld_col = (lane & 3) * 16; // 0, 16, 32, 48 -> 64B/row = 1 group of 128 INT4!

    auto issue_grp = [&](const uint8_t* qw, int g, int stage) {
        const int boff = (g << 6) + ld_col;
        const int rg0 = r0 + ld_r0;
        const int rg1 = rg0 + 8;
        cp_async16_cg_z(&s_w[warp][stage][ld_r0][ld_col],
                        qw + (size_t)(rg0 < inter ? rg0 : 0) * half_k + boff,
                        (rg0 < inter) ? 16 : 0);
        cp_async16_cg_z(&s_w[warp][stage][ld_r0 + 8][ld_col],
                        qw + (size_t)(rg1 < inter ? rg1 : 0) * half_k + boff,
                        (rg1 < inter) ? 16 : 0);
        cp_async_commit();
    };

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    if (warp < ng) {
        issue_grp(qg, warp, 0);
        issue_grp(qu, warp, 1);
        for (int g = warp; g < ng; g += 8) {
            const int g_next = g + 8;
            const bool has_next = (g_next < ng);

            uint32_t xb0[4], xb1[4];
            float xs0[4], xs1[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int b = (g << 2) + sub;
                const int col0 = b << 5;
                xb0[sub] = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + tig * 4)) : 0u;
                xb1[sub] = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + 16 + tig * 4)) : 0u;
                xs0[sub] = (t0 < T) ? __ldg(xd + (size_t)t0 * nb_k + b) : 0.0f;
                xs1[sub] = (t1 < T) ? __ldg(xd + (size_t)t1 * nb_k + b) : 0.0f;
            }

            // 1. Gate MMA from stage 0
            cp_async_wait<1>();
            __syncwarp();
            const float wsg0 = valid_lo ? __half2float(__ldg(sg + (size_t)r_lo * ng + g)) : 0.0f;
            const float wsg1 = valid_hi ? __half2float(__ldg(sg + (size_t)r_hi * ng + g)) : 0.0f;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int sboff = sub << 4;
                const uint32_t a0 = unpack_i4_pair_to_s8x4(
                    *reinterpret_cast<const uint16_t*>(&s_w[warp][0][gid][sboff + tig * 2]));
                const uint32_t a2 = unpack_i4_pair_to_s8x4(
                    *reinterpret_cast<const uint16_t*>(&s_w[warp][0][gid][sboff + 8 + tig * 2]));
                const uint32_t a1 = unpack_i4_pair_to_s8x4(
                    *reinterpret_cast<const uint16_t*>(&s_w[warp][0][gid + 8][sboff + tig * 2]));
                const uint32_t a3 = unpack_i4_pair_to_s8x4(
                    *reinterpret_cast<const uint16_t*>(&s_w[warp][0][gid + 8][sboff + 8 + tig * 2]));
                int32_t c0, c1, c2, c3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(xb0[sub]), "r"(xb1[sub]),
                      "r"(0), "r"(0), "r"(0), "r"(0)
                );
                g0 = fmaf(wsg0 * xs0[sub], (float)c0, g0);
                g1 = fmaf(wsg0 * xs1[sub], (float)c1, g1);
                g2 = fmaf(wsg1 * xs0[sub], (float)c2, g2);
                g3 = fmaf(wsg1 * xs1[sub], (float)c3, g3);
            }
            if (has_next) issue_grp(qg, g_next, 0);

            // 2. Up MMA from stage 1
            if (has_next) cp_async_wait<1>(); else cp_async_wait<0>();
            __syncwarp();
            const float wsu0 = valid_lo ? __half2float(__ldg(su + (size_t)r_lo * ng + g)) : 0.0f;
            const float wsu1 = valid_hi ? __half2float(__ldg(su + (size_t)r_hi * ng + g)) : 0.0f;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int sboff = sub << 4;
                const uint32_t a0 = unpack_i4_pair_to_s8x4(
                    *reinterpret_cast<const uint16_t*>(&s_w[warp][1][gid][sboff + tig * 2]));
                const uint32_t a2 = unpack_i4_pair_to_s8x4(
                    *reinterpret_cast<const uint16_t*>(&s_w[warp][1][gid][sboff + 8 + tig * 2]));
                const uint32_t a1 = unpack_i4_pair_to_s8x4(
                    *reinterpret_cast<const uint16_t*>(&s_w[warp][1][gid + 8][sboff + tig * 2]));
                const uint32_t a3 = unpack_i4_pair_to_s8x4(
                    *reinterpret_cast<const uint16_t*>(&s_w[warp][1][gid + 8][sboff + 8 + tig * 2]));
                int32_t c0, c1, c2, c3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(xb0[sub]), "r"(xb1[sub]),
                      "r"(0), "r"(0), "r"(0), "r"(0)
                );
                u0 = fmaf(wsu0 * xs0[sub], (float)c0, u0);
                u1 = fmaf(wsu0 * xs1[sub], (float)c1, u1);
                u2 = fmaf(wsu1 * xs0[sub], (float)c2, u2);
                u3 = fmaf(wsu1 * xs1[sub], (float)c3, u3);
            }
            if (has_next) issue_grp(qu, g_next, 1);
        }
    }
    __syncthreads();

    float (*sh_g)[16][8] = reinterpret_cast<float (*)[16][8]>(&s_w[0][0][0][0]);
    float (*sh_u)[16][8] = reinterpret_cast<float (*)[16][8]>(&s_w[4][0][0][0]);
    sh_g[warp][gid][t0]     = g0;
    sh_g[warp][gid][t1]     = g1;
    sh_g[warp][gid + 8][t0] = g2;
    sh_g[warp][gid + 8][t1] = g3;
    sh_u[warp][gid][t0]     = u0;
    sh_u[warp][gid][t1]     = u1;
    sh_u[warp][gid + 8][t0] = u2;
    sh_u[warp][gid + 8][t1] = u3;
    __syncthreads();

    if (tid < 128) {
        const int rl = tid >> 3;
        const int t = tid & 7;
        const int r_out = r0 + rl;
        if (t < T && r_out < inter) {
            float gv = 0.0f, uv = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                gv += sh_g[w][rl][t];
                uv += sh_u[w][rl][t];
            }
            h_out[(size_t)t * inter + r_out] = siluf(gv) * uv;
        }
    }
}

// Split-K SM86 INT8xINT4 Tensor Core GEMM for wide-K (`K % 256 == 0`, e.g. DFlash2 `down_proj` K=6144)!
// Each slice = 256 weights = 128 packed bytes/row (2 groups of 128), 9 KB SMEM -> 4 CTAs/SM!
// grid (ceil(rows / 16), k_splits), block 128
extern "C" __global__ void __launch_bounds__(128, 4) gemv_i4g128_mma_splitk_t8(
    const uint8_t* __restrict__ qweight, const __half* __restrict__ scales,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, int rows, int K, int T, int ldx, int ldy
) {
    __shared__ __align__(16) uint8_t s_w[4][16][144]; // 9.2 KB (reused as sh[4][16][8])
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int r0 = (int)blockIdx.x * 16;
    const int r_lo = r0 + gid;
    const int r_hi = r_lo + 8;
    const bool valid_lo = (r_lo < rows);
    const bool valid_hi = (r_hi < rows);
    const int nb_x = ldx >> 5;
    const int ng = K >> 7;
    const int half_k = K >> 1;
    const int n_slices = K >> 8; // 256-weight (128B) slices
    const int stride_s = (int)gridDim.y * 4;
    const int t0 = tig * 2;
    const int t1 = t0 + 1;
    const int8_t* xqt = (gid < T) ? (xq + (size_t)gid * ldx) : nullptr;
    const __half* sr0 = valid_lo ? (scales + (size_t)r_lo * ng) : nullptr;
    const __half* sr1 = valid_hi ? (scales + (size_t)r_hi * ng) : nullptr;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int s = (int)blockIdx.y * 4 + warp; s < n_slices; s += stride_s) {
        const int b_off = s << 7; // 128 packed bytes
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int row = it * 4 + (lane >> 3);
            const int col = (lane & 7) * 16; // 128B full cache line!
            const int rg = r0 + row;
            cp_async16_cg_z(&s_w[warp][row][col],
                            qweight + (size_t)(rg < rows ? rg : 0) * half_k + b_off + col,
                            (rg < rows) ? 16 : 0);
        }
        cp_async_commit();

        const int k_base = s << 8;
        uint32_t xb0[8], xb1[8];
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int col0 = k_base + (kb << 5);
            xb0[kb] = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + tig * 4)) : 0u;
            xb1[kb] = xqt ? __ldg(reinterpret_cast<const uint32_t*>(xqt + col0 + 16 + tig * 4)) : 0u;
        }
        cp_async_wait<0>();
        __syncwarp();

        const int g0 = s << 1;
        const float ws0_a = valid_lo ? __half2float(__ldg(sr0 + g0)) : 0.0f;
        const float ws1_a = valid_hi ? __half2float(__ldg(sr1 + g0)) : 0.0f;
        const float ws0_b = valid_lo ? __half2float(__ldg(sr0 + g0 + 1)) : 0.0f;
        const float ws1_b = valid_hi ? __half2float(__ldg(sr1 + g0 + 1)) : 0.0f;
        const int b0 = s << 3;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int sboff = kb << 4;
            const uint32_t a0 = unpack_i4_pair_to_s8x4(
                *reinterpret_cast<const uint16_t*>(&s_w[warp][gid][sboff + tig * 2]));
            const uint32_t a2 = unpack_i4_pair_to_s8x4(
                *reinterpret_cast<const uint16_t*>(&s_w[warp][gid][sboff + 8 + tig * 2]));
            const uint32_t a1 = unpack_i4_pair_to_s8x4(
                *reinterpret_cast<const uint16_t*>(&s_w[warp][gid + 8][sboff + tig * 2]));
            const uint32_t a3 = unpack_i4_pair_to_s8x4(
                *reinterpret_cast<const uint16_t*>(&s_w[warp][gid + 8][sboff + 8 + tig * 2]));
            int32_t c0, c1, c2, c3;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(xb0[kb]), "r"(xb1[kb]),
                  "r"(0), "r"(0), "r"(0), "r"(0)
            );
            const int b = b0 + kb;
            const float ws0 = (kb < 4) ? ws0_a : ws0_b;
            const float ws1 = (kb < 4) ? ws1_a : ws1_b;
            const float xs0 = (t0 < T) ? __ldg(xd + (size_t)t0 * nb_x + b) : 0.0f;
            const float xs1 = (t1 < T) ? __ldg(xd + (size_t)t1 * nb_x + b) : 0.0f;
            f0 = fmaf(ws0 * xs0, (float)c0, f0);
            f1 = fmaf(ws0 * xs1, (float)c1, f1);
            f2 = fmaf(ws1 * xs0, (float)c2, f2);
            f3 = fmaf(ws1 * xs1, (float)c3, f3);
        }
    }
    __syncthreads();

    float (*sh)[16][8] = reinterpret_cast<float (*)[16][8]>(&s_w[0][0][0]);
    sh[warp][gid][t0]     = f0;
    sh[warp][gid][t1]     = f1;
    sh[warp][gid + 8][t0] = f2;
    sh[warp][gid + 8][t1] = f3;
    __syncthreads();

    const int rl = tid >> 3;
    const int t = tid & 7;
    const int r_out = r0 + rl;
    if (t < T && r_out < rows) {
        const float sum = sh[0][rl][t] + sh[1][rl][t] + sh[2][rl][t] + sh[3][rl][t];
        atomicAdd(&y[(size_t)t * ldy + r_out], sum);
    }
}
