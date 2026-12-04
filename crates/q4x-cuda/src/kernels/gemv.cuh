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
        const uint2 raw = *(const uint2*)(wr + (i >> 1));
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&raw);
        const int g = i >> 7;
        const float sc = __half2float(sr[g]);
        const float zp = zr ? __half2float(zr[g]) : 8.0f;
        float w[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            w[2 * j]     = ((float)(b[j] & 0x0f) - zp) * sc;
            w[2 * j + 1] = ((float)(b[j] >> 4)   - zp) * sc;
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < T) {
                const float4* xp = reinterpret_cast<const float4*>(x + (size_t)t * ldx + i);
                float4 a = xp[0], bv = xp[1], c = xp[2], e = xp[3];
                acc[t] += w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w
                        + w[4] * bv.x + w[5] * bv.y + w[6] * bv.z + w[7] * bv.w
                        + w[8] * c.x + w[9] * c.y + w[10] * c.z + w[11] * c.w
                        + w[12] * e.x + w[13] * e.y + w[14] * e.z + w[15] * e.w;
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
