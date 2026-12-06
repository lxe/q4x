// Bit-Split Planar Q8_0 (`Q80P`: hi4 + mid2 + lo2 + d) Exact-Screen LM Head Kernels (SM86).
//
// Inspired by Basalt (`Maxrio9/basalt` q80_vhead.cu / `CallitaCrushes` MIT), adapted to a
// zero-overhead 3-plane split (`hi4` 4-bit + `mid2` 2-bit + `lo2` 2-bit = exact 8 bits/weight,
// identical total bytes to planar Q8_0) supporting BOTH:
//   1. Greedy (`K=1`): 4-bit `hi4` screen (52.9% HBM traffic) + exact center-seed + streaming exact
//      verification of surviving rows (100% bit-exact argmax, ~1-8 survivors / 124K rows!).
//   2. Top-K Sampling (`K <= 64`): 6-bit `hi4 + mid2` screen (76.5% HBM traffic) + pigeonhole
//      246-CTA 64th-largest lower-bound threshold + streaming exact verification (100% bit-exact top-64!).
//   3. Dual-GPU Row Split (`GPU0` rows `0..V0`, `GPU1` rows `V0..V`): halves both VRAM on GPU0
//      and HBM latency per GPU, exchanging only 18 KB input + 64 B (greedy) or 4 KB (top-64) output!
//   4. Full Exact Logits (`gemv_q80p_exact_dp4a`): lossless exact reconstruction for `eval_logits`,
//      `decode()`, and `presence_penalty > 0`.
#pragma once

#include "common.cuh"

constexpr int Q80P_B = 64;             // K = 2048 -> 64 Q8_0 blocks of 32 weights
constexpr int Q80P_SCREEN_GRID = 246;  // 3 * 82 SMs (zero wave tail on RTX 3090!)
constexpr int Q80P_TOPK_MAX = 64;

__device__ __forceinline__ uint32_t q80p_f32_to_ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float q80p_ord_to_f32(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
    return __uint_as_float(u);
}

// Pack `(val, row)` into a `uint64_t` where unsigned `atomicMax` selects largest `val`
// and breaks exact ties in favor of SMALLEST `row` (matching `sampler_argmax_p1/p2`).
__device__ __forceinline__ unsigned long long q80p_pack_max(float val, int row) {
    const uint32_t ord = q80p_f32_to_ord(val);
    const uint32_t tie = 0xffffffffu - (uint32_t)row;
    return ((unsigned long long)ord << 32) | (unsigned long long)tie;
}

__device__ __forceinline__ float q80p_unpack_val(unsigned long long key) {
    return q80p_ord_to_f32((uint32_t)(key >> 32));
}

__device__ __forceinline__ int q80p_unpack_row(unsigned long long key) {
    return (int)(0xffffffffu - (uint32_t)(key & 0xffffffffu));
}

// Repack raw ggml Q8_0 blocks (`[rows, K/32]` * 34 B) into bit-split Q80P planes on GPU:
//   hi4:  `[rows, K/32]` uint4 (16 B/block)
//   mid2: `[rows, K/32]` uint2 (8 B/block)
//   lo2:  `[rows, K/32]` uint2 (8 B/block)
//   d:    `[rows, K/32]` __half (2 B/block)
// grid (ceil(rows * (K/32) / 256)), block 256
extern "C" __global__ void repack_q8_0_to_q80p(
    const uint8_t* __restrict__ src_blocks,
    uint4* __restrict__ hi4_out,
    uint2* __restrict__ mid2_out,
    uint2* __restrict__ lo2_out,
    __half* __restrict__ d_out,
    int rows,
    int K
) {
    const int nb_row = K >> 5;
    const size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)rows * nb_row;
    if (blk >= total) return;

    const uint8_t* src = src_blocks + blk * 34;
    const uint16_t d_bits = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
    d_out[blk] = __ushort_as_half(d_bits);

    uint8_t u[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        u[i] = src[2 + i] ^ 0x80u;
    }

    uint32_t h4[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t w = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t a = u[8 * p + j] >> 4;
            const uint32_t c = u[8 * p + 4 + j] >> 4;
            w |= (a | (c << 4)) << (8 * j);
        }
        h4[p] = w;
    }
    hi4_out[blk] = make_uint4(h4[0], h4[1], h4[2], h4[3]);

    uint32_t m2[2], l2[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t mw = 0u, lw = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u0 = u[16 * h + j];
            const uint32_t u1 = u[16 * h + 4 + j];
            const uint32_t u2 = u[16 * h + 8 + j];
            const uint32_t u3 = u[16 * h + 12 + j];
            const uint32_t mb = ((u0 >> 2) & 3u)
                              | (((u1 >> 2) & 3u) << 2)
                              | (((u2 >> 2) & 3u) << 4)
                              | (((u3 >> 2) & 3u) << 6);
            const uint32_t lb = (u0 & 3u)
                              | ((u1 & 3u) << 2)
                              | ((u2 & 3u) << 4)
                              | ((u3 & 3u) << 6);
            mw |= mb << (8 * j);
            lw |= lb << (8 * j);
        }
        m2[h] = mw;
        l2[h] = lw;
    }
    mid2_out[blk] = make_uint2(m2[0], m2[1]);
    lo2_out[blk] = make_uint2(l2[0], l2[1]);
}

// Reconstruct exact 32 int8 weights of one block and dot with `x0, x1` (`int4` x 2 = 32 int8s).
__device__ __forceinline__ int q80p_exact_block_dot(
    const uint4 h,
    const uint2 m,
    const uint2 l,
    const int4 x0,
    const int4 x1
) {
    const uint32_t h0 = h.x & 0x0f0f0f0fu;
    const uint32_t h1 = (h.x >> 4) & 0x0f0f0f0fu;
    const uint32_t h2 = h.y & 0x0f0f0f0fu;
    const uint32_t h3 = (h.y >> 4) & 0x0f0f0f0fu;
    const uint32_t h4 = h.z & 0x0f0f0f0fu;
    const uint32_t h5 = (h.z >> 4) & 0x0f0f0f0fu;
    const uint32_t h6 = h.w & 0x0f0f0f0fu;
    const uint32_t h7 = (h.w >> 4) & 0x0f0f0f0fu;

    const uint32_t w0 = ((h0 << 4) | ((m.x & 0x03030303u) << 2) | (l.x & 0x03030303u)) ^ 0x80808080u;
    const uint32_t w1 = ((h1 << 4) | (((m.x >> 2) & 0x03030303u) << 2) | ((l.x >> 2) & 0x03030303u)) ^ 0x80808080u;
    const uint32_t w2 = ((h2 << 4) | (((m.x >> 4) & 0x03030303u) << 2) | ((l.x >> 4) & 0x03030303u)) ^ 0x80808080u;
    const uint32_t w3 = ((h3 << 4) | (((m.x >> 6) & 0x03030303u) << 2) | ((l.x >> 6) & 0x03030303u)) ^ 0x80808080u;
    const uint32_t w4 = ((h4 << 4) | ((m.y & 0x03030303u) << 2) | (l.y & 0x03030303u)) ^ 0x80808080u;
    const uint32_t w5 = ((h5 << 4) | (((m.y >> 2) & 0x03030303u) << 2) | ((l.y >> 2) & 0x03030303u)) ^ 0x80808080u;
    const uint32_t w6 = ((h6 << 4) | (((m.y >> 4) & 0x03030303u) << 2) | ((l.y >> 4) & 0x03030303u)) ^ 0x80808080u;
    const uint32_t w7 = ((h7 << 4) | (((m.y >> 6) & 0x03030303u) << 2) | ((l.y >> 6) & 0x03030303u)) ^ 0x80808080u;

    int acc = 0;
    acc = __dp4a((int)w0, x0.x, acc);
    acc = __dp4a((int)w1, x0.y, acc);
    acc = __dp4a((int)w2, x0.z, acc);
    acc = __dp4a((int)w3, x0.w, acc);
    acc = __dp4a((int)w4, x1.x, acc);
    acc = __dp4a((int)w5, x1.y, acc);
    acc = __dp4a((int)w6, x1.z, acc);
    acc = __dp4a((int)w7, x1.w, acc);
    return acc;
}

// Compute exact Q8_0 row dot product across one warp (32 lanes x 2 blocks = 64 blocks = K=2048).
__device__ __forceinline__ float q80p_warp_exact_row(
    const uint4* __restrict__ hi4,
    const uint2* __restrict__ mid2,
    const uint2* __restrict__ lo2,
    const __half* __restrict__ d,
    const int4 (*s_xq)[2], // [64][2] for one token t
    const float* s_xd,     // [64] for one token t
    int row,
    int lane
) {
    const size_t base = (size_t)row * Q80P_B;
    float acc = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int b = lane + it * 32;
        const uint4 h = __ldg(&hi4[base + b]);
        const uint2 m = __ldg(&mid2[base + b]);
        const uint2 l = __ldg(&lo2[base + b]);
        const float wd = __half2float(__ldg(&d[base + b]));
        const int isum = q80p_exact_block_dot(h, m, l, s_xq[b][0], s_xq[b][1]);
        acc = fmaf(wd * s_xd[b], (float)isum, acc);
    }
    return warp_sum(acc);
}

// GPU0 -> Mapped Host publish of `act_q8[T, 2048]` + `act_d8[T, 64]` (18 KB @ T=8) + inline flag!
// Single CTA (256 threads) -> ~1.5 us, eliminates separate `cuStreamWriteValue32` graph bubble.
// grid (1), block 256
extern "C" __global__ void __launch_bounds__(256) q80p_publish_x(
    const int8_t* __restrict__ act_q8,
    const float* __restrict__ act_d8,
    int8_t* __restrict__ xch_xq,
    float* __restrict__ xch_xd,
    volatile uint32_t* __restrict__ flag_in,
    uint32_t flag_val,
    int T
) {
    const int tid = threadIdx.x;
    const int n_q16 = (T * 2048) >> 4;
    const uint4* src_q = reinterpret_cast<const uint4*>(act_q8);
    uint4* dst_q = reinterpret_cast<uint4*>(xch_xq);
    for (int i = tid; i < n_q16; i += 256) {
        dst_q[i] = src_q[i];
    }
    const int n_d4 = (T * Q80P_B) >> 2;
    const float4* src_d = reinterpret_cast<const float4*>(act_d8);
    float4* dst_d = reinterpret_cast<float4*>(xch_xd);
    for (int i = tid; i < n_d4; i += 256) {
        dst_d[i] = src_d[i];
    }
    __syncthreads();
    if (tid == 0 && flag_in) {
        __threadfence_system();
        *flag_in = flag_val;
    }
}

// GPU1 unpack of `xch_xq[T, 2048]` + `xch_xd[T, 64]` (18 KB @ T=8) from uncached mapped host
// memory into GPU1 VRAM ONCE so all 246 screen CTAs hit GPU1 L2 cache!
// grid (1), block 256
extern "C" __global__ void __launch_bounds__(256) q80p_unpack_x(
    const int8_t* __restrict__ xch_xq,
    const float* __restrict__ xch_xd,
    int8_t* __restrict__ dst_xq,
    float* __restrict__ dst_xd,
    int T
) {
    const int tid = threadIdx.x;
    const int n_q16 = (T * 2048) >> 4;
    const uint4* src_q = reinterpret_cast<const uint4*>(xch_xq);
    uint4* dst_q = reinterpret_cast<uint4*>(dst_xq);
    for (int i = tid; i < n_q16; i += 256) {
        dst_q[i] = src_q[i];
    }
    const int n_d4 = (T * Q80P_B) >> 2;
    const float4* src_d = reinterpret_cast<const float4*>(xch_xd);
    float4* dst_d = reinterpret_cast<float4*>(dst_xd);
    for (int i = tid; i < n_d4; i += 256) {
        dst_d[i] = src_d[i];
    }
}

// -----------------------------------------------------------------------------
// Pass 1 (Greedy K=1): 4-bit `hi4` Screen (52.9% bytes!)
//   Writes `upper[t * rows + r] = c + m`, updates `seed_key[t]` (best center)
//   and `max_lb_ord[t]` (best lower bound `c - m`) via atomicMax.
// grid (Q80P_SCREEN_GRID = 246), block 256 (8 warps = 8 rows/iter)
// -----------------------------------------------------------------------------
template <int MT>
__device__ __forceinline__ void q80p_hi4_screen_impl(
    const uint4* __restrict__ hi4,
    const __half* __restrict__ d,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ upper_out,       // [T, rows]
    unsigned long long* __restrict__ seed_key, // [T] (pre-zeroed)
    uint32_t* __restrict__ max_lb_ord,   // [T] (pre-zeroed)
    int rows,
    int T
) {
    __shared__ __align__(16) int4 s_xq[MT][Q80P_B][2];   // 16 KB @ MT=8
    __shared__ __align__(16) float4 s_xm[MT][Q80P_B];    // {16*xd, -120.5*xd*xsum, 7.5*xd*xabs, 0} (8 KB)
    __shared__ float sh_best_c[8][MT];
    __shared__ int sh_best_r[8][MT];
    __shared__ float sh_best_lb[8][MT];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Cooperative load of xq + per-block sum/abs metadata into SMEM
    for (int i = tid; i < T * Q80P_B; i += 256) {
        const int t = i / Q80P_B;
        const int b = i % Q80P_B;
        const int4* xp = reinterpret_cast<const int4*>(xq + (size_t)t * 2048 + b * 32);
        const int4 a0 = __ldg(xp);
        const int4 a1 = __ldg(xp + 1);
        s_xq[t][b][0] = a0;
        s_xq[t][b][1] = a1;

        int xsum = 0;
        xsum = __dp4a(a0.x, 0x01010101, xsum);
        xsum = __dp4a(a0.y, 0x01010101, xsum);
        xsum = __dp4a(a0.z, 0x01010101, xsum);
        xsum = __dp4a(a0.w, 0x01010101, xsum);
        xsum = __dp4a(a1.x, 0x01010101, xsum);
        xsum = __dp4a(a1.y, 0x01010101, xsum);
        xsum = __dp4a(a1.z, 0x01010101, xsum);
        xsum = __dp4a(a1.w, 0x01010101, xsum);

        unsigned xabs = 0u;
        xabs = __dp4a((unsigned)__vabs4((unsigned)a0.x), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a0.y), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a0.z), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a0.w), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a1.x), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a1.y), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a1.z), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a1.w), 0x01010101u, xabs);

        const float dval = __ldg(&xd[(size_t)t * Q80P_B + b]);
        s_xm[t][b] = make_float4(16.0f * dval, -120.5f * dval * (float)xsum, 7.5f * dval * (float)xabs, 0.0f);
    }
    __syncthreads();

    float best_c[MT];
    int best_r[MT];
    float best_lb[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        best_c[t] = -3.402823466e+38f;
        best_r[t] = 0;
        best_lb[t] = -3.402823466e+38f;
    }

    const int stride = (int)gridDim.x * 8;
    for (int row = (int)blockIdx.x * 8 + warp; row < rows; row += stride) {
        const size_t rbase = (size_t)row * Q80P_B;
        // Load both blocks (`lane` and `lane + 32`) with streaming cache hint `__ldcs`
        const uint4 h0 = __ldcs(&hi4[rbase + lane]);
        const uint4 h1 = __ldcs(&hi4[rbase + lane + 32]);
        const float wd0 = __half2float(__ldcs(&d[rbase + lane]));
        const float wd1 = __half2float(__ldcs(&d[rbase + lane + 32]));
        const float awd0 = fabsf(wd0);
        const float awd1 = fabsf(wd1);

        const uint32_t u00 = h0.x & 0x0f0f0f0fu, u01 = (h0.x >> 4) & 0x0f0f0f0fu;
        const uint32_t u02 = h0.y & 0x0f0f0f0fu, u03 = (h0.y >> 4) & 0x0f0f0f0fu;
        const uint32_t u04 = h0.z & 0x0f0f0f0fu, u05 = (h0.z >> 4) & 0x0f0f0f0fu;
        const uint32_t u06 = h0.w & 0x0f0f0f0fu, u07 = (h0.w >> 4) & 0x0f0f0f0fu;

        const uint32_t u10 = h1.x & 0x0f0f0f0fu, u11 = (h1.x >> 4) & 0x0f0f0f0fu;
        const uint32_t u12 = h1.y & 0x0f0f0f0fu, u13 = (h1.y >> 4) & 0x0f0f0f0fu;
        const uint32_t u14 = h1.z & 0x0f0f0f0fu, u15 = (h1.z >> 4) & 0x0f0f0f0fu;
        const uint32_t u16 = h1.w & 0x0f0f0f0fu, u17 = (h1.w >> 4) & 0x0f0f0f0fu;

#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < T) {
                const int4 xa0 = s_xq[t][lane][0];
                const int4 xa1 = s_xq[t][lane][1];
                int dot0 = 0;
                dot0 = __dp4a((int)u00, xa0.x, dot0);
                dot0 = __dp4a((int)u01, xa0.y, dot0);
                dot0 = __dp4a((int)u02, xa0.z, dot0);
                dot0 = __dp4a((int)u03, xa0.w, dot0);
                dot0 = __dp4a((int)u04, xa1.x, dot0);
                dot0 = __dp4a((int)u05, xa1.y, dot0);
                dot0 = __dp4a((int)u06, xa1.z, dot0);
                dot0 = __dp4a((int)u07, xa1.w, dot0);
                const float4 m0 = s_xm[t][lane];
                float c = wd0 * fmaf(m0.x, (float)dot0, m0.y);
                float w = awd0 * m0.z;

                const int4 xb0 = s_xq[t][lane + 32][0];
                const int4 xb1 = s_xq[t][lane + 32][1];
                int dot1 = 0;
                dot1 = __dp4a((int)u10, xb0.x, dot1);
                dot1 = __dp4a((int)u11, xb0.y, dot1);
                dot1 = __dp4a((int)u12, xb0.z, dot1);
                dot1 = __dp4a((int)u13, xb0.w, dot1);
                dot1 = __dp4a((int)u14, xb1.x, dot1);
                dot1 = __dp4a((int)u15, xb1.y, dot1);
                dot1 = __dp4a((int)u16, xb1.z, dot1);
                dot1 = __dp4a((int)u17, xb1.w, dot1);
                const float4 m1 = s_xm[t][lane + 32];
                c = fmaf(wd1, fmaf(m1.x, (float)dot1, m1.y), c);
                w = fmaf(awd1, m1.z, w);

                c = warp_sum(c);
                w = warp_sum(w);
                if (lane == 0) {
                    const float margin = fmaf(w, 1.005f, 1e-3f);
                    upper_out[(size_t)t * rows + row] = c + margin;
                    const float lb = c - margin;
                    if (lb > best_lb[t]) best_lb[t] = lb;
                    if (c > best_c[t]) {
                        best_c[t] = c;
                        best_r[t] = row;
                    }
                }
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            sh_best_c[warp][t] = best_c[t];
            sh_best_r[warp][t] = best_r[t];
            sh_best_lb[warp][t] = best_lb[t];
        }
    }
    __syncthreads();

    if (tid < T) {
        float bc = sh_best_c[0][tid];
        int br = sh_best_r[0][tid];
        float blb = sh_best_lb[0][tid];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sh_best_c[w][tid] > bc) {
                bc = sh_best_c[w][tid];
                br = sh_best_r[w][tid];
            }
            if (sh_best_lb[w][tid] > blb) blb = sh_best_lb[w][tid];
        }
        atomicMax(&seed_key[tid], q80p_pack_max(bc, br));
        atomicMax(&max_lb_ord[tid], q80p_f32_to_ord(blb));
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) q80p_hi4_screen_t1(
    const uint4* __restrict__ hi4, const __half* __restrict__ d,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ upper_out, unsigned long long* __restrict__ seed_key,
    uint32_t* __restrict__ max_lb_ord, int rows, int T
) {
    q80p_hi4_screen_impl<1>(hi4, d, xq, xd, upper_out, seed_key, max_lb_ord, rows, T);
}

extern "C" __global__ void __launch_bounds__(256, 3) q80p_hi4_screen_t8(
    const uint4* __restrict__ hi4, const __half* __restrict__ d,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ upper_out, unsigned long long* __restrict__ seed_key,
    uint32_t* __restrict__ max_lb_ord, int rows, int T
) {
    q80p_hi4_screen_impl<8>(hi4, d, xq, xd, upper_out, seed_key, max_lb_ord, rows, T);
}

// Precompute per-(token, block) hi4/hi6 screening metadata `xmeta[T, 64]`:
//   xmeta = { scale_mul * xd, offset_mul * xd * xsum, err_mul * xd * xabs, xd }
// Runs in 1 CTA (~1.5 us), fits in 8 KB L1 across all screen CTAs!
// grid (1), block 256
extern "C" __global__ void __launch_bounds__(256) q80p_prep_xmeta(
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float4* __restrict__ xmeta_out,
    int T,
    int is_hi6
) {
    const float sc_mul  = is_hi6 ? 4.0f    : 16.0f;
    const float off_mul = is_hi6 ? -126.5f : -120.5f;
    const float err_mul = is_hi6 ? 1.5f    : 7.5f;
    for (int i = threadIdx.x; i < T * Q80P_B; i += 256) {
        const int t = i / Q80P_B;
        const int b = i % Q80P_B;
        const int4* xp = reinterpret_cast<const int4*>(xq + (size_t)t * 2048 + b * 32);
        const int4 a0 = __ldg(xp);
        const int4 a1 = __ldg(xp + 1);
        int xsum = 0;
        xsum = __dp4a(a0.x, 0x01010101, xsum);
        xsum = __dp4a(a0.y, 0x01010101, xsum);
        xsum = __dp4a(a0.z, 0x01010101, xsum);
        xsum = __dp4a(a0.w, 0x01010101, xsum);
        xsum = __dp4a(a1.x, 0x01010101, xsum);
        xsum = __dp4a(a1.y, 0x01010101, xsum);
        xsum = __dp4a(a1.z, 0x01010101, xsum);
        xsum = __dp4a(a1.w, 0x01010101, xsum);
        unsigned xabs = 0u;
        xabs = __dp4a((unsigned)__vabs4((unsigned)a0.x), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a0.y), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a0.z), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a0.w), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a1.x), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a1.y), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a1.z), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a1.w), 0x01010101u, xabs);
        const float dval = __ldg(&xd[(size_t)t * Q80P_B + b]);
        xmeta_out[i] = make_float4(sc_mul * dval, off_mul * dval * (float)xsum, err_mul * dval * (float)xabs, dval);
    }
}

// SM86 INT8 Tensor Core (`mma.sync.m16n8k32`) Persistent 4-bit `hi4` Screen for `T in 2..=8`!
// Mirrors `gemv_q8r_mma_t8` (780+ GB/s on RTX 3090) at HALF the HBM traffic (`1024+128 = 1152 B/row`)!
// 4 warps/CTA (128 threads), 4 blocks (128 K = 64 B/row) per `cp.async.cg` quad -> 4 steps/warp!
// grid (328 = 4 * 82 SMs, zero wave tail), block 128
extern "C" __global__ void __launch_bounds__(128, 4) q80p_hi4_screen_mma_t8(
    const uint4* __restrict__ hi4,
    const __half* __restrict__ d,
    const int8_t* __restrict__ xq,
    const float4* __restrict__ xmeta, // [T, 64] from `q80p_prep_xmeta`
    float* __restrict__ upper_out,    // [T, rows]
    unsigned long long* __restrict__ seed_key,
    uint32_t* __restrict__ max_lb_ord,
    int rows,
    int T
) {
    // 4 warps x 2 stages x 16 rows x 80 B (64 B active = 4 blocks of uint4 + 16 B pad -> 0 bank conflicts!)
    __shared__ __align__(16) uint32_t s_h[4][2][16][20]; // 10 KB (reused as sh_c/sh_w after K-loop!)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..3 (4-way Split-K over 16 quads -> 4 quads/warp!)
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;   // 0..3
    const int t0 = tig * 2;
    const int t1 = t0 + 1;
    const int widx = tig >> 1;      // 0 or 1
    const int nsh  = (tig & 1) << 2;// 0 or 4
    const int ld_row0 = lane >> 2;  // 0..7
    const int ld_blk  = lane & 3;   // 0..3 (4 lanes load 4 consecutive uint4 = 64 B coalesced!)
    const int8_t* xqt = (gid < T) ? (xq + (size_t)gid * 2048) : nullptr;

    // Each thread `tid` tracks running best for `(rl = tid >> 3, t = tid & 7)` across persistent tiles!
    const int my_rl = tid >> 3;
    const int my_t  = tid & 7;
    float best_c = -3.402823466e+38f;
    int best_r = 0;
    float best_lb = -3.402823466e+38f;

    const int tile_stride = (int)gridDim.x * 16;
    for (int r0 = (int)blockIdx.x * 16; r0 < rows; r0 += tile_stride) {
        const int r_lo = r0 + gid;
        const int r_hi = r_lo + 8;
        const bool valid_lo = (r_lo < rows);
        const bool valid_hi = (r_hi < rows);
        const __half* dr0 = valid_lo ? (d + (size_t)r_lo * Q80P_B) : nullptr;
        const __half* dr1 = valid_hi ? (d + (size_t)r_hi * Q80P_B) : nullptr;

        const bool v_ld0 = (r0 + ld_row0) < rows;
        const bool v_ld1 = (r0 + ld_row0 + 8) < rows;
        const uint4* g_ld0 = v_ld0 ? (hi4 + (size_t)(r0 + ld_row0) * Q80P_B) : hi4;
        const uint4* g_ld1 = v_ld1 ? (hi4 + (size_t)(r0 + ld_row0 + 8) * Q80P_B) : hi4;

        auto issue_quad = [&](int q, int stage) {
            const int b = q * 4 + ld_blk;
            cp_async16_cg_z(&s_h[warp][stage][ld_row0][ld_blk * 4], g_ld0 + b, v_ld0 ? 16 : 0);
            cp_async16_cg_z(&s_h[warp][stage][ld_row0 + 8][ld_blk * 4], g_ld1 + b, v_ld1 ? 16 : 0);
            cp_async_commit();
        };

        float cf0 = 0.0f, cf1 = 0.0f, cf2 = 0.0f, cf3 = 0.0f;
        float wf0 = 0.0f, wf1 = 0.0f, wf2 = 0.0f, wf3 = 0.0f;

        issue_quad(warp, 0);
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int q = warp + step * 4;
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            if (step < 3) {
                issue_quad(q + 4, nxt);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();

#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int b = q * 4 + sub;
                const int col0 = b << 5;
                const int soff = sub * 4;
                const uint32_t a0 = (s_h[warp][cur][gid][soff + widx] >> nsh) & 0x0f0f0f0fu;
                const uint32_t a2 = (s_h[warp][cur][gid][soff + widx + 2] >> nsh) & 0x0f0f0f0fu;
                const uint32_t a1 = (s_h[warp][cur][gid + 8][soff + widx] >> nsh) & 0x0f0f0f0fu;
                const uint32_t a3 = (s_h[warp][cur][gid + 8][soff + widx + 2] >> nsh) & 0x0f0f0f0fu;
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
                const float aws0 = fabsf(ws0);
                const float aws1 = fabsf(ws1);
                const float4 xm0 = (t0 < T) ? __ldg(&xmeta[(size_t)t0 * Q80P_B + b]) : make_float4(0, 0, 0, 0);
                const float4 xm1 = (t1 < T) ? __ldg(&xmeta[(size_t)t1 * Q80P_B + b]) : make_float4(0, 0, 0, 0);

                cf0 = fmaf(ws0, fmaf(xm0.x, (float)c0, xm0.y), cf0);
                cf1 = fmaf(ws0, fmaf(xm1.x, (float)c1, xm1.y), cf1);
                cf2 = fmaf(ws1, fmaf(xm0.x, (float)c2, xm0.y), cf2);
                cf3 = fmaf(ws1, fmaf(xm1.x, (float)c3, xm1.y), cf3);

                wf0 = fmaf(aws0, xm0.z, wf0);
                wf1 = fmaf(aws0, xm1.z, wf1);
                wf2 = fmaf(aws1, xm0.z, wf2);
                wf3 = fmaf(aws1, xm1.z, wf3);
            }
        }
        __syncthreads();

        // Reuse `s_h` (10 KB) as `sh_c[4][16][8]` (2 KB) + `sh_w[4][16][8]` (2 KB)
        float (*sh_c)[16][8] = reinterpret_cast<float (*)[16][8]>(&s_h[0][0][0][0]);
        float (*sh_w)[16][8] = reinterpret_cast<float (*)[16][8]>(&s_h[2][0][0][0]);
        sh_c[warp][gid][t0]     = cf0;
        sh_c[warp][gid][t1]     = cf1;
        sh_c[warp][gid + 8][t0] = cf2;
        sh_c[warp][gid + 8][t1] = cf3;
        sh_w[warp][gid][t0]     = wf0;
        sh_w[warp][gid][t1]     = wf1;
        sh_w[warp][gid + 8][t0] = wf2;
        sh_w[warp][gid + 8][t1] = wf3;
        __syncthreads();

        const int r_out = r0 + my_rl;
        if (my_t < T && r_out < rows) {
            const float c = sh_c[0][my_rl][my_t] + sh_c[1][my_rl][my_t]
                          + sh_c[2][my_rl][my_t] + sh_c[3][my_rl][my_t];
            const float w = sh_w[0][my_rl][my_t] + sh_w[1][my_rl][my_t]
                          + sh_w[2][my_rl][my_t] + sh_w[3][my_rl][my_t];
            const float margin = fmaf(w, 1.005f, 1e-3f);
            upper_out[(size_t)my_t * rows + r_out] = c + margin;
            const float lb = c - margin;
            if (lb > best_lb) best_lb = lb;
            if (c > best_c) {
                best_c = c;
                best_r = r_out;
            }
        }
        __syncthreads();
    }

    // Final per-CTA reduction across 16 `my_rl` slots for each `my_t`!
    float (*sh_bc)[8]  = reinterpret_cast<float (*)[8]>(&s_h[0][0][0][0]);
    int   (*sh_br)[8]  = reinterpret_cast<int   (*)[8]>(&s_h[1][0][0][0]);
    float (*sh_blb)[8] = reinterpret_cast<float (*)[8]>(&s_h[2][0][0][0]);
    sh_bc[my_rl][my_t]  = best_c;
    sh_br[my_rl][my_t]  = best_r;
    sh_blb[my_rl][my_t] = best_lb;
    __syncthreads();

    if (tid < T) {
        float bc = sh_bc[0][tid];
        int br = sh_br[0][tid];
        float blb = sh_blb[0][tid];
#pragma unroll
        for (int rl = 1; rl < 16; ++rl) {
            if (sh_bc[rl][tid] > bc) {
                bc = sh_bc[rl][tid];
                br = sh_br[rl][tid];
            }
            if (sh_blb[rl][tid] > blb) blb = sh_blb[rl][tid];
        }
        atomicMax(&seed_key[tid], q80p_pack_max(bc, br));
        atomicMax(&max_lb_ord[tid], q80p_f32_to_ord(blb));
    }
}

// Evaluate exact Q8_0 logit of `seed_row` per token, set `thr[t] = max(max_lb, seed_exact, peer_thr) - 1e-5f`,
// optionally publish `thr[0..T)` to mapped host + inline flag (GPU0 -> GPU1 so GPU1 skips 99.99% of CJK rows!),
// initialize `best_exact[t]`, and reset `seed_key[t]` + `max_lb_ord[t]` to 0 for the next step!
// grid (1), block 256 (8 warps = 1 warp per token t in 0..T-1 -> single CTA enables inline flag publish!)
extern "C" __global__ void __launch_bounds__(256) q80p_hi4_seed_exact(
    const uint4* __restrict__ hi4,
    const uint2* __restrict__ mid2,
    const uint2* __restrict__ lo2,
    const __half* __restrict__ d,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    unsigned long long* __restrict__ seed_key,
    uint32_t* __restrict__ max_lb_ord,
    float* __restrict__ thr_out,
    unsigned long long* __restrict__ best_exact_out,
    float* __restrict__ pub_thr,              // GPU0: mapped host `xch.lm_thr` (or nullptr)
    volatile uint32_t* __restrict__ pub_flag, // GPU0: mapped host `g_lm_thr` (or nullptr)
    const float* __restrict__ sub_thr,        // GPU1: mapped host `xch.lm_thr` (or nullptr)
    int row_offset,
    int T
) {
    const int t = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (t < T) {
        const int seed_row = q80p_unpack_row(seed_key[t]);
        const float max_lb = q80p_ord_to_f32(max_lb_ord[t]);

        const size_t rbase = (size_t)seed_row * Q80P_B;
        float acc = 0.0f;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int b = lane + it * 32;
            const int4* xp = reinterpret_cast<const int4*>(xq + (size_t)t * 2048 + b * 32);
            const int4 x0 = __ldg(xp);
            const int4 x1 = __ldg(xp + 1);
            const int isum = q80p_exact_block_dot(
                __ldg(&hi4[rbase + b]), __ldg(&mid2[rbase + b]), __ldg(&lo2[rbase + b]), x0, x1);
            acc = fmaf(__half2float(__ldg(&d[rbase + b])) * __ldg(&xd[(size_t)t * Q80P_B + b]), (float)isum, acc);
        }
        const float exact_val = warp_sum(acc);
        if (lane == 0) {
            float thr = fmaxf(max_lb, exact_val);
            if (sub_thr) thr = fmaxf(thr, sub_thr[t]);
            thr_out[t] = thr - 1e-5f;
            if (pub_thr) pub_thr[t] = thr;
            best_exact_out[t] = q80p_pack_max(exact_val, seed_row + row_offset);
            seed_key[t] = 0ULL;
            max_lb_ord[t] = 0u;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && pub_flag) {
        __threadfence_system();
        *pub_flag = 1u;
    }
}

// Pass 2 (Greedy K=1): Stream `upper[t, r] >= thr[t]` (~1-10 survivors / 124K rows!), compute exact
// Q8_0 dot via cooperative warp, and atomicMax into `best_exact[t]`.
// grid (82), block 256 (8 warps)
extern "C" __global__ void __launch_bounds__(256) q80p_survivors_argmax(
    const uint4* __restrict__ hi4,
    const uint2* __restrict__ mid2,
    const uint2* __restrict__ lo2,
    const __half* __restrict__ d,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    const float* __restrict__ upper,
    const float* __restrict__ thr,
    unsigned long long* __restrict__ best_exact,
    const int* __restrict__ active_t_dev, // optional [1] device active token count (VL1 cutoff, <= T)
    int rows,
    int row_offset,
    int T
) {
    __shared__ __align__(16) int4 s_xq[8][Q80P_B][2]; // 16 KB
    __shared__ float s_xd[8][Q80P_B];                 // 2 KB
    __shared__ float sh_bv[8];
    __shared__ int sh_br[8];

    const int eff_t = (active_t_dev != nullptr) ? max(1, min(T, __ldg(active_t_dev))) : T;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < eff_t * Q80P_B; i += 256) {
        const int t = i / Q80P_B;
        const int b = i % Q80P_B;
        const int4* xp = reinterpret_cast<const int4*>(xq + (size_t)t * 2048 + b * 32);
        s_xq[t][b][0] = __ldg(xp);
        s_xq[t][b][1] = __ldg(xp + 1);
        s_xd[t][b] = __ldg(&xd[(size_t)t * Q80P_B + b]);
    }
    __syncthreads();

    const int stride = (int)gridDim.x * 256;
    for (int t = 0; t < eff_t; ++t) {
        const float thresh = thr[t];
        const float* urow = upper + (size_t)t * rows;
        float best_v = -3.402823466e+38f;
        int best_r = -1;

        for (int rbase = (int)blockIdx.x * 256 + warp * 32; rbase < rows; rbase += stride) {
            const int r = rbase + lane;
            const bool hit = (r < rows) && (__ldcs(&urow[r]) >= thresh);
            unsigned mask = __ballot_sync(0xffffffffu, hit);
            while (mask) {
                const int src_lane = __ffs(mask) - 1;
                mask &= (mask - 1u);
                const int surv_r = rbase + src_lane;
                const float val = q80p_warp_exact_row(hi4, mid2, lo2, d, s_xq[t], s_xd[t], surv_r, lane);
                if (lane == 0) {
                    const int gid = surv_r + row_offset;
                    if (val > best_v || (val == best_v && (best_r < 0 || gid < best_r))) {
                        best_v = val;
                        best_r = gid;
                    }
                }
            }
        }

        if (lane == 0) {
            sh_bv[warp] = best_v;
            sh_br[warp] = best_r;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = sh_bv[0];
            int br = sh_br[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (sh_br[w] >= 0 && (br < 0 || sh_bv[w] > bv || (sh_bv[w] == bv && sh_br[w] < br))) {
                    bv = sh_bv[w];
                    br = sh_br[w];
                }
            }
            if (br >= 0) {
                atomicMax(&best_exact[t], q80p_pack_max(bv, br));
            }
        }
        __syncthreads();
    }
}

// GPU1 -> Mapped Host publish of `[T]` argmax `(val, id)` + inline flag!
// grid (1), block 32
extern "C" __global__ void __launch_bounds__(32) q80p_publish_argmax(
    const unsigned long long* __restrict__ best_exact,
    float* __restrict__ xch_out_val,
    int* __restrict__ xch_out_id,
    volatile uint32_t* __restrict__ flag_out,
    uint32_t flag_val,
    int T
) {
    const int tid = threadIdx.x;
    if (tid < T) {
        const unsigned long long k = best_exact[tid];
        xch_out_val[tid] = q80p_unpack_val(k);
        xch_out_id[tid] = q80p_unpack_row(k);
    }
    __syncwarp();
    if (tid == 0 && flag_out) {
        __threadfence_system();
        *flag_out = flag_val;
    }
}

// GPU0 merge of GPU0 `best_exact[T]` + optional GPU1 `(xch_val[T], xch_id[T])` -> `samp_tok[T]`!
// grid (1), block 32
extern "C" __global__ void __launch_bounds__(32) q80p_merge_argmax(
    const unsigned long long* __restrict__ g0_best,
    const float* __restrict__ g1_val, // nullptr if single-GPU
    const int* __restrict__ g1_id,    // nullptr if single-GPU
    int* __restrict__ out_tok,
    int T
) {
    const int t = threadIdx.x;
    if (t >= T) return;
    const unsigned long long k0 = g0_best[t];
    float v = q80p_unpack_val(k0);
    int id = q80p_unpack_row(k0);
    if (g1_val && g1_id) {
        const float v1 = g1_val[t];
        const int id1 = g1_id[t];
        if (v1 > v || (v1 == v && id1 < id)) {
            v = v1;
            id = id1;
        }
    }
    out_tok[t] = id;
}

// -----------------------------------------------------------------------------
// Pass 1 (Top-K <= 64): 6-bit `hi4 + mid2` Screen (76.5% bytes!)
//   Writes `upper[t * rows + r] = c6 + m6`, records per-CTA max lower bound
//   `cta_max_lb[t * Q80P_SCREEN_GRID + blockIdx.x]` (246 disjoint CTAs -> exact pigeonhole bound!).
// grid (Q80P_SCREEN_GRID = 246), block 256
// -----------------------------------------------------------------------------
template <int MT>
__device__ __forceinline__ void q80p_hi6_screen_impl(
    const uint4* __restrict__ hi4,
    const uint2* __restrict__ mid2,
    const __half* __restrict__ d,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ upper_out,       // [T, rows]
    float* __restrict__ cta_max_lb,      // [T, Q80P_SCREEN_GRID]
    int rows,
    int T
) {
    __shared__ __align__(16) int4 s_xq[MT][Q80P_B][2];
    __shared__ __align__(16) float4 s_xm[MT][Q80P_B]; // {4*xd, -126.5*xd*xsum, 1.5*xd*xabs, 0}
    __shared__ float sh_best_lb[8][MT];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < T * Q80P_B; i += 256) {
        const int t = i / Q80P_B;
        const int b = i % Q80P_B;
        const int4* xp = reinterpret_cast<const int4*>(xq + (size_t)t * 2048 + b * 32);
        const int4 a0 = __ldg(xp);
        const int4 a1 = __ldg(xp + 1);
        s_xq[t][b][0] = a0;
        s_xq[t][b][1] = a1;

        int xsum = 0;
        xsum = __dp4a(a0.x, 0x01010101, xsum);
        xsum = __dp4a(a0.y, 0x01010101, xsum);
        xsum = __dp4a(a0.z, 0x01010101, xsum);
        xsum = __dp4a(a0.w, 0x01010101, xsum);
        xsum = __dp4a(a1.x, 0x01010101, xsum);
        xsum = __dp4a(a1.y, 0x01010101, xsum);
        xsum = __dp4a(a1.z, 0x01010101, xsum);
        xsum = __dp4a(a1.w, 0x01010101, xsum);

        unsigned xabs = 0u;
        xabs = __dp4a((unsigned)__vabs4((unsigned)a0.x), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a0.y), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a0.z), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a0.w), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a1.x), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a1.y), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a1.z), 0x01010101u, xabs);
        xabs = __dp4a((unsigned)__vabs4((unsigned)a1.w), 0x01010101u, xabs);

        const float dval = __ldg(&xd[(size_t)t * Q80P_B + b]);
        s_xm[t][b] = make_float4(4.0f * dval, -126.5f * dval * (float)xsum, 1.5f * dval * (float)xabs, 0.0f);
    }
    __syncthreads();

    float best_lb[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) best_lb[t] = -3.402823466e+38f;

    const int stride = (int)gridDim.x * 8;
    for (int row = (int)blockIdx.x * 8 + warp; row < rows; row += stride) {
        const size_t rbase = (size_t)row * Q80P_B;
        const uint4 h0 = __ldcs(&hi4[rbase + lane]);
        const uint2 m0 = __ldcs(&mid2[rbase + lane]);
        const uint4 h1 = __ldcs(&hi4[rbase + lane + 32]);
        const uint2 m1 = __ldcs(&mid2[rbase + lane + 32]);
        const float wd0 = __half2float(__ldcs(&d[rbase + lane]));
        const float wd1 = __half2float(__ldcs(&d[rbase + lane + 32]));
        const float awd0 = fabsf(wd0);
        const float awd1 = fabsf(wd1);

        const uint32_t u00 = ((h0.x & 0x0f0f0f0fu) << 2) | (m0.x & 0x03030303u);
        const uint32_t u01 = (((h0.x >> 4) & 0x0f0f0f0fu) << 2) | ((m0.x >> 2) & 0x03030303u);
        const uint32_t u02 = ((h0.y & 0x0f0f0f0fu) << 2) | ((m0.x >> 4) & 0x03030303u);
        const uint32_t u03 = (((h0.y >> 4) & 0x0f0f0f0fu) << 2) | ((m0.x >> 6) & 0x03030303u);
        const uint32_t u04 = ((h0.z & 0x0f0f0f0fu) << 2) | (m0.y & 0x03030303u);
        const uint32_t u05 = (((h0.z >> 4) & 0x0f0f0f0fu) << 2) | ((m0.y >> 2) & 0x03030303u);
        const uint32_t u06 = ((h0.w & 0x0f0f0f0fu) << 2) | ((m0.y >> 4) & 0x03030303u);
        const uint32_t u07 = (((h0.w >> 4) & 0x0f0f0f0fu) << 2) | ((m0.y >> 6) & 0x03030303u);

        const uint32_t u10 = ((h1.x & 0x0f0f0f0fu) << 2) | (m1.x & 0x03030303u);
        const uint32_t u11 = (((h1.x >> 4) & 0x0f0f0f0fu) << 2) | ((m1.x >> 2) & 0x03030303u);
        const uint32_t u12 = ((h1.y & 0x0f0f0f0fu) << 2) | ((m1.x >> 4) & 0x03030303u);
        const uint32_t u13 = (((h1.y >> 4) & 0x0f0f0f0fu) << 2) | ((m1.x >> 6) & 0x03030303u);
        const uint32_t u14 = ((h1.z & 0x0f0f0f0fu) << 2) | (m1.y & 0x03030303u);
        const uint32_t u15 = (((h1.z >> 4) & 0x0f0f0f0fu) << 2) | ((m1.y >> 2) & 0x03030303u);
        const uint32_t u16 = ((h1.w & 0x0f0f0f0fu) << 2) | ((m1.y >> 4) & 0x03030303u);
        const uint32_t u17 = (((h1.w >> 4) & 0x0f0f0f0fu) << 2) | ((m1.y >> 6) & 0x03030303u);

#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < T) {
                const int4 xa0 = s_xq[t][lane][0];
                const int4 xa1 = s_xq[t][lane][1];
                int dot0 = 0;
                dot0 = __dp4a((int)u00, xa0.x, dot0);
                dot0 = __dp4a((int)u01, xa0.y, dot0);
                dot0 = __dp4a((int)u02, xa0.z, dot0);
                dot0 = __dp4a((int)u03, xa0.w, dot0);
                dot0 = __dp4a((int)u04, xa1.x, dot0);
                dot0 = __dp4a((int)u05, xa1.y, dot0);
                dot0 = __dp4a((int)u06, xa1.z, dot0);
                dot0 = __dp4a((int)u07, xa1.w, dot0);
                const float4 mt0 = s_xm[t][lane];
                float c = wd0 * fmaf(mt0.x, (float)dot0, mt0.y);
                float w = awd0 * mt0.z;

                const int4 xb0 = s_xq[t][lane + 32][0];
                const int4 xb1 = s_xq[t][lane + 32][1];
                int dot1 = 0;
                dot1 = __dp4a((int)u10, xb0.x, dot1);
                dot1 = __dp4a((int)u11, xb0.y, dot1);
                dot1 = __dp4a((int)u12, xb0.z, dot1);
                dot1 = __dp4a((int)u13, xb0.w, dot1);
                dot1 = __dp4a((int)u14, xb1.x, dot1);
                dot1 = __dp4a((int)u15, xb1.y, dot1);
                dot1 = __dp4a((int)u16, xb1.z, dot1);
                dot1 = __dp4a((int)u17, xb1.w, dot1);
                const float4 mt1 = s_xm[t][lane + 32];
                c = fmaf(wd1, fmaf(mt1.x, (float)dot1, mt1.y), c);
                w = fmaf(awd1, mt1.z, w);

                c = warp_sum(c);
                w = warp_sum(w);
                if (lane == 0) {
                    const float margin = fmaf(w, 1.005f, 1e-3f);
                    upper_out[(size_t)t * rows + row] = c + margin;
                    const float lb = c - margin;
                    if (lb > best_lb[t]) best_lb[t] = lb;
                }
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < MT; ++t) sh_best_lb[warp][t] = best_lb[t];
    }
    __syncthreads();

    if (tid < T) {
        float blb = sh_best_lb[0][tid];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sh_best_lb[w][tid] > blb) blb = sh_best_lb[w][tid];
        }
        cta_max_lb[(size_t)tid * Q80P_SCREEN_GRID + blockIdx.x] = blb;
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) q80p_hi6_screen_t1(
    const uint4* __restrict__ hi4, const uint2* __restrict__ mid2, const __half* __restrict__ d,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ upper_out, float* __restrict__ cta_max_lb, int rows, int T
) {
    q80p_hi6_screen_impl<1>(hi4, mid2, d, xq, xd, upper_out, cta_max_lb, rows, T);
}

extern "C" __global__ void __launch_bounds__(256, 2) q80p_hi6_screen_t8(
    const uint4* __restrict__ hi4, const uint2* __restrict__ mid2, const __half* __restrict__ d,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ upper_out, float* __restrict__ cta_max_lb, int rows, int T
) {
    q80p_hi6_screen_impl<8>(hi4, mid2, d, xq, xd, upper_out, cta_max_lb, rows, T);
}

// Find the 64th largest value among 246 disjoint CTA-max lower bounds -> `thr[t]`.
// grid (T), block 256
extern "C" __global__ void __launch_bounds__(256) q80p_hi6_topk_thr(
    const float* __restrict__ cta_max_lb, // [T, 246]
    float* __restrict__ thr_out,          // [T]
    int K_keep
) {
    __shared__ float sv[256];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    sv[tid] = (tid < Q80P_SCREEN_GRID) ? cta_max_lb[(size_t)t * Q80P_SCREEN_GRID + tid] : -3.402823466e+38f;
    __syncthreads();

    // Bitonic sort descending (256 elements -> 8 stages, <1 us!)
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool desc = ((tid & k) == 0);
                const float a = sv[tid];
                const float b = sv[ixj];
                if (desc ? (a < b) : (a > b)) {
                    sv[tid] = b;
                    sv[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        const int idx = max(0, min(Q80P_SCREEN_GRID - 1, K_keep - 1));
        thr_out[t] = sv[idx] - 1e-5f;
    }
}

// Pass 2 (Top-K <= 64): Stream `upper[t, r] >= thr[t]`, evaluate exact Q8_0 dot for every survivor,
// maintain CTA top-64 in SMEM, write `[T, 64, 64]` partial top-64 candidates!
// grid (64), block 256
extern "C" __global__ void __launch_bounds__(256) q80p_survivors_topk_p1(
    const uint4* __restrict__ hi4,
    const uint2* __restrict__ mid2,
    const uint2* __restrict__ lo2,
    const __half* __restrict__ d,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    const float* __restrict__ upper,
    const float* __restrict__ thr,
    float* __restrict__ part_v, // [T, 64, 64]
    int* __restrict__ part_i,   // [T, 64, 64]
    int rows,
    int row_offset,
    int T
) {
    __shared__ __align__(16) int4 s_xq[8][Q80P_B][2];
    __shared__ float s_xd[8][Q80P_B];
    __shared__ float sh_v[Q80P_TOPK_MAX];
    __shared__ int sh_i[Q80P_TOPK_MAX];
    __shared__ float sh_wv[8];
    __shared__ int sh_wcnt;
    __shared__ float sh_cand_v[256];
    __shared__ int sh_cand_i[256];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < T * Q80P_B; i += 256) {
        const int t = i / Q80P_B;
        const int b = i % Q80P_B;
        const int4* xp = reinterpret_cast<const int4*>(xq + (size_t)t * 2048 + b * 32);
        s_xq[t][b][0] = __ldg(xp);
        s_xq[t][b][1] = __ldg(xp + 1);
        s_xd[t][b] = __ldg(&xd[(size_t)t * Q80P_B + b]);
    }
    __syncthreads();

    const int stride = (int)gridDim.x * 256;
    for (int t = 0; t < T; ++t) {
        if (tid < Q80P_TOPK_MAX) {
            sh_v[tid] = -3.402823466e+38f;
            sh_i[tid] = -1;
        }
        if (tid == 0) sh_wcnt = 0;
        __syncthreads();

        const float thresh = thr[t];
        const float* urow = upper + (size_t)t * rows;
        float min_v = -3.402823466e+38f;

        for (int block_rbase = (int)blockIdx.x * 256; block_rbase < rows; block_rbase += stride) {
            const int rbase = block_rbase + warp * 32;
            const int r = rbase + lane;
            const bool hit = (r < rows) && (__ldcs(&urow[r]) >= thresh);
            unsigned mask = __ballot_sync(0xffffffffu, hit);
            while (mask) {
                const int src_lane = __ffs(mask) - 1;
                mask &= (mask - 1u);
                const int surv_r = rbase + src_lane;
                const float val = q80p_warp_exact_row(hi4, mid2, lo2, d, s_xq[t], s_xd[t], surv_r, lane);
                if (lane == 0 && val > min_v) {
                    const int pos = atomicAdd(&sh_wcnt, 1);
                    if (pos < 256) {
                        sh_cand_v[pos] = val;
                        sh_cand_i[pos] = surv_r + row_offset;
                    }
                }
            }
            // Block-uniform flush of surviving candidates into CTA top-64 heap
            __syncthreads();
            const int nc = sh_wcnt;
            if (nc > 0) {
                if (tid == 0) {
                    const int lim = min(nc, 256);
                    for (int c = 0; c < lim; ++c) {
                        const float cv = sh_cand_v[c];
                        const int ci = sh_cand_i[c];
                        int m_idx = 0;
                        float mv = sh_v[0];
                        for (int k = 1; k < Q80P_TOPK_MAX; ++k) {
                            if (sh_v[k] < mv) {
                                mv = sh_v[k];
                                m_idx = k;
                            }
                        }
                        if (cv > mv) {
                            sh_v[m_idx] = cv;
                            sh_i[m_idx] = ci;
                        }
                    }
                    float mv = sh_v[0];
                    for (int k = 1; k < Q80P_TOPK_MAX; ++k) {
                        if (sh_v[k] < mv) mv = sh_v[k];
                    }
                    sh_wv[0] = mv;
                    sh_wcnt = 0;
                }
                __syncthreads();
                min_v = sh_wv[0];
            }
        }

        if (tid < Q80P_TOPK_MAX) {
            const size_t off = ((size_t)t * gridDim.x + blockIdx.x) * Q80P_TOPK_MAX + tid;
            part_v[off] = sh_v[tid];
            part_i[off] = sh_i[tid];
        }
        __syncthreads();
    }
}

// Reduce `64` CTAs x `64` partial entries (= 4096) -> exact top-64 `(val, id)` per token `t`!
// Runs in 1 CTA of 256 threads looping over `t = 0..T-1` so thread 0 can optionally publish
// directly to mapped host `xch` + `__threadfence_system()` + `*flag_out = flag_val`!
// grid (1), block 256
extern "C" __global__ void __launch_bounds__(256) q80p_topk_reduce_local(
    const float* __restrict__ part_v, // [T, 64, 64]
    const int* __restrict__ part_i,   // [T, 64, 64]
    float* __restrict__ out_v,        // [T, 64]
    int* __restrict__ out_i,          // [T, 64]
    volatile uint32_t* __restrict__ flag_out, // nullptr on GPU0
    uint32_t flag_val,
    int T
) {
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int wp[8];
    __shared__ float out_sv[Q80P_TOPK_MAX];
    __shared__ int out_si[Q80P_TOPK_MAX];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int t = 0; t < T; ++t) {
        const float* pv = part_v + (size_t)t * 4096;
        const int* pi = part_i + (size_t)t * 4096;
        // 4096 / 256 = 16 elements per thread in registers!
        float lv[16];
        int li[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int idx = tid + j * 256;
            lv[j] = pv[idx];
            li[j] = pi[idx];
        }

        for (int k = 0; k < Q80P_TOPK_MAX; ++k) {
            float bv = -3.402823466e+38f;
            int bi = -1;
            int bj = -1;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (lv[j] > bv || (lv[j] == bv && li[j] >= 0 && (bi < 0 || li[j] < bi))) {
                    bv = lv[j];
                    bi = li[j];
                    bj = j;
                }
            }
            float w_bv = bv;
            int w_bi = bi;
            int w_bt = tid;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, w_bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, w_bi, off);
                const int ot = __shfl_xor_sync(0xffffffffu, w_bt, off);
                if (ov > w_bv || (ov == w_bv && oi >= 0 && (w_bi < 0 || oi < w_bi))) {
                    w_bv = ov;
                    w_bi = oi;
                    w_bt = ot;
                }
            }
            if (lane == 0) {
                wv[warp] = w_bv;
                wi[warp] = w_bi;
                wp[warp] = w_bt;
            }
            __syncthreads();
            if (tid == 0) {
                float gv = wv[0];
                int gi = wi[0];
                int gt = wp[0];
#pragma unroll
                for (int w = 1; w < 8; ++w) {
                    if (wv[w] > gv || (wv[w] == gv && wi[w] >= 0 && (gi < 0 || wi[w] < gi))) {
                        gv = wv[w];
                        gi = wi[w];
                        gt = wp[w];
                    }
                }
                out_sv[k] = gv;
                out_si[k] = gi;
                wp[0] = gt;
            }
            __syncthreads();
            if (tid == wp[0] && bj >= 0) {
                lv[bj] = -3.402823466e+38f;
                li[bj] = -1;
            }
            __syncthreads();
        }

        if (tid < Q80P_TOPK_MAX) {
            out_v[(size_t)t * Q80P_TOPK_MAX + tid] = out_sv[tid];
            out_i[(size_t)t * Q80P_TOPK_MAX + tid] = out_si[tid];
        }
        __syncthreads();
    }

    if (tid == 0 && flag_out) {
        __threadfence_system();
        *flag_out = flag_val;
    }
}

// Merge GPU0 top-64 + optional GPU1 top-64 -> sorted global top-64 `(raw_logit, global_id)`!
// grid (T), block 128
extern "C" __global__ void __launch_bounds__(128) q80p_topk_merge_2gpu(
    const float* __restrict__ g0_v, // [T, 64]
    const int* __restrict__ g0_i,   // [T, 64]
    const float* __restrict__ g1_v, // [T, 64] or nullptr
    const int* __restrict__ g1_i,   // [T, 64] or nullptr
    float* __restrict__ out_v,      // [T, 64] (raw logits sorted descending)
    int* __restrict__ out_i         // [T, 64] (global ids)
) {
    __shared__ float sv[128];
    __shared__ int si[128];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;

    if (tid < 64) {
        sv[tid] = g0_v[(size_t)t * 64 + tid];
        si[tid] = g0_i[(size_t)t * 64 + tid];
    } else if (g1_v && g1_i) {
        sv[tid] = g1_v[(size_t)t * 64 + (tid - 64)];
        si[tid] = g1_i[(size_t)t * 64 + (tid - 64)];
    } else {
        sv[tid] = -3.402823466e+38f;
        si[tid] = -1;
    }
    __syncthreads();

    // Bitonic sort descending (128 elements)
    for (int k = 2; k <= 128; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool desc = ((tid & k) == 0);
                const float va = sv[tid], vb = sv[ixj];
                const int ia = si[tid], ib = si[ixj];
                const bool a_lt_b = (va < vb) || (va == vb && ib >= 0 && (ia < 0 || ib < ia));
                const bool a_gt_b = (va > vb) || (va == vb && ia >= 0 && (ib < 0 || ia < ib));
                if (desc ? a_lt_b : a_gt_b) {
                    sv[tid] = vb; si[tid] = ib;
                    sv[ixj] = va; si[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (tid < 64) {
        out_v[(size_t)t * 64 + tid] = sv[tid];
        out_i[(size_t)t * 64 + tid] = si[tid];
    }
}

// Dynamic softmax + top-k + top-p directly on sorted global top-64 raw logits (runs outside graph in ~1 us!).
// grid (T), block 64
extern "C" __global__ void __launch_bounds__(64) sampler_topk_from_top64(
    const float* __restrict__ raw_v, // [T, 64] sorted descending
    const int* __restrict__ raw_i,   // [T, 64]
    float* __restrict__ top_probs,   // [T, K]
    int* __restrict__ top_ids,       // [T, K]
    int K,
    float inv_temp,
    float top_p
) {
    __shared__ float sp[64];
    __shared__ int si[64];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;

    const float max_l = raw_v[(size_t)t * 64 + 0];
    float p = 0.0f;
    int id = -1;
    if (tid < K) {
        id = raw_i[(size_t)t * 64 + tid];
        const float lv = raw_v[(size_t)t * 64 + tid];
        p = (id >= 0) ? __expf((lv - max_l) * inv_temp) : 0.0f;
    }
    sp[tid] = p;
    si[tid] = id;
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < K; ++i) sum += sp[i];
        const float inv_s = 1.0f / fmaxf(sum, 1e-30f);
        float cum = 0.0f;
        int cut = K;
        for (int i = 0; i < K; ++i) {
            sp[i] *= inv_s;
            cum += sp[i];
            if (cum >= top_p && cut == K) cut = i + 1;
        }
        float renorm = 0.0f;
        for (int i = 0; i < cut; ++i) renorm += sp[i];
        const float inv_r = 1.0f / fmaxf(renorm, 1e-30f);
        for (int i = 0; i < K; ++i) {
            top_probs[(size_t)t * K + i] = (i < cut) ? (sp[i] * inv_r) : 0.0f;
            top_ids[(size_t)t * K + i] = si[i];
        }
    }
}

// Full exact logits fallback (`eval_logits`, `decode`, `presence_penalty > 0`):
// Computes exact Q8_0 logits `[T, rows]` from bit-split `(hi4, mid2, lo2, d)`!
// 1 warp per row, 4 warps/CTA.
// grid (ceil(rows / 4)), block 128
extern "C" __global__ void __launch_bounds__(128) gemv_q80p_exact_dp4a(
    const uint4* __restrict__ hi4,
    const uint2* __restrict__ mid2,
    const uint2* __restrict__ lo2,
    const __half* __restrict__ d,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ y,
    int rows,
    int T,
    int ldy
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const size_t rbase = (size_t)row * Q80P_B;
    const uint4 h0 = __ldcs(&hi4[rbase + lane]);
    const uint2 m0 = __ldcs(&mid2[rbase + lane]);
    const uint2 l0 = __ldcs(&lo2[rbase + lane]);
    const float wd0 = __half2float(__ldcs(&d[rbase + lane]));

    const uint4 h1 = __ldcs(&hi4[rbase + lane + 32]);
    const uint2 m1 = __ldcs(&mid2[rbase + lane + 32]);
    const uint2 l1 = __ldcs(&lo2[rbase + lane + 32]);
    const float wd1 = __half2float(__ldcs(&d[rbase + lane + 32]));

    for (int t = 0; t < T; ++t) {
        const int4* xp0 = reinterpret_cast<const int4*>(xq + (size_t)t * 2048 + lane * 32);
        const int4* xp1 = reinterpret_cast<const int4*>(xq + (size_t)t * 2048 + (lane + 32) * 32);
        const int isum0 = q80p_exact_block_dot(h0, m0, l0, __ldg(xp0), __ldg(xp0 + 1));
        const int isum1 = q80p_exact_block_dot(h1, m1, l1, __ldg(xp1), __ldg(xp1 + 1));
        float acc = wd0 * __ldg(&xd[(size_t)t * Q80P_B + lane]) * (float)isum0;
        acc = fmaf(wd1 * __ldg(&xd[(size_t)t * Q80P_B + lane + 32]), (float)isum1, acc);
        const float sum = warp_sum(acc);
        if (lane == 0) {
            y[(size_t)t * ldy + row] = sum;
        }
    }
}
