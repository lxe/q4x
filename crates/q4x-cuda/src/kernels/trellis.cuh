// EXL3 / Extended-Trellis 4.0 / 4.5 / 5.0 / 5.5 / 6.0-bit (`k2 = 8..12`) GPU Kernels (SM86).
//
// Matches frozen Q4X v1 `TRELLIS` spec (#14) and `exllamav3` bit-for-bit:
//   - Codebooks:
//       cb == 0 ("3inst"): x*89226354 + 64248484 -> lop3 -> hadd(lo, hi)
//       cb == 1 ("mcg"):   x*0xCBAC1FED          -> lop3 -> hadd(lo, hi)
//       cb == 2 ("mul1"):  x*0x83DCD12D          -> dp4a(0x01010101, 0x6400) -> hfma(1/147.7, -10.39)
//   - Payload per [N, K] matrix (`K % 128 == 0`, `N % 128 == 0`):
//       trellis: [K/16, N/16, 8*k2] u16 (= (K/16)*(N/16)*16*k2 bytes, EXL3 `exl3_gpu` + `exl3_tc` order)
//       suh:     [K] f16 (input Hadamard-128 sign/scale)
//       svh:     [N] f16 (output Hadamard-128 sign/scale)
//   - Forward: `y = had128( had128(x * suh) @ W_inner ) * svh`
//     where `W_inner` has shape `[K, N]` (stored as `[K/16, N/16]` tiles of 16x16 in MMA B-fragment order).
//   - Provides:
//       1. `had128_mul_f32`: fast in-register 128-point Walsh-Hadamard transform (4 warps / block, 0 smem!)
//       2. `trellis_dequant_f16`: fast SM86 tile dequant `[K/16, N/16]` -> `[N, K]` (transposed for cuBLAS)
//          OR `[K, N]` FP16, supporting all `k2 in {8, 9, 10, 11, 12}` and `cb in {0, 1, 2}`!
//       3. `trellis_gemv_inner`: `cp.async`-staged SM86 decode/verify GEMV (`M = 1..16`) directly on
//          packed EXL3 trellis tiles (no intermediate FP16 materialization)!
#pragma once

#include "common.cuh"

// Exact EXL3 codebook decode (bit-identical to `exllamav3/quant/codebook.cuh`)
__device__ __forceinline__ uint32_t exl3_fshift(uint32_t b, uint32_t a, int shift) {
    uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
    return (uint32_t)(merged >> shift);
}

__device__ __forceinline__ uint32_t exl3_lop3(uint32_t x) {
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x));
    return x;
}

template <int CB>
__device__ __forceinline__ __half2 exl3_decode_2(uint32_t w0, uint32_t w1) {
    if constexpr (CB == 0) {
        uint32_t x0 = exl3_lop3(w0 * 89226354u + 64248484u);
        uint32_t x1 = exl3_lop3(w1 * 89226354u + 64248484u);
        __half2 u0 = *reinterpret_cast<const __half2*>(&x0);
        __half2 u1 = *reinterpret_cast<const __half2*>(&x1);
        return __hadd2(__lows2half2(u0, u1), __highs2half2(u0, u1));
    } else if constexpr (CB == 1) {
        uint32_t x0 = exl3_lop3(w0 * 0xCBAC1FEDu);
        uint32_t x1 = exl3_lop3(w1 * 0xCBAC1FEDu);
        __half2 u0 = *reinterpret_cast<const __half2*>(&x0);
        __half2 u1 = *reinterpret_cast<const __half2*>(&x1);
        return __hadd2(__lows2half2(u0, u1), __highs2half2(u0, u1));
    } else {
        // CB == 2: "mul1" (default Q4X codebook, Irwin-Hall(4) Gaussian, 2-inst dp4a+hfma)
        uint32_t x0 = w0 * 0x83DCD12Du;
        uint32_t x1 = w1 * 0x83DCD12Du;
        const uint32_t acc = 0x6400u;
        uint32_t s0 = __dp4a(x0, 0x01010101u, acc);
        uint32_t s1 = __dp4a(x1, 0x01010101u, acc);
        __half2 k_inv = __half2half2(__ushort_as_half(0x1eee));
        __half2 k_bias = __half2half2(__ushort_as_half(0xc931));
        __half h0 = __ushort_as_half((uint16_t)s0);
        __half h1 = __ushort_as_half((uint16_t)s1);
        return __hfma2(__halves2half2(h0, h1), k_inv, k_bias);
    }
}

// Decode 8 consecutive weights starting at `t_offset` (multiple of 8) from one 16x16 EXL3 tile
// (`ptr` points to `4*k2` LE uint32 words in shared/global memory).
template <int K2, int CB>
__device__ __forceinline__ void exl3_dq8(
    const uint32_t* __restrict__ ptr,
    int t_offset,
    __half2 out[4]
) {
    constexpr bool HALF = (K2 & 1) != 0;
    constexpr int KA = K2 >> 1; // 4 for k2=8,9; 5 for k2=10,11; 6 for k2=12
    constexpr int NWORDS = 4 * K2;

    uint32_t w[8];
    if constexpr (HALF) {
        // Half-integer bitrate KA + 0.5 (exact match to exl3_dq.cuh `dq8_half`)
        constexpr int bits2 = K2;
        constexpr int gspan = 18 + 3 * KA;
        const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
        const int e3 = e7 - 2 * bits2;
        {
            int hi = (e7 - 1) / 32, lo = (e7 - gspan) / 32, s = (hi + 1) * 32 - e7;
            uint32_t a = ptr[lo % NWORDS], b = ptr[hi % NWORDS];
            uint64_t v = ((((uint64_t)a << 32) | (uint64_t)b) >> s);
            w[7] = (uint32_t)v;
            w[6] = (uint32_t)(v >> (KA + 1));
            w[5] = (uint32_t)(v >> (2 * KA + 1));
            w[4] = (uint32_t)(v >> (3 * KA + 2));
        }
        {
            int hi = (e3 - 1) / 32, lo = (e3 - gspan) / 32, s = (hi + 1) * 32 - e3;
            uint32_t a = ptr[lo % NWORDS], b = ptr[hi % NWORDS];
            uint64_t v = ((((uint64_t)a << 32) | (uint64_t)b) >> s);
            w[3] = (uint32_t)v;
            w[2] = (uint32_t)(v >> (KA + 1));
            w[1] = (uint32_t)(v >> (2 * KA + 1));
            w[0] = (uint32_t)(v >> (3 * KA + 2));
        }
    } else if constexpr (KA == 4) {
        // Fast path for 4.0 bpw (k2 = 8): 8 weights = exactly 32 bits!
        int i1 = t_offset >> 3;
        int i0 = (i1 + 31) & 31;
        uint32_t a = ptr[i0], b = ptr[i1];
        uint32_t s = __funnelshift_r(b, a, 20);
        w[7] = b;
        w[6] = b >> 4;
        w[5] = b >> 8;
        w[4] = b >> 12;
        w[3] = b >> 16;
        w[2] = s;
        w[1] = s >> 4;
        w[0] = s >> 8;
    } else if constexpr (KA <= 5) {
        // Ultra-fast 2.0 / 3.0 / 5.0 bpw (k2 = 4, 6, 10): 3*KA + 16 <= 31 <= 32 bits!
        // Single 32-bit `__funnelshift_r` per 4-weight group (ZERO 64-bit arithmetic!).
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int toff = t_offset + g * 4;
            const int b0 = (toff + 257) * KA - 16;
            const int b2 = b0 + 3 * KA + 16;
            int i0 = b0 >> 5;
            int i2 = (b2 - 1) >> 5;
            const int s2 = ((i2 + 1) << 5) - b2;
            if (i0 >= NWORDS) i0 -= NWORDS;
            if (i2 >= NWORDS) i2 -= NWORDS;
            const uint32_t a = ptr[i0];
            const uint32_t b = ptr[i2];
            const uint32_t v = __funnelshift_r(b, a, s2);
            w[g * 4 + 3] = v;
            w[g * 4 + 2] = v >> KA;
            w[g * 4 + 1] = v >> (KA * 2);
            w[g * 4 + 0] = v >> (KA * 3);
        }
    } else {
        // Fast 6.0 bpw (k2 = 12): two 32-bit `__funnelshift_r` (ZERO 64-bit registers!).
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int toff = t_offset + g * 4;
            const int b0 = (toff + 257) * KA - 16;
            const int b2 = b0 + 3 * KA + 16;
            int i0 = b0 >> 5;
            int i2 = (b2 - 1) >> 5;
            const int s2 = ((i2 + 1) << 5) - b2;
            if (i0 >= NWORDS) i0 -= NWORDS;
            if (i2 >= NWORDS) i2 -= NWORDS;
            const uint32_t a = ptr[i0];
            const uint32_t b = ptr[i2];
            const uint32_t v_lo = __funnelshift_r(b, a, s2);
            const uint32_t v_hi = (s2 < 32 - KA * 3) ? __funnelshift_r(b, a, s2 + KA * 3) : (a >> (s2 + KA * 3 - 32));
            w[g * 4 + 3] = v_lo;
            w[g * 4 + 2] = v_lo >> KA;
            w[g * 4 + 1] = v_lo >> (KA * 2);
            w[g * 4 + 0] = v_hi;
        }
    }

    out[0] = exl3_decode_2<CB>(w[0] & 0xffffu, w[1] & 0xffffu);
    out[1] = exl3_decode_2<CB>(w[2] & 0xffffu, w[3] & 0xffffu);
    out[2] = exl3_decode_2<CB>(w[4] & 0xffffu, w[5] & 0xffffu);
    out[3] = exl3_decode_2<CB>(w[6] & 0xffffu, w[7] & 0xffffu);
}

// Normalized 128-point Walsh-Hadamard Transform (`H_128 / sqrt(128)`):
//   If `pre_mul != nullptr`: `v = x * pre_mul` before transform (input side: `had128(x * suh)`).
//   If `post_mul != nullptr`: `out = had128(x) * post_mul` (output side: `had128(y) * svh`).
// Each warp processes ONE 128-element block (4 elements per lane -> 7 butterfly stages: 2 in-reg + 5 warp shuffles!).
// grid (ceil((T * (D / 128)) / 4)), block 128 (4 warps/block)
extern "C" __global__ void __launch_bounds__(128) had128_f32(
    const float* __restrict__ in,
    const __half* __restrict__ pre_mul,  // [D] or nullptr
    const __half* __restrict__ post_mul, // [D] or nullptr
    float* __restrict__ out,
    int T,
    int D
) {
    const int blocks_per_row = D >> 7;
    const int blk_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk_global >= T * blocks_per_row) return;

    const int t = blk_global / blocks_per_row;
    const int b = blk_global % blocks_per_row;
    const int col0 = b * 128 + lane * 4;
    const size_t off = (size_t)t * D + col0;

    float4 xv = *reinterpret_cast<const float4*>(in + off);
    float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
    if (pre_mul) {
        v0 *= __half2float(pre_mul[col0 + 0]);
        v1 *= __half2float(pre_mul[col0 + 1]);
        v2 *= __half2float(pre_mul[col0 + 2]);
        v3 *= __half2float(pre_mul[col0 + 3]);
    }

    // Stage 0 (stride 1) & Stage 1 (stride 2) in registers
    {
        float a0 = v0 + v1, a1 = v0 - v1;
        float a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v2 = a0 - a2;
        v1 = a1 + a3; v3 = a1 - a3;
    }

    // Stages 2..6 (strides 4, 8, 16, 32, 64 -> warp xor masks 1, 2, 4, 8, 16)
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }

    const float inv_s = rsqrtf(128.0f);
    v0 *= inv_s; v1 *= inv_s; v2 *= inv_s; v3 *= inv_s;
    if (post_mul) {
        v0 *= __half2float(post_mul[col0 + 0]);
        v1 *= __half2float(post_mul[col0 + 1]);
        v2 *= __half2float(post_mul[col0 + 2]);
        v3 *= __half2float(post_mul[col0 + 3]);
    }
    *reinterpret_cast<float4*>(out + off) = make_float4(v0, v1, v2, v3);
}

// Fast SM86 Trellis Tile Dequantizer:
//   Unpacks EXL3 `[K/16, N/16]` packed tiles into row-major `out_f16[N, K]` (transposed, ready for
//   cuBLAS `gemm_f16(x, w_f16, y)` which computes `x @ w^T`!).
//   Uses exact EXL3 MMA B-fragment -> `[k_local, n_local]` lane mapping from `reconstruct.cu`!
//   One warp per 16x16 tile, 4 warps (4 N-tiles) per block.
// grid (N/64, K/16), block 128
template <int K2, int CB>
__device__ __forceinline__ void trellis_dequant_nk_impl(
    const uint32_t* __restrict__ packed,
    __half* __restrict__ out_nk, // [N, K] f16
    uint32_t (*s_tile)[48],
    __half (*s_out)[16][16],
    int N,
    int K
) {
    constexpr int NWORDS = 4 * K2;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kb = blockIdx.y;
    const int nb = blockIdx.x * 4 + warp;
    const int n_tiles = N >> 4;
    if (nb >= n_tiles) return;

    const uint32_t* src = packed + ((size_t)kb * n_tiles + nb) * NWORDS;
    for (int i = lane; i < NWORDS; i += 32) {
        s_tile[warp][i] = src[i];
    }
    __syncwarp();

    __half2 frag[4];
    exl3_dq8<K2, CB>(s_tile[warp], lane * 8, frag);

    const int r0 = (lane & 3) * 2;
    const int c0 = lane >> 2;

    s_out[warp][c0][r0]         = __low2half(frag[0]);
    s_out[warp][c0][r0 + 1]     = __high2half(frag[0]);
    s_out[warp][c0][r0 + 8]     = __low2half(frag[1]);
    s_out[warp][c0][r0 + 9]     = __high2half(frag[1]);
    s_out[warp][c0 + 8][r0]     = __low2half(frag[2]);
    s_out[warp][c0 + 8][r0 + 1] = __high2half(frag[2]);
    s_out[warp][c0 + 8][r0 + 8] = __low2half(frag[3]);
    s_out[warp][c0 + 8][r0 + 9] = __high2half(frag[3]);
    __syncwarp();

    // Store 16 rows of 16 halves (each lane stores 8 halves = 16 bytes = uint4!)
    const int n_loc = lane >> 1;      // 0..15
    const int k_half = (lane & 1) * 8; // 0 or 8
    const uint4 v = *reinterpret_cast<const uint4*>(&s_out[warp][n_loc][k_half]);
    *reinterpret_cast<uint4*>(out_nk + (size_t)(nb * 16 + n_loc) * K + kb * 16 + k_half) = v;
}

extern "C" __global__ void __launch_bounds__(128) trellis_dequant_nk_f16(
    const uint32_t* __restrict__ packed,
    __half* __restrict__ out_nk,
    int N,
    int K,
    int k2,
    int cb
) {
    __shared__ uint32_t s_tile[4][48];
    __shared__ __half s_out[4][16][16];
#define DISPATCH_CB(K2V) \
    if (cb == 2) trellis_dequant_nk_impl<K2V, 2>(packed, out_nk, s_tile, s_out, N, K); \
    else if (cb == 1) trellis_dequant_nk_impl<K2V, 1>(packed, out_nk, s_tile, s_out, N, K); \
    else trellis_dequant_nk_impl<K2V, 0>(packed, out_nk, s_tile, s_out, N, K)

    if (k2 == 4)       { DISPATCH_CB(4); }
    else if (k2 == 6)  { DISPATCH_CB(6); }
    else if (k2 == 8)  { DISPATCH_CB(8); }
    else if (k2 == 9)  { DISPATCH_CB(9); }
    else if (k2 == 10) { DISPATCH_CB(10); }
    else if (k2 == 11) { DISPATCH_CB(11); }
    else if (k2 == 12) { DISPATCH_CB(12); }
#undef DISPATCH_CB
}

// Direct EXL3 Trellis Inner GEMV (`M = 1..16` tokens, NO intermediate FP16 materialization!)
// with SM86 `cp.async` double-buffered tile staging & compile-time `MT` register allocation!
// Shared buffer `s_tile[4][2][48]` (1.5 KB) is passed in from caller so multi-k2 dispatch
// shares ONE single 1.5 KB static shared-memory allocation (fixes 0x10e00 smem bloat!).
// grid (N / 64), block 128
template <int K2, int CB, int MT>
__device__ __forceinline__ void trellis_gemv_inner_impl(
    const uint32_t* __restrict__ packed,
    const float* __restrict__ x_had, // [T, K] f32
    float* __restrict__ y_inner,     // [T, N] f32
    uint32_t (*s_tile)[2][48],
    int N,
    int K,
    int T,
    int ldx,
    int ldy
) {
    constexpr int NWORDS = 4 * K2;      // 32, 36, 40, 44, 48 u32 per tile
    constexpr int N_VEC16 = NWORDS / 4; // 8, 9, 10, 11, 12 x 16B chunks!
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = blockIdx.x * 4 + warp;
    const int n_tiles = N >> 4;
    const int k_tiles = K >> 4;
    if (nb >= n_tiles || k_tiles <= 0) return;

    const int r0 = (lane & 3) * 2;
    const int c0 = lane >> 2;

    float acc0[MT];
    float acc1[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    auto issue_tile = [&](int kb, int stage) {
        if (lane < N_VEC16) {
            const uint32_t* src = packed + ((size_t)kb * n_tiles + nb) * NWORDS + lane * 4;
            uint32_t smem_addr = __cvta_generic_to_shared(&s_tile[warp][stage][lane * 4]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(src));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    // Prime stage 0 with kb = 0
    issue_tile(0, 0);

    for (int kb = 0; kb < k_tiles; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < k_tiles) {
            issue_tile(kb + 1, nxt);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncwarp();

        __half2 frag[4];
        exl3_dq8<K2, CB>(s_tile[warp][cur], lane * 8, frag);
        const float2 f0 = __half22float2(frag[0]);
        const float2 f1 = __half22float2(frag[1]);
        const float2 f2 = __half22float2(frag[2]);
        const float2 f3 = __half22float2(frag[3]);

        const int kbase = kb * 16;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < T) {
                const float* xt = x_had + (size_t)t * ldx + kbase;
                const float x0 = xt[r0], x1 = xt[r0 + 1], x8 = xt[r0 + 8], x9 = xt[r0 + 9];
                acc0[t] = fmaf(f0.x, x0, fmaf(f0.y, x1, fmaf(f1.x, x8, fmaf(f1.y, x9, acc0[t]))));
                acc1[t] = fmaf(f2.x, x0, fmaf(f2.y, x1, fmaf(f3.x, x8, fmaf(f3.y, x9, acc1[t]))));
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < T) {
            float s0 = acc0[t];
            float s1 = acc1[t];
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if ((lane & 3) == 0) {
                y_inner[(size_t)t * ldy + nb * 16 + c0]     = s0;
                y_inner[(size_t)t * ldy + nb * 16 + c0 + 8] = s1;
            }
        }
    }
}

// 4-way Split-K (4 warps/block = 128 threads) EXL3 Trellis Grouped GEMV for MoE experts!
// All 4 warps cooperate on ONE 16-row `nb` tile of ONE unique expert `e`, splitting `K` across
// 4 warps (4x higher SM warp occupancy, 4x shorter serial DRAM latency chain, ZERO atomics!)
// AND reusing each decoded 16x16 trellis tile across all `cnt` (`1..=MT`) tokens routed to `e`!
template <int K2, int CB, int MT>
__device__ __forceinline__ void trellis_splitk_grouped_impl(
    const uint32_t* __restrict__ packed,
    const float* __restrict__ in_had,   // [T * 8, K] f32
    float* __restrict__ out_inner,      // [T * 8, N] f32
    const int* __restrict__ slots_u,    // [cnt] flat slot indices `t * 8 + j` (or nullptr for single slot)
    int single_slot,                    // used when slots_u == nullptr (MT == 1 fast path)
    int cnt,                            // 1..=MT
    uint32_t (*s_tile)[2][48],          // [4][2][48] = 1.5 KB
    float (*sh_red)[16],                // [4][16] = 256 B
    int N,
    int K
) {
    constexpr int NWORDS = 4 * K2;
    constexpr int N_VEC16 = NWORDS / 4;
    const int warp = threadIdx.x >> 5;  // 0..3 (Split-K index!)
    const int lane = threadIdx.x & 31;  // 0..31
    const int nb = blockIdx.x;
    const int n_tiles = N >> 4;
    const int k_tiles = K >> 4;
    if (nb >= n_tiles || k_tiles <= 0) return;

    int sl[MT];
#pragma unroll
    for (int c = 0; c < MT; ++c) {
        if constexpr (MT == 1) {
            sl[0] = slots_u ? slots_u[0] : single_slot;
        } else {
            sl[c] = (c < cnt) ? slots_u[c] : 0;
        }
    }

    const int r0 = (lane & 3) * 2;
    const int c0 = lane >> 2;

    float acc0[MT];
    float acc1[MT];
#pragma unroll
    for (int c = 0; c < MT; ++c) {
        acc0[c] = 0.0f;
        acc1[c] = 0.0f;
    }

    auto issue_tile = [&](int kb, int stage) {
        if (lane < N_VEC16) {
            const uint32_t* src = packed + ((size_t)kb * n_tiles + nb) * NWORDS + lane * 4;
            uint32_t smem_addr = __cvta_generic_to_shared(&s_tile[warp][stage][lane * 4]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(src));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    // Each warp processes `kb = warp, warp + 4, warp + 8, ...` (4-way Split-K!)
    if (warp < k_tiles) {
        issue_tile(warp, 0);
        int step = 0;
        for (int kb = warp; kb < k_tiles; kb += 4, ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            const int kb_next = kb + 4;
            if (kb_next < k_tiles) {
                issue_tile(kb_next, nxt);
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncwarp();

            __half2 frag[4];
            exl3_dq8<K2, CB>(s_tile[warp][cur], lane * 8, frag);
            const float2 f0 = __half22float2(frag[0]);
            const float2 f1 = __half22float2(frag[1]);
            const float2 f2 = __half22float2(frag[2]);
            const float2 f3 = __half22float2(frag[3]);

            const int kbase = kb * 16;
#pragma unroll
            for (int c = 0; c < MT; ++c) {
                if (c < cnt) {
                    const float* xt = in_had + (size_t)sl[c] * K + kbase;
                    const float2 xa = __ldg(reinterpret_cast<const float2*>(xt + r0));
                    const float2 xb = __ldg(reinterpret_cast<const float2*>(xt + r0 + 8));
                    acc0[c] = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xb.x, fmaf(f1.y, xb.y, acc0[c]))));
                    acc1[c] = fmaf(f2.x, xa.x, fmaf(f2.y, xa.y, fmaf(f3.x, xb.x, fmaf(f3.y, xb.y, acc1[c]))));
                }
            }
        }
    }

    // Zero-atomic reduction across the 4 Split-K warps in 256 B shared memory!
#pragma unroll
    for (int c = 0; c < MT; ++c) {
        if (c < cnt) {
            float s0 = acc0[c];
            float s1 = acc1[c];
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if ((lane & 3) == 0) {
                sh_red[warp][c0]     = s0;
                sh_red[warp][c0 + 8] = s1;
            }
            __syncthreads();
            if (threadIdx.x < 16) {
                float tot = sh_red[0][threadIdx.x] + sh_red[1][threadIdx.x]
                          + sh_red[2][threadIdx.x] + sh_red[3][threadIdx.x];
                out_inner[(size_t)sl[c] * N + nb * 16 + threadIdx.x] = tot;
            }
            if constexpr (MT > 1) {
                __syncthreads();
            }
        }
    }
}

// SM86 FP16 Tensor Core (`mma.sync.aligned.m16n8k16.f16`) 4-way Split-K EXL3 Trellis Grouped GEMM!
//   `exl3_dq8` ALREADY decodes weights in exact `mma.sync.m16n8k16` B-fragment register layout!
//   Computes up to `16` tokens x `16` output rows x `16` K-elements in ONLY 2 Tensor Core MMA
//   instructions per tile — ZERO `__half22float2`, ZERO scalar FMA loops, ZERO warp shuffles,
//   and supports arbitrary `cnt` (both M=8 speculative verify AND M=256 batched prefill!).
template <int K2, int CB>
__device__ __forceinline__ void trellis_splitk_mma_grouped_impl(
    const uint32_t* __restrict__ packed,
    const __half* __restrict__ in_had_f16, // [total_slots, K] f16
    float* __restrict__ out_inner,         // [total_slots, N] f32
    const int* __restrict__ slots_u,       // [cnt] flat slot indices
    int cnt,
    uint32_t (*s_tile)[2][48],             // [4][2][48] = 1.5 KB
    float (*sh_red)[16][16],               // [4][16][16] = 4 KB
    int N,
    int K
) {
    constexpr int NWORDS = 4 * K2;
    constexpr int N_VEC16 = NWORDS / 4;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..3 (4-way Split-K!)
    const int lane = tid & 31;  // 0..31
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;   // 0..3
    const int nb = blockIdx.x;
    const int n_tiles = N >> 4;
    const int k_tiles = K >> 4;
    if (nb >= n_tiles || k_tiles <= 0 || cnt <= 0) return;

    auto issue_tile = [&](int kb, int stage) {
        if (lane < N_VEC16) {
            const uint32_t* src = packed + ((size_t)kb * n_tiles + nb) * NWORDS + lane * 4;
            uint32_t smem_addr = __cvta_generic_to_shared(&s_tile[warp][stage][lane * 4]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(src));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    for (int m0 = 0; m0 < cnt; m0 += 16) {
        const int m_rem = min(16, cnt - m0);
        const int sl_lo = (gid < m_rem) ? slots_u[m0 + gid] : -1;
        const int sl_hi = (gid + 8 < m_rem) ? slots_u[m0 + gid + 8] : -1;
        const __half* x_lo = (sl_lo >= 0) ? (in_had_f16 + (size_t)sl_lo * K) : nullptr;
        const __half* x_hi = (sl_hi >= 0) ? (in_had_f16 + (size_t)sl_hi * K) : nullptr;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f; // n = 0..7
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f; // n = 8..15

        if (warp < k_tiles) {
            issue_tile(warp, 0);
            int step = 0;
            for (int kb = warp; kb < k_tiles; kb += 4, ++step) {
                const int cur = step & 1;
                const int nxt = cur ^ 1;
                const int kb_next = kb + 4;
                if (kb_next < k_tiles) {
                    issue_tile(kb_next, nxt);
                    asm volatile("cp.async.wait_group 1;\n");
                } else {
                    asm volatile("cp.async.wait_group 0;\n");
                }
                __syncwarp();

                __half2 frag[4];
                exl3_dq8<K2, CB>(s_tile[warp][cur], lane * 8, frag);
                const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&frag[0]);
                const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&frag[1]);
                const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&frag[2]);
                const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&frag[3]);

                const int kbase = kb << 4;
                const uint32_t a0 = x_lo ? *reinterpret_cast<const uint32_t*>(x_lo + kbase + tig * 2) : 0u;
                const uint32_t a2 = x_lo ? *reinterpret_cast<const uint32_t*>(x_lo + kbase + 8 + tig * 2) : 0u;
                const uint32_t a1 = x_hi ? *reinterpret_cast<const uint32_t*>(x_hi + kbase + tig * 2) : 0u;
                const uint32_t a3 = x_hi ? *reinterpret_cast<const uint32_t*>(x_hi + kbase + 8 + tig * 2) : 0u;

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(e0), "+f"(e1), "+f"(e2), "+f"(e3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi)
                );
            }
        }

        // Store all 4 Split-K warps' [m_rem, 16] partials into 4 KB smem and reduce in 1 barrier!
        if (gid < m_rem) {
            sh_red[warp][gid][tig * 2]          = d0;
            sh_red[warp][gid][tig * 2 + 1]      = d1;
            sh_red[warp][gid][8 + tig * 2]      = e0;
            sh_red[warp][gid][8 + tig * 2 + 1]  = e1;
        }
        if (gid + 8 < m_rem) {
            sh_red[warp][gid + 8][tig * 2]          = d2;
            sh_red[warp][gid + 8][tig * 2 + 1]      = d3;
            sh_red[warp][gid + 8][8 + tig * 2]      = e2;
            sh_red[warp][gid + 8][8 + tig * 2 + 1]  = e3;
        }
        __syncthreads();

        const int total_out = m_rem * 16;
        for (int idx = tid; idx < total_out; idx += 128) {
            const int ml = idx >> 4;
            const int nl = idx & 15;
            const float tot = sh_red[0][ml][nl] + sh_red[1][ml][nl]
                            + sh_red[2][ml][nl] + sh_red[3][ml][nl];
            out_inner[(size_t)slots_u[m0 + ml] * N + nb * 16 + nl] = tot;
        }
        if (m0 + 16 < cnt) __syncthreads();
    }
}

// High-bandwidth SM86 FP16 Tensor Core 2-N-Tile (`N=32`) 3-Stage `cp.async.cg` 4-way Split-K
// EXL3 Trellis Grouped GEMM specialized for speculative verify (`cnt <= 8`, `N % 32 == 0`, `K2 in {10, 12}`):
//   - Tiles `(kb, nb0)` and `(kb, nb0+1)` are contiguous in memory (`320B` @ 5-bit / `384B` @ 6-bit):
//     ONE coalesced `cp.async.cg` burst uses 20-24 lanes/warp (vs 10-12) and 3-stage pipeline keeps
//     640-768 B in flight per warp (4x+ higher latency hiding)!
//   - Loads FP16 activation `a0, a2` ONCE and reuses across BOTH N-tiles (4 MMAs/load, 2x less L1/L2)!
//   - Zero-waste `cnt <= 8` MMA accumulation (only 8 live accumulators for all 32 output cols!)
//   - Total SMEM: `s_tile[4][3][96]` (4.5 KB) + `sh_red[4][8][32]` (4 KB) = 8.5 KB -> 6 CTAs/SM!
template <int K2, int CB>
__device__ __forceinline__ void trellis_splitk_mma_n32_t8_impl(
    const uint32_t* __restrict__ packed,
    const __half* __restrict__ in_had_f16, // [total_slots, K] f16
    float* __restrict__ out_inner,         // [total_slots, N] f32
    const int* __restrict__ slots_u,       // [cnt] flat slot indices (cnt in 1..=8)
    int cnt,
    uint32_t (*s_tile)[3][96],             // [4][3][96] = 4.5 KB
    float (*sh_red)[8][32],                // [4][8][32] = 4 KB
    int N,
    int K
) {
    constexpr int NWORDS = 4 * K2;          // 40 (k2=10) or 48 (k2=12)
    constexpr int N_VEC16_2 = (2 * NWORDS) / 4; // 20 (k2=10) or 24 (k2=12) <= 32!
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..3 (4-way Split-K!)
    const int lane = tid & 31;  // 0..31
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;   // 0..3
    const int nb0 = blockIdx.x * 2;
    const int n_tiles = N >> 4;
    const int k_tiles = K >> 4;
    if (nb0 + 1 >= n_tiles || k_tiles <= 0 || cnt <= 0) return;

    const int sl_lo = (gid < cnt) ? __ldg(slots_u + gid) : -1;
    const __half* x_lo = (sl_lo >= 0) ? (in_had_f16 + (size_t)sl_lo * K) : nullptr;

    auto issue_pair = [&](int kb, int stage) {
        if (lane < N_VEC16_2) {
            const uint32_t* src = packed + ((size_t)kb * n_tiles + nb0) * NWORDS + lane * 4;
            uint32_t smem_addr = __cvta_generic_to_shared(&s_tile[warp][stage][lane * 4]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(src));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float d0 = 0.0f, d1 = 0.0f; // nb0, n = 0..7
    float e0 = 0.0f, e1 = 0.0f; // nb0, n = 8..15
    float f0 = 0.0f, f1 = 0.0f; // nb1, n = 0..7
    float g0 = 0.0f, g1 = 0.0f; // nb1, n = 8..15

    int kb_issue = warp;
    if (kb_issue < k_tiles) { issue_pair(kb_issue, 0); kb_issue += 4; }
    if (kb_issue < k_tiles) { issue_pair(kb_issue, 1); kb_issue += 4; }

    int step = 0;
    for (int kb = warp; kb < k_tiles; kb += 4, ++step) {
        const int cur = step % 3;
        if (kb_issue < k_tiles) {
            issue_pair(kb_issue, (step + 2) % 3);
            kb_issue += 4;
            asm volatile("cp.async.wait_group 2;\n");
        } else if (kb + 4 < k_tiles) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncwarp();

        const int kbase = kb << 4;
        const uint32_t a0 = x_lo ? __ldg(reinterpret_cast<const uint32_t*>(x_lo + kbase + tig * 2)) : 0u;
        const uint32_t a2 = x_lo ? __ldg(reinterpret_cast<const uint32_t*>(x_lo + kbase + 8 + tig * 2)) : 0u;

        // Tile 0 (nb0)
        {
            __half2 frag[4];
            exl3_dq8<K2, CB>(s_tile[warp][cur], lane * 8, frag);
            const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&frag[0]);
            const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&frag[1]);
            const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&frag[2]);
            const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&frag[3]);
            float j2, j3;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%10,%10};\n"
                : "+f"(d0), "+f"(d1), "=f"(j2), "=f"(j3)
                : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0_lo), "r"(b1_lo), "f"(0.0f)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%10,%10};\n"
                : "+f"(e0), "+f"(e1), "=f"(j2), "=f"(j3)
                : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0_hi), "r"(b1_hi), "f"(0.0f)
            );
        }

        // Tile 1 (nb0 + 1) — reuses exact same a0, a2!
        {
            __half2 frag[4];
            exl3_dq8<K2, CB>(s_tile[warp][cur] + NWORDS, lane * 8, frag);
            const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&frag[0]);
            const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&frag[1]);
            const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&frag[2]);
            const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&frag[3]);
            float j2, j3;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%10,%10};\n"
                : "+f"(f0), "+f"(f1), "=f"(j2), "=f"(j3)
                : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0_lo), "r"(b1_lo), "f"(0.0f)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%10,%10};\n"
                : "+f"(g0), "+f"(g1), "=f"(j2), "=f"(j3)
                : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0_hi), "r"(b1_hi), "f"(0.0f)
            );
        }
    }

    if (gid < cnt) {
        sh_red[warp][gid][tig * 2]          = d0;
        sh_red[warp][gid][tig * 2 + 1]      = d1;
        sh_red[warp][gid][8 + tig * 2]      = e0;
        sh_red[warp][gid][8 + tig * 2 + 1]  = e1;
        sh_red[warp][gid][16 + tig * 2]     = f0;
        sh_red[warp][gid][16 + tig * 2 + 1] = f1;
        sh_red[warp][gid][24 + tig * 2]     = g0;
        sh_red[warp][gid][24 + tig * 2 + 1] = g1;
    }
    __syncthreads();

    const int total_out = cnt * 32;
    const int col_base = nb0 * 16;
    for (int idx = tid; idx < total_out; idx += 128) {
        const int ml = idx >> 5;
        const int nl = idx & 31;
        const float tot = sh_red[0][ml][nl] + sh_red[1][ml][nl]
                        + sh_red[2][ml][nl] + sh_red[3][ml][nl];
        out_inner[(size_t)slots_u[ml] * N + col_base + nl] = tot;
    }
}

// High-throughput Prefill SM86 FP16 Tensor Core EXL3 Trellis Grouped GEMM (`N_BLK = 64, M_BLK = 64`, NO Split-K)!
//   - 4 warps own 4 adjacent 16-row N-tiles (`64` output rows/CTA) sharing ONE double-buffered
//     `s_x[2][64][16]` (4 KB) FP16 activation tile staged via 16B `cp.async` -> 4x less activation traffic!
//   - Decodes every 16x16 Trellis weight tile STRICTLY ONCE per 64 routed tokens (`8` MMAs per `exl3_dq8`!).
//   - Zero Split-K `sh_red` reduction barriers -> each warp writes its exact `float2` outputs directly!
//   - Automatic hot-expert `M`-splitting via `blockIdx.z` (`gridDim.z = 4`) eliminates Zipf tail stragglers!
template <int K2, int CB>
__device__ __forceinline__ void trellis_n64_mma_prefill64_impl(
    const uint32_t* __restrict__ packed,
    const __half* __restrict__ in_had_f16, // [total_slots, K] f16
    float* __restrict__ out_inner,         // [total_slots, N] f32
    const int* __restrict__ slots_u,       // [cnt] flat slot indices
    int cnt,
    uint32_t (*s_tile)[2][48],             // [4][2][48] = 1.5 KB
    __half (*s_x)[64][16],                 // [2][64][16] = 4 KB
    int* s_slots,                          // [64] = 256 B
    int N,
    int K
) {
    constexpr int NWORDS = 4 * K2;
    constexpr int N_VEC16 = NWORDS / 4;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..3 -> 4 adjacent N-tiles (64 output rows!)
    const int lane = tid & 31;  // 0..31
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;   // 0..3
    const int nb = blockIdx.x * 4 + warp;
    const int n_tiles = N >> 4;
    const int k_tiles = K >> 4;
    if (k_tiles <= 0 || cnt <= 0) return;

    const int m_start = (int)blockIdx.z * 64;
    if (m_start >= cnt) return;
    const int m_stride = (int)gridDim.z * 64;
    const int x_row = tid >> 1;      // 0..63
    const int x_hcol = (tid & 1) << 3; // 0 or 8 (__half)

    for (int m0 = m_start; m0 < cnt; m0 += m_stride) {
        const int m_rem = min(64, cnt - m0);
        if (tid < m_rem) {
            s_slots[tid] = slots_u[m0 + tid];
        }
        __syncthreads();

        auto issue_kb = [&](int kb, int stage) {
            if (nb < n_tiles && lane < N_VEC16) {
                const uint32_t* src = packed + ((size_t)kb * n_tiles + nb) * NWORDS + lane * 4;
                const uint32_t smem_addr = __cvta_generic_to_shared(&s_tile[warp][stage][lane * 4]);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(src));
            }
            if (x_row < m_rem) {
                const __half* xsrc = in_had_f16 + (size_t)s_slots[x_row] * K + (kb << 4) + x_hcol;
                const uint32_t xdst = __cvta_generic_to_shared(&s_x[stage][x_row][x_hcol]);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(xdst), "l"(xsrc));
            } else {
                *reinterpret_cast<uint4*>(&s_x[stage][x_row][x_hcol]) = make_uint4(0u, 0u, 0u, 0u);
            }
            asm volatile("cp.async.commit_group;\n");
        };

        float d[4][4];
        float e[4][4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
            e[mt][0] = 0.0f; e[mt][1] = 0.0f; e[mt][2] = 0.0f; e[mt][3] = 0.0f;
        }

        issue_kb(0, 0);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (k_tiles > 1) issue_kb(1, 1);

        for (int kb = 0; kb < k_tiles; ++kb) {
            const int cur = kb & 1;

            if (nb < n_tiles) {
                __half2 frag[4];
                exl3_dq8<K2, CB>(s_tile[warp][cur], lane * 8, frag);
                const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&frag[0]);
                const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&frag[1]);
                const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&frag[2]);
                const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&frag[3]);

#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int m_base = mt * 16;
                    if (m_base < m_rem) {
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][m_base + gid][tig * 2]);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][m_base + gid + 8][tig * 2]);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][m_base + gid][8 + tig * 2]);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][m_base + gid + 8][8 + tig * 2]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(d[mt][0]), "+f"(d[mt][1]), "+f"(d[mt][2]), "+f"(d[mt][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo)
                        );
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(e[mt][0]), "+f"(e[mt][1]), "+f"(e[mt][2]), "+f"(e[mt][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi)
                        );
                    }
                }
            }

            if (kb + 1 < k_tiles) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                if (kb + 2 < k_tiles) issue_kb(kb + 2, cur);
            }
        }

        // Direct coalesced `float2` stores (ZERO `sh_red`, ZERO epilogue barrier!)
        if (nb < n_tiles) {
            const int col_base = nb * 16;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int m_lo = mt * 16 + gid;
                const int m_hi = m_lo + 8;
                if (m_lo < m_rem) {
                    float* dst = out_inner + (size_t)s_slots[m_lo] * N + col_base;
                    *reinterpret_cast<float2*>(dst + tig * 2) = make_float2(d[mt][0], d[mt][1]);
                    *reinterpret_cast<float2*>(dst + 8 + tig * 2) = make_float2(e[mt][0], e[mt][1]);
                }
                if (m_hi < m_rem) {
                    float* dst = out_inner + (size_t)s_slots[m_hi] * N + col_base;
                    *reinterpret_cast<float2*>(dst + tig * 2) = make_float2(d[mt][2], d[mt][3]);
                    *reinterpret_cast<float2*>(dst + 8 + tig * 2) = make_float2(e[mt][2], e[mt][3]);
                }
            }
        }
        if (m0 + m_stride < cnt) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128) trellis_gemv_inner(
    const uint32_t* __restrict__ packed,
    const float* __restrict__ x_had,
    float* __restrict__ y_inner,
    int N,
    int K,
    int T,
    int ldx,
    int ldy,
    int k2,
    int cb
) {
    __shared__ __align__(16) uint32_t s_tile[4][2][48];
#define DISPATCH_CB(K2V) \
    if (T == 1) { \
        if (cb == 2) trellis_gemv_inner_impl<K2V, 2, 1>(packed, x_had, y_inner, s_tile, N, K, 1, ldx, ldy); \
        else if (cb == 1) trellis_gemv_inner_impl<K2V, 1, 1>(packed, x_had, y_inner, s_tile, N, K, 1, ldx, ldy); \
        else trellis_gemv_inner_impl<K2V, 0, 1>(packed, x_had, y_inner, s_tile, N, K, 1, ldx, ldy); \
    } else if (T <= 8) { \
        if (cb == 2) trellis_gemv_inner_impl<K2V, 2, 8>(packed, x_had, y_inner, s_tile, N, K, T, ldx, ldy); \
        else if (cb == 1) trellis_gemv_inner_impl<K2V, 1, 8>(packed, x_had, y_inner, s_tile, N, K, T, ldx, ldy); \
        else trellis_gemv_inner_impl<K2V, 0, 8>(packed, x_had, y_inner, s_tile, N, K, T, ldx, ldy); \
    } else { \
        if (cb == 2) trellis_gemv_inner_impl<K2V, 2, 16>(packed, x_had, y_inner, s_tile, N, K, T, ldx, ldy); \
        else if (cb == 1) trellis_gemv_inner_impl<K2V, 1, 16>(packed, x_had, y_inner, s_tile, N, K, T, ldx, ldy); \
        else trellis_gemv_inner_impl<K2V, 0, 16>(packed, x_had, y_inner, s_tile, N, K, T, ldx, ldy); \
    }

    if (k2 == 4)       { DISPATCH_CB(4); }
    else if (k2 == 6)  { DISPATCH_CB(6); }
    else if (k2 == 8)  { DISPATCH_CB(8); }
    else if (k2 == 9)  { DISPATCH_CB(9); }
    else if (k2 == 10) { DISPATCH_CB(10); }
    else if (k2 == 11) { DISPATCH_CB(11); }
    else if (k2 == 12) { DISPATCH_CB(12); }
#undef DISPATCH_CB
}
