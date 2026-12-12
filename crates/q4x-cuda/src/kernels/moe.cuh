// Qwen4-35B-A3B Routed MoE + Asymmetric Dual-GPU Zero-Copy Exchange + Shared Expert Combine.
//
// Exact architecture (verified against qwen4exp.cpp & config.json):
//   - 256 experts, top-8 per token by default (`softmax(gate(x))` -> top-8 -> renormalize `w_j /= sum(w)`).
//   - Each expert: `gate_up_proj [1024, 2048]` (first 512 rows = gate, next 512 rows = up),
//     `h = silu(gate) * up` (`[512]`), `down_proj [2048, 512]`, weighted sum `sum_j w_j * down(h)`.
//   - Shared expert (GPU0): `sh = down(silu(gate(x)) * up(x)) * sigmoid(shared_expert_gate(x))`.
//   - Zero-copy GPU0 <-> GPU1 exchange (validated 24.2 us @ 4KB, 37.5 us @ 32KB on .102):
//       1. GPU0 runs `router_topk_publish`: computes softmax -> top-k in registers, writes
//          `sel[T, MOE_K]`, `wts[T, MOE_K]`, `ntok = T`, and `x_bf16[T, 2048]` directly to WC mapped host
//          memory (if `xch_x_bf16 != nullptr`), then `cuStreamWriteValue32_v2(ROUTE, seq)`.
//       2. GPU1 (woken by `cuStreamWaitValue32_v2(ROUTE, seq)`) runs `moe_gu_*` + `moe_down_*`
//          over its resident subset of the `T*MOE_K` active expert slots, writing `[T, 2048]` FP32
//          partial sum directly to `xch_y_gpu1` in WC mapped host memory, then raises `GPU1`.
//       3. Simultaneously GPU0 runs shared expert + its own resident experts, waits on `GPU1`,
//          and runs `moe_combine_hc`: `streams[t, c, d] += post[t, c] * (y_gpu0 + y_gpu1 + y_sh)`!
//
// Supports ALL weight formats seamlessly via per-expert `ExpertSlot` residency table:
//   - fmt == 0: Planar Q8_0 (`qs` + `d`)
//   - fmt == 1: EXL3 Trellis (`packed` + `suh` + `svh`, with `k2` and `cb` per-expert!)
//   - fmt == 2: INT4_G128 (`qweight` + `scales` + optional `zeros`)
//   - fmt == 3: BF16 (`w_bf16`, for golden parity testing!)
#pragma once

#include "common.cuh"
#include "trellis.cuh"

constexpr int MOE_E = 256;
constexpr int MOE_TRAIN_K = 8;
#ifdef Q4X_EXPANDED_ROUTING
constexpr int MOE_K = 16;
#else
constexpr int MOE_K = MOE_TRAIN_K;
#endif
static_assert(Q4X_MAXT * MOE_K <= 256, "fixed-stride grouping loads one slot per thread");

// token_alpha: softmax(top-r) * mass(top-r)/mass(top-8) simplifies to
// exp(logit - max) / sum(top-8 exps). Keep the original eight coefficients
// even when emitting ranks 9..16. The shared expert has its own sigmoid.
__device__ __forceinline__ float routed_denominator(float raw, int lane) {
    if constexpr (MOE_K > MOE_TRAIN_K) {
        raw = lane < MOE_TRAIN_K ? raw : 0.0f;
    }
    return fmaxf(warp_sum(raw), 1e-30f);
}
constexpr int MOE_INTER = 512;

// Per-expert residency descriptor (64 bytes, 8-byte aligned; mirrors Rust `#[repr(C)] ExpertSlot`).
// `gu_ptr == 0` means expert is NOT resident on this GPU (skip immediately in 1 cycle!).
struct ExpertSlot {
    uint64_t gu_ptr;      // gate_up weight base (qs / trellis / qweight / bf16)
    uint64_t gu_aux1;     // gate_up scales (d / suh / scales)
    uint64_t gu_aux2;     // gate_up extra (0 / svh / zeros)
    uint64_t dn_ptr;      // down weight base
    uint64_t dn_aux1;     // down scales (d / suh / scales)
    uint64_t dn_aux2;     // down extra (0 / svh / zeros)
    int32_t  gu_fmt;      // 0=Q8R, 1=TRELLIS, 2=INT4_G128, 3=BF16
    int32_t  dn_fmt;      // 0=Q8R, 1=TRELLIS, 2=INT4_G128, 3=BF16
    int32_t  gu_k2;       // Trellis k2 (8..12)
    int32_t  dn_k2;       // Trellis k2 (8..12)
    int32_t  cb;          // Trellis codebook (0=3inst, 1=mcg, 2=mul1)
    int32_t  _pad;
};

// Ultra-fast 1-warp Top-K Router on raw logits (`8 expf` instead of `256`, ZERO `__syncthreads()`,
// unrolled register mask avoids local spill — Strata `topk_256x8_warp`) + parallel warps 1..7
// zero-copy WC mapped exchange publish of `x_bf16[T, 2048]`!
// grid (T), block 256 (warp 0 = top-k router, warps 1..7 = coalesced x_f32 -> xch_x_bf16 copy!)
extern "C" __global__ void __launch_bounds__(256) router_topk_publish(
    const float* __restrict__ router_logits, // [k_splits, T, 256]
    const float* __restrict__ x_f32,         // [T, 2048] (optional if xch_x_bf16 == nullptr)
    int* __restrict__ sel_dev,               // [T, MOE_K]
    float* __restrict__ wts_dev,             // [T, MOE_K]
    int* __restrict__ xch_ntok,              // mapped host or nullptr
    int* __restrict__ xch_sel,               // mapped host [T, MOE_K] or nullptr
    float* __restrict__ xch_wts,             // mapped host [T, MOE_K] or nullptr
    uint16_t* __restrict__ xch_x_bf16,       // mapped host [T, 2048] or nullptr
    float* __restrict__ sh_scalar,           // [k_splits, T] reduced in-place into [0..T) if k_splits > 1
    int T,
    int D,
    int k_splits
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255

    if (tid < 32) {
        // Warp 0: exact Top-8 directly on raw logits (exp is monotonic; 1/sum_all cancels in top-8 renorm!)
        const int lane = tid;
        if (k_splits == 4 && sh_scalar && lane == 0) {
            sh_scalar[t] = (__ldg(&sh_scalar[t]) + __ldg(&sh_scalar[(size_t)T + t]))
                         + (__ldg(&sh_scalar[(size_t)(2 * T) + t]) + __ldg(&sh_scalar[(size_t)(3 * T) + t]));
        } else if (k_splits > 1 && sh_scalar && lane == 0) {
            float ss = sh_scalar[t];
            for (int sp = 1; sp < k_splits; ++sp) ss += sh_scalar[(size_t)sp * T + t];
            sh_scalar[t] = ss;
        }
        float vals[8];
        if (k_splits == 4) {
            const float* r0 = router_logits + (size_t)t * MOE_E;
            const float* r1 = router_logits + (size_t)(T + t) * MOE_E;
            const float* r2 = router_logits + (size_t)(2 * T + t) * MOE_E;
            const float* r3 = router_logits + (size_t)(3 * T + t) * MOE_E;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int col = lane + i * 32;
                const float v = (__ldg(&r0[col]) + __ldg(&r1[col])) + (__ldg(&r2[col]) + __ldg(&r3[col]));
                vals[i] = __isnanf(v) ? -3.402823466e+38f : v;
            }
        } else {
            const float* row = router_logits + (size_t)t * MOE_E;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int col = lane + i * 32;
                float v = __ldg(&row[col]);
                for (int sp = 1; sp < k_splits; ++sp) {
                    v += __ldg(&router_logits[(size_t)(sp * T + t) * MOE_E + col]);
                }
                vals[i] = __isnanf(v) ? -3.402823466e+38f : v;
            }
        }
        float sel_logit = -3.402823466e+38f;
        float top0_logit = -3.402823466e+38f;
        int sel_eid = 0;
#pragma unroll
        for (int rank = 0; rank < MOE_K; ++rank) {
            float best = vals[0];
            int expert = lane;
#pragma unroll
            for (int i = 1; i < 8; ++i) {
                if (vals[i] > best) {
                    best = vals[i];
                    expert = lane + i * 32;
                }
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, mask);
                const int oi = __shfl_xor_sync(0xffffffffu, expert, mask);
                if (ov > best || (ov == best && oi < expert)) {
                    best = ov;
                    expert = oi;
                }
            }
            if (rank == 0) top0_logit = best;
            if ((expert & 31) == lane) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (lane + i * 32 == expert) vals[i] = -INFINITY;
                }
            }
            if (rank == lane) {
                sel_logit = best;
                sel_eid = expert;
            }
        }
        // Only MOE_K expf() instead of 256!
        const float w_raw = (lane < MOE_K) ? __expf(sel_logit - top0_logit) : 0.0f;
        const float w_sum = routed_denominator(w_raw, lane);
        if (lane < MOE_K) {
            const float w_norm = __fdividef(w_raw, w_sum);
            sel_dev[(size_t)t * MOE_K + lane] = sel_eid;
            wts_dev[(size_t)t * MOE_K + lane] = w_norm;
            if (xch_sel && xch_wts) {
                xch_sel[(size_t)t * MOE_K + lane] = sel_eid;
                xch_wts[(size_t)t * MOE_K + lane] = w_norm;
            }
        }
        if (t == 0 && lane == 0 && xch_ntok) {
            *xch_ntok = T;
        }
    } else if (xch_x_bf16) {
        // Warps 1..7 (224 threads) blast x_f32 -> xch_x_bf16 using coalesced float4 loads + uint2 (4x BF16) WC stores!
        const int copy_tid = tid - 32;
        const float4* xt4 = reinterpret_cast<const float4*>(x_f32 + (size_t)t * D);
        uint2* dst2 = reinterpret_cast<uint2*>(xch_x_bf16 + (size_t)t * D);
        const int n4 = D >> 2;
        for (int i = copy_tid; i < n4; i += 224) {
            const float4 v = xt4[i];
            const uint32_t b0 = (uint32_t)f32_to_bf16(v.x) | ((uint32_t)f32_to_bf16(v.y) << 16);
            const uint32_t b1 = (uint32_t)f32_to_bf16(v.z) | ((uint32_t)f32_to_bf16(v.w) << 16);
            dst2[i] = make_uint2(b0, b1);
        }
    }
}

// Prefill Block-32 Q8 Router + Zero-Copy WC Publish (`T >= 64`):
//   Cuts GPU0 -> GPU1 PCIe 3.0 x4 activation transfer in HALF (`8.0 MB` BF16 -> `4.25 MB` Q8_0)!
//   Layout inside `xch_x_q8` buffer: `qs [T, D] i8` followed at `T * D` by `d [T, D/32] f16`!
// grid (T), block 256 (warp 0 = top-k router, warps 1..7 = coalesced block-32 Q8 quant + WC stores!)
extern "C" __global__ void __launch_bounds__(256) router_topk_publish_q8(
    const float* __restrict__ router_logits, // [k_splits, T, 256]
    const float* __restrict__ x_f32,         // [T, 2048]
    int* __restrict__ sel_dev,               // [T, MOE_K]
    float* __restrict__ wts_dev,             // [T, MOE_K]
    int* __restrict__ xch_ntok,
    int* __restrict__ xch_sel,
    float* __restrict__ xch_wts,
    int8_t* __restrict__ xch_x_q8,           // mapped host: [T, D] i8
    __half* __restrict__ xch_x_d,            // mapped host: [T, D/32] f16
    float* __restrict__ sh_scalar,           // [k_splits, T] reduced in-place if k_splits > 1
    int T,
    int D,
    int k_splits
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (warp == 0) {
        if (k_splits == 4 && sh_scalar && lane == 0) {
            sh_scalar[t] = (__ldg(&sh_scalar[t]) + __ldg(&sh_scalar[(size_t)T + t]))
                         + (__ldg(&sh_scalar[(size_t)(2 * T) + t]) + __ldg(&sh_scalar[(size_t)(3 * T) + t]));
        } else if (k_splits > 1 && sh_scalar && lane == 0) {
            float ss = sh_scalar[t];
            for (int sp = 1; sp < k_splits; ++sp) ss += sh_scalar[(size_t)sp * T + t];
            sh_scalar[t] = ss;
        }
        float vals[8];
        if (k_splits == 4) {
            const float* r0 = router_logits + (size_t)t * MOE_E;
            const float* r1 = router_logits + (size_t)(T + t) * MOE_E;
            const float* r2 = router_logits + (size_t)(2 * T + t) * MOE_E;
            const float* r3 = router_logits + (size_t)(3 * T + t) * MOE_E;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int col = lane + i * 32;
                const float v = (__ldg(&r0[col]) + __ldg(&r1[col])) + (__ldg(&r2[col]) + __ldg(&r3[col]));
                vals[i] = __isnanf(v) ? -3.402823466e+38f : v;
            }
        } else {
            const float* row = router_logits + (size_t)t * MOE_E;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int col = lane + i * 32;
                float v = __ldg(&row[col]);
                for (int sp = 1; sp < k_splits; ++sp) {
                    v += __ldg(&router_logits[(size_t)(sp * T + t) * MOE_E + col]);
                }
                vals[i] = __isnanf(v) ? -3.402823466e+38f : v;
            }
        }
        float sel_logit = -3.402823466e+38f;
        float top0_logit = -3.402823466e+38f;
        int sel_eid = 0;
#pragma unroll
        for (int rank = 0; rank < MOE_K; ++rank) {
            float best = vals[0];
            int expert = lane;
#pragma unroll
            for (int i = 1; i < 8; ++i) {
                if (vals[i] > best) {
                    best = vals[i];
                    expert = lane + i * 32;
                }
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, mask);
                const int oi = __shfl_xor_sync(0xffffffffu, expert, mask);
                if (ov > best || (ov == best && oi < expert)) {
                    best = ov;
                    expert = oi;
                }
            }
            if (rank == 0) top0_logit = best;
            if ((expert & 31) == lane) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (lane + i * 32 == expert) vals[i] = -INFINITY;
                }
            }
            if (rank == lane) {
                sel_logit = best;
                sel_eid = expert;
            }
        }
        const float w_raw = (lane < MOE_K) ? __expf(sel_logit - top0_logit) : 0.0f;
        const float w_sum = routed_denominator(w_raw, lane);
        if (lane < MOE_K) {
            const float w_norm = __fdividef(w_raw, w_sum);
            sel_dev[(size_t)t * MOE_K + lane] = sel_eid;
            wts_dev[(size_t)t * MOE_K + lane] = w_norm;
            if (xch_sel && xch_wts) {
                xch_sel[(size_t)t * MOE_K + lane] = sel_eid;
                xch_wts[(size_t)t * MOE_K + lane] = w_norm;
            }
        }
        if (t == 0 && lane == 0 && xch_ntok) *xch_ntok = T;
    } else {
        // Warps 1..7: each warp processes 128-element chunks (`4` block-32 groups: 8 lanes/group, 4 elems/lane!)
        // 32 lanes x 4 bytes = 128B coalesced WC store per warp!
        const int n_chunks128 = D >> 7;
        const float4* xt4 = reinterpret_cast<const float4*>(x_f32 + (size_t)t * D);
        uint32_t* dst_q = reinterpret_cast<uint32_t*>(xch_x_q8 + (size_t)t * D);
        __half* dst_d = xch_x_d + (size_t)t * (D >> 5);
        for (int ch = warp - 1; ch < n_chunks128; ch += 7) {
            const int idx4 = ch * 32 + lane;
            const float4 v = xt4[idx4];
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            const float sc = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? __fdividef(127.0f, amax) : 0.0f;
            const int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
            const int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
            const int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
            const uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0)
                                  | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                                  | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                                  | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
            dst_q[idx4] = packed;
            if ((lane & 7) == 0) {
                dst_d[ch * 4 + (lane >> 3)] = __float2half_rn(sc);
            }
        }
    }
}

// Parallel T-CTA Decode (`T <= 8`) Top-K Router + Zero-Copy WC Publish (BF16 or Q8) + INLINE ROUTE FLAG!
// Launches `T` CTAs in parallel (1 CTA/token: warp 0 = top-k router, warps 1..7 = coalesced WC blast),
// then last CTA issues `__threadfence_system(); *route_flag = flag_val;` — full 8-SM PCIe blast (~5.7 us)
// AND zero `cuStreamWriteValue32` CUDA Graph bubble (`route_gap = 3.8 us` instead of `149 us`)!
// grid (T), block 256
extern "C" __global__ void __launch_bounds__(256) router_topk_publish_t8_inline(
    const float* __restrict__ router_logits, // [k_splits, T, 256]
    const float* __restrict__ x_f32,         // [T, 2048]
    int* __restrict__ sel_dev,               // [T, MOE_K]
    float* __restrict__ wts_dev,             // [T, MOE_K]
    int* __restrict__ xch_ntok,              // mapped host
    int* __restrict__ xch_sel,               // mapped host [T, MOE_K]
    float* __restrict__ xch_wts,             // mapped host [T, MOE_K]
    uint16_t* __restrict__ xch_x_bf16,       // mapped host [T, 2048] bf16 (if use_q8 == 0)
    int8_t* __restrict__ xch_x_q8,           // mapped host [T, 2048] i8 (if use_q8 == 1)
    __half* __restrict__ xch_x_d,            // mapped host [T, 64] f16 (if use_q8 == 1)
    float* __restrict__ sh_scalar,           // [k_splits, T] reduced in-place if k_splits > 1
    int* __restrict__ done_cnt,              // [1] device counter (zero-init)
    volatile uint32_t* __restrict__ route_flag,
    const int* __restrict__ active_t_dev,    // optional [1] device active token count (VL1 cutoff, <= T)
    uint32_t flag_val,
    int T,
    int D,
    int k_splits,
    int use_q8
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int active_t = (active_t_dev != nullptr) ? max(1, min(T, __ldg(active_t_dev))) : T;

    if (t >= active_t) {
        if (warp == 0 && lane < MOE_K) {
            sel_dev[(size_t)t * MOE_K + lane] = -1;
            wts_dev[(size_t)t * MOE_K + lane] = 0.0f;
            if (xch_sel && xch_wts) {
                xch_sel[(size_t)t * MOE_K + lane] = -1;
                xch_wts[(size_t)t * MOE_K + lane] = 0.0f;
            }
        }
        __syncthreads();
        if (tid == 0 && route_flag && done_cnt) {
            __threadfence_system();
            if (atomicAdd(done_cnt, 1) == (int)gridDim.x - 1) {
                atomicExch(done_cnt, 0);
                *route_flag = flag_val;
                __threadfence_system();
            }
        }
        return;
    }

    if (warp == 0) {
        if (k_splits == 4 && sh_scalar && lane == 0) {
            sh_scalar[t] = (__ldg(&sh_scalar[t]) + __ldg(&sh_scalar[(size_t)T + t]))
                         + (__ldg(&sh_scalar[(size_t)(2 * T) + t]) + __ldg(&sh_scalar[(size_t)(3 * T) + t]));
        } else if (k_splits > 1 && sh_scalar && lane == 0) {
            float ss = sh_scalar[t];
            for (int sp = 1; sp < k_splits; ++sp) ss += sh_scalar[(size_t)sp * T + t];
            sh_scalar[t] = ss;
        }
        float vals[8];
        if (k_splits == 4) {
            const float* r0 = router_logits + (size_t)t * MOE_E;
            const float* r1 = router_logits + (size_t)(T + t) * MOE_E;
            const float* r2 = router_logits + (size_t)(2 * T + t) * MOE_E;
            const float* r3 = router_logits + (size_t)(3 * T + t) * MOE_E;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int col = lane + i * 32;
                const float v = (__ldg(&r0[col]) + __ldg(&r1[col])) + (__ldg(&r2[col]) + __ldg(&r3[col]));
                vals[i] = __isnanf(v) ? -3.402823466e+38f : v;
            }
        } else {
            const float* row = router_logits + (size_t)t * MOE_E;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int col = lane + i * 32;
                float v = __ldg(&row[col]);
                for (int sp = 1; sp < k_splits; ++sp) {
                    v += __ldg(&router_logits[(size_t)(sp * T + t) * MOE_E + col]);
                }
                vals[i] = __isnanf(v) ? -3.402823466e+38f : v;
            }
        }
        float sel_logit = -3.402823466e+38f;
        float top0_logit = -3.402823466e+38f;
        int sel_eid = 0;
#pragma unroll
        for (int rank = 0; rank < MOE_K; ++rank) {
            float best = vals[0];
            int expert = lane;
#pragma unroll
            for (int i = 1; i < 8; ++i) {
                if (vals[i] > best) {
                    best = vals[i];
                    expert = lane + i * 32;
                }
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, mask);
                const int oi = __shfl_xor_sync(0xffffffffu, expert, mask);
                if (ov > best || (ov == best && oi < expert)) {
                    best = ov;
                    expert = oi;
                }
            }
            if (rank == 0) top0_logit = best;
            if ((expert & 31) == lane) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (lane + i * 32 == expert) vals[i] = -INFINITY;
                }
            }
            if (rank == lane) {
                sel_logit = best;
                sel_eid = expert;
            }
        }
        const float w_raw = (lane < MOE_K) ? __expf(sel_logit - top0_logit) : 0.0f;
        const float w_sum = routed_denominator(w_raw, lane);
        if (lane < MOE_K) {
            const float w_norm = __fdividef(w_raw, w_sum);
            sel_dev[(size_t)t * MOE_K + lane] = sel_eid;
            wts_dev[(size_t)t * MOE_K + lane] = w_norm;
            if (xch_sel && xch_wts) {
                xch_sel[(size_t)t * MOE_K + lane] = sel_eid;
                xch_wts[(size_t)t * MOE_K + lane] = w_norm;
            }
        }
        if (t == 0 && lane == 0 && xch_ntok) *xch_ntok = active_t;
    } else if (use_q8 && xch_x_q8 && xch_x_d) {
        const int n_chunks128 = D >> 7;
        const float4* xt4 = reinterpret_cast<const float4*>(x_f32 + (size_t)t * D);
        uint32_t* dst_q = reinterpret_cast<uint32_t*>(xch_x_q8 + (size_t)t * D);
        __half* dst_d = xch_x_d + (size_t)t * (D >> 5);
        for (int ch = warp - 1; ch < n_chunks128; ch += 7) {
            const int idx4 = ch * 32 + lane;
            const float4 v = xt4[idx4];
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            const float sc = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? __fdividef(127.0f, amax) : 0.0f;
            const int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
            const int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
            const int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
            dst_q[idx4] = ((uint32_t)(uint8_t)(int8_t)q0)
                        | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                        | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                        | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
            if ((lane & 7) == 0) {
                dst_d[ch * 4 + (lane >> 3)] = __float2half_rn(sc);
            }
        }
    } else if (xch_x_bf16) {
        const int copy_tid = tid - 32;
        const float4* xt4 = reinterpret_cast<const float4*>(x_f32 + (size_t)t * D);
        uint2* dst2 = reinterpret_cast<uint2*>(xch_x_bf16 + (size_t)t * D);
        const int n4 = D >> 2;
        for (int i = copy_tid; i < n4; i += 224) {
            const float4 v = xt4[i];
            const uint32_t b0 = (uint32_t)f32_to_bf16(v.x) | ((uint32_t)f32_to_bf16(v.y) << 16);
            const uint32_t b1 = (uint32_t)f32_to_bf16(v.z) | ((uint32_t)f32_to_bf16(v.w) << 16);
            dst2[i] = make_uint2(b0, b1);
        }
    }

    __syncthreads();
    if (tid == 0 && route_flag && done_cnt) {
        __threadfence_system();
        if (atomicAdd(done_cnt, 1) == (int)gridDim.x - 1) {
            *done_cnt = 0;
            *route_flag = flag_val;
            __threadfence_system();
        }
    }
}

// GPU1 Coalesced Block-32 Q8 Unpack from mapped host memory -> GPU1 local `x_f32[T, D]` + local sel/wts!
// Cuts GPU1 PCIe 3.0 x4 read traffic in HALF (`8.0 MB` -> `4.25 MB`, saving ~100 ms/4K prefill!).
// grid (ceil((T * D / 4) / 256)), block 256
// Vectorized 128-bit `uint4` unpack of mapped Q8_0 `xch_x_q8[T, D]` + `xch_x_d[T, D/32]` -> GPU1 local `x_f32[T, D]`
// with warp-broadcast scales (32x fewer scale PCIe reads over PCIe 3.0 x4!).
// grid (ceil((T * D / 16) / 256)), block 256
extern "C" __global__ void __launch_bounds__(256) moe_unpack_x_q8(
    const int8_t* __restrict__ xch_x_q8,
    const __half* __restrict__ xch_x_d,
    float* __restrict__ x_f32,
    const int* __restrict__ xch_sel,
    const float* __restrict__ xch_wts,
    int* __restrict__ sel_local,
    float* __restrict__ wts_local,
    const int* __restrict__ xch_ntok,
    int T,
    int D
) {
    const int tid = threadIdx.x;
    if (blockIdx.x == 0 && xch_sel && sel_local) {
        const int n_meta = T * MOE_K;
        for (int i = tid; i < n_meta; i += 256) {
            sel_local[i] = xch_sel[i];
            wts_local[i] = xch_wts[i];
        }
    }
    const int eff_t = (xch_ntok != nullptr) ? max(1, min(T, __ldg(xch_ntok))) : T;
    // Each thread reads 16 consecutive int8 = 1 uint4 (half of a 32-elem Q8_0 block!) -> 512B/warp coalesced!
    // Even lanes (lane & 1 == 0) read `xch_x_d[blk]` ONCE and broadcast to odd lane via `__shfl_xor_sync(..., 1)`!
    const int idx16 = blockIdx.x * 256 + tid;
    const int n16 = (eff_t * D) >> 4;
    const int lane = tid & 31;
    const int blk = idx16 >> 1;
    float sc = 0.0f;
    if ((lane & 1) == 0 && idx16 < n16) {
        sc = __half2float(xch_x_d[blk]);
    }
    sc = __shfl_sync(0xffffffffu, sc, lane & ~1);

    if (idx16 < n16) {
        const uint4 raw = reinterpret_cast<const uint4*>(xch_x_q8)[idx16];
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
        float4* dst = reinterpret_cast<float4*>(x_f32) + idx16 * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t p = ws[j];
            dst[j] = make_float4(
                (float)(int8_t)(p & 255u) * sc,
                (float)(int8_t)((p >> 8) & 255u) * sc,
                (float)(int8_t)((p >> 16) & 255u) * sc,
                (float)(int8_t)(p >> 24) * sc
            );
        }
    }
}

// Helper: vectorized uint4 unpack of mapped `xch_x_bf16[T, D]` -> GPU1 local `x_f32[T, D]`
// AND single-pass copy of `xch_sel[T*MOE_K]` / `xch_wts[T*MOE_K]` -> GPU1 local VRAM so GPU1 never
// re-reads sel/wts over PCIe 3.0 x4 in subsequent MoE kernels!
// grid (ceil((T * D / 8) / 256)), block 256
extern "C" __global__ void __launch_bounds__(256) moe_unpack_x_bf16(
    const uint16_t* __restrict__ xch_x_bf16,
    float* __restrict__ x_f32,
    const int* __restrict__ xch_sel,
    const float* __restrict__ xch_wts,
    int* __restrict__ sel_local,
    float* __restrict__ wts_local,
    int T,
    int D
) {
    const int tid = threadIdx.x;
    if (blockIdx.x == 0 && xch_sel && sel_local) {
        const int n_meta = T * MOE_K;
        for (int i = tid; i < n_meta; i += 256) {
            sel_local[i] = xch_sel[i];
            wts_local[i] = xch_wts[i];
        }
    }
    const int idx8 = blockIdx.x * 256 + tid;
    const int n8 = (T * D) >> 3;
    if (idx8 < n8) {
        const uint4 raw = reinterpret_cast<const uint4*>(xch_x_bf16)[idx8];
        float4* dst4 = reinterpret_cast<float4*>(x_f32) + idx8 * 2;
        dst4[0] = make_float4(
            __uint_as_float(raw.x << 16),
            __uint_as_float(raw.x & 0xffff0000u),
            __uint_as_float(raw.y << 16),
            __uint_as_float(raw.y & 0xffff0000u)
        );
        dst4[1] = make_float4(
            __uint_as_float(raw.z << 16),
            __uint_as_float(raw.z & 0xffff0000u),
            __uint_as_float(raw.w << 16),
            __uint_as_float(raw.w & 0xffff0000u)
        );
    }
}

// Fused GPU1 unpack: mapped `xch_x_bf16[T, D]` -> BOTH `xq[T, D]` + `xd[T, D/32]` + local sel/wts in 1 launch!
// grid (ceil((T * (D/32)) / 4)), block 128
extern "C" __global__ void __launch_bounds__(128) moe_unpack_x_bf16_to_q8(
    const uint16_t* __restrict__ xch_x_bf16,
    int8_t* __restrict__ xq,
    float* __restrict__ xd,
    const int* __restrict__ xch_sel,
    const float* __restrict__ xch_wts,
    int* __restrict__ sel_local,
    float* __restrict__ wts_local,
    int T,
    int D
) {
    if (blockIdx.x == 0 && xch_sel && sel_local) {
        const int n_meta = T * MOE_K;
        for (int i = threadIdx.x; i < n_meta; i += 128) {
            sel_local[i] = xch_sel[i];
            wts_local[i] = xch_wts[i];
        }
    }
    const int nb_row = D >> 5;
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= T * nb_row) return;
    const float v = bf16_to_f32(xch_x_bf16[(size_t)blk * 32 + lane]);
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    q = max(-127, min(127, q));
    xq[(size_t)blk * 32 + lane] = (int8_t)q;
    if (lane == 0) xd[blk] = d;
}

// Fast `__dp4a` Q8R row dot product for MoE (4 dp4a/16 weights, ZERO I2F conversion!)
__device__ __forceinline__ float moe_row_dot_q8_dp4a(
    const int8_t* __restrict__ qr,
    const __half* __restrict__ dr,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    int K,
    int lane
) {
    float acc = 0.0f;
    for (int i = lane * 16; i < K; i += 512) {
        const int4 w_raw = *(const int4*)(qr + i);
        const int4 x_raw = *(const int4*)(xq + i);
        int isum = 0;
        isum = __dp4a(w_raw.x, x_raw.x, isum);
        isum = __dp4a(w_raw.y, x_raw.y, isum);
        isum = __dp4a(w_raw.z, x_raw.z, isum);
        isum = __dp4a(w_raw.w, x_raw.w, isum);
        const int b = i >> 5;
        acc = fmaf(__half2float(dr[b]) * xd[b], (float)isum, acc);
    }
    return warp_sum(acc);
}

// High-bandwidth `__dp4a` MoE Gate+Up+SwiGLU for Q8R (`gu_fmt == 0`), falling back cleanly for INT4/BF16!
// grid (ceil(inter / 4), MOE_K, T), block 128
extern "C" __global__ void __launch_bounds__(128) moe_gu_q8_dp4a(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ sel,
    const float* __restrict__ wts,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ h_out,
    int inter,
    int D
) {
    const int t = blockIdx.z;
    const int j = blockIdx.y;
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= inter) return;

    const int e = sel[(size_t)t * MOE_K + j];
    if (e < 0) return;
    const ExpertSlot s = tab[e];
    if (s.gu_ptr == 0 || s.gu_fmt != 0) return;

    const int8_t* xqt = xq + (size_t)t * D;
    const float* xdt = xd + (size_t)t * (D >> 5);
    const int8_t* qs = reinterpret_cast<const int8_t*>(s.gu_ptr);
    const __half* ds = reinterpret_cast<const __half*>(s.gu_aux1);

    const int8_t* qg = qs + (size_t)r * D;
    const __half* dg = ds + (size_t)r * (D >> 5);
    const int8_t* qu = qs + (size_t)(r + inter) * D;
    const __half* du = ds + (size_t)(r + inter) * (D >> 5);

    // Single-pass fused gate+up dot product: loads x_raw ONCE & puts gate+up int4 loads in flight together!
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int i = lane * 16; i < D; i += 512) {
        const int4 wg = *(const int4*)(qg + i);
        const int4 wu = *(const int4*)(qu + i);
        const int4 xr = *(const int4*)(xqt + i);
        const int b = i >> 5;
        const float xsc = xdt[b];
        int ig = 0, iu = 0;
        ig = __dp4a(wg.x, xr.x, ig);
        ig = __dp4a(wg.y, xr.y, ig);
        ig = __dp4a(wg.z, xr.z, ig);
        ig = __dp4a(wg.w, xr.w, ig);
        iu = __dp4a(wu.x, xr.x, iu);
        iu = __dp4a(wu.y, xr.y, iu);
        iu = __dp4a(wu.z, xr.z, iu);
        iu = __dp4a(wu.w, xr.w, iu);
        acc_g = fmaf(__half2float(dg[b]) * xsc, (float)ig, acc_g);
        acc_u = fmaf(__half2float(du[b]) * xsc, (float)iu, acc_u);
    }
    const float g = warp_sum(acc_g);
    const float u = warp_sum(acc_u);
    if (lane == 0) {
        const float w = wts[(size_t)t * MOE_K + j];
        h_out[((size_t)t * MOE_K + j) * inter + r] = siluf(g) * u * w;
    }
}

// High-bandwidth `__dp4a` MoE Down + Sum for Q8R (`dn_fmt == 0`)!
// Hoists warp_sum outside j=0..7 and coalesces 4 warps into a single 16-byte float4 store
// (4x fewer PCIe write TLPs when GPU1 writes directly to WC mapped host memory!).
// grid (ceil(D / 4), T), block 128
extern "C" __global__ void __launch_bounds__(128) moe_down_q8_dp4a(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ sel,
    const int8_t* __restrict__ hq,
    const float* __restrict__ hd,
    float* __restrict__ y_out,
    int inter,
    int D
) {
    __shared__ float sh_y[4];
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;

    const int nb_i = inter >> 5;
    float acc = 0.0f;
    if (r < D) {
        for (int j = 0; j < MOE_K; ++j) {
            const int e = sel[(size_t)t * MOE_K + j];
            if (e < 0) continue;
            const ExpertSlot s = tab[e];
            if (s.dn_ptr == 0 || s.dn_fmt != 0) continue;
            const int8_t* qs = reinterpret_cast<const int8_t*>(s.dn_ptr) + (size_t)r * inter;
            const __half* ds = reinterpret_cast<const __half*>(s.dn_aux1) + (size_t)r * nb_i;
            const size_t slot_idx = (size_t)t * MOE_K + j;
            const int8_t* xq = hq + slot_idx * inter;
            const float* xd = hd + slot_idx * nb_i;
            for (int i = lane * 16; i < inter; i += 512) {
                const int4 w_raw = *(const int4*)(qs + i);
                const int4 x_raw = *(const int4*)(xq + i);
                int isum = 0;
                isum = __dp4a(w_raw.x, x_raw.x, isum);
                isum = __dp4a(w_raw.y, x_raw.y, isum);
                isum = __dp4a(w_raw.z, x_raw.z, isum);
                isum = __dp4a(w_raw.w, x_raw.w, isum);
                const int b = i >> 5;
                acc = fmaf(__half2float(ds[b]) * xd[b], (float)isum, acc);
            }
        }
    }
    const float sum = warp_sum(acc);
    if (lane == 0) sh_y[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        const int r0 = blockIdx.x * 4;
        if (r0 + 4 <= D) {
            *reinterpret_cast<float4*>(y_out + (size_t)t * D + r0) =
                make_float4(sh_y[0], sh_y[1], sh_y[2], sh_y[3]);
        } else {
            for (int k = 0; k < D - r0; ++k) y_out[(size_t)t * D + r0 + k] = sh_y[k];
        }
    }
}

// Helper dot product of one row (K weights) for Q8R / INT4_G128 / BF16 inside MoE kernels
__device__ __forceinline__ float moe_row_dot_warp(
    int fmt,
    uint64_t w_ptr,
    uint64_t aux1,
    uint64_t aux2,
    int row,
    const float* __restrict__ x,
    int K,
    int lane
) {
    float acc = 0.0f;
    if (fmt == 0) {
        // Planar Q8_0 (`qs [rows, K]`, `d [rows, K/32]`)
        const int8_t* qr = reinterpret_cast<const int8_t*>(w_ptr) + (size_t)row * K;
        const __half* dr = reinterpret_cast<const __half*>(aux1) + (size_t)row * (K >> 5);
        for (int i = lane * 16; i < K; i += 512) {
            const int4 raw = *(const int4*)(qr + i);
            const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
            const float sc = __half2float(dr[i >> 5]);
            const float4* xp = reinterpret_cast<const float4*>(x + i);
            float4 a = xp[0], b = xp[1], c = xp[2], e = xp[3];
            float s = (float)q[0] * a.x + (float)q[1] * a.y + (float)q[2] * a.z + (float)q[3] * a.w
                    + (float)q[4] * b.x + (float)q[5] * b.y + (float)q[6] * b.z + (float)q[7] * b.w
                    + (float)q[8] * c.x + (float)q[9] * c.y + (float)q[10] * c.z + (float)q[11] * c.w
                    + (float)q[12] * e.x + (float)q[13] * e.y + (float)q[14] * e.z + (float)q[15] * e.w;
            acc = fmaf(sc, s, acc);
        }
    } else if (fmt == 2) {
        // INT4_G128
        const uint8_t* wr = reinterpret_cast<const uint8_t*>(w_ptr) + (size_t)row * (K >> 1);
        const __half* sr = reinterpret_cast<const __half*>(aux1) + (size_t)row * (K >> 7);
        const __half* zr = aux2 ? (reinterpret_cast<const __half*>(aux2) + (size_t)row * (K >> 7)) : nullptr;
        for (int i = lane * 16; i < K; i += 512) {
            const uint2 raw = *(const uint2*)(wr + (i >> 1));
            const uint8_t* b = reinterpret_cast<const uint8_t*>(&raw);
            const int g = i >> 7;
            const float sc = __half2float(sr[g]);
            const float zp = zr ? __half2float(zr[g]) : 8.0f;
            const float4* xp = reinterpret_cast<const float4*>(x + i);
            float4 a = xp[0], bv = xp[1], c = xp[2], e = xp[3];
            float s = ((float)(b[0] & 0xf) - zp) * a.x + ((float)(b[0] >> 4) - zp) * a.y
                    + ((float)(b[1] & 0xf) - zp) * a.z + ((float)(b[1] >> 4) - zp) * a.w
                    + ((float)(b[2] & 0xf) - zp) * bv.x + ((float)(b[2] >> 4) - zp) * bv.y
                    + ((float)(b[3] & 0xf) - zp) * bv.z + ((float)(b[3] >> 4) - zp) * bv.w
                    + ((float)(b[4] & 0xf) - zp) * c.x + ((float)(b[4] >> 4) - zp) * c.y
                    + ((float)(b[5] & 0xf) - zp) * c.z + ((float)(b[5] >> 4) - zp) * c.w
                    + ((float)(b[6] & 0xf) - zp) * e.x + ((float)(b[6] >> 4) - zp) * e.y
                    + ((float)(b[7] & 0xf) - zp) * e.z + ((float)(b[7] >> 4) - zp) * e.w;
            acc = fmaf(sc, s, acc);
        }
    } else if (fmt == 3) {
        // BF16
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w_ptr) + (size_t)row * K;
        for (int i = lane * 8; i < K; i += 256) {
            const uint4 raw = *(const uint4*)(wr + i);
            const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float4* xp = reinterpret_cast<const float4*>(x + i);
            float4 a = xp[0], b = xp[1];
            float2 w0 = __bfloat1622float2(bw[0]), w1 = __bfloat1622float2(bw[1]);
            float2 w2 = __bfloat1622float2(bw[2]), w3 = __bfloat1622float2(bw[3]);
            acc += w0.x * a.x + w0.y * a.y + w1.x * a.z + w1.y * a.w
                 + w2.x * b.x + w2.y * b.y + w3.x * b.z + w3.y * b.w;
        }
    }
    return warp_sum(acc);
}

// Batched MoE Gate+Up+SwiGLU for Q8R / INT4_G128 / BF16 resident experts (`T = 1..16` or prefill):
//   Computes `h[t, j, r] = silu(gate_e[r] . x[t]) * (up_e[r] . x[t]) * wts[t, j]`
//   for every `(t, j)` whose expert `e = sel[t, j]` is resident on this GPU (`gu_ptr != 0`).
//   Note: Qwen4 `gate_up_proj` is stacked `[2 * inter, D]` (rows `0..inter` = gate, `inter..2*inter` = up)!
// grid (ceil(inter / 4), MOE_K, T), block 128 (4 warps = 4 rows/block)
extern "C" __global__ void __launch_bounds__(128) moe_gu_dense_or_q8(
    const ExpertSlot* __restrict__ tab, // [256] for this layer on this GPU
    const int* __restrict__ sel,        // [T, MOE_K]
    const float* __restrict__ wts,      // [T, MOE_K]
    const float* __restrict__ x,        // [T, D]
    float* __restrict__ h_out,          // [T, MOE_K, inter]
    int inter,
    int D
) {
    const int t = blockIdx.z;
    const int j = blockIdx.y;
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= inter) return;

    const int e = sel[(size_t)t * MOE_K + j];
    if (e < 0) return;
    const ExpertSlot s = tab[e];
    if (s.gu_ptr == 0 || s.gu_fmt == 1) return; // skip non-resident or trellis (handled by trellis path)

    const float* xt = x + (size_t)t * D;
    const float g = moe_row_dot_warp(s.gu_fmt, s.gu_ptr, s.gu_aux1, s.gu_aux2, r, xt, D, lane);
    const float u = moe_row_dot_warp(s.gu_fmt, s.gu_ptr, s.gu_aux1, s.gu_aux2, r + inter, xt, D, lane);
    if (lane == 0) {
        const float w = wts[(size_t)t * MOE_K + j];
        h_out[((size_t)t * MOE_K + j) * inter + r] = siluf(g) * u * w;
    }
}

// Batched MoE Down + Sum across resident picks `j = 0..7` for Q8R / INT4_G128 / BF16:
//   `y_out[t, r] = sum_{j resident} down_e[r] . h[t, j]`
//   On GPU1, `y_out` points DIRECTLY to WC mapped `xch_y_gpu1` (zero-copy!).
// grid (ceil(D / 4), T), block 128
extern "C" __global__ void __launch_bounds__(128) moe_down_dense_or_q8(
    const ExpertSlot* __restrict__ tab, // [256] for this layer on this GPU
    const int* __restrict__ sel,        // [T, MOE_K]
    const float* __restrict__ h_in,     // [T, MOE_K, inter]
    float* __restrict__ y_out,          // [T, D] (local GPU0 buf OR mapped xch_y_gpu1 on GPU1!)
    int inter,
    int D
) {
    const int t = blockIdx.y;
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= D) return;

    float sum = 0.0f;
    for (int j = 0; j < MOE_K; ++j) {
        const int e = sel[(size_t)t * MOE_K + j];
        if (e < 0) continue;
        const ExpertSlot s = tab[e];
        if (s.dn_ptr == 0 || s.dn_fmt == 1) continue;
        const float* hj = h_in + ((size_t)t * MOE_K + j) * inter;
        sum += moe_row_dot_warp(s.dn_fmt, s.dn_ptr, s.dn_aux1, s.dn_aux2, r, hj, inter, lane);
    }
    if (lane == 0) {
        y_out[(size_t)t * D + r] = sum;
    }
}

// EXL3 Trellis Resident MoE Gate+Up+SwiGLU:
//   For each `(t, j)` whose expert `e` is resident with `gu_fmt == 1` (TRELLIS):
//   1. `moe_trellis_prep_x`: computes `x_had[t, j, 0..D] = had128(x[t] * suh_e)` (only for resident experts!)
//   2. `moe_trellis_gu_inner`: runs `trellis_gemv_inner` on `gate_up_proj [1024, 2048]` -> `gu_inner[t, j, 1024]`
//   3. `moe_trellis_gu_post`: `had128(gu_inner) * svh_e` -> `h[t, j, 512] = silu(gate) * up * wts[t, j]`,
//      AND fuses `h_had[t, j, 512] = had128(h * dn_suh_e)` right away!
//   4. `moe_trellis_down_inner`: runs `trellis_gemv_inner` on `down_proj [2048, 512]` -> `dn_inner[t, j, 2048]`
//   5. `moe_trellis_down_post`: `had128(dn_inner) * dn_svh_e` summed across resident `j` -> `y_out[t, 2048]`!

// Step 1: Prepare Hadamard-rotated input `x_had[t, j, 0..D] = had128(x[t] * suh_e)` for resident trellis experts.
//   If `x_had_f16 != nullptr`, writes FP16 directly (2x smaller, ready for Tensor Core `mma.sync`!).
// grid (D / 128 / 4 = 4, MOE_K, T), block 128
extern "C" __global__ void __launch_bounds__(128) moe_trellis_prep_x(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ sel,
    const float* __restrict__ x,       // [T, D]
    float* __restrict__ x_had,         // [T, MOE_K, D] f32 (or nullptr if x_had_f16 != nullptr)
    __half* __restrict__ x_had_f16,    // [T, MOE_K, D] f16 (or nullptr)
    int D
) {
    const int t = blockIdx.z;
    const int j = blockIdx.y;
    const int e = sel[(size_t)t * MOE_K + j];
    if (e < 0) return;
    const ExpertSlot s = tab[e];
    if (s.gu_ptr == 0 || s.gu_fmt != 1) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 4 + warp;
    if (b * 128 >= D) return;

    const int col0 = b * 128 + lane * 4;
    const __half* suh = reinterpret_cast<const __half*>(s.gu_aux1);
    float4 xv = *reinterpret_cast<const float4*>(x + (size_t)t * D + col0);
    float v0 = xv.x * __half2float(suh[col0 + 0]);
    float v1 = xv.y * __half2float(suh[col0 + 1]);
    float v2 = xv.z * __half2float(suh[col0 + 2]);
    float v3 = xv.w * __half2float(suh[col0 + 3]);

    {
        float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3;
    }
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
    const size_t dst_off = ((size_t)t * MOE_K + j) * D + col0;
    if (x_had_f16) {
        __half2 h01 = __floats2half2_rn(v0, v1);
        __half2 h23 = __floats2half2_rn(v2, v3);
        *reinterpret_cast<uint2*>(x_had_f16 + dst_off) =
            make_uint2(*reinterpret_cast<uint32_t*>(&h01), *reinterpret_cast<uint32_t*>(&h23));
    } else {
        *reinterpret_cast<float4*>(x_had + dst_off) = make_float4(v0, v1, v2, v3);
    }
}

// Compact unique resident experts across a batch of `T` tokens (`T <= 16`, up to `256` slots)
// so batched verify (`M=8`) and prefill (`M=16`) load & decode each active expert's weights
// STRICTLY ONCE from HBM per layer! (1 block, 256 threads = < 1.5 us, CUDA-Graph compatible!)
// grid (1), block 256
extern "C" __global__ void __launch_bounds__(256) moe_group_unique_experts(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ sel,        // [T * MOE_K]
    int* __restrict__ n_uniq_out,       // [1]
    int* __restrict__ uniq_e,           // [256]
    int* __restrict__ uniq_cnt,         // [256]
    int* __restrict__ uniq_slots,       // [256 * 16]
    int T
) {
    __shared__ int s_sel[Q4X_MAXT * MOE_K];
    __shared__ int s_cnt;
    const int tid = threadIdx.x; // 0..255 (1 thread per expert!)
    const int n_tot = T * MOE_K;
    if (tid < n_tot) s_sel[tid] = sel[tid];
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    const ExpertSlot s = tab[tid];
    if (s.gu_ptr != 0) {
        int my_slots[Q4X_MAXT];
        int k = 0;
        for (int i = 0; i < n_tot; ++i) {
            if (s_sel[i] == tid) {
                my_slots[k++] = i;
            }
        }
        if (k > 0) {
            int u = atomicAdd(&s_cnt, 1);
            uniq_e[u] = tid;
            uniq_cnt[u] = k;
            int* dst = uniq_slots + u * Q4X_MAXT;
            for (int c = 0; c < k; ++c) dst[c] = my_slots[c];
        }
    }
    __syncthreads();
    if (tid == 0) *n_uniq_out = s_cnt;
}

// Unique-expert batched `__dp4a` Q8R MoE Gate+Up+SwiGLU for `T > 1` (`M = 2..16`)!
// Loads each unique resident expert's Q8_0 `gate_up_proj` ONCE from HBM across all tokens routed to it!
// grid (ceil(inter / 4), T * MOE_K), block 128
template <int MT>
__device__ __forceinline__ void moe_gu_q8_dp4a_grouped_impl(
    const ExpertSlot& s,
    const int* __restrict__ slots_u,
    int cnt,
    const float* __restrict__ wts,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ h_out,
    int inter,
    int D,
    int r,
    int lane
) {
    int sl[MT];
    int tok[MT];
#pragma unroll
    for (int c = 0; c < MT; ++c) {
        sl[c] = (c < cnt) ? slots_u[c] : 0;
        tok[c] = sl[c] / MOE_K;
    }
    const int8_t* qs = reinterpret_cast<const int8_t*>(s.gu_ptr);
    const __half* ds = reinterpret_cast<const __half*>(s.gu_aux1);
    const int8_t* qg = qs + (size_t)r * D;
    const __half* dg = ds + (size_t)r * (D >> 5);
    const int8_t* qu = qs + (size_t)(r + inter) * D;
    const __half* du = ds + (size_t)(r + inter) * (D >> 5);
    const int nb_d = D >> 5;

    float acc_g[MT], acc_u[MT];
#pragma unroll
    for (int c = 0; c < MT; ++c) {
        acc_g[c] = 0.0f;
        acc_u[c] = 0.0f;
    }

    for (int i = lane * 16; i < D; i += 512) {
        const int4 wg = *(const int4*)(qg + i);
        const int4 wu = *(const int4*)(qu + i);
        const int b = i >> 5;
        const float wdg = __half2float(dg[b]);
        const float wdu = __half2float(du[b]);
#pragma unroll
        for (int c = 0; c < MT; ++c) {
            if (c < cnt) {
                const int t = tok[c];
                const int4 xr = *(const int4*)(xq + (size_t)t * D + i);
                const float xsc = xd[(size_t)t * nb_d + b];
                int ig = 0, iu = 0;
                ig = __dp4a(wg.x, xr.x, ig);
                ig = __dp4a(wg.y, xr.y, ig);
                ig = __dp4a(wg.z, xr.z, ig);
                ig = __dp4a(wg.w, xr.w, ig);
                iu = __dp4a(wu.x, xr.x, iu);
                iu = __dp4a(wu.y, xr.y, iu);
                iu = __dp4a(wu.z, xr.z, iu);
                iu = __dp4a(wu.w, xr.w, iu);
                acc_g[c] = fmaf(wdg * xsc, (float)ig, acc_g[c]);
                acc_u[c] = fmaf(wdu * xsc, (float)iu, acc_u[c]);
            }
        }
    }

#pragma unroll
    for (int c = 0; c < MT; ++c) {
        if (c < cnt) {
            const float g = warp_sum(acc_g[c]);
            const float u = warp_sum(acc_u[c]);
            if (lane == 0) {
                h_out[(size_t)sl[c] * inter + r] = siluf(g) * u * wts[sl[c]];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) moe_gu_q8_dp4a_grouped(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ n_uniq,
    const int* __restrict__ uniq_e,
    const int* __restrict__ uniq_cnt,
    const int* __restrict__ uniq_slots,
    const float* __restrict__ wts,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ h_out,
    int inter,
    int D
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq) return;
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= inter) return;

    const int e = uniq_e[u];
    const ExpertSlot s = tab[e];
    if (s.gu_ptr == 0 || s.gu_fmt != 0) return;

    const int cnt = uniq_cnt[u];
    const int* slots_u = uniq_slots + u * Q4X_MAXT;
    if (cnt == 1)      moe_gu_q8_dp4a_grouped_impl<1>(s, slots_u, 1, wts, xq, xd, h_out, inter, D, r, lane);
    else if (cnt <= 4) moe_gu_q8_dp4a_grouped_impl<4>(s, slots_u, cnt, wts, xq, xd, h_out, inter, D, r, lane);
    else if (cnt <= 8) moe_gu_q8_dp4a_grouped_impl<8>(s, slots_u, cnt, wts, xq, xd, h_out, inter, D, r, lane);
    else               moe_gu_q8_dp4a_grouped_impl<16>(s, slots_u, cnt, wts, xq, xd, h_out, inter, D, r, lane);
}

// Step 2 & 4 (`M = 1` fast path): 4-way Split-K resident-expert Trellis inner GEMV!
//   4 warps/block cooperate on ONE 16-row tile (`64` blocks/expert for gate_up, `128` for down),
//   hiding GDDR6X latency across 4x more active warps/SM with ZERO atomics!
// grid (N / 16, MOE_K, 1), block 128
extern "C" __global__ void __launch_bounds__(128) moe_trellis_inner_m1(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ sel,
    const float* __restrict__ in_had,  // [8, K]
    float* __restrict__ out_inner,     // [8, N]
    int N,
    int K,
    int is_down
) {
    const int j = blockIdx.y;
    const int e = sel[j];
    if (e < 0) return;
    const ExpertSlot s = tab[e];
    const uint64_t wptr = is_down ? s.dn_ptr : s.gu_ptr;
    const int fmt = is_down ? s.dn_fmt : s.gu_fmt;
    if (wptr == 0 || fmt != 1) return;

    const int k2 = is_down ? s.dn_k2 : s.gu_k2;
    const int cb = s.cb;
    const uint32_t* packed = reinterpret_cast<const uint32_t*>(wptr);
    __shared__ __align__(16) uint32_t s_tile[4][2][48];
    __shared__ float sh_red[4][16];

    if (cb == 2) {
        if (k2 == 10)      trellis_splitk_grouped_impl<10, 2, 1>(packed, in_had, out_inner, nullptr, j, 1, s_tile, sh_red, N, K);
        else if (k2 == 12) trellis_splitk_grouped_impl<12, 2, 1>(packed, in_had, out_inner, nullptr, j, 1, s_tile, sh_red, N, K);
        else if (k2 == 8)  trellis_splitk_grouped_impl<8, 2, 1>(packed, in_had, out_inner, nullptr, j, 1, s_tile, sh_red, N, K);
        else if (k2 == 6)  trellis_splitk_grouped_impl<6, 2, 1>(packed, in_had, out_inner, nullptr, j, 1, s_tile, sh_red, N, K);
        else if (k2 == 4)  trellis_splitk_grouped_impl<4, 2, 1>(packed, in_had, out_inner, nullptr, j, 1, s_tile, sh_red, N, K);
        else if (k2 == 9)  trellis_splitk_grouped_impl<9, 2, 1>(packed, in_had, out_inner, nullptr, j, 1, s_tile, sh_red, N, K);
        else if (k2 == 11) trellis_splitk_grouped_impl<11, 2, 1>(packed, in_had, out_inner, nullptr, j, 1, s_tile, sh_red, N, K);
        return;
    }
#define DISPATCH_ALT(K2V) if (cb == 1) trellis_splitk_grouped_impl<K2V, 1, 1>(packed, in_had, out_inner, nullptr, j, 1, s_tile, sh_red, N, K); else trellis_splitk_grouped_impl<K2V, 0, 1>(packed, in_had, out_inner, nullptr, j, 1, s_tile, sh_red, N, K)
    if (k2 == 8)       { DISPATCH_ALT(8); }
    else if (k2 == 9)  { DISPATCH_ALT(9); }
    else if (k2 == 10) { DISPATCH_ALT(10); }
    else if (k2 == 11) { DISPATCH_ALT(11); }
    else if (k2 == 12) { DISPATCH_ALT(12); }
#undef DISPATCH_ALT
}

// Step 2 & 4 (`T > 1` verify / prefill): Unique-Expert Batched + 4-way Split-K Trellis inner GEMV!
//   Loads & decodes every active expert's trellis weights STRICTLY ONCE from HBM across all tokens
//   routed to it (`M = 8` DFlash2 verify & `M = 16` prefill slices)!
// grid (N / 16, T * MOE_K), block 128
extern "C" __global__ void __launch_bounds__(128) moe_trellis_inner_grouped(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ n_uniq,
    const int* __restrict__ uniq_e,
    const int* __restrict__ uniq_cnt,
    const int* __restrict__ uniq_slots,
    const float* __restrict__ in_had,  // [T * MOE_K, K]
    float* __restrict__ out_inner,     // [T * MOE_K, N]
    int N,
    int K,
    int is_down
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq) return;
    const int e = uniq_e[u];
    const ExpertSlot s = tab[e];
    const uint64_t wptr = is_down ? s.dn_ptr : s.gu_ptr;
    const int fmt = is_down ? s.dn_fmt : s.gu_fmt;
    if (wptr == 0 || fmt != 1) return;

    const int k2 = is_down ? s.dn_k2 : s.gu_k2;
    const int cb = s.cb;
    const int cnt = uniq_cnt[u];
    const int* slots_u = uniq_slots + u * Q4X_MAXT;
    const uint32_t* packed = reinterpret_cast<const uint32_t*>(wptr);
    __shared__ __align__(16) uint32_t s_tile[4][2][48];
    __shared__ float sh_red[4][16];

#define RUN_G(K2V, CBV) \
    if (cnt == 1)      trellis_splitk_grouped_impl<K2V, CBV, 1>(packed, in_had, out_inner, slots_u, 0, 1, s_tile, sh_red, N, K); \
    else if (cnt <= 4) trellis_splitk_grouped_impl<K2V, CBV, 4>(packed, in_had, out_inner, slots_u, 0, cnt, s_tile, sh_red, N, K); \
    else if (cnt <= 8) trellis_splitk_grouped_impl<K2V, CBV, 8>(packed, in_had, out_inner, slots_u, 0, cnt, s_tile, sh_red, N, K); \
    else               trellis_splitk_grouped_impl<K2V, CBV, 16>(packed, in_had, out_inner, slots_u, 0, cnt, s_tile, sh_red, N, K)

    if (cb == 2) {
        if (k2 == 10)      { RUN_G(10, 2); }
        else if (k2 == 12) { RUN_G(12, 2); }
        else if (k2 == 8)  { RUN_G(8, 2); }
        else if (k2 == 6)  { RUN_G(6, 2); }
        else if (k2 == 4)  { RUN_G(4, 2); }
        else if (k2 == 9)  { RUN_G(9, 2); }
        else if (k2 == 11) { RUN_G(11, 2); }
        return;
    }
#define DISPATCH_ALT(K2V) if (cb == 1) { RUN_G(K2V, 1); } else { RUN_G(K2V, 0); }
    if (k2 == 8)       { DISPATCH_ALT(8); }
    else if (k2 == 9)  { DISPATCH_ALT(9); }
    else if (k2 == 10) { DISPATCH_ALT(10); }
    else if (k2 == 11) { DISPATCH_ALT(11); }
    else if (k2 == 12) { DISPATCH_ALT(12); }
#undef DISPATCH_ALT
#undef RUN_G
}

// Step 2 & 4 (`T > 1` verify AND batched prefill!): SM86 FP16 Tensor Core `mma.sync.m16n8k16`
// Unique-Expert Batched + 4-way Split-K Trellis inner GEMM!
//   Supports arbitrary CSR `uniq_offsets` (for `PREFILL_CHUNK = 256`!) OR fixed-stride `uniq_slots`
//   (`uniq_offsets == nullptr`, stride = `Q4X_MAXT` for `M = 2..16` verify!).
// grid (N / 16, max_uniq), block 128
extern "C" __global__ void __launch_bounds__(128) moe_trellis_inner_mma_grouped(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ n_uniq,
    const int* __restrict__ uniq_e,
    const int* __restrict__ uniq_cnt,
    const int* __restrict__ uniq_slots,    // [max_uniq * Q4X_MAXT] OR CSR flat [T * MOE_K]
    const int* __restrict__ uniq_offsets,  // [max_uniq] CSR start offsets, or nullptr for fixed stride Q4X_MAXT
    const __half* __restrict__ in_had_f16, // [T * MOE_K, K] f16
    float* __restrict__ out_inner,         // [T * MOE_K, N] f32
    int N,
    int K,
    int is_down
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq) return;
    const int e = uniq_e[u];
    const ExpertSlot s = tab[e];
    const uint64_t wptr = is_down ? s.dn_ptr : s.gu_ptr;
    const int fmt = is_down ? s.dn_fmt : s.gu_fmt;
    if (wptr == 0 || fmt != 1) return;

    const int k2 = is_down ? s.dn_k2 : s.gu_k2;
    const int cb = s.cb;
    const int cnt = uniq_cnt[u];
    const int* slots_u = uniq_offsets ? (uniq_slots + uniq_offsets[u]) : (uniq_slots + u * Q4X_MAXT);
    const uint32_t* packed = reinterpret_cast<const uint32_t*>(wptr);
    __shared__ __align__(16) uint32_t s_tile[4][2][48];
    __shared__ float sh_red[4][16][16];

    if (cb == 2) {
        if (k2 == 10)      trellis_splitk_mma_grouped_impl<10, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
        else if (k2 == 12) trellis_splitk_mma_grouped_impl<12, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
        else if (k2 == 8)  trellis_splitk_mma_grouped_impl<8, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
        else if (k2 == 6)  trellis_splitk_mma_grouped_impl<6, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
        else if (k2 == 4)  trellis_splitk_mma_grouped_impl<4, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
        else if (k2 == 9)  trellis_splitk_mma_grouped_impl<9, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
        else if (k2 == 11) trellis_splitk_mma_grouped_impl<11, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
        return;
    }
#define DISPATCH_MMA_ALT(K2V) if (cb == 1) trellis_splitk_mma_grouped_impl<K2V, 1>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K); else trellis_splitk_mma_grouped_impl<K2V, 0>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K)
    if (k2 == 8)       { DISPATCH_MMA_ALT(8); }
    else if (k2 == 9)  { DISPATCH_MMA_ALT(9); }
    else if (k2 == 10) { DISPATCH_MMA_ALT(10); }
    else if (k2 == 11) { DISPATCH_MMA_ALT(11); }
    else if (k2 == 12) { DISPATCH_MMA_ALT(12); }
#undef DISPATCH_MMA_ALT
}

// Lean low-register SM86 FP16 MMA Trellis kernel specialized for Q4X EXL3 Amalgam (`cb=2, k2 in {10, 12}`)!
// Cuts register pressure (~44 regs vs 72 regs!) and eliminates L1 i-cache misses from 15 inlined variants!
// grid (N / 16, max_uniq), block 128
extern "C" __global__ void __launch_bounds__(128, 6) moe_trellis_inner_mma_mul1(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ n_uniq,
    const int* __restrict__ uniq_e,
    const int* __restrict__ uniq_cnt,
    const int* __restrict__ uniq_slots,
    const int* __restrict__ uniq_offsets,
    const __half* __restrict__ in_had_f16,
    float* __restrict__ out_inner,
    int N,
    int K,
    int is_down
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq) return;
    const int e = uniq_e[u];
    const ExpertSlot s = tab[e];
    const uint64_t wptr = is_down ? s.dn_ptr : s.gu_ptr;
    const int fmt = is_down ? s.dn_fmt : s.gu_fmt;
    if (wptr == 0 || fmt != 1) return;

    const int k2 = is_down ? s.dn_k2 : s.gu_k2;
    const int cnt = uniq_cnt[u];
    const int* slots_u = uniq_offsets ? (uniq_slots + uniq_offsets[u]) : (uniq_slots + u * Q4X_MAXT);
    const uint32_t* packed = reinterpret_cast<const uint32_t*>(wptr);
    __shared__ __align__(16) uint32_t s_tile[4][2][48];
    __shared__ float sh_red[4][16][16];

    if (k2 == 4)       trellis_splitk_mma_grouped_impl<4, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
    else if (k2 == 6)  trellis_splitk_mma_grouped_impl<6, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
    else if (k2 == 8)  trellis_splitk_mma_grouped_impl<8, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
    else if (k2 == 10) trellis_splitk_mma_grouped_impl<10, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
    else if (k2 == 12) trellis_splitk_mma_grouped_impl<12, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
}

// Persistent 2-N-Tile (`N=32`) 3-stage `cp.async.cg` SM86 FP16 MMA Trellis kernel for `T <= 8` (`cb=2, k2 in {10, 12}`)!
// Eliminates empty-CTA launch overhead (`grid.y = min(max_uniq, 24)` loops over `*n_uniq`), doubles
// contiguous `cp.async.cg` burst width (`320-384 B`/warp), and reuses FP16 activations across 2 N-tiles!
// grid (N / 32, min(max_uniq, 24)), block 128
extern "C" __global__ void __launch_bounds__(128, 6) moe_trellis_inner_mma_mul1_t8(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ n_uniq,
    const int* __restrict__ uniq_e,
    const int* __restrict__ uniq_cnt,
    const int* __restrict__ uniq_slots,
    const __half* __restrict__ in_had_f16,
    float* __restrict__ out_inner,
    int N,
    int K,
    int is_down
) {
    __shared__ __align__(16) uint32_t s_tile[4][3][96]; // 4.5 KB
    __shared__ float sh_red[4][8][32];                  // 4 KB
    const int nu = *n_uniq;
    for (int u = (int)blockIdx.y; u < nu; u += (int)gridDim.y) {
        const int e = uniq_e[u];
        const ExpertSlot s = tab[e];
        const uint64_t wptr = is_down ? s.dn_ptr : s.gu_ptr;
        const int fmt = is_down ? s.dn_fmt : s.gu_fmt;
        if (wptr != 0 && fmt == 1) {
            const int k2 = is_down ? s.dn_k2 : s.gu_k2;
            const int cnt = uniq_cnt[u];
            const int* slots_u = uniq_slots + u * Q4X_MAXT;
            const uint32_t* packed = reinterpret_cast<const uint32_t*>(wptr);
            if (k2 == 4)       trellis_splitk_mma_n32_t8_impl<4, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
            else if (k2 == 6)  trellis_splitk_mma_n32_t8_impl<6, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
            else if (k2 == 8)  trellis_splitk_mma_n32_t8_impl<8, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
            else if (k2 == 10) trellis_splitk_mma_n32_t8_impl<10, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
            else if (k2 == 12) trellis_splitk_mma_n32_t8_impl<12, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, sh_red, N, K);
        }
        if (u + (int)gridDim.y < nu) __syncthreads();
    }
}

// High-throughput N=64, M=64 Smem-Tiled No-Split-K SM86 FP16 MMA Trellis Prefill kernel (`cb=2, k2 in {10, 12}`)!
// grid (N / 64, max_uniq, 4), block 128
extern "C" __global__ void __launch_bounds__(128, 4) moe_trellis_inner_mma_prefill_mul1(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ n_uniq,
    const int* __restrict__ uniq_e,
    const int* __restrict__ uniq_cnt,
    const int* __restrict__ uniq_slots,
    const int* __restrict__ uniq_offsets,
    const __half* __restrict__ in_had_f16,
    float* __restrict__ out_inner,
    int N,
    int K,
    int is_down
) {
    const int u = blockIdx.y;
    if (u >= *n_uniq) return;
    const int cnt = uniq_cnt[u];
    if ((int)blockIdx.z * 64 >= cnt) return;
    const int e = uniq_e[u];
    const ExpertSlot s = tab[e];
    const uint64_t wptr = is_down ? s.dn_ptr : s.gu_ptr;
    const int fmt = is_down ? s.dn_fmt : s.gu_fmt;
    if (wptr == 0 || fmt != 1) return;

    const int k2 = is_down ? s.dn_k2 : s.gu_k2;
    const int* slots_u = uniq_offsets ? (uniq_slots + uniq_offsets[u]) : (uniq_slots + u * Q4X_MAXT);
    const uint32_t* packed = reinterpret_cast<const uint32_t*>(wptr);
    __shared__ __align__(16) uint32_t s_tile[4][2][48];
    __shared__ __align__(16) __half s_x[2][64][16];
    __shared__ int s_slots[64];

    if (k2 == 4)       trellis_n64_mma_prefill64_impl<4, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, s_x, s_slots, N, K);
    else if (k2 == 6)  trellis_n64_mma_prefill64_impl<6, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, s_x, s_slots, N, K);
    else if (k2 == 8)  trellis_n64_mma_prefill64_impl<8, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, s_x, s_slots, N, K);
    else if (k2 == 10) trellis_n64_mma_prefill64_impl<10, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, s_x, s_slots, N, K);
    else if (k2 == 12) trellis_n64_mma_prefill64_impl<12, 2>(packed, in_had_f16, out_inner, slots_u, cnt, s_tile, s_x, s_slots, N, K);
}

// Lean low-register M=1 Split-K Trellis kernel specialized for Q4X EXL3 Amalgam (`cb=2, k2 in {10, 12}`)!
// grid (N / 16, MOE_K, 1), block 128
extern "C" __global__ void __launch_bounds__(128, 8) moe_trellis_inner_m1_mul1(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ sel,
    const float* __restrict__ in_had,
    float* __restrict__ out_inner,
    int N,
    int K,
    int is_down
) {
    const int j = blockIdx.y;
    const int e = sel[j];
    if (e < 0) return;
    const ExpertSlot s = tab[e];
    const uint64_t wptr = is_down ? s.dn_ptr : s.gu_ptr;
    const int fmt = is_down ? s.dn_fmt : s.gu_fmt;
    if (wptr == 0 || fmt != 1) return;

    const int k2 = is_down ? s.dn_k2 : s.gu_k2;
    const uint32_t* packed = reinterpret_cast<const uint32_t*>(wptr);
    __shared__ __align__(16) uint32_t s_tile[4][2][48];
    __shared__ float sh_red[4][16];

    if (k2 == 4)       trellis_splitk_grouped_impl<4, 2, 1>(packed, in_had, out_inner, nullptr, j, 1, s_tile, sh_red, N, K);
    else if (k2 == 6)  trellis_splitk_grouped_impl<6, 2, 1>(packed, in_had, out_inner, nullptr, j, 1, s_tile, sh_red, N, K);
    else if (k2 == 8)  trellis_splitk_grouped_impl<8, 2, 1>(packed, in_had, out_inner, nullptr, j, 1, s_tile, sh_red, N, K);
    else if (k2 == 10) trellis_splitk_grouped_impl<10, 2, 1>(packed, in_had, out_inner, nullptr, j, 1, s_tile, sh_red, N, K);
    else if (k2 == 12) trellis_splitk_grouped_impl<12, 2, 1>(packed, in_had, out_inner, nullptr, j, 1, s_tile, sh_red, N, K);
}

// Compact unique resident experts into CSR (`uniq_e`, `uniq_cnt`, `uniq_offsets`, `uniq_slots`)
// for ARBITRARY prefill chunk size `T` (e.g. `T = 2048` -> `16,384` slots) in ONE 256-thread block!
// Uses only 2 KB shared memory (streams `sel` through L1/L2 cache with `__ldg` — zero smem cap!).
// grid (1), block 256
extern "C" __global__ void __launch_bounds__(256) moe_group_unique_csr(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ sel,        // [T * MOE_K]
    int* __restrict__ n_uniq_out,       // [1]
    int* __restrict__ uniq_e,           // [256]
    int* __restrict__ uniq_cnt,         // [256]
    int* __restrict__ uniq_offsets,     // [256]
    int* __restrict__ uniq_slots,       // [T * MOE_K]
    int T
) {
    __shared__ int s_cnt_e[256];
    __shared__ int s_wpos[256];
    __shared__ int s_cnt;
    __shared__ int s_tot_slots;
    const int tid = threadIdx.x; // 0..255
    const int n_tot = T * MOE_K;

    s_cnt_e[tid] = 0;
    s_wpos[tid] = -1;
    if (tid == 0) {
        s_cnt = 0;
        s_tot_slots = 0;
    }
    __syncthreads();

    // Pass 1: parallel shared-memory histogram over all `T * MOE_K` slots!
    for (int i = tid; i < n_tot; i += 256) {
        const int e = __ldg(&sel[i]);
        if (e >= 0) atomicAdd(&s_cnt_e[e], 1);
    }
    __syncthreads();

    // Assign compact unique index & CSR offset for each active resident expert
    const ExpertSlot s = tab[tid];
    const int k = s_cnt_e[tid];
    if (s.gu_ptr != 0 && k > 0) {
        const int u = atomicAdd(&s_cnt, 1);
        const int off = atomicAdd(&s_tot_slots, k);
        uniq_e[u] = tid;
        uniq_cnt[u] = k;
        uniq_offsets[u] = off;
        s_wpos[tid] = off;
    }
    __syncthreads();

    // Pass 2: scatter slot indices into CSR array!
    for (int i = tid; i < n_tot; i += 256) {
        const int e = __ldg(&sel[i]);
        if (e >= 0 && s_wpos[e] >= 0) {
            const int dst = atomicAdd(&s_wpos[e], 1);
            uniq_slots[dst] = i;
        }
    }
    if (tid == 0) *n_uniq_out = s_cnt;
}

// Step 3: Post-GU Hadamard-128 * svh + SwiGLU * router_weight + Pre-Down Hadamard-128 * dn_suh!
//   If `h_had_f16 != nullptr`, writes FP16 directly for Tensor Core `moe_trellis_inner_mma_grouped`!
// grid (MOE_K, T), block 128 (assumes inter == 512)
extern "C" __global__ void __launch_bounds__(128) moe_trellis_swiglu_prep_dn(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ sel,
    const float* __restrict__ wts,
    const float* __restrict__ gu_inner, // [T, MOE_K, 1024]
    float* __restrict__ h_had_out,      // [T, MOE_K, 512] f32 (or nullptr if h_had_f16 != nullptr)
    __half* __restrict__ h_had_f16,     // [T, MOE_K, 512] f16 (or nullptr)
    int inter
) {
    const int t = blockIdx.y;
    const int j = blockIdx.x;
    const int e = sel[(size_t)t * MOE_K + j];
    if (e < 0) return;
    const ExpertSlot s = tab[e];
    if (s.gu_ptr == 0 || s.gu_fmt != 1) return;

    const int warp = threadIdx.x >> 5; // 0..3 -> 4 blocks of 128 = 512!
    const int lane = threadIdx.x & 31;
    const int col0 = warp * 128 + lane * 4;
    const float* gu = gu_inner + ((size_t)t * MOE_K + j) * (2 * inter);
    const __half* svh = reinterpret_cast<const __half*>(s.gu_aux2);
    const __half* dn_suh = reinterpret_cast<const __half*>(s.dn_aux1);
    const float inv_s = rsqrtf(128.0f);

    auto had_warp = [&](float& v0, float& v1, float& v2, float& v3) {
        float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3;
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
        v0 *= inv_s; v1 *= inv_s; v2 *= inv_s; v3 *= inv_s;
    };

    // Gate had128 * svh[0..512]
    float4 gv = *reinterpret_cast<const float4*>(gu + col0);
    had_warp(gv.x, gv.y, gv.z, gv.w);
    gv.x *= __half2float(svh[col0 + 0]);
    gv.y *= __half2float(svh[col0 + 1]);
    gv.z *= __half2float(svh[col0 + 2]);
    gv.w *= __half2float(svh[col0 + 3]);

    // Up had128 * svh[512..1024]
    float4 uv = *reinterpret_cast<const float4*>(gu + inter + col0);
    had_warp(uv.x, uv.y, uv.z, uv.w);
    uv.x *= __half2float(svh[inter + col0 + 0]);
    uv.y *= __half2float(svh[inter + col0 + 1]);
    uv.z *= __half2float(svh[inter + col0 + 2]);
    uv.w *= __half2float(svh[inter + col0 + 3]);

    // SwiGLU * router_weight * dn_suh -> had128 for down_proj!
    const float w = wts[(size_t)t * MOE_K + j];
    float h0 = siluf(gv.x) * uv.x * w * __half2float(dn_suh[col0 + 0]);
    float h1 = siluf(gv.y) * uv.y * w * __half2float(dn_suh[col0 + 1]);
    float h2 = siluf(gv.z) * uv.z * w * __half2float(dn_suh[col0 + 2]);
    float h3 = siluf(gv.w) * uv.w * w * __half2float(dn_suh[col0 + 3]);
    had_warp(h0, h1, h2, h3);

    const size_t dst_off = ((size_t)t * MOE_K + j) * inter + col0;
    if (h_had_f16) {
        __half2 p01 = __floats2half2_rn(h0, h1);
        __half2 p23 = __floats2half2_rn(h2, h3);
        *reinterpret_cast<uint2*>(h_had_f16 + dst_off) =
            make_uint2(*reinterpret_cast<uint32_t*>(&p01), *reinterpret_cast<uint32_t*>(&p23));
    } else {
        *reinterpret_cast<float4*>(h_had_out + dst_off) = make_float4(h0, h1, h2, h3);
    }
}

// Step 5: Post-Down Hadamard-128 * dn_svh summed across all resident trellis picks `j = 0..7` -> `y_out[t, D]`!
//   Adds into `y_out` (`add_mode == 1`) or overwrites (`add_mode == 0`, e.g. pure trellis layer!).
//   When `y_out_bf16 != nullptr` (GPU1 -> WC mapped host `xch_y_gpu1`), writes coalesced `uint2` (4x BF16 = 8B)
//   directly, cutting GPU1 PCIe 3.0 x4 write traffic in HALF!
// grid (D / 512 = 4, T), block 128
extern "C" __global__ void __launch_bounds__(128) moe_trellis_down_reduce(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ sel,
    const float* __restrict__ dn_inner, // [T, MOE_K, D]
    float* __restrict__ y_out,          // [T, D] f32 (or nullptr)
    uint16_t* __restrict__ y_out_bf16,  // [T, D] bf16 (mapped xch_y_gpu1) or nullptr
    int8_t* __restrict__ y_out_q8,      // [T, D] i8 (mapped xch_y_gpu1 Q8 prefill) or nullptr
    __half* __restrict__ y_out_q8_d,    // [T, D/32] f16 scales or nullptr
    int* __restrict__ done_cnt,         // [1] device counter (zero-init) if flag_out != nullptr
    volatile uint32_t* __restrict__ flag_out, // optional inline GPU1->GPU0 completion flag!
    uint32_t flag_val,
    int D,
    int add_mode
) {
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_blk = blockDim.x >> 5;
    const int b = blockIdx.x * warps_per_blk + warp;
    if (b * 128 >= D) return;
    const int col0 = b * 128 + lane * 4;
    const float inv_s = rsqrtf(128.0f);

    const int e0 = __ldg(sel + (size_t)t * MOE_K);
    if (e0 < 0) {
        if (flag_out && done_cnt) {
            __syncthreads();
            if (threadIdx.x == 0) {
                __threadfence_system();
                const int total_ctas = (int)gridDim.x * (int)gridDim.y;
                if (atomicAdd(done_cnt, 1) == total_ctas - 1) {
                    atomicExch(done_cnt, 0);
                    *flag_out = flag_val;
                    __threadfence_system();
                }
            }
        }
        return;
    }

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int j = 0; j < MOE_K; ++j) {
        const int e = __ldg(sel + (size_t)t * MOE_K + j);
        if (e < 0) continue;
        const ExpertSlot s = tab[e];
        if (s.dn_ptr == 0 || s.dn_fmt != 1) continue;
        float4 v = __ldg(reinterpret_cast<const float4*>(dn_inner + ((size_t)t * MOE_K + j) * D + col0));
        float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
        float v0 = a0 + a2, v2 = a0 - a2, v1 = a1 + a3, v3 = a1 - a3;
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
        const uint2 sv_raw = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(s.dn_aux2) + col0));
        const float2 sv0 = __half22float2(*reinterpret_cast<const __half2*>(&sv_raw.x));
        const float2 sv1 = __half22float2(*reinterpret_cast<const __half2*>(&sv_raw.y));
        s0 = fmaf(v0 * inv_s, sv0.x, s0);
        s1 = fmaf(v1 * inv_s, sv0.y, s1);
        s2 = fmaf(v2 * inv_s, sv1.x, s2);
        s3 = fmaf(v3 * inv_s, sv1.y, s3);
    }

    if (y_out_q8) {
        // Block-32 Q8 WC return (8 lanes x 4 elems = 32 elems -> 128B coalesced WC store/warp, 2x less PCIe x4!)
        float amax = fmaxf(fmaxf(fabsf(s0), fabsf(s1)), fmaxf(fabsf(s2), fabsf(s3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? __fdividef(127.0f, amax) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(s0 * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(s1 * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(s2 * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(s3 * inv)));
        const uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0)
                              | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                              | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                              | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
        *reinterpret_cast<uint32_t*>(y_out_q8 + (size_t)t * D + col0) = packed;
        if ((lane & 7) == 0) {
            y_out_q8_d[(size_t)t * (D >> 5) + b * 4 + (lane >> 3)] = __float2half_rn(sc);
        }
    } else if (y_out_bf16) {
        uint16_t* dst = y_out_bf16 + (size_t)t * D + col0;
        const uint32_t p0 = (uint32_t)f32_to_bf16(s0) | ((uint32_t)f32_to_bf16(s1) << 16);
        const uint32_t p1 = (uint32_t)f32_to_bf16(s2) | ((uint32_t)f32_to_bf16(s3) << 16);
        *reinterpret_cast<uint2*>(dst) = make_uint2(p0, p1);
    } else {
        float* dst = y_out + (size_t)t * D + col0;
        if (add_mode) {
            float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + s0, cur.y + s1, cur.z + s2, cur.w + s3);
        } else {
            *reinterpret_cast<float4*>(dst) = make_float4(s0, s1, s2, s3);
        }
    }
    if (flag_out && done_cnt) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            const int total_ctas = (int)gridDim.x * (int)gridDim.y;
            if (atomicAdd(done_cnt, 1) == total_ctas - 1) {
                *done_cnt = 0;
                *flag_out = flag_val;
                __threadfence_system();
            }
        }
    }
}

// Shared expert SwiGLU activation: `h[i] = silu(gate[i]) * up[i]`
extern "C" __global__ void swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = siluf(gate[i]) * up[i];
}

// Fused Combine + Shared Expert Sigmoid Gate + HC Residual Write!
//   `mlp_out[t, d] = y_gpu0[t, d] + y_gpu1[t, d] + sigmoid(sh_gate[t]) * y_sh[t, d]`
//   `streams[t, c, d] += post[t, c] * mlp_out[t, d]`
//   Supports `y_gpu1` (f32), `y_gpu1_bf16` (bf16), or `y_gpu1_q8` + `y_gpu1_q8_d` (block-32 Q8 prefill!).
// grid (ceil(T * D / 256)), block 256
extern "C" __global__ void moe_combine_hc(
    float* __restrict__ streams,              // [T, 4, D]
    const float* __restrict__ post,           // [T, 4]
    const float* __restrict__ y_gpu0,         // [T, D]
    const float* __restrict__ y_gpu1,         // [T, D] f32 (mapped host or nullptr)
    const uint16_t* __restrict__ y_gpu1_bf16, // [T, D] bf16 (mapped host or nullptr)
    const int8_t* __restrict__ y_gpu1_q8,     // [T, D] i8 (mapped host or nullptr)
    const __half* __restrict__ y_gpu1_q8_d,   // [T, D/32] f16 scales (mapped host or nullptr)
    const float* __restrict__ y_sh,           // [T, D]
    const float* __restrict__ sh_gate,        // [T] (pre-sigmoid scalar per token)
    int T,
    int D,
    int HC
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    const int t = idx / D;
    const int d = idx % D;
    float total = y_gpu0[idx];
    if (y_gpu1_q8) total += (float)y_gpu1_q8[idx] * __half2float(y_gpu1_q8_d[idx >> 5]);
    else if (y_gpu1_bf16) total += bf16_to_f32(y_gpu1_bf16[idx]);
    else if (y_gpu1) total += y_gpu1[idx];
    total = fmaf(sigmoidf(sh_gate[t]), y_sh[idx], total);

    float* st = streams + (size_t)t * HC * D + d;
    const float* pt = post + (size_t)t * HC;
    for (int c = 0; c < HC; ++c) {
        st[c * D] = fmaf(pt[c], total, st[c * D]);
    }
}

// Fused Combine + Shared Expert Sigmoid Gate + Optional Writer-Projection Overlay + HC Residual Write!
// Used whenever writer-projection overlays are loaded (1 block per token, 256 threads x 8 floats for D=2048).
// grid (T, 1, 1), block 256
extern "C" __global__ void __launch_bounds__(256) moe_combine_proj_hc(
    float* __restrict__ streams,              // [T, 4, D]
    const float* __restrict__ post,           // [T, 4]
    const float* __restrict__ y_gpu0,         // [T, D]
    const float* __restrict__ y_gpu1,         // [T, D] f32 (mapped host or nullptr)
    const uint16_t* __restrict__ y_gpu1_bf16, // [T, D] bf16 (mapped host or nullptr)
    const int8_t* __restrict__ y_gpu1_q8,     // [T, D] i8 (mapped host or nullptr)
    const __half* __restrict__ y_gpu1_q8_d,   // [T, D/32] f16 scales (mapped host or nullptr)
    const float* __restrict__ y_sh,           // [T, D]
    const float* __restrict__ sh_gate,        // [T]
    const WriterSiteDesc* __restrict__ ov_site,
    const WriterOverlayControl* __restrict__ ov_ctrl,
    int T,
    int D,
    int HC
) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    if (t >= T) return;
    const float sg = sigmoidf(sh_gate[t]);
    const float* y0 = y_gpu0 + (size_t)t * D;
    const float* y1 = y_gpu1 ? (y_gpu1 + (size_t)t * D) : nullptr;
    const uint16_t* y1b = y_gpu1_bf16 ? (y_gpu1_bf16 + (size_t)t * D) : nullptr;
    const int8_t* y1q = y_gpu1_q8 ? (y_gpu1_q8 + (size_t)t * D) : nullptr;
    const __half* y1d = y_gpu1_q8_d ? (y_gpu1_q8_d + (size_t)t * (D >> 5)) : nullptr;
    const float* ys = y_sh + (size_t)t * D;
    const float* pt = post + (size_t)t * HC;
    float* st_base = streams + (size_t)t * HC * D;

    float tot[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = threadIdx.x + i * 256;
        float tval = y0[d];
        if (y1q) tval += (float)y1q[d] * __half2float(y1d[d >> 5]);
        else if (y1b) tval += bf16_to_f32(y1b[d]);
        else if (y1) tval += y1[d];
        tot[i] = fmaf(sg, ys[d], tval);
    }
    apply_writer_proj_regs8(tot, sh, ov_site, ov_ctrl, D);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = threadIdx.x + i * 256;
        for (int c = 0; c < HC; ++c) {
            st_base[(size_t)c * D + d] = fmaf(pt[c], tot[i], st_base[(size_t)c * D + d]);
        }
    }
}

// Fused MoE Combine + Optional Writer-Projection Overlay + HC Residual + Next HC Grouped Norm!
//   grid (T, HC), block 256
extern "C" __global__ void __launch_bounds__(256) moe_combine_hc_and_norm(
    float* __restrict__ streams,              // [T, 4, D]
    const float* __restrict__ post,           // [T, 4]
    const float* __restrict__ y_gpu0,         // [T, D]
    const float* __restrict__ y_gpu1,         // [T, D] f32 (mapped host or nullptr)
    const uint16_t* __restrict__ y_gpu1_bf16, // [T, D] bf16 (mapped host or nullptr)
    const int8_t* __restrict__ y_gpu1_q8,     // [T, D] i8 (mapped host or nullptr)
    const __half* __restrict__ y_gpu1_q8_d,   // [T, D/32] f16 scales (mapped host or nullptr)
    const float* __restrict__ y_sh,           // [T, D]
    const float* __restrict__ sh_gate,        // [T]
    const uint16_t* __restrict__ next_hc_norm_w, // [4, D] bf16
    float* __restrict__ normed_f32,           // [T, 4, D]
    uint16_t* __restrict__ normed_bf16,       // [T, 4, D] or nullptr
    float* __restrict__ lo_zero,              // [T, 256] or nullptr
    __half* __restrict__ normed_f16,          // [T, 4 * D] f16 or nullptr (weight-only Q8 HC decode)
    int T,
    int D,
    int HC,
    float eps,
    const WriterSiteDesc* __restrict__ ov_site,
    const WriterOverlayControl* __restrict__ ov_ctrl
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
    const uint16_t* w = next_hc_norm_w + (size_t)c * D;
    const float p = post[(size_t)t * HC + c];
    const float sg = sigmoidf(sh_gate[t]);
    const float* y0 = y_gpu0 + (size_t)t * D;
    const float* y1 = y_gpu1 ? (y_gpu1 + (size_t)t * D) : nullptr;
    const uint16_t* y1b = y_gpu1_bf16 ? (y_gpu1_bf16 + (size_t)t * D) : nullptr;
    const int8_t* y1q = y_gpu1_q8 ? (y_gpu1_q8 + (size_t)t * D) : nullptr;
    const __half* y1d = y_gpu1_q8_d ? (y_gpu1_q8_d + (size_t)t * (D >> 5)) : nullptr;
    const float* ys = y_sh + (size_t)t * D;

    float tot[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = threadIdx.x + i * 256;
        float tval = y0[d];
        if (y1q) tval += (float)y1q[d] * __half2float(y1d[d >> 5]);
        else if (y1b) tval += bf16_to_f32(y1b[d]);
        else if (y1) tval += y1[d];
        tot[i] = fmaf(sg, ys[d], tval);
    }
    if (ov_site) {
        apply_writer_proj_regs8(tot, sh, ov_site, ov_ctrl, D);
    }
    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = threadIdx.x + i * 256;
        const float v = fmaf(p, tot[i], st[d]);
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
}
