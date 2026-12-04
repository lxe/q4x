// Qwen4-35B-A3B Routed MoE + Asymmetric Dual-GPU Zero-Copy Exchange + Shared Expert Combine.
//
// Exact architecture (verified against qwen4exp.cpp & config.json):
//   - 256 experts, top-8 per token (`softmax(gate(x))` -> top-8 -> renormalize `w_j /= sum(w)`).
//   - Each expert: `gate_up_proj [1024, 2048]` (first 512 rows = gate, next 512 rows = up),
//     `h = silu(gate) * up` (`[512]`), `down_proj [2048, 512]`, weighted sum `sum_j w_j * down(h)`.
//   - Shared expert (GPU0): `sh = down(silu(gate(x)) * up(x)) * sigmoid(shared_expert_gate(x))`.
//   - Zero-copy GPU0 <-> GPU1 exchange (validated 24.2 us @ 4KB, 37.5 us @ 32KB on .102):
//       1. GPU0 runs `router_topk8_publish`: computes softmax -> top-8 in registers, writes
//          `sel[T, 8]`, `wts[T, 8]`, `ntok = T`, and `x_bf16[T, 2048]` directly to WC mapped host
//          memory (if `xch_x_bf16 != nullptr`), then `cuStreamWriteValue32_v2(ROUTE, seq)`.
//       2. GPU1 (woken by `cuStreamWaitValue32_v2(ROUTE, seq)`) runs `moe_gu_*` + `moe_down_*`
//          over its resident subset of the `T*8` active expert slots, writing `[T, 2048]` FP32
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
constexpr int MOE_K = 8;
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

// Router Top-8 Softmax in registers + Zero-Copy WC Mapped Exchange Publish!
//   Takes `router_logits [T, 256]` (from BF16 GEMV) + `x [T, 2048]` f32:
//   - Computes exact FP32 softmax over 256 experts, extracts top-8, renormalizes top-8 weights
//   - Writes local `sel_dev[T, 8]`, `wts_dev[T, 8]`
//   - If `xch_sel != nullptr`: ALSO zero-copy writes `xch_ntok`, `xch_sel`, `xch_wts`, and `xch_x_bf16`!
// grid (T), block 256 (1 thread per expert!)
extern "C" __global__ void __launch_bounds__(256) router_topk8_publish(
    const float* __restrict__ router_logits, // [T, 256]
    const float* __restrict__ x_f32,         // [T, 2048] (optional if xch_x_bf16 == nullptr)
    int* __restrict__ sel_dev,               // [T, 8]
    float* __restrict__ wts_dev,             // [T, 8]
    int* __restrict__ xch_ntok,              // mapped host or nullptr
    int* __restrict__ xch_sel,               // mapped host [T, 8] or nullptr
    float* __restrict__ xch_wts,             // mapped host [T, 8] or nullptr
    uint16_t* __restrict__ xch_x_bf16,       // mapped host [T, 2048] or nullptr
    int T,
    int D
) {
    __shared__ float sh_w[8];
    __shared__ int sh_i[8];
    __shared__ float probs[MOE_E];

    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5, lane = tid & 31;

    // 1. Copy x_f32[t, 0..D] -> xch_x_bf16[t, 0..D] (4 KB at M=1, 32 KB at M=8) in coalesced burst
    if (xch_x_bf16) {
        const float* xt = x_f32 + (size_t)t * D;
        uint16_t* dst = xch_x_bf16 + (size_t)t * D;
        for (int d = tid; d < D; d += 256) {
            dst[d] = f32_to_bf16(xt[d]);
        }
    }

    // 2. Softmax across 256 experts
    const float logit = router_logits[(size_t)t * MOE_E + tid];
    float mx = warp_max(logit);
    if (lane == 0) sh_w[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = sh_w[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, sh_w[w]);
        sh_w[0] = m;
    }
    __syncthreads();
    const float max_l = sh_w[0];
    __syncthreads();

    const float ex = expf(logit - max_l);
    float sm = warp_sum(ex);
    if (lane == 0) sh_w[warp] = sm;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += sh_w[w];
        sh_w[0] = 1.0f / fmaxf(s, 1e-30f);
    }
    __syncthreads();
    float p = ex * sh_w[0];
    probs[tid] = p;
    __syncthreads();

    // 3. Extract exact top-8 (8 rounds of warp+block argmax over shared probs[256])
    __shared__ int top_idx[MOE_K];
    __shared__ float top_val[MOE_K];
    for (int k = 0; k < MOE_K; ++k) {
        float bv = probs[tid];
        int bi = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sh_w[warp] = bv;
            sh_i[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float mv = sh_w[0];
            int mi = sh_i[0];
            for (int w = 1; w < 8; ++w) {
                if (sh_w[w] > mv || (sh_w[w] == mv && sh_i[w] < mi)) {
                    mv = sh_w[w];
                    mi = sh_i[w];
                }
            }
            top_idx[k] = mi;
            top_val[k] = mv;
            probs[mi] = -1.0f;
        }
        __syncthreads();
    }

    // 4. Renormalize top-8 weights & store to device + WC mapped exchange
    if (tid < MOE_K) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < MOE_K; ++k) sum += top_val[k];
        const float w_norm = top_val[tid] / fmaxf(sum, 1e-30f);
        const int e_id = top_idx[tid];
        sel_dev[(size_t)t * MOE_K + tid] = e_id;
        wts_dev[(size_t)t * MOE_K + tid] = w_norm;
        if (xch_sel && xch_wts) {
            xch_sel[(size_t)t * MOE_K + tid] = e_id;
            xch_wts[(size_t)t * MOE_K + tid] = w_norm;
        }
    }
    if (t == 0 && tid == 0 && xch_ntok) {
        *xch_ntok = T;
    }
}

// Helper: unpack mapped `xch_x_bf16[T, D]` -> GPU1 local `x_f32[T, D]` AND optionally `xq/xd`!
// grid (ceil(T * D / 256)), block 256
extern "C" __global__ void moe_unpack_x_bf16(
    const uint16_t* __restrict__ xch_x_bf16,
    float* __restrict__ x_f32,
    int T,
    int D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < T * D) x_f32[idx] = bf16_to_f32(xch_x_bf16[idx]);
}

// Fused GPU1 unpack: mapped `xch_x_bf16[T, D]` -> BOTH `xq[T, D]` + `xd[T, D/32]` directly in 1 launch!
// grid (ceil((T * (D/32)) / 4)), block 128
extern "C" __global__ void __launch_bounds__(128) moe_unpack_x_bf16_to_q8(
    const uint16_t* __restrict__ xch_x_bf16,
    int8_t* __restrict__ xq,
    float* __restrict__ xd,
    int T,
    int D
) {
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
    const int* __restrict__ sel,        // [T, 8]
    const float* __restrict__ wts,      // [T, 8]
    const float* __restrict__ x,        // [T, D]
    float* __restrict__ h_out,          // [T, 8, inter]
    int inter,
    int D
) {
    const int t = blockIdx.z;
    const int j = blockIdx.y;
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= inter) return;

    const int e = sel[(size_t)t * MOE_K + j];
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
    const int* __restrict__ sel,        // [T, 8]
    const float* __restrict__ h_in,     // [T, 8, inter]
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
// grid (D / 128 / 4 = 4, MOE_K, T), block 128
extern "C" __global__ void __launch_bounds__(128) moe_trellis_prep_x(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ sel,
    const float* __restrict__ x,       // [T, D]
    float* __restrict__ x_had,         // [T, 8, D]
    int D
) {
    const int t = blockIdx.z;
    const int j = blockIdx.y;
    const int e = sel[(size_t)t * MOE_K + j];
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
    *reinterpret_cast<float4*>(x_had + ((size_t)t * MOE_K + j) * D + col0) =
        make_float4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s);
}

// Compact unique resident experts across a batch of `T` tokens (`T <= 16`, up to `128` slots)
// so batched verify (`M=8`) and prefill (`M=16`) load & decode each active expert's weights
// STRICTLY ONCE from HBM per layer! (1 block, 256 threads = < 1.5 us, CUDA-Graph compatible!)
// grid (1), block 256
extern "C" __global__ void __launch_bounds__(256) moe_group_unique_experts(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ sel,        // [T * 8]
    int* __restrict__ n_uniq_out,       // [1]
    int* __restrict__ uniq_e,           // [128]
    int* __restrict__ uniq_cnt,         // [128]
    int* __restrict__ uniq_slots,       // [128 * 16]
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
        tok[c] = sl[c] >> 3; // slot / 8 == token index!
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
    const float* __restrict__ in_had,  // [T * 8, K]
    float* __restrict__ out_inner,     // [T * 8, N]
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

// Step 3: Post-GU Hadamard-128 * svh + SwiGLU * router_weight + Pre-Down Hadamard-128 * dn_suh!
//   One block (128 threads = 4 warps = 512 elements!) owns the ENTIRE `inter = 512` vector of `(t, j)`!
//   Fuses gate had128, up had128, SwiGLU * w, and down-input had128 in ONE kernel with ZERO global round-trips!
// grid (MOE_K, T), block 128 (assumes inter == 512)
extern "C" __global__ void __launch_bounds__(128) moe_trellis_swiglu_prep_dn(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ sel,
    const float* __restrict__ wts,
    const float* __restrict__ gu_inner, // [T, 8, 1024]
    float* __restrict__ h_had_out,      // [T, 8, 512]
    int inter
) {
    const int t = blockIdx.y;
    const int j = blockIdx.x;
    const int e = sel[(size_t)t * MOE_K + j];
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

    *reinterpret_cast<float4*>(h_had_out + ((size_t)t * MOE_K + j) * inter + col0) =
        make_float4(h0, h1, h2, h3);
}

// Step 5: Post-Down Hadamard-128 * dn_svh summed across all resident trellis picks `j = 0..7` -> `y_out[t, D]`!
//   Adds into `y_out` (`add_mode == 1`) or overwrites (`add_mode == 0`, e.g. pure trellis layer!).
// grid (D / 512 = 4, T), block 128
extern "C" __global__ void __launch_bounds__(128) moe_trellis_down_reduce(
    const ExpertSlot* __restrict__ tab,
    const int* __restrict__ sel,
    const float* __restrict__ dn_inner, // [T, 8, D]
    float* __restrict__ y_out,          // [T, D] (local or mapped xch_y_gpu1!)
    int D,
    int add_mode
) {
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 4 + warp;
    if (b * 128 >= D) return;
    const int col0 = b * 128 + lane * 4;
    const float inv_s = rsqrtf(128.0f);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int j = 0; j < MOE_K; ++j) {
        const int e = sel[(size_t)t * MOE_K + j];
        const ExpertSlot s = tab[e];
        if (s.dn_ptr == 0 || s.dn_fmt != 1) continue;
        float4 v = *reinterpret_cast<const float4*>(dn_inner + ((size_t)t * MOE_K + j) * D + col0);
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
        const __half* svh = reinterpret_cast<const __half*>(s.dn_aux2);
        s0 = fmaf(v0 * inv_s, __half2float(svh[col0 + 0]), s0);
        s1 = fmaf(v1 * inv_s, __half2float(svh[col0 + 1]), s1);
        s2 = fmaf(v2 * inv_s, __half2float(svh[col0 + 2]), s2);
        s3 = fmaf(v3 * inv_s, __half2float(svh[col0 + 3]), s3);
    }

    float* dst = y_out + (size_t)t * D + col0;
    if (add_mode) {
        float4 cur = *reinterpret_cast<const float4*>(dst);
        *reinterpret_cast<float4*>(dst) = make_float4(cur.x + s0, cur.y + s1, cur.z + s2, cur.w + s3);
    } else {
        *reinterpret_cast<float4*>(dst) = make_float4(s0, s1, s2, s3);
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
//   `mlp_out[t, d] = y_gpu0[t, d] + (y_gpu1 ? y_gpu1[t, d] : 0) + sigmoid(sh_gate[t]) * y_sh[t, d]`
//   `streams[t, c, d] += post[t, c] * mlp_out[t, d]`
// grid (ceil(T * D / 256)), block 256
extern "C" __global__ void moe_combine_hc(
    float* __restrict__ streams,          // [T, 4, D]
    const float* __restrict__ post,       // [T, 4]
    const float* __restrict__ y_gpu0,     // [T, D]
    const float* __restrict__ y_gpu1,     // [T, D] (mapped host or nullptr)
    const float* __restrict__ y_sh,       // [T, D]
    const float* __restrict__ sh_gate,    // [T] (pre-sigmoid scalar per token)
    int T,
    int D,
    int HC
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    const int t = idx / D;
    const int d = idx % D;
    float total = y_gpu0[idx];
    if (y_gpu1) total += y_gpu1[idx];
    total = fmaf(sigmoidf(sh_gate[t]), y_sh[idx], total);

    float* st = streams + (size_t)t * HC * D + d;
    const float* pt = post + (size_t)t * HC;
    for (int c = 0; c < HC; ++c) {
        st[c * D] = fmaf(pt[c], total, st[c * D]);
    }
}
