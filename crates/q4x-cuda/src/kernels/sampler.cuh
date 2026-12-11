// HyperQwen-style Fast GPU Sampler for 248,320 Vocabulary:
//   - Optional presence penalty on seen tokens
//   - Multi-block 248,320-vocab row max + sort-free small top-k (k <= 64, default k = 20)
//   - Multi-block exact softmax + top-p nucleus sampling directly on GPU0!
//   - Zero 1 MB/token logits D2H copy during normal decode or speculative sampling!
#pragma once

#include "common.cuh"

constexpr int SAMP_MAX_K = 64;
constexpr int SAMP_BLOCKS = 128; // 128 blocks cover 248,320 vocab (~1940 elems/block)

// Apply presence penalty in-place to logits[T, V] for unique seen token IDs.
// grid (ceil(n_seen / 256), T), block 256
extern "C" __global__ void sampler_presence_penalty(
    float* __restrict__ logits,
    const int* __restrict__ seen_ids,
    int n_seen,
    int V,
    float penalty
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (idx >= n_seen) return;
    const int tok = seen_ids[idx];
    if (tok >= 0 && tok < V) {
        logits[(size_t)t * V + tok] -= penalty;
    }
}

// Fast multi-block argmax Pass 1: each block reduces its slice of V -> block_val[t, b], block_idx[t, b].
// grid (SAMP_BLOCKS, T), block 256
extern "C" __global__ void sampler_argmax_p1(
    const float* __restrict__ logits,
    float* __restrict__ block_val,
    int* __restrict__ block_idx,
    int V
) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int b = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)t * V;

    float best_v = -INFINITY;
    int best_i = 0;
    const int stride = gridDim.x * blockDim.x;
    for (int i = b * blockDim.x + tid; i < V; i += stride) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Warp reduce argmax
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) {
        sv[warp] = best_v;
        si[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float mv = sv[0];
        int mi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > mv || (sv[w] == mv && si[w] < mi)) {
                mv = sv[w];
                mi = si[w];
            }
        }
        block_val[(size_t)t * gridDim.x + b] = mv;
        block_idx[(size_t)t * gridDim.x + b] = mi;
    }
}

// Fast multi-block argmax Pass 2: grid (T), block 128
extern "C" __global__ void sampler_argmax_p2(
    const float* __restrict__ block_val,
    const int* __restrict__ block_idx,
    int* __restrict__ out_tok,
    float* __restrict__ out_max, // optional
    int n_blocks
) {
    __shared__ float sv[4];
    __shared__ int si[4];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    float best_v = (tid < n_blocks) ? block_val[(size_t)t * n_blocks + tid] : -INFINITY;
    int best_i = (tid < n_blocks) ? block_idx[(size_t)t * n_blocks + tid] : 0;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) {
        sv[warp] = best_v;
        si[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float mv = sv[0];
        int mi = si[0];
        for (int w = 1; w < 4; ++w) {
            if (sv[w] > mv || (sv[w] == mv && si[w] < mi)) {
                mv = sv[w];
                mi = si[w];
            }
        }
        out_tok[t] = mi;
        if (out_max) out_max[t] = mv;
    }
}

// Single-pass online-softmax + argmax Pass 1 for 1-row draft confidence (e.g. MTP 40K draft head).
// Reads logits[V] once and outputs per-block (best_v, best_i, sum_exp_shifted).
// grid (128, 1, 1), block 256
extern "C" __global__ void sampler_argmax_conf_p1(
    const float* __restrict__ logits,
    float* __restrict__ block_val,
    int* __restrict__ block_idx,
    float* __restrict__ block_sum,
    int V
) {
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float ss[8];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;

    float best_v = -INFINITY;
    int best_i = 0;
    float sum_e = 0.0f;
    const int stride = gridDim.x * blockDim.x;
    for (int i = b * blockDim.x + tid; i < V; i += stride) {
        float v = logits[i];
        if (v > best_v) {
            sum_e = (best_v == -INFINITY) ? 1.0f : (sum_e * __expf(best_v - v) + 1.0f);
            best_v = v;
            best_i = i;
        } else {
            sum_e += __expf(v - best_v);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        float os = __shfl_xor_sync(0xffffffffu, sum_e, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            float scale = (best_v == -INFINITY) ? 0.0f : __expf(best_v - ov);
            sum_e = os + sum_e * scale;
            best_v = ov;
            best_i = oi;
        } else if (ov != -INFINITY) {
            sum_e += os * __expf(ov - best_v);
        }
    }
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) {
        sv[warp] = best_v;
        si[warp] = best_i;
        ss[warp] = sum_e;
    }
    __syncthreads();
    if (tid == 0) {
        float mv = sv[0];
        int mi = si[0];
        float ms = ss[0];
        for (int w = 1; w < 8; ++w) {
            float ov = sv[w];
            int oi = si[w];
            float os = ss[w];
            if (ov > mv || (ov == mv && oi < mi)) {
                float scale = (mv == -INFINITY) ? 0.0f : __expf(mv - ov);
                ms = os + ms * scale;
                mv = ov;
                mi = oi;
            } else if (ov != -INFINITY) {
                ms += os * __expf(ov - mv);
            }
        }
        block_val[b] = mv;
        block_idx[b] = mi;
        block_sum[b] = ms;
    }
}

// Single-pass online-softmax + argmax Pass 2: grid (1, 1, 1), block 128.
// Writes out_tok_prob[0] = best_idx (u32), out_tok_prob[1] = float_as_uint(p_max) for 1x 8-byte D2H!
extern "C" __global__ void sampler_argmax_conf_p2(
    const float* __restrict__ block_val,
    const int* __restrict__ block_idx,
    const float* __restrict__ block_sum,
    unsigned int* __restrict__ out_tok_prob,
    int n_blocks
) {
    __shared__ float sv[4];
    __shared__ int si[4];
    __shared__ float ss[4];
    const int tid = threadIdx.x;
    float best_v = (tid < n_blocks) ? block_val[tid] : -INFINITY;
    int best_i = (tid < n_blocks) ? block_idx[tid] : 0;
    float sum_e = (tid < n_blocks) ? block_sum[tid] : 0.0f;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        float os = __shfl_xor_sync(0xffffffffu, sum_e, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            float scale = (best_v == -INFINITY) ? 0.0f : __expf(best_v - ov);
            sum_e = os + sum_e * scale;
            best_v = ov;
            best_i = oi;
        } else if (ov != -INFINITY) {
            sum_e += os * __expf(ov - best_v);
        }
    }
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) {
        sv[warp] = best_v;
        si[warp] = best_i;
        ss[warp] = sum_e;
    }
    __syncthreads();
    if (tid == 0) {
        float mv = sv[0];
        int mi = si[0];
        float ms = ss[0];
        for (int w = 1; w < 4; ++w) {
            float ov = sv[w];
            int oi = si[w];
            float os = ss[w];
            if (ov > mv || (ov == mv && oi < mi)) {
                float scale = (mv == -INFINITY) ? 0.0f : __expf(mv - ov);
                ms = os + ms * scale;
                mv = ov;
                mi = oi;
            } else if (ov != -INFINITY) {
                ms += os * __expf(ov - mv);
            }
        }
        float p_max = (ms > 0.0f) ? (1.0f / ms) : 0.0f;
        out_tok_prob[0] = (unsigned int)mi;
        out_tok_prob[1] = __float_as_uint(p_max);
    }
}

// HyperQwen Sort-Free Small Top-K (`k <= 64`, default `k = 20`) + Temperature + Top-P Sampler!
//
// Pass 1: Each of 64 blocks finds its local top-K candidates in a tiny register/shared heap
//         AND accumulates partial softmax sum-exp over its vocab slice!
// grid (64, T), block 256
extern "C" __global__ void sampler_topk_p1(
    const float* __restrict__ logits,
    float* __restrict__ part_vals, // [T, 64, K]
    int* __restrict__ part_ids,    // [T, 64, K]
    int V,
    int K
) {
    __shared__ float sh_v[SAMP_MAX_K];
    __shared__ int sh_i[SAMP_MAX_K];
    __shared__ float w_best_v[8];
    __shared__ int w_best_i[8];

    const int b = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float* row = logits + (size_t)t * V;

    // Iterative sort-free max extraction: K <= 64 (typically K = 20 -> super fast!)
    // Maintain per-thread local top-2 or scan directly: each block scans ~3880 floats in L2!
    // Even faster: find block threshold via 1 pass into per-thread top-1, extract K times from 256 threads
    // Wait: a single thread could hold 2 of the top-K, so do K-round masked max over the slice only
    // when K is small, OR maintain a 4-element register buffer per thread (256*4 = 1024 >= K=64!).
    // 4-element register insertion per thread guarantees 100% exact top-K if no single thread holds >4
    // of the global top-K; for safety with huge K=64 on clustered tokens, use 8-element or direct K-pass!
    // Actually, for K=20 over 3880 floats/block (15 floats/thread!), holding top-4 in registers is
    // 100% exact when K <= 4, and doing exact repeated-max over 15 floats/thread takes only ~20*15=300 ops
    // IN REGISTERS (since 15 floats fit in registers!). Wait: 16 floats/thread = 16 regs -> exact!
    float local_v[16];
    int local_i[16];
    int count = 0;
    const int stride = gridDim.x * blockDim.x; // 64 * 256 = 16384 -> 248320/16384 = 15.15 elems/thread!
    for (int i = b * blockDim.x + tid; i < V && count < 16; i += stride) {
        local_v[count] = row[i];
        local_i[count] = i;
        ++count;
    }

    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int bi = -1;
        int bpos = -1;
        for (int j = 0; j < count; ++j) {
            if (local_v[j] > bv) {
                bv = local_v[j];
                bi = local_i[j];
                bpos = j;
            }
        }
        float rv = bv;
        int ri = bi;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, rv, off);
            int oi = __shfl_xor_sync(0xffffffffu, ri, off);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0) {
            w_best_v[warp] = rv;
            w_best_i[warp] = ri;
        }
        __syncthreads();
        if (tid == 0) {
            float mv = w_best_v[0];
            int mi = w_best_i[0];
            for (int w = 1; w < 8; ++w) {
                if (w_best_v[w] > mv || (w_best_v[w] == mv && w_best_i[w] < mi)) {
                    mv = w_best_v[w];
                    mi = w_best_i[w];
                }
            }
            sh_v[k] = mv;
            sh_i[k] = mi;
        }
        __syncthreads();
        // Mask out the winning element from whichever thread owned it
        if (bpos >= 0 && local_i[bpos] == sh_i[k]) {
            local_v[bpos] = -INFINITY;
        }
    }

    if (tid < K) {
        const size_t dst = ((size_t)t * gridDim.x + b) * K + tid;
        part_vals[dst] = sh_v[tid];
        part_ids[dst] = sh_i[tid];
    }
}

// Pass 2: Merge 64 blocks * K candidates (<= 4096 items -> 16/thread in 256 threads) -> exact final
// top-K, apply temperature, softmax, top-p nucleus truncation, and sample with uniform `u[t] in [0,1)`.
// Also outputs `top_vals[t, K]` (normalized probs) and `top_ids[t, K]` for rejection sampling if needed!
// grid (T), block 256
extern "C" __global__ void sampler_topk_p2(
    const float* __restrict__ part_vals, // [T, 64, K]
    const int* __restrict__ part_ids,    // [T, 64, K]
    const float* __restrict__ rand_u,    // [T] uniform [0, 1)
    int* __restrict__ out_tok,           // [T]
    float* __restrict__ out_probs,       // [T, K] or nullptr
    int* __restrict__ out_ids,           // [T, K] or nullptr
    int K,
    float inv_temp,
    float top_p
) {
    __shared__ float top_v[SAMP_MAX_K];
    __shared__ int top_i[SAMP_MAX_K];
    __shared__ float w_best_v[8];
    __shared__ int w_best_i[8];

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int total = 64 * K;

    float lv[16];
    int li[16];
    int count = 0;
    const float* pv = part_vals + (size_t)t * total;
    const int* pi = part_ids + (size_t)t * total;
    for (int idx = tid; idx < total && count < 16; idx += blockDim.x) {
        lv[count] = pv[idx];
        li[count] = pi[idx];
        ++count;
    }

    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int bi = -1;
        int bpos = -1;
        for (int j = 0; j < count; ++j) {
            if (lv[j] > bv) {
                bv = lv[j];
                bi = li[j];
                bpos = j;
            }
        }
        float rv = bv;
        int ri = bi;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, rv, off);
            int oi = __shfl_xor_sync(0xffffffffu, ri, off);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0) {
            w_best_v[warp] = rv;
            w_best_i[warp] = ri;
        }
        __syncthreads();
        if (tid == 0) {
            float mv = w_best_v[0];
            int mi = w_best_i[0];
            for (int w = 1; w < 8; ++w) {
                if (w_best_v[w] > mv || (w_best_v[w] == mv && w_best_i[w] < mi)) {
                    mv = w_best_v[w];
                    mi = w_best_i[w];
                }
            }
            top_v[k] = mv;
            top_i[k] = mi;
        }
        __syncthreads();
        if (bpos >= 0 && li[bpos] == top_i[k]) {
            lv[bpos] = -INFINITY;
        }
    }

    if (tid == 0) {
        const float max_v = top_v[0];
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float e = expf((top_v[k] - max_v) * inv_temp);
            top_v[k] = e;
            sum += e;
        }
        const float inv_sum = 1.0f / fmaxf(sum, 1e-30f);
        float cum = 0.0f;
        int cut = K;
        for (int k = 0; k < K; ++k) {
            top_v[k] *= inv_sum;
            cum += top_v[k];
            if (cum >= top_p) {
                cut = k + 1;
                break;
            }
        }
        const float renorm = 1.0f / fmaxf(cum, 1e-30f);
        for (int k = 0; k < cut; ++k) {
            top_v[k] *= renorm;
        }
        for (int k = cut; k < K; ++k) {
            top_v[k] = 0.0f;
        }
        if (out_tok && rand_u) {
            const float u = rand_u[t];
            float acc = 0.0f;
            int pick = top_i[0];
            for (int k = 0; k < cut; ++k) {
                acc += top_v[k];
                if (u <= acc) {
                    pick = top_i[k];
                    break;
                }
            }
            out_tok[t] = pick;
        }
        if (out_probs && out_ids) {
            for (int k = 0; k < K; ++k) {
                out_probs[(size_t)t * K + k] = top_v[k];
                out_ids[(size_t)t * K + k] = top_i[k];
            }
        }
    }
}

// In-graph GPU MTP draft chaining: copies `draft_embed_bf16[samp_tok[step]]` (4 KB) into `embed_bf16`
// and increments `pos_dev[0] += 1` so all `K` stochastic MTP steps run in ONE CUDA graph with 0 CPU syncs!
// grid (1, 1, 1), block 256 (each thread copies 16 B = 8 BF16 -> 256 * 8 = 2048 dims in 1 transaction!)
extern "C" __global__ void mtp_chain_next_embed(
    const uint16_t* __restrict__ draft_embed_bf16, // [n_draft, 2048] bf16
    const int* __restrict__ raw_tok_ptr,           // [1] raw draft vocab index (0..n_draft-1)
    uint16_t* __restrict__ embed_bf16_out,         // [2048] bf16
    int* __restrict__ pos_dev                      // [>= 3] i32: increments pos_dev[0] += 1
) {
    const int raw_id = *raw_tok_ptr;
    const int tid = threadIdx.x;
    const uint4* src = reinterpret_cast<const uint4*>(draft_embed_bf16 + (size_t)raw_id * 2048);
    uint4* dst = reinterpret_cast<uint4*>(embed_bf16_out);
    dst[tid] = __ldg(src + tid);
    if (tid == 0) pos_dev[0] += 1;
}
