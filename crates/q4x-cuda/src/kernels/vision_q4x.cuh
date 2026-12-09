// Qwen4-35B-A3B Native BF16 Vision Tower (`qwen4_moe_vision`, SM86).
//
// Architecture:
//   - depth = 27, hidden_size = 1152, num_heads = 16 (head_dim = 72), intermediate_size = 4304
//   - patch_size = 16, temporal_patch_size = 2, spatial_merge_size = 2, out_hidden_size = 2048
//   - Bilinear interpolated 48x48 learned pos_embed (align_corners = true)
//   - Axial 2D Vision RoPE (theta = 10000.0, rotate_half over full 72-dim head)
//   - Bidirectional self-attention (per-image), LayerNorm (eps = 1e-6), gelu_pytorch_tanh MLP
//   - PatchMerger: LayerNorm(1152) -> reshape [-1, 4608] -> Linear(4608,4608) -> exact GELU -> Linear(4608,2048)
#pragma once

#include "common.cuh"

// Add patch_embed bias + bilinearly interpolated pos_embed (4 taps) to patch GEMM output.
// `y[n, d] = x[n, d] + bias[d] + sum_{k=0..3} w[n, k] * pos_embed[idx[n, k], d]`
// grid (N), block 256
extern "C" __global__ void __launch_bounds__(256) vis_patch_add_pos_f32(
    float* __restrict__ y,                 // [N, D] f32 (in/out)
    const uint16_t* __restrict__ bias,     // [D] bf16
    const uint16_t* __restrict__ pos_emb,  // [2304, D] bf16
    const int* __restrict__ interp_idx,    // [N, 4] i32
    const float* __restrict__ interp_w,    // [N, 4] f32
    int D
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int i0 = interp_idx[n * 4 + 0];
    const int i1 = interp_idx[n * 4 + 1];
    const int i2 = interp_idx[n * 4 + 2];
    const int i3 = interp_idx[n * 4 + 3];
    const float w0 = interp_w[n * 4 + 0];
    const float w1 = interp_w[n * 4 + 1];
    const float w2 = interp_w[n * 4 + 2];
    const float w3 = interp_w[n * 4 + 3];
    float* row = y + (size_t)n * D;
    const uint16_t* p0 = pos_emb + (size_t)i0 * D;
    const uint16_t* p1 = pos_emb + (size_t)i1 * D;
    const uint16_t* p2 = pos_emb + (size_t)i2 * D;
    const uint16_t* p3 = pos_emb + (size_t)i3 * D;

    for (int d = tid; d < D; d += 256) {
        float pe = w0 * bf16_to_f32(p0[d])
                 + w1 * bf16_to_f32(p1[d])
                 + w2 * bf16_to_f32(p2[d])
                 + w3 * bf16_to_f32(p3[d]);
        row[d] = row[d] + bf16_to_f32(bias[d]) + pe;
    }
}

// Standard LayerNorm (`(x - mean) * rsqrt(var + eps) * w + b`) from FP32 -> BF16 (ready for cuBLAS!).
// Uses volatile shared memory broadcasts to avoid NVCC 13.5 PTXAS LDS-before-STS hoisting.
// grid (N), block 256
extern "C" __global__ void __launch_bounds__(256) vis_layernorm_f32_to_bf16(
    const float* __restrict__ x,        // [N, D] f32
    const uint16_t* __restrict__ w,     // [D] bf16
    const uint16_t* __restrict__ b,     // [D] bf16
    uint16_t* __restrict__ out_bf16,    // [N, D] bf16
    int D,
    float eps
) {
    __shared__ float sh_sum[8];
    __shared__ float sh_sq[8];
    volatile float* vsh_sum = sh_sum;
    volatile float* vsh_sq = sh_sq;
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = x + (size_t)n * D;
    uint16_t* dst = out_bf16 + (size_t)n * D;

    float s = 0.0f;
    for (int d = tid; d < D; d += 256) s += row[d];
    s = warp_sum(s);
    if ((tid & 31) == 0) vsh_sum[tid >> 5] = s;
    __syncthreads();
    if (tid < 32) {
        float tot = (tid < 8) ? vsh_sum[tid] : 0.0f;
        tot = warp_sum(tot);
        if (tid == 0) vsh_sum[0] = tot / (float)D;
    }
    __syncthreads();
    const float mean = vsh_sum[0];

    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float diff = row[d] - mean;
        sq = fmaf(diff, diff, sq);
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) vsh_sq[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float tot = (tid < 8) ? vsh_sq[tid] : 0.0f;
        tot = warp_sum(tot);
        if (tid == 0) vsh_sq[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = vsh_sq[0];

    for (int d = tid; d < D; d += 256) {
        float y = (row[d] - mean) * inv * bf16_to_f32(w[d]) + bf16_to_f32(b[d]);
        dst[d] = f32_to_bf16(y);
    }
}

// Split QKV `[N, 3, H, D]` (+ bias `[3*H*D]`) into `Q, K, V [H, N, D]` FP32 and apply
// exact axial 2D Vision RoPE (`cos, sin` `[N, D/2]`, duplicated `[f, f]` with `rotate_half`).
// grid (N, H), block 128 (threads 0..D-1 active, D = 72)
extern "C" __global__ void __launch_bounds__(128) vis_qkv_rope_split(
    const float* __restrict__ qkv,       // [N, 3 * H * D] f32
    const uint16_t* __restrict__ bias,   // [3 * H * D] bf16
    const float* __restrict__ cos_half,  // [N, D/2] f32
    const float* __restrict__ sin_half,  // [N, D/2] f32
    float* __restrict__ q_out,           // [H, N, D] f32
    float* __restrict__ k_out,           // [H, N, D] f32
    float* __restrict__ v_out,           // [H, N, D] f32
    int N,
    int H,
    int D
) {
    __shared__ float sq[128];
    __shared__ float sk[128];
    const int n = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int HD = H * D;
    const int half_d = D >> 1;

    if (d < D) {
        const size_t base = (size_t)n * (3 * HD);
        const int off_q = 0 * HD + h * D + d;
        const int off_k = 1 * HD + h * D + d;
        const int off_v = 2 * HD + h * D + d;
        sq[d] = qkv[base + off_q] + bf16_to_f32(bias[off_q]);
        sk[d] = qkv[base + off_k] + bf16_to_f32(bias[off_k]);
        v_out[((size_t)h * N + n) * D + d] = qkv[base + off_v] + bf16_to_f32(bias[off_v]);
    }
    __syncthreads();

    if (d < D) {
        const int pair = (d < half_d) ? d : (d - half_d);
        const float c = cos_half[(size_t)n * half_d + pair];
        const float s = sin_half[(size_t)n * half_d + pair];
        float qv, kv;
        if (d < half_d) {
            qv = sq[d] * c - sq[d + half_d] * s;
            kv = sk[d] * c - sk[d + half_d] * s;
        } else {
            qv = sq[d] * c + sq[d - half_d] * s;
            kv = sk[d] * c + sk[d - half_d] * s;
        }
        const size_t dst = ((size_t)h * N + n) * D + d;
        q_out[dst] = qv;
        k_out[dst] = kv;
    }
}

// Bidirectional exact online-softmax self-attention on `Q, K, V [H, N, D=72]` -> `out [N, H*D]` BF16!
// 8 warps per CTA (256 threads = 8 query tokens), cooperatively tiling 32 K/V tokens into SMEM (18 KB).
// grid (ceil(N / 8), H), block 256
extern "C" __global__ void __launch_bounds__(256) vis_full_attn_bf16(
    const float* __restrict__ q,       // [H, N, 72] f32
    const float* __restrict__ k,       // [H, N, 72] f32
    const float* __restrict__ v,       // [H, N, 72] f32
    uint16_t* __restrict__ out_bf16,   // [N, H * 72] bf16
    int N,
    int H,
    float scale
) {
    constexpr int D = 72;
    constexpr int BC = 32;
    __shared__ float s_k[BC][D];
    __shared__ float s_v[BC][D];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qi = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    const bool valid_q = (qi < N);

    const int d0 = lane;
    const int d1 = lane + 32;
    const int d2 = lane + 64;
    const bool has_d2 = (d2 < D);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (valid_q) {
        const float* q_row = q + ((size_t)h * N + qi) * D;
        q0 = q_row[d0];
        q1 = q_row[d1];
        q2 = has_d2 ? q_row[d2] : 0.0f;
    }

    const float* k_head = k + (size_t)h * N * D;
    const float* v_head = v + (size_t)h * N * D;

    float m = -INFINITY;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (int k0 = 0; k0 < N; k0 += BC) {
        const int k_rem = min(BC, N - k0);
        for (int r = warp; r < k_rem; r += 8) {
            const float* kg = k_head + (size_t)(k0 + r) * D;
            const float* vg = v_head + (size_t)(k0 + r) * D;
            s_k[r][d0] = kg[d0];
            s_k[r][d1] = kg[d1];
            if (has_d2) s_k[r][d2] = kg[d2];
            s_v[r][d0] = vg[d0];
            s_v[r][d1] = vg[d1];
            if (has_d2) s_v[r][d2] = vg[d2];
        }
        __syncthreads();

        if (valid_q) {
            for (int j = 0; j < k_rem; ++j) {
                const float* kr = s_k[j];
                const float* vr = s_v[j];
                float dot = q0 * kr[d0] + q1 * kr[d1] + (has_d2 ? (q2 * kr[d2]) : 0.0f);
                dot = warp_sum(dot) * scale;

                const float m_new = fmaxf(m, dot);
                const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
                const float p = __expf(dot - m_new);
                l = l * alpha + p;
                o0 = o0 * alpha + p * vr[d0];
                o1 = o1 * alpha + p * vr[d1];
                if (has_d2) o2 = o2 * alpha + p * vr[d2];
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        uint16_t* dst = out_bf16 + (size_t)qi * (H * D) + h * D;
        dst[d0] = f32_to_bf16(o0 * inv_l);
        dst[d1] = f32_to_bf16(o1 * inv_l);
        if (has_d2) dst[d2] = f32_to_bf16(o2 * inv_l);
    }
}

// Residual + bias add: `res[n, d] += x[n, d] + bias[d]` (in-place on `res`).
// grid (ceil((N * D) / 256)), block 256
extern "C" __global__ void __launch_bounds__(256) vis_add_bias_res_f32(
    float* __restrict__ res,            // [N, D] f32 (in/out)
    const float* __restrict__ x,        // [N, D] f32
    const uint16_t* __restrict__ bias,  // [D] bf16
    int N,
    int D
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = N * D;
    if (idx >= tot) return;
    const int d = idx % D;
    res[idx] = res[idx] + x[idx] + bf16_to_f32(bias[d]);
}

// Fused `bias + gelu_pytorch_tanh` -> BF16 (for ViT MLP `linear_fc1`).
// grid (ceil((N * D) / 256)), block 256
extern "C" __global__ void __launch_bounds__(256) vis_add_bias_gelu_tanh_bf16(
    const float* __restrict__ x,        // [N, D] f32
    const uint16_t* __restrict__ bias,  // [D] bf16
    uint16_t* __restrict__ out_bf16,    // [N, D] bf16
    int N,
    int D
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = N * D;
    if (idx >= tot) return;
    const int d = idx % D;
    const float v = x[idx] + bf16_to_f32(bias[d]);
    const float c = 0.7978845608028654f; // sqrt(2 / pi)
    const float t = tanhf(c * (v + 0.044715f * v * v * v));
    out_bf16[idx] = f32_to_bf16(0.5f * v * (1.0f + t));
}

// Fused `bias + exact GELU` (`0.5 * x * (1 + erf(x / sqrt(2)))`) -> BF16 (for PatchMerger `linear_fc1`).
// grid (ceil((N * D) / 256)), block 256
extern "C" __global__ void __launch_bounds__(256) vis_add_bias_gelu_exact_bf16(
    const float* __restrict__ x,        // [N, D] f32
    const uint16_t* __restrict__ bias,  // [D] bf16
    uint16_t* __restrict__ out_bf16,    // [N, D] bf16
    int N,
    int D
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = N * D;
    if (idx >= tot) return;
    const int d = idx % D;
    const float v = x[idx] + bf16_to_f32(bias[d]);
    out_bf16[idx] = f32_to_bf16(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
}

// Fused `x + bias` -> BF16 (final PatchMerger `linear_fc2` output -> `[N_img, 2048]` BF16 embeddings!).
// grid (ceil((N * D) / 256)), block 256
extern "C" __global__ void __launch_bounds__(256) vis_add_bias_f32_to_bf16(
    const float* __restrict__ x,        // [N, D] f32
    const uint16_t* __restrict__ bias,  // [D] bf16
    uint16_t* __restrict__ out_bf16,    // [N, D] bf16
    int N,
    int D
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = N * D;
    if (idx >= tot) return;
    const int d = idx % D;
    out_bf16[idx] = f32_to_bf16(x[idx] + bf16_to_f32(bias[d]));
}
