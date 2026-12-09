// Shared device helpers and constants for Qwen4-35B-A3B SM86 CUDA kernels.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

constexpr int Q4X_MAXT = 16;   // Max batched decode / verify tokens per step
constexpr int Q4X_D = 2048;    // Hidden size
constexpr int Q4X_HC = 4;      // Hyper-connection stream count
constexpr int Q4X_HCD = 8192;  // 4 * 2048
constexpr int Q4X_LR = 256;    // HC low-rank dimension

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// Warp-cooperative Q8_0 activation emission: the 32 lanes of a warp jointly hold ONE Q8_0 block
// (lane `l` holds element `blk * 32 + l`). Writes `xq[blk * 32 + lane]` and `xd[blk]` (lane 0).
// Every lane of the warp MUST call this (it shuffles).
__device__ __forceinline__ void q8_emit_warp(float v, int8_t* __restrict__ xq, float* __restrict__ xd, size_t blk) {
    const float amax = warp_max(fabsf(v));
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    q = max(-127, min(127, q));
    const int lane = threadIdx.x & 31;
    xq[blk * 32 + lane] = (int8_t)q;
    if (lane == 0) xd[blk] = amax / 127.0f;
}

__device__ __forceinline__ float block_sum(float v, float* sh) {
    // Use `volatile` shared accesses to work around an NVCC 13.5 / PTXAS codegen bug where
    // store-to-load forwarding splits `if (tid == 0) sh[0] = v; __syncthreads(); out = sh[0];`
    // into `@P0 LDS [RZ]` hoisted BEFORE `@!P0 STS [RZ]` and BEFORE `BAR.SYNC` inside loops
    // (which corrupted writer-projection overlays for threads 1..255).
    volatile float* vsh = sh;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    if (lane == 0) vsh[warp] = v;
    __syncthreads();
    v = (threadIdx.x < nwarps) ? vsh[threadIdx.x] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) vsh[0] = v;
    __syncthreads();
    const float out = vsh[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float f16_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint16_t f32_to_f16(float x) {
    return __half_as_ushort(__float2half_rn(x));
}

__device__ __forceinline__ float sigmoidf(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float siluf(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float softplusf(float x) {
    return x > 20.0f ? x : log1pf(__expf(x));
}

// ============================================================================
// SM86 PTX Helpers: cp.async.cg, ldmatrix.x4, streaming L2-bypass stores
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async16_cg(void* smem_dst, const void* gmem_src) {
    const uint32_t dst = smem_u32(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(dst), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void cp_async16_cg_z(void* smem_dst, const void* gmem_src, int src_bytes) {
    const uint32_t dst = smem_u32(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(gmem_src), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t addr = smem_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t addr = smem_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr) : "memory");
}

__device__ __forceinline__ void st_global_cs_u2(void* dst, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y) : "memory");
}

// Convert f32 [n] -> bf16 [n]
extern "C" __global__ void f32_to_bf16_vec(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(src[i]);
}

// Convert f32 [n] -> f16 [n]
extern "C" __global__ void f32_to_f16_vec(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

// Convert bf16 [n] -> f32 [n]
extern "C" __global__ void bf16_to_f32_vec(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_to_f32(src[i]);
}

// Generic row-wise RMSNorm: out[t, d] = x[t, d] * rsqrt(mean(x^2) + eps) * (bias + w[d])
// grid (T), block 256
extern "C" __global__ void rmsnorm_f32_bf16w(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    float* __restrict__ out,
    int dim,
    float eps,
    float weight_bias
) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const float* xt = x + (size_t)t * dim;
    float* ot = out + (size_t)t * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xt[i];
        ss += v * v;
    }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / (float)dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        ot[i] = xt[i] * inv * (weight_bias + bf16_to_f32(w[i]));
    }
}

// Elementwise add: dst[i] += src[i]
extern "C" __global__ void add_inplace_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// Copy [n] f32 across device or mapped buffers
extern "C" __global__ void copy_f32(const float* __restrict__ src, float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// Zero [n] u32 flags (used inside CUDA Graph to reset static dual-GPU flags after Layer 39)
extern "C" __global__ void zero_u32_buf(unsigned int* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0u;
}
