// PCIe Asymmetric Dual-GPU Round-Trip Microbenchmark (GPU0 x16 <-> GPU1 x4)
// Uses CUDA Driver API cuStreamWaitValue32 / cuStreamWriteValue32 over mapped
// pinned host memory (both Write-Combined and Cacheable/WB modes).
//
// Measures exact round-trip latency R:
//   GPU0 writes [payload] to mapped host X -> WriteValue32(ROUTE, seq)
//   GPU1 WaitValue32(ROUTE, seq) -> reads X, writes [payload] to mapped host Y -> WriteValue32(GPU1, seq)
//   GPU0 WaitValue32(GPU1, seq) -> reads Y to device buffer
//
// Compile on .102:
//   /usr/local/cuda/bin/nvcc -O3 -arch=sm_86 probes/pcie_pingpong.cu -lcuda -o /tmp/pcie_pingpong
// Run (under GPU lock!):
//   flock /tmp/q4x-gpu.lock /tmp/pcie_pingpong

#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CU(call)                                                                 \
    do {                                                                               \
        CUresult _err = (call);                                                        \
        if (_err != CUDA_SUCCESS) {                                                    \
            const char* _s = nullptr;                                                  \
            cuGetErrorString(_err, &_s);                                               \
            fprintf(stderr, "CUDA Driver error %d (%s) at %s:%d: %s\n",                \
                    (int)_err, _s ? _s : "?", __FILE__, __LINE__, #call);              \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

#define CHECK_RT(call)                                                                 \
    do {                                                                               \
        cudaError_t _err = (call);                                                     \
        if (_err != cudaSuccess) {                                                     \
            fprintf(stderr, "CUDA Runtime error %d (%s) at %s:%d: %s\n",               \
                    (int)_err, cudaGetErrorString(_err), __FILE__, __LINE__, #call);   \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

// Vectorized 128-bit copy kernel (device <-> mapped host)
__global__ void copy_vec4_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src, int n_vec4, uint32_t salt) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_vec4) {
        uint4 v = src[tid];
        if (tid == 0) v.x ^= salt;
        dst[tid] = v;
    }
}

// GPU1 reads X from mapped host into registers, transforms, writes Y to mapped host
__global__ void relay_vec4_kernel(uint4* __restrict__ y_mapped, const uint4* __restrict__ x_mapped,
                                  uint4* __restrict__ scratch_dev, int n_vec4, uint32_t salt) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_vec4) {
        uint4 v = x_mapped[tid];
        v.x += salt;
        scratch_dev[tid] = v; // force read completion
        y_mapped[tid] = v;
    }
}

// GPU0 reads Y from mapped host and accumulates into device buffer
__global__ void combine_vec4_kernel(uint4* __restrict__ dst_dev, const uint4* __restrict__ y_mapped, int n_vec4) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_vec4) {
        uint4 v = y_mapped[tid];
        uint4 cur = dst_dev[tid];
        cur.x ^= v.x;
        cur.y ^= v.y;
        cur.z ^= v.z;
        cur.w ^= v.w;
        dst_dev[tid] = cur;
    }
}

struct Stats {
    double min_us;
    double p50_us;
    double mean_us;
    double p95_us;
    double p99_us;
    double max_us;
};

static Stats compute_stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double sum = 0.0;
    for (double x : v) sum += x;
    size_t n = v.size();
    auto pct = [&](double p) -> double {
        size_t idx = (size_t)(p * (double)(n - 1));
        return v[idx];
    };
    return Stats{v.front(), pct(0.50), sum / (double)n, pct(0.95), pct(0.99), v.back()};
}

static void measure_bandwidth(int dev) {
    CHECK_RT(cudaSetDevice(dev));
    const size_t bytes = 64ULL << 20; // 64 MB
    void* h_ptr = nullptr;
    void* d_ptr = nullptr;
    CHECK_RT(cudaHostAlloc(&h_ptr, bytes, cudaHostAllocDefault));
    CHECK_RT(cudaMalloc(&d_ptr, bytes));
    memset(h_ptr, 0x5A, bytes);

    cudaEvent_t ev0, ev1;
    CHECK_RT(cudaEventCreate(&ev0));
    CHECK_RT(cudaEventCreate(&ev1));

    // Warmup
    CHECK_RT(cudaMemcpy(d_ptr, h_ptr, bytes, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(h_ptr, d_ptr, bytes, cudaMemcpyDeviceToHost));
    CHECK_RT(cudaDeviceSynchronize());

    float best_h2d = 1e9f, best_d2h = 1e9f;
    for (int i = 0; i < 5; ++i) {
        CHECK_RT(cudaEventRecord(ev0));
        CHECK_RT(cudaMemcpyAsync(d_ptr, h_ptr, bytes, cudaMemcpyHostToDevice));
        CHECK_RT(cudaEventRecord(ev1));
        CHECK_RT(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_RT(cudaEventElapsedTime(&ms, ev0, ev1));
        if (ms < best_h2d) best_h2d = ms;

        CHECK_RT(cudaEventRecord(ev0));
        CHECK_RT(cudaMemcpyAsync(h_ptr, d_ptr, bytes, cudaMemcpyDeviceToHost));
        CHECK_RT(cudaEventRecord(ev1));
        CHECK_RT(cudaEventSynchronize(ev1));
        CHECK_RT(cudaEventElapsedTime(&ms, ev0, ev1));
        if (ms < best_d2h) best_d2h = ms;
    }

    cudaDeviceProp prop;
    CHECK_RT(cudaGetDeviceProperties(&prop, dev));
    printf("GPU%d (%s, PCI %04x:%02x:%02x): H2D = %.2f GB/s, D2H = %.2f GB/s\n",
           dev, prop.name, prop.pciDomainID, prop.pciBusID, prop.pciDeviceID,
           (double)bytes / (best_h2d * 1e6), (double)bytes / (best_d2h * 1e6));

    CHECK_RT(cudaEventDestroy(ev0));
    CHECK_RT(cudaEventDestroy(ev1));
    CHECK_RT(cudaFree(d_ptr));
    CHECK_RT(cudaFreeHost(h_ptr));
}

struct BenchEnv {
    CUcontext ctx0 = nullptr;
    CUcontext ctx1 = nullptr;
    CUstream s0 = nullptr;
    CUstream s1 = nullptr;
    void* h_xch = nullptr;
    CUdeviceptr d0_xch = 0;
    CUdeviceptr d1_xch = 0;
    uint4* d0_src = nullptr;
    uint4* d0_dst = nullptr;
    uint4* d1_scratch = nullptr;
    uint32_t seq = 0;

    static constexpr size_t OFF_ROUTE = 0;
    static constexpr size_t OFF_GPU1  = 64;
    static constexpr size_t OFF_X     = 1024;
    static constexpr size_t OFF_Y     = 1024 + 65536;
    static constexpr size_t XCH_BYTES = 256 * 1024;

    void init(unsigned int host_alloc_flags) {
        CHECK_CU(cuDevicePrimaryCtxRetain(&ctx0, 0));
        CHECK_CU(cuDevicePrimaryCtxRetain(&ctx1, 1));

        CHECK_CU(cuCtxSetCurrent(ctx0));
        CHECK_CU(cuStreamCreate(&s0, CU_STREAM_NON_BLOCKING));
        CHECK_CU(cuMemHostAlloc(&h_xch, XCH_BYTES, host_alloc_flags));
        memset(h_xch, 0, XCH_BYTES);
        CHECK_CU(cuMemHostGetDevicePointer(&d0_xch, h_xch, 0));
        CHECK_RT(cudaMalloc(&d0_src, 65536));
        CHECK_RT(cudaMalloc(&d0_dst, 65536));
        CHECK_RT(cudaMemset(d0_src, 0x33, 65536));
        CHECK_RT(cudaMemset(d0_dst, 0x00, 65536));

        CHECK_CU(cuCtxSetCurrent(ctx1));
        CHECK_CU(cuStreamCreate(&s1, CU_STREAM_NON_BLOCKING));
        CHECK_CU(cuMemHostGetDevicePointer(&d1_xch, h_xch, 0));
        CHECK_RT(cudaMalloc(&d1_scratch, 65536));
        CHECK_RT(cudaMemset(d1_scratch, 0x00, 65536));
        seq = 0;
    }

    void destroy() {
        CHECK_CU(cuCtxSetCurrent(ctx1));
        CHECK_CU(cuStreamSynchronize(s1));
        CHECK_RT(cudaFree(d1_scratch));
        CHECK_CU(cuStreamDestroy(s1));

        CHECK_CU(cuCtxSetCurrent(ctx0));
        CHECK_CU(cuStreamSynchronize(s0));
        CHECK_RT(cudaFree(d0_src));
        CHECK_RT(cudaFree(d0_dst));
        CHECK_CU(cuMemFreeHost(h_xch));
        CHECK_CU(cuStreamDestroy(s0));

        CHECK_CU(cuDevicePrimaryCtxRelease(0));
        CHECK_CU(cuDevicePrimaryCtxRelease(1));
    }

    void enqueue_hop(size_t payload_bytes, bool use_memcpy) {
        uint32_t s = ++seq;
        int n_vec4 = (int)(payload_bytes / sizeof(uint4));
        int threads = 256;
        int blocks = (n_vec4 + threads - 1) / threads;

        // GPU0: publish X -> WriteValue32(ROUTE, s)
        CHECK_CU(cuCtxSetCurrent(ctx0));
        if (payload_bytes > 0) {
            if (use_memcpy) {
                CHECK_CU(cuMemcpyDtoHAsync((char*)h_xch + OFF_X, (CUdeviceptr)d0_src, payload_bytes, s0));
            } else {
                copy_vec4_kernel<<<blocks, threads, 0, (cudaStream_t)s0>>>(
                    (uint4*)(d0_xch + OFF_X), d0_src, n_vec4, s);
            }
        }
        CHECK_CU(cuStreamWriteValue32(s0, d0_xch + OFF_ROUTE, s, CU_STREAM_WRITE_VALUE_DEFAULT));

        // GPU1: WaitValue32(ROUTE, s) -> read X, write Y -> WriteValue32(GPU1, s)
        CHECK_CU(cuCtxSetCurrent(ctx1));
        CHECK_CU(cuStreamWaitValue32(s1, d1_xch + OFF_ROUTE, s, CU_STREAM_WAIT_VALUE_GEQ));
        if (payload_bytes > 0) {
            if (use_memcpy) {
                CHECK_CU(cuMemcpyHtoDAsync((CUdeviceptr)d1_scratch, (char*)h_xch + OFF_X, payload_bytes, s1));
                CHECK_CU(cuMemcpyDtoHAsync((char*)h_xch + OFF_Y, (CUdeviceptr)d1_scratch, payload_bytes, s1));
            } else {
                relay_vec4_kernel<<<blocks, threads, 0, (cudaStream_t)s1>>>(
                    (uint4*)(d1_xch + OFF_Y), (const uint4*)(d1_xch + OFF_X), d1_scratch, n_vec4, s);
            }
        }
        CHECK_CU(cuStreamWriteValue32(s1, d1_xch + OFF_GPU1, s, CU_STREAM_WRITE_VALUE_DEFAULT));

        // GPU0: WaitValue32(GPU1, s) -> combine Y
        CHECK_CU(cuCtxSetCurrent(ctx0));
        CHECK_CU(cuStreamWaitValue32(s0, d0_xch + OFF_GPU1, s, CU_STREAM_WAIT_VALUE_GEQ));
        if (payload_bytes > 0) {
            if (use_memcpy) {
                CHECK_CU(cuMemcpyHtoDAsync((CUdeviceptr)d0_dst, (char*)h_xch + OFF_Y, payload_bytes, s0));
            } else {
                combine_vec4_kernel<<<blocks, threads, 0, (cudaStream_t)s0>>>(
                    d0_dst, (const uint4*)(d0_xch + OFF_Y), n_vec4);
            }
        }
    }

    void sync_both() {
        CHECK_CU(cuCtxSetCurrent(ctx0));
        CHECK_CU(cuStreamSynchronize(s0));
        CHECK_CU(cuCtxSetCurrent(ctx1));
        CHECK_CU(cuStreamSynchronize(s1));
    }

    void run_single_hop_bench(const char* label, size_t payload_bytes, bool use_memcpy, int warmup, int iters) {
        // Measure GPU-side elapsed time on GPU0 with CUevent AND wall-clock time
        CHECK_CU(cuCtxSetCurrent(ctx0));
        CUevent e0, e1;
        CHECK_CU(cuEventCreate(&e0, CU_EVENT_DEFAULT));
        CHECK_CU(cuEventCreate(&e1, CU_EVENT_DEFAULT));

        for (int i = 0; i < warmup; ++i) {
            enqueue_hop(payload_bytes, use_memcpy);
            sync_both();
        }

        std::vector<double> gpu_us;
        std::vector<double> wall_us;
        gpu_us.reserve(iters);
        wall_us.reserve(iters);

        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            CHECK_CU(cuCtxSetCurrent(ctx0));
            CHECK_CU(cuEventRecord(e0, s0));
            enqueue_hop(payload_bytes, use_memcpy);
            CHECK_CU(cuCtxSetCurrent(ctx0));
            CHECK_CU(cuEventRecord(e1, s0));
            CHECK_CU(cuEventSynchronize(e1));
            auto t1 = std::chrono::steady_clock::now();
            float ms = 0.0f;
            CHECK_CU(cuEventElapsedTime(&ms, e0, e1));
            gpu_us.push_back((double)ms * 1000.0);
            wall_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        sync_both();

        Stats gs = compute_stats(gpu_us);
        Stats ws = compute_stats(wall_us);
        printf("  %-26s | GPU-event R: min=%5.1f  p50=%5.1f  mean=%5.1f  p95=%5.1f  p99=%5.1f us | Wall p50=%5.1f p95=%5.1f us\n",
               label, gs.min_us, gs.p50_us, gs.mean_us, gs.p95_us, gs.p99_us, ws.p50_us, ws.p95_us);

        CHECK_CU(cuCtxSetCurrent(ctx0));
        CHECK_CU(cuEventDestroy(e0));
        CHECK_CU(cuEventDestroy(e1));
    }

    void run_chain_bench(const char* label, size_t payload_bytes, bool use_memcpy, int hops, int warmup, int iters) {
        // Enqueue `hops` back-to-back hops (all 40 layers queued asynchronously before syncing),
        // matching real token execution where GPU0+GPU1 run pipelined with zero CPU sync inside a token!
        CHECK_CU(cuCtxSetCurrent(ctx0));
        CUevent e0, e1;
        CHECK_CU(cuEventCreate(&e0, CU_EVENT_DEFAULT));
        CHECK_CU(cuEventCreate(&e1, CU_EVENT_DEFAULT));

        for (int w = 0; w < warmup; ++w) {
            for (int h = 0; h < hops; ++h) enqueue_hop(payload_bytes, use_memcpy);
            sync_both();
        }

        std::vector<double> total_ms;
        std::vector<double> per_hop_us;
        total_ms.reserve(iters);
        per_hop_us.reserve(iters);

        for (int i = 0; i < iters; ++i) {
            CHECK_CU(cuCtxSetCurrent(ctx0));
            CHECK_CU(cuEventRecord(e0, s0));
            for (int h = 0; h < hops; ++h) {
                enqueue_hop(payload_bytes, use_memcpy);
            }
            CHECK_CU(cuCtxSetCurrent(ctx0));
            CHECK_CU(cuEventRecord(e1, s0));
            CHECK_CU(cuEventSynchronize(e1));
            float ms = 0.0f;
            CHECK_CU(cuEventElapsedTime(&ms, e0, e1));
            total_ms.push_back((double)ms);
            per_hop_us.push_back((double)ms * 1000.0 / (double)hops);
        }
        sync_both();

        Stats ph = compute_stats(per_hop_us);
        Stats tm = compute_stats(total_ms);
        printf("  %-26s | 40-hop total: p50=%5.3f ms  p95=%5.3f ms | per-hop R: min=%5.1f  p50=%5.1f  mean=%5.1f  p95=%5.1f us\n",
               label, tm.p50_us, tm.p95_us, ph.min_us, ph.p50_us, ph.mean_us, ph.p95_us);

        CHECK_CU(cuCtxSetCurrent(ctx0));
        CHECK_CU(cuEventDestroy(e0));
        CHECK_CU(cuEventDestroy(e1));
    }
};

static void run_suite(const char* mode_name, unsigned int flags) {
    printf("\n=== Mode: %s ===\n", mode_name);
    BenchEnv env;
    env.init(flags);

    printf("[Single-Hop Latency (500 iters, 50 warmup)]\n");
    env.run_single_hop_bench("0 B (flag-only sync)",        0,     false, 50, 500);
    env.run_single_hop_bench("4 KB (M=1, zero-copy)",       4096,  false, 50, 500);
    env.run_single_hop_bench("32 KB (M=8, zero-copy)",      32768, false, 50, 500);
    env.run_single_hop_bench("4 KB (M=1, cuMemcpyAsync)",   4096,  true,  50, 500);
    env.run_single_hop_bench("32 KB (M=8, cuMemcpyAsync)",  32768, true,  50, 500);

    printf("[40-Hop Chain Latency (40 layers async-enqueued, 100 iters, 20 warmup)]\n");
    env.run_chain_bench("0 B (flag-only 40-hop)",           0,     false, 40, 20, 100);
    env.run_chain_bench("4 KB (M=1, zero-copy 40-hop)",     4096,  false, 40, 20, 100);
    env.run_chain_bench("32 KB (M=8, zero-copy 40-hop)",    32768, false, 40, 20, 100);
    env.run_chain_bench("4 KB (M=1, memcpy 40-hop)",        4096,  true,  40, 20, 100);
    env.run_chain_bench("32 KB (M=8, memcpy 40-hop)",       32768, true,  40, 20, 100);

    env.destroy();
}

int main() {
    CHECK_CU(cuInit(0));
    int count = 0;
    CHECK_CU(cuDeviceGetCount(&count));
    printf("Found %d CUDA devices\n", count);
    if (count < 2) {
        fprintf(stderr, "Need at least 2 GPUs!\n");
        return 1;
    }

    int can_p2p_01 = 0, can_p2p_10 = 0;
    CHECK_RT(cudaDeviceCanAccessPeer(&can_p2p_01, 0, 1));
    CHECK_RT(cudaDeviceCanAccessPeer(&can_p2p_10, 1, 0));
    printf("P2P access: 0->1=%d, 1->0=%d\n", can_p2p_01, can_p2p_10);

    int can_memops0 = 0, can_memops1 = 0;
    CHECK_CU(cuDeviceGetAttribute(&can_memops0, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, 0));
    CHECK_CU(cuDeviceGetAttribute(&can_memops1, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, 1));
    printf("CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1: GPU0=%d, GPU1=%d\n", can_memops0, can_memops1);

    measure_bandwidth(0);
    measure_bandwidth(1);

    run_suite("Mapped + WriteCombined (WC)",
              CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_WRITECOMBINED);
    run_suite("Mapped + Cacheable (WB, non-WC)",
              CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP);

    return 0;
}
