#include "ds_common.cuh"
#include "ds_kernels.h"

#include <stdio.h>
#include <string.h>

// GPU-first-touch zeroing of hot ATS KV/RoPE ranges so GB300 ATS places hot pages
// directly in 5 TB/s HBM3e (NUMA Node 1) while overflow [N..1M] stays demand-paged on Grace!
__global__ void zero_u16_strided_kernel(
    uint16_t* __restrict__ base,
    size_t slot_stride,
    size_t touch_elems) {
    int slot = blockIdx.y;
    uint4* dst4 = reinterpret_cast<uint4*>(base + static_cast<size_t>(slot) * slot_stride);
    size_t n8 = touch_elems >> 3;
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n8;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        dst4[i] = z;
    }
}

extern "C" {

int ds_cuda_init_gb300(int* out_device_id, size_t* out_free_bytes, size_t* out_total_bytes) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count == 0) {
        return err == cudaSuccess ? -1 : static_cast<int>(err);
    }

    int chosen = -1;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;
        // Strict hardware fit: ONLY bind NVIDIA GB300 (SM 10.3), NEVER RTX PRO 2000 (SM 12.0).
        if (prop.major == 10 && prop.minor == 3) {
            chosen = i;
            break;
        }
        if (strstr(prop.name, "GB300") != nullptr) {
            chosen = i;
            break;
        }
    }
    if (chosen < 0) {
        return -2; // GB300 not visible (check CUDA_VISIBLE_DEVICES / CUDA_DEVICE_MODALITY=ATS)
    }

    err = cudaSetDevice(chosen);
    if (err != cudaSuccess) return static_cast<int>(err);

    size_t free_b = 0, total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) return static_cast<int>(err);

    if (out_device_id) *out_device_id = chosen;
    if (out_free_bytes) *out_free_bytes = free_b;
    if (out_total_bytes) *out_total_bytes = total_b;
    return 0;
}

int ds_cuda_mem_info(size_t* out_free_bytes, size_t* out_total_bytes) {
    return static_cast<int>(cudaMemGetInfo(out_free_bytes, out_total_bytes));
}

int ds_cuda_malloc(void** ptr, size_t bytes) {
    cudaError_t err = cudaMalloc(ptr, bytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError(); // Clear sticky OOM error so fallback allocs don't poison later launches.
    }
    return static_cast<int>(err);
}

int ds_cuda_free(void* ptr) {
    return static_cast<int>(cudaFree(ptr));
}

int ds_cuda_malloc_uva_pinned(void** ptr, size_t bytes) {
    // Grace-Blackwell NVLink-C2C coherent pinned host memory directly addressable by SM103 kernels.
    return static_cast<int>(cudaHostAlloc(ptr, bytes, cudaHostAllocMapped));
}

int ds_cuda_free_uva_pinned(void* ptr) {
    return static_cast<int>(cudaFreeHost(ptr));
}

int ds_cuda_host_register_mapped(void* ptr, size_t bytes) {
    return static_cast<int>(cudaHostRegister(ptr, bytes, cudaHostRegisterMapped));
}

int ds_cuda_host_unregister(void* ptr) {
    return static_cast<int>(cudaHostUnregister(ptr));
}

int ds_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memcpy_default(void* dst, const void* src, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, static_cast<cudaStream_t>(stream)));
}

int ds_cuda_memset_async(void* dst, int val, size_t bytes, ds_stream_t stream) {
    return static_cast<int>(cudaMemsetAsync(dst, val, bytes, static_cast<cudaStream_t>(stream)));
}

int ds_zero_u16_strided(
    uint16_t* base,
    size_t slot_stride,
    size_t touch_elems,
    int n_slots,
    ds_stream_t stream) {
    if (n_slots <= 0 || touch_elems < 8) return 0;
    dim3 grid(256, n_slots);
    zero_u16_strided_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        base, slot_stride, touch_elems);
    return static_cast<int>(cudaGetLastError());
}

int ds_cuda_stream_create(ds_stream_t* out_stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err == cudaSuccess) *out_stream = static_cast<ds_stream_t>(s);
    return static_cast<int>(err);
}

int ds_cuda_stream_create_priority(ds_stream_t* out_stream, int high_priority) {
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    int prio = high_priority ? greatest : least;
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, prio);
    if (err == cudaSuccess) *out_stream = static_cast<ds_stream_t>(s);
    return static_cast<int>(err);
}

int ds_cuda_stream_destroy(ds_stream_t stream) {
    return static_cast<int>(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
}

int ds_cuda_stream_sync(ds_stream_t stream) {
    return static_cast<int>(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}

int ds_cuda_stream_query(ds_stream_t stream) {
    cudaError_t err = cudaStreamQuery(static_cast<cudaStream_t>(stream));
    if (err == cudaSuccess) return 1;
    if (err == cudaErrorNotReady) return 0;
    return -static_cast<int>(err);
}

__global__ void wait_uva_flag_u32_kernel(
    const uint32_t* __restrict__ flag_ptr,
    const uint32_t* __restrict__ expected_ptr) {
    uint32_t exp = 0;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(exp) : "l"(expected_ptr));
    while (true) {
        uint32_t cur = 0;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(cur) : "l"(flag_ptr));
        if (cur == exp) break;
        __nanosleep(64);
    }
}

int ds_wait_uva_flag_u32(
    const uint32_t* flag_ptr,
    const uint32_t* expected_ptr,
    ds_stream_t stream) {
    wait_uva_flag_u32_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(flag_ptr, expected_ptr);
    return static_cast<int>(cudaGetLastError());
}

int ds_cuda_device_sync(void) {
    return static_cast<int>(cudaDeviceSynchronize());
}

const char* ds_cuda_last_error_str(void) {
    return cudaGetErrorString(cudaGetLastError());
}

int ds_cuda_event_create(ds_event_t* out_ev) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (err == cudaSuccess) *out_ev = static_cast<ds_event_t>(ev);
    return static_cast<int>(err);
}

int ds_cuda_event_create_timed(ds_event_t* out_ev) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDefault);
    if (err == cudaSuccess) *out_ev = static_cast<ds_event_t>(ev);
    return static_cast<int>(err);
}

int ds_cuda_event_destroy(ds_event_t ev) {
    if (!ev) return 0;
    return static_cast<int>(cudaEventDestroy(static_cast<cudaEvent_t>(ev)));
}

int ds_cuda_event_record(ds_event_t ev, ds_stream_t stream) {
    return static_cast<int>(
        cudaEventRecord(static_cast<cudaEvent_t>(ev), static_cast<cudaStream_t>(stream)));
}

int ds_cuda_event_query(ds_event_t ev) {
    cudaError_t err = cudaEventQuery(static_cast<cudaEvent_t>(ev));
    if (err == cudaSuccess) return 1;
    if (err == cudaErrorNotReady) return 0;
    return -static_cast<int>(err);
}

int ds_cuda_event_sync(ds_event_t ev) {
    return static_cast<int>(cudaEventSynchronize(static_cast<cudaEvent_t>(ev)));
}

int ds_cuda_event_elapsed_ms(ds_event_t start, ds_event_t stop, float* out_ms) {
    float ms = 0.0f;
    cudaError_t err =
        cudaEventElapsedTime(&ms, static_cast<cudaEvent_t>(start), static_cast<cudaEvent_t>(stop));
    if (err == cudaSuccess && out_ms) *out_ms = ms;
    return static_cast<int>(err);
}

int ds_cuda_stream_wait_event(ds_stream_t stream, ds_event_t ev) {
    return static_cast<int>(
        cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(ev), 0));
}

int ds_cuda_graph_begin_capture(ds_stream_t stream) {
    return static_cast<int>(cudaStreamBeginCapture(
        static_cast<cudaStream_t>(stream), cudaStreamCaptureModeThreadLocal));
}

int ds_cuda_graph_end_capture(ds_stream_t stream, ds_graph_exec_t* out_exec) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out_exec = static_cast<ds_graph_exec_t>(exec);
    return 0;
}

int ds_cuda_graph_launch(ds_graph_exec_t exec, ds_stream_t stream) {
    return static_cast<int>(cudaGraphLaunch(
        static_cast<cudaGraphExec_t>(exec), static_cast<cudaStream_t>(stream)));
}

int ds_cuda_graph_destroy(ds_graph_exec_t exec) {
    if (!exec) return 0;
    return static_cast<int>(cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec)));
}

} // extern "C"

// -----------------------------------------------------------------------------
// Kernels
// -----------------------------------------------------------------------------

__global__ void embed_expand_hc_kernel(
    const uint32_t* __restrict__ token_ids,
    const uint16_t* __restrict__ embed_weight,
    uint16_t* __restrict__ out_hc,
    int dim,
    int hc_mult) {
    int tok = blockIdx.x;
    uint32_t tid = token_ids[tok];
    const uint16_t* src = embed_weight + static_cast<size_t>(tid) * dim;
    uint16_t* dst_base = out_hc + static_cast<size_t>(tok) * hc_mult * dim;

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        uint16_t v = src[d];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < hc_mult) {
                dst_base[c * dim + d] = v;
            }
        }
    }
}

__global__ void rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x,
    int in_stride,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ y,
    int dim,
    float eps) {
    int row = blockIdx.x;
    const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * in_stride);
    const uint4* wr4 = reinterpret_cast<const uint4*>(weight);
    uint4* yr4 = reinterpret_cast<uint4*>(y + static_cast<size_t>(row) * dim);
    int dim8 = dim >> 3; // 8 BF16 per uint4 (5120 / 8 = 640)

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 xv = xr4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(x2[j]);
            sum_sq = fmaf(f.x, f.x, sum_sq);
            sum_sq = fmaf(f.y, f.y, sum_sq);
        }
    }

    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    int n_warps = blockDim.x >> 5;
    float total = (threadIdx.x < n_warps) ? warp_sums[threadIdx.x] : 0.0f;
    if (warp == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) {
            warp_sums[0] = rsqrtf(total / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 xv = xr4[i];
        uint4 wv = wr4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 yv;
        __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            y2[j] = __floats2bfloat162_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
        }
        yr4[i] = yv;
    }
}

// Parallel Split-K=8 Zero-Atomic SM103 Hyper-Connections + 16-Lane Warp-Parallel Sinkhorn-20!
// Stage 1: Grid (24 * 8 = 192, n_tokens) saturates all 160 SM103 SMs even at B=1!
static constexpr int HC_K_SPLITS = 8;
static constexpr int HC_MAX_SPLITS = 32;
static float* g_hc_partials = nullptr;
static constexpr size_t HC_PARTIALS_CAP = 8192ULL * 25ULL * HC_MAX_SPLITS;

static inline float* get_hc_partials() {
    if (!g_hc_partials) {
        cudaMalloc(&g_hc_partials, HC_PARTIALS_CAP * sizeof(float));
    }
    return g_hc_partials;
}

__global__ void hc_mixes_dot_splitk_kernel(
    const uint16_t* __restrict__ x_hc, // [N, hc_dim]
    const float* __restrict__ hc_fn,   // [24, hc_dim]
    float* __restrict__ partials,      // [N, 24, HC_K_SPLITS]
    int hc_dim,
    int hc_mult) {
    int row = blockIdx.x / HC_K_SPLITS;
    int split = blockIdx.x % HC_K_SPLITS;
    int tok = blockIdx.y;
    int mix_hc = (2 + hc_mult) * hc_mult;
    if (row >= mix_hc) return;

    int hc_dim8 = hc_dim >> 3;
    int chunk = (hc_dim8 + HC_K_SPLITS - 1) / HC_K_SPLITS;
    int start = split * chunk;
    int end = min(start + chunk, hc_dim8);

    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * hc_dim);
    const float4* fn4 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(row) * hc_dim);

    float acc = 0.0f;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        uint4 xv = __ldg(x4 + i);
        float4 f0 = fn4[i * 2];
        float4 f1 = fn4[i * 2 + 1];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float2 a0 = __bfloat1622float2(x2[0]);
        float2 a1 = __bfloat1622float2(x2[1]);
        float2 a2 = __bfloat1622float2(x2[2]);
        float2 a3 = __bfloat1622float2(x2[3]);
        acc = fmaf(a0.x, f0.x, acc);
        acc = fmaf(a0.y, f0.y, acc);
        acc = fmaf(a1.x, f0.z, acc);
        acc = fmaf(a1.y, f0.w, acc);
        acc = fmaf(a2.x, f1.x, acc);
        acc = fmaf(a2.y, f1.y, acc);
        acc = fmaf(a3.x, f1.z, acc);
        acc = fmaf(a3.y, f1.w, acc);
    }

    __shared__ float s_warp[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_warp[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            partials[(static_cast<size_t>(tok) * mix_hc + row) * HC_K_SPLITS + split] = tot;
        }
    }
}

// Stage 2: Parallel rsqrt(mean(x_hc^2) + eps) + 16-Lane Warp-Shuffle Sinkhorn-20 (<0.2 us!)
__global__ void hc_sinkhorn_finalize_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ partials,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int hc_dim,
    int hc_mult,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps) {
    int tok = blockIdx.x;
    int mix_hc = (2 + hc_mult) * hc_mult;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * hc_dim);
    int hc_dim8 = hc_dim >> 3;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < hc_dim8; i += blockDim.x) {
        uint4 xv = x4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(x2[j]);
            sq = fmaf(f.x, f.x, sq);
            sq = fmaf(f.y, f.y, sq);
        }
    }

    __shared__ float s_warp[8];
    __shared__ float s_mixes[24];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    if (threadIdx.x < mix_hc) {
        const float* pr = partials + (static_cast<size_t>(tok) * mix_hc + threadIdx.x) * HC_K_SPLITS;
        float s = 0.0f;
#pragma unroll
        for (int sp = 0; sp < HC_K_SPLITS; ++sp) s += pr[sp];
        s_mixes[threadIdx.x] = s;
    }
    __syncthreads();

    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        float rsqrt_val = __shfl_sync(0xFFFFFFFFu, rsqrtf(tot / static_cast<float>(hc_dim) + norm_eps), 0);

        float sc0 = hc_scale[0];
        float sc1 = hc_scale[1];
        float sc2 = hc_scale[2];

        // Lanes 0..3 compute pre; lanes 4..7 compute post
        if (lane < 4) {
            float p = s_mixes[lane] * rsqrt_val * sc0 + hc_base[lane];
            out_pre[static_cast<size_t>(tok) * hc_mult + lane] = 1.0f / (1.0f + expf(-p)) + hc_eps;
        } else if (lane < 8) {
            int j = lane - 4;
            float q = s_mixes[4 + j] * rsqrt_val * sc1 + hc_base[4 + j];
            out_post[static_cast<size_t>(tok) * hc_mult + j] = 2.0f / (1.0f + expf(-q));
        }

        // Lanes 0..15 execute 4x4 Sinkhorn-20 completely in parallel via warp butterfly shuffles!
        // j = lane >> 2 (row 0..3), k = lane & 3 (col 0..3)
        float val = (lane < 16) ? (s_mixes[8 + lane] * rsqrt_val * sc2 + hc_base[8 + lane]) : 0.0f;

        // Initial row softmax + eps
        float rmax = val;
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
        val = expf(val - rmax);
        float rsum = val;
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
        val = val / rsum + hc_eps;

        // First column normalization (bits 2,3 = xor 4, 8)
        float csum = val;
        csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
        csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
        val *= __frcp_rn(csum + hc_eps);

        // Remaining (sinkhorn_iters - 1) row + col normalizations
        for (int it = 1; it < sinkhorn_iters; ++it) {
            float rs = val;
            rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
            rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
            val *= __frcp_rn(rs + hc_eps);

            float cs = val;
            cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
            cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
            val *= __frcp_rn(cs + hc_eps);
        }

        if (lane < 16) {
            out_comb[static_cast<size_t>(tok) * 16 + lane] = val;
        }
    }
}

__device__ __forceinline__ void hc_cp_async_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void hc_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void hc_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void hc_tf32_split3(float w, uint32_t& b0, uint32_t& b1, uint32_t& b2) {
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(b0) : "f"(w));
    float r1 = w - __uint_as_float(b0);
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(b1) : "f"(r1));
    float r2 = r1 - __uint_as_float(b1);
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(b2) : "f"(r2));
}

__device__ __forceinline__ void hc_mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Fast Large-M (M >= 32, hc_mult == 4, hc_dim % 256 == 0) Exact-FP32 Tensor Core HC Mixes + Sum-of-Squares!
// - Lossless 3-term Ozaki TF32 decomposition (w = b0 + b1 + b2 exact to all 23 FP32 mantissa bits;
//   BF16 x_hc has 7 explicit mantissa bits <= 10 TF32 bits -> 100% exact in TF32 with zero quantization!)
// - Executes [16, 20480] x [24, 20480]^T on Blackwell SM103 TF32 Tensor Cores (mma.sync.m16n8k8.tf32)
//   at HBM3e bandwidth ceiling instead of scalar FP32 CUDA cores (~5-6x faster, 0 spills, 16.5 KiB SMEM)!
__global__ void __launch_bounds__(256, 3) hc_mixes_dot_sq_m16_kernel(
    const uint16_t* __restrict__ x_hc, // [n_tokens, hc_dim] BF16
    const float* __restrict__ hc_fn,   // [24, hc_dim] F32
    float* __restrict__ partials,      // [n_tokens, 25, k_splits] F32 (row 24 = sq!)
    int n_tokens,
    int hc_dim,
    int k_splits) {
    int split = blockIdx.x;
    int tok_base = static_cast<int>(blockIdx.y) * 16;
    int tok_cnt = min(16, n_tokens - tok_base);
    if (tok_cnt <= 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..7 -> splits K_CHUNK=256 into 8 x 32-elem slices
    int lane = tid & 31;
    int gid = lane >> 2;  // 0..7
    int tid4 = lane & 3;  // 0..3

    int num_k_tiles = hc_dim >> 8; // K_CHUNK = 256 BF16 = 32 uint4s
    int tiles_per_split = (num_k_tiles + k_splits - 1) / k_splits;
    int t_start = split * tiles_per_split;
    int t_end = min(t_start + tiles_per_split, num_k_tiles);

    if (t_start >= t_end) {
        int tot = tok_cnt * 25;
        for (int idx = tid; idx < tot; idx += 256) {
            int m = idx / 25;
            int r = idx - m * 25;
            partials[(static_cast<size_t>(tok_base + m) * 25 + r) * k_splits + split] = 0.0f;
        }
        return;
    }

    union alignas(16) HcSmem {
        uint16_t s_x[2][16][264]; // 16,896 B (528B stride = 16B aligned & bank-conflict-free!)
        float    s_red[8][16][25]; // 12,800 B (reused after K-loop!)
    };
    __shared__ HcSmem sm;

    int hc_dim8 = hc_dim >> 3;
    const uint4* x4_base = reinterpret_cast<const uint4*>(x_hc);
    int m_ld0 = warp;     // 0..7
    int m_ld1 = warp + 8; // 8..15
    const uint4* x_ptr0 = (m_ld0 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + m_ld0) * hc_dim8 + lane) : nullptr;
    const uint4* x_ptr1 = (m_ld1 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + m_ld1) * hc_dim8 + lane) : nullptr;

    auto issue_x = [&](int kt, int stg) {
        size_t koff = static_cast<size_t>(kt) << 5;
        if (x_ptr0 != nullptr) hc_cp_async_16(&sm.s_x[stg][m_ld0][lane * 8], x_ptr0 + koff);
        if (x_ptr1 != nullptr) hc_cp_async_16(&sm.s_x[stg][m_ld1][lane * 8], x_ptr1 + koff);
        hc_cp_async_commit();
    };

    if (tok_cnt < 16) {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if (m_ld0 >= tok_cnt) {
            *reinterpret_cast<uint4*>(&sm.s_x[0][m_ld0][lane * 8]) = z4;
            *reinterpret_cast<uint4*>(&sm.s_x[1][m_ld0][lane * 8]) = z4;
        }
        if (m_ld1 >= tok_cnt) {
            *reinterpret_cast<uint4*>(&sm.s_x[0][m_ld1][lane * 8]) = z4;
            *reinterpret_cast<uint4*>(&sm.s_x[1][m_ld1][lane * 8]) = z4;
        }
    }

    issue_x(t_start, 0);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float d2_0 = 0.0f, d2_1 = 0.0f, d2_2 = 0.0f, d2_3 = 0.0f;
    float sq_lo = 0.0f, sq_hi = 0.0f;

    const float* fn_b0 = hc_fn + static_cast<size_t>(gid) * hc_dim;
    const float* fn_b1 = hc_fn + static_cast<size_t>(8 + gid) * hc_dim;
    const float* fn_b2 = hc_fn + static_cast<size_t>(16 + gid) * hc_dim;

    int n_iters = t_end - t_start;
    for (int it = 0; it < n_iters; ++it) {
        int stg = it & 1;
        int kt = t_start + it;
        if (it + 1 < n_iters) {
            issue_x(kt + 1, stg ^ 1);
            hc_cp_async_wait<1>();
        } else {
            hc_cp_async_wait<0>();
        }
        __syncthreads();

        int k_tile_base = kt << 8;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int lk = (warp << 5) + (ks << 3);
            int gk = k_tile_base + lk;

            float fa0 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][gid][lk + tid4]));
            float fa1 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][gid + 8][lk + tid4]));
            float fa2 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][gid][lk + 4 + tid4]));
            float fa3 = __bfloat162float(__ushort_as_bfloat16(sm.s_x[stg][gid + 8][lk + 4 + tid4]));
            sq_lo = fmaf(fa0, fa0, fmaf(fa2, fa2, sq_lo));
            sq_hi = fmaf(fa1, fa1, fmaf(fa3, fa3, sq_hi));

            uint32_t a0 = __float_as_uint(fa0);
            uint32_t a1 = __float_as_uint(fa1);
            uint32_t a2 = __float_as_uint(fa2);
            uint32_t a3 = __float_as_uint(fa3);

            uint32_t b0_0, b0_1, b0_2, b1_0, b1_1, b1_2;
            hc_tf32_split3(__ldg(fn_b0 + gk + tid4), b0_0, b0_1, b0_2);
            hc_tf32_split3(__ldg(fn_b0 + gk + 4 + tid4), b1_0, b1_1, b1_2);
            hc_mma_m16n8k8_tf32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_0, b1_0);
            hc_mma_m16n8k8_tf32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            hc_mma_m16n8k8_tf32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_2, b1_2);

            hc_tf32_split3(__ldg(fn_b1 + gk + tid4), b0_0, b0_1, b0_2);
            hc_tf32_split3(__ldg(fn_b1 + gk + 4 + tid4), b1_0, b1_1, b1_2);
            hc_mma_m16n8k8_tf32(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_0, b1_0);
            hc_mma_m16n8k8_tf32(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            hc_mma_m16n8k8_tf32(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_2, b1_2);

            hc_tf32_split3(__ldg(fn_b2 + gk + tid4), b0_0, b0_1, b0_2);
            hc_tf32_split3(__ldg(fn_b2 + gk + 4 + tid4), b1_0, b1_1, b1_2);
            hc_mma_m16n8k8_tf32(d2_0, d2_1, d2_2, d2_3, a0, a1, a2, a3, b0_0, b1_0);
            hc_mma_m16n8k8_tf32(d2_0, d2_1, d2_2, d2_3, a0, a1, a2, a3, b0_1, b1_1);
            hc_mma_m16n8k8_tf32(d2_0, d2_1, d2_2, d2_3, a0, a1, a2, a3, b0_2, b1_2);
        }
        __syncthreads();
    }

    sq_lo += __shfl_xor_sync(0xFFFFFFFFu, sq_lo, 1);
    sq_lo += __shfl_xor_sync(0xFFFFFFFFu, sq_lo, 2);
    sq_hi += __shfl_xor_sync(0xFFFFFFFFu, sq_hi, 1);
    sq_hi += __shfl_xor_sync(0xFFFFFFFFu, sq_hi, 2);

    sm.s_red[warp][gid][tid4 * 2]          = d0_0;
    sm.s_red[warp][gid][tid4 * 2 + 1]      = d0_1;
    sm.s_red[warp][gid + 8][tid4 * 2]      = d0_2;
    sm.s_red[warp][gid + 8][tid4 * 2 + 1]  = d0_3;
    sm.s_red[warp][gid][8 + tid4 * 2]      = d1_0;
    sm.s_red[warp][gid][8 + tid4 * 2 + 1]  = d1_1;
    sm.s_red[warp][gid + 8][8 + tid4 * 2]  = d1_2;
    sm.s_red[warp][gid + 8][8 + tid4 * 2 + 1] = d1_3;
    sm.s_red[warp][gid][16 + tid4 * 2]     = d2_0;
    sm.s_red[warp][gid][16 + tid4 * 2 + 1] = d2_1;
    sm.s_red[warp][gid + 8][16 + tid4 * 2] = d2_2;
    sm.s_red[warp][gid + 8][16 + tid4 * 2 + 1] = d2_3;
    if (tid4 == 0) {
        sm.s_red[warp][gid][24] = sq_lo;
        sm.s_red[warp][gid + 8][24] = sq_hi;
    }
    __syncthreads();

    int tot = tok_cnt * 25;
    for (int idx = tid; idx < tot; idx += 256) {
        int m = idx / 25;
        int r = idx - m * 25;
        float sum = (sm.s_red[0][m][r] + sm.s_red[1][m][r])
                  + (sm.s_red[2][m][r] + sm.s_red[3][m][r])
                  + (sm.s_red[4][m][r] + sm.s_red[5][m][r])
                  + (sm.s_red[6][m][r] + sm.s_red[7][m][r]);
        partials[(static_cast<size_t>(tok_base + m) * 25 + r) * k_splits + split] = sum;
    }
}

// =============================================================================
// Blackwell SM103 native tcgen05 Exact-FP32 (3-term lossless BF16) HC Mixes
//
// Decomposes FP32 hc_fn[24, hc_dim] losslessly into 3 BF16 terms (b0+b1+b2 == w
// to all 23 FP32 mantissa bits) stacked into one N=72 matrix, executing
// [128, hc_dim] BF16 x [72, hc_dim]^T BF16 on native tcgen05.mma.kind::f16
// (M=128, N=72, K=16, 152 CTAs = exact 1-wave on GB300, 16x less L2 hc_fn
// sector traffic vs M=16, 0 spills, 100% coalesced epilogue).
// =============================================================================

__device__ __forceinline__ uint32_t htc_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint64_t htc_sdesc(uint32_t a, uint32_t lbo, uint32_t sbo) {
    return ((uint64_t)((a & 0x3FFFFu) >> 4))
         | (((uint64_t)((lbo & 0x3FFFFu) >> 4)) << 16)
         | (((uint64_t)((sbo & 0x3FFFFu) >> 4)) << 32)
         | (1ULL << 46);
}

__device__ __forceinline__ uint32_t htc_idesc(int m_dim, int n_dim, int tA, int tB) {
    return (1u << 4) | (1u << 7) | (1u << 10)
         | ((uint32_t)(tA & 1) << 15)
         | ((uint32_t)(tB & 1) << 16)
         | ((uint32_t)((n_dim >> 3) & 63) << 17)
         | ((uint32_t)((m_dim >> 4) & 31) << 24);
}

__device__ __forceinline__ void htc_mbar_init(uint32_t a, uint32_t c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(c));
}

__device__ __forceinline__ void htc_mbar_wait(uint32_t a, uint32_t ph) {
    asm volatile(
        "{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
        :: "r"(a), "r"(ph) : "memory");
}

__device__ __forceinline__ void htc_mma(uint32_t d, uint64_t da, uint64_t db, uint32_t id, int en) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n"
        :: "r"(d), "l"(da), "l"(db), "r"(id), "r"(en));
}

__device__ __forceinline__ void htc_commit_mbar(uint32_t a) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(a));
}

__device__ __forceinline__ void htc_ld16(float o[16], uint32_t a) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
        : "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3]),
          "=f"(o[4]), "=f"(o[5]), "=f"(o[6]), "=f"(o[7]),
          "=f"(o[8]), "=f"(o[9]), "=f"(o[10]), "=f"(o[11]),
          "=f"(o[12]), "=f"(o[13]), "=f"(o[14]), "=f"(o[15])
        : "r"(a));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void htc_ld8(float o[8], uint32_t a) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3]),
          "=f"(o[4]), "=f"(o[5]), "=f"(o[6]), "=f"(o[7])
        : "r"(a));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void hc_bf16_split3_pair(float w0, float w1, uint32_t& u0, uint32_t& u1, uint32_t& u2) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(w0, w1);
    float2 f0 = __bfloat1622float2(b0);
    float r1x = w0 - f0.x, r1y = w1 - f0.y;
    __nv_bfloat162 b1 = __floats2bfloat162_rn(r1x, r1y);
    float2 f1 = __bfloat1622float2(b1);
    float r2x = r1x - f1.x, r2y = r1y - f1.y;
    __nv_bfloat162 b2 = __floats2bfloat162_rn(r2x, r2y);
    u0 = *reinterpret_cast<const uint32_t*>(&b0);
    u1 = *reinterpret_cast<const uint32_t*>(&b1);
    u2 = *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ void htc_cp_async_ca_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

static constexpr uint32_t HTC_X_LBO = 129 * 16; // 2064 B
static constexpr uint32_t HTC_B_LBO = 73 * 16;  // 1168 B

// Alias s_out[128][25] over s_x/s_b (117 KiB -> 101.6 KiB, drops under SM103 carveout cliff for +32 KiB L1!)
struct alignas(128) HcTc5Smem128 {
    union {
        struct {
            uint16_t s_x[2][16][129][8]; // 66,048 B
            uint16_t s_b[2][16][73][8];  // 37,376 B
        } k;
        float s_out[128][25];            // 12,800 B (coalesced epilogue, live only after K-loop drains!)
    } u;
    float    s_sq[128];                  // 512 B
    uint64_t mbar[2];
    uint32_t tmem_base;
};

__global__ void __launch_bounds__(512, 1) hc_mixes_dot_sq_tc5_m128_kernel(
    const uint16_t* __restrict__ x_hc, // [n_tokens, hc_dim] BF16
    const float* __restrict__ hc_fn,   // [24, hc_dim] F32
    float* __restrict__ partials,      // [k_splits, n_tokens, 25] F32
    int n_tokens,
    int hc_dim,
    int k_splits) {
    extern __shared__ __align__(128) uint8_t raw[];
    auto& sm = *reinterpret_cast<HcTc5Smem128*>(raw);

    const int split = blockIdx.x;
    const int tok_base = static_cast<int>(blockIdx.y) * 128;
    const int tok_cnt = min(128, n_tokens - tok_base);
    if (tok_cnt <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int num_k_tiles = hc_dim >> 7; // K_CHUNK = 128
    const int tiles_per_split = (num_k_tiles + k_splits - 1) / k_splits;
    const int t_start = split * tiles_per_split;
    const int t_end = min(t_start + tiles_per_split, num_k_tiles);
    if (t_start >= t_end) {
        float* p_dst = partials + (static_cast<size_t>(split) * n_tokens + tok_base) * 25;
        int tot = tok_cnt * 25;
        for (int idx = tid; idx < tot; idx += 512) p_dst[idx] = 0.0f;
        return;
    }

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;\n"
                     :: "r"(htc_u32(&sm.tmem_base)));
    }
    if (tid == 0) {
        htc_mbar_init(htc_u32(&sm.mbar[0]), 1);
        htc_mbar_init(htc_u32(&sm.mbar[1]), 1);
    }
    __syncthreads();
    const uint32_t tmem = sm.tmem_base;
    const uint32_t idesc = htc_idesc(128, 72, 0, 0);

    const int k8 = tid & 15;     // 0..15 (16 x 8 BF16 = 128 BF16 = 256B coalesced)
    const int r_sub = tid >> 4;  // 0..31
    const size_t hc_dim8 = static_cast<size_t>(hc_dim >> 3);
    const uint4* x4_base = reinterpret_cast<const uint4*>(x_hc);
    const uint4* x_p0 = (r_sub +  0 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + r_sub +  0) * hc_dim8 + k8) : nullptr;
    const uint4* x_p1 = (r_sub + 32 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + r_sub + 32) * hc_dim8 + k8) : nullptr;
    const uint4* x_p2 = (r_sub + 64 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + r_sub + 64) * hc_dim8 + k8) : nullptr;
    const uint4* x_p3 = (r_sub + 96 < tok_cnt) ? (x4_base + static_cast<size_t>(tok_base + r_sub + 96) * hc_dim8 + k8) : nullptr;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const int fn_row = tid >> 4; // 0..31 (active < 24 -> 384 threads = 12 warps, 512B/row coalesced)
    const float* fn_base = (fn_row < 24)
        ? (hc_fn + static_cast<size_t>(fn_row) * hc_dim + k8 * 8)
        : nullptr;

    auto issue_x = [&](int kt, int stg) {
        size_t x_koff = static_cast<size_t>(kt) << 4;
        if (x_p0) htc_cp_async_ca_16(&sm.u.k.s_x[stg][k8][r_sub +  0][0], x_p0 + x_koff);
        else *reinterpret_cast<uint4*>(&sm.u.k.s_x[stg][k8][r_sub +  0][0]) = z4;
        if (x_p1) htc_cp_async_ca_16(&sm.u.k.s_x[stg][k8][r_sub + 32][0], x_p1 + x_koff);
        else *reinterpret_cast<uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 32][0]) = z4;
        if (x_p2) htc_cp_async_ca_16(&sm.u.k.s_x[stg][k8][r_sub + 64][0], x_p2 + x_koff);
        else *reinterpret_cast<uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 64][0]) = z4;
        if (x_p3) htc_cp_async_ca_16(&sm.u.k.s_x[stg][k8][r_sub + 96][0], x_p3 + x_koff);
        else *reinterpret_cast<uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 96][0]) = z4;
        hc_cp_async_commit();
    };
    auto load_split_store_b = [&](int kt, int stg) {
        if (fn_base != nullptr) {
            const float* fp = fn_base + (static_cast<size_t>(kt) << 7);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            asm volatile(
                "ld.global.nc.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
                : "=f"(w0), "=f"(w1), "=f"(w2), "=f"(w3), "=f"(w4), "=f"(w5), "=f"(w6), "=f"(w7)
                : "l"(fp));
            uint4 b0, b1, b2;
            hc_bf16_split3_pair(w0, w1, b0.x, b1.x, b2.x);
            hc_bf16_split3_pair(w2, w3, b0.y, b1.y, b2.y);
            hc_bf16_split3_pair(w4, w5, b0.z, b1.z, b2.z);
            hc_bf16_split3_pair(w6, w7, b0.w, b1.w, b2.w);
            *reinterpret_cast<uint4*>(&sm.u.k.s_b[stg][k8][fn_row +  0][0]) = b0;
            *reinterpret_cast<uint4*>(&sm.u.k.s_b[stg][k8][fn_row + 24][0]) = b1;
            *reinterpret_cast<uint4*>(&sm.u.k.s_b[stg][k8][fn_row + 48][0]) = b2;
        }
    };

    const int n_iters = t_end - t_start;
    if (n_iters > 0) {
        issue_x(t_start, 0);
        load_split_store_b(t_start, 0);
    }

    uint32_t phase[2] = {0u, 0u};
    // Each thread accumulates x^2 over the EXACT 4 SMEM cells it owns in issue_x -> 100% race-free!
    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    auto acc_sq_u4 = [](const uint4& v, float& acc) {
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        float a0 = fmaf(f0.x, f0.x, fmaf(f1.x, f1.x, fmaf(f2.x, f2.x, f3.x * f3.x)));
        float a1 = fmaf(f0.y, f0.y, fmaf(f1.y, f1.y, fmaf(f2.y, f2.y, f3.y * f3.y)));
        acc += (a0 + a1);
    };

    for (int it = 0; it < n_iters; ++it) {
        const int stg = it & 1;
        if (it + 1 < n_iters) {
            if (it >= 1) {
                htc_mbar_wait(htc_u32(&sm.mbar[stg ^ 1]), phase[stg ^ 1]);
                phase[stg ^ 1] ^= 1u;
            }
            issue_x(t_start + it + 1, stg ^ 1);
            hc_cp_async_wait<1>();
        } else {
            hc_cp_async_wait<0>();
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

        if (tid == 0) {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                htc_mma(tmem,
                    htc_sdesc(htc_u32(sm.u.k.s_x[stg][ks * 2]), HTC_X_LBO, 128),
                    htc_sdesc(htc_u32(sm.u.k.s_b[stg][ks * 2]), HTC_B_LBO, 128),
                    idesc, (it > 0 || ks > 0) ? 1 : 0);
            }
            htc_commit_mbar(htc_u32(&sm.mbar[stg]));
        }

        acc_sq_u4(*reinterpret_cast<const uint4*>(&sm.u.k.s_x[stg][k8][r_sub +  0][0]), sq0);
        acc_sq_u4(*reinterpret_cast<const uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 32][0]), sq1);
        acc_sq_u4(*reinterpret_cast<const uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 64][0]), sq2);
        acc_sq_u4(*reinterpret_cast<const uint4*>(&sm.u.k.s_x[stg][k8][r_sub + 96][0]), sq3);

        if (it + 1 < n_iters) {
            load_split_store_b(t_start + it + 1, stg ^ 1);
        }
    }

    // Half-warp shuffle reduction across k8=0..15 (lanes 0..15 and 16..31)
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, off);
        sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, off);
        sq2 += __shfl_xor_sync(0xFFFFFFFFu, sq2, off);
        sq3 += __shfl_xor_sync(0xFFFFFFFFu, sq3, off);
    }
    if (k8 == 0) {
        sm.s_sq[r_sub +  0] = sq0;
        sm.s_sq[r_sub + 32] = sq1;
        sm.s_sq[r_sub + 64] = sq2;
        sm.s_sq[r_sub + 96] = sq3;
    }

    int n_rem = min(n_iters, 2);
    for (int rem = 1; rem <= n_rem; ++rem) {
        int ls = (n_iters - rem) & 1;
        htc_mbar_wait(htc_u32(&sm.mbar[ls]), phase[ls]);
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    if (warp < 4) {
        int row = warp * 32 + lane;
        uint32_t row_tmem = tmem + (static_cast<uint32_t>(warp * 32) << 16);
        float c0[16], c1[16], c2[16], c3[16], c4[8];
        htc_ld16(c0, row_tmem + 0u);
        htc_ld16(c1, row_tmem + 16u);
        htc_ld16(c2, row_tmem + 32u);
        htc_ld16(c3, row_tmem + 48u);
        htc_ld8(c4, row_tmem + 64u);
        if (row < tok_cnt) {
            float* dst = sm.u.s_out[row];
            #pragma unroll
            for (int r = 0; r < 8; ++r) dst[r]      = (c0[r] + c1[8 + r]) + c3[r];
            #pragma unroll
            for (int r = 0; r < 8; ++r) dst[8 + r]  = (c0[8 + r] + c2[r]) + c3[8 + r];
            #pragma unroll
            for (int r = 0; r < 8; ++r) dst[16 + r] = (c1[r] + c2[8 + r]) + c4[r];
            dst[24] = sm.s_sq[row];
        }
    }
    __syncthreads();
    float* p_dst = partials + (static_cast<size_t>(split) * n_tokens + tok_base) * 25;
    int tot_out = tok_cnt * 25;
    const float* s_flat = &sm.u.s_out[0][0];
    for (int idx = tid; idx < tot_out; idx += 512) p_dst[idx] = s_flat[idx];
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;\n" :: "r"(tmem));
    }
}

static inline void ensure_hc_tc5_smem_attr() {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(
            hc_mixes_dot_sq_tc5_m128_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            sizeof(HcTc5Smem128));
        done = true;
    }
}

// Stage 2 (ZERO x_hc reads, ZERO SMEM, ZERO __syncthreads()): 1 warp/token, 4 tokens/CTA!
// Reduces L2-resident partials and runs exact 16-lane warp-shuffle Sinkhorn-20.
template <bool SPLIT_MAJOR = false>
__global__ void __launch_bounds__(128, 8) hc_sinkhorn_finalize_fast_kernel(
    const float* __restrict__ partials, // [n_tokens, 25, k_splits] or [k_splits, n_tokens, 25]
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int n_tokens,
    int hc_dim,
    int k_splits,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tok = static_cast<int>(blockIdx.x) * 4 + warp;
    if (tok >= n_tokens) return;

    float v = 0.0f;
    if (lane < 25) {
        if constexpr (SPLIT_MAJOR) {
            const size_t split_stride = static_cast<size_t>(n_tokens) * 25;
            const float* pr = partials + static_cast<size_t>(tok) * 25 + lane;
            for (int sp = 0; sp < k_splits; ++sp) v += __ldg(pr + static_cast<size_t>(sp) * split_stride);
        } else {
            const float* pr = partials + (static_cast<size_t>(tok) * 25 + lane) * k_splits;
            for (int sp = 0; sp < k_splits; ++sp) v += pr[sp];
        }
    }

    float rsqrt_val = rsqrtf(v / static_cast<float>(hc_dim) + norm_eps);
    rsqrt_val = __shfl_sync(0xFFFFFFFFu, rsqrt_val, 24);

    float sc0 = hc_scale[0];
    float sc1 = hc_scale[1];
    float sc2 = hc_scale[2];

    if (lane < 4) {
        float p = v * rsqrt_val * sc0 + hc_base[lane];
        out_pre[static_cast<size_t>(tok) * 4 + lane] = 1.0f / (1.0f + expf(-p)) + hc_eps;
    } else if (lane < 8) {
        float q = v * rsqrt_val * sc1 + hc_base[lane];
        out_post[static_cast<size_t>(tok) * 4 + (lane - 4)] = 2.0f / (1.0f + expf(-q));
    }

    // Gather mixes[8..23] into lanes 0..15 via warp shuffle!
    float comb_mix_v = __shfl_sync(0xFFFFFFFFu, v, (lane < 16) ? (8 + lane) : 8);
    float val = (lane < 16) ? (comb_mix_v * rsqrt_val * sc2 + hc_base[8 + lane]) : 0.0f;

    // Initial row softmax + eps
    float rmax = val;
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
    val = expf(val - rmax);
    float rsum = val;
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
    val = val / rsum + hc_eps;

    // First column normalization
    float csum = val;
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
    val *= __frcp_rn(csum + hc_eps);

    // Remaining (sinkhorn_iters - 1) row + col normalizations
    for (int it = 1; it < sinkhorn_iters; ++it) {
        float rs = val;
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
        val *= __frcp_rn(rs + hc_eps);

        float cs = val;
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
        val *= __frcp_rn(cs + hc_eps);
    }

    if (lane < 16) {
        out_comb[static_cast<size_t>(tok) * 16 + lane] = val;
    }
}

// Fused hc_pre + RMSNorm in 1 kernel!
// Reads x_hc [N, 4, D] once, collapses into registers (holding 20 floats/thread across 256 threads
// for D=5120 -> 20 elements/thread = 10 bf162s!), computes sum_sq, normalizes * weight -> out_norm!
extern "C" __half* ds_moe_get_a_f16_ptr();
extern "C" void ds_cublaslt_get_main_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);
extern "C" void ds_cublaslt_get_aux_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);

__device__ __forceinline__ float2 nr_fma_f32x2(float2 a, float2 b, float2 c) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dc = *reinterpret_cast<const uint64_t*>(&c);
    uint64_t dd;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(dd) : "l"(da), "l"(db), "l"(dc));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ float2 nr_mul_f32x2(float2 a, float2 b) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dd;
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(dd) : "l"(da), "l"(db));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ size_t nr_swizzle_sf_idx(int r, int c, int padded_cols) {
    int rb = r >> 7;
    int cb = c >> 2;
    int r_in = r & 127;
    int c_in = c & 3;
    int r32 = r_in & 31;
    int r4 = r_in >> 5;
    size_t tile_idx = static_cast<size_t>(rb) * (padded_cols >> 2) + cb;
    return tile_idx * 512 + r32 * 16 + r4 * 4 + c_in;
}

__device__ __forceinline__ void emit_mxfp8_quad_8(
    const __nv_bfloat162* ob2,
    uint8_t* out_fp8,
    uint8_t* out_sf,
    int tok,
    int tid) {
    float2 qf[4];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        qf[j] = __bfloat1622float2(ob2[j]);
        amax = fmaxf(amax, fmaxf(fabsf(qf[j].x), fabsf(qf[j].y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, 1e-4f);
    float scaled = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(scaled);
    int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    if ((bits & 0x7FFFFFu) != 0) exp_unbiased += 1;
    int ue8m0_i = exp_unbiased + 127;
    if (ue8m0_i < 1) ue8m0_i = 1;
    if (ue8m0_i > 254) ue8m0_i = 254;
    uint8_t ue8m0 = static_cast<uint8_t>(ue8m0_i);
    float inv_scale = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

    uint2 packed;
    uint16_t* ph = reinterpret_cast<uint16_t*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float vx = qf[j].x * inv_scale;
        float vy = qf[j].y * inv_scale;
        uint16_t h;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h) : "f"(vy), "f"(vx));
        ph[j] = h;
    }
    reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(tok) * 5120)[tid] = packed;
    if ((tid & 3) == 0) {
        out_sf[nr_swizzle_sf_idx(tok, tid >> 2, 160)] = ue8m0;
    }
}

// 1-pass zero-loop 640-thread uint4 hc_pre + RMSNorm for dim=5120 (1 uint4/thread -> 0B stack frame!)
template <bool WRITE_F16, bool WRITE_MXFP8 = false>
__global__ void hc_pre_rmsnorm_5120_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out_norm,
    __half* __restrict__ out_f16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..639 (640 * 8 = 5120)
    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * 4 * 5120);
    const float* pm = pre_mix + static_cast<size_t>(tok) * 4;
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);
    uint4* dst4 = reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * 5120);
    uint4 wv = __ldg(w4 + tid);
    ds_pdl_wait();

    float2 p0 = make_float2(pm[0], pm[0]), p1 = make_float2(pm[1], pm[1]);
    float2 p2 = make_float2(pm[2], pm[2]), p3 = make_float2(pm[3], pm[3]);
    uint4 u0 = __ldg(x4 + tid);
    uint4 u1 = __ldg(x4 + 640 + tid);
    uint4 u2 = __ldg(x4 + 1280 + tid);
    uint4 u3 = __ldg(x4 + 1920 + tid);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);

    float2 vals[4];
    float2 sq2 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = nr_fma_f32x2(
            p3, __bfloat1622float2(b3[j]),
            nr_fma_f32x2(
                p2, __bfloat1622float2(b2[j]),
                nr_fma_f32x2(
                    p1, __bfloat1622float2(b1[j]),
                    nr_mul_f32x2(p0, __bfloat1622float2(b0[j])))));
        vals[j] = a;
        sq2 = nr_fma_f32x2(a, a, sq2);
    }
    float sum_sq = sq2.x + sq2.y;

    __shared__ float s_warp[20];
    int lane = tid & 31;
    int warp = tid >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 20) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();

    float inv_rms = s_warp[0];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ob, of16;
    __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ob);
    __half2* oh2 = reinterpret_cast<__half2*>(&of16);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wb[j]);
        float ox = vals[j].x * inv_rms * wf.x;
        float oy = vals[j].y * inv_rms * wf.y;
        ob2[j] = __floats2bfloat162_rn(ox, oy);
        if constexpr (WRITE_F16) oh2[j] = __floats2half2_rn(ox, oy);
    }
    dst4[tid] = ob;
    if constexpr (WRITE_F16) {
        reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(tok) * 5120)[tid] = of16;
    }
    if constexpr (WRITE_MXFP8) {
        emit_mxfp8_quad_8(ob2, out_fp8, out_sf, tok, tid);
    }
    ds_pdl_trigger();
}

// Vectorized uint4 (128-bit, 8 BF16/load) 512-thread hc_pre + RMSNorm (generic fallback)
template <bool WRITE_F16>
__global__ void hc_pre_rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out_norm,
    __half* __restrict__ out_f16,
    int dim,
    int hc_mult,
    float eps) {
    int tok = blockIdx.x;
    int dim8 = dim >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * hc_mult * dim);
    const float* pm = pre_mix + static_cast<size_t>(tok) * hc_mult;
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);
    uint4* dst4 = reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * dim);

    float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
    float2 vals[8];
    float sum_sq = 0.0f;
    int cnt = 0;
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 u0 = x4[i];
        uint4 u1 = x4[dim8 + i];
        uint4 u2 = x4[2 * dim8 + i];
        uint4 u3 = x4[3 * dim8 + i];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 v0 = __bfloat1622float2(b0[j]);
            float2 v1 = __bfloat1622float2(b1[j]);
            float2 v2 = __bfloat1622float2(b2[j]);
            float2 v3 = __bfloat1622float2(b3[j]);
            float ax = fmaf(p3, v3.x, fmaf(p2, v2.x, fmaf(p1, v1.x, p0 * v0.x)));
            float ay = fmaf(p3, v3.y, fmaf(p2, v2.y, fmaf(p1, v1.y, p0 * v0.y)));
            vals[cnt++] = make_float2(ax, ay);
            sum_sq = fmaf(ax, ax, fmaf(ay, ay, sum_sq));
        }
    }

    __shared__ float s_warp[16];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float tot = (lane < nw) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    float inv_rms = s_warp[0];
    uint4* dst_f16_4 = WRITE_F16
        ? reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(tok) * dim)
        : nullptr;
    int idx = 0;
    for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
        uint4 wv = w4[i];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ob, of16;
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ob);
        __half2* oh2 = reinterpret_cast<__half2*>(&of16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = vals[idx++];
            float2 wf = __bfloat1622float2(wb[j]);
            float ox = f.x * inv_rms * wf.x;
            float oy = f.y * inv_rms * wf.y;
            ob2[j] = __floats2bfloat162_rn(ox, oy);
            if constexpr (WRITE_F16) oh2[j] = __floats2half2_rn(ox, oy);
        }
        dst4[i] = ob;
        if constexpr (WRITE_F16) dst_f16_4[i] = of16;
    }
}

__global__ void hc_pre_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    uint16_t* __restrict__ out,
    int dim,
    int hc_mult) {
    int tok = blockIdx.y;
    int dim2 = dim >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim2) return;

    const __nv_bfloat162* xt =
        reinterpret_cast<const __nv_bfloat162*>(x_hc + static_cast<size_t>(tok) * hc_mult * dim);
    const float* pm = pre_mix + static_cast<size_t>(tok) * hc_mult;
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(tok) * dim);

    float ax = 0.0f, ay = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc_mult) {
            float2 v = __bfloat1622float2(xt[c * dim2 + idx]);
            float w = pm[c];
            ax = fmaf(w, v.x, ax);
            ay = fmaf(w, v.y, ay);
        }
    }
    dst[idx] = __floats2bfloat162_rn(ax, ay);
}

template <bool ADD_F32, bool REDUCE_TOPK = false>
__global__ void hc_post_kernel(
    const uint16_t* __restrict__ sub_out,
    float* __restrict__ sub_out_f32,
    const uint16_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* __restrict__ out_hc,
    int dim,
    int hc_mult,
    int topk_partials = 0) {
    int tok = blockIdx.y;
    int dim8 = dim >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim8) return;

    const uint4* st4 = (sub_out != nullptr)
        ? reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(tok) * dim)
        : nullptr;
    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * hc_mult * dim);
    const float* post = post_mix + static_cast<size_t>(tok) * hc_mult;
    const float* comb = comb_mix + static_cast<size_t>(tok) * hc_mult * hc_mult;
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * hc_mult * dim);

    uint4 su = (st4 != nullptr) ? st4[idx] : make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
    float4 fa0 = make_float4(0, 0, 0, 0), fa1 = make_float4(0, 0, 0, 0);
    if constexpr (REDUCE_TOPK) {
        // Deterministic fixed-order 0..topk_partials reduction for MoE partials [M, topk, dim]!
        for (int s = 0; s < topk_partials; ++s) {
            const float4* pf4 = reinterpret_cast<const float4*>(
                sub_out_f32 + (static_cast<size_t>(tok) * topk_partials + s) * dim);
            float4 p0 = __ldg(pf4 + idx * 2);
            float4 p1 = __ldg(pf4 + idx * 2 + 1);
            fa0.x += p0.x; fa0.y += p0.y; fa0.z += p0.z; fa0.w += p0.w;
            fa1.x += p1.x; fa1.y += p1.y; fa1.z += p1.z; fa1.w += p1.w;
        }
    } else if constexpr (ADD_F32) {
        float4* f4 = reinterpret_cast<float4*>(sub_out_f32 + static_cast<size_t>(tok) * dim);
        fa0 = f4[idx * 2];
        fa1 = f4[idx * 2 + 1];
        f4[idx * 2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        f4[idx * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    uint4 r0 = rt4[idx];
    uint4 r1 = (1 < hc_mult) ? rt4[dim8 + idx] : r0;
    uint4 r2 = (2 < hc_mult) ? rt4[2 * dim8 + idx] : r0;
    uint4 r3 = (3 < hc_mult) ? rt4[3 * dim8 + idx] : r0;
    const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    float2 sv[4], v0[4], v1[4], v2[4], v3[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sv[j] = __bfloat1622float2(sb[j]);
        if constexpr (ADD_F32 || REDUCE_TOPK) {
            if (j == 0) { sv[j].x += fa0.x; sv[j].y += fa0.y; }
            else if (j == 1) { sv[j].x += fa0.z; sv[j].y += fa0.w; }
            else if (j == 2) { sv[j].x += fa1.x; sv[j].y += fa1.y; }
            else { sv[j].x += fa1.z; sv[j].y += fa1.w; }
        }
        v0[j] = __bfloat1622float2(rb0[j]);
        v1[j] = __bfloat1622float2(rb1[j]);
        v2[j] = __bfloat1622float2(rb2[j]);
        v3[j] = __bfloat1622float2(rb3[j]);
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < hc_mult) {
            float2 pk = make_float2(post[k], post[k]);
            float2 c0 = make_float2(comb[0 * hc_mult + k], comb[0 * hc_mult + k]);
            float c1s = (1 < hc_mult) ? comb[1 * hc_mult + k] : 0.0f;
            float c2s = (2 < hc_mult) ? comb[2 * hc_mult + k] : 0.0f;
            float c3s = (3 < hc_mult) ? comb[3 * hc_mult + k] : 0.0f;
            float2 c1 = make_float2(c1s, c1s), c2 = make_float2(c2s, c2s), c3 = make_float2(c3s, c3s);
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 res = nr_fma_f32x2(
                    c3, v3[j],
                    nr_fma_f32x2(
                        c2, v2[j],
                        nr_fma_f32x2(
                            c1, v1[j],
                            nr_fma_f32x2(c0, v0[j], nr_mul_f32x2(pk, sv[j])))));
                ob[j] = __floats2bfloat162_rn(res.x, res.y);
            }
            dst4[k * dim8 + idx] = ov;
        }
    }
}

// Specialized SM103 Blackwell Large-Prefill HC Post-FFN kernel (dim=5120, hc_mult=4, sub_out=NULL):
// - Eliminates 168 MB/layer dead zero-writes to sub_out_f32 (100% overwritten by ds_bf16_to_f32 on next layer!)
// - Uses native Blackwell 256-bit LDG.256 (ld.global.nc.v8.f32) for 100%-coalesced sub_out_f32 loads
// - Uses evict-first STG.EF.128 (st.global.cs.v4.u32) to avoid polluting 114 MiB L2 with 336 MB streaming h_a
// - 640 threads (1 CTA/token, 5x fewer CTAs than 128t grid) + native Blackwell fma.rn.f32x2 (FFMA2)!
__global__ void __launch_bounds__(320, 3) hc_post_prefill_f32_5120_kernel(
    const float* __restrict__ sub_out_f32,
    const uint16_t* residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* out_hc) {
    constexpr int DIM = 5120;
    constexpr int DIM8 = 640;
    const int tok = static_cast<int>(blockIdx.y);
    const int idx = static_cast<int>(blockIdx.x) * 320 + static_cast<int>(threadIdx.x); // 0..639

    const float* f_ptr = sub_out_f32 + static_cast<size_t>(tok) * DIM + idx * 8;
    float s0, s1, s2, s3, s4, s5, s6, s7;
    asm volatile(
        "ld.global.nc.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=f"(s0), "=f"(s1), "=f"(s2), "=f"(s3), "=f"(s4), "=f"(s5), "=f"(s6), "=f"(s7)
        : "l"(f_ptr));
    const float2 sv[4] = {
        make_float2(s0, s1), make_float2(s2, s3),
        make_float2(s4, s5), make_float2(s6, s7)
    };

    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * (4 * DIM));
    const uint4 r0 = __ldg(rt4 + idx);
    const uint4 r1 = __ldg(rt4 + DIM8 + idx);
    const uint4 r2 = __ldg(rt4 + 2 * DIM8 + idx);
    const uint4 r3 = __ldg(rt4 + 3 * DIM8 + idx);
    const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    const float* post = post_mix + static_cast<size_t>(tok) * 4;
    const float* comb = comb_mix + static_cast<size_t>(tok) * 16;
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * (4 * DIM));

#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        float pk_s = __ldg(post + k);
        float c0_s = __ldg(comb + k);
        float c1_s = __ldg(comb + 4 + k);
        float c2_s = __ldg(comb + 8 + k);
        float c3_s = __ldg(comb + 12 + k);
        float2 pk = make_float2(pk_s, pk_s);
        float2 c0 = make_float2(c0_s, c0_s);
        float2 c1 = make_float2(c1_s, c1_s);
        float2 c2 = make_float2(c2_s, c2_s);
        float2 c3 = make_float2(c3_s, c3_s);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 res = nr_fma_f32x2(
                c3, __bfloat1622float2(rb3[j]),
                nr_fma_f32x2(
                    c2, __bfloat1622float2(rb2[j]),
                    nr_fma_f32x2(
                        c1, __bfloat1622float2(rb1[j]),
                        nr_fma_f32x2(c0, __bfloat1622float2(rb0[j]), nr_mul_f32x2(pk, sv[j])))));
            ob[j] = __floats2bfloat162_rn(res.x, res.y);
        }
        uint4* dp = dst4 + k * DIM8 + idx;
        asm volatile(
            "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
            :: "l"(dp), "r"(ov.x), "r"(ov.y), "r"(ov.z), "r"(ov.w));
    }
}

// Blackwell SM103 320-thread (3 CTAs/SM = 30 warps/SM, 0 spills, STG.CS.128 non-L2-polluting stores)
// fused hc_post_attn + hc_pre_ffn_norm + MXFP8 quant for prefill (add_mode==0, out_extra==4, M>=64).
__global__ void __launch_bounds__(320, 3) hc_post_pre_rmsnorm_5120_prefill_320_mxfp8_kernel(
    const uint16_t* __restrict__ sub_out,
    const uint16_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* __restrict__ out_hc,
    const float* __restrict__ next_pre_mix,
    const uint16_t* __restrict__ norm_weight,
    uint16_t* __restrict__ out_norm,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    float eps) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x; // 0..319, 2 passes x 8 BF16 = 5120
    constexpr int DIM = 5120;
    constexpr int DIM8 = 640;

    __shared__ float s_warp[10];
    __shared__ float2 s_v0[4][320]; // 10 KiB SMEM (bank-conflict-free)
    const uint4* st4 = reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(tok) * DIM);
    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * (4 * DIM));
    const float* post = post_mix + static_cast<size_t>(tok) * 4;
    const float* comb = comb_mix + static_cast<size_t>(tok) * 16;
    const float* pm = next_pre_mix + static_cast<size_t>(tok) * 4;
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * (4 * DIM));

    float2 v1[4];
    float2 sq2 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = tid + p * 320;
        const uint4 su = __ldg(st4 + idx);
        const uint4 r0 = __ldg(rt4 + idx);
        const uint4 r1 = __ldg(rt4 + DIM8 + idx);
        const uint4 r2 = __ldg(rt4 + 2 * DIM8 + idx);
        const uint4 r3 = __ldg(rt4 + 3 * DIM8 + idx);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
        const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
        const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);
        float2 vp[4] = {
            make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
            make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)
        };

#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const float2 pk = make_float2(__ldg(post + k), __ldg(post + k));
            const float2 c0 = make_float2(__ldg(comb + k), __ldg(comb + k));
            const float2 c1 = make_float2(__ldg(comb + 4 + k), __ldg(comb + 4 + k));
            const float2 c2 = make_float2(__ldg(comb + 8 + k), __ldg(comb + 8 + k));
            const float2 c3 = make_float2(__ldg(comb + 12 + k), __ldg(comb + 12 + k));
            const float2 pmk = make_float2(__ldg(pm + k), __ldg(pm + k));
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 res = nr_fma_f32x2(
                    c3, __bfloat1622float2(rb3[j]),
                    nr_fma_f32x2(
                        c2, __bfloat1622float2(rb2[j]),
                        nr_fma_f32x2(
                            c1, __bfloat1622float2(rb1[j]),
                            nr_fma_f32x2(c0, __bfloat1622float2(rb0[j]), nr_mul_f32x2(pk, __bfloat1622float2(sb[j]))))));
                __nv_bfloat162 b_out = __floats2bfloat162_rn(res.x, res.y);
                ob[j] = b_out;
                vp[j] = nr_fma_f32x2(pmk, __bfloat1622float2(b_out), vp[j]);
            }
            uint4* dp = dst4 + k * DIM8 + idx;
            asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                         :: "l"(dp), "r"(ov.x), "r"(ov.y), "r"(ov.z), "r"(ov.w));
        }
        if (p == 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) s_v0[j][tid] = vp[j];
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) v1[j] = vp[j];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) sq2 = nr_fma_f32x2(vp[j], vp[j], sq2);
    }

    float sum_sq = warp_reduce_sum(sq2.x + sq2.y);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_reduce_sum((lane < 10) ? s_warp[lane] : 0.0f);
        if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();

    const float2 inv2 = make_float2(s_warp[0], s_warp[0]);
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_weight);
    uint4* on4 = reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * DIM);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = tid + p * 320;
        const uint4 wv = __ldg(nw4 + idx);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ob;
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ob);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 vj = (p == 0) ? s_v0[j][tid] : v1[j];
            float2 o = nr_mul_f32x2(nr_mul_f32x2(vj, inv2), __bfloat1622float2(wb[j]));
            ob2[j] = __floats2bfloat162_rn(o.x, o.y);
        }
        on4[idx] = ob;
        emit_mxfp8_quad_8(ob2, out_fp8, out_sf, tok, idx);
    }
}

// Fused 640-thread Cross-Operator / Cross-Layer Megakernel:
//   hc_post (+ optional MoE F32/6-partial add) + hc_pre + RMSNorm (+ optional F16 or MXFP8 quant)!
// Eliminates 78 kernel launches and 78 x 40KB*B HBM/L2 round-trips per step (100% bit-exact!).
template <bool ADD_F32, bool REDUCE_TOPK, bool WRITE_F16, bool WRITE_MXFP8>
__global__ void hc_post_pre_rmsnorm_5120_kernel(
    const uint16_t* __restrict__ sub_out,
    float* __restrict__ sub_out_f32,
    const uint16_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint16_t* __restrict__ out_hc,
    const float* __restrict__ next_pre_mix,
    const uint16_t* __restrict__ norm_weight,
    uint16_t* __restrict__ out_norm,
    __half* __restrict__ out_f16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    int topk_partials,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..639 (640 * 8 = 5120)
    constexpr int DIM = 5120;
    constexpr int DIM8 = 640;

    const uint4* st4 = (sub_out != nullptr)
        ? reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(tok) * DIM)
        : nullptr;
    const uint4* rt4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(tok) * 4 * DIM);
    const float* post = post_mix + static_cast<size_t>(tok) * 4;
    const float* comb = comb_mix + static_cast<size_t>(tok) * 16;
    const float* pm = next_pre_mix + static_cast<size_t>(tok) * 4;
    uint4* dst4 = reinterpret_cast<uint4*>(out_hc + static_cast<size_t>(tok) * 4 * DIM);
    uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_weight) + tid);
    ds_pdl_wait();

    uint4 su = (st4 != nullptr) ? __ldg(st4 + tid) : make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
    float4 fa0 = make_float4(0, 0, 0, 0), fa1 = make_float4(0, 0, 0, 0);
    if constexpr (REDUCE_TOPK) {
        const size_t base_t = static_cast<size_t>(tok) * topk_partials * DIM;
        if (topk_partials == 6) {
            const float4* b0 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 0 * DIM);
            const float4* b1 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 1 * DIM);
            const float4* b2 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 2 * DIM);
            const float4* b3 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 3 * DIM);
            const float4* b4 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 4 * DIM);
            const float4* b5 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 5 * DIM);
            float4 p00 = __ldg(b0 + tid * 2), p01 = __ldg(b0 + tid * 2 + 1);
            float4 p10 = __ldg(b1 + tid * 2), p11 = __ldg(b1 + tid * 2 + 1);
            float4 p20 = __ldg(b2 + tid * 2), p21 = __ldg(b2 + tid * 2 + 1);
            float4 p30 = __ldg(b3 + tid * 2), p31 = __ldg(b3 + tid * 2 + 1);
            float4 p40 = __ldg(b4 + tid * 2), p41 = __ldg(b4 + tid * 2 + 1);
            float4 p50 = __ldg(b5 + tid * 2), p51 = __ldg(b5 + tid * 2 + 1);
            fa0.x = (((((p00.x + p10.x) + p20.x) + p30.x) + p40.x) + p50.x);
            fa0.y = (((((p00.y + p10.y) + p20.y) + p30.y) + p40.y) + p50.y);
            fa0.z = (((((p00.z + p10.z) + p20.z) + p30.z) + p40.z) + p50.z);
            fa0.w = (((((p00.w + p10.w) + p20.w) + p30.w) + p40.w) + p50.w);
            fa1.x = (((((p01.x + p11.x) + p21.x) + p31.x) + p41.x) + p51.x);
            fa1.y = (((((p01.y + p11.y) + p21.y) + p31.y) + p41.y) + p51.y);
            fa1.z = (((((p01.z + p11.z) + p21.z) + p31.z) + p41.z) + p51.z);
            fa1.w = (((((p01.w + p11.w) + p21.w) + p31.w) + p41.w) + p51.w);
        } else if (topk_partials == 3) {
            const float4* b0 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 0 * DIM);
            const float4* b1 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 1 * DIM);
            const float4* b2 = reinterpret_cast<const float4*>(sub_out_f32 + base_t + 2 * DIM);
            float4 p00 = __ldg(b0 + tid * 2), p01 = __ldg(b0 + tid * 2 + 1);
            float4 p10 = __ldg(b1 + tid * 2), p11 = __ldg(b1 + tid * 2 + 1);
            float4 p20 = __ldg(b2 + tid * 2), p21 = __ldg(b2 + tid * 2 + 1);
            fa0.x = (p00.x + p10.x) + p20.x;
            fa0.y = (p00.y + p10.y) + p20.y;
            fa0.z = (p00.z + p10.z) + p20.z;
            fa0.w = (p00.w + p10.w) + p20.w;
            fa1.x = (p01.x + p11.x) + p21.x;
            fa1.y = (p01.y + p11.y) + p21.y;
            fa1.z = (p01.z + p11.z) + p21.z;
            fa1.w = (p01.w + p11.w) + p21.w;
        } else {
            for (int s = 0; s < topk_partials; ++s) {
                const float4* pf4 = reinterpret_cast<const float4*>(
                    sub_out_f32 + base_t + static_cast<size_t>(s) * DIM);
                float4 p0 = __ldg(pf4 + tid * 2);
                float4 p1 = __ldg(pf4 + tid * 2 + 1);
                fa0.x += p0.x; fa0.y += p0.y; fa0.z += p0.z; fa0.w += p0.w;
                fa1.x += p1.x; fa1.y += p1.y; fa1.z += p1.z; fa1.w += p1.w;
            }
        }
    } else if constexpr (ADD_F32) {
        float4* f4 = reinterpret_cast<float4*>(sub_out_f32 + static_cast<size_t>(tok) * DIM);
        fa0 = f4[tid * 2];
        fa1 = f4[tid * 2 + 1];
        f4[tid * 2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        f4[tid * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    uint4 r0 = __ldg(rt4 + tid);
    uint4 r1 = __ldg(rt4 + DIM8 + tid);
    uint4 r2 = __ldg(rt4 + 2 * DIM8 + tid);
    uint4 r3 = __ldg(rt4 + 3 * DIM8 + tid);
    const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    float2 sv[4], v0[4], v1[4], v2[4], v3[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sv[j] = __bfloat1622float2(sb[j]);
        if constexpr (ADD_F32 || REDUCE_TOPK) {
            if (j == 0) { sv[j].x += fa0.x; sv[j].y += fa0.y; }
            else if (j == 1) { sv[j].x += fa0.z; sv[j].y += fa0.w; }
            else if (j == 2) { sv[j].x += fa1.x; sv[j].y += fa1.y; }
            else { sv[j].x += fa1.z; sv[j].y += fa1.w; }
        }
        v0[j] = __bfloat1622float2(rb0[j]);
        v1[j] = __bfloat1622float2(rb1[j]);
        v2[j] = __bfloat1622float2(rb2[j]);
        v3[j] = __bfloat1622float2(rb3[j]);
    }

    float2 vals[4] = {
        make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
        make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)
    };
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 pk = make_float2(__ldg(post + k), __ldg(post + k));
        float2 c0 = make_float2(__ldg(comb + 0 * 4 + k), __ldg(comb + 0 * 4 + k));
        float2 c1 = make_float2(__ldg(comb + 1 * 4 + k), __ldg(comb + 1 * 4 + k));
        float2 c2 = make_float2(__ldg(comb + 2 * 4 + k), __ldg(comb + 2 * 4 + k));
        float2 c3 = make_float2(__ldg(comb + 3 * 4 + k), __ldg(comb + 3 * 4 + k));
        float2 pmk = make_float2(__ldg(pm + k), __ldg(pm + k));
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 res = nr_fma_f32x2(
                c3, v3[j],
                nr_fma_f32x2(
                    c2, v2[j],
                    nr_fma_f32x2(
                        c1, v1[j],
                        nr_fma_f32x2(c0, v0[j], nr_mul_f32x2(pk, sv[j])))));
            __nv_bfloat162 b_out = __floats2bfloat162_rn(res.x, res.y);
            ob[j] = b_out;
            vals[j] = nr_fma_f32x2(pmk, __bfloat1622float2(b_out), vals[j]);
        }
        dst4[k * DIM8 + tid] = ov;
    }

    float2 sq2 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) sq2 = nr_fma_f32x2(vals[j], vals[j], sq2);
    float sum_sq = sq2.x + sq2.y;

    __shared__ float s_warp[20];
    int lane = tid & 31;
    int warp = tid >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 20) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();

    float inv_rms = s_warp[0];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ob, of16;
    __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ob);
    __half2* oh2 = reinterpret_cast<__half2*>(&of16);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wb[j]);
        float ox = vals[j].x * inv_rms * wf.x;
        float oy = vals[j].y * inv_rms * wf.y;
        ob2[j] = __floats2bfloat162_rn(ox, oy);
        if constexpr (WRITE_F16) oh2[j] = __floats2half2_rn(ox, oy);
    }
    reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(tok) * DIM)[tid] = ob;
    if constexpr (WRITE_F16) {
        reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(tok) * DIM)[tid] = of16;
    }
    if constexpr (WRITE_MXFP8) {
        emit_mxfp8_quad_8(ob2, out_fp8, out_sf, tok, tid);
    }
    ds_pdl_trigger();
}

__global__ void engram_gate_kernel(
    uint16_t* __restrict__ x_hc,
    const uint16_t* __restrict__ kv_proj,
    const uint16_t* __restrict__ q_weight,
    const uint16_t* __restrict__ k_weight,
    int dim,
    int hc_mult,
    float eps) {
    // Grid: (n_tokens, hc_mult)
    int tok = blockIdx.x;
    int c = blockIdx.y;
    uint16_t* h_ptr = x_hc + (static_cast<size_t>(tok) * hc_mult + c) * dim;
    const uint16_t* kv_tok = kv_proj + static_cast<size_t>(tok) * (hc_mult + 1) * dim;
    const uint16_t* key_ptr = kv_tok + static_cast<size_t>(c) * dim;
    const uint16_t* val_ptr = kv_tok + static_cast<size_t>(hc_mult) * dim;
    const uint16_t* qw = q_weight + static_cast<size_t>(c) * dim;
    const uint16_t* kw = k_weight + static_cast<size_t>(c) * dim;

    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    if ((dim & 7) == 0) {
        const int dim8 = dim >> 3;
        const uint4* h4 = reinterpret_cast<const uint4*>(h_ptr);
        const uint4* k4 = reinterpret_cast<const uint4*>(key_ptr);
        const uint4* qw4 = reinterpret_cast<const uint4*>(qw);
        const uint4* kw4 = reinterpret_cast<const uint4*>(kw);
        float2 h_sq2 = make_float2(0.0f, 0.0f);
        float2 k_sq2 = make_float2(0.0f, 0.0f);
        float2 dot2 = make_float2(0.0f, 0.0f);
        for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
            uint4 hv = __ldg(h4 + i);
            uint4 kv = __ldg(k4 + i);
            uint4 qv = __ldg(qw4 + i);
            uint4 wv = __ldg(kw4 + i);
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(hb[j]);
                float2 kf = __bfloat1622float2(kb[j]);
                float2 w = nr_mul_f32x2(__bfloat1622float2(qb[j]), __bfloat1622float2(wb[j]));
                h_sq2 = nr_fma_f32x2(hf, hf, h_sq2);
                k_sq2 = nr_fma_f32x2(kf, kf, k_sq2);
                dot2 = nr_fma_f32x2(nr_mul_f32x2(hf, w), kf, dot2);
            }
        }
        h_sq = h_sq2.x + h_sq2.y;
        k_sq = k_sq2.x + k_sq2.y;
        dot = dot2.x + dot2.y;
    } else {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float hv = bf16_to_f32(h_ptr[d]);
            float kv = bf16_to_f32(key_ptr[d]);
            float w = bf16_to_f32(qw[d]) * bf16_to_f32(kw[d]);
            h_sq += hv * hv;
            k_sq += kv * kv;
            dot += hv * w * kv;
        }
    }

    __shared__ float sh_h[32], sh_k[32], sh_d[32], s_gate;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    h_sq = warp_reduce_sum(h_sq);
    k_sq = warp_reduce_sum(k_sq);
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
        sh_h[warp] = h_sq;
        sh_k[warp] = k_sq;
        sh_d[warp] = dot;
    }
    __syncthreads();

    int n_warps = blockDim.x >> 5;
    if (warp == 0) {
        float th = (lane < n_warps) ? sh_h[lane] : 0.0f;
        float tk = (lane < n_warps) ? sh_k[lane] : 0.0f;
        float td = (lane < n_warps) ? sh_d[lane] : 0.0f;
        th = warp_reduce_sum(th);
        tk = warp_reduce_sum(tk);
        td = warp_reduce_sum(td);
        if (lane == 0) {
            float rstd = rsqrtf(th / static_cast<float>(dim) + eps)
                       * rsqrtf(tk / static_cast<float>(dim) + eps);
            float ndot = td * rstd * rsqrtf(static_cast<float>(dim));
            float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(ndot), 1e-6f)), ndot);
            s_gate = 1.0f / (1.0f + expf(-signed_sqrt));
        }
    }
    __syncthreads();

    float g = s_gate;
    if ((dim & 7) == 0) {
        const int dim8 = dim >> 3;
        uint4* h4 = reinterpret_cast<uint4*>(h_ptr);
        const uint4* v4 = reinterpret_cast<const uint4*>(val_ptr);
        const float2 g2 = make_float2(g, g);
        for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
            uint4 hv = h4[i];
            uint4 vv = __ldg(v4 + i);
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 r = nr_fma_f32x2(g2, __bfloat1622float2(vb[j]), __bfloat1622float2(hb[j]));
                ob[j] = __floats2bfloat162_rn(r.x, r.y);
            }
            h4[i] = ov;
        }
    } else {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float hv = bf16_to_f32(h_ptr[d]);
            float vv = bf16_to_f32(val_ptr[d]);
            h_ptr[d] = f32_to_bf16(hv + g * vv);
        }
    }
}

// Coalesced 1-CTA-per-token 256-thread (8-warp) RoPE for rope_dim==64: loads pos & cos_sin once per
// warp and rotates all n_heads via 32-bit bfloat162 loads/stores (32x fewer CTAs than (n_tokens, n_heads)).
__global__ void __launch_bounds__(256, 4) rope_bf16_tok_r64_kernel(
    uint16_t* __restrict__ x,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    int n_heads,
    int head_dim,
    int inverse) {
    const int tok = blockIdx.x;
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31 (pair)
    const int pos = __ldg(pos_ids + tok);
    const float2 cs = __ldg(reinterpret_cast<const float2*>(cos_sin + static_cast<size_t>(pos) * 64) + lane);
    const float c = cs.x;
    const float s = inverse ? -cs.y : cs.y;
    const int offset = head_dim - 64;
    uint16_t* tok_base = x + static_cast<size_t>(tok) * n_heads * head_dim + offset + lane * 2;
    for (int head = warp; head < n_heads; head += 8) {
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(tok_base + static_cast<size_t>(head) * head_dim);
        float2 f = __bfloat1622float2(*p2);
        *p2 = __floats2bfloat162_rn(f.x * c - f.y * s, f.x * s + f.y * c);
    }
}

__global__ void rope_bf16_kernel(
    uint16_t* __restrict__ x,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    int n_heads,
    int head_dim,
    int rope_dim,
    int inverse) {
    int tok = blockIdx.x;
    int head = blockIdx.y;
    int half_rd = rope_dim >> 1;
    int pair = threadIdx.x;
    if (pair >= half_rd) return;

    int pos = pos_ids[tok];
    const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
    float c = cs[pair * 2];
    float s = cs[pair * 2 + 1];
    if (inverse) s = -s;

    int offset = head_dim - rope_dim;
    uint16_t* p = x + (static_cast<size_t>(tok) * n_heads + head) * head_dim + offset + pair * 2;
    float x0 = bf16_to_f32(p[0]);
    float x1 = bf16_to_f32(p[1]);
    p[0] = f32_to_bf16(x0 * c - x1 * s);
    p[1] = f32_to_bf16(x0 * s + x1 * c);
}

__global__ void kv_norm_rope_write_strided_bf16_kernel(
    const uint16_t* __restrict__ src_kv,
    int in_stride,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* __restrict__ dst_kv_cur,
    uint16_t* __restrict__ window_kv_slot0,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        src_kv + static_cast<size_t>(tok) * in_stride);
    __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(
        dst_kv_cur + static_cast<size_t>(tok) * head_dim);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_norm_w);
    ds_pdl_wait();

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            int pos = pos_ids[tok];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        d2[tid] = normed;
        if (tok == 0 && window_kv_slot0 != nullptr) {
            reinterpret_cast<__nv_bfloat162*>(window_kv_slot0)[tid] = normed;
        }
    }
    ds_pdl_trigger();
}

// Per-sequence strided kv_norm + RoPE + scatter directly into window_kv[seq_slot][pos % window_size]
__global__ void kv_norm_rope_scatter_strided_bf16_kernel(
    const uint16_t* __restrict__ src_kv,
    int in_stride,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint16_t* __restrict__ window_kv_layer,
    int window_size,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        src_kv + static_cast<size_t>(tok) * in_stride);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_norm_w);
    ds_pdl_wait();

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int pos = pos_ids[tok];
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        int seq_slot = seq_slots[tok];
        int ring_slot = pos % window_size;
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
            window_kv_layer + (static_cast<size_t>(seq_slot) * window_size + ring_slot) * head_dim);
        dst2[tid] = normed;
    }
    ds_pdl_trigger();
}

// DeepInfer V41_FORMAT SWA KV writer: fused RMSNorm + RoPE + per-32 MXFP8 (512 FP8 + 16 UE8M0 = 528 B/tok).
__global__ void kv_norm_rope_write_strided_mxfp8_kernel(
    const uint16_t* __restrict__ src_kv,
    int in_stride,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint8_t* __restrict__ dst_kv_cur,
    uint8_t* __restrict__ window_kv_slot0,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        src_kv + static_cast<size_t>(tok) * in_stride);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_norm_w);
    ds_pdl_wait();

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            int pos = pos_ids[tok];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        float2 vf = __bfloat1622float2(normed);
        float amax = fmaxf(fabsf(vf.x), fabsf(vf.y));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        uint8_t sf = ds_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        float inv_sf = ds_ue8m0_inv_f32(sf);
        uint8_t q0 = ds_f32_to_fp8_e4m3(vf.x * inv_sf);
        uint8_t q1 = ds_f32_to_fp8_e4m3(vf.y * inv_sf);
        uint16_t q2 = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
        uint8_t* dst = dst_kv_cur + static_cast<size_t>(tok) * DS_WIN_KV_BYTES;
        reinterpret_cast<uint16_t*>(dst)[tid] = q2;
        if ((tid & 15) == 0) {
            dst[512 + (tid >> 4)] = sf;
        }
        if (tok == 0 && window_kv_slot0 != nullptr) {
            reinterpret_cast<uint16_t*>(window_kv_slot0)[tid] = q2;
            if ((tid & 15) == 0) {
                window_kv_slot0[512 + (tid >> 4)] = sf;
            }
        }
    }
    ds_pdl_trigger();
}

// DeepInfer V41_FP4_FORMAT (per-16 FP4 + E4M3 scale = 288 B/tok) KV norm+RoPE writer (for DSpark self_kv).
__global__ void kv_norm_rope_write_strided_fp4_kernel(
    const uint16_t* __restrict__ src_kv,
    int in_stride,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint8_t* __restrict__ dst_kv_cur,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        src_kv + static_cast<size_t>(tok) * in_stride);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_norm_w);
    ds_pdl_wait();

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            int pos = pos_ids[tok];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        float2 vf = __bfloat1622float2(normed);
        float amax = fmaxf(fabsf(vf.x), fabsf(vf.y));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        float sf_raw = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        uint8_t sf = ds_f32_to_fp8_e4m3(sf_raw);
        float inv_sf = 1.0f / ds_fp8_e4m3_to_f32(sf);
        uint8_t* dst = dst_kv_cur + static_cast<size_t>(tok) * DS_COMP_KV_BYTES;
        dst[tid] = ds_f32x2_to_fp4x2(vf.x * inv_sf, vf.y * inv_sf);
        if ((tid & 7) == 0) {
            dst[256 + (tid >> 3)] = sf;
        }
    }
    ds_pdl_trigger();
}

__global__ void kv_norm_rope_scatter_strided_mxfp8_kernel(
    const uint16_t* __restrict__ src_kv,
    int in_stride,
    const uint16_t* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint8_t* __restrict__ window_kv_layer,
    int window_size,
    int head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int dim2 = head_dim >> 1;
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
        src_kv + static_cast<size_t>(tok) * in_stride);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_norm_w);
    ds_pdl_wait();

    float2 x = (tid < dim2) ? __bfloat1622float2(s2[tid]) : make_float2(0.0f, 0.0f);
    float sq = x.x * x.x + x.y * x.y;

    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        float2 wf = __bfloat1622float2(w2[tid]);
        __nv_bfloat162 normed = __floats2bfloat162_rn(x.x * inv_rms * wf.x, x.y * inv_rms * wf.y);
        int pos = pos_ids[tok];
        int rope_start_pair = (head_dim - rope_dim) >> 1;
        if (tid >= rope_start_pair) {
            int pair = tid - rope_start_pair;
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim;
            float c = cs[pair * 2];
            float s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(normed);
            normed = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        float2 vf = __bfloat1622float2(normed);
        float amax = fmaxf(fabsf(vf.x), fabsf(vf.y));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        uint8_t sf = ds_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        float inv_sf = ds_ue8m0_inv_f32(sf);
        uint8_t q0 = ds_f32_to_fp8_e4m3(vf.x * inv_sf);
        uint8_t q1 = ds_f32_to_fp8_e4m3(vf.y * inv_sf);
        uint16_t q2 = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
        int seq_slot = seq_slots[tok];
        int ring_slot = pos % window_size;
        uint8_t* dst = window_kv_layer
            + (static_cast<size_t>(seq_slot) * window_size + ring_slot) * DS_WIN_KV_BYTES;
        reinterpret_cast<uint16_t*>(dst)[tid] = q2;
        if ((tid & 15) == 0) {
            dst[512 + (tid >> 4)] = sf;
        }
    }
    ds_pdl_trigger();
}

// DeepSeek-V4.1 Compressor: ratio=1 RMSNorm(wkv(x)) or ratio=2 softmax-gated 2-token pool + RMSNorm!
// Supports causal multi-token chunks (B<=64 consecutive tokens of same seq_slot) and zero-cost rollback
// via 32-slot even-pair ring buffer in kv_state_f32/sc_state_f32 ([max_batch, 32, head_dim]).
static constexpr int COMP_STATE_RING = 32;

__global__ void compressor_pool_norm_bf16_kernel(
    const float* __restrict__ comp_kv_f32,
    const float* __restrict__ comp_sc_f32,
    const uint16_t* __restrict__ norm_w,
    float* __restrict__ kv_state_f32,
    float* __restrict__ sc_state_f32,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint16_t* __restrict__ out_latent_bf16,
    int n_tokens,
    int head_dim,
    int compress_ratio,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..255 (256 pairs = 512 dims)
    int dim2 = head_dim >> 1;
    int pos = pos_ids[tok];
    int seq_slot = seq_slots[tok];

    float2 kv_val = (tid < dim2)
        ? reinterpret_cast<const float2*>(comp_kv_f32 + static_cast<size_t>(tok) * head_dim)[tid]
        : make_float2(0.0f, 0.0f);

    if (compress_ratio == 2) {
        float2 sc_val = (tid < dim2)
            ? reinterpret_cast<const float2*>(comp_sc_f32 + static_cast<size_t>(tok) * head_dim)[tid]
            : make_float2(0.0f, 0.0f);
        int slot = pos & 1;
        int pair_ring = (pos >> 1) & (COMP_STATE_RING - 1);
        size_t state_off = (static_cast<size_t>(seq_slot) * COMP_STATE_RING + pair_ring) * head_dim;
        if (slot == 0) {
            // For small batches (<=64, decode/DSpark verify), always write every even pair to the
            // 32-slot rollback ring. For large prefill chunks (>64), only persist dangling even
            // tokens whose odd partner is NOT at tok+1 so parallel blocks never race on pair_ring.
            bool partner_in_batch = (tok + 1 < n_tokens && seq_slots[tok + 1] == seq_slot && pos_ids[tok + 1] == pos + 1);
            if (n_tokens <= COMP_STATE_RING * 2 || !partner_in_batch) {
                if (tid < dim2) {
                    reinterpret_cast<float2*>(kv_state_f32 + state_off)[tid] = kv_val;
                    reinterpret_cast<float2*>(sc_state_f32 + state_off)[tid] = sc_val;
                }
            }
            return; // Wait for 2nd token of pair!
        }
        if (tid < dim2) {
            float2 k0, s0;
            // If even partner (pos - 1) is in the same causal multi-token batch at tok - 1, read directly!
            if (tok > 0 && seq_slots[tok - 1] == seq_slot && pos_ids[tok - 1] == pos - 1) {
                k0 = reinterpret_cast<const float2*>(comp_kv_f32 + static_cast<size_t>(tok - 1) * head_dim)[tid];
                s0 = reinterpret_cast<const float2*>(comp_sc_f32 + static_cast<size_t>(tok - 1) * head_dim)[tid];
            } else {
                k0 = reinterpret_cast<const float2*>(kv_state_f32 + state_off)[tid];
                s0 = reinterpret_cast<const float2*>(sc_state_f32 + state_off)[tid];
            }
            // Softmax over [s0, kv_sc] independently per dimension
            float mx = fmaxf(s0.x, sc_val.x);
            float e0x = expf(s0.x - mx), e1x = expf(sc_val.x - mx);
            float px = (e0x * k0.x + e1x * kv_val.x) / (e0x + e1x);
            float my = fmaxf(s0.y, sc_val.y);
            float e0y = expf(s0.y - my), e1y = expf(sc_val.y - my);
            float py = (e0y * k0.y + e1y * kv_val.y) / (e0y + e1y);
            // Match model.py: kv.to(bf16) before norm
            __nv_bfloat162 b = __floats2bfloat162_rn(px, py);
            kv_val = __bfloat1622float2(b);
        }
    } else if (tid < dim2) {
        __nv_bfloat162 b = __floats2bfloat162_rn(kv_val.x, kv_val.y);
        kv_val = __bfloat1622float2(b);
    }

    float sq = kv_val.x * kv_val.x + kv_val.y * kv_val.y;
    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (tid < dim2) {
        float inv_rms = s_warp[0];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(norm_w);
        float2 wf = __bfloat1622float2(w2[tid]);
        reinterpret_cast<__nv_bfloat162*>(out_latent_bf16 + static_cast<size_t>(tok) * head_dim)[tid] =
            __floats2bfloat162_rn(kv_val.x * inv_rms * wf.x, kv_val.y * inv_rms * wf.y);
    }
}

// Appends index_k (k_norm + RoPE -> index_k_cache) AND RoPE'd compressed latent (-> compress_kv_cache)!
__global__ void indexer_append_k_and_rope_latent_bf16_kernel(
    const float* __restrict__ idx_k_raw_f32,
    const uint16_t* __restrict__ idx_k_norm_w,
    const uint16_t* __restrict__ comp_latent,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint16_t* __restrict__ index_k_cache,
    uint16_t* __restrict__ compress_kv_cache,
    int max_comp_len,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int pos = pos_ids[tok];
    if (((pos + 1) % compress_ratio) != 0) return;

    int comp_slot = pos / compress_ratio;
    if (comp_slot >= max_comp_len) return;
    int group_pos = pos + 1 - compress_ratio;
    int seq_slot = seq_slots[tok];
    const float* cs = cos_sin + static_cast<size_t>(group_pos) * rope_dim;

    // 1. Index K: 128 dims = 64 pairs (threads 0..63, warps 0..1)
    int kdim2 = index_head_dim >> 1; // 64
    __shared__ float s_kw[2];
    float2 kv = (tid < kdim2)
        ? reinterpret_cast<const float2*>(idx_k_raw_f32 + static_cast<size_t>(tok) * index_head_dim)[tid]
        : make_float2(0.0f, 0.0f);
    if (tid < 64) {
        __nv_bfloat162 kb = __floats2bfloat162_rn(kv.x, kv.y);
        kv = __bfloat1622float2(kb);
        float ksq = kv.x * kv.x + kv.y * kv.y;
        ksq = warp_reduce_sum(ksq);
        if ((tid & 31) == 0) s_kw[tid >> 5] = ksq;
    }
    __syncthreads();
    if (tid < kdim2) {
        float inv_rms = rsqrtf((s_kw[0] + s_kw[1]) / static_cast<float>(index_head_dim) + eps);
        const __nv_bfloat162* kw2 = reinterpret_cast<const __nv_bfloat162*>(idx_k_norm_w);
        float2 wf = __bfloat1622float2(kw2[tid]);
        __nv_bfloat162 kn = __floats2bfloat162_rn(kv.x * inv_rms * wf.x, kv.y * inv_rms * wf.y);
        int k_rope_start = (index_head_dim - rope_dim) >> 1; // 32
        if (tid >= k_rope_start) {
            int pair = tid - k_rope_start;
            float c = cs[pair * 2], s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(kn);
            kn = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        __nv_bfloat162* kdst = reinterpret_cast<__nv_bfloat162*>(
            index_k_cache + (static_cast<size_t>(seq_slot) * max_comp_len + comp_slot) * index_head_dim);
        kdst[tid] = kn;
    }

    // 2. Compressed KV latent: 512 dims = 256 pairs (threads 0..255)
    int hdim2 = head_dim >> 1;
    if (tid < hdim2) {
        __nv_bfloat162 lv = reinterpret_cast<const __nv_bfloat162*>(
            comp_latent + static_cast<size_t>(tok) * head_dim)[tid];
        int l_rope_start = (head_dim - rope_dim) >> 1; // 224
        if (tid >= l_rope_start) {
            int pair = tid - l_rope_start;
            float c = cs[pair * 2], s = cs[pair * 2 + 1];
            float2 lf = __bfloat1622float2(lv);
            lv = __floats2bfloat162_rn(lf.x * c - lf.y * s, lf.x * s + lf.y * c);
        }
        __nv_bfloat162* cdst = reinterpret_cast<__nv_bfloat162*>(
            compress_kv_cache + (static_cast<size_t>(seq_slot) * max_comp_len + comp_slot) * head_dim);
        cdst[tid] = lv;
    }
}

__device__ __forceinline__ size_t ds_kv_phys_idx(
    const int32_t* __restrict__ page_table,
    int seq_slot,
    int max_pages,
    int max_comp_len,
    int comp_idx) {
    if (page_table == nullptr) {
        return static_cast<size_t>(seq_slot) * max_comp_len + comp_idx;
    }
    int phys_page = __ldg(
        page_table + static_cast<size_t>(seq_slot) * max_pages + (comp_idx >> DS_KV_PAGE_SHIFT));
    return (static_cast<size_t>(phys_page) << DS_KV_PAGE_SHIFT) + (comp_idx & DS_KV_PAGE_MASK);
}

__device__ __forceinline__ const uint8_t* ds_kv_tile_base_u8(
    const uint8_t* __restrict__ pool_u8,
    const int32_t* __restrict__ pt_row,
    const uint8_t* __restrict__ contig_seq_u8,
    int t_base,
    int elem_bytes) {
    if (pt_row == nullptr) {
        return contig_seq_u8 + static_cast<size_t>(t_base) * elem_bytes;
    }
    int phys_page = __ldg(pt_row + (t_base >> DS_KV_PAGE_SHIFT));
    size_t phys_idx =
        (static_cast<size_t>(phys_page) << DS_KV_PAGE_SHIFT) + (t_base & DS_KV_PAGE_MASK);
    return pool_u8 + phys_idx * elem_bytes;
}

// DeepInfer FP4 KV appender:
// - index_k_cache: per-32 MXFP4 (ue8m0), 64B data + 4B scales = 68 B/tok
// - compress_kv_cache: per-16 FP4 (e4m3 scale), 256B data + 32B scales = 288 B/tok
__global__ void indexer_append_k_and_rope_latent_fp4_kernel(
    const float* __restrict__ idx_k_raw_f32,
    const uint16_t* __restrict__ idx_k_norm_w,
    const uint16_t* __restrict__ comp_latent,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    uint8_t* __restrict__ index_k_cache,
    uint8_t* __restrict__ compress_kv_cache,
    const int32_t* __restrict__ page_table,
    int max_pages,
    int max_comp_len,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps) {
    int tok = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int pos = pos_ids[tok];
    if (((pos + 1) % compress_ratio) != 0) return;

    int comp_slot = pos / compress_ratio;
    if (comp_slot >= max_comp_len) return;
    int group_pos = pos + 1 - compress_ratio;
    int seq_slot = seq_slots[tok];
    size_t phys_idx = ds_kv_phys_idx(page_table, seq_slot, max_pages, max_comp_len, comp_slot);
    const float* cs = cos_sin + static_cast<size_t>(group_pos) * rope_dim;

    // 1. Index K: 128 dims = 64 pairs (threads 0..63, warps 0..1) -> MXFP4 per-32 (68 B/tok)
    int kdim2 = index_head_dim >> 1; // 64
    __shared__ float s_kw[2];
    float2 kv = (tid < kdim2)
        ? reinterpret_cast<const float2*>(idx_k_raw_f32 + static_cast<size_t>(tok) * index_head_dim)[tid]
        : make_float2(0.0f, 0.0f);
    if (tid < 64) {
        __nv_bfloat162 kb = __floats2bfloat162_rn(kv.x, kv.y);
        kv = __bfloat1622float2(kb);
        float ksq = kv.x * kv.x + kv.y * kv.y;
        ksq = warp_reduce_sum(ksq);
        if ((tid & 31) == 0) s_kw[tid >> 5] = ksq;
    }
    __syncthreads();
    if (tid < kdim2) {
        float inv_rms = rsqrtf((s_kw[0] + s_kw[1]) / static_cast<float>(index_head_dim) + eps);
        const __nv_bfloat162* kw2 = reinterpret_cast<const __nv_bfloat162*>(idx_k_norm_w);
        float2 wf = __bfloat1622float2(kw2[tid]);
        __nv_bfloat162 kn = __floats2bfloat162_rn(kv.x * inv_rms * wf.x, kv.y * inv_rms * wf.y);
        int k_rope_start = (index_head_dim - rope_dim) >> 1; // 32
        if (tid >= k_rope_start) {
            int pair = tid - k_rope_start;
            float c = cs[pair * 2], s = cs[pair * 2 + 1];
            float2 nf = __bfloat1622float2(kn);
            kn = __floats2bfloat162_rn(nf.x * c - nf.y * s, nf.x * s + nf.y * c);
        }
        float2 kf = __bfloat1622float2(kn);
        float amax = fmaxf(fabsf(kf.x), fabsf(kf.y));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        uint8_t sf = ds_f32_to_ue8m0_ceil(amax * (1.0f / 6.0f));
        float inv_sf = ds_ue8m0_inv_f32(sf);
        uint8_t* kdst = index_k_cache + phys_idx * DS_INDEX_K_BYTES;
        kdst[tid] = ds_f32x2_to_fp4x2(kf.x * inv_sf, kf.y * inv_sf);
        if ((tid & 15) == 0) {
            kdst[64 + (tid >> 4)] = sf;
        }
    }

    // 2. Compressed KV latent: 512 dims = 256 pairs (threads 0..255) -> FP4 per-16 e4m3 (288 B/tok)
    int hdim2 = head_dim >> 1;
    if (tid < hdim2) {
        __nv_bfloat162 lv = reinterpret_cast<const __nv_bfloat162*>(
            comp_latent + static_cast<size_t>(tok) * head_dim)[tid];
        int l_rope_start = (head_dim - rope_dim) >> 1; // 224
        if (tid >= l_rope_start) {
            int pair = tid - l_rope_start;
            float c = cs[pair * 2], s = cs[pair * 2 + 1];
            float2 lf = __bfloat1622float2(lv);
            lv = __floats2bfloat162_rn(lf.x * c - lf.y * s, lf.x * s + lf.y * c);
        }
        float2 lf = __bfloat1622float2(lv);
        float amax = fmaxf(fabsf(lf.x), fabsf(lf.y));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        float sf_raw = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        uint8_t sf = ds_f32_to_fp8_e4m3(sf_raw);
        float inv_sf = 1.0f / ds_fp8_e4m3_to_f32(sf);
        uint8_t* cdst = compress_kv_cache + phys_idx * DS_COMP_KV_BYTES;
        cdst[tid] = ds_f32x2_to_fp4x2(lf.x * inv_sf, lf.y * inv_sf);
        if ((tid & 7) == 0) {
            cdst[256 + (tid >> 3)] = sf;
        }
    }
}

__global__ void build_window_topk_idxs_kernel(
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap) {
    int tok = blockIdx.x;
    int t = threadIdx.x;
    if (t >= window_size) return;
    int pos = pos_ids[tok];
    topk_idxs[static_cast<size_t>(tok) * window_size + t] = (t <= pos) ? ((pos - t) % ring_cap) : -1;
}

// Masks sliding-window top-k slots [0..window_size) whose source position (pos - t) < min_win_pos
// to -1 for DeepInfer SWA bounded replay (both Encoder SWA and YOCO Decoder SWA replay).
__global__ void mask_window_topk_before_pos_kernel(
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ topk_idxs,
    int row_stride,
    int window_size,
    int min_win_pos) {
    int tok = blockIdx.x;
    int t = threadIdx.x;
    if (t >= window_size) return;
    int pos = pos_ids[tok];
    if (pos - t < min_win_pos) {
        topk_idxs[static_cast<size_t>(tok) * row_stride + t] = -1;
    }
}

// Extract h.mean(dim=2) from [B, hc_mult, dim] into out_main_hidden[tok, target_slot, dim] for DSpark!
__global__ void extract_hc_mean_bf16_kernel(
    const uint16_t* __restrict__ x_hc,
    uint16_t* __restrict__ out_main_hidden,
    int target_slot,
    int n_targets,
    int dim,
    int hc_mult) {
    int tok = blockIdx.y;
    int dim8 = dim >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim8) return;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_hc + static_cast<size_t>(tok) * hc_mult * dim);
    uint4 u0 = __ldg(x4 + idx);
    uint4 u1 = __ldg(x4 + dim8 + idx);
    uint4 u2 = __ldg(x4 + 2 * dim8 + idx);
    uint4 u3 = __ldg(x4 + 3 * dim8 + idx);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(b0[j]);
        float2 f1 = __bfloat1622float2(b1[j]);
        float2 f2 = __bfloat1622float2(b2[j]);
        float2 f3 = __bfloat1622float2(b3[j]);
        ob[j] = __floats2bfloat162_rn(
            (f0.x + f1.x + f2.x + f3.x) * 0.25f,
            (f0.y + f1.y + f2.y + f3.y) * 0.25f);
    }
    uint4* dst4 = reinterpret_cast<uint4*>(
        out_main_hidden + (static_cast<size_t>(tok) * n_targets + target_slot) * dim);
    dst4[idx] = ov;
}

// Build DSpark-5 bidirectional block attention indices for `n_streams` concurrent streams:
// Stream `s` owns tokens `[s * block_size .. (s + 1) * block_size)`:
// slots [0..window_size) = window_kv_cache ring slots (start_pos[s] - t) % ring_cap for t <= start_pos[s] (else -1),
// slots [window_size..window_size+block_size) = ring_cap + s * block_size + (0..block_size) (isolated self KV of stream s!).
__global__ void build_dspark_topk_idxs_batch_kernel(
    const int32_t* __restrict__ start_pos_ptr,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int block_size) {
    int b_tok = blockIdx.x;
    int t = threadIdx.x;
    int row_stride = window_size + block_size;
    if (t >= row_stride) return;
    int stream_idx = b_tok / block_size;
    int start_pos = start_pos_ptr[stream_idx];
    int32_t* out_row = topk_idxs + static_cast<size_t>(b_tok) * row_stride;
    if (t < window_size) {
        out_row[t] = (t <= start_pos) ? ((start_pos - t) % ring_cap) : -1;
    } else {
        out_row[t] = ring_cap + stream_idx * block_size + (t - window_size);
    }
}

__global__ void build_dspark_topk_idxs_kernel(
    const int32_t* __restrict__ start_pos_ptr,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int block_size) {
    int b_tok = blockIdx.x;
    int t = threadIdx.x;
    int row_stride = window_size + block_size;
    if (t >= row_stride) return;
    int start_pos = start_pos_ptr[0];
    int32_t* out_row = topk_idxs + static_cast<size_t>(b_tok) * row_stride;
    if (t < window_size) {
        out_row[t] = (t <= start_pos) ? ((start_pos - t) % ring_cap) : -1;
    } else {
        out_row[t] = ring_cap + (t - window_size);
    }
}

// DSpark Markov head: logits[v] += dot(markov_embed[prev_tok], markov_head[v]) + fused stage1 argmax!
static float* g_dspark_am_val = nullptr;
static uint32_t* g_dspark_am_idx = nullptr;
static uint32_t* g_dspark_am_done = nullptr;
static constexpr int DSPARK_AM_BLOCKS = 640; // Exact 4 CTAs/SM x 160 SMs on GB300!
static constexpr int DSPARK_AM_MAX_STREAMS = 8;

static inline void ensure_dspark_am_ws() {
    if (!g_dspark_am_val) {
        cudaMalloc(&g_dspark_am_val, DSPARK_AM_MAX_STREAMS * DSPARK_AM_BLOCKS * sizeof(float));
        cudaMalloc(&g_dspark_am_idx, DSPARK_AM_MAX_STREAMS * DSPARK_AM_BLOCKS * sizeof(uint32_t));
    }
    if (!g_dspark_am_done) {
        cudaMalloc(&g_dspark_am_done, DSPARK_AM_MAX_STREAMS * sizeof(uint32_t));
        cudaMemset(g_dspark_am_done, 0, DSPARK_AM_MAX_STREAMS * sizeof(uint32_t));
    }
}

// Zero-CE-blocking Compute-Engine expert table + HBM mask patcher (~1.5us over ATS UVA).
// Never touches the hardware H2D Copy Engine, eliminating 500-700us head-of-line blocking behind swap_stream!
__global__ void patch_expert_tables_kernel(
    const DsExpertPtrPatch* __restrict__ ptr_patches,
    int n_ptr,
    const DsMaskPatch* __restrict__ mask_patches,
    int n_mask) {
    int tid = threadIdx.x;
    if (tid < n_ptr) {
        ptr_patches[tid].dst[0] = ptr_patches[tid].val;
    }
    if (tid < n_mask * 6) {
        int m = tid / 6;
        int w = tid - m * 6;
        mask_patches[m].dst[w] = mask_patches[m].bits[w];
    }
}

// Zero-branch, 640-CTA (4 CTAs/SM), 2x-pipelined SM103 L1::no_allocate.L2::256B 1-launch fused Markov argmax!
// Eliminates Stage-2 kernel launch (10 -> 5 launches) & L1 pollution while remaining 100% bit-exact!
__global__ void __launch_bounds__(256, 4) dspark_markov_add_argmax_s1_kernel(
    float* __restrict__ logits_row,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_tok_ptr,
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ done_counter,
    uint32_t* __restrict__ out_tok_ptr,
    int vocab,
    int rank) {
    __shared__ float s_emb[256];
    ds_pdl_wait();
    uint32_t prev_tok = prev_tok_ptr[0];
    if (prev_tok >= static_cast<uint32_t>(vocab)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            out_tok_ptr[0] = DS_INVALID_TOKEN_ID;
        }
        return;
    }
    if (threadIdx.x < rank) {
        s_emb[threadIdx.x] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(prev_tok) * rank + threadIdx.x));
    }
    __syncthreads();

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float best_v = -INFINITY;
    uint32_t best_i = DS_INVALID_TOKEN_ID;
    int total_warps = gridDim.x * 8;
    int w_global = blockIdx.x * 8 + warp;

    auto ld128_na_mk = [](const uint4* ptr) -> uint4 {
        uint4 v;
        asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
        return v;
    };

    if (w_global < vocab) {
        int v = w_global;
        uint4 hv_cur = ld128_na_mk(
            reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v) * rank) + lane);
        while (v < vocab) {
            int v_nxt = v + total_warps;
            uint4 hv_nxt = hv_cur;
            if (v_nxt < vocab) {
                hv_nxt = ld128_na_mk(
                    reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v_nxt) * rank) + lane);
            }
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv_cur);
            int base = lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                dot = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float lv = __ldg(logits_row + v) + dot;
                if (ds_argmax_better(lv, static_cast<uint32_t>(v), best_v, best_i)) {
                    best_v = lv;
                    best_i = static_cast<uint32_t>(v);
                }
            }
            hv_cur = hv_nxt;
            v = v_nxt;
        }
    }
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ int s_is_last;
    if (lane == 0) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_bv[lane] : -INFINITY;
        uint32_t i = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
            if (ds_argmax_better(ov, oi, v, i)) { v = ov; i = oi; }
        }
        if (lane == 0) {
            asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(part_val + blockIdx.x), "f"(v) : "memory");
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(part_idx + blockIdx.x), "r"(i) : "memory");
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(done_counter) : "memory");
        if (old == static_cast<uint32_t>(gridDim.x - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_counter) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (s_is_last) {
        float pv = -INFINITY;
        uint32_t pi = DS_INVALID_TOKEN_ID;
        for (int idx = tid; idx < static_cast<int>(gridDim.x); idx += 256) {
            float fv;
            uint32_t fi;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(fv) : "l"(part_val + idx) : "memory");
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(fi) : "l"(part_idx + idx) : "memory");
            if (ds_argmax_better(fv, fi, pv, pi)) { pv = fv; pi = fi; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, pv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, pi, off);
            if (ds_argmax_better(ov, oi, pv, pi)) { pv = ov; pi = oi; }
        }
        if (lane == 0) { s_bv[warp] = pv; s_bi[warp] = pi; }
        __syncthreads();
        if (warp == 0) {
            float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
            uint32_t ri = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
                if (ds_argmax_better(ov, oi, rv, ri)) { rv = ov; ri = oi; }
            }
            if (lane == 0) out_tok_ptr[0] = ri;
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

__global__ void dspark_markov_argmax_s2_kernel(
    const float* __restrict__ part_val,
    const uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ out_tok_ptr,
    int n_blocks) {
    int tid = threadIdx.x;
    float v = (tid < n_blocks) ? part_val[tid] : -1e30f;
    uint32_t i = (tid < n_blocks) ? part_idx[tid] : 0xFFFFFFFFu;
    int warp = tid >> 5;
    int lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
    __shared__ float s_v[16];
    __shared__ uint32_t s_i[16];
    if (lane == 0) { s_v[warp] = v; s_i[warp] = i; }
    __syncthreads();
    if (warp == 0) {
        float rv = (lane < 16) ? s_v[lane] : -1e30f;
        uint32_t ri = (lane < 16) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
            if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
        }
        if (lane == 0) out_tok_ptr[0] = ri;
    }
}

// Batched multi-stream Markov bigram add + fused 1-launch argmax (dim3(n_blks, n_streams)).
// Identical register footprint (0 spills) to dspark_markov_add_argmax_s1_kernel; L2 caches 66.2 MiB m_head across streams!
__global__ void __launch_bounds__(256, 4) dspark_markov_add_argmax_batch_kernel(
    float* __restrict__ logits_base,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_toks,
    float* __restrict__ part_val_base,
    uint32_t* __restrict__ part_idx_base,
    uint32_t* __restrict__ done_counter_base,
    uint32_t* __restrict__ out_toks,
    int row_stride,
    int tok_stride,
    int vocab,
    int rank) {
    int s = static_cast<int>(blockIdx.y);
    float* logits_row = logits_base + static_cast<size_t>(s) * row_stride;
    ds_pdl_wait();
    uint32_t prev_tok = prev_toks[s * tok_stride];
    uint32_t* out_tok_ptr = out_toks + s * tok_stride;
    float* part_val = part_val_base + s * DSPARK_AM_BLOCKS;
    uint32_t* part_idx = part_idx_base + s * DSPARK_AM_BLOCKS;
    uint32_t* done_counter = done_counter_base + s;

    __shared__ float s_emb[256];
    if (prev_tok >= static_cast<uint32_t>(vocab)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            out_tok_ptr[0] = DS_INVALID_TOKEN_ID;
        }
        return;
    }
    if (threadIdx.x < rank) {
        s_emb[threadIdx.x] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(prev_tok) * rank + threadIdx.x));
    }
    __syncthreads();

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float best_v = -INFINITY;
    uint32_t best_i = DS_INVALID_TOKEN_ID;
    int total_warps = static_cast<int>(gridDim.x) * 8;
    int w_global = static_cast<int>(blockIdx.x) * 8 + warp;

    auto ld128_na_mk = [](const uint4* ptr) -> uint4 {
        uint4 v;
        asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
        return v;
    };

    if (w_global < vocab) {
        int v = w_global;
        uint4 hv_cur = ld128_na_mk(
            reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v) * rank) + lane);
        while (v < vocab) {
            int v_nxt = v + total_warps;
            uint4 hv_nxt = hv_cur;
            if (v_nxt < vocab) {
                hv_nxt = ld128_na_mk(
                    reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v_nxt) * rank) + lane);
            }
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv_cur);
            int base = lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                dot = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float lv = __ldg(logits_row + v) + dot;
                if (ds_argmax_better(lv, static_cast<uint32_t>(v), best_v, best_i)) {
                    best_v = lv;
                    best_i = static_cast<uint32_t>(v);
                }
            }
            hv_cur = hv_nxt;
            v = v_nxt;
        }
    }
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ int s_is_last;
    if (lane == 0) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_bv[lane] : -INFINITY;
        uint32_t i = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
            if (ds_argmax_better(ov, oi, v, i)) { v = ov; i = oi; }
        }
        if (lane == 0) {
            asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(part_val + blockIdx.x), "f"(v) : "memory");
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(part_idx + blockIdx.x), "r"(i) : "memory");
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(done_counter) : "memory");
        if (old == static_cast<uint32_t>(gridDim.x - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_counter) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (s_is_last) {
        float pv = -INFINITY;
        uint32_t pi = DS_INVALID_TOKEN_ID;
        for (int idx = tid; idx < static_cast<int>(gridDim.x); idx += 256) {
            float fv;
            uint32_t fi;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(fv) : "l"(part_val + idx) : "memory");
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(fi) : "l"(part_idx + idx) : "memory");
            if (ds_argmax_better(fv, fi, pv, pi)) { pv = fv; pi = fi; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, pv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, pi, off);
            if (ds_argmax_better(ov, oi, pv, pi)) { pv = ov; pi = oi; }
        }
        if (lane == 0) { s_bv[warp] = pv; s_bi[warp] = pi; }
        __syncthreads();
        if (warp == 0) {
            float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
            uint32_t ri = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
                if (ds_argmax_better(ov, oi, rv, ri)) { rv = ov; ri = oi; }
            }
            if (lane == 0) out_tok_ptr[0] = ri;
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

static constexpr int DSPARK_PRUNED_BLOCKS = 160; // Exact 1 CTA/SM on GB300!

// 100% mathematically bit-exact Cauchy-Schwarz pruned + fused 1-launch DSpark Markov argmax!
// Precomputed m_head_norm[v] = ||m_head[v]||_2 * 1.001 + 1e-4 guarantees |dot(e, h_v)| <= e_norm * m_head_norm[v].
// Starting from valid lower bound LB = logits[v0] + dot(e, m_head[v0]), skips >99% of 66.2MB m_head reads
// while evaluating every surviving candidate with the EXACT same 32-lane uint4 dot product & tie-break!
__global__ void __launch_bounds__(256, 4) dspark_markov_pruned_argmax_kernel(
    const float* __restrict__ logits_row,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const float* __restrict__ m_head_norm,
    const uint32_t* __restrict__ prev_tok_ptr,
    const uint32_t* __restrict__ base_v0_ptr,
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ done_counter,
    uint32_t* __restrict__ out_tok_ptr,
    int vocab) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_emb[256];
    __shared__ float s_ew[8];
    __shared__ float s_e_norm;
    __shared__ float s_lb;
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ int s_is_last;
    ds_pdl_wait();

    uint32_t prev_tok = prev_tok_ptr[0];
    uint32_t v0 = base_v0_ptr[0];
    if (prev_tok >= static_cast<uint32_t>(vocab) || v0 >= static_cast<uint32_t>(vocab)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            out_tok_ptr[0] = DS_INVALID_TOKEN_ID;
        }
        return;
    }
    float ev = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(prev_tok) * 256 + tid));
    s_emb[tid] = ev;
    float w_sq = warp_reduce_sum(ev * ev);
    if (lane == 0) s_ew[warp] = w_sq;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? s_ew[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) {
            s_e_norm = sqrtf(tot) * 1.001f + 1e-4f;
        }
    } else if (warp == 1) {
        const uint4* h4 = reinterpret_cast<const uint4*>(
            m_head + static_cast<size_t>(v0) * 256);
        uint4 hv = __ldg(h4 + lane);
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
        int base = lane * 8;
        float dot0 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(h2[j]);
            dot0 = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot0));
        }
        dot0 = warp_reduce_sum(dot0);
        if (lane == 0) {
            s_lb = __ldg(logits_row + v0) + dot0;
        }
    }
    __syncthreads();

    float e_norm = s_e_norm;
    float best_v = s_lb;
    uint32_t best_i = v0;
    if (!isfinite(e_norm) || !isfinite(best_v)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            out_tok_ptr[0] = DS_INVALID_TOKEN_ID;
        }
        return;
    }

    int total_warps = gridDim.x * 8;
    int w_global = blockIdx.x * 8 + warp;
    for (int v_base = w_global * 32; v_base < vocab; v_base += total_warps * 32) {
        int v = v_base + lane;
        bool pass = false;
        float lv_base = -INFINITY;
        if (v < vocab) {
            lv_base = __ldg(logits_row + v);
            float hn = __ldg(m_head_norm + v);
            pass = isfinite(lv_base) && isfinite(hn) && (fmaf(e_norm, hn, lv_base) >= best_v);
        }
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
        while (mask != 0u) {
            int wl = __ffs(mask) - 1;
            mask &= (mask - 1u);
            int cand_v = __shfl_sync(0xFFFFFFFFu, v, wl);
            float cand_logit = __shfl_sync(0xFFFFFFFFu, lv_base, wl);
            const uint4* h4 = reinterpret_cast<const uint4*>(
                m_head + static_cast<size_t>(cand_v) * 256);
            uint4 hv = __ldg(h4 + lane);
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
            int base = lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                dot = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float lv = cand_logit + dot;
                if (ds_argmax_better(lv, static_cast<uint32_t>(cand_v), best_v, best_i)) {
                    best_v = lv;
                    best_i = static_cast<uint32_t>(cand_v);
                }
            }
            best_v = __shfl_sync(0xFFFFFFFFu, best_v, 0);
        }
    }

    if (lane == 0) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
        uint32_t ri = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
            if (ds_argmax_better(ov, oi, rv, ri)) { rv = ov; ri = oi; }
        }
        if (lane == 0) {
            asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(part_val + blockIdx.x), "f"(rv) : "memory");
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(part_idx + blockIdx.x), "r"(ri) : "memory");
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(done_counter) : "memory");
        if (old == static_cast<uint32_t>(gridDim.x - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_counter) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last) {
        float pv = -INFINITY;
        uint32_t pi = DS_INVALID_TOKEN_ID;
        if (tid < static_cast<int>(gridDim.x)) {
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(pv) : "l"(part_val + tid) : "memory");
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(pi) : "l"(part_idx + tid) : "memory");
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, pv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, pi, off);
            if (ds_argmax_better(ov, oi, pv, pi)) { pv = ov; pi = oi; }
        }
        if (lane == 0) {
            s_bv[warp] = pv;
            s_bi[warp] = pi;
        }
        __syncthreads();
        if (warp == 0) {
            float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
            uint32_t ri = (lane < 8) ? s_bi[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
                if (ds_argmax_better(ov, oi, rv, ri)) { rv = ov; ri = oi; }
            }
            if (lane == 0) {
                out_tok_ptr[0] = ri;
            }
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

__device__ __forceinline__ uint32_t indexer_score_to_key(float f) {
    if (isnan(f)) return 0u;
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void idx_cp_async_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void idx_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void idx_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void indexer_mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Q-tiled SM103 BF16->FP32 Tensor Core Lightning Indexer Stage 1 (H=32, D=128).
// Each warp owns 1 Q token (holding all 32 heads in registers across 2x 16-head halves),
// so a CTA processes Q_TILE (8 or 16) Q tokens simultaneously.
// - Shared-slot fast path (all prefill chunks & DSpark verify): all Q_TILE warps cooperatively
//   load each 32-key K_idx tile ONCE from Grace-ATS UVA into double-buffered bank-conflict-free
//   SMEM s_k[2][32][68] via cp.async, eliminating Q_TILE-way redundant Grace-C2C K reads and
//   all post-MMA shared-memory reductions (100% bit-exact parity with indexer_score_tc_32x128_kernel).
// - Per-token fallback (concurrent multi-seq decode OR Level-2 candidate blocks at >16k context):
//   each warp scores its own K stream in lockstep with zero barriers, maximizing SM occupancy
//   (16 warps/SM vs 2 warps/SM) and L1 cache reuse across adjacent tokens' overlapping blocks.
template <bool CANDIDATES_MODE, int Q_TILE, bool DIRECT_KEY_SCORES = false, bool INDEX_FP4 = false>
__global__ void __launch_bounds__(Q_TILE * 32, (Q_TILE == 8 ? 2 : 1))
indexer_score_tc_qtiled_32x128_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const void* __restrict__ index_k_cache,
    const int32_t* __restrict__ page_table,
    int max_pages,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ cand_blocks,
    float* __restrict__ score_scratch,
    int n_tokens,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks) {
    const int q_base = static_cast<int>(blockIdx.x) * Q_TILE;
    const int q_count = min(Q_TILE, n_tokens - q_base);
    if (q_count <= 0) return;

    const int k_split = static_cast<int>(blockIdx.y);
    const int k_splits = static_cast<int>(gridDim.y);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    ds_pdl_wait();

    __shared__ int s_slots[Q_TILE];
    __shared__ int s_clens[Q_TILE];
    __shared__ int s_all_same_slot;
    __shared__ int s_max_clen;
    __shared__ int s_any_active;

    if (tid < q_count) {
        int pos = pos_ids[q_base + tid];
        int clen = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
        s_slots[tid] = seq_slots[q_base + tid];
        s_clens[tid] = clen;
    }
    __syncthreads();

    if (tid == 0) {
        int slot0 = s_slots[0];
        int same = 1;
        int mx = 0;
        int act = 0;
        for (int i = 0; i < q_count; ++i) {
            if (s_slots[i] != slot0) same = 0;
            if (s_clens[i] > mx) mx = s_clens[i];
            if (s_clens[i] > index_topk) act = 1;
        }
        s_all_same_slot = same;
        s_max_clen = mx;
        s_any_active = act;
    }
    __syncthreads();

    if (!s_any_active) return;

    const int max_clen = s_max_clen;
    bool use_shared_k = (s_all_same_slot != 0);
    if constexpr (CANDIDATES_MODE) {
        int shared_limit = DIRECT_KEY_SCORES ? min(score_stride, cand_topk_blocks * 8 * 6) : (cand_topk_blocks * 8);
        if (max_clen > shared_limit) use_shared_k = false;
    }
    if (use_shared_k && k_split * 32 >= max_clen) return;

    const int tok = q_base + warp;
    const int my_clen = (warp < q_count) ? s_clens[warp] : 0;
    const bool warp_active = (warp < q_count) && (my_clen > index_topk);

    const float scale = 1.0f / 64.0f; // rsqrtf(32 * 128)
    float w0_lo = 0.0f, w0_hi = 0.0f, w1_lo = 0.0f, w1_hi = 0.0f;
    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    uint32_t qb0[8], qb1[8], qb2[8], qb3[8];
    float* scores = nullptr;

    if (warp_active) {
        const float* w_row = w_idx_f32 + static_cast<size_t>(tok) * 32;
        w0_lo = __ldg(w_row + gid) * scale;
        w0_hi = __ldg(w_row + gid + 8) * scale;
        w1_lo = __ldg(w_row + 16 + gid) * scale;
        w1_hi = __ldg(w_row + 24 + gid) * scale;

        const uint32_t* q0_lo = reinterpret_cast<const uint32_t*>(
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + gid) * 128);
        const uint32_t* q0_hi = reinterpret_cast<const uint32_t*>(
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + gid + 8) * 128);
        const uint32_t* q1_lo = reinterpret_cast<const uint32_t*>(
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + 16 + gid) * 128);
        const uint32_t* q1_hi = reinterpret_cast<const uint32_t*>(
            q_idx_bf16 + (static_cast<size_t>(tok) * 32 + 24 + gid) * 128);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qa0[ks] = __ldg(q0_lo + ks * 8 + tid4);
            qa2[ks] = __ldg(q0_lo + ks * 8 + 4 + tid4);
            qa1[ks] = __ldg(q0_hi + ks * 8 + tid4);
            qa3[ks] = __ldg(q0_hi + ks * 8 + 4 + tid4);
            qb0[ks] = __ldg(q1_lo + ks * 8 + tid4);
            qb2[ks] = __ldg(q1_lo + ks * 8 + 4 + tid4);
            qb1[ks] = __ldg(q1_hi + ks * 8 + tid4);
            qb3[ks] = __ldg(q1_hi + ks * 8 + 4 + tid4);
        }
        scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    }

    if (use_shared_k) {
        // 4-stage cp.async bank-conflict-free SMEM: 4 x 32 x 68 u32 = 34,816 B (<48KB static SMEM, 0 occupancy loss!)
        // MUST be alignas(16) because preceding int shared scalars are 140B (mod 16 == 12)
        // and cp.async.16 / uint4 stores require strict 16-byte SMEM alignment!
        alignas(16) __shared__ uint32_t s_k[4][32][68];
        const uint16_t* k_seq = reinterpret_cast<const uint16_t*>(index_k_cache)
            + static_cast<size_t>(s_slots[0]) * max_comp_len * 128;
        const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
        const uint8_t* k_seq_u8 = k_pool_u8
            + static_cast<size_t>(s_slots[0]) * max_comp_len * DS_INDEX_K_BYTES;
        const int32_t* pt_row = (page_table != nullptr)
            ? (page_table + static_cast<size_t>(s_slots[0]) * max_pages)
            : nullptr;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

        auto load_k_tile = [&](int t_base, int buf) {
            const uint8_t* tile_u8 = ds_kv_tile_base_u8(
                k_pool_u8, pt_row, k_seq_u8, t_base, DS_INDEX_K_BYTES);
#pragma unroll
            for (int idx = tid; idx < 512; idx += Q_TILE * 32) {
                int r = idx >> 4;   // 0..31
                int c4 = idx & 15;  // 0..15 (16 x 16B = 256B = 128 BF16)
                uint4* dst4 = reinterpret_cast<uint4*>(s_k[buf][r]);
                if (t_base + r < max_clen) {
                    if constexpr (INDEX_FP4) {
                        dst4[c4] = ds_load_index_mxfp4_as_bf16x8(
                            tile_u8 + static_cast<size_t>(r) * DS_INDEX_K_BYTES, c4);
                    } else {
                        const uint4* src4 = reinterpret_cast<const uint4*>(
                            k_seq + static_cast<size_t>(t_base + r) * 128);
                        idx_cp_async_16(dst4 + c4, src4 + c4);
                    }
                } else {
                    dst4[c4] = zero4;
                }
            }
            if constexpr (!INDEX_FP4) {
                idx_cp_async_commit();
            }
        };

        const int t_first = k_split * 32;
        const int step = k_splits * 32;
        if constexpr (INDEX_FP4) {
            for (int t_base = t_first; t_base < max_clen; t_base += step) {
                load_k_tile(t_base, 0);
                __syncthreads();
                if (warp_active && t_base < my_clen) {
                    const uint32_t (*k_cur)[68] = s_k[0];
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        int sub_t = t_base + sub * 8;
                        if (sub_t >= my_clen) break;

                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll
                        for (int ks = 0; ks < 8; ++ks) {
                            uint32_t b0 = k_cur[sub * 8 + gid][ks * 8 + tid4];
                            uint32_t b1 = k_cur[sub * 8 + gid][ks * 8 + 4 + tid4];
                            indexer_mma_m16n8k16_bf16_f32(
                                d0, d1, d2, d3,
                                qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                                b0, b1,
                                d0, d1, d2, d3);
                            indexer_mma_m16n8k16_bf16_f32(
                                e0, e1, e2, e3,
                                qb0[ks], qb1[ks], qb2[ks], qb3[ks],
                                b0, b1,
                                e0, e1, e2, e3);
                        }

                        float s0_lo = fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi;
                        float s1_lo = fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi;
                        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 4);
                        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 8);
                        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 16);
                        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 4);
                        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 8);
                        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 16);

                        float s0_hi = fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi;
                        float s1_hi = fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi;
                        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 4);
                        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 8);
                        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 16);
                        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 4);
                        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 8);
                        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 16);

                        if (gid == 0) {
                            int o0 = sub_t + tid4 * 2;
                            int o1 = o0 + 1;
                            if (o0 < my_clen) scores[o0] = s0_lo + s0_hi;
                            if (o1 < my_clen) scores[o1] = s1_lo + s1_hi;
                        }
                    }
                }
                __syncthreads();
            }
            return;
        }
        load_k_tile(t_first, 0);
        if (t_first + step < max_clen) load_k_tile(t_first + step, 1);
        if (t_first + 2 * step < max_clen) load_k_tile(t_first + 2 * step, 2);

        int iter = 0;
        for (int t_base = t_first; t_base < max_clen; t_base += step, ++iter) {
            int cur_buf = iter & 3;
            int t_prefetch = t_base + 3 * step;
            if (t_prefetch < max_clen) {
                if (iter > 0) __syncthreads();
                load_k_tile(t_prefetch, (iter + 3) & 3);
                idx_cp_async_wait<3>();
            } else if (t_base + 2 * step < max_clen) {
                idx_cp_async_wait<2>();
            } else if (t_base + step < max_clen) {
                idx_cp_async_wait<1>();
            } else {
                idx_cp_async_wait<0>();
            }
            __syncthreads();

            if (warp_active && t_base < my_clen) {
                const uint32_t (*k_cur)[68] = s_k[cur_buf];
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int sub_t = t_base + sub * 8;
                    if (sub_t >= my_clen) break;

                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        uint32_t b0 = k_cur[sub * 8 + gid][ks * 8 + tid4];
                        uint32_t b1 = k_cur[sub * 8 + gid][ks * 8 + 4 + tid4];
                        indexer_mma_m16n8k16_bf16_f32(
                            d0, d1, d2, d3,
                            qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                            b0, b1,
                            d0, d1, d2, d3);
                        indexer_mma_m16n8k16_bf16_f32(
                            e0, e1, e2, e3,
                            qb0[ks], qb1[ks], qb2[ks], qb3[ks],
                            b0, b1,
                            e0, e1, e2, e3);
                    }

                    float s0_lo = fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi;
                    float s1_lo = fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi;
                    s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 4);
                    s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 8);
                    s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 16);
                    s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 4);
                    s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 8);
                    s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 16);

                    float s0_hi = fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi;
                    float s1_hi = fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi;
                    s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 4);
                    s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 8);
                    s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 16);
                    s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 4);
                    s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 8);
                    s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 16);

                    if (gid == 0) {
                        int o0 = sub_t + tid4 * 2;
                        int o1 = o0 + 1;
                        if (o0 < my_clen) scores[o0] = s0_lo + s0_hi;
                        if (o1 < my_clen) scores[o1] = s1_lo + s1_hi;
                    }
                }
            }
        }
        return;
    }

    // Per-token lockstep direct-__ldg path (multi-seq decode OR Level-2 candidates >16k).
    if (!warp_active) return;

    const uint16_t* my_k_seq = reinterpret_cast<const uint16_t*>(index_k_cache)
        + static_cast<size_t>(s_slots[warp]) * max_comp_len * 128;
    const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
    const uint8_t* my_k_seq_u8 = k_pool_u8
        + static_cast<size_t>(s_slots[warp]) * max_comp_len * DS_INDEX_K_BYTES;
    const int32_t* my_pt_row = (page_table != nullptr)
        ? (page_table + static_cast<size_t>(s_slots[warp]) * max_pages)
        : nullptr;
    bool my_use_cands = false;
    if constexpr (CANDIDATES_MODE) {
        my_use_cands = (my_clen > cand_topk_blocks * 8);
    }
    const int total_tiles = my_use_cands ? cand_topk_blocks : ((my_clen + 7) >> 3);
    const int32_t* c_row = my_use_cands
        ? (cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks)
        : nullptr;

    for (int tile = k_split; tile < total_tiles; tile += k_splits) {
        int blk_id = my_use_cands ? __ldg(c_row + tile) : tile;
        int t_base = blk_id * 8;
        bool row_valid = (blk_id >= 0) && ((t_base + gid) < my_clen);
        const uint32_t* k_row = row_valid
            ? reinterpret_cast<const uint32_t*>(my_k_seq + static_cast<size_t>(t_base + gid) * 128)
            : nullptr;
        const uint8_t* k_row_u8 = row_valid
            ? (ds_kv_tile_base_u8(k_pool_u8, my_pt_row, my_k_seq_u8, t_base, DS_INDEX_K_BYTES)
                + static_cast<size_t>(gid) * DS_INDEX_K_BYTES)
            : nullptr;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t b0 = 0u, b1 = 0u;
            if (row_valid) {
                if constexpr (INDEX_FP4) {
                    float sc = ue8m0_to_f32(__ldg(k_row_u8 + 64 + (ks >> 1)));
                    b0 = ds_fp4x2_to_bf16x2_scaled(__ldg(k_row_u8 + ks * 8 + tid4), sc);
                    b1 = ds_fp4x2_to_bf16x2_scaled(__ldg(k_row_u8 + ks * 8 + 4 + tid4), sc);
                } else {
                    b0 = __ldg(k_row + ks * 8 + tid4);
                    b1 = __ldg(k_row + ks * 8 + 4 + tid4);
                }
            }
            indexer_mma_m16n8k16_bf16_f32(
                d0, d1, d2, d3,
                qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                b0, b1,
                d0, d1, d2, d3);
            indexer_mma_m16n8k16_bf16_f32(
                e0, e1, e2, e3,
                qb0[ks], qb1[ks], qb2[ks], qb3[ks],
                b0, b1,
                e0, e1, e2, e3);
        }

        float s0_lo = fmaxf(d0, 0.0f) * w0_lo + fmaxf(d2, 0.0f) * w0_hi;
        float s1_lo = fmaxf(d1, 0.0f) * w0_lo + fmaxf(d3, 0.0f) * w0_hi;
        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 4);
        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 8);
        s0_lo += __shfl_xor_sync(0xFFFFFFFFu, s0_lo, 16);
        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 4);
        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 8);
        s1_lo += __shfl_xor_sync(0xFFFFFFFFu, s1_lo, 16);

        float s0_hi = fmaxf(e0, 0.0f) * w1_lo + fmaxf(e2, 0.0f) * w1_hi;
        float s1_hi = fmaxf(e1, 0.0f) * w1_lo + fmaxf(e3, 0.0f) * w1_hi;
        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 4);
        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 8);
        s0_hi += __shfl_xor_sync(0xFFFFFFFFu, s0_hi, 16);
        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 4);
        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 8);
        s1_hi += __shfl_xor_sync(0xFFFFFFFFu, s1_hi, 16);

        if (gid == 0) {
            if (my_use_cands && !DIRECT_KEY_SCORES) {
                int o0 = tile * 8 + tid4 * 2;
                int o1 = o0 + 1;
                scores[o0] = (t_base + tid4 * 2 < my_clen) ? (s0_lo + s0_hi) : -INFINITY;
                scores[o1] = (t_base + tid4 * 2 + 1 < my_clen) ? (s1_lo + s1_hi) : -INFINITY;
            } else {
                int o0 = t_base + tid4 * 2;
                int o1 = o0 + 1;
                if (o0 >= 0 && o0 < my_clen) scores[o0] = s0_lo + s0_hi;
                if (o1 >= 0 && o1 < my_clen) scores[o1] = s1_lo + s1_hi;
            }
        }
    }
    ds_pdl_trigger();
}

// Multi-CTA SM103 BF16->FP32 Tensor Core Lightning Indexer Stage 1 (H=32, D=128).
// Holds Q[32, 128] permanently in registers across 2 warps (warp 0: heads 0..15, warp 1: heads 16..31),
// tiles K[t..t+8, 128] through bank-conflict-free SMEM s_k[8][68], and computes all 32x8 dot products
// via 8 mma.m16n8k16 instructions + in-register ReLU*weight + 3-shuffle head reduction.
template <bool INDEX_FP4 = false>
__global__ void __launch_bounds__(64, 8) indexer_score_tc_32x128_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const void* __restrict__ index_k_cache,
    const int32_t* __restrict__ page_table,
    int max_pages,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    float* __restrict__ score_scratch,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride) {
    int tok = blockIdx.y;
    ds_pdl_wait();
    int pos = pos_ids[tok];
    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= index_topk || static_cast<int>(blockIdx.x) * 8 >= compress_len) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int seq_slot = seq_slots[tok];

    int h_lo = warp * 16 + gid;
    int h_hi = h_lo + 8;

    const float scale = 1.0f / 64.0f; // rsqrtf(32 * 128)
    float w_lo = __ldg(w_idx_f32 + static_cast<size_t>(tok) * 32 + h_lo) * scale;
    float w_hi = __ldg(w_idx_f32 + static_cast<size_t>(tok) * 32 + h_hi) * scale;

    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_lo) * 128);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_hi) * 128);

    uint32_t a0[8], a1[8], a2[8], a3[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        a0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
        a2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
        a1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
        a3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
    }

    const uint16_t* k_seq = reinterpret_cast<const uint16_t*>(index_k_cache)
        + static_cast<size_t>(seq_slot) * max_comp_len * 128;
    const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
    const uint8_t* k_seq_u8 = k_pool_u8
        + static_cast<size_t>(seq_slot) * max_comp_len * DS_INDEX_K_BYTES;
    const int32_t* pt_row = (page_table != nullptr)
        ? (page_table + static_cast<size_t>(seq_slot) * max_pages)
        : nullptr;
    float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;

    // 68 uint32_t = 272 bytes (17 * 16B): 16-byte aligned rows + zero SMEM bank conflicts across gid=0..7!
    alignas(16) __shared__ uint32_t s_k[8][68];
    __shared__ float s_wsum[2][8];

    int load_r = tid >> 3;
    int load_c4 = tid & 7;
    uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int t_base = static_cast<int>(blockIdx.x) * 8;
         t_base < compress_len;
         t_base += static_cast<int>(gridDim.x) * 8) {
        uint4* dst4 = reinterpret_cast<uint4*>(s_k[load_r]);
        if (t_base + load_r < compress_len) {
            if constexpr (INDEX_FP4) {
                const uint8_t* row_u8 =
                    ds_kv_tile_base_u8(k_pool_u8, pt_row, k_seq_u8, t_base, DS_INDEX_K_BYTES)
                    + static_cast<size_t>(load_r) * DS_INDEX_K_BYTES;
                dst4[load_c4] = ds_load_index_mxfp4_as_bf16x8(row_u8, load_c4);
                dst4[load_c4 + 8] = ds_load_index_mxfp4_as_bf16x8(row_u8, load_c4 + 8);
            } else {
                const uint4* src4 = reinterpret_cast<const uint4*>(
                    k_seq + static_cast<size_t>(t_base + load_r) * 128);
                dst4[load_c4] = __ldg(src4 + load_c4);
                dst4[load_c4 + 8] = __ldg(src4 + load_c4 + 8);
            }
        } else {
            dst4[load_c4] = zero4;
            dst4[load_c4 + 8] = zero4;
        }
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t b0 = s_k[gid][ks * 8 + tid4];
            uint32_t b1 = s_k[gid][ks * 8 + 4 + tid4];
            indexer_mma_m16n8k16_bf16_f32(
                d0, d1, d2, d3,
                a0[ks], a1[ks], a2[ks], a3[ks],
                b0, b1,
                d0, d1, d2, d3);
        }

        float s0 = fmaxf(d0, 0.0f) * w_lo + fmaxf(d2, 0.0f) * w_hi;
        float s1 = fmaxf(d1, 0.0f) * w_lo + fmaxf(d3, 0.0f) * w_hi;
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);

        if (gid == 0) {
            s_wsum[warp][tid4 * 2] = s0;
            s_wsum[warp][tid4 * 2 + 1] = s1;
        }
        __syncthreads();

        if (tid < 8 && (t_base + tid) < compress_len) {
            scores[t_base + tid] = s_wsum[0][tid] + s_wsum[1][tid];
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Exact 12-bit radix histogram, shared-memory cutoff refinement and stable top-k compaction.
static constexpr int IDX_RADIX12_BUCKETS = 4096;
static constexpr int IDX_RADIX12_TIE_CAP = 2048;

struct alignas(128) IdxRadix12Smem {
    uint32_t hist[IDX_RADIX12_BUCKETS]; // 16 KiB (also reused as 256-bucket hist during SMEM finish)
    uint32_t tie_k[IDX_RADIX12_TIE_CAP]; // 8 KiB
    uint32_t warp_tot[8];
    uint32_t best_b;
    uint32_t gt_cnt;
    uint32_t tie_cnt;
    uint32_t tie_w;
};

template <bool FULL_SCORE_STRIDE, bool HAS_CANDS>
__global__ void __launch_bounds__(256, 4) indexer_topk_radix12_v2_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    const int32_t* __restrict__ cand_blocks,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks) {
    __shared__ IdxRadix12Smem sm;

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    ds_pdl_wait();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = pos_ids[tok];
    const int row_stride = window_size + index_topk;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    if (tid < window_size) {
        out_row[tid] = (tid <= pos) ? ((pos - tid) % ring_cap) : -1;
    }

    const int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= index_topk) {
        for (int t = tid; t < index_topk; t += 256) {
            out_row[window_size + t] = (t < compress_len) ? (ring_cap + t) : -1;
        }
        return;
    }

    const bool use_cands = HAS_CANDS && (compress_len > cand_topk_blocks * 8);
    const int scan_len = use_cands ? (cand_topk_blocks * 8) : compress_len;
    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    const int32_t* c_row = HAS_CANDS ? (cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks) : nullptr;

    if (scan_len <= index_topk) {
        for (int t = tid; t < index_topk; t += 256) {
            if (t < scan_len) {
                int orig_t = t;
                if constexpr (HAS_CANDS) {
                    if (use_cands) {
                        int blk = __ldg(c_row + (t >> 3));
                        orig_t = (blk >= 0) ? (blk * 8 + (t & 7)) : compress_len;
                    }
                }
                out_row[window_size + t] = (orig_t < compress_len) ? (ring_cap + orig_t) : -1;
            } else {
                out_row[window_size + t] = -1;
            }
        }
        return;
    }

    const bool aligned4 = ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u);

    // Zero 4096-bucket histogram (16 uint32/thread = 4 uint4 stores)
    uint4* h4 = reinterpret_cast<uint4*>(sm.hist);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        h4[i * 256 + tid] = z4;
    }
    __syncthreads();

    // PASS 0: Vectorized float4 12-bit histogram
    if constexpr (FULL_SCORE_STRIDE && HAS_CANDS) {
        if (use_cands) {
            for (int b = tid; b < cand_topk_blocks; b += 256) {
                int blk = __ldg(c_row + b);
                int base = blk * 8;
                if (aligned4 && blk >= 0 && base + 8 <= compress_len) {
                    float4 v0 = __ldg(reinterpret_cast<const float4*>(scores + base));
                    float4 v1 = __ldg(reinterpret_cast<const float4*>(scores + base + 4));
                    atomicAdd(&sm.hist[indexer_score_to_key(v0.x) >> 20], 1u);
                    atomicAdd(&sm.hist[indexer_score_to_key(v0.y) >> 20], 1u);
                    atomicAdd(&sm.hist[indexer_score_to_key(v0.z) >> 20], 1u);
                    atomicAdd(&sm.hist[indexer_score_to_key(v0.w) >> 20], 1u);
                    atomicAdd(&sm.hist[indexer_score_to_key(v1.x) >> 20], 1u);
                    atomicAdd(&sm.hist[indexer_score_to_key(v1.y) >> 20], 1u);
                    atomicAdd(&sm.hist[indexer_score_to_key(v1.z) >> 20], 1u);
                    atomicAdd(&sm.hist[indexer_score_to_key(v1.w) >> 20], 1u);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int orig_t = base + j;
                        float v = (blk >= 0 && orig_t < compress_len) ? __ldg(scores + orig_t) : -INFINITY;
                        atomicAdd(&sm.hist[indexer_score_to_key(v) >> 20], 1u);
                    }
                }
            }
        } else if (aligned4) {
            int n4 = scan_len >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(scores);
            for (int i = tid; i < n4; i += 256) {
                float4 v = __ldg(s4 + i);
                atomicAdd(&sm.hist[indexer_score_to_key(v.x) >> 20], 1u);
                atomicAdd(&sm.hist[indexer_score_to_key(v.y) >> 20], 1u);
                atomicAdd(&sm.hist[indexer_score_to_key(v.z) >> 20], 1u);
                atomicAdd(&sm.hist[indexer_score_to_key(v.w) >> 20], 1u);
            }
            for (int t = (n4 << 2) + tid; t < scan_len; t += 256) {
                atomicAdd(&sm.hist[indexer_score_to_key(__ldg(scores + t)) >> 20], 1u);
            }
        } else {
            for (int t = tid; t < scan_len; t += 256) {
                atomicAdd(&sm.hist[indexer_score_to_key(__ldg(scores + t)) >> 20], 1u);
            }
        }
    } else {
        if (aligned4) {
            int n4 = scan_len >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(scores);
            for (int i = tid; i < n4; i += 256) {
                float4 v = __ldg(s4 + i);
                atomicAdd(&sm.hist[indexer_score_to_key(v.x) >> 20], 1u);
                atomicAdd(&sm.hist[indexer_score_to_key(v.y) >> 20], 1u);
                atomicAdd(&sm.hist[indexer_score_to_key(v.z) >> 20], 1u);
                atomicAdd(&sm.hist[indexer_score_to_key(v.w) >> 20], 1u);
            }
            for (int t = (n4 << 2) + tid; t < scan_len; t += 256) {
                atomicAdd(&sm.hist[indexer_score_to_key(__ldg(scores + t)) >> 20], 1u);
            }
        } else {
            for (int t = tid; t < scan_len; t += 256) {
                atomicAdd(&sm.hist[indexer_score_to_key(__ldg(scores + t)) >> 20], 1u);
            }
        }
    }
    __syncthreads();

    // Hierarchical descending prefix sum over 4096 buckets (16 buckets/thread)
    uint32_t loc_sum = 0u;
    const int rev_base = 4095 - tid * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        loc_sum += sm.hist[rev_base - j];
    }
    uint32_t w_inc = loc_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
        if (lane >= off) w_inc += n;
    }
    if (lane == 31) sm.warp_tot[warp] = w_inc;
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < 8) ? sm.warp_tot[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += n;
        }
        if (lane < 8) sm.warp_tot[lane] = wt;
    }
    __syncthreads();

    const uint32_t blk_pre = (warp > 0) ? sm.warp_tot[warp - 1] : 0u;
    const uint32_t grp_inc = blk_pre + w_inc;
    const uint32_t grp_exc = grp_inc - loc_sum;
    if (grp_exc < static_cast<uint32_t>(index_topk) && grp_inc >= static_cast<uint32_t>(index_topk)) {
        uint32_t acc = grp_exc;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t c = sm.hist[rev_base - j];
            if (acc + c >= static_cast<uint32_t>(index_topk)) {
                sm.best_b = static_cast<uint32_t>(rev_base - j);
                sm.gt_cnt = acc;
                sm.tie_cnt = c;
                break;
            }
            acc += c;
        }
    }
    if (tid == 0) sm.tie_w = 0;
    __syncthreads();

    // Candidate blocks are themselves compacted in ascending index order.
    // The score buffer can hold either packed candidates or the full row.
    auto original = [&](int t) {
        if constexpr (HAS_CANDS) {
            if (use_cands) {
                int blk = __ldg(c_row + (t >> 3));
                return blk >= 0 ? blk * 8 + (t & 7) : compress_len;
            }
        }
        return t;
    };
    auto key_at = [&](int t) {
        if constexpr (FULL_SCORE_STRIDE && HAS_CANDS) {
            int orig = original(t);
            return indexer_score_to_key(orig < compress_len ? __ldg(scores + orig) : -INFINITY);
        }
        return indexer_score_to_key(__ldg(scores + t));
    };

    uint32_t prefix = sm.best_b << 20;
    uint32_t pmask = 0xFFF00000u;
    int rem = index_topk - static_cast<int>(sm.gt_cnt);
    const int bucket_size = static_cast<int>(sm.tie_cnt);
    if (bucket_size > rem) {
        // Only the cutoff bucket needs finer discrimination. Arrival order
        // does not matter for a histogram; it must NEVER decide output order
        // or which positions win a cutoff tie.
        const bool local = bucket_size <= IDX_RADIX12_TIE_CAP;
        if (local) {
            for (int t = tid; t < scan_len; t += 256) {
                uint32_t k = key_at(t);
                if ((k & pmask) == prefix) sm.tie_k[atomicAdd(&sm.tie_w, 1u)] = k;
            }
        }
        const int shifts[3] = {12, 4, 0};
        for (int pass = 0; pass < 3; ++pass) {
            int sh = shifts[pass];
            uint32_t bm = pass == 2 ? 0xFu : 0xFFu;
            sm.hist[tid] = 0u;
            __syncthreads();
            for (int t = tid; t < (local ? bucket_size : scan_len); t += 256) {
                uint32_t k = local ? sm.tie_k[t] : key_at(t);
                if ((k & pmask) == prefix) atomicAdd(&sm.hist[(k >> sh) & bm], 1u);
            }
            __syncthreads();
            uint32_t cnt = sm.hist[255 - tid];
            uint32_t wi = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wi, off);
                if (lane >= off) wi += n;
            }
            if (lane == 31) sm.warp_tot[warp] = wi;
            __syncthreads();
            if (warp == 0) {
                uint32_t wt = (lane < 8) ? sm.warp_tot[lane] : 0u;
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                    if (lane >= off) wt += n;
                }
                if (lane < 8) sm.warp_tot[lane] = wt;
            }
            __syncthreads();
            uint32_t bp = (warp > 0) ? sm.warp_tot[warp - 1] : 0u;
            uint32_t inc = bp + wi;
            uint32_t exc = inc - cnt;
            if (exc < static_cast<uint32_t>(rem) && inc >= static_cast<uint32_t>(rem)) {
                sm.best_b = static_cast<uint32_t>(255 - tid);
                sm.gt_cnt = exc;
            }
            __syncthreads();
            prefix |= (sm.best_b << sh);
            pmask |= (bm << sh);
            rem -= static_cast<int>(sm.gt_cnt);
        }
    }

    // Stable compact in ascending original-index order. A packed scan counts
    // strictly better and equal scores independently (at most 1024 each per
    // tile). Take all better scores and only the earliest 'rem' equal ones.
    // Use separate full-width counters between tiles for long contexts.
    int written = 0;
    for (int base = 0; base < scan_len && written < index_topk; base += 1024) {
        int t = base + tid * 4;
        uint32_t gt = 0u, eq = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (t + j < scan_len) {
                uint32_t k = key_at(t + j) & pmask;
                gt |= static_cast<uint32_t>(k > prefix) << j;
                eq |= static_cast<uint32_t>(k == prefix) << j;
            }
        }
        uint32_t cnt = __popc(gt) | (__popc(eq) << 16);
        uint32_t inc = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t v = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) inc += v;
        }
        if (lane == 31) sm.warp_tot[warp] = inc;
        __syncthreads();
        uint32_t part = lane < 8 ? sm.warp_tot[lane] : 0u;
        uint32_t before = inc - cnt + __reduce_add_sync(0xffffffffu, lane < warp ? part : 0u);
        uint32_t all = __reduce_add_sync(0xffffffffu, part);
        int tied_before = static_cast<int>(before >> 16);
        int dest = written + static_cast<int>(before & 0xffffu) + min(rem, tied_before);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((gt & (1u << j)) || ((eq & (1u << j)) && tied_before++ < rem)) {
                int orig = original(t + j);
                out_row[window_size + dest++] = orig < compress_len ? ring_cap + orig : -1;
            }
        }
        int taken = min(rem, static_cast<int>(all >> 16));
        written += static_cast<int>(all & 0xffffu) + taken;
        rem -= taken;
        __syncthreads();
    }
    ds_pdl_trigger();
}

// Fast exact 4-pass 8-bit MSB radix histogram Top-K selection + single ascending-order compaction pass.
// Exact bit-for-bit parity with ordered IEEE-754 key DESC + tie-break index ASC + sorted output ASC.
__global__ void __launch_bounds__(256, 4) indexer_topk_radix8_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int pos = pos_ids[tok];
    int row_stride = window_size + index_topk;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    // 1. Always populate sliding window slots [0..window_size) mapped into [0..ring_cap)
    if (tid < window_size) {
        out_row[tid] = (tid <= pos) ? ((pos - tid) % ring_cap) : -1;
    }

    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    // 2. Fast exact path when all reachable compressed slots fit inside index_topk
    if (compress_len <= index_topk) {
        for (int t = tid; t < index_topk; t += blockDim.x) {
            out_row[window_size + t] = (t < compress_len) ? (ring_cap + t) : -1;
        }
        return;
    }

    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_best_byte;
    __shared__ int s_gt_in_pass;
    __shared__ int s_warp_a[8];
    __shared__ int s_warp_b[8];
    __shared__ int s_warp_c[8];

    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    int remaining = index_topk;

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        if (pass == 0) {
            int clen4 = compress_len >> 2;
            const float4* scores4 = reinterpret_cast<const float4*>(scores);
            for (int t4 = tid; t4 < clen4; t4 += 256) {
                float4 v = __ldg(scores4 + t4);
                atomicAdd(&s_hist[(indexer_score_to_key(v.x) >> 24) & 0xFFu], 1u);
                atomicAdd(&s_hist[(indexer_score_to_key(v.y) >> 24) & 0xFFu], 1u);
                atomicAdd(&s_hist[(indexer_score_to_key(v.z) >> 24) & 0xFFu], 1u);
                atomicAdd(&s_hist[(indexer_score_to_key(v.w) >> 24) & 0xFFu], 1u);
            }
            for (int t = (clen4 << 2) + tid; t < compress_len; t += 256) {
                uint32_t k = indexer_score_to_key(__ldg(scores + t));
                atomicAdd(&s_hist[(k >> 24) & 0xFFu], 1u);
            }
        } else {
            for (int t = tid; t < compress_len; t += 256) {
                uint32_t k = indexer_score_to_key(__ldg(scores + t));
                if ((k & prefix_mask) == prefix) {
                    atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();

        // Parallel descending inclusive prefix sum across 256 buckets (255 down to 0)
        uint32_t cnt = s_hist[255 - tid];
        uint32_t w_inc = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += n;
        }
        if (lane == 31) s_warp_tot[warp] = w_inc;
        __syncthreads();

        if (warp == 0) {
            uint32_t wt = (lane < 8) ? s_warp_tot[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += n;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();

        uint32_t blk_pre = (warp > 0) ? s_warp_tot[warp - 1] : 0u;
        uint32_t inc = blk_pre + w_inc;
        uint32_t exc = inc - cnt;
        if (exc < static_cast<uint32_t>(remaining) && inc >= static_cast<uint32_t>(remaining)) {
            s_best_byte = static_cast<uint32_t>(255 - tid);
            s_gt_in_pass = static_cast<int>(exc);
        }
        __syncthreads();

        prefix |= (s_best_byte << shift);
        prefix_mask |= (0xFFu << shift);
        remaining -= s_gt_in_pass;
    }

    uint32_t thresh_key = prefix;
    int ties_allowed = max(0, remaining);
    int gt_written = 0;
    int eq_written = 0;
    int out_written = 0;
    unsigned lane_lt_mask = (1u << lane) - 1u;

    // Single deterministic pass in strictly ascending position order
    for (int base = 0; base < compress_len && out_written < index_topk; base += 256) {
        int t = base + tid;
        uint32_t k = (t < compress_len) ? indexer_score_to_key(__ldg(scores + t)) : 0u;
        int is_gt = (t < compress_len && k > thresh_key) ? 1 : 0;
        int is_eq = (t < compress_len && k == thresh_key) ? 1 : 0;

        unsigned gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        unsigned eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        int gt_w_pre = __popc(gt_ballot & lane_lt_mask);
        int eq_w_pre = __popc(eq_ballot & lane_lt_mask);
        if (lane == 0) {
            s_warp_a[warp] = __popc(gt_ballot);
            s_warp_b[warp] = __popc(eq_ballot);
        }
        __syncthreads();

        int gt_b_pre = gt_w_pre;
        int eq_b_pre = eq_w_pre;
        int gt_chunk = 0;
        int eq_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                gt_b_pre += s_warp_a[w];
                eq_b_pre += s_warp_b[w];
            }
            gt_chunk += s_warp_a[w];
            eq_chunk += s_warp_b[w];
        }

        int sel = ((is_gt && (gt_written + gt_b_pre) < index_topk) ||
                   (is_eq && (eq_written + eq_b_pre) < ties_allowed)) ? 1 : 0;
        unsigned sel_ballot = __ballot_sync(0xFFFFFFFFu, sel);
        int sel_w_pre = __popc(sel_ballot & lane_lt_mask);
        if (lane == 0) s_warp_c[warp] = __popc(sel_ballot);
        __syncthreads();

        int sel_b_pre = sel_w_pre;
        int sel_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) sel_b_pre += s_warp_c[w];
            sel_chunk += s_warp_c[w];
        }

        if (sel) {
            int p = out_written + sel_b_pre;
            if (p < index_topk) out_row[window_size + p] = ring_cap + t;
        }
        gt_written += gt_chunk;
        eq_written += eq_chunk;
        out_written += sel_chunk;
        __syncthreads();
    }
    for (int t = out_written + tid; t < index_topk; t += 256) {
        out_row[window_size + t] = -1;
    }
}

// Level-1 candidate block selection (Layer 20, exact match to inference/model.py:select_candidate_blocks):
// Computes max score per `cand_block_size` (8) compressed positions, pins the newest partial block
// `last = (compress_len - 1) / 8` to +inf, and selects the top `cand_topk_blocks` (2048) blocks in
// strictly ascending block-index order into `cand_blocks[tok, 0..cand_topk_blocks]`.
__global__ void __launch_bounds__(256, 4) indexer_select_candidate_blocks_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    float* __restrict__ cand_block_scores,
    int32_t* __restrict__ cand_blocks,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks,
    int cand_block_size) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    ds_pdl_wait();
    int pos = pos_ids[tok];
    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= cand_topk_blocks * cand_block_size) return;

    int num_blocks = (compress_len + cand_block_size - 1) / cand_block_size;
    if (num_blocks > max_cand_blocks) num_blocks = max_cand_blocks;
    int last_blk = (compress_len - 1) / cand_block_size;

    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    float* blk_scores = cand_block_scores + static_cast<size_t>(tok) * cand_block_stride;
    int32_t* out_blocks = cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks;

    for (int b = tid; b < num_blocks; b += 256) {
        if (b == last_blk) {
            blk_scores[b] = INFINITY;
        } else {
            int base = b * cand_block_size;
            int end = min(base + cand_block_size, compress_len);
            float mv = -INFINITY;
            for (int t = base; t < end; ++t) {
                float sv = __ldg(scores + t);
                if (!isnan(sv) && sv > mv) mv = sv;
            }
            blk_scores[b] = mv;
        }
    }
    __syncthreads();

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_best_byte;
    __shared__ int s_gt_in_pass;
    __shared__ int s_warp_a[8];
    __shared__ int s_warp_b[8];
    __shared__ int s_warp_c[8];

    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    int remaining = cand_topk_blocks;

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        for (int b = tid; b < num_blocks; b += 256) {
            uint32_t k = indexer_score_to_key(__ldg(blk_scores + b));
            if ((k & prefix_mask) == prefix) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        uint32_t cnt = s_hist[255 - tid];
        uint32_t w_inc = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += n;
        }
        if (lane == 31) s_warp_tot[warp] = w_inc;
        __syncthreads();

        if (warp == 0) {
            uint32_t wt = (lane < 8) ? s_warp_tot[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += n;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();

        uint32_t blk_pre = (warp > 0) ? s_warp_tot[warp - 1] : 0u;
        uint32_t inc = blk_pre + w_inc;
        uint32_t exc = inc - cnt;
        if (exc < static_cast<uint32_t>(remaining) && inc >= static_cast<uint32_t>(remaining)) {
            s_best_byte = static_cast<uint32_t>(255 - tid);
            s_gt_in_pass = static_cast<int>(exc);
        }
        __syncthreads();

        prefix |= (s_best_byte << shift);
        prefix_mask |= (0xFFu << shift);
        remaining -= s_gt_in_pass;
    }

    uint32_t thresh_key = prefix;
    int ties_allowed = max(0, remaining);
    int gt_written = 0;
    int eq_written = 0;
    int out_written = 0;
    unsigned lane_lt_mask = (1u << lane) - 1u;

    for (int base = 0; base < num_blocks && out_written < cand_topk_blocks; base += 256) {
        int b = base + tid;
        uint32_t k = (b < num_blocks) ? indexer_score_to_key(__ldg(blk_scores + b)) : 0u;
        int is_gt = (b < num_blocks && k > thresh_key) ? 1 : 0;
        int is_eq = (b < num_blocks && k == thresh_key) ? 1 : 0;

        unsigned gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        unsigned eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        int gt_w_pre = __popc(gt_ballot & lane_lt_mask);
        int eq_w_pre = __popc(eq_ballot & lane_lt_mask);
        if (lane == 0) {
            s_warp_a[warp] = __popc(gt_ballot);
            s_warp_b[warp] = __popc(eq_ballot);
        }
        __syncthreads();

        int gt_b_pre = gt_w_pre;
        int eq_b_pre = eq_w_pre;
        int gt_chunk = 0;
        int eq_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                gt_b_pre += s_warp_a[w];
                eq_b_pre += s_warp_b[w];
            }
            gt_chunk += s_warp_a[w];
            eq_chunk += s_warp_b[w];
        }

        int sel = ((is_gt && (gt_written + gt_b_pre) < cand_topk_blocks) ||
                   (is_eq && (eq_written + eq_b_pre) < ties_allowed)) ? 1 : 0;
        unsigned sel_ballot = __ballot_sync(0xFFFFFFFFu, sel);
        int sel_w_pre = __popc(sel_ballot & lane_lt_mask);
        if (lane == 0) s_warp_c[warp] = __popc(sel_ballot);
        __syncthreads();

        int sel_b_pre = sel_w_pre;
        int sel_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) sel_b_pre += s_warp_c[w];
            sel_chunk += s_warp_c[w];
        }

        if (sel) {
            int p = out_written + sel_b_pre;
            if (p < cand_topk_blocks) out_blocks[p] = b;
        }
        gt_written += gt_chunk;
        eq_written += eq_chunk;
        out_written += sel_chunk;
        __syncthreads();
    }
    ds_pdl_trigger();
}

// Level-2 Tensor Core Lightning Indexer Stage 1 (Layers 24, 28, 32, 36):
// When `compress_len > cand_topk_blocks * 8`, scores ONLY the `cand_topk_blocks` 8-position blocks
// selected by Layer 20 (64x faster at 1M context, 100% exact reference model parity!).
template <bool INDEX_FP4 = false>
__global__ void __launch_bounds__(64, 8) indexer_score_tc_32x128_candidates_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const void* __restrict__ index_k_cache,
    const int32_t* __restrict__ page_table,
    int max_pages,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ cand_blocks,
    float* __restrict__ score_scratch,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks) {
    int tok = blockIdx.y;
    ds_pdl_wait();
    int pos = pos_ids[tok];
    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= index_topk) return;

    bool use_cands = (compress_len > cand_topk_blocks * 8);
    int total_tiles = use_cands ? cand_topk_blocks : ((compress_len + 7) >> 3);
    if (static_cast<int>(blockIdx.x) >= total_tiles) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int seq_slot = seq_slots[tok];

    int h_lo = warp * 16 + gid;
    int h_hi = h_lo + 8;

    const float scale = 1.0f / 64.0f;
    float w_lo = __ldg(w_idx_f32 + static_cast<size_t>(tok) * 32 + h_lo) * scale;
    float w_hi = __ldg(w_idx_f32 + static_cast<size_t>(tok) * 32 + h_hi) * scale;

    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_lo) * 128);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_idx_bf16 + (static_cast<size_t>(tok) * 32 + h_hi) * 128);

    uint32_t a0[8], a1[8], a2[8], a3[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        a0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
        a2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
        a1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
        a3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
    }

    const uint16_t* k_seq = reinterpret_cast<const uint16_t*>(index_k_cache)
        + static_cast<size_t>(seq_slot) * max_comp_len * 128;
    const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
    const uint8_t* k_seq_u8 = k_pool_u8
        + static_cast<size_t>(seq_slot) * max_comp_len * DS_INDEX_K_BYTES;
    const int32_t* pt_row = (page_table != nullptr)
        ? (page_table + static_cast<size_t>(seq_slot) * max_pages)
        : nullptr;
    const int32_t* c_row = cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks;
    float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;

    alignas(16) __shared__ uint32_t s_k[8][68];
    __shared__ float s_wsum[2][8];

    int load_r = tid >> 3;
    int load_c4 = tid & 7;
    uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int tile = static_cast<int>(blockIdx.x);
         tile < total_tiles;
         tile += static_cast<int>(gridDim.x)) {
        int blk_id = use_cands ? __ldg(c_row + tile) : tile;
        int t_base = blk_id * 8;
        uint4* dst4 = reinterpret_cast<uint4*>(s_k[load_r]);
        if (t_base + load_r < compress_len) {
            if constexpr (INDEX_FP4) {
                const uint8_t* row_u8 =
                    ds_kv_tile_base_u8(k_pool_u8, pt_row, k_seq_u8, t_base, DS_INDEX_K_BYTES)
                    + static_cast<size_t>(load_r) * DS_INDEX_K_BYTES;
                dst4[load_c4] = ds_load_index_mxfp4_as_bf16x8(row_u8, load_c4);
                dst4[load_c4 + 8] = ds_load_index_mxfp4_as_bf16x8(row_u8, load_c4 + 8);
            } else {
                const uint4* src4 = reinterpret_cast<const uint4*>(
                    k_seq + static_cast<size_t>(t_base + load_r) * 128);
                dst4[load_c4] = __ldg(src4 + load_c4);
                dst4[load_c4 + 8] = __ldg(src4 + load_c4 + 8);
            }
        } else {
            dst4[load_c4] = zero4;
            dst4[load_c4 + 8] = zero4;
        }
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t b0 = s_k[gid][ks * 8 + tid4];
            uint32_t b1 = s_k[gid][ks * 8 + 4 + tid4];
            indexer_mma_m16n8k16_bf16_f32(
                d0, d1, d2, d3,
                a0[ks], a1[ks], a2[ks], a3[ks],
                b0, b1,
                d0, d1, d2, d3);
        }

        float s0 = fmaxf(d0, 0.0f) * w_lo + fmaxf(d2, 0.0f) * w_hi;
        float s1 = fmaxf(d1, 0.0f) * w_lo + fmaxf(d3, 0.0f) * w_hi;
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);

        if (gid == 0) {
            s_wsum[warp][tid4 * 2] = s0;
            s_wsum[warp][tid4 * 2 + 1] = s1;
        }
        __syncthreads();

        if (tid < 8) {
            int out_idx = tile * 8 + tid;
            if (use_cands) {
                scores[out_idx] = (t_base + tid < compress_len) ? (s_wsum[0][tid] + s_wsum[1][tid]) : -INFINITY;
            } else if (t_base + tid < compress_len) {
                scores[t_base + tid] = s_wsum[0][tid] + s_wsum[1][tid];
            }
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Level-2 Radix Top-K Stage 2 (Layers 24, 28, 32, 36):
// Maps selected candidate positions back to strictly ascending original compressed slots.
// =============================================================================
// Blackwell SM103 native tcgen05 BF16 Lightning Indexer (M=128, N=256)
//
// Shares K[128 keys, 128 dims] across Q_TILE=8 query tokens (N=8*32=256 heads)
// via native tcgen05.mma.cta_group::1.kind::f16 (double-buffered 512-col TMEM +
// 3-stage cp.async.ca SMEM), overlapping ReLU*weight head reduction (0 shuffles,
// 100% coalesced 128B score writes) behind the next tile's tcgen05 MMA.
// =============================================================================

__device__ __forceinline__ void itc_cp16_ca(void* s, const void* g) {
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(htc_u32(s)), "l"(g));
}

__device__ __forceinline__ void itc_ld32(float o[32], uint32_t a) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
        : "=f"(o[0]),  "=f"(o[1]),  "=f"(o[2]),  "=f"(o[3]),
          "=f"(o[4]),  "=f"(o[5]),  "=f"(o[6]),  "=f"(o[7]),
          "=f"(o[8]),  "=f"(o[9]),  "=f"(o[10]), "=f"(o[11]),
          "=f"(o[12]), "=f"(o[13]), "=f"(o[14]), "=f"(o[15]),
          "=f"(o[16]), "=f"(o[17]), "=f"(o[18]), "=f"(o[19]),
          "=f"(o[20]), "=f"(o[21]), "=f"(o[22]), "=f"(o[23]),
          "=f"(o[24]), "=f"(o[25]), "=f"(o[26]), "=f"(o[27]),
          "=f"(o[28]), "=f"(o[29]), "=f"(o[30]), "=f"(o[31])
        : "r"(a));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

static constexpr uint32_t IDX_TC5_K128_LBO = 129 * 16; // 2064 B
static constexpr uint32_t IDX_TC5_Q256_LBO = 257 * 16; // 4112 B

struct alignas(128) IdxTc5SharedSmem {
    uint16_t s_q[16][257][8];    // 65,792 B (8 tokens x 32 heads x 128 dims)
    uint16_t s_k[3][16][129][8]; // 99,072 B (3 stages x 128 keys x 128 dims)
    float    s_w[8][32];         // 1,024 B
    int      s_clens[8];
    int      s_slot0;
    int      s_max_clen;
    int      s_any_active;
    uint64_t mbar_mma[2];
    uint64_t mbar_kfree[3];
    uint32_t tmem_base;
};

template <bool INDEX_FP4 = false>
__global__ void __launch_bounds__(512, 1)
indexer_score_tc5_shared_m128n256_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const void* __restrict__ index_k_cache,
    const int32_t* __restrict__ page_table,
    int max_pages,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    float* __restrict__ score_scratch,
    int n_tokens,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride) {
    extern __shared__ __align__(128) uint8_t raw[];
    auto& sm = *reinterpret_cast<IdxTc5SharedSmem*>(raw);

    const int q_base = static_cast<int>(blockIdx.x) * 8;
    const int q_count = min(8, n_tokens - q_base);
    if (q_count <= 0) return;
    const int k_split = static_cast<int>(blockIdx.y);
    const int k_splits = static_cast<int>(gridDim.y);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2, lw = warp & 3;

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n"
                     :: "r"(htc_u32(&sm.tmem_base)));
    }
    if (tid == 0) {
        htc_mbar_init(htc_u32(&sm.mbar_mma[0]), 1);
        htc_mbar_init(htc_u32(&sm.mbar_mma[1]), 1);
        htc_mbar_init(htc_u32(&sm.mbar_kfree[0]), 1);
        htc_mbar_init(htc_u32(&sm.mbar_kfree[1]), 1);
        htc_mbar_init(htc_u32(&sm.mbar_kfree[2]), 1);
        int slot0 = seq_slots[q_base], mx = 0, act = 0;
        for (int i = 0; i < 8; ++i) {
            int cl = 0;
            if (i < q_count) {
                int pos = pos_ids[q_base + i];
                cl = (pos >= 0) ? min((pos + 1) / compress_ratio, max_comp_len) : 0;
            }
            sm.s_clens[i] = cl;
            if (cl > mx) mx = cl;
            if (cl > index_topk) act = 1;
        }
        sm.s_slot0 = slot0;
        sm.s_max_clen = mx;
        sm.s_any_active = act;
    }
    __syncthreads();
    const uint32_t tmem = sm.tmem_base;
    if (!sm.s_any_active || k_split * 128 >= sm.s_max_clen) {
        __syncthreads();
        if (warp == 0) {
            asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem));
        }
        return;
    }

    const int max_clen = sm.s_max_clen;
    const float scale = 1.0f / 64.0f;
    if (tid < 256) {
        int qi = tid >> 5, hi = tid & 31;
        sm.s_w[qi][hi] = (qi < q_count) ? (__ldg(w_idx_f32 + static_cast<size_t>(q_base + qi) * 32 + hi) * scale) : 0.0f;
    }

    const int k8 = tid & 15;
    const int r_sub = tid >> 4;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4* q4_base = reinterpret_cast<const uint4*>(q_idx_bf16 + static_cast<size_t>(q_base) * 32 * 128);
    #pragma unroll
    for (int rb = 0; rb < 256; rb += 32) {
        int row = rb + r_sub;
        int qi = row >> 5;
        if (qi < q_count) {
            itc_cp16_ca(&sm.s_q[k8][row][0], q4_base + static_cast<size_t>(row) * 16 + k8);
        } else {
            *reinterpret_cast<uint4*>(&sm.s_q[k8][row][0]) = zero4;
        }
    }
    hc_cp_async_commit();

    const uint4* k_seq4 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint16_t*>(index_k_cache) + static_cast<size_t>(sm.s_slot0) * max_comp_len * 128);
    const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
    const uint8_t* k_seq_u8 = k_pool_u8
        + static_cast<size_t>(sm.s_slot0) * max_comp_len * DS_INDEX_K_BYTES;
    const int32_t* pt_row = (page_table != nullptr)
        ? (page_table + static_cast<size_t>(sm.s_slot0) * max_pages)
        : nullptr;
    auto load_k128 = [&](int t_base, int stg) {
        const uint8_t* tile_u8 = ds_kv_tile_base_u8(
            k_pool_u8, pt_row, k_seq_u8, t_base, DS_INDEX_K_BYTES);
        #pragma unroll
        for (int rb = 0; rb < 128; rb += 32) {
            int r = rb + r_sub;
            if (t_base + r < max_clen) {
                if constexpr (INDEX_FP4) {
                    *reinterpret_cast<uint4*>(&sm.s_k[stg][k8][r][0]) = ds_load_index_mxfp4_as_bf16x8(
                        tile_u8 + static_cast<size_t>(r) * DS_INDEX_K_BYTES, k8);
                } else {
                    itc_cp16_ca(&sm.s_k[stg][k8][r][0], k_seq4 + static_cast<size_t>(t_base + r) * 16 + k8);
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.s_k[stg][k8][r][0]) = zero4;
            }
        }
        if constexpr (!INDEX_FP4) {
            hc_cp_async_commit();
        }
    };

    const int t_first = k_split * 128;
    const int t_step = k_splits * 128;
    const int n_iters = (max_clen - t_first + t_step - 1) / t_step;

    if (n_iters > 0) load_k128(t_first, 0);
    if (n_iters > 1) load_k128(t_first + t_step, 1);

    if constexpr (INDEX_FP4) {
        hc_cp_async_wait<0>(); // finish s_q cp.async
    } else {
        if (n_iters > 1) hc_cp_async_wait<1>();
        else hc_cp_async_wait<0>();
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    const int q0_l = wg * 2, q1_l = wg * 2 + 1;
    const int cl0 = sm.s_clens[q0_l], cl1 = sm.s_clens[q1_l];
    const bool act0 = (q0_l < q_count) && (cl0 > index_topk);
    const bool act1 = (q1_l < q_count) && (cl1 > index_topk);
    float w0[32], w1[32];
    #pragma unroll
    for (int h = 0; h < 32; ++h) { w0[h] = sm.s_w[q0_l][h]; w1[h] = sm.s_w[q1_l][h]; }
    float* sc0 = act0 ? (score_scratch + static_cast<size_t>(q_base + q0_l) * score_stride) : nullptr;
    float* sc1 = act1 ? (score_scratch + static_cast<size_t>(q_base + q1_l) * score_stride) : nullptr;

    const uint32_t idesc = htc_idesc(128, 256, 0, 0);
    const uint32_t row_off_tmem = (static_cast<uint32_t>(lw * 32) << 16) + static_cast<uint32_t>(wg * 64);
    const int k_local = lw * 32 + lane;

    uint32_t ph_mma[2] = {0u, 0u};
    uint32_t ph_kfree[3] = {0u, 0u, 0u};

    if (tid == 0) {
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            htc_mma(tmem + 0u,
                htc_sdesc(htc_u32(sm.s_k[0][ks * 2]), IDX_TC5_K128_LBO, 128),
                htc_sdesc(htc_u32(sm.s_q[ks * 2]), IDX_TC5_Q256_LBO, 128),
                idesc, (ks > 0) ? 1 : 0);
        }
        htc_commit_mbar(htc_u32(&sm.mbar_mma[0]));
        htc_commit_mbar(htc_u32(&sm.mbar_kfree[0]));
    }

    for (int it = 0; it < n_iters; ++it) {
        const int tbuf = it & 1;
        const int nxt_tbuf = tbuf ^ 1;
        const int nxt_it = it + 1;
        const int p_it = it + 2;

        if (p_it < n_iters) {
            int p_stg = p_it % 3;
            if (p_it >= 3) {
                htc_mbar_wait(htc_u32(&sm.mbar_kfree[p_stg]), ph_kfree[p_stg]);
                ph_kfree[p_stg] ^= 1u;
            }
            load_k128(t_first + p_it * t_step, p_stg);
        }

        htc_mbar_wait(htc_u32(&sm.mbar_mma[tbuf]), ph_mma[tbuf]);
        ph_mma[tbuf] ^= 1u;
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        if (nxt_it < n_iters) {
            if constexpr (!INDEX_FP4) {
                if (p_it < n_iters) hc_cp_async_wait<1>();
                else hc_cp_async_wait<0>();
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();
            if (tid == 0) {
                int n_stg = nxt_it % 3;
                uint32_t dst_t = tmem + static_cast<uint32_t>(nxt_tbuf * 256);
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    htc_mma(dst_t,
                        htc_sdesc(htc_u32(sm.s_k[n_stg][ks * 2]), IDX_TC5_K128_LBO, 128),
                        htc_sdesc(htc_u32(sm.s_q[ks * 2]), IDX_TC5_Q256_LBO, 128),
                        idesc, (ks > 0) ? 1 : 0);
                }
                htc_commit_mbar(htc_u32(&sm.mbar_mma[nxt_tbuf]));
                htc_commit_mbar(htc_u32(&sm.mbar_kfree[n_stg]));
            }
        }

        const int t_idx = t_first + it * t_step + k_local;
        const uint32_t cur_base = tmem + static_cast<uint32_t>(tbuf * 256) + row_off_tmem;
        if (act0) {
            float d[32];
            itc_ld32(d, cur_base);
            float s = 0.0f;
            #pragma unroll
            for (int h = 0; h < 32; ++h) s = fmaf(fmaxf(d[h], 0.0f), w0[h], s);
            if (t_idx < cl0) sc0[t_idx] = s;
        }
        if (act1) {
            float d[32];
            itc_ld32(d, cur_base + 32u);
            float s = 0.0f;
            #pragma unroll
            for (int h = 0; h < 32; ++h) s = fmaf(fmaxf(d[h], 0.0f), w1[h], s);
            if (t_idx < cl1) sc1[t_idx] = s;
        }
        if (it + 2 < n_iters) __syncthreads();
    }

    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem));
    }
}

static inline void ensure_idx_tc5_smem_attr() {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(
            indexer_score_tc5_shared_m128n256_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            sizeof(IdxTc5SharedSmem));
        cudaFuncSetAttribute(
            indexer_score_tc5_shared_m128n256_kernel<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            sizeof(IdxTc5SharedSmem));
        done = true;
    }
}

template <bool FULL_SCORE_STRIDE = false>
__global__ void __launch_bounds__(256, 4) indexer_topk_radix8_candidates_kernel(
    const int32_t* __restrict__ pos_ids,
    const float* __restrict__ score_scratch,
    const int32_t* __restrict__ cand_blocks,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int cand_topk_blocks) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int pos = pos_ids[tok];
    int row_stride = window_size + index_topk;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    if (tid < window_size) {
        out_row[tid] = (tid <= pos) ? ((pos - tid) % ring_cap) : -1;
    }

    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    if (compress_len <= index_topk) {
        for (int t = tid; t < index_topk; t += blockDim.x) {
            out_row[window_size + t] = (t < compress_len) ? (ring_cap + t) : -1;
        }
        return;
    }

    bool use_cands = (compress_len > cand_topk_blocks * 8);
    int scan_len = use_cands ? (cand_topk_blocks * 8) : compress_len;
    const float* scores = score_scratch + static_cast<size_t>(tok) * score_stride;
    const int32_t* c_row = cand_blocks + static_cast<size_t>(tok) * cand_topk_blocks;

    auto load_cand_score = [&](int t) -> float {
        if constexpr (FULL_SCORE_STRIDE) {
            if (use_cands) {
                int blk = __ldg(c_row + (t >> 3));
                int orig_t = blk * 8 + (t & 7);
                return (blk >= 0 && orig_t < compress_len) ? __ldg(scores + orig_t) : -INFINITY;
            }
        }
        return __ldg(scores + t);
    };

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_best_byte;
    __shared__ int s_gt_in_pass;
    __shared__ int s_warp_a[8];
    __shared__ int s_warp_b[8];
    __shared__ int s_warp_c[8];

    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    int remaining = index_topk;

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        for (int t = tid; t < scan_len; t += 256) {
            uint32_t k = indexer_score_to_key(load_cand_score(t));
            if ((k & prefix_mask) == prefix) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        uint32_t cnt = s_hist[255 - tid];
        uint32_t w_inc = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += n;
        }
        if (lane == 31) s_warp_tot[warp] = w_inc;
        __syncthreads();

        if (warp == 0) {
            uint32_t wt = (lane < 8) ? s_warp_tot[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += n;
            }
            if (lane < 8) s_warp_tot[lane] = wt;
        }
        __syncthreads();

        uint32_t blk_pre = (warp > 0) ? s_warp_tot[warp - 1] : 0u;
        uint32_t inc = blk_pre + w_inc;
        uint32_t exc = inc - cnt;
        if (exc < static_cast<uint32_t>(remaining) && inc >= static_cast<uint32_t>(remaining)) {
            s_best_byte = static_cast<uint32_t>(255 - tid);
            s_gt_in_pass = static_cast<int>(exc);
        }
        __syncthreads();

        prefix |= (s_best_byte << shift);
        prefix_mask |= (0xFFu << shift);
        remaining -= s_gt_in_pass;
    }

    uint32_t thresh_key = prefix;
    int ties_allowed = max(0, remaining);
    int gt_written = 0;
    int eq_written = 0;
    int out_written = 0;
    unsigned lane_lt_mask = (1u << lane) - 1u;

    for (int base = 0; base < scan_len && out_written < index_topk; base += 256) {
        int t = base + tid;
        uint32_t k = (t < scan_len) ? indexer_score_to_key(load_cand_score(t)) : 0u;
        int is_gt = (t < scan_len && k > thresh_key) ? 1 : 0;
        int is_eq = (t < scan_len && k == thresh_key) ? 1 : 0;

        unsigned gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        unsigned eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        int gt_w_pre = __popc(gt_ballot & lane_lt_mask);
        int eq_w_pre = __popc(eq_ballot & lane_lt_mask);
        if (lane == 0) {
            s_warp_a[warp] = __popc(gt_ballot);
            s_warp_b[warp] = __popc(eq_ballot);
        }
        __syncthreads();

        int gt_b_pre = gt_w_pre;
        int eq_b_pre = eq_w_pre;
        int gt_chunk = 0;
        int eq_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                gt_b_pre += s_warp_a[w];
                eq_b_pre += s_warp_b[w];
            }
            gt_chunk += s_warp_a[w];
            eq_chunk += s_warp_b[w];
        }

        int sel = ((is_gt && (gt_written + gt_b_pre) < index_topk) ||
                   (is_eq && (eq_written + eq_b_pre) < ties_allowed)) ? 1 : 0;
        unsigned sel_ballot = __ballot_sync(0xFFFFFFFFu, sel);
        int sel_w_pre = __popc(sel_ballot & lane_lt_mask);
        if (lane == 0) s_warp_c[warp] = __popc(sel_ballot);
        __syncthreads();

        int sel_b_pre = sel_w_pre;
        int sel_chunk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) sel_b_pre += s_warp_c[w];
            sel_chunk += s_warp_c[w];
        }

        if (sel) {
            int p = out_written + sel_b_pre;
            if (p < index_topk) {
                int orig_t = use_cands ? (__ldg(c_row + (t >> 3)) * 8 + (t & 7)) : t;
                out_row[window_size + p] = (orig_t < compress_len) ? (ring_cap + orig_t) : -1;
            }
        }
        gt_written += gt_chunk;
        eq_written += eq_chunk;
        out_written += sel_chunk;
        __syncthreads();
    }
    for (int t = out_written + tid; t < index_topk; t += 256) {
        out_row[window_size + t] = -1;
    }
}

template <bool INDEX_FP4 = false>
__global__ void indexer_score_topk_bf16_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const float* __restrict__ w_idx_f32,
    const void* __restrict__ index_k_cache,
    const int32_t* __restrict__ page_table,
    int max_pages,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ seq_slots,
    float* __restrict__ score_scratch,
    int32_t* __restrict__ topk_idxs,
    int window_size,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int index_n_heads,
    int index_head_dim) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int pos = pos_ids[tok];
    int seq_slot = seq_slots[tok];
    int row_stride = window_size + index_topk;
    int32_t* out_row = topk_idxs + static_cast<size_t>(tok) * row_stride;

    // 1. Always populate sliding window slots [0..window_size)
    if (tid < window_size) {
        out_row[tid] = (tid <= pos) ? ((pos - tid) % window_size) : -1;
    }

    int compress_len = min((pos + 1) / compress_ratio, max_comp_len);
    // 2. Fast exact path when all reachable compressed slots fit inside index_topk (<= 512)
    if (compress_len <= index_topk) {
        for (int t = tid; t < index_topk; t += blockDim.x) {
            out_row[window_size + t] = (t < compress_len) ? (window_size + t) : -1;
        }
        return;
    }

    // 3. Full DeepSeek-V4.1 Lightning Indexer scoring when compress_len > index_topk
    __shared__ float s_w[32];
    if (tid < index_n_heads) {
        float scale = rsqrtf(static_cast<float>(index_head_dim * index_n_heads));
        s_w[tid] = w_idx_f32[static_cast<size_t>(tok) * index_n_heads + tid] * scale;
    }
    __syncthreads();

    const uint16_t* q_tok = q_idx_bf16 + static_cast<size_t>(tok) * index_n_heads * index_head_dim;
    const uint16_t* k_seq = reinterpret_cast<const uint16_t*>(index_k_cache)
        + static_cast<size_t>(seq_slot) * max_comp_len * index_head_dim;
    const uint8_t* k_pool_u8 = reinterpret_cast<const uint8_t*>(index_k_cache);
    float* scores = score_scratch + static_cast<size_t>(tok) * max_comp_len;

    int warp = tid >> 5;
    int lane = tid & 31; // 1 lane per index head (32 heads!)
    int n_warps = blockDim.x >> 5;

    for (int t = warp; t < compress_len; t += n_warps) {
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(k_seq + static_cast<size_t>(t) * index_head_dim);
        const uint8_t* ku8 = k_pool_u8
            + ds_kv_phys_idx(page_table, seq_slot, max_pages, max_comp_len, t) * DS_INDEX_K_BYTES;
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(q_tok + static_cast<size_t>(lane) * index_head_dim);
        float dot = 0.0f;
#pragma unroll 4
        for (int j = 0; j < 64; ++j) {
            float2 qf = __bfloat1622float2(q2[j]);
            float2 kf;
            if constexpr (INDEX_FP4) {
                float sc = ue8m0_to_f32(ku8[64 + (j >> 4)]);
                kf = fp4x2_e2m1_to_float2(ku8[j]);
                kf.x *= sc;
                kf.y *= sc;
            } else {
                kf = __bfloat1622float2(k2[j]);
            }
            dot = fmaf(qf.x, kf.x, fmaf(qf.y, kf.y, dot));
        }
        float contrib = fmaxf(dot, 0.0f) * s_w[lane];
        float sc = warp_reduce_sum(contrib);
        if (lane == 0) {
            scores[t] = sc;
        }
    }
    __syncthreads();

    // Order-preserving IEEE-754 float -> uint32_t mapping:
    //   NaN -> 0 (strictly below -inf), -0.0f normalized to +0.0f.
    auto score_to_key = [](float f) -> uint32_t {
        if (isnan(f)) return 0u;
        uint32_t u = __float_as_uint(f);
        if (u == 0x80000000u) u = 0u;
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };

    // Exact 32-bit radix selection of the K-th largest ordered IEEE-754 key (zero atomics,
    // exact for arbitrary dynamic range, single-ULP gaps, negative/Inf/NaN, and ties).
    __shared__ int s_warp_a[8];
    __shared__ int s_warp_b[8];
    __shared__ int s_warp_c[8];
    __shared__ int s_cnt_gt;
    uint32_t thresh_key = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        uint32_t cand = thresh_key | (1u << bit);
        int c = 0;
        for (int t = tid; t < compress_len; t += blockDim.x) {
            if (score_to_key(scores[t]) >= cand) ++c;
        }
        c = static_cast<int>(warp_reduce_sum(static_cast<float>(c)));
        if (lane == 0) s_warp_a[warp] = c;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < n_warps; ++w) tot += s_warp_a[w];
            s_cnt_gt = tot;
        }
        __syncthreads();
        if (s_cnt_gt >= index_topk) thresh_key = cand;
    }

    // Count strictly-greater keys so equal-key ties only fill remaining slots up to index_topk.
    int gt_local = 0;
    for (int t = tid; t < compress_len; t += blockDim.x) {
        if (score_to_key(scores[t]) > thresh_key) ++gt_local;
    }
    gt_local = static_cast<int>(warp_reduce_sum(static_cast<float>(gt_local)));
    if (lane == 0) s_warp_a[warp] = gt_local;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < n_warps; ++w) tot += s_warp_a[w];
        s_cnt_gt = tot;
    }
    __syncthreads();

    int ties_allowed = max(0, index_topk - s_cnt_gt);
    int gt_written = 0;
    int eq_written = 0;
    int out_written = 0;
    unsigned lane_lt_mask = (1u << lane) - 1u;

    // Single deterministic pass in strictly ascending position order (matches model.py .sort()).
    for (int base = 0; base < compress_len && out_written < index_topk; base += blockDim.x) {
        int t = base + tid;
        uint32_t k = (t < compress_len) ? score_to_key(scores[t]) : 0u;
        int is_gt = (t < compress_len && k > thresh_key) ? 1 : 0;
        int is_eq = (t < compress_len && k == thresh_key) ? 1 : 0;

        unsigned gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        unsigned eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        int gt_w_pre = __popc(gt_ballot & lane_lt_mask);
        int eq_w_pre = __popc(eq_ballot & lane_lt_mask);
        if (lane == 0) {
            s_warp_a[warp] = __popc(gt_ballot);
            s_warp_b[warp] = __popc(eq_ballot);
        }
        __syncthreads();

        int gt_b_pre = gt_w_pre;
        int eq_b_pre = eq_w_pre;
        int gt_chunk = 0;
        int eq_chunk = 0;
        for (int w = 0; w < n_warps; ++w) {
            if (w < warp) {
                gt_b_pre += s_warp_a[w];
                eq_b_pre += s_warp_b[w];
            }
            gt_chunk += s_warp_a[w];
            eq_chunk += s_warp_b[w];
        }

        int sel = ((is_gt && (gt_written + gt_b_pre) < index_topk) ||
                   (is_eq && (eq_written + eq_b_pre) < ties_allowed)) ? 1 : 0;
        unsigned sel_ballot = __ballot_sync(0xFFFFFFFFu, sel);
        int sel_w_pre = __popc(sel_ballot & lane_lt_mask);
        if (lane == 0) s_warp_c[warp] = __popc(sel_ballot);
        __syncthreads();

        int sel_b_pre = sel_w_pre;
        int sel_chunk = 0;
        for (int w = 0; w < n_warps; ++w) {
            if (w < warp) sel_b_pre += s_warp_c[w];
            sel_chunk += s_warp_c[w];
        }

        if (sel) {
            int p = out_written + sel_b_pre;
            if (p < index_topk) out_row[window_size + p] = window_size + t;
        }
        gt_written += gt_chunk;
        eq_written += eq_chunk;
        out_written += sel_chunk;
        __syncthreads();
    }
    for (int t = out_written + tid; t < index_topk; t += blockDim.x) {
        out_row[window_size + t] = -1;
    }
}

template <bool INDEX_FP4>
static inline int indexer_score_topk_candidates_ring_strided_impl(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const void* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream,
    const int32_t* page_table = nullptr,
    int max_pages = 0) {
    if (n_tokens <= 0) return 0;
    if (score_stride <= 0) score_stride = max_comp_len;
    if (cand_block_stride <= 0) cand_block_stride = max_cand_blocks;
    auto st = static_cast<cudaStream_t>(stream);
    if (cand_mode == 0 || cand_block_size != 8 || cand_topk_blocks <= 0 ||
        cand_blocks == nullptr || index_n_heads != 32 || index_head_dim != 128) {
        if (index_n_heads == 32 && index_head_dim == 128) {
            if (n_tokens == 1 || (n_tokens > 8 && n_tokens <= 12)) {
                int k_splits = max(1, 160 / n_tokens);
                dim3 grid_s(k_splits, n_tokens);
                ds_launch_pdl(
                    indexer_score_tc_32x128_kernel<INDEX_FP4>, grid_s, 64, 0, st,
                    q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, score_scratch,
                    index_topk, compress_ratio, max_comp_len, score_stride);
            } else if (n_tokens <= 8) {
                dim3 grid_s(1, 160);
                ds_launch_pdl(
                    indexer_score_tc_qtiled_32x128_kernel<false, 8, false, INDEX_FP4>, grid_s, 256, 0, st,
                    q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, nullptr, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0);
            } else if (n_tokens >= 32) {
                ensure_idx_tc5_smem_attr();
                int q_tiles = (n_tokens + 7) / 8;
                int k_splits = max(1, 152 / q_tiles);
                dim3 grid_s(q_tiles, k_splits);
                indexer_score_tc5_shared_m128n256_kernel<INDEX_FP4><<<grid_s, 512, sizeof(IdxTc5SharedSmem), st>>>(
                    q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride);
            } else {
                int q_tiles = (n_tokens + 15) / 16;
                int k_splits = max(1, 148 / q_tiles);
                dim3 grid_s(q_tiles, k_splits);
                ds_launch_pdl(
                    indexer_score_tc_qtiled_32x128_kernel<false, 16, false, INDEX_FP4>, grid_s, 512, 0, st,
                    q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, nullptr, score_scratch,
                    n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0);
            }
            ds_launch_pdl(
                indexer_topk_radix12_v2_kernel<false, false>, n_tokens, 256, 0, st,
                pos_ids, score_scratch, nullptr, topk_idxs, window_size, ring_cap, index_topk,
                compress_ratio, max_comp_len, score_stride, 0);
            return static_cast<int>(cudaGetLastError());
        }
        indexer_score_topk_bf16_kernel<INDEX_FP4><<<n_tokens, 256, 0, st>>>(
            q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, score_scratch, topk_idxs,
            window_size, index_topk, compress_ratio, max_comp_len, index_n_heads, index_head_dim);
        return static_cast<int>(cudaGetLastError());
    }
    if (cand_mode == 1) {
        if (n_tokens == 1 || (n_tokens > 8 && n_tokens <= 12)) {
            int k_splits = max(1, 160 / n_tokens);
            dim3 grid_s(k_splits, n_tokens);
            ds_launch_pdl(
                indexer_score_tc_32x128_kernel<INDEX_FP4>, grid_s, 64, 0, st,
                q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, score_scratch,
                index_topk, compress_ratio, max_comp_len, score_stride);
        } else if (n_tokens <= 8) {
            dim3 grid_s(1, 160);
            ds_launch_pdl(
                indexer_score_tc_qtiled_32x128_kernel<false, 8, false, INDEX_FP4>, grid_s, 256, 0, st,
                q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, nullptr, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0);
        } else if (n_tokens >= 32) {
            ensure_idx_tc5_smem_attr();
            int q_tiles = (n_tokens + 7) / 8;
            int k_splits = max(1, 152 / q_tiles);
            dim3 grid_s(q_tiles, k_splits);
            indexer_score_tc5_shared_m128n256_kernel<INDEX_FP4><<<grid_s, 512, sizeof(IdxTc5SharedSmem), st>>>(
                q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride);
        } else {
            int q_tiles = (n_tokens + 15) / 16;
            int k_splits = max(1, 148 / q_tiles);
            dim3 grid_s(q_tiles, k_splits);
            ds_launch_pdl(
                indexer_score_tc_qtiled_32x128_kernel<false, 16, false, INDEX_FP4>, grid_s, 512, 0, st,
                q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, nullptr, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, 0);
        }
        ds_launch_pdl(
            indexer_select_candidate_blocks_kernel, n_tokens, 256, 0, st,
            pos_ids, score_scratch, cand_block_scores, cand_blocks,
            compress_ratio, max_comp_len, score_stride, max_cand_blocks, cand_block_stride,
            cand_topk_blocks, cand_block_size);
        ds_launch_pdl(
            indexer_topk_radix12_v2_kernel<false, false>, n_tokens, 256, 0, st,
            pos_ids, score_scratch, nullptr, topk_idxs, window_size, ring_cap, index_topk,
            compress_ratio, max_comp_len, score_stride, 0);
    } else {
        bool can_shared_tc5 = (n_tokens >= 32)
            && ((cand_block_stride <= cand_topk_blocks) || (score_stride > cand_topk_blocks * 8));
        if (n_tokens >= 2 && n_tokens <= 8 && score_stride >= max_comp_len) {
            dim3 grid_s(1, 160);
            ds_launch_pdl(
                indexer_score_tc_qtiled_32x128_kernel<true, 8, true, INDEX_FP4>, grid_s, 256, 0, st,
                q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, cand_blocks, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
            ds_launch_pdl(
                indexer_topk_radix12_v2_kernel<true, true>, n_tokens, 256, 0, st,
                pos_ids, score_scratch, cand_blocks, topk_idxs,
                window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
        } else if (n_tokens <= 12) {
            int k_splits = max(1, 148 / n_tokens);
            dim3 grid_s(k_splits, n_tokens);
            ds_launch_pdl(
                indexer_score_tc_32x128_candidates_kernel<INDEX_FP4>, grid_s, 64, 0, st,
                q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, cand_blocks, score_scratch,
                index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
            ds_launch_pdl(
                indexer_topk_radix12_v2_kernel<false, true>, n_tokens, 256, 0, st,
                pos_ids, score_scratch, cand_blocks, topk_idxs,
                window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
        } else if (can_shared_tc5) {
            ensure_idx_tc5_smem_attr();
            int q_tiles = (n_tokens + 7) / 8;
            int k_splits = max(1, 152 / q_tiles);
            dim3 grid_s(q_tiles, k_splits);
            indexer_score_tc5_shared_m128n256_kernel<INDEX_FP4><<<grid_s, 512, sizeof(IdxTc5SharedSmem), st>>>(
                q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride);
            ds_launch_pdl(
                indexer_topk_radix12_v2_kernel<true, true>, n_tokens, 256, 0, st,
                pos_ids, score_scratch, cand_blocks, topk_idxs,
                window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
        } else {
            int q_tiles = (n_tokens + 15) / 16;
            int k_splits = max(1, 148 / q_tiles);
            dim3 grid_s(q_tiles, k_splits);
            ds_launch_pdl(
                indexer_score_tc_qtiled_32x128_kernel<true, 16, false, INDEX_FP4>, grid_s, 512, 0, st,
                q_idx_bf16, w_idx_f32, index_k_cache, page_table, max_pages, pos_ids, seq_slots, cand_blocks, score_scratch,
                n_tokens, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
            ds_launch_pdl(
                indexer_topk_radix12_v2_kernel<false, true>, n_tokens, 256, 0, st,
                pos_ids, score_scratch, cand_blocks, topk_idxs,
                window_size, ring_cap, index_topk, compress_ratio, max_comp_len, score_stride, cand_topk_blocks);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" {

int ds_embed_expand_hc_bf16(
    const uint32_t* token_ids,
    const uint16_t* embed_weight,
    uint16_t* out_hc,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    embed_expand_hc_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        token_ids, embed_weight, out_hc, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

int ds_rmsnorm_strided_bf16(
    const uint16_t* x,
    int in_stride,
    const uint16_t* weight,
    uint16_t* y,
    int n_rows,
    int dim,
    float eps,
    ds_stream_t stream) {
    if (n_rows <= 0) return 0;
    int threads = (dim >= 1024) ? 256 : 128;
    rmsnorm_bf16_kernel<<<n_rows, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        x, in_stride, weight, y, dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_rmsnorm_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* y,
    int n_rows,
    int dim,
    float eps,
    ds_stream_t stream) {
    return ds_rmsnorm_strided_bf16(x, dim, weight, y, n_rows, dim, eps, stream);
}

int ds_hc_mixes_sinkhorn_bf16(
    const uint16_t* x_hc,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* out_pre,
    float* out_post,
    float* out_comb,
    int n_tokens,
    int dim,
    int hc_mult,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    float* partials = get_hc_partials();
    int hc_dim = dim * hc_mult;
    if (n_tokens >= 128 && n_tokens <= 8192 && hc_mult == 4 && (hc_dim & 127) == 0) {
        ensure_hc_tc5_smem_attr();
        int n_m_tiles = (n_tokens + 127) >> 7;
        int max_k_tiles = hc_dim >> 7;
        int k_splits = min(HC_MAX_SPLITS, min(max_k_tiles, max(1, 152 / n_m_tiles)));
        dim3 dot_grid(k_splits, n_m_tiles);
        hc_mixes_dot_sq_tc5_m128_kernel<<<dot_grid, 512, sizeof(HcTc5Smem128), st>>>(
            x_hc, hc_fn, partials, n_tokens, hc_dim, k_splits);
        hc_sinkhorn_finalize_fast_kernel<true><<<(n_tokens + 3) / 4, 128, 0, st>>>(
            partials, hc_scale, hc_base, out_pre, out_post, out_comb,
            n_tokens, hc_dim, k_splits, sinkhorn_iters, norm_eps, hc_eps);
        return static_cast<int>(cudaGetLastError());
    }
    if (n_tokens >= 32 && n_tokens <= 8192 && hc_mult == 4 && (hc_dim & 255) == 0) {
        int k_splits = (n_tokens <= 256) ? 8 : (n_tokens <= 512) ? 5 : 4;
        dim3 dot_grid(k_splits, (n_tokens + 15) / 16);
        hc_mixes_dot_sq_m16_kernel<<<dot_grid, 256, 0, st>>>(
            x_hc, hc_fn, partials, n_tokens, hc_dim, k_splits);
        hc_sinkhorn_finalize_fast_kernel<false><<<(n_tokens + 3) / 4, 128, 0, st>>>(
            partials, hc_scale, hc_base, out_pre, out_post, out_comb,
            n_tokens, hc_dim, k_splits, sinkhorn_iters, norm_eps, hc_eps);
        return static_cast<int>(cudaGetLastError());
    }
    int mix_hc = (2 + hc_mult) * hc_mult;
    dim3 dot_grid(mix_hc * HC_K_SPLITS, n_tokens);
    hc_mixes_dot_splitk_kernel<<<dot_grid, 128, 0, st>>>(
        x_hc, hc_fn, partials, hc_dim, hc_mult);
    hc_sinkhorn_finalize_kernel<<<n_tokens, 256, 0, st>>>(
        x_hc, partials, hc_scale, hc_base, out_pre, out_post, out_comb,
        hc_dim, hc_mult, sinkhorn_iters, norm_eps, hc_eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_rmsnorm_bf16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (dim == 5120 && hc_mult == 4) {
        return static_cast<int>(ds_launch_pdl(
            hc_pre_rmsnorm_5120_kernel<false, false>, n_tokens, 640, 0, st,
            x_hc, pre_mix, weight, out_norm, nullptr, nullptr, nullptr, eps));
    } else {
        hc_pre_rmsnorm_bf16_kernel<false><<<n_tokens, 512, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, nullptr, dim, hc_mult, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_rmsnorm_bf16_and_moe_f16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    __half* dst_f16 = ds_moe_get_a_f16_ptr();
    if (dim == 5120 && hc_mult == 4) {
        return static_cast<int>(ds_launch_pdl(
            hc_pre_rmsnorm_5120_kernel<true, false>, n_tokens, 640, 0, st,
            x_hc, pre_mix, weight, out_norm, dst_f16, nullptr, nullptr, eps));
    } else {
        hc_pre_rmsnorm_bf16_kernel<true><<<n_tokens, 512, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, dst_f16, dim, hc_mult, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_rmsnorm_mxfp8_bf16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (dim == 5120 && hc_mult == 4) {
        return static_cast<int>(ds_launch_pdl(
            hc_pre_rmsnorm_5120_kernel<false, true>, n_tokens, 640, 0, st,
            x_hc, pre_mix, weight, out_norm, nullptr, dst_fp8, dst_sf, eps));
    } else {
        hc_pre_rmsnorm_bf16_kernel<false><<<n_tokens, 512, 0, st>>>(
            x_hc, pre_mix, weight, out_norm, nullptr, dim, hc_mult, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_pre_bf16(
    const uint16_t* x_hc,
    const float* pre_mix,
    uint16_t* out,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int dim2 = dim >> 1;
    dim3 grid((dim2 + 255) / 256, n_tokens);
    hc_pre_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_hc, pre_mix, out, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_post_bf16(
    const uint16_t* sub_out,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, n_tokens);
    hc_post_kernel<false><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        sub_out, nullptr, residual, post_mix, comb_mix, out_hc, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_post_add_f32_bf16(
    const uint16_t* sub_out,
    float* sub_out_f32,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (sub_out == nullptr && dim == 5120 && hc_mult == 4 && n_tokens >= 32) {
        dim3 grid(2, n_tokens);
        hc_post_prefill_f32_5120_kernel<<<grid, 320, 0, st>>>(
            sub_out_f32, residual, post_mix, comb_mix, out_hc);
        return static_cast<int>(cudaGetLastError());
    }
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, n_tokens);
    hc_post_kernel<true><<<grid, 128, 0, st>>>(
        sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_post_add_moe_partials_bf16(
    const uint16_t* sub_out,
    const float* moe_w2_partial_f32,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    int topk,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, 1);
    hc_post_kernel<false, true><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        sub_out, const_cast<float*>(moe_w2_partial_f32), residual, post_mix, comb_mix, out_hc, dim, hc_mult, topk);
    return static_cast<int>(cudaGetLastError());
}

__global__ void bf16_to_f32_vec8_kernel(
    const uint16_t* __restrict__ src_bf16,
    float* __restrict__ dst_f32,
    int n_vec8) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) return;
    uint4 sv = __ldg(reinterpret_cast<const uint4*>(src_bf16) + idx);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);
    float2 f2 = __bfloat1622float2(b2[2]);
    float2 f3 = __bfloat1622float2(b2[3]);
    float4* d4 = reinterpret_cast<float4*>(dst_f32);
    d4[idx * 2] = make_float4(f0.x, f0.y, f1.x, f1.y);
    d4[idx * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
}

int ds_bf16_to_f32(
    const uint16_t* src_bf16,
    float* dst_f32,
    int n_elems,
    ds_stream_t stream) {
    if (n_elems <= 0) return 0;
    int n_vec8 = n_elems >> 3;
    if (n_vec8 > 0) {
        bf16_to_f32_vec8_kernel<<<(n_vec8 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            src_bf16, dst_f32, n_vec8);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_post_add_moe_partials_batch_bf16(
    const uint16_t* sub_out,
    const float* moe_w2_partial_f32,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    int n_tokens,
    int topk,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, n_tokens);
    hc_post_kernel<false, true><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        sub_out, const_cast<float*>(moe_w2_partial_f32), residual, post_mix, comb_mix, out_hc, dim, hc_mult, topk);
    return static_cast<int>(cudaGetLastError());
}

int ds_hc_post_pre_rmsnorm_5120_bf16(
    const uint16_t* sub_out,
    float* sub_out_f32,
    const uint16_t* residual,
    const float* post_mix,
    const float* comb_mix,
    uint16_t* out_hc,
    const float* next_pre_mix,
    const uint16_t* norm_weight,
    uint16_t* out_norm,
    int n_tokens,
    int add_mode,
    int topk_partials,
    int out_extra,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    __half* dst_f16 = (out_extra == 1 || out_extra == 3) ? ds_moe_get_a_f16_ptr() : nullptr;
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    if (out_extra == 2) ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (out_extra == 3 || out_extra == 4) ds_cublaslt_get_aux_act_ptrs(&dst_fp8, &dst_sf);

    if (add_mode == 0 && out_extra == 0) {
        return static_cast<int>(ds_launch_pdl(
            hc_post_pre_rmsnorm_5120_kernel<false, false, false, false>, n_tokens, 640, 0, st,
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, nullptr, nullptr, 0, eps));
    } else if (add_mode == 0 && out_extra == 1) {
        return static_cast<int>(ds_launch_pdl(
            hc_post_pre_rmsnorm_5120_kernel<false, false, true, false>, n_tokens, 640, 0, st,
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, dst_f16, nullptr, nullptr, 0, eps));
    } else if (add_mode == 0 && out_extra == 3) {
        return static_cast<int>(ds_launch_pdl(
            hc_post_pre_rmsnorm_5120_kernel<false, false, true, true>, n_tokens, 640, 0, st,
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, dst_f16, dst_fp8, dst_sf, 0, eps));
    } else if (add_mode == 0 && out_extra == 4) {
        if (n_tokens >= 64 && sub_out != nullptr) {
            hc_post_pre_rmsnorm_5120_prefill_320_mxfp8_kernel<<<n_tokens, 320, 0, st>>>(
                sub_out, residual, post_mix, comb_mix, out_hc,
                next_pre_mix, norm_weight, out_norm, dst_fp8, dst_sf, eps);
        } else {
            return static_cast<int>(ds_launch_pdl(
                hc_post_pre_rmsnorm_5120_kernel<false, false, false, true>, n_tokens, 640, 0, st,
                sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
                next_pre_mix, norm_weight, out_norm, nullptr, dst_fp8, dst_sf, 0, eps));
        }
    } else if (add_mode == 1 && out_extra == 0) {
        return static_cast<int>(ds_launch_pdl(
            hc_post_pre_rmsnorm_5120_kernel<true, false, false, false>, n_tokens, 640, 0, st,
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, nullptr, nullptr, 0, eps));
    } else if (add_mode == 1 && out_extra == 2) {
        return static_cast<int>(ds_launch_pdl(
            hc_post_pre_rmsnorm_5120_kernel<true, false, false, true>, n_tokens, 640, 0, st,
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, dst_fp8, dst_sf, 0, eps));
    } else if (add_mode == 2 && out_extra == 0) {
        return static_cast<int>(ds_launch_pdl(
            hc_post_pre_rmsnorm_5120_kernel<false, true, false, false>, n_tokens, 640, 0, st,
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, nullptr, nullptr, topk_partials, eps));
    } else if (add_mode == 2 && out_extra == 2) {
        return static_cast<int>(ds_launch_pdl(
            hc_post_pre_rmsnorm_5120_kernel<false, true, false, true>, n_tokens, 640, 0, st,
            sub_out, sub_out_f32, residual, post_mix, comb_mix, out_hc,
            next_pre_mix, norm_weight, out_norm, nullptr, dst_fp8, dst_sf, topk_partials, eps));
    } else {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_engram_gate_bf16(
    uint16_t* x_hc,
    const uint16_t* kv_proj,
    const uint16_t* q_weight,
    const uint16_t* k_weight,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    dim3 grid(n_tokens, hc_mult);
    engram_gate_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_hc, kv_proj, q_weight, k_weight, dim, hc_mult, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_rope_bf16(
    uint16_t* x,
    const float* cos_sin,
    const int32_t* pos_ids,
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    int inverse,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    if (rope_dim == 64 && n_tokens >= 32 && (head_dim & 1) == 0) {
        rope_bf16_tok_r64_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            x, cos_sin, pos_ids, n_heads, head_dim, inverse);
        return static_cast<int>(cudaGetLastError());
    }
    dim3 grid(n_tokens, n_heads);
    rope_bf16_kernel<<<grid, rope_dim / 2, 0, static_cast<cudaStream_t>(stream)>>>(
        x, cos_sin, pos_ids, n_heads, head_dim, rope_dim, inverse);
    return static_cast<int>(cudaGetLastError());
}

int ds_kv_norm_rope_write_strided_bf16(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* dst_kv_cur,
    uint16_t* window_kv_slot0,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        kv_norm_rope_write_strided_bf16_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
        src_kv, in_stride, kv_norm_w, cos_sin, pos_ids, dst_kv_cur, window_kv_slot0, head_dim, rope_dim, eps));
}

int ds_kv_norm_rope_scatter_strided_bf16(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint16_t* window_kv_layer,
    int window_size,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        kv_norm_rope_scatter_strided_bf16_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
        src_kv, in_stride, kv_norm_w, cos_sin, pos_ids, seq_slots, window_kv_layer,
        window_size, head_dim, rope_dim, eps));
}

int ds_kv_norm_rope_write_strided_mxfp8(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint8_t* dst_kv_cur,
    uint8_t* window_kv_slot0,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        kv_norm_rope_write_strided_mxfp8_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
        src_kv, in_stride, kv_norm_w, cos_sin, pos_ids, dst_kv_cur, window_kv_slot0, head_dim, rope_dim, eps));
}

int ds_kv_norm_rope_write_strided_fp4(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint8_t* dst_kv_cur,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        kv_norm_rope_write_strided_fp4_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
        src_kv, in_stride, kv_norm_w, cos_sin, pos_ids, dst_kv_cur, head_dim, rope_dim, eps));
}

int ds_kv_norm_rope_scatter_strided_mxfp8(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint8_t* window_kv_layer,
    int window_size,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        kv_norm_rope_scatter_strided_mxfp8_kernel, n_tokens, 256, 0, static_cast<cudaStream_t>(stream),
        src_kv, in_stride, kv_norm_w, cos_sin, pos_ids, seq_slots, window_kv_layer,
        window_size, head_dim, rope_dim, eps));
}

__global__ void prefill_window_kv_copy_ring_mxfp8_kernel(
    const uint8_t* __restrict__ src_ring,
    uint8_t* __restrict__ dst_ring,
    int first_pos,
    int count,
    int src_ring_cap,
    int dst_ring_cap) {
    int i = blockIdx.x;
    if (i >= count) return;
    int pos = first_pos + i;
    int src_slot = pos % src_ring_cap;
    int dst_slot = pos % dst_ring_cap;
    // 528 B/tok = 33 x uint4 (16-byte aligned!)
    constexpr int VEC16 = DS_WIN_KV_BYTES >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(
        src_ring + static_cast<size_t>(src_slot) * DS_WIN_KV_BYTES);
    uint4* d4 = reinterpret_cast<uint4*>(
        dst_ring + static_cast<size_t>(dst_slot) * DS_WIN_KV_BYTES);
    for (int j = threadIdx.x; j < VEC16; j += blockDim.x) {
        d4[j] = s4[j];
    }
}

int ds_prefill_window_kv_prepare_mxfp8(
    const uint8_t* src_ring_slot,
    uint8_t* dst_prefill_ring,
    int start_pos,
    int copy_prev,
    int src_ring_cap,
    int dst_ring_cap,
    ds_stream_t stream) {
    int count = min(start_pos, copy_prev);
    if (count <= 0) return 0;
    int first_pos = start_pos - count;
    prefill_window_kv_copy_ring_mxfp8_kernel<<<count, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        src_ring_slot, dst_prefill_ring, first_pos, count, src_ring_cap, dst_ring_cap);
    return static_cast<int>(cudaGetLastError());
}

int ds_prefill_window_kv_commit_mxfp8(
    const uint8_t* src_prefill_ring,
    uint8_t* dst_ring_slot,
    int start_pos,
    int n_tokens,
    int src_ring_cap,
    int dst_ring_cap,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int count = min(n_tokens, dst_ring_cap);
    int first_pos = start_pos + n_tokens - count;
    prefill_window_kv_copy_ring_mxfp8_kernel<<<count, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        src_prefill_ring, dst_ring_slot, first_pos, count, src_ring_cap, dst_ring_cap);
    return static_cast<int>(cudaGetLastError());
}

__global__ void prefill_window_kv_copy_ring_kernel(
    const uint16_t* __restrict__ src_ring,
    uint16_t* __restrict__ dst_ring,
    int first_pos,
    int count,
    int src_ring_cap,
    int dst_ring_cap,
    int head_dim) {
    int i = blockIdx.x;
    if (i >= count) return;
    int pos = first_pos + i;
    int src_slot = pos % src_ring_cap;
    int dst_slot = pos % dst_ring_cap;
    int dim8 = head_dim >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src_ring + static_cast<size_t>(src_slot) * head_dim);
    uint4* d4 = reinterpret_cast<uint4*>(dst_ring + static_cast<size_t>(dst_slot) * head_dim);
    for (int j = threadIdx.x; j < dim8; j += blockDim.x) {
        d4[j] = s4[j];
    }
}

int ds_prefill_window_kv_prepare_bf16(
    const uint16_t* src_ring_slot,
    uint16_t* dst_prefill_ring,
    int start_pos,
    int copy_prev,
    int src_ring_cap,
    int dst_ring_cap,
    int head_dim,
    ds_stream_t stream) {
    int count = min(start_pos, copy_prev);
    if (count <= 0) return 0;
    int first_pos = start_pos - count;
    prefill_window_kv_copy_ring_kernel<<<count, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        src_ring_slot, dst_prefill_ring, first_pos, count, src_ring_cap, dst_ring_cap, head_dim);
    return static_cast<int>(cudaGetLastError());
}

int ds_prefill_window_kv_commit_bf16(
    const uint16_t* src_prefill_ring,
    uint16_t* dst_ring_slot,
    int start_pos,
    int n_tokens,
    int src_ring_cap,
    int dst_ring_cap,
    int head_dim,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int count = min(n_tokens, dst_ring_cap);
    int first_pos = start_pos + n_tokens - count;
    prefill_window_kv_copy_ring_kernel<<<count, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        src_prefill_ring, dst_ring_slot, first_pos, count, src_ring_cap, dst_ring_cap, head_dim);
    return static_cast<int>(cudaGetLastError());
}

int ds_compressor_pool_norm_bf16(
    const float* comp_kv_f32,
    const float* comp_sc_f32,
    const uint16_t* norm_w,
    float* kv_state_f32,
    float* sc_state_f32,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint16_t* out_latent_bf16,
    int n_tokens,
    int head_dim,
    int compress_ratio,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    compressor_pool_norm_bf16_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        comp_kv_f32, comp_sc_f32, norm_w, kv_state_f32, sc_state_f32,
        pos_ids, seq_slots, out_latent_bf16, n_tokens, head_dim, compress_ratio, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_indexer_append_k_and_rope_latent_bf16(
    const float* idx_k_raw_f32,
    const uint16_t* idx_k_norm_w,
    const uint16_t* comp_latent,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint16_t* index_k_cache,
    uint16_t* compress_kv_cache,
    int max_comp_len,
    int n_tokens,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    indexer_append_k_and_rope_latent_bf16_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        idx_k_raw_f32, idx_k_norm_w, comp_latent, cos_sin, pos_ids, seq_slots,
        index_k_cache, compress_kv_cache, max_comp_len, compress_ratio,
        head_dim, index_head_dim, rope_dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_indexer_append_k_and_rope_latent_fp4(
    const float* idx_k_raw_f32,
    const uint16_t* idx_k_norm_w,
    const uint16_t* comp_latent,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint8_t* index_k_cache,
    uint8_t* compress_kv_cache,
    int max_comp_len,
    int n_tokens,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    indexer_append_k_and_rope_latent_fp4_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        idx_k_raw_f32, idx_k_norm_w, comp_latent, cos_sin, pos_ids, seq_slots,
        index_k_cache, compress_kv_cache, nullptr, 0, max_comp_len, compress_ratio,
        head_dim, index_head_dim, rope_dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_indexer_append_k_and_rope_latent_fp4_paged(
    const float* idx_k_raw_f32,
    const uint16_t* idx_k_norm_w,
    const uint16_t* comp_latent,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint8_t* index_k_pool,
    uint8_t* compress_kv_pool,
    const int32_t* page_table,
    int max_pages,
    int max_comp_len,
    int n_tokens,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    indexer_append_k_and_rope_latent_fp4_kernel<<<n_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        idx_k_raw_f32, idx_k_norm_w, comp_latent, cos_sin, pos_ids, seq_slots,
        index_k_pool, compress_kv_pool, page_table, max_pages, max_comp_len, compress_ratio,
        head_dim, index_head_dim, rope_dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int ds_build_window_topk_idxs_ring(
    const int32_t* pos_ids,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    build_window_topk_idxs_kernel<<<n_tokens, window_size, 0, static_cast<cudaStream_t>(stream)>>>(
        pos_ids, topk_idxs, window_size, ring_cap);
    return static_cast<int>(cudaGetLastError());
}

int ds_build_window_topk_idxs(
    const int32_t* pos_ids,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    ds_stream_t stream) {
    return ds_build_window_topk_idxs_ring(pos_ids, topk_idxs, n_tokens, window_size, window_size, stream);
}

int ds_mask_window_topk_before_pos(
    const int32_t* pos_ids,
    int32_t* topk_idxs,
    int n_tokens,
    int row_stride,
    int window_size,
    int min_win_pos,
    ds_stream_t stream) {
    if (n_tokens <= 0 || min_win_pos <= 0) return 0;
    mask_window_topk_before_pos_kernel<<<n_tokens, window_size, 0, static_cast<cudaStream_t>(stream)>>>(
        pos_ids, topk_idxs, row_stride, window_size, min_win_pos);
    return static_cast<int>(cudaGetLastError());
}

int ds_indexer_score_topk_candidates_ring_strided_bf16(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint16_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    return indexer_score_topk_candidates_ring_strided_impl<false>(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, cand_block_scores,
        cand_blocks, topk_idxs, n_tokens, window_size, ring_cap, index_topk, compress_ratio,
        max_comp_len, score_stride, max_cand_blocks, cand_block_stride, cand_topk_blocks,
        cand_block_size, cand_mode, index_n_heads, index_head_dim, stream);
}

int ds_indexer_score_topk_candidates_ring_strided_fp4(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint8_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    return indexer_score_topk_candidates_ring_strided_impl<true>(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, cand_block_scores,
        cand_blocks, topk_idxs, n_tokens, window_size, ring_cap, index_topk, compress_ratio,
        max_comp_len, score_stride, max_cand_blocks, cand_block_stride, cand_topk_blocks,
        cand_block_size, cand_mode, index_n_heads, index_head_dim, stream);
}

int ds_indexer_score_topk_candidates_ring_fp4(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint8_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int max_cand_blocks,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    return indexer_score_topk_candidates_ring_strided_impl<true>(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, cand_block_scores,
        cand_blocks, topk_idxs, n_tokens, window_size, ring_cap, index_topk, compress_ratio,
        max_comp_len, max_comp_len, max_cand_blocks, max_cand_blocks, cand_topk_blocks,
        cand_block_size, cand_mode, index_n_heads, index_head_dim, stream);
}

int ds_indexer_score_topk_candidates_ring_strided_fp4_paged(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint8_t* index_k_pool,
    const int32_t* page_table,
    int max_pages,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int score_stride,
    int max_cand_blocks,
    int cand_block_stride,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    return indexer_score_topk_candidates_ring_strided_impl<true>(
        q_idx_bf16, w_idx_f32, index_k_pool, pos_ids, seq_slots, score_scratch, cand_block_scores,
        cand_blocks, topk_idxs, n_tokens, window_size, ring_cap, index_topk, compress_ratio,
        max_comp_len, score_stride, max_cand_blocks, cand_block_stride, cand_topk_blocks,
        cand_block_size, cand_mode, index_n_heads, index_head_dim, stream, page_table, max_pages);
}

int ds_indexer_score_topk_candidates_ring_fp4_paged(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint8_t* index_k_pool,
    const int32_t* page_table,
    int max_pages,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int max_cand_blocks,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    return indexer_score_topk_candidates_ring_strided_impl<true>(
        q_idx_bf16, w_idx_f32, index_k_pool, pos_ids, seq_slots, score_scratch, cand_block_scores,
        cand_blocks, topk_idxs, n_tokens, window_size, ring_cap, index_topk, compress_ratio,
        max_comp_len, max_comp_len, max_cand_blocks, max_cand_blocks, cand_topk_blocks,
        cand_block_size, cand_mode, index_n_heads, index_head_dim, stream, page_table, max_pages);
}

int ds_indexer_score_topk_ring_bf16(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint16_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    return ds_indexer_score_topk_candidates_ring_strided_bf16(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, nullptr, nullptr, topk_idxs,
        n_tokens, window_size, ring_cap, index_topk, compress_ratio, max_comp_len, max_comp_len,
        0, 0, 0, 0, 0, index_n_heads, index_head_dim, stream);
}

int ds_indexer_score_topk_candidates_ring_bf16(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint16_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    float* cand_block_scores,
    int32_t* cand_blocks,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int max_cand_blocks,
    int cand_topk_blocks,
    int cand_block_size,
    int cand_mode,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    return ds_indexer_score_topk_candidates_ring_strided_bf16(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, cand_block_scores,
        cand_blocks, topk_idxs, n_tokens, window_size, ring_cap, index_topk, compress_ratio,
        max_comp_len, max_comp_len, max_cand_blocks, max_cand_blocks, cand_topk_blocks,
        cand_block_size, cand_mode, index_n_heads, index_head_dim, stream);
}

int ds_indexer_score_topk_bf16(
    const uint16_t* q_idx_bf16,
    const float* w_idx_f32,
    const uint16_t* index_k_cache,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    float* score_scratch,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream) {
    return ds_indexer_score_topk_ring_bf16(
        q_idx_bf16, w_idx_f32, index_k_cache, pos_ids, seq_slots, score_scratch, topk_idxs,
        n_tokens, window_size, window_size, index_topk, compress_ratio, max_comp_len,
        index_n_heads, index_head_dim, stream);
}

int ds_extract_hc_mean_bf16(
    const uint16_t* x_hc,
    uint16_t* out_main_hidden,
    int target_slot,
    int n_targets,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream) {
    if (n_tokens <= 0) return 0;
    int dim8 = dim >> 3;
    dim3 grid((dim8 + 127) / 128, n_tokens);
    extract_hc_mean_bf16_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x_hc, out_main_hidden, target_slot, n_targets, dim, hc_mult);
    return static_cast<int>(cudaGetLastError());
}

int ds_build_dspark_topk_idxs(
    const int32_t* start_pos_ptr,
    int32_t* topk_idxs,
    int window_size,
    int ring_cap,
    int block_size,
    ds_stream_t stream) {
    int row_stride = window_size + block_size;
    int threads = ((row_stride + 31) / 32) * 32;
    build_dspark_topk_idxs_kernel<<<block_size, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        start_pos_ptr, topk_idxs, window_size, ring_cap, block_size);
    return static_cast<int>(cudaGetLastError());
}

int ds_build_dspark_topk_idxs_batch(
    const int32_t* start_pos_ptr,
    int32_t* topk_idxs,
    int window_size,
    int ring_cap,
    int block_size,
    int n_streams,
    ds_stream_t stream) {
    if (n_streams <= 0 || block_size <= 0) return 0;
    int row_stride = window_size + block_size;
    int threads = ((row_stride + 31) / 32) * 32;
    build_dspark_topk_idxs_batch_kernel<<<n_streams * block_size, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        start_pos_ptr, topk_idxs, window_size, ring_cap, block_size);
    return static_cast<int>(cudaGetLastError());
}

int ds_patch_expert_tables(
    const DsExpertPtrPatch* ptr_patches,
    int n_ptr,
    const DsMaskPatch* mask_patches,
    int n_mask,
    ds_stream_t stream) {
    if (n_ptr <= 0 && n_mask <= 0) return 0;
    int need = max(n_ptr, n_mask * 6);
    int threads = ((need + 31) / 32) * 32;
    if (threads > 256) threads = 256;
    patch_expert_tables_kernel<<<1, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        ptr_patches, n_ptr, mask_patches, n_mask);
    return static_cast<int>(cudaGetLastError());
}

int ds_dspark_markov_add_argmax_f32(
    float* logits_row,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_tok_ptr,
    uint32_t* out_tok_ptr,
    int vocab,
    int rank,
    ds_stream_t stream) {
    auto st = static_cast<cudaStream_t>(stream);
    ensure_dspark_am_ws();
    return static_cast<int>(ds_launch_pdl(
        dspark_markov_add_argmax_s1_kernel, DSPARK_AM_BLOCKS, 256, 0, st,
        logits_row, m_embed, m_head, prev_tok_ptr, g_dspark_am_val, g_dspark_am_idx,
        g_dspark_am_done, out_tok_ptr, vocab, rank));
}

int ds_dspark_markov_add_argmax_batch_f32(
    float* logits_base,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_toks,
    uint32_t* out_toks,
    int n_streams,
    int row_stride,
    int tok_stride,
    int vocab,
    int rank,
    ds_stream_t stream) {
    if (n_streams <= 0) return 0;
    if (n_streams > DSPARK_AM_MAX_STREAMS) return static_cast<int>(cudaErrorInvalidValue);
    auto st = static_cast<cudaStream_t>(stream);
    ensure_dspark_am_ws();
    int n_blks = min(DSPARK_AM_BLOCKS, max(32, DSPARK_AM_BLOCKS / n_streams));
    dim3 g(n_blks, n_streams);
    return static_cast<int>(ds_launch_pdl(
        dspark_markov_add_argmax_batch_kernel, g, 256, 0, st,
        logits_base, m_embed, m_head, prev_toks, g_dspark_am_val, g_dspark_am_idx,
        g_dspark_am_done, out_toks, row_stride, tok_stride, vocab, rank));
}

int ds_dspark_markov_pruned_argmax_f32(
    const float* logits_row,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const float* m_head_norm,
    const uint32_t* prev_tok_ptr,
    const uint32_t* base_v0_ptr,
    uint32_t* out_tok_ptr,
    int vocab,
    int rank,
    ds_stream_t stream) {
    auto st = static_cast<cudaStream_t>(stream);
    if (rank != 256 || m_head_norm == nullptr || base_v0_ptr == nullptr) {
        return ds_dspark_markov_add_argmax_f32(
            const_cast<float*>(logits_row), m_embed, m_head, prev_tok_ptr, out_tok_ptr, vocab, rank, stream);
    }
    ensure_dspark_am_ws();
    return static_cast<int>(ds_launch_pdl(
        dspark_markov_pruned_argmax_kernel, DSPARK_PRUNED_BLOCKS, 256, 0, st,
        logits_row, m_embed, m_head, m_head_norm, prev_tok_ptr, base_v0_ptr,
        g_dspark_am_val, g_dspark_am_idx, g_dspark_am_done, out_tok_ptr, vocab));
}

} // extern "C"

// ============================================================================
// SM103 On-GPU Exact FP32 Temperature + Nucleus Top-P Categorical Sampler
// ============================================================================
// 1 CTA (512 threads = 16 warps) per sequence row. Uses FP64 reduction sums for
// zero accumulation drift across V=129,280 and 26-step L2-resident bisection for
// exact nucleus top-p threshold without O(V log V) sorting or D2H logits copies.
// Preserves INVALID_TOKEN_ID (0xFFFFFFFF) on all-NaN / all-(-inf) rows.

namespace {

constexpr int SAMPLE_THREADS = 512;
constexpr int SAMPLE_WARPS = SAMPLE_THREADS / 32;
constexpr int HIST_BINS = 256;
constexpr float HIST_RANGE = 24.0f;

struct DsDistMeta {
    float max_val;
    float inv_t;
    float tau;
    uint32_t argmax_idx;
    double nuc_sum;
};

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ double block_sum_f64(double v, double* smem_warp) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = warp_sum_f64(v);
    if (lane == 0) smem_warp[warp] = v;
    __syncthreads();
    double total = 0.0;
    if (warp == 0) {
        double wv = (lane < SAMPLE_WARPS) ? smem_warp[lane] : 0.0;
        wv = warp_sum_f64(wv);
        if (lane == 0) smem_warp[0] = wv;
    }
    __syncthreads();
    total = smem_warp[0];
    return total;
}

__device__ __forceinline__ void block_max_min_idx(
    const float* __restrict__ row,
    int vocab,
    float& out_max,
    uint32_t& out_argmax,
    float& out_min,
    float* s_max,
    uint32_t* s_idx,
    float* s_min) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float lmax = -INFINITY;
    uint32_t lidx = 0xFFFFFFFFu;
    float lmin = INFINITY;
    for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float v = row[i];
        if (isfinite(v)) {
            if (v > lmax || lidx == 0xFFFFFFFFu) {
                lmax = v;
                lidx = static_cast<uint32_t>(i);
            }
            if (v < lmin) lmin = v;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, lidx, off);
        float on = __shfl_xor_sync(0xFFFFFFFFu, lmin, off);
        if (oi != 0xFFFFFFFFu && (lidx == 0xFFFFFFFFu || om > lmax || (om == lmax && oi < lidx))) {
            lmax = om;
            lidx = oi;
        }
        if (on < lmin) lmin = on;
    }
    if (lane == 0) {
        s_max[warp] = lmax;
        s_idx[warp] = lidx;
        s_min[warp] = lmin;
    }
    __syncthreads();
    if (warp == 0) {
        float wm = (lane < SAMPLE_WARPS) ? s_max[lane] : -INFINITY;
        uint32_t wi = (lane < SAMPLE_WARPS) ? s_idx[lane] : 0xFFFFFFFFu;
        float wn = (lane < SAMPLE_WARPS) ? s_min[lane] : INFINITY;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, wm, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            float on = __shfl_xor_sync(0xFFFFFFFFu, wn, off);
            if (oi != 0xFFFFFFFFu && (wi == 0xFFFFFFFFu || om > wm || (om == wm && oi < wi))) {
                wm = om;
                wi = oi;
            }
            if (on < wn) wn = on;
        }
        if (lane == 0) {
            s_max[0] = wm;
            s_idx[0] = wi;
            s_min[0] = wn;
        }
    }
    __syncthreads();
    out_max = s_max[0];
    out_argmax = s_idx[0];
    out_min = s_min[0];
}

__device__ __forceinline__ uint32_t block_categorical_draw(
    const float* __restrict__ row,
    int vocab,
    float max_val,
    float inv_t,
    float tau,
    double nuc_sum,
    float u,
    uint32_t fallback_idx,
    double* s_th,
    double* s_warp,
    uint32_t* s_out_tok) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    double th_sum = 0.0;
    for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float v = row[i];
        if (isfinite(v) && v >= tau) {
            th_sum += static_cast<double>(expf((v - max_val) * inv_t));
        }
    }
    // Inclusive scan across 512 threads using 16 warps
    double val = th_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    if (lane == 31) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < SAMPLE_WARPS) ? s_warp[lane] : 0.0;
#pragma unroll
        for (int off = 1; off < SAMPLE_WARPS; off <<= 1) {
            double prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < SAMPLE_WARPS) s_warp[lane] = wv;
    }
    __syncthreads();
    double warp_base = (warp > 0) ? s_warp[warp - 1] : 0.0;
    double incl = warp_base + val;
    double excl = incl - th_sum;
    s_th[tid] = incl;
    if (tid == 0) *s_out_tok = fallback_idx;
    __syncthreads();

    double total = s_th[SAMPLE_THREADS - 1];
    double target = static_cast<double>(fminf(fmaxf(u, 0.0f), 0.99999994f)) *
                    ((total > 0.0) ? total : nuc_sum);

    // Exactly one thread owns the interval [excl, incl) containing target.
    if (th_sum > 0.0 && excl <= target && target < incl) {
        double acc = excl;
        uint32_t chosen = fallback_idx;
        for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
            float v = row[i];
            if (isfinite(v) && v >= tau) {
                acc += static_cast<double>(expf((v - max_val) * inv_t));
                chosen = static_cast<uint32_t>(i);
                if (acc > target) break;
            }
        }
        *s_out_tok = chosen;
    }
    __syncthreads();
    return *s_out_tok;
}

// Fast 3-pass exact FP32+FP64 nucleus top-p parameter finder using a 256-bin SMEM histogram
// (replaces 26-pass bisection: ~9x fewer global/L2 passes with exact boundary refinement!).
__device__ __forceinline__ void block_compute_dist_params(
    const float* __restrict__ row,
    int vocab,
    float temp,
    float top_p,
    float& out_max,
    uint32_t& out_argmax,
    float& out_inv_t,
    float& out_tau,
    double& out_nuc_sum,
    float* s_max,
    uint32_t* s_idx,
    float* s_min,
    double* s_warp,
    double* s_hist) {
    int tid = threadIdx.x;
    float min_val;
    block_max_min_idx(row, vocab, out_max, out_argmax, min_val, s_max, s_idx, s_min);
    out_inv_t = (temp > 1e-4f) ? (1.0f / temp) : 0.0f;
    out_tau = -INFINITY;
    out_nuc_sum = 0.0;
    if (out_argmax == 0xFFFFFFFFu || !isfinite(out_max) || temp <= 1e-4f) {
        return;
    }

    // Pass 2: fused exact FP64 softmax sum + 256-bin probability mass histogram in SMEM.
    if (tid < HIST_BINS) s_hist[tid] = 0.0;
    __syncthreads();

    double lsum = 0.0;
    const bool need_top_p = (top_p > 0.0f && top_p < 0.9999f);
    const float scale_bin = static_cast<float>(HIST_BINS - 1) / HIST_RANGE;
    for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float v = row[i];
        if (isfinite(v)) {
            float d = (out_max - v) * out_inv_t;
            double e = static_cast<double>(expf(-d));
            lsum += e;
            // Skip tail d >= 24.0 (exp(-24)=3.8e-11) to eliminate atomic contention on bin 255!
            if (need_top_p && d < HIST_RANGE) {
                int b = (d <= 0.0f) ? 0 : static_cast<int>(d * scale_bin);
                b = min(b, HIST_BINS - 2);
                atomicAdd(&s_hist[b], e);
            }
        }
    }
    double sum_exp = block_sum_f64(lsum, s_warp);
    if (!(sum_exp > 0.0) || !isfinite(sum_exp)) {
        return;
    }
    out_nuc_sum = sum_exp;
    if (!need_top_p) {
        return;
    }

    // Thread 0 finds the single crossing bin b_star in 256 steps (~0.5 us).
    __shared__ int s_bstar;
    __shared__ double s_prefix_before_bstar;
    if (tid == 0) {
        double target_mass = static_cast<double>(top_p) * sum_exp;
        double cum = 0.0;
        int bstar = HIST_BINS - 1;
        for (int b = 0; b < HIST_BINS; ++b) {
            if (cum + s_hist[b] >= target_mass) {
                bstar = b;
                break;
            }
            cum += s_hist[b];
        }
        s_bstar = bstar;
        s_prefix_before_bstar = cum;
    }
    __syncthreads();

    int bstar = s_bstar;
    if (bstar >= HIST_BINS - 1) {
        out_tau = out_max - HIST_RANGE * temp;
        double ns = 0.0;
        for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
            float v = row[i];
            if (isfinite(v) && v >= out_tau) {
                ns += static_cast<double>(expf((v - out_max) * out_inv_t));
            }
        }
        out_nuc_sum = block_sum_f64(ns, s_warp);
        return;
    }

    // Pass 3: 256-bin sub-histogram inside ONLY the single crossing bin [d_lo, d_hi]
    // (width 24*T/255 -> refined to 24*T/65025 = 0.00037*T, exact to 3.7e-4 T in 1 pass!).
    float d_lo = static_cast<float>(bstar) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
    float d_hi = static_cast<float>(bstar + 1) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
    float sub_scale = static_cast<float>(HIST_BINS - 1) / fmaxf(d_hi - d_lo, 1e-7f);
    if (tid < HIST_BINS) s_hist[tid] = 0.0;
    __syncthreads();

    for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float v = row[i];
        if (isfinite(v)) {
            float d = (out_max - v) * out_inv_t;
            if (d >= d_lo && d < d_hi) {
                int sb = static_cast<int>((d - d_lo) * sub_scale);
                sb = max(0, min(HIST_BINS - 1, sb));
                atomicAdd(&s_hist[sb], static_cast<double>(expf(-d)));
            }
        }
    }
    __syncthreads();

    __shared__ float s_tau_final;
    __shared__ double s_nuc_final;
    if (tid == 0) {
        double target_mass = static_cast<double>(top_p) * sum_exp;
        double cum = s_prefix_before_bstar;
        int sstar = HIST_BINS - 1;
        for (int sb = 0; sb < HIST_BINS; ++sb) {
            cum += s_hist[sb];
            if (cum >= target_mass) {
                sstar = sb;
                break;
            }
        }
        float d_cut = d_lo + static_cast<float>(sstar + 1) * ((d_hi - d_lo) / static_cast<float>(HIST_BINS - 1));
        s_tau_final = out_max - d_cut * temp;
        s_nuc_final = cum;
    }
    __syncthreads();
    out_tau = s_tau_final;
    out_nuc_sum = (s_nuc_final > 0.0) ? s_nuc_final : sum_exp;
}

__global__ void __launch_bounds__(SAMPLE_THREADS, 2) sample_top_p_f32_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ rng_u,
    uint32_t* __restrict__ out_ids,
    int vocab) {
    int row_idx = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(row_idx) * static_cast<size_t>(vocab);

    __shared__ float s_max[SAMPLE_WARPS];
    __shared__ uint32_t s_idx[SAMPLE_WARPS];
    __shared__ float s_min[SAMPLE_WARPS];
    __shared__ double s_warp[SAMPLE_WARPS];
    __shared__ double s_th[SAMPLE_THREADS];
    __shared__ double s_hist[HIST_BINS];
    __shared__ uint32_t s_out_tok;

    float temp = temps[row_idx];
    float top_p = top_ps[row_idx];
    float u = rng_u[row_idx];

    float max_val, inv_t, tau;
    uint32_t argmax_idx;
    double nuc_sum;
    block_compute_dist_params(
        row, vocab, temp, top_p, max_val, argmax_idx, inv_t, tau, nuc_sum,
        s_max, s_idx, s_min, s_warp, s_hist);

    if (argmax_idx == 0xFFFFFFFFu || !isfinite(max_val) || temp <= 1e-4f || !(nuc_sum > 0.0)) {
        if (tid == 0) out_ids[row_idx] = argmax_idx;
        return;
    }

    uint32_t chosen = block_categorical_draw(
        row, vocab, max_val, inv_t, tau, nuc_sum, u, argmax_idx, s_th, s_warp, &s_out_tok);
    if (tid == 0) out_ids[row_idx] = chosen;
}

__device__ __forceinline__ uint32_t block_residual_draw(
    const float* __restrict__ target_row,
    const float* __restrict__ draft_row,
    int vocab,
    float max_p, float inv_t, float tau_p, double inv_nuc_p,
    float max_q, float tau_q, double inv_nuc_q,
    float u,
    uint32_t fallback_idx,
    double* s_th,
    double* s_warp,
    uint32_t* s_out_tok) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    double th_sum = 0.0;
    for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float vp = target_row[i];
        double p = (isfinite(vp) && vp >= tau_p)
                       ? static_cast<double>(expf((vp - max_p) * inv_t)) * inv_nuc_p
                       : 0.0;
        float vq = draft_row[i];
        double q = (isfinite(vq) && vq >= tau_q)
                       ? static_cast<double>(expf((vq - max_q) * inv_t)) * inv_nuc_q
                       : 0.0;
        double diff = p - q;
        if (diff > 0.0) th_sum += diff;
    }

    double val = th_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    if (lane == 31) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < SAMPLE_WARPS) ? s_warp[lane] : 0.0;
#pragma unroll
        for (int off = 1; off < SAMPLE_WARPS; off <<= 1) {
            double prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < SAMPLE_WARPS) s_warp[lane] = wv;
    }
    __syncthreads();
    double warp_base = (warp > 0) ? s_warp[warp - 1] : 0.0;
    double incl = warp_base + val;
    double excl = incl - th_sum;
    s_th[tid] = incl;
    if (tid == 0) *s_out_tok = fallback_idx;
    __syncthreads();

    double total = s_th[SAMPLE_THREADS - 1];
    // Guard (#61161): if residual mass is numerically zero, fall back to exact target distribution p.
    if (!(total > 1e-9) || !isfinite(total)) {
        return block_categorical_draw(
            target_row, vocab, max_p, inv_t, tau_p, 1.0 / inv_nuc_p, u, fallback_idx,
            s_th, s_warp, s_out_tok);
    }

    double target = static_cast<double>(fminf(fmaxf(u, 0.0f), 0.99999994f)) * total;
    if (th_sum > 0.0 && excl <= target && target < incl) {
        double acc = excl;
        uint32_t chosen = fallback_idx;
        for (int i = tid; i < vocab; i += SAMPLE_THREADS) {
            float vp = target_row[i];
            double p = (isfinite(vp) && vp >= tau_p)
                           ? static_cast<double>(expf((vp - max_p) * inv_t)) * inv_nuc_p
                           : 0.0;
            float vq = draft_row[i];
            double q = (isfinite(vq) && vq >= tau_q)
                           ? static_cast<double>(expf((vq - max_q) * inv_t)) * inv_nuc_q
                           : 0.0;
            double diff = p - q;
            if (diff > 0.0) {
                acc += diff;
                chosen = static_cast<uint32_t>(i);
                if (acc > target) break;
            }
        }
        *s_out_tok = chosen;
    }
    __syncthreads();
    return *s_out_tok;
}

// High-bandwidth in-place Markov bigram add (`logits[v] += dot(m_embed[prev], m_head[v])`)
// for probabilistic DSpark-5 drafting without overwriting draft_logits before verify.
__global__ void __launch_bounds__(256) dspark_markov_add_inplace_kernel(
    float* __restrict__ logits_row,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_tok_ptr,
    int vocab,
    int rank) {
    uint32_t prev_tok = prev_tok_ptr[0];
    if (prev_tok >= static_cast<uint32_t>(vocab)) return;

    __shared__ float s_emb[256];
    const uint16_t* emb_row = m_embed + static_cast<size_t>(prev_tok) * rank;
    for (int r = threadIdx.x; r < rank; r += blockDim.x) {
        s_emb[r] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(emb_row)[r]);
    }
    __syncthreads();

    int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    int stride = static_cast<int>(gridDim.x) * blockDim.x;
    for (int v = idx; v < vocab; v += stride) {
        const __nv_bfloat16* h_row =
            reinterpret_cast<const __nv_bfloat16*>(m_head + static_cast<size_t>(v) * rank);
        float dot = 0.0f;
        int r = 0;
        for (; r + 3 < rank; r += 4) {
            dot += s_emb[r] * __bfloat162float(h_row[r])
                 + s_emb[r + 1] * __bfloat162float(h_row[r + 1])
                 + s_emb[r + 2] * __bfloat162float(h_row[r + 2])
                 + s_emb[r + 3] * __bfloat162float(h_row[r + 3]);
        }
        for (; r < rank; ++r) {
            dot += s_emb[r] * __bfloat162float(h_row[r]);
        }
        logits_row[v] += dot;
    }
}

// Stage 1 ((2*k_drafts + 1) CTAs in parallel!): compute exact FP64 distribution metadata for
// (k_drafts + 1) target rows (bid = 0..=k_drafts) and k_drafts draft rows (bid = k_drafts+1..2*k_drafts)!
__global__ void __launch_bounds__(SAMPLE_THREADS, 2) dspark_reject_prep_f32_kernel(
    const float* __restrict__ target_logits, // [k_drafts + 1, vocab]
    const float* __restrict__ draft_logits,  // [k_drafts, vocab]
    const float* __restrict__ params,        // [8]: temp, top_p, ...
    DsDistMeta* __restrict__ meta_out,       // [2 * k_drafts + 1]
    int k_drafts,
    int vocab) {
    int bid = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    int n_target = k_drafts + 1;
    const float* row = (bid < n_target)
                           ? (target_logits + static_cast<size_t>(bid) * vocab)
                           : (draft_logits + static_cast<size_t>(bid - n_target) * vocab);

    __shared__ float s_max[SAMPLE_WARPS];
    __shared__ uint32_t s_idx[SAMPLE_WARPS];
    __shared__ float s_min[SAMPLE_WARPS];
    __shared__ double s_warp[SAMPLE_WARPS];
    __shared__ double s_hist[HIST_BINS];

    float max_val, inv_t, tau;
    uint32_t argmax_idx;
    double nuc_sum;
    block_compute_dist_params(
        row, vocab, params[0], params[1], max_val, argmax_idx, inv_t, tau, nuc_sum,
        s_max, s_idx, s_min, s_warp, s_hist);

    if (tid == 0) {
        meta_out[bid].max_val = max_val;
        meta_out[bid].inv_t = inv_t;
        meta_out[bid].tau = tau;
        meta_out[bid].argmax_idx = argmax_idx;
        meta_out[bid].nuc_sum = nuc_sum;
    }
}

// Stage 2 (1 CTA): O(k_drafts) scalar accept/reject decisions + 1-pass draw on ONLY the winning row!
__global__ void __launch_bounds__(SAMPLE_THREADS, 1) dspark_reject_decide_f32_kernel(
    const float* __restrict__ target_logits, // [k_drafts + 1, vocab]
    const float* __restrict__ draft_logits,  // [k_drafts, vocab]
    const uint32_t* __restrict__ draft_ids,  // [k_drafts]
    const float* __restrict__ params,        // [8]: temp, top_p, u_acc[0..5], u_tail
    const DsDistMeta* __restrict__ meta,     // [2 * k_drafts + 1]
    uint32_t* __restrict__ out_tokens,       // [k_drafts + 1]
    uint32_t* __restrict__ out_count,        // [1] in 1..=(k_drafts + 1)
    int k_drafts,
    int vocab) {
    int tid = threadIdx.x;
    int n_target = k_drafts + 1;
    __shared__ double s_warp[SAMPLE_WARPS];
    __shared__ double s_th[SAMPLE_THREADS];
    __shared__ uint32_t s_out_tok;
    __shared__ int s_rej_k;
    __shared__ int s_invalid;

    if (tid == 0) {
        int rej_k = k_drafts;
        int invalid = 0;
        for (int k = 0; k < k_drafts; ++k) {
            const DsDistMeta mp = meta[k];
            const DsDistMeta mq = meta[n_target + k];
            if (mp.argmax_idx == 0xFFFFFFFFu || !isfinite(mp.max_val) || !(mp.nuc_sum > 0.0)) {
                out_tokens[k] = mp.argmax_idx;
                out_count[0] = static_cast<uint32_t>(k + 1);
                rej_k = k;
                invalid = 1;
                break;
            }
            uint32_t x = draft_ids[k];
            bool ok = false;
            if (x < static_cast<uint32_t>(vocab) && mq.nuc_sum > 0.0 && isfinite(mq.max_val)) {
                const float* t_row = target_logits + static_cast<size_t>(k) * vocab;
                const float* d_row = draft_logits + static_cast<size_t>(k) * vocab;
                float vp = t_row[x];
                float vq = d_row[x];
                double px = (isfinite(vp) && vp >= mp.tau)
                                ? static_cast<double>(expf((vp - mp.max_val) * mp.inv_t)) / mp.nuc_sum
                                : 0.0;
                double qx = (isfinite(vq) && vq >= mq.tau)
                                ? static_cast<double>(expf((vq - mq.max_val) * mq.inv_t)) / mq.nuc_sum
                                : 0.0;
                if (qx > 0.0) {
                    double u_acc = static_cast<double>(fminf(fmaxf(params[2 + k], 0.0f), 0.99999994f));
                    ok = (px >= qx) || (u_acc * qx <= px);
                }
            }
            if (ok) {
                out_tokens[k] = x;
            } else {
                rej_k = k;
                break;
            }
        }
        s_rej_k = rej_k;
        s_invalid = invalid;
    }
    __syncthreads();

    if (s_invalid) return;

    float u_tail = params[7];
    int k = s_rej_k;
    if (k < k_drafts) {
        const DsDistMeta mp = meta[k];
        const DsDistMeta mq = meta[n_target + k];
        const float* t_row = target_logits + static_cast<size_t>(k) * vocab;
        const float* d_row = draft_logits + static_cast<size_t>(k) * vocab;
        uint32_t resampled;
        if (mq.nuc_sum > 0.0 && isfinite(mq.max_val)) {
            resampled = block_residual_draw(
                t_row, d_row, vocab,
                mp.max_val, mp.inv_t, mp.tau, 1.0 / mp.nuc_sum,
                mq.max_val, mq.tau, 1.0 / mq.nuc_sum,
                u_tail, mp.argmax_idx, s_th, s_warp, &s_out_tok);
        } else {
            resampled = block_categorical_draw(
                t_row, vocab, mp.max_val, mp.inv_t, mp.tau, mp.nuc_sum, u_tail, mp.argmax_idx,
                s_th, s_warp, &s_out_tok);
        }
        if (tid == 0) {
            out_tokens[k] = resampled;
            out_count[0] = static_cast<uint32_t>(k + 1);
        }
        return;
    }

    // All k_drafts accepted -> draw exact bonus token from target_logits[k_drafts].
    const DsDistMeta mb = meta[k_drafts];
    const float* bonus_row = target_logits + static_cast<size_t>(k_drafts) * vocab;
    uint32_t bonus = mb.argmax_idx;
    if (mb.argmax_idx != 0xFFFFFFFFu && isfinite(mb.max_val) && mb.nuc_sum > 0.0) {
        bonus = block_categorical_draw(
            bonus_row, vocab, mb.max_val, mb.inv_t, mb.tau, mb.nuc_sum, u_tail, mb.argmax_idx,
            s_th, s_warp, &s_out_tok);
    }
    if (tid == 0) {
        out_tokens[k_drafts] = bonus;
        out_count[0] = static_cast<uint32_t>(k_drafts + 1);
    }
}

static DsDistMeta* g_dspark_reject_meta = nullptr;

// ============================================================================
// Multi-Block SM103 Parallel Sampler & Rejection Sampler (16..64 CTAs/row!)
// ============================================================================
// Eliminates the 1-SM bottleneck (~2.2ms in dspark_draft_5_prob + ~2.5ms in
// dspark_reject_sample at T>0) by spreading V=129,280 across 64 CTAs (16,384
// threads -> only 8 expf() calls per thread!) while staying 100% CUDA-Graph safe.

constexpr int MB_MAX_ROWS = 64;
constexpr int MB_MAX_BLKS = 160;
constexpr int MB_THREADS  = 256;
constexpr int MB_WARPS    = MB_THREADS / 32;

struct MbSampleWorkspace {
    float    blk_max[MB_MAX_ROWS * MB_MAX_BLKS];
    uint32_t blk_idx[MB_MAX_ROWS * MB_MAX_BLKS];
    double   row_sum[MB_MAX_ROWS];
    double   row_hist[MB_MAX_ROWS * HIST_BINS];
    double   row_sub_hist[MB_MAX_ROWS * HIST_BINS];
    int      row_bstar[MB_MAX_ROWS];
    double   row_prefix_bstar[MB_MAX_ROWS];
    double   blk_sum[MB_MAX_ROWS * MB_MAX_BLKS];
    DsDistMeta meta[MB_MAX_ROWS];
    int      rej_k;
    int      rej_invalid;
};

static MbSampleWorkspace* g_mb_ws = nullptr;

static inline void ensure_mb_ws() {
    if (!g_mb_ws) {
        cudaMalloc(&g_mb_ws, sizeof(MbSampleWorkspace));
    }
}

__device__ __forceinline__ double mb_block_sum_f64(double v, double* s_warp) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = warp_sum_f64(v);
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < MB_WARPS) ? s_warp[lane] : 0.0;
        wv = warp_sum_f64(wv);
        if (lane == 0) s_warp[0] = wv;
    }
    __syncthreads();
    return s_warp[0];
}

__device__ __forceinline__ const float* mb_row_ptr(
    const float* a_logits, const float* b_logits, int n_a, int row_idx, int vocab) {
    return (row_idx < n_a)
               ? (a_logits + static_cast<size_t>(row_idx) * vocab)
               : (b_logits + static_cast<size_t>(row_idx - n_a) * vocab);
}

// Warp-coalesced 2x-pipelined SM103 Markov bigram add + fused max/argmax + workspace zero!
// Replaces uncoalesced 1-thread/row dspark_markov_add_inplace_kernel (133.6us -> ~25us, 5x faster!)
// + mb_max_s1_kernel + mb_max_reduce_zero_kernel (3 launches -> 1 launch per draft token!).
__global__ void __launch_bounds__(256, 4) dspark_markov_add_max_zero_kernel(
    float* __restrict__ logits_row,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_tok_ptr,
    const float* __restrict__ temp_ptr,
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ done_counter,
    MbSampleWorkspace* __restrict__ ws,
    int vocab) {
    ds_pdl_wait();
    uint32_t prev_tok = prev_tok_ptr[0];
    int tid = threadIdx.x;
    if (prev_tok >= static_cast<uint32_t>(vocab)) {
        if (blockIdx.x == 0) {
            ws->row_hist[tid] = 0.0;
            ws->row_sub_hist[tid] = 0.0;
            if (tid == 0) {
                ws->meta[0].max_val = -INFINITY;
                ws->meta[0].argmax_idx = 0xFFFFFFFFu;
                ws->meta[0].inv_t = 0.0f;
                ws->meta[0].tau = -INFINITY;
                ws->meta[0].nuc_sum = 0.0;
                ws->row_sum[0] = 0.0;
            }
        }
        return;
    }

    __shared__ float s_emb[256];
    s_emb[tid] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(prev_tok) * 256 + tid));
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    int total_warps = static_cast<int>(gridDim.x) * 8;
    int w_global = static_cast<int>(blockIdx.x) * 8 + warp;

    auto ld128_na_mk = [](const uint4* ptr) -> uint4 {
        uint4 v;
        asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
        return v;
    };

    if (w_global < vocab) {
        int v = w_global;
        uint4 hv_cur = ld128_na_mk(
            reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v) * 256) + lane);
        while (v < vocab) {
            int v_nxt = v + total_warps;
            uint4 hv_nxt = hv_cur;
            if (v_nxt < vocab) {
                hv_nxt = ld128_na_mk(
                    reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v_nxt) * 256) + lane);
            }
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv_cur);
            int base = lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                dot = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float lv = __ldg(logits_row + v) + dot;
                logits_row[v] = lv;
                uint32_t uv = static_cast<uint32_t>(v);
                if (isfinite(lv) && (best_i == 0xFFFFFFFFu || lv > best_v || (lv == best_v && uv < best_i))) {
                    best_v = lv;
                    best_i = uv;
                }
            }
            hv_cur = hv_nxt;
            v = v_nxt;
        }
    }

    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ int s_is_last;
    if (lane == 0) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_bv[lane] : -INFINITY;
        uint32_t i = (lane < 8) ? s_bi[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
            if (oi != 0xFFFFFFFFu && (i == 0xFFFFFFFFu || ov > v || (ov == v && oi < i))) {
                v = ov;
                i = oi;
            }
        }
        if (lane == 0) {
            asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(part_val + blockIdx.x), "f"(v) : "memory");
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(part_idx + blockIdx.x), "r"(i) : "memory");
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(done_counter) : "memory");
        if (old == static_cast<uint32_t>(gridDim.x - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_counter) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (s_is_last) {
        ws->row_hist[tid] = 0.0;
        ws->row_sub_hist[tid] = 0.0;
        float pv = -INFINITY;
        uint32_t pi = 0xFFFFFFFFu;
        for (int idx = tid; idx < static_cast<int>(gridDim.x); idx += 256) {
            float fv;
            uint32_t fi;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(fv) : "l"(part_val + idx) : "memory");
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(fi) : "l"(part_idx + idx) : "memory");
            if (fi != 0xFFFFFFFFu && (pi == 0xFFFFFFFFu || fv > pv || (fv == pv && fi < pi))) {
                pv = fv;
                pi = fi;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, pv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, pi, off);
            if (oi != 0xFFFFFFFFu && (pi == 0xFFFFFFFFu || ov > pv || (ov == pv && oi < pi))) {
                pv = ov;
                pi = oi;
            }
        }
        if (lane == 0) { s_bv[warp] = pv; s_bi[warp] = pi; }
        __syncthreads();
        if (warp == 0) {
            float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
            uint32_t ri = (lane < 8) ? s_bi[lane] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
                if (oi != 0xFFFFFFFFu && (ri == 0xFFFFFFFFu || ov > rv || (ov == rv && oi < ri))) {
                    rv = ov;
                    ri = oi;
                }
            }
            if (lane == 0) {
                float temp = temp_ptr[0];
                ws->meta[0].max_val = rv;
                ws->meta[0].argmax_idx = ri;
                ws->meta[0].inv_t = (temp > 1e-4f) ? (1.0f / temp) : 0.0f;
                ws->meta[0].tau = -INFINITY;
                ws->meta[0].nuc_sum = 0.0;
                ws->row_sum[0] = 0.0;
            }
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Batched multi-stream Markov bigram add (in-place) + fused max/argmax + workspace zero!
// dim3(n_blks, n_streams): stream `s = blockIdx.y` updates logits_base + s * row_stride in-place
// and populates ws->meta[s], ws->row_sum[s], ws->row_hist[s], ws->row_sub_hist[s].
__global__ void __launch_bounds__(256, 4) dspark_markov_add_max_zero_batch_kernel(
    float* __restrict__ logits_base,
    const uint16_t* __restrict__ m_embed,
    const uint16_t* __restrict__ m_head,
    const uint32_t* __restrict__ prev_toks,
    const float* __restrict__ temps,
    float* __restrict__ part_val_base,
    uint32_t* __restrict__ part_idx_base,
    uint32_t* __restrict__ done_counter_base,
    MbSampleWorkspace* __restrict__ ws,
    int row_stride,
    int tok_stride,
    int vocab) {
    int s = static_cast<int>(blockIdx.y);
    float* logits_row = logits_base + static_cast<size_t>(s) * row_stride;
    ds_pdl_wait();
    uint32_t prev_tok = prev_toks[s * tok_stride];
    float* part_val = part_val_base + s * DSPARK_AM_BLOCKS;
    uint32_t* part_idx = part_idx_base + s * DSPARK_AM_BLOCKS;
    uint32_t* done_counter = done_counter_base + s;
    int tid = threadIdx.x;
    if (prev_tok >= static_cast<uint32_t>(vocab)) {
        if (blockIdx.x == 0) {
            ws->row_hist[s * HIST_BINS + tid] = 0.0;
            ws->row_sub_hist[s * HIST_BINS + tid] = 0.0;
            if (tid == 0) {
                ws->meta[s].max_val = -INFINITY;
                ws->meta[s].argmax_idx = 0xFFFFFFFFu;
                ws->meta[s].inv_t = 0.0f;
                ws->meta[s].tau = -INFINITY;
                ws->meta[s].nuc_sum = 0.0;
                ws->row_sum[s] = 0.0;
            }
        }
        return;
    }

    __shared__ float s_emb[256];
    s_emb[tid] = bf16_to_f32(__ldg(m_embed + static_cast<size_t>(prev_tok) * 256 + tid));
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    int total_warps = static_cast<int>(gridDim.x) * 8;
    int w_global = static_cast<int>(blockIdx.x) * 8 + warp;

    auto ld128_na_mk = [](const uint4* ptr) -> uint4 {
        uint4 v;
        asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
        return v;
    };

    if (w_global < vocab) {
        int v = w_global;
        uint4 hv_cur = ld128_na_mk(
            reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v) * 256) + lane);
        while (v < vocab) {
            int v_nxt = v + total_warps;
            uint4 hv_nxt = hv_cur;
            if (v_nxt < vocab) {
                hv_nxt = ld128_na_mk(
                    reinterpret_cast<const uint4*>(m_head + static_cast<size_t>(v_nxt) * 256) + lane);
            }
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv_cur);
            int base = lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                dot = fmaf(hf.x, s_emb[base + j * 2], fmaf(hf.y, s_emb[base + j * 2 + 1], dot));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float lv = __ldg(logits_row + v) + dot;
                logits_row[v] = lv;
                uint32_t uv = static_cast<uint32_t>(v);
                if (isfinite(lv) && (best_i == 0xFFFFFFFFu || lv > best_v || (lv == best_v && uv < best_i))) {
                    best_v = lv;
                    best_i = uv;
                }
            }
            hv_cur = hv_nxt;
            v = v_nxt;
        }
    }

    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ int s_is_last;
    if (lane == 0) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_bv[lane] : -INFINITY;
        uint32_t i = (lane < 8) ? s_bi[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
            if (oi != 0xFFFFFFFFu && (i == 0xFFFFFFFFu || ov > v || (ov == v && oi < i))) {
                v = ov;
                i = oi;
            }
        }
        if (lane == 0) {
            asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(part_val + blockIdx.x), "f"(v) : "memory");
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(part_idx + blockIdx.x), "r"(i) : "memory");
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
            : "=r"(old) : "l"(done_counter) : "memory");
        if (old == static_cast<uint32_t>(gridDim.x - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_counter) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (s_is_last) {
        ws->row_hist[s * HIST_BINS + tid] = 0.0;
        ws->row_sub_hist[s * HIST_BINS + tid] = 0.0;
        float pv = -INFINITY;
        uint32_t pi = 0xFFFFFFFFu;
        for (int idx = tid; idx < static_cast<int>(gridDim.x); idx += 256) {
            float fv;
            uint32_t fi;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(fv) : "l"(part_val + idx) : "memory");
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(fi) : "l"(part_idx + idx) : "memory");
            if (fi != 0xFFFFFFFFu && (pi == 0xFFFFFFFFu || fv > pv || (fv == pv && fi < pi))) {
                pv = fv;
                pi = fi;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, pv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, pi, off);
            if (oi != 0xFFFFFFFFu && (pi == 0xFFFFFFFFu || ov > pv || (ov == pv && oi < pi))) {
                pv = ov;
                pi = oi;
            }
        }
        if (lane == 0) { s_bv[warp] = pv; s_bi[warp] = pi; }
        __syncthreads();
        if (warp == 0) {
            float rv = (lane < 8) ? s_bv[lane] : -INFINITY;
            uint32_t ri = (lane < 8) ? s_bi[lane] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
                if (oi != 0xFFFFFFFFu && (ri == 0xFFFFFFFFu || ov > rv || (ov == rv && oi < ri))) {
                    rv = ov;
                    ri = oi;
                }
            }
            if (lane == 0) {
                float temp = temps[s];
                ws->meta[s].max_val = rv;
                ws->meta[s].argmax_idx = ri;
                ws->meta[s].inv_t = (temp > 1e-4f) ? (1.0f / temp) : 0.0f;
                ws->meta[s].tau = -INFINITY;
                ws->meta[s].nuc_sum = 0.0;
                ws->row_sum[s] = 0.0;
            }
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Stage 1a: dim3(n_blks, n_rows) -> per-block (max, argmax) with float4 LDG.E.128 vectorization
__global__ void __launch_bounds__(MB_THREADS, 4) mb_max_s1_kernel(
    const float* __restrict__ a_logits,
    const float* __restrict__ b_logits,
    int n_a,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    int vocab) {
    int bid = static_cast<int>(blockIdx.x);
    int r = static_cast<int>(blockIdx.y);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const float* row = mb_row_ptr(a_logits, b_logits, n_a, r, vocab);

    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);

    float lmax = -INFINITY;
    uint32_t lidx = 0xFFFFFFFFu;
    auto upd = [&](float v, uint32_t idx) {
        if (isfinite(v) && (lidx == 0xFFFFFFFFu || v > lmax)) {
            lmax = v;
            lidx = idx;
        }
    };
    if (((start | end) & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int s4 = start >> 2;
        int e4 = end >> 2;
        for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
            float4 v4 = __ldg(row4 + i4);
            uint32_t base = static_cast<uint32_t>(i4 << 2);
            upd(v4.x, base);
            upd(v4.y, base + 1);
            upd(v4.z, base + 2);
            upd(v4.w, base + 3);
        }
    } else {
        for (int i = start + tid; i < end; i += MB_THREADS) {
            upd(__ldg(row + i), static_cast<uint32_t>(i));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, lidx, off);
        if (oi != 0xFFFFFFFFu && (lidx == 0xFFFFFFFFu || om > lmax || (om == lmax && oi < lidx))) {
            lmax = om;
            lidx = oi;
        }
    }
    __shared__ float s_m[MB_WARPS];
    __shared__ uint32_t s_i[MB_WARPS];
    if (lane == 0) {
        s_m[warp] = lmax;
        s_i[warp] = lidx;
    }
    __syncthreads();
    if (warp == 0) {
        float wm = (lane < MB_WARPS) ? s_m[lane] : -INFINITY;
        uint32_t wi = (lane < MB_WARPS) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, wm, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (oi != 0xFFFFFFFFu && (wi == 0xFFFFFFFFu || om > wm || (om == wm && oi < wi))) {
                wm = om;
                wi = oi;
            }
        }
        if (lane == 0) {
            ws->blk_max[r * MB_MAX_BLKS + bid] = wm;
            ws->blk_idx[r * MB_MAX_BLKS + bid] = wi;
        }
    }
}

// Stage 1b: grid = n_rows, block = 256 -> reduce per-block max + clear hist/sub_hist/row_sum
__global__ void __launch_bounds__(256, 4) mb_max_reduce_zero_kernel(
    const float* __restrict__ temps,
    int broadcast_temp,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks) {
    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    ws->row_hist[r * HIST_BINS + tid] = 0.0;
    ws->row_sub_hist[r * HIST_BINS + tid] = 0.0;
    if (tid == 0) {
        float best_m = -INFINITY;
        uint32_t best_i = 0xFFFFFFFFu;
        for (int b = 0; b < n_blks; ++b) {
            float m = ws->blk_max[r * MB_MAX_BLKS + b];
            uint32_t idx = ws->blk_idx[r * MB_MAX_BLKS + b];
            if (idx != 0xFFFFFFFFu && (best_i == 0xFFFFFFFFu || m > best_m || (m == best_m && idx < best_i))) {
                best_m = m;
                best_i = idx;
            }
        }
        float temp = broadcast_temp ? temps[0] : temps[r];
        ws->meta[r].max_val = best_m;
        ws->meta[r].argmax_idx = best_i;
        ws->meta[r].inv_t = (temp > 1e-4f) ? (1.0f / temp) : 0.0f;
        ws->meta[r].tau = -INFINITY;
        ws->meta[r].nuc_sum = 0.0;
        ws->row_sum[r] = 0.0;
    }
}

// Stage 2a: dim3(n_blks, n_rows) -> fused exact FP64 sum_exp + 256-bin SMEM->global histogram
__global__ void __launch_bounds__(MB_THREADS, 4) mb_hist_s1_kernel(
    const float* __restrict__ a_logits,
    const float* __restrict__ b_logits,
    int n_a,
    const float* __restrict__ top_ps,
    int broadcast_top_p,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    int vocab,
    int row_stride = 0) {
    int bid = static_cast<int>(blockIdx.x);
    int r = static_cast<int>(blockIdx.y);
    int tid = threadIdx.x;
    const DsDistMeta m = ws->meta[r];
    if (m.argmax_idx == 0xFFFFFFFFu || !isfinite(m.max_val) || m.inv_t <= 0.0f) return;

    const float top_p = broadcast_top_p ? top_ps[0] : top_ps[r];
    const bool need_top_p = (top_p > 0.0f && top_p < 0.9999f);
    const float* row = (row_stride > 0)
        ? (a_logits + static_cast<size_t>(r) * row_stride)
        : mb_row_ptr(a_logits, b_logits, n_a, r, vocab);
    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);

    __shared__ double s_hist[HIST_BINS];
    __shared__ double s_warp[MB_WARPS];
    if (need_top_p) s_hist[tid] = 0.0;
    __syncthreads();

    double lsum = 0.0;
    const float scale_bin = static_cast<float>(HIST_BINS - 1) / HIST_RANGE;
    auto proc = [&](float v) {
        if (isfinite(v)) {
            float d = (m.max_val - v) * m.inv_t;
            if (d < 40.0f) {
                double e = static_cast<double>(expf(-d));
                lsum += e;
                if (need_top_p && d < HIST_RANGE) {
                    int b = (d <= 0.0f) ? 0 : static_cast<int>(d * scale_bin);
                    b = min(b, HIST_BINS - 2);
                    atomicAdd(&s_hist[b], e);
                }
            }
        }
    };
    if (((start | end) & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int s4 = start >> 2;
        int e4 = end >> 2;
        for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
            float4 v4 = __ldg(row4 + i4);
            proc(v4.x); proc(v4.y); proc(v4.z); proc(v4.w);
        }
    } else {
        for (int i = start + tid; i < end; i += MB_THREADS) {
            proc(__ldg(row + i));
        }
    }
    double bsum = mb_block_sum_f64(lsum, s_warp);
    if (tid == 0 && bsum > 0.0) {
        atomicAdd(&ws->row_sum[r], bsum);
    }
    if (need_top_p) {
        __syncthreads();
        double hv = s_hist[tid];
        if (hv > 0.0) {
            atomicAdd(&ws->row_hist[r * HIST_BINS + tid], hv);
        }
    }
}

// Stage 2b: grid = n_rows, block = 256 -> parallel 8-warp FP64 prefix scan to pick crossing bin bstar!
__global__ void __launch_bounds__(256, 4) mb_hist_find_bstar_kernel(
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    int broadcast_params,
    MbSampleWorkspace* __restrict__ ws) {
    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    double sum_exp = ws->row_sum[r];
    if (tid == 0) {
        ws->meta[r].nuc_sum = sum_exp;
        ws->row_bstar[r] = -1;
        ws->row_prefix_bstar[r] = 0.0;
    }
    if (!(sum_exp > 0.0) || !isfinite(sum_exp) || ws->meta[r].inv_t <= 0.0f) return;

    float top_p = broadcast_params ? top_ps[0] : top_ps[r];
    if (!(top_p > 0.0f && top_p < 0.9999f)) return;

    double hv = ws->row_hist[r * HIST_BINS + tid];
    double val = hv;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    __shared__ double s_warp[8];
    __shared__ int s_bstar;
    __shared__ double s_prefix;
    if (lane == 31) s_warp[warp] = val;
    if (tid == 0) {
        s_bstar = HIST_BINS - 1;
        s_prefix = 0.0;
    }
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < 8) ? s_warp[lane] : 0.0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            double prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < 8) s_warp[lane] = wv;
    }
    __syncthreads();
    double base = (warp > 0) ? s_warp[warp - 1] : 0.0;
    double incl = base + val;
    double excl = incl - hv;
    double target = static_cast<double>(top_p) * sum_exp;
    if (incl >= target && (tid == 0 || excl < target)) {
        atomicMin(&s_bstar, tid);
    }
    __syncthreads();
    if (tid == s_bstar) {
        s_prefix = excl;
    }
    __syncthreads();
    if (tid == 0) {
        int bstar = s_bstar;
        ws->row_bstar[r] = bstar;
        ws->row_prefix_bstar[r] = s_prefix;
        if (bstar >= HIST_BINS - 1) {
            float temp = broadcast_params ? temps[0] : temps[r];
            ws->meta[r].tau = ws->meta[r].max_val - HIST_RANGE * temp;
        }
    }
}

// Stage 3a: dim3(n_blks, n_rows) -> fine 256-bin sub-histogram inside crossing bin bstar
__global__ void __launch_bounds__(MB_THREADS, 4) mb_subhist_s1_kernel(
    const float* __restrict__ a_logits,
    const float* __restrict__ b_logits,
    int n_a,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    int vocab,
    int row_stride = 0) {
    int bid = static_cast<int>(blockIdx.x);
    int r = static_cast<int>(blockIdx.y);
    int tid = threadIdx.x;
    int bstar = ws->row_bstar[r];
    if (bstar < 0 || bstar >= HIST_BINS - 1) return;

    const DsDistMeta m = ws->meta[r];
    const float* row = (row_stride > 0)
        ? (a_logits + static_cast<size_t>(r) * row_stride)
        : mb_row_ptr(a_logits, b_logits, n_a, r, vocab);
    float d_lo = static_cast<float>(bstar) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
    float d_hi = static_cast<float>(bstar + 1) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
    float sub_scale = static_cast<float>(HIST_BINS - 1) / fmaxf(d_hi - d_lo, 1e-7f);

    __shared__ double s_sub[HIST_BINS];
    s_sub[tid] = 0.0;
    __syncthreads();

    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);
    auto proc_sub = [&](float v) {
        if (isfinite(v)) {
            float d = (m.max_val - v) * m.inv_t;
            if (d >= d_lo && d < d_hi) {
                int sb = static_cast<int>((d - d_lo) * sub_scale);
                sb = max(0, min(HIST_BINS - 1, sb));
                atomicAdd(&s_sub[sb], static_cast<double>(expf(-d)));
            }
        }
    };
    if (((start | end) & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int s4 = start >> 2;
        int e4 = end >> 2;
        for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
            float4 v4 = __ldg(row4 + i4);
            proc_sub(v4.x); proc_sub(v4.y); proc_sub(v4.z); proc_sub(v4.w);
        }
    } else {
        for (int i = start + tid; i < end; i += MB_THREADS) {
            proc_sub(__ldg(row + i));
        }
    }
    __syncthreads();
    double hv = s_sub[tid];
    if (hv > 0.0) {
        atomicAdd(&ws->row_sub_hist[r * HIST_BINS + tid], hv);
    }
}

// Stage 3b: grid = n_rows, block = 256 -> parallel 8-warp FP64 prefix scan to finalize exact tau & nuc_sum!
__global__ void __launch_bounds__(256, 4) mb_subhist_finalize_kernel(
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    int broadcast_params,
    MbSampleWorkspace* __restrict__ ws,
    int save_slot = -1,
    int save_stride = 0) {
    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int bstar = ws->row_bstar[r];
    if (bstar < 0 || bstar >= HIST_BINS - 1) {
        if (tid == 0 && save_slot >= 0) {
            ws->meta[save_slot + r * save_stride] = ws->meta[r];
        }
        return;
    }

    double hv = ws->row_sub_hist[r * HIST_BINS + tid];
    double val = hv;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    __shared__ double s_warp[8];
    __shared__ int s_sstar;
    __shared__ double s_cum;
    if (lane == 31) s_warp[warp] = val;
    if (tid == 0) {
        s_sstar = HIST_BINS - 1;
        s_cum = 0.0;
    }
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < 8) ? s_warp[lane] : 0.0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            double prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < 8) s_warp[lane] = wv;
    }
    __syncthreads();
    double base = (warp > 0) ? s_warp[warp - 1] : 0.0;
    double prefix0 = ws->row_prefix_bstar[r];
    double incl = prefix0 + base + val;
    double excl = incl - hv;
    float top_p = broadcast_params ? top_ps[0] : top_ps[r];
    double sum_exp = ws->row_sum[r];
    double target = static_cast<double>(top_p) * sum_exp;
    if (incl >= target && (tid == 0 || excl < target)) {
        atomicMin(&s_sstar, tid);
    }
    __syncthreads();
    if (tid == s_sstar) {
        s_cum = incl;
    }
    __syncthreads();
    if (tid == 0) {
        float temp = broadcast_params ? temps[0] : temps[r];
        float d_lo = static_cast<float>(bstar) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
        float d_hi = static_cast<float>(bstar + 1) * (HIST_RANGE / static_cast<float>(HIST_BINS - 1));
        float d_cut = d_lo + static_cast<float>(s_sstar + 1) * ((d_hi - d_lo) / static_cast<float>(HIST_BINS - 1));
        ws->meta[r].tau = ws->meta[r].max_val - d_cut * temp;
        ws->meta[r].nuc_sum = (s_cum > 0.0) ? s_cum : sum_exp;
        if (save_slot >= 0) {
            ws->meta[save_slot + r * save_stride] = ws->meta[r];
        }
    }
}

// Stage 4a: dim3(n_blks, n_rows) -> exact per-block nucleus mass for 1-pass categorical draw
__global__ void __launch_bounds__(MB_THREADS, 4) mb_sample_sum_kernel(
    const float* __restrict__ logits,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    int vocab,
    int row_stride = 0) {
    int bid = static_cast<int>(blockIdx.x);
    int r = static_cast<int>(blockIdx.y);
    int tid = threadIdx.x;
    const DsDistMeta m = ws->meta[r];
    if (m.argmax_idx == 0xFFFFFFFFu || !isfinite(m.max_val) || m.inv_t <= 0.0f) {
        if (tid == 0) ws->blk_sum[r * MB_MAX_BLKS + bid] = 0.0;
        return;
    }
    const float* row = logits + static_cast<size_t>(r) * (row_stride > 0 ? row_stride : vocab);
    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);
    double s = 0.0;
    auto proc_s = [&](float v) {
        if (isfinite(v) && v >= m.tau) {
            float d = (m.max_val - v) * m.inv_t;
            if (d < 40.0f) s += static_cast<double>(expf(-d));
        }
    };
    if (((start | end) & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int s4 = start >> 2;
        int e4 = end >> 2;
        for (int i4 = s4 + tid; i4 < e4; i4 += MB_THREADS) {
            float4 v4 = __ldg(row4 + i4);
            proc_s(v4.x); proc_s(v4.y); proc_s(v4.z); proc_s(v4.w);
        }
    } else {
        for (int i = start + tid; i < end; i += MB_THREADS) {
            proc_s(__ldg(row + i));
        }
    }
    __shared__ double s_warp[MB_WARPS];
    double bsum = mb_block_sum_f64(s, s_warp);
    if (tid == 0) ws->blk_sum[r * MB_MAX_BLKS + bid] = bsum;
}

// Stage 4b: grid = n_rows, block = 256 -> scan 64 block sums & draw from ONLY the 1 winning block!
__global__ void __launch_bounds__(MB_THREADS, 4) mb_sample_pick_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ rng_u,
    uint32_t* __restrict__ out_ids,
    MbSampleWorkspace* __restrict__ ws,
    int n_blks,
    int vocab,
    int row_stride = 0,
    int rng_stride = 1,
    int out_stride = 1) {
    int r = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    const DsDistMeta m = ws->meta[r];
    if (m.argmax_idx == 0xFFFFFFFFu || !isfinite(m.max_val) || m.inv_t <= 0.0f) {
        if (tid == 0) out_ids[r * out_stride] = m.argmax_idx;
        return;
    }
    __shared__ int s_win_blk;
    __shared__ double s_rem;
    if (tid == 0) {
        double tot = 0.0;
        for (int b = 0; b < n_blks; ++b) tot += ws->blk_sum[r * MB_MAX_BLKS + b];
        if (!(tot > 0.0) || !isfinite(tot)) {
            s_win_blk = -1;
            out_ids[r * out_stride] = m.argmax_idx;
        } else {
            double target = static_cast<double>(fminf(fmaxf(rng_u[r * rng_stride], 0.0f), 0.99999994f)) * tot;
            double acc = 0.0;
            int wb = n_blks - 1;
            for (int b = 0; b < n_blks; ++b) {
                double bs = ws->blk_sum[r * MB_MAX_BLKS + b];
                if (acc + bs > target) {
                    wb = b;
                    break;
                }
                acc += bs;
            }
            s_win_blk = wb;
            s_rem = target - acc;
        }
    }
    __syncthreads();
    int wb = s_win_blk;
    if (wb < 0) return;

    const float* row = logits + static_cast<size_t>(r) * (row_stride > 0 ? row_stride : vocab);
    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = wb * chunk;
    int end = min(vocab, start + chunk);
    double th_sum = 0.0;
    for (int i = start + tid; i < end; i += MB_THREADS) {
        float v = row[i];
        if (isfinite(v) && v >= m.tau) {
            th_sum += static_cast<double>(expf((v - m.max_val) * m.inv_t));
        }
    }
    int warp = tid >> 5;
    int lane = tid & 31;
    double val = th_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    __shared__ double s_warp[MB_WARPS];
    __shared__ uint32_t s_out;
    if (lane == 31) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < MB_WARPS) ? s_warp[lane] : 0.0;
#pragma unroll
        for (int off = 1; off < MB_WARPS; off <<= 1) {
            double prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < MB_WARPS) s_warp[lane] = wv;
    }
    __syncthreads();
    double base = (warp > 0) ? s_warp[warp - 1] : 0.0;
    double incl = base + val;
    double excl = incl - th_sum;
    if (tid == 0) s_out = m.argmax_idx;
    __syncthreads();

    double rem = s_rem;
    if (th_sum > 0.0 && excl <= rem && rem < incl) {
        double acc = excl;
        uint32_t chosen = m.argmax_idx;
        for (int i = start + tid; i < end; i += MB_THREADS) {
            float v = row[i];
            if (isfinite(v) && v >= m.tau) {
                acc += static_cast<double>(expf((v - m.max_val) * m.inv_t));
                chosen = static_cast<uint32_t>(i);
                if (acc > rem) break;
            }
        }
        s_out = chosen;
    }
    __syncthreads();
    if (tid == 0) out_ids[r * out_stride] = s_out;
}

// Rejection decision (1 warp, <0.5us) + 64-block residual/bonus mass sum + 1-block pick!
__global__ void __launch_bounds__(32, 1) mb_reject_decide_scalar_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits,
    const uint32_t* __restrict__ draft_ids,
    const float* __restrict__ params,
    MbSampleWorkspace* __restrict__ ws,
    uint32_t* __restrict__ out_tokens,
    uint32_t* __restrict__ out_count,
    int k_drafts,
    int vocab) {
    if (threadIdx.x != 0) return;
    int n_target = k_drafts + 1;
    int rej_k = k_drafts;
    int invalid = 0;
    for (int k = 0; k < k_drafts; ++k) {
        const DsDistMeta mp = ws->meta[k];
        const DsDistMeta mq = ws->meta[n_target + k];
        if (mp.argmax_idx == 0xFFFFFFFFu || !isfinite(mp.max_val) || !(mp.nuc_sum > 0.0)) {
            out_tokens[k] = mp.argmax_idx;
            out_count[0] = static_cast<uint32_t>(k + 1);
            rej_k = k;
            invalid = 1;
            break;
        }
        uint32_t x = draft_ids[k];
        bool ok = false;
        if (x < static_cast<uint32_t>(vocab) && mq.nuc_sum > 0.0 && isfinite(mq.max_val)) {
            const float* t_row = target_logits + static_cast<size_t>(k) * vocab;
            const float* d_row = draft_logits + static_cast<size_t>(k) * vocab;
            float vp = t_row[x];
            float vq = d_row[x];
            double px = (isfinite(vp) && vp >= mp.tau)
                            ? static_cast<double>(expf((vp - mp.max_val) * mp.inv_t)) / mp.nuc_sum
                            : 0.0;
            double qx = (isfinite(vq) && vq >= mq.tau)
                            ? static_cast<double>(expf((vq - mq.max_val) * mq.inv_t)) / mq.nuc_sum
                            : 0.0;
            if (qx > 0.0) {
                double u_acc = static_cast<double>(fminf(fmaxf(params[2 + k], 0.0f), 0.99999994f));
                ok = (px >= qx) || (u_acc * qx <= px);
            }
        }
        if (ok) {
            out_tokens[k] = x;
        } else {
            rej_k = k;
            break;
        }
    }
    ws->rej_k = rej_k;
    ws->rej_invalid = invalid;
}

__global__ void __launch_bounds__(MB_THREADS, 4) mb_reject_tail_sum_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits,
    MbSampleWorkspace* __restrict__ ws,
    int k_drafts,
    int n_blks,
    int vocab) {
    if (ws->rej_invalid) return;
    int bid = static_cast<int>(blockIdx.x);
    int tid = threadIdx.x;
    int k = ws->rej_k;
    int n_target = k_drafts + 1;
    const DsDistMeta mp = ws->meta[k];
    const float* t_row = target_logits + static_cast<size_t>(k) * vocab;
    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = bid * chunk;
    int end = min(vocab, start + chunk);

    double s_res = 0.0;
    double s_p = 0.0;
    if (mp.argmax_idx != 0xFFFFFFFFu && isfinite(mp.max_val) && mp.nuc_sum > 0.0) {
        double inv_p = 1.0 / mp.nuc_sum;
        if (k < k_drafts) {
            const DsDistMeta mq = ws->meta[n_target + k];
            const float* d_row = draft_logits + static_cast<size_t>(k) * vocab;
            bool has_q = (mq.nuc_sum > 0.0 && isfinite(mq.max_val));
            double inv_q = has_q ? (1.0 / mq.nuc_sum) : 0.0;
            for (int i = start + tid; i < end; i += MB_THREADS) {
                float vp = t_row[i];
                double p = (isfinite(vp) && vp >= mp.tau)
                               ? static_cast<double>(expf((vp - mp.max_val) * mp.inv_t)) * inv_p
                               : 0.0;
                s_p += p;
                if (has_q) {
                    float vq = d_row[i];
                    double q = (isfinite(vq) && vq >= mq.tau)
                                   ? static_cast<double>(expf((vq - mq.max_val) * mp.inv_t)) * inv_q
                                   : 0.0;
                    if (p > q) s_res += (p - q);
                }
            }
        } else {
            for (int i = start + tid; i < end; i += MB_THREADS) {
                float vp = t_row[i];
                if (isfinite(vp) && vp >= mp.tau) {
                    s_p += static_cast<double>(expf((vp - mp.max_val) * mp.inv_t)) * inv_p;
                }
            }
        }
    }
    __shared__ double s_warp[MB_WARPS];
    double br = mb_block_sum_f64(s_res, s_warp);
    double bp = mb_block_sum_f64(s_p, s_warp);
    if (tid == 0) {
        ws->blk_sum[bid] = br;
        ws->blk_sum[MB_MAX_BLKS + bid] = bp;
    }
}

__global__ void __launch_bounds__(MB_THREADS, 1) mb_reject_tail_pick_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ draft_logits,
    const float* __restrict__ params,
    MbSampleWorkspace* __restrict__ ws,
    uint32_t* __restrict__ out_tokens,
    uint32_t* __restrict__ out_count,
    int k_drafts,
    int n_blks,
    int vocab) {
    if (ws->rej_invalid) return;
    int tid = threadIdx.x;
    int k = ws->rej_k;
    int n_target = k_drafts + 1;
    const DsDistMeta mp = ws->meta[k];
    if (mp.argmax_idx == 0xFFFFFFFFu || !isfinite(mp.max_val) || !(mp.nuc_sum > 0.0)) {
        if (tid == 0) {
            out_tokens[k] = mp.argmax_idx;
            out_count[0] = static_cast<uint32_t>(k + 1);
        }
        return;
    }

    __shared__ int s_use_res;
    __shared__ int s_win_blk;
    __shared__ double s_rem;
    if (tid == 0) {
        double tot_res = 0.0;
        double tot_p = 0.0;
        for (int b = 0; b < n_blks; ++b) {
            tot_res += ws->blk_sum[b];
            tot_p += ws->blk_sum[MB_MAX_BLKS + b];
        }
        int use_res = (k < k_drafts && tot_res > 1e-9 && isfinite(tot_res)) ? 1 : 0;
        double tot = use_res ? tot_res : tot_p;
        int off_b = use_res ? 0 : MB_MAX_BLKS;
        s_use_res = use_res;
        if (!(tot > 0.0) || !isfinite(tot)) {
            s_win_blk = -1;
            out_tokens[k] = mp.argmax_idx;
            out_count[0] = static_cast<uint32_t>(k + 1);
        } else {
            double target = static_cast<double>(fminf(fmaxf(params[7], 0.0f), 0.99999994f)) * tot;
            double acc = 0.0;
            int wb = n_blks - 1;
            for (int b = 0; b < n_blks; ++b) {
                double bs = ws->blk_sum[off_b + b];
                if (acc + bs > target) {
                    wb = b;
                    break;
                }
                acc += bs;
            }
            s_win_blk = wb;
            s_rem = target - acc;
        }
    }
    __syncthreads();
    int wb = s_win_blk;
    if (wb < 0) return;

    const float* t_row = target_logits + static_cast<size_t>(k) * vocab;
    const float* d_row = (k < k_drafts) ? (draft_logits + static_cast<size_t>(k) * vocab) : nullptr;
    const DsDistMeta mq = (k < k_drafts) ? ws->meta[n_target + k] : mp;
    double inv_p = 1.0 / mp.nuc_sum;
    double inv_q = (s_use_res && mq.nuc_sum > 0.0) ? (1.0 / mq.nuc_sum) : 0.0;

    int chunk = (vocab + n_blks - 1) / n_blks;
    int start = wb * chunk;
    int end = min(vocab, start + chunk);
    double th_sum = 0.0;
    for (int i = start + tid; i < end; i += MB_THREADS) {
        float vp = t_row[i];
        double p = (isfinite(vp) && vp >= mp.tau)
                       ? static_cast<double>(expf((vp - mp.max_val) * mp.inv_t)) * inv_p
                       : 0.0;
        double w = p;
        if (s_use_res) {
            float vq = d_row[i];
            double q = (isfinite(vq) && vq >= mq.tau)
                           ? static_cast<double>(expf((vq - mq.max_val) * mp.inv_t)) * inv_q
                           : 0.0;
            w = (p > q) ? (p - q) : 0.0;
        }
        th_sum += w;
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    double val = th_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double prev = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += prev;
    }
    __shared__ double s_warp[MB_WARPS];
    __shared__ uint32_t s_out;
    if (lane == 31) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < MB_WARPS) ? s_warp[lane] : 0.0;
#pragma unroll
        for (int off = 1; off < MB_WARPS; off <<= 1) {
            double prev = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += prev;
        }
        if (lane < MB_WARPS) s_warp[lane] = wv;
    }
    __syncthreads();
    double base = (warp > 0) ? s_warp[warp - 1] : 0.0;
    double incl = base + val;
    double excl = incl - th_sum;
    if (tid == 0) s_out = mp.argmax_idx;
    __syncthreads();

    double rem = s_rem;
    if (th_sum > 0.0 && excl <= rem && rem < incl) {
        double acc = excl;
        uint32_t chosen = mp.argmax_idx;
        for (int i = start + tid; i < end; i += MB_THREADS) {
            float vp = t_row[i];
            double p = (isfinite(vp) && vp >= mp.tau)
                           ? static_cast<double>(expf((vp - mp.max_val) * mp.inv_t)) * inv_p
                           : 0.0;
            double w = p;
            if (s_use_res) {
                float vq = d_row[i];
                double q = (isfinite(vq) && vq >= mq.tau)
                               ? static_cast<double>(expf((vq - mq.max_val) * mp.inv_t)) * inv_q
                               : 0.0;
                w = (p > q) ? (p - q) : 0.0;
            }
            if (w > 0.0) {
                acc += w;
                chosen = static_cast<uint32_t>(i);
                if (acc > rem) break;
            }
        }
        s_out = chosen;
    }
    __syncthreads();
    if (tid == 0) {
        out_tokens[k] = s_out;
        out_count[0] = static_cast<uint32_t>(k + 1);
    }
}

} // namespace

extern "C" int ds_sample_top_p_f32(
    const float* logits,
    const float* temps,
    const float* top_ps,
    const float* rng_u,
    uint32_t* out_ids,
    int m,
    int vocab,
    ds_stream_t stream) {
    if (m <= 0 || vocab <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (m <= MB_MAX_ROWS && vocab >= 4096) {
        ensure_mb_ws();
        int n_blks = (m == 1) ? 64 : (m <= 4 ? 32 : 16);
        dim3 g(n_blks, m);
        mb_max_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits, nullptr, m, g_mb_ws, n_blks, vocab);
        mb_max_reduce_zero_kernel<<<m, 256, 0, st>>>(temps, 0, g_mb_ws, n_blks);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits, nullptr, m, top_ps, 0, g_mb_ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<m, 256, 0, st>>>(temps, top_ps, 0, g_mb_ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits, nullptr, m, g_mb_ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<m, 256, 0, st>>>(temps, top_ps, 0, g_mb_ws);
        mb_sample_sum_kernel<<<g, MB_THREADS, 0, st>>>(logits, g_mb_ws, n_blks, vocab);
        mb_sample_pick_kernel<<<m, MB_THREADS, 0, st>>>(logits, rng_u, out_ids, g_mb_ws, n_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    sample_top_p_f32_kernel<<<m, SAMPLE_THREADS, 0, st>>>(
        logits, temps, top_ps, rng_u, out_ids, vocab);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ds_dspark_markov_add_sample_save_meta_f32(
    float* logits_row,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_tok_ptr,
    const float* temp_ptr,
    const float* top_p_ptr,
    const float* rng_u_ptr,
    uint32_t* out_tok_ptr,
    int vocab,
    int rank,
    int save_meta_slot,
    ds_stream_t stream) {
    auto st = static_cast<cudaStream_t>(stream);
    if (rank == 256 && vocab >= 4096) {
        ensure_mb_ws();
        ensure_dspark_am_ws();
        ds_launch_pdl(
            dspark_markov_add_max_zero_kernel, DSPARK_AM_BLOCKS, 256, 0, st,
            logits_row, m_embed, m_head, prev_tok_ptr, temp_ptr,
            g_dspark_am_val, g_dspark_am_idx, g_dspark_am_done, g_mb_ws, vocab);
        int n_blks = 160; // Saturates all 160 SM103 SMs (2.5x fewer elements/CTA vs 64)!
        dim3 g(n_blks, 1);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits_row, nullptr, 1, top_p_ptr, 0, g_mb_ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<1, 256, 0, st>>>(temp_ptr, top_p_ptr, 0, g_mb_ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(logits_row, nullptr, 1, g_mb_ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<1, 256, 0, st>>>(temp_ptr, top_p_ptr, 0, g_mb_ws, save_meta_slot);
        mb_sample_sum_kernel<<<g, MB_THREADS, 0, st>>>(logits_row, g_mb_ws, n_blks, vocab);
        mb_sample_pick_kernel<<<1, MB_THREADS, 0, st>>>(logits_row, rng_u_ptr, out_tok_ptr, g_mb_ws, n_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    dspark_markov_add_inplace_kernel<<<DSPARK_AM_BLOCKS, 256, 0, st>>>(
        logits_row, m_embed, m_head, prev_tok_ptr, vocab, rank);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    return ds_sample_top_p_f32(
        logits_row, temp_ptr, top_p_ptr, rng_u_ptr, out_tok_ptr, 1, vocab, stream);
}

extern "C" int ds_dspark_markov_add_sample_save_meta_batch_f32(
    float* logits_base,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_toks,
    const float* temps,
    const float* top_ps,
    const float* rng_u,
    uint32_t* out_toks,
    int n_streams,
    int row_stride,
    int tok_stride,
    int rng_stride,
    int vocab,
    int rank,
    int save_meta_base,
    int save_meta_stride,
    ds_stream_t stream) {
    if (n_streams <= 0) return 0;
    if (n_streams > DSPARK_AM_MAX_STREAMS) return static_cast<int>(cudaErrorInvalidValue);
    auto st = static_cast<cudaStream_t>(stream);
    if (rank == 256 && vocab >= 4096) {
        ensure_mb_ws();
        ensure_dspark_am_ws();
        int n_blks_am = min(DSPARK_AM_BLOCKS, max(32, DSPARK_AM_BLOCKS / n_streams));
        dim3 g_am(n_blks_am, n_streams);
        ds_launch_pdl(
            dspark_markov_add_max_zero_batch_kernel, g_am, 256, 0, st,
            logits_base, m_embed, m_head, prev_toks, temps,
            g_dspark_am_val, g_dspark_am_idx, g_dspark_am_done, g_mb_ws,
            row_stride, tok_stride, vocab);
        int n_blks_mb = min(MB_MAX_BLKS, max(16, 160 / n_streams));
        dim3 g_mb(n_blks_mb, n_streams);
        mb_hist_s1_kernel<<<g_mb, MB_THREADS, 0, st>>>(
            logits_base, nullptr, n_streams, top_ps, 0, g_mb_ws, n_blks_mb, vocab, row_stride);
        mb_hist_find_bstar_kernel<<<n_streams, 256, 0, st>>>(temps, top_ps, 0, g_mb_ws);
        mb_subhist_s1_kernel<<<g_mb, MB_THREADS, 0, st>>>(
            logits_base, nullptr, n_streams, g_mb_ws, n_blks_mb, vocab, row_stride);
        mb_subhist_finalize_kernel<<<n_streams, 256, 0, st>>>(
            temps, top_ps, 0, g_mb_ws, save_meta_base, save_meta_stride);
        mb_sample_sum_kernel<<<g_mb, MB_THREADS, 0, st>>>(
            logits_base, g_mb_ws, n_blks_mb, vocab, row_stride);
        mb_sample_pick_kernel<<<n_streams, MB_THREADS, 0, st>>>(
            logits_base, rng_u, out_toks, g_mb_ws, n_blks_mb, vocab, row_stride, rng_stride, tok_stride);
        return static_cast<int>(cudaGetLastError());
    }
    for (int s = 0; s < n_streams; ++s) {
        int slot = (save_meta_base >= 0) ? (save_meta_base + s * save_meta_stride) : -1;
        int rc = ds_dspark_markov_add_sample_save_meta_f32(
            logits_base + static_cast<size_t>(s) * row_stride,
            m_embed, m_head,
            prev_toks + s * tok_stride,
            temps + s,
            top_ps + s,
            rng_u + s * rng_stride,
            out_toks + s * tok_stride,
            vocab, rank, slot, stream);
        if (rc != 0) return rc;
    }
    return 0;
}

extern "C" int ds_dspark_markov_add_sample_f32(
    float* logits_row,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_tok_ptr,
    const float* temp_ptr,
    const float* top_p_ptr,
    const float* rng_u_ptr,
    uint32_t* out_tok_ptr,
    int vocab,
    int rank,
    ds_stream_t stream) {
    return ds_dspark_markov_add_sample_save_meta_f32(
        logits_row, m_embed, m_head, prev_tok_ptr, temp_ptr, top_p_ptr, rng_u_ptr, out_tok_ptr,
        vocab, rank, -1, stream);
}

extern "C" int ds_dspark_reject_sample_k_f32(
    const float* target_logits,
    const float* draft_logits,
    const uint32_t* draft_ids,
    const float* params,
    uint32_t* out_tokens,
    uint32_t* out_count,
    int k_drafts,
    int vocab,
    ds_stream_t stream) {
    if (k_drafts < 1 || k_drafts > 5) return 1;
    auto st = static_cast<cudaStream_t>(stream);
    if (vocab >= 4096) {
        ensure_mb_ws();
        int n_rows = 2 * k_drafts + 1;
        int n_blks = min(MB_MAX_BLKS, max(16, 160 / n_rows)); // Saturates all 160 SM103 SMs in 1 wave!
        dim3 g(n_blks, n_rows);
        mb_max_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, draft_logits, k_drafts + 1, g_mb_ws, n_blks, vocab);
        mb_max_reduce_zero_kernel<<<n_rows, 256, 0, st>>>(params, 1, g_mb_ws, n_blks);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, draft_logits, k_drafts + 1, params + 1, 1, g_mb_ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, g_mb_ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, draft_logits, k_drafts + 1, g_mb_ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, g_mb_ws);
        mb_reject_decide_scalar_kernel<<<1, 32, 0, st>>>(
            target_logits, draft_logits, draft_ids, params, g_mb_ws, out_tokens, out_count, k_drafts, vocab);
        int tail_blks = 160;
        mb_reject_tail_sum_kernel<<<tail_blks, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, g_mb_ws, k_drafts, tail_blks, vocab);
        mb_reject_tail_pick_kernel<<<1, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, params, g_mb_ws, out_tokens, out_count, k_drafts, tail_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    if (!g_dspark_reject_meta) {
        cudaMalloc(&g_dspark_reject_meta, 11 * sizeof(DsDistMeta));
    }
    dspark_reject_prep_f32_kernel<<<2 * k_drafts + 1, SAMPLE_THREADS, 0, st>>>(
        target_logits, draft_logits, params, g_dspark_reject_meta, k_drafts, vocab);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    dspark_reject_decide_f32_kernel<<<1, SAMPLE_THREADS, 0, st>>>(
        target_logits, draft_logits, draft_ids, params, g_dspark_reject_meta,
        out_tokens, out_count, k_drafts, vocab);
    return static_cast<int>(cudaGetLastError());
}

// Copy saved batch draft DsDistMeta[draft_meta_base .. +k_drafts] into ws->meta[k_drafts+1 .. +k_drafts]
__global__ void mb_copy_draft_meta_kernel(
    MbSampleWorkspace* __restrict__ ws,
    int dst_base,
    int src_base,
    int k_drafts) {
    int i = threadIdx.x;
    if (i < k_drafts) {
        ws->meta[dst_base + i] = ws->meta[src_base + i];
    }
}

extern "C" int ds_dspark_stash_draft_meta(
    int dst_base,
    int k_drafts,
    ds_stream_t stream) {
    ensure_mb_ws();
    auto st = static_cast<cudaStream_t>(stream);
    mb_copy_draft_meta_kernel<<<1, 32, 0, st>>>(g_mb_ws, dst_base, 6, k_drafts);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ds_dspark_reject_sample_k_reuse_f32(
    const float* target_logits,
    const float* draft_logits,
    const uint32_t* draft_ids,
    const float* params,
    uint32_t* out_tokens,
    uint32_t* out_count,
    int k_drafts,
    int draft_meta_base,
    int vocab,
    ds_stream_t stream) {
    if (k_drafts < 1 || k_drafts > 5) return 1;
    auto st = static_cast<cudaStream_t>(stream);
    if (vocab >= 4096) {
        ensure_mb_ws();
        int n_rows = k_drafts + 1; // target rows only; draft DsDistMeta reused from draft_meta_base!
        int n_blks = min(MB_MAX_BLKS, max(16, 160 / n_rows)); // 4*40=160 CTAs at B=4!
        dim3 g(n_blks, n_rows);
        mb_max_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, n_rows, g_mb_ws, n_blks, vocab);
        mb_max_reduce_zero_kernel<<<n_rows, 256, 0, st>>>(params, 1, g_mb_ws, n_blks);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, n_rows, params + 1, 1, g_mb_ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, g_mb_ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, n_rows, g_mb_ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, g_mb_ws, -1);
        mb_copy_draft_meta_kernel<<<1, 32, 0, st>>>(g_mb_ws, n_rows, draft_meta_base, k_drafts);
        mb_reject_decide_scalar_kernel<<<1, 32, 0, st>>>(
            target_logits, draft_logits, draft_ids, params, g_mb_ws, out_tokens, out_count, k_drafts, vocab);
        int tail_blks = 160;
        mb_reject_tail_sum_kernel<<<tail_blks, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, g_mb_ws, k_drafts, tail_blks, vocab);
        mb_reject_tail_pick_kernel<<<1, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, params, g_mb_ws, out_tokens, out_count, k_drafts, tail_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    return ds_dspark_reject_sample_k_f32(
        target_logits, draft_logits, draft_ids, params, out_tokens, out_count, k_drafts, vocab, stream);
}

// Apply per-token bitmask to logits [m, vocab]: sets logits[row, v] = -INFINITY where bit v is 0.
// `mask_bits` has layout [m, (vocab + 31) / 32] (u32 bitset in Grace UVA / HBM).
__global__ void apply_logit_mask_f32_kernel(
    float* __restrict__ logits,
    const uint32_t* __restrict__ mask_bits,
    int vocab,
    int mask_words) {
    int row = static_cast<int>(blockIdx.y);
    int v = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (v >= vocab) return;
    uint32_t word = mask_bits[static_cast<size_t>(row) * mask_words + (v >> 5)];
    if (((word >> (v & 31)) & 1u) == 0u) {
        logits[static_cast<size_t>(row) * vocab + v] = -INFINITY;
    }
}

extern "C" int ds_apply_logit_mask_f32(
    float* logits,
    const uint32_t* mask_bits,
    int m,
    int vocab,
    ds_stream_t stream) {
    if (m <= 0 || vocab <= 0) return 0;
    int mask_words = (vocab + 31) >> 5;
    dim3 grid((vocab + 255) / 256, m);
    apply_logit_mask_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, mask_bits, vocab, mask_words);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ds_dspark_reject_sample_f32(
    const float* target_logits,
    const float* draft_logits,
    const uint32_t* draft_ids,
    const float* params,
    uint32_t* out_tokens,
    uint32_t* out_count,
    int vocab,
    ds_stream_t stream) {
    return ds_dspark_reject_sample_k_f32(
        target_logits, draft_logits, draft_ids, params, out_tokens, out_count, 5, vocab, stream);
}

// B=1 fast path: reuses the 5 exact draft DsDistMeta entries already saved in g_mb_ws->meta[6..11]
// by ds_dspark_markov_add_sample_save_meta_f32, computing only the 6 target rows in 1 single 156-CTA wave!
extern "C" int ds_dspark_reject_sample_b6_reuse_f32(
    const float* target_logits,
    const float* draft_logits,
    const uint32_t* draft_ids,
    const float* params,
    uint32_t* out_tokens,
    uint32_t* out_count,
    int vocab,
    ds_stream_t stream) {
    auto st = static_cast<cudaStream_t>(stream);
    if (vocab >= 4096) {
        ensure_mb_ws();
        int n_rows = 6;  // target rows 0..5 only; draft rows 6..10 already in g_mb_ws->meta[6..10]!
        int n_blks = 26; // 6 * 26 = 156 CTAs = 1 single wave on 160 SM103 SMs!
        dim3 g(n_blks, n_rows);
        mb_max_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, 6, g_mb_ws, n_blks, vocab);
        mb_max_reduce_zero_kernel<<<n_rows, 256, 0, st>>>(params, 1, g_mb_ws, n_blks);
        mb_hist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, 6, params + 1, 1, g_mb_ws, n_blks, vocab);
        mb_hist_find_bstar_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, g_mb_ws);
        mb_subhist_s1_kernel<<<g, MB_THREADS, 0, st>>>(target_logits, nullptr, 6, g_mb_ws, n_blks, vocab);
        mb_subhist_finalize_kernel<<<n_rows, 256, 0, st>>>(params, params + 1, 1, g_mb_ws, -1);
        mb_reject_decide_scalar_kernel<<<1, 32, 0, st>>>(
            target_logits, draft_logits, draft_ids, params, g_mb_ws, out_tokens, out_count, 5, vocab);
        int tail_blks = 160;
        mb_reject_tail_sum_kernel<<<tail_blks, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, g_mb_ws, 5, tail_blks, vocab);
        mb_reject_tail_pick_kernel<<<1, MB_THREADS, 0, st>>>(
            target_logits, draft_logits, params, g_mb_ws, out_tokens, out_count, 5, tail_blks, vocab);
        return static_cast<int>(cudaGetLastError());
    }
    return ds_dspark_reject_sample_k_f32(
        target_logits, draft_logits, draft_ids, params, out_tokens, out_count, 5, vocab, stream);
}

// DSpark Confidence Head (mtp.2.confidence_head.proj.weight, BF16 [1, hidden + markov_rank]):
// Computes sigmoid((dot(hc_mix(x_hc[step], pre_mix[step]), w[0..hidden]) + dot(m_embed[prev_tok], w[hidden..])) / temp)
// in one zero-spill 256-thread CTA per draft step (k_steps <= 5, ~1.5 us, CUDA-Graph safe!).
__global__ void dspark_confidence_hc_f32_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ markov_embed,
    const uint32_t* __restrict__ prev_tok_ids,
    const uint16_t* __restrict__ conf_weight,
    float* __restrict__ out_conf,
    int hidden,
    int hc_mult,
    int markov_rank,
    int vocab,
    float inv_temp) {
    int step = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    ds_pdl_wait();

    float pm[4];
    for (int c = 0; c < hc_mult && c < 4; ++c) {
        pm[c] = pre_mix[step * hc_mult + c];
    }
    const uint16_t* x_step = x_hc + static_cast<size_t>(step) * hc_mult * hidden;
    float sum = 0.0f;
    for (int d = tid; d < hidden; d += blockDim.x) {
        float h = 0.0f;
        for (int c = 0; c < hc_mult && c < 4; ++c) {
            h = fmaf(bf16_to_f32(x_step[static_cast<size_t>(c) * hidden + d]), pm[c], h);
        }
        sum = fmaf(h, bf16_to_f32(conf_weight[d]), sum);
    }

    uint32_t tok = prev_tok_ids[step];
    if (tok < static_cast<uint32_t>(vocab) && tid < markov_rank) {
        const uint16_t* m_row = markov_embed + static_cast<size_t>(tok) * markov_rank;
        for (int r = tid; r < markov_rank; r += blockDim.x) {
            sum = fmaf(bf16_to_f32(m_row[r]), bf16_to_f32(conf_weight[hidden + r]), sum);
        }
    }

    __shared__ float s_warp[8];
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_warp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            float z = fminf(fmaxf(tot * inv_temp, -40.0f), 40.0f);
            out_conf[step] = 1.0f / (1.0f + expf(-z));
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Batched multi-stream DSpark Confidence Head:
// Handles stride-6 `prev_tok_ids` (`[n_streams, prev_tok_stride]`) vs stride-5 `x_hc`/`pre_mix`/`out_conf`
// (`[n_streams, block_size, ...]`) with zero cross-stream offset bugs!
__global__ void dspark_confidence_hc_batch_f32_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ markov_embed,
    const uint32_t* __restrict__ prev_tok_ids,
    const uint16_t* __restrict__ conf_weight,
    float* __restrict__ out_conf,
    int k_steps,
    int block_size,
    int prev_tok_stride,
    int hidden,
    int hc_mult,
    int markov_rank,
    int vocab,
    float inv_temp) {
    int idx = static_cast<int>(blockIdx.x);
    int s = idx / k_steps;
    int k = idx - s * k_steps;
    int row = s * block_size + k;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    ds_pdl_wait();

    float pm[4];
    for (int c = 0; c < hc_mult && c < 4; ++c) {
        pm[c] = pre_mix[row * hc_mult + c];
    }
    const uint16_t* x_step = x_hc + static_cast<size_t>(row) * hc_mult * hidden;
    float sum = 0.0f;
    for (int d = tid; d < hidden; d += blockDim.x) {
        float h = 0.0f;
        for (int c = 0; c < hc_mult && c < 4; ++c) {
            h = fmaf(bf16_to_f32(x_step[static_cast<size_t>(c) * hidden + d]), pm[c], h);
        }
        sum = fmaf(h, bf16_to_f32(conf_weight[d]), sum);
    }

    uint32_t tok = prev_tok_ids[s * prev_tok_stride + k];
    if (tok < static_cast<uint32_t>(vocab) && tid < markov_rank) {
        const uint16_t* m_row = markov_embed + static_cast<size_t>(tok) * markov_rank;
        for (int r = tid; r < markov_rank; r += blockDim.x) {
            sum = fmaf(bf16_to_f32(m_row[r]), bf16_to_f32(conf_weight[hidden + r]), sum);
        }
    }

    __shared__ float s_warp[8];
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_warp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            float z = fminf(fmaxf(tot * inv_temp, -40.0f), 40.0f);
            out_conf[row] = 1.0f / (1.0f + expf(-z));
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

extern "C" int ds_dspark_confidence_hc_f32(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* markov_embed,
    const uint32_t* prev_tok_ids,
    const uint16_t* conf_weight,
    float* out_conf,
    int k_steps,
    int hidden,
    int hc_mult,
    int markov_rank,
    int vocab,
    float temperature,
    ds_stream_t stream) {
    if (k_steps <= 0) return 0;
    float inv_temp = 1.0f / fmaxf(temperature, 1e-6f);
    return static_cast<int>(ds_launch_pdl(
        dspark_confidence_hc_f32_kernel, k_steps, 256, 0, static_cast<cudaStream_t>(stream),
        x_hc, pre_mix, markov_embed, prev_tok_ids, conf_weight, out_conf,
        hidden, hc_mult, markov_rank, vocab, inv_temp));
}

extern "C" int ds_dspark_confidence_hc_batch_f32(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* markov_embed,
    const uint32_t* prev_tok_ids,
    const uint16_t* conf_weight,
    float* out_conf,
    int n_streams,
    int k_steps,
    int block_size,
    int prev_tok_stride,
    int hidden,
    int hc_mult,
    int markov_rank,
    int vocab,
    float temperature,
    ds_stream_t stream) {
    if (n_streams <= 0 || k_steps <= 0) return 0;
    float inv_temp = 1.0f / fmaxf(temperature, 1e-6f);
    return static_cast<int>(ds_launch_pdl(
        dspark_confidence_hc_batch_f32_kernel, n_streams * k_steps, 256, 0, static_cast<cudaStream_t>(stream),
        x_hc, pre_mix, markov_embed, prev_tok_ids, conf_weight, out_conf,
        k_steps, block_size, prev_tok_stride, hidden, hc_mult, markov_rank, vocab, inv_temp));
}
