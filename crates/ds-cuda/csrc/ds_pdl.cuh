#pragma once

#include <cuda_runtime.h>

// Blackwell SM103 / Hopper SM90+ Programmatic Dependent Launch (PDL) helpers.
//
// `ds_pdl_wait()` blocks the calling thread until all direct predecessor kernels
// in the stream have completed and their global memory writes are visible.
// Place strictly BEFORE reading any activation/input buffer produced by the
// predecessor kernel (index calculations, constant/weight pointer setup, and
// static weight preloads may safely execute before `ds_pdl_wait()`).
__device__ __forceinline__ void ds_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

// `ds_pdl_trigger()` signals that this CTA is ready for dependent kernels in
// the stream to begin launching and executing their pre-wait prologue
// concurrently with this kernel's tail wave.
// Place strictly AFTER all global writes of this thread/CTA are issued.
__device__ __forceinline__ void ds_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Launch a kernel with Programmatic Dependent Launch (PDL) enabled via
// `cudaLaunchKernelEx` + `cudaLaunchAttributeProgrammaticStreamSerialization`.
// Compatible with both normal stream execution and CUDA Graph capture/replay.
template <typename KernelFunc, typename... Args>
inline cudaError_t ds_launch_pdl(
    KernelFunc kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    Args... args) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem_bytes;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;

    return cudaLaunchKernelEx(&config, kernel, args...);
}
