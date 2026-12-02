#pragma once

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Fast UE8M0 (float8_e8m0fnu) -> float via single integer shift
__device__ __forceinline__ float ue8m0_to_f32(uint8_t b) {
    if (b == 0xFF) return 0.0f;
    if (b == 0) return __uint_as_float(1u << 23) * 0.5f;
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

// Native Blackwell SM103 hardware FP8x2 E4M3 -> float2 (single cvt.rn.f16x2.e4m3x2 instruction!)
__device__ __forceinline__ float2 fp8x2_e4m3_to_float2(uint16_t packed) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
    return __half22float2(*reinterpret_cast<__half2*>(&h2));
}

// Native Blackwell SM103 hardware FP4x2 E2M1 -> float2 (single cvt.rn.f16x2.e2m1x2 instruction!)
// Low nibble -> .x (even k), high nibble -> .y (odd k), matching PyTorch float4_e2m1fn_x2.
__device__ __forceinline__ float2 fp4x2_e2m1_to_float2(uint8_t packed) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
    return __half22float2(*reinterpret_cast<__half2*>(&h2));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(&bits);
    return __bfloat162float(v);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 v = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&v);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

static constexpr uint32_t DS_INVALID_TOKEN_ID = 0xFFFFFFFFu;

// Shared MoE grouped-route workspace layout (`group_ws`) used by
// ds_megakernel.cu, ds_moe.cu, and ds_quant_gemm.cu:
//   group_ws[0]                                                                     = num_u
//   group_ws[1 .. 1 + DS_MAX_MOE_GROUPS)                                            = u_exp[g]
//   group_ws[1 + DS_MAX_MOE_GROUPS .. 1 + 2 * DS_MAX_MOE_GROUPS)                    = u_cnt[g]
//   group_ws[1 + 2 * DS_MAX_MOE_GROUPS .. +DS_MAX_MOE_GROUPS * DS_MAX_TOKS_PER_GROUP) = u_pairs[g][p]
// Sized to 384 groups x 16 tokens/group = 6,913 i32s (caller allocates >= 8,192 i32s) so
// every routed pair up to MAX_RUNNER_TOKENS (64) x topk (6) = 384 is conserved with zero drops.
static constexpr int DS_MAX_MOE_GROUPS = 384;
static constexpr int DS_MAX_TOKS_PER_GROUP = 16;
static constexpr int DS_MOE_GROUP_WS_ELEMS =
    1 + 2 * DS_MAX_MOE_GROUPS + DS_MAX_MOE_GROUPS * DS_MAX_TOKS_PER_GROUP;

__device__ __forceinline__ bool ds_argmax_better(
    float cand_v, uint32_t cand_i, float cur_v, uint32_t cur_i) {
    if (cand_i == DS_INVALID_TOKEN_ID || !isfinite(cand_v)) return false;
    if (cur_i == DS_INVALID_TOKEN_ID) return true;
    return (cand_v > cur_v) || (cand_v == cur_v && cand_i < cur_i);
}
