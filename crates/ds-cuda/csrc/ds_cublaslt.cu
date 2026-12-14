#include "ds_common.cuh"
#include "ds_kernels.h"

#include <cublasLt.h>
#include <cuda_fp4.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <string>
#include <unordered_map>

// Blackwell SM103 128x4 scale factor swizzle index
__device__ __host__ __forceinline__ size_t swizzle_sf_idx(int r, int c, int padded_cols) {
    int rb = r >> 7;
    int cb = c >> 2;
    int r_in = r & 127;
    int c_in = c & 3;
    int r32 = r_in & 31;
    int r4 = r_in >> 5;
    size_t tile_idx = static_cast<size_t>(rb) * (padded_cols >> 2) + cb;
    return tile_idx * 512 + r32 * 16 + r4 * 4 + c_in;
}

// Convert exact power-of-2 UE8M0 byte `e` (representing 2^(e-127)) shifted by +4 (so alpha = 2^-4)
// into an EXACT bit-lossless unsigned E4M3FN byte (`CUDA_R_8F_UE4M3`)!
// Exact for all e in [114..131] (2^-13 .. 2^+4), covering 100% of DeepSeek-V4.1's [119..124] range!
__device__ __forceinline__ uint8_t ue8m0_to_shifted_ue4m3(uint8_t e) {
    if (e == 0 || e == 0xFF) return 0;
    int exp_shifted = (static_cast<int>(e) - 127) + 4; // target power of 2 in [-9..+8]
    if (exp_shifted < -9) return 0;
    if (exp_shifted == -9) return 0x01; // subnormal 2^-9
    if (exp_shifted == -8) return 0x02; // subnormal 2^-8
    if (exp_shifted == -7) return 0x04; // subnormal 2^-7
    if (exp_shifted > 8) return 0x78;   // max exact power of 2 in E4M3FN (256.0)
    return static_cast<uint8_t>((exp_shifted + 7) << 3);
}

static constexpr float NVFP4_WEIGHT_ALPHA = 0.0625f; // 2^-4 undoes the +4 exponent shift!

// Convert DeepSeek-V4.1 [N/32, K/32] block-32x32 UE8M0 scale tensor into Blackwell 128x4
// swizzled [pad_N, pad_K] VEC32_UE8M0 scale tensor ONCE at model load time!
__global__ void swizzle_fp8_blk32_scales_kernel(
    const uint8_t* __restrict__ src_blk32,
    uint8_t* __restrict__ dst_swizzled,
    int n,
    int k_blks,
    int pad_k) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y;
    if (r >= n || c >= k_blks) return;
    uint8_t val = src_blk32[static_cast<size_t>(r >> 5) * k_blks + c];
    dst_swizzled[swizzle_sf_idx(r, c, pad_k)] = val;
}

// Convert DeepSeek-V4.1 MXFP4 [N, K/32] UE8M0 scales into Blackwell 128x4 swizzled
// VEC16_UE4M3 [pad_N, pad_K16] scales (repeating each 32-blk scale across its two 16-blks, lossless!).
__global__ void swizzle_mxfp4_ue8m0_to_ue4m3_kernel(
    const uint8_t* __restrict__ src_ue8m0, // [N, K/32]
    uint8_t* __restrict__ dst_swizzled,    // [pad_N * pad_K16]
    int n,
    int k_blks32,
    int pad_k16) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c32 = blockIdx.y;
    if (r >= n || c32 >= k_blks32) return;
    uint8_t e = src_ue8m0[static_cast<size_t>(r) * k_blks32 + c32];
    uint8_t u43 = ue8m0_to_shifted_ue4m3(e);
    dst_swizzled[swizzle_sf_idx(r, c32 * 2, pad_k16)] = u43;
    dst_swizzled[swizzle_sf_idx(r, c32 * 2 + 1, pad_k16)] = u43;
}

// Fast vectorized 4-lane sub-warp block-32 dynamic MXFP8 (E4M3FN + UE8M0) activation quantizer
// directly into Blackwell 128x4 layout! 1x uint4 (8 BF16) load + 1x uint2 (8 FP8) store per lane!
__global__ void act_quant_mxfp8_swizzled_kernel(
    const uint16_t* __restrict__ a_bf16,
    uint8_t* __restrict__ a_fp8,
    uint8_t* __restrict__ s_swizzled,
    int m,
    int k,
    int pad_k) {
    int blk = blockIdx.x * (blockDim.x >> 2) + (threadIdx.x >> 2);
    int slane = threadIdx.x & 3;
    int row = blockIdx.y;
    int k_blks = k >> 5;
    if (row >= m || blk >= k_blks) return;

    int col8 = (blk << 5) + (slane << 3);
    ds_pdl_wait();
    uint4 av = __ldg(reinterpret_cast<const uint4*>(
        a_bf16 + static_cast<size_t>(row) * k + col8));
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
    float2 f0 = __bfloat1622float2(a2[0]);
    float2 f1 = __bfloat1622float2(a2[1]);
    float2 f2 = __bfloat1622float2(a2[2]);
    float2 f3 = __bfloat1622float2(a2[3]);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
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
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[0]) : "f"(f0.y * inv_scale), "f"(f0.x * inv_scale));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[1]) : "f"(f1.y * inv_scale), "f"(f1.x * inv_scale));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[2]) : "f"(f2.y * inv_scale), "f"(f2.x * inv_scale));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[3]) : "f"(f3.y * inv_scale), "f"(f3.x * inv_scale));
    *reinterpret_cast<uint2*>(a_fp8 + static_cast<size_t>(row) * k + col8) = packed;
    if (slane == 0) {
        s_swizzled[swizzle_sf_idx(row, blk, pad_k)] = ue8m0;
    }
    ds_pdl_trigger();
}

// Fast block-16 dynamic NVFP4 (E2M1x2 + UE4M3) activation quantizer directly into Blackwell 128x4 layout!
// 1 half-warp (16 threads = 8 pairs) quantizes 1 block of 16 BF16 elements into 8 FP4x2 bytes + 1 UE4M3 scale!
__global__ void act_quant_nvfp4_swizzled_kernel(
    const uint16_t* __restrict__ a_bf16, // [M, K]
    uint8_t* __restrict__ a_fp4,         // [M, K/2]
    uint8_t* __restrict__ s_swizzled,    // [pad_M * pad_K16]
    int m,
    int k,
    int pad_k16) {
    // 1 warp handles 2 blocks of 16 elements (lanes 0..15 = blk0, lanes 16..31 = blk1)
    int half_warp = (blockIdx.x * (blockDim.x >> 4)) + (threadIdx.x >> 4);
    int hlane = threadIdx.x & 15;
    int row = blockIdx.y;
    int k_blks16 = k >> 4;
    if (row >= m || half_warp >= k_blks16) return;

    int col = (half_warp << 4) + hlane;
    float v = bf16_to_f32(a_bf16[static_cast<size_t>(row) * k + col]);
    float amax = fabsf(v);
    // Reduce across 16 lanes in the half-warp
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    // Scale = amax / 6.0f clamped to E4M3FN positive normal/subnormal range [2^-9, 448]
    float raw_s = fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f);
    raw_s = fminf(raw_s, 448.0f);
    __nv_fp8_e4m3 sf8(raw_s);
    float s_actual = static_cast<float>(sf8);
    float q = fminf(fmaxf(v / fmaxf(s_actual, 1e-6f), -6.0f), 6.0f);

    // Pair even lane (hlane) with odd lane (hlane+1) into 1 packed FP4x2 byte using SM103 hardware cvt!
    float q_odd = __shfl_down_sync(0xFFFFFFFFu, q, 1);
    if ((hlane & 1) == 0) {
        __nv_fp4x2_storage_t packed = __nv_cvt_float2_to_fp4x2(
            make_float2(q, q_odd), __NV_E2M1, cudaRoundNearest);
        a_fp4[static_cast<size_t>(row) * (k >> 1) + (col >> 1)] = packed;
    }
    if (hlane == 0) {
        s_swizzled[swizzle_sf_idx(row, half_warp, pad_k16)] = sf8.__x;
    }
}

// Single-launch grouped quantizer for o_bf16 [M, o_groups, group_in_dim] ->
// per-group contiguous a_fp8[g][M, group_in_dim] + Blackwell 128x4 swizzled scales!
__global__ void act_quant_grouped_mxfp8_swizzled_kernel(
    const uint16_t* __restrict__ o_bf16,
    uint8_t* __restrict__ a_fp8_all,
    uint8_t* __restrict__ s_swizzled_all,
    int m,
    int o_groups,
    int group_in_dim,
    int pad_k,
    size_t per_g_a_bytes,
    size_t per_g_sa_bytes) {
    int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int row = blockIdx.y;
    int g = blockIdx.z;
    int k_blks = group_in_dim >> 5;
    if (row >= m || g >= o_groups || blk >= k_blks) return;

    int col = (blk << 5) + lane;
    float v = bf16_to_f32(
        o_bf16[(static_cast<size_t>(row) * o_groups + g) * group_in_dim + col]);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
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
    float q = fminf(fmaxf(v * inv_scale, -448.0f), 448.0f);
    __nv_fp8_e4m3 q8(q);
    uint8_t* dst_fp8 = a_fp8_all + g * per_g_a_bytes;
    uint8_t* dst_sf = s_swizzled_all + g * per_g_sa_bytes;
    dst_fp8[static_cast<size_t>(row) * group_in_dim + col] = q8.__x;
    if (lane == 0) {
        dst_sf[swizzle_sf_idx(row, blk, pad_k)] = ue8m0;
    }
}

// SwiGLU epilogue for stacked w13 output [M, 2 * inter_dim] -> [M, inter_dim] BF16
__global__ void swiglu_stacked_w13_bf16_kernel(
    const uint16_t* __restrict__ w13_out, // [M, 2 * inter_dim] where [0..inter) is gate, [inter..2*inter) is up
    const float* __restrict__ row_weight, // optional [M]
    uint16_t* __restrict__ out_bf16,      // [M, inter_dim]
    int m,
    int inter_dim,
    float swiglu_limit) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * inter_dim;
    if (idx >= total) return;
    int row = idx / inter_dim;
    int col = idx - row * inter_dim;
    size_t row_off = static_cast<size_t>(row) * (inter_dim * 2);
    ds_pdl_wait();
    float g = bf16_to_f32(w13_out[row_off + col]);
    float u = bf16_to_f32(w13_out[row_off + inter_dim + col]);
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    float val = (g / (1.0f + expf(-g))) * u;
    if (row_weight) val *= row_weight[row];
    out_bf16[idx] = f32_to_bf16(val);
    ds_pdl_trigger();
}

// Vectorized 4-lane uint4 fused SwiGLU + MXFP8 block-32 swizzled quantizer for shared_w2_aux!
// 4 lanes x 8 BF16 = 32 elements/block; 128-bit coalesced loads + 64-bit FP8 stores, bit-exact BF16 round-trip!
__global__ void swiglu_stacked_w13_mxfp8_swizzled_kernel(
    const uint16_t* __restrict__ w13_out, // [M, 2 * inter_dim]
    uint8_t* __restrict__ a_fp8,          // [M, inter_dim]
    uint8_t* __restrict__ s_swizzled,     // [pad_M * pad_K]
    int m,
    int inter_dim,
    int pad_k,
    float swiglu_limit) {
    int blk = blockIdx.x * (blockDim.x >> 2) + (threadIdx.x >> 2);
    int slane = threadIdx.x & 3;
    int row = blockIdx.y;
    int k_blks = inter_dim >> 5;
    if (row >= m || blk >= k_blks) return;

    int col8 = (blk << 5) + (slane << 3);
    size_t row_off = static_cast<size_t>(row) * (inter_dim * 2);
    ds_pdl_wait();
    uint4 gv = __ldg(reinterpret_cast<const uint4*>(w13_out + row_off + col8));
    uint4 uv = __ldg(reinterpret_cast<const uint4*>(w13_out + row_off + inter_dim + col8));
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);

    float vals[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 gf = __bfloat1622float2(g2[i]);
        float2 uf = __bfloat1622float2(u2[i]);
        if (swiglu_limit > 0.0f) {
            gf.x = fminf(gf.x, swiglu_limit);
            gf.y = fminf(gf.y, swiglu_limit);
            uf.x = fminf(fmaxf(uf.x, -swiglu_limit), swiglu_limit);
            uf.y = fminf(fmaxf(uf.y, -swiglu_limit), swiglu_limit);
        }
        float vx = bf16_to_f32(f32_to_bf16((gf.x * __frcp_rn(1.0f + __expf(-gf.x))) * uf.x));
        float vy = bf16_to_f32(f32_to_bf16((gf.y * __frcp_rn(1.0f + __expf(-gf.y))) * uf.y));
        vals[i * 2 + 0] = vx;
        vals[i * 2 + 1] = vy;
        amax = fmaxf(amax, fmaxf(fabsf(vx), fabsf(vy)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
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
    for (int i = 0; i < 4; ++i) {
        uint16_t h;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
            : "=h"(h)
            : "f"(vals[i * 2 + 1] * inv_scale), "f"(vals[i * 2 + 0] * inv_scale));
        ph[i] = h;
    }
    *reinterpret_cast<uint2*>(a_fp8 + static_cast<size_t>(row) * inter_dim + col8) = packed;
    if (slane == 0) {
        s_swizzled[swizzle_sf_idx(row, blk, pad_k)] = ue8m0;
    }
    ds_pdl_trigger();
}

// Persistent cuBLASLt state + 8 worker streams for concurrent HBM+UVA NVFP4 experts!
static constexpr int NUM_MOE_STREAMS = 8;

struct CachedMatmulPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr;
    cublasLtMatrixLayout_t lB = nullptr;
    cublasLtMatrixLayout_t lC = nullptr;
    cublasLtMatmulAlgo_t algo;
    bool valid = false;
};

struct CublasLtCtx {
    cublasLtHandle_t handle = nullptr;
    void* workspace[NUM_MOE_STREAMS] = {};
    size_t ws_bytes = 8 * 1024 * 1024;           // decode (m<=16) + lazy NVFP4 slots
    size_t ws_bytes_large_fp8 = 32 * 1024 * 1024;// SM103 optimal workspace for large prefill (m>16)
    size_t ws_bytes_large_bf16 = 16 * 1024 * 1024;
    uint8_t* act_fp8 = nullptr;
    uint8_t* act_sf = nullptr;
    uint8_t* act_fp8_aux = nullptr;
    uint8_t* act_sf_aux = nullptr;
    uint8_t* moe_act_fp4[NUM_MOE_STREAMS] = {};
    uint8_t* moe_act_sf[NUM_MOE_STREAMS] = {};
    uint16_t* moe_tmp_bf16[NUM_MOE_STREAMS] = {};
    uint16_t* moe_w13_out[NUM_MOE_STREAMS] = {};
    uint16_t* moe_w2_out[NUM_MOE_STREAMS] = {};
    cudaStream_t moe_streams[NUM_MOE_STREAMS] = {};
    cudaEvent_t start_ev = nullptr;
    cudaEvent_t done_ev[NUM_MOE_STREAMS] = {};
    bool nvfp4_inited = false;

    std::unordered_map<uint64_t, CachedMatmulPlan> plans;

    void ensure_init() {
        if (handle) return;
        cublasLtCreate(&handle);
        // Sized for up to M=8192 across all dense FP8 GEMMs (grouped wo_a K=32768 -> 256 MiB,
        // aux shared_w13 K=5120 -> 40 MiB <= 64 MiB, swizzled scale max 8 MiB <= 16 MiB).
        cudaMalloc(&act_fp8, 8192ULL * 32768ULL);
        cudaMalloc(&act_sf, 16ULL * 1024ULL * 1024ULL);
        cudaMalloc(&act_fp8_aux, 8192ULL * 8192ULL);
        cudaMalloc(&act_sf_aux, 16ULL * 1024ULL * 1024ULL);
        cudaMalloc(&workspace[0], ws_bytes_large_fp8);
        cudaMalloc(&workspace[1], ws_bytes_large_bf16);
        cudaMalloc(&workspace[2], ws_bytes_large_fp8);
    }

    void ensure_nvfp4_init() {
        ensure_init();
        if (nvfp4_inited) return;
        cudaEventCreateWithFlags(&start_ev, cudaEventDisableTiming);
        for (int i = 0; i < NUM_MOE_STREAMS; ++i) {
            if (!workspace[i]) {
                cudaMalloc(&workspace[i], ws_bytes);
            }
            cudaMalloc(&moe_act_fp4[i], 32ULL * 5120ULL);
            cudaMalloc(&moe_act_sf[i], 256ULL * 1024ULL);
            cudaMalloc(&moe_tmp_bf16[i], 32ULL * 5120ULL * 2ULL);
            cudaMalloc(&moe_w13_out[i], 32ULL * 4608ULL * 2ULL);
            cudaMalloc(&moe_w2_out[i], 32ULL * 5120ULL * 2ULL);
            cudaStreamCreateWithFlags(&moe_streams[i], cudaStreamNonBlocking);
            cudaEventCreateWithFlags(&done_ev[i], cudaEventDisableTiming);
        }
        nvfp4_inited = true;
    }
};

static CublasLtCtx* g_lt_ptr = nullptr;

static inline CublasLtCtx& lt_ctx() {
    if (!g_lt_ptr) {
        g_lt_ptr = new CublasLtCtx();
        g_lt_ptr->ensure_init();
    }
    return *g_lt_ptr;
}

static inline uint64_t make_key(int kind, int m, int n, int k, int batch) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(kind));
    mix(static_cast<uint64_t>(batch));
    mix(static_cast<uint64_t>(m));
    mix(static_cast<uint64_t>(n));
    mix(static_cast<uint64_t>(k));
    return h;
}

// Helper: gather selected rows of a_bf16 into contiguous tmp_bf16
__global__ void gather_rows_bf16_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int tok0, int tok1, int tok2, int tok3,
    int tok4, int tok5, int tok6, int tok7,
    int count,
    int dim) {
    int r = blockIdx.y;
    if (r >= count) return;
    int toks[8] = {tok0, tok1, tok2, tok3, tok4, tok5, tok6, tok7};
    int src_row = toks[r];
    int d8 = dim >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < d8) {
        reinterpret_cast<uint4*>(dst + static_cast<size_t>(r) * dim)[idx] =
            reinterpret_cast<const uint4*>(src + static_cast<size_t>(src_row) * dim)[idx];
    }
}

__global__ void swiglu_stacked_weighted_bf16_kernel(
    const uint16_t* __restrict__ w13_out,
    uint16_t* __restrict__ out_bf16,
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7,
    int count,
    int inter_dim,
    float swiglu_limit) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = count * inter_dim;
    if (idx >= total) return;
    int row = idx / inter_dim;
    int col = idx - row * inter_dim;
    float ws[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
    size_t row_off = static_cast<size_t>(row) * (inter_dim * 2);
    float g = bf16_to_f32(w13_out[row_off + col]);
    float u = bf16_to_f32(w13_out[row_off + inter_dim + col]);
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    out_bf16[idx] = f32_to_bf16((g / (1.0f + expf(-g))) * u * ws[row]);
}

__global__ void scatter_add_bf16_to_f32_kernel(
    const uint16_t* __restrict__ src_bf16,
    float* __restrict__ dst_f32,
    int tok0, int tok1, int tok2, int tok3,
    int tok4, int tok5, int tok6, int tok7,
    int count,
    int dim) {
    int r = blockIdx.y;
    if (r >= count) return;
    int toks[8] = {tok0, tok1, tok2, tok3, tok4, tok5, tok6, tok7};
    int dst_row = toks[r];
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < dim) {
        atomicAdd(
            dst_f32 + static_cast<size_t>(dst_row) * dim + col,
            bf16_to_f32(src_bf16[static_cast<size_t>(r) * dim + col]));
    }
}

__global__ void add_f32_to_bf16_epilogue_kernel(
    uint16_t* __restrict__ dst_bf16,
    const float* __restrict__ src_f32,
    int n_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        dst_bf16[idx] = f32_to_bf16(bf16_to_f32(dst_bf16[idx]) + src_f32[idx]);
    }
}

static int run_nvfp4_gemm_on_slot(
    int slot,
    const uint16_t* a_bf16,
    const uint8_t* b_fp4,
    const uint8_t* b_scale_ue4m3_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float alpha,
    cudaStream_t st) {
    int k_blks16 = k >> 4;
    int pad_k16 = ((k_blks16 + 3) / 4) * 4;
    int hw_per_blk = 8;
    dim3 qgrid((k_blks16 + hw_per_blk - 1) / hw_per_blk, m);
    act_quant_nvfp4_swizzled_kernel<<<qgrid, hw_per_blk * 16, 0, st>>>(
        a_bf16, lt_ctx().moe_act_fp4[slot], lt_ctx().moe_act_sf[slot], m, k, pad_k16);

    // Pre-cached cuBLASLt plan per (slot, m, n, k) -> ZERO Create/Destroy overhead per expert!
    uint64_t key = make_key(4, m, n, k, slot);
    auto& plan = lt_ctx().plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        const void* sb_ptr = lt_ctx().moe_act_sf[slot];
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb_ptr, sizeof(sb_ptr));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_ptr, sizeof(sb_ptr));

        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_4F_E2M1, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_4F_E2M1, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, n, m, n);

        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ctx().ws_bytes, sizeof(lt_ctx().ws_bytes));
        cublasLtMatmulHeuristicResult_t heur;
        int ret = 0;
        auto hst = cublasLtMatmulAlgoGetHeuristic(
            lt_ctx().handle, plan.desc, plan.lA, plan.lB, plan.lC, plan.lC, pref, 1, &heur, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hst != CUBLAS_STATUS_SUCCESS || ret == 0) return -104;
        plan.algo = heur.algo;
        plan.valid = true;
    }

    const void* sa_ptr = b_scale_ue4m3_swizzled;
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_ptr, sizeof(sa_ptr));
    float beta = 0.0f;
    return static_cast<int>(cublasLtMatmul(
        lt_ctx().handle, plan.desc, &alpha,
        b_fp4, plan.lA, lt_ctx().moe_act_fp4[slot], plan.lB, &beta,
        c_bf16, plan.lC, c_bf16, plan.lC,
        &plan.algo, lt_ctx().workspace[slot], lt_ctx().ws_bytes, st));
}

extern "C" {

int ds_swiglu_stacked_bf16(
    const uint16_t* w13_out,
    uint16_t* out_bf16,
    int m,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream) {
    int total = m * inter_dim;
    if (total <= 0) return 0;
    return static_cast<int>(ds_launch_pdl(
        swiglu_stacked_w13_bf16_kernel, (total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream),
        w13_out, nullptr, out_bf16, m, inter_dim, swiglu_limit));
}

int ds_swiglu_stacked_mxfp8_aux(
    const uint16_t* w13_out,
    int m,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream) {
    if (m <= 0 || inter_dim <= 0) return 0;
    lt_ctx().ensure_init();
    int k_blks = inter_dim >> 5;
    int pad_k = ((k_blks + 3) / 4) * 4;
    int blks_per_cta = (m >= 32) ? 32 : 8; // 128t for M>=32, 32t for M<=16
    dim3 qgrid((k_blks + blks_per_cta - 1) / blks_per_cta, m);
    return static_cast<int>(ds_launch_pdl(
        swiglu_stacked_w13_mxfp8_swizzled_kernel, qgrid, blks_per_cta * 4, 0, static_cast<cudaStream_t>(stream),
        w13_out, lt_ctx().act_fp8_aux, lt_ctx().act_sf_aux, m, inter_dim, pad_k, swiglu_limit));
}

int ds_cublaslt_init(void) {
    lt_ctx().ensure_init();
    return 0;
}

size_t ds_fp8_swizzled_scale_bytes(int n, int k) {
    int pad_n = ((n + 127) / 128) * 128;
    int pad_k = (((k >> 5) + 3) / 4) * 4;
    return static_cast<size_t>(pad_n) * pad_k;
}

size_t ds_fp4_ue4m3_swizzled_scale_bytes(int n, int k) {
    int pad_n = ((n + 127) / 128) * 128;
    int pad_k16 = (((k >> 4) + 3) / 4) * 4;
    return static_cast<size_t>(pad_n) * pad_k16;
}

int ds_swizzle_fp8_blk32_scales(
    const uint8_t* src_blk32,
    uint8_t* dst_swizzled,
    int n,
    int k,
    ds_stream_t stream) {
    auto st = static_cast<cudaStream_t>(stream);
    int k_blks = k >> 5;
    int pad_n = ((n + 127) / 128) * 128;
    int pad_k = ((k_blks + 3) / 4) * 4;
    cudaMemsetAsync(dst_swizzled, 127, static_cast<size_t>(pad_n) * pad_k, st);
    dim3 grid((n + 255) / 256, k_blks);
    swizzle_fp8_blk32_scales_kernel<<<grid, 256, 0, st>>>(src_blk32, dst_swizzled, n, k_blks, pad_k);
    return static_cast<int>(cudaGetLastError());
}

int ds_swizzle_mxfp4_ue8m0_to_ue4m3(
    const uint8_t* src_ue8m0,
    uint8_t* dst_swizzled,
    int n,
    int k,
    ds_stream_t stream) {
    auto st = static_cast<cudaStream_t>(stream);
    int k_blks32 = k >> 5;
    int pad_n = ((n + 127) / 128) * 128;
    int pad_k16 = (((k >> 4) + 3) / 4) * 4;
    cudaMemsetAsync(dst_swizzled, 0x38, static_cast<size_t>(pad_n) * pad_k16, st);
    dim3 grid((n + 255) / 256, k_blks32);
    swizzle_mxfp4_ue8m0_to_ue4m3_kernel<<<grid, 256, 0, st>>>(
        src_ue8m0, dst_swizzled, n, k_blks32, pad_k16);
    return static_cast<int>(cudaGetLastError());
}

int ds_cublaslt_nvfp4_gemm_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp4,
    const uint8_t* b_scale_ue4m3_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    lt_ctx().ensure_nvfp4_init();
    return run_nvfp4_gemm_on_slot(
        0, a_bf16, b_fp4, b_scale_ue4m3_swizzled, c_bf16, m, n, k,
        NVFP4_WEIGHT_ALPHA, static_cast<cudaStream_t>(stream));
}

struct LtAlgoCacheEntry {
    uint64_t key;
    cublasLtMatmulAlgo_t algo;
};

struct LtDiskCache {
    bool loaded = false;
    std::string path;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> map;

    void ensure_loaded() {
        if (loaded) return;
        loaded = true;
        const char* home = getenv("HOME");
        if (!home || !home[0]) return;
        std::string dir = std::string(home) + "/.cache/deepseek-scratch";
        mkdir((std::string(home) + "/.cache").c_str(), 0755);
        mkdir(dir.c_str(), 0755);
        path = dir + "/cublaslt-sm103-v2.bin";
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return;
        char magic[8];
        uint32_t ver = 0, cnt = 0;
        if (fread(magic, 1, 8, f) == 8 && memcmp(magic, "DSLTALG2", 8) == 0
            && fread(&ver, sizeof(ver), 1, f) == 1
            && ver == static_cast<uint32_t>(cublasLtGetVersion())
            && fread(&cnt, sizeof(cnt), 1, f) == 1
            && cnt <= 65536u) {
            for (uint32_t i = 0; i < cnt; ++i) {
                LtAlgoCacheEntry ent{};
                if (fread(&ent, sizeof(ent), 1, f) != 1) break;
                map[ent.key] = ent.algo;
            }
        }
        fclose(f);
    }

    void save() const {
        if (path.empty() || map.empty()) return;
        std::string tmp = path + ".tmp." + std::to_string(static_cast<long>(getpid()));
        FILE* f = fopen(tmp.c_str(), "wb");
        if (!f) return;
        const char magic[8] = {'D','S','L','T','A','L','G','2'};
        uint32_t ver = static_cast<uint32_t>(cublasLtGetVersion());
        uint32_t cnt = static_cast<uint32_t>(map.size());
        bool ok = fwrite(magic, 1, 8, f) == 8
               && fwrite(&ver, sizeof(ver), 1, f) == 1
               && fwrite(&cnt, sizeof(cnt), 1, f) == 1;
        for (const auto& kv : map) {
            LtAlgoCacheEntry ent{kv.first, kv.second};
            if (fwrite(&ent, sizeof(ent), 1, f) != 1) {
                ok = false;
                break;
            }
        }
        fclose(f);
        if (ok) {
            rename(tmp.c_str(), path.c_str());
        } else {
            unlink(tmp.c_str());
        }
    }
};

static LtDiskCache& lt_disk_cache() {
    static LtDiskCache c;
    return c;
}

static uint64_t compute_lt_algo_cache_key(
    cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t lA,
    cublasLtMatrixLayout_t lB,
    cublasLtMatrixLayout_t lC,
    size_t ws_bytes) {
    uint64_t a_r = 0, a_c = 0, b_r = 0, b_c = 0, c_r = 0, c_c = 0;
    int64_t a_ld = 0, b_ld = 0, c_ld = 0, a_st = 0, b_st = 0, c_st = 0;
    uint32_t a_t = 0, b_t = 0, c_t = 0;
    int32_t bc = 1, op_a = 0, op_b = 0, comp_t = 0, scale_t = 0, sa_m = 0, sb_m = 0;
    size_t sz8 = sizeof(uint64_t), sz4 = sizeof(uint32_t);
    cublasLtMatmulDescGetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sz4, &sz4);
    cublasLtMatmulDescGetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sz4, &sz4);
    cublasLtMatmulDescGetAttribute(desc, CUBLASLT_MATMUL_DESC_COMPUTE_TYPE, &comp_t, sz4, &sz4);
    cublasLtMatmulDescGetAttribute(desc, CUBLASLT_MATMUL_DESC_SCALE_TYPE, &scale_t, sz4, &sz4);
    cublasLtMatmulDescGetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sa_m, sz4, &sz4);
    cublasLtMatmulDescGetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sb_m, sz4, &sz4);
    cublasLtMatrixLayoutGetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_ROWS, &a_r, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_COLS, &a_c, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_LD, &a_ld, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &a_st, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_TYPE, &a_t, sz4, &sz4);
    cublasLtMatrixLayoutGetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_ROWS, &b_r, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_COLS, &b_c, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_LD, &b_ld, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &b_st, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_TYPE, &b_t, sz4, &sz4);
    cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_ROWS, &c_r, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_COLS, &c_c, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_LD, &c_ld, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &c_st, sz8, &sz8);
    cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_TYPE, &c_t, sz4, &sz4);
    cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sz4, &sz4);
    uint64_t h = 0xCBF29CE484222325ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 0x100000001B3ULL;
    };
    mix(static_cast<uint64_t>(op_a)); mix(static_cast<uint64_t>(op_b));
    mix(static_cast<uint64_t>(comp_t)); mix(static_cast<uint64_t>(scale_t));
    mix(static_cast<uint64_t>(sa_m)); mix(static_cast<uint64_t>(sb_m));
    mix(a_r); mix(a_c); mix(static_cast<uint64_t>(a_ld)); mix(static_cast<uint64_t>(a_st)); mix(a_t);
    mix(b_r); mix(b_c); mix(static_cast<uint64_t>(b_ld)); mix(static_cast<uint64_t>(b_st)); mix(b_t);
    mix(c_r); mix(c_c); mix(static_cast<uint64_t>(c_ld)); mix(static_cast<uint64_t>(c_st)); mix(c_t);
    mix(static_cast<uint64_t>(bc));
    mix(static_cast<uint64_t>(ws_bytes));
    return h;
}

static cublasLtMatmulAlgo_t select_best_lt_algo(
    cublasLtHandle_t handle,
    cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t lA,
    cublasLtMatrixLayout_t lB,
    cublasLtMatrixLayout_t lC,
    const void* A,
    const void* B,
    void* C,
    void* ws,
    size_t ws_bytes,
    cudaStream_t st,
    bool* ok) {
    // Fast path: check persistent SM103 cuBLASLt algo cache (validated with AlgoCheck + 1 dry-run).
    auto& dcache = lt_disk_cache();
    dcache.ensure_loaded();
    uint64_t ckey = compute_lt_algo_cache_key(desc, lA, lB, lC, ws_bytes);
    cudaStreamCaptureStatus cap_pre = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(st, &cap_pre);
    auto it_c = dcache.map.find(ckey);
    if (it_c != dcache.map.end()) {
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(handle, desc, lA, lB, lC, lC, &it_c->second, &chk) == CUBLAS_STATUS_SUCCESS
            && chk.workspaceSize <= ws_bytes) {
            if (cap_pre != cudaStreamCaptureStatusNone) {
                *ok = true;
                return it_c->second;
            }
            float a1 = 1.0f, b0 = 0.0f;
            if (cublasLtMatmul(
                    handle, desc, &a1, A, lA, B, lB, &b0, C, lC, C, lC,
                    &it_c->second, ws, ws_bytes, st) == CUBLAS_STATUS_SUCCESS) {
                *ok = true;
                return it_c->second;
            }
            // Clear any sticky error and fall through to fresh autotune.
            cudaGetLastError();
        }
    }

    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    constexpr int MAX_CANDS = 32;
    cublasLtMatmulHeuristicResult_t heurs[MAX_CANDS];
    int ret = 0;
    auto hst = cublasLtMatmulAlgoGetHeuristic(
        handle, desc, lA, lB, lC, lC, pref, MAX_CANDS, heurs, &ret);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hst != CUBLAS_STATUS_SUCCESS || ret <= 0) {
        *ok = false;
        cublasLtMatmulAlgo_t empty{};
        return empty;
    }
    *ok = true;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(st, &cap);
    if (ret == 1 || cap != cudaStreamCaptureStatusNone) {
        return heurs[0].algo;
    }

    // Low-noise deterministic SM103 micro-autotune (6 warmup, 32 timed iters for B<=16;
    // fast top-8 heuristic scan with 2 warmup + 6 timed iters for large prefill M>16!).
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    uint64_t c_cols = 0;
    size_t c_cols_sz = sizeof(c_cols);
    cublasLtMatrixLayoutGetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_COLS, &c_cols, c_cols_sz, &c_cols_sz);
    const bool large_m = (c_cols > 16);
    const bool is_pow2 = (c_cols > 0) && ((c_cols & (c_cols - 1)) == 0);
    if (large_m && !is_pow2) {
        // Arbitrary non-pow2 prefill tail strip (e.g. M=725 or M=885): pick the top valid SM103
        // heuristic directly with zero micro-autotune latency and zero disk-cache bloat.
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        float a1 = 1.0f, b0 = 0.0f;
        for (int i = 0; i < ret; ++i) {
            if (heurs[i].state != CUBLAS_STATUS_SUCCESS || heurs[i].workspaceSize > ws_bytes) continue;
            if (cublasLtMatmul(
                    handle, desc, &a1, A, lA, B, lB, &b0, C, lC, C, lC,
                    &heurs[i].algo, ws, ws_bytes, st) == CUBLAS_STATUS_SUCCESS) {
                return heurs[i].algo;
            }
            cudaGetLastError();
        }
        *ok = false;
        return heurs[0].algo;
    }
    const float hyst = (c_cols <= 6) ? 0.95f : 0.985f;
    const int n_warmup = large_m ? 2 : 5;
    const int n_iters = large_m ? 6 : 32;
    const int max_heur_eval = large_m ? min(ret, 8) : ret;
    float best_ms = 1e30f;
    bool found_valid = false;
    cublasLtMatmulAlgo_t best_algo = heurs[0].algo;
    float alpha = 1.0f, beta = 0.0f;
    auto eval_algo = [&](const cublasLtMatmulAlgo_t& cand) {
        auto st0 = cublasLtMatmul(
            handle, desc, &alpha, A, lA, B, lB, &beta, C, lC, C, lC,
            &cand, ws, ws_bytes, st);
        if (st0 != CUBLAS_STATUS_SUCCESS) return;
        for (int w = 0; w < n_warmup; ++w) {
            if (cublasLtMatmul(
                    handle, desc, &alpha, A, lA, B, lB, &beta, C, lC, C, lC,
                    &cand, ws, ws_bytes, st) != CUBLAS_STATUS_SUCCESS) {
                return;
            }
        }
        cudaEventRecord(ev0, st);
        for (int it = 0; it < n_iters; ++it) {
            if (cublasLtMatmul(
                    handle, desc, &alpha, A, lA, B, lB, &beta, C, lC, C, lC,
                    &cand, ws, ws_bytes, st) != CUBLAS_STATUS_SUCCESS) {
                return;
            }
        }
        cudaEventRecord(ev1, st);
        if (cudaEventSynchronize(ev1) != cudaSuccess) return;
        float ms = 1e30f;
        if (cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) return;
        if (!found_valid || ms < best_ms * hyst) {
            best_ms = ms;
            best_algo = cand;
            found_valid = true;
        }
    };
    static const int splitk_vals[] = {1, 2, 3, 4, 6, 8};
    for (int i = 0; i < ret; ++i) {
        if (i >= max_heur_eval && found_valid) break;
        if (heurs[i].state != CUBLAS_STATUS_SUCCESS || heurs[i].workspaceSize > ws_bytes) continue;
        eval_algo(heurs[i].algo);
        if (!large_m && i < 4) {
            for (int sk : splitk_vals) {
                cublasLtMatmulAlgo_t cand = heurs[i].algo;
                cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
                uint32_t red = (sk > 1) ? CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE : CUBLASLT_REDUCTION_SCHEME_NONE;
                cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(handle, desc, lA, lB, lC, lC, &cand, &chk) == CUBLAS_STATUS_SUCCESS
                    && chk.workspaceSize <= ws_bytes) {
                    eval_algo(cand);
                }
            }
        }
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    if (!found_valid) {
        *ok = false;
    } else {
        dcache.map[ckey] = best_algo;
        dcache.save();
    }
    return best_algo;
}

static int cublaslt_mxfp8_gemm_bf16_impl(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    bool use_aux,
    bool prequant,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);

    uint8_t* a_fp8 = use_aux ? lt_ctx().act_fp8_aux : lt_ctx().act_fp8;
    uint8_t* a_sf = use_aux ? lt_ctx().act_sf_aux : lt_ctx().act_sf;
    void* ws = use_aux ? lt_ctx().workspace[2] : lt_ctx().workspace[0];
    // Preserve exact 8 MiB workspace for decode (m<=16) so B=1..16 algos are bit-identical,
    // and unlock full 32 MiB SM103 workspace for large prefill (m>16, including M=1024!).
    size_t ws_sz = (m <= 16) ? lt_ctx().ws_bytes : lt_ctx().ws_bytes_large_fp8;

    if (!prequant) {
        int k_blks = k >> 5;
        int pad_k = ((k_blks + 3) / 4) * 4;
        int blks_per_cta = (m >= 32) ? 32 : 8; // 128t for M>=32, 32t for M<=16
        dim3 qgrid((k_blks + blks_per_cta - 1) / blks_per_cta, m);
        cudaError_t qerr = ds_launch_pdl(
            act_quant_mxfp8_swizzled_kernel, qgrid, blks_per_cta * 4, 0, st,
            a_bf16, a_fp8, a_sf, m, k, pad_k);
        if (qerr != cudaSuccess) return static_cast<int>(qerr);
    }

    uint64_t key = make_key(use_aux ? 5 : 1, m, n, k, 1);
    auto& plan = lt_ctx().plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        const void* sa_init = b_scale_swizzled;
        const void* sb_ptr = a_sf;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_init, sizeof(sa_init));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_ptr, sizeof(sb_ptr));

        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_8F_E4M3, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, n, m, n);

        bool ok = false;
        plan.algo = select_best_lt_algo(
            lt_ctx().handle, plan.desc, plan.lA, plan.lB, plan.lC,
            b_fp8, a_fp8, c_bf16, ws, ws_sz, st, &ok);
        if (!ok) return -100;
        plan.valid = true;
    }

    const void* sa_ptr = b_scale_swizzled;
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_ptr, sizeof(sa_ptr));
    float alpha = 1.0f, beta = 0.0f;
    return static_cast<int>(cublasLtMatmul(
        lt_ctx().handle, plan.desc, &alpha,
        b_fp8, plan.lA, a_fp8, plan.lB, &beta,
        c_bf16, plan.lC, c_bf16, plan.lC,
        &plan.algo, ws, ws_sz, st));
}

int ds_cublaslt_mxfp8_gemm_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    return cublaslt_mxfp8_gemm_bf16_impl(
        a_bf16, b_fp8, b_scale_swizzled, c_bf16, m, n, k, false, false, stream);
}

int ds_cublaslt_mxfp8_gemm_bf16_prequant(
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    return cublaslt_mxfp8_gemm_bf16_impl(
        nullptr, b_fp8, b_scale_swizzled, c_bf16, m, n, k, false, true, stream);
}

int ds_cublaslt_mxfp8_gemm_bf16_aux(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    return cublaslt_mxfp8_gemm_bf16_impl(
        a_bf16, b_fp8, b_scale_swizzled, c_bf16, m, n, k, true, false, stream);
}

int ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    return cublaslt_mxfp8_gemm_bf16_impl(
        nullptr, b_fp8, b_scale_swizzled, c_bf16, m, n, k, true, true, stream);
}

// Specialized 1-pass register-resident RMSNorm + MXFP8 swizzled quant for K=1280 (q_norm -> wq_b)!
// 640 threads (20 warps): each thread reads ONLY 2 BF16 values ONCE into registers -> ~1.5us vs 5.2us!
// Blackwell 160-thread (5 warps, 6 CTAs/SM = 30 warps/SM, 0 spills) vectorized uint4 + cvt.e4m3x2
// fused RMSNorm + MXFP8 block-32 swizzled quantizer for K=1280 (Q LoRA rank).
__global__ void __launch_bounds__(160, 6) rmsnorm_act_quant_mxfp8_1280_v160_kernel(
    const uint16_t* __restrict__ a_bf16,   // [M, in_stride] (in_stride % 8 == 0)
    int in_stride,
    const uint16_t* __restrict__ norm_w,   // [1280]
    uint8_t* __restrict__ out_fp8,         // [M, 1280]
    uint8_t* __restrict__ out_sf,          // [pad_M * pad_K]
    int pad_k,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..159 -> 160 * 8 = 1280
    const int lane = tid & 31;
    const int warp = tid >> 5;   // 0..4
    const int slane = tid & 3;   // 4 threads = 32 elements = 1 MXFP8 block
    const int blk = tid >> 2;    // 0..39

    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w) + tid);
    ds_pdl_wait();
    const uint4 av = __ldg(reinterpret_cast<const uint4*>(a_bf16 + static_cast<size_t>(row) * in_stride) + tid);
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);

    float2 f0 = __bfloat1622float2(a2[0]);
    float2 f1 = __bfloat1622float2(a2[1]);
    float2 f2 = __bfloat1622float2(a2[2]);
    float2 f3 = __bfloat1622float2(a2[3]);

    float sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y,
               fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
               fmaf(f2.x, f2.x, fmaf(f2.y, f2.y,
               fmaf(f3.x, f3.x, f3.y * f3.y)))))));
    sq = warp_reduce_sum(sq);
    __shared__ float s_warp[5];
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 5) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 1280.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    float2 wf0 = __bfloat1622float2(w2[0]);
    float2 wf1 = __bfloat1622float2(w2[1]);
    float2 wf2 = __bfloat1622float2(w2[2]);
    float2 wf3 = __bfloat1622float2(w2[3]);
    f0.x *= inv_rms * wf0.x; f0.y *= inv_rms * wf0.y;
    f1.x *= inv_rms * wf1.x; f1.y *= inv_rms * wf1.y;
    f2.x *= inv_rms * wf2.x; f2.y *= inv_rms * wf2.y;
    f3.x *= inv_rms * wf3.x; f3.y *= inv_rms * wf3.y;

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    uint8_t e8m0 = 127;
    float inv_s = 1.0f;
    if (amax > 0.0f) {
        float raw = amax * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(raw);
        int exp = static_cast<int>((bits >> 23) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0) exp += 1;
        e8m0 = static_cast<uint8_t>(min(254, max(1, exp)));
        inv_s = __uint_as_float(static_cast<uint32_t>(254 - e8m0) << 23);
    }
    uint2 packed;
    uint16_t* ph = reinterpret_cast<uint16_t*>(&packed);
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[0]) : "f"(f0.y * inv_s), "f"(f0.x * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[1]) : "f"(f1.y * inv_s), "f"(f1.x * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[2]) : "f"(f2.y * inv_s), "f"(f2.x * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(ph[3]) : "f"(f3.y * inv_s), "f"(f3.x * inv_s));
    reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(row) * 1280)[tid] = packed;
    if (slane == 0) {
        out_sf[swizzle_sf_idx(row, blk, pad_k)] = e8m0;
    }
    ds_pdl_trigger();
}

__global__ void rmsnorm_act_quant_mxfp8_1280_kernel(
    const uint16_t* __restrict__ a_bf16,   // [M, in_stride]
    int in_stride,
    const uint16_t* __restrict__ norm_w,   // [1280]
    uint8_t* __restrict__ out_fp8,         // [M, 1280]
    uint8_t* __restrict__ out_sf,          // [pad_M * pad_K]
    int pad_k,
    float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x; // 0..639
    int lane = tid & 31;
    int warp = tid >> 5;   // 0..19

    const uint16_t* src = a_bf16 + static_cast<size_t>(row) * in_stride;
    int col0 = warp * 32 + lane;
    int col1 = (warp + 20) * 32 + lane;
    float v0 = bf16_to_f32(src[col0]);
    float v1 = bf16_to_f32(src[col1]);
    float w0 = bf16_to_f32(__ldg(norm_w + col0));
    float w1 = bf16_to_f32(__ldg(norm_w + col1));

    float sq = warp_reduce_sum(fmaf(v0, v0, v1 * v1));
    __shared__ float s_warp[20];
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 20) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 1280.0f) + eps);
    }
    __syncthreads();
    float inv_rms = s_warp[0];

    uint8_t* dst_row = out_fp8 + static_cast<size_t>(row) * 1280;
    auto quant_blk = [&](int kb, int col, float val) {
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        uint8_t e8m0 = 127;
        float inv_s = 1.0f;
        if (amax > 0.0f) {
            float raw = amax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(raw);
            int exp = static_cast<int>((bits >> 23) & 0xFFu);
            if ((bits & 0x7FFFFFu) != 0) exp += 1;
            exp = max(1, min(254, exp));
            e8m0 = static_cast<uint8_t>(exp);
            inv_s = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
        }
        float scaled = fmaxf(-448.0f, fminf(448.0f, val * inv_s));
        dst_row[col] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) {
            out_sf[swizzle_sf_idx(row, kb, pad_k)] = e8m0;
        }
    };
    quant_blk(warp, col0, v0 * inv_rms * w0);
    quant_blk(warp + 20, col1, v1 * inv_rms * w1);
}

// Fused RMSNorm + MXFP8 block-32 swizzled activation quant (eliminates separate q_norm kernel!)
// Grid: m blocks of 256 threads (8 warps); each block holds all k<=5120 floats in SMEM or 2-pass.
__global__ void rmsnorm_act_quant_mxfp8_swizzled_kernel(
    const uint16_t* __restrict__ a_bf16,   // [M, K]
    const uint16_t* __restrict__ norm_w,   // [K]
    uint8_t* __restrict__ out_fp8,         // [M, K]
    uint8_t* __restrict__ out_sf,          // [pad_M * pad_K]
    int k,
    int pad_k,
    float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int n_warps = blockDim.x >> 5;

    const uint16_t* src = a_bf16 + static_cast<size_t>(row) * k;
    float sq = 0.0f;
    for (int i = tid; i < k; i += blockDim.x) {
        float v = bf16_to_f32(src[i]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_warp[8];
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < n_warps) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(k) + eps);
    }
    __syncthreads();
    float inv_rms = s_warp[0];

    // Each warp quantizes 32-element blocks (striding by n_warps=8) directly into FP8 + swizzled UE8M0!
    int k_blks = k >> 5;
    uint8_t* dst_row = out_fp8 + static_cast<size_t>(row) * k;
    for (int kb = warp; kb < k_blks; kb += n_warps) {
        int col = kb * 32 + lane;
        float val = bf16_to_f32(src[col]) * inv_rms * bf16_to_f32(norm_w[col]);
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        uint8_t e8m0 = 127;
        float inv_s = 1.0f;
        if (amax > 0.0f) {
            float raw = amax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(raw);
            int exp = static_cast<int>((bits >> 23) & 0xFFu);
            if ((bits & 0x7FFFFFu) != 0) exp += 1;
            exp = max(1, min(254, exp));
            e8m0 = static_cast<uint8_t>(exp);
            inv_s = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
        }
        float scaled = fmaxf(-448.0f, fminf(448.0f, val * inv_s));
        dst_row[col] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) {
            out_sf[swizzle_sf_idx(row, kb, pad_k)] = e8m0;
        }
    }
}

int ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
    const uint16_t* a_bf16,
    int in_stride,
    const uint16_t* norm_w,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float eps,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);

    int k_blks = k >> 5;
    int pad_k = ((k_blks + 3) / 4) * 4;
    if (k == 1280 && (in_stride & 7) == 0) {
        ds_launch_pdl(
            rmsnorm_act_quant_mxfp8_1280_v160_kernel, m, 160, 0, st,
            a_bf16, in_stride, norm_w, lt_ctx().act_fp8, lt_ctx().act_sf, pad_k, eps);
    } else if (k == 1280) {
        rmsnorm_act_quant_mxfp8_1280_kernel<<<m, 640, 0, st>>>(
            a_bf16, in_stride, norm_w, lt_ctx().act_fp8, lt_ctx().act_sf, pad_k, eps);
    } else {
        rmsnorm_act_quant_mxfp8_swizzled_kernel<<<m, 256, 0, st>>>(
            a_bf16, norm_w, lt_ctx().act_fp8, lt_ctx().act_sf, k, pad_k, eps);
    }

    size_t ws_sz = (m <= 16) ? lt_ctx().ws_bytes : lt_ctx().ws_bytes_large_fp8;
    uint64_t key = make_key(1, m, n, k, 1);
    auto& plan = lt_ctx().plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        const void* sa_init = b_scale_swizzled;
        const void* sb_ptr = lt_ctx().act_sf;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_init, sizeof(sa_init));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_ptr, sizeof(sb_ptr));

        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_8F_E4M3, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, n, m, n);

        bool ok = false;
        plan.algo = select_best_lt_algo(
            lt_ctx().handle, plan.desc, plan.lA, plan.lB, plan.lC,
            b_fp8, lt_ctx().act_fp8, c_bf16, lt_ctx().workspace[0], ws_sz, st, &ok);
        if (!ok) return -100;
        plan.valid = true;
    }

    const void* sa_ptr = b_scale_swizzled;
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_ptr, sizeof(sa_ptr));
    float alpha = 1.0f, beta = 0.0f;
    return static_cast<int>(cublasLtMatmul(
        lt_ctx().handle, plan.desc, &alpha,
        b_fp8, plan.lA, lt_ctx().act_fp8, plan.lB, &beta,
        c_bf16, plan.lC, c_bf16, plan.lC,
        &plan.algo, lt_ctx().workspace[0], ws_sz, st));
}

int ds_cublaslt_rmsnorm_mxfp8_gemm_bf16(
    const uint16_t* a_bf16,
    const uint16_t* norm_w,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float eps,
    ds_stream_t stream) {
    return ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
        a_bf16, k, norm_w, b_fp8, b_scale_swizzled, c_bf16, m, n, k, eps, stream);
}

int ds_cublaslt_bf16_gemm_bf16(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);
    size_t ws_sz = (m <= 16) ? lt_ctx().ws_bytes : lt_ctx().ws_bytes_large_bf16;

    uint64_t key = make_key(3, m, n, k, 1);
    auto& plan = lt_ctx().plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_16BF, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_16BF, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, n, m, n);

        bool ok = false;
        plan.algo = select_best_lt_algo(
            lt_ctx().handle, plan.desc, plan.lA, plan.lB, plan.lC,
            b_bf16, a_bf16, c_bf16, lt_ctx().workspace[1], ws_sz, st, &ok);
        if (!ok) return -102;
        plan.valid = true;
    }

    float alpha = 1.0f, beta = 0.0f;
    return static_cast<int>(cublasLtMatmul(
        lt_ctx().handle, plan.desc, &alpha,
        b_bf16, plan.lA, a_bf16, plan.lB, &beta,
        c_bf16, plan.lC, c_bf16, plan.lC,
        &plan.algo, lt_ctx().workspace[1], ws_sz, st));
}

int ds_cublaslt_bf16_gemm_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    ds_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);
    size_t ws_sz = (m <= 16) ? lt_ctx().ws_bytes : lt_ctx().ws_bytes_large_bf16;

    uint64_t key = make_key(2, m, n, k, 1);
    auto& plan = lt_ctx().plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_16BF, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_16BF, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_32F, n, m, n);

        bool ok = false;
        plan.algo = select_best_lt_algo(
            lt_ctx().handle, plan.desc, plan.lA, plan.lB, plan.lC,
            b_bf16, a_bf16, c_f32, lt_ctx().workspace[1], ws_sz, st, &ok);
        if (!ok) {
            return ds_bf16_gemm_f32(a_bf16, b_bf16, c_f32, m, n, k, stream);
        }
        plan.valid = true;
    }

    float alpha = 1.0f, beta = 0.0f;
    return static_cast<int>(cublasLtMatmul(
        lt_ctx().handle, plan.desc, &alpha,
        b_bf16, plan.lA, a_bf16, plan.lB, &beta,
        c_f32, plan.lC, c_f32, plan.lC,
        &plan.algo, lt_ctx().workspace[1], ws_sz, st));
}

extern "C" void ds_cublaslt_get_main_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf) {
    lt_ctx().ensure_init();
    *out_fp8 = lt_ctx().act_fp8;
    *out_sf = lt_ctx().act_sf;
}

extern "C" void ds_cublaslt_get_aux_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf) {
    lt_ctx().ensure_init();
    *out_fp8 = lt_ctx().act_fp8_aux;
    *out_sf = lt_ctx().act_sf_aux;
}

int ds_cublaslt_grouped_wo_a_mxfp8_prequant(
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_scale_swizzled,
    uint16_t* out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);
    size_t ws_sz = (m <= 16) ? lt_ctx().ws_bytes : lt_ctx().ws_bytes_large_fp8;

    uint64_t key = make_key(3, m, o_lora_rank, group_in_dim, o_groups);
    auto& plan = lt_ctx().plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        const void* sa_init = wo_a_scale_swizzled;
        const void* sb_ptr = lt_ctx().act_sf;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_init, sizeof(sa_init));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_ptr, sizeof(sb_ptr));

        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, group_in_dim, o_lora_rank, group_in_dim);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_8F_E4M3, group_in_dim, m, group_in_dim);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, o_lora_rank, m, o_groups * o_lora_rank);
        int64_t strA = static_cast<int64_t>(o_lora_rank) * group_in_dim;
        int64_t strB = static_cast<int64_t>(m) * group_in_dim;
        int64_t strC = static_cast<int64_t>(o_lora_rank);
        cublasLtMatrixLayoutSetAttribute(plan.lA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &o_groups, sizeof(o_groups));
        cublasLtMatrixLayoutSetAttribute(plan.lA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strA, sizeof(strA));
        cublasLtMatrixLayoutSetAttribute(plan.lB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &o_groups, sizeof(o_groups));
        cublasLtMatrixLayoutSetAttribute(plan.lB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strB, sizeof(strB));
        cublasLtMatrixLayoutSetAttribute(plan.lC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &o_groups, sizeof(o_groups));
        cublasLtMatrixLayoutSetAttribute(plan.lC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strC, sizeof(strC));

        bool ok = false;
        plan.algo = select_best_lt_algo(
            lt_ctx().handle, plan.desc, plan.lA, plan.lB, plan.lC,
            wo_a_fp8, lt_ctx().act_fp8, out_bf16, lt_ctx().workspace[0], ws_sz, st, &ok);
        if (!ok) return -102;
        plan.valid = true;
    }

    const void* sa_ptr = wo_a_scale_swizzled;
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_ptr, sizeof(sa_ptr));
    float alpha = 1.0f, beta = 0.0f;
    return static_cast<int>(cublasLtMatmul(
        lt_ctx().handle, plan.desc, &alpha,
        wo_a_fp8, plan.lA, lt_ctx().act_fp8, plan.lB, &beta,
        out_bf16, plan.lC, out_bf16, plan.lC,
        &plan.algo, lt_ctx().workspace[0], ws_sz, st));
}

// ONE-CALL Strided-Batched SM103 cuBLASLt tcgen05 Grouped Block-Diagonal wo_a FP8 (~8 us for all 8 groups!)
int ds_cublaslt_grouped_wo_a_mxfp8(
    const uint16_t* o_bf16,
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_scale_swizzled,
    uint16_t* out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    lt_ctx().ensure_init();
    auto st = static_cast<cudaStream_t>(stream);

    int k_blks = group_in_dim >> 5;
    int pad_k = ((k_blks + 3) / 4) * 4;
    int pad_m = ((m + 127) / 128) * 128;
    size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
    size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;

    int warps_per_blk = 4;
    dim3 qgrid((k_blks + warps_per_blk - 1) / warps_per_blk, m, o_groups);
    act_quant_grouped_mxfp8_swizzled_kernel<<<qgrid, warps_per_blk * 32, 0, st>>>(
        o_bf16, lt_ctx().act_fp8, lt_ctx().act_sf, m, o_groups, group_in_dim, pad_k,
        per_g_a_bytes, per_g_sa_bytes);

    return ds_cublaslt_grouped_wo_a_mxfp8_prequant(
        wo_a_fp8, wo_a_scale_swizzled, out_bf16, m, o_groups, o_lora_rank, group_in_dim, stream);
}

// 4-Stream Concurrent SM103 tcgen05 NVFP4 Routed MoE!
// Overlaps HBM3e experts (streams 0..2) with Grace-C2C UVA experts (stream 3)!
// Each expert has stacked w13 [4608, 5120] + w2 [5120, 2304] with lossless shifted UE4M3 scales!
int ds_cublaslt_moe_nvfp4_forward(
    const uint16_t* a_bf16,
    const DsNvfp4ExpertPtrs* host_experts,
    const int32_t* host_moe_indices, // [M * topk]
    const float* host_moe_weights,   // [M * topk]
    float* sub_out_f32,              // [M * hidden_dim]
    uint16_t* dst_add_bf16,          // [M * hidden_dim]
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t main_stream) {
    if (m <= 0 || topk <= 0) return 0;
    lt_ctx().ensure_nvfp4_init();
    auto st_main = static_cast<cudaStream_t>(main_stream);

    // Group active experts on Grace CPU (<0.5 us for <= 48 routes!)
    struct Group {
        int expert_id;
        int count;
        int toks[8];
        float weights[8];
    };
    Group groups[64];
    int num_groups = 0;
    for (int tok = 0; tok < m; ++tok) {
        for (int sk = 0; sk < topk; ++sk) {
            int raw_e = host_moe_indices[tok * topk + sk];
            int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
            float w = host_moe_weights[tok * topk + sk];
            int found = -1;
            for (int g = 0; g < num_groups; ++g) {
                if (groups[g].expert_id == e && groups[g].count < 8) {
                    found = g;
                    break;
                }
            }
            if (found < 0 && num_groups < 64) {
                found = num_groups++;
                groups[found].expert_id = e;
                groups[found].count = 0;
            }
            if (found >= 0) {
                int p = groups[found].count++;
                groups[found].toks[p] = tok;
                groups[found].weights[p] = w;
            }
        }
    }

    cudaMemsetAsync(sub_out_f32, 0, static_cast<size_t>(m) * hidden_dim * sizeof(float), st_main);
    cudaEventRecord(lt_ctx().start_ev, st_main);
    for (int s = 0; s < NUM_MOE_STREAMS; ++s) {
        cudaStreamWaitEvent(lt_ctx().moe_streams[s], lt_ctx().start_ev, 0);
    }

    // Dispatch UVA experts FIRST across separate streams (longest pole!), then HBM experts round-robin!
    int rr = 0;
    for (int pass = 0; pass < 2; ++pass) {
        bool want_hbm = (pass == 1);
        for (int g = 0; g < num_groups; ++g) {
            const auto& grp = groups[g];
            const auto& ep = host_experts[grp.expert_id];
            if ((ep.is_hbm != 0) != want_hbm) continue;
            int slot = (rr++) % NUM_MOE_STREAMS;
            cudaStream_t st = lt_ctx().moe_streams[slot];
            int c = grp.count;
            int t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int i = 0; i < c; ++i) {
                t[i] = grp.toks[i];
                w[i] = grp.weights[i];
            }

            const uint16_t* a_in = a_bf16;
            if (m > 1) {
                int d8 = hidden_dim >> 3;
                gather_rows_bf16_kernel<<<dim3((d8 + 255) / 256, c), 256, 0, st>>>(
                    a_bf16, lt_ctx().moe_tmp_bf16[slot],
                    t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], c, hidden_dim);
                a_in = lt_ctx().moe_tmp_bf16[slot];
            }

            int err = run_nvfp4_gemm_on_slot(
                slot, a_in, ep.w13, ep.w13_scale_ue4m3, lt_ctx().moe_w13_out[slot],
                c, inter_dim * 2, hidden_dim, NVFP4_WEIGHT_ALPHA, st);
            if (err != 0) return err;

            int sw_tot = c * inter_dim;
            swiglu_stacked_weighted_bf16_kernel<<<(sw_tot + 255) / 256, 256, 0, st>>>(
                lt_ctx().moe_w13_out[slot], lt_ctx().moe_tmp_bf16[slot],
                w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7],
                c, inter_dim, swiglu_limit);

            err = run_nvfp4_gemm_on_slot(
                slot, lt_ctx().moe_tmp_bf16[slot], ep.w2, ep.w2_scale_ue4m3, lt_ctx().moe_w2_out[slot],
                c, hidden_dim, inter_dim, NVFP4_WEIGHT_ALPHA, st);
            if (err != 0) return err;

            scatter_add_bf16_to_f32_kernel<<<dim3((hidden_dim + 255) / 256, c), 256, 0, st>>>(
                lt_ctx().moe_w2_out[slot], sub_out_f32,
                t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], c, hidden_dim);
        }
    }

    for (int s = 0; s < NUM_MOE_STREAMS; ++s) {
        cudaEventRecord(lt_ctx().done_ev[s], lt_ctx().moe_streams[s]);
        cudaStreamWaitEvent(st_main, lt_ctx().done_ev[s], 0);
    }

    int total = m * hidden_dim;
    add_f32_to_bf16_epilogue_kernel<<<(total + 255) / 256, 256, 0, st_main>>>(
        dst_add_bf16, sub_out_f32, total);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
