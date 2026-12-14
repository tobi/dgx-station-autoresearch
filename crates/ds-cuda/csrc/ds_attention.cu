#include "ds_common.cuh"
#include "ds_kernels.h"
#include <cuda_fp8.h>

extern "C" void ds_cublaslt_get_main_act_ptrs(uint8_t** out_fp8, uint8_t** out_sf);

static constexpr int MLA_MAX_TOTAL_SPLITS = 128;
static float* g_mla_split_o = nullptr;    // [MLA_MAX_TOTAL_SPLITS, 64, 512]
static float2* g_mla_split_ml = nullptr;  // [MLA_MAX_TOTAL_SPLITS, 64]

static inline void ensure_mla_split_ws() {
    if (!g_mla_split_o) {
        cudaMalloc(&g_mla_split_o, static_cast<size_t>(MLA_MAX_TOTAL_SPLITS) * 64 * 512 * sizeof(float));
        cudaMalloc(&g_mla_split_ml, static_cast<size_t>(MLA_MAX_TOTAL_SPLITS) * 64 * sizeof(float2));
    }
}

static inline void ensure_mla_smem_attr(const void* kernel_ptr, int max_bytes) {
    static const void* seen[32] = {nullptr};
    static int n_seen = 0;
    for (int i = 0; i < n_seen; ++i) {
        if (seen[i] == kernel_ptr) return;
    }
    cudaFuncSetAttribute(kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, max_bytes);
    if (n_seen < 32) seen[n_seen++] = kernel_ptr;
}

__device__ __forceinline__ void mla_mma_m16n8k16_bf16_f32(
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

__device__ __forceinline__ uint32_t mla_apply_rope_u32(uint32_t u, float c, float s) {
    __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f = __bfloat1622float2(b2);
    __nv_bfloat162 r = __floats2bfloat162_rn(f.x * c - f.y * s, f.x * s + f.y * c);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void mla_cp_async_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void mla_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void mla_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ float2 attn_fma_f32x2(float2 a, float2 b, float2 c) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dc = *reinterpret_cast<const uint64_t*>(&c);
    uint64_t dd;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(dd) : "l"(da), "l"(db), "l"(dc));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ float2 attn_mul_f32x2(float2 a, float2 b) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dd;
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(dd) : "l"(da), "l"(db));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ float2 attn_add_f32x2(float2 a, float2 b) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dd;
    asm("add.rn.f32x2 %0, %1, %2;" : "=l"(dd) : "l"(da), "l"(db));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ size_t mla_swizzle_sf_idx(int r, int c, int padded_cols) {
    int rb = r >> 7;
    int r_in = r & 127;
    int cb = c >> 2;
    int c_in = c & 3;
    int r32 = r_in & 31;
    int r4 = r_in >> 5;
    size_t tile_idx = static_cast<size_t>(rb) * (padded_cols >> 2) + cb;
    return tile_idx * 512 + r32 * 16 + r4 * 4 + c_in;
}

// SM103 Zero-Barrier Warp-Split FlashAttention for DeepSeek-V4.1 Sparse MLA (H=64, D=512).
// Each of the 8 warps in a block independently holds all D=512 elements (16 elems/lane via 2x uint4!)
// in registers and runs online FlashAttention over 1/8th of topk with ZERO __syncthreads() in the loop!
// Only ONE shared-memory log-sum-exp merge runs across the 8 warps at the end + learned attn_sink.
static constexpr int MLA_WARPS = 8;

__device__ __forceinline__ const uint8_t* ds_attn_comp_row_u8(
    const uint8_t* __restrict__ comp_pool_u8,
    const int32_t* __restrict__ comp_pt_row,
    const uint8_t* __restrict__ comp_contig_seq_u8,
    int comp_idx) {
    if (comp_pt_row == nullptr) {
        return comp_contig_seq_u8 + static_cast<size_t>(comp_idx) * DS_COMP_KV_BYTES;
    }
    int phys_page = __ldg(comp_pt_row + (comp_idx >> DS_KV_PAGE_SHIFT));
    size_t phys_idx =
        (static_cast<size_t>(phys_page) << DS_KV_PAGE_SHIFT) + (comp_idx & DS_KV_PAGE_MASK);
    return comp_pool_u8 + phys_idx * DS_COMP_KV_BYTES;
}

template <bool FUSED_ROPE, bool WRITE_MXFP8, bool DUAL_KV = false, int N_WARPS = MLA_WARPS, bool QKV = false>
__global__ void sparse_mla_attn_bf16_warp_split_kernel(
    const uint16_t* __restrict__ q_bf16,       // [M, n_heads, 512]
    const void* __restrict__ kv_bf16_raw,      // BF16 or DeepInfer MXFP8 (528 B/tok)
    const void* __restrict__ comp_kv_base_raw, // BF16 or DeepInfer FP4-E4M3 (288 B/tok)
    const int32_t* __restrict__ seq_slots,     // [M] (when DUAL_KV)
    const float* __restrict__ attn_sink,       // [n_heads]
    const int32_t* __restrict__ topk_idxs,     // [M, topk]
    const float* __restrict__ cos_sin,         // [max_pos, rope_dim] (when FUSED_ROPE)
    const int32_t* __restrict__ pos_ids,       // [M] (when FUSED_ROPE)
    uint16_t* __restrict__ o_bf16,             // [M, n_heads, 512] (when !WRITE_MXFP8)
    uint8_t* __restrict__ o_fp8_grouped,       // [o_groups, M, group_in_dim] (when WRITE_MXFP8)
    uint8_t* __restrict__ o_sf_grouped,        // [o_groups, pad_M * pad_K] (when WRITE_MXFP8)
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0) {
    int m_idx = blockIdx.x;
    int h_idx = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    ds_pdl_wait();

    // Special fast path for DeepSeek-V4.1 head_dim == 512 (16 BF16 = 2 uint4 per lane!)
    const uint4* q4 = reinterpret_cast<const uint4*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * head_dim);
    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;

    // Load 16 Q elements per lane (2 x uint4) into registers
    float q_reg[16];
    float acc_o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc_o[i] = 0.0f;

    uint4 qv0 = q4[lane];
    uint4 qv1 = q4[lane + 32];
    const __nv_bfloat162* q2_0 = reinterpret_cast<const __nv_bfloat162*>(&qv0);
    const __nv_bfloat162* q2_1 = reinterpret_cast<const __nv_bfloat162*>(&qv1);
#pragma unroll
    // Preload RoPE cos/sin into registers for lanes 24..31 (dims 448..511 = last 64 dims!)
    float rc[4], rs[4];
    if constexpr (FUSED_ROPE) {
        if (lane >= 24) {
            int pos = pos_ids[m_idx];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim + (lane - 24) * 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rc[j] = cs[j * 2];
                rs[j] = cs[j * 2 + 1];
            }
        }
    }

    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(q2_0[j]);
        float2 f1 = __bfloat1622float2(q2_1[j]);
        q_reg[j * 2] = f0.x;
        q_reg[j * 2 + 1] = f0.y;
        if constexpr (FUSED_ROPE) {
            if (lane >= 24) {
                float x0 = f1.x, x1 = f1.y;
                q_reg[8 + j * 2] = x0 * rc[j] - x1 * rs[j];
                q_reg[8 + j * 2 + 1] = x0 * rs[j] + x1 * rc[j];
            } else {
                q_reg[8 + j * 2] = f1.x;
                q_reg[8 + j * 2 + 1] = f1.y;
            }
        } else {
            q_reg[8 + j * 2] = f1.x;
            q_reg[8 + j * 2 + 1] = f1.y;
        }
    }

    float max_s = -1e30f;
    float sum_exp = 0.0f;

    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    const uint8_t* win_u8_seq = kv_u8;
    const uint8_t* comp_u8_seq = comp_u8;
    const int32_t* comp_pt_row = nullptr;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * head_dim;
        win_u8_seq = kv_u8 + static_cast<size_t>(seq_slot) * window_size * DS_WIN_KV_BYTES;
        if (comp_kv_base != nullptr) {
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len * head_dim;
            comp_u8_seq = comp_u8 + static_cast<size_t>(seq_slot) * max_comp_len * DS_COMP_KV_BYTES;
            if (comp_page_table != nullptr) {
                comp_pt_row = comp_page_table + static_cast<size_t>(seq_slot) * comp_max_pages;
            }
        }
    }

    // Each warp strides over topk independently -> ZERO __syncthreads() in loop!
    for (int t = warp; t < topk; t += N_WARPS) {
        int32_t kv_idx = __ldg(idx_row + t);
        if (kv_idx < 0) continue;

        uint4 kvv0, kvv1;
        if constexpr (QKV) {
            if constexpr (DUAL_KV) {
                if (kv_idx < window_size) {
                    const uint8_t* row = win_u8_seq + static_cast<size_t>(kv_idx) * DS_WIN_KV_BYTES;
                    kvv0 = ds_load_win_mxfp8_as_bf16x8(row, lane);
                    kvv1 = ds_load_win_mxfp8_as_bf16x8(row, lane + 32);
                } else {
                    const uint8_t* row = ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv_idx - window_size);
                    kvv0 = ds_load_comp_fp4_as_bf16x8(row, lane);
                    kvv1 = ds_load_comp_fp4_as_bf16x8(row, lane + 32);
                }
            } else {
                const uint8_t* row = kv_u8 + static_cast<size_t>(kv_idx) * DS_WIN_KV_BYTES;
                kvv0 = ds_load_win_mxfp8_as_bf16x8(row, lane);
                kvv1 = ds_load_win_mxfp8_as_bf16x8(row, lane + 32);
            }
        } else {
            const uint16_t* kv_ptr;
            if constexpr (DUAL_KV) {
                if (kv_idx < window_size) {
                    kv_ptr = win_kv_seq + static_cast<size_t>(kv_idx) * head_dim;
                } else {
                    kv_ptr = comp_kv_seq + static_cast<size_t>(kv_idx - window_size) * head_dim;
                }
            } else {
                kv_ptr = kv_bf16 + static_cast<size_t>(kv_idx) * head_dim;
            }
            const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
            kvv0 = __ldg(kv4 + lane);
            kvv1 = __ldg(kv4 + lane + 32);
        }
        const __nv_bfloat162* k2_0 = reinterpret_cast<const __nv_bfloat162*>(&kvv0);
        const __nv_bfloat162* k2_1 = reinterpret_cast<const __nv_bfloat162*>(&kvv1);

        float2 kv_reg[8];
        float2 dot0 = make_float2(0.0f, 0.0f), dot1 = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(k2_0[j]);
            float2 f1 = __bfloat1622float2(k2_1[j]);
            kv_reg[j] = f0;
            kv_reg[4 + j] = f1;
            dot0 = attn_fma_f32x2(make_float2(q_reg[j * 2], q_reg[j * 2 + 1]), f0, dot0);
            dot1 = attn_fma_f32x2(make_float2(q_reg[8 + j * 2], q_reg[8 + j * 2 + 1]), f1, dot1);
        }

        // Warp-only butterfly reduction -> all 32 lanes get exact `sc` in 5 shuffle cycles!
        float2 dsum = attn_add_f32x2(dot0, dot1);
        float dot = dsum.x + dsum.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        float sc = dot * softmax_scale;

        float new_max = fmaxf(max_s, sc);
        float scale_prev = expf(max_s - new_max);
        float p = expf(sc - new_max);
        sum_exp = sum_exp * scale_prev + p;
        max_s = new_max;

        float2 p2 = make_float2(p, p);
        float2 sp2 = make_float2(scale_prev, scale_prev);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 cur = make_float2(acc_o[i * 2], acc_o[i * 2 + 1]);
            float2 nxt = attn_fma_f32x2(p2, kv_reg[i], attn_mul_f32x2(cur, sp2));
            acc_o[i * 2] = nxt.x;
            acc_o[i * 2 + 1] = nxt.y;
        }
    }

    // Merge the N_WARPS warps via exact online log-sum-exp in shared memory (8 KB for 4w, 16 KB for 8w)
    __shared__ float s_max[N_WARPS];
    __shared__ float s_sum[N_WARPS];
    __shared__ float s_out[N_WARPS][512];

    if (lane == 0) {
        s_max[warp] = max_s;
        s_sum[warp] = sum_exp;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_out[warp][lane * 8 + i] = acc_o[i];
        s_out[warp][(lane + 32) * 8 + i] = acc_o[8 + i];
    }
    __syncthreads();

    // Warp 0 reduces across all N_WARPS warps + adds attn_sink and writes final output
    if (warp == 0) {
        float g_max = -1e30f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            g_max = fmaxf(g_max, s_max[w]);
        }

        float w_scale[N_WARPS];
        float g_sum = expf(attn_sink[h_idx] - g_max);
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            float sc = (s_sum[w] > 0.0f) ? expf(s_max[w] - g_max) : 0.0f;
            w_scale[w] = sc;
            g_sum += s_sum[w] * sc;
        }
        float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

        float v0[8], v1[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
            int idx0 = lane * 8 + j * 2;
            int idx1 = (lane + 32) * 8 + j * 2;
#pragma unroll
            for (int w = 0; w < N_WARPS; ++w) {
                float sc = w_scale[w];
                a0 = fmaf(sc, s_out[w][idx0], a0);
                a1 = fmaf(sc, s_out[w][idx0 + 1], a1);
                b0 = fmaf(sc, s_out[w][idx1], b0);
                b1 = fmaf(sc, s_out[w][idx1 + 1], b1);
            }
            v0[j * 2] = a0 * inv_sum;
            v0[j * 2 + 1] = a1 * inv_sum;
            float ob0 = b0 * inv_sum, ob1 = b1 * inv_sum;
            if constexpr (FUSED_ROPE) {
                if (lane >= 24) {
                    // Inverse RoPE (-s) on output dims 448..511 directly in registers!
                    float r0 = ob0 * rc[j] + ob1 * rs[j];
                    float r1 = -ob0 * rs[j] + ob1 * rc[j];
                    ob0 = r0;
                    ob1 = r1;
                }
            }
            v1[j * 2] = ob0;
            v1[j * 2 + 1] = ob1;
        }

        if constexpr (WRITE_MXFP8) {
            // Direct register-to-MXFP8 grouped output for grouped_wo_a (eliminates 524KB BF16 round-trip!)
            int heads_per_g = n_heads / o_groups;
            int g = h_idx / heads_per_g;
            int h_in_g = h_idx - g * heads_per_g;
            int group_in_dim = heads_per_g * head_dim;
            int k_blks = group_in_dim >> 5;
            int pad_k = ((k_blks + 3) / 4) * 4;
            int pad_m = ((m + 127) / 128) * 128;
            size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
            size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;
            uint8_t* dst_fp8 = o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(m_idx) * group_in_dim;
            uint8_t* dst_sf = o_sf_grouped + g * per_g_sa_bytes;

            auto emit_half = [&](const float vv[8], int half_off) {
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(vv[i]));
                // 4 consecutive lanes (lane & ~3 .. +3) form 1 exact 32-element MXFP8 block!
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, 1e-4f);
                float scaled = amax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(scaled);
                int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
                if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
                uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
                float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

                uint8_t qbytes[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float q = fminf(fmaxf(vv[i] * inv_s, -448.0f), 448.0f);
                    qbytes[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
                }
                int col = h_in_g * head_dim + half_off + lane * 8;
                *reinterpret_cast<uint2*>(dst_fp8 + col) = *reinterpret_cast<const uint2*>(qbytes);
                if ((lane & 3) == 0) {
                    int blk = col >> 5;
                    dst_sf[mla_swizzle_sf_idx(m_idx, blk, pad_k)] = ue8m0;
                }
            };
            emit_half(v0, 0);
            emit_half(v1, 256);
        } else {
            uint4* o4 = reinterpret_cast<uint4*>(
                o_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * head_dim);
            uint4 ov0, ov1;
            __nv_bfloat162* o2_0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
            __nv_bfloat162* o2_1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o2_0[j] = __floats2bfloat162_rn(v0[j * 2], v0[j * 2 + 1]);
                o2_1[j] = __floats2bfloat162_rn(v1[j * 2], v1[j * 2 + 1]);
            }
            o4[lane] = ov0;
            o4[lane + 32] = ov1;
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Ultra-fast 1-warp-per-head (4 heads/block = 128 threads, 0B SMEM, 0 __syncthreads(), 8x fewer Q loads!)
// for short-window Sparse MLA (topk <= 16)! Eliminates 16KB SMEM merge + 8x redundant Q loads (~2us vs 9.3us!).
template <bool FUSED_ROPE, bool WRITE_MXFP8, bool DUAL_KV = false, bool QKV = false>
__global__ void sparse_mla_attn_bf16_1warp_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* __restrict__ o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0) {
    int m_idx = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h_idx = blockIdx.y * (blockDim.x >> 5) + warp;
    if (h_idx >= n_heads) return;
    ds_pdl_wait();

    const uint4* q4 = reinterpret_cast<const uint4*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * head_dim);
    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;

    float q_reg[16];
    float acc_o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc_o[i] = 0.0f;

    uint4 qv0 = __ldg(q4 + lane);
    uint4 qv1 = __ldg(q4 + lane + 32);
    const __nv_bfloat162* q2_0 = reinterpret_cast<const __nv_bfloat162*>(&qv0);
    const __nv_bfloat162* q2_1 = reinterpret_cast<const __nv_bfloat162*>(&qv1);

    float rc[4], rs[4];
    if constexpr (FUSED_ROPE) {
        if (lane >= 24) {
            int pos = pos_ids[m_idx];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim + (lane - 24) * 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rc[j] = cs[j * 2];
                rs[j] = cs[j * 2 + 1];
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(q2_0[j]);
        float2 f1 = __bfloat1622float2(q2_1[j]);
        q_reg[j * 2] = f0.x;
        q_reg[j * 2 + 1] = f0.y;
        if constexpr (FUSED_ROPE) {
            if (lane >= 24) {
                float x0 = f1.x, x1 = f1.y;
                q_reg[8 + j * 2] = x0 * rc[j] - x1 * rs[j];
                q_reg[8 + j * 2 + 1] = x0 * rs[j] + x1 * rc[j];
            } else {
                q_reg[8 + j * 2] = f1.x;
                q_reg[8 + j * 2 + 1] = f1.y;
            }
        } else {
            q_reg[8 + j * 2] = f1.x;
            q_reg[8 + j * 2 + 1] = f1.y;
        }
    }

    float max_s = -1e30f;
    float sum_exp = 0.0f;

    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    const uint8_t* win_u8_seq = kv_u8;
    const uint8_t* comp_u8_seq = comp_u8;
    const int32_t* comp_pt_row = nullptr;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * head_dim;
        win_u8_seq = kv_u8 + static_cast<size_t>(seq_slot) * window_size * DS_WIN_KV_BYTES;
        if (comp_kv_base != nullptr) {
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len * head_dim;
            comp_u8_seq = comp_u8 + static_cast<size_t>(seq_slot) * max_comp_len * DS_COMP_KV_BYTES;
            if (comp_page_table != nullptr) {
                comp_pt_row = comp_page_table + static_cast<size_t>(seq_slot) * comp_max_pages;
            }
        }
    }

    for (int t = 0; t < topk; ++t) {
        int32_t kv_idx = __ldg(idx_row + t);
        if (kv_idx < 0) continue;

        uint4 kvv0, kvv1;
        if constexpr (QKV) {
            if constexpr (DUAL_KV) {
                if (kv_idx < window_size) {
                    const uint8_t* row = win_u8_seq + static_cast<size_t>(kv_idx) * DS_WIN_KV_BYTES;
                    kvv0 = ds_load_win_mxfp8_as_bf16x8(row, lane);
                    kvv1 = ds_load_win_mxfp8_as_bf16x8(row, lane + 32);
                } else {
                    const uint8_t* row = ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv_idx - window_size);
                    kvv0 = ds_load_comp_fp4_as_bf16x8(row, lane);
                    kvv1 = ds_load_comp_fp4_as_bf16x8(row, lane + 32);
                }
            } else {
                const uint8_t* row = kv_u8 + static_cast<size_t>(kv_idx) * DS_WIN_KV_BYTES;
                kvv0 = ds_load_win_mxfp8_as_bf16x8(row, lane);
                kvv1 = ds_load_win_mxfp8_as_bf16x8(row, lane + 32);
            }
        } else {
            const uint16_t* kv_ptr;
            if constexpr (DUAL_KV) {
                kv_ptr = (kv_idx < window_size)
                    ? (win_kv_seq + static_cast<size_t>(kv_idx) * head_dim)
                    : (comp_kv_seq + static_cast<size_t>(kv_idx - window_size) * head_dim);
            } else {
                kv_ptr = kv_bf16 + static_cast<size_t>(kv_idx) * head_dim;
            }
            const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
            kvv0 = __ldg(kv4 + lane);
            kvv1 = __ldg(kv4 + lane + 32);
        }
        const __nv_bfloat162* k2_0 = reinterpret_cast<const __nv_bfloat162*>(&kvv0);
        const __nv_bfloat162* k2_1 = reinterpret_cast<const __nv_bfloat162*>(&kvv1);

        float2 kv_reg[8];
        float2 dot0 = make_float2(0.0f, 0.0f), dot1 = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(k2_0[j]);
            float2 f1 = __bfloat1622float2(k2_1[j]);
            kv_reg[j] = f0;
            kv_reg[4 + j] = f1;
            dot0 = attn_fma_f32x2(make_float2(q_reg[j * 2], q_reg[j * 2 + 1]), f0, dot0);
            dot1 = attn_fma_f32x2(make_float2(q_reg[8 + j * 2], q_reg[8 + j * 2 + 1]), f1, dot1);
        }

        float2 dsum = attn_add_f32x2(dot0, dot1);
        float dot = dsum.x + dsum.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        float sc = dot * softmax_scale;

        float new_max = fmaxf(max_s, sc);
        float scale_prev = expf(max_s - new_max);
        float p = expf(sc - new_max);
        sum_exp = sum_exp * scale_prev + p;
        max_s = new_max;
        float2 p2 = make_float2(p, p);
        float2 sp2 = make_float2(scale_prev, scale_prev);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 cur = make_float2(acc_o[i * 2], acc_o[i * 2 + 1]);
            float2 nxt = attn_fma_f32x2(p2, kv_reg[i], attn_mul_f32x2(cur, sp2));
            acc_o[i * 2] = nxt.x;
            acc_o[i * 2 + 1] = nxt.y;
        }
    }

    float g_sum = sum_exp + expf(attn_sink[h_idx] - max_s);
    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

    float v0[8], v1[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v0[j * 2] = acc_o[j * 2] * inv_sum;
        v0[j * 2 + 1] = acc_o[j * 2 + 1] * inv_sum;
        float ob0 = acc_o[8 + j * 2] * inv_sum;
        float ob1 = acc_o[8 + j * 2 + 1] * inv_sum;
        if constexpr (FUSED_ROPE) {
            if (lane >= 24) {
                float r0 = ob0 * rc[j] + ob1 * rs[j];
                float r1 = -ob0 * rs[j] + ob1 * rc[j];
                ob0 = r0;
                ob1 = r1;
            }
        }
        v1[j * 2] = ob0;
        v1[j * 2 + 1] = ob1;
    }

    if constexpr (WRITE_MXFP8) {
        int heads_per_g = n_heads / o_groups;
        int g = h_idx / heads_per_g;
        int h_in_g = h_idx - g * heads_per_g;
        int group_in_dim = heads_per_g * head_dim;
        int k_blks = group_in_dim >> 5;
        int pad_k = ((k_blks + 3) / 4) * 4;
        int pad_m = ((m + 127) / 128) * 128;
        size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
        size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;
        uint8_t* dst_fp8 = o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(m_idx) * group_in_dim;
        uint8_t* dst_sf = o_sf_grouped + g * per_g_sa_bytes;

        auto emit_half = [&](const float vv[8], int half_off) {
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(vv[i]));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, 1e-4f);
            float scaled = amax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(scaled);
            int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
            if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
            uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
            float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

            uint8_t qbytes[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float q = fminf(fmaxf(vv[i] * inv_s, -448.0f), 448.0f);
                qbytes[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
            }
            int col = h_in_g * head_dim + half_off + lane * 8;
            *reinterpret_cast<uint2*>(dst_fp8 + col) = *reinterpret_cast<const uint2*>(qbytes);
            if ((lane & 3) == 0) {
                int blk = col >> 5;
                dst_sf[mla_swizzle_sf_idx(m_idx, blk, pad_k)] = ue8m0;
            }
        };
        emit_half(v0, 0);
        emit_half(v1, 256);
    } else {
        uint4* o4 = reinterpret_cast<uint4*>(
            o_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * head_dim);
        uint4 ov0, ov1;
        __nv_bfloat162* o2_0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
        __nv_bfloat162* o2_1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o2_0[j] = __floats2bfloat162_rn(v0[j * 2], v0[j * 2 + 1]);
            o2_1[j] = __floats2bfloat162_rn(v1[j * 2], v1[j * 2 + 1]);
        }
        o4[lane] = ov0;
        o4[lane + 32] = ov1;
    }
    ds_pdl_trigger();
}

__device__ __forceinline__ void mla_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void mla_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

// ============================================================================
// SM103 Tensor Core Split-KV FlashMLA (H=64 in 4x16 head-groups, D=512 split 4x128)
// cp.async double-buffered KV tiles overlap HBM3e loads with Q load and Tensor Core QK^T/PV!
// ============================================================================
template <bool FUSED_ROPE, bool DUAL_KV, bool QKV = false>
__global__ void __launch_bounds__(128, 4) sparse_mla_tc_splitkv_stage1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    float* __restrict__ split_o,
    float2* __restrict__ split_ml,
    int n_heads,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    int num_splits,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0) {
    int sp = blockIdx.x;
    int hgrp = blockIdx.y;
    int m_idx = blockIdx.z;
    int h_base = hgrp * 16;

    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..3 -> D slices [0..127], [128..255], [256..383], [384..511]
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tid4 = lane & 3;   // 0..3
    int d_warp_base = warp * 128;

    int n_tiles = (topk + 15) >> 4;
    int tiles_per_sp = (n_tiles + num_splits - 1) / num_splits;
    int tile_begin = sp * tiles_per_sp;
    int tile_end = min(n_tiles, tile_begin + tiles_per_sp);

    // Double-buffered bank-conflict-free SMEM: 2 x 16 x 260 u32 = 33.28 KB
    alignas(16) __shared__ uint32_t s_kv[2][16][260];
    __shared__ float s_scores[4][16][17];
    __shared__ uint32_t s_p[16][8];
    __shared__ float s_max[16];
    __shared__ float s_sum[16];
    __shared__ float s_scale_prev[16];
    __shared__ int32_t s_kv_idx[2][16];
    __shared__ int s_any_valid[2];

    if (tid < 16) {
        s_max[tid] = -1e30f;
        s_sum[tid] = 0.0f;
    }
    ds_pdl_wait();

    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;
    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    const uint8_t* win_u8_seq = kv_u8;
    const uint8_t* comp_u8_seq = comp_u8;
    const int32_t* comp_pt_row = nullptr;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * 512;
        win_u8_seq = kv_u8 + static_cast<size_t>(seq_slot) * window_size * DS_WIN_KV_BYTES;
        if (comp_kv_base != nullptr) {
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len * 512;
            comp_u8_seq = comp_u8 + static_cast<size_t>(seq_slot) * max_comp_len * DS_COMP_KV_BYTES;
            if (comp_page_table != nullptr) {
                comp_pt_row = comp_page_table + static_cast<size_t>(seq_slot) * comp_max_pages;
            }
        }
    }

    const int load_r_sub = tid >> 6; // 0 or 1
    const int load_c4 = tid & 63;    // 0..63 (64 uint4 = 512 BF16)
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_tile = [&](int tile, int buf) {
        int t_start = tile << 4;
        // Warp-level ballot + shuffle across all 4 warps (16 int32s = 64B L1 hit): ZERO __syncthreads() inside prefetch!
        int32_t my_kv = (lane < 16 && (t_start + lane) < topk) ? __ldg(idx_row + t_start + lane) : -1;
        uint32_t vmask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_kv >= 0));
        if (tid < 16) {
            s_kv_idx[buf][tid] = my_kv;
        }
        if (tid == 0) {
            s_any_valid[buf] = (vmask != 0u) ? 1 : 0;
        }
        if (vmask != 0u) {
#pragma unroll
            for (int rb = 0; rb < 16; rb += 2) {
                int r = rb + load_r_sub;
                int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                uint4* dst4 = reinterpret_cast<uint4*>(s_kv[buf][r]);
                if (kv_i >= 0) {
                    if constexpr (QKV) {
                        if constexpr (DUAL_KV) {
                            if (kv_i < window_size) {
                                dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                                    win_u8_seq + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES, load_c4);
                            } else {
                                dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(
                                    ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv_i - window_size), load_c4);
                            }
                        } else {
                            dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                                kv_u8 + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES, load_c4);
                        }
                    } else {
                        const uint16_t* kv_ptr;
                        if constexpr (DUAL_KV) {
                            kv_ptr = (kv_i < window_size)
                                ? (win_kv_seq + static_cast<size_t>(kv_i) * 512)
                                : (comp_kv_seq + static_cast<size_t>(kv_i - window_size) * 512);
                        } else {
                            kv_ptr = kv_bf16 + static_cast<size_t>(kv_i) * 512;
                        }
                        mla_cp_async_16(dst4 + load_c4, reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                    }
                } else {
                    dst4[load_c4] = zero4;
                }
            }
        }
        if constexpr (!QKV) {
            mla_cp_async_commit();
        }
    };

    // Kick off async prefetch of tile 0 BEFORE loading Q so KV latency overlaps Q load!
    if (tile_begin < tile_end) {
        prefetch_tile(tile_begin, 0);
    }

    int h_lo = h_base + gid;
    int h_hi = h_base + gid + 8;

    // Load Q[16, 128] permanently into registers (32 u32 regs/thread) + fused RoPE on dims 448..511
    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_lo) * 512 + d_warp_base);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_hi) * 512 + d_warp_base);

    const float* cs_ptr = nullptr;
    if constexpr (FUSED_ROPE) {
        if (warp == 3) {
            int pos = pos_ids[m_idx];
            cs_ptr = cos_sin + static_cast<size_t>(pos) * rope_dim;
        }
    }

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        uint32_t a0 = __ldg(q_lo_row + ks * 8 + tid4);
        uint32_t a2 = __ldg(q_lo_row + ks * 8 + 4 + tid4);
        uint32_t a1 = __ldg(q_hi_row + ks * 8 + tid4);
        uint32_t a3 = __ldg(q_hi_row + ks * 8 + 4 + tid4);
        if constexpr (FUSED_ROPE) {
            if (warp == 3 && ks >= 4) {
                int p0 = (ks - 4) * 8 + tid4;
                int p1 = p0 + 4;
                float c0 = __ldg(cs_ptr + p0 * 2);
                float s0 = __ldg(cs_ptr + p0 * 2 + 1);
                float c1 = __ldg(cs_ptr + p1 * 2);
                float s1 = __ldg(cs_ptr + p1 * 2 + 1);
                a0 = mla_apply_rope_u32(a0, c0, s0);
                a1 = mla_apply_rope_u32(a1, c0, s0);
                a2 = mla_apply_rope_u32(a2, c1, s1);
                a3 = mla_apply_rope_u32(a3, c1, s1);
            }
        }
        qa0[ks] = a0;
        qa1[ks] = a1;
        qa2[ks] = a2;
        qa3[ks] = a3;
    }

    float acc_o[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_o[dt][0] = 0.0f;
        acc_o[dt][1] = 0.0f;
        acc_o[dt][2] = 0.0f;
        acc_o[dt][3] = 0.0f;
    }

    const int sh = tid >> 3;         // 0..15
    const int sj = (tid & 7) * 2;    // 0,2,..,14
    const int r0 = tid4 * 2;
    const int r1 = r0 + 1;
    const int r2 = 8 + r0;
    const int r3 = 8 + r1;

    int cur_buf = 0;
    for (int tile = tile_begin; tile < tile_end; ++tile) {
        int nxt_buf = cur_buf ^ 1;
        bool has_next = (tile + 1 < tile_end);
        if (has_next) {
            // Ensure previous iteration finished reading s_kv[nxt_buf] before overwriting it.
            if (tile > tile_begin) __syncthreads();
            prefetch_tile(tile + 1, nxt_buf);
            if constexpr (!QKV) mla_cp_async_wait<1>();
        } else {
            if constexpr (!QKV) mla_cp_async_wait<0>();
        }
        __syncthreads();

        if (s_any_valid[cur_buf] != 0) {
            const uint32_t (*kv_cur)[260] = s_kv[cur_buf];

            // 2. Q @ K^T on SM103 Tensor Cores (16x128 x 128x16 per warp) via hardware ldmatrix.x4!
            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
            int d_u32_base = d_warp_base >> 1;
            int mat = lane >> 3;
            int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
            int qk_lcol = (mat & 1) << 2;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                mla_ldmatrix_x4(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    s0_0, s0_1, s0_2, s0_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_0, kb1_0,
                    s0_0, s0_1, s0_2, s0_3);
                mla_mma_m16n8k16_bf16_f32(
                    s1_0, s1_1, s1_2, s1_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_1, kb1_1,
                    s1_0, s1_1, s1_2, s1_3);
            }
            s_scores[warp][gid][tid4 * 2] = s0_0;
            s_scores[warp][gid][tid4 * 2 + 1] = s0_1;
            s_scores[warp][gid + 8][tid4 * 2] = s0_2;
            s_scores[warp][gid + 8][tid4 * 2 + 1] = s0_3;
            s_scores[warp][gid][8 + tid4 * 2] = s1_0;
            s_scores[warp][gid][8 + tid4 * 2 + 1] = s1_1;
            s_scores[warp][gid + 8][8 + tid4 * 2] = s1_2;
            s_scores[warp][gid + 8][8 + tid4 * 2 + 1] = s1_3;
            __syncthreads();

            // 3. Parallel online softmax across all 16 heads (8 threads per head)
            int32_t idx0 = s_kv_idx[cur_buf][sj];
            int32_t idx1 = s_kv_idx[cur_buf][sj + 1];
            float sc0 = (idx0 >= 0)
                ? ((s_scores[0][sh][sj] + s_scores[1][sh][sj] + s_scores[2][sh][sj] + s_scores[3][sh][sj]) * softmax_scale)
                : -1e30f;
            float sc1 = (idx1 >= 0)
                ? ((s_scores[0][sh][sj + 1] + s_scores[1][sh][sj + 1] + s_scores[2][sh][sj + 1] + s_scores[3][sh][sj + 1]) * softmax_scale)
                : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = ((tid & 7) == 0) ? s_max[sh] : 0.0f;
            old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? expf(old_m - new_m) : 0.0f;
            float p0 = (idx0 >= 0) ? expf(sc0 - new_m) : 0.0f;
            float p1 = (idx1 >= 0) ? expf(sc1 - new_m) : 0.0f;
            float tsum = p0 + p1;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0, p1);
            s_p[sh][tid & 7] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                s_scale_prev[sh] = sp_prev;
                s_max[sh] = new_m;
                s_sum[sh] = s_sum[sh] * sp_prev + tsum;
            }
            __syncthreads();

            // 4. Rescale O + P @ V on SM103 Tensor Cores (16x16 x 16x128 per warp)
            float sc_lo = s_scale_prev[gid];
            float sc_hi = s_scale_prev[gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_o[dt][0] *= sc_lo;
                acc_o[dt][1] *= sc_lo;
                acc_o[dt][2] *= sc_hi;
                acc_o[dt][3] *= sc_hi;
            }
            uint32_t pa0 = s_p[gid][tid4];
            uint32_t pa1 = s_p[gid + 8][tid4];
            uint32_t pa2 = s_p[gid][4 + tid4];
            uint32_t pa3 = s_p[gid + 8][4 + tid4];

            int pv_lrow = (lane & 7) + ((mat & 1) << 3);
            int pv_lcol = (mat >> 1) << 2;
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_o[dt0][0], acc_o[dt0][1], acc_o[dt0][2], acc_o[dt0][3],
                    pa0, pa1, pa2, pa3,
                    vb0_0, vb1_0,
                    acc_o[dt0][0], acc_o[dt0][1], acc_o[dt0][2], acc_o[dt0][3]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_o[dt1][0], acc_o[dt1][1], acc_o[dt1][2], acc_o[dt1][3],
                    pa0, pa1, pa2, pa3,
                    vb0_1, vb1_1,
                    acc_o[dt1][0], acc_o[dt1][1], acc_o[dt1][2], acc_o[dt1][3]);
            }
        }
        cur_buf = nxt_buf;
    }

    // 5. Store partial O and (max, sum) for Stage 2 merge
    size_t sp_slot = static_cast<size_t>(m_idx) * num_splits + sp;
    float* dst_lo = split_o + (sp_slot * n_heads + h_lo) * 512 + d_warp_base;
    float* dst_hi = split_o + (sp_slot * n_heads + h_hi) * 512 + d_warp_base;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int off = dt * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(dst_lo + off) = make_float2(acc_o[dt][0], acc_o[dt][1]);
        *reinterpret_cast<float2*>(dst_hi + off) = make_float2(acc_o[dt][2], acc_o[dt][3]);
    }
    if (tid < 16) {
        split_ml[sp_slot * n_heads + h_base + tid] = make_float2(s_max[tid], s_sum[tid]);
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Stage 2 Split-KV Merge: 2 CTAs per head (dim3(m, n_heads, 2) = 128 CTAs at B=1!), 2 warps/CTA = 64t!
// Each CTA handles 256 dims (blockIdx.z * 256), with 4x-unrolled parallel float4 split loads!
// ZERO local memory spills, ZERO SMEM, ZERO __syncthreads()!
template <bool FUSED_ROPE, bool WRITE_MXFP8>
__global__ void __launch_bounds__(64, 16) sparse_mla_tc_splitkv_merge_kernel(
    const float* __restrict__ split_o,
    const float2* __restrict__ split_ml,
    const float* __restrict__ attn_sink,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* __restrict__ o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int m_off,
    int n_heads,
    int rope_dim,
    int o_groups,
    int num_splits) {
    int m_idx = blockIdx.x;
    int global_m = m_off + m_idx;
    int h_idx = blockIdx.y;
    int half_z = blockIdx.z;                  // 0 -> dims 0..255, 1 -> dims 256..511
    int warp_global = half_z * 2 + (threadIdx.x >> 5); // 0..3 -> 128 dims per warp
    int lane = threadIdx.x & 31;              // 4 dims per lane = 1 float4!

    size_t base_slot = static_cast<size_t>(m_idx) * num_splits;
    ds_pdl_wait();
    float2 ml = (lane < num_splits)
        ? __ldg(split_ml + (base_slot + lane) * n_heads + h_idx)
        : make_float2(-1e30f, 0.0f);
    float m_v = (ml.y > 0.0f) ? ml.x : -1e30f;
    float g_max = m_v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_max = fmaxf(g_max, __shfl_xor_sync(0xFFFFFFFFu, g_max, off));
    }

    float my_sc = (lane < num_splits && ml.y > 0.0f) ? expf(ml.x - g_max) : 0.0f;
    float sum_l = (lane < num_splits) ? (ml.y * my_sc) : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_l += __shfl_xor_sync(0xFFFFFFFFu, sum_l, off);
    }
    float g_sum = sum_l + expf(__ldg(attn_sink + h_idx) - g_max);
    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

    uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, my_sc > 0.0f);
    int d_off = warp_global * 128 + lane * 4;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;

    const size_t sp_stride = static_cast<size_t>(n_heads) * 512;
    const float* base_src = split_o + (base_slot * n_heads + h_idx) * 512 + d_off;

    if (__popc(active_mask) == num_splits && (num_splits & 3) == 0) {
        // Fast decode path: 4x-unrolled parallel float4 loads hide L2/HBM latency!
        for (int sp = 0; sp < num_splits; sp += 4) {
            float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, sp);
            float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, sp + 1);
            float sc2 = __shfl_sync(0xFFFFFFFFu, my_sc, sp + 2);
            float sc3 = __shfl_sync(0xFFFFFFFFu, my_sc, sp + 3);
            float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + sp * sp_stride));
            float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + (sp + 1) * sp_stride));
            float4 a2 = __ldg(reinterpret_cast<const float4*>(base_src + (sp + 2) * sp_stride));
            float4 a3 = __ldg(reinterpret_cast<const float4*>(base_src + (sp + 3) * sp_stride));
            v0 = fmaf(sc3, a3.x, fmaf(sc2, a2.x, fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0))));
            v1 = fmaf(sc3, a3.y, fmaf(sc2, a2.y, fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1))));
            v2 = fmaf(sc3, a3.z, fmaf(sc2, a2.z, fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2))));
            v3 = fmaf(sc3, a3.w, fmaf(sc2, a2.w, fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3))));
        }
    } else if (__popc(active_mask) == num_splits && num_splits == 7) {
        // B=5 DSpark draft fast path: all 7 float4 loads in flight simultaneously (100% bit-exact fmaf order!)
        float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, 0);
        float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, 1);
        float sc2 = __shfl_sync(0xFFFFFFFFu, my_sc, 2);
        float sc3 = __shfl_sync(0xFFFFFFFFu, my_sc, 3);
        float sc4 = __shfl_sync(0xFFFFFFFFu, my_sc, 4);
        float sc5 = __shfl_sync(0xFFFFFFFFu, my_sc, 5);
        float sc6 = __shfl_sync(0xFFFFFFFFu, my_sc, 6);
        float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + 0 * sp_stride));
        float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + 1 * sp_stride));
        float4 a2 = __ldg(reinterpret_cast<const float4*>(base_src + 2 * sp_stride));
        float4 a3 = __ldg(reinterpret_cast<const float4*>(base_src + 3 * sp_stride));
        float4 a4 = __ldg(reinterpret_cast<const float4*>(base_src + 4 * sp_stride));
        float4 a5 = __ldg(reinterpret_cast<const float4*>(base_src + 5 * sp_stride));
        float4 a6 = __ldg(reinterpret_cast<const float4*>(base_src + 6 * sp_stride));
        v0 = fmaf(sc6, a6.x, fmaf(sc5, a5.x, fmaf(sc4, a4.x, fmaf(sc3, a3.x, fmaf(sc2, a2.x, fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0)))))));
        v1 = fmaf(sc6, a6.y, fmaf(sc5, a5.y, fmaf(sc4, a4.y, fmaf(sc3, a3.y, fmaf(sc2, a2.y, fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1)))))));
        v2 = fmaf(sc6, a6.z, fmaf(sc5, a5.z, fmaf(sc4, a4.z, fmaf(sc3, a3.z, fmaf(sc2, a2.z, fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2)))))));
        v3 = fmaf(sc6, a6.w, fmaf(sc5, a5.w, fmaf(sc4, a4.w, fmaf(sc3, a3.w, fmaf(sc2, a2.w, fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3)))))));
    } else if (__popc(active_mask) == num_splits && num_splits == 6) {
        // B=6 DSpark verify fast path: all 6 float4 loads in flight simultaneously (100% bit-exact fmaf order!)
        float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, 0);
        float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, 1);
        float sc2 = __shfl_sync(0xFFFFFFFFu, my_sc, 2);
        float sc3 = __shfl_sync(0xFFFFFFFFu, my_sc, 3);
        float sc4 = __shfl_sync(0xFFFFFFFFu, my_sc, 4);
        float sc5 = __shfl_sync(0xFFFFFFFFu, my_sc, 5);
        float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + 0 * sp_stride));
        float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + 1 * sp_stride));
        float4 a2 = __ldg(reinterpret_cast<const float4*>(base_src + 2 * sp_stride));
        float4 a3 = __ldg(reinterpret_cast<const float4*>(base_src + 3 * sp_stride));
        float4 a4 = __ldg(reinterpret_cast<const float4*>(base_src + 4 * sp_stride));
        float4 a5 = __ldg(reinterpret_cast<const float4*>(base_src + 5 * sp_stride));
        v0 = fmaf(sc5, a5.x, fmaf(sc4, a4.x, fmaf(sc3, a3.x, fmaf(sc2, a2.x, fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0))))));
        v1 = fmaf(sc5, a5.y, fmaf(sc4, a4.y, fmaf(sc3, a3.y, fmaf(sc2, a2.y, fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1))))));
        v2 = fmaf(sc5, a5.z, fmaf(sc4, a4.z, fmaf(sc3, a3.z, fmaf(sc2, a2.z, fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2))))));
        v3 = fmaf(sc5, a5.w, fmaf(sc4, a4.w, fmaf(sc3, a3.w, fmaf(sc2, a2.w, fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3))))));
    } else if (__popc(active_mask) == num_splits && num_splits == 2) {
        // B=16 fast path: both float4 loads in flight simultaneously (100% bit-exact!)
        float sc0 = __shfl_sync(0xFFFFFFFFu, my_sc, 0);
        float sc1 = __shfl_sync(0xFFFFFFFFu, my_sc, 1);
        float4 a0 = __ldg(reinterpret_cast<const float4*>(base_src + 0 * sp_stride));
        float4 a1 = __ldg(reinterpret_cast<const float4*>(base_src + 1 * sp_stride));
        v0 = fmaf(sc1, a1.x, fmaf(sc0, a0.x, v0));
        v1 = fmaf(sc1, a1.y, fmaf(sc0, a0.y, v1));
        v2 = fmaf(sc1, a1.z, fmaf(sc0, a0.z, v2));
        v3 = fmaf(sc1, a1.w, fmaf(sc0, a0.w, v3));
    } else {
        while (active_mask) {
            int sp = __ffs(active_mask) - 1;
            active_mask &= (active_mask - 1u);
            float sc = __shfl_sync(0xFFFFFFFFu, my_sc, sp);
            float4 a = __ldg(reinterpret_cast<const float4*>(base_src + sp * sp_stride));
            v0 = fmaf(sc, a.x, v0);
            v1 = fmaf(sc, a.y, v1);
            v2 = fmaf(sc, a.z, v2);
            v3 = fmaf(sc, a.w, v3);
        }
    }

    v0 *= inv_sum;
    v1 *= inv_sum;
    v2 *= inv_sum;
    v3 *= inv_sum;

    if constexpr (FUSED_ROPE) {
        if (warp_global == 3 && lane >= 16) {
            int pos = pos_ids[m_idx];
            const float* cs = cos_sin + static_cast<size_t>(pos) * rope_dim + (lane - 16) * 4;
            float4 cs4 = __ldg(reinterpret_cast<const float4*>(cs));
            float r0 = v0 * cs4.x + v1 * cs4.y;
            float r1 = -v0 * cs4.y + v1 * cs4.x;
            float r2 = v2 * cs4.z + v3 * cs4.w;
            float r3 = -v2 * cs4.w + v3 * cs4.z;
            v0 = r0;
            v1 = r1;
            v2 = r2;
            v3 = r3;
        }
    }

    if constexpr (WRITE_MXFP8) {
        // 8 consecutive lanes x 4 elems = 1 exact 32-element MXFP8 block!
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, 1e-4f);
        float scaled = amax * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(scaled);
        int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
        if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
        uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
        float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

        uint8_t qbytes[4];
        qbytes[0] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(v0 * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
        qbytes[1] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(v1 * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
        qbytes[2] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(v2 * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
        qbytes[3] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(v3 * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));

        int heads_per_g = n_heads / o_groups;
        int g = h_idx / heads_per_g;
        int h_in_g = h_idx - g * heads_per_g;
        int group_in_dim = heads_per_g * 512;
        int k_blks = group_in_dim >> 5;
        int pad_k = ((k_blks + 3) / 4) * 4;
        int pad_m = ((m + 127) / 128) * 128;
        size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
        size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;
        uint8_t* dst_fp8 = o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(global_m) * group_in_dim;
        uint8_t* dst_sf = o_sf_grouped + g * per_g_sa_bytes;

        int col = h_in_g * 512 + d_off;
        *reinterpret_cast<uint32_t*>(dst_fp8 + col) = *reinterpret_cast<const uint32_t*>(qbytes);
        if ((lane & 7) == 0) {
            int blk = col >> 5;
            dst_sf[mla_swizzle_sf_idx(global_m, blk, pad_k)] = ue8m0;
        }
    } else {
        uint2 ov;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
        o2[0] = __floats2bfloat162_rn(v0, v1);
        o2[1] = __floats2bfloat162_rn(v2, v3);
        uint16_t* dst = o_bf16 + (static_cast<size_t>(global_m) * n_heads + h_idx) * 512 + d_off;
        *reinterpret_cast<uint2*>(dst) = ov;
    }
    ds_pdl_trigger();
}

// ============================================================================
// Prefill-Optimized SM103 Tensor Core FlashMLA Kernels:
// 1. Q-batched Causal Sliding-Window FlashMLA (L0..1, BQ=16 tokens sharing win_kv,
//    single-pass fused RoPE + online softmax + attn_sink + invRoPE + MXFP8/BF16).
// 2. 64-Head Shared-KV Split-KV Stage 1 (L2..39, m=13..31: all 64 heads in 1 CTA
//    sharing s_kv -> 4x fewer Grace-ATS UVA KV loads!).
// 3. Fused Single-Pass Multi-Head-Group FlashMLA (L2..39, m>=32 up to 1M: zero
//    split_o HBM round-trip, zero Stage-2 merge, 2x-4x fewer Grace-UVA KV loads!).
// ============================================================================

template <int WG_PER_CTA, int KV_STAGES = 2>
struct alignas(16) MlaWgSmem {
    alignas(16) uint32_t s_kv[KV_STAGES][16][260];
    alignas(16) float2   s_scores[WG_PER_CTA][4][16][8];
    uint32_t s_p[WG_PER_CTA][16][8];
    float    s_max[WG_PER_CTA][16];
    float    s_sum[WG_PER_CTA][16];
    float    s_scale_prev[WG_PER_CTA][16];
    int32_t  s_kv_idx[KV_STAGES][16];
    int      s_any_valid[KV_STAGES];
};

struct alignas(16) MlaCausal4hSmem {
    alignas(16) uint32_t s_kv[2][16][260];
    alignas(16) float2   s_scores[4][4][16][8];
    uint32_t s_p[4][16][8];
    float    s_max[4][16];
    float    s_sum[4][16];
    float    s_scale_prev[4][16];
    int32_t  s_pos[16];
    int32_t  s_slot[16];
    int      s_fast_causal;
};

// Emit one 128-dim warp slice (acc_o[16][4] for rows lo & hi) directly as BF16 or grouped MXFP8.
// Caller must pass warp-convergent masks; global writes are guarded by valid_lo / valid_hi.
template <bool WRITE_MXFP8>
__device__ __forceinline__ void mla_emit_warp_128d(
    const float acc_lo[16][2],
    const float acc_hi[16][2],
    bool valid_lo,
    bool valid_hi,
    int m_lo,
    int m_hi,
    int h_lo,
    int h_hi,
    int d_warp_base,
    int tid4,
    int m,
    int n_heads,
    int o_groups,
    uint16_t* o_bf16,
    uint8_t* o_fp8_grouped,
    uint8_t* o_sf_grouped) {
    if constexpr (WRITE_MXFP8) {
        const int heads_per_g = n_heads / o_groups;
        const int group_in_dim = heads_per_g * 512;
        const int k_blks = group_in_dim >> 5;
        const int pad_k = ((k_blks + 3) / 4) * 4;
        const int pad_m = ((m + 127) / 128) * 128;
        const size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
        const size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;

        auto emit_row = [&](const float row_vals[16][2], bool valid, int m_idx, int h_idx) {
            int g = valid ? (h_idx / heads_per_g) : 0;
            int h_in_g = valid ? (h_idx - g * heads_per_g) : 0;
            uint8_t* dst_fp8 = valid
                ? (o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(m_idx) * group_in_dim)
                : nullptr;
            uint8_t* dst_sf = valid ? (o_sf_grouped + g * per_g_sa_bytes) : nullptr;
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                int dt_base = blk * 4;
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    amax = fmaxf(amax, fmaxf(fabsf(row_vals[dt_base + j][0]), fabsf(row_vals[dt_base + j][1])));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                if (valid) {
                    amax = fmaxf(amax, 1e-4f);
                    float scaled = amax * (1.0f / 448.0f);
                    uint32_t bits = __float_as_uint(scaled);
                    int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
                    if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
                    uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
                    float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);

                    int blk_col = h_in_g * 512 + d_warp_base + blk * 32;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t q0 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(
                            fminf(fmaxf(row_vals[dt_base + j][0] * inv_s, -448.0f), 448.0f),
                            __NV_SATFINITE, __NV_E4M3));
                        uint8_t q1 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(
                            fminf(fmaxf(row_vals[dt_base + j][1] * inv_s, -448.0f), 448.0f),
                            __NV_SATFINITE, __NV_E4M3));
                        uint16_t packed = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
                        *reinterpret_cast<uint16_t*>(dst_fp8 + blk_col + j * 8 + tid4 * 2) = packed;
                    }
                    if (tid4 == 0) {
                        dst_sf[mla_swizzle_sf_idx(m_idx, blk_col >> 5, pad_k)] = ue8m0;
                    }
                }
            }
        };
        emit_row(acc_lo, valid_lo, m_lo, h_lo);
        emit_row(acc_hi, valid_hi, m_hi, h_hi);
    } else {
        if (valid_lo) {
            uint16_t* dst = o_bf16 + (static_cast<size_t>(m_lo) * n_heads + h_lo) * 512 + d_warp_base;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                __nv_bfloat162 o2 = __floats2bfloat162_rn(acc_lo[dt][0], acc_lo[dt][1]);
                *reinterpret_cast<uint32_t*>(dst + dt * 8 + tid4 * 2) = *reinterpret_cast<const uint32_t*>(&o2);
            }
        }
        if (valid_hi) {
            uint16_t* dst = o_bf16 + (static_cast<size_t>(m_hi) * n_heads + h_hi) * 512 + d_warp_base;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                __nv_bfloat162 o2 = __floats2bfloat162_rn(acc_hi[dt][0], acc_hi[dt][1]);
                *reinterpret_cast<uint32_t*>(dst + dt * 8 + tid4 * 2) = *reinterpret_cast<const uint32_t*>(&o2);
            }
        }
    }
}

// Q-batched Causal Sliding-Window SM103 Tensor Core FlashMLA (BQ=16 tokens x 1 head per CTA).
// Shares each window_kv tile across up to 16 consecutive Q tokens (14.3x KV reuse), eliminates
// split_o and Stage-2 merge, and falls back dynamically per-CTA if seq_slots/pos_ids are non-contiguous
// (100% CUDA Graph safe for both prefill and concurrent decode!).
template <bool FUSED_ROPE, bool WRITE_MXFP8, bool QKV = false>
__global__ void __launch_bounds__(128, 4) sparse_mla_tc_causal_window_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ win_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* __restrict__ o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int n_heads,
    int rope_dim,
    int o_groups,
    int ring_cap,
    int sw_len,
    float softmax_scale,
    int min_win_pos = 0) {
    const int h_idx = blockIdx.x;
    const int q_base = static_cast<int>(blockIdx.y) * 16;
    const int q_count = min(16, m - q_base);
    if (q_count <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int d_warp_base = warp * 128;

    alignas(16) __shared__ uint32_t s_kv[2][16][260];
    __shared__ float s_scores[4][16][17];
    __shared__ uint32_t s_p[16][8];
    __shared__ float s_max[16];
    __shared__ float s_sum[16];
    __shared__ float s_scale_prev[16];
    __shared__ int32_t s_pos[16];
    __shared__ int32_t s_slot[16];
    __shared__ int s_fast_causal;

    if (tid < q_count) {
        s_pos[tid] = pos_ids[q_base + tid];
        s_slot[tid] = seq_slots[q_base + tid];
    }
    if (tid < 16) {
        s_max[tid] = -1e30f;
        s_sum[tid] = 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        int slot0 = s_slot[0];
        int p0 = s_pos[0];
        int ok = (p0 >= 0 && ring_cap >= sw_len + q_count - 1) ? 1 : 0;
        for (int i = 0; i < q_count && ok; ++i) {
            if (s_slot[i] != slot0 || s_pos[i] != p0 + i) ok = 0;
        }
        s_fast_causal = ok;
    }
    __syncthreads();

    if (s_fast_causal != 0) {
        const int p0 = s_pos[0];
        const int slot = s_slot[0];
        const int k_start = max(min_win_pos, p0 - (sw_len - 1));
        const int k_end = p0 + q_count;
        const int n_tiles = (k_end - k_start + 15) >> 4;
        const uint16_t* win_kv_seq = reinterpret_cast<const uint16_t*>(win_kv_base_raw)
            + static_cast<size_t>(slot) * ring_cap * 512;
        const uint8_t* win_u8_seq = reinterpret_cast<const uint8_t*>(win_kv_base_raw)
            + static_cast<size_t>(slot) * ring_cap * DS_WIN_KV_BYTES;

        const int load_r_sub = tid >> 6;
        const int load_c4 = tid & 63;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

        auto prefetch_tile = [&](int tile, int buf) {
            int t_start = k_start + (tile << 4);
#pragma unroll
            for (int rb = 0; rb < 16; rb += 2) {
                int r = rb + load_r_sub;
                int kp = t_start + r;
                uint4* dst4 = reinterpret_cast<uint4*>(s_kv[buf][r]);
                if (kp < k_end) {
                    int kv_slot = kp % ring_cap;
                    if constexpr (QKV) {
                        dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                            win_u8_seq + static_cast<size_t>(kv_slot) * DS_WIN_KV_BYTES, load_c4);
                    } else {
                        const uint4* src4 = reinterpret_cast<const uint4*>(
                            win_kv_seq + static_cast<size_t>(kv_slot) * 512);
                        mla_cp_async_16(dst4 + load_c4, src4 + load_c4);
                    }
                } else {
                    dst4[load_c4] = zero4;
                }
            }
            if constexpr (!QKV) mla_cp_async_commit();
        };

        if (n_tiles > 0) prefetch_tile(0, 0);

        const int r_lo = gid;
        const int r_hi = gid + 8;
        const bool valid_lo = (r_lo < q_count);
        const bool valid_hi = (r_hi < q_count);
        const int m_lo = q_base + r_lo;
        const int m_hi = q_base + r_hi;

        const uint32_t* q_lo_row = valid_lo
            ? reinterpret_cast<const uint32_t*>(
                  q_bf16 + (static_cast<size_t>(m_lo) * n_heads + h_idx) * 512 + d_warp_base)
            : nullptr;
        const uint32_t* q_hi_row = valid_hi
            ? reinterpret_cast<const uint32_t*>(
                  q_bf16 + (static_cast<size_t>(m_hi) * n_heads + h_idx) * 512 + d_warp_base)
            : nullptr;

        const float* cs_lo_ptr = nullptr;
        const float* cs_hi_ptr = nullptr;
        if constexpr (FUSED_ROPE) {
            if (warp == 3) {
                if (valid_lo) cs_lo_ptr = cos_sin + static_cast<size_t>(p0 + r_lo) * rope_dim;
                if (valid_hi) cs_hi_ptr = cos_sin + static_cast<size_t>(p0 + r_hi) * rope_dim;
            }
        }

        uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t a0 = valid_lo ? __ldg(q_lo_row + ks * 8 + tid4) : 0u;
            uint32_t a2 = valid_lo ? __ldg(q_lo_row + ks * 8 + 4 + tid4) : 0u;
            uint32_t a1 = valid_hi ? __ldg(q_hi_row + ks * 8 + tid4) : 0u;
            uint32_t a3 = valid_hi ? __ldg(q_hi_row + ks * 8 + 4 + tid4) : 0u;
            if constexpr (FUSED_ROPE) {
                if (warp == 3 && ks >= 4) {
                    int pr0 = (ks - 4) * 8 + tid4;
                    int pr1 = pr0 + 4;
                    if (valid_lo) {
                        float c0 = __ldg(cs_lo_ptr + pr0 * 2);
                        float s0 = __ldg(cs_lo_ptr + pr0 * 2 + 1);
                        float c1 = __ldg(cs_lo_ptr + pr1 * 2);
                        float s1 = __ldg(cs_lo_ptr + pr1 * 2 + 1);
                        a0 = mla_apply_rope_u32(a0, c0, s0);
                        a2 = mla_apply_rope_u32(a2, c1, s1);
                    }
                    if (valid_hi) {
                        float c0 = __ldg(cs_hi_ptr + pr0 * 2);
                        float s0 = __ldg(cs_hi_ptr + pr0 * 2 + 1);
                        float c1 = __ldg(cs_hi_ptr + pr1 * 2);
                        float s1 = __ldg(cs_hi_ptr + pr1 * 2 + 1);
                        a1 = mla_apply_rope_u32(a1, c0, s0);
                        a3 = mla_apply_rope_u32(a3, c1, s1);
                    }
                }
            }
            qa0[ks] = a0;
            qa1[ks] = a1;
            qa2[ks] = a2;
            qa3[ks] = a3;
        }

        float acc_lo[16][2];
        float acc_hi[16][2];
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            acc_lo[dt][0] = 0.0f;
            acc_lo[dt][1] = 0.0f;
            acc_hi[dt][0] = 0.0f;
            acc_hi[dt][1] = 0.0f;
        }

        const int sh = tid >> 3;
        const int sj = (tid & 7) * 2;
        const int d_u32_base = d_warp_base >> 1;
        const int mat = lane >> 3;
        const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
        const int qk_lcol = (mat & 1) << 2;
        const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
        const int pv_lcol = (mat >> 1) << 2;

        int cur_buf = 0;
        for (int tile = 0; tile < n_tiles; ++tile) {
            int nxt_buf = cur_buf ^ 1;
            bool has_next = (tile + 1 < n_tiles);
            if (has_next) {
                if (tile > 0) __syncthreads();
                prefetch_tile(tile + 1, nxt_buf);
                if constexpr (!QKV) mla_cp_async_wait<1>();
            } else {
                if constexpr (!QKV) mla_cp_async_wait<0>();
            }
            __syncthreads();

            const uint32_t (*kv_cur)[260] = s_kv[cur_buf];

            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                mla_ldmatrix_x4(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    s0_0, s0_1, s0_2, s0_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_0, kb1_0,
                    s0_0, s0_1, s0_2, s0_3);
                mla_mma_m16n8k16_bf16_f32(
                    s1_0, s1_1, s1_2, s1_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_1, kb1_1,
                    s1_0, s1_1, s1_2, s1_3);
            }
            s_scores[warp][gid][tid4 * 2] = s0_0;
            s_scores[warp][gid][tid4 * 2 + 1] = s0_1;
            s_scores[warp][gid + 8][tid4 * 2] = s0_2;
            s_scores[warp][gid + 8][tid4 * 2 + 1] = s0_3;
            s_scores[warp][gid][8 + tid4 * 2] = s1_0;
            s_scores[warp][gid][8 + tid4 * 2 + 1] = s1_1;
            s_scores[warp][gid + 8][8 + tid4 * 2] = s1_2;
            s_scores[warp][gid + 8][8 + tid4 * 2 + 1] = s1_3;
            __syncthreads();

            int t_start = k_start + (tile << 4);
            int kp0 = t_start + sj;
            int kp1 = kp0 + 1;
            int q_pos = p0 + sh;
            bool v0 = (sh < q_count) && (kp0 < k_end) && (static_cast<uint32_t>(q_pos - kp0) < static_cast<uint32_t>(sw_len));
            bool v1 = (sh < q_count) && (kp1 < k_end) && (static_cast<uint32_t>(q_pos - kp1) < static_cast<uint32_t>(sw_len));

            float sc0 = v0
                ? ((s_scores[0][sh][sj] + s_scores[1][sh][sj] + s_scores[2][sh][sj] + s_scores[3][sh][sj]) * softmax_scale)
                : -1e30f;
            float sc1 = v1
                ? ((s_scores[0][sh][sj + 1] + s_scores[1][sh][sj + 1] + s_scores[2][sh][sj + 1] + s_scores[3][sh][sj + 1]) * softmax_scale)
                : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = ((tid & 7) == 0) ? s_max[sh] : 0.0f;
            old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? expf(old_m - new_m) : 0.0f;
            float p0_v = v0 ? expf(sc0 - new_m) : 0.0f;
            float p1_v = v1 ? expf(sc1 - new_m) : 0.0f;
            float tsum = p0_v + p1_v;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0_v, p1_v);
            s_p[sh][tid & 7] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                s_scale_prev[sh] = sp_prev;
                s_max[sh] = new_m;
                s_sum[sh] = s_sum[sh] * sp_prev + tsum;
            }
            __syncthreads();

            float sc_lo = s_scale_prev[gid];
            float sc_hi = s_scale_prev[gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_lo[dt][0] *= sc_lo;
                acc_lo[dt][1] *= sc_lo;
                acc_hi[dt][0] *= sc_hi;
                acc_hi[dt][1] *= sc_hi;
            }
            uint32_t pa0 = s_p[gid][tid4];
            uint32_t pa1 = s_p[gid + 8][tid4];
            uint32_t pa2 = s_p[gid][4 + tid4];
            uint32_t pa3 = s_p[gid + 8][4 + tid4];

#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1],
                    pa0, pa1, pa2, pa3,
                    vb0_0, vb1_0,
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1],
                    pa0, pa1, pa2, pa3,
                    vb0_1, vb1_1,
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1]);
            }
            cur_buf = nxt_buf;
        }

        // Normalize + attn_sink + inverse RoPE + emit BF16 / grouped MXFP8 directly!
        const float sink_val = __ldg(attn_sink + h_idx);
        const float sum_lo = s_sum[r_lo];
        const float sum_hi = s_sum[r_hi];
        const float inv_lo = (valid_lo && sum_lo > 0.0f) ? (1.0f / (sum_lo + expf(sink_val - s_max[r_lo]))) : 0.0f;
        const float inv_hi = (valid_hi && sum_hi > 0.0f) ? (1.0f / (sum_hi + expf(sink_val - s_max[r_hi]))) : 0.0f;

#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            float l0 = acc_lo[dt][0] * inv_lo;
            float l1 = acc_lo[dt][1] * inv_lo;
            float h0 = acc_hi[dt][0] * inv_hi;
            float h1 = acc_hi[dt][1] * inv_hi;
            if constexpr (FUSED_ROPE) {
                if (warp == 3 && dt >= 8) {
                    int rp = (dt - 8) * 4 + tid4;
                    if (valid_lo) {
                        float c = __ldg(cs_lo_ptr + rp * 2);
                        float s = __ldg(cs_lo_ptr + rp * 2 + 1);
                        float rl0 = l0 * c + l1 * s;
                        float rl1 = -l0 * s + l1 * c;
                        l0 = rl0;
                        l1 = rl1;
                    }
                    if (valid_hi) {
                        float c = __ldg(cs_hi_ptr + rp * 2);
                        float s = __ldg(cs_hi_ptr + rp * 2 + 1);
                        float rh0 = h0 * c + h1 * s;
                        float rh1 = -h0 * s + h1 * c;
                        h0 = rh0;
                        h1 = rh1;
                    }
                }
            }
            acc_lo[dt][0] = l0;
            acc_lo[dt][1] = l1;
            acc_hi[dt][0] = h0;
            acc_hi[dt][1] = h1;
        }

        mla_emit_warp_128d<WRITE_MXFP8>(
            acc_lo, acc_hi, valid_lo, valid_hi, m_lo, m_hi, h_idx, h_idx,
            d_warp_base, tid4, m, n_heads, o_groups, o_bf16, o_fp8_grouped, o_sf_grouped);
        return;
    }

    // Dynamic fallback for non-contiguous / multi-sequence batches (e.g. concurrent decode under CUDA Graph).
    for (int r = warp; r < q_count; r += 4) {
        int m_idx = q_base + r;
        int seq_slot = s_slot[r];
        const uint4* q4 = reinterpret_cast<const uint4*>(
            q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * 512);
        const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * sw_len;

        float q_reg[16];
        float acc_o[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) acc_o[i] = 0.0f;

        uint4 qv0 = __ldg(q4 + lane);
        uint4 qv1 = __ldg(q4 + lane + 32);
        const __nv_bfloat162* q2_0 = reinterpret_cast<const __nv_bfloat162*>(&qv0);
        const __nv_bfloat162* q2_1 = reinterpret_cast<const __nv_bfloat162*>(&qv1);

        float rc[4], rs[4];
        if constexpr (FUSED_ROPE) {
            if (lane >= 24) {
                const float* cs = cos_sin + static_cast<size_t>(s_pos[r]) * rope_dim + (lane - 24) * 8;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    rc[j] = cs[j * 2];
                    rs[j] = cs[j * 2 + 1];
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(q2_0[j]);
            float2 f1 = __bfloat1622float2(q2_1[j]);
            q_reg[j * 2] = f0.x;
            q_reg[j * 2 + 1] = f0.y;
            if constexpr (FUSED_ROPE) {
                if (lane >= 24) {
                    q_reg[8 + j * 2] = f1.x * rc[j] - f1.y * rs[j];
                    q_reg[8 + j * 2 + 1] = f1.x * rs[j] + f1.y * rc[j];
                } else {
                    q_reg[8 + j * 2] = f1.x;
                    q_reg[8 + j * 2 + 1] = f1.y;
                }
            } else {
                q_reg[8 + j * 2] = f1.x;
                q_reg[8 + j * 2 + 1] = f1.y;
            }
        }

        float max_s = -1e30f;
        float sum_exp = 0.0f;
        const uint16_t* win_kv_seq = reinterpret_cast<const uint16_t*>(win_kv_base_raw)
            + static_cast<size_t>(seq_slot) * ring_cap * 512;
        const uint8_t* win_u8_seq = reinterpret_cast<const uint8_t*>(win_kv_base_raw)
            + static_cast<size_t>(seq_slot) * ring_cap * DS_WIN_KV_BYTES;

        for (int t = 0; t < sw_len; ++t) {
            int32_t kv_idx = __ldg(idx_row + t);
            if (kv_idx < 0) continue;
            uint4 kvv0, kvv1;
            if constexpr (QKV) {
                const uint8_t* row = win_u8_seq + static_cast<size_t>(kv_idx) * DS_WIN_KV_BYTES;
                kvv0 = ds_load_win_mxfp8_as_bf16x8(row, lane);
                kvv1 = ds_load_win_mxfp8_as_bf16x8(row, lane + 32);
            } else {
                const uint4* kv4 = reinterpret_cast<const uint4*>(
                    win_kv_seq + static_cast<size_t>(kv_idx) * 512);
                kvv0 = __ldg(kv4 + lane);
                kvv1 = __ldg(kv4 + lane + 32);
            }
            const __nv_bfloat162* k2_0 = reinterpret_cast<const __nv_bfloat162*>(&kvv0);
            const __nv_bfloat162* k2_1 = reinterpret_cast<const __nv_bfloat162*>(&kvv1);

            float2 kv_reg[8];
            float2 dot0 = make_float2(0.0f, 0.0f), dot1 = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(k2_0[j]);
                float2 f1 = __bfloat1622float2(k2_1[j]);
                kv_reg[j] = f0;
                kv_reg[4 + j] = f1;
                dot0 = attn_fma_f32x2(make_float2(q_reg[j * 2], q_reg[j * 2 + 1]), f0, dot0);
                dot1 = attn_fma_f32x2(make_float2(q_reg[8 + j * 2], q_reg[8 + j * 2 + 1]), f1, dot1);
            }
            float2 dsum = attn_add_f32x2(dot0, dot1);
            float dot = dsum.x + dsum.y;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            float sc = dot * softmax_scale;
            float new_max = fmaxf(max_s, sc);
            float scale_prev = expf(max_s - new_max);
            float p = expf(sc - new_max);
            sum_exp = sum_exp * scale_prev + p;
            max_s = new_max;
            float2 p2 = make_float2(p, p);
            float2 sp2 = make_float2(scale_prev, scale_prev);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 cur = make_float2(acc_o[i * 2], acc_o[i * 2 + 1]);
                float2 nxt = attn_fma_f32x2(p2, kv_reg[i], attn_mul_f32x2(cur, sp2));
                acc_o[i * 2] = nxt.x;
                acc_o[i * 2 + 1] = nxt.y;
            }
        }

        float g_sum = sum_exp + expf(__ldg(attn_sink + h_idx) - max_s);
        float inv_sum = (sum_exp > 0.0f && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        float v0[8], v1[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v0[j * 2] = acc_o[j * 2] * inv_sum;
            v0[j * 2 + 1] = acc_o[j * 2 + 1] * inv_sum;
            float ob0 = acc_o[8 + j * 2] * inv_sum;
            float ob1 = acc_o[8 + j * 2 + 1] * inv_sum;
            if constexpr (FUSED_ROPE) {
                if (lane >= 24) {
                    float r0 = ob0 * rc[j] + ob1 * rs[j];
                    float r1 = -ob0 * rs[j] + ob1 * rc[j];
                    ob0 = r0;
                    ob1 = r1;
                }
            }
            v1[j * 2] = ob0;
            v1[j * 2 + 1] = ob1;
        }
        if constexpr (WRITE_MXFP8) {
            int heads_per_g = n_heads / o_groups;
            int g = h_idx / heads_per_g;
            int h_in_g = h_idx - g * heads_per_g;
            int group_in_dim = heads_per_g * 512;
            int k_blks = group_in_dim >> 5;
            int pad_k = ((k_blks + 3) / 4) * 4;
            int pad_m = ((m + 127) / 128) * 128;
            size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
            size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;
            uint8_t* dst_fp8 = o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(m_idx) * group_in_dim;
            uint8_t* dst_sf = o_sf_grouped + g * per_g_sa_bytes;

            auto emit_half = [&](const float vv[8], int half_off) {
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(vv[i]));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, 1e-4f);
                float scaled = amax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(scaled);
                int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
                if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
                uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
                float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);
                alignas(8) uint8_t qbytes[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float q = fminf(fmaxf(vv[i] * inv_s, -448.0f), 448.0f);
                    qbytes[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
                }
                int col = h_in_g * 512 + half_off + lane * 8;
                *reinterpret_cast<uint2*>(dst_fp8 + col) = *reinterpret_cast<const uint2*>(qbytes);
                if ((lane & 3) == 0) {
                    dst_sf[mla_swizzle_sf_idx(m_idx, col >> 5, pad_k)] = ue8m0;
                }
            };
            emit_half(v0, 0);
            emit_half(v1, 256);
        } else {
            uint4* o4 = reinterpret_cast<uint4*>(
                o_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * 512);
            uint4 ov0, ov1;
            __nv_bfloat162* o2_0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
            __nv_bfloat162* o2_1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o2_0[j] = __floats2bfloat162_rn(v0[j * 2], v0[j * 2 + 1]);
                o2_1[j] = __floats2bfloat162_rn(v1[j * 2], v1[j * 2 + 1]);
            }
            o4[lane] = ov0;
            o4[lane + 32] = ov1;
        }
    }
}

// 64-Head Shared-KV Split-KV Stage 1 (512 threads = 4 warp-groups = ALL 64 heads in 1 CTA!).
// Loads each 16-key KV tile ONCE from Grace-ATS UVA into shared s_kv[2][16][260] (4x less KV
// traffic than 16-head Stage 1, 2 cp.async instructions per thread!). Feeds existing Stage-2 merge.
template <bool FUSED_ROPE, bool DUAL_KV, bool QKV = false>
__global__ void __launch_bounds__(512, 1) sparse_mla_tc_splitkv_64h_stage1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    float* __restrict__ split_o,
    float2* __restrict__ split_ml,
    int n_heads,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    int num_splits,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<MlaWgSmem<4>*>(smem_raw);

    const int sp = blockIdx.x;
    const int m_idx = blockIdx.y;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;         // 0..3 -> 16 heads each (covers all 64 heads!)
    const int w_in_g = (tid >> 5) & 3; // 0..3 -> D slices [0..127], [128..255], [256..383], [384..511]
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_base = wg * 16;
    const int d_warp_base = w_in_g * 128;

    const int n_tiles = (topk + 15) >> 4;
    const int tiles_per_sp = (n_tiles + num_splits - 1) / num_splits;
    const int tile_begin = sp * tiles_per_sp;
    const int tile_end = min(n_tiles, tile_begin + tiles_per_sp);

    if (tid < 64) {
        sm.s_max[tid >> 4][tid & 15] = -1e30f;
        sm.s_sum[tid >> 4][tid & 15] = 0.0f;
    }
    ds_pdl_wait();

    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;
    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    const uint8_t* win_u8_seq = kv_u8;
    const uint8_t* comp_u8_seq = comp_u8;
    const int32_t* comp_pt_row = nullptr;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * 512;
        win_u8_seq = kv_u8 + static_cast<size_t>(seq_slot) * window_size * DS_WIN_KV_BYTES;
        if (comp_kv_base != nullptr) {
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len * 512;
            comp_u8_seq = comp_u8 + static_cast<size_t>(seq_slot) * max_comp_len * DS_COMP_KV_BYTES;
            if (comp_page_table != nullptr) {
                comp_pt_row = comp_page_table + static_cast<size_t>(seq_slot) * comp_max_pages;
            }
        }
    }

    const int load_r_sub = tid >> 6; // 0..7
    const int load_c4 = tid & 63;    // 0..63
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_tile = [&](int tile, int buf) {
        int t_start = tile << 4;
        int32_t my_kv = (lane < 16 && (t_start + lane) < topk) ? __ldg(idx_row + t_start + lane) : -1;
        uint32_t vmask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_kv >= 0));
        if (tid < 16) sm.s_kv_idx[buf][tid] = my_kv;
        if (tid == 0) sm.s_any_valid[buf] = (vmask != 0u) ? 1 : 0;
        if (vmask != 0u) {
#pragma unroll
            for (int rb = 0; rb < 16; rb += 8) {
                int r = rb + load_r_sub;
                int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                if (kv_i >= 0) {
                    if constexpr (QKV) {
                        if constexpr (DUAL_KV) {
                            if (kv_i < window_size) {
                                dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                                    win_u8_seq + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES, load_c4);
                            } else {
                                dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(
                                    ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv_i - window_size), load_c4);
                            }
                        } else {
                            dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                                kv_u8 + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES, load_c4);
                        }
                    } else {
                        const uint16_t* kv_ptr;
                        if constexpr (DUAL_KV) {
                            kv_ptr = (kv_i < window_size)
                                ? (win_kv_seq + static_cast<size_t>(kv_i) * 512)
                                : (comp_kv_seq + static_cast<size_t>(kv_i - window_size) * 512);
                        } else {
                            kv_ptr = kv_bf16 + static_cast<size_t>(kv_i) * 512;
                        }
                        mla_cp_async_16(dst4 + load_c4, reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                    }
                } else {
                    dst4[load_c4] = zero4;
                }
            }
        }
        if constexpr (!QKV) mla_cp_async_commit();
    };

    if (tile_begin < tile_end) prefetch_tile(tile_begin, 0);

    const int h_lo = h_base + gid;
    const int h_hi = h_base + gid + 8;

    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_lo) * 512 + d_warp_base);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_hi) * 512 + d_warp_base);

    const float* cs_ptr = nullptr;
    if constexpr (FUSED_ROPE) {
        if (w_in_g == 3) {
            int pos = pos_ids[m_idx];
            cs_ptr = cos_sin + static_cast<size_t>(pos) * rope_dim;
        }
    }

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        uint32_t a0 = __ldg(q_lo_row + ks * 8 + tid4);
        uint32_t a2 = __ldg(q_lo_row + ks * 8 + 4 + tid4);
        uint32_t a1 = __ldg(q_hi_row + ks * 8 + tid4);
        uint32_t a3 = __ldg(q_hi_row + ks * 8 + 4 + tid4);
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3 && ks >= 4) {
                int p0 = (ks - 4) * 8 + tid4;
                int p1 = p0 + 4;
                float c0 = __ldg(cs_ptr + p0 * 2);
                float s0 = __ldg(cs_ptr + p0 * 2 + 1);
                float c1 = __ldg(cs_ptr + p1 * 2);
                float s1 = __ldg(cs_ptr + p1 * 2 + 1);
                a0 = mla_apply_rope_u32(a0, c0, s0);
                a1 = mla_apply_rope_u32(a1, c0, s0);
                a2 = mla_apply_rope_u32(a2, c1, s1);
                a3 = mla_apply_rope_u32(a3, c1, s1);
            }
        }
        qa0[ks] = a0;
        qa1[ks] = a1;
        qa2[ks] = a2;
        qa3[ks] = a3;
    }

    float acc_o[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_o[dt][0] = 0.0f;
        acc_o[dt][1] = 0.0f;
        acc_o[dt][2] = 0.0f;
        acc_o[dt][3] = 0.0f;
    }

    const int sh = (tid >> 3) & 15;
    const int sj = (tid & 7) * 2;
    const int d_u32_base = d_warp_base >> 1;
    const int mat = lane >> 3;
    const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
    const int qk_lcol = (mat & 1) << 2;
    const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
    const int pv_lcol = (mat >> 1) << 2;

    int cur_buf = 0;
    for (int tile = tile_begin; tile < tile_end; ++tile) {
        int nxt_buf = cur_buf ^ 1;
        bool has_next = (tile + 1 < tile_end);
        if (has_next) {
            if (tile > tile_begin) __syncthreads();
            prefetch_tile(tile + 1, nxt_buf);
            if constexpr (!QKV) mla_cp_async_wait<1>();
        } else {
            if constexpr (!QKV) mla_cp_async_wait<0>();
        }
        __syncthreads();

        if (sm.s_any_valid[cur_buf] != 0) {
            const uint32_t (*kv_cur)[260] = sm.s_kv[cur_buf];

            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                mla_ldmatrix_x4(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    s0_0, s0_1, s0_2, s0_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_0, kb1_0,
                    s0_0, s0_1, s0_2, s0_3);
                mla_mma_m16n8k16_bf16_f32(
                    s1_0, s1_1, s1_2, s1_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_1, kb1_1,
                    s1_0, s1_1, s1_2, s1_3);
            }
            int swz_st = (gid & 2) << 1;
            sm.s_scores[wg][w_in_g][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
            sm.s_scores[wg][w_in_g][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
            sm.s_scores[wg][w_in_g][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
            sm.s_scores[wg][w_in_g][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
            __syncthreads();

            int32_t idx0 = sm.s_kv_idx[cur_buf][sj];
            int32_t idx1 = sm.s_kv_idx[cur_buf][sj + 1];
            int c2_swz = (tid & 7) ^ ((sh & 2) << 1);
            float2 sv0 = sm.s_scores[wg][0][sh][c2_swz];
            float2 sv1 = sm.s_scores[wg][1][sh][c2_swz];
            float2 sv2 = sm.s_scores[wg][2][sh][c2_swz];
            float2 sv3 = sm.s_scores[wg][3][sh][c2_swz];
            float sc0 = (idx0 >= 0) ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc1 = (idx1 >= 0) ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = ((tid & 7) == 0) ? sm.s_max[wg][sh] : 0.0f;
            old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? expf(old_m - new_m) : 0.0f;
            float p0 = (idx0 >= 0) ? expf(sc0 - new_m) : 0.0f;
            float p1 = (idx1 >= 0) ? expf(sc1 - new_m) : 0.0f;
            float tsum = p0 + p1;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0, p1);
            sm.s_p[wg][sh][(tid & 7) ^ (sh & 4)] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                sm.s_scale_prev[wg][sh] = sp_prev;
                sm.s_max[wg][sh] = new_m;
                sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
            }
            __syncthreads();

            float sc_lo = sm.s_scale_prev[wg][gid];
            float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_o[dt][0] *= sc_lo;
                acc_o[dt][1] *= sc_lo;
                acc_o[dt][2] *= sc_hi;
                acc_o[dt][3] *= sc_hi;
            }
            int p_swz = gid & 4;
            uint32_t pa0 = sm.s_p[wg][gid][tid4 ^ p_swz];
            uint32_t pa1 = sm.s_p[wg][gid + 8][tid4 ^ p_swz];
            uint32_t pa2 = sm.s_p[wg][gid][(4 + tid4) ^ p_swz];
            uint32_t pa3 = sm.s_p[wg][gid + 8][(4 + tid4) ^ p_swz];

#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_o[dt0][0], acc_o[dt0][1], acc_o[dt0][2], acc_o[dt0][3],
                    pa0, pa1, pa2, pa3,
                    vb0_0, vb1_0,
                    acc_o[dt0][0], acc_o[dt0][1], acc_o[dt0][2], acc_o[dt0][3]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_o[dt1][0], acc_o[dt1][1], acc_o[dt1][2], acc_o[dt1][3],
                    pa0, pa1, pa2, pa3,
                    vb0_1, vb1_1,
                    acc_o[dt1][0], acc_o[dt1][1], acc_o[dt1][2], acc_o[dt1][3]);
            }
        }
        cur_buf = nxt_buf;
    }

    size_t sp_slot = static_cast<size_t>(m_idx) * num_splits + sp;
    float* dst_lo = split_o + (sp_slot * n_heads + h_lo) * 512 + d_warp_base;
    float* dst_hi = split_o + (sp_slot * n_heads + h_hi) * 512 + d_warp_base;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int off = dt * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(dst_lo + off) = make_float2(acc_o[dt][0], acc_o[dt][1]);
        *reinterpret_cast<float2*>(dst_hi + off) = make_float2(acc_o[dt][2], acc_o[dt][3]);
    }
    if (tid < 64) {
        split_ml[sp_slot * n_heads + tid] = make_float2(sm.s_max[tid >> 4][tid & 15], sm.s_sum[tid >> 4][tid & 15]);
    }
    __syncthreads();
    ds_pdl_trigger();
}

// 4-Head Q-batched Causal Sliding-Window SM103 Tensor Core FlashMLA (4 heads x 16 Q-tokens = 64 Q-vectors/CTA!).
// Shares each window_kv tile across 64 Q vectors (57x fewer KV loads than per-token, 2 cp.async/thread!).
template <bool FUSED_ROPE, bool WRITE_MXFP8, bool QKV = false>
__global__ void __launch_bounds__(512, 1) sparse_mla_tc_causal_window_4h_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ win_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* __restrict__ o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int n_heads,
    int rope_dim,
    int o_groups,
    int ring_cap,
    int sw_len,
    float softmax_scale,
    int min_win_pos = 0) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<MlaCausal4hSmem*>(smem_raw);

    const int h_blk = blockIdx.x;
    const int q_base = static_cast<int>(blockIdx.y) * 16;
    const int q_count = min(16, m - q_base);
    if (q_count <= 0) return;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;           // 0..3 -> 4 distinct heads per CTA!
    const int w_in_g = (tid >> 5) & 3; // 0..3 -> D slices [0..127], [128..255], [256..383], [384..511]
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_idx = h_blk * 4 + wg;
    const int d_warp_base = w_in_g * 128;

    if (tid < q_count) {
        sm.s_pos[tid] = pos_ids[q_base + tid];
        sm.s_slot[tid] = seq_slots[q_base + tid];
    }
    if (tid < 64) {
        sm.s_max[tid >> 4][tid & 15] = -1e30f;
        sm.s_sum[tid >> 4][tid & 15] = 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        int slot0 = sm.s_slot[0];
        int p0 = sm.s_pos[0];
        int ok = (p0 >= 0 && ring_cap >= sw_len + q_count - 1) ? 1 : 0;
        for (int i = 0; i < q_count && ok; ++i) {
            if (sm.s_slot[i] != slot0 || sm.s_pos[i] != p0 + i) ok = 0;
        }
        sm.s_fast_causal = ok;
    }
    __syncthreads();

    if (sm.s_fast_causal != 0) {
        const int p0 = sm.s_pos[0];
        const int slot = sm.s_slot[0];
        const int k_start = max(min_win_pos, p0 - (sw_len - 1));
        const int k_end = p0 + q_count;
        const int n_tiles = (k_end - k_start + 15) >> 4;
        const uint16_t* win_kv_seq = reinterpret_cast<const uint16_t*>(win_kv_base_raw)
            + static_cast<size_t>(slot) * ring_cap * 512;
        const uint8_t* win_u8_seq = reinterpret_cast<const uint8_t*>(win_kv_base_raw)
            + static_cast<size_t>(slot) * ring_cap * DS_WIN_KV_BYTES;

        const int load_r_sub = tid >> 6; // 0..7
        const int load_c4 = tid & 63;    // 0..63
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

        auto prefetch_tile = [&](int tile, int buf) {
            int t_start = k_start + (tile << 4);
#pragma unroll
            for (int rb = 0; rb < 16; rb += 8) {
                int r = rb + load_r_sub;
                int kp = t_start + r;
                uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                if (kp < k_end) {
                    int kv_slot = kp % ring_cap;
                    if constexpr (QKV) {
                        dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                            win_u8_seq + static_cast<size_t>(kv_slot) * DS_WIN_KV_BYTES, load_c4);
                    } else {
                        const uint4* src4 = reinterpret_cast<const uint4*>(
                            win_kv_seq + static_cast<size_t>(kv_slot) * 512);
                        mla_cp_async_16(dst4 + load_c4, src4 + load_c4);
                    }
                } else {
                    dst4[load_c4] = zero4;
                }
            }
            if constexpr (!QKV) mla_cp_async_commit();
        };

        if (n_tiles > 0) prefetch_tile(0, 0);

        const int r_lo = gid;
        const int r_hi = gid + 8;
        const bool valid_lo = (r_lo < q_count);
        const bool valid_hi = (r_hi < q_count);
        const int m_lo = q_base + r_lo;
        const int m_hi = q_base + r_hi;

        const uint32_t* q_lo_row = valid_lo
            ? reinterpret_cast<const uint32_t*>(
                  q_bf16 + (static_cast<size_t>(m_lo) * n_heads + h_idx) * 512 + d_warp_base)
            : nullptr;
        const uint32_t* q_hi_row = valid_hi
            ? reinterpret_cast<const uint32_t*>(
                  q_bf16 + (static_cast<size_t>(m_hi) * n_heads + h_idx) * 512 + d_warp_base)
            : nullptr;

        uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3) {
                const float* cs_lo_ptr = valid_lo ? (cos_sin + static_cast<size_t>(p0 + r_lo) * rope_dim) : nullptr;
                const float* cs_hi_ptr = valid_hi ? (cos_sin + static_cast<size_t>(p0 + r_hi) * rope_dim) : nullptr;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t a0 = valid_lo ? __ldg(q_lo_row + ks * 8 + tid4) : 0u;
                    uint32_t a2 = valid_lo ? __ldg(q_lo_row + ks * 8 + 4 + tid4) : 0u;
                    uint32_t a1 = valid_hi ? __ldg(q_hi_row + ks * 8 + tid4) : 0u;
                    uint32_t a3 = valid_hi ? __ldg(q_hi_row + ks * 8 + 4 + tid4) : 0u;
                    if (ks >= 4) {
                        int pr0 = (ks - 4) * 8 + tid4;
                        int pr1 = pr0 + 4;
                        if (valid_lo) {
                            a0 = mla_apply_rope_u32(a0, __ldg(cs_lo_ptr + pr0 * 2), __ldg(cs_lo_ptr + pr0 * 2 + 1));
                            a2 = mla_apply_rope_u32(a2, __ldg(cs_lo_ptr + pr1 * 2), __ldg(cs_lo_ptr + pr1 * 2 + 1));
                        }
                        if (valid_hi) {
                            a1 = mla_apply_rope_u32(a1, __ldg(cs_hi_ptr + pr0 * 2), __ldg(cs_hi_ptr + pr0 * 2 + 1));
                            a3 = mla_apply_rope_u32(a3, __ldg(cs_hi_ptr + pr1 * 2), __ldg(cs_hi_ptr + pr1 * 2 + 1));
                        }
                    }
                    qa0[ks] = a0; qa1[ks] = a1; qa2[ks] = a2; qa3[ks] = a3;
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    qa0[ks] = valid_lo ? __ldg(q_lo_row + ks * 8 + tid4) : 0u;
                    qa2[ks] = valid_lo ? __ldg(q_lo_row + ks * 8 + 4 + tid4) : 0u;
                    qa1[ks] = valid_hi ? __ldg(q_hi_row + ks * 8 + tid4) : 0u;
                    qa3[ks] = valid_hi ? __ldg(q_hi_row + ks * 8 + 4 + tid4) : 0u;
                }
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qa0[ks] = valid_lo ? __ldg(q_lo_row + ks * 8 + tid4) : 0u;
                qa2[ks] = valid_lo ? __ldg(q_lo_row + ks * 8 + 4 + tid4) : 0u;
                qa1[ks] = valid_hi ? __ldg(q_hi_row + ks * 8 + tid4) : 0u;
                qa3[ks] = valid_hi ? __ldg(q_hi_row + ks * 8 + 4 + tid4) : 0u;
            }
        }

        float acc_lo[16][2];
        float acc_hi[16][2];
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            acc_lo[dt][0] = 0.0f; acc_lo[dt][1] = 0.0f;
            acc_hi[dt][0] = 0.0f; acc_hi[dt][1] = 0.0f;
        }

        const int sh = (tid >> 3) & 15;
        const int sj = (tid & 7) * 2;
        const int d_u32_base = d_warp_base >> 1;
        const int mat = lane >> 3;
        const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
        const int qk_lcol = (mat & 1) << 2;
        const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
        const int pv_lcol = (mat >> 1) << 2;

        int cur_buf = 0;
        for (int tile = 0; tile < n_tiles; ++tile) {
            int nxt_buf = cur_buf ^ 1;
            bool has_next = (tile + 1 < n_tiles);
            if (has_next) {
                if (tile > 0) __syncthreads();
                prefetch_tile(tile + 1, nxt_buf);
                if constexpr (!QKV) mla_cp_async_wait<1>();
            } else {
                if constexpr (!QKV) mla_cp_async_wait<0>();
            }
            __syncthreads();

            const uint32_t (*kv_cur)[260] = sm.s_kv[cur_buf];

            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                mla_ldmatrix_x4(kb0_0, kb1_0, kb0_1, kb1_1, &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                mla_mma_m16n8k16_bf16_f32(s0_0, s0_1, s0_2, s0_3, qa0[ks], qa1[ks], qa2[ks], qa3[ks], kb0_0, kb1_0, s0_0, s0_1, s0_2, s0_3);
                mla_mma_m16n8k16_bf16_f32(s1_0, s1_1, s1_2, s1_3, qa0[ks], qa1[ks], qa2[ks], qa3[ks], kb0_1, kb1_1, s1_0, s1_1, s1_2, s1_3);
            }
            int swz_st = (gid & 2) << 1;
            sm.s_scores[wg][w_in_g][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
            sm.s_scores[wg][w_in_g][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
            sm.s_scores[wg][w_in_g][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
            sm.s_scores[wg][w_in_g][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
            __syncthreads();

            int t_start = k_start + (tile << 4);
            int kp0 = t_start + sj;
            int kp1 = kp0 + 1;
            int q_pos = p0 + sh;
            bool v0 = (sh < q_count) && (kp0 < k_end) && (static_cast<uint32_t>(q_pos - kp0) < static_cast<uint32_t>(sw_len));
            bool v1 = (sh < q_count) && (kp1 < k_end) && (static_cast<uint32_t>(q_pos - kp1) < static_cast<uint32_t>(sw_len));

            int c2_swz = (tid & 7) ^ ((sh & 2) << 1);
            float2 sv0 = sm.s_scores[wg][0][sh][c2_swz];
            float2 sv1 = sm.s_scores[wg][1][sh][c2_swz];
            float2 sv2 = sm.s_scores[wg][2][sh][c2_swz];
            float2 sv3 = sm.s_scores[wg][3][sh][c2_swz];
            float sc0 = v0 ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc1 = v1 ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = ((tid & 7) == 0) ? sm.s_max[wg][sh] : 0.0f;
            old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? expf(old_m - new_m) : 0.0f;
            float p0_v = v0 ? expf(sc0 - new_m) : 0.0f;
            float p1_v = v1 ? expf(sc1 - new_m) : 0.0f;
            float tsum = p0_v + p1_v;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0_v, p1_v);
            sm.s_p[wg][sh][(tid & 7) ^ (sh & 4)] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                sm.s_scale_prev[wg][sh] = sp_prev;
                sm.s_max[wg][sh] = new_m;
                sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
            }
            __syncthreads();

            float sc_lo = sm.s_scale_prev[wg][gid];
            float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_lo[dt][0] *= sc_lo; acc_lo[dt][1] *= sc_lo;
                acc_hi[dt][0] *= sc_hi; acc_hi[dt][1] *= sc_hi;
            }
            int p_swz = gid & 4;
            uint32_t pa0 = sm.s_p[wg][gid][tid4 ^ p_swz];
            uint32_t pa1 = sm.s_p[wg][gid + 8][tid4 ^ p_swz];
            uint32_t pa2 = sm.s_p[wg][gid][(4 + tid4) ^ p_swz];
            uint32_t pa3 = sm.s_p[wg][gid + 8][(4 + tid4) ^ p_swz];

#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1],
                    pa0, pa1, pa2, pa3, vb0_0, vb1_0,
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1],
                    pa0, pa1, pa2, pa3, vb0_1, vb1_1,
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1]);
            }
            cur_buf = nxt_buf;
        }

        const float sink_val = __ldg(attn_sink + h_idx);
        const float sum_lo = sm.s_sum[wg][r_lo];
        const float sum_hi = sm.s_sum[wg][r_hi];
        const float inv_lo = (valid_lo && sum_lo > 0.0f) ? (1.0f / (sum_lo + expf(sink_val - sm.s_max[wg][r_lo]))) : 0.0f;
        const float inv_hi = (valid_hi && sum_hi > 0.0f) ? (1.0f / (sum_hi + expf(sink_val - sm.s_max[wg][r_hi]))) : 0.0f;

        const float* cs_lo_ep = nullptr;
        const float* cs_hi_ep = nullptr;
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3) {
                if (valid_lo) cs_lo_ep = cos_sin + static_cast<size_t>(p0 + r_lo) * rope_dim;
                if (valid_hi) cs_hi_ep = cos_sin + static_cast<size_t>(p0 + r_hi) * rope_dim;
            }
        }
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            float l0 = acc_lo[dt][0] * inv_lo;
            float l1 = acc_lo[dt][1] * inv_lo;
            float h0 = acc_hi[dt][0] * inv_hi;
            float h1 = acc_hi[dt][1] * inv_hi;
            if constexpr (FUSED_ROPE) {
                if (w_in_g == 3 && dt >= 8) {
                    int rp = (dt - 8) * 4 + tid4;
                    if (valid_lo) {
                        float c = __ldg(cs_lo_ep + rp * 2);
                        float s = __ldg(cs_lo_ep + rp * 2 + 1);
                        float rl0 = l0 * c + l1 * s;
                        float rl1 = -l0 * s + l1 * c;
                        l0 = rl0; l1 = rl1;
                    }
                    if (valid_hi) {
                        float c = __ldg(cs_hi_ep + rp * 2);
                        float s = __ldg(cs_hi_ep + rp * 2 + 1);
                        float rh0 = h0 * c + h1 * s;
                        float rh1 = -h0 * s + h1 * c;
                        h0 = rh0; h1 = rh1;
                    }
                }
            }
            acc_lo[dt][0] = l0; acc_lo[dt][1] = l1;
            acc_hi[dt][0] = h0; acc_hi[dt][1] = h1;
        }

        mla_emit_warp_128d<WRITE_MXFP8>(
            acc_lo, acc_hi, valid_lo, valid_hi, m_lo, m_hi, h_idx, h_idx,
            d_warp_base, tid4, m, n_heads, o_groups, o_bf16, o_fp8_grouped, o_sf_grouped);
        return;
    }

    // Dynamic fallback for non-contiguous / multi-sequence batches.
    for (int r = w_in_g; r < q_count; r += 4) {
        int m_idx = q_base + r;
        int seq_slot = sm.s_slot[r];
        const uint4* q4 = reinterpret_cast<const uint4*>(
            q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * 512);
        const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * sw_len;

        float q_reg[16], acc_o[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) acc_o[i] = 0.0f;

        uint4 qv0 = __ldg(q4 + lane);
        uint4 qv1 = __ldg(q4 + lane + 32);
        const __nv_bfloat162* q2_0 = reinterpret_cast<const __nv_bfloat162*>(&qv0);
        const __nv_bfloat162* q2_1 = reinterpret_cast<const __nv_bfloat162*>(&qv1);

        float rc[4], rs[4];
        if constexpr (FUSED_ROPE) {
            if (lane >= 24) {
                const float* cs = cos_sin + static_cast<size_t>(sm.s_pos[r]) * rope_dim + (lane - 24) * 8;
#pragma unroll
                for (int j = 0; j < 4; ++j) { rc[j] = cs[j * 2]; rs[j] = cs[j * 2 + 1]; }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(q2_0[j]);
            float2 f1 = __bfloat1622float2(q2_1[j]);
            q_reg[j * 2] = f0.x; q_reg[j * 2 + 1] = f0.y;
            if constexpr (FUSED_ROPE) {
                if (lane >= 24) {
                    q_reg[8 + j * 2] = f1.x * rc[j] - f1.y * rs[j];
                    q_reg[8 + j * 2 + 1] = f1.x * rs[j] + f1.y * rc[j];
                } else {
                    q_reg[8 + j * 2] = f1.x; q_reg[8 + j * 2 + 1] = f1.y;
                }
            } else {
                q_reg[8 + j * 2] = f1.x; q_reg[8 + j * 2 + 1] = f1.y;
            }
        }

        float max_s = -1e30f, sum_exp = 0.0f;
        const uint16_t* win_kv_seq = reinterpret_cast<const uint16_t*>(win_kv_base_raw)
            + static_cast<size_t>(seq_slot) * ring_cap * 512;
        const uint8_t* win_u8_seq = reinterpret_cast<const uint8_t*>(win_kv_base_raw)
            + static_cast<size_t>(seq_slot) * ring_cap * DS_WIN_KV_BYTES;
        for (int t = 0; t < sw_len; ++t) {
            int32_t kv_idx = __ldg(idx_row + t);
            if (kv_idx < 0) continue;
            uint4 kvv0, kvv1;
            if constexpr (QKV) {
                const uint8_t* row = win_u8_seq + static_cast<size_t>(kv_idx) * DS_WIN_KV_BYTES;
                kvv0 = ds_load_win_mxfp8_as_bf16x8(row, lane);
                kvv1 = ds_load_win_mxfp8_as_bf16x8(row, lane + 32);
            } else {
                const uint4* kv4 = reinterpret_cast<const uint4*>(win_kv_seq + static_cast<size_t>(kv_idx) * 512);
                kvv0 = __ldg(kv4 + lane);
                kvv1 = __ldg(kv4 + lane + 32);
            }
            const __nv_bfloat162* k2_0 = reinterpret_cast<const __nv_bfloat162*>(&kvv0);
            const __nv_bfloat162* k2_1 = reinterpret_cast<const __nv_bfloat162*>(&kvv1);
            float2 kv_reg[8];
            float2 dot0 = make_float2(0.0f, 0.0f), dot1 = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(k2_0[j]);
                float2 f1 = __bfloat1622float2(k2_1[j]);
                kv_reg[j] = f0; kv_reg[4 + j] = f1;
                dot0 = attn_fma_f32x2(make_float2(q_reg[j * 2], q_reg[j * 2 + 1]), f0, dot0);
                dot1 = attn_fma_f32x2(make_float2(q_reg[8 + j * 2], q_reg[8 + j * 2 + 1]), f1, dot1);
            }
            float2 dsum = attn_add_f32x2(dot0, dot1);
            float dot = dsum.x + dsum.y;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            float sc = dot * softmax_scale;
            float new_max = fmaxf(max_s, sc);
            float scale_prev = expf(max_s - new_max);
            float p = expf(sc - new_max);
            sum_exp = sum_exp * scale_prev + p;
            max_s = new_max;
            float2 p2 = make_float2(p, p), sp2 = make_float2(scale_prev, scale_prev);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 cur = make_float2(acc_o[i * 2], acc_o[i * 2 + 1]);
                float2 nxt = attn_fma_f32x2(p2, kv_reg[i], attn_mul_f32x2(cur, sp2));
                acc_o[i * 2] = nxt.x; acc_o[i * 2 + 1] = nxt.y;
            }
        }
        float g_sum = sum_exp + expf(__ldg(attn_sink + h_idx) - max_s);
        float inv_sum = (sum_exp > 0.0f && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        float v0[8], v1[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v0[j * 2] = acc_o[j * 2] * inv_sum;
            v0[j * 2 + 1] = acc_o[j * 2 + 1] * inv_sum;
            float ob0 = acc_o[8 + j * 2] * inv_sum;
            float ob1 = acc_o[8 + j * 2 + 1] * inv_sum;
            if constexpr (FUSED_ROPE) {
                if (lane >= 24) {
                    float r0 = ob0 * rc[j] + ob1 * rs[j];
                    float r1 = -ob0 * rs[j] + ob1 * rc[j];
                    ob0 = r0; ob1 = r1;
                }
            }
            v1[j * 2] = ob0; v1[j * 2 + 1] = ob1;
        }
        if constexpr (WRITE_MXFP8) {
            int heads_per_g = n_heads / o_groups;
            int g = h_idx / heads_per_g;
            int h_in_g = h_idx - g * heads_per_g;
            int group_in_dim = heads_per_g * 512;
            int k_blks = group_in_dim >> 5;
            int pad_k = ((k_blks + 3) / 4) * 4;
            int pad_m = ((m + 127) / 128) * 128;
            size_t per_g_a_bytes = static_cast<size_t>(m) * group_in_dim;
            size_t per_g_sa_bytes = static_cast<size_t>(pad_m) * pad_k;
            uint8_t* dst_fp8 = o_fp8_grouped + g * per_g_a_bytes + static_cast<size_t>(m_idx) * group_in_dim;
            uint8_t* dst_sf = o_sf_grouped + g * per_g_sa_bytes;
            auto emit_half = [&](const float vv[8], int half_off) {
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(vv[i]));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, 1e-4f);
                float scaled = amax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(scaled);
                int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
                if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
                uint8_t ue8m0 = static_cast<uint8_t>(max(1, min(254, exp_u + 127)));
                float inv_s = __uint_as_float(static_cast<uint32_t>(254 - ue8m0) << 23);
                uint8_t qbytes[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    qbytes[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(
                        fminf(fmaxf(vv[i] * inv_s, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
                }
                int col = h_in_g * 512 + half_off + lane * 8;
                *reinterpret_cast<uint2*>(dst_fp8 + col) = *reinterpret_cast<const uint2*>(qbytes);
                if ((lane & 3) == 0) dst_sf[mla_swizzle_sf_idx(m_idx, col >> 5, pad_k)] = ue8m0;
            };
            emit_half(v0, 0);
            emit_half(v1, 256);
        } else {
            uint4* o4 = reinterpret_cast<uint4*>(o_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_idx) * 512);
            uint4 ov0, ov1;
            __nv_bfloat162* o2_0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
            __nv_bfloat162* o2_1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o2_0[j] = __floats2bfloat162_rn(v0[j * 2], v0[j * 2 + 1]);
                o2_1[j] = __floats2bfloat162_rn(v1[j * 2], v1[j * 2 + 1]);
            }
            o4[lane] = ov0;
            o4[lane + 32] = ov1;
        }
    }
}

// Single-Pass Fused Multi-Head-Group SM103 Tensor Core FlashMLA (for m >= 32, arbitrary M up to 1M!).
// Eliminates split_o HBM traffic, Stage-2 merge kernel launch, and the MLA_MAX_TOTAL_SPLITS cap while
// sharing each KV tile across WG_PER_CTA * 16 heads (16 / 32 / 64 heads per CTA) with 2- or 4-stage
// cp.async prefetching (4-stage hides Grace-C2C compress_kv latency at 0 occupancy loss on WG=4!).
template <bool FUSED_ROPE, bool WRITE_MXFP8, bool DUAL_KV, int WG_PER_CTA, int KV_STAGES = 2, bool QKV = false>
__global__ void __launch_bounds__(WG_PER_CTA * 128, (WG_PER_CTA == 1 ? 4 : (WG_PER_CTA == 2 ? 2 : 1)))
sparse_mla_tc_fused_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* __restrict__ o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int n_heads,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<MlaWgSmem<WG_PER_CTA, KV_STAGES>*>(smem_raw);

    const int hblk = blockIdx.x;
    const int m_idx = blockIdx.y;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;           // 0 .. WG_PER_CTA - 1
    const int w_in_g = (tid >> 5) & 3; // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_base = (hblk * WG_PER_CTA + wg) * 16;
    const int d_warp_base = w_in_g * 128;

    const int n_tiles = (topk + 15) >> 4;
    if (tid < WG_PER_CTA * 16) {
        sm.s_max[tid >> 4][tid & 15] = -1e30f;
        sm.s_sum[tid >> 4][tid & 15] = 0.0f;
    }

    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;
    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    const uint8_t* win_u8_seq = kv_u8;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * 512;
        win_u8_seq = kv_u8 + static_cast<size_t>(seq_slot) * window_size * DS_WIN_KV_BYTES;
        if constexpr (!QKV) {
            if (comp_kv_base != nullptr) {
                comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len * 512;
            }
        }
    }

    const int load_r_sub = tid >> 6; // 0 .. 2*WG_PER_CTA - 1
    const int load_c4 = tid & 63;    // 0..63
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_tile = [&](int tile, int buf) {
        int t_start = tile << 4;
        int32_t my_kv = (lane < 16 && (t_start + lane) < topk) ? __ldg(idx_row + t_start + lane) : -1;
        uint32_t vmask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_kv >= 0));
        if (tid < 16) sm.s_kv_idx[buf][tid] = my_kv;
        if (tid == 0) sm.s_any_valid[buf] = (vmask != 0u) ? 1 : 0;
        if (vmask != 0u) {
#pragma unroll
            for (int rb = 0; rb < 16; rb += 2 * WG_PER_CTA) {
                int r = rb + load_r_sub;
                int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                if (kv_i >= 0) {
                    if constexpr (QKV) {
                        if constexpr (DUAL_KV) {
                            if (kv_i < window_size) {
                                dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                                    win_u8_seq + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES, load_c4);
                            } else {
                                int c = kv_i - window_size;
                                int s_slot = seq_slots[m_idx];
                                size_t pidx = (comp_page_table != nullptr)
                                    ? ((static_cast<size_t>(__ldg(comp_page_table + static_cast<size_t>(s_slot) * comp_max_pages + (c >> DS_KV_PAGE_SHIFT))) << DS_KV_PAGE_SHIFT) + (c & DS_KV_PAGE_MASK))
                                    : (static_cast<size_t>(s_slot) * max_comp_len + c);
                                dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(
                                    comp_u8 + pidx * DS_COMP_KV_BYTES, load_c4);
                            }
                        } else {
                            dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                                kv_u8 + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES, load_c4);
                        }
                    } else {
                        const uint16_t* kv_ptr;
                        if constexpr (DUAL_KV) {
                            kv_ptr = (kv_i < window_size)
                                ? (win_kv_seq + static_cast<size_t>(kv_i) * 512)
                                : (comp_kv_seq + static_cast<size_t>(kv_i - window_size) * 512);
                        } else {
                            kv_ptr = kv_bf16 + static_cast<size_t>(kv_i) * 512;
                        }
                        mla_cp_async_16(dst4 + load_c4, reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                    }
                } else {
                    dst4[load_c4] = zero4;
                }
            }
        }
        if constexpr (!QKV) mla_cp_async_commit();
    };

    if (n_tiles > 0) prefetch_tile(0, 0);
    if constexpr (KV_STAGES == 4) {
        if (n_tiles > 1) prefetch_tile(1, 1);
        if (n_tiles > 2) prefetch_tile(2, 2);
    }

    const int h_lo = h_base + gid;
    const int h_hi = h_base + gid + 8;

    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_lo) * 512 + d_warp_base);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_hi) * 512 + d_warp_base);

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    if constexpr (FUSED_ROPE) {
        if (w_in_g == 3) {
            int pos = pos_ids[m_idx];
            const float* cs_ptr = cos_sin + static_cast<size_t>(pos) * rope_dim;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0 = __ldg(q_lo_row + ks * 8 + tid4);
                uint32_t a2 = __ldg(q_lo_row + ks * 8 + 4 + tid4);
                uint32_t a1 = __ldg(q_hi_row + ks * 8 + tid4);
                uint32_t a3 = __ldg(q_hi_row + ks * 8 + 4 + tid4);
                if (ks >= 4) {
                    int p0 = (ks - 4) * 8 + tid4;
                    int p1 = p0 + 4;
                    float c0 = __ldg(cs_ptr + p0 * 2);
                    float s0 = __ldg(cs_ptr + p0 * 2 + 1);
                    float c1 = __ldg(cs_ptr + p1 * 2);
                    float s1 = __ldg(cs_ptr + p1 * 2 + 1);
                    a0 = mla_apply_rope_u32(a0, c0, s0);
                    a1 = mla_apply_rope_u32(a1, c0, s0);
                    a2 = mla_apply_rope_u32(a2, c1, s1);
                    a3 = mla_apply_rope_u32(a3, c1, s1);
                }
                qa0[ks] = a0;
                qa1[ks] = a1;
                qa2[ks] = a2;
                qa3[ks] = a3;
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qa0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
                qa2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
                qa1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
                qa3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
            }
        }
    } else {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qa0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
            qa2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
            qa1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
            qa3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
        }
    }

    float acc_lo[16][2];
    float acc_hi[16][2];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_lo[dt][0] = 0.0f;
        acc_lo[dt][1] = 0.0f;
        acc_hi[dt][0] = 0.0f;
        acc_hi[dt][1] = 0.0f;
    }

    const int sh = (tid >> 3) & 15;
    const int sj = (tid & 7) * 2;
    const int d_u32_base = d_warp_base >> 1;
    const int mat = lane >> 3;
    const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
    const int qk_lcol = (mat & 1) << 2;
    const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
    const int pv_lcol = (mat >> 1) << 2;

    for (int tile = 0; tile < n_tiles; ++tile) {
        int cur_buf = tile & (KV_STAGES - 1);
        if constexpr (KV_STAGES == 4) {
            if (tile + 3 < n_tiles) {
                if (tile > 0) __syncthreads();
                prefetch_tile(tile + 3, (tile + 3) & 3);
                if constexpr (!QKV) mla_cp_async_wait<3>();
            } else if (tile + 2 < n_tiles) {
                if constexpr (!QKV) mla_cp_async_wait<2>();
            } else if (tile + 1 < n_tiles) {
                if constexpr (!QKV) mla_cp_async_wait<1>();
            } else {
                if constexpr (!QKV) mla_cp_async_wait<0>();
            }
        } else {
            int nxt_buf = cur_buf ^ 1;
            bool has_next = (tile + 1 < n_tiles);
            if (has_next) {
                if (tile > 0) __syncthreads();
                prefetch_tile(tile + 1, nxt_buf);
                if constexpr (!QKV) mla_cp_async_wait<1>();
            } else {
                if constexpr (!QKV) mla_cp_async_wait<0>();
            }
        }
        __syncthreads();

        if (sm.s_any_valid[cur_buf] != 0) {
            const uint32_t (*kv_cur)[260] = sm.s_kv[cur_buf];

            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                mla_ldmatrix_x4(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &kv_cur[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    s0_0, s0_1, s0_2, s0_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_0, kb1_0,
                    s0_0, s0_1, s0_2, s0_3);
                mla_mma_m16n8k16_bf16_f32(
                    s1_0, s1_1, s1_2, s1_3,
                    qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                    kb0_1, kb1_1,
                    s1_0, s1_1, s1_2, s1_3);
            }
            int swz_st = (gid & 2) << 1;
            sm.s_scores[wg][w_in_g][gid][tid4 ^ swz_st] = make_float2(s0_0, s0_1);
            sm.s_scores[wg][w_in_g][gid + 8][tid4 ^ swz_st] = make_float2(s0_2, s0_3);
            sm.s_scores[wg][w_in_g][gid][(4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
            sm.s_scores[wg][w_in_g][gid + 8][(4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
            __syncthreads();

            int32_t idx0 = sm.s_kv_idx[cur_buf][sj];
            int32_t idx1 = sm.s_kv_idx[cur_buf][sj + 1];
            int c2_swz = (tid & 7) ^ ((sh & 2) << 1);
            float2 sv0 = sm.s_scores[wg][0][sh][c2_swz];
            float2 sv1 = sm.s_scores[wg][1][sh][c2_swz];
            float2 sv2 = sm.s_scores[wg][2][sh][c2_swz];
            float2 sv3 = sm.s_scores[wg][3][sh][c2_swz];
            float sc0 = (idx0 >= 0) ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc1 = (idx1 >= 0) ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = ((tid & 7) == 0) ? sm.s_max[wg][sh] : 0.0f;
            old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? __expf(old_m - new_m) : 0.0f;
            float p0 = (idx0 >= 0) ? __expf(sc0 - new_m) : 0.0f;
            float p1 = (idx1 >= 0) ? __expf(sc1 - new_m) : 0.0f;
            float tsum = p0 + p1;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 p2 = __floats2bfloat162_rn(p0, p1);
            sm.s_p[wg][sh][(tid & 7) ^ (sh & 4)] = *reinterpret_cast<const uint32_t*>(&p2);
            if ((tid & 7) == 0) {
                sm.s_scale_prev[wg][sh] = sp_prev;
                sm.s_max[wg][sh] = new_m;
                sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
            }
            __syncthreads();

            float sc_lo = sm.s_scale_prev[wg][gid];
            float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_lo[dt][0] *= sc_lo;
                acc_lo[dt][1] *= sc_lo;
                acc_hi[dt][0] *= sc_hi;
                acc_hi[dt][1] *= sc_hi;
            }
            int p_swz = gid & 4;
            uint32_t pa0 = sm.s_p[wg][gid][tid4 ^ p_swz];
            uint32_t pa1 = sm.s_p[wg][gid + 8][tid4 ^ p_swz];
            uint32_t pa2 = sm.s_p[wg][gid][(4 + tid4) ^ p_swz];
            uint32_t pa3 = sm.s_p[wg][gid + 8][(4 + tid4) ^ p_swz];

#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int dt0 = dp * 2;
                int dt1 = dt0 + 1;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                mla_ldmatrix_x4_trans(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &kv_cur[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1],
                    pa0, pa1, pa2, pa3,
                    vb0_0, vb1_0,
                    acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1]);
                mla_mma_m16n8k16_bf16_f32(
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1],
                    pa0, pa1, pa2, pa3,
                    vb0_1, vb1_1,
                    acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1]);
            }
        }
    }

    const float sink_lo = __ldg(attn_sink + h_lo);
    const float sink_hi = __ldg(attn_sink + h_hi);
    const float sum_lo = sm.s_sum[wg][gid];
    const float sum_hi = sm.s_sum[wg][gid + 8];
    const float inv_lo = (sum_lo > 0.0f) ? (1.0f / (sum_lo + expf(sink_lo - sm.s_max[wg][gid]))) : 0.0f;
    const float inv_hi = (sum_hi > 0.0f) ? (1.0f / (sum_hi + expf(sink_hi - sm.s_max[wg][gid + 8]))) : 0.0f;

    const float* cs_epilogue = nullptr;
    if constexpr (FUSED_ROPE) {
        if (w_in_g == 3) {
            cs_epilogue = cos_sin + static_cast<size_t>(pos_ids[m_idx]) * rope_dim;
        }
    }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        float l0 = acc_lo[dt][0] * inv_lo;
        float l1 = acc_lo[dt][1] * inv_lo;
        float h0 = acc_hi[dt][0] * inv_hi;
        float h1 = acc_hi[dt][1] * inv_hi;
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3 && dt >= 8) {
                int rp = (dt - 8) * 4 + tid4;
                float c = __ldg(cs_epilogue + rp * 2);
                float s = __ldg(cs_epilogue + rp * 2 + 1);
                float rl0 = l0 * c + l1 * s;
                float rl1 = -l0 * s + l1 * c;
                float rh0 = h0 * c + h1 * s;
                float rh1 = -h0 * s + h1 * c;
                l0 = rl0;
                l1 = rl1;
                h0 = rh0;
                h1 = rh1;
            }
        }
        acc_lo[dt][0] = l0;
        acc_lo[dt][1] = l1;
        acc_hi[dt][0] = h0;
        acc_hi[dt][1] = h1;
    }

    mla_emit_warp_128d<WRITE_MXFP8>(
        acc_lo, acc_hi, true, true, m_idx, m_idx, h_lo, h_hi,
        d_warp_base, tid4, m, n_heads, o_groups, o_bf16, o_fp8_grouped, o_sf_grouped);
}

struct alignas(16) MlaWgKv32Smem {
    alignas(16) uint32_t s_kv[3][32][260];
    alignas(16) float2   s_scores[4][4][16][16];
    uint32_t s_p[4][16][16];
    float    s_max[4][16];
    float    s_sum[4][16];
    float    s_scale_prev[4][16];
    int32_t  s_kv_idx[3][32];
    int      s_any_valid[3];
};

template <bool FUSED_ROPE, bool WRITE_MXFP8, bool DUAL_KV, bool QKV = false>
__global__ void __launch_bounds__(512, 1)
sparse_mla_tc_fused_kv32_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint16_t* __restrict__ o_bf16,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m,
    int n_heads,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<MlaWgKv32Smem*>(smem_raw);

    const int hblk = blockIdx.x;
    const int m_idx = blockIdx.y;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int w_in_g = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int h_base = (hblk * 4 + wg) * 16;
    const int d_warp_base = w_in_g * 128;

    const int n_tiles = (topk + 31) >> 5;
    if (tid < 64) {
        sm.s_max[tid >> 4][tid & 15] = -1e30f;
        sm.s_sum[tid >> 4][tid & 15] = 0.0f;
    }

    const int32_t* idx_row = topk_idxs + static_cast<size_t>(m_idx) * topk;
    const uint16_t* kv_bf16 = reinterpret_cast<const uint16_t*>(kv_bf16_raw);
    const uint16_t* comp_kv_base = reinterpret_cast<const uint16_t*>(comp_kv_base_raw);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_bf16_raw);
    const uint8_t* comp_u8 = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const uint16_t* win_kv_seq = kv_bf16;
    const uint16_t* comp_kv_seq = comp_kv_base;
    const uint8_t* win_u8_seq = kv_u8;
    const uint8_t* comp_u8_seq = comp_u8;
    const int32_t* comp_pt_row = nullptr;
    if constexpr (DUAL_KV) {
        int seq_slot = seq_slots[m_idx];
        win_kv_seq = kv_bf16 + static_cast<size_t>(seq_slot) * window_size * 512;
        win_u8_seq = kv_u8 + static_cast<size_t>(seq_slot) * window_size * DS_WIN_KV_BYTES;
        if (comp_kv_base != nullptr) {
            comp_kv_seq = comp_kv_base + static_cast<size_t>(seq_slot) * max_comp_len * 512;
            comp_u8_seq = comp_u8 + static_cast<size_t>(seq_slot) * max_comp_len * DS_COMP_KV_BYTES;
            if (comp_page_table != nullptr) {
                comp_pt_row = comp_page_table + static_cast<size_t>(seq_slot) * comp_max_pages;
            }
        }
    }

    const int load_r_sub = tid >> 6; // 0..7
    const int load_c4 = tid & 63;    // 0..63
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_tile = [&](int tile, int buf) {
        int t_start = tile << 5;
        int32_t my_kv = ((t_start + lane) < topk) ? __ldg(idx_row + t_start + lane) : -1;
        uint32_t vmask = __ballot_sync(0xFFFFFFFFu, my_kv >= 0);
        if (tid < 32) sm.s_kv_idx[buf][tid] = my_kv;
        if (tid == 0) sm.s_any_valid[buf] = (vmask != 0u) ? 1 : 0;
        if (vmask != 0u) {
#pragma unroll
            for (int rb = 0; rb < 32; rb += 8) {
                int r = rb + load_r_sub;
                int32_t kv_i = __shfl_sync(0xFFFFFFFFu, my_kv, r);
                uint4* dst4 = reinterpret_cast<uint4*>(sm.s_kv[buf][r]);
                if (kv_i >= 0) {
                    if constexpr (QKV) {
                        if constexpr (DUAL_KV) {
                            if (kv_i < window_size) {
                                dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                                    win_u8_seq + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES, load_c4);
                            } else {
                                dst4[load_c4] = ds_load_comp_fp4_as_bf16x8(
                                    ds_attn_comp_row_u8(comp_u8, comp_pt_row, comp_u8_seq, kv_i - window_size), load_c4);
                            }
                        } else {
                            dst4[load_c4] = ds_load_win_mxfp8_as_bf16x8(
                                kv_u8 + static_cast<size_t>(kv_i) * DS_WIN_KV_BYTES, load_c4);
                        }
                    } else {
                        const uint16_t* kv_ptr;
                        if constexpr (DUAL_KV) {
                            kv_ptr = (kv_i < window_size)
                                ? (win_kv_seq + static_cast<size_t>(kv_i) * 512)
                                : (comp_kv_seq + static_cast<size_t>(kv_i - window_size) * 512);
                        } else {
                            kv_ptr = kv_bf16 + static_cast<size_t>(kv_i) * 512;
                        }
                        mla_cp_async_16(dst4 + load_c4, reinterpret_cast<const uint4*>(kv_ptr) + load_c4);
                    }
                } else {
                    dst4[load_c4] = zero4;
                }
            }
        }
        if constexpr (!QKV) mla_cp_async_commit();
    };

    if (n_tiles > 0) prefetch_tile(0, 0);
    if (n_tiles > 1) prefetch_tile(1, 1);

    const int h_lo = h_base + gid;
    const int h_hi = h_base + gid + 8;

    const uint32_t* q_lo_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_lo) * 512 + d_warp_base);
    const uint32_t* q_hi_row = reinterpret_cast<const uint32_t*>(
        q_bf16 + (static_cast<size_t>(m_idx) * n_heads + h_hi) * 512 + d_warp_base);

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    if constexpr (FUSED_ROPE) {
        if (w_in_g == 3) {
            int pos = pos_ids[m_idx];
            const float* cs_ptr = cos_sin + static_cast<size_t>(pos) * rope_dim;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0 = __ldg(q_lo_row + ks * 8 + tid4);
                uint32_t a2 = __ldg(q_lo_row + ks * 8 + 4 + tid4);
                uint32_t a1 = __ldg(q_hi_row + ks * 8 + tid4);
                uint32_t a3 = __ldg(q_hi_row + ks * 8 + 4 + tid4);
                if (ks >= 4) {
                    int p0 = (ks - 4) * 8 + tid4;
                    int p1 = p0 + 4;
                    float c0 = __ldg(cs_ptr + p0 * 2);
                    float s0 = __ldg(cs_ptr + p0 * 2 + 1);
                    float c1 = __ldg(cs_ptr + p1 * 2);
                    float s1 = __ldg(cs_ptr + p1 * 2 + 1);
                    a0 = mla_apply_rope_u32(a0, c0, s0);
                    a1 = mla_apply_rope_u32(a1, c0, s0);
                    a2 = mla_apply_rope_u32(a2, c1, s1);
                    a3 = mla_apply_rope_u32(a3, c1, s1);
                }
                qa0[ks] = a0; qa1[ks] = a1; qa2[ks] = a2; qa3[ks] = a3;
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qa0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
                qa2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
                qa1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
                qa3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
            }
        }
    } else {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qa0[ks] = __ldg(q_lo_row + ks * 8 + tid4);
            qa2[ks] = __ldg(q_lo_row + ks * 8 + 4 + tid4);
            qa1[ks] = __ldg(q_hi_row + ks * 8 + tid4);
            qa3[ks] = __ldg(q_hi_row + ks * 8 + 4 + tid4);
        }
    }

    float acc_lo[16][2];
    float acc_hi[16][2];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_lo[dt][0] = 0.0f; acc_lo[dt][1] = 0.0f;
        acc_hi[dt][0] = 0.0f; acc_hi[dt][1] = 0.0f;
    }

    const int sh = (tid >> 3) & 15;
    const int c2 = tid & 7;
    const int d_u32_base = d_warp_base >> 1;
    const int mat = lane >> 3;
    const int qk_lrow = (lane & 7) + ((mat >> 1) << 3);
    const int qk_lcol = (mat & 1) << 2;
    const int pv_lrow = (lane & 7) + ((mat & 1) << 3);
    const int pv_lcol = (mat >> 1) << 2;

    for (int tile = 0; tile < n_tiles; ++tile) {
        int cur_buf = tile % 3;
        if (tile + 2 < n_tiles) {
            if (tile > 0) __syncthreads();
            prefetch_tile(tile + 2, (tile + 2) % 3);
            if constexpr (!QKV) mla_cp_async_wait<2>();
        } else if (tile + 1 < n_tiles) {
            if constexpr (!QKV) mla_cp_async_wait<1>();
        } else {
            if constexpr (!QKV) mla_cp_async_wait<0>();
        }
        __syncthreads();

        if (sm.s_any_valid[cur_buf] != 0) {
            const uint32_t (*kv_cur)[260] = sm.s_kv[cur_buf];

#pragma unroll 1
            for (int k_sub = 0; k_sub < 2; ++k_sub) {
                const uint32_t (*kv_sub)[260] = kv_cur + k_sub * 16;
                float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
                float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                    mla_ldmatrix_x4(
                        kb0_0, kb1_0, kb0_1, kb1_1,
                        &kv_sub[qk_lrow][d_u32_base + ks * 8 + qk_lcol]);
                    mla_mma_m16n8k16_bf16_f32(
                        s0_0, s0_1, s0_2, s0_3,
                        qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                        kb0_0, kb1_0,
                        s0_0, s0_1, s0_2, s0_3);
                    mla_mma_m16n8k16_bf16_f32(
                        s1_0, s1_1, s1_2, s1_3,
                        qa0[ks], qa1[ks], qa2[ks], qa3[ks],
                        kb0_1, kb1_1,
                        s1_0, s1_1, s1_2, s1_3);
                }
                int cb = k_sub * 8;
                int swz_st = ((gid & 1) << 3) | ((gid & 2) << 1);
                sm.s_scores[wg][w_in_g][gid][(cb + tid4) ^ swz_st] = make_float2(s0_0, s0_1);
                sm.s_scores[wg][w_in_g][gid + 8][(cb + tid4) ^ swz_st] = make_float2(s0_2, s0_3);
                sm.s_scores[wg][w_in_g][gid][(cb + 4 + tid4) ^ swz_st] = make_float2(s1_0, s1_1);
                sm.s_scores[wg][w_in_g][gid + 8][(cb + 4 + tid4) ^ swz_st] = make_float2(s1_2, s1_3);
            }
            __syncthreads();

            int sj = c2 * 2;
            int swz_ld = ((sh & 1) << 3) | ((sh & 2) << 1);
            int c2_swz0 = c2 ^ swz_ld;
            int c2_swz1 = (8 + c2) ^ swz_ld;
            float2 sv0 = sm.s_scores[wg][0][sh][c2_swz0];
            float2 sv1 = sm.s_scores[wg][1][sh][c2_swz0];
            float2 sv2 = sm.s_scores[wg][2][sh][c2_swz0];
            float2 sv3 = sm.s_scores[wg][3][sh][c2_swz0];
            float sc0 = (sm.s_kv_idx[cur_buf][sj] >= 0) ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc1 = (sm.s_kv_idx[cur_buf][sj + 1] >= 0) ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            sv0 = sm.s_scores[wg][0][sh][c2_swz1];
            sv1 = sm.s_scores[wg][1][sh][c2_swz1];
            sv2 = sm.s_scores[wg][2][sh][c2_swz1];
            sv3 = sm.s_scores[wg][3][sh][c2_swz1];
            float sc2 = (sm.s_kv_idx[cur_buf][16 + sj] >= 0) ? ((sv0.x + sv1.x + sv2.x + sv3.x) * softmax_scale) : -1e30f;
            float sc3 = (sm.s_kv_idx[cur_buf][16 + sj + 1] >= 0) ? ((sv0.y + sv1.y + sv2.y + sv3.y) * softmax_scale) : -1e30f;
            float tmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));

            float old_m = (c2 == 0) ? sm.s_max[wg][sh] : 0.0f;
            old_m = __shfl_sync(0xFFFFFFFFu, old_m, lane & ~7);
            float new_m = fmaxf(old_m, tmax);
            float sp_prev = (old_m > -1e29f) ? __expf(old_m - new_m) : 0.0f;
            float p0 = (sc0 > -1e29f) ? __expf(sc0 - new_m) : 0.0f;
            float p1 = (sc1 > -1e29f) ? __expf(sc1 - new_m) : 0.0f;
            float p2_v = (sc2 > -1e29f) ? __expf(sc2 - new_m) : 0.0f;
            float p3 = (sc3 > -1e29f) ? __expf(sc3 - new_m) : 0.0f;
            float tsum = (p0 + p1) + (p2_v + p3);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);

            __nv_bfloat162 pk0 = __floats2bfloat162_rn(p0, p1);
            __nv_bfloat162 pk1 = __floats2bfloat162_rn(p2_v, p3);
            int p_st_swz = ((sh & 2) << 2) | (sh & 4);
            sm.s_p[wg][sh][c2 ^ p_st_swz] = *reinterpret_cast<const uint32_t*>(&pk0);
            sm.s_p[wg][sh][(8 + c2) ^ p_st_swz] = *reinterpret_cast<const uint32_t*>(&pk1);
            if (c2 == 0) {
                sm.s_scale_prev[wg][sh] = sp_prev;
                sm.s_max[wg][sh] = new_m;
                sm.s_sum[wg][sh] = sm.s_sum[wg][sh] * sp_prev + tsum;
            }
            __syncthreads();

            float sc_lo = sm.s_scale_prev[wg][gid];
            float sc_hi = sm.s_scale_prev[wg][gid + 8];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_lo[dt][0] *= sc_lo;
                acc_lo[dt][1] *= sc_lo;
                acc_hi[dt][0] *= sc_hi;
                acc_hi[dt][1] *= sc_hi;
            }

            int p_ld_swz = ((gid & 2) << 2) | (gid & 4);
#pragma unroll 1
            for (int k_sub = 0; k_sub < 2; ++k_sub) {
                int pb = k_sub * 8;
                uint32_t pa0 = sm.s_p[wg][gid][(pb + tid4) ^ p_ld_swz];
                uint32_t pa1 = sm.s_p[wg][gid + 8][(pb + tid4) ^ p_ld_swz];
                uint32_t pa2 = sm.s_p[wg][gid][(pb + 4 + tid4) ^ p_ld_swz];
                uint32_t pa3 = sm.s_p[wg][gid + 8][(pb + 4 + tid4) ^ p_ld_swz];
                const uint32_t (*kv_sub)[260] = kv_cur + k_sub * 16;
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    int dt0 = dp * 2;
                    int dt1 = dt0 + 1;
                    uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                    mla_ldmatrix_x4_trans(
                        vb0_0, vb1_0, vb0_1, vb1_1,
                        &kv_sub[pv_lrow][d_u32_base + dp * 8 + pv_lcol]);
                    mla_mma_m16n8k16_bf16_f32(
                        acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1],
                        pa0, pa1, pa2, pa3,
                        vb0_0, vb1_0,
                        acc_lo[dt0][0], acc_lo[dt0][1], acc_hi[dt0][0], acc_hi[dt0][1]);
                    mla_mma_m16n8k16_bf16_f32(
                        acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1],
                        pa0, pa1, pa2, pa3,
                        vb0_1, vb1_1,
                        acc_lo[dt1][0], acc_lo[dt1][1], acc_hi[dt1][0], acc_hi[dt1][1]);
                }
            }
        }
    }

    const float sink_lo = __ldg(attn_sink + h_lo);
    const float sink_hi = __ldg(attn_sink + h_hi);
    const float sum_lo = sm.s_sum[wg][gid];
    const float sum_hi = sm.s_sum[wg][gid + 8];
    const float inv_lo = (sum_lo > 0.0f) ? (1.0f / (sum_lo + expf(sink_lo - sm.s_max[wg][gid]))) : 0.0f;
    const float inv_hi = (sum_hi > 0.0f) ? (1.0f / (sum_hi + expf(sink_hi - sm.s_max[wg][gid + 8]))) : 0.0f;

    const float* cs_epilogue = nullptr;
    if constexpr (FUSED_ROPE) {
        if (w_in_g == 3) {
            cs_epilogue = cos_sin + static_cast<size_t>(pos_ids[m_idx]) * rope_dim;
        }
    }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        float l0 = acc_lo[dt][0] * inv_lo;
        float l1 = acc_lo[dt][1] * inv_lo;
        float h0 = acc_hi[dt][0] * inv_hi;
        float h1 = acc_hi[dt][1] * inv_hi;
        if constexpr (FUSED_ROPE) {
            if (w_in_g == 3 && dt >= 8) {
                int rp = (dt - 8) * 4 + tid4;
                float c = __ldg(cs_epilogue + rp * 2);
                float s = __ldg(cs_epilogue + rp * 2 + 1);
                float rl0 = l0 * c + l1 * s;
                float rl1 = -l0 * s + l1 * c;
                float rh0 = h0 * c + h1 * s;
                float rh1 = -h0 * s + h1 * c;
                l0 = rl0; l1 = rl1; h0 = rh0; h1 = rh1;
            }
        }
        acc_lo[dt][0] = l0; acc_lo[dt][1] = l1;
        acc_hi[dt][0] = h0; acc_hi[dt][1] = h1;
    }

    mla_emit_warp_128d<WRITE_MXFP8>(
        acc_lo, acc_hi, true, true, m_idx, m_idx, h_lo, h_hi,
        d_warp_base, tid4, m, n_heads, o_groups, o_bf16, o_fp8_grouped, o_sf_grouped);
}

static inline int choose_mla_splits(int m, int n_heads, int topk) {
    int n_tiles = (topk + 15) >> 4;
    int n_hgrp = n_heads >> 4;
    int max_sp = min(32, MLA_MAX_TOTAL_SPLITS / max(1, m));
    int want_sp = (128 + m * n_hgrp - 1) / (m * n_hgrp);
    if (m == 1 && n_tiles == 40) want_sp = 20; // exact 2 tiles/CTA, 80 CTAs, zero wave tail
    if (m == 2 && n_tiles == 40) want_sp = 10; // exact 4 tiles/CTA, 80 CTAs
    int sp = min(n_tiles, min(max_sp, want_sp));
    return max(1, sp);
}

// =============================================================================
// Blackwell SM103 native tcgen05 BF16 FlashMLA (KV_TILE=128, M=128 QK & PV)
//
// Transposes QK^T into S^T[128 keys, 64 heads] = K[128, 512] @ Q[64, 512]^T
// and PV into O[512 dims, 64 heads] += V[512, 128] @ P[128, 64] so BOTH QK
// and PV run at full M=128 Blackwell tcgen05.mma.cta_group::1.kind::f16
// throughput (5 tiles for topk=640 vs 20 tiles in kv32). Overlaps next-tile
// KV pointer precomputation behind QK MMA and next-tile half0 cp.async behind
// PV half1, with zero-BSSY batched softmax and hardware cvt.e4m3x2 epilogue.
// =============================================================================

__device__ __forceinline__ uint32_t mla_tc5_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mla_tc5_cp16(void* s, const void* g) {
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(mla_tc5_u32(s)), "l"(g));
}

__device__ __forceinline__ uint64_t mla_tc5_sdesc(uint32_t a, uint32_t lbo, uint32_t sbo) {
    return ((uint64_t)((a & 0x3FFFFu) >> 4))
         | (((uint64_t)((lbo & 0x3FFFFu) >> 4)) << 16)
         | (((uint64_t)((sbo & 0x3FFFFu) >> 4)) << 32)
         | (1ULL << 46);
}

__device__ __forceinline__ uint32_t mla_tc5_idesc(int m_dim, int n_dim, int tA, int tB) {
    return (1u << 4) | (1u << 7) | (1u << 10)
         | ((uint32_t)(tA & 1) << 15)
         | ((uint32_t)(tB & 1) << 16)
         | ((uint32_t)((n_dim >> 3) & 63) << 17)
         | ((uint32_t)((m_dim >> 4) & 31) << 24);
}

__device__ __forceinline__ void mla_tc5_mbar_init(uint32_t a, uint32_t c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(c));
}

__device__ __forceinline__ void mla_tc5_mbar_wait(uint32_t a, uint32_t ph) {
    asm volatile(
        "{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
        :: "r"(a), "r"(ph) : "memory");
}

__device__ __forceinline__ void mla_tc5_mma(uint32_t d, uint64_t da, uint64_t db, uint32_t id, int en) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n"
        :: "r"(d), "l"(da), "l"(db), "r"(id), "r"(en));
}

__device__ __forceinline__ void mla_tc5_commit(uint32_t a) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(a));
}

__device__ __forceinline__ void mla_tc5_ld16(float o[16], uint32_t a) {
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

__device__ __forceinline__ void mla_tc5_ld32(float o[32], uint32_t a) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
        : "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3]),
          "=f"(o[4]), "=f"(o[5]), "=f"(o[6]), "=f"(o[7]),
          "=f"(o[8]), "=f"(o[9]), "=f"(o[10]), "=f"(o[11]),
          "=f"(o[12]), "=f"(o[13]), "=f"(o[14]), "=f"(o[15]),
          "=f"(o[16]), "=f"(o[17]), "=f"(o[18]), "=f"(o[19]),
          "=f"(o[20]), "=f"(o[21]), "=f"(o[22]), "=f"(o[23]),
          "=f"(o[24]), "=f"(o[25]), "=f"(o[26]), "=f"(o[27]),
          "=f"(o[28]), "=f"(o[29]), "=f"(o[30]), "=f"(o[31])
        : "r"(a));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void mla_tc5_st16(const float in[16], uint32_t a) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
        "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};\n"
        :: "r"(a),
           "f"(in[0]), "f"(in[1]), "f"(in[2]), "f"(in[3]),
           "f"(in[4]), "f"(in[5]), "f"(in[6]), "f"(in[7]),
           "f"(in[8]), "f"(in[9]), "f"(in[10]), "f"(in[11]),
           "f"(in[12]), "f"(in[13]), "f"(in[14]), "f"(in[15]));
    asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ float mla_tc5_redux_max(float v) {
    float r;
    asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;\n" : "=f"(r) : "f"(v));
    return r;
}

__device__ __forceinline__ float mla_tc5_redux_maxabs(float v) {
    float r;
    asm volatile("redux.sync.max.abs.f32 %0, %1, 0xffffffff;\n" : "=f"(r) : "f"(v));
    return r;
}

__device__ __forceinline__ float mla_tc5_ex2_ftz(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint16_t mla_tc5_cvt_e4m3x2(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(b), "f"(a));
    return out;
}

__device__ __forceinline__ uint32_t mla_tc5_apply_rope_u32(uint32_t u, float c, float s) {
    __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f = __bfloat1622float2(b);
    __nv_bfloat162 o = __floats2bfloat162_rn(f.x * c - f.y * s, f.x * s + f.y * c);
    return *reinterpret_cast<const uint32_t*>(&o);
}

static constexpr uint32_t MLA_TC5_Q64_LBO = 65 * 16;    // 1040 B
static constexpr uint32_t MLA_TC5_KV128_LBO = 129 * 16; // 2064 B
static constexpr float MLA_TC5_LOG2E = 1.44269504088896340736f;

struct alignas(128) MlaTc5Kv128Smem {
    uint16_t s_q[64][65][8];       // 66,560 B
    uint16_t s_kv[64][129][8];     // 132,096 B
    uint16_t s_p[16][65][8];       // 16,640 B
    const void* s_ptr[128];        // 1,024 B
    uint8_t  s_valid[2][128];      // 256 B (0=invalid, 1=win_kv, 2=comp_kv; double-buffered)
    float    s_lw_max[4][64];      // 1,024 B
    float    s_lw_sum[4][64];      // 1,024 B
    float    s_max[64];            // 256 B
    float    s_new_max[64];        // 256 B
    float    s_sum[64];            // 256 B
    float    s_sp_prev[64];        // 256 B
    float    s_inv_sum[64];        // 256 B
    uint32_t s_any_valid[2][4];    // 32 B (double-buffered, race-free)
    uint64_t mbar_qk;
    uint64_t mbar_dc[4];
    uint32_t tmem_base;
};

template <bool QKV = false>
__global__ void __launch_bounds__(512, 1)
sparse_mla_tc5_kv128_m128_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ kv_bf16_raw,
    const void* __restrict__ comp_kv_base_raw,
    const int32_t* __restrict__ seq_slots,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ pos_ids,
    uint8_t* __restrict__ o_fp8_grouped,
    uint8_t* __restrict__ o_sf_grouped,
    int m, int n_heads, int rope_dim, int o_groups,
    int window_size, int max_comp_len, int topk, float softmax_scale,
    const int32_t* __restrict__ comp_page_table = nullptr,
    int comp_max_pages = 0) {
    extern __shared__ __align__(128) uint8_t raw[];
    auto& sm = *reinterpret_cast<MlaTc5Kv128Smem*>(raw);
    const int hblk = blockIdx.x, m_idx = blockIdx.y, h_base = hblk * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2, lw = warp & 3;

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n"
                     :: "r"(mla_tc5_u32(&sm.tmem_base)));
    }
    if (tid == 0) {
        mla_tc5_mbar_init(mla_tc5_u32(&sm.mbar_qk), 1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) mla_tc5_mbar_init(mla_tc5_u32(&sm.mbar_dc[i]), 1);
    }
    if (tid < 64) { sm.s_max[tid] = -1e30f; sm.s_sum[tid] = 0.0f; }

    int seq_slot = seq_slots[m_idx];
    const uint16_t* win_seq = reinterpret_cast<const uint16_t*>(kv_bf16_raw) + (size_t)seq_slot * window_size * 512;
    const uint16_t* comp_seq = comp_kv_base_raw ? (reinterpret_cast<const uint16_t*>(comp_kv_base_raw) + (size_t)seq_slot * max_comp_len * 512) : nullptr;
    const uint8_t* win_u8_seq = reinterpret_cast<const uint8_t*>(kv_bf16_raw) + (size_t)seq_slot * window_size * DS_WIN_KV_BYTES;
    const uint8_t* comp_u8_base = reinterpret_cast<const uint8_t*>(comp_kv_base_raw);
    const uint8_t* comp_u8_seq = comp_kv_base_raw ? (comp_u8_base + (size_t)seq_slot * max_comp_len * DS_COMP_KV_BYTES) : nullptr;
    const int32_t* comp_pt_row = (comp_kv_base_raw && comp_page_table)
        ? (comp_page_table + (size_t)seq_slot * comp_max_pages)
        : nullptr;
    const int32_t* idx_row = topk_idxs + (size_t)m_idx * topk;
    const int n_tiles = (topk + 127) >> 7;

    auto resolve_kv_ptr = [&](int32_t kv_i, const void*& out_p, uint8_t& out_tag) {
        if (kv_i < 0) {
            out_p = nullptr;
            out_tag = 0;
        } else if (kv_i < window_size) {
            out_p = QKV
                ? static_cast<const void*>(win_u8_seq + (size_t)kv_i * DS_WIN_KV_BYTES)
                : static_cast<const void*>(win_seq + (size_t)kv_i * 512);
            out_tag = 1;
        } else {
            out_p = QKV
                ? static_cast<const void*>(ds_attn_comp_row_u8(comp_u8_base, comp_pt_row, comp_u8_seq, kv_i - window_size))
                : static_cast<const void*>(comp_seq + (size_t)(kv_i - window_size) * 512);
            out_tag = 2;
        }
    };

    if (tid < 128) {
        int32_t kv_i = (tid < topk) ? __ldg(idx_row + tid) : -1;
        const void* p = nullptr;
        uint8_t tag = 0;
        resolve_kv_ptr(kv_i, p, tag);
        sm.s_ptr[tid] = p;
        sm.s_valid[0][tid] = tag;
        uint32_t any_w = __any_sync(0xFFFFFFFFu, kv_i >= 0);
        if (lane == 0) sm.s_any_valid[0][warp] = any_w;
    }

    // Issue ALL 64 d_blks of Q via non-blocking cp.async FIRST (including RoPE dims 56..63!),
    // sync s_ptr immediately (zero synchronous __ldg stalls!), then issue Tile 0 KV quarters
    // in parallel and apply Q RoPE in SMEM while Tile 0 KV streams from HBM/L2!
    const int r_sub = tid >> 6; // 0..7
    const int d_blk = tid & 63; // 0..63
    const int d_off = d_blk * 8;
    const float* cs_ptr = cos_sin + (size_t)pos_ids[m_idx] * rope_dim;
    const uint16_t* q_tok = q_bf16 + ((size_t)m_idx * n_heads + h_base) * 512;
    #pragma unroll
    for (int rb = 0; rb < 64; rb += 8) {
        mla_tc5_cp16(&sm.s_q[d_blk][rb + r_sub][0], q_tok + (rb + r_sub) * 512 + d_off);
    }
    mla_cp_async_commit();
    __syncthreads();

    // 4-quarter D-dimension KV loader: 512 threads load 16 d_blks x 128 rows = 32 KiB (128B coalesced)
    const int q_d = tid & 15;
    const int q_r = tid >> 4;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    auto load_dc = [&](int dc, int buf_idx) {
        int db = dc * 16 + q_d;
        int dof = db * 8;
        #pragma unroll
        for (int rb = 0; rb < 128; rb += 32) {
            int r = rb + q_r;
            const void* p = sm.s_ptr[r];
            if (p != nullptr) {
                if constexpr (QKV) {
                    uint8_t tag = sm.s_valid[buf_idx][r];
                    const uint8_t* pu8 = reinterpret_cast<const uint8_t*>(p);
                    *reinterpret_cast<uint4*>(&sm.s_kv[db][r][0]) = (tag == 1)
                        ? ds_load_win_mxfp8_as_bf16x8(pu8, db)
                        : ds_load_comp_fp4_as_bf16x8(pu8, db);
                } else {
                    mla_tc5_cp16(&sm.s_kv[db][r][0], reinterpret_cast<const uint16_t*>(p) + dof);
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.s_kv[db][r][0]) = zero4;
            }
        }
        if constexpr (!QKV) mla_cp_async_commit();
    };

    uint32_t cur_any = (n_tiles > 0)
        ? (sm.s_any_valid[0][0] | sm.s_any_valid[0][1] | sm.s_any_valid[0][2] | sm.s_any_valid[0][3])
        : 0u;
    if (cur_any) {
        load_dc(0, 0);
        load_dc(1, 0);
        load_dc(2, 0);
        load_dc(3, 0);
    }
    if constexpr (QKV) {
        mla_cp_async_wait<0>(); // wait for s_q cp.async
    } else if (cur_any) {
        mla_cp_async_wait<4>();
    } else {
        mla_cp_async_wait<0>();
    }
    if (d_blk >= 56) {
        int rp_base = (d_blk - 56) * 4;
        float c0 = __ldg(cs_ptr + (rp_base + 0) * 2), s0 = __ldg(cs_ptr + (rp_base + 0) * 2 + 1);
        float c1 = __ldg(cs_ptr + (rp_base + 1) * 2), s1 = __ldg(cs_ptr + (rp_base + 1) * 2 + 1);
        float c2 = __ldg(cs_ptr + (rp_base + 2) * 2), s2 = __ldg(cs_ptr + (rp_base + 2) * 2 + 1);
        float c3 = __ldg(cs_ptr + (rp_base + 3) * 2), s3 = __ldg(cs_ptr + (rp_base + 3) * 2 + 1);
        #pragma unroll
        for (int rb = 0; rb < 64; rb += 8) {
            int h = rb + r_sub;
            uint4 qv = *reinterpret_cast<const uint4*>(&sm.s_q[d_blk][h][0]);
            qv.x = mla_tc5_apply_rope_u32(qv.x, c0, s0);
            qv.y = mla_tc5_apply_rope_u32(qv.y, c1, s1);
            qv.z = mla_tc5_apply_rope_u32(qv.z, c2, s2);
            qv.w = mla_tc5_apply_rope_u32(qv.w, c3, s3);
            *reinterpret_cast<uint4*>(&sm.s_q[d_blk][h][0]) = qv;
        }
    }
    __syncthreads();

    const uint32_t tmem = sm.tmem_base;
    const uint32_t warp_row_tmem = tmem + ((uint32_t)(lw * 32) << 16);
    const uint32_t my_o_tmem = warp_row_tmem + (uint32_t)(wg * 64);
    const uint32_t id_qk = mla_tc5_idesc(128, 64, 0, 0);
    const uint32_t id_pv = mla_tc5_idesc(128, 64, 1, 0);
    const float scale_log2 = softmax_scale * MLA_TC5_LOG2E;

    uint32_t ph_qk = 0, ph_dc[4] = {0, 0, 0, 0};
    bool has_accum = false;

    const int r_key = lw * 32 + lane;
    const int p_kblk = r_key >> 3;
    const int p_e2 = (r_key & 7) >> 1;
    const bool is_even = ((lane & 1) == 0);
    // Exact butterfly reduce-scatter head index for lane 0..15:
    // bit3=(lane&1), bit2=(lane&2)>>1, bit1=(lane&4)>>2, bit0=(lane&8)>>3
    const int bfly_h = ((lane & 1) << 3) | ((lane & 2) << 1) | ((lane & 4) >> 1) | ((lane & 8) >> 3);
    const int h_half = wg * 16 + (is_even ? 0 : 8);

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int cur_b = tile & 1;
        const int nxt_b = cur_b ^ 1;
        if (!cur_any) {
            if (tile + 1 < n_tiles) {
                if (tid < 128) {
                    int nt = ((tile + 1) << 7) + tid;
                    int32_t kv_i = (nt < topk) ? __ldg(idx_row + nt) : -1;
                    const void* p = nullptr;
                    uint8_t tag = 0;
                    resolve_kv_ptr(kv_i, p, tag);
                    sm.s_ptr[tid] = p;
                    sm.s_valid[nxt_b][tid] = tag;
                    uint32_t any_w = __any_sync(0xFFFFFFFFu, kv_i >= 0);
                    if (lane == 0) sm.s_any_valid[nxt_b][warp] = any_w;
                }
                __syncthreads();
                cur_any = sm.s_any_valid[nxt_b][0] | sm.s_any_valid[nxt_b][1]
                        | sm.s_any_valid[nxt_b][2] | sm.s_any_valid[nxt_b][3];
                if (cur_any) {
                    load_dc(0, nxt_b);
                    load_dc(1, nxt_b);
                    load_dc(2, nxt_b);
                    load_dc(3, nxt_b);
                }
            }
            continue;
        }
        if constexpr (!QKV) mla_cp_async_wait<0>();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

        const bool cur_r_valid = (sm.s_valid[cur_b][r_key] != 0);

        if (tid == 0) {
            #pragma unroll
            for (int ks = 0; ks < 32; ++ks) {
                mla_tc5_mma(tmem + 256u,
                    mla_tc5_sdesc(mla_tc5_u32(sm.s_kv[ks * 2]), MLA_TC5_KV128_LBO, 128),
                    mla_tc5_sdesc(mla_tc5_u32(sm.s_q[ks * 2]), MLA_TC5_Q64_LBO, 128),
                    id_qk, (ks > 0) ? 1 : 0);
            }
            mla_tc5_commit(mla_tc5_u32(&sm.mbar_qk));
        }
        if (tile + 1 < n_tiles && warp >= 4 && warp < 8) {
            int k_i = (warp - 4) * 32 + lane;
            int nt = ((tile + 1) << 7) + k_i;
            int32_t kv_i = (nt < topk) ? __ldg(idx_row + nt) : -1;
            const void* p = nullptr;
            uint8_t tag = 0;
            resolve_kv_ptr(kv_i, p, tag);
            sm.s_ptr[k_i] = p;
            sm.s_valid[nxt_b][k_i] = tag;
            uint32_t any_w = __any_sync(0xFFFFFFFFu, kv_i >= 0);
            if (lane == 0) sm.s_any_valid[nxt_b][warp - 4] = any_w;
        }
        mla_tc5_mbar_wait(mla_tc5_u32(&sm.mbar_qk), ph_qk);
        ph_qk ^= 1u;
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        // Unscaled redux_max + FMA ex2 + symmetric 16-SHFL butterfly softmax (5x fewer SHFLs, 2x fewer STS.32!)
        float sv[16];
        mla_tc5_ld16(sv, warp_row_tmem + 256u + (uint32_t)(wg * 16));
        float wmax[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float v = cur_r_valid ? sv[j] : -1e34f;
            sv[j] = v;
            wmax[j] = mla_tc5_redux_max(v);
        }
        if (lane == 0) {
            #pragma unroll
            for (int g = 0; g < 16; g += 4) {
                *reinterpret_cast<float4*>(&sm.s_lw_max[lw][wg * 16 + g]) = make_float4(
                    fmaxf(-1e30f, wmax[g + 0] * scale_log2),
                    fmaxf(-1e30f, wmax[g + 1] * scale_log2),
                    fmaxf(-1e30f, wmax[g + 2] * scale_log2),
                    fmaxf(-1e30f, wmax[g + 3] * scale_log2));
            }
        }
        asm volatile("bar.sync %0, 128;\n" :: "r"(wg + 1));

        float nm[16];
        #pragma unroll
        for (int g4 = 0; g4 < 16; g4 += 4) {
            int h = wg * 16 + g4;
            float4 a0 = *reinterpret_cast<const float4*>(&sm.s_lw_max[0][h]);
            float4 a1 = *reinterpret_cast<const float4*>(&sm.s_lw_max[1][h]);
            float4 a2 = *reinterpret_cast<const float4*>(&sm.s_lw_max[2][h]);
            float4 a3 = *reinterpret_cast<const float4*>(&sm.s_lw_max[3][h]);
            float4 om = *reinterpret_cast<const float4*>(&sm.s_max[h]);
            nm[g4 + 0] = fmaxf(om.x, fmaxf(fmaxf(a0.x, a1.x), fmaxf(a2.x, a3.x)));
            nm[g4 + 1] = fmaxf(om.y, fmaxf(fmaxf(a0.y, a1.y), fmaxf(a2.y, a3.y)));
            nm[g4 + 2] = fmaxf(om.z, fmaxf(fmaxf(a0.z, a1.z), fmaxf(a2.z, a3.z)));
            nm[g4 + 3] = fmaxf(om.w, fmaxf(fmaxf(a0.w, a1.w), fmaxf(a2.w, a3.w)));
        }
        if (lw == 0 && lane < 16) {
            int h = wg * 16 + lane;
            float tmax = fmaxf(fmaxf(sm.s_lw_max[0][h], sm.s_lw_max[1][h]),
                               fmaxf(sm.s_lw_max[2][h], sm.s_lw_max[3][h]));
            float old_m = sm.s_max[h];
            float new_m = fmaxf(old_m, tmax);
            sm.s_new_max[h] = new_m;
            sm.s_sp_prev[h] = (old_m <= -1e29f) ? 0.0f : ((new_m == old_m) ? 1.0f : mla_tc5_ex2_ftz(old_m - new_m));
        }

        float p[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            p[j] = cur_r_valid ? mla_tc5_ex2_ftz(fmaf(sv[j], scale_log2, -nm[j])) : 0.0f;
        }
        // Symmetric 32-lane active exchange: 8 SHFLs (vs 16), 8 BF16 packs & 8 STS.32 (vs 16), zero branch divergence
        float s8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float peer = __shfl_xor_sync(0xFFFFFFFFu, is_even ? p[8 + j] : p[j], 1);
            float v_lo = is_even ? p[j] : peer;
            float v_hi = is_even ? peer : p[8 + j];
            __nv_bfloat162 pb = __floats2bfloat162_rn(v_lo, v_hi);
            *reinterpret_cast<uint32_t*>(&sm.s_p[p_kblk][h_half + j][p_e2 * 2]) = *reinterpret_cast<const uint32_t*>(&pb);
            s8[j] = v_lo + v_hi;
        }
        // 8-SHFL butterfly reduce-scatter across 32 lanes (vs 64 SHFLs!)
        float s4[4];
        bool b1 = (lane & 2) != 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s4[j] = (b1 ? s8[4 + j] : s8[j]) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? s8[j] : s8[4 + j], 2);
        }
        float s2[2];
        bool b2 = (lane & 4) != 0;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            s2[j] = (b2 ? s4[2 + j] : s4[j]) + __shfl_xor_sync(0xFFFFFFFFu, b2 ? s4[j] : s4[2 + j], 4);
        }
        bool b3 = (lane & 8) != 0;
        float s1 = (b3 ? s2[1] : s2[0]) + __shfl_xor_sync(0xFFFFFFFFu, b3 ? s2[0] : s2[1], 8);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
        if (lane < 16) sm.s_lw_sum[lw][wg * 16 + bfly_h] = s1;

        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (tid < 64) {
            float tsum = (sm.s_lw_sum[0][tid] + sm.s_lw_sum[1][tid]) + (sm.s_lw_sum[2][tid] + sm.s_lw_sum[3][tid]);
            sm.s_max[tid] = sm.s_new_max[tid];
            sm.s_sum[tid] = sm.s_sum[tid] * sm.s_sp_prev[tid] + tsum;
        }
        uint32_t next_any = (tile + 1 < n_tiles)
            ? (sm.s_any_valid[nxt_b][0] | sm.s_any_valid[nxt_b][1]
             | sm.s_any_valid[nxt_b][2] | sm.s_any_valid[nxt_b][3])
            : 0u;
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        if (has_accum) {
            bool any_r = false;
            #pragma unroll
            for (int h0 = 0; h0 < 64; h0 += 16) {
                float4 sp0 = *reinterpret_cast<const float4*>(&sm.s_sp_prev[h0 + 0]);
                float4 sp1 = *reinterpret_cast<const float4*>(&sm.s_sp_prev[h0 + 4]);
                float4 sp2 = *reinterpret_cast<const float4*>(&sm.s_sp_prev[h0 + 8]);
                float4 sp3 = *reinterpret_cast<const float4*>(&sm.s_sp_prev[h0 + 12]);
                bool ns = (sp0.x != 1.f) | (sp0.y != 1.f) | (sp0.z != 1.f) | (sp0.w != 1.f)
                        | (sp1.x != 1.f) | (sp1.y != 1.f) | (sp1.z != 1.f) | (sp1.w != 1.f)
                        | (sp2.x != 1.f) | (sp2.y != 1.f) | (sp2.z != 1.f) | (sp2.w != 1.f)
                        | (sp3.x != 1.f) | (sp3.y != 1.f) | (sp3.z != 1.f) | (sp3.w != 1.f);
                if (ns) {
                    any_r = true;
                    float ov[16];
                    mla_tc5_ld16(ov, my_o_tmem + (uint32_t)h0);
                    ov[0] *= sp0.x;  ov[1] *= sp0.y;  ov[2] *= sp0.z;  ov[3] *= sp0.w;
                    ov[4] *= sp1.x;  ov[5] *= sp1.y;  ov[6] *= sp1.z;  ov[7] *= sp1.w;
                    ov[8] *= sp2.x;  ov[9] *= sp2.y;  ov[10] *= sp2.z; ov[11] *= sp2.w;
                    ov[12] *= sp3.x; ov[13] *= sp3.y; ov[14] *= sp3.z; ov[15] *= sp3.w;
                    mla_tc5_st16(ov, my_o_tmem + (uint32_t)h0);
                }
            }
            if (any_r) {
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                __syncthreads();
            }
        }

        // 4-quarter D-outer PV: overlaps 75% (96 KiB) of next tile's KV loads directly behind PV dc=1,2,3!
        if (tid == 0) {
            #pragma unroll
            for (int dc = 0; dc < 4; ++dc) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint64_t dp = mla_tc5_sdesc(mla_tc5_u32(sm.s_p[ks * 2]), MLA_TC5_Q64_LBO, 128);
                    int en = (has_accum || ks > 0) ? 1 : 0;
                    uint64_t dv = mla_tc5_sdesc(mla_tc5_u32(&sm.s_kv[dc * 16][ks * 16][0]), 128, MLA_TC5_KV128_LBO);
                    mla_tc5_mma(tmem + dc * 64u, dv, dp, id_pv, en);
                }
                if (next_any || dc == 3) mla_tc5_commit(mla_tc5_u32(&sm.mbar_dc[dc]));
            }
        }
        if (next_any) {
            #pragma unroll
            for (int dc = 0; dc < 4; ++dc) {
                mla_tc5_mbar_wait(mla_tc5_u32(&sm.mbar_dc[dc]), ph_dc[dc]);
                ph_dc[dc] ^= 1u;
                load_dc(dc, nxt_b);
            }
        } else {
            mla_tc5_mbar_wait(mla_tc5_u32(&sm.mbar_dc[3]), ph_dc[3]);
            ph_dc[3] ^= 1u;
        }
        cur_any = next_any;
        has_accum = true;
    }

    if (tid < 64) {
        float sum_v = sm.s_sum[tid];
        float sink_v = __ldg(attn_sink + h_base + tid) * MLA_TC5_LOG2E;
        sm.s_inv_sum[tid] = (sum_v > 0.0f) ? (1.0f / (sum_v + mla_tc5_ex2_ftz(sink_v - sm.s_max[tid]))) : 0.0f;
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    // Fast ld.x32 epilogue for heads_per_g == 8 (DeepSeek-V4.1-Flash: n_heads=64, o_groups=8)
    const int d_out = wg * 128 + lw * 32 + lane;
    const bool is_rope = (d_out >= 448);
    float rc = 1.0f, rs = 0.0f;
    if (is_rope) {
        int rp = (d_out - 448) >> 1;
        rc = __ldg(cs_ptr + rp * 2);
        rs = __ldg(cs_ptr + rp * 2 + 1);
    }
    const int group_in_dim = 8 * 512;
    const int pad_k = (((group_in_dim >> 5) + 3) / 4) * 4;
    const int pad_m = ((m + 127) / 128) * 128;
    const size_t per_g_a_bytes = (size_t)m * group_in_dim;
    const size_t per_g_sa_bytes = (size_t)pad_m * pad_k;
    const size_t row_a_off = (size_t)m_idx * group_in_dim + d_out;
    const size_t sf_m_base = (size_t)(m_idx >> 7) * (pad_k >> 2) * 512
                           + (m_idx & 31) * 16 + ((m_idx & 127) >> 5) * 4;

    const float rs_s = (((lane & 1) == 0) ? 1.0f : -1.0f) * rs;
    uint8_t* a_g = o_fp8_grouped + (size_t)(h_base >> 3) * per_g_a_bytes + row_a_off;
    uint8_t* sf_g = o_sf_grouped + (size_t)(h_base >> 3) * per_g_sa_bytes + sf_m_base + (size_t)wg * 512 + lw;

    #pragma unroll
    for (int h0 = 0; h0 < 64; h0 += 32) {
        float ov32[32];
        if (has_accum) {
            mla_tc5_ld32(ov32, my_o_tmem + (uint32_t)h0);
        } else {
            #pragma unroll
            for (int j = 0; j < 32; ++j) ov32[j] = 0.0f;
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            float* ov = ov32 + half * 16;
            int hb = h0 + half * 16;
            #pragma unroll
            for (int g4 = 0; g4 < 16; g4 += 4) {
                float4 inv4 = *reinterpret_cast<const float4*>(&sm.s_inv_sum[hb + g4]);
                ov[g4 + 0] *= inv4.x;
                ov[g4 + 1] *= inv4.y;
                ov[g4 + 2] *= inv4.z;
                ov[g4 + 3] *= inv4.w;
            }
            if (is_rope) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float partner = __shfl_xor_sync(0xFFFFFFFFu, ov[j], 1);
                    ov[j] = fmaf(partner, rs_s, ov[j] * rc);
                }
            }
            uint8_t ue[16];
            float v_scaled[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float amax = fmaxf(mla_tc5_redux_maxabs(ov[j]), 1e-4f);
                float scaled = amax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(scaled);
                int exp_u = (int)((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
                uint32_t u = min(254u, max(1u, (uint32_t)exp_u));
                ue[j] = (uint8_t)u;
                float inv_s = __uint_as_float((254u - u) << 23);
                v_scaled[j] = ov[j] * inv_s;
            }
            uint16_t p8[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) p8[j] = mla_tc5_cvt_e4m3x2(v_scaled[2 * j], v_scaled[2 * j + 1]);

            uint8_t* a_g1 = a_g + per_g_a_bytes;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                a_g[(2 * j + 0) * 512] = (uint8_t)(p8[j] & 0xFFu);
                a_g[(2 * j + 1) * 512] = (uint8_t)(p8[j] >> 8);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                a_g1[(2 * j + 0) * 512] = (uint8_t)(p8[4 + j] & 0xFFu);
                a_g1[(2 * j + 1) * 512] = (uint8_t)(p8[4 + j] >> 8);
            }
            if (lane == 0) {
                uint8_t* sf_g1 = sf_g + per_g_sa_bytes;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sf_g[(size_t)j * 2048] = ue[j];
                #pragma unroll
                for (int j = 0; j < 8; ++j) sf_g1[(size_t)j * 2048] = ue[8 + j];
            }
            a_g += 2 * per_g_a_bytes;
            sf_g += 2 * per_g_sa_bytes;
        }
    }
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem));
    }
}

template <bool FUSED_ROPE, bool WRITE_MXFP8, bool DUAL_KV, bool QKV = false>
static inline int launch_mla_fused_dispatch(
    const uint16_t* q_bf16,
    const void* kv_bf16,
    const void* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    uint8_t* o_fp8_grouped,
    uint8_t* o_sf_grouped,
    int m,
    int n_heads,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    cudaStream_t st,
    const int32_t* comp_page_table = nullptr,
    int comp_max_pages = 0) {
    if constexpr (FUSED_ROPE && WRITE_MXFP8 && DUAL_KV) {
        if (m >= 128 && (n_heads & 63) == 0 && o_groups * 8 == n_heads && rope_dim == 64 && topk >= 128) {
            auto ktc5 = sparse_mla_tc5_kv128_m128_kernel<QKV>;
            ensure_mla_smem_attr(reinterpret_cast<const void*>(ktc5), sizeof(MlaTc5Kv128Smem));
            dim3 g(n_heads >> 6, m);
            ktc5<<<g, 512, sizeof(MlaTc5Kv128Smem), st>>>(
                q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
                window_size, max_comp_len, topk, softmax_scale, comp_page_table, comp_max_pages);
            return static_cast<int>(cudaGetLastError());
        }
    }
    if (m >= 160 && (n_heads & 63) == 0) {
        auto k = sparse_mla_tc_fused_kv32_kernel<FUSED_ROPE, WRITE_MXFP8, DUAL_KV, QKV>;
        ensure_mla_smem_attr(reinterpret_cast<const void*>(k), sizeof(MlaWgKv32Smem));
        dim3 g(n_heads >> 6, m);
        k<<<g, 512, sizeof(MlaWgKv32Smem), st>>>(
            q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
            o_bf16, o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
            window_size, max_comp_len, topk, softmax_scale, comp_page_table, comp_max_pages);
    } else if (m >= 64 && (n_heads & 31) == 0) {
        dim3 g(n_heads >> 5, m);
        sparse_mla_tc_fused_kernel<FUSED_ROPE, WRITE_MXFP8, DUAL_KV, 2, 2, QKV>
            <<<g, 256, sizeof(MlaWgSmem<2, 2>), st>>>(
                q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_bf16, o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
                window_size, max_comp_len, topk, softmax_scale, comp_page_table, comp_max_pages);
    } else {
        dim3 g(n_heads >> 4, m);
        sparse_mla_tc_fused_kernel<FUSED_ROPE, WRITE_MXFP8, DUAL_KV, 1, 2, QKV>
            <<<g, 128, sizeof(MlaWgSmem<1, 2>), st>>>(
                q_bf16, kv_bf16, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_bf16, o_fp8_grouped, o_sf_grouped, m, n_heads, rope_dim, o_groups,
                window_size, max_comp_len, topk, softmax_scale, comp_page_table, comp_max_pages);
    }
    return static_cast<int>(cudaGetLastError());
}

template <bool QKV>
static inline int sparse_mla_attn_rope_dual_bf16_impl(
    const uint16_t* q_bf16,
    const void* win_kv_base,
    const void* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream,
    const int32_t* comp_page_table = nullptr,
    int comp_max_pages = 0) {
    if (m <= 0 || n_heads <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (head_dim == 512 && rope_dim == 64 && (n_heads & 15) == 0 && n_heads <= 64 && topk >= 32) {
        if (comp_kv_base == nullptr && m >= 128 && (n_heads & 3) == 0) {
            auto k = sparse_mla_tc_causal_window_4h_kernel<true, false, QKV>;
            ensure_mla_smem_attr(reinterpret_cast<const void*>(k), 65536);
            dim3 g(n_heads >> 2, (m + 15) / 16);
            k<<<g, 512, sizeof(MlaCausal4hSmem), st>>>(
                q_bf16, win_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_bf16, nullptr, nullptr, m, n_heads, rope_dim, 1, window_size, topk, softmax_scale, 0);
            return static_cast<int>(cudaGetLastError());
        }
        if (comp_kv_base == nullptr && m >= 32) {
            dim3 g(n_heads, (m + 15) / 16);
            sparse_mla_tc_causal_window_kernel<true, false, QKV><<<g, 128, 0, st>>>(
                q_bf16, win_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_bf16, nullptr, nullptr, m, n_heads, rope_dim, 1, window_size, topk, softmax_scale);
            return static_cast<int>(cudaGetLastError());
        }
        if (m >= 32) {
            return launch_mla_fused_dispatch<true, false, true, QKV>(
                q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                o_bf16, nullptr, nullptr, m, n_heads, rope_dim, 1, window_size, max_comp_len, topk, softmax_scale, st,
                comp_page_table, comp_max_pages);
        }
        ensure_mla_split_ws();
        for (int m0 = 0; m0 < m; m0 += MLA_MAX_TOTAL_SPLITS) {
            int sub_m = min(MLA_MAX_TOTAL_SPLITS, m - m0);
            int sp = choose_mla_splits(sub_m, n_heads, topk);
            dim3 g1(sp, n_heads >> 4, sub_m);
            ds_launch_pdl(
                sparse_mla_tc_splitkv_stage1_kernel<true, true, QKV>, g1, 128, 0, st,
                q_bf16 + static_cast<size_t>(m0) * n_heads * 512,
                win_kv_base, comp_kv_base, seq_slots + m0,
                topk_idxs + static_cast<size_t>(m0) * topk,
                cos_sin, pos_ids + m0,
                g_mla_split_o, g_mla_split_ml, n_heads, rope_dim, window_size, max_comp_len, topk, sp, softmax_scale,
                comp_page_table, comp_max_pages);
            dim3 g2(sub_m, n_heads, 2);
            ds_launch_pdl(
                sparse_mla_tc_splitkv_merge_kernel<true, false>, g2, 64, 0, st,
                g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids + m0, o_bf16,
                nullptr, nullptr, m, m0, n_heads, rope_dim, 1, sp);
        }
        return static_cast<int>(cudaGetLastError());
    }
    dim3 grid(m, n_heads);
    return static_cast<int>(ds_launch_pdl(
        sparse_mla_attn_bf16_warp_split_kernel<true, false, true, MLA_WARPS, QKV>, grid, MLA_WARPS * 32, 0, st,
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
        nullptr, nullptr, m, n_heads, head_dim, rope_dim, 1, window_size, max_comp_len, topk, softmax_scale,
        comp_page_table, comp_max_pages));
}

template <bool QKV>
static inline int sparse_mla_attn_rope_dual_mxfp8_impl(
    const uint16_t* q_bf16,
    const void* win_kv_base,
    const void* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream,
    int min_win_pos = 0,
    const int32_t* comp_page_table = nullptr,
    int comp_max_pages = 0) {
    if (m <= 0 || n_heads <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (head_dim == 512 && rope_dim == 64 && (n_heads & 15) == 0 && n_heads <= 64 && topk >= 32) {
        if (comp_kv_base == nullptr && m >= 128 && (n_heads & 63) == 0 && o_groups * 8 == n_heads && topk >= 128) {
            return launch_mla_fused_dispatch<true, true, true, QKV>(
                q_bf16, win_kv_base, nullptr, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                nullptr, dst_fp8, dst_sf, m, n_heads, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, st);
        }
        if (comp_kv_base == nullptr && m >= 128 && (n_heads & 3) == 0) {
            auto k = sparse_mla_tc_causal_window_4h_kernel<true, true, QKV>;
            ensure_mla_smem_attr(reinterpret_cast<const void*>(k), 65536);
            dim3 g(n_heads >> 2, (m + 15) / 16);
            k<<<g, 512, sizeof(MlaCausal4hSmem), st>>>(
                q_bf16, win_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                nullptr, dst_fp8, dst_sf, m, n_heads, rope_dim, o_groups, window_size, topk, softmax_scale, min_win_pos);
            return static_cast<int>(cudaGetLastError());
        }
        if (comp_kv_base == nullptr && m >= 32) {
            dim3 g(n_heads, (m + 15) / 16);
            sparse_mla_tc_causal_window_kernel<true, true, QKV><<<g, 128, 0, st>>>(
                q_bf16, win_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                nullptr, dst_fp8, dst_sf, m, n_heads, rope_dim, o_groups, window_size, topk, softmax_scale, min_win_pos);
            return static_cast<int>(cudaGetLastError());
        }
        if (m >= 32) {
            return launch_mla_fused_dispatch<true, true, true, QKV>(
                q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
                nullptr, dst_fp8, dst_sf, m, n_heads, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, st,
                comp_page_table, comp_max_pages);
        }
        ensure_mla_split_ws();
        for (int m0 = 0; m0 < m; m0 += MLA_MAX_TOTAL_SPLITS) {
            int sub_m = min(MLA_MAX_TOTAL_SPLITS, m - m0);
            int n_tiles = (topk + 15) >> 4;
            int sp;
            if (n_heads == 64 && sub_m <= 8 && comp_kv_base != nullptr && n_tiles >= 8) {
                int max_sp = min(32, MLA_MAX_TOTAL_SPLITS / max(1, sub_m));
                sp = max(1, min(n_tiles, min(max_sp, (160 + sub_m - 1) / sub_m)));
                if (sub_m == 6 && n_tiles == 40) sp = 20;
                auto k64 = sparse_mla_tc_splitkv_64h_stage1_kernel<true, true, QKV>;
                ensure_mla_smem_attr(reinterpret_cast<const void*>(k64), sizeof(MlaWgSmem<4>));
                dim3 g1(sp, sub_m);
                ds_launch_pdl(
                    k64, g1, 512, sizeof(MlaWgSmem<4>), st,
                    q_bf16 + static_cast<size_t>(m0) * n_heads * 512,
                    win_kv_base, comp_kv_base, seq_slots + m0,
                    topk_idxs + static_cast<size_t>(m0) * topk,
                    cos_sin, pos_ids + m0,
                    g_mla_split_o, g_mla_split_ml, n_heads, rope_dim, window_size, max_comp_len, topk, sp, softmax_scale,
                    comp_page_table, comp_max_pages);
                dim3 g2(sub_m, n_heads, 2);
                ds_launch_pdl(
                    sparse_mla_tc_splitkv_merge_kernel<true, true>, g2, 64, 0, st,
                    g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids + m0, nullptr,
                    dst_fp8, dst_sf, m, m0, n_heads, rope_dim, o_groups, sp);
            } else {
                sp = choose_mla_splits(sub_m, n_heads, topk);
                dim3 g1(sp, n_heads >> 4, sub_m);
                dim3 g2(sub_m, n_heads, 2);
                if (sub_m <= 8) {
                    ds_launch_pdl(
                        sparse_mla_tc_splitkv_stage1_kernel<true, true, QKV>, g1, 128, 0, st,
                        q_bf16 + static_cast<size_t>(m0) * n_heads * 512,
                        win_kv_base, comp_kv_base, seq_slots + m0,
                        topk_idxs + static_cast<size_t>(m0) * topk,
                        cos_sin, pos_ids + m0,
                        g_mla_split_o, g_mla_split_ml, n_heads, rope_dim, window_size, max_comp_len, topk, sp, softmax_scale,
                        comp_page_table, comp_max_pages);
                    ds_launch_pdl(
                        sparse_mla_tc_splitkv_merge_kernel<true, true>, g2, 64, 0, st,
                        g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids + m0, nullptr,
                        dst_fp8, dst_sf, m, m0, n_heads, rope_dim, o_groups, sp);
                } else {
                    sparse_mla_tc_splitkv_stage1_kernel<true, true, QKV><<<g1, 128, 0, st>>>(
                        q_bf16 + static_cast<size_t>(m0) * n_heads * 512,
                        win_kv_base, comp_kv_base, seq_slots + m0,
                        topk_idxs + static_cast<size_t>(m0) * topk,
                        cos_sin, pos_ids + m0,
                        g_mla_split_o, g_mla_split_ml, n_heads, rope_dim, window_size, max_comp_len, topk, sp, softmax_scale,
                        comp_page_table, comp_max_pages);
                    sparse_mla_tc_splitkv_merge_kernel<true, true><<<g2, 64, 0, st>>>(
                        g_mla_split_o, g_mla_split_ml, attn_sink, cos_sin, pos_ids + m0, nullptr,
                        dst_fp8, dst_sf, m, m0, n_heads, rope_dim, o_groups, sp);
                }
            }
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (topk <= 16 && head_dim == 512 && m > 8) {
        dim3 grid(m, (n_heads + 3) / 4);
        ds_launch_pdl(
            sparse_mla_attn_bf16_1warp_kernel<true, true, true, QKV>, grid, 4 * 32, 0, st,
            q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale,
            comp_page_table, comp_max_pages);
    } else if (topk <= 16 && head_dim == 512) {
        dim3 grid(m, n_heads);
        ds_launch_pdl(
            sparse_mla_attn_bf16_warp_split_kernel<true, true, true, 4, QKV>, grid, 4 * 32, 0, st,
            q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale,
            comp_page_table, comp_max_pages);
    } else {
        dim3 grid(m, n_heads);
        ds_launch_pdl(
            sparse_mla_attn_bf16_warp_split_kernel<true, true, true, MLA_WARPS, QKV>, grid, MLA_WARPS * 32, 0, st,
            q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale,
            comp_page_table, comp_max_pages);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" {

int ds_sparse_mla_attn_bf16(
    const uint16_t* q_bf16,
    const uint16_t* kv_bf16,
    const float* attn_sink,
    const int32_t* topk_idxs,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (head_dim == 512 && (n_heads & 15) == 0 && n_heads <= 64 && topk >= 32) {
        if (m >= 32) {
            return launch_mla_fused_dispatch<false, false, false>(
                q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, nullptr, nullptr,
                o_bf16, nullptr, nullptr, m, n_heads, 0, 1, 0, 0, topk, softmax_scale, st);
        }
        ensure_mla_split_ws();
        int sp = choose_mla_splits(m, n_heads, topk);
        dim3 g1(sp, n_heads >> 4, m);
        sparse_mla_tc_splitkv_stage1_kernel<false, false><<<g1, 128, 0, st>>>(
            q_bf16, kv_bf16, nullptr, nullptr, topk_idxs, nullptr, nullptr,
            g_mla_split_o, g_mla_split_ml, n_heads, 0, 0, 0, topk, sp, softmax_scale);
        dim3 g2(m, n_heads, 2);
        sparse_mla_tc_splitkv_merge_kernel<false, false><<<g2, 64, 0, st>>>(
            g_mla_split_o, g_mla_split_ml, attn_sink, nullptr, nullptr, o_bf16,
            nullptr, nullptr, m, 0, n_heads, 0, 1, sp);
        return static_cast<int>(cudaGetLastError());
    }
    dim3 grid(m, n_heads);
    sparse_mla_attn_bf16_warp_split_kernel<false, false, false><<<grid, MLA_WARPS * 32, 0, st>>>(
        q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, nullptr, nullptr, o_bf16,
        nullptr, nullptr, m, n_heads, head_dim, 0, 1, 0, 0, topk, softmax_scale);
    return static_cast<int>(cudaGetLastError());
}

int ds_sparse_mla_attn_rope_bf16(
    const uint16_t* q_bf16,
    const uint16_t* kv_bf16,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    dim3 grid(m, n_heads);
    sparse_mla_attn_bf16_warp_split_kernel<true, false, false><<<grid, MLA_WARPS * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
        nullptr, nullptr, m, n_heads, head_dim, rope_dim, 1, 0, 0, topk, softmax_scale);
    return static_cast<int>(cudaGetLastError());
}

int ds_sparse_mla_attn_rope_mxfp8(
    const uint16_t* q_bf16,
    const uint16_t* kv_bf16,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (topk <= 16 && head_dim == 512 && m > 8) {
        dim3 grid(m, (n_heads + 3) / 4);
        sparse_mla_attn_bf16_1warp_kernel<true, true, false><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    } else if (topk <= 16 && head_dim == 512) {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, true, false, 4><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    } else {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, true, false, MLA_WARPS><<<grid, MLA_WARPS * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_bf16, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_sparse_mla_attn_rope_qkv_mxfp8(
    const uint16_t* q_bf16,
    const uint8_t* kv_mxfp8,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    uint8_t *dst_fp8 = nullptr, *dst_sf = nullptr;
    ds_cublaslt_get_main_act_ptrs(&dst_fp8, &dst_sf);
    if (topk <= 16 && head_dim == 512 && m > 8) {
        dim3 grid(m, (n_heads + 3) / 4);
        sparse_mla_attn_bf16_1warp_kernel<true, true, false, true><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_mxfp8, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    } else if (topk <= 16 && head_dim == 512) {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, true, false, 4, true><<<grid, 4 * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_mxfp8, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    } else {
        dim3 grid(m, n_heads);
        sparse_mla_attn_bf16_warp_split_kernel<true, true, false, MLA_WARPS, true><<<grid, MLA_WARPS * 32, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, kv_mxfp8, nullptr, nullptr, attn_sink, topk_idxs, cos_sin, pos_ids, nullptr,
            dst_fp8, dst_sf, m, n_heads, head_dim, rope_dim, o_groups, 0, 0, topk, softmax_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_sparse_mla_attn_rope_dual_bf16(
    const uint16_t* q_bf16,
    const uint16_t* win_kv_base,
    const uint16_t* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_bf16_impl<false>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
        m, n_heads, head_dim, rope_dim, window_size, max_comp_len, topk, softmax_scale, stream);
}

int ds_sparse_mla_attn_rope_dual_qkv_bf16(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_bf16_impl<true>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
        m, n_heads, head_dim, rope_dim, window_size, max_comp_len, topk, softmax_scale, stream);
}

int ds_sparse_mla_attn_rope_dual_mxfp8(
    const uint16_t* q_bf16,
    const uint16_t* win_kv_base,
    const uint16_t* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_mxfp8_impl<false>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream);
}

int ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_mxfp8_impl<true>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream, 0);
}

int ds_sparse_mla_attn_rope_dual_qkv_bounded_mxfp8(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_base,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    int min_win_pos,
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_mxfp8_impl<true>(
        q_bf16, win_kv_base, comp_kv_base, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream, min_win_pos);
}

int ds_sparse_mla_attn_rope_dual_qkv_bf16_paged(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_pool,
    const int32_t* comp_page_table,
    int comp_max_pages,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint16_t* o_bf16,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_bf16_impl<true>(
        q_bf16, win_kv_base, comp_kv_pool, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids, o_bf16,
        m, n_heads, head_dim, rope_dim, window_size, max_comp_len, topk, softmax_scale, stream,
        comp_page_table, comp_max_pages);
}

int ds_sparse_mla_attn_rope_dual_qkv_mxfp8_paged(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_pool,
    const int32_t* comp_page_table,
    int comp_max_pages,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_mxfp8_impl<true>(
        q_bf16, win_kv_base, comp_kv_pool, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream, 0,
        comp_page_table, comp_max_pages);
}

int ds_sparse_mla_attn_rope_dual_qkv_bounded_mxfp8_paged(
    const uint16_t* q_bf16,
    const uint8_t* win_kv_base,
    const uint8_t* comp_kv_pool,
    const int32_t* comp_page_table,
    int comp_max_pages,
    const int32_t* seq_slots,
    const float* attn_sink,
    const int32_t* topk_idxs,
    const float* cos_sin,
    const int32_t* pos_ids,
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    int min_win_pos,
    ds_stream_t stream) {
    return sparse_mla_attn_rope_dual_mxfp8_impl<true>(
        q_bf16, win_kv_base, comp_kv_pool, seq_slots, attn_sink, topk_idxs, cos_sin, pos_ids,
        m, n_heads, head_dim, rope_dim, o_groups, window_size, max_comp_len, topk, softmax_scale, stream, min_win_pos,
        comp_page_table, comp_max_pages);
}

} // extern "C"
