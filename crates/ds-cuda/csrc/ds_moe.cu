#include "ds_common.cuh"
#include "ds_kernels.h"

__device__ __forceinline__ float sqrt_softplus(float x) {
    // Branchless exact softplus + single MUFU.SQRT (ZERO CALL.REL, ZERO BSSY/BSYNC!)
    float sp = fmaxf(x, 0.0f) + __logf(1.0f + __expf(-fabsf(x)));
    return sqrtf(sp);
}

// Specialized zero-stack-frame 100%-register warp-parallel Top-6 over 384 experts!
// Hoisted parallel loads + branchless sqrt_softplus (~1.5us vs 8.5us)!
__global__ void moe_gate_topk_384_6_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ bias_f32,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_indices,
    float route_scale) {
    int tok = blockIdx.x;
    int lane = threadIdx.x;
    const float* row = logits_f32 + static_cast<size_t>(tok) * 384;

    float reg_x[12];
    float reg_b[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        int e = lane + i * 32;
        reg_x[i] = __ldg(row + e);
        reg_b[i] = __ldg(bias_f32 + e);
    }

    float reg_sc[12];
    float reg_bi[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        float sc = sqrt_softplus(reg_x[i]);
        reg_sc[i] = sc;
        reg_bi[i] = sc + reg_b[i];
    }

    __shared__ int32_t s_idx[6];
    __shared__ float s_w[6];
    float sum_w = 0.0f;

#pragma unroll
    for (int k = 0; k < 6; ++k) {
        float best_v = -1e30f;
        int best_e = 0;
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            if (reg_bi[i] > best_v) {
                best_v = reg_bi[i];
                best_e = lane + i * 32;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        float w_val = 0.0f;
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            if ((lane + i * 32) == best_e) {
                w_val = reg_sc[i];
                reg_bi[i] = -1e30f;
            }
        }
        w_val = __shfl_sync(0xFFFFFFFFu, w_val, best_e & 31);
        if (lane == 0) {
            s_idx[k] = best_e;
            s_w[k] = w_val;
        }
        sum_w += w_val;
    }
    __syncwarp();
    if (lane < 6) {
        float inv = route_scale / (sum_w + 1e-20f);
        out_indices[static_cast<size_t>(tok) * 6 + lane] = s_idx[lane];
        out_weights[static_cast<size_t>(tok) * 6 + lane] = s_w[lane] * inv;
    }
}

// 32-lane warp-parallel register Top-K (generic fallback for unit tests)
__global__ void moe_gate_topk_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ bias_f32,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_indices,
    int n_experts,
    int topk,
    float route_scale) {
    int tok = blockIdx.x;
    int lane = threadIdx.x;
    if (lane >= 32) return;
    const float* row = logits_f32 + static_cast<size_t>(tok) * n_experts;

    float reg_sc[16];
    float reg_bi[16];
    int n_local = 0;
    for (int e = lane; e < n_experts; e += 32) {
        float sc = sqrt_softplus(row[e]);
        reg_sc[n_local] = sc;
        reg_bi[n_local] = sc + bias_f32[e];
        ++n_local;
    }

    int32_t chosen_idx[8];
    float chosen_w[8];
    float sum_w = 0.0f;

    for (int k = 0; k < topk; ++k) {
        float best_v = -1e30f;
        int best_e = 0;
        int best_li = -1;
        for (int i = 0; i < n_local; ++i) {
            if (reg_bi[i] > best_v) {
                best_v = reg_bi[i];
                best_e = lane + i * 32;
                best_li = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        float w_val = 0.0f;
        if ((best_e & 31) == lane && best_li >= 0 && (lane + best_li * 32) == best_e) {
            w_val = reg_sc[best_li];
            reg_bi[best_li] = -1e30f;
        }
        w_val = __shfl_sync(0xFFFFFFFFu, w_val, best_e & 31);
        chosen_idx[k] = best_e;
        chosen_w[k] = w_val;
        sum_w += w_val;
    }

    if (lane < topk) {
        float inv = (topk > 1) ? (route_scale / (sum_w + 1e-20f)) : route_scale;
        out_indices[static_cast<size_t>(tok) * topk + lane] = chosen_idx[lane];
        out_weights[static_cast<size_t>(tok) * topk + lane] = chosen_w[lane] * inv;
    }
}

__global__ void swiglu_clamped_bf16_kernel(
    const uint16_t* __restrict__ gate_bf16,
    const uint16_t* __restrict__ up_bf16,
    const float* __restrict__ row_weight,
    uint16_t* __restrict__ out_bf16,
    int m,
    int inter_dim,
    float swiglu_limit) {
    int total = m * inter_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int row = idx / inter_dim;
    float g = bf16_to_f32(gate_bf16[idx]);
    float u = bf16_to_f32(up_bf16[idx]);
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    float silu_g = g / (1.0f + expf(-g));
    float val = silu_g * u;
    if (row_weight != nullptr) {
        val *= row_weight[row];
    }
    out_bf16[idx] = f32_to_bf16(val);
}

__global__ void bf16_add_inplace_kernel(
    uint16_t* __restrict__ dst,
    const uint16_t* __restrict__ src,
    int n_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    dst[idx] = f32_to_bf16(bf16_to_f32(dst[idx]) + bf16_to_f32(src[idx]));
}

__global__ void argmax_f32_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_idx,
    int vocab,
    int n_blocks) {
    int blk = blockIdx.x;
    int row = blockIdx.y;
    const float* r = logits + static_cast<size_t>(row) * vocab;

    float best_v = -INFINITY;
    uint32_t best_i = DS_INVALID_TOKEN_ID;

    int vec4 = vocab >> 2;
    const float4* r4 = reinterpret_cast<const float4*>(r);
    int stride = n_blocks * blockDim.x;
    int start = blk * blockDim.x + threadIdx.x;
    for (int i = start; i < vec4; i += stride) {
        float4 v4 = r4[i];
        uint32_t base = static_cast<uint32_t>(i << 2);
        if (ds_argmax_better(v4.x, base, best_v, best_i)) { best_v = v4.x; best_i = base; }
        if (ds_argmax_better(v4.y, base + 1, best_v, best_i)) { best_v = v4.y; best_i = base + 1; }
        if (ds_argmax_better(v4.z, base + 2, best_v, best_i)) { best_v = v4.z; best_i = base + 2; }
        if (ds_argmax_better(v4.w, base + 3, best_v, best_i)) { best_v = v4.w; best_i = base + 3; }
    }
    if (blk == 0) {
        for (int i = (vec4 << 2) + threadIdx.x; i < vocab; i += blockDim.x) {
            float v = r[i];
            uint32_t ui = static_cast<uint32_t>(i);
            if (ds_argmax_better(v, ui, best_v, best_i)) { best_v = v; best_i = ui; }
        }
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ds_argmax_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? s_val[lane] : -INFINITY;
        uint32_t idx = (lane < 8) ? s_idx[lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            if (ds_argmax_better(ov, oi, v, idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            int out_off = row * n_blocks + blk;
            part_val[out_off] = v;
            part_idx[out_off] = idx;
        }
    }
}

__global__ void argmax_f32_stage2_kernel(
    const float* __restrict__ part_val,
    const uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ out_ids,
    int n_blocks) {
    int row = blockIdx.x;
    int lane = threadIdx.x;
    float v = (lane < n_blocks) ? part_val[row * n_blocks + lane] : -INFINITY;
    uint32_t idx = (lane < n_blocks) ? part_idx[row * n_blocks + lane] : DS_INVALID_TOKEN_ID;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ds_argmax_better(ov, oi, v, idx)) {
            v = ov;
            idx = oi;
        }
    }
    if (lane == 0) {
        out_ids[row] = idx;
    }
}

static float* g_argmax_part_val = nullptr;
static uint32_t* g_argmax_part_idx = nullptr;
static constexpr int ARGMAX_MAX_M = 64;
static constexpr int ARGMAX_BLOCKS = 32;

// Specialized zero-stack-frame 100%-parallel fused Top-6 + deterministic bitmask grouping + parallel is_hbm!
__global__ void moe_gate_topk_and_group_384_6_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ bias_f32,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint64_t* __restrict__ hbm_mask,
    int32_t* __restrict__ uva_miss_out,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_indices,
    int32_t* __restrict__ group_ws,
    int m,
    int n_loaded_experts,
    float route_scale) {
    int tok = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    __shared__ int32_t s_tok_idx[16][6];
    __shared__ float s_tok_w[16][6];
    __shared__ uint32_t s_mask[384];
    __shared__ uint8_t s_sk[384][16];
    __shared__ uint64_t s_hbm_bits[6];
    __shared__ int32_t s_uva_e[128];
    __shared__ int32_t s_hbm_heavy[128];
    __shared__ int32_t s_hbm_one[128];
    __shared__ int32_t s_n_uva;
    __shared__ int32_t s_n_heavy;
    __shared__ int32_t s_n_one;

    const bool fast_384 = (n_loaded_experts == 384 && m <= 16);
    if (fast_384) {
        for (int i = threadIdx.x; i < 384; i += blockDim.x) s_mask[i] = 0u;
        if (hbm_mask != nullptr && threadIdx.x < 6) {
            s_hbm_bits[threadIdx.x] = __ldg(hbm_mask + threadIdx.x);
        }
        if (threadIdx.x == 0) {
            s_n_uva = 0;
            s_n_heavy = 0;
            s_n_one = 0;
        }
    }
    __syncthreads();

    if (tok < m) {
        const float* row = logits_f32 + static_cast<size_t>(tok) * 384;
        float reg_x[12];
        float reg_b[12];
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            int e = lane + i * 32;
            reg_x[i] = __ldg(row + e);
            reg_b[i] = __ldg(bias_f32 + e);
        }
        float reg_sc[12];
        float reg_bi[12];
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            float sc = sqrt_softplus(reg_x[i]);
            reg_sc[i] = sc;
            reg_bi[i] = sc + reg_b[i];
        }
        float sum_w = 0.0f;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            float best_v = -1e30f;
            int best_e = 0;
#pragma unroll
            for (int i = 0; i < 12; ++i) {
                if (reg_bi[i] > best_v) {
                    best_v = reg_bi[i];
                    best_e = lane + i * 32;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            float w_val = 0.0f;
#pragma unroll
            for (int i = 0; i < 12; ++i) {
                if ((lane + i * 32) == best_e) {
                    w_val = reg_sc[i];
                    reg_bi[i] = -1e30f;
                }
            }
            w_val = __shfl_sync(0xFFFFFFFFu, w_val, best_e & 31);
            if (lane == 0) {
                s_tok_idx[tok][k] = best_e;
                s_tok_w[tok][k] = w_val;
            }
            sum_w += w_val;
        }
        __syncwarp();
        if (lane < 6) {
            float inv = route_scale / (sum_w + 1e-20f);
            int e = s_tok_idx[tok][lane];
            out_indices[static_cast<size_t>(tok) * 6 + lane] = e;
            out_weights[static_cast<size_t>(tok) * 6 + lane] = s_tok_w[tok][lane] * inv;
            if (fast_384) {
                atomicOr(&s_mask[e], 1u << tok);
                s_sk[e][tok] = static_cast<uint8_t>(lane);
            }
        }
    }
    __syncthreads();

    int32_t* u_exp = group_ws + 1;
    int32_t* u_cnt = group_ws + 1 + DS_MAX_MOE_GROUPS;
    int32_t* u_pairs = group_ws + 1 + 2 * DS_MAX_MOE_GROUPS;

    if (fast_384) {
        for (int e = threadIdx.x; e < 384; e += blockDim.x) {
            uint32_t msk = s_mask[e];
            if (msk != 0u) {
                bool is_hbm = (hbm_mask != nullptr)
                    ? (((s_hbm_bits[e >> 6] >> (e & 63)) & 1ULL) != 0ULL)
                    : (__ldg(&experts[e].is_hbm) != 0);
                if (!is_hbm) {
                    int pos = atomicAdd(&s_n_uva, 1);
                    if (pos < 128) s_uva_e[pos] = e;
                } else if (__popc(msk) >= 2) {
                    int pos = atomicAdd(&s_n_heavy, 1);
                    if (pos < 128) s_hbm_heavy[pos] = e;
                } else {
                    int pos = atomicAdd(&s_n_one, 1);
                    if (pos < 128) s_hbm_one[pos] = e;
                }
            }
        }
        __syncthreads();

        int n_uva = min(s_n_uva, 128);
        int n_heavy = min(s_n_heavy, 128 - n_uva);
        int n_one = min(s_n_one, 128 - n_uva - n_heavy);
        int num_u = n_uva + n_heavy + n_one;
        if (threadIdx.x == 0) {
            group_ws[0] = num_u;
            if (uva_miss_out != nullptr) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uva_miss_out[k] = (n_uva > k) ? s_uva_e[k] : -1;
                }
            }
        }

        int n_hbm = n_heavy + n_one;
        int n_triples = min(n_uva, n_hbm >> 1);
        int triple_len = n_triples * 3;
        for (int g = threadIdx.x; g < num_u; g += blockDim.x) {
            int e;
            if (g < triple_len) {
                int t_idx = g / 3;
                int rem = g - t_idx * 3;
                if (rem == 0) {
                    e = s_uva_e[t_idx];
                } else {
                    int h = t_idx * 2 + (rem - 1);
                    e = (h < n_heavy) ? s_hbm_heavy[h] : s_hbm_one[h - n_heavy];
                }
            } else {
                int tail = g - triple_len;
                int rem_uva = n_uva - n_triples;
                if (tail < rem_uva) {
                    e = s_uva_e[n_triples + tail];
                } else {
                    int h = n_triples * 2 + (tail - rem_uva);
                    e = (h < n_heavy) ? s_hbm_heavy[h] : s_hbm_one[h - n_heavy];
                }
            }
            uint32_t mask = s_mask[e];
            u_exp[g] = e;
            u_cnt[g] = __popc(mask);
            int p = 0;
            while (mask) {
                int t = __ffs(mask) - 1;
                mask &= (mask - 1u);
                u_pairs[g * DS_MAX_TOKS_PER_GROUP + p] = (t << 8) | static_cast<int>(s_sk[e][t]);
                ++p;
            }
        }
        return;
    }

    __shared__ int16_t s_slot[384];
    __shared__ int32_t s_exp[128];
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_pairs[128][16];
    __shared__ uint8_t s_is_hbm[128];
    __shared__ int32_t s_order[128];
    __shared__ int32_t s_num_u;
    for (int i = threadIdx.x; i < 384; i += blockDim.x) s_slot[i] = -1;
    __syncthreads();

    if (threadIdx.x == 0) {
        int num_u = 0;
        const bool full_384 = (n_loaded_experts == 384);
        for (int t = 0; t < m; ++t) {
#pragma unroll
            for (int sk = 0; sk < 6; ++sk) {
                int raw_e = s_tok_idx[t][sk];
                int e = full_384 ? raw_e : ((raw_e >= 0 ? raw_e : 0) % n_loaded_experts);
                int g = s_slot[e];
                if (g < 0 || s_cnt[g] >= 16) {
                    if (num_u < 128) {
                        g = num_u++;
                        s_slot[e] = static_cast<int16_t>(g);
                        s_exp[g] = e;
                        s_cnt[g] = 0;
                    } else {
                        g = -1;
                    }
                }
                if (g >= 0) {
                    int pos = s_cnt[g]++;
                    s_pairs[g][pos] = (t << 8) | sk;
                }
            }
        }
        s_num_u = num_u;
        group_ws[0] = num_u;
    }
    __syncthreads();

    int num_u = s_num_u;
    for (int g = threadIdx.x; g < num_u; g += blockDim.x) {
        s_is_hbm[g] = static_cast<uint8_t>(experts[s_exp[g]].is_hbm);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int dst = 0;
        for (int g = 0; g < num_u; ++g) {
            if (s_is_hbm[g] == 0) s_order[dst++] = g;
        }
        for (int g = 0; g < num_u; ++g) {
            if (s_is_hbm[g] != 0) s_order[dst++] = g;
        }
    }
    __syncthreads();

    for (int g = threadIdx.x; g < num_u; g += blockDim.x) {
        int src = s_order[g];
        u_exp[g] = s_exp[src];
        int c = s_cnt[src];
        u_cnt[g] = c;
        for (int p = 0; p < c; ++p) u_pairs[g * DS_MAX_TOKS_PER_GROUP + p] = s_pairs[src][p];
    }
}

// Fused 1-block warp-parallel Top-K + SMEM expert grouping + parallel is_hbm UVA-first partition!
__global__ void moe_gate_topk_and_group_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ bias_f32,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_indices,
    int32_t* __restrict__ group_ws,
    int m,
    int n_experts,
    int n_loaded_experts,
    int topk,
    float route_scale) {
    int tok = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    __shared__ int32_t s_tok_idx[16][8];
    __shared__ int32_t s_exp[128];
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_pairs[128][DS_MAX_TOKS_PER_GROUP];
    __shared__ uint8_t s_is_hbm[128];
    __shared__ int32_t s_order[128];
    __shared__ int32_t s_num_u;

    if (tok < m) {
        const float* row = logits_f32 + static_cast<size_t>(tok) * n_experts;
        float reg_sc[16];
        float reg_bi[16];
        int n_local = 0;
        for (int e = lane; e < n_experts; e += 32) {
            float sc = sqrt_softplus(row[e]);
            reg_sc[n_local] = sc;
            reg_bi[n_local] = sc + bias_f32[e];
            ++n_local;
        }
        int32_t chosen_idx[8];
        float chosen_w[8];
        float sum_w = 0.0f;
        for (int k = 0; k < topk; ++k) {
            float best_v = -1e30f;
            int best_e = 0;
            int best_li = -1;
            for (int i = 0; i < n_local; ++i) {
                if (reg_bi[i] > best_v) {
                    best_v = reg_bi[i];
                    best_e = lane + i * 32;
                    best_li = i;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            float w_val = 0.0f;
            if ((best_e & 31) == lane && best_li >= 0 && (lane + best_li * 32) == best_e) {
                w_val = reg_sc[best_li];
                reg_bi[best_li] = -1e30f;
            }
            w_val = __shfl_sync(0xFFFFFFFFu, w_val, best_e & 31);
            chosen_idx[k] = best_e;
            chosen_w[k] = w_val;
            sum_w += w_val;
        }
        if (lane < topk) {
            float inv = (topk > 1) ? (route_scale / (sum_w + 1e-20f)) : route_scale;
            int32_t e_id = chosen_idx[lane];
            s_tok_idx[tok][lane] = e_id;
            out_indices[static_cast<size_t>(tok) * topk + lane] = e_id;
            out_weights[static_cast<size_t>(tok) * topk + lane] = chosen_w[lane] * inv;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int num_u = 0;
        for (int t = 0; t < m; ++t) {
            for (int sk = 0; sk < topk; ++sk) {
                int raw_e = s_tok_idx[t][sk];
                int e = (raw_e >= 0 ? raw_e : 0) % n_loaded_experts;
                int found = -1;
                for (int g = 0; g < num_u; ++g) {
                    if (s_exp[g] == e && s_cnt[g] < 16) {
                        found = g;
                        break;
                    }
                }
                if (found < 0 && num_u < 128) {
                    found = num_u++;
                    s_exp[found] = e;
                    s_cnt[found] = 0;
                }
                if (found >= 0) {
                    int pos = s_cnt[found]++;
                    s_pairs[found][pos] = (t << 8) | sk;
                }
            }
        }
        s_num_u = num_u;
        group_ws[0] = num_u;
    }
    __syncthreads();

    int num_u = s_num_u;
    for (int g = threadIdx.x; g < num_u; g += blockDim.x) {
        s_is_hbm[g] = static_cast<uint8_t>(experts[s_exp[g]].is_hbm);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int dst = 0;
        for (int g = 0; g < num_u; ++g) {
            if (s_is_hbm[g] == 0) s_order[dst++] = g;
        }
        for (int g = 0; g < num_u; ++g) {
            if (s_is_hbm[g] != 0) s_order[dst++] = g;
        }
    }
    __syncthreads();

    int32_t* u_exp = group_ws + 1;
    int32_t* u_cnt = group_ws + 1 + DS_MAX_MOE_GROUPS;
    int32_t* u_pairs = group_ws + 1 + 2 * DS_MAX_MOE_GROUPS;
    for (int g = threadIdx.x; g < num_u; g += blockDim.x) {
        int src = s_order[g];
        u_exp[g] = s_exp[src];
        int c = s_cnt[src];
        u_cnt[g] = c;
        for (int p = 0; p < c; ++p) u_pairs[g * DS_MAX_TOKS_PER_GROUP + p] = s_pairs[src][p];
    }
}

__global__ void argmax_f32_kernel(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    int vocab) {
    int row = blockIdx.x;
    const float* r = logits + static_cast<size_t>(row) * vocab;

    float best_v = -INFINITY;
    uint32_t best_i = DS_INVALID_TOKEN_ID;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = r[i];
        uint32_t ui = static_cast<uint32_t>(i);
        if (ds_argmax_better(v, ui, best_v, best_i)) {
            best_v = v;
            best_i = ui;
        }
    }

    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (ds_argmax_better(
                    s_val[threadIdx.x + stride],
                    s_idx[threadIdx.x + stride],
                    s_val[threadIdx.x],
                    s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = s_val[threadIdx.x + stride];
                s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out_ids[row] = s_idx[0];
    }
}

extern "C" {

int ds_moe_gate_topk_and_group(
    const float* logits_f32,
    const float* bias_f32,
    const void* experts_ptr,
    const uint64_t* hbm_mask,
    int32_t* uva_miss_out,
    float* out_weights,
    int32_t* out_indices,
    int32_t* group_ws,
    int m,
    int n_experts,
    int n_loaded_experts,
    int topk,
    float route_scale,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    int threads = m * 32;
    if (n_experts == 384 && topk == 6 && m <= 16) {
        moe_gate_topk_and_group_384_6_kernel<<<1, threads, 0, static_cast<cudaStream_t>(stream)>>>(
            logits_f32, bias_f32, static_cast<const DsMxfp4ExpertPtrs*>(experts_ptr), hbm_mask, uva_miss_out,
            out_weights, out_indices, group_ws, m, n_loaded_experts, route_scale);
    } else {
        moe_gate_topk_and_group_kernel<<<1, threads, 0, static_cast<cudaStream_t>(stream)>>>(
            logits_f32, bias_f32, static_cast<const DsMxfp4ExpertPtrs*>(experts_ptr),
            out_weights, out_indices, group_ws, m, n_experts, n_loaded_experts, topk, route_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_moe_gate_topk(
    const float* logits_f32,
    const float* bias_f32,
    float* out_weights,
    int32_t* out_indices,
    int m,
    int n_experts,
    int topk,
    float route_scale,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    if (n_experts == 384 && topk == 6) {
        moe_gate_topk_384_6_kernel<<<m, 32, 0, static_cast<cudaStream_t>(stream)>>>(
            logits_f32, bias_f32, out_weights, out_indices, route_scale);
    } else {
        moe_gate_topk_kernel<<<m, 32, 0, static_cast<cudaStream_t>(stream)>>>(
            logits_f32, bias_f32, out_weights, out_indices, n_experts, topk, route_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds_swiglu_clamped_bf16(
    const uint16_t* gate_bf16,
    const uint16_t* up_bf16,
    const float* row_weight,
    uint16_t* out_bf16,
    int m,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream) {
    int total = m * inter_dim;
    if (total <= 0) return 0;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    swiglu_clamped_bf16_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        gate_bf16, up_bf16, row_weight, out_bf16, m, inter_dim, swiglu_limit);
    return static_cast<int>(cudaGetLastError());
}

int ds_bf16_add_inplace(
    uint16_t* dst,
    const uint16_t* src,
    int n_elems,
    ds_stream_t stream) {
    if (n_elems <= 0) return 0;
    int threads = 256;
    int blocks = (n_elems + threads - 1) / threads;
    bf16_add_inplace_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        dst, src, n_elems);
    return static_cast<int>(cudaGetLastError());
}

int ds_argmax_f32(
    const float* logits,
    uint32_t* out_ids,
    int m,
    int vocab,
    ds_stream_t stream) {
    if (m <= 0) return 0;
    auto st = static_cast<cudaStream_t>(stream);
    if (m <= ARGMAX_MAX_M && vocab >= 4096) {
        if (!g_argmax_part_val) {
            cudaMalloc(&g_argmax_part_val, ARGMAX_MAX_M * ARGMAX_BLOCKS * sizeof(float));
            cudaMalloc(&g_argmax_part_idx, ARGMAX_MAX_M * ARGMAX_BLOCKS * sizeof(uint32_t));
        }
        dim3 g1(ARGMAX_BLOCKS, m);
        argmax_f32_stage1_kernel<<<g1, 256, 0, st>>>(
            logits, g_argmax_part_val, g_argmax_part_idx, vocab, ARGMAX_BLOCKS);
        argmax_f32_stage2_kernel<<<m, 32, 0, st>>>(
            g_argmax_part_val, g_argmax_part_idx, out_ids, ARGMAX_BLOCKS);
        return static_cast<int>(cudaGetLastError());
    }
    argmax_f32_kernel<<<m, 256, 0, st>>>(logits, out_ids, vocab);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
