#include "ds_common.cuh"
#include "ds_kernels.h"

// ============================================================================
// GB300 SM103 Zero-Stall, Zero-Fence Cooperative Megakernels (B = 1..16)
//
// ZERO __threadfence(), ZERO __nanosleep() spin-waits, ZERO polling loops,
// ZERO epoch barriers, ZERO stack spills!
//
// Synchronization uses pure PTX `atom.global.acq_rel.gpu.add.u32` last-arriver
// handoff: the final CTA to finish its work tile is guaranteed by the SM103
// GPU-scope release-acquire chain to observe all prior writes and immediately
// executes the reduction/epilogue with 0ns wait latency:
//   - FFN-Router + HC Megakernel (584 CTAs = 384 gate + 200 HC):
//       * CTAs   0..383: bf16_gate_proj [M, 384] -> last-arriver (old == 383)
//                        runs topk_and_group_384_6 (UVA-first + LPT + 4-miss).
//       * CTAs 384..583: hc_ffn_mixes_dot [M, 24] + row-24 sum_sq -> last-arriver
//                        (old == 199) runs multi-warp Sinkhorn-20 for all M tokens.
//   - Attn HC Megakernel (200 CTAs):
//       * CTAs   0..199: hc_attn_mixes_dot [M, 24] + row-24 sum_sq -> last-arriver
//                        (old == 199) runs multi-warp Sinkhorn-20 for all M tokens.
// ============================================================================

struct DsRouterHcSync {
    uint32_t gate_done;
    uint32_t hc_done;
};

static constexpr int MEGA_MAX_LAYERS = 64;
static constexpr int MEGA_MAX_GROUPS = 128;
static constexpr int MEGA_MAX_TOKS_PER_GROUP = 16;
static constexpr int MEGA_HC_SPLITS = 5; // 25 x 5 = 125 CTAs (1 single wave on 160 SMs!) & CHUNK=512 = exact 2x256 (0 tail divergence!)
static constexpr int MEGA_HC_CTAS = 25 * MEGA_HC_SPLITS;

static DsRouterHcSync* g_router_hc_sync = nullptr;
static float* g_mega_hc_partials = nullptr; // [16, 25, 8] (row 24 = sum_sq!)

static inline DsRouterHcSync* get_router_hc_sync(int layer_id) {
    if (!g_router_hc_sync) {
        cudaMalloc(&g_router_hc_sync, MEGA_MAX_LAYERS * sizeof(DsRouterHcSync));
        cudaMemset(g_router_hc_sync, 0, MEGA_MAX_LAYERS * sizeof(DsRouterHcSync));
    }
    return g_router_hc_sync + (layer_id % MEGA_MAX_LAYERS);
}

static inline float* get_mega_hc_partials() {
    if (!g_mega_hc_partials) {
        cudaMalloc(&g_mega_hc_partials, 16 * 25 * MEGA_HC_SPLITS * sizeof(float));
    }
    return g_mega_hc_partials;
}

__device__ __forceinline__ float r_sqrt_softplus(float x) {
    float sp = fmaxf(x, 0.0f) + __logf(1.0f + __expf(-fabsf(x)));
    return sqrtf(sp);
}

__device__ __forceinline__ uint32_t mega_atom_acq_rel_add(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], %2;"
        : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void mega_st_f32_cg(float* ptr, float val) {
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ float mega_ld_f32_cg(const float* ptr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void mega_st_u32_cg(uint32_t* ptr, uint32_t val) {
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint4 mega_ld128_na(const uint4* ptr) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mega_ld256_na_f32(const float4* ptr, float4& lo, float4& hi) {
    asm("ld.global.nc.L1::no_allocate.L2::256B.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=f"(lo.x), "=f"(lo.y), "=f"(lo.z), "=f"(lo.w),
          "=f"(hi.x), "=f"(hi.y), "=f"(hi.z), "=f"(hi.w)
        : "l"(ptr));
}

__device__ __forceinline__ float2 mega_fma_f32x2(float2 a, float2 b, float2 c) {
    uint64_t da = *reinterpret_cast<const uint64_t*>(&a);
    uint64_t db = *reinterpret_cast<const uint64_t*>(&b);
    uint64_t dc = *reinterpret_cast<const uint64_t*>(&c);
    uint64_t dd;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(dd) : "l"(da), "l"(db), "l"(dc));
    return *reinterpret_cast<const float2*>(&dd);
}

__device__ __forceinline__ void run_one_tok_sinkhorn_20(
    const float* __restrict__ hc_partials,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    float* s_mix_row,
    int tok,
    float norm_eps,
    float hc_eps,
    int lane) {
    constexpr int HC_DIM = 20480;
    if (lane < 25) {
        const float* pr = hc_partials + (static_cast<size_t>(tok) * 25 + lane) * MEGA_HC_SPLITS;
        float s = 0.0f;
#pragma unroll
        for (int sp = 0; sp < MEGA_HC_SPLITS; ++sp) s += mega_ld_f32_cg(pr + sp);
        s_mix_row[lane] = s;
    }
    __syncwarp();
    float rsqrt_val = rsqrtf(s_mix_row[24] * (1.0f / static_cast<float>(HC_DIM)) + norm_eps);
    float sc0 = __ldg(hc_scale + 0);
    float sc1 = __ldg(hc_scale + 1);
    float sc2 = __ldg(hc_scale + 2);
    if (lane < 4) {
        float p = s_mix_row[lane] * rsqrt_val * sc0 + __ldg(hc_base + lane);
        out_pre[static_cast<size_t>(tok) * 4 + lane] = 1.0f / (1.0f + expf(-p)) + hc_eps;
    } else if (lane < 8) {
        int j = lane - 4;
        float q = s_mix_row[4 + j] * rsqrt_val * sc1 + __ldg(hc_base + 4 + j);
        out_post[static_cast<size_t>(tok) * 4 + j] = 2.0f / (1.0f + expf(-q));
    }
    float val = (lane < 16)
        ? (s_mix_row[8 + lane] * rsqrt_val * sc2 + __ldg(hc_base + 8 + lane))
        : 0.0f;
    float rmax = val;
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
    val = expf(val - rmax);
    float rsum = val;
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
    val = val / rsum + hc_eps;
    float csum = val;
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
    val *= __frcp_rn(csum + hc_eps);
    for (int it = 1; it < 20; ++it) {
        float rs = val;
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
        val *= __frcp_rn(rs + hc_eps);
        float cs = val;
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
        val *= __frcp_rn(cs + hc_eps);
    }
    if (lane < 16) out_comb[static_cast<size_t>(tok) * 16 + lane] = val;
}

template <int M_CONST>
__global__ void __launch_bounds__(256, 4) ffn_router_hc_megakernel(
    const uint16_t* __restrict__ h_norm_bf16,
    const uint16_t* __restrict__ gate_w_bf16,
    const float* __restrict__ gate_bias_f32,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint64_t* __restrict__ hbm_mask,
    int32_t* __restrict__ uva_miss_out,
    uint64_t* __restrict__ used_mask_out,
    float* __restrict__ gate_logits_f32,
    float* __restrict__ moe_weights_f32,
    int32_t* __restrict__ moe_indices_i32,
    int32_t* __restrict__ group_ws,
    const uint16_t* __restrict__ h_b_hc,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    float* __restrict__ hc_partials,
    DsRouterHcSync* __restrict__ sync,
    float route_scale,
    float norm_eps,
    float hc_eps) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ int s_is_last;
    ds_pdl_wait();

    if (blockIdx.x < 384) {
        int row = blockIdx.x;
        const uint4* br = reinterpret_cast<const uint4*>(
            gate_w_bf16 + static_cast<size_t>(row) * 5120);
        float2 acc[M_CONST];
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = make_float2(0.0f, 0.0f);

        for (int i = tid; i < 640; i += 256) {
            uint4 bv = mega_ld128_na(br + i);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float2 bf[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) bf[j] = __bfloat1622float2(b2[j]);
#pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                uint4 av = __ldg(reinterpret_cast<const uint4*>(
                    h_norm_bf16 + static_cast<size_t>(m) * 5120) + i);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[m] = mega_fma_f32x2(__bfloat1622float2(a2[j]), bf[j], acc[m]);
                }
            }
        }
        __shared__ float s_w[M_CONST][8];
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            float v = warp_reduce_sum(acc[m].x + acc[m].y);
            if (lane == 0) s_w[m][warp] = v;
        }
        __syncthreads();
        if (warp == 0 && lane < M_CONST) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_w[lane][w];
            mega_st_f32_cg(gate_logits_f32 + static_cast<size_t>(lane) * 384 + row, tot);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t old = mega_atom_acq_rel_add(&sync->gate_done, 1u);
            if (old == 383u) {
                mega_st_u32_cg(&sync->gate_done, 0u);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();

        if (s_is_last) {
            __shared__ int32_t s_tok_idx[8][6];
            __shared__ float s_tok_w[8][6];
            __shared__ uint32_t s_mask[384];
            __shared__ uint8_t s_sk[384][8];
            __shared__ uint64_t s_hbm_bits[6];
            __shared__ int32_t s_uva_e[64];
            __shared__ int32_t s_hbm_heavy[64];
            __shared__ int32_t s_hbm_one[64];
            __shared__ int32_t s_n_uva;
            __shared__ int32_t s_n_heavy;
            __shared__ int32_t s_n_one;

            for (int i = tid; i < 384; i += 256) s_mask[i] = 0u;
            if (hbm_mask != nullptr && tid < 6) s_hbm_bits[tid] = __ldg(hbm_mask + tid);
            if (tid == 0) {
                s_n_uva = 0;
                s_n_heavy = 0;
                s_n_one = 0;
            }
            __syncthreads();

            int tok = (warp < M_CONST) ? warp : (M_CONST - 1);
            {
                const float* lrow = gate_logits_f32 + static_cast<size_t>(tok) * 384;
                float reg_sc[12], reg_bi[12];
#pragma unroll
                for (int i = 0; i < 12; ++i) {
                    int e = lane + i * 32;
                    reg_sc[i] = mega_ld_f32_cg(lrow + e);
                    reg_bi[i] = __ldg(gate_bias_f32 + e);
                }
#pragma unroll
                for (int i = 0; i < 12; ++i) {
                    float sc = r_sqrt_softplus(reg_sc[i]);
                    reg_sc[i] = sc;
                    reg_bi[i] = sc + reg_bi[i];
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
                    if (warp < M_CONST && lane == 0) {
                        s_tok_idx[tok][k] = best_e;
                        s_tok_w[tok][k] = w_val;
                    }
                    sum_w += w_val;
                }
                __syncwarp();
                if (warp < M_CONST && lane < 6) {
                    float inv = route_scale / (sum_w + 1e-20f);
                    int e = s_tok_idx[tok][lane];
                    moe_indices_i32[static_cast<size_t>(tok) * 6 + lane] = e;
                    moe_weights_f32[static_cast<size_t>(tok) * 6 + lane] = s_tok_w[tok][lane] * inv;
                    atomicOr(&s_mask[e], 1u << tok);
                    s_sk[e][tok] = static_cast<uint8_t>(lane);
                }
            }
            __syncthreads();

            for (int e = tid; e < 384; e += 256) {
                uint32_t msk = s_mask[e];
                if (msk != 0u) {
                    bool is_hbm = (hbm_mask != nullptr)
                        ? (((s_hbm_bits[e >> 6] >> (e & 63)) & 1ULL) != 0ULL)
                        : (__ldg(&experts[e].is_hbm) != 0);
                    if (!is_hbm) {
                        int pos = atomicAdd(&s_n_uva, 1);
                        if (pos < 64) s_uva_e[pos] = e;
                    } else if (__popc(msk) >= 2) {
                        int pos = atomicAdd(&s_n_heavy, 1);
                        if (pos < 64) s_hbm_heavy[pos] = e;
                    } else {
                        int pos = atomicAdd(&s_n_one, 1);
                        if (pos < 64) s_hbm_one[pos] = e;
                    }
                }
            }
            __syncthreads();

            int n_uva = min(s_n_uva, 64);
            int n_heavy = min(s_n_heavy, 64 - n_uva);
            int n_one = min(s_n_one, 64 - n_uva - n_heavy);
            int num_u = n_uva + n_heavy + n_one;
            if (tid == 0) {
                group_ws[0] = num_u;
                if (uva_miss_out != nullptr) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        uva_miss_out[k] = (n_uva > k) ? s_uva_e[k] : -1;
                    }
                }
            }
            if (used_mask_out != nullptr) {
                int w_id = tid >> 5;
                int l_id = tid & 31;
                if (w_id < 6) {
                    uint32_t lo = __ballot_sync(0xFFFFFFFFu, s_mask[w_id * 64 + l_id] != 0u);
                    uint32_t hi = __ballot_sync(0xFFFFFFFFu, s_mask[w_id * 64 + 32 + l_id] != 0u);
                    if (l_id == 0) {
                        used_mask_out[w_id] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                    }
                }
            }

            int32_t* u_exp = group_ws + 1;
            int32_t* u_cnt = group_ws + 1 + MEGA_MAX_GROUPS;
            int32_t* u_pairs = group_ws + 1 + 2 * MEGA_MAX_GROUPS;
            int n_hbm = n_heavy + n_one;
            // All-UVA-in-Wave-0 ordering: g=0 is UVA#0, g=1 is HBM#0 (keeps 8 TB/s HBM busy at t=0),
            // g=2..n_uva are remaining UVA#1..n_uva-1 (all C2C reads start in Wave 0!), then remaining HBM.
            for (int g = tid; g < num_u; g += 256) {
                int e;
                if (n_uva > 0 && n_hbm > 0) {
                    if (g == 0) {
                        e = s_uva_e[0];
                    } else if (g == 1) {
                        e = (n_heavy > 0) ? s_hbm_heavy[0] : s_hbm_one[0];
                    } else if (g <= n_uva) {
                        e = s_uva_e[g - 1];
                    } else {
                        int h = g - n_uva; // >= 1
                        e = (h < n_heavy) ? s_hbm_heavy[h] : s_hbm_one[h - n_heavy];
                    }
                } else if (g < n_uva) {
                    e = s_uva_e[g];
                } else {
                    int h = g - n_uva;
                    e = (h < n_heavy) ? s_hbm_heavy[h] : s_hbm_one[h - n_heavy];
                }
                uint32_t mask = s_mask[e];
                u_exp[g] = e;
                u_cnt[g] = __popc(mask);
                int p = 0;
                while (mask) {
                    int t = __ffs(mask) - 1;
                    mask &= (mask - 1u);
                    u_pairs[g * MEGA_MAX_TOKS_PER_GROUP + p] = (t << 8) | static_cast<int>(s_sk[e][t]);
                    ++p;
                }
            }
        }
    } else {
        int hc_bid = blockIdx.x - 384; // 0..MEGA_HC_CTAS-1
        int row = hc_bid / MEGA_HC_SPLITS; // 0..24
        int split = hc_bid - row * MEGA_HC_SPLITS;
        constexpr int HC_DIM = 20480;
        constexpr int HC_DIM8 = HC_DIM >> 3;
        constexpr int CHUNK = HC_DIM8 / MEGA_HC_SPLITS;
        int start = split * CHUNK;
        int end = start + CHUNK;

        float2 acc[M_CONST];
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = make_float2(0.0f, 0.0f);

        if (row < 24) {
            const float4* fn4 = reinterpret_cast<const float4*>(
                hc_fn + static_cast<size_t>(row) * HC_DIM);
            for (int i = start + tid; i < end; i += 256) {
                float4 f0, f1;
                mega_ld256_na_f32(fn4 + i * 2, f0, f1);
                float2 p0 = make_float2(f0.x, f0.y), p1 = make_float2(f0.z, f0.w);
                float2 p2 = make_float2(f1.x, f1.y), p3 = make_float2(f1.z, f1.w);
#pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                        h_b_hc + static_cast<size_t>(m) * HC_DIM) + i);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[0]), p0, acc[m]);
                    acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[1]), p1, acc[m]);
                    acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[2]), p2, acc[m]);
                    acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[3]), p3, acc[m]);
                }
            }
        } else {
            for (int i = start + tid; i < end; i += 256) {
#pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                        h_b_hc + static_cast<size_t>(m) * HC_DIM) + i);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 a0 = __bfloat1622float2(x2[0]);
                    float2 a1 = __bfloat1622float2(x2[1]);
                    float2 a2 = __bfloat1622float2(x2[2]);
                    float2 a3 = __bfloat1622float2(x2[3]);
                    acc[m] = mega_fma_f32x2(a0, a0, acc[m]);
                    acc[m] = mega_fma_f32x2(a1, a1, acc[m]);
                    acc[m] = mega_fma_f32x2(a2, a2, acc[m]);
                    acc[m] = mega_fma_f32x2(a3, a3, acc[m]);
                }
            }
        }

        __shared__ float s_w[M_CONST][8];
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            float v = warp_reduce_sum(acc[m].x + acc[m].y);
            if (lane == 0) s_w[m][warp] = v;
        }
        __syncthreads();
        if (warp == 0 && lane < M_CONST) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_w[lane][w];
            mega_st_f32_cg(
                hc_partials + (static_cast<size_t>(lane) * 25 + row) * MEGA_HC_SPLITS + split, tot);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t old = mega_atom_acq_rel_add(&sync->hc_done, 1u);
            if (old == static_cast<uint32_t>(MEGA_HC_CTAS - 1)) {
                mega_st_u32_cg(&sync->hc_done, 0u);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();

        if (s_is_last) {
            __shared__ float s_mixes[M_CONST][25];
            if (warp < M_CONST) {
                run_one_tok_sinkhorn_20(
                    hc_partials, hc_scale, hc_base, out_pre, out_post, out_comb,
                    s_mixes[warp], warp, norm_eps, hc_eps, lane);
            }
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// B = 9..16 Zero-Stall, Zero-Fence FFN-Router + HC Megakernel (2 passes of <=8 tokens -> 0B spills!)
__global__ void __launch_bounds__(256, 4) ffn_router_hc_megakernel_16(
    const uint16_t* __restrict__ h_norm_bf16,
    const uint16_t* __restrict__ gate_w_bf16,
    const float* __restrict__ gate_bias_f32,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    const uint64_t* __restrict__ hbm_mask,
    int32_t* __restrict__ uva_miss_out,
    uint64_t* __restrict__ used_mask_out,
    float* __restrict__ gate_logits_f32,
    float* __restrict__ moe_weights_f32,
    int32_t* __restrict__ moe_indices_i32,
    int32_t* __restrict__ group_ws,
    const uint16_t* __restrict__ h_b_hc,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    float* __restrict__ hc_partials,
    DsRouterHcSync* __restrict__ sync,
    int m_tot,
    float route_scale,
    float norm_eps,
    float hc_eps) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ int s_is_last;
    ds_pdl_wait();

    if (blockIdx.x < 384) {
        int row = blockIdx.x;
        const uint4* br = reinterpret_cast<const uint4*>(
            gate_w_bf16 + static_cast<size_t>(row) * 5120);
        __shared__ float s_w[8][8];
#pragma unroll 1
        for (int base_m = 0; base_m < m_tot; base_m += 8) {
            int m_cnt = min(8, m_tot - base_m);
            float2 acc[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) acc[m] = make_float2(0.0f, 0.0f);
#pragma unroll 1
            for (int i = tid; i < 640; i += 256) {
                uint4 bv = mega_ld128_na(br + i);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
                float2 bf[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) bf[j] = __bfloat1622float2(b2[j]);
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < m_cnt) {
                        uint4 av = __ldg(reinterpret_cast<const uint4*>(
                            h_norm_bf16 + static_cast<size_t>(base_m + m) * 5120) + i);
                        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            acc[m] = mega_fma_f32x2(__bfloat1622float2(a2[j]), bf[j], acc[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                float v = warp_reduce_sum(acc[m].x + acc[m].y);
                if (lane == 0) s_w[m][warp] = v;
            }
            __syncthreads();
            if (warp == 0 && lane < m_cnt) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_w[lane][w];
                mega_st_f32_cg(
                    gate_logits_f32 + static_cast<size_t>(base_m + lane) * 384 + row, tot);
            }
            __syncthreads();
        }
        if (tid == 0) {
            uint32_t old = mega_atom_acq_rel_add(&sync->gate_done, 1u);
            if (old == 383u) {
                mega_st_u32_cg(&sync->gate_done, 0u);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();

        if (s_is_last) {
            __shared__ int32_t s_tok_idx[8][6];
            __shared__ float s_tok_w[8][6];
            __shared__ uint32_t s_mask[384];
            __shared__ uint8_t s_sk[384][16];
            __shared__ uint64_t s_hbm_bits[6];
            __shared__ int32_t s_uva_e[128];
            __shared__ int32_t s_hbm_heavy[128];
            __shared__ int32_t s_hbm_one[128];
            __shared__ int32_t s_n_uva;
            __shared__ int32_t s_n_heavy;
            __shared__ int32_t s_n_one;

            for (int i = tid; i < 384; i += 256) s_mask[i] = 0u;
            if (hbm_mask != nullptr && tid < 6) s_hbm_bits[tid] = __ldg(hbm_mask + tid);
            if (tid == 0) {
                s_n_uva = 0;
                s_n_heavy = 0;
                s_n_one = 0;
            }
            __syncthreads();

            for (int base_t = 0; base_t < m_tot; base_t += 8) {
                int tok = base_t + warp;
                int safe_tok = (tok < m_tot) ? tok : (m_tot - 1);
                const float* lrow = gate_logits_f32 + static_cast<size_t>(safe_tok) * 384;
                float reg_sc[12], reg_bi[12];
#pragma unroll
                for (int i = 0; i < 12; ++i) {
                    int e = lane + i * 32;
                    reg_sc[i] = mega_ld_f32_cg(lrow + e);
                    reg_bi[i] = __ldg(gate_bias_f32 + e);
                }
#pragma unroll
                for (int i = 0; i < 12; ++i) {
                    float sc = r_sqrt_softplus(reg_sc[i]);
                    reg_sc[i] = sc;
                    reg_bi[i] = sc + reg_bi[i];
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
                    if (tok < m_tot && lane == 0) {
                        s_tok_idx[warp][k] = best_e;
                        s_tok_w[warp][k] = w_val;
                    }
                    sum_w += w_val;
                }
                __syncwarp();
                if (tok < m_tot && lane < 6) {
                    float inv = route_scale / (sum_w + 1e-20f);
                    int e = s_tok_idx[warp][lane];
                    moe_indices_i32[static_cast<size_t>(tok) * 6 + lane] = e;
                    moe_weights_f32[static_cast<size_t>(tok) * 6 + lane] = s_tok_w[warp][lane] * inv;
                    atomicOr(&s_mask[e], 1u << tok);
                    s_sk[e][tok] = static_cast<uint8_t>(lane);
                }
                __syncthreads();
            }

            for (int e = tid; e < 384; e += 256) {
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

            int n_uva = min(s_n_uva, MEGA_MAX_GROUPS);
            int n_heavy = min(s_n_heavy, MEGA_MAX_GROUPS - n_uva);
            int n_one = min(s_n_one, MEGA_MAX_GROUPS - n_uva - n_heavy);
            int num_u = n_uva + n_heavy + n_one;
            if (tid == 0) {
                group_ws[0] = num_u;
                if (uva_miss_out != nullptr) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        uva_miss_out[k] = (n_uva > k) ? s_uva_e[k] : -1;
                    }
                }
            }
            if (used_mask_out != nullptr) {
                int w_id = tid >> 5;
                int l_id = tid & 31;
                if (w_id < 6) {
                    uint32_t lo = __ballot_sync(0xFFFFFFFFu, s_mask[w_id * 64 + l_id] != 0u);
                    uint32_t hi = __ballot_sync(0xFFFFFFFFu, s_mask[w_id * 64 + 32 + l_id] != 0u);
                    if (l_id == 0) {
                        used_mask_out[w_id] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                    }
                }
            }

            int32_t* u_exp = group_ws + 1;
            int32_t* u_cnt = group_ws + 1 + MEGA_MAX_GROUPS;
            int32_t* u_pairs = group_ws + 1 + 2 * MEGA_MAX_GROUPS;
            int n_hbm = n_heavy + n_one;
            int n_triples = min(n_uva, n_hbm >> 1);
            int triple_len = n_triples * 3;
            for (int g = tid; g < num_u; g += 256) {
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
                    u_pairs[g * MEGA_MAX_TOKS_PER_GROUP + p] = (t << 8) | static_cast<int>(s_sk[e][t]);
                    ++p;
                }
            }
        }
    } else {
        int hc_bid = blockIdx.x - 384; // 0..MEGA_HC_CTAS-1
        int row = hc_bid / MEGA_HC_SPLITS; // 0..24
        int split = hc_bid - row * MEGA_HC_SPLITS;
        constexpr int HC_DIM = 20480;
        constexpr int HC_DIM8 = HC_DIM >> 3;
        constexpr int CHUNK = HC_DIM8 / MEGA_HC_SPLITS;
        int start = split * CHUNK;
        int end = start + CHUNK;

        __shared__ float s_w[8][8];
        for (int base_m = 0; base_m < m_tot; base_m += 8) {
            int m_cnt = min(8, m_tot - base_m);
            float2 acc[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) acc[m] = make_float2(0.0f, 0.0f);
            if (row < 24) {
                const float4* fn4 = reinterpret_cast<const float4*>(
                    hc_fn + static_cast<size_t>(row) * HC_DIM);
                for (int i = start + tid; i < end; i += 256) {
                    float4 f0, f1;
                    mega_ld256_na_f32(fn4 + i * 2, f0, f1);
                    float2 p0 = make_float2(f0.x, f0.y), p1 = make_float2(f0.z, f0.w);
                    float2 p2 = make_float2(f1.x, f1.y), p3 = make_float2(f1.z, f1.w);
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < m_cnt) {
                            uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                h_b_hc + static_cast<size_t>(base_m + m) * HC_DIM) + i);
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                            acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[0]), p0, acc[m]);
                            acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[1]), p1, acc[m]);
                            acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[2]), p2, acc[m]);
                            acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[3]), p3, acc[m]);
                        }
                    }
                }
            } else {
                for (int i = start + tid; i < end; i += 256) {
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < m_cnt) {
                            uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                h_b_hc + static_cast<size_t>(base_m + m) * HC_DIM) + i);
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                            float2 a0 = __bfloat1622float2(x2[0]);
                            float2 a1 = __bfloat1622float2(x2[1]);
                            float2 a2 = __bfloat1622float2(x2[2]);
                            float2 a3 = __bfloat1622float2(x2[3]);
                            acc[m] = mega_fma_f32x2(a0, a0, acc[m]);
                            acc[m] = mega_fma_f32x2(a1, a1, acc[m]);
                            acc[m] = mega_fma_f32x2(a2, a2, acc[m]);
                            acc[m] = mega_fma_f32x2(a3, a3, acc[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                float v = warp_reduce_sum(acc[m].x + acc[m].y);
                if (lane == 0) s_w[m][warp] = v;
            }
            __syncthreads();
            if (warp == 0 && lane < m_cnt) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_w[lane][w];
                mega_st_f32_cg(
                    hc_partials + (static_cast<size_t>(base_m + lane) * 25 + row) * MEGA_HC_SPLITS + split,
                    tot);
            }
            __syncthreads();
        }
        if (tid == 0) {
            uint32_t old = mega_atom_acq_rel_add(&sync->hc_done, 1u);
            if (old == static_cast<uint32_t>(MEGA_HC_CTAS - 1)) {
                mega_st_u32_cg(&sync->hc_done, 0u);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();

        if (s_is_last) {
            __shared__ float s_mixes[8][25];
            for (int base_t = 0; base_t < m_tot; base_t += 8) {
                int tok = base_t + warp;
                if (tok < m_tot) {
                    run_one_tok_sinkhorn_20(
                        hc_partials, hc_scale, hc_base, out_pre, out_post, out_comb,
                        s_mixes[warp], tok, norm_eps, hc_eps, lane);
                }
            }
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

template <int M_CONST>
__global__ void __launch_bounds__(256, 4) hc_mixes_sinkhorn_fused_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    float* __restrict__ hc_partials,
    DsRouterHcSync* __restrict__ sync,
    float norm_eps,
    float hc_eps) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int hc_bid = blockIdx.x; // 0..MEGA_HC_CTAS-1
    int row = hc_bid / MEGA_HC_SPLITS; // 0..24
    int split = hc_bid - row * MEGA_HC_SPLITS;
    constexpr int HC_DIM = 20480;
    constexpr int HC_DIM8 = HC_DIM >> 3;
    constexpr int CHUNK = HC_DIM8 / MEGA_HC_SPLITS;
    int start = split * CHUNK;
    int end = start + CHUNK;

    float2 acc[M_CONST];
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = make_float2(0.0f, 0.0f);
    ds_pdl_wait();

    if (row < 24) {
        const float4* fn4 = reinterpret_cast<const float4*>(
            hc_fn + static_cast<size_t>(row) * HC_DIM);
        for (int i = start + tid; i < end; i += 256) {
            float4 f0, f1;
            mega_ld256_na_f32(fn4 + i * 2, f0, f1);
            float2 p0 = make_float2(f0.x, f0.y), p1 = make_float2(f0.z, f0.w);
            float2 p2 = make_float2(f1.x, f1.y), p3 = make_float2(f1.z, f1.w);
#pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                    x_hc + static_cast<size_t>(m) * HC_DIM) + i);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[0]), p0, acc[m]);
                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[1]), p1, acc[m]);
                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[2]), p2, acc[m]);
                acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[3]), p3, acc[m]);
            }
        }
    } else {
        for (int i = start + tid; i < end; i += 256) {
#pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                    x_hc + static_cast<size_t>(m) * HC_DIM) + i);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 a0 = __bfloat1622float2(x2[0]);
                float2 a1 = __bfloat1622float2(x2[1]);
                float2 a2 = __bfloat1622float2(x2[2]);
                float2 a3 = __bfloat1622float2(x2[3]);
                acc[m] = mega_fma_f32x2(a0, a0, acc[m]);
                acc[m] = mega_fma_f32x2(a1, a1, acc[m]);
                acc[m] = mega_fma_f32x2(a2, a2, acc[m]);
                acc[m] = mega_fma_f32x2(a3, a3, acc[m]);
            }
        }
    }

    __shared__ float s_w[M_CONST][8];
    __shared__ int s_is_last;
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float v = warp_reduce_sum(acc[m].x + acc[m].y);
        if (lane == 0) s_w[m][warp] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < M_CONST) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[lane][w];
        mega_st_f32_cg(
            hc_partials + (static_cast<size_t>(lane) * 25 + row) * MEGA_HC_SPLITS + split, tot);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t old = mega_atom_acq_rel_add(&sync->hc_done, 1u);
        if (old == static_cast<uint32_t>(MEGA_HC_CTAS - 1)) {
            mega_st_u32_cg(&sync->hc_done, 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last) {
        __shared__ float s_mixes[M_CONST][25];
        if (warp < M_CONST) {
            run_one_tok_sinkhorn_20(
                hc_partials, hc_scale, hc_base, out_pre, out_post, out_comb,
                s_mixes[warp], warp, norm_eps, hc_eps, lane);
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

__global__ void __launch_bounds__(256, 4) hc_mixes_sinkhorn_fused_16_kernel(
    const uint16_t* __restrict__ x_hc,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    float* __restrict__ hc_partials,
    DsRouterHcSync* __restrict__ sync,
    int m_tot,
    float norm_eps,
    float hc_eps) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int hc_bid = blockIdx.x; // 0..MEGA_HC_CTAS-1
    int row = hc_bid / MEGA_HC_SPLITS; // 0..24
    int split = hc_bid - row * MEGA_HC_SPLITS;
    constexpr int HC_DIM = 20480;
    constexpr int HC_DIM8 = HC_DIM >> 3;
    constexpr int CHUNK = HC_DIM8 / MEGA_HC_SPLITS;
    int start = split * CHUNK;
    int end = start + CHUNK;

    __shared__ float s_w[8][8];
    __shared__ int s_is_last;
    ds_pdl_wait();
    for (int base_m = 0; base_m < m_tot; base_m += 8) {
        int m_cnt = min(8, m_tot - base_m);
        float2 acc[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) acc[m] = make_float2(0.0f, 0.0f);
        if (row < 24) {
            const float4* fn4 = reinterpret_cast<const float4*>(
                hc_fn + static_cast<size_t>(row) * HC_DIM);
            for (int i = start + tid; i < end; i += 256) {
                float4 f0, f1;
                mega_ld256_na_f32(fn4 + i * 2, f0, f1);
                float2 p0 = make_float2(f0.x, f0.y), p1 = make_float2(f0.z, f0.w);
                float2 p2 = make_float2(f1.x, f1.y), p3 = make_float2(f1.z, f1.w);
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < m_cnt) {
                        uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                            x_hc + static_cast<size_t>(base_m + m) * HC_DIM) + i);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[0]), p0, acc[m]);
                        acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[1]), p1, acc[m]);
                        acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[2]), p2, acc[m]);
                        acc[m] = mega_fma_f32x2(__bfloat1622float2(x2[3]), p3, acc[m]);
                    }
                }
            }
        } else {
            for (int i = start + tid; i < end; i += 256) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < m_cnt) {
                        uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                            x_hc + static_cast<size_t>(base_m + m) * HC_DIM) + i);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        float2 a0 = __bfloat1622float2(x2[0]);
                        float2 a1 = __bfloat1622float2(x2[1]);
                        float2 a2 = __bfloat1622float2(x2[2]);
                        float2 a3 = __bfloat1622float2(x2[3]);
                        acc[m] = mega_fma_f32x2(a0, a0, acc[m]);
                        acc[m] = mega_fma_f32x2(a1, a1, acc[m]);
                        acc[m] = mega_fma_f32x2(a2, a2, acc[m]);
                        acc[m] = mega_fma_f32x2(a3, a3, acc[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            float v = warp_reduce_sum(acc[m].x + acc[m].y);
            if (lane == 0) s_w[m][warp] = v;
        }
        __syncthreads();
        if (warp == 0 && lane < m_cnt) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_w[lane][w];
            mega_st_f32_cg(
                hc_partials + (static_cast<size_t>(base_m + lane) * 25 + row) * MEGA_HC_SPLITS + split,
                tot);
        }
        __syncthreads();
    }
    if (tid == 0) {
        uint32_t old = mega_atom_acq_rel_add(&sync->hc_done, 1u);
        if (old == static_cast<uint32_t>(MEGA_HC_CTAS - 1)) {
            mega_st_u32_cg(&sync->hc_done, 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last) {
        __shared__ float s_mixes[8][25];
        for (int base_t = 0; base_t < m_tot; base_t += 8) {
            int tok = base_t + warp;
            if (tok < m_tot) {
                run_one_tok_sinkhorn_20(
                    hc_partials, hc_scale, hc_base, out_pre, out_post, out_comb,
                    s_mixes[warp], tok, norm_eps, hc_eps, lane);
            }
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

// Zero-fence 128-CTA fused DSpark-5 MoE router megakernel (N=128, topk=3, M=5):
// Exact scalar fmaf matching bf16_gate_coop_kernel (0-ULP bit-identical!) while replacing 3 launches
// (bf16_gate_coop + moe_gate_topk + serial <<<1,32>>> moe_group_routes) with 1 megakernel (9 -> 3 launches!).
template <int M_CONST>
__global__ void __launch_bounds__(256, 4) dspark_router_128_3_megakernel(
    const uint16_t* __restrict__ h_norm_bf16,
    const uint16_t* __restrict__ gate_w_bf16,
    const float* __restrict__ gate_bias_f32,
    const DsMxfp4ExpertPtrs* __restrict__ experts,
    float* __restrict__ gate_logits_f32,
    float* __restrict__ moe_weights_f32,
    int32_t* __restrict__ moe_indices_i32,
    int32_t* __restrict__ group_ws,
    DsRouterHcSync* __restrict__ sync,
    float route_scale) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x; // 0..127

    const uint4* br = reinterpret_cast<const uint4*>(
        gate_w_bf16 + static_cast<size_t>(row) * 5120);
    float acc[M_CONST];
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;
    ds_pdl_wait();

    for (int i = tid; i < 640; i += 256) {
        uint4 bv = mega_ld128_na(br + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        float2 bf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) bf[j] = __bfloat1622float2(b2[j]);
#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            uint4 av = __ldg(reinterpret_cast<const uint4*>(
                h_norm_bf16 + static_cast<size_t>(m) * 5120) + i);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 af = __bfloat1622float2(a2[j]);
                acc[m] = fmaf(af.x, bf[j].x, fmaf(af.y, bf[j].y, acc[m]));
            }
        }
    }
    __shared__ float s_w[M_CONST][8];
    __shared__ int s_is_last;
#pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float v = warp_reduce_sum(acc[m]);
        if (lane == 0) s_w[m][warp] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < M_CONST) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[lane][w];
        mega_st_f32_cg(gate_logits_f32 + static_cast<size_t>(lane) * 128 + row, tot);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t old = mega_atom_acq_rel_add(&sync->gate_done, 1u);
        if (old == 127u) {
            mega_st_u32_cg(&sync->gate_done, 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last) {
        __shared__ int32_t s_tok_idx[8][3];
        __shared__ float s_tok_w[8][3];
        __shared__ uint32_t s_mask[128];
        __shared__ uint8_t s_sk[128][8];
        __shared__ int32_t s_uva_e[32];
        __shared__ int32_t s_hbm_heavy[32];
        __shared__ int32_t s_hbm_one[32];
        __shared__ int32_t s_n_uva;
        __shared__ int32_t s_n_heavy;
        __shared__ int32_t s_n_one;

        if (tid < 128) s_mask[tid] = 0u;
        if (tid == 0) {
            s_n_uva = 0;
            s_n_heavy = 0;
            s_n_one = 0;
        }
        __syncthreads();

        int tok = (warp < M_CONST) ? warp : (M_CONST - 1);
        {
            const float* lrow = gate_logits_f32 + static_cast<size_t>(tok) * 128;
            float reg_sc[4], reg_bi[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int e = lane + i * 32;
                reg_sc[i] = mega_ld_f32_cg(lrow + e);
                reg_bi[i] = __ldg(gate_bias_f32 + e);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float sc = r_sqrt_softplus(reg_sc[i]);
                reg_sc[i] = sc;
                reg_bi[i] = sc + reg_bi[i];
            }
            float sum_w = 0.0f;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                float best_v = -1e30f;
                int best_e = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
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
                for (int i = 0; i < 4; ++i) {
                    if ((lane + i * 32) == best_e) {
                        w_val = reg_sc[i];
                        reg_bi[i] = -1e30f;
                    }
                }
                w_val = __shfl_sync(0xFFFFFFFFu, w_val, best_e & 31);
                if (warp < M_CONST && lane == 0) {
                    s_tok_idx[tok][k] = best_e;
                    s_tok_w[tok][k] = w_val;
                }
                sum_w += w_val;
            }
            __syncwarp();
            if (warp < M_CONST && lane < 3) {
                float inv = route_scale / (sum_w + 1e-20f);
                int e = s_tok_idx[tok][lane];
                moe_indices_i32[static_cast<size_t>(tok) * 3 + lane] = e;
                moe_weights_f32[static_cast<size_t>(tok) * 3 + lane] = s_tok_w[tok][lane] * inv;
                atomicOr(&s_mask[e], 1u << tok);
                s_sk[e][tok] = static_cast<uint8_t>(lane);
            }
        }
        __syncthreads();

        if (tid < 128) {
            uint32_t msk = s_mask[tid];
            if (msk != 0u) {
                bool is_hbm = (__ldg(&experts[tid].is_hbm) != 0);
                if (!is_hbm) {
                    int pos = atomicAdd(&s_n_uva, 1);
                    if (pos < 32) s_uva_e[pos] = tid;
                } else if (__popc(msk) >= 2) {
                    int pos = atomicAdd(&s_n_heavy, 1);
                    if (pos < 32) s_hbm_heavy[pos] = tid;
                } else {
                    int pos = atomicAdd(&s_n_one, 1);
                    if (pos < 32) s_hbm_one[pos] = tid;
                }
            }
        }
        __syncthreads();

        int n_uva = min(s_n_uva, 32);
        int n_heavy = min(s_n_heavy, 32 - n_uva);
        int n_one = min(s_n_one, 32 - n_uva - n_heavy);
        int num_u = n_uva + n_heavy + n_one;
        if (tid == 0) {
            group_ws[0] = num_u;
        }
        int32_t* u_exp = group_ws + 1;
        int32_t* u_cnt = group_ws + 1 + MEGA_MAX_GROUPS;
        int32_t* u_pairs = group_ws + 1 + 2 * MEGA_MAX_GROUPS;
        if (tid < num_u) {
            int e;
            if (tid < n_uva) {
                e = s_uva_e[tid];
            } else if (tid < n_uva + n_heavy) {
                e = s_hbm_heavy[tid - n_uva];
            } else {
                e = s_hbm_one[tid - n_uva - n_heavy];
            }
            uint32_t mask = s_mask[e];
            u_exp[tid] = e;
            u_cnt[tid] = __popc(mask);
            int p = 0;
            while (mask) {
                int t = __ffs(mask) - 1;
                mask &= (mask - 1u);
                u_pairs[tid * MEGA_MAX_TOKS_PER_GROUP + p] = (t << 8) | static_cast<int>(s_sk[e][t]);
                ++p;
            }
        }
    }
    __syncthreads();
    ds_pdl_trigger();
}

extern "C" {

int ds_dspark_router_megakernel(
    const uint16_t* h_norm_bf16,
    const uint16_t* gate_w_bf16,
    const float* gate_bias_f32,
    const DsMxfp4ExpertPtrs* experts,
    float* gate_logits_f32,
    float* moe_weights_f32,
    int32_t* moe_indices_i32,
    int32_t* group_ws,
    int layer_id,
    int m,
    float route_scale,
    ds_stream_t stream) {
    if (m != 5) return -1;
    auto st = static_cast<cudaStream_t>(stream);
    DsRouterHcSync* sync = get_router_hc_sync(layer_id);
    return static_cast<int>(ds_launch_pdl(
        dspark_router_128_3_megakernel<5>, 128, 256, 0, st,
        h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, gate_logits_f32,
        moe_weights_f32, moe_indices_i32, group_ws, sync, route_scale));
}

int ds_ffn_router_hc_megakernel(
    const uint16_t* h_norm_bf16,
    const uint16_t* gate_w_bf16,
    const float* gate_bias_f32,
    const DsMxfp4ExpertPtrs* experts,
    const uint64_t* hbm_mask,
    int32_t* uva_miss_out,
    uint64_t* used_mask_out,
    float* gate_logits_f32,
    float* moe_weights_f32,
    int32_t* moe_indices_i32,
    int32_t* group_ws,
    const uint16_t* h_b_hc,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* out_pre,
    float* out_post,
    float* out_comb,
    int layer_id,
    int m,
    float route_scale,
    float norm_eps,
    float hc_eps,
    ds_stream_t stream) {
    if (m <= 0 || m > 16) return -1;
    auto st = static_cast<cudaStream_t>(stream);
    DsRouterHcSync* sync = get_router_hc_sync(layer_id);
    float* partials = get_mega_hc_partials();
    const int n_ctas = (h_b_hc != nullptr) ? (384 + MEGA_HC_CTAS) : 384;
    cudaError_t err;
    switch (m) {
        case 1: err = ds_launch_pdl(ffn_router_hc_megakernel<1>, n_ctas, 256, 0, st, h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, route_scale, norm_eps, hc_eps); break;
        case 2: err = ds_launch_pdl(ffn_router_hc_megakernel<2>, n_ctas, 256, 0, st, h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, route_scale, norm_eps, hc_eps); break;
        case 3: err = ds_launch_pdl(ffn_router_hc_megakernel<3>, n_ctas, 256, 0, st, h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, route_scale, norm_eps, hc_eps); break;
        case 4: err = ds_launch_pdl(ffn_router_hc_megakernel<4>, n_ctas, 256, 0, st, h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, route_scale, norm_eps, hc_eps); break;
        case 5: err = ds_launch_pdl(ffn_router_hc_megakernel<5>, n_ctas, 256, 0, st, h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, route_scale, norm_eps, hc_eps); break;
        case 6: err = ds_launch_pdl(ffn_router_hc_megakernel<6>, n_ctas, 256, 0, st, h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, route_scale, norm_eps, hc_eps); break;
        case 7: err = ds_launch_pdl(ffn_router_hc_megakernel<7>, n_ctas, 256, 0, st, h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, route_scale, norm_eps, hc_eps); break;
        case 8: err = ds_launch_pdl(ffn_router_hc_megakernel<8>, n_ctas, 256, 0, st, h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, route_scale, norm_eps, hc_eps); break;
        default: err = ds_launch_pdl(ffn_router_hc_megakernel_16, n_ctas, 256, 0, st, h_norm_bf16, gate_w_bf16, gate_bias_f32, experts, hbm_mask, uva_miss_out, used_mask_out, gate_logits_f32, moe_weights_f32, moe_indices_i32, group_ws, h_b_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, partials, sync, m, route_scale, norm_eps, hc_eps); break;
    }
    return static_cast<int>(err);
}

static DsRouterHcSync* g_attn_hc_sync = nullptr;
static float* g_attn_hc_partials = nullptr;

int ds_hc_mixes_sinkhorn_fused_bf16(
    const uint16_t* x_hc,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* out_pre,
    float* out_post,
    float* out_comb,
    int layer_id,
    int m,
    float norm_eps,
    float hc_eps,
    ds_stream_t stream) {
    if (m <= 0 || m > 16) return -1;
    if (!g_attn_hc_sync) {
        cudaMalloc(&g_attn_hc_sync, MEGA_MAX_LAYERS * sizeof(DsRouterHcSync));
        cudaMemset(g_attn_hc_sync, 0, MEGA_MAX_LAYERS * sizeof(DsRouterHcSync));
    }
    if (!g_attn_hc_partials) {
        cudaMalloc(&g_attn_hc_partials, 16 * 25 * MEGA_HC_SPLITS * sizeof(float));
    }
    auto st = static_cast<cudaStream_t>(stream);
    DsRouterHcSync* sync = g_attn_hc_sync + (layer_id % MEGA_MAX_LAYERS);
    cudaError_t err;
    switch (m) {
        case 1: err = ds_launch_pdl(hc_mixes_sinkhorn_fused_kernel<1>, MEGA_HC_CTAS, 256, 0, st, x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, g_attn_hc_partials, sync, norm_eps, hc_eps); break;
        case 2: err = ds_launch_pdl(hc_mixes_sinkhorn_fused_kernel<2>, MEGA_HC_CTAS, 256, 0, st, x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, g_attn_hc_partials, sync, norm_eps, hc_eps); break;
        case 3: err = ds_launch_pdl(hc_mixes_sinkhorn_fused_kernel<3>, MEGA_HC_CTAS, 256, 0, st, x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, g_attn_hc_partials, sync, norm_eps, hc_eps); break;
        case 4: err = ds_launch_pdl(hc_mixes_sinkhorn_fused_kernel<4>, MEGA_HC_CTAS, 256, 0, st, x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, g_attn_hc_partials, sync, norm_eps, hc_eps); break;
        case 5: err = ds_launch_pdl(hc_mixes_sinkhorn_fused_kernel<5>, MEGA_HC_CTAS, 256, 0, st, x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, g_attn_hc_partials, sync, norm_eps, hc_eps); break;
        case 6: err = ds_launch_pdl(hc_mixes_sinkhorn_fused_kernel<6>, MEGA_HC_CTAS, 256, 0, st, x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, g_attn_hc_partials, sync, norm_eps, hc_eps); break;
        case 7: err = ds_launch_pdl(hc_mixes_sinkhorn_fused_kernel<7>, MEGA_HC_CTAS, 256, 0, st, x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, g_attn_hc_partials, sync, norm_eps, hc_eps); break;
        case 8: err = ds_launch_pdl(hc_mixes_sinkhorn_fused_kernel<8>, MEGA_HC_CTAS, 256, 0, st, x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, g_attn_hc_partials, sync, norm_eps, hc_eps); break;
        default: err = ds_launch_pdl(hc_mixes_sinkhorn_fused_16_kernel, MEGA_HC_CTAS, 256, 0, st, x_hc, hc_fn, hc_scale, hc_base, out_pre, out_post, out_comb, g_attn_hc_partials, sync, m, norm_eps, hc_eps); break;
    }
    return static_cast<int>(err);
}

} // extern "C"
