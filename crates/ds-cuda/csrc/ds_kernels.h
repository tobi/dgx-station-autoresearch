#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* ds_stream_t;

// Device & memory management (GB300 SM103 ATS)
int ds_cuda_init_gb300(int* out_device_id, size_t* out_free_bytes, size_t* out_total_bytes);
int ds_cuda_mem_info(size_t* out_free_bytes, size_t* out_total_bytes);
int ds_cuda_malloc(void** ptr, size_t bytes);
int ds_cuda_free(void* ptr);
int ds_cuda_malloc_uva_pinned(void** ptr, size_t bytes);
int ds_cuda_free_uva_pinned(void* ptr);
int ds_cuda_host_register_mapped(void* ptr, size_t bytes);
int ds_cuda_host_unregister(void* ptr);
int ds_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, ds_stream_t stream);
int ds_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, ds_stream_t stream);
int ds_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes, ds_stream_t stream);
int ds_cuda_memcpy_default(void* dst, const void* src, size_t bytes, ds_stream_t stream);
int ds_cuda_memset_async(void* dst, int val, size_t bytes, ds_stream_t stream);
int ds_zero_u16_strided(
    uint16_t* base,
    size_t slot_stride,
    size_t touch_elems,
    int n_slots,
    ds_stream_t stream);
int ds_cuda_stream_create(ds_stream_t* out_stream);
int ds_cuda_stream_create_priority(ds_stream_t* out_stream, int high_priority);
int ds_cuda_stream_destroy(ds_stream_t stream);
int ds_cuda_stream_sync(ds_stream_t stream);
int ds_cuda_stream_query(ds_stream_t stream);
int ds_cuda_device_sync(void);
int ds_wait_uva_flag_u32(
    const uint32_t* flag_ptr,
    const uint32_t* expected_ptr,
    ds_stream_t stream);
const char* ds_cuda_last_error_str(void);

// CUDA Graph capture & replay (eliminates host launch overhead per layer!)
typedef void* ds_event_t;
int ds_cuda_event_create(ds_event_t* out_ev);
int ds_cuda_event_create_timed(ds_event_t* out_ev);
int ds_cuda_event_destroy(ds_event_t ev);
int ds_cuda_event_record(ds_event_t ev, ds_stream_t stream);
int ds_cuda_event_query(ds_event_t ev);
int ds_cuda_event_sync(ds_event_t ev);
int ds_cuda_event_elapsed_ms(ds_event_t start, ds_event_t stop, float* out_ms);
int ds_cuda_stream_wait_event(ds_stream_t stream, ds_event_t ev);

typedef void* ds_graph_exec_t;
int ds_cuda_graph_begin_capture(ds_stream_t stream);
int ds_cuda_graph_end_capture(ds_stream_t stream, ds_graph_exec_t* out_exec);
int ds_cuda_graph_launch(ds_graph_exec_t exec, ds_stream_t stream);
int ds_cuda_graph_destroy(ds_graph_exec_t exec);

// Fused hc_pre + RMSNorm (saves 2 launches + 2 memory round-trips per layer!)
int ds_hc_pre_rmsnorm_bf16_and_moe_f16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream);

int ds_hc_pre_rmsnorm_mxfp8_bf16(
    const uint16_t* x_hc,
    const float* pre_mix,
    const uint16_t* weight,
    uint16_t* out_norm,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream);

int ds_hc_pre_rmsnorm_bf16(
    const uint16_t* x_hc,   // [N, hc_mult, D]
    const float* pre_mix,   // [N, hc_mult]
    const uint16_t* weight, // [D]
    uint16_t* out_norm,     // [N, D]
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream);

// Norm / Hyper-Connections / RoPE / Engram / Embed
int ds_embed_expand_hc_bf16(
    const uint32_t* token_ids,    // [N]
    const uint16_t* embed_weight, // [vocab, D] BF16
    uint16_t* out_hc,             // [N, hc_mult, D] BF16
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream);

int ds_rmsnorm_bf16(
    const uint16_t* x,      // [N, D]
    const uint16_t* weight, // [D]
    uint16_t* y,            // [N, D]
    int n_rows,
    int dim,
    float eps,
    ds_stream_t stream);

int ds_rmsnorm_strided_bf16(
    const uint16_t* x,      // [N, in_stride]
    int in_stride,
    const uint16_t* weight, // [D]
    uint16_t* y,            // [N, D]
    int n_rows,
    int dim,
    float eps,
    ds_stream_t stream);

int ds_hc_mixes_sinkhorn_bf16(
    const uint16_t* x_hc,     // [N, hc_mult * D] BF16
    const float* hc_fn,       // [mix_hc, hc_mult * D] F32
    const float* hc_scale,    // [3] F32
    const float* hc_base,     // [mix_hc] F32
    float* out_pre,           // [N, hc_mult] F32
    float* out_post,          // [N, hc_mult] F32
    float* out_comb,          // [N, hc_mult, hc_mult] F32
    int n_tokens,
    int dim,
    int hc_mult,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    ds_stream_t stream);

int ds_hc_pre_bf16(
    const uint16_t* x_hc,  // [N, hc_mult, D]
    const float* pre_mix,  // [N, hc_mult]
    uint16_t* out,         // [N, D]
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream);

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
    ds_stream_t stream);

int ds_hc_post_bf16(
    const uint16_t* sub_out,  // [N, D]
    const uint16_t* residual, // [N, hc_mult, D]
    const float* post_mix,    // [N, hc_mult]
    const float* comb_mix,    // [N, hc_mult, hc_mult]
    uint16_t* out_hc,         // [N, hc_mult, D]
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream);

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
    ds_stream_t stream);

int ds_bf16_to_f32(
    const uint16_t* src_bf16,
    float* dst_f32,
    int n_elems,
    ds_stream_t stream);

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
    ds_stream_t stream);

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
    ds_stream_t stream);

int ds_engram_gate_bf16(
    uint16_t* x_hc,           // [N, hc_mult, D] in/out
    const uint16_t* kv_proj,  // [N, (hc_mult + 1) * D] BF16
    const uint16_t* q_weight, // [hc_mult, D] BF16
    const uint16_t* k_weight, // [hc_mult, D] BF16
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    ds_stream_t stream);

int ds_rope_bf16(
    uint16_t* x,           // [N, n_heads, head_dim] (rotates last rope_dim)
    const float* cos_sin,  // [max_pos, rope_dim] interleaved (cos, sin)
    const int32_t* pos_ids,// [N]
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    int inverse,
    ds_stream_t stream);

int ds_kv_norm_rope_write_strided_bf16(
    const uint16_t* src_kv,    // [N, in_stride] starting at kv offset
    int in_stride,
    const uint16_t* kv_norm_w, // [512] BF16
    const float* cos_sin,      // [max_pos, rope_dim]
    const int32_t* pos_ids,    // [N]
    uint16_t* dst_kv_cur,      // [N, 512] BF16
    uint16_t* window_kv_slot0, // [512] BF16 (receives tok 0)
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

int ds_kv_norm_rope_scatter_strided_bf16(
    const uint16_t* src_kv,    // [N, in_stride] starting at kv offset
    int in_stride,
    const uint16_t* kv_norm_w, // [512] BF16
    const float* cos_sin,      // [max_pos, rope_dim]
    const int32_t* pos_ids,    // [N]
    const int32_t* seq_slots,  // [N]
    uint16_t* window_kv_layer, // [max_batch, window_size, head_dim] BF16
    int window_size,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

// DeepInfer V41_FORMAT (MXFP8: 528 B/tok) SWA KV norm+RoPE writers & ring copy
int ds_kv_norm_rope_write_strided_mxfp8(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint8_t* dst_kv_cur,       // [N, 528] MXFP8
    uint8_t* window_kv_slot0,  // [528] MXFP8 (nullable)
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

int ds_kv_norm_rope_write_strided_fp4(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    uint8_t* dst_kv_cur,       // [N, 288] FP4-E4M3
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

int ds_kv_norm_rope_scatter_strided_mxfp8(
    const uint16_t* src_kv,
    int in_stride,
    const uint16_t* kv_norm_w,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint8_t* window_kv_layer,  // [max_batch, window_size, 528] MXFP8
    int window_size,
    int n_tokens,
    int head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

int ds_prefill_window_kv_prepare_mxfp8(
    const uint8_t* src_ring_slot,
    uint8_t* dst_prefill_ring,
    int start_pos,
    int copy_prev,
    int src_ring_cap,
    int dst_ring_cap,
    ds_stream_t stream);

int ds_prefill_window_kv_commit_mxfp8(
    const uint8_t* src_prefill_ring,
    uint8_t* dst_ring_slot,
    int start_pos,
    int n_tokens,
    int src_ring_cap,
    int dst_ring_cap,
    ds_stream_t stream);

int ds_compressor_pool_norm_bf16(
    const float* comp_kv_f32,  // [N, 512] F32
    const float* comp_sc_f32,  // [N, 512] F32 (nullptr when ratio == 1)
    const uint16_t* norm_w,    // [512] BF16
    float* kv_state_f32,       // [max_batch, 2, 512] F32 (nullptr when ratio == 1)
    float* sc_state_f32,       // [max_batch, 2, 512] F32 (nullptr when ratio == 1)
    const int32_t* pos_ids,    // [N]
    const int32_t* seq_slots,  // [N]
    uint16_t* out_latent_bf16, // [N, 512] BF16 (pre-RoPE)
    int n_tokens,
    int head_dim,
    int compress_ratio,
    float eps,
    ds_stream_t stream);

int ds_indexer_append_k_and_rope_latent_bf16(
    const float* idx_k_raw_f32,     // [N, 128] F32
    const uint16_t* idx_k_norm_w,   // [128] BF16
    const uint16_t* comp_latent,    // [N, 512] BF16 (pre-RoPE)
    const float* cos_sin,           // [max_pos, rope_dim]
    const int32_t* pos_ids,         // [N]
    const int32_t* seq_slots,       // [N]
    uint16_t* index_k_cache,        // [max_batch, max_comp_len, 128] BF16
    uint16_t* compress_kv_cache,    // [max_batch, max_comp_len, 512] BF16
    int max_comp_len,
    int n_tokens,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

// Zero-copy shared paged KV prefix blocks (256 compressed entries per physical page).
#define DS_KV_PAGE_SIZE 256
#define DS_KV_PAGE_SHIFT 8
#define DS_KV_PAGE_MASK 255

// DeepInfer FP4 KV appender: index_k per-32 MXFP4 (68 B/tok) + compress_kv per-16 FP4-E4M3 (288 B/tok)
int ds_indexer_append_k_and_rope_latent_fp4(
    const float* idx_k_raw_f32,
    const uint16_t* idx_k_norm_w,
    const uint16_t* comp_latent,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint8_t* index_k_cache,         // [max_batch, max_comp_len, 68] MXFP4
    uint8_t* compress_kv_cache,     // [max_batch, max_comp_len, 288] FP4-E4M3
    int max_comp_len,
    int n_tokens,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

int ds_indexer_append_k_and_rope_latent_fp4_paged(
    const float* idx_k_raw_f32,
    const uint16_t* idx_k_norm_w,
    const uint16_t* comp_latent,
    const float* cos_sin,
    const int32_t* pos_ids,
    const int32_t* seq_slots,
    uint8_t* index_k_pool,          // [num_phys_pages, 256, 68] MXFP4
    uint8_t* compress_kv_pool,      // [num_phys_pages, 256, 288] FP4-E4M3
    const int32_t* page_table,      // [max_batch, max_pages] physical page IDs (nullable -> contiguous)
    int max_pages,
    int max_comp_len,
    int n_tokens,
    int compress_ratio,
    int head_dim,
    int index_head_dim,
    int rope_dim,
    float eps,
    ds_stream_t stream);

int ds_build_window_topk_idxs(
    const int32_t* pos_ids,
    int32_t* topk_idxs,        // [N, window_size]
    int n_tokens,
    int window_size,
    ds_stream_t stream);

int ds_build_window_topk_idxs_ring(
    const int32_t* pos_ids,
    int32_t* topk_idxs,
    int n_tokens,
    int window_size,
    int ring_cap,
    ds_stream_t stream);

int ds_mask_window_topk_before_pos(
    const int32_t* pos_ids,
    int32_t* topk_idxs,
    int n_tokens,
    int row_stride,
    int window_size,
    int min_win_pos,
    ds_stream_t stream);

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
    ds_stream_t stream);

// Exact DeepSeek-V4.1 two-level Lightning Indexer with Layer-20 candidate block pre-filtering:
//   cand_mode == 0: standard full-range scoring (layers 2, 8, 14)
//   cand_mode == 1: candidate source (layer 20) — scores all positions, selects top `cand_topk_blocks`
//                   8-position blocks (pinning the newest partial block to +inf) into `cand_blocks`
//   cand_mode == 2: candidate consumer (layers 24, 28, 32, 36) — when compress_len > cand_topk_blocks * 8,
//                   scores ONLY the `cand_topk_blocks` selected blocks and maps top-k back to original slots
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
    ds_stream_t stream);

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
    ds_stream_t stream);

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
    ds_stream_t stream);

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
    ds_stream_t stream);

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
    ds_stream_t stream);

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
    ds_stream_t stream);

int ds_extract_hc_mean_bf16(
    const uint16_t* x_hc,
    uint16_t* out_main_hidden,
    int target_slot,
    int n_targets,
    int n_tokens,
    int dim,
    int hc_mult,
    ds_stream_t stream);

int ds_build_dspark_topk_idxs(
    const int32_t* start_pos_ptr,
    int32_t* topk_idxs,
    int window_size,
    int ring_cap,
    int block_size,
    ds_stream_t stream);

int ds_build_dspark_topk_idxs_batch(
    const int32_t* start_pos_ptr,
    int32_t* topk_idxs,
    int window_size,
    int ring_cap,
    int block_size,
    int n_streams,
    ds_stream_t stream);

int ds_dspark_markov_add_argmax_f32(
    float* logits_row,
    const uint16_t* m_embed,
    const uint16_t* m_head,
    const uint32_t* prev_tok_ptr,
    uint32_t* out_tok_ptr,
    int vocab,
    int rank,
    ds_stream_t stream);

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
    ds_stream_t stream);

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
    ds_stream_t stream);

int ds_indexer_score_topk_bf16(
    const uint16_t* q_idx_bf16,    // [N, 32, 128] BF16 (already RoPE'd)
    const float* w_idx_f32,        // [N, 32] F32
    const uint16_t* index_k_cache, // [max_batch, max_comp_len, 128] BF16
    const int32_t* pos_ids,        // [N]
    const int32_t* seq_slots,      // [N]
    float* score_scratch,          // [N, max_comp_len] F32
    int32_t* topk_idxs,            // [N, window_size + index_topk]
    int n_tokens,
    int window_size,
    int index_topk,
    int compress_ratio,
    int max_comp_len,
    int index_n_heads,
    int index_head_dim,
    ds_stream_t stream);

// Quantized GEMV / GEMM (SM103 FP8 32x32 UE8M0 & MXFP4 1x32 UE8M0 & BF16)
int ds_rmsnorm_fp8_block32_gemm_bf16_strided(
    const uint16_t* a_bf16,
    int in_stride,
    const uint16_t* norm_w,
    const uint8_t* b_fp8,
    const uint8_t* b_scale,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    float eps,
    ds_stream_t stream);

int ds_fp8_block32_gemm_bf16(
    const uint16_t* a_bf16,    // [M, K] BF16
    const uint8_t* b_fp8,      // [N, K] F8_E4M3
    const uint8_t* b_scale,    // [N/32, K/32] F8_E8M0
    uint16_t* c_bf16,          // [M, N] BF16
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_mxfp4_gemm_bf16(
    const uint16_t* a_bf16,    // [M, K] BF16
    const uint8_t* b_fp4,      // [N, K/2] packed 2x FP4 E2M1 along K (HBM or Grace C2C UVA!)
    const uint8_t* b_scale,    // [N, K/32] F8_E8M0 (HBM or Grace C2C UVA!)
    uint16_t* c_bf16,          // [M, N] BF16
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_bf16_gate_coop_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_fp8_wqa_160t_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_bf16_gemm_f32(
    const uint16_t* a_bf16, // [M, K] BF16
    const uint16_t* b_bf16, // [N, K] BF16
    float* c_f32,           // [M, N] F32
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_grouped_wo_a_fp8_bf16(
    const uint16_t* o_bf16,    // [M, o_groups, group_in_dim] (M, 8, 4096)
    const uint8_t* wo_a_fp8,   // [o_groups * o_lora_rank, group_in_dim] (8192, 4096)
    const uint8_t* wo_a_scale, // [8192/32, 4096/32] F8_E8M0
    uint16_t* out_bf16,        // [M, o_groups * o_lora_rank] (M, 8192)
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream);

// Sparse MLA Attention (sliding window + compressed KV + attn_sink)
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
    ds_stream_t stream);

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
    ds_stream_t stream);

int ds_sparse_mla_attn_rope_dual_mxfp8(
    const uint16_t* q_bf16,       // [M, n_heads, 512]
    const uint16_t* win_kv_base,  // [max_batch, window_size, 512]
    const uint16_t* comp_kv_base, // [max_batch, max_comp_len, 512] (nullable if compress_ratio==0)
    const int32_t* seq_slots,     // [M]
    const float* attn_sink,       // [n_heads]
    const int32_t* topk_idxs,     // [M, topk] (<window_size -> win_kv, >=window_size -> comp_kv)
    const float* cos_sin,         // [max_pos, rope_dim]
    const int32_t* pos_ids,       // [M]
    int m,
    int n_heads,
    int head_dim,
    int rope_dim,
    int o_groups,
    int window_size,
    int max_comp_len,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

// DeepInfer QKV Sparse MLA readers: win_kv = MXFP8 (528 B/tok), comp_kv = FP4-E4M3 (288 B/tok)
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
    ds_stream_t stream);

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
    ds_stream_t stream);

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
    ds_stream_t stream);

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
    ds_stream_t stream);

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
    ds_stream_t stream);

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
    ds_stream_t stream);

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
    ds_stream_t stream);

int ds_cublaslt_grouped_wo_a_mxfp8_prequant(
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_scale_swizzled,
    uint16_t* out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream);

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
    ds_stream_t stream);

int ds_sparse_mla_attn_bf16(
    const uint16_t* q_bf16,     // [M, n_heads, head_dim]
    const uint16_t* kv_bf16,    // [kv_len, head_dim] (shared KV across heads!)
    const float* attn_sink,     // [n_heads] F32
    const int32_t* topk_idxs,   // [M, topk] (-1 for masked)
    uint16_t* o_bf16,           // [M, n_heads, head_dim]
    int m,
    int n_heads,
    int head_dim,
    int topk,
    float softmax_scale,
    ds_stream_t stream);

// MoE routing + clamped SwiGLU + weighted accumulate + argmax
int ds_moe_gate_topk(
    const float* logits_f32,  // [M, n_experts]
    const float* bias_f32,    // [n_experts]
    float* out_weights,       // [M, topk]
    int32_t* out_indices,     // [M, topk]
    int m,
    int n_experts,
    int topk,
    float route_scale,
    ds_stream_t stream);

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
    ds_stream_t stream);

int ds_swiglu_clamped_bf16(
    const uint16_t* gate_bf16, // [M, inter_dim]
    const uint16_t* up_bf16,   // [M, inter_dim]
    const float* row_weight,   // optional [M] F32 (NULL if unweighted)
    uint16_t* out_bf16,        // [M, inter_dim]
    int m,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

typedef struct {
    const uint8_t* w1;
    const uint8_t* w1_scale;
    const uint8_t* w2;
    const uint8_t* w2_scale;
    const uint8_t* w3;
    const uint8_t* w3_scale;
    int is_hbm;
} DsMxfp4ExpertPtrs;

typedef struct {
    DsMxfp4ExpertPtrs* dst;
    DsMxfp4ExpertPtrs val;
} DsExpertPtrPatch;

typedef struct {
    uint64_t* dst;
    uint64_t bits[6];
} DsMaskPatch;

int ds_patch_expert_tables(
    const DsExpertPtrPatch* ptr_patches,
    int n_ptr,
    const DsMaskPatch* mask_patches,
    int n_mask,
    ds_stream_t stream);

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
    ds_stream_t stream);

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
    ds_stream_t stream);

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
    ds_stream_t stream);

int ds_fp8_w13_swiglu_bf16(
    const uint16_t* a_bf16,     // [M, K] BF16
    const uint8_t* w1_fp8,      // [N, K] F8_E4M3
    const uint8_t* w1_scale,    // [N/32, K/32] F8_E8M0
    const uint8_t* w3_fp8,      // [N, K] F8_E4M3
    const uint8_t* w3_scale,    // [N/32, K/32] F8_E8M0
    uint16_t* out_bf16,         // [M, N] BF16
    int m,
    int n,
    int k,
    float swiglu_limit,
    ds_stream_t stream);

int ds_moe_routed_w13_swiglu_mxfp4(
    const uint16_t* a_bf16,              // [M, K] BF16
    const DsMxfp4ExpertPtrs* experts,    // [n_loaded] GPU table (HBM or Grace UVA ptrs!)
    const int32_t* moe_indices,          // [M, topk]
    const float* moe_weights,            // [M, topk]
    uint16_t* out_act_bf16,              // [M, topk, inter_dim] BF16
    int m,
    int topk,
    int n_loaded_experts,
    int inter_dim,
    int k,
    float swiglu_limit,
    ds_stream_t stream);

int ds_moe_routed_w2_reduce_mxfp4(
    const uint16_t* act_bf16,            // [M, topk, inter_dim] BF16
    const DsMxfp4ExpertPtrs* experts,    // [n_loaded] GPU table
    const int32_t* moe_indices,          // [M, topk]
    uint16_t* dst_add_bf16,              // [M, hidden_dim] BF16 (in-place add!)
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    ds_stream_t stream);

int ds_moe_grouped_mxfp4_forward(
    const uint16_t* a_bf16,              // [M, K] BF16
    const DsMxfp4ExpertPtrs* experts,    // [n_loaded] GPU table
    const int32_t* moe_indices,          // [M, topk]
    const float* moe_weights,            // [M, topk]
    uint16_t* moe_act_bf16,              // [M, topk, inter_dim] scratch
    float* sub_out_f32,                  // [M, hidden_dim] scratch
    float* moe_w2_partial_f32,           // [topk, hidden_dim] caller-owned scratch for M=1 deterministic reduction
    int32_t* group_ws,                   // [2048] i32 scratch workspace on GPU
    uint16_t* dst_add_bf16,              // [M, hidden_dim] BF16 (in-place add!)
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

// General-M (up to M=4096, all 384 experts, fused W13+SwiGLU Tensor Core MXFP4)
// routed MoE forward for large-chunk prefill.
int ds_moe_prefill_mxfp4_forward(
    const uint16_t* a_bf16,              // [M, hidden_dim] BF16
    const DsMxfp4ExpertPtrs* experts,    // [n_loaded] GPU table
    const uint64_t* hbm_mask,            // [6] 384-bit HBM residency mask (or NULL)
    const int32_t* moe_indices,          // [M, topk]
    const float* moe_weights,            // [M, topk]
    uint16_t* a_f16_ws,                  // [M, hidden_dim] FP16 scratch (caller-owned)
    uint16_t* w13_bf16_ws,               // unused when fused W13+SwiGLU is used (may be NULL)
    uint16_t* moe_act_f16_ws,            // [M, topk, inter_dim] FP16 scratch (caller-owned)
    float* sub_out_f32,                  // [M, hidden_dim] FP32 output (zeroed internally)
    int32_t* group_ws,                   // [32768] i32 workspace on GPU
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

// Split HBM / Cold-UVA prefill MoE Stage 1 (M <= 8192):
// Converts a_bf16->MXFP8, partitions active tiles into [0..n_hbm) and [n_hbm..n_total),
// writes active cold-expert metadata into ATS-pinned cold_meta_uva ([1 + 3*384]),
// records routes_ready_ev (so CPU wakes up while HBM MoE runs!),
// and launches HBM-only fused W13+SwiGLU + W2 on stream.
int ds_moe_prefill_mxfp4_prepare_and_hbm_partials(
    const uint16_t* a_bf16,              // [M, hidden_dim] BF16
    const DsMxfp4ExpertPtrs* experts,    // [n_loaded] GPU table
    const uint64_t* hbm_mask,            // [6] 384-bit HBM residency mask (or NULL)
    const int32_t* moe_indices,          // [M, topk]
    const float* moe_weights,            // [M, topk]
    uint16_t* a_f16_ws,                  // [M, hidden_dim] MXFP8 scratch (caller-owned)
    uint16_t* moe_act_f16_ws,            // [M, topk, inter_dim] MXFP8 scratch (caller-owned)
    float* sub_out_f32,                  // [M, topk, hidden_dim] FP32 partials; every route must be valid
    int32_t* group_ws,                   // [65536] i32 workspace on GPU
    int32_t* cold_meta_uva,              // [1 + 3*384] ATS-pinned cold metadata
    ds_event_t routes_ready_ev,          // recorded after routing, before HBM MoE
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

// Split HBM / Cold-UVA prefill MoE Stage 2 (M <= 8192):
// Executes fused W13+SwiGLU + W2 for contiguous cold tile range [tile_start .. tile_end)
// and writes each cold route to its own FP32 partial. When stage_bank_base != NULL, reads MXFP4 weights
// from the HBM staging bank (up to 16 contiguous EXP_STRIDE slots) at 8 TB/s;
// when stage_bank_base == NULL, reads directly from experts[e].
int ds_moe_prefill_mxfp4_cold_range_partials(
    const uint16_t* a_f16_ws,            // [M, hidden_dim] MXFP8 (from Stage 1)
    const DsMxfp4ExpertPtrs* experts,    // [n_loaded] GPU table (fallback if stage_bank_base==NULL)
    const uint8_t* stage_bank_base,      // HBM staging bank base (or NULL for direct UVA)
    const int32_t* se_list,
    int n_se,
    const float* moe_weights,            // [M, topk]
    uint16_t* moe_act_f16_ws,            // [M, topk, inter_dim] MXFP8 scratch
    float* sub_out_f32,                  // [M, topk, hidden_dim] FP32 partials; every route must be valid
    const int32_t* group_ws,             // [65536] i32 workspace from Stage 1
    int tile_start,
    int tile_end,
    int m,
    int topk,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

// Split HBM / Cold-UVA prefill MoE Stage 1 (accumulating mode for multi-chunk layer-major groups):
// Identical to ds_moe_prefill_mxfp4_prepare_and_hbm_partials, but accumulates HBM W2 outputs directly
// into caller-initialized [M, hidden_dim] FP32 `sub_out_f32` (6x smaller HBM footprint per chunk).
int ds_moe_prefill_mxfp4_prepare_and_hbm_accum(
    const uint16_t* a_bf16,
    const DsMxfp4ExpertPtrs* experts,
    const uint64_t* hbm_mask,
    const int32_t* moe_indices,
    const float* moe_weights,
    uint16_t* a_f16_ws,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    int32_t* group_ws,
    int32_t* cold_meta_uva,
    ds_event_t routes_ready_ev,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

// Split HBM / Cold-UVA prefill MoE Stage 2 (accumulating mode for multi-chunk layer-major groups):
// Accumulates cold W2 outputs directly into [M, hidden_dim] FP32 `sub_out_f32`.
int ds_moe_prefill_mxfp4_cold_range_accum(
    const uint16_t* a_f16_ws,
    const DsMxfp4ExpertPtrs* experts,
    const uint8_t* stage_bank_base,
    const int32_t* se_list,
    int n_se,
    const float* moe_weights,
    uint16_t* moe_act_f16_ws,
    float* sub_out_f32,
    const int32_t* group_ws,
    int tile_start,
    int tile_end,
    int m,
    int topk,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);

// Prefill sliding-window ring staging helpers:
// 1) Prepare: copy [max(0, start_pos - copy_prev) .. start_pos) from persistent ring (cap=256)
//    into larger per-layer prefill ring (cap=1024) so M<=512 causal attention has zero wraparound overwrite.
// 2) Commit: copy tail min(n_tokens, dst_ring_cap) new KVs back into persistent ring (cap=256).
int ds_prefill_window_kv_prepare_bf16(
    const uint16_t* src_ring_slot,       // [src_ring_cap, head_dim]
    uint16_t* dst_prefill_ring,          // [dst_ring_cap, head_dim]
    int start_pos,
    int copy_prev,
    int src_ring_cap,
    int dst_ring_cap,
    int head_dim,
    ds_stream_t stream);

int ds_prefill_window_kv_commit_bf16(
    const uint16_t* src_prefill_ring,    // [src_ring_cap, head_dim]
    uint16_t* dst_ring_slot,             // [dst_ring_cap, head_dim]
    int start_pos,
    int n_tokens,
    int src_ring_cap,
    int dst_ring_cap,
    int head_dim,
    ds_stream_t stream);

int ds_add_f32_to_bf16_inplace(
    uint16_t* dst_bf16,
    const float* src_f32,
    int n_elems,
    ds_stream_t stream);

int ds_bf16_add_inplace(
    uint16_t* dst,
    const uint16_t* src,
    int n_elems,
    ds_stream_t stream);

// SM103 cuBLASLt 13.3 tcgen05 MXFP8 (5.7 TB/s) & BF16 (6.5 TB/s) Tensor Core GEMM
typedef struct {
    const uint8_t* w13;             // [2 * inter_dim, hidden_dim/2] stacked w1+w3 FP4
    const uint8_t* w13_scale_ue4m3; // Blackwell 128x4 swizzled shifted UE4M3
    const uint8_t* w2;              // [hidden_dim, inter_dim/2] FP4
    const uint8_t* w2_scale_ue4m3;  // Blackwell 128x4 swizzled shifted UE4M3
    int is_hbm;
} DsNvfp4ExpertPtrs;

int ds_swiglu_stacked_bf16(
    const uint16_t* w13_out,
    uint16_t* out_bf16,
    int m,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);
int ds_swiglu_stacked_mxfp8_aux(
    const uint16_t* w13_out,
    int m,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t stream);
int ds_cublaslt_init(void);
size_t ds_fp8_swizzled_scale_bytes(int n, int k);
size_t ds_fp4_ue4m3_swizzled_scale_bytes(int n, int k);
int ds_swizzle_fp8_blk32_scales(
    const uint8_t* src_blk32,
    uint8_t* dst_swizzled,
    int n,
    int k,
    ds_stream_t stream);
int ds_cublaslt_mxfp8_gemm_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_cublaslt_mxfp8_gemm_bf16_prequant(
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);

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
    ds_stream_t stream);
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
    ds_stream_t stream);

int ds_cublaslt_mxfp8_gemm_bf16_aux(
    const uint16_t* a_bf16,
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
    const uint8_t* b_fp8,
    const uint8_t* b_scale_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);
int ds_cublaslt_bf16_gemm_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    ds_stream_t stream);
int ds_swizzle_mxfp4_ue8m0_to_ue4m3(
    const uint8_t* src_ue8m0,
    uint8_t* dst_swizzled,
    int n,
    int k,
    ds_stream_t stream);
int ds_cublaslt_nvfp4_gemm_bf16(
    const uint16_t* a_bf16,
    const uint8_t* b_fp4,
    const uint8_t* b_scale_ue4m3_swizzled,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);
int ds_cublaslt_moe_nvfp4_forward(
    const uint16_t* a_bf16,
    const DsNvfp4ExpertPtrs* host_experts,
    const int32_t* host_moe_indices,
    const float* host_moe_weights,
    float* sub_out_f32,
    uint16_t* dst_add_bf16,
    int m,
    int topk,
    int n_loaded_experts,
    int hidden_dim,
    int inter_dim,
    float swiglu_limit,
    ds_stream_t main_stream);
int ds_cublaslt_grouped_wo_a_mxfp8(
    const uint16_t* o_bf16,
    const uint8_t* wo_a_fp8,
    const uint8_t* wo_a_scale_swizzled,
    uint16_t* out_bf16,
    int m,
    int o_groups,
    int o_lora_rank,
    int group_in_dim,
    ds_stream_t stream);

int ds_argmax_f32(
    const float* logits, // [M, vocab]
    uint32_t* out_ids,   // [M]
    int m,
    int vocab,
    ds_stream_t stream);

int ds_sample_top_p_f32(
    const float* logits, // [M, vocab]
    const float* temps,  // [M]
    const float* top_ps, // [M]
    const float* rng_u,  // [M] uniform in [0, 1)
    uint32_t* out_ids,   // [M]
    int m,
    int vocab,
    ds_stream_t stream);

int ds_dspark_markov_add_sample_save_meta_f32(
    float* logits_row,           // [vocab] updated in-place with Markov bigram
    const uint16_t* m_embed,     // [vocab, rank] BF16
    const uint16_t* m_head,      // [vocab, rank] BF16
    const uint32_t* prev_tok_ptr,// [1]
    const float* temp_ptr,       // [1]
    const float* top_p_ptr,      // [1]
    const float* rng_u_ptr,      // [1]
    uint32_t* out_tok_ptr,       // [1]
    int vocab,
    int rank,
    int save_meta_slot,          // >= 0 saves DsDistMeta to g_mb_ws->meta[save_meta_slot]
    ds_stream_t stream);

int ds_dspark_markov_add_sample_save_meta_batch_f32(
    float* logits_base,          // [n_streams, row_stride] updated in-place with Markov bigram
    const uint16_t* m_embed,     // [vocab, rank] BF16
    const uint16_t* m_head,      // [vocab, rank] BF16
    const uint32_t* prev_toks,   // [n_streams * tok_stride]
    const float* temps,          // [n_streams]
    const float* top_ps,         // [n_streams]
    const float* rng_u,          // [n_streams * rng_stride]
    uint32_t* out_toks,          // [n_streams * tok_stride]
    int n_streams,
    int row_stride,
    int tok_stride,
    int rng_stride,
    int vocab,
    int rank,
    int save_meta_base,          // >= 0 saves stream s to g_mb_ws->meta[save_meta_base + s * save_meta_stride]
    int save_meta_stride,
    ds_stream_t stream);

int ds_dspark_markov_add_sample_f32(
    float* logits_row,           // [vocab] updated in-place with Markov bigram
    const uint16_t* m_embed,     // [vocab, rank] BF16
    const uint16_t* m_head,      // [vocab, rank] BF16
    const uint32_t* prev_tok_ptr,// [1]
    const float* temp_ptr,       // [1]
    const float* top_p_ptr,      // [1]
    const float* rng_u_ptr,      // [1]
    uint32_t* out_tok_ptr,       // [1]
    int vocab,
    int rank,
    ds_stream_t stream);

int ds_dspark_reject_sample_k_f32(
    const float* target_logits,  // [k_drafts + 1, vocab]
    const float* draft_logits,   // [k_drafts, vocab]
    const uint32_t* draft_ids,   // [k_drafts]
    const float* params,         // [8]: temp, top_p, u_acc[0..5], u_tail
    uint32_t* out_tokens,        // [k_drafts + 1]
    uint32_t* out_count,         // [1] in 1..=(k_drafts + 1)
    int k_drafts,                // 1..=5
    int vocab,
    ds_stream_t stream);

int ds_dspark_stash_draft_meta(
    int dst_base,
    int k_drafts,
    ds_stream_t stream);

int ds_dspark_reject_sample_k_reuse_f32(
    const float* target_logits,  // [k_drafts + 1, vocab]
    const float* draft_logits,   // [k_drafts, vocab]
    const uint32_t* draft_ids,   // [k_drafts]
    const float* params,         // [8]: temp, top_p, u_acc[0..5], u_tail
    uint32_t* out_tokens,        // [k_drafts + 1]
    uint32_t* out_count,         // [1] in 1..=(k_drafts + 1)
    int k_drafts,                // 1..=5
    int draft_meta_base,         // slot base in g_mb_ws->meta[12..31]
    int vocab,
    ds_stream_t stream);

int ds_apply_logit_mask_f32(
    float* logits,
    const uint32_t* mask_bits,
    int m,
    int vocab,
    ds_stream_t stream);

int ds_dspark_reject_sample_f32(
    const float* target_logits,  // [6, vocab]
    const float* draft_logits,   // [5, vocab]
    const uint32_t* draft_ids,   // [5]
    const float* params,         // [8]: temp, top_p, u_acc[0..5], u_tail
    uint32_t* out_tokens,        // [6]
    uint32_t* out_count,         // [1] in 1..=6
    int vocab,
    ds_stream_t stream);

int ds_dspark_reject_sample_b6_reuse_f32(
    const float* target_logits,  // [6, vocab]
    const float* draft_logits,   // [5, vocab]
    const uint32_t* draft_ids,   // [5]
    const float* params,         // [8]: temp, top_p, u_acc[0..5], u_tail
    uint32_t* out_tokens,        // [6]
    uint32_t* out_count,         // [1] in 1..=6
    int vocab,
    ds_stream_t stream);

int ds_cublaslt_bf16_gemm_bf16(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    uint16_t* c_bf16,
    int m,
    int n,
    int k,
    ds_stream_t stream);

int ds_vision_add_bias_bf16(uint16_t* x, const uint16_t* bias, int n, int d, ds_stream_t stream);
int ds_vision_add_residual_bf16(uint16_t* dst, const uint16_t* src, int total, ds_stream_t stream);
int ds_vision_rmsnorm_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out, int n, int d, float eps, ds_stream_t stream);
int ds_vision_rope_2d_split_qkv_bf16(
    const uint16_t* qkv, uint16_t* q_out, uint16_t* k_out, uint16_t* v_out,
    int n_h, int n_w, int n_heads, int head_dim, float theta, ds_stream_t stream);
int ds_vision_sdpa_bidirectional_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
    int n, int n_heads, float scale, ds_stream_t stream);
int ds_vision_swiglu_bf16(const uint16_t* inp, uint16_t* out, int n, int inter, ds_stream_t stream);
int ds_vision_gelu_bf16(uint16_t* x, int total, ds_stream_t stream);
int ds_vision_unfold_3x3_bf16(const uint16_t* x, uint16_t* out, int n_h, int n_w, int d, int r, ds_stream_t stream);
int ds_vision_inject_hc_bf16(
    uint16_t* h_hc, const uint16_t* aligner, const uint16_t* img_start, const uint16_t* img_end,
    const uint16_t* img_nl, const uint8_t* types, const int32_t* img_idxs,
    int chunk_offset, int span_len, int d, int hc_mult, ds_stream_t stream);

int ds_dspark_confidence_hc_f32(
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
    ds_stream_t stream);

int ds_dspark_confidence_hc_batch_f32(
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
    ds_stream_t stream);

// Certified-exact SM103 progressive Q8_0 coarse + exact BF16 refine LM head readout.
int ds_progressive_lm_head_pack_bf16(
    const uint16_t* w_bf16,      // [vocab, hidden] native BF16 weights (untouched)
    uint8_t* w_q8,               // [vocab, hidden] biased u8 (s8 + 128) coarse codes
    uint16_t* w_scale,           // [vocab, hidden / 32] FP16 per-32-group scales
    float* w_row_rad,            // [vocab] certified Cauchy-Schwarz L2 residual norm
    int vocab,
    int hidden,
    ds_stream_t stream);

int ds_progressive_lm_head_select_bf16(
    const uint16_t* x_bf16,      // [m, hidden] BF16 post-norm activations (m in 1..=8)
    const uint16_t* w_bf16,      // [vocab, hidden] native BF16 weights
    const uint8_t* w_q8,         // [vocab, hidden] biased u8 coarse weights
    const uint16_t* w_scale,     // [vocab, hidden / 32] FP16 group scales
    const float* w_row_rad,      // [vocab] certified L2 residual norms
    float* ws_x_norm,            // [m] workspace: activation L2 norms
    float* ws_x_scale,           // [m] workspace: unused (reserved, kept for ABI stability)
    uint32_t* ws_floor_key,      // [m] workspace: ordered-float certified floor keys
    float* ws_ub,                // [m, vocab] workspace: per-vocab certified upper bounds
    uint32_t* ws_cand_ids,       // [m, max_cands] workspace: surviving vocab IDs
    uint32_t* ws_cand_count,     // [m] workspace: surviving count per row
    uint32_t* out_tokens,        // [m] exact argmax or exact Gumbel-max token IDs
    float* out_logits,           // [m] exact BF16 dot-product logit of out_tokens[m] (nullable)
    int m,
    int vocab,
    int hidden,
    int max_cands,
    float temperature,
    uint64_t rng_seed,
    ds_stream_t stream);

// Certified-exact SM103 Blackwell tcgen05 Tensor-Core MXFP8 coarse + exact BF16 refine LM head.
int ds_progressive_lm_head_pack_mxfp8_bf16(
    const uint16_t* w_bf16,      // [vocab, hidden] native BF16 weights (untouched)
    uint8_t* w_mxfp8,            // [vocab, hidden] FP8-E4M3FN coarse weights
    uint8_t* w_scale_swizzled,   // [pad_vocab * pad_k] Blackwell 128x4 swizzled UE8M0 scales
    float* w_row_meta,           // [vocab * 2] interleaved (||w - w_hat||_2, ||w_hat||_2)
    int vocab,
    int hidden,
    ds_stream_t stream);

int ds_progressive_lm_head_select_mxfp8_bf16(
    const uint16_t* x_bf16,      // [m, hidden] BF16 post-norm activations (m in 1..=16)
    const uint16_t* w_bf16,      // [vocab, hidden] native BF16 weights
    const uint8_t* w_mxfp8,      // [vocab, hidden] FP8-E4M3FN coarse weights
    const uint8_t* w_scale_swizzled, // [pad_vocab * pad_k] swizzled UE8M0 scales
    const float* w_row_meta,     // [vocab * 2] interleaved (||w - w_hat||_2, ||w_hat||_2)
    float* ws_x_norm,            // [m] workspace: exact activation L2 norms
    float* ws_x_err,             // [m] workspace: exact activation MXFP8 quantization error L2 norms
    uint32_t* ws_floor_key,      // [m] workspace: ordered-float certified floor keys
    uint16_t* ws_coarse_bf16,    // [m, vocab] workspace: cuBLASLt MXFP8 coarse BF16 logits
    uint32_t* ws_cand_ids,       // [m, max_cands] workspace: surviving vocab IDs
    uint32_t* ws_cand_count,     // [m] workspace: surviving count per row
    uint32_t* out_tokens,        // [m] exact argmax or exact Gumbel-max token IDs
    float* out_logits,           // [m] exact BF16 dot-product logit of out_tokens[m] (nullable)
    int m,
    int vocab,
    int hidden,
    int max_cands,
    float temperature,
    uint64_t rng_seed,
    ds_stream_t stream);

#ifdef __cplusplus
}
#endif
