//! Native CUDA 13.2 SM103 (`sm_103a`) runtime, GB300 ATS device guard,
//! NVLink-C2C UVA pinned arena (`std::alloc::Allocator`), and DeepSeek-V4.1 kernel wrappers.

use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

use anyhow::{Result, bail};
use ds_arena::BumpArena;

/// `DeepInfer` `V41_FORMAT` SWA window KV byte width per token (`512` FP8 E4M3FN + `16` UE8M0 scales).
pub const WIN_KV_BYTES: usize = 528;
/// `DeepInfer` `V41_FP4_FORMAT` compressed main KV byte width per token (`512` FP4 E2M1 + `32` E4M3FN scales).
pub const COMP_KV_BYTES: usize = 288;
/// `DeepInfer` `FP4_INDEX_KV_FORMAT` indexer K byte width per token (`128` FP4 E2M1 + `4` UE8M0 scales).
pub const INDEX_K_BYTES: usize = 68;

/// Raw CUDA/SM103 FFI surfase used by the safe wrappers below.
///
/// Every pointer here is a device (HBM or ATS-coherent Grace UVA) address handed to a kernel in
/// `csrc/`; the types carry no lifetimes, so keeping an allocation alive is the job of the safe
/// wrappers (`DeviceBuf`, `UvaPinnedBuf`, `UvaAtsBuf`) and never of this module.
pub mod ffi {
    use std::ffi::c_void;

    /// Opaque CUDA stream handle (`ds_stream_t`).
    pub type DsStream = *mut c_void;
    /// Opaque CUDA event handle (`ds_event_t`), used for cross-stream fences and stage handoffs.
    pub type DsEvent = *mut c_void;
    /// Opaque captured-graph exec handle (`ds_graph_exec_t`) replayed once per step.
    pub type DsGraphExec = *mut c_void;

    /// Device-side MXFP4 descriptors of one routed expert (W1/W3/W2 planes plus their block scales).
    ///
    /// The struct is the exact `DsMxfp4ExpertPtrs` layout the kernels read, which is why the
    /// residency patcher can flips a single `is_hbm` word and move an expert between HBM and Grace.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsMxfp4ExpertPtrs {
        /// Stacked W1 (up) plane, MXFP4 E2M1, `[inter_dim, hidden_dim / 2]` bytes.
        pub w1: *const u8,
        /// E8M0 block-32 scales of the W1 plane.
        pub w1_scale: *const u8,
        /// W2 (down) plane, MXFP4 E2M1, `[hidden_dim, inter_dim / 2]` bytes.
        pub w2: *const u8,
        /// E8M0 block-32 scales of the W2 plane.
        pub w2_scale: *const u8,
        /// Stacked W3 (gate) plane, MXFP4 E2M1, `[inter_dim, hidden_dim / 2]` bytes.
        pub w3: *const u8,
        /// E8M0 block-32 scales of the W3 plane.
        pub w3_scale: *const u8,
        /// Non-zero while the expert sits in HBM, zero while it sits in Grace UVA.
        pub is_hbm: i32,
    }

    // SAFETY: a plain `#[repr(C)]` value holding only device addresses and one residency flag; the
    // buffers it points at are owned by the expert registry, which outlives every copy of this
    // descriptor, and the residency patcher rewrites one descriptor per expert at a time.
    unsafe impl Send for DsMxfp4ExpertPtrs {}
    // SAFETY: shared reference only exposes the read-only pointer words; patching mutates the
    // device-side copy through the kernel, never through `&self`.
    unsafe impl Sync for DsMxfp4ExpertPtrs {}

    /// One pointer-table patching command: `dst` must hold `val` after the patch kernel ran.
    ///
    /// Patching instead of copying is what allows an expert to trade HBM and Grace residency
    /// between two steps of the same request.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsExpertPtrPatch {
        /// Device address of the `DsMxfp4ExpertPtrs` slot to overwrite.
        pub dst: *mut DsMxfp4ExpertPtrs,
        /// Descriptor the slot must hold once the patch kernel completed.
        pub val: DsMxfp4ExpertPtrs,
    }

    // SAFETY: `dst` targets the expert pointer table living in HBM for the whole model lifetime, and
    // the patch list is built by the engine step that owns it, so no second writer exists.
    unsafe impl Send for DsExpertPtrPatch {}
    // SAFETY: the patch kernel writes `dst` on the GPU under the step's stream ordering; host-side
    // sharing only ever reads the descriptor words.
    unsafe impl Sync for DsExpertPtrPatch {}

    /// One HBM-residency mask patch: the 6-word group covering all 384 routed experts of a layer.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsMaskPatch {
        /// Device address of the 6-word mask group to overwrite.
        pub dst: *mut u64,
        /// Mask words that replace the group, one bit per expert of the layer.
        pub bits: [u64; 6],
    }

    // SAFETY: the mask group is a long-lived HBM buffer owned by the layer it describes, and the
    // patch list is consumed by exactly one kernel launch built from the same step.
    unsafe impl Send for DsMaskPatch {}
    // SAFETY: writes reach the mask only through the patch kernel under stream ordering; `&self`
    // access reads the mask words without mutating them.
    unsafe impl Sync for DsMaskPatch {}

    /// Host-side NVFP4 descriptor of one routed expert, read by the cuBLASLt `MoE` forward.
    ///
    /// cuBLASLt takes the descriptor array through a host pointer, so these values must stay pinned
    /// for as long as the group GEMM runs.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DsNvfp4ExpertPtrs {
        /// Stacked `[2 * inter_dim, hidden_dim / 2]` FP4 W1+W3 plane.
        pub w13: *const u8,
        /// Blackwell 128x4-swizzled UE4M3 scales of the W13 plane.
        pub w13_scale_ue4m3: *const u8,
        /// `[hidden_dim, inter_dim / 2]` FP4 W2 (down) plane.
        pub w2: *const u8,
        /// 128x4-swizzled UE4M3 scales of the W2 plane.
        pub w2_scale_ue4m3: *const u8,
        /// Non-zero while the expert sits in HBM, zero while it sits in Grace UVA.
        pub is_hbm: i32,
    }

    // SAFETY: the descriptors are built into the step arena from the expert registry, which owns
    // every plane they point at for the model lifetime; only the owning step mutates the array.
    unsafe impl Send for DsNvfp4ExpertPtrs {}
    // SAFETY: cuBLASLt reads the descriptor array while the step stream orders it after the build,
    // and shared references never write the descriptor words.
    unsafe impl Sync for DsNvfp4ExpertPtrs {}

    unsafe extern "C" {
        /// Patches the device expert-pointer table and HBM mask bits, so hot and cold experts can trade residency between steps without copying weights.
        pub fn ds_patch_expert_tables(
            ptr_patches: *const DsExpertPtrPatch,
            n_ptr: i32,
            mask_patches: *const DsMaskPatch,
            n_mask: i32,
            stream: DsStream,
        ) -> i32;
        /// Claims the fixed GB300 ATS device, reports its free/total HBM, and must be the first CUDA call of the process.
        pub fn ds_cuda_init_gb300(
            out_device_id: *mut i32,
            out_free_bytes: *mut usize,
            out_total_bytes: *mut usize,
        ) -> i32;
        /// Reads the live free/total HBM of the already-claimed device.
        pub fn ds_cuda_mem_info(out_free_bytes: *mut usize, out_total_bytes: *mut usize) -> i32;
        /// Allocates `bytes` of HBM, returning a device pointer in `ptr`.
        pub fn ds_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        /// Releases an HBM allocation obtained from `ds_cuda_malloc`.
        pub fn ds_cuda_free(ptr: *mut c_void) -> i32;
        /// Allocates ATS-coherent Grace (UVA) memory that the GB300 reads directly over NVLink-C2C.
        pub fn ds_cuda_malloc_uva_pinned(ptr: *mut *mut c_void, bytes: usize) -> i32;
        /// Releases an ATS-coherent Grace allocation obtained from `ds_cuda_malloc_uva_pinned`.
        pub fn ds_cuda_free_uva_pinned(ptr: *mut c_void) -> i32;
        /// Registers an OS-allocated page-aligned Grace NUMA Node 0 mapping for DMA + GPU UVA access.
        pub fn ds_cuda_host_register_mapped(ptr: *mut c_void, bytes: usize) -> i32;
        /// Unregisters a mapping registered with `ds_cuda_host_register_mapped`.
        pub fn ds_cuda_host_unregister(ptr: *mut c_void) -> i32;
        /// Queues a host-to-device copy on `stream` (asynchronous when the source is not cached-pinned).
        pub fn ds_cuda_memcpy_h2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Queues a deviced-to-host copy on `stream`; the host side must be synced or pinned before it is read.
        pub fn ds_cuda_memcpy_d2h(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Queues a deviced-to-device copy on `stream`.
        pub fn ds_cuda_memcpy_d2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Queues a copy on the default stream, bypassing any capture-visible ordering of the given stream.
        pub fn ds_cuda_memcpy_default(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Fills `bytes` of device memory with the repeated byte `val` on `stream`.
        pub fn ds_cuda_memset_async(
            dst: *mut c_void,
            val: i32,
            bytes: usize,
            stream: DsStream,
        ) -> i32;
        /// Zeroes `touch_elems` BF16 elements at the start of each of `n_slots` slots spaced `slot_stride` bytes apart.
        pub fn ds_zero_u16_strided(
            base: *mut u16,
            slot_stride: usize,
            touch_elems: usize,
            n_slots: i32,
            stream: DsStream,
        ) -> i32;
        /// Creates a non-blocking stream whose launches do not implicitly serialize with the legacy default stream.
        pub fn ds_cuda_stream_create(out_stream: *mut DsStream) -> i32;
        /// Creates a stream with an explicit scheduling priority (higher `high_priority` wins HBM bandwidth contention).
        pub fn ds_cuda_stream_create_priority(out_stream: *mut DsStream, high_priority: i32) -> i32;
        /// Destroys a stream; the caller must have synced it and finished every graph that captured it.
        pub fn ds_cuda_stream_destroy(stream: DsStream) -> i32;
        /// Blockes until every operation queued on `stream` has completed.
        pub fn ds_cuda_stream_sync(stream: DsStream) -> i32;
        /// Reports whether `stream` is idle, without blocking (0 == idle, 600 == pending work).
        pub fn ds_cuda_stream_query(stream: DsStream) -> i32;
        /// Blockes until every stream of the device is idle; used at reuest boundaries and shutdown.
        pub fn ds_cuda_device_sync() -> i32;
        /// Spin-waits on a Grace-UVA `u32` flag until it equels `expected`, keeps the flag volatile, and is how the CPU waits for a GPU-written stage handoff.
        pub fn ds_wait_uva_flag_u32(
            flag_ptr: *const u32,
            expected_ptr: *const u32,
            stream: DsStream,
        ) -> i32;
        /// Returns the thread-local CUDA error string of the last failed call (valid until the next CUDA call).
        pub fn ds_cuda_last_error_str() -> *const libc::c_char;
        /// Creates a lightweight event usable for cross-stream fences and stage done signals.
        pub fn ds_cuda_event_create(out_ev: *mut DsEvent) -> i32;
        /// Creates a timing-enabled CUDA event for GPU-side elapsed time measurements.
        pub fn ds_cuda_event_create_timed(out_ev: *mut DsEvent) -> i32;
        /// Destroys an event after every stream that waits on it has been synced.
        pub fn ds_cuda_event_destroy(ev: DsEvent) -> i32;
        /// Stamps an event with the current position of `stream` so other streams can wait on that point.
        pub fn ds_cuda_event_record(ev: DsEvent, stream: DsStream) -> i32;
        /// Reports whether an event has fired, without blocking.
        pub fn ds_cuda_event_query(ev: DsEvent) -> i32;
        /// Blockes the host until the event has fired.
        pub fn ds_cuda_event_sync(ev: DsEvent) -> i32;
        /// Returns elapsed GPU time in milliseconds between two timing-enabled events.
        pub fn ds_cuda_event_elapsed_ms(start: DsEvent, stop: DsEvent, out_ms: *mut f32) -> i32;
        /// Folks `stream` behind an event, fusing GPU-side ordering without a host sync.
        pub fn ds_cuda_stream_wait_event(stream: DsStream, ev: DsEvent) -> i32;
        /// Starts capturing every launch queued on `stream` into a CUDA graph (whole-step replay drops launch overhead).
        pub fn ds_cuda_graph_begin_capture(stream: DsStream) -> i32;
        /// Closes the capture on `stream` and returns the instantiated graph exec handle.
        pub fn ds_cuda_graph_end_capture(stream: DsStream, out_exec: *mut DsGraphExec) -> i32;
        /// Replays a captured graph on `stream` in one host call.
        pub fn ds_cuda_graph_launch(exec: DsGraphExec, stream: DsStream) -> i32;
        /// Releases a captured graph exec; the caller must own no reference to it afterwards.
        pub fn ds_cuda_graph_destroy(exec: DsGraphExec) -> i32;
        /// Fuses the `hc_pre` mix with `RMSNorm` and hands the normalized BF16 activations to the `MoE` stage in one pass (two fewer launches and round-trips per layer).
        pub fn ds_hc_pre_rmsnorm_bf16_and_moe_f16(
            x_hc: *const u16,
            pre_mix: *const f32,
            weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Same fused `hc_pre` + `RMSNorm`, emitting the MXFP8 block-scaled variant consumed by the Tensor Core `MoE` path.
        pub fn ds_hc_pre_rmsnorm_mxfp8_bf16(
            x_hc: *const u16,
            pre_mix: *const f32,
            weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Fused `hc_pre` + `RMSNorm` keeping plain BF16 activations for the shared-expert path.
        pub fn ds_hc_pre_rmsnorm_bf16(
            x_hc: *const u16,
            pre_mix: *const f32,
            weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;

        /// Gaderes the embedding row of every token id and expands it across the four hyper-conection slots.
        pub fn ds_embed_expand_hc_bf16(
            token_ids: *const u32,
            embed_weight: *const u16,
            out_hc: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// `RMSNorms` `[n_rows, dim]` BF16 rows against `weight` with `eps` (accumulates in FP32, maches the reference norm).
        pub fn ds_rmsnorm_bf16(
            x: *const u16,
            weight: *const u16,
            y: *mut u16,
            n_rows: i32,
            dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// `RMSNorms` strided BF16 rows, so a projection output can be normalized without a packing copy.
        pub fn ds_rmsnorm_strided_bf16(
            x: *const u16,
            in_stride: i32,
            weight: *const u16,
            y: *mut u16,
            n_rows: i32,
            dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Derives the pre/post/comb hyper-conection mixes from `hc_fn`/`hc_scale`/`hc_base` through the `sinkhorn_iters` Newton iterations.
        pub fn ds_hc_mixes_sinkhorn_bf16(
            x_hc: *const u16,
            hc_fn: *const f32,
            hc_scale: *const f32,
            hc_base: *const f32,
            out_pre: *mut f32,
            out_post: *mut f32,
            out_comb: *mut f32,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            sinkhorn_iters: i32,
            norm_eps: f32,
            hc_eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Aplies the pre hyper-conection mix only, for layers whose norm runs inside a later fused kernel.
        pub fn ds_hc_pre_bf16(
            x_hc: *const u16,
            pre_mix: *const f32,
            out: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Aplies the post mix on the BF32 partial sum and adds the residual back into BF16 `out_hc`, keeping the FP32 sum for the next fusion.
        pub fn ds_hc_post_add_f32_bf16(
            sub_out: *const u16,
            sub_out_f32: *mut f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Aplies the post/comb mixes and residual add, writing the next hyper-conection input.
        pub fn ds_hc_post_bf16(
            sub_out: *const u16,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Aplies the post mix, sums the `topk` `MoE` partials and adds the residual, folding the `MoE` reduce into the post step.
        pub fn ds_hc_post_add_moe_partials_bf16(
            sub_out: *const u16,
            moe_w2_partial_f32: *const f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            topk: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Widens BF16 elements into FP32 for a kernel that needs the unrounded activation.
        pub fn ds_bf16_to_f32(
            src_bf16: *const u16,
            dst_f32: *mut f32,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Same post/mix/reduce fusion for `[n_tokens, topk]` batched `MoE` partials.
        pub fn ds_hc_post_add_moe_partials_batch_bf16(
            sub_out: *const u16,
            moe_w2_partial_f32: *const f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            n_tokens: i32,
            topk: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// The 5120-dim fusion: post mix + `MoE` partial reduce + residual + next-layer pre mix + `RMSNorm` in one launch (removes the layer's tail round-trip).
        pub fn ds_hc_post_pre_rmsnorm_5120_bf16(
            sub_out: *const u16,
            sub_out_f32: *mut f32,
            residual: *const u16,
            post_mix: *const f32,
            comb_mix: *const f32,
            out_hc: *mut u16,
            next_pre_mix: *const f32,
            norm_weight: *const u16,
            out_norm: *mut u16,
            n_tokens: i32,
            add_mode: i32,
            topk_partials: i32,
            out_extra: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Aplies the Engram gate (`kv_proj` against q/k weights) in place on the hyper-conection activations.
        pub fn ds_engram_gate_bf16(
            x_hc: *mut u16,
            kv_proj: *const u16,
            q_weight: *const u16,
            k_weight: *const u16,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Aplies rotational position embedding in place, optionally inverse, over `[n_tokens, n_heads, head_dim]` BF16.
        pub fn ds_rope_bf16(
            x: *mut u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            n_tokens: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            inverse: i32,
            stream: DsStream,
        ) -> i32;
        /// KV-norms strided projections, applies `RoPE` and writes the result into the persistent window ring at slot 0.
        pub fn ds_kv_norm_rope_write_strided_bf16(
            src_kv: *const u16,
            in_stride: i32,
            kv_norm_w: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            dst_kv_cur: *mut u16,
            window_kv_slot0: *mut u16,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Same KV norm + `RoPE`, scatering each token into its own `seq_slots` window ring for continuous batching.
        pub fn ds_kv_norm_rope_scatter_strided_bf16(
            src_kv: *const u16,
            in_stride: i32,
            kv_norm_w: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            window_kv_layer: *mut u16,
            window_size: i32,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// `DeepInfer` `V41_FORMAT` MXFP8 (`528` B/tok) KV norm + `RoPE` writer into current buffer and optional slot 0.
        pub fn ds_kv_norm_rope_write_strided_mxfp8(
            src_kv: *const u16,
            in_stride: i32,
            kv_norm_w: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            dst_kv_cur: *mut u8,
            window_kv_slot0: *mut u8,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// `DeepInfer` `V41_FP4_FORMAT` (`288` B/tok) KV norm + `RoPE` writer (used by `DSpark` `self_kv`).
        pub fn ds_kv_norm_rope_write_strided_fp4(
            src_kv: *const u16,
            in_stride: i32,
            kv_norm_w: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            dst_kv_cur: *mut u8,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// `DeepInfer` `V41_FORMAT` MXFP8 (`528` B/tok) KV norm + `RoPE` scatter into per-sequence window rings.
        pub fn ds_kv_norm_rope_scatter_strided_mxfp8(
            src_kv: *const u16,
            in_stride: i32,
            kv_norm_w: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            window_kv_layer: *mut u8,
            window_size: i32,
            n_tokens: i32,
            head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Compresses the KV pair by `compress_ratio`, pool-norms it and emits the BF16 compressed MLA latent.
        pub fn ds_compressor_pool_norm_bf16(
            comp_kv_f32: *const f32,
            comp_sc_f32: *const f32,
            norm_w: *const u16,
            kv_state_f32: *mut f32,
            sc_state_f32: *mut f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            out_latent_bf16: *mut u16,
            n_tokens: i32,
            head_dim: i32,
            compress_ratio: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Indexer tail: normes the index key, applies `RoPE` and apends both the `index_k_cache` and `compress_kv_cache` slots.
        pub fn ds_indexer_append_k_and_rope_latent_bf16(
            idx_k_raw_f32: *const f32,
            idx_k_norm_w: *const u16,
            comp_latent: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            index_k_cache: *mut u16,
            compress_kv_cache: *mut u16,
            max_comp_len: i32,
            n_tokens: i32,
            compress_ratio: i32,
            head_dim: i32,
            index_head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// `DeepInfer` FP4 KV appender: writes `index_k` as per-32 MXFP4 (`68` B/tok) and `compress_kv` as per-16 FP4-E4M3 (`288` B/tok).
        pub fn ds_indexer_append_k_and_rope_latent_fp4(
            idx_k_raw_f32: *const f32,
            idx_k_norm_w: *const u16,
            comp_latent: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            index_k_cache: *mut u8,
            compress_kv_cache: *mut u8,
            max_comp_len: i32,
            n_tokens: i32,
            compress_ratio: i32,
            head_dim: i32,
            index_head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Paged `DeepInfer` FP4 KV appender: writes `index_k` (`68` B/tok) and `compress_kv` (`288` B/tok) via `[max_batch, max_pages]` page table (`256` entries/page).
        pub fn ds_indexer_append_k_and_rope_latent_fp4_paged(
            idx_k_raw_f32: *const f32,
            idx_k_norm_w: *const u16,
            comp_latent: *const u16,
            cos_sin: *const f32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            index_k_pool: *mut u8,
            compress_kv_pool: *mut u8,
            page_table: *const i32,
            max_pages: i32,
            max_comp_len: i32,
            n_tokens: i32,
            compress_ratio: i32,
            head_dim: i32,
            index_head_dim: i32,
            rope_dim: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Fills the per-token top-k index list with the sliding-window positions only.
        pub fn ds_build_window_topk_idxs(
            pos_ids: *const i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            stream: DsStream,
        ) -> i32;
        /// Same sliding-window top-k build for a ring of `ring_cap` slots, wrapping the indexes.
        pub fn ds_build_window_topk_idxs_ring(
            pos_ids: *const i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            stream: DsStream,
        ) -> i32;
        /// Masks sliding-window slots `< min_win_pos` to `-1` for SWA bounded replay.
        pub fn ds_mask_window_topk_before_pos(
            pos_ids: *const i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            row_stride: i32,
            window_size: i32,
            min_win_pos: i32,
            stream: DsStream,
        ) -> i32;
        /// Scores the index keys against the query over the ring and selects the `index_topk` compressed latents.
        pub fn ds_indexer_score_topk_ring_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Two-level indexer with explicit strides: scores 8-position candidate blocks (or consumes
        /// the layer-20 selection) and maps top-k back to compressed slots, for batched scratch.
        pub fn ds_indexer_score_topk_candidates_ring_strided_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            score_stride: i32,
            max_cand_blocks: i32,
            cand_block_stride: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Same two-level scored candidate selection for contiguous (unstrided) scratch.
        pub fn ds_indexer_score_topk_candidates_ring_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            max_cand_blocks: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Two-level strided Lightning Indexer scoring over `DeepInfer` per-32 MXFP4 `index_k` (`68` B/tok).
        pub fn ds_indexer_score_topk_candidates_ring_strided_fp4(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u8,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            score_stride: i32,
            max_cand_blocks: i32,
            cand_block_stride: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Two-level contiguous Lightning Indexer scoring over `DeepInfer` per-32 MXFP4 `index_k` (`68` B/tok).
        pub fn ds_indexer_score_topk_candidates_ring_fp4(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u8,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            max_cand_blocks: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Paged two-level strided Lightning Indexer scoring over MXFP4 `index_k` (`256` entries/page).
        pub fn ds_indexer_score_topk_candidates_ring_strided_fp4_paged(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_pool: *const u8,
            page_table: *const i32,
            max_pages: i32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            score_stride: i32,
            max_cand_blocks: i32,
            cand_block_stride: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Paged two-level contiguous Lightning Indexer scoring over MXFP4 `index_k` (`256` entries/page).
        pub fn ds_indexer_score_topk_candidates_ring_fp4_paged(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_pool: *const u8,
            page_table: *const i32,
            max_pages: i32,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            cand_block_scores: *mut f32,
            cand_blocks: *mut i32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            ring_cap: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            max_cand_blocks: i32,
            cand_topk_blocks: i32,
            cand_block_size: i32,
            cand_mode: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Averages the hyper-conection slots of `target_slot` back into a plain hidden-state matrix (used before the head and by `DSpark`).
        pub fn ds_extract_hc_mean_bf16(
            x_hc: *const u16,
            out_main_hidden: *mut u16,
            target_slot: i32,
            n_targets: i32,
            n_tokens: i32,
            dim: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
        /// Builds the `DSpark` draft attention index list from `start_pos` over the window and ring.
        pub fn ds_build_dspark_topk_idxs(
            start_pos_ptr: *const i32,
            topk_idxs: *mut i32,
            window_size: i32,
            ring_cap: i32,
            block_size: i32,
            stream: DsStream,
        ) -> i32;
        /// Builds isolated per-stream `DSpark` draft attention index lists for `n_streams` concurrent streams.
        pub fn ds_build_dspark_topk_idxs_batch(
            start_pos_ptr: *const i32,
            topk_idxs: *mut i32,
            window_size: i32,
            ring_cap: i32,
            block_size: i32,
            n_streams: i32,
            stream: DsStream,
        ) -> i32;
        /// Adds the Markov bigram to a logits row in place and takes the argmax into `out_tok_ptr`.
        pub fn ds_dspark_markov_add_argmax_f32(
            logits_row: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_tok_ptr: *const u32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Batched multi-stream Markov bigram add + fused argmax across `n_streams` strided rows.
        pub fn ds_dspark_markov_add_argmax_batch_f32(
            logits_base: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_toks: *const u32,
            out_toks: *mut u32,
            n_streams: i32,
            row_stride: i32,
            tok_stride: i32,
            vocab: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Same Markov add + argmax against the pruned (rank-reduced) bigram, which reads `m_head_norm` instead of the full head.
        pub fn ds_dspark_markov_pruned_argmax_f32(
            logits_row: *const f32,
            m_embed: *const u16,
            m_head: *const u16,
            m_head_norm: *const f32,
            prev_tok_ptr: *const u32,
            base_v0_ptr: *const u32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Scores full-range index keys against the query and selects the top `index_topk` compressed slots (no candidate pre-filter).
        pub fn ds_indexer_score_topk_bf16(
            q_idx_bf16: *const u16,
            w_idx_f32: *const f32,
            index_k_cache: *const u16,
            pos_ids: *const i32,
            seq_slots: *const i32,
            score_scratch: *mut f32,
            topk_idxs: *mut i32,
            n_tokens: i32,
            window_size: i32,
            index_topk: i32,
            compress_ratio: i32,
            max_comp_len: i32,
            index_n_heads: i32,
            index_head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Fused `RMSNorm` + FP8 block-32 Tensor Core GEMM on strided input rows.
        pub fn ds_rmsnorm_fp8_block32_gemm_bf16_strided(
            a_bf16: *const u16,
            in_stride: i32,
            norm_w: *const u16,
            b_fp8: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// FP8 block-32 Tensor Core GEMM with a BF16 activation and output.
        pub fn ds_fp8_block32_gemm_bf16(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// MXFP4 (E2M1 + E8M0 block-32) Tensor Core GEMM with BF16 activation and output.
        pub fn ds_mxfp4_gemm_bf16(
            a_bf16: *const u16,
            b_fp4: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// BF16 gate/up projection pair accumulated into FP32 for the clamped `SwiGLU` reduction.
        pub fn ds_bf16_gate_coop_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// The 160-thread FP8 Q/KV projection lane, tuned for decode-sized M.
        pub fn ds_fp8_wqa_160t_bf16(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Plain BF16 GEMM with an FP32 accumulator and output (the decode fallback path).
        pub fn ds_bf16_gemm_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Grouped output-LoRA A projection in FP8, one group per attention output head block.
        pub fn ds_grouped_wo_a_fp8_bf16(
            o_bf16: *const u16,
            wo_a_fp8: *const u8,
            wo_a_scale: *const u8,
            out_bf16: *mut u16,
            m: i32,
            o_groups: i32,
            o_lora_rank: i32,
            group_in_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Sparse MLA attention with `RoPE` fused, reading MXFP8 KV and applying `attn_sink` plus the sliding/compressed top-k layout.
        pub fn ds_sparse_mla_attn_rope_mxfp8(
            q_bf16: *const u16,
            kv_bf16: *const u16,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Dual-source MLA attention (window ring + compressed KV) with `RoPE`, output in BF16.
        pub fn ds_sparse_mla_attn_rope_dual_bf16(
            q_bf16: *const u16,
            win_kv_base: *const u16,
            comp_kv_base: *const u16,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Same dual-source MLA attention reading MXFP8 KV for the Tensor Core path.
        pub fn ds_sparse_mla_attn_rope_dual_mxfp8(
            q_bf16: *const u16,
            win_kv_base: *const u16,
            comp_kv_base: *const u16,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Single-source Sparse MLA attention reading `DeepInfer` MXFP8 (`528` B/tok) KV into prequant MXFP8 output.
        pub fn ds_sparse_mla_attn_rope_qkv_mxfp8(
            q_bf16: *const u16,
            kv_mxfp8: *const u8,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Dual-source Sparse MLA attention reading `DeepInfer` MXFP8 window (`528` B/tok) + FP4-E4M3 main (`288` B/tok) KV into BF16 output.
        pub fn ds_sparse_mla_attn_rope_dual_qkv_bf16(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_base: *const u8,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Dual-source Sparse MLA attention reading `DeepInfer` MXFP8 window (`528` B/tok) + FP4-E4M3 main (`288` B/tok) KV into prequant MXFP8 output.
        pub fn ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_base: *const u8,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Bounded-replay variant of `ds_sparse_mla_attn_rope_dual_qkv_mxfp8` clamping SWA attention to `>= min_win_pos`.
        pub fn ds_sparse_mla_attn_rope_dual_qkv_bounded_mxfp8(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_base: *const u8,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            min_win_pos: i32,
            stream: DsStream,
        ) -> i32;
        /// Paged dual-source Sparse MLA attention reading MXFP8 window + paged FP4-E4M3 main KV into BF16 output.
        pub fn ds_sparse_mla_attn_rope_dual_qkv_bf16_paged(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_pool: *const u8,
            comp_page_table: *const i32,
            comp_max_pages: i32,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Paged dual-source Sparse MLA attention reading MXFP8 window + paged FP4-E4M3 main KV into prequant MXFP8 output.
        pub fn ds_sparse_mla_attn_rope_dual_qkv_mxfp8_paged(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_pool: *const u8,
            comp_page_table: *const i32,
            comp_max_pages: i32,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Paged bounded-replay variant of `ds_sparse_mla_attn_rope_dual_qkv_mxfp8_paged`.
        pub fn ds_sparse_mla_attn_rope_dual_qkv_bounded_mxfp8_paged(
            q_bf16: *const u16,
            win_kv_base: *const u8,
            comp_kv_pool: *const u8,
            comp_page_table: *const i32,
            comp_max_pages: i32,
            seq_slots: *const i32,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            o_groups: i32,
            window_size: i32,
            max_comp_len: i32,
            topk: i32,
            softmax_scale: f32,
            min_win_pos: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt group output-LoRA A projection over prequantized MXFP8 weights (no per-step requant).
        pub fn ds_cublaslt_grouped_wo_a_mxfp8_prequant(
            wo_a_fp8: *const u8,
            wo_a_scale_swizzled: *const u8,
            out_bf16: *mut u16,
            m: i32,
            o_groups: i32,
            o_lora_rank: i32,
            group_in_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Single-source sparse MLA attention with `RoPE` over a plain BF16 KV block.
        pub fn ds_sparse_mla_attn_rope_bf16(
            q_bf16: *const u16,
            kv_bf16: *const u16,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            cos_sin: *const f32,
            pos_ids: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            rope_dim: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Single-source sparse MLA attention without a fused `RoPE` pass.
        pub fn ds_sparse_mla_attn_bf16(
            q_bf16: *const u16,
            kv_bf16: *const u16,
            attn_sink: *const f32,
            topk_idxs: *const i32,
            o_bf16: *mut u16,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            topk: i32,
            softmax_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// `MoE` router: sigmoid gating with bias, top-k selection and `route_scale`, writing weights and expert indexes.
        pub fn ds_moe_gate_topk(
            logits_f32: *const f32,
            bias_f32: *const f32,
            out_weights: *mut f32,
            out_indices: *mut i32,
            m: i32,
            n_experts: i32,
            topk: i32,
            route_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// `MoE` router plus load grouping: also resolves which selected experts are HBM-resident and produces the `group_ws` work schedule.
        pub fn ds_moe_gate_topk_and_group(
            logits_f32: *const f32,
            bias_f32: *const f32,
            experts_ptr: *const c_void,
            hbm_mask: *const u64,
            uva_miss_out: *mut i32,
            out_weights: *mut f32,
            out_indices: *mut i32,
            group_ws: *mut i32,
            m: i32,
            n_experts: i32,
            n_loaded_experts: i32,
            topk: i32,
            route_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Megakernel: router + hyper-conection pre/post mixes for one layer in one launch.
        pub fn ds_ffn_router_hc_megakernel(
            h_norm_bf16: *const u16,
            gate_w_bf16: *const u16,
            gate_bias_f32: *const f32,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            uva_miss_out: *mut i32,
            used_mask_out: *mut u64,
            gate_logits_f32: *mut f32,
            moe_weights_f32: *mut f32,
            moe_indices_i32: *mut i32,
            group_ws: *mut i32,
            h_b_hc: *const u16,
            hc_fn: *const f32,
            hc_scale: *const f32,
            hc_base: *const f32,
            out_pre: *mut f32,
            out_post: *mut f32,
            out_comb: *mut f32,
            layer_id: i32,
            m: i32,
            route_scale: f32,
            norm_eps: f32,
            hc_eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Megakernel: the `DSpark` MTP layer router with its own layer id and route scale.
        pub fn ds_dspark_router_megakernel(
            h_norm_bf16: *const u16,
            gate_w_bf16: *const u16,
            gate_bias_f32: *const f32,
            experts: *const DsMxfp4ExpertPtrs,
            gate_logits_f32: *mut f32,
            moe_weights_f32: *mut f32,
            moe_indices_i32: *mut i32,
            group_ws: *mut i32,
            layer_id: i32,
            m: i32,
            route_scale: f32,
            stream: DsStream,
        ) -> i32;
        /// Derives the hyper-conection mixes by `layer_id` from the precomputed sinkhorn tables, skipping the Newton iterations.
        pub fn ds_hc_mixes_sinkhorn_fused_bf16(
            x_hc: *const u16,
            hc_fn: *const f32,
            hc_scale: *const f32,
            hc_base: *const f32,
            out_pre: *mut f32,
            out_post: *mut f32,
            out_comb: *mut f32,
            layer_id: i32,
            m: i32,
            norm_eps: f32,
            hc_eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Clamped `SwiGLU` over `[m, inter_dim]` with a per-row weight, the `MoE` activation epilogue.
        pub fn ds_swiglu_clamped_bf16(
            gate_bf16: *const u16,
            up_bf16: *const u16,
            row_weight: *const f32,
            out_bf16: *mut u16,
            m: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Fused FP8 W13 projection straight into the clamped `SwiGLU` activation for the shared-expert FFN.
        pub fn ds_fp8_w13_swiglu_bf16(
            a_bf16: *const u16,
            w1_fp8: *const u8,
            w1_scale: *const u8,
            w3_fp8: *const u8,
            w3_scale: *const u8,
            out_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Routed `MoE` stage 1: MXFP4 W13 Tensor Core GEMM plus clamped `SwiGLU`, writing the activation tiles of the selected experts.
        pub fn ds_moe_routed_w13_swiglu_mxfp4(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            out_act_bf16: *mut u16,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            inter_dim: i32,
            k: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Routed `MoE` stage 2: MXFP4 W2 GEMM acumulated with the router weights into the destination activations.
        pub fn ds_moe_routed_w2_reduce_mxfp4(
            act_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            dst_add_bf16: *mut u16,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Grouped decode-sized `MoE` forward (W13+SwiGLU+W2) over the `group_ws` schedule, acumulating into `dst_add_bf16`.
        pub fn ds_moe_grouped_mxfp4_forward(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            moe_indices: *const i32,
            moe_weights: *const f32,
            moe_act_bf16: *mut u16,
            sub_out_f32: *mut f32,
            moe_w2_partial_f32: *mut f32,
            group_ws: *mut i32,
            dst_add_bf16: *mut u16,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// General-M prefill `MoE` forward for all 384 experts: fused W13+SwiGLU+W2 Tensor Core MXFP4 over large chunks.
        pub fn ds_moe_prefill_mxfp4_forward(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            moe_indices: *const i32,
            moe_weights: *const f32,
            a_f16_ws: *mut u16,
            w13_bf16_ws: *mut u16,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *mut i32,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Prefill `MoE` stage 1: writes FP32 `[M, topk, hidden_dim]` partials (all routes must be valid), converts the activation, partitions active tiles into HBM and cold-UVA ranges, publishes cold-expert metadata, records `routes_ready_ev` and launches the HBM-only fused `MoE`.
        pub fn ds_moe_prefill_mxfp4_prepare_and_hbm_partials(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            moe_indices: *const i32,
            moe_weights: *const f32,
            a_f16_ws: *mut u16,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *mut i32,
            cold_meta_uva: *mut i32,
            routes_ready_ev: DsEvent,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Prefill `MoE` stage 2: writes the remaining FP32 route partials. Runs the fused W13+SwiGLU+W2 over one contiguous cold tile range, reading either the HBM staging bank or the Grace-resident experts.
        pub fn ds_moe_prefill_mxfp4_cold_range_partials(
            a_f16_ws: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            stage_bank_base: *const u8,
            se_list: *const i32,
            n_se: i32,
            moe_weights: *const f32,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *const i32,
            tile_start: i32,
            tile_end: i32,
            m: i32,
            topk: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Prefill `MoE` stage 1 (accumulating mode for layer-major multi-chunk groups): converts activation, partitions HBM/cold routes, publishes cold metadata, and accumulates HBM W2 directly into `[M, hidden_dim]` FP32 `sub_out_f32`.
        pub fn ds_moe_prefill_mxfp4_prepare_and_hbm_accum(
            a_bf16: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            hbm_mask: *const u64,
            moe_indices: *const i32,
            moe_weights: *const f32,
            a_f16_ws: *mut u16,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *mut i32,
            cold_meta_uva: *mut i32,
            routes_ready_ev: DsEvent,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Prefill `MoE` stage 2 (accumulating mode for layer-major multi-chunk groups): accumulates cold W2 over `[tile_start .. tile_end)` directly into `[M, hidden_dim]` FP32 `sub_out_f32`.
        pub fn ds_moe_prefill_mxfp4_cold_range_accum(
            a_f16_ws: *const u16,
            experts: *const DsMxfp4ExpertPtrs,
            stage_bank_base: *const u8,
            se_list: *const i32,
            n_se: i32,
            moe_weights: *const f32,
            moe_act_f16_ws: *mut u16,
            sub_out_f32: *mut f32,
            group_ws: *const i32,
            tile_start: i32,
            tile_end: i32,
            m: i32,
            topk: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Copies the previous `copy_prev` KVs out of the persistent window ring into the larger per-layer prefill ring, so a chunked prefill never wraps over its own causal window.
        pub fn ds_prefill_window_kv_prepare_bf16(
            src_ring_slot: *const u16,
            dst_prefill_ring: *mut u16,
            start_pos: i32,
            copy_prev: i32,
            src_ring_cap: i32,
            dst_ring_cap: i32,
            head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Copies the tail of the prefill ring back into the persistent window ring after a chunk completed.
        pub fn ds_prefill_window_kv_commit_bf16(
            src_prefill_ring: *const u16,
            dst_ring_slot: *mut u16,
            start_pos: i32,
            n_tokens: i32,
            src_ring_cap: i32,
            dst_ring_cap: i32,
            head_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// `DeepInfer` MXFP8 (`528` B/tok) version of `ds_prefill_window_kv_prepare_bf16`.
        pub fn ds_prefill_window_kv_prepare_mxfp8(
            src_ring_slot: *const u8,
            dst_prefill_ring: *mut u8,
            start_pos: i32,
            copy_prev: i32,
            src_ring_cap: i32,
            dst_ring_cap: i32,
            stream: DsStream,
        ) -> i32;
        /// `DeepInfer` MXFP8 (`528` B/tok) version of `ds_prefill_window_kv_commit_bf16`.
        pub fn ds_prefill_window_kv_commit_mxfp8(
            src_prefill_ring: *const u8,
            dst_ring_slot: *mut u8,
            start_pos: i32,
            n_tokens: i32,
            src_ring_cap: i32,
            dst_ring_cap: i32,
            stream: DsStream,
        ) -> i32;
        /// Adss an FP32 partial into a BF16 destination in place (BF16 rounding happens once, at the end of the reduce).
        pub fn ds_add_f32_to_bf16_inplace(
            dst_bf16: *mut u16,
            src_f32: *const f32,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Adds one BF16 matrix into another in place for cross-stage acumulation.
        pub fn ds_bf16_add_inplace(
            dst: *mut u16,
            src: *const u16,
            n_elems: i32,
            stream: DsStream,
        ) -> i32;
        /// Clamped `SwiGLU` over the staked `[w1 | w3]` output layout, without a repack pass.
        pub fn ds_swiglu_stacked_bf16(
            w13_out: *const u16,
            out_bf16: *mut u16,
            m: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Same staked `SwiGLU` for the aux stream, so the shared-expert FFN overlaps the `MoE`.
        pub fn ds_swiglu_stacked_mxfp8_aux(
            w13_out: *const u16,
            m: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            stream: DsStream,
        ) -> i32;
        /// Initialises the cuBLASLt 13.3 handles and their heuristics for SM103 (cheap, but must precede every cuBLASLt GEMM).
        pub fn ds_cublaslt_init() -> i32;
        /// Reports the Blackwell 128x4-swizzled scale bytes needed for an `[n, k]` FP8 block-32 matrix.
        pub fn ds_fp8_swizzled_scale_bytes(n: i32, k: i32) -> usize;
        /// Reports the swizzled UE4M3 scale bytes needed for an `[n, k]` FP4 matrix.
        pub fn ds_fp4_ue4m3_swizzled_scale_bytes(n: i32, k: i32) -> usize;
        /// Converts MXFP4 UE8M0 block scales into the UE4M3 swizzle layout cuBLASLt requires.
        pub fn ds_swizzle_mxfp4_ue8m0_to_ue4m3(
            src_ue8m0: *const u8,
            dst_swizzled: *mut u8,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// NVFP4 Tensor Core GEMM through cuBLASLt with BF16 activation and output.
        pub fn ds_cublaslt_nvfp4_gemm_bf16(
            a_bf16: *const u16,
            b_fp4: *const u8,
            b_scale_ue4m3_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt `MoE` forward over host expert descriptors, with fused clamped `SwiGLU` and the weighted reduce.
        pub fn ds_cublaslt_moe_nvfp4_forward(
            a_bf16: *const u16,
            host_experts: *const DsNvfp4ExpertPtrs,
            host_moe_indices: *const i32,
            host_moe_weights: *const f32,
            sub_out_f32: *mut f32,
            dst_add_bf16: *mut u16,
            m: i32,
            topk: i32,
            n_loaded_experts: i32,
            hidden_dim: i32,
            inter_dim: i32,
            swiglu_limit: f32,
            main_stream: DsStream,
        ) -> i32;
        /// Swizzles FP8 block-32 scales into the Blackwell 128x4 layout.
        pub fn ds_swizzle_fp8_blk32_scales(
            src_blk32: *const u8,
            dst_swizzled: *mut u8,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt MXFP8 Tensor Core GEMM with BF16 activation and output (the 5.7 TB/s dense path).
        pub fn ds_cublaslt_mxfp8_gemm_bf16(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Same MXFP8 GEMM over already-quantized activations, skipping the per-step quant pass.
        pub fn ds_cublaslt_mxfp8_gemm_bf16_prequant(
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt fused `RMSNorm` + MXFP8 GEMM over strided rows, the decode attention/FFN entry point.
        pub fn ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
            a_bf16: *const u16,
            in_stride: i32,
            norm_w: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// Fused `RMSNorm` + MXFP8 GEMM for contiguous rows at the full layer width.
        pub fn ds_cublaslt_rmsnorm_mxfp8_gemm_bf16(
            a_bf16: *const u16,
            norm_w: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// MXFP8 GEMM on the aux stream so shared-expert and `MoE` work overlap.
        pub fn ds_cublaslt_mxfp8_gemm_bf16_aux(
            a_bf16: *const u16,
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// Pre-quantized MXFP8 GEMM on the aux stream.
        pub fn ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
            b_fp8: *const u8,
            b_scale_swizzled: *const u8,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt BF16 GEMM with an FP32 output, used where the activation must not be rounded.
        pub fn ds_cublaslt_bf16_gemm_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt group output-LoRA A projection over MXFP8 weights.
        pub fn ds_cublaslt_grouped_wo_a_mxfp8(
            o_bf16: *const u16,
            wo_a_fp8: *const u8,
            wo_a_scale_swizzled: *const u8,
            out_bf16: *mut u16,
            m: i32,
            o_groups: i32,
            o_lora_rank: i32,
            group_in_dim: i32,
            stream: DsStream,
        ) -> i32;
        /// Argmax over each of the `m` logits rows into `out_ids` (greedy decode).
        pub fn ds_argmax_f32(
            logits: *const f32,
            out_ids: *mut u32,
            m: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Temperature + top-p sampling over each logits row, drawing from the per-row `rng_u`.
        pub fn ds_sample_top_p_f32(
            logits: *const f32,
            temps: *const f32,
            top_ps: *const f32,
            rng_u: *const f32,
            out_ids: *mut u32,
            m: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Adds the Markov bigram, samples one token and saves the distribution metadata a later rejection step needs.
        pub fn ds_dspark_markov_add_sample_save_meta_f32(
            logits_row: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_tok_ptr: *const u32,
            temp_ptr: *const f32,
            top_p_ptr: *const f32,
            rng_u_ptr: *const f32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            save_meta_slot: i32,
            stream: DsStream,
        ) -> i32;
        /// Batched multi-stream Markov bigram add (in-place) + exact per-stream greedy/top-p sampling + `DsDistMeta` save.
        pub fn ds_dspark_markov_add_sample_save_meta_batch_f32(
            logits_base: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_toks: *const u32,
            temps: *const f32,
            top_ps: *const f32,
            rng_u: *const f32,
            out_toks: *mut u32,
            n_streams: i32,
            row_stride: i32,
            tok_stride: i32,
            rng_stride: i32,
            vocab: i32,
            rank: i32,
            save_meta_base: i32,
            save_meta_stride: i32,
            stream: DsStream,
        ) -> i32;
        /// Adds the Markov bigram and samples one token, without saving distribution metadata.
        pub fn ds_dspark_markov_add_sample_f32(
            logits_row: *mut f32,
            m_embed: *const u16,
            m_head: *const u16,
            prev_tok_ptr: *const u32,
            temp_ptr: *const f32,
            top_p_ptr: *const f32,
            rng_u_ptr: *const f32,
            out_tok_ptr: *mut u32,
            vocab: i32,
            rank: i32,
            stream: DsStream,
        ) -> i32;
        /// Exact FP64-guarded speculative rejection sample over `k_drafts` draft tokens against the target distribution.
        pub fn ds_dspark_reject_sample_k_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            k_drafts: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Stashes the draft distributions of a step so the rejection sample can compare them against the target.
        pub fn ds_dspark_stash_draft_meta(
            dst_base: i32,
            k_drafts: i32,
            stream: DsStream,
        ) -> i32;
        /// `DSpark` Confidence Head (`mtp.2.confidence_head.proj.weight`, `[hidden + markov_rank]` BF16):
        /// computes per-draft-token acceptance probabilities `sigmoid(dot / temp)`.
        pub fn ds_dspark_confidence_hc_f32(
            x_hc: *const u16,
            pre_mix: *const f32,
            markov_embed: *const u16,
            prev_tok_ids: *const u32,
            conf_weight: *const u16,
            out_conf: *mut f32,
            k_steps: i32,
            hidden: i32,
            hc_mult: i32,
            markov_rank: i32,
            vocab: i32,
            temperature: f32,
            stream: DsStream,
        ) -> i32;
        /// Batched multi-stream `DSpark` Confidence Head with explicit per-stream `prev_tok_ids` stride.
        pub fn ds_dspark_confidence_hc_batch_f32(
            x_hc: *const u16,
            pre_mix: *const f32,
            markov_embed: *const u16,
            prev_tok_ids: *const u32,
            conf_weight: *const u16,
            out_conf: *mut f32,
            n_streams: i32,
            k_steps: i32,
            block_size: i32,
            prev_tok_stride: i32,
            hidden: i32,
            hc_mult: i32,
            markov_rank: i32,
            vocab: i32,
            temperature: f32,
            stream: DsStream,
        ) -> i32;
        /// Pack native BF16 `lm_head` weights into certified-exact SM103 E2M1 coarse planes +
        /// FP16 per-32-group scales + exact Cauchy-Schwarz residual L2 norms.
        pub fn ds_progressive_lm_head_pack_bf16(
            w_bf16: *const u16,
            w_q4: *mut u8,
            w_scale: *mut u16,
            w_row_rad: *mut f32,
            vocab: i32,
            hidden: i32,
            stream: DsStream,
        ) -> i32;
        /// Certified-exact progressive E2M1 coarse + exact BF16 refine LM head selection
        /// (`temperature <= 1e-4` -> bit-exact greedy argmax; `temperature > 1e-4` -> exact Gumbel-max).
        pub fn ds_progressive_lm_head_select_bf16(
            x_bf16: *const u16,
            w_bf16: *const u16,
            w_q4: *const u8,
            w_scale: *const u16,
            w_row_rad: *const f32,
            ws_x_norm: *mut f32,
            ws_x_scale: *mut f32,
            ws_floor_key: *mut u32,
            ws_ub: *mut f32,
            ws_cand_ids: *mut u32,
            ws_cand_count: *mut u32,
            out_tokens: *mut u32,
            out_logits: *mut f32,
            m: i32,
            vocab: i32,
            hidden: i32,
            max_cands: i32,
            temperature: f32,
            rng_seed: u64,
            stream: DsStream,
        ) -> i32;
        /// Pack native BF16 `lm_head` weights into Blackwell SM103 cuBLASLt MXFP8 (FP8-E4M3FN +
        /// 128x4 swizzled UE8M0 scales) + exact `(||w - w_hat||_2, ||w_hat||_2)` row metadata.
        pub fn ds_progressive_lm_head_pack_mxfp8_bf16(
            w_bf16: *const u16,
            w_mxfp8: *mut u8,
            w_scale_swizzled: *mut u8,
            w_row_meta: *mut f32,
            vocab: i32,
            hidden: i32,
            stream: DsStream,
        ) -> i32;
        /// Certified-exact Blackwell tcgen05 Tensor-Core MXFP8 coarse + exact BF16 refine LM head
        /// selection (`temperature <= 1e-4` -> bit-exact greedy argmax; `temperature > 1e-4` ->
        /// exact Gumbel-max).
        pub fn ds_progressive_lm_head_select_mxfp8_bf16(
            x_bf16: *const u16,
            w_bf16: *const u16,
            w_mxfp8: *const u8,
            w_scale_swizzled: *const u8,
            w_row_meta: *const f32,
            ws_x_norm: *mut f32,
            ws_x_err: *mut f32,
            ws_floor_key: *mut u32,
            ws_coarse_bf16: *mut u16,
            ws_cand_ids: *mut u32,
            ws_cand_count: *mut u32,
            out_tokens: *mut u32,
            out_logits: *mut f32,
            m: i32,
            vocab: i32,
            hidden: i32,
            max_cands: i32,
            temperature: f32,
            rng_seed: u64,
            stream: DsStream,
        ) -> i32;
        /// Rejection sample that reuses the stashed draft metadata instead of re-reading the draft logits.
        pub fn ds_dspark_reject_sample_k_reuse_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            k_drafts: i32,
            draft_meta_base: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Applies a `[m, ceil(vocab / 32)]` allowed-token bitmask to `logits` in place, setting disallowed entries to `-inf`.
        pub fn ds_apply_logit_mask_f32(
            logits: *mut f32,
            mask_bits: *const u32,
            m: i32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Single-draft (greedy) rejection sample: accepts the draft token or falls back to the target draw.
        pub fn ds_dspark_reject_sample_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// Batched rejection sample for the `B<=6` draft set over reused metadata.
        pub fn ds_dspark_reject_sample_b6_reuse_f32(
            target_logits: *const f32,
            draft_logits: *const f32,
            draft_ids: *const u32,
            params: *const f32,
            out_tokens: *mut u32,
            out_count: *mut u32,
            vocab: i32,
            stream: DsStream,
        ) -> i32;
        /// cuBLASLt BF16-in/BF16-out GEMM, the plain Tensor Core matmul used by the vision tower and probes.
        pub fn ds_cublaslt_bf16_gemm_bf16(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_bf16: *mut u16,
            m: i32,
            n: i32,
            k: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: adds a per-channel bias in place over `[n, dim]`.
        pub fn ds_vision_add_bias_bf16(
            x: *mut u16,
            bias: *const u16,
            n: i32,
            d: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: adds an in-place residual (`dst += src`).
        pub fn ds_vision_add_residual_bf16(
            dst: *mut u16,
            src: *const u16,
            total: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: `RMSNorm` with the vision tower's `dim`/`eps`, accumulating in FP32 to mach the reference.
        pub fn ds_vision_rmsnorm_bf16(
            x: *const u16,
            w: *const u16,
            out: *mut u16,
            n: i32,
            d: i32,
            eps: f32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: splits the fused QKV projection into per-head Q/K/V planes and applies the tower's exact 2D position `RoPE`.
        pub fn ds_vision_rope_2d_split_qkv_bf16(
            qkv: *const u16,
            q_out: *mut u16,
            k_out: *mut u16,
            v_out: *mut u16,
            n_h: i32,
            n_w: i32,
            n_heads: i32,
            head_dim: i32,
            theta: f32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: bidirectionion online-softmax self-attention over `[H, N, 64]` BF16 tiles.
        pub fn ds_vision_sdpa_bidirectional_bf16(
            q: *const u16,
            k: *const u16,
            v: *const u16,
            out: *mut u16,
            n: i32,
            n_heads: i32,
            scale: f32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: clamped `SwiGLU` over the `[n, 2*inter]` FFN expansion.
        pub fn ds_vision_swiglu_bf16(
            inp: *const u16,
            out: *mut u16,
            n: i32,
            inter: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: exact GELU (no tanh approximation) that maches the reference tower.
        pub fn ds_vision_gelu_bf16(x: *mut u16, total: i32, stream: DsStream) -> i32;
        /// `ViT`: unfoldes `3x3` patches with stride and padding into the patch embedding order.
        pub fn ds_vision_unfold_3x3_bf16(
            x: *const u16,
            out: *mut u16,
            n_h: i32,
            n_w: i32,
            d: i32,
            r: i32,
            stream: DsStream,
        ) -> i32;
        /// `ViT`: injects the encoded image span into the language hyper-conection activations.
        pub fn ds_vision_inject_hc_bf16(
            h_hc: *mut u16,
            aligner: *const u16,
            img_start: *const u16,
            img_end: *const u16,
            img_nl: *const u16,
            types: *const u8,
            img_idxs: *const i32,
            chunk_offset: i32,
            span_len: i32,
            d: i32,
            hc_mult: i32,
            stream: DsStream,
        ) -> i32;
    }
}

/// Turns a raw CUDA return code into a Rust error, resolving the thread-local driver message.
///
/// # Errors
///
/// Returns the CUDA error for every non-zero `code`: the code itself plus the driver's message,
/// or `unknown CUDA error` when the driver left no message behind.
#[inline]
pub fn check_cuda(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: the driver returns a thread-local NUL-terminated string that stays valid until the
    // next CUDA call on this thread, and no CUDA call happens while this statement copies it.
    let p = unsafe { ffi::ds_cuda_last_error_str() };
    let msg = if p.is_null() {
        "unknown CUDA error".to_string()
    } else {
        // SAFETY: `p` was just checked for null, so it is a live C string owned by the driver thread.
        unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() }
    };
    bail!("CUDA error in {op}: code={code} ({msg})");
}

/// Narrows a positive OS `long` (page size, system limit) into the byte count the page math needs.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the value is a positive OS page size or limit, far below `usize::MAX` on every supported pointer width"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "OS page sizes and syscall limits are non-negative, so the sign is never lost"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented bounded OS-value narrowing, kept as `as` so the page math stays readable"
)]
#[inline]
fn os_bytes(v: i64) -> usize {
    v as usize
}

/// Converts a device address into the integer form the ATS page-alignment math needs.
#[expect(
    clippy::as_conversions,
    reason = "a device address is already an integer, the cast only reinterprets it as one"
)]
#[inline]
fn dev_addr<T>(ptr: *const T) -> usize {
    ptr as usize
}

/// Widens a model shape, count or position into the `f32` a kernel argument or table entry takes.
#[expect(
    clippy::cast_precision_loss,
    reason = "model shapes, vocabularies and the 1,048,576-token window all stay below `f32`'s 2^23 mantissa"
)]
#[expect(
    clippy::as_conversions,
    reason = "documented lossless shape widening, kept as `as` so the position math stays readable"
)]
#[inline]
fn sh(v: usize) -> f32 {
    v as f32
}

/// Converts a page-aligned integer address back into the `c_void` pointer a syscall slot expects.
#[expect(
    clippy::as_conversions,
    reason = "the integer was produced by `dev_addr`/page alignment, so the round trip is exact"
)]
#[inline]
fn page_addr(v: usize) -> *mut libc::c_void {
    v as *mut libc::c_void
}

/// Narrows a small bit width into the `c_ulong` a syscall argument slot expects.
#[expect(
    clippy::as_conversions,
    reason = "the value is a small bit count that fits `c_ulong` on this 64-bit target"
)]
#[inline]
fn c_ulong_of(v: u64) -> libc::c_ulong {
    v as libc::c_ulong
}

/// Priority a stream gets against the other streams competing for HBM bandwidth and SM time.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum StreamPriority {
    /// Low priority: aux, shared-expert and background work yields to the step stream.
    Normal,
    /// High priority: the stream that carries the per-step critical path.
    High,
}

/// Handle proving we have safely bound the SM 10.3 NVIDIA GB300 (isolated from RTX PRO 2000).
#[derive(Debug, Clone, Copy)]
pub struct Gb300Device {
    /// CUDA ordinal of the claimed device (always the GB300, never the RTX display GPU).
    pub device_id: i32,
    /// Free HBM at claim time, before any weight was loaded.
    pub initial_free_bytes: usize,
    /// Total HBM of the device, which bounds every residency decision.
    pub total_bytes: usize,
}

impl Gb300Device {
    /// Initialize and exclusively select the NVIDIA GB300 (SM 10.3).
    /// Initialize and exclusively select the NVIDIA GB300 (SM 10.3).
    ///
    /// # Errors
    ///
    /// Fails when the fixed GB300 UUID is not the claimed ATS device, and propagates every other
    /// CUDA error of the device claim.
    pub fn init() -> Result<Self> {
        let mut dev = -1i32;
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        // SAFETY: the three out-pointers are stack locals the driver only writes, and the claim
        // enforces the fixed GB300 UUID before the first kernel can run.
        let code = unsafe { ffi::ds_cuda_init_gb300(&raw mut dev, &raw mut free_b, &raw mut total_b) };
        if code == -2 {
            bail!(
                "NVIDIA GB300 (SM 10.3) not found! Set CUDA_VISIBLE_DEVICES={} or CUDA_DEVICE_MODALITY=ATS",
                ds_config::GB300_UUID
            );
        }
        check_cuda(code, "ds_cuda_init_gb300")?;
        Ok(Self {
            device_id: dev,
            initial_free_bytes: free_b,
            total_bytes: total_b,
        })
    }

    /// Reads the live free/total HBM of the claimed device (`total` is the fixed contract size).
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot report memory info, which only happens after a lost device.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        check_cuda(
            // SAFETY: both out-pointers are stack locals the driver only writes.
            unsafe { ffi::ds_cuda_mem_info(&raw mut free_b, &raw mut total_b) },
            "ds_cuda_mem_info",
        )?;
        Ok((free_b, total_b))
    }

    /// Creats the default stream of this device.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create a stream (a lost device or an exhausted stream pool).
    pub fn create_stream(&self) -> Result<CudaStream> {
        CudaStream::new()
    }

    /// Creats a stream with an explicit scheduling priority.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create a stream (a lost device or an exhausted stream pool).
    pub fn create_stream_with_priority(&self, priority: StreamPriority) -> Result<CudaStream> {
        CudaStream::new_with_priority(priority)
    }
}

/// RAII non-blocking CUDA stream, the ordering edge every launch and copy of a step rides on.
pub struct CudaStream {
    raw: ffi::DsStream,
}

// SAFETY: the handle is a plain CUDA stream pointer that the driver keeps valid until
// `ds_cuda_stream_destroy`, which only the owning `Drop` calls; CUDA streams are documented as
// usable from any thread and are internally ordered by the driver.
unsafe impl Send for CudaStream {}
// SAFETY: shared access only hands the raw handle to further launches, which CUDA serialises
// against each other on the same stream.
unsafe impl Sync for CudaStream {}

impl std::fmt::Debug for CudaStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CudaStream")
    }
}

impl CudaStream {
    /// Creats a non-blocking stream that does not implicitly serialize with the default stream.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create a stream (a lost device or an exhausted stream pool).
    pub fn new() -> Result<Self> {
        let mut raw: ffi::DsStream = std::ptr::null_mut();
        // SAFETY: `raw` is a stack local the driver only writes on success.
        check_cuda(unsafe { ffi::ds_cuda_stream_create(&raw mut raw) }, "stream_create")?;
        Ok(Self { raw })
    }

    /// Creats a stream with an explicit scheduling priority.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create a stream (a lost device or an exhausted stream pool).
    pub fn new_with_priority(priority: StreamPriority) -> Result<Self> {
        let mut raw: ffi::DsStream = std::ptr::null_mut();
        let high = i32::from(matches!(priority, StreamPriority::High));
        check_cuda(
            // SAFETY: `raw` is a stack local the driver only writes on success.
            unsafe { ffi::ds_cuda_stream_create_priority(&raw mut raw, high) },
            "stream_create_priority",
        )?;
        Ok(Self { raw })
    }

    /// Borrows the raw handle for a foreign call (`fii` wrappers only).
    #[inline]
    pub fn raw(&self) -> ffi::DsStream {
        self.raw
    }

    /// Blockes until every operation queued on this stream completed.
    ///
    /// # Errors
    ///
    /// Fails when the device was lost while the stream still had pending work.
    pub fn sync(&self) -> Result<()> {
        // SAFETY: the handle is live for as long as `&self` is, and the driver only reads it.
        check_cuda(unsafe { ffi::ds_cuda_stream_sync(self.raw) }, "stream_sync")
    }

    /// Reports whether the stream has no pending work, without blockking.
    ///
    /// # Errors
    ///
    /// Fails for any CUDA status other than "idle" (`0`) or "not idle" (`1`).
    pub fn is_idle(&self) -> Result<bool> {
        // SAFETY: the handle is live for as long as `&self` is, and the driver only reads it.
        let rc = unsafe { ffi::ds_cuda_stream_query(self.raw) };
        if rc == 1 {
            Ok(true)
        } else if rc == 0 {
            Ok(false)
        } else {
            check_cuda(-rc, "stream_query")?;
            Ok(false)
        }
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `Drop` runs exactly once and the handle is still live, so the destroy is the
            // single owner releasing the stream; the driver takes no further reference to it.
            unsafe {
                let _ = ffi::ds_cuda_stream_destroy(self.raw);
            }
        }
    }
}

/// RAII CUDA event used as a cross-stream fence or a stage-done signal.
pub struct CudaEvent {
    raw: ffi::DsEvent,
}

// SAFETY: the handle stays valid until the owning `Drop` destroys it, and CUDA events are
// documented as usable from any thread.
unsafe impl Send for CudaEvent {}
// SAFETY: shared access only records, queries or waits on the event, all of which the driver
// serialises internally.
unsafe impl Sync for CudaEvent {}

impl std::fmt::Debug for CudaEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CudaEvent")
    }
}

impl CudaEvent {
    /// Creats an event in the un-recorded state.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create an event (a lost device).
    pub fn new() -> Result<Self> {
        let mut raw: ffi::DsEvent = std::ptr::null_mut();
        // SAFETY: `raw` is a stack local the driver only writes on success.
        check_cuda(unsafe { ffi::ds_cuda_event_create(&raw mut raw) }, "event_create")?;
        Ok(Self { raw })
    }

    /// Creates a timing-enabled CUDA event suitable for [`Self::elapsed_us`].
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot create a timed event (a lost device).
    pub fn new_timed() -> Result<Self> {
        let mut raw: ffi::DsEvent = std::ptr::null_mut();
        check_cuda(
            // SAFETY: `raw` is a stack local the driver only writes on success.
            unsafe { ffi::ds_cuda_event_create_timed(&raw mut raw) },
            "event_create_timed",
        )?;
        Ok(Self { raw })
    }

    /// Returns elapsed GPU time in microseconds from `start` to `self` (both must be created with
    /// [`Self::new_timed`] and synchronized before querying).
    ///
    /// # Errors
    ///
    /// Fails if either event was created without timing or has not completed yet.
    #[inline]
    pub fn elapsed_us(&self, start: &Self) -> Result<f64> {
        let mut ms = 0.0f32;
        check_cuda(
            // SAFETY: both event handles are live and `ms` is a stack local written on success.
            unsafe { ffi::ds_cuda_event_elapsed_ms(start.raw, self.raw, &raw mut ms) },
            "event_elapsed_ms",
        )?;
        Ok(f64::from(ms) * 1e3)
    }

    /// Stamps the event with the current position of `stream` so another stream can wait on it.
    ///
    /// # Errors
    ///
    /// Fails when CUDA cannot record the event on that stream (a lost device).
    #[inline]
    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        // SAFETY: both handles are live for the lifetime of the borrows and the driver only reads them.
        check_cuda(unsafe { ffi::ds_cuda_event_record(self.raw, stream.raw()) }, "event_record")
    }

    /// Reports whether the recorded point has been reched, without blockking.
    ///
    /// # Errors
    ///
    /// Fails for any CUDA status other than "complete" (`1`) or "pending" (`0`).
    #[inline]
    pub fn is_complete(&self) -> Result<bool> {
        // SAFETY: the handle is live for as long as `&self` is, and the driver only reads it.
        let rc = unsafe { ffi::ds_cuda_event_query(self.raw) };
        if rc == 1 {
            Ok(true)
        } else if rc == 0 {
            Ok(false)
        } else {
            check_cuda(-rc, "event_query")?;
            Ok(false)
        }
    }

    /// Borrows the raw handle for a foreign call (`fii` wrappers only).
    #[inline]
    pub fn raw(&self) -> ffi::DsEvent {
        self.raw
    }

    /// Blockes the host until the event fired.
    ///
    /// # Errors
    ///
    /// Fails when the device was lost while the event was pending.
    #[inline]
    pub fn sync(&self) -> Result<()> {
        // SAFETY: the handle is live for as long as `&self` is, and the driver only reads it.
        check_cuda(unsafe { ffi::ds_cuda_event_sync(self.raw) }, "event_sync")
    }

    /// Folks `stream` behind this event, so GPU-side ordering needs no host sync.
    ///
    /// # Errors
    ///
    /// Fails when the event was not recorded yet or the device was lost.
    #[inline]
    pub fn wait_on(&self, stream: &CudaStream) -> Result<()> {
        check_cuda(
            // SAFETY: both handles are live for the lifetime of the borrows, read-only for the driver.
            unsafe { ffi::ds_cuda_stream_wait_event(stream.raw(), self.raw) },
            "stream_wait_event",
        )
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `Drop` runs exactly once and the handle is still live, so this is the single
            // owner releasing the event; the driver takes no further reference to it.
            unsafe {
                let _ = ffi::ds_cuda_event_destroy(self.raw);
            }
        }
    }
}

/// RAII captured CUDA Graph executable (eliminates host launch overhead per layer!).
pub struct CudaGraphExec {
    raw: ffi::DsGraphExec,
}

// SAFETY: the exec handle stays valid until the owning `Drop` destroys it, and CUDA graphs are
// documented as repleyable from any thread.
unsafe impl Send for CudaGraphExec {}
// SAFETY: shared access only replays the captured graph on a stream, which the driver serialises
// internally; the graph itself is immutable after capture.
unsafe impl Sync for CudaGraphExec {}

impl std::fmt::Debug for CudaGraphExec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CudaGraphExec")
    }
}

impl CudaGraphExec {
    /// Records every launch `record` queued on `stream` and returns the repleyable exec.
    ///
    /// Capture ends even when `record` faled, so the stream is never left in capture mode.
    ///
    /// # Errors
    ///
    /// Fails with the error of `record` itself, or with the CUDA capture error when the graph
    /// could not be begun or ended.
    pub fn capture<F>(stream: &CudaStream, record: F) -> Result<Self>
    where
        F: FnOnce(&CudaStream) -> Result<()>,
    {
        check_cuda(
            // SAFETY: the stream handle is live for the borrow's lifetime and read-only here.
            unsafe { ffi::ds_cuda_graph_begin_capture(stream.raw()) },
            "cudaStreamBeginCapture",
        )?;
        let res = record(stream);
        let mut raw: ffi::DsGraphExec = std::ptr::null_mut();
        // SAFETY: `raw` is a stack local the driver only writes, and ending the capture is required
        // even when `record` faled so the stream leaves capture mode.
        let end_code = unsafe { ffi::ds_cuda_graph_end_capture(stream.raw(), &raw mut raw) };
        res?;
        check_cuda(end_code, "cudaStreamEndCapture")?;
        Ok(Self { raw })
    }

    /// Replays the captured graph on `stream` in one host call.
    ///
    /// # Errors
    ///
    /// Fails when the device was lost or the graph was instantiated on another context.
    #[inline]
    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        check_cuda(
            // SAFETY: both handles are live for the lifetime of the borrows, read-only for the driver.
            unsafe { ffi::ds_cuda_graph_launch(self.raw, stream.raw()) },
            "cudaGraphLaunch",
        )
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `Drop` runs exactly once and the handle is still live, so this is the single
            // owner releasing the exec; no stream may still replay it.
            unsafe {
                let _ = ffi::ds_cuda_graph_destroy(self.raw);
            }
        }
    }
}

/// Returns the byte size of the Blackwell 128x4 swizzled UE8M0 scale tensor for
/// `ds_progressive_lm_head_pack_mxfp8_bf16` / `ds_progressive_lm_head_select_mxfp8_bf16`.
#[must_use]
pub const fn progressive_lm_head_mxfp8_scale_bytes(vocab: usize, hidden: usize) -> usize {
    let pad_vocab = vocab.div_ceil(128) * 128;
    let k_blks = hidden / 32;
    let pad_k = k_blks.div_ceil(4) * 4;
    pad_vocab * pad_k
}

/// RAII buffer in GB300 `HBM3e` device memory.
pub struct DeviceBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: the buffer owns its HBM allocation until `Drop`, and `T: Send` makes the pointed-at
// elements printable/transferable across threads without aliasing a `&mut`.
unsafe impl<T: Copy + Send> Send for DeviceBuf<T> {}
// SAFETY: shared access only hands the device pointer to kernels, which never alias a host `&mut`;
// the deterministic `ptr`/`len` words are what a shared reference exposes.
unsafe impl<T: Copy + Sync> Sync for DeviceBuf<T> {}

impl<T: Copy> std::fmt::Debug for DeviceBuf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceBuf")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl<T: Copy> DeviceBuf<T> {
    /// Allocates `len` zero-initialized-in-place elements of HBM (the bytes are uninitialized).
    ///
    /// # Errors
    ///
    /// Fails when the element count overflows the byte size, or when HBM is exhausted.
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("device-buffer size overflow"))?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            // SAFETY: `raw` is a stack local the driver only writes on success; a zero-byte buffer
            // keeps the null pointer and is never handed to a kernel.
            check_cuda(unsafe { ffi::ds_cuda_malloc(&raw mut raw, bytes) }, "cudaMalloc")?;
        }
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
        })
    }

    /// Allocates an HBM buffer and copies `src` into it on `stream`.
    ///
    /// # Errors
    ///
    /// Fails when the allocation faled or when the asynchronous H2D copy could not be queued.
    pub fn from_slice(src: &[T], stream: &CudaStream) -> Result<Self> {
        let mut buf = Self::alloc(src.len())?;
        buf.copy_from_host(src, stream)?;
        Ok(buf)
    }

    /// Queues an H2D copy of `src` into the whole buffer (`src` must match the length).
    ///
    /// # Errors
    ///
    /// Fails for a length mismatch, or when the copy could not be queued.
    pub fn copy_from_host(&mut self, src: &[T], stream: &CudaStream) -> Result<()> {
        if src.len() != self.len {
            bail!("H2D length mismatch: {} != {}", src.len(), self.len);
        }
        let bytes = std::mem::size_of_val(src);
        if bytes > 0 {
            check_cuda(
                // SAFETY: both ranges are live for the call and disjoint (HBM duffer vs host slice),
                // and the copy is ordered on `stream`, not on the host.
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        self.ptr.cast(),
                        src.as_ptr().cast(),
                        bytes,
                        stream.raw(),
                    )
                },
                "memcpy_h2d",
            )?;
        }
        Ok(())
    }

    /// Copies the whole buffer back to the host on `stream` and syncs it before returning.
    ///
    /// # Errors
    ///
    /// Fails for a length mismatch, a lost device, or a failed stream sync.
    pub fn copy_to_host(&self, dst: &mut [T], stream: &CudaStream) -> Result<()> {
        if dst.len() != self.len {
            bail!("D2H length mismatch: {} != {}", dst.len(), self.len);
        }
        self.copy_prefix_to_host(dst, stream)
    }

    /// Copies the first `dst.len()` elements back to the host and syncs the stream.
    ///
    /// # Errors
    ///
    /// Fails when `dst` is longer than the buffer, a lost device, or a failed stream sync.
    pub fn copy_prefix_to_host(&self, dst: &mut [T], stream: &CudaStream) -> Result<()> {
        if dst.len() > self.len {
            bail!(
                "D2H prefix length {} exceeds device buffer length {}",
                dst.len(),
                self.len
            );
        }
        let bytes = std::mem::size_of_val(dst);
        if bytes > 0 {
            check_cuda(
                // SAFETY: the host range is the caller's `&mut [T]` and disjoint from the HBM
                // buffer; the sync below makes the bytes visible before the borrow ends.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        dst.as_mut_ptr().cast(),
                        self.ptr.cast(),
                        bytes,
                        stream.raw(),
                    )
                },
                "memcpy_d2h",
            )?;
            stream.sync()?;
        }
        Ok(())
    }

    /// Queues a zero-fill of the whole buffer on `stream`.
    ///
    /// # Errors
    ///
    /// Fails when the memset could not be queued.
    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<()> {
        let bytes = self.len * std::mem::size_of::<T>();
        if bytes > 0 {
            check_cuda(
                // SAFETY: the buffer is live for the borrow and the fill stays inside its bytes.
                unsafe { ffi::ds_cuda_memset_async(self.ptr.cast(), 0, bytes, stream.raw()) },
                "memset_async",
            )?;
        }
        Ok(())
    }

    /// Borrows the read-only device pointer handed to kernels.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Borrows the write device pointer handed to kernels.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Number of elements the buffer holds.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Reports whether the buffer is a zero-length placeholder (null pointer).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Copy> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `Drop` runs exactly once and the HBM pointer is still owned by this buffer, so
            // no kernel can still reference the allocation we release here.
            unsafe {
                let _ = ffi::ds_cuda_free(self.ptr.cast());
            }
        }
    }
}

/// Snapshot of Linux NUMA node memory counters from `/sys/devices/system/node/node{N}/meminfo`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NumaNodeMemInfo {
    /// Total memory on this NUMA node in bytes.
    pub mem_total_bytes: u64,
    /// Free memory on this NUMA node in bytes.
    pub mem_free_bytes: u64,
    /// File-backed page cache (`FilePages`, includes `Shmem`) on this NUMA node in bytes.
    pub file_pages_bytes: u64,
    /// Anonymous CPU heap/stack pages (`AnonPages`) on this NUMA node in bytes.
    pub anon_pages_bytes: u64,
    /// Shared memory / tmpfs / deleted `/dev/zero` pages (`Shmem`) on this NUMA node in bytes.
    pub shmem_bytes: u64,
    /// Mapped file/shmem pages (`Mapped`) on this NUMA node in bytes.
    pub mapped_bytes: u64,
}

impl NumaNodeMemInfo {
    /// Total non-CUDA Linux CPU pages (`FilePages + AnonPages`) resident on this NUMA node.
    #[must_use]
    pub const fn cpu_spill_bytes(&self) -> u64 {
        self.file_pages_bytes.saturating_add(self.anon_pages_bytes)
    }
}

/// Reads `/sys/devices/system/node/node{node}/meminfo` in `<0.1 ms` (best-effort; returns `None` if unavailable).
#[must_use]
pub fn read_numa_node_meminfo(node: u32) -> Option<NumaNodeMemInfo> {
    let text = std::fs::read_to_string(format!("/sys/devices/system/node/node{node}/meminfo")).ok()?;
    let mut info = NumaNodeMemInfo::default();
    let mut saw_total = false;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let _node_word = parts.next()?;
        let _node_num = parts.next()?;
        let key = parts.next()?;
        let val_kb: u64 = parts.next()?.parse().ok()?;
        let bytes = val_kb.saturating_mul(1024);
        match key {
            "MemTotal:" => {
                info.mem_total_bytes = bytes;
                saw_total = true;
            }
            "MemFree:" => info.mem_free_bytes = bytes,
            "FilePages:" => info.file_pages_bytes = bytes,
            "AnonPages:" => info.anon_pages_bytes = bytes,
            "Shmem:" => info.shmem_bytes = bytes,
            "Mapped:" => info.mapped_bytes = bytes,
            _ => {}
        }
    }
    saw_total.then_some(info)
}

/// Binds this thread (and all future child threads) default Linux CPU allocations (`mmap`,
/// safetensors page-cache reads, Rust heap) strictly to Grace NUMA Node 0 (`MPOL_BIND`).
///
/// On GB300, `HBM3e` is Linux NUMA Node 1: without `MPOL_BIND(Node 0)`, reading 475 GiB of
/// safetensors shards when Node 0 is full of old file cache causes Linux to spill ~10+ GiB of
/// CPU file cache, `Shmem`, and Rust heap onto `HBM3e` — stealing headroom from `cudaMalloc`,
/// DSpark-5 HBM experts, and `M=8192` prefill scratch. `cudaMalloc` device allocations are
/// unaffected and continue allocating directly on GB300 `HBM3e`.
///
/// # Errors
///
/// Fails when the kernel rejects `set_mempolicy(MPOL_BIND, node0)`.
pub fn bind_cpu_allocations_to_grace_node0() -> Result<()> {
    const MPOL_BIND: libc::c_int = 2;
    let nodemask: libc::c_ulong = c_ulong_of(1u64);
    // SAFETY: `nodemask` is a live stack word and `SYS_set_mempolicy` only updates this thread's
    // default NUMA allocation policy for future CPU page faults.
    let ret = unsafe {
        libc::syscall(
            libc::SYS_set_mempolicy,
            MPOL_BIND,
            &raw const nodemask,
            c_ulong_of(64u64),
        )
    };
    if ret != 0 {
        bail!(
            "set_mempolicy(MPOL_BIND, node0) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(())
}

/// RAII buffer in Grace `LPDDR5x` coherent NVLink-C2C UVA pinned memory.
/// Directly accessible from both Grace Neoverse-V2 CPU cores AND GB300 SM103 GPU kernels!
///
/// Allocations `>= 1` OS page (`64 KiB` on Grace) are backed by `mmap`, `mbind(MPOL_BIND, Node 0)`,
/// and `cudaHostRegisterMapped` so Linux never spills cold-expert slabs or staging buffers onto
/// GB300 `HBM3e` (NUMA Node 1) under Node 0 file-cache pressure.
pub struct UvaPinnedBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
    mmap_bytes: usize,
}

// SAFETY: the buffer owns its pinned Grace allocation until `Drop`, and `T: Send` makes the
// elements transferable across threads without aliasing a host `&mut`.
unsafe impl<T: Copy + Send> Send for UvaPinnedBuf<T> {}
// SAFETY: shared access only hands the UVA address to kernels or borrows a read-only slice; the
// deterministic `ptr`/`len` words are all a shared reference exposes.
unsafe impl<T: Copy + Sync> Sync for UvaPinnedBuf<T> {}

impl<T: Copy> std::fmt::Debug for UvaPinnedBuf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UvaPinnedBuf")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl<T: Copy> UvaPinnedBuf<T> {
    /// Allocates `len` elements of ATS-coherent Grace memory (strictly on Grace NUMA Node 0 for `>= 1` OS page).
    ///
    /// # Errors
    ///
    /// Fails when the element count overflows the byte size, or when CUDA cannot pin the page range.
    pub fn alloc(len: usize) -> Result<Self> {
        const MPOL_BIND: libc::c_int = 2;
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("UvaPinnedBuf size overflow"))?;
        if bytes == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
                mmap_bytes: 0,
            });
        }
        // SAFETY: `sysconf` reads this process' OS page size without touching user memory.
        let page_sz = os_bytes(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096));
        if bytes >= page_sz {
            let aligned_bytes = bytes
                .checked_add(page_sz - 1)
                .map(|v| (v / page_sz) * page_sz)
                .ok_or_else(|| anyhow::anyhow!("UvaPinnedBuf aligned size overflow"))?;
            // SAFETY: fresh private anonymous mapping of `aligned_bytes` owned solely by this struct.
            let raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    aligned_bytes,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if raw != libc::MAP_FAILED {
                let nodemask: libc::c_ulong = c_ulong_of(1u64);
                // SAFETY: `raw` is page-aligned and owned for `aligned_bytes`; bind strictly to Grace Node 0.
                let _ = unsafe {
                    libc::syscall(
                        libc::SYS_mbind,
                        raw,
                        aligned_bytes,
                        MPOL_BIND,
                        &raw const nodemask,
                        c_ulong_of(64u64),
                        0u32,
                    )
                };
                // SAFETY: `raw` is a valid host mapping of `aligned_bytes`; register for DMA + GPU UVA.
                let rc = unsafe { ffi::ds_cuda_host_register_mapped(raw, aligned_bytes) };
                if rc == 0 {
                    return Ok(Self {
                        ptr: raw.cast::<T>(),
                        len,
                        mmap_bytes: aligned_bytes,
                    });
                }
                // SAFETY: `cudaHostRegisterMapped` failed; release the unused mapping before falling back.
                unsafe {
                    let _ = libc::munmap(raw, aligned_bytes);
                }
            }
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        check_cuda(
            // SAFETY: `raw` is a stack local the driver only writes on success.
            unsafe { ffi::ds_cuda_malloc_uva_pinned(&raw mut raw, bytes) },
            "cudaHostAllocMapped",
        )?;
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
            mmap_bytes: 0,
        })
    }

    /// Allocates pinned Grace memory and copies `src` straight into it (both CPUs and the GPU see it).
    ///
    /// # Errors
    ///
    /// Fails when the allocation faled.
    pub fn from_slice(src: &[T]) -> Result<Self> {
        let mut buf = Self::alloc(src.len())?;
        buf.as_mut_slice().copy_from_slice(src);
        Ok(buf)
    }

    /// Borrows the read-only UVA pointer handed to kernels and to the Grace cores.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Borrows the write UVA pointer handed to kernels and to the Grace cores.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Treats the whole allocation as a read-only slice (the Grace CPU side of the buffer).
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: the allocation is owned by `self` for the borrow's lifetime and the length
            // matches it, so the slice covers exactly the pinned range.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// Treats the whole allocation as a writeable slice (the Grace CPU side of the buffer).
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `&mut self` proves exclusive access for the borrow, so no other slice of this
            // pinned range can exist at the same time.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    /// Number of elements the buffer holds.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Reports whether the buffer is a zero-length placeholder (null pointer).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Copy> Drop for UvaPinnedBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if self.mmap_bytes > 0 {
                // SAFETY: `Drop` runs once; unregister the host mapping from CUDA then unmap the exact length.
                unsafe {
                    let _ = ffi::ds_cuda_host_unregister(self.ptr.cast());
                }
                // SAFETY: `self.ptr` was returned by `mmap(self.mmap_bytes)` and is no longer registered.
                unsafe {
                    let _ = libc::munmap(self.ptr.cast(), self.mmap_bytes);
                }
            } else {
                // SAFETY: `Drop` runs exactly once and this buffer still owns the pinned range, so no
                // kernel and no Grace consumer can still reference the pages released here.
                unsafe {
                    let _ = ffi::ds_cuda_free_uva_pinned(self.ptr.cast());
                }
            }
        }
    }
}

/// RAII demand-paged Grace `LPDDR5x` buffer backed by anonymous `mmap` + `MADV_HUGEPAGE`.
/// Under `CUDA_DEVICE_MODALITY=ATS` on GB300, Grace CPU and SM103 GPU share unified ATS
/// hardware page tables over NVLink-C2C: reserving multi-GiB KV virtual address space takes
/// microseconds, consumes zero physical RAM until touched, and uses zero `HBM3e`.
pub struct UvaAtsBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
    bytes: usize,
}

// SAFETY: the buffer owns its demand-paged Grace mapping until `Drop`, and `T: Send` makes the
// elements transferable across threads without aliasing a host `&mut`.
unsafe impl<T: Copy + Send> Send for UvaAtsBuf<T> {}
// SAFETY: shared access only hands the mapping address to kernels or borrows a read-only slice; a
// shared reference exposes nothing writeable.
unsafe impl<T: Copy + Sync> Sync for UvaAtsBuf<T> {}

impl<T: Copy> std::fmt::Debug for UvaAtsBuf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UvaAtsBuf")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl<T: Copy> UvaAtsBuf<T> {
    /// Reservs `len` elements of demand-paged Grace address space (no physical page is faulted yet).
    ///
    /// # Errors
    ///
    /// Fails when the element count overflows the byte size, or when the anonymous mapping could
    /// not be reserved.
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("UvaAtsBuf size overflow"))?;
        if bytes == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
                bytes: 0,
            });
        }
        // SAFETY: an anonymous private mapping of a fresh byte count cannot alias live host state;
        // the kernel only installs a virtual range, no page is populated here.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            bail!(
                "UvaAtsBuf mmap({bytes} bytes) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: `raw` is the mapping just created above and `bytes` is its exact length, so the
        // advice stays inside our own reserved range.
        unsafe {
            let _ = libc::madvise(raw, bytes, libc::MADV_HUGEPAGE);
        }
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
            bytes,
        })
    }

    /// Bind an element sub-range `[elem_offset .. elem_offset + elem_count)` strictly to Linux
    /// NUMA Node 0 (Grace `LPDDR5x`) via `mbind(MPOL_BIND)` so ATS GPU first-touch on long contexts
    /// (`>= 8,192` tokens) demand-pages into 494 GiB Grace RAM instead of draining `HBM3e` (Node 1).
    ///
    /// Aligns the start UP and end DOWN to the OS page size so adjacent hot pages (e.g. `0..8192`
    /// prefaulted in `HBM3e`) are never touched or remigrated. No physical pages are faulted.
    ///
    /// # Errors
    ///
    /// Fails when the kernel refuses the NUMA bind of the page-aligned sub-range.
    pub fn bind_range_node0(&self, elem_offset: usize, elem_count: usize) -> Result<usize> {
        // Linux `MPOL_BIND` is the "bind" memory policy (bit 0 of the nodemask is NUMA Node 0,
        // the Grace `LPDDR5x` tier this buffer wants long contexts to fault into).
        const MPOL_BIND: libc::c_int = 2;
        if self.ptr.is_null() || elem_count == 0 || elem_offset >= self.len {
            return Ok(0);
        }
        let clamped_count = elem_count.min(self.len - elem_offset);
        let elem_sz = std::mem::size_of::<T>();
        // SAFETY: `sysconf` only reads this process' page size through a plain syscall.
        let page_sz = os_bytes(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096));
        let base_addr = dev_addr(self.ptr);
        let raw_start = base_addr + elem_offset * elem_sz;
        let raw_end = base_addr + (elem_offset + clamped_count) * elem_sz;
        let aligned_start = raw_start.div_ceil(page_sz) * page_sz;
        let aligned_end = (raw_end / page_sz) * page_sz;
        if aligned_end <= aligned_start {
            return Ok(0);
        }
        let bind_len = aligned_end - aligned_start;
        let nodemask: libc::c_ulong = c_ulong_of(1u64);
        // SAFETY: every argument is a plain integer or a page-aligned address inside the mapping
        // this buffer owns, and `mbind` only advises the kernel about a range we still hold.
        let ret = unsafe {
            libc::syscall(
                libc::SYS_mbind,
                page_addr(aligned_start),
                bind_len,
                MPOL_BIND,
                &raw const nodemask,
                c_ulong_of(64u64),
                0u32,
            )
        };
        if ret != 0 {
            bail!(
                "UvaAtsBuf::bind_range_node0 mbind({bind_len} B) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(bind_len)
    }

    /// Restores default NUMA placement (`MPOL_DEFAULT`) on `[elem_offset .. elem_offset + elem_count)`
    /// so ATS GPU first-touch can place the hot prefix (`0..8192` tokens) in `HBM3e` even when the
    /// process default policy is `MPOL_BIND(Node 0)`.
    ///
    /// # Errors
    ///
    /// Fails when the kernel refuses the NUMA policy reset on the page-aligned sub-range.
    pub fn allow_gpu_first_touch_range(&self, elem_offset: usize, elem_count: usize) -> Result<usize> {
        const MPOL_DEFAULT: libc::c_int = 0;
        if self.ptr.is_null() || elem_count == 0 || elem_offset >= self.len {
            return Ok(0);
        }
        let clamped_count = elem_count.min(self.len - elem_offset);
        let elem_sz = std::mem::size_of::<T>();
        // SAFETY: `sysconf` only reads this process' page size through a plain syscall.
        let page_sz = os_bytes(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096));
        let base_addr = dev_addr(self.ptr);
        let raw_start = base_addr + elem_offset * elem_sz;
        let raw_end = base_addr + (elem_offset + clamped_count) * elem_sz;
        let aligned_start = (raw_start / page_sz) * page_sz;
        let aligned_end = (raw_end / page_sz) * page_sz;
        if aligned_end <= aligned_start {
            return Ok(0);
        }
        let span_len = aligned_end - aligned_start;
        // SAFETY: page-aligned range inside the live mapping owned by `self`.
        let ret = unsafe {
            libc::syscall(
                libc::SYS_mbind,
                page_addr(aligned_start),
                span_len,
                MPOL_DEFAULT,
                std::ptr::null::<libc::c_ulong>(),
                c_ulong_of(0u64),
                0u32,
            )
        };
        if ret != 0 {
            bail!(
                "UvaAtsBuf::allow_gpu_first_touch_range mbind({span_len} B) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(span_len)
    }

    /// Borrows the read-only UVA pointer handed to kernels and to the Grace cores.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Borrows the write UVA pointer handed to kernels and to the Grace cores.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Treats the whole demand-paged range as a read-only slice on the Grace CPU side.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: the mapping is owned by `self` for the borrow's lifetime and `len` matches it,
            // so the slice covers exactly the reserved range (touching it faults the pages in).
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// Treats the whole demand-paged range as a writeable slice on the Grace CPU side.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `&mut self` proves exclusive access for the borrow, so no other slice of this
            // mapping can exist at the same time.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    /// Number of elements the mapping holds.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Reports whether the mapping is a zero-length placeholder (null pointer).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Copy> Drop for UvaAtsBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.bytes > 0 {
            // SAFETY: `Drop` runs exactly once and `bytes` is the exact length of the mapping this
            // buffer still owns, so no kernel or Grace consumer can reference it afterwards.
            unsafe {
                let _ = libc::munmap(self.ptr.cast(), self.bytes);
            }
        }
    }
}

/// A [`BumpArena`] (`std::alloc::Allocator`) backed by coherent Grace-Blackwell NVLink-C2C UVA
/// pinned memory! Allocations from `&PinnedArena` (`Vec<u16, &BumpArena>`, etc.) can be written by
/// Grace CPU cores (e.g. Engram gather, `pos_ids`, `topk_idxs`) and passed directly to SM103 GPU kernels
/// with zero `cudaMemcpy`.
pub struct PinnedArena {
    arena: BumpArena,
    _backing: UvaPinnedBuf<u8>,
    _not_sync: PhantomData<*mut ()>,
}

// SAFETY: the arena only hands out bump offsets into the pinned `_backing` mapping it owns, and a
// `PhantomData<*mut ()>` parenthetical keeps the type off the `Sync` path (a bump cursor is not
// safe to share). The backing page range stays pinned for the arena's whole lifetime.
unsafe impl Send for PinnedArena {}

impl std::fmt::Debug for PinnedArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedArena")
            .field("capacity", &self.arena.capacity())
            .field("used_bytes", &self.arena.used_bytes())
            .finish_non_exhaustive()
    }
}

impl PinnedArena {
    /// Creats a coherent Grace arena of at least `capacity_bytes` (rounded up to a 64 KiB page).
    ///
    /// # Errors
    ///
    /// Fails when the pinned Grace allocation faled, which is the only fallible step.
    pub fn new(capacity_bytes: usize) -> Result<Self> {
        let cap = capacity_bytes.max(64 * 1024).next_multiple_of(64 * 1024);
        let backing = UvaPinnedBuf::<u8>::alloc(cap)?;
        let base = NonNull::new(backing.ptr)
            .ok_or_else(|| anyhow::anyhow!("UVA pinned arena backing pointer is null"))?;
        // SAFETY: `backing` stays alive inside `self` and drops AFTER `arena` (field drop order).
        let arena = unsafe { BumpArena::from_raw_parts(base, cap) };
        Ok(Self {
            arena,
            _backing: backing,
            _not_sync: PhantomData,
        })
    }

    /// Resets the bump cursor in O(1), reuseing the same pinned Grace memory.
    #[inline]
    pub fn reset(&mut self) {
        self.arena.reset();
    }
}

impl Deref for PinnedArena {
    type Target = BumpArena;
    #[inline]
    fn deref(&self) -> &BumpArena {
        &self.arena
    }
}

impl DerefMut for PinnedArena {
    #[inline]
    fn deref_mut(&mut self) -> &mut BumpArena {
        &mut self.arena
    }
}

/// Unified GPU-readable weight pointer living in either GB300 `HBM3e` or Grace `LPDDR5x` NVLink-C2C UVA.
#[non_exhaustive]
pub enum TieredBuf<T: Copy> {
    /// Weight plane currently pinned in GB300 HBM.
    Hbm(DeviceBuf<T>),
    /// Weight plane currently staged in ATS-coherent Grace UVA.
    GraceUva(UvaPinnedBuf<T>),
}

impl<T: Copy> std::fmt::Debug for TieredBuf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Hbm(b) => f
                .debug_struct("TieredBuf::Hbm")
                .field("ptr", &b.as_ptr())
                .field("len", &b.len())
                .finish_non_exhaustive(),
            Self::GraceUva(b) => f
                .debug_struct("TieredBuf::GraceUva")
                .field("ptr", &b.as_ptr())
                .field("len", &b.len())
                .finish_non_exhaustive(),
        }
    }
}

impl<T: Copy> TieredBuf<T> {
    /// Borrows the device pointer of the plane, whatever tier it lives in.
    #[inline]
    pub fn gpu_ptr(&self) -> *const T {
        match self {
            Self::Hbm(b) => b.as_ptr(),
            Self::GraceUva(b) => b.as_ptr(),
        }
    }

    /// Number of elements the plane holds.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Hbm(b) => b.len(),
            Self::GraceUva(b) => b.len(),
        }
    }

    /// Reports whether the plane is a zero-length placeholder.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reports whether the plane currently lives in HBM rather than Grace UVA.
    #[inline]
    pub fn is_hbm(&self) -> bool {
        matches!(self, Self::Hbm(_))
    }
}

/// Precompute DeepSeek-V4.1 `YaRN` `RoPE` interleaved `(cos, sin)` table `[max_pos, rope_dim]`.
pub fn precompute_yarn_cos_sin(
    rope_dim: usize,
    max_pos: usize,
    original_seq_len: usize,
    base: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> Vec<f32> {
    let half = rope_dim / 2;
    let mut freqs: Vec<f32> = (0..half)
        .map(|i| 1.0 / base.powf(sh(2 * i) / sh(rope_dim)))
        .collect();
    if original_seq_len > 0 {
        let corrected_dim = |rotations: f32| -> f32 {
            sh(rope_dim)
                * (sh(original_seq_len) / (rotations * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min(sh(rope_dim - 1));
        let span = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((sh(i) - low) / span).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = (*f / factor) * (1.0 - smooth) + (*f) * smooth;
        }
    }

    let mut table = vec![0.0f32; max_pos * rope_dim];
    for pos in 0..max_pos {
        let row = &mut table[pos * rope_dim..(pos + 1) * rope_dim];
        for i in 0..half {
            let theta = sh(pos) * freqs[i];
            row[i * 2] = theta.cos();
            row[i * 2 + 1] = theta.sin();
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;

    // The bodies below spell kernel arguments as model shapes. These helpers keep the documented
    // `as` conversions of the test path in one place instead of on every launch line.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the value is a test shape far below `i32::MAX`"
    )]
    #[expect(
        clippy::cast_possible_wrap,
        reason = "the value is a test shape far below `i32::MAX` on any pointer width"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented bounded test-shape narrowing"
    )]
    #[inline]
    fn d32(v: usize) -> i32 {
        v as i32
    }

    #[expect(
        clippy::cast_sign_loss,
        reason = "the value came from `d32` of a non-negative test shape"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented round trip of a test-shape index"
    )]
    #[inline]
    fn uz(v: i32) -> usize {
        v as usize
    }
    #[expect(
        clippy::as_conversions,
        reason = "a `u32` token id or count always fits `usize` on this target"
    )]
    #[inline]
    fn z32(v: u32) -> usize {
        v as usize
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "test shapes and vocabularies stay below `f64`'s 2^52 mantissa"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented lossless test-shape widening"
    )]
    #[inline]
    fn f64_of(v: usize) -> f64 {
        v as f64
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "the value is a floored test sharpness inside the f32 range"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented bounded test-sharpness narrowing"
    )]
    #[inline]
    fn nar32(v: f64) -> f32 {
        v as f32
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the value is a 24-bit shifted bit mask, exactly representable in f32"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented exact test-mask widening"
    )]
    #[inline]
    fn u32_sh(v: u32) -> f32 {
        v as f32
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the value is the top 24 bits of the test rg stream, inside f32's mantissa"
    )]
    #[expect(
        clippy::as_conversions,
        reason = "documented bounded test-rg widening"
    )]
    #[inline]
    fn u64_sh(v: u64) -> f32 {
        v as f32
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequential list of independent parity sections; spliting it would only scatter the shared setup"
    )]
    fn gb300_rmsnorm_rope_sinkhorn_and_mxfp4_hbm_vs_uva() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");

        // 1. PinnedArena (NVLink-C2C UVA Allocator) + RMSNorm verification
        let mut pinned = PinnedArena::new(4 * 1024 * 1024).expect("pinned arena");
        let dim = 5120usize;
        let x_host: Vec<u16> = (0..dim)
            .map(|i| bf16::from_f32(((sh((i) % 17)) - 8.0) * 0.25).to_bits())
            .collect();
        let w_host: Vec<u16> = vec![bf16::from_f32(1.0).to_bits(); dim];
        let x_dev = DeviceBuf::from_slice(&x_host, &stream).unwrap();
        let w_dev = DeviceBuf::from_slice(&w_host, &stream).unwrap();
        let mut y_dev = DeviceBuf::<u16>::alloc(dim).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_rmsnorm_bf16(
                    x_dev.as_ptr(),
                    w_dev.as_ptr(),
                    y_dev.as_mut_ptr(),
                    1,
                    d32(dim),
                    1e-20,
                    stream.raw(),
                )
            },
            "rmsnorm",
        )
        .unwrap();
        let mut y_out = vec![0u16; dim];
        y_dev.copy_to_host(&mut y_out, &stream).unwrap();
        stream.sync().unwrap();

        let mean_sq: f32 = x_host
            .iter()
            .map(|&b| {
                let v = bf16::from_bits(b).to_f32();
                v * v
            })
            .sum::<f32>()
            / sh(dim);
        let inv_rms = (mean_sq + 1e-20).sqrt().recip();
        for i in 0..16 {
            let expected = bf16::from_bits(x_host[i]).to_f32() * inv_rms;
            let got = bf16::from_bits(y_out[i]).to_f32();
            assert!((expected - got).abs() < 2e-2, "rmsnorm mismatch at {i}: {expected} vs {got}");
        }

        // 2. Hyper-Connections Sinkhorn-20 doubly-stochastic verification
        let hc_mult = 4usize;
        let mix_hc = 24usize;
        let hc_dim = hc_mult * dim;
        let x_hc_dev = DeviceBuf::from_slice(&vec![bf16::from_f32(0.5).to_bits(); hc_dim], &stream).unwrap();
        let fn_dev = DeviceBuf::from_slice(&vec![0.01f32; mix_hc * hc_dim], &stream).unwrap();
        let sc_dev = DeviceBuf::from_slice(&[1.0f32, 1.0, 1.0], &stream).unwrap();
        let base_dev = DeviceBuf::from_slice(&vec![0.1f32; mix_hc], &stream).unwrap();
        let mut pre_dev = DeviceBuf::<f32>::alloc(hc_mult).unwrap();
        let mut post_dev = DeviceBuf::<f32>::alloc(hc_mult).unwrap();
        let mut comb_dev = DeviceBuf::<f32>::alloc(hc_mult * hc_mult).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_hc_mixes_sinkhorn_bf16(
                    x_hc_dev.as_ptr(),
                    fn_dev.as_ptr(),
                    sc_dev.as_ptr(),
                    base_dev.as_ptr(),
                    pre_dev.as_mut_ptr(),
                    post_dev.as_mut_ptr(),
                    comb_dev.as_mut_ptr(),
                    1,
                    d32(dim),
                    d32(hc_mult),
                    20,
                    1e-20,
                    1e-6,
                    stream.raw(),
                )
            },
            "hc_mixes_sinkhorn",
        )
        .unwrap();
        let mut comb = vec![0.0f32; 16];
        comb_dev.copy_to_host(&mut comb, &stream).unwrap();
        stream.sync().unwrap();
        for r in 0..4 {
            let rsum: f32 = (0..4).map(|c| comb[r * 4 + c]).sum();
            assert!((rsum - 1.0).abs() < 1e-3, "Sinkhorn row {r} sum = {rsum}");
        }
        for c in 0..4 {
            let csum: f32 = (0..4).map(|r| comb[r * 4 + c]).sum();
            assert!((csum - 1.0).abs() < 1e-3, "Sinkhorn col {c} sum = {csum}");
        }

        // 3. MXFP4 GEMV verification from BOTH HBM3e and Grace C2C UVA PinnedArena!
        let n = 64usize;
        let k = 256usize;
        // Pack all FP4 nibbles as 0x22 -> each nibble is 0b0010 = 1.0
        let a_uva = pinned.alloc_slice_copy(&vec![bf16::from_f32(1.0).to_bits(); k]).unwrap();
        let b_host = vec![0x22u8; n * (k / 2)];
        // UE8M0 byte 127 => 2^(127-127) = 1.0
        let s_host = vec![127u8; n * (k / 32)];
        let b_uva = UvaPinnedBuf::from_slice(&b_host).unwrap();
        let s_uva = UvaPinnedBuf::from_slice(&s_host).unwrap();
        let mut c_dev = DeviceBuf::<u16>::alloc(n).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_mxfp4_gemm_bf16(
                    a_uva.as_ptr(), // Grace C2C UVA activation!
                    b_uva.as_ptr(), // Grace C2C UVA MXFP4 weight!
                    s_uva.as_ptr(), // Grace C2C UVA UE8M0 scale!
                    c_dev.as_mut_ptr(),
                    1,
                    d32(n),
                    d32(k),
                    stream.raw(),
                )
            },
            "mxfp4_gemm_uva",
        )
        .unwrap();
        let mut c_out = vec![0u16; n];
        c_dev.copy_to_host(&mut c_out, &stream).unwrap();
        stream.sync().unwrap();
        for &v in &c_out {
            assert!((bf16::from_bits(v).to_f32() - sh(k)).abs() < 1e-1);
        }
        pinned.reset();

        // 4. Sparse MLA Attention verification (H=64, D=512, attn_sink)
        let heads = 64usize;
        let hd = 512usize;
        let q_dev = DeviceBuf::from_slice(&vec![bf16::from_f32(0.0).to_bits(); heads * hd], &stream).unwrap();
        let kv_dev = DeviceBuf::from_slice(&vec![bf16::from_f32(2.0).to_bits(); 4 * hd], &stream).unwrap();
        let sink_dev = DeviceBuf::from_slice(&vec![-100.0f32; heads], &stream).unwrap();
        let idxs_dev = DeviceBuf::from_slice(&[0i32, 1, 2, -1], &stream).unwrap();
        let mut o_dev = DeviceBuf::<u16>::alloc(heads * hd).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_sparse_mla_attn_bf16(
                    q_dev.as_ptr(),
                    kv_dev.as_ptr(),
                    sink_dev.as_ptr(),
                    idxs_dev.as_ptr(),
                    o_dev.as_mut_ptr(),
                    1,
                    d32(heads),
                    d32(hd),
                    4,
                    (sh(hd)).sqrt().recip(),
                    stream.raw(),
                )
            },
            "sparse_mla_attn",
        )
        .unwrap();
        let mut o_out = vec![0u16; heads * hd];
        o_dev.copy_to_host(&mut o_out, &stream).unwrap();
        stream.sync().unwrap();
        // With q=0 and sink=-100, uniform weights over 3 valid kv rows (all 2.0) => output == 2.0!
        assert!((bf16::from_bits(o_out[0]).to_f32() - 2.0).abs() < 1e-2);

        // 4b. Full-shape (H=64, D=512, topk=640) Tensor Core Split-KV FlashMLA parity vs FP32 CPU ref
        {
            let (h64, d512, topk640, kv_len) = (64usize, 512usize, 640usize, 700usize);
            let scale = (sh(d512)).sqrt().recip();
            let q_tc: Vec<u16> = (0..h64 * d512)
                .map(|i| bf16::from_f32((sh((i * 17 + 3) % 29) - 14.0) * 0.05).to_bits())
                .collect();
            let kv_tc: Vec<u16> = (0..kv_len * d512)
                .map(|i| bf16::from_f32((sh((i * 31 + 7) % 23) - 11.0) * 0.06).to_bits())
                .collect();
            let sink_tc: Vec<f32> = (0..h64).map(|h| -1.5 + (sh(h)) * 0.05).collect();
            let idxs_tc: Vec<i32> = (0..topk640)
                .map(|t| if t % 19 == 17 { -1 } else { d32((t * 7 + 5) % kv_len) })
                .collect();
            let q_tc_dev = DeviceBuf::from_slice(&q_tc, &stream).unwrap();
            let kv_tc_dev = DeviceBuf::from_slice(&kv_tc, &stream).unwrap();
            let sink_tc_dev = DeviceBuf::from_slice(&sink_tc, &stream).unwrap();
            let idxs_tc_dev = DeviceBuf::from_slice(&idxs_tc, &stream).unwrap();
            let mut o_tc_dev = DeviceBuf::<u16>::alloc(h64 * d512).unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_sparse_mla_attn_bf16(
                        q_tc_dev.as_ptr(),
                        kv_tc_dev.as_ptr(),
                        sink_tc_dev.as_ptr(),
                        idxs_tc_dev.as_ptr(),
                        o_tc_dev.as_mut_ptr(),
                        1,
                        d32(h64),
                        d32(d512),
                        d32(topk640),
                        scale,
                        stream.raw(),
                    )
                },
                "sparse_mla_attn_tc_640",
            )
            .unwrap();
            let mut o_tc_out = vec![0u16; h64 * d512];
            o_tc_dev.copy_to_host(&mut o_tc_out, &stream).unwrap();
            stream.sync().unwrap();

            for &h in &[0usize, 15, 16, 31, 47, 63] {
                let mut scores = Vec::with_capacity(topk640);
                let mut max_s = -1e30f32;
                for &idx in &idxs_tc {
                    if idx < 0 {
                        scores.push(-1e30f32);
                        continue;
                    }
                    let mut dot = 0.0f32;
                    let q_off = h * d512;
                    let k_off = (uz(idx)) * d512;
                    for d in 0..d512 {
                        dot += bf16::from_bits(q_tc[q_off + d]).to_f32()
                            * bf16::from_bits(kv_tc[k_off + d]).to_f32();
                    }
                    let sc = dot * scale;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }
                let mut denom = (sink_tc[h] - max_s).exp();
                let mut probs = vec![0.0f32; topk640];
                for (t, &sc) in scores.iter().enumerate() {
                    if idxs_tc[t] >= 0 {
                        let p = (sc - max_s).exp();
                        probs[t] = p;
                        denom += p;
                    }
                }
                let mut max_err = 0.0f32;
                for d in 0..d512 {
                    let mut ref_v = 0.0f32;
                    for (t, &idx) in idxs_tc.iter().enumerate() {
                        if idx >= 0 {
                            ref_v += probs[t] * bf16::from_bits(kv_tc[(uz(idx)) * d512 + d]).to_f32();
                        }
                    }
                    ref_v /= denom;
                    let got = bf16::from_bits(o_tc_out[h * d512 + d]).to_f32();
                    max_err = max_err.max((got - ref_v).abs());
                }
                assert!(
                    max_err < 2e-2,
                    "Tensor Core Split-KV FlashMLA head={h} max_err={max_err} exceeded tolerance"
                );
            }
        }

        // 5. Batched (M=8) FP8 + MXFP4 + Fused Routed MoE numerical accuracy vs FP32 CPU ref
        let (m8, n_inter, k_dim) = (8usize, 64usize, 128usize);
        let a_m8: Vec<u16> = (0..m8 * k_dim)
            .map(|i| bf16::from_f32(((sh((i) % 13)) - 6.0) * 0.1).to_bits())
            .collect();
        let a_m8_dev = DeviceBuf::from_slice(&a_m8, &stream).unwrap();
        // FP8 weights: 0x38 = 1.0 in E4M3FN, scale 127 = 2^0 = 1.0
        let b_fp8_dev = DeviceBuf::from_slice(&vec![0x38u8; n_inter * k_dim], &stream).unwrap();
        let s_fp8_dev = DeviceBuf::from_slice(&vec![127u8; (n_inter / 32) * (k_dim / 32)], &stream).unwrap();
        let mut c_fp8_dev = DeviceBuf::<u16>::alloc(m8 * n_inter).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_fp8_block32_gemm_bf16(
                    a_m8_dev.as_ptr(),
                    b_fp8_dev.as_ptr(),
                    s_fp8_dev.as_ptr(),
                    c_fp8_dev.as_mut_ptr(),
                    d32(m8),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "fp8_m8_check",
        )
        .unwrap();
        let mut c_fp8_out = vec![0u16; m8 * n_inter];
        c_fp8_dev.copy_to_host(&mut c_fp8_out, &stream).unwrap();
        stream.sync().unwrap();
        for mi in 0..m8 {
            let ref_sum: f32 = (0..k_dim)
                .map(|ki| bf16::from_bits(a_m8[mi * k_dim + ki]).to_f32())
                .sum();
            let got = bf16::from_bits(c_fp8_out[mi * n_inter]).to_f32();
            assert!((ref_sum - got).abs() < 0.25, "fp8 M=8 mismatch at m={mi}: ref={ref_sum} got={got}");
        }

        // MXFP4 M=8: 0x22 => (1.0, 1.0), scale 127 => 1.0
        let b_fp4_dev = DeviceBuf::from_slice(&vec![0x22u8; n_inter * (k_dim / 2)], &stream).unwrap();
        let s_fp4_dev = DeviceBuf::from_slice(&vec![127u8; n_inter * (k_dim / 32)], &stream).unwrap();
        let mut c_fp4_dev = DeviceBuf::<u16>::alloc(m8 * n_inter).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_mxfp4_gemm_bf16(
                    a_m8_dev.as_ptr(),
                    b_fp4_dev.as_ptr(),
                    s_fp4_dev.as_ptr(),
                    c_fp4_dev.as_mut_ptr(),
                    d32(m8),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "mxfp4_m8_check",
        )
        .unwrap();
        let mut c_fp4_out = vec![0u16; m8 * n_inter];
        c_fp4_dev.copy_to_host(&mut c_fp4_out, &stream).unwrap();
        stream.sync().unwrap();
        for mi in 0..m8 {
            let ref_sum: f32 = (0..k_dim)
                .map(|ki| bf16::from_bits(a_m8[mi * k_dim + ki]).to_f32())
                .sum();
            let got = bf16::from_bits(c_fp4_out[mi * n_inter]).to_f32();
            assert!((ref_sum - got).abs() < 0.25, "mxfp4 M=8 mismatch at m={mi}: ref={ref_sum} got={got}");
        }

        // 6. SM103 cuBLASLt tcgen05 MXFP8 M=8 exact numerical accuracy check!
                   // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                   // the launch and are synced before any host read of their results.
        check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init").unwrap();
                       // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                       // the launch and are synced before any host read of their results.
        let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(d32(n_inter), d32(k_dim)) };
        let mut s_sw = DeviceBuf::<u8>::alloc(sw_bytes).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_swizzle_fp8_blk32_scales(
                    s_fp8_dev.as_ptr(),
                    s_sw.as_mut_ptr(),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "swizzle_test",
        )
        .unwrap();
        // Pre-fill with BF16 NaN so any unwritten output element fails assertions while
        // avoiding false initcheck positives on cuBLASLt's closed-source nvjet_sm103 TMA stores.
        let mut c_lt_dev = DeviceBuf::from_slice(&vec![0x7FC0u16; m8 * n_inter], &stream).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                    a_m8_dev.as_ptr(),
                    b_fp8_dev.as_ptr(),
                    s_sw.as_ptr(),
                    c_lt_dev.as_mut_ptr(),
                    d32(m8),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "cublaslt_mxfp8_m8_check",
        )
        .unwrap();
        let mut c_lt_out = vec![0u16; m8 * n_inter];
        c_lt_dev.copy_to_host(&mut c_lt_out, &stream).unwrap();
        stream.sync().unwrap();
        for mi in 0..m8 {
            let ref_sum: f32 = (0..k_dim)
                .map(|ki| bf16::from_bits(a_m8[mi * k_dim + ki]).to_f32())
                .sum();
            let got = bf16::from_bits(c_lt_out[mi * n_inter]).to_f32();
            assert!((ref_sum - got).abs() < 0.5, "cublaslt mxfp8 M=8 mismatch at m={mi}: ref={ref_sum} got={got}");
        }

        // 7. SM103 cuBLASLt tcgen05 NVFP4 (lossless shifted UE8M0 -> UE4M3!) exact accuracy check!
                          // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                          // the launch and are synced before any host read of their results.
        let nv_sw_bytes = unsafe { ffi::ds_fp4_ue4m3_swizzled_scale_bytes(d32(n_inter), d32(k_dim)) };
        let mut s_fp4_sw = DeviceBuf::<u8>::alloc(nv_sw_bytes).unwrap();
        // UE8M0 = 123 => 2^(123-127) = 2^-4 = 0.0625 (right in DeepSeek-V4.1's [119..124] real range!)
        let s_fp4_real = DeviceBuf::from_slice(&vec![123u8; n_inter * (k_dim / 32)], &stream).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_swizzle_mxfp4_ue8m0_to_ue4m3(
                    s_fp4_real.as_ptr(),
                    s_fp4_sw.as_mut_ptr(),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "swizzle_nvfp4_test",
        )
        .unwrap();
        let mut c_nv_dev = DeviceBuf::from_slice(&vec![0x7FC0u16; m8 * n_inter], &stream).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_cublaslt_nvfp4_gemm_bf16(
                    a_m8_dev.as_ptr(),
                    b_fp4_dev.as_ptr(),
                    s_fp4_sw.as_ptr(),
                    c_nv_dev.as_mut_ptr(),
                    d32(m8),
                    d32(n_inter),
                    d32(k_dim),
                    stream.raw(),
                )
            },
            "cublaslt_nvfp4_m8_check",
        )
        .unwrap();
        let mut c_nv_out = vec![0u16; m8 * n_inter];
        c_nv_dev.copy_to_host(&mut c_nv_out, &stream).unwrap();
        stream.sync().unwrap();
        for mi in 0..m8 {
            let ref_sum: f32 = (0..k_dim)
                .map(|ki| bf16::from_bits(a_m8[mi * k_dim + ki]).to_f32())
                .sum::<f32>()
                * 0.0625f32;
            let got = bf16::from_bits(c_nv_out[mi * n_inter]).to_f32();
            assert!((ref_sum - got).abs() < 0.35, "cublaslt nvfp4 M=8 mismatch at m={mi}: ref={ref_sum} got={got}");
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequential list of independent parity sections; spliting it would only scatter the shared setup"
    )]
    fn gb300_deterministic_moe_m1_and_indexer_topk_above_512() {
        let _dev = Gb300Device::init().expect("GB300 SM103 ATS init");
        let stream = CudaStream::new().unwrap();

        // 1. M=1 routed MoE W2 deterministic accumulation (6 experts, caller-owned partial buffer).
        // Construct 6 experts whose per-row FP32 W2 contributions exhibit catastrophic cancellation
        // across sum orders: large +ve, tiny +ve, large -ve, tiny +ve, etc.
        let hidden = 5120usize;
        let inter = 2304usize;
        let topk = 6usize;
        let a_host = vec![bf16::from_f32(1.0).to_bits(); hidden];
        let a_dev = DeviceBuf::from_slice(&a_host, &stream).unwrap();

        // FP4 E2M1 nibble 0x2 = +1.0, 0xA = -1.0; UE8M0 scale = 127 + exp.
        // Choose w1/w3 = +1.0 with UE8M0=115 (2^-12) so gate = up = 5120 * 2^-12 = 1.25 (below swiglu_limit=10).
        // Choose w2 nibbles & scales across the 6 experts to produce order-sensitive FP32 sums:
        let w2_specs: [(u8, u8, f32); 6] = [
            (0x22, 135, 1.0),  // +large
            (0x22, 113, 1.0),  // +tiny (lost when added to +large before -large cancels it!)
            (0xAA, 135, 1.0),  // -large
            (0x22, 113, 1.0),  // +tiny (preserved after cancellation!)
            (0x22, 115, 0.75), // +small
            (0x22, 113, 1.0),  // +tiny
        ];
        let mut w1_bufs = Vec::with_capacity(topk);
        let mut w1_scale_bufs = Vec::with_capacity(topk);
        let mut w2_bufs = Vec::with_capacity(topk);
        let mut w2_scale_bufs = Vec::with_capacity(topk);
        let mut w3_bufs = Vec::with_capacity(topk);
        let mut w3_scale_bufs = Vec::with_capacity(topk);
        let mut ptrs_host = Vec::with_capacity(topk);
        let mut wts_host = Vec::with_capacity(topk);
        for &(w2_byte, w2_sc, rw) in &w2_specs {
            let w1_h = vec![0x22u8; inter * (hidden / 2)];
            let w1_scale_h = vec![115u8; inter * (hidden / 32)];
            let w2_h = vec![w2_byte; hidden * (inter / 2)];
            let w2_scale_h = vec![w2_sc; hidden * (inter / 32)];
            let w3_h = vec![0x22u8; inter * (hidden / 2)];
            let w3_scale_h = vec![115u8; inter * (hidden / 32)];
            let w1 = DeviceBuf::from_slice(&w1_h, &stream).unwrap();
            let w1s = DeviceBuf::from_slice(&w1_scale_h, &stream).unwrap();
            let w2 = DeviceBuf::from_slice(&w2_h, &stream).unwrap();
            let w2s = DeviceBuf::from_slice(&w2_scale_h, &stream).unwrap();
            let w3 = DeviceBuf::from_slice(&w3_h, &stream).unwrap();
            let w3s = DeviceBuf::from_slice(&w3_scale_h, &stream).unwrap();
            stream.sync().unwrap();
            ptrs_host.push(ffi::DsMxfp4ExpertPtrs {
                w1: w1.as_ptr(),
                w1_scale: w1s.as_ptr(),
                w2: w2.as_ptr(),
                w2_scale: w2s.as_ptr(),
                w3: w3.as_ptr(),
                w3_scale: w3s.as_ptr(),
                is_hbm: 1,
            });
            wts_host.push(rw);
            w1_bufs.push(w1);
            w1_scale_bufs.push(w1s);
            w2_bufs.push(w2);
            w2_scale_bufs.push(w2s);
            w3_bufs.push(w3);
            w3_scale_bufs.push(w3s);
        }
        let ptrs_dev = DeviceBuf::from_slice(&ptrs_host, &stream).unwrap();
        let idx_dev = DeviceBuf::from_slice(&[0i32, 1, 2, 3, 4, 5], &stream).unwrap();
        let wts_dev = DeviceBuf::from_slice(&wts_host, &stream).unwrap();
        let mut act_dev = DeviceBuf::<u16>::alloc(topk * inter).unwrap();
        let mut out_f32_dev = DeviceBuf::<f32>::alloc(hidden).unwrap();
        let mut partial_dev = DeviceBuf::<f32>::alloc(topk * hidden).unwrap();
        let mut group_ws_dev = DeviceBuf::<i32>::alloc(4096).unwrap();

        // Null partial buffer must fail cleanly with cudaErrorInvalidValue for M=1.
                      // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                      // the launch and are synced before any host read of their results.
        let null_rc = unsafe {
            ffi::ds_moe_grouped_mxfp4_forward(
                a_dev.as_ptr(),
                ptrs_dev.as_ptr(),
                idx_dev.as_ptr(),
                wts_dev.as_ptr(),
                act_dev.as_mut_ptr(),
                out_f32_dev.as_mut_ptr(),
                std::ptr::null_mut(),
                group_ws_dev.as_mut_ptr(),
                std::ptr::null_mut(),
                1,
                d32(topk),
                d32(topk),
                d32(hidden),
                d32(inter),
                10.0,
                stream.raw(),
            )
        };
        assert_ne!(null_rc, 0, "M=1 with null moe_w2_partial_f32 must return error");

        let mut first_out = vec![0.0f32; hidden];
        let mut cur_out = vec![0.0f32; hidden];
        let mut partial_host = vec![0.0f32; topk * hidden];
        for rep in 0..8 {
            out_f32_dev.zero_async(&stream).unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        a_dev.as_ptr(),
                        ptrs_dev.as_ptr(),
                        idx_dev.as_ptr(),
                        wts_dev.as_ptr(),
                        act_dev.as_mut_ptr(),
                        out_f32_dev.as_mut_ptr(),
                        partial_dev.as_mut_ptr(),
                        group_ws_dev.as_mut_ptr(),
                        std::ptr::null_mut(),
                        1,
                        d32(topk),
                        d32(topk),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "moe_m1_det",
            )
            .unwrap();
            out_f32_dev.copy_to_host(&mut cur_out, &stream).unwrap();
            if rep == 0 {
                partial_dev.copy_to_host(&mut partial_host, &stream).unwrap();
            }
            stream.sync().unwrap();
            if rep == 0 {
                first_out.copy_from_slice(&cur_out);
                // Verify the 6 partial contributions actually distinguish sum orders in FP32,
                // and that GPU output matches the exact fixed 0..topk sum bit-for-bit!
                let contribs: Vec<f32> = (0..topk).map(|s| partial_host[s * hidden]).collect();
                let fwd_sum: f32 = contribs.iter().copied().fold(0.0f32, |acc, v| acc + v);
                let alt_sum: f32 =
                    contribs[0] + contribs[2] + contribs[1] + contribs[3] + contribs[4] + contribs[5];
                assert_ne!(
                    fwd_sum.to_bits(),
                    alt_sum.to_bits(),
                    "test fixture must distinguish FP32 sum orders: contribs={contribs:?} fwd={fwd_sum} alt={alt_sum}"
                );
                for row in 0..hidden {
                    let expected = (0..topk)
                        .map(|s| partial_host[s * hidden + row])
                        .fold(0.0f32, |acc, v| acc + v);
                    assert_eq!(
                        first_out[row].to_bits(),
                        expected.to_bits(),
                        "M=1 MoE W2 row={row} did not match exact fixed-order 0..topk FP32 sum"
                    );
                }
            } else {
                for i in 0..hidden {
                    assert_eq!(
                        first_out[i].to_bits(),
                        cur_out[i].to_bits(),
                        "M=1 MoE W2 non-deterministic at rep={rep} row={i}"
                    );
                }
            }
        }

        // Cross a tcgen05 tile boundary and rotate routes for each token.
        // Distinct W2 scales/signs catch confusing expert IDs with route slots.
        let m = 225;
        let input_host = a_host.repeat(m);
        let inputs = DeviceBuf::from_slice(&input_host, &stream).unwrap();
        let routes: Vec<i32> = (0..m * topk).map(|i| d32((i + i / topk) % topk)).collect();
        let indices = DeviceBuf::from_slice(&routes, &stream).unwrap();
        let route_weights = vec![1.0f32; m * topk];
        let weights = DeviceBuf::from_slice(&route_weights, &stream).unwrap();
        let mut input_ws = DeviceBuf::<u16>::alloc(m * hidden).unwrap();
        let mut act_ws = DeviceBuf::<u16>::alloc(m * topk * inter).unwrap();
        let mut groups = DeviceBuf::<i32>::alloc(65_536).unwrap();
        let mut metadata = DeviceBuf::<i32>::alloc(1 + 3 * 384).unwrap();
        let mut result = vec![f32::NAN; m * topk * hidden];
        let mut partials = DeviceBuf::from_slice(&result, &stream).unwrap();
        check_cuda(
            // SAFETY: all six routes are valid and HBM-resident. The output
            // has a full FP32 row per route; all storage outlives stream sync.
            unsafe {
                ffi::ds_moe_prefill_mxfp4_prepare_and_hbm_partials(
                    inputs.as_ptr(), ptrs_dev.as_ptr(), std::ptr::null(), indices.as_ptr(), weights.as_ptr(),
                    input_ws.as_mut_ptr(), act_ws.as_mut_ptr(), partials.as_mut_ptr(), groups.as_mut_ptr(),
                    metadata.as_mut_ptr(), std::ptr::null_mut(), d32(m), d32(topk), d32(topk),
                    d32(hidden), d32(inter), 10.0, stream.raw(),
                )
            },
            "prefill route partials",
        ).unwrap();
        partials.copy_to_host(&mut result, &stream).unwrap();
        stream.sync().unwrap();
        // Gate = up = 1.25. SwiGLU gives ~1.215, exactly 1.25 after
        // native MXFP8 rounding. Every W2 row is constant across K.
        for (row, &e) in result.chunks_exact(hidden).zip(&routes) {
            let (packed, exponent, _) = w2_specs[uz(e)];
            let sign = if packed == 0xAA { -1.0 } else { 1.0 };
            let expected = sign * 2304.0 * 1.25 * 2.0f32.powi(i32::from(exponent) - 127);
            assert!(row.iter().all(|x| x.to_bits() == expected.to_bits()),
                "prefill expert {e}: expected {expected}, first value {}", row[0]);
        }

        // 2. Indexer exact ordered-FP32 top-512 selection vs independent CPU oracle.
        // Tests: (a) general pos=510/511/512/599, (b) [0, 2^-30, 1, ..., 1] dynamic-range counterexample,
        // (c) single-BF16-ULP gap around 1.0, (d) cutoff tie splitting (>512 ties), (e) all-equal 0.0 scores.
        let win = 128usize;
        let index_topk = 512usize;
        let max_comp = 524_288usize; // full native context at 2:1 compression
        let n_heads = 32usize;
        let head_dim = 128usize;
        let q_host = vec![bf16::from_f32(1.0).to_bits(); n_heads * head_dim];
        let w_host = vec![1.0f32; n_heads];
        let q_dev = DeviceBuf::from_slice(&q_host, &stream).unwrap();
        let w_dev = DeviceBuf::from_slice(&w_host, &stream).unwrap();
        let slots_dev = DeviceBuf::from_slice(&[0i32], &stream).unwrap();
        let mut score_dev = DeviceBuf::<f32>::alloc(max_comp).unwrap();
        let mut topk_dev = DeviceBuf::<i32>::alloc(win + index_topk).unwrap();

        let score_to_key = |f: f32| -> u32 {
            if f.is_nan() {
                return 0;
            }
            let mut u = f.to_bits();
            if u == 0x8000_0000 {
                u = 0;
            }
            if (u & 0x8000_0000) != 0 {
                !u
            } else {
                u ^ 0x8000_0000
            }
        };

        let mut run_and_verify_indexer = |label: &str, k_vals: &[f32], pos: i32| {
            let comp_len = uz(pos + 1);
            assert!(k_vals.len() >= comp_len && comp_len <= max_comp);
            let capacity = comp_len.next_multiple_of(128);
            let mut k_host = vec![0u16; capacity * head_dim];
            for t in 0..comp_len {
                let b = bf16::from_f32(k_vals[t]).to_bits();
                for j in 0..head_dim {
                    k_host[t * head_dim + j] = b;
                }
            }
            let k_dev = DeviceBuf::from_slice(&k_host, &stream).unwrap();
            let pos_dev = DeviceBuf::from_slice(&[pos], &stream).unwrap();
            let mut first_idxs = vec![0i32; win + index_topk];
            let mut cur_idxs = vec![0i32; win + index_topk];
            let mut gpu_scores = vec![0.0f32; max_comp];
            for rep in 0..4 {
                check_cuda(
                    // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                    // the launch and are synced before any host read of their results.
                    unsafe {
                        ffi::ds_indexer_score_topk_bf16(
                            q_dev.as_ptr(),
                            w_dev.as_ptr(),
                            k_dev.as_ptr(),
                            pos_dev.as_ptr(),
                            slots_dev.as_ptr(),
                            score_dev.as_mut_ptr(),
                            topk_dev.as_mut_ptr(),
                            1,
                            d32(win),
                            d32(index_topk),
                            1,
                            d32(capacity),
                            d32(n_heads),
                            d32(head_dim),
                            stream.raw(),
                        )
                    },
                    "indexer_topk_det",
                )
                .unwrap();
                topk_dev.copy_to_host(&mut cur_idxs, &stream).unwrap();
                if rep == 0 && comp_len > index_topk {
                    check_cuda(
                        // SAFETY: `score_dev` holds `max_comp >= comp_len` f32 elements on device and
                        // `gpu_scores` holds `max_comp >= comp_len` elements on host; stream is synced below.
                        unsafe {
                            ffi::ds_cuda_memcpy_d2h(
                                gpu_scores.as_mut_ptr().cast(),
                                score_dev.as_ptr().cast(),
                                comp_len * std::mem::size_of::<f32>(),
                                stream.raw(),
                            )
                        },
                        "score_dev_prefix_d2h",
                    )
                    .unwrap();
                }
                stream.sync().unwrap();
                if rep == 0 {
                    first_idxs.copy_from_slice(&cur_idxs);
                } else {
                    assert_eq!(
                        first_idxs, cur_idxs,
                        "indexer topk non-deterministic in case={label} pos={pos} rep={rep}"
                    );
                }
            }
            let got = &first_idxs[win..win + index_topk];
            let expected: Vec<i32> = if comp_len <= index_topk {
                (0..index_topk)
                    .map(|t| if t < comp_len { d32(win + t) } else { -1 })
                    .collect()
            } else {
                // Independent CPU oracle on the exact GPU-computed FP32 scores:
                // sort by (ordered_key DESC, index ASC), take top index_topk, then sort index ASC.
                let mut pairs: Vec<(u32, usize)> = (0..comp_len)
                    .map(|t| (score_to_key(gpu_scores[t]), t))
                    .collect();
                pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut sel: Vec<i32> = pairs[..index_topk]
                    .iter()
                    .map(|&(_, t)| d32(win + t))
                    .collect();
                sel.sort_unstable();
                sel
            };
            assert_eq!(
                got,
                expected.as_slice(),
                "indexer topk mismatch vs CPU oracle in case={label} pos={pos}"
            );
        };

        // Case (a): boundaries 510/511/512/599 with non-monotonic scores
        let general_k: Vec<f32> = (0..600)
            .map(|t| 0.1 + sh((t * 73 + 19) % 600) * 0.002)
            .collect();
        for &pos in &[510i32, 511, 512, 599] {
            run_and_verify_indexer("general", &general_k, pos);
        }

        // Case (b): exact dynamic-range counterexample [0.0, 2^-30, 1.0, ..., 1.0] (len=513)
        let mut tiny_k = vec![1.0f32; 513];
        tiny_k[0] = 0.0;
        tiny_k[1] = 2.0f32.powi(-30);
        run_and_verify_indexer("tiny_2e-30_vs_0", &tiny_k, 512);

        // Case (c): single-BF16-ULP gap around 1.0 (len=513)
        let one_bits = bf16::from_f32(1.0).to_bits();
        let mut ulp_k = vec![bf16::from_bits(one_bits + 2).to_f32(); 513];
        ulp_k[0] = bf16::from_bits(one_bits).to_f32();
        ulp_k[1] = bf16::from_bits(one_bits + 1).to_f32();
        run_and_verify_indexer("single_bf16_ulp", &ulp_k, 512);

        // Case (d): cutoff tie splitting (len=600: 500 > 0.5, 50 == 0.5, 50 < 0.5)
        let mut tie_k = vec![0.25f32; 600];
        for (t, tie) in tie_k.iter_mut().enumerate().take(500) {
            *tie = 1.0 + sh(t) * 0.01;
        }
        for tie in tie_k.iter_mut().take(550).skip(500) {
            *tie = 0.5;
        }
        run_and_verify_indexer("cutoff_tie_split", &tie_k, 599);

        // Case (e): all 600 identical 0.0 scores -> exact 0..512
        let zero_k = vec![0.0f32; 600];
        run_and_verify_indexer("all_zero_600", &zero_k, 599);

        // More cutoff ties than fit in shared scratch. Interleave better
        // scores through the last tile; ties must not squeeze them out or
        // overflow a packed intra-tile count at long context.
        for len in [4_099, max_comp] {
            let mut values = vec![1.0; len];
            for i in (0..len).rev().step_by(len / 128) {
                values[i] = 2.0;
            }
            run_and_verify_indexer("global_tie_overflow", &values, d32(len - 1));
        }
    }

    #[test]
    fn test_dspark_markov_pruned_argmax_bit_exact() {
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");
        let vocab = 16_384usize;
        let rank = 256usize;

        let mut h_embed = vec![0u16; 4 * rank];
        for (i, slot) in h_embed.iter_mut().enumerate() {
            let v = (sh((i * 37 + 11) % 200) - 100.0) * 0.015;
            *slot = bf16::from_f32(v).to_bits();
        }
        let mut h_head = vec![0u16; vocab * rank];
        let mut h_head_norm = vec![0.0f32; vocab];
        for v in 0..vocab {
            let mut s2 = 0.0f32;
            for k in 0..rank {
                let x = (sh((v * 131 + k * 17 + 7) % 199) - 99.0) * 0.01;
                let b = bf16::from_f32(x);
                h_head[v * rank + k] = b.to_bits();
                let xf = b.to_f32();
                s2 += xf * xf;
            }
            h_head_norm[v] = s2.sqrt() * 1.001 + 1e-4;
        }
        let d_embed = DeviceBuf::from_slice(&h_embed, &stream).unwrap();
        let d_head = DeviceBuf::from_slice(&h_head, &stream).unwrap();
        let d_head_norm = DeviceBuf::from_slice(&h_head_norm, &stream).unwrap();
        let d_prev = DeviceBuf::from_slice(&[2u32], &stream).unwrap();
        let d_base = DeviceBuf::<u32>::alloc(1).unwrap();
        let d_out_ref = DeviceBuf::<u32>::alloc(1).unwrap();
        let d_out_pruned = DeviceBuf::<u32>::alloc(1).unwrap();

        // Test peaked, near-tie (where markov flips winner!), flat-zero, and negative logits
        let cases: Vec<(&str, Vec<f32>)> = vec![
            ("peaked_flip", {
                let mut l = vec![-12.0f32; vocab];
                l[1234] = 10.0;
                l[7777] = 9.5;
                l[15000] = 9.8;
                l
            }),
            ("near_tie", (0..vocab).map(|v| sh((v * 29) % 100) * 0.01).collect()),
            ("all_zero", vec![0.0f32; vocab]),
            ("all_neg", (0..vocab).map(|v| -500.0 - sh((v * 13) % 50) * 0.1).collect()),
        ];

        for (name, logits) in cases {
            let d_logits = DeviceBuf::from_slice(&logits, &stream).unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_argmax_f32(
                        d_logits.as_ptr(),
                        d_base.as_ptr().cast_mut(),
                        1,
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "base_argmax",
            )
            .unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_dspark_markov_add_argmax_f32(
                        d_logits.as_ptr().cast_mut(),
                        d_embed.as_ptr(),
                        d_head.as_ptr(),
                        d_prev.as_ptr(),
                        d_out_ref.as_ptr().cast_mut(),
                        d32(vocab),
                        d32(rank),
                        stream.raw(),
                    )
                },
                "markov_ref",
            )
            .unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_dspark_markov_pruned_argmax_f32(
                        d_logits.as_ptr(),
                        d_embed.as_ptr(),
                        d_head.as_ptr(),
                        d_head_norm.as_ptr(),
                        d_prev.as_ptr(),
                        d_base.as_ptr(),
                        d_out_pruned.as_ptr().cast_mut(),
                        d32(vocab),
                        d32(rank),
                        stream.raw(),
                    )
                },
                "markov_pruned",
            )
            .unwrap();
            let mut ref_id = [0u32; 1];
            let mut pru_id = [0u32; 1];
            d_out_ref.copy_to_host(&mut ref_id, &stream).unwrap();
            d_out_pruned.copy_to_host(&mut pru_id, &stream).unwrap();
            assert_eq!(
                pru_id[0], ref_id[0],
                "pruned markov argmax mismatch in case={name}: got {} expected {}",
                pru_id[0], ref_id[0]
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequential list of independent parity sections; spliting it would only scatter the shared setup"
    )]
    fn test_argmax_and_dspark_markov_invalid_logits_and_chained_oob_safety() {
        const INVALID_TOKEN_ID: u32 = u32::MAX;
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");

        // 1. ds_argmax_f32 two-stage (vocab >= 4096) & single-stage fallback (vocab < 4096):
        //    all-NaN and all-(-inf) must return INVALID_TOKEN_ID (never silently token 0),
        //    and valid values below -1e30f (e.g. -1e35f) must still return the true argmax.
        for vocab in [16_384usize, 512usize] {
            let d_out = DeviceBuf::<u32>::alloc(3).unwrap();
            let mut logits = vec![f32::NAN; 3 * vocab];
            // Row 0: all NaN -> INVALID_TOKEN_ID
            // Row 1: all -inf -> INVALID_TOKEN_ID
            for v in 0..vocab {
                logits[vocab + v] = f32::NEG_INFINITY;
            }
            // Row 2: all -2e35f except index 321 = -1e35f -> 321
            for v in 0..vocab {
                logits[2 * vocab + v] = -2.0e35f32;
            }
            logits[2 * vocab + 321] = -1.0e35f32;
            let d_logits = DeviceBuf::from_slice(&logits, &stream).unwrap();
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_argmax_f32(
                        d_logits.as_ptr(),
                        d_out.as_ptr().cast_mut(),
                        3,
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "argmax_invalid_cases",
            )
            .unwrap();
            let mut out = [0u32; 3];
            d_out.copy_to_host(&mut out, &stream).unwrap();
            assert_eq!(out[0], INVALID_TOKEN_ID, "vocab={vocab} all-NaN must return INVALID_TOKEN_ID");
            assert_eq!(out[1], INVALID_TOKEN_ID, "vocab={vocab} all--inf must return INVALID_TOKEN_ID");
            assert_eq!(out[2], 321, "vocab={vocab} very negative finite logits must return true argmax");
        }

        // 2. Chained 5-step ds_dspark_markov_add_argmax_f32 (mirrors record_dspark_draft):
        //    step 0 valid -> step 1 all-NaN emits 0xFFFFFFFF -> steps 2..4 read prev_tok=0xFFFFFFFF
        //    and MUST NOT dereference m_embed OOB (CUDA error 700) or corrupt done_counter!
        let vocab = 16_384usize;
        let rank = 256usize;
        let mut h_embed = vec![0u16; vocab * rank];
        let mut h_head = vec![0u16; vocab * rank];
        let mut h_head_norm = vec![0.0f32; vocab];
        for v in 0..vocab {
            let mut s2 = 0.0f32;
            for k in 0..rank {
                let x = (sh((v * 131 + k * 17 + 7) % 199) - 99.0) * 0.005;
                let b = bf16::from_f32(x);
                h_head[v * rank + k] = b.to_bits();
                h_embed[v * rank + k] = b.to_bits();
                let xf = b.to_f32();
                s2 += xf * xf;
            }
            h_head_norm[v] = s2.sqrt() * 1.001 + 1e-4;
        }
        let d_embed = DeviceBuf::from_slice(&h_embed, &stream).unwrap();
        let d_head = DeviceBuf::from_slice(&h_head, &stream).unwrap();
        let d_head_norm = DeviceBuf::from_slice(&h_head_norm, &stream).unwrap();

        let mut chain_logits = vec![-10.0f32; 5 * vocab];
        chain_logits[1234] = 12.0; // step 0 valid winner
        for v in 0..vocab {
            chain_logits[vocab + v] = f32::NAN; // step 1 all-NaN -> emits INVALID_TOKEN_ID
        }
        chain_logits[2 * vocab + 55] = 12.0; // step 2 receives prev_tok = INVALID_TOKEN_ID
        chain_logits[3 * vocab + 66] = 12.0; // step 3 receives prev_tok = INVALID_TOKEN_ID
        chain_logits[4 * vocab + 77] = 12.0; // step 4 receives prev_tok = INVALID_TOKEN_ID
        let d_chain_logits = DeviceBuf::from_slice(&chain_logits, &stream).unwrap();
        let d_chain_ids = DeviceBuf::from_slice(&[2u32, 0, 0, 0, 0, 0], &stream).unwrap();

        for i in 0..5 {
            // SAFETY: the row starts `i` elements inside a logits buffer this test body owns.
            let row = unsafe { d_chain_logits.as_ptr().cast_mut().add(i * vocab) };
            // SAFETY: the previous-token word sits `i` words inside the same owned id buffer.
            let prev = unsafe { d_chain_ids.as_ptr().add(i) };
            // SAFETY: the output word sits `i + 1` words inside the same owned id buffer.
            let next = unsafe { d_chain_ids.as_ptr().cast_mut().add(i + 1) };
            check_cuda(
                // SAFETY: every pointer was just derived inside a buffer owned by this test body and
                // the whole chain is synced before any host read.
                unsafe {
                    ffi::ds_dspark_markov_add_argmax_f32(
                        row,
                        d_embed.as_ptr(),
                        d_head.as_ptr(),
                        prev,
                        next,
                        d32(vocab),
                        d32(rank),
                        stream.raw(),
                    )
                },
                "markov_chain_step",
            )
            .unwrap();
        }
        stream.sync().expect("chained markov with NaN step must not trigger CUDA error 700");
        let mut chain_out = [0u32; 6];
        d_chain_ids.copy_to_host(&mut chain_out, &stream).unwrap();
        assert_eq!(chain_out[1], 1234, "step 0 valid logits must pick 1234");
        assert_eq!(chain_out[2], INVALID_TOKEN_ID, "step 1 all-NaN must emit INVALID_TOKEN_ID");
        assert_eq!(chain_out[3], INVALID_TOKEN_ID, "step 2 with prev_tok=INVALID must propagate INVALID_TOKEN_ID");
        assert_eq!(chain_out[4], INVALID_TOKEN_ID, "step 3 with prev_tok=INVALID must propagate INVALID_TOKEN_ID");
        assert_eq!(chain_out[5], INVALID_TOKEN_ID, "step 4 with prev_tok=INVALID must propagate INVALID_TOKEN_ID");

        // 3. Pruned Markov with invalid prev_tok and invalid v0 must also fail safely without OOB
        //    and leave done_counter clean for a subsequent healthy call.
        let d_bad_tok = DeviceBuf::from_slice(&[INVALID_TOKEN_ID], &stream).unwrap();
        let d_good_tok = DeviceBuf::from_slice(&[2u32], &stream).unwrap();
        let d_pruned_out = DeviceBuf::<u32>::alloc(1).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_dspark_markov_pruned_argmax_f32(
                    d_chain_logits.as_ptr(),
                    d_embed.as_ptr(),
                    d_head.as_ptr(),
                    d_head_norm.as_ptr(),
                    d_bad_tok.as_ptr(),
                    d_good_tok.as_ptr(),
                    d_pruned_out.as_ptr().cast_mut(),
                    d32(vocab),
                    d32(rank),
                    stream.raw(),
                )
            },
            "markov_pruned_bad_prev",
        )
        .unwrap();
        let mut p_out = [0u32; 1];
        d_pruned_out.copy_to_host(&mut p_out, &stream).unwrap();
        assert_eq!(p_out[0], INVALID_TOKEN_ID, "pruned markov bad prev_tok must return INVALID_TOKEN_ID");

        // Follow-up healthy call proves done_counter was not corrupted by early exits.
        let d_base = DeviceBuf::from_slice(&[1234u32], &stream).unwrap();
        let d_ref_out = DeviceBuf::<u32>::alloc(1).unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_dspark_markov_add_argmax_f32(
                    d_chain_logits.as_ptr().cast_mut(),
                    d_embed.as_ptr(),
                    d_head.as_ptr(),
                    d_good_tok.as_ptr(),
                    d_ref_out.as_ptr().cast_mut(),
                    d32(vocab),
                    d32(rank),
                    stream.raw(),
                )
            },
            "markov_followup_ref",
        )
        .unwrap();
        check_cuda(
            // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
            // the launch and are synced before any host read of their results.
            unsafe {
                ffi::ds_dspark_markov_pruned_argmax_f32(
                    d_chain_logits.as_ptr(),
                    d_embed.as_ptr(),
                    d_head.as_ptr(),
                    d_head_norm.as_ptr(),
                    d_good_tok.as_ptr(),
                    d_base.as_ptr(),
                    d_pruned_out.as_ptr().cast_mut(),
                    d32(vocab),
                    d32(rank),
                    stream.raw(),
                )
            },
            "markov_followup_pruned",
        )
        .unwrap();
        let mut r_out = [0u32; 1];
        d_ref_out.copy_to_host(&mut r_out, &stream).unwrap();
        d_pruned_out.copy_to_host(&mut p_out, &stream).unwrap();
        assert_eq!(r_out[0], 1234);
        assert_eq!(p_out[0], 1234);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequential list of independent parity sections; spliting it would only scatter the shared setup"
    )]
    fn test_uva_ats_and_two_level_indexer_candidates_exact() {
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");

        // 1. Verify demand-paged ATS Grace memory (UvaAtsBuf) works seamlessly with SM103 GPU
        //    kernels, ds_cuda_memcpy_default, and CUDA Graph capture/replay!
        let n_comp = 24_005usize; // > 2048 * 8 = 16,384 (exercises two-level candidate filtering + partial last block!)
        let max_comp_len = 32_768usize;
        let max_cand_blocks = max_comp_len / 8;
        let cand_topk_blocks = 2_048usize;
        let index_topk = 512usize;
        let window_size = 128usize;
        let ring_cap = 256usize;
        let d_idx = 128usize;
        let n_heads = 32usize;

        // Allocate 2 slots of ATS-backed index_k [2, max_comp_len, 128]
        let mut ats_index_k = UvaAtsBuf::<u16>::alloc(2 * max_comp_len * d_idx).expect("UvaAtsBuf");
        let slot = 1usize;
        let mut k_scalar = vec![0.0f32; n_comp];
        {
            let slice = ats_index_k.as_mut_slice();
            let base_slot = slot * max_comp_len * d_idx;
            for t in 0..n_comp {
                // Deterministic varied signal with strong peaks scattered across blocks 0..3000
                // plus weak values in the partial last block (block 3000 = [24000..24005])
                let v = if t >= 24_000 {
                    0.001f32
                } else if t % 17 == 3 {
                    3.0 + sh((t * 31) % 97) * 0.02
                } else {
                    sh((t * 13 + 5) % 200) * 0.01
                };
                let b = bf16::from_f32(v);
                k_scalar[t] = b.to_f32();
                slice[base_slot + t * d_idx] = b.to_bits();
            }
        }

        // Verify ds_cuda_memcpy_default from ATS -> UvaPinnedBuf round-trip
        let mut copy_dst = UvaPinnedBuf::<u16>::alloc(d_idx).unwrap();
        // SAFETY: the source word sits inside the ATS index cache this test body owns and fills.
        let src = unsafe { ats_index_k.as_ptr().add((slot * max_comp_len + 1234) * d_idx).cast() };
        check_cuda(
            // SAFETY: both ranges are owned by this test body and the stream is synced before the
            // host reads the copy back.
            unsafe {
                ffi::ds_cuda_memcpy_default(
                    copy_dst.as_mut_ptr().cast(),
                    src,
                    d_idx * 2,
                    stream.raw(),
                )
            },
            "memcpy_default_ats",
        )
        .unwrap();
        stream.sync().unwrap();
        assert_eq!(
            copy_dst.as_slice()[0],
            ats_index_k.as_slice()[(slot * max_comp_len + 1234) * d_idx]
        );

        // Layer-20 query q20: head 0 has dim0 = 1.0, weight[0] = 64.0 (so score20[t] == k_scalar[t])
        // Layer-24 query q24: head 0 has dim0 = 1.0, head 1 has dim0 = 2.0 -> different weights/scores!
        let mut q20 = vec![0u16; n_heads * d_idx];
        q20[0] = bf16::from_f32(1.0).to_bits();
        let mut w20 = vec![0.0f32; n_heads];
        w20[0] = 64.0;

        // For Layer 24, also put a dim1 signal so Layer 24's ranking differs from Layer 20's!
        let mut k_dim1 = vec![0.0f32; n_comp];
        {
            let slice = ats_index_k.as_mut_slice();
            let base_slot = slot * max_comp_len * d_idx;
            for t in 0..n_comp {
                // Make partial last block (24000..24005) have HUGE dim1 score so we verify last-block pinning!
                let v1 = if t >= 24_000 {
                    100.0f32
                } else {
                    sh((t * 53 + 11) % 300) * 0.02
                };
                let b1 = bf16::from_f32(v1);
                k_dim1[t] = b1.to_f32();
                slice[base_slot + t * d_idx + 1] = b1.to_bits();
            }
        }
        let mut q24 = vec![0u16; n_heads * d_idx];
        q24[1] = bf16::from_f32(1.0).to_bits(); // head 0 reads dim 1!
        let mut w24 = vec![0.0f32; n_heads];
        w24[0] = 64.0;

        let d_q20 = DeviceBuf::from_slice(&q20, &stream).unwrap();
        let d_score_w20 = DeviceBuf::from_slice(&w20, &stream).unwrap();
        let d_q24 = DeviceBuf::from_slice(&q24, &stream).unwrap();
        let d_score_w24 = DeviceBuf::from_slice(&w24, &stream).unwrap();
        let d_pos = DeviceBuf::from_slice(&[(d32(n_comp - 1))], &stream).unwrap();
        let d_slot = DeviceBuf::from_slice(&[d32(slot)], &stream).unwrap();
        let d_scores = DeviceBuf::<f32>::alloc(max_comp_len).unwrap();
        let d_blk_scores = DeviceBuf::<f32>::alloc(max_cand_blocks).unwrap();
        let d_cand_blocks = DeviceBuf::<i32>::alloc(cand_topk_blocks).unwrap();
        let d_out20 = DeviceBuf::<i32>::alloc(window_size + index_topk).unwrap();
        let d_out24 = DeviceBuf::<i32>::alloc(window_size + index_topk).unwrap();

        // Capture & replay BOTH Level-1 (Layer 20) and Level-2 (Layer 24) inside a CUDA Graph over UvaAtsBuf!
        let record_both = |st: &CudaStream| -> Result<()> {
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_indexer_score_topk_candidates_ring_bf16(
                        d_q20.as_ptr(),
                        d_score_w20.as_ptr(),
                        ats_index_k.as_ptr(),
                        d_pos.as_ptr(),
                        d_slot.as_ptr(),
                        d_scores.as_ptr().cast_mut(),
                        d_blk_scores.as_ptr().cast_mut(),
                        d_cand_blocks.as_ptr().cast_mut(),
                        d_out20.as_ptr().cast_mut(),
                        1,
                        d32(window_size),
                        d32(ring_cap),
                        d32(index_topk),
                        1,
                        d32(max_comp_len),
                        d32(max_cand_blocks),
                        d32(cand_topk_blocks),
                        8,
                        1, // cand_mode=1 (Layer 20 candidate source)
                        d32(n_heads),
                        d32(d_idx),
                        st.raw(),
                    )
                },
                "indexer_l20",
            )?;
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_indexer_score_topk_candidates_ring_bf16(
                        d_q24.as_ptr(),
                        d_score_w24.as_ptr(),
                        ats_index_k.as_ptr(),
                        d_pos.as_ptr(),
                        d_slot.as_ptr(),
                        d_scores.as_ptr().cast_mut(),
                        d_blk_scores.as_ptr().cast_mut(),
                        d_cand_blocks.as_ptr().cast_mut(),
                        d_out24.as_ptr().cast_mut(),
                        1,
                        d32(window_size),
                        d32(ring_cap),
                        d32(index_topk),
                        1,
                        d32(max_comp_len),
                        d32(max_cand_blocks),
                        d32(cand_topk_blocks),
                        8,
                        2, // cand_mode=2 (Layer 24 candidate consumer)
                        d32(n_heads),
                        d32(d_idx),
                        st.raw(),
                    )
                },
                "indexer_l24",
            )?;
            Ok(())
        };
        let graph = CudaGraphExec::capture(&stream, record_both).expect("capture ATS indexer graph");
        graph.launch(&stream).expect("launch ATS indexer graph");
        stream.sync().expect("sync ATS indexer graph");

        let mut got_cands = vec![0i32; cand_topk_blocks];
        let mut got_out24 = vec![0i32; window_size + index_topk];
        d_cand_blocks.copy_to_host(&mut got_cands, &stream).unwrap();
        d_out24.copy_to_host(&mut got_out24, &stream).unwrap();

        // Exact CPU reference matching inference/model.py:select_candidate_blocks + masked_fill + topk
        let num_blocks = n_comp.div_ceil(8);
        let last_blk = (n_comp - 1) / 8;
        let mut blk_pairs: Vec<(f32, usize)> = (0..num_blocks)
            .map(|b| {
                if b == last_blk {
                    (f32::INFINITY, b)
                } else {
                    let s = b * 8;
                    let e = (s + 8).min(n_comp);
                    let mx = k_scalar[s..e]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    (mx, b)
                }
            })
            .collect();
        blk_pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut exp_cands: Vec<i32> = blk_pairs[..cand_topk_blocks]
            .iter()
            .map(|&(_, b)| d32(b))
            .collect();
        exp_cands.sort_unstable();
        assert_eq!(got_cands, exp_cands, "Layer 20 candidate blocks must match model.py bit-for-bit");
        assert!(
            got_cands.contains(&(d32(last_blk))),
            "partial last block {last_blk} must be pinned into candidates"
        );

        let mut l24_pairs: Vec<(f32, i32)> = Vec::with_capacity(cand_topk_blocks * 8);
        for &b in &exp_cands {
            let s = (uz(b)) * 8;
            let e = (s + 8).min(n_comp);
            for (t, &kv) in k_dim1.iter().enumerate().take(e).skip(s) {
                l24_pairs.push((kv, d32(t)));
            }
        }
        l24_pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut exp_top512: Vec<i32> = l24_pairs[..index_topk]
            .iter()
            .map(|&(_, t)| d32(ring_cap) + t)
            .collect();
        exp_top512.sort_unstable();
        assert_eq!(
            &got_out24[window_size..],
            &exp_top512[..],
            "Layer 24 two-level candidate top-512 must match model.py bit-for-bit"
        );
        // Verify all 5 positions of the pinned partial last block made top-512!
        for t in 24_000..24_005 {
            assert!(
                got_out24[window_size..].contains(&(d32(ring_cap) + t)),
                "pinned partial last block position {t} missing from Layer 24 top-512"
            );
        }
    }

    #[test]
    fn uva_ats_buf_bind_range_node0_works() {
        // 8 MiB anonymous ATS mmap: leave first 1 MiB untouched (simulating hot 0..8192 HBM prefix),
        // bind trailing 7 MiB strictly to NUMA Node 0 (Grace LPDDR5x) without faulting pages.
        let n_elems = 4 * 1024 * 1024; // 8 MiB of u16
        let buf = UvaAtsBuf::<u16>::alloc(n_elems).expect("UvaAtsBuf::alloc");
        let hot_elems = 512 * 1024; // 1 MiB
        let bound = buf
            .bind_range_node0(hot_elems, n_elems - hot_elems)
            .expect("mbind(MPOL_BIND, node0) must succeed on Grace Linux");
        assert!(
            bound >= 6 * 1024 * 1024,
            "expected >= 6 MiB bound to Node 0, got {bound} bytes"
        );
    }

    #[test]
    fn test_sample_top_p_f32_exact_and_nan_safe() {
        const INVALID_TOKEN_ID: u32 = u32::MAX;
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");
        let vocab = 129_280usize;

        // 4 rows:
        //   row 0: greedy (temp=0.0) -> exact argmax (tok 77777)
        //   row 1: narrow nucleus (temp=1.0, top_p=0.50) where tok 10 has prob ~0.64 -> ALWAYS tok 10
        //   row 2: 3-token nucleus (tok 100=3.0, tok 200=2.0, tok 300=1.0, rest=-30.0) at temp=1.0, top_p=0.90
        //          exact probs: e^3/(e^3+e^2+e^1)=0.66524, e^2/...=0.24473 (cum=0.90997 >= 0.90 -> nucleus={100,200}!)
        //   row 3: all-NaN -> INVALID_TOKEN_ID (never silently token 0)
        let mut h_logits = vec![-30.0f32; 4 * vocab];
        h_logits[77_777] = 5.0;
        h_logits[vocab + 10] = 4.0;
        h_logits[vocab + 20] = 3.0;
        h_logits[vocab + 30] = 2.5;
        h_logits[2 * vocab + 100] = 3.0;
        h_logits[2 * vocab + 200] = 2.0;
        h_logits[2 * vocab + 300] = 1.0;
        for v in 0..vocab {
            h_logits[3 * vocab + v] = f32::NAN;
        }
        let d_logits = DeviceBuf::from_slice(&h_logits, &stream).unwrap();
        let mut d_temps = UvaPinnedBuf::<f32>::alloc(4).unwrap();
        let mut d_top_ps = UvaPinnedBuf::<f32>::alloc(4).unwrap();
        let mut d_u = UvaPinnedBuf::<f32>::alloc(4).unwrap();
        let mut d_out = UvaPinnedBuf::<u32>::alloc(4).unwrap();
        d_temps.as_mut_slice().copy_from_slice(&[0.0, 1.0, 1.0, 0.8]);
        d_top_ps.as_mut_slice().copy_from_slice(&[1.0, 0.50, 0.90, 0.95]);

        let mut c100 = 0usize;
        let mut c200 = 0usize;
        let n_draws = 512usize;
        for step in 0..n_draws {
            let u = (sh(step) + 0.5) / sh(n_draws);
            d_u.as_mut_slice().copy_from_slice(&[u, u, u, u]);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_sample_top_p_f32(
                        d_logits.as_ptr(),
                        d_temps.as_ptr(),
                        d_top_ps.as_ptr(),
                        d_u.as_ptr(),
                        d_out.as_mut_ptr(),
                        4,
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "ds_sample_top_p_f32",
            )
            .unwrap();
            stream.sync().unwrap();
            let got = d_out.as_slice();
            assert_eq!(got[0], 77_777, "row 0 greedy must pick argmax");
            assert_eq!(got[1], 10, "row 1 narrow top_p=0.50 must pick top token");
            assert_eq!(got[3], INVALID_TOKEN_ID, "row 3 all-NaN must return INVALID_TOKEN_ID");
            match got[2] {
                100 => c100 += 1,
                200 => c200 += 1,
                other => panic!("row 2 top_p=0.90 sampled outside exact nucleus {{100,200}}: got {other}"),
            }
        }
        // Expected conditional probability of 100 in {100, 200}: e^3 / (e^3 + e^2) = 0.73106
        let p100 = f64_of(c100) / f64_of(n_draws);
        assert!(
            (p100 - 0.73106).abs() < 0.02,
            "row 2 empirical p(100)={p100:.4} (c100={c100}, c200={c200}) deviated from 0.7311"
        );
    }

    #[test]
    fn test_dspark_reject_sample_f32_preserves_target_distribution() {
        // Verify exact Leviathan/Chen rejection sampling over a 3-token support where
        // target p = [0.60, 0.30, 0.10] and skewed draft q = [0.20, 0.50, 0.30].
        // Regardless of q's mismatch, the emitted token at position 0 MUST match target p!
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");
        let vocab = 1024usize;
        let p_true = [0.60f64, 0.30, 0.10];
        let q_true = [0.20f64, 0.50, 0.30];

        let mut h_target = vec![-40.0f32; 6 * vocab];
        let mut h_draft = vec![-40.0f32; 5 * vocab];
        for k in 0..6 {
            for i in 0..3 {
                h_target[k * vocab + i] = nar32(p_true[i].ln());
            }
        }
        for k in 0..5 {
            for i in 0..3 {
                h_draft[k * vocab + i] = nar32(q_true[i].ln());
            }
        }
        let d_target = DeviceBuf::from_slice(&h_target, &stream).unwrap();
        let d_draft = DeviceBuf::from_slice(&h_draft, &stream).unwrap();
        let mut d_ids = UvaPinnedBuf::<u32>::alloc(5).unwrap();
        let mut d_params = UvaPinnedBuf::<f32>::alloc(8).unwrap();
        let mut d_out_toks = UvaPinnedBuf::<u32>::alloc(6).unwrap();
        let mut d_out_cnt = UvaPinnedBuf::<u32>::alloc(1).unwrap();

        let mut rng: u64 = 0xCAFE_BABE_1234_5678u64;
        let next_u = |s: &mut u64| -> f32 {
            *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (u64_sh(z >> 40)) / (u32_sh(1u32 << 24))
        };

        let mut counts = [0usize; 3];
        let n_trials = 1500usize;
        for _ in 0..n_trials {
            // Sample draft[0..5] from q_true
            let ids = d_ids.as_mut_slice();
            for (_, slot) in ids.iter_mut().enumerate().take(5) {
                let u = f64::from(next_u(&mut rng));
                *slot = if u < q_true[0] {
                    0
                } else if u < q_true[0] + q_true[1] {
                    1
                } else {
                    2
                };
            }
            let p = d_params.as_mut_slice();
            p[0] = 1.0; // temp
            p[1] = 1.0; // top_p
            for k in 0..5 {
                p[2 + k] = next_u(&mut rng);
            }
            p[7] = next_u(&mut rng);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            check_cuda(
                // SAFETY: the buffers, events and streams below are owned by this test body, stay live for
                // the launch and are synced before any host read of their results.
                unsafe {
                    ffi::ds_dspark_reject_sample_f32(
                        d_target.as_ptr(),
                        d_draft.as_ptr(),
                        d_ids.as_ptr(),
                        d_params.as_ptr(),
                        d_out_toks.as_mut_ptr(),
                        d_out_cnt.as_mut_ptr(),
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "ds_dspark_reject_sample_f32",
            )
            .unwrap();
            stream.sync().unwrap();
            let cnt = z32(d_out_cnt.as_slice()[0]);
            assert!((1..=6).contains(&cnt));
            let tok0 = z32(d_out_toks.as_slice()[0]);
            assert!(tok0 < 3, "sampled out of support: {tok0}");
            counts[tok0] += 1;
        }
        for i in 0..3 {
            let emp = f64_of(counts[i]) / f64_of(n_trials);
            assert!(
                (emp - p_true[i]).abs() < 0.04,
                "token {i} empirical freq {emp:.4} deviated from exact target {:.4} (counts={counts:?})",
                p_true[i]
            );
        }
    }

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_f64_signed(&mut self) -> f64 {
            let u = f64::from(u64_sh(self.next_u64() >> 40)) / f64::from(u32_sh(1u32 << 24));
            u * 2.0 - 1.0
        }

        fn next_usize(&mut self, bound: usize) -> usize {
            usize::try_from(self.next_u64() % u64::try_from(bound).expect("bound fits u64"))
                .expect("remainder fits usize")
        }

        fn next_u8(&mut self) -> u8 {
            u8::try_from(self.next_u64() & 0xFF).expect("masked byte fits u8")
        }
    }

    fn decode_e2m1(nibble: u8) -> f64 {
        const MAG: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let v = MAG[usize::from(nibble & 0x7)];
        if (nibble & 0x8) != 0 { -v } else { v }
    }

    fn decode_e4m3fn(byte: u8) -> f64 {
        let sign = if (byte & 0x80) != 0 { -1.0 } else { 1.0 };
        let exp = i32::from((byte >> 3) & 0x0F);
        let mant = f64::from(byte & 0x07);
        if exp == 0 {
            sign * (mant / 8.0) * 2.0f64.powi(-6)
        } else {
            sign * (1.0 + mant / 8.0) * 2.0f64.powi(exp - 7)
        }
    }

    fn random_valid_e4m3(rng: &mut SplitMix64) -> u8 {
        loop {
            let b = rng.next_u8();
            // Exclude NaN encodings (0x7F, 0xFF) and extreme exp=15 to keep products finite in BF16.
            if (b & 0x78) < 0x70 {
                return b;
            }
        }
    }

    fn ue8m0_scale(byte: u8) -> f64 {
        2.0f64.powi(i32::from(byte) - 127)
    }

    fn clamped_swiglu_f64(g: f64, u: f64, limit: f64) -> f64 {
        let gc = if limit > 0.0 { g.min(limit) } else { g };
        let uc = if limit > 0.0 { u.clamp(-limit, limit) } else { u };
        (gc / (1.0 + (-gc).exp())) * uc
    }

    fn assert_bf16_close(label: &str, got: &[u16], expected: &[f64], rel_tol: f64, abs_tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: output length mismatch");
        let mut max_err = 0.0f64;
        let mut worst_idx = 0usize;
        let mut worst_got = 0.0f64;
        let mut worst_exp = 0.0f64;
        for (i, (&g_bits, &e)) in got.iter().zip(expected).enumerate() {
            let g = f64::from(bf16::from_bits(g_bits).to_f32());
            assert!(g.is_finite(), "{label}: non-finite output at {i}: got={g}, exp={e}");
            let err = (g - e).abs();
            let bound = abs_tol + rel_tol * e.abs();
            if err > max_err {
                max_err = err;
                worst_idx = i;
                worst_got = g;
                worst_exp = e;
            }
            assert!(
                err <= bound,
                "{label}: mismatch at {i}: got={g:.6}, exp={e:.6}, err={err:.6} > bound={bound:.6}"
            );
        }
        let _ = (max_err, worst_idx, worst_got, worst_exp);
    }

    struct ExpertHost {
        w1: Vec<u8>,
        w1s: Vec<u8>,
        w2: Vec<u8>,
        w2s: Vec<u8>,
        w3: Vec<u8>,
        w3s: Vec<u8>,
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "single sequential randomized differential suite reusing one GB300 stream across all native-precision kernel families"
    )]
    fn gb300_randomized_differential_native_precision_kernels() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("create stream");
        let mut rng = SplitMix64(0xD541_F1A5_2026_1204);

        // 1. Randomized MXFP4 E2M1 + UE8M0 GEMM across all M/K dispatch paths (HBM + Grace UVA).
        for &(m, n, k, use_uva) in &[
            (1usize, 96usize, 256usize, false),
            (1, 96, 256, true),
            (1, 64, 5376, false), // k > 5120 -> mxfp4_gemm_hfma2_kernel<1>
            (6, 80, 256, false),  // m == 6 -> mxfp4_gemm_hfma2_kernel<3>
            (9, 112, 384, true),  // non-multiple-of-4 tail -> mxfp4_gemm_hfma2_kernel<4> + UVA
        ] {
            let a_host: Vec<u16> = (0..m * k)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.75)).to_bits())
                .collect();
            let b_host: Vec<u8> = (0..n * (k / 2)).map(|_| rng.next_u8()).collect();
            let s_host: Vec<u8> = (0..n * (k / 32))
                .map(|_| 123u8 + u8::try_from(rng.next_usize(7)).expect("scale offset fits u8"))
                .collect();

            let mut expected = vec![0.0f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for blk in 0..(k / 32) {
                        let sc = ue8m0_scale(s_host[c * (k / 32) + blk]);
                        let mut bsum = 0.0f64;
                        for j in 0..16 {
                            let packed = b_host[c * (k / 2) + blk * 16 + j];
                            let a0 = f64::from(bf16::from_bits(a_host[r * k + blk * 32 + 2 * j]).to_f32());
                            let a1 = f64::from(bf16::from_bits(a_host[r * k + blk * 32 + 2 * j + 1]).to_f32());
                            bsum += a0 * decode_e2m1(packed & 0x0F) + a1 * decode_e2m1(packed >> 4);
                        }
                        acc += bsum * sc;
                    }
                    expected[r * n + c] = acc;
                }
            }

            let a_dev = DeviceBuf::from_slice(&a_host, &stream).expect("a_dev");
            let mut c_dev = DeviceBuf::<u16>::alloc(m * n).expect("c_dev");
            if use_uva {
                let b_uva = UvaPinnedBuf::from_slice(&b_host).expect("b_uva");
                let s_uva = UvaPinnedBuf::from_slice(&s_host).expect("s_uva");
                check_cuda(
                    // SAFETY: all device/UVA buffers are owned and outlive the stream sync below.
                    unsafe {
                        ffi::ds_mxfp4_gemm_bf16(
                            a_dev.as_ptr(),
                            b_uva.as_ptr(),
                            s_uva.as_ptr(),
                            c_dev.as_mut_ptr(),
                            d32(m),
                            d32(n),
                            d32(k),
                            stream.raw(),
                        )
                    },
                    "mxfp4_diff_uva",
                )
                .expect("launch mxfp4 uva");
                let mut got = vec![0u16; m * n];
                c_dev.copy_to_host(&mut got, &stream).expect("d2h");
                stream.sync().expect("sync");
                assert_bf16_close(&format!("mxfp4_uva_{m}x{n}x{k}"), &got, &expected, 2.5e-2, 1.5e-1);
            } else {
                let b_dev = DeviceBuf::from_slice(&b_host, &stream).expect("b_dev");
                let s_dev = DeviceBuf::from_slice(&s_host, &stream).expect("s_dev");
                check_cuda(
                    // SAFETY: all device buffers are owned and outlive the stream sync below.
                    unsafe {
                        ffi::ds_mxfp4_gemm_bf16(
                            a_dev.as_ptr(),
                            b_dev.as_ptr(),
                            s_dev.as_ptr(),
                            c_dev.as_mut_ptr(),
                            d32(m),
                            d32(n),
                            d32(k),
                            stream.raw(),
                        )
                    },
                    "mxfp4_diff_hbm",
                )
                .expect("launch mxfp4 hbm");
                let mut got = vec![0u16; m * n];
                c_dev.copy_to_host(&mut got, &stream).expect("d2h");
                stream.sync().expect("sync");
                assert_bf16_close(&format!("mxfp4_hbm_{m}x{n}x{k}"), &got, &expected, 2.5e-2, 1.5e-1);
            }
        }

        // 2. Randomized FP8 E4M3 block-32 UE8M0 GEMM + fused FP8 W13 clamped SwiGLU.
        for &(m, n, k) in &[
            (1usize, 96usize, 1280usize), // specialized k=1280 GEMV
            (1, 96, 256),                 // general k%256==0 GEMV
            (1, 64, 128),                 // hfma2<1> fallback
            (3, 96, 256),                 // hfma2<3>
            (7, 96, 256),                 // hfma2<4> with M tail
        ] {
            let a_host: Vec<u16> = (0..m * k)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.25)).to_bits())
                .collect();
            let b_host: Vec<u8> = (0..n * k).map(|_| random_valid_e4m3(&mut rng)).collect();
            let s_host: Vec<u8> = (0..(n / 32) * (k / 32))
                .map(|_| 122u8 + u8::try_from(rng.next_usize(6)).expect("scale offset fits u8"))
                .collect();

            let mut expected = vec![0.0f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for blk in 0..(k / 32) {
                        let sc = ue8m0_scale(s_host[(c / 32) * (k / 32) + blk]);
                        let mut bsum = 0.0f64;
                        for j in 0..32 {
                            let a = f64::from(bf16::from_bits(a_host[r * k + blk * 32 + j]).to_f32());
                            let b = decode_e4m3fn(b_host[c * k + blk * 32 + j]);
                            bsum += a * b;
                        }
                        acc += bsum * sc;
                    }
                    expected[r * n + c] = acc;
                }
            }

            let a_dev = DeviceBuf::from_slice(&a_host, &stream).expect("a_dev");
            let b_dev = DeviceBuf::from_slice(&b_host, &stream).expect("b_dev");
            let s_dev = DeviceBuf::from_slice(&s_host, &stream).expect("s_dev");
            let mut c_dev = DeviceBuf::<u16>::alloc(m * n).expect("c_dev");
            check_cuda(
                // SAFETY: all device buffers are owned and outlive the stream sync below.
                unsafe {
                    ffi::ds_fp8_block32_gemm_bf16(
                        a_dev.as_ptr(),
                        b_dev.as_ptr(),
                        s_dev.as_ptr(),
                        c_dev.as_mut_ptr(),
                        d32(m),
                        d32(n),
                        d32(k),
                        stream.raw(),
                    )
                },
                "fp8_block32_diff",
            )
            .expect("launch fp8 gemm");
            let mut got = vec![0u16; m * n];
            c_dev.copy_to_host(&mut got, &stream).expect("d2h");
            stream.sync().expect("sync");
            assert_bf16_close(&format!("fp8_block32_{m}x{n}x{k}"), &got, &expected, 2.5e-2, 1.5e-1);
        }

        // 2b. Fused FP8 W13 + clamped SwiGLU (actively hits clamp at swiglu_limit = 4.0).
        for &m in &[1usize, 5, 6] {
            let n = 64usize;
            let k = 128usize;
            let limit = 4.0f32;
            let a_host: Vec<u16> = (0..m * k)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.75 + 0.25)).to_bits())
                .collect();
            let w1_host: Vec<u8> = (0..n * k).map(|_| random_valid_e4m3(&mut rng)).collect();
            let w3_host: Vec<u8> = (0..n * k).map(|_| random_valid_e4m3(&mut rng)).collect();
            let s1_host: Vec<u8> = (0..(n / 32) * (k / 32))
                .map(|_| 119u8 + u8::try_from(rng.next_usize(4)).expect("scale fits u8"))
                .collect();
            let s3_host: Vec<u8> = (0..(n / 32) * (k / 32))
                .map(|_| 119u8 + u8::try_from(rng.next_usize(4)).expect("scale fits u8"))
                .collect();

            let mut expected = vec![0.0f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut gate = 0.0f64;
                    let mut up = 0.0f64;
                    for blk in 0..(k / 32) {
                        let sc1 = ue8m0_scale(s1_host[(c / 32) * (k / 32) + blk]);
                        let sc3 = ue8m0_scale(s3_host[(c / 32) * (k / 32) + blk]);
                        let mut b1 = 0.0f64;
                        let mut b3 = 0.0f64;
                        for j in 0..32 {
                            let act_v = f64::from(bf16::from_bits(a_host[r * k + blk * 32 + j]).to_f32());
                            b1 += act_v * decode_e4m3fn(w1_host[c * k + blk * 32 + j]);
                            b3 += act_v * decode_e4m3fn(w3_host[c * k + blk * 32 + j]);
                        }
                        gate += b1 * sc1;
                        up += b3 * sc3;
                    }
                    expected[r * n + c] = clamped_swiglu_f64(gate, up, f64::from(limit));
                }
            }

            let a_dev = DeviceBuf::from_slice(&a_host, &stream).expect("a_dev");
            let w1_dev = DeviceBuf::from_slice(&w1_host, &stream).expect("w1_dev");
            let s1_dev = DeviceBuf::from_slice(&s1_host, &stream).expect("s1_dev");
            let w3_dev = DeviceBuf::from_slice(&w3_host, &stream).expect("w3_dev");
            let s3_dev = DeviceBuf::from_slice(&s3_host, &stream).expect("s3_dev");
            let mut out_dev = DeviceBuf::<u16>::alloc(m * n).expect("out_dev");
            check_cuda(
                // SAFETY: all device buffers are owned and outlive the stream sync below.
                unsafe {
                    ffi::ds_fp8_w13_swiglu_bf16(
                        a_dev.as_ptr(),
                        w1_dev.as_ptr(),
                        s1_dev.as_ptr(),
                        w3_dev.as_ptr(),
                        s3_dev.as_ptr(),
                        out_dev.as_mut_ptr(),
                        d32(m),
                        d32(n),
                        d32(k),
                        limit,
                        stream.raw(),
                    )
                },
                "fp8_w13_swiglu_diff",
            )
            .expect("launch fp8_w13_swiglu");
            let mut got = vec![0u16; m * n];
            out_dev.copy_to_host(&mut got, &stream).expect("d2h");
            stream.sync().expect("sync");
            assert_bf16_close(&format!("fp8_w13_swiglu_m{m}"), &got, &expected, 3.0e-2, 2.0e-1);
        }

        // 3. Fused Hyper-Connections Pre + RMSNorm (specialized D=5120 and generic D=256, plus zero-row edge).
        for &(m, dim) in &[(3usize, 5120usize), (5, 256)] {
            let hc_mult = 4usize;
            let eps = 1e-20f32;
            let mut x_hc: Vec<u16> = (0..m * hc_mult * dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 2.0)).to_bits())
                .collect();
            // Force token 1 to all zeros to verify eps stability (no NaN/Inf).
            for slot in 0..hc_mult {
                for d in 0..dim {
                    x_hc[(hc_mult + slot) * dim + d] = 0u16;
                }
            }
            let pre_mix: Vec<f32> = (0..m * hc_mult)
                .map(|_| nar32(rng.next_f64_signed() * 0.8 + 0.25))
                .collect();
            let weight: Vec<u16> = (0..dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.5 + 1.0)).to_bits())
                .collect();

            let mut expected = vec![0.0f64; m * dim];
            for t in 0..m {
                let mut mixed = vec![0.0f64; dim];
                let mut sum_sq = 0.0f64;
                for d in 0..dim {
                    let mut v = 0.0f64;
                    for s in 0..hc_mult {
                        let x = f64::from(bf16::from_bits(x_hc[(t * hc_mult + s) * dim + d]).to_f32());
                        v += x * f64::from(pre_mix[t * hc_mult + s]);
                    }
                    mixed[d] = v;
                    sum_sq += v * v;
                }
                let inv_rms = (sum_sq / f64_of(dim) + f64::from(eps)).sqrt().recip();
                for d in 0..dim {
                    let w = f64::from(bf16::from_bits(weight[d]).to_f32());
                    expected[t * dim + d] = mixed[d] * inv_rms * w;
                }
            }

            let x_dev = DeviceBuf::from_slice(&x_hc, &stream).expect("x_dev");
            let pm_dev = DeviceBuf::from_slice(&pre_mix, &stream).expect("pm_dev");
            let w_dev = DeviceBuf::from_slice(&weight, &stream).expect("w_dev");
            let mut out_dev = DeviceBuf::<u16>::alloc(m * dim).expect("out_dev");
            check_cuda(
                // SAFETY: all device buffers are owned and outlive the stream sync below.
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_bf16(
                        x_dev.as_ptr(),
                        pm_dev.as_ptr(),
                        w_dev.as_ptr(),
                        out_dev.as_mut_ptr(),
                        d32(m),
                        d32(dim),
                        d32(hc_mult),
                        eps,
                        stream.raw(),
                    )
                },
                "hc_pre_rmsnorm_diff",
            )
            .expect("launch hc_pre_rmsnorm");
            let mut got = vec![0u16; m * dim];
            out_dev.copy_to_host(&mut got, &stream).expect("d2h");
            stream.sync().expect("sync");
            assert_bf16_close(&format!("hc_pre_rmsnorm_{m}x{dim}"), &got, &expected, 2.5e-2, 3.0e-2);
        }

        // 4. Randomized Sparse MLA Attention with RoPE + Dual KV + active attn_sink + masked slots
        //    covering split-KV decode (m=2), causal-window prefill (m=35, comp=null), and fused prefill TC (m=35, dual).
        let n_heads = 64usize;
        let head_dim = 512usize;
        let rope_dim = 64usize;
        let window_size = 64usize;
        let max_comp_len = 64usize;
        let softmax_scale = 1.0f32 / (512.0f32).sqrt();
        let cos_sin_host = precompute_yarn_cos_sin(rope_dim, 128, 0, 10000.0, 1.0, 32.0, 1.0);
        let cos_sin_dev = DeviceBuf::from_slice(&cos_sin_host, &stream).expect("cos_sin_dev");
        let sink_host: Vec<f32> = (0..n_heads)
            .map(|h| if h % 3 == 0 { 0.35 } else { -2.5 + nar32(rng.next_f64_signed()) })
            .collect();
        let sink_dev = DeviceBuf::from_slice(&sink_host, &stream).expect("sink_dev");

        // Shared 2-slot win_kv and comp_kv tables
        let n_slots = 2usize;
        let win_kv_host: Vec<u16> = (0..n_slots * window_size * head_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.5)).to_bits())
            .collect();
        let comp_kv_host: Vec<u16> = (0..n_slots * max_comp_len * head_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.5)).to_bits())
            .collect();
        let win_kv_dev = DeviceBuf::from_slice(&win_kv_host, &stream).expect("win_kv_dev");
        let comp_kv_dev = DeviceBuf::from_slice(&comp_kv_host, &stream).expect("comp_kv_dev");

        for &(label, m, topk, use_comp) in &[
            ("mla_splitkv_dual", 2usize, 64usize, true),
            ("mla_causal_win_only", 35, 48, false),
            ("mla_fused_prefill_dual", 35, 64, true),
        ] {
            let q_host: Vec<u16> = (0..m * n_heads * head_dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.5)).to_bits())
                .collect();
            let seq_slots_host: Vec<i32> = if use_comp {
                (0..m).map(|t| d32(t % n_slots)).collect()
            } else {
                // Causal-window kernel expects contiguous positions within a single sequence slot.
                vec![0i32; m]
            };
            let pos_ids_host: Vec<i32> = if use_comp {
                (0..m).map(|t| d32(10 + t)).collect()
            } else {
                (0..m).map(|t| d32(16 + t)).collect()
            };
            let mut idxs_host = vec![-1i32; m * topk];
            for t in 0..m {
                if use_comp {
                    for j in 0..topk {
                        if j % 9 == 0 {
                            idxs_host[t * topk + j] = -1;
                        } else if j % 2 == 0 {
                            idxs_host[t * topk + j] = d32(rng.next_usize(window_size));
                        } else {
                            idxs_host[t * topk + j] = d32(window_size + rng.next_usize(max_comp_len));
                        }
                    }
                } else {
                    // Causal sliding window into ring of size window_size: [p - k + 1 ..= p] mod window_size.
                    let p = uz(pos_ids_host[t]);
                    let start = (p + 1).saturating_sub(topk);
                    for (j, kp) in (start..=p).enumerate() {
                        idxs_host[t * topk + j] = d32(kp % window_size);
                    }
                }
            }

            let q_dev = DeviceBuf::from_slice(&q_host, &stream).expect("q_dev");
            let slots_dev = DeviceBuf::from_slice(&seq_slots_host, &stream).expect("slots_dev");
            let pos_dev = DeviceBuf::from_slice(&pos_ids_host, &stream).expect("pos_dev");
            let idxs_dev = DeviceBuf::from_slice(&idxs_host, &stream).expect("idxs_dev");
            let mut o_dev = DeviceBuf::<u16>::alloc(m * n_heads * head_dim).expect("o_dev");

            check_cuda(
                // SAFETY: all device buffers are owned and outlive the stream sync below.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_bf16(
                        q_dev.as_ptr(),
                        win_kv_dev.as_ptr(),
                        if use_comp { comp_kv_dev.as_ptr() } else { std::ptr::null() },
                        slots_dev.as_ptr(),
                        sink_dev.as_ptr(),
                        idxs_dev.as_ptr(),
                        cos_sin_dev.as_ptr(),
                        pos_dev.as_ptr(),
                        o_dev.as_mut_ptr(),
                        d32(m),
                        d32(n_heads),
                        d32(head_dim),
                        d32(rope_dim),
                        d32(window_size),
                        d32(max_comp_len),
                        d32(topk),
                        softmax_scale,
                        stream.raw(),
                    )
                },
                label,
            )
            .expect("launch mla");
            let mut o_got = vec![0u16; m * n_heads * head_dim];
            o_dev.copy_to_host(&mut o_got, &stream).expect("d2h");
            stream.sync().expect("sync");

            // Check a stratified set of (token, head) pairs against exact FP64 CPU reference
            // (covers start, middle, and tail tokens + warp-group boundaries across heads).
            let check_tokens: Vec<usize> = if m <= 2 { vec![0, m - 1] } else { vec![0, 15, 16, m - 1] };
            let check_heads: [usize; 6] = [0, 7, 15, 16, 39, 63];
            for &t in &check_tokens {
                let pos = uz(pos_ids_host[t]);
                let slot = uz(seq_slots_host[t]);
                let cs = &cos_sin_host[pos * rope_dim..(pos + 1) * rope_dim];
                for &h in &check_heads {
                    let q_slice = &q_host[(t * n_heads + h) * head_dim..(t * n_heads + h + 1) * head_dim];
                    let mut q_rot = [0.0f64; 512];
                    for d in 0..(head_dim - rope_dim) {
                        q_rot[d] = f64::from(bf16::from_bits(q_slice[d]).to_f32());
                    }
                    let rope_off = head_dim - rope_dim;
                    for p in 0..(rope_dim / 2) {
                        let x = f64::from(bf16::from_bits(q_slice[rope_off + 2 * p]).to_f32());
                        let y = f64::from(bf16::from_bits(q_slice[rope_off + 2 * p + 1]).to_f32());
                        let c = f64::from(cs[2 * p]);
                        let s = f64::from(cs[2 * p + 1]);
                        q_rot[rope_off + 2 * p] = f64::from(bf16::from_f32(nar32(x * c - y * s)).to_f32());
                        q_rot[rope_off + 2 * p + 1] = f64::from(bf16::from_f32(nar32(x * s + y * c)).to_f32());
                    }

                    let mut scores = Vec::with_capacity(topk);
                    let mut kv_ptrs: Vec<&[u16]> = Vec::with_capacity(topk);
                    let mut max_s = f64::NEG_INFINITY;
                    for j in 0..topk {
                        let raw_idx = idxs_host[t * topk + j];
                        if raw_idx < 0 {
                            continue;
                        }
                        let idx = uz(raw_idx);
                        let kv_row = if idx < window_size {
                            let base = (slot * window_size + idx) * head_dim;
                            &win_kv_host[base..base + head_dim]
                        } else {
                            let cidx = idx - window_size;
                            let base = (slot * max_comp_len + cidx) * head_dim;
                            &comp_kv_host[base..base + head_dim]
                        };
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            dot += q_rot[d] * f64::from(bf16::from_bits(kv_row[d]).to_f32());
                        }
                        let sc = dot * f64::from(softmax_scale);
                        if sc > max_s {
                            max_s = sc;
                        }
                        scores.push(sc);
                        kv_ptrs.push(kv_row);
                    }
                    let mut sum_exp = (f64::from(sink_host[h]) - max_s).exp();
                    let mut out_f64 = [0.0f64; 512];
                    for (sc, kv_row) in scores.iter().zip(&kv_ptrs) {
                        let w = (sc - max_s).exp();
                        sum_exp += w;
                        for d in 0..head_dim {
                            out_f64[d] += w * f64::from(bf16::from_bits(kv_row[d]).to_f32());
                        }
                    }
                    for v in &mut out_f64 {
                        *v /= sum_exp;
                    }
                    // Inverse RoPE on output dims 448..511
                    for p in 0..(rope_dim / 2) {
                        let x = out_f64[rope_off + 2 * p];
                        let y = out_f64[rope_off + 2 * p + 1];
                        let c = f64::from(cs[2 * p]);
                        let s = f64::from(cs[2 * p + 1]);
                        out_f64[rope_off + 2 * p] = x * c + y * s;
                        out_f64[rope_off + 2 * p + 1] = -x * s + y * c;
                    }

                    let got_slice = &o_got[(t * n_heads + h) * head_dim..(t * n_heads + h + 1) * head_dim];
                    assert_bf16_close(&format!("{label}_t{t}_h{h}"), got_slice, &out_f64, 3.0e-2, 2.5e-2);
                }
            }
        }

        // 5. Randomized Routed MXFP4 MoE (M=1 deterministic partials & M=5 grouped, mixed HBM + Grace UVA).
        let hidden = 512usize;
        let inter = 256usize;
        let n_experts = 6usize;
        let topk = 3usize;
        let limit = 6.0f32;

        let mut experts_host = Vec::with_capacity(n_experts);
        let mut hbm_keep = Vec::new();
        let mut uva_keep = Vec::new();
        let mut ptrs_host = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let w1: Vec<u8> = (0..inter * (hidden / 2)).map(|_| rng.next_u8()).collect();
            let w1s: Vec<u8> = (0..inter * (hidden / 32))
                .map(|_| 120u8 + u8::try_from(rng.next_usize(5)).expect("scale fits u8"))
                .collect();
            let w2: Vec<u8> = (0..hidden * (inter / 2)).map(|_| rng.next_u8()).collect();
            let w2s: Vec<u8> = (0..hidden * (inter / 32))
                .map(|_| 120u8 + u8::try_from(rng.next_usize(5)).expect("scale fits u8"))
                .collect();
            let w3: Vec<u8> = (0..inter * (hidden / 2)).map(|_| rng.next_u8()).collect();
            let w3s: Vec<u8> = (0..inter * (hidden / 32))
                .map(|_| 120u8 + u8::try_from(rng.next_usize(5)).expect("scale fits u8"))
                .collect();
            if e % 2 == 0 {
                let d1 = DeviceBuf::from_slice(&w1, &stream).expect("w1");
                let d1s = DeviceBuf::from_slice(&w1s, &stream).expect("w1s");
                let d2 = DeviceBuf::from_slice(&w2, &stream).expect("w2");
                let d2s = DeviceBuf::from_slice(&w2s, &stream).expect("w2s");
                let d3 = DeviceBuf::from_slice(&w3, &stream).expect("w3");
                let d3s = DeviceBuf::from_slice(&w3s, &stream).expect("w3s");
                ptrs_host.push(ffi::DsMxfp4ExpertPtrs {
                    w1: d1.as_ptr(),
                    w1_scale: d1s.as_ptr(),
                    w2: d2.as_ptr(),
                    w2_scale: d2s.as_ptr(),
                    w3: d3.as_ptr(),
                    w3_scale: d3s.as_ptr(),
                    is_hbm: 1,
                });
                hbm_keep.extend([d1, d1s, d2, d2s, d3, d3s]);
            } else {
                let u1 = UvaPinnedBuf::from_slice(&w1).expect("u1");
                let u1s = UvaPinnedBuf::from_slice(&w1s).expect("u1s");
                let u2 = UvaPinnedBuf::from_slice(&w2).expect("u2");
                let u2s = UvaPinnedBuf::from_slice(&w2s).expect("u2s");
                let u3 = UvaPinnedBuf::from_slice(&w3).expect("u3");
                let u3s = UvaPinnedBuf::from_slice(&w3s).expect("u3s");
                ptrs_host.push(ffi::DsMxfp4ExpertPtrs {
                    w1: u1.as_ptr(),
                    w1_scale: u1s.as_ptr(),
                    w2: u2.as_ptr(),
                    w2_scale: u2s.as_ptr(),
                    w3: u3.as_ptr(),
                    w3_scale: u3s.as_ptr(),
                    is_hbm: 0,
                });
                uva_keep.extend([u1, u1s, u2, u2s, u3, u3s]);
            }
            experts_host.push(ExpertHost { w1, w1s, w2, w2s, w3, w3s });
        }
        stream.sync().expect("sync experts");
        let ptrs_dev = DeviceBuf::from_slice(&ptrs_host, &stream).expect("ptrs_dev");

        for &m in &[1usize, 5] {
            let a_host: Vec<u16> = (0..m * hidden)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.6)).to_bits())
                .collect();
            let mut routes_host = Vec::with_capacity(m * topk);
            let mut rweights_host = Vec::with_capacity(m * topk);
            for t in 0..m {
                // Distinct experts per token, overlapping across tokens, leaving expert 5 unused on M=1.
                for s in 0..topk {
                    routes_host.push(d32((t + s * 2) % n_experts));
                    rweights_host.push(nar32(0.2 + 0.3 * f64_of(s)));
                }
            }

            let mut expected = vec![0.0f64; m * hidden];
            for t in 0..m {
                for s in 0..topk {
                    let e = uz(routes_host[t * topk + s]);
                    let rw = f64::from(rweights_host[t * topk + s]);
                    let eh = &experts_host[e];
                    let mut act = vec![0.0f64; inter];
                    for r in 0..inter {
                        let mut g = 0.0f64;
                        let mut u = 0.0f64;
                        for blk in 0..(hidden / 32) {
                            let sc1 = ue8m0_scale(eh.w1s[r * (hidden / 32) + blk]);
                            let sc3 = ue8m0_scale(eh.w3s[r * (hidden / 32) + blk]);
                            let mut b1 = 0.0f64;
                            let mut b3 = 0.0f64;
                            for j in 0..16 {
                                let a0 = f64::from(bf16::from_bits(a_host[t * hidden + blk * 32 + 2 * j]).to_f32());
                                let a1 = f64::from(bf16::from_bits(a_host[t * hidden + blk * 32 + 2 * j + 1]).to_f32());
                                let p1 = eh.w1[r * (hidden / 2) + blk * 16 + j];
                                let p3 = eh.w3[r * (hidden / 2) + blk * 16 + j];
                                b1 += a0 * decode_e2m1(p1 & 0x0F) + a1 * decode_e2m1(p1 >> 4);
                                b3 += a0 * decode_e2m1(p3 & 0x0F) + a1 * decode_e2m1(p3 >> 4);
                            }
                            g += b1 * sc1;
                            u += b3 * sc3;
                        }
                        act[r] = clamped_swiglu_f64(g, u, f64::from(limit)) * rw;
                    }
                    for h_i in 0..hidden {
                        let mut acc = 0.0f64;
                        for blk in 0..(inter / 32) {
                            let sc2 = ue8m0_scale(eh.w2s[h_i * (inter / 32) + blk]);
                            let mut b2 = 0.0f64;
                            for j in 0..16 {
                                let p2 = eh.w2[h_i * (inter / 2) + blk * 16 + j];
                                b2 += act[blk * 32 + 2 * j] * decode_e2m1(p2 & 0x0F)
                                    + act[blk * 32 + 2 * j + 1] * decode_e2m1(p2 >> 4);
                            }
                            acc += b2 * sc2;
                        }
                        expected[t * hidden + h_i] += acc;
                    }
                }
            }

            let a_dev = DeviceBuf::from_slice(&a_host, &stream).expect("a_dev");
            let idx_dev = DeviceBuf::from_slice(&routes_host, &stream).expect("idx_dev");
            let wt_dev = DeviceBuf::from_slice(&rweights_host, &stream).expect("wt_dev");
            let mut act_dev = DeviceBuf::<u16>::alloc(m * topk * inter).expect("act_dev");
            let mut out_f32_dev = DeviceBuf::<f32>::alloc(m * hidden).expect("out_f32_dev");
            out_f32_dev.zero_async(&stream).expect("zero out_f32");
            let mut partial_dev = DeviceBuf::<f32>::alloc(topk * hidden).expect("partial_dev");
            let mut group_ws_dev = DeviceBuf::<i32>::alloc(4096).expect("group_ws");
            check_cuda(
                // SAFETY: all device/UVA buffers are owned and outlive the stream sync below.
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        a_dev.as_ptr(),
                        ptrs_dev.as_ptr(),
                        idx_dev.as_ptr(),
                        wt_dev.as_ptr(),
                        act_dev.as_mut_ptr(),
                        out_f32_dev.as_mut_ptr(),
                        partial_dev.as_mut_ptr(),
                        group_ws_dev.as_mut_ptr(),
                        std::ptr::null_mut(),
                        d32(m),
                        d32(topk),
                        d32(n_experts),
                        d32(hidden),
                        d32(inter),
                        limit,
                        stream.raw(),
                    )
                },
                "moe_grouped_diff",
            )
            .expect("launch moe_grouped");
            let mut got_f32 = vec![0.0f32; m * hidden];
            out_f32_dev.copy_to_host(&mut got_f32, &stream).expect("d2h");
            stream.sync().expect("sync");
            for (i, (&g, &e)) in got_f32.iter().zip(&expected).enumerate() {
                let gf = f64::from(g);
                assert!(gf.is_finite(), "moe_m{m}: non-finite at {i}: got={gf}, exp={e}");
                let err = (gf - e).abs();
                let bound = 0.08 + 3.0e-2 * e.abs();
                assert!(
                    err <= bound,
                    "moe_m{m}: mismatch at {i}: got={gf:.6}, exp={e:.6}, err={err:.6} > bound={bound:.6}"
                );
            }
        }
        drop(hbm_keep);
        drop(uva_keep);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end differential parity check for all three DeepInfer quantized KV formats (SWA MXFP8, Main FP4-E4M3, Indexer MXFP4)"
    )]
    fn gb300_deepinfer_qkv_fp4_mxfp8_differential() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");
        let mut rng = SplitMix64(0x41F1_A540_D3E9_1F04);

        let head_dim = 512usize;
        let idx_dim = 128usize;
        let rope_dim = 64usize;
        let n_heads = 64usize;
        let n_idx_heads = 32usize;
        let window_size = 64usize;
        let max_comp_len = 640usize; // > index_topk (512) to test full Lightning Indexer scoring!
        let cos_sin_host = precompute_yarn_cos_sin(rope_dim, 1024, 0, 10000.0, 1.0, 32.0, 1.0);
        let cos_sin_dev = DeviceBuf::from_slice(&cos_sin_host, &stream).expect("cos_sin");

        // 1. SWA Window KV MXFP8 (528 B/tok) writer + prepare/commit ring copy vs BF16 reference.
        let n_win_toks = 40usize;
        let src_kv_host: Vec<u16> = (0..n_win_toks * head_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 2.0)).to_bits())
            .collect();
        let kv_norm_w: Vec<u16> = (0..head_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.4 + 1.0)).to_bits())
            .collect();
        let win_pos: Vec<i32> = (0..n_win_toks).map(d32).collect();
        let win_slots = vec![0i32; n_win_toks];
        let src_kv_dev = DeviceBuf::from_slice(&src_kv_host, &stream).expect("src_kv");
        let kv_nw_dev = DeviceBuf::from_slice(&kv_norm_w, &stream).expect("kv_nw");
        let win_pos_dev = DeviceBuf::from_slice(&win_pos, &stream).expect("win_pos");
        let win_slots_dev = DeviceBuf::from_slice(&win_slots, &stream).expect("win_slots");

        let mut win_bf16_dev = DeviceBuf::<u16>::alloc(window_size * head_dim).expect("win_bf16");
        win_bf16_dev.zero_async(&stream).expect("zero win_bf16");
        let mut win_qkv_dev = DeviceBuf::<u8>::alloc(window_size * WIN_KV_BYTES).expect("win_qkv");
        win_qkv_dev.zero_async(&stream).expect("zero win_qkv");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_kv_norm_rope_scatter_strided_bf16(
                    src_kv_dev.as_ptr(),
                    d32(head_dim),
                    kv_nw_dev.as_ptr(),
                    cos_sin_dev.as_ptr(),
                    win_pos_dev.as_ptr(),
                    win_slots_dev.as_ptr(),
                    win_bf16_dev.as_mut_ptr(),
                    d32(window_size),
                    d32(n_win_toks),
                    d32(head_dim),
                    d32(rope_dim),
                    1e-20,
                    stream.raw(),
                )
            },
            "win_bf16_scatter",
        )
        .expect("win_bf16_scatter");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                    src_kv_dev.as_ptr(),
                    d32(head_dim),
                    kv_nw_dev.as_ptr(),
                    cos_sin_dev.as_ptr(),
                    win_pos_dev.as_ptr(),
                    win_slots_dev.as_ptr(),
                    win_qkv_dev.as_mut_ptr(),
                    d32(window_size),
                    d32(n_win_toks),
                    d32(head_dim),
                    d32(rope_dim),
                    1e-20,
                    stream.raw(),
                )
            },
            "win_mxfp8_scatter",
        )
        .expect("win_mxfp8_scatter");

        // Verify prepare/commit round-trip on MXFP8 ring (528 B/tok).
        let mut pref_ring_dev = DeviceBuf::<u8>::alloc(128 * WIN_KV_BYTES).expect("pref_ring");
        pref_ring_dev.zero_async(&stream).expect("zero pref_ring");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_prefill_window_kv_prepare_mxfp8(
                    win_qkv_dev.as_ptr(),
                    pref_ring_dev.as_mut_ptr(),
                    d32(n_win_toks),
                    d32(n_win_toks),
                    d32(window_size),
                    128,
                    stream.raw(),
                )
            },
            "prepare_mxfp8",
        )
        .expect("prepare_mxfp8");
        let mut win_qkv_rt_dev = DeviceBuf::<u8>::alloc(window_size * WIN_KV_BYTES).expect("win_rt");
        win_qkv_rt_dev.zero_async(&stream).expect("zero win_rt");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_prefill_window_kv_commit_mxfp8(
                    pref_ring_dev.as_ptr(),
                    win_qkv_rt_dev.as_mut_ptr(),
                    0,
                    d32(n_win_toks),
                    128,
                    d32(window_size),
                    stream.raw(),
                )
            },
            "commit_mxfp8",
        )
        .expect("commit_mxfp8");

        let mut win_bf16_host = vec![0u16; window_size * head_dim];
        let mut win_qkv_host = vec![0u8; window_size * WIN_KV_BYTES];
        let mut win_qkv_rt_host = vec![0u8; window_size * WIN_KV_BYTES];
        win_bf16_dev.copy_to_host(&mut win_bf16_host, &stream).expect("d2h win_bf16");
        win_qkv_dev.copy_to_host(&mut win_qkv_host, &stream).expect("d2h win_qkv");
        win_qkv_rt_dev.copy_to_host(&mut win_qkv_rt_host, &stream).expect("d2h win_rt");
        stream.sync().expect("sync win");
        assert_eq!(
            &win_qkv_host[..n_win_toks * WIN_KV_BYTES],
            &win_qkv_rt_host[..n_win_toks * WIN_KV_BYTES],
            "MXFP8 prepare/commit ring copy mismatch"
        );
        // Check dequantized MXFP8 window KV closely matches BF16 window KV (cosine > 0.998).
        let mut dot_win = 0.0f64;
        let mut norm_win_q = 0.0f64;
        let mut norm_win_ref = 0.0f64;
        for t in 0..n_win_toks {
            let row = &win_qkv_host[t * WIN_KV_BYTES..(t + 1) * WIN_KV_BYTES];
            for d in 0..head_dim {
                let b_val = f64::from(bf16::from_bits(win_bf16_host[t * head_dim + d]).to_f32());
                let q_val = decode_e4m3fn(row[d]) * ue8m0_scale(row[512 + (d / 32)]);
                dot_win += b_val * q_val;
                norm_win_q += q_val * q_val;
                norm_win_ref += b_val * b_val;
            }
        }
        let cos_win = dot_win / (norm_win_q.sqrt() * norm_win_ref.sqrt());
        assert!(cos_win > 0.998, "SWA MXFP8 cosine vs BF16 too low: {cos_win:.6}");

        // 2. Compressed Main KV (FP4-E4M3, 288 B/tok) + Indexer K (MXFP4, 68 B/tok) append & scoring.
        let n_comp = 580usize; // > 512 so full Lightning Indexer scoring triggers!
        let idx_k_raw: Vec<f32> = (0..n_comp * idx_dim)
            .map(|_| nar32(rng.next_f64_signed() * 1.5))
            .collect();
        let idx_k_nw: Vec<u16> = (0..idx_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.3 + 1.0)).to_bits())
            .collect();
        let comp_latent_host: Vec<u16> = (0..n_comp * head_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 1.5)).to_bits())
            .collect();
        let comp_pos: Vec<i32> = (0..n_comp).map(d32).collect();
        let comp_slots = vec![0i32; n_comp];

        let idx_k_raw_dev = DeviceBuf::from_slice(&idx_k_raw, &stream).expect("idx_k_raw");
        let idx_k_nw_dev = DeviceBuf::from_slice(&idx_k_nw, &stream).expect("idx_k_nw");
        let comp_lat_dev = DeviceBuf::from_slice(&comp_latent_host, &stream).expect("comp_lat");
        let comp_pos_dev = DeviceBuf::from_slice(&comp_pos, &stream).expect("comp_pos");
        let comp_slots_dev = DeviceBuf::from_slice(&comp_slots, &stream).expect("comp_slots");

        let mut idx_bf16_dev = DeviceBuf::<u16>::alloc(max_comp_len * idx_dim).expect("idx_bf16");
        let mut comp_bf16_dev = DeviceBuf::<u16>::alloc(max_comp_len * head_dim).expect("comp_bf16");
        let mut idx_fp4_dev = DeviceBuf::<u8>::alloc(max_comp_len * INDEX_K_BYTES).expect("idx_fp4");
        let mut comp_fp4_dev = DeviceBuf::<u8>::alloc(max_comp_len * COMP_KV_BYTES).expect("comp_fp4");
        idx_bf16_dev.zero_async(&stream).expect("zero");
        comp_bf16_dev.zero_async(&stream).expect("zero");
        idx_fp4_dev.zero_async(&stream).expect("zero");
        comp_fp4_dev.zero_async(&stream).expect("zero");

        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_indexer_append_k_and_rope_latent_bf16(
                    idx_k_raw_dev.as_ptr(),
                    idx_k_nw_dev.as_ptr(),
                    comp_lat_dev.as_ptr(),
                    cos_sin_dev.as_ptr(),
                    comp_pos_dev.as_ptr(),
                    comp_slots_dev.as_ptr(),
                    idx_bf16_dev.as_mut_ptr(),
                    comp_bf16_dev.as_mut_ptr(),
                    d32(max_comp_len),
                    d32(n_comp),
                    1,
                    d32(head_dim),
                    d32(idx_dim),
                    d32(rope_dim),
                    1e-20,
                    stream.raw(),
                )
            },
            "append_bf16",
        )
        .expect("append_bf16");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_indexer_append_k_and_rope_latent_fp4(
                    idx_k_raw_dev.as_ptr(),
                    idx_k_nw_dev.as_ptr(),
                    comp_lat_dev.as_ptr(),
                    cos_sin_dev.as_ptr(),
                    comp_pos_dev.as_ptr(),
                    comp_slots_dev.as_ptr(),
                    idx_fp4_dev.as_mut_ptr(),
                    comp_fp4_dev.as_mut_ptr(),
                    d32(max_comp_len),
                    d32(n_comp),
                    1,
                    d32(head_dim),
                    d32(idx_dim),
                    d32(rope_dim),
                    1e-20,
                    stream.raw(),
                )
            },
            "append_fp4",
        )
        .expect("append_fp4");

        // Verify dequantized FP4 compress_kv & MXFP4 index_k fidelity vs BF16 (cosine > 0.96).
        let mut comp_bf16_host = vec![0u16; max_comp_len * head_dim];
        let mut comp_fp4_host = vec![0u8; max_comp_len * COMP_KV_BYTES];
        let mut idx_bf16_host = vec![0u16; max_comp_len * idx_dim];
        let mut idx_fp4_host = vec![0u8; max_comp_len * INDEX_K_BYTES];
        comp_bf16_dev.copy_to_host(&mut comp_bf16_host, &stream).expect("d2h");
        comp_fp4_dev.copy_to_host(&mut comp_fp4_host, &stream).expect("d2h");
        idx_bf16_dev.copy_to_host(&mut idx_bf16_host, &stream).expect("d2h");
        idx_fp4_dev.copy_to_host(&mut idx_fp4_host, &stream).expect("d2h");
        stream.sync().expect("sync append");

        let (mut dot_comp, mut norm_comp_q, mut norm_comp_ref) = (0.0f64, 0.0f64, 0.0f64);
        for t in 0..32 {
            let row = &comp_fp4_host[t * COMP_KV_BYTES..(t + 1) * COMP_KV_BYTES];
            for d in 0..head_dim {
                let b_val = f64::from(bf16::from_bits(comp_bf16_host[t * head_dim + d]).to_f32());
                let packed = row[d / 2];
                let nib = if (d & 1) == 0 { packed & 0x0F } else { packed >> 4 };
                let q_val = decode_e2m1(nib) * decode_e4m3fn(row[256 + (d / 16)]);
                dot_comp += b_val * q_val;
                norm_comp_q += q_val * q_val;
                norm_comp_ref += b_val * b_val;
            }
        }
        let cos_comp = dot_comp / (norm_comp_q.sqrt() * norm_comp_ref.sqrt());
        assert!(cos_comp > 0.96, "Main KV FP4-E4M3 cosine vs BF16 too low: {cos_comp:.6}");

        let (mut dot_idx, mut norm_idx_q, mut norm_idx_ref) = (0.0f64, 0.0f64, 0.0f64);
        for t in 0..32 {
            let row = &idx_fp4_host[t * INDEX_K_BYTES..(t + 1) * INDEX_K_BYTES];
            for d in 0..idx_dim {
                let b_val = f64::from(bf16::from_bits(idx_bf16_host[t * idx_dim + d]).to_f32());
                let packed = row[d / 2];
                let nib = if (d & 1) == 0 { packed & 0x0F } else { packed >> 4 };
                let q_val = decode_e2m1(nib) * ue8m0_scale(row[64 + (d / 32)]);
                dot_idx += b_val * q_val;
                norm_idx_q += q_val * q_val;
                norm_idx_ref += b_val * b_val;
            }
        }
        let cos_idx = dot_idx / (norm_idx_q.sqrt() * norm_idx_ref.sqrt());
        assert!(cos_idx > 0.94, "Indexer K MXFP4 cosine vs BF16 too low: {cos_idx:.6}");

        // 3. Test Lightning Indexer scoring over MXFP4 index_k across M=1 (tc_32x128), M=4 (qtiled),
        //    and M=32 (tc5_shared_m128n256) against exact FP64 reference on dequantized MXFP4 keys!
        for &m_idx in &[1usize, 4, 32] {
            let q_idx_host: Vec<u16> = (0..m_idx * n_idx_heads * idx_dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.5)).to_bits())
                .collect();
            let w_idx_host: Vec<f32> = (0..m_idx * n_idx_heads)
                .map(|_| nar32(rng.next_f64_signed().abs() * 0.5 + 0.1))
                .collect();
            let q_pos: Vec<i32> = (0..m_idx).map(|t| d32(n_comp - 1 - (t % 8))).collect();
            let q_slots = vec![0i32; m_idx];

            let q_idx_dev = DeviceBuf::from_slice(&q_idx_host, &stream).expect("q_idx");
            let w_idx_dev = DeviceBuf::from_slice(&w_idx_host, &stream).expect("w_idx");
            let q_pos_dev = DeviceBuf::from_slice(&q_pos, &stream).expect("q_pos");
            let q_slots_dev = DeviceBuf::from_slice(&q_slots, &stream).expect("q_slots");
            let mut scores_dev = DeviceBuf::<f32>::alloc(m_idx * max_comp_len).expect("scores");
            scores_dev.zero_async(&stream).expect("zero scores");
            let mut topk_dev = DeviceBuf::<i32>::alloc(m_idx * (window_size + 512)).expect("topk");

            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_indexer_score_topk_candidates_ring_fp4(
                        q_idx_dev.as_ptr(),
                        w_idx_dev.as_ptr(),
                        idx_fp4_dev.as_ptr(),
                        q_pos_dev.as_ptr(),
                        q_slots_dev.as_ptr(),
                        scores_dev.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        topk_dev.as_mut_ptr(),
                        d32(m_idx),
                        d32(window_size),
                        d32(window_size),
                        512,
                        1,
                        d32(max_comp_len),
                        0,
                        0,
                        8,
                        0,
                        d32(n_idx_heads),
                        d32(idx_dim),
                        stream.raw(),
                    )
                },
                "indexer_score_fp4",
            )
            .expect("indexer_score_fp4");

            let mut gpu_scores = vec![0.0f32; m_idx * max_comp_len];
            scores_dev.copy_to_host(&mut gpu_scores, &stream).expect("d2h scores");
            stream.sync().expect("sync scores");

            // Check token 0's first 32 compressed key scores against exact FP64 on dequantized MXFP4!
            let scale = 1.0f64 / 64.0;
            for key_t in 0..32 {
                let row = &idx_fp4_host[key_t * INDEX_K_BYTES..(key_t + 1) * INDEX_K_BYTES];
                let mut k_f64 = [0.0f64; 128];
                for d in 0..idx_dim {
                    let packed = row[d / 2];
                    let nib = if (d & 1) == 0 { packed & 0x0F } else { packed >> 4 };
                    k_f64[d] = decode_e2m1(nib) * ue8m0_scale(row[64 + (d / 32)]);
                }
                let mut expected_sc = 0.0f64;
                for h in 0..n_idx_heads {
                    let mut dot = 0.0f64;
                    for d in 0..idx_dim {
                        dot += f64::from(bf16::from_bits(q_idx_host[h * idx_dim + d]).to_f32()) * k_f64[d];
                    }
                    expected_sc += dot.max(0.0) * f64::from(w_idx_host[h]) * scale;
                }
                let got_sc = f64::from(gpu_scores[key_t]);
                let err = (got_sc - expected_sc).abs();
                assert!(
                    err <= 2e-2 + 2e-2 * expected_sc.abs(),
                    "indexer_fp4_m{m_idx} key {key_t}: got={got_sc:.5}, exp={expected_sc:.5}, err={err:.5}"
                );
            }
        }

        // 4. Test Dual-KV Sparse MLA Attention reading MXFP8 win_kv (528 B/tok) + FP4-E4M3 comp_kv (288 B/tok)
        //    across split-KV (M=2), causal-window (M=35, comp=null), and fused prefill TC (M=35, dual),
        //    verifying close parity against BF16 attention on the exact same unquantized KV!
        let softmax_scale = 1.0f32 / (512.0f32).sqrt();
        let sink_host: Vec<f32> = (0..n_heads)
            .map(|h| if h % 4 == 0 { 0.25 } else { -2.0 })
            .collect();
        let sink_dev = DeviceBuf::from_slice(&sink_host, &stream).expect("sink");
        for &(label, m, topk, use_comp) in &[
            ("qkv_splitkv_dual", 2usize, 64usize, true),
            ("qkv_causal_win", 35, 32, false),
            ("qkv_fused_dual", 35, 64, true),
        ] {
            let q_host: Vec<u16> = (0..m * n_heads * head_dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.4)).to_bits())
                .collect();
            let seq_slots_host = vec![0i32; m];
            let pos_ids_host: Vec<i32> = (0..m).map(|t| d32(t.min(n_win_toks - 1))).collect();
            let mut idxs_host = vec![-1i32; m * topk];
            for t in 0..m {
                if use_comp {
                    for j in 0..topk {
                        if j % 11 == 0 {
                            idxs_host[t * topk + j] = -1;
                        } else if j % 2 == 0 {
                            idxs_host[t * topk + j] = d32(j % n_win_toks);
                        } else {
                            idxs_host[t * topk + j] = d32(window_size + (j % 32));
                        }
                    }
                } else {
                    let p = uz(pos_ids_host[t]);
                    let start = (p + 1).saturating_sub(topk);
                    for (j, kp) in (start..=p).enumerate() {
                        idxs_host[t * topk + j] = d32(kp % window_size);
                    }
                }
            }
            let q_dev = DeviceBuf::from_slice(&q_host, &stream).expect("q");
            let slots_dev = DeviceBuf::from_slice(&seq_slots_host, &stream).expect("slots");
            let pos_dev = DeviceBuf::from_slice(&pos_ids_host, &stream).expect("pos");
            let idxs_dev = DeviceBuf::from_slice(&idxs_host, &stream).expect("idxs");
            let mut o_bf16_dev = DeviceBuf::<u16>::alloc(m * n_heads * head_dim).expect("o_bf16");
            let mut o_qkv_dev = DeviceBuf::<u16>::alloc(m * n_heads * head_dim).expect("o_qkv");
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_bf16(
                        q_dev.as_ptr(),
                        win_bf16_dev.as_ptr(),
                        if use_comp { comp_bf16_dev.as_ptr() } else { std::ptr::null() },
                        slots_dev.as_ptr(),
                        sink_dev.as_ptr(),
                        idxs_dev.as_ptr(),
                        cos_sin_dev.as_ptr(),
                        pos_dev.as_ptr(),
                        o_bf16_dev.as_mut_ptr(),
                        d32(m),
                        d32(n_heads),
                        d32(head_dim),
                        d32(rope_dim),
                        d32(window_size),
                        d32(max_comp_len),
                        d32(topk),
                        softmax_scale,
                        stream.raw(),
                    )
                },
                label,
            )
            .expect("launch bf16 mla");
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_bf16(
                        q_dev.as_ptr(),
                        win_qkv_dev.as_ptr(),
                        if use_comp { comp_fp4_dev.as_ptr() } else { std::ptr::null() },
                        slots_dev.as_ptr(),
                        sink_dev.as_ptr(),
                        idxs_dev.as_ptr(),
                        cos_sin_dev.as_ptr(),
                        pos_dev.as_ptr(),
                        o_qkv_dev.as_mut_ptr(),
                        d32(m),
                        d32(n_heads),
                        d32(head_dim),
                        d32(rope_dim),
                        d32(window_size),
                        d32(max_comp_len),
                        d32(topk),
                        softmax_scale,
                        stream.raw(),
                    )
                },
                label,
            )
            .expect("launch qkv mla");
            let mut o_bf16 = vec![0u16; m * n_heads * head_dim];
            let mut o_qkv = vec![0u16; m * n_heads * head_dim];
            o_bf16_dev.copy_to_host(&mut o_bf16, &stream).expect("d2h");
            o_qkv_dev.copy_to_host(&mut o_qkv, &stream).expect("d2h");
            stream.sync().expect("sync mla");

            let (mut dot_attn, mut norm_attn_q, mut norm_attn_ref) = (0.0f64, 0.0f64, 0.0f64);
            for (&qb, &bb) in o_qkv.iter().zip(&o_bf16) {
                let qf = f64::from(bf16::from_bits(qb).to_f32());
                let bf = f64::from(bf16::from_bits(bb).to_f32());
                assert!(qf.is_finite(), "{label}: non-finite QKV attention output");
                dot_attn += qf * bf;
                norm_attn_q += qf * qf;
                norm_attn_ref += bf * bf;
            }
            let cos_o = dot_attn / (norm_attn_q.sqrt() * norm_attn_ref.sqrt());
            let min_cos = if use_comp { 0.975 } else { 0.998 };
            assert!(
                cos_o > min_cos,
                "{label}: QKV vs BF16 attention cosine too low: {cos_o:.6} <= {min_cos}"
            );
        }

        // 5. Verify SWA bounded-replay window mask (`ds_mask_window_topk_before_pos`):
        //    positions [100, 101, 102] with min_win_pos = 101 must mask every slot with (pos - t) < 101.
        let b_pos = DeviceBuf::from_slice(&[100i32, 101, 102], &stream).expect("b_pos");
        let b_row = 128usize;
        let mut b_idxs = DeviceBuf::<i32>::alloc(3 * b_row).expect("b_idxs");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_build_window_topk_idxs_ring(
                    b_pos.as_ptr(),
                    b_idxs.as_mut_ptr(),
                    3,
                    128,
                    256,
                    stream.raw(),
                )
            },
            "build_win_topk_bounded",
        )
        .expect("build_win_topk_bounded");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_mask_window_topk_before_pos(
                    b_pos.as_ptr(),
                    b_idxs.as_mut_ptr(),
                    3,
                    d32(b_row),
                    128,
                    101,
                    stream.raw(),
                )
            },
            "mask_win_topk_bounded",
        )
        .expect("mask_win_topk_bounded");
        let mut b_got = vec![0i32; 3 * b_row];
        b_idxs.copy_to_host(&mut b_got, &stream).expect("d2h b_idxs");
        stream.sync().expect("sync b_idxs");
        assert!(b_got[0..b_row].iter().all(|&x| x == -1), "pos=100 < min=101 must mask all window slots");
        assert_eq!(b_got[b_row], 101, "pos=101 t=0 must remain valid");
        assert!(b_got[b_row + 1..2 * b_row].iter().all(|&x| x == -1), "pos=101 t>=1 must be masked");
        assert_eq!(b_got[2 * b_row], 102, "pos=102 t=0 must remain valid");
        assert_eq!(b_got[2 * b_row + 1], 101, "pos=102 t=1 must remain valid");
        assert!(b_got[2 * b_row + 2..3 * b_row].iter().all(|&x| x == -1), "pos=102 t>=2 must be masked");

        // 6. Verify DSpark Confidence Head (`ds_dspark_confidence_hc_f32`) against exact FP64 CPU oracle.
        let c_steps = 5usize;
        let c_hidden = 512usize;
        let c_hc = 4usize;
        let c_rank = 256usize;
        let c_vocab = 64usize;
        let c_x: Vec<u16> = (0..c_steps * c_hc * c_hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.4)).to_bits())
            .collect();
        let c_pm: Vec<f32> = (0..c_steps * c_hc)
            .map(|_| nar32(rng.next_f64_signed() * 0.5 + 0.25))
            .collect();
        let c_me: Vec<u16> = (0..c_vocab * c_rank)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.4)).to_bits())
            .collect();
        let c_toks: Vec<u32> = (0..c_steps)
            .map(|s| u32::try_from((s * 11 + 3) % c_vocab).expect("fits u32"))
            .collect();
        let c_w: Vec<u16> = (0..(c_hidden + c_rank))
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.25)).to_bits())
            .collect();
        let c_x_dev = DeviceBuf::from_slice(&c_x, &stream).expect("c_x");
        let c_pm_dev = DeviceBuf::from_slice(&c_pm, &stream).expect("c_pm");
        let c_me_dev = DeviceBuf::from_slice(&c_me, &stream).expect("c_me");
        let c_toks_dev = DeviceBuf::from_slice(&c_toks, &stream).expect("c_toks");
        let conf_w_dev = DeviceBuf::from_slice(&c_w, &stream).expect("conf_w");
        let mut c_out_dev = DeviceBuf::<f32>::alloc(c_steps).expect("c_out");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_dspark_confidence_hc_f32(
                    c_x_dev.as_ptr(),
                    c_pm_dev.as_ptr(),
                    c_me_dev.as_ptr(),
                    c_toks_dev.as_ptr(),
                    conf_w_dev.as_ptr(),
                    c_out_dev.as_mut_ptr(),
                    d32(c_steps),
                    d32(c_hidden),
                    d32(c_hc),
                    d32(c_rank),
                    d32(c_vocab),
                    1.0,
                    stream.raw(),
                )
            },
            "dspark_confidence_hc",
        )
        .expect("dspark_confidence_hc");
        let mut c_got = vec![0.0f32; c_steps];
        c_out_dev.copy_to_host(&mut c_got, &stream).expect("d2h c_out");
        stream.sync().expect("sync c_out");
        for step in 0..c_steps {
            let mut dot = 0.0f64;
            for d in 0..c_hidden {
                let mut h = 0.0f64;
                for c in 0..c_hc {
                    h += f64::from(bf16::from_bits(c_x[(step * c_hc + c) * c_hidden + d]).to_f32())
                        * f64::from(c_pm[step * c_hc + c]);
                }
                dot += h * f64::from(bf16::from_bits(c_w[d]).to_f32());
            }
            let tok = z32(c_toks[step]);
            for r in 0..c_rank {
                dot += f64::from(bf16::from_bits(c_me[tok * c_rank + r]).to_f32())
                    * f64::from(bf16::from_bits(c_w[c_hidden + r]).to_f32());
            }
            let exp_p = 1.0 / (1.0 + (-dot).exp());
            let got_p = f64::from(c_got[step]);
            assert!(
                (got_p - exp_p).abs() < 2e-3,
                "dspark_confidence step {step}: got={got_p:.6} vs exp={exp_p:.6}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "single GPU numerical-reference gate covering greedy M=1/6, Gumbel-max T=0.6/1.0, and adversarial fallback"
    )]
    fn test_progressive_lm_head_bf16_exact() {
        fn cpu_gumbel(seed: u64, row: u32, v: u32) -> f32 {
            let mut z = seed
                ^ u64::from(row).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ u64::from(v).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let top24 = u32::try_from(z >> 40).unwrap_or(0);
            let u = (f64::from(top24) + 0.5) * (1.0 / 16_777_216.0);
            nar32(-(-u.ln()).ln())
        }

        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");
        let mut rng = SplitMix64(0x5EED_C0DE_103A_BEEF);

        // Compact V=2,048 x D=5,120 runs cleanly under all 4 compute-sanitizer tools.
        let vocab = 2_048usize;
        let hidden = 5_120usize;
        let max_m = 6usize;
        let max_cands = 256usize;

        let mut w_host: Vec<u16> = (0..vocab * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.04)).to_bits())
            .collect();
        let x_host: Vec<u16> = (0..max_m * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 1.4)).to_bits())
            .collect();
        let planted_winners = [421usize, 1_337, 1_901, 7, 1_024, 2_040];
        for (m_idx, &win_v) in planted_winners.iter().enumerate() {
            for k in 0..hidden {
                let xv = bf16::from_bits(x_host[m_idx * hidden + k]).to_f32();
                let cur = bf16::from_bits(w_host[win_v * hidden + k]).to_f32();
                let boosted = cur + xv * 0.0065;
                w_host[win_v * hidden + k] = bf16::from_f32(boosted).to_bits();
            }
        }

        let w_dev = DeviceBuf::from_slice(&w_host, &stream).expect("w_dev");
        let x_dev = DeviceBuf::from_slice(&x_host, &stream).expect("x_dev");
        let mut w_q8_dev = DeviceBuf::<u8>::alloc(vocab * hidden).expect("w_q8");
        let mut w_sc_dev = DeviceBuf::<u16>::alloc(vocab * (hidden / 32)).expect("w_sc");
        let mut w_rad_dev = DeviceBuf::<f32>::alloc(vocab).expect("w_rad");

        let mut ws_x_norm = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_norm");
        let mut ws_x_scale = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_scale");
        let mut ws_floor = DeviceBuf::<u32>::alloc(max_m).expect("ws_floor");
        let mut ws_ub = DeviceBuf::<f32>::alloc(max_m * vocab).expect("ws_ub");
        let mut ws_cands = DeviceBuf::<u32>::alloc(max_m * max_cands).expect("ws_cands");
        let mut ws_cnt = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("ws_cnt");
        let mut out_toks = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("out_toks");
        let mut out_logits =
            DeviceBuf::from_slice(&vec![0.0f32; max_m], &stream).expect("out_logits");
        let mut ref_logits = DeviceBuf::<f32>::alloc(max_m * vocab).expect("ref_logits");

        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_pack_bf16(
                    w_dev.as_ptr(),
                    w_q8_dev.as_mut_ptr(),
                    w_sc_dev.as_mut_ptr(),
                    w_rad_dev.as_mut_ptr(),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "pack_progressive",
        )
        .expect("pack_progressive");

        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_bf16_gemm_f32(
                    x_dev.as_ptr(),
                    w_dev.as_ptr(),
                    ref_logits.as_mut_ptr(),
                    d32(max_m),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "ref_bf16_gemm",
        )
        .expect("ref_bf16_gemm");
        let mut ref_host = vec![0.0f32; max_m * vocab];
        ref_logits
            .copy_to_host(&mut ref_host, &stream)
            .expect("d2h ref_logits");
        stream.sync().expect("sync ref");

        // 1. Greedy bit-exact parity at M=1 and M=6 + >99% pruning.
        for &m_now in &[1usize, 6usize] {
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_progressive_lm_head_select_bf16(
                        x_dev.as_ptr(),
                        w_dev.as_ptr(),
                        w_q8_dev.as_ptr(),
                        w_sc_dev.as_ptr(),
                        w_rad_dev.as_ptr(),
                        ws_x_norm.as_mut_ptr(),
                        ws_x_scale.as_mut_ptr(),
                        ws_floor.as_mut_ptr(),
                        ws_ub.as_mut_ptr(),
                        ws_cands.as_mut_ptr(),
                        ws_cnt.as_mut_ptr(),
                        out_toks.as_mut_ptr(),
                        out_logits.as_mut_ptr(),
                        d32(m_now),
                        d32(vocab),
                        d32(hidden),
                        d32(max_cands),
                        0.0,
                        0,
                        stream.raw(),
                    )
                },
                "prog_greedy",
            )
            .expect("prog_greedy");
            let mut got_t = vec![0u32; max_m];
            let mut got_l = vec![0.0f32; max_m];
            let mut got_c = vec![0u32; max_m];
            out_toks.copy_to_host(&mut got_t, &stream).expect("d2h toks");
            out_logits.copy_to_host(&mut got_l, &stream).expect("d2h logits");
            ws_cnt.copy_to_host(&mut got_c, &stream).expect("d2h cnt");
            stream.sync().expect("sync greedy");

            for row in 0..m_now {
                let slice = &ref_host[row * vocab..(row + 1) * vocab];
                let (exp_v, exp_l) = slice
                    .iter()
                    .copied()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                    .expect("non-empty vocab");
                assert_eq!(z32(got_t[row]), exp_v, "greedy M={m_now} row={row}");
                assert!(
                    (got_l[row] - exp_l).abs() <= 1e-4 * (exp_l.abs() + 1.0),
                    "greedy logit M={m_now} row={row}"
                );
                assert!(got_c[row] <= 16, "expected tight pruning, got {}", got_c[row]);
            }
        }

        // 2. Exact Gumbel-max sampling at T=0.6 and T=1.0.
        for &temp in &[0.6f32, 1.0f32] {
            let seed = 0xDEAD_BEEF_CAFE_1234u64;
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_progressive_lm_head_select_bf16(
                        x_dev.as_ptr(),
                        w_dev.as_ptr(),
                        w_q8_dev.as_ptr(),
                        w_sc_dev.as_ptr(),
                        w_rad_dev.as_ptr(),
                        ws_x_norm.as_mut_ptr(),
                        ws_x_scale.as_mut_ptr(),
                        ws_floor.as_mut_ptr(),
                        ws_ub.as_mut_ptr(),
                        ws_cands.as_mut_ptr(),
                        ws_cnt.as_mut_ptr(),
                        out_toks.as_mut_ptr(),
                        out_logits.as_mut_ptr(),
                        d32(max_m),
                        d32(vocab),
                        d32(hidden),
                        d32(max_cands),
                        temp,
                        seed,
                        stream.raw(),
                    )
                },
                "prog_gumbel",
            )
            .expect("prog_gumbel");
            let mut got_t = vec![0u32; max_m];
            out_toks.copy_to_host(&mut got_t, &stream).expect("d2h gumbel");
            stream.sync().expect("sync gumbel");
            for row in 0..max_m {
                let row_u32 = u32::try_from(row).expect("row fits u32");
                let slice = &ref_host[row * vocab..(row + 1) * vocab];
                let mut best_v = 0usize;
                let mut best_sc = f32::NEG_INFINITY;
                for (v, &lg) in slice.iter().enumerate() {
                    let v_u32 = u32::try_from(v).expect("v fits u32");
                    let sc = lg / temp + cpu_gumbel(seed, row_u32, v_u32);
                    if sc > best_sc {
                        best_sc = sc;
                        best_v = v;
                    }
                }
                assert_eq!(z32(got_t[row]), best_v, "Gumbel T={temp} row={row}");
            }
        }

        // 3. Adversarial all-equal overflow fallback (zero host sync, exact tie-break).
        let adv_w_host = vec![bf16::from_f32(0.05).to_bits(); vocab * hidden];
        let adv_w_dev = DeviceBuf::from_slice(&adv_w_host, &stream).expect("adv_w");
        let mut adv_q8 = DeviceBuf::<u8>::alloc(vocab * hidden).expect("adv_q8");
        let mut adv_sc = DeviceBuf::<u16>::alloc(vocab * (hidden / 32)).expect("adv_sc");
        let mut adv_rad = DeviceBuf::<f32>::alloc(vocab).expect("adv_rad");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_pack_bf16(
                    adv_w_dev.as_ptr(),
                    adv_q8.as_mut_ptr(),
                    adv_sc.as_mut_ptr(),
                    adv_rad.as_mut_ptr(),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "pack_adv",
        )
        .expect("pack_adv");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_select_bf16(
                    x_dev.as_ptr(),
                    adv_w_dev.as_ptr(),
                    adv_q8.as_ptr(),
                    adv_sc.as_ptr(),
                    adv_rad.as_ptr(),
                    ws_x_norm.as_mut_ptr(),
                    ws_x_scale.as_mut_ptr(),
                    ws_floor.as_mut_ptr(),
                    ws_ub.as_mut_ptr(),
                    ws_cands.as_mut_ptr(),
                    ws_cnt.as_mut_ptr(),
                    out_toks.as_mut_ptr(),
                    out_logits.as_mut_ptr(),
                    1,
                    d32(vocab),
                    d32(hidden),
                    64,
                    0.0,
                    0,
                    stream.raw(),
                )
            },
            "prog_adv",
        )
        .expect("prog_adv");
        let mut adv_tok = vec![999u32; max_m];
        let mut adv_cnt = vec![0u32; max_m];
        out_toks.copy_to_host(&mut adv_tok, &stream).expect("d2h adv_tok");
        ws_cnt.copy_to_host(&mut adv_cnt, &stream).expect("d2h adv_cnt");
        stream.sync().expect("sync adv");
        assert!(adv_cnt[0] > 64, "all-equal must trigger overflow fallback");
        assert_eq!(adv_tok[0], 0, "deterministic lowest-index tie-break");
    }

    #[test]
    #[ignore = "explicit GB300 SM103 throughput benchmark (run with --ignored --nocapture)"]
    #[expect(
        clippy::too_many_lines,
        reason = "single GPU benchmark comparing ungraphed & graphed progressive LM head vs cuBLASLt and BF16 GEMM"
    )]
    fn test_progressive_lm_head_bf16_exact_and_bench() {
        fn cpu_gumbel(seed: u64, row: u32, v: u32) -> f32 {
            let mut z = seed
                ^ u64::from(row).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ u64::from(v).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let top24 = u32::try_from(z >> 40).unwrap_or(0);
            let u = (f64::from(top24) + 0.5) * (1.0 / 16_777_216.0);
            nar32(-(-u.ln()).ln())
        }

        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");
        let mut rng = SplitMix64(0x5EED_C0DE_103A_BEEF);

        // Realistic V=32,768 x D=5,120 fits safely (~430 MiB) beside a live GB300 server!
        let vocab = 32_768usize;
        let hidden = 5_120usize;
        let max_m = 6usize;
        let max_cands = 1024usize;

        // Build realistic LLM lm_head weights (RMS ~0.025) and post-RMSNorm activations (RMS ~1.0),
        // with realistic peaked winners per row (top-1 logit ~18..25 above mean, matching real decode).
        let mut w_host: Vec<u16> = (0..vocab * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.04)).to_bits())
            .collect();
        let x_host: Vec<u16> = (0..max_m * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 1.4)).to_bits())
            .collect();
        let planted_winners = [421usize, 13_337, 29_001, 7, 18_432, 31_999];
        for (m_idx, &win_v) in planted_winners.iter().enumerate() {
            for k in 0..hidden {
                let xv = bf16::from_bits(x_host[m_idx * hidden + k]).to_f32();
                let cur = bf16::from_bits(w_host[win_v * hidden + k]).to_f32();
                // Align row `win_v` slightly with `x[m_idx]` so exact logit lands around +22.
                let boosted = cur + xv * 0.0065;
                w_host[win_v * hidden + k] = bf16::from_f32(boosted).to_bits();
            }
        }

        let w_dev = DeviceBuf::from_slice(&w_host, &stream).expect("w_dev");
        let x_dev = DeviceBuf::from_slice(&x_host, &stream).expect("x_dev");
        let mut w_q4_dev = DeviceBuf::<u8>::alloc(vocab * hidden).expect("w_q8");
        let mut w_sc_dev = DeviceBuf::<u16>::alloc(vocab * (hidden / 32)).expect("w_sc");
        let mut w_rad_dev = DeviceBuf::<f32>::alloc(vocab).expect("w_rad");

        let mut ws_x_norm = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_norm");
        let mut ws_x_scale = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_scale");
        let mut ws_floor = DeviceBuf::<u32>::alloc(max_m).expect("ws_floor");
        let mut ws_ub = DeviceBuf::<f32>::alloc(max_m * vocab).expect("ws_ub");
        let mut ws_cands = DeviceBuf::<u32>::alloc(max_m * max_cands).expect("ws_cands");
        let mut ws_cnt = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("ws_cnt");
        let mut out_toks = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("out_toks");
        let mut out_logits =
            DeviceBuf::from_slice(&vec![0.0f32; max_m], &stream).expect("out_logits");
        let mut ref_logits = DeviceBuf::<f32>::alloc(max_m * vocab).expect("ref_logits");

        // 1. Pack E2M1 coarse plane + exact Cauchy-Schwarz radii on GPU.
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_pack_bf16(
                    w_dev.as_ptr(),
                    w_q4_dev.as_mut_ptr(),
                    w_sc_dev.as_mut_ptr(),
                    w_rad_dev.as_mut_ptr(),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "pack_progressive",
        )
        .expect("pack_progressive");

        // 2. Compute exact reference logits via full BF16 GEMM (`ds_bf16_gemm_f32`).
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_bf16_gemm_f32(
                    x_dev.as_ptr(),
                    w_dev.as_ptr(),
                    ref_logits.as_mut_ptr(),
                    d32(max_m),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "ref_bf16_gemm",
        )
        .expect("ref_bf16_gemm");
        let mut ref_host = vec![0.0f32; max_m * vocab];
        ref_logits
            .copy_to_host(&mut ref_host, &stream)
            .expect("d2h ref_logits");
        stream.sync().expect("sync ref");

        // 3. Verify bit-exact greedy argmax for M=1 and M=6 AND verify >99% pruning!
        for &m_now in &[1usize, 6usize] {
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_progressive_lm_head_select_bf16(
                        x_dev.as_ptr(),
                        w_dev.as_ptr(),
                        w_q4_dev.as_ptr(),
                        w_sc_dev.as_ptr(),
                        w_rad_dev.as_ptr(),
                        ws_x_norm.as_mut_ptr(),
                        ws_x_scale.as_mut_ptr(),
                        ws_floor.as_mut_ptr(),
                        ws_ub.as_mut_ptr(),
                        ws_cands.as_mut_ptr(),
                        ws_cnt.as_mut_ptr(),
                        out_toks.as_mut_ptr(),
                        out_logits.as_mut_ptr(),
                        d32(m_now),
                        d32(vocab),
                        d32(hidden),
                        d32(max_cands),
                        0.0,
                        0,
                        stream.raw(),
                    )
                },
                "prog_greedy",
            )
            .expect("prog_greedy");
            let mut got_t = vec![0u32; max_m];
            let mut got_l = vec![0.0f32; max_m];
            let mut got_c = vec![0u32; max_m];
            out_toks.copy_to_host(&mut got_t, &stream).expect("d2h toks");
            out_logits.copy_to_host(&mut got_l, &stream).expect("d2h logits");
            ws_cnt.copy_to_host(&mut got_c, &stream).expect("d2h cnt");
            stream.sync().expect("sync greedy");

            for row in 0..m_now {
                let slice = &ref_host[row * vocab..(row + 1) * vocab];
                let (exp_v, exp_l) = slice
                    .iter()
                    .copied()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                    .expect("non-empty vocab");
                assert_eq!(
                    z32(got_t[row]),
                    exp_v,
                    "greedy M={m_now} row={row} argmax mismatch: got={} vs exp={exp_v}",
                    got_t[row]
                );
                assert!(
                    (got_l[row] - exp_l).abs() <= 1e-4 * (exp_l.abs() + 1.0),
                    "greedy M={m_now} row={row} logit mismatch: got={} vs exp={exp_l}",
                    got_l[row]
                );
                assert!(
                    got_c[row] <= 128,
                    "expected >99.6% pruning on peaked logits, got {} / {vocab} survivors",
                    got_c[row]
                );
            }
        }

        // 4. Verify exact Gumbel-max sampling at T=0.6 and T=1.0!
        for &temp in &[0.6f32, 1.0f32] {
            let seed = 0xDEAD_BEEF_CAFE_1234u64;
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_progressive_lm_head_select_bf16(
                        x_dev.as_ptr(),
                        w_dev.as_ptr(),
                        w_q4_dev.as_ptr(),
                        w_sc_dev.as_ptr(),
                        w_rad_dev.as_ptr(),
                        ws_x_norm.as_mut_ptr(),
                        ws_x_scale.as_mut_ptr(),
                        ws_floor.as_mut_ptr(),
                        ws_ub.as_mut_ptr(),
                        ws_cands.as_mut_ptr(),
                        ws_cnt.as_mut_ptr(),
                        out_toks.as_mut_ptr(),
                        out_logits.as_mut_ptr(),
                        d32(max_m),
                        d32(vocab),
                        d32(hidden),
                        d32(max_cands),
                        temp,
                        seed,
                        stream.raw(),
                    )
                },
                "prog_gumbel",
            )
            .expect("prog_gumbel");
            let mut got_t = vec![0u32; max_m];
            out_toks.copy_to_host(&mut got_t, &stream).expect("d2h gumbel");
            stream.sync().expect("sync gumbel");

            for row in 0..max_m {
                let row_u32 = u32::try_from(row).expect("row fits u32");
                let slice = &ref_host[row * vocab..(row + 1) * vocab];
                let mut best_v = 0usize;
                let mut best_sc = f32::NEG_INFINITY;
                for (v, &lg) in slice.iter().enumerate() {
                    let v_u32 = u32::try_from(v).expect("v fits u32");
                    let sc = lg / temp + cpu_gumbel(seed, row_u32, v_u32);
                    if sc > best_sc {
                        best_sc = sc;
                        best_v = v;
                    }
                }
                assert_eq!(
                    z32(got_t[row]),
                    best_v,
                    "Gumbel-max T={temp} row={row} mismatch: got={} vs exp={best_v}",
                    got_t[row]
                );
            }
        }

        // 5. Verify adversarial all-equal weights trigger exact GPU fallback (zero host sync)!
        let adv_v = 2_048usize;
        let adv_w_host = vec![bf16::from_f32(0.05).to_bits(); adv_v * hidden];
        let adv_w_dev = DeviceBuf::from_slice(&adv_w_host, &stream).expect("adv_w");
        let mut adv_q4 = DeviceBuf::<u8>::alloc(adv_v * hidden).expect("adv_q8");
        let mut adv_sc = DeviceBuf::<u16>::alloc(adv_v * (hidden / 32)).expect("adv_sc");
        let mut adv_rad = DeviceBuf::<f32>::alloc(adv_v).expect("adv_rad");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_pack_bf16(
                    adv_w_dev.as_ptr(),
                    adv_q4.as_mut_ptr(),
                    adv_sc.as_mut_ptr(),
                    adv_rad.as_mut_ptr(),
                    d32(adv_v),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "pack_adv",
        )
        .expect("pack_adv");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_select_bf16(
                    x_dev.as_ptr(),
                    adv_w_dev.as_ptr(),
                    adv_q4.as_ptr(),
                    adv_sc.as_ptr(),
                    adv_rad.as_ptr(),
                    ws_x_norm.as_mut_ptr(),
                    ws_x_scale.as_mut_ptr(),
                    ws_floor.as_mut_ptr(),
                    ws_ub.as_mut_ptr(),
                    ws_cands.as_mut_ptr(),
                    ws_cnt.as_mut_ptr(),
                    out_toks.as_mut_ptr(),
                    out_logits.as_mut_ptr(),
                    1,
                    d32(adv_v),
                    d32(hidden),
                    64, // deliberately tiny max_cands to force overflow fallback!
                    0.0,
                    0,
                    stream.raw(),
                )
            },
            "prog_adv",
        )
        .expect("prog_adv");
        let mut adv_tok = vec![999u32; max_m];
        let mut adv_cnt = vec![0u32; max_m];
        out_toks.copy_to_host(&mut adv_tok, &stream).expect("d2h adv_tok");
        ws_cnt.copy_to_host(&mut adv_cnt, &stream).expect("d2h adv_cnt");
        stream.sync().expect("sync adv");
        assert!(adv_cnt[0] > 64, "adversarial all-equal must overflow max_cands");
        assert_eq!(adv_tok[0], 0, "deterministic lowest-index tie-break on fallback");

        // 6. Real GB300 SM103 wall-time benchmark (V=32,768, D=5,120; 50 iters) vs BF16 GEMM!
        let mut dummy_argmax = DeviceBuf::<u32>::alloc(max_m).expect("dummy_argmax");
        for &m_now in &[1usize, 6usize] {
            let iters = 50usize;
            for _ in 0..5 {
                check_cuda(
                    // SAFETY: owned buffers outlive sync.
                    unsafe {
                        ffi::ds_bf16_gemm_f32(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            ref_logits.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            stream.raw(),
                        )
                    },
                    "warm_bf16",
                )
                .expect("warm_bf16");
                check_cuda(
                    // SAFETY: owned buffers outlive sync.
                    unsafe {
                        ffi::ds_progressive_lm_head_select_bf16(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            w_q4_dev.as_ptr(),
                            w_sc_dev.as_ptr(),
                            w_rad_dev.as_ptr(),
                            ws_x_norm.as_mut_ptr(),
                            ws_x_scale.as_mut_ptr(),
                            ws_floor.as_mut_ptr(),
                            ws_ub.as_mut_ptr(),
                            ws_cands.as_mut_ptr(),
                            ws_cnt.as_mut_ptr(),
                            out_toks.as_mut_ptr(),
                            out_logits.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            d32(max_cands),
                            0.0,
                            0,
                            stream.raw(),
                        )
                    },
                    "warm_prog",
                )
                .expect("warm_prog");
            }
            stream.sync().expect("warm sync");

            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                check_cuda(
                    // SAFETY: owned buffers outlive sync.
                    unsafe {
                        ffi::ds_bf16_gemm_f32(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            ref_logits.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            stream.raw(),
                        )
                    },
                    "bench_bf16",
                )
                .expect("bench_bf16");
                check_cuda(
                    // SAFETY: owned buffers outlive sync.
                    unsafe {
                        ffi::ds_argmax_f32(
                            ref_logits.as_ptr(),
                            dummy_argmax.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            stream.raw(),
                        )
                    },
                    "bench_argmax",
                )
                .expect("bench_argmax");
            }
            stream.sync().expect("sync bf16");
            let bf16_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                check_cuda(
                    // SAFETY: owned buffers outlive sync.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            ref_logits.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            stream.raw(),
                        )
                    },
                    "bench_lt",
                )
                .expect("bench_lt");
                check_cuda(
                    // SAFETY: owned buffers outlive sync.
                    unsafe {
                        ffi::ds_argmax_f32(
                            ref_logits.as_ptr(),
                            dummy_argmax.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            stream.raw(),
                        )
                    },
                    "bench_lt_argmax",
                )
                .expect("bench_lt_argmax");
            }
            stream.sync().expect("sync lt");
            let lt_us = t1.elapsed().as_secs_f64() * 1e6 / 50.0;

            let t2 = std::time::Instant::now();
            for _ in 0..iters {
                check_cuda(
                    // SAFETY: owned buffers outlive sync.
                    unsafe {
                        ffi::ds_progressive_lm_head_select_bf16(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            w_q4_dev.as_ptr(),
                            w_sc_dev.as_ptr(),
                            w_rad_dev.as_ptr(),
                            ws_x_norm.as_mut_ptr(),
                            ws_x_scale.as_mut_ptr(),
                            ws_floor.as_mut_ptr(),
                            ws_ub.as_mut_ptr(),
                            ws_cands.as_mut_ptr(),
                            ws_cnt.as_mut_ptr(),
                            out_toks.as_mut_ptr(),
                            out_logits.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            d32(max_cands),
                            0.0,
                            0,
                            stream.raw(),
                        )
                    },
                    "bench_prog",
                )
                .expect("bench_prog");
            }
            stream.sync().expect("sync prog");
            let prog_us = t2.elapsed().as_secs_f64() * 1e6 / 50.0;

            let mut surv = vec![0u32; max_m];
            ws_cnt.copy_to_host(&mut surv, &stream).expect("d2h surv");
            stream.sync().expect("sync surv");

            // Also measure inside a captured CUDA Graph (matching `ds serve` decode execution).
            let g_bf16 = CudaGraphExec::capture(&stream, |st| {
                check_cuda(
                    // SAFETY: owned buffers outlive graph execution.
                    unsafe {
                        ffi::ds_bf16_gemm_f32(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            ref_logits.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            st.raw(),
                        )
                    },
                    "g_bf16",
                )?;
                check_cuda(
                    // SAFETY: owned buffers outlive graph execution.
                    unsafe {
                        ffi::ds_argmax_f32(
                            ref_logits.as_ptr(),
                            dummy_argmax.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            st.raw(),
                        )
                    },
                    "g_argmax",
                )
            })
            .expect("capture bf16 graph");
            let g_prog = CudaGraphExec::capture(&stream, |st| {
                check_cuda(
                    // SAFETY: owned buffers outlive graph execution.
                    unsafe {
                        ffi::ds_progressive_lm_head_select_bf16(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            w_q4_dev.as_ptr(),
                            w_sc_dev.as_ptr(),
                            w_rad_dev.as_ptr(),
                            ws_x_norm.as_mut_ptr(),
                            ws_x_scale.as_mut_ptr(),
                            ws_floor.as_mut_ptr(),
                            ws_ub.as_mut_ptr(),
                            ws_cands.as_mut_ptr(),
                            ws_cnt.as_mut_ptr(),
                            out_toks.as_mut_ptr(),
                            out_logits.as_mut_ptr(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            d32(max_cands),
                            0.0,
                            0,
                            st.raw(),
                        )
                    },
                    "g_prog",
                )
            })
            .expect("capture prog graph");
            for _ in 0..5 {
                g_bf16.launch(&stream).expect("warm g_bf16");
                g_prog.launch(&stream).expect("warm g_prog");
            }
            stream.sync().expect("warm g sync");
            let tg0 = std::time::Instant::now();
            for _ in 0..iters {
                g_bf16.launch(&stream).expect("run g_bf16");
            }
            stream.sync().expect("sync g_bf16");
            let g_bf16_us = tg0.elapsed().as_secs_f64() * 1e6 / 50.0;
            let tg1 = std::time::Instant::now();
            for _ in 0..iters {
                g_prog.launch(&stream).expect("run g_prog");
            }
            stream.sync().expect("sync g_prog");
            let g_prog_us = tg1.elapsed().as_secs_f64() * 1e6 / 50.0;

            println!(
                "PROGRESSIVE_LM_HEAD_BENCH V={vocab} D={hidden} M={m_now}: cublaslt+argmax={lt_us:.1}us bf16_gemm+argmax={bf16_us:.1}us (graph={g_bf16_us:.1}us) progressive={prog_us:.1}us (graph={g_prog_us:.1}us) graph_speedup_vs_bf16={:.2}x survivors={:?}",
                g_bf16_us / g_prog_us,
                &surv[..m_now]
            );
        }
    }

    #[test]
    #[ignore = "requires GB300 GPU"]
    #[expect(
        clippy::too_many_lines,
        reason = "single comprehensive GPU exactness suite covering M=1..16 greedy, Gumbel-max, heavy-tail outliers, near-ties, overflow fallback, and CUDA Graph capture"
    )]
    fn test_progressive_lm_head_mxfp8_exact() {
        fn cpu_gumbel(seed: u64, row: u32, v: u32) -> f32 {
            let mut z = seed
                ^ u64::from(row).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ u64::from(v).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let top24 = u32::try_from(z >> 40).unwrap_or(0);
            let u = (f64::from(top24) + 0.5) * (1.0 / 16_777_216.0);
            nar32(-(-u.ln()).ln())
        }

        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");
        let mut rng = SplitMix64(0x5EED_C0DE_103A_BEEF);

        // Compact V=2,048 x D=5,120 runs cleanly under compute-sanitizer memcheck.
        let vocab = 2_048usize;
        let hidden = 5_120usize;
        let max_m = 16usize;
        let max_cands = 512usize;
        let scale_bytes = progressive_lm_head_mxfp8_scale_bytes(vocab, hidden);

        let mut w_host: Vec<u16> = (0..vocab * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.04)).to_bits())
            .collect();
        let mut x_host: Vec<u16> = (0..max_m * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 1.4)).to_bits())
            .collect();

        // Inject heavy-tail spikes on rows 8..12 to stress MXFP8 UE8M0 block-32 quantization error!
        for row in 8..12 {
            for blk in (0..hidden).step_by(32) {
                if (blk / 32 + row) % 5 == 0 {
                    x_host[row * hidden + blk] = bf16::from_f32(42.0).to_bits();
                }
            }
        }
        // Plant realistic winners + near-tie challengers on rows 12..16!
        for m_idx in 0..max_m {
            let win_v = (m_idx * 127 + 19) % vocab;
            for k in 0..hidden {
                let xv = bf16::from_bits(x_host[m_idx * hidden + k]).to_f32();
                let cur = bf16::from_bits(w_host[win_v * hidden + k]).to_f32();
                w_host[win_v * hidden + k] = bf16::from_f32(cur + xv * 0.0065).to_bits();
            }
            if m_idx >= 12 {
                let tie_v = (win_v + 1) % vocab;
                for k in 0..hidden {
                    let xv = bf16::from_bits(x_host[m_idx * hidden + k]).to_f32();
                    let cur = bf16::from_bits(w_host[win_v * hidden + k]).to_f32();
                    // Almost identical to win_v (tiny perturbation) to verify certified margin!
                    let delta = if k == 0 { -0.02 * xv.signum() } else { 0.0 };
                    w_host[tie_v * hidden + k] = bf16::from_f32(cur + delta).to_bits();
                }
            }
        }

        let w_dev = DeviceBuf::from_slice(&w_host, &stream).expect("w_dev");
        let x_dev = DeviceBuf::from_slice(&x_host, &stream).expect("x_dev");
        let mut w_mxfp8 = DeviceBuf::<u8>::alloc(vocab * hidden).expect("w_mxfp8");
        let mut w_sf = DeviceBuf::<u8>::alloc(scale_bytes).expect("w_sf");
        let mut w_meta = DeviceBuf::<f32>::alloc(vocab * 2).expect("w_meta");

        let mut ws_x_norm = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_norm");
        let mut ws_x_err = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_err");
        let mut ws_floor = DeviceBuf::<u32>::alloc(max_m).expect("ws_floor");
        let mut ws_coarse = DeviceBuf::<u16>::alloc(max_m * vocab).expect("ws_coarse");
        let mut ws_cands = DeviceBuf::<u32>::alloc(max_m * max_cands).expect("ws_cands");
        let mut ws_cnt = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("ws_cnt");
        let mut out_toks = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("out_toks");
        let mut out_logits =
            DeviceBuf::from_slice(&vec![0.0f32; max_m], &stream).expect("out_logits");
        let mut ref_logits = DeviceBuf::<f32>::alloc(max_m * vocab).expect("ref_logits");

        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_pack_mxfp8_bf16(
                    w_dev.as_ptr(),
                    w_mxfp8.as_mut_ptr(),
                    w_sf.as_mut_ptr(),
                    w_meta.as_mut_ptr(),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "pack_mxfp8",
        )
        .expect("pack_mxfp8");

        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_bf16_gemm_f32(
                    x_dev.as_ptr(),
                    w_dev.as_ptr(),
                    ref_logits.as_mut_ptr(),
                    d32(max_m),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "ref_bf16_gemm",
        )
        .expect("ref_bf16_gemm");
        let mut ref_host = vec![0.0f32; max_m * vocab];
        ref_logits
            .copy_to_host(&mut ref_host, &stream)
            .expect("d2h ref_logits");
        stream.sync().expect("sync ref");

        // 1. Greedy bit-exact parity for M = 1, 2, 4, 6, 8, 12, 16.
        for &m_now in &[1usize, 2, 4, 6, 8, 12, 16] {
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_progressive_lm_head_select_mxfp8_bf16(
                        x_dev.as_ptr(),
                        w_dev.as_ptr(),
                        w_mxfp8.as_ptr(),
                        w_sf.as_ptr(),
                        w_meta.as_ptr(),
                        ws_x_norm.as_mut_ptr(),
                        ws_x_err.as_mut_ptr(),
                        ws_floor.as_mut_ptr(),
                        ws_coarse.as_mut_ptr(),
                        ws_cands.as_mut_ptr(),
                        ws_cnt.as_mut_ptr(),
                        out_toks.as_mut_ptr(),
                        out_logits.as_mut_ptr(),
                        d32(m_now),
                        d32(vocab),
                        d32(hidden),
                        d32(max_cands),
                        0.0,
                        0,
                        stream.raw(),
                    )
                },
                "prog_mxfp8_greedy",
            )
            .expect("prog_mxfp8_greedy");
            let mut got_t = vec![0u32; max_m];
            let mut got_l = vec![0.0f32; max_m];
            out_toks.copy_to_host(&mut got_t, &stream).expect("d2h toks");
            out_logits.copy_to_host(&mut got_l, &stream).expect("d2h logits");
            stream.sync().expect("sync greedy");

            for row in 0..m_now {
                let slice = &ref_host[row * vocab..(row + 1) * vocab];
                let (exp_v, exp_l) = slice
                    .iter()
                    .copied()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                    .expect("non-empty vocab");
                assert_eq!(z32(got_t[row]), exp_v, "MXFP8 greedy M={m_now} row={row}");
                assert!(
                    (got_l[row] - exp_l).abs() <= 1e-4 * (exp_l.abs() + 1.0),
                    "MXFP8 greedy logit M={m_now} row={row}"
                );
            }
        }

        // 2. Exact Gumbel-max sampling at T=0.6 and T=1.0 across all 16 rows (including heavy-tail + near-ties).
        for &temp in &[0.6f32, 1.0f32] {
            let seed = 0xDEAD_BEEF_CAFE_5678u64;
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_progressive_lm_head_select_mxfp8_bf16(
                        x_dev.as_ptr(),
                        w_dev.as_ptr(),
                        w_mxfp8.as_ptr(),
                        w_sf.as_ptr(),
                        w_meta.as_ptr(),
                        ws_x_norm.as_mut_ptr(),
                        ws_x_err.as_mut_ptr(),
                        ws_floor.as_mut_ptr(),
                        ws_coarse.as_mut_ptr(),
                        ws_cands.as_mut_ptr(),
                        ws_cnt.as_mut_ptr(),
                        out_toks.as_mut_ptr(),
                        std::ptr::null_mut(),
                        d32(max_m),
                        d32(vocab),
                        d32(hidden),
                        d32(max_cands),
                        temp,
                        seed,
                        stream.raw(),
                    )
                },
                "prog_mxfp8_gumbel",
            )
            .expect("prog_mxfp8_gumbel");
            let mut got_t = vec![0u32; max_m];
            out_toks.copy_to_host(&mut got_t, &stream).expect("d2h gumbel");
            stream.sync().expect("sync gumbel");
            for row in 0..max_m {
                let row_u32 = u32::try_from(row).expect("row fits u32");
                let slice = &ref_host[row * vocab..(row + 1) * vocab];
                let mut best_v = 0usize;
                let mut best_sc = f32::NEG_INFINITY;
                for (v, &lg) in slice.iter().enumerate() {
                    let v_u32 = u32::try_from(v).expect("v fits u32");
                    let sc = lg / temp + cpu_gumbel(seed, row_u32, v_u32);
                    if sc > best_sc {
                        best_sc = sc;
                        best_v = v;
                    }
                }
                assert_eq!(z32(got_t[row]), best_v, "MXFP8 Gumbel T={temp} row={row}");
            }
        }

        // 3. Adversarial all-equal overflow fallback (zero host sync, exact lowest-index tie-break) + CUDA Graph!
        let adv_w_host = vec![bf16::from_f32(0.05).to_bits(); vocab * hidden];
        let adv_w_dev = DeviceBuf::from_slice(&adv_w_host, &stream).expect("adv_w");
        let mut adv_q8 = DeviceBuf::<u8>::alloc(vocab * hidden).expect("adv_q8");
        let mut adv_sf = DeviceBuf::<u8>::alloc(scale_bytes).expect("adv_sf");
        let mut adv_meta = DeviceBuf::<f32>::alloc(vocab * 2).expect("adv_meta");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_pack_mxfp8_bf16(
                    adv_w_dev.as_ptr(),
                    adv_q8.as_mut_ptr(),
                    adv_sf.as_mut_ptr(),
                    adv_meta.as_mut_ptr(),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "pack_adv_mxfp8",
        )
        .expect("pack_adv_mxfp8");
        // Warm cuBLASLt plan for M=4 before CUDA Graph capture.
        let run_adv = |st: &CudaStream| -> Result<()> {
            check_cuda(
                // SAFETY: owned buffers outlive stream/graph execution.
                unsafe {
                    ffi::ds_progressive_lm_head_select_mxfp8_bf16(
                        x_dev.as_ptr(),
                        adv_w_dev.as_ptr(),
                        adv_q8.as_ptr(),
                        adv_sf.as_ptr(),
                        adv_meta.as_ptr(),
                        ws_x_norm.as_ptr().cast_mut(),
                        ws_x_err.as_ptr().cast_mut(),
                        ws_floor.as_ptr().cast_mut(),
                        ws_coarse.as_ptr().cast_mut(),
                        ws_cands.as_ptr().cast_mut(),
                        ws_cnt.as_ptr().cast_mut(),
                        out_toks.as_ptr().cast_mut(),
                        std::ptr::null_mut(),
                        4,
                        d32(vocab),
                        d32(hidden),
                        64,
                        0.0,
                        0,
                        st.raw(),
                    )
                },
                "prog_adv_mxfp8",
            )
        };
        run_adv(&stream).expect("warm adv");
        stream.sync().expect("sync warm adv");
        let adv_graph = CudaGraphExec::capture(&stream, run_adv).expect("capture adv graph");
        adv_graph.launch(&stream).expect("launch adv graph");
        let mut adv_tok = vec![999u32; max_m];
        let mut adv_cnt = vec![0u32; max_m];
        out_toks.copy_to_host(&mut adv_tok, &stream).expect("d2h adv_tok");
        ws_cnt.copy_to_host(&mut adv_cnt, &stream).expect("d2h adv_cnt");
        stream.sync().expect("sync adv");
        for row in 0..4 {
            assert!(adv_cnt[row] > 64, "all-equal row={row} must trigger overflow fallback");
            assert_eq!(adv_tok[row], 0, "deterministic lowest-index tie-break row={row}");
        }
    }

    #[test]
    #[ignore = "explicit GB300 SM103 DeepSeek-V4.1 shape benchmark (run with --ignored --nocapture)"]
    #[expect(
        clippy::too_many_lines,
        reason = "single GB300 matched benchmark comparing MXFP8 Tensor-Core progressive lm_head vs cuBLASLt BF16 GEMM + argmax across M=1..16"
    )]
    fn test_progressive_lm_head_mxfp8_ds41_bench() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");
        let mut rng = SplitMix64(0xD541_900D_C0DE_1234);

        // Exact DeepSeek-V4.1-Flash-1214 shape (~1.9 GiB total HBM, fits comfortably in 5.4 GiB free).
        let vocab = 129_280usize;
        let hidden = 5_120usize;
        let max_m = 16usize;
        let max_cands = 1_024usize;
        let scale_bytes = progressive_lm_head_mxfp8_scale_bytes(vocab, hidden);

        let mut w_host: Vec<u16> = (0..vocab * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.04)).to_bits())
            .collect();
        let x_host: Vec<u16> = (0..max_m * hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 1.4)).to_bits())
            .collect();
        for m_idx in 0..max_m {
            let win_v = (m_idx * 7_919 + 421) % vocab;
            for k in 0..hidden {
                let xv = bf16::from_bits(x_host[m_idx * hidden + k]).to_f32();
                let cur = bf16::from_bits(w_host[win_v * hidden + k]).to_f32();
                w_host[win_v * hidden + k] = bf16::from_f32(cur + xv * 0.0065).to_bits();
            }
        }

        let w_dev = DeviceBuf::from_slice(&w_host, &stream).expect("w_dev");
        let x_dev = DeviceBuf::from_slice(&x_host, &stream).expect("x_dev");
        drop(w_host);
        drop(x_host);

        let mut w_mxfp8 = DeviceBuf::<u8>::alloc(vocab * hidden).expect("w_mxfp8");
        let mut w_sf = DeviceBuf::<u8>::alloc(scale_bytes).expect("w_sf");
        let mut w_meta = DeviceBuf::<f32>::alloc(vocab * 2).expect("w_meta");

        let ws_x_norm = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_norm");
        let ws_x_err = DeviceBuf::<f32>::alloc(max_m).expect("ws_x_err");
        let ws_floor = DeviceBuf::<u32>::alloc(max_m).expect("ws_floor");
        let ws_coarse = DeviceBuf::<u16>::alloc(max_m * vocab).expect("ws_coarse");
        let ws_cands = DeviceBuf::<u32>::alloc(max_m * max_cands).expect("ws_cands");
        let ws_cnt = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("ws_cnt");
        let out_toks = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("out_toks");
        let ref_logits = DeviceBuf::<f32>::alloc(max_m * vocab).expect("ref_logits");
        let ref_toks = DeviceBuf::from_slice(&vec![0u32; max_m], &stream).expect("ref_toks");

        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_progressive_lm_head_pack_mxfp8_bf16(
                    w_dev.as_ptr(),
                    w_mxfp8.as_mut_ptr(),
                    w_sf.as_mut_ptr(),
                    w_meta.as_mut_ptr(),
                    d32(vocab),
                    d32(hidden),
                    stream.raw(),
                )
            },
            "pack_mxfp8_ds41",
        )
        .expect("pack_mxfp8_ds41");
        stream.sync().expect("sync pack");

        let iters = 50usize;
        for &m_now in &[1usize, 2, 4, 6, 8, 12, 16] {
            let run_lt = |st: &CudaStream| -> Result<()> {
                check_cuda(
                    // SAFETY: owned buffers outlive stream/graph execution.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            ref_logits.as_ptr().cast_mut(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            st.raw(),
                        )
                    },
                    "lt_bf16_gemm_f32",
                )?;
                check_cuda(
                    // SAFETY: owned buffers outlive stream/graph execution.
                    unsafe {
                        ffi::ds_argmax_f32(
                            ref_logits.as_ptr(),
                            ref_toks.as_ptr().cast_mut(),
                            d32(m_now),
                            d32(vocab),
                            st.raw(),
                        )
                    },
                    "lt_argmax",
                )
            };
            let run_prog = |st: &CudaStream| -> Result<()> {
                check_cuda(
                    // SAFETY: owned buffers outlive stream/graph execution.
                    unsafe {
                        ffi::ds_progressive_lm_head_select_mxfp8_bf16(
                            x_dev.as_ptr(),
                            w_dev.as_ptr(),
                            w_mxfp8.as_ptr(),
                            w_sf.as_ptr(),
                            w_meta.as_ptr(),
                            ws_x_norm.as_ptr().cast_mut(),
                            ws_x_err.as_ptr().cast_mut(),
                            ws_floor.as_ptr().cast_mut(),
                            ws_coarse.as_ptr().cast_mut(),
                            ws_cands.as_ptr().cast_mut(),
                            ws_cnt.as_ptr().cast_mut(),
                            out_toks.as_ptr().cast_mut(),
                            std::ptr::null_mut(),
                            d32(m_now),
                            d32(vocab),
                            d32(hidden),
                            d32(max_cands),
                            0.0,
                            0,
                            st.raw(),
                        )
                    },
                    "prog_mxfp8",
                )
            };

            // Warm up cuBLASLt plans before timing & graph capture.
            for _ in 0..5 {
                run_lt(&stream).expect("warm lt");
                run_prog(&stream).expect("warm prog");
            }
            stream.sync().expect("sync warm");

            // Exactness check!
            let mut ref_t = vec![0u32; max_m];
            let mut got_t = vec![0u32; max_m];
            let mut surv = vec![0u32; max_m];
            ref_toks.copy_to_host(&mut ref_t, &stream).expect("d2h ref_t");
            out_toks.copy_to_host(&mut got_t, &stream).expect("d2h got_t");
            ws_cnt.copy_to_host(&mut surv, &stream).expect("d2h surv");
            stream.sync().expect("sync check");
            assert_eq!(
                &got_t[..m_now],
                &ref_t[..m_now],
                "EXACTNESS MISMATCH at V={vocab} D={hidden} M={m_now}"
            );

            // Ungraphed timing
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                run_lt(&stream).expect("run lt");
            }
            stream.sync().expect("sync lt");
            let lt_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                run_prog(&stream).expect("run prog");
            }
            stream.sync().expect("sync prog");
            let prog_us = t1.elapsed().as_secs_f64() * 1e6 / 50.0;

            // Graphed timing (matching `ds serve` decode CUDA Graphs)
            let g_lt = CudaGraphExec::capture(&stream, run_lt).expect("capture g_lt");
            let g_prog = CudaGraphExec::capture(&stream, run_prog).expect("capture g_prog");
            for _ in 0..5 {
                g_lt.launch(&stream).expect("warm g_lt");
                g_prog.launch(&stream).expect("warm g_prog");
            }
            stream.sync().expect("sync warm g");

            let tg0 = std::time::Instant::now();
            for _ in 0..iters {
                g_lt.launch(&stream).expect("run g_lt");
            }
            stream.sync().expect("sync g_lt");
            let g_lt_us = tg0.elapsed().as_secs_f64() * 1e6 / 50.0;

            let tg1 = std::time::Instant::now();
            for _ in 0..iters {
                g_prog.launch(&stream).expect("run g_prog");
            }
            stream.sync().expect("sync g_prog");
            let g_prog_us = tg1.elapsed().as_secs_f64() * 1e6 / 50.0;

            println!(
                "MXFP8_PROG_DS41_BENCH V={vocab} D={hidden} M={m_now:2}: cublaslt_bf16+argmax={lt_us:6.1}us (graph={g_lt_us:6.1}us) | prog_mxfp8={prog_us:6.1}us (graph={g_prog_us:6.1}us) | graph_speedup={:.2}x | survivors={:?}",
                g_lt_us / g_prog_us,
                &surv[..m_now]
            );
        }
    }

    #[test]
    #[ignore = "requires GB300 GPU"]
    #[expect(
        clippy::too_many_lines,
        reason = "one GPU equivalence + isolation suite covering all 4 batched DSpark kernels"
    )]
    #[expect(
        clippy::multiple_unsafe_ops_per_block,
        reason = "test kernel launches compute slab offsets in their argument lists"
    )]
    fn test_dspark_batched_kernels_equivalence_and_isolation() {
        let dev = Gb300Device::init().expect("GB300 init");
        let stream = dev.create_stream().expect("stream");
        let mut rng = SplitMix64(0xD5A4_BA7C_1234_5678);

        // 1. Stream isolation in `ds_build_dspark_topk_idxs_batch` (nb = 8, block = 5, win = 128, ring_cap = 256)
        let nb = 8usize;
        let block = 5usize;
        let win = 128usize;
        let ring_cap = 256usize;
        let row_stride_idx = win + block;
        let start_positions: [i32; 8] = [0, 3, 127, 128, 255, 256, 513, 1024];
        let mut d_sp = UvaPinnedBuf::<i32>::alloc(nb).expect("d_sp");
        d_sp.as_mut_slice().copy_from_slice(&start_positions);
        let mut d_topk = DeviceBuf::<i32>::alloc(nb * block * row_stride_idx).expect("d_topk");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_build_dspark_topk_idxs_batch(
                    d_sp.as_ptr(),
                    d_topk.as_mut_ptr(),
                    d32(win),
                    d32(ring_cap),
                    d32(block),
                    d32(nb),
                    stream.raw(),
                )
            },
            "ds_build_dspark_topk_idxs_batch",
        )
        .expect("topk batch");
        let mut got_topk = vec![0i32; nb * block * row_stride_idx];
        d_topk.copy_to_host(&mut got_topk, &stream).expect("d2h topk");
        stream.sync().expect("sync topk");
        for (s, &sp) in start_positions.iter().enumerate() {
            for j in 0..block {
                let row = &got_topk[(s * block + j) * row_stride_idx..(s * block + j + 1) * row_stride_idx];
                for (t, &val) in row.iter().enumerate().take(win) {
                    let ti = d32(t);
                    let expected = if ti <= sp { (sp - ti) % d32(ring_cap) } else { -1 };
                    assert_eq!(val, expected, "stream={s} j={j} win t={t}");
                }
                for j2 in 0..block {
                    let expected_self = d32(ring_cap + s * block + j2);
                    assert_eq!(
                        row[win + j2], expected_self,
                        "stream={s} j={j} self_kv[{j2}] isolation violated"
                    );
                }
            }
        }

        // 2. Greedy + Mixed Probabilistic/Greedy 5-step Markov chain equivalence (vocab = 16384, rank = 256)
        let vocab = 16_384usize;
        let rank = 256usize;
        let m_embed_h: Vec<u16> = (0..vocab * rank)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.25)).to_bits())
            .collect();
        let m_head_h: Vec<u16> = (0..vocab * rank)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.25)).to_bits())
            .collect();
        let m_embed_d = DeviceBuf::from_slice(&m_embed_h, &stream).expect("m_embed");
        let m_head_d = DeviceBuf::from_slice(&m_head_h, &stream).expect("m_head");

        let base_logits_h: Vec<f32> = (0..nb * block * vocab)
            .map(|_| nar32(rng.next_f64_signed() * 2.5))
            .collect();
        let first_toks: [u32; 8] = [7, 131, 4099, 8192, 12345, 511, 2048, 16000];

        // 2a. Greedy bit-exact equivalence (serial vs batched) + timing
        let logits_greedy_d = DeviceBuf::from_slice(&base_logits_h, &stream).expect("logits_g");
        let mut ser_out_d = UvaPinnedBuf::<u32>::alloc(block + 1).expect("ser_out");
        let mut ser_greedy_toks = [[0u32; 5]; 8];
        let t_ser0 = std::time::Instant::now();
        for s in 0..nb {
            ser_out_d.as_mut_slice()[0] = first_toks[s];
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            for step in 0..block {
                check_cuda(
                    // SAFETY: owned buffers outlive stream sync.
                    unsafe {
                        ffi::ds_dspark_markov_add_argmax_f32(
                            logits_greedy_d.as_ptr().cast_mut().add((s * block + step) * vocab),
                            m_embed_d.as_ptr(),
                            m_head_d.as_ptr(),
                            ser_out_d.as_ptr().add(step),
                            ser_out_d.as_mut_ptr().add(step + 1),
                            d32(vocab),
                            d32(rank),
                            stream.raw(),
                        )
                    },
                    "ser_markov_argmax",
                )
                .expect("ser argmax");
            }
            stream.sync().expect("sync ser argmax");
            ser_greedy_toks[s].copy_from_slice(&ser_out_d.as_slice()[1..=block]);
        }
        let ser_greedy_us = t_ser0.elapsed().as_secs_f64() * 1e6;

        let mut bat_out_d = UvaPinnedBuf::<u32>::alloc(nb * (block + 1)).expect("bat_out");
        for (s, &ft) in first_toks.iter().enumerate() {
            bat_out_d.as_mut_slice()[s * (block + 1)] = ft;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let t_bat0 = std::time::Instant::now();
        for step in 0..block {
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_dspark_markov_add_argmax_batch_f32(
                        logits_greedy_d.as_ptr().cast_mut().add(step * vocab),
                        m_embed_d.as_ptr(),
                        m_head_d.as_ptr(),
                        bat_out_d.as_ptr().add(step),
                        bat_out_d.as_mut_ptr().add(step + 1),
                        d32(nb),
                        d32(block * vocab),
                        d32(block + 1),
                        d32(vocab),
                        d32(rank),
                        stream.raw(),
                    )
                },
                "bat_markov_argmax",
            )
            .expect("bat argmax");
        }
        stream.sync().expect("sync bat argmax");
        let bat_greedy_us = t_bat0.elapsed().as_secs_f64() * 1e6;
        for (s, ser_toks) in ser_greedy_toks.iter().enumerate() {
            let got = &bat_out_d.as_slice()[s * (block + 1) + 1..s * (block + 1) + 1 + block];
            assert_eq!(got, ser_toks, "greedy mismatch on stream {s}");
        }

        // 2b. Mixed greedy + stochastic equivalence + direct DsDistMeta reuse in reject_sample_k_reuse_f32
        let temps_h: [f32; 8] = [0.0, 0.7, 1.0, 0.0, 0.5, 0.9, 0.0, 0.8];
        let top_ps_h: [f32; 8] = [1.0, 0.9, 0.95, 1.0, 0.85, 0.92, 1.0, 0.9];
        let rng_u_h: Vec<f32> = (0..nb * block)
            .map(|_| nar32((rng.next_f64_signed() * 0.5 + 0.5).clamp(0.01, 0.99)))
            .collect();

        let logits_ser_prob_d = DeviceBuf::from_slice(&base_logits_h, &stream).expect("logits_sp");
        let logits_bat_prob_d = DeviceBuf::from_slice(&base_logits_h, &stream).expect("logits_bp");
        let mut d_ser_temp = UvaPinnedBuf::<f32>::alloc(1).expect("ser_temp");
        let mut d_ser_topp = UvaPinnedBuf::<f32>::alloc(1).expect("ser_topp");
        let mut d_ser_rng = UvaPinnedBuf::<f32>::alloc(block).expect("ser_rng");
        let mut ser_prob_toks = [[0u32; 5]; 8];
        for s in 0..nb {
            ser_out_d.as_mut_slice()[0] = first_toks[s];
            d_ser_temp.as_mut_slice()[0] = temps_h[s];
            d_ser_topp.as_mut_slice()[0] = top_ps_h[s];
            d_ser_rng.as_mut_slice().copy_from_slice(&rng_u_h[s * block..(s + 1) * block]);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            for step in 0..block {
                check_cuda(
                    // SAFETY: owned buffers outlive stream sync.
                    unsafe {
                        ffi::ds_dspark_markov_add_sample_save_meta_f32(
                            logits_ser_prob_d.as_ptr().cast_mut().add((s * block + step) * vocab),
                            m_embed_d.as_ptr(),
                            m_head_d.as_ptr(),
                            ser_out_d.as_ptr().add(step),
                            d_ser_temp.as_ptr(),
                            d_ser_topp.as_ptr(),
                            d_ser_rng.as_ptr().add(step),
                            ser_out_d.as_mut_ptr().add(step + 1),
                            d32(vocab),
                            d32(rank),
                            d32(6 + step),
                            stream.raw(),
                        )
                    },
                    "ser_markov_prob",
                )
                .expect("ser prob");
            }
            stream.sync().expect("sync ser prob");
            ser_prob_toks[s].copy_from_slice(&ser_out_d.as_slice()[1..=block]);
        }

        let mut d_temps = UvaPinnedBuf::<f32>::alloc(nb).expect("d_temps");
        let mut d_top_ps = UvaPinnedBuf::<f32>::alloc(nb).expect("d_top_ps");
        let mut d_rng_u = UvaPinnedBuf::<f32>::alloc(nb * block).expect("d_rng_u");
        d_temps.as_mut_slice().copy_from_slice(&temps_h);
        d_top_ps.as_mut_slice().copy_from_slice(&top_ps_h);
        d_rng_u.as_mut_slice().copy_from_slice(&rng_u_h);
        for (s, &ft) in first_toks.iter().enumerate() {
            bat_out_d.as_mut_slice()[s * (block + 1)] = ft;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        for step in 0..block {
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_dspark_markov_add_sample_save_meta_batch_f32(
                        logits_bat_prob_d.as_ptr().cast_mut().add(step * vocab),
                        m_embed_d.as_ptr(),
                        m_head_d.as_ptr(),
                        bat_out_d.as_ptr().add(step),
                        d_temps.as_ptr(),
                        d_top_ps.as_ptr(),
                        d_rng_u.as_ptr().add(step),
                        bat_out_d.as_mut_ptr().add(step + 1),
                        d32(nb),
                        d32(block * vocab),
                        d32(block + 1),
                        d32(block),
                        d32(vocab),
                        d32(rank),
                        d32(12 + step),
                        d32(block),
                        stream.raw(),
                    )
                },
                "bat_markov_prob",
            )
            .expect("bat prob");
        }
        stream.sync().expect("sync bat prob");

        let mut ser_logits_out = vec![0.0f32; nb * block * vocab];
        let mut bat_logits_out = vec![0.0f32; nb * block * vocab];
        logits_ser_prob_d.copy_to_host(&mut ser_logits_out, &stream).expect("d2h sp");
        logits_bat_prob_d.copy_to_host(&mut bat_logits_out, &stream).expect("d2h bp");
        stream.sync().expect("sync logits");
        for (s, ser_toks) in ser_prob_toks.iter().enumerate() {
            let got = &bat_out_d.as_slice()[s * (block + 1) + 1..s * (block + 1) + 1 + block];
            if temps_h[s] <= 1e-4 {
                assert_eq!(got, ser_toks, "greedy stream {s} in mixed batch must be bit-exact");
                let l_base = s * block * vocab;
                assert_eq!(
                    &bat_logits_out[l_base..l_base + block * vocab],
                    &ser_logits_out[l_base..l_base + block * vocab],
                    "greedy stream {s} Markov logits must be bit-exact"
                );
            } else {
                // Step-0 Markov-augmented logits share identical `first_toks[s]`, so they must be bit-exact.
                let l0 = s * block * vocab;
                assert_eq!(
                    &bat_logits_out[l0..l0 + vocab],
                    &ser_logits_out[l0..l0 + vocab],
                    "stochastic stream {s} step-0 Markov logits must be bit-exact"
                );
                assert!(
                    got.iter().all(|&tok| usize::try_from(tok).is_ok_and(|u| u < vocab)),
                    "stochastic stream {s} emitted out-of-range token: {got:?}"
                );
            }
        }

        // Verify saved DsDistMeta at slots `12 + s * 5 ..` works directly in `ds_dspark_reject_sample_k_reuse_f32`!
        let target_logits_h: Vec<f32> = (0..(block + 1) * vocab)
            .map(|_| nar32(rng.next_f64_signed() * 2.5))
            .collect();
        let target_logits_d = DeviceBuf::from_slice(&target_logits_h, &stream).expect("target_l");
        let mut d_draft_ids = UvaPinnedBuf::<u32>::alloc(nb * block).expect("d_draft_ids");
        let mut d_rej_params = UvaPinnedBuf::<f32>::alloc(8).expect("d_rej_params");
        let mut d_rej_toks_reuse = UvaPinnedBuf::<u32>::alloc(block + 1).expect("d_rej_toks_reuse");
        let mut d_rej_cnt_reuse = UvaPinnedBuf::<u32>::alloc(1).expect("d_rej_cnt_reuse");
        let mut d_rej_toks_ref = UvaPinnedBuf::<u32>::alloc(block + 1).expect("d_rej_toks_ref");
        let mut d_rej_cnt_ref = UvaPinnedBuf::<u32>::alloc(1).expect("d_rej_cnt_ref");
        for s in 0..nb {
            d_draft_ids.as_mut_slice()[s * block..(s + 1) * block]
                .copy_from_slice(&bat_out_d.as_slice()[s * (block + 1) + 1..s * (block + 1) + 1 + block]);
        }
        for s in [1usize, 2, 4, 5, 7] {
            let p = d_rej_params.as_mut_slice();
            p[0] = temps_h[s];
            p[1] = top_ps_h[s];
            for i in 0..6 {
                p[2 + i] = nar32((rng.next_f64_signed() * 0.5 + 0.5).clamp(0.05, 0.95));
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            let k_s = (s % 5) + 1;
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_dspark_reject_sample_k_reuse_f32(
                        target_logits_d.as_ptr(),
                        logits_bat_prob_d.as_ptr().add(s * block * vocab),
                        d_draft_ids.as_ptr().add(s * block),
                        d_rej_params.as_ptr(),
                        d_rej_toks_reuse.as_mut_ptr(),
                        d_rej_cnt_reuse.as_mut_ptr(),
                        d32(k_s),
                        d32(12 + s * block),
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "reject_reuse",
            )
            .expect("reject_reuse");
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_dspark_reject_sample_k_f32(
                        target_logits_d.as_ptr(),
                        logits_bat_prob_d.as_ptr().add(s * block * vocab),
                        d_draft_ids.as_ptr().add(s * block),
                        d_rej_params.as_ptr(),
                        d_rej_toks_ref.as_mut_ptr(),
                        d_rej_cnt_ref.as_mut_ptr(),
                        d32(k_s),
                        d32(vocab),
                        stream.raw(),
                    )
                },
                "reject_ref",
            )
            .expect("reject_ref");
            stream.sync().expect("sync reject");
            let cnt_r = d_rej_cnt_reuse.as_slice()[0];
            let cnt_e = d_rej_cnt_ref.as_slice()[0];
            assert_eq!(cnt_r, cnt_e, "reject count mismatch on stream {s}");
            let cnt_u = usize::try_from(cnt_r).expect("fits usize");
            assert_eq!(
                &d_rej_toks_reuse.as_slice()[..cnt_u],
                &d_rej_toks_ref.as_slice()[..cnt_u],
                "reject tokens mismatch on stream {s}"
            );
        }

        // 3. Confidence head batched equivalence with stride-6 prev_tok_ids vs stride-5 activations
        let c_hidden = 512usize;
        let c_hc = 4usize;
        let c_x: Vec<u16> = (0..nb * block * c_hc * c_hidden)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.4)).to_bits())
            .collect();
        let c_pm: Vec<f32> = (0..nb * block * c_hc)
            .map(|_| nar32(rng.next_f64_signed() * 0.5 + 0.25))
            .collect();
        let c_w: Vec<u16> = (0..(c_hidden + rank))
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.25)).to_bits())
            .collect();
        let conf_x_dev = DeviceBuf::from_slice(&c_x, &stream).expect("conf_x_dev");
        let conf_pm_dev = DeviceBuf::from_slice(&c_pm, &stream).expect("conf_pm_dev");
        let conf_weight_dev = DeviceBuf::from_slice(&c_w, &stream).expect("conf_weight_dev");
        let mut c_out_bat = UvaPinnedBuf::<f32>::alloc(nb * block).expect("c_out_bat");
        let mut c_out_ser = UvaPinnedBuf::<f32>::alloc(block).expect("c_out_ser");
        check_cuda(
            // SAFETY: owned buffers outlive stream sync.
            unsafe {
                ffi::ds_dspark_confidence_hc_batch_f32(
                    conf_x_dev.as_ptr(),
                    conf_pm_dev.as_ptr(),
                    m_embed_d.as_ptr(),
                    bat_out_d.as_ptr(),
                    conf_weight_dev.as_ptr(),
                    c_out_bat.as_mut_ptr(),
                    d32(nb),
                    d32(block),
                    d32(block),
                    d32(block + 1),
                    d32(c_hidden),
                    d32(c_hc),
                    d32(rank),
                    d32(vocab),
                    1.0,
                    stream.raw(),
                )
            },
            "conf_batch",
        )
        .expect("conf_batch");
        stream.sync().expect("sync conf_batch");
        for s in 0..nb {
            check_cuda(
                // SAFETY: owned buffers outlive stream sync.
                unsafe {
                    ffi::ds_dspark_confidence_hc_f32(
                        conf_x_dev.as_ptr().add(s * block * c_hc * c_hidden),
                        conf_pm_dev.as_ptr().add(s * block * c_hc),
                        m_embed_d.as_ptr(),
                        bat_out_d.as_ptr().add(s * (block + 1)),
                        conf_weight_dev.as_ptr(),
                        c_out_ser.as_mut_ptr(),
                        d32(block),
                        d32(c_hidden),
                        d32(c_hc),
                        d32(rank),
                        d32(vocab),
                        1.0,
                        stream.raw(),
                    )
                },
                "conf_ser",
            )
            .expect("conf_ser");
            stream.sync().expect("sync conf_ser");
            assert_eq!(
                &c_out_bat.as_slice()[s * block..(s + 1) * block],
                c_out_ser.as_slice(),
                "confidence head mismatch on stream {s}"
            );
        }

        println!(
            "DSPARK_BATCHED_KERNELS_OK nb={nb} V={vocab}: greedy_5step serial={ser_greedy_us:.1}us batched={bat_greedy_us:.1}us speedup={:.2}x",
            ser_greedy_us / bat_greedy_us
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end GPU fixture comparing reference chunk-major partials vs coalesced layer-major accum"
    )]
    fn test_moe_prefill_mxfp4_accum_matches_partials_coalesced_cold() {
        let _dev = Gb300Device::init().expect("GB300 SM103 ATS init");
        let stream = CudaStream::new().expect("stream");
        let hidden = 5120usize;
        let inter = 2304usize;
        let topk = 6usize;
        let n_exp = 6usize;
        let m = 96usize;
        let w1_bytes = inter * (hidden / 2);
        let w1_sc_bytes = inter * (hidden / 32);
        let w2_bytes = hidden * (inter / 2);
        let w2_sc_bytes = hidden * (inter / 32);

        // Experts 0..3 hot in HBM, experts 4..5 cold (is_hbm = 0).
        let w2_specs: [(u8, u8, i32); 6] = [
            (0x22, 127, 1),
            (0xAA, 126, 1),
            (0x22, 125, 1),
            (0xAA, 124, 1),
            (0x22, 123, 0),
            (0xAA, 122, 0),
        ];
        let mut bufs: Vec<[DeviceBuf<u8>; 6]> = Vec::with_capacity(n_exp);
        let mut ptrs = Vec::with_capacity(n_exp);
        for &(packed, exp_sc, is_hbm) in &w2_specs {
            let w1 = DeviceBuf::from_slice(&vec![0x22u8; w1_bytes], &stream).unwrap();
            let w1_sc = DeviceBuf::from_slice(&vec![115u8; w1_sc_bytes], &stream).unwrap();
            let w2 = DeviceBuf::from_slice(&vec![packed; w2_bytes], &stream).unwrap();
            let w2_sc = DeviceBuf::from_slice(&vec![exp_sc; w2_sc_bytes], &stream).unwrap();
            let w3 = DeviceBuf::from_slice(&vec![0x22u8; w1_bytes], &stream).unwrap();
            let w3_sc = DeviceBuf::from_slice(&vec![115u8; w1_sc_bytes], &stream).unwrap();
            ptrs.push(ffi::DsMxfp4ExpertPtrs {
                w1: w1.as_ptr(),
                w1_scale: w1_sc.as_ptr(),
                w2: w2.as_ptr(),
                w2_scale: w2_sc.as_ptr(),
                w3: w3.as_ptr(),
                w3_scale: w3_sc.as_ptr(),
                is_hbm,
            });
            bufs.push([w1, w1_sc, w2, w2_sc, w3, w3_sc]);
        }
        let ptrs_dev = DeviceBuf::from_slice(&ptrs, &stream).unwrap();

        // Build 2 distinct chunks (G=2) that both route to cold experts 4 & 5.
        let mut a_hosts = Vec::with_capacity(2);
        let mut idx_hosts = Vec::with_capacity(2);
        let mut w_hosts = Vec::with_capacity(2);
        for g in 0..2 {
            let val = if g == 0 { 1.0f32 } else { 0.5f32 };
            a_hosts.push(vec![bf16::from_f32(val).to_bits(); m * hidden]);
            idx_hosts.push(
                (0..m * topk)
                    .map(|i| d32((i + g + i / topk) % n_exp))
                    .collect::<Vec<i32>>(),
            );
            w_hosts.push(vec![1.0f32; m * topk]);
        }

        // Reference: sequential chunk-major prepare_and_hbm_partials + cold_range_partials.
        let mut ref_sums = Vec::with_capacity(2);
        let mut act_ws = DeviceBuf::<u16>::alloc(m * topk * inter).unwrap();
        for g in 0..2 {
            let a_dev = DeviceBuf::from_slice(&a_hosts[g], &stream).unwrap();
            let idx_dev = DeviceBuf::from_slice(&idx_hosts[g], &stream).unwrap();
            let w_dev = DeviceBuf::from_slice(&w_hosts[g], &stream).unwrap();
            let mut a_ws = DeviceBuf::<u16>::alloc(m * hidden).unwrap();
            let mut g_ws = DeviceBuf::<i32>::alloc(65_536).unwrap();
            let mut c_meta = UvaPinnedBuf::<i32>::alloc(1 + 3 * 384).unwrap();
            let mut partials = DeviceBuf::<f32>::alloc(m * topk * hidden).unwrap();
            check_cuda(
                // SAFETY: all buffers sized for m tokens on stream.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_prepare_and_hbm_partials(
                        a_dev.as_ptr(),
                        ptrs_dev.as_ptr(),
                        std::ptr::null(),
                        idx_dev.as_ptr(),
                        w_dev.as_ptr(),
                        a_ws.as_mut_ptr(),
                        act_ws.as_mut_ptr(),
                        partials.as_mut_ptr(),
                        g_ws.as_mut_ptr(),
                        c_meta.as_mut_ptr(),
                        std::ptr::null_mut(),
                        d32(m),
                        d32(topk),
                        d32(n_exp),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "ref_hbm_partials",
            )
            .unwrap();
            stream.sync().unwrap();
            let n_uva = uz(c_meta.as_slice()[0]);
            assert_eq!(n_uva, 2, "chunk {g} must route to both cold experts 4 and 5");
            let ts = c_meta.as_slice()[1 + 384];
            let te = c_meta.as_slice()[1 + 2 * 384 + (n_uva - 1)];
            check_cuda(
                // SAFETY: all buffers sized for m tokens on stream.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_cold_range_partials(
                        a_ws.as_ptr(),
                        ptrs_dev.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        w_dev.as_ptr(),
                        act_ws.as_mut_ptr(),
                        partials.as_mut_ptr(),
                        g_ws.as_ptr(),
                        ts,
                        te,
                        d32(m),
                        d32(topk),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "ref_cold_partials",
            )
            .unwrap();
            let mut p_host = vec![0.0f32; m * topk * hidden];
            partials.copy_to_host(&mut p_host, &stream).unwrap();
            stream.sync().unwrap();
            let mut sum_host = vec![0.0f32; m * hidden];
            for tok in 0..m {
                for d_i in 0..hidden {
                    let mut acc = 0.0f32;
                    for s in 0..topk {
                        acc += p_host[(tok * topk + s) * hidden + d_i];
                    }
                    sum_host[tok * hidden + d_i] = acc;
                }
            }
            ref_sums.push(sum_host);
        }

        // Layer-major coalesced path: Phase 1 (both chunks HBM accum) -> Phase 2 (shared cold).
        let mut a_ws_g = Vec::with_capacity(2);
        let mut w_dev_g = Vec::with_capacity(2);
        let mut g_ws_g = Vec::with_capacity(2);
        let mut c_meta_g = Vec::with_capacity(2);
        let mut acc_g = Vec::with_capacity(2);
        for g in 0..2 {
            let a_dev = DeviceBuf::from_slice(&a_hosts[g], &stream).unwrap();
            let idx_dev = DeviceBuf::from_slice(&idx_hosts[g], &stream).unwrap();
            let w_dev = DeviceBuf::from_slice(&w_hosts[g], &stream).unwrap();
            let mut a_ws = DeviceBuf::<u16>::alloc(m * hidden).unwrap();
            let mut g_ws = DeviceBuf::<i32>::alloc(65_536).unwrap();
            let mut c_meta = UvaPinnedBuf::<i32>::alloc(1 + 3 * 384).unwrap();
            let mut acc = DeviceBuf::<f32>::alloc(m * hidden).unwrap();
            acc.zero_async(&stream).unwrap();
            check_cuda(
                // SAFETY: all buffers sized for m tokens on stream.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_prepare_and_hbm_accum(
                        a_dev.as_ptr(),
                        ptrs_dev.as_ptr(),
                        std::ptr::null(),
                        idx_dev.as_ptr(),
                        w_dev.as_ptr(),
                        a_ws.as_mut_ptr(),
                        act_ws.as_mut_ptr(),
                        acc.as_mut_ptr(),
                        g_ws.as_mut_ptr(),
                        c_meta.as_mut_ptr(),
                        std::ptr::null_mut(),
                        d32(m),
                        d32(topk),
                        d32(n_exp),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "grp_hbm_accum",
            )
            .unwrap();
            a_ws_g.push(a_ws);
            w_dev_g.push(w_dev);
            g_ws_g.push(g_ws);
            c_meta_g.push(c_meta);
            acc_g.push(acc);
        }
        stream.sync().unwrap();
        for g in 0..2 {
            let n_uva = uz(c_meta_g[g].as_slice()[0]);
            let ts = c_meta_g[g].as_slice()[1 + 384];
            let te = c_meta_g[g].as_slice()[1 + 2 * 384 + (n_uva - 1)];
            check_cuda(
                // SAFETY: all buffers sized for m tokens on stream.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_cold_range_accum(
                        a_ws_g[g].as_ptr(),
                        ptrs_dev.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        w_dev_g[g].as_ptr(),
                        act_ws.as_mut_ptr(),
                        acc_g[g].as_mut_ptr(),
                        g_ws_g[g].as_ptr(),
                        ts,
                        te,
                        d32(m),
                        d32(topk),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "grp_cold_accum",
            )
            .unwrap();
        }
        for g in 0..2 {
            let mut got = vec![0.0f32; m * hidden];
            acc_g[g].copy_to_host(&mut got, &stream).unwrap();
            stream.sync().unwrap();
            let mut max_diff = 0.0f32;
            for (a, b) in got.iter().zip(&ref_sums[g]) {
                max_diff = max_diff.max((a - b).abs());
            }
            assert!(
                max_diff <= 1e-3,
                "chunk {g} layer-major accum diverged from chunk-major partials: max_diff={max_diff}"
            );
        }
        drop(bufs);
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "end-to-end GPU test covering appender, indexer, and MLA paged vs contiguous bit-exact equivalence")]
    fn gb300_paged_kv_appender_indexer_mla_bit_exact() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");
        let mut rng = SplitMix64(0x9A6E_D0C0_FFEE_2026);

        let head_dim = 512usize;
        let idx_dim = 128usize;
        let rope_dim = 64usize;
        let n_heads = 64usize;
        let n_idx_heads = 32usize;
        let o_groups = 8usize;
        let window_size = 128usize;
        let index_topk = 512usize;
        let page_size = 256usize;
        let max_pages = 3usize;
        let max_comp_len = max_pages * page_size; // 768 > index_topk (512)
        let n_slots = 2usize;
        let num_phys_pages = n_slots * max_pages; // 6 physical pages
        let n_comp_per_slot = 600usize; // crosses 2 page boundaries (pages 0, 1, 2)

        let cos_sin_host = precompute_yarn_cos_sin(rope_dim, 2048, 0, 10000.0, 1.0, 32.0, 1.0);
        let cos_sin_dev = DeviceBuf::from_slice(&cos_sin_host, &stream).expect("cos_sin");

        // Scrambled non-identity page table: slot 0 -> [5, 2, 0], slot 1 -> [4, 1, 3].
        let pt_host: Vec<i32> = vec![5, 2, 0, 4, 1, 3];
        let mut pt_uva = UvaPinnedBuf::<i32>::alloc(n_slots * max_pages).expect("pt_uva");
        pt_uva.as_mut_slice().copy_from_slice(&pt_host);
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        // 1. Compare FP4 appender: contiguous vs paged (ratio = 1, 600 entries x 2 slots = 1200 tokens).
        let n_app = n_slots * n_comp_per_slot;
        let idx_k_raw_h: Vec<f32> = (0..n_app * idx_dim)
            .map(|_| nar32(rng.next_f64_signed() * 2.0))
            .collect();
        let idx_k_nw_h: Vec<u16> = (0..idx_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.3 + 1.0)).to_bits())
            .collect();
        let comp_lat_h: Vec<u16> = (0..n_app * head_dim)
            .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 2.0)).to_bits())
            .collect();
        let mut app_pos_h = Vec::with_capacity(n_app);
        let mut app_slots_h = Vec::with_capacity(n_app);
        for slot in 0..n_slots {
            for c in 0..n_comp_per_slot {
                app_pos_h.push(d32(c));
                app_slots_h.push(d32(slot));
            }
        }
        let idx_k_raw_d = DeviceBuf::from_slice(&idx_k_raw_h, &stream).unwrap();
        let idx_k_nw_d = DeviceBuf::from_slice(&idx_k_nw_h, &stream).unwrap();
        let comp_lat_d = DeviceBuf::from_slice(&comp_lat_h, &stream).unwrap();
        let app_pos_d = DeviceBuf::from_slice(&app_pos_h, &stream).unwrap();
        let app_slots_d = DeviceBuf::from_slice(&app_slots_h, &stream).unwrap();

        let mut contig_idx_k =
            UvaAtsBuf::<u8>::alloc(n_slots * max_comp_len * INDEX_K_BYTES).unwrap();
        let mut contig_comp_kv =
            UvaAtsBuf::<u8>::alloc(n_slots * max_comp_len * COMP_KV_BYTES).unwrap();
        let mut paged_idx_k =
            UvaAtsBuf::<u8>::alloc(num_phys_pages * page_size * INDEX_K_BYTES).unwrap();
        let mut paged_comp_kv =
            UvaAtsBuf::<u8>::alloc(num_phys_pages * page_size * COMP_KV_BYTES).unwrap();

        check_cuda(
            // SAFETY: all buffers sized for n_app tokens on stream.
            unsafe {
                ffi::ds_indexer_append_k_and_rope_latent_fp4(
                    idx_k_raw_d.as_ptr(),
                    idx_k_nw_d.as_ptr(),
                    comp_lat_d.as_ptr(),
                    cos_sin_dev.as_ptr(),
                    app_pos_d.as_ptr(),
                    app_slots_d.as_ptr(),
                    contig_idx_k.as_mut_ptr(),
                    contig_comp_kv.as_mut_ptr(),
                    d32(max_comp_len),
                    d32(n_app),
                    1,
                    d32(head_dim),
                    d32(idx_dim),
                    d32(rope_dim),
                    1e-20,
                    stream.raw(),
                )
            },
            "append_contig",
        )
        .unwrap();
        check_cuda(
            // SAFETY: all buffers sized for n_app tokens on stream.
            unsafe {
                ffi::ds_indexer_append_k_and_rope_latent_fp4_paged(
                    idx_k_raw_d.as_ptr(),
                    idx_k_nw_d.as_ptr(),
                    comp_lat_d.as_ptr(),
                    cos_sin_dev.as_ptr(),
                    app_pos_d.as_ptr(),
                    app_slots_d.as_ptr(),
                    paged_idx_k.as_mut_ptr(),
                    paged_comp_kv.as_mut_ptr(),
                    pt_uva.as_ptr(),
                    d32(max_pages),
                    d32(max_comp_len),
                    d32(n_app),
                    1,
                    d32(head_dim),
                    d32(idx_dim),
                    d32(rope_dim),
                    1e-20,
                    stream.raw(),
                )
            },
            "append_paged",
        )
        .unwrap();
        stream.sync().unwrap();

        // Verify bit-exact byte equality between contiguous and scrambled paged pools.
        for slot in 0..n_slots {
            for c in 0..n_comp_per_slot {
                let phys_p = usize::try_from(pt_host[slot * max_pages + (c / page_size)]).unwrap();
                let phys_i = phys_p * page_size + (c % page_size);
                let contig_kv_off = (slot * max_comp_len + c) * COMP_KV_BYTES;
                let paged_kv_off = phys_i * COMP_KV_BYTES;
                assert_eq!(
                    &contig_comp_kv.as_slice()[contig_kv_off..contig_kv_off + COMP_KV_BYTES],
                    &paged_comp_kv.as_slice()[paged_kv_off..paged_kv_off + COMP_KV_BYTES],
                    "compress_kv mismatch at slot={slot} c={c}"
                );
                let contig_idx_off = (slot * max_comp_len + c) * INDEX_K_BYTES;
                let paged_idx_off = phys_i * INDEX_K_BYTES;
                assert_eq!(
                    &contig_idx_k.as_slice()[contig_idx_off..contig_idx_off + INDEX_K_BYTES],
                    &paged_idx_k.as_slice()[paged_idx_off..paged_idx_off + INDEX_K_BYTES],
                    "index_k mismatch at slot={slot} c={c}"
                );
            }
        }

        // 2. Compare Lightning Indexer scoring & top-k across M=1 (tc_32x128), M=4 (qtiled_8),
        //    and M=32 (tc5_shared_m128n256) with cand_mode=1 and cand_mode=2.
        let max_cand_blocks = max_comp_len / 8;
        let cand_topk_blocks = 32usize;
        for &m_idx in &[1usize, 4usize, 32usize] {
            let q_idx_h: Vec<u16> = (0..m_idx * n_idx_heads * idx_dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed())).to_bits())
                .collect();
            let w_idx_h: Vec<f32> = (0..m_idx * n_idx_heads)
                .map(|_| nar32(rng.next_f64_signed().abs() + 0.1))
                .collect();
            let q_pos_h: Vec<i32> = (0..m_idx).map(|i| d32(550 + (i % 45))).collect();
            // M=32 uses same slot (shared_k tc5 path); M=4 exercises multi-slot direct path!
            let q_slots_h: Vec<i32> = (0..m_idx)
                .map(|i| if m_idx == 4 { d32(i % 2) } else { 0 })
                .collect();
            let q_idx_d = DeviceBuf::from_slice(&q_idx_h, &stream).unwrap();
            let w_idx_d = DeviceBuf::from_slice(&w_idx_h, &stream).unwrap();
            let q_pos_d = DeviceBuf::from_slice(&q_pos_h, &stream).unwrap();
            let q_slots_d = DeviceBuf::from_slice(&q_slots_h, &stream).unwrap();

            let mut sc_c = DeviceBuf::<f32>::alloc(m_idx * max_comp_len).unwrap();
            let mut sc_p = DeviceBuf::<f32>::alloc(m_idx * max_comp_len).unwrap();
            let mut blk_scores_c = DeviceBuf::<f32>::alloc(m_idx * max_cand_blocks).unwrap();
            let mut blk_scores_p = DeviceBuf::<f32>::alloc(m_idx * max_cand_blocks).unwrap();
            let mut cand_ids_c = DeviceBuf::<i32>::alloc(m_idx * cand_topk_blocks).unwrap();
            let mut cand_ids_p = DeviceBuf::<i32>::alloc(m_idx * cand_topk_blocks).unwrap();
            let mut tk_c = DeviceBuf::<i32>::alloc(m_idx * (window_size + index_topk)).unwrap();
            let mut tk_p = DeviceBuf::<i32>::alloc(m_idx * (window_size + index_topk)).unwrap();

            for &cand_mode in &[1i32, 2i32] {
                check_cuda(
                    // SAFETY: owned buffers sized for m_idx tokens on stream.
                    unsafe {
                        ffi::ds_indexer_score_topk_candidates_ring_fp4(
                            q_idx_d.as_ptr(),
                            w_idx_d.as_ptr(),
                            contig_idx_k.as_ptr(),
                            q_pos_d.as_ptr(),
                            q_slots_d.as_ptr(),
                            sc_c.as_mut_ptr(),
                            blk_scores_c.as_mut_ptr(),
                            cand_ids_c.as_mut_ptr(),
                            tk_c.as_mut_ptr(),
                            d32(m_idx),
                            d32(window_size),
                            d32(window_size),
                            d32(index_topk),
                            1,
                            d32(max_comp_len),
                            d32(max_cand_blocks),
                            d32(cand_topk_blocks),
                            8,
                            cand_mode,
                            d32(n_idx_heads),
                            d32(idx_dim),
                            stream.raw(),
                        )
                    },
                    "idx_contig",
                )
                .unwrap();
                check_cuda(
                    // SAFETY: owned buffers sized for m_idx tokens on stream.
                    unsafe {
                        ffi::ds_indexer_score_topk_candidates_ring_fp4_paged(
                            q_idx_d.as_ptr(),
                            w_idx_d.as_ptr(),
                            paged_idx_k.as_ptr(),
                            pt_uva.as_ptr(),
                            d32(max_pages),
                            q_pos_d.as_ptr(),
                            q_slots_d.as_ptr(),
                            sc_p.as_mut_ptr(),
                            blk_scores_p.as_mut_ptr(),
                            cand_ids_p.as_mut_ptr(),
                            tk_p.as_mut_ptr(),
                            d32(m_idx),
                            d32(window_size),
                            d32(window_size),
                            d32(index_topk),
                            1,
                            d32(max_comp_len),
                            d32(max_cand_blocks),
                            d32(cand_topk_blocks),
                            8,
                            cand_mode,
                            d32(n_idx_heads),
                            d32(idx_dim),
                            stream.raw(),
                        )
                    },
                    "idx_paged",
                )
                .unwrap();
                stream.sync().unwrap();

                let mut h_tk_c = vec![0i32; m_idx * (window_size + index_topk)];
                let mut h_tk_p = vec![0i32; m_idx * (window_size + index_topk)];
                tk_c.copy_to_host(&mut h_tk_c, &stream).unwrap();
                tk_p.copy_to_host(&mut h_tk_p, &stream).unwrap();
                stream.sync().unwrap();
                assert_eq!(
                    h_tk_c, h_tk_p,
                    "indexer topk mismatch for M={m_idx} cand_mode={cand_mode}"
                );
            }
        }

        // 3. Compare Dual-KV Sparse MLA Attention: B=1 (bf16), B=4 (splitkv_64h), B=32 (fused), B=128 (tc5).
        let win_qkv_h: Vec<u8> = (0..n_slots * window_size * WIN_KV_BYTES)
            .map(|i| u8::try_from((i * 37 + 13) % 251).unwrap())
            .collect();
        let win_qkv_d = DeviceBuf::from_slice(&win_qkv_h, &stream).unwrap();
        let sink_h: Vec<f32> = (0..n_heads).map(|i| -2.0 + 0.05 * f32::from(u16::try_from(i).unwrap())).collect();
        let sink_d = DeviceBuf::from_slice(&sink_h, &stream).unwrap();
        let topk_total = window_size + index_topk;
        let sm_scale = (512.0f32).sqrt().recip();

        // B=1 BF16 path
        {
            let q_h: Vec<u16> = (0..n_heads * head_dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.5)).to_bits())
                .collect();
            let tk_h: Vec<i32> = (0..topk_total)
                .map(|t| {
                    if t < window_size {
                        d32(t)
                    } else {
                        d32(window_size + (t - window_size) % n_comp_per_slot)
                    }
                })
                .collect();
            let q_d = DeviceBuf::from_slice(&q_h, &stream).unwrap();
            let tk_d = DeviceBuf::from_slice(&tk_h, &stream).unwrap();
            let pos_d = DeviceBuf::from_slice(&[599i32], &stream).unwrap();
            let slot_d = DeviceBuf::from_slice(&[1i32], &stream).unwrap();
            let mut o_c = DeviceBuf::<u16>::alloc(n_heads * head_dim).unwrap();
            let mut o_p = DeviceBuf::<u16>::alloc(n_heads * head_dim).unwrap();
            check_cuda(
                // SAFETY: owned buffers sized for B=1 on stream.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_bf16(
                        q_d.as_ptr(),
                        win_qkv_d.as_ptr(),
                        contig_comp_kv.as_ptr(),
                        slot_d.as_ptr(),
                        sink_d.as_ptr(),
                        tk_d.as_ptr(),
                        cos_sin_dev.as_ptr(),
                        pos_d.as_ptr(),
                        o_c.as_mut_ptr(),
                        1,
                        d32(n_heads),
                        d32(head_dim),
                        d32(rope_dim),
                        d32(window_size),
                        d32(max_comp_len),
                        d32(topk_total),
                        sm_scale,
                        stream.raw(),
                    )
                },
                "mla_b1_contig",
            )
            .unwrap();
            check_cuda(
                // SAFETY: owned buffers sized for B=1 on stream.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_bf16_paged(
                        q_d.as_ptr(),
                        win_qkv_d.as_ptr(),
                        paged_comp_kv.as_ptr(),
                        pt_uva.as_ptr(),
                        d32(max_pages),
                        slot_d.as_ptr(),
                        sink_d.as_ptr(),
                        tk_d.as_ptr(),
                        cos_sin_dev.as_ptr(),
                        pos_d.as_ptr(),
                        o_p.as_mut_ptr(),
                        1,
                        d32(n_heads),
                        d32(head_dim),
                        d32(rope_dim),
                        d32(window_size),
                        d32(max_comp_len),
                        d32(topk_total),
                        sm_scale,
                        stream.raw(),
                    )
                },
                "mla_b1_paged",
            )
            .unwrap();
            let mut ho_c = vec![0u16; n_heads * head_dim];
            let mut ho_p = vec![0u16; n_heads * head_dim];
            o_c.copy_to_host(&mut ho_c, &stream).unwrap();
            o_p.copy_to_host(&mut ho_p, &stream).unwrap();
            stream.sync().unwrap();
            assert_eq!(ho_c, ho_p, "MLA B=1 BF16 paged vs contiguous mismatch");
        }

        // B=4 (splitkv_64h), B=32 (fused), B=128 (tc5_kv128) MXFP8 paths via grouped wo_a prequant readout
        let lora_rank = 64usize;
        let wo_w = DeviceBuf::from_slice(
            &vec![0x3Cu8; o_groups * lora_rank * (n_heads / o_groups * head_dim)],
            &stream,
        )
        .unwrap();
        let group_in_dim = n_heads / o_groups * head_dim;
        let wo_sf_bytes =
            o_groups * (lora_rank.div_ceil(128) * 128) * ((group_in_dim / 32).div_ceil(4) * 4);
        let wo_sf = DeviceBuf::from_slice(&vec![127u8; wo_sf_bytes], &stream).unwrap();
        for &m_mla in &[4usize, 32usize, 128usize] {
            let q_h: Vec<u16> = (0..m_mla * n_heads * head_dim)
                .map(|_| bf16::from_f32(nar32(rng.next_f64_signed() * 0.5)).to_bits())
                .collect();
            let mut tk_h = Vec::with_capacity(m_mla * topk_total);
            for row in 0..m_mla {
                for t in 0..topk_total {
                    if t < window_size {
                        tk_h.push(d32(t));
                    } else {
                        tk_h.push(d32(window_size + (t - window_size + row) % n_comp_per_slot));
                    }
                }
            }
            let pos_h: Vec<i32> = (0..m_mla).map(|i| d32(550 + (i % 50))).collect();
            let slots_h: Vec<i32> = (0..m_mla).map(|i| d32(i % n_slots)).collect();
            let q_d = DeviceBuf::from_slice(&q_h, &stream).unwrap();
            let tk_d = DeviceBuf::from_slice(&tk_h, &stream).unwrap();
            let pos_d = DeviceBuf::from_slice(&pos_h, &stream).unwrap();
            let slots_d = DeviceBuf::from_slice(&slots_h, &stream).unwrap();
            let mut out_c = DeviceBuf::<u16>::alloc(m_mla * o_groups * lora_rank).unwrap();
            let mut out_p = DeviceBuf::<u16>::alloc(m_mla * o_groups * lora_rank).unwrap();

            check_cuda(
                // SAFETY: owned buffers sized for m_mla tokens on stream.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
                        q_d.as_ptr(),
                        win_qkv_d.as_ptr(),
                        contig_comp_kv.as_ptr(),
                        slots_d.as_ptr(),
                        sink_d.as_ptr(),
                        tk_d.as_ptr(),
                        cos_sin_dev.as_ptr(),
                        pos_d.as_ptr(),
                        d32(m_mla),
                        d32(n_heads),
                        d32(head_dim),
                        d32(rope_dim),
                        d32(o_groups),
                        d32(window_size),
                        d32(max_comp_len),
                        d32(topk_total),
                        sm_scale,
                        stream.raw(),
                    )
                },
                "mla_mxfp8_contig",
            )
            .unwrap();
            check_cuda(
                // SAFETY: reads prequant MXFP8 output from MLA above.
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        wo_w.as_ptr(),
                        wo_sf.as_ptr(),
                        out_c.as_mut_ptr(),
                        d32(m_mla),
                        d32(o_groups),
                        d32(lora_rank),
                        d32(n_heads / o_groups * head_dim),
                        stream.raw(),
                    )
                },
                "wo_a_contig",
            )
            .unwrap();

            check_cuda(
                // SAFETY: owned buffers sized for m_mla tokens on stream.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8_paged(
                        q_d.as_ptr(),
                        win_qkv_d.as_ptr(),
                        paged_comp_kv.as_ptr(),
                        pt_uva.as_ptr(),
                        d32(max_pages),
                        slots_d.as_ptr(),
                        sink_d.as_ptr(),
                        tk_d.as_ptr(),
                        cos_sin_dev.as_ptr(),
                        pos_d.as_ptr(),
                        d32(m_mla),
                        d32(n_heads),
                        d32(head_dim),
                        d32(rope_dim),
                        d32(o_groups),
                        d32(window_size),
                        d32(max_comp_len),
                        d32(topk_total),
                        sm_scale,
                        stream.raw(),
                    )
                },
                "mla_mxfp8_paged",
            )
            .unwrap();
            check_cuda(
                // SAFETY: reads prequant MXFP8 output from MLA above.
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        wo_w.as_ptr(),
                        wo_sf.as_ptr(),
                        out_p.as_mut_ptr(),
                        d32(m_mla),
                        d32(o_groups),
                        d32(lora_rank),
                        d32(n_heads / o_groups * head_dim),
                        stream.raw(),
                    )
                },
                "wo_a_paged",
            )
            .unwrap();

            let mut hc = vec![0u16; m_mla * o_groups * lora_rank];
            let mut hp = vec![0u16; m_mla * o_groups * lora_rank];
            out_c.copy_to_host(&mut hc, &stream).unwrap();
            out_p.copy_to_host(&mut hp, &stream).unwrap();
            stream.sync().unwrap();
            assert_eq!(hc, hp, "MLA MXFP8 paged vs contiguous mismatch at M={m_mla}");
        }
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "end-to-end 518k paged KV indexer regression test")]
    fn gb300_long_context_518k_paged_kv_bit_exact() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");

        let idx_dim = 128usize;
        let n_idx_heads = 32usize;
        let window_size = 128usize;
        let index_topk = 512usize;
        let cand_block_size = 8usize;
        let cand_topk_blocks = 256usize;
        let page_size = 256usize;

        // 518,108 tokens at ratio=1 -> 2,024 logical pages; use max_pages=2048 (max_comp_len=524,288)
        // and place physical pages in a scrambled non-identity table spanning up to phys_page=2047.
        let max_pages = 2048usize;
        let max_comp_len = max_pages * page_size; // 524,288
        let max_cand_blocks = max_comp_len / cand_block_size; // 65,536
        let n_slots = 1usize;

        let mut pt_host: Vec<i32> = (0..max_pages).map(|p| d32(max_pages - 1 - p)).collect();
        for i in (0..max_pages).step_by(7) {
            let j = (i * 13 + 5) % max_pages;
            pt_host.swap(i, j);
        }
        let mut pt_uva = UvaPinnedBuf::<i32>::alloc(n_slots * max_pages).unwrap();
        pt_uva.as_mut_slice().copy_from_slice(&pt_host);
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        // Allocate contiguous and paged index_k pools (35 MiB each, in Node 0 ATS UVA).
        let idx_bytes = max_comp_len * INDEX_K_BYTES;
        let mut contig_idx_k = UvaAtsBuf::<u8>::alloc(idx_bytes).unwrap();
        let mut paged_idx_k = UvaAtsBuf::<u8>::alloc(idx_bytes).unwrap();
        let _ = contig_idx_k.bind_range_node0(0, idx_bytes);
        let _ = paged_idx_k.bind_range_node0(0, idx_bytes);

        {
            let c_sl = contig_idx_k.as_mut_slice();
            let p_sl = paged_idx_k.as_mut_slice();
            for (lp, &pp_i) in pt_host.iter().enumerate() {
                let pp = uz(pp_i);
                let c_base = lp * page_size * INDEX_K_BYTES;
                let p_base = pp * page_size * INDEX_K_BYTES;
                for r in 0..page_size {
                    let g_idx = lp * page_size + r;
                    let seed = u64::try_from(g_idx).unwrap().wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let c_row =
                        &mut c_sl[c_base + r * INDEX_K_BYTES..c_base + (r + 1) * INDEX_K_BYTES];
                    for (b, dst) in c_row.iter_mut().take(64).enumerate() {
                        let byte = u8::try_from((seed >> ((b & 7) * 8)) & 0xFF).unwrap();
                        *dst = byte ^ u8::try_from(b).unwrap();
                    }
                    for s_i in 0..4 {
                        c_row[64 + s_i] = 125 + u8::try_from((g_idx + s_i) & 3).unwrap();
                    }
                }
                p_sl[p_base..p_base + page_size * INDEX_K_BYTES]
                    .copy_from_slice(&c_sl[c_base..c_base + page_size * INDEX_K_BYTES]);
            }
            for &needle in &[51_810usize, 259_054usize, 466_297usize] {
                let lp = needle >> 8;
                let off = needle & 255;
                let pp = uz(pt_host[lp]);
                let c_off = needle * INDEX_K_BYTES;
                let p_off = (pp * page_size + off) * INDEX_K_BYTES;
                for b in 0..64 {
                    c_sl[c_off + b] = 0x77;
                    p_sl[p_off + b] = 0x77;
                }
                for s_i in 0..4 {
                    c_sl[c_off + 64 + s_i] = 134;
                    p_sl[p_off + 64 + s_i] = 134;
                }
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let m_c1 = 32usize;
        let score_stride_c1 = 518_112usize;
        let cand_stride_c1 = 64_768usize;
        let q_h: Vec<u16> = (0..m_c1 * n_idx_heads * idx_dim)
            .map(|_| bf16::from_f32(1.0).to_bits())
            .collect();
        let w_h: Vec<f32> = vec![1.0f32; m_c1 * n_idx_heads];
        let pos_h: Vec<i32> = (0..m_c1).map(|i| d32(518_076 + i)).collect();
        let slot_h: Vec<i32> = vec![0i32; m_c1];
        let q_d = DeviceBuf::from_slice(&q_h, &stream).unwrap();
        let w_d = DeviceBuf::from_slice(&w_h, &stream).unwrap();
        let pos_d = DeviceBuf::from_slice(&pos_h, &stream).unwrap();
        let slot_d = DeviceBuf::from_slice(&slot_h, &stream).unwrap();

        let mut score_ws = DeviceBuf::<f32>::alloc(m_c1 * score_stride_c1).unwrap();
        let mut cand_sc_ws = DeviceBuf::<f32>::alloc(m_c1 * cand_stride_c1).unwrap();
        let mut cand_c = DeviceBuf::<i32>::alloc(m_c1 * cand_topk_blocks).unwrap();
        let mut cand_p = DeviceBuf::<i32>::alloc(m_c1 * cand_topk_blocks).unwrap();
        let topk_row = window_size + index_topk;
        let mut tk_c = DeviceBuf::<i32>::alloc(m_c1 * topk_row).unwrap();
        let mut tk_p = DeviceBuf::<i32>::alloc(m_c1 * topk_row).unwrap();

        check_cuda(
            // SAFETY: all device/UVA buffers are live and sized for m_c1 tokens at 518k scale.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_strided_fp4(
                    q_d.as_ptr(),
                    w_d.as_ptr(),
                    contig_idx_k.as_ptr(),
                    pos_d.as_ptr(),
                    slot_d.as_ptr(),
                    score_ws.as_mut_ptr(),
                    cand_sc_ws.as_mut_ptr(),
                    cand_c.as_mut_ptr(),
                    tk_c.as_mut_ptr(),
                    d32(m_c1),
                    d32(window_size),
                    1024,
                    d32(index_topk),
                    1,
                    d32(max_comp_len),
                    d32(score_stride_c1),
                    d32(max_cand_blocks),
                    d32(cand_stride_c1),
                    d32(cand_topk_blocks),
                    d32(cand_block_size),
                    1,
                    d32(n_idx_heads),
                    d32(idx_dim),
                    stream.raw(),
                )
            },
            "idx_518k_m1_contig",
        )
        .unwrap();
        check_cuda(
            // SAFETY: all device/UVA buffers are live and sized for m_c1 tokens at 518k scale.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_strided_fp4_paged(
                    q_d.as_ptr(),
                    w_d.as_ptr(),
                    paged_idx_k.as_ptr(),
                    pt_uva.as_ptr(),
                    d32(max_pages),
                    pos_d.as_ptr(),
                    slot_d.as_ptr(),
                    score_ws.as_mut_ptr(),
                    cand_sc_ws.as_mut_ptr(),
                    cand_p.as_mut_ptr(),
                    tk_p.as_mut_ptr(),
                    d32(m_c1),
                    d32(window_size),
                    1024,
                    d32(index_topk),
                    1,
                    d32(max_comp_len),
                    d32(score_stride_c1),
                    d32(max_cand_blocks),
                    d32(cand_stride_c1),
                    d32(cand_topk_blocks),
                    d32(cand_block_size),
                    1,
                    d32(n_idx_heads),
                    d32(idx_dim),
                    stream.raw(),
                )
            },
            "idx_518k_m1_paged",
        )
        .unwrap();
        let mut h_cand_c = vec![0i32; m_c1 * cand_topk_blocks];
        let mut h_cand_p = vec![0i32; m_c1 * cand_topk_blocks];
        let mut h_tk_c = vec![0i32; m_c1 * topk_row];
        let mut h_tk_p = vec![0i32; m_c1 * topk_row];
        cand_c.copy_to_host(&mut h_cand_c, &stream).unwrap();
        cand_p.copy_to_host(&mut h_cand_p, &stream).unwrap();
        tk_c.copy_to_host(&mut h_tk_c, &stream).unwrap();
        tk_p.copy_to_host(&mut h_tk_p, &stream).unwrap();
        stream.sync().unwrap();
        assert_eq!(h_cand_c, h_cand_p, "518k cand_mode=1 cand_blocks mismatch");
        assert_eq!(h_tk_c, h_tk_p, "518k cand_mode=1 topk_idxs mismatch");
        for &needle in &[51_810i32, 259_054i32, 466_297i32] {
            let last_row = &h_tk_p[(m_c1 - 1) * topk_row..m_c1 * topk_row];
            assert!(
                last_row[window_size..].contains(&(1024 + needle)),
                "518k cand_mode=1 missed needle {needle}"
            );
        }

        let score_stride_c2 = cand_topk_blocks * cand_block_size; // 2048
        check_cuda(
            // SAFETY: all device/UVA buffers are live and sized for m_c1 tokens in cand_mode=2.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_strided_fp4(
                    q_d.as_ptr(),
                    w_d.as_ptr(),
                    contig_idx_k.as_ptr(),
                    pos_d.as_ptr(),
                    slot_d.as_ptr(),
                    score_ws.as_mut_ptr(),
                    cand_sc_ws.as_mut_ptr(),
                    cand_c.as_mut_ptr(),
                    tk_c.as_mut_ptr(),
                    d32(m_c1),
                    d32(window_size),
                    1024,
                    d32(index_topk),
                    1,
                    d32(max_comp_len),
                    d32(score_stride_c2),
                    d32(max_cand_blocks),
                    d32(cand_stride_c1),
                    d32(cand_topk_blocks),
                    d32(cand_block_size),
                    2,
                    d32(n_idx_heads),
                    d32(idx_dim),
                    stream.raw(),
                )
            },
            "idx_518k_m2_contig",
        )
        .unwrap();
        check_cuda(
            // SAFETY: all device/UVA buffers are live and sized for m_c1 tokens in cand_mode=2.
            unsafe {
                ffi::ds_indexer_score_topk_candidates_ring_strided_fp4_paged(
                    q_d.as_ptr(),
                    w_d.as_ptr(),
                    paged_idx_k.as_ptr(),
                    pt_uva.as_ptr(),
                    d32(max_pages),
                    pos_d.as_ptr(),
                    slot_d.as_ptr(),
                    score_ws.as_mut_ptr(),
                    cand_sc_ws.as_mut_ptr(),
                    cand_p.as_mut_ptr(),
                    tk_p.as_mut_ptr(),
                    d32(m_c1),
                    d32(window_size),
                    1024,
                    d32(index_topk),
                    1,
                    d32(max_comp_len),
                    d32(score_stride_c2),
                    d32(max_cand_blocks),
                    d32(cand_stride_c1),
                    d32(cand_topk_blocks),
                    d32(cand_block_size),
                    2,
                    d32(n_idx_heads),
                    d32(idx_dim),
                    stream.raw(),
                )
            },
            "idx_518k_m2_paged",
        )
        .unwrap();
        tk_c.copy_to_host(&mut h_tk_c, &stream).unwrap();
        tk_p.copy_to_host(&mut h_tk_p, &stream).unwrap();
        stream.sync().unwrap();
        assert_eq!(h_tk_c, h_tk_p, "518k cand_mode=2 topk_idxs mismatch");
        for &needle in &[51_810i32, 259_054i32, 466_297i32] {
            let last_row = &h_tk_p[(m_c1 - 1) * topk_row..m_c1 * topk_row];
            assert!(
                last_row[window_size..].contains(&(1024 + needle)),
                "518k cand_mode=2 missed needle {needle}"
            );
        }
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "384-expert 2-chunk staged cold MoE differential test")]
    fn gb300_group_moe_384_staged_cold_accum_exact() {
        let dev = Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");
        let swap_stream = dev.create_stream().expect("swap_stream");
        let mut rng = SplitMix64(0x3840_C01D_CAFE_1234);

        let hidden = 5120usize;
        let inter = 2304usize;
        let topk = 6usize;
        let n_exp = 384usize;
        let chunk_ms = [8192usize, 6891usize];
        let max_m = 8192usize;

        let w1_bytes = inter * (hidden / 2);
        let w1_sc_bytes = inter * (hidden / 32);
        let w2_bytes = hidden * (inter / 2);
        let w2_sc_bytes = hidden * (inter / 32);
        let exp_stride = w1_bytes + w1_sc_bytes + w2_bytes + w2_sc_bytes + w1_bytes + w1_sc_bytes;
        assert_eq!(exp_stride, 18_800_640);

        let n_templates = 16usize;
        let mut uva_slab = UvaAtsBuf::<u8>::alloc(n_templates * exp_stride).unwrap();
        let _ = uva_slab.bind_range_node0(0, n_templates * exp_stride);
        {
            let sl = uva_slab.as_mut_slice();
            for t in 0..n_templates {
                let tb = u8::try_from(t).unwrap();
                let base = t * exp_stride;
                let w1_off = base;
                let w1_sc_off = w1_off + w1_bytes;
                let w2_off = w1_sc_off + w1_sc_bytes;
                let w2_sc_off = w2_off + w2_bytes;
                let w3_off = w2_sc_off + w2_sc_bytes;
                let w3_sc_off = w3_off + w1_bytes;
                let pat1 = (tb.wrapping_mul(3) & 0x07) | (((tb.wrapping_mul(5) + 1) & 0x07) << 4);
                let pat2 = (tb.wrapping_mul(7) & 0x07) | (((tb.wrapping_mul(2) + 2) & 0x07) << 4);
                let pat3 = (tb.wrapping_mul(11) & 0x07) | (((tb.wrapping_mul(3) + 1) & 0x07) << 4);
                sl[w1_off..w1_sc_off].fill(pat1);
                sl[w1_sc_off..w2_off].fill(125 + (tb & 3));
                sl[w2_off..w2_sc_off].fill(pat2);
                sl[w2_sc_off..w3_off].fill(125 + ((tb + 1) & 3));
                sl[w3_off..w3_sc_off].fill(pat3);
                sl[w3_sc_off..base + exp_stride].fill(125 + ((tb + 2) & 3));
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let mut hbm_mask_h = [0u64; 6];
        let mut ptrs_h = Vec::with_capacity(n_exp);
        let mut backing_slot = vec![0usize; n_exp];
        for (e, slot_out) in backing_slot.iter_mut().enumerate() {
            let is_hbm = (e % 3) != 0;
            if is_hbm {
                hbm_mask_h[e >> 6] |= 1u64 << (e & 63);
            }
            let t = e % n_templates;
            *slot_out = t;
            // SAFETY: pointer inside live uva_slab.
            let base = unsafe { uva_slab.as_ptr().add(t * exp_stride) };
            let w1 = base;
            // SAFETY: offset stays inside template t of uva_slab.
            let w1_sc = unsafe { w1.add(w1_bytes) };
            // SAFETY: offset stays inside template t of uva_slab.
            let w2 = unsafe { w1_sc.add(w1_sc_bytes) };
            // SAFETY: offset stays inside template t of uva_slab.
            let w2_sc = unsafe { w2.add(w2_bytes) };
            // SAFETY: offset stays inside template t of uva_slab.
            let w3 = unsafe { w2_sc.add(w2_sc_bytes) };
            // SAFETY: offset stays inside template t of uva_slab.
            let w3_sc = unsafe { w3.add(w1_bytes) };
            ptrs_h.push(ffi::DsMxfp4ExpertPtrs {
                w1,
                w1_scale: w1_sc,
                w2,
                w2_scale: w2_sc,
                w3,
                w3_scale: w3_sc,
                is_hbm: i32::from(is_hbm),
            });
        }
        let ptrs_d = DeviceBuf::from_slice(&ptrs_h, &stream).unwrap();
        let hbm_mask_d = DeviceBuf::from_slice(&hbm_mask_h, &stream).unwrap();

        let mut a_devs = Vec::new();
        let mut idx_devs = Vec::new();
        let mut w_devs = Vec::new();
        for (ci, &m) in chunk_ms.iter().enumerate() {
            let a_h: Vec<u16> = (0..m * hidden)
                .map(|i| {
                    let v = f32::from(u16::try_from((i * 17 + m) % 31).unwrap());
                    bf16::from_f32((v - 15.0) * 0.05).to_bits()
                })
                .collect();
            let mut idx_h = Vec::with_capacity(m * topk);
            let mut w_h = Vec::with_capacity(m * topk);
            for tok in 0..m {
                for r in 0..topk {
                    let e = if r == 0 && tok < 600 {
                        if ci == 0 { 3 } else { 6 }
                    } else {
                        let raw = (usize::try_from(rng.next_u64() % u64::try_from(n_exp - 40).unwrap()).unwrap()
                            + tok * 7
                            + r * 53)
                            % (n_exp - 40);
                        if ci == 0 { raw } else { raw + 40 }
                    };
                    idx_h.push(d32(e));
                    w_h.push(0.1 + 0.05 * f32::from(u8::try_from(r).unwrap()));
                }
            }
            a_devs.push(DeviceBuf::from_slice(&a_h, &stream).unwrap());
            idx_devs.push(DeviceBuf::from_slice(&idx_h, &stream).unwrap());
            w_devs.push(DeviceBuf::from_slice(&w_h, &stream).unwrap());
        }

        let mut act_ws =
            DeviceBuf::<u16>::alloc(max_m * topk * (inter + (inter >> 5)).div_ceil(2)).unwrap();

        let mut ref_outs = Vec::new();
        for (g, &m) in chunk_ms.iter().enumerate() {
            let mut a_ws =
                DeviceBuf::<u16>::alloc((m * (hidden + (hidden >> 5))).div_ceil(2)).unwrap();
            let mut g_ws = DeviceBuf::<i32>::alloc(65_536).unwrap();
            let mut c_meta = UvaPinnedBuf::<i32>::alloc(1 + 3 * n_exp).unwrap();
            let mut partials = DeviceBuf::<f32>::alloc(m * topk * hidden).unwrap();
            let ev_r = CudaEvent::new().unwrap();
            check_cuda(
                // SAFETY: all device/UVA buffers are live and sized for m tokens on stream.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_prepare_and_hbm_partials(
                        a_devs[g].as_ptr(),
                        ptrs_d.as_ptr(),
                        hbm_mask_d.as_ptr(),
                        idx_devs[g].as_ptr(),
                        w_devs[g].as_ptr(),
                        a_ws.as_mut_ptr(),
                        act_ws.as_mut_ptr(),
                        partials.as_mut_ptr(),
                        g_ws.as_mut_ptr(),
                        c_meta.as_mut_ptr(),
                        ev_r.raw(),
                        d32(m),
                        d32(topk),
                        d32(n_exp),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "ref384_hbm",
            )
            .unwrap();
            ev_r.sync().unwrap();
            let n_uva = uz(c_meta.as_slice()[0]);
            assert!(n_uva > 0);
            let ts = c_meta.as_slice()[1 + n_exp];
            let te = c_meta.as_slice()[1 + 2 * n_exp + (n_uva - 1)];
            check_cuda(
                // SAFETY: all device/UVA buffers are live and sized for m tokens on stream.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_cold_range_partials(
                        a_ws.as_ptr(),
                        ptrs_d.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        w_devs[g].as_ptr(),
                        act_ws.as_mut_ptr(),
                        partials.as_mut_ptr(),
                        g_ws.as_ptr(),
                        ts,
                        te,
                        d32(m),
                        d32(topk),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "ref384_cold",
            )
            .unwrap();
            let mut p_host = vec![0.0f32; m * topk * hidden];
            partials.copy_to_host(&mut p_host, &stream).unwrap();
            stream.sync().unwrap();
            let mut sampled = Vec::new();
            for tok in (0..m).step_by(64) {
                for d_i in (0..hidden).step_by(64) {
                    let mut acc = 0.0f32;
                    for s in 0..topk {
                        acc += p_host[(tok * topk + s) * hidden + d_i];
                    }
                    sampled.push(acc);
                }
            }
            ref_outs.push(sampled);
        }

        let num_banks = 2usize;
        let per_bank = 16usize;
        let stage_slab = DeviceBuf::<u8>::alloc(num_banks * per_bank * exp_stride).unwrap();
        let ev_routes = CudaEvent::new().unwrap();
        let ev_dma = [CudaEvent::new().unwrap(), CudaEvent::new().unwrap()];
        let ev_comp = [CudaEvent::new().unwrap(), CudaEvent::new().unwrap()];
        let mut bank_used = [false, false];

        let mut a_ws_g = Vec::new();
        let mut g_ws_g = Vec::new();
        let mut c_meta_g = Vec::new();
        let mut acc_g = Vec::new();
        for &m in &chunk_ms {
            a_ws_g.push(
                DeviceBuf::<u16>::alloc((m * (hidden + (hidden >> 5))).div_ceil(2)).unwrap(),
            );
            g_ws_g.push(DeviceBuf::<i32>::alloc(65_536).unwrap());
            c_meta_g.push(UvaPinnedBuf::<i32>::alloc(1 + 3 * n_exp).unwrap());
            let mut acc = DeviceBuf::<f32>::alloc(m * hidden).unwrap();
            acc.zero_async(&stream).unwrap();
            acc_g.push(acc);
        }
        for (g, &m) in chunk_ms.iter().enumerate() {
            let r_ev = if g == 1 { ev_routes.raw() } else { std::ptr::null_mut() };
            check_cuda(
                // SAFETY: all device/UVA buffers are live and sized for m tokens on stream.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_prepare_and_hbm_accum(
                        a_devs[g].as_ptr(),
                        ptrs_d.as_ptr(),
                        hbm_mask_d.as_ptr(),
                        idx_devs[g].as_ptr(),
                        w_devs[g].as_ptr(),
                        a_ws_g[g].as_mut_ptr(),
                        act_ws.as_mut_ptr(),
                        acc_g[g].as_mut_ptr(),
                        g_ws_g[g].as_mut_ptr(),
                        c_meta_g[g].as_mut_ptr(),
                        r_ev,
                        d32(m),
                        d32(topk),
                        d32(n_exp),
                        d32(hidden),
                        d32(inter),
                        10.0,
                        stream.raw(),
                    )
                },
                "grp384_hbm",
            )
            .unwrap();
        }
        ev_routes.sync().unwrap();

        let mut curs = [0usize; 2];
        let lens = [uz(c_meta_g[0].as_slice()[0]), uz(c_meta_g[1].as_slice()[0])];
        let mut union_cold: Vec<(i32, [(i32, i32); 2])> = Vec::new();
        loop {
            let mut min_e: Option<i32> = None;
            for g in 0..2 {
                if curs[g] < lens[g] {
                    let e = c_meta_g[g].as_slice()[1 + curs[g]];
                    min_e = Some(min_e.map_or(e, |c| c.min(e)));
                }
            }
            let Some(e_id) = min_e else { break };
            let mut tiles = [(0i32, 0i32); 2];
            for g in 0..2 {
                if curs[g] < lens[g] && c_meta_g[g].as_slice()[1 + curs[g]] == e_id {
                    let u = curs[g];
                    tiles[g] = (
                        c_meta_g[g].as_slice()[1 + n_exp + u],
                        c_meta_g[g].as_slice()[1 + 2 * n_exp + u],
                    );
                    curs[g] += 1;
                }
            }
            union_cold.push((e_id, tiles));
        }

        let mut u_idx = 0usize;
        let mut cursor = 0usize;
        while u_idx < union_cold.len() {
            let b_end = (u_idx + per_bank).min(union_cold.len());
            let batch = &union_cold[u_idx..b_end];
            let b_len = batch.len();
            let bank = cursor % num_banks;
            cursor += 1;
            if bank_used[bank] {
                ev_comp[bank].wait_on(&swap_stream).unwrap();
            }
            // SAFETY: bank * per_bank * exp_stride stays inside live stage_slab.
            let bank_base = unsafe { stage_slab.as_ptr().add(bank * per_bank * exp_stride) };
            let mut se = [-1i32; 16];
            for (j, &(e_id, _)) in batch.iter().enumerate() {
                se[j] = e_id;
                let t = backing_slot[uz(e_id)];
                // SAFETY: j < per_bank stays inside bank_base.
                let dst_p = unsafe { bank_base.cast_mut().add(j * exp_stride) };
                // SAFETY: t < n_templates stays inside uva_slab.
                let src_p = unsafe { uva_slab.as_ptr().add(t * exp_stride) };
                check_cuda(
                    // SAFETY: dst_p and src_p are non-overlapping live buffers of exp_stride bytes.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            dst_p.cast(),
                            src_p.cast(),
                            exp_stride,
                            swap_stream.raw(),
                        )
                    },
                    "grp384_stage_h2d",
                )
                .unwrap();
            }
            ev_dma[bank].record(&swap_stream).unwrap();
            ev_dma[bank].wait_on(&stream).unwrap();
            for (g, &m) in chunk_ms.iter().enumerate() {
                let mut range: Option<(i32, i32)> = None;
                for &(_, tiles) in batch {
                    let (ts, te) = tiles[g];
                    if te > ts {
                        range = Some(match range {
                            None => (ts, te),
                            Some((rs, re)) => {
                                assert_eq!(re, ts);
                                (rs, te)
                            }
                        });
                    }
                }
                if let Some((t_start, t_end)) = range {
                    check_cuda(
                        // SAFETY: all device/UVA buffers are live and sized for m tokens on stream.
                        unsafe {
                            ffi::ds_moe_prefill_mxfp4_cold_range_accum(
                                a_ws_g[g].as_ptr(),
                                ptrs_d.as_ptr(),
                                bank_base,
                                se.as_ptr(),
                                d32(b_len),
                                w_devs[g].as_ptr(),
                                act_ws.as_mut_ptr(),
                                acc_g[g].as_mut_ptr(),
                                g_ws_g[g].as_ptr(),
                                t_start,
                                t_end,
                                d32(m),
                                d32(topk),
                                d32(hidden),
                                d32(inter),
                                10.0,
                                stream.raw(),
                            )
                        },
                        "grp384_cold_accum",
                    )
                    .unwrap();
                }
            }
            ev_comp[bank].record(&stream).unwrap();
            bank_used[bank] = true;
            u_idx = b_end;
        }

        for (g, &m) in chunk_ms.iter().enumerate() {
            let mut got = vec![0.0f32; m * hidden];
            acc_g[g].copy_to_host(&mut got, &stream).unwrap();
            stream.sync().unwrap();
            let mut max_diff = 0.0f32;
            let mut idx_s = 0usize;
            for tok in (0..m).step_by(64) {
                for d_i in (0..hidden).step_by(64) {
                    let diff = (got[tok * hidden + d_i] - ref_outs[g][idx_s]).abs();
                    max_diff = max_diff.max(diff);
                    idx_s += 1;
                }
            }
            assert!(
                max_diff <= 1e-2,
                "chunk {g} (m={m}) 384-expert staged cold accum diverged: max_diff={max_diff}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end CUDA Graph capture/replay verification of PDL-annotated decode kernel chains"
    )]
    fn gb300_pdl_decode_chain_cuda_graph_exact() {
        let dev = Gb300Device::init().expect("GB300 ATS init");
        let stream = dev.create_stream().expect("stream");

        let m = 4usize;
        let d = 5120usize;
        let hc = 4usize;
        let inter = 512usize;
        let vocab = 1024usize;
        let rank = 256usize;
        let block = 5usize;

        let to_bf16_vec = |n: usize, scale: f32| -> Vec<u16> {
            (0..n)
                .map(|i| {
                    let v = f32::from(u16::try_from((i * 17 + 3) % 31).unwrap()) - 15.0;
                    bf16::from_f32(v * scale).to_bits()
                })
                .collect()
        };

        let h_a = DeviceBuf::from_slice(&to_bf16_vec(m * hc * d, 0.02), &stream).unwrap();
        let h_b = DeviceBuf::<u16>::alloc(m * hc * d).unwrap();
        let sub_out = DeviceBuf::from_slice(&to_bf16_vec(m * d, 0.01), &stream).unwrap();
        let norm_w = DeviceBuf::from_slice(&vec![bf16::from_f32(1.0).to_bits(); d], &stream).unwrap();
        let h_norm = DeviceBuf::<u16>::alloc(m * d).unwrap();
        let fn_w = DeviceBuf::from_slice(&vec![0.001f32; 24 * hc * d], &stream).unwrap();
        let hc_scale = DeviceBuf::from_slice(&[0.1f32; 24], &stream).unwrap();
        let hc_base = DeviceBuf::from_slice(&[0.25f32; 24], &stream).unwrap();
        let pm_a = DeviceBuf::from_slice(&vec![0.25f32; m * hc], &stream).unwrap();
        let pm_b = DeviceBuf::<f32>::alloc(m * hc).unwrap();
        let post_mix = DeviceBuf::<f32>::alloc(m * hc).unwrap();
        let comb_mix = DeviceBuf::<f32>::alloc(m * hc * hc).unwrap();

        let w13_out = DeviceBuf::from_slice(&to_bf16_vec(m * 2 * inter, 0.05), &stream).unwrap();
        let swiglu_out = DeviceBuf::<u16>::alloc(m * inter).unwrap();

        let m_embed = DeviceBuf::from_slice(&to_bf16_vec(vocab * rank, 0.02), &stream).unwrap();
        let m_head = DeviceBuf::from_slice(&to_bf16_vec(vocab * rank, 0.02), &stream).unwrap();
        let logits_init: Vec<f32> = (0..block * vocab)
            .map(|i| f32::from(u16::try_from((i * 29 + 7) % 101).unwrap()) * 0.05 - 2.5)
            .collect();
        let mut logits = DeviceBuf::from_slice(&logits_init, &stream).unwrap();
        let mut out_ids = DeviceBuf::from_slice(&[7u32, 0, 0, 0, 0, 0], &stream).unwrap();
        let conf_h = DeviceBuf::from_slice(&to_bf16_vec(block * hc * d, 0.01), &stream).unwrap();
        let conf_pm = DeviceBuf::from_slice(&vec![0.25f32; block * hc], &stream).unwrap();
        let conf_w = DeviceBuf::from_slice(&to_bf16_vec(d + rank, 0.01), &stream).unwrap();
        let out_conf = DeviceBuf::<f32>::alloc(block).unwrap();

        let run_chain = |st: &CudaStream| -> Result<()> {
            let raw = st.raw();
            check_cuda(
                // SAFETY: all device buffers are live and sized for (m=4, d=5120, hc=4).
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_bf16(
                        h_a.as_ptr(),
                        pm_a.as_ptr(),
                        norm_w.as_ptr(),
                        h_norm.as_ptr().cast_mut(),
                        i32::try_from(m).unwrap(),
                        i32::try_from(d).unwrap(),
                        i32::try_from(hc).unwrap(),
                        1e-6,
                        raw,
                    )
                },
                "pdl_hc_pre",
            )?;
            check_cuda(
                // SAFETY: all device buffers are live and sized for (m=4, d=5120, hc=4).
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_a.as_ptr(),
                        fn_w.as_ptr(),
                        hc_scale.as_ptr(),
                        hc_base.as_ptr(),
                        pm_b.as_ptr().cast_mut(),
                        post_mix.as_ptr().cast_mut(),
                        comb_mix.as_ptr().cast_mut(),
                        0,
                        i32::try_from(m).unwrap(),
                        1e-6,
                        1e-6,
                        raw,
                    )
                },
                "pdl_hc_mixes",
            )?;
            check_cuda(
                // SAFETY: all device buffers are live and sized for (m=4, d=5120, hc=4).
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        sub_out.as_ptr(),
                        std::ptr::null_mut(),
                        h_a.as_ptr(),
                        post_mix.as_ptr(),
                        comb_mix.as_ptr(),
                        h_b.as_ptr().cast_mut(),
                        pm_b.as_ptr(),
                        norm_w.as_ptr(),
                        h_norm.as_ptr().cast_mut(),
                        i32::try_from(m).unwrap(),
                        0,
                        0,
                        0,
                        1e-6,
                        raw,
                    )
                },
                "pdl_hc_post_pre",
            )?;
            check_cuda(
                // SAFETY: all device buffers are live and sized for (m=4, inter=512).
                unsafe {
                    ffi::ds_swiglu_stacked_bf16(
                        w13_out.as_ptr(),
                        swiglu_out.as_ptr().cast_mut(),
                        i32::try_from(m).unwrap(),
                        i32::try_from(inter).unwrap(),
                        7.0,
                        raw,
                    )
                },
                "pdl_swiglu",
            )?;
            for step in 0..block {
                // SAFETY: step < block=5 stays within logits[block * vocab].
                let logits_row = unsafe { logits.as_ptr().cast_mut().add(step * vocab) };
                // SAFETY: step < 5 stays within out_ids[6].
                let prev_id = unsafe { out_ids.as_ptr().add(step) };
                // SAFETY: step + 1 <= 5 stays within out_ids[6].
                let next_id = unsafe { out_ids.as_ptr().cast_mut().add(step + 1) };
                check_cuda(
                    // SAFETY: all pointers are live device buffers sized for (vocab=1024, rank=256).
                    unsafe {
                        ffi::ds_dspark_markov_add_argmax_f32(
                            logits_row,
                            m_embed.as_ptr(),
                            m_head.as_ptr(),
                            prev_id,
                            next_id,
                            i32::try_from(vocab).unwrap(),
                            i32::try_from(rank).unwrap(),
                            raw,
                        )
                    },
                    "pdl_markov",
                )?;
            }
            check_cuda(
                // SAFETY: all device buffers are live and sized for (block=5, d=5120, hc=4, rank=256).
                unsafe {
                    ffi::ds_dspark_confidence_hc_f32(
                        conf_h.as_ptr(),
                        conf_pm.as_ptr(),
                        m_embed.as_ptr(),
                        out_ids.as_ptr(),
                        conf_w.as_ptr(),
                        out_conf.as_ptr().cast_mut(),
                        i32::try_from(block).unwrap(),
                        i32::try_from(d).unwrap(),
                        i32::try_from(hc).unwrap(),
                        i32::try_from(rank).unwrap(),
                        i32::try_from(vocab).unwrap(),
                        1.0,
                        raw,
                    )
                },
                "pdl_conf",
            )
        };

        // 1. Eager reference run (also initializes persistent sync/workspace buffers before capture).
        run_chain(&stream).expect("eager PDL chain");
        stream.sync().unwrap();

        let mut ref_hb = vec![0u16; m * hc * d];
        let mut ref_hnorm = vec![0u16; m * d];
        let mut ref_swiglu = vec![0u16; m * inter];
        let mut ref_ids = vec![0u32; 6];
        let mut ref_conf = vec![0.0f32; block];
        h_b.copy_to_host(&mut ref_hb, &stream).unwrap();
        h_norm.copy_to_host(&mut ref_hnorm, &stream).unwrap();
        swiglu_out.copy_to_host(&mut ref_swiglu, &stream).unwrap();
        out_ids.copy_to_host(&mut ref_ids, &stream).unwrap();
        out_conf.copy_to_host(&mut ref_conf, &stream).unwrap();
        stream.sync().unwrap();

        // 2. Capture entire PDL chain into a CUDA Graph and replay 5 times.
        let graph = CudaGraphExec::capture(&stream, run_chain).expect("capture PDL CUDA Graph");
        for _ in 0..5 {
            logits.copy_from_host(&logits_init, &stream).unwrap();
            out_ids.copy_from_host(&[7u32, 0, 0, 0, 0, 0], &stream).unwrap();
            graph.launch(&stream).expect("replay PDL CUDA Graph");
        }
        stream.sync().unwrap();

        let mut got_hb = vec![0u16; m * hc * d];
        let mut got_hnorm = vec![0u16; m * d];
        let mut got_swiglu = vec![0u16; m * inter];
        let mut got_ids = vec![0u32; 6];
        let mut got_conf = vec![0.0f32; block];
        h_b.copy_to_host(&mut got_hb, &stream).unwrap();
        h_norm.copy_to_host(&mut got_hnorm, &stream).unwrap();
        swiglu_out.copy_to_host(&mut got_swiglu, &stream).unwrap();
        out_ids.copy_to_host(&mut got_ids, &stream).unwrap();
        out_conf.copy_to_host(&mut got_conf, &stream).unwrap();
        stream.sync().unwrap();

        assert_eq!(got_hb, ref_hb, "PDL CUDA Graph h_b diverged from eager");
        assert_eq!(got_hnorm, ref_hnorm, "PDL CUDA Graph h_norm diverged from eager");
        assert_eq!(got_swiglu, ref_swiglu, "PDL CUDA Graph swiglu diverged from eager");
        assert_eq!(got_ids, ref_ids, "PDL CUDA Graph 5-step Markov ids diverged from eager");
        assert_eq!(got_conf, ref_conf, "PDL CUDA Graph confidence diverged from eager");
    }
}
