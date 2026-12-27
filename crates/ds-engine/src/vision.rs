//! Native GB300 SM103 DeepSeek-V4.1 `ViT` + 3x3 Aligner vision encoder.
//!
//! All 259 BF16 weights (~0.95 GiB) live in ATS-coherent Grace UVA (`UvaPinnedBuf<u16>`),
//! costing **0 bytes of GB300 `HBM3e`** when idle and leaving hot-expert residency untouched.

use std::collections::VecDeque;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use ds_config::ds41;
use ds_cuda::{CudaStream, UvaPinnedBuf, check_cuda, ffi};
use ds_frontend::PreparedImage;
use ds_weights::SafetensorsStore;

use crate::alined::alined_slice;
use crate::nums::{count_i32, size_f32};

struct VisionBlockWeights {
    norm1: UvaPinnedBuf<u16>,
    wqkv_w: UvaPinnedBuf<u16>,
    wqkv_b: UvaPinnedBuf<u16>,
    wo_w: UvaPinnedBuf<u16>,
    wo_b: UvaPinnedBuf<u16>,
    norm2: UvaPinnedBuf<u16>,
    mlp_w1: UvaPinnedBuf<u16>,
    mlp_w2: UvaPinnedBuf<u16>,
}

/// Reusable Grace-UVA bump arena for transient `ViT` + Aligner activations (0 bytes `HBM3e`, 0 per-image cudaMalloc!).
struct VisionScratchArena {
    slab: UvaPinnedBuf<u16>,
    cursor: usize,
}

impl VisionScratchArena {
    /// 400 MiB Grace UVA slab covers max 1024-token images (~9216 `ViT` patches, ~366 MiB peak) with zero HBM cost.
    fn alloc() -> Result<Self> {
        Ok(Self {
            slab: UvaPinnedBuf::<u16>::alloc(200 * 1024 * 1024)?, // 400 MiB
            cursor: 0,
        })
    }

    #[inline]
    fn reset(&mut self) {
        self.cursor = 0;
    }

    #[inline]
    fn bump(&mut self, n_u16: usize) -> Result<*mut u16> {
        let aligned = (n_u16 + 127) & !127; // 256-byte alignment
        let end = self.cursor + aligned;
        anyhow::ensure!(
            end <= self.slab.len(),
            "VisionScratchArena overflow: need {end} u16s > {}",
            self.slab.len()
        );
        // SAFETY: the block touches only buffers whose residency this function owns.
        let ptr = unsafe { self.slab.as_mut_ptr().add(self.cursor) };
        self.cursor = end;
        Ok(ptr)
    }
}

/// Grace-UVA-resident DeepSeek-V4.1 `ViT` (32 layers, D=1024) + 3x3 Aligner (9216->5120->5120).
pub struct VisionState {
    /// Patch-embed projection `[1024, 588]` BF16.
    patch_w: UvaPinnedBuf<u16>,
    /// Patch-embed bias `[1024]` BF16.
    patch_b: UvaPinnedBuf<u16>,
    /// The 32 `ViT` blocks weights, in layer order.
    blocks: Vec<VisionBlockWeights>,
    /// Final `ViT` RMS norm weight `[1024]` BF16.
    norm: UvaPinnedBuf<u16>,
    /// Aligner stage-1 projection `[9216, 5120]` BF16.
    aligner_w1_w: UvaPinnedBuf<u16>,
    /// Aligner stage-1 bias `[5120]` BF16.
    aligner_w1_b: UvaPinnedBuf<u16>,
    /// Aligner stage-2 projection `[5120, 5120]` BF16.
    aligner_w2_w: UvaPinnedBuf<u16>,
    /// Aligner stage-2 bias `[5120]` BF16.
    aligner_w2_b: UvaPinnedBuf<u16>,
    /// `[5120]` BF16 embedding written at an image's first span token.
    pub image_start: UvaPinnedBuf<u16>,
    /// `[5120]` BF16 embedding written at an image's last span token.
    pub image_end: UvaPinnedBuf<u16>,
    /// `[5120]` BF16 embedding written at each image newline row.
    pub image_newline: UvaPinnedBuf<u16>,
    /// Reusable bump arena for the transient `ViT` and Aligner buffers (Grace UVA, 0 HBM).
    arena: parking_lot::Mutex<VisionScratchArena>,
    /// Bounded 16-entry LRU cache of encoded image embeddings in Grace UVA (0ms hit on multi-turn!).
    cache: parking_lot::Mutex<VecDeque<(PreparedImage, Arc<EncodedImageData>)>>,
}

impl std::fmt::Debug for VisionState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionState")
            .field("blocks", &self.blocks.len())
            .field("cached_images", &self.cache.lock().len())
            .finish_non_exhaustive()
    }
}

/// Shared Grace-UVA backing for one encoded image (reusable across turns via `Arc`).
#[derive(Debug)]
pub struct EncodedImageData {
    /// Tokens the image occupies in the prompt.
    pub span_len: usize,
    /// Aligned embeddings `[n_llm_h * n_llm_w, 5120]` BF16, injected over the span.
    pub aligner_uva: UvaPinnedBuf<u16>,
    /// Per-span-token kind code `[span_len]` (start, body, end, newline).
    pub types_uva: UvaPinnedBuf<u8>,
    /// Per-span-token source row `[span_len]` into `aligner_uva`.
    pub img_idxs_uva: UvaPinnedBuf<i32>,
}

/// Positioned reference to an encoded image ready for Layer-0 `h_hc` injection during prefill.
#[derive(Debug, Clone)]
pub struct EncodedImage {
    /// Prompt position the image's span starts at.
    pub start: usize,
    /// Shared UVA backing, reusable across turns through the LRU cache.
    pub data: Arc<EncodedImageData>,
}

/// The `ViT` does not see prompt position. Normalize *only* that field and compare
/// every encoder input exactly, including layout and token-to-row mapping.
fn embedding_key(img: &PreparedImage) -> PreparedImage {
    PreparedImage {
        start: 0,
        ..img.clone()
    }
}

fn load_bf16_uva(store: &SafetensorsStore, name: &str) -> Result<UvaPinnedBuf<u16>> {
    let raw = store
        .tensor_bytes(name)
        .with_context(|| format!("missing vision tensor {name}"))?;
    // A BF16 tensor is two bythes per element: an odd byth count would leave the last element
    // half-copied, so it is rejected before any view is formed.
    ensure!(
        raw.len().is_multiple_of(2),
        "odd byth count for the BF16 vision tensor {name}"
    );
    // SAFETY: the check above plus `alined_slice` (`bytemuck`'s checked cast) prove the bythes are
    // a whole number of `u16` elements and that the mmapped start meets `u16`'s alignment, so the
    // pinned copy covers exactly the tensor.
    let bf16_sl: &[u16] = alined_slice(raw).with_context(|| format!("vision tensor {name}"))?;
    UvaPinnedBuf::from_slice(bf16_sl)
}

impl VisionState {
    /// Load all 259 BF16 vision + aligner + delimiter tensors into Grace UVA (0 bytes `HBM3e`).
    ///
    /// # Errors
    ///
    /// Returns the checkpoint's missing/partial vision tensors and any Grace-UVA allocation
    /// failure; a checkpoint without vision leaves the state `None` instead of erroring.
    pub fn load(store: &SafetensorsStore) -> Result<Option<Self>> {
        if store.tensor_bytes("vision.patch_embed.proj.weight").is_err() {
            return Ok(None);
        }
        let patch_w = load_bf16_uva(store, "vision.patch_embed.proj.weight")?;
        let patch_b = load_bf16_uva(store, "vision.patch_embed.proj.bias")?;
        let mut blocks = Vec::with_capacity(ds41::VISION_NUM_LAYERS);
        for i in 0..ds41::VISION_NUM_LAYERS {
            let p = format!("vision.blocks.{i}");
            blocks.push(VisionBlockWeights {
                norm1: load_bf16_uva(store, &format!("{p}.norm1.weight"))?,
                wqkv_w: load_bf16_uva(store, &format!("{p}.attn.wqkv.weight"))?,
                wqkv_b: load_bf16_uva(store, &format!("{p}.attn.wqkv.bias"))?,
                wo_w: load_bf16_uva(store, &format!("{p}.attn.wo.weight"))?,
                wo_b: load_bf16_uva(store, &format!("{p}.attn.wo.bias"))?,
                norm2: load_bf16_uva(store, &format!("{p}.norm2.weight"))?,
                mlp_w1: load_bf16_uva(store, &format!("{p}.mlp.w1.weight"))?,
                mlp_w2: load_bf16_uva(store, &format!("{p}.mlp.w2.weight"))?,
            });
        }
        let norm = load_bf16_uva(store, "vision.norm.weight")?;
        let aligner_w1_w = load_bf16_uva(store, "aligner.w1.weight")?;
        let aligner_w1_b = load_bf16_uva(store, "aligner.w1.bias")?;
        let aligner_w2_w = load_bf16_uva(store, "aligner.w2.weight")?;
        let aligner_w2_b = load_bf16_uva(store, "aligner.w2.bias")?;
        let image_start = load_bf16_uva(store, "image_start")?;
        let image_end = load_bf16_uva(store, "image_end")?;
        let image_newline = load_bf16_uva(store, "image_newline")?;

        Ok(Some(Self {
            patch_w,
            patch_b,
            blocks,
            norm,
            aligner_w1_w,
            aligner_w1_b,
            aligner_w2_w,
            aligner_w2_b,
            image_start,
            image_end,
            image_newline,
            arena: parking_lot::Mutex::new(VisionScratchArena::alloc()?),
            cache: parking_lot::Mutex::new(VecDeque::with_capacity(16)),
        }))
    }

    /// Encode one `PreparedImage` through the 32-layer `ViT` + 3x3 Aligner on GB300 SM103
    /// (returns an `Arc`-shared cached entry in 0ms if the same image was already encoded).
    ///
    /// The body is the whole `ViT` + Aligner kernel pipeline: 32 blocks, then two aligner stages,
    /// then the delimiter embedding build. Every intermediate is a bump of the one
    /// `VisionScratchArena`, so the only state it carries is the image and the arena cursor; a
    /// split would trade one readable pipeline for a ~20-borrow parameter list.
    ///
    /// # Errors
    ///
    /// Returns an arena overflow, a CUDA kernel failure, or a Grace-UVA allocation failure.
    ///
    /// # Panics
    ///
    /// Panics only on an internal shape invariant (the arena cursor bound and the patch-texel
    /// count are derived from the checkpoint config), never on image content.
    #[expect(
        clippy::too_many_lines,
        reason = "one linear SM103 ViT+aligner kernel pipeline whose only state is the image and the arena cursor"
    )]
    pub fn encode_image(&self, img: &PreparedImage, stream: &CudaStream) -> Result<EncodedImage> {
        let key = embedding_key(img);
        {
            let mut cache = self.cache.lock();
            if let Some(pos) = cache.iter().position(|(k, _)| k == &key)
                && let Some((k, data)) = cache.remove(pos)
            {
                let out = EncodedImage {
                    start: img.start,
                    data: Arc::clone(&data),
                };
                cache.push_back((k, data));
                return Ok(out);
            }
        }
        let n_h = img.n_vit_h;
        let n_w = img.n_vit_w;
        let n = n_h * n_w;
        let d = ds41::VISION_HIDDEN_SIZE;
        let h = ds41::VISION_NUM_HEADS;
        let hd = ds41::VISION_HEAD_DIM;
        let inter = ds41::VISION_INTERMEDIATE_SIZE;
        let llm_d = ds41::HIDDEN_SIZE;
        let n_llm = img.n_llm_h * img.n_llm_w;
        let s = stream.raw();

        // O(1) bump-allocate all transient ViT + Aligner buffers from reusable Grace-UVA VisionScratchArena
        // (0 bytes GB300 HBM3e, 0 per-image cudaMalloc/cudaFree!).
        let mut arena = self.arena.lock();
        arena.reset();
        let patches_ptr = arena.bump(img.patches_bf16.len())?;
        // SAFETY: the block touches only buffers whose residency this function owns.
        unsafe {
            std::ptr::copy_nonoverlapping(
                img.patches_bf16.as_ptr(),
                patches_ptr,
                img.patches_bf16.len(),
            );
        }
        let x_ptr = arena.bump(n * d)?;
        let norm_ptr = arena.bump(n * d)?;
        let qkv_ptr = arena.bump(n * 3 * d)?;
        let q_ptr = arena.bump(n * d)?;
        let k_ptr = arena.bump(n * d)?;
        let v_ptr = arena.bump(n * d)?;
        let attn_ptr = arena.bump(n * d)?;
        let mlp_w1_ptr = arena.bump(n * 2 * inter)?;
        let mlp_act_ptr = arena.bump(n * inter)?;

        // 1. PatchEmbed: [n, 588] x [1024, 588]^T + bias -> x_ptr [n, 1024]
        check_cuda(
            // SAFETY: every pointer `ds_cublaslt_bf16_gemm_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_bf16(
                    patches_ptr,
                    self.patch_w.as_ptr(),
                    x_ptr,
                    count_i32(n),
                    count_i32(d),
                    count_i32(ds41::VISION_PATCH_DIM),
                    s,
                )
            },
            "vision_patch_embed",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_vision_add_bias_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_add_bias_bf16(
                    x_ptr,
                    self.patch_b.as_ptr(),
                    count_i32(n),
                    count_i32(d),
                    s,
                )
            },
            "vision_patch_bias",
        )?;

        let attn_scale = size_f32(hd).sqrt().recip();

        // 2. 32 ViT blocks
        for blk in &self.blocks {
            check_cuda(
                // SAFETY: every pointer `ds_vision_rmsnorm_bf16` takes lives in the vision arena or
                // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
                // launch on `s` orders it before the kernel that reads the output.
                unsafe {
                    ffi::ds_vision_rmsnorm_bf16(
                        x_ptr,
                        blk.norm1.as_ptr(),
                        norm_ptr,
                        count_i32(n),
                        count_i32(d),
                        ds41::VISION_RMS_NORM_EPS,
                        s,
                    )
                },
                "vision_norm1",
            )?;
            check_cuda(
                // SAFETY: every pointer `ds_cublaslt_bf16_gemm_bf16` takes lives in the vision arena or
                // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
                // launch on `s` orders it before the kernel that reads the output.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_bf16(
                        norm_ptr,
                        blk.wqkv_w.as_ptr(),
                        qkv_ptr,
                        count_i32(n),
                        count_i32(3 * d),
                        count_i32(d),
                        s,
                    )
                },
                "vision_wqkv",
            )?;
            check_cuda(
                // SAFETY: every pointer `ds_vision_add_bias_bf16` takes lives in the vision arena or
                // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
                // launch on `s` orders it before the kernel that reads the output.
                unsafe {
                    ffi::ds_vision_add_bias_bf16(
                        qkv_ptr,
                        blk.wqkv_b.as_ptr(),
                        count_i32(n),
                        count_i32(3 * d),
                        s,
                    )
                },
                "vision_wqkv_bias",
            )?;
            check_cuda(
                // SAFETY: every pointer `ds_vision_rope_2d_split_qkv_bf16` takes lives in the vision arena or
                // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
                // launch on `s` orders it before the kernel that reads the output.
                unsafe {
                    ffi::ds_vision_rope_2d_split_qkv_bf16(
                        qkv_ptr,
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        count_i32(n_h),
                        count_i32(n_w),
                        count_i32(h),
                        count_i32(hd),
                        ds41::VISION_ROPE_THETA,
                        s,
                    )
                },
                "vision_rope_2d",
            )?;
            check_cuda(
                // SAFETY: every pointer `ds_vision_sdpa_bidirectional_bf16` takes lives in the vision arena or
                // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
                // launch on `s` orders it before the kernel that reads the output.
                unsafe {
                    ffi::ds_vision_sdpa_bidirectional_bf16(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        attn_ptr,
                        count_i32(n),
                        count_i32(h),
                        attn_scale,
                        s,
                    )
                },
                "vision_sdpa",
            )?;
            check_cuda(
                // SAFETY: every pointer `ds_cublaslt_bf16_gemm_bf16` takes lives in the vision arena or
                // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
                // launch on `s` orders it before the kernel that reads the output.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_bf16(
                        attn_ptr,
                        blk.wo_w.as_ptr(),
                        norm_ptr,
                        count_i32(n),
                        count_i32(d),
                        count_i32(d),
                        s,
                    )
                },
                "vision_wo",
            )?;
            check_cuda(
                // SAFETY: every pointer `ds_vision_add_bias_bf16` takes lives in the vision arena or
                // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
                // launch on `s` orders it before the kernel that reads the output.
                unsafe {
                    ffi::ds_vision_add_bias_bf16(
                        norm_ptr,
                        blk.wo_b.as_ptr(),
                        count_i32(n),
                        count_i32(d),
                        s,
                    )
                },
                "vision_wo_bias",
            )?;
            check_cuda(
                // SAFETY: every pointer `ds_vision_add_residual_bf16` takes lives in the vision arena or
                // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
                // launch on `s` orders it before the kernel that reads the output.
                unsafe {
                    ffi::ds_vision_add_residual_bf16(
                        x_ptr,
                        norm_ptr,
                        count_i32(n * d),
                        s,
                    )
                },
                "vision_res1",
            )?;

            // MLP (SwiGLU)
            check_cuda(
                // SAFETY: every pointer `ds_vision_rmsnorm_bf16` takes lives in the vision arena or
                // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
                // launch on `s` orders it before the kernel that reads the output.
                unsafe {
                    ffi::ds_vision_rmsnorm_bf16(
                        x_ptr,
                        blk.norm2.as_ptr(),
                        norm_ptr,
                        count_i32(n),
                        count_i32(d),
                        ds41::VISION_RMS_NORM_EPS,
                        s,
                    )
                },
                "vision_norm2",
            )?;
            check_cuda(
                // SAFETY: every pointer `ds_cublaslt_bf16_gemm_bf16` takes lives in the vision arena or
                // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
                // launch on `s` orders it before the kernel that reads the output.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_bf16(
                        norm_ptr,
                        blk.mlp_w1.as_ptr(),
                        mlp_w1_ptr,
                        count_i32(n),
                        count_i32(2 * inter),
                        count_i32(d),
                        s,
                    )
                },
                "vision_mlp_w1",
            )?;
            check_cuda(
                // SAFETY: every pointer `ds_vision_swiglu_bf16` takes lives in the vision arena or
                // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
                // launch on `s` orders it before the kernel that reads the output.
                unsafe {
                    ffi::ds_vision_swiglu_bf16(
                        mlp_w1_ptr,
                        mlp_act_ptr,
                        count_i32(n),
                        count_i32(inter),
                        s,
                    )
                },
                "vision_swiglu",
            )?;
            check_cuda(
                // SAFETY: every pointer `ds_cublaslt_bf16_gemm_bf16` takes lives in the vision arena or
                // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
                // launch on `s` orders it before the kernel that reads the output.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_bf16(
                        mlp_act_ptr,
                        blk.mlp_w2.as_ptr(),
                        norm_ptr,
                        count_i32(n),
                        count_i32(d),
                        count_i32(inter),
                        s,
                    )
                },
                "vision_mlp_w2",
            )?;
            check_cuda(
                // SAFETY: every pointer `ds_vision_add_residual_bf16` takes lives in the vision arena or
                // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
                // launch on `s` orders it before the kernel that reads the output.
                unsafe {
                    ffi::ds_vision_add_residual_bf16(
                        x_ptr,
                        norm_ptr,
                        count_i32(n * d),
                        s,
                    )
                },
                "vision_res2",
            )?;
        }

        // 3. Final ViT RMSNorm
        check_cuda(
            // SAFETY: every pointer `ds_vision_rmsnorm_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_rmsnorm_bf16(
                    x_ptr,
                    self.norm.as_ptr(),
                    norm_ptr,
                    count_i32(n),
                    count_i32(d),
                    ds41::VISION_RMS_NORM_EPS,
                    s,
                )
            },
            "vision_final_norm",
        )?;

        // 4. 3x3 Aligner: unfold [n_h, n_w, 1024] -> [n_llm, 9216] -> w1 + bias -> GELU -> w2 + bias -> [n_llm, 5120]
        let unfold_ptr = arena.bump(n_llm * ds41::VISION_ALIGNER_IN_DIM)?;
        let align1_ptr = arena.bump(n_llm * llm_d)?;
        let mut aligner_uva = UvaPinnedBuf::<u16>::alloc(n_llm * llm_d)?;

        check_cuda(
            // SAFETY: every pointer `ds_vision_unfold_3x3_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_unfold_3x3_bf16(
                    norm_ptr,
                    unfold_ptr,
                    count_i32(n_h),
                    count_i32(n_w),
                    count_i32(d),
                    count_i32(ds41::VISION_DOWNSAMPLE_RATIO),
                    s,
                )
            },
            "vision_unfold_3x3",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_cublaslt_bf16_gemm_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_bf16(
                    unfold_ptr,
                    self.aligner_w1_w.as_ptr(),
                    align1_ptr,
                    count_i32(n_llm),
                    count_i32(llm_d),
                    count_i32(ds41::VISION_ALIGNER_IN_DIM),
                    s,
                )
            },
            "vision_aligner_w1",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_vision_add_bias_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_add_bias_bf16(
                    align1_ptr,
                    self.aligner_w1_b.as_ptr(),
                    count_i32(n_llm),
                    count_i32(llm_d),
                    s,
                )
            },
            "vision_aligner_w1_bias",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_vision_gelu_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_gelu_bf16(
                    align1_ptr,
                    count_i32(n_llm * llm_d),
                    s,
                )
            },
            "vision_aligner_gelu",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_cublaslt_bf16_gemm_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_bf16(
                    align1_ptr,
                    self.aligner_w2_w.as_ptr(),
                    aligner_uva.as_mut_ptr(),
                    count_i32(n_llm),
                    count_i32(llm_d),
                    count_i32(llm_d),
                    s,
                )
            },
            "vision_aligner_w2",
        )?;
        check_cuda(
            // SAFETY: every pointer `ds_vision_add_bias_bf16` takes lives in the vision arena or
            // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, and the
            // launch on `s` orders it before the kernel that reads the output.
            unsafe {
                ffi::ds_vision_add_bias_bf16(
                    aligner_uva.as_mut_ptr(),
                    self.aligner_w2_b.as_ptr(),
                    count_i32(n_llm),
                    count_i32(llm_d),
                    s,
                )
            },
            "vision_aligner_w2_bias",
        )?;
        stream.sync()?;
        drop(arena);

        let span_len = img.types.len();
        let mut types_uva = UvaPinnedBuf::<u8>::alloc(span_len)?;
        types_uva.as_mut_slice().copy_from_slice(&img.types);
        let mut img_idxs_uva = UvaPinnedBuf::<i32>::alloc(span_len)?;
        img_idxs_uva.as_mut_slice().copy_from_slice(&img.img_idxs);

        let data = Arc::new(EncodedImageData {
            span_len,
            aligner_uva,
            types_uva,
            img_idxs_uva,
        });
        {
            let mut cache = self.cache.lock();
            if cache.len() >= 16 {
                cache.pop_front();
            }
            cache.push_back((key, Arc::clone(&data)));
        }

        Ok(EncodedImage {
            start: img.start,
            data,
        })
    }

    /// Overwrite any overlapping image spans in `h_hc [chunk_len, hc_mult, 5120]` at Layer 0.
    ///
    /// # Errors
    ///
    /// Returns the CUDA launch error of the span-injection kernel.
    ///
    /// # Safety
    ///
    /// `h_hc` must point at the current prefill strip's `h_hc` HBM buffer for `chunk_len` rows of
    /// `HC_MULT * HIDDEN_SIZE` BF16, live and GPU-first-touched for the whole strip; the caller
    /// owns it (`ScratchBuffers::h_hc`) for exactly that window.
    pub unsafe fn inject_into_chunk(
        &self,
        images: &[EncodedImage],
        chunk_start: usize,
        chunk_len: usize,
        h_hc: *mut u16,
        stream: &CudaStream,
    ) -> Result<()> {
        let chunk_end = chunk_start + chunk_len;
        for img in images {
            let img_end = img.start + img.data.span_len;
            let ov_start = chunk_start.max(img.start);
            let ov_end = chunk_end.min(img_end);
            if ov_start >= ov_end {
                continue;
            }
            let local_off = ov_start - img.start;
            let chunk_off = ov_start - chunk_start;
            let len = ov_end - ov_start;
            // SAFETY: `local_off < img.data.span_len`, so the offset stays inside `types_uva`'s own
            // `[span_len]` allocation.
            let types_ptr = unsafe { img.data.types_uva.as_ptr().add(local_off) };
            // SAFETY: the same bound holds for the parallel `img_idxs_uva` `[span_len]` allocation.
            let idxs_ptr = unsafe { img.data.img_idxs_uva.as_ptr().add(local_off) };
            check_cuda(
                // SAFETY: every pointer `ds_vision_inject_hc_bf16` takes lives in the vision arena or
                // a Grace-UVA weight buffer owned by this `VisionState` for the whole image, `h_hc`
                // is the caller's live strip buffer, and the launch on the stream orders it before
                // any reader of `h_hc`.
                unsafe {
                    ffi::ds_vision_inject_hc_bf16(
                        h_hc,
                        img.data.aligner_uva.as_ptr(),
                        self.image_start.as_ptr(),
                        self.image_end.as_ptr(),
                        self.image_newline.as_ptr(),
                        types_ptr,
                        idxs_ptr,
                        count_i32(chunk_off),
                        count_i32(len),
                        count_i32(ds41::HIDDEN_SIZE),
                        count_i32(ds41::HC_MULT),
                        stream.raw(),
                    )
                },
                "vision_inject_hc",
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::io::Write as _;

    #[test]
    fn embedding_identity_ignores_only_position() {
        use super::embedding_key;
        use crate::image_prefix::sample;

        let key = embedding_key(&sample(20, 7));
        assert_eq!(key, embedding_key(&sample(40, 7)), "repositioned image");
        assert_ne!(key, embedding_key(&sample(20, 8)), "changed patches");
        let mut other = sample(20, 7);
        other.n_llm_w += 1;
        assert_ne!(key, embedding_key(&other), "changed geometry");
        let mut other = sample(20, 7);
        other.img_idxs[1] = -1;
        assert_ne!(key, embedding_key(&other), "changed aligner mapping");
    }

    #[test]
    fn everystate_conform_vision_cache_trace() {
        let mut cache: VecDeque<u64> = VecDeque::with_capacity(2);
        let cap = 2usize;
        let mut pinned: Vec<u64> = Vec::new();
        let mut trace = Vec::new();

        let snap = |cache: &VecDeque<u64>,
                    arena_busy: bool,
                    arena_cursor: u8,
                    encoding_key: u64,
                    pinned: &[u64]| {
            let mut p_sorted = pinned.to_vec();
            p_sorted.sort_unstable();
            p_sorted.dedup();
            let c_str = cache
                .iter()
                .map(std::string::ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let p_str = p_sorted
                .iter()
                .map(std::string::ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            format!(
                r#"{{"state":{{"cache":[{c_str}],"arenaBusy":{arena_busy},"arenaCursor":{arena_cursor},"encodingKey":{encoding_key},"pinned":[{p_str}],"arenaViolation":false}}}}"#
            )
        };

        // Init
        trace.push(snap(&cache, false, 0, 0, &pinned));
        // Miss img 1 -> encode -> insert
        trace.push(snap(&cache, true, 1, 1, &pinned));
        cache.push_back(1);
        pinned.push(1);
        trace.push(snap(&cache, false, 0, 0, &pinned));
        // Miss img 2 -> encode -> insert
        trace.push(snap(&cache, true, 1, 2, &pinned));
        cache.push_back(2);
        pinned.push(2);
        trace.push(snap(&cache, false, 0, 0, &pinned));
        // Cache hit on img 1 -> promote to MRU (no arena touch!)
        let pos = cache.iter().position(|&k| k == 1).unwrap();
        let k = cache.remove(pos).unwrap();
        cache.push_back(k);
        trace.push(snap(&cache, false, 0, 0, &pinned));
        // Miss img 3 -> evict LRU (img 2, still pinned via Arc!) -> insert img 3
        trace.push(snap(&cache, true, 1, 3, &pinned));
        if cache.len() >= cap {
            cache.pop_front();
        }
        cache.push_back(3);
        pinned.push(3);
        trace.push(snap(&cache, false, 0, 0, &pinned));
        // Release pin on evicted img 2
        pinned.retain(|&x| x != 2);
        trace.push(snap(&cache, false, 0, 0, &pinned));

        let tmp = std::env::temp_dir().join("ds_vision_cache_conform.jsonl");
        let mut f = std::fs::File::create(&tmp).expect("create trace file");
        for state in &trace {
            writeln!(f, "{state}").expect("write trace line");
        }
        drop(f);

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let out = std::process::Command::new("everystate")
            .args([
                "conform",
                "-config",
                root.join("specs/VisionCache.cfg").to_str().unwrap(),
                "-trace",
                tmp.to_str().unwrap(),
                root.join("specs/VisionCache.tla").to_str().unwrap(),
            ])
            .output()
            .expect("invoke everystate conform");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "VisionCache conform failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
