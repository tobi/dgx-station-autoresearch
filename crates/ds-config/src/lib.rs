//! Exact model configuration and DGX Station GB300 hardware constants for
//! `deepseek-ai/DeepSeek-V4.1-Flash-1017`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

/// Fixed checkpoint symlink, relative to the repository root. Run commands there.
pub const DEFAULT_MODEL_DIR: &str = "models/deepseek-4.1-flash-1017";

/// Recovery instructions only: inference never runs a downloader or scans caches.
const MODEL_DOWNLOAD_HELP: &str = "\
Download the checkpoint manually:\n  hf download deepseek-ai/DeepSeek-V4.1-Flash-1017\n\
If hf is unavailable: uvx hf download deepseek-ai/DeepSeek-V4.1-Flash-1017\n\
Link the downloaded directory directly at ./models/deepseek-4.1-flash-1017.\n\
Preserve valid existing links.";

/// Verified UUID of this host's NVIDIA GB300 (Blackwell Ultra, SM 10.3, ATS-coherent).
pub const GB300_UUID: &str = "GPU-266a22fe-380a-3200-afa4-40faf996ff4a";

/// Verified UUID of this host's display GPU (RTX PRO 2000 Blackwell) — NEVER use for inference.
pub const RTX_DISPLAY_UUID: &str = "GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00";

/// Hardware constants for this exact DGX Station GB300.
pub mod hw {
    /// Major SM version of the GB300 compute die (Blackwell Ultra, `sm_103a`).
    pub const SM_MAJOR: i32 = 10;
    /// Minor SM version of the GB300 compute die (Blackwell Ultra, `sm_103a`).
    pub const SM_MINOR: i32 = 3;
    /// Total GB300 high-bandwidth memory in MiB (approximately 250.7 GiB).
    pub const GB300_HBM_MIB: usize = 256_703;
    /// Total GB300 high-bandwidth memory in bytes, derived from [`GB300_HBM_MIB`].
    pub const GB300_HBM_BYTES: usize = GB300_HBM_MIB * 1024 * 1024;
    /// Grace Neoverse-V2 ARM cores available beside the GB300.
    pub const GRACE_CPU_CORES: usize = 72;
    /// Coherent Grace `LPDDR5x` RMA tier usable for weights/KV staging, in GiB.
    pub const GRACE_RAM_GIB: usize = 488;
    /// Default hot routed experts pinned in `HBM3e` per backbone layer (out of 384).
    /// At `18,800,640 B` per expert this packs 330/384 (85.9%) routed experts into `HBM3e`
    /// (~231.1 GiB) beside ~8.2 GiB dense, up to ~7.2 GiB DSpark-5 MTP experts, and ~4 GiB
    /// scratch/cuBLASLt. MLA KV is **not** part of this budget: it lives in ATS-coherent Grace
    /// UVA (`ds-engine` `ScratchBuffers::alloc`) at 3.12 GiB per 1,048,576-token request, with
    /// only the first 8,192 tokens/slot GPU-first-touched into `HBM3e`. The split here is the
    /// load-time plan only; runtime residency is dynamic via `expert_ptr_table` patching.
    pub const DEFAULT_HOT_EXPERTS_PER_LAYER: usize = 330;
}

/// Compile-time exact architecture constants for DeepSeek-V4.1-Flash-1017.
pub mod ds41 {
    /// Checkpoint tokenizer vocab size.
    pub const VOCAB_SIZE: usize = 129_280;
    /// Residual/stream hidden width of the backbone.
    pub const HIDDEN_SIZE: usize = 5_120;
    /// `MoE` routed-expert intermediate width.
    pub const MOE_INTERMEDIATE_SIZE: usize = 2_304;
    /// Number of backbone layers (`MoE` + attention).
    pub const NUM_HIDDEN_LAYERS: usize = 40;
    /// Number of DSpark-5 multi-token-prediction layers.
    pub const NUM_MTP_LAYERS: usize = 3;
    /// Number of attention heads on the MLA path.
    pub const NUM_ATTENTION_HEADS: usize = 64;
    /// Attention head width.
    pub const HEAD_DIM: usize = 512;
    /// Per-head dim of the Q/K `RoPE` slice.
    pub const QK_ROPE_HEAD_DIM: usize = 64;
    /// Query Lora rank of the compressed MLA projection.
    pub const Q_LORA_RANK: usize = 1_280;
    /// Output Lora rank of the compressed MLA projection.
    pub const O_LORA_RANK: usize = 1_024;
    /// Number of output projection groups.
    pub const O_GROUPS: usize = 8;
    /// Sliding attention window (in tokens) beside the compressed MLA sources.
    pub const SLIDING_WINDOW: usize = 128;
    /// `SwiGLU` activation clamp.
    pub const SWIGLU_LIMIT: f32 = 10.0;
    /// `RMSNorm` epsilon.
    pub const RMS_NORM_EPS: f32 = 1e-20;
    /// Number of routed experts per `MoE` layer.
    pub const N_ROUTED_EXPERTS: usize = 384;
    /// Number of shared (always-on) experts per `MoE` layer.
    pub const N_SHARED_EXPERTS: usize = 1;
    /// Routed experts selected per token.
    pub const NUM_EXPERTS_PER_TOK: usize = 6;
    /// Scaling factor applied to routed expert outputs.
    pub const ROUTED_SCALING_FACTOR: f32 = 1.5;
    /// Hyper-connection multiplier (stream copies per HC group).
    pub const HC_MULT: usize = 4;
    /// Sinkhorn normalisation iterations of the HC router.
    pub const HC_SINKHORN_ITERS: usize = 20;
    /// HC Sinkhorn epsilon.
    pub const HC_EPS: f32 = 1e-6;
    /// Number of mixed hyper-connection colums.
    pub const MIX_HC: usize = (2 + HC_MULT) * HC_MULT; // 24

    /// Block size of FP8 block-scaled weights (elements per UE8M0 scale).
    pub const FP8_BLOCK_SIZE: usize = 32;
    /// Block size of MXFP4 block-scaled expert weights (elements per E8M0 scale).
    pub const FP4_BLOCK_SIZE: usize = 32;
    /// Block size of the compressed KV MXFP4 cache (elements per E8M0 scale).
    pub const COMPRESSED_KV_FP4_BLOCK_SIZE: usize = 16;

    /// Backbone layers owning a compressed MLA KV source.
    pub const KV_SOURCE_LAYER_IDS: [usize; 4] = [2, 8, 14, 20];
    /// Layers owning a compression-index KV source.
    pub const INDEX_SOURCE_LAYER_IDS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
    /// Number of heads in the compression index.
    pub const INDEX_N_HEADS: usize = 32;
    /// Head width of the compression index.
    pub const INDEX_HEAD_DIM: usize = 128;
    /// Top-k candidate count of the compression index.
    pub const INDEX_TOPK: usize = 512;
    /// Layer supplying the candidate block table for filtered attention.
    pub const CANDIDATE_SOURCE_LAYER_ID: usize = 20;
    /// Number of candidate blocks per request in the filtering table.
    pub const CANDIDATE_TOPK_BLOCKS: usize = 2_048;
    /// Tokens per candidate block in the filtering table.
    pub const CANDIDATE_BLOCK_SIZE: usize = 8;

    /// Layers owning an Engram n-gram embedding table.
    pub const ENGRAM_LAYER_IDS: [usize; 2] = [1, 14];
    /// Padd row counts of the two Engram tables.
    pub const ENGRAM_NUM_EMBEDDINGS: [usize; 2] = [384_006_168, 384_016_682];
    /// Largest n-gram size hashed by Engram (2/3/4-grams).
    pub const ENGRAM_MAX_NGRAM_SIZE: usize = 4;
    /// Engram hashing vocab (Python `np.random` draw base), distinct from [`VOCAB_SIZE`].
    pub const ENGRAM_VOCAB_SIZE: usize = 16_000_000;
    /// Number of hash heads per Engram n-gram size.
    pub const ENGRAM_N_HEADS: usize = 8;
    /// Engram row width (FP8 + UE8M0 dequant target).
    pub const ENGRAM_HEAD_DIM: usize = 256;
    /// Checkpoint pad token id used to padd Engram history.
    pub const ENGRAM_PAD_TOKEN_ID: u32 = 2;
    /// Number of distinct compressed Engram token ids.
    pub const ENGRAM_COMPRESSED_VOCAB_SIZE: usize = 99_092;
    /// Total Engram hash colums (3 n-gram sizes x 8 heads).
    pub const ENGRAM_HASH_COLS: usize = (ENGRAM_MAX_NGRAM_SIZE - 1) * ENGRAM_N_HEADS; // 24

    /// DSpark-5 draft block size (draft tokens per verify step).
    pub const DSPARK_BLOCK_SIZE: usize = 5;
    /// DSpark-5 noice token id reserved for draft slots.
    pub const DSPARK_NOISE_TOKEN_ID: u32 = 128_799;
    /// Backbone layers targeted by the DSpark-5 MTP head.
    pub const DSPARK_TARGET_LAYER_IDS: [usize; 3] = [37, 38, 39];
    /// Rank of the DSpark-5 markov transition table.
    pub const DSPARK_MARKOV_RANK: usize = 256;
    /// Routed experts per DSpark-5 MTP layer.
    pub const DSPARK_N_ROUTED_EXPERTS: usize = 128;
    /// Routed experts selected per token in the DSpark-5 MTP layers.
    pub const DSPARK_NUM_EXPERTS_PER_TOK: usize = 3;

    /// Number of native DeepSeek-V4.1 `ViT` vision-encoder layers.
    pub const VISION_NUM_LAYERS: usize = 32;
    /// Vision-encoder hidden width.
    pub const VISION_HIDDEN_SIZE: usize = 1024;
    /// Number of vision-encoder attention heads.
    pub const VISION_NUM_HEADS: usize = 16;
    /// Vision-encoder attention head width.
    pub const VISION_HEAD_DIM: usize = 64;
    /// Vision-encoder feed-forward intermediate width.
    pub const VISION_INTERMEDIATE_SIZE: usize = 2816;
    /// Vision patch edge length in pixels.
    pub const VISION_PATCH_SIZE: usize = 14;
    /// Vision patch element count (`3 x 14 x 14`).
    pub const VISION_PATCH_DIM: usize = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE; // 588
    /// Vision `RoPE` theta.
    pub const VISION_ROPE_THETA: f32 = 10_000.0;
    /// Spacial down-sample ratio of the 3x3 Aligner.
    pub const VISION_DOWNSAMPLE_RATIO: usize = 3;
    /// Aligner input width (`hidden x 3 x 3`).
    pub const VISION_ALIGNER_IN_DIM: usize =
        VISION_HIDDEN_SIZE * VISION_DOWNSAMPLE_RATIO * VISION_DOWNSAMPLE_RATIO; // 9216
    /// Maximum image tokens accepted per request.
    pub const VISION_MAX_IMAGE_TOKENS: usize = 1024;
    /// Minimum image pixels accepted per request (`544 x 544`).
    pub const VISION_MIN_PIXELS: usize = 295_936; // 544 * 544
    /// Vision `RMSNorm` epsilon.
    pub const VISION_RMS_NORM_EPS: f32 = 1e-6;

    /// Begin-of-sequence token id.
    pub const BOS_TOKEN_ID: u32 = 0;
    /// End-of-sequence token id.
    pub const EOS_TOKEN_ID: u32 = 1;
    /// Padd token id.
    pub const PAD_TOKEN_ID: u32 = 2;
    /// System-message decollator token id.
    pub const SYSTEM_TOKEN_ID: u32 = 128_799;
    /// User-message decollator token id.
    pub const USER_TOKEN_ID: u32 = 128_803;
    /// Assistant-message decollator token id.
    pub const ASSISTANT_TOKEN_ID: u32 = 128_804;
    /// Reasoning-block open token id.
    pub const THINK_START_TOKEN_ID: u32 = 128_821;
    /// Reasoning-block close token id.
    pub const THINK_END_TOKEN_ID: u32 = 128_822;
    /// DSML tool-call token id.
    pub const DSML_TOKEN_ID: u32 = 128_825;
    /// Image placeholder token id.
    pub const IMAGE_TOKEN_ID: u32 = 129_264;
}

/// Parsed checkpoint `config.json` root.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelConfig {
    /// Model family tag, e.g. `deepseek_v41`.
    pub model_type: String,
    /// Begin-of-sequence token id from the checkpoint tokenizer.
    pub bos_token_id: u32,
    /// End-of-sequence token id from the checkpoint tokenizer.
    pub eos_token_id: u32,
    /// Padd token id from the checkpoint tokenizer.
    pub pad_token_id: u32,
    /// Image placeholder token id (absent on text-only checkpoints).
    #[serde(default)]
    pub image_token_id: Option<u32>,
    /// Quantization scheme metadata (native MXFP4/FP8 block scaling).
    pub quantization_config: QuantizationConfig,
    /// Text backbone architecture.
    pub text_config: TextConfig,
}

/// Checkpoint quantation metadata; this provider never re-quantizes.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct QuantizationConfig {
    /// Quantation method label, e.g. `mxfp4`.
    pub quant_method: String,
    /// Activation scaling scheme label.
    pub activation_scheme: String,
    /// Weight block scaling shape recorded in the checkpoint.
    pub weight_block_size: [usize; 2],
    /// Scale format label (UE8M0/E8M0 block exponents).
    pub scale_fmt: String,
    /// Expert weight dtype override, if the checkpoint declares one.
    pub expert_dtype: Option<String>,
}

/// `RoPE` scaling section of the text config.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RopeScalingConfig {
    /// `RoPE` scaling type, e.g. `yarn`.
    pub rope_type: String,
    /// `RoPE` scaling factor.
    pub factor: f32,
    /// Fast beta of the two-band `RoPE` interpolation.
    pub beta_fast: f32,
    /// Slow beta of the two-band `RoPE` interpolation.
    pub beta_slow: f32,
    /// Original (un-scaled) maximum position embuddings.
    pub original_max_position_embeddings: usize,
}

/// Text backbone architecture exactly as the checkpoint declares it.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextConfig {
    /// Tokenizer vocab size.
    pub vocab_size: usize,
    /// Residual/stream hidden width.
    pub hidden_size: usize,
    /// `MoE` routed-expert intermediate width.
    pub moe_intermediate_size: usize,
    /// Number of backbone layers.
    pub num_hidden_layers: usize,
    /// Number of attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value heads (MLA is multi-head but single-latent).
    pub num_key_value_heads: usize,
    /// Attention head width.
    pub head_dim: usize,
    /// Per-head dim of the Q/K `RoPE` slice.
    pub qk_rope_head_dim: usize,
    /// Query Lora rank of the compressed MLA projection.
    pub q_lora_rank: usize,
    /// Output Lora rank of the compressed MLA projection.
    pub o_lora_rank: usize,
    /// Number of output projection groups.
    pub o_groups: usize,
    /// `SwiGLU` activation clamp.
    pub swiglu_limit: f32,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f32,
    /// Maximum supported positions (the native context length).
    pub max_position_embeddings: usize,
    /// `RoPE` theta.
    pub rope_theta: f32,
    /// `RoPE` scaling section.
    pub rope_scaling: RopeScalingConfig,
    /// Number of routed experts per `MoE` layer.
    pub n_routed_experts: usize,
    /// Number of shared (always-on) experts per `MoE` layer.
    pub n_shared_experts: usize,
    /// Routed experts selected per token.
    pub num_experts_per_tok: usize,
    /// Router scoring function label.
    pub scoring_func: String,
    /// Whether the router top-k probabilities are normalised.
    pub norm_topk_prob: bool,
    /// Scaling factor applied to routed expert outputs.
    pub routed_scaling_factor: f32,
    /// Sliding attention window in tokens.
    pub sliding_window: usize,
    /// Per-layer compression ratios of the MLA KV cache.
    pub compress_ratios: Vec<usize>,
    /// `RoPE` theta used by the compressed MLA sources.
    pub compress_rope_theta: f32,
    /// Layers owning a compressed MLA KV source.
    pub kv_source_layer_ids: Vec<usize>,
    /// Layers owning a compression-index KV source.
    pub index_source_layer_ids: Vec<usize>,
    /// Number of heads in the compression index.
    pub index_n_heads: usize,
    /// Head width of the compression index.
    pub index_head_dim: usize,
    /// Top-k candidate count of the compression index.
    pub index_topk: usize,
    /// Layer supplying the candidate block table.
    pub candidate_source_layer_id: usize,
    /// Number of candidate blocks per request.
    pub candidate_topk_blocks: usize,
    /// Tokens per candidate block.
    pub candidate_block_size: usize,
    /// Hyper-connection multiplier.
    pub hc_mult: usize,
    /// Sinkhorn normalisation iterations of the HC router.
    pub hc_sinkhorn_iters: usize,
    /// HC Sinkhorn epsilon.
    pub hc_eps: f32,
    /// Layers owning an Engram n-gram embedding table.
    pub engram_layer_ids: Vec<usize>,
    /// Padd row counts of the Engram tables.
    pub engram_num_embeddings: Vec<usize>,
    /// Largest n-gram size hashed by Engram.
    pub engram_max_ngram_size: usize,
    /// Engram hashing vocab size.
    pub engram_vocab_size: usize,
    /// Number of hash heads per Engram n-gram size.
    pub engram_n_heads: usize,
    /// Engram row width.
    pub engram_head_dim: usize,
    /// Checkpoint pad token id used to padd Engram history.
    pub engram_pad_token_id: u32,
    /// Number of distinct compressed Engram token ids.
    pub engram_compressed_vocab_size: usize,
    /// Number of DSpark-5 multi-token-prediction layers.
    pub num_nextn_predict_layers: usize,
    /// DSpark-5 draft block size.
    pub dspark_block_size: usize,
    /// DSpark-5 noice token id.
    pub dspark_noise_token_id: u32,
    /// Backbone layers targeted by the DSpark-5 MTP head.
    pub dspark_target_layer_ids: Vec<usize>,
    /// Rank of the DSpark-5 markov transition table.
    pub dspark_markov_rank: usize,
    /// Routed experts per DSpark-5 MTP layer.
    pub dspark_n_routed_experts: usize,
    /// Routed experts selected per token in the DSpark-5 MTP layers.
    pub dspark_num_experts_per_tok: usize,
}

impl ModelConfig {
    /// Load and parse `config.json` through the fixed model-directory entry.
    ///
    /// # Errors
    /// Returns an error if `config.json` cannot be read from `model_dir` or does not parse as a
    /// DeepSeek-V4.1 checkpoint config. The path is reported, never silently replaced.
    pub fn load_from_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("config.json");
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        Ok(cfg)
    }

    /// Whether `layer_id` owns a compressed MLA KV source.
    pub fn is_kv_source(&self, layer_id: usize) -> bool {
        layer_id < self.text_config.num_hidden_layers
            && self.text_config.kv_source_layer_ids.contains(&layer_id)
    }

    /// Whether `layer_id` owns a compression-index KV source.
    pub fn is_index_source(&self, layer_id: usize) -> bool {
        layer_id < self.text_config.num_hidden_layers
            && self.text_config.index_source_layer_ids.contains(&layer_id)
    }

    /// Engram table index (`0`/`1`) of `layer_id`, or `None` for a non-Engram layer.
    pub fn is_engram_layer(&self, layer_id: usize) -> Option<usize> {
        self.text_config
            .engram_layer_ids
            .iter()
            .position(|&id| id == layer_id)
    }

    /// Compression ratio of `layer_id`'s MLA KV cache (`0` outside a source layer).
    pub fn compress_ratio(&self, layer_id: usize) -> usize {
        self.text_config
            .compress_ratios
            .get(layer_id)
            .copied()
            .unwrap_or(0)
    }
}

/// Shard map of the checkpoint (`model.safetensors.index.json`).
#[derive(Debug, Clone, Deserialize)]
pub struct SafetensorsIndex {
    /// `tensor name -> shard file name` for every tensor in the checkpoint.
    pub weight_map: BTreeMap<String, String>,
}

impl SafetensorsIndex {
    /// Load and parse `model.safetensors.index.json` through the fixed model-directory entry.
    ///
    /// # Errors
    /// Returns an error if the index cannot be read from `model_dir` or does not parse as a
    /// safetensors shard index. The path is reported, never silently replaced.
    pub fn load_from_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("model.safetensors.index.json");
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let idx: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        Ok(idx)
    }

    /// Sorted, deduplicated shard file names referenced by the index.
    pub fn shard_files(&self) -> Vec<String> {
        let mut set: Vec<String> = self.weight_map.values().cloned().collect();
        set.sort();
        set.dedup();
        set
    }
}

/// No environment overrides, cache discovery, or automatic downloads.
pub fn default_model_dir() -> PathBuf {
    PathBuf::from(DEFAULT_MODEL_DIR)
}

/// Validate the fixed entry before any local tokenizer or GPU initialization.
/// Keep the symlink path so all model files are opened through the same entry.
///
/// # Errors
/// Returns an error if the entry is missing, is not a symlink, or does not resolve to a live
/// checkpoint directory. The message always names the fixed path and the manual download steps.
pub fn require_model_dir() -> Result<PathBuf> {
    let path = default_model_dir();
    validate_model_symlink(&path)?;
    Ok(path)
}

fn validate_model_symlink(path: &Path) -> Result<()> {
    let entry = fs::symlink_metadata(path).with_context(|| {
        format!(
            "missing model symlink {}; run from the repository root and link it to the checkpoint directory\n{}",
            path.display(),
            MODEL_DOWNLOAD_HELP
        )
    })?;
    ensure!(
        entry.file_type().is_symlink(),
        "model entry {} must be a symlink to a checkpoint directory",
        path.display()
    );
    let target = fs::metadata(path).with_context(|| {
        format!(
            "broken or inaccessible model symlink {}\n{}",
            path.display(),
            MODEL_DOWNLOAD_HELP
        )
    })?;
    ensure!(
        target.is_dir(),
        "model symlink {} must point to a checkpoint directory",
        path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_tree_stays_out_of_git() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        if !root.join(".git").exists() {
            return; // Source archives have no index.
        }
        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .current_dir(&root)
                .args(args)
                .output()
                .expect("git required in checkout");
            assert!(out.status.success(), "git {args:?} failed");
            out.stdout
        };
        git(&["check-ignore", "--no-index", "models/"]);
        assert!(git(&["ls-files", "--", "models"]).is_empty());
    }

    /// Removes a temporary model-directory tree on scope exit, even when an assertion panics.
    struct Cleanup(PathBuf);

    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn model_location_is_fixed_and_relative() {
        assert_eq!(
            default_model_dir(),
            PathBuf::from("models/deepseek-4.1-flash-1017")
        );
    }

    #[test]
    fn model_entry_must_be_a_live_directory_symlink() {
        let root = std::env::temp_dir().join(format!("ds-config-path-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let _cleanup = Cleanup(root.clone());
        let entry = root.join("model");
        assert!(
            validate_model_symlink(&entry)
                .unwrap_err()
                .to_string()
                .contains("missing model symlink")
        );
        assert!(
            validate_model_symlink(&entry)
                .unwrap_err()
                .to_string()
                .contains("hf download deepseek-ai/DeepSeek-V4.1-Flash-1017")
        );
        fs::create_dir(&entry).unwrap();
        assert!(
            validate_model_symlink(&entry)
                .unwrap_err()
                .to_string()
                .contains("must be a symlink")
        );
        fs::remove_dir(&entry).unwrap();
        std::os::unix::fs::symlink("checkpoint", &entry).unwrap();
        assert!(
            validate_model_symlink(&entry)
                .unwrap_err()
                .to_string()
                .contains("broken")
        );
        let error = validate_model_symlink(&entry).unwrap_err().to_string();
        assert!(error.contains("hf download deepseek-ai/DeepSeek-V4.1-Flash-1017"));
        assert!(error.contains("./models/deepseek-4.1-flash-1017"));
        fs::write(root.join("checkpoint"), b"not a directory").unwrap();
        assert!(
            validate_model_symlink(&entry)
                .unwrap_err()
                .to_string()
                .contains("must point to a checkpoint directory")
        );
        fs::remove_file(root.join("checkpoint")).unwrap();
        fs::create_dir(root.join("checkpoint")).unwrap();
        validate_model_symlink(&entry).unwrap();

        // A shared models directory may itself be a symlink; each model entry
        // must still be a live checkpoint-directory symlink.
        let models = root.join("models");
        std::os::unix::fs::symlink(".", &models).unwrap();
        validate_model_symlink(&models.join("model")).unwrap();
        fs::remove_dir(root.join("checkpoint")).unwrap();
        let error = validate_model_symlink(&models.join("model"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("hf download deepseek-ai/DeepSeek-V4.1-Flash-1017"));
    }

    #[test]
    fn loads_real_deepseek_v41_config() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(DEFAULT_MODEL_DIR);
        if !dir.join("config.json").exists() {
            return;
        }
        let cfg = ModelConfig::load_from_dir(&dir).expect("parse config.json");
        assert_eq!(cfg.model_type, "deepseek_v41");
        assert_eq!(cfg.text_config.hidden_size, ds41::HIDDEN_SIZE);
        assert_eq!(cfg.text_config.num_hidden_layers, ds41::NUM_HIDDEN_LAYERS);
        assert_eq!(cfg.text_config.n_routed_experts, ds41::N_ROUTED_EXPERTS);
        assert_eq!(
            cfg.text_config.num_experts_per_tok,
            ds41::NUM_EXPERTS_PER_TOK
        );
        assert_eq!(cfg.text_config.engram_layer_ids, ds41::ENGRAM_LAYER_IDS);
        assert_eq!(cfg.text_config.hc_mult, ds41::HC_MULT);
        assert_eq!(cfg.text_config.dspark_block_size, ds41::DSPARK_BLOCK_SIZE);
    }
}
