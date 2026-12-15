//! Static liveness & interference-graph activation arena colorer for GB300 `HBM3e`.
//!
//! Packs non-overlapping temporary GPU activation buffers from [`super::ScratchBuffers`] and
//! [`super::PrefillScratch`] into shared 256-byte-aligned `DeviceBuf<u8>` backing arenas while
//! explicitly modeling both `main_stream` and concurrent `aux_stream` fork/join windows.

use anyhow::{Result, bail, ensure};
use ds_config::ds41;
use ds_cuda::{CudaStream, DeviceBuf, WIN_KV_BYTES, check_cuda, ffi};

use crate::nums::ptr_usize;

/// Required alignment for every colored sub-slice inside a GPU activation arena.
/// Matches Blackwell `tcgen05`, TMA descriptor, and cuBLASLt 256-byte alignment requirements.
pub const ARENA_ALIGN_BYTES: usize = 256;

/// Bounded decode indexer row-tile width (`4` rows x `1,048,576` f32 = `16.0 MiB` `idx_score_scratch`,
/// `4` rows x `131,072` f32 = `2.0 MiB` `cand_block_scores`):
/// - Layers 2/8/14 (`ratio=2`, `524,288` stride): `8` rows/launch (1 launch for `B <= 8`).
/// - Layer 20 (`ratio=1`, `1,048,576` stride): `4` rows/launch (1 launch for `B <= 4`).
/// - Layers 24/28/32/36 (`cand_mode=2`, `16,384` stride): `256` rows/launch (1 launch for all `B <= 64`).
pub const DECODE_INDEXER_ROW_TILE: usize = 4;

/// Stream residency of a temporary activation buffer inside a forward step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArenaStream {
    /// Touched only on the primary compute stream (`main_stream`).
    Main,
    /// Touched only on the concurrent auxiliary stream (`aux_stream`).
    Aux,
    /// Written on one stream and read on the other (interferes with both streams).
    Both,
}

impl ArenaStream {
    #[inline]
    const fn touches_main(self) -> bool {
        matches!(self, Self::Main | Self::Both)
    }

    #[inline]
    const fn touches_aux(self) -> bool {
        matches!(self, Self::Aux | Self::Both)
    }
}

/// Static liveness specification for one temporary activation buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaBufferSpec {
    /// Human-readable buffer name for diagnostics and verification errors.
    pub name: &'static str,
    /// Exact unaligned byte length (`elements * size_of::<T>()`).
    pub bytes: usize,
    /// Which CUDA stream(s) access this buffer while live.
    pub stream: ArenaStream,
    /// Closed `[start_phase, end_phase]` liveness intervals (inclusive).
    pub intervals: &'static [(u16, u16)],
}

/// Asynchronous fork/join window where `main_stream` and `aux_stream` execute concurrently.
///
/// Between `start_phase` (fork event) and `end_phase` (join event), any buffer live on `Main`
/// at any phase in `[start_phase, end_phase]` interferes with any buffer live on `Aux` at any
/// phase in `[start_phase, end_phase]`, regardless of their nominal phase order within the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConcurrentWindow {
    /// Human-readable window label (e.g. `"attn_kv_comp_vs_q_proj"`).
    pub name: &'static str,
    /// First phase inside the concurrent fork/join region (inclusive).
    pub start_phase: u16,
    /// Last phase inside the concurrent fork/join region (inclusive).
    pub end_phase: u16,
}

/// Verified byte-offset packing plan produced by [`color_arena`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaPlan {
    /// 256-byte-aligned byte offset for each input [`ArenaBufferSpec`].
    pub offsets: Vec<usize>,
    /// 256-byte-aligned byte size reserved for each input [`ArenaBufferSpec`].
    pub sizes: Vec<usize>,
    /// Total backing `DeviceBuf<u8>` size in bytes (256-byte aligned).
    pub total_bytes: usize,
    /// Sum of aligned buffer sizes if every buffer had been allocated separately.
    pub uncolored_bytes: usize,
    /// Maximum simultaneously live aligned bytes across all phases (lower bound on `total_bytes`).
    pub peak_live_bytes: usize,
}

impl ArenaPlan {
    /// Bytes of `HBM3e` reclaimed by graph-coloring vs separate allocations.
    #[must_use]
    #[inline]
    pub const fn reclaimed_bytes(&self) -> usize {
        self.uncolored_bytes.saturating_sub(self.total_bytes)
    }

    /// Byte offset of buffer `idx` inside the backing arena.
    #[must_use]
    #[inline]
    pub fn offset(&self, idx: usize) -> usize {
        self.offsets[idx]
    }
}

/// Non-owning typed view into a 256-byte-aligned sub-range of a colored GPU `DeviceBuf<u8>` arena.
///
/// Lifetime safety: every `ArenaSlice<T>` inside [`super::ScratchBuffers`] or
/// [`super::PrefillScratch`] borrows the backing `_transient_arena: DeviceBuf<u8>` owned by the
/// same struct, and drops before/with that struct without calling `cudaFree`.
pub struct ArenaSlice<T: Copy> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: same ownership/access contract as `ds_cuda::DeviceBuf<T>`: device pointers are only
// passed to stream-ordered CUDA kernels and never aliased as host `&mut [T]`.
unsafe impl<T: Copy + Send> Send for ArenaSlice<T> {}
// SAFETY: shared references expose only the deterministic device address and element length.
unsafe impl<T: Copy + Sync> Sync for ArenaSlice<T> {}

impl<T: Copy> std::fmt::Debug for ArenaSlice<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArenaSlice")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl<T: Copy> ArenaSlice<T> {
    /// Creates a bounds- and alignment-checked typed slice inside `arena` at `byte_offset`.
    ///
    /// # Errors
    ///
    /// Fails when `byte_offset` is not 256-byte aligned or not aligned to `T`, when the arena base
    /// pointer is not 256-byte aligned, or when `[byte_offset, byte_offset + len * size_of::<T>())`
    /// exceeds `arena.len()`.
    pub fn from_arena(arena: &DeviceBuf<u8>, byte_offset: usize, len: usize) -> Result<Self> {
        ensure!(
            byte_offset.is_multiple_of(ARENA_ALIGN_BYTES),
            "arena slice byte_offset {byte_offset} is not {ARENA_ALIGN_BYTES}-byte aligned"
        );
        let align_t = std::mem::align_of::<T>();
        ensure!(
            byte_offset.is_multiple_of(align_t),
            "arena slice byte_offset {byte_offset} is not aligned to {align_t}"
        );
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("arena slice byte size overflow"))?;
        let end = byte_offset
            .checked_add(bytes)
            .ok_or_else(|| anyhow::anyhow!("arena slice end offset overflow"))?;
        ensure!(
            end <= arena.len(),
            "arena slice [{byte_offset}..{end}) exceeds backing arena length {}",
            arena.len()
        );
        if bytes == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
            });
        }
        let base_addr = ptr_usize(arena.as_ptr());
        ensure!(
            base_addr != 0 && base_addr.is_multiple_of(ARENA_ALIGN_BYTES),
            "backing arena base 0x{base_addr:x} is not {ARENA_ALIGN_BYTES}-byte aligned"
        );
        // SAFETY: `end <= arena.len()` and alignment of `base + byte_offset` to `T` are verified above.
        let ptr = unsafe { arena.as_ptr().cast_mut().add(byte_offset).cast::<T>() };
        Ok(Self { ptr, len })
    }

    /// Borrows the read-only device pointer handed to kernels.
    #[must_use]
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Borrows the write device pointer handed to kernels.
    #[must_use]
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Number of typed elements in this slice.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Reports whether this slice holds zero elements.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Queues an H2D copy of `src` into this slice on `stream`.
    ///
    /// # Errors
    ///
    /// Fails on length mismatch or CUDA memcpy error.
    pub fn copy_from_host(&mut self, src: &[T], stream: &CudaStream) -> Result<()> {
        if src.len() != self.len {
            bail!("arena H2D length mismatch: {} != {}", src.len(), self.len);
        }
        let bytes = std::mem::size_of_val(src);
        if bytes > 0 {
            check_cuda(
                // SAFETY: device slice is live and disjoint from host `src`, ordered on `stream`.
                unsafe {
                    ffi::ds_cuda_memcpy_h2d(
                        self.ptr.cast(),
                        src.as_ptr().cast(),
                        bytes,
                        stream.raw(),
                    )
                },
                "arena_memcpy_h2d",
            )?;
        }
        Ok(())
    }

    /// Copies the first `dst.len()` elements back to host on `stream` and syncs.
    ///
    /// # Errors
    ///
    /// Fails when `dst.len() > self.len` or on CUDA memcpy/sync error.
    pub fn copy_prefix_to_host(&self, dst: &mut [T], stream: &CudaStream) -> Result<()> {
        if dst.len() > self.len {
            bail!(
                "arena D2H prefix length {} exceeds slice length {}",
                dst.len(),
                self.len
            );
        }
        let bytes = std::mem::size_of_val(dst);
        if bytes > 0 {
            check_cuda(
                // SAFETY: device slice is live and disjoint from host `dst`; synced before return.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        dst.as_mut_ptr().cast(),
                        self.ptr.cast(),
                        bytes,
                        stream.raw(),
                    )
                },
                "arena_memcpy_d2h",
            )?;
            stream.sync()?;
        }
        Ok(())
    }

    /// Copies the entire slice back to host on `stream` and syncs.
    ///
    /// # Errors
    ///
    /// Fails on length mismatch or CUDA memcpy/sync error.
    pub fn copy_to_host(&self, dst: &mut [T], stream: &CudaStream) -> Result<()> {
        if dst.len() != self.len {
            bail!("arena D2H length mismatch: {} != {}", dst.len(), self.len);
        }
        self.copy_prefix_to_host(dst, stream)
    }

    /// Queues an asynchronous zero-fill of this slice on `stream`.
    ///
    /// # Errors
    ///
    /// Fails on CUDA memset error.
    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<()> {
        let bytes = self.len * std::mem::size_of::<T>();
        if bytes > 0 {
            check_cuda(
                // SAFETY: device slice is live for `bytes` on `stream`.
                unsafe { ffi::ds_cuda_memset_async(self.ptr.cast(), 0, bytes, stream.raw()) },
                "arena_memset_async",
            )?;
        }
        Ok(())
    }
}

#[inline]
const fn intervals_overlap(a: (u16, u16), b: (u16, u16)) -> bool {
    a.0 <= b.1 && b.0 <= a.1
}

#[inline]
fn spec_active_in(spec: &ArenaBufferSpec, range: (u16, u16)) -> bool {
    spec.intervals.iter().any(|&iv| intervals_overlap(iv, range))
}

/// Returns `true` iff two buffers can be simultaneously live (either at the same phase, or on
/// opposite streams inside any [`ConcurrentWindow`]).
#[must_use]
pub fn buffers_interfere(
    a: &ArenaBufferSpec,
    b: &ArenaBufferSpec,
    windows: &[ConcurrentWindow],
) -> bool {
    if a.bytes == 0 || b.bytes == 0 {
        return false;
    }
    // 1. Direct phase overlap (same stream or cross-stream).
    for &ia in a.intervals {
        for &ib in b.intervals {
            if intervals_overlap(ia, ib) {
                return true;
            }
        }
    }
    // 2. Cross-stream concurrency inside any fork/join window.
    for w in windows {
        let wr = (w.start_phase, w.end_phase);
        if spec_active_in(a, wr) && spec_active_in(b, wr) {
            let main_vs_aux = (a.stream.touches_main() && b.stream.touches_aux())
                || (a.stream.touches_aux() && b.stream.touches_main());
            if main_vs_aux {
                return true;
            }
        }
    }
    false
}

/// Aligns a byte size upward to [`ARENA_ALIGN_BYTES`] (`0` stays `0`).
#[must_use]
#[inline]
pub const fn align_arena_bytes(bytes: usize) -> usize {
    if bytes == 0 {
        0
    } else {
        bytes.next_multiple_of(ARENA_ALIGN_BYTES)
    }
}

/// Computes a verified, 256-byte-aligned interference-graph coloring for `specs` under `windows`.
///
/// Uses deterministic largest-first lowest-offset greedy packing, then exhaustively verifies all
/// pairwise non-overlap, alignment, and bounds invariants via [`verify_arena_plan`].
///
/// # Errors
///
/// Fails if any interval or concurrent window has `start > end`, or if verification fails.
#[expect(
    clippy::too_many_lines,
    reason = "single self-contained graph-coloring + peak-live + verification algorithm"
)]
pub fn color_arena(
    specs: &[ArenaBufferSpec],
    windows: &[ConcurrentWindow],
) -> Result<ArenaPlan> {
    for spec in specs {
        for &(s, e) in spec.intervals {
            ensure!(
                s <= e,
                "invalid liveness interval [{s}, {e}] for buffer {}",
                spec.name
            );
        }
    }
    for w in windows {
        ensure!(
            w.start_phase <= w.end_phase,
            "invalid concurrent window [{}, {}] for {}",
            w.start_phase,
            w.end_phase,
            w.name
        );
    }

    let n = specs.len();
    let sizes: Vec<usize> = specs.iter().map(|s| align_arena_bytes(s.bytes)).collect();
    let uncolored_bytes: usize = sizes.iter().copied().sum();

    // Build symmetric interference adjacency list.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in (i + 1)..n {
            if buffers_interfere(&specs[i], &specs[j], windows) {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }

    // Order by largest aligned size descending, then highest degree descending, then index.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        sizes[b]
            .cmp(&sizes[a])
            .then_with(|| adj[b].len().cmp(&adj[a].len()))
            .then_with(|| a.cmp(&b))
    });

    let mut offsets = vec![0usize; n];
    let mut placed = vec![false; n];
    let mut total_bytes = 0usize;
    let mut forbidden: Vec<(usize, usize)> = Vec::new();

    for &idx in &order {
        let sz = sizes[idx];
        if sz == 0 {
            offsets[idx] = 0;
            placed[idx] = true;
            continue;
        }
        forbidden.clear();
        for &nbr in &adj[idx] {
            if placed[nbr] && sizes[nbr] > 0 {
                forbidden.push((offsets[nbr], offsets[nbr] + sizes[nbr]));
            }
        }
        forbidden.sort_unstable_by_key(|&(start, _)| start);

        let mut cand = 0usize;
        for &(f_start, f_end) in &forbidden {
            if cand + sz <= f_start {
                break;
            }
            if cand < f_end {
                cand = f_end.next_multiple_of(ARENA_ALIGN_BYTES);
            }
        }
        offsets[idx] = cand;
        placed[idx] = true;
        total_bytes = total_bytes.max(cand + sz);
    }

    // Compute exact peak live bytes across all phases (and concurrent windows).
    let max_phase = specs
        .iter()
        .flat_map(|s| s.intervals.iter().map(|&(_, e)| e))
        .chain(windows.iter().map(|w| w.end_phase))
        .max()
        .unwrap_or(0);
    let mut peak_live_bytes = 0usize;
    for p in 0..=max_phase {
        let mut live = 0usize;
        for (i, s) in specs.iter().enumerate() {
            if spec_active_in(s, (p, p)) {
                live += sizes[i];
            }
        }
        peak_live_bytes = peak_live_bytes.max(live);
    }
    for w in windows {
        let wr = (w.start_phase, w.end_phase);
        let aux_in_w: usize = specs
            .iter()
            .enumerate()
            .filter(|(_, s)| s.stream == ArenaStream::Aux && spec_active_in(s, wr))
            .map(|(i, _)| sizes[i])
            .sum();
        for p in w.start_phase..=w.end_phase {
            let main_or_both_at_p: usize = specs
                .iter()
                .enumerate()
                .filter(|(_, s)| s.stream.touches_main() && spec_active_in(s, (p, p)))
                .map(|(i, _)| sizes[i])
                .sum();
            peak_live_bytes = peak_live_bytes.max(main_or_both_at_p + aux_in_w);
        }
    }

    let plan = ArenaPlan {
        offsets,
        sizes,
        total_bytes: align_arena_bytes(total_bytes),
        uncolored_bytes,
        peak_live_bytes,
    };
    verify_arena_plan(&plan, specs, windows)?;
    Ok(plan)
}

/// Exhaustively verifies alignment, bounds, and pairwise non-overlap for every interfering pair.
///
/// # Errors
///
/// Fails with a descriptive diagnostic if any invariant is violated.
pub fn verify_arena_plan(
    plan: &ArenaPlan,
    specs: &[ArenaBufferSpec],
    windows: &[ConcurrentWindow],
) -> Result<()> {
    ensure!(
        plan.offsets.len() == specs.len() && plan.sizes.len() == specs.len(),
        "arena plan length mismatch"
    );
    ensure!(
        plan.total_bytes.is_multiple_of(ARENA_ALIGN_BYTES),
        "arena total_bytes {} is not {ARENA_ALIGN_BYTES}-byte aligned",
        plan.total_bytes
    );
    for (i, spec) in specs.iter().enumerate() {
        let off = plan.offsets[i];
        let sz = plan.sizes[i];
        ensure!(
            off.is_multiple_of(ARENA_ALIGN_BYTES),
            "buffer {} offset {off} is not {ARENA_ALIGN_BYTES}-byte aligned",
            spec.name
        );
        ensure!(
            sz >= spec.bytes && sz.is_multiple_of(ARENA_ALIGN_BYTES),
            "buffer {} aligned size {sz} invalid for {} bytes",
            spec.name,
            spec.bytes
        );
        ensure!(
            off + sz <= plan.total_bytes,
            "buffer {} [{off}..{}) exceeds total_bytes {}",
            spec.name,
            off + sz,
            plan.total_bytes
        );
    }
    for i in 0..specs.len() {
        for j in (i + 1)..specs.len() {
            if buffers_interfere(&specs[i], &specs[j], windows) {
                let a0 = plan.offsets[i];
                let a1 = a0 + plan.sizes[i];
                let b0 = plan.offsets[j];
                let b1 = b0 + plan.sizes[j];
                let disjoint = a1 <= b0 || b1 <= a0;
                ensure!(
                    disjoint,
                    "interfering buffers {} [{a0}..{a1}) and {} [{b0}..{b1}) overlap!",
                    specs[i].name,
                    specs[j].name
                );
            }
        }
    }
    Ok(())
}

// ================================================================================================
// Production Graph 1: Decode / Step `ScratchBuffers` Transient Arena
// ================================================================================================

/// Named buffer indices inside the `ScratchBuffers` colored transient arena.
#[derive(Debug, Clone, Copy)]
#[expect(missing_docs, reason = "each field index corresponds 1:1 to the identically named ScratchBuffers field")]
pub struct ScratchArenaIndices {
    pub h_flat: usize,
    pub qr: usize,
    pub q: usize,
    pub kv_cur: usize,
    pub attn_out: usize,
    pub o_lora: usize,
    pub gate_logits: usize,
    pub ffn_gate: usize,
    pub ffn_act: usize,
    pub moe_act: usize,
    pub sub_out_f32: usize,
    pub moe_w2_partial_f32: usize,
    pub logits: usize,
    pub engram_kv_proj: usize,
    pub qr_norm: usize,
    pub comp_kv_f32: usize,
    pub comp_sc_f32: usize,
    pub comp_latent: usize,
    pub idx_k_raw_f32: usize,
    pub idx_q_bf16: usize,
    pub idx_w_f32: usize,
    pub idx_score_scratch: usize,
    pub cand_block_scores: usize,
    /// Element count of the row-tiled `idx_score_scratch` (`idx_row_tile * max_seq_len`).
    pub idx_score_elems: usize,
    /// Element count of the row-tiled `cand_block_scores` (`idx_row_tile * max_cand_blocks`).
    pub cand_block_scores_elems: usize,
    /// Element count of `engram_kv_proj`.
    pub engram_kv_proj_elems: usize,
}

/// Concurrent fork/join windows in `layers.rs` / `dspark.rs` decode execution.
pub const SCRATCH_CONCURRENT_WINDOWS: &[ConcurrentWindow] = &[
    ConcurrentWindow {
        name: "attn_kv_comp_vs_q_proj",
        start_phase: 2,
        end_phase: 2,
    },
    ConcurrentWindow {
        name: "hc_attn_aux_vs_mla_wo",
        start_phase: 4,
        end_phase: 5,
    },
    ConcurrentWindow {
        name: "shared_ffn_hc_aux_vs_routed_moe",
        start_phase: 7,
        end_phase: 7,
    },
    ConcurrentWindow {
        name: "dspark_seed_aux_vs_lm_head",
        start_phase: 9,
        end_phase: 9,
    },
];

/// Builds the static liveness specs for [`super::ScratchBuffers`].
///
/// Phases:
/// - `0`: Engram projection (`L1`, `L14`)
/// - `1`: Pre-attention `wkv_q` (`qr`)
/// - `2`: **Fork `aux_stream`** (`ev_fork_attn`..`ev_join_kv`):
///   - `Main`: `qr` (read), `qr_norm`, `q`, `idx_q_bf16`
///   - `Aux`: `qr` (read), `kv_cur`, `comp_kv_f32`, `comp_sc_f32`, `comp_latent`, `idx_k_raw_f32`, `idx_w_f32`
/// - `3`: Indexer score + `TopK` (`q` stays live for MLA; `idx_q_bf16`, `idx_w_f32`, `idx_score_scratch`, `cand_block_scores`)
/// - `4`: MLA attention (`q`, `attn_out`) || `aux_stream` `hc_attn` mixes (persistent `post_mix`/`comb_mix`)
/// - `5`: `wo_a` -> `wo_b` (`attn_out`, `o_lora`) || `aux_stream` `hc_attn` mixes
/// - `6`: Post-attention HC (persistent buffers only)
/// - `7`: **Fork `aux_stream`** (`ev_fork_shared`..`ev_join_ffn`):
///   - `Main`: `gate_logits`, `moe_act`, `sub_out_f32`, `moe_w2_partial_f32`
///   - `Aux`: `ffn_gate`, `ffn_act` (+ persistent `sub_out`, `post_mix`, `comb_mix`)
/// - `8`: Post-FFN HC (`sub_out_f32`, `moe_w2_partial_f32`)
/// - `9`: Layer 39 / `DSpark` `lm_head` + sampling (`logits`) || `aux_stream` `DSpark` seeding (uses `dsp.*`)
/// - `10`: Isolated `prefix_cache.rs` layer-timing helper (`h_flat`)
#[must_use]
#[expect(
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "declarative table of all 23 ScratchBuffers transient specs; `full` mirrors ScratchBuffers::alloc"
)]
pub fn scratch_arena_specs(
    max_batch: usize,
    vocab_size: usize,
    max_seq_len: usize,
    full: bool,
) -> (Vec<ArenaBufferSpec>, ScratchArenaIndices) {
    let d = ds41::HIDDEN_SIZE;
    let hc = ds41::HC_MULT;
    let inter = ds41::MOE_INTERMEDIATE_SIZE;
    let q_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
    let o_dim = ds41::O_GROUPS * ds41::O_LORA_RANK;
    let idx_row_tile = max_batch.clamp(1, DECODE_INDEXER_ROW_TILE);
    let max_cand_blocks = if full {
        max_seq_len.div_ceil(ds41::CANDIDATE_BLOCK_SIZE)
    } else {
        1
    };
    let idx_score_elems = idx_row_tile * max_seq_len;
    let cand_block_scores_elems = idx_row_tile * max_cand_blocks;
    let engram_kv_proj_elems = if full { max_batch * (hc + 1) * d } else { 1 };

    let specs = vec![
        ArenaBufferSpec {
            name: "h_flat",
            bytes: max_batch * d * std::mem::size_of::<u16>(),
            stream: ArenaStream::Main,
            intervals: &[(10, 10)],
        },
        ArenaBufferSpec {
            name: "qr",
            bytes: max_batch * (ds41::Q_LORA_RANK + ds41::HEAD_DIM) * std::mem::size_of::<u16>(),
            stream: ArenaStream::Both,
            intervals: &[(1, 2)],
        },
        ArenaBufferSpec {
            name: "q",
            bytes: max_batch * q_dim * std::mem::size_of::<u16>(),
            stream: ArenaStream::Main,
            intervals: &[(2, 4)],
        },
        ArenaBufferSpec {
            name: "kv_cur",
            bytes: max_batch * WIN_KV_BYTES,
            stream: ArenaStream::Aux,
            intervals: &[(2, 2)],
        },
        ArenaBufferSpec {
            name: "attn_out",
            bytes: max_batch * q_dim * std::mem::size_of::<u16>(),
            stream: ArenaStream::Main,
            intervals: &[(4, 5)],
        },
        ArenaBufferSpec {
            name: "o_lora",
            bytes: max_batch * o_dim * std::mem::size_of::<u16>(),
            stream: ArenaStream::Main,
            intervals: &[(5, 5)],
        },
        ArenaBufferSpec {
            name: "gate_logits",
            bytes: max_batch * ds41::N_ROUTED_EXPERTS * std::mem::size_of::<f32>(),
            stream: ArenaStream::Main,
            intervals: &[(7, 7)],
        },
        ArenaBufferSpec {
            name: "ffn_gate",
            bytes: max_batch * inter * 2 * std::mem::size_of::<u16>(),
            stream: ArenaStream::Aux,
            intervals: &[(7, 7)],
        },
        ArenaBufferSpec {
            name: "ffn_act",
            bytes: max_batch * inter * std::mem::size_of::<u16>(),
            stream: ArenaStream::Aux,
            intervals: &[(7, 7)],
        },
        ArenaBufferSpec {
            name: "moe_act",
            bytes: max_batch * ds41::NUM_EXPERTS_PER_TOK * inter * std::mem::size_of::<u16>(),
            stream: ArenaStream::Main,
            intervals: &[(7, 7)],
        },
        ArenaBufferSpec {
            name: "sub_out_f32",
            bytes: max_batch * d * std::mem::size_of::<f32>(),
            stream: ArenaStream::Main,
            intervals: &[(7, 8)],
        },
        ArenaBufferSpec {
            name: "moe_w2_partial_f32",
            bytes: max_batch * ds41::NUM_EXPERTS_PER_TOK * d * std::mem::size_of::<f32>(),
            stream: ArenaStream::Main,
            intervals: &[(7, 8)],
        },
        ArenaBufferSpec {
            name: "logits",
            bytes: max_batch * vocab_size * std::mem::size_of::<f32>(),
            stream: ArenaStream::Main,
            intervals: &[(9, 9)],
        },
        ArenaBufferSpec {
            name: "engram_kv_proj",
            bytes: engram_kv_proj_elems * std::mem::size_of::<u16>(),
            stream: ArenaStream::Main,
            intervals: &[(0, 0)],
        },
        ArenaBufferSpec {
            name: "qr_norm",
            bytes: max_batch * ds41::Q_LORA_RANK * std::mem::size_of::<u16>(),
            stream: ArenaStream::Main,
            intervals: &[(2, 2)],
        },
        ArenaBufferSpec {
            name: "comp_kv_f32",
            bytes: max_batch * ds41::HEAD_DIM * std::mem::size_of::<f32>(),
            stream: ArenaStream::Aux,
            intervals: &[(2, 2)],
        },
        ArenaBufferSpec {
            name: "comp_sc_f32",
            bytes: max_batch * ds41::HEAD_DIM * std::mem::size_of::<f32>(),
            stream: ArenaStream::Aux,
            intervals: &[(2, 2)],
        },
        ArenaBufferSpec {
            name: "comp_latent",
            bytes: max_batch * ds41::HEAD_DIM * std::mem::size_of::<u16>(),
            stream: ArenaStream::Aux,
            intervals: &[(2, 2)],
        },
        ArenaBufferSpec {
            name: "idx_k_raw_f32",
            bytes: max_batch * ds41::INDEX_HEAD_DIM * std::mem::size_of::<f32>(),
            stream: ArenaStream::Aux,
            intervals: &[(2, 2)],
        },
        ArenaBufferSpec {
            name: "idx_q_bf16",
            bytes: max_batch * ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM * std::mem::size_of::<u16>(),
            stream: ArenaStream::Main,
            intervals: &[(2, 3)],
        },
        ArenaBufferSpec {
            name: "idx_w_f32",
            bytes: max_batch * ds41::INDEX_N_HEADS * std::mem::size_of::<f32>(),
            stream: ArenaStream::Both,
            intervals: &[(2, 3)],
        },
        ArenaBufferSpec {
            name: "idx_score_scratch",
            bytes: idx_score_elems * std::mem::size_of::<f32>(),
            stream: ArenaStream::Main,
            intervals: &[(3, 3)],
        },
        ArenaBufferSpec {
            name: "cand_block_scores",
            bytes: cand_block_scores_elems * std::mem::size_of::<f32>(),
            stream: ArenaStream::Main,
            intervals: &[(3, 3)],
        },
    ];

    let indices = ScratchArenaIndices {
        h_flat: 0,
        qr: 1,
        q: 2,
        kv_cur: 3,
        attn_out: 4,
        o_lora: 5,
        gate_logits: 6,
        ffn_gate: 7,
        ffn_act: 8,
        moe_act: 9,
        sub_out_f32: 10,
        moe_w2_partial_f32: 11,
        logits: 12,
        engram_kv_proj: 13,
        qr_norm: 14,
        comp_kv_f32: 15,
        comp_sc_f32: 16,
        comp_latent: 17,
        idx_k_raw_f32: 18,
        idx_q_bf16: 19,
        idx_w_f32: 20,
        idx_score_scratch: 21,
        cand_block_scores: 22,
        idx_score_elems,
        cand_block_scores_elems,
        engram_kv_proj_elems,
    };
    (specs, indices)
}

/// Computes the verified colored arena plan for [`super::ScratchBuffers`].
///
/// # Errors
///
/// Propagates any error from [`color_arena`].
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "`full` mirrors ScratchBuffers::alloc (full 40-layer vs 1-layer test scratch)"
)]
pub fn plan_scratch_arena(
    max_batch: usize,
    vocab_size: usize,
    max_seq_len: usize,
    full: bool,
) -> Result<(ArenaPlan, ScratchArenaIndices)> {
    let (specs, indices) = scratch_arena_specs(max_batch, vocab_size, max_seq_len, full);
    let plan = color_arena(&specs, SCRATCH_CONCURRENT_WINDOWS)?;
    Ok((plan, indices))
}

// ================================================================================================
// Production Graph 2: Large-Chunk `PrefillScratch` Transient Arena
// ================================================================================================

/// Named buffer indices inside the `PrefillScratch` colored transient arena.
#[derive(Debug, Clone, Copy)]
#[expect(missing_docs, reason = "each field index corresponds 1:1 to the identically named PrefillScratch field")]
pub struct PrefillArenaIndices {
    pub engram_kv_proj: usize,
    pub qr: usize,
    pub q: usize,
    pub o_lora: usize,
    pub ffn_gate: usize,
    pub comp_kv_f32: usize,
    pub comp_sc_f32: usize,
    pub comp_latent: usize,
    pub idx_k_raw_f32: usize,
    pub idx_q_bf16: usize,
    pub idx_w_f32: usize,
    pub gate_logits: usize,
    pub moe_w2_partials: usize,
    pub idx_score_scratch: usize,
    pub cand_block_scores: usize,
    /// Element count (`f32`) of `prefill.idx_score_scratch`.
    pub idx_score_elems: usize,
    /// Element count (`f32`) of `prefill.cand_block_scores`.
    pub cand_block_scores_elems: usize,
    /// Element count (`f32`) of `prefill.q_or_shared` (`moe_w2_partials`).
    pub moe_w2_partials_elems: usize,
    /// Element count (`u16`) of `prefill.q` (`max(strip_m * q_dim, strip_m * (hc + 1) * d)`).
    pub q_bf16_elems: usize,
}

/// Builds the static liveness specs for [`super::PrefillScratch`].
///
/// Note: in `prefill.rs`, `aux_stream` ONLY reads persistent `prefill_win_kv` (`WindowBlock` D2H &
/// trailing `win_kv_commit`) and `swap_stream` ONLY writes persistent `cold_stage_slab`. All
/// buffers below execute strictly on `main_stream`:
/// - `0`: Engram projection (`engram_kv_proj`)
/// - `1`: Pre-attn `wkv_q` + `kv_norm_rope` (`qr`)
/// - `2`: KV compressor + indexer K/W (`qr`, `comp_kv_f32`, `comp_sc_f32`, `comp_latent`, `idx_k_raw_f32`, `idx_w_f32`)
/// - `3`: Q projection + indexer Q + indexer score/`TopK` (`qr`, `q`, `idx_q_bf16`, `idx_w_f32`, `idx_score_scratch`, `cand_block_scores`)
/// - `4`: Sparse MLA attention (`q`)
/// - `5`: `wo_a` -> `wo_b` (`o_lora`)
/// - `6`: Shared expert FFN (`ffn_gate`)
/// - `7`: `MoE` router (`gate_logits`)
/// - `8`: Routed `MoE` W13+W2 partials (`moe_w2_partials`)
/// - `9`: Post-L39 `DSpark` seeding (`comp_latent`)
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "declarative table of all 15 PrefillScratch transient specs"
)]
pub fn prefill_arena_specs(
    max_m: usize,
    strip_m: usize,
    max_seq_len: usize,
) -> (Vec<ArenaBufferSpec>, PrefillArenaIndices) {
    let d = ds41::HIDDEN_SIZE;
    let hc = ds41::HC_MULT;
    let inter = ds41::MOE_INTERMEDIATE_SIZE;
    let q_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
    let o_dim = ds41::O_GROUPS * ds41::O_LORA_RANK;

    // Keep full 64 MiB (16 * 1M f32) indexer score scratch for production M >= 4096 so 518k/1M
    // prefill stays on the 3.85x faster SM103 tcgen05 shared-K path (at zero extra HBM inside the
    // 960 MiB / 480 MiB moe_w2_partials slab!), and scale proportionally for small test max_m.
    let idx_rows = if max_m >= 4096 {
        16usize
    } else {
        (max_m / 512).clamp(1, 16)
    };
    let max_cand_blocks = max_seq_len.div_ceil(ds41::CANDIDATE_BLOCK_SIZE);
    let idx_score_elems = idx_rows * max_seq_len;
    let cand_block_scores_elems = idx_rows * max_cand_blocks;
    let moe_w2_partials_elems = max_m * ds41::NUM_EXPERTS_PER_TOK * d;
    let q_bf16_elems = (strip_m * q_dim).max(strip_m * (hc + 1) * d);

    let specs = vec![
        ArenaBufferSpec {
            name: "engram_kv_proj",
            bytes: strip_m * (hc + 1) * d * std::mem::size_of::<u16>(),
            stream: ArenaStream::Main,
            intervals: &[(0, 0)],
        },
        ArenaBufferSpec {
            name: "qr",
            bytes: strip_m * (ds41::Q_LORA_RANK + ds41::HEAD_DIM) * std::mem::size_of::<u16>(),
            stream: ArenaStream::Main,
            intervals: &[(1, 3)],
        },
        ArenaBufferSpec {
            name: "q",
            bytes: q_bf16_elems * std::mem::size_of::<u16>(),
            stream: ArenaStream::Main,
            intervals: &[(3, 4)],
        },
        ArenaBufferSpec {
            name: "o_lora",
            bytes: strip_m * o_dim * std::mem::size_of::<u16>(),
            stream: ArenaStream::Main,
            intervals: &[(5, 5)],
        },
        ArenaBufferSpec {
            name: "ffn_gate",
            bytes: strip_m * inter * 2 * std::mem::size_of::<u16>(),
            stream: ArenaStream::Main,
            intervals: &[(6, 6)],
        },
        ArenaBufferSpec {
            name: "comp_kv_f32",
            bytes: strip_m * ds41::HEAD_DIM * std::mem::size_of::<f32>(),
            stream: ArenaStream::Main,
            intervals: &[(2, 2)],
        },
        ArenaBufferSpec {
            name: "comp_sc_f32",
            bytes: strip_m * ds41::HEAD_DIM * std::mem::size_of::<f32>(),
            stream: ArenaStream::Main,
            intervals: &[(2, 2)],
        },
        ArenaBufferSpec {
            name: "comp_latent",
            bytes: strip_m * ds41::HEAD_DIM * std::mem::size_of::<u16>(),
            stream: ArenaStream::Main,
            intervals: &[(2, 2), (9, 9)],
        },
        ArenaBufferSpec {
            name: "idx_k_raw_f32",
            bytes: strip_m * ds41::INDEX_HEAD_DIM * std::mem::size_of::<f32>(),
            stream: ArenaStream::Main,
            intervals: &[(2, 2)],
        },
        ArenaBufferSpec {
            name: "idx_q_bf16",
            bytes: strip_m * ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM * std::mem::size_of::<u16>(),
            stream: ArenaStream::Main,
            intervals: &[(3, 3)],
        },
        ArenaBufferSpec {
            name: "idx_w_f32",
            bytes: strip_m * ds41::INDEX_N_HEADS * std::mem::size_of::<f32>(),
            stream: ArenaStream::Main,
            intervals: &[(2, 3)],
        },
        ArenaBufferSpec {
            name: "gate_logits",
            bytes: strip_m * ds41::N_ROUTED_EXPERTS * std::mem::size_of::<f32>(),
            stream: ArenaStream::Main,
            intervals: &[(7, 7)],
        },
        ArenaBufferSpec {
            name: "moe_w2_partials",
            bytes: moe_w2_partials_elems * std::mem::size_of::<f32>(),
            stream: ArenaStream::Main,
            intervals: &[(8, 8)],
        },
        ArenaBufferSpec {
            name: "idx_score_scratch",
            bytes: idx_score_elems * std::mem::size_of::<f32>(),
            stream: ArenaStream::Main,
            intervals: &[(3, 3)],
        },
        ArenaBufferSpec {
            name: "cand_block_scores",
            bytes: cand_block_scores_elems * std::mem::size_of::<f32>(),
            stream: ArenaStream::Main,
            intervals: &[(3, 3)],
        },
    ];

    let indices = PrefillArenaIndices {
        engram_kv_proj: 0,
        qr: 1,
        q: 2,
        o_lora: 3,
        ffn_gate: 4,
        comp_kv_f32: 5,
        comp_sc_f32: 6,
        comp_latent: 7,
        idx_k_raw_f32: 8,
        idx_q_bf16: 9,
        idx_w_f32: 10,
        gate_logits: 11,
        moe_w2_partials: 12,
        idx_score_scratch: 13,
        cand_block_scores: 14,
        idx_score_elems,
        cand_block_scores_elems,
        moe_w2_partials_elems,
        q_bf16_elems,
    };
    (specs, indices)
}

/// Computes the verified colored arena plan for [`super::PrefillScratch`].
///
/// # Errors
///
/// Propagates any error from [`color_arena`].
pub fn plan_prefill_arena(
    max_m: usize,
    strip_m: usize,
    max_seq_len: usize,
) -> Result<(ArenaPlan, PrefillArenaIndices)> {
    let (specs, indices) = prefill_arena_specs(max_m, strip_m, max_seq_len);
    let plan = color_arena(&specs, &[])?;
    Ok((plan, indices))
}

/// Computes `(score_stride, cand_block_stride, tile_rows)` for row-tiled decode Lightning Indexer.
///
/// Uses only static batch/layer bounds (zero host reads of `d_pos_ids`), so the resulting loop is
/// 100% CUDA-Graph-capture-safe.
#[must_use]
pub fn decode_indexer_row_tile_plan(
    batch: usize,
    max_comp_len: usize,
    max_cand_blocks: usize,
    cand_mode: i32,
    score_scratch_elems: usize,
    cand_block_scores_elems: usize,
) -> (usize, usize, usize) {
    let cand_span = ds41::CANDIDATE_TOPK_BLOCKS * ds41::CANDIDATE_BLOCK_SIZE;
    let score_stride = if cand_mode == 2 {
        cand_span.min(max_comp_len).max(1)
    } else {
        max_comp_len.max(1)
    };
    let cand_block_stride = max_cand_blocks.max(1);
    let cap_scores = (score_scratch_elems / score_stride).max(1);
    let cap_cands = if cand_mode == 1 {
        (cand_block_scores_elems / cand_block_stride).max(1)
    } else {
        usize::MAX
    };
    let tile_rows = batch.min(cap_scores).min(cap_cands).max(1);
    (score_stride, cand_block_stride, tile_rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::GB300_ACTUAL_MAX_CONTEXT_TOKENS;
    use crate::nums::size_f64;

    #[test]
    fn scratch_arena_coloring_reclaims_hbm_and_preserves_aux_concurrency() {
        let (specs, idx) = scratch_arena_specs(
            16,
            ds41::VOCAB_SIZE,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            true,
        );
        let plan = color_arena(&specs, SCRATCH_CONCURRENT_WINDOWS).expect("scratch arena plan");
        verify_arena_plan(&plan, &specs, SCRATCH_CONCURRENT_WINDOWS).expect("verify scratch plan");

        // Every offset is 256-byte aligned.
        for &off in &plan.offsets {
            assert_eq!(off % ARENA_ALIGN_BYTES, 0);
        }

        // Cross-stream concurrent pairs MUST be strictly disjoint:
        let check_disjoint = |a: usize, b: usize| {
            assert!(buffers_interfere(&specs[a], &specs[b], SCRATCH_CONCURRENT_WINDOWS));
            let a0 = plan.offsets[a];
            let a1 = a0 + plan.sizes[a];
            let b0 = plan.offsets[b];
            let b1 = b0 + plan.sizes[b];
            assert!(
                a1 <= b0 || b1 <= a0,
                "concurrent buffers {} [{a0}..{a1}) and {} [{b0}..{b1}) overlap",
                specs[a].name,
                specs[b].name
            );
        };
        // Window 1: aux kv/comp/idx_k/idx_w || main q_norm/q/idx_q
        check_disjoint(idx.q, idx.comp_kv_f32);
        check_disjoint(idx.q, idx.comp_sc_f32);
        check_disjoint(idx.q, idx.comp_latent);
        check_disjoint(idx.q, idx.idx_k_raw_f32);
        check_disjoint(idx.q, idx.idx_w_f32);
        check_disjoint(idx.q, idx.kv_cur);
        check_disjoint(idx.idx_q_bf16, idx.comp_kv_f32);
        check_disjoint(idx.qr, idx.q);
        check_disjoint(idx.qr, idx.qr_norm);
        // Phase 3: q stays live across indexer scoring!
        check_disjoint(idx.q, idx.idx_score_scratch);
        check_disjoint(idx.q, idx.cand_block_scores);
        check_disjoint(idx.idx_score_scratch, idx.cand_block_scores);
        // Window 3: aux shared expert (ffn_gate, ffn_act) || main router/MoE
        check_disjoint(idx.ffn_gate, idx.gate_logits);
        check_disjoint(idx.ffn_gate, idx.moe_act);
        check_disjoint(idx.ffn_gate, idx.moe_w2_partial_f32);
        check_disjoint(idx.ffn_act, idx.moe_w2_partial_f32);
        check_disjoint(idx.ffn_gate, idx.sub_out_f32);

        // Logits (7.89 MiB) aliases inside the 16 MiB idx_score_scratch region -> total ~19.13 MiB!
        assert!(
            plan.total_bytes <= 20 * 1024 * 1024,
            "expected <= 20 MiB colored ScratchBuffers arena, got {:.2} MiB",
            size_f64(plan.total_bytes) / (1024.0 * 1024.0)
        );
        // Compared to uncolored pre-Wave-2 (88.2 MiB), colored + row-tiled saves > 68 MiB!
        assert!(plan.reclaimed_bytes() >= 12 * 1024 * 1024);
    }

    #[test]
    fn prefill_arena_coloring_packs_all_transients_inside_960mib_slab() {
        let (specs, idx) = prefill_arena_specs(8192, 8192, GB300_ACTUAL_MAX_CONTEXT_TOKENS);
        let plan = color_arena(&specs, &[]).expect("prefill arena plan");
        verify_arena_plan(&plan, &specs, &[]).expect("verify prefill plan");

        // Exact theoretical lower bound: 960 MiB (dominated by moe_w2_partials [8192, 6, 5120] f32).
        let expected_moe_partials = 8192 * ds41::NUM_EXPERTS_PER_TOK * ds41::HIDDEN_SIZE * 4;
        assert_eq!(plan.total_bytes, expected_moe_partials);
        // All other transients (including 64 MiB idx_score_scratch + 8 MiB cand_block_scores) pack for 0 extra HBM!
        assert!(
            plan.reclaimed_bytes() >= 420 * 1024 * 1024,
            "expected >= 420 MiB reclaimed inside prefill arena (incl. indexer scratch), got {:.2} MiB",
            size_f64(plan.reclaimed_bytes()) / (1024.0 * 1024.0)
        );
        // Verify Phase 3 indexer buffers don't collide with live Q (512 MiB).
        for &other in &[idx.qr, idx.idx_q_bf16, idx.idx_w_f32, idx.idx_score_scratch, idx.cand_block_scores] {
            let q0 = plan.offsets[idx.q];
            let q1 = q0 + plan.sizes[idx.q];
            let o0 = plan.offsets[other];
            let o1 = o0 + plan.sizes[other];
            assert!(q1 <= o0 || o1 <= q0, "q overlaps {}", specs[other].name);
        }
    }

    #[test]
    fn concurrent_window_forces_disjoint_even_with_non_overlapping_nominal_phases() {
        let specs = [
            ArenaBufferSpec {
                name: "main_early",
                bytes: 4096,
                stream: ArenaStream::Main,
                intervals: &[(10, 10)],
            },
            ArenaBufferSpec {
                name: "aux_late_same_window",
                bytes: 4096,
                stream: ArenaStream::Aux,
                intervals: &[(12, 12)],
            },
            ArenaBufferSpec {
                name: "main_after_join",
                bytes: 4096,
                stream: ArenaStream::Main,
                intervals: &[(13, 13)],
            },
        ];
        let windows = [ConcurrentWindow {
            name: "fork_join",
            start_phase: 10,
            end_phase: 12,
        }];
        let plan = color_arena(&specs, &windows).expect("plan");
        // main_early (10) and aux_late_same_window (12) MUST NOT overlap!
        assert_ne!(plan.offsets[0], plan.offsets[1]);
        assert_eq!(plan.total_bytes, 8192);
        // main_after_join (13) CAN reuse offset 0!
        assert_eq!(plan.offsets[2], 0);
    }

    #[test]
    fn verify_rejects_overlapping_interfering_plan() {
        let specs = [
            ArenaBufferSpec {
                name: "a",
                bytes: 512,
                stream: ArenaStream::Main,
                intervals: &[(1, 1)],
            },
            ArenaBufferSpec {
                name: "b",
                bytes: 512,
                stream: ArenaStream::Aux,
                intervals: &[(1, 1)],
            },
        ];
        let bad_plan = ArenaPlan {
            offsets: vec![0, 0],
            sizes: vec![512, 512],
            total_bytes: 512,
            uncolored_bytes: 1024,
            peak_live_bytes: 1024,
        };
        assert!(verify_arena_plan(&bad_plan, &specs, &[]).is_err());
    }

    #[test]
    fn decode_indexer_row_tile_plan_bounds_all_modes() {
        let score_elems = DECODE_INDEXER_ROW_TILE * GB300_ACTUAL_MAX_CONTEXT_TOKENS;
        let cand_elems = DECODE_INDEXER_ROW_TILE * (GB300_ACTUAL_MAX_CONTEXT_TOKENS / 8);

        // L2/8/14 (cand_mode=0, ratio=2, max_comp_len=524,288): B=8 fits in 1 launch, B=16 in 2!
        let (ss0, _, t0_b8) =
            decode_indexer_row_tile_plan(8, 524_288, 131_072, 0, score_elems, cand_elems);
        assert_eq!(ss0, 524_288);
        assert_eq!(t0_b8, 8);
        let (_, _, t0_b16) =
            decode_indexer_row_tile_plan(16, 524_288, 131_072, 0, score_elems, cand_elems);
        assert_eq!(t0_b16, 8);
        assert!(t0_b16 * ss0 <= score_elems);

        // L20 (cand_mode=1, ratio=1, max_comp_len=1,048,576): 4 rows/launch!
        let (ss1, cs1, t1_b16) =
            decode_indexer_row_tile_plan(16, 1_048_576, 131_072, 1, score_elems, cand_elems);
        assert_eq!(ss1, 1_048_576);
        assert_eq!(cs1, 131_072);
        assert_eq!(t1_b16, 4);
        assert!(t1_b16 * ss1 <= score_elems && t1_b16 * cs1 <= cand_elems);

        // L24/28/32/36 (cand_mode=2, score_stride=16,384): all B=16 (even B=64!) fit in 1 launch!
        let (ss2, _, t2_b16) =
            decode_indexer_row_tile_plan(16, 1_048_576, 131_072, 2, score_elems, cand_elems);
        assert_eq!(ss2, 16_384);
        assert_eq!(t2_b16, 16);
        assert!(t2_b16 * ss2 <= score_elems);
    }

    #[test]
    fn gb300_colored_arena_gpu_alignment_and_bounds() {
        use crate::model::{PrefillScratch, ScratchBuffers};
        use ds_cuda::{CudaStream, Gb300Device};

        let _dev = Gb300Device::init().expect("gb300 init");
        let stream = CudaStream::new().expect("stream");

        // Full 1M-context ScratchBuffers with B=6 (> DECODE_INDEXER_ROW_TILE=4).
        let sb = ScratchBuffers::alloc(4, 6, ds41::VOCAB_SIZE).expect("scratch alloc");
        assert_eq!(sb.idx_score_scratch.len(), DECODE_INDEXER_ROW_TILE * GB300_ACTUAL_MAX_CONTEXT_TOKENS);
        assert_eq!(
            sb.cand_block_scores.len(),
            DECODE_INDEXER_ROW_TILE * (GB300_ACTUAL_MAX_CONTEXT_TOKENS / ds41::CANDIDATE_BLOCK_SIZE)
        );
        let sb_ptrs: [usize; 23] = [
            ptr_usize(sb.h_flat.as_ptr()),
            ptr_usize(sb.qr.as_ptr()),
            ptr_usize(sb.q.as_ptr()),
            ptr_usize(sb.kv_cur.as_ptr()),
            ptr_usize(sb.attn_out.as_ptr()),
            ptr_usize(sb.o_lora.as_ptr()),
            ptr_usize(sb.gate_logits.as_ptr()),
            ptr_usize(sb.ffn_gate.as_ptr()),
            ptr_usize(sb.ffn_act.as_ptr()),
            ptr_usize(sb.moe_act.as_ptr()),
            ptr_usize(sb.sub_out_f32.as_ptr()),
            ptr_usize(sb.moe_w2_partial_f32.as_ptr()),
            ptr_usize(sb.logits.as_ptr()),
            ptr_usize(sb.engram_kv_proj.as_ptr()),
            ptr_usize(sb.qr_norm.as_ptr()),
            ptr_usize(sb.comp_kv_f32.as_ptr()),
            ptr_usize(sb.comp_sc_f32.as_ptr()),
            ptr_usize(sb.comp_latent.as_ptr()),
            ptr_usize(sb.idx_k_raw_f32.as_ptr()),
            ptr_usize(sb.idx_q_bf16.as_ptr()),
            ptr_usize(sb.idx_w_f32.as_ptr()),
            ptr_usize(sb.idx_score_scratch.as_ptr()),
            ptr_usize(sb.cand_block_scores.as_ptr()),
        ];
        for p in sb_ptrs {
            assert_ne!(p, 0);
            assert_eq!(p % ARENA_ALIGN_BYTES, 0);
        }

        // PrefillScratch with M=1024 (fits comfortably within free HBM headroom).
        let ps = PrefillScratch::alloc(1024, &stream).expect("prefill scratch alloc");
        let ps_ptrs: [usize; 15] = [
            ptr_usize(ps.engram_kv_proj.as_ptr()),
            ptr_usize(ps.qr.as_ptr()),
            ptr_usize(ps.q.as_ptr()),
            ptr_usize(ps.q_or_shared.as_ptr()),
            ptr_usize(ps.o_lora.as_ptr()),
            ptr_usize(ps.ffn_gate.as_ptr()),
            ptr_usize(ps.comp_kv_f32.as_ptr()),
            ptr_usize(ps.comp_sc_f32.as_ptr()),
            ptr_usize(ps.comp_latent.as_ptr()),
            ptr_usize(ps.idx_k_raw_f32.as_ptr()),
            ptr_usize(ps.idx_q_bf16.as_ptr()),
            ptr_usize(ps.idx_w_f32.as_ptr()),
            ptr_usize(ps.idx_score_scratch.as_ptr()),
            ptr_usize(ps.cand_block_scores.as_ptr()),
            ptr_usize(ps.gate_logits.as_ptr()),
        ];
        for p in ps_ptrs {
            assert_ne!(p, 0);
            assert_eq!(p % ARENA_ALIGN_BYTES, 0);
        }
        stream.sync().expect("sync");
    }
}
