//! Exact DeepSeek-V4.1-Flash Engram n-gram hashing and zero-HBM Grace CPU lookup.
//!
//! Keeps all 189.1 GiB of Engram tables (`layers.1.engram.embed.*`, `layers.14.engram.embed.*`)
//! in Grace `LPDDR5x` (zero `HBM3e` usage). On each prefill/decode step, Grace Neoverse-V2 cores
//! hash token n-grams in an arena buffer, gather 24 x 256 FP8+UE8M0 rows directly from mmap/RAM,
//! and dequantize to BF16 into a coherent NVLink-C2C staging buffer for the GB300 `wkv` GEMM.

use std::collections::{HashMap, HashSet};
use std::fmt::{self, Debug};

use anyhow::{Result, bail};
use ds_arena::BumpArena;
use ds_config::ds41;
use ds_weights::SafetensorsStore;
use half::bf16;
use rayon::prelude::*;
use tokenizers::normalizers::{
    Lowercase, NFD, NFKC, NormalizerWrapper, Replace, Sequence, Strip, StripAccents,
};
use tokenizers::{NormalizedString, Normalizer, Tokenizer};

/// Exact hash multipliers matching `engram.py` (`np.random.default_rng(10007 * layer_id)`)
/// for DeepSeek-V4.1-Flash-1017 (`engram_layer_ids = [1, 14]`, `engram_compressed_vocab_size = 99092`).
pub const ENGRAM_MULTIPLIERS: [[i64; ds41::ENGRAM_MAX_NGRAM_SIZE]; 2] = [
    [76_632_096_046_245, 4_839_876_093_313, 35_959_672_319_349, 73_987_337_458_391],
    [67_716_810_739_261, 51_510_806_800_915, 30_921_347_202_721, 82_619_226_485_591],
];

/// Precomputed 256-entry FP8 E4M3FN -> f32 lookup table.
pub fn fp8_e4m3_to_f32_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for (b, slot) in (0..=255u8).zip(lut.iter_mut()) {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = i32::from((b >> 3) & 0x0F);
        let mant_bits = b & 0x07;
        let mant = f32::from(mant_bits);
        *slot = if exp == 0 {
            // Subnormal: (-1)^s * 2^-6 * (mant / 8)
            sign * (mant / 8.0) * 2.0f32.powi(-6)
        } else if exp == 15 && mant_bits == 7 {
            // NaN in E4M3FN -> treat as 0 for safety
            0.0
        } else {
            // Normal: (-1)^s * 2^(exp - 7) * (1 + mant / 8)
            sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
        };
    }
    lut
}

/// Decode UE8M0 scale byte (`float8_e8m0fnu`) to f32 via IEEE-754 exponent shift.
#[inline]
pub fn ue8m0_to_f32(byte: u8) -> f32 {
    if byte == 0xFF {
        0.0
    } else if byte == 0 {
        f32::from_bits(1u32 << 23) * 0.5 // 2^-127
    } else {
        f32::from_bits(u32::from(byte) << 23)
    }
}

fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) {
        return false;
    }
    let mut i = 5u64;
    while i * i <= n {
        if n.is_multiple_of(i) || n.is_multiple_of(i + 2) {
            return false;
        }
        i += 6;
    }
    true
}

fn find_next_prime(start: u64, seen: &mut HashSet<u64>) -> u64 {
    let mut cand = start + 1;
    while !is_prime(cand) || seen.contains(&cand) {
        cand += 1;
    }
    seen.insert(cand);
    cand
}

/// Prime bucket layout for both Engram layers (1 and 14), 3 n-gram sizes (2,3,4), 8 heads = 24 cols.
#[derive(Debug, Clone)]
pub struct EngramLayout {
    /// `primes[layer_idx][ngram_idx][head]` where `ngram_idx` in `0..3` corresponds to 2/3/4-gram.
    pub primes: [LayerPrimes; 2],
    /// Cumulative bucket offsets `[layer_idx][col]` for `col` in `0..24`.
    pub offsets: [LayerOffsets; 2],
    /// Total padd table rows per Engram layer, i.e. the end offset of that layer's last bucket.
    pub total_rows: [u64; 2],
}

/// `primes[ngram_idx][head]` for one Engram layer (`ngram_idx` `0..3` covers 2/3/4-grams).
type LayerPrimes = [[u64; ds41::ENGRAM_N_HEADS]; ds41::ENGRAM_MAX_NGRAM_SIZE - 1];

/// Cumulative bucket offsets for one Engram layer, `[col]` in `0..24`.
type LayerOffsets = [u64; ds41::ENGRAM_HASH_COLS];

/// Build one Engram layer's 24 prime buckets plus their cumulative row offsets.
///
/// `seen` is shared by both layers, so the 48 primes are pairwise distinct, exactly as
/// `engram.py`'s single `default_rng` draw sequence.
fn build_layer(seen: &mut HashSet<u64>) -> (LayerPrimes, LayerOffsets, u64) {
    let mut primes = [[0u64; ds41::ENGRAM_N_HEADS]; ds41::ENGRAM_MAX_NGRAM_SIZE - 1];
    let mut offsets = [0u64; ds41::ENGRAM_HASH_COLS];
    let mut acc = 0u64;
    let mut col = 0usize;
    let mut cur = u64::try_from(ds41::ENGRAM_VOCAB_SIZE - 1)
        .expect("engram compressed vocab size fits in u64");
    for primes_grp in &mut primes {
        for slot in primes_grp.iter_mut() {
            cur = find_next_prime(cur, seen);
            *slot = cur;
            offsets[col] = acc;
            acc += cur;
            col += 1;
        }
    }
    (primes, offsets, acc)
}

impl EngramLayout {
    /// Build the fixed DeepSeek-V4.1-Flash-1017 prime bucket layout (bit-exact to `engram.py`).
    ///
    /// # Panics
    /// Panics if the checkpoint's compressed vocab size does not fit in `u64`; imppossible for
    /// this model, so the panics is a load-time invariant check rather than a runtime hazard.
    pub fn deepseek_v41() -> Self {
        let mut seen = HashSet::new();
        let (primes_0, offsets_0, total_0) = build_layer(&mut seen);
        let (primes_1, offsets_1, total_1) = build_layer(&mut seen);

        Self {
            primes: [primes_0, primes_1],
            offsets: [offsets_0, offsets_1],
            total_rows: [total_0, total_1],
        }
    }
}

/// Build the exact `tokenizers::normalizers::Sequence` used by `engram.py::build_compressed_token_map`.
fn build_engram_normalizer() -> Sequence {
    let sentinel = "\u{E000}";
    Sequence::new(vec![
        NormalizerWrapper::NFKC(NFKC),
        NormalizerWrapper::NFD(NFD),
        NormalizerWrapper::StripAccents(StripAccents),
        NormalizerWrapper::Lowercase(Lowercase),
        NormalizerWrapper::Replace(
            Replace::new(tokenizers::normalizers::replace::ReplacePattern::Regex(
                r"[ \t\r\n]+".to_string(),
            ), " ")
            .expect("valid whitespace collapse regex"),
        ),
        NormalizerWrapper::Replace(
            Replace::new(tokenizers::normalizers::replace::ReplacePattern::Regex(
                "^ $".to_string(),
            ), sentinel)
            .expect("valid single-space regex"),
        ),
        NormalizerWrapper::StripNormalizer(Strip::new(true, true)),
        NormalizerWrapper::Replace(
            Replace::new(sentinel, " ").expect("valid sentinel restore replace"),
        ),
    ])
}

/// Precomputed 256-entry FP8 E4M3FN -> BF16 bit-pattern lookup table (512 bytes, L1D-pinned).
pub fn fp8_e4m3_to_bf16_bits_lut(f32_lut: &[f32; 256]) -> [u16; 256] {
    let mut lut = [0u16; 256];
    for (src, slot) in f32_lut.iter().zip(lut.iter_mut()) {
        *slot = bf16::from_f32(*src).to_bits();
    }
    lut
}

#[expect(
    clippy::inline_always,
    reason = "must be inlined into the per-row Engram gather that issues 4 hints per row; an \
              outlined call would add the very call latency the hint exists to hide"
)]
#[inline(always)]
fn prefetch_read_l1(ptr: *const u8) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm pldl1keep` is a non-faulting cache prefetch hint: it derefrences nothing,
    // has no architectural effect, and is valid for any address including unmapped ones.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) ptr,
            options(nostack, readonly, preserves_flags)
        );
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = ptr;
    }
}

#[inline(always)]
fn prefetch_engram_row(weight_bytes: &[u8], scale_bytes: &[u8], row_u64: u64) {
    const HEAD_DIM: usize = ds41::ENGRAM_HEAD_DIM; // 256 = 4 x 64B cache lines
    const BLOCKS_PER_ROW: usize = HEAD_DIM / ds41::FP8_BLOCK_SIZE; // 8B
    let Ok(row) = usize::try_from(row_u64) else {
        return;
    };
    let w_off = row.wrapping_mul(HEAD_DIM);
    let s_off = row.wrapping_mul(BLOCKS_PER_ROW);
    if w_off + HEAD_DIM <= weight_bytes.len() && s_off + BLOCKS_PER_ROW <= scale_bytes.len() {
        // SAFETY: `s_off` was bounds-checked against `scale_bytes` just above, so `add` stays
        // inside that slice's allocation and the pointer is only used as a prefetch hint.
        let sp = unsafe { scale_bytes.as_ptr().add(s_off) };
        // SAFETY: same bounds argument for the 256-byte weight row base.
        let wp = unsafe { weight_bytes.as_ptr().add(w_off) };
        prefetch_read_l1(sp);
        prefetch_read_l1(wp);
        // SAFETY: `w_off + HEAD_DIM` bounds `w_off` inside `weight_bytes`, so the +64 cache
        // line stays inside the same allocation; only a prefetch hint reads the pointer.
        prefetch_read_l1(unsafe { wp.add(64) });
        // SAFETY: same argument for the +128 cache line of the 256-byte row.
        prefetch_read_l1(unsafe { wp.add(128) });
        // SAFETY: same argument for the +192 cache line inside the row.
        prefetch_read_l1(unsafe { wp.add(192) });
        // Safetensors need not align the weight tensor to a cache line.
        // The unaligned 256-byte rows occupy a fifth line, including
        // the final byte consumed by the SVE readiness check.
        if !weight_bytes.as_ptr().addr().is_multiple_of(64) {
            prefetch_read_l1(&raw const weight_bytes[w_off + HEAD_DIM - 1]);
        }
    }
}

/// Avoid blocking the submitting core on a cold checkpoint page. This is
/// only a hint: the actual gather always loads the weight and scale normally.
#[cfg(target_arch = "aarch64")]
#[inline]
fn row_ready(weight: &[u8], scale: &[u8], row: u64) -> bool {
    const D: usize = ds41::ENGRAM_HEAD_DIM;
    const S: usize = D / ds41::FP8_BLOCK_SIZE;
    let Ok(row) = usize::try_from(row) else {
        return false;
    };
    let Some(w) = weight.as_chunks::<D>().0.get(row) else {
        return false;
    };
    let Some(s) = scale.as_chunks::<S>().0.get(row) else {
        return false;
    };
    const { assert!(S == 8, "LDNF1D requires exactly eight scale bytes") };
    let ready: u32;
    // SAFETY: Grace supports SVE. Only predicate bit 0 is enabled: the
    // two byte reads touch valid weight endpoints, and the doubleword read
    // covers the 8-byte scale row. No partially loaded value escapes. Save
    // and restore the compiler-reserved first fault register inside the asm.
    unsafe {
        std::arch::asm!(
            "rdffr p2.b",
            "ptrue p0.b, vl1",
            "setffr",
            "ldnf1b {{z0.b}}, p0/z, [{w}]",
            "ldnf1b {{z0.b}}, p0/z, [{we}]",
            "ldnf1d {{z0.d}}, p0/z, [{s}]",
            "rdffrs p1.b, p0/z",
            "wrffr p2.b",
            "cset {ready:w}, ne",
            w = in(reg) w.as_ptr(), we = in(reg) &raw const w[D - 1],
            s = in(reg) s.as_ptr(), ready = lateout(reg) ready,
            out("v0") _, out("p0") _, out("p1") _, out("p2") _,
            options(nostack, readonly)
        );
    }
    ready != 0
}

/// Convert a half-block whose scale keeps all nonzero FP8 values normal in BF16.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
fn dequant_normal16(src: &[u8; 16], dst: &mut [bf16; 16], scale: u8) {
    use std::arch::aarch64::{
        uint8x16x2_t, vaddq_u8, vandq_u8, vbicq_u8, vceqq_u8, vdupq_n_u8, vld1q_s8, vld1q_u8,
        vorrq_u8, vqtbx1q_u8, vreinterpretq_u8_s8, vshlq_n_u8, vshrq_n_u8, vst2q_u8,
    };
    // Normal E4M3 maps to BF16 magnitude bits (scale - 7) * 128
    // + 16 * (8 * exponent + mantissa). Normalize the seven nonzero
    // subnormals (m * 2^-9) via TBX; indices >= 16 pass through.
    // Code 127 marks zero magnitude for both zeros and both NaN codes.
    const NORMALIZED: [i8; 16] = [127, -16, -8, -4, 0, 2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15];
    // SAFETY: the table contains exactly 16 initialized bytes.
    let table = unsafe { vld1q_s8(NORMALIZED.as_ptr()) };
    // SAFETY: src is an initialized 16-byte array.
    let raw = unsafe { vld1q_u8(src.as_ptr()) };
    let mag = vandq_u8(raw, vdupq_n_u8(127));
    // Zero keeps its sign; both NaN codes map to +0, as in the scalar LUT.
    let nan = vceqq_u8(mag, vdupq_n_u8(127));
    let sign = vbicq_u8(vandq_u8(raw, vdupq_n_u8(128)), nan);
    let normalized = vqtbx1q_u8(mag, vreinterpretq_u8_s8(table), mag);
    let zero = vceqq_u8(normalized, vdupq_n_u8(127));

    // Work on 16 lanes at once. Move one high-byte unit (+16 codes)
    // into the low part so even the smallest subnormal is nonnegative.
    // Include the odd exponent bit here so the carry is simply biased >> 4.
    let bias = scale - 9;
    let biased = vaddq_u8(normalized, vdupq_n_u8(16 + 8 * (bias & 1)));
    let low = vbicq_u8(vshlq_n_u8::<4>(biased), zero);
    let high = vaddq_u8(vshrq_n_u8::<4>(biased), vdupq_n_u8(bias >> 1));
    let high = vorrq_u8(vbicq_u8(high, zero), sign);
    // SAFETY: dst owns exactly 32 writable bytes. ST2 interleaves the
    // low/high bytes as little-endian BF16 (transparent over u16) on Grace.
    unsafe { vst2q_u8(dst.as_mut_ptr().cast(), uint8x16x2_t(low, high)) };
}

/// Bit-exact FP8 E4M3FN + UE8M0 -> BF16 dequantization for one 32-element block.
///
/// For `s_byte in 10..=245`, multiplying any nonzero FP8 E4M3FN value (exponent in [-9, +8],
/// 3-bit mantissa) by `2^(s_byte - 127)` produces a normal BF16 value with zero mantissa rounding,
/// so adding `(s_byte - 127) << 7` to nonzero BF16 bit patterns is 100% bit-exact to
/// `bf16::from_f32(fp8_lut[w] * ue8m0_to_f32(s_byte))`.
#[expect(
    clippy::inline_always,
    reason = "bit-exact 32-element inner block of the per-row dequant, called 8x per row from \
              the Grace gather loop; outlining it costs call latency on the Engram hot path"
)]
#[inline(always)]
fn dequant_block32(
    w_blk: &[u8],
    s_byte: u8,
    dst_blk: &mut [bf16],
    f32_lut: &[f32; 256],
    bf16_lut: &[u16; 256],
) {
    debug_assert_eq!(w_blk.len(), 32, "dequant_block32 consumes exactly one 32-element block");
    debug_assert_eq!(dst_blk.len(), 32, "dequant_block32 writes exactly one 32-element block");

    if (10..=245).contains(&s_byte) {
        #[cfg(target_arch = "aarch64")]
        {
            let _ = bf16_lut; // Only the scalar path needs a table of BF16 values.
            let (input, _) = w_blk.as_chunks::<16>();
            let (output, _) = dst_blk.as_chunks_mut::<16>();
            for (src, dst) in input.iter().zip(output) {
                // SAFETY: Grace Neoverse-V2 supports NEON.
                unsafe { dequant_normal16(src, dst, s_byte) };
            }
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let exp_delta = ((i16::from(s_byte) - 127) << 7).cast_unsigned();
            for (w, dst) in w_blk.iter().zip(dst_blk.iter_mut()) {
                let bits = bf16_lut[usize::from(*w)];
                *dst = bf16::from_bits(if (bits & 0x7FFF) != 0 {
                    bits.wrapping_add(exp_delta)
                } else {
                    bits
                });
            }
            return;
        }
    }

    dequant_extreme_scale(w_blk, s_byte, dst_blk, f32_lut);
}

/// Out-of-range scales need IEEE underflow, overflow and BF16 rounding.
#[cold]
fn dequant_extreme_scale(w_blk: &[u8], s_byte: u8, dst_blk: &mut [bf16], f32_lut: &[f32; 256]) {
    let scale = ue8m0_to_f32(s_byte);
    for (w, dst) in w_blk.iter().zip(dst_blk.iter_mut()) {
        *dst = bf16::from_f32(f32_lut[usize::from(*w)] * scale);
    }
}

/// Compressed token lookup table + Engram hasher for DeepSeek-V4.1.
pub struct EngramHasher {
    /// Prime bucket layout for both Engram layers (`1` and `14`).
    pub layout: EngramLayout,
    /// `token_id -> compressed_id` map; unlisted ids fall back to `pad_compressed_id`.
    pub token_map: Vec<i64>,
    /// Number of distinct compressed ids built from the checkpoint tokenizer.
    pub compressed_vocab_size: usize,
    /// Compressed id of the pad token, used to pad n-gram history.
    pub pad_compressed_id: i64,
    /// 256-entry FP8 E4M3FN -> f32 lookup table.
    pub fp8_lut: [f32; 256],
    /// 256-entry FP8 E4M3FN -> BF16 bit-pattern lookup table (dequant fast path).
    pub fp8_bf16_lut: [u16; 256],
}

impl Debug for EngramHasher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EngramHasher")
            .field("compressed_vocab_size", &self.compressed_vocab_size)
            .field("pad_compressed_id", &self.pad_compressed_id)
            .field("token_map_len", &self.token_map.len())
            .finish_non_exhaustive()
    }
}

impl EngramHasher {
    /// Build the compressed token map straight from the checkpoint's `tokenizer.json`.
    ///
    /// # Panics
    /// Panics if the tokenizer vocab is larger than `u32::MAX` token ids or its compressed
    /// vocab is larger than `i64::MAX` entries; both are load-time invariants of this model.
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Self {
        let vocab_size = tokenizer.get_vocab_size(true);
        let normalizer = build_engram_normalizer();
        let mut key_to_new: HashMap<String, i64> = HashMap::with_capacity(100_000);
        let mut token_map = vec![0i64; vocab_size];

        for (tid, slot) in token_map.iter_mut().enumerate() {
            let tid_u32 = u32::try_from(tid).expect("tokenizer vocab index fits in u32");
            let decoded = tokenizer.decode(&[tid_u32], false).unwrap_or_default();
            let key = if decoded.contains('\u{FFFD}') {
                tokenizer
                    .id_to_token(tid_u32)
                    .unwrap_or_else(|| decoded.clone())
            } else {
                let mut ns = NormalizedString::from(decoded.as_str());
                let norm = if normalizer.normalize(&mut ns).is_ok() {
                    ns.get().to_owned()
                } else {
                    decoded.clone()
                };
                if norm.is_empty() { decoded } else { norm }
            };
            let next_id = i64::try_from(key_to_new.len()).expect("compressed vocab fits in i64");
            let new_id = *key_to_new.entry(key).or_insert(next_id);
            *slot = new_id;
        }

        let compressed_vocab_size = key_to_new.len();
        let pad_compressed_id = token_map
            .get(usize::try_from(ds41::ENGRAM_PAD_TOKEN_ID).expect("pad token id fits in usize"))
            .copied()
            .unwrap_or(0);

        let fp8_lut = fp8_e4m3_to_f32_lut();
        let fp8_bf16_lut = fp8_e4m3_to_bf16_bits_lut(&fp8_lut);

        Self {
            layout: EngramLayout::deepseek_v41(),
            token_map,
            compressed_vocab_size,
            pad_compressed_id,
            fp8_lut,
            fp8_bf16_lut,
        }
    }

    /// Map a checkpoint token id to its compressed Engram id (pad on unlisted ids).
    ///
    /// # Panics
    /// Panics if a `u32` token id does not fit in `usize`; lossless on this 64-bit host.
    #[inline]
    pub fn compress_id(&self, tid: u32) -> i64 {
        self.token_map
            .get(usize::try_from(tid).expect("token id fits in usize"))
            .copied()
            .unwrap_or(self.pad_compressed_id)
    }

    /// The compressed pad token id used to padd short n-gram historeis.
    #[inline]
    pub fn pad_compressed_id(&self) -> i64 {
        self.pad_compressed_id
    }

    /// Compute 24 Engram row indices for a single token given its 3 preceding compressed IDs `[t-3, t-2, t-1]`.
    ///
    /// # Panics
    /// Panics if the token id does not fit in `usize`; lossless on this 64-bit host.
    #[inline]
    pub fn hash_single(&self, layer_idx: usize, history: &[i64; 3], tid: u32, out: &mut [u64; 24]) {
        let mult = &ENGRAM_MULTIPLIERS[layer_idx];
        let primes = &self.layout.primes[layer_idx];
        let offsets = &self.layout.offsets[layer_idx];
        let ring = [self.compress_id(tid), history[2], history[1], history[0]];
        let mut rolling = ring[0].wrapping_mul(mult[0]);
        let mut col = 0usize;
        for ng in 1..ds41::ENGRAM_MAX_NGRAM_SIZE {
            rolling ^= ring[ng].wrapping_mul(mult[ng]);
            let rolling_u = rolling.cast_unsigned();
            for prime in primes[ng - 1] {
                out[col] = (rolling_u % prime) + offsets[col];
                col += 1;
            }
        }
    }

    /// Compute `[tokens.len(), 24]` Engram table row indices for one Engram layer (`layer_idx` 0 or 1)
    /// into an arena-backed `Vec<u64, &BumpArena>` (zero global heap allocation!).
    ///
    /// `history` contains the previous up to `ENGRAM_MAX_NGRAM_SIZE - 1` compressed token IDs
    /// immediately preceding `tokens[0]` (padded with `self.pad_compressed_id`).
    pub fn hash_sequence_in<'a>(
        &self,
        layer_idx: usize,
        history: &[i64; ds41::ENGRAM_MAX_NGRAM_SIZE - 1],
        tokens: &[u32],
        arena: &'a BumpArena,
    ) -> Vec<u64, &'a BumpArena> {
        let n = tokens.len();
        let mut out = arena.new_vec_with_capacity(n * ds41::ENGRAM_HASH_COLS);
        let mult = &ENGRAM_MULTIPLIERS[layer_idx];
        let primes = &self.layout.primes[layer_idx];
        let offsets = &self.layout.offsets[layer_idx];

        let mut ring = [self.pad_compressed_id; ds41::ENGRAM_MAX_NGRAM_SIZE];
        // ring[1] = t-1, ring[2] = t-2, ring[3] = t-3
        ring[1] = history[2];
        ring[2] = history[1];
        ring[3] = history[0];

        for &tid in tokens {
            let cid = self.compress_id(tid);
            ring[0] = cid;

            let mut rolling = ring[0].wrapping_mul(mult[0]);
            let mut col = 0usize;
            for ng in 1..ds41::ENGRAM_MAX_NGRAM_SIZE {
                rolling ^= ring[ng].wrapping_mul(mult[ng]);
                // Python `%` on non-negative int64: `ring[k] >= 0`, `mult[k] > 0`, bounded so product >= 0.
                let rolling_u = rolling.cast_unsigned();
                for prime in primes[ng - 1] {
                    out.push((rolling_u % prime) + offsets[col]);
                    col += 1;
                }
            }

            // Shift lookback history
            ring[3] = ring[2];
            ring[2] = ring[1];
            ring[1] = ring[0];
        }

        out
    }

    #[inline(always)]
    fn dequant_row_fast(
        &self,
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        dst: &mut [bf16],
        row_u64: u64,
    ) {
        const HEAD_DIM: usize = ds41::ENGRAM_HEAD_DIM; // 256
        const BLOCKS_PER_ROW: usize = HEAD_DIM / ds41::FP8_BLOCK_SIZE; // 8
        let Ok(row) = usize::try_from(row_u64) else {
            dst.fill(bf16::ZERO);
            return;
        };
        let w_off = row.wrapping_mul(HEAD_DIM);
        let s_off = row.wrapping_mul(BLOCKS_PER_ROW);
        if w_off + HEAD_DIM > weight_bytes.len() || s_off + BLOCKS_PER_ROW > scale_bytes.len() {
            dst.fill(bf16::ZERO);
            return;
        }
        let w_row = &weight_bytes[w_off..w_off + HEAD_DIM];
        let s_row = &scale_bytes[s_off..s_off + BLOCKS_PER_ROW];
        for (blk, s_blk) in s_row.iter().enumerate() {
            let base = blk * ds41::FP8_BLOCK_SIZE;
            dequant_block32(
                &w_row[base..base + ds41::FP8_BLOCK_SIZE],
                *s_blk,
                &mut dst[base..base + ds41::FP8_BLOCK_SIZE],
                &self.fp8_lut,
                &self.fp8_bf16_lut,
            );
        }
    }

    /// Return the number of complete rows, stopping before a potential fault if requested.
    #[inline]
    fn gather_rows_prefetched<const READY_ONLY: bool>(
        &self,
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        rows: &[u64],
        out_bf16: &mut [bf16],
    ) -> usize {
        const HEAD_DIM: usize = ds41::ENGRAM_HEAD_DIM;
        const PF_DIST: usize = 8;
        for &row in rows.iter().take(PF_DIST) {
            prefetch_engram_row(weight_bytes, scale_bytes, row);
        }
        for (i, &row) in rows.iter().enumerate() {
            #[cfg(target_arch = "aarch64")]
            if READY_ONLY && !row_ready(weight_bytes, scale_bytes, row) {
                return i;
            }
            if let Some(&ahead) = rows.get(i + PF_DIST) {
                prefetch_engram_row(weight_bytes, scale_bytes, ahead);
            }
            let dst = &mut out_bf16[i * HEAD_DIM..(i + 1) * HEAD_DIM];
            self.dequant_row_fast(weight_bytes, scale_bytes, dst, row);
        }
        rows.len()
    }

    /// Parallel Grace-CPU gather + FP8/UE8M0 -> BF16 dequant directly from the mmap'd
    /// `layers.{1,14}.engram.embed.{weight,scale}` tables.
    ///
    /// Uses `AArch64` software prefetching (`prfm pldl1keep`, 8-row lookahead) + bit-exact NEON
    /// integer-exponent BF16 dequantization, and scales dynamically across all 72 Grace
    /// Neoverse-V2 cores for multi-token batches.
    ///
    /// Output shape: `[num_tokens, 24 * 256 = 6144]` BF16 values ready for `engram.wkv`.
    ///
    /// # Errors
    /// Returns an error if `out_bf16` is not exactly `hash_ids.len() * 256` BF16 values long.
    pub fn gather_dequant_bf16(
        &self,
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        hash_ids: &[u64],
        out_bf16: &mut [bf16],
    ) -> Result<()> {
        const HEAD_DIM: usize = ds41::ENGRAM_HEAD_DIM; // 256
        let n_rows = hash_ids.len();
        let expected_out = n_rows * HEAD_DIM;
        if out_bf16.len() != expected_out {
            bail!(
                "engram output buffer mismatch: got {}, expected {}",
                out_bf16.len(),
                expected_out
            );
        }

        // Avoid 72-core rayon wakeup overhead for M < 32 (< 768 rows): with NEON + 8-row prefetch,
        // single-core throughput is ~1.6us/token (~10us at B=6 DSpark verify, ~27us at B=16 prefill),
        // beating rayon by 1.7x-10x. For M >= 32 (>= 768 rows), parallelize across all 72 Grace cores.
        if n_rows < 768 {
            self.gather_rows_prefetched::<false>(weight_bytes, scale_bytes, hash_ids, out_bf16);
        } else {
            let chunk_rows = (n_rows / 144).max(12);
            let chunk_elems = chunk_rows * HEAD_DIM;
            out_bf16
                .par_chunks_mut(chunk_elems)
                .zip(hash_ids.par_chunks(chunk_rows))
                .for_each(|(dst_chunk, row_chunk)| {
                    self.gather_rows_prefetched::<false>(weight_bytes, scale_bytes, row_chunk, dst_chunk);
                });
        }

        Ok(())
    }

    /// Fused parallel Grace-CPU Engram n-gram hashing + prefetched mmap gather + bit-exact NEON
    /// FP8/UE8M0 -> BF16 dequantization for arbitrary batch sizes (`M = 1..1M+`).
    ///
    /// - One token: prefetch and gather inline without waking the worker pool.
    /// - Up to 31 tokens: gather mapped rows inline and parallelize page faults.
    /// - Larger batches: hash and gather in parallel by token, with row lookahead.
    ///
    /// # Errors
    /// Returns an error if `engram_histories.len()` or the BF16 output length disagrees with the
    /// requested token count.
    ///
    /// # Panics
    /// Panics if a 24-column history row is not exactly sized (structurally imppossible: both
    /// sides use `ENGRAM_HASH_COLS`) or if a token id does not fit in `usize`.
    pub fn hash_and_gather_dequant_bf16(
        &self,
        layer_idx: usize,
        token_ids: &[u32],
        engram_histories: &[[i64; 3]],
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        out_bf16: &mut [bf16],
    ) -> Result<()> {
        const COLS: usize = ds41::ENGRAM_HASH_COLS; // 24
        const HEAD_DIM: usize = ds41::ENGRAM_HEAD_DIM; // 256
        const TOK_ELEMS: usize = COLS * HEAD_DIM; // 6144
        let n_tokens = token_ids.len();
        if engram_histories.len() != n_tokens {
            bail!(
                "engram histories length mismatch: got {}, expected {}",
                engram_histories.len(),
                n_tokens
            );
        }
        let expected_out = n_tokens * TOK_ELEMS;
        if out_bf16.len() != expected_out {
            bail!(
                "engram output buffer mismatch: got {}, expected {}",
                out_bf16.len(),
                expected_out
            );
        }
        if n_tokens == 0 {
            return Ok(());
        }

        if n_tokens == 1 {
            let mut h24 = [0u64; COLS];
            self.hash_single(layer_idx, &engram_histories[0], token_ids[0], &mut h24);
            self.gather_rows_prefetched::<false>(weight_bytes, scale_bytes, &h24, out_bf16);
            return Ok(());
        }

        if n_tokens < 32 {
            // Distribute page faults across workers, even for small DSpark verify batches.
            let mut all_hashes = [0u64; 31 * COLS];
            let n_rows = n_tokens * COLS;
            for i in 0..n_tokens {
                let slot: &mut [u64; COLS] = (&mut all_hashes[i * COLS..(i + 1) * COLS])
                    .try_into()
                    .expect("a hash row is exactly ENGRAM_HASH_COLS wide");
                self.hash_single(layer_idx, &engram_histories[i], token_ids[i], slot);
            }
            let hashes = &all_hashes[..n_rows];
            #[cfg(target_arch = "aarch64")]
            let (hashes, out_bf16) = {
                // With mapped pages, a few hundred vectorized rows cost less
                // than waking the full pool. On the first unavailable page,
                // let the workers handle all outstanding rows in parallel.
                let completed = self.gather_rows_prefetched::<true>(
                    weight_bytes, scale_bytes, hashes, out_bf16,
                );
                if completed == n_rows {
                    return Ok(());
                }
                (&hashes[completed..], &mut out_bf16[completed * HEAD_DIM..])
            };
            out_bf16
                .par_chunks_exact_mut(HEAD_DIM)
                .with_min_len(1)
                .enumerate()
                .for_each(|(r_idx, dst_row)| {
                    self.dequant_row_fast(weight_bytes, scale_bytes, dst_row, hashes[r_idx]);
                });
            return Ok(());
        }

        // Large-M prefill (M >= 32, e.g. 64..512..4096): fully fused per-token parallel hashing +
        // 8-row lookahead software prefetch + NEON BF16 dequant across all 72 Grace cores!
        // Aim for at least eight tokens of work (~96 KiB output) per
        // task, but permit 64-way splitting for small prefill chunks and
        // finer load balancing across cores for very large ones.
        let min_toks_per_task = (n_tokens / 288).max((n_tokens / 64).clamp(1, 8));
        out_bf16
            .par_chunks_exact_mut(TOK_ELEMS)
            .with_min_len(min_toks_per_task)
            .enumerate()
            .for_each(|(i, dst_tok)| {
                let mut h24 = [0u64; COLS];
                self.hash_single(layer_idx, &engram_histories[i], token_ids[i], &mut h24);
                self.gather_rows_prefetched::<false>(weight_bytes, scale_bytes, &h24, dst_tok);
            });

        Ok(())
    }
}

/// Zero-copy views of the two Engram tables in Grace `LPDDR5x` / mmap.
pub struct EngramTables<'a> {
    /// `layers.{1,14}.engram.embed.weight` FP8 E4M3FN bytes (`[layer_idx]`).
    pub weight: [&'a [u8]; 2],
    /// `layers.{1,14}.engram.embed.scale` UE8M0 scale bytes (`[layer_idx]`).
    pub scale: [&'a [u8]; 2],
}

impl Debug for EngramTables<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EngramTables")
            .field(
                "weight_bytes",
                &[self.weight[0].len(), self.weight[1].len()],
            )
            .field("scale_bytes", &[self.scale[0].len(), self.scale[1].len()])
            .finish_non_exhaustive()
    }
}

impl<'a> EngramTables<'a> {
    /// Resolve both Engram layers' weight/scale byte views from the safetensors store mmaps.
    ///
    /// # Errors
    /// Returns an error if either layer's `engram.embed.weight`/`scalle` tensor is missing from
    /// the checkpoint shards.
    pub fn from_store(store: &'a SafetensorsStore) -> Result<Self> {
        Ok(Self {
            weight: [
                store.tensor_bytes("layers.1.engram.embed.weight")?,
                store.tensor_bytes("layers.14.engram.embed.weight")?,
            ],
            scale: [
                store.tensor_bytes("layers.1.engram.embed.scale")?,
                store.tensor_bytes("layers.14.engram.embed.scale")?,
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engram_prime_layout_matches_checkpoint_rows() {
        let layout = EngramLayout::deepseek_v41();
        // Verify exact row counts match DeepSeek-V4.1-Flash-1017 config.json!
        assert_eq!(
            usize::try_from(layout.total_rows[0]).expect("layer 0 rows fit usize"),
            ds41::ENGRAM_NUM_EMBEDDINGS[0]
        );
        assert_eq!(
            usize::try_from(layout.total_rows[1]).expect("layer 1 rows fit usize"),
            ds41::ENGRAM_NUM_EMBEDDINGS[1]
        );
    }

    #[test]
    fn engram_real_tokenizer_and_gather_from_mmap() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        if !dir.join("tokenizer.json").exists() {
            return;
        }
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).expect("load tokenizer");
        let hasher = EngramHasher::from_tokenizer(&tok);
        assert_eq!(
            hasher.compressed_vocab_size,
            ds41::ENGRAM_COMPRESSED_VOCAB_SIZE,
            "Rust Engram compressed_vocab_size must match engram.py (99092)"
        );
        // Exact token_id -> compressed_id parity against inference/engram.py:build_compressed_token_map
        for &(tid, want) in &[
            (0u32, 0i64),
            (1, 1),
            (2, 2),
            (22_665, 17_919),
            (7_857, 6_502),
            (319, 270),
            (12_381, 10_048),
            (46_144, 35_744),
        ] {
            assert_eq!(
                hasher.compress_id(tid),
                want,
                "compressed id for tid={tid} must match engram.py"
            );
        }
        let mut arena = BumpArena::new(1024 * 1024);
        let ids = hasher.hash_sequence_in(0, &[hasher.pad_compressed_id; 3], &[0, 100, 200, 300], &arena);
        assert_eq!(ids.len(), 4 * ds41::ENGRAM_HASH_COLS);
        for &r in &ids {
            assert!(
                usize::try_from(r).expect("row index fits usize") < ds41::ENGRAM_NUM_EMBEDDINGS[0],
                "hashed row {r} is inside the layer 0 table"
            );
        }

        // Gather real bytes from the 189 GiB mmap'd safetensors table with zero HBM!
        let store = SafetensorsStore::open(&dir, ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER)
            .expect("open store");
        let tables = EngramTables::from_store(&store).expect("engram tables");
        let mut out = vec![bf16::ZERO; 4 * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
        hasher
            .gather_dequant_bf16(tables.weight[0], tables.scale[0], &ids, &mut out)
            .expect("gather engram");
        assert!(out.iter().any(|v| v.to_f32() != 0.0));
        drop(ids);
        arena.reset();
    }

    #[test]
    fn small_batch_gather_handles_inline_prefix_and_missing_rows() {
        // With token and history zero, the hashes equal the offsets. A short
        // scale slice forces the early exit mid-token, followed by valid rows
        // that must keep their original output offsets in the parallel tail.
        let fp8_lut = fp8_e4m3_to_f32_lut();
        let mut layout = EngramLayout::deepseek_v41();
        for (i, offset) in layout.offsets[0].iter_mut().enumerate() {
            *offset = [0, 1, 2][i % 3];
        }
        let hasher = EngramHasher {
            layout,
            token_map: vec![0],
            compressed_vocab_size: 1,
            pad_compressed_id: 0,
            fp8_bf16_lut: fp8_e4m3_to_bf16_bits_lut(&fp8_lut),
            fp8_lut,
        };
        let weights = [0x38; 3 * 256]; // E4M3 +1
        let mut scales = [127; 23]; // one byte short of the third row
        scales[8..16].fill(128);
        let mut out = vec![bf16::NAN; 2 * 24 * 256];
        hasher
            .hash_and_gather_dequant_bf16(0, &[0; 2], &[[0; 3]; 2], &weights, &scales, &mut out)
            .expect("valid gather shape");
        for (i, row) in out.as_chunks::<256>().0.iter().enumerate() {
            let expected = [bf16::ONE, bf16::from_f32(2.0), bf16::ZERO][i % 3];
            assert!(row.iter().all(|v| v.to_bits() == expected.to_bits()), "row {i}");
        }
    }

    #[test]
    fn neon_dequant_block32_is_bit_exact_for_all_65536_fp8_ue8m0_pairs() {
        let f32_lut = fp8_e4m3_to_f32_lut();
        let bf16_lut = fp8_e4m3_to_bf16_bits_lut(&f32_lut);
        let mut w_blk = [0u8; 32];
        let mut dst_blk = [bf16::ZERO; 32];

        for s_byte in 0u8..=255u8 {
            let scale = ue8m0_to_f32(s_byte);
            for chunck in 0..8usize {
                for (i, slot) in w_blk.iter_mut().enumerate() {
                    *slot = u8::try_from(chunck * 32 + i)
                        .expect("block byte offset stays inside one 256-byte block row");
                }
                dequant_block32(&w_blk, s_byte, &mut dst_blk, &f32_lut, &bf16_lut);
                for (i, &dst) in dst_blk.iter().enumerate() {
                    let w = w_blk[i];
                    let expected = bf16::from_f32(f32_lut[usize::from(w)] * scale);
                    assert_eq!(
                        dst.to_bits(),
                        expected.to_bits(),
                        "mismatch for w={w:#04x}, s={s_byte:#04x}: got {:#06x}, expected {:#06x}",
                        dst.to_bits(),
                        expected.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn fused_parallel_hash_and_gather_matches_reference_across_batch_sizes() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        if !dir.join("tokenizer.json").exists() {
            return;
        }
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).expect("load tokenizer");
        let hasher = EngramHasher::from_tokenizer(&tok);
        let store = SafetensorsStore::open(&dir, ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER)
            .expect("open store");
        let tables = EngramTables::from_store(&store).expect("engram tables");

        for &m in &[1usize, 2, 6, 16, 32, 64, 128, 256, 512] {
            let tokens: Vec<u32> = (0..m)
                .map(|i| u32::try_from((i * 7919 + 42) % 100_000).expect("test token id fits u32"))
                .collect();
            let mut hists = Vec::with_capacity(m);
            let mut cur = [hasher.pad_compressed_id(); 3];
            for &t in &tokens {
                hists.push(cur);
                cur = [cur[1], cur[2], hasher.compress_id(t)];
            }

            // Reference: serial hash_single + scalar FP32 dequant
            let mut ref_hashes = vec![0u64; m * ds41::ENGRAM_HASH_COLS];
            for i in 0..m {
                let h24: &mut [u64; 24] = (&mut ref_hashes[i * 24..(i + 1) * 24])
                    .try_into()
                    .unwrap();
                hasher.hash_single(0, &hists[i], tokens[i], h24);
            }
            let mut ref_out = vec![bf16::ZERO; m * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
            for (dst, &row_u64) in ref_out
                .as_chunks_mut::<{ ds41::ENGRAM_HEAD_DIM }>().0.iter_mut()
                .zip(ref_hashes.iter())
            {
                let row = usize::try_from(row_u64).expect("engram row index fits usize");
                let w_row = &tables.weight[0][row * 256..(row + 1) * 256];
                let s_row = &tables.scale[0][row * 8..(row + 1) * 8];
                for (blk, &s_byte) in s_row.iter().enumerate() {
                    let sc = ue8m0_to_f32(s_byte);
                    let w_src = &w_row[blk * 32..blk * 32 + 32];
                    let dst_blk = &mut dst[blk * 32..blk * 32 + 32];
                    for (slot, &w) in dst_blk.iter_mut().zip(w_src.iter()) {
                        *slot = bf16::from_f32(hasher.fp8_lut[usize::from(w)] * sc);
                    }
                }
            }

            let mut fast_out = vec![bf16::ZERO; ref_out.len()];
            hasher
                .hash_and_gather_dequant_bf16(
                    0,
                    &tokens,
                    &hists,
                    tables.weight[0],
                    tables.scale[0],
                    &mut fast_out,
                )
                .expect("fused hash+gather");
            assert_eq!(
                fast_out.len(),
                ref_out.len(),
                "length mismatch for M={m}"
            );
            for idx in 0..ref_out.len() {
                assert_eq!(
                    fast_out[idx].to_bits(),
                    ref_out[idx].to_bits(),
                    "bit mismatch at M={m}, idx={idx}"
                );
            }
        }
    }
}
