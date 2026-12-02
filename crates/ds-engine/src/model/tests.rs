
    use super::*;

    use crate::nums::{count_i32, token_u32};

    #[test]
    fn sample_batch_logits_keeps_per_request_temperature_and_top_p() {
        // 3 sequences in one batch sharing identical logits where token 2 is highest (1.0)
        // and tokens 0, 1, 3 are close behind (0.95).
        // Seq 0: greedy (temp=0.0) -> must ALWAYS pick token 2 even with stochastic batchmates.
        // Seq 1: narrow nucleus (temp=1.0, top_p=0.01) -> must ALWAYS pick token 2.
        // Seq 2: full stochastic (temp=1.0, top_p=1.0) -> must sample non-argmax tokens across draws.
        let vocab = 4usize;
        let row = [0.95f32, 0.95, 1.0, 0.95];
        let mut logits = Vec::with_capacity(3 * vocab);
        for _ in 0..3 {
            logits.extend_from_slice(&row);
        }
        let temps = [0.0f32, 1.0, 1.0];
        let top_ps = [1.0f32, 0.01, 1.0];

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut seq2_saw_non_argmax = false;
        for _ in 0..64 {
            let toks = sample_batch_logits(&logits, vocab, &temps, &top_ps, &mut rng).unwrap();
            assert_eq!(toks[0], 2, "greedy sequence must not inherit batchmate temperature");
            assert_eq!(toks[1], 2, "top_p=0.01 must stay on highest-probability token");
            if toks[2] != 2 {
                seq2_saw_non_argmax = true;
            }
        }
        assert!(
            seq2_saw_non_argmax,
            "stochastic sequence with temp=1.0, top_p=1.0 should sample beyond argmax"
        );
    }

    #[test]
    fn sample_top_p_honors_small_and_full_nucleus_boundaries() {
        // 1. With 256 equal logits (p = 1/256 ≈ 0.0039), top_p = 0.001 must keep only 1 token.
        let equal_256 = vec![0.0f32; 256];
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        for _ in 0..64 {
            let tok = sample_top_p(&equal_256, 1.0, 0.001, &mut rng).unwrap();
            assert_eq!(tok, 0, "top_p=0.001 over 256 equal logits must keep only token 0");
        }

        // 2. With 512 equal logits, top_p = 1.0 must sample across the full distribution (>= 256 included).
        let equal_512 = vec![0.0f32; 512];
        let mut saw_upper_half = false;
        let mut saw_lower_half = false;
        for _ in 0..128 {
            let tok = sample_top_p(&equal_512, 1.0, 1.0, &mut rng).unwrap();
            if tok >= 256 {
                saw_upper_half = true;
            } else {
                saw_lower_half = true;
            }
        }
        assert!(
            saw_lower_half && saw_upper_half,
            "top_p=1.0 over 512 equal logits must not truncate at 256 candidates"
        );
    }

    #[test]
    fn sample_batch_logits_rejects_all_non_finite_rows() {
        let mut rng = 0x1234u64;
        let all_nan = [f32::NAN; 4];
        assert!(sample_batch_logits(&all_nan, 4, &[0.0], &[1.0], &mut rng).is_err());
        assert!(sample_batch_logits(&all_nan, 4, &[1.0], &[0.9], &mut rng).is_err());
        let all_neg_inf = [f32::NEG_INFINITY; 4];
        assert!(sample_batch_logits(&all_neg_inf, 4, &[0.0], &[1.0], &mut rng).is_err());
        assert!(sample_batch_logits(&all_neg_inf, 4, &[1.0], &[1.0], &mut rng).is_err());
    }

    #[test]
    fn seq_slot_reuse_write_before_read_invariants_hold_from_pos_zero() {
        // Mirrors the exact index formulas in ds_norm_rope.cu across two back-to-back sequences
        // reusing the same seq_slot (no buffer zeroing between sequences):
        // - window_kv: writes pos % 128, reads (pos - t) % 128 for t <= pos
        // - comp_kv_state (ratio=2): writes pos & 1; at odd pos reads slot 0
        // - compress_kv/index_k: writes pos / ratio when (pos + 1) % ratio == 0,
        //   reads 0..min((pos + 1) / ratio, max_comp_len)
        const WIN: usize = ds41::SLIDING_WINDOW;
        const MAX_COMP: usize = 4096;

        // Generation tags written by sequence 1 (tag=1) then reused by sequence 2 (tag=2).
        let mut win_tag = [0u8; WIN];
        let mut comp_state_tag = [0u8; 2];
        let mut comp_kv_r2_tag = vec![0u8; MAX_COMP];
        let mut comp_kv_r1_tag = vec![0u8; MAX_COMP];

        for (seq_tag, seq_len) in [(1u8, 300usize), (2u8, 260usize)] {
            for pos in 0..seq_len {
                // 1. Sliding window write-then-read
                win_tag[pos % WIN] = seq_tag;
                for t in 0..WIN {
                    if t <= pos {
                        let ring_slot = (pos - t) % WIN;
                        assert_eq!(
                            win_tag[ring_slot], seq_tag,
                            "stale window_kv read at seq={seq_tag} pos={pos} t={t}"
                        );
                    }
                }

                // 2. Compressor ratio=2 pair state + compressed KV write-then-read
                let pair_slot = pos & 1;
                comp_state_tag[pair_slot] = seq_tag;
                if pair_slot == 1 {
                    assert_eq!(
                        comp_state_tag[0], seq_tag,
                        "stale comp_kv_state[0] read at seq={seq_tag} pos={pos}"
                    );
                }
                if (pos + 1) % 2 == 0 {
                    let comp_slot = pos / 2;
                    if comp_slot < MAX_COMP {
                        comp_kv_r2_tag[comp_slot] = seq_tag;
                    }
                }
                let comp_len_r2 = pos.div_ceil(2).min(MAX_COMP);
                for (c, tag) in comp_kv_r2_tag.iter().enumerate().take(comp_len_r2) {
                    assert_eq!(
                        *tag, seq_tag,
                        "stale compress_kv(ratio=2) read at seq={seq_tag} pos={pos} c={c}"
                    );
                }

                // 3. Compressor ratio=1 compressed KV write-then-read
                if pos < MAX_COMP {
                    comp_kv_r1_tag[pos] = seq_tag;
                }
                let comp_len_r1 = (pos + 1).min(MAX_COMP);
                for (c, tag) in comp_kv_r1_tag.iter().enumerate().take(comp_len_r1) {
                    assert_eq!(
                        *tag, seq_tag,
                        "stale compress_kv(ratio=1) read at seq={seq_tag} pos={pos} c={c}"
                    );
                }
            }
        }
    }

    #[test]
    fn runner_bounds_reject_invalid_n_tokens_seq_slot_and_pos_before_cuda() {
        // Boundary: n_tokens == 64 allowed when max_batch == 64; 0 and 65 rejected.
        let tids64 = vec![1u32; MAX_RUNNER_TOKENS];
        let pos64 = vec![0i32; MAX_RUNNER_TOKENS];
        let slots64: Vec<i32> = (0..count_i32(MAX_RUNNER_TOKENS)).collect();
        let hist64 = vec![[2i64; 3]; MAX_RUNNER_TOKENS];
        let temps64 = vec![0.0f32; MAX_RUNNER_TOKENS];
        let top_ps64 = vec![1.0f32; MAX_RUNNER_TOKENS];
        validate_forward_real_step_inputs(
            &tids64,
            &pos64,
            &slots64,
            &hist64,
            &temps64,
            &top_ps64,
            MAX_RUNNER_TOKENS,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .expect("n_tokens=64 with max_batch=64 must pass");
        validate_forward_step_inputs(
            &tids64,
            &pos64,
            MAX_RUNNER_TOKENS,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .expect("forward_step n_tokens=64 must pass");

        // n_tokens == 0 rejected
        assert!(
            validate_forward_real_step_inputs(
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                8,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );
        assert!(validate_forward_step_inputs(&[], &[], 8, GB300_ACTUAL_MAX_CONTEXT_TOKENS).is_err());

        // n_tokens == 65 rejected even if max_batch >= 65
        let tids65 = vec![1u32; MAX_RUNNER_TOKENS + 1];
        let pos65 = vec![0i32; MAX_RUNNER_TOKENS + 1];
        let slots65: Vec<i32> = (0..=count_i32(MAX_RUNNER_TOKENS)).collect();
        let hist65 = vec![[2i64; 3]; MAX_RUNNER_TOKENS + 1];
        let temps65 = vec![0.0f32; MAX_RUNNER_TOKENS + 1];
        let top_ps65 = vec![1.0f32; MAX_RUNNER_TOKENS + 1];
        let err65 = validate_forward_real_step_inputs(
            &tids65,
            &pos65,
            &slots65,
            &hist65,
            &temps65,
            &top_ps65,
            128,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .unwrap_err();
        assert!(err65.to_string().contains("64"));
        assert!(
            validate_forward_step_inputs(&tids65, &pos65, 128, GB300_ACTUAL_MAX_CONTEXT_TOKENS)
                .is_err()
        );

        // n_tokens > max_batch rejected
        assert!(
            validate_forward_real_step_inputs(
                &[1, 2, 3],
                &[0, 0, 0],
                &[0, 1, 0],
                &[[2; 3]; 3],
                &[0.0; 3],
                &[1.0; 3],
                2,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );

        // seq_slot < 0 or seq_slot >= max_batch rejected
        assert!(
            validate_forward_real_step_inputs(
                &[1],
                &[0],
                &[-1],
                &[[2; 3]],
                &[0.0],
                &[1.0],
                4,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );
        assert!(
            validate_forward_real_step_inputs(
                &[1],
                &[0],
                &[4],
                &[[2; 3]],
                &[0.0],
                &[1.0],
                4,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );


    }

    #[test]
    fn runner_bounds_reject_invalid_pos_before_cuda() {
        // Forward rows must carry a position inside the native context, checked before any CUDA call.
        // pos boundaries: 1_048_575 ok, 1_048_576 and -1 rejected
        validate_forward_real_step_inputs(
            &[1],
            &[count_i32(GB300_ACTUAL_MAX_CONTEXT_TOKENS - 1)],
            &[0],
            &[[2; 3]],
            &[0.0],
            &[1.0],
            4,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .expect("pos=1_048_575 must pass");
        assert!(
            validate_forward_real_step_inputs(
                &[1],
                &[count_i32(GB300_ACTUAL_MAX_CONTEXT_TOKENS)],
                &[0],
                &[[2; 3]],
                &[0.0],
                &[1.0],
                4,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );
        assert!(
            validate_forward_real_step_inputs(
                &[1],
                &[-1],
                &[0],
                &[[2; 3]],
                &[0.0],
                &[1.0],
                4,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err()
        );

        // token_id >= VOCAB_SIZE (including u32::MAX sentinel) rejected before CUDA
        for bad_tok in [token_u32(ds41::VOCAB_SIZE), u32::MAX] {
            assert!(
                validate_forward_step_inputs(
                    &[bad_tok],
                    &[0],
                    4,
                    GB300_ACTUAL_MAX_CONTEXT_TOKENS,
                )
                .is_err()
            );
            assert!(
                validate_forward_real_step_inputs(
                    &[bad_tok],
                    &[0],
                    &[0],
                    &[[2; 3]],
                    &[0.0],
                    &[1.0],
                    4,
                    GB300_ACTUAL_MAX_CONTEXT_TOKENS,
                )
                .is_err()
            );
        }
    }


    #[test]
    fn prefill_dspark_seed_window_skips_early_chunks_and_covers_tail_ring() {
        // Short prompt (<= 257 tokens): every chunk must seed DSpark.
        assert!(prefill_chunk_needs_dspark_seed(0, 16, 64, None));
        assert!(prefill_chunk_needs_dspark_seed(0, 16, 256, Some(255)));

        // Long 16,000-token prompt with default snapshot target = plen - 1 = 15,999:
        // tail ring covers [15,743 .. 16,000).
        let plen = 16_000;
        let target = Some(plen - 1);
        assert!(!prefill_chunk_needs_dspark_seed(0, 16, plen, target));
        assert!(!prefill_chunk_needs_dspark_seed(8_000, 16, plen, target));
        assert!(!prefill_chunk_needs_dspark_seed(15_712, 16, plen, target)); // ends 15_728 <= 15_743
        assert!(prefill_chunk_needs_dspark_seed(15_728, 16, plen, target)); // ends 15_744 > 15_743 (includes 15_743!)
        assert!(prefill_chunk_needs_dspark_seed(15_984, 16, plen, target)); // final chunk

        // Explicit earlier shared-prefix snapshot target at 4,096:
        // seeds [3,840 .. 4,096) in addition to final tail [15,743 .. 16,000).
        assert!(!prefill_chunk_needs_dspark_seed(3_824, 16, plen, Some(4_096)));
        assert!(prefill_chunk_needs_dspark_seed(3_840, 16, plen, Some(4_096)));
        assert!(prefill_chunk_needs_dspark_seed(4_080, 16, plen, Some(4_096)));
        assert!(!prefill_chunk_needs_dspark_seed(4_096, 16, plen, Some(4_096)));

        // WindowBlock capture predicate: skips unseeded early blocks, enables seeded tail blocks.
        assert!(!prefill_block_has_dspark_seed(128, plen, target, 0, false));
        assert!(!prefill_block_has_dspark_seed(15_744, plen, target, 0, false)); // starts 15_616 < 15_743
        assert!(prefill_block_has_dspark_seed(15_872, plen, target, 0, false)); // starts 15_744 >= 15_743
        // Unsynced partial cache hit spanning a block boundary must not capture stale mtp_window_kv.
        assert!(!prefill_block_has_dspark_seed(256, 300, Some(299), 150, false));
        assert!(prefill_block_has_dspark_seed(256, 300, Some(299), 150, true));
    }

    #[test]
    fn prefill_window_block_and_dspark_seed_planning() {
        // Full 512-token chunk starting at 0 captures blocks 0, 1, 2, 3 when prompt_len > 512.
        assert_eq!(
            prefill_completed_window_blocks(0, 0, 512, 1000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
            vec![0, 1, 2, 3]
        );
        // When end_pos == prompt_len (512), block 3 ends AT prompt_len so only 0, 1, 2 are captured
        // (matching `new_pos < plen` in capture_prefill_window_block).
        assert_eq!(
            prefill_completed_window_blocks(0, 0, 512, 512, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
            vec![0, 1, 2]
        );
        // Partial-prefix restore at even pos 15642 (existing_blocks = 122), chunk k = 256 -> [15642..15898).
        // Block 122 covers [15616..15744) (starts only 26 tokens before start_pos <= 128!) and 123 covers [15744..15872).
        assert_eq!(
            prefill_completed_window_blocks(122, 15642, 256, 16000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
            vec![122, 123]
        );
        // Past MAX_PREFIX_WIN_BLOCKS_PER_SNAP (1024 blocks = 131,072 tokens), no more WindowBlocks captured.
        assert_eq!(
            prefill_completed_window_blocks(
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP,
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP * PREFIX_WIN_BLOCK,
                512,
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP * PREFIX_WIN_BLOCK + 8192,
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP
            ),
            Vec::<usize>::new()
        );

        // DSpark seed is skipped in the middle of a 64k prompt past 32k without pending blocks,
        // enabled when capturing blocks, approaching target, or within last WINDOW_RING_CAP=256 tokens.
        assert!(!prefill_needs_dspark_seed(40000, 512, 63189, Some(63188), false, false));
        assert!(prefill_needs_dspark_seed(0, 512, 63189, Some(63188), false, true));
        assert!(prefill_needs_dspark_seed(62464, 512, 63189, Some(63188), false, false));
        assert!(prefill_needs_dspark_seed(15000, 512, 63189, Some(15600), false, false));
        assert!(prefill_needs_dspark_seed(62677, 512, 63189, None, true, false));
    }

    #[test]
    fn prefill_m8192_ring_aliases_and_strip_decomposition_invariants() {
        assert_eq!(PREFILL_MAX_M, 8192);
        assert_eq!(PREFILL_ATTN_STRIP_M, 8192);
        assert_eq!(PREFILL_DSPARK_TAIL_M, 512);
        assert_eq!(EXP_STRIDE, 18_800_640);
        // Rolling ring must hold prior SLIDING_WINDOW (128) + PREFILL_ATTN_STRIP_M (512) with zero
        // wraparound within any strip, and be an exact multiple of 128 (WindowBlock) and 256 (WINDOW_RING_CAP).
        const { assert!(PREFILL_WIN_RING >= ds41::SLIDING_WINDOW + PREFILL_ATTN_STRIP_M) };
        assert_eq!(PREFILL_WIN_RING % PREFIX_WIN_BLOCK, 0);
        assert_eq!(PREFILL_WIN_RING % WINDOW_RING_CAP, 0);
        assert_eq!(MAX_WIN_BOUNCE_SLOTS, 64);
        assert_eq!(MAX_MTP_BOUNCE_SLOTS, 4);

        // Non-overlapping alias checks:
        // 1) h_hc holds moe_a_f16 + moe_act_f16 during routed MoE
        let hc_elems = PREFILL_MAX_M * ds41::HC_MULT * ds41::HIDDEN_SIZE;
        let moe_alias_elems =
            PREFILL_MAX_M * ds41::HIDDEN_SIZE + PREFILL_MAX_M * ds41::NUM_EXPERTS_PER_TOK * ds41::MOE_INTERMEDIATE_SIZE;
        assert!(moe_alias_elems <= hc_elems);
        // 2) cand_blocks (L20..L36) holds dspark_main_hidden (L37..L39)
        let cand_bytes = PREFILL_MAX_M * ds41::CANDIDATE_TOPK_BLOCKS * std::mem::size_of::<i32>();
        let dspark_bytes = PREFILL_DSPARK_TAIL_M * 3 * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>();
        assert!(dspark_bytes <= cand_bytes);
        // 3) cuBLASLt M=8192 activation & swizzled scale factor buffer bounds
        let max_act_fp8 = PREFILL_ATTN_STRIP_M * (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM);
        assert!(max_act_fp8 <= 8192 * 32768);
        let max_act_fp8_aux = PREFILL_ATTN_STRIP_M * ds41::HIDDEN_SIZE;
        assert!(max_act_fp8_aux <= 8192 * 8192);
        let pad_m = PREFILL_ATTN_STRIP_M.div_ceil(128) * 128;
        let wo_a_group_k_blks = (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS) / 32;
        let wo_a_pad_k = wo_a_group_k_blks.div_ceil(4) * 4;
        assert!(ds41::O_GROUPS * pad_m * wo_a_pad_k <= 16 * 1024 * 1024);
        let engram_k_blks = (ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM) / 32;
        let engram_pad_k = engram_k_blks.div_ceil(4) * 4;
        assert!(pad_m * engram_pad_k <= 16 * 1024 * 1024);
        let engram_out_elems = PREFILL_ATTN_STRIP_M * (ds41::HC_MULT + 1) * ds41::HIDDEN_SIZE;
        let q_out_elems = PREFILL_ATTN_STRIP_M * ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
        assert!(engram_out_elems <= q_out_elems);

        // 8192-token chunk captures 64 consecutive 128-token WindowBlocks cleanly, and per-strip
        // rolling capture partitions all 64 blocks with every block captured exactly once!
        let blocks = prefill_completed_window_blocks(0, 0, 8192, 16000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP);
        assert_eq!(blocks, (0..64).collect::<Vec<_>>());
        let mut captured = Vec::new();
        let mut so = 0usize;
        while so < 8192 {
            let sub = prefill_strip_pow2(8192 - so, PREFILL_ATTN_STRIP_M);
            let strip_start = so;
            let strip_end = so + sub;
            for &b_idx in &blocks {
                let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                if b_end > strip_start && b_end <= strip_end {
                    captured.push(b_idx);
                }
            }
            so += sub;
        }
        assert_eq!(captured, blocks);

        // Strip decomposition of arbitrary multiple-of-64 chunks only yields power-of-2 strips <= PREFILL_ATTN_STRIP_M (8192)!
        for &k in &[64usize, 128, 192, 512, 1024, 1408, 1728, 2048, 3456, 3776, 4096, 8192] {
            let mut so = 0usize;
            while so < k {
                let sub = prefill_strip_pow2(k - so, PREFILL_ATTN_STRIP_M);
                assert!(
                    matches!(sub, 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192),
                    "unexpected strip {sub} for k={k}"
                );
                so += sub;
            }
            assert_eq!(so, k);
        }
    }

    #[test]
    fn prefill_indexer_compact_stride_and_batch_planning() {
        let score_cap = 16 * 1_048_576; // 64 MiB existing idx_score_scratch
        let cand_cap = 16 * (1_048_576 / 8); // 8 MiB existing cand_block_scores
        // 8k prompt (~16k tokens): full 512-token strip fits in 1 launch across all modes!
        for &(mode, ratio, max_clen) in &[(0, 2, 524_288), (1, 1, 1_048_576), (2, 1, 1_048_576)] {
            let (ss, cs, b) =
                prefill_indexer_compact_plan(16_000, 512, ratio, max_clen, mode, score_cap, cand_cap);
            assert_eq!(b, 512);
            assert!(b * ss <= score_cap);
            if mode == 1 {
                assert!(b * cs <= cand_cap);
            }
        }
        // 32k prompt (~63.2k tokens): L2/8/14 (512), L20 (256 = exact 2 launches), L24..36 (512)!
        let (ss0, _, b0) = prefill_indexer_compact_plan(63_200, 512, 2, 524_288, 0, score_cap, cand_cap);
        assert_eq!(b0, 512);
        assert!(b0 * ss0 <= score_cap);
        let (ss1, cs1, b1) = prefill_indexer_compact_plan(63_200, 512, 1, 1_048_576, 1, score_cap, cand_cap);
        assert_eq!(b1, 256);
        assert!(b1 * ss1 <= score_cap && b1 * cs1 <= cand_cap);
        let (ss2, _, b2) = prefill_indexer_compact_plan(63_200, 512, 1, 1_048_576, 2, score_cap, cand_cap);
        assert_eq!(b2, 512);
        assert_eq!(ss2, 16_384);
        assert!(b2 * ss2 <= score_cap);
        // Full 1M context (1,048,575): scales cleanly down to 16 on L20, 32 on L2/8/14, 512 on L24..36!
        let (ss_1m, cs_1m, b_1m) =
            prefill_indexer_compact_plan(1_048_575, 512, 1, 1_048_576, 1, score_cap, cand_cap);
        assert_eq!(b_1m, 16);
        assert!(b_1m * ss_1m <= score_cap && b_1m * cs_1m <= cand_cap);
        let (_, _, b_1m_c2) =
            prefill_indexer_compact_plan(1_048_575, 512, 1, 1_048_576, 2, score_cap, cand_cap);
        assert_eq!(b_1m_c2, 512);
    }

    #[test]
    fn everystate_conform_engine_protocol_trace() {
        use std::io::Write as _;
        let trace = [
            r#"{"state":{"slotPhase":{"1":"idle","2":"idle","3":"idle"},"chunksLeft":{"1":0,"2":0,"3":0},"hbmFree":3,"wedged":false,"prefillAsyncInFlight":false,"prefillSlot":0,"prefillLayer":0,"stageBankSeq":0,"bankState":{"0":"free","1":"free"},"bankCompSynced":{"0":true,"1":true},"bankOverwrites":[],"hotSwapRace":false,"engramExpected":0,"engramReady":0}}"#,
            r#"{"state":{"slotPhase":{"1":"prefill_short","2":"idle","3":"idle"},"chunksLeft":{"1":1,"2":0,"3":0},"hbmFree":3,"wedged":false,"prefillAsyncInFlight":false,"prefillSlot":0,"prefillLayer":0,"stageBankSeq":0,"bankState":{"0":"free","1":"free"},"bankCompSynced":{"0":true,"1":true},"bankOverwrites":[],"hotSwapRace":false,"engramExpected":0,"engramReady":0}}"#,
        ];
        let tmp = std::env::temp_dir().join("ds_gb300_engine_conform.jsonl");
        let mut f = std::fs::File::create(&tmp).expect("create trace");
        for line in &trace {
            writeln!(f, "{line}").expect("write trace");
        }
        drop(f);
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let out = std::process::Command::new("everystate")
            .args([
                "conform",
                "-config",
                root.join("specs/Gb300Engine.cfg").to_str().unwrap(),
                "-trace",
                tmp.to_str().unwrap(),
                root.join("specs/Gb300Engine.tla").to_str().unwrap(),
            ])
            .output()
            .expect("run everystate conform");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "Gb300Engine conform failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn fmt_usize_list(items: &[usize]) -> String {
        items.iter().map(ToString::to_string).collect::<Vec<_>>().join(",")
    }

    fn run_everystate_conform(spec_rel: &str, cfg_rel: &str, trace_name: &str, lines: &[String]) {
        use std::io::Write as _;
        let tmp = std::env::temp_dir().join(format!("{}_{trace_name}", std::process::id()));
        let mut f = std::fs::File::create(&tmp).expect("create trace");
        for line in lines {
            writeln!(f, "{line}").expect("write trace");
        }
        drop(f);
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let out = std::process::Command::new("everystate")
            .args([
                "conform",
                "-config",
                root.join(cfg_rel).to_str().expect("utf-8 cfg path"),
                "-trace",
                tmp.to_str().expect("utf-8 trace path"),
                root.join(spec_rel).to_str().expect("utf-8 tla path"),
            ])
            .output()
            .expect("run everystate conform");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "{spec_rel} conform failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn ced_terminal_prefill_receptive_field_guard_and_boundaries() {
        let shape = CedWindowShape::for_model(ds41::NUM_HIDDEN_LAYERS);
        let guard = shape.guard_tokens();
        assert_eq!(guard, 2688, "40-layer guard must be 19 * 128 + 256 = 2,688 tokens");
        for (start, k, plen, shared, fin, want) in [
            (0, 8192, 9200, false, false, false),
            (0, 8192, 15_000, false, false, true),
            (0, 8192, 8192 + guard - 1, false, false, false),
            (0, 8192, 8192 + guard, false, false, true),
            (4096, 4096, 8192 + guard - 1, false, false, false),
            (4096, 4096, 8192 + guard, false, false, true),
            (0, 8192, 32_768, false, true, false),
            (0, 8192, 32_768, true, false, false),
        ] {
            assert_eq!(
                shape.is_encoder_only_chunk(start, k, plen, shared, fin),
                want,
                "start={start} k={k} plen={plen} shared={shared} fin={fin}"
            );
        }
        assert!(
            !CedWindowShape::for_model(21).is_encoder_only_chunk(0, 8192, 32_768, false, false),
            "model with <= 21 layers has no decoder layers to skip"
        );
    }

    #[test]
    fn tail_ring_partial_restore_short_continuation_prevents_ancestor_aliasing() {
        let mut slot_a = SlotRingCoverage::default();
        slot_a.record_dspark_seed(131_744, 132_000);
        let snap_a = slot_a.snapshot_at(132_000, true, WINDOW_RING_CAP);
        assert_eq!(snap_a.win_valid_from, 131_744, "Turn A valid ring floor is 131,744");
        assert!(
            snap_a.tail_ring_covers_window(131_872, 132_000, PREFIX_WIN_BLOCK, WINDOW_RING_CAP),
            "Turn B restore at 131,872 is covered by Turn A tail ring"
        );

        let mut slot_b = SlotRingCoverage::after_restore(
            snap_a, 132_000, 131_872, true, true, PREFIX_WIN_BLOCK, WINDOW_RING_CAP,
        );
        slot_b.record_dspark_seed(131_872, 131_936);
        let snap_b = slot_b.snapshot_at(131_936, true, WINDOW_RING_CAP);
        assert_eq!(snap_b.win_valid_from, 131_744, "Turn B must keep win_valid_from=131,744 (not 131,680)");
        assert!(
            !snap_b.tail_ring_covers_window(131_808, 131_936, PREFIX_WIN_BLOCK, WINDOW_RING_CAP),
            "Turn C at 131,808 MUST be rejected from B's tail ring to avoid A's aliased future KV"
        );
        assert!(
            snap_b.tail_ring_covers_window(131_872, 131_936, PREFIX_WIN_BLOCK, WINDOW_RING_CAP),
            "Turn C' at 131,872 only reads [131,744..131,872) and remains valid"
        );

        let ced_shape = CedWindowShape::for_model(ds41::NUM_HIDDEN_LAYERS);
        let mut slot_ced = SlotRingCoverage::default();
        slot_ced.record_encoder_only_skip(8192, ced_shape);
        assert_eq!(slot_ced.win_valid_from, 8192 + 19 * 128, "CED clean frontier is 10,624");
        let snap_ced_a = slot_ced.snapshot_at(15_000, false, WINDOW_RING_CAP);
        assert_eq!(snap_ced_a.win_valid_from, 14_744, "15k CED snapshot A valid from 14,744");
        let slot_ced_b = SlotRingCoverage::after_restore(
            snap_ced_a, 15_000, 14_872, true, false, PREFIX_WIN_BLOCK, WINDOW_RING_CAP,
        );
        let snap_ced_b = slot_ced_b.snapshot_at(14_936, false, WINDOW_RING_CAP);
        assert!(
            !snap_ced_b.tail_ring_covers_window(14_808, 14_936, PREFIX_WIN_BLOCK, WINDOW_RING_CAP),
            "15k CED Turn C at 14,808 MUST be rejected from B's tail ring"
        );
    }

    #[test]
    fn dspark_mid_prefill_shared_target_gap_prevents_stale_mtp_restore() {
        let mut slot_a = SlotRingCoverage::default();
        slot_a.record_dspark_seed(8192, 8256);
        let snap_8256 = slot_a.snapshot_at(8256, true, WINDOW_RING_CAP);
        assert_eq!(snap_8256.dspark_valid_from, 8192, "MTP ring only seeded from 8,192");
        assert!(
            !snap_8256.dspark_tail_ring_covers_window(8256, 8256, PREFIX_WIN_BLOCK, WINDOW_RING_CAP),
            "restore at 8,256 needs MTP [8128..8256) so dspark_restored MUST be false"
        );
        slot_a.record_dspark_seed(8256, 8320);
        let snap_8320 = slot_a.snapshot_at(8320, true, WINDOW_RING_CAP);
        assert!(
            snap_8320.dspark_tail_ring_covers_window(8320, 8320, PREFIX_WIN_BLOCK, WINDOW_RING_CAP),
            "full 128-token contiguous MTP seed [8192..8320) cleanly restores DSpark at 8,320"
        );
    }

    struct TerminalPrefillTraceState {
        phase: &'static str,
        prompt_len: usize,
        pos: usize,
        encoder_skipped: bool,
        kv_exact: Vec<Vec<usize>>,
        final_logit_exact: bool,
        captured_blocks: usize,
        ring_valid_from: usize,
        advertised_valid_from: usize,
        snap_b_len: usize,
        mtp_seeded: Vec<usize>,
        mtp_valid_from: usize,
        mtp_valid_end: usize,
    }

    impl TerminalPrefillTraceState {
        fn new(num_dec_layers: usize) -> Self {
            Self {
                phase: "init",
                prompt_len: 0,
                pos: 0,
                encoder_skipped: false,
                kv_exact: vec![Vec::new(); num_dec_layers],
                final_logit_exact: false,
                captured_blocks: 0,
                ring_valid_from: 0,
                advertised_valid_from: 0,
                snap_b_len: 0,
                mtp_seeded: Vec::new(),
                mtp_valid_from: 0,
                mtp_valid_end: 0,
            }
        }

        fn to_jsonl(&self, flags: u8) -> String {
            let block_contaminated = (flags & 1) != 0;
            let ring_alias_read = (flags & 2) != 0;
            let mtp_stale_restore = (flags & 4) != 0;
            format!(
                r#"{{"state":{{"phase":"{}","promptLen":{},"hasSharedTarget":false,"pos":{},"encoderSkipped":{},"winKvExact":{{"1":[{}],"2":[{}],"3":[{}]}},"finalLogitExact":{},"capturedBlocks":{},"blockContaminated":{},"ringValidFrom":{},"advertisedValidFrom":{},"snapBLen":{},"ringAliasRead":{},"mtpSeeded":[{}],"mtpValidFrom":{},"mtpValidEnd":{},"mtpStaleRestore":{}}}}}"#,
                self.phase, self.prompt_len, self.pos, self.encoder_skipped,
                fmt_usize_list(&self.kv_exact[0]), fmt_usize_list(&self.kv_exact[1]),
                fmt_usize_list(&self.kv_exact[2]), self.final_logit_exact,
                self.captured_blocks, block_contaminated, self.ring_valid_from,
                self.advertised_valid_from, self.snap_b_len, ring_alias_read,
                fmt_usize_list(&self.mtp_seeded), self.mtp_valid_from,
                self.mtp_valid_end, mtp_stale_restore,
            )
        }

        fn propagate_decoder_chunk(&mut self, start: usize, end: usize, win_width: usize) -> Vec<usize> {
            let mut prev_out: Vec<usize> = (start..end).collect();
            for kv_l in &mut self.kv_exact {
                for &t in &prev_out {
                    if !kv_l.contains(&t) {
                        kv_l.push(t);
                    }
                }
                kv_l.sort_unstable();
                prev_out = (start..end)
                    .filter(|&p| (p.saturating_sub(win_width - 1)..=p).all(|q| kv_l.binary_search(&q).is_ok()))
                    .collect();
            }
            prev_out
        }

        fn mark_mtp_seeded(&mut self, start: usize, end: usize) {
            for t in start..end {
                if !self.mtp_seeded.contains(&t) {
                    self.mtp_seeded.push(t);
                }
            }
            self.mtp_seeded.sort_unstable();
        }
    }

    fn drive_terminal_prefill_production_trace(
        shape: CedWindowShape,
        prompt_len: usize,
        chunks: &[usize],
    ) -> Vec<String> {
        let mut st = TerminalPrefillTraceState::new(shape.num_dec_layers);
        let mut flags = 0u8;
        let mut slot_cov = SlotRingCoverage::default();
        let mut snap_a = SnapRingCoverage { win_valid_from: 0, dspark_valid_from: 0 };
        let mut lines = vec![st.to_jsonl(0)];
        st.phase = "prefilling";
        st.prompt_len = prompt_len;
        lines.push(st.to_jsonl(0));

        for &k in chunks {
            let end_pos = st.pos + k;
            let is_final = end_pos == prompt_len;
            if shape.is_encoder_only_chunk(st.pos, k, prompt_len, false, is_final) {
                st.encoder_skipped = true;
                slot_cov.record_encoder_only_skip(end_pos, shape);
                st.ring_valid_from = slot_cov.win_valid_from;
                st.pos = end_pos;
                lines.push(st.to_jsonl(flags));
                continue;
            }
            let prev_out = st.propagate_decoder_chunk(st.pos, end_pos, shape.win_width);
            if is_final || end_pos + shape.tail_ring_cap >= prompt_len {
                slot_cov.record_dspark_seed(st.pos, end_pos);
                st.mark_mtp_seeded(st.pos, end_pos);
            }
            let new_blks = shape.completed_window_blocks(st.captured_blocks, st.pos, k, prompt_len, 16, st.encoder_skipped);
            for &b_idx in &new_blks {
                let (b_start, b_end) = (b_idx * shape.win_width, (b_idx + 1) * shape.win_width);
                if st.kv_exact.iter().any(|kv_l| (b_start..b_end).any(|q| kv_l.binary_search(&q).is_err())) {
                    flags |= 1;
                }
            }
            st.captured_blocks += new_blks.len();
            st.pos = end_pos;
            st.mtp_valid_from = slot_cov.dspark_valid_from;
            st.mtp_valid_end = slot_cov.dspark_valid_end;
            if is_final {
                st.final_logit_exact = prev_out.contains(&(prompt_len - 1));
                snap_a = slot_cov.snapshot_at(prompt_len, true, shape.tail_ring_cap);
                let rvf = snap_a.effective_win_valid_from(prompt_len, shape.tail_ring_cap);
                st.phase = "saved_a";
                st.ring_valid_from = rvf;
                st.advertised_valid_from = rvf;
                st.mtp_valid_from = snap_a.dspark_valid_from;
            }
            lines.push(st.to_jsonl(flags));
        }

        let b_restore = prompt_len - shape.win_width;
        let b_len = b_restore + (shape.win_width / 2);
        let b_dspark_ok = snap_a.dspark_tail_ring_covers_window(b_restore, prompt_len, shape.win_width, shape.tail_ring_cap);
        if b_dspark_ok && (b_restore - shape.win_width..b_restore).any(|q| st.mtp_seeded.binary_search(&q).is_err()) {
            flags |= 4;
        }
        let mut slot_b = SlotRingCoverage::after_restore(snap_a, prompt_len, b_restore, true, b_dspark_ok, shape.win_width, shape.tail_ring_cap);
        slot_b.record_dspark_seed(b_restore, b_len);
        st.mark_mtp_seeded(b_restore, b_len);
        let snap_b = slot_b.snapshot_at(b_len, true, shape.tail_ring_cap);
        let b_rvf = snap_b.effective_win_valid_from(b_len, shape.tail_ring_cap);
        st.phase = "saved_b";
        st.ring_valid_from = b_rvf;
        st.advertised_valid_from = b_rvf;
        st.snap_b_len = b_len;
        st.mtp_valid_from = snap_b.dspark_valid_from;
        st.mtp_valid_end = b_len;
        lines.push(st.to_jsonl(flags));

        let c_len = b_len - shape.win_width;
        let c_admitted = snap_b.tail_ring_covers_window(c_len, b_len, shape.win_width, shape.tail_ring_cap);
        let c_dspark_ok = c_admitted && snap_b.dspark_tail_ring_covers_window(c_len, b_len, shape.win_width, shape.tail_ring_cap);
        st.phase = "done";
        if c_admitted && c_len.saturating_sub(shape.win_width) < b_rvf {
            flags |= 2;
        }
        if c_dspark_ok && (c_len.saturating_sub(shape.win_width)..c_len).any(|q| st.mtp_seeded.binary_search(&q).is_err()) {
            flags |= 4;
        }
        lines.push(st.to_jsonl(flags));
        lines
    }

    fn drive_mid_peer_mtp_gap_production_trace(shape: CedWindowShape) -> Vec<String> {
        let prompt_len = 12usize;
        let mut st = TerminalPrefillTraceState::new(shape.num_dec_layers);
        let mut slot_cov = SlotRingCoverage::default();
        let mut lines = vec![st.to_jsonl(0)];
        st.phase = "prefilling";
        st.prompt_len = prompt_len;
        lines.push(st.to_jsonl(0));

        // Chunk 0: [0..4) does not skip decoders (4 + 10 > 12) and does NOT seed MTP (4 + 4 < 12).
        assert!(!shape.is_encoder_only_chunk(0, 4, prompt_len, false, false), "chunk 0 must run decoders");
        st.propagate_decoder_chunk(0, 4, shape.win_width);
        let blks = shape.completed_window_blocks(0, 0, 4, prompt_len, 16, false);
        st.captured_blocks += blks.len();
        st.pos = 4;
        lines.push(st.to_jsonl(0));

        // Mid-prefill peer arrives at 5 = 4 + (win_width / 2): only [4..5) is seeded via production
        // `record_dspark_seed(4, 5)` before `snapshot_at(5, true, 4)`. Production
        // `dspark_tail_ring_covers_window(5, 5, 2, 4)` MUST reject restoring the unseeded [3..5) window.
        let mid_end = 4 + (shape.win_width / 2);
        st.propagate_decoder_chunk(4, mid_end, shape.win_width);
        slot_cov.record_dspark_seed(4, mid_end);
        st.mark_mtp_seeded(4, mid_end);
        let snap_mid = slot_cov.snapshot_at(mid_end, true, shape.tail_ring_cap);
        let dspark_ok = snap_mid.dspark_tail_ring_covers_window(mid_end, mid_end, shape.win_width, shape.tail_ring_cap);
        assert!(!dspark_ok, "production dspark_tail_ring_covers_window must reject unseeded MTP gap");
        let stale = dspark_ok && (mid_end - shape.win_width..mid_end).any(|q| st.mtp_seeded.binary_search(&q).is_err());
        st.pos = mid_end;
        st.mtp_valid_from = snap_mid.dspark_valid_from;
        st.mtp_valid_end = mid_end;
        st.phase = "mid_peer_done";
        lines.push(st.to_jsonl(if stale { 4 } else { 0 }));
        lines
    }

    #[test]
    fn everystate_conform_terminal_prefill_trace() {
        let shape = CedWindowShape { num_dec_layers: 3, win_width: 2, tail_ring_cap: 4 };
        let trace_12 = drive_terminal_prefill_production_trace(shape, 12, &[2, 4, 4, 2]);
        run_everystate_conform("specs/TerminalPrefill.tla", "specs/TerminalPrefill.cfg", "ds_terminal_prefill_conform_12.jsonl", &trace_12);
        let trace_8 = drive_terminal_prefill_production_trace(shape, 8, &[4, 4]);
        run_everystate_conform("specs/TerminalPrefill.tla", "specs/TerminalPrefill.cfg", "ds_terminal_prefill_conform_8.jsonl", &trace_8);
        let trace_gap = drive_mid_peer_mtp_gap_production_trace(shape);
        run_everystate_conform("specs/TerminalPrefill.tla", "specs/TerminalPrefill.cfg", "ds_terminal_prefill_conform_mtp_gap.jsonl", &trace_gap);
    }
