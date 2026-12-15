use crate::nums::{count_i32, id_usize, size_f32};

use super::{
    Context, CudaGraphExec, CudaStream, DSPARK_MAX_BATCH_STREAMS, DsparkBatchItem, DsparkState,
    Gb300ModelRunner, Result, WIN_KV_BYTES, WINDOW_RING_CAP, bail, check_cuda, ds41, ensure, ffi,
    next_uniform_f32,
};


/// Per-stream draft tokens (`[u32; 5]`) and raw confidence rates (`[f32; 5]`) returned by `dspark_draft_batch`.
pub(super) type DsparkBatchDraftOutput = (Vec<[u32; 5]>, Vec<[f32; 5]>);

/// Which Markov sampling kernel the recorded DSpark-5 draft graph launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DsparkDraftMath {
    /// Greody argmax over the Markov-augmented draft logits.
    Greedy,
    /// Exact probabilistic sampling from the Markov-augmented draft logits.
    Probabilistic,
}

impl DsparkDraftMath {
    /// Reports whether the draft graph samples instead of taking the argmax.
    #[inline]
    fn samples(self) -> bool {
        matches!(self, Self::Probabilistic)
    }
}

impl DsparkState {
    /// Borrows the recorded greedy draft graph.
    ///
    /// The caller only reaches this after checking `draft_graph.is_some()`.
    #[expect(
        clippy::unwrap_used,
        reason = "callers only reach this after checking `draft_graph.is_some()`"
    )]
    #[inline]
    fn draft_graph_for(&self) -> &CudaGraphExec {
        self.draft_graph.as_ref().unwrap()
    }

    /// Borrows the recorded draft graph for `ks` Markov steps (1, 2, 3, or the 5-step full graph).
    ///
    /// Every caller first checked `draft_prob_graph_*` presence for the same `ks`, so this is the
    /// one place the option is unwrapped instead of four separate match arms.
    #[expect(
        clippy::unwrap_used,
        reason = "callers only reach this after `draft_prob_graph_*_is_some()` for the same `ks`"
    )]
    #[inline]
    fn draft_prob_graph_for(&self, ks: usize) -> &CudaGraphExec {
        match ks {
            1 => self.draft_prob_graph_k1.as_ref().unwrap(),
            2 => self.draft_prob_graph_k2.as_ref().unwrap(),
            3 => self.draft_prob_graph_k3.as_ref().unwrap(),
            _ => self.draft_prob_graph.as_ref().unwrap(),
        }
    }
}

impl Gb300ModelRunner {
    /// Borrows the loaded DSpark-5 state.
    ///
    /// Every caller returns early (or reports a load failure) when `self.dspark` is `None`, so this
    /// is the one place the option is unwrapped instead of 17 separate call sites.
    #[expect(
        clippy::unwrap_used,
        reason = "all callers return early when `self.dspark` is `None`; the accessor is the single documented unwrap"
    )]
    #[inline]
    fn dspark(&self) -> &DsparkState {
        self.dspark.as_ref().unwrap()
    }

    /// Borrows the loaded DSpark-5 state mutably (same contract as `dspark`).
    #[expect(
        clippy::unwrap_used,
        reason = "all callers return early when `self.dspark` is `None`; the accessor is the single documented unwrap"
    )]
    #[inline]
    fn dspark_mut(&mut self) -> &mut DsparkState {
        self.dspark.as_mut().unwrap()
    }

    /// Seed `DSpark` MTP sliding-window KV caches for `n_tokens` accepted backbone positions.
    ///
    /// # Errors
    ///
    /// Returns the CUDA launch/sync error of the seeding graph (or of the capture on first use).
    pub fn dspark_seed_kv(&mut self, seq_slot: i32, start_pos: i32, n_tokens: usize) -> Result<()> {
        if self.dspark.is_none() || n_tokens == 0 {
            return Ok(());
        }
        // Drain any prior async `dspark_seed_kv` launch before overwriting UVA `d_seed_{pos,slots}`.
        self.flush_pending_dspark_seed()?;
        if let Ok(slot_u) = usize::try_from(seq_slot) {
            self.wait_pending_prefix_save_for_slot(slot_u)?;
        }
        {
            let dsp = self.dspark_mut();
            let pos_sl = dsp.d_seed_pos.as_mut_slice();
            let slot_sl = dsp.d_seed_slots.as_mut_slice();
            for i in 0..n_tokens {
                pos_sl[i] = start_pos + count_i32(i);
                slot_sl[i] = seq_slot;
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let has_graph = self.dspark().seed_graphs.contains_key(&n_tokens);
        if has_graph {
            self.dspark().seed_graphs[&n_tokens].launch(&self.stream)?;
            self.dspark_seed_state = super::AsyncDsparkSeedState::InFlight;
        } else {
            self.record_dspark_seed(n_tokens, &self.stream)?;
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| {
                self.record_dspark_seed(n_tokens, st)
            })?;
            self.dspark_mut().seed_graphs.insert(n_tokens, graph);
        }
        Ok(())
    }

    /// Record the complete B=5 DSpark-5 draft graph (3 MTP layers + LM head + `k_steps` Markov steps).
    #[expect(
        clippy::too_many_lines,
        reason = "one CUDA graph capture of the whole B=5 draft: 3 MTP layers, LM head and the Markov steps in launch order"
    )]
    fn record_dspark_draft(&self, math: DsparkDraftMath, k_steps: usize, stream: &CudaStream) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let b = ds41::DSPARK_BLOCK_SIZE; // 5
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let h_b = self.scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();
        let pm_b = self.scratch.next_pre_mix.as_ptr().cast_mut();
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = self.rope_cos_sin_sw.as_ptr();

        check_cuda(
            // SAFETY: `ds_cuda_memcpy_d2d` runs on the step stream over buffers whose
            // residency this runner holds for the whole step, so every pointer and shape is
            // live and no other writer races it.
            unsafe {
                ffi::ds_cuda_memcpy_d2d(
                    pm_a.cast(),
                    self.scratch.d_init_pre.as_ptr().cast(),
                    b * ds41::HC_MULT * 4,
                    s,
                )
            },
            "dspark_init_pre_mix",
        )?;
        if let Some(ref embed) = self.embed_weight {
            check_cuda(
                // SAFETY: `ds_embed_expand_hc_bf16` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_embed_expand_hc_bf16(
                        dsp.d_draft_tids.as_ptr(),
                        embed.as_ptr(),
                        h_a,
                        count_i32(b),
                        d,
                        hc,
                        s,
                    )
                },
                "dspark_embed_expand",
            )?;
        }
        check_cuda(
            // SAFETY: `ds_build_dspark_topk_idxs` runs on the step stream over buffers whose
            // residency this runner holds for the whole step, so every pointer and shape is
            // live and no other writer races it.
            unsafe {
                ffi::ds_build_dspark_topk_idxs(
                    dsp.d_start_pos.as_ptr(),
                    dsp.d_topk_idxs.as_ptr().cast_mut(),
                    count_i32(ds41::SLIDING_WINDOW),
                    count_i32(WINDOW_RING_CAP),
                    count_i32(b),
                    s,
                )
            },
            "dspark_topk_idxs",
        )?;

        // Initial hc_pre + attn_norm + MXFP8 quant for mtp.0 (layers 1 & 2 are cross-layer fused!)
        check_cuda(
            // SAFETY: `ds_hc_pre_rmsnorm_mxfp8_bf16` runs on the step stream over buffers whose
            // residency this runner holds for the whole step, so every pointer and shape is
            // live and no other writer races it.
            unsafe {
                ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                    h_a,
                    pm_a,
                    dsp.layers[0].attn_norm.as_ptr(),
                    self.scratch.h_norm.as_ptr().cast_mut(),
                    count_i32(b),
                    d,
                    hc,
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "dspark_l0_pre_attn_norm",
        )?;

        for (m_lid, layer) in dsp.layers.iter().enumerate() {
            let win_off = m_lid * self.scratch.max_batch * WINDOW_RING_CAP * WIN_KV_BYTES;
            let mega_lid = count_i32(ds41::NUM_HIDDEN_LAYERS + m_lid);

            check_cuda(
                // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16_prequant` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale_swizzled.as_ptr(),
                        self.scratch.qr.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_a_kv.n),
                        count_i32(layer.wq_a_kv.k),
                        s,
                    )
                },
                "dspark_wq_a_kv",
            )?;
            self.ev_fork_attn.record(stream)?;
            self.ev_fork_attn.wait_on(&self.aux_stream)?;
            // SAFETY: `qr` holds `[b, Q_LORA_RANK + HEAD_DIM]` rows, so the `Q_LORA_RANK` offset
            // stays inside the buffer for every draft row.
            let qr_kv_ptr = unsafe { self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK) };
            // SAFETY: `self_kv` is this layer's live `[5, 288]` FP4-E4M3 scratch, written only by the
            // kernel below on the step stream.
            let self_kv_ptr = dsp.self_kv.as_ptr().cast_mut();
            check_cuda(
                // SAFETY: `ds_kv_norm_rope_write_strided_fp4` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_kv_norm_rope_write_strided_fp4(
                        qr_kv_ptr,
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        dsp.d_draft_pos.as_ptr(),
                        self_kv_ptr,
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_self_kv_aux",
            )?;
            self.ev_join_kv.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                        self.scratch.qr.as_ptr(),
                        qr_kv_stride,
                        layer.q_norm.as_ptr(),
                        layer.wq_b.weight.as_ptr(),
                        layer.wq_b.scale_swizzled.as_ptr(),
                        self.scratch.q.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_b.n),
                        count_i32(layer.wq_b.k),
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_q_norm_wq_b",
            )?;

            self.ev_join_kv.wait_on(stream)?;
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;
            // SAFETY: `win_off` walks the `[3, max_batch, 256, 512]` window KVs of the drafted rows,
            // so the offset stays inside this layer's allocation.
            let window_kv_ptr = unsafe { dsp.window_kv.as_ptr().add(win_off) };
            check_cuda(
                // SAFETY: `ds_sparse_mla_attn_rope_dual_qkv_mxfp8` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
                        self.scratch.q.as_ptr(),
                        window_kv_ptr,
                        dsp.self_kv.as_ptr(),
                        dsp.d_draft_slots.as_ptr(),
                        layer.attn_sink.as_ptr(),
                        dsp.d_topk_idxs.as_ptr(),
                        rope_ptr,
                        dsp.d_draft_pos.as_ptr(),
                        count_i32(b),
                        count_i32(ds41::NUM_ATTENTION_HEADS),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        count_i32(ds41::O_GROUPS),
                        count_i32(WINDOW_RING_CAP),
                        0, // comp_kv_seq = dsp.self_kv directly!
                        count_i32(ds41::SLIDING_WINDOW + b),
                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                        s,
                    )
                },
                "dspark_mla",
            )?;
            check_cuda(
                // SAFETY: `ds_hc_mixes_sinkhorn_fused_bf16` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        self.scratch.post_mix.as_ptr().cast_mut(),
                        self.scratch.comb_mix.as_ptr().cast_mut(),
                        mega_lid,
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_hc_attn_aux",
            )?;
            self.ev_join_attn.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `ds_cublaslt_grouped_wo_a_mxfp8_prequant` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        layer.wo_a.weight.as_ptr(),
                        layer.wo_a.scale_swizzled.as_ptr(),
                        self.scratch.o_lora.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::O_GROUPS),
                        count_i32(ds41::O_LORA_RANK),
                        count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                        s,
                    )
                },
                "dspark_wo_a",
            )?;
            check_cuda(
                // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        self.scratch.o_lora.as_ptr(),
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale_swizzled.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wo_b.n),
                        count_i32(layer.wo_b.k),
                        s,
                    )
                },
                "dspark_wo_b",
            )?;
            self.ev_join_attn.wait_on(stream)?;

            // Fused hc_post_attn + hc_pre_ffn_norm (+ write moe_f16 + act_fp8_aux for shared_w13_aux!)
            check_cuda(
                // SAFETY: `ds_hc_post_pre_rmsnorm_5120_bf16` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        self.scratch.sub_out.as_ptr(),
                        std::ptr::null_mut(),
                        h_a,
                        self.scratch.post_mix.as_ptr(),
                        self.scratch.comb_mix.as_ptr(),
                        h_b,
                        pm_b,
                        layer.ffn_norm.as_ptr(),
                        self.scratch.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        0,
                        0,
                        3, // write moe_f16 + act_fp8_aux!
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_hc_post_attn_pre_ffn",
            )?;
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;

            // Shared expert (zero act_quant!) + hc_ffn_mixes on aux_stream || 128-expert top-3 MoE on main stream
            check_cuda(
                // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16_prequant_aux` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale_swizzled.as_ptr(),
                        self.scratch.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w13.n),
                        count_i32(layer.shared_w13.k),
                        self.aux_stream.raw(),
                    )
                },
                "dspark_shared_w13_aux",
            )?;
            check_cuda(
                // SAFETY: `ds_swiglu_stacked_mxfp8_aux` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_swiglu_stacked_mxfp8_aux(
                        self.scratch.ffn_gate.as_ptr(),
                        count_i32(b),
                        count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                        ds41::SWIGLU_LIMIT,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_shared_swiglu_aux",
            )?;
            check_cuda(
                // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16_prequant_aux` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w2.weight.as_ptr(),
                        layer.shared_w2.scale_swizzled.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w2.n),
                        count_i32(layer.shared_w2.k),
                        self.aux_stream.raw(),
                    )
                },
                "dspark_shared_w2_aux",
            )?;
            check_cuda(
                // SAFETY: `ds_hc_mixes_sinkhorn_fused_bf16` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        self.scratch.post_mix.as_ptr().cast_mut(),
                        self.scratch.comb_mix.as_ptr().cast_mut(),
                        mega_lid,
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_hc_ffn_aux",
            )?;
            self.ev_join_ffn.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `ds_dspark_router_megakernel` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_dspark_router_megakernel(
                        self.scratch.h_norm.as_ptr(),
                        layer.gate_weight.as_ptr(),
                        layer.gate_bias.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        self.scratch.gate_logits.as_ptr().cast_mut(),
                        self.scratch.moe_weights.as_ptr().cast_mut(),
                        self.scratch.moe_indices.as_ptr().cast_mut(),
                        self.scratch.moe_group_ws.as_ptr().cast_mut(),
                        mega_lid,
                        count_i32(b),
                        ds41::ROUTED_SCALING_FACTOR,
                        s,
                    )
                },
                "dspark_router_megakernel",
            )?;
            check_cuda(
                // SAFETY: `ds_moe_grouped_mxfp4_forward` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        std::ptr::null(), // moe_f16 already written!
                        layer.expert_ptr_table.as_ptr(),
                        std::ptr::null(), // group_ws already built by dspark_router_megakernel!
                        self.scratch.moe_weights.as_ptr(),
                        self.scratch.moe_act.as_ptr().cast_mut(),
                        std::ptr::null_mut(), // zero-atomic deterministic direct partials!
                        self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                        self.scratch.moe_group_ws.as_ptr().cast_mut(),
                        std::ptr::null_mut(),
                        count_i32(b),
                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                        d,
                        count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                },
                "dspark_moe_forward",
            )?;
            self.ev_join_ffn.wait_on(stream)?;

            let is_last = m_lid + 1 == dsp.layers.len();
            let norm_w = if is_last {
                dsp.final_norm.as_ptr()
            } else {
                dsp.layers[m_lid + 1].attn_norm.as_ptr()
            };
            let out_extra = if is_last { 0 } else { 2 };
            check_cuda(
                // SAFETY: `ds_hc_post_pre_rmsnorm_5120_bf16` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        self.scratch.sub_out.as_ptr(),
                        self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                        h_b,
                        self.scratch.post_mix.as_ptr(),
                        self.scratch.comb_mix.as_ptr(),
                        h_a,
                        pm_a,
                        norm_w,
                        self.scratch.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        2,
                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                        out_extra,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_hc_post_ffn_pre_next",
            )?;
        }

        if let Some(ref head) = self.head_weight {
            let logits_dst = if math.samples() {
                dsp.draft_logits.as_ptr().cast_mut()
            } else {
                self.scratch.logits.as_ptr().cast_mut()
            };
            check_cuda(
                // SAFETY: `ds_cublaslt_bf16_gemm_f32` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        self.scratch.h_norm.as_ptr(),
                        head.as_ptr(),
                        logits_dst,
                        count_i32(b),
                        count_i32(ds41::VOCAB_SIZE),
                        d,
                        s,
                    )
                },
                "dspark_lm_head",
            )?;
            for i in 0..k_steps.min(b) {
                // SAFETY: `i < min(k_steps, b) <= 5`, so the `i * VOCAB_SIZE` row offset stays inside
                // the draft logits slab `[5, VOCAB_SIZE]`.
                let logits_row = unsafe { logits_dst.add(i * ds41::VOCAB_SIZE) };
                // SAFETY: `d_out_ids` is `[6]` and `i < 5`, so token slot `i` reads in bounds and the
                // written draft slot `i + 1 <= 5` does too.
                let out_id = unsafe { dsp.d_out_ids.as_ptr().add(i) };
                // SAFETY: the draft slot written by the kernel for this step is `i + 1 <= 5`.
                let out_id_next = unsafe { dsp.d_out_ids.as_ptr().cast_mut().add(i + 1) };
                // SAFETY: `d_prob_rng_u` is `[5]` and `i < 5`.
                let rng_u = unsafe { dsp.d_prob_rng_u.as_ptr().add(i) };
                if math.samples() {
                    check_cuda(
                        // SAFETY: `ds_dspark_markov_add_sample_save_meta_f32` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_dspark_markov_add_sample_save_meta_f32(
                                logits_row,
                                dsp.markov_embed.as_ptr(),
                                dsp.markov_head.as_ptr(),
                                out_id,
                                dsp.d_prob_temp.as_ptr(),
                                dsp.d_prob_top_p.as_ptr(),
                                rng_u,
                                out_id_next,
                                count_i32(ds41::VOCAB_SIZE),
                                count_i32(ds41::DSPARK_MARKOV_RANK),
                                count_i32(6 + i),
                                s,
                            )
                        },
                        "dspark_markov_prob_step",
                    )?;
                } else {
                    check_cuda(
                        // SAFETY: `ds_dspark_markov_add_argmax_f32` runs on the step stream over buffers whose
                        // residency this runner holds for the whole step, so every pointer and shape is
                        // live and no other writer races it.
                        unsafe {
                            ffi::ds_dspark_markov_add_argmax_f32(
                                logits_row,
                                dsp.markov_embed.as_ptr(),
                                dsp.markov_head.as_ptr(),
                                out_id,
                                out_id_next,
                                count_i32(ds41::VOCAB_SIZE),
                                count_i32(ds41::DSPARK_MARKOV_RANK),
                                s,
                            )
                        },
                        "dspark_markov_step",
                    )?;
                }
            }
            if let Some(ref conf_w) = dsp.confidence_weight {
                let n_conf = k_steps.min(b);
                check_cuda(
                    // SAFETY: `h_a`, `pm_a`, `markov_embed`, `d_out_ids`, `conf_w`, and `d_confidence`
                    // are live device/UVA slabs owned by this runner for the whole draft graph.
                    unsafe {
                        ffi::ds_dspark_confidence_hc_f32(
                            h_a,
                            pm_a,
                            dsp.markov_embed.as_ptr(),
                            dsp.d_out_ids.as_ptr(),
                            conf_w.as_ptr(),
                            dsp.d_confidence.as_ptr().cast_mut(),
                            count_i32(n_conf),
                            d,
                            hc,
                            count_i32(ds41::DSPARK_MARKOV_RANK),
                            count_i32(ds41::VOCAB_SIZE),
                            1.0,
                            s,
                        )
                    },
                    "dspark_confidence_hc",
                )?;
            }
        }
        Ok(())
    }

    /// Returns the last 5 per-draft-token confidence rates emitted by the `DSpark` Confidence Head
    /// (all `1.0` when the checkpoint has no confidence head).
    #[inline]
    pub(super) fn dspark_last_confidences(&self) -> [f32; 5] {
        if let Some(ref dsp) = self.dspark {
            let sl = dsp.d_confidence.as_slice();
            [sl[0], sl[1], sl[2], sl[3], sl[4]]
        } else {
            [1.0; 5]
        }
    }

    /// On-GPU exact FP32 temperature + nucleus top-p categorical sampling into `out_tokens`.
    /// Replaces `B * 129,280 * 4 B` D2H logits transfer + CPU `sort_by` (~30 ms/step at B=8 -> ~40 us).
    pub(super) fn sample_logits_on_gpu(
        &mut self,
        b: usize,
        temperatures: &[f32],
        top_ps: &[f32],
        rng_states: &mut [u64],
        out_tokens: &mut [u32],
    ) -> Result<()> {
        let temps_uva = self.scratch.d_sample_temps.as_mut_slice();
        let top_ps_uva = self.scratch.d_sample_top_ps.as_mut_slice();
        let rng_u_uva = self.scratch.d_sample_rng_u.as_mut_slice();
        for i in 0..b {
            temps_uva[i] = temperatures[i];
            top_ps_uva[i] = top_ps[i];
            rng_u_uva[i] = next_uniform_f32(&mut rng_states[i]);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        check_cuda(
            // SAFETY: `ds_sample_top_p_f32` runs on the step stream over buffers whose
            // residency this runner holds for the whole step, so every pointer and shape is
            // live and no other writer races it.
            unsafe {
                ffi::ds_sample_top_p_f32(
                    self.scratch.logits.as_ptr(),
                    self.scratch.d_sample_temps.as_ptr(),
                    self.scratch.d_sample_top_ps.as_ptr(),
                    self.scratch.d_sample_rng_u.as_ptr(),
                    self.scratch.out_ids.as_mut_ptr(),
                    count_i32(b),
                    count_i32(ds41::VOCAB_SIZE),
                    self.stream.raw(),
                )
            },
            "ds_sample_top_p_f32",
        )?;
        self.stream.sync()?;
        out_tokens[..b].copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
        Ok(())
    }

    /// Fail explicitly with non-finite logit diagnostics if any GPU-emitted token ID is invalid.
    /// Zero overhead on healthy steps (only copies `self.scratch.logits` on error).
    pub(super) fn validate_output_tokens(&self, stage: &str, out_ids: &[u32]) -> Result<()> {
        let vocab = ds41::VOCAB_SIZE;
        if out_ids.iter().all(|&t| id_usize(t) < vocab) {
            return Ok(());
        }
        let mut host_logits = vec![0.0f32; out_ids.len() * vocab];
        let logits_ok = self
            .scratch
            .logits
            .copy_prefix_to_host(&mut host_logits, &self.stream)
            .is_ok();
        let mut details = Vec::new();
        for (i, &tok) in out_ids.iter().enumerate() {
            if id_usize(tok) >= vocab {
                if logits_ok {
                    let row = &host_logits[i * vocab..(i + 1) * vocab];
                    let nan = row.iter().filter(|v| v.is_nan()).count();
                    let inf = row.iter().filter(|v| v.is_infinite()).count();
                    details.push(format!(
                        "row={i} tok={tok:#x} (non_finite={}/{vocab}, nan={nan}, inf={inf})",
                        nan + inf
                    ));
                } else {
                    details.push(format!("row={i} tok={tok:#x} (logits unavailable)"));
                }
            }
        }
        bail!(
            "invalid output token in {stage} (vocab={vocab}): {}",
            details.join("; ")
        );
    }

    /// Generate 5 draft tokens in ONE parallel B=5 DSpark-5 CUDA graph launch!
    ///
    /// # Errors
    ///
    /// Returns the draft-graph launch/sync error and the emitted-token validation error.
    pub fn dspark_draft_5(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
    ) -> Result<[u32; 5]> {
        ensure!(
            id_usize(first_tok) < ds41::VOCAB_SIZE,
            "dspark_draft_5 first_tok ({first_tok:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
        self.flush_pending_dspark_seed()?;
        if let Ok(slot_u) = usize::try_from(seq_slot) {
            self.wait_pending_prefix_save_for_slot(slot_u)?;
        }
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_draft_tids.as_mut_slice();
            tids[0] = first_tok;
            for tid in tids.iter_mut().take(5).skip(1) {
                *tid = ds41::DSPARK_NOISE_TOKEN_ID;
            }
            let pos = dsp.d_draft_pos.as_mut_slice();
            let slots = dsp.d_draft_slots.as_mut_slice();
            for i in 0..5 {
                pos[i] = start_pos + 1 + count_i32(i);
                slots[i] = seq_slot;
            }
            dsp.d_start_pos.as_mut_slice()[0] = start_pos;
            dsp.d_out_ids.as_mut_slice()[0] = first_tok;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let has_graph = self.dspark().draft_graph.is_some();
        if has_graph {
            self.dspark().draft_graph_for()
                .launch(&self.stream)?;
            self.stream.sync()?;
        } else {
            self.record_dspark_draft(DsparkDraftMath::Greedy, 5, &self.stream)?;
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| self.record_dspark_draft(DsparkDraftMath::Greedy, 5, st))?;
            self.dspark_mut().draft_graph = Some(graph);
        }
        let draft = {
            let out = self.dspark().d_out_ids.as_slice();
            [out[1], out[2], out[3], out[4], out[5]]
        };
        self.validate_output_tokens("dspark_draft_5", &draft)?;
        Ok(draft)
    }

    /// Generate 5 probabilistic draft tokens (`J-M-Recipes` Card BR4) in ONE CUDA graph launch,
    /// leaving Markov-augmented `[5, vocab]` F32 draft logits in `dsp.draft_logits` for exact
    /// on-GPU speculative rejection sampling against the backbone target logits!
    ///
    /// # Errors
    ///
    /// Returns the drafter's `# Errors` (launch, sync, or emitted-token validation).
    pub fn dspark_draft_5_prob(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
    ) -> Result<[u32; 5]> {
        self.dspark_draft_k_prob(seq_slot, start_pos, first_tok, temperature, top_p, rng_state, 5, None)
    }

    /// Generate `k_steps` (1..5) drafts, optionally stashing the draft logits for a batched verify.
    ///
    /// # Errors
    ///
    /// Returns the CUDA launch/sync error, a missing recorded graph, and the emitted-token
    /// validation error.
    #[expect(
        clippy::too_many_arguments,
        reason = "the drafter's ABI is the request's sampling state (slot, position, token, temp, top-p, RNG, k, stash)"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one launch of the recorded k-step graph plus its optional draft-logits stash"
    )]
    pub fn dspark_draft_k_prob(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
        k_steps: usize,
        stash_batch_idx: Option<usize>,
    ) -> Result<[u32; 5]> {
        ensure!(
            id_usize(first_tok) < ds41::VOCAB_SIZE,
            "dspark_draft_5_prob first_tok ({first_tok:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
        self.flush_pending_dspark_seed()?;
        if let Ok(slot_u) = usize::try_from(seq_slot) {
            self.wait_pending_prefix_save_for_slot(slot_u)?;
        }
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_draft_tids.as_mut_slice();
            tids[0] = first_tok;
            for tid in tids.iter_mut().take(5).skip(1) {
                *tid = ds41::DSPARK_NOISE_TOKEN_ID;
            }
            let pos = dsp.d_draft_pos.as_mut_slice();
            let slots = dsp.d_draft_slots.as_mut_slice();
            for i in 0..5 {
                pos[i] = start_pos + 1 + count_i32(i);
                slots[i] = seq_slot;
            }
            dsp.d_start_pos.as_mut_slice()[0] = start_pos;
            dsp.d_out_ids.as_mut_slice()[0] = first_tok;
            dsp.d_prob_temp.as_mut_slice()[0] = temperature;
            dsp.d_prob_top_p.as_mut_slice()[0] = top_p;
            for slot in dsp.d_prob_rng_u.as_mut_slice().iter_mut().take(5) {
                *slot = next_uniform_f32(rng_state);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let ks = match k_steps {
            1 => 1,
            2 => 2,
            3 => 3,
            _ => 5,
        };
        let has_graph = {
            let dsp = self.dspark();
            match ks {
                1 => dsp.draft_prob_graph_k1.is_some(),
                2 => dsp.draft_prob_graph_k2.is_some(),
                3 => dsp.draft_prob_graph_k3.is_some(),
                _ => dsp.draft_prob_graph.is_some(),
            }
        };
        if has_graph {
            let dsp = self.dspark();
            dsp.draft_prob_graph_for(ks).launch(&self.stream)?;
            if let Some(s_idx) = stash_batch_idx {
                let vocab = ds41::VOCAB_SIZE;
                // SAFETY: `ds_cuda_memcpy_d2d` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                let dst = unsafe {
                    dsp.draft_logits_batch
                        .as_ptr()
                        .cast_mut()
                        .add(s_idx * ds41::DSPARK_BLOCK_SIZE * vocab)
                };
                check_cuda(
                    // SAFETY: `ds_cuda_memcpy_d2d` runs on the step stream over buffers whose
                    // residency this runner holds for the whole step, so every pointer and shape is
                    // live and no other writer races it.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            dst.cast(),
                            dsp.draft_logits.as_ptr().cast(),
                            k_steps * vocab * std::mem::size_of::<f32>(),
                            self.stream.raw(),
                        )
                    },
                    "dspark_batch_save_draft_logits",
                )?;
                check_cuda(
                    // SAFETY: `ds_dspark_stash_draft_meta` runs on the step stream over buffers whose
                    // residency this runner holds for the whole step, so every pointer and shape is
                    // live and no other writer races it.
                    unsafe {
                        ffi::ds_dspark_stash_draft_meta(
                            count_i32(12 + s_idx * ds41::DSPARK_BLOCK_SIZE),
                            count_i32(k_steps),
                            self.stream.raw(),
                        )
                    },
                    "dspark_stash_draft_meta",
                )?;
            }
            self.stream.sync()?;
        } else {
            self.record_dspark_draft(DsparkDraftMath::Probabilistic, ks, &self.stream)?;
            self.stream.sync()?;
            let graph =
                CudaGraphExec::capture(&self.stream, |st| self.record_dspark_draft(DsparkDraftMath::Probabilistic, ks, st))?;
            let dsp = self.dspark_mut();
            match ks {
                1 => dsp.draft_prob_graph_k1 = Some(graph),
                2 => dsp.draft_prob_graph_k2 = Some(graph),
                3 => dsp.draft_prob_graph_k3 = Some(graph),
                _ => dsp.draft_prob_graph = Some(graph),
            }
            if let Some(s_idx) = stash_batch_idx {
                let dsp = self.dspark();
                let vocab = ds41::VOCAB_SIZE;
                // SAFETY: `ds_cuda_memcpy_d2d` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                let dst = unsafe {
                    dsp.draft_logits_batch
                        .as_ptr()
                        .cast_mut()
                        .add(s_idx * ds41::DSPARK_BLOCK_SIZE * vocab)
                };
                check_cuda(
                    // SAFETY: `ds_cuda_memcpy_d2d` runs on the step stream over buffers whose
                    // residency this runner holds for the whole step, so every pointer and shape is
                    // live and no other writer races it.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            dst.cast(),
                            dsp.draft_logits.as_ptr().cast(),
                            k_steps * vocab * std::mem::size_of::<f32>(),
                            self.stream.raw(),
                        )
                    },
                    "dspark_batch_save_draft_logits",
                )?;
                check_cuda(
                    // SAFETY: `ds_dspark_stash_draft_meta` runs on the step stream over buffers whose
                    // residency this runner holds for the whole step, so every pointer and shape is
                    // live and no other writer races it.
                    unsafe {
                        ffi::ds_dspark_stash_draft_meta(
                            count_i32(12 + s_idx * ds41::DSPARK_BLOCK_SIZE),
                            count_i32(k_steps),
                            self.stream.raw(),
                        )
                    },
                    "dspark_stash_draft_meta",
                )?;
                self.stream.sync()?;
            }
        }
        let draft = {
            let out = self.dspark().d_out_ids.as_slice();
            [out[1], out[2], out[3], out[4], out[5]]
        };
        self.validate_output_tokens("dspark_draft_5_prob", &draft[..k_steps.min(5)])?;
        Ok(draft)
    }

    /// Record the complete batched `nb x 5` `DSpark`-5 draft graph (3 MTP layers + LM head +
    /// `k_steps` batched Markov steps + batched confidence head), reading MTP weights and
    /// `lm_head` ONCE across all `nb` concurrent streams (`2..=8`).
    #[expect(
        clippy::too_many_lines,
        reason = "one CUDA graph capture of the whole batched nb x 5 draft: 3 MTP layers, LM head, batched Markov steps and confidence head in launch order"
    )]
    fn record_dspark_draft_batch(
        &self,
        nb: usize,
        math: DsparkDraftMath,
        k_steps: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let block = ds41::DSPARK_BLOCK_SIZE; // 5
        let b = nb * block;
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let bs = &dsp.batch_scratch;
        let h_a = bs.h_hc.as_ptr().cast_mut();
        let h_b = bs.h_hc_alt.as_ptr().cast_mut();
        let pm_a = bs.pre_mix.as_ptr().cast_mut();
        let pm_b = bs.next_pre_mix.as_ptr().cast_mut();
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = self.rope_cos_sin_sw.as_ptr();
        let use_small_b = b <= 16;

        check_cuda(
            // SAFETY: `ds_cuda_memcpy_d2d` runs on the step stream over `DsparkBatchScratch` buffers
            // sized for `DSPARK_MAX_BATCH_TOKENS = 40 >= b`, owned by this runner.
            unsafe {
                ffi::ds_cuda_memcpy_d2d(
                    pm_a.cast(),
                    bs.d_init_pre.as_ptr().cast(),
                    b * ds41::HC_MULT * 4,
                    s,
                )
            },
            "dspark_batch_init_pre_mix",
        )?;
        if let Some(ref embed) = self.embed_weight {
            check_cuda(
                // SAFETY: `d_batch_draft_tids` (`[40]`), `embed`, and `h_a` (`[40, 4, 5120]`) are
                // live buffers owned by this runner for the entire graph execution.
                unsafe {
                    ffi::ds_embed_expand_hc_bf16(
                        dsp.d_batch_draft_tids.as_ptr(),
                        embed.as_ptr(),
                        h_a,
                        count_i32(b),
                        d,
                        hc,
                        s,
                    )
                },
                "dspark_batch_embed_expand",
            )?;
        }
        check_cuda(
            // SAFETY: `d_batch_start_pos` (`[8]`) and `d_topk_idxs` (`[40, 133]`) are sized for
            // `nb <= 8` streams and owned by this runner.
            unsafe {
                ffi::ds_build_dspark_topk_idxs_batch(
                    dsp.d_batch_start_pos.as_ptr(),
                    dsp.d_topk_idxs.as_ptr().cast_mut(),
                    count_i32(ds41::SLIDING_WINDOW),
                    count_i32(WINDOW_RING_CAP),
                    count_i32(block),
                    count_i32(nb),
                    s,
                )
            },
            "dspark_batch_topk_idxs",
        )?;

        check_cuda(
            // SAFETY: `h_a`, `pm_a`, `attn_norm`, and `bs.h_norm` are live `[>=b, ...]` slabs.
            unsafe {
                ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                    h_a,
                    pm_a,
                    dsp.layers[0].attn_norm.as_ptr(),
                    bs.h_norm.as_ptr().cast_mut(),
                    count_i32(b),
                    d,
                    hc,
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "dspark_batch_l0_pre_attn_norm",
        )?;

        for (m_lid, layer) in dsp.layers.iter().enumerate() {
            let win_off = m_lid * self.scratch.max_batch * WINDOW_RING_CAP * WIN_KV_BYTES;
            let mega_lid = count_i32(ds41::NUM_HIDDEN_LAYERS + m_lid);

            check_cuda(
                // SAFETY: `wq_a_kv` and `bs.qr` (`[40, 1280]`) are live buffers owned by this runner.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale_swizzled.as_ptr(),
                        bs.qr.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_a_kv.n),
                        count_i32(layer.wq_a_kv.k),
                        s,
                    )
                },
                "dspark_batch_wq_a_kv",
            )?;
            self.ev_fork_attn.record(stream)?;
            self.ev_fork_attn.wait_on(&self.aux_stream)?;
            // SAFETY: `bs.qr` holds `[40, Q_LORA_RANK + HEAD_DIM]` rows, so `add(Q_LORA_RANK)` is in bounds.
            let qr_kv_ptr = unsafe { bs.qr.as_ptr().add(ds41::Q_LORA_RANK) };
            let self_kv_ptr = dsp.self_kv.as_ptr().cast_mut();
            check_cuda(
                // SAFETY: `dsp.self_kv` (`[40, 288]`) and `d_batch_draft_pos` (`[40]`) hold `b <= 40` rows.
                unsafe {
                    ffi::ds_kv_norm_rope_write_strided_fp4(
                        qr_kv_ptr,
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        dsp.d_batch_draft_pos.as_ptr(),
                        self_kv_ptr,
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_batch_self_kv_aux",
            )?;
            self.ev_join_kv.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `bs.qr` and `bs.q` (`[40, 32768]`) are sized for `b <= 40`.
                unsafe {
                    ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                        bs.qr.as_ptr(),
                        qr_kv_stride,
                        layer.q_norm.as_ptr(),
                        layer.wq_b.weight.as_ptr(),
                        layer.wq_b.scale_swizzled.as_ptr(),
                        bs.q.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_b.n),
                        count_i32(layer.wq_b.k),
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_batch_q_norm_wq_b",
            )?;

            self.ev_join_kv.wait_on(stream)?;
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;
            // SAFETY: `win_off` indexes layer `m_lid` inside `[3, max_batch, WINDOW_RING_CAP, WIN_KV_BYTES]`.
            let window_kv_ptr = unsafe { dsp.window_kv.as_ptr().add(win_off) };
            check_cuda(
                // SAFETY: each token `s * 5 + j` attends only to `window_kv[slot_s]` and its own
                // `self_kv[s * 5 .. s * 5 + 5]` via `d_topk_idxs` with `max_comp_len = 0`.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
                        bs.q.as_ptr(),
                        window_kv_ptr,
                        dsp.self_kv.as_ptr(),
                        dsp.d_batch_draft_slots.as_ptr(),
                        layer.attn_sink.as_ptr(),
                        dsp.d_topk_idxs.as_ptr(),
                        rope_ptr,
                        dsp.d_batch_draft_pos.as_ptr(),
                        count_i32(b),
                        count_i32(ds41::NUM_ATTENTION_HEADS),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        count_i32(ds41::O_GROUPS),
                        count_i32(WINDOW_RING_CAP),
                        0, // comp_kv_seq = dsp.self_kv directly, indexed per-stream via topk_idxs!
                        count_i32(ds41::SLIDING_WINDOW + block),
                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                        s,
                    )
                },
                "dspark_batch_mla",
            )?;
            let hc_attn_rc = if use_small_b {
                // SAFETY: `h_a`, `pm_b`, `bs.post_mix`, `bs.comb_mix` are sized for `b <= 40`;
                // fused kernel is used only when `b <= 16`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        bs.post_mix.as_ptr().cast_mut(),
                        bs.comb_mix.as_ptr().cast_mut(),
                        mega_lid,
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                }
            } else {
                // SAFETY: `h_a`, `pm_b`, `bs.post_mix`, `bs.comb_mix` are sized for `b <= 40`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        bs.post_mix.as_ptr().cast_mut(),
                        bs.comb_mix.as_ptr().cast_mut(),
                        count_i32(b),
                        d,
                        hc,
                        count_i32(ds41::HC_SINKHORN_ITERS),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                }
            };
            check_cuda(hc_attn_rc, "dspark_batch_hc_attn_aux")?;
            self.ev_join_attn.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `wo_a` and `bs.o_lora` (`[40, 8192]`) are live buffers owned by this runner.
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        layer.wo_a.weight.as_ptr(),
                        layer.wo_a.scale_swizzled.as_ptr(),
                        bs.o_lora.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::O_GROUPS),
                        count_i32(ds41::O_LORA_RANK),
                        count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                        s,
                    )
                },
                "dspark_batch_wo_a",
            )?;
            check_cuda(
                // SAFETY: `bs.o_lora`, `wo_b`, and `bs.sub_out` (`[40, 5120]`) are live buffers.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        bs.o_lora.as_ptr(),
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale_swizzled.as_ptr(),
                        bs.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wo_b.n),
                        count_i32(layer.wo_b.k),
                        s,
                    )
                },
                "dspark_batch_wo_b",
            )?;
            self.ev_join_attn.wait_on(stream)?;

            // Fused hc_post_attn + hc_pre_ffn_norm (+ write moe_f16 + act_fp8_aux for shared_w13_aux!)
            check_cuda(
                // SAFETY: all `bs.*` buffers are sized for `b <= 40`; `moe_a_f16` holds `64 * 6 * 5120`.
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        bs.sub_out.as_ptr(),
                        std::ptr::null_mut(),
                        h_a,
                        bs.post_mix.as_ptr(),
                        bs.comb_mix.as_ptr(),
                        h_b,
                        pm_b,
                        layer.ffn_norm.as_ptr(),
                        bs.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        0,
                        0,
                        3, // write moe_f16 + act_fp8_aux!
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_batch_hc_post_attn_pre_ffn",
            )?;
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;

            // Shared expert + hc_ffn_mixes on aux_stream || 128-expert top-3 MoE on main stream
            check_cuda(
                // SAFETY: `shared_w13` and `bs.ffn_gate` (`[40, 4608]`) are live buffers.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale_swizzled.as_ptr(),
                        bs.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w13.n),
                        count_i32(layer.shared_w13.k),
                        self.aux_stream.raw(),
                    )
                },
                "dspark_batch_shared_w13_aux",
            )?;
            check_cuda(
                // SAFETY: `bs.ffn_gate` holds `b <= 40` rows; `act_fp8_aux` is sized for `M <= 8192`.
                unsafe {
                    ffi::ds_swiglu_stacked_mxfp8_aux(
                        bs.ffn_gate.as_ptr(),
                        count_i32(b),
                        count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                        ds41::SWIGLU_LIMIT,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_batch_shared_swiglu_aux",
            )?;
            check_cuda(
                // SAFETY: `shared_w2` and `bs.sub_out` (`[40, 5120]`) are live buffers.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w2.weight.as_ptr(),
                        layer.shared_w2.scale_swizzled.as_ptr(),
                        bs.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w2.n),
                        count_i32(layer.shared_w2.k),
                        self.aux_stream.raw(),
                    )
                },
                "dspark_batch_shared_w2_aux",
            )?;
            let hc_ffn_rc = if use_small_b {
                // SAFETY: `h_b`, `pm_a`, `bs.post_mix`, `bs.comb_mix` are sized for `b <= 40`;
                // fused kernel is used only when `b <= 16`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        bs.post_mix.as_ptr().cast_mut(),
                        bs.comb_mix.as_ptr().cast_mut(),
                        mega_lid,
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                }
            } else {
                // SAFETY: `h_b`, `pm_a`, `bs.post_mix`, `bs.comb_mix` are sized for `b <= 40`.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        bs.post_mix.as_ptr().cast_mut(),
                        bs.comb_mix.as_ptr().cast_mut(),
                        count_i32(b),
                        d,
                        hc,
                        count_i32(ds41::HC_SINKHORN_ITERS),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                }
            };
            check_cuda(hc_ffn_rc, "dspark_batch_hc_ffn_aux")?;
            self.ev_join_ffn.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `bs.h_norm` (`[40, 5120]`), `gate_weight` (`[128, 5120]`), and
                // `bs.gate_logits` (`[40, 128]`) are live buffers.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        bs.h_norm.as_ptr(),
                        layer.gate_weight.as_ptr(),
                        bs.gate_logits.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                        d,
                        s,
                    )
                },
                "dspark_batch_gate_proj",
            )?;
            check_cuda(
                // SAFETY: `bs.gate_logits`, `gate_bias`, `bs.moe_weights`, `bs.moe_indices` are sized for `b <= 40`.
                unsafe {
                    ffi::ds_moe_gate_topk(
                        bs.gate_logits.as_ptr(),
                        layer.gate_bias.as_ptr(),
                        bs.moe_weights.as_ptr().cast_mut(),
                        bs.moe_indices.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                        ds41::ROUTED_SCALING_FACTOR,
                        s,
                    )
                },
                "dspark_batch_gate_topk",
            )?;
            check_cuda(
                // SAFETY: `moe_a_f16` was pre-populated by `ds_hc_post_pre_rmsnorm_5120_bf16(..., out_extra=3)`.
                // For `b <= 16`, writes deterministic direct partials to `self.scratch.moe_w2_partial_f32`
                // (`[max_batch * 6, 5120] >= [16 * 3, 5120]`); for `b > 16`, writes `bs.sub_out_f32` (`[40, 5120]`).
                // `b * 3 <= 120 <= MAX_MOE_GROUPS (128)`, and `moe_group_ws` is `[4096] >= 2305`.
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        std::ptr::null(),
                        layer.expert_ptr_table.as_ptr(),
                        bs.moe_indices.as_ptr(),
                        bs.moe_weights.as_ptr(),
                        bs.moe_act.as_ptr().cast_mut(),
                        if use_small_b {
                            std::ptr::null_mut()
                        } else {
                            bs.sub_out_f32.as_ptr().cast_mut()
                        },
                        self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                        self.scratch.moe_group_ws.as_ptr().cast_mut(),
                        std::ptr::null_mut(),
                        count_i32(b),
                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                        d,
                        count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                },
                "dspark_batch_moe_forward",
            )?;
            self.ev_join_ffn.wait_on(stream)?;

            let is_last = m_lid + 1 == dsp.layers.len();
            let norm_w = if is_last {
                dsp.final_norm.as_ptr()
            } else {
                dsp.layers[m_lid + 1].attn_norm.as_ptr()
            };
            let out_extra = if is_last { 0 } else { 2 };
            check_cuda(
                // SAFETY: `bs.sub_out`, `moe_out_f32`, `h_b`, `bs.post_mix`, `bs.comb_mix`, `h_a`, `pm_a`,
                // and `bs.h_norm` are all live buffers sized for `b <= 40`.
                unsafe {
                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                        bs.sub_out.as_ptr(),
                        if use_small_b {
                            self.scratch.moe_w2_partial_f32.as_ptr().cast_mut()
                        } else {
                            bs.sub_out_f32.as_ptr().cast_mut()
                        },
                        h_b,
                        bs.post_mix.as_ptr(),
                        bs.comb_mix.as_ptr(),
                        h_a,
                        pm_a,
                        norm_w,
                        bs.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        if use_small_b { 2 } else { 1 },
                        if use_small_b {
                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK)
                        } else {
                            0
                        },
                        out_extra,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_batch_hc_post_ffn_pre_next",
            )?;
        }

        if let Some(ref head) = self.head_weight {
            let vocab = ds41::VOCAB_SIZE;
            let logits_dst = dsp.draft_logits_batch.as_ptr().cast_mut();
            check_cuda(
                // SAFETY: `bs.h_norm` (`[40, 5120]`), `head` (`[vocab, 5120]`), and
                // `dsp.draft_logits_batch` (`[40, vocab]`) are live buffers owned by this runner.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        bs.h_norm.as_ptr(),
                        head.as_ptr(),
                        logits_dst,
                        count_i32(b),
                        count_i32(vocab),
                        d,
                        s,
                    )
                },
                "dspark_batch_lm_head",
            )?;
            let row_stride = count_i32(block * vocab);
            let tok_stride = count_i32(block + 1);
            let rng_stride = count_i32(block);
            let n_steps = k_steps.min(block);
            for step in 0..n_steps {
                // SAFETY: `step < 5` and stream `s < nb <= 8` accesses `step + s * 5 < 40`.
                let logits_step = unsafe { logits_dst.add(step * vocab) };
                // SAFETY: `d_batch_out_ids` is `[8 * 6]`; stream `s` reads `s * 6 + step` and writes `s * 6 + step + 1`.
                let prev_toks = unsafe { dsp.d_batch_out_ids.as_ptr().add(step) };
                // SAFETY: `step + 1 <= 5`, so `s * 6 + step + 1 < 48`.
                let out_toks = unsafe { dsp.d_batch_out_ids.as_ptr().cast_mut().add(step + 1) };
                // SAFETY: `d_batch_prob_rng_u` is `[8 * 5]`; stream `s` reads `s * 5 + step < 40`.
                let rng_step = unsafe { dsp.d_batch_prob_rng_u.as_ptr().add(step) };
                if math.samples() {
                    check_cuda(
                        // SAFETY: saves `DsDistMeta` directly into `g_mb_ws->meta[12 + s * 5 + step]`
                        // (`<= 51 < MB_MAX_ROWS = 64`), matching `ds_dspark_reject_sample_k_reuse_f32`.
                        unsafe {
                            ffi::ds_dspark_markov_add_sample_save_meta_batch_f32(
                                logits_step,
                                dsp.markov_embed.as_ptr(),
                                dsp.markov_head.as_ptr(),
                                prev_toks,
                                dsp.d_batch_prob_temp.as_ptr(),
                                dsp.d_batch_prob_top_p.as_ptr(),
                                rng_step,
                                out_toks,
                                count_i32(nb),
                                row_stride,
                                tok_stride,
                                rng_stride,
                                count_i32(vocab),
                                count_i32(ds41::DSPARK_MARKOV_RANK),
                                count_i32(12 + step),
                                count_i32(block),
                                s,
                            )
                        },
                        "dspark_batch_markov_prob_step",
                    )?;
                } else {
                    check_cuda(
                        // SAFETY: batched greedy Markov add + argmax over `nb <= 8` strided streams.
                        unsafe {
                            ffi::ds_dspark_markov_add_argmax_batch_f32(
                                logits_step,
                                dsp.markov_embed.as_ptr(),
                                dsp.markov_head.as_ptr(),
                                prev_toks,
                                out_toks,
                                count_i32(nb),
                                row_stride,
                                tok_stride,
                                count_i32(vocab),
                                count_i32(ds41::DSPARK_MARKOV_RANK),
                                s,
                            )
                        },
                        "dspark_batch_markov_step",
                    )?;
                }
            }
            if let Some(ref conf_w) = dsp.confidence_weight {
                check_cuda(
                    // SAFETY: `h_a` (`[40, 4, 5120]`), `pm_a` (`[40, 4]`), `d_batch_out_ids` (`[8 * 6]`),
                    // `conf_w`, and `d_batch_confidence` (`[40]`) are live buffers owned by this runner.
                    unsafe {
                        ffi::ds_dspark_confidence_hc_batch_f32(
                            h_a,
                            pm_a,
                            dsp.markov_embed.as_ptr(),
                            dsp.d_batch_out_ids.as_ptr(),
                            conf_w.as_ptr(),
                            dsp.d_batch_confidence.as_ptr().cast_mut(),
                            count_i32(nb),
                            count_i32(n_steps),
                            count_i32(block),
                            tok_stride,
                            d,
                            hc,
                            count_i32(ds41::DSPARK_MARKOV_RANK),
                            count_i32(vocab),
                            1.0,
                            s,
                        )
                    },
                    "dspark_batch_confidence_hc",
                )?;
            }
        }
        Ok(())
    }

    /// Generate `nb` concurrent streams' draft tokens and confidences in ONE batched `nb x 5`
    /// `DSpark`-5 CUDA graph launch, reading the 3-layer MTP weights and `lm_head` once per round.
    ///
    /// Supports all-greedy, all-stochastic, and mixed greedy/stochastic batches with exact
    /// per-stream sampling and direct `DsDistMeta` population for `ds_dspark_reject_sample_k_reuse_f32`.
    ///
    /// # Errors
    ///
    /// Returns an error if `items.len()` is outside `2..=8`, any token is out of vocab bounds,
    /// `DSpark` is not loaded, or CUDA capture/launch/sync fails.
    #[expect(
        clippy::too_many_lines,
        reason = "one linear UVA staging -> graph launch/capture -> draft & confidence readback sequence"
    )]
    pub fn dspark_draft_batch(
        &mut self,
        items: &mut [DsparkBatchItem],
        max_extra: &[usize],
    ) -> Result<DsparkBatchDraftOutput> {
        let nb = items.len();
        ensure!(
            (2..=DSPARK_MAX_BATCH_STREAMS).contains(&nb),
            "dspark_draft_batch nb ({nb}) must be in 2..={DSPARK_MAX_BATCH_STREAMS}"
        );
        ensure!(max_extra.len() == nb, "max_extra length mismatch");
        for (s_idx, it) in items.iter().enumerate() {
            ensure!(
                id_usize(it.tok_cur) < ds41::VOCAB_SIZE,
                "dspark_draft_batch items[{s_idx}].tok_cur ({:#x}) out of vocab bounds [0, {})",
                it.tok_cur,
                ds41::VOCAB_SIZE
            );
        }
        self.flush_pending_dspark_seed()?;
        let batch_slots: Vec<i32> = items.iter().map(|it| it.seq_slot).collect();
        self.wait_pending_prefix_save_for_slots(&batch_slots)?;
        let any_stochastic = items.iter().any(|it| it.temperature > 1e-4);
        let math = if any_stochastic {
            DsparkDraftMath::Probabilistic
        } else {
            DsparkDraftMath::Greedy
        };
        let ks = if any_stochastic {
            let max_cap = max_extra.iter().copied().max().unwrap_or(5);
            self.dspark_controller.choose_batch_draft_k(max_cap)
        } else {
            ds41::DSPARK_BLOCK_SIZE
        };
        let block = ds41::DSPARK_BLOCK_SIZE;
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let tids = dsp.d_batch_draft_tids.as_mut_slice();
            let pos = dsp.d_batch_draft_pos.as_mut_slice();
            let slots = dsp.d_batch_draft_slots.as_mut_slice();
            let start_pos = dsp.d_batch_start_pos.as_mut_slice();
            let out_ids = dsp.d_batch_out_ids.as_mut_slice();
            let temps = dsp.d_batch_prob_temp.as_mut_slice();
            let top_ps = dsp.d_batch_prob_top_p.as_mut_slice();
            let rng_u = dsp.d_batch_prob_rng_u.as_mut_slice();
            for (s_idx, it) in items.iter_mut().enumerate() {
                let sp = count_i32(it.pos - 1);
                let base = s_idx * block;
                tids[base] = it.tok_cur;
                for j in 1..block {
                    tids[base + j] = ds41::DSPARK_NOISE_TOKEN_ID;
                }
                for j in 0..block {
                    pos[base + j] = sp + 1 + count_i32(j);
                    slots[base + j] = it.seq_slot;
                }
                start_pos[s_idx] = sp;
                out_ids[s_idx * (block + 1)] = it.tok_cur;
                if any_stochastic {
                    temps[s_idx] = it.temperature;
                    top_ps[s_idx] = it.top_p;
                    for j in 0..block {
                        rng_u[base + j] = if it.temperature > 1e-4 {
                            next_uniform_f32(&mut it.rng_state)
                        } else {
                            0.0
                        };
                    }
                }
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        match math {
            DsparkDraftMath::Greedy => {
                let has_graph = self.dspark().draft_batch_greedy_graphs.contains_key(&nb);
                if has_graph {
                    self.dspark().draft_batch_greedy_graphs[&nb].launch(&self.stream)?;
                    self.stream.sync()?;
                } else {
                    self.record_dspark_draft_batch(nb, math, ks, &self.stream)?;
                    self.stream.sync()?;
                    let graph = CudaGraphExec::capture(&self.stream, |st| {
                        self.record_dspark_draft_batch(nb, math, ks, st)
                    })?;
                    self.dspark_mut().draft_batch_greedy_graphs.insert(nb, graph);
                }
            }
            DsparkDraftMath::Probabilistic => {
                let key = (nb, ks);
                let has_graph = self.dspark().draft_batch_prob_graphs.contains_key(&key);
                if has_graph {
                    self.dspark().draft_batch_prob_graphs[&key].launch(&self.stream)?;
                    self.stream.sync()?;
                } else {
                    self.record_dspark_draft_batch(nb, math, ks, &self.stream)?;
                    self.stream.sync()?;
                    let graph = CudaGraphExec::capture(&self.stream, |st| {
                        self.record_dspark_draft_batch(nb, math, ks, st)
                    })?;
                    self.dspark_mut().draft_batch_prob_graphs.insert(key, graph);
                }
            }
        }

        let mut all_drafts = Vec::with_capacity(nb);
        let mut raw_confs = Vec::with_capacity(nb);
        let has_conf = self.dspark().confidence_weight.is_some();
        {
            let dsp = self.dspark_mut();
            let out = dsp.d_batch_out_ids.as_slice();
            let conf_sl = dsp.d_batch_confidence.as_slice();
            let b_ids = dsp.d_batch_draft_ids.as_mut_slice();
            for s_idx in 0..nb {
                let o_base = s_idx * (block + 1) + 1;
                let mut d = [0u32; 5];
                d[..ks].copy_from_slice(&out[o_base..o_base + ks]);
                b_ids[s_idx * block..s_idx * block + ks].copy_from_slice(&d[..ks]);
                all_drafts.push(d);

                let mut rc = if has_conf {
                    let c_base = s_idx * block;
                    [
                        conf_sl[c_base],
                        conf_sl[c_base + 1],
                        conf_sl[c_base + 2],
                        conf_sl[c_base + 3],
                        conf_sl[c_base + 4],
                    ]
                } else {
                    [1.0; 5]
                };
                for c in rc.iter_mut().skip(ks) {
                    *c = 0.0;
                }
                raw_confs.push(rc);
            }
        }
        for d in &all_drafts {
            self.validate_output_tokens("dspark_draft_batch", &d[..ks])?;
        }
        Ok((all_drafts, raw_confs))
    }

}
