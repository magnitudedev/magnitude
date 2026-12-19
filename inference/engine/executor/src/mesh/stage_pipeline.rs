//! Contiguous decoder stages. A stage owns full-width layers, including their
//! expert bank records, attention history and recurrent tapes. Only the exit
//! projection can use a tensor split. Graph and state roles are local indices,
//! while descriptors retain the global tensor names in the source artifact.

use crate::mesh::MeshShardPlan;
use magnitude_cost_model::IndexRange;
use magnitude_family_contracts::{
    HeadHistory, HistoryReads, HistoryRows, HyperConnectionMixing, IndexerKeys, ModelDefinition,
    Operator, OutputForm, ResidualForm, RowProducer, Selection,
};
use std::ops::Range;

#[path = "stage_schedule.rs"]
mod stage_schedule;
pub use stage_schedule::{StageGroup, StageSchedule};

/// Keep the selection fixed for the lifetime of the process. Search, load and
/// every subsequent graph must agree on the ownership of a given layer.
pub fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("MAGNITUDE_MESH_STAGES").as_deref() == Ok("1"))
}

/// Charge five independent histories in the existing placement, recurrent
/// bank and KV workload estimators. The one-sequence context and all live
/// heap limits remain unchanged. This is private to explicit mesh runs.
pub fn history_conversations() -> std::num::NonZeroUsize {
    static COUNT: std::sync::OnceLock<std::num::NonZeroUsize> = std::sync::OnceLock::new();
    *COUNT.get_or_init(|| {
        if enabled()
            && std::env::var_os("MAGNITUDE_MESH_BATCH").is_some_and(|v| v == "1")
            && std::env::var_os("MAGNITUDE_MESH_FIVE_CONTEXTS").is_some_and(|v| v == "1")
        {
            std::num::NonZeroUsize::new(5).unwrap()
        } else {
            std::num::NonZeroUsize::MIN
        }
    })
}

/// Each independent conversation pays for its own partially filled page.
/// A page from one history is never assumed usable by a different history.
fn history_charge(rows: usize, page: usize, lanes: usize) -> Option<usize> {
    if page == 0 || lanes == 0 { return None; }
    rows.div_ceil(page).checked_mul(page)?.checked_mul(lanes)
}

pub(super) fn audit_history(
    rank: usize, role: &'static str, store: &crate::StateStorePlan,
) -> Result<(), String> {
    let lanes = history_conversations().get();
    if lanes == 1 { return Ok(()); }
    for (index, d) in store.domains.iter().enumerate() {
        let per_history = d.kind.row_limit(store.context_rows, store.max_advance)
            .map_err(|e| e.to_string())?;
        let required = history_charge(per_history, d.page_rows as usize, lanes)
            .ok_or("mesh history page charge overflow")?;
        let fits = d.rows >= required;
        tracing::info!(
            rank, role, index, kind = ?d.kind, lanes, context = store.context_rows,
            bytes_per_row = d.row_bytes, page = d.page_rows, required,
            reserved = d.rows, fits, "mesh-history-capacity"
        );
        if !fits {
            return Err(format!(
                "mesh-history-capacity: rank {rank} {role} domain {index} needs {required} rows for {lanes} independent contexts but reserved {}",
                d.rows,
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn mesh_r10_independent_page_tails() {
    assert_eq!(history_charge(131072, 2304, 5), Some(656640));
    assert_eq!(history_charge(32768, 768, 5), Some(165120));
    assert_eq!(history_charge(515, 256, 5), Some(3840));
    assert_eq!(history_charge(0, 256, 5), Some(0));
    assert_eq!(history_charge(1, 0, 5), None);
    assert_eq!(history_charge(1, 1, 0), None);
    assert_eq!(history_charge(usize::MAX, 256, 5), None);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageLayout {
    half: usize,
}

impl StageLayout {
    /// The current mesh state store advances corresponding local history
    /// domains and recurrent tables in lockstep. Reject incompatible halves
    /// before allocating banks or preparing graphs.
    pub fn from_definition(def: &ModelDefinition, ranks: usize) -> Result<Self, String> {
        def.validate().map_err(|e| format!("invalid stage source: {e}"))?;
        let dec = &def.decoder;
        let n = dec.blocks.len();
        if ranks != 2 || n < 2 || !n.is_multiple_of(2) {
            return Err(format!("layer stages require two ranks and equal halves, got {ranks} ranks, {n} layers"));
        }
        let scatter = match &dec.residual {
            ResidualForm::Single => false,
            ResidualForm::HyperConnections(hc)
                if matches!(hc.mixing, HyperConnectionMixing::LowRankGated { .. }) => true,
            _ => return Err("stage transfer supports single or low-rank gated residual streams".into()),
        };
        if dec.entry.per_layer.is_some() || def.draft.is_some()
            || def.head.as_ref().is_some_and(|h| h.history != HeadHistory::Own) {
            return Err("layer stages require a self-contained MTP head or no head".into());
        }
        let half = n / 2;
        for (idx, block) in dec.blocks.iter().enumerate() {
            let [mixer, ffn, tail @ ..] = block.sublayers.as_slice() else {
                return Err(format!("stage layer {idx} must have exactly one mixer and one FFN"));
            };
            // The optional n-gram belongs to the block it follows. Qwen4exp
            // ple.layers=[1] puts it after block zero on rank zero only.
            // Its convolution adds local recurrent components, never a
            // duplicate convolution or an empty placeholder on the peer.
            let valid_tail = match tail {
                [] => true,
                [ng] => matches!(ng.op, Operator::NGramInput(_))
                    && matches!(ng.output, OutputForm::Residual),
                _ => false,
            };
            if block.transition.is_some()
                || !valid_tail || block.sublayers.iter().any(|s| s.post_conv.is_some())
                || ![mixer, ffn].iter().all(|s| matches!((scatter, &s.output),
                    (false, OutputForm::Residual) | (true, OutputForm::Scatter)))
                || !matches!(ffn.op, Operator::DenseFfn(_) | Operator::RoutedFfn(_))
            {
                return Err(format!("stage layer {idx} has unsupported residual or feed-forward state"));
            }
            let paired = &dec.blocks[idx % half].sublayers;
            let compatible = match (&mixer.op, &paired[0].op) {
                (Operator::Attention(a), Operator::Attention(b)) => {
                    a.heads == b.heads && a.kv_heads == b.kv_heads && a.width == b.width
                        && a.history.len() == 1 && b.history.len() == 1
                        && match (&a.history[0].reads, &b.history[0].reads) {
                            (HistoryReads::Visible, HistoryReads::Visible) => true,
                            (HistoryReads::Selected(Selection::Own(x)), HistoryReads::Selected(Selection::Own(y))) =>
                                matches!((&x.keys, &y.keys), (IndexerKeys::Pooled(p), IndexerKeys::Pooled(q))
                                    if p.rate == q.rate && x.width == y.width && x.heads == y.heads && x.top == y.top),
                            _ => false,
                        }
                        && matches!((&a.history[0].rows, &b.history[0].rows),
                            (HistoryRows::Own(RowProducer::Projected(x)), HistoryRows::Own(RowProducer::Projected(y)))
                            if x.domain == y.domain && x.key_conv.is_none() && x.value_conv.is_none())
                }
                (Operator::GatedDelta(a), Operator::GatedDelta(b)) => {
                    a.key_heads == b.key_heads && a.value_heads == b.value_heads && a.width == b.width
                        && a.convolution_width == b.convolution_width && a.head_mapping == b.head_mapping
                }
                _ => false,
            };
            if !compatible || std::mem::discriminant(&ffn.op) != std::mem::discriminant(&paired[1].op) {
                return Err(format!("stage layer {idx} has shared or incompatible history, recurrent state or FFN"));
            }
        }
        Ok(Self { half })
    }

    pub fn layers_per_rank(self) -> usize {
        self.half
    }

    pub fn layers(self, rank: usize) -> Result<Range<usize>, String> {
        match rank {
            0 => Ok(0..self.half),
            1 => Ok(self.half..self.half * 2),
            _ => Err(format!("invalid decoder stage {rank}")),
        }
    }

    /// Slice the definition *before* ExecutionPlanner::prepare. Reconstructing
    /// a sliced load from a full draft would leave stale bank layer offsets,
    /// recurrent component ordinals and role indices on stage 1.
    pub fn rank_definition(
        self,
        def: &ModelDefinition,
        rank: usize,
    ) -> Result<ModelDefinition, String> {
        if def.decoder.blocks.len() != 2 * self.half {
            return Err("stage layout and decoder length disagree".into());
        }
        let layers = self.layers(rank)?;
        let mut local = def.clone();
        local.decoder.blocks.truncate(layers.end);
        local.decoder.blocks.drain(..layers.start);
        if rank != 0 {
            local.vision = None;
            local.head = None;
            local.draft = None;
        }
        local.validate().map_err(|e| format!("invalid decoder stage {rank}: {e}"))?;
        Ok(local)
    }

    /// Keep the placement's device selection and LM-head partition, replacing
    /// all per-layer tensor and expert ownership. A rank holds only its own
    /// blocks, so full_model_resident must remain false.
    pub fn configure_plan(self, plan: &mut MeshShardPlan) -> Result<(), String> {
        if plan.rank_count() != 2 || plan.stage_layout.is_some() {
            return Err("expected an unmodified two-rank placement for layer stages".into());
        }
        plan.stage_layout = Some(self);
        plan.decode_active_ranks = vec![0, 1];
        plan.prefill_active_ranks = vec![0, 1];
        plan.full_model_overlap_funded = false;
        plan.replicated_kv_on_rank_0 = false;
        let full = |size| IndexRange::new(0, size);
        for r in &mut plan.ranks {
            r.full_model_resident = false;
            r.owns_drafter = r.rank == 0;
            r.attention.q_heads = full(plan.total_q_heads);
            r.attention.kv_heads = full(plan.total_kv_heads);
            r.attention.replicated_kv_on_rank_0 = false;
            r.attention.kv_replicated = false;
            r.ffn.exclusive = full(plan.total_ffn_intermediate);
            r.ffn.resident = r.ffn.exclusive;
            r.ffn.overlap_bytes = 0;
            let range = self.layers(r.rank)?;
            r.layer_attention = std::mem::take(&mut r.layer_attention).into_iter()
                .filter(|((block, _, _), _)| range.contains(&(*block as usize)))
                .map(|((block, sub, branch), mut layer)| {
                    layer.q_heads = full(layer.total_q_heads);
                    layer.kv_heads = full(layer.total_kv_heads);
                    ((block - range.start as u32, sub, branch), layer)
                }).collect();
            r.layer_dense_ffn = std::mem::take(&mut r.layer_dense_ffn).into_iter()
                .filter(|((block, _, _), _)| range.contains(&(*block as usize)))
                .map(|((block, sub, branch), mut layer)| {
                    layer.intermediate = full(layer.total_intermediate);
                    ((block - range.start as u32, sub, branch), layer)
                }).collect();
            if let Some(rec) = &mut r.recurrent {
                rec.key_heads = full(rec.total_key_heads);
                rec.value_heads = full(rec.total_value_heads);
                rec.sharded = false;
            }
            if let Some(exp) = &mut r.expert {
                exp.intermediate = full(exp.total_intermediate);
                exp.shared_intermediate = exp.total_shared_intermediate.map(full);
                exp.owned_experts = None;
                exp.owns_shared = true;
                exp.sharded = false;
                // This flag enables inter-rank expert masking. A local
                // ExpertBank still streams when selected by plan_banked.
                exp.streamed_bank = false;
            }
        }
        self.validate_plan(plan)
    }

    pub(crate) fn validate_plan(self, plan: &MeshShardPlan) -> Result<(), String> {
        if plan.stage_layout != Some(self) || plan.rank_count() != 2
            || plan.decode_active_ranks != [0, 1] || plan.prefill_active_ranks != [0, 1]
            || plan.ranks[0].device_index == plan.ranks[1].device_index
        {
            return Err("both decoder stages must participate in every pass on distinct devices".into());
        }
        let mut cursor = 0;
        for (rank, r) in plan.ranks.iter().enumerate() {
            if r.rank != rank || r.full_model_resident || r.owns_drafter != (rank == 0)
                || r.attention.q_heads != IndexRange::new(0, plan.total_q_heads)
                || r.attention.kv_heads != IndexRange::new(0, plan.total_kv_heads)
                || r.ffn.resident != IndexRange::new(0, plan.total_ffn_intermediate)
                || r.recurrent.as_ref().is_some_and(|s| s.sharded)
                || r.expert.as_ref().is_some_and(|e| e.sharded || e.streamed_bank
                    || e.owned_experts.is_some() || !e.owns_shared)
            {
                return Err(format!("stage {rank} contains a residual tensor or expert partition"));
            }
            if r.vocab.range.start != cursor || r.vocab.range.end < cursor {
                return Err(format!("stage {rank} vocabulary coverage is discontinuous"));
            }
            cursor = r.vocab.range.end;
        }
        if cursor != plan.total_vocab {
            return Err("stage readout does not cover the full vocabulary".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::fixtures::{descriptor, qwen4exp_fixture_definition_of, with_mtp_head};
    use magnitude_family_contracts::{
        Candidates, HeadNorm, HeadWeights, Indexer, IndexerInput, IndexerQuery, Pool,
        PoolNorm, PooledRows, RmsNorm, RowRounding,
    };
    use magnitude_state::{KvCodec, ModelStateLayout};

    #[test]
    fn mesh_r5_qwen4exp_asymmetric_ngram_uses_only_its_local_recurrent_window() {
        let mut def = with_mtp_head(qwen4exp_fixture_definition_of(1, 4));
        let hidden = def.decoder.hidden;
        let mut delta = def.decoder.blocks[0].clone();
        let ngram = delta.sublayers.pop().unwrap();
        let mut attention = def.decoder.blocks[1].clone();
        let Operator::Attention(a) = &mut attention.sublayers[0].op else { unreachable!() };
        let width = a.width;
        let norm = |name| RmsNorm { weight: descriptor(name, &[width]), epsilon: 1e-6 };
        a.history[0].reads = HistoryReads::Selected(Selection::Own(Box::new(Indexer {
            heads: 2,
            width,
            query: IndexerQuery {
                input: IndexerInput::Hidden,
                pre_norm: None,
                projection: descriptor("qsa.q", &[2 * width, hidden]),
                norm: HeadNorm::Rms(norm("qsa.q_norm")),
                rounding: RowRounding::None,
            },
            keys: IndexerKeys::Pooled(PooledRows {
                rate: 4,
                projection: descriptor("qsa.k", &[width, hidden]),
                pool: Pool::Mean,
                norm: PoolNorm::Pooled(norm("qsa.k_norm")),
                rounding: RowRounding::None,
            }),
            head_weights: HeadWeights::Uniform,
            scale: 1.0 / (width as f64).sqrt(),
            top: 2,
            candidates: Candidates::All,
        })));
        def.decoder.blocks = (0..48).map(|i| {
            if i % 4 == 3 { attention.clone() } else { delta.clone() }
        }).collect();
        def.decoder.blocks[0].sublayers.push(ngram);
        def.decoder.context_limit = 131072;
        let layout = StageLayout::from_definition(&def, 2).unwrap();
        let first = layout.rank_definition(&def, 0).unwrap();
        let last = layout.rank_definition(&def, 1).unwrap();
        assert!(first.head.is_some() && last.head.is_none());
        assert_eq!(first.decoder.blocks[0].sublayers.len(), 3);
        assert!(last.decoder.blocks.iter().all(|b| b.sublayers.len() == 2));
        let state = |d: &ModelDefinition| ModelStateLayout::derive(&d.decoder, &[], KvCodec::Dense, 3).unwrap();
        let (a, b, whole) = (state(&first), state(&last), state(&def));
        assert_eq!(a.target_history, b.target_history);
        // The n-gram adds both a convolution history and a token-ID window.
        assert_eq!(a.target_recurrent.len(), 18 * 3 + 2);
        assert_eq!(b.target_recurrent.len(), 18 * 3);
        assert_eq!([a.target_recurrent, b.target_recurrent].concat(), whole.target_recurrent);
    }
}
