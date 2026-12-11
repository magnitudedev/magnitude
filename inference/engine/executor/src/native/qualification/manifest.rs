//! Complete ordered executable manifest collector for [`QualificationReceipt`].
//!
//! Every kernel container in [`AttestedPrograms`] is walked using **exhaustive
//! struct/enum destructuring** (EP3: correct by construction) so adding any new
//! executable field anywhere in the attested catalog fails to compile until it
//! is hashed into the qualification manifest.

use super::super::attestation::{
    AttestedDraft, AttestedDrafter, AttestedFeedForward, AttestedHead, AttestedHeadBlock,
    AttestedImport, AttestedMixer, AttestedPrograms, AttestedSharedHead, AttestedState,
    AttestedTarget, AttestedTargetBlock, AttestedVision,
};
use super::super::draft::{
    AttestedConvolved, AttestedCorrector, AttestedDraftStreams, AttestedSelector,
    ConvolvedGateUpKernels, ConvolvedLayerKernels, ConvolvedQkvKernels, CorrectorLayerKernels,
    DraftBlockKernels, MarkovKernels,
};
use super::super::head::ShortlistReadoutKernels;
use super::super::readout::ProjectionKernels;
use super::super::shared_head::ClusteredReadoutKernels;
use super::super::target::{
    AttentionHistoryKernels, AttentionKernels, BankCombine, BankExpansionPart, BankRouteKernels,
    BankSite, CandidateKernels, DenseDecodeKernels, DenseExpansionKernel, DenseKernels,
    DevicePlacement, ExpertBankKernels, ExpertKernels, ExpertOutputNormKernels,
    GatedPostNormKernels, GeneralRoutedKernels, GeneralRoutedTailKernel, IndexerKernels,
    KimiKernels, LowRankQueryKernels, MixSiteKernels, MixingKernels, NGramKernels,
    NGramOutputKernel, ParallelKernels, PerLayerEntryKernels, PerLayerKernels, PickedKernels,
    PoolKernel, PooledKernels, PostNormKernels, ProgressiveReadoutKernels, RangedKernels,
    ReadoutHeadKernels, ReadoutKernels, RecurrentFormKernels, RecurrentKernels,
    RecurrentStepKernels, RoutedDecodeKernels, RoutedKernels, SelectedPrefillKernel,
    SelectionKernels, SelectionKeyKernels, ShortConvKernels, SinkhornKernels, StateSpaceKernels,
    StreamsKernels, SublayerOutput, TableConversion, TapKernels,
};
use super::super::vision::VisionKernels;
use crate::kernel_cache::QualificationManifestEntry;
use seismic::{Entry, NativeKernel};
use std::collections::HashMap;
use std::fmt::Debug;

struct ManifestCollector<'a> {
    out: &'a mut Vec<QualificationManifestEntry>,
}

impl<'a> ManifestCollector<'a> {
    fn push_kernel<E: Entry>(&mut self, slot: impl Into<String>, kernel: &NativeKernel<E>) {
        self.out.push(QualificationManifestEntry {
            slot: slot.into(),
            artifact: kernel.artifact_execution_digest().to_owned(),
        });
    }

    fn push_opt_kernel<E: Entry>(&mut self, slot: &str, kernel: Option<&NativeKernel<E>>) {
        if let Some(k) = kernel {
            self.push_kernel(slot, k);
        }
    }

    fn push_ranged<E: Entry>(&mut self, slot: &str, ranged: &RangedKernels<E>) {
        for (range, kernel) in ranged.parts() {
            self.push_kernel(format!("{slot}[{}..{}]", range.start, range.end), kernel);
        }
    }

    fn push_opt_ranged<E: Entry>(&mut self, slot: &str, ranged: Option<&RangedKernels<E>>) {
        if let Some(r) = ranged {
            self.push_ranged(slot, r);
        }
    }

    fn push_map_ordered<K: Debug, V>(
        &mut self,
        slot: &str,
        map: &HashMap<K, V>,
        mut visit: impl FnMut(&mut Self, String, &V),
    ) {
        let mut entries: Vec<(String, &V)> = map
            .iter()
            .map(|(k, v)| (format!("{slot}[{k:?}]"), v))
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        for (key_slot, value) in entries {
            visit(self, key_slot, value);
        }
    }

    fn visit_programs(&mut self, programs: &AttestedPrograms) {
        {
            let imports = programs.imports.borrow();
            for (idx, (slot, handle)) in imports.iter().enumerate() {
                match handle {
                    AttestedImport::Dense(k) => {
                        self.push_kernel(format!("imports[{idx}].dense({slot:?})"), k);
                    }
                    AttestedImport::Repack { repack, bound } => {
                        self.push_kernel(format!("imports[{idx}].repack({slot:?})"), repack);
                        self.push_opt_kernel(
                            &format!("imports[{idx}].bound({slot:?})"),
                            bound.as_ref(),
                        );
                    }
                }
            }
        }
        self.visit_target("target", &programs.target);
        if let Some(drafter) = &programs.drafter {
            match drafter {
                AttestedDrafter::Head(h) => self.visit_head("drafter.head", h),
                AttestedDrafter::SharedHead(sh) => self.visit_shared_head("drafter.shared_head", sh),
                AttestedDrafter::Draft(d) => self.visit_draft("drafter.draft", d),
            }
        }
        if let Some(vision) = &programs.vision {
            let AttestedVision { kernels } = vision;
            self.visit_vision("vision", kernels);
        }
        self.visit_state("state", &programs.state);
        self.push_opt_kernel("notice", programs.notice.as_ref());
    }

    fn visit_target(&mut self, prefix: &str, target: &AttestedTarget) {
        let AttestedTarget {
            residual_features,
            embedding,
            entry_norm,
            blocks,
            readout,
            features,
            shape,
            sample,
            token_copy,
            taps,
            per_layer,
            attention_rel_bias,
            block_attn_res_projects,
            block_attn_res_segments,
        } = target;
        self.push_opt_kernel(
            &format!("{prefix}.residual_features"),
            residual_features.as_ref(),
        );
        self.push_kernel(format!("{prefix}.embedding"), embedding);
        self.push_opt_kernel(&format!("{prefix}.entry_norm"), entry_norm.as_ref());
        for (i, block) in blocks.iter().enumerate() {
            self.visit_target_block(&format!("{prefix}.blocks[{i}]"), block);
        }
        self.visit_readout(&format!("{prefix}.readout"), readout);
        self.push_opt_kernel(&format!("{prefix}.features"), features.as_ref());
        self.push_kernel(format!("{prefix}.shape"), shape);
        self.push_kernel(format!("{prefix}.sample"), sample);
        self.push_opt_kernel(&format!("{prefix}.token_copy"), token_copy.as_ref());
        if let Some(t) = taps {
            self.visit_taps(&format!("{prefix}.taps"), t);
        }
        if let Some(pl) = per_layer {
            self.visit_per_layer_entry(&format!("{prefix}.per_layer"), pl);
        }
        self.push_opt_kernel(
            &format!("{prefix}.attention_rel_bias"),
            attention_rel_bias.as_ref(),
        );
        self.push_map_ordered(
            &format!("{prefix}.block_attn_res_projects"),
            block_attn_res_projects,
            |this, slot, r| this.push_ranged(&slot, r),
        );
        self.push_map_ordered(
            &format!("{prefix}.block_attn_res_segments"),
            block_attn_res_segments,
            |this, slot, r| this.push_ranged(&slot, r),
        );
    }

    fn visit_target_block(&mut self, prefix: &str, block: &AttestedTargetBlock) {
        let AttestedTargetBlock {
            mixer,
            feed_forward,
            output_scales: _,
            per_layer,
            streams,
            ngram,
            bank,
            site_refused: _,
        } = block;
        self.visit_mixer(&format!("{prefix}.mixer"), mixer);
        if let Some(ffn) = feed_forward {
            self.visit_ffn(&format!("{prefix}.ffn"), ffn);
        }
        if let Some(pl) = per_layer {
            self.visit_per_layer(&format!("{prefix}.per_layer"), pl);
        }
        if let Some(s) = streams {
            self.visit_streams(&format!("{prefix}.streams"), s);
        }
        if let Some(ng) = ngram {
            self.visit_ngram(&format!("{prefix}.ngram"), ng);
        }
        if let Some(b) = bank {
            self.visit_bank(&format!("{prefix}.bank"), b);
        }
    }

    fn visit_mixer(&mut self, prefix: &str, mixer: &AttestedMixer) {
        match mixer {
            AttestedMixer::Attention(a) => self.visit_attention(&format!("{prefix}.attention"), a),
            AttestedMixer::BlockAttention => {}
            AttestedMixer::Recurrent(r) => self.visit_recurrent(&format!("{prefix}.recurrent"), r),
            AttestedMixer::StateSpace(s) => self.visit_state_space(&format!("{prefix}.ssm"), s),
            AttestedMixer::ShortConv(sc) => {
                self.visit_short_conv(&format!("{prefix}.short_conv"), sc)
            }
        }
    }

    fn visit_ffn(&mut self, prefix: &str, ffn: &AttestedFeedForward) {
        match ffn {
            AttestedFeedForward::Dense(d) => self.visit_dense(&format!("{prefix}.dense"), d),
            AttestedFeedForward::Routed(r) => self.visit_routed(&format!("{prefix}.routed"), r),
            AttestedFeedForward::GeneralRouted(g) => {
                self.visit_general_routed(&format!("{prefix}.general_routed"), g)
            }
            AttestedFeedForward::Parallel(p) => {
                self.visit_parallel(&format!("{prefix}.parallel"), p)
            }
        }
    }

    fn visit_attention(&mut self, prefix: &str, attn: &AttentionKernels) {
        let AttentionKernels {
            codec: _,
            project,
            history,
            output,
            grouped,
            absorbed,
            selection,
            low_rank_query,
            picked,
        } = attn;
        self.push_ranged(&format!("{prefix}.project"), project);
        match history {
            AttentionHistoryKernels::Dense {
                append,
                decode,
                prefill,
            } => {
                self.push_kernel(format!("{prefix}.history.dense.append"), append);
                match decode {
                    DenseDecodeKernels::Decode(k) => {
                        self.push_kernel(format!("{prefix}.history.dense.decode"), k);
                    }
                    DenseDecodeKernels::Prefill(k) => {
                        self.push_kernel(format!("{prefix}.history.dense.decode_prefill"), k);
                    }
                }
                self.push_kernel(format!("{prefix}.history.dense.prefill"), prefill);
            }
            AttentionHistoryKernels::AffineK8V4 {
                append,
                decode,
                prefill,
                prefill_listed,
            } => {
                self.push_kernel(format!("{prefix}.history.k8v4.append"), append);
                self.push_ranged(&format!("{prefix}.history.k8v4.decode"), decode);
                self.push_kernel(format!("{prefix}.history.k8v4.prefill"), prefill);
                self.push_opt_kernel(
                    &format!("{prefix}.history.k8v4.prefill_listed"),
                    prefill_listed.as_ref(),
                );
            }
        }
        self.visit_sublayer_output(&format!("{prefix}.output"), output, |this, slot, r| {
            this.push_ranged(&slot, r)
        });
        self.push_opt_ranged(&format!("{prefix}.grouped"), grouped.as_ref());
        self.push_opt_ranged(&format!("{prefix}.absorbed"), absorbed.as_ref());
        if let Some(sel) = selection {
            self.visit_selection(&format!("{prefix}.selection"), sel);
        }
        if let Some(lrq) = low_rank_query {
            let LowRankQueryKernels { widen, project } = lrq;
            self.push_kernel(format!("{prefix}.low_rank_query.widen"), widen);
            self.push_ranged(&format!("{prefix}.low_rank_query.project"), project);
        }
        if let Some(p) = picked {
            let PickedKernels { rows, indexer } = p;
            if let Some(r) = rows {
                let PooledKernels {
                    project,
                    widen,
                    pool,
                    key_project,
                    keys,
                } = r;
                self.push_ranged(&format!("{prefix}.picked.rows.project"), project);
                self.push_opt_kernel(&format!("{prefix}.picked.rows.widen"), widen.as_ref());
                match pool {
                    PoolKernel::Grouped(k) => {
                        self.push_kernel(format!("{prefix}.picked.rows.pool.grouped"), k)
                    }
                    PoolKernel::Identity(k) => {
                        self.push_kernel(format!("{prefix}.picked.rows.pool.identity"), k)
                    }
                }
                self.push_ranged(&format!("{prefix}.picked.rows.key_project"), key_project);
                self.push_kernel(format!("{prefix}.picked.rows.keys"), keys);
            }
            self.visit_indexer(&format!("{prefix}.picked.indexer"), indexer);
        }
    }

    fn visit_selection(&mut self, prefix: &str, sel: &SelectionKernels) {
        let SelectionKernels {
            keys,
            indexer,
            reads,
            rows,
            unit_segments,
            prefill,
        } = sel;
        let SelectionKeyKernels { project, pool } = keys;
        self.push_opt_ranged(&format!("{prefix}.keys.project"), project.as_ref());
        self.push_kernel(format!("{prefix}.keys.pool"), pool);
        self.visit_indexer(&format!("{prefix}.indexer"), indexer);
        self.push_kernel(format!("{prefix}.reads"), reads);
        self.push_kernel(format!("{prefix}.rows"), rows);
        self.push_opt_kernel(&format!("{prefix}.unit_segments"), unit_segments.as_ref());
        match prefill {
            SelectedPrefillKernel::Dense(k) => {
                self.push_kernel(format!("{prefix}.prefill.dense"), k);
            }
            SelectedPrefillKernel::AffineK8V4 {
                prefill,
                prefill_listed,
            } => {
                self.push_kernel(format!("{prefix}.prefill.k8v4"), prefill);
                self.push_opt_kernel(
                    &format!("{prefix}.prefill.k8v4_listed"),
                    prefill_listed.as_ref(),
                );
            }
        }
    }

    fn visit_indexer(&mut self, prefix: &str, idx: &IndexerKernels) {
        let IndexerKernels {
            query_project,
            weights_project,
            score,
            topk,
            candidates,
        } = idx;
        self.push_opt_ranged(&format!("{prefix}.query_project"), query_project.as_ref());
        self.push_opt_ranged(
            &format!("{prefix}.weights_project"),
            weights_project.as_ref(),
        );
        self.push_kernel(format!("{prefix}.score"), score);
        self.push_kernel(format!("{prefix}.topk"), topk);
        if let Some(c) = candidates {
            let CandidateKernels { blocks, rows } = c;
            self.push_kernel(format!("{prefix}.candidates.blocks"), blocks);
            self.push_kernel(format!("{prefix}.candidates.rows"), rows);
        }
    }

    fn visit_sublayer_output<K>(
        &mut self,
        prefix: &str,
        out: &SublayerOutput<K>,
        visit_residual: impl FnOnce(&mut Self, String, &K),
    ) {
        match out {
            SublayerOutput::Residual(k) => visit_residual(self, format!("{prefix}.residual"), k),
            SublayerOutput::PostNorm(pn) => self.visit_post_norm(&format!("{prefix}.post_norm"), pn),
            SublayerOutput::GatedPostNorm(gpn) => {
                let GatedPostNormKernels { project, residual } = gpn;
                self.push_ranged(&format!("{prefix}.gated_post_norm.project"), project);
                self.push_kernel(format!("{prefix}.gated_post_norm.residual"), residual);
            }
        }
    }

    fn visit_post_norm(&mut self, prefix: &str, pn: &PostNormKernels) {
        let PostNormKernels { project, residual } = pn;
        self.push_ranged(&format!("{prefix}.project"), project);
        self.push_kernel(format!("{prefix}.residual"), residual);
    }

    fn visit_recurrent(&mut self, prefix: &str, r: &RecurrentKernels) {
        let RecurrentKernels { form, output } = r;
        match form {
            RecurrentFormKernels::Gated {
                project,
                step,
                chunk,
            } => {
                self.push_ranged(&format!("{prefix}.gated.project"), project);
                match step {
                    RecurrentStepKernels::Step(k) => {
                        self.push_kernel(format!("{prefix}.gated.step"), k);
                    }
                    RecurrentStepKernels::Convolved { project, step } => {
                        self.push_ranged(&format!("{prefix}.gated.convolved.project"), project);
                        self.push_kernel(format!("{prefix}.gated.convolved.step"), step);
                    }
                }
                self.push_kernel(format!("{prefix}.gated.chunk"), chunk);
            }
            RecurrentFormKernels::Kimi(k) => {
                let KimiKernels {
                    project,
                    gate_up,
                    alpha_up,
                    step,
                    chunk,
                } = k;
                self.push_ranged(&format!("{prefix}.kimi.project"), project);
                self.push_ranged(&format!("{prefix}.kimi.gate_up"), gate_up);
                self.push_ranged(&format!("{prefix}.kimi.alpha_up"), alpha_up);
                self.push_kernel(format!("{prefix}.kimi.step"), step);
                self.push_kernel(format!("{prefix}.kimi.chunk"), chunk);
            }
        }
        self.push_ranged(&format!("{prefix}.output"), output);
    }

    fn visit_state_space(&mut self, prefix: &str, s: &StateSpaceKernels) {
        let StateSpaceKernels {
            project,
            step,
            chunk,
            gate,
            output,
        } = s;
        self.push_ranged(&format!("{prefix}.project"), project);
        self.push_kernel(format!("{prefix}.step"), step);
        self.push_kernel(format!("{prefix}.chunk"), chunk);
        self.push_kernel(format!("{prefix}.gate"), gate);
        self.push_ranged(&format!("{prefix}.output"), output);
    }

    fn visit_short_conv(&mut self, prefix: &str, sc: &ShortConvKernels) {
        let ShortConvKernels {
            project,
            rows,
            output,
        } = sc;
        self.push_ranged(&format!("{prefix}.project"), project);
        self.push_kernel(format!("{prefix}.rows"), rows);
        self.visit_sublayer_output(&format!("{prefix}.output"), output, |this, slot, r| {
            this.push_ranged(&slot, r)
        });
    }

    fn visit_dense_expansion(&mut self, prefix: &str, exp: &DenseExpansionKernel) {
        match exp {
            DenseExpansionKernel::Gated(r) => self.push_ranged(&format!("{prefix}.gated"), r),
            DenseExpansionKernel::Plain(r) => self.push_ranged(&format!("{prefix}.plain"), r),
        }
    }

    fn visit_dense(&mut self, prefix: &str, d: &DenseKernels) {
        let DenseKernels { expand, output } = d;
        self.visit_dense_expansion(&format!("{prefix}.expand"), expand);
        self.visit_sublayer_output(&format!("{prefix}.output"), output, |this, slot, r| {
            this.push_ranged(&slot, r)
        });
    }

    fn visit_routed(&mut self, prefix: &str, r: &RoutedKernels) {
        let RoutedKernels {
            route,
            decode,
            output,
            operand_norm: _,
            group,
            experts,
            combine,
        } = r;
        self.push_kernel(format!("{prefix}.route"), route);
        match decode {
            RoutedDecodeKernels::Expand(r) => {
                self.push_ranged(&format!("{prefix}.decode.expand"), r);
            }
            RoutedDecodeKernels::SharedRoute { route, choices } => {
                self.push_ranged(&format!("{prefix}.decode.shared_route.route"), route);
                self.push_ranged(&format!("{prefix}.decode.shared_route.choices"), choices);
            }
        }
        self.push_ranged(&format!("{prefix}.output"), output);
        self.push_kernel(format!("{prefix}.group"), group);
        self.push_ranged(&format!("{prefix}.experts"), experts);
        self.push_ranged(&format!("{prefix}.combine"), combine);
    }

    fn visit_general_routed(&mut self, prefix: &str, g: &GeneralRoutedKernels) {
        let GeneralRoutedKernels {
            select,
            experts,
            down,
            group,
            scatter,
            shared,
            latent,
            expert_norm,
            rht,
            tail,
        } = g;
        self.push_kernel(format!("{prefix}.select"), select);
        match experts {
            ExpertKernels::Gated { decode, grouped } => {
                self.push_ranged(&format!("{prefix}.experts.gated.decode"), decode);
                self.push_ranged(&format!("{prefix}.experts.gated.grouped"), grouped);
            }
            ExpertKernels::Plain { decode, grouped } => {
                self.push_ranged(&format!("{prefix}.experts.plain.decode"), decode);
                self.push_ranged(&format!("{prefix}.experts.plain.grouped"), grouped);
            }
        }
        self.push_ranged(&format!("{prefix}.down"), down);
        self.push_kernel(format!("{prefix}.group"), group);
        self.push_kernel(format!("{prefix}.scatter"), scatter);
        if let Some((exp, out)) = shared {
            self.visit_dense_expansion(&format!("{prefix}.shared.expand"), exp);
            self.visit_sublayer_output(&format!("{prefix}.shared.output"), out, |this, slot, r| {
                this.push_ranged(&slot, r)
            });
        }
        if let Some((down_p, up_p)) = latent {
            self.push_ranged(&format!("{prefix}.latent.down"), down_p);
            self.push_ranged(&format!("{prefix}.latent.up"), up_p);
        }
        if let Some(en) = expert_norm {
            let ExpertOutputNormKernels {
                norm,
                project,
                combine,
            } = en;
            self.push_kernel(format!("{prefix}.expert_norm.norm"), norm);
            self.push_ranged(&format!("{prefix}.expert_norm.project"), project);
            self.push_kernel(format!("{prefix}.expert_norm.combine"), combine);
        }
        self.push_opt_kernel(&format!("{prefix}.rht"), rht.as_ref());
        if let Some(t) = tail {
            match t {
                GeneralRoutedTailKernel::PostNorm(k) => {
                    self.push_kernel(format!("{prefix}.tail.post_norm"), k)
                }
                GeneralRoutedTailKernel::GatedPostNorm(k) => {
                    self.push_kernel(format!("{prefix}.tail.gated_post_norm"), k)
                }
            }
        }
    }

    fn visit_parallel(&mut self, prefix: &str, p: &ParallelKernels) {
        let ParallelKernels {
            expand,
            down,
            routed,
            tail,
        } = p;
        self.push_ranged(&format!("{prefix}.expand"), expand);
        self.push_ranged(&format!("{prefix}.down"), down);
        self.visit_general_routed(&format!("{prefix}.routed"), routed);
        self.push_kernel(format!("{prefix}.tail"), tail);
    }

    fn visit_per_layer_entry(&mut self, prefix: &str, pl: &PerLayerEntryKernels) {
        let PerLayerEntryKernels {
            round,
            project,
            table,
            inputs,
            copy,
        } = pl;
        self.push_kernel(format!("{prefix}.round"), round);
        self.push_ranged(&format!("{prefix}.project"), project);
        match table {
            TableConversion::Dense(k) => self.push_kernel(format!("{prefix}.table.dense"), k),
            TableConversion::Repack(k) => self.push_kernel(format!("{prefix}.table.repack"), k),
        }
        self.push_kernel(format!("{prefix}.inputs"), inputs);
        self.push_kernel(format!("{prefix}.copy"), copy);
    }

    fn visit_per_layer(&mut self, prefix: &str, pl: &PerLayerKernels) {
        let PerLayerKernels { gate, output } = pl;
        self.push_ranged(&format!("{prefix}.gate"), gate);
        self.visit_post_norm(&format!("{prefix}.output"), output);
    }

    fn visit_taps(&mut self, prefix: &str, taps: &TapKernels) {
        let TapKernels {
            tap,
            collapse,
            fusion,
            features,
        } = taps;
        self.push_kernel(format!("{prefix}.tap"), tap);
        self.push_opt_kernel(&format!("{prefix}.collapse"), collapse.as_ref());
        self.push_ranged(&format!("{prefix}.fusion"), fusion);
        self.push_kernel(format!("{prefix}.features"), features);
    }

    fn visit_streams(&mut self, prefix: &str, s: &StreamsKernels) {
        let StreamsKernels { mixing, repeat } = s;
        match mixing {
            MixingKernels::LowRank(sites) => {
                let crate::operators::streams::Sites {
                    mixer,
                    feed_forward,
                    exit,
                } = sites;
                self.visit_mix_site(&format!("{prefix}.low_rank.mixer"), mixer);
                if let Some(ffn) = feed_forward {
                    self.visit_mix_site(&format!("{prefix}.low_rank.ffn"), ffn);
                }
                if let Some(ex) = exit {
                    self.visit_mix_site(&format!("{prefix}.low_rank.exit"), ex);
                }
            }
            MixingKernels::Sinkhorn(sh) => {
                self.visit_sinkhorn(&format!("{prefix}.sinkhorn"), sh);
            }
        }
        self.push_kernel(format!("{prefix}.repeat"), repeat);
    }

    fn visit_mix_site(&mut self, prefix: &str, ms: &MixSiteKernels) {
        let MixSiteKernels { down, up } = ms;
        self.push_ranged(&format!("{prefix}.down"), down);
        self.push_ranged(&format!("{prefix}.up"), up);
    }

    fn visit_sinkhorn(&mut self, prefix: &str, sh: &SinkhornKernels) {
        let SinkhornKernels {
            site,
            collapse,
            join,
        } = sh;
        self.push_kernel(format!("{prefix}.site"), site);
        self.push_kernel(format!("{prefix}.collapse"), collapse);
        self.push_kernel(format!("{prefix}.join"), join);
    }

    fn visit_ngram(&mut self, prefix: &str, ng: &NGramKernels) {
        let NGramKernels {
            rows,
            stored,
            key,
            value,
            gate,
            output,
        } = ng;
        self.push_kernel(format!("{prefix}.rows"), rows);
        self.push_kernel(format!("{prefix}.stored"), stored);
        self.push_ranged(&format!("{prefix}.key"), key);
        self.push_ranged(&format!("{prefix}.value"), value);
        self.push_kernel(format!("{prefix}.gate"), gate);
        match output {
            NGramOutputKernel::Add(k) => self.push_kernel(format!("{prefix}.output.add"), k),
            NGramOutputKernel::Inject(k) => self.push_kernel(format!("{prefix}.output.inject"), k),
        }
    }

    fn visit_bank(&mut self, prefix: &str, bank: &ExpertBankKernels) {
        let ExpertBankKernels {
            route,
            land,
            step,
            scratch_request,
            round,
            scratch_grids,
            pass_map,
            placement,
            site,
            combine,
            expansion,
            stage_host,
        } = bank;
        match route {
            BankRouteKernels::Fused {
                activation: _,
                route,
            } => self.push_ranged(&format!("{prefix}.route.fused"), route),
            BankRouteKernels::General {
                activation: _,
                select,
            } => self.push_kernel(format!("{prefix}.route.general"), select),
        }
        self.push_kernel(format!("{prefix}.land"), land);
        self.push_kernel(format!("{prefix}.step"), step);
        self.push_kernel(format!("{prefix}.scratch_request"), scratch_request);
        self.push_kernel(format!("{prefix}.round"), round);
        self.push_kernel(format!("{prefix}.scratch_grids"), scratch_grids);
        self.push_kernel(format!("{prefix}.pass_map"), pass_map);
        let DevicePlacement {
            seed,
            seed_commit,
            list_grid,
        } = placement;
        let crate::planning::RecordTensors { gate, up, down } = seed;
        self.push_opt_kernel(&format!("{prefix}.placement.seed.gate"), gate.as_ref());
        self.push_kernel(format!("{prefix}.placement.seed.up"), up);
        self.push_kernel(format!("{prefix}.placement.seed.down"), down);
        self.push_kernel(format!("{prefix}.placement.seed_commit"), seed_commit);
        self.push_kernel(format!("{prefix}.placement.list_grid"), list_grid);
        if let Some(s) = site {
            let BankSite {
                request,
                form: _,
                admitted: _,
            } = s;
            self.push_kernel(format!("{prefix}.site.request"), request);
        }
        if let Some(c) = combine {
            match c {
                BankCombine::FusedInline(r) => {
                    self.push_ranged(&format!("{prefix}.combine.fused_inline"), r);
                }
                BankCombine::Fused { project, sited } => {
                    self.push_ranged(&format!("{prefix}.combine.fused.project"), project);
                    self.push_kernel(format!("{prefix}.combine.fused.sited"), sited);
                }
                BankCombine::General { project, sited } => {
                    self.push_ranged(&format!("{prefix}.combine.general.project"), project);
                    self.push_kernel(format!("{prefix}.combine.general.sited"), sited);
                }
            }
        }
        if let Some(exp) = expansion {
            match exp {
                BankExpansionPart::Gated(r) => {
                    self.push_ranged(&format!("{prefix}.expansion.gated"), r)
                }
                BankExpansionPart::Plain(r) => {
                    self.push_ranged(&format!("{prefix}.expansion.plain"), r)
                }
            }
        }
        self.push_opt_kernel(&format!("{prefix}.stage_host"), stage_host.as_ref());
    }

    fn visit_readout(&mut self, prefix: &str, r: &ReadoutKernels) {
        let ReadoutKernels { features, head } = r;
        self.push_kernel(format!("{prefix}.features"), features);
        self.visit_readout_head(&format!("{prefix}.head"), head);
    }

    fn visit_readout_head(&mut self, prefix: &str, h: &ReadoutHeadKernels) {
        match h {
            ReadoutHeadKernels::Packed { head, selected } => {
                self.push_ranged(&format!("{prefix}.packed.head"), head);
                self.push_ranged(&format!("{prefix}.packed.selected"), selected);
            }
            ReadoutHeadKernels::Qualified {
                packed,
                progressive,
            } => {
                self.visit_readout_head(&format!("{prefix}.qualified.packed"), packed);
                self.visit_progressive(&format!("{prefix}.qualified.progressive"), progressive);
            }
        }
    }

    fn visit_progressive(&mut self, prefix: &str, p: &ProgressiveReadoutKernels) {
        let ProgressiveReadoutKernels {
            depth: _,
            top,
            refine,
            exact,
            planes,
        } = p;
        self.push_kernel(format!("{prefix}.top"), top);
        self.push_kernel(format!("{prefix}.refine"), refine);
        self.push_kernel(format!("{prefix}.exact"), exact);
        self.push_kernel(format!("{prefix}.planes"), planes);
    }

    fn visit_projection(&mut self, prefix: &str, p: &ProjectionKernels) {
        match p {
            ProjectionKernels::RawPacked(r) => self.push_ranged(&format!("{prefix}.raw_packed"), r),
            ProjectionKernels::PreparedPacked(r) => {
                self.push_ranged(&format!("{prefix}.prepared_packed"), r)
            }
            ProjectionKernels::Qualified {
                packed,
                progressive,
            } => {
                self.visit_projection(&format!("{prefix}.qualified.packed"), packed);
                self.visit_progressive(&format!("{prefix}.qualified.progressive"), progressive);
            }
        }
    }

    fn visit_shortlist(&mut self, prefix: &str, s: &ShortlistReadoutKernels) {
        let ShortlistReadoutKernels {
            coarse,
            selection,
            rows,
            compact_select,
            placement,
        } = s;
        self.push_ranged(&format!("{prefix}.coarse"), coarse);
        self.push_kernel(format!("{prefix}.selection"), selection);
        self.push_kernel(format!("{prefix}.rows"), rows);
        self.push_kernel(format!("{prefix}.compact_select"), compact_select);
        self.push_kernel(format!("{prefix}.placement"), placement);
    }

    fn visit_clustered(&mut self, prefix: &str, c: &ClusteredReadoutKernels) {
        let ClusteredReadoutKernels {
            centroids,
            selection,
            rows,
            placement,
        } = c;
        self.push_ranged(&format!("{prefix}.centroids"), centroids);
        self.push_kernel(format!("{prefix}.selection"), selection);
        self.push_kernel(format!("{prefix}.rows"), rows);
        self.push_kernel(format!("{prefix}.placement"), placement);
    }

    fn visit_head(&mut self, prefix: &str, head: &AttestedHead) {
        let AttestedHead {
            blocks,
            shape,
            sample,
            confidence,
            chain,
        } = head;
        for (i, b) in blocks.iter().enumerate() {
            let AttestedHeadBlock {
                streams,
                copy,
                gather,
                binding: _,
                input,
                attention,
                priming_project,
                feed_forward,
                bank,
                features,
                logits,
                shortlist,
            } = b;
            let bp = format!("{prefix}.blocks[{i}]");
            if let Some(s) = streams {
                self.visit_streams(&format!("{bp}.streams"), s);
            }
            self.push_kernel(format!("{bp}.copy"), copy);
            self.push_kernel(format!("{bp}.gather"), gather);
            self.push_ranged(&format!("{bp}.input"), input);
            self.visit_attention(&format!("{bp}.attention"), attention);
            self.push_ranged(&format!("{bp}.priming_project"), priming_project);
            self.visit_ffn(&format!("{bp}.ffn"), feed_forward);
            if let Some(bk) = bank {
                self.visit_bank(&format!("{bp}.bank"), bk);
            }
            self.push_kernel(format!("{bp}.features"), features);
            self.visit_projection(&format!("{bp}.logits"), logits);
            if let Some(sl) = shortlist {
                self.visit_shortlist(&format!("{bp}.shortlist"), sl);
            }
        }
        self.push_kernel(format!("{prefix}.shape"), shape);
        self.push_kernel(format!("{prefix}.sample"), sample);
        self.push_kernel(format!("{prefix}.confidence"), confidence);
        self.push_opt_kernel(&format!("{prefix}.chain"), chain.as_ref());
    }

    fn visit_shared_head(&mut self, prefix: &str, sh: &AttestedSharedHead) {
        let AttestedSharedHead {
            embedding,
            join,
            input,
            blocks,
            features,
            projection,
            clustered,
            chain,
            shape,
            sample,
            confidence,
        } = sh;
        self.push_kernel(format!("{prefix}.embedding"), embedding);
        self.push_kernel(format!("{prefix}.join"), join);
        self.push_ranged(&format!("{prefix}.input"), input);
        for (i, b) in blocks.iter().enumerate() {
            self.visit_target_block(&format!("{prefix}.blocks[{i}]"), b);
        }
        self.push_kernel(format!("{prefix}.features"), features);
        self.visit_projection(&format!("{prefix}.projection"), projection);
        if let Some(c) = clustered {
            self.visit_clustered(&format!("{prefix}.clustered"), c);
        }
        self.push_ranged(&format!("{prefix}.chain"), chain);
        self.push_kernel(format!("{prefix}.shape"), shape);
        self.push_kernel(format!("{prefix}.sample"), sample);
        self.push_kernel(format!("{prefix}.confidence"), confidence);
    }

    fn visit_draft(&mut self, prefix: &str, d: &AttestedDraft) {
        let AttestedDraft {
            blocks,
            streams,
            embedding,
            entry_norm,
            head,
            shortlist_features,
            shortlist,
            shape,
            sample,
            confidence,
            widen,
            markov,
            convolved,
            selector,
            corrector,
        } = d;
        for (i, b) in blocks.iter().enumerate() {
            let DraftBlockKernels {
                attention,
                injection,
                feed_forward,
                bank,
            } = b;
            let bp = format!("{prefix}.blocks[{i}]");
            self.visit_attention(&format!("{bp}.attention"), attention);
            self.visit_attention(&format!("{bp}.injection"), injection);
            self.visit_ffn(&format!("{bp}.ffn"), feed_forward);
            if let Some(bk) = bank {
                self.visit_bank(&format!("{bp}.bank"), bk);
            }
        }
        if let Some(s) = streams {
            let AttestedDraftStreams { repeat, sinkhorn } = s;
            self.push_kernel(format!("{prefix}.streams.repeat"), repeat);
            self.visit_sinkhorn(&format!("{prefix}.streams.sinkhorn"), sinkhorn);
        }
        self.push_kernel(format!("{prefix}.embedding"), embedding);
        self.push_opt_kernel(&format!("{prefix}.entry_norm"), entry_norm.as_ref());
        self.visit_projection(&format!("{prefix}.head"), head);
        self.push_opt_kernel(
            &format!("{prefix}.shortlist_features"),
            shortlist_features.as_ref(),
        );
        if let Some(sl) = shortlist {
            self.visit_shortlist(&format!("{prefix}.shortlist"), sl);
        }
        self.push_kernel(format!("{prefix}.shape"), shape);
        self.push_kernel(format!("{prefix}.sample"), sample);
        self.push_kernel(format!("{prefix}.confidence"), confidence);
        self.push_kernel(format!("{prefix}.widen"), widen);
        if let Some(m) = markov {
            let MarkovKernels {
                embedding,
                projection,
            } = m;
            self.push_kernel(format!("{prefix}.markov.embedding"), embedding);
            self.push_ranged(&format!("{prefix}.markov.projection"), projection);
        }
        if let Some(conv) = convolved {
            let AttestedConvolved {
                layers,
                convolve_input,
                convolve_input_f32,
                convolve_residual,
                gated,
            } = conv;
            for (i, l) in layers.iter().enumerate() {
                let ConvolvedLayerKernels {
                    attention_norm,
                    attention_coefficients,
                    qkv,
                    output,
                    attention_residual_norm,
                    feed_forward_norm,
                    feed_forward_coefficients,
                    gate_up,
                    down,
                    feed_forward_residual_norm,
                } = l;
                let lp = format!("{prefix}.convolved.layers[{i}]");
                self.push_kernel(format!("{lp}.attention_norm"), attention_norm);
                self.push_ranged(
                    &format!("{lp}.attention_coefficients"),
                    attention_coefficients,
                );
                match qkv {
                    ConvolvedQkvKernels::Fused(r) => {
                        self.push_ranged(&format!("{lp}.qkv.fused"), r)
                    }
                    ConvolvedQkvKernels::Separate { query, key, value } => {
                        self.push_ranged(&format!("{lp}.qkv.query"), query);
                        self.push_ranged(&format!("{lp}.qkv.key"), key);
                        self.push_ranged(&format!("{lp}.qkv.value"), value);
                    }
                }
                self.push_ranged(&format!("{lp}.output"), output);
                self.push_kernel(
                    format!("{lp}.attention_residual_norm"),
                    attention_residual_norm,
                );
                self.push_kernel(format!("{lp}.feed_forward_norm"), feed_forward_norm);
                self.push_ranged(
                    &format!("{lp}.feed_forward_coefficients"),
                    feed_forward_coefficients,
                );
                match gate_up {
                    ConvolvedGateUpKernels::Expanded(r) => {
                        self.push_ranged(&format!("{lp}.gate_up.expanded"), r)
                    }
                    ConvolvedGateUpKernels::Separate { gate, up } => {
                        self.push_ranged(&format!("{lp}.gate_up.gate"), gate);
                        self.push_ranged(&format!("{lp}.gate_up.up"), up);
                    }
                }
                self.push_ranged(&format!("{lp}.down"), down);
                self.push_opt_kernel(
                    &format!("{lp}.feed_forward_residual_norm"),
                    feed_forward_residual_norm.as_ref(),
                );
            }
            self.push_kernel(format!("{prefix}.convolved.convolve_input"), convolve_input);
            self.push_kernel(
                format!("{prefix}.convolved.convolve_input_f32"),
                convolve_input_f32,
            );
            self.push_kernel(
                format!("{prefix}.convolved.convolve_residual"),
                convolve_residual,
            );
            self.push_kernel(format!("{prefix}.convolved.gated"), gated);
        }
        if let Some(sel) = selector {
            let AttestedSelector {
                features,
                hidden,
                top_k,
                successor,
                chain,
            } = sel;
            self.push_kernel(format!("{prefix}.selector.features"), features);
            self.push_ranged(&format!("{prefix}.selector.hidden"), hidden);
            self.push_kernel(format!("{prefix}.selector.top_k"), top_k);
            self.push_kernel(format!("{prefix}.selector.successor"), successor);
            self.push_kernel(format!("{prefix}.selector.chain"), chain);
        }
        if let Some(corr) = corrector {
            let AttestedCorrector {
                pass_norm,
                anchor_rows,
                top_k,
                features,
                feature_down,
                token,
                pass,
                nodes,
                context,
                context_bias,
                anchor_norm,
                attention,
                layers,
                output_norm,
                factors,
                factor_input,
                factor_activated,
                outgoing,
                incoming,
                anchor,
                unit,
                path,
            } = corr;
            self.push_kernel(format!("{prefix}.corrector.pass_norm"), pass_norm);
            self.push_kernel(format!("{prefix}.corrector.anchor_rows"), anchor_rows);
            self.push_kernel(format!("{prefix}.corrector.top_k"), top_k);
            self.push_kernel(format!("{prefix}.corrector.features"), features);
            self.push_ranged(&format!("{prefix}.corrector.feature_down"), feature_down);
            self.push_opt_ranged(&format!("{prefix}.corrector.token"), token.as_ref());
            self.push_ranged(&format!("{prefix}.corrector.pass"), pass);
            self.push_kernel(format!("{prefix}.corrector.nodes"), nodes);
            self.push_ranged(&format!("{prefix}.corrector.context"), context);
            self.push_kernel(format!("{prefix}.corrector.context_bias"), context_bias);
            self.push_kernel(format!("{prefix}.corrector.anchor_norm"), anchor_norm);
            self.push_kernel(format!("{prefix}.corrector.attention"), attention);
            for (i, l) in layers.iter().enumerate() {
                let CorrectorLayerKernels {
                    attention_norm,
                    attention_input,
                    attention_output,
                    attention_residual,
                    mlp_norm,
                    up,
                    activated,
                    down,
                    down_residual,
                } = l;
                let lp = format!("{prefix}.corrector.layers[{i}]");
                self.push_kernel(format!("{lp}.attention_norm"), attention_norm);
                self.push_ranged(&format!("{lp}.attention_input"), attention_input);
                self.push_ranged(&format!("{lp}.attention_output"), attention_output);
                self.push_kernel(format!("{lp}.attention_residual"), attention_residual);
                self.push_kernel(format!("{lp}.mlp_norm"), mlp_norm);
                self.push_ranged(&format!("{lp}.up"), up);
                self.push_kernel(format!("{lp}.activated"), activated);
                self.push_ranged(&format!("{lp}.down"), down);
                self.push_kernel(format!("{lp}.down_residual"), down_residual);
            }
            self.push_kernel(format!("{prefix}.corrector.output_norm"), output_norm);
            self.push_kernel(format!("{prefix}.corrector.factors"), factors);
            self.push_ranged(&format!("{prefix}.corrector.factor_input"), factor_input);
            self.push_kernel(
                format!("{prefix}.corrector.factor_activated"),
                factor_activated,
            );
            self.push_ranged(&format!("{prefix}.corrector.outgoing"), outgoing);
            self.push_ranged(&format!("{prefix}.corrector.incoming"), incoming);
            self.push_ranged(&format!("{prefix}.corrector.anchor"), anchor);
            self.push_kernel(format!("{prefix}.corrector.unit"), unit);
            self.push_kernel(format!("{prefix}.corrector.path"), path);
        }
    }

    fn visit_vision(&mut self, prefix: &str, v: &VisionKernels) {
        let VisionKernels {
            patch_stem,
            norm,
            linear,
            clamp,
            attention,
            gated_convolution,
            pool,
            position,
            post_norm,
            residual_add,
        } = v;
        self.push_map_ordered(&format!("{prefix}.patch_stem"), patch_stem, |this, s, r| {
            this.push_ranged(&s, r)
        });
        self.push_map_ordered(&format!("{prefix}.norm"), norm, |this, s, k| {
            this.push_kernel(s, k)
        });
        self.push_map_ordered(&format!("{prefix}.linear"), linear, |this, s, r| {
            this.push_ranged(&s, r)
        });
        self.push_map_ordered(&format!("{prefix}.clamp"), clamp, |this, s, k| {
            this.push_kernel(s, k)
        });
        self.push_map_ordered(&format!("{prefix}.attention"), attention, |this, s, k| {
            this.push_kernel(s, k)
        });
        self.push_map_ordered(
            &format!("{prefix}.gated_convolution"),
            gated_convolution,
            |this, s, k| this.push_kernel(s, k),
        );
        self.push_map_ordered(&format!("{prefix}.pool"), pool, |this, s, k| {
            this.push_kernel(s, k)
        });
        self.push_map_ordered(&format!("{prefix}.position"), position, |this, s, k| {
            this.push_kernel(s, k)
        });
        self.push_map_ordered(&format!("{prefix}.post_norm"), post_norm, |this, s, k| {
            this.push_kernel(s, k)
        });
        self.push_map_ordered(
            &format!("{prefix}.residual_add"),
            residual_add,
            |this, s, k| this.push_kernel(s, k),
        );
    }

    fn visit_state(&mut self, prefix: &str, s: &AttestedState) {
        let AttestedState {
            feature_copy,
            copies,
            conditioning,
        } = s;
        self.push_kernel(format!("{prefix}.feature_copy"), feature_copy);
        for (idx, (elem, k)) in copies.iter().enumerate() {
            self.push_kernel(format!("{prefix}.copies[{idx}]({})", elem.name()), k);
        }
        self.push_opt_kernel(&format!("{prefix}.conditioning"), conditioning.as_ref());
    }
}

/// Collect the complete, deterministic, ordered executable manifest for every
/// qualified executable in `programs`.
pub(super) fn collect_executable_manifest(
    programs: &AttestedPrograms,
) -> Vec<QualificationManifestEntry> {
    let mut out = Vec::new();
    let mut collector = ManifestCollector { out: &mut out };
    collector.visit_programs(programs);
    out
}
