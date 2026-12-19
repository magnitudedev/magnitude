//! The executor's side of a plan's bank prices
//! ([`magnitude_cost_model::BankPrices`]): the executor's costs, the
//! machine's streamed figures and its decode step in each form, from which
//! a bank's prices are built for the plan that holds it ([`PlanPrices`]).

use super::{ExecutionPlanDraft, ResourceLimits};
use crate::assessment::{AssessmentError, ExecutorCosts, Priced, StreamedFigures};
use crate::error::PlanError;
use magnitude_cost_model::{BankPrices, FormSeconds, PassLayers, Prior, PriorOverflow};
use magnitude_family_contracts::ModelDefinition;

/// A plan's launch of some rows at some depth in each form, as its
/// assessment prices it on this executor (`LaunchPrices::launch`).
pub type PlanForms = dyn Fn(u32, u32) -> Result<FormSeconds, AssessmentError>;

/// What prices a plan's decode step in each form: of `definition` planned
/// as the plan that banks its experts, its step `C` (a launch of some rows
/// at some depth, the plan before any bank's and the banked plan's
/// streamed form's).
pub type PlanSteps = dyn Fn(&ModelDefinition, &ExecutionPlanDraft) -> Result<Box<PlanForms>, AssessmentError>;

/// Measured decode-step and whole-context prefill seconds for a banked
/// execution plan, priced through [`BankPrices`] (disjoint non-routed
/// prefill compute + streamed routed pass compute and miss transfers across
/// device, host, and file tiers).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamedPrefillCosts {
    pub decode_step_s: f64,
    pub prefill_prompt_s: f64,
    pub non_routed_prompt_s: f64,
    pub routed_prompt_s: f64,
    pub held_pass: u64,
}

/// The prices of a plan's holdings: the executor's costs, the machine's
/// streamed figures, and its decode step in each form.
pub struct PlanPrices {
    costs: ExecutorCosts,
    figures: StreamedFigures,
    steps: Box<PlanSteps>,
}

impl std::fmt::Debug for PlanPrices {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("PlanPrices").field("figures", &self.figures).finish_non_exhaustive()
    }
}

impl From<PriorOverflow> for PlanError {
    fn from(_: PriorOverflow) -> Self {
        PlanError::Arithmetic("a prior's figure exceeds u32")
    }
}

/// The workload prior of a load planning `context` rows of context with
/// `limits` ([`Prior`]).
pub(crate) fn prior(context: u64, limits: ResourceLimits) -> Result<Prior, PlanError> {
    let region_rows = magnitude_batching::row_classes(limits.max_launch_rows)
        .last()
        .copied()
        .expect("a launch's row bound has a row class") as u64;
    Ok(Prior::of(context, limits.max_launch_rows as u64, region_rows)?)
}

impl PlanPrices {
    pub fn new(costs: ExecutorCosts, figures: StreamedFigures, steps: Box<PlanSteps>) -> Self {
        Self { costs, figures, steps }
    }

    /// Measured CE DMA H2D, bulk host-mapped SM-pull, and VRAM-local HBM rates
    /// governing single-authority admission and sizing of
    /// `BankLayout::vram_stage` (`None` when any measurement is missing).
    pub(crate) fn prefill_stage_rates(&self) -> Option<super::PrefillStageRates> {
        prefill_stage_rates_of(&self.costs, &self.figures)
    }

    /// On boundary-parked backends (`!parks_in_kernels()`, i.e. Vulkan), every
    /// CPU-sited layer forces two mandatory `vkQueueSubmit2` cuts per decode
    /// step (`publish_site` + `park_site`, costing `2 * step_round_trip_seconds`).
    /// Prune any layer whose maximum parallel CPU offload saving at expected
    /// misses cannot repay that boundary tax, collapsing per-layer submission
    /// cuts back into a single command buffer.
    pub(crate) fn prune_boundary_sited_layers(
        &self,
        bank: &mut super::ExpertBankPlan,
        ceiling_slots: u64,
    ) -> usize {
        if bank.backend().parks_in_kernels() || !bank.tiered() {
            return 0;
        }
        let boundary_s = self.costs.step_round_trip_seconds.value;
        if !boundary_s.is_finite() || boundary_s <= 0.0 {
            return 0;
        }
        let boundary_tax_s = 2.0 * boundary_s;
        let Priced::Measured(streamed) = crate::assessment::streamed_layers(bank, &self.costs, &self.figures) else {
            return 0;
        };
        let layers = streamed.lines();
        let layer_count = bank.layers().len();
        if layers.len() != layer_count {
            return 0;
        }
        let mut group_experts = vec![0u64; bank.groups().len()];
        for layer in bank.layers() {
            group_experts[layer.group] = group_experts[layer.group].saturating_add(layer.experts);
        }
        let mut updated = match &bank.sites {
            super::bank::BankSites::Admitted(sites) => sites.clone(),
            super::bank::BankSites::Unadmitted => vec![super::LayerSite::Served; layer_count],
        };
        let mut pruned = 0usize;
        let mut sample_saving_us = 0.0f64;
        for (index, layer) in bank.layers().iter().enumerate() {
            if !matches!(updated[index], super::LayerSite::Served | super::LayerSite::Pending) {
                continue;
            }
            let Some(cpu) = layers[index].host.cpu else {
                continue;
            };
            let link_s = layers[index].gpu.link.nanoseconds(1.0) * 1e-9;
            let cpu_s = cpu.expert.nanoseconds(1.0) * 1e-9;
            if !link_s.is_finite() || !cpu_s.is_finite() || link_s <= 0.0 || cpu_s <= 0.0 {
                continue;
            }
            let total = group_experts[layer.group];
            let held = bank.records_at(layer.group, ceiling_slots);
            let miss_fraction = if total == 0 {
                1.0
            } else {
                (1.0 - (held as f64 / total as f64)).clamp(0.0, 1.0)
            };
            let expected_misses = (layer.selected as f64) * miss_fraction;
            let max_cpu_saving_s = expected_misses * link_s * (link_s / (link_s + cpu_s));
            if max_cpu_saving_s <= boundary_tax_s {
                if pruned == 0 {
                    sample_saving_us = max_cpu_saving_s * 1e6;
                }
                updated[index] = super::LayerSite::Refused(format!(
                    "boundary park tax ({:.0} us) exceeds expected CPU site saving ({:.0} us)",
                    boundary_tax_s * 1e6,
                    max_cpu_saving_s * 1e6,
                ));
                pruned += 1;
            }
        }
        if pruned > 0 {
            tracing::info!(
                pruned,
                total_layers = layer_count,
                boundary_tax_us = format_args!("{:.1}", boundary_tax_s * 1e6),
                sample_saving_us = format_args!("{:.1}", sample_saving_us),
                "pruned boundary-parked CPU sites whose vkQueueSubmit2 tax outweighs offload savings"
            );
            bank.sites = super::bank::BankSites::Admitted(updated);
        }
        pruned
    }

    #[cfg(test)]
    pub(crate) fn with_vulkan_boundary_site_costs(mut self, round_trip_s: f64) -> Self {
        use magnitude_cost_model::{CpuLines, Nanoseconds, RowCost, RowLine};
        self.costs.step_round_trip_seconds.value = round_trip_s;
        let form = crate::assessment::CpuForm::reference(seismic::BackendName::Vulkan)
            .expect("Vulkan CpuForm::reference")
            .expect("Vulkan streams experts");
        self.figures.site = Some((
            form,
            CpuLines {
                expert: RowLine {
                    one: Nanoseconds::of(1e-4).unwrap(),
                    row: RowCost::Measured(Nanoseconds::of(1e-5).unwrap()),
                },
                handshake: Nanoseconds::of(1e-5).unwrap(),
            },
        ));
        self
    }

    /// Measured device-memory weight-read bandwidth in bytes/second (`None`
    /// when unmeasured or non-positive), used to price optional readout weights
    /// (such as `DraftOutput` shortlist) against displaced expert-bank residency.
    pub(crate) fn device_weight_bytes_per_s(&self) -> Option<f64> {
        let bps = self
            .costs
            .weight_rate(seismic::measure::pricing::Storage::Device, seismic::Element::bf16());
        (bps.is_finite() && bps > 0.0).then_some(bps)
    }

    /// Measured round-trip D2H + H2D copy time (seconds) for parking and
    /// restoring `bytes` of drafter weights across the host link.
    pub(crate) fn park_restore_seconds(&self, bytes: u64) -> f64 {
        if bytes == 0 {
            return 0.0;
        }
        let Some(transfer) = self.figures.transfer.as_ref() else {
            return 0.0;
        };
        let s_per_byte = transfer.seconds_per_byte();
        if !s_per_byte.is_finite() || s_per_byte <= 0.0 {
            return 0.0;
        }
        2.0 * (bytes as f64) * s_per_byte
    }

    /// The prices of the holdings of `banked`'s bank, `definition` planned
    /// as `banked`, under its workload prior, its decode steps the step `C`
    /// in each form and its rates on the resident form's: the misses a step
    /// adds are what the settle sizes, so the prior cannot read them first.
    /// Serving starts its meter at the step the bank it holds then prices
    /// (`ExecutorDomain::serving_prior`).
    /// Pending or unavailable as its layers' lines are (`streamed_layers`).
    pub(crate) fn of_bank(&self, banked: &ExecutionPlanDraft, definition: &ModelDefinition) -> Result<Priced<BankPrices>, PlanError> {
        let priced = |error: String| PlanError::ResourcePlanning(format!("the plan's prices: {error}"));
        let bank = banked.load().expert_bank().ok_or_else(|| priced("the plan holds no bank".into()))?;
        let limits = banked.policy().limits();
        let prior = prior(definition.decoder.context_limit, limits)?;
        let step = (self.steps)(definition, banked).map_err(|error| priced(error.to_string()))?;
        let step = |rows: u32, depth: u32| step(rows, depth).map_err(|error| priced(error.to_string()));
        let compute = step(1, prior.decode_depth)?;
        let rates = prior.rates(compute.resident, |rows, depth| step(rows, depth).map(|step| step.resident))?;
        let layers = match crate::assessment::streamed_layers(bank, &self.costs, &self.figures) {
            Priced::Measured(layers) => layers,
            Priced::Pending(reason) => return Ok(Priced::Pending(reason)),
            Priced::Unavailable(reason) => return Ok(Priced::Unavailable(reason)),
        };
        let pass = crate::assessment::expert_pass(bank, &self.costs).map_err(|error| priced(error.to_string()))?;
        let activation = crate::programs::native_target_graph::activation(&definition.decoder);
        let routed_layers = bank
            .layers()
            .iter()
            .map(|layer| {
                let width = bank.groups()[layer.group].record.down.matrix[0];
                let row_bytes = activation
                    .canonical_byte_len(&[width])
                    .map_err(|error| priced(error.to_string()))?;
                Ok::<_, PlanError>((layer.experts, row_bytes))
            })
            .collect::<Result<Vec<_>, PlanError>>()?;
        let routed = PassLayers::of_with_rows(&pass, routed_layers, bank.selected());
        let shared_spb = [
            self.figures.sm_pull_bulk.map(|line| line.seconds_per_byte()),
            self.figures.routed_zerocopy,
        ]
        .into_iter()
        .flatten()
        .filter(|spb| spb.is_finite() && *spb > 0.0)
        .reduce(f64::max);
        let tier_dma = self.figures.transfer.filter(|_| bank.tier_copy_dma());
        Ok(Priced::Measured(
            BankPrices::new(
                layers,
                pass,
                routed,
                bank.windows(),
                self.figures.read,
                compute,
                rates,
                prior.region_rows,
                // A pass is sized for the prompts a load's chain takes, every
                // chunk of a whole-context one (`ExecutionPlanDraft::prompt_places`):
                // a pass the prior's half-context prompt fills would split
                // longer prompts into more passes, each reading its misses again.
                definition.decoder.context_limit,
                bank.decode_rows(),
            )
            .with_shared_s_per_byte(shared_spb)
            .with_tier_dma(tier_dma),
        ))
    }

    /// Measured decode-step and whole-context prefill seconds for `banked`
    /// priced through [`Self::of_bank`] at its actual settled pass length
    /// `held_pass` (`charge.held_pass`). Prefill decomposes into disjoint
    /// non-routed resident compute plus streamed routed pass compute and miss
    /// transfers (removing the resident routed component from `prior.rates` so
    /// routed compute is not double-counted). Returns `Pending` or
    /// `Unavailable` whenever the underlying bank/compute prices are missing.
    pub fn streamed_prefill_costs(
        &self,
        banked: &ExecutionPlanDraft,
        definition: &ModelDefinition,
        held_pass: u64,
    ) -> Result<Priced<StreamedPrefillCosts>, PlanError> {
        let bank = banked.load().expert_bank().ok_or_else(|| {
            PlanError::ResourcePlanning("streamed_prefill_costs requires an expert bank".into())
        })?;
        if held_pass == 0 {
            return Ok(Priced::Unavailable("held pass length is zero".into()));
        }
        let bank_prices = match self.of_bank(banked, definition)? {
            Priced::Measured(prices) => prices,
            Priced::Pending(reason) => return Ok(Priced::Pending(reason)),
            Priced::Unavailable(reason) => return Ok(Priced::Unavailable(reason)),
        };
        let held = bank.held_slots(bank.slots, bank.host_slots);
        let decode_step_s = bank_prices.step_seconds(&held);
        let routed_prompt_s = bank_prices.prompt_seconds(held_pass, &held);
        let prefill_tps = bank_prices.rates().prefill_tokens_per_s;
        let resident_total_prompt_s = if prefill_tps.is_finite() && prefill_tps > 0.0 {
            definition.decoder.context_limit as f64 / prefill_tps
        } else {
            return Ok(Priced::Unavailable(
                "resident prefill rate is unavailable".into(),
            ));
        };
        // `prior.rates` prices the whole unwindowed resident form at one launch
        // of `region_rows` per pass; subtract its unwindowed resident routed
        // component (`windows = 1`, `launches = 1`, zero misses) so routed
        // compute is replaced by `routed_prompt_s` without double-counting or
        // inheriting the streamed bank's `windows`. Any negative or non-finite
        // residual is inconsistent and reported as `Unavailable` (never masked
        // to 0.0) so callers retain the baseline.
        let resident_routed_prompt_s = bank_prices.resident_routed_prompt_seconds();
        let non_routed_prompt_s = resident_total_prompt_s - resident_routed_prompt_s;
        if !decode_step_s.is_finite()
            || decode_step_s <= 0.0
            || !routed_prompt_s.is_finite()
            || routed_prompt_s < 0.0
            || !resident_routed_prompt_s.is_finite()
            || resident_routed_prompt_s < 0.0
            || !non_routed_prompt_s.is_finite()
            || non_routed_prompt_s < 0.0
        {
            return Ok(Priced::Unavailable(format!(
                "inconsistent streamed prefill cost decomposition: decode={decode_step_s}, resident_total={resident_total_prompt_s}, resident_routed={resident_routed_prompt_s}, streamed_routed={routed_prompt_s}"
            )));
        }
        Ok(Priced::Measured(StreamedPrefillCosts {
            decode_step_s,
            prefill_prompt_s: non_routed_prompt_s + routed_prompt_s,
            non_routed_prompt_s,
            routed_prompt_s,
            held_pass,
        }))
    }

    /// Measured per-layer miss cost in seconds per byte (`1 / B_miss,l`) for
    /// ordering the 1D marginal-value VRAM residency schedule:
    /// - On unified memory (`Placer::Bank`), every layer misses along the same
    ///   model-store read line (`figures.read`).
    /// - On discrete GPUs (`Placer::Tier`), draft layers pay zero-copy SM link
    ///   (`gpu.link.weights`), while target layers pay async DMA
    ///   (`figures.transfer` + resident read) when `tier_copy_dma` is active
    ///   and faster than zero-copy link.
    pub(crate) fn layer_miss_s_per_byte(&self, bank: &super::ExpertBankPlan) -> Option<Vec<f64>> {
        if bank.groups().len() <= 1 {
            return None;
        }
        match bank.placer() {
            super::Placer::Bank => {
                let s_per_byte = self.figures.read.seconds_per_byte();
                (s_per_byte.is_finite() && s_per_byte > 0.0)
                    .then(|| vec![s_per_byte; bank.layers().len()])
            }
            super::Placer::Tier => {
                let pass = crate::assessment::expert_pass(bank, &self.costs).ok()?;
                let transfer = self.figures.transfer.as_ref().map(magnitude_cost_model::ReadLine::seconds_per_byte);
                let mut out = Vec::with_capacity(bank.layers().len());
                for (index, layer) in bank.layers().iter().enumerate() {
                    let record_bytes = bank.groups()[layer.group]
                        .record
                        .iter()
                        .map(|(_, tensor)| tensor.record_bytes())
                        .sum::<Result<u64, String>>()
                        .ok()? as f64;
                    if record_bytes <= 0.0 {
                        return None;
                    }
                    let gpu = pass.lines(index)?.ok()?;
                    let line_s_per_byte = (gpu.link.weights.get() * 1e-9) / record_bytes;
                    let link_s_per_byte = match self.figures.routed_zerocopy {
                        Some(zc) if zc.is_finite() && zc > 0.0 => line_s_per_byte.max(zc),
                        _ => line_s_per_byte,
                    };
                    if !link_s_per_byte.is_finite() || link_s_per_byte <= 0.0 {
                        return None;
                    }
                    let s_per_byte = if !layer.is_draft() && bank.tier_copy_dma() {
                        if let Some(tx) = transfer.filter(|v| v.is_finite() && *v > 0.0) {
                            // Pure miss transfer cost per byte: resident VRAM read is paid on
                            // hits and misses alike, so including it would introduce small
                            // per-quant jitter that breaks lockstep ties across mixed-quant
                            // target groups sharing the same PCIe DMA bus.
                            tx.min(link_s_per_byte)
                        } else {
                            link_s_per_byte
                        }
                    } else {
                        link_s_per_byte
                    };
                    out.push(s_per_byte);
                }
                Some(out)
            }
        }
    }
}

/// Derive [`super::PrefillStageRates`] from measured [`ExecutorCosts`] and
/// [`StreamedFigures`]; returns `None` when any required rate is missing,
/// non-finite, or non-positive so missing measurements cleanly select SM-pull
/// with zero staging VRAM charge.
pub(crate) fn prefill_stage_rates_of(
    costs: &ExecutorCosts,
    figures: &StreamedFigures,
) -> Option<super::PrefillStageRates> {
    let h2d = figures.transfer?;
    let sm_pull = figures.sm_pull_bulk?;
    let vram_bps = costs.weight_rate(seismic::measure::pricing::Storage::Device, seismic::Element::bf16());
    if !vram_bps.is_finite() || vram_bps <= 0.0 {
        return None;
    }
    let vram = magnitude_cost_model::ReadLine::new(0.0, 1.0 / vram_bps).ok()?;
    let stall_share = match figures.transfer_stall_share {
        None => None,
        Some(raw) => Some(super::bank::StallShare::new(raw)?),
    };
    let sm_stage = figures
        .tier_copy
        .and_then(|c| c.sm_stage_byte_seconds())
        .or(figures.routed_zerocopy)
        .filter(|spb| spb.is_finite() && *spb > 0.0)
        .and_then(|spb| magnitude_cost_model::ReadLine::new(0.0, spb).ok());
    let rt = costs.step_round_trip_seconds.value;
    let step_round_trip = (rt.is_finite() && rt > 0.0).then(|| magnitude_cost_model::Nanoseconds::saturating(rt));
    Some(super::PrefillStageRates {
        h2d,
        sm_pull,
        vram,
        stall_share,
        sm_stage,
        step_round_trip,
    })
}

/// The prices a load's settle takes of `priced`: a bank waits for prices
/// that are not measured yet (`PlanError::Pending`), or fails where they
/// cannot be obtained (`PlanError::Unavailable`).
pub(crate) fn measured<T>(priced: Priced<T>) -> Result<T, PlanError> {
    match priced {
        Priced::Measured(prices) => Ok(prices),
        Priced::Pending(pending) => Err(PlanError::Pending(pending)),
        Priced::Unavailable(reason) => Err(PlanError::Unavailable(reason)),
    }
}



