//! The executor's side of a plan's bank prices
//! ([`magnitude_cost_model::BankPrices`]): the executor's costs, the
//! machine's streamed figures and its decode step in each form, from which
//! a bank's prices are built for the plan that holds it ([`PlanPrices`]).

use super::{ExecutionPlanDraft, ResourceLimits};
use crate::assessment::{AssessmentError, ExecutorCosts, Priced, StreamedFigures};
use crate::error::PlanError;
use magnitude_cost_model::{BankPrices, FormSeconds, PassLayers, Prior, PriorOverflow, WorkloadRates};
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
    let region_rows = magnitude_batching::row_class(limits.max_prefill_rows)
        .ok_or_else(|| PlanError::Unavailable("no admitted prefill row class".into()))? as u64;
    if context == 0 {
        return Err(PlanError::Unavailable("no terminal decode row".into()));
    }
    Ok(Prior::full_prompt(context, limits.max_prefill_rows as u64, region_rows)?)
}

/// Quote the identical full prompt and terminal decode for whole and streamed
/// candidates. The final partial chunk sees its actual depth and row count.
fn full_prompt(
    context: u64,
    limits: ResourceLimits,
    mut step: impl FnMut(u32, u32) -> Result<FormSeconds, AssessmentError>,
) -> Result<Priced<(FormSeconds, f64)>, PlanError> {
    if context == 0 || limits.max_prefill_rows == 0 {
        return Ok(Priced::Unavailable("no resident prefill rows".into()));
    }
    let quote = prior(context, limits)?;
    let mut prompt = 0.0;
    for (batch, depth) in quote.launches() {
        let seconds = step(batch, depth).map_err(PlanError::from_assessment)?.resident;
        if !seconds.is_finite() || seconds <= 0.0 {
            return Ok(Priced::Unavailable("invalid resident launch time".into()));
        }
        prompt += seconds;
    }
    let decode = step(1, quote.decode_depth()).map_err(PlanError::from_assessment)?;
    if !decode.resident.is_finite() || decode.resident <= 0.0 || !prompt.is_finite() {
        return Ok(Priced::Unavailable("invalid resident prompt or decode time".into()));
    }
    Ok(Priced::Measured((decode, prompt)))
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

    #[cfg(test)]
    pub(crate) fn with_vulkan_boundary_site_costs(mut self, round_trip_s: f64) -> Self {
        use magnitude_cost_model::{CpuLines, Nanoseconds, RowCost, RowLine};
        self.costs.step_round_trip_seconds.value = round_trip_s;
        self.figures.synthetic_site = Some(
            CpuLines {
                expert: RowLine {
                    one: Nanoseconds::of(1e-4).unwrap(),
                    row: RowCost::Measured(Nanoseconds::of(1e-5).unwrap()),
                },
                handshake: Nanoseconds::of(1e-5).unwrap(),
            },
        );
        self
    }

    /// Extra traffic time of using the target output in place of the
    /// shortlist in one readout, at each representation's measured rate.
    pub(crate) fn readout_delta(&self, load: &super::ModelLoadPlan) -> Result<f64, PlanError> {
        use magnitude_family_contracts::{WeightKind, WeightRole, WeightScope};
        let read = |weight: &super::WeightPlan| {
            let rate = self.costs.weight_rate(seismic::measure::pricing::Storage::Device, weight.resident)
                .ok_or_else(|| PlanError::Unavailable(format!("missing {:?} readout service", weight.role)))?;
            Ok::<_, PlanError>(load.weight_storage_bytes(weight).map_err(PlanError::ResourcePlanning)? as f64 / rate)
        };
        let output = load.target_weight(WeightRole { scope: WeightScope::Target, kind: WeightKind::Output })
            .ok_or_else(|| PlanError::Unavailable("missing target readout for shortlist comparison".into()))?;
        let shortlist = load.head().into_iter().flatten()
            .filter(|w| w.role.kind == WeightKind::DraftOutput)
            .map(read).sum::<Result<f64, _>>()?;
        Ok(read(output)? - shortlist)
    }

    /// Each non-empty park issues a D2H copy followed by an H2D restore.
    pub(crate) fn park_restore_seconds(&self, bytes: u64) -> Result<f64, PlanError> {
        if bytes == 0 {
            return Ok(0.0);
        }
        let copy = self.figures.tier_copy.as_ref().ok_or_else(|| {
            PlanError::Unavailable("drafter park and restore require D2H and H2D transfer lines".into())
        })?;
        let outbound = copy.back.seconds(bytes);
        let inbound = copy.transfer.seconds(bytes);
        let total = outbound + inbound;
        if outbound <= 0.0 || inbound <= 0.0 || !total.is_finite() {
            return Err(PlanError::Unavailable("invalid drafter park or restore time".into()));
        }
        Ok(total)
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
        let step = (self.steps)(definition, banked).map_err(PlanError::from_assessment)?;
        let step = |rows: u32, depth: u32| step(rows, depth).map_err(PlanError::from_assessment);
        let compute = step(1, prior.decode_depth())?;
        let rates = prior.rates(compute.resident, |rows, depth| step(rows, depth).map(|step| step.resident))?;
        self.bank_prices(banked, bank, definition, compute, rates, prior.region_rows)
    }

    fn bank_prices(
        &self,
        banked: &ExecutionPlanDraft,
        bank: &super::ExpertBankPlan,
        definition: &ModelDefinition,
        compute: FormSeconds,
        rates: WorkloadRates,
        region_rows: u64,
    ) -> Result<Priced<BankPrices>, PlanError> {
        let layers = match crate::assessment::streamed_layers(banked, bank, &self.costs, &self.figures) {
            Priced::Measured(layers) => layers,
            Priced::Pending(reason) => return Ok(Priced::Pending(reason)),
            Priced::Unavailable(reason) => return Ok(Priced::Unavailable(reason)),
        };
        let pass = match crate::assessment::expert_pass(bank, &self.costs).map_err(PlanError::from_assessment)? {
            Priced::Measured(pass) => pass,
            Priced::Pending(pending) => return Ok(Priced::Pending(pending)),
            Priced::Unavailable(reason) => return Ok(Priced::Unavailable(reason)),
        };
        let routed = PassLayers::of(&pass, bank.layers().iter().map(|layer| layer.experts), bank.selected());
        let prices = BankPrices::new(
            layers,
            pass,
            routed,
            bank.windows(),
            self.figures.read,
            compute,
            rates,
            region_rows,
            // A pass is sized for the prompts a load's chain takes, every
            // chunk of a whole-context one (`ExecutionPlanDraft::prompt_places`):
            definition.decoder.context_limit,
            bank.decode_rows(),
        );
        let prices = match self.figures.transfer.filter(|_| bank.tier_copy_dma()) {
            Some(dma) => prices.with_tier_transfer(magnitude_cost_model::TierTransfer::DiscreteDma(dma)),
            None => prices,
        };
        Ok(Priced::Measured(prices))
    }

    /// Price the same full-context prompt on each whole form, including
    /// the final partial launch. Depth is the number of preceding rows.
    pub fn resident_prefill_costs(
        &self,
        draft: &ExecutionPlanDraft,
        definition: &ModelDefinition,
        held_pass: u64,
    ) -> Result<Priced<StreamedPrefillCosts>, PlanError> {
        let step = (self.steps)(definition, draft).map_err(PlanError::from_assessment)?;
        let quote = full_prompt(definition.decoder.context_limit, draft.policy().limits(), step)?;
        Ok(quote.and_then(|(decode, prompt)| Priced::Measured(StreamedPrefillCosts {
            decode_step_s: decode.resident,
            prefill_prompt_s: prompt,
            non_routed_prompt_s: prompt,
            routed_prompt_s: 0.0,
            held_pass,
        })))
    }

    /// Measured decode-step and whole-context prefill seconds for `banked`
    /// priced through [`Self::bank_prices`] at its actual settled pass length
    /// `held_pass` (`charge.held_pass`). Prefill decomposes into disjoint
    /// non-routed resident compute plus streamed routed pass compute and miss
    /// transfers (removing the resident routed component from the prompt so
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
        let step = (self.steps)(definition, banked).map_err(PlanError::from_assessment)?;
        let limits = banked.policy().limits();
        let context = definition.decoder.context_limit;
        let (compute, resident_total_prompt_s) = match full_prompt(context, limits, step)? {
            Priced::Measured(quote) => quote,
            Priced::Pending(reason) => return Ok(Priced::Pending(reason)),
            Priced::Unavailable(reason) => return Ok(Priced::Unavailable(reason)),
        };
        // One quoted prompt and one decode step. Compare their costs separately.
        let rates = WorkloadRates::prior(compute.resident, 1.0, context as f64, resident_total_prompt_s);
        let bank_prices = match self.bank_prices(banked, bank, definition, compute, rates, limits.max_prefill_rows as u64)? {
            Priced::Measured(prices) => prices,
            Priced::Pending(reason) => return Ok(Priced::Pending(reason)),
            Priced::Unavailable(reason) => return Ok(Priced::Unavailable(reason)),
        };
        // Reuse the admitted phase coordinates. Host records remain bound
        // to the decode reference when the device shrinks for prefill.
        let decode = bank.held_slots_runtime(bank.slots, bank.host_slots);
        let prefill = bank.held_slots_runtime(bank.prefill_slots(), bank.host_slots);
        let decode_step_s = bank_prices.step_seconds(&decode);
        let routed_prompt_s = bank_prices.prompt_seconds(held_pass, &prefill);
        // Replace the resident routed work of these same chunks with
        // the actual held passes. A negative residual invalidates the quote.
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
        // Validate the resident residual before adding the two transfers.
        let non_routed_prompt_s = if banked.load().parks_drafter_for_prefill() {
            non_routed_prompt_s + self.park_restore_seconds(banked.drafter_park_bytes()?)?
        } else {
            non_routed_prompt_s
        };
        let prefill_prompt_s = non_routed_prompt_s + routed_prompt_s;
        if !prefill_prompt_s.is_finite() {
            return Ok(Priced::Unavailable("streamed prompt duration overflows".into()));
        }
        Ok(Priced::Measured(StreamedPrefillCosts {
            decode_step_s,
            prefill_prompt_s,
            non_routed_prompt_s,
            routed_prompt_s,
            held_pass,
        }))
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
    let vram_bps = costs.weight_rate(seismic::measure::pricing::Storage::Device, seismic::Element::bf16())?;
    if !vram_bps.is_finite() || vram_bps <= 0.0 {
        return None;
    }
    let vram = magnitude_cost_model::ReadLine::new(0.0, 1.0 / vram_bps).ok()?;
    let stall_share = super::bank::StallShare::new(figures.transfer_stall_share?)?;
    Some(super::PrefillStageRates {
        h2d,
        sm_pull,
        vram,
        stall_share,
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

#[cfg(test)]
mod tests {
    #[test]
    fn bank_prompt_prices_admitted_rows_and_partial_tail() {
        let mut limits = crate::planning::fixtures::LIMITS;
        limits.max_prefill_rows = 32;
        let mut calls = Vec::new();
        let quote = super::full_prompt(75, limits, |rows, depth| {
            calls.push((rows, depth));
            Ok(super::FormSeconds { resident: (rows + depth) as f64, streamed: 1.0 })
        }).unwrap();
        assert_eq!(calls, [(32, 0), (32, 32), (11, 64), (1, 74)]);
        let &(decode, prompt) = quote.measured().unwrap();
        assert_eq!(prompt, 32.0 + 64.0 + 75.0);
        assert_eq!(decode.resident, 75.0);
        assert_eq!(super::prior(75, limits).unwrap().region_rows, 32);
        limits.max_prefill_rows = 0;
        assert!(matches!(super::prior(75, limits), Err(super::PlanError::Unavailable(_))));
    }

    #[test]
    fn missing_round_trip_prices_only_allow_zero_traffic() {
        let prices = crate::assessment::synthetic::plan_prices();
        assert_eq!(prices.park_restore_seconds(0), Ok(0.0));
        assert!(matches!(prices.park_restore_seconds(1), Err(super::PlanError::Unavailable(_))));
    }
}
