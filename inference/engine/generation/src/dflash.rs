//! Drafting with a separate DFlash or DSpark draft model.
//!
//! The draft conditions on the target exactly as MTP's head does: its
//! entry rows pair each accepted token with the target's feature of the row
//! before it (for a DFlash model that feature is the fused residual taps), and
//! it enters them into its own history at the target's positions. A round's
//! draft is one transaction ending with the anchor; the executor then reads
//! one block after that history using the artifact's attention and anchor
//! layout, and selects its proposals in one pass (`DraftForm::Block`).

use crate::mtp::{Drafter, DrafterState};
use crate::{
    DraftBudget, DraftLoad, Method, MethodCheckpoint, MethodChoice, MethodRequirements,
    MethodState,
};
use magnitude_executor::{Demand, StreamedVerifyPrior};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct DFlash {
    identity: String,
    proposals: usize,
    max_verify_proposals: usize,
    budget: DraftBudget,
    adaptive: Option<Arc<DraftLoad>>,
    max_entry_rows: Option<usize>,
    defer_prefill_priming: bool,
    history_window: Option<usize>,
}

impl DFlash {
    pub fn new(artifact: impl AsRef<str>, proposals: usize) -> Result<Self, String> {
        let artifact = artifact.as_ref();
        if artifact.is_empty() || proposals == 0 || proposals > u8::MAX as usize {
            return Err("DFlash identity and proposal width must be nonempty and bounded".into());
        }
        Ok(Self {
            identity: format!("dflash:{artifact}:{proposals}"),
            proposals,
            max_verify_proposals: proposals,
            budget: DraftBudget {
                generated: proposals,
                verified: proposals,
            },
            adaptive: None,
            max_entry_rows: None,
            defer_prefill_priming: false,
            history_window: None,
        })
    }
    /// Declare the drafter's finite sliding-window bound (e.g. `128` for
    /// DSpark) derived from `StateResourcePlan::head_window`.
    pub fn with_history_window(mut self, window: usize) -> Self {
        self.history_window = Some(window.max(1));
        self
    }
    /// Cap every emitted `Operation::Head` to at most `max_entry_rows` rows
    /// without deferring prompt-chunk priming.
    pub fn with_max_entry_rows(mut self, max_entry_rows: usize) -> Self {
        let cap = max_entry_rows.max(1);
        self.max_entry_rows = Some(self.max_entry_rows.map_or(cap, |prev| prev.min(cap)));
        self
    }
    /// Defer prompt-chunk drafter priming until target prefill completes,
    /// accumulating host feature rows across chunks and flushing in batches of
    /// at most `max_entry_rows` so the drafter can stay parked in host RAM
    /// during wide single-stream target prefill.
    pub fn with_deferred_prefill_priming(mut self, max_entry_rows: usize) -> Self {
        self.defer_prefill_priming = true;
        self.with_max_entry_rows(max_entry_rows)
    }
    /// Allow linear verification passes to carry up to `max_verify` proposals
    /// (e.g. `VERIFY_ROWS - 1 = 15` for zero-cost PLD leaf-grafting onto a
    /// narrower neural draft spine) without widening neural draft passes.
    pub fn with_max_verify_proposals(mut self, max_verify: usize) -> Result<Self, String> {
        if max_verify < self.proposals || max_verify > u8::MAX as usize {
            return Err(
                "DFlash max_verify_proposals must be at least proposals and fit u8".into(),
            );
        }
        self.max_verify_proposals = max_verify;
        Ok(self)
    }
    /// Choose each round's generated and verified widths from what the
    /// load's rounds measure, up to the proposal width.
    pub fn adaptive(mut self) -> Self {
        self.identity.push_str(":adaptive");
        self.adaptive = Some(Arc::default());
        self
    }
    /// Draft and verify `budget` each round; its generated width must fit
    /// this load.
    pub fn with_budget(mut self, budget: DraftBudget) -> Result<Self, String> {
        budget.validate(self.proposals)?;
        self.identity.push_str(&format!(":{budget:?}"));
        self.budget = budget;
        Ok(self)
    }
}

impl Method for DFlash {
    fn identity(&self) -> &str {
        &self.identity
    }
    fn capability(&self) -> MethodChoice {
        MethodChoice::DFlash {
            proposals: self.proposals as u8,
        }
    }
    fn requires(&self) -> MethodRequirements {
        MethodRequirements {
            prefill_demand: Demand::FEATURES,
            closing_demand: Demand::NONE,
            verify_demand: Demand::FEATURES,
            head: true,
        }
    }
    /// Its history is the fused target features; only the block's anchor is
    /// embedded, and anchors are generated tokens.
    fn embeds_prompt_tokens(&self) -> bool {
        false
    }
    fn proposals(&self) -> usize {
        self.proposals
    }
    fn max_verify_proposals(&self) -> usize {
        if self.adaptive.is_some() {
            self.max_verify_proposals
        } else {
            self.proposals
        }
    }
    fn create(
        &self,
        checkpoint: Option<&MethodCheckpoint>,
    ) -> Result<Box<dyn MethodState>, String> {
        Ok(Box::new(DrafterState::restore(
            Drafter::DFlash,
            self.proposals,
            self.max_verify_proposals(),
            self.budget,
            self.adaptive.clone(),
            self.max_entry_rows,
            self.defer_prefill_priming,
            checkpoint,
        )?))
    }
    fn observe_streamed_prior(&self, prior: Option<StreamedVerifyPrior>) {
        if let Some(adaptive) = &self.adaptive {
            adaptive.observe_streamed(prior);
        }
    }
    fn observe_launch_prices(&self, prices: Option<magnitude_cost_model::LaunchPrices>) {
        if let Some(adaptive) = &self.adaptive {
            adaptive.observe_launch_prices(prices);
        }
    }
    fn observe_drafter_yielded(&self, yielded: bool) {
        if let Some(adaptive) = &self.adaptive {
            adaptive.set_drafter_yielded(yielded);
        }
    }
    fn observe_cover_reading(&self, cover_reading: bool) {
        if let Some(adaptive) = &self.adaptive {
            adaptive.observe_cover_reading(cover_reading);
        }
    }
    fn draft_runtime_stats(&self) -> Option<crate::DraftRuntimeStats> {
        self.adaptive.as_deref().map(DraftLoad::runtime_stats)
    }
    fn is_adaptive_draft(&self) -> bool {
        self.adaptive.is_some()
    }
    fn history_window(&self) -> Option<usize> {
        self.history_window
    }
}
