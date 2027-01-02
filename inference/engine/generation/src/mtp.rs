//! Multi-token prediction with the model's draft head, and the
//! target-conditioned drafter state it shares with DFlash (`dflash.rs`).
//!
//! The drafter's committed rows pair each accepted token with the target's
//! feature of the row before it (the feature that selected that token).
//! Those rows are target-conditioned only: rows the drafter conditioned on
//! its own features while drafting are never kept. A round's draft is one
//! drafter transaction whose entry rows are every pair not yet entered,
//! ending with the anchor (the last accepted token); the executor drafts the
//! proposals on the device, in the drafter's form (MTP chains head rows, a
//! DFlash draft reads one block).
//!
//! A prompt chunk's complete pairs enter on the device behind the target.
//! MTP keeps its final feature independently owned by executor state, so the
//! next chunk supplies the successor token even when it resumes a prefix.
//! Replayed history with host features or pending pairs enters through
//! drafter transactions after each chunk.
//!
//! An MTP head that reads the target's history (an assistant drafter) keeps
//! none: nothing is primed, so no prompt row (a media row included) ever
//! enters it as a token. Its position is the target's, which only committed
//! target rows move, and a draft is one transaction of the anchor alone with
//! the target feature that selected it: the prompt's closing chunk's final
//! feature, then each verification's last accepted row's. The head chains
//! its proposals on the device over the target's committed history and
//! writes nothing.
//!
//! On a load that fronts, MTP with a head of its own history proposes
//! nothing on its own: its generations decode in front passes on the chain
//! its head makes, on the device behind a front pass, or in the host head
//! transaction ([`HeadTransaction`]) that enters a verify pass's accepted
//! pairs (`front.rs`).

use crate::{
    method::{DevicePriming, DraftTail, OpenFeature, PendingRows},
    suffix::SuffixTable,
    DraftBudget, DraftCheckpoint, DraftController, DraftDecision, DraftLoad, DraftOutlook, Method,
    MethodCheckpoint, MethodCheckpointError, MethodChoice, MethodEffects, MethodRequirements,
    MethodState, Propose, TimedLaunch, Verification,
};
use crate::{front::FrontState, DraftHistory, DraftRoundState};
use magnitude_executor::{
    Demand, DraftForm, FeatureReader, FeatureRef, FeatureRows, FeatureSpan, HeadFeatures, HeadPhase,
    LaunchDuration, Guess, GuessKind, Operation, Outcome, RequestId, SelectSpec, Selected,
    StreamedVerifyPrior, TokenId,
};
use std::{
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

#[derive(Clone, Debug)]
pub struct Mtp {
    identity: String,
    proposals: usize,
    drafter: Drafter,
    budget: DraftBudget,
    adaptive: Option<Arc<DraftLoad>>,
    /// Whether its generations decode in front passes ([`Self::fronting`]).
    fronting: bool,
    /// Maximum rows any single `Operation::Head` emitted by this method may
    /// carry (bound by the executor domain's `max_launch_rows`).
    max_entry_rows: Option<usize>,
    /// Whether non-closing prompt chunks defer host drafter priming until
    /// prefill completes (e.g. drafter parked in host RAM or sharded mesh).
    defer_prefill_priming: bool,
    /// Shared runtime-yield flag for fronting MTP (`FrontState`) and adaptive `DraftLoad`.
    yielded: Arc<AtomicBool>,
}

impl Mtp {
    /// MTP with a head that keeps its own history: every committed row
    /// enters it.
    pub fn new(artifact: impl AsRef<str>, proposals: usize) -> Result<Self, String> {
        Self::with(artifact, proposals, Drafter::Mtp)
    }

    /// MTP with a head that reads the target's history and keeps none: a
    /// draft needs only the anchor and the target feature that selected it.
    pub fn reading_target(artifact: impl AsRef<str>, proposals: usize) -> Result<Self, String> {
        Self::with(artifact, proposals, Drafter::TargetReadingMtp)
    }

    fn with(artifact: impl AsRef<str>, proposals: usize, drafter: Drafter) -> Result<Self, String> {
        let artifact = artifact.as_ref();
        if artifact.is_empty() || proposals == 0 || proposals > u8::MAX as usize {
            return Err("MTP identity and proposal width must be nonempty and bounded".into());
        }
        Ok(Self {
            identity: format!("mtp:{artifact}:{proposals}"),
            proposals,
            drafter,
            budget: DraftBudget {
                generated: proposals,
                verified: proposals,
            },
            adaptive: None,
            fronting: false,
            max_entry_rows: None,
            defer_prefill_priming: false,
            yielded: Arc::new(AtomicBool::new(false)),
        })
    }
    /// Cap every emitted `Operation::Head` to at most `max_entry_rows` rows
    /// without deferring prompt-chunk priming.
    pub fn with_max_entry_rows(mut self, max_entry_rows: usize) -> Self {
        let cap = max_entry_rows.max(1);
        self.max_entry_rows = Some(self.max_entry_rows.map_or(cap, |prev| prev.min(cap)));
        self
    }
    /// Defer prompt-chunk drafter priming until target prefill completes,
    /// flushing in batches of at most `max_entry_rows` so the drafter can stay
    /// parked in host RAM during wide single-stream target prefill.
    pub fn with_deferred_prefill_priming(mut self, max_entry_rows: usize) -> Self {
        self.defer_prefill_priming = true;
        self.with_max_entry_rows(max_entry_rows)
    }
    /// Draft and verify `budget` each round; its generated width must fit
    /// this load.
    pub fn with_budget(mut self, budget: DraftBudget) -> Result<Self, String> {
        budget.validate(self.proposals)?;
        self.identity.push_str(&format!(":{budget:?}"));
        self.budget = budget;
        Ok(self)
    }
    /// Choose each round's generated and verified widths from what the
    /// load's rounds measure, up to the proposal width.
    pub fn adaptive(mut self) -> Self {
        self.identity.push_str(":adaptive");
        self.adaptive = Some(Arc::default());
        self
    }

    /// MTP on a load that fronts (`magnitude_executor::TwoRowDecode`): its
    /// generations never propose on their own, and decode in passes of the
    /// form their launches grant on the chain the head makes
    /// (`FrontState`). Only a head of its own history fronts.
    pub fn fronting(mut self) -> Result<Self, String> {
        if self.drafter != Drafter::Mtp {
            return Err("only a head of its own history decodes in front passes".into());
        }
        self.identity.push_str(":front");
        self.fronting = true;
        Ok(self)
    }
}

impl Method for Mtp {
    fn priming_requires_successor(&self) -> bool {
        self.drafter.keeps_history()
    }
    fn embeds_prompt_tokens(&self) -> bool {
        self.drafter.keeps_history()
    }
    fn identity(&self) -> &str {
        &self.identity
    }
    fn capability(&self) -> MethodChoice {
        MethodChoice::Mtp {
            proposals: self.proposals as u8,
        }
    }
    fn requires(&self) -> MethodRequirements {
        // An embedded head enters every prompt row with its feature; a head
        // reading the target's history needs only the feature that selected
        // the first anchor.
        let (prefill_demand, closing_demand) = if self.drafter.keeps_history() {
            (Demand::FEATURES, Demand::NONE)
        } else {
            (Demand::NONE, Demand::FEATURES)
        };
        MethodRequirements {
            prefill_demand,
            closing_demand,
            verify_demand: Demand::FEATURES,
            head: true,
        }
    }
    fn proposals(&self) -> usize {
        self.proposals
    }
    fn create(
        &self,
        checkpoint: Option<&MethodCheckpoint>,
    ) -> Result<Box<dyn MethodState>, String> {
        if self.fronting {
            return Ok(Box::new(FrontState::restore_with_yield(
                self.proposals,
                self.max_entry_rows,
                checkpoint,
                self.yielded.clone(),
            )?));
        }
        Ok(Box::new(DrafterState::restore(
            self.drafter,
            self.proposals,
            self.proposals,
            self.budget,
            self.adaptive.clone(),
            self.max_entry_rows,
            self.defer_prefill_priming,
            checkpoint,
        )?))
    }
    fn decodes_two_rows(&self) -> bool {
        self.fronting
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
        self.yielded.store(yielded, Ordering::Relaxed);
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
        self.fronting || self.adaptive.is_some()
    }
}

/// Which target-conditioned drafter a state drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Drafter {
    Mtp,
    /// An MTP head that reads the target's history and keeps none. Its
    /// position is the target's: the anchor's row.
    TargetReadingMtp,
    DFlash,
}

impl Drafter {
    fn form(self) -> DraftForm {
        match self {
            Self::Mtp | Self::TargetReadingMtp => DraftForm::Chained,
            Self::DFlash => DraftForm::Block,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Mtp | Self::TargetReadingMtp => "MTP",
            Self::DFlash => "DFlash",
        }
    }

    /// Whether publishing a round's feature costs its target step: a
    /// separate draft's fused taps do (the fusion and the tapped blocks'
    /// writes); an MTP head's feature is the step's own output row.
    fn fuses_taps(self) -> bool {
        match self {
            Self::DFlash => true,
            Self::Mtp | Self::TargetReadingMtp => false,
        }
    }

    /// Whether the drafter enters every committed row into its own history.
    fn keeps_history(self) -> bool {
        match self {
            Self::Mtp | Self::DFlash => true,
            Self::TargetReadingMtp => false,
        }
    }

    fn checkpoint(self, state: DraftCheckpoint) -> MethodCheckpoint {
        match self {
            Self::Mtp | Self::TargetReadingMtp => MethodCheckpoint::Mtp(state),
            Self::DFlash => MethodCheckpoint::DFlash(state),
        }
    }

    /// This drafter's state in `checkpoint`; another method's checkpoint
    /// cannot restore it.
    fn restored(self, checkpoint: &MethodCheckpoint) -> Option<&DraftCheckpoint> {
        match (self, checkpoint) {
            (Self::Mtp | Self::TargetReadingMtp, MethodCheckpoint::Mtp(state))
            | (Self::DFlash, MethodCheckpoint::DFlash(state)) => Some(state),
            _ => None,
        }
    }
}

/// A host head transaction, until its outcome reconciles: the drafter
/// enters complete pairs, each token with the target feature of the row
/// before it, from its position, then drafts one proposal per select from
/// the last pair (none of a transaction that only enters). Every head
/// transaction a target-conditioned drafter submits from the host is one,
/// a drafting state's and a head decoding in front passes' alike.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HeadTransaction {
    operation: Operation,
}

/// What a head transaction did, once reconciled: the pairs it entered,
/// the proposals it was asked for, and its proposal ([`proposal`]) with the
/// drafter's confidence in each where it gave one.
pub(crate) struct Drafted {
    pub(crate) entered: usize,
    pub(crate) requested: usize,
    pub(crate) proposal: Vec<TokenId>,
    pub(crate) confidence: Option<Vec<f32>>,
}

/// A head transaction's proposal: its leading selected tokens up to the
/// first empty or declined slot, since each drafted proposal conditions on
/// the one before it. Any nonfinite selection anywhere in the batch fails
/// explicitly rather than silently truncating speculation.
pub(crate) fn proposal(selected: &[Selected]) -> Result<Vec<TokenId>, String> {
    if selected.contains(&Selected::NonFinite) {
        return Err("draft sampling distribution is nonfinite".into());
    }
    Ok(selected
        .iter()
        .map_while(|selected| match *selected {
            Selected::Token(token) => Some(token),
            Selected::Empty | Selected::Declined | Selected::NonFinite => None,
        })
        .collect())
}

/// The chain a head transaction drafted for a head decoding in front
/// passes, from its selections (`Outcome::Head`'s): its proposal, each the
/// head's guess. The one reading of a drafted chain, generation's and the
/// evaluation harness's alike.
pub fn drafted_chain(selected: &[Selected]) -> Result<Vec<Guess>, String> {
    Ok(proposal(selected)?
        .into_iter()
        .map(|token| Guess { token, kind: GuessKind::Head })
        .collect())
}

impl HeadTransaction {
    /// Enter `pairs` at `position`, drafting a proposal per `proposals`.
    pub(crate) fn new(
        request: RequestId,
        phase: HeadPhase,
        pairs: PendingRows,
        position: usize,
        proposals: Vec<SelectSpec>,
        form: DraftForm,
    ) -> Result<Self, String> {
        let (tokens, features) = pairs.into_parts();
        Self::with_conditioning(
            request,
            phase,
            tokens,
            HeadFeatures::Host(features),
            position,
            proposals,
            form,
        )
    }

    /// Enter `tokens` conditioned by leading `0..tokens.len()` rows of on-device
    /// `features` at `position`, drafting a proposal per `proposals` (zero D2H/H2D).
    pub(crate) fn new_device(
        request: RequestId,
        phase: HeadPhase,
        tokens: Vec<TokenId>,
        features: FeatureRef,
        position: usize,
        proposals: Vec<SelectSpec>,
        form: DraftForm,
    ) -> Result<Self, String> {
        let rows = tokens.len();
        Self::with_conditioning(
            request,
            phase,
            tokens,
            HeadFeatures::Device { features, rows },
            position,
            proposals,
            form,
        )
    }

    fn with_conditioning(
        request: RequestId,
        phase: HeadPhase,
        tokens: Vec<TokenId>,
        conditioning: HeadFeatures,
        position: usize,
        proposals: Vec<SelectSpec>,
        form: DraftForm,
    ) -> Result<Self, String> {
        let operation = Operation::Head {
            request,
            phase,
            tokens,
            conditioning,
            position,
            proposals,
            form,
        };
        operation.validate().map_err(|error| error.to_string())?;
        Ok(Self { operation })
    }

    pub(crate) fn operation(&self) -> &Operation {
        &self.operation
    }

    pub(crate) fn entered_rows(&self) -> usize {
        match &self.operation {
            Operation::Head { tokens, .. } => tokens.len(),
            _ => unreachable!("HeadTransaction always wraps Operation::Head"),
        }
    }

    /// Its outcome, of exactly this transaction.
    pub(crate) fn reconcile(self, operation: &Operation, outcome: Outcome) -> Result<Drafted, String> {
        let (
            Operation::Head {
                tokens, proposals, ..
            },
            Outcome::Head {
                proposals: selected,
                confidence,
            },
        ) = (&self.operation, outcome)
        else {
            return Err("head transaction outcome has the wrong kind".into());
        };
        if self.operation != *operation
            || selected.len() != proposals.len()
            || confidence
                .as_ref()
                .is_some_and(|confidence| confidence.len() != selected.len())
        {
            return Err("head transaction outcome differs from its transaction".into());
        }
        let proposal = proposal(&selected)?;
        Ok(Drafted {
            entered: tokens.len(),
            requested: proposals.len(),
            confidence: confidence.map(|mut confidence| {
                confidence.truncate(proposal.len());
                confidence
            }),
            proposal,
        })
    }
}

/// How each round's draft and verify widths are chosen.
#[derive(Clone)]
enum WidthPolicy {
    Fixed(DraftBudget),
    Adaptive(DraftController),
}

/// One anchor token paired with the single target feature row that selected it.
#[derive(Clone)]
struct AnchorRow {
    token: TokenId,
    feature: FeatureRows,
}

impl AnchorRow {
    fn new(token: TokenId, feature: FeatureRows) -> Result<Self, String> {
        if feature.rows() != 1 {
            return Err("drafter pairs differ from their feature rows".into());
        }
        Ok(Self { token, feature })
    }

    fn into_pending(self) -> PendingRows {
        PendingRows::joined(None, vec![self.token], self.feature).expect("anchor has one row")
    }
}

/// Tail of an own-history drafter past its entered rows.
#[derive(Clone)]
enum OwnHistoryTail {
    /// No pending pairs and no open feature; not anchored.
    Empty,
    /// Complete pairs awaiting entry whose final pair is not the current anchor
    /// (restored from a checkpoint or left behind by a round that published no
    /// feature). Every pair lies inside the retained target prefix.
    Unanchored(PendingRows),
    /// A committed feature whose successor token is not known yet, optionally
    /// preceded by complete pairs awaiting entry.
    Open {
        pending: Option<PendingRows>,
        open: OpenFeature,
    },
    /// Complete pairs awaiting entry whose final pair is the current anchor:
    /// the last accepted token with the target feature that selected it.
    Anchored(PendingRows),
    /// Anchored pairs whose conditioning features remain on the device
    /// (`FeatureRef`, zero D2H copy) until the next `Operation::Head` consumes
    /// them directly on-device. Never retained inside a checkpoint.
    AnchoredDevice {
        tokens: Vec<TokenId>,
        features: FeatureRef,
    },
    /// Level with the target's rows: a successor-dependent MTP head has
    /// already entered this successor token with the preceding target row's
    /// feature (e.g. flushed before resumed prefill so subsequent chunks prime
    /// on the device without a boundary feature).
    Entered(TokenId),
}

impl OwnHistoryTail {
    fn from_trailing(pending: Option<PendingRows>, open: Option<OpenFeature>) -> Self {
        match (pending, open) {
            (None, None) => Self::Empty,
            (Some(pending), None) => Self::Unanchored(pending),
            (pending, Some(open)) => Self::Open { pending, open },
        }
    }

    fn pending_len(&self) -> usize {
        match self {
            Self::Empty | Self::Entered(_) => 0,
            Self::Unanchored(rows) | Self::Anchored(rows) => rows.len(),
            Self::AnchoredDevice { tokens, .. } => tokens.len(),
            Self::Open { pending, .. } => pending.as_ref().map_or(0, PendingRows::len),
        }
    }

    fn has_open(&self) -> bool {
        matches!(self, Self::Open { .. })
    }

    fn host_bytes(&self) -> usize {
        match self {
            Self::Empty | Self::AnchoredDevice { .. } | Self::Entered(_) => 0,
            Self::Unanchored(rows) | Self::Anchored(rows) => rows.host_bytes(),
            Self::Open { pending, open } => {
                pending
                    .as_ref()
                    .map_or(0, PendingRows::host_bytes)
                    + open.host_bytes()
            }
        }
    }

    /// Split off up to `max_rows` pending pairs (leaving at least `keep`) for
    /// an entry-only head transaction, returning the pairs to enter and the
    /// remaining tail.
    fn split_flush(
        &self,
        keep: usize,
        max_rows: Option<usize>,
    ) -> Result<Option<(PendingRows, Self)>, String> {
        enum Kind<'a> {
            Unanchored,
            Anchored,
            Open(&'a OpenFeature),
        }
        let (rows, kind) = match self {
            Self::Empty | Self::Entered(_) | Self::Open { pending: None, .. } => return Ok(None),
            Self::Unanchored(rows) => (rows, Kind::Unanchored),
            Self::Anchored(rows) => (rows, Kind::Anchored),
            Self::AnchoredDevice { tokens, features } => {
                let Some(available) = tokens.len().checked_sub(keep).filter(|&n| n > 0) else {
                    return Ok(None);
                };
                let entered = max_rows.map_or(available, |max| available.min(max));
                let all = features
                    .read_rows_to_host(tokens.len())
                    .map_err(|error| error.to_string())?;
                let (to_enter, kept) = PendingRows::joined(None, tokens.clone(), all)?.split_prefix(entered)?;
                return Ok(Some((to_enter, kept.map_or(Self::Empty, Self::Anchored))));
            }
            Self::Open {
                pending: Some(rows),
                open,
            } => (rows, Kind::Open(open)),
        };
        let Some(available) = rows.len().checked_sub(keep).filter(|&n| n > 0) else {
            return Ok(None);
        };
        let entered = max_rows.map_or(available, |max| available.min(max));
        let (to_enter, kept) = rows.clone().split_prefix(entered)?;
        let next_tail = match kind {
            Kind::Unanchored => kept.map_or(Self::Empty, Self::Unanchored),
            Kind::Anchored => kept.map_or(Self::Empty, Self::Anchored),
            Kind::Open(open) => Self::Open {
                pending: kept,
                open: open.clone(),
            },
        };
        Ok(Some((to_enter, next_tail)))
    }
}

/// History state of a target-conditioned drafter.
#[derive(Clone)]
enum HistoryState {
    /// A head reading the target's history: keeps no history of its own, only
    /// the target's position and the single anchor pair awaiting a draft.
    TargetReading {
        /// The target's position; only committed target rows move it.
        position: usize,
        /// The anchor token and the target feature row that selected it.
        anchor: Option<AnchorRow>,
    },
    /// A drafter keeping its own history of committed target-conditioned pairs.
    OwnHistory {
        /// Drafter rows entered so far; the next entry row's position.
        position: usize,
        /// Unentered pairs, open feature, and anchor state past `position`.
        tail: OwnHistoryTail,
        /// Target rows whose pairs an own-history drafter never entered: rows of
        /// rounds that published no feature. Its history goes on from the next
        /// pair it is given, so its positions trail the target's by these.
        skipped: usize,
    },
}

impl HistoryState {
    fn round_state(&self, entry_bound: usize) -> DraftRoundState {
        let (history, position, pending, open) = match self {
            Self::TargetReading { position, anchor } => {
                (DraftHistory::Target, *position, usize::from(anchor.is_some()), false)
            }
            Self::OwnHistory { position, tail, .. } => {
                (DraftHistory::Own, *position, tail.pending_len(), tail.has_open())
            }
        };
        round_state_of(history, entry_bound, position, pending, open)
    }

    fn target_position(&self) -> usize {
        match self {
            Self::TargetReading { position, .. } => *position,
            Self::OwnHistory {
                position,
                tail,
                skipped,
            } => *position + tail.pending_len() + usize::from(tail.has_open()) + *skipped,
        }
    }

    fn clear_pending(&mut self) {
        match self {
            Self::TargetReading { anchor, .. } => *anchor = None,
            Self::OwnHistory { tail, .. } => *tail = OwnHistoryTail::Empty,
        }
    }

    fn reset(&mut self) {
        match self {
            Self::TargetReading { position, anchor } => {
                *position = 0;
                *anchor = None;
            }
            Self::OwnHistory {
                position,
                tail,
                skipped,
            } => {
                *position = 0;
                *tail = OwnHistoryTail::Empty;
                *skipped = 0;
            }
        }
    }
}

fn round_state_of(
    history: DraftHistory,
    entry_bound: usize,
    position: usize,
    pending: usize,
    open: bool,
) -> DraftRoundState {
    DraftRoundState::new(history, entry_bound, position, pending, open)
        .expect("drafter state preserves its method boundary")
}

/// Lifecycle stage of the current round's drafter work.
#[derive(Clone)]
enum RoundStage {
    /// No unresolved drafter work and no width chosen for this round yet.
    Idle,
    /// This round chose not to draft, so repeated `propose` calls in the same
    /// round do not re-query the width policy.
    Declined,
    /// An entry-only head transaction (priming, maintenance, or catch-up) is
    /// in flight. When triggered by catch-up in `propose`, `resume_draft`
    /// holds the chosen width to draft once catch-up reconciles.
    Entering {
        transaction: HeadTransaction,
        resume_draft: Option<NonZeroUsize>,
    },
    /// Catch-up finished; the next `propose` drafts this chosen width.
    ResumeDraft(NonZeroUsize),
    /// A drafting head transaction is in flight.
    Drafting(HeadTransaction),
    /// Reconciled proposals awaiting verification and observation.
    Proposed {
        proposal: Vec<TokenId>,
        /// Number of leading neural proposals in `proposal` (`0` for standalone
        /// `PLD`; `< proposal.len()` when a zero-cost `PLD` leaf-graft was
        /// appended onto the neural spine).
        neural_len: usize,
        verified: Option<usize>,
    },
}

impl RoundStage {
    fn is_idle(&self) -> bool {
        matches!(self, Self::Idle | Self::Declined | Self::ResumeDraft(_))
    }

    fn has_transaction(&self) -> bool {
        matches!(self, Self::Entering { .. } | Self::Drafting(_))
    }
}

#[derive(Clone)]
pub(crate) struct DrafterState {
    drafter: Drafter,
    proposals: usize,
    max_verify_proposals: usize,
    width: WidthPolicy,
    round: RoundStage,
    history: HistoryState,
    suffix: SuffixTable,
    max_entry_rows: Option<usize>,
    defer_prefill_priming: bool,
    priming_draft_from: Option<usize>,
}

impl DrafterState {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn restore(
        drafter: Drafter,
        proposals: usize,
        max_verify_proposals: usize,
        budget: DraftBudget,
        adaptive: Option<Arc<DraftLoad>>,
        max_entry_rows: Option<usize>,
        defer_prefill_priming: bool,
        checkpoint: Option<&MethodCheckpoint>,
    ) -> Result<Self, String> {
        let checkpoint = match checkpoint {
            None => DraftCheckpoint {
                position: 0,
                tail: DraftTail::EMPTY,
                skipped: 0,
            },
            Some(checkpoint) => drafter.restored(checkpoint).cloned().ok_or_else(|| {
                format!(
                    "another method's checkpoint cannot restore {} state",
                    drafter.name()
                )
            })?,
        };
        let history = match drafter {
            Drafter::TargetReadingMtp => {
                // A head reading the target's history retains nothing at a
                // boundary: the next chunk's closing feature selects its anchor.
                let DraftTail::Trailing {
                    pending: None,
                    open: None,
                } = checkpoint.tail
                else {
                    return Err(
                        "a head reading the target's history restores no feature rows".into(),
                    );
                };
                HistoryState::TargetReading {
                    position: checkpoint.position,
                    anchor: None,
                }
            }
            Drafter::Mtp => HistoryState::OwnHistory {
                position: checkpoint.position,
                // The next prompt chunk anchors it (or verifies the entered successor).
                tail: match checkpoint.tail {
                    DraftTail::Trailing { pending, open } => {
                        OwnHistoryTail::from_trailing(pending, open)
                    }
                    DraftTail::Entered(token) => OwnHistoryTail::Entered(token),
                },
                skipped: checkpoint.skipped,
            },
            Drafter::DFlash => {
                // Only a successor-dependent MTP head enters past the target.
                let DraftTail::Trailing { pending, open } = checkpoint.tail else {
                    return Err(format!(
                        "a drafting {} state enters no successor",
                        drafter.name()
                    ));
                };
                HistoryState::OwnHistory {
                    position: checkpoint.position,
                    // The next prompt chunk anchors it.
                    tail: OwnHistoryTail::from_trailing(pending, open),
                    skipped: checkpoint.skipped,
                }
            }
        };
        let max_verify_proposals = max_verify_proposals.max(proposals);
        let width = match adaptive {
            Some(load) => WidthPolicy::Adaptive(match drafter {
                Drafter::DFlash if proposals >= 4 => {
                    let top_class = (proposals + 1).next_power_of_two();
                    let native = ((top_class / 2) + 1).min(proposals);
                    DraftController::with_lookahead_tail(native, proposals, load)
                        .with_verify_limit(max_verify_proposals)
                }
                _ => DraftController::new(proposals, load)
                    .with_verify_limit(max_verify_proposals),
            }),
            None => WidthPolicy::Fixed(budget),
        };
        Ok(Self {
            drafter,
            proposals,
            max_verify_proposals,
            width,
            round: RoundStage::Idle,
            history,
            suffix: SuffixTable::default(),
            max_entry_rows,
            defer_prefill_priming,
            priming_draft_from: None,
        })
    }

    /// Entry rows a drafting transaction admits per request: a
    /// verification's accepted prefix (including any leaf-grafted tail) and
    /// its anchor.
    fn entry_bound(&self) -> usize {
        self.max_verify_proposals + 1
    }

    fn round_state(&self) -> DraftRoundState {
        self.history.round_state(self.entry_bound())
    }

    /// Enter every pending pair but the last `keep` as a drafter transaction
    /// without proposals.
    fn flush(
        &mut self,
        request: RequestId,
        keep: usize,
        phase: HeadPhase,
        resume_draft: Option<NonZeroUsize>,
    ) -> Result<MethodEffects, String> {
        let HistoryState::OwnHistory { position, tail, .. } = &mut self.history else {
            return Ok(MethodEffects::default());
        };
        let Some((to_enter, next_tail)) = tail.split_flush(keep, self.max_entry_rows)? else {
            return Ok(MethodEffects::default());
        };
        let transaction = HeadTransaction::new(
            request,
            phase,
            to_enter,
            *position,
            Vec::new(),
            self.drafter.form(),
        )?;
        let operation = transaction.operation().clone();
        *tail = next_tail;
        self.round = RoundStage::Entering {
            transaction,
            resume_draft,
        };
        Ok(MethodEffects {
            operations: vec![operation],
        })
    }

    pub(crate) fn open_rows(reader: &mut dyn FeatureReader, open: OpenFeature) -> Result<FeatureRows, String> {
        match open {
            OpenFeature::Host(rows) => Ok(rows),
            OpenFeature::Device(feature) => Self::read(
                reader,
                feature
                    .upgrade()
                    .ok_or("executor boundary feature is no longer resident")?,
                0,
                1,
            ),
        }
    }

    pub(crate) fn read(
        reader: &mut dyn FeatureReader,
        features: FeatureRef,
        start: usize,
        count: usize,
    ) -> Result<FeatureRows, String> {
        let span = FeatureSpan::new(features, start, count).map_err(|error| error.to_string())?;
        reader.read(&span)
    }
    fn is_drafter_yielded(&self) -> bool {
        matches!(&self.width, WidthPolicy::Adaptive(control) if control.drafter_yielded())
    }

    fn take_proposed(&mut self, limit: usize) -> Option<(Vec<TokenId>, Vec<Guess>)> {
        let RoundStage::Proposed {
            proposal,
            neural_len: _,
            verified,
        } = &mut self.round
        else {
            return None;
        };
        // The verified prefix is all a round may accept; trailing
        // proposals beyond `count` run as front rows when the sealed
        // `DecodePassPlan` picks `F > 0` on a fronting target graph.
        let count = match (&mut self.width, *verified) {
            (_, Some(verified)) => verified,
            (WidthPolicy::Adaptive(control), None) => control.verify(limit),
            (WidthPolicy::Fixed(budget), None) => budget.verified,
        }
        .min(proposal.len())
        .min(limit);
        *verified = Some(count);
        let front_count = if count == 0 {
            0
        } else {
            match &self.width {
                WidthPolicy::Adaptive(control) => {
                    control.sealed_plan().map_or(0, |plan| plan.front)
                }
                WidthPolicy::Fixed(_) => 0,
            }
            .min(proposal.len().saturating_sub(count))
            .min(limit.saturating_sub(count))
        };
        Some((
            proposal[..count].to_vec(),
            proposal[count..count + front_count]
                .iter()
                .copied()
                .map(|token| Guess {
                    token,
                    kind: GuessKind::Chained,
                })
                .collect(),
        ))
    }
}

impl MethodState for DrafterState {
    fn fork_transition(&self) -> Box<dyn MethodState> {
        Box::new(self.clone())
    }

    fn suppresses_head_work(&self) -> bool {
        self.is_drafter_yielded()
    }

    fn suspend_for_yield(&mut self) {
        let dropped_tx = match std::mem::replace(&mut self.round, RoundStage::Idle) {
            RoundStage::Entering { transaction, .. } => transaction.entered_rows(),
            RoundStage::Drafting(_)
            | RoundStage::ResumeDraft(_)
            | RoundStage::Proposed { .. }
            | RoundStage::Idle
            | RoundStage::Declined => 0,
        };
        match &mut self.history {
            HistoryState::TargetReading { anchor, .. } => {
                *anchor = None;
            }
            HistoryState::OwnHistory { tail, skipped, .. } => {
                let dropped_tail = tail.pending_len() + usize::from(tail.has_open());
                *tail = OwnHistoryTail::Empty;
                *skipped = skipped
                    .checked_add(dropped_tx)
                    .and_then(|s| s.checked_add(dropped_tail))
                    .expect("drafter skipped rows overflow");
            }
        }
        self.priming_draft_from = None;
        if let WidthPolicy::Adaptive(control) = &mut self.width {
            control.abort_round();
        }
    }

    fn draft_summary(&self) -> Option<(&'static str, crate::DraftSummary)> {
        match &self.width {
            WidthPolicy::Adaptive(control) => Some((self.drafter.name(), control.summary())),
            WidthPolicy::Fixed(_) => None,
        }
    }

    fn device_priming(&self) -> Option<DevicePriming> {
        if self.defer_prefill_priming || self.is_drafter_yielded() || !self.round.is_idle() {
            return None;
        }
        // A drafter without history has no entry to draft behind a chunk.
        match &self.history {
            HistoryState::OwnHistory {
                position,
                tail: OwnHistoryTail::Empty | OwnHistoryTail::Entered(_),
                skipped,
            } => Some(DevicePriming {
                position: *position,
                skipped: *skipped,
                pairs_previous: false,
            }),
            HistoryState::OwnHistory {
                position,
                tail:
                    OwnHistoryTail::Open {
                        pending: None,
                        open: OpenFeature::Device(_),
                    },
                skipped,
            } => Some(DevicePriming {
                position: *position,
                skipped: *skipped,
                pairs_previous: true,
            }),
            _ => None,
        }
    }

    fn prepare_prefill(
        &mut self,
        request: RequestId,
        next_token: TokenId,
        draft_from: usize,
    ) -> Result<MethodEffects, String> {
        if self.defer_prefill_priming || self.is_drafter_yielded() || !self.round.is_idle() {
            return Ok(MethodEffects::default());
        }
        let HistoryState::OwnHistory {
            position,
            tail,
            skipped,
        } = &mut self.history
        else {
            return Ok(MethodEffects::default());
        };
        let draft_from = draft_from.saturating_sub(*skipped);
        let (to_enter, next_tail) = match tail {
            OwnHistoryTail::Empty
            | OwnHistoryTail::Entered(_)
            | OwnHistoryTail::Open {
                pending: None,
                open: OpenFeature::Device(_),
            } => return Ok(MethodEffects::default()),
            OwnHistoryTail::Unanchored(_)
            | OwnHistoryTail::Open {
                pending: Some(_),
                open: OpenFeature::Device(_),
            } => {
                let Some(split) = tail.split_flush(0, self.max_entry_rows)? else {
                    return Ok(MethodEffects::default());
                };
                split
            }
            OwnHistoryTail::Open {
                pending,
                open: OpenFeature::Host(_),
            } => {
                let pending_len = pending.as_ref().map_or(0, PendingRows::len);
                if self.max_entry_rows.is_some_and(|cap| pending_len >= cap) {
                    let Some(split) = tail.split_flush(0, self.max_entry_rows)? else {
                        return Ok(MethodEffects::default());
                    };
                    split
                } else {
                    let OwnHistoryTail::Open {
                        pending,
                        open: OpenFeature::Host(open_rows),
                    } = std::mem::replace(tail, OwnHistoryTail::Empty)
                    else {
                        unreachable!()
                    };
                    let to_enter = PendingRows::joined(pending, vec![next_token], open_rows)?;
                    let next_tail = if self.drafter == Drafter::Mtp {
                        OwnHistoryTail::Entered(next_token)
                    } else {
                        OwnHistoryTail::Empty
                    };
                    (to_enter, next_tail)
                }
            }
            OwnHistoryTail::Anchored(_) | OwnHistoryTail::AnchoredDevice { .. } => {
                return Ok(MethodEffects::default());
            }
        };
        let transaction = HeadTransaction::new(
            request,
            HeadPhase::Priming { draft_from },
            to_enter,
            *position,
            Vec::new(),
            self.drafter.form(),
        )?;
        let operation = transaction.operation().clone();
        *tail = next_tail;
        self.round = RoundStage::Entering {
            transaction,
            resume_draft: None,
        };
        Ok(MethodEffects {
            operations: vec![operation],
        })
    }

    fn prime(
        &mut self,
        request: RequestId,
        tokens: &[TokenId],
        next: Option<TokenId>,
        features: Option<FeatureRef>,
        draft_from: usize,
        primed: Option<usize>,
        reader: &mut dyn FeatureReader,
    ) -> Result<MethodEffects, String> {
        let is_idle = self.round.is_idle();
        let priming_pos = self.device_priming().map(|p| p.position);
        let name = self.drafter.name();
        self.suffix.push_tokens(tokens);
        if let Some(next) = next {
            self.suffix.push_token(next);
        }
        // Skip head feature reads and `Operation::Head` priming when either:
        // - the drafter is runtime-yielded, or
        // - this non-closing prefill chunk lies strictly outside the drafter's
        //   finite sliding window (`features.is_none() && primed.is_none() && next.is_none()`).
        // Both preserve zero-cost `PLD` suffix indexing and exact contiguous
        // `skipped` accounting (`position + tail.rows() + skipped == target_position`).
        let window_skipped = features.is_none() && primed.is_none() && next.is_none();
        if self.is_drafter_yielded() || window_skipped {
            if !is_idle {
                return Err(format!("{name} method already has unresolved work"));
            }
            match &mut self.history {
                HistoryState::TargetReading { position, anchor } => {
                    *position = position
                        .checked_add(tokens.len())
                        .ok_or_else(|| format!("{name} drafter position exhausted"))?;
                    *anchor = None;
                }
                HistoryState::OwnHistory { tail, skipped, .. } => {
                    let dropped = tail.pending_len() + usize::from(tail.has_open());
                    *tail = OwnHistoryTail::Empty;
                    *skipped = skipped
                        .checked_add(dropped)
                        .and_then(|s| s.checked_add(tokens.len()))
                        .ok_or_else(|| format!("{name} drafter position exhausted"))?;
                }
            }
            return Ok(MethodEffects::default());
        }
        let (keep, draft_from) = match &mut self.history {
            // Enter a committed target chunk into a head reading the target's
            // history: nothing enters it, the chunk moves its position, and the
            // closing chunk's final feature selected `next`, the first anchor.
            HistoryState::TargetReading { position, anchor } => {
                if primed.is_some() || tokens.is_empty() {
                    return Err("a head reading the target's history primes nothing".into());
                }
                if !is_idle {
                    return Err(format!("{name} method already has unresolved work"));
                }
                let next_position = position
                    .checked_add(tokens.len())
                    .ok_or_else(|| format!("{name} drafter position exhausted"))?;
                *anchor = match next {
                    Some(next) => {
                        let features = features.ok_or(
                            "the chunk closing the prompt requires its final target feature",
                        )?;
                        let last = Self::read(reader, features, tokens.len() - 1, 1)?;
                        Some(AnchorRow::new(next, last)?)
                    }
                    None => None,
                };
                *position = next_position;
                return Ok(MethodEffects::default());
            }
            HistoryState::OwnHistory {
                position,
                tail,
                skipped,
            } => {
                let features = features.ok_or_else(|| {
                    format!("{name} priming requires the chunk's target features")
                })?;
                // The first draft's anchor in the drafter's positions.
                let draft_from = draft_from.saturating_sub(*skipped);
                if let Some(primed) = primed {
                    // The device entered complete causal pairs. MTP leaves the
                    // final feature open; a feature-only drafter may enter it now.
                    // A finishing chunk's last feature selects the draft anchor.
                    if priming_pos != Some(*position) || primed > tokens.len() {
                        return Err(format!("{name} state cannot take a device-primed chunk"));
                    }
                    if matches!(tail, OwnHistoryTail::Entered(token) if tokens.first() != Some(token)) {
                        return Err(format!(
                            "the chunk's first token differs from the successor {name} entered"
                        ));
                    }
                    let next_position = position
                        .checked_add(primed)
                        .ok_or_else(|| format!("{name} drafter position exhausted"))?;
                    let next_tail = if self.drafter == Drafter::Mtp {
                        let boundary = features
                            .boundary()
                            .cloned()
                            .ok_or("MTP priming requires an independently owned boundary feature")?;
                        if let Some(next) = next {
                            OwnHistoryTail::Anchored(PendingRows::joined(
                                None,
                                vec![next],
                                Self::read(reader, boundary, 0, 1)?,
                            )?)
                        } else {
                            OwnHistoryTail::Open {
                                pending: None,
                                open: OpenFeature::Device(boundary.downgrade()),
                            }
                        }
                    } else if let Some(next) = next {
                        let last = Self::read(reader, features, tokens.len() - 1, 1)?;
                        OwnHistoryTail::Anchored(PendingRows::joined(None, vec![next], last)?)
                    } else {
                        OwnHistoryTail::Empty
                    };
                    *position = next_position;
                    *tail = next_tail;
                    return Ok(MethodEffects::default());
                }
                if !is_idle {
                    return Err(format!("{name} method already has unresolved work"));
                }
                let Some((&first, rest)) = tokens.split_first() else {
                    return Err(format!("{name} cannot prime an empty target chunk"));
                };
                let rows = Self::read(reader, features, 0, tokens.len())?;
                // The open feature selected this chunk's first token; each chunk
                // row's feature selected the token after it.
                let (mut pending, open_feature) =
                    match std::mem::replace(tail, OwnHistoryTail::Empty) {
                        OwnHistoryTail::Empty => (None, None),
                        OwnHistoryTail::Entered(token) if token == first => (None, None),
                        OwnHistoryTail::Entered(_) => {
                            return Err(format!(
                                "the chunk's first token differs from the successor {name} entered"
                            ));
                        }
                        OwnHistoryTail::Unanchored(pending) | OwnHistoryTail::Anchored(pending) => {
                            (Some(pending), None)
                        }
                        OwnHistoryTail::AnchoredDevice { tokens, features } => {
                            let rows = Self::read(reader, features, 0, tokens.len())?;
                            (Some(PendingRows::joined(None, tokens, rows)?), None)
                        }
                        OwnHistoryTail::Open { pending, open } => (pending, Some(open)),
                    };
                if let Some(open_feature) = open_feature {
                    pending = Some(PendingRows::joined(
                        pending,
                        vec![first],
                        Self::open_rows(reader, open_feature)?,
                    )?);
                }
                if !rest.is_empty() {
                    pending = Some(PendingRows::joined(
                        pending,
                        rest.to_vec(),
                        rows.slice(0, rest.len())
                            .map_err(|error| error.to_string())?,
                    )?);
                }
                let last = rows
                    .slice(tokens.len() - 1, 1)
                    .map_err(|error| error.to_string())?;
                match next {
                    Some(next) => {
                        *tail = OwnHistoryTail::Anchored(PendingRows::joined(
                            pending,
                            vec![next],
                            last,
                        )?);
                        // Keep the anchor for the first draft.
                        (1, draft_from)
                    }
                    None => {
                        *tail = OwnHistoryTail::Open {
                            pending,
                            open: OpenFeature::Host(last),
                        };
                        if self.defer_prefill_priming {
                            return Ok(MethodEffects::default());
                        }
                        (0, draft_from)
                    }
                }
            }
        };
        let effects = self.flush(request, keep, HeadPhase::Priming { draft_from }, None)?;
        self.priming_draft_from = match &self.history {
            HistoryState::OwnHistory { tail, .. } if tail.pending_len() > keep => Some(draft_from),
            _ => None,
        };
        Ok(effects)
    }

    fn ready_proposals(&mut self, limit: usize) -> Option<(Vec<TokenId>, Vec<Guess>)> {
        self.take_proposed(limit)
    }

    fn propose(&mut self, request: RequestId, selects: &[SelectSpec]) -> Propose {
        if let Some((acceptable, front)) = self.take_proposed(selects.len()) {
            return Propose::Tokens { acceptable, front };
        }
        let entry_bound = self.entry_bound();
        let yielded = self.is_drafter_yielded();
        let generated = match &mut self.round {
            RoundStage::Proposed { .. } => unreachable!("handled above"),
            RoundStage::Declined | RoundStage::Entering { .. } | RoundStage::Drafting(_) => {
                return Propose::empty();
            }
            RoundStage::ResumeDraft(generated) if !yielded && generated.get() <= selects.len() => {
                *generated
            }
            stage @ (RoundStage::Idle | RoundStage::ResumeDraft(_)) => {
                if selects.is_empty() {
                    return Propose::empty();
                }
                // A round drafts a prepared width that fits what the request can
                // still produce, or nothing; only from its anchor's pair. A
                // fused-taps drafter under the controller that a round publishing no
                // feature left without it asks the controller still, which prepares
                // the next round's draft (`DraftController::generate`); any other
                // drafter without its anchor's pair drafts nothing. Launch costs
                // depend on the history the round reads, the target's position.
                match &self.history {
                    HistoryState::OwnHistory {
                        tail: OwnHistoryTail::Open { .. },
                        ..
                    } => return Propose::empty(),
                    HistoryState::TargetReading { anchor: None, .. }
                    | HistoryState::OwnHistory {
                        tail:
                            OwnHistoryTail::Empty
                            | OwnHistoryTail::Unanchored(_)
                            | OwnHistoryTail::Entered(_),
                        ..
                    } => {
                        let position = self.history.target_position();
                        let pld_match = self
                            .suffix
                            .lookup(selects.len())
                            .map(|m| (m.tokens.to_vec(), m.source_start));
                        if let WidthPolicy::Adaptive(control) = &mut self.width {
                            if self.drafter.fuses_taps() || pld_match.is_some() {
                                match control.generate_with_pld(
                                    selects.len(),
                                    position,
                                    false,
                                    pld_match.as_ref().map_or(0, |(t, _)| t.len()),
                                ) {
                                    DraftDecision::Pld { verified, front } => {
                                        let (proposal, source_start) =
                                            pld_match.expect("PLD decision requires suffix match");
                                        let count = verified.min(proposal.len()).min(selects.len());
                                        let front_count = front
                                            .min(proposal.len().saturating_sub(count))
                                            .min(selects.len().saturating_sub(count));
                                        control.drafted_pld(&proposal);
                                        self.round = RoundStage::Proposed {
                                            proposal: proposal.clone(),
                                            neural_len: 0,
                                            verified: Some(count),
                                        };
                                        return Propose::Tokens {
                                            acceptable: proposal[..count].to_vec(),
                                            front: proposal[count..count + front_count]
                                                .iter()
                                                .copied()
                                                .map(|token| Guess {
                                                    token,
                                                    kind: GuessKind::Chained,
                                                })
                                                .collect(),
                                        };
                                    }
                                    DraftDecision::Plain => {
                                        *stage = RoundStage::Declined;
                                    }
                                    DraftDecision::Neural(_) => {
                                        unreachable!("unanchored controller cannot generate neural proposals");
                                    }
                                }
                            }
                        }
                        return Propose::empty();
                    }
                    HistoryState::TargetReading { anchor: Some(_), .. }
                    | HistoryState::OwnHistory {
                        tail: OwnHistoryTail::Anchored(_) | OwnHistoryTail::AnchoredDevice { .. },
                        ..
                    } => {
                        let position = self.history.target_position();
                        let pld_match = self
                            .suffix
                            .lookup(selects.len())
                            .map(|m| (m.tokens.to_vec(), m.source_start));
                        let generated = match &mut self.width {
                            WidthPolicy::Adaptive(control) => match control.generate_with_pld(
                                selects.len(),
                                position,
                                true,
                                pld_match.as_ref().map_or(0, |(t, _)| t.len()),
                            ) {
                                DraftDecision::Pld { verified, front } => {
                                    let (proposal, source_start) =
                                        pld_match.expect("PLD decision requires suffix match");
                                    let count = verified.min(proposal.len()).min(selects.len());
                                    let front_count = front
                                        .min(proposal.len().saturating_sub(count))
                                        .min(selects.len().saturating_sub(count));
                                    control.drafted_pld(&proposal);
                                    self.round = RoundStage::Proposed {
                                        proposal: proposal.clone(),
                                        neural_len: 0,
                                        verified: Some(count),
                                    };
                                    return Propose::Tokens {
                                        acceptable: proposal[..count].to_vec(),
                                        front: proposal[count..count + front_count]
                                            .iter()
                                            .copied()
                                            .map(|token| Guess {
                                                token,
                                                kind: GuessKind::Chained,
                                            })
                                            .collect(),
                                    };
                                }
                                DraftDecision::Neural(g) => g,
                                DraftDecision::Plain => 0,
                            },
                            WidthPolicy::Fixed(budget) => {
                                budget.generated_within(selects.len().min(self.proposals))
                            }
                        };
                        let Some(generated) =
                            NonZeroUsize::new(generated).filter(|g| g.get() <= selects.len())
                        else {
                            *stage = RoundStage::Declined;
                            return Propose::empty();
                        };
                        generated
                    }
                }
            }
        };
        let draft_entry_bound = match self.max_entry_rows {
            Some(cap) => match self.drafter.form() {
                DraftForm::Chained => entry_bound.min(cap.saturating_sub(generated.get().saturating_sub(1)).max(1)),
                DraftForm::Block => entry_bound.min(cap),
            },
            None => entry_bound,
        };
        let (position, device_pairs, host_pairs) = match &self.history {
            HistoryState::OwnHistory {
                position,
                tail: OwnHistoryTail::Anchored(rows),
                ..
            } => {
                // Rounds that drafted nothing left their pairs pending: the drafter
                // enters them now, then this round drafts from its anchor.
                if rows.len() > draft_entry_bound {
                    let phase = self
                        .priming_draft_from
                        .map_or(HeadPhase::Generation, |draft_from| HeadPhase::Priming { draft_from });
                    let effects = self
                        .flush(request, 1, phase, Some(generated))
                        .expect("pending pairs slice by their own rows");
                    return Propose::Pending(effects.operations);
                }
                self.priming_draft_from = None;
                (*position, None, Some(rows.clone()))
            }
            HistoryState::OwnHistory {
                position,
                tail: OwnHistoryTail::AnchoredDevice { tokens, features },
                ..
            } => {
                if tokens.len() > draft_entry_bound {
                    let effects = self
                        .flush(request, 1, HeadPhase::Generation, Some(generated))
                        .expect("pending pairs slice by their own rows");
                    return Propose::Pending(effects.operations);
                }
                (*position, Some((tokens.clone(), features.clone())), None)
            }
            HistoryState::TargetReading {
                position,
                anchor: Some(anchor),
            } => (*position, None, Some(anchor.clone().into_pending())),
            HistoryState::TargetReading { anchor: None, .. }
            | HistoryState::OwnHistory {
                tail:
                    OwnHistoryTail::Empty
                    | OwnHistoryTail::Unanchored(_)
                    | OwnHistoryTail::Open { .. }
                    | OwnHistoryTail::Entered(_),
                ..
            } => return Propose::empty(),
        };
        debug_assert_eq!(
            self.round_state()
                .proposing(generated.get())
                .map(|(call, _)| call.map(|call| call.position)),
            Ok(Some(position)),
        );
        let transaction = match (device_pairs, host_pairs) {
            (Some((tokens, features)), None) => HeadTransaction::new_device(
                request,
                HeadPhase::Generation,
                tokens,
                features,
                position,
                selects[..generated.get()].to_vec(),
                self.drafter.form(),
            ),
            (None, Some(pairs)) => HeadTransaction::new(
                request,
                HeadPhase::Generation,
                pairs,
                position,
                selects[..generated.get()].to_vec(),
                self.drafter.form(),
            ),
            _ => unreachable!(),
        };
        let Ok(transaction) = transaction else {
            self.round = RoundStage::Declined;
            return Propose::empty();
        };
        let operation = transaction.operation().clone();
        self.round = RoundStage::Drafting(transaction);
        Propose::Pending(vec![operation])
    }

    fn observe(
        &mut self,
        request: RequestId,
        verification: Verification<'_>,
        reader: &mut dyn FeatureReader,
    ) -> Result<MethodEffects, String> {
        let name = self.drafter.name();
        if self.round.has_transaction() {
            return Err(format!(
                "{name} cannot observe while a drafter transaction is unresolved"
            ));
        }
        let accepted = verification.accepted;
        if verification.inputs.is_empty() || accepted == 0 || accepted > verification.inputs.len() {
            return Err(format!("{name} verification prefix is invalid"));
        }
        if verification.features.is_none() && matches!(self.width, WidthPolicy::Fixed(_)) {
            return Err(format!("{name} verification requires target features"));
        }
        self.round = RoundStage::Idle;
        self.suffix.push_tokens(&verification.inputs[1..accepted]);
        self.suffix.push_token(verification.next);
        if let WidthPolicy::Adaptive(control) = &mut self.width {
            let mut committed = verification.inputs[1..accepted].to_vec();
            committed.push(verification.next);
            control.committed(&committed);
            if let Some(mode) = std::env::var_os("MAGNITUDE_TRACE_DRAFT_WIDTH") {
                use std::fmt::Write as _;
                use std::io::Write as _;
                let choice = control.choice();
                let front = control.sealed_plan().map_or(0, |plan| plan.front);
                let mut line = String::with_capacity(256);
                let _ = write!(
                    line,
                    "draft width request={request:?} generated={} verified={} front={} look={} committed={} right={:.2?} ",
                    choice.generated,
                    choice.verified,
                    front,
                    choice.look,
                    committed.len(),
                    control.right(),
                );
                if mode == "verbose" {
                    let _ = writeln!(line, "measured={:.4?}", control.measured());
                } else {
                    let _ = writeln!(line, "measured={}", control.measured());
                }
                let _ = std::io::stderr().lock().write_all(line.as_bytes());
            }
        }
        let entry_bound = self.entry_bound();
        let yielded = self.is_drafter_yielded();
        let needs_maintenance = match &mut self.history {
            HistoryState::TargetReading { position, anchor } => {
                if anchor
                    .as_ref()
                    .is_some_and(|row| row.token != verification.inputs[0])
                {
                    return Err(format!(
                        "{name} pending anchor differs from the verified anchor"
                    ));
                }
                let Some(features) = verification.features.filter(|_| !yielded) else {
                    *anchor = None;
                    *position = position
                        .checked_add(accepted)
                        .ok_or_else(|| format!("{name} drafter position exhausted"))?;
                    return Ok(MethodEffects::default());
                };
                let transition = round_state_of(
                    DraftHistory::Target,
                    entry_bound,
                    *position,
                    usize::from(anchor.is_some()),
                    false,
                )
                .observed(accepted)?;
                // The accepted rows moved the target; the last one's feature
                // selected the next anchor.
                let last = Self::read(reader, features, accepted - 1, 1)?;
                *anchor = Some(AnchorRow::new(verification.next, last)?);
                *position = transition.appended.position();
                debug_assert_eq!(
                    round_state_of(DraftHistory::Target, entry_bound, *position, 1, false),
                    transition.appended
                );
                false
            }
            HistoryState::OwnHistory {
                position,
                tail,
                skipped,
            } => {
                match &*tail {
                    OwnHistoryTail::Anchored(rows)
                        if rows.last()
                            .is_some_and(|anchor| *anchor != verification.inputs[0]) =>
                    {
                        return Err(format!(
                            "{name} pending anchor differs from the verified anchor"
                        ));
                    }
                    OwnHistoryTail::AnchoredDevice { tokens, .. }
                        if tokens
                            .last()
                            .is_some_and(|anchor| *anchor != verification.inputs[0]) =>
                    {
                        return Err(format!(
                            "{name} pending anchor differs from the verified anchor"
                        ));
                    }
                    _ => {}
                }
                if yielded {
                    if matches!(tail, OwnHistoryTail::Entered(token) if *token != verification.inputs[0]) {
                        return Err(format!(
                            "{name} entered successor differs from the verified anchor"
                        ));
                    }
                    let dropped = tail.pending_len() + usize::from(tail.has_open());
                    *tail = OwnHistoryTail::Empty;
                    *skipped = skipped
                        .checked_add(dropped)
                        .and_then(|s| s.checked_add(accepted))
                        .ok_or_else(|| format!("{name} drafter position exhausted"))?;
                    return Ok(MethodEffects::default());
                }
                // After a replay the last replayed row's feature selected the anchor.
                let pending = match std::mem::replace(tail, OwnHistoryTail::Empty) {
                    OwnHistoryTail::Empty => None,
                    OwnHistoryTail::Entered(token) if token == verification.inputs[0] => None,
                    OwnHistoryTail::Entered(_) => {
                        return Err(format!(
                            "{name} entered successor differs from the verified anchor"
                        ));
                    }
                    OwnHistoryTail::Unanchored(pending) | OwnHistoryTail::Anchored(pending) => {
                        Some(pending)
                    }
                    OwnHistoryTail::AnchoredDevice { tokens, features } => {
                        let rows = Self::read(reader, features, 0, tokens.len())?;
                        Some(PendingRows::joined(None, tokens, rows)?)
                    }
                    OwnHistoryTail::Open { pending, open } => Some(PendingRows::joined(
                        pending,
                        vec![verification.inputs[0]],
                        Self::open_rows(reader, open)?,
                    )?),
                };
                // A round that published no feature (one drafting nothing under the
                // controller) leaves the drafter without the pairs of its rows'
                // successors: the next round cannot draft, and an own history goes
                // on past them from the next pair it is given.
                let Some(features) = verification.features else {
                    *tail = pending.map_or(OwnHistoryTail::Empty, OwnHistoryTail::Unanchored);
                    *skipped += accepted;
                    return Ok(MethodEffects::default());
                };
                let transition = round_state_of(
                    DraftHistory::Own,
                    entry_bound,
                    *position,
                    pending.as_ref().map_or(0, PendingRows::len),
                    false,
                )
                .observed(accepted)?;
                // Committed row i's feature selected the token after it: the next
                // accepted input, or the round's successor after the last row.
                let mut tokens = verification.inputs[1..accepted].to_vec();
                tokens.push(verification.next);
                if pending.is_none()
                    && transition.maintenance.is_none()
                    && matches!(self.drafter, Drafter::Mtp | Drafter::DFlash)
                    && features.is_device_backed()
                {
                    let joined_len = tokens.len();
                    *tail = OwnHistoryTail::AnchoredDevice { tokens, features };
                    debug_assert_eq!(
                        round_state_of(DraftHistory::Own, entry_bound, *position, joined_len, false),
                        transition.appended
                    );
                } else {
                    let rows = Self::read(reader, features, 0, accepted)?;
                    let joined = PendingRows::joined(pending, tokens, rows)?;
                    let joined_len = joined.len();
                    *tail = OwnHistoryTail::Anchored(joined);
                    debug_assert_eq!(
                        round_state_of(DraftHistory::Own, entry_bound, *position, joined_len, false),
                        transition.appended
                    );
                }
                transition.maintenance.is_some()
            }
        };
        if needs_maintenance {
            let phase = self
                .priming_draft_from
                .map_or(HeadPhase::Generation, |draft_from| HeadPhase::Priming { draft_from });
            let effects = self.flush(request, 1, phase, None)?;
            if let HistoryState::OwnHistory { tail, .. } = &self.history {
                if tail.pending_len() <= 1 {
                    self.priming_draft_from = None;
                }
            }
            return Ok(effects);
        }
        Ok(MethodEffects::default())
    }

    /// Publish target features on every round while the drafter is live in VRAM
    /// (`!is_drafter_yielded()`), keeping own-history cross-attention drafters
    /// (DFlash/DSpark and MTP) gap-free across temporary plain decode phases so
    /// re-probing never suffers skipped-token KV blindness (`skipped > 0`).
    /// When the drafter is runtime-yielded, suppresses feature publication
    /// completely so plain decode pays zero tap/fusion overhead.
    fn taps(&self) -> bool {
        !self.is_drafter_yielded()
    }

    fn publishes_behind(&self) -> bool {
        !self.is_drafter_yielded()
            && self.drafter.fuses_taps()
            && matches!(
                &self.width,
                WidthPolicy::Adaptive(control) if control.publishes_behind()
            )
    }

    fn reconcile(&mut self, operation: &Operation, outcome: Outcome) -> Result<(), String> {
        enum ReconcileKind {
            Enter(Option<NonZeroUsize>),
            Draft,
        }
        let name = self.drafter.name();
        let (transaction, kind) = match std::mem::replace(&mut self.round, RoundStage::Idle) {
            RoundStage::Entering {
                transaction,
                resume_draft,
            } => (transaction, ReconcileKind::Enter(resume_draft)),
            RoundStage::Drafting(transaction) => (transaction, ReconcileKind::Draft),
            other => {
                self.round = other;
                return Err(format!("{name} has no pending drafter transaction"));
            }
        };
        let drafted = transaction
            .reconcile(operation, outcome)
            .map_err(|error| format!("{name}: {error}"))?;
        // A drafter without history entered nothing: its position is the
        // target's, which only committed target rows move.
        if let HistoryState::OwnHistory { .. } = &self.history {
            let new_position = self.round_state().entered(drafted.entered)?.position();
            if let HistoryState::OwnHistory { position, .. } = &mut self.history {
                *position = new_position;
            }
        }
        match kind {
            ReconcileKind::Enter(Some(generated)) => {
                self.round = RoundStage::ResumeDraft(generated);
            }
            ReconcileKind::Enter(None) => {}
            ReconcileKind::Draft => {
                self.history.clear_pending();
                let mut proposal = drafted.proposal;
                let neural_len = proposal.len();
                if let WidthPolicy::Adaptive(control) = &mut self.width {
                    let graft_cap = self.max_verify_proposals.saturating_sub(neural_len);
                    let graft_match = if neural_len > 0
                        && neural_len == drafted.requested
                        && graft_cap > 0
                    {
                        self.suffix
                            .lookup_after(&proposal, graft_cap)
                            .map(|m| m.tokens.to_vec())
                    } else {
                        None
                    };
                    if let Some(graft) = graft_match {
                        control.drafted_with_graft(
                            drafted.requested,
                            &proposal,
                            drafted.confidence.as_deref(),
                            &graft,
                        );
                        proposal.extend_from_slice(&graft);
                    } else {
                        control.drafted(
                            drafted.requested,
                            &proposal,
                            drafted.confidence.as_deref(),
                        );
                    }
                }
                self.round = RoundStage::Proposed {
                    proposal,
                    neural_len,
                    verified: None,
                };
            }
        }
        Ok(())
    }

    fn timed(
        &mut self,
        launch: TimedLaunch,
        duration: Option<LaunchDuration>,
        sequences: usize,
        rows: usize,
    ) {
        if let WidthPolicy::Adaptive(control) = &mut self.width {
            control.timed(launch, duration, sequences, rows);
        }
    }

    fn outlook(&self) -> Option<DraftOutlook> {
        match (&self.width, &self.round) {
            (WidthPolicy::Adaptive(control), RoundStage::Proposed { verified: None, .. }) => {
                control.outlook()
            }
            _ => None,
        }
    }

    fn pass_plan(&self) -> Option<crate::DecodePassPlan> {
        match &self.width {
            WidthPolicy::Adaptive(control) => control.sealed_plan(),
            WidthPolicy::Fixed(_) => None,
        }
    }

    fn checkpoint(&self) -> Result<MethodCheckpoint, MethodCheckpointError> {
        if !self.round.is_idle() {
            return Err(MethodCheckpointError::Unresolved);
        }
        let state = match &self.history {
            HistoryState::TargetReading { position, .. } => {
                // The pending anchor is the sampled successor, outside the
                // retained prefix; its request's next chunk selects its own.
                DraftCheckpoint {
                    position: *position,
                    tail: DraftTail::EMPTY,
                    skipped: 0,
                }
            }
            HistoryState::OwnHistory {
                position,
                tail,
                skipped,
            } => {
                // The final pending token of an anchored tail is the sampled
                // successor, outside the retained target prefix. Export its
                // feature without that token; each restored request supplies its
                // own successor. An unanchored tail holds no successor: its
                // pairs are all inside the prefix.
                let tail = match tail {
                    OwnHistoryTail::Empty => DraftTail::EMPTY,
                    OwnHistoryTail::Entered(token) => DraftTail::Entered(*token),
                    OwnHistoryTail::Unanchored(pending) => DraftTail::Trailing {
                        pending: Some(pending.clone()),
                        open: None,
                    },
                    OwnHistoryTail::Open { pending, open } => DraftTail::Trailing {
                        pending: pending.clone(),
                        open: Some(open.clone()),
                    },
                    OwnHistoryTail::Anchored(rows) => {
                        let (pending, last) = rows.clone().opened();
                        DraftTail::Trailing {
                            pending,
                            open: Some(OpenFeature::Host(last)),
                        }
                    }
                    OwnHistoryTail::AnchoredDevice { tokens, features } => {
                        let rows = features
                            .read_rows_to_host(tokens.len())
                            .map_err(|_| MethodCheckpointError::Unresolved)?;
                        let pending = PendingRows::joined(None, tokens.clone(), rows)
                            .map_err(|_| MethodCheckpointError::Unresolved)?;
                        let (pending, last) = pending.opened();
                        DraftTail::Trailing {
                            pending,
                            open: Some(OpenFeature::Host(last)),
                        }
                    }
                };
                DraftCheckpoint {
                    position: *position,
                    tail,
                    skipped: *skipped,
                }
            }
        };
        Ok(self.drafter.checkpoint(state))
    }

    fn evict(&mut self) {
        self.history.reset();
        self.suffix.clear();
        self.round = RoundStage::Idle;
        self.priming_draft_from = None;
    }

    fn reclaimable(&self) -> u64 {
        match &self.history {
            HistoryState::TargetReading { anchor, .. } => {
                anchor.as_ref().map_or(0, |row| row.feature.bytes().len()) as u64
            }
            HistoryState::OwnHistory { tail, .. } => tail.host_bytes() as u64,
        }
    }
}

#[test]
fn deferred_head_flush_keeps_launch_boundaries_and_anchor() {
    let chunks: [&[u8]; 3] = [&[1, 2, 3], &[4], &[5, 6]];
    let mut pending = None;
    for bytes in chunks {
        let tokens = bytes.iter().map(|&v| TokenId(u32::from(v))).collect();
        let features = FeatureRows::new(bytes.into(), bytes.len()).unwrap();
        pending = Some(PendingRows::joined(pending, tokens, features).unwrap());
    }
    let source = OwnHistoryTail::Anchored(pending.unwrap());
    for (keep, bound) in [(0, None), (1, None), (0, Some(2)), (1, Some(4))] {
        let mut tail = source.clone();
        let mut entered = 0;
        while let Some((batch, next)) = tail.split_flush(keep, bound).unwrap() {
            let count = (6 - keep - entered).min(bound.unwrap_or(6));
            let (tokens, features) = batch.into_parts();
            assert_eq!(tokens.len(), count);
            for (i, token) in tokens.iter().enumerate() {
                let value = (entered + i + 1) as u8;
                assert_eq!((*token, features.bytes()[i]), (TokenId(u32::from(value)), value));
            }
            entered += count;
            tail = next;
            assert_eq!(tail.host_bytes(), 6 - entered);
        }
        assert_eq!(entered, 6 - keep);
        assert_eq!(tail.pending_len(), keep);
        assert_eq!(source.pending_len(), 6);
    }
}
