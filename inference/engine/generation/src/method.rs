use crate::{DraftOutlook, DraftRuntimeStats, DraftSummary, TimedLaunch};
use magnitude_executor::{
    ChainEntry, Demand, FeatureReader, FeatureRef, FeatureRows, FrontGrant, Guess, LaunchDuration, Operation, Outcome,
    RequestId, SelectSpec, StreamedVerifyPrior, TokenId, WeakFeatureRef,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MethodChoice {
    Plain,
    Mtp {
        proposals: u8,
    },
    /// A separate DFlash or DSpark draft model.
    DFlash {
        proposals: u8,
    },
    /// An external drafter running outside `magnitude-executor` (for example on
    /// Apple Neural Engine via CoreML or another separate accelerator).
    External {
        proposals: u8,
    },
}

impl MethodChoice {
    /// The most tokens one round drafts.
    pub fn proposals(self) -> usize {
        match self {
            Self::Plain => 0,
            Self::Mtp { proposals }
            | Self::DFlash { proposals }
            | Self::External { proposals } => usize::from(proposals),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MethodRequirements {
    /// Every prompt or replay chunk's demand.
    pub prefill_demand: Demand,
    /// Added to the prompt chunk that closes the prompt: the one selecting
    /// (or forcing) the first generated token. A drafter reading the
    /// target's history needs only that chunk's final feature.
    pub closing_demand: Demand,
    pub verify_demand: Demand,
    pub head: bool,
}

/// What a retained [`MethodCheckpoint`] can resume: its method family and, for
/// a drafter whose history already entered a successor token
/// (`DraftTail::Entered`), which successor it entered. Shared by lookup
/// (`MethodCheckpoint::resumes`) and retention deduplication
/// (`CheckpointCompatibility::subsumes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointCompatibility {
    Plain,
    Mtp { entered: Option<TokenId> },
    DFlash { entered: Option<TokenId> },
}

impl CheckpointCompatibility {
    /// Whether a checkpoint with this compatibility can resume a generation
    /// under `choice` whose next token past the checkpoint boundary is
    /// `successor`.
    pub fn resumes(self, choice: MethodChoice, successor: Option<TokenId>) -> bool {
        match (choice, self) {
            (MethodChoice::Plain, Self::Plain) => true,
            (MethodChoice::Mtp { .. }, Self::Mtp { entered })
            | (MethodChoice::DFlash { .. }, Self::DFlash { entered }) => {
                entered.is_none_or(|token| successor == Some(token))
            }
            _ => false,
        }
    }

    /// Whether an already-retained checkpoint with compatibility `self`
    /// serves every request that `other` would serve. A trailing drafter
    /// checkpoint (`entered: None`) serves every successor branch, so it
    /// subsumes both trailing and entered checkpoints of the same method; an
    /// entered checkpoint (`entered: Some(a)`) only subsumes another for the
    /// same token `a`, never a different successor `b` or a trailing one.
    pub fn subsumes(self, other: Self) -> bool {
        match (self, other) {
            (Self::Plain, Self::Plain) => true,
            (Self::Mtp { entered: None }, Self::Mtp { .. })
            | (Self::DFlash { entered: None }, Self::DFlash { .. }) => true,
            (Self::Mtp { entered: Some(a) }, Self::Mtp { entered: Some(b) })
            | (Self::DFlash { entered: Some(a) }, Self::DFlash { entered: Some(b) }) => a == b,
            _ => false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MethodCheckpoint {
    Plain,
    Mtp(DraftCheckpoint),
    DFlash(DraftCheckpoint),
}

impl MethodCheckpoint {
    pub fn compatibility(&self) -> CheckpointCompatibility {
        match self {
            Self::Plain => CheckpointCompatibility::Plain,
            Self::Mtp(state) => CheckpointCompatibility::Mtp {
                entered: state.entered(),
            },
            Self::DFlash(state) => CheckpointCompatibility::DFlash {
                entered: state.entered(),
            },
        }
    }

    /// Whether a generation under `choice` resumes from this checkpoint
    /// taken at `rows` target rows, where its path holds `successor` next
    /// (none past its path's end): it was taken under the same method, so
    /// the drafter history the retained state holds (or lacks) is the one
    /// the generation needs; a drafter's accounts for exactly those rows;
    /// and one that entered the successor of its rows
    /// (`DraftTail::Entered`) entered this path's.
    pub fn resumes(&self, choice: MethodChoice, rows: usize, successor: Option<TokenId>) -> bool {
        self.accounts_for(rows) && self.compatibility().resumes(choice, successor)
    }

    /// Whether the checkpoint accounts for exactly `rows` target rows, so it
    /// resumes beside a target state of that position.
    pub fn accounts_for(&self, rows: usize) -> bool {
        match self {
            Self::Plain => true,
            Self::Mtp(checkpoint) | Self::DFlash(checkpoint) => checkpoint.target_rows() == rows,
        }
    }

    /// Host bytes the checkpoint keeps.
    pub fn retained_bytes(&self) -> u64 {
        match self {
            Self::Plain => 0,
            Self::Mtp(checkpoint) | Self::DFlash(checkpoint) => checkpoint.retained_bytes(),
        }
    }
}

/// A target-conditioned drafter's reconciled state at a numerical boundary:
/// its position, where its history ends against the target's rows, and the
/// target rows its history omits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftCheckpoint {
    pub(crate) position: usize,
    pub(crate) tail: DraftTail,
    /// Target rows the drafter's history omits (`DrafterState::skipped`).
    pub(crate) skipped: usize,
}

impl DraftCheckpoint {
    /// The successor token already entered into the drafter's history, if any.
    pub fn entered(&self) -> Option<TokenId> {
        match self.tail {
            DraftTail::Trailing { .. } => None,
            DraftTail::Entered(token) => Some(token),
        }
    }
}

/// Where a drafter's history ends against the target's rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DraftTail {
    /// Short of the target's rows: `pending` pairs, read on the host, await
    /// entry, then `open`, the target's last row's feature, awaits its
    /// successor token. Both none only before the first chunk, or where
    /// every pair is entered and no feature is held.
    Trailing {
        pending: Option<PendingRows>,
        open: Option<OpenFeature>,
    },
    /// Level with them: the head entered the successor of the target's last
    /// row, this token, with that row's feature. A head decoding in front
    /// passes enters each selecting step's selection on the device behind
    /// it (`FrontState`), so its history holds a token of its path the
    /// target's rows do not.
    Entered(TokenId),
}

impl DraftTail {
    /// Nothing awaits entry.
    pub(crate) const EMPTY: Self = Self::Trailing { pending: None, open: None };

    /// Target rows past the head's entered ones it accounts for: each
    /// pending pair and the open feature.
    pub(crate) fn rows(&self) -> usize {
        match self {
            Self::Trailing { pending, open } => {
                pending.as_ref().map_or(0, |rows| rows.tokens.len()) + usize::from(open.is_some())
            }
            Self::Entered(_) => 0,
        }
    }

    /// Host bytes it holds.
    pub(crate) fn host_bytes(&self) -> usize {
        match self {
            Self::Trailing { pending, open } => {
                pending.as_ref().map_or(0, |rows| rows.features.bytes().len())
                    + open.as_ref().map_or(0, OpenFeature::host_bytes)
            }
            Self::Entered(_) => 0,
        }
    }
}

/// One target feature awaiting its successor token. Device rows are owned by
/// executor numerical state; checkpoints never retain a graph output arena.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum OpenFeature {
    Host(FeatureRows),
    Device(WeakFeatureRef),
}

impl OpenFeature {
    pub(crate) fn host_bytes(&self) -> usize {
        match self {
            Self::Host(rows) => rows.bytes().len(),
            Self::Device(_) => 0,
        }
    }
}

/// Complete head input pairs: each token with the target feature of the
/// row before it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PendingRows {
    pub(crate) tokens: Vec<TokenId>,
    pub(crate) features: FeatureRows,
}

impl PendingRows {
    /// `pending` with the pairs of `tokens` and their `features` after it.
    pub(crate) fn joined(pending: Option<Self>, tokens: Vec<TokenId>, features: FeatureRows) -> Result<Self, String> {
        if tokens.len() != features.rows() {
            return Err("drafter pairs differ from their feature rows".into());
        }
        Ok(match pending {
            None => Self { tokens, features },
            Some(mut pending) => {
                pending.features = pending.features.concat(&features).map_err(|error| error.to_string())?;
                pending.tokens.extend(tokens);
                pending
            }
        })
    }

    /// Its pairs but the last, and the last pair's feature: the pairs of a
    /// retained prefix whose last row's successor, the last pair's token,
    /// lies past it.
    pub(crate) fn opened(self) -> (Option<Self>, FeatureRows) {
        let last = self.tokens.len() - 1;
        let open = self.features.slice(last, 1).expect("pending row shape");
        let rest = (last > 0).then(|| Self {
            tokens: self.tokens[..last].to_vec(),
            features: self.features.slice(0, last).expect("pending row shape"),
        });
        (rest, open)
    }

    /// Split off the leading `count` pairs (`1 <= count <= self.tokens.len()`),
    /// returning the prefix and any remaining suffix.
    pub(crate) fn split_prefix(self, count: usize) -> Result<(Self, Option<Self>), String> {
        if count == 0 || count > self.tokens.len() {
            return Err("invalid pending-row split boundary".into());
        }
        if count == self.tokens.len() {
            return Ok((self, None));
        }
        let rest_len = self.tokens.len() - count;
        let head = Self {
            tokens: self.tokens[..count].to_vec(),
            features: self
                .features
                .slice(0, count)
                .map_err(|error| error.to_string())?,
        };
        let tail = Self {
            tokens: self.tokens[count..].to_vec(),
            features: self
                .features
                .slice(count, rest_len)
                .map_err(|error| error.to_string())?,
        };
        Ok((head, Some(tail)))
    }
}

impl DraftCheckpoint {
    /// A trailing checkpoint with no pending pairs or open feature at `rows`
    /// target rows (compatible with any successor token).
    pub const fn trailing_at(rows: usize) -> Self {
        Self {
            position: rows,
            tail: DraftTail::EMPTY,
            skipped: 0,
        }
    }

    /// A checkpoint at `rows` target rows whose drafter history has already
    /// entered `token` as the successor of its last target row.
    pub const fn entered_at(rows: usize, token: TokenId) -> Self {
        Self {
            position: rows,
            tail: DraftTail::Entered(token),
            skipped: 0,
        }
    }

    pub const fn position(&self) -> usize {
        self.position
    }

    /// Target rows this state accounts for: every entered head row (each
    /// pairs a target row's feature with its successor), every pending
    /// pair, the open feature, and the rows whose pairs it omits.
    pub fn target_rows(&self) -> usize {
        self.position + self.tail.rows() + self.skipped
    }

    pub fn retained_bytes(&self) -> u64 {
        self.tail.host_bytes() as u64
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MethodCheckpointError {
    Unresolved,
    Unsupported,
}

impl std::fmt::Display for MethodCheckpointError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unresolved => formatter.write_str("cannot checkpoint unresolved method work"),
            Self::Unsupported => formatter.write_str("method does not support checkpoints"),
        }
    }
}

impl std::error::Error for MethodCheckpointError {}

#[derive(Clone, Debug)]
pub struct Verification<'a> {
    pub inputs: &'a [TokenId],
    /// Committed input rows, the anchor included.
    pub accepted: usize,
    pub next: TokenId,
    pub features: Option<FeatureRef>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Propose {
    Tokens {
        acceptable: Vec<TokenId>,
        front: Vec<Guess>,
    },
    Pending(Vec<Operation>),
}

impl Propose {
    pub fn empty() -> Self {
        Self::Tokens {
            acceptable: Vec::new(),
            front: Vec::new(),
        }
    }
}

/// Executor work a method's state transition requires.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MethodEffects {
    pub operations: Vec<Operation>,
}

/// The next round of a method decoding in front passes
/// ([`MethodState::front`]), by the form its grant gives and where the
/// head's history ends.
#[derive(Clone, Debug, PartialEq)]
pub enum FrontEntry {
    /// Depth-0 plain pass: runs the exact row alone with no feature demand and
    /// no head chain behind it, skipping the head for this step.
    Plain,
    /// The head holds every pair up to the pass's pending token, and the
    /// grant is a front pass's: the pass enters its exact row's selection
    /// behind it on the device, from here.
    Chain(ChainEntry),
    /// The head holds every pair up to the pass's pending token, and the
    /// grant is a verify pass's: the pass enters nothing behind it, its
    /// accepted rows' pairs reaching the head through the host
    /// ([`MethodState::observe`]).
    Verify,
    /// The head trails the target: the head transaction that enters the
    /// pairs it lacks on the host and drafts the next pass's chain from the
    /// last; the pass follows it, by its own grant.
    Pending(Vec<Operation>),
}

pub trait Method: Send + Sync {
    /// Whether each entered head row consumes its target feature's successor token.
    fn priming_requires_successor(&self) -> bool { false }
    /// Whether the drafter's history embeds every prompt token. Such a
    /// drafter cannot enter prompt rows whose input is not a token (a media
    /// span's rows are the projector's, under a placeholder token).
    fn embeds_prompt_tokens(&self) -> bool;
    fn identity(&self) -> &str;
    /// Structured method family and proposal capacity.
    fn capability(&self) -> MethodChoice;
    fn requires(&self) -> MethodRequirements;
    /// The most proposals one round may draft.
    fn proposals(&self) -> usize;
    /// Whether this method supports snapshotting and restoring per-request
    /// checkpoints for prefix caching. Defaults to `true`.
    fn supports_checkpoints(&self) -> bool {
        true
    }
    /// The most proposals one verification pass may carry (at least
    /// [`Self::proposals`]; wider when zero-cost suffix leaf-grafting extends
    /// a block drafter's linear verify spine).
    fn max_verify_proposals(&self) -> usize {
        self.proposals()
    }
    fn create(&self, checkpoint: Option<&MethodCheckpoint>)
    -> Result<Box<dyn MethodState>, String>;
    /// Whether its generations decode in front passes
    /// (`magnitude_executor::TwoRowDecode`) on the chain the MTP head makes,
    /// each in the form its launch grants, and never propose on their own:
    /// the MTP method of a head of its own history on a load that fronts
    /// ([`crate::Mtp::fronting`]). Any other drafts, or decodes plainly,
    /// one row a pass.
    fn decodes_two_rows(&self) -> bool {
        false
    }
    /// Observe the streamed target verify prior for the upcoming decode
    /// round. Drafting methods with an adaptive controller forward this to
    /// their shared [`crate::DraftLoad`].
    fn observe_streamed_prior(&self, _prior: Option<StreamedVerifyPrior>) {}
    /// Observe the load's analytical [`magnitude_cost_model::LaunchPrices`]
    /// snapshot for unmeasured draft/verify launch priors.
    fn observe_launch_prices(&self, _prices: Option<magnitude_cost_model::LaunchPrices>) {}
    /// Notify the method whether the executor has runtime-yielded the drafter's
    /// memory back to the expert bank.
    fn observe_drafter_yielded(&self, _yielded: bool) {}
    /// Notify the method whether the executor's expert bank is actively running
    /// initial SSD -> RAM/VRAM cover reads (updated unconditionally on every
    /// decode step, decoupled from `Option<StreamedVerifyPrior>`).
    fn observe_cover_reading(&self, _cover_reading: bool) {}
    /// Live adaptive drafting snapshot for runtime drafter memory yield
    /// (`None` for fixed/non-adaptive methods).
    fn draft_runtime_stats(&self) -> Option<DraftRuntimeStats> {
        None
    }
    /// Whether this method uses runtime adaptive drafting control eligible for
    /// runtime drafter memory yield.
    fn is_adaptive_draft(&self) -> bool {
        false
    }
    /// Finite sliding-window bound (`Some(W)`, e.g. `Some(128)` for DSpark)
    /// when every layer of the drafter's own history is a finite sliding window
    /// with zero recurrent state. Non-closing prefill chunks strictly more than
    /// `W` tokens before the next retention checkpoint or prompt end are
    /// evicted before any draft reads them, so prefill skips target feature
    /// fusion and drafter priming on those chunks (preserving `windowed_tail`).
    fn history_window(&self) -> Option<usize> {
        None
    }
}

/// Where and how a prompt chunk's drafter entry primes on the device behind
/// the chunk ([`MethodState::device_priming`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevicePriming {
    /// Drafter KV position of the first entry row this chunk will enter.
    pub position: usize,
    /// Target rows omitted from the drafter's history (`skipped`), so the
    /// chunk's `draft_from` horizon maps to `horizon.saturating_sub(skipped)`.
    pub skipped: usize,
    /// Whether a successor-dependent (`boundary`) drafter pairs the chunk's
    /// first token with a live on-device boundary feature from the previous
    /// chunk. Always `false` for feature-only drafters, fresh prompts, or a
    /// chunk whose first token was already entered (`DraftTail::Entered`).
    pub pairs_previous: bool,
}

/// Per-request method state remains confined to its owner thread.
pub trait MethodState {
    /// Clone request-local method state for a fallible transition.
    fn fork_transition(&self) -> Box<dyn MethodState>;
    /// Where and how a prompt chunk enters the drafter on the device behind
    /// the chunk (a target-conditioned drafter with no host rows pending);
    /// `None` when chunks are entered by method work after they commit.
    fn device_priming(&self) -> Option<DevicePriming>;
    /// Flush any pending host drafter tail before a prompt prefill chunk starts
    /// so subsequent chunks run with on-device priming ([`Self::device_priming`]).
    /// `next_token` is the prompt token at the current resident position (the
    /// successor of any open host feature). Returns empty effects when already
    /// ready for on-device priming, deferring prefill priming, or non-priming.
    fn prepare_prefill(
        &mut self,
        _request: RequestId,
        _next_token: TokenId,
        _draft_from: usize,
    ) -> Result<MethodEffects, String> {
        Ok(MethodEffects::default())
    }
    /// Enter a committed target chunk. `next` is the token the chunk's last
    /// row selected, when it selected one; `draft_from` is the position the
    /// first draft after this history anchors at (the prefilled length).
    /// `primed` rows of the chunk's entry were drafted on the device behind
    /// it (see [`MethodState::priming_position`]). `features` are present
    /// exactly when the chunk demanded them (`prefill_demand`, and
    /// `closing_demand` when the chunk closes the prompt).
    #[allow(clippy::too_many_arguments)]
    fn prime(
        &mut self,
        request: RequestId,
        tokens: &[TokenId],
        next: Option<TokenId>,
        features: Option<FeatureRef>,
        draft_from: usize,
        primed: Option<usize>,
        reader: &mut dyn FeatureReader,
    ) -> Result<MethodEffects, String>;
    /// Propose one token per selection (keyed by the target's position), or
    /// return the executor work that drafts them. A state decoding in front
    /// passes proposes nothing and is never asked ([`Self::front`]).
    fn propose(&mut self, request: RequestId, selects: &[SelectSpec]) -> Propose;
    /// Return already-drafted proposals for this round within `limit`,
    /// avoiding selection-control construction on the verify half of a
    /// speculative round.
    fn ready_proposals(&mut self, _limit: usize) -> Option<(Vec<TokenId>, Vec<Guess>)> {
        None
    }
    /// The next round of a state decoding in front passes
    /// ([`Method::decodes_two_rows`]), of pending token `pending`, its pass
    /// in the form `grant` gives; where its head trails the target, the
    /// head transaction drafting the chain first, a proposal per `selects`.
    /// It is asked in place of [`Self::propose`]; any other state never is.
    fn front(
        &mut self,
        _request: RequestId,
        _pending: TokenId,
        _grant: FrontGrant,
        _selects: &[SelectSpec],
    ) -> Result<FrontEntry, String> {
        unreachable!("a drafting method's decode proposes, decoding in no front pass")
    }
    /// Whether its head trails the target, so that its next decode round
    /// is the head transaction drafting the chain ([`Self::front`]), of a
    /// state decoding in front passes. Any other state is never asked.
    fn trails(&self) -> bool {
        unreachable!("a drafting method's head drafts no chain for a front pass")
    }
    /// Whether this state can enter a front/verify pass on its next decode
    /// round even when its chain is empty: either its head trails the target
    /// ([`Self::trails`]) or it is ready to re-anchor after skipped depth-0
    /// plain passes ([`Self::front`]).
    fn can_front(&self) -> bool {
        self.trails()
    }
    fn observe(
        &mut self,
        request: RequestId,
        verification: Verification<'_>,
        reader: &mut dyn FeatureReader,
    ) -> Result<MethodEffects, String>;
    /// Whether this round's target step, once it verifies no proposal,
    /// publishes its rows' features (`MethodRequirements::verify_demand`):
    /// a method reading them only to draft takes them only for a round it
    /// drafts from next. Asked after `propose`.
    fn taps(&self) -> bool {
        true
    }
    /// Whether the decode queued behind this round's target step, which
    /// publishes no feature, publishes its own: the next round prepares to
    /// draft as that decode. Asked after `propose`.
    fn publishes_behind(&self) -> bool {
        false
    }
    /// Consume the outcome of the exact operation `propose` returned.
    fn reconcile(&mut self, operation: &Operation, outcome: Outcome) -> Result<(), String>;
    /// A launch carrying this request's work finished: `rows` rows of
    /// `sequences` requests, in `duration` when it replayed its graph.
    fn timed(
        &mut self,
        _launch: TimedLaunch,
        _duration: Option<LaunchDuration>,
        _sequences: usize,
        _rows: usize,
    ) {
    }
    /// The drafted block this request's next target round verifies, when
    /// the method chooses how much of it to verify.
    fn outlook(&self) -> Option<DraftOutlook> {
        None
    }
    /// The single-owner [`crate::DecodePassPlan`] sealed by an adaptive
    /// drafter for the upcoming target round, if any.
    fn pass_plan(&self) -> Option<crate::DecodePassPlan> {
        None
    }
    /// Whether this state currently suppresses head priming and feature demands
    /// (e.g. while the drafter is runtime-yielded).
    fn suppresses_head_work(&self) -> bool {
        false
    }
    /// Suspend optional drafter work after the executor runtime-yielded the
    /// drafter while keeping the adaptive method alive for PLD and future
    /// re-probe. Aborts any unresolved head transaction or in-flight round
    /// decision, releases buffered host/device conditioning rows, and folds
    /// unentered rows into `skipped` so checkpoints and subsequent rounds
    /// remain exact and contiguous with target history.
    fn suspend_for_yield(&mut self) {}
    /// Per-request drafting summary for `tracing::info!` telemetry, if tracked.
    fn draft_summary(&self) -> Option<(&'static str, DraftSummary)> {
        None
    }
    fn checkpoint(&self) -> Result<MethodCheckpoint, MethodCheckpointError>;
    fn evict(&mut self);
    fn reclaimable(&self) -> u64;
}

#[cfg(test)]
mod tests {
    use super::{DraftCheckpoint, DraftTail, MethodCheckpoint};

    /// A drafter's checkpoint resumes only beside a target state of exactly
    /// the rows it accounts for (its entered rows and the rows it omits): a
    /// stop whose checkpoint trails or leads the target's rows is not a
    /// resume point. A plain request's checkpoint accounts for any rows.
    #[test]
    fn a_checkpoint_accounts_only_for_its_own_rows() {
        let draft = DraftCheckpoint { position: 70, tail: DraftTail::EMPTY, skipped: 2 };
        for checkpoint in [MethodCheckpoint::Mtp(draft.clone()), MethodCheckpoint::DFlash(draft)] {
            assert!(checkpoint.accounts_for(72), "{checkpoint:?}");
            assert!(!checkpoint.accounts_for(70), "{checkpoint:?}: rows it omits are still its own");
            assert!(!checkpoint.accounts_for(73), "{checkpoint:?}: a row it has not seen");
        }
        assert!(MethodCheckpoint::Plain.accounts_for(5));
    }
}
