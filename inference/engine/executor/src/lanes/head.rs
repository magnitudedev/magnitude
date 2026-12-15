//! Sole join of head rows, tentative state, conditioning, and pooled memory.

use crate::{
    FeatureRows, InvariantError, OutputLease, WorkspaceLease, PoolClass,
    ResourceDomainId,
};
use magnitude_batching::{coalesce_spans, FrontContinuation, HeadPasses, ValidatedHeadBatch};
use magnitude_state::{SequenceState, StateStore, TentativeAdvance};
use std::rc::Rc;

/// Device-resident conditioning features held alive for a head launch:
/// either a pooled target graph output or an independently owned device row
/// (such as a closing prefill chunk's boundary feature).
pub struct DeviceFeatures(DeviceFeaturesInner);

enum DeviceFeaturesInner {
    Graph(crate::GraphOutputTensor),
    Owned(crate::FeatureRef),
}

impl DeviceFeatures {
    pub fn graph(tensor: crate::GraphOutputTensor) -> Self {
        Self(DeviceFeaturesInner::Graph(tensor))
    }

    pub fn owned(feature: crate::FeatureRef) -> Result<Self, crate::ResourceError> {
        feature.allocation().tensor()?;
        Ok(Self(DeviceFeaturesInner::Owned(feature)))
    }

    pub fn tensor(&self) -> &seismic::Tensor {
        match &self.0 {
            DeviceFeaturesInner::Graph(tensor) => tensor.tensor(),
            DeviceFeaturesInner::Owned(feature) => feature
                .allocation()
                .tensor()
                .expect("invariant violated: DeviceFeatures::owned verified tensor presence"),
        }
    }
}

impl From<crate::GraphOutputTensor> for DeviceFeatures {
    fn from(tensor: crate::GraphOutputTensor) -> Self {
        Self::graph(tensor)
    }
}

/// What conditions a head launch's entry rows.
pub enum HeadConditioning {
    /// Per slot, the host rows conditioning its entry rows in row order.
    Rows(Vec<FeatureRows>),
    /// A lone slot's entry rows, conditioned by the leading rows of a target
    /// feature output on the device (`[rows, hidden]` activation rows): a
    /// prompt chunk's entry drafted behind the chunk, or a closing boundary
    /// feature. Holding the output keeps its backing from recycling until the
    /// entry is drafted.
    Features {
        current: DeviceFeatures,
        previous: Option<crate::FeatureRef>,
    },
    /// A front launch's entry rows (`HeadPasses::Front`), behind the
    /// selecting target step whose outputs it reads on the device. Holding
    /// them keeps their arenas from recycling until the launch has run.
    Front(FrontReads),
}

/// The target step a front launch runs behind, as its rows read it: entry
/// row `r` (in batch order) embeds the step's selection `r`, is conditioned
/// by `features`, and its chain (`guess_chain`) reads the token row the step
/// ran it on, `tokens` row `r`.
pub struct FrontReads {
    /// The step's `[rows, 2]` (token, status) selections.
    pub selected: crate::GraphOutputTensor,
    /// The step's input tokens, as indices or a selection lease. Row `r` is the one
    /// selection `r` was made on: a decode pass's own, the prompt's closing
    /// chunk's from its last row on.
    pub tokens: crate::GraphOutputTensor,
    pub features: FrontFeatures,
}

/// What conditions a front launch's entry rows.
pub enum FrontFeatures {
    /// A decode pass's: its feature output, row `r` conditioning entry row
    /// `r` (`[rows, width]`).
    Rows(crate::GraphOutputTensor),
    /// The prompt's closing chunk's lone entry row: its boundary feature,
    /// the output feature of the chunk's last row.
    Boundary(crate::FeatureRef),
}

/// The accepted target history a launch of a head without a store reads:
/// each slot's accepted target state, held unchanged while the launch is in
/// flight, and per head block the target history it binds.
pub struct TargetReads {
    /// Per slot, the request's accepted target state at the anchor.
    pub states: Vec<SequenceState>,
    /// Per head block, in block order.
    pub history: Vec<TargetHistoryRead>,
}

/// The target history one head block's attention binds.
pub struct TargetHistoryRead {
    /// The target store's stored history domain the block reads: the index
    /// of its row tables in the launch's rows.
    pub domain: usize,
    /// The source layer's history planes, in plane-descriptor order.
    pub planes: Vec<seismic::Tensor>,
}

/// The state and conditioning a head launch addresses.
pub enum HeadState {
    /// A head with its own state store: tentative advances per slot, entry-row
    /// conditioning, and whether windowed history domains keep the entry rows.
    Owned {
        advances: Vec<TentativeAdvance>,
        conditioning: HeadConditioning,
        /// Whether windowed history domains keep these entry rows: false for
        /// priming rows every window drops before the first draft reads it.
        windowed: bool,
    },
    /// A head without a store: accepted target history held unchanged while
    /// the launch is in flight, conditioned by host feature rows per slot.
    TargetReads {
        reads: TargetReads,
        conditioning: Vec<FeatureRows>,
    },
}

pub struct HeadLaunchInputs {
    batch: ValidatedHeadBatch,
    state: HeadState,
    graph_workspace: WorkspaceLease,
    graph_output: OutputLease,
}

impl HeadLaunchInputs {
    pub fn new(
        batch: ValidatedHeadBatch,
        advances: Vec<TentativeAdvance>,
        conditioning: HeadConditioning,
        windowed: bool,
        graph_workspace: WorkspaceLease,
        graph_output: OutputLease,
    ) -> Self {
        Self {
            batch,
            state: HeadState::Owned {
                advances,
                conditioning,
                windowed,
            },
            graph_workspace,
            graph_output,
        }
    }

    /// A launch of a head without a store: its rows read `reads` and append
    /// nowhere.
    pub fn reading_target(
        batch: ValidatedHeadBatch,
        reads: TargetReads,
        conditioning: Vec<FeatureRows>,
        graph_workspace: WorkspaceLease,
        graph_output: OutputLease,
    ) -> Self {
        Self {
            batch,
            state: HeadState::TargetReads {
                reads,
                conditioning,
            },
            graph_workspace,
            graph_output,
        }
    }

    /// The state a refused launch returns to its owner.
    pub(crate) fn into_state(self) -> HeadState {
        self.state
    }

    fn validate(
        &self,
        store: &Rc<StateStore>,
        domain: &ResourceDomainId,
        row_bytes: usize,
    ) -> Result<(), InvariantError> {
        if self.graph_workspace.domain() != domain || self.graph_output.domain() != domain {
            return Err(InvariantError {
                context: "head launch",
                detail: "workspace or output lease differs from head domain/class".into(),
            });
        }
        match &self.state {
            HeadState::Owned {
                advances,
                conditioning,
                windowed: _,
            } => self.validate_owned(advances, conditioning, store, domain, row_bytes),
            HeadState::TargetReads {
                reads,
                conditioning,
            } => self.validate_reads(reads, conditioning, store, row_bytes),
        }
    }

    /// Check a launch reading target history: one entry row per slot at its
    /// state's position, reading exactly the state's accepted rows in every
    /// stored domain and appending nowhere.
    fn validate_reads(
        &self,
        reads: &TargetReads,
        conditioning: &[FeatureRows],
        store: &Rc<StateStore>,
        row_bytes: usize,
    ) -> Result<(), InvariantError> {
        let invalid = |detail: String| InvariantError {
            context: "head launch",
            detail,
        };
        if self.batch.passes() != HeadPasses::Chained
            || self.batch.steps() == 0
            || self.batch.actual_slots() != reads.states.len()
            || self.batch.actual_slots() != conditioning.len()
            || self.batch.actual_rows() != self.batch.actual_slots()
        {
            return Err(invalid(
                "slot, target state, and conditioning counts disagree".into(),
            ));
        }
        let domains = store.history_domains().collect::<Vec<_>>();
        if reads
            .history
            .iter()
            .any(|read| read.domain >= domains.len())
        {
            return Err(invalid("a head block reads no stored target domain".into()));
        }
        for (index, ((slot, state), rows)) in self
            .batch
            .slots()
            .zip(&reads.states)
            .zip(conditioning)
            .enumerate()
        {
            if !state.belongs_to(store) {
                return Err(invalid(format!("slot {index} reads another store")));
            }
            if slot.rows() != 1 || rows.rows() != 1 || rows.row_bytes() != row_bytes {
                return Err(invalid(format!("slot {index} is not one conditioned row")));
            }
            for &domain in &domains {
                let from = store
                    .history_domain_kind(domain)
                    .visible_from(state.position());
                let visible = state
                    .visible_ranges(domain, from)
                    .into_iter()
                    .map(|(start, count)| {
                        let end = start.checked_add(count)?;
                        Some([i32::try_from(start).ok()?, i32::try_from(end).ok()?])
                    })
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| {
                        invalid(format!(
                            "slot {index} history range exceeds packed coordinates"
                        ))
                    })?;
                let history = slot
                    .history(domain.0)
                    .ok_or_else(|| invalid(format!("slot {index} lacks a history domain")))?;
                if history
                    .destinations
                    .iter()
                    .any(|destination| *destination != -1)
                    || self
                        .batch
                        .chain_destinations(index, domain.0)
                        .iter()
                        .any(|destination| *destination != -1)
                {
                    return Err(invalid(format!("slot {index} appends target history")));
                }
                if history.visible.iter().any(|row| {
                    row.len() < visible.len()
                        || row[..visible.len()] != visible[..]
                        || row[visible.len()..]
                            .iter()
                            .any(|padding| *padding != [0, 0])
                }) {
                    return Err(invalid(format!(
                        "slot {index} visibility differs from accepted target state"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Check a front launch's reads of its target step: every one holds
    /// the batch's class rows, a decode pass's at most the decode form's
    /// rows (VERIFY_ROWS, the extent of the chain's queued rows), and the
    /// closing chunk's one entry row is conditioned by a boundary feature
    /// of this domain. Its `continuing` rows, the batch's, fit the decode
    /// form's rows.
    fn validate_front(
        &self,
        reads: &FrontReads,
        continuing: &[Option<FrontContinuation>],
        domain: &ResourceDomainId,
    ) -> Result<(), String> {
        use magnitude_kernels::entries::constants::VERIFY_ROWS;
        let rows = self.batch.class().rows();
        let holds = |tensor: &crate::GraphOutputTensor| match tensor.extents() {
            [held, ..] => usize::try_from(*held).is_ok_and(|held| held >= rows),
            [] => false,
        };
        let pairs = |tensor: &crate::GraphOutputTensor| matches!(tensor.extents(), [_, 2]);
        let indices = matches!(reads.tokens.extents(), [_])
            && reads.tokens.element() == seismic::Element::i32();
        if !holds(&reads.selected) || !pairs(&reads.selected) || !holds(&reads.tokens)
            || !(indices || reads.tokens.device_selection_tokens().is_some())
        {
            return Err(format!("a front launch's selections or token rows hold fewer than its {rows} class rows"));
        }
        if continuing.len() > VERIFY_ROWS as usize {
            return Err(format!(
                "a front launch's {} queued rows exceed the decode form's {VERIFY_ROWS}",
                continuing.len()
            ));
        }
        match &reads.features {
            FrontFeatures::Rows(features) => {
                if rows > VERIFY_ROWS as usize {
                    return Err(format!("a front decode launch's {rows} class rows exceed the decode form's {VERIFY_ROWS}"));
                }
                if !holds(features) {
                    return Err(format!("a front launch's features hold fewer than its {rows} class rows"));
                }
            }
            FrontFeatures::Boundary(boundary) => {
                if self.batch.actual_slots() != 1 || self.batch.actual_rows() != 1 || !boundary_feature(boundary, domain) {
                    return Err("a closing chunk's front launch is not one entry row behind its boundary feature".into());
                }
            }
        }
        Ok(())
    }

    fn validate_owned(
        &self,
        advances: &[TentativeAdvance],
        conditioning: &HeadConditioning,
        store: &Rc<StateStore>,
        domain: &ResourceDomainId,
        row_bytes: usize,
    ) -> Result<(), InvariantError> {
        let invalid = |detail: String| InvariantError {
            context: "head launch",
            detail,
        };
        // A front launch's slots are conditioned by its step's rows
        // (`validate_front`).
        let conditioned = match conditioning {
            HeadConditioning::Rows(rows) => Some(rows.len()),
            HeadConditioning::Features { .. } => Some(1),
            HeadConditioning::Front(_) => None,
        };
        if self.batch.actual_slots() != advances.len()
            || conditioned.is_some_and(|conditioned| conditioned != self.batch.actual_slots())
        {
            return Err(invalid(
                "slot, advance, and conditioning counts disagree".into(),
            ));
        }
        // A front batch is a front launch's alone.
        match (conditioning, self.batch.continuing()) {
            (HeadConditioning::Front(reads), Some(continuing)) => {
                self.validate_front(reads, continuing, domain).map_err(invalid)?;
            }
            (HeadConditioning::Rows(_) | HeadConditioning::Features { .. }, None) => {}
            _ => return Err(invalid("a front launch and its batch disagree".into())),
        }
        for (index, (slot, advance)) in self.batch.slots().zip(advances).enumerate() {
            let binding = advance.bindings();
            if i32::try_from(binding.previous_bank).ok() != Some(slot.bank())
                || i32::try_from(binding.following_bank).ok() != Some(slot.following_bank())
            {
                return Err(invalid(format!("slot {index} uses another state bank")));
            }
            // Bound features' width is checked where the graph binds them;
            // `validate_front` checked a front launch's step outputs.
            let conditioned = match conditioning {
                HeadConditioning::Rows(rows) => Some((
                    rows[index].rows(),
                    rows[index].rows() == slot.rows() && rows[index].row_bytes() == row_bytes,
                )),
                HeadConditioning::Front(_) => None,
                HeadConditioning::Features { current, previous } => {
                    if let Some(previous) = previous {
                        if self.batch.passes() == HeadPasses::Block || !boundary_feature(previous, domain) {
                            return Err(invalid("invalid prefix conditioning feature".into()));
                        }
                    }
                    Some(match current.tensor().extents() {
                        [rows, _] => {
                            let rows = usize::try_from(*rows).unwrap_or(0);
                            (rows, rows + usize::from(previous.is_some()) >= slot.rows())
                        }
                        _ => (0, false),
                    })
                }
            };
            if let Some((rows, false)) = conditioned {
                return Err(invalid(format!(
                    "slot {index} conditioning has {rows} rows for {} entry rows",
                    slot.rows()
                )));
            }
            if self.batch.passes() == HeadPasses::Block {
                // A separate draft's entry rows each inject into every
                // history domain of its store at their own destination,
                // attending nothing else; its block rows append nowhere.
                if !advance.belongs_to(store) || slot.rows() != advance.rows() {
                    return Err(invalid(format!(
                        "slot {index} differs from its state advance"
                    )));
                }
                for domain in store.history_domains() {
                    let history = slot
                        .history(domain.0)
                        .ok_or_else(|| invalid(format!("slot {index} lacks a history domain")))?;
                    let expected = binding.destinations[domain.0]
                        .iter()
                        .map(|destination| i32::try_from(*destination).ok())
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| invalid(format!("slot {index} destination exceeds i32")))?;
                    if history.destinations != expected.as_slice() {
                        return Err(invalid(format!("slot {index} destinations differ")));
                    }
                    if history.visible.iter().flatten().any(|span| *span != [0, 0]) {
                        return Err(invalid(format!(
                            "slot {index} injection rows attend history"
                        )));
                    }
                }
                continue;
            }
            // A front slot commits its first row alone: the rest are
            // scratch, never accepted.
            if self.batch.passes() == HeadPasses::Front && binding.stop != 1 {
                return Err(invalid(format!("front slot {index} commits other than its first row")));
            }
            // The head's own rows' domain; its indexer's, if it keeps one,
            // are produced from them.
            let tokens = store
                .history_source(magnitude_state::LayerRef::Head(0))
                .ok_or_else(|| invalid("the head's store keeps no history of its block".into()))?
                .domain;
            let written = self
                .batch
                .chain_destinations(index, tokens.0)
                .iter()
                .filter(|destination| **destination >= 0)
                .count();
            if !advance.belongs_to(store) || slot.rows() + written != advance.rows() {
                return Err(invalid(format!(
                    "slot {index} differs from its state advance"
                )));
            }
            // Entry rows append first, then each chained row in step order;
            // a chained row past the request's own proposals appends nowhere,
            // and a row appends to a produced domain only where it completes
            // a unit.
            for domain in store.history_domains() {
                let history = slot
                    .history(domain.0)
                    .ok_or_else(|| invalid(format!("slot {index} lacks its history domain")))?;
                let expected = binding.destinations[domain.0]
                    .iter()
                    .map(|destination| i32::try_from(*destination).ok())
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| invalid(format!("slot {index} destination exceeds i32")))?;
                // Only a produced domain's entry rows may append nowhere (a
                // row completes a unit or does not); a chained row past the
                // request's proposals appends nowhere in every domain.
                let produced = store.is_produced_domain(domain);
                let packed = history
                    .destinations
                    .iter()
                    .copied()
                    .filter(|destination| !produced || *destination >= 0)
                    .chain(
                        self.batch
                            .chain_destinations(index, domain.0)
                            .into_iter()
                            .filter(|destination| *destination >= 0),
                    )
                    .collect::<Vec<_>>();
                if packed != expected {
                    return Err(invalid(format!("slot {index} destinations differ")));
                }
            }
            // Every entry row reads the accepted rows, then, where its rows
            // read their launch's earlier ones as stored history
            // (`cached_causal_domain`, the rule the producer reads), the
            // advance's earlier rows, as one run where they adjoin.
            let accepted = advance
                .history_ranges(tokens)
                .into_iter()
                .map(|(start, count)| {
                    let end = start.checked_add(count)?;
                    Some([i32::try_from(start).ok()?, i32::try_from(end).ok()?])
                })
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| {
                    invalid(format!(
                        "slot {index} history range exceeds packed coordinates"
                    ))
                })?;
            let history = slot
                .history(tokens.0)
                .ok_or_else(|| invalid(format!("slot {index} lacks its history domain")))?;
            let cached = crate::domain::cached_causal_domain(store, tokens);
            let earlier = &binding.destinations[tokens.0];
            for (row, visible) in history.visible.iter().enumerate() {
                let mut expected = accepted.clone();
                for destination in earlier.iter().take(if cached { row } else { 0 }) {
                    let destination = i32::try_from(*destination)
                        .map_err(|_| invalid(format!("slot {index} destination exceeds i32")))?;
                    expected.push([destination, destination + 1]);
                }
                let read = visible
                    .iter()
                    .copied()
                    .take_while(|span| *span != [0, 0])
                    .collect::<Vec<_>>();
                if read != coalesce_spans(&expected) {
                    return Err(invalid(format!(
                        "slot {index} visibility differs from accepted state"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Whether `feature` is a lone row of `domain` held apart from any graph
/// output: a chunk's boundary feature, which conditions a launch's first
/// entry row.
fn boundary_feature(feature: &crate::FeatureRef, domain: &ResourceDomainId) -> bool {
    feature.domain() == domain
        && feature.allocation().rows() == 1
        && !feature.allocation().is_graph_backed()
        && feature.allocation().tensor().is_ok()
}

pub struct ValidatedHeadLaunch {
    core: HeadLaunchCore,
    graph_workspace: WorkspaceLease,
    graph_output: OutputLease,
}

impl ValidatedHeadLaunch {
    /// Validate a launch against the store its rows address: the head's own
    /// store, or the target's for a launch reading target history.
    pub fn new(
        inputs: HeadLaunchInputs,
        store: &Rc<StateStore>,
        domain: &ResourceDomainId,
        row_bytes: usize,
    ) -> Result<Self, (HeadLaunchInputs, InvariantError)> {
        if let Err(error) = inputs.validate(store, domain, row_bytes) {
            return Err((inputs, error));
        }
        let HeadLaunchInputs {
            batch,
            state,
            graph_workspace,
            graph_output,
        } = inputs;
        Ok(Self {
            core: HeadLaunchCore {
                batch,
                state,
                domain: domain.clone(),
            },
            graph_workspace,
            graph_output,
        })
    }

    pub fn domain(&self) -> &ResourceDomainId {
        &self.core.domain
    }
    pub fn batch(&self) -> &ValidatedHeadBatch {
        &self.core.batch
    }
    pub fn class(&self) -> PoolClass {
        PoolClass::Head(self.core.batch.class())
    }
    pub(crate) fn execution_parts_mut(
        &mut self,
    ) -> (
        &HeadLaunchCore,
        &mut WorkspaceLease,
        &mut OutputLease,
    ) {
        (
            &self.core,
            &mut self.graph_workspace,
            &mut self.graph_output,
        )
    }
    pub(crate) fn into_submission_parts(
        self,
    ) -> (
        HeadLaunchCore,
        WorkspaceLease,
        OutputLease,
    ) {
        (self.core, self.graph_workspace, self.graph_output)
    }
}

pub struct HeadLaunchCore {
    batch: ValidatedHeadBatch,
    state: HeadState,
    domain: ResourceDomainId,
}

impl HeadLaunchCore {
    pub fn batch(&self) -> &ValidatedHeadBatch {
        &self.batch
    }
    pub fn state(&self) -> &HeadState {
        &self.state
    }
    pub fn into_state(self) -> HeadState {
        self.state
    }
    pub fn into_parts(self) -> (ValidatedHeadBatch, HeadState) {
        (self.batch, self.state)
    }
}
