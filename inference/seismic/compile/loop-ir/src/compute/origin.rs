//! Instance-qualified source identities shared by composition, scheduling and emission.

use std::collections::HashMap;

use crate::{StmtId, WorkDomainId};

/// Stable identity of an entry instantiation (e.g. a `Computation` instance or
/// one operator instance inside a multi-entry fused graph).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EntryInstanceId(pub u64);

/// Exact source origin: `(entry_instance, stmt_id)` uniquely identifies one
/// source statement in a [`super::Computation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SourceOrigin {
    pub entry_instance: EntryInstanceId,
    pub stmt_id: StmtId,
}

/// Explicit role a lowered statement or emitted scheduled node plays in realizing
/// its [`SourceOrigin`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OriginRole {
    /// Primary compute body (contraction, reduction, scan, store, repack, scatter).
    PrimaryCompute,
    /// The attached body retains its lexical statement identity. Its
    /// contraction owns execution, including the merge phase for split K.
    Epilogue { contract: SourceOrigin },
    /// Split partial / fissioned producer stage writing intermediate state.
    SplitPartial,
    /// Merge stage combining split partials.
    SplitMerge,
    /// Consumer load reading intermediate state produced by a split/fissioned op.
    ConsumerLoad,
    /// Pure prologue statement rematerialized for a fissioned/split consumer.
    RematerializedPrologue,
    /// Shared input transform (e.g. `PreQuantizeActI8`) feeding sibling contractions.
    SharedInputTransform,
    /// Explicit publication boundary (`Statement::Publish`).
    Publication,
    /// Collective operation (`Statement::Collective`).
    Collective,
    /// Ring signal (`Statement::RingSignal`).
    ProtocolSignal,
    /// Ring wait loop / host wait / in-dispatch wait (`Statement::RingAwait` / `RingStream`).
    ProtocolWait,
    /// Ring await/stream arm dispatch (`Ready` / `TimedOut` / `Cancelled`).
    ProtocolBranch,
    /// Non-blocking ring peek (`Statement::RingPeek`).
    ProtocolPeek,
    /// Ring lease retirement (`Statement::RingRetire`).
    ProtocolRetire,
    /// Ring lease drain (`Statement::RingDrain`).
    ProtocolDrain,
    /// Pure scalar or structured control-flow container statement.
    ScalarOrControl,
}

/// Explicit observable effect class carried by a lowered statement / realization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OriginEffect {
    Pure,
    ControlFlow,
    Compute,
    ScratchRead,
    ScratchWrite,
    ExternallyVisibleWrite,
    ReductionResult,
    Publication,
    Collective,
    Protocol,
}

/// Provenance record attached to a lowered `LoopProgram` [`StmtId`] or [`WorkDomainId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LoweredStmtOrigin {
    pub origin: SourceOrigin,
    pub role: OriginRole,
    pub effect: OriginEffect,
}

/// Source correspondence for statements and work domains in an execution.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoweredOriginTable {
    pub(super) has_checks: bool,
    pub entry_instance: Option<EntryInstanceId>,
    /// Exact mapping from every lowered `LoopProgram` `StmtId` to its `SourceOrigin`, role, and effect.
    pub stmt_origins: HashMap<StmtId, LoweredStmtOrigin>,
    /// Reverse index: every lowered `StmtId` emitted for a `SourceOrigin`, in exact emission order.
    pub origin_to_stmts: HashMap<SourceOrigin, Vec<StmtId>>,
    /// Exact mapping from lowered `WorkDomainId`s minted/owned during lowering to their `SourceOrigin`.
    pub domain_origins: HashMap<WorkDomainId, LoweredStmtOrigin>,
}

impl LoweredOriginTable {
    /// Determined from the final executable blocks during lowering.
    pub fn has_checks(&self) -> bool {
        self.has_checks
    }

    pub fn new(entry_instance: EntryInstanceId) -> Self {
        Self {
            has_checks: false,
            entry_instance: Some(entry_instance),
            stmt_origins: HashMap::new(),
            origin_to_stmts: HashMap::new(),
            domain_origins: HashMap::new(),
        }
    }

    pub fn record_stmt(&mut self, lowered_sid: StmtId, info: LoweredStmtOrigin) {
        self.stmt_origins.insert(lowered_sid, info);
        self.origin_to_stmts
            .entry(info.origin)
            .or_default()
            .push(lowered_sid);
    }

    pub fn record_domain(&mut self, domain: WorkDomainId, info: LoweredStmtOrigin) {
        self.domain_origins.entry(domain).or_insert(info);
    }

    pub fn stmt_origin(&self, lowered_sid: StmtId) -> Option<LoweredStmtOrigin> {
        self.stmt_origins.get(&lowered_sid).copied()
    }

    pub fn lowered_stmts_for(&self, origin: SourceOrigin) -> &[StmtId] {
        self.origin_to_stmts
            .get(&origin)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}
