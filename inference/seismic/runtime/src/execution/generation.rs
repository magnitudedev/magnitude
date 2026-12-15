//! Single-owner resident-state hot-reload generation runtime for Seismic.
//!
//! # Core invariants
//! 1. **Separation of `BindingCompatibilityKey` from `GraphCompatDigest`:**
//!    `GraphCompatDigest` identifies a compiled executable / capture graph (emitted code,
//!    fusion, schedule, workspace layout). `BindingCompatibilityKey` identifies the
//!    external ABI and persistent resident-state contract (ports, dtypes, layouts,
//!    alias groups, and semantic digests of already-written KV/conv/recurrent/RNG state).
//!    Two generations with DIFFERENT `GraphCompatDigest`s can hot-swap live over resident
//!    state iff their `BindingCompatibilityKey`s match; any ABI or state-semantics change
//!    fails closed with [`GenerationError::IncompatibleReload`].
//! 2. **Private trials and publication:**
//!    [`GenerationRegistry::stage_atomic_group`] lends pins to every member of an
//!    unpublished cohort together. Promotion installs those exact generations
//!    only after a successful trial, with all trial users drained and the
//!    original registry revision still current. Each registry scopes a
//!    single source closure, including its masks, shapes and participants.
//!    Bind mutable tensors and their aliases through
//!    [`crate::api::tensor::TensorInner::isolated_views`]. The registry owns
//!    executable lifetimes and publication. Storage owns physical aliasing.
//! 3. **Retirement pinning across host and device lifetimes:**
//!    In-flight steps hold a [`GenerationPin`] (which attaches cleanly to
//!    [`StepCompletion`] via [`PinnedStepCompletion`] and to device completion fences
//!    via [`FenceSignal`] / [`DeviceCompletionObserver`]). Superseded executables,
//!    captures, and attached resources stay alive until the last pin and device consumer
//!    complete, and are dropped immediately outside locks once drained.

use std::any::Any;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, RwLock, Weak};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::execution::reaper::{AtomicFence, FenceSignal};
use crate::execution::step_graph::{
    GraphCompatDigest, StepCompletion, StepExecutionReceipt, StepGraphError,
};

static NEXT_GENERATION_ID: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// Core identifiers & errors
// ---------------------------------------------------------------------------

/// Unique identifier allocated when an executable is staged or registered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GenerationId(pub u64);

impl GenerationId {
    /// Allocate a globally unique, monotonically increasing [`GenerationId`].
    #[inline]
    pub fn next_monotonic() -> Self {
        Self(super::reserve_ids(&NEXT_GENERATION_ID, 1))
    }
}

impl fmt::Display for GenerationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "G{}", self.0)
    }
}

/// Logical step-plan family identifier (e.g. a row-class or model-stage family)
/// owning an active [`ExecutableGeneration`] and any draining generations.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FamilyId(pub String);

impl FamilyId {
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }
}

impl From<&str> for FamilyId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

impl From<String> for FamilyId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl fmt::Display for FamilyId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Caller identity of an executable submitted for trial or publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CandidateId(pub u64);

impl fmt::Display for CandidateId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "C{}", self.0)
    }
}

/// Failure during generation pinning, compatibility checking, private evaluation,
/// or atomic publication.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenerationError {
    /// A caller used an active candidate identity for a different executable.
    ConflictingCandidate(CandidateId),
    /// Referenced family has not been registered in [`GenerationRegistry`].
    UnknownFamily(FamilyId),
    /// Referenced family is already registered in [`GenerationRegistry`].
    FamilyAlreadyRegistered(FamilyId),
    /// Candidate reload violates external ABI or persistent resident-state compatibility.
    IncompatibleReload {
        active: GenerationId,
        reason: String,
    },
    /// Another owner can still access the proposed private executable.
    SharedTrialPayload(FamilyId),
    /// A private replacement omitted an active variant of its source closure.
    MissingTrialMember(FamilyId),
    /// A precision transition must cover one stateless contract, including cold peers.
    InvalidPrecisionTrial(FamilyId),
    /// At least one trial user still owns the executable.
    TrialInFlight,
    /// Production changed between staging and publication.
    TrialInvalidated {
        family: FamilyId,
        expected: Option<GenerationId>,
        active: Option<GenerationId>,
    },
    /// A sibling appeared or a cold variant was installed and evicted.
    TrialMembershipChanged,
    /// Atomic multi-family publication was called with an empty update list.
    EmptyAtomicBatch,
    /// Atomic multi-family publication contained duplicate family entries.
    DuplicateFamilyInBatch(FamilyId),
}

impl fmt::Display for GenerationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConflictingCandidate(id) => write!(
                f,
                "candidate {id} is already active with different contents"
            ),
            Self::UnknownFamily(family) => write!(f, "unknown generation family '{family}'"),
            Self::FamilyAlreadyRegistered(family) => {
                write!(f, "generation family '{family}' is already registered")
            }
            Self::IncompatibleReload { active, reason } => {
                write!(
                    f,
                    "candidate generation incompatible with active generation {active}: {reason}"
                )
            }
            Self::SharedTrialPayload(family) => {
                write!(f, "trial for '{family}' requires a private executable")
            }
            Self::MissingTrialMember(family) => {
                write!(f, "registered step variant '{family}' has no private trial")
            }
            Self::TrialMembershipChanged => {
                write!(f, "generation family membership changed during the private trial")
            }
            Self::InvalidPrecisionTrial(family) => write!(
                f, "precision trial for '{family}' has persistent state or a different precision"
            ),
            Self::TrialInFlight => write!(f, "trial still has outstanding pins"),
            Self::TrialInvalidated {
                family,
                expected,
                active,
            } => {
                write!(
                    f,
                    "trial for '{family}' expected {expected:?}, found {active:?}"
                )
            }
            Self::EmptyAtomicBatch => {
                write!(
                    f,
                    "atomic publication batch must contain at least one family"
                )
            }
            Self::DuplicateFamilyInBatch(family) => {
                write!(f, "duplicate family '{family}' in atomic publication batch")
            }
        }
    }
}

impl std::error::Error for GenerationError {}

// ---------------------------------------------------------------------------
// BindingCompatibilityKey (strictly separate from GraphCompatDigest)
// ---------------------------------------------------------------------------

/// External port read/write access mode at the step-plan ABI boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PortAccess {
    Read,
    Write,
    ReadWrite,
}

impl PortAccess {
    #[inline]
    pub fn reads(self) -> bool {
        matches!(self, Self::Read | Self::ReadWrite)
    }

    #[inline]
    pub fn writes(self) -> bool {
        matches!(self, Self::Write | Self::ReadWrite)
    }
}

/// Persistent resident-state role carried across hot-reloaded generations.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StateRole {
    KvCache,
    KvKey,
    KvValue,
    KvKeyCoeffs,
    KvValueCoeffs,
    ShortConv,
    Recurrent,
    Rng,
    Custom(String),
}

/// One external ABI port exposed by a step plan.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExternalPortAbi {
    pub slot: usize,
    pub name: String,
    pub access: PortAccess,
    pub repr_tag: String,
    pub layout_tag: String,
    pub elem_bytes: u32,
    pub align_bytes: u64,
    pub min_bytes: u64,
    pub alias_group: Option<u32>,
    pub state_role: Option<StateRole>,
}

/// Contract describing one persistent resident-state region (representation, layout,
/// aliasing, and semantic meaning of already-written data).
///
/// Equal shapes and dtypes alone cannot prove compatibility: `semantics_digest` captures
/// how already-written KV, recurrent state, positions, and codec coefficients are produced
/// and interpreted.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StateRegionContract {
    pub role: StateRole,
    pub repr_tag: String,
    pub layout_tag: String,
    pub semantics_digest: [u8; 32],
    pub elem_bytes: u32,
    pub align_bytes: u64,
    pub min_bytes: u64,
    pub alias_group: Option<u32>,
    pub exact_state: bool,
}

/// Canonical SHA-256 digest of a [`BindingCompatibilityKey`].
///
/// Nominally and semantically distinct from [`GraphCompatDigest`]: two plans with
/// different compiled code, fusion, or workspace layouts have different
/// [`GraphCompatDigest`]s yet identical [`BindingCompatDigest`]s when they share
/// the same external ABI and resident-state contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BindingCompatDigest(pub [u8; 32]);

/// External ABI + persistent resident-state compatibility key for live hot-reload.
///
/// Explicitly separate from [`GraphCompatDigest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BindingCompatibilityKey {
    abi_version: u32,
    external_ports: Vec<ExternalPortAbi>,
    state_regions: BTreeMap<StateRole, StateRegionContract>,
    precision_tag: String,
    digest: BindingCompatDigest,
}

impl BindingCompatibilityKey {
    /// Construct a [`BindingCompatibilityKey`] and compute its canonical SHA-256 digest.
    pub fn new(
        abi_version: u32,
        mut external_ports: Vec<ExternalPortAbi>,
        state_regions: BTreeMap<StateRole, StateRegionContract>,
        precision_tag: impl Into<String>,
    ) -> Self {
        external_ports.sort_by_key(|p| p.slot);
        let precision_tag = precision_tag.into();
        let digest = Self::compute_digest(
            abi_version,
            &external_ports,
            &state_regions,
            &precision_tag,
        );
        Self {
            abi_version,
            external_ports,
            state_regions,
            precision_tag,
            digest,
        }
    }

    fn compute_digest(
        abi_version: u32,
        external_ports: &[ExternalPortAbi],
        state_regions: &BTreeMap<StateRole, StateRegionContract>,
        precision_tag: &str,
    ) -> BindingCompatDigest {
        let mut h = Sha256::new();
        h.update(b"seismic.binding_compat_key.v1");
        h.update(abi_version.to_le_bytes());
        h.update((precision_tag.len() as u64).to_le_bytes());
        h.update(precision_tag.as_bytes());

        h.update((external_ports.len() as u64).to_le_bytes());
        for p in external_ports {
            h.update((p.slot as u64).to_le_bytes());
            h.update((p.name.len() as u64).to_le_bytes());
            h.update(p.name.as_bytes());
            h.update([match p.access {
                PortAccess::Read => 1,
                PortAccess::Write => 2,
                PortAccess::ReadWrite => 3,
            }]);
            h.update((p.repr_tag.len() as u64).to_le_bytes());
            h.update(p.repr_tag.as_bytes());
            h.update((p.layout_tag.len() as u64).to_le_bytes());
            h.update(p.layout_tag.as_bytes());
            h.update(p.elem_bytes.to_le_bytes());
            h.update(p.align_bytes.to_le_bytes());
            h.update(p.min_bytes.to_le_bytes());
            match p.alias_group {
                Some(g) => {
                    h.update([1u8]);
                    h.update(g.to_le_bytes());
                }
                None => h.update([0u8]),
            }
            match &p.state_role {
                Some(role) => {
                    h.update([1u8]);
                    hash_state_role(&mut h, role);
                }
                None => h.update([0u8]),
            }
        }

        h.update((state_regions.len() as u64).to_le_bytes());
        for (role, reg) in state_regions {
            hash_state_role(&mut h, role);
            h.update((reg.repr_tag.len() as u64).to_le_bytes());
            h.update(reg.repr_tag.as_bytes());
            h.update((reg.layout_tag.len() as u64).to_le_bytes());
            h.update(reg.layout_tag.as_bytes());
            h.update(reg.semantics_digest);
            h.update(reg.elem_bytes.to_le_bytes());
            h.update(reg.align_bytes.to_le_bytes());
            h.update(reg.min_bytes.to_le_bytes());
            match reg.alias_group {
                Some(g) => {
                    h.update([1u8]);
                    h.update(g.to_le_bytes());
                }
                None => h.update([0u8]),
            }
            h.update([u8::from(reg.exact_state)]);
        }

        let out = h.finalize();
        let mut bytes = [0u8; 32];
        bytes.copy_from_slice(&out);
        BindingCompatDigest(bytes)
    }

    #[inline]
    pub fn abi_version(&self) -> u32 {
        self.abi_version
    }

    #[inline]
    pub fn external_ports(&self) -> &[ExternalPortAbi] {
        &self.external_ports
    }

    #[inline]
    pub fn state_regions(&self) -> &BTreeMap<StateRole, StateRegionContract> {
        &self.state_regions
    }

    #[inline]
    pub fn precision_tag(&self) -> &str {
        &self.precision_tag
    }

    #[inline]
    pub fn digest(&self) -> BindingCompatDigest {
        self.digest
    }

    /// Verify that `candidate` is hot-reload compatible with `self` (the active generation).
    ///
    /// Fails closed with a specific diagnostic if ABI version, precision contract,
    /// external port ABI, or persistent state representation/layout/semantics differ.
    pub fn check_compatible(&self, candidate: &Self) -> Result<(), String> {
        if self.abi_version != candidate.abi_version {
            return Err(format!(
                "ABI version mismatch: active={}, candidate={}",
                self.abi_version, candidate.abi_version
            ));
        }
        if self.precision_tag != candidate.precision_tag {
            return Err(format!(
                "precision contract mismatch: active='{}', candidate='{}'",
                self.precision_tag, candidate.precision_tag
            ));
        }
        if self.external_ports.len() != candidate.external_ports.len() {
            return Err(format!(
                "external port count mismatch: active={}, candidate={}",
                self.external_ports.len(),
                candidate.external_ports.len()
            ));
        }
        for (a, c) in self.external_ports.iter().zip(&candidate.external_ports) {
            if a != c {
                return Err(format!(
                    "external ABI port mismatch at slot {} ('{}'): active={a:?}, candidate={c:?}",
                    a.slot, a.name
                ));
            }
        }
        if self.state_regions.len() != candidate.state_regions.len() {
            return Err(format!(
                "persistent state region count mismatch: active={}, candidate={}",
                self.state_regions.len(),
                candidate.state_regions.len()
            ));
        }
        for (role, active_reg) in &self.state_regions {
            let Some(cand_reg) = candidate.state_regions.get(role) else {
                return Err(format!(
                    "candidate missing persistent state region {role:?}"
                ));
            };
            if active_reg.repr_tag != cand_reg.repr_tag
                || active_reg.layout_tag != cand_reg.layout_tag
                || active_reg.elem_bytes != cand_reg.elem_bytes
            {
                return Err(format!(
                    "persistent state representation/layout mismatch for {role:?}: active=({}, {}, {}B), candidate=({}, {}, {}B)",
                    active_reg.repr_tag,
                    active_reg.layout_tag,
                    active_reg.elem_bytes,
                    cand_reg.repr_tag,
                    cand_reg.layout_tag,
                    cand_reg.elem_bytes
                ));
            }
            if active_reg.semantics_digest != cand_reg.semantics_digest {
                return Err(format!(
                    "persistent state semantics mismatch for {role:?}: candidate changes meaning of already-written state"
                ));
            }
            if active_reg.align_bytes != cand_reg.align_bytes
                || active_reg.min_bytes != cand_reg.min_bytes
                || active_reg.alias_group != cand_reg.alias_group
                || active_reg.exact_state != cand_reg.exact_state
            {
                return Err(format!(
                    "persistent state contract mismatch for {role:?}: active={active_reg:?}, candidate={cand_reg:?}"
                ));
            }
        }
        if self.digest != candidate.digest {
            return Err("binding compatibility digest mismatch".to_string());
        }
        Ok(())
    }
}

fn hash_state_role(h: &mut Sha256, role: &StateRole) {
    match role {
        StateRole::KvCache => h.update([1u8]),
        StateRole::KvKey => h.update([2u8]),
        StateRole::KvValue => h.update([3u8]),
        StateRole::KvKeyCoeffs => h.update([4u8]),
        StateRole::KvValueCoeffs => h.update([5u8]),
        StateRole::ShortConv => h.update([6u8]),
        StateRole::Recurrent => h.update([7u8]),
        StateRole::Rng => h.update([8u8]),
        StateRole::Custom(name) => {
            h.update([9u8]);
            h.update((name.len() as u64).to_le_bytes());
            h.update(name.as_bytes());
        }
    }
}

/// Helper to compute a deterministic 32-byte semantics digest for a state region
/// (e.g. from RoPE/position/codec/quantization parameters).
pub fn state_semantics_digest(domain_tag: &str, parts: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"seismic.state_semantics.v1");
    h.update((domain_tag.len() as u64).to_le_bytes());
    h.update(domain_tag.as_bytes());
    for part in parts {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part);
    }
    let out = h.finalize();
    let mut bytes = [0u8; 32];
    bytes.copy_from_slice(&out);
    bytes
}

// ---------------------------------------------------------------------------
// Device completion observers & retirement pinning
// ---------------------------------------------------------------------------

/// Asynchronous device completion observer attached to an in-flight generation.
///
/// Keeps a superseded [`ExecutableGeneration`] and its device resources alive
/// until all in-flight device consumers complete.
pub trait DeviceCompletionObserver: FenceSignal {
    /// Passively wait until the device cannot use the resources again.
    fn wait_complete(&self);
    /// Invoke exactly once, including if the signal has already arrived.
    fn on_complete(&self, notify: Box<dyn FnOnce() + Send>);
}

// This field is last in ExecutableGeneration. Rust drops the executable and
// its attached resources before notifying receipts, even if cleanup re-enters
// publication. A receipt only owns a fence and cannot prolong execution.
struct ReleaseNotice(AtomicFence);

impl Drop for ReleaseNotice {
    fn drop(&mut self) {
        self.0.signal_complete();
    }
}

struct ExecutableGeneration<P: Send + Sync + 'static> {
    id: GenerationId,
    candidate_id: Option<CandidateId>,
    compatibility_key: BindingCompatibilityKey,
    graph_compat_digest: GraphCompatDigest,
    payload: Arc<P>,
    resources: Option<Arc<dyn Any + Send + Sync>>,
    released: ReleaseNotice,
}

impl<P: Send + Sync + 'static> ExecutableGeneration<P> {
    fn new(
        candidate_id: Option<CandidateId>,
        compatibility_key: BindingCompatibilityKey,
        graph_compat_digest: GraphCompatDigest,
        payload: Arc<P>,
        resources: Option<Arc<dyn Any + Send + Sync>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            id: GenerationId::next_monotonic(),
            candidate_id,
            compatibility_key,
            graph_compat_digest,
            payload,
            resources,
            released: ReleaseNotice(AtomicFence::pending()),
        })
    }

    fn matches(&self, candidate: &CandidateGeneration<P>) -> bool {
        self.graph_compat_digest == candidate.graph_compat_digest
            && Arc::ptr_eq(&self.payload, &candidate.payload)
            && match (&self.resources, &candidate.resources) {
                (None, None) => true,
                (Some(active), Some(incoming)) => Arc::ptr_eq(active, incoming),
                _ => false,
            }
    }
}

/// The registry, host continuations and in-flight devices each pin the same
/// allocation. The last owner releases it. Only the registry admits new work.
pub struct GenerationPin<P: Send + Sync + 'static>(PinOwner<P>);

enum PinOwner<P: Send + Sync + 'static> {
    Published(Arc<ExecutableGeneration<P>>),
    // A trial rank may still read another member's output. Keep the whole
    // private group alive until its final asynchronous consumer drains.
    Trial(Arc<TrialCohort<P>>, usize),
}

impl<P: Send + Sync + 'static> GenerationPin<P> {
    fn published(active: &Arc<ExecutableGeneration<P>>) -> Self {
        Self(PinOwner::Published(Arc::clone(active)))
    }

    fn generation(&self) -> &ExecutableGeneration<P> {
        match &self.0 {
            PinOwner::Published(active) => active,
            PinOwner::Trial(group, index) => &group.members[*index].1,
        }
    }

    pub fn generation_id(&self) -> GenerationId {
        self.generation().id
    }

    /// Whether this submission belongs exclusively to an unpublished cohort.
    /// A promoted candidate keeps its candidate ID but loses this ownership.
    pub fn is_trial(&self) -> bool {
        matches!(&self.0, PinOwner::Trial(..))
    }

    /// The candidate identity follows the executable from private trials
    /// to publication. An initially registered family has no candidate.
    pub fn candidate_id(&self) -> Option<CandidateId> {
        self.generation().candidate_id
    }

    pub fn compatibility_key(&self) -> &BindingCompatibilityKey {
        &self.generation().compatibility_key
    }

    pub fn graph_compat_digest(&self) -> GraphCompatDigest {
        self.generation().graph_compat_digest
    }

    pub fn payload(&self) -> &P {
        &self.generation().payload
    }

    pub fn clone_pin(&self) -> Self {
        match &self.0 {
            PinOwner::Published(active) => Self::published(active),
            PinOwner::Trial(group, index) => Self(PinOwner::Trial(Arc::clone(group), *index)),
        }
    }

    /// Only a completed observer can release this pin. Discarding a
    /// callback (including unwinding registration) provides no such proof.
    pub fn attach_device_observer(&self, observer: Arc<dyn DeviceCompletionObserver>) {
        let held = std::mem::ManuallyDrop::new((self.clone_pin(), Arc::clone(&observer)));
        observer.on_complete(Box::new(move || {
            assert!(held.1.is_complete(), "observer signalled an incomplete generation fence");
            drop(std::mem::ManuallyDrop::into_inner(held));
        }));
    }

    /// Transfer the generation into the same retirement as the issued step.
    pub fn attach_to_step_completion(self, completion: StepCompletion) -> PinnedStepCompletion<P> {
        PinnedStepCompletion { flight: Some((completion, self)) }
    }
}

/// Observation and abandonment consume the same pair exactly once. A
/// failed drain must protect both a published generation and a private
/// trial cohort even if their registry or trial handle is gone.
pub struct PinnedStepCompletion<P: Send + Sync + 'static> {
    flight: Option<(StepCompletion, GenerationPin<P>)>,
}

impl<P: Send + Sync + 'static> PinnedStepCompletion<P> {
    #[inline]
    pub fn generation_id(&self) -> GenerationId {
        self.pin().generation_id()
    }

    #[inline]
    pub fn completion(&self) -> &StepCompletion {
        &self.flight.as_ref().expect("live step").0
    }

    #[inline]
    pub fn pin(&self) -> &GenerationPin<P> {
        &self.flight.as_ref().expect("live step").1
    }

    #[inline]
    pub fn is_completed(&self) -> Result<bool, StepGraphError> {
        self.completion().is_completed()
    }

    fn finish(&mut self) -> Result<StepExecutionReceipt, StepGraphError> {
        let (completion, pin) = self.flight.take().expect("live step");
        let receipt = completion.wait();
        if matches!(&receipt, Err(StepGraphError::Unfenced(_))) {
            std::mem::forget(pin);
        }
        receipt
    }

    pub fn wait(mut self) -> Result<StepExecutionReceipt, StepGraphError> {
        self.finish()
    }
}

impl<P: Send + Sync + 'static> Drop for PinnedStepCompletion<P> {
    fn drop(&mut self) {
        if self.flight.is_some() {
            let _ = self.finish();
        }
    }
}

// ---------------------------------------------------------------------------
// Candidate, receipts, and GenerationRegistry<P>
// ---------------------------------------------------------------------------

/// Candidate executable passed by value to [`GenerationRegistry::publish`]
/// or [`GenerationRegistry::stage_atomic_group`].
pub struct CandidateGeneration<P: Send + Sync + 'static> {
    pub id: CandidateId,
    pub compatibility_key: BindingCompatibilityKey,
    pub graph_compat_digest: GraphCompatDigest,
    pub payload: Arc<P>,
    pub resources: Option<Arc<dyn Any + Send + Sync>>,
}

impl<P: Send + Sync + 'static> Clone for CandidateGeneration<P> {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            compatibility_key: self.compatibility_key.clone(),
            graph_compat_digest: self.graph_compat_digest,
            payload: Arc::clone(&self.payload),
            resources: self.resources.as_ref().map(Arc::clone),
        }
    }
}

impl<P: Send + Sync + 'static> CandidateGeneration<P> {
    pub fn new(
        id: CandidateId,
        compatibility_key: BindingCompatibilityKey,
        graph_compat_digest: GraphCompatDigest,
        payload: Arc<P>,
    ) -> Self {
        Self {
            id,
            compatibility_key,
            graph_compat_digest,
            payload,
            resources: None,
        }
    }

    pub fn with_resources(mut self, resources: Arc<dyn Any + Send + Sync>) -> Self {
        self.resources = Some(resources);
        self
    }
}

/// One member of an atomic publication. The old executable belongs solely
/// to outstanding pins once the transaction has released the registry lock.
pub struct GenerationChange {
    pub family: FamilyId,
    pub new_generation: GenerationId,
    previous: Option<(GenerationId, AtomicFence)>,
}

impl GenerationChange {
    pub fn superseded_generation(&self) -> Option<GenerationId> {
        self.previous.as_ref().map(|(id, _)| *id)
    }
}

/// Retirement covers every variant that changed in the same transaction.
pub struct PublishReceipt {
    pub primary: GenerationChange,
    pub dependents: Vec<GenerationChange>,
}

impl PublishReceipt {
    pub fn initial(family: FamilyId, new_generation: GenerationId) -> Self {
        Self {
            primary: GenerationChange { family, new_generation, previous: None },
            dependents: Vec::new(),
        }
    }

    fn releases(&self) -> impl Iterator<Item = &AtomicFence> {
        std::iter::once(&self.primary).chain(&self.dependents)
            .filter_map(|change| change.previous.as_ref().map(|(_, fence)| fence))
    }

    pub fn is_superseded_retired(&self) -> bool {
        self.releases().all(FenceSignal::is_complete)
    }

    pub fn wait_superseded_retired(&self) {
        for fence in self.releases() {
            fence.wait_complete();
        }
    }
}

type ActiveGenerations<P> = HashMap<FamilyId, Arc<ExecutableGeneration<P>>>;
type GenerationMembers<P> = Vec<(FamilyId, Arc<ExecutableGeneration<P>>)>;

struct TrialBaseline<P: Send + Sync + 'static> {
    // Weak identity observes *any* mutation, even absent -> live -> absent,
    // without holding retired executables or a history of evicted families.
    revision: Weak<ActiveGenerations<P>>,
    // For precise diagnostics only. A matching subset cannot prove currency.
    expected: Vec<Option<GenerationId>>,
}

struct TrialCohort<P: Send + Sync + 'static> {
    members: GenerationMembers<P>,
    baseline: TrialBaseline<P>,
}

impl<P: Send + Sync + 'static> Drop for TrialCohort<P> {
    fn drop(&mut self) {
        // Roll back after the final pin, in reverse staging order.
        self.members.drain(..).rev().for_each(drop);
    }
}

/// A private replacement cohort. The registry holds no reference to these
/// candidates. Dropping the owner rolls back staging without changing any
/// current generation. Outstanding issue pins keep their own resources alive.
#[must_use]
pub struct StagedGenerationGroup<'a, P: Send + Sync + 'static> {
    registry: &'a GenerationRegistry<P>,
    cohort: Arc<TrialCohort<P>>,
}

/// A successful trial owns precisely the generations it exercised. The
/// proof cannot be applied to another registry, payload, or set of ranks.
#[must_use]
pub struct EvaluatedGenerationGroup<'a, P: Send + Sync + 'static>(StagedGenerationGroup<'a, P>);

impl<'a, P: Send + Sync + 'static> StagedGenerationGroup<'a, P> {
    /// Borrow the complete group in input order, outside registry locks.
    /// The runner binds isolated state and uses normal submission pins. It
    /// must join and check every required action before returning success.
    /// A failed or unwinding runner loses the right to publish. Diagnostics
    /// retain their observations and drop the successful group unpublished.
    pub fn trial<E>(
        self,
        run: impl FnOnce(&[(FamilyId, GenerationPin<P>)]) -> Result<(), E>,
    ) -> Result<EvaluatedGenerationGroup<'a, P>, E> {
        let pins: Vec<_> = self
            .cohort
            .members
            .iter()
            .enumerate()
            .map(|(index, (family, _))| {
                let pin = GenerationPin(PinOwner::Trial(Arc::clone(&self.cohort), index));
                (family.clone(), pin)
            })
            .collect();
        run(&pins)?;
        Ok(EvaluatedGenerationGroup(self))
    }
}

impl<P: Send + Sync + 'static> EvaluatedGenerationGroup<'_, P> {
    /// Promote the tested allocations together. A competing installation,
    /// removal or outstanding trial pin rejects the entire transaction.
    pub fn publish(self) -> Result<PublishReceipt, GenerationError> {
        let StagedGenerationGroup { registry, cohort } = self.0;
        // A successful trial still cannot promote while a host continuation
        // or a device observer can access any of the private allocations.
        let mut cohort = Arc::try_unwrap(cohort).map_err(|_| GenerationError::TrialInFlight)?;
        let families = registry.families.write().expect("generation registry lock");
        if !cohort.baseline.revision.ptr_eq(&Arc::downgrade(&families)) {
            for ((family, _), &expected) in cohort.members.iter().zip(&cohort.baseline.expected) {
                let active = families.get(family).map(|generation| generation.id);
                if expected != active {
                    return Err(GenerationError::TrialInvalidated {
                        family: family.clone(),
                        expected,
                        active,
                    });
                }
            }
            return Err(GenerationError::TrialMembershipChanged);
        }
        let members = std::mem::take(&mut cohort.members);
        // Release our own weak revision before installing. Only concurrent
        // private trials can now require detaching the old map.
        drop(cohort);
        Ok(GenerationRegistry::install_locked(families, members, |_| ()).0)
    }
}

/// Single-owner resident-state hot-reload generation registry for Seismic.
///
/// One registry covers all variants of a single replaceable source closure.
/// Independent programs own separate registries. Ordinary updates may address
/// a subset, but a source or precision trial must cover every live member.
pub struct GenerationRegistry<P: Send + Sync + 'static> {
    // The registry is the sole strong owner of the map. Arc::make_mut on an
    // actual write dissociates outstanding weak trial revisions while moving
    // the map intact. Pins hold individual generations, never the map.
    families: RwLock<Arc<ActiveGenerations<P>>>,
}

impl<P: Send + Sync + 'static> Default for GenerationRegistry<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: Send + Sync + 'static> GenerationRegistry<P> {
    pub fn new() -> Self {
        Self {
            families: RwLock::new(Arc::new(HashMap::new())),
        }
    }

    /// Register a new step-plan family with its initial active generation (`G1`).
    pub fn register_family(
        &self,
        family: impl Into<FamilyId>,
        compatibility_key: BindingCompatibilityKey,
        graph_compat_digest: GraphCompatDigest,
        payload: Arc<P>,
        resources: Option<Arc<dyn Any + Send + Sync>>,
    ) -> Result<GenerationId, GenerationError> {
        let family = family.into();
        let mut guard = self
            .families
            .write()
            .expect("generation registry lock is never poisoned");
        if guard.contains_key(&family) {
            return Err(GenerationError::FamilyAlreadyRegistered(family));
        }
        let active_gen = ExecutableGeneration::new(
            None,
            compatibility_key,
            graph_compat_digest,
            payload,
            resources,
        );
        let id = active_gen.id;
        Arc::make_mut(&mut guard).insert(family, active_gen);
        Ok(id)
    }

    /// Move a live executable to the request that just reselected it.
    /// The caller proves execution equivalence. The pin identifies the exact
    /// generation it compared, even across concurrent trial publication.
    /// Prior submissions keep their pins. A staged cohort still expecting
    /// the old name detects the changed membership at publication.
    pub fn reassociate(
        &self,
        previous: &FamilyId,
        compared: &GenerationPin<P>,
        next: FamilyId,
    ) -> Result<(), GenerationError> {
        let mut guard = self.families.write().expect("generation registry lock");
        let current = guard.get(previous);
        if !current.is_some_and(|active| std::ptr::eq(active.as_ref(), compared.generation())) {
            return Err(GenerationError::TrialInvalidated {
                family: previous.clone(),
                expected: Some(compared.generation_id()),
                active: current.map(|g| g.id),
            });
        }
        if guard.contains_key(&next) {
            return Err(GenerationError::FamilyAlreadyRegistered(next));
        }
        let families = Arc::make_mut(&mut guard);
        let generation = families.remove(previous).expect("compared under the same lock");
        families.insert(next, generation);
        Ok(())
    }

    /// Evict an idle row family. Existing pins retain their generation and
    /// the last releaser drops its resources outside the registry lock.
    pub fn remove_family(&self, family: &FamilyId) -> bool {
        let removed = {
            let mut guard = self
                .families
                .write()
                .expect("generation registry lock is never poisoned");
            if !guard.contains_key(family) {
                return false;
            }
            Arc::make_mut(&mut guard).remove(family)
        };
        removed.is_some()
    }

    /// Return the currently active [`GenerationId`] for `family`.
    pub fn active_generation_id(&self, family: &FamilyId) -> Result<GenerationId, GenerationError> {
        let guard = self
            .families
            .read()
            .expect("generation registry lock is never poisoned");
        let slot = guard
            .get(family)
            .ok_or_else(|| GenerationError::UnknownFamily(family.clone()))?;
        Ok(slot.id)
    }

    /// Return a clone of the active [`BindingCompatibilityKey`] for `family`.
    pub fn active_compatibility_key(
        &self,
        family: &FamilyId,
    ) -> Result<BindingCompatibilityKey, GenerationError> {
        let guard = self
            .families
            .read()
            .expect("generation registry lock is never poisoned");
        let slot = guard
            .get(family)
            .ok_or_else(|| GenerationError::UnknownFamily(family.clone()))?;
        Ok(slot.compatibility_key.clone())
    }

    /// Detach reusable workspace only when the registry owns the executable
    /// exclusively. A staged revision, preflight pin, device observer or other
    /// payload owner must retain its original bindings. Do not wait or enter
    /// the registry from the callback, which runs under the publication lock.
    pub fn with_idle_payload<R>(
        &self,
        family: &FamilyId,
        detach: impl FnOnce(&P) -> Option<R>,
    ) -> Option<R> {
        let mut guard = self.families.write().expect("generation registry lock is never poisoned");
        let active = Arc::get_mut(&mut guard)?.get_mut(family)?;
        let generation = Arc::get_mut(active)?;
        detach(Arc::get_mut(&mut generation.payload)?)
    }

    /// Acquire a live [`GenerationPin`] on the currently active generation of `family`.
    pub fn pin_current(&self, family: &FamilyId) -> Result<GenerationPin<P>, GenerationError> {
        let guard = self
            .families
            .read()
            .expect("generation registry lock is never poisoned");
        let slot = guard
            .get(family)
            .ok_or_else(|| GenerationError::UnknownFamily(family.clone()))?;
        // Admission and selection are one read-side transaction. A writer
        // cannot supersede the generation between the lookup and the pin.
        Ok(GenerationPin::published(slot))
    }

    pub fn publish(
        &self,
        family: impl Into<FamilyId>,
        candidate: CandidateGeneration<P>,
    ) -> Result<PublishReceipt, GenerationError> {
        self.publish_atomic_group(vec![(family.into(), candidate)])
    }

    /// Admission is inside the transaction, even if a destructor subsequently
    /// publishes another generation before this call returns.
    pub fn publish_and_pin(
        &self,
        family: impl Into<FamilyId>,
        candidate: CandidateGeneration<P>,
    ) -> Result<(PublishReceipt, GenerationPin<P>), GenerationError> {
        self.publish_group(
            vec![(family.into(), candidate)],
            false,
            GenerationPin::published,
        )
    }

    /// Transfer the entire candidate set. A rejected transaction retains none.
    pub fn publish_atomic_group(
        &self,
        updates: Vec<(FamilyId, CandidateGeneration<P>)>,
    ) -> Result<PublishReceipt, GenerationError> {
        self.publish_group(updates, false, |_| ())
            .map(|(receipt, ())| receipt)
    }

    /// A shared step can have cold ranks or independently evicted variants.
    /// Install their initial generations in the same transaction as the
    /// replacements. Existing families still require ABI compatibility.
    pub fn install_atomic_group(
        &self,
        updates: Vec<(FamilyId, CandidateGeneration<P>)>,
    ) -> Result<PublishReceipt, GenerationError> {
        self.publish_group(updates, true, |_| ())
            .map(|(receipt, ())| receipt)
    }

    /// Stage the entire live closure and any cold peers against one production snapshot.
    /// All candidates are checked before the first trial pin can escape.
    pub fn stage_atomic_group(
        &self,
        updates: Vec<(FamilyId, CandidateGeneration<P>)>,
    ) -> Result<StagedGenerationGroup<'_, P>, GenerationError> {
        self.stage_group(updates, None)
    }

    /// A new arithmetic contract can be trialed without migration only when
    /// no resident state crosses the change. The ABI and trial ownership
    /// checks, publication lock and supersession fences are unchanged.
    pub fn stage_stateless_precision_change(
        &self,
        updates: Vec<(FamilyId, CandidateGeneration<P>)>,
        precision: &str,
    ) -> Result<StagedGenerationGroup<'_, P>, GenerationError> {
        self.stage_group(updates, Some(precision))
    }

    fn stage_group(
        &self,
        mut updates: Vec<(FamilyId, CandidateGeneration<P>)>,
        precision: Option<&str>,
    ) -> Result<StagedGenerationGroup<'_, P>, GenerationError> {
        let baseline = match self.trial_baseline(&mut updates, precision) {
            Ok(baseline) => baseline,
            Err(error) => {
                // The read lock has gone. A destructor may itself update the registry.
                updates.into_iter().rev().for_each(drop);
                return Err(error);
            }
        };
        Ok(StagedGenerationGroup {
            registry: self,
            cohort: Arc::new(TrialCohort {
                members: Self::form_group(updates),
                baseline,
            }),
        })
    }

    fn trial_baseline(
        &self,
        updates: &mut [(FamilyId, CandidateGeneration<P>)],
        precision: Option<&str>,
    ) -> Result<TrialBaseline<P>, GenerationError> {
        let families = self.families.read().expect("generation registry lock");
        let seen = Self::check_group(&families, updates, true, precision)?;
        if let Some(missing) = families.keys().filter(|key| !seen.contains(*key)).min() {
            return Err(GenerationError::MissingTrialMember(missing.clone()));
        }
        drop(seen);
        let mut expected = Vec::with_capacity(updates.len());
        for (family, candidate) in updates {
            let active = families.get(family);
            // A clone could otherwise publish or mutate the private
            // executable independently of the staging owner.
            if Arc::get_mut(&mut candidate.payload).is_none() {
                return Err(GenerationError::SharedTrialPayload(family.clone()));
            }
            expected.push(active.map(|generation| generation.id));
        }
        Ok(TrialBaseline {
            revision: Arc::downgrade(&families),
            expected,
        })
    }

    fn publish_group<R>(
        &self,
        updates: Vec<(FamilyId, CandidateGeneration<P>)>,
        install_missing: bool,
        admit: impl FnOnce(&Arc<ExecutableGeneration<P>>) -> R,
    ) -> Result<(PublishReceipt, R), GenerationError> {
        let families = self.families.write().expect("generation registry lock");
        Self::check_group(&families, &updates, install_missing, None)?;
        Ok(Self::install_locked(
            families,
            Self::form_group(updates),
            admit,
        ))
    }

    fn check_group<'a>(
        families: &ActiveGenerations<P>,
        updates: &'a [(FamilyId, CandidateGeneration<P>)],
        install_missing: bool,
        precision: Option<&str>,
    ) -> Result<HashSet<&'a FamilyId>, GenerationError> {
        if updates.is_empty() {
            return Err(GenerationError::EmptyAtomicBatch);
        }
        let mut seen = HashSet::with_capacity(updates.len());
        for (family, candidate) in updates {
            if !seen.insert(family) {
                return Err(GenerationError::DuplicateFamilyInBatch(family.clone()));
            }
            let key = &candidate.compatibility_key;
            if let Some(tag) = precision {
                if key.precision_tag() != tag
                    || !key.state_regions.is_empty()
                    || key.external_ports.iter().any(|p| p.state_role.is_some())
                {
                    return Err(GenerationError::InvalidPrecisionTrial(family.clone()));
                }
            }
            let Some(active) = families.get(family) else {
                if install_missing {
                    continue;
                }
                return Err(GenerationError::UnknownFamily(family.clone()));
            };
            let old = &active.compatibility_key;
            let expected;
            let required = if let Some(tag) = precision {
                // Compare the entire old ABI under the requested arithmetic
                // contract. Any old state also fails this comparison because
                // the proposed contract above is stateless.
                expected = BindingCompatibilityKey::new(
                    old.abi_version, old.external_ports.clone(), old.state_regions.clone(), tag,
                );
                &expected
            } else {
                old
            };
            required.check_compatible(key).map_err(|reason| GenerationError::IncompatibleReload {
                active: active.id,
                reason,
            })?;
            if active.candidate_id == Some(candidate.id) && !active.matches(candidate) {
                return Err(GenerationError::ConflictingCandidate(candidate.id));
            }
        }
        Ok(seen)
    }

    fn form_group(updates: Vec<(FamilyId, CandidateGeneration<P>)>) -> GenerationMembers<P> {
        updates
            .into_iter()
            .map(|(family, candidate)| {
                let generation = ExecutableGeneration::new(
                    Some(candidate.id),
                    candidate.compatibility_key,
                    candidate.graph_compat_digest,
                    candidate.payload,
                    candidate.resources,
                );
                (family, generation)
            })
            .collect()
    }

    /// One installation point for ordinary and trialed updates. The caller
    /// holds the write lock from validation through the final admission.
    fn install_locked<R>(
        mut families: std::sync::RwLockWriteGuard<'_, Arc<ActiveGenerations<P>>>,
        members: GenerationMembers<P>,
        admit: impl FnOnce(&Arc<ExecutableGeneration<P>>) -> R,
    ) -> (PublishReceipt, R) {
        let mut old = Vec::with_capacity(members.len());
        let mut changes = members.into_iter().map(|(family, next)| {
            if let Some(current) = families.get(&family) {
                if current.candidate_id == next.candidate_id {
                    // Idempotent direct publication retains the original generation.
                    old.push(next);
                    return GenerationChange {
                        family,
                        new_generation: current.id,
                        previous: None,
                    };
                }
            }
            let new_generation = next.id;
            let previous = Arc::make_mut(&mut families)
                .insert(family.clone(), next)
                .map(|replaced| {
                    let release = (replaced.id, replaced.released.0.clone());
                    old.push(replaced);
                    release
                });
            GenerationChange {
                family,
                new_generation,
                previous,
            }
        });
        let primary = changes.next().expect("nonempty publication");
        let dependents = changes.collect();
        let admission = admit(&families[&primary.family]);
        drop(families);
        drop(old);
        (
            PublishReceipt {
                primary,
                dependents,
            },
            admission,
        )
    }
}
