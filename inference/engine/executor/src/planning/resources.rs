use super::{assessment, weight_bytes_by_component, ModelLoadPlan, PlannedMethod};
use crate::{
    PreparedDrafterGraphs, PreparedStateCopies,
    PreparedVisionGraphs,
};
use magnitude_family_contracts::ModelDefinition;
use magnitude_state::{
    BankCapacity, ComponentDescriptor, ComponentSpec, HistoryDomainId, HistoryDomainKind,
    HistoryDomainLayout, HistoryDomainPlan, HistoryDomainTrace, KvCodec, LayerRef,
    ModelStateLayout, StateStore, StoreBindings,
};
use seismic::{BackendName, Pool, SlabLayout};
use std::num::NonZeroUsize;

/// Rows of one prefill forward in the evaluation harness's loads, as the
/// service bounds them.
pub const EVALUATION_PREFILL_ROWS: usize = 512;

/// Per-step prefill token allowance.
///
/// Distinguishes the standard default (`Auto`, 512 rows, eligible for
/// VRAM-gated promotion on CUDA and Metal whole-resident loads) from an
/// explicit caller-selected allowance (`Explicit(n)`), which is preserved
/// verbatim even when `n == 512` or `n < decode_tokens`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PrefillAllowance {
    /// Standard 512-row prefill budget, eligible for VRAM-gated promotion on
    /// CUDA and Metal whole-resident loads.
    Auto,
    /// Explicit per-step prefill token limit, preserved verbatim without
    /// promotion.
    Explicit(usize),
}

impl PrefillAllowance {
    /// Concrete prefill token count (`EVALUATION_PREFILL_ROWS` when `Auto`).
    pub const fn tokens(self) -> usize {
        match self {
            Self::Auto => EVALUATION_PREFILL_ROWS,
            Self::Explicit(tokens) => tokens,
        }
    }
}

/// The token allowances of a service's steps, from which a load's launch
/// bounds follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepAllowances {
    pub prefill_tokens: usize,
    pub decode_tokens: usize,
}

impl StepAllowances {
    /// The evaluation harness's drafting load: prefill forwards of
    /// [`EVALUATION_PREFILL_ROWS`] rows, decode rounds of sixteen.
    pub const EVALUATION_DRAFTING: Self =
        Self { prefill_tokens: EVALUATION_PREFILL_ROWS, decode_tokens: 16 };

    /// Derive prefill and decode step allowances directly from the activation
    /// scratch byte budget, per-row activation bytes, and hardware roofline
    /// prefill knee (`RowClassConfig::from_hardware`).
    pub fn from_budget(
        scratch_budget_bytes: u64,
        bytes_per_prefill_row: u64,
        roofline_knee_rows: usize,
        decode_tokens: usize,
    ) -> Self {
        let cfg = magnitude_batching::RowClassConfig::from_hardware(
            roofline_knee_rows,
            scratch_budget_bytes,
            bytes_per_prefill_row,
        );
        Self {
            prefill_tokens: cfg.max_rows,
            decode_tokens: decode_tokens.max(1),
        }
    }

    /// The most rows one launch carries: the larger step allowance.
    pub const fn launch_rows(self) -> usize {
        if self.prefill_tokens > self.decode_tokens { self.prefill_tokens } else { self.decode_tokens }
    }

    /// The most requests one launch serves. Every request consumes at least
    /// one token in either phase, so a prefill round can have as many
    /// request slots as its larger allowance admits.
    pub const fn launch_slots(self) -> usize {
        self.launch_rows()
    }

    /// The most rows one launch selects a token for, and the most requests
    /// one drafter launch drafts for: the decode allowance.
    pub const fn selection_bound(self) -> usize {
        self.decode_tokens
    }
}

/// The service's bounds a load plans for. None is a request-count batch
/// width: a launch is bounded by its token budget (rows and request slots
/// are compiled shape classes), its vocabulary work by the selection bound,
/// and every per-request resource beyond what one request needs grows
/// elastically under heap claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceLimits {
    /// Rows one launch admits: the larger step token budget.
    pub max_launch_rows: usize,
    /// Rows one prefill round admits: preserved separately from
    /// `max_launch_rows` so a larger decode allowance never inflates prefill.
    pub max_prefill_rows: usize,
    /// Requests one launch serves: its largest request-slot class.
    pub max_launch_slots: usize,
    /// Target rows one launch selects a token for. The selection bound: every
    /// vocabulary-wide buffer of the target readout is sized by it.
    pub max_selected_rows: usize,
    /// Requests one drafter launch drafts for: the selection bound of the
    /// head and separate draft.
    pub max_drafting_slots: usize,
    /// Rows one launch may export full logits for. Zero for a served load,
    /// which prepares no logits class; diagnostics that read logits set it.
    pub exported_logits_rows: usize,
    pub max_images_per_request: usize,
    pub max_image_cells: usize,
    /// Queue each continuable target step's successor before the step
    /// completes (cross-step pipelining): one more target launch in flight
    /// and one more successor bank per live request.
    pub lookahead: bool,
    /// The most launches one chain runs (`TargetProgram::submit`): a
    /// prompt's consecutive chunks run layer-major as one chain, each with
    /// its own region of the launch-row buffers and its own output slot of
    /// the chain's rotation. Every chunk of a whole-context prompt; a group
    /// runs within the places its class claims as it opens
    /// (`ExecutorDomain::open_group`).
    pub chain_capacity: NonZeroUsize,
    /// Conversations the load holds at once at the fit depth: the workload
    /// whose history and recurrent banks the plan charges and opportunistic
    /// growth leaves room for (`StateCapacityPlan::workload_state_bytes`).
    /// One for a served load, whose further requests wait for memory; a
    /// diagnostic that holds several sequences at once declares them.
    pub conversations: NonZeroUsize,
}

/// The most launches of a prompt group one merged-expert pass covers: its
/// rows are a launch region's times these. It sizes the pass's merged
/// experts and row table, which every group shares, and the pass graphs
/// sealed at each length up to it; a group of more launches runs several
/// passes. It is a priced holding: one
/// launch is the least that is a pass, and each larger count is worth the
/// prefill seconds its fewer passes save. `execution_plan` is its single
/// owner, bounded by the chain's places.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PassLaunches(NonZeroUsize);

impl PassLaunches {
    /// One launch a pass: the least that is a pass, and what a prompt
    /// group's routed layers run when nothing more is granted.
    pub const FLOOR: Self = Self(NonZeroUsize::MIN);

    pub const fn new(launches: NonZeroUsize) -> Self {
        Self(launches)
    }

    pub const fn get(self) -> usize {
        self.0.get()
    }

    /// As many launches as `limits`' chain holds: a pass over a whole
    /// group, the most a pass can cover.
    pub const fn whole_chain(limits: ResourceLimits) -> Self {
        Self(limits.chain_capacity)
    }
}

/// The most merged cells one image encodes, whatever its model declares and
/// whatever its device: about 4.2 MP at Qwen3-VL's 32-pixel cells. A larger
/// image is resized down to it.
pub const MAX_IMAGE_CELLS: usize = 4096;

/// The most merged cells one image encodes on the CPU backend. An image is
/// one launch, and a CPU launch completes during its submission, so nothing
/// (a cancellation, a stop, an admission, a status request) is applied until
/// the whole tower has run. On a 4-vCPU x86 host Qwen3.5 0.8B's tower encodes
/// 64 cells in ~4 s, 256 in ~17 s, 1024 in ~130 s and 4000 in ~45 min. A
/// larger image is resized down to it: about 0.26 MP at Qwen3-VL's 32-pixel
/// cells.
pub const CPU_IMAGE_CELLS: usize = 256;

/// The most merged cells one image encodes on `backend`, whatever its model
/// declares.
pub const fn max_image_cells(backend: BackendName) -> usize {
    match backend {
        BackendName::Cpu => CPU_IMAGE_CELLS,
        _ => MAX_IMAGE_CELLS,
    }
}

/// The most merged cells one image of `definition` encodes in a load whose
/// launches carry `launch_rows` rows and whose device encodes at most
/// `device_cells` ([`max_image_cells`]): the declared resize's bound within
/// `device_cells`. Prefill places an image's features across launches, unless
/// its rows attend each other in the decoder: such an image is one launch.
/// Zero without vision.
pub fn image_cell_limit(
    definition: &ModelDefinition,
    launch_rows: usize,
    device_cells: usize,
) -> Result<usize, crate::PlanError> {
    let Some(vision) = &definition.vision else {
        return Ok(0);
    };
    let declared = vision
        .max_cells()
        .map_err(|error| crate::PlanError::InvalidDefinition(error.to_string()))?;
    let declared = usize::try_from(declared).unwrap_or(usize::MAX);
    let bidirectional = definition.decoder.sublayers().any(|(_, sublayer)| {
        matches!(
            &sublayer.op,
            magnitude_family_contracts::Operator::Attention(attention)
                if attention.media_rows == magnitude_family_contracts::MediaRowAttention::Bidirectional
        )
    });
    let limit = declared.min(device_cells);
    let limit = if bidirectional {
        limit.min(launch_rows)
    } else {
        limit
    };
    if limit == 0 {
        return Err(crate::PlanError::InvalidDefinition(
            "the model's images encode no cells".into(),
        ));
    }
    Ok(limit)
}

/// The submitter's in-flight depth: the one authority on how many copies of
/// a per-step device resource the host keeps, so that it never rewrites one
/// the device still reads. Every copy count derives from it; only
/// [`ResourceLimits::flights`] forms one.
///
/// The target step groups begun and not ended at once are the submitted
/// step's and, with lookahead, its queued successor's (`domain::queue`): a
/// further group is queued only once the owner has taken the submitted
/// one's outcome, which ends its group, and the rest of a chain runs in the
/// chain's group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FlightDepth {
    groups: NonZeroUsize,
}

impl FlightDepth {
    /// A depth of one group in flight, no lookahead: a host-only routing
    /// replay's, which takes its reads one at a time (`experts::replay`).
    pub(crate) const SERIAL: Self = Self { groups: NonZeroUsize::MIN };

    /// Whether a continuable step's successor is queued behind it
    /// (cross-step pipelining).
    pub fn pipelines(self) -> bool {
        self.groups.get() > 1
    }

    /// Target step groups begun and not ended at once.
    pub fn groups(self) -> usize {
        self.groups.get()
    }

    /// Target launches in flight at once with prompt groups of `places`
    /// launches: a step and, with lookahead, its queued successor, or a
    /// group's launches, each at a place of its own.
    pub fn launches(self, places: usize) -> usize {
        self.groups().max(places)
    }

    /// The in-flight capacity of a per-launch resource with a held class of
    /// `places` places: what `lanes` lanes, each launch of which uses the
    /// resource `uses` times, can have in flight at once. Each lane keeps
    /// its [`Self::launches`] in flight, a launch holding its lease until
    /// its completion is observed; one launch more is being built or having
    /// its completion observed. A ring of this many entries reuses each only
    /// after the work that last used it has completed: the one sizing rule
    /// of every per-launch ring (`seismic::FlightRing`).
    pub fn capacity(self, places: usize, lanes: usize, uses: usize) -> usize {
        (lanes * self.launches(places) + 1) * uses
    }

    /// Steps begun and not ended at once on a load of `places` chain places:
    /// each group in flight of at most `places` steps, each at a place of
    /// its own (`BankPart::placed`). The routed kernels' `FLIGHT`: step `q`'s
    /// records are its sequence modulo these.
    pub const fn steps(self, places: u64) -> u64 {
        self.groups.get() as u64 * places
    }
}

impl FlightDepth {
    /// A depth of a step and its lookahead successor: a served load's.
    pub(crate) const PIPELINED: Self = Self { groups: NonZeroUsize::new(2).unwrap() };
}

impl ResourceLimits {
    /// The most rows a decode step's launch takes: a row for each of its
    /// requests, at most a launch's slots, in the row class covering them.
    /// A launch of no more rows is one a decode step may make, whose graphs
    /// a family keeps live for every launch in flight and charges
    /// (`seismic::LaunchGraphs::of`).
    pub fn decode_rows(&self) -> u64 {
        magnitude_batching::row_class(self.max_launch_slots.min(self.max_launch_rows))
            .expect("a launch takes a row and no more than a class holds") as u64
    }

    /// The most rows a launch of chained decode passes holds, exact and
    /// front: the decode form's rows ([`crate::CHAINED_ROWS`]) within the
    /// selection bound, as each of its rows selects. A pass the host builds
    /// and the pass queued behind its predecessor are both held to it.
    pub fn chained_rows(&self) -> usize {
        self.max_selected_rows.min(crate::CHAINED_ROWS)
    }

    /// The in-flight depth these limits plan for: the one authority every
    /// per-step copy count reads.
    pub const fn flights(&self) -> FlightDepth {
        // The submitted step's group, and its queued successor's.
        FlightDepth {
            groups: NonZeroUsize::MIN.saturating_add(self.lookahead as usize),
        }
    }

    /// Successor banks a request holds in flight at once: one for each
    /// group in flight ([`FlightDepth::groups`]), its step's and its queued
    /// successor's; a chain's launches alternate two
    /// (`magnitude_state::OwnedChainedAdvance`), whatever its length. So
    /// they do not follow a group's class: every class of two places or
    /// more takes two, and a request's banks are granted when it opens
    /// (`ExecutorDomain::provision_open`), before any group's class is.
    pub fn target_successor_banks(&self) -> usize {
        self.flights().groups().max(self.chain_capacity.get().min(2))
    }

    /// The graph slots a load commits at startup, `fronts` where it does
    /// (`ModelLoadPlan::fronts`): its prompt groups' floor of one place
    /// (`class_slots`). Nothing below it is ever released, so a group always
    /// runs, in Reclaim too, without allocating.
    pub fn startup_slots(&self, fronts: bool) -> StartupSlots {
        self.class_slots(1, fronts)
    }

    /// One activation and an output per concurrent launch, plus the
    /// retained output that can still be held by its request.
    /// Outputs a request retains after its launch completes (readout
    /// features, head drafts, encoded images) start at one request's need
    /// and grow one slot at a time under a heap claim. A load that `fronts`
    /// (`ModelLoadPlan::fronts`) runs a front head launch behind each
    /// chained step, which its step's head launch slots cover, but the
    /// prompt's closing chunk runs its drafter entry's and its front one at
    /// once: one launch more than its target launches, as only the chain's
    /// holder closes its prompt in flight.
    pub fn class_slots(&self, places: usize, fronts: bool) -> StartupSlots {
        let launches = self.flights().launches(places);
        // Chained prompt chunks defer their drafter entry (and closing front
        // launch) to `claim_queued`, so at most `flights.groups` drafter
        // launches plus one closing front launch ever run at once, whatever
        // `places` the prompt group merges.
        let head = self.flights().groups() + usize::from(fronts);
        StartupSlots {
            target: GraphSlots {
                activations: launches,
                output: 1 + launches,
            },
            head: GraphSlots {
                activations: head,
                output: 1 + head,
            },
            // Vision holds nothing until an image arrives: a text-only
            // session never uses it. An encode claims storage of its image's
            // class (`VisionPool`).
            vision: GraphSlots {
                activations: 0,
                output: 0,
            },
            state: GraphSlots {
                activations: 1,
                output: 1,
            },
        }
    }
}

/// One graph family's slot counts: concurrent activations, each with its
/// upload regions, and output arenas.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphSlots {
    pub activations: usize,
    pub output: usize,
}

/// Every graph family's startup slots (see [`ResourceLimits::startup_slots`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StartupSlots {
    pub target: GraphSlots,
    pub head: GraphSlots,
    pub vision: GraphSlots,
    pub state: GraphSlots,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceCapacity {
    /// Stable capacity of the selected device's physical allocation domain.
    pub domain_bytes: u64,
    /// Whether the selected device forms Metal tensor operations, as its
    /// executor reports (`seismic::Executor::forms_tensor_operations`):
    /// it decides the graph classes a plan has, so assessment and load plan
    /// the same graphs. A plan for no concrete device states which it
    /// assumes.
    pub tensor_operations: TensorOperations,
    /// How the selected device makes its native allocations
    /// (`seismic::Limits::allocations`): what the state pool's blocks are,
    /// and so what its slabs are charged in whole blocks of.
    pub allocations: seismic::NativeAllocations,
}

/// Whether a device forms Metal tensor operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorOperations {
    Formed,
    Absent,
}

impl TensorOperations {
    pub fn of(forms: bool) -> Self {
        if forms {
            Self::Formed
        } else {
            Self::Absent
        }
    }

    /// Derive Metal tensor-operations availability directly from an
    /// authoritative [`seismic::DeviceSpec`]: formed iff the target is Metal
    /// MSL 4.0+ (Apple10+) advertising opaque cooperative matrix atoms.
    pub fn from_device_spec(spec: &seismic::DeviceSpec) -> Self {
        let forms = matches!(
            spec.dialect_floor(),
            seismic::DialectVersionFloor::MetalMsl {
                gpu_family,
                msl_major,
                ..
            } if gpu_family >= 10 && msl_major >= 4
        ) && spec
            .capabilities()
            .matrix_atoms
            .iter()
            .any(|atom| atom.layout == seismic::MatrixLayoutTransparency::OpaqueCooperative);
        Self::of(forms)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateCapacityPlan {
    /// Largest number of one-row requests the physical domain could hold.
    pub live_requests: usize,
    /// Explicit branch checkpoints resident at once.
    pub checkpoints: usize,
    /// Cross-request prefix entries retention may hold.
    pub retention_entries: usize,
    pub history_rows: usize,
    pub workload_state_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceBytes {
    pub target_weights: u64,
    pub head_weights: u64,
    pub vision_weights: u64,
    pub history: u64,
    pub recurrent_banks: u64,
    /// Fixed native argument/result buffers owned by every attested entry.
    pub prepared_programs: u64,
    pub scratch: u64,
}

impl GraphSlots {
    /// Each slot kind scales independently, including on split-memory devices.
    pub(crate) fn added_demand(
        self,
        from: Self,
        activation: crate::memory::ClaimDemand,
        output: crate::memory::ClaimDemand,
    ) -> Result<crate::memory::ClaimDemand, &'static str> {
        let activations = self.activations.saturating_sub(from.activations);
        let outputs = self.output.saturating_sub(from.output);
        let bytes = |a, o| class_bytes(a, activations, o, outputs);
        Ok(crate::memory::ClaimDemand {
            device: bytes(activation.device, output.device)?,
            upload: bytes(activation.upload, output.upload)?,
            shared: bytes(activation.shared, output.shared)?,
            staged: bytes(activation.staged, output.staged)?,
            host: bytes(activation.host, output.host)?,
        })
    }
}

/// Independent storage lifetimes of a program. A decoder activation can
/// have many backings, so the per-allocation limit applies to the largest
/// individual tensor, never to their sum.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlotCharge {
    pub activation: crate::memory::ClaimDemand,
    pub output: crate::memory::ClaimDemand,
    largest_allocation: u64,
    pub activations: usize,
    pub output_slots: usize,
    pub committed_bytes: u64,
    pub graphs: seismic::LaunchGraphs,
}

impl SlotCharge {
    fn new(
        activation: crate::memory::ClaimDemand,
        output: crate::memory::ClaimDemand,
        largest_allocation: u64,
        graphs: seismic::LaunchGraphs,
        slots: GraphSlots,
    ) -> Result<Self, String> {
        let committed_bytes = slots
            .added_demand(GraphSlots::default(), activation, output)?
            .checked_bytes()
            .ok_or("program storage byte count overflows")?;
        Ok(Self {
            activation,
            output,
            largest_allocation,
            activations: slots.activations,
            output_slots: slots.output,
            committed_bytes,
            graphs,
        })
    }

    fn program(
        storage: crate::ProgramStorage,
        graphs: seismic::LaunchGraphs,
        slots: GraphSlots,
        outputs: crate::resources::Outputs,
    ) -> Result<Self, String> {
        Self::new(
            storage.activation_demand(),
            storage.output_demand(outputs),
            storage.workspace.max(storage.upload).max(storage.output),
            graphs,
            slots,
        )
    }

    pub(crate) fn serial(
        storage: crate::ProgramStorage,
        graphs: seismic::LaunchGraphs,
        slots: GraphSlots,
    ) -> Result<Self, String> {
        Self::program(storage, graphs, slots, crate::resources::Outputs::Device)
    }

    pub(crate) fn head(
        storage: crate::ProgramStorage,
        graphs: seismic::LaunchGraphs,
        slots: GraphSlots,
    ) -> Result<Self, String> {
        Self::program(storage, graphs, slots, crate::resources::Outputs::Host)
    }

    pub(crate) fn slots(&self) -> GraphSlots {
        GraphSlots { activations: self.activations, output: self.output_slots }
    }

    pub(crate) fn admits(
        &self,
        storage: crate::ProgramStorage,
        outputs: crate::resources::Outputs,
    ) -> bool {
        self.activation == storage.activation_demand() && self.output == storage.output_demand(outputs)
    }

    pub fn largest_slot_allocation(&self) -> u64 {
        self.largest_allocation
    }

    fn rank_demand(&self, max_allocation: u64) -> Result<crate::memory::ClaimDemand, String> {
        let largest = self.largest_slot_allocation();
        if largest > max_allocation {
            return Err(format!(
                "decoder backing requires {largest} bytes, exceeding the rank allocation limit of {max_allocation} bytes"
            ));
        }
        self.startup_demand()
    }

    pub(crate) fn startup_demand(&self) -> Result<crate::memory::ClaimDemand, String> {
        Ok(self.slots().added_demand(GraphSlots::default(), self.activation, self.output)?)
    }

    /// Storage and recorded graphs added by a concurrency increase.
    pub(crate) fn growth_demand(
        &self,
        from: GraphSlots,
        to: GraphSlots,
    ) -> Result<(crate::memory::ClaimDemand, seismic::GraphCensus), String> {
        let demand = to.added_demand(from, self.activation, self.output)?;
        let decode = u64::try_from(self.activations).ok();
        let held = |activations: usize| {
            u64::try_from(activations)
                .ok()
                .zip(decode)
                .and_then(|(activations, decode)| self.graphs.held_with_decode(activations, decode.min(activations)))
        };
        let graphs = held(to.activations.max(from.activations))
            .zip(held(from.activations))
            .and_then(|(grown, held)| grown.minus(held))
            .ok_or("a graph family's hold overflows")?;
        Ok((demand, graphs))
    }


}

/// The bytes of `activations` activations of `activation_bytes` and
/// `outputs` output slots of `output_bytes`.
pub(crate) fn class_bytes(activation_bytes: u64, activations: usize, output_bytes: u64, outputs: usize) -> Result<u64, &'static str> {
    let slots = |bytes: u64, slots: usize| u64::try_from(slots).ok().and_then(|slots| bytes.checked_mul(slots));
    slots(activation_bytes, activations)
        .zip(slots(output_bytes, outputs))
        .and_then(|(activations, outputs)| activations.checked_add(outputs))
        .ok_or("a graph pool's bytes overflow")
}

/// What recording the graphs of `more` takes on a device of `cost` whose
/// graph budget is `budget` (`seismic::Device::graph_budget`): the memory
/// the budget with them costs beyond what it costs now, in the storage the
/// graphs hold it in. A device's graphs are priced as a whole, so the
/// difference counts the granules `more` adds.
pub(crate) fn graph_demand(
    cost: seismic::GraphCost,
    budget: seismic::GraphCensus,
    more: seismic::GraphCensus,
) -> Result<crate::memory::ClaimDemand, String> {
    let priced = |census| cost.reservation(census).ok_or_else(|| "a graph budget's memory overflows".to_owned());
    let grown = budget.plus(more).ok_or("a graph budget overflows")?;
    let bytes = priced(grown)?.beyond(priced(budget)?);
    Ok(crate::memory::ClaimDemand { device: bytes.device, upload: bytes.upload, ..Default::default() })
}

/// What the startup activations of `charges` hold of their device's graph
/// budget: each family's graphs at its activations, each a launch in
/// flight (`SlotCharge::graphs`), whatever places or classes they
/// run.
pub(crate) fn startup_graphs(charges: &[&SlotCharge]) -> Result<seismic::GraphCensus, String> {
    charges.iter().try_fold(seismic::GraphCensus::default(), |census, charge| {
        u64::try_from(charge.activations)
            .ok()
            .and_then(|activations| charge.graphs.held(activations))
            .and_then(|held| census.plus(held))
            .ok_or_else(|| "the startup graphs' census overflows".to_owned())
    })
}

pub(crate) fn startup_demand<'a>(
    charges: impl IntoIterator<Item = &'a SlotCharge>,
) -> Result<crate::memory::ClaimDemand, String> {
    charges.into_iter().try_fold(
        crate::memory::ClaimDemand::default(),
        |total, charge| {
            total.checked_plus(charge.startup_demand()?)
                .ok_or_else(|| "program storage byte count overflows".to_owned())
        },
    )
}

/// All storage committed at startup for program activations and outputs.
pub(crate) fn graph_scratch_bytes(charges: &[&SlotCharge]) -> Result<u64, String> {
    charges
        .iter()
        .try_fold(0u64, |bytes, charge| {
            bytes.checked_add(charge.committed_bytes)
        })
        .ok_or_else(|| "graph scratch byte count overflows".into())
}

#[derive(Default)]
pub(crate) struct BankSlabCache {
    banks: std::sync::OnceLock<Result<u32, String>>,
    layout: std::sync::OnceLock<Result<Option<SlabLayout>, String>>,
}

impl Clone for BankSlabCache {
    fn clone(&self) -> Self {
        let cloned = Self::default();
        if let Some(v) = self.banks.get() {
            let _ = cloned.banks.set(v.clone());
        }
        if let Some(v) = self.layout.get() {
            let _ = cloned.layout.set(v.clone());
        }
        cloned
    }
}

impl std::fmt::Debug for BankSlabCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BankSlabCache").finish()
    }
}

impl PartialEq for BankSlabCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for BankSlabCache {}

/// Exact projection used to construct one numerical state arena. The planner
/// owns every capacity and byte fact; construction only materializes it.
/// `history` is the store's history domains as `StateStore::new` takes them;
/// `domains` projects each stored domain, indexed by `HistoryDomainId`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateStorePlan {
    pub context_rows: usize,
    /// The largest advance (slot rows): Window domains' row limit.
    pub max_advance: usize,
    pub history: Vec<HistoryDomainPlan>,
    pub domains: Vec<HistoryStorePlan>,
    pub recurrent_components: Vec<ComponentSpec>,
    pub bank_capacity: BankCapacity,
    pub recurrent_bank_bytes: u64,
    pub zero_seed_bytes: u64,
    pub recurrent_pool_bytes: u64,
    /// The bytes of a granule of the state's history pool ([`history_granule_parts`]):
    /// each history slab takes one, and holds as many whole pages as fit it.
    pub granule: u64,
    /// The state history pool's block of those granules (`seismic::block_bytes`),
    /// what a load opens it at: its slabs are charged in whole blocks
    /// ([`Self::slab_charge`]).
    pub block: seismic::BlockSize,
    /// The bytes of a granule of the state's recurrent bank pool, when the
    /// store has recurrent components; `None` for pure-attention stores.
    pub recurrent_granule: Option<u64>,
    /// The state recurrent pool's block of those granules (`seismic::block_bytes`).
    pub recurrent_block: Option<seismic::BlockSize>,
    pub(crate) cached_bank_slab: BankSlabCache,
}

/// One stored history domain of a store plan: exactly what the store derives
/// for it (see `StateStore::allocation_trace`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryStorePlan {
    pub kind: HistoryDomainKind,
    pub components: Vec<ComponentDescriptor>,
    /// Reserved row addresses, sealed into graphs.
    pub rows: usize,
    pub row_bytes: u64,
    pub slab_rows: u32,
    pub page_rows: u32,
    pub span_limit: usize,
}

/// A stored history domain as a draft head's graphs bind it: its read (the
/// index of its tables among a launch row's histories), its reserved rows and
/// its slab rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct DomainRows {
    pub read: usize,
    pub rows: u64,
    pub slab_rows: u32,
}

/// The state a causal draft head's graphs bind ([`StateStorePlan::head_geometry`]):
/// the rows of its block's attention, its indexer's pending keys (Window) and
/// unit keys (Block) if it selects, and the most spans any of them presents
/// to a launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct HeadHistoryGeometry {
    pub tokens: DomainRows,
    pub indexer: Option<[DomainRows; 2]>,
    pub span_limit: usize,
}

/// The history an attention layer binds: its stored domain, and the
/// component whose regions it reads (its own, or a Shared domain's source).
#[derive(Clone, Copy, Debug)]
pub struct LayerHistory<'a> {
    pub domain: HistoryDomainId,
    pub store: &'a HistoryStorePlan,
    pub component: &'a ComponentDescriptor,
}

impl HistoryStorePlan {
    fn trace(&self) -> HistoryDomainTrace {
        HistoryDomainTrace {
            kind: self.kind,
            capacity: self.rows,
            row_bytes: self.row_bytes,
            bytes: self.row_bytes * self.rows as u64,
            slab_rows: self.slab_rows as usize,
            page_rows: self.page_rows as usize,
            span_limit: self.span_limit,
        }
    }

    pub fn slab_layout(&self) -> Result<SlabLayout, String> {
        let regions = magnitude_state::slab_regions(&self.components);
        SlabLayout::for_regions(u64::from(self.slab_rows), self.rows as u64, &regions)
            .map_err(|error| error.to_string())
    }
}

impl StateStorePlan {
    /// The most spans any history of the store presents to one launch (a
    /// Shared reader included, see `magnitude_state::history_geometry`): the
    /// span class bound graphs are sealed to and launches are checked
    /// against (1 without history).
    pub fn span_limit(&self) -> usize {
        self.domains
            .iter()
            .map(|domain| domain.span_limit)
            .max()
            .unwrap_or(1)
    }

    /// The history `layer` binds, resolving a Shared layer to its source.
    /// `None` for a layer without history in this store.
    pub fn layer_history(&self, layer: LayerRef) -> Option<LayerHistory<'_>> {
        let owner = self
            .history
            .iter()
            .find_map(|plan| match &plan.layout {
                HistoryDomainLayout::Shared { source, layers } if layers.contains(&layer) => {
                    Some(*source)
                }
                _ => None,
            })
            .unwrap_or(layer);
        self.domains.iter().enumerate().find_map(|(index, store)| {
            store
                .components
                .iter()
                .find(|component| component.layer == owner && component.attended())
                .map(|component| LayerHistory {
                    domain: HistoryDomainId(index),
                    store,
                    component,
                })
        })
    }

    /// The history reads of a launch row of the store this plans
    /// (`StateStore::history_reads`).
    pub fn history_reads(&self) -> Result<magnitude_state::HistoryReads, String> {
        magnitude_state::HistoryReads::of(&self.history, self.context_rows, self.max_advance)
            .map_err(|error| error.to_string())
    }

    /// The raw keys' (Window) and block keys' (Block) domains of target
    /// block `block`'s indexer over its token rows
    /// (`LayerRef::IndexKeys { block, part: 0 }`). `None` for a block
    /// without one.
    pub fn indexer_history(&self, block: u32) -> Option<(&HistoryStorePlan, &HistoryStorePlan)> {
        let layer = LayerRef::IndexKeys { block, part: 0 };
        let find = |blocks: bool| self.produced_domain(layer, blocks).map(|(_, store)| store);
        Some((find(false)?, find(true)?))
    }

    /// The `(window_domain, block_domain)` IDs of target block `block`'s
    /// source-0 indexer (`LayerRef::IndexKeys { block, part: 0 }`).
    pub fn indexer_domain_ids(
        &self,
        block: u32,
    ) -> Option<(HistoryDomainId, HistoryDomainId)> {
        let layer = LayerRef::IndexKeys { block, part: 0 };
        let window = self.produced_domain(layer, false)?.0;
        let blocks = self.produced_domain(layer, true)?.0;
        Some((HistoryDomainId(window), HistoryDomainId(blocks)))
    }

    /// The domains of target block `block`'s pooled source `part`
    /// (`LayerRef::Pooled`), as `StateStore::produced_domains` binds them: the
    /// Window of its incomplete group (none at rate 1) and the Block of its
    /// rows, whose index keys (`LayerRef::IndexKeys`) share it. `None` for a
    /// source the block does not own.
    pub fn pooled_history(
        &self,
        block: u32,
        part: u32,
    ) -> Option<(Option<&HistoryStorePlan>, &HistoryStorePlan)> {
        let layer = LayerRef::Pooled { block, part };
        let find = |blocks: bool| self.produced_domain(layer, blocks).map(|(_, store)| store);
        Some((find(false), find(true)?))
    }

    /// The history read of target block `block`'s pooled source `part`'s
    /// Block domain: a stored domain's read is its index
    /// (`magnitude_state::HistoryReads`).
    pub fn pooled_read(&self, block: u32, part: u32) -> Option<usize> {
        self.produced_domain(LayerRef::Pooled { block, part }, true).map(|(read, _)| read)
    }

    /// The history read of target block `block`'s selected read's unit keys
    /// (`LayerRef::IndexKeys`, its first source's): their Block domain's.
    pub fn index_keys_read(&self, block: u32) -> Option<usize> {
        self.produced_domain(LayerRef::IndexKeys { block, part: 0 }, true).map(|(read, _)| read)
    }

    /// The Block (`blocks`) or Window domain holding `layer`'s produced rows,
    /// with its read index.
    fn produced_domain(&self, layer: LayerRef, blocks: bool) -> Option<(usize, &HistoryStorePlan)> {
        self.domains.iter().enumerate().find(|(_, store)| {
            matches!(store.kind, HistoryDomainKind::Block { .. }) == blocks
                && store
                    .components
                    .iter()
                    .any(|component| component.layer == layer)
        })
    }

    /// The store's one history domain, for a store whose history the
    /// caller addresses as one domain.
    pub fn sole_history(&self) -> Result<&HistoryStorePlan, String> {
        match self.domains.as_slice() {
            [domain] => Ok(domain),
            domains => Err(format!(
                "store has {} history domains where one is required",
                domains.len()
            )),
        }
    }

    /// The history a causal draft head's graphs bind: its own token rows and,
    /// when its attention selects, its indexer's two domains. The store
    /// holds nothing else.
    pub(crate) fn head_geometry(&self) -> Result<HeadHistoryGeometry, String> {
        let rows = |read: usize, store: &HistoryStorePlan| -> Result<DomainRows, String> {
            Ok(DomainRows {
                read,
                rows: u64::try_from(store.rows).map_err(|_| "head history rows exceed u64")?,
                slab_rows: store.slab_rows,
            })
        };
        let tokens = self
            .layer_history(LayerRef::Head(0))
            .ok_or("a head's store keeps no history of its block")?;
        let indexer = match (
            self.produced_domain(LayerRef::HeadIndexKeys { block: 0, part: 0 }, false),
            self.produced_domain(LayerRef::HeadIndexKeys { block: 0, part: 0 }, true),
        ) {
            (Some((window, pending)), Some((blocks, units))) => {
                Some([rows(window, pending)?, rows(blocks, units)?])
            }
            (None, None) => None,
            _ => return Err("a head's indexer keeps one of its two domains".into()),
        };
        let kept = 1 + 2 * usize::from(indexer.is_some());
        if self.domains.len() != kept {
            return Err(format!(
                "a head's store has {} history domains where its block's attention keeps {kept}",
                self.domains.len()
            ));
        }
        Ok(HeadHistoryGeometry {
            tokens: rows(tokens.domain.0, tokens.store)?,
            indexer,
            span_limit: self.span_limit(),
        })
    }

    pub fn bank_slab_banks(&self) -> Result<u32, String> {
        self.cached_bank_slab
            .banks
            .get_or_init(|| {
                let regions = magnitude_state::bank_regions(&self.recurrent_components);
                let granule = self.recurrent_granule.unwrap_or(self.granule);
                u32::try_from(magnitude_state::banks_per_slab(&regions, granule)?)
                    .map_err(|_| "bank slab count exceeds u32".into())
            })
            .clone()
    }

    pub fn bank_slab_layout(&self) -> Result<Option<SlabLayout>, String> {
        self.cached_bank_slab
            .layout
            .get_or_init(|| {
                if self.recurrent_components.is_empty() {
                    return Ok(None);
                }
                let regions = magnitude_state::bank_regions(&self.recurrent_components);
                let logical_banks = self
                    .bank_capacity
                    .storage_total()
                    .map_err(|error| error.to_string())?;
                SlabLayout::for_regions(
                    u64::from(self.bank_slab_banks()?),
                    logical_banks as u64,
                    &regions,
                )
                .map(Some)
                .map_err(|error| error.to_string())
            })
            .clone()
    }

    /// Every stored domain's address table and first slab, a granule.
    pub fn startup_history_bytes(&self) -> Result<u64, String> {
        self.domains.iter().try_fold(0u64, |total, domain| {
            domain
                .slab_layout()?
                .address_table_bytes
                .checked_add(self.granule)
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or_else(|| "initial history slab charge overflows".into())
        })
    }

    /// The first history slabs `StateStore::new` backs (one granule per stored
    /// history domain), without tables.
    pub fn startup_history_slab_bytes(&self) -> Result<u64, String> {
        (self.domains.len() as u64)
            .checked_mul(self.granule)
            .ok_or_else(|| "initial history slab charge overflows".into())
    }

    /// The first recurrent bank slabs `StateStore::new` backs, without tables.
    pub fn startup_bank_slab_bytes(&self) -> Result<u64, String> {
        if self.bank_slab_layout()?.is_none() {
            return Ok(0);
        }
        self.bank_slab_bytes_at_count(
            self.bank_capacity.startup_banks().map_err(|error| error.to_string())? as u64,
        )
    }

    /// The address table and the slabs of the banks committed at
    /// construction ([`magnitude_state::BankCapacity::startup_banks`]).
    pub fn startup_bank_bytes(&self) -> Result<u64, String> {
        self.bank_bytes_at_count(self.bank_capacity.startup_banks().map_err(|error| error.to_string())? as u64)
    }

    pub fn bank_slab_bytes_at_count(&self, banks: u64) -> Result<u64, String> {
        if self.bank_slab_layout()?.is_none() {
            return Ok(0);
        }
        let per_slab = u64::from(self.bank_slab_banks()?);
        let slabs = if per_slab == 1 {
            // Bank 0 (`ZERO_SEED_BANK`) is unbacked and reads the pool's zeroed
            // `absent` granule, so only writable banks occupy backed slabs.
            banks.saturating_sub(1)
        } else {
            banks.max(1).div_ceil(per_slab)
        };
        self.recurrent_granule
            .unwrap_or(self.granule)
            .checked_mul(slabs)
            .ok_or_else(|| "bank slab fit charge overflows".into())
    }

    pub fn bank_bytes_at_count(&self, banks: u64) -> Result<u64, String> {
        let Some(layout) = self.bank_slab_layout()? else {
            return Ok(0);
        };
        self.bank_slab_bytes_at_count(banks)?
            .checked_add(layout.address_table_bytes)
            .ok_or_else(|| "bank slab fit charge overflows".into())
    }

    /// Address tables and the first history and bank slabs committed by
    /// `StateStore::new` for each present store.
    pub fn initial_committed_bytes(&self) -> Result<u64, String> {
        self.initial_slab_bytes()?
            .checked_add(self.table_bytes()?)
            .ok_or_else(|| "initial state charge overflows".into())
    }

    /// Each individual address-table allocation `StateStore::new` makes:
    /// the recurrent banks' table (if any) and every stored history domain's
    /// table. Callers claiming device memory must round each allocation
    /// independently (e.g. Metal's 16 KiB `mapped_buffer` granularity) rather
    /// than rounding only their sum.
    pub fn table_allocations(&self) -> Result<Vec<u64>, String> {
        let mut allocs = Vec::with_capacity(self.domains.len() + 1);
        if let Some(layout) = self.bank_slab_layout()? {
            if layout.address_table_bytes > 0 {
                allocs.push(layout.address_table_bytes);
            }
        }
        for domain in &self.domains {
            let bytes = domain.slab_layout()?.address_table_bytes;
            if bytes > 0 {
                allocs.push(bytes);
            }
        }
        Ok(allocs)
    }

    /// The address tables `StateStore::new` allocates: every stored
    /// domain's and the banks'. They lie outside the pool
    /// (`memory::ledger::CommittedKind::StateTables`).
    pub fn table_bytes(&self) -> Result<u64, String> {
        self.table_allocations()?.into_iter().try_fold(0u64, |total, bytes| {
            total
                .checked_add(bytes)
                .ok_or_else(|| "state table charge overflows".into())
        })
    }

    /// The first slabs `StateStore::new` backs, granules of the pool
    /// beside its tables: what the store holds of them
    /// (`magnitude_state::StateStore::committed_bytes`) and its state floor
    /// claims. The rest of the blocks holding them is the pool's own spare,
    /// which its entry holds (`memory::ledger::Ledger::pool_block`) and the
    /// plan charges once for every store sharing the pool
    /// ([`Self::slab_charge`]).
    pub fn initial_slab_bytes(&self) -> Result<u64, String> {
        self.startup_history_bytes()?
            .checked_add(self.startup_bank_bytes()?)
            .ok_or("initial state slab charge overflows")?
            .checked_sub(self.table_bytes()?)
            .ok_or_else(|| "state tables exceed the state's committed bytes".into())
    }

    /// What `slab_bytes` of the state history pool's granules cost: the whole
    /// blocks holding them ([`seismic::BlockSize::charge`]).
    pub fn slab_charge(&self, slab_bytes: u64) -> Result<u64, String> {
        self.block.charge(self.granule, slab_bytes.div_ceil(self.granule)).ok_or_else(|| "state slab charge overflows".into())
    }

    /// What `slab_bytes` of the state recurrent pool's granules cost: the whole
    /// blocks holding them (`0` when the store has no recurrent pool or
    /// `slab_bytes == 0`).
    pub fn recurrent_slab_charge(&self, slab_bytes: u64) -> Result<u64, String> {
        match (self.recurrent_granule, self.recurrent_block) {
            (Some(granule), Some(block)) if slab_bytes > 0 => block
                .charge(granule, slab_bytes.div_ceil(granule))
                .ok_or_else(|| "recurrent slab charge overflows".into()),
            _ => Ok(0),
        }
    }

    /// Largest single device allocation this state store makes: history pool
    /// block/granule, recurrent pool block/granule, zero seed, or any slab
    /// address table.
    pub fn largest_single_allocation(&self) -> Result<u64, String> {
        let mut largest = self
            .granule
            .max(self.block.bytes)
            .max(self.block.absent)
            .max(self.recurrent_granule.unwrap_or(0))
            .max(
                self.recurrent_block
                    .map_or(0, |block| block.bytes.max(block.absent)),
            )
            .max(self.zero_seed_bytes);
        for domain in &self.domains {
            largest = largest.max(domain.slab_layout()?.address_table_bytes);
        }
        if let Some(layout) = self.bank_slab_layout()? {
            largest = largest.max(layout.address_table_bytes);
        }
        Ok(largest)
    }

    /// Total absent-granule bytes committed when opening the state pool(s).
    pub fn absent_bytes(&self) -> u64 {
        self.block.absent + self.recurrent_block.map_or(0, |b| b.absent)
    }

    /// The planned store and its one binding right, its tables allocated
    /// through `charges`, its slabs granules of `pools`, whose granules match
    /// the plan's.
    pub fn allocate(&self, charges: &seismic::Charges, pools: impl Into<magnitude_state::StatePools>) -> Result<StoreBindings, String> {
        let pools = pools.into();
        if pools.history.granule() != self.granule {
            return Err(format!(
                "state planned in {}-byte history granules given a pool of {}-byte granules",
                self.granule,
                pools.history.granule()
            ));
        }
        if let Some(expected) = self.recurrent_granule {
            let actual = pools.recurrent.as_ref().map_or(pools.history.granule(), Pool::granule);
            if actual != expected {
                return Err(format!(
                    "state planned in {expected}-byte recurrent granules given a pool of {actual}-byte granules",
                ));
            }
        }
        let (store, bindings) = StateStore::new(
            charges,
            pools,
            self.context_rows,
            self.max_advance,
            self.history.clone(),
            self.recurrent_components.clone(),
            self.bank_capacity,
        )
        .map_err(|error| error.to_string())?;
        let trace = store
            .allocation_trace()
            .map_err(|error| error.to_string())?;
        if trace.context_capacity != self.context_rows
            || trace.history
                != self
                    .domains
                    .iter()
                    .map(HistoryStorePlan::trace)
                    .collect::<Vec<_>>()
            || trace.bank_capacity != self.bank_capacity
            || trace.recurrent_bank_bytes != self.recurrent_bank_bytes
            || trace.zero_seed_bytes != self.zero_seed_bytes
            || trace.recurrent_pool_bytes != self.recurrent_pool_bytes
            || store.committed_bytes() != self.initial_committed_bytes()?
        {
            return Err("state allocation differs from its resource-plan projection".into());
        }
        Ok(bindings)
    }
}

impl ResourceBytes {
    pub fn total(self) -> Result<u64, String> {
        [
            self.target_weights,
            self.head_weights,
            self.vision_weights,
            self.history,
            self.recurrent_banks,
            self.prepared_programs,
            self.scratch,
        ]
        .into_iter()
        .try_fold(0u64, |total, bytes| total.checked_add(bytes))
        .ok_or_else(|| "resource byte total overflow".into())
    }
}

/// Immutable allocation authority. Every physical constructor receives the
/// relevant projection of this value rather than recomputing capacity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourcePlan {
    domain_capacity_bytes: u64,
    capacity: StateCapacityPlan,
    target_state: StateStorePlan,
    head_state: Option<StateStorePlan>,
    retained_entry_bytes: u64,
    request_slot_bytes: u64,
    bytes: ResourceBytes,
    target_graph: SlotCharge,
    head_graph: Option<SlotCharge>,
    vision_graph: Option<SlotCharge>,
    state_graph: SlotCharge,
}

impl ResourcePlan {
    /// The device domain's capacity the plan was made for, as its summary reports it.
    pub fn domain_capacity_bytes(&self) -> u64 {
        self.domain_capacity_bytes
    }
    pub fn capacity(&self) -> StateCapacityPlan {
        self.capacity
    }
    pub fn target_state(&self) -> &StateStorePlan {
        &self.target_state
    }
    pub fn head_state(&self) -> Option<&StateStorePlan> {
        self.head_state.as_ref()
    }
    /// Every individual address-table allocation across target and optional
    /// head state stores.
    pub fn table_allocations(&self) -> Result<Vec<u64>, String> {
        enumerate_table_allocations(&self.target_state, self.head_state.as_ref())
    }
    /// Physical device bytes required to claim all target + optional head
    /// state address tables on `device` (pricing each allocation independently).
    pub fn table_claim_bytes_for_device(&self, device: &seismic::Device) -> Result<u64, String> {
        price_table_allocations(device.info(), &self.table_allocations()?, |bytes| {
            device.backing_bytes_for_allocation(bytes)
        })
    }
    pub fn retained_entry_bytes(&self) -> u64 {
        self.retained_entry_bytes
    }
    /// The load's opening request-slot reservation (`CommittedKind::RequestSlot`),
    /// held from startup beside the resident weights and bank floor.
    pub fn request_slot_bytes(&self) -> u64 {
        self.request_slot_bytes
    }
    pub fn bytes(&self) -> ResourceBytes {
        self.bytes
    }

    /// Every family's charge.
    fn graph_charges(&self) -> Vec<&SlotCharge> {
        [
            Some(&self.target_graph),
            self.head_graph.as_ref(),
            self.vision_graph.as_ref(),
            Some(&self.state_graph),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// Largest individual backing of any program or state store.
    pub fn largest_single_allocation(&self) -> Result<u64, String> {
        let mut largest = 0u64;
        for charge in self.graph_charges() {
            largest = largest.max(charge.largest_slot_allocation());
        }
        largest = largest.max(self.target_state.largest_single_allocation()?);
        if let Some(head_state) = &self.head_state {
            largest = largest.max(head_state.largest_single_allocation()?);
        }
        Ok(largest)
    }

    /// Storage by physical contract, including host-readable outputs.
    pub fn scratch_demand(&self) -> Result<crate::memory::ClaimDemand, String> {
        startup_demand(self.graph_charges())
    }

    /// Startup recorded-graph demand on a device of `graph_cost`: the device
    /// and upload storage that `ExecutorDomain::new` and initial warm-up
    /// launches record for the startup activations' graphs, matching
    /// `AssessmentMemoryBounds::recorded_graph_bytes`.
    pub fn recorded_graph_demand(
        &self,
        graph_cost: seismic::GraphCost,
    ) -> Result<crate::memory::ClaimDemand, String> {
        let census = startup_graphs(&self.graph_charges())?;
        graph_demand(graph_cost, seismic::GraphCensus::default(), census)
    }

    /// The plan, its pooled charge checked against Seismic's footprints. Whether the load fits
    /// is decided once, by assessment before the load, and each allocation is then admitted before
    /// it is made (the engine's startup admissions), whose refusal is the typed memory shortage: the plan
    /// decides neither.
    pub(super) fn validate(self) -> Result<Self, String> {
        if self.bytes.scratch != graph_scratch_bytes(&self.graph_charges())?
            || self.scratch_demand()?.checked_bytes() != Some(self.bytes.scratch)
        {
            return Err(
                "resource plan pooled byte charge differs from admitted Seismic footprints".into(),
            );
        }
        Ok(self)
    }

    pub fn target_graph(&self) -> &SlotCharge {
        &self.target_graph
    }
    pub fn head_graph(&self) -> Option<&SlotCharge> {
        self.head_graph.as_ref()
    }
    pub fn vision_graph(&self) -> Option<&SlotCharge> {
        self.vision_graph.as_ref()
    }
    pub fn state_graph(&self) -> &SlotCharge {
        &self.state_graph
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn with_vision_weights_for_test(state: StateResourcePlan, vision_weights: u64) -> Self {
        let empty_graph = SlotCharge { activations: 1, output_slots: 1, ..Default::default() };
        Self {
            domain_capacity_bytes: state.capacity_bytes.domain_bytes,
            capacity: state.capacity,
            target_state: state.target_state,
            head_state: state.head_state,
            retained_entry_bytes: state.retained_entry_bytes,
            request_slot_bytes: state.request_slot_bytes,
            bytes: ResourceBytes {
                target_weights: 1,
                head_weights: 0,
                vision_weights,
                history: state.history_bytes,
                recurrent_banks: state.recurrent_banks_bytes,
                prepared_programs: 0,
                scratch: 0,
            },
            target_graph: empty_graph.clone(),
            head_graph: None,
            vision_graph: None,
            state_graph: empty_graph,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test_arena(state: StateResourcePlan, arena_bytes: u64) -> Self {
        let mut plan = Self::with_vision_weights_for_test(state, 0);
        plan.target_graph = SlotCharge::serial(
            crate::ProgramStorage { workspace: arena_bytes, ..Default::default() },
            Default::default(),
            GraphSlots { activations: 1, output: 0 },
        ).unwrap();
        plan.bytes.scratch = arena_bytes;
        plan
    }

    pub fn allocate_target_state(&self, charges: &seismic::Charges, pools: impl Into<magnitude_state::StatePools>) -> Result<StoreBindings, String> {
        self.target_state.allocate(charges, pools)
    }
}

pub struct ResourcePlanner;

/// State shape and retention capacity are known before Seismic constructs
/// graph ports. Graph scratch is admitted only after Seismic seals its checked
/// stage topology and reports the exact storage footprint.
#[derive(Clone, Debug, PartialEq)]
pub struct StateResourcePlan {
    definition: ModelDefinition,
    load: ModelLoadPlan,
    limits: ResourceLimits,
    capacity_bytes: ResourceCapacity,
    capacity: StateCapacityPlan,
    target_state: StateStorePlan,
    head_state: Option<StateStorePlan>,
    retained_entry_bytes: u64,
    request_slot_bytes: u64,
    history_bytes: u64,
    recurrent_banks_bytes: u64,
}

impl StateResourcePlan {
    pub(crate) fn target_graph_capture(&self, rows: usize) -> bool {
        self.load.target_graph_capture(rows, self.limits)
    }

    /// A rank's declared decoder slots, with its own readout geometry.
    /// The live allocator can elide intermediates once regions are fused.
    pub(crate) fn rank_workspace(
        &self,
        decoder: &magnitude_family_contracts::Decoder,
        target: &super::TargetProgramPlan,
        device: &seismic::Device,
    ) -> Result<crate::memory::ClaimDemand, String> {
        decoder_charge(decoder, &self.load, target, self, self.limits, Some(device))?
            .rank_demand(device.info().limits().max_allocation.bytes())
    }

    /// Peak `(activation, output, largest_allocation)` storage for each sealed
    /// row count up to `self.limits.max_launch_rows` at `max_segments` across
    /// every admitted [`crate::Demand`], backed by
    /// [`crate::programs::decoder::bind::target_plan_storage`].
    pub(crate) fn decoder_row_storage_projection(
        &self,
        decoder: &magnitude_family_contracts::Decoder,
        plan: &super::TargetProgramPlan,
        streamed_embedding: bool,
        device: Option<&seismic::Device>,
    ) -> Result<
        std::collections::BTreeMap<
            usize,
            (crate::memory::ClaimDemand, crate::memory::ClaimDemand, u64),
        >,
        String,
    > {
        decoder_row_storage_projection(
            decoder,
            plan,
            self,
            self.limits,
            streamed_embedding,
            device,
        )
    }

    pub fn limits(&self) -> ResourceLimits {
        self.limits
    }

    /// Largest single device allocation across target and optional head state stores.
    pub fn largest_single_allocation(&self) -> Result<u64, String> {
        let target = self.target_state.largest_single_allocation()?;
        let head = self
            .head_state
            .as_ref()
            .map(StateStorePlan::largest_single_allocation)
            .transpose()?
            .unwrap_or(0);
        Ok(target.max(head))
    }

    pub fn capacity(&self) -> StateCapacityPlan {
        self.capacity
    }

    /// The state slabs and address tables a load commits at startup, before
    /// any request: the pool blocks holding at least the opening request-slot
    /// reservation (`max(initial_slab_bytes, request_slot_bytes)`) plus the
    /// fixed address tables.
    pub fn startup_state_bytes(&self) -> Result<u64, String> {
        startup_state_bytes(self.history_bytes, self.recurrent_banks_bytes)
    }

    /// Every individual address-table allocation across target and optional
    /// head state stores.
    pub fn table_allocations(&self) -> Result<Vec<u64>, String> {
        enumerate_table_allocations(&self.target_state, self.head_state.as_ref())
    }

    /// Physical device bytes required to claim all target + optional head
    /// state address tables, pricing each individual allocation independently
    /// with `backing_bytes` (e.g. Metal's 16 KiB `mapped_buffer` granularity)
    /// and checking against `device_claim_bytes_for_allocations`.
    pub fn table_claim_bytes_for(
        &self,
        executor: &seismic::Executor,
        backing_bytes: impl Fn(u64) -> u64,
    ) -> Result<u64, String> {
        price_table_allocations(executor, &self.table_allocations()?, backing_bytes)
    }

    /// Physical device bytes required to claim all target + optional head
    /// state address tables on `device`.
    pub fn table_claim_bytes_for_device(&self, device: &seismic::Device) -> Result<u64, String> {
        self.table_claim_bytes_for(device.info(), |bytes| {
            device.backing_bytes_for_allocation(bytes)
        })
    }

    /// Startup state bytes with logical address tables replaced by their
    /// device-priced per-allocation claim exactly once (delta over
    /// [`Self::startup_state_bytes`] is strictly the per-table rounding
    /// overhead, never double-counting tables).
    pub fn startup_state_bytes_for(
        &self,
        executor: &seismic::Executor,
        backing_bytes: impl Fn(u64) -> u64,
    ) -> Result<u64, String> {
        startup_state_bytes_with_priced_tables(
            self.startup_state_bytes()?,
            executor,
            &self.table_allocations()?,
            backing_bytes,
        )
    }

    /// Startup state bytes priced for `device` (see [`Self::startup_state_bytes_for`]).
    pub fn startup_state_bytes_for_device(&self, device: &seismic::Device) -> Result<u64, String> {
        self.startup_state_bytes_for(device.info(), |bytes| {
            device.backing_bytes_for_allocation(bytes)
        })
    }

    /// The load's opening request-slot reservation (`CommittedKind::RequestSlot`),
    /// held from startup beside the resident weights and bank floor.
    pub fn request_slot_bytes(&self) -> u64 {
        self.request_slot_bytes
    }

    /// The bytes of a load's request slot (`CommittedKind::RequestSlot`):
    /// one request's opening reservation, of a request about to write its first
    /// row (`RequestRows::opening(1)`), by the page rule its reservations are
    /// sized by (`LoadShape::state_bytes`); at least the state stores' first
    /// slabs, rounded up to whole pool blocks (`slab_charge` /
    /// `recurrent_slab_charge`) so startup claims reserve the exact physical
    /// blocks `back_reservation` allocates during warm-up and first open.
    pub fn request_slot_bytes_for(
        target_state: &StateStorePlan,
        head_state: Option<&StateStorePlan>,
        limits: ResourceLimits,
        method: PlannedMethod,
    ) -> Result<u64, String> {
        let initial_history = head_state
            .map_or(Ok(0), StateStorePlan::startup_history_slab_bytes)
            .and_then(|head| {
                target_state
                    .startup_history_slab_bytes()?
                    .checked_add(head)
                    .ok_or_else(|| "initial history slab charge overflows".to_owned())
            })?;
        let initial_banks = target_state.startup_bank_slab_bytes()?;
        let opening_rows = crate::memory::ledger::RequestRows::from_plan_parts(
            target_state.context_rows,
            limits.max_launch_rows,
            method,
        )
        .opening(1);
        let opening_history = crate::memory::ledger::LoadShape::of_states(target_state, head_state)
            .history_state_bytes(opening_rows);
        let history_slabs = opening_history.max(initial_history);
        if target_state.recurrent_granule.is_some() {
            target_state
                .slab_charge(history_slabs)?
                .checked_add(target_state.recurrent_slab_charge(initial_banks)?)
                .ok_or_else(|| "request slot byte charge overflows".to_owned())
        } else {
            history_slabs
                .checked_add(initial_banks)
                .ok_or_else(|| "request slot byte charge overflows".to_owned())
                .and_then(|slabs| target_state.slab_charge(slabs))
        }
    }

    pub fn target_state(&self) -> &StateStorePlan {
        &self.target_state
    }

    pub fn head_state(&self) -> Option<&StateStorePlan> {
        self.head_state.as_ref()
    }

    /// Unsharded rank-0 workload state bytes owned by `head_state` (speculative
    /// drafter KV/state), returning `0` when no head state store exists.
    pub fn head_workload_state_bytes(&self) -> Result<u64, String> {
        let Some(head) = self.head_state.as_ref() else {
            return Ok(0);
        };
        let fit_depth = self.definition.decoder.context_limit;
        let conversations = self.limits.conversations.get() as u64;
        let slabs = crate::memory::ledger::StoreShape::of(head)
            .history_state_bytes(conversations, fit_depth)
            .map_err(|error| error.to_string())?;
        let tables = head.table_bytes()?;
        let bytes = head
            .slab_charge(slabs)?
            .checked_add(tables)
            .ok_or_else(|| "head workload state bytes overflow".to_owned())?;
        Ok(bytes.min(self.capacity.workload_state_bytes))
    }

    /// Clamp `target_state.bank_capacity` element-wise down to `min_capacity`
    /// and invalidate cached slab layout derived under a larger capacity so
    /// heterogeneous/asymmetric sharded ranks construct `MeshStateStore` with
    /// matching `BankCapacity`.
    pub fn clamp_bank_capacity(&mut self, min_capacity: BankCapacity) -> Result<(), String> {
        let current = self.target_state.bank_capacity;
        let clamped = BankCapacity {
            active: current.active.min(min_capacity.active),
            in_flight: current.in_flight.min(min_capacity.in_flight),
            retained: current.retained.min(min_capacity.retained),
        }
        .validated()
        .map_err(|error| format!("invalid clamped BankCapacity: {error}"))?;
        if clamped != current {
            self.target_state.bank_capacity = clamped;
            self.target_state.cached_bank_slab = BankSlabCache::default();
            let bank_count = clamped.storage_total().map_err(|error| error.to_string())?;
            self.target_state.recurrent_pool_bytes = self
                .target_state
                .recurrent_bank_bytes
                .checked_mul(
                    u64::try_from(bank_count).map_err(|_| "bank capacity exceeds u64".to_owned())?,
                )
                .ok_or_else(|| "recurrent bank allocation byte count overflow".to_owned())?;
            self.recurrent_banks_bytes = self.target_state.startup_bank_slab_bytes()?;
            self.capacity.live_requests = clamped.active;
        }
        Ok(())
    }

    /// Clamp every stored history domain's reserved `logical_rows` (`domains[d].rows`)
    /// down to `min_domain_rows[d]` so heterogeneous/asymmetric sharded ranks
    /// construct `MeshStateStore` with matching per-domain logical capacity.
    ///
    /// Preserves every `HistoryDomainLayout::Shared` entry at `0` logical rows
    /// and verifies each clamped stored domain remains at least its row limit
    /// and aligned to whole pages (`page_rows`).
    pub fn clamp_history_rows(&mut self, min_domain_rows: &[usize]) -> Result<(), String> {
        if min_domain_rows.len() != self.target_state.domains.len() {
            return Err(format!(
                "clamped history domain count {} disagrees with plan's {} stored domains",
                min_domain_rows.len(),
                self.target_state.domains.len(),
            ));
        }
        let context = self.target_state.context_rows;
        let max_advance = self.target_state.max_advance;
        let mut domain_index = 0usize;
        for plan in &mut self.target_state.history {
            if matches!(plan.layout, HistoryDomainLayout::Shared { .. }) {
                continue;
            }
            let domain = &mut self.target_state.domains[domain_index];
            let clamped = domain.rows.min(min_domain_rows[domain_index]);
            let row_limit = domain
                .kind
                .row_limit(context, max_advance)
                .map_err(|error| error.to_string())?;
            let page_rows = domain.page_rows as usize;
            if clamped < row_limit || page_rows == 0 || !clamped.is_multiple_of(page_rows) {
                return Err(format!(
                    "invalid clamped history rows {clamped} for domain {domain_index} \
                     (row_limit={row_limit}, page_rows={page_rows})",
                ));
            }
            if clamped != domain.rows {
                plan.logical_rows = clamped;
                domain.rows = clamped;
                if matches!(domain.kind, HistoryDomainKind::Token) {
                    self.capacity.history_rows = self.capacity.history_rows.min(clamped);
                }
            }
            domain_index += 1;
        }
        if domain_index != self.target_state.domains.len() {
            return Err(format!(
                "stored history domain count mismatch: walked {domain_index}, expected {}",
                self.target_state.domains.len(),
            ));
        }
        Ok(())
    }

    /// Consume this plan into its context-invariant layout parts for sizing
    /// state at other context limits via [`ResourcePlanner::state_bytes_from_layout`].
    pub(crate) fn into_layout_parts(
        self,
    ) -> (
        Vec<HistoryDomainLayout>,
        Vec<ComponentSpec>,
        Vec<HistoryDomainLayout>,
        ResourceLimits,
        ResourceCapacity,
        Option<(u64, u32)>,
    ) {
        let seeded_banks = self
            .target_state
            .cached_bank_slab
            .banks
            .get()
            .and_then(|res| res.as_ref().ok().copied())
            .map(|banks| (self.target_state.recurrent_granule.unwrap_or(self.target_state.granule), banks));
        let target_history = self
            .target_state
            .history
            .into_iter()
            .map(|plan| plan.layout)
            .collect();
        let head_history = self
            .head_state
            .map(|state| state.history.into_iter().map(|plan| plan.layout).collect())
            .unwrap_or_default();
        (
            target_history,
            self.target_state.recurrent_components,
            head_history,
            self.limits,
            self.capacity_bytes,
            seeded_banks,
        )
    }
}

fn startup_state_bytes(history_bytes: u64, recurrent_banks_bytes: u64) -> Result<u64, String> {
    history_bytes
        .checked_add(recurrent_banks_bytes)
        .ok_or_else(|| "startup state bytes overflow".into())
}

struct PlannedState {
    capacity: StateCapacityPlan,
    target_state: StateStorePlan,
    head_state: Option<StateStorePlan>,
    retained_entry_bytes: u64,
    request_slot_bytes: u64,
    history_bytes: u64,
    recurrent_banks_bytes: u64,
}

fn validate_state_inputs(limits: ResourceLimits, capacity_bytes: ResourceCapacity) -> Result<(), String> {
    if limits.max_launch_slots == 0
        || limits.max_launch_slots > limits.max_launch_rows
        || limits.max_launch_rows == 0
        || limits.max_selected_rows == 0
        || limits.max_selected_rows > limits.max_launch_rows
        || limits.max_drafting_slots == 0
        || limits.max_drafting_slots > limits.max_launch_slots
        || limits.exported_logits_rows > limits.max_launch_rows
        || limits.max_images_per_request == 0
    {
        return Err("resource limits must be positive".into());
    }
    if limits.max_images_per_request > magnitude_artifacts::MAX_IMAGES_PER_REQUEST {
        return Err("planned image limit exceeds preprocessing capacity".into());
    }
    if capacity_bytes.domain_bytes == 0 {
        return Err("device domain has zero capacity".into());
    }
    Ok(())
}

impl ResourcePlanner {
    fn plan_state(
        definition: &ModelDefinition,
        context_limit: u64,
        load: &ModelLoadPlan,
        method: PlannedMethod,
        codec: KvCodec,
        limits: ResourceLimits,
        capacity_bytes: ResourceCapacity,
    ) -> Result<PlannedState, String> {
        validate_state_inputs(limits, capacity_bytes)?;
        let layout = state_layout(definition, load, method, codec)?;
        Self::plan_state_from_layout(
            layout.target_history,
            layout.target_recurrent,
            layout.head_history,
            context_limit,
            method,
            limits,
            capacity_bytes,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_state_from_layout(
        target_history: Vec<HistoryDomainLayout>,
        target_recurrent: Vec<ComponentSpec>,
        head_history: Vec<HistoryDomainLayout>,
        context_limit: u64,
        method: PlannedMethod,
        limits: ResourceLimits,
        capacity_bytes: ResourceCapacity,
        seeded_banks: Option<(u64, u32)>,
    ) -> Result<PlannedState, String> {
        validate_state_inputs(limits, capacity_bytes)?;
        let history_domains = || target_history.iter().chain(&head_history);
        let checkpoint_history_row_bytes = history_row_bytes(&target_history)?
            .checked_add(history_row_bytes(&head_history)?)
            .ok_or("history row byte count overflow")?;
        let recurrent_bank_bytes = recurrent_bank_bytes(&target_recurrent)?;
        let context = state_context(context_limit)?;
        let max_advance = limits.max_launch_rows;
        let granule = history_granule_parts(&target_history, &head_history, context, max_advance)?;
        // The state history pool's block, by the rule a load opens it by
        // (`memory::ledger::DeviceLedgers::open_state_pools_at`).
        let block = seismic::block_bytes(seismic::BlockSizing { granule, allocations: capacity_bytes.allocations })
            .map_err(|error| format!("the state pool's blocks: {error:?}"))?;
        let has_history = !target_history.is_empty() || !head_history.is_empty();
        // Only open a separate recurrent pool when one recurrent bank exceeds
        // the history pool's granule (or there is no history pool). When tiny
        // recurrent components (e.g. n-gram conv windows) already fit inside
        // the history granule, sharing the history pool packs many banks per
        // slab and avoids a separate absent granule and an oversized address
        // table.
        let recurrent_granule = recurrent_granule_parts(&target_recurrent)?
            .filter(|&recurrent| !has_history || recurrent > granule);
        let recurrent_block = recurrent_granule
            .map(|granule| {
                seismic::block_bytes(seismic::BlockSizing { granule, allocations: capacity_bytes.allocations })
                    .map_err(|error| format!("the state recurrent pool's blocks: {error:?}"))
            })
            .transpose()?;
        // A checkpoint's window rows: `n` per Window(n) domain.
        let checkpoint_window_bytes = history_domains()
            .filter(|domain| matches!(domain.kind(), HistoryDomainKind::Window { .. }))
            .try_fold(0u64, |total, domain| {
                let rows = domain
                    .kind()
                    .checkpoint_rows(context)
                    .map_err(|error| error.to_string())?;
                domain
                    .row_bytes()
                    .map_err(|error| error.to_string())?
                    .checked_mul(rows as u64)
                    .and_then(|bytes| total.checked_add(bytes))
                    .ok_or_else(|| String::from("window checkpoint byte count overflow"))
            })?;
        // Generation methods keep their carried feature rows on the host, so
        // a retained entry charges only numerical state. Entries on one path
        // share their history rows, so an entry's marginal state is its recurrent
        // bank; without recurrent state it is a full context of history.
        let retained_entry_bytes = if recurrent_bank_bytes != 0 {
            recurrent_bank_bytes
        } else {
            checkpoint_history_row_bytes
                .checked_mul(context_limit)
                .and_then(|bytes| bytes.checked_add(checkpoint_window_bytes))
                .ok_or("checkpoint state byte count overflow")?
        };
        // One row in every stored domain.
        let request_row_bytes = history_domains().try_fold(0u64, |total, domain| {
            total
                .checked_add(domain.row_bytes().map_err(|error| error.to_string())?)
                .ok_or_else(|| String::from("history row byte count overflow"))
        })?;
        // Reservations are index bounds sealed into graphs, not memory: every
        // bank and history row is committed on demand under a heap claim. A
        // live request holds its accepted bank and, in flight, a successor
        // (two with lookahead); a branch checkpoint or retention entry holds
        // one more. Retention is bounded by what the domain could back:
        // - With recurrent state, each retained entry holds one recurrent bank.
        // - Without recurrent state (pure attention), entries share KV rows on
        //   the same path and only hold the rows up to their position (bounded
        //   at runtime by `workload_state_bytes` and `CacheKind::Prefix`
        //   eviction), so dividing by `full_context_kv` would truncate to 0
        //   when admitted under tight live RAM and silently disable prefix
        //   caching. One new terminal row plus its window is the minimum
        //   physical state of an additional checkpoint. Reserve indices
        //   for at least `CONVERSATION_CHECKPOINTS`.
        let retention_entries = if retained_entry_bytes == 0 {
            0
        } else if recurrent_bank_bytes != 0 {
            // Every distinct retained entry owns its recurrent bank, its
            // checkpoint window rows, and (when the model stores history) at
            // least one unique terminal history row in the prefix trie.
            let min_entry_bytes = recurrent_bank_bytes
                .checked_add(checkpoint_history_row_bytes)
                .and_then(|bytes| bytes.checked_add(checkpoint_window_bytes))
                .ok_or("minimum retained entry byte count overflow")?
                .max(1);
            usize::try_from(capacity_bytes.domain_bytes / min_entry_bytes)
                .unwrap_or(usize::MAX)
                .max(1)
        } else {
            let min_prefix_bytes = checkpoint_history_row_bytes
                .checked_add(checkpoint_window_bytes)
                .ok_or("minimum prefix state byte count overflow")?
                .max(1);
            usize::try_from(capacity_bytes.domain_bytes / min_prefix_bytes)
                .unwrap_or(usize::MAX)
                .max(assessment::CONVERSATION_CHECKPOINTS)
        };
        let history_bound =
            usize::try_from(capacity_bytes.domain_bytes / checkpoint_history_row_bytes.max(1))
                .unwrap_or(usize::MAX);
        // A request needs at least one history row and one recurrent bank.
        // This is an address-space ceiling from physical bytes, never an
        // admission policy; each actual row and bank is claimed on demand.
        let minimum_request_bytes = request_row_bytes
            .checked_add(recurrent_bank_bytes)
            .ok_or("minimum request byte count overflow")?
            .max(1);
        let possible_requests =
            usize::try_from(capacity_bytes.domain_bytes / minimum_request_bytes)
                .unwrap_or(usize::MAX)
                .max(1);
        let bank_capacity = BankCapacity {
            active: possible_requests,
            in_flight: possible_requests
                .checked_mul(limits.target_successor_banks())
                .ok_or("in-flight bank count overflow")?,
            retained: possible_requests
                .checked_add(retention_entries)
                .ok_or("retained numerical capacity overflow")?,
        };
        // The history reservation (graphs are sealed over it): as many rows
        // as the device's stable domain capacity could ever back, and at
        // least one context. A context whose history the domain cannot back
        // is not refused here: whether the model fits is the assessment's
        // verdict at its fit depth, and each row is claimed on demand.
        let history_rows = history_bound.max(context);
        let bank_count = bank_capacity
            .storage_total()
            .map_err(|error| error.to_string())?;
        let recurrent_pool_bytes = recurrent_bank_bytes
            .checked_mul(u64::try_from(bank_count).map_err(|_| "bank capacity exceeds u64")?)
            .ok_or("recurrent bank allocation byte count overflow")?;
        let rows = HistoryRows {
            context,
            max_advance,
            token: history_rows,
            domain_bytes: capacity_bytes.domain_bytes,
        };
        let target_state = state_store_plan(
            rows,
            target_history,
            target_recurrent,
            bank_capacity,
            granule,
            block,
            recurrent_granule,
            recurrent_block,
        )?;
        if let Some((seeded_granule, banks)) = seeded_banks {
            if recurrent_granule.unwrap_or(granule) == seeded_granule {
                let _ = target_state.cached_bank_slab.banks.set(Ok(banks));
            }
        }
        let head_state = (!head_history.is_empty())
            .then(|| state_store_plan(rows, head_history, Vec::new(), bank_capacity, granule, block, None, None))
            .transpose()?;
        let planned_recurrent = target_state
            .recurrent_pool_bytes
            .checked_add(
                head_state
                    .as_ref()
                    .map_or(0, |state| state.recurrent_pool_bytes),
            )
            .ok_or("recurrent allocation byte count overflow")?;
        if planned_recurrent != recurrent_pool_bytes {
            return Err("state projections disagree on recurrent allocation bytes".into());
        }
        // Seismic's fixed address tables and first history and bank slabs are
        // committed at store construction. Further slabs use heap claims.
        let planned_recurrent = target_state
            .startup_bank_bytes()?
            .checked_add(
                head_state
                    .as_ref()
                    .map(|state| state.startup_bank_bytes())
                    .transpose()?
                    .unwrap_or(0),
            )
            .ok_or("startup bank slab charge overflows")?;
        // What the stores' construction commits: their tables, the state
        // pool(s)' absent granule(s), and the whole blocks of the history and
        // recurrent pools holding at least the opening request-slot
        // reservation, of which the history's share is the rest beside the
        // banks'.
        let stores = || std::iter::once(&target_state).chain(head_state.as_ref());
        let tables = stores().try_fold(0u64, |total, store| total.checked_add(store.table_bytes()?).ok_or_else(|| String::from("startup table charge overflows")))?;
        let request_slot_bytes = StateResourcePlan::request_slot_bytes_for(
            &target_state,
            head_state.as_ref(),
            limits,
            method,
        )?;
        let history = request_slot_bytes
            .checked_add(tables)
            .and_then(|committed| committed.checked_add(target_state.absent_bytes()))
            .and_then(|committed| committed.checked_sub(planned_recurrent))
            .ok_or("startup history slab charge overflows")?;
        // What the standard workload charges of the stores, exactly as
        // assessment does: retained prefixes are held only within it.
        // The page rule's slabs of `conversations` histories at the fit depth
        // (`magnitude_state::state_bytes`, the one state-size estimator), plus
        // the recurrent bank slabs in their own pool, plus each stored domain's
        // address table and the state pool(s)' absent granule(s).
        let fit_depth = context_limit;
        let conversations = limits.conversations.get() as u64;
        let mut workload_history_slabs = 0u64;
        for store in std::iter::once(&target_state).chain(head_state.as_ref()) {
            let slabs = crate::memory::ledger::StoreShape::of(store)
                .history_state_bytes(conversations, fit_depth)
                .map_err(|error| error.to_string())?;
            workload_history_slabs = workload_history_slabs.checked_add(slabs).ok_or("state fit charge overflows")?;
        }
        let bank_slabs = target_state.bank_slab_bytes_at_count(assessment::conversation_banks(limits)?)?;
        let workload_slabs = if target_state.recurrent_granule.is_some() {
            target_state
                .slab_charge(workload_history_slabs)?
                .checked_add(target_state.recurrent_slab_charge(bank_slabs)?)
                .ok_or("state fit charge overflows")?
        } else {
            target_state.slab_charge(
                workload_history_slabs
                    .checked_add(bank_slabs)
                    .ok_or("state fit charge overflows")?,
            )?
        };
        let workload_state_bytes = workload_slabs
            .checked_add(tables)
            .and_then(|committed| committed.checked_add(target_state.absent_bytes()))
            .ok_or("state fit charge overflows")?;
        let capacity = StateCapacityPlan {
            live_requests: possible_requests,
            checkpoints: possible_requests,
            retention_entries,
            history_rows,
            workload_state_bytes,
        };
        Ok(PlannedState {
            capacity,
            target_state,
            head_state,
            retained_entry_bytes,
            request_slot_bytes,
            history_bytes: history,
            recurrent_banks_bytes: planned_recurrent,
        })
    }

    pub fn state_plan(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        method: PlannedMethod,
        codec: KvCodec,
        limits: ResourceLimits,
        capacity_bytes: ResourceCapacity,
    ) -> Result<StateResourcePlan, String> {
        let planned = Self::plan_state(
            definition,
            definition.decoder.context_limit,
            load,
            method,
            codec,
            limits,
            capacity_bytes,
        )?;
        Ok(StateResourcePlan {
            definition: definition.clone(),
            load: load.clone(),
            limits,
            capacity_bytes,
            capacity: planned.capacity,
            target_state: planned.target_state,
            head_state: planned.head_state,
            retained_entry_bytes: planned.retained_entry_bytes,
            request_slot_bytes: planned.request_slot_bytes,
            history_bytes: planned.history_bytes,
            recurrent_banks_bytes: planned.recurrent_banks_bytes,
        })
    }

    /// `(workload_state_bytes, startup_state_bytes)` for `definition` planned
    /// as `load`, `method`, `codec`, `limits`, and `capacity_bytes`, without
    /// cloning `definition` or `load`.
    pub fn state_bytes(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        method: PlannedMethod,
        codec: KvCodec,
        limits: ResourceLimits,
        capacity_bytes: ResourceCapacity,
    ) -> Result<(u64, u64), String> {
        Self::state_bytes_at_context(
            definition,
            definition.decoder.context_limit,
            load,
            method,
            codec,
            limits,
            capacity_bytes,
        )
    }

    /// [`Self::state_bytes`] evaluated at `context_limit` without mutating or
    /// cloning `definition`.
    pub fn state_bytes_at_context(
        definition: &ModelDefinition,
        context_limit: u64,
        load: &ModelLoadPlan,
        method: PlannedMethod,
        codec: KvCodec,
        limits: ResourceLimits,
        capacity_bytes: ResourceCapacity,
    ) -> Result<(u64, u64), String> {
        let planned = Self::plan_state(
            definition,
            context_limit,
            load,
            method,
            codec,
            limits,
            capacity_bytes,
        )?;
        Ok((
            planned.capacity.workload_state_bytes,
            startup_state_bytes(planned.history_bytes, planned.recurrent_banks_bytes)?,
        ))
    }

    /// `((workload_state_bytes, startup_state_bytes), largest_single_allocation)`
    /// for pre-derived state layouts at `context_limit`, avoiding
    /// `ModelDefinition` cloning and `ModelStateLayout::derive`.
    pub(crate) fn state_bytes_and_largest_allocation_from_layout(
        target_history: &[HistoryDomainLayout],
        target_recurrent: &[ComponentSpec],
        head_history: &[HistoryDomainLayout],
        context_limit: u64,
        method: PlannedMethod,
        limits: ResourceLimits,
        capacity_bytes: ResourceCapacity,
        seeded_banks: Option<(u64, u32)>,
    ) -> Result<((u64, u64), u64), String> {
        let planned = Self::plan_state_from_layout(
            target_history.to_vec(),
            target_recurrent.to_vec(),
            head_history.to_vec(),
            context_limit,
            method,
            limits,
            capacity_bytes,
            seeded_banks,
        )?;
        let target_largest = planned.target_state.largest_single_allocation()?;
        let head_largest = match &planned.head_state {
            Some(head) => head.largest_single_allocation()?,
            None => 0,
        };
        Ok((
            (
                planned.capacity.workload_state_bytes,
                startup_state_bytes(planned.history_bytes, planned.recurrent_banks_bytes)?,
            ),
            target_largest.max(head_largest),
        ))
    }

    /// `(workload_state_bytes, startup_state_bytes)` for pre-derived state
    /// layouts at `context_limit`, avoiding `ModelDefinition` cloning and
    /// `ModelStateLayout::derive`.
    pub(crate) fn state_bytes_from_layout(
        target_history: &[HistoryDomainLayout],
        target_recurrent: &[ComponentSpec],
        head_history: &[HistoryDomainLayout],
        context_limit: u64,
        method: PlannedMethod,
        limits: ResourceLimits,
        capacity_bytes: ResourceCapacity,
        seeded_banks: Option<(u64, u32)>,
    ) -> Result<(u64, u64), String> {
        let (bytes, _) = Self::state_bytes_and_largest_allocation_from_layout(
            target_history,
            target_recurrent,
            head_history,
            context_limit,
            method,
            limits,
            capacity_bytes,
            seeded_banks,
        )?;
        Ok(bytes)
    }

    /// Incremental device pool-block bytes demanded by a single sequence
    /// running a prompt chain of `places` launches in `Window` history domains
    /// beyond what `state_bytes` prices for a 1-launch advance.
    ///
    /// Uses the same `history_granule_parts`, `seismic::block_bytes`, and
    /// [`magnitude_state::chained_window_state_bytes`] rules as
    /// [`Self::plan_state_from_layout`]. Returns `0` for `places <= 1` or
    /// layouts without `Window` history domains.
    pub(crate) fn chained_window_state_bytes_from_layout(
        target_history: &[HistoryDomainLayout],
        head_history: &[HistoryDomainLayout],
        context_limit: u64,
        limits: ResourceLimits,
        capacity_bytes: ResourceCapacity,
        places: usize,
    ) -> Result<u64, String> {
        if places <= 1 {
            return Ok(0);
        }
        let has_window = target_history
            .iter()
            .chain(head_history)
            .any(|domain| matches!(domain.kind(), HistoryDomainKind::Window { .. }));
        if !has_window {
            return Ok(0);
        }
        validate_state_inputs(limits, capacity_bytes)?;
        let context = state_context(context_limit)?;
        let max_advance = limits.max_launch_rows;
        let granule = history_granule_parts(target_history, head_history, context, max_advance)?;
        let target_extra = magnitude_state::chained_window_state_bytes(
            target_history,
            context,
            max_advance,
            granule,
            places,
        )
        .map_err(|error| error.to_string())?;
        let head_extra = magnitude_state::chained_window_state_bytes(
            head_history,
            context,
            max_advance,
            granule,
            places,
        )
        .map_err(|error| error.to_string())?;
        let extra_slabs = target_extra
            .checked_add(head_extra)
            .ok_or_else(|| "chained window state bytes overflow".to_owned())?;
        if extra_slabs == 0 {
            return Ok(0);
        }
        let block = seismic::block_bytes(seismic::BlockSizing {
            granule,
            allocations: capacity_bytes.allocations,
        })
        .map_err(|error| format!("the state pool's blocks: {error:?}"))?;
        block
            .charge(granule, extra_slabs.div_ceil(granule))
            .ok_or_else(|| "chained window state block charge overflows".to_owned())
    }

    pub fn plan_with_state(
        state: StateResourcePlan,
        target: &super::TargetProgramPlan,
        head_graphs: Option<&PreparedDrafterGraphs>,
        vision_graphs: Option<&PreparedVisionGraphs>,
        state_copies: &PreparedStateCopies,
    ) -> Result<ResourcePlan, String> {
        let load = &state.load;
        let limits = state.limits;
        let slots = limits.startup_slots(load.chains_front());
        // The decoder owns typed storage under each pinned generation.
        // Target and readout reserve concurrency only.
        let target_graph = target_charge(&state.definition, load, target, &state, limits)?;
        let program = |storage, slots| SlotCharge::serial(storage, seismic::LaunchGraphs::default(), slots);
        let head_graph = head_graphs.map(|head| SlotCharge::head(head.storage(), Default::default(), slots.head)).transpose()?;
        let vision_graph = vision_graphs.map(|vision| program(vision.storage(), slots.vision)).transpose()?;
        let state_graph = program(state_copies.storage(), slots.state)?;
        let charges = [
            Some(&target_graph),
            head_graph.as_ref(),
            vision_graph.as_ref(),
            Some(&state_graph),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
        let scratch = graph_scratch_bytes(&charges)?;
        let [target_weights, head_weights, vision_weights] = weight_bytes_by_component(load)?;
        let bytes = ResourceBytes {
            target_weights,
            head_weights,
            vision_weights,
            history: state.history_bytes,
            recurrent_banks: state.recurrent_banks_bytes,
            prepared_programs: crate::AttestedPrograms::DEVICE_BYTES,
            scratch,
        };
        if std::env::var_os("MAGNITUDE_TRACE_RESOURCES").is_some() {
            let capacity_bytes = state.capacity_bytes;
            let required = bytes.total()?;
            eprintln!(
                "resource plan domain_capacity={} required={} weights=[{},{},{}] history={} recurrent_banks={} prepared_programs={} scratch={} programs=[target:{},head:{},vision:{},state:{}]",
                capacity_bytes.domain_bytes,
                required,
                bytes.target_weights,
                bytes.head_weights,
                bytes.vision_weights,
                bytes.history,
                bytes.recurrent_banks,
                bytes.prepared_programs,
                bytes.scratch,
                target_graph.committed_bytes,
                head_graph.as_ref().map_or(0, |graph| graph.committed_bytes),
                vision_graph.as_ref().map_or(0, |graph| graph.committed_bytes),
                state_graph.committed_bytes,
            );
            eprintln!(
                "resource plan decoder workspace={} per-flight workspace=[head:{},vision:{},state:{}]",
                target_graph.activation.device,
                head_graph.as_ref().map_or(0, |charge| charge.activation.device),
                vision_graph.as_ref().map_or(0, |charge| charge.activation.device),
                state_graph.activation.device,
            );
        }
        ResourcePlan {
            domain_capacity_bytes: state.capacity_bytes.domain_bytes,
            capacity: state.capacity,
            target_state: state.target_state,
            head_state: state.head_state,
            retained_entry_bytes: state.retained_entry_bytes,
            request_slot_bytes: state.request_slot_bytes,
            bytes,
            target_graph,
            head_graph,
            vision_graph,
            state_graph,
        }
        .validate()
    }

    /// Minimal [`ResourcePlan`] for a single rank of a sharded multi-GPU load
    /// whose per-sublayer graphs are managed directly by `ShardedMeshExecutor`.
    pub fn plan_sharded(state: StateResourcePlan) -> Result<ResourcePlan, String> {
        let [target_weights, head_weights, vision_weights] =
            weight_bytes_by_component(&state.load)?;
        let empty = SlotCharge::default();
        let bytes = ResourceBytes {
            target_weights,
            head_weights,
            vision_weights,
            history: state.history_bytes,
            recurrent_banks: state.recurrent_banks_bytes,
            prepared_programs: crate::AttestedPrograms::DEVICE_BYTES,
            scratch: 0,
        };
        Ok(ResourcePlan {
            domain_capacity_bytes: state.capacity_bytes.domain_bytes,
            capacity: state.capacity,
            target_state: state.target_state,
            head_state: state.head_state,
            retained_entry_bytes: state.retained_entry_bytes,
            request_slot_bytes: state.request_slot_bytes,
            bytes,
            target_graph: empty.clone(),
            head_graph: None,
            vision_graph: None,
            state_graph: empty,
        })
    }
}

/// All padded shapes used to verify the admission bound. Rounding the
/// segment ceiling before generating the ladder includes an odd upper limit.
#[cfg(test)]
pub(crate) fn target_classes(
    plan: &super::TargetProgramPlan,
    state: &StateResourcePlan,
    limits: ResourceLimits,
) -> impl Iterator<Item = (crate::programs::decoder::RowClass, crate::Demand)> {
    let last = magnitude_batching::power_of_two_class(state.target_state().span_limit())
        .expect("a state span limit has a covering launch class");
    decoder_classes(plan, limits, magnitude_batching::power_of_two_classes(last))
}

fn decoder_classes(
    plan: &super::TargetProgramPlan,
    limits: ResourceLimits,
    segments: impl IntoIterator<Item = usize>,
) -> impl Iterator<Item = (crate::programs::decoder::RowClass, crate::Demand)> {
    use crate::Demand;
    let rows = magnitude_batching::row_classes(limits.max_launch_rows);
    let mut demands = vec![Demand::NONE];
    for (available, bit) in [
        (limits.max_selected_rows != 0, Demand::SELECT),
        (limits.exported_logits_rows != 0, Demand::LOGITS),
        (plan.taps().is_some(), Demand::TAPS),
    ] {
        if available {
            for i in 0..demands.len() {
                demands.push(demands[i] | bit);
            }
        }
    }
    if plan.features().is_some() {
        for i in 0..demands.len() {
            let demand = demands[i];
            demands.push(demand | Demand::FEATURES);
            demands.push(demand | Demand::DEVICE_FEATURES);
        }
    }
    segments.into_iter().flat_map(move |segments| {
        let demands = demands.clone();
        rows.clone().into_iter().flat_map(move |rows| {
            let class = crate::programs::decoder::RowClass::from_shape(rows, segments);
            demands.clone().into_iter().map(move |demand| (class, demand))
        })
    })
}

/// Size the live flights with the decoder's actual allocation projection.
/// The decoder charges retained generations and additional cached buffers
/// as they grow. The admission slots never allocate duplicate tensors.
pub(crate) fn target_charge(
    definition: &ModelDefinition,
    load: &ModelLoadPlan,
    plan: &super::TargetProgramPlan,
    state: &StateResourcePlan,
    limits: ResourceLimits,
) -> Result<SlotCharge, String> {
    decoder_charge(&definition.decoder, load, plan, state, limits, None)
}

/// Peak `(activation, output, largest_allocation)` storage for each sealed row
/// count up to `limits.max_launch_rows` at `max_segments` across every admitted
/// [`crate::Demand`], derived from [`crate::programs::decoder::bind::target_plan_storage`].
/// Single authority shared by [`decoder_charge`] (assessment / `ResourcePlan`)
/// and [`crate::programs::decoder::DecoderProgram`] prefill row-bucket deltas.
pub(crate) fn decoder_row_storage_projection(
    decoder: &magnitude_family_contracts::Decoder,
    plan: &super::TargetProgramPlan,
    state: &StateResourcePlan,
    limits: ResourceLimits,
    streamed_embedding: bool,
    device: Option<&seismic::Device>,
) -> Result<
    std::collections::BTreeMap<
        usize,
        (crate::memory::ClaimDemand, crate::memory::ClaimDemand, u64),
    >,
    String,
> {
    use crate::memory::ClaimDemand;
    let most = |a: ClaimDemand, b: ClaimDemand| ClaimDemand {
        device: a.device.max(b.device),
        upload: a.upload.max(b.upload),
        shared: a.shared.max(b.shared),
        staged: a.staged.max(b.staged),
        host: a.host.max(b.host),
    };
    // Only the visible-range tables depend on segment count. Their
    // lengths are linear in it. Keep every row regime and demand because
    // selection without logits can require extra certification scratch.
    let max_segments = magnitude_batching::power_of_two_class(state.target_state().span_limit())
        .ok_or("no covering history-segment class")?;
    let mut by_rows = std::collections::BTreeMap::new();
    for (class, demand) in decoder_classes(plan, limits, [max_segments]) {
        let storage = crate::programs::decoder::bind::target_plan_storage(
            decoder, plan, state, class, demand, streamed_embedding, device,
        )?;
        let entry = by_rows
            .entry(class.rows())
            .or_insert_with(|| (ClaimDemand::default(), ClaimDemand::default(), 0u64));
        entry.0 = most(entry.0, storage.activation);
        entry.1 = most(entry.1, storage.output);
        entry.2 = entry.2.max(storage.largest_allocation);
    }
    Ok(by_rows)
}

fn decoder_charge(
    decoder: &magnitude_family_contracts::Decoder,
    load: &ModelLoadPlan,
    plan: &super::TargetProgramPlan,
    state: &StateResourcePlan,
    limits: ResourceLimits,
    device: Option<&seismic::Device>,
) -> Result<SlotCharge, String> {
    use crate::memory::ClaimDemand;
    use magnitude_family_contracts::WeightKind;
    let streamed_embedding = load.target().iter().any(|weight| {
        weight.role.kind == WeightKind::Embedding && weight.streamed().is_some()
    });
    let most = |a: ClaimDemand, b: ClaimDemand| ClaimDemand {
        device: a.device.max(b.device),
        upload: a.upload.max(b.upload),
        shared: a.shared.max(b.shared),
        staged: a.staged.max(b.staged),
        host: a.host.max(b.host),
    };
    let by_rows = decoder_row_storage_projection(
        decoder,
        plan,
        state,
        limits,
        streamed_embedding,
        device,
    )?;
    let mut peak = None;
    for (_, (act, out, largest)) in by_rows {
        let (activation, output, max_alloc) = peak.unwrap_or_default();
        peak = Some((
            most(activation, act),
            most(output, out),
            largest.max(max_alloc),
        ));
    }
    let (activation, output, largest) = peak.ok_or("no decoder launch class fits the configured row bound")?;
    SlotCharge::new(
        activation,
        output,
        largest,
        seismic::LaunchGraphs::default(),
        limits.startup_slots(load.chains_front()).target,
    )
}

/// The row reservations of a store's history domains.
#[derive(Clone, Copy)]
struct HistoryRows {
    context: usize,
    max_advance: usize,
    /// Every Token domain's reservation.
    token: usize,
    /// A Window domain reserves what the device domain could back, and at
    /// least its row limit.
    domain_bytes: u64,
}

impl HistoryRows {
    fn rows(self, layout: &HistoryDomainLayout) -> Result<usize, String> {
        let kind = layout.kind();
        Ok(match kind {
            HistoryDomainKind::Token => self.token,
            HistoryDomainKind::Window { .. } => {
                let row_bytes = layout.row_bytes().map_err(|error| error.to_string())?;
                usize::try_from(self.domain_bytes / row_bytes.max(1))
                    .unwrap_or(usize::MAX)
                    .max(
                        kind.row_limit(self.context, self.max_advance)
                            .map_err(|error| error.to_string())?,
                    )
            }
            HistoryDomainKind::Shared { .. } => 0,
            // A block row per `rate` of the Token domain's.
            HistoryDomainKind::Block { rate } => self.token.div_ceil(rate),
        })
    }
}

/// The state layout of a load of `definition` planned as `load`, `method`
/// and `codec`: its drafter's history where the load holds a head.
fn state_layout(
    definition: &ModelDefinition,
    load: &ModelLoadPlan,
    method: PlannedMethod,
    codec: KvCodec,
) -> Result<ModelStateLayout, String> {
    let drafter = if load.head.is_some() {
        crate::operators::draft::drafter_blocks(definition)
    } else {
        Vec::new()
    };
    ModelStateLayout::derive(&definition.decoder, &drafter, codec, method.draft_rows())
}

/// The context a load's state stores hold for a request.
fn state_context(context_limit: u64) -> Result<usize, String> {
    usize::try_from(context_limit).map_err(|_| "context limit exceeds host domain".into())
}

/// The granule of the history pool `layout`'s KV history slabs lie in, its
/// histories at `context` advanced at most `max_advance` rows at a time:
/// sized from history domains alone so large recurrent-state banks on hybrid
/// models never inflate KV history granules ([`state_pool_granule`]).
fn history_granule_parts(
    target_history: &[HistoryDomainLayout],
    head_history: &[HistoryDomainLayout],
    context: usize,
    max_advance: usize,
) -> Result<u64, String> {
    let slab = [target_history, head_history]
        .into_iter()
        .try_fold(None, |slab: Option<super::PoolSlab>, history| {
            magnitude_state::history_smallest_slabs(history, context, max_advance)
                .map_err(|error| error.to_string())?
                .iter()
                .map(super::PoolSlab::of)
                .try_fold(slab, |slab, store| slab.map_or(Ok(store), |slab| slab.with(store)).map(Some))
        })?;
    state_pool_granule(slab)
}

fn recurrent_granule_parts(target_recurrent: &[ComponentSpec]) -> Result<Option<u64>, String> {
    magnitude_state::recurrent_smallest_slab(target_recurrent)
        .map_err(|error| error.to_string())?
        .map(|slab| super::PoolSlab::of(&slab).granule())
        .transpose()
}

/// The granule of a state pool whose slab stores each fit `slab`: `slab`'s
/// bytes at a multiple of its alignment, so each granule holds a store's
/// smallest slab, and the pool's blocks gather granules to the backend's
/// allocations (`seismic::block_bytes`); the least a granule is
/// ([`seismic::BLOCK_ALIGNMENT`]) without state slabs, whose pool holds
/// none. The one rule of a state pool's granule; an expert bank's records
/// are pooled at their own (`ExpertBankPlan::granule`).
pub(crate) fn state_pool_granule(slab: Option<super::PoolSlab>) -> Result<u64, String> {
    slab.map_or(Ok(seismic::BLOCK_ALIGNMENT), super::PoolSlab::granule)
}

#[allow(clippy::too_many_arguments)]
fn state_store_plan(
    rows: HistoryRows,
    history: Vec<HistoryDomainLayout>,
    recurrent_components: Vec<ComponentSpec>,
    bank_capacity: BankCapacity,
    granule: u64,
    block: seismic::BlockSize,
    recurrent_granule: Option<u64>,
    recurrent_block: Option<seismic::BlockSize>,
) -> Result<StateStorePlan, String> {
    let layouts = history;
    // The rows the store reserves for each stored domain (whole pages), which
    // graphs are sealed over.
    let history = layouts
        .iter()
        .map(|layout| {
            let logical_rows = match layout {
                HistoryDomainLayout::Shared { .. } => 0,
                _ => layout
                    .pages(&layouts, rows.context, rows.max_advance)
                    .map_err(|error| error.to_string())?
                    .reserved_rows(rows.rows(layout)?)
                    .ok_or("history rows overflow whole pages")?,
            };
            Ok(HistoryDomainPlan {
                logical_rows,
                layout: layout.clone(),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let domains = history
        .iter()
        .filter(|plan| !matches!(plan.layout, HistoryDomainLayout::Shared { .. }))
        .map(|plan| {
            let row_bytes = plan.layout.row_bytes().map_err(|error| error.to_string())?;
            let geometry = plan
                .layout
                .geometry(&layouts, rows.context, rows.max_advance, granule)
                .map_err(|error| error.to_string())?;
            Ok(HistoryStorePlan {
                kind: plan.layout.kind(),
                components: plan.layout.components().to_vec(),
                rows: plan.logical_rows,
                row_bytes,
                slab_rows: u32::try_from(geometry.slab_rows)
                    .map_err(|_| "history slab rows exceed u32")?,
                page_rows: u32::try_from(geometry.page_rows)
                    .map_err(|_| "history page rows exceed u32")?,
                span_limit: geometry.span_limit,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let recurrent_bank_bytes = recurrent_bank_bytes(&recurrent_components)?;
    let recurrent_pool_bytes = recurrent_bank_bytes
        .checked_mul(
            u64::try_from(
                bank_capacity
                    .storage_total()
                    .map_err(|error| error.to_string())?,
            )
            .map_err(|_| "bank capacity exceeds u64")?,
        )
        .ok_or("recurrent pool byte count overflow")?;
    Ok(StateStorePlan {
        context_rows: rows.context,
        max_advance: rows.max_advance,
        history,
        domains,
        recurrent_components,
        bank_capacity,
        recurrent_bank_bytes,
        zero_seed_bytes: recurrent_bank_bytes,
        recurrent_pool_bytes,
        granule,
        block,
        recurrent_granule,
        recurrent_block,
        cached_bank_slab: BankSlabCache::default(),
    })
}

#[cfg(test)]
mod slab_plan_tests {
    use super::*;
    use magnitude_state::LayerRef;
    use seismic::{BackendName, DType};

    /// A class's launches are in flight at once and rotate one output slot
    /// each and a spare; a class of one leaves a step and its lookahead
    /// successor sharing those two. A load starts at the floor of one,
    /// whatever its chain capacity.
    #[test]
    fn a_class_sizes_launches_and_output_rotation() {
        let limits = |lookahead, capacity| ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 8,
            max_selected_rows: 8,
            max_drafting_slots: 8,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead,
            chain_capacity: NonZeroUsize::new(capacity).unwrap(),
            conversations: NonZeroUsize::MIN,
        };
        let slots = |lookahead, places| {
            let slots = limits(lookahead, 128).class_slots(places, false);
            slots.target
        };
        assert_eq!(limits(true, 128).startup_slots(false), limits(true, 128).class_slots(1, false));
        // A load that fronts holds one head launch more: the closing chunk's
        // front launch beside its drafter entry. Head slots stay at the
        // 1-place floor across `places` because chained chunks defer priming
        // and closing front launches to `claim_queued`.
        for (lookahead, places) in [(false, 1), (true, 1), (true, 4)] {
            let (plain, fronting) = (limits(lookahead, 128).class_slots(places, false), limits(lookahead, 128).class_slots(places, true));
            let floor = limits(lookahead, 128).class_slots(1, false);
            assert_eq!(plain.head, floor.head);
            assert_eq!((fronting.head.activations, fronting.head.output), (plain.head.activations + 1, plain.head.output + 1));
            assert_eq!(fronting.target, plain.target);
        }
        let target = |activations, output| GraphSlots {
            activations,
            output,
        };
        assert_eq!(slots(false, 1), target(1, 2));
        assert_eq!(slots(true, 1), target(2, 3));
        assert_eq!(slots(true, 4), target(4, 5));
        // A chain's launches alternate two successor banks.
        let banks = |lookahead, capacity| limits(lookahead, capacity).target_successor_banks();
        assert_eq!(
            (banks(false, 1), banks(true, 1), banks(false, 4), banks(true, 116)),
            (1, 2, 2, 2)
        );
    }

    /// The state granule the slab storage test plans at.
    const GRANULE: u64 = 64 << 20;

    #[test]
    fn startup_and_fit_charges_match_slab_storage() {
        let history = ComponentDescriptor::new(
            LayerRef::Target(0),
            KvCodec::Dense.spec(DType::BF16, 32, 32),
            1,
        )
        .unwrap();
        let plan = state_store_plan(
            HistoryRows {
                context: 600_000,
                max_advance: 512,
                token: 1_200_000,
                domain_bytes: 1 << 30,
            },
            vec![HistoryDomainLayout::Token {
                components: vec![history],
            }],
            vec![ComponentSpec {
                shape: vec![4 * 1024 * 1024],
                dtype: DType::F32,
            }],
            BankCapacity {
                active: 2,
                in_flight: 2,
                retained: 1,
            },
            GRANULE,
            // A block of three granules the backend rounds up, as CUDA's and
            // Vulkan's are: the store's slabs are granules of it whatever
            // the block, and the plan agrees with the store.
            seismic::BlockSize { bytes: 3 * GRANULE, held: 3 * GRANULE + (1 << 20), absent: GRANULE },
            Some(GRANULE),
            Some(seismic::BlockSize { bytes: 3 * GRANULE, held: 3 * GRANULE + (1 << 20), absent: GRANULE }),
        )
        .unwrap();
        // Each slab is a granule of the store's pool.
        let granule = plan.granule;
        let history = plan.domains[0].slab_layout().unwrap();
        let banks = plan.bank_slab_layout().unwrap().unwrap();
        assert_eq!(plan.bank_slab_banks().unwrap(), 4);
        assert!(history.slab_bytes <= granule && banks.slab_bytes <= granule);
        assert_eq!(
            plan.initial_committed_bytes().unwrap(),
            history.address_table_bytes + granule + banks.address_table_bytes + granule
        );
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&device);
        let pool = seismic::Pool::open(&seismic::PoolCharges::one(&charges), seismic::Contract::DeviceOnly, granule, granule).unwrap();
        let store = plan.allocate(&charges, pool).unwrap();
        assert_eq!(
            store.committed_bytes(),
            plan.initial_committed_bytes().unwrap()
        );
        // The pool's blocks holding the first two slabs: one, rounded.
        assert_eq!(plan.slab_charge(2 * granule).unwrap(), 3 * GRANULE + (1 << 20));
        assert_eq!(plan.slab_charge(4 * granule).unwrap(), 2 * (3 * GRANULE + (1 << 20)));

        let history_depth = u64::from(plan.domains[0].slab_rows) + 1;
        let shape = crate::memory::ledger::StoreShape::of(&plan);
        let history_slabs = |conversations| {
            shape
                .history_state_bytes(conversations, history_depth)
                .unwrap()
        };
        assert_eq!(history_slabs(1), 2 * granule);
        // `StoreShape::state_bytes` includes recurrent bank slabs alongside history slabs.
        assert_eq!(shape.recurrent_state_bytes(1, history_depth), granule);
        assert_eq!(shape.state_bytes(1, history_depth).unwrap(), 3 * granule);
        // Each conversation's rows in pages of its own, slabs over them all.
        let page = u64::from(plan.domains[0].page_rows);
        let slab = u64::from(plan.domains[0].slab_rows);
        let expected_3_history = (3 * history_depth.div_ceil(page) * page).div_ceil(slab) * granule;
        assert_eq!(history_slabs(3), expected_3_history);
        assert_eq!(shape.state_bytes(3, history_depth).unwrap(), expected_3_history + granule);
        assert_eq!(
            plan.bank_bytes_at_count(5).unwrap(),
            banks.address_table_bytes + 2 * granule
        );
    }

    #[test]
    fn startup_state_bytes_covers_request_slot_when_exceeding_initial_slabs() {
        let history = ComponentDescriptor::new(
            LayerRef::Target(0),
            KvCodec::Dense.spec(DType::BF16, 256, 128),
            1,
        )
        .unwrap();
        let target_history = vec![HistoryDomainLayout::Token {
            components: vec![history],
        }];
        let limits = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 8,
            max_selected_rows: 8,
            max_drafting_slots: 8,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: NonZeroUsize::MIN,
            conversations: NonZeroUsize::MIN,
        };
        let capacity = ResourceCapacity {
            domain_bytes: 1 << 30,
            tensor_operations: TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        let context_limit = 4096;
        let planned = ResourcePlanner::plan_state_from_layout(
            target_history.clone(),
            Vec::new(),
            Vec::new(),
            context_limit,
            PlannedMethod::Plain,
            limits,
            capacity,
            None,
        )
        .unwrap();
        let initial_slabs = planned.target_state.initial_slab_bytes().unwrap();
        let tables = planned.target_state.table_bytes().unwrap();
        let startup = startup_state_bytes(planned.history_bytes, planned.recurrent_banks_bytes).unwrap();
        assert!(
            planned.request_slot_bytes > initial_slabs,
            "expected request_slot_bytes ({}) > initial_slab_bytes ({initial_slabs})",
            planned.request_slot_bytes
        );
        assert!(
            startup >= planned.request_slot_bytes,
            "startup_state_bytes ({startup}) must cover request_slot_bytes ({})",
            planned.request_slot_bytes
        );
        assert_eq!(
            startup,
            planned.target_state.slab_charge(planned.request_slot_bytes).unwrap() + tables + planned.target_state.block.absent
        );
        let (_, from_layout_startup) = ResourcePlanner::state_bytes_from_layout(
            &target_history,
            &[],
            &[],
            context_limit,
            PlannedMethod::Plain,
            limits,
            capacity,
            None,
        )
        .unwrap();
        assert_eq!(from_layout_startup, startup);
    }

    #[test]
    fn hybrid_model_separates_history_and_recurrent_granules_and_leaves_zero_seed_unbacked() {
        let history_tok = ComponentDescriptor::new(
            LayerRef::Target(0),
            KvCodec::Dense.spec(DType::BF16, 4, 64),
            1,
        )
        .unwrap();
        let history_win = ComponentDescriptor::new(
            LayerRef::Target(1),
            KvCodec::Dense.spec(DType::BF16, 4, 64),
            1,
        )
        .unwrap();
        let target_history = vec![
            HistoryDomainLayout::Token { components: vec![history_tok] },
            HistoryDomainLayout::Window { rows: 64, components: vec![history_win] },
        ];
        // 64 MiB recurrent bank (1 bank per slab), much larger than the small
        // KV history pages (~128 KiB).
        let target_recurrent = vec![ComponentSpec {
            shape: vec![16 * 1024 * 1024],
            dtype: DType::F32,
        }];
        let limits = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 64,
            max_selected_rows: 8,
            max_drafting_slots: 8,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: true,
            chain_capacity: NonZeroUsize::MIN,
            conversations: NonZeroUsize::MIN,
        };
        let capacity = ResourceCapacity {
            domain_bytes: 8 << 30,
            tensor_operations: TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        let planned = ResourcePlanner::plan_state_from_layout(
            target_history,
            target_recurrent,
            Vec::new(),
            4096,
            PlannedMethod::Plain,
            limits,
            capacity,
            None,
        )
        .unwrap();
        let ts = &planned.target_state;
        assert!(
            ts.granule < 4 << 20,
            "history granule ({}) must not be inflated by the 64 MiB recurrent bank",
            ts.granule
        );
        assert_eq!(ts.recurrent_granule, Some(64 << 20));
        assert_eq!(ts.bank_slab_banks().unwrap(), 1);
        // `startup_banks()` is 1 (zero seed) + in_flight/active (2) = 3; with
        // `bank_slab_banks == 1`, bank 0 (ZERO_SEED_BANK) stays unbacked so
        // only 2 writable slabs are backed at startup.
        let startup_banks = ts.bank_capacity.startup_banks().unwrap() as u64;
        assert_eq!(
            ts.startup_bank_slab_bytes().unwrap(),
            (startup_banks - 1) * (64 << 20)
        );
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&device);
        let history_pool = seismic::Pool::open(
            &seismic::PoolCharges::one(&charges),
            seismic::Contract::DeviceOnly,
            ts.granule,
            ts.block.bytes,
        )
        .unwrap();
        let recurrent_pool = seismic::Pool::open(
            &seismic::PoolCharges::one(&charges),
            seismic::Contract::DeviceOnly,
            ts.recurrent_granule.unwrap(),
            ts.recurrent_block.unwrap().bytes,
        )
        .unwrap();
        let mut bindings = ts
            .allocate(
                &charges,
                magnitude_state::StatePools {
                    history: history_pool.clone(),
                    recurrent: Some(recurrent_pool.clone()),
                },
            )
            .unwrap();
        assert_eq!(
            bindings.committed_bytes(),
            ts.initial_committed_bytes().unwrap(),
            "committed bytes match planned initial_committed_bytes (history in small pool, zero-seed unbacked)"
        );
        let shrunk = bindings.shrink_by_pool(&magnitude_state::NextSteps::default()).unwrap();
        assert_eq!(shrunk.recurrent, (startup_banks - 1) * (64 << 20));
    }

    #[test]
    fn request_slot_covers_one_row_warmup_across_slab_boundary() {
        // Large per-row KV history (multiple layers) so `max_launch_rows = 512`
        // aligns to whole history slabs and `opening(1)` = 513+ rows crosses
        // into the next slab (reproducing DeepSeek-V4.1 warm-up on Metal).
        let target_history = vec![HistoryDomainLayout::Token {
            components: (0..16)
                .map(|layer| {
                    ComponentDescriptor::new(
                        LayerRef::Target(layer),
                        KvCodec::Dense.spec(DType::BF16, 16, 128),
                        1,
                    )
                    .unwrap()
                })
                .collect(),
        }];
        let limits = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 64,
            max_selected_rows: 8,
            max_drafting_slots: 8,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: true,
            chain_capacity: NonZeroUsize::MIN,
            conversations: NonZeroUsize::MIN,
        };
        let capacity = ResourceCapacity {
            domain_bytes: 8 << 30,
            tensor_operations: TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        for (label, recurrent, method) in [
            ("pure_plain", Vec::new(), PlannedMethod::Plain),
            (
                "pure_mtp",
                Vec::new(),
                PlannedMethod::Mtp {
                    greedy_proposals: 3,
                    sampled_proposals: 3,
                    widths: crate::DraftWidths::Adaptive,
                },
            ),
            (
                "hybrid_plain",
                vec![ComponentSpec { shape: vec![16 * 1024 * 1024], dtype: DType::F32 }],
                PlannedMethod::Plain,
            ),
        ] {
            let planned = ResourcePlanner::plan_state_from_layout(
                target_history.clone(),
                recurrent,
                Vec::new(),
                4096,
                method,
                limits,
                capacity,
                None,
            )
            .unwrap();
            let shape = crate::memory::ledger::LoadShape::of_states(
                &planned.target_state,
                planned.head_state.as_ref(),
            );
            let warmup_rows = crate::memory::ledger::RequestRows::from_plan_parts(
                planned.target_state.context_rows,
                limits.max_launch_rows,
                method,
            )
            .opening(1);
            let warmup_bytes = shape.state_bytes(warmup_rows);
            assert!(
                planned.request_slot_bytes >= warmup_bytes,
                "{label}: request_slot_bytes ({}) must cover 1-row warm-up reservation ({warmup_bytes} for {warmup_rows} rows)",
                planned.request_slot_bytes,
            );
        }
    }

    #[test]
    fn request_slot_reserves_whole_pool_blocks_for_cuda_warmup() {
        // Reproduce a 2 MiB CUDA allocation granularity where the state pool's
        // physical block (`block.held`) spans multiple granules (e.g. 40 MiB on
        // RTX 3090). `request_slot_bytes` must round up to whole pool blocks so
        // startup claims match `startup_state_bytes` and never leave a
        // block-rounding shortfall during the 1-row warm-up forward.
        let target_history = vec![HistoryDomainLayout::Token {
            components: (0..48)
                .map(|layer| {
                    ComponentDescriptor::new(
                        LayerRef::Target(layer),
                        KvCodec::Dense.spec(DType::BF16, 4, 128),
                        1,
                    )
                    .unwrap()
                })
                .collect(),
        }];
        let limits = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 64,
            max_selected_rows: 16,
            max_drafting_slots: 16,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: true,
            chain_capacity: NonZeroUsize::MIN,
            conversations: NonZeroUsize::MIN,
        };
        let capacity = ResourceCapacity {
            domain_bytes: 24 << 30,
            tensor_operations: TensorOperations::Absent,
            allocations: seismic::NativeAllocations {
                least: 0,
                granularity: 2 << 20,
                max_allocation: u64::MAX,
            },
        };
        for (label, recurrent) in [
            ("pure_cuda", Vec::new()),
            (
                "hybrid_cuda",
                vec![ComponentSpec { shape: vec![4 * 1024 * 1024], dtype: DType::F32 }],
            ),
        ] {
            let planned = ResourcePlanner::plan_state_from_layout(
                target_history.clone(),
                recurrent,
                Vec::new(),
                4864,
                PlannedMethod::Plain,
                limits,
                capacity,
                None,
            )
            .unwrap();
            let ts = &planned.target_state;
            let startup = startup_state_bytes(planned.history_bytes, planned.recurrent_banks_bytes).unwrap();
            let tables = ts.table_bytes().unwrap();
            assert_eq!(
                planned.request_slot_bytes + tables + ts.absent_bytes(),
                startup,
                "{label}: request_slot_bytes ({}) + tables ({tables}) + absent ({}) must equal startup_state_bytes ({startup})",
                planned.request_slot_bytes,
                ts.absent_bytes(),
            );
            let shape = crate::memory::ledger::LoadShape::of_states(ts, planned.head_state.as_ref());
            let warmup_rows = crate::memory::ledger::RequestRows::from_plan_parts(
                ts.context_rows,
                limits.max_launch_rows,
                PlannedMethod::Plain,
            )
            .opening(1);
            let unrounded_history = shape
                .history_state_bytes(warmup_rows)
                .max(ts.startup_history_slab_bytes().unwrap());
            let initial_banks = ts.startup_bank_slab_bytes().unwrap();
            let expected_slot = if ts.recurrent_granule.is_some() {
                ts.slab_charge(unrounded_history).unwrap()
                    + ts.recurrent_slab_charge(initial_banks).unwrap()
            } else {
                ts.slab_charge(unrounded_history + initial_banks).unwrap()
            };
            assert_eq!(
                planned.request_slot_bytes, expected_slot,
                "{label}: request_slot_bytes must charge whole pool blocks"
            );
            assert!(
                planned.request_slot_bytes >= unrounded_history + initial_banks,
                "{label}: request_slot_bytes ({}) must cover unrounded warm-up slabs ({})",
                planned.request_slot_bytes,
                unrounded_history + initial_banks,
            );
        }
    }

    #[test]
    fn recorded_graph_demand_reserves_pooled_startup_graphs_for_cuda_and_zero_for_metal() {
        let planned_state = ResourcePlanner::plan_state_from_layout(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            1024,
            PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
            ResourceCapacity {
                domain_bytes: 32 << 30,
                tensor_operations: TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
            None,
        )
        .unwrap();
        let empty_graph = SlotCharge { activations: 1, output_slots: 1, ..Default::default() };
        let target_graph = SlotCharge {
            graphs: seismic::LaunchGraphs {
                pinned: seismic::GraphCensus {
                    graphs: 682,
                    launches: 9221,
                    arguments: 0,
                    largest: 0,
                },
                union: seismic::GraphCensus {
                    graphs: 682,
                    launches: 9221,
                    arguments: 0,
                    largest: 0,
                },
                chained: Vec::new(),
            },
            ..empty_graph.clone()
        };
        let plan = ResourcePlan {
            domain_capacity_bytes: 32 << 30,
            capacity: planned_state.capacity,
            target_state: planned_state.target_state,
            head_state: None,
            retained_entry_bytes: 0,
            request_slot_bytes: 0,
            bytes: ResourceBytes {
                target_weights: 0,
                head_weights: 0,
                vision_weights: 0,
                history: 0,
                recurrent_banks: 0,
                prepared_programs: 0,
                scratch: 0,
            },
            target_graph,
            head_graph: None,
            vision_graph: None,
            state_graph: empty_graph,
        };
        // Metal / CPU (`GraphCost::None`) reserve 0 bytes.
        assert_eq!(
            plan.recorded_graph_demand(seismic::GraphCost::None).unwrap(),
            crate::memory::ClaimDemand::default()
        );
        // CUDA (`GraphCost::Pooled`) reserves the exact startup graph pool bytes.
        let cuda_cost = seismic::GraphCost::Pooled {
            graph: 114_200,
            launch: 2_514,
            granule: 2 << 20,
        };
        let demand = plan.recorded_graph_demand(cuda_cost).unwrap();
        let expected = cuda_cost
            .bytes(startup_graphs(&plan.graph_charges()).unwrap())
            .unwrap();
        assert_eq!(demand.device, expected.device);
        assert_eq!(demand.upload, expected.upload);
        assert!(
            demand.device > 100_000_000,
            "expected >100 MB CUDA graph reserve, got {}",
            demand.device
        );
    }

    #[test]
    fn rank_recording_charges_follow_submissions_and_refuse_overflow() {
        use seismic::{GraphCensus, GraphCost};
        let empty = GraphCensus::default();
        let first = GraphCensus::graph(GraphCensus::launch(32)).unwrap();
        let split = first.plus(GraphCensus::graph(GraphCensus::launch(48)).unwrap()).unwrap();
        let cuda = GraphCost::Pooled { graph: 64, launch: 128, granule: 256 };
        let vulkan = GraphCost::Chunked { launch: 64, chunk: 256 << 10 };
        assert_eq!(graph_demand(cuda, empty, empty).unwrap(), Default::default());
        assert_eq!(graph_demand(cuda, empty, first).unwrap().device, 256);
        assert_eq!(graph_demand(cuda, empty, split).unwrap().device, 512);
        let demand = graph_demand(vulkan, empty, split).unwrap();
        assert_eq!((demand.device, demand.upload), (128, 2 * (256 << 10)));
        let large = GraphCensus { launches: u64::MAX, ..split };
        assert!(graph_demand(cuda, empty, large).is_err());
        assert!(graph_demand(cuda, first, large).is_err());
    }

    #[test]
    fn pure_attention_retention_entries_never_truncates_to_zero_under_tight_domain() {
        let domain = HistoryDomainLayout::Token {
            components: (0..32)
                .map(|layer| {
                    ComponentDescriptor::new(
                        LayerRef::Target(layer),
                        KvCodec::Dense.spec(DType::BF16, 8, 128),
                        1,
                    )
                    .unwrap()
                })
                .collect(),
        };
        let row_bytes = domain.row_bytes().unwrap();
        assert!(row_bytes > 0);

        // Full 131,072-token context KV exceeds live domain (tight_domain = full / 4).
        let context_limit = 131_072u64;
        let full_context_kv = row_bytes * context_limit;
        let tight_domain = full_context_kv / 4;
        assert!(tight_domain < full_context_kv);

        let planned = ResourcePlanner::plan_state_from_layout(
            vec![domain.clone()],
            Vec::new(),
            Vec::new(),
            context_limit,
            PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
            ResourceCapacity {
                domain_bytes: tight_domain,
                tensor_operations: TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
            None,
        )
        .unwrap();
        assert_eq!(planned.retained_entry_bytes, full_context_kv);
        assert_eq!(planned.recurrent_banks_bytes, 0);
        assert_eq!(
            planned.capacity.retention_entries,
            usize::try_from(tight_domain / row_bytes).unwrap(),
            "one terminal row is the minimum additional state for a retained prefix"
        );
        assert!(planned.capacity.retention_entries >= assessment::CONVERSATION_CHECKPOINTS);

        // A one-row domain still reserves indices for CONVERSATION_CHECKPOINTS.
        let tiny = ResourcePlanner::plan_state_from_layout(
            vec![domain],
            Vec::new(),
            Vec::new(),
            context_limit,
            PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
            ResourceCapacity {
                domain_bytes: row_bytes,
                tensor_operations: TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
            None,
        )
        .unwrap();
        assert_eq!(tiny.capacity.retention_entries, assessment::CONVERSATION_CHECKPOINTS);

        // A model with no history and no recurrent state keeps 0 retention entries.
        let empty = ResourcePlanner::plan_state_from_layout(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            1024,
            PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
            ResourceCapacity {
                domain_bytes: tight_domain,
                tensor_operations: TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
            None,
        )
        .unwrap();
        assert_eq!(empty.capacity.retention_entries, 0);
    }

    #[test]
    fn chain_only_graph_growth_does_not_multiply_pinned_decode_graphs() {
        let decode_graph = seismic::GraphCensus {
            graphs: 1044,
            launches: 14803,
            arguments: 0,
            largest: 0,
        };
        let chained_extra = seismic::GraphCensus {
            graphs: 12,
            launches: 48,
            arguments: 0,
            largest: 0,
        };
        let graphs = seismic::LaunchGraphs::of(
            [seismic::LaunchedGraph {
                graph: decode_graph,
                pinned_runs: 1,
                runs: 1,
            }],
            vec![chained_extra; 7],
        )
        .unwrap();
        let charge = SlotCharge { activations: 1, output_slots: 1, graphs, ..Default::default() };
        let floor = GraphSlots { activations: 1, output: 1 };
        let grown = GraphSlots { activations: 8, output: 9 };
        let (demand, added_graphs) = charge.growth_demand(floor, grown).unwrap();
        assert_eq!(demand.checked_bytes(), Some(0));
        // Growing from 1 floor decode flight to 8 total places adds only the
        // chained once-stage graphs, never 7 phantom copies of pinned decode graphs.
        assert_eq!(added_graphs, chained_extra);
    }

    #[test]
    fn tiny_recurrent_bank_shares_history_pool_and_bounds_address_table() {
        // DeepSeek-V4.1-Flash-like hybrid: 40 MLA-sized KV layers (~46 KiB/row)
        // plus 2 Engram conv-window components (2 * 8 * u32 = 64 B total) on a
        // 128 GiB domain.
        let history_components: Vec<ComponentDescriptor> = (0..40)
            .map(|layer| {
                ComponentDescriptor::new(
                    LayerRef::Target(layer),
                    KvCodec::Dense.spec(DType::BF16, 1, 576),
                    1,
                )
                .unwrap()
            })
            .collect();
        let target_history = vec![HistoryDomainLayout::Token {
            components: history_components,
        }];
        let row_bytes = target_history[0].row_bytes().unwrap();
        let target_recurrent = vec![
            ComponentSpec { shape: vec![8], dtype: DType::U32 },
            ComponentSpec { shape: vec![8], dtype: DType::U32 },
        ];
        let domain_bytes = 128u64 << 30;
        let capacity = ResourceCapacity {
            domain_bytes,
            tensor_operations: TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        let planned = ResourcePlanner::plan_state_from_layout(
            target_history.clone(),
            target_recurrent.clone(),
            Vec::new(),
            131_072,
            PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
            capacity,
            None,
        )
        .unwrap();
        let ts = &planned.target_state;
        // Tiny 64 B recurrent bank fits inside the history granule, so it shares
        // the history pool instead of opening a 512 B recurrent pool.
        assert_eq!(ts.recurrent_granule, None);
        assert_eq!(ts.recurrent_block, None);
        assert!(ts.granule >= 1 << 20, "expected MiB-scale history granule, got {}", ts.granule);
        assert!(
            ts.bank_slab_banks().unwrap() >= 1024,
            "expected thousands of tiny banks per shared slab, got {}",
            ts.bank_slab_banks().unwrap()
        );
        // Each retained entry holds its recurrent bank plus at least one unique
        // terminal history row, not just 64 B.
        assert_eq!(
            planned.capacity.retention_entries,
            usize::try_from(domain_bytes / (64 + row_bytes)).unwrap(),
        );
        let bank_layout = ts.bank_slab_layout().unwrap().unwrap();
        assert!(
            bank_layout.address_table_bytes < 64 << 10,
            "recurrent address table must be kilobytes, not gigabytes: {} B",
            bank_layout.address_table_bytes,
        );
        // Allocates cleanly in a single shared history pool and matches the plan.
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&device);
        let history_pool = seismic::Pool::open(
            &seismic::PoolCharges::one(&charges),
            seismic::Contract::DeviceOnly,
            ts.granule,
            ts.block.bytes,
        )
        .unwrap();
        let bindings = ts
            .allocate(
                &charges,
                magnitude_state::StatePools {
                    history: history_pool,
                    recurrent: None,
                },
            )
            .unwrap();
        assert_eq!(bindings.committed_bytes(), ts.initial_committed_bytes().unwrap());
        let (workload, startup) = ResourcePlanner::state_bytes_from_layout(
            &target_history,
            &target_recurrent,
            &[],
            131_072,
            PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
            capacity,
            None,
        )
        .unwrap();
        assert_eq!(workload, planned.capacity.workload_state_bytes);
        assert_eq!(startup, startup_state_bytes(planned.history_bytes, planned.recurrent_banks_bytes).unwrap());
    }

    #[test]
    fn pure_recurrent_model_keeps_separate_pool_and_bounds_retention() {
        let bank_bytes = 16u64 << 20;
        let target_recurrent = vec![ComponentSpec {
            shape: vec![(bank_bytes / 4) as usize],
            dtype: DType::F32,
        }];
        let domain_bytes = 128u64 << 30;
        let planned = ResourcePlanner::plan_state_from_layout(
            Vec::new(),
            target_recurrent,
            Vec::new(),
            131_072,
            PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
            ResourceCapacity {
                domain_bytes,
                tensor_operations: TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
            None,
        )
        .unwrap();
        let ts = &planned.target_state;
        assert_eq!(ts.recurrent_granule, Some(bank_bytes));
        assert_eq!(ts.bank_slab_banks().unwrap(), 1);
        assert_eq!(planned.capacity.retention_entries, usize::try_from(domain_bytes / bank_bytes).unwrap());
        let bank_layout = ts.bank_slab_layout().unwrap().unwrap();
        assert!(bank_layout.address_table_bytes < 1 << 20);
    }

    #[test]
    fn startup_and_growth_preserve_split_storage_contracts() {
        use crate::memory::ClaimDemand;
        let activation = ClaimDemand { device: 64, upload: 48, shared: 16, ..Default::default() };
        let output = ClaimDemand { device: 16, shared: 32, ..Default::default() };
        let floor = GraphSlots { activations: 1, output: 2 };
        let charge = SlotCharge::new(activation, output, 48, Default::default(), floor).unwrap();
        assert_eq!(charge.largest_slot_allocation(), 48);
        assert_eq!(charge.committed_bytes, 224);
        let expected = ClaimDemand { device: 96, upload: 48, shared: 80, ..Default::default() };
        assert_eq!(charge.startup_demand().unwrap(), expected);
        // A 224-byte program whose largest independent backing is 48 bytes
        // fits a 48-byte allocation limit, even with two output leases.
        assert_eq!(charge.rank_demand(48).unwrap(), expected);
        assert!(charge.rank_demand(47).is_err());
        let grown = GraphSlots { activations: 3, output: 3 };
        assert_eq!(
            charge.growth_demand(floor, grown).unwrap().0,
            ClaimDemand { device: 144, upload: 96, shared: 64, ..Default::default() }
        );
        let impossible = ClaimDemand { device: u64::MAX, ..Default::default() };
        assert!(SlotCharge::new(impossible, output, u64::MAX, Default::default(), floor).is_err());
    }

    #[test]
    fn metal_state_table_pricing_rounds_each_table_and_never_double_counts_sharded_startup() {
        // Two non-16KiB-aligned tables whose logical sum is an exact multiple
        // of 16 KiB (4_096 + 4_091_904 = 4_096_000 = 250 * 16_384).
        // Old code rounded the sum [4_096_000] -> 4_096_000, causing Metal to
        // fail on the second table with "requires 4112384 bytes; 4096000 available".
        let metal_page = 16_384u64;
        let metal_round = |bytes: u64| {
            if bytes == 0 {
                0
            } else {
                bytes.div_ceil(metal_page) * metal_page
            }
        };

        let topology = seismic::fixtures::recorded::m4_pro();
        let metal = topology.executors().iter()
            .find(|executor| executor.backend() == seismic::BackendName::Metal)
            .unwrap();
        let target_allocs = [4_096u64, 4_091_904u64];
        let target_logical_sum: u64 = target_allocs.iter().sum();
        assert_eq!(target_logical_sum, 4_096_000);
        // Old single-sum rounding under-priced by one 16 KiB Metal page:
        assert_eq!(
            price_table_allocations(metal, &[target_logical_sum], metal_round)
                .unwrap(),
            4_096_000
        );
        // Per-allocation pricing rounds each SlabStore table independently:
        let target_priced =
            price_table_allocations(metal, &target_allocs, metal_round)
                .unwrap();
        assert_eq!(target_priced, 4_112_384);

        // Optional head table (8_192 -> 16_384) + absent granule (65_536) + request_slot (2 MiB):
        let head_table = 8_192u64;
        let absent_bytes = 65_536u64;
        let request_slot = 2 << 20;
        let all_allocs = [4_096u64, 4_091_904u64, head_table];
        let all_logical_tables: u64 = all_allocs.iter().sum();
        let all_priced_tables =
            price_table_allocations(metal, &all_allocs, metal_round).unwrap();
        assert_eq!(all_priced_tables, 4_112_384 + 16_384);

        // Startup state already includes logical tables + absent + request_slot.
        // Replacing logical tables with priced tables adds ONLY the rounding delta.
        let logical_startup = request_slot + all_logical_tables + absent_bytes;
        let priced_startup = startup_state_bytes_with_priced_tables(
            logical_startup,
            metal,
            &all_allocs,
            metal_round,
        )
        .unwrap();
        let rounding_delta = all_priced_tables - all_logical_tables;
        assert_eq!(priced_startup - logical_startup, rounding_delta);
        assert_eq!(
            rounding_delta,
            (16_384 - 4_096) + (4_096_000 - 4_091_904) + (16_384 - 8_192)
        );
    }
}

pub(crate) fn enumerate_table_allocations(
    target_state: &StateStorePlan,
    head_state: Option<&StateStorePlan>,
) -> Result<Vec<u64>, String> {
    let mut allocs = target_state.table_allocations()?;
    if let Some(head) = head_state {
        allocs.extend(head.table_allocations()?);
    }
    Ok(allocs)
}

pub fn price_table_allocations(
    executor: &seismic::Executor,
    allocs: &[u64],
    backing_bytes: impl Fn(u64) -> u64,
) -> Result<u64, String> {
    let backed = allocs.iter().try_fold(0u64, |total, &bytes| {
        total
            .checked_add(backing_bytes(bytes))
            .ok_or_else(|| "state table charge overflows".to_owned())
    })?;
    let claimed = crate::device_claim_bytes_for_allocations(executor, allocs.iter().copied(), None)?;
    Ok(backed.max(claimed))
}

pub fn startup_state_bytes_with_priced_tables(
    logical_startup: u64,
    executor: &seismic::Executor,
    allocs: &[u64],
    backing_bytes: impl Fn(u64) -> u64,
) -> Result<u64, String> {
    let logical_tables = allocs.iter().try_fold(0u64, |total, &bytes| {
        total
            .checked_add(bytes)
            .ok_or_else(|| "state table charge overflows".to_owned())
    })?;
    let priced_tables = price_table_allocations(executor, allocs, backing_bytes)?;
    logical_startup
        .checked_sub(logical_tables)
        .ok_or_else(|| "startup state bytes smaller than logical address tables".to_owned())?
        .checked_add(priced_tables)
        .ok_or_else(|| "startup state bytes overflow with device-priced tables".to_owned())
}

/// History bytes per token of context: the rows of every Token domain, and
/// a `rate`-th of every Block domain's (rounded up). Window domains hold a
/// bounded number of rows whatever the context (see
/// `magnitude_state::state_bytes`).
pub(super) fn history_row_bytes(domains: &[HistoryDomainLayout]) -> Result<u64, String> {
    domains
        .iter()
        .try_fold(0u64, |total, domain| {
            let row_bytes = domain.row_bytes().map_err(|error| error.to_string())?;
            // A Block domain keeps a row per `rate` tokens.
            let bytes = match domain.kind() {
                HistoryDomainKind::Token => row_bytes,
                HistoryDomainKind::Block { rate } => row_bytes.div_ceil(rate as u64),
                HistoryDomainKind::Window { .. } | HistoryDomainKind::Shared { .. } => 0,
            };
            total
                .checked_add(bytes)
                .ok_or_else(|| "history row byte count overflow".into())
        })
}

pub(super) fn recurrent_bank_bytes(components: &[ComponentSpec]) -> Result<u64, String> {
    components.iter().try_fold(0u64, |total, component| {
        let bytes = u64::try_from(component.bytes()?)
            .map_err(|_| "recurrent component bytes exceed u64")?;
        total
            .checked_add(bytes)
            .ok_or_else(|| "recurrent bank byte count overflow".into())
    })
}
