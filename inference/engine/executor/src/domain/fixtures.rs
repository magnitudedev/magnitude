//! A controlled execution domain over the planning fixture's model: its
//! family (`TestFamily`) submits no device work but completes as a test says,
//! and may hold a fake elastic expert bank (`FakeBank`). Built for the
//! domain's tests and, under the `fixtures` feature, for the tests of the
//! service owner above it.

use super::*;
use crate::{
    AttestedPrograms, ComponentSelection, ExecutionPath, ExecutionPlanner, PlannedMethod,
    ResourceAllocator, ResourceCapacity, ResourceLimits, ResourcePlanner, TargetLaunchCore,
    completion::CompletionWake,
    platform,
    programs::{
        CompletedHeadWork, CompletedVisionWork, CompletedWork, ProgramSubmission, ReadySubmission,
    },
    test_support::available,
};
use magnitude_artifacts::PackageManifest;
use magnitude_family_contracts::FamilyId;
use magnitude_state::KvCodec;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

pub mod loaded;

/// The machine as a test's reader reads it: the device's status and host
/// RAM's sample as first read, moved only by what the fixture's own ledgers
/// allocated since (the process's one count of its memory) and by what
/// another program holds ([`Press`]): the supply host RAM and each grant
/// have left falls by what the fixture takes of their store and rises by
/// what it gives back. No other process's drift enters what a test decides,
/// nor another test's (each fixture opens its own device and ledgers, and
/// tests run side by side in one process, on one GPU), and a release the
/// fixture makes (a bank's shrink) is room the next reading sees.
struct StillHost {
    topology: std::sync::Arc<seismic::DeviceTopology>,
    first: seismic::Status,
    first_grant: Option<seismic::memory::Grant>,
    /// The fixture's ledgers, once opened ([`fixture_ledgers`]): until then
    /// the fixture has allocated nothing.
    ledgers: std::cell::OnceCell<crate::memory::ledger::DeviceLedgers>,
    pressed: Pressed,
    clock: TestClock,
    ticks: std::cell::Cell<u64>,
}

/// No lag: every change of the process's shows in the next reading.
pub(crate) const NO_LAG: seismic::Lag = seismic::Lag {
    release: std::time::Duration::ZERO,
    growth: std::time::Duration::ZERO,
};

/// What other programs hold of each store, as a test presses it, and whether
/// a hold change is owed a pressure reading.
#[derive(Clone, Default)]
pub(crate) struct Pressed {
    holds: Rc<std::cell::RefCell<BTreeMap<seismic::StoreId, u64>>>,
    event: Rc<std::cell::Cell<bool>>,
}

/// Another program's hold on the store of a fixture's device storage
/// ([`press`]), which the fixture's readings read as the machine's: the
/// room left there falls by what it takes, and rises back as it lets go.
pub struct Press {
    store: seismic::StoreId,
    pressed: Pressed,
}

impl Press {
    /// Bytes currently held by this synthetic other program on top of the
    /// fixture's baseline host snapshot.
    pub fn held(&self) -> u64 {
        self.pressed.holds.borrow().get(&self.store).copied().unwrap_or(0)
    }

    /// Hold `bytes` of the store from now, in place of what it held.
    pub fn take(&self, bytes: u64) {
        self.pressed.holds.borrow_mut().insert(self.store, bytes);
        self.pressed.event.set(true);
    }

    /// Hold nothing of the store from now.
    pub fn release(&self) {
        self.pressed.holds.borrow_mut().remove(&self.store);
        self.pressed.event.set(true);
    }
}

/// A hold on the store of `domain`'s device storage ([`Press`]).
pub fn press(domain: &ExecutorDomain<TestFamily>) -> Press {
    let store = domain.store_of(seismic::Contract::DeviceOnly).expect("the device's storage lies in a store");
    Press { store, pressed: domain.family.pressed.clone() }
}

/// The time a fixture's reader reads memory at (`StatusReading::now`): the
/// time since the fixture opened that the test's owner reads memory at
/// ([`Self::set`]), as the live machine's readings carry the monotonic
/// time the owner counts. It stands still until a test moves it.
#[derive(Clone)]
pub struct TestClock {
    opened: std::time::Instant,
    state: Arc<Mutex<(std::time::Duration, Option<std::time::Instant>)>>,
}

impl TestClock {
    fn new() -> Self {
        Self {
            opened: std::time::Instant::now(),
            state: Arc::new(Mutex::new((std::time::Duration::ZERO, None))),
        }
    }

    /// The owner's time now, `since_ns` since the fixture opened.
    pub fn set(&self, since_ns: u64) {
        self.state.lock().unwrap().0 = std::time::Duration::from_nanos(since_ns);
    }

    fn advance_sample(&self) -> std::time::Instant {
        let mut state = self.state.lock().unwrap();
        let clock_now = self.opened + state.0;
        let stamp = match state.1 {
            None => clock_now,
            Some(previous) => {
                let step = previous + std::time::Duration::from_millis(1);
                if clock_now > step { clock_now } else { step }
            }
        };
        state.1 = Some(stamp);
        stamp
    }

    fn now(&self) -> std::time::Instant {
        let state = self.state.lock().unwrap();
        let clock_now = self.opened + state.0;
        match state.1 {
            None => clock_now,
            Some(previous) => clock_now.max(previous),
        }
    }
}

/// The clock `domain`'s reader reads memory at ([`TestClock`]).
pub fn clock(domain: &ExecutorDomain<TestFamily>) -> TestClock {
    domain.family.clock.clone()
}

impl StillHost {
    fn of(catalog: seismic::Devices, device: &seismic::Device, pressed: Pressed, clock: TestClock) -> Self {
        let first_grant = device.reconcile_driver_memory();
        let mut first = catalog.device_status(device);
        // Normalize host RAM to a quiet, lag-free machine state so deterministic
        // fixture tests never inherit transient live-machine swap/pressure or
        // unmonitored-Linux withheld clean_cache splitting usable supply.
        let monitored = first.sample.host.harm.is_some() || first.sample.host.pressure.is_some();
        let usable = first.sample.host.supply.free_beyond_target.max(0).unsigned_abs()
            + if monitored { first.sample.host.supply.clean_cache } else { 0 };
        first.sample.host.supply = seismic::Supply {
            free_beyond_target: i64::try_from(usable).expect("host RAM's bytes fit i64"),
            clean_cache: 0,
            cold_reclaimable: 0,
        };
        first.sample.host.total = first.sample.host.total.max(usable);
        first.sample.host.lag = NO_LAG;
        first.sample.host.counted.lag = std::time::Duration::ZERO;
        if first.sample.host.harm.is_some() {
            first.sample.host.harm = Some(seismic::Harm { machine: 0, own: 0 });
        }
        if first.sample.host.own_reclaimed.is_some() {
            first.sample.host.own_reclaimed = Some(seismic::OwnReclaimed::NONE);
        }
        if first.sample.host.pressure.is_some() {
            first.sample.host.pressure = Some(seismic::PressureLevel::Normal);
        }
        Self {
            topology: catalog.topology(),
            first,
            first_grant,
            ledgers: std::cell::OnceCell::new(),
            pressed,
            clock,
            ticks: std::cell::Cell::new(0),
        }
    }

    /// Advance and record the monotonic instant of the next sample so
    /// consecutive samples always advance even when `TestClock` stands still,
    /// while respecting explicit `TestClock::set` jumps.
    fn next_stamp(&self) -> std::time::Instant {
        let tick = self.ticks.get();
        self.ticks.set(tick + 1);
        self.clock.advance_sample()
    }

    /// What the fixture moved of `store` since the first reading: what its
    /// ledger there allocated, and what another program holds of it now.
    fn taken(&self, store: seismic::StoreId) -> u64 {
        let identity = self.topology.store_identity(store).expect("a read store belongs to its topology");
        let own = self.ledgers.get().and_then(|ledgers| ledgers.keeping(&identity)).map_or(0, |ledger| ledger.estimate().allocated());
        own + self.pressed.holds.borrow().get(&store).copied().unwrap_or(0)
    }

    /// Of what the fixture moved of `store`, what the OS's wire count shows:
    /// what its ledger there wires, and what another program holds of it now.
    fn taken_wired(&self, store: seismic::StoreId) -> u64 {
        let identity = self.topology.store_identity(store).expect("a read store belongs to its topology");
        let own = self.ledgers.get().and_then(|ledgers| ledgers.keeping(&identity)).map_or(0, |ledger| ledger.wired());
        own + self.pressed.holds.borrow().get(&store).copied().unwrap_or(0)
    }

}

impl StatusReading for StillHost {
    fn status(&self, _: &seismic::Device) -> seismic::Status {
        let seismic::Status { mut sample, mut runtime } = self.first.clone();
        let stamp = self.clock.now();
        sample.host.at = stamp;
        sample.host.counted.at = stamp;
        let host_ram = self.topology.host_ram().id();
        // Host RAM as first read (free memory alone, [`Self::of`]), its
        // free memory less what the fixture took: below the OS's target
        // where it took more.
        let taken = i64::try_from(self.taken(host_ram)).expect("host RAM's bytes fit i64");
        sample.host.supply.free_beyond_target -= taken;
        if let Some(wired) = &mut sample.host.wired {
            wired.wire_count = wired.wire_count.saturating_add(self.taken_wired(host_ram));
        }
        for (path, grant) in sample.grants.iter_mut().chain(runtime.grants.iter_mut()) {
            if let Ok(grant) = grant {
                let store = self.topology.access_path(*path).expect("a read grant's path belongs to its topology").store();
                grant.value = grant.value.saturating_sub(self.taken(store));
            }
        }
        seismic::Status { sample, runtime }
    }

    fn reconcile(&self, device: &seismic::Device) -> Option<seismic::memory::Grant> {
        let _ = device.reconcile_driver_memory();
        self.first_grant.map(|grant| {
            let taken = self.taken(device.device_store());
            seismic::memory::Grant {
                left: grant.left.saturating_sub(taken),
                device_local_left: grant.device_local_left.map(|v| v.saturating_sub(taken)),
                max_block_left: grant.max_block_left.map(|v| v.saturating_sub(taken)),
            }
        })
    }

    fn now(&self) -> std::time::Instant {
        self.next_stamp()
    }

    fn take_pressure(&self) -> bool {
        self.pressed.event.replace(false)
    }
}

/// The planning fixture's model (the smallest geometry every native kernel
/// admits) with an 8-token context.
pub fn tiny_definition() -> ModelDefinition {
    let mut definition = crate::planning::fixtures::fixture_definition();
    definition.family = FamilyId("controlled-target-domain".into());
    definition.decoder.context_limit = 8;
    definition
}

pub fn tiny_manifest(definition: &ModelDefinition) -> PackageManifest {
    crate::planning::fixtures::fixture_manifest(definition)
}

pub type Fixture = (Box<ExecutorDomain<TestFamily>>, StateBindings);

thread_local! {
    /// The stored-table reads the next target submission's output carries:
    /// a test sets them to inject a step's table reads.
    pub static STORED_READS: std::cell::RefCell<Vec<crate::programs::StoredRead>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// The expert bank steps successive target submissions' outputs carry: a
    /// test pushes entries (`None` skips a submission) to inject a step's
    /// expert reads.
    pub static EXPERT_STEPS: std::cell::RefCell<std::collections::VecDeque<Option<crate::experts::ExpertStep>>> =
        const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
    /// `Some(0)` rejects the next target submission, which then records
    /// how many launches its rejected chain returned.
    pub static REJECTED: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// `Some((remaining, required, available))` refuses the next `remaining`
    /// target submissions with `SubmitError::from_call(AllocationCapacity { required, available })`
    /// and tracks total observed attempts in `CAPACITY_ATTEMPTS`.
    pub static CAPACITY_REFUSALS: std::cell::Cell<Option<(usize, u64, u64)>> =
        const { std::cell::Cell::new(None) };
    pub static CAPACITY_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub fn fixture(control: Option<PendingControl>) -> Fixture {
    fixture_with(control, false, false)
}

/// A spare head store of 16-wide F32 rows of the head's block
/// (`LayerRef::Head(0)`, the history a head launch appends): 64 rows per
/// 64 KiB slab, 8192 rows, one slab backed, its slabs granules of `pool`. It
/// grows independently of the target model.
fn spare_head_store(charges: &seismic::Charges, pool: seismic::Pool) -> StoreBindings {
    use magnitude_state::{
        BankCapacity, CodecSpec, ComponentDescriptor, HistoryDomainLayout, HistoryDomainPlan,
        LayerRef,
    };
    StateStore::new(
        charges,
        pool,
        8192,
        8192,
        vec![HistoryDomainPlan {
            layout: HistoryDomainLayout::Token {
                components: vec![
                    ComponentDescriptor::new(
                        LayerRef::Head(0),
                        CodecSpec::dense(seismic::DType::F32, 16, 16),
                        1,
                    )
                    .unwrap(),
                ],
            },
            logical_rows: 8192,
        }],
        vec![],
        BankCapacity {
            active: 4,
            in_flight: 4,
            retained: 0,
        },
    )
    .unwrap()
    .1
}

pub fn fixture_with(control: Option<PendingControl>, lookahead: bool, head: bool) -> Fixture {
    fixture_on(control, lookahead, head, platform::DeviceRequest::Automatic)
}

pub fn fixture_on(
    control: Option<PendingControl>,
    lookahead: bool,
    head: bool,
    device_request: platform::DeviceRequest,
) -> Fixture {
    fixture_of(tiny_definition(), limits(2, 1, lookahead), control, head, device_request)
}

/// Launches of up to `rows` rows, in chains of up to `chain_capacity`
/// launches, `lookahead` or not, exporting no logits.
pub fn limits(rows: usize, chain_capacity: usize, lookahead: bool) -> ResourceLimits {
    ResourceLimits {
        max_launch_rows: rows,
        max_prefill_rows: rows,
        max_launch_slots: 2,
        max_selected_rows: 2,
        max_drafting_slots: 2,
        exported_logits_rows: 0,
        max_images_per_request: magnitude_artifacts::MAX_IMAGES_PER_REQUEST,
        max_image_cells: 0,
        lookahead,
        chain_capacity: std::num::NonZeroUsize::new(chain_capacity).unwrap(),
        conversations: std::num::NonZeroUsize::MIN,
    }
}

/// A domain over `definition` within `limits`, on the device `device_request`
/// selects: one every host has (the CPU, or the device `Automatic`
/// prefers), so discovery, selection and opening each succeed or the test
/// fails.
pub fn fixture_of(
    definition: ModelDefinition,
    limits: ResourceLimits,
    control: Option<PendingControl>,
    head: bool,
    device_request: platform::DeviceRequest,
) -> Fixture {
    let manifest = tiny_manifest(&definition);
    fixture_over(definition, manifest, limits, PlannedMethod::Plain, control, head, device_request)
}

/// [`fixture_of`] over `manifest`'s stored weights, planned for `method`. A
/// method that drafts plans `definition`'s head, and its head store is the
/// plan's (none for a head reading the target's history); `head` adds a
/// spare head store to a load that drafts nothing.
pub fn fixture_over(
    definition: ModelDefinition,
    manifest: PackageManifest,
    limits: ResourceLimits,
    method: PlannedMethod,
    control: Option<PendingControl>,
    head: bool,
    device_request: platform::DeviceRequest,
) -> Fixture {
    fixture_over_with_state_block_granules(definition, manifest, limits, method, control, head, device_request, 1)
}

/// Request the CPU backend without exposing `seismic::BackendName` across the
/// scheduler's crate boundary.
pub fn cpu_device() -> platform::DeviceRequest {
    platform::DeviceRequest::Backend(seismic::BackendName::Cpu)
}

/// [`fixture_of`] whose state pool packs at least `min_state_block_granules`
/// granules into each block (reproducing GPU multi-granule pool blocks on any
/// backend, including CPU).
pub fn fixture_with_state_block_granules(
    definition: ModelDefinition,
    limits: ResourceLimits,
    device_request: platform::DeviceRequest,
    min_state_block_granules: u64,
) -> Fixture {
    let manifest = tiny_manifest(&definition);
    fixture_over_with_state_block_granules(
        definition,
        manifest,
        limits,
        PlannedMethod::Plain,
        None,
        false,
        device_request,
        min_state_block_granules,
    )
}

/// Build a minimal 1-block routed MoE `GeneralRouted` (`shared = None`)
/// operator at `hidden` width with `experts = 16`, `selected = 2`,
/// `intermediate = 64` (fast to prepare on CPU in debug tests).
fn tiny_routed_op(hidden: u64, prefix: &str) -> magnitude_family_contracts::Operator {
    tiny_routed_op_shaped(hidden, prefix, 16, 2, 64)
}

fn tiny_routed_op_shaped(
    hidden: u64,
    prefix: &str,
    experts: u64,
    selected: u64,
    intermediate: u64,
) -> magnitude_family_contracts::Operator {
    use magnitude_family_contracts::{
        ActivationFunction, ExpertSelection, FeedForwardUp, Operator, RouteNormalization,
        RoutedFfn, Router, RouterInput, ScoreFunction, WeightDescriptor,
    };
    Operator::RoutedFfn(Box::new(RoutedFfn {
        experts,
        selected,
        intermediate,
        routed_input: None,
        router: Router {
            weight: WeightDescriptor::stored(format!("{prefix}.ffn_gate_inp"), [experts, hidden]),
            input: RouterInput::Operator,
            score: ScoreFunction::Softmax,
            selection: ExpertSelection::TopK {
                bias: None,
                bias_space: magnitude_family_contracts::RouterBiasSpace::Score,
            },
            media_bias: None,
            normalization: RouteNormalization::Sum,
            scale: 1.0,
        },
        expert_up: FeedForwardUp::Gated {
            activation: ActivationFunction::Silu,
            limit: None,
            gate: WeightDescriptor::stored(
                format!("{prefix}.ffn_gate_exps"),
                [experts, intermediate, hidden],
            ),
            up: WeightDescriptor::stored(
                format!("{prefix}.ffn_up_exps"),
                [experts, intermediate, hidden],
            ),
        },
        expert_down: WeightDescriptor::stored(
            format!("{prefix}.ffn_down_exps"),
            [experts, hidden, intermediate],
        ),
        expert_scale: None,
        expert_output_norm: None,
        input_basis: None,
        latent: None,
        shared: None,
    }))
}

fn tiny_routed_definition() -> ModelDefinition {
    let mut definition = tiny_definition();
    let hidden = definition.decoder.hidden;
    definition.decoder.blocks[0].sublayers[1].op = tiny_routed_op(hidden, "blk.0");
    definition
}

/// A separate-draft (DSpark) fixture whose draft routed MoE layers stream
/// through the expert bank (`domain.draft_has_bank() == true`) with
/// `BlockLayout::AnchorFirst` (`block_rows(proposals) == proposals.max(2)`).
pub fn banked_dspark_fixture(limits: ResourceLimits, proposals: u8) -> Fixture {
    use crate::planning::fixtures::streamed_experts_manifest;
    use magnitude_family_contracts::{
        BlockAttention, BlockLayout, DraftDefinition, DraftEmbedding, DraftFusion, DraftMask,
        DraftMethod, InputNorm, OutputForm, ResidualForm, RmsNorm, TapPoint, WeightDescriptor,
    };
    let mut definition = tiny_routed_definition();
    let hidden = definition.decoder.hidden;
    let norm = |name: &str| RmsNorm {
        weight: WeightDescriptor::stored(name, [hidden]),
        epsilon: 1e-6,
    };
    let mut draft_block = definition.decoder.blocks[0].clone();
    draft_block.sublayers[0].input = InputNorm::Rms(norm("draft_attn_norm"));
    draft_block.sublayers[0].output = OutputForm::Residual;
    draft_block.sublayers[1].input = InputNorm::Rms(norm("draft_ffn_norm"));
    draft_block.sublayers[1].output = OutputForm::Residual;
    draft_block.sublayers[1].op = tiny_routed_op(hidden, "draft.blk.0");
    definition.draft = Some(DraftDefinition {
        method: DraftMethod::DFlash,
        convolutions: None,
        taps: vec![TapPoint::Exit],
        fusion: DraftFusion::Linear {
            projection: WeightDescriptor::stored("draft_fusion", [hidden, hidden]),
            norm: norm("draft_fusion_norm"),
        },
        context_projections: None,
        embedding: DraftEmbedding::Target,
        output: None,
        embedding_scale: 1.0,
        residual: ResidualForm::Single,
        blocks: vec![draft_block],
        block_attention: vec![BlockAttention::Bidirectional],
        output_norm: norm("draft_output_norm"),
        logit_softcap: None,
        block_size: u64::from(proposals).max(2),
        mask: DraftMask::Token(crate::TokenId(0)),
        layout: BlockLayout::AnchorFirst,
        input_basis: None,
    });
    definition.validate().unwrap();
    let mut manifest = streamed_experts_manifest(&definition);
    attach_draft_manifest(&definition, &mut manifest, true);
    let method = PlannedMethod::DFlash {
        proposals,
        widths: crate::DraftWidths::Adaptive,
    };
    plan_only_fixture(
        definition,
        manifest,
        limits,
        method,
        Some(32),
    )
}

fn attach_draft_manifest(
    definition: &ModelDefinition,
    manifest: &mut PackageManifest,
    q4_experts: bool,
) {
    let draft = definition.draft.as_ref().expect("draft definition present");
    let mut offset = 0u64;
    let tensors = crate::operators::draft::fusion_weights(draft)
        .into_iter()
        .chain(crate::operators::draft::draft_weights(draft).unwrap())
        .map(|(role, descriptor)| {
            let is_expert = q4_experts
                && matches!(
                    role.kind,
                    magnitude_family_contracts::WeightKind::ExpertGate
                        | magnitude_family_contracts::WeightKind::ExpertUp
                        | magnitude_family_contracts::WeightKind::ExpertDown
                );
            let elements: u64 = descriptor.shape.iter().product();
            let (encoding, nbytes) = if is_expert {
                (magnitude_artifacts::gguf::Encoding::Q4_0, (elements / 32) * 18)
            } else {
                (magnitude_artifacts::gguf::Encoding::F16, elements * 2)
            };
            let tensor = magnitude_artifacts::gguf::TensorDescriptor {
                name: descriptor.name.clone(),
                shape: descriptor.shape.clone(),
                encoding,
                offset,
                nbytes,
            };
            offset += nbytes;
            tensor
        })
        .collect();
    manifest.draft = Some(magnitude_artifacts::ComponentManifest {
        files: vec![magnitude_artifacts::ComponentFile {
            path: "draft-fixture.gguf".into(),
            size: offset,
        }],
        identity: magnitude_artifacts::ArtifactIdentity([9; 32]),
        tensors,
    });
}

/// An unbanked separate-draft (DFlash) fixture with `BlockLayout::MaskSlots`
/// (`block_rows(proposals) == proposals + 1`).
pub fn unbanked_dflash_fixture(limits: ResourceLimits, proposals: u8) -> Fixture {
    use magnitude_family_contracts::{
        BlockAttention, BlockLayout, DraftDefinition, DraftEmbedding, DraftFusion, DraftMask,
        DraftMethod, ResidualForm, RmsNorm, TapPoint, WeightDescriptor,
    };
    let mut definition = tiny_definition();
    let hidden = definition.decoder.hidden;
    let norm = |name: &str| RmsNorm {
        weight: WeightDescriptor::stored(name, [hidden]),
        epsilon: 1e-6,
    };
    definition.draft = Some(DraftDefinition {
        method: DraftMethod::DFlash,
        convolutions: None,
        taps: vec![TapPoint::Exit],
        fusion: DraftFusion::Linear {
            projection: WeightDescriptor::stored("draft_fusion", [hidden, hidden]),
            norm: norm("draft_fusion_norm"),
        },
        context_projections: None,
        embedding: DraftEmbedding::Target,
        output: None,
        embedding_scale: 1.0,
        residual: ResidualForm::Single,
        blocks: definition.decoder.blocks.clone(),
        block_attention: vec![BlockAttention::Bidirectional],
        output_norm: norm("draft_output_norm"),
        logit_softcap: None,
        block_size: u64::from(proposals) + 1,
        mask: DraftMask::Token(crate::TokenId(0)),
        layout: BlockLayout::MaskSlots,
        input_basis: None,
    });
    definition.validate().unwrap();
    let mut manifest = crate::planning::fixtures::stored_table_manifest(&definition);
    attach_draft_manifest(&definition, &mut manifest, false);
    let method = PlannedMethod::DFlash {
        proposals,
        widths: crate::DraftWidths::Adaptive,
    };
    plan_only_fixture(
        definition,
        manifest,
        limits,
        method,
        None,
    )
}

/// An embedded causal MTP head fixture whose routed `HeadSublayer` streams
/// through the expert bank (`domain.head_has_bank() == true`).
pub fn banked_mtp_fixture(limits: ResourceLimits, proposals: u8) -> Fixture {
    use crate::planning::fixtures::{relaid_manifest, streamed_experts_manifest, with_mtp_head};
    let mut definition = with_mtp_head(tiny_routed_definition());
    let hidden = definition.decoder.hidden;
    definition.head.as_mut().unwrap().blocks[0].blocks[0].sublayers[1].op =
        tiny_routed_op(hidden, "head.blk.0");
    definition.validate().unwrap();
    let head_stacks = vec![
        "head.blk.0.ffn_gate_exps".to_owned(),
        "head.blk.0.ffn_up_exps".to_owned(),
        "head.blk.0.ffn_down_exps".to_owned(),
    ];
    let manifest = relaid_manifest(
        streamed_experts_manifest(&definition),
        &head_stacks,
        magnitude_artifacts::gguf::Encoding::Q4_0,
        18,
    );
    let method = PlannedMethod::Mtp {
        greedy_proposals: proposals,
        sampled_proposals: proposals,
        widths: crate::DraftWidths::Adaptive,
    };
    plan_only_fixture(
        definition,
        manifest,
        limits,
        method,
        Some(32),
    )
}

/// Fast sub-second multi-layer routed-MoE fixture carrying a real
/// [`crate::ExpertBankPlan`] (`domain.expert_bank_plan().is_some()`) and a
/// `FakeBank` with `floor + slots_above_floor` VRAM slots (strictly partial)
/// and full warm `HostTier::Linked` host slots (`host_slots == max_slots`).
/// Compiles only 2-row `tiny_definition()` (no large-context Cranelift JIT),
/// while planning the routed model at `context_limit`.
#[cfg(test)]
pub fn banked_routed_fixture(
    context_limit: u64,
    layers: u64,
    experts_per_layer: u64,
    slots_above_floor: u64,
) -> Fixture {
    use crate::planning::fixtures::{RoutedShape, routed_fixture_definition, streamed_experts_manifest};
    let mut definition = routed_fixture_definition(RoutedShape {
        layers,
        experts: experts_per_layer,
        selected: 2,
        hidden: 256,
        intermediate: 512,
    });
    definition.decoder.context_limit = context_limit;
    definition.validate().unwrap();
    let manifest = streamed_experts_manifest(&definition);
    let base = plan_only_fixture_with_bank(
        definition,
        manifest,
        self::limits(512, 1, false),
        PlannedMethod::Plain,
        Some((slots_above_floor, 0, 0, true)),
    );
    let (slots, max_slots, host_slots) = {
        let plan = base
            .0
            .expert_bank_plan()
            .expect("banked_routed_fixture carries an ExpertBankPlan");
        (plan.slots, plan.max_slots(), plan.host_slots)
    };
    let (mut domain, bindings) = with_bank(base, seismic::BackendName::Cpu, max_slots, slots);
    domain.with_family_mut(|f| {
        if let Some(bank) = f.bank.as_mut() {
            bank.streamed_shape = Some((layers as usize, experts_per_layer));
            if host_slots > 0 {
                bank.host
                    .store(host_slots, std::sync::atomic::Ordering::Release);
            }
        }
    });
    (domain, bindings)
}

/// Like [`banked_routed_fixture`], with an adaptive MTP drafter head planned so
/// tests exercise both a real [`crate::ExpertBankPlan`] (including
/// `prefill_idle_class_bytes`) and runtime drafter yield/restore.
#[cfg(test)]
pub fn banked_routed_drafted_fixture(
    context_limit: u64,
    layers: u64,
    experts_per_layer: u64,
    slots_above_floor: u64,
) -> Fixture {
    use crate::planning::fixtures::{
        RoutedShape, routed_fixture_definition, streamed_experts_manifest, with_mtp_head,
    };
    let mut definition = with_mtp_head(routed_fixture_definition(RoutedShape {
        layers,
        experts: experts_per_layer,
        selected: 2,
        hidden: 256,
        intermediate: 512,
    }));
    definition.decoder.context_limit = context_limit;
    definition.validate().unwrap();
    let manifest = streamed_experts_manifest(&definition);
    let method = PlannedMethod::Mtp {
        greedy_proposals: 1,
        sampled_proposals: 1,
        widths: crate::DraftWidths::Adaptive,
    };
    let base = plan_only_fixture_with_bank(
        definition,
        manifest,
        self::limits(512, 1, false),
        method,
        Some((slots_above_floor, 0, 0, true)),
    );
    let (slots, max_slots, host_slots) = {
        let plan = base
            .0
            .expert_bank_plan()
            .expect("banked_routed_drafted_fixture carries an ExpertBankPlan");
        (plan.slots, plan.max_slots(), plan.host_slots)
    };
    let (mut domain, bindings) = with_bank(base, seismic::BackendName::Cpu, max_slots, slots);
    domain.with_family_mut(|f| {
        if let Some(bank) = f.bank.as_mut() {
            bank.streamed_shape = Some((layers as usize, experts_per_layer));
            if host_slots > 0 {
                bank.host
                    .store(host_slots, std::sync::atomic::Ordering::Release);
            }
        }
    });
    (domain, bindings)
}

/// A lightweight `TestFamily` fixture that prepares its dummy `AttestedPrograms`
/// from `tiny_definition()` (`Plain`, `max_launch_rows = 2`, sub-second in debug
/// builds) while planning `ExecutionPlan` (policy, limits, method, load plan,
/// expert bank, and `ModelDefinition`) from the caller's real `definition` and
/// `manifest`. Suitable for testing `ExecutorDomain` policy/grouping logic
/// (`shares_launch`, `scheduler::domain::group`) without compiling MoE or wide
/// drafter kernels in debug mode.
fn plan_only_fixture(
    definition: ModelDefinition,
    manifest: PackageManifest,
    limits: ResourceLimits,
    method: PlannedMethod,
    bank_slots: Option<u64>,
) -> Fixture {
    plan_only_fixture_with_bank(
        definition,
        manifest,
        limits,
        method,
        bank_slots.map(|slots| (slots, slots, 0, false)),
    )
}

fn plan_only_fixture_with_bank(
    definition: ModelDefinition,
    manifest: PackageManifest,
    limits: ResourceLimits,
    method: PlannedMethod,
    bank_spec: Option<(u64, u64, u64, bool)>,
) -> Fixture {
    let device_request = platform::DeviceRequest::Backend(seismic::BackendName::Cpu);
    let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
    let release = platform::ReleaseRate::of_machine(None);
    let selected = platform::select_device(&catalog, ExecutionPath::Native, device_request, &release)
        .unwrap_or_else(|error| panic!("{device_request} selects a device: {error}"));
    let device = Rc::new(
        crate::test_support::open(&catalog, catalog.resolve(selected.info.selector()).unwrap())
            .unwrap_or_else(|error| panic!("the selected device opens: {error}")),
    );
    let capacity_bytes = ResourceCapacity {
        domain_bytes: crate::MemoryBudget::of_selected_stable(&selected)
            .unwrap()
            .capacity()
            .min(512 * 1024 * 1024),
        tensor_operations: crate::TensorOperations::of(selected.info.forms_tensor_operations()),
        allocations: seismic::NativeAllocations::EXACT,
    };

    // Prepare minimal dummy programs and resource plan from `tiny_definition()`
    // so debug-mode Cranelift compilation stays sub-second.
    let base_definition = tiny_definition();
    let base_manifest = tiny_manifest(&base_definition);
    let base_limits = self::limits(2, 1, false);
    let base_draft = ExecutionPlanner::prepare(
        &selected,
        &base_manifest,
        &base_definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        ExecutionPath::Native,
        PlannedMethod::Plain,
        KvCodec::Dense,
        base_limits,
    )
    .unwrap();
    let base_state = ResourcePlanner::state_plan(
        &base_definition,
        base_draft.load(),
        base_draft.policy().method(),
        KvCodec::Dense,
        base_limits,
        capacity_bytes,
    )
    .unwrap();
    let mut programs = AttestedPrograms::prepare_draft(
        &base_draft,
        &seismic::Charges::tally(&device),
        crate::TuningContext {
            definition: &base_definition,
            weights: &crate::ZeroTuningWeights,
            observer: &crate::UnreportedTuning,
            cache: None,
            numerical_profile: crate::ResolvedNumericalProfile::standard(),
            settings: crate::TuningSettings::STANDARD,
        },
        crate::UnpreparedUnits::ServeDefaults,
    )
    .unwrap();
    let target_graphs = programs
        .prepare_target_graphs(
            &device,
            base_draft.load(),
            &base_definition.decoder,
            &base_state,
            base_draft.programs().target(),
            base_limits,
            base_draft.load().pass(base_limits),
            &seismic::Workers::new(1),
        )
        .unwrap();
    let target_readout_graphs = programs
        .prepare_target_readout_graphs(&device, base_draft.load(), &base_definition.decoder, base_limits)
        .unwrap();
    programs
        .prepare_auxiliary_graphs(
            &device,
            base_draft.load(),
            &base_definition,
            base_draft.programs(),
            &base_state,
            base_limits,
            PlannedMethod::Plain,
        )
        .unwrap();
    let resources_plan = ResourcePlanner::plan_with_state(
        base_state,
        &target_graphs,
        &target_readout_graphs,
        programs.drafter_graphs(),
        None,
        programs.state_graphs().unwrap(),
    )
    .unwrap();

    // Plan the caller's actual model/method/limits (and optional expert bank).
    let definition = Rc::new(definition);
    let draft = ExecutionPlanner::prepare(
        &selected,
        &manifest,
        &definition,
        ComponentSelection {
            head: method.drafts(),
            vision: false,
        },
        ExecutionPath::Native,
        method,
        KvCodec::Dense,
        limits,
    )
    .unwrap();
    let draft = match bank_spec {
        Some((slots_or_offset, ceiling, host_slots, offset_from_floor)) => {
            let tier = if offset_from_floor || host_slots > 0 {
                crate::planning::HostTier::Linked
            } else {
                crate::planning::HostTier::Unified(crate::planning::Parking::InKernels)
            };
            let substrate = crate::ExecutionPlanDraft::test_bank_substrate(
                selected.info.backend(),
                tier,
            );
            if offset_from_floor {
                let probe = draft
                    .with_test_bank(&definition, substrate, 1, 1, 0, None)
                    .or_else(|_| {
                        // Compute `max_slots` from routed layer expert counts when
                        // `1` is below `bank.floor()`.
                        let max_experts: u64 = definition
                            .decoder
                            .blocks
                            .iter()
                            .flat_map(|b| b.sublayers.iter())
                            .filter_map(|s| match &s.op {
                                magnitude_family_contracts::Operator::RoutedFfn(r) => Some(r.experts),
                                _ => None,
                            })
                            .max()
                            .unwrap_or(1);
                        draft.with_test_bank(&definition, substrate, max_experts, max_experts, max_experts, None)
                    })
                    .unwrap();
                let plan = probe
                    .load()
                    .expert_bank()
                    .expect("probe has expert bank");
                let max_slots = plan.max_slots();
                let floor = plan.floor();
                let slots = floor.saturating_add(slots_or_offset).min(max_slots);
                draft
                    .with_test_bank(&definition, substrate, slots, max_slots, max_slots, None)
                    .unwrap()
            } else {
                draft
                    .with_test_bank(&definition, substrate, slots_or_offset, ceiling, host_slots, None)
                    .unwrap()
            }
        }
        None => draft,
    };
    let execution = Rc::new(draft.admit(resources_plan).unwrap());
    let id = ResourceDomainId::new("controlled-target-domain").unwrap();
    let (pressed, clock) = (Pressed::default(), TestClock::new());
    let reading = Rc::new(StillHost::of(catalog, &device, pressed.clone(), clock.clone()));
    let ledgers = fixture_ledgers_at(&device, &execution, &*reading, &clock);
    assert!(reading.ledgers.set(ledgers.clone()).is_ok(), "a fixture opens its ledgers once");
    let mut recorded = crate::memory::ledger::Recorded::default();
    let target_plan = execution.resources().target_state();
    let (pool, recurrent_pool) = ledgers
        .open_state_pools_at(
            None,
            &device,
            seismic::Contract::DeviceOnly,
            target_plan.granule,
            target_plan.recurrent_granule,
        )
        .expect("the fixture's device opens its state pool");
    let state_pools = magnitude_state::StatePools {
        history: pool.clone(),
        recurrent: recurrent_pool,
    };
    let scratch = execution.resources().scratch_demand().unwrap();
    let arena = crate::memory::ledger::CommittedKind::Arena;
    let resources = fixture_charged(&device, &ledgers, &mut recorded, arena, scratch, |charges| {
        ResourceAllocator::allocate(
            &execution,
            charges,
            id,
            &target_graphs,
            &target_readout_graphs,
            programs.drafter_graphs(),
            None,
            programs.state_graphs().unwrap(),
            &ledgers,
        )
    })
    .unwrap();
    let target_state = execution.resources().target_state();
    let request_slot = request_slot(&ledgers, &device, &execution, 0);
    let tables = crate::memory::ClaimDemand {
        device: target_state.table_bytes().unwrap(),
        ..Default::default()
    };
    let kind = crate::memory::ledger::CommittedKind::StateTables;
    let store = fixture_charged(&device, &ledgers, &mut recorded, kind, tables, |charges| {
        target_state.allocate(charges, state_pools)
    })
    .unwrap();
    let (domain, bindings) = ExecutorDomain::with_family(
        execution,
        definition,
        resources,
        DeviceReader::open(reading.clone(), release, device).unwrap(),
        store,
        None,
        None,
        None,
        TestFamily {
            control: None,
            programs,
            bank: None,
            waiting: usize::MAX,
            optional: None,
            release_group_retired: false,
            prefill_arena_bytes: 0,
            prefill_arena_bytes_per_row: 0,
            holds_prefill_arena: false,
            prefill_arena: std::cell::RefCell::new(None),
            head_bound: std::cell::Cell::new(false),
            pressed,
            clock,
            reading,
        },
        recorded,
        request_slot,
    )
    .expect("the fixture holds its arena");
    settle_ledgers(domain.domain.device(), domain.resources.ledgers(), &*domain.family.reading);
    (domain, bindings)
}

#[allow(clippy::too_many_arguments)]
fn fixture_over_with_state_block_granules(
    definition: ModelDefinition,
    manifest: PackageManifest,
    limits: ResourceLimits,
    method: PlannedMethod,
    control: Option<PendingControl>,
    head: bool,
    device_request: platform::DeviceRequest,
    min_state_block_granules: u64,
) -> Fixture {
    assert!(!(head && method.drafts()), "a drafted fixture's head store is its plan's");
    let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
    let release = platform::ReleaseRate::of_machine(None);
    let selected = platform::select_device(&catalog, ExecutionPath::Native, device_request, &release)
        .unwrap_or_else(|error| panic!("{device_request} selects a device: {error}"));
    let device = Rc::new(
        crate::test_support::open(&catalog, catalog.resolve(selected.info.selector()).unwrap())
            .unwrap_or_else(|error| panic!("the selected device opens: {error}")),
    );
    let definition = Rc::new(definition);
    let capacity_bytes = ResourceCapacity {
        domain_bytes: crate::MemoryBudget::of_selected_stable(&selected).unwrap().capacity().min(512 * 1024 * 1024),
        tensor_operations: crate::TensorOperations::of(selected.info.forms_tensor_operations()),
        allocations: seismic::NativeAllocations::EXACT,
    };
    let draft = ExecutionPlanner::prepare(
        &selected,
        &manifest,
        &definition,
        ComponentSelection {
            head: method.drafts(),
            vision: false,
        },
        ExecutionPath::Native,
        method,
        KvCodec::Dense,
        limits,
    )
    .unwrap();
    let state = ResourcePlanner::state_plan(
        &definition,
        draft.load(),
        draft.policy().method(),
        KvCodec::Dense,
        limits,
        capacity_bytes,
    )
    .unwrap();
    let mut programs = AttestedPrograms::prepare_draft(
        &draft,
        &seismic::Charges::tally(&device),
        crate::TuningContext {
            definition: &definition,
            weights: &crate::ZeroTuningWeights,
            observer: &crate::UnreportedTuning,
            cache: None,
            numerical_profile: crate::ResolvedNumericalProfile::standard(),
            settings: crate::TuningSettings::STANDARD,
        },
        crate::UnpreparedUnits::ServeDefaults,
    )
    .unwrap();
    let target_graphs = programs
        .prepare_target_graphs(
            &device,
            draft.load(),
            &definition.decoder,
            &state,
            draft.programs().target(),
            limits,
            draft.load().pass(limits),
            &seismic::Workers::new(1),
        )
        .unwrap();
    let target_readout_graphs = programs
        .prepare_target_readout_graphs(&device, draft.load(), &definition.decoder, limits)
        .unwrap();
    programs
        .prepare_auxiliary_graphs(
            &device,
            draft.load(),
            &definition,
            draft.programs(),
            &state,
            limits,
            method,
        )
        .unwrap();
    let resources_plan = ResourcePlanner::plan_with_state(
        state,
        &target_graphs,
        &target_readout_graphs,
        programs.drafter_graphs(),
        None,
        programs.state_graphs().unwrap(),
    )
    .unwrap();
    let execution = Rc::new(draft.admit(resources_plan).unwrap());
    let id = ResourceDomainId::new("controlled-target-domain").unwrap();
    let (pressed, clock) = (Pressed::default(), TestClock::new());
    let reading = Rc::new(StillHost::of(catalog, &device, pressed.clone(), clock.clone()));
    let ledgers = fixture_ledgers_at(&device, &execution, &*reading, &clock);
    assert!(reading.ledgers.set(ledgers.clone()).is_ok(), "a fixture opens its ledgers once");
    // What the load allocates as it starts, each allocation charged to its
    // claim as the load's are.
    let mut recorded = crate::memory::ledger::Recorded::default();
    // The state pool(s) as a load opens them: history at `granule`, plus a
    // dedicated recurrent pool when the model has recurrent components.
    let target_plan = execution.resources().target_state();
    let (pool, recurrent_pool) = if min_state_block_granules > 1 {
        let mut allocations = device.native_allocations();
        allocations.least = allocations.least.max(target_plan.granule * min_state_block_granules);
        let pool = ledgers
            .open_pool_with_allocations(
                &device,
                seismic::Contract::DeviceOnly,
                crate::memory::ledger::PoolClass::HistoryState,
                target_plan.granule,
                allocations,
            )
            .expect("the fixture's device opens its multi-granule state pool");
        let recurrent_pool = target_plan.recurrent_granule.map(|recurrent_granule| {
            ledgers
                .open_pool_at(
                    None,
                    &device,
                    seismic::Contract::DeviceOnly,
                    crate::memory::ledger::PoolClass::RecurrentState,
                    recurrent_granule,
                )
                .expect("the fixture's device opens its recurrent state pool")
        });
        (pool, recurrent_pool)
    } else {
        ledgers
            .open_state_pools_at(None, &device, seismic::Contract::DeviceOnly, target_plan.granule, target_plan.recurrent_granule)
            .expect("the fixture's device opens its state pool")
    };
    let state_pools = magnitude_state::StatePools {
        history: pool.clone(),
        recurrent: recurrent_pool,
    };
    let scratch = execution.resources().scratch_demand().unwrap();
    let arena = crate::memory::ledger::CommittedKind::Arena;
    let resources = fixture_charged(&device, &ledgers, &mut recorded, arena, scratch, |charges| {
        ResourceAllocator::allocate(
            &execution,
            charges,
            id,
            &target_graphs,
            &target_readout_graphs,
            programs.drafter_graphs(),
            None,
            programs.state_graphs().unwrap(),
            &ledgers,
        )
    })
    .unwrap();
    let target_state = execution.resources().target_state();
    // A drafted head's tables beside the target's; a spare head store has
    // no plan, and its initial slab and tables are charged as they are made.
    let head_plan = execution.resources().head_state().filter(|_| method.drafts());
    let spare_slab = if head && head_plan.is_none() { target_state.granule } else { 0 };
    // As a load makes its state: one request's opening as its slot, its
    // first slabs granules within it, and its address tables charged to a
    // claim of their own.
    let request_slot = request_slot(&ledgers, &device, &execution, spare_slab);
    let head_tables = head_plan.map_or(0, |state| state.table_bytes().unwrap());
    let tables = crate::memory::ClaimDemand { device: target_state.table_bytes().unwrap() + head_tables, ..Default::default() };
    let kind = crate::memory::ledger::CommittedKind::StateTables;
    let (store, head) = fixture_charged(&device, &ledgers, &mut recorded, kind, tables, |charges| {
        let store = target_state.allocate(charges, state_pools);
        let head = match head_plan {
            Some(state) => Some(state.allocate(charges, pool.clone()).unwrap()),
            None => head.then(|| spare_head_store(charges, pool.clone())),
        };
        (store, head)
    });
    let store = store.unwrap();
    let has_head = head.is_some();
    let (domain, bindings) = ExecutorDomain::with_family(
        execution,
        definition,
        resources,
        DeviceReader::open(reading.clone(), release, device).unwrap(),
        store,
        head,
        None,
        None,
        TestFamily {
            control,
            programs,
            bank: None,
            waiting: usize::MAX,
            optional: None,
            release_group_retired: false,
            prefill_arena_bytes: 0,
            prefill_arena_bytes_per_row: 0,
            holds_prefill_arena: false,
            prefill_arena: std::cell::RefCell::new(None),
            head_bound: std::cell::Cell::new(has_head),
            pressed,
            clock,
            reading,
        },
        recorded,
        request_slot,
    )
    .expect("the fixture holds its arena");
    settle_ledgers(domain.domain.device(), domain.resources.ledgers(), &*domain.family.reading);
    (domain, bindings)
}

/// The request slot a load of `execution` claims on `ledgers` as it starts
/// (`CommittedKind::RequestSlot`): the load's ([`super::request_slot_bytes`]),
/// and `spare` beside it, a spare head store's first slab, which no plan
/// counts and which lies within it.
pub fn request_slot(ledgers: &crate::memory::ledger::DeviceLedgers, device: &seismic::Device, execution: &ExecutionPlan, spare: u64) -> crate::memory::ledger::Claim {
    let slot = crate::memory::ClaimDemand { device: super::request_slot_bytes(execution).unwrap() + spare, ..Default::default() };
    ledgers.changes().change(|keeping| ledgers.claim_request_slot(&keeping.claims(), device, slot)).expect("the fixture's ledgers hold its request slot")
}

/// The bytes a request of `domain`'s load holds once reserved through
/// `rows` rows: their slabs in both its stores
/// (`memory::ledger::LoadShape::state_bytes`).
pub fn reserved_bytes<F: ProgramFamily>(domain: &ExecutorDomain<F>, rows: u64) -> u64 {
    domain.resources.ledgers().device().bytes(&crate::memory::ledger::Need::Request { sequence: RequestId(0), rows })
}

/// The rows a request of `domain`'s load reserves as it opens about to
/// write `rows` rows (`memory::ledger::RequestRows::opening`).
pub fn opening_rows<F: ProgramFamily>(domain: &ExecutorDomain<F>, rows: u64) -> u64 {
    crate::memory::ledger::RequestRows::of(&domain.execution).opening(rows)
}

/// The rows `request`'s reservation holds, none where it holds none.
pub fn reservation_rows<F: ProgramFamily>(domain: &ExecutorDomain<F>, request: RequestId) -> Option<u64> {
    domain.resident(request).map(|resident| resident.claim.rows())
}

/// Switch `domain`'s ledger scope to strict production ownership checking
/// (`Changes::strict`) and attach a claimed boundary `FeatureRef` to `request`,
/// matching `ExecutorDomain::allocate_boundary` for MTP/DFlash models so
/// `domain.resume_state(request)` carries an `OwnedTensor` with live ledger
/// claims.
pub fn strict_claimed_boundary(domain: &mut ExecutorDomain<TestFamily>, request: RequestId) {
    domain.resources.ledgers().changes().strict();
    let boundary = domain.allocate_boundary().expect("boundary allocation fits");
    domain
        .resident_mut(request)
        .expect("request is resident")
        .boundary = Some(boundary);
}

/// `make`, an allocation a load makes as it starts, under its claim of
/// `demand` on `ledgers` as `kind` (the load's own, or the arena's): every
/// allocation it makes through the charges it is given charged to the
/// claim within one change of the ledgers' scope, and the claim recorded in
/// `recorded`.
pub(crate) fn fixture_charged<T>(
    device: &seismic::Device,
    ledgers: &crate::memory::ledger::DeviceLedgers,
    recorded: &mut crate::memory::ledger::Recorded,
    kind: crate::memory::ledger::CommittedKind,
    demand: crate::memory::ClaimDemand,
    make: impl FnOnce(&seismic::Charges) -> T,
) -> T {
    let mut held = ledgers
        .changes()
        .change(|keeping| ledgers.claim(&keeping.claims(), device, kind, demand))
        .expect("the fixture's ledgers hold what it allocates");
    let made = held.allocate(device, make);
    recorded.record(held);
    made
}

/// The bytes of a fake bank's slot: a granule of its records pool.
const FAKE_BANK_GRANULE: u64 = 64 << 20;

/// The records pool of the device store a fixture's fake bank lies in, a
/// granule a slot and a block, so each freed slot returns its block. Its
/// blocks are charged to that pool's entry, returned beside it.
fn fixture_pool(
    device: &seismic::Device,
    ledgers: &crate::memory::ledger::DeviceLedgers,
    class: crate::memory::ledger::PoolClass,
) -> (seismic::Pool, Arc<dyn seismic::memory::Entry>) {
    let granule = FAKE_BANK_GRANULE;
    let entries = ledgers.device().pool_block(class, std::num::NonZeroU64::new(granule).expect("a granule"));
    let entry = entries.blocks.clone();
    let pool = seismic::Pool::open(&entries.charges(device, seismic::Contract::DeviceOnly), seismic::Contract::DeviceOnly, granule, granule)
        .unwrap_or_else(|error| panic!("the fixture's device opens its store's {class:?} pool: {error}"));
    (pool, entry)
}


/// The ledgers of the stores `device` reaches, in a scope of the test's own
/// (no other test's claims in them), first read by `reading`, the one every
/// later reading of the domain's is taken by: a reading after it moves
/// others' memory only as the test moves it.
fn settle_ledgers(device: &seismic::Device, ledgers: &crate::memory::ledger::DeviceLedgers, reading: &dyn StatusReading) {
    for _ in 0..2 {
        let sample = reading.sample(device, ledgers.changes()).expect("a test's sample stands beside its own scope's changes");
        ledgers.read(device, &sample);
    }
}

fn fixture_ledgers_in(
    scope: &crate::memory::ledger::Ledgers,
    device: &seismic::Device,
    execution: &crate::ExecutionPlan,
    reading: &dyn StatusReading,
) -> crate::memory::ledger::DeviceLedgers {
    use crate::memory::ledger::{DeviceLedgers, LoadShape};
    let ledgers = DeviceLedgers::open_in(scope, device, Arc::new(LoadShape::of(execution)));
    let first = reading.sample(device, ledgers.changes()).expect("a test's sample stands beside its own scope's changes");
    let ledgers = ledgers.read(device, &first).0;
    let second = reading.sample(device, ledgers.changes()).expect("a test's second sample stands beside its own scope's changes");
    ledgers.read(device, &second);
    ledgers
}

fn fixture_ledgers_at(
    device: &seismic::Device,
    execution: &crate::ExecutionPlan,
    reading: &dyn StatusReading,
    clock: &TestClock,
) -> crate::memory::ledger::DeviceLedgers {
    let clock = clock.clone();
    let scope = crate::memory::ledger::Ledgers::scripted(move || clock.now());
    fixture_ledgers_in(&scope, device, execution, reading)
}

pub(crate) fn fixture_ledgers(device: &seismic::Device, execution: &crate::ExecutionPlan, reading: &dyn StatusReading) -> crate::memory::ledger::DeviceLedgers {
    fixture_ledgers_in(&crate::memory::ledger::Ledgers::new(), device, execution, reading)
}

/// The backends a bank fixture is built on ([`banked`]): each discovery
/// reports available ([`available`]). Every backend's device opens its
/// store's granule pool, which the fake bank's slots are granules of, so no
/// available backend is left out: one whose pool refuses the bank fails the
/// test.
pub fn bank_backends() -> Vec<seismic::BackendName> {
    let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
    seismic::BackendName::ALL.into_iter().filter(|&backend| available(&catalog, backend)).collect()
}

/// A fixture on `backend`'s device whose family holds a fake elastic bank
/// of `rows` rows, each a granule of the device store's pool ([`bank_row`]:
/// a row is then backed, charged and freed whole as a block of its own),
/// `committed` of them backed, which the pool's entry is charged.
pub fn banked(backend: seismic::BackendName, rows: u64, committed: u64) -> Fixture {
    banked_with(backend, rows, committed, false)
}

/// [`banked`], its launches pipelined (`lookahead`) or not.
pub fn banked_with(backend: seismic::BackendName, rows: u64, committed: u64, lookahead: bool) -> Fixture {
    with_bank(fixture_on(None, lookahead, false, platform::DeviceRequest::Backend(backend)), backend, rows, committed)
}

/// [`banked`] on a load whose prompt groups chain up to three launches, so
/// a prompt's group can grow its places.
pub fn banked_chain(backend: seismic::BackendName, rows: u64, committed: u64) -> Fixture {
    let fixture = fixture_of(tiny_definition(), limits(2, 3, false), None, false, platform::DeviceRequest::Backend(backend));
    with_bank(fixture, backend, rows, committed)
}

/// [`fixture_on`]'s model drafted by an MTP head of one proposal, on
/// `device_request`'s device: its passes may run an acceptable row.
pub fn drafted_on(device_request: platform::DeviceRequest) -> Fixture {
    let definition = crate::planning::fixtures::with_mtp_head(tiny_definition());
    let manifest = tiny_manifest(&definition);
    let method = PlannedMethod::Mtp { greedy_proposals: 1, sampled_proposals: 1, widths: crate::DraftWidths::Adaptive };
    fixture_over(definition, manifest, limits(2, 1, false), method, None, false, device_request)
}

/// [`banked`] on [`drafted_on`]'s load.
pub fn banked_drafted(backend: seismic::BackendName, rows: u64, committed: u64) -> Fixture {
    with_bank(drafted_on(platform::DeviceRequest::Backend(backend)), backend, rows, committed)
}

/// Attach a fake elastic bank of `rows` rows (`committed` of them backed) to an
/// existing `fixture` on `backend`.
pub fn banked_of(fixture: Fixture, backend: seismic::BackendName, rows: u64, committed: u64) -> Fixture {
    with_bank(fixture, backend, rows, committed)
}

/// `fixture`, its family holding a fake bank of `rows` rows, `committed`
/// of them backed ([`banked`]).
fn with_bank((mut domain, bindings): Fixture, backend: seismic::BackendName, rows: u64, committed: u64) -> Fixture {
    // The bank's slots lie in its store's records pool, as a load's records do.
    let (pool, entry) = fixture_pool(domain.domain.device(), domain.resources.ledgers(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS);
    let region = [seismic::SlabRegion { element: seismic::Element::bool(), row_shape: vec![pool.granule()] }];
    let slots = seismic::SlabTensor::in_pool(&seismic::Charges::tally(domain.domain.device()), &pool, 1, rows, &region)
        .unwrap_or_else(|error| panic!("{backend:?}: the device's pool holds the bank: {error}"));
    let bank = FakeBank::new(slots, domain.resources.ledgers().changes().clone());
    bank.hold_cache(domain.resources.ledgers(), entry, committed);
    domain.with_family_mut(|f| f.bank = Some(bank));
    settle_ledgers(domain.domain.device(), domain.resources.ledgers(), &*domain.family.reading);
    (domain, bindings)
}

/// A decode of `steps` steps at the fake bank's one streamed layer of 4
/// experts, each step reading all 4 of them, all `depth` deep in the
/// bank's stack: a bank of `depth` slots misses them, one of `depth + 1`
/// none, beside the generic model counted as one step. Reads take 0.4 ms and 0.5 ms a MB ([`READ`]); an
/// all-hit step 15 ms.
pub fn misses_at(depth: usize, steps: u64) -> magnitude_cost_model::LiveDecode {
    misses_by(steps, &[(depth, 4)])
}

/// Multi-layer uniform stack reads across `0..experts_per_layer` so every
/// partial slot step in `floor..max_slots` produces strictly positive decode
/// savings.
pub fn misses_uniform_layers(
    layers: usize,
    experts_per_layer: usize,
    steps: u64,
) -> magnitude_cost_model::LiveDecode {
    let misses = vec![steps; experts_per_layer + 1];
    let requests = vec![steps; experts_per_layer + 1];
    magnitude_cost_model::LiveDecode {
        layers: (0..layers)
            .map(|_| magnitude_cost_model::LayerReads::of_depths(&misses, &requests))
            .collect(),
        steps,
        rows: 1.,
        depth: 100,
    }
}

/// [`misses_at`] with each step's reads spread over the stack: `reads` of
/// each `(depth, reads)`, which a bank of `depth` slots misses and one of
/// `depth + 1` hits. The misses stop falling past the deepest.
pub fn misses_by(steps: u64, reads: &[(usize, u64)]) -> magnitude_cost_model::LiveDecode {
    let mut misses = [0; 5];
    let mut requests = [0; 5];
    for &(depth, count) in reads {
        misses[depth] = steps * count;
        requests[depth] = steps;
    }
    magnitude_cost_model::LiveDecode {
        layers: vec![magnitude_cost_model::LayerReads::of_depths(&misses, &requests)],
        steps,
        rows: 1.,
        depth: 100,
    }
}

/// The fake decode's read line: 0.4 ms and 0.5 ms a MB.
pub const READ: magnitude_cost_model::ReadLine = match magnitude_cost_model::ReadLine::new(4e-4, 1. / 2e9) {
    Ok(line) => line,
    Err(_) => panic!("the fixtures' read line"),
};

/// Shrink `domain`'s state surplus ([`ExecutorDomain::shrink_state`]) and
/// wait for the idle graph slots' release it began, if any, to end on the
/// release thread, then finish it as a boundary does
/// (`ExecutorDomain::advance_slot_release`): the bytes the state's pool
/// returned to the OS and the slots' release released.
pub fn shrink_settled<F: ProgramFamily>(domain: &mut ExecutorDomain<F>, bindings: &mut StateBindings) -> u64 {
    let shrunk = domain.shrink_state(bindings, crate::CompletionWake::new(|| {})).unwrap();
    let slots = match shrunk.slots {
        super::state::SlotRelease::Began => loop {
            if let Some(released) = domain.advance_slot_release() {
                break released.bytes;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        },
        super::state::SlotRelease::None | super::state::SlotRelease::Running => 0,
    };
    shrunk.state.returned + slots
}

/// A claim of every byte of cache `domain`'s device ledger yields, as a
/// measurement claiming all the room there is takes it, held until it
/// drops.
pub fn take_all_cache<F: ProgramFamily>(domain: &ExecutorDomain<F>) -> crate::memory::ledger::Claim {
    let ledger = domain.resources.ledgers().device();
    ledger.change(|keeping| ledger.claim_units(&keeping.claims(), crate::memory::ledger::CommittedKind::Scratch, std::num::NonZeroU64::MIN, u64::MAX)).0
}

/// The device's memory ledger for `domain` (for memory-accounting assertions in
/// scheduler/executor tests).
pub fn device_ledger<F: ProgramFamily>(domain: &ExecutorDomain<F>) -> crate::memory::ledger::Ledger {
    domain.resources.ledgers().device().clone()
}

/// Feed a discrete device reading with `pressure_cache_reserve = true`
/// (opening the WDDM/Vulkan `bank_budget() < budget()` reserve band) into
/// `domain`'s device ledger at `at`.
pub fn read_device_with_pressure_reserve<F: ProgramFamily>(
    domain: &ExecutorDomain<F>,
    total: u64,
    at: std::time::Instant,
) {
    let ledger = domain.resources.ledgers().device();
    let alloc = ledger.estimate().allocated();
    ledger.read(
        ledger.sampled(at),
        crate::memory::supply::Reading::device(total, total.saturating_sub(alloc), NO_LAG)
            .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::WddmLocal),
    );
}

/// Claim and allocate `bytes` of pageable committed load memory on `domain`'s
/// device ledger (for tests simulating competing committed occupancy without
/// importing `seismic::memory::Wiring` across the scheduler boundary).
pub fn take_committed_pageable<F: ProgramFamily>(
    domain: &ExecutorDomain<F>,
    bytes: u64,
) -> crate::memory::ledger::Claim {
    let ledger = domain.resources.ledgers().device();
    let claim = ledger
        .change(|keeping| {
            ledger.claim_at(
                &keeping.claims(),
                None,
                crate::memory::ledger::CommittedKind::Load,
                bytes,
            )
        })
        .expect("committed pageable filler fits budget");
    ledger
        .change(|_| {
            claim
                .entry()
                .take(&claim.entry().change(), bytes, seismic::memory::Wiring::Pageable)
        })
        .expect("committed pageable filler allocates");
    claim
}

/// Claim all free room on `domain`'s device ledger without triggering any
/// cache reclaimer, leaving bank cache above its floor untouched.
pub fn take_non_bank_room<F: ProgramFamily>(domain: &ExecutorDomain<F>) -> crate::memory::ledger::Claim {
    let ledger = domain.resources.ledgers().device();
    let estimate = ledger.estimate();
    let free = estimate.free().min(estimate.allocatable());
    ledger
        .change(|keeping| {
            ledger.claim_units(
                &keeping.claims(),
                crate::memory::ledger::CommittedKind::Scratch,
                std::num::NonZeroU64::MIN,
                free,
            )
        })
        .0
}

/// The growth rule's inputs: the decode the fake bank counted, the
/// fixtures' read line, and the resident step it is priced on: 15 ms at every depth, its all-hit
/// steps' time.
pub fn price_growth(domain: &mut ExecutorDomain<TestFamily>, bindings: &mut StateBindings, decode: magnitude_cost_model::LiveDecode) {
    count_decode(domain, decode);
    measure_load(domain, bindings);
}

/// The load measured its costs: a step of 15 ms in either form at every
/// depth, a banked load's all-hit steps' time; a banked load's experts on
/// the fixtures' read line, its decode priced on whatever the fake bank
/// counted, the generic model alone before any.
pub fn measure_load(domain: &mut ExecutorDomain<TestFamily>, bindings: &mut StateBindings) {
    let experts = domain.family.bank.is_some().then(|| crate::ExpertMeasures {
        lines: crate::assessment::Priced::Measured(std::sync::Arc::from([])),
        read: crate::assessment::Priced::Measured(READ),
        pass: crate::assessment::Priced::Pending(crate::assessment::PendingPrices::standing(crate::assessment::PointRequest::Costs(crate::assessment::CostWalk::Required))),
        tier_copy: crate::assessment::Priced::Measured(None),
        convert: crate::assessment::Priced::Measured(None),
    });
    let costs = load_costs(domain.expert_bank_plan());
    domain.measure_load(crate::LoadMeasures { costs: Ok(costs), experts }, bindings).unwrap();
}

/// A fixture's costs of a load banking `bank`'s experts, or none: a step of
/// 15 ms in either form at every depth, a launch whose step is all it
/// costs (the synthetic costs' rates, none of which it reads), up to the
/// fixtures' 8 tokens of context. A banked load's streamed launch makes
/// each streamed layer's routed call, of its routed kind
/// (`ExpertBankPlan::routed_kinds`), and each hinting layer's hint launch
/// (`ExpertBankPlan::ahead`), which read and compute nothing in no native
/// launch: its launches cost their step alone too, its front gates price
/// every value alike, and its hints cost nothing.
pub fn load_costs(bank: Option<&crate::ExpertBankPlan>) -> crate::LoadCosts {
    use magnitude_cost_model::{Census, Kind, LaunchCounts, LayerCall, RoutedCall, TargetCensus};
    use seismic::measure::pricing::{Experts, Work};
    let decode_rows = magnitude_kernels::constants::VERIFY_ROWS;
    let launches = || LaunchCounts::new(vec![Ok(0); decode_rows as usize]);
    let routed = |(layer, kind)| {
        let work = Work { experts: Some(Experts { experts: 1, selected: 1, slab_bytes: Vec::new(), slab_flops: Vec::new() }), ..Work::default() };
        (Kind { work, launches: launches() }, Some(LayerCall::Routed(RoutedCall { kind, layer })))
    };
    let resident = Census::new(std::iter::empty(), 0, decode_rows);
    let streamed = bank.map(|bank| {
        Census::new(bank.routed_kinds().into_iter().enumerate().map(routed), 0, decode_rows)
    });
    let figures = seismic::measure::pricing::Figures {
        composition: Ok(1.),
        step_pipelined: 0.015,
        step_round_trip: 0.015,
        ..crate::assessment::synthetic::costs().figures(&[&resident])
    };
    let prices = magnitude_cost_model::LaunchPrices::new(TargetCensus::of(resident, streamed), figures, true);
    crate::LoadCosts { prices }
}

/// A domain launching one-row prompt chunks in chains of up to three on
/// the device `device_request` selects: a load whose experts are held
/// whole, its prompt pass a whole chain's three places (`ModelLoadPlan::pass`).
pub fn chained(device_request: platform::DeviceRequest) -> Fixture {
    fixture_of(tiny_definition(), limits(2, 3, false), None, false, device_request)
}

/// The places a prompt group of four one-row chunks opened on `fixture`
/// holds, its first chunk submitted with the rest planned behind it.
pub fn group_places_opened<F: ProgramFamily>(
    (mut domain, mut bindings): (Box<ExecutorDomain<F>>, StateBindings),
) -> usize {
    let operations = group_opening(&mut domain, &mut bindings);
    let ReservedResources::Target(reservation) = domain.reserve(&mut bindings, &operations).unwrap().into_resources() else {
        panic!("a prompt chunk reserves a target group")
    };
    let flight = domain
        .submit_target(bindings, &operations, reservation)
        .unwrap_or_else(|failure| panic!("target submission failed: {}", failure.error()));
    let places = domain.group_places().get();
    domain.finish_target(flight).unwrap();
    places
}

/// The first chunk of a prompt group of four one-row chunks on `domain`,
/// its request open and the rest planned behind it: what
/// [`group_places_opened`] submits.
pub fn group_opening<F: ProgramFamily>(domain: &mut ExecutorDomain<F>, bindings: &mut StateBindings) -> Vec<Operation> {
    let request = RequestId(80);
    let chunk = |position: usize| Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens: vec![crate::TokenId(1)],
        position,
        conditioning: None,
        demand: crate::batching::Demand::NONE,
        select: Vec::new(),
        committed: 1,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    domain.install_input(request, PreparedModelInput::continuation_only()).unwrap();
    assert!(domain.open_served(bindings, request, None).unwrap().is_empty());
    domain.plan_successors((1..4).map(chunk).collect());
    vec![chunk(0)]
}

/// The bytes of a row of `domain`'s fake bank ([`banked`]).
pub fn bank_row(domain: &ExecutorDomain<TestFamily>) -> u64 {
    domain.family.bank.as_ref().expect("a banked fixture").row()
}

/// The fake bank of `domain` counted `decode`, which its growth is priced
/// on.
pub fn count_decode(domain: &mut ExecutorDomain<TestFamily>, decode: magnitude_cost_model::LiveDecode) {
    domain.with_family_mut(|f| f.bank.as_mut().expect("a banked fixture").decode = Some(decode));
}

/// The fake bank of `domain` holds a host tier of at most `ceiling` host
/// slots, as a discrete device's does.
pub fn host_tier(domain: &mut ExecutorDomain<TestFamily>, ceiling: u64) {
    domain.with_family_mut(|f| f.bank.as_mut().expect("a banked fixture").host_ceiling = ceiling);
}

/// Set whether `domain`'s fake bank reports `all_whole_published() == true`
/// (`RunStage::Resident` whole-bank residency).
pub fn set_bank_all_whole(domain: &ExecutorDomain<TestFamily>, whole: bool) {
    domain.family.bank.as_ref().expect("a banked fixture").set_all_whole(whole);
}

/// The fake bank of `domain` ([`banked`]).
#[cfg(test)]
pub(crate) fn fake_bank(domain: &ExecutorDomain<TestFamily>) -> &FakeBank {
    domain.family.bank.as_ref().expect("a banked fixture")
}

/// Mutate the fake bank of `domain` ([`banked`]) cleanly across reclaimer detachment.
#[cfg(test)]
pub(crate) fn with_fake_bank_mut<R>(domain: &mut ExecutorDomain<TestFamily>, f: impl FnOnce(&mut FakeBank) -> R) -> R {
    domain.with_family_mut(|fam| f(fam.bank.as_mut().expect("a banked fixture")))
}

/// The planning fixture's streamed model: a domain over it plans an expert
/// bank, which a load's pricing prices.
pub use crate::planning::fixtures::{
    qwen4exp_fixture_definition, qwen4exp_fixture_definition_of, streamed_experts_manifest,
};

#[derive(Default)]
struct PendingState {
    result: Option<Result<(), crate::DeviceError>>,
    wake: Option<CompletionWake>,
}
#[derive(Clone, Default)]
pub struct PendingControl(Arc<Mutex<PendingState>>);
impl PendingControl {
    pub fn resolve(&self, result: Result<(), crate::DeviceError>) {
        let wake = {
            let mut state = self.0.lock().unwrap();
            assert!(state.result.replace(result).is_none());
            state.wake.take()
        };
        if let Some(wake) = wake {
            wake.complete();
        }
    }
}
pub struct PendingCompletion(pub(crate) PendingControl);
impl Completion for PendingCompletion {
    fn is_complete(&self) -> bool {
        self.0.0.lock().unwrap().result.is_some()
    }
    fn result(&mut self) -> Result<(), crate::DeviceError> {
        self.0
            .0
            .lock()
            .unwrap()
            .result
            .clone()
            .expect("completion is pending")
    }
    fn notify(&mut self, wake: CompletionWake) {
        let wake = {
            let mut state = self.0.0.lock().unwrap();
            if state.result.is_some() {
                Some(wake)
            } else {
                assert!(state.wake.replace(wake).is_none());
                None
            }
        };
        if let Some(wake) = wake {
            wake.complete();
        }
    }
}
pub struct PendingSubmission<L, W, O> {
    pub(crate) completion: PendingCompletion,
    pub(crate) core: L,
    pub(crate) workspace: W,
    pub(crate) output: O,
}

/// A controlled pending submission for lane-level device-failure tests. It has
/// no completed payload because the error resolves before `finish` exposes work.
pub struct PendingFailureSubmission<W> {
    completion: PendingCompletion,
    _completed: PhantomData<fn() -> W>,
}

impl<W> PendingFailureSubmission<W> {
    pub fn new(control: PendingControl) -> Self {
        Self {
            completion: PendingCompletion(control),
            _completed: PhantomData,
        }
    }
}

impl<W> ProgramSubmission for PendingFailureSubmission<W> {
    type CompletedWork = W;

    fn completion(&mut self) -> &mut dyn Completion {
        &mut self.completion
    }

    fn finish(mut self) -> Result<Self::CompletedWork, crate::DeviceError> {
        match self.completion.result() {
            Err(error) => Err(error),
            Ok(()) => panic!("failure-only controlled submission resolved successfully"),
        }
    }
}
impl<L, W, O> ProgramSubmission for PendingSubmission<L, W, O> {
    type CompletedWork = CompletedWork<L, O>;
    fn completion(&mut self) -> &mut dyn Completion {
        &mut self.completion
    }
    fn finish(mut self) -> Result<Self::CompletedWork, crate::DeviceError> {
        self.completion.result()?;
        drop(self.workspace);
        Ok(CompletedWork::new(self.core, self.output))
    }
}

type HeadTestWork = PendingSubmission<
    crate::HeadLaunchCore,
    (NativeGraphWorkspaceLease, NativeGraphOutputLease),
    crate::programs::HeadOutput,
>;

pub enum ControlledHeadSubmission {
    Failure(PendingFailureSubmission<CompletedHeadWork>),
    Work(HeadTestWork),
}

impl From<PendingFailureSubmission<CompletedHeadWork>> for ControlledHeadSubmission {
    fn from(value: PendingFailureSubmission<CompletedHeadWork>) -> Self {
        Self::Failure(value)
    }
}

impl ProgramSubmission for ControlledHeadSubmission {
    type CompletedWork = CompletedHeadWork;

    fn completion(&mut self) -> &mut dyn Completion {
        match self {
            Self::Failure(work) => work.completion(),
            Self::Work(work) => work.completion(),
        }
    }

    fn finish(self) -> Result<Self::CompletedWork, crate::DeviceError> {
        match self {
            Self::Failure(work) => work.finish(),
            Self::Work(work) => work.finish(),
        }
    }
}

impl crate::programs::SubmittedHead for ControlledHeadSubmission {
    fn launch(&self) -> &crate::HeadLaunchCore {
        match self {
            Self::Failure(_) => panic!("failure-only head has no launch"),
            Self::Work(work) => &work.core,
        }
    }
    fn output(&self) -> &crate::programs::HeadOutput {
        match self {
            Self::Failure(_) => panic!("failure-only head has no output"),
            Self::Work(work) => &work.output,
        }
    }
}

pub enum TestSubmission<L, W, O> {
    Ready(ReadySubmission<L, W, O>),
    Pending(PendingSubmission<L, W, O>),
}
impl<W> crate::programs::SubmittedTarget
    for TestSubmission<TargetLaunchCore, W, crate::TargetOutput>
{
    fn launch(&self) -> &TargetLaunchCore {
        match self {
            Self::Ready(value) => value.launch(),
            Self::Pending(value) => &value.core,
        }
    }
    fn output(&self) -> &crate::TargetOutput {
        match self {
            Self::Ready(value) => value.output(),
            Self::Pending(value) => &value.output,
        }
    }
}
impl<L, W, O> ProgramSubmission for TestSubmission<L, W, O> {
    type CompletedWork = CompletedWork<L, O>;
    fn completion(&mut self) -> &mut dyn Completion {
        match self {
            Self::Ready(value) => value.completion(),
            Self::Pending(value) => value.completion(),
        }
    }
    fn finish(self) -> Result<Self::CompletedWork, crate::DeviceError> {
        match self {
            Self::Ready(value) => value.finish(),
            Self::Pending(value) => value.finish(),
        }
    }
}
pub struct TestFamily {
    pub(crate) control: Option<PendingControl>,
    pub(crate) programs: AttestedPrograms,
    /// A fake elastic expert bank: a granule of the pool a slot.
    pub(crate) bank: Option<FakeBank>,
    /// The size rule's chunks while decode waits, within the capacity.
    pub(crate) waiting: usize,
    /// An optional component's constants, a tensor of its own: what the
    /// optional holding classifies.
    pub(crate) optional: Option<seismic::Tensor>,
    /// Test hook: when true, `release_group` returns `Some` so async detach
    /// surrender accounting in `ServingHeap` can be exercised deterministically.
    pub(crate) release_group_retired: bool,
    /// Test hook: when non-zero, models a mandatory 1-place elastic prefill
    /// arena (`group_demand_for(1, Some(_))` / `prefill_arena_bytes_for`).
    pub prefill_arena_bytes: u64,
    /// Test hook: when non-zero, models a row-bucketed 1-place elastic prefill
    /// arena (`row_class(rows) * prefill_arena_bytes_per_row` for
    /// `rows > VERIFY_ROWS`), overriding `prefill_arena_bytes`.
    pub prefill_arena_bytes_per_row: u64,
    pub holds_prefill_arena: bool,
    prefill_arena: std::cell::RefCell<Option<seismic::Tensor>>,
    /// Whether the synthetic test family's drafter head is currently bound.
    pub(crate) head_bound: std::cell::Cell<bool>,
    /// What other programs hold of each store its reader reads ([`press`]).
    pressed: Pressed,
    /// The clock its reader reads memory at ([`clock`]).
    clock: TestClock,
    /// The reader its domain samples memory through.
    reading: Rc<dyn StatusReading>,
}

/// A fake elastic expert bank (`ElasticBank`): a slab store of a slot a
/// slab, each a granule of the device store's pool, its floor one slot. A
/// resize prepares at once and finishes over two boundaries, as the bank's
/// does: the first installs (a growth backs its slots, a shrink frees
/// them), the second takes the release (a shrink's blocks returned). Its
/// growth is priced on the decode it counted, `decode`. As the bank's
/// watcher, it is asked to shrink only in a gap: a shrink begins only while
/// none of its `steps` runs.
pub struct FakeBank {
    slots: Arc<seismic::SlabTensor>,
    resize: Arc<std::sync::Mutex<FakeResize>>,
    phase: std::sync::atomic::AtomicU8,
    pub(crate) decode: Option<magnitude_cost_model::LiveDecode>,
    pub(crate) steps: std::sync::atomic::AtomicUsize,
    /// A host tier's slots and the most it holds (none without a tier),
    /// each a byte of upload storage, and its growth's outcome until an
    /// advance reports it.
    host: Arc<std::sync::atomic::AtomicU64>,
    pub(crate) host_ceiling: u64,
    host_grown: std::sync::Mutex<Option<BankResized>>,
    /// Its slots' and its host tier's last finished resizes
    /// ([`ElasticBank::record_resize`]).
    last_resize: std::sync::Mutex<Option<crate::BankResize>>,
    host_last_resize: std::sync::Mutex<Option<crate::BankResize>>,
    /// Its charge's rises: none off the domain's thread, so held by none
    /// but the domain.
    rises: std::sync::Mutex<()>,
    /// Whether its device refuses a tier copy's grid, a test's: it takes
    /// one unless set.
    pub(crate) refuse_tier_copy: bool,
    /// The tier copy costs it last took: its grid's blocks and its copies'
    /// price.
    pub(crate) tier_copy: std::sync::Mutex<Option<crate::assessment::TierCopyCosts>>,
    /// Its cover's starts and ends ([`ElasticBank::cover`]): one, read as
    /// it opens, until a test reads it ([`Self::cover_reads`]).
    covers: std::sync::atomic::AtomicU64,
    /// What its slots above the floor hold on the domain's ledger, as the
    /// served bank's cache does.
    cache: Arc<crate::experts::cache::BankCache>,
    /// What its one-slot floor holds on the domain's ledger
    /// (`CommittedKind::BankFloor`), matching `ServedBank::new` so the floor
    /// slot is never miscounted as `PoolClass::Records` `CacheKind::Spare`.
    floor: std::sync::OnceLock<crate::memory::ledger::Claim>,
    /// The pool entries of the stores its host tier's slots lie in, which
    /// it charges their bytes as the backend charges a pool's blocks
    /// ([`Self::hold_cache`]).
    pools: std::sync::OnceLock<Vec<std::sync::Arc<dyn seismic::memory::Entry>>>,
    /// The verdicts it was told, in order ([`ElasticBank::decided`]).
    pub(crate) decided: std::sync::Mutex<Vec<(crate::experts::Step, crate::operation::RequestId, crate::AheadVerdict)>>,
    /// The passes it was told were discarded, in order
    /// ([`ElasticBank::discarded`]).
    pub(crate) discarded: std::sync::Mutex<Vec<(crate::experts::Step, crate::operation::RequestId)>>,
    /// The requests whose ahead names it was told to drop, in order
    /// ([`ElasticBank::closed`]).
    pub(crate) closed: std::sync::Mutex<Vec<crate::operation::RequestId>>,
    /// The hook a test attaches to drive a live watcher through the
    /// domain's close path.
    pub(crate) on_closed: Option<Box<dyn Fn(crate::operation::RequestId) + Send + Sync>>,
    /// Whether this fake bank reports `all_whole_published() == true`
    /// (`RunStage::Resident` whole-bank state).
    all_whole: std::sync::atomic::AtomicBool,
    /// Test-controlled `structural_regime_epoch()` value.
    structural_epoch: std::sync::atomic::AtomicU64,
    /// Test-controlled `host_tier_regime_epoch()` value.
    host_tier_epoch: std::sync::atomic::AtomicU64,
    /// Optional `(layers, experts_per_layer)` override for `streamed_layers`
    /// (`None` preserves the default 1-layer 4-expert fake layer used by legacy tests).
    streamed_shape: Option<(usize, u64)>,
    /// Optional `steps_idle()` probe mirroring `ExpertBank::execute_shrink(SyncReclaim)`:
    /// when installed and returning `false`, synchronous reclaim reports `Pending`.
    steps_idle: StepsIdleSlot,
    /// Optional test-injected `Measured` snapshot returned by `ElasticBank::measured`.
    measured: std::sync::Mutex<Option<crate::experts::Measured>>,
}

type StepsIdleFn = Arc<dyn Fn() -> bool + Send + Sync>;
type StepsIdleSlot = Arc<std::sync::Mutex<Option<StepsIdleFn>>>;

enum FakeResize {
    Idle,
    /// To `to` slots, with the charge and the slots before it.
    Prepared { to: u64, before: (u64, u64) },
    /// Installed, its release not yet taken.
    Releasing((u64, u64)),
    /// Released, as the bank's resize thread releases, before an advance
    /// reports it.
    Released((u64, u64)),
    /// A growth whose pool's entry refused a block, before an advance
    /// reports it.
    Refused(seismic::TensorError),
    /// A growth stopped before its first slot, at these slots, before an
    /// advance reports it.
    Stopped(u64),
}

struct FakeBankReclaimer {
    slots: Arc<seismic::SlabTensor>,
    resize: Arc<std::sync::Mutex<FakeResize>>,
    host: Arc<std::sync::atomic::AtomicU64>,
    cache: std::sync::Weak<crate::experts::cache::BankCache>,
    tier: crate::planning::BankTier,
    steps_idle: StepsIdleSlot,
}

impl crate::memory::ledger::CacheReclaimer for FakeBankReclaimer {
    fn reclaim(
        &self,
        need: u64,
        boundary: crate::memory::ledger::ReliefBoundary,
    ) -> Result<crate::memory::ledger::ReclaimOutcome, crate::memory::ledger::ReclaimError> {
        use crate::memory::ledger::{ReclaimError, ReclaimOutcome, ReliefBoundary};
        if need == 0 || boundary == ReliefBoundary::InFlight {
            return Ok(ReclaimOutcome::AtFloor);
        }
        let Some(cache) = self.cache.upgrade() else {
            return Ok(ReclaimOutcome::AtFloor);
        };
        let idle = self
            .steps_idle
            .lock()
            .unwrap()
            .as_ref()
            .is_none_or(|probe| probe());
        if !idle {
            let has_reclaimable = match self.tier {
                crate::planning::BankTier::Bank => self.slots.backed().len() > 1,
                crate::planning::BankTier::Host => self.host.load(std::sync::atomic::Ordering::Acquire) > 0,
            };
            return Ok(if has_reclaimable {
                ReclaimOutcome::Pending
            } else {
                ReclaimOutcome::AtFloor
            });
        }
        match self.tier {
            crate::planning::BankTier::Bank => {
                // Mirror `ExpertBank::execute_shrink(SyncReclaim)`: stop any
                // in-flight growth into `Stopped` before freeing blocks.
                let row = self.slots.pool().granule();
                {
                    let mut resize = self.resize.lock().unwrap();
                    if let FakeResize::Prepared { to, before: (_, from) } = *resize {
                        if to > from {
                            *resize = FakeResize::Stopped(from);
                            cache.fit(crate::BankHolding::Experts, from.saturating_sub(1) * row);
                        }
                    }
                }
                let backed = self.slots.backed();
                let at = backed.len() as u64;
                if at <= 1 {
                    return Ok(ReclaimOutcome::AtFloor);
                }
                let drop_slots = need.div_ceil(row).min(at - 1);
                let to = at - drop_slots;
                for &slot in backed.iter().rev().take(drop_slots as usize) {
                    self.slots.free_slab(slot).map_err(|error| ReclaimError::Invariant(error.to_string()))?;
                }
                let returned = cache.changes().clone().back(|_| {
                    let returned = self
                        .slots
                        .pool()
                        .return_freed_sync(drop_slots * row)
                        .map_err(|error| ReclaimError::Invariant(error.to_string()))?;
                    cache.fit(crate::BankHolding::Experts, to.saturating_sub(1) * row);
                    Ok(returned)
                })?;
                if returned > 0 {
                    Ok(ReclaimOutcome::Reclaimed(returned))
                } else if self.slots.pool().releasing() {
                    Ok(ReclaimOutcome::Pending)
                } else {
                    Ok(ReclaimOutcome::AtFloor)
                }
            }
            crate::planning::BankTier::Host => {
                let at = self.host.load(std::sync::atomic::Ordering::Acquire);
                if at == 0 {
                    return Ok(ReclaimOutcome::AtFloor);
                }
                let dropped = need.min(at);
                let to = at - dropped;
                self.host.store(to, std::sync::atomic::Ordering::Release);
                cache.changes().clone().back(|_| cache.fit(crate::BankHolding::Host, to));
                Ok(ReclaimOutcome::Reclaimed(dropped))
            }
        }
    }
}

impl FakeBank {
    pub fn new(slots: seismic::SlabTensor, changes: std::sync::Arc<crate::memory::ledger::Changes>) -> Self {
        let slots = Arc::new(slots);
        let resize = Arc::new(std::sync::Mutex::new(FakeResize::Idle));
        let host = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let cache = Arc::new(crate::experts::cache::BankCache::new(changes));
        let steps_idle: StepsIdleSlot = Arc::new(std::sync::Mutex::new(None));
        for tier in [crate::planning::BankTier::Bank, crate::planning::BankTier::Host] {
            cache.set_reclaimer(
                tier,
                Arc::new(FakeBankReclaimer {
                    slots: Arc::clone(&slots),
                    resize: Arc::clone(&resize),
                    host: Arc::clone(&host),
                    cache: Arc::downgrade(&cache),
                    tier,
                    steps_idle: Arc::clone(&steps_idle),
                }),
            );
        }
        Self {
            slots,
            resize,
            phase: std::sync::atomic::AtomicU8::new(1),
            decode: None,
            steps: std::sync::atomic::AtomicUsize::new(0),
            host,
            host_ceiling: 0,
            host_grown: std::sync::Mutex::new(None),
            last_resize: std::sync::Mutex::new(None),
            host_last_resize: std::sync::Mutex::new(None),
            rises: std::sync::Mutex::new(()),
            refuse_tier_copy: false,
            tier_copy: std::sync::Mutex::new(None),
            covers: std::sync::atomic::AtomicU64::new(1),
            cache,
            floor: std::sync::OnceLock::new(),
            pools: std::sync::OnceLock::new(),
            decided: std::sync::Mutex::new(Vec::new()),
            discarded: std::sync::Mutex::new(Vec::new()),
            closed: std::sync::Mutex::new(Vec::new()),
            on_closed: None,
            all_whole: std::sync::atomic::AtomicBool::new(false),
            structural_epoch: std::sync::atomic::AtomicU64::new(0),
            host_tier_epoch: std::sync::atomic::AtomicU64::new(0),
            streamed_shape: None,
            steps_idle,
            measured: std::sync::Mutex::new(None),
        }
    }

    /// Inject a `Measured` snapshot returned by `ElasticBank::measured()`.
    pub fn set_measured(&self, measured: Option<crate::experts::Measured>) {
        *self.measured.lock().unwrap() = measured;
    }

    /// Gate synchronous `FakeBankReclaimer` calls on `probe()`, mirroring
    /// `ExpertBank::execute_shrink(ShrinkRequest::SyncReclaim)` checking
    /// `self.watcher.shared().steps_idle()`.
    pub(crate) fn set_steps_idle_probe(&self, probe: StepsIdleFn) {
        *self.steps_idle.lock().unwrap() = Some(probe);
    }

    /// Mark whether this fake bank reports `all_whole_published() == true`.
    pub fn set_all_whole(&self, whole: bool) {
        self.all_whole.store(whole, std::sync::atomic::Ordering::Release);
    }

    /// Set the `structural_regime_epoch()` reported by this fake bank.
    pub fn set_structural_regime_epoch(&self, epoch: u64) {
        self.structural_epoch.store(epoch, std::sync::atomic::Ordering::Release);
    }

    /// Set the `host_tier_regime_epoch()` reported by this fake bank.
    pub fn set_host_tier_regime_epoch(&self, epoch: u64) {
        self.host_tier_epoch.store(epoch, std::sync::atomic::Ordering::Release);
    }

    pub fn records_pool_entry(&self) -> std::sync::Arc<dyn seismic::memory::Entry> {
        self.pools
            .get()
            .expect("FakeBank::hold_cache registers records pool")
            .first()
            .expect("primary records pool")
            .clone()
    }

    /// Put the fake bank into the pre-seal loading phase (`0`) to test the
    /// hard load-phase barrier; `seal_load` transitions it to serving (`1`).
    pub fn set_loading(&self) {
        self.phase.store(0, std::sync::atomic::Ordering::Release);
    }

    pub fn is_serving(&self) -> bool {
        self.phase.load(std::sync::atomic::Ordering::Acquire) != 0
    }

    /// Back `committed` slots, their blocks charged to `device_pool`, the
    /// device store's records pool entry, and hold the slots above the floor as
    /// cache on `ledgers`, as the served bank does at build: its bytes are
    /// the process's, never others'.
    pub(crate) fn hold_cache(
        &self,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        device_pool: std::sync::Arc<dyn seismic::memory::Entry>,
        committed: u64,
    ) {
        let ledger = ledgers.of(crate::planning::BankTier::Bank);
        // A host tier's slots are charged to its store's pool entry: the
        // device store's own on unified memory.
        let mut pools = vec![device_pool];
        if ledgers.host().store() != ledgers.device().store() {
            pools.push(ledgers.host().pool_block(crate::memory::ledger::PoolClass::PRIMARY_RECORDS, std::num::NonZeroU64::new(self.row()).expect("a slot's block")).blocks);
        }
        assert!(self.pools.set(pools).is_ok(), "invariant violated: a fake bank holds its cache twice");
        ledger
            .change(|_| (0..committed).try_for_each(|_| self.slots.add_slab(seismic::SlabFill::Unwritten).map(drop)))
            .expect("the fixture's ledger holds its bank");
        if committed > 0 {
            let floor = ledger
                .change(|keeping| ledger.claim(&keeping.claims(), crate::memory::ledger::Need::BankFloor { bytes: self.row() }))
                .expect("the fixture's ledger holds its bank floor");
            assert!(self.floor.set(floor).is_ok(), "invariant violated: a fake bank holds its floor twice");
        }
        let above = committed.saturating_sub(1) * self.row();
        let cache = ledger
            .cache(
                crate::memory::ledger::CacheKind::Bank,
                above,
                self.cache.reclaim_for(crate::BankHolding::Experts),
            )
            .expect("the fixture's ledger holds its bank");
        self.cache.hold(crate::BankHolding::Experts, cache);
    }

    /// The pool entry of `ledger`'s store.
    fn pool(&self, ledger: &crate::memory::ledger::Ledger) -> &std::sync::Arc<dyn seismic::memory::Entry> {
        let store = ledger.store();
        let pools = self.pools.get().expect("invariant violated: a fake bank charges before it holds its cache");
        pools.iter().find(|pool| *pool.store() == store).expect("invariant violated: a fake bank's slots in a store without its pool")
    }

    /// The bytes of a slot: a granule of its pool.
    pub(crate) fn row(&self) -> u64 {
        self.slots.pool().granule()
    }

    /// The experts it holds a slot for at most.
    fn experts(&self) -> u64 {
        self.slots.capacity() as u64
    }

    /// Start the cover's reads (`true`) or end them (`false`), as the
    /// bank's residency publishes them.
    pub fn cover_reads(&self, reading: bool) {
        let covers = self.covers.load(std::sync::atomic::Ordering::Acquire);
        assert_ne!(crate::ExpertCover::after(covers).reading, reading, "the cover already reads so");
        self.covers.store(covers + 1, std::sync::atomic::Ordering::Release);
    }

    /// `steps` of the bank's run from now.
    pub fn running_steps(&self, steps: usize) {
        self.steps.store(steps, std::sync::atomic::Ordering::Relaxed);
    }

    /// Take an installed shrink's release now, as the bank's resize thread
    /// does once the device work before it completes: its charge falls
    /// before any advance reports it.
    pub fn release_now(&self) {
        let mut resize = self.resize.lock().unwrap();
        match std::mem::replace(&mut *resize, FakeResize::Idle) {
            FakeResize::Releasing(before) => *resize = self.released(before),
            _ => panic!("no shrink's release is installed"),
        }
    }

    /// Install a resize to `to` slots: a growth backs its slots, each a
    /// granule of the pool, which grows by a block its entry admits; a
    /// shrink frees the slots above `to`. A refused growth backs none.
    fn install(&self, to: u64) -> Result<(), seismic::TensorError> {
        let at = self.slots();
        if to < at {
            let backed = self.slots.backed();
            return backed.iter().rev().take((at - to) as usize).try_for_each(|&slot| self.slots.free_slab(slot).map(drop));
        }
        let mut added = Vec::new();
        for _ in at..to {
            match self.slots.add_slab(seismic::SlabFill::Unwritten) {
                Ok(slot) => added.push(slot),
                Err(error) => {
                    for slot in &added {
                        self.slots.free_slab(*slot)?;
                    }
                    self.slots.pool().return_freed_sync(added.len() as u64 * self.row())?;
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    /// An installed resize released, recorded in the bank's cache as it is
    /// freed: one change, as the served bank's
    /// (`memory::ledger::Changes::change`). A shrink's freed slots return
    /// their blocks, the backend freeing them through the pool's entry, and
    /// its cache holds no more than the slots left above the floor.
    fn released(&self, before: (u64, u64)) -> FakeResize {
        self.cache.changes().clone().change(|_| {
            let after = self.charged();
            if after < before.0 {
                self.slots.pool().return_freed_sync(before.0 - after).expect("a test bank's freed slots return to the OS");
                self.cache.fit(crate::BankHolding::Experts, after.saturating_sub(self.row()));
            }
        });
        FakeResize::Released(before)
    }

    fn in_gap(&self) -> bool {
        self.steps.load(std::sync::atomic::Ordering::Relaxed) == 0
    }

    fn wants_gap(&self) -> bool {
        false
    }

    fn running(&self) -> bool {
        !matches!(*self.resize.lock().unwrap(), FakeResize::Idle) || self.host_grown.lock().unwrap().is_some()
    }

    /// The bytes its slots hold: a granule each.
    fn charged(&self) -> u64 {
        self.slots() * self.row()
    }

    /// Begin a resize to `to` slots, at a boundary.
    fn begin(&self, to: u64, wake: crate::CompletionWake) -> Result<BankStep, DomainError> {
        let mut resize = self.resize.lock().unwrap();
        if !matches!(*resize, FakeResize::Idle) {
            return Ok(BankStep::Running);
        }
        *resize = FakeResize::Prepared { to, before: (self.charged(), self.slots()) };
        wake.complete();
        Ok(BankStep::Begun(crate::planning::BankTier::Bank))
    }
}

impl ElasticBank for FakeBank {
    fn slots(&self) -> u64 {
        self.slots.backed().len() as u64
    }

    fn all_whole_published(&self) -> bool {
        self.all_whole.load(std::sync::atomic::Ordering::Acquire)
    }

    fn structural_regime_epoch(&self) -> u64 {
        self.structural_epoch.load(std::sync::atomic::Ordering::Acquire)
    }

    fn host_tier_regime_epoch(&self) -> u64 {
        self.host_tier_epoch.load(std::sync::atomic::Ordering::Acquire)
    }

    fn hold_rises(&self) -> std::sync::MutexGuard<'_, ()> {
        self.rises.lock().expect("the fake bank's charge rises")
    }

    /// The fake streams no layer.
    fn lines(&self) -> std::sync::Arc<[crate::assessment::BankLines]> {
        std::sync::Arc::from([])
    }

    /// The fake streams no layer, so no route reads a policy.
    fn device_convert(&self, _lines: &[magnitude_cost_model::RecordLine]) {}

    #[cfg(test)]
    fn device_landed(&self) -> u64 {
        0
    }

    #[cfg(test)]
    fn resident_decodes(&self) -> u64 {
        0
    }

    /// A growth prepared and not yet installed ends before its first slot,
    /// as the served bank's does; the host tier's grows at once.
    fn stop_growths(&self) {
        let mut resize = self.resize.lock().unwrap();
        *resize = match std::mem::replace(&mut *resize, FakeResize::Idle) {
            FakeResize::Prepared { to, before: (_, at) } if to > at => FakeResize::Stopped(at),
            other => other,
        };
    }

    /// If a host-tier growth has begun and not yet settled via `advance()`,
    /// turn it into `BankResized::Stopped` at its starting slot, mirroring
    /// `ExpertBank::stop_growth(BankTier::Host)` stopping before slot 1.
    fn stop_host_growth(&self) {
        let mut host_grown = self.host_grown.lock().unwrap();
        if let Some(BankResized::Grown { holding: crate::BankHolding::Host, from, .. }) = *host_grown {
            self.host.store(from, std::sync::atomic::Ordering::Release);
            *host_grown = Some(BankResized::Stopped {
                holding: crate::BankHolding::Host,
                at: from,
                preempted: true,
            });
        }
    }

    /// A fake bank moves nothing of its own.
    fn hold_traffic(&self) -> super::TrafficHold {
        super::TrafficHold::new(|| ())
    }

    fn traffic_quiet(&self) -> bool {
        true
    }

    fn wait_traffic_quiet(&self) -> Result<(), DomainError> {
        Ok(())
    }

    /// As the bank's: the copy is priced only once the device holds its
    /// grid.
    fn tier_copy(&self, costs: &crate::assessment::TierCopyCosts) -> Result<(), DomainError> {
        if self.refuse_tier_copy {
            return Err(DomainError::invariant("the tier copy's grid could not be written"));
        }
        *self.tier_copy.lock().unwrap() = Some(costs.clone());
        Ok(())
    }

    fn price(&self, _lines: Option<std::sync::Arc<[magnitude_cost_model::ExpertLines]>>, _pass: Option<magnitude_cost_model::ExpertPass>, _prices: Option<magnitude_cost_model::LaunchPrices>) {}

    /// The fake reads nothing ahead; it keeps the verdict for its test.
    fn decided(&self, step: crate::experts::Step, request: crate::operation::RequestId, verdict: &crate::AheadVerdict) {
        self.decided.lock().expect("the fake bank's verdicts").push((step, request, verdict.clone()));
    }

    /// Keeps the discarded pass for its test.
    fn discarded(&self, step: crate::experts::Step, request: crate::operation::RequestId) {
        self.discarded.lock().expect("the fake bank's discarded passes").push((step, request));
    }

    /// Keeps the closed request for its test, and forwards it when wired.
    fn closed(&self, request: crate::operation::RequestId) {
        self.closed.lock().expect("the fake bank's closed requests").push(request);
        if let Some(on_closed) = &self.on_closed {
            on_closed(request);
        }
    }

    fn draft_window(&self, _estimated_seconds: f64) {}
    fn draft_tokens(&self, _request: crate::operation::RequestId, _tokens: &[crate::operation::TokenId]) {}

    /// Its slots shrink to `to`, at least one; its host tier releases
    /// nothing.
    fn shrink(
        &self,
        holding: crate::BankHolding,
        to: u64,
        between_flights: &mut dyn FnMut() -> Result<(), DomainError>,
        wake: crate::CompletionWake,
    ) -> Result<BankStep, DomainError> {
        if self.running() {
            return Ok(BankStep::Running);
        }
        let to = to.max(1);
        if holding != crate::BankHolding::Experts || to >= self.slots() {
            return Ok(BankStep::AtLimit);
        }
        between_flights()?;
        if !self.in_gap() {
            return Ok(BankStep::Deferred);
        }
        self.begin(to, wake)
    }

    fn carried(&self) -> Result<(), DomainError> {
        Ok(())
    }

    /// Its slots, a granule each, from one to every row, and its host tier's,
    /// a byte of upload storage each, to its ceiling: derived from the
    /// domain's ledgers as the served bank's are.
    fn targets(&self) -> Result<Vec<crate::experts::derived::HoldingTarget<'_>>, DomainError> {
        use crate::experts::derived::{BankShape, HoldingTarget};
        let (rows, unit) = (self.experts(), self.row());
        let at = self.slots();
        let mut targets = vec![HoldingTarget {
            holding: crate::BankHolding::Experts,
            tier: crate::planning::BankTier::Bank,
            at,
            owed: self.cache.deficit(crate::BankHolding::Experts, at.saturating_sub(1) * unit),
            prefill_reserve: 0,
            device_headroom: None,
            shape: BankShape::new(unit, 1, rows, rows),
            charge: Box::new(move |slots| slots * unit),
        }];
        if self.host_ceiling > 0 {
            let host_at = self.host.load(std::sync::atomic::Ordering::Relaxed);
            targets.push(HoldingTarget {
                holding: crate::BankHolding::Host,
                tier: crate::planning::BankTier::Host,
                at: host_at,
                owed: self.cache.deficit(crate::BankHolding::Host, host_at),
                prefill_reserve: 0,
                device_headroom: None,
                shape: BankShape::new(1, 0, self.host_ceiling, self.host_ceiling),
                charge: Box::new(|slots| slots),
            });
        }
        Ok(targets)
    }

    /// A row a slot, down to one.
    #[cfg(test)]
    fn released_to(&self, bytes: u64) -> Result<Option<u64>, DomainError> {
        let unit = self.row();
        let at = self.slots();
        Ok((at > 1).then(|| at.saturating_sub(bytes.div_ceil(unit).max(1)).max(1)))
    }

    fn live(&self) -> Option<magnitude_cost_model::LiveDecode> {
        self.decode.clone()
    }

    fn live_steps(&self) -> u64 {
        self.decode.as_ref().map_or(0, |decode| decode.steps)
    }

    fn host_slots(&self) -> u64 {
        self.host.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Returns any test-injected `Measured` snapshot (none by default).
    fn measured(&self) -> Option<crate::experts::Measured> {
        self.measured.lock().unwrap().clone()
    }

    /// No step is begun: stays at epoch 0.
    fn bank_epoch(&self) -> u64 {
        0
    }

    /// No residency change: stays at regime epoch 0.
    fn regime_epoch(&self) -> u64 {
        0
    }

    fn seal_load(&self, _seal: crate::experts::LoadComplete) {
        self.phase.store(1, std::sync::atomic::Ordering::Release);
    }

    /// Its one streamed layer of 4 experts, each step routing 4, on the
    /// reference lines of 1 MB records, whatever lines the load priced.
    fn streamed_layers(&self, _lines: std::sync::Arc<[magnitude_cost_model::ExpertLines]>) -> magnitude_cost_model::StreamedLayers {
        match self.streamed_shape {
            Some((layers, experts)) => magnitude_cost_model::StreamedLayers::new(
                vec![experts; layers],
                2,
                std::sync::Arc::from(
                    (0..layers)
                        .map(|_| magnitude_cost_model::ExpertLines::reference(1_000_000))
                        .collect::<Vec<_>>(),
                ),
            ),
            None => magnitude_cost_model::StreamedLayers::new(
                vec![4],
                4,
                std::sync::Arc::from([magnitude_cost_model::ExpertLines::reference(1_000_000)]),
            ),
        }
    }

    /// Its slots' growth takes its cache on `ledgers` first, as the served
    /// bank's does.
    fn grow(&self, ledgers: &crate::memory::ledger::DeviceLedgers, holding: crate::BankHolding, to: u64, _mode: super::GrowthMode, wake: crate::CompletionWake) -> Result<BankStep, DomainError> {
        if !self.is_serving() {
            return Ok(BankStep::Deferred);
        }
        if self.running() {
            return Ok(BankStep::Running);
        }
        if holding == crate::BankHolding::Host {
            let from = self.host.load(std::sync::atomic::Ordering::Relaxed);
            let host = ledgers.of(crate::planning::BankTier::Host);
            let Ok(claim) = host.change(|keeping| host.backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, to.saturating_sub(from))) else {
                return Ok(BankStep::Deferred);
            };
            // Its slots back at once, the host pool's blocks charged.
            ledgers.changes().change(|_| { let entry = self.pool(host); entry.take(&entry.change(), to.saturating_sub(from), seismic::memory::Wiring::Pageable) }).expect("the claim admitted the slots");
            self.cache.grow(holding, claim);
            self.host.store(to, std::sync::atomic::Ordering::Relaxed);
            let now = std::time::Instant::now();
            let zero = std::time::Duration::ZERO;
            let times = super::ResizeTimes {
                decided: now,
                queued: zero,
                planned: zero,
                trips: Default::default(),
                                prepared: now,
                installed: now,
                released: now,
            };
            let holding = crate::BankHolding::Host;
            *self.host_grown.lock().unwrap() = Some(BankResized::Grown { holding, from, to, grown: to - from, refused: None, times });
            wake.complete();
            return Ok(BankStep::Begun(crate::planning::BankTier::Host));
        }
        let bytes = to.saturating_sub(self.slots()) * self.row();
        let bank = ledgers.of(crate::planning::BankTier::Bank);
        let Ok(claim) = bank.change(|keeping| bank.backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, bytes)) else {
            return Ok(BankStep::Deferred);
        };
        let step = self.begin(to, wake)?;
        if let BankStep::Begun(_) = step {
            // The claim holds the slots' granules as they back; the pool's
            // entry is charged its blocks as the resize installs them.
            self.cache.grow(holding, claim);
        }

        Ok(step)
    }

    fn holding_storage(&self, holding: crate::BankHolding) -> Result<crate::planning::BankTier, DomainError> {
        Ok(match holding {
            crate::BankHolding::Host => crate::planning::BankTier::Host,
            crate::BankHolding::Experts | crate::BankHolding::Table { .. } => crate::planning::BankTier::Bank,
        })
    }

    fn advance(&self, wake: crate::CompletionWake) -> Result<Option<BankResized>, DomainError> {
        if let Some(grown) = self.host_grown.lock().unwrap().take() {
            let host_at = self.host.load(std::sync::atomic::Ordering::Acquire);
            self.cache.fit(crate::BankHolding::Host, host_at);
            wake.complete();
            return Ok(Some(grown));
        }
        let mut resize = self.resize.lock().unwrap();
        let (next, finished) = match std::mem::replace(&mut *resize, FakeResize::Idle) {
            FakeResize::Prepared { to, before } => match self.install(to) {
                Ok(()) => (FakeResize::Releasing(before), None),
                // A shrink needs no memory: its storage refusing it breaks
                // an invariant, as the bank's does.
                Err(refusal) if to < before.1 => {
                    return Err(DomainError::invariant(format!("the expert bank's storage refused a shrink: {refusal}")));
                }
                Err(refusal) => (FakeResize::Refused(refusal), None),
            },
            // The release taken now, or already by the bank's own thread.
            FakeResize::Releasing(before) => {
                *resize = self.released(before);
                drop(resize);
                return self.advance(wake);
            }
            FakeResize::Released((charged, from)) => {
                let (slots, after) = (self.slots(), self.charged());
                let now = std::time::Instant::now();
                let zero = std::time::Duration::ZERO;
                let times = crate::domain::ResizeTimes {
                    decided: now,
                    queued: zero,
                    planned: zero,
                    trips: Default::default(),
                                        prepared: now,
                    installed: now,
                    released: now,
                };
                let finished = match after < charged {
                    true => BankResized::Shrunk {
                        holding: crate::BankHolding::Experts,
                        from,
                        to: slots,
                        released: charged - after,
                        returned: charged - after,
                        times,
                    },
                    false => BankResized::Grown {
                        holding: crate::BankHolding::Experts,
                        from,
                        to: slots,
                        grown: after - charged,
                        refused: None,
                        times,
                    },
                };
                (FakeResize::Idle, Some(finished))
            }
            FakeResize::Stopped(at) => {
                let stopped = BankResized::Stopped { holding: crate::BankHolding::Experts, at, preempted: true };
                (FakeResize::Idle, Some(stopped))
            }
            FakeResize::Refused(refusal) => {
                let at = self.slots();
                let refused = BankResized::GrowthRefused { holding: crate::BankHolding::Experts, at, refusal };
                (FakeResize::Idle, Some(refused))
            }
            FakeResize::Idle => (FakeResize::Idle, None),
        };
        *resize = next;
        if let Some(finished) = &finished {
            let above = match finished.holding() {
                crate::BankHolding::Host => self.host.load(std::sync::atomic::Ordering::Acquire),
                _ => self.slots().saturating_sub(1) * self.row(),
            };
            self.cache.fit(finished.holding(), above);
        }
        wake.complete();
        Ok(finished)
    }

    /// One layer of one-byte experts, each a row, held in host RAM.
    fn in_gap(&self) -> bool {
        FakeBank::in_gap(self)
    }

    fn wants_gap(&self) -> bool {
        FakeBank::wants_gap(self)
    }

    /// Its chains' encoding never cuts it.
    fn running_begun(&self) -> Option<crate::domain::RunningBegun> {
        None
    }

    fn value(&self, value: crate::memory::ledger::Value) {
        self.cache.value(value);
    }

    fn residency(&self) -> Result<crate::ExpertResidency, DomainError> {
        let experts = self.experts();
        Ok(crate::ExpertResidency {
            experts: std::num::NonZeroU64::new(experts).expect("a fake bank of experts"),
            slots: self.slots(),
            floor: 1,
            ceiling: experts,
            stores: vec![(seismic::StoreIdentity::HostRam, self.charged())],
            // A host tier's host slots, a byte of upload storage each.
            host: std::num::NonZeroU64::new(self.host_ceiling).map(|ceiling| {
                let slots = self.host.load(std::sync::atomic::Ordering::Relaxed);
                let last_resize = *self.host_last_resize.lock().expect("the fake host tier's last resize");
                crate::HostResidency { slots, ceiling: ceiling.get(), bytes: slots, backing: false, last_resize }
            }),
            cover: self.cover(),
            disk_bytes: experts - self.slots(),
            tables: Vec::new(),
            last_resize: *self.last_resize.lock().expect("the fake bank's last resize"),
        })
    }

    fn record_resize(&self, holding: crate::BankHolding, resize: crate::BankResize) {
        let last = match holding {
            crate::BankHolding::Experts => &self.last_resize,
            crate::BankHolding::Host if self.host_ceiling > 0 => &self.host_last_resize,
            holding => unreachable!("the fake bank holds no {holding:?}"),
        };
        *last.lock().expect("the fake bank's last resize") = Some(resize);
    }

    fn cover(&self) -> crate::ExpertCover {
        crate::ExpertCover::after(self.covers.load(std::sync::atomic::Ordering::Acquire))
    }

    /// The fake's waits are its tests' own: none waits for its cover.
    fn wait_covered(&self) -> Result<(), DomainError> {
        assert!(!self.cover().reading, "a test waits for no cover it reads");
        Ok(())
    }
}

impl TestFamily {
    /// As the bank's watcher takes or gives back a group's places
    /// (`ExpertBank::hold_places`): only between flights, an invariant
    /// broken while a step of the bank runs.
    fn in_gap(&self) -> Result<(), String> {
        match &self.bank {
            Some(bank) if !bank.in_gap() => {
                Err(format!("a bank resize while {} steps run", bank.steps.load(std::sync::atomic::Ordering::Relaxed)))
            }
            _ => Ok(()),
        }
    }

    fn submit<L, W, O>(&self, core: L, workspace: W, output: O) -> TestSubmission<L, W, O> {
        match &self.control {
            Some(control) => TestSubmission::Pending(PendingSubmission {
                completion: PendingCompletion(control.clone()),
                core,
                workspace,
                output,
            }),
            None => TestSubmission::Ready(ReadySubmission::new(core, workspace, output)),
        }
    }
}
impl ProgramFamily for TestFamily {
    type TargetSubmission = TestSubmission<TargetLaunchCore, (), crate::TargetOutput>;
    type HeadSubmission = ControlledHeadSubmission;
    type VisionSubmission = PendingFailureSubmission<CompletedVisionWork>;
    type StateSubmission =
        ReadySubmission<crate::StateLaunchCore, crate::NativeGraphWorkspaceLease, ()>;
    fn bind_head(&self, _: &seismic::Charges, _: crate::ResidentHead, _: &ModelDefinition) -> Result<(), String> {
        self.head_bound.set(true);
        Ok(())
    }
    fn bind_vision(&self, _: &seismic::Charges, _: crate::ResidentVision, _: &ModelDefinition) -> Result<(), String> {
        Ok(())
    }
    fn head_is_bound(&self) -> bool {
        self.head_bound.get()
    }
    fn family_graph_replays(&self) -> Vec<(&'static str, seismic::GraphReplays)> {
        Vec::new()
    }
    fn vision_is_bound(&self) -> bool {
        false
    }
    fn state_is_bound(&self) -> bool {
        true
    }
    fn unbind_optional(&self, component: super::OptionalComponent) {
        if component == super::OptionalComponent::Drafter {
            self.head_bound.set(false);
        }
    }

    fn target_weight_bytes(&self) -> Result<u64, &'static str> {
        Ok(self.bank.as_ref().map_or(0, FakeBank::charged))
    }

    fn optional_constant_bytes(&self) -> Result<u64, &'static str> {
        Ok(self.optional.as_ref().map_or(0, seismic::Tensor::charged_bytes))
    }

    fn expert_bank(&self) -> Option<&dyn ElasticBank> {
        self.bank.as_ref().map(|bank| bank as &dyn ElasticBank)
    }

    fn seal_load(&self, seal: crate::experts::LoadComplete) {
        if let Some(bank) = &self.bank {
            bank.seal_load(seal);
        }
    }

    fn group_demand_for(
        &self,
        places: usize,
        max_rows: Option<u64>,
    ) -> Result<crate::memory::ClaimDemand, String> {
        let mut demand = self.group_demand(places)?;
        let arena = self.prefill_arena_bytes_for(places, max_rows);
        if arena > 0 {
            demand.device = demand.device.saturating_add(arena);
        }
        Ok(demand)
    }

    fn prefill_arena_bytes_for(&self, places: usize, max_rows: Option<u64>) -> u64 {
        if places == 0 {
            return 0;
        }
        match max_rows {
            Some(rows) if rows > magnitude_kernels::constants::VERIFY_ROWS => {
                if self.prefill_arena_bytes_per_row > 0 {
                    let bucket = crate::batching::row_class(rows as usize).unwrap_or(rows as usize) as u64;
                    bucket.saturating_mul(self.prefill_arena_bytes_per_row)
                } else {
                    self.prefill_arena_bytes
                }
            }
            None if places > 1 && self.prefill_arena_bytes_per_row > 0 && self.prefill_arena_bytes > 0 => {
                self.prefill_arena_bytes
            }
            _ => 0,
        }
    }

    fn hold_group(
        &self,
        _charges: &seismic::Charges,
        _places: std::num::NonZeroUsize,
        _quiet: super::Quiet,
    ) -> Result<(), crate::resources::AllocationError> {
        self.in_gap().map_err(|detail| crate::resources::AllocationError::Plan(crate::error::InvariantError { context: "a group's places", detail }))
    }

    fn hold_group_for(
        &self,
        charges: &seismic::Charges,
        places: std::num::NonZeroUsize,
        max_rows: Option<u64>,
        quiet: super::Quiet,
    ) -> Result<(), crate::resources::AllocationError> {
        self.hold_group(charges, places, quiet)?;
        let bytes = self.prefill_arena_bytes_for(places.get(), max_rows);
        if self.holds_prefill_arena && bytes > 0 {
            let arena = seismic::Tensor::from_host(charges, seismic::Element::i32(), &[bytes / 4], &vec![0; bytes as usize])
                .map_err(crate::resources::AllocationError::Tensor)?;
            *self.prefill_arena.borrow_mut() = Some(arena);
        }
        Ok(())
    }

    fn release_group(&self, _quiet: super::Quiet) -> Result<Option<Box<dyn FnOnce() + Send>>, String> {
        self.in_gap()?;
        self.prefill_arena.borrow_mut().take();
        Ok(self.release_group_retired.then(|| Box::new(|| {}) as Box<dyn FnOnce() + Send>))
    }

    fn prepared_program_bytes(&self) -> u64 {
        self.programs.device_storage_bytes()
    }
    fn chains(&self, _rows: usize) -> bool {
        true
    }
    fn waiting_group(&self, capacity: usize) -> usize {
        self.waiting.min(capacity)
    }
    fn submit_target(
        &self,
        chain: Chain<ValidatedTargetLaunch>,
        _spare: crate::TargetGraphOutputLease,
        _pressure: &dyn Fn(&dyn ElasticBank) -> Option<crate::domain::RunningPressure>,
    ) -> Result<Chain<Self::TargetSubmission>, crate::programs::ChainRefusal>
    {
        // The fixture runs no kernels, so it plans no readout for logits or
        // selections; feature-only primed chunks with a boundary tensor return
        // a standalone feature readout backed by that boundary tensor.
        if chain.iter().any(|launch| {
            !launch.batch().upload().out_rows.is_empty() && launch.boundary().is_none()
        }) {
            let error = crate::SubmitError::Invariant(crate::InvariantError {
                context: "controlled fixture",
                detail: "the fixture plans no readout for a launch demanding outputs".into(),
            });
            return Err(crate::programs::ChainRefusal { error, chain });
        }
        if REJECTED.with(|rejected| rejected.get()) == Some(0) {
            REJECTED.with(|rejected| rejected.set(Some(chain.len())));
            let error = crate::DeviceError::Execution("the fixture rejects the chain".into());
            return Err(crate::programs::ChainRefusal {
                error: crate::SubmitError::Device(error),
                chain,
            });
        }
        if let Some((required, available)) = CAPACITY_REFUSALS.with(|cell| {
            let (remaining, required, available) = cell.get()?;
            CAPACITY_ATTEMPTS.with(|attempts| attempts.set(attempts.get() + 1));
            if remaining == 0 {
                None
            } else {
                cell.set(Some((remaining - 1, required, available)));
                Some((required, available))
            }
        }) {
            let error = crate::SubmitError::from_call(seismic::CallError::Execution(
                seismic::ExecutionError::AllocationCapacity {
                    required: required.into(),
                    available,
                },
            ));
            return Err(crate::programs::ChainRefusal { error, chain });
        }
        let now = std::time::Instant::now();
        Ok(chain.map(|launch| {
            let (core, _) = launch.into_submission_parts();
            let boundary = core.boundary().cloned();
            let readout = (!core.batch().upload().out_rows.is_empty()).then(|| {
                let tensor = boundary
                    .as_ref()
                    .and_then(|b| b.raw_tensor())
                    .expect("feature-only controlled launch carries a boundary tensor");
                crate::programs::TargetReadoutGraphResult {
                    features: crate::resources::GraphOutputTensor::standalone(tensor),
                    logits: None,
                    selected: None,
                    token_rows: None,
                    window: 0,
                    projected_output_rows: Vec::new(),
                }
            });
            self.submit(
                core,
                (),
                crate::TargetOutput {
                    boundary,
                    readout,
                    commits: crate::CommitSpan {
                        first: now,
                        last: now,
                    },
                    landed_reads: Vec::new(),
                    stored_reads: STORED_READS
                        .with(|reads| std::mem::take(&mut *reads.borrow_mut())),
                    expert_step: EXPERT_STEPS.with(|steps| steps.borrow_mut().pop_front().flatten()),
                    retained: Vec::new(),
                    decode_reactor_banks: Vec::new(),
                    prompt_routes: None,
                    cold_prep: false,
                },
            )
        }))
    }
    fn submit_head(
        &self,
        launch: ValidatedHeadLaunch,
    ) -> Result<Self::HeadSubmission, (crate::SubmitError, ValidatedHeadLaunch)> {
        let (core, workspace, output) = launch.into_submission_parts();
        let control = PendingControl::default();
        control.resolve(Ok(()));
        Ok(ControlledHeadSubmission::Work(PendingSubmission {
            completion: PendingCompletion(control),
            core,
            workspace: (workspace, output),
            output: crate::programs::HeadOutput {
                selected: crate::programs::HeadSelected::Causal,
                landed_reads: Vec::new(),
                expert_steps: Vec::new(),
            },
        }))
    }
    fn submit_vision(
        &self,
        _: ValidatedVisionLaunch,
    ) -> Result<Self::VisionSubmission, (crate::SubmitError, ValidatedVisionLaunch)> {
        panic!("controlled fixture does not submit vision work")
    }
    fn submit_state(
        &self,
        launch: ValidatedStateLaunch,
    ) -> Result<Self::StateSubmission, (crate::SubmitError, ValidatedStateLaunch)> {
        // Like target work, this fixture models ownership and completion only.
        // Numerical copy correctness is qualified by native state tests.
        let (core, workspace) = launch.into_submission_parts();
        Ok(ReadySubmission::new(core, workspace, ()))
    }
}
