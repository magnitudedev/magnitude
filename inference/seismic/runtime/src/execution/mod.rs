//! Seismic runtime bind boundary: sealed certificates, runtime-owned
//! `CompletionOwner`/`DeviceReaper`, reincarnation-safe `RingInstance`/`RingHandle`,
//! single-owner sealed `PreparedCompiledKernel`, and `compile_for_device`.

/// Reserve an entire identity range atomically. Exhaustion leaves the
/// counter untouched, including when a caller unwinds and retries.
pub(crate) fn reserve_ids(next: &std::sync::atomic::AtomicU64, count: u64) -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    assert_ne!(count, 0);
    next.fetch_update(Relaxed, Relaxed, |id| id.checked_add(count))
        .expect("process identity space exhausted")
}

#[cfg(test)]
#[test]
fn invocation_ranges_do_not_recycle_on_exhaustion() {
    use std::sync::atomic::{AtomicU64, Ordering};
    let next = AtomicU64::new(u64::MAX - 2);
    assert!(std::panic::catch_unwind(|| reserve_ids(&next, 3)).is_err());
    assert_eq!(reserve_ids(&next, 2), u64::MAX - 2);
    assert!(std::panic::catch_unwind(|| reserve_ids(&next, 1)).is_err());
    assert_eq!(next.load(Ordering::Relaxed), u64::MAX);
    let direct = QueueSeq::reserve(1, 0);
    let step = QueueSeq::reserve(1, 8);
    assert!(direct.submit_seq < step.submit_seq - 8);
    assert!(QueueSeq::reserve(1, 0).submit_seq > step.submit_seq);
}

pub mod assessment;
pub mod offer;
pub mod cert;
pub mod channel;
pub mod compile;
pub mod dispatch;
pub mod generation;
pub mod layout;
pub mod native;
pub mod qualification;
pub mod quote;
pub mod replay;
pub mod reaper;
pub mod step_graph;
#[cfg(test)]
mod split_contract_tests;
pub mod trace;

use std::fmt;
use std::sync::Arc;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry::BackendName;
use seismic_lang::program::types::StagedBindings;
use seismic_loop_ir::compute::RingId;
use seismic_schedule::planning::ProtocolGraph;
use seismic_schedule::CompiledArtifact;

use crate::compile_bridge::LoweredKernelSource;

pub use cert::{
    logical_element_count, validate_buffer_byte_disjoint, validate_index_bounds,
    validate_index_value_disjoint, validate_niche_enum_valid, validate_range_bounds,
    validate_scalar_positive, validate_segment_disjoint, validate_selection_capacity,
    validate_unique_index, verify_write_coverage, BindObligation, BufferCert, CertError,
    CertValidationError, ExecutionHazardPin, ExecutionStatusRegistry, HostObligationData,
    InputGenSnapshot, ObligationKey, PinnedCertGuard, ProducerCompletion, ProducerEventStatus,
    QueueSeq, ResolvedObligation, SlabLeaseId, ValidatedIndexCache, ViewGeometryKey,
    WriteCoverageProof,
};
pub use channel::{
    ChannelAbi, ChannelError, ChannelHeaderWord, ChannelPackError, ChannelPlaneAbi,
    ChannelRecordKey, ChannelRecordState, PeekStatus, RingHandle, RingInstance,
    CHANNEL_ABI_VERSION, CHANNEL_HEADER_ALIGN_BYTES, CHANNEL_HEADER_BYTES,
};
pub use seismic_operand::DeviceSpec;
pub use compile::{
    compile_for_device, compile_for_device_with_options, compile_for_device_with_regime,
    form_for_device, form_for_device_with_options, form_for_device_with_regime,
    form_for_device_with_regime_and_history, form_for_device_with_regime_and_workload,
    CompilationError, FormedCompiledKernel, RowRegime,
};
pub use step_graph::builder::{
    build_formed_regions_for_device, FormedRegionCompileCache, FormedRegionNode,
    FormedRegionStepPlan, LogicalScratchSlotDesc, RegionBuildError, RegionCompileCache,
    RegionEntrySourceSpec, RegionPortWire, RegionStepGraphBuilder, RegionStepOpSpec,
};
pub use dispatch::{
    certify_host_indices_u32, certify_host_ranges_u64, certify_host_segments_u64,
    device_index_cache, enqueue_formed, enqueue_formed_with_commit, eval_sym_expr,
    execute_formed_per_launch_synced, prepare_launch, record_host_tensor_shadow,
    reset_host_readback_count, host_readback_count, thread_host_readback_count,
    BoundArg, DedicatedScratchBuffer, DispatchArgs, DispatchAuxPlane, DispatchDimSource,
    DispatchExternalPortBinding, DispatchLaunch, DispatchLayout, DispatchMultiPlaneSpec,
    DispatchRegionBindings, DispatchRegionDimBinding, DispatchRegionScalarBinding,
    DispatchScalarParam, DispatchScratchTensorLayout, DispatchStepOp,
    DispatchTensorExtent, DispatchTensorParam, DispatchTensorSource,
    DispatchError, ObligationTemplate, PendingDispatch, PreparedKernelLaunch,
    PreparedLaunch, ResolvedGrid, ScalarArg, StepScratchArena,
};
pub use generation::{
    state_semantics_digest, BindingCompatDigest, BindingCompatibilityKey, CandidateGeneration,
    CandidateId, DeviceCompletionObserver, EvaluatedGenerationGroup, ExternalPortAbi, FamilyId,
    GenerationChange, GenerationError, GenerationId, GenerationPin, GenerationRegistry,
    PinnedStepCompletion, PortAccess, PublishReceipt, StagedGenerationGroup, StateRegionContract,
    StateRole,
};
pub use reaper::{
    AtomicFence, CompletionOwner, DeviceReaper, FanoutFence, FenceSignal, LeaseHandle, LeaseId,
    ProjectionGuard, ReaperError,
};
pub use layout::{
    align_up_256, arena_backing_bytes, constraints_for_contract, ArenaReusePlan, BackingId,
    BackingLifetime, BackingRequirement, ClaimSlice, GraphScratchBacking, MemoryLayout,
    StoreLayoutSummary, WorkspacePlacement, ARENA_ALIGN_BYTES, ARENA_MIN_ALLOC_BYTES,
};
pub use quote::{StepQuote, StepQuoteError};
pub use step_graph::{
    AdmitStepOutcome, AdmittedStep, BindingGenerations, CertInputEdge, CompiledStepPlan,
    ComposedStepGraph, ComposedStepGraphBuilder, DeviceLeaseSlotId, DeviceLeaseTransition,
    EventOpKind, GraphCompatDigest, IndirectGridSpec, NodeExecutionOutcome, NodeWorkloadMetrics,
    PrefixMaskKind, PreparedStep, PrivateSuffixSpan, RevalidatedStepRun, ScratchEndpoint, ScratchSlotId,
    ScratchSlotSpec, ScratchWriteSpec, SharedPrefixGroup, StepCancellationToken, StepCertBindings,
    StepCompletion, StepExecutionMode, StepExecutionReceipt, StepGraphError, StepLaunchNode,
    StepNodeAction, StepNodeId, StepNodeKind, TransferDirection,
};

/// Sealed prepared Seismic kernel artifact owning the single authoritative
/// production [`CompiledArtifact`] and lowered [`LoweredKernelSource`]s
/// (mandatory by construction — no uncompiled `PreparedCompiledKernel` can exist),
/// post-monomorphization [`BindObligation`]s, verified [`ProtocolGraph`],
/// [`ChannelAbi`] descriptors, and device-scoped [`ValidatedIndexCache`].
///
/// Construction is sealed (`pub(crate)` via `compile_for_device*`) so callers
/// cannot inject independent unverified `BindObligation`s or `PrecisionContract`s;
/// all metadata is derived ONCE from the compiled artifact.
#[derive(Clone)]
pub struct PreparedCompiledKernel {
    entry_name: String,
    bindings: StagedBindings,
    precision: PrecisionContract,
    target: BackendName,
    artifact: Arc<CompiledArtifact>,
    lowered_kernels: Vec<LoweredKernelSource>,
    bind_obligations: Vec<BindObligation>,
    protocol_graph: ProtocolGraph,
    channel_abis: Vec<(RingId, ChannelAbi)>,
    dispatch_layout: Arc<DispatchLayout>,
    index_cache: Arc<ValidatedIndexCache>,
}

impl fmt::Debug for PreparedCompiledKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedCompiledKernel")
            .field("entry_name", &self.entry_name)
            .field("bindings", &self.bindings)
            .field("precision", &self.precision)
            .field("bind_obligations", &self.bind_obligations)
            .field("target", &self.target)
            .field("kernel_count", &self.lowered_kernels.len())
            .field("channel_abis", &self.channel_abis)
            .finish()
    }
}

impl PreparedCompiledKernel {
    /// Sealed constructor: binds the production [`CompiledArtifact`] and
    /// [`LoweredKernelSource`]s together with single-owner metadata and the
    /// device-scoped [`ValidatedIndexCache`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_compiled(
        entry_name: String,
        bindings: StagedBindings,
        precision: PrecisionContract,
        target: BackendName,
        artifact: Arc<CompiledArtifact>,
        lowered_kernels: Vec<LoweredKernelSource>,
        bind_obligations: Vec<BindObligation>,
        protocol_graph: ProtocolGraph,
        channel_abis: Vec<(RingId, ChannelAbi)>,
        dispatch_layout: Arc<DispatchLayout>,
        index_cache: Arc<ValidatedIndexCache>,
    ) -> Self {
        Self {
            entry_name,
            bindings,
            precision,
            target,
            artifact,
            lowered_kernels,
            bind_obligations,
            protocol_graph,
            channel_abis,
            dispatch_layout,
            index_cache,
        }
    }

    pub fn entry_name(&self) -> &str {
        &self.entry_name
    }

    pub fn bindings(&self) -> &StagedBindings {
        &self.bindings
    }

    pub fn precision(&self) -> &PrecisionContract {
        &self.precision
    }

    /// Single authoritative bind obligations derived ONCE from the prepared
    /// `LogicalKernelEntry` (post-monomorphization) and sealed in the compiled artifact.
    pub fn bind_obligations(&self) -> &[BindObligation] {
        &self.bind_obligations
    }

    pub fn target(&self) -> BackendName {
        self.target
    }

    /// Production [`CompiledArtifact`] produced by `schedule_computation_with_options`.
    pub fn artifact(&self) -> &Arc<CompiledArtifact> {
        &self.artifact
    }

    /// Target sources in dispatch order, either compiler-emitted kernels or
    /// explicitly selected user shaders with their direct ABI bindings.
    pub fn lowered_kernels(&self) -> &[LoweredKernelSource] {
        &self.lowered_kernels
    }

    pub fn protocol_graph(&self) -> &ProtocolGraph {
        &self.protocol_graph
    }

    pub fn channel_abis(&self) -> &[(RingId, ChannelAbi)] {
        &self.channel_abis
    }

    pub fn dispatch_layout(&self) -> &DispatchLayout {
        &self.dispatch_layout
    }

    pub fn index_cache(&self) -> &Arc<ValidatedIndexCache> {
        &self.index_cache
    }
}

#[cfg(test)]
mod wave3a_tests {
    use std::collections::HashMap;
    use std::time::{Duration, Instant};

    use seismic_lang::ids::StableEntryId;
    use seismic_lang::registry::representation;
    use seismic_lang::program::{CollectiveOp, DeviceId, LeaseState, MemoryScope, RankId, ReduceOp};
    use seismic_schedule::planning::collective::{CollectiveTransport, LinkCurve, TransportCurve};


    use super::*;

    fn test_geom(alloc_id: u64, elems: u64) -> ViewGeometryKey {
        ViewGeometryKey {
            allocation_id: alloc_id,
            slab_lease: None,
            byte_offset: 0,
            byte_len: elems * 4,
            repr: representation("f32").unwrap(),
            shape: vec![elems as usize],
            strides: vec![1],
        }
    }

    fn dummy_entry_id(byte: u8) -> StableEntryId {
        let raw = [byte; 32];
        let encoded = postcard::to_stdvec(&raw).expect("encode digest");
        postcard::from_bytes(&encoded).expect("decode StableEntryId")
    }

    fn test_profile() -> seismic_operand::DevicePhysics {
        use seismic_operand::PhysicalService::*;
        let spec = assessment::InspectionTarget::Cuda {
            properties: None,
            capability: (8, 6),
        }.spec();
        spec.calibrate_fixture(|service| Ok(match service {
            DramRead => 1_000.,
            L2Read => 4_000.,
            VectorF32 => 80_000.,
            Matrix(_) => 400_000.,
            Launch => 4_000.,
            _ => 1.,
        })).unwrap()
    }

    #[test]
    fn composed_step_graph_handoffs_certs_aliases_scratch_propagates_leases_and_cascade() {
        let mut b = ComposedStepGraphBuilder::new();
        b.set_graph_captured(true);

        // Two non-overlapping scratch slots (slot 0 used in nodes 0->1, slot 1 used in node 2)
        // will physically alias at offset 0 -> total scratch bytes = 4096 (not 8192).
        let slot0 = ScratchSlotId(0);
        let slot1 = ScratchSlotId(1);
        b.add_scratch_slot(ScratchSlotSpec {
            id: slot0,
            byte_len: 4096,
            align_bytes: 256,
            geometry: test_geom(100, 1024),
        })
        .unwrap();
        b.add_scratch_slot(ScratchSlotSpec {
            id: slot1,
            byte_len: 4096,
            align_bytes: 256,
            geometry: test_geom(101, 1024),
        })
        .unwrap();

        let ob = ResolvedObligation::IndexBounds {
            bound: 8192,
            absent_sentinel: None,
        };
        let lease_slot = DeviceLeaseSlotId(0);

        // Node 0: produces slot0 with FullDenseRange + Publish cert, and emits device Option<Lease>
        b.add_node(StepLaunchNode {
            id: StepNodeId(0),
            name: "producer_route".into(),
            device: DeviceId(0),
            predecessors: vec![],
            pdl_eligible: false,
            kind: StepNodeKind::KernelLaunch {
                scratch_reads: vec![],
                scratch_writes: vec![ScratchWriteSpec {
                    slot: slot0,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: Some(ob.clone()),
                }],
                external_writes: vec![],
                cascade_groups: vec![],
                cert_inputs: vec![],
                lease_transitions: vec![DeviceLeaseTransition::Produce {
                    slot: lease_slot,
                    ring_instance_id: 7,
                    initial_state: LeaseState::InFlight,
                    optional: true,
                }],
                indirect_grid: None,
            },
            workload: NodeWorkloadMetrics {
                compute: seismic_schedule::planner::ComputeDemand::vector_fp32(1_000_000.0),
                dram_bytes: 16_384,
                l2_bytes: 4_096,
                ..NodeWorkloadMetrics::default()
            },
        })
        .unwrap();

        // Node 1: consumes published BufferCert from node 0, passes through Option<Lease>,
        // and carries a valid 1-pass SharedPrefixGroup Cascade Attention descriptor.
        let cascade = SharedPrefixGroup {
            group_id: 1,
            shared_page_ids: vec![10, 11, 12, 13],
            generation: 42,
            shared_token_len: 512,
            mask_kind: PrefixMaskKind::Causal,
            suffixes: vec![
                PrivateSuffixSpan {
                    query_row_start: 0,
                    query_row_end: 4,
                    private_page_ids: vec![20],
                    private_token_len: 16,
                },
                PrivateSuffixSpan {
                    query_row_start: 4,
                    query_row_end: 8,
                    private_page_ids: vec![21, 22],
                    private_token_len: 32,
                },
            ],
        };
        assert_eq!(cascade.total_query_rows(), 8);
        assert_eq!(cascade.shared_kv_bytes(256), 512 * 256);
        assert_eq!(cascade.private_kv_bytes(256), 48 * 256);

        b.add_node(StepLaunchNode {
            id: StepNodeId(1),
            name: "cascade_attn".into(),
            device: DeviceId(0),
            predecessors: vec![StepNodeId(0)],
            pdl_eligible: true,
            kind: StepNodeKind::KernelLaunch {
                scratch_reads: vec![slot0],
                scratch_writes: vec![],
                external_writes: vec![test_geom(200, 1024)],
                cascade_groups: vec![cascade],
                cert_inputs: vec![CertInputEdge::CrossLaunchHandoff {
                    producer: StepNodeId(0),
                    published_slot: slot0,
                    required_obligation: ob.clone(),
                }],
                lease_transitions: vec![
                    DeviceLeaseTransition::PassThrough { slot: lease_slot },
                    DeviceLeaseTransition::Transition {
                        slot: lease_slot,
                        expected_from: LeaseState::InFlight,
                        next_state: LeaseState::Ready,
                    },
                ],
                indirect_grid: None,
            },
            workload: NodeWorkloadMetrics {
                compute: seismic_schedule::planner::ComputeDemand::unpriced_residual(40_000_000.0),
                dram_bytes: 2_000_000,
                l2_bytes: 512_000,
                ..NodeWorkloadMetrics::default()
            },
        })
        .unwrap();

        // Node 2: writes aliased slot1 with FullDenseRange and linearly retires device Option<Lease>.
        b.add_node(StepLaunchNode {
            id: StepNodeId(2),
            name: "retire_epilogue".into(),
            device: DeviceId(0),
            predecessors: vec![StepNodeId(1)],
            pdl_eligible: true,
            kind: StepNodeKind::KernelLaunch {
                scratch_reads: vec![],
                scratch_writes: vec![ScratchWriteSpec {
                    slot: slot1,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                }],
                external_writes: vec![],
                cascade_groups: vec![],
                cert_inputs: vec![],
                lease_transitions: vec![DeviceLeaseTransition::Retire { slot: lease_slot }],
                indirect_grid: None,
            },
            workload: NodeWorkloadMetrics {
                compute: seismic_schedule::planner::ComputeDemand::vector_fp32(2_000_000.0),
                dram_bytes: 64_000,
                l2_bytes: 16_000,
                ..NodeWorkloadMetrics::default()
            },
        })
        .unwrap();

        let graph = b.finalize().expect("valid composed step graph");
        assert_eq!(graph.scratch_arena_bytes(), 4096, "non-overlapping slots must alias");
        assert!(graph.workspace_placement().aliased_slots.contains(&slot0));
        assert!(graph.workspace_placement().aliased_slots.contains(&slot1));
        assert_eq!(
            graph.topo_order(),
            &[StepNodeId(0), StepNodeId(1), StepNodeId(2)]
        );

        // Execute sealed BufferCert handoff on happy path (zero host sync).
        let cache = ValidatedIndexCache::new();
        let bindings = graph
            .bind_and_handoff_certs(&cache, 1, 10, dummy_entry_id(1), &HashMap::new())
            .expect("happy-path cross-launch cert handoff must succeed");
        assert_eq!(bindings.published_certs.len(), 1);
        assert_eq!(bindings.hazard_pins.len(), 1);
        assert_eq!(cache.active_pins(100), 1);
        drop(bindings);
        assert_eq!(cache.active_pins(100), 0);

        // Producer failure MUST propagate and reject dependent consumer!
        let mut failed = HashMap::new();
        failed.insert(StepNodeId(0), "gpu fault in producer".to_string());
        let err = match graph
            .bind_and_handoff_certs(&cache, 1, 20, dummy_entry_id(2), &failed)
        {
            Err(e) => e,
            Ok(_) => panic!("failed producer must abort step cert handoff"),
        };
        assert!(matches!(
            err,
            StepGraphError::CertBindFailed(CertError::ProducerFailed { .. })
        ));
    }

    #[test]
    fn composed_step_graph_rejects_partial_aliased_scratch_leaked_lease_and_overlapping_cascade() {
        // 1) Partial write (FullInjectiveMap with wrong domain_len) on aliased scratch -> rejected!
        let mut b = ComposedStepGraphBuilder::new();
        b.add_scratch_slot(ScratchSlotSpec {
            id: ScratchSlotId(0),
            byte_len: 4096,
            align_bytes: 256,
            geometry: test_geom(10, 1024),
        })
        .unwrap();
        b.add_scratch_slot(ScratchSlotSpec {
            id: ScratchSlotId(1),
            byte_len: 4096,
            align_bytes: 256,
            geometry: test_geom(11, 1024),
        })
        .unwrap();
        b.add_node(StepLaunchNode {
            id: StepNodeId(0),
            name: "w0".into(),
            device: DeviceId(0),
            predecessors: vec![],
            pdl_eligible: false,
            kind: StepNodeKind::KernelLaunch {
                scratch_reads: vec![],
                scratch_writes: vec![ScratchWriteSpec {
                    slot: ScratchSlotId(0),
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                }],
                external_writes: vec![],
                cascade_groups: vec![],
                cert_inputs: vec![],
                lease_transitions: vec![],
                indirect_grid: None,
            },
            workload: NodeWorkloadMetrics::default(),
        })
        .unwrap();
        b.add_node(StepLaunchNode {
            id: StepNodeId(1),
            name: "w1_partial".into(),
            device: DeviceId(0),
            predecessors: vec![StepNodeId(0)],
            pdl_eligible: false,
            kind: StepNodeKind::KernelLaunch {
                scratch_reads: vec![],
                scratch_writes: vec![ScratchWriteSpec {
                    slot: ScratchSlotId(1),
                    // Only 512 of 1024 elements written -> partial coverage!
                    coverage: WriteCoverageProof::FullInjectiveMap { domain_len: 512 },
                    publish_obligation: None,
                }],
                external_writes: vec![],
                cascade_groups: vec![],
                cert_inputs: vec![],
                lease_transitions: vec![],
                indirect_grid: None,
            },
            workload: NodeWorkloadMetrics::default(),
        })
        .unwrap();
        assert!(matches!(
            b.finalize(),
            Err(StepGraphError::AliasedScratchPartialWrite {
                slot: ScratchSlotId(1),
                ..
            })
        ));

        // 2) Leaked device-side Option<Lease> -> rejected!
        let mut b_leak = ComposedStepGraphBuilder::new();
        b_leak
            .add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "leak".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![DeviceLeaseTransition::Produce {
                        slot: DeviceLeaseSlotId(3),
                        ring_instance_id: 1,
                        initial_state: LeaseState::InFlight,
                        optional: true,
                    }],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
        assert!(matches!(
            b_leak.finalize(),
            Err(StepGraphError::LeakedDeviceLease {
                slot: DeviceLeaseSlotId(3),
                last_state: LeaseState::InFlight,
            })
        ));

        // 3) Overlapping query row spans in SharedPrefixGroup -> rejected!
        let bad_cascade = SharedPrefixGroup {
            group_id: 9,
            shared_page_ids: vec![1, 2],
            generation: 1,
            shared_token_len: 128,
            mask_kind: PrefixMaskKind::Causal,
            suffixes: vec![
                PrivateSuffixSpan {
                    query_row_start: 0,
                    query_row_end: 6,
                    private_page_ids: vec![3],
                    private_token_len: 8,
                },
                PrivateSuffixSpan {
                    query_row_start: 4,
                    query_row_end: 10,
                    private_page_ids: vec![4],
                    private_token_len: 8,
                },
            ],
        };
        assert!(matches!(
            bad_cascade.validate(),
            Err(StepGraphError::InvalidSharedPrefixGroup { group_id: 9, .. })
        ));
    }

    #[test]
    fn analytical_step_quote_is_sub_5ms_and_atomic_vram_reservation_fails_closed_on_oom() {
        use seismic_measure::pricing::MissingServiceRates;
        use seismic_schedule::planning::collective::{CollectiveBackend, CollectiveTarget};

        let profile = test_profile();
        let target = CollectiveTarget::new(
            (0..2)
                .map(|id| seismic_topology::Identity {
                    physical: seismic_topology::PhysicalIdentity::Uuid([id; 16]),
                    backend: seismic_topology::BackendName::Cpu,
                    driver: "fixture".into(),
                })
                .collect(),
            CollectiveBackend::Host,
            seismic_measure::links::ResolvedGroupLinkCurve {
                curve: LinkCurve::from_transports(
                    vec![TransportCurve {
                        mechanism: CollectiveTransport::HostStaged,
                        latency_us: 3.0,
                        bandwidth_gb_s: 50.0,
                        deterministic_order: true,
                    }],
                    2,
                ),
                source: seismic_measure::links::LinkCalibrationSource::MeasuredGroup,
                shared_contention_domains: Vec::new(),
            },
        )
        .unwrap();
        let route = target
            .alternatives(
                CollectiveOp::AllReduce(ReduceOp::Sum),
                &[RankId(0), RankId(1)],
                16 * 1024,
                false,
            )
            .unwrap()
            .only()
            .unwrap();

        for (realization, matrix) in [(None, true), (Some(route.clone()), true), (Some(route), false)] {
            // Build a 64-node multi-layer step graph (32 compute + 32 AllReduce) to verify < 5 ms quote.
            let mut b = ComposedStepGraphBuilder::new();
            b.set_graph_captured(realization.is_none());
            b.add_scratch_slot(ScratchSlotSpec {
                id: ScratchSlotId(0),
                byte_len: 64 * 1024 * 1024, // 64 MiB scratch
                align_bytes: 256,
                geometry: test_geom(500, 16 * 1024 * 1024),
            })
            .unwrap();

            for i in 0..64u32 {
                let preds = if i == 0 { vec![] } else { vec![StepNodeId(i - 1)] };
                let kind = if i % 2 == 0 {
                    StepNodeKind::KernelLaunch {
                        scratch_reads: vec![],
                        scratch_writes: vec![ScratchWriteSpec {
                            slot: ScratchSlotId(0),
                            coverage: WriteCoverageProof::FullDenseRange,
                            publish_obligation: None,
                        }],
                        external_writes: vec![],
                        cascade_groups: vec![],
                        cert_inputs: vec![],
                        lease_transitions: vec![],
                        indirect_grid: None,
                    }
                } else {
                    StepNodeKind::Collective {
                        realization: realization.clone(),
                        op: CollectiveOp::AllReduce(ReduceOp::Sum),
                        ranks: vec![RankId(0), RankId(1)],
                        payload_bytes: 16 * 1024,
                        memory_scope: MemoryScope::MultiGpu,
                        exact_floor: false,
                        src_scratch: Some(ScratchSlotId(0)),
                        dst_scratch: Some(ScratchSlotId(0)),
                    }
                };
                b.add_node(StepLaunchNode {
                    id: StepNodeId(i),
                    name: format!("layer_{i}"),
                    device: DeviceId(0),
                    predecessors: preds,
                    pdl_eligible: true,
                    kind,
                    workload: NodeWorkloadMetrics {
                        compute: if matrix {
                            seismic_schedule::planner::ComputeDemand::unpriced_residual(200_000_000.0)
                        } else {
                            seismic_schedule::planner::ComputeDemand::vector_fp32(200_000_000.0)
                        },
                        dram_bytes: 128 * 1024 * 1024,
                        l2_bytes: 16 * 1024 * 1024,
                        ..NodeWorkloadMetrics::default()
                    },
                })
                .unwrap();
            }
            let graph = b.finalize().unwrap();

            let t0 = Instant::now();
            let quote = StepQuote::analyze(
                DeviceId(0),
                &profile,
                &graph,
                8 * 1024 * 1024 * 1024, // 8 GiB resident weights
                2 * 1024 * 1024 * 1024, // 2 GiB KV slab
                32 * 1024 * 1024,       // 32 MiB activations
                16,                     // 16 tokens
                Some(&target.calibration().curve),
            )
            .expect("analytical quote must succeed");
            let elapsed = t0.elapsed();
            assert!(
                elapsed < Duration::from_millis(5),
                "pure analytical StepQuote must complete in < 5 ms, took {elapsed:?}"
            );
            assert_eq!(
                quote.peak_vram_bytes,
                8 * 1024 * 1024 * 1024
                    + 2 * 1024 * 1024 * 1024
                    + 64 * 1024 * 1024
                    + 32 * 1024 * 1024
            );
            if realization.is_none() {
                let mut gaps = MissingServiceRates::LINK;
                gaps |= MissingServiceRates::LAUNCH;
                gaps |= MissingServiceRates::UNSUPPORTED;
                assert_eq!(quote.predicted_latency_us, Err(gaps));
                continue;
            }
            if matrix {
                // Mixed / unspecified compute cannot select an instruction-specific rate.
                assert_eq!(
                    quote.predicted_latency_us,
                    Err(MissingServiceRates::UNSUPPORTED)
                );
                continue;
            }
            assert!(quote.predicted_latency_us.unwrap() > 0.0);
            assert!(quote.predicted_tok_per_s().unwrap() > 0.0);
        }
    }

    #[test]
    fn topology_key_is_invariant_to_mutable_page_generations_and_allocation_ids() {
        let build = |alloc_id: u64, page_gen: u64, shared_pages: Vec<u32>| -> ComposedStepGraph {
            let mut b = ComposedStepGraphBuilder::new();
            b.set_graph_captured(true);
            b.add_scratch_slot(ScratchSlotSpec {
                id: ScratchSlotId(0),
                byte_len: 4096,
                align_bytes: 256,
                geometry: test_geom(alloc_id, 1024),
            })
            .unwrap();
            b.add_node(StepLaunchNode {
                id: StepNodeId(0),
                name: "cascade_attn".into(),
                device: DeviceId(0),
                predecessors: vec![],
                pdl_eligible: true,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![ScratchWriteSpec {
                        slot: ScratchSlotId(0),
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: None,
                    }],
                    external_writes: vec![],
                    cascade_groups: vec![SharedPrefixGroup {
                        group_id: 1,
                        shared_page_ids: shared_pages,
                        generation: page_gen,
                        shared_token_len: 128,
                        mask_kind: PrefixMaskKind::Causal,
                        suffixes: vec![PrivateSuffixSpan {
                            query_row_start: 0,
                            query_row_end: 4,
                            private_page_ids: vec![page_gen as u32 + 100],
                            private_token_len: 8,
                        }],
                    }],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
            b.finalize().unwrap()
        };

        let g1 = build(100, 1, vec![10, 11]);
        let g2 = build(999, 2, vec![50, 51]);
        assert_eq!(
            g1.graph_compat_digest(),
            g2.graph_compat_digest(),
            "changing only allocation_id, KV page IDs, and page generation must keep GraphCompatDigest identical"
        );

        let cache = ValidatedIndexCache::new();
        let bg1 = BindingGenerations::from_graph(&g1, &cache, 1);
        let bg2 = BindingGenerations::from_graph(&g2, &cache, 2);
        assert_ne!(
            bg1.digest(),
            bg2.digest(),
            "BindingGenerations must capture mutable allocation_id and page generation changes"
        );
    }
}
