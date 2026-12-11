//! Seismic v2 runtime bind boundary: sealed certificates, runtime-owned
//! `CompletionOwner`/`DeviceReaper`, reincarnation-safe `RingInstance`/`RingHandle`,
//! single-owner sealed `PreparedKernelV2`, and `compile_v2_for_device`.

pub mod cert;
pub mod channel;
pub mod compile;
pub mod quote;
pub mod reaper;
pub mod step_graph;

use std::fmt;
use std::sync::Arc;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry::BackendName;
use seismic_lang::v2::types::StagedBindings;
use seismic_loop_ir::v2::RingId;
use seismic_schedule::v2::ProtocolGraphV2;
use seismic_schedule::CompiledArtifact;

use crate::compile_bridge::LoweredKernelSource;

pub use cert::{
    logical_element_count, validate_buffer_byte_disjoint, validate_index_bounds,
    validate_index_value_disjoint, validate_niche_enum_valid, validate_range_bounds,
    validate_scalar_positive, validate_segment_disjoint, validate_selection_capacity,
    validate_unique_index, verify_write_coverage, BindObligation, BufferCert, CertError,
    CertValidationError, ExecutionHazardPin, ExecutionStatusRegistry, HostObligationData,
    InputGenSnapshot, ObligationKey, PinnedCertGuard, ProducerCompletion, ProducerEventStatus,
    QueueSeq, ResolvedObligation, ValidatedIndexCache, ViewGeometryKey, WriteCoverageProof,
};
pub use channel::{
    ChannelAbiV2, ChannelError, ChannelHeaderWord, ChannelPackError, ChannelPlaneAbi,
    ChannelRecordKey, ChannelRecordState, PeekStatus, RingHandle, RingInstance,
    CHANNEL_ABI_VERSION, CHANNEL_HEADER_ALIGN_BYTES, CHANNEL_HEADER_BYTES,
};
pub use compile::{
    compile_v2_for_device, compile_v2_for_device_with_options, CompileV2Error, DeviceProfile,
};
pub use reaper::{
    AtomicFence, CompletionOwner, DeviceReaper, FanoutFence, FenceSignal, LeaseHandle, LeaseId,
    ProjectionGuard, ReaperError,
};
pub use quote::{
    reserve_multi_device_step, MultiDeviceReserveOutcome, ReserveOutcome, StepQuote,
    StepQuoteError, VramLedger, VramReservation,
};
pub use step_graph::{
    CertInputEdge, ComposedStepGraph, ComposedStepGraphBuilder, DeviceLeaseSlotId,
    DeviceLeaseTransition, NodeWorkloadMetrics, PrefixMaskKind, PrivateSuffixSpan,
    ScratchArenaPlan, ScratchSlotId, ScratchSlotSpec, ScratchWriteSpec, SharedPrefixGroup,
    StepCertBindings, StepGraphError, StepLaunchNode, StepNodeId, StepNodeKind,
};

/// Sealed prepared Seismic v2 kernel artifact owning the single authoritative
/// production [`CompiledArtifact`] and lowered [`LoweredKernelSource`]s
/// (mandatory by construction — no uncompiled `PreparedKernelV2` can exist),
/// post-monomorphization [`BindObligation`]s, verified [`ProtocolGraphV2`],
/// [`ChannelAbiV2`] descriptors, and device-scoped [`ValidatedIndexCache`].
///
/// Construction is sealed (`pub(crate)` via `compile_v2_for_device*`) so callers
/// cannot inject independent unverified `BindObligation`s or `PrecisionContract`s;
/// all metadata is derived ONCE from the compiled artifact.
#[derive(Clone)]
pub struct PreparedKernelV2 {
    entry_name: String,
    bindings: StagedBindings,
    precision: PrecisionContract,
    target: BackendName,
    artifact: Arc<CompiledArtifact>,
    lowered_kernels: Vec<LoweredKernelSource>,
    bind_obligations: Vec<BindObligation>,
    protocol_graph: ProtocolGraphV2,
    channel_abis: Vec<(RingId, ChannelAbiV2)>,
    index_cache: Arc<ValidatedIndexCache>,
}

impl fmt::Debug for PreparedKernelV2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedKernelV2")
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

impl PreparedKernelV2 {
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
        protocol_graph: ProtocolGraphV2,
        channel_abis: Vec<(RingId, ChannelAbiV2)>,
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
    /// `LogicalEntryV2` (post-monomorphization) and sealed in the compiled artifact.
    pub fn bind_obligations(&self) -> &[BindObligation] {
        &self.bind_obligations
    }

    pub fn target(&self) -> BackendName {
        self.target
    }

    /// Production [`CompiledArtifact`] produced by `schedule_program_v2_with_options`.
    pub fn artifact(&self) -> &Arc<CompiledArtifact> {
        &self.artifact
    }

    /// Lowered target kernel sources emitted through our ONE production
    /// `compile_bridge::lower_kernel_to_source` 4-backend emitter.
    pub fn lowered_kernels(&self) -> &[LoweredKernelSource] {
        &self.lowered_kernels
    }

    pub fn protocol_graph(&self) -> &ProtocolGraphV2 {
        &self.protocol_graph
    }

    pub fn channel_abis(&self) -> &[(RingId, ChannelAbiV2)] {
        &self.channel_abis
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
    use seismic_lang::v2::{CollectiveOp, DeviceId, LeaseState, MemoryScope, RankId, ReduceOp};
    use seismic_schedule::v2::collective::{CollectiveTransport, LinkCurve, TransportCurve};

    use crate::hardware_profile::{HardwareProfile, L2Capacity};

    use super::*;

    fn test_geom(alloc_id: u64, elems: u64) -> ViewGeometryKey {
        ViewGeometryKey {
            allocation_id: alloc_id,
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

    fn test_profile() -> HardwareProfile {
        HardwareProfile {
            stream_bw_gb_s: 1_000.0,
            l2_bw_gb_s: 4_000.0,
            vec_fp32_tflops: 80.0,
            tc_tflops: Some(400.0),
            tc_tflops_s8: Some(800.0),
            sfu_ops_per_clk: 16.0,
            clock_ghz: 2.5,
            launch_overhead_us: 4.0,
            mem_latency_ns: 250.0,
            l2_capacity: L2Capacity::Reported(64 * 1024 * 1024),
            l1d_bytes: 0,
        }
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
            },
            workload: NodeWorkloadMetrics {
                flops: 1_000_000,
                dram_bytes: 16_384,
                l2_bytes: 4_096,
                uses_tensor_core: false,
                uses_int8_tc: false,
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
            },
            workload: NodeWorkloadMetrics {
                flops: 40_000_000,
                dram_bytes: 2_000_000,
                l2_bytes: 512_000,
                uses_tensor_core: true,
                uses_int8_tc: false,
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
            },
            workload: NodeWorkloadMetrics {
                flops: 2_000_000,
                dram_bytes: 64_000,
                l2_bytes: 16_000,
                uses_tensor_core: false,
                uses_int8_tc: false,
            },
        })
        .unwrap();

        let graph = b.finalize().expect("valid composed step graph");
        assert_eq!(graph.scratch_arena_bytes(), 4096, "non-overlapping slots must alias");
        assert!(graph.scratch_plan().aliased_slots.contains(&slot0));
        assert!(graph.scratch_plan().aliased_slots.contains(&slot1));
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
        let profile = test_profile();
        let link = LinkCurve::from_transports(
            vec![
                TransportCurve {
                    mechanism: CollectiveTransport::DirectP2p,
                    latency_us: 3.0,
                    bandwidth_gb_s: 50.0,
                    deterministic_order: true,
                },
                TransportCurve {
                    mechanism: CollectiveTransport::RingDma,
                    latency_us: 15.0,
                    bandwidth_gb_s: 300.0,
                    deterministic_order: true,
                },
            ],
            4,
        );

        // Build a 64-node multi-layer step graph (32 compute + 32 AllReduce) to verify < 5 ms quote.
        let mut b = ComposedStepGraphBuilder::new();
        b.set_graph_captured(true);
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
                }
            } else {
                StepNodeKind::Collective {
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
                    flops: 200_000_000,
                    dram_bytes: 128 * 1024 * 1024,
                    l2_bytes: 16 * 1024 * 1024,
                    uses_tensor_core: true,
                    uses_int8_tc: false,
                },
            })
            .unwrap();
        }
        let graph = b.finalize().unwrap();

        let ledger0 = VramLedger::new(DeviceId(0), 16 * 1024 * 1024 * 1024); // 16 GiB
        let t0 = Instant::now();
        let quote = StepQuote::analyze(
            DeviceId(0),
            &profile,
            &graph,
            8 * 1024 * 1024 * 1024, // 8 GiB resident weights
            2 * 1024 * 1024 * 1024, // 2 GiB KV slab
            32 * 1024 * 1024,       // 32 MiB activations
            16,                     // 16 tokens
            Some(&link),
            ledger0.generation(),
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
        assert!(quote.predicted_latency_us > 0.0);
        assert!(quote.predicted_tok_per_s > 0.0);

        // Atomic reservation succeeds and RAII drop releases VRAM cleanly.
        let res = match ledger0.reserve_step_vram(&quote) {
            ReserveOutcome::Reserved(r) => r,
            other => panic!("expected Reserved, got {other:?}"),
        };
        assert_eq!(ledger0.reserved_bytes(), quote.peak_vram_bytes);

        // Second concurrent reservation exceeding 16 GiB fails closed with Infeasible (OOM).
        assert!(matches!(
            ledger0.reserve_step_vram(&quote),
            ReserveOutcome::Infeasible { .. }
        ));

        drop(res);
        assert_eq!(ledger0.reserved_bytes(), 0);

        // Updating capacity bumps generation -> old quote rejected as Stale.
        ledger0.update_capacity(12 * 1024 * 1024 * 1024);
        assert!(matches!(
            ledger0.reserve_step_vram(&quote),
            ReserveOutcome::Stale { .. }
        ));

        // Multi-device all-or-nothing rollback when rank 1 is OOM:
        let dev0 = VramLedger::new(DeviceId(0), 16 * 1024 * 1024 * 1024);
        let dev1 = VramLedger::new(DeviceId(1), 4 * 1024 * 1024 * 1024); // Too small for 10+ GiB!
        let q0 = StepQuote::analyze(
            DeviceId(0),
            &profile,
            &graph,
            8 * 1024 * 1024 * 1024,
            2 * 1024 * 1024 * 1024,
            0,
            16,
            Some(&link),
            dev0.generation(),
        )
        .unwrap();
        let q1 = StepQuote::analyze(
            DeviceId(1),
            &profile,
            &graph,
            8 * 1024 * 1024 * 1024,
            2 * 1024 * 1024 * 1024,
            0,
            16,
            Some(&link),
            dev1.generation(),
        )
        .unwrap();
        assert!(matches!(
            reserve_multi_device_step(&[(&dev0, &q0), (&dev1, &q1)]),
            MultiDeviceReserveOutcome::Infeasible {
                device: DeviceId(1),
                ..
            }
        ));
        assert_eq!(
            dev0.reserved_bytes(),
            0,
            "failed multi-device reservation must atomically roll back rank 0"
        );
    }
}
