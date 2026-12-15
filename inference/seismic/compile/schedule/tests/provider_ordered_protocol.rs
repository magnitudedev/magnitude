mod common;

use seismic_measure::links::{
    CollectiveAlgorithm, LinkCurve, LinkTransportKind as CollectiveTransport, TransportCurve,
};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::program::{CollectiveOp, MemoryScope, RankId, ReduceOp};
use seismic_loop_ir::compute::{
    EntryInstanceId, IterationDomain, LeaseValId, MemoryEffect, PublishScope, RingId, SourceOrigin,
};
use seismic_loop_ir::{AxisId, PureExpr, StmtId, SymExpr, TensorId, WorkDomainId};
use seismic_operand::{BindRequirement, DeviceSpec};
use seismic_schedule::scratch::DerivedFenceScope;
use seismic_schedule::planning::collective::CollectiveRequirement;
use seismic_schedule::planning::plan_graph::{
    OrderedRegionSemantics, ScheduledOrderedRegion, OpEffects, RegionId, ScheduledOp,
    ScheduledOpKind,
};
use seismic_schedule::planning::protocol::{
    ProtocolEdgeKind, ProtocolEdge, ProtocolGraphError, ProtocolGraph, ProtocolNodeId,
    ProtocolAction, ProtocolOp,
};
use seismic_schedule::planning::providers::ordered_protocol::{
    propose_collective_frontier, propose_ordered_region_frontier, propose_protocol_frontier,
    OrderedProtocolProviderError, OrderedRegionReason, ProtocolExecutionMode, ProtocolSpec,
    RingSlotSpec, SystemAtomicSite,
};
use seismic_schedule::planning::providers::{
    canonical_structural_key, FeasibleFrontier, FrontierAlternative, OrderedProtocolPayload,
    ProviderAlternativeId, ProviderPlanContext, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{ProofObligation, ValEquiv};

trait FrontierTestExt {
    fn select_with_continuation_cost<F>(
        &self,
        continuation_cost_ns: F,
    ) -> Option<(ProviderAlternativeId, f64)>
    where
        F: FnMut(&FrontierAlternative) -> f64;
}

impl FrontierTestExt for FeasibleFrontier {
    fn select_with_continuation_cost<F>(
        &self,
        mut continuation_cost_ns: F,
    ) -> Option<(ProviderAlternativeId, f64)>
    where
        F: FnMut(&FrontierAlternative) -> f64,
    {
        let mut best: Option<(ProviderAlternativeId, f64, _)> = None;
        for (id, entry) in self.iter() {
            let total = entry.local_cost_ns + continuation_cost_ns(entry);
            let key = canonical_structural_key(entry);
            match &best {
                None => best = Some((id, total, key)),
                Some((_, best_total, best_key)) => {
                    if total < *best_total
                        || ((total - *best_total).abs() <= 1e-12 && key < *best_key)
                    {
                        best = Some((id, total, key));
                    }
                }
            }
        }
        best.map(|(id, total, _)| (id, total))
    }
}

fn make_ctx<'a>(
    device: &'a DeviceSpec,
    val_equiv: &'a ValEquiv,
    exact_precision: bool,
) -> ProviderPlanContext<'a> {
    ProviderPlanContext {
        device,
        val_equiv,
        is_prefill: false,
        exact_precision,
    }
}

fn make_acyclic_ring_protocol_graph() -> (ProtocolGraph, ScheduledOp) {
    let ring = RingId(0);
    let lease_in_flight = LeaseValId(1);
    let lease_ready = LeaseValId(2);
    let lease_timeout = LeaseValId(3);
    let lease_cancel = LeaseValId(4);

    let signal_op = ProtocolOp::RingSignal {
        ring,
        payload_tensors: vec![TensorId(10)],
        lease_out: lease_in_flight,
    };
    let await_op = ProtocolOp::RingAwait {
        ring,
        lease_in: lease_in_flight,
        ready_lease_out: lease_ready,
        timed_out_lease_out: lease_timeout,
        cancelled_lease_out: lease_cancel,
    };
    let retire_op = ProtocolOp::RingRetire {
        ring,
        lease_in: lease_ready,
    };

    let graph = ProtocolGraph {
        nodes: vec![
            ProtocolAction {
                id: ProtocolNodeId(0),
                stmt_id: StmtId(1),
                op: signal_op.clone(),
                memory_effect: MemoryEffect::ReleaseWrite,
                forbid_cse: true,
                forbid_licm_hoist: true,
            },
            ProtocolAction {
                id: ProtocolNodeId(1),
                stmt_id: StmtId(2),
                op: await_op.clone(),
                memory_effect: MemoryEffect::AcqRel,
                forbid_cse: true,
                forbid_licm_hoist: true,
            },
            ProtocolAction {
                id: ProtocolNodeId(2),
                stmt_id: StmtId(3),
                op: retire_op,
                memory_effect: MemoryEffect::ReleaseWrite,
                forbid_cse: true,
                forbid_licm_hoist: true,
            },
        ],
        edges: vec![
            ProtocolEdge {
                from: ProtocolNodeId(0),
                to: ProtocolNodeId(1),
                kind: ProtocolEdgeKind::LeaseInFlight(lease_in_flight),
            },
            ProtocolEdge {
                from: ProtocolNodeId(1),
                to: ProtocolNodeId(2),
                kind: ProtocolEdgeKind::LeaseReadyToRetire(lease_ready),
            },
        ],
        topo_order: vec![
            ProtocolNodeId(0),
            ProtocolNodeId(1),
            ProtocolNodeId(2),
        ],
    };

    let op = ScheduledOp {
        origin: SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(2),
        },
        stmt_id: StmtId(2),
        region: RegionId(0),
        domain: WorkDomainId(0),
        guards: Vec::new(),
        effects: OpEffects {
            reads: Vec::new(),
            writes: Vec::new(),
            memory_effect: MemoryEffect::AcqRel,
            barrier_epoch: 1,
        },
        obligations: Vec::new(),
        kind: ScheduledOpKind::Protocol {
            node_id: ProtocolNodeId(1),
            op: await_op,
        },
    };

    (graph, op)
}

#[test]
fn protocol_admits_verified_ring_with_layout_bind_req_and_device_fence() {
    let (graph, op) = make_acyclic_ring_protocol_graph();
    let val_equiv = ValEquiv::default();

    // 1. In-dispatch host-poll target (e.g. Metal Apple8).
    let metal = common::apple8_device_spec();
    let ctx_metal = make_ctx(&metal, &val_equiv, false);
    let ring_slots = [RingSlotSpec {
        tensor: TensorId(10),
        align_bytes: 16,
        contiguous: true,
        min_bytes: 256,
    }];
    let atomics = [SystemAtomicSite {
        tensor: TensorId(10),
        is_ring_slot: true,
    }];
    let spec_poll = ProtocolSpec {
        protocol_graph: &graph,
        supports_in_dispatch_host_poll: true,
        ring_slots: &ring_slots,
        system_atomics: &atomics,
    };

    let plan = propose_protocol_frontier(&op, &spec_poll, &ctx_metal)
        .expect("verified ring protocol must be admitted on host-poll target");
    assert_eq!(plan.mode, ProtocolExecutionMode::InDispatchHostPoll);
    assert_eq!(
        plan.topo_order,
        vec![
            ProtocolNodeId(0),
            ProtocolNodeId(1),
            ProtocolNodeId(2)
        ]
    );
    let (best_id, _) = plan.frontier.select_with_continuation_cost(|_| 0.0).unwrap();
    let entry = plan.frontier.get(best_id);
    assert_eq!(
        entry.alternative.bind_requirements,
        [seismic_schedule::TensorBindRequirement {
            tensor: TensorId(10),
            requirement: BindRequirement::RingSlotLayout {
                align_bytes: 16,
                contiguous: true,
                min_bytes: 256,
            },
        }],
    );
    assert!(entry.alternative.proof_obligations.iter().any(|ob| matches!(
        ob,
        ProofObligation::AlignedOrigin {
            tensor: TensorId(10),
            align_bytes: 16,
            ..
        }
    )));
    assert!(
        entry
            .derived_fences
            .iter()
            .any(|f| f.scope == DerivedFenceScope::Device),
        "ring protocol must emit DerivedFenceScope::Device"
    );
    assert!(entry.local_cost_ns > 0.0);

    // 2. Non-host-poll target (e.g. Vulkan RDNA3) splits verified ring protocol onto submission boundary.
    let vulkan = common::rdna3_device_spec();
    let ctx_vulkan = make_ctx(&vulkan, &val_equiv, false);
    let spec_split = ProtocolSpec {
        protocol_graph: &graph,
        supports_in_dispatch_host_poll: false,
        ring_slots: &ring_slots,
        system_atomics: &atomics,
    };
    let split_plan = propose_protocol_frontier(&op, &spec_split, &ctx_vulkan)
        .expect("verified ring protocol must split cleanly on non-host-poll target");
    assert_eq!(split_plan.mode, ProtocolExecutionMode::SubmissionBoundarySplit);
    let (split_id, _) = split_plan
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    assert!(split_plan
        .frontier
        .get(split_id)
        .derived_fences
        .iter()
        .any(|f| f.scope == DerivedFenceScope::Device));
    assert!(
        !split_plan.frontier.rejected_reasons.is_empty(),
        "submission-boundary split must record why in-dispatch polling was rejected"
    );
}

#[test]
fn protocol_rejects_non_ring_system_atomics_and_cyclic_graphs() {
    let (mut graph, op) = make_acyclic_ring_protocol_graph();
    let val_equiv = ValEquiv::default();
    let vulkan = common::rdna3_device_spec();
    let ctx = make_ctx(&vulkan, &val_equiv, false);
    let ring_slots = [RingSlotSpec {
        tensor: TensorId(10),
        align_bytes: 16,
        contiguous: true,
        min_bytes: 256,
    }];

    // Non-ring system atomic must fail closed (never silently demoted).
    let non_ring_atomic = [SystemAtomicSite {
        tensor: TensorId(42),
        is_ring_slot: false,
    }];
    let spec_bad_atomic = ProtocolSpec {
        protocol_graph: &graph,
        supports_in_dispatch_host_poll: false,
        ring_slots: &ring_slots,
        system_atomics: &non_ring_atomic,
    };
    let err = propose_protocol_frontier(&op, &spec_bad_atomic, &ctx)
        .expect_err("non-ring system atomic must be rejected");
    assert!(matches!(
        err,
        OrderedProtocolProviderError::NonRingSystemAtomicForbidden {
            tensor: TensorId(42),
            ..
        }
    ));

    // Invalid ring slot alignment (< 8) must fail closed.
    let bad_slot = [RingSlotSpec {
        tensor: TensorId(10),
        align_bytes: 4,
        contiguous: true,
        min_bytes: 256,
    }];
    let spec_bad_slot = ProtocolSpec {
        protocol_graph: &graph,
        supports_in_dispatch_host_poll: true,
        ring_slots: &bad_slot,
        system_atomics: &[],
    };
    assert!(matches!(
        propose_protocol_frontier(&op, &spec_bad_slot, &ctx),
        Err(OrderedProtocolProviderError::InvalidRingSlotSpec { .. })
    ));

    // Cyclic protocol graph must fail closed with CycleDetected.
    graph.edges.push(ProtocolEdge {
        from: ProtocolNodeId(2),
        to: ProtocolNodeId(0),
        kind: ProtocolEdgeKind::RingOrder(RingId(0)),
    });
    let spec_cycle = ProtocolSpec {
        protocol_graph: &graph,
        supports_in_dispatch_host_poll: true,
        ring_slots: &ring_slots,
        system_atomics: &[],
    };
    assert_eq!(
        propose_protocol_frontier(&op, &spec_cycle, &ctx).unwrap_err(),
        OrderedProtocolProviderError::ProtocolGraphInvalid(ProtocolGraphError::CycleDetected)
    );
}

fn make_collective_op(
    payload_bytes: u64,
    world_size: u32,
    deterministic_order: bool,
) -> ScheduledOp {
    ScheduledOp {
        origin: SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(20),
        },
        stmt_id: StmtId(20),
        region: RegionId(0),
        domain: WorkDomainId(0),
        guards: Vec::new(),
        effects: OpEffects {
            reads: Vec::new(),
            writes: Vec::new(),
            memory_effect: MemoryEffect::AcqRel,
            barrier_epoch: 1,
        },
        obligations: Vec::new(),
        kind: ScheduledOpKind::Collective {
            requirement: CollectiveRequirement {
                op: CollectiveOp::AllReduce(ReduceOp::Sum),
                src: TensorId(1),
                dst: TensorId(2),
                dtype: seismic_lang::types::DType::F32,
                payload_bytes,
                world_size,
                ranks: (0..world_size).map(RankId).collect(),
                ordered_ranks: Vec::new(),
                memory_scope: if world_size == 1 { MemoryScope::Device } else { MemoryScope::MultiGpu },
                deterministic_order,
            },
            protocol_node: ProtocolNodeId(0),
        },
    }
}

#[test]
fn single_rank_collective_needs_neither_links_nor_staging() {
    use seismic_measure::links::PairwiseLinks;
    use seismic_schedule::planning::providers::ordered_protocol::propose_collective_frontier_with_links;

    let device = common::sm86_device_spec();
    let facts = ValEquiv::default();
    let ctx = make_ctx(&device, &facts, true);
    let op = make_collective_op(1 << 20, 1, true);
    let result = propose_collective_frontier_with_links(&op, &PairwiseLinks::empty(), &[], &ctx)
        .expect("single rank must admit the identity");
    assert_eq!(result.frontier.len(), 1);
    let (id, entry) = result.frontier.iter().next().unwrap();
    assert!(matches!(
        &entry.alternative.payload,
        TypedOpExecutionPayload::OrderedProtocol(OrderedProtocolPayload::Collective {
            algorithm: CollectiveAlgorithm::LocalNoOp, ..
        })
    ));
    assert_eq!(entry.alternative.physical_spec.link_us, 0.0);
    assert_eq!(entry.alternative.physical_spec.global_bytes, 0);
    assert!(entry.alternative.local_temps.is_empty());
    assert!(entry.derived_fences.is_empty());
    assert!(result.hop_implementations_for(id).unwrap().is_empty());
}

#[test]
fn collective_ranks_direct_tree_ring_by_physics_and_emits_staging_layout() {
    let cuda = common::sm86_device_spec();
    let val_equiv = ValEquiv::default();
    let ctx = make_ctx(&cuda, &val_equiv, false);

    // Calibrated multi-transport link curve with distinct latency/bandwidth trade-offs:
    // - DirectP2p: lowest latency (1.5 us), lower bandwidth (40 GB/s) -> wins small payloads
    // - TreeDma:   medium latency (2.5 us), medium bandwidth (220 GB/s) -> wins medium payloads
    // - RingDma:   higher latency (4.0 us), highest bandwidth (500 GB/s) -> wins large payloads
    let link_curve = LinkCurve::from_transports(
        vec![
            TransportCurve {
                mechanism: CollectiveTransport::DirectP2p,
                latency_us: 1.5,
                bandwidth_gb_s: 40.0,
                deterministic_order: true,
            },
            TransportCurve {
                mechanism: CollectiveTransport::TreeDma,
                latency_us: 2.5,
                bandwidth_gb_s: 220.0,
                deterministic_order: true,
            },
            TransportCurve {
                mechanism: CollectiveTransport::RingDma,
                latency_us: 4.0,
                bandwidth_gb_s: 500.0,
                deterministic_order: true,
            },
        ],
        8,
    );

    let extract_collective = |entry: &seismic_schedule::planning::providers::FrontierAlternative| match &entry
        .alternative
        .payload
    {
        TypedOpExecutionPayload::OrderedProtocol(OrderedProtocolPayload::Collective {
            algorithm,
            transport,
            ..
        }) => (*algorithm, *transport),
        other => panic!("expected Collective payload, got {other:?}"),
    };

    // Small payload (4 KiB, P=8) -> Direct has lowest local cost.
    let small_op = make_collective_op(4 * 1024, 8, false);
    let small_plan = propose_collective_frontier(&small_op, &link_curve, &ctx)
        .expect("small collective must build frontier");
    let (small_id, _) = small_plan
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    let small_best = small_plan.frontier.get(small_id);
    assert_eq!(
        extract_collective(small_best),
        (
            CollectiveAlgorithm::DirectAllToAll,
            CollectiveTransport::DirectP2p
        )
    );
    let small_spec = &small_best.alternative.physical_spec;
    assert_eq!(small_spec.global_bytes, 2 * 4096);
    assert_eq!(small_spec.link_us, 1.5 + 7.0 * 4096.0 / 40_000.0);
    assert_eq!(small_spec.dynamic_barriers_per_cta, seismic_schedule::planner::EventDemand::Exact(0));
    let (alg, transport, us) = link_curve
        .select_best(CollectiveOp::AllReduce(ReduceOp::Sum), 4096, 8, false)
        .unwrap();
    assert_eq!((alg, transport), extract_collective(small_best));
    assert_eq!(us, small_spec.link_us);
    assert!(small_best.local_layout.total_smem_bytes > 0);
    assert!(small_best
        .derived_fences
        .iter()
        .any(|f| f.scope == DerivedFenceScope::Device));

    // Medium payload (256 KiB, P=8) -> Tree (RecursiveHalvingDoubling) has lowest local cost.
    let med_op = make_collective_op(256 * 1024, 8, false);
    let med_plan = propose_collective_frontier(&med_op, &link_curve, &ctx)
        .expect("medium collective must build frontier");
    let (med_id, _) = med_plan
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    let med_best = med_plan.frontier.get(med_id);
    assert_eq!(
        extract_collective(med_best),
        (
            CollectiveAlgorithm::RecursiveHalvingDoubling,
            CollectiveTransport::TreeDma
        )
    );
    assert!(med_best.local_layout.total_smem_bytes > 0);
    // Staging slot reuse across phases must derive a Threadgroup fence + Device completion fence.
    assert!(med_best
        .derived_fences
        .iter()
        .any(|f| f.scope == DerivedFenceScope::Threadgroup));
    assert!(med_best
        .derived_fences
        .iter()
        .any(|f| f.scope == DerivedFenceScope::Device));

    // Large payload (16 MiB, P=8) -> Ring has lowest local cost.
    let large_op = make_collective_op(16 * 1024 * 1024, 8, false);
    let large_plan = propose_collective_frontier(&large_op, &link_curve, &ctx)
        .expect("large collective must build frontier");
    let (large_id, _) = large_plan
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    let large_best = large_plan.frontier.get(large_id);
    assert_eq!(
        extract_collective(large_best),
        (CollectiveAlgorithm::Ring, CollectiveTransport::RingDma)
    );
    assert!(large_best.local_layout.total_smem_bytes > 0);
    assert!(large_best
        .derived_fences
        .iter()
        .any(|f| f.scope == DerivedFenceScope::Threadgroup));
    assert!(large_best
        .derived_fences
        .iter()
        .any(|f| f.scope == DerivedFenceScope::Device));

    // Under exact precision, DirectAllToAll is rejected for P=8 AllReduce and only deterministic
    // algorithms (Tree/Ring) survive in the frontier.
    let exact_ctx = make_ctx(&cuda, &val_equiv, true);
    let exact_small_plan = propose_collective_frontier(&small_op, &link_curve, &exact_ctx)
        .expect("exact collective must build deterministic frontier");
    assert!(exact_small_plan.deterministic_order);
    for entry in exact_small_plan.frontier.entries() {
        assert_ne!(
            extract_collective(entry).0,
            CollectiveAlgorithm::DirectAllToAll
        );
    }
    assert!(exact_small_plan
        .frontier
        .rejected_reasons
        .iter()
        .any(|r| r.contains("non-deterministic peer reduction order")));

    // A LinkCurve with only a physical InterconnectKind label and empty `transports`
    // MUST fail closed — never fabricating DirectP2p / RingDma / deterministic_order=true.
    let label_only_nvlink = LinkCurve::single_regime(
        seismic_topology::InterconnectKind::NvLink,
        2.0e-6,
        300e9,
        2.0e-6,
    );
    let label_only_err = propose_collective_frontier(&small_op, &label_only_nvlink, &ctx)
        .expect_err("label-only LinkCurve without authorized transports must fail closed");
    assert!(matches!(
        label_only_err,
        OrderedProtocolProviderError::CollectiveLinkError(
            seismic_measure::links::LinkCurveSelectError::NoAdmissibleTransport { .. }
        )
    ));
}

fn make_ordered_region_op(
    exact_required: bool,
    memory_effect: MemoryEffect,
    order_semantics: OrderedRegionSemantics,
) -> ScheduledOp {
    let origin = SourceOrigin {
        entry_instance: EntryInstanceId(0),
        stmt_id: StmtId(30),
    };
    ScheduledOp {
        origin,
        stmt_id: StmtId(30),
        region: RegionId(0),
        domain: WorkDomainId(0),
        guards: Vec::new(),
        effects: OpEffects {
            reads: Vec::new(),
            writes: Vec::new(),
            memory_effect,
            barrier_epoch: 0,
        },
        obligations: Vec::new(),
        kind: ScheduledOpKind::OrderedRegion(ScheduledOrderedRegion {
            origin,
            domain: WorkDomainId(0),
            memory_effect,
            exact_required,
            body_region: RegionId(1),
            stmt_ids: vec![StmtId(30), StmtId(31)],
            input_tensors: vec![TensorId(1)],
            output_tensors: vec![TensorId(2)],
            order_semantics,
            guards: Vec::new(),
        }),
    }
}

#[test]
fn ordered_region_records_explicit_reason_preserves_exact_and_rejects_silent_downgrade() {
    let cpu = common::cpu_device_spec();
    let metal = common::apple8_device_spec();
    let val_equiv = ValEquiv::default();
    let ctx_cpu = make_ctx(&cpu, &val_equiv, false);
    let ctx_metal = make_ctx(&metal, &val_equiv, false);

    let seq_for = OrderedRegionSemantics::SequentialFor {
        axes: vec![IterationDomain::Range {
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::Const(64),
            step: SymExpr::Const(1),
        }],
        has_ragged_or_dynamic_domain: false,
    };

    // 1. ExactPrecisionRequired on SeqFor (works on CPU reference and GPU alike).
    let exact_op = make_ordered_region_op(true, MemoryEffect::Pure, seq_for.clone());
    let exact_cpu_plan = propose_ordered_region_frontier(&exact_op, &ctx_cpu)
        .expect("exact SeqFor must build frontier on CPU reference");
    assert_eq!(
        exact_cpu_plan.primary_reason,
        OrderedRegionReason::ExactPrecisionRequired
    );
    assert!(exact_cpu_plan.preserves_exact_cpu_reference);
    let (cpu_id, _) = exact_cpu_plan
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    assert_eq!(
        exact_cpu_plan
            .frontier
            .get(cpu_id)
            .local_layout
            .total_smem_bytes,
        0
    );
    // The wrapper can be inspected without the child region, but no
    // amount of summary metadata prices its absent body.
    let physical = &exact_cpu_plan.frontier.get(cpu_id).alternative.physical_spec;
    assert_eq!(physical.total_flops(), 0.);
    assert_eq!(physical.global_bytes, 0);
    assert_eq!(physical.regs_per_thread, 1);
    assert!(physical.instruction_demand.unresolved.contains(
        seismic_schedule::planner::MissingServiceRates::MOVEMENT_BODY
    ));
    assert!(exact_cpu_plan
        .manifest_record
        .chosen_recipe
        .contains("ExactPrecisionRequired"));
    assert!(exact_cpu_plan
        .manifest_record
        .rejected_reasons
        .iter()
        .any(|r| r.contains("ExactPrecisionRequired")));

    let exact_gpu_plan = propose_ordered_region_frontier(&exact_op, &ctx_metal)
        .expect("exact SeqFor must build frontier on Metal");
    assert_eq!(
        exact_gpu_plan.primary_reason,
        OrderedRegionReason::ExactPrecisionRequired
    );
    assert!(exact_gpu_plan.preserves_exact_cpu_reference);

    // 2. DataDependentWhile on While loop.
    let while_op = make_ordered_region_op(
        false,
        MemoryEffect::Pure,
        OrderedRegionSemantics::DataDependentWhile {
            cond: PureExpr::Const(ReferenceScalar::Bool(true)),
            carry_count: 2,
        },
    );
    let while_plan = propose_ordered_region_frontier(&while_op, &ctx_metal)
        .expect("data-dependent While must build frontier");
    assert_eq!(
        while_plan.primary_reason,
        OrderedRegionReason::DataDependentWhile
    );
    assert!(while_plan.preserves_exact_cpu_reference);
    assert!(while_plan
        .manifest_record
        .chosen_recipe
        .contains("DataDependentWhile"));
    assert!(while_plan
        .manifest_record
        .rejected_reasons
        .iter()
        .any(|r| r.contains("DataDependentWhile")));

    // 3. SideEffectingOrder on non-pure SeqFor emits DerivedFenceScope::Device.
    let side_effect_op = make_ordered_region_op(false, MemoryEffect::AcqRel, seq_for.clone());
    let side_plan = propose_ordered_region_frontier(&side_effect_op, &ctx_metal)
        .expect("side-effecting SeqFor must build frontier");
    assert_eq!(
        side_plan.primary_reason,
        OrderedRegionReason::SideEffectingOrder
    );
    let (side_id, _) = side_plan
        .frontier
        .select_with_continuation_cost(|_| 0.0)
        .unwrap();
    assert!(side_plan
        .frontier
        .get(side_id)
        .derived_fences
        .iter()
        .any(|f| f.scope == DerivedFenceScope::Device));
    assert!(side_plan
        .manifest_record
        .chosen_recipe
        .contains("SideEffectingOrder"));

    // 4. Pure, non-exact SeqFor with no reason must FAIL CLOSED (no silent downgrade!).
    let pure_unjustified_op = make_ordered_region_op(false, MemoryEffect::Pure, seq_for);
    let err = propose_ordered_region_frontier(&pure_unjustified_op, &ctx_metal)
        .expect_err("pure non-exact SeqFor must not silently downgrade");
    assert!(matches!(
        err,
        OrderedProtocolProviderError::NoExplicitOrderedReason { .. }
    ));
}

#[test]
fn protocol_publish_cross_step_emits_device_fence_without_ring_slot_requirement() {
    let val_equiv = ValEquiv::default();
    let metal = common::apple8_device_spec();
    let ctx = make_ctx(&metal, &val_equiv, false);

    let publish_op = ProtocolOp::Publish {
        tensors: vec![TensorId(7)],
        scope: PublishScope::CrossStep,
    };
    let graph = ProtocolGraph {
        nodes: vec![ProtocolAction {
            id: ProtocolNodeId(0),
            stmt_id: StmtId(1),
            op: publish_op.clone(),
            memory_effect: MemoryEffect::ReleaseWrite,
            forbid_cse: true,
            forbid_licm_hoist: true,
        }],
        edges: Vec::new(),
        topo_order: vec![ProtocolNodeId(0)],
    };
    let op = ScheduledOp {
        origin: SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(1),
        },
        stmt_id: StmtId(1),
        region: RegionId(0),
        domain: WorkDomainId(0),
        guards: Vec::new(),
        effects: OpEffects {
            reads: Vec::new(),
            writes: Vec::new(),
            memory_effect: MemoryEffect::ReleaseWrite,
            barrier_epoch: 1,
        },
        obligations: Vec::new(),
        kind: ScheduledOpKind::Protocol {
            node_id: ProtocolNodeId(0),
            op: publish_op,
        },
    };
    let spec = ProtocolSpec {
        protocol_graph: &graph,
        supports_in_dispatch_host_poll: true,
        ring_slots: &[],
        system_atomics: &[],
    };
    let plan = propose_protocol_frontier(&op, &spec, &ctx)
        .expect("PublishScope::CrossStep must build frontier cleanly");
    assert_eq!(plan.mode, ProtocolExecutionMode::DevicePublish);
    let (pub_id, _) = plan.frontier.select_with_continuation_cost(|_| 0.0).unwrap();
    assert!(plan
        .frontier
        .get(pub_id)
        .derived_fences
        .iter()
        .any(|f| f.scope == DerivedFenceScope::Device));
}
