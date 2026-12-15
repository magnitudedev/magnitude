//! Directed collective permissions and measured service through partition input.

mod common;

use seismic_topology::InterconnectKind;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::types::DType;
use seismic_lang::program::{CollectiveOp, ExactFloorSet, MemoryScope, RankId, ReduceOp};
use seismic_loop_ir::compute::Statement;
use seismic_loop_ir::{ControlScopeId, SymExpr, TensorId};
use seismic_schedule::planning::collective::{
    enumerate_authorized_collective_candidates, AuthorizedCollectiveCandidate,
    AuthorizedDirectedPath, CollectiveAlgorithm, CollectiveRequirement, CollectiveTransport,
    EndpointPeerOps, HostStagedRoute, HostStagedService, LinkCurve,
    PairwiseLinks, TransportCurve,
};
use seismic_topology::{BackendName, ConstraintId, ContentionDomainId, HostNode, Identity, PhysicalIdentity};

fn gpu_id(tag: u8) -> Identity {
    Identity {
        physical: PhysicalIdentity::Uuid([tag; 16]),
        backend: BackendName::Cuda,
        driver: "cuda 12080".into(),
    }
}

fn make_collective_stmt(op: CollectiveOp, elem_count: i64, exact_floor: bool, count: u32) -> Statement {
    Statement::Collective {
        scope: ControlScopeId(0),
        op,
        src: TensorId(0),
        dst: TensorId(1),
        elem_count: SymExpr::Const(elem_count),
        dtype: DType::F32,
        ranks: (0..count).map(RankId).collect(),
        peer_rank: None,
        memory_scope: MemoryScope::MultiGpu,
        exact_floor,
        precision_target: None,
    }
}

fn routes(stmt: &Statement, ranks: &[Identity], links: &PairwiseLinks) -> Vec<AuthorizedCollectiveCandidate> {
    let requirement = CollectiveRequirement::from_statement(
        stmt,
        Some(ranks),
        &Default::default(),
        &PrecisionContract::default_fidelity_margin(),
        &Default::default(),
        &Default::default(),
    ).unwrap();
    enumerate_authorized_collective_candidates(&requirement, links).0
}

#[test]
fn authored_collective_uses_full_message_shape_and_storage_width() {
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
    use seismic_loop_ir::compute::lift_ast::lift_monomorphized_entry;
    let source = r#"
fn gather<dim M>(part: &[M, 3] f16, out: &mut [M, 6] f16) {
    collective all_gather(part, out, scope = multi_gpu);
}
fn scatter<dim M>(data: &[M, 6] f16, out: &mut [M, 3] f16) {
    exact collective reduce_scatter(sum, data, out, scope = multi_gpu);
}
"#;
    let module = check_module(source, &parse_module(source).unwrap()).unwrap();
    let ranks = [gpu_id(1), gpu_id(2)];
    for (name, exact) in [("gather", false), ("scatter", true)] {
        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("M".into(), 5);
        let mono = monomorphize_entry(
            &module, name, bindings, PrecisionContract::default_fidelity_margin(),
        ).unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        let program = &lifted.program;
        let stmt = program.body.stmts.iter().map(|(_, stmt)| stmt)
            .find(|stmt| matches!(stmt, Statement::Collective { .. })).unwrap();
        let extract = |facts: &seismic_schedule::planning::ValEquiv| {
            CollectiveRequirement::from_statement(
                stmt, Some(&ranks), facts, &program.precision,
                &program.exact_floors, &program.provenance,
            )
        };
        let mut facts = seismic_schedule::planning::ValEquiv::default();
        assert_eq!(extract(&facts), Err(seismic_schedule::planning::CollectiveRequirementError::UnknownPayloadBytes));
        let dim = &mono.entry.schema.dimensions[0];
        let SymExpr::Param(id) = &lifted.symbols[&dim.symbol] else {
            panic!("the logical dimension should remain symbolic through lifting");
        };
        facts.record_known_const(*id, u64::from(mono.entry.bindings.known_dims[&dim.name]));
        let req = extract(&facts).unwrap();
        assert_eq!(req.dtype, DType::F16);
        assert_eq!(req.payload_bytes, 5 * 6 * 2);
        assert_eq!(req.deterministic_order, exact);
        assert_eq!(req.ordered_ranks, ranks);
    }
}

fn fit_transport(
    interconnect: InterconnectKind,
    lat_us: f64,
    bw_gb_s: f64,
    mech: CollectiveTransport,
) -> TransportCurve {
    let samples: Vec<(usize, f64)> = [8 * 1024usize, 64 * 1024, 1024 * 1024, 4 * 1024 * 1024]
        .into_iter()
        .map(|b| (b, lat_us * 1e-6 + (b as f64) / (bw_gb_s * 1e9)))
        .collect();
    let fitted = LinkCurve::fit_authorized(interconnect, &samples, mech, mech, true, 2).unwrap();
    fitted.bulk_transport_curve(mech, true)
}

#[test]
fn pricing_group_transport_and_authorized_direct_hops_agree_on_service() {
    let direct = TransportCurve {
        mechanism: CollectiveTransport::DirectP2p,
        latency_us: 3.0,
        bandwidth_gb_s: 1.0,
        deterministic_order: true,
    };
    let dma = TransportCurve {
        mechanism: CollectiveTransport::RingDma,
        latency_us: 0.1,
        bandwidth_gb_s: 10.0,
        deterministic_order: true,
    };
    let group = LinkCurve::from_transports(vec![direct], 4);
    let ranks = [gpu_id(1), gpu_id(2), gpu_id(3), gpu_id(4)];
    let mut links = PairwiseLinks::empty();
    for from in &ranks {
        for to in &ranks {
            if from != to {
                links.insert_authorized_path(AuthorizedDirectedPath {
                    from: from.clone(),
                    to: to.clone(),
                    ops: EndpointPeerOps {
                        peer_copy: true,
                        remote_load_store: true,
                        atomics: Vec::new(),
                    },
                    contention_domains: Vec::new(),
                    // A cheaper DMA copy cannot implement a direct exchange.
                    peer_transports: vec![dma.into(), direct.into()],
                    host_staged: None,
                });
            }
        }
    }
    // Four ranks. One startup and three 1 kB shards per peer exchange,
    // or three full 4 kB inputs for an AllReduce.
    for (op, expected) in [
        (CollectiveOp::AllGather, 6.0),
        (CollectiveOp::ReduceScatter(ReduceOp::Sum), 6.0),
        (CollectiveOp::AllReduce(ReduceOp::Sum), 15.0),
    ] {
        let candidates = routes(&make_collective_stmt(op, 1000, false, 4), &ranks, &links);
        let direct_plan = candidates
            .iter()
            .find(|c| c.algorithm == CollectiveAlgorithm::DirectAllToAll)
            .unwrap();
        let tree = candidates
            .iter()
            .find(|c| c.algorithm == CollectiveAlgorithm::RecursiveHalvingDoubling)
            .unwrap();
        assert!(tree
            .hop_implementations
            .iter()
            .all(|hop| hop.transport == CollectiveTransport::DirectP2p));
        assert_eq!(direct_plan.hop_implementations.len(), 12);
        assert_eq!(direct_plan.predicted_us, expected);
        let (alg, _, us) = group.select_best(op, 4000, 4, false).unwrap();
        assert_eq!(alg, CollectiveAlgorithm::DirectAllToAll);
        assert_eq!(us, expected);
        if op.reduce_op().is_some() {
            let exact = routes(&make_collective_stmt(op, 1000, true, 4), &ranks, &links);
            assert!(exact
                .iter()
                .all(|c| c.algorithm != CollectiveAlgorithm::DirectAllToAll));
            assert_ne!(group.select_best(op, 4000, 4, true).unwrap().0, alg);
        }
    }

    // A ring-only transport cannot win a quote with tree latency.
    let ring = LinkCurve::from_transports(vec![dma], 4);
    assert_eq!(
        ring.select_best(CollectiveOp::AllGather, 4000, 4, false)
            .unwrap()
            .0,
        CollectiveAlgorithm::Ring
    );
}

#[test]
fn directed_routes_preserve_every_permitted_copy_and_price_staging_chunks() {
    let id0 = gpu_id(0x01);
    let id1 = gpu_id(0x02);
    let id2 = gpu_id(0x03);
    let root0 = ContentionDomainId::PcieRootComplex(HostNode::Node(0));

    let p2p_tc = fit_transport(
        InterconnectKind::PcieP2p,
        4.0,
        24.0,
        CollectiveTransport::DirectP2p,
    );
    let stage_leg_tc = fit_transport(
        InterconnectKind::HostStaged,
        6.0,
        20.0,
        CollectiveTransport::HostStaged,
    );

    // 1. Forward-only peer (0 -> 1 P2P, 1 -> 0 unauthorized)
    let mut links = PairwiseLinks::empty();
    links.insert_authorized_path(AuthorizedDirectedPath {
        from: id0.clone(),
        to: id1.clone(),
        ops: EndpointPeerOps {
            peer_copy: true,
            remote_load_store: true,
            atomics: Vec::new(),
        },
        contention_domains: vec![root0.clone()],
        peer_transports: vec![p2p_tc.into()],
        host_staged: None,
    });
    links.insert_authorized_path(AuthorizedDirectedPath {
        from: id1.clone(),
        to: id0.clone(),
        ops: EndpointPeerOps::none(),
        contention_domains: vec![ContentionDomainId::HostMemoryBus, root0.clone()],
        peer_transports: vec![p2p_tc.into()],
        host_staged: None,
    });

    let send_stmt = make_collective_stmt(CollectiveOp::SendRecv, 16 * 1024, false, 2);
    let forward = [id0.clone(), id1.clone()];
    let reverse = [id1.clone(), id0.clone()];
    let fwd = routes(&send_stmt, &forward, &links);
    assert_eq!(fwd.len(), 1);
    assert_eq!(fwd[0].algorithm, CollectiveAlgorithm::PointToPoint);
    assert_eq!(fwd[0].summary_transport, CollectiveTransport::DirectP2p);
    assert!(routes(&send_stmt, &reverse, &links).is_empty());
    let allreduce_stmt =
        make_collective_stmt(CollectiveOp::AllReduce(ReduceOp::Sum), 16 * 1024, true, 2);
    assert!(routes(&allreduce_stmt, &forward, &links).is_empty());

    // 2. Reverse staged (1 -> 0 gets honest 2-leg HostStagedRoute)
    let staged_64k = HostStagedRoute {
        service: HostStagedService::Legs { dtoh: stage_leg_tc, htod: stage_leg_tc },
        pinned_buffer_bytes: 64 * 1024,
        buffer_constraints: vec![
            ConstraintId::HostRam,
            ConstraintId::DiscreteHostAperture(id0.physical.clone()),
        ],
        contention_domains: vec![ContentionDomainId::HostMemoryBus, root0.clone()],
    };
    links.insert_authorized_path(AuthorizedDirectedPath {
        from: id1.clone(),
        to: id0.clone(),
        ops: EndpointPeerOps::none(),
        contention_domains: vec![ContentionDomainId::HostMemoryBus, root0.clone()],
        peer_transports: vec![p2p_tc.into()],
        host_staged: Some(staged_64k.clone()),
    });

    let rev_staged = routes(&send_stmt, &reverse, &links);
    assert_eq!(rev_staged.len(), 1);
    assert_eq!(rev_staged[0].summary_transport, CollectiveTransport::HostStaged);
    let mixed = routes(&allreduce_stmt, &forward, &links);
    assert_eq!(mixed.len(), 2, "both tree and ring remain feasible");
    for route in mixed {
        let [peer, stage] = route.hop_implementations.as_slice() else {
            panic!("each exchange requires both directions");
        };
        assert_eq!((&peer.src, &peer.dst), (&id0, &id1));
        assert_eq!(peer.transport, CollectiveTransport::DirectP2p);
        assert_eq!(peer.staging_buffer_bytes, None);
        assert_eq!((&stage.src, &stage.dst), (&id1, &id0));
        assert_eq!(stage.transport, CollectiveTransport::HostStaged);
        assert_eq!(stage.staging_buffer_bytes, Some(64 * 1024));
    }

    // 3. Missing ring edge (3 ranks [0, 1, 2], 2 -> 0 missing -> rejected!)
    let mut ring3 = PairwiseLinks::empty();
    for (a, b) in [(&id0, &id1), (&id1, &id2)] {
        ring3.insert_authorized_path(AuthorizedDirectedPath {
            from: a.clone(),
            to: b.clone(),
            ops: EndpointPeerOps {
                peer_copy: true,
                remote_load_store: true,
                atomics: Vec::new(),
            },
            contention_domains: vec![root0.clone()],
            peer_transports: vec![p2p_tc.into()],
            host_staged: None,
        });
    }
    let allreduce_stmt_3 =
        make_collective_stmt(CollectiveOp::AllReduce(ReduceOp::Sum), 16 * 1024, true, 3);
    assert!(routes(&allreduce_stmt_3, &[id0.clone(), id1.clone(), id2], &ring3).is_empty());

    // The faster staged copy consumes a lease. A constrained partition
    // still needs the slower peer copy as an option.
    let slow_peer_tc = fit_transport(
        InterconnectKind::PcieP2p,
        80.0,
        1.5,
        CollectiveTransport::DirectP2p,
    );
    let mut cheaper_stage_links = PairwiseLinks::empty();
    cheaper_stage_links.insert_authorized_path(AuthorizedDirectedPath {
        from: id0.clone(),
        to: id1.clone(),
        ops: EndpointPeerOps {
            peer_copy: true,
            remote_load_store: true,
            atomics: Vec::new(),
        },
        contention_domains: vec![ContentionDomainId::HostMemoryBus, root0.clone()],
        peer_transports: vec![slow_peer_tc.into()],
        host_staged: Some(staged_64k.clone()),
    });
    let alternatives = routes(&send_stmt, &forward, &cheaper_stage_links);
    assert_eq!(alternatives.len(), 2);
    let peer = alternatives.iter().find(|r| r.summary_transport == CollectiveTransport::DirectP2p).unwrap();
    let stage = alternatives.iter().find(|r| r.summary_transport == CollectiveTransport::HostStaged).unwrap();
    assert_eq!(peer.predicted_us, slow_peer_tc.point_to_point_us(64 * 1024));
    assert!(stage.predicted_us < peer.predicted_us);
    assert!(peer.hop_implementations[0].staging_buffer_constraints.is_empty());
    assert_eq!(stage.hop_implementations[0].staging_buffer_constraints, staged_64k.buffer_constraints);

    let send_256k = make_collective_stmt(CollectiveOp::SendRecv, 64 * 1024, false, 2);
    let chunked = routes(&send_256k, &reverse, &links);
    assert_eq!(chunked.len(), 1);
    let chunked = &chunked[0];
    assert_eq!(chunked.summary_transport, CollectiveTransport::HostStaged);
    assert_eq!(staged_64k.chunk_count(256 * 1024), 4);
    let unchunked_pair_us = stage_leg_tc.point_to_point_us(256 * 1024) * 2.0;
    let expected_chunk_overhead_us = 3.0 * (stage_leg_tc.latency_us * 2.0);
    assert!(
        ((chunked.predicted_us - unchunked_pair_us) - expected_chunk_overhead_us).abs() < 1e-6,
        "chunked staging must bill 4 chunks (3 extra leg-pair latencies) for 256 KiB / 64 KiB buffer"
    );
}

fn test_target_cuda() -> seismic_operand::DeviceSpec {
    common::sm86_device_spec()
}

fn make_collective_program(
    op: CollectiveOp,
    elem_count: i64,
    ranks: Vec<RankId>,
    exact_floor: bool,
) -> seismic_loop_ir::compute::Computation {
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::registry::representation;
    use seismic_lang::program::{DeclaredProvenance, TractableLayout, WriteGranularity};
    use seismic_loop_ir::compute::{ComputationBlock, Computation, PublishScope, ViewDecl};
    use seismic_loop_ir::{
        PhysicalView, PureExpr, RegionParam, RegionValue, StmtId, StorageAccess, StorageId,
        TensorRole, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
    };

    let f32_repr = representation("f32").expect("f32 representation");
    let make_view = |id: TensorId, storage: StorageId, role: TensorRole| ViewDecl::Physical {
        id,
        view: PhysicalView {
            storage,
            repr: f32_repr,
            decoded_dtype: DType::F32,
            extents: vec![SymExpr::Const(elem_count)],
            strides: vec![SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: StorageAccess::DeviceReadWrite,
            slab: None,
        },
        layout: TractableLayout {
            modes: Vec::new(),
            is_canonical_contiguous: true,
            min_origin_align_bytes: 4,
        },
        granularity: WriteGranularity {
            data_word_elems: 1,
            data_word_bytes: 4,
            scale_block_elems: None,
            scale_block_bytes: None,
            packed_axis: None,
        },
        role,
    };

    Computation {
        dim_facts: Default::default(),
        extent_bounds: Vec::new(),
        source_hash: 0xC011_EC71,
        params: vec![
            RegionParam::Tensor(TensorId(0)),
            RegionParam::Tensor(TensorId(1)),
        ],
        views: vec![
            make_view(TensorId(0), StorageId(0), TensorRole::Input),
            make_view(TensorId(1), StorageId(1), TensorRole::Output),
        ],
        rings: Vec::new(),
        lease_params: Vec::new(),
        lease_returns: Vec::new(),
        body: ComputationBlock {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: vec![
                (
                    StmtId(1),
                    Statement::Publish {
                        scope: ControlScopeId(0),
                        tensors: vec![TensorId(0)],
                        publish_scope: PublishScope::BatchLocal,
                    },
                ),
                (
                    StmtId(2),
                    Statement::Collective {
                        scope: ControlScopeId(0),
                        op,
                        src: TensorId(0),
                        dst: TensorId(1),
                        elem_count: SymExpr::Const(elem_count),
                        dtype: DType::F32,
                        ranks,
                        peer_rank: None,
                        memory_scope: MemoryScope::MultiGpu,
                        exact_floor,
                        precision_target: None,
                    },
                ),
            ],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
        result: RegionValue::Scalar(PureExpr::Const(ReferenceScalar::I32(0)), DType::I32),
        use_edges: Vec::new(),
        precision: PrecisionContract::default_fidelity_margin(),
        exact_floors: ExactFloorSet::default(),
        provenance: DeclaredProvenance::default(),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::StraightLine,
            has_observable_side_effect: true,
            status: WorkDomainStatus::Unassigned,
        }],
    }
}

#[test]
fn plan_graph_and_provider_enforce_authorization_and_preserve_every_mixed_route() {
    use seismic_schedule::planning::plan_graph::{
        build_plan_graph_with_links_for_device_spec, ScheduledOpKind,
    };
    use seismic_schedule::planning::providers::ordered_protocol::{
        propose_collective_frontier_with_links, OrderedProtocolProviderError,
    };
    use seismic_schedule::planning::providers::{
        OrderedProtocolPayload, ProviderPlanContext,
        TypedOpExecutionPayload,
    };
    use seismic_schedule::planning::region_compose::ValEquiv;
    use seismic_schedule::ScheduleError;

    let id0 = gpu_id(0x11);
    let id1 = gpu_id(0x22);
    let id2 = gpu_id(0x33);
    let root0 = ContentionDomainId::PcieRootComplex(HostNode::Node(0));
    let prec = PrecisionContract::default_fidelity_margin();
    let target = test_target_cuda();
    let val_equiv = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device: &target,
        val_equiv: &val_equiv,
        is_prefill: false,
        exact_precision: false,
    };

    let p2p_tc = fit_transport(
        InterconnectKind::PcieP2p,
        4.0,
        24.0,
        CollectiveTransport::DirectP2p,
    );
    let stage_leg_tc = fit_transport(
        InterconnectKind::HostStaged,
        6.0,
        20.0,
        CollectiveTransport::HostStaged,
    );
    let staged_64k = HostStagedRoute {
        service: HostStagedService::Legs { dtoh: stage_leg_tc, htod: stage_leg_tc },
        pinned_buffer_bytes: 64 * 1024,
        buffer_constraints: vec![
            ConstraintId::HostRam,
            ConstraintId::DiscreteHostAperture(id0.physical.clone()),
        ],
        contention_domains: vec![ContentionDomainId::HostMemoryBus, root0.clone()],
    };

    // 1. Missing directed edge (0 -> 1 authorized, 1 -> 0 missing) -> rejected by PlanGraph!
    let mut missing_edge_links = PairwiseLinks::empty();
    missing_edge_links.insert_authorized_path(AuthorizedDirectedPath {
        from: id0.clone(),
        to: id1.clone(),
        ops: EndpointPeerOps {
            peer_copy: true,
            remote_load_store: true,
            atomics: Vec::new(),
        },
        contention_domains: vec![root0.clone()],
        peer_transports: vec![p2p_tc.into()],
        host_staged: None,
    });

    let prog_2rank = make_collective_program(
        CollectiveOp::AllReduce(ReduceOp::Sum),
        16 * 1024,
        vec![RankId(0), RankId(1)],
        true,
    );
    let err_missing = build_plan_graph_with_links_for_device_spec(
        &prog_2rank,
        &target,
        &prec,
        None,
        &missing_edge_links,
        &[id0.clone(), id1.clone()],
    )
    .expect_err("PlanGraph must reject multi-rank AllReduce when directed edge 1 -> 0 is missing");
    assert!(
        matches!(err_missing, ScheduleError::Protocol { ref detail } if detail.contains("NoAdmissibleTransport")),
        "expected NoAdmissibleTransport in PlanGraph error, got: {err_missing:?}"
    );

    // 2. Mismatched rank list & empty ordered_ranks on multi-rank collective -> rejected!
    let mut mixed_links = missing_edge_links.clone();
    mixed_links.insert_authorized_path(AuthorizedDirectedPath {
        from: id1.clone(),
        to: id0.clone(),
        ops: EndpointPeerOps::none(),
        contention_domains: vec![ContentionDomainId::HostMemoryBus, root0.clone()],
        peer_transports: vec![p2p_tc.into()], // present but NOT authorized!
        host_staged: Some(staged_64k.clone()),
    });

    let err_empty_ranks = build_plan_graph_with_links_for_device_spec(
        &prog_2rank,
        &target,
        &prec,
        None,
        &mixed_links,
        &[],
    )
    .expect_err("PlanGraph must reject empty ordered_ranks on multi-rank collective");
    assert!(
        matches!(err_empty_ranks, ScheduleError::Protocol { ref detail } if detail.contains("RankMappingMismatch")),
        "expected RankMappingMismatch for empty ordered_ranks, got: {err_empty_ranks:?}"
    );

    let err_mismatched_ranks = build_plan_graph_with_links_for_device_spec(
        &prog_2rank,
        &target,
        &prec,
        None,
        &mixed_links,
        &[id0.clone(), id1.clone(), id2.clone()],
    )
    .expect_err("PlanGraph must reject mismatched rank count (2 stmt ranks vs 3 ordered_ranks)");
    assert!(
        matches!(err_mismatched_ranks, ScheduleError::Protocol { ref detail } if detail.contains("RankMappingMismatch")),
        "expected RankMappingMismatch for mismatched rank list, got: {err_mismatched_ranks:?}"
    );

    // 3. Asymmetric mixed routes (0 -> 1 DirectP2p, 1 -> 0 HostStaged with 64 KiB lease):
    //    MUST preserve the exact per-hop implementation list & staging lease!
    let plan_graph = build_plan_graph_with_links_for_device_spec(
        &prog_2rank,
        &target,
        &prec,
        None,
        &mixed_links,
        &[id0.clone(), id1.clone()],
    )
    .expect("PlanGraph must lower asymmetric mixed-route collective");

    let coll_op = plan_graph
        .ops
        .iter()
        .find(|op| matches!(op.kind, ScheduledOpKind::Collective { .. }))
        .expect("PlanGraph must contain scheduled collective op");

    // Provider also rejects mismatched ordered_ranks against the PlanGraph op.
    let provider_mismatch = propose_collective_frontier_with_links(
        coll_op,
        &mixed_links,
        &[id1.clone(), id0.clone()],
        &ctx,
    )
    .expect_err("provider must reject rank order mismatch against PlanGraph");
    assert!(matches!(
        provider_mismatch,
        OrderedProtocolProviderError::CollectiveRankMappingMismatch { .. }
    ));

    // Provider also rejects missing edge if called with incomplete links.
    let provider_missing = propose_collective_frontier_with_links(
        coll_op,
        &missing_edge_links,
        &[id0.clone(), id1.clone()],
        &ctx,
    )
    .expect_err("provider must fail closed when directed edge 1 -> 0 is missing");
    assert!(matches!(
        provider_missing,
        OrderedProtocolProviderError::CollectiveLinkError(
            seismic_measure::links::LinkCurveSelectError::NoAdmissibleTransport {
                require_deterministic: true
            }
        )
    ));

    let frontier_res = propose_collective_frontier_with_links(
        coll_op,
        &mixed_links,
        &[id0.clone(), id1.clone()],
        &ctx,
    )
    .expect("provider must admit asymmetric mixed-route collective");
    assert!(frontier_res.deterministic_order);
    assert_eq!(frontier_res.ordered_ranks, vec![id0.clone(), id1.clone()]);

    let ScheduledOpKind::Collective { requirement, .. } = &coll_op.kind else {
        unreachable!()
    };
    assert_eq!(frontier_res.frontier.len(), 2);
    for (id, entry) in frontier_res.frontier.iter() {
        let spec = &entry.alternative.physical_spec;
        assert_eq!(spec.global_bytes, 2 * requirement.payload_bytes);
        let chunk = requirement.payload_bytes / 2;
        let expected = 2.0 * staged_64k.transfer_us(chunk).max(p2p_tc.point_to_point_us(chunk));
        assert_eq!(spec.link_us, expected);
        assert!(matches!(
            &entry.alternative.payload,
            TypedOpExecutionPayload::OrderedProtocol(OrderedProtocolPayload::Collective {
                algorithm: CollectiveAlgorithm::Ring | CollectiveAlgorithm::RecursiveHalvingDoubling,
                deterministic_order: true,
                ..
            })
        ));
        let [peer, stage] = frontier_res.hop_implementations_for(id).unwrap() else {
            panic!("expected both directed hops");
        };
        assert_eq!((&peer.src, &peer.dst), (&id0, &id1));
        assert_eq!(peer.transport, CollectiveTransport::DirectP2p);
        assert_eq!(peer.staging_buffer_bytes, None);
        assert!(peer.staging_buffer_constraints.is_empty());
        assert_eq!((&stage.src, &stage.dst), (&id1, &id0));
        assert_eq!(stage.transport, CollectiveTransport::HostStaged);
        assert_eq!(stage.staging_buffer_bytes, Some(64 * 1024));
        assert_eq!(stage.staging_buffer_constraints, staged_64k.buffer_constraints);
    }

    // Either direction may also use the peer. Four combinations per tree
    // and ring, plus one direct exchange. Staging the opposite edge moves
    // its lease, even when the two routes have identical service times.
    let mut both = PairwiseLinks::empty();
    for (from, to) in [(&id0, &id1), (&id1, &id0)] {
        both.insert_authorized_path(AuthorizedDirectedPath {
            from: from.clone(),
            to: to.clone(),
            ops: EndpointPeerOps { peer_copy: true, remote_load_store: true, atomics: vec![] },
            contention_domains: vec![root0.clone()],
            peer_transports: vec![p2p_tc.into()],
            host_staged: Some(staged_64k.clone()),
        });
    }
    let routes = propose_collective_frontier_with_links(
        coll_op, &both, &[id0, id1], &ctx,
    ).unwrap();
    let ids: std::collections::HashSet<_> = routes.frontier.entries()
        .map(|entry| &entry.alternative.physical_spec.id)
        .collect();
    assert_eq!(routes.frontier.len(), 9);
    assert_eq!(ids.len(), 9, "every hop assignment needs a distinct partition key");
    assert_eq!(routes.hop_implementations.len(), 9);
}
