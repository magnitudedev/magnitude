//! Integration tests verifying:
//! 1. Calibrated `PairwiseLinks` resolution (`resolve_group_link_curve_bound` /
//!    `resolve_group_link_curve`) on `DeviceGroup` without hardcoded backend constants.
//! 2. Real `CollectiveEffectDispatcher` execution through `DeviceGroup` +
//!    `CompiledStepPlan::execute_revalidated_with_collectives_async` across
//!    `AllReduce(Sum)`, `AllGather`, `ReduceScatter(Sum)`, and `SendRecv`.

use std::collections::HashMap;
use std::sync::Arc;

use super::ReduceWriteMode;
use super::{DeviceGroup, resolve_group_link_curve, resolve_group_link_curve_bound};
use super::{
    GroupLinkCurveBound, LinkCalibrationSource, LinkCurve, LinkTransportKind, PairwiseLinks,
    ResolvedGroupLinkCurve, TransportCurve,
};
use crate::{BackendName, Devices};
use seismic_lang::ids::StableEntryId;
use seismic_lang::program::{CollectiveOp, DeviceId, MemoryScope, RankId, ReduceOp};
use seismic_lang::registry::representation;
use seismic_runtime::api::tensor::TensorInner;
use seismic_runtime::execution::dispatch::tensor_geometry;
use seismic_runtime::execution::step_graph::{
    CollectiveDType, CollectiveEffectDispatcher, CollectiveEffectSpec, CollectivePrecisionPolicy,
    DirectedCollectiveBinding, DirectedRankEndpoint,
};
use seismic_runtime::execution::{
    BindingGenerations, CompiledStepPlan, ComposedStepGraphBuilder, NodeExecutionOutcome,
    NodeWorkloadMetrics, StepGraphError, StepLaunchNode, StepNodeId, StepNodeKind,
};
use seismic_runtime::memory::Charges as RuntimeCharges;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32(t: &TensorInner) -> Vec<f32> {
    t.read_to_host()
        .expect("read f32 tensor")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn group_link_curve_resolution_and_directed_collective_dispatch() {
    let api_devices = Devices::discover(&[]).expect("discover API devices");
    let api_cpu = api_devices
        .open_backend(BackendName::Cpu)
        .expect("open API CPU");
    let rt_cpu = Arc::clone(api_cpu.inner());
    let charges = RuntimeCharges::tally(&rt_cpu);
    let f32_repr = representation("f32").expect("f32 repr");

    // 1. P == 1: LocalSingleRank / Ok(None).
    let single = DeviceGroup::single(api_cpu.clone());
    let empty_links = PairwiseLinks::empty();
    assert_eq!(
        resolve_group_link_curve_bound(&single, &empty_links),
        GroupLinkCurveBound::LocalSingleRank
    );
    assert_eq!(
        resolve_group_link_curve(&single, &empty_links).expect("P == 1 resolves locally"),
        None
    );

    // 2. P == 2 without measured PairwiseLinks: Uncalibrated (zero fabricated constants).
    let mut group = DeviceGroup::from_devices(vec![api_cpu.clone(), api_cpu])
        .expect("open P=2 host-staged DeviceGroup");
    let bound = resolve_group_link_curve_bound(&group, &empty_links);
    assert!(bound.is_uncalibrated());
    assert!(bound.calibrated_curve().is_none());
    assert!(bound.require_calibrated().is_err());
    assert!(resolve_group_link_curve(&group, &empty_links).is_err());
    let target = group.collective_target(&calibrated_links()).unwrap();

    let alloc = |vals: &[f32]| -> Arc<TensorInner> {
        Arc::new(
            TensorInner::from_host(&charges, f32_repr, &[vals.len() as u64], &f32_bytes(vals))
                .expect("allocate f32 tensor"),
        )
    };

    let src0 = alloc(&[1.5, -2.0, 3.25, 4.0]);
    let src1 = alloc(&[0.5, 5.0, -1.25, 2.0]);
    let dst0 = alloc(&[0.0; 4]);
    let dst1 = alloc(&[0.0; 4]);

    // 3. AllReduce(Sum) through CompiledStepPlan + DeviceGroup as CollectiveEffectDispatcher.
    let mut b = ComposedStepGraphBuilder::new();
    b.add_node(StepLaunchNode {
        id: StepNodeId(0),
        name: "allreduce_sum".into(),
        device: DeviceId(0),
        predecessors: Vec::new(),
        pdl_eligible: false,
        kind: StepNodeKind::Collective {
            realization: Some(
                target
                    .only_route(
                        CollectiveOp::AllReduce(ReduceOp::Sum),
                        &[RankId(0), RankId(1)],
                        16,
                        true,
                    )
                    .unwrap(),
            ),
            op: CollectiveOp::AllReduce(ReduceOp::Sum),
            ranks: vec![RankId(0), RankId(1)],
            payload_bytes: 16,
            memory_scope: MemoryScope::MultiGpu,
            exact_floor: true,
            src_scratch: None,
            dst_scratch: None,
        },
        workload: NodeWorkloadMetrics::default(),
    })
    .expect("add AllReduce node");
    let graph = b.finalize().expect("finalize AllReduce graph");
    let mut plan = CompiledStepPlan::compile(
        graph,
        Arc::clone(&rt_cpu),
        StableEntryId::from_step_digest([9; 32]),
        charges.clone(),
    );
    let run = plan
        .rebind_and_revalidate(None, BindingGenerations::new(1), &HashMap::new(), None)
        .expect("rebind AllReduce");
    let binding = DirectedCollectiveBinding {
        precision: CollectivePrecisionPolicy::DeterministicF32,
        dtype: CollectiveDType::F32,
        endpoints: vec![
            DirectedRankEndpoint {
                rank: RankId(0),
                src: Some(&src0),
                dst: Some(&dst0),
            },
            DirectedRankEndpoint {
                rank: RankId(1),
                src: Some(&src1),
                dst: Some(&dst1),
            },
        ],
    };
    let receipt = plan
        .execute_revalidated_with_collectives_async(
            run,
            HashMap::new(),
            HashMap::from([(StepNodeId(0), binding)]),
            Some(&mut group as &mut dyn CollectiveEffectDispatcher),
            None,
        )
        .expect("execute AllReduce with DeviceGroup dispatcher")
        .wait()
        .expect("wait AllReduce");
    assert_eq!(
        receipt.node_outcomes,
        vec![(StepNodeId(0), NodeExecutionOutcome::Executed)]
    );
    assert_eq!(read_f32(&dst0), vec![2.0, 3.0, 2.0, 6.0]);
    assert_eq!(read_f32(&dst1), vec![2.0, 3.0, 2.0, 6.0]);

    // A second group can even open exactly the same devices and calibration.
    // Its membership proof still cannot authorize an old group's handles.
    let op = CollectiveOp::AllReduce(ReduceOp::Sum);
    let ranks = [RankId(0), RankId(1)];
    let route = target.only_route(op, &ranks, 16, true).unwrap();
    assert_eq!(route.transport(), LinkTransportKind::HostStaged);
    assert_eq!(
        route.algorithm(),
        super::CollectiveImplementation::HostRankOrder
    );
    let mut other = DeviceGroup::from_devices(group.devices().to_vec()).unwrap();
    other.collective_target(&calibrated_links()).unwrap();
    let endpoints = [
        DirectedRankEndpoint {
            rank: ranks[0],
            src: Some(&src0),
            dst: Some(&dst0),
        },
        DirectedRankEndpoint {
            rank: ranks[1],
            src: Some(&src1),
            dst: Some(&dst1),
        },
    ];
    let mut spec = CollectiveEffectSpec {
        node_id: StepNodeId(0),
        op,
        ranks: &ranks,
        payload_bytes: 16,
        memory_scope: MemoryScope::MultiGpu,
        exact_floor: true,
        precision: CollectivePrecisionPolicy::DeterministicF32,
        dtype: CollectiveDType::F32,
        endpoints: &endpoints,
        realization: None,
    };
    assert!(
        group
            .dispatch_collective(&spec)
            .err()
            .unwrap()
            .contains("no scheduled realization")
    );
    spec.realization = Some(route.clone());
    assert!(
        other
            .dispatch_collective(&spec)
            .err()
            .unwrap()
            .contains("another communicator")
    );
    spec.payload_bytes = 12;
    assert!(
        group
            .dispatch_collective(&spec)
            .err()
            .unwrap()
            .contains("scheduled operation")
    );
    spec.payload_bytes = 16;
    // Recalibration expires existing authority, even if the ranks and selected
    // transport remain the same. None of the failures can silently restage.
    let mut revised = calibrated_links();
    let GroupLinkCurveBound::Calibrated(link) = &mut revised else {
        unreachable!()
    };
    link.curve.transports[0].latency_us += 1.0;
    group.collective_target(&revised).unwrap();
    assert!(
        group
            .dispatch_collective(&spec)
            .err()
            .unwrap()
            .contains("another communicator")
    );
    let target = group.collective_target(&calibrated_links()).unwrap();
    assert!(!target.owns(&route));
    assert_eq!(read_f32(&dst1), vec![2.0, 3.0, 2.0, 6.0]);

    // 4. AllGather, ReduceScatter(Sum), and SendRecv directly through DeviceGroup dispatcher.
    let ag_dst0 = alloc(&[0.0; 8]);
    let ag_dst1 = alloc(&[0.0; 8]);
    group
        .dispatch_collective(&CollectiveEffectSpec {
            node_id: StepNodeId(1),
            realization: Some(
                target
                    .only_route(CollectiveOp::AllGather, &[RankId(0), RankId(1)], 16, true)
                    .unwrap(),
            ),
            op: CollectiveOp::AllGather,
            ranks: &[RankId(0), RankId(1)],
            payload_bytes: 16,
            memory_scope: MemoryScope::MultiGpu,
            exact_floor: true,
            precision: CollectivePrecisionPolicy::DeterministicF32,
            dtype: CollectiveDType::F32,
            endpoints: &[
                DirectedRankEndpoint {
                    rank: RankId(0),
                    src: Some(&src0),
                    dst: Some(&ag_dst0),
                },
                DirectedRankEndpoint {
                    rank: RankId(1),
                    src: Some(&src1),
                    dst: Some(&ag_dst1),
                },
            ],
        })
        .expect("dispatch AllGather")
        .wait()
        .expect("wait AllGather");
    let expected_ag = vec![1.5, -2.0, 3.25, 4.0, 0.5, 5.0, -1.25, 2.0];
    assert_eq!(read_f32(&ag_dst0), expected_ag);
    assert_eq!(read_f32(&ag_dst1), expected_ag);

    let rs_dst0 = alloc(&[0.0; 2]);
    let rs_dst1 = alloc(&[0.0; 2]);
    group
        .dispatch_collective(&CollectiveEffectSpec {
            node_id: StepNodeId(2),
            realization: Some(
                target
                    .only_route(
                        CollectiveOp::ReduceScatter(ReduceOp::Sum),
                        &[RankId(0), RankId(1)],
                        16,
                        true,
                    )
                    .unwrap(),
            ),
            op: CollectiveOp::ReduceScatter(ReduceOp::Sum),
            ranks: &[RankId(0), RankId(1)],
            payload_bytes: 16,
            memory_scope: MemoryScope::MultiGpu,
            exact_floor: true,
            precision: CollectivePrecisionPolicy::DeterministicF32,
            dtype: CollectiveDType::F32,
            endpoints: &[
                DirectedRankEndpoint {
                    rank: RankId(0),
                    src: Some(&src0),
                    dst: Some(&rs_dst0),
                },
                DirectedRankEndpoint {
                    rank: RankId(1),
                    src: Some(&src1),
                    dst: Some(&rs_dst1),
                },
            ],
        })
        .expect("dispatch ReduceScatter")
        .wait()
        .expect("wait ReduceScatter");
    assert_eq!(read_f32(&rs_dst0), vec![2.0, 3.0]);
    assert_eq!(read_f32(&rs_dst1), vec![2.0, 6.0]);

    let sr_dst = alloc(&[0.0; 4]);
    group
        .dispatch_collective(&CollectiveEffectSpec {
            node_id: StepNodeId(3),
            realization: Some(
                target
                    .only_route(CollectiveOp::SendRecv, &[RankId(0), RankId(1)], 16, true)
                    .unwrap(),
            ),
            op: CollectiveOp::SendRecv,
            ranks: &[RankId(0), RankId(1)],
            payload_bytes: 16,
            memory_scope: MemoryScope::MultiGpu,
            exact_floor: true,
            precision: CollectivePrecisionPolicy::DeterministicF32,
            dtype: CollectiveDType::F32,
            endpoints: &[
                DirectedRankEndpoint {
                    rank: RankId(0),
                    src: Some(&src0),
                    dst: None,
                },
                DirectedRankEndpoint {
                    rank: RankId(1),
                    src: None,
                    dst: Some(&sr_dst),
                },
            ],
        })
        .expect("dispatch SendRecv")
        .wait()
        .expect("wait SendRecv");
    assert_eq!(read_f32(&sr_dst), vec![1.5, -2.0, 3.25, 4.0]);
}

#[test]
fn production_device_group_step_execution_enforces_calibration_and_dispatches_all_ops() {
    let api_devices = Devices::discover(&[]).expect("discover API devices");
    let api_cpu = api_devices
        .open_backend(BackendName::Cpu)
        .expect("open API CPU");
    let rt_cpu = Arc::clone(api_cpu.inner());
    let charges = RuntimeCharges::tally(&rt_cpu);
    let f32_repr = representation("f32").expect("f32 repr");

    let alloc = |vals: &[f32]| -> Arc<TensorInner> {
        Arc::new(
            TensorInner::from_host(&charges, f32_repr, &[vals.len() as u64], &f32_bytes(vals))
                .expect("allocate f32 tensor"),
        )
    };

    let src0 = alloc(&[1.5, -2.0, 3.25, 4.0]);
    let src1 = alloc(&[0.5, 5.0, -1.25, 2.0]);
    let ar_dst0 = alloc(&[0.0; 4]);
    let ar_dst1 = alloc(&[0.0; 4]);
    let ag_dst0 = alloc(&[0.0; 8]);
    let ag_dst1 = alloc(&[0.0; 8]);
    let rs_dst0 = alloc(&[0.0; 2]);
    let rs_dst1 = alloc(&[0.0; 2]);
    let sr_dst = alloc(&[0.0; 4]);

    let mut group = DeviceGroup::from_devices(vec![api_cpu.clone(), api_cpu.clone()])
        .expect("open P=2 DeviceGroup");
    let target = group.collective_target(&calibrated_links()).unwrap();
    let mut b = ComposedStepGraphBuilder::new();
    b.add_node(StepLaunchNode {
        id: StepNodeId(0),
        name: "allreduce_sum".into(),
        device: DeviceId(0),
        predecessors: Vec::new(),
        pdl_eligible: false,
        kind: StepNodeKind::Collective {
            realization: Some(
                target
                    .only_route(
                        CollectiveOp::AllReduce(ReduceOp::Sum),
                        &[RankId(0), RankId(1)],
                        16,
                        true,
                    )
                    .unwrap(),
            ),
            op: CollectiveOp::AllReduce(ReduceOp::Sum),
            ranks: vec![RankId(0), RankId(1)],
            payload_bytes: 16,
            memory_scope: MemoryScope::MultiGpu,
            exact_floor: true,
            src_scratch: None,
            dst_scratch: None,
        },
        workload: NodeWorkloadMetrics::default(),
    })
    .expect("add AllReduce");
    b.add_node(StepLaunchNode {
        id: StepNodeId(1),
        name: "allgather".into(),
        device: DeviceId(0),
        predecessors: vec![StepNodeId(0)],
        pdl_eligible: false,
        kind: StepNodeKind::Collective {
            realization: Some(
                target
                    .only_route(CollectiveOp::AllGather, &[RankId(0), RankId(1)], 16, true)
                    .unwrap(),
            ),
            op: CollectiveOp::AllGather,
            ranks: vec![RankId(0), RankId(1)],
            payload_bytes: 16,
            memory_scope: MemoryScope::MultiGpu,
            exact_floor: true,
            src_scratch: None,
            dst_scratch: None,
        },
        workload: NodeWorkloadMetrics::default(),
    })
    .expect("add AllGather");
    b.add_node(StepLaunchNode {
        id: StepNodeId(2),
        name: "reducescatter_sum".into(),
        device: DeviceId(0),
        predecessors: vec![StepNodeId(1)],
        pdl_eligible: false,
        kind: StepNodeKind::Collective {
            realization: Some(
                target
                    .only_route(
                        CollectiveOp::ReduceScatter(ReduceOp::Sum),
                        &[RankId(0), RankId(1)],
                        16,
                        true,
                    )
                    .unwrap(),
            ),
            op: CollectiveOp::ReduceScatter(ReduceOp::Sum),
            ranks: vec![RankId(0), RankId(1)],
            payload_bytes: 16,
            memory_scope: MemoryScope::MultiGpu,
            exact_floor: true,
            src_scratch: None,
            dst_scratch: None,
        },
        workload: NodeWorkloadMetrics::default(),
    })
    .expect("add ReduceScatter");
    b.add_node(StepLaunchNode {
        id: StepNodeId(3),
        name: "sendrecv".into(),
        device: DeviceId(0),
        predecessors: vec![StepNodeId(2)],
        pdl_eligible: false,
        kind: StepNodeKind::Collective {
            realization: Some(
                target
                    .only_route(CollectiveOp::SendRecv, &[RankId(0), RankId(1)], 16, true)
                    .unwrap(),
            ),
            op: CollectiveOp::SendRecv,
            ranks: vec![RankId(0), RankId(1)],
            payload_bytes: 16,
            memory_scope: MemoryScope::MultiGpu,
            exact_floor: true,
            src_scratch: None,
            dst_scratch: None,
        },
        workload: NodeWorkloadMetrics::default(),
    })
    .expect("add SendRecv");

    let graph = b.finalize().expect("finalize multi-op collective graph");
    let mut plan = CompiledStepPlan::compile(
        graph,
        Arc::clone(&rt_cpu),
        StableEntryId::from_step_digest([11; 32]),
        charges.clone(),
    );

    let make_bindings = || {
        HashMap::from([
            (
                StepNodeId(0),
                DirectedCollectiveBinding {
                    precision: CollectivePrecisionPolicy::DeterministicF32,
                    dtype: CollectiveDType::F32,
                    endpoints: vec![
                        DirectedRankEndpoint {
                            rank: RankId(0),
                            src: Some(&src0),
                            dst: Some(&ar_dst0),
                        },
                        DirectedRankEndpoint {
                            rank: RankId(1),
                            src: Some(&src1),
                            dst: Some(&ar_dst1),
                        },
                    ],
                },
            ),
            (
                StepNodeId(1),
                DirectedCollectiveBinding {
                    precision: CollectivePrecisionPolicy::DeterministicF32,
                    dtype: CollectiveDType::F32,
                    endpoints: vec![
                        DirectedRankEndpoint {
                            rank: RankId(0),
                            src: Some(&src0),
                            dst: Some(&ag_dst0),
                        },
                        DirectedRankEndpoint {
                            rank: RankId(1),
                            src: Some(&src1),
                            dst: Some(&ag_dst1),
                        },
                    ],
                },
            ),
            (
                StepNodeId(2),
                DirectedCollectiveBinding {
                    precision: CollectivePrecisionPolicy::DeterministicF32,
                    dtype: CollectiveDType::F32,
                    endpoints: vec![
                        DirectedRankEndpoint {
                            rank: RankId(0),
                            src: Some(&src0),
                            dst: Some(&rs_dst0),
                        },
                        DirectedRankEndpoint {
                            rank: RankId(1),
                            src: Some(&src1),
                            dst: Some(&rs_dst1),
                        },
                    ],
                },
            ),
            (
                StepNodeId(3),
                DirectedCollectiveBinding {
                    precision: CollectivePrecisionPolicy::DeterministicF32,
                    dtype: CollectiveDType::F32,
                    endpoints: vec![
                        DirectedRankEndpoint {
                            rank: RankId(0),
                            src: Some(&src0),
                            dst: None,
                        },
                        DirectedRankEndpoint {
                            rank: RankId(1),
                            src: None,
                            dst: Some(&sr_dst),
                        },
                    ],
                },
            ),
        ])
    };

    let uncalibrated = resolve_group_link_curve_bound(&group, &PairwiseLinks::empty());
    assert!(uncalibrated.is_uncalibrated());

    // 1. P >= 2 with uncalibrated link curve must fail closed before executing any node.
    let run_uncal = plan
        .rebind_and_revalidate(None, BindingGenerations::new(1), &HashMap::new(), None)
        .expect("rebind uncalibrated");
    let err = group
        .execute_step_with_collectives(
            &mut plan,
            run_uncal,
            HashMap::new(),
            make_bindings(),
            &uncalibrated,
            None,
        )
        .expect_err("uncalibrated P=2 must fail closed");
    assert!(
        matches!(err, StepGraphError::CollectiveFailed { ref reason, .. } if reason.contains("not calibrated")),
        "expected uncalibrated CollectiveFailed, got {err:?}"
    );
    assert_eq!(read_f32(&ar_dst0), vec![0.0; 4]);
    assert_eq!(read_f32(&sr_dst), vec![0.0; 4]);

    // 2. Calibrated P >= 2 executes all 4 collective ops through production DeviceGroup entrypoint.
    let calibrated = calibrated_links();
    let run_cal = plan
        .rebind_and_revalidate(None, BindingGenerations::new(2), &HashMap::new(), None)
        .expect("rebind calibrated");
    let receipt = group
        .execute_step_with_collectives(
            &mut plan,
            run_cal,
            HashMap::new(),
            make_bindings(),
            &calibrated,
            None,
        )
        .expect("calibrated P=2 production step must succeed");
    assert_eq!(
        receipt.node_outcomes,
        vec![
            (StepNodeId(0), NodeExecutionOutcome::Executed),
            (StepNodeId(1), NodeExecutionOutcome::Executed),
            (StepNodeId(2), NodeExecutionOutcome::Executed),
            (StepNodeId(3), NodeExecutionOutcome::Executed),
        ]
    );
    assert_eq!(read_f32(&ar_dst0), vec![2.0, 3.0, 2.0, 6.0]);
    assert_eq!(read_f32(&ar_dst1), vec![2.0, 3.0, 2.0, 6.0]);
    let expected_ag = vec![1.5, -2.0, 3.25, 4.0, 0.5, 5.0, -1.25, 2.0];
    assert_eq!(read_f32(&ag_dst0), expected_ag);
    assert_eq!(read_f32(&ag_dst1), expected_ag);
    assert_eq!(read_f32(&rs_dst0), vec![2.0, 3.0]);
    assert_eq!(read_f32(&rs_dst1), vec![2.0, 6.0]);
    assert_eq!(read_f32(&sr_dst), vec![1.5, -2.0, 3.25, 4.0]);

    // 3. P == 1 executes cleanly with LocalSingleRank.
    let mut single = DeviceGroup::single(api_cpu);
    let single_dst = alloc(&[0.0; 4]);
    let mut b1 = ComposedStepGraphBuilder::new();
    b1.add_node(StepLaunchNode {
        id: StepNodeId(0),
        name: "single_allreduce".into(),
        device: DeviceId(0),
        predecessors: Vec::new(),
        pdl_eligible: false,
        kind: StepNodeKind::Collective {
            realization: None,
            op: CollectiveOp::AllReduce(ReduceOp::Sum),
            ranks: vec![RankId(0)],
            payload_bytes: 16,
            memory_scope: MemoryScope::Device,
            exact_floor: true,
            src_scratch: None,
            dst_scratch: None,
        },
        workload: NodeWorkloadMetrics::default(),
    })
    .expect("add single-rank AllReduce");
    let mut plan1 = CompiledStepPlan::compile(
        b1.finalize().expect("finalize P=1 graph"),
        Arc::clone(&rt_cpu),
        StableEntryId::from_step_digest([12; 32]),
        charges,
    );
    let run1 = plan1
        .rebind_and_revalidate(None, BindingGenerations::new(1), &HashMap::new(), None)
        .expect("rebind P=1");
    let receipt1 = single
        .execute_step_with_collectives(
            &mut plan1,
            run1,
            HashMap::new(),
            HashMap::from([(
                StepNodeId(0),
                DirectedCollectiveBinding {
                    precision: CollectivePrecisionPolicy::DeterministicF32,
                    dtype: CollectiveDType::F32,
                    endpoints: vec![DirectedRankEndpoint {
                        rank: RankId(0),
                        src: Some(&src0),
                        dst: Some(&single_dst),
                    }],
                },
            )]),
            &GroupLinkCurveBound::LocalSingleRank,
            None,
        )
        .expect("P=1 production step must succeed");
    assert_eq!(
        receipt1.node_outcomes,
        vec![(StepNodeId(0), NodeExecutionOutcome::Executed)]
    );
    assert_eq!(read_f32(&single_dst), vec![1.5, -2.0, 3.25, 4.0]);
}

fn calibrated_links() -> GroupLinkCurveBound {
    GroupLinkCurveBound::Calibrated(ResolvedGroupLinkCurve {
        curve: LinkCurve::from_transports(
            vec![TransportCurve {
                mechanism: LinkTransportKind::HostStaged,
                latency_us: 12.0,
                bandwidth_gb_s: 20.0,
                deterministic_order: true,
            }],
            2,
        ),
        source: LinkCalibrationSource::MeasuredGroup,
        shared_contention_domains: Vec::new(),
    })
}

#[test]
fn independent_rank_plans_share_reductions_and_retire_their_own_endpoint_pins() {
    let devices = Devices::discover(&[]).unwrap();
    let cpus: Vec<_> = (0..2)
        .map(|_| {
            crate::testing::open_backend_tallied(&devices, BackendName::Cpu, Default::default())
                .unwrap()
                .0
        })
        .collect();
    assert_ne!(cpus[0].inner().device_id(), cpus[1].inner().device_id());
    let mut group = DeviceGroup::from_devices(cpus.clone()).unwrap();
    let target = group.collective_target(&calibrated_links()).unwrap();
    let route = target
        .only_route(
            CollectiveOp::AllReduce(ReduceOp::Sum),
            &[RankId(0), RankId(1)],
            4,
            true,
        )
        .unwrap();
    let modes = vec![
        (ReduceWriteMode::AddResidual, route.clone()),
        (ReduceWriteMode::OverwriteDst, route.clone()),
    ];
    assert!(
        group
            .rank_dispatchers(&GroupLinkCurveBound::LocalSingleRank, modes.clone())
            .is_err()
    );
    std::thread::scope(|scope| {
        let (serve, dispatchers) = group.rank_dispatchers(&calibrated_links(), modes).unwrap();
        let workers: Vec<_> = dispatchers
            .into_iter()
            .zip(cpus)
            .enumerate()
            .map(|(i, (mut dispatcher, cpu))| {
                let target = target.clone();
                crate::threads::spawn_scoped(scope, "collective-rank", move || {
                    let rank = RankId(i as u32);
                    let charges = RuntimeCharges::tally(cpu.inner());
                    let alloc = |v| {
                        Arc::new(
                            TensorInner::from_host(
                                &charges,
                                representation("f32").unwrap(),
                                &[2],
                                &f32_bytes(&[v, 17.0]),
                            )
                            .unwrap(),
                        )
                    };
                    let src = alloc(1.0 + i as f32);
                    let dst = alloc(10.0 * (1.0 + i as f32));
                    let mut b = ComposedStepGraphBuilder::new();
                    let mut bindings = HashMap::new();
                    for (j, source) in [&src, &dst].into_iter().enumerate() {
                        let id = StepNodeId((i * 10 + j) as u32);
                        b.add_node(StepLaunchNode {
                            id,
                            name: format!("reduce_{j}"),
                            device: DeviceId(rank.0),
                            predecessors: if j == 0 {
                                Vec::new()
                            } else {
                                vec![StepNodeId(id.0 - 1)]
                            },
                            pdl_eligible: false,
                            kind: StepNodeKind::Collective {
                                realization: Some(
                                    target
                                        .only_route(
                                            CollectiveOp::AllReduce(ReduceOp::Sum),
                                            &[RankId(0), RankId(1)],
                                            4,
                                            true,
                                        )
                                        .unwrap(),
                                ),
                                op: CollectiveOp::AllReduce(ReduceOp::Sum),
                                ranks: vec![RankId(0), RankId(1)],
                                payload_bytes: 4,
                                memory_scope: MemoryScope::MultiGpu,
                                exact_floor: true,
                                src_scratch: None,
                                dst_scratch: None,
                            },
                            workload: NodeWorkloadMetrics::default(),
                        })
                        .unwrap();
                        bindings.insert(
                            id,
                            DirectedCollectiveBinding {
                                precision: CollectivePrecisionPolicy::DeterministicF32,
                                dtype: CollectiveDType::F32,
                                endpoints: vec![DirectedRankEndpoint {
                                    rank,
                                    src: Some(source),
                                    dst: Some(&dst),
                                }],
                            },
                        );
                    }
                    let mut plan = CompiledStepPlan::compile(
                        b.finalize().unwrap(),
                        Arc::clone(cpu.inner()),
                        StableEntryId::from_step_digest([42; 32]),
                        charges,
                    );
                    let cache = Arc::clone(plan.index_cache());
                    let allocation = tensor_geometry(&dst).allocation_id;
                    let before = cache.current_write_gen(allocation);
                    let run = plan
                        .rebind_and_revalidate(
                            None,
                            BindingGenerations::new(1),
                            &HashMap::new(),
                            None,
                        )
                        .unwrap();
                    let completion = plan
                        .execute_revalidated_with_collectives_async(
                            run,
                            HashMap::new(),
                            bindings,
                            Some(&mut dispatcher),
                            None,
                        )
                        .unwrap();
                    assert_eq!(completion.active_hazard_pin_count(), 2);
                    assert_eq!(cache.active_pins(allocation), 1);
                    assert!(cache.current_write_gen(allocation) > before);
                    assert!(dst.write_from_host(&f32_bytes(&[0.0, 0.0])).is_err());
                    completion.wait().unwrap();
                    assert_eq!(cache.active_pins(allocation), 0);
                    // (10 + 1 + 2) + (20 + 1 + 2). Only the prefix participates.
                    assert_eq!(read_f32(&dst), vec![36.0, 17.0]);
                })
                .unwrap()
            })
            .collect();
        serve().unwrap();
        for worker in workers {
            worker.join().unwrap();
        }
    });

    // A rank that never reaches the first reduction cannot strand the owner.
    let (serve, mut ranks) = group
        .rank_dispatchers(
            &calibrated_links(),
            vec![(ReduceWriteMode::AddResidual, route)],
        )
        .unwrap();
    drop(ranks.remove(0));
    assert!(serve().unwrap_err().contains("rank 0"));
}

fn open_cpu() -> crate::Device {
    crate::testing::open_backend_tallied(
        &Devices::discover(&[]).unwrap(),
        BackendName::Cpu,
        Default::default(),
    )
    .unwrap()
    .0
}

fn measured_cpu_links(group: &mut DeviceGroup) -> Result<GroupLinkCurveBound, String> {
    let charges = group
        .devices()
        .iter()
        .map(crate::Charges::tally)
        .collect::<Vec<_>>();
    let measured = group
        .measure_host_staged_curve(&charges)?
        .ok_or("expected host-staged CPU transport")?;
    Ok(GroupLinkCurveBound::Calibrated(measured))
}

#[test]
fn device_group_dispatches_directed_collectives_end_to_end_through_compiled_step_plan() {
    let cpus = [open_cpu(), open_cpu()];
    let rt_cpu = Arc::clone(cpus[0].inner());
    let charges = RuntimeCharges::tally(&rt_cpu);
    let f32_repr = representation("f32").expect("f32 repr");
    let mut group = DeviceGroup::from_devices(cpus.to_vec()).unwrap();
    let bound = measured_cpu_links(&mut group).unwrap();
    let target = group.collective_target(&bound).unwrap();
    let alloc_f32 = |rank: usize, vals: &[f32]| -> Arc<TensorInner> {
        let charges = RuntimeCharges::tally(cpus[rank].inner());
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        Arc::new(
            TensorInner::from_host(&charges, f32_repr, &[vals.len() as u64], &bytes)
                .expect("allocate f32 tensor"),
        )
    };
    // 1. AllReduce(Sum) through CompiledStepPlan + DeviceGroup as CollectiveEffectDispatcher.
    let src0 = alloc_f32(0, &[1.5, -2.0, 3.25, 4.0]);
    let src1 = alloc_f32(1, &[0.5, 5.0, -1.25, 2.0]);
    let dst0 = alloc_f32(0, &[0.0; 4]);
    let dst1 = alloc_f32(1, &[0.0; 4]);
    let mut b = ComposedStepGraphBuilder::new();
    b.add_node(StepLaunchNode {
        id: StepNodeId(0),
        name: "ar_sum".into(),
        device: DeviceId(0),
        predecessors: Vec::new(),
        pdl_eligible: false,
        kind: StepNodeKind::Collective {
            realization: Some(
                target
                    .only_route(
                        CollectiveOp::AllReduce(ReduceOp::Sum),
                        &[RankId(0), RankId(1)],
                        16,
                        true,
                    )
                    .unwrap(),
            ),
            op: CollectiveOp::AllReduce(ReduceOp::Sum),
            ranks: vec![RankId(0), RankId(1)],
            payload_bytes: 16,
            memory_scope: MemoryScope::MultiGpu,
            exact_floor: true,
            src_scratch: None,
            dst_scratch: None,
        },
        workload: NodeWorkloadMetrics::default(),
    })
    .expect("add AllReduce node");
    let graph = b.finalize().expect("finalize AllReduce graph");
    let entry_id = seismic_lang::ids::StableEntryId::from_step_digest([7; 32]);
    let mut plan = CompiledStepPlan::compile(graph, Arc::clone(&rt_cpu), entry_id, charges.clone());
    let run = plan
        .rebind_and_revalidate(None, BindingGenerations::new(1), &HashMap::new(), None)
        .expect("rebind AllReduce");
    let binding = DirectedCollectiveBinding {
        precision: CollectivePrecisionPolicy::DeterministicF32,
        dtype: CollectiveDType::F32,
        endpoints: vec![
            DirectedRankEndpoint {
                rank: RankId(0),
                src: Some(&src0),
                dst: Some(&dst0),
            },
            DirectedRankEndpoint {
                rank: RankId(1),
                src: Some(&src1),
                dst: Some(&dst1),
            },
        ],
    };
    let receipt = group
        .execute_step_with_collectives_async(
            &mut plan,
            run,
            HashMap::new(),
            HashMap::from([(StepNodeId(0), binding)]),
            &bound,
            None,
        )
        .expect("execute AllReduce with DeviceGroup dispatcher")
        .wait()
        .expect("wait AllReduce completion");
    assert_eq!(
        receipt.node_outcomes,
        vec![(StepNodeId(0), NodeExecutionOutcome::Executed)]
    );
    assert_eq!(read_f32(&dst0), vec![2.0, 3.0, 2.0, 6.0]);
    assert_eq!(read_f32(&dst1), vec![2.0, 3.0, 2.0, 6.0]);

    // 2. AllGather through DeviceGroup::dispatch_collective.
    let ag_dst0 = alloc_f32(0, &[0.0; 8]);
    let ag_dst1 = alloc_f32(1, &[0.0; 8]);
    let ag_spec = CollectiveEffectSpec {
        node_id: StepNodeId(1),
        realization: Some(
            target
                .only_route(CollectiveOp::AllGather, &[RankId(0), RankId(1)], 16, true)
                .unwrap(),
        ),
        op: CollectiveOp::AllGather,
        ranks: &[RankId(0), RankId(1)],
        payload_bytes: 16,
        memory_scope: MemoryScope::MultiGpu,
        exact_floor: true,
        precision: CollectivePrecisionPolicy::DeterministicF32,
        dtype: CollectiveDType::F32,
        endpoints: &[
            DirectedRankEndpoint {
                rank: RankId(0),
                src: Some(&src0),
                dst: Some(&ag_dst0),
            },
            DirectedRankEndpoint {
                rank: RankId(1),
                src: Some(&src1),
                dst: Some(&ag_dst1),
            },
        ],
    };
    group
        .dispatch_collective(&ag_spec)
        .expect("dispatch AllGather")
        .wait()
        .expect("wait AllGather");
    let expected_ag = vec![1.5, -2.0, 3.25, 4.0, 0.5, 5.0, -1.25, 2.0];
    assert_eq!(read_f32(&ag_dst0), expected_ag);
    assert_eq!(read_f32(&ag_dst1), expected_ag);

    // 3. ReduceScatter(Sum) through DeviceGroup::dispatch_collective.
    let rs_dst0 = alloc_f32(0, &[0.0; 2]);
    let rs_dst1 = alloc_f32(1, &[0.0; 2]);
    let rs_spec = CollectiveEffectSpec {
        node_id: StepNodeId(2),
        realization: Some(
            target
                .only_route(
                    CollectiveOp::ReduceScatter(ReduceOp::Sum),
                    &[RankId(0), RankId(1)],
                    16,
                    true,
                )
                .unwrap(),
        ),
        op: CollectiveOp::ReduceScatter(ReduceOp::Sum),
        ranks: &[RankId(0), RankId(1)],
        payload_bytes: 16,
        memory_scope: MemoryScope::MultiGpu,
        exact_floor: true,
        precision: CollectivePrecisionPolicy::DeterministicF32,
        dtype: CollectiveDType::F32,
        endpoints: &[
            DirectedRankEndpoint {
                rank: RankId(0),
                src: Some(&src0),
                dst: Some(&rs_dst0),
            },
            DirectedRankEndpoint {
                rank: RankId(1),
                src: Some(&src1),
                dst: Some(&rs_dst1),
            },
        ],
    };
    group
        .dispatch_collective(&rs_spec)
        .expect("dispatch ReduceScatter")
        .wait()
        .expect("wait ReduceScatter");
    assert_eq!(read_f32(&rs_dst0), vec![2.0, 3.0]);
    assert_eq!(read_f32(&rs_dst1), vec![2.0, 6.0]);

    // 4. SendRecv (rank 0 -> rank 1) through DeviceGroup::dispatch_collective.
    let sr_dst = alloc_f32(1, &[0.0; 4]);
    let sr_spec = CollectiveEffectSpec {
        node_id: StepNodeId(3),
        realization: Some(
            target
                .only_route(CollectiveOp::SendRecv, &[RankId(0), RankId(1)], 16, true)
                .unwrap(),
        ),
        op: CollectiveOp::SendRecv,
        ranks: &[RankId(0), RankId(1)],
        payload_bytes: 16,
        memory_scope: MemoryScope::MultiGpu,
        exact_floor: true,
        precision: CollectivePrecisionPolicy::DeterministicF32,
        dtype: CollectiveDType::F32,
        endpoints: &[
            DirectedRankEndpoint {
                rank: RankId(0),
                src: Some(&src0),
                dst: None,
            },
            DirectedRankEndpoint {
                rank: RankId(1),
                src: None,
                dst: Some(&sr_dst),
            },
        ],
    };
    group
        .dispatch_collective(&sr_spec)
        .expect("dispatch SendRecv")
        .wait()
        .expect("wait SendRecv");
    assert_eq!(read_f32(&sr_dst), vec![1.5, -2.0, 3.25, 4.0]);
}

/// A missing rank and mismatched byte counts must both release every waiter.
/// The same devices must then accept a clean reduction with fresh dispatchers.
#[test]
fn collective_rank_failure_or_disagreement_unblocks_peers_and_retry() {
    #[derive(Clone, Copy)]
    enum Case {
        LostRank,
        Panic,
        MismatchedSize,
        Retry,
    }
    let cpus = [open_cpu(), open_cpu()];
    let mut group = DeviceGroup::from_devices(cpus.to_vec()).unwrap();
    let bound = measured_cpu_links(&mut group).unwrap();
    let target = group.collective_target(&bound).unwrap();
    for case in [
        Case::LostRank,
        Case::Panic,
        Case::MismatchedSize,
        Case::Retry,
    ] {
        let (serve, dispatchers) = group
            .rank_dispatchers(
                &bound,
                vec![(
                    ReduceWriteMode::OverwriteDst,
                    target
                        .only_route(
                            CollectiveOp::AllReduce(ReduceOp::Sum),
                            &[RankId(0), RankId(1)],
                            8,
                            true,
                        )
                        .unwrap(),
                )],
            )
            .unwrap();
        std::thread::scope(|scope| {
            let workers = dispatchers
                .into_iter()
                .enumerate()
                .map(|(rank, mut dispatcher)| {
                    let target = target.clone();
                    let device = Arc::clone(cpus[rank].inner());
                    crate::threads::spawn_scoped(
                        scope,
                        "collective-rank",
                        move || -> Result<Vec<u8>, String> {
                            if matches!(case, Case::Panic) && rank == 1 {
                                panic!("injected rank panic before rendezvous");
                            }
                            if matches!(case, Case::LostRank) && rank == 1 {
                                return Err("injected rank failure".into());
                            }
                            let charges = RuntimeCharges::tally(&device);
                            let n = if matches!(case, Case::MismatchedSize) && rank == 1 {
                                1u64
                            } else {
                                2
                            };
                            let tensor = |value: f32| {
                                Arc::new(
                                    TensorInner::from_host(
                                        &charges,
                                        representation("f32").unwrap(),
                                        &[n],
                                        &value.to_le_bytes().repeat(n as usize),
                                    )
                                    .unwrap(),
                                )
                            };
                            let src = tensor(rank as f32 + 1.0);
                            let dst = tensor(0.0);
                            let completion =
                                dispatcher.dispatch_collective(&CollectiveEffectSpec {
                                    node_id: StepNodeId(0),
                                    realization: Some(
                                        target
                                            .only_route(
                                                CollectiveOp::AllReduce(ReduceOp::Sum),
                                                &[RankId(0), RankId(1)],
                                                n * 4,
                                                true,
                                            )
                                            .unwrap(),
                                    ),
                                    op: CollectiveOp::AllReduce(ReduceOp::Sum),
                                    ranks: &[RankId(0), RankId(1)],
                                    payload_bytes: n * 4,
                                    memory_scope: MemoryScope::MultiGpu,
                                    exact_floor: true,
                                    precision: CollectivePrecisionPolicy::DeterministicF32,
                                    dtype: CollectiveDType::F32,
                                    endpoints: &[DirectedRankEndpoint {
                                        rank: RankId(rank as u32),
                                        src: Some(&src),
                                        dst: Some(&dst),
                                    }],
                                })?;
                            completion.wait().map_err(|error| format!("{error:?}"))?;
                            Ok(dst.read_to_host().unwrap())
                        },
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>();
            let result = serve();
            match case {
                Case::LostRank | Case::Panic => {
                    assert!(result.unwrap_err().contains("rank 1 left"))
                }
                Case::MismatchedSize => assert!(result.unwrap_err().contains("rank 1 disagrees")),
                Case::Retry => result.unwrap(),
            }
            for (rank, worker) in workers.into_iter().enumerate() {
                if matches!(case, Case::Panic) && rank == 1 {
                    assert!(worker.join().is_err());
                    continue;
                }
                let result = worker.join().expect("rank worker panicked");
                match case {
                    Case::LostRank | Case::Panic | Case::MismatchedSize => assert!(result.is_err()),
                    Case::Retry => assert_eq!(result.unwrap(), 3f32.to_le_bytes().repeat(2)),
                }
            }
        });
    }
}
