//! Per-service `ComputeDemand` contract tests (Astra `m3jc7p`).
//!
//! Verifies:
//! 1. Order invariance (`A + B` == `B + A` across demand, cost, service load, and missing rates).
//! 2. Matrix A + Matrix B sharing the same physical pipe (`MatrixFp`) ADD service (`+=`) rather than
//!    overwriting or claiming independent parallel capacity, and AMX tile session setup is billed ONCE.
//! 3. Vector-dominant vs matrix-dominant fused launches reflect whichever pipe dominates in nominal
//!    overlap while preserving serialized sensitivity (`serial_service_us`, `Slow`) and per-pipe loads.
//! 4. Inclusive (`includes_dispatch = true`) + differential (`includes_dispatch = false`) mixes never
//!    drop `includes_dispatch` regardless of order and bill ONE dispatch per launch.
//! 5. Unknown/unpriced residual tail (`unpriced_residual_ops > 0.0`) always fails closed with
//!    `MissingServiceRates::UNSUPPORTED`.
//! 6. Fused `MatrixAtom(0) + VectorFp32` epilogue beats split 2-launch when epilogue traffic and launch
//!    overhead dominate, with ZERO `MissingServiceRates::UNSUPPORTED`, and propagates cleanly through
//!    `FormationBounds`, `PrefixServiceProfile`, and `order_for_shared_rates`.
//! 7. Exact offline calibrated SM120 (RTX 5090) `feed_forward.seismic::dense_output` scenario
//!    (`bf16`, `f16`, `q4_0`, `q8g32s`) — fused `MatrixAtom(0) + VectorFp32` epilogue succeeds with
//!    ZERO `MissingServiceRates::UNSUPPORTED`!

mod common;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{StagedBindings, check_module, monomorphize_entry, parse_module};
use seismic_lang::registry::representation;
use seismic_loop_ir::compute::ViewDecl;
use seismic_loop_ir::compute::lift_ast::lift_monomorphized_entry;
use seismic_loop_ir::TensorRole;
use seismic_operand::recipe::{
    ExecutionModeEdge, ExecutionModeKind, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
    MatrixLayoutTransparency, PackedDotSignMode, PackedDotSpec, StorageCapabilities,
};
use seismic_operand::{CpuScalarOp, DevicePhysics, DeviceSpec, PhysicalService, SampledRate};
use seismic_schedule::planner::makespan::PrefixServiceProfile;
use seismic_schedule::planner::{
    ArithmeticDemand, ComputeDemand, DagLaunchNode, DagMaterializationEdge, DagPlanCandidate,
    EventDemand, FormationBounds, MatrixInstruction, MissingServiceRates, PhysicalCandidateSpec,
    ResourceServiceDemand, default_resource_graph_for_device, evaluate_dag_plan_critical_path,
    evaluate_physical_candidates, evaluate_resource_services, project_resource_services,
};
use seismic_schedule::planning::partition::{
    GlobalSearchConfig, StepOperatorNode, propose_plan_graph_alternatives_for_device_spec,
    search_optimal_partition_plan,
};
use seismic_schedule::planning::plan_graph::build_plan_graph_from_composed_for_device_spec;
use seismic_schedule::planning::providers::{ContractMapPayload, TypedOpExecutionPayload};
use seismic_schedule::planning::region_compose::{
    EntryPortBinding, EntryResourceEstimate, ParallelDomainSummary, RegionDispatchRegime,
    RegionEntryInput, RegionPortTarget, compose_region_for_device_spec,
};
use seismic_schedule::{DispatchGrid, ResolvedLaunchPayload, ScheduleProgramOptions};
use std::collections::BTreeMap;

const FEED_FORWARD_SRC: &str =
    include_str!("../../../../engine/kernels/computations/feed_forward.seismic");

fn sm120_multi_atom_spec() -> DeviceSpec {
    let base = common::sm120_device_spec();
    let (id, mut caps, limits, dialect, hierarchy) = base.into_parts();
    caps.storage = StorageCapabilities {
        storage_buffer_16bit: true,
        storage_buffer_8bit: true,
        workgroup_16bit: true,
        workgroup_8bit: true,
        ..StorageCapabilities::default()
    };
    caps.matrix_atoms = vec![
        // Atom 0: F16 x F16 -> F32 (MatrixFp)
        MatrixAtomSpec::new_dense(
            16,
            8,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        ),
        // Atom 1: BF16 x BF16 -> F32 (MatrixFp — shares same physical pipe as Atom 0!)
        MatrixAtomSpec::new_dense(
            16,
            8,
            16,
            MatrixElem::BF16,
            MatrixElem::BF16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        ),
        // Atom 2: S8 x S8 -> S32 (MatrixS8 — independent integer matrix pipe)
        MatrixAtomSpec::new_dense(
            16,
            8,
            32,
            MatrixElem::S8,
            MatrixElem::S8,
            MatrixElem::S32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        ),
    ];
    caps.packed_dots = vec![PackedDotSpec {
        lanes_per_acc: 4,
        input_bits: 8,
        intermediate_bits: 32,
        acc_bits: 32,
        saturates_intermediate: false,
        saturates_acc: false,
        packed_4x8_input: true,
        hardware_accelerated: true,
        sign_modes: vec![PackedDotSignMode::SignedSigned],
    }];
    DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).expect("valid SM120 spec")
}

fn calibrated_sm120_physics(spec: &DeviceSpec) -> DevicePhysics {
    let legal = spec.legal_matrix_atoms();
    let id_f16 = legal[0].id();
    let id_bf16 = legal[1].id();
    let id_s8 = legal[2].id();
    DevicePhysics::test_fixture(spec, |svc| {
        Ok(match svc {
            PhysicalService::Matrix(id) if id == id_f16 => 200_000.0, // 200 TFLOP/s
            PhysicalService::Matrix(id) if id == id_bf16 => 100_000.0, // 100 TFLOP/s
            PhysicalService::Matrix(id) if id == id_s8 => 400_000.0, // 400 TOPS
            PhysicalService::VectorF32 => 50_000.0, // 50 TFLOP/s
            PhysicalService::DramRead => 1_792.0,
            PhysicalService::L2Read => 5_400.0,
            PhysicalService::WorkgroupMemory => 16_000.0,
            PhysicalService::LoadStore => 12_000.0,
            PhysicalService::WorkgroupBarrier => 15.0,
            PhysicalService::SubgroupBarrier => 5.0,
            PhysicalService::Launch => 2_000.0, // 2.0 us
            PhysicalService::PackedIntDot(_, _) => 100_000.0,
            PhysicalService::GpuGroup
            | PhysicalService::GpuFmaStep
            | PhysicalService::GpuFmaWave => 1e6,
            _ => 10_000.0,
        })
    })
    .expect("valid calibrated SM120 physics")
}

fn make_launch(id: &str, compute: ComputeDemand, global_bytes: u64) -> PhysicalCandidateSpec {
    PhysicalCandidateSpec {
        id: id.to_string(),
        block_threads: 128,
        subgroup_width: 32,
        estimated_grid: [170, 1, 1],
        smem_bytes: 0,
        regs_per_thread: 64,
        union_tax_extra_regs: 0,
        compute,
        link_us: 0.0,
        global_bytes,
        l2_bytes: 0,
        repeated_read_bytes: 0,
        instruction_demand: Default::default(),
        workgroup_traffic: None,
        dynamic_barriers_per_cta: EventDemand::Exact(0),
        launch_count: 1,
    }
}

#[test]
fn compute_demand_combination_is_strictly_order_invariant() {
    let spec = sm120_multi_atom_spec();
    let physics = calibrated_sm120_physics(&spec);

    let a_f16 = ComputeDemand::default_matrix(0, 400_000_000.0); // 2.0 us on MatrixFp
    let a_bf16 = ComputeDemand::default_matrix(1, 300_000_000.0); // 3.0 us on MatrixFp
    let a_s8 = ComputeDemand::default_matrix(2, 400_000_000.0); // 1.0 us on MatrixS8
    let a_vec = ComputeDemand::vector_fp32(250_000_000.0); // 5.0 us on VectorFp32
    let a_proposed = ComputeDemand::proposed_matrix(0, 100_000_000.0);
    let a_unpriced = ComputeDemand::unpriced_residual(50_000_000.0);

    // 1. Matrix + Vector in both orders: bit-identical demand, cost, load, missing.
    let mv = a_f16.combine(&a_vec);
    let vm = a_vec.combine(&a_f16);
    assert_eq!(mv, vm);
    assert_eq!(mv.total_flops(), 650_000_000.0);
    assert!(mv.uses_matrix_unit());
    let (cost_mv, load_mv) = project_resource_services(
        &ResourceServiceDemand { compute: mv, launch_count: 1, ..Default::default() },
        &physics,
    )
    .unwrap();
    let (cost_vm, load_vm) = project_resource_services(
        &ResourceServiceDemand { compute: vm, launch_count: 1, ..Default::default() },
        &physics,
    )
    .unwrap();
    assert_eq!(cost_mv, cost_vm);
    assert_eq!(load_mv, load_vm);
    assert!(load_mv.missing.is_empty());

    // 2. Multi-atom + vector + proposed + unpriced in forward vs reversed order.
    let terms = [&a_f16, &a_bf16, &a_s8, &a_vec, &a_proposed, &a_unpriced];
    let mut forward = ComputeDemand::zero();
    for t in terms {
        forward.merge_from(t);
    }
    let mut reversed = ComputeDemand::zero();
    for t in terms.into_iter().rev() {
        reversed.merge_from(t);
    }
    assert_eq!(forward, reversed);
    assert_eq!(forward.matrix_atoms().len(), 4);
    let (cost_f, load_f) = project_resource_services(
        &ResourceServiceDemand { compute: forward, launch_count: 1, ..Default::default() },
        &physics,
    )
    .unwrap();
    let (cost_r, load_r) = project_resource_services(
        &ResourceServiceDemand { compute: reversed, launch_count: 1, ..Default::default() },
        &physics,
    )
    .unwrap();
    assert_eq!(cost_f, cost_r);
    assert_eq!(load_f, load_r);
    assert!(load_f.missing.contains(MissingServiceRates::MATRIX_IDENTITY));
    assert!(load_f.missing.contains(MissingServiceRates::UNSUPPORTED));
}

#[test]
fn unlike_matrix_atoms_sharing_matrix_fp_pipe_add_service_and_amx_setup_counts_once() {
    let spec = sm120_multi_atom_spec();
    let physics = calibrated_sm120_physics(&spec);

    // Atom 0 (F16, 200 TFLOP/s): 400e6 ops -> 2.0 us
    // Atom 1 (BF16, 100 TFLOP/s): 300e6 ops -> 3.0 us
    // Both target ComputeBucket::MatrixFp -> MUST ADD (2.0 + 3.0 = 5.0 us), NEVER max(2, 3) = 3!
    let mut combined = ComputeDemand::default_matrix(0, 400_000_000.0);
    combined.add_matrix(MatrixInstruction::default_mode(1), 300_000_000.0);
    assert_eq!(combined.matrix_atoms().len(), 2);

    let (cost, load) = project_resource_services(
        &ResourceServiceDemand {
            compute: combined,
            launch_count: 1,
            ..Default::default()
        },
        &physics,
    )
    .unwrap();
    assert!(load.missing.is_empty());
    assert!((load.matrix_fp_us - 5.0).abs() < 1e-12, "shared MatrixFp must sum: {load:?}");
    assert!((cost.compute_us - 5.0).abs() < 1e-12, "shared MatrixFp compute_us must sum: {cost:?}");
    assert!((cost.total_us - 7.0).abs() < 1e-12, "5.0 us compute + 2.0 us launch: {cost:?}");

    // Verify AMX tile session setup is counted ONCE even when two AMX atoms share one launch.
    let amx_base = common::cpu_device_spec();
    let (id, mut caps, limits, _dialect, hierarchy) = amx_base.into_parts();
    let dialect = seismic_operand::DialectVersionFloor::CpuIsa {
        arch: seismic_operand::CpuArchKind::X86_64,
        simd_lanes: 16,
    };
    caps.execution_mode_edges = vec![ExecutionModeEdge {
        kind: ExecutionModeKind::TileConfig,
        clobbers_vector_regs: false,
        cluster_shared_unit: false,
        enter_cost_ns: 0,
        exit_cost_ns: 0,
    }];
    let mut amx_bf16 = MatrixAtomSpec::new_dense(
        16,
        16,
        32,
        MatrixElem::BF16,
        MatrixElem::BF16,
        MatrixElem::F32,
        MatrixAtomScope::Thread,
        None,
        MatrixLayoutTransparency::ExplicitLaneMap,
    );
    amx_bf16.mode_edge_index = Some(0);
    let mut amx_f16 = MatrixAtomSpec::new_dense(
        16,
        16,
        32,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
        MatrixAtomScope::Thread,
        None,
        MatrixLayoutTransparency::ExplicitLaneMap,
    );
    amx_f16.mode_edge_index = Some(0);
    caps.matrix_atoms = vec![amx_bf16, amx_f16];
    let amx_spec = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
    let legal = amx_spec.legal_matrix_atoms();
    let amx_id0 = legal[0].id();
    let amx_id1 = legal[1].id();
    let amx_physics = DevicePhysics::test_fixture(&amx_spec, |svc| {
        Ok(match svc {
            PhysicalService::Matrix(id) if id == amx_id0 => 8.0,
            PhysicalService::Matrix(id) if id == amx_id1 => 4.0,
            PhysicalService::CpuTileSession => 0.004, // 4 CTAs -> 1.0 us setup
            _ => 1.0,
        })
    })
    .unwrap();
    let mut amx_both = ComputeDemand::default_matrix(0, 8000.0); // 1.0 us
    amx_both.add_matrix(MatrixInstruction::default_mode(1), 8000.0); // 2.0 us
    let amx_launch = PhysicalCandidateSpec {
        id: "amx_two_atoms".to_string(),
        block_threads: 1,
        subgroup_width: 1,
        estimated_grid: [4, 1, 1], // 4 CTAs on 16-core CPU -> worker_efficiency = 4/16 = 0.25 -> setup_us = 1/0.25
        smem_bytes: 0,
        regs_per_thread: 1,
        union_tax_extra_regs: 0,
        compute: amx_both,
        link_us: 0.0,
        global_bytes: 0,
        l2_bytes: 0,
        repeated_read_bytes: 0,
        instruction_demand: Default::default(),
        workgroup_traffic: None,
        dynamic_barriers_per_cta: EventDemand::Exact(0),
        launch_count: 1,
    };
    let sel = evaluate_physical_candidates(&[amx_launch], &amx_physics).unwrap();
    // Full-device work: 1.0 (atom0) + 2.0 (atom1) + 1.0 (ONE setup, NOT 2.0!) = 4.0 us.
    assert!(
        (sel.cost.service_load.matrix_fp_us - 4.0).abs() < 1e-12,
        "AMX tile session setup must be counted ONCE across two AMX atoms, got {:?}",
        sel.cost.service_load
    );
    // At worker_efficiency = 4/16 = 0.25: 4.0 / 0.25 = 16.0 us (NOT 20.0 us!).
    assert!((sel.cost.compute_us - 16.0).abs() < 1e-12, "got {:?}", sel.cost);
}

#[test]
fn gpu_subwarp_q8_keeps_q8_dot_and_scalar_gap_without_rebilling_vector_fp32() {
    let spec = sm120_multi_atom_spec();
    let physics = calibrated_sm120_physics(&spec);

    // Emit a GPU subwarp Q8 projection candidate just like `contract_map.rs`:
    // `compute = ComputeDemand::zero()` while `instruction_demand` carries `dp4a` dot ops
    // AND `MissingServiceRates::SCALAR` for uncalibrated activation quantize/scale/pack + shuffles.
    let q8_instr = seismic_schedule::planner::InstructionDemand::gpu_subwarp_q8_projection(
        &spec, 1, 2, 4, 35,
    );
    assert!(q8_instr.unresolved.contains(MissingServiceRates::SCALAR));
    let mut cand = make_launch("contract_subwarp_q8_m2", ComputeDemand::zero(), 4096);
    cand.instruction_demand = q8_instr;

    let sel = evaluate_physical_candidates(&[cand], &physics).unwrap();
    // 1. NEVER rebills logical FLOPs onto VectorFp32!
    assert_eq!(sel.cost.service_load.vector_fp32_us, 0.0);
    // 2. Preserves calibrated dp4a packed-dot service in scalar_us!
    assert!(sel.cost.service_load.scalar_us > 0.0);
    // 3. NEVER erases MissingServiceRates::SCALAR and NEVER invents UNSUPPORTED!
    assert!(sel.cost.service_load.missing.contains(MissingServiceRates::SCALAR));
    assert!(!sel.cost.service_load.missing.contains(MissingServiceRates::UNSUPPORTED));
}

#[test]
fn vector_dominant_vs_matrix_dominant_preserves_optimistic_max_and_serialized_sensitivity() {
    let spec = sm120_multi_atom_spec();
    let physics = calibrated_sm120_physics(&spec);

    // Matrix-dominant: MatrixFp = 10.0 us (2e9 ops @ 200 TF/s), VectorFp32 = 2.0 us (1e8 ops @ 50 TF/s).
    let mut mat_dom = ComputeDemand::default_matrix(0, 2_000_000_000.0);
    mat_dom.add_vector_fp32(100_000_000.0);
    let (cost_m, load_m) = project_resource_services(
        &ResourceServiceDemand { compute: mat_dom, launch_count: 1, ..Default::default() },
        &physics,
    )
    .unwrap();
    assert!(load_m.missing.is_empty());
    assert!(load_m.varies, "multi-pipe compute must retain serialized sensitivity");
    assert!((load_m.matrix_fp_us - 10.0).abs() < 1e-12);
    assert!((load_m.vector_fp32_us - 2.0).abs() < 1e-12);
    assert!((cost_m.compute_us - 10.0).abs() < 1e-12);
    assert!((cost_m.total_us - 12.0).abs() < 1e-12); // max(10, 2) + 2 launch
    assert!((cost_m.serial_service_us - 14.0).abs() < 1e-12); // 10 + 2 + 2 launch

    // Vector-dominant: MatrixFp = 2.0 us (4e8 ops @ 200 TF/s), VectorFp32 = 10.0 us (5e8 ops @ 50 TF/s).
    let mut vec_dom = ComputeDemand::default_matrix(0, 400_000_000.0);
    vec_dom.add_vector_fp32(500_000_000.0);
    let (cost_v, load_v) = project_resource_services(
        &ResourceServiceDemand { compute: vec_dom, launch_count: 1, ..Default::default() },
        &physics,
    )
    .unwrap();
    assert!(load_v.missing.is_empty());
    assert!(load_v.varies);
    assert!((load_v.matrix_fp_us - 2.0).abs() < 1e-12);
    assert!((load_v.vector_fp32_us - 10.0).abs() < 1e-12);
    assert!((cost_v.compute_us - 10.0).abs() < 1e-12);
    assert!((cost_v.total_us - 12.0).abs() < 1e-12);
    assert!((cost_v.serial_service_us - 14.0).abs() < 1e-12);
}

#[test]
fn inclusive_and_differential_compute_mix_preserves_single_dispatch_in_every_order() {
    let spec = sm120_multi_atom_spec();
    let legal = spec.legal_matrix_atoms();
    let id_f16 = legal[0].id();
    let id_bf16 = legal[1].id();
    let profile = spec
        .calibrate_sampled_fixture(|svc| {
            Ok(match svc {
                // Atom 0 (F16) is inclusive (includes dispatch); Atom 1 (BF16) and VectorF32 are differential.
                PhysicalService::Matrix(id) if id == id_f16 => SampledRate::single(1.0)?.inclusive(),
                PhysicalService::Matrix(id) if id == id_bf16 => SampledRate::single(1.0)?,
                PhysicalService::VectorF32 => SampledRate::single(1.0)?,
                PhysicalService::Launch => SampledRate::single(3_000.0)?, // 3.0 us
                _ => SampledRate::single(1.0)?,
            })
        })
        .unwrap();

    // Case 1: Inclusive MatrixFp (8.0 us) + Differential VectorFp32 (2.0 us) + Launch (3.0 us).
    // Must NEVER lose `includes_dispatch` on MatrixFp regardless of combination order!
    // total_us = max(inclusive=8.0, launch=3.0 + diff=2.0) = 8.0 us (NOT 8.0 + 3.0 = 11.0!).
    let m_inc = ComputeDemand::default_matrix(0, 8_000.0);
    let v_diff = ComputeDemand::vector_fp32(2_000.0);
    let ab = m_inc.combine(&v_diff);
    let ba = v_diff.combine(&m_inc);
    assert_eq!(ab, ba);
    let (cost_ab, load_ab) = project_resource_services(
        &ResourceServiceDemand { compute: ab, launch_count: 1, ..Default::default() },
        &profile,
    )
    .unwrap();
    let (cost_ba, load_ba) = project_resource_services(
        &ResourceServiceDemand { compute: ba, launch_count: 1, ..Default::default() },
        &profile,
    )
    .unwrap();
    assert_eq!(cost_ab, cost_ba);
    assert_eq!(load_ab, load_ba);
    assert!(load_ab.missing.is_empty());
    assert!((cost_ab.total_us - 8.0).abs() < 1e-12, "got {cost_ab:?}");
    assert!((cost_ab.overlapped_launch_us - 3.0).abs() < 1e-12, "got {cost_ab:?}");

    // Case 2: With differential scalar conversion (1.0 us) added too:
    // Incremental path is Vector(2.0) + Scalar(1.0) = 3.0 us, plus Launch(3.0) = 6.0 us;
    // Inclusive Matrix(8.0) still covers launch -> total = max(8.0, 6.0) = 8.0 us!
    let mut arith = ArithmeticDemand::default();
    arith.set(CpuScalarOp::Bf16ToF32, EventDemand::Exact(1_000));
    let (cost_s, load_s) = project_resource_services(
        &ResourceServiceDemand {
            compute: m_inc.combine(&v_diff),
            arithmetic: arith,
            launch_count: 1,
            ..Default::default()
        },
        &profile,
    )
    .unwrap();
    assert!(load_s.missing.is_empty());
    assert!((cost_s.total_us - 8.0).abs() < 1e-12, "got {cost_s:?}");

    // Case 3: Same-bucket inclusive (Atom 0: 8.0 us) + differential (Atom 1: 2.0 us) on MatrixFp:
    // Same pipe ADDS service (8.0 + 2.0 = 10.0 us) with ONE dispatch (NOT 10.0 + 3.0 = 13.0!).
    let m_diff = ComputeDemand::default_matrix(1, 2_000.0);
    let same_ab = m_inc.combine(&m_diff);
    let same_ba = m_diff.combine(&m_inc);
    assert_eq!(same_ab, same_ba);
    let (cost_same, load_same) = project_resource_services(
        &ResourceServiceDemand { compute: same_ab, launch_count: 1, ..Default::default() },
        &profile,
    )
    .unwrap();
    assert!(load_same.missing.is_empty());
    assert!((load_same.matrix_fp_us - 10.0).abs() < 1e-12);
    assert!((cost_same.total_us - 10.0).abs() < 1e-12, "got {cost_same:?}");
}

#[test]
fn unpriced_residual_tail_always_sets_unsupported_and_fails_closed() {
    let spec = sm120_multi_atom_spec();
    let physics = calibrated_sm120_physics(&spec);

    let mut with_tail = ComputeDemand::default_matrix(0, 200_000_000.0);
    with_tail.add_vector_fp32(50_000_000.0);
    with_tail.add_unpriced_residual(1.0);

    let demand = ResourceServiceDemand {
        compute: with_tail,
        launch_count: 1,
        ..Default::default()
    };
    let (_, load) = project_resource_services(&demand, &physics).unwrap();
    assert!(
        load.missing.contains(MissingServiceRates::UNSUPPORTED),
        "unpriced_residual_ops > 0.0 must set Rate::UNSUPPORTED: {load:?}"
    );
    assert!(
        evaluate_resource_services(&demand, &physics).is_err(),
        "evaluate_resource_services must fail closed when unpriced_residual_ops > 0.0"
    );
}

#[test]
fn fused_matrix_plus_vector_epilogue_beats_split_two_launch_and_propagates_floor_and_prefix() {
    let spec = sm120_multi_atom_spec();
    let physics = calibrated_sm120_physics(&spec);
    let resources = default_resource_graph_for_device(&physics);

    // Contraction: 2e9 F16 MMA ops (10 us), 4 MiB weights + activations (~2.34 us).
    // Epilogue: 1e7 VectorFp32 ops (0.2 us), 8 MiB residual read + output write (~4.68 us).
    // Split 2-launch materializes 4 MiB intermediate buffer (write + read = 8 MiB -> ~4.68 us)
    // AND pays a second 2.0 us launch overhead.
    let mma_only = make_launch(
        "split_mma",
        ComputeDemand::default_matrix(0, 2_000_000_000.0),
        4 * 1024 * 1024 + 4 * 1024 * 1024,
    );
    let epi_only = make_launch(
        "split_epilogue",
        ComputeDemand::vector_fp32(10_000_000.0),
        4 * 1024 * 1024 + 8 * 1024 * 1024,
    );
    let split_dag = DagPlanCandidate {
        id: "split_2_launch".to_string(),
        nodes: vec![
            DagLaunchNode { id: "mma".into(), launch: mma_only, residency: None },
            DagLaunchNode { id: "epi".into(), launch: epi_only, residency: None },
        ],
        edges: vec![DagMaterializationEdge::ordering(0, 1)],
        exchanges: vec![],
    };

    let mut fused_compute = ComputeDemand::default_matrix(0, 2_000_000_000.0);
    fused_compute.add_vector_fp32(10_000_000.0);
    let fused_launch = make_launch(
        "fused_mma_epilogue",
        fused_compute,
        4 * 1024 * 1024 + 8 * 1024 * 1024,
    );
    let fused_dag = DagPlanCandidate {
        id: "fused_1_launch".to_string(),
        nodes: vec![DagLaunchNode { id: "fused".into(), launch: fused_launch.clone(), residency: None }],
        edges: vec![],
        exchanges: vec![],
    };

    let split_cost = evaluate_dag_plan_critical_path(&split_dag, &physics).unwrap();
    let fused_cost = evaluate_dag_plan_critical_path(&fused_dag, &physics).unwrap();

    assert!(
        fused_cost.service_load.missing.is_empty(),
        "fused MatrixAtom(0) + VectorFp32 must have ZERO missing rates (no UNSUPPORTED): {:?}",
        fused_cost.service_load.missing
    );
    assert!(fused_cost.service_load.matrix_fp_us > 0.0);
    assert!(fused_cost.service_load.vector_fp32_us > 0.0);
    let split_us = split_cost.predicted_us().unwrap();
    let fused_us = fused_cost.predicted_us().unwrap();
    assert!(
        fused_us < split_us,
        "fused MatrixAtom+VectorFp32 ({fused_us:.3} us) must beat split 2-launch ({split_us:.3} us)"
    );

    // Verify FormationBounds produces a sound non-zero lower bound <= fused_us.
    let bounds = FormationBounds::new(&physics, &resources, 1);
    let floor = bounds.node(&fused_dag.nodes[0]);
    assert!(floor.lower_us() > 0.0 && floor.lower_us() <= fused_us);

    // Verify PrefixServiceProfile retains BOTH matrix_fp_us and vector_fp32_us loads.
    let prefix = PrefixServiceProfile::from_dag(
        &[vec![]],
        &[fused_us],
        &[fused_cost.service_load],
        &[0],
    )
    .unwrap();
    assert_eq!(prefix.total_load().matrix_fp_us, fused_cost.service_load.matrix_fp_us);
    assert_eq!(prefix.total_load().vector_fp32_us, fused_cost.service_load.vector_fp32_us);

    // Verify shared-rate dominance refuses comparing two DIFFERENT unmeasured matrix atoms
    // while still proving order for the SAME unmeasured matrix atom.
    let p_a0_small = DagPlanCandidate {
        id: "a0_small".into(),
        nodes: vec![DagLaunchNode {
            id: "n".into(),
            launch: make_launch("a0s", ComputeDemand::proposed_matrix(0, 1e9), 0),
            residency: None,
        }],
        edges: vec![],
        exchanges: vec![],
    };
    let p_a0_big = DagPlanCandidate {
        id: "a0_big".into(),
        nodes: vec![DagLaunchNode {
            id: "n".into(),
            launch: make_launch("a0b", ComputeDemand::proposed_matrix(0, 2e9), 0),
            residency: None,
        }],
        edges: vec![],
        exchanges: vec![],
    };
    let p_a1_big = DagPlanCandidate {
        id: "a1_big".into(),
        nodes: vec![DagLaunchNode {
            id: "n".into(),
            launch: make_launch("a1b", ComputeDemand::proposed_matrix(1, 2e9), 0),
            residency: None,
        }],
        edges: vec![],
        exchanges: vec![],
    };
    let c0s = evaluate_dag_plan_critical_path(&p_a0_small, &physics).unwrap();
    let c0b = evaluate_dag_plan_critical_path(&p_a0_big, &physics).unwrap();
    let c1b = evaluate_dag_plan_critical_path(&p_a1_big, &physics).unwrap();
    assert!(c0s.order_for_shared_rates(&c0b).is_some());
    assert!(
        c0s.order_for_shared_rates(&c1b).is_none(),
        "different unmeasured matrix atoms must not claim a shared unknown rate"
    );
}

#[test]
fn offline_sm120_dense_output_fused_mma_epilogue_has_zero_unsupported_service() {
    let spec = sm120_multi_atom_spec();
    let physics = calibrated_sm120_physics(&spec);
    let parsed = parse_module(FEED_FORWARD_SRC).expect("parse feed_forward.seismic");
    let checked = check_module(FEED_FORWARD_SRC, &parsed).expect("check feed_forward.seismic");

    // Reproduce the exact RTX 5090 `dense_output` scenarios (bf16, f16, q4_0, q8g32s)
    // across decode M=1 and prefill M=64 without calling `Devices::discover`.
    for (a_repr, dw_repr, rows) in [
        ("f16", "q8g32s", 1u32),
        ("f16", "gguf_q4_0", 1u32),
        ("f16", "f16", 64u32),
        ("bf16", "bf16", 64u32),
    ] {
        let mut bindings = StagedBindings::default();
        bindings.reprs.insert("A".into(), representation(a_repr).unwrap());
        bindings.reprs.insert("DW".into(), representation(dw_repr).unwrap());
        bindings.optional_ports.insert("inject".into(), false);
        bindings.optional_ports.insert("down_scale".into(), false);
        bindings.optional_ports.insert("down_bound".into(), false);
        bindings.known_dims.insert("M".into(), rows);
        bindings.known_dims.insert("O".into(), rows);
        bindings.known_dims.insert("H".into(), 2560);
        bindings.known_dims.insert("F".into(), 4096);
        bindings.known_dims.insert("SN".into(), 1);
        bindings.known_dims.insert("IN".into(), 0);
        bindings.known_dims.insert("DOWN_RUNS".into(), 0);

        let precision = PrecisionContract::default_fidelity_margin();
        let mono = monomorphize_entry(&checked, "dense_output", bindings.clone(), precision.clone())
            .expect("monomorphize dense_output");
        let lifted = lift_monomorphized_entry(&mono).expect("lift dense_output");

        let ports: Vec<EntryPortBinding> = lifted
            .program
            .views
            .iter()
            .filter_map(|view| match view {
                ViewDecl::Physical { id, role, .. } if *role != TensorRole::Scratch => {
                    let name = format!("arg_{}", id.0);
                    Some(EntryPortBinding {
                        local_tensor: *id,
                        port_name: name.clone(),
                        target: RegionPortTarget::External {
                            name,
                            is_mut: *role != TensorRole::Input,
                        },
                    })
                }
                _ => None,
            })
            .collect();

        let mut program = lifted.program;
        program.precision = program.precision.intersect(&precision);
        let input = RegionEntryInput {
            entry_name: "dense_output".to_owned(),
            bindings_signature: format!("{a_repr}_{dw_repr}_m{rows}"),
            program,
            port_bindings: ports,
            parallel_domain: ParallelDomainSummary::default(),
            resource_estimate: EntryResourceEstimate::default(),
        };

        let is_prefill = rows > 1;
        let regime = if is_prefill {
            RegionDispatchRegime::Prefill { batch_m: rows }
        } else {
            RegionDispatchRegime::Decode { batch_m: 1 }
        };
        let composed = compose_region_for_device_spec(&[input], regime, &spec)
            .expect("compose dense_output region");
        let options = ScheduleProgramOptions::for_device(&spec)
            .with_precision(composed.program.precision.clone())
            .with_row_range(1..u64::from(rows) + 1);
        let pg = build_plan_graph_from_composed_for_device_spec(
            &composed,
            &spec,
            Some(rows),
            Some(&options),
            None,
            None,
        )
        .expect("build PlanGraph for dense_output");

        let proposals = propose_plan_graph_alternatives_for_device_spec(
            &pg,
            &composed.program,
            is_prefill,
            &spec,
            options.admit_quantized_act_i8,
            None,
        )
        .expect("propose dense_output alternatives");
        assert!(
            !proposals.alternatives.is_empty(),
            "dense_output ({a_repr}/{dw_repr} M={rows}) must propose feasible alternatives"
        );

        let mut saw_fused_mma_plus_vector = false;
        for ra in &proposals.alternatives {
            let winning = ra.clone().into_execution(0, vec![0]);
            for (launch_idx, unit) in ra.launch_units.iter().enumerate() {
                let ps = &unit.launch_payload.physical_spec;
                assert_eq!(
                    ps.compute.unpriced_residual_ops(),
                    0.0,
                    "dense_output ({a_repr}/{dw_repr} M={rows}) candidate '{}' must NOT collapse to unpriced residual: {:?}",
                    ps.id,
                    ps.compute
                );
                // If this unit is a ContractTensorCoreMma with fused vector epilogue work,
                // verify `resolve_matrix_service` realizes it with ZERO `Rate::UNSUPPORTED`!
                if let TypedOpExecutionPayload::ContractMap(
                    ContractMapPayload::ContractTensorCoreMma { realization, .. },
                ) = &unit.payload
                {
                    if ps.compute.uses_matrix_unit() && ps.compute.vector_fp32_ops() > 0.0 {
                        saw_fused_mma_plus_vector = true;
                        let mut resolved = ResolvedLaunchPayload::from_winning_region(
                            &winning,
                            launch_idx,
                            DispatchGrid::Direct(realization.symbolic_grid.clone()),
                        )
                        .expect("resolve MMA launch")
                        .with_tile_pipeline(realization.tile_pipeline.clone());
                        resolved.resolve_matrix_service(&spec);
                        let realized_spec = &resolved.launch_payload.physical_spec;
                        assert_eq!(realized_spec.compute.unpriced_residual_ops(), 0.0);
                        assert!(realized_spec.compute.uses_matrix_unit());
                        assert!(realized_spec.compute.vector_fp32_ops() > 0.0);
                        let sel = evaluate_physical_candidates(
                            std::slice::from_ref(realized_spec),
                            &physics,
                        )
                        .expect("realized fused MMA+epilogue must evaluate cleanly");
                        assert!(
                            !sel.cost.service_load.missing.contains(MissingServiceRates::UNSUPPORTED),
                            "dense_output ({a_repr}/{dw_repr} M={rows}) fused MMA+epilogue '{}' must have ZERO UNSUPPORTED: {:?}",
                            realized_spec.id,
                            sel.cost.service_load.missing
                        );
                        assert!(
                            !sel.cost.service_load.missing.contains(MissingServiceRates::MATRIX_IDENTITY),
                            "resolved fused MMA+epilogue must clear MATRIX_IDENTITY: {:?}",
                            sel.cost.service_load.missing
                        );
                        assert!(sel.cost.service_load.matrix_fp_us > 0.0);
                        assert!(sel.cost.service_load.vector_fp32_us > 0.0);
                    }
                }
            }
        }
        assert!(
            saw_fused_mma_plus_vector,
            "expected at least one fused MatrixAtom + VectorFp32 epilogue candidate for dense_output ({a_repr}/{dw_repr} M={rows})"
        );

        // Also run full `search_optimal_partition_plan` on the single-region node with realized
        // matrix services and verify the winning plan has ZERO `Rate::UNSUPPORTED`!
        let realized_proposals: Vec<_> = proposals
            .alternatives
            .into_iter()
            .map(|mut ra| {
                let winning = ra.clone().into_execution(0, vec![0]);
                for (launch_idx, unit) in ra.launch_units.iter_mut().enumerate() {
                    if let TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::ContractTensorCoreMma { realization, .. },
                    ) = &unit.payload
                    {
                        let mut resolved = ResolvedLaunchPayload::from_winning_region(
                            &winning,
                            launch_idx,
                            DispatchGrid::Direct(realization.symbolic_grid.clone()),
                        )
                        .expect("resolve MMA launch")
                        .with_tile_pipeline(realization.tile_pipeline.clone());
                        resolved.resolve_matrix_service(&spec);
                        unit.launch_payload.physical_spec.compute =
                            resolved.launch_payload.physical_spec.compute;
                    }
                }
                ra
            })
            .collect();
        let node = StepOperatorNode {
            node_idx: 0,
            entry_name: "dense_output".into(),
            bindings_signature: format!("{a_repr}_{dw_repr}_m{rows}"),
            regime,
            parallel_domain: ParallelDomainSummary::default(),
            barrier_flags: Default::default(),
            resource_estimate: EntryResourceEstimate::default(),
            shared_input_key: None,
            inputs: vec![],
            outputs: vec![],
        };
        let search = search_optimal_partition_plan(
            &[node],
            &physics,
            &GlobalSearchConfig {
                request: Some((&options, &BTreeMap::new())),
                ..Default::default()
            },
            |_| realized_proposals.clone(),
        )
        .expect("partition search for SM120 dense_output must succeed");
        assert!(
            !search
                .winning_cost
                .service_load
                .missing
                .contains(MissingServiceRates::UNSUPPORTED),
            "SM120 dense_output ({a_repr}/{dw_repr} M={rows}) winner must have ZERO UNSUPPORTED: {:?}",
            search.winning_cost.service_load.missing
        );
    }
}

#[test]
fn resolve_matrix_service_preserves_dual_pipelines_and_isolates_multi_launch_sites() {
    use seismic_loop_ir::compute::to_loop_ir::{
        FlashAttentionQSource, LoweredFlashAttentionTiledMeta,
    };
    use seismic_loop_ir::compute::{EntryInstanceId, SoftmaxHomomorphism, SourceOrigin};
    use seismic_loop_ir::{AxisId, StmtId, SymExpr, TensorId, ValId, WorkDomainId};
    use seismic_schedule::planner::CandidateEligibility;
    use seismic_schedule::planning::providers::{
        ExecutableAlternative, ExecutionPhaseSpec, LaunchPayloadSpec, RegionCompositePayload,
    };
    use seismic_schedule::scratch::LaunchLocalSmemLayout;
    use seismic_schedule::{
        CtaSwizzlePolicy, EpilogueFusionPolicy, FlashAttentionMmaPlan, FlashAttentionMmaTileLayout,
        FlashAttentionProduct, InlineDequantStage, TileAsyncLoadKind, TilePipelineSpec,
        WarpRoleSplit,
    };

    let spec = sm120_multi_atom_spec();
    let atom0 = spec.capabilities().matrix_atoms[0].clone(); // F16
    let atom1 = spec.capabilities().matrix_atoms[1].clone(); // BF16

    let make_tile_pipeline = |mma: MatrixAtomSpec| TilePipelineSpec {
        mma,
        tile_m: 64,
        tile_n: 64,
        tile_k: 32,
        k_substeps: 2,
        stage_count: 2,
        register_buffered_copy: false,
        a_load: TileAsyncLoadKind::CpAsync16 {
            stage_bytes: 4096,
            scale_stage_bytes: 0,
            scale_async: false,
        },
        b_load: TileAsyncLoadKind::CpAsync16 {
            stage_bytes: 4096,
            scale_stage_bytes: 0,
            scale_async: false,
        },
        a_dequant: InlineDequantStage::None,
        b_dequant: InlineDequantStage::None,
        warp_split: WarpRoleSplit::Uniform {
            warps_m: 2,
            warps_n: 2,
        },
        cta_swizzle: CtaSwizzlePolicy::None,
        smem_layout: LaunchLocalSmemLayout::default(),
        a_swizzle: None,
        b_swizzle: None,
        epilogue: EpilogueFusionPolicy::DirectStoreMasked,
        cpu_reg_tile: None,
    };

    let make_fa_plan = |mma: MatrixAtomSpec| {
        let layout = FlashAttentionMmaTileLayout::try_new(
            &mma,
            32,
            128,
            32,
            32,
            1,
            false,
            64,
            64,
            spec.limits().max_smem_bytes_per_cta,
        )
        .expect("valid FA2 layout");
        let meta = LoweredFlashAttentionTiledMeta {
            source_origin: SourceOrigin {
                entry_instance: EntryInstanceId(0),
                stmt_id: StmtId(0),
            },
            reduce_domain: WorkDomainId(0),
            q_blk_axis: AxisId(0),
            kv_axis: AxisId(1),
            q_off_axis: AxisId(3),
            row_axis: AxisId(4),
            g_axis: Some(AxisId(2)),
            m_extent: SymExpr::Const(64),
            kv_extent: SymExpr::Const(64),
            g_extent: SymExpr::Const(1),
            w_extent: SymExpr::Const(64),
            q_tile: layout.q_tile,
            kv_tile: layout.kv_tile,
            homomorphism: SoftmaxHomomorphism::Exp,
            m_tile: TensorId(10),
            l_tile: TensorId(11),
            acc_tid: TensorId(12),
            q_source: FlashAttentionQSource::PromotedScratch(TensorId(0)),
            k_vec_tid: TensorId(1),
            v_vec_tid: TensorId(2),
            outer_par_for_sid: StmtId(0),
            prologue_for_sid: StmtId(1),
            kv_blk_for_sid: StmtId(2),
            epilogue_for_sid: StmtId(3),
            kv_lookup_and_decode_stmts: Vec::new(),
            total_len_val: ValId(0),
            kv_ord_val: ValId(1),
            kv_elem_val: ValId(2),
            kv_tag_val: None,
            row: ValId(3),
            row_ord_val: None,
            dot_stmt_id: StmtId(4),
            dot_val: ValId(4),
            score_body_stmts: Vec::new(),
            score_val: ValId(5),
            span_cursor_tid: None,
            chained: None,
        };
        FlashAttentionMmaPlan::from_committed_layout(
            FlashAttentionProduct::Matrix(mma),
            32,
            layout,
            meta,
            spec.limits().max_smem_bytes_per_cta,
        )
        .expect("valid FA2 plan")
    };
    let composite_payload = || {
        TypedOpExecutionPayload::RegionComposite(RegionCompositePayload {
            node_indices: vec![0],
            is_horizontal_sibling: false,
            equal_col_extent: false,
        })
    };

    // 1. Dual realized pipelines in ONE launch: tile_pipeline (atom 0) + flash_attention_mma (atom 1).
    let mut dual_compute = ComputeDemand::proposed_matrix(0, 1e9);
    dual_compute.add_matrix(MatrixInstruction::proposed(1), 2e9);
    dual_compute.add_vector_fp32(5e8);
    let mut dual_spec = make_launch("dual_mma", dual_compute, 0);
    dual_spec.smem_bytes = 32 * 1024;
    let dual_alt = ExecutableAlternative {
        payload: composite_payload(),
        diagnostic_label: "dual_mma",
        phases: vec![ExecutionPhaseSpec {
            phase_index: 0,
            launch_index: 0,
            diagnostic_label: "fused",
            launch_spec: Some(dual_spec.clone()),
        }],
        selected_planes: Vec::new(),
        local_temps: Vec::new(),
        eligibility: CandidateEligibility::generic(),
        proof_obligations: Vec::new(),
        bind_requirements: Vec::new(),
        physical_spec: dual_spec.clone(),
    };
    let lp = dual_alt.launch_payloads().into_iter().next().unwrap();
    let mut dual_local_layout = LaunchLocalSmemLayout::default();
    dual_local_layout.total_smem_bytes = 32 * 1024;
    let mut resolved_dual = ResolvedLaunchPayload::from_owned(
        dual_alt,
        lp,
        dual_local_layout,
        Vec::new(),
        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
    )
    .with_tile_pipeline(make_tile_pipeline(atom0.clone()))
    .with_flash_attention_mma(make_fa_plan(atom1.clone()))
    .expect("attach FA2 plan");
    resolved_dual.resolve_matrix_service(&spec);
    let resolved_compute = &resolved_dual.launch_payload.physical_spec.compute;
    assert_eq!(resolved_compute.unpriced_residual_ops(), 0.0);
    assert_eq!(resolved_compute.vector_fp32_ops(), 5e8);
    assert_eq!(
        resolved_compute.matrix_atoms(),
        &[
            (MatrixInstruction::default_mode(0), 1e9),
            (MatrixInstruction::default_mode(1), 2e9),
        ],
        "dual realized pipelines must BOTH resolve to Default without demoting to unpriced residual"
    );

    // 2. Unauthorized atom 2 in the same dual-pipeline launch MUST still demote to unpriced residual.
    let mut extra_compute = ComputeDemand::proposed_matrix(0, 1e9);
    extra_compute.add_matrix(MatrixInstruction::proposed(2), 3e9);
    let mut extra_resolved = resolved_dual.clone();
    extra_resolved.launch_payload.physical_spec.compute = extra_compute;
    extra_resolved.resolve_matrix_service(&spec);
    assert_eq!(
        extra_resolved.launch_payload.physical_spec.compute.matrix_atoms(),
        &[(MatrixInstruction::default_mode(0), 1e9)]
    );
    assert_eq!(
        extra_resolved.launch_payload.physical_spec.compute.unpriced_residual_ops(),
        3e9
    );

    // 3. Multi-launch per-kernel site isolation:
    //    Launch 0 demands atom 0, Launch 1 demands atom 1, summary holds atom 0 + atom 1.
    //    Resolving launch 0 must ONLY resolve launch 0 (leaving launch 1 untouched), and vice versa.
    let spec_l0 = make_launch("launch_0", ComputeDemand::proposed_matrix(0, 1e9), 0);
    let spec_l1 = make_launch("launch_1", ComputeDemand::proposed_matrix(1, 2e9), 0);
    let mut summary_compute = ComputeDemand::proposed_matrix(0, 1e9);
    summary_compute.add_matrix(MatrixInstruction::proposed(1), 2e9);
    let summary_spec = make_launch("multi_summary", summary_compute, 0);
    let multi_alt = ExecutableAlternative {
        payload: composite_payload(),
        diagnostic_label: "multi_launch",
        phases: vec![
            ExecutionPhaseSpec {
                phase_index: 0,
                launch_index: 0,
                diagnostic_label: "phase0",
                launch_spec: Some(spec_l0.clone()),
            },
            ExecutionPhaseSpec {
                phase_index: 1,
                launch_index: 1,
                diagnostic_label: "phase1",
                launch_spec: Some(spec_l1.clone()),
            },
        ],
        selected_planes: Vec::new(),
        local_temps: Vec::new(),
        eligibility: CandidateEligibility::generic(),
        proof_obligations: Vec::new(),
        bind_requirements: Vec::new(),
        physical_spec: summary_spec,
    };
    let payloads: Vec<LaunchPayloadSpec> = multi_alt.launch_payloads();
    assert_eq!(payloads.len(), 2);

    let mut res_l0 = ResolvedLaunchPayload::from_owned(
        multi_alt.clone(),
        payloads[0].clone(),
        LaunchLocalSmemLayout::default(),
        Vec::new(),
        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
    )
    .with_tile_pipeline(make_tile_pipeline(atom0.clone()));
    res_l0.resolve_matrix_service(&spec);
    assert_eq!(
        res_l0.launch_payload.physical_spec.compute.matrix_atoms(),
        &[(MatrixInstruction::default_mode(0), 1e9)]
    );
    assert_eq!(
        res_l0.alternative.phases[1]
            .launch_spec
            .as_ref()
            .unwrap()
            .compute
            .matrix_atoms(),
        &[(MatrixInstruction::proposed(1), 2e9)],
        "resolving launch 0 must never mutate launch 1's expected matrix site set"
    );

    let mut res_l1 = ResolvedLaunchPayload::from_owned(
        multi_alt,
        payloads[1].clone(),
        LaunchLocalSmemLayout::default(),
        Vec::new(),
        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
    )
    .with_tile_pipeline(make_tile_pipeline(atom1));
    res_l1.resolve_matrix_service(&spec);
    assert_eq!(
        res_l1.launch_payload.physical_spec.compute.matrix_atoms(),
        &[(MatrixInstruction::default_mode(1), 2e9)]
    );
    assert_eq!(
        res_l1.alternative.phases[0]
            .launch_spec
            .as_ref()
            .unwrap()
            .compute
            .matrix_atoms(),
        &[(MatrixInstruction::proposed(0), 1e9)],
        "resolving launch 1 must never mutate launch 0's expected matrix site set"
    );
}
