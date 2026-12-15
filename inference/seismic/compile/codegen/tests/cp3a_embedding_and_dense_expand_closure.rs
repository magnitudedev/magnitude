use std::collections::BTreeMap;

use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::ptx::{PtxArch, PtxEmitter};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{ConstValue, StagedBindings};
use seismic_lang::registry::{dense, representation};
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AxisId, Block, ControlScopeId, LoopProgram, PureExpr, RegionValue, Stmt,
    StmtId, SymExpr, TensorDecl, TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind,
    WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::{
    DeviceCapabilities, DevicePhysics, DeviceSpec, DialectVersionFloor, ExecutableOperandRecipe,
    HardExecutionLimits, HostNode, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
    MatrixLayoutTransparency, MatrixScaleSupport, MemoryBackingKind, MemoryLevelRole,
    MemoryLevelSpec, OnChipHierarchySpec, OperandFormat, OperandView, PhysicalIdentity,
    PhysicalService, ReportedResidency, ResidencyLimits, StorageCapabilities, SubgroupContract,
    SubgroupOps,
};
use seismic_runtime::execution::compile::compile_for_device_with_regime;
use seismic_runtime::execution::step_graph::builder::{plan_region_entries, RegionEntrySourceSpec};
use seismic_runtime::execution::RowRegime;
use seismic_schedule::planner::EventDemand;
use seismic_schedule::planning::providers::ProductionProviderId;
use seismic_schedule::{
    AccessMode, ContractionMap, CtaSwizzlePolicy, DispatchGrid, EpilogueFusionPolicy,
    ExecutionMapping, InlineDequantStage, KernelSyncProtocol, LaunchLocalSmemLayout,
    LogicalParticipantMap, PlanBuilder, PlanOptimality, ResourceBudget, ResultEdge, ScheduledGraph,
    ScheduledNode, ScheduledNodeKind, StepNode, TileAsyncLoadKind, TilePipelineSpec,
    ValueResidency, WarpRoleSplit,
};

const TARGET_SRC: &str =
    include_str!("../../../../engine/kernels/computations/target.seismic");
const FEED_FORWARD_SRC: &str =
    include_str!("../../../../engine/kernels/computations/feed_forward.seismic");
const DENSE_SRC: &str =
    include_str!("../../../../engine/kernels/computations/dense.seismic");

fn atom(
    m: u32,
    n: u32,
    k: u32,
    a: MatrixElem,
    b: MatrixElem,
    acc: MatrixElem,
    layout: MatrixLayoutTransparency,
) -> MatrixAtomSpec {
    MatrixAtomSpec {
        m,
        n,
        k,
        a,
        b,
        acc,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    }
}

fn gpu_storage() -> StorageCapabilities {
    StorageCapabilities {
        storage_buffer_16bit: true,
        storage_buffer_8bit: true,
        push_constant_16bit: true,
        workgroup_16bit: true,
        workgroup_explicit_layout_16bit: true,
        workgroup_8bit: true,
        buffer_device_address: true,
        descriptor_only_fallback: false,
        max_storage_buffer_range: u64::MAX,
        min_storage_buffer_offset_alignment: 16,
        native_shared_load_width_bytes: 16,
        device_coherent_memory: true,
        shader_int8: true,
        shader_int16: true,
        shader_float16: true,
        shader_int64: true,
        buffer_int64_atomics: true,
        workgroup_int64_atomics: true,
        shader_fma_float16: true,
        shader_fma_float32: true,
        shader_fma_float64: true,
    }
}

fn cuda_physics(sm_arch: u16) -> DevicePhysics {
    let matrix_atoms = vec![
        atom(
            16,
            8,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixLayoutTransparency::ExplicitLaneMap,
        ),
        atom(
            16,
            8,
            16,
            MatrixElem::BF16,
            MatrixElem::BF16,
            MatrixElem::F32,
            MatrixLayoutTransparency::ExplicitLaneMap,
        ),
        atom(
            16,
            8,
            32,
            MatrixElem::S8,
            MatrixElem::S8,
            MatrixElem::S32,
            MatrixLayoutTransparency::ExplicitLaneMap,
        ),
    ];
    let spec = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([sm_arch as u8; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms,
            packed_dots: Vec::new(),
            storage: gpu_storage(),
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: ResidencyLimits::Reported(ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 48,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: 98_304,
            max_static_smem_bytes_per_cta: 49_152,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [i32::MAX as u32, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CudaPtx {
            sm_arch,
            ptx_major: 8,
            ptx_minor: if sm_arch >= 120 { 7 } else { 0 },
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: MemoryLevelRole::Workgroup,
                    level_name: "smem".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(98_304),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(64 * 1024 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(24 * 1024 * 1024 * 1024),
                    shared_pool_id: None,
                },
            ],
            shared_pools: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..80).collect(),
        },
    )
    .unwrap();
    DevicePhysics::test_fixture(&spec, |service| match service {
        PhysicalService::DramRead => Ok(900.0),
        PhysicalService::L2Read => Ok(3000.0),
        PhysicalService::LoadStore => Ok(1200.0),
        PhysicalService::WorkgroupMemory => Ok(12000.0),
        PhysicalService::WorkgroupBarrier => Ok(50.0),
        PhysicalService::SubgroupBarrier => Ok(10.0),
        PhysicalService::Launch => Ok(3000.0),
        PhysicalService::VectorF32 => Ok(35_000.0),
        PhysicalService::Matrix(_) => Ok(280_000.0),
        _ => Ok(2.0),
    })
    .unwrap()
}

fn metal_physics(gpu_family: u32, nax: bool) -> DevicePhysics {
    let mut matrix_atoms = vec![
        atom(
            8,
            8,
            8,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixLayoutTransparency::ExplicitLaneMap,
        ),
        atom(
            8,
            8,
            8,
            MatrixElem::BF16,
            MatrixElem::BF16,
            MatrixElem::F32,
            MatrixLayoutTransparency::ExplicitLaneMap,
        ),
        atom(
            8,
            8,
            8,
            MatrixElem::F32,
            MatrixElem::F32,
            MatrixElem::F32,
            MatrixLayoutTransparency::ExplicitLaneMap,
        ),
    ];
    if nax {
        matrix_atoms.push(atom(
            32,
            32,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixLayoutTransparency::OpaqueCooperative,
        ));
        matrix_atoms.push(atom(
            32,
            32,
            16,
            MatrixElem::BF16,
            MatrixElem::BF16,
            MatrixElem::F32,
            MatrixLayoutTransparency::OpaqueCooperative,
        ));
    }
    let spec = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([gpu_family as u8; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms,
            packed_dots: Vec::new(),
            storage: gpu_storage(),
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: ResidencyLimits::CompilerManaged,
            max_smem_bytes_per_cta: 32 * 1024,
            max_static_smem_bytes_per_cta: 32 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [u32::MAX, u32::MAX, u32::MAX],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::MetalMsl {
            gpu_family,
            msl_major: if nax { 4 } else { 3 },
            msl_minor: if nax { 0 } else { 2 },
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: MemoryLevelRole::Workgroup,
                    level_name: "tg_sram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(32 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: MemoryLevelRole::L2,
                    level_name: "slc".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(32 * 1024 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: MemoryLevelRole::Dram,
                    level_name: "unified".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(64 * 1024 * 1024 * 1024),
                    shared_pool_id: None,
                },
            ],
            shared_pools: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..40).collect(),
        },
    )
    .unwrap();
    DevicePhysics::test_fixture(&spec, |service| match service {
        PhysicalService::DramRead => Ok(500.0),
        PhysicalService::L2Read => Ok(1500.0),
        PhysicalService::LoadStore => Ok(800.0),
        PhysicalService::WorkgroupMemory => Ok(6000.0),
        PhysicalService::WorkgroupBarrier => Ok(50.0),
        PhysicalService::SubgroupBarrier => Ok(10.0),
        PhysicalService::Launch => Ok(2000.0),
        PhysicalService::VectorF32 => Ok(15_000.0),
        PhysicalService::Matrix(_) => Ok(if nax { 120_000.0 } else { 30_000.0 }),
        _ => Ok(2.0),
    })
    .unwrap()
}

fn embedding_bindings(
    m: u32,
    normalize: bool,
    has_directory: bool,
    present_tokens: Option<u64>,
) -> StagedBindings {
    let mut bindings = StagedBindings::default();
    bindings
        .consts
        .insert("NORMALIZE".into(), ConstValue::Bool(normalize));
    bindings
        .optional_ports
        .insert("directory".into(), has_directory);
    bindings.reprs.insert("A".into(), dense(DType::BF16));
    bindings.reprs.insert("EW".into(), dense(DType::BF16));
    bindings.known_dims.extend(
        [
            ("M", m),
            ("V", 1024),
            ("D", 2048),
            ("X", 1024),
            ("R", 1024),
            ("F", 1),
        ]
        .map(|(k, v)| (k.to_owned(), v)),
    );
    if let Some(present) = present_tokens {
        bindings.present_indices.insert("tokens".into(), present);
    }
    bindings
}

/// CP3a Blocker #2: Single-owner CTA barrier accounting for `embedding_rows`
/// across CUDA (`sm_120`, `sm_86`) and Metal (`Apple9`, `Apple10 NAX`).
#[test]
fn cp3a_blocker2_embedding_rows_cta_barrier_accounting_cuda_and_metal() {
    let devices = [
        ("cuda_sm120", cuda_physics(120), false),
        ("cuda_sm86", cuda_physics(86), false),
        ("metal_apple9", metal_physics(9, false), true),
        ("metal_apple10_nax", metal_physics(10, true), true),
    ];

    for (dev_name, dev, is_metal) in &devices {
        // 1. NORMALIZE = false, directory = None:
        //    Cover unobserved, empty (0), mixed (1 of 2, e.g. [0, -1]), and all-hit (2 of 2).
        for (case_label, m, regime, present) in [
            ("decode_unobserved", 1u32, RowRegime::Decode, None),
            ("verify_empty", 2, RowRegime::Verify, Some(0)),
            ("verify_mixed", 2, RowRegime::Verify, Some(1)),
            ("verify_all_hit", 2, RowRegime::Verify, Some(2)),
        ] {
            let bindings = embedding_bindings(m, false, false, present);
            let planned = plan_region_entries(
                &[RegionEntrySourceSpec {
                    source: TARGET_SRC,
                    entry_name: "embedding_rows".into(),
                    bindings: bindings.clone(),
                    precision: PrecisionContract::default_fidelity_margin(),
                    port_wires: Vec::new(),
                    barrier_flags: Default::default(),
                    shared_input_key: None,
                    parallel_domain: Default::default(),
                    resource_estimate: Default::default(),
                }],
                regime,
                m,
                dev,
                &PrecisionContract::default_fidelity_margin(),
                &BTreeMap::new(),
                None,
            )
            .unwrap_or_else(|e| panic!("{dev_name} {case_label}: plan failed: {e:?}"));

            let exec = planned.winning_execution(0);
            assert_eq!(
                exec.launch_units.len(),
                1,
                "{dev_name} {case_label}: expected single embedding_rows launch"
            );
            let spec = &exec.launch_units[0].launch_payload.physical_spec;
            let scheduled_barriers = spec.dynamic_barriers_per_cta;
            let scheduled_sg_barriers = spec.instruction_demand.subgroup_barriers;
            assert_eq!(
                scheduled_barriers,
                EventDemand::Exact(0),
                "{dev_name} {case_label}: NORMALIZE=false has zero cross-lane barriers, got {scheduled_barriers:?}"
            );

            let compiled = compile_for_device_with_regime(
                TARGET_SRC,
                "embedding_rows",
                &bindings,
                PrecisionContract::default_fidelity_margin(),
                dev.spec(),
                regime,
            )
            .unwrap_or_else(|e| panic!("{dev_name} {case_label}: compile failed: {e}"));
            assert_eq!(compiled.lowered_kernels().len(), 1);
            let sites = compiled.lowered_kernels()[0]
                .barrier_sites
                .expect("generated kernel must report static BarrierSites");
            assert_eq!(
                sites.workgroup, 0,
                "{dev_name} {case_label}: NORMALIZE=false must emit 0 workgroup barriers, got {sites:?}"
            );
            assert_eq!(
                sites.workgroup_demand(scheduled_barriers),
                EventDemand::Inapplicable,
                "{dev_name} {case_label}: BarrierSites::reconcile must succeed with zero BARRIER_COUNT gap"
            );
            assert_ne!(
                sites.subgroup_demand(scheduled_sg_barriers),
                EventDemand::Unresolved,
                "{dev_name} {case_label}: BarrierSites {sites:?} disagreed with subgroup_barriers {scheduled_sg_barriers:?}"
            );

            // On Metal (CompilerManaged residency), authorization succeeds directly without a GPU loader.
            if *is_metal {
                planned
                    .decision
                    .authorize(&planned.winning_dag.id)
                    .unwrap_or_else(|e| panic!("{dev_name} {case_label}: authorize failed: {e}"));
            }
        }

        // 2. NORMALIZE = false, directory = Some(...):
        //    Multi-node `map` launch must report Exact(0) matching sites.workgroup == 0.
        {
            let bindings = embedding_bindings(2, false, true, Some(1));
            let planned = plan_region_entries(
                &[RegionEntrySourceSpec {
                    source: TARGET_SRC,
                    entry_name: "embedding_rows".into(),
                    bindings: bindings.clone(),
                    precision: PrecisionContract::default_fidelity_margin(),
                    port_wires: Vec::new(),
                    barrier_flags: Default::default(),
                    shared_input_key: None,
                    parallel_domain: Default::default(),
                    resource_estimate: Default::default(),
                }],
                RowRegime::Verify,
                2,
                dev,
                &PrecisionContract::default_fidelity_margin(),
                &BTreeMap::new(),
                None,
            )
            .unwrap_or_else(|e| panic!("{dev_name} norm=false dir=true: plan failed: {e:?}"));
            let compiled = compile_for_device_with_regime(
                TARGET_SRC,
                "embedding_rows",
                &bindings,
                PrecisionContract::default_fidelity_margin(),
                dev.spec(),
                RowRegime::Verify,
            )
            .unwrap_or_else(|e| panic!("{dev_name} norm=false dir=true: compile failed: {e}"));
            let exec = planned.winning_execution(0);
            assert_eq!(exec.launch_units.len(), compiled.lowered_kernels().len());
            for (li, (unit, kernel)) in exec
                .launch_units
                .iter()
                .zip(compiled.lowered_kernels().iter())
                .enumerate()
            {
                let sites = kernel.barrier_sites.expect("generated kernel BarrierSites");
                let spec = &unit.launch_payload.physical_spec;
                let demand = spec.dynamic_barriers_per_cta;
                let sg_demand = spec.instruction_demand.subgroup_barriers;
                assert_ne!(
                    sites.workgroup_demand(demand),
                    EventDemand::Unresolved,
                    "{dev_name} norm=false dir=true launch[{li}]: BarrierSites {sites:?} disagreed with {demand:?}"
                );
                assert_ne!(
                    sites.subgroup_demand(sg_demand),
                    EventDemand::Unresolved,
                    "{dev_name} norm=false dir=true launch[{li}]: BarrierSites {sites:?} disagreed with subgroup {sg_demand:?}"
                );
            }
        }

        // 3. NORMALIZE = true, directory = None:
        //    Guarded `reduce(Sum)` inside `if let Some(t) = slot` genuinely emits CTA barriers.
        //    - Unobserved / mixed ([0, -1]) MUST remain `EventDemand::Conditional(k)` (k > 0),
        //      never silently zeroing or assuming all-present.
        //    - All-hit (present == M) proves `EventDemand::Exact(k)` (k > 0) and reconciles cleanly.
        for (case_label, present, expect_exact) in [
            ("norm_true_unobserved", None, false),
            ("norm_true_mixed", Some(1), false),
            ("norm_true_all_hit", Some(2), true),
        ] {
            let bindings = embedding_bindings(2, true, false, present);
            let planned = plan_region_entries(
                &[RegionEntrySourceSpec {
                    source: TARGET_SRC,
                    entry_name: "embedding_rows".into(),
                    bindings: bindings.clone(),
                    precision: PrecisionContract::default_fidelity_margin(),
                    port_wires: Vec::new(),
                    barrier_flags: Default::default(),
                    shared_input_key: None,
                    parallel_domain: Default::default(),
                    resource_estimate: Default::default(),
                }],
                RowRegime::Verify,
                2,
                dev,
                &PrecisionContract::default_fidelity_margin(),
                &BTreeMap::new(),
                None,
            )
            .unwrap_or_else(|e| panic!("{dev_name} {case_label}: plan failed: {e:?}"));
            let compiled = compile_for_device_with_regime(
                TARGET_SRC,
                "embedding_rows",
                &bindings,
                PrecisionContract::default_fidelity_margin(),
                dev.spec(),
                RowRegime::Verify,
            )
            .unwrap_or_else(|e| panic!("{dev_name} {case_label}: compile failed: {e}"));
            let spec = &planned.winning_execution(0).launch_units[0]
                .launch_payload
                .physical_spec;
            let demand = spec.dynamic_barriers_per_cta;
            let sg_demand = spec.instruction_demand.subgroup_barriers;
            let sites = compiled.lowered_kernels()[0]
                .barrier_sites
                .expect("generated kernel BarrierSites");
            assert!(
                sites.workgroup > 0,
                "{dev_name} {case_label}: NORMALIZE=true reduction must emit CTA workgroup barriers"
            );
            if expect_exact {
                assert!(
                    matches!(demand, EventDemand::Exact(k) if k > 0),
                    "{dev_name} {case_label}: all-hit NORMALIZE=true must prove Exact(k > 0), got {demand:?}"
                );
                assert_eq!(
                    sites.workgroup_demand(demand),
                    demand,
                    "{dev_name} {case_label}: all-hit NORMALIZE=true must reconcile cleanly"
                );
                assert_ne!(
                    sites.subgroup_demand(sg_demand),
                    EventDemand::Unresolved,
                    "{dev_name} {case_label}: all-hit NORMALIZE=true subgroup barriers must reconcile cleanly ({sites:?} vs {sg_demand:?})"
                );
            } else {
                assert!(
                    matches!(demand, EventDemand::Conditional(k) if k > 0),
                    "{dev_name} {case_label}: unobserved/mixed NORMALIZE=true must report Conditional(k > 0), got {demand:?}"
                );
                assert_ne!(
                    sites.subgroup_demand(sg_demand),
                    EventDemand::Unresolved,
                    "{dev_name} {case_label}: NORMALIZE=true subgroup barriers must reconcile cleanly ({sites:?} vs {sg_demand:?})"
                );
            }
        }
    }
}

/// CP3a Blocker #6: Real `feed_forward.seismic::dense_expand` (`has_norm=true`,
/// Decode `M=1` AND Prefill `M=512`, `bf16`/`f16`/`q8g32s`/`q4k`) across
/// Apple10 Metal NAX, CUDA SM86, and CUDA SM120 compiles and verifies cleanly
/// with ZERO `missing scalar ABI parameter word for ValId(16)` errors and
/// preserves full MMA hardware lowering on Prefill.
#[test]
fn cp3a_blocker6_dense_expand_cross_backend_mma_and_val_closure() {
    let devices = [
        ("metal_apple10_nax", metal_physics(10, true), true),
        ("cuda_sm86", cuda_physics(86), false),
        ("cuda_sm120", cuda_physics(120), false),
    ];

    for (dev_name, dev, is_metal) in &devices {
        for (regime, m) in [(RowRegime::Decode, 1u32), (RowRegime::Prefill, 512u32)] {
            for (a_name, w_name) in [("bf16", "bf16"), ("f16", "q8g32s"), ("bf16", "q4k")] {
                let mut bindings = StagedBindings::default();
                bindings.consts.insert(
                    "ACT".into(),
                    ConstValue::EnumVariant {
                        enum_name: "GluActivation".into(),
                        ordinal: 0,
                    },
                );
                bindings.optional_ports.insert("GLU_LIMIT".into(), false);
                bindings.optional_ports.insert("GATE_CAP".into(), false);
                bindings.optional_ports.insert("UP_CAP".into(), false);
                bindings.optional_ports.insert("norm".into(), true);
                bindings.optional_ports.insert("gate_scale".into(), false);
                bindings.optional_ports.insert("up_scale".into(), false);
                bindings.optional_ports.insert("gate_bound".into(), false);
                bindings.optional_ports.insert("up_bound".into(), false);
                bindings
                    .reprs
                    .insert("A".into(), representation(a_name).unwrap());
                bindings.reprs.insert("NW".into(), dense(DType::F32));
                bindings
                    .reprs
                    .insert("GW".into(), representation(w_name).unwrap());
                bindings
                    .reprs
                    .insert("UW".into(), representation(w_name).unwrap());
                bindings.known_dims.extend(
                    [("M", m), ("O", m), ("H", 2048), ("F", 6144)]
                        .map(|(k, v)| (k.to_owned(), v)),
                );

                let compiled = compile_for_device_with_regime(
                    FEED_FORWARD_SRC,
                    "dense_expand",
                    &bindings,
                    PrecisionContract::default_fidelity_margin(),
                    dev.spec(),
                    regime,
                )
                .unwrap_or_else(|e| {
                    panic!("{dev_name} {regime:?} M={m} A={a_name} W={w_name}: compile failed: {e}")
                });

                assert!(
                    !compiled.lowered_kernels().is_empty(),
                    "{dev_name} {regime:?} M={m} A={a_name} W={w_name}: expected emitted kernels"
                );
                for (ki, kernel) in compiled.lowered_kernels().iter().enumerate() {
                    let src = &kernel.source.text;
                    if *is_metal {
                        assert!(
                            src.contains("kernel void"),
                            "{dev_name} {regime:?} A={a_name} W={w_name} k[{ki}]: invalid MSL"
                        );
                    } else {
                        assert!(
                            src.contains(".visible .entry"),
                            "{dev_name} {regime:?} A={a_name} W={w_name} k[{ki}]: invalid PTX"
                        );
                    }
                }

                // Verify calibrated Prefill planning succeeds cleanly without dropping valid launches.
                if regime == RowRegime::Prefill {
                    let planned = plan_region_entries(
                        &[RegionEntrySourceSpec {
                            source: FEED_FORWARD_SRC,
                            entry_name: "dense_expand".into(),
                            bindings: bindings.clone(),
                            precision: PrecisionContract::default_fidelity_margin(),
                            port_wires: Vec::new(),
                            barrier_flags: Default::default(),
                            shared_input_key: None,
                            parallel_domain: Default::default(),
                            resource_estimate: Default::default(),
                        }],
                        regime,
                        m,
                        dev,
                        &PrecisionContract::default_fidelity_margin(),
                        &BTreeMap::new(),
                        None,
                    )
                    .unwrap_or_else(|e| {
                        panic!("{dev_name} Prefill M={m} A={a_name} W={w_name}: plan_region_entries failed: {e:?}")
                    });
                    assert!(
                        !planned.winning_execution(0).launch_units.is_empty(),
                        "{dev_name} Prefill M={m} A={a_name} W={w_name}: expected non-empty planned launches"
                    );
                }
            }
        }

        // Verify hardware TensorCore / NAX MMA remains admitted and lowered on Prefill
        // `project_rows` across Metal Apple10 NAX, CUDA SM86, and CUDA SM120 (zero MMA regression).
        for (a_name, w_name) in [("bf16", "bf16"), ("f16", "q8g32s")] {
            let mut bindings = StagedBindings::default();
            bindings.optional_ports.insert("weight_scale".into(), false);
            bindings.optional_ports.insert("weight_bound".into(), false);
            bindings
                .reprs
                .insert("A".into(), representation(a_name).unwrap());
            bindings
                .reprs
                .insert("W".into(), representation(w_name).unwrap());
            bindings.reprs.insert("Y".into(), dense(DType::F32));
            bindings.known_dims.extend(
                [("M", 512u32), ("G", 1u32), ("K", 2048u32), ("N", 6144u32)]
                    .map(|(k, v)| (k.to_owned(), v)),
            );
            if *is_metal {
                let planned = plan_region_entries(
                    &[RegionEntrySourceSpec {
                        source: DENSE_SRC,
                        entry_name: "project_rows".into(),
                        bindings: bindings.clone(),
                        precision: PrecisionContract::default_fidelity_margin(),
                        port_wires: Vec::new(),
                        barrier_flags: Default::default(),
                        shared_input_key: None,
                        parallel_domain: Default::default(),
                        resource_estimate: Default::default(),
                    }],
                    RowRegime::Prefill,
                    512,
                    dev,
                    &PrecisionContract::default_fidelity_margin(),
                    &BTreeMap::new(),
                    None,
                )
                .unwrap_or_else(|e| {
                    panic!("{dev_name} project_rows Prefill A={a_name} W={w_name}: plan failed: {e:?}")
                });
                let exec = planned.winning_execution(0);
                let has_mma = exec.launch_units.iter().any(|u| {
                    u.payload.production_provider_id() == ProductionProviderId::ContractTensorCoreMma
                });
                assert!(
                    has_mma,
                    "{dev_name} project_rows Prefill A={a_name} W={w_name}: expected ContractTensorCoreMma launch, got {:?}",
                    exec.launch_units
                        .iter()
                        .map(|u| u.payload.production_provider_id())
                        .collect::<Vec<_>>()
                );
            }
            let compiled_proj = compile_for_device_with_regime(
                DENSE_SRC,
                "project_rows",
                &bindings,
                PrecisionContract::default_fidelity_margin(),
                dev.spec(),
                RowRegime::Prefill,
            )
            .unwrap_or_else(|e| {
                panic!("{dev_name} project_rows Prefill A={a_name} W={w_name}: compile failed: {e}")
            });
            assert!(
                !compiled_proj.lowered_kernels().is_empty(),
                "{dev_name} project_rows Prefill A={a_name} W={w_name}: expected emitted kernels"
            );
        }
    }
}

/// CP3a Blocker #6 structural invariants:
/// 1. Tiled MMA pipelines reject unstaged `ValueResidency::Register` output edges
///    explicitly (zero silent no-op drops).
/// 2. Pre-emit def-use closure verification rejects any `ContractOutputBody`
///    referencing an unbound `ValId` before emitting instructions.
#[test]
fn cp3a_blocker6_rejects_unstaged_mma_register_edge_and_unbound_epilogue_val() {
    let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
    let mma = atom(
        16,
        8,
        16,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
        MatrixLayoutTransparency::ExplicitLaneMap,
    );
    let recipe = ExecutableOperandRecipe::try_new(
        f16_fmt,
        OperandView::DirectNative(MatrixElem::F16),
        None,
        seismic_operand::DecodePlacement::InRegister,
        Some(mma.clone()),
        None,
        vec![],
        false,
    )
    .unwrap();

    let make_tensor = |id: u32, role: TensorRole, rows: i64, cols: i64| TensorDecl {
        id: TensorId(id),
        role,
        view: seismic_loop_ir::PhysicalView {
            storage: seismic_loop_ir::StorageId(id),
            repr: dense(DType::F16),
            decoded_dtype: DType::F16,
            extents: vec![SymExpr::Const(rows), SymExpr::Const(cols)],
            strides: vec![SymExpr::Const(cols), SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: seismic_loop_ir::StorageAccess::DeviceRead,
            slab: None,
        },
    };

    let build_kernel = |prog: &LoopProgram,
                        graph: ScheduledGraph,
                        tp: TilePipelineSpec|
     -> seismic_schedule::ScheduledKernel {
        let target = cuda_physics(86).spec().as_ref().clone();
        let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);
        let block = [128, 1, 1];
        let coords =
            LogicalParticipantMap::from_scheduled_graph(&graph, grid.clone(), block, 32, None)
                .to_coordinate_map();
        let mut plan = PlanBuilder::new(prog, target);
        plan.push_kernel_with_pipeline(
            graph,
            grid,
            block,
            ResourceBudget {
                regs_per_thread: 64,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
            None,
            KernelSyncProtocol::default(),
            None,
            coords,
            Some(tp),
        )
        .expect("push_kernel_with_pipeline");
        let artifact = plan
            .finish(PlanOptimality::Authored)
            .expect("PlanBuilder::finish");
        match &artifact.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k.clone(),
            other => panic!("expected StepNode::Kernel, got {other:?}"),
        }
    };

    // Case 1: Unstaged `ValueResidency::Register` edge on a DirectDeviceTensor tiled MMA pipeline.
    let prog_reg = LoopProgram {
        source_hash: 0,
        params: vec![],
        tensors: vec![
            make_tensor(0, TensorRole::Input, 32, 32),
            make_tensor(1, TensorRole::Input, 32, 32),
        ],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: vec![],
        },
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let tp = TilePipelineSpec {
        mma: mma.clone(),
        tile_m: 32,
        tile_n: 32,
        tile_k: 16,
        k_substeps: 1,
        stage_count: 1,
        register_buffered_copy: false,
        a_load: TileAsyncLoadKind::Vector16Copy {
            stage_bytes: 32 * 16 * 2,
            padded_row_stride_bytes: 32,
            access_mode: AccessMode::Default,
        },
        b_load: TileAsyncLoadKind::Vector16Copy {
            stage_bytes: 32 * 16 * 2,
            padded_row_stride_bytes: 32,
            access_mode: AccessMode::Default,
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
    let cmap = ContractionMap {
        origins: None,
        output_body: None,
        logical_m: SymExpr::Const(32),
        logical_n: SymExpr::Const(32),
        logical_k: SymExpr::Const(32),
        k_start: SymExpr::Const(0),
        k_step: SymExpr::Const(1),
        a_tensor: TensorId(0),
        a_physical_m: Some(SymExpr::Const(32)),
        a_physical_k: Some(SymExpr::Const(32)),
        a_is_reshaped_rank3: false,
        b_tensor: TensorId(1),
        b_physical_n: Some(SymExpr::Const(32)),
        b_physical_n_axis: Some(0),
        b_physical_k: Some(SymExpr::Const(32)),
        batched_rank3: None,
    };
    let kernel_reg = build_kernel(
        &prog_reg,
        ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![],
                    recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe.clone())],
                    contract_map: Some(Box::new(cmap.clone())),
                    tile_m: 32,
                    tile_n: 32,
                    tile_k: 16,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 0,
                },
                outputs: vec![ResultEdge {
                    val: ValId(16),
                    residency: ValueResidency::Register,
                    consumers: vec![],
                }],
            }],
        },
        tp.clone(),
    );

    let mut ctx_reg = LoweringContext::default().with_program(&prog_reg);
    ctx_reg.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx_reg.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx_reg.abi.m_extent = Some(32);
    ctx_reg.abi.n_extent = Some(32);
    ctx_reg.abi.k_extent = Some(32);
    ctx_reg.abi.block_dim_x = Some(128);
    let emitter_reg = PtxEmitter::new(
        PtxArch::Sm86,
        "mma_register_noop_guard",
        ctx_reg.direct_launch_abi(),
    );
    let err_reg = lower_scheduled_kernel(&emitter_reg, &kernel_reg, &ctx_reg)
        .expect_err("tiled MMA pipeline must reject unstaged ValueResidency::Register output");
    assert!(
        err_reg.contains("ValueResidency::Register"),
        "expected ValueResidency::Register error, got: {err_reg}"
    );

    // Case 2: Pre-emit def-use closure check rejects an unbound ValId(16) referenced by a node.
    let store_sid = StmtId(10);
    let mut prog_unbound = prog_reg;
    prog_unbound
        .tensors
        .push(make_tensor(2, TensorRole::Output, 32, 32));
    prog_unbound.body.stmts.push((
        store_sid,
        Stmt::Store {
            scope: ControlScopeId(0),
            tensor: TensorId(2),
            indices: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(1))],
            value: PureExpr::Val(ValId(16)),
        },
    ));
    let kernel_unbound = build_kernel(
        &prog_unbound,
        ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![store_sid],
                    recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                    contract_map: Some(Box::new(cmap)),
                    tile_m: 32,
                    tile_n: 32,
                    tile_k: 16,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 0,
                },
                outputs: vec![ResultEdge {
                    val: ValId(17),
                    residency: ValueResidency::Global(TensorId(2)),
                    consumers: vec![],
                }],
            }],
        },
        tp,
    );

    let mut ctx_unbound = LoweringContext::default().with_program(&prog_unbound);
    ctx_unbound.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx_unbound.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx_unbound.abi.tensor_ordinals.insert(TensorId(2), 2);
    let emitter_unbound = PtxEmitter::new(
        PtxArch::Sm86,
        "mma_unbound_epilogue_guard",
        ctx_unbound.direct_launch_abi(),
    );
    let err_unbound = lower_scheduled_kernel(&emitter_unbound, &kernel_unbound, &ctx_unbound)
        .expect_err("pre-emit def-use closure check must reject unbound ValId(16)");
    assert!(
        err_unbound.contains("pre-emit def-use closure violation") && err_unbound.contains("ValId(16)"),
        "expected pre-emit def-use closure error for ValId(16), got: {err_unbound}"
    );
}

#[test]
fn qwen35_4b_embedding_and_attention_kv_barriers_and_pricing_closure() {
    use seismic_runtime::api::measure::pricing::{HistoryTraversal, ObservedHistory};
    let cuda = cuda_physics(120);
    let metal = metal_physics(10, true);
    let precision = PrecisionContract::default_fidelity_margin();

    // 1. embedding_rows with packed/dense EW at qualification geometry (D = 256)
    //    must emit zero spurious workgroup barriers and reconcile cleanly against
    //    `dynamic_barriers_per_cta = Exact(0)` on both CUDA sm_120 and Metal Apple10.
    for (ew_name, ew) in [
        ("q6k", representation("q6k").unwrap()),
        ("q4k", representation("q4k").unwrap()),
        ("q8g32s", representation("q8g32s").unwrap()),
        ("bf16", dense(DType::BF16)),
    ] {
        let mut bindings = StagedBindings::default();
        bindings.consts.insert("NORMALIZE".into(), ConstValue::Bool(false));
        bindings.optional_ports.insert("directory".into(), false);
        bindings.reprs.insert("A".into(), dense(DType::BF16));
        bindings.reprs.insert("EW".into(), ew);
        bindings.known_dims.extend(
            [("M", 2u32), ("V", 1), ("D", 256), ("X", 1), ("R", 1), ("F", 1)]
                .map(|(k, v)| (k.to_owned(), v)),
        );
        bindings.present_indices.insert("tokens".into(), 1);
        for (dev_name, dev) in [("cuda_sm120", &cuda), ("metal_apple10", &metal)] {
            let planned = plan_region_entries(
                &[RegionEntrySourceSpec {
                    source: TARGET_SRC,
                    entry_name: "embedding_rows".into(),
                    bindings: bindings.clone(),
                    precision: precision.clone(),
                    port_wires: Vec::new(),
                    barrier_flags: Default::default(),
                    shared_input_key: None,
                    parallel_domain: Default::default(),
                    resource_estimate: Default::default(),
                }],
                RowRegime::Verify,
                2,
                dev,
                &precision,
                &BTreeMap::new(),
                None,
            )
            .unwrap_or_else(|e| panic!("{dev_name} {ew_name}: plan failed: {e:?}"));
            let compiled = compile_for_device_with_regime(
                TARGET_SRC,
                "embedding_rows",
                &bindings,
                precision.clone(),
                dev.spec(),
                RowRegime::Verify,
            )
            .unwrap_or_else(|e| panic!("{dev_name} {ew_name}: compile failed: {e}"));
            assert!(
                planned.winning_cost.service_load.missing.is_empty(),
                "{dev_name} {ew_name}: unexpected missing rates {:?}",
                planned.winning_cost.service_load.missing
            );
            let exec = planned.winning_execution(0);
            for (li, (u, k)) in exec
                .launch_units
                .iter()
                .zip(compiled.lowered_kernels().iter())
                .enumerate()
            {
                let spec = &u.launch_payload.physical_spec;
                assert_eq!(
                    spec.dynamic_barriers_per_cta,
                    EventDemand::Exact(0),
                    "{dev_name} {ew_name} launch[{li}]: expected Exact(0) barriers"
                );
                let sites = k.barrier_sites.expect("lowered kernel must report barrier_sites");
                assert_eq!(
                    sites.workgroup, 0,
                    "{dev_name} {ew_name} launch[{li}]: emitted {sites:?} against Exact(0)"
                );
                assert_ne!(
                    sites.workgroup_demand(spec.dynamic_barriers_per_cta),
                    EventDemand::Unresolved,
                    "{dev_name} {ew_name} launch[{li}]: barrier reconciliation unresolved"
                );
                assert!(
                    spec.instruction_demand.unresolved.is_empty(),
                    "{dev_name} {ew_name} launch[{li}]: unresolved {:?}",
                    spec.instruction_demand.unresolved
                );
            }
        }
    }

    // 2. attention_kv AffineK8V4 Decode + Prefill at qualification geometry
    //    must resolve movement/fold/barrier accounting cleanly on both Metal and CUDA.
    const ATTN_SRC: &str = include_str!("../../../../engine/kernels/computations/attention.seismic");
    let mut ab = StagedBindings::default();
    ab.consts.insert("ROTARY_LAYOUT".into(), ConstValue::EnumVariant { enum_name: "RotaryLayout".into(), ordinal: 0 });
    ab.consts.insert("ROTARY_PLACEMENT".into(), ConstValue::EnumVariant { enum_name: "RotaryPlacement".into(), ordinal: 0 });
    ab.consts.insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
    ab.consts.insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
    ab.consts.insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
    ab.consts.insert("GATE_FN".into(), ConstValue::EnumVariant { enum_name: "GateFunction".into(), ordinal: 0 });
    ab.consts.insert("INTERLEAVED_GATE".into(), ConstValue::Bool(true));
    ab.reprs.insert("A".into(), dense(DType::BF16));
    ab.reprs.insert("K".into(), representation("AffineK8").unwrap());
    ab.reprs.insert("V".into(), representation("AffineV4").unwrap());
    for (p, present) in [
        ("gate", false), ("fresh_k", true), ("fresh_v", true),
        ("query_norm", true), ("key_norm", true), ("value_norm", false),
        ("sinks", false), ("selection", false), ("selected_rows", false),
        ("selected", false), ("history_v", true),
    ] {
        ab.optional_ports.insert(p.into(), present);
    }
    ab.known_dims.extend(
        [
            ("M", 1u32), ("T", 4), ("KV", 1), ("G", 1), ("P", 8), ("S", 16),
            ("I", 32), ("U", 0), ("R", 1), ("B", 0), ("KS", 0), ("TS", 0),
        ]
        .map(|(k, v)| (k.to_owned(), v)),
    );
    for (regime_name, regime, m_val) in [
        ("Decode", RowRegime::Decode, 1u32),
        ("Prefill", RowRegime::Prefill, 32u32),
    ] {
        let mut b = ab.clone();
        b.known_dims.insert("M".into(), m_val);
        let mut reg_histories = BTreeMap::new();
        reg_histories.insert(
            0usize,
            ObservedHistory {
                primary: if m_val == 1 {
                    HistoryTraversal::Uniform(4)
                } else {
                    HistoryTraversal::Segmented {
                        cached: vec![std::sync::Arc::from([4u32]); m_val as usize].into(),
                        fresh: vec![0u32; m_val as usize].into(),
                        nested: true,
                    }
                },
                picked: None,
            },
        );
        for (dev_name, dev) in [("metal_apple10", &metal), ("cuda_sm120", &cuda)] {
            let planned = plan_region_entries(
                &[RegionEntrySourceSpec {
                    source: ATTN_SRC,
                    entry_name: "attention_kv".into(),
                    bindings: b.clone(),
                    precision: precision.clone(),
                    port_wires: Vec::new(),
                    barrier_flags: Default::default(),
                    shared_input_key: None,
                    parallel_domain: Default::default(),
                    resource_estimate: Default::default(),
                }],
                regime,
                m_val,
                dev,
                &precision,
                &reg_histories,
                None,
            )
            .unwrap_or_else(|e| panic!("{dev_name} AffineK8V4 {regime_name}: plan failed: {e:?}"));
            let missing = planned.winning_cost.service_load.missing;
            assert!(
                missing.is_empty() || missing.only_work_envelope(),
                "{dev_name} AffineK8V4 {regime_name}: non-work-envelope missing rates {missing:?}"
            );
            for (li, u) in planned.winning_execution(0).launch_units.iter().enumerate() {
                let spec = &u.launch_payload.physical_spec;
                assert!(
                    spec.instruction_demand.unresolved.is_empty()
                        || spec.instruction_demand.unresolved.only_work_envelope(),
                    "{dev_name} AffineK8V4 {regime_name} launch[{li}] {}: unresolved {:?}",
                    spec.id,
                    spec.instruction_demand.unresolved
                );
                assert_ne!(
                    spec.dynamic_barriers_per_cta,
                    EventDemand::Unresolved,
                    "{dev_name} AffineK8V4 {regime_name} launch[{li}] {}: unresolved barriers",
                    spec.id
                );
                assert_ne!(
                    spec.instruction_demand.subgroup_barriers,
                    EventDemand::Unresolved,
                    "{dev_name} AffineK8V4 {regime_name} launch[{li}] {}: unresolved subgroup barriers",
                    spec.id
                );
            }
            if dev_name == "cuda_sm120" && regime == RowRegime::Decode {
                let compiled = compile_for_device_with_regime(
                    ATTN_SRC,
                    "attention_kv",
                    &b,
                    precision.clone(),
                    dev.spec(),
                    regime,
                )
                .unwrap_or_else(|e| panic!("{dev_name} AffineK8V4 {regime_name}: compile failed: {e}"));
                let kernels: Vec<_> = compiled
                    .artifact()
                    .step_graph()
                    .nodes()
                    .iter()
                    .filter_map(|n| match n {
                        StepNode::Kernel(sk) => Some(sk),
                        _ => None,
                    })
                    .collect();
                assert_eq!(kernels.len(), compiled.lowered_kernels().len());
                for (ki, (sk, lk)) in kernels.iter().zip(compiled.lowered_kernels().iter()).enumerate() {
                    let sites = lk
                        .barrier_sites
                        .expect("generated attention_kv kernel must report static BarrierSites");
                    let spec = &sk
                        .resolved_alternative()
                        .expect("scheduled attention_kv kernel must carry resolved alternative")
                        .physical_spec;
                    let is_merge = sk.online_softmax_split().is_some_and(|s| {
                        s.role == seismic_schedule::OnlineSoftmaxSplitRole::Merge
                    });
                    if is_merge || spec.dynamic_barriers_per_cta != EventDemand::Unresolved {
                        assert_ne!(
                            sites.subgroup_demand(spec.instruction_demand.subgroup_barriers),
                            EventDemand::Unresolved,
                            "{dev_name} AffineK8V4 {regime_name} kernel[{ki}] {} (is_merge={is_merge}): BarrierSites {sites:?} disagreed with subgroup_barriers {:?}",
                            spec.id,
                            spec.instruction_demand.subgroup_barriers
                        );
                    }
                    if spec.dynamic_barriers_per_cta != EventDemand::Unresolved {
                        assert_ne!(
                            sites.workgroup_demand(spec.dynamic_barriers_per_cta),
                            EventDemand::Unresolved,
                            "{dev_name} AffineK8V4 {regime_name} kernel[{ki}] {}: BarrierSites {sites:?} disagreed with dynamic_barriers_per_cta {:?}",
                            spec.id,
                            spec.dynamic_barriers_per_cta
                        );
                    }
                }
            }
        }
    }
}
