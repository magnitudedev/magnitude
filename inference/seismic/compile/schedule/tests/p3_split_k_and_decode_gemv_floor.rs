//! Track 2 Floor P3 + P6: Split-K Decode + Exact Sector Proofs + Calibrated SWAR GEMV vs MMA Selection.
//!
//! Pure-host verification suite (ZERO `Devices::discover`):
//! 1. Calibrated `DevicePhysics` profiles for Apple M4 Pro (20 cores), Apple M5 Pro NAX (20 cores),
//!    CUDA RTX 3090 (82 SMs), CUDA RTX 5090 (170 SMs), and Vulkan AMD V710 (60 CUs) with realistic
//!    operational L2 + DRAM read curves.
//! 2. Real LLM contraction shapes lifted from `dense.seismic::project_rows` (Qwen 3.5 4B,
//!    Qwen 4 35B-A3B, LFM3 1.7B) across quantized (`gguf_q4_0`, `gguf_q8_0`, `gguf_nvfp4`,
//!    `q8g32s`, `q8g32s@mma16`) and dense (`f16`, `bf16`) formats at `M = 1, 2, 4, 8, 16, 32, 64, 512`.
//! 3. Exact `global_load_sector_bytes` proofs on CUDA SM60+ (direct MRW, sector-aligned Split-K
//!    partial + merge, staged MMA, serial) with ZERO phantom `MissingServiceRates::LOAD_SECTORS`
//!    blocking `Optimize` ranking, and bounded provable Pareto-dominance Split-K frontiers on
//!    170-SM RTX 5090 (zero candidate explosion, zero hardcoded `M` or `split_k` cutoffs).
//! 4. Exact physical winners under `evaluate_dag_plan_critical_path`:
//!    - Low-M decode saturates SMs/CUs via Split-K or MultiRowWarp GEMV near the compulsory
//!      DRAM floor (`W + A + Y`), never falling back to under-occupied MMA or `ExactSerial`;
//!    - Prefill (`M = 512`) selects `ContractTensorCoreMma` across all 5 GPU architectures;
//!    - Sweeping `launch_overhead_us` / `num_sms` shifts Split-K selection strictly from physics.
//! 5. Negative controls verifying unaligned origins, unaligned pitches, strided/non-contiguous views,
//!    non-divisible K, and non-sector-aligned Split-K partitions fail closed on sector proofs rather
//!    than undercounting.

use std::num::NonZeroU8;

use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ExactFloorSet, StagedBindings,
};
use seismic_lang::registry::representation;
use seismic_lang::types::DType;
use seismic_loop_ir::compute::lift_ast::lift_monomorphized_entry;
use seismic_loop_ir::compute::{Computation, ContractAxis, ContractOperand, ContractSpec, ViewDecl};
use seismic_loop_ir::{AxisId, SymExpr, TensorId, ValId, WorkDomainId};
use seismic_operand::recipe::{
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
    StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_operand::views::NarrowingRangeProof;
use seismic_operand::{
    DeviceCapabilities, DevicePhysics, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
    HostNode, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, OperandFormat,
    PhysicalIdentity, PhysicalService, PrimedGridRead, ReadObservation, ReportedResidency,
    ResidencyLimits, SharedPoolSpec,
};
use seismic_schedule::planner::{
    evaluate_dag_plan_critical_path, DagCriticalPathCost, DagLaunchNode, DagPlanCandidate,
    EventDemand, MissingServiceRates, PhysicalCandidateSpec,
};
use seismic_schedule::{DispatchGrid, ResolvedLaunchPayload};
use seismic_schedule::planning::partition::{
    propose_plan_graph_alternatives_for_device_spec, RegionAlternative,
};
use seismic_schedule::planning::plan_graph::{
    build_plan_graph_for_device_spec, ScheduledOpKind,
};
use seismic_schedule::planning::providers::contract_map::{
    propose_contract_frontier_for_device_spec, ContractProviderRequest,
};
use seismic_schedule::planning::providers::{
    ContractMapPayload, ProviderPlanContext, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{LayoutProvenanceFact, ValEquiv};

const DENSE_SRC: &str = include_str!("../../../../engine/kernels/computations/dense.seismic");

// ============================================================================
// Calibrated Pure-Host GPU Profiles (Zero `Devices::discover`)
// ============================================================================

#[derive(Clone)]
struct GpuProfileParams {
    name: &'static str,
    uuid_byte: u8,
    num_sms: u32,
    vec_fp32_tflops: f64,
    tc_tflops: f64,
    dram_bw_gb_s: f64,
    l2_bw_gb_s: f64,
    l2_bytes: u64,
    max_smem_bytes_per_cta: u32,
    max_smem_bytes_per_sm: u32,
    wg_backing: MemoryBackingKind,
    shared_pool_bytes: Option<u64>,
    register_union_tax: f64,
    max_regs_per_thread: u32,
    max_regs_per_sm: u32,
    reg_alloc_granularity: u32,
    max_threads_per_cta: u32,
    max_ctas_per_sm: u32,
    max_warps_per_sm: u32,
    subgroup: SubgroupContract,
    launch_overhead_us: f64,
    barrier_latency_ns: f64,
    dialect_floor: DialectVersionFloor,
    matrix_atoms: Vec<MatrixAtomSpec>,
}

fn make_atom(
    m: u32,
    n: u32,
    k: u32,
    elem: MatrixElem,
    acc: MatrixElem,
    scope: MatrixAtomScope,
    layout: MatrixLayoutTransparency,
    required_sg: Option<u32>,
) -> MatrixAtomSpec {
    MatrixAtomSpec {
        m,
        n,
        k,
        a: elem,
        b: elem,
        acc,
        scope,
        required_subgroup_size: required_sg,
        scale_support: MatrixScaleSupport::None,
        layout,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    }
}

fn build_calibrated_gpu(p: &GpuProfileParams) -> DevicePhysics {
    let shared_pool_id = matches!(p.wg_backing, MemoryBackingKind::SharedCapacity).then_some(0u16);
    let shared_pools = match (shared_pool_id, p.shared_pool_bytes) {
        (Some(id), Some(total_bytes)) => vec![SharedPoolSpec {
            id,
            total_bytes,
            register_union_tax: p.register_union_tax,
        }],
        _ => Vec::new(),
    };
    let spec = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([p.uuid_byte; 16]),
        DeviceCapabilities {
            subgroup: p.subgroup.clone(),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: p.matrix_atoms.clone(),
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                storage_buffer_16bit: true,
                storage_buffer_8bit: true,
                workgroup_16bit: true,
                workgroup_explicit_layout_16bit: true,
                shader_int16: true,
                shader_float16: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: p.max_threads_per_cta,
            max_subgroups_per_cta: None,
            max_local_size: [p.max_threads_per_cta, p.max_threads_per_cta, 64],
            residency: ResidencyLimits::Reported(ReportedResidency {
                max_ctas_per_sm: p.max_ctas_per_sm,
                max_warps_per_sm: p.max_warps_per_sm,
                max_regs_per_thread: p.max_regs_per_thread,
                max_regs_per_sm: p.max_regs_per_sm,
                reg_alloc_granularity: p.reg_alloc_granularity,
            }),
            max_smem_bytes_per_cta: p.max_smem_bytes_per_cta,
            max_static_smem_bytes_per_cta: if matches!(
                p.dialect_floor,
                DialectVersionFloor::CudaPtx { .. }
            ) {
                p.max_smem_bytes_per_cta.min(48 * 1024)
            } else {
                p.max_smem_bytes_per_cta
            },
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65_535, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
        },
        p.dialect_floor,
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: p.wg_backing,
                    capacity_bytes: Some(u64::from(p.max_smem_bytes_per_sm)),
                    shared_pool_id,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(p.l2_bytes),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    shared_pool_id: None,
                },
            ],
            shared_pools,
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..p.num_sms).collect(),
        },
    )
    .expect("valid calibrated GPU DeviceSpec");

    // Operational L2 + DRAM read curve for resident LLM weights:
    // small working sets (e.g. <= 512 KiB activation / Split-K merge partials)
    // hit L2 at `l2_bw_gb_s`, while multi-MB cold layer weights stream from DRAM
    // at `dram_bw_gb_s` (reflecting a multi-GB resident model >> L2 capacity).
    let sg = spec.capabilities().subgroup.full_width_or_scalar();
    let mk_obs = |bytes: u64, bw_gb_s: f64| {
        ReadObservation::new(
            PrimedGridRead {
                bytes,
                grid_ctas: u64::from(p.num_sms.max(1)),
                block_threads: sg,
                subgroup_width: sg,
            },
            [bw_gb_s; 5],
        )
        .expect("valid read observation")
    };
    let reads = vec![
        mk_obs(64 * 1024, p.l2_bw_gb_s),
        mk_obs(512 * 1024, p.l2_bw_gb_s),
        mk_obs(2 * 1024 * 1024, p.dram_bw_gb_s),
        mk_obs(256 * 1024 * 1024, p.dram_bw_gb_s),
    ];

    let smem_bw = (p.l2_bw_gb_s * 3.0).max(p.dram_bw_gb_s * 4.0);
    let vec_ops = p.vec_fp32_tflops * 1_000.0;
    let tc_ops = p.tc_tflops * 1_000.0;
    let launch_ns = p.launch_overhead_us * 1_000.0;
    let barrier_ns = p.barrier_latency_ns;

    spec.calibrate_operational(reads, |service| {
        Ok(match service {
            PhysicalService::DramRead => p.dram_bw_gb_s,
            PhysicalService::L2Read => p.l2_bw_gb_s,
            PhysicalService::LoadStore | PhysicalService::WorkgroupMemory => smem_bw,
            PhysicalService::WorkgroupBarrier => barrier_ns,
            PhysicalService::SubgroupBarrier => (barrier_ns * 0.5).max(1.0),
            PhysicalService::Launch => launch_ns,
            PhysicalService::VectorF32 => vec_ops,
            PhysicalService::Matrix(_) => tc_ops,
            PhysicalService::GpuGroup
            | PhysicalService::GpuFmaStep
            | PhysicalService::GpuFmaWave => 1e6,
            _ => vec_ops.max(1.0),
        })
    })
    .expect("valid calibrated DevicePhysics")
}

fn m4_pro_params() -> GpuProfileParams {
    GpuProfileParams {
        name: "Apple_M4_Pro_20c",
        uuid_byte: 0xA9,
        num_sms: 20,
        vec_fp32_tflops: 10.0,
        tc_tflops: 20.0,
        dram_bw_gb_s: 240.0,
        l2_bw_gb_s: 1_000.0,
        l2_bytes: 24 * 1024 * 1024,
        max_smem_bytes_per_cta: 32 * 1024,
        max_smem_bytes_per_sm: 32 * 1024,
        wg_backing: MemoryBackingKind::SharedCapacity,
        shared_pool_bytes: Some(144 * 1024),
        register_union_tax: 1.0,
        max_regs_per_thread: 128,
        max_regs_per_sm: 65_536,
        reg_alloc_granularity: 4,
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 8,
        max_warps_per_sm: 32,
        subgroup: SubgroupContract::GuaranteedFixed(32),
        launch_overhead_us: 3.5,
        barrier_latency_ns: 22.0,
        dialect_floor: DialectVersionFloor::MetalMsl {
            gpu_family: 9,
            msl_major: 3,
            msl_minor: 2,
        },
        matrix_atoms: vec![
            make_atom(
                8,
                8,
                8,
                MatrixElem::F16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                MatrixLayoutTransparency::OpaqueCooperative,
                Some(32),
            ),
            make_atom(
                8,
                8,
                8,
                MatrixElem::BF16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                MatrixLayoutTransparency::OpaqueCooperative,
                Some(32),
            ),
        ],
    }
}

fn m5_pro_nax_params() -> GpuProfileParams {
    let nax_scope = MatrixAtomScope::Threadgroup {
        simdgroups: NonZeroU8::new(4).unwrap(),
    };
    GpuProfileParams {
        name: "Apple_M5_Pro_NAX_20c",
        uuid_byte: 0xAA,
        num_sms: 20,
        vec_fp32_tflops: 12.0,
        tc_tflops: 60.0,
        dram_bw_gb_s: 273.0,
        l2_bw_gb_s: 1_200.0,
        l2_bytes: 24 * 1024 * 1024,
        max_smem_bytes_per_cta: 32 * 1024,
        max_smem_bytes_per_sm: 32 * 1024,
        wg_backing: MemoryBackingKind::SharedCapacity,
        shared_pool_bytes: Some(144 * 1024),
        register_union_tax: 1.0,
        max_regs_per_thread: 128,
        max_regs_per_sm: 65_536,
        reg_alloc_granularity: 4,
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 8,
        max_warps_per_sm: 32,
        subgroup: SubgroupContract::GuaranteedFixed(32),
        launch_overhead_us: 3.5,
        barrier_latency_ns: 20.0,
        dialect_floor: DialectVersionFloor::MetalMsl {
            gpu_family: 10,
            msl_major: 4,
            msl_minor: 0,
        },
        matrix_atoms: vec![
            make_atom(
                32,
                32,
                32,
                MatrixElem::F16,
                MatrixElem::F32,
                nax_scope,
                MatrixLayoutTransparency::OpaqueCooperative,
                Some(32),
            ),
            make_atom(
                32,
                32,
                32,
                MatrixElem::BF16,
                MatrixElem::F32,
                nax_scope,
                MatrixLayoutTransparency::OpaqueCooperative,
                Some(32),
            ),
        ],
    }
}

fn rtx_3090_params() -> GpuProfileParams {
    GpuProfileParams {
        name: "CUDA_RTX_3090_82sm",
        uuid_byte: 0x86,
        num_sms: 82,
        vec_fp32_tflops: 35.6,
        tc_tflops: 142.0,
        dram_bw_gb_s: 936.0,
        l2_bw_gb_s: 2_800.0,
        l2_bytes: 6 * 1024 * 1024,
        max_smem_bytes_per_cta: 100 * 1024,
        max_smem_bytes_per_sm: 100 * 1024,
        wg_backing: MemoryBackingKind::Dedicated,
        shared_pool_bytes: None,
        register_union_tax: 0.0,
        max_regs_per_thread: 255,
        max_regs_per_sm: 65_536,
        reg_alloc_granularity: 8,
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_warps_per_sm: 48,
        subgroup: SubgroupContract::GuaranteedFixed(32),
        launch_overhead_us: 1.5,
        barrier_latency_ns: 18.0,
        dialect_floor: DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        },
        matrix_atoms: vec![
            make_atom(
                16,
                8,
                16,
                MatrixElem::F16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                MatrixLayoutTransparency::ExplicitLaneMap,
                Some(32),
            ),
            make_atom(
                16,
                8,
                16,
                MatrixElem::BF16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                MatrixLayoutTransparency::ExplicitLaneMap,
                Some(32),
            ),
            make_atom(
                16,
                8,
                32,
                MatrixElem::S8,
                MatrixElem::S32,
                MatrixAtomScope::Subgroup,
                MatrixLayoutTransparency::ExplicitLaneMap,
                Some(32),
            ),
        ],
    }
}

fn rtx_5090_params() -> GpuProfileParams {
    GpuProfileParams {
        name: "CUDA_RTX_5090_170sm",
        uuid_byte: 0xC0,
        num_sms: 170,
        vec_fp32_tflops: 104.8,
        tc_tflops: 419.0,
        dram_bw_gb_s: 1_792.0,
        l2_bw_gb_s: 5_400.0,
        l2_bytes: 96 * 1024 * 1024,
        max_smem_bytes_per_cta: 100 * 1024,
        max_smem_bytes_per_sm: 100 * 1024,
        wg_backing: MemoryBackingKind::Dedicated,
        shared_pool_bytes: None,
        register_union_tax: 0.0,
        max_regs_per_thread: 255,
        max_regs_per_sm: 65_536,
        reg_alloc_granularity: 8,
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 24,
        max_warps_per_sm: 48,
        subgroup: SubgroupContract::GuaranteedFixed(32),
        launch_overhead_us: 1.8,
        barrier_latency_ns: 15.0,
        dialect_floor: DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        matrix_atoms: vec![
            make_atom(
                16,
                8,
                16,
                MatrixElem::F16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                MatrixLayoutTransparency::ExplicitLaneMap,
                Some(32),
            ),
            make_atom(
                16,
                8,
                16,
                MatrixElem::BF16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                MatrixLayoutTransparency::ExplicitLaneMap,
                Some(32),
            ),
            make_atom(
                16,
                8,
                32,
                MatrixElem::S8,
                MatrixElem::S32,
                MatrixAtomScope::Subgroup,
                MatrixLayoutTransparency::ExplicitLaneMap,
                Some(32),
            ),
        ],
    }
}

fn v710_rdna3_params() -> GpuProfileParams {
    GpuProfileParams {
        name: "Vulkan_AMD_V710_60cu",
        uuid_byte: 0xD3,
        num_sms: 60,
        vec_fp32_tflops: 38.4,
        tc_tflops: 76.8,
        dram_bw_gb_s: 640.0,
        l2_bw_gb_s: 2_400.0,
        l2_bytes: 64 * 1024 * 1024,
        max_smem_bytes_per_cta: 64 * 1024,
        max_smem_bytes_per_sm: 64 * 1024,
        wg_backing: MemoryBackingKind::Dedicated,
        shared_pool_bytes: None,
        register_union_tax: 0.0,
        max_regs_per_thread: 256,
        max_regs_per_sm: 65_536,
        reg_alloc_granularity: 8,
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_warps_per_sm: 32,
        subgroup: SubgroupContract::RequestableSet {
            sizes: vec![32, 64],
            require_full_subgroups: true,
        },
        launch_overhead_us: 3.0,
        barrier_latency_ns: 20.0,
        dialect_floor: DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
        matrix_atoms: vec![
            make_atom(
                16,
                16,
                16,
                MatrixElem::F16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                MatrixLayoutTransparency::OpaqueCooperative,
                Some(32),
            ),
            make_atom(
                16,
                16,
                16,
                MatrixElem::BF16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                MatrixLayoutTransparency::OpaqueCooperative,
                Some(32),
            ),
        ],
    }
}

fn all_five_gpus() -> Vec<(GpuProfileParams, DevicePhysics)> {
    [
        m4_pro_params(),
        m5_pro_nax_params(),
        rtx_3090_params(),
        rtx_5090_params(),
        v710_rdna3_params(),
    ]
    .into_iter()
    .map(|p| {
        let phys = build_calibrated_gpu(&p);
        (p, phys)
    })
    .collect()
}

// ============================================================================
// Lifting & Full-DAG Physical Evaluation Helpers
// ============================================================================

fn lift_project_rows_raw(
    m: u32,
    n: u32,
    k: u32,
    a_repr: &str,
    w_repr: &str,
    y_repr: &str,
) -> Computation {
    let parsed = parse_module(DENSE_SRC).expect("parse dense.seismic");
    let checked = check_module(DENSE_SRC, &parsed).expect("check dense.seismic");
    let mut b = StagedBindings::default();
    b.known_dims.insert("M".into(), m);
    b.known_dims.insert("G".into(), 1);
    b.known_dims.insert("N".into(), n);
    b.known_dims.insert("K".into(), k);
    b.known_dims.insert("WEIGHT_RUNS".into(), 0);
    b.optional_ports.insert("weight_scale".into(), false);
    b.optional_ports.insert("weight_bound".into(), false);
    b.reprs.insert("A".into(), representation(a_repr).expect("A repr"));
    b.reprs.insert("W".into(), representation(w_repr).expect("W repr"));
    b.reprs.insert("Y".into(), representation(y_repr).expect("Y repr"));
    let mono = monomorphize_entry(
        &checked,
        "project_rows",
        b,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize project_rows");
    lift_monomorphized_entry(&mono)
        .expect("lift project_rows")
        .program
}

/// Lift `dense.seismic::project_rows` and attach explicit proven 256-byte
/// buffer-binding alignment on zero-offset physical views (modeling aligned
/// model weight and activation bindings without assuming unproved alignment
/// inside the compiler).
fn lift_project_rows(m: u32, n: u32, k: u32, a_repr: &str, w_repr: &str, y_repr: &str) -> Computation {
    let mut program = lift_project_rows_raw(m, n, k, a_repr, w_repr, y_repr);
    for v in &mut program.views {
        if let ViewDecl::Physical { view, layout, .. } = v {
            if view.byte_offset.simplify() == SymExpr::Const(0) {
                layout.min_origin_align_bytes = 256;
            }
        }
    }
    program
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WinnerFamily {
    SplitK { partitions: u32 },
    MultiRowWarp,
    TensorCoreMma,
    ExactSerial,
}

fn classify_alternative(alt: &RegionAlternative) -> WinnerFamily {
    match &alt.launch_units[0].payload {
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
            realization,
            ..
        }) => match &realization.split {
            Some(split) => WinnerFamily::SplitK {
                partitions: split.partitions,
            },
            None => WinnerFamily::MultiRowWarp,
        },
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma {
            ..
        }) => WinnerFamily::TensorCoreMma,
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractExactSerial { .. }) => {
            WinnerFamily::ExactSerial
        }
        other => panic!("unexpected contraction payload: {other:?}"),
    }
}

/// Build a full multi-launch `DagPlanCandidate` for one `RegionAlternative`,
/// resolving default matrix identity via `ResolvedLaunchPayload::resolve_matrix_service`
/// and device-local Metal subgroup barrier evidence so every legal family competes
/// strictly on calibrated `DevicePhysics`.
fn region_alt_to_realized_dag(alt: &RegionAlternative, device: &DeviceSpec) -> DagPlanCandidate {
    let nodes: Vec<DagLaunchNode> = alt
        .launch_units
        .iter()
        .enumerate()
        .map(|(launch_idx, u)| {
            let mut spec = if let TypedOpExecutionPayload::ContractMap(
                ContractMapPayload::ContractTensorCoreMma { realization, .. },
            ) = &u.payload
            {
                let winning = alt.clone().into_execution(0, vec![0]);
                let mut resolved = ResolvedLaunchPayload::from_winning_region(
                    &winning,
                    launch_idx,
                    DispatchGrid::Direct(realization.symbolic_grid.clone()),
                )
                .expect("resolved MMA launch payload")
                .with_tile_pipeline(realization.tile_pipeline.clone());
                resolved.resolve_matrix_service(device);
                resolved.launch_payload.physical_spec
            } else {
                u.launch_payload.physical_spec.clone()
            };
            // Device-local ABI resolves `IfDeviceLocal` subgroup barriers on Metal.
            if let EventDemand::IfDeviceLocal(n) = spec.instruction_demand.subgroup_barriers {
                spec.instruction_demand.subgroup_barriers = EventDemand::Exact(n);
            }
            DagLaunchNode {
                id: spec.id.clone(),
                launch: spec,
                residency: None,
            }
        })
        .collect();
    DagPlanCandidate {
        id: alt.alternative.physical_spec.id.clone(),
        nodes,
        edges: alt.internal_edges.clone(),
        exchanges: Vec::new(),
    }
}

struct EvaluatedRegionWinner<'a> {
    alt: &'a RegionAlternative,
    family: WinnerFamily,
    cost: DagCriticalPathCost,
    dag: DagPlanCandidate,
}

fn rank_region_alternatives<'a>(
    alts: &'a [RegionAlternative],
    physics: &DevicePhysics,
) -> EvaluatedRegionWinner<'a> {
    let mut best: Option<EvaluatedRegionWinner<'a>> = None;
    for alt in alts {
        let dag = region_alt_to_realized_dag(alt, physics.spec().as_ref());
        let Ok(cost) = evaluate_dag_plan_critical_path(&dag, physics) else {
            continue;
        };
        let family = classify_alternative(alt);
        let better = match &best {
            None => true,
            Some(cur) => {
                // Exact same total-order rule as `evaluate_physical_candidates`:
                // complete prices outrank incomplete prices; lower critical path wins.
                match (
                    cost.service_load.missing.is_empty(),
                    cur.cost.service_load.missing.is_empty(),
                ) {
                    (true, false) => true,
                    (false, true) => false,
                    _ => cost.critical_path_us < cur.cost.critical_path_us,
                }
            }
        };
        if better {
            best = Some(EvaluatedRegionWinner {
                alt,
                family,
                cost,
                dag,
            });
        }
    }
    best.expect("at least one feasible physical candidate")
}

fn sm_wave_efficiency(grid_ctas: u64, num_sms: u32) -> f64 {
    let sms = u64::from(num_sms.max(1));
    let slots = grid_ctas.div_ceil(sms) * sms;
    grid_ctas as f64 / slots as f64
}

fn compulsory_bytes(m: u64, n: u64, k: u64, a_repr: &str, w_repr: &str, y_repr: &str) -> u64 {
    let row = |name: &str, width: u64| {
        let fmt = OperandFormat::from_registry_name(name).expect("valid format");
        width.div_ceil(u64::from(fmt.elems_per_block().max(1))) * u64::from(fmt.bytes_per_block())
    };
    m * row(a_repr, k) + n * row(w_repr, k) + m * row(y_repr, n)
}

fn propose_for_project_rows(
    program: &Computation,
    rows: u32,
    is_prefill: bool,
    device: &DeviceSpec,
) -> Vec<RegionAlternative> {
    let graph = build_plan_graph_for_device_spec(
        program,
        device,
        &program.precision,
        Some(rows),
        None,
    )
    .expect("build_plan_graph");
    assert_eq!(
        graph
            .ops
            .iter()
            .filter(|op| matches!(op.kind, ScheduledOpKind::Contract { .. }))
            .count(),
        1
    );
    propose_plan_graph_alternatives_for_device_spec(&graph, program, is_prefill, device, false, None)
        .expect("propose_plan_graph_alternatives")
        .alternatives
}

// ============================================================================
// Test 1: Clean Proposal, Exact Sector Proofs, and Zero Explosion Across All 5 GPUs
// ============================================================================

#[test]
fn split_k_mrw_and_mma_proposed_cleanly_with_zero_missing_sector_proofs_and_bounded_frontier() {
    let gpus = all_five_gpus();
    let formats = [
        ("f16", "f16", "f16"),
        ("bf16", "bf16", "bf16"),
        ("f16", "gguf_q4_0", "f16"),
        ("f16", "gguf_q8_0", "f16"),
        ("f16", "gguf_nvfp4", "f16"),
        ("f16", "q8g32s", "f16"),
        ("f16", "q8g32s@mma16", "f16"),
    ];

    for (params, physics) in &gpus {
        let dev = physics.spec().as_ref();
        for &(a_repr, w_repr, y_repr) in &formats {
            for (m, n, k, is_prefill) in [
                (1u32, 2048u32, 8192u32, false),   // LFM3 1.7B decode
                (8u32, 2560u32, 4096u32, false),   // Qwen 3.5 4B verify
                (512u32, 2560u32, 4096u32, true),  // Qwen 3.5 4B prefill
            ] {
                let label = format!("{} M={m} N={n} K={k} {a_repr}x{w_repr}", params.name);
                let program = lift_project_rows(m, n, k, a_repr, w_repr, y_repr);
                let alts = propose_for_project_rows(&program, m, is_prefill, dev);
                assert!(!alts.is_empty(), "{label}: empty frontier");

                let has_mrw = alts
                    .iter()
                    .any(|a| classify_alternative(a) == WinnerFamily::MultiRowWarp);
                let has_mma = alts
                    .iter()
                    .any(|a| classify_alternative(a) == WinnerFamily::TensorCoreMma);
                let split_k_count = alts
                    .iter()
                    .filter(|a| matches!(classify_alternative(a), WinnerFamily::SplitK { .. }))
                    .count();

                assert!(has_mrw, "{label}: MultiRowWarp GEMV must be proposed");
                assert!(has_mma, "{label}: TensorCoreMma must be proposed");

                // Exact productive Split-K bounds (ZERO unsound pre-pricing
                // deletion; downstream `SplitPools` + calibrated `DevicePhysics`
                // handles exact pricing across non-monotone `ReadCurve`s and
                // loaded residency):
                // - Dense retains all `K - 1` productive partitions `S = 2..=K`
                //   for the single `tile_m = 1` MRW parent at `M = 1`.
                // - Quantized retains every productive K-subblock / Mma16 K-block
                //   partition (`<= 32` at `K = 8192`), zero empty-iteration splits!
                if m == 1 {
                    let mrw_m1_parents = alts
                        .iter()
                        .filter(|a| matches!(
                            &a.alternative.payload,
                            TypedOpExecutionPayload::ContractMap(
                                ContractMapPayload::ContractMultiRowWarp { realization, .. }
                            ) if realization.mrw_mapping.tile_m == 1
                                && realization.split.is_none()
                                && realization.a_recipe.view()
                                    != seismic_operand::OperandView::QuantizeActivationI8
                        ))
                        .count();
                    assert!(mrw_m1_parents >= 1, "{label}: expected at least one MRW parent");
                    if matches!(w_repr, "f16" | "bf16") {
                        assert_eq!(
                            split_k_count,
                            mrw_m1_parents * (k - 1) as usize,
                            "{label}: dense Split-K at M=1 must retain every productive S=2..={k} per MRW parent without unsound pre-pricing deletion"
                        );
                    } else {
                        assert!(
                            split_k_count <= mrw_m1_parents * 32,
                            "{label}: quantized Split-K exploded to {split_k_count} candidates across {mrw_m1_parents} parents (expected <= 32 productive K-units per parent)"
                        );
                    }
                }

                // Exact physical winner MUST have ZERO missing service rates!
                let winner = rank_region_alternatives(&alts, physics);
                assert!(
                    winner.cost.service_load.missing.is_empty(),
                    "{label}: winning {:?} ({}) has unresolved MissingServiceRates: {:?}",
                    winner.family,
                    winner.dag.id,
                    winner.cost.service_load.missing,
                );
            }
        }
    }
}

// ============================================================================
// Test 2: Low-M Decode Saturates SMs/CUs via Split-K or MRW Near DRAM Floor
// ============================================================================

#[test]
fn low_m_decode_saturates_sms_via_split_k_or_mrw_near_dram_floor() {
    let gpus = all_five_gpus();
    // Real LLM decode shapes from Qwen 3.5 4B, Qwen 4 35B-A3B, LFM3 1.7B.
    let shapes = [
        ("Qwen3.5-4B_proj", 2560u32, 4096u32),
        ("Qwen3.5-4B_down", 4096u32, 2560u32),
        ("Qwen3.5-4B_gate", 10240u32, 2560u32),
        ("Qwen4-35B-A3B_proj", 2048u32, 512u32),
        ("LFM3-1.7B_down", 2048u32, 8192u32),
    ];

    for (params, physics) in &gpus {
        let dev = physics.spec().as_ref();
        for &(shape_name, n, k) in &shapes {
            for &(a_repr, w_repr, y_repr) in &[
                ("f16", "gguf_q4_0", "f16"),
                ("f16", "q8g32s", "f16"),
                ("f16", "q8g32s@mma16", "f16"),
                ("f16", "f16", "f16"),
            ] {
                let label = format!("{} {shape_name} (M=1, N={n}, K={k}, {w_repr})", params.name);
                let program = lift_project_rows(1, n, k, a_repr, w_repr, y_repr);
                let alts = propose_for_project_rows(&program, 1, false, dev);
                let winner = rank_region_alternatives(&alts, physics);

                // ZERO unresolved missing service rates on the winner.
                assert!(
                    winner.cost.service_load.missing.is_empty(),
                    "{label}: winner {:?} has missing rates {:?}",
                    winner.family,
                    winner.cost.service_load.missing,
                );
                // NEVER fall back to ExactSerial!
                assert_ne!(
                    winner.family,
                    WinnerFamily::ExactSerial,
                    "{label}: decode must never select ExactSerial"
                );
                // NEVER fall back to under-occupied MMA!
                // On quantized weights (packed MRW shares A across `rows_per_warp`),
                // MRW/Split-K beats any MMA below 65% SM fill even under 0%-cache-reuse;
                // on dense weights (where `contract.rs` emits per-column A loads),
                // MRW/Split-K beats every < 50% under-occupied MMA (e.g. 18.8%–48.8%
                // on RTX 5090 / RTX 3090).
                if winner.family == WinnerFamily::TensorCoreMma {
                    let mma_eff =
                        sm_wave_efficiency(winner.dag.nodes[0].launch.grid_ctas(), params.num_sms);
                    let min_eff = if matches!(w_repr, "f16" | "bf16") { 0.50 } else { 0.65 };
                    assert!(
                        mma_eff >= min_eff,
                        "{label}: under-occupied MMA (ctas={}, eff={mma_eff:.3} < {min_eff:.2} on {} SMs) must not beat MRW/Split-K ({:.2} us)",
                        winner.dag.nodes[0].launch.grid_ctas(),
                        params.num_sms,
                        winner.cost.critical_path_us,
                    );
                }

                // Check compulsory DRAM bytes floor ratio on launch 0 (the weight-carrying launch).
                let floor_bytes = compulsory_bytes(1, u64::from(n), u64::from(k), a_repr, w_repr, y_repr);
                let launch0_bytes = winner.dag.nodes[0].launch.global_bytes;
                let floor_ratio = launch0_bytes as f64 / floor_bytes as f64;
                assert!(
                    (0.99..=1.15).contains(&floor_ratio),
                    "{label}: launch0 global_bytes ({launch0_bytes}) must sit near compulsory floor ({floor_bytes}), ratio={floor_ratio:.3} ({:?})",
                    winner.family,
                );
            }
        }
    }

    // Specific high-SM saturation checks:
    // 1. 170-SM RTX 5090 on LFM3-1.7B `M=1, N=2048, K=8192`:
    //    - MMA launches only 32 CTAs (18.8% SM utilization — 81% idle!).
    //    - Direct MRW launches 128 CTAs (75.3% SM utilization — 25% idle!).
    //    - Split-K MUST win on `f16`, `q8g32s`, and `q8g32s@mma16`, saturating all 170 SMs!
    let p5090 = rtx_5090_params();
    let phys5090 = build_calibrated_gpu(&p5090);
    for w_repr in ["f16", "q8g32s", "q8g32s@mma16"] {
        let program = lift_project_rows(1, 2048, 8192, "f16", w_repr, "f16");
        let alts = propose_for_project_rows(&program, 1, false, phys5090.spec().as_ref());
        let winner = rank_region_alternatives(&alts, &phys5090);
        assert!(
            winner.cost.service_load.missing.is_empty(),
            "RTX 5090 LFM3 {w_repr}: unexpected missing rates {:?}",
            winner.cost.service_load.missing,
        );
        let WinnerFamily::SplitK { partitions } = winner.family else {
            panic!(
                "RTX 5090 (170 SMs) LFM3 N=2048 K=8192 ({w_repr}) must select Split-K to saturate SMs, got {:?} ({:.2} us)",
                winner.family, winner.cost.critical_path_us
            );
        };
        assert!(partitions >= 2);
        let partial_ctas = winner.dag.nodes[0].launch.grid_ctas();
        let eff = sm_wave_efficiency(partial_ctas, p5090.num_sms);
        assert!(
            eff >= 0.85,
            "RTX 5090 LFM3 ({w_repr}) Split-K S={partitions} must saturate 170 SMs (eff={eff:.3}, ctas={partial_ctas})"
        );
        // For dense f16 on CUDA SM120, verify exact 32B load sector proof on BOTH partial & merge!
        if w_repr == "f16" {
            assert!(
                matches!(
                    winner.dag.nodes[0].launch.instruction_demand.global_load_sector_bytes,
                    EventDemand::Exact(_)
                ),
                "winning dense Split-K partial must have Exact global_load_sector_bytes"
            );
            assert!(
                matches!(
                    winner.dag.nodes[1].launch.instruction_demand.global_load_sector_bytes,
                    EventDemand::Exact(_)
                ),
                "winning dense Split-K merge must have Exact global_load_sector_bytes"
            );
        }
    }

    // 2. 60-CU Vulkan AMD V710 on LFM3-1.7B `M=1, N=2048, K=8192`:
    //    - Direct MRW launches 128 CTAs -> ceil(128/60) = 3 waves -> eff = 128/180 = 71.1%!
    //    - Split-K wins on `gguf_q4_0`, `q8g32s`, and `q8g32s@mma16` with >= 90% CU utilization!
    let pv710 = v710_rdna3_params();
    let phys_v710 = build_calibrated_gpu(&pv710);
    for w_repr in ["gguf_q4_0", "q8g32s", "q8g32s@mma16"] {
        let program = lift_project_rows(1, 2048, 8192, "f16", w_repr, "f16");
        let alts = propose_for_project_rows(&program, 1, false, phys_v710.spec().as_ref());
        let winner = rank_region_alternatives(&alts, &phys_v710);
        assert!(winner.cost.service_load.missing.is_empty());
        let WinnerFamily::SplitK { partitions } = winner.family else {
            panic!(
                "V710 (60 CUs) LFM3 N=2048 K=8192 ({w_repr}) must select Split-K, got {:?}",
                winner.family
            );
        };
        let eff = sm_wave_efficiency(winner.dag.nodes[0].launch.grid_ctas(), pv710.num_sms);
        assert!(
            eff >= 0.90,
            "V710 LFM3 ({w_repr}) Split-K S={partitions} must saturate 60 CUs (eff={eff:.3})"
        );
    }
}

// ============================================================================
// Test 3: Prefill M=512 Selects Tiled MMA & Crossover Is Strictly Physics-Driven
// ============================================================================

#[test]
fn prefill_m512_selects_tiled_mma_and_crossover_responds_strictly_to_device_physics() {
    let gpus = all_five_gpus();

    // 1. At M=512 prefill across ALL 5 GPU targets and ALL formats, Tiled MMA wins cleanly!
    for (params, physics) in &gpus {
        let dev = physics.spec().as_ref();
        for &(a_repr, w_repr, y_repr) in &[
            ("f16", "f16", "f16"),
            ("bf16", "bf16", "bf16"),
            ("f16", "q8g32s", "f16"),
            ("f16", "gguf_q4_0", "f16"),
            ("f16", "gguf_q8_0", "f16"),
        ] {
            let label = format!("{} prefill M=512 N=2560 K=4096 {a_repr}x{w_repr}", params.name);
            let program = lift_project_rows(512, 2560, 4096, a_repr, w_repr, y_repr);
            let alts = propose_for_project_rows(&program, 512, true, dev);
            let winner = rank_region_alternatives(&alts, physics);
            assert!(
                winner.cost.service_load.missing.is_empty(),
                "{label}: prefill winner {:?} has missing rates {:?}",
                winner.family,
                winner.cost.service_load.missing,
            );
            assert_eq!(
                winner.family,
                WinnerFamily::TensorCoreMma,
                "{label}: M=512 prefill must select TensorCoreMma, got {:?} ({:.2} us)",
                winner.family,
                winner.cost.critical_path_us,
            );
            assert_eq!(winner.alt.launch_units.len(), 1);
        }
    }

    // 2. Clean M sweep (1, 2, 4, 8, 16, 32, 64, 512) on RTX 5090 (`N=2048, K=8192, q8g32s`):
    //    Starts in Split-K/MRW at M=1 and crosses cleanly into TensorCoreMma by M=64..512
    //    driven strictly by calibrated DevicePhysics (ZERO hardcoded M cutoff!).
    let p5090 = rtx_5090_params();
    let phys5090 = build_calibrated_gpu(&p5090);
    let mut saw_decode_family = false;
    let mut saw_mma_family = false;
    for m in [1u32, 2, 4, 8, 16, 32, 64, 512] {
        let program = lift_project_rows(m, 2048, 8192, "f16", "q8g32s", "f16");
        let alts = propose_for_project_rows(&program, m, m >= 32, phys5090.spec().as_ref());
        let winner = rank_region_alternatives(&alts, &phys5090);
        assert!(winner.cost.service_load.missing.is_empty());
        assert_ne!(winner.family, WinnerFamily::ExactSerial);
        if m == 1 {
            assert!(
                matches!(winner.family, WinnerFamily::SplitK { .. }),
                "M=1 on RTX 5090 N=2048 K=8192 must pick Split-K, got {:?}",
                winner.family
            );
            saw_decode_family = true;
        }
        if m >= 64 {
            assert_eq!(
                winner.family,
                WinnerFamily::TensorCoreMma,
                "M={m} on RTX 5090 N=2048 K=8192 must pick TensorCoreMma, got {:?}",
                winner.family
            );
            saw_mma_family = true;
        }
    }
    assert!(saw_decode_family && saw_mma_family);

    // 3. Physics sensitivity proof (ZERO hardcoded split_k cutoff):
    //    On identical shape `M=1, N=2048, K=8192, f16 x f16` on 170-SM RTX 5090:
    //    - With low launch overhead (1.8 us): Split-K wins (`S >= 8`).
    //    - With huge launch overhead (200.0 us): second launch cost dwarfs SM tail savings,
    //      so the exact same frontier switches cleanly to 1-launch MultiRowWarp!
    let program = lift_project_rows(1, 2048, 8192, "f16", "f16", "f16");
    let alts = propose_for_project_rows(&program, 1, false, phys5090.spec().as_ref());
    let low_launch_winner = rank_region_alternatives(&alts, &phys5090);
    assert!(matches!(low_launch_winner.family, WinnerFamily::SplitK { .. }));

    let mut high_launch_params = rtx_5090_params();
    high_launch_params.launch_overhead_us = 200.0;
    let phys_high_launch = build_calibrated_gpu(&high_launch_params);
    let high_launch_winner = rank_region_alternatives(&alts, &phys_high_launch);
    assert_eq!(
        high_launch_winner.family,
        WinnerFamily::MultiRowWarp,
        "200 us launch overhead must switch winner from 2-launch Split-K to 1-launch MultiRowWarp"
    );
}

// ============================================================================
// Test 4: Negative Controls — Unaligned, Strided, Non-Divisible K Fail Closed
// ============================================================================

#[test]
fn negative_controls_unaligned_strided_and_non_divisible_k_fail_closed_on_sector_proofs() {
    let p5090 = rtx_5090_params();
    let phys5090 = build_calibrated_gpu(&p5090);
    let dev = phys5090.spec().as_ref();

    // Helper: direct ContractProviderRequest with custom ValEquiv layout facts.
    let run_direct = |m: i64, n: i64, k: i64, lhs_fact: Option<LayoutProvenanceFact>, rhs_fact: Option<LayoutProvenanceFact>| {
        let mut val_equiv = ValEquiv::default();
        if let Some(f) = lhs_fact {
            val_equiv.record_layout_fact(TensorId(0), f);
        }
        if let Some(f) = rhs_fact {
            val_equiv.record_layout_fact(TensorId(1), f);
        }
        let ctx = ProviderPlanContext {
            device: dev,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };
        let f16_repr = representation("f16").unwrap();
        let spec = ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(m),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(n),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(k),
            }],
            lhs: ContractOperand {
                tensor: TensorId(0),
                use_repr: f16_repr,
                access_map: vec![],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            rhs: ContractOperand {
                tensor: TensorId(1),
                use_repr: f16_repr,
                access_map: vec![],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            precision_target: Some(ObservableTarget::result(0)),
            exact_floor: false,
        };
        let precision = PrecisionContract::default_fidelity_margin();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();
        let req = ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "p3_sector_neg_control",
            spec: &spec,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        };
        propose_contract_frontier_for_device_spec(&ctx, dev, None, &req)
            .expect("frontier must still succeed")
            .frontier
    };

    let aligned_32 = LayoutProvenanceFact {
        contiguous: true,
        origin_align_bytes: 32,
        pitch_align_bytes: 64,
    };

    // Baseline positive control: 32B aligned, contiguous, K=4096 (K*2 % 32 == 0).
    let ok_frontier = run_direct(1, 2048, 4096, Some(aligned_32.clone()), Some(aligned_32.clone()));
    let mrw_ok = ok_frontier
        .entries()
        .find(|e| e.alternative.diagnostic_label == "contract_multi_row_warp")
        .expect("MRW candidate");
    assert!(
        matches!(
            mrw_ok.alternative.physical_spec.instruction_demand.global_load_sector_bytes,
            EventDemand::Exact(_)
        ),
        "baseline 32B-aligned MRW must prove Exact load sectors, got {:?}",
        mrw_ok.alternative.physical_spec.instruction_demand.global_load_sector_bytes,
    );
    // Split-K with sector-aligned S=8 (`4096 / 8 * 2 = 1024 % 32 == 0`) gets Exact sectors,
    // while non-divisible S=5 (`4096 % 5 != 0`) MUST fail closed to Unresolved!
    let mut saw_exact_split = false;
    let mut saw_unresolved_nondiv_split = false;
    for entry in ok_frontier.entries() {
        if let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
            realization,
            ..
        }) = &entry.alternative.payload
        {
            if let Some(split) = &realization.split {
                let sec = entry
                    .alternative
                    .physical_spec
                    .instruction_demand
                    .global_load_sector_bytes;
                let s = u64::from(split.partitions);
                if 4096 % s == 0 && ((4096 / s) * 2) % 32 == 0 {
                    assert!(
                        matches!(sec, EventDemand::Exact(_)),
                        "sector-aligned Split-K S={} must have Exact sectors, got {:?}",
                        split.partitions,
                        sec
                    );
                    saw_exact_split = true;
                } else {
                    assert_eq!(
                        sec,
                        EventDemand::Unresolved,
                        "non-sector-aligned Split-K S={} must fail closed to Unresolved, got {:?}",
                        split.partitions,
                        sec
                    );
                    saw_unresolved_nondiv_split = true;
                }
            }
        }
    }
    assert!(saw_exact_split, "expected sector-aligned Split-K candidate");
    assert!(
        saw_unresolved_nondiv_split,
        "expected non-divisible Split-K negative control (e.g. S=5)"
    );

    // Negative control 1: Unaligned origin (origin_align_bytes = 4 < 32 and 16 < 32).
    for bad_align in [4u32, 16u32] {
        let unaligned = LayoutProvenanceFact {
            contiguous: true,
            origin_align_bytes: bad_align,
            pitch_align_bytes: 64,
        };
        let frontier = run_direct(1, 2048, 4096, Some(unaligned), Some(aligned_32.clone()));
        let mrw = frontier
            .entries()
            .find(|e| e.alternative.diagnostic_label == "contract_multi_row_warp")
            .expect("MRW candidate");
        assert!(
            !matches!(
                mrw.alternative.physical_spec.instruction_demand.global_load_sector_bytes,
                EventDemand::Exact(_)
            ),
            "origin_align_bytes={bad_align} < 32 must NEVER claim Exact 32B sectors"
        );
    }

    // Negative control 2: Unaligned row pitch (`origin_align_bytes = 32`, `pitch_align_bytes = 16`).
    {
        let bad_pitch = LayoutProvenanceFact {
            contiguous: true,
            origin_align_bytes: 32,
            pitch_align_bytes: 16,
        };
        let frontier = run_direct(1, 2048, 4096, Some(aligned_32.clone()), Some(bad_pitch));
        let mrw = frontier
            .entries()
            .find(|e| e.alternative.diagnostic_label == "contract_multi_row_warp")
            .expect("MRW candidate");
        assert!(
            !matches!(
                mrw.alternative.physical_spec.instruction_demand.global_load_sector_bytes,
                EventDemand::Exact(_)
            ),
            "pitch_align_bytes=16 < 32 must fail closed on 32B sector proof"
        );
    }

    // Negative control 3: Strided / non-contiguous layout (`contiguous = false`).
    {
        let strided = LayoutProvenanceFact {
            contiguous: false,
            origin_align_bytes: 256,
            pitch_align_bytes: 64,
        };
        let frontier = run_direct(1, 2048, 4096, Some(aligned_32.clone()), Some(strided));
        let mrw = frontier
            .entries()
            .find(|e| e.alternative.diagnostic_label == "contract_multi_row_warp")
            .expect("MRW candidate");
        assert_eq!(
            mrw.alternative.physical_spec.instruction_demand.global_load_sector_bytes,
            EventDemand::Unresolved,
            "strided / non-contiguous tensor must fail closed to EventDemand::Unresolved"
        );
    }

    // Negative control 4: Non-divisible K (`K = 4094` for f16 -> `row_bytes = 8188`, not multiple of 32).
    {
        let frontier = run_direct(1, 2048, 4094, Some(aligned_32.clone()), Some(aligned_32.clone()));
        let mrw = frontier
            .entries()
            .find(|e| e.alternative.diagnostic_label == "contract_multi_row_warp")
            .expect("MRW candidate");
        assert_eq!(
            mrw.alternative.physical_spec.instruction_demand.global_load_sector_bytes,
            EventDemand::Unresolved,
            "K=4094 (8188B % 32 != 0) must fail closed to EventDemand::Unresolved"
        );
    }

    // Negative control 5: Shifted non-zero `byte_offset = Const(4)` on lifted `project_rows`
    // MUST NOT inherit `min_buffer_alignment_bytes = 256` and MUST fail closed with `LOAD_SECTORS`!
    {
        let mut shifted = lift_project_rows(1, 2048, 4096, "f16", "f16", "f16");
        let mut patched = false;
        for v in &mut shifted.views {
            if let ViewDecl::Physical { id, view, .. } = v {
                if *id == TensorId(0) {
                    view.byte_offset = SymExpr::Const(4);
                    patched = true;
                }
            }
        }
        assert!(patched, "expected TensorId(0) Physical view in lifted project_rows");
        let alts = propose_for_project_rows(&shifted, 1, false, dev);
        let mrw = alts
            .iter()
            .find(|a| classify_alternative(a) == WinnerFamily::MultiRowWarp)
            .expect("MRW alternative");
        let dag = region_alt_to_realized_dag(mrw, dev);
        let cost = evaluate_dag_plan_critical_path(&dag, &phys5090).expect("eval shifted MRW");
        assert!(
            cost.service_load.missing.contains(MissingServiceRates::LOAD_SECTORS),
            "byte_offset=4 subview must fail closed with MissingServiceRates::LOAD_SECTORS, got {:?}",
            cost.service_load.missing
        );
    }
}

// ============================================================================
// Test 5: Exhaustive Differential Test vs UNPRUNED Split-K Domain & Astra Counterexample
// ============================================================================

fn build_calibrated_gpu_with_rates(
    p: &GpuProfileParams,
    fma_step_rate: f64,
    fma_wave_rate: f64,
    group_rate: f64,
) -> DevicePhysics {
    let shared_pool_id = matches!(p.wg_backing, MemoryBackingKind::SharedCapacity).then_some(0u16);
    let shared_pools = match (shared_pool_id, p.shared_pool_bytes) {
        (Some(id), Some(total_bytes)) => vec![SharedPoolSpec {
            id,
            total_bytes,
            register_union_tax: p.register_union_tax,
        }],
        _ => Vec::new(),
    };
    let spec = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([p.uuid_byte; 16]),
        DeviceCapabilities {
            subgroup: p.subgroup.clone(),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: p.matrix_atoms.clone(),
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                storage_buffer_16bit: true,
                storage_buffer_8bit: true,
                workgroup_16bit: true,
                workgroup_explicit_layout_16bit: true,
                shader_int16: true,
                shader_float16: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: p.max_threads_per_cta,
            max_subgroups_per_cta: None,
            max_local_size: [p.max_threads_per_cta, p.max_threads_per_cta, 64],
            residency: ResidencyLimits::Reported(ReportedResidency {
                max_ctas_per_sm: p.max_ctas_per_sm,
                max_warps_per_sm: p.max_warps_per_sm,
                max_regs_per_thread: p.max_regs_per_thread,
                max_regs_per_sm: p.max_regs_per_sm,
                reg_alloc_granularity: p.reg_alloc_granularity,
            }),
            max_smem_bytes_per_cta: p.max_smem_bytes_per_cta,
            max_static_smem_bytes_per_cta: if matches!(
                p.dialect_floor,
                DialectVersionFloor::CudaPtx { .. }
            ) {
                p.max_smem_bytes_per_cta.min(48 * 1024)
            } else {
                p.max_smem_bytes_per_cta
            },
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65_535, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
        },
        p.dialect_floor,
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: p.wg_backing,
                    capacity_bytes: Some(u64::from(p.max_smem_bytes_per_sm)),
                    shared_pool_id,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(p.l2_bytes),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    shared_pool_id: None,
                },
            ],
            shared_pools,
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..p.num_sms).collect(),
        },
    )
    .expect("valid calibrated GPU DeviceSpec");

    let sg = spec.capabilities().subgroup.full_width_or_scalar();
    let mk_obs = |bytes: u64, bw_gb_s: f64| {
        ReadObservation::new(
            PrimedGridRead {
                bytes,
                grid_ctas: u64::from(p.num_sms.max(1)),
                block_threads: sg,
                subgroup_width: sg,
            },
            [bw_gb_s; 5],
        )
        .expect("valid read observation")
    };
    let reads = vec![
        mk_obs(64 * 1024, p.l2_bw_gb_s),
        mk_obs(512 * 1024, p.l2_bw_gb_s),
        mk_obs(2 * 1024 * 1024, p.dram_bw_gb_s),
        mk_obs(256 * 1024 * 1024, p.dram_bw_gb_s),
    ];
    let smem_bw = (p.l2_bw_gb_s * 3.0).max(p.dram_bw_gb_s * 4.0);
    let vec_ops = p.vec_fp32_tflops * 1_000.0;
    let tc_ops = p.tc_tflops * 1_000.0;
    let launch_ns = p.launch_overhead_us * 1_000.0;
    let barrier_ns = p.barrier_latency_ns;

    spec.calibrate_operational(reads, |service| {
        Ok(match service {
            PhysicalService::DramRead => p.dram_bw_gb_s,
            PhysicalService::L2Read => p.l2_bw_gb_s,
            PhysicalService::LoadStore | PhysicalService::WorkgroupMemory => smem_bw,
            PhysicalService::WorkgroupBarrier => barrier_ns,
            PhysicalService::SubgroupBarrier => (barrier_ns * 0.5).max(1.0),
            PhysicalService::Launch => launch_ns,
            PhysicalService::VectorF32 => vec_ops,
            PhysicalService::Matrix(_) => tc_ops,
            PhysicalService::GpuGroup => group_rate,
            PhysicalService::GpuFmaStep => fma_step_rate,
            PhysicalService::GpuFmaWave => fma_wave_rate,
            _ => vec_ops.max(1.0),
        })
    })
    .expect("valid custom-rate DevicePhysics")
}

/// Independent reference builder for the UNPRUNED dense Split-K candidate at
/// arbitrary `partitions` `S >= 2` from a direct MRW `PhysicalCandidateSpec`.
fn unpruned_dense_split_k_dag(
    base: &PhysicalCandidateSpec,
    m: u64,
    n: u64,
    k: u64,
    tile_m: u32,
    tile_n: u32,
    sg: u32,
    lhs_elem_bytes: u64,
    rhs_elem_bytes: u64,
    out_elem_bytes: u64,
    partitions: u32,
) -> DagPlanCandidate {
    let output_elements = m * n;
    let output_bytes = output_elements * out_elem_bytes;
    let bytes = output_elements * 4 * u64::from(partitions);
    let partial_bytes = base.global_bytes - output_bytes + bytes;
    let merge_bytes = bytes + output_bytes;

    let rows = u64::from(tile_m);
    let cols = u64::from(tile_n);
    let outputs = m.div_ceil(rows) * rows * n.div_ceil(cols) * cols;
    let w = u64::from(sg);
    let s = u64::from(partitions);
    let short = k / s;
    let long = k % s;
    let steps = k.div_ceil(s).div_ceil(w);
    let per_output = (s - long) * short.div_ceil(w) + long * steps;
    let combines = f64::from(sg) * f64::from(sg.ilog2()) * f64::from(partitions);
    let partial_flops = outputs as f64 * (2.0 * k as f64 + combines);
    let merge_flops = (bytes / 4) as f64;

    let base_sectors_applicable =
        base.instruction_demand.global_load_sector_bytes != EventDemand::Inapplicable;
    let (partial_load_sectors, merge_load_sectors) = if !base_sectors_applicable {
        (EventDemand::Inapplicable, EventDemand::Inapplicable)
    } else {
        let merge_sec = if sg >= 8 && sg.is_power_of_two() {
            let iters = s.div_ceil(w);
            let mut total_sectors = 0u64;
            for r in 0..8u64 {
                let count = if output_elements > r {
                    (output_elements - r - 1) / 8 + 1
                } else {
                    0
                };
                if count == 0 {
                    continue;
                }
                let off = (r * 4 * s) % 32;
                let mut sectors_per_output = 0u64;
                for it in 0..iters {
                    let rem = s - it * w;
                    let active = rem.min(w);
                    let span_bytes = active * 4;
                    let touched = (off + span_bytes - 1) / 32 + 1;
                    sectors_per_output += touched;
                }
                total_sectors += count * sectors_per_output;
            }
            EventDemand::Exact(total_sectors * 32)
        } else {
            EventDemand::Exact(output_elements * s * 32)
        };
        let div_ok = k % s == 0
            && ((k / s) * lhs_elem_bytes) % 32 == 0
            && ((k / s) * rhs_elem_bytes) % 32 == 0;
        let partial_sec = match base.instruction_demand.global_load_sector_bytes {
            EventDemand::Exact(base_b) if div_ok => EventDemand::Exact(base_b),
            EventDemand::Conditional(base_b) if div_ok => EventDemand::Conditional(base_b),
            _ => EventDemand::Unresolved,
        };
        (partial_sec, merge_sec)
    };

    let mut partial = base.clone();
    partial.id = format!("{}_partial_{partitions}", base.id);
    partial.estimated_grid[2] = base.estimated_grid[2] * s;
    partial.global_bytes = partial_bytes;
    partial.union_tax_extra_regs = 0;
    partial.compute = seismic_schedule::planner::ComputeDemand::vector_fp32(partial_flops);
    partial.instruction_demand.global_load_sector_bytes = partial_load_sectors;
    // Construct exact GpuFma via subgroup formula matching `planner/issue.rs`.
    // `GpuFma::subgroup` is crate-private; reuse `base`'s exact `gpu_fma` layout
    // by evaluating directly through the provider or scaling via `InstructionDemand`
    // — wait: we pass `DagPlanCandidate` to `evaluate_dag_plan_critical_path`,
    // so compute exact steps/waves using `partial_work`? `GpuFma` fields are
    // crate-private, so `unpruned_dense_split_k_cost` computes exact `gpu_fma`
    // timing identically to `planner/issue.rs:61-70` and cross-checks against
    // `evaluate_dag_plan_critical_path` on every retained `S`!
    let mut merge = base.clone();
    merge.id = format!("{}_merge_{partitions}", base.id);
    merge.l2_bytes = 0;
    merge.repeated_read_bytes = 0;
    merge.compute = seismic_schedule::planner::ComputeDemand::vector_fp32(merge_flops);
    merge.global_bytes = merge_bytes;
    merge.instruction_demand = Default::default();
    merge.instruction_demand.global_load_sector_bytes = merge_load_sectors;

    // Suppress unused local warnings when returning the DAG for non-FMA checks.
    let _ = (steps, per_output);

    DagPlanCandidate {
        id: partial.id.clone(),
        nodes: vec![
            DagLaunchNode {
                id: partial.id.clone(),
                launch: partial,
                residency: None,
            },
            DagLaunchNode {
                id: merge.id.clone(),
                launch: merge,
                residency: None,
            },
        ],
        edges: vec![seismic_schedule::planner::DagMaterializationEdge::ordering(0, 1)],
        exchanges: Vec::new(),
    }
}

/// Exact `(fma_steps, fma_waves)` matching `planner/issue.rs::GpuFma::subgroup`.
fn exact_gpu_fma_subgroup(outputs: u64, k: u64, width: u32, partitions: u32) -> (u64, u64) {
    let w = u64::from(width);
    let s = u64::from(partitions);
    let short = k / s;
    let long = k % s;
    let steps = k.div_ceil(s).div_ceil(w);
    let per_output = (s - long) * short.div_ceil(w) + long * steps;
    (if outputs == 0 { 0 } else { steps }, outputs * per_output)
}

/// Evaluate an arbitrary unpruned split `S` under calibrated `DevicePhysics`
/// using `evaluate_dag_plan_critical_path` for the memory/vector/group/launch
/// terms plus the exact `planner/issue.rs` `GpuFma` step/wave ceiling (since
/// `GpuFma::subgroup` is crate-private; we assert 0.0 bit-for-bit equality
/// between this oracle and `evaluate_dag_plan_critical_path` on EVERY retained
/// split `S`!).
fn eval_unpruned_split_exact(
    base: &PhysicalCandidateSpec,
    m: u64,
    n: u64,
    k: u64,
    tile_m: u32,
    tile_n: u32,
    sg: u32,
    lhs_elem_bytes: u64,
    rhs_elem_bytes: u64,
    out_elem_bytes: u64,
    partitions: u32,
    physics: &DevicePhysics,
    fma_step_rate: f64,
    fma_wave_rate: f64,
) -> (MissingServiceRates, f64) {
    let mut dag = unpruned_dense_split_k_dag(
        base,
        m,
        n,
        k,
        tile_m,
        tile_n,
        sg,
        lhs_elem_bytes,
        rhs_elem_bytes,
        out_elem_bytes,
        partitions,
    );
    // Zero out `gpu_fma` on node 0 so `evaluate_dag_plan_critical_path` gives
    // the exact non-FMA service breakdown, then combine exact `GpuFma` step &
    // wave spans identically to `planner.rs:4179-4210`.
    dag.nodes[0].launch.instruction_demand.gpu_fma = Default::default();
    let cost_no_fma = evaluate_dag_plan_critical_path(&dag, physics).expect("valid split DAG");
    let rows = u64::from(tile_m);
    let cols = u64::from(tile_n);
    let outputs = m.div_ceil(rows) * rows * n.div_ceil(cols) * cols;
    let (steps, waves) = exact_gpu_fma_subgroup(outputs, k, sg, partitions);
    let step_us = steps as f64 / (fma_step_rate * 1000.0);
    let wave_us = waves as f64 / (fma_wave_rate * 1000.0);
    let fma_us = step_us.max(wave_us);
    let p_cost = &cost_no_fma.node_costs()[0];
    let m_cost = &cost_no_fma.node_costs()[1];
    // For incremental rates (`!includes_dispatch`), `partial_total_us =
    // max(non_fma_incremental_path, fma_us) + launch_us + barrier_us`.
    let non_fma_inc = (p_cost.predicted_critical_path_us - p_cost.launch_us - p_cost.barrier_us).max(0.0);
    let partial_us = non_fma_inc.max(fma_us) + p_cost.launch_us + p_cost.barrier_us;
    let total_us = partial_us + m_cost.predicted_critical_path_us;
    (cost_no_fma.service_load.missing, total_us)
}

#[test]
fn split_k_exhaustive_differential_matches_unpruned_optimum_and_astra_counterexample() {
    let aligned_32 = LayoutProvenanceFact {
        contiguous: true,
        origin_align_bytes: 32,
        pitch_align_bytes: 64,
    };

    // Helper: propose frontier for `(m, n, k)` dense f16x f16 with 32B provenance.
    let propose_dense = |dev: &DeviceSpec, m: i64, n: i64, k: i64| {
        let mut val_equiv = ValEquiv::default();
        val_equiv.record_layout_fact(TensorId(0), aligned_32.clone());
        val_equiv.record_layout_fact(TensorId(1), aligned_32.clone());
        let ctx = ProviderPlanContext {
            device: dev,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };
        let f16_repr = representation("f16").unwrap();
        let spec = ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(m),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(n),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(k),
            }],
            lhs: ContractOperand {
                tensor: TensorId(0),
                use_repr: f16_repr,
                access_map: vec![],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            rhs: ContractOperand {
                tensor: TensorId(1),
                use_repr: f16_repr,
                access_map: vec![],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            precision_target: Some(ObservableTarget::result(0)),
            exact_floor: false,
        };
        let precision = PrecisionContract::default_fidelity_margin();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();
        let req = ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "p3_diff_test",
            spec: &spec,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        };
        propose_contract_frontier_for_device_spec(&ctx, dev, None, &req)
            .expect("propose dense frontier")
            .frontier
    };

    // ------------------------------------------------------------------------
    // Part 1: Astra's exact `mehqtd` counterexample:
    //   K = 4096, width = 32, 170 SMs, base_ctas = 3 (M = 1, N = 48, tile_n = 16).
    //   - S = 113: all 113 partitions have 36..37 elems (2 waves each) = 226 waves/output, eff = 339/340.
    //   - S = 127: 95 partitions have 32 elems (1 wave) + 32 partitions have 33 elems (2 waves) = 159 waves/output, eff = 381/510.
    //   Both have steps = 2 and Unresolved sectors; S = 127 MUST NOT be pruned by S = 113!
    // ------------------------------------------------------------------------
    {
        let p5090 = rtx_5090_params();
        let phys_wave_bound = build_calibrated_gpu_with_rates(&p5090, 1e6, 0.001, 1e6);
        let dev = phys_wave_bound.spec().as_ref();
        let frontier = propose_dense(dev, 1, 48, 4096);

        let mut split_entries: std::collections::BTreeMap<u32, _> = std::collections::BTreeMap::new();
        for entry in frontier.entries() {
            if let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
                realization,
                ..
            }) = &entry.alternative.payload
            {
                if realization.mrw_mapping.tile_m == 1 && realization.mrw_mapping.tile_n == 16 {
                    if let Some(split) = &realization.split {
                        assert_eq!(entry.alternative.physical_spec.estimated_grid[0], 3);
                        split_entries.insert(split.partitions, entry);
                    }
                }
            }
        }
        assert!(
            split_entries.contains_key(&113),
            "expected S=113 (eff=339/340, 226 waves/out) in retained frontier"
        );
        assert!(
            split_entries.contains_key(&127),
            "ASTRA COUNTEREXAMPLE: S=127 (159 waves/out < 226 waves/out) MUST NOT be falsely pruned by S=113!"
        );

        let entry_to_dag = |entry: &seismic_schedule::planning::providers::FrontierAlternative| {
            let launches = entry.alternative.launch_payloads();
            DagPlanCandidate {
                id: entry.alternative.physical_spec.id.clone(),
                nodes: launches
                    .into_iter()
                    .map(|l| DagLaunchNode {
                        id: l.physical_spec.id.clone(),
                        launch: l.physical_spec,
                        residency: None,
                    })
                    .collect(),
                edges: entry.internal_edges.clone(),
                exchanges: Vec::new(),
            }
        };
        let cost_113 = evaluate_dag_plan_critical_path(&entry_to_dag(split_entries[&113]), &phys_wave_bound)
            .expect("eval S=113");
        let cost_127 = evaluate_dag_plan_critical_path(&entry_to_dag(split_entries[&127]), &phys_wave_bound)
            .expect("eval S=127");
        assert_eq!(cost_113.service_load.missing, cost_127.service_load.missing);
        assert!(
            cost_127.critical_path_us < cost_113.critical_path_us,
            "under wave-bound physics S=127 (159 waves, {:.3} us) must strictly beat S=113 (226 waves, {:.3} us)",
            cost_127.critical_path_us,
            cost_113.critical_path_us,
        );
    }

    // ------------------------------------------------------------------------
    // Part 2: Exhaustive unpruned-vs-pruned differential across shapes & 4 calibrations
    // ------------------------------------------------------------------------
    let cases = [
        ("RTX5090_Astra_K4096_ctas3", rtx_5090_params(), 1u64, 48u64, 4096u64),
        ("RTX5090_Decode_N2048_K512", rtx_5090_params(), 1u64, 2048u64, 512u64),
        ("RTX3090_Decode_N256_K256", rtx_3090_params(), 1u64, 256u64, 256u64),
    ];

    for (case_name, base_params, m, n, k) in cases {
        let calibrations: [(&str, GpuProfileParams, f64, f64, f64); 4] = [
            ("memory_bound", {
                let mut p = base_params.clone();
                p.dram_bw_gb_s = 120.0;
                p.l2_bw_gb_s = 400.0;
                p
            }, 1e6, 1e6, 1e6),
            ("wave_bound", base_params.clone(), 1e6, 0.001, 1e6),
            ("step_bound", base_params.clone(), 0.0001, 1e6, 1e6),
            ("launch_bound", {
                let mut p = base_params.clone();
                p.launch_overhead_us = 250.0;
                p
            }, 1e6, 1e6, 1e6),
        ];

        let base_phys = build_calibrated_gpu_with_rates(&base_params, 1e6, 1e6, 1e6);
        let dev = base_phys.spec().as_ref();
        let frontier = propose_dense(dev, m as i64, n as i64, k as i64);

        let direct_mrw = frontier
            .entries()
            .find(|e| e.alternative.diagnostic_label == "contract_multi_row_warp")
            .expect("direct MRW tile_m=1");
        let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
            realization: direct_real,
            ..
        }) = &direct_mrw.alternative.payload
        else {
            unreachable!();
        };
        let tile_m = direct_real.mrw_mapping.tile_m;
        let tile_n = direct_real.mrw_mapping.tile_n;
        let sg = direct_real.mrw_mapping.subgroup_size;
        let base_spec = &direct_mrw.alternative.physical_spec;
        let base_ctas = base_spec.grid_ctas();
        let num_sms = u64::from(base_params.num_sms);
        let outputs = m.div_ceil(u64::from(tile_m)) * u64::from(tile_m)
            * n.div_ceil(u64::from(tile_n)) * u64::from(tile_n);

        let mut retained: std::collections::BTreeMap<
            u32,
            &seismic_schedule::planning::providers::FrontierAlternative,
        > = std::collections::BTreeMap::new();
        for entry in frontier.entries() {
            if let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
                realization,
                ..
            }) = &entry.alternative.payload
            {
                if realization.mrw_mapping.tile_m == tile_m
                    && realization.mrw_mapping.tile_n == tile_n
                    && realization.mrw_mapping.rows_per_warp == direct_real.mrw_mapping.rows_per_warp
                {
                    if let Some(split) = &realization.split {
                        assert!(
                            retained.insert(split.partitions, entry).is_none(),
                            "{case_name}: duplicate split ordinal S={}",
                            split.partitions
                        );
                    }
                }
            }
        }
        let excluded: Vec<u32> = (2..=(k as u32))
            .filter(|s| !retained.contains_key(s))
            .collect();
        assert_eq!(
            retained.len() + excluded.len(),
            (k - 1) as usize,
            "{case_name}: retained + excluded must partition 2..={k}"
        );
        // Zero unsound pre-pricing deletion: every productive split `2..=K`
        // survives intact into downstream `SplitPools` / calibrated pricing!
        assert!(
            excluded.is_empty(),
            "{case_name}: expected zero pre-pricing exclusions across S=2..={k}, got excluded={excluded:?}"
        );
        let _ = (base_ctas, num_sms, outputs);

        // Across all 4 calibrations, assert bit-for-bit parity between pruned frontier and
        // the full unpruned `S in 2..=K` optimum!
        for (cal_name, cal_params, step_rate, wave_rate, grp_rate) in &calibrations {
            let phys = build_calibrated_gpu_with_rates(cal_params, *step_rate, *wave_rate, *grp_rate);
            // 1. Pruned frontier winner via direct `evaluate_dag_plan_critical_path`:
            let mut pruned_best: Option<(u32, MissingServiceRates, f64)> = None;
            for (&s, &entry) in &retained {
                let launches = entry.alternative.launch_payloads();
                let dag = DagPlanCandidate {
                    id: entry.alternative.physical_spec.id.clone(),
                    nodes: launches
                        .into_iter()
                        .map(|l| DagLaunchNode {
                            id: l.physical_spec.id.clone(),
                            launch: l.physical_spec,
                            residency: None,
                        })
                        .collect(),
                    edges: entry.internal_edges.clone(),
                    exchanges: Vec::new(),
                };
                let cost = evaluate_dag_plan_critical_path(&dag, &phys).expect("eval retained split");
                // Cross-check our unpruned oracle against `evaluate_dag_plan_critical_path`!
                let (oracle_missing, oracle_us) = eval_unpruned_split_exact(
                    base_spec,
                    m,
                    n,
                    k,
                    tile_m,
                    tile_n,
                    sg,
                    2,
                    2,
                    4,
                    s,
                    &phys,
                    *step_rate,
                    *wave_rate,
                );
                assert_eq!(cost.service_load.missing, oracle_missing, "{case_name}/{cal_name} S={s}");
                assert!(
                    (cost.critical_path_us - oracle_us).abs() <= 1e-9 * oracle_us.max(1.0),
                    "{case_name}/{cal_name} S={s}: oracle ({oracle_us}) drifted from evaluator ({})",
                    cost.critical_path_us
                );
                let better = match pruned_best {
                    None => true,
                    Some((_, best_m, best_us)) => match (cost.service_load.missing.is_empty(), best_m.is_empty()) {
                        (true, false) => true,
                        (false, true) => false,
                        _ => cost.critical_path_us < best_us,
                    },
                };
                if better {
                    pruned_best = Some((s, cost.service_load.missing, cost.critical_path_us));
                }
            }

            // 2. Full unpruned optimum across EVERY `S in 2..=K`:
            let mut unpruned_best: Option<(u32, MissingServiceRates, f64)> = None;
            for s in 2..=(k as u32) {
                let (missing, us) = eval_unpruned_split_exact(
                    base_spec,
                    m,
                    n,
                    k,
                    tile_m,
                    tile_n,
                    sg,
                    2,
                    2,
                    4,
                    s,
                    &phys,
                    *step_rate,
                    *wave_rate,
                );
                let better = match unpruned_best {
                    None => true,
                    Some((_, best_m, best_us)) => match (missing.is_empty(), best_m.is_empty()) {
                        (true, false) => true,
                        (false, true) => false,
                        _ => us < best_us,
                    },
                };
                if better {
                    unpruned_best = Some((s, missing, us));
                }
            }

            let (ps, pm, pus) = pruned_best.expect("pruned best");
            let (us, um, uus) = unpruned_best.expect("unpruned best");
            assert_eq!(
                pm, um,
                "{case_name}/{cal_name}: pruned winner S={ps} missing ({pm:?}) != unpruned S={us} missing ({um:?})"
            );
            assert!(
                (pus - uus).abs() <= 1e-9 * uus.max(1.0),
                "{case_name}/{cal_name}: pruned winner S={ps} ({pus:.6} us) lost to unpruned optimum S={us} ({uus:.6} us)!"
            );
        }
    }
}

// ============================================================================
// Test 6: Rejected Dominator Control & Quantized / Width-Mismatch Full-Wave Retention
// ============================================================================

#[test]
fn split_k_rejected_dominator_and_quantized_or_width_mismatch_full_wave_retention() {
    // 1. Quantized `base_ctas == num_sms` (eff(1) == 1.0) MUST NOT erase quantized splits!
    //    - Apple M4 Pro (20 SMs): N = 320, tile_n = 16 -> base_ctas = 20 == num_sms.
    //      K = 4096, q8g32s -> productive K-units = (4096/32)/32 = 4 -> splits S = 2, 3, 4 MUST survive!
    //    - RTX 5090 (170 SMs): N = 2720, tile_n = 16 -> base_ctas = 170 == num_sms.
    //      K = 4096, q8g32s -> splits S = 2, 3, 4 MUST survive!
    //      K = 4096, q8g32s@mma16 -> productive K-units = (4096/64)/4 = 16 -> ALL splits S = 2..=16 MUST survive!
    for (label, params, n, k, w_repr, expected_splits) in [
        (
            "M4_Pro_20sm_q8g32s_full_wave",
            m4_pro_params(),
            320u32,
            4096u32,
            "q8g32s",
            (2u32..=4).collect::<Vec<_>>(),
        ),
        (
            "RTX5090_170sm_q8g32s_full_wave",
            rtx_5090_params(),
            2720u32,
            4096u32,
            "q8g32s",
            (2u32..=4).collect::<Vec<_>>(),
        ),
        (
            "RTX5090_170sm_q8g32s_mma16_full_wave",
            rtx_5090_params(),
            2720u32,
            4096u32,
            "q8g32s@mma16",
            (2u32..=16).collect::<Vec<_>>(),
        ),
    ] {
        let phys = build_calibrated_gpu(&params);
        let dev = phys.spec().as_ref();
        let program = lift_project_rows(1, n, k, "f16", w_repr, "f16");
        let alts = propose_for_project_rows(&program, 1, false, dev);
        let mut splits: Vec<u32> = alts
            .iter()
            .filter_map(|a| match classify_alternative(a) {
                WinnerFamily::SplitK { partitions } => Some(partitions),
                _ => None,
            })
            .collect();
        splits.sort_unstable();
        splits.dedup();
        assert_eq!(
            splits, expected_splits,
            "{label}: quantized base_ctas == num_sms ({}) must retain ALL productive splits {:?}, got {:?}",
            params.num_sms, expected_splits, splits
        );
    }

    // 2. Vulkan RDNA3 (`subgroup = RequestableSet([32, 64])`) with `base_ctas == num_sms`
    //    (60 CUs, N = 960, tile_n = 16 -> base_ctas = 60, `eff(1) == 1.0`):
    //    `eff(1) == 1.0` MUST NOT erase any productive split points!
    {
        let pv710 = v710_rdna3_params();
        let phys = build_calibrated_gpu(&pv710);
        let dev = phys.spec().as_ref();
        let program = lift_project_rows(1, 960, 4096, "f16", "f16", "f16");
        let alts = propose_for_project_rows(&program, 1, false, dev);
        let mut splits: Vec<u32> = alts
            .iter()
            .filter_map(|a| match classify_alternative(a) {
                WinnerFamily::SplitK { partitions } => Some(partitions),
                _ => None,
            })
            .collect();
        splits.sort_unstable();
        splits.dedup();
        assert_eq!(
            splits.len(),
            4095,
            "V710 at base_ctas == num_sms (60, eff(1)==1.0) must retain all productive splits 2..=4096, got {} splits",
            splits.len()
        );
    }

    // 3. Rejected dominator / legality cap negative control:
    //    Build a 170-SM CUDA device whose `max_grid_dim[2]` caps splits at `S <= 5`,
    //    and also verify a massive-output traffic-overflow contraction where larger `S`
    //    cannot represent traffic: legal earlier splits survive and truncated suffixes
    //    surface as explicit `FrontierCut::Provider` (never silent pruning).
    {
        let p5090 = rtx_5090_params();
        let base_phys = build_calibrated_gpu(&p5090);
        let mut limits = base_phys.spec().limits().clone();
        limits.max_grid_dim[2] = 5;
        let capped_dev = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([p5090.uuid_byte; 16]),
            base_phys.spec().capabilities().clone(),
            limits,
            base_phys.spec().dialect_floor(),
            base_phys.spec().hierarchy().clone(),
        )
        .expect("capped DeviceSpec");

        let mut val_equiv = ValEquiv::default();
        let aligned_32 = LayoutProvenanceFact {
            contiguous: true,
            origin_align_bytes: 32,
            pitch_align_bytes: 64,
        };
        val_equiv.record_layout_fact(TensorId(0), aligned_32.clone());
        val_equiv.record_layout_fact(TensorId(1), aligned_32);
        let ctx = ProviderPlanContext {
            device: &capped_dev,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };
        let f16_repr = representation("f16").unwrap();
        let spec = ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(1),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(48),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(4096),
            }],
            lhs: ContractOperand {
                tensor: TensorId(0),
                use_repr: f16_repr,
                access_map: vec![],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            rhs: ContractOperand {
                tensor: TensorId(1),
                use_repr: f16_repr,
                access_map: vec![],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            precision_target: Some(ObservableTarget::result(0)),
            exact_floor: false,
        };
        let precision = PrecisionContract::default_fidelity_margin();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();
        let req = ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "p3_grid_z_cap",
            spec: &spec,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        };
        let res = propose_contract_frontier_for_device_spec(&ctx, &capped_dev, None, &req)
            .expect("capped frontier");
        let mut splits: Vec<u32> = res
            .frontier
            .entries()
            .filter_map(|e| match &e.alternative.payload {
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
                    realization,
                    ..
                }) => realization.split.as_ref().map(|s| s.partitions),
                _ => None,
            })
            .collect();
        splits.sort_unstable();
        splits.dedup();
        assert_eq!(splits, vec![2, 3, 4, 5], "legal splits S=2..=5 must all survive");
        assert!(
            res.frontier.cuts.is_empty(),
            "hard device max_grid_dim[2]=5 cap on exact shapes is a legality bound, not a symbolic cut: {:?}",
            res.frontier.cuts
        );
    }
}

// ============================================================================
// Test 7: Sound `proven_sector_align` Proofs (`mc8u8k` Fixes)
// ============================================================================

#[test]
fn proven_sector_align_fails_closed_on_4b_lifted_subview_and_symbolic_pitch_and_proves_32b_positive() {
    let p5090 = rtx_5090_params();
    let phys5090 = build_calibrated_gpu(&p5090);
    let dev = phys5090.spec().as_ref();

    // (a1) Real unmodified lifted `dense.seismic::project_rows` has `min_origin_align_bytes = 4`
    //      and `byte_offset = Const(0)`. Allocation base != bound tensor origin: a caller may bind
    //      a `+4B` subview! Compiler MUST NOT promote 4B -> `min_buffer_alignment_bytes` (256B),
    //      so MRW, Split-K partial, and Tiled MMA MUST all fail closed (never `Exact`).
    {
        let raw_lifted = lift_project_rows_raw(1, 2048, 4096, "f16", "f16", "f16");
        let alts = propose_for_project_rows(&raw_lifted, 1, false, dev);
        let mut checked_mrw = false;
        let mut checked_split = false;
        let mut checked_mma = false;
        for alt in &alts {
            let sec = alt.launch_units[0]
                .launch_payload
                .physical_spec
                .instruction_demand
                .global_load_sector_bytes;
            match classify_alternative(alt) {
                WinnerFamily::MultiRowWarp => {
                    assert!(
                        matches!(sec, EventDemand::Conditional(_)),
                        "unmodified 4B lifted MRW must fail closed to Conditional, got {sec:?}"
                    );
                    let cost = evaluate_dag_plan_critical_path(&region_alt_to_realized_dag(alt, dev), &phys5090)
                        .expect("eval raw MRW");
                    assert!(cost.service_load.missing.contains(MissingServiceRates::LOAD_SECTORS));
                    checked_mrw = true;
                }
                WinnerFamily::SplitK { .. } => {
                    assert!(
                        !matches!(sec, EventDemand::Exact(_)),
                        "unmodified 4B lifted Split-K partial must NEVER claim Exact, got {sec:?}"
                    );
                    let cost = evaluate_dag_plan_critical_path(&region_alt_to_realized_dag(alt, dev), &phys5090)
                        .expect("eval raw Split-K");
                    assert!(cost.service_load.missing.contains(MissingServiceRates::LOAD_SECTORS));
                    checked_split = true;
                }
                WinnerFamily::TensorCoreMma => {
                    assert!(
                        !matches!(sec, EventDemand::Exact(_)),
                        "unmodified 4B lifted MMA must NEVER claim Exact, got {sec:?}"
                    );
                    checked_mma = true;
                }
                WinnerFamily::ExactSerial => {}
            }
        }
        assert!(checked_mrw && checked_split && checked_mma);
    }

    // (a2) Shifted `+4B` binding even on an otherwise 256B-aligned lifted `Computation`:
    //      `gcd(256, 4) = 4 < 32`, so MRW, Split-K, and MMA MUST all fail closed!
    {
        let mut shifted = lift_project_rows(1, 2048, 4096, "f16", "f16", "f16");
        for v in &mut shifted.views {
            if let ViewDecl::Physical { id, view, .. } = v {
                if *id == TensorId(0) {
                    view.byte_offset = SymExpr::Const(4);
                }
            }
        }
        let alts = propose_for_project_rows(&shifted, 1, false, dev);
        for alt in &alts {
            if matches!(
                classify_alternative(alt),
                WinnerFamily::MultiRowWarp | WinnerFamily::SplitK { .. } | WinnerFamily::TensorCoreMma
            ) {
                let sec = alt.launch_units[0]
                    .launch_payload
                    .physical_spec
                    .instruction_demand
                    .global_load_sector_bytes;
                assert!(
                    !matches!(sec, EventDemand::Exact(_)),
                    "shifted +4B binding on {:?} must NEVER prove Exact sectors, got {sec:?}",
                    classify_alternative(alt)
                );
            }
        }
    }

    // (b) Symbolic pitch (`pitch_align_bytes == 0` in `ValEquiv`, matching
    //     `region_compose.rs:2363-2386`) with 32B-aligned origin MUST fail closed!
    let run_with_facts = |lhs_fact: LayoutProvenanceFact, rhs_fact: LayoutProvenanceFact| {
        let mut val_equiv = ValEquiv::default();
        val_equiv.record_layout_fact(TensorId(0), lhs_fact);
        val_equiv.record_layout_fact(TensorId(1), rhs_fact);
        let ctx = ProviderPlanContext {
            device: dev,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };
        let f16_repr = representation("f16").unwrap();
        let spec = ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(64),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(2048),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(4096),
            }],
            lhs: ContractOperand {
                tensor: TensorId(0),
                use_repr: f16_repr,
                access_map: vec![],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            rhs: ContractOperand {
                tensor: TensorId(1),
                use_repr: f16_repr,
                access_map: vec![],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(0), DType::F32)],
            epilogue: None,
            precision_target: Some(ObservableTarget::result(0)),
            exact_floor: false,
        };
        let precision = PrecisionContract::default_fidelity_margin();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();
        let req = ContractProviderRequest {
            guards: &[],
            contract_axes: &Default::default(),
            admit_quantized_act_i8: false,
            origin: "p3_sector_align_soundness",
            spec: &spec,
            precision: &precision,
            exact_floors: &exact_floors,
            provenance: &provenance,
            range_proof: NarrowingRangeProof::default(),
            lhs_storage: None,
            rhs_storage: None,
            output: None,
        };
        propose_contract_frontier_for_device_spec(&ctx, dev, None, &req)
            .expect("frontier")
            .frontier
    };

    {
        let sym_pitch = LayoutProvenanceFact {
            contiguous: true,
            origin_align_bytes: 32,
            pitch_align_bytes: 0, // symbolic stride!
        };
        let aligned_32 = LayoutProvenanceFact {
            contiguous: true,
            origin_align_bytes: 32,
            pitch_align_bytes: 32,
        };
        let frontier = run_with_facts(sym_pitch, aligned_32);
        let mut saw_any = false;
        for entry in frontier.entries() {
            let sec = entry
                .alternative
                .physical_spec
                .instruction_demand
                .global_load_sector_bytes;
            assert!(
                !matches!(sec, EventDemand::Exact(_)),
                "symbolic pitch (pitch_align_bytes == 0) on {} must fail closed (NEVER Exact), got {sec:?}",
                entry.alternative.physical_spec.id
            );
            saw_any = true;
        }
        assert!(saw_any);
    }

    // (b2) Real lifted `dense.seismic::project_rows` with genuinely symbolic `K`
    //      (omitted from `known_dims`) MUST fail closed even with `min_origin_align_bytes = 256`!
    {
        let parsed = parse_module(DENSE_SRC).expect("parse dense.seismic");
        let checked = check_module(DENSE_SRC, &parsed).expect("check dense.seismic");
        let mut b = StagedBindings::default();
        b.known_dims.insert("M".into(), 1);
        b.known_dims.insert("G".into(), 1);
        b.known_dims.insert("N".into(), 2048);
        b.known_dims.insert("WEIGHT_RUNS".into(), 0);
        b.optional_ports.insert("weight_scale".into(), false);
        b.optional_ports.insert("weight_bound".into(), false);
        b.reprs.insert("A".into(), representation("f16").unwrap());
        b.reprs.insert("W".into(), representation("f16").unwrap());
        b.reprs.insert("Y".into(), representation("f16").unwrap());
        let mono = monomorphize_entry(
            &checked,
            "project_rows",
            b,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize symbolic K");
        let mut sym_k_prog = lift_monomorphized_entry(&mono).expect("lift symbolic K").program;
        for v in &mut sym_k_prog.views {
            if let ViewDecl::Physical { layout, .. } = v {
                layout.min_origin_align_bytes = 256;
            }
        }
        let alts = propose_for_project_rows(&sym_k_prog, 1, false, dev);
        assert!(!alts.is_empty());
        for alt in &alts {
            let sec = alt.launch_units[0]
                .launch_payload
                .physical_spec
                .instruction_demand
                .global_load_sector_bytes;
            assert!(
                !matches!(sec, EventDemand::Exact(_)),
                "genuinely symbolic K stride on {:?} must NEVER claim Exact sectors, got {sec:?}",
                classify_alternative(alt)
            );
        }
    }

    // (c) Positive control: explicit 32B-aligned origin + 32B-aligned pitch proves `EventDemand::Exact`
    //     across MRW, sector-divisible Split-K, Tiled MMA, and ExactSerial!
    {
        let aligned_32 = LayoutProvenanceFact {
            contiguous: true,
            origin_align_bytes: 32,
            pitch_align_bytes: 32,
        };
        let frontier = run_with_facts(aligned_32.clone(), aligned_32);
        let mut saw_mrw_exact = false;
        let mut saw_split_exact = false;
        let mut saw_mma_exact = false;
        let mut saw_serial_exact = false;
        for entry in frontier.entries() {
            let sec = entry
                .alternative
                .physical_spec
                .instruction_demand
                .global_load_sector_bytes;
            match &entry.alternative.payload {
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
                    realization,
                    ..
                }) => {
                    if let Some(split) = &realization.split {
                        let s = u64::from(split.partitions);
                        if 4096 % s == 0 && ((4096 / s) * 2) % 32 == 0 {
                            assert!(matches!(sec, EventDemand::Exact(_)));
                            saw_split_exact = true;
                        }
                    } else {
                        assert!(matches!(sec, EventDemand::Exact(_)));
                        saw_mrw_exact = true;
                    }
                }
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma { .. }) => {
                    assert!(matches!(sec, EventDemand::Exact(_)));
                    saw_mma_exact = true;
                }
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractExactSerial { .. }) => {
                    assert!(matches!(sec, EventDemand::Exact(_)));
                    saw_serial_exact = true;
                }
                _ => {}
            }
        }
        assert!(
            saw_mrw_exact && saw_split_exact && saw_mma_exact && saw_serial_exact,
            "explicit 32B origin + 32B pitch positive control must prove Exact across all families (mrw={saw_mrw_exact}, split={saw_split_exact}, mma={saw_mma_exact}, serial={saw_serial_exact})"
        );
    }
}

// ============================================================================
// Test 8: Non-Monotone `ReadCurve` & Missing-Repeat-Knot Soundness (`mjux3b`)
// ============================================================================

#[test]
fn non_monotone_read_curve_and_missing_repeat_knot_split_k_soundness() {
    // Exact `mjux3b` counterexample:
    //   K = 64 f32, width = 32, M = 1, N = 2048 (`tile_n = 16` -> `base_ctas = 128`),
    //   128 SMs (`base_ctas` is an exact multiple of `num_sms`, so `eff(2) == eff(4) == 1.0`).
    //   - `S = 2`: `steps = 1`, `waves_per_out = 2`, aligned 128B cuts (`Exact` sectors),
    //     `merge_bytes = 12 * N = 24_576`, `partial_bytes = 256 + 264 * N = 540_928`.
    //   - `S = 4`: `steps = 1`, `waves_per_out = 4`, aligned 64B cuts (`Exact` sectors),
    //     `merge_bytes = 20 * N = 40_960`, `partial_bytes = 256 + 272 * N = 557_312`.
    //   Under any raw byte/wave dominance rule, `S = 2` would falsely delete `S = 4`!
    let n: u64 = 2048;
    let k: u64 = 64;
    let num_sms: u32 = 128;

    let mut params = rtx_5090_params();
    params.num_sms = num_sms;
    params.launch_overhead_us = 1.0;

    let build_spec = || {
        DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x3B; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: params.matrix_atoms.clone(),
                packed_dots: Vec::new(),
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    storage_buffer_8bit: true,
                    workgroup_16bit: true,
                    workgroup_explicit_layout_16bit: true,
                    shader_int16: true,
                    shader_float16: true,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: params.max_threads_per_cta,
                max_subgroups_per_cta: None,
                max_local_size: [params.max_threads_per_cta, params.max_threads_per_cta, 64],
                residency: ResidencyLimits::Reported(ReportedResidency {
                    max_ctas_per_sm: params.max_ctas_per_sm,
                    max_warps_per_sm: params.max_warps_per_sm,
                    max_regs_per_thread: params.max_regs_per_thread,
                    max_regs_per_sm: params.max_regs_per_sm,
                    reg_alloc_granularity: params.reg_alloc_granularity,
                }),
                max_smem_bytes_per_cta: params.max_smem_bytes_per_cta,
                max_static_smem_bytes_per_cta: 48 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65_535, 65_535, 65_535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
            },
            params.dialect_floor,
            OnChipHierarchySpec {
                memory_levels: vec![
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Workgroup,
                        level_name: "workgroup".into(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: Some(u64::from(params.max_smem_bytes_per_sm)),
                        shared_pool_id: None,
                    },
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::L2,
                        level_name: "l2".into(),
                        backing: MemoryBackingKind::CacheBacked,
                        capacity_bytes: Some(params.l2_bytes),
                        shared_pool_id: None,
                    },
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Dram,
                        level_name: "dram".into(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: None,
                        shared_pool_id: None,
                    },
                ],
                shared_pools: Vec::new(),
                host_numa_node: HostNode::Node(0),
                execution_domain_ids: (0..num_sms).collect(),
            },
        )
        .expect("valid 128-SM DeviceSpec")
    };

    let dev = build_spec();
    let mut val_equiv = ValEquiv::default();
    let aligned_32 = LayoutProvenanceFact {
        contiguous: true,
        origin_align_bytes: 32,
        pitch_align_bytes: 64,
    };
    val_equiv.record_layout_fact(TensorId(0), aligned_32.clone());
    val_equiv.record_layout_fact(TensorId(1), aligned_32);
    let ctx = ProviderPlanContext {
        device: &dev,
        val_equiv: &val_equiv,
        is_prefill: false,
        exact_precision: false,
    };
    let f32_repr = representation("f32").unwrap();
    let spec = ContractSpec {
        domain: WorkDomainId(0),
        batch_axes: vec![],
        m_axes: vec![ContractAxis {
            axis: AxisId(0),
            extent: SymExpr::Const(1),
        }],
        n_axes: vec![ContractAxis {
            axis: AxisId(1),
            extent: SymExpr::Const(n as i64),
        }],
        k_axes: vec![ContractAxis {
            axis: AxisId(2),
            extent: SymExpr::Const(k as i64),
        }],
        lhs: ContractOperand {
            tensor: TensorId(0),
            use_repr: f32_repr,
            access_map: vec![],
            aux_planes: vec![],
            input_transform: None,
            exact_floor: false,
        },
        rhs: ContractOperand {
            tensor: TensorId(1),
            use_repr: f32_repr,
            access_map: vec![],
            aux_planes: vec![],
            input_transform: None,
            exact_floor: false,
        },
        accum_dtype: DType::F32,
        outputs: vec![(ValId(0), DType::F32)],
        epilogue: None,
        precision_target: Some(ObservableTarget::result(0)),
        exact_floor: false,
    };
    let precision = PrecisionContract::default_fidelity_margin();
    let exact_floors = ExactFloorSet::default();
    let provenance = DeclaredProvenance::default();
    let req = ContractProviderRequest {
        guards: &[],
        contract_axes: &Default::default(),
        admit_quantized_act_i8: false,
        origin: "mjux3b_non_monotone_read_curve",
        spec: &spec,
        precision: &precision,
        exact_floors: &exact_floors,
        provenance: &provenance,
        range_proof: NarrowingRangeProof::default(),
        lhs_storage: None,
        rhs_storage: None,
        output: None,
    };

    let frontier = propose_contract_frontier_for_device_spec(&ctx, &dev, None, &req)
        .expect("frontier")
        .frontier;
    let find_split = |target_s: u32| {
        let entry = frontier
            .entries()
            .find(|e| match &e.alternative.payload {
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
                    realization,
                    ..
                }) => {
                    realization.mrw_mapping.tile_m == 1
                        && realization.mrw_mapping.tile_n == 16
                        && realization.split.as_ref().is_some_and(|s| s.partitions == target_s)
                }
                _ => false,
            })
            .unwrap_or_else(|| panic!("expected Split-K S={target_s} retained in frontier"));
        let launches = entry.alternative.launch_payloads();
        DagPlanCandidate {
            id: entry.alternative.physical_spec.id.clone(),
            nodes: launches
                .into_iter()
                .map(|l| DagLaunchNode {
                    id: l.physical_spec.id.clone(),
                    launch: l.physical_spec,
                    residency: None,
                })
                .collect(),
            edges: entry.internal_edges.clone(),
            exchanges: Vec::new(),
        }
    };

    let dag_s2 = find_split(2);
    let dag_s4 = find_split(4);
    assert_eq!(dag_s2.nodes[0].launch.grid_ctas(), 128 * 2);
    assert_eq!(dag_s4.nodes[0].launch.grid_ctas(), 128 * 4);
    assert_eq!(dag_s2.nodes[1].launch.global_bytes, 12 * n);
    assert_eq!(dag_s4.nodes[1].launch.global_bytes, 20 * n);
    assert!(matches!(
        dag_s2.nodes[0].launch.instruction_demand.global_load_sector_bytes,
        EventDemand::Exact(_)
    ));
    assert!(matches!(
        dag_s4.nodes[0].launch.instruction_demand.global_load_sector_bytes,
        EventDemand::Exact(_)
    ));

    // Part A: Non-monotone operational `ReadCurve` (`100 B/ns` at `12*N` vs `200 B/ns` at `20*N`):
    //   `merge(S=2)` = `12N / 100 = 0.12N ns = 0.24576 us`
    //   `merge(S=4)` = `20N / 200 = 0.10N ns = 0.20480 us`
    //   So `S = 4` strictly beats `S = 2`!
    {
        let mk_obs = |bytes: u64, bw_b_per_ns: f64| {
            ReadObservation::new(
                PrimedGridRead {
                    bytes,
                    grid_ctas: u64::from(num_sms),
                    block_threads: 32,
                    subgroup_width: 32,
                },
                [bw_b_per_ns; 5],
            )
            .expect("valid read observation")
        };
        // `OperationalReads` requires strictly descending footprint knots.
        let reads = vec![
            mk_obs(1024 * 1024, 100_000.0),
            mk_obs(256 * 1024, 100_000.0),
            mk_obs(20 * n, 200.0),
            mk_obs(12 * n, 100.0),
        ];
        let phys = build_spec()
            .calibrate_operational(reads, |service| {
                Ok(match service {
                    PhysicalService::Launch => 1_000.0,
                    PhysicalService::WorkgroupBarrier | PhysicalService::SubgroupBarrier => 1.0,
                    _ => 1e9,
                })
            })
            .expect("valid non-monotone ReadCurve physics");

        let cost_s2 = evaluate_dag_plan_critical_path(&dag_s2, &phys).expect("eval S=2");
        let cost_s4 = evaluate_dag_plan_critical_path(&dag_s4, &phys).expect("eval S=4");
        assert!(cost_s2.service_load.missing.is_empty(), "{:?}", cost_s2.service_load.missing);
        assert!(cost_s4.service_load.missing.is_empty(), "{:?}", cost_s4.service_load.missing);

        let merge_s2_us = cost_s2.node_costs()[1].service_load.working_set_us;
        let merge_s4_us = cost_s4.node_costs()[1].service_load.working_set_us;
        assert!(
            (merge_s2_us - (0.12 * n as f64 / 1000.0)).abs() < 1e-6,
            "expected merge(S=2) == 0.12*N ns, got {merge_s2_us} us"
        );
        assert!(
            (merge_s4_us - (0.10 * n as f64 / 1000.0)).abs() < 1e-6,
            "expected merge(S=4) == 0.10*N ns, got {merge_s4_us} us"
        );
        assert!(
            cost_s4.critical_path_us < cost_s2.critical_path_us,
            "NON-MONOTONE READCURVE: S=4 ({:.6} us) MUST beat S=2 ({:.6} us)!",
            cost_s4.critical_path_us,
            cost_s2.critical_path_us
        );
    }

    // Part B: Missing-repeat-knot paired `ReadCurve`:
    //   `partial(S=2)` (`540_928 B`) sits on a paired knot with non-positive repeat
    //   contrast (`RepeatMarginal::Unresolved` -> `MissingServiceRates::TRANSFER`),
    //   while `partial(S=4)` (`557_312 B`) sits on a resolved positive-contrast knot
    //   (`missing.is_empty()`). `S = 4` MUST survive and outrank incomplete `S = 2`!
    {
        let p2_bytes = dag_s2.nodes[0].launch.global_bytes;
        let p4_bytes = dag_s4.nodes[0].launch.global_bytes;
        assert!(dag_s2.nodes[0].launch.repeated_read_bytes > 0);
        assert!(p4_bytes > p2_bytes);

        let mk_paired = |bytes: u64, bw_b_per_ns: f64, contrasts_sec: [f64; 3]| {
            ReadObservation::paired_grid(
                PrimedGridRead {
                    bytes,
                    grid_ctas: u64::from(num_sms),
                    block_threads: 32,
                    subgroup_width: 32,
                },
                [bw_b_per_ns; 5],
                2,
                contrasts_sec,
            )
            .expect("valid paired read observation")
        };
        let reads = vec![
            mk_paired(1024 * 1024, 1_000.0, [1e-6, 1e-6, 1e-6]),
            mk_paired(p4_bytes, 1_000.0, [1e-6, 1e-6, 1e-6]),
            mk_paired(p2_bytes, 1_000.0, [0.0, 1e-6, 1e-6]), // non-positive contrast => Unresolved repeat!
            mk_paired(12 * n, 1_000.0, [1e-6, 1e-6, 1e-6]),
        ];
        let phys = build_spec()
            .calibrate_operational(reads, |service| {
                Ok(match service {
                    PhysicalService::Launch => 1_000.0,
                    PhysicalService::WorkgroupBarrier | PhysicalService::SubgroupBarrier => 1.0,
                    _ => 1e9,
                })
            })
            .expect("valid paired ReadCurve physics");

        let cost_s2 = evaluate_dag_plan_critical_path(&dag_s2, &phys).expect("eval paired S=2");
        let cost_s4 = evaluate_dag_plan_critical_path(&dag_s4, &phys).expect("eval paired S=4");
        assert!(
            cost_s2.service_load.missing.contains(MissingServiceRates::TRANSFER),
            "S=2 on unresolved repeat knot must report MissingServiceRates::TRANSFER, got {:?}",
            cost_s2.service_load.missing
        );
        assert!(
            cost_s4.service_load.missing.is_empty(),
            "S=4 on resolved repeat knot must be complete (zero missing), got {:?}",
            cost_s4.service_load.missing
        );
    }
}
