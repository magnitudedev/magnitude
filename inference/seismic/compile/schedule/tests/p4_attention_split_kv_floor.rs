//! Track 2 Floor P4: Sound Split-KV Decode & FA2 Prefill Ranking Across Metal, CUDA & Vulkan.
//!
//! Pure-host verification suite (zero `Devices::discover`):
//! 1. Calibrated `DevicePhysics` profiles for Apple M4 Pro (20 cores), Apple M5 Pro NAX
//!    (20 cores), CUDA RTX 3090 (82 SMs), CUDA RTX 5090 (170 SMs), and Vulkan AMD V710
//!    (60 CUs) with realistic L2 + DRAM operational read curves.
//! 2. Exact physical pricing & zero phantom `MissingServiceRates` on both single-pass
//!    decode (`DecodeExecution::Direct`) and Split-KV (`DecodeExecution::RegisterSplit`
//!    Partial + Merge) across Qwen 3.5 4B (`n_q_heads=16, n_kv_heads=4, head_dim=256`),
//!    LFM3 1.7B (`n_q_heads=32, n_kv_heads=8, head_dim=64`), and Qwen 4 35B-A3B
//!    (`n_kv_heads=2..4, head_dim=256`) at `S = 64, 512, 4096, 16384`.
//! 3. Proof that single-pass vs Split-KV crossover and optimal split factor emerge
//!    strictly from calibrated `DevicePhysics` (zero hardcoded `S` cutoffs):
//!    - Sweeping `launch_overhead_us` shifts optimal `split_count` monotonically down to 1;
//!    - Sweeping `num_sms` shifts optimal `split_count` monotonically upward to saturate SMs.
//! 4. Exact DRAM floor ratio (`actual_bytes / compulsory_kv_bytes` close to `1.0`) at `S = 4096`
//!    across all 5 GPU backends.
//! 5. FA2 prefill (`M = 512, S = 4096`) across all 5 GPU backends with exact `O(M)` scratch
//!    (never `O(M*S)` attention matrix materialization) and causal vs non-causal traffic checks.
//! 6. Negative controls (`kv_len == 0`, `kv_len == 1`, zero dims, invalid head_dim,
//!    masked/variable spans, exact precision, missing Vulkan 16-bit storage) failing closed cleanly.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use seismic_measure::pricing::{HistoryTraversal, ObservedHistory};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::representation;
use seismic_lang::types::DType;
use seismic_loop_ir::compute::lift_ast::lift_monomorphized_entry;
use seismic_loop_ir::compute::to_loop_ir::{
    lower_computation_to_loop_ir_with_plan, FlashAttentionQSource, LoweredFlashAttentionTiledMeta,
    LoweringPlan, ReduceLoweringDecision, StatementLoweringDecision,
};
use seismic_loop_ir::compute::{
    ComputationBlock, EntryInstanceId, SoftmaxHomomorphism, SourceOrigin, Statement,
};
use seismic_loop_ir::{
    AxisId, Block, ControlScopeId, PureExpr, Stmt, StmtId, SymExpr, TensorId, ValId, WorkDomainId,
};
use seismic_operand::recipe::{
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
    StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_operand::{
    DeviceCapabilities, DevicePhysics, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
    HostNode, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, OperandFormat,
    PhysicalIdentity, PhysicalService, PrimedGridRead, ReadObservation, ReportedResidency,
    ResidencyLimits, SharedPoolSpec,
};
use seismic_schedule::planner::{
    evaluate_dag_plan_critical_path, evaluate_physical_candidates, CandidateRejectReason,
    DagCriticalPathCost, DagLaunchNode, DagMaterializationEdge, DagPlanCandidate, EventDemand,
    MissingServiceRates, PhysicalCandidateSpec, WorkgroupTraffic,
};
use seismic_schedule::planning::partition::{
    propose_plan_graph_alternatives_for_device_spec, search_optimal_partition_plan,
    GlobalSearchConfig, OpBarrierFlags, RegionAlternative, SearchObjective, StepOperatorNode,
};
use seismic_schedule::planning::plan_graph::build_plan_graph_for_device_spec;
use seismic_schedule::planning::providers::reduce_attention::{
    propose_decode_attention_frontier_for_device_spec,
    propose_decode_attention_frontier_with_lowering, propose_fa2_prefill_frontier_for_device_spec,
    verify_canonical_decode_merge_epilogue, DecodeAttentionConfig, DecodeAttentionProblem,
    DecodeExecution, DecodeLoweringEvidence, DecodeVisitProvenance, Fa2PrefillProblem,
    Fa2TileConfig, PrefillHistory,
};
use seismic_schedule::scratch::RegisterSplitScratch;
use seismic_schedule::planning::providers::{
    Extent, FeasibleFrontier, FrontierAlternative, ProviderPlanContext, ReduceAttentionPayload,
    TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{
    EntryResourceEstimate, ParallelDomainSummary, RegionDispatchRegime, ValEquiv,
};
use seismic_schedule::{
    DispatchGrid, FlashAttentionMmaPlan, FlashAttentionProduct, ResolvedLaunchPayload,
};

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
    layout: MatrixLayoutTransparency,
    required_sg: Option<u32>,
) -> MatrixAtomSpec {
    MatrixAtomSpec {
        m,
        n,
        k,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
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
        p.dialect_floor.clone(),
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

    // Operational L2 + DRAM read curve: footprints <= L2 capacity observe L2 bandwidth,
    // footprints > L2 capacity observe DRAM streaming bandwidth.
    let sg = spec.capabilities().subgroup.fixed_width_or_scalar();
    let l2_cap = (p.l2_bytes / 2).max(256 * 1024).next_multiple_of(16);
    let dram_knee = (p.l2_bytes * 2).max(l2_cap * 2).next_multiple_of(16);
    let dram_large = (dram_knee * 4).min(1u64 << 30).next_multiple_of(16);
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
        mk_obs(l2_cap, p.l2_bw_gb_s),
        mk_obs(dram_knee, p.dram_bw_gb_s),
        mk_obs(dram_large, p.dram_bw_gb_s),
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
        matrix_atoms: vec![make_atom(
            8,
            8,
            8,
            MatrixLayoutTransparency::ExplicitLaneMap,
            Some(32),
        )],
    }
}

fn m5_pro_nax_params() -> GpuProfileParams {
    GpuProfileParams {
        name: "Apple_M5_Pro_NAX_20c",
        uuid_byte: 0xAA,
        num_sms: 20,
        vec_fp32_tflops: 12.0,
        tc_tflops: 40.0,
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
                MatrixLayoutTransparency::OpaqueCooperative,
                Some(32),
            ),
            make_atom(8, 8, 8, MatrixLayoutTransparency::ExplicitLaneMap, Some(32)),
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
        launch_overhead_us: 2.5,
        barrier_latency_ns: 18.0,
        dialect_floor: DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        },
        matrix_atoms: vec![make_atom(
            16,
            8,
            16,
            MatrixLayoutTransparency::ExplicitLaneMap,
            Some(32),
        )],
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
        matrix_atoms: vec![make_atom(
            16,
            8,
            16,
            MatrixLayoutTransparency::ExplicitLaneMap,
            Some(32),
        )],
    }
}

fn vulkan_v710_params() -> GpuProfileParams {
    GpuProfileParams {
        name: "Vulkan_V710_60cu",
        uuid_byte: 0x71,
        num_sms: 60,
        vec_fp32_tflops: 36.0,
        tc_tflops: 72.0,
        dram_bw_gb_s: 512.0,
        l2_bw_gb_s: 2_000.0,
        l2_bytes: 32 * 1024 * 1024,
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
                MatrixLayoutTransparency::OpaqueCooperative,
                Some(32),
            ),
            make_atom(
                16,
                16,
                16,
                MatrixLayoutTransparency::OpaqueCooperative,
                Some(64),
            ),
        ],
    }
}

fn all_five_gpus() -> Vec<GpuProfileParams> {
    vec![
        m4_pro_params(),
        m5_pro_nax_params(),
        rtx_3090_params(),
        rtx_5090_params(),
        vulkan_v710_params(),
    ]
}

// ============================================================================
// Model Shapes & Calibrated Frontier Selection Helpers
// ============================================================================

#[derive(Clone, Copy)]
struct DecodeModelShape {
    name: &'static str,
    num_kv_heads: u32,
    group_heads: u32,
    head_dim: u32,
    k_fmt: &'static str,
    v_fmt: &'static str,
    bytes_per_kv_elem_sum: u64, // exact K+V bytes per head-dim elem (for f16: 4)
}

const QWEN35_4B: DecodeModelShape = DecodeModelShape {
    name: "Qwen3.5_4B_GQA16x4_D256",
    num_kv_heads: 4,
    group_heads: 4,
    head_dim: 256,
    k_fmt: "f16",
    v_fmt: "f16",
    bytes_per_kv_elem_sum: 4,
};

const LFM3_1_7B: DecodeModelShape = DecodeModelShape {
    name: "LFM3_1.7B_GQA32x8_D64",
    num_kv_heads: 8,
    group_heads: 4,
    head_dim: 64,
    k_fmt: "f16",
    v_fmt: "f16",
    bytes_per_kv_elem_sum: 4,
};

const QWEN4_35B_A3B_KV2: DecodeModelShape = DecodeModelShape {
    name: "Qwen4_35B_A3B_GQA16x2_D256",
    num_kv_heads: 2,
    group_heads: 8,
    head_dim: 256,
    k_fmt: "f16",
    v_fmt: "f16",
    bytes_per_kv_elem_sum: 4,
};

const QWEN4_35B_A3B_KV4: DecodeModelShape = DecodeModelShape {
    name: "Qwen4_35B_A3B_GQA16x4_D256",
    num_kv_heads: 4,
    group_heads: 4,
    head_dim: 256,
    k_fmt: "f16",
    v_fmt: "f16",
    bytes_per_kv_elem_sum: 4,
};

fn find_online_softmax_stmt(block: &ComputationBlock) -> Option<StmtId> {
    for (sid, stmt) in &block.stmts {
        match stmt {
            Statement::Reduce {
                law: seismic_loop_ir::compute::CertifiedLaw::OnlineSoftmaxMerge { .. },
                ..
            } => return Some(*sid),
            Statement::ParFor { body, .. }
            | Statement::SeqFor { body, .. }
            | Statement::While { body, .. }
            | Statement::Reduce {
                element_body: body, ..
            } => {
                if let Some(found) = find_online_softmax_stmt(body) {
                    return Some(found);
                }
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(found) =
                    find_online_softmax_stmt(then_block).or_else(|| find_online_softmax_stmt(else_block))
                {
                    return Some(found);
                }
            }
            _ => {}
        }
    }
    None
}

/// Obtain a genuine, sealed `DecodeLoweringEvidence` witness by lowering a real
/// canonical Seismic decode attention kernel with the requested `(Q, K, V, O)`
/// formats through `DecodeLoweringEvidence::inspect_statement`.
fn inspected_canonical_decode_evidence(
    q_name: &str,
    k_name: &str,
    v_name: &str,
    o_name: &str,
) -> DecodeLoweringEvidence {
    static CACHE: OnceLock<Mutex<HashMap<(String, String, String, String), DecodeLoweringEvidence>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (
        q_name.to_string(),
        k_name.to_string(),
        v_name.to_string(),
        o_name.to_string(),
    );
    if let Some(ev) = cache.lock().unwrap().get(&key) {
        return ev.clone();
    }
    let src = r#"
fn decode_canon<dim M, dim KV, dim G, dim T, dim W, Q: Float, K: Repr, V: Repr, O: Float>(
    q:     &[M, KV, G, W] Q,
    k:     &[T, KV, W] K,
    v:     &[T, KV, W] V,
    scale: f32,
    out:   &mut [M, KV, G, W] O,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let qh: [W] f32 = par for c in 0..W { f32(q[row, kv, g, c]) };
        let (_m, l, acc, ok): (f32, f32, [W] f32, bool) =
            reduce(OnlineSoftmax) for tok in 0..T {
                let kv_k: [W] f32 = par for c in 0..W { f32(k[tok, kv, c]) };
                let kv_v: [W] f32 = par for c in 0..W { f32(v[tok, kv, c]) };
                let dot: f32 = contract for c in 0..W { (qh[c], kv_k[c]) };
                online_softmax_term(dot * scale, kv_v)
            };
        par for c in 0..W {
            out[row, kv, g, c] = O(if ok { acc[c] / max(l, 1e-30) } else { 0.0 });
        }
    }
}
"#;
    let parsed = parse_module(src).expect("parse canonical decode attention");
    let checked = check_module(src, &parsed).expect("check canonical decode attention");
    let mut bindings = StagedBindings::default();
    bindings
        .reprs
        .insert("Q".into(), representation(q_name).expect("Q repr"));
    bindings
        .reprs
        .insert("K".into(), representation(k_name).expect("K repr"));
    bindings
        .reprs
        .insert("V".into(), representation(v_name).expect("V repr"));
    bindings
        .reprs
        .insert("O".into(), representation(o_name).expect("O repr"));
    for (dim, val) in [("M", 1u32), ("KV", 4), ("G", 4), ("T", 1024), ("W", 128)] {
        bindings.known_dims.insert(dim.into(), val);
    }
    let mono = monomorphize_entry(
        &checked,
        "decode_canon",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize canonical decode");
    let lifted = lift_monomorphized_entry(&mono).expect("lift canonical decode");
    let red_sid = find_online_softmax_stmt(&lifted.program.body)
        .expect("OnlineSoftmax Reduce stmt");
    let evidence = DecodeLoweringEvidence::inspect_statement(
        &lifted.program,
        red_sid,
        SoftmaxHomomorphism::Exp,
        false,
        TensorId(1),
        TensorId(2),
    )
    .expect("inspect canonical decode lowering");
    assert!(
        evidence.canonical_epilogue().is_some(),
        "canonical decode epilogue must verify via LoopIR verifier"
    );
    cache.lock().unwrap().insert(key, evidence.clone());
    evidence
}

fn propose_verified_decode_frontier(
    problem: &DecodeAttentionProblem,
    device: &DeviceSpec,
    ctx: &ProviderPlanContext<'_>,
    q_format: OperandFormat,
    o_format: OperandFormat,
) -> Result<FeasibleFrontier, String> {
    let evidence = inspected_canonical_decode_evidence(
        q_format.name(),
        problem.k_format.name(),
        problem.v_format.name(),
        o_format.name(),
    );
    let mut bound_problem = problem.clone();
    bound_problem.k_tensor = evidence.witness().k_tensor();
    bound_problem.v_tensor = evidence.witness().v_tensor();
    let visits = DecodeVisitProvenance::from_problem_proven_uniform(&bound_problem);
    propose_decode_attention_frontier_with_lowering(
        &bound_problem,
        device,
        ctx,
        evidence.source_origin(),
        &evidence,
        visits,
    )
}

fn make_decode_problem(shape: DecodeModelShape, kv_len: u64, batch_m: u64) -> DecodeAttentionProblem {
    DecodeAttentionProblem {
        origin: format!("{}_S{kv_len}_B{batch_m}", shape.name),
        head_dim_expr: SymExpr::Const(i64::from(shape.head_dim)),
        head_dim: Extent::exact_value(u64::from(shape.head_dim)).probe(None),
        group_heads: Extent::exact_value(u64::from(shape.group_heads)).probe(None),
        num_kv_heads: Extent::exact_value(u64::from(shape.num_kv_heads)).probe(None),
        kv_seq_len: Extent::exact_value(kv_len).probe(None),
        batch_m: Extent::exact_value(batch_m).probe(None),
        k_format: OperandFormat::from_registry_name(shape.k_fmt).expect("valid K format"),
        v_format: OperandFormat::from_registry_name(shape.v_fmt).expect("valid V format"),
        k_channel_independent: true,
        v_channel_independent: true,
        k_tensor: TensorId(10),
        v_tensor: TensorId(11),
        origin_align_bytes: 16,
        origin_byte_offset: 0,
    }
}

fn extract_decode_cfg(entry: &FrontierAlternative) -> DecodeAttentionConfig {
    match &entry.alternative.payload {
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(cfg)) => {
            *cfg
        }
        other => panic!("expected DecodeSplitKv payload, got {other:?}"),
    }
}

fn extract_fa2_cfg(entry: &FrontierAlternative) -> Fa2TileConfig {
    match &entry.alternative.payload {
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(cfg)) => {
            cfg.clone()
        }
        other => panic!("expected Fa2Prefill payload, got {other:?}"),
    }
}

fn entry_to_dag(entry: &FrontierAlternative) -> DagPlanCandidate {
    let nodes = entry
        .alternative
        .launch_specs()
        .into_iter()
        .map(|launch| DagLaunchNode {
            id: launch.id.clone(),
            launch,
            residency: None,
        })
        .collect();
    DagPlanCandidate {
        id: entry.alternative.physical_spec.id.clone(),
        nodes,
        edges: entry.internal_edges.clone(),
        exchanges: Vec::new(),
    }
}

/// Rank every legal alternative in `frontier` under calibrated `DevicePhysics` using
/// `evaluate_dag_plan_critical_path`, preferring completely priced candidates
/// (`missing.is_empty()`) before wall time (matching `SearchObjective::Optimize`).
fn select_calibrated_winner<'a>(
    frontier: &'a FeasibleFrontier,
    physics: &DevicePhysics,
) -> (&'a FrontierAlternative, DagCriticalPathCost) {
    let mut best: Option<(&FrontierAlternative, DagCriticalPathCost)> = None;
    for entry in frontier.entries() {
        let dag = entry_to_dag(entry);
        let Ok(cost) = evaluate_dag_plan_critical_path(&dag, physics) else {
            continue;
        };
        let better = match &best {
            None => true,
            Some((b_entry, b_cost)) => {
                let c_clean = cost.service_load.missing.is_empty();
                let b_clean = b_cost.service_load.missing.is_empty();
                (c_clean, std::cmp::Reverse(cost.critical_path_us.to_bits()))
                    > (b_clean, std::cmp::Reverse(b_cost.critical_path_us.to_bits()))
                    || (c_clean == b_clean
                        && (cost.critical_path_us < b_cost.critical_path_us
                            || (cost.critical_path_us == b_cost.critical_path_us
                                && entry.alternative.physical_spec.id
                                    < b_entry.alternative.physical_spec.id)))
            }
        };
        if better {
            best = Some((entry, cost));
        }
    }
    best.expect("at least one legal candidate must evaluate under calibrated DevicePhysics")
}

/// Build a resolved FA2 launch spec (promoting `MatrixMode::Proposed` -> `MatrixMode::Default`
/// via the production `ResolvedLaunchPayload::resolve_matrix_service` path).
fn resolve_fa2_entry_spec(
    entry: &FrontierAlternative,
    problem: &Fa2PrefillProblem,
    device: &DeviceSpec,
) -> PhysicalCandidateSpec {
    let cfg = extract_fa2_cfg(entry);
    let m = problem.batch_m.point_u32().unwrap();
    let kv = problem.num_kv_heads.point_u32().unwrap();
    let g = problem.group_heads.point_u32().unwrap();
    let w = problem.head_dim_v.point_u32().unwrap();
    let q_blocks = m.div_ceil(cfg.layout.q_tile);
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
        m_extent: SymExpr::Const(i64::from(m)),
        kv_extent: SymExpr::Const(i64::from(kv)),
        g_extent: SymExpr::Const(i64::from(g)),
        w_extent: SymExpr::Const(i64::from(w)),
        q_tile: cfg.layout.q_tile,
        kv_tile: cfg.layout.kv_tile,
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
    let plan = FlashAttentionMmaPlan::from_committed_layout(
        cfg.product.clone(),
        cfg.subgroup_width(),
        cfg.layout,
        meta,
        device.limits().max_smem_bytes_per_cta,
    )
    .expect("committed FA2 layout must build FlashAttentionMmaPlan");

    let launch_payload = entry.alternative.launch_payloads().into_iter().next().unwrap();
    let mut resolved = ResolvedLaunchPayload::from_owned(
        entry.alternative.clone(),
        launch_payload,
        entry.local_layout.clone(),
        entry.derived_fences.clone(),
        DispatchGrid::Direct([
            SymExpr::Const(i64::from(q_blocks)),
            SymExpr::Const(i64::from(kv)),
            SymExpr::Const(1),
        ]),
    )
    .with_flash_attention_mma(plan)
    .expect("attach committed FA2 plan");
    resolved.resolve_matrix_service(device);
    resolved.launch_payload.physical_spec
}

// ============================================================================
// Tests
// ============================================================================

#[test]
fn decode_split_kv_vs_direct_crossover_and_dram_floor_across_all_five_gpus() {
    let val_equiv = ValEquiv::default();
    let models = [QWEN35_4B, LFM3_1_7B, QWEN4_35B_A3B_KV2, QWEN4_35B_A3B_KV4];

    for gpu in all_five_gpus() {
        let physics = build_calibrated_gpu(&gpu);
        let device = physics.spec();
        let ctx = ProviderPlanContext {
            device,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };

        for model in models {
            // 1. Short KV (S = 64): single-pass Direct must win because launch + merge
            //    overhead exceeds occupancy gain strictly under calibrated DevicePhysics.
            let p64 = make_decode_problem(model, 64, 1);
            let f64_frontier = propose_verified_decode_frontier(
                &p64,
                device,
                &ctx,
                p64.k_format.clone(),
                p64.v_format.clone(),
            )
            .unwrap_or_else(|e| panic!("{} {} S=64: {e}", gpu.name, model.name));
            let (win64, cost64) = select_calibrated_winner(&f64_frontier, &physics);
            let cfg64 = extract_decode_cfg(win64);
            assert!(
                cost64.service_load.missing.is_empty(),
                "{} {} S=64: winner {} must have ZERO missing proofs, got {:?}",
                gpu.name,
                model.name,
                win64.alternative.physical_spec.id,
                cost64.service_load.missing
            );
            assert_eq!(
                cfg64.execution,
                DecodeExecution::Direct,
                "{} {} S=64: expected single-pass Direct to beat Split-KV (winner={}, cost={:.3}us)",
                gpu.name,
                model.name,
                win64.alternative.physical_spec.id,
                cost64.critical_path_us,
            );
            assert_eq!(cfg64.split_count, 1);
            assert_eq!(win64.alternative.launch_count(), 1);

            // 2. Intermediate KV (S = 512): zero missing proofs and exact physical pricing;
            //    on wide GPUs and D=256 models Split-KV already dominates, while fast-L2 20-core
            //    M5 on tiny D=64 32-head LFM3 crosses over strictly between S=512 and S=1024.
            {
                let p512 = make_decode_problem(model, 512, 1);
                let f512 = propose_verified_decode_frontier(
                    &p512,
                    device,
                    &ctx,
                    p512.k_format.clone(),
                    p512.v_format.clone(),
                )
                .unwrap_or_else(|e| panic!("{} {} S=512: {e}", gpu.name, model.name));
                let (win512, cost512) = select_calibrated_winner(&f512, &physics);
                let cfg512 = extract_decode_cfg(win512);
                assert!(
                    cost512.service_load.missing.is_empty(),
                    "{} {} S=512: winner {} must have ZERO missing proofs, got {:?}",
                    gpu.name,
                    model.name,
                    win512.alternative.physical_spec.id,
                    cost512.service_load.missing,
                );
                if model.head_dim >= 256 || gpu.num_sms >= 60 {
                    assert!(
                        matches!(cfg512.execution, DecodeExecution::RegisterSplit(_))
                            && cfg512.split_count > 1,
                        "{} {} S=512: expected RegisterSplit to win, got {:?} ({:.3}us)",
                        gpu.name,
                        model.name,
                        cfg512.execution,
                        cost512.critical_path_us,
                    );
                }
            }

            // 3. Medium & long KV (S = 1024, 4096, 16384): Split-KV RegisterSplit must win
            //    automatically on every GPU with ZERO missing proofs and exact physical pricing.
            for &seq_len in &[1024u64, 4096, 16_384] {
                let prob = make_decode_problem(model, seq_len, 1);
                let frontier = propose_verified_decode_frontier(
                    &prob,
                    device,
                    &ctx,
                    prob.k_format.clone(),
                    prob.v_format.clone(),
                )
                .unwrap_or_else(|e| panic!("{} {} S={seq_len}: {e}", gpu.name, model.name));
                let (win, cost) = select_calibrated_winner(&frontier, &physics);
                let cfg = extract_decode_cfg(win);

                assert!(
                    cost.service_load.missing.is_empty(),
                    "{} {} S={seq_len}: winner {} must have ZERO missing proofs, got {:?}",
                    gpu.name,
                    model.name,
                    win.alternative.physical_spec.id,
                    cost.service_load.missing,
                );
                assert!(
                    matches!(cfg.execution, DecodeExecution::RegisterSplit(_)),
                    "{} {} S={seq_len}: expected RegisterSplit to win, got {:?} ({}, {:.3}us)",
                    gpu.name,
                    model.name,
                    cfg.execution,
                    win.alternative.physical_spec.id,
                    cost.critical_path_us,
                );
                assert!(
                    cfg.split_count > 1,
                    "{} {} S={seq_len}: expected split_count > 1, got {}",
                    gpu.name,
                    model.name,
                    cfg.split_count
                );
                assert_eq!(win.alternative.launch_count(), 2);

                // Verify exact physical pricing of Partial + Merge passes:
                let launches = win.alternative.launch_specs();
                assert_eq!(launches.len(), 2);
                let (partial, merge) = (&launches[0], &launches[1]);
                let compulsory_kv_bytes = seq_len
                    * u64::from(model.num_kv_heads)
                    * u64::from(model.head_dim)
                    * model.bytes_per_kv_elem_sum;
                let total_q_heads =
                    u64::from(model.num_kv_heads) * u64::from(model.group_heads);
                let q_bytes = total_q_heads * u64::from(model.head_dim) * 2;
                let p_bytes = total_q_heads
                    * u64::from(cfg.split_count)
                    * (u64::from(model.head_dim) + 2)
                    * 4;

                assert_eq!(
                    partial.global_bytes,
                    compulsory_kv_bytes + q_bytes + p_bytes,
                    "{} {} S={seq_len}: partial global_bytes mismatch",
                    gpu.name,
                    model.name,
                );
                assert_eq!(
                    merge.global_bytes,
                    p_bytes + q_bytes,
                    "{} {} S={seq_len}: merge global_bytes mismatch",
                    gpu.name,
                    model.name,
                );
                assert_eq!(
                    merge.total_flops(),
                    (total_q_heads as f64)
                        * (cfg.split_count as f64)
                        * (model.head_dim as f64)
                        * 4.0,
                    "{} {} S={seq_len}: merge flops mismatch",
                    gpu.name,
                    model.name,
                );
                assert_eq!(
                    partial.estimated_grid,
                    [u64::from(model.num_kv_heads), 1, u64::from(cfg.split_count)],
                );
                assert_eq!(
                    merge.estimated_grid,
                    [u64::from(model.num_kv_heads), 1, u64::from(model.group_heads)],
                );
                assert_eq!(merge.dynamic_barriers_per_cta, EventDemand::Exact(1));
                assert!(merge.workgroup_traffic.is_some());

                // At S = 4096, check DRAM floor ratio against compulsory KV traffic.
                // Every model whose full `G` fits the device's physical register file
                // (`2 * G * (k_elems + 1) + k_elems <= max_regs_per_thread`) achieves
                // a single KV pass (`g_tile == G`, ratio close to `1.0`) — including
                // `G = 8, W = 256` on 255/256-reg CUDA & Vulkan GPUs (zero arbitrary
                // `DECODE_MAX_G_TILE = 4` cap!). Only when hardware registers strictly
                // bound `g_tile < G` (128-reg Apple M4/M5 on `G = 8, W = 256`) are
                // multiple G-tile passes physically required.
                if seq_len == 4096 {
                    let actual_bytes =
                        partial.uncached_global_bytes() + merge.uncached_global_bytes();
                    let sg_max = device
                        .capabilities()
                        .subgroup
                        .full_widths()
                        .max()
                        .unwrap_or(1);
                    let k_elems = model.head_dim.div_ceil(sg_max).max(1);
                    let reg_g_cap =
                        (gpu.max_regs_per_thread.saturating_sub(k_elems)) / (2 * (k_elems + 1));
                    let min_g_passes = u64::from(model.group_heads.div_ceil(reg_g_cap.max(1)));
                    let pass_floor_bytes = compulsory_kv_bytes * min_g_passes;
                    let ratio = actual_bytes as f64 / pass_floor_bytes as f64;
                    // On 1x-pass shapes, verify exact 0 KV replays (1.000x KV read floor).
                    if min_g_passes == 1 {
                        let expected_q_replays = q_bytes * u64::from(cfg.split_count - 1);
                        assert_eq!(
                            partial.repeated_read_bytes, expected_q_replays,
                            "{} {} S=4096: expected 0 KV replays (g_tile={})",
                            gpu.name, model.name, cfg.g_tile,
                        );
                    }
                    // Total traffic ratio = 1.0 + (2*p_bytes + (split+1)*q_bytes)/floor.
                    // For high-GQA (G=8) saturating 170-SM RTX 5090 (split=64 at S=4096),
                    // 2*p_bytes/kv = 2*8*64/4096 = 0.25 -> ~1.315; all others stay <= 1.25.
                    let max_ratio = if gpu.num_sms >= 128 && model.group_heads >= 8 {
                        1.35
                    } else {
                        1.25
                    };
                    assert!(
                        ratio <= max_ratio,
                        "{} {} S=4096: DRAM floor ratio {:.3} > {:.2} (actual={} B, floor={} B, min_g_passes={}, split={}, g_tile={})",
                        gpu.name,
                        model.name,
                        ratio,
                        max_ratio,
                        actual_bytes,
                        pass_floor_bytes,
                        min_g_passes,
                        cfg.split_count,
                        cfg.g_tile,
                    );
                }
            }
        }
    }
}

#[test]
fn decode_split_factor_shifts_monotonically_with_launch_overhead_and_num_sms() {
    let val_equiv = ValEquiv::default();

    // 1. Vary `launch_overhead_us` on fixed Qwen 3.5 4B at S = 256 (M4 Pro baseline):
    //    low launch overhead -> Split-KV wins; high launch overhead -> single-pass Direct wins!
    let prob_launch = make_decode_problem(QWEN35_4B, 256, 1);
    let mut split_by_launch = Vec::new();
    for &launch_us in &[0.5_f64, 3.5, 15.0, 60.0, 250.0] {
        let mut p = m4_pro_params();
        p.launch_overhead_us = launch_us;
        let physics = build_calibrated_gpu(&p);
        let ctx = ProviderPlanContext {
            device: physics.spec(),
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };
        let frontier = propose_verified_decode_frontier(
            &prob_launch,
            physics.spec(),
            &ctx,
            prob_launch.k_format.clone(),
            prob_launch.v_format.clone(),
        )
        .expect("decode frontier must build");
        let (win, cost) = select_calibrated_winner(&frontier, &physics);
        assert!(
            cost.service_load.missing.is_empty(),
            "launch={launch_us}us: unexpected missing proofs {:?}",
            cost.service_load.missing
        );
        let cfg = extract_decode_cfg(win);
        split_by_launch.push((launch_us, cfg.split_count));
    }
    assert!(
        split_by_launch.first().unwrap().1 > 1,
        "at tiny launch_overhead_us=0.5us, Split-KV must win: {split_by_launch:?}"
    );
    assert_eq!(
        split_by_launch.last().unwrap().1,
        1,
        "at huge launch_overhead_us=250us, single-pass Direct must win: {split_by_launch:?}"
    );
    for w in split_by_launch.windows(2) {
        assert!(
            w[0].1 >= w[1].1,
            "optimal split_count must be monotonically non-increasing as launch_overhead_us rises: {split_by_launch:?}"
        );
    }

    // 2. Vary `num_sms` on fixed Qwen 3.5 4B at S = 4096 (CUDA baseline):
    //    optimal split_count must scale monotonically upward with `num_sms` to saturate SMs!
    let prob_sm = make_decode_problem(QWEN35_4B, 4096, 1);
    let mut split_by_sm = Vec::new();
    for &num_sms in &[4u32, 20, 60, 82, 170] {
        let mut p = rtx_3090_params();
        p.num_sms = num_sms;
        let physics = build_calibrated_gpu(&p);
        let ctx = ProviderPlanContext {
            device: physics.spec(),
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };
        let frontier = propose_verified_decode_frontier(
            &prob_sm,
            physics.spec(),
            &ctx,
            prob_sm.k_format.clone(),
            prob_sm.v_format.clone(),
        )
        .expect("decode frontier must build");
        let (win, cost) = select_calibrated_winner(&frontier, &physics);
        assert!(
            cost.service_load.missing.is_empty(),
            "num_sms={num_sms}: unexpected missing proofs {:?}",
            cost.service_load.missing
        );
        let cfg = extract_decode_cfg(win);
        split_by_sm.push((num_sms, cfg.split_count));
    }
    assert!(
        split_by_sm.last().unwrap().1 > split_by_sm.first().unwrap().1,
        "optimal split_count must strictly grow from 4 SMs to 170 SMs: {split_by_sm:?}"
    );
    for w in split_by_sm.windows(2) {
        assert!(
            w[0].1 <= w[1].1,
            "optimal split_count must be monotonically non-decreasing with num_sms: {split_by_sm:?}"
        );
    }
}

#[test]
fn decode_search_objective_optimize_ranks_split_kv_without_missing_proofs() {
    // Exercise the full `search_optimal_partition_plan` with `SearchObjective::Optimize`
    // on a single-operator Qwen 3.5 4B decode attention step (S = 4096 on RTX 3090).
    let val_equiv = ValEquiv::default();
    let gpu = rtx_3090_params();
    let physics = build_calibrated_gpu(&gpu);
    let device = physics.spec();
    let ctx = ProviderPlanContext {
        device,
        val_equiv: &val_equiv,
        is_prefill: false,
        exact_precision: false,
    };

    let prob = make_decode_problem(QWEN35_4B, 4096, 1);
    let frontier = propose_verified_decode_frontier(
        &prob,
        device,
        &ctx,
        prob.k_format.clone(),
        prob.v_format.clone(),
    )
    .expect("RTX 3090 Qwen 3.5 4B S=4096 frontier");
    assert!(
        frontier.cuts.is_empty(),
        "RTX 3090 S=4096 quotient coverage must be complete with zero cuts"
    );

    // Filter to the completely priced alternatives (Direct + bounded RegisterSplit + CooperativeSplit)
    // and feed them through `search_optimal_partition_plan` with `SearchObjective::Optimize`.
    let region_alts: Vec<RegionAlternative> = frontier
        .into_surviving_records()
        .into_iter()
        .filter(|rec| {
            let dag = entry_to_dag(rec);
            evaluate_dag_plan_critical_path(&dag, &physics)
                .is_ok_and(|c| c.service_load.missing.is_empty())
        })
        .map(RegionAlternative::from_frontier_alternative)
        .collect();
    assert!(
        region_alts.len() >= 10,
        "expected rich priced Direct + Split-KV menu, got {}",
        region_alts.len()
    );

    let op = StepOperatorNode {
        node_idx: 0,
        entry_name: prob.origin.clone(),
        bindings_signature: "qwen35_4b_decode_s4096".into(),
        regime: RegionDispatchRegime::Decode { batch_m: 1 },
        parallel_domain: ParallelDomainSummary {
            row_extent: Some("1".into()),
            col_extent: Some("256".into()),
            row_owned_cta: true,
        },
        barrier_flags: OpBarrierFlags::default(),
        resource_estimate: EntryResourceEstimate {
            smem_bytes: 0,
            regs_per_thread: 80,
        },
        shared_input_key: None,
        inputs: Vec::new(),
        outputs: Vec::new(),
    };

    let config = GlobalSearchConfig {
        objective: SearchObjective::Optimize,
        ..Default::default()
    };
    let result = search_optimal_partition_plan(&[op], &physics, &config, |ctx| match ctx.node_positions {
        [0] => region_alts.clone(),
        _ => Vec::new(),
    })
    .expect("SearchObjective::Optimize must succeed cleanly on decode attention");

    assert!(
        result.winning_cost.service_load.missing.is_empty(),
        "winning plan must have zero MissingServiceRates, got {:?}",
        result.winning_cost.service_load.missing
    );
    let chosen_id = result.chosen_alternatives[0];
    let winning_cfg = match &result.arena.get(chosen_id).alternative.payload {
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(cfg)) => {
            *cfg
        }
        other => panic!("expected DecodeSplitKv payload, got {other:?}"),
    };
    assert!(
        matches!(winning_cfg.execution, DecodeExecution::RegisterSplit(_))
            && winning_cfg.split_count >= 16,
        "SearchObjective::Optimize on 82-SM RTX 3090 S=4096 must pick high-occupancy RegisterSplit, got {winning_cfg:?}"
    );
}

#[test]
fn fa2_prefill_wins_with_o_m_scratch_across_all_five_gpu_backends() {
    let val_equiv = ValEquiv::default();
    let batch_m = 512u32;
    let seq_s = 4096u32;
    let num_kv_heads = 4u32;
    let group_heads = 4u32;
    let head_dim = 128u32;
    let total_q_heads = u64::from(num_kv_heads) * u64::from(group_heads);
    // Naive materialized score matrix `S[H_q, M, S]` in f32 (write + read = 2 * H_q * M * S * 4):
    let naive_score_matrix_bytes =
        total_q_heads * u64::from(batch_m) * u64::from(seq_s) * 4;
    let naive_materialized_traffic = naive_score_matrix_bytes * 2;

    for gpu in all_five_gpus() {
        let physics = build_calibrated_gpu(&gpu);
        let device = physics.spec();
        let ctx = ProviderPlanContext {
            device,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };

        let uniform_prob = Fa2PrefillProblem {
            origin: format!("fa2_uniform_{}", gpu.name),
            k_tensor: TensorId(10),
            v_tensor: TensorId(11),
            batch_m: Extent::exact_value(u64::from(batch_m)).probe(None),
            history: PrefillHistory::Uniform(seq_s),
            num_kv_heads: Extent::exact_value(u64::from(num_kv_heads)).probe(None),
            group_heads: Extent::exact_value(u64::from(group_heads)).probe(None),
            head_dim_k: Extent::exact_value(u64::from(head_dim)).probe(None),
            head_dim_v: Extent::exact_value(u64::from(head_dim)).probe(None),
            operand_bytes: 2,
        };
        let causal_prob = Fa2PrefillProblem {
            origin: format!("fa2_causal_{}", gpu.name),
            history: PrefillHistory::Causal {
                last_row: Extent::exact_value(u64::from(seq_s)).probe(None),
            },
            ..uniform_prob.clone()
        };

        let uniform_frontier =
            propose_fa2_prefill_frontier_for_device_spec(&uniform_prob, device, &ctx)
                .unwrap_or_else(|e| panic!("{} uniform FA2 failed: {e}", gpu.name));
        let causal_frontier =
            propose_fa2_prefill_frontier_for_device_spec(&causal_prob, device, &ctx)
                .unwrap_or_else(|e| panic!("{} causal FA2 failed: {e}", gpu.name));

        // Evaluate all resolved Matrix-unit FA2 candidates under calibrated `DevicePhysics`.
        let mut best_uniform: Option<(&FrontierAlternative, PhysicalCandidateSpec, DagCriticalPathCost)> =
            None;
        for entry in uniform_frontier.entries() {
            let cfg = extract_fa2_cfg(entry);
            if !matches!(cfg.product, FlashAttentionProduct::Matrix(_)) {
                continue;
            }
            let spec = resolve_fa2_entry_spec(entry, &uniform_prob, device);
            let dag = DagPlanCandidate {
                id: spec.id.clone(),
                nodes: vec![DagLaunchNode {
                    id: spec.id.clone(),
                    launch: spec.clone(),
                    residency: None,
                }],
                edges: Vec::new(),
                exchanges: Vec::new(),
            };
            let Ok(cost) = evaluate_dag_plan_critical_path(&dag, &physics) else {
                continue;
            };
            let better = match &best_uniform {
                None => true,
                Some((_, _, b)) => {
                    let c_clean = cost.service_load.missing.is_empty();
                    let b_clean = b.service_load.missing.is_empty();
                    (c_clean && !b_clean)
                        || (c_clean == b_clean && cost.critical_path_us < b.critical_path_us)
                }
            };
            if better {
                best_uniform = Some((entry, spec, cost));
            }
        }
        let (win_entry, win_spec, win_cost) = best_uniform
            .unwrap_or_else(|| panic!("{}: no legal matrix FA2 prefill winner", gpu.name));

        // 1. ZERO missing proofs on resolved uniform FA2 prefill!
        assert!(
            win_cost.service_load.missing.is_empty(),
            "{}: resolved FA2 prefill winner {} must have zero missing proofs, got {:?}",
            gpu.name,
            win_spec.id,
            win_cost.service_load.missing,
        );
        assert!(win_spec.uses_matrix_unit());
        assert_eq!(win_entry.alternative.launch_count(), 1);
        assert_eq!(
            win_entry.internal_global_bytes, 0,
            "{}: FA2 prefill must allocate ZERO global O(M*S) scratch",
            gpu.name,
        );

        // 2. Exact O(M) / constant-in-S CTA-local scratch (never O(M*S) materialization!):
        assert!(win_spec.smem_bytes <= device.limits().max_smem_bytes_per_cta);
        assert!(
            win_spec.global_bytes < naive_score_matrix_bytes / 4,
            "{}: FA2 distinct global_bytes ({}) must be far below O(M*S) score matrix ({})",
            gpu.name,
            win_spec.global_bytes,
            naive_score_matrix_bytes,
        );

        // Verify SMEM footprint is invariant to `S` (comparing S = 512 vs S = 4096 vs S = 16384):
        let long_prob = Fa2PrefillProblem {
            history: PrefillHistory::Uniform(16_384),
            ..uniform_prob.clone()
        };
        let long_frontier =
            propose_fa2_prefill_frontier_for_device_spec(&long_prob, device, &ctx).unwrap();
        let matching_long = long_frontier
            .entries()
            .find(|e| e.alternative.physical_spec.id == win_entry.alternative.physical_spec.id)
            .expect("same FA2 tile config must remain legal at S=16384");
        assert_eq!(
            matching_long.alternative.physical_spec.smem_bytes, win_spec.smem_bytes,
            "{}: FA2 SMEM scratch must be O(1) in S (never O(M*S))",
            gpu.name,
        );

        // 3. Compare FA2 prefill vs a naive O(M*S) materialized 2-launch attention baseline
        //    AND vs DecodeSplitKv on the same M=512, S=4096 prefill problem!
        let naive_qk_launch = PhysicalCandidateSpec {
            id: "naive_qk_materialize".into(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [u64::from(batch_m / 16), u64::from(num_kv_heads), 1],
            smem_bytes: 0,
            regs_per_thread: 32,
            union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::vector_fp32(win_spec.total_flops() / 2.0),
            link_us: 0.0,
            global_bytes: win_spec.global_bytes + naive_score_matrix_bytes,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: Some(WorkgroupTraffic::Launch {
                read_bytes: 0,
                write_bytes: 0,
            }),
            dynamic_barriers_per_cta: EventDemand::Exact(0),
            launch_count: 1,
        };
        let naive_pv_launch = PhysicalCandidateSpec {
            id: "naive_softmax_pv".into(),
            global_bytes: naive_score_matrix_bytes + win_spec.global_bytes / 2,
            ..naive_qk_launch.clone()
        };
        let naive_dag = DagPlanCandidate {
            id: "naive_o_ms_attention".into(),
            nodes: vec![
                DagLaunchNode {
                    id: "qk".into(),
                    launch: naive_qk_launch,
                    residency: None,
                },
                DagLaunchNode {
                    id: "pv".into(),
                    launch: naive_pv_launch,
                    residency: None,
                },
            ],
            edges: vec![DagMaterializationEdge::ordering(0, 1)],
            exchanges: Vec::new(),
        };
        let naive_cost = evaluate_dag_plan_critical_path(&naive_dag, &physics)
            .expect("naive baseline must evaluate");
        assert!(
            win_cost.critical_path_us < naive_cost.critical_path_us,
            "{}: FA2 prefill ({:.2}us) must beat naive O(M*S) attention ({:.2}us, traffic={}B)",
            gpu.name,
            win_cost.critical_path_us,
            naive_cost.critical_path_us,
            naive_materialized_traffic,
        );

        let decode_prefill_prob = DecodeAttentionProblem {
            origin: format!("decode_vs_fa2_{}", gpu.name),
            head_dim_expr: SymExpr::Const(i64::from(head_dim)),
            head_dim: Extent::exact_value(u64::from(head_dim)).probe(None),
            group_heads: Extent::exact_value(u64::from(group_heads)).probe(None),
            num_kv_heads: Extent::exact_value(u64::from(num_kv_heads)).probe(None),
            kv_seq_len: Extent::exact_value(u64::from(seq_s)).probe(None),
            batch_m: Extent::exact_value(u64::from(batch_m)).probe(None),
            k_format: OperandFormat::from_registry_name("f16").unwrap(),
            v_format: OperandFormat::from_registry_name("f16").unwrap(),
            k_channel_independent: true,
            v_channel_independent: true,
            k_tensor: TensorId(10),
            v_tensor: TensorId(11),
            origin_align_bytes: 16,
            origin_byte_offset: 0,
        };
        let decode_prefill_frontier = propose_verified_decode_frontier(
            &decode_prefill_prob,
            device,
            &ctx,
            decode_prefill_prob.k_format.clone(),
            decode_prefill_prob.v_format.clone(),
        )
        .expect("decode prefill baseline must build");
        let (_, decode_prefill_cost) =
            select_calibrated_winner(&decode_prefill_frontier, &physics);
        assert!(
            win_cost.critical_path_us < decode_prefill_cost.critical_path_us,
            "{}: FA2 prefill ({:.2}us) must beat DecodeSplitKv ({:.2}us) at M=512, S=4096",
            gpu.name,
            win_cost.critical_path_us,
            decode_prefill_cost.critical_path_us,
        );

        // 4. Causal vs non-causal (`Uniform(4096)`): same tile config under causal masking
        //    must have strictly lower FLOPs and lower KV replay traffic, with zero phantom
        //    WORKGROUP_TRAFFIC / SYMBOLIC_DOMAIN / MOVEMENT_BODY / MOVEMENT_ACCESS proofs.
        let matching_causal = causal_frontier
            .entries()
            .find(|e| e.alternative.physical_spec.id == win_entry.alternative.physical_spec.id)
            .expect("matching causal FA2 candidate must exist");
        let causal_spec = resolve_fa2_entry_spec(matching_causal, &causal_prob, device);
        assert!(
            causal_spec.total_flops() < win_spec.total_flops(),
            "{}: causal FA2 FLOPs ({}) must be strictly less than uniform FLOPs ({})",
            gpu.name,
            causal_spec.total_flops(),
            win_spec.total_flops(),
        );
        assert!(
            causal_spec.repeated_read_bytes < win_spec.repeated_read_bytes,
            "{}: causal FA2 repeated_read_bytes ({}) must be strictly less than uniform ({})",
            gpu.name,
            causal_spec.repeated_read_bytes,
            win_spec.repeated_read_bytes,
        );
        assert_eq!(causal_spec.instruction_demand.possible_reuse_bytes, 0);
        let causal_dag = DagPlanCandidate {
            id: causal_spec.id.clone(),
            nodes: vec![DagLaunchNode {
                id: causal_spec.id.clone(),
                launch: causal_spec,
                residency: None,
            }],
            edges: Vec::new(),
            exchanges: Vec::new(),
        };
        let causal_cost = evaluate_dag_plan_critical_path(&causal_dag, &physics)
            .expect("causal FA2 must evaluate");
        for forbidden in [
            MissingServiceRates::WORKGROUP_TRAFFIC,
            MissingServiceRates::SYMBOLIC_DOMAIN,
            MissingServiceRates::MOVEMENT_BODY,
            MissingServiceRates::MOVEMENT_ACCESS,
            MissingServiceRates::MATRIX_IDENTITY,
            MissingServiceRates::REGISTER_RESIDENCY,
        ] {
            assert!(
                !causal_cost.service_load.missing.contains(forbidden),
                "{}: causal FA2 carried forbidden missing flag {forbidden:?} (all: {:?})",
                gpu.name,
                causal_cost.service_load.missing,
            );
        }
    }
}

#[test]
fn negative_controls_fail_closed_cleanly_for_decode_and_fa2_prefill() {
    let val_equiv = ValEquiv::default();
    let physics = build_calibrated_gpu(&rtx_3090_params());
    let device = physics.spec();
    let ctx = ProviderPlanContext {
        device,
        val_equiv: &val_equiv,
        is_prefill: false,
        exact_precision: false,
    };

    // 1. Decode kv_len == 0 and kv_len == 1: NEVER emit Split-KV (physically empty splits);
    //    emit ONLY single-pass Direct with zero missing proofs (and 0 FLOPs at kv_len == 0).
    for &tiny_len in &[0u64, 1] {
        let p = make_decode_problem(QWEN35_4B, tiny_len, 1);
        let frontier = propose_decode_attention_frontier_for_device_spec(&p, device, &ctx)
            .expect("tiny kv_len must stay legal via single-pass Direct");
        assert!(!frontier.is_empty());
        for entry in frontier.entries() {
            let cfg = extract_decode_cfg(entry);
            assert_eq!(
                cfg.execution,
                DecodeExecution::Direct,
                "kv_len={tiny_len} must emit ONLY Direct, never Split-KV"
            );
            assert_eq!(cfg.split_count, 1);
            if tiny_len == 0 {
                assert_eq!(entry.alternative.physical_spec.total_flops(), 0.0);
                assert!(entry.alternative.physical_spec.global_bytes > 0);
            }
            let dag = entry_to_dag(entry);
            let cost = evaluate_dag_plan_critical_path(&dag, &physics)
                .expect("tiny Direct candidate must evaluate");
            assert!(
                cost.service_load.missing.is_empty(),
                "kv_len={tiny_len} Direct must have zero missing proofs, got {:?}",
                cost.service_load.missing,
            );
        }
    }

    // 2. Decode zero dimensions must fail closed with Err.
    let base_decode = make_decode_problem(QWEN35_4B, 1024, 1);
    for (label, bad) in [
        (
            "head_dim=0",
            DecodeAttentionProblem {
                head_dim: Extent::exact_value(0).probe(None),
                ..base_decode.clone()
            },
        ),
        (
            "group_heads=0",
            DecodeAttentionProblem {
                group_heads: Extent::exact_value(0).probe(None),
                ..base_decode.clone()
            },
        ),
        (
            "num_kv_heads=0",
            DecodeAttentionProblem {
                num_kv_heads: Extent::exact_value(0).probe(None),
                ..base_decode.clone()
            },
        ),
        (
            "batch_m=0",
            DecodeAttentionProblem {
                batch_m: Extent::exact_value(0).probe(None),
                ..base_decode.clone()
            },
        ),
    ] {
        assert!(
            propose_decode_attention_frontier_for_device_spec(&bad, device, &ctx).is_err(),
            "decode negative control '{label}' must fail closed"
        );
    }

    // 3. Exact precision decode must disable Split-KV and emit ONLY single-launch Direct.
    let exact_ctx = ProviderPlanContext {
        exact_precision: true,
        ..ctx
    };
    let exact_frontier =
        propose_decode_attention_frontier_for_device_spec(&base_decode, device, &exact_ctx)
            .expect("exact precision decode must succeed with Direct");
    assert!(exact_frontier
        .entries()
        .all(|e| extract_decode_cfg(e).execution == DecodeExecution::Direct));

    // 4. FA2 prefill negative controls: zero dims, invalid non-divisible head_dim_v=13,
    //    invalid Segmented history (batch_m - 1 > fresh_last), and missing Vulkan 16-bit storage.
    let prefill_ctx = ProviderPlanContext {
        is_prefill: true,
        ..ctx
    };
    let base_fa2 = Fa2PrefillProblem {
        origin: "fa2_neg_ctrl".into(),
        k_tensor: TensorId(10),
        v_tensor: TensorId(11),
        batch_m: Extent::exact_value(64).probe(None),
        history: PrefillHistory::Causal {
            last_row: Extent::exact_value(512).probe(None),
        },
        num_kv_heads: Extent::exact_value(4).probe(None),
        group_heads: Extent::exact_value(4).probe(None),
        head_dim_k: Extent::exact_value(128).probe(None),
        head_dim_v: Extent::exact_value(128).probe(None),
        operand_bytes: 2,
    };
    for (label, bad) in [
        (
            "batch_m=0",
            Fa2PrefillProblem {
                batch_m: Extent::exact_value(0).probe(None),
                ..base_fa2.clone()
            },
        ),
        (
            "head_dim_k=0",
            Fa2PrefillProblem {
                head_dim_k: Extent::exact_value(0).probe(None),
                ..base_fa2.clone()
            },
        ),
        (
            "head_dim_v=0",
            Fa2PrefillProblem {
                head_dim_v: Extent::exact_value(0).probe(None),
                ..base_fa2.clone()
            },
        ),
        (
            "operand_bytes=0",
            Fa2PrefillProblem {
                operand_bytes: 0,
                ..base_fa2.clone()
            },
        ),
        (
            "invalid_head_dim_v=13",
            Fa2PrefillProblem {
                head_dim_k: Extent::exact_value(13).probe(None),
                head_dim_v: Extent::exact_value(13).probe(None),
                ..base_fa2.clone()
            },
        ),
        (
            "segmented_fresh_shorter_than_batch_m",
            Fa2PrefillProblem {
                history: PrefillHistory::Segmented {
                    cached: 128,
                    fresh_last: 10, // batch_m - 1 = 63 > 10!
                },
                ..base_fa2.clone()
            },
        ),
    ] {
        assert!(
            propose_fa2_prefill_frontier_for_device_spec(&bad, device, &prefill_ctx).is_err(),
            "FA2 prefill negative control '{label}' must fail closed"
        );
    }

    // 5. Masked / variable per-row span prefill (`PrefillHistory::Variable`):
    //    - Unbounded (`probe(None)`) MUST fail closed (unpriced / symbolic / unresolved barriers).
    //    - Bounded (`probe(Some(1024))`) produces a conservative `Conditional(k)` + `GUARDED_WORK` envelope.
    let unbounded_variable_fa2 = Fa2PrefillProblem {
        history: PrefillHistory::Variable {
            tokens: Extent::unbounded().probe(None),
            span_lookup: true,
        },
        ..base_fa2.clone()
    };
    let unbounded_frontier = propose_fa2_prefill_frontier_for_device_spec(
        &unbounded_variable_fa2,
        device,
        &prefill_ctx,
    )
    .expect("unbounded variable span prefill builds unpriced frontier");
    assert!(!unbounded_frontier.cuts.is_empty());
    for entry in unbounded_frontier.entries() {
        assert!(entry.local_cost_ns.is_infinite());
        assert!(entry.alternative.physical_spec.is_symbolic());
        assert_eq!(
            entry.alternative.physical_spec.dynamic_barriers_per_cta,
            EventDemand::Unresolved,
        );
    }

    let bounded_variable_fa2 = Fa2PrefillProblem {
        history: PrefillHistory::Variable {
            tokens: Extent::unbounded().probe(Some(1024)),
            span_lookup: true,
        },
        ..base_fa2.clone()
    };
    let bounded_frontier = propose_fa2_prefill_frontier_for_device_spec(
        &bounded_variable_fa2,
        device,
        &prefill_ctx,
    )
    .expect("bounded variable span prefill builds guarded conditional frontier");
    assert!(!bounded_frontier.cuts.is_empty());
    for entry in bounded_frontier.entries() {
        assert!(
            matches!(
                entry.alternative.physical_spec.dynamic_barriers_per_cta,
                EventDemand::Conditional(k) if k > 0
            ),
            "bounded variable span prefill must report Conditional(k > 0) barriers, got {:?}",
            entry.alternative.physical_spec.dynamic_barriers_per_cta
        );
        assert!(
            entry
                .alternative
                .physical_spec
                .instruction_demand
                .unresolved
                .only_work_envelope(),
            "bounded variable span prefill must only carry guarded work-envelope uncertainty, got {:?}",
            entry.alternative.physical_spec.instruction_demand.unresolved
        );
    }

    // 6. Vulkan without mixed 16/32-bit workgroup storage capability must fail closed on FA2.
    let vk_physics = build_calibrated_gpu(&vulkan_v710_params());
    let (id, mut caps, limits, dialect, hierarchy) =
        DeviceSpec::clone(vk_physics.spec()).into_parts();
    caps.storage.workgroup_explicit_layout_16bit = false;
    let vk_no_16b = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
    let vk_ctx = ProviderPlanContext {
        device: &vk_no_16b,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    assert!(
        propose_fa2_prefill_frontier_for_device_spec(&base_fa2, &vk_no_16b, &vk_ctx).is_err(),
        "Vulkan missing workgroup_explicit_layout_16bit must fail closed on FA2 prefill"
    );

    // 7. FA2 causal empty history (`last_row == 0`): legal zero-FLOP epilogue-only launch.
    let empty_causal = Fa2PrefillProblem {
        history: PrefillHistory::Causal {
            last_row: Extent::exact_value(0).probe(None),
        },
        ..base_fa2
    };
    let empty_frontier =
        propose_fa2_prefill_frontier_for_device_spec(&empty_causal, device, &prefill_ctx)
            .expect("causal last_row=0 must remain legal");
    assert!(empty_frontier
        .entries()
        .all(|e| e.alternative.physical_spec.total_flops() == 0.0));
}

#[test]
fn quantized_kv_affine_k8_v4_decode_ranks_cleanly_across_all_five_gpus() {
    let val_equiv = ValEquiv::default();
    let k8 = OperandFormat::from_registry_name("AffineK8").expect("AffineK8 format");
    let v4 = OperandFormat::from_registry_name("AffineV4").expect("AffineV4 format");

    for gpu in all_five_gpus() {
        let physics = build_calibrated_gpu(&gpu);
        let device = physics.spec();
        let ctx = ProviderPlanContext {
            device,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };

        let prob = DecodeAttentionProblem {
            origin: format!("lfm3_affine_k8v4_{}_S4096", gpu.name),
            head_dim_expr: SymExpr::Const(64),
            head_dim: Extent::exact_value(64).probe(None),
            group_heads: Extent::exact_value(4).probe(None),
            num_kv_heads: Extent::exact_value(8).probe(None),
            kv_seq_len: Extent::exact_value(4096).probe(None),
            batch_m: Extent::exact_value(1).probe(None),
            k_format: k8.clone(),
            v_format: v4.clone(),
            k_channel_independent: true,
            v_channel_independent: true,
            k_tensor: TensorId(10),
            v_tensor: TensorId(11),
            origin_align_bytes: 16,
            origin_byte_offset: 0,
        };
        let f16 = OperandFormat::from_registry_name("f16").expect("f16 format");
        let frontier = propose_verified_decode_frontier(&prob, device, &ctx, f16.clone(), f16)
            .unwrap_or_else(|e| panic!("{} AffineK8/V4 decode failed: {e}", gpu.name));
        let (win, cost) = select_calibrated_winner(&frontier, &physics);
        let cfg = extract_decode_cfg(win);

        assert!(
            cost.service_load.missing.is_empty(),
            "{} AffineK8/V4 S=4096: winner {} must have zero missing proofs, got {:?}",
            gpu.name,
            win.alternative.physical_spec.id,
            cost.service_load.missing,
        );
        let plan = cfg
            .register_plan()
            .expect("AffineK8/V4 S=4096 must win with RegisterSplit");
        assert!(plan.direct_kv_regs, "{}: must use DirectLaneRegister", gpu.name);
        assert!(cfg.split_count > 1);

        // Quantized AffineK8+AffineV4 KV traffic must be strictly smaller than dense F16 KV.
        let dense_f16_kv_bytes = 4096u64 * 8 * 64 * 4;
        let partial_bytes = win.alternative.launch_specs()[0].global_bytes;
        assert!(
            partial_bytes < dense_f16_kv_bytes,
            "{}: quantized AffineK8/V4 partial global_bytes ({partial_bytes}) must be strictly below dense F16 KV ({dense_f16_kv_bytes})",
            gpu.name,
        );
    }
}

#[test]
fn decode_issued_vs_logical_flops_and_traffic_on_non_divisor_tails() {
    let val_equiv = ValEquiv::default();
    let f16 = OperandFormat::from_registry_name("f16").expect("f16 format");
    let seq_len = 1024u64;
    let num_kv_heads = 4u32;
    let head_dim = 96u32;

    for gpu in [m4_pro_params(), rtx_3090_params(), vulkan_v710_params()] {
        let physics = build_calibrated_gpu(&gpu);
        let device = physics.spec();
        let ctx = ProviderPlanContext {
            device,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };

        for &group_heads in &[3u32, 5u32] {
            let prob = DecodeAttentionProblem {
                origin: format!("tail_G{group_heads}_W{head_dim}_{}", gpu.name),
                head_dim_expr: SymExpr::Const(i64::from(head_dim)),
                head_dim: Extent::exact_value(u64::from(head_dim)).probe(None),
                group_heads: Extent::exact_value(u64::from(group_heads)).probe(None),
                num_kv_heads: Extent::exact_value(u64::from(num_kv_heads)).probe(None),
                kv_seq_len: Extent::exact_value(seq_len).probe(None),
                batch_m: Extent::exact_value(1).probe(None),
                k_format: f16.clone(),
                v_format: f16.clone(),
                k_channel_independent: true,
                v_channel_independent: true,
                k_tensor: TensorId(10),
                v_tensor: TensorId(11),
                origin_align_bytes: 16,
                origin_byte_offset: 0,
            };
            let frontier =
                propose_verified_decode_frontier(&prob, device, &ctx, f16.clone(), f16.clone())
                    .unwrap_or_else(|e| panic!("{} G={group_heads} W={head_dim}: {e}", gpu.name));

            let logical_kv_bytes = seq_len * u64::from(num_kv_heads) * u64::from(head_dim) * 4;
            let logical_q_bytes =
                u64::from(num_kv_heads) * u64::from(group_heads) * u64::from(head_dim) * 2;
            let logical_flops = 4.0
                * (seq_len as f64)
                * f64::from(num_kv_heads)
                * f64::from(group_heads)
                * f64::from(head_dim);

            let mut saw_padded_tail_g2_w128 = false;
            let mut saw_exact_g_tile = false;

            for entry in frontier.entries() {
                let cfg = extract_decode_cfg(entry);
                let launches = entry.alternative.launch_specs();
                let partial = &launches[0];
                match cfg.execution {
                    DecodeExecution::RegisterSplit(plan) if u64::from(head_dim) <= u64::from(plan.w_cap) => {
                        let g_blocks = u64::from(group_heads.div_ceil(plan.g_tile));
                        let issued_heads = g_blocks * u64::from(plan.g_tile);
                        let issued_width = u64::from(plan.k_elems()) * u64::from(plan.sg_width);
                        let expected_issued_flops = 4.0
                            * (seq_len as f64)
                            * f64::from(num_kv_heads)
                            * (issued_heads as f64)
                            * (issued_width as f64);
                        assert_eq!(
                            partial.total_flops(), expected_issued_flops,
                            "{} G={group_heads} W={head_dim} {}: issued FLOPs must reflect g_blocks*g_tile={issued_heads} and k_elems*sg={issued_width}",
                            gpu.name, partial.id,
                        );
                        // Logical memory traffic must STILL use logical G and logical W (masked loads/stores).
                        let logical_p_bytes = u64::from(num_kv_heads)
                            * u64::from(group_heads)
                            * u64::from(cfg.split_count)
                            * (u64::from(head_dim) + 2)
                            * 4;
                        assert_eq!(
                            partial.global_bytes,
                            logical_kv_bytes + logical_q_bytes + logical_p_bytes,
                            "{} {}: partial logical memory bytes must use logical G and W",
                            gpu.name, partial.id,
                        );
                        assert_eq!(
                            launches[1].global_bytes,
                            logical_p_bytes + logical_q_bytes,
                            "{} {}: merge logical memory bytes must use logical G and W",
                            gpu.name, launches[1].id,
                        );
                        assert_eq!(
                            partial.repeated_read_bytes,
                            logical_q_bytes * u64::from(cfg.split_count - 1)
                                + (g_blocks - 1) * logical_kv_bytes,
                        );
                        if cfg.w_cap == Some(128) && cfg.g_tile == 2 && cfg.sg_width == 32 {
                            // G=3,g_tile=2 -> issued_heads=4 (not 3); G=5,g_tile=2 -> issued_heads=6 (not 5);
                            // W=96,w_cap=128 -> issued_width=128 (not 96)!
                            assert_eq!(issued_heads, if group_heads == 3 { 4 } else { 6 });
                            assert_eq!(issued_width, 128);
                            assert!(partial.total_flops() > logical_flops);
                            saw_padded_tail_g2_w128 = true;
                        }
                        if cfg.w_cap == Some(128) && cfg.g_tile == group_heads {
                            assert_eq!(g_blocks, 1);
                            assert_eq!(issued_heads, u64::from(group_heads));
                            assert_eq!(issued_width, 128);
                            saw_exact_g_tile = true;
                        }
                    }
                    DecodeExecution::Direct | DecodeExecution::CooperativeSplit => {
                        assert_eq!(
                            partial.total_flops(), logical_flops,
                            "{} {}: unpadded Direct/CooperativeSplit FLOPs must equal logical work",
                            gpu.name, partial.id,
                        );
                    }
                    DecodeExecution::RegisterSplit(_) => {}
                }
            }

            assert!(
                saw_padded_tail_g2_w128,
                "{} G={group_heads} W={head_dim}: expected padded (w_cap=128, g_tile=2, sg=32) candidate",
                gpu.name,
            );
            assert!(
                saw_exact_g_tile,
                "{} G={group_heads} W={head_dim}: expected exact g_tile={group_heads} candidate (no arbitrary cap at 4!)",
                gpu.name,
            );

            // Under calibrated DevicePhysics, the winning candidate for G=3 and G=5
            // picks exact g_tile == G (1 KV pass, zero wasted head slots) with zero missing proofs!
            let (win, cost) = select_calibrated_winner(&frontier, &physics);
            assert!(
                cost.service_load.missing.is_empty(),
                "{} G={group_heads} W={head_dim}: unexpected missing proofs {:?}",
                gpu.name, cost.service_load.missing,
            );
            let win_cfg = extract_decode_cfg(win);
            assert_eq!(
                win_cfg.g_tile, group_heads,
                "{} G={group_heads} W={head_dim}: calibrated winner should select g_tile={group_heads}, got {}",
                gpu.name, win_cfg.g_tile,
            );
            assert_eq!(win_cfg.w_cap, Some(128));
        }
    }
}

#[test]
fn decode_unbounded_g_tile_8_w128_sg32_proposed_and_wins_across_all_gpus() {
    let val_equiv = ValEquiv::default();
    let f16 = OperandFormat::from_registry_name("f16").expect("f16 format");
    let seq_len = 4096u64;
    let num_kv_heads = 2u32;
    let group_heads = 8u32;
    let head_dim = 128u32;

    for gpu in all_five_gpus() {
        let physics = build_calibrated_gpu(&gpu);
        let device = physics.spec();
        let ctx = ProviderPlanContext {
            device,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };

        let prob = DecodeAttentionProblem {
            origin: format!("g8_w128_{}", gpu.name),
            head_dim_expr: SymExpr::Const(i64::from(head_dim)),
            head_dim: Extent::exact_value(u64::from(head_dim)).probe(None),
            group_heads: Extent::exact_value(u64::from(group_heads)).probe(None),
            num_kv_heads: Extent::exact_value(u64::from(num_kv_heads)).probe(None),
            kv_seq_len: Extent::exact_value(seq_len).probe(None),
            batch_m: Extent::exact_value(1).probe(None),
            k_format: f16.clone(),
            v_format: f16.clone(),
            k_channel_independent: true,
            v_channel_independent: true,
            k_tensor: TensorId(10),
            v_tensor: TensorId(11),
            origin_align_bytes: 16,
            origin_byte_offset: 0,
        };
        let frontier =
            propose_verified_decode_frontier(&prob, device, &ctx, f16.clone(), f16.clone())
                .unwrap_or_else(|e| panic!("{} G=8 W=128 failed: {e}", gpu.name));

        // Verify `g_tile = 8, sg = 32` (84 live scalars <= 128) is proposed on EVERY GPU!
        let g8_sg32 = frontier
            .entries()
            .find(|e| {
                let c = extract_decode_cfg(e);
                c.w_cap == Some(128)
                    && c.g_tile == 8
                    && c.sg_width == 32
                    && c.register_plan().is_some_and(|p| p.direct_kv_regs)
            })
            .unwrap_or_else(|| {
                panic!(
                    "{}: g_tile=8, w_cap=128, sg=32 direct_kv candidate must be proposed (no arbitrary DECODE_MAX_G_TILE=4 cap!)",
                    gpu.name
                )
            });
        let g8_plan = extract_decode_cfg(g8_sg32).register_plan().unwrap();
        assert_eq!(g8_plan.live_scalar_regs_est(), 84);

        // Verify calibrated winner picks `g_tile == 8` (1x KV pass), beats best `g_tile == 4`,
        // has ZERO missing proofs, and achieves DRAM floor ratio close to 1.0!
        let (win, win_cost) = select_calibrated_winner(&frontier, &physics);
        assert!(
            win_cost.service_load.missing.is_empty(),
            "{} G=8 W=128: unexpected missing proofs {:?}",
            gpu.name, win_cost.service_load.missing,
        );
        let win_cfg = extract_decode_cfg(win);
        assert_eq!(
            win_cfg.g_tile, 8,
            "{} G=8 W=128: calibrated winner must select g_tile=8 (1x KV pass), got g_tile={}",
            gpu.name, win_cfg.g_tile,
        );

        let best_g4_us = frontier
            .entries()
            .filter(|e| extract_decode_cfg(e).g_tile == 4)
            .filter_map(|e| evaluate_dag_plan_critical_path(&entry_to_dag(e), &physics).ok())
            .filter(|c| c.service_load.missing.is_empty())
            .map(|c| c.critical_path_us)
            .fold(f64::INFINITY, f64::min);
        assert!(
            win_cost.critical_path_us < best_g4_us,
            "{} G=8 W=128: g_tile=8 ({:.3}us) must strictly beat g_tile=4 ({:.3}us)",
            gpu.name, win_cost.critical_path_us, best_g4_us,
        );

        let compulsory_kv_bytes = seq_len * u64::from(num_kv_heads) * u64::from(head_dim) * 4;
        let q_bytes = u64::from(num_kv_heads) * u64::from(group_heads) * u64::from(head_dim) * 2;
        let launches = win.alternative.launch_specs();
        // Exact 1.000x KV read pass (zero KV replays thanks to g_tile = 8 == G).
        assert_eq!(
            launches[0].repeated_read_bytes,
            q_bytes * u64::from(win_cfg.split_count - 1),
            "{} G=8 W=128 S=4096: g_tile=8 must incur 0 KV replays",
            gpu.name,
        );
        let actual_bytes =
            launches[0].uncached_global_bytes() + launches[1].uncached_global_bytes();
        let ratio = actual_bytes as f64 / compulsory_kv_bytes as f64;
        let max_ratio = if gpu.num_sms >= 128 { 1.35 } else { 1.25 };
        assert!(
            ratio <= max_ratio,
            "{} G=8 W=128 S=4096: DRAM floor ratio {:.3} > {:.2} (actual={}, compulsory={}, split={})",
            gpu.name, ratio, max_ratio, actual_bytes, compulsory_kv_bytes, win_cfg.split_count,
        );
    }

    // Symbolic G negative control: when `group_heads` is symbolic, omitting larger
    // register-feasible `g_tile` values MUST surface an explicit `FrontierCut::Provider` residual!
    let rtx = build_calibrated_gpu(&rtx_3090_params());
    let sym_ctx = ProviderPlanContext {
        device: rtx.spec(),
        val_equiv: &val_equiv,
        is_prefill: false,
        exact_precision: false,
    };
    let sym_g_prob = DecodeAttentionProblem {
        origin: "sym_g_cut_check".into(),
        head_dim_expr: SymExpr::Const(128),
        head_dim: Extent::exact_value(128).probe(None),
        group_heads: Extent::unbounded().probe(Some(4)),
        num_kv_heads: Extent::exact_value(4).probe(None),
        kv_seq_len: Extent::exact_value(1024).probe(None),
        batch_m: Extent::exact_value(1).probe(None),
        k_format: f16.clone(),
        v_format: f16,
        k_channel_independent: true,
        v_channel_independent: true,
        k_tensor: TensorId(10),
        v_tensor: TensorId(11),
        origin_align_bytes: 16,
        origin_byte_offset: 0,
    };
    let sym_frontier =
        propose_decode_attention_frontier_for_device_spec(&sym_g_prob, rtx.spec(), &sym_ctx)
            .expect("symbolic G frontier must build");
    assert!(
        sym_frontier.cuts.iter().any(|cut| match cut {
            seismic_schedule::planning::providers::FrontierCut::Provider { detail } => {
                detail.contains("symbolic G tile")
            }
            _ => false,
        }),
        "symbolic G with omitted larger legal g_tile must emit an explicit FrontierCut::Provider, got {:?}",
        sym_frontier.cuts,
    );
}

#[test]
fn decode_dtype_derived_qo_width_canonical_epilogue_and_lowered_ir_parity() {
    let val_equiv = ValEquiv::default();
    let physics = build_calibrated_gpu(&rtx_3090_params());
    let device = physics.spec();
    let ctx = ProviderPlanContext {
        device,
        val_equiv: &val_equiv,
        is_prefill: false,
        exact_precision: false,
    };

    // 1. Derived Q/O element width: NEVER hardcode 2B — f16/bf16 derive 2B, f32 derives 4B!
    for (fmt_name, expected_elem_bytes) in [("f16", 2u64), ("bf16", 2u64), ("f32", 4u64)] {
        let fmt = OperandFormat::from_registry_name(fmt_name).expect("valid dense format");
        let prob = DecodeAttentionProblem {
            origin: format!("dtype_qo_{fmt_name}"),
            head_dim_expr: SymExpr::Const(128),
            head_dim: Extent::exact_value(128).probe(None),
            group_heads: Extent::exact_value(4).probe(None),
            num_kv_heads: Extent::exact_value(4).probe(None),
            kv_seq_len: Extent::exact_value(1024).probe(None),
            batch_m: Extent::exact_value(1).probe(None),
            k_format: fmt.clone(),
            v_format: fmt,
            k_channel_independent: true,
            v_channel_independent: true,
            k_tensor: TensorId(10),
            v_tensor: TensorId(11),
            origin_align_bytes: 16,
            origin_byte_offset: 0,
        };
        let frontier = propose_verified_decode_frontier(
            &prob,
            device,
            &ctx,
            prob.k_format.clone(),
            prob.v_format.clone(),
        )
        .unwrap_or_else(|e| panic!("{fmt_name}: {e}"));
        let (win, cost) = select_calibrated_winner(&frontier, &physics);
        assert!(cost.service_load.missing.is_empty());
        let cfg = extract_decode_cfg(win);
        let launches = win.alternative.launch_specs();
        let expected_kv = 1024u64 * 4 * (128 * expected_elem_bytes * 2);
        let expected_q = 4u64 * 4 * 128 * expected_elem_bytes;
        let expected_o = expected_q;
        let expected_p = 4u64 * 4 * u64::from(cfg.split_count) * (128 + 2) * 4;
        assert_eq!(
            launches[0].global_bytes,
            expected_kv + expected_q + expected_p,
            "{fmt_name}: partial global_bytes must use derived {expected_elem_bytes}B Q width"
        );
        assert_eq!(
            launches[1].global_bytes,
            expected_p + expected_o,
            "{fmt_name}: merge global_bytes must use derived {expected_elem_bytes}B O width"
        );
    }

    // 2. Real Seismic decode attention lifted & lowered via `lower_computation_to_loop_ir_with_plan`:
    //    verify (a) canonical epilogue vs non-canonical (extra `sinks` load with `epi == 0`) fail-closed,
    //    (b) Direct grid parity `[M, KV, G]` against lifted `ParFor` axes, and
    //    (c) multi-SG RegisterSplit query/rejoin/merge barriers on ragged G=3,W=96 and G=5,W=96.
    let decode_src = r#"
fn decode_attn_test<dim M, dim T, dim KV, dim G, dim W, A: Float>(
    q:     &[M, KV, G, W] A,
    k:     &[T, KV, W] A,
    v:     &[T, KV, W] A,
    sinks: Option<&[KV, G] f32>,
    scale: f32,
    out:   &mut [M, KV, G, W] A,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let qh: [W] f32 = par for c in 0..W { f32(q[row, kv, g, c]) };
        let (m, l, acc, ok): (f32, f32, [W] f32, bool) = reduce(OnlineSoftmax) for t in 0..T {
            let kv_k: [W] f32 = par for c in 0..W { f32(k[t, kv, c]) };
            let kv_v: [W] f32 = par for c in 0..W { f32(v[t, kv, c]) };
            let dot: f32 = contract for c in 0..W { (qh[c], kv_k[c]) };
            online_softmax_term(dot * scale, kv_v)
        };
        let denom = if let Some(s) = sinks { softmax_sink(m, l, s[kv, g]) } else { l };
        par for c in 0..W {
            out[row, kv, g, c] = A(if ok { acc[c] / max(denom, 1e-30) } else { 0.0 });
        }
    }
}
"#;
    let parsed = parse_module(decode_src).expect("parse decode_attn_test");
    let checked = check_module(decode_src, &parsed).expect("check decode_attn_test");

    fn find_stmt_block_in_loop_ir<'a>(
        stmts: &'a [(StmtId, Stmt)],
        target: StmtId,
    ) -> Option<&'a seismic_loop_ir::Block> {
        for (sid, stmt) in stmts {
            match stmt {
                Stmt::For { body, .. } => {
                    if *sid == target {
                        return Some(body);
                    }
                    if let Some(found) = find_stmt_block_in_loop_ir(&body.stmts, target) {
                        return Some(found);
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if let Some(found) = find_stmt_block_in_loop_ir(&then_block.stmts, target) {
                        return Some(found);
                    }
                    if let Some(found) = find_stmt_block_in_loop_ir(&else_block.stmts, target) {
                        return Some(found);
                    }
                }
                Stmt::While { body, .. } => {
                    if let Some(found) = find_stmt_block_in_loop_ir(&body.stmts, target) {
                        return Some(found);
                    }
                }
                _ => {}
            }
        }
        None
    }

    let f16 = OperandFormat::from_registry_name("f16").expect("f16 format");
    for &(group_heads, head_dim) in &[(3u32, 96u32), (5u32, 96u32)] {
        for has_sink in [false, true] {
            let mut b = StagedBindings::default();
            b.known_dims.insert("M".into(), 1);
            b.known_dims.insert("T".into(), 1024);
            b.known_dims.insert("KV".into(), 4);
            b.known_dims.insert("G".into(), group_heads);
            b.known_dims.insert("W".into(), head_dim);
            b.optional_ports.insert("sinks".into(), has_sink);
            b.reprs.insert("A".into(), representation("f16").unwrap());

            let mono = monomorphize_entry(
                &checked,
                "decode_attn_test",
                b,
                PrecisionContract::default_fidelity_margin(),
            )
            .expect("monomorphize decode_attn_test");
            let lifted = lift_monomorphized_entry(&mono).expect("lift decode_attn_test");
            let program = &lifted.program;

            // Verify lifted top-level `ParFor` has 3 parallel axes `(M=1, KV=4, G)` matching Direct grid.
            let (_, Statement::ParFor { axes, .. }) = &program.body.stmts[0] else {
                panic!("expected outer ParFor(row, kv, g)");
            };
            assert_eq!(axes.len(), 3, "lifted decode attention must have 3 outer parallel axes");

            let red_sid = find_online_softmax_stmt(&program.body).expect("OnlineSoftmax Reduce");
            let origin = SourceOrigin {
                entry_instance: EntryInstanceId(program.source_hash),
                stmt_id: red_sid,
            };
            let mut plan = LoweringPlan::default();
            plan.decisions.insert(
                origin,
                StatementLoweringDecision::Reduce(ReduceLoweringDecision::SplitKvReduce {
                    split_count: 4,
                    homomorphism: SoftmaxHomomorphism::Exp,
                    has_sink,
                }),
            );
            let lowered = lower_computation_to_loop_ir_with_plan(program, origin.entry_instance, &plan)
                .expect("lower decode_attn_test to LoopIR");
            let meta = lowered
                .planned_online_softmax
                .iter()
                .find(|m| m.source_origin == origin)
                .expect("LoweredOnlineSoftmaxMeta must be emitted");
            let reg_loops = meta
                .register_loops
                .as_ref()
                .expect("RegisterDecodeLoops must be emitted");
            let scratch = RegisterSplitScratch::from(reg_loops);
            // Both canonical and sink epilogues have ZERO auxiliary epilogue local scratches (`epi == 0`)!
            assert_eq!(scratch.aux_pro, 0);
            assert_eq!(scratch.aux_kv, 0);
            assert_eq!(scratch.epi, 0);

            let epi_g_body = find_stmt_block_in_loop_ir(
                &lowered.program.body.stmts,
                reg_loops.epilogue_g_for_stmt,
            )
            .expect("lowered epilogue_g_for_stmt must exist in LoopIR");

            let verified_epi = verify_canonical_decode_merge_epilogue(
                epi_g_body,
                meta.m_tensor,
                meta.l_tensor,
                meta.acc_tensor,
                &meta.w_extent,
            );
            assert_eq!(
                verified_epi.is_some(),
                !has_sink,
                "G={group_heads} W={head_dim} has_sink={has_sink}: canonical epilogue verifier must accept pure norm/store and reject extra `sinks` load despite epi==0"
            );

            let prob = DecodeAttentionProblem {
                origin: format!("lowered_G{group_heads}_W{head_dim}_sink{has_sink}"),
                head_dim_expr: meta.w_extent.clone(),
                head_dim: Extent::exact_value(u64::from(head_dim)).probe(None),
                group_heads: Extent::exact_value(u64::from(group_heads)).probe(None),
                num_kv_heads: Extent::exact_value(4).probe(None),
                kv_seq_len: Extent::exact_value(1024).probe(None),
                batch_m: Extent::exact_value(1).probe(None),
                k_format: f16.clone(),
                v_format: f16.clone(),
                k_channel_independent: true,
                v_channel_independent: true,
                k_tensor: TensorId(1),
                v_tensor: TensorId(2),
                origin_align_bytes: 16,
                origin_byte_offset: 0,
            };
            let evidence = DecodeLoweringEvidence::inspect_statement(
                program,
                red_sid,
                SoftmaxHomomorphism::Exp,
                has_sink,
                TensorId(1),
                TensorId(2),
            )
            .expect("inspect lowered decode statement");
            assert_eq!(evidence.canonical_epilogue(), verified_epi);
            let visits = DecodeVisitProvenance::from_problem_proven_uniform(&prob);
            let frontier = propose_decode_attention_frontier_with_lowering(
                &prob,
                device,
                &ctx,
                origin,
                &evidence,
                visits,
            )
            .expect("decode frontier with lowered epilogue witness must build");

            // Check Direct grid parity (`[M=1, KV=4, G]`) and zero hidden SMEM promotions!
            let direct_1sg = frontier
                .entries()
                .find(|e| {
                    let c = extract_decode_cfg(e);
                    c.execution == DecodeExecution::Direct && c.num_sg == 1
                })
                .expect("1-SG Direct candidate must exist");
            assert_eq!(
                direct_1sg.alternative.physical_spec.estimated_grid,
                [1, 4, u64::from(group_heads)],
                "Direct estimated_grid must match lowered 3D ParFor [M, KV, G]"
            );
            assert_eq!(direct_1sg.local_layout.total_smem_bytes, 0);

            // Check multi-SG RegisterSplit barrier & merge-epilogue parity on ragged tiles:
            let g_tile_ragged = if group_heads == 3 { 2 } else { 4 };
            let multi_sg = frontier
                .entries()
                .find(|e| {
                    let c = extract_decode_cfg(e);
                    c.w_cap == Some(128)
                        && c.g_tile == g_tile_ragged
                        && c.num_sg == 4
                        && c.split_count == 4
                })
                .expect("multi-SG ragged RegisterSplit candidate must exist");
            let m_cfg = extract_decode_cfg(multi_sg);
            let m_plan = m_cfg.register_plan().unwrap();
            let launches = multi_sg.alternative.launch_specs();
            let g_blocks = u64::from(group_heads.div_ceil(g_tile_ragged));
            // Exact lowered CTA barrier count in `attention_decode.rs`:
            // 2*G (QueryPublish+QueryRelease) + g_blocks (TokenRejoin) + 2*G*merge_passes (AccumulatorPublish+Release)
            let expected_partial_barriers = 2 * u64::from(group_heads)
                + g_blocks
                + 2 * u64::from(group_heads) * u64::from(m_plan.merge_passes);
            assert_eq!(
                launches[0].dynamic_barriers_per_cta,
                EventDemand::Exact(expected_partial_barriers),
                "G={group_heads} g_tile={g_tile_ragged} num_sg=4: Partial CTA barriers must match attention_decode.rs"
            );

            let dag = entry_to_dag(multi_sg);
            let cost = evaluate_dag_plan_critical_path(&dag, &physics)
                .expect("multi-SG RegisterSplit DAG must evaluate");
            if !has_sink {
                assert_eq!(launches[1].dynamic_barriers_per_cta, EventDemand::Exact(1));
                assert!(launches[1].workgroup_traffic.is_some());
                assert!(
                    cost.service_load.missing.is_empty(),
                    "canonical lowered epilogue must produce ZERO missing proofs, got {:?}",
                    cost.service_load.missing
                );
            } else {
                // Non-canonical `sinks` epilogue MUST fail closed on Merge (never fabricate SMEM reads/barriers)!
                assert_eq!(launches[1].dynamic_barriers_per_cta, EventDemand::Unresolved);
                assert!(launches[1].workgroup_traffic.is_none());
                assert!(cost
                    .service_load
                    .missing
                    .contains(MissingServiceRates::WORKGROUP_TRAFFIC));
                assert!(cost
                    .service_load
                    .missing
                    .contains(MissingServiceRates::BARRIER_COUNT));
            }
        }
    }
}

#[test]
fn production_partition_wires_canonical_epilogue_actual_qo_formats_and_asymmetric_if_controls() {
    let f16 = OperandFormat::from_registry_name("f16").expect("f16");
    let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32");

    let decode_src = r#"
fn decode_prod_test<dim M, dim T, dim KV, dim G, dim W, Q: Float, K: Repr, V: Repr, O: Float>(
    q:     &[M, KV, G, W] Q,
    k:     &[T, KV, W] K,
    v:     &[T, KV, W] V,
    sinks: Option<&[KV, G] f32>,
    scale: f32,
    out:   &mut [M, KV, G, W] O,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let qh: [W] f32 = par for c in 0..W { f32(q[row, kv, g, c]) };
        let (m, l, acc, ok): (f32, f32, [W] f32, bool) = reduce(OnlineSoftmax) for t in 0..T {
            let kv_k: [W] f32 = par for c in 0..W { f32(k[t, kv, c]) };
            let kv_v: [W] f32 = par for c in 0..W { f32(v[t, kv, c]) };
            let dot: f32 = contract for c in 0..W { (qh[c], kv_k[c]) };
            online_softmax_term(dot * scale, kv_v)
        };
        let denom = if let Some(s) = sinks { softmax_sink(m, l, s[kv, g]) } else { l };
        par for c in 0..W {
            out[row, kv, g, c] = O(if ok { acc[c] / max(denom, 1e-30) } else { 0.0 });
        }
    }
}
"#;
    let parsed = parse_module(decode_src).expect("parse decode_prod_test");
    let checked = check_module(decode_src, &parsed).expect("check decode_prod_test");

    let lift_case = |q_name: &str, k_name: &str, v_name: &str, o_name: &str, has_sink: bool| {
        let mut b = StagedBindings::default();
        b.known_dims.insert("M".into(), 1);
        b.known_dims.insert("T".into(), 4096);
        b.known_dims.insert("KV".into(), 4);
        b.known_dims.insert("G".into(), 4);
        b.known_dims.insert("W".into(), 128);
        b.optional_ports.insert("sinks".into(), has_sink);
        b.reprs.insert("Q".into(), representation(q_name).expect("Q repr"));
        b.reprs.insert("K".into(), representation(k_name).expect("K repr"));
        b.reprs.insert("V".into(), representation(v_name).expect("V repr"));
        b.reprs.insert("O".into(), representation(o_name).expect("O repr"));
        let mono = monomorphize_entry(
            &checked,
            "decode_prod_test",
            b,
            PrecisionContract::default_fidelity_margin(),
        )
        .unwrap_or_else(|e| panic!("monomorphize Q={q_name} K={k_name} V={v_name} O={o_name}: {e:?}"));
        lift_monomorphized_entry(&mono)
            .unwrap_or_else(|e| panic!("lift Q={q_name} K={k_name} V={v_name} O={o_name}: {e:?}"))
            .program
    };

    // 1. Real production `partition.rs` (`build_plan_graph_for_device_spec` ->
    //    `propose_plan_graph_alternatives_for_device_spec` -> `search_optimal_partition_plan`)
    //    on canonical dense f16 decode attention across M4 Pro, RTX 5090, and V710:
    //    canonical RegisterSplit merge MUST resolve cleanly with ZERO WORKGROUP_TRAFFIC /
    //    BARRIER_COUNT missing proofs!
    let canon_prog = lift_case("f16", "f16", "f16", "f16", false);
    for gpu in [m4_pro_params(), rtx_5090_params(), vulkan_v710_params()] {
        let physics = build_calibrated_gpu(&gpu);
        let device = physics.spec();
        let graph = build_plan_graph_for_device_spec(
            &canon_prog,
            device,
            &canon_prog.precision,
            Some(1),
            None,
        )
        .expect("build_plan_graph_for_device_spec on canonical decode attention");
        let proposed = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &canon_prog,
            false,
            device,
            false,
            None,
        )
        .expect("propose_plan_graph_alternatives_for_device_spec on canonical decode");

        let mut saw_resolved_reg_split = false;
        for alt in &proposed.alternatives {
            if let Some(unit) = alt.launch_units.first() {
                if let TypedOpExecutionPayload::ReduceAttention(
                    ReduceAttentionPayload::DecodeSplitKv(cfg),
                ) = &unit.payload
                {
                    if matches!(cfg.execution, DecodeExecution::RegisterSplit(p) if p.w_cap >= 128)
                        && alt.launch_units.len() == 2
                    {
                        let merge_spec = &alt.launch_units[1].launch_payload.physical_spec;
                        assert!(
                            merge_spec.workgroup_traffic.is_some(),
                            "{}: production partition RegisterSplit merge must have verified workgroup_traffic ({})",
                            gpu.name, merge_spec.id
                        );
                        assert_eq!(
                            merge_spec.dynamic_barriers_per_cta,
                            EventDemand::Exact(1),
                            "{}: production partition RegisterSplit merge must have Exact(1) barrier ({})",
                            gpu.name, merge_spec.id
                        );
                        let dag = DagPlanCandidate {
                            id: alt.alternative.physical_spec.id.clone(),
                            nodes: alt
                                .launch_units
                                .iter()
                                .map(|u| DagLaunchNode {
                                    id: u.launch_payload.physical_spec.id.clone(),
                                    launch: u.launch_payload.physical_spec.clone(),
                                    residency: None,
                                })
                                .collect(),
                            edges: alt.internal_edges.clone(),
                            exchanges: Vec::new(),
                        };
                        let cost = evaluate_dag_plan_critical_path(&dag, &physics)
                            .expect("production partition RegisterSplit DAG must evaluate");
                        assert!(
                            !cost.service_load.missing.contains(MissingServiceRates::WORKGROUP_TRAFFIC)
                                && !cost.service_load.missing.contains(MissingServiceRates::BARRIER_COUNT),
                            "{}: production partition canonical RegisterSplit {} must have ZERO WORKGROUP_TRAFFIC/BARRIER_COUNT missing proofs, got {:?}",
                            gpu.name, alt.alternative.physical_spec.id, cost.service_load.missing
                        );
                        saw_resolved_reg_split = true;
                    }
                }
            }
        }
        assert!(
            saw_resolved_reg_split,
            "{}: production partition must emit resolved canonical RegisterSplit candidates",
            gpu.name
        );

        // Drive `search_optimal_partition_plan` with `SearchObjective::Optimize` using
        // the production `propose_plan_graph_alternatives_for_device_spec` output!
        let op = StepOperatorNode {
            node_idx: 0,
            entry_name: "prod_decode_attn".into(),
            bindings_signature: "prod_decode_f16_s4096".into(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("1".into()),
                col_extent: Some("128".into()),
                row_owned_cta: true,
            },
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate {
                smem_bytes: 0,
                regs_per_thread: 80,
            },
            shared_input_key: None,
            inputs: Vec::new(),
            outputs: Vec::new(),
        };
        let alts = proposed.alternatives;
        let search_res = search_optimal_partition_plan(
            &[op],
            &physics,
            &GlobalSearchConfig {
                objective: SearchObjective::Optimize,
                ..Default::default()
            },
            |ctx| match ctx.node_positions {
                [0] => alts.clone(),
                _ => Vec::new(),
            },
        )
        .unwrap_or_else(|e| panic!("{}: search_optimal_partition_plan failed: {e:?}", gpu.name));
        let win_id = search_res.chosen_alternatives[0];
        let win_alt = search_res.arena.get(win_id);
        let TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(win_cfg)) =
            &win_alt.alternative.payload
        else {
            panic!("{}: expected DecodeSplitKv winner", gpu.name);
        };
        assert!(
            matches!(win_cfg.execution, DecodeExecution::RegisterSplit(_)) && win_cfg.split_count > 1,
            "{}: production search_optimal_partition_plan at T=4096 must select RegisterSplit, got {:?}",
            gpu.name, win_cfg
        );
        assert!(
            !search_res
                .winning_cost
                .service_load
                .missing
                .contains(MissingServiceRates::WORKGROUP_TRAFFIC)
                && !search_res
                    .winning_cost
                    .service_load
                    .missing
                    .contains(MissingServiceRates::BARRIER_COUNT),
            "{}: production search_optimal_partition_plan winner must have ZERO WORKGROUP_TRAFFIC/BARRIER_COUNT missing proofs, got {:?}",
            gpu.name, search_res.winning_cost.service_load.missing
        );
        // Verify the DecodeSplitKv Partial + Merge launch units themselves have ZERO missing proofs!
        for unit in &win_alt.launch_units {
            if matches!(
                unit.payload,
                TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(_))
            ) {
                let s = &unit.launch_payload.physical_spec;
                assert!(
                    s.workgroup_traffic.is_some(),
                    "{}: winning DecodeSplitKv unit {} must have verified workgroup_traffic",
                    gpu.name, s.id
                );
                assert!(
                    s.dynamic_barriers_per_cta != EventDemand::Unresolved,
                    "{}: winning DecodeSplitKv unit {} must have resolved barriers",
                    gpu.name, s.id
                );
            }
        }
    }

    // 2. Real production `partition.rs` on non-canonical `sinks` decode attention (`epi == 0`!):
    //    MUST fail closed on RegisterSplit merge (`WORKGROUP_TRAFFIC | BARRIER_COUNT`)!
    let sink_prog = lift_case("f16", "f16", "f16", "f16", true);
    let rtx_physics = build_calibrated_gpu(&rtx_5090_params());
    let rtx_dev = rtx_physics.spec();
    let sink_graph = build_plan_graph_for_device_spec(
        &sink_prog,
        rtx_dev,
        &sink_prog.precision,
        Some(1),
        None,
    )
    .expect("build_plan_graph on sink decode");
    let sink_proposed = propose_plan_graph_alternatives_for_device_spec(
        &sink_graph,
        &sink_prog,
        false,
        rtx_dev,
        false,
        None,
    )
    .expect("propose_plan_graph_alternatives on sink decode");
    let mut saw_sink_reg_split = false;
    for alt in &sink_proposed.alternatives {
        if let Some(unit) = alt.launch_units.first() {
            if let TypedOpExecutionPayload::ReduceAttention(
                ReduceAttentionPayload::DecodeSplitKv(cfg),
            ) = &unit.payload
            {
                if matches!(cfg.execution, DecodeExecution::RegisterSplit(p) if p.w_cap >= 128)
                    && alt.launch_units.len() == 2
                {
                    let merge_spec = &alt.launch_units[1].launch_payload.physical_spec;
                    assert!(
                        merge_spec.workgroup_traffic.is_none(),
                        "production sink decode merge must fail closed with workgroup_traffic=None"
                    );
                    assert_eq!(
                        merge_spec.dynamic_barriers_per_cta,
                        EventDemand::Unresolved,
                        "production sink decode merge must fail closed with EventDemand::Unresolved"
                    );
                    saw_sink_reg_split = true;
                }
            }
        }
    }
    assert!(saw_sink_reg_split, "sink decode must emit RegisterSplit candidates that fail closed on merge");

    // 3. Mixed/narrow KV (`f16` Q/O + `AffineK8`/`AffineV4`, `f32` Q + `f16` O + `AffineK8`/`AffineV4`,
    //    and `f16` Q + `f32` O + `f16` K/V) through REAL production `partition.rs`:
    //    verify Q is priced from ACTUAL Q format and O from ACTUAL O format (NEVER K/V!).
    let k8_fmt = OperandFormat::from_registry_name("AffineK8").expect("AffineK8");
    let v4_fmt = OperandFormat::from_registry_name("AffineV4").expect("AffineV4");
    for (label, q_name, k_name, v_name, o_name, q_bytes_per_elem, o_bytes_per_elem, expected_kv_row_bytes) in [
        ("f16_qo_k8v4", "f16", "AffineK8", "AffineV4", "f16", 2u64, 2u64, None),
        ("f32q_f16o_k8v4", "f32", "AffineK8", "AffineV4", "f16", 4u64, 2u64, None),
        ("f16q_f32o_f16kv", "f16", "f16", "f16", "f32", 2u64, 4u64, Some(128u64 * 2 * 2)),
    ] {
        let prog = lift_case(q_name, k_name, v_name, o_name, false);
        let red_sid = find_online_softmax_stmt(&prog.body).expect("OnlineSoftmax Reduce");
        let evidence = DecodeLoweringEvidence::inspect_statement(
            &prog,
            red_sid,
            SoftmaxHomomorphism::Exp,
            false,
            TensorId(1),
            TensorId(2),
        )
        .unwrap_or_else(|e| panic!("{label}: inspect_statement failed: {e}"));
        let acts = evidence
            .activations()
            .unwrap_or_else(|| panic!("{label}: must derive actual Q/O activation formats"));
        assert_eq!(
            acts.q_format.name(),
            q_name,
            "{label}: derived q_format must match actual Q tensor"
        );
        assert_eq!(
            acts.o_format.name(),
            o_name,
            "{label}: derived o_format must match actual O tensor"
        );
        assert!(
            evidence.canonical_epilogue().is_some(),
            "{label}: canonical epilogue must verify"
        );

        let graph = build_plan_graph_for_device_spec(
            &prog,
            rtx_dev,
            &prog.precision,
            Some(1),
            None,
        )
        .unwrap_or_else(|e| panic!("{label}: build_plan_graph failed: {e:?}"));
        let proposed = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &prog,
            false,
            rtx_dev,
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("{label}: propose_plan_graph_alternatives failed: {e:?}"));

        let reg_alt = proposed
            .alternatives
            .iter()
            .find(|alt| {
                alt.launch_units.len() == 2
                    && matches!(
                        alt.launch_units[0].payload,
                        TypedOpExecutionPayload::ReduceAttention(
                            ReduceAttentionPayload::DecodeSplitKv(cfg)
                        ) if matches!(cfg.execution, DecodeExecution::RegisterSplit(p) if p.w_cap == 128)
                            && cfg.g_tile == 4
                    )
            })
            .unwrap_or_else(|| panic!("{label}: expected bounded RegisterSplit (g_tile=4) alternative from partition.rs"));
        let TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(cfg)) =
            reg_alt.launch_units[0].payload
        else {
            unreachable!();
        };
        let partial_spec = &reg_alt.launch_units[0].launch_payload.physical_spec;
        let merge_spec = &reg_alt.launch_units[1].launch_payload.physical_spec;

        let expected_q = 4u64 * 4 * 128 * q_bytes_per_elem;
        let expected_o = 4u64 * 4 * 128 * o_bytes_per_elem;
        let expected_p = 4u64 * 4 * u64::from(cfg.split_count) * (128 + 2) * 4;
        // With `g_tile == 4 == G` (`g_blocks == 1`), KV replay is 0, so production
        // `partition.rs`'s `partial_spec.repeated_read_bytes` is PURELY `(split_count - 1) * q_bytes`,
        // proving Q is priced strictly from actual `q_format` (2B for f16, 4B for f32), NEVER K!
        assert_eq!(
            partial_spec.repeated_read_bytes,
            expected_q * u64::from(cfg.split_count - 1),
            "{label}: production partition repeated_read_bytes must use actual Q width ({q_bytes_per_elem}B), not K ({k_name})"
        );
        // Also verify exact standalone provider bytes on the actual K/V codecs
        // (`AffineK8`/`AffineV4` or `f16`) using the production `evidence` returned by
        // `DecodeLoweringEvidence::inspect_statement`:
        let expected_kv = if let Some(kv_row_b) = expected_kv_row_bytes {
            4096u64 * 4 * kv_row_b
        } else {
            let k_plane_bytes = 128u64 + (128 / 32) * 2 * 2; // 1B codes + 2*f16 coeffs per 32
            let v_plane_bytes = 64u64 + (128 / 32) * 2 * 2;  // 0.5B codes + 2*f16 coeffs per 32
            4096u64 * 4 * (k_plane_bytes + v_plane_bytes)
        };
        let val_equiv_case = ValEquiv::default();
        let ctx_case = ProviderPlanContext {
            device: rtx_dev,
            val_equiv: &val_equiv_case,
            is_prefill: false,
            exact_precision: false,
        };
        let direct_prob = DecodeAttentionProblem {
            origin: format!("evidence_{label}"),
            head_dim_expr: SymExpr::Const(128),
            head_dim: Extent::exact_value(128).probe(None),
            group_heads: Extent::exact_value(4).probe(None),
            num_kv_heads: Extent::exact_value(4).probe(None),
            kv_seq_len: Extent::exact_value(4096).probe(None),
            batch_m: Extent::exact_value(1).probe(None),
            k_format: OperandFormat::from_registry_name(k_name).unwrap(),
            v_format: OperandFormat::from_registry_name(v_name).unwrap(),
            k_channel_independent: true,
            v_channel_independent: true,
            k_tensor: TensorId(1),
            v_tensor: TensorId(2),
            origin_align_bytes: 16,
            origin_byte_offset: 0,
        };
        let direct_visits = DecodeVisitProvenance::from_problem_proven_uniform(&direct_prob);
        let direct_frontier = propose_decode_attention_frontier_with_lowering(
            &direct_prob,
            rtx_dev,
            &ctx_case,
            evidence.source_origin(),
            &evidence,
            direct_visits,
        )
        .unwrap_or_else(|e| panic!("{label}: propose_decode_attention_frontier_with_lowering failed: {e}"));
        let direct_reg = direct_frontier
            .entries()
            .find(|e| {
                let c = extract_decode_cfg(e);
                c.w_cap == cfg.w_cap
                    && c.g_tile == cfg.g_tile
                    && c.split_count == cfg.split_count
                    && c.num_sg == cfg.num_sg
                    && c.sg_width == cfg.sg_width
            })
            .unwrap_or_else(|| panic!("{label}: matching RegisterSplit candidate not found"));
        let direct_launches = direct_reg.alternative.launch_specs();
        assert_eq!(
            direct_launches[0].global_bytes,
            expected_kv + expected_q + expected_p,
            "{label}: partial global_bytes must price Q from actual {q_name} ({q_bytes_per_elem}B), NOT K ({k_name})"
        );
        assert_eq!(
            direct_launches[1].global_bytes,
            expected_p + expected_o,
            "{label}: merge global_bytes must price O from actual {o_name} ({o_bytes_per_elem}B), NOT V ({v_name})"
        );
        // And in the composed production `RegionAlternative`, the merge launch couples
        // the `out` store epilogue (`+expected_o`), so `merge_spec.global_bytes` reflects
        // the actual `o_format` width (`expected_p + 2 * expected_o`)!
        assert_eq!(
            merge_spec.global_bytes,
            expected_p + 2 * expected_o,
            "{label}: composed production merge global_bytes must scale strictly with actual O ({o_name}, {o_bytes_per_elem}B)"
        );
        assert!(
            merge_spec.workgroup_traffic.is_some()
                && merge_spec.dynamic_barriers_per_cta == EventDemand::Exact(1),
            "{label}: canonical merge must resolve cleanly in production partition.rs"
        );
    }

    // Also verify direct `propose_decode_attention_frontier_for_device_spec` (without lowered
    // epilogue witness) FAILS CLOSED on RegisterSplit merge — confirming `STANDARD_NORM_STORE`
    // shortcut is completely removed!
    let val_equiv = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device: rtx_dev,
        val_equiv: &val_equiv,
        is_prefill: false,
        exact_precision: false,
    };
    let unverified_prob = DecodeAttentionProblem {
        origin: "unverified_no_shortcut".into(),
        head_dim_expr: SymExpr::Const(128),
        head_dim: Extent::exact_value(128).probe(None),
        group_heads: Extent::exact_value(4).probe(None),
        num_kv_heads: Extent::exact_value(4).probe(None),
        kv_seq_len: Extent::exact_value(1024).probe(None),
        batch_m: Extent::exact_value(1).probe(None),
        k_format: k8_fmt.clone(),
        v_format: v4_fmt.clone(),
        k_channel_independent: true,
        v_channel_independent: true,
        k_tensor: TensorId(10),
        v_tensor: TensorId(11),
        origin_align_bytes: 16,
        origin_byte_offset: 0,
    };
    let unverified_frontier =
        propose_decode_attention_frontier_for_device_spec(&unverified_prob, rtx_dev, &ctx)
            .expect("unverified frontier must still build");
    let unverified_reg = unverified_frontier
        .entries()
        .find(|e| matches!(extract_decode_cfg(e).execution, DecodeExecution::RegisterSplit(_)))
        .expect("RegisterSplit candidate must exist");
    let unverified_merge = &unverified_reg.alternative.launch_specs()[1];
    assert!(
        unverified_merge.workgroup_traffic.is_none(),
        "propose_decode_attention_frontier_for_device_spec without verified epilogue must fail closed on merge workgroup_traffic"
    );
    assert_eq!(
        unverified_merge.dynamic_barriers_per_cta,
        EventDemand::Unresolved,
        "propose_decode_attention_frontier_for_device_spec without verified epilogue must fail closed on merge barriers"
    );

    // Also verify mixed Q=f32 / O=f16 on AffineK8/AffineV4 via direct `propose_verified_decode_frontier`:
    let mixed_frontier = propose_verified_decode_frontier(
        &unverified_prob,
        rtx_dev,
        &ctx,
        f32_fmt.clone(),
        f16.clone(),
    )
    .expect("mixed f32 Q / f16 O with AffineK8/V4 must build");
    let f16_qo_frontier = propose_verified_decode_frontier(
        &unverified_prob,
        rtx_dev,
        &ctx,
        f16.clone(),
        f16.clone(),
    )
    .expect("f16 Q/O with AffineK8/V4 must build");
    let mixed_entry = mixed_frontier
        .entries()
        .find(|e| {
            let c = extract_decode_cfg(e);
            c.w_cap == Some(128) && c.g_tile == 4 && c.split_count == 4 && c.num_sg == 2
        })
        .expect("mixed RegisterSplit candidate");
    let f16_entry = f16_qo_frontier
        .entries()
        .find(|e| {
            let c = extract_decode_cfg(e);
            c.w_cap == Some(128) && c.g_tile == 4 && c.split_count == 4 && c.num_sg == 2
        })
        .expect("f16 RegisterSplit candidate");
    let q_delta = 4u64 * 4 * 128 * (4 - 2);
    assert_eq!(
        mixed_entry.alternative.launch_specs()[0].global_bytes
            - f16_entry.alternative.launch_specs()[0].global_bytes,
        q_delta,
        "f32 Q vs f16 Q on identical AffineK8/V4 KV must increase partial global_bytes by exact Q width delta"
    );
    assert_eq!(
        mixed_entry.alternative.launch_specs()[1].global_bytes,
        f16_entry.alternative.launch_specs()[1].global_bytes,
        "identical f16 O must keep merge global_bytes identical"
    );

    // 4. Exact branch-count parity inside `Stmt::If` in `verify_canonical_decode_merge_epilogue`:
    //    asymmetric `then` vs `else` SMEM reads MUST fail closed (`None`), never upper-bound via `max`!
    let m_tid = TensorId(100);
    let l_tid = TensorId(101);
    let acc_tid = TensorId(102);
    let out_tid = TensorId(103);
    let w_ext = SymExpr::Const(128);
    let c_ax = AxisId(7);
    let mk_block = |stmts: Vec<(StmtId, Stmt)>| Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: Vec::new(),
        stmts,
        yields: Vec::new(),
        local_scratches: Vec::new(),
    };
    let load_l = (
        StmtId(1),
        Stmt::Load {
            dst: ValId(1),
            tensor: l_tid,
            indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
            dtype: DType::F32,
            scope: ControlScopeId(0),
            component: None,
        },
    );
    let load_acc = (
        StmtId(2),
        Stmt::Load {
            dst: ValId(2),
            tensor: acc_tid,
            indices: vec![PureExpr::Axis(c_ax)],
            dtype: DType::F32,
            scope: ControlScopeId(0),
            component: None,
        },
    );
    let store_out = (
        StmtId(3),
        Stmt::Store {
            tensor: out_tid,
            indices: vec![PureExpr::Axis(c_ax)],
            value: PureExpr::Val(ValId(2)),
            scope: ControlScopeId(0),
        },
    );
    let cond = PureExpr::Const(ReferenceScalar::Bool(true));

    // (a) Asymmetric inner `If` inside `0..W` loop (`then` reads `acc` & stores `out`, `else` only stores):
    let asym_inner_loop = (
        StmtId(10),
        Stmt::For {
            domain: WorkDomainId(1),
            axis: c_ax,
            start: SymExpr::Const(0),
            end: w_ext.clone(),
            step: SymExpr::Const(1),
            parallel: true,
            carries: Vec::new(),
            body: mk_block(vec![(
                StmtId(11),
                Stmt::If {
                    cond: cond.clone(),
                    then_block: mk_block(vec![load_acc.clone(), store_out.clone()]),
                    else_block: mk_block(vec![store_out.clone()]),
                    joins: Vec::new(),
                },
            )]),
        },
    );
    let asym_inner_block = mk_block(vec![load_l.clone(), asym_inner_loop]);
    assert!(
        verify_canonical_decode_merge_epilogue(&asym_inner_block, m_tid, l_tid, acc_tid, &w_ext)
            .is_none(),
        "asymmetric inner Stmt::If (acc read in then only) must fail closed with None"
    );

    // (b) Asymmetric outer `If` (`then` loads `l`, `else` is empty):
    let sym_inner_loop = (
        StmtId(20),
        Stmt::For {
            domain: WorkDomainId(1),
            axis: c_ax,
            start: SymExpr::Const(0),
            end: w_ext.clone(),
            step: SymExpr::Const(1),
            parallel: true,
            carries: Vec::new(),
            body: mk_block(vec![(
                StmtId(21),
                Stmt::If {
                    cond: cond.clone(),
                    then_block: mk_block(vec![load_acc.clone(), store_out.clone()]),
                    else_block: mk_block(vec![load_acc.clone(), store_out.clone()]),
                    joins: Vec::new(),
                },
            )]),
        },
    );
    let asym_outer_block = mk_block(vec![
        (
            StmtId(22),
            Stmt::If {
                cond: cond.clone(),
                then_block: mk_block(vec![load_l.clone()]),
                else_block: mk_block(Vec::new()),
                joins: Vec::new(),
            },
        ),
        sym_inner_loop.clone(),
    ]);
    assert!(
        verify_canonical_decode_merge_epilogue(&asym_outer_block, m_tid, l_tid, acc_tid, &w_ext)
            .is_none(),
        "asymmetric outer Stmt::If (l read in then only) must fail closed with None"
    );

    // (c) Symmetric outer `If` + symmetric inner `If`: exact counts match on both branches -> verified!
    let sym_both_block = mk_block(vec![
        (
            StmtId(30),
            Stmt::If {
                cond,
                then_block: mk_block(vec![load_l.clone()]),
                else_block: mk_block(vec![load_l]),
                joins: Vec::new(),
            },
        ),
        sym_inner_loop,
    ]);
    let verified =
        verify_canonical_decode_merge_epilogue(&sym_both_block, m_tid, l_tid, acc_tid, &w_ext)
            .expect("symmetric outer+inner Stmt::If must verify with exact access counts");
    assert_eq!(verified.scalar_ml_reads_per_lane(), 1);
    assert_eq!(verified.element_ml_reads(), 0);
    assert_eq!(verified.element_acc_reads(), 1);
}

#[test]
fn decode_visit_provenance_fails_closed_on_mismatched_malformed_and_ragged_zero_rows() {
    let physics = build_calibrated_gpu(&rtx_5090_params());
    let device = physics.spec();
    let f16 = OperandFormat::from_registry_name("f16").expect("f16");
    let evidence = inspected_canonical_decode_evidence("f16", "f16", "f16", "f16");
    assert!(
        evidence
            .canonical_epilogue()
            .expect("canonical epilogue")
            .requires_nonempty_ok(),
        "canonical decode epilogue guards normalization with `if ok`"
    );

    let val_equiv = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device,
        val_equiv: &val_equiv,
        is_prefill: false,
        exact_precision: false,
    };

    // 1. Direct provenance validation: malformed & mismatched traversals MUST fail closed
    //    (never silently collapse to `Unobserved` / fabricated uniform).
    let ragged_0_7 = HistoryTraversal::PerRow(Arc::from([0u32, 7]));
    let ragged_0_8 = HistoryTraversal::PerRow(Arc::from([0u32, 8]));
    let short_1row = HistoryTraversal::PerRow(Arc::from([4u32]));
    let bad_causal = HistoryTraversal::Causal { last_row: 0 };

    assert!(
        DecodeVisitProvenance::from_observed(2, &ragged_0_7, Some(8)).is_err(),
        "ragged [0, 7] disagrees with proven exact KV bound 8 and must fail closed"
    );
    assert!(
        DecodeVisitProvenance::from_observed(2, &ragged_0_8, Some(8)).is_err(),
        "ragged [0, 8] has issued=8 != 2*8 for proven exact uniform KV bound 8 and must fail closed"
    );
    assert!(
        DecodeVisitProvenance::from_observed(2, &short_1row, None).is_err(),
        "1-row traversal for batch_m=2 must fail closed"
    );
    assert!(
        DecodeVisitProvenance::from_observed(2, &bad_causal, None).is_err(),
        "impossible Causal(last_row=0) for batch_m=2 must fail closed"
    );

    // Also prove `propose_decode_attention_frontier_with_lowering` fails closed if
    // Observed([0, 7]) is paired with exact or priced KV bound 8 (mismatch!).
    let observed_0_7 = DecodeVisitProvenance::from_observed(2, &ragged_0_7, None)
        .expect("ragged [0, 7] is valid when KV domain is not statically fixed to 8");
    assert!(!observed_0_7.proves_all_rows_nonempty());

    let mk_prob = |kv_probe| DecodeAttentionProblem {
        origin: "ragged_0_7_check".into(),
        head_dim_expr: SymExpr::Const(128),
        head_dim: Extent::exact_value(128).probe(None),
        group_heads: Extent::exact_value(4).probe(None),
        num_kv_heads: Extent::exact_value(4).probe(None),
        kv_seq_len: kv_probe,
        batch_m: Extent::exact_value(2).probe(None),
        k_format: f16.clone(),
        v_format: f16.clone(),
        k_channel_independent: true,
        v_channel_independent: true,
        k_tensor: evidence.witness().k_tensor(),
        v_tensor: evidence.witness().v_tensor(),
        origin_align_bytes: 16,
        origin_byte_offset: 0,
    };

    assert!(
        propose_decode_attention_frontier_with_lowering(
            &mk_prob(Extent::exact_value(8).probe(None)),
            device,
            &ctx,
            evidence.source_origin(),
            &evidence,
            observed_0_7,
        )
        .is_err(),
        "Observed([0, 7]) paired with Exact(8) must fail closed"
    );
    assert!(
        propose_decode_attention_frontier_with_lowering(
            &mk_prob(Extent::unbounded().probe(Some(8))),
            device,
            &ctx,
            evidence.source_origin(),
            &evidence,
            observed_0_7,
        )
        .is_err(),
        "Observed([0, 7]) paired with priced KV bound 8 must fail closed"
    );

    // 2. End-to-end production `partition.rs` on a static `M=2, T=8` decode kernel:
    //    passing ragged `[0, 7]` or malformed `[4]` MUST return `Err(...)` instead of
    //    dropping `visits` to `None` and fabricating uniform!
    let static_m2_t8_src = r#"
fn decode_m2_t8<dim M, dim KV, dim G, dim T, dim W, A: Float>(
    q:     &[M, KV, G, W] A,
    k:     &[T, KV, W] A,
    v:     &[T, KV, W] A,
    scale: f32,
    out:   &mut [M, KV, G, W] A,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let qh: [W] f32 = par for c in 0..W { f32(q[row, kv, g, c]) };
        let (_m, l, acc, ok): (f32, f32, [W] f32, bool) =
            reduce(OnlineSoftmax) for tok in 0..T {
                let kv_k: [W] f32 = par for c in 0..W { f32(k[tok, kv, c]) };
                let kv_v: [W] f32 = par for c in 0..W { f32(v[tok, kv, c]) };
                let dot: f32 = contract for c in 0..W { (qh[c], kv_k[c]) };
                online_softmax_term(dot * scale, kv_v)
            };
        par for c in 0..W {
            out[row, kv, g, c] = A(if ok { acc[c] / max(l, 1e-30) } else { 0.0 });
        }
    }
}
"#;
    let parsed = parse_module(static_m2_t8_src).expect("parse decode_m2_t8");
    let checked = check_module(static_m2_t8_src, &parsed).expect("check decode_m2_t8");
    let mut b = StagedBindings::default();
    b.reprs.insert("A".into(), representation("f16").expect("f16"));
    for (dim, val) in [("M", 2u32), ("KV", 4), ("G", 4), ("T", 8), ("W", 128)] {
        b.known_dims.insert(dim.into(), val);
    }
    let mono = monomorphize_entry(
        &checked,
        "decode_m2_t8",
        b,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize decode_m2_t8");
    let prog = lift_monomorphized_entry(&mono)
        .expect("lift decode_m2_t8")
        .program;
    let mut graph = build_plan_graph_for_device_spec(&prog, device, &prog.precision, Some(2), None)
        .expect("build plan graph for M=2, T=8");

    for (label, bad_trav) in [
        ("ragged_[0,7]_vs_T8", &ragged_0_7),
        ("ragged_[0,8]_vs_T8", &ragged_0_8),
        ("malformed_1row_for_M2", &short_1row),
    ] {
        graph.history_tokens.insert(
            EntryInstanceId(prog.source_hash),
            ObservedHistory {
                primary: bad_trav.clone(),
                picked: None,
            },
        );
        let res = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &prog,
            false,
            device,
            false,
            None,
        );
        assert!(
            res.is_err(),
            "{label}: production partition.rs must fail closed on malformed/mismatched traversal instead of silently dropping to None"
        );
    }

    // 3. Valid ragged `[0, 7]` on a dynamic/unbounded KV domain (`kv_seq_len = Unbounded.probe(Some(7))`):
    //    - MUST preserve exact `issued = 7` traffic (NEVER synthesize uniform `2 * 7 = 14`);
    //    - MUST fail closed on `requires_nonempty_ok` canonical fast-merge (`workgroup_traffic = None`,
    //      `dynamic_barriers_per_cta = Unresolved`) because row 0 has 0 KV tokens!
    let ragged_frontier = propose_decode_attention_frontier_with_lowering(
        &mk_prob(Extent::unbounded().probe(Some(7))),
        device,
        &ctx,
        evidence.source_origin(),
        &evidence,
        observed_0_7,
    )
    .expect("valid ragged [0, 7] on unbounded KV domain must build");
    let ragged_reg = ragged_frontier
        .entries()
        .find(|e| {
            let c = extract_decode_cfg(e);
            matches!(c.execution, DecodeExecution::RegisterSplit(_)) && c.g_tile == 4 && c.split_count == 2
        })
        .expect("RegisterSplit candidate on ragged [0, 7]");
    let ragged_launches = ragged_reg.alternative.launch_specs();
    let expected_kv_issued_7 = 7u64 * 4 * (128 * 2 * 2);
    let expected_q_m2 = 2u64 * 4 * 4 * 128 * 2;
    let expected_p_m2_sp2 = 2u64 * 4 * 4 * 2 * (128 + 2) * 4;
    assert_eq!(
        ragged_launches[0].global_bytes,
        expected_kv_issued_7 + expected_q_m2 + expected_p_m2_sp2,
        "ragged [0, 7] must charge exact issued=7 KV rows, never fabricated uniform 2*7=14"
    );
    assert!(
        ragged_launches[1].workgroup_traffic.is_none(),
        "ragged [0, 7] has an empty row and MUST NOT qualify for requires_nonempty_ok fast merge"
    );
    assert_eq!(
        ragged_launches[1].dynamic_barriers_per_cta,
        EventDemand::Unresolved,
        "ragged [0, 7] merge barriers must stay Unresolved"
    );

    // 4. Positive contrast: ragged non-empty `[3, 7]` on unbounded KV domain proves all rows nonempty!
    let ragged_3_7 = HistoryTraversal::PerRow(Arc::from([3u32, 7]));
    let observed_3_7 = DecodeVisitProvenance::from_observed(2, &ragged_3_7, None)
        .expect("ragged [3, 7] valid");
    assert!(observed_3_7.proves_all_rows_nonempty());
    let nonempty_frontier = propose_decode_attention_frontier_with_lowering(
        &mk_prob(Extent::unbounded().probe(Some(7))),
        device,
        &ctx,
        evidence.source_origin(),
        &evidence,
        observed_3_7,
    )
    .expect("ragged [3, 7] must build");
    let nonempty_reg = nonempty_frontier
        .entries()
        .find(|e| {
            let c = extract_decode_cfg(e);
            matches!(c.execution, DecodeExecution::RegisterSplit(_)) && c.g_tile == 4 && c.split_count == 2
        })
        .expect("RegisterSplit candidate on ragged [3, 7]");
    let nonempty_launches = nonempty_reg.alternative.launch_specs();
    assert!(
        nonempty_launches[1].workgroup_traffic.is_some(),
        "observed all-nonempty [3, 7] must qualify for verified fast merge"
    );
    assert_eq!(
        nonempty_launches[1].dynamic_barriers_per_cta,
        EventDemand::Exact(1)
    );

    // 5. Unobserved multi-row with positive priced upper bound `kv_seq_len = Unbounded.probe(Some(8))`:
    //    MUST NOT assume every row in a multi-row batch is nonempty!
    let unobs_frontier = propose_decode_attention_frontier_with_lowering(
        &mk_prob(Extent::unbounded().probe(Some(8))),
        device,
        &ctx,
        evidence.source_origin(),
        &evidence,
        DecodeVisitProvenance::Unobserved,
    )
    .expect("Unobserved multi-row decode must still build");
    let unobs_reg = unobs_frontier
        .entries()
        .find(|e| {
            let c = extract_decode_cfg(e);
            matches!(c.execution, DecodeExecution::RegisterSplit(_)) && c.g_tile == 4 && c.split_count == 2
        })
        .expect("RegisterSplit candidate on Unobserved multi-row");
    let unobs_launches = unobs_reg.alternative.launch_specs();
    assert!(
        unobs_launches[1].workgroup_traffic.is_none(),
        "Unobserved positive priced KV bound must NOT certify requires_nonempty_ok on multi-row batch"
    );
    assert_eq!(
        unobs_launches[1].dynamic_barriers_per_cta,
        EventDemand::Unresolved
    );
}

#[test]
fn dataflow_activation_formats_ignore_mixed_dtype_auxiliaries_independent_of_order_and_reject_conflicts() {
    // 1. Mixed-dtype auxiliary tensors (`f32` per-head `head_scales`, `f32` `sinks`,
    //    and `f32` `lse` output) alongside `bf16` Q and `f16` O (with `AffineK8`/`AffineV4` KV)
    //    in BOTH orders:
    //    (a) auxiliary tensors declared and accessed BEFORE `q` and `out`;
    //    (b) auxiliary tensors declared and accessed AFTER `q` and `out`.
    //    Because `head_scales[row, kv, g]` is loaded in `prologue_g_for_stmt` with the
    //    same `(row, kv, g)` axes as `q` and `lse[row, kv, g]` is stored in `epilogue_g_for_stmt`,
    //    any priority/walk-order heuristic would misclassify `aux_first` as `f32` Q/O;
    //    exact dataflow (`qh_tensor` backward slice + `acc_tensor` forward slice) extracts
    //    `bf16` Q and `f16` O identically in BOTH orders!
    let aux_first_src = r#"
fn decode_aux_first<dim M, dim T, dim KV, dim G, dim W>(
    head_scales: &[M, KV, G] f32,
    sinks:       &[KV, G] f32,
    q:           &[M, KV, G, W] bf16,
    k:           &[T, KV, W] AffineK8,
    v:           &[T, KV, W] AffineV4,
    lse:         &mut [M, KV, G] f32,
    out:         &mut [M, KV, G, W] f16,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let h_scale: f32 = head_scales[row, kv, g];
        let qh: [W] f32 = par for c in 0..W { f32(q[row, kv, g, c]) };
        let (m, l, acc, ok): (f32, f32, [W] f32, bool) =
            reduce(OnlineSoftmax) for tok in 0..T {
                let kv_k: [W] f32 = par for c in 0..W { f32(k[tok, kv, c]) };
                let kv_v: [W] f32 = par for c in 0..W { f32(v[tok, kv, c]) };
                let dot: f32 = contract for c in 0..W { (qh[c], kv_k[c]) };
                online_softmax_term(dot * h_scale, kv_v)
            };
        let denom = softmax_sink(m, l, sinks[kv, g]);
        lse[row, kv, g] = m + log(max(denom, 1e-30));
        par for c in 0..W {
            out[row, kv, g, c] = f16(if ok { acc[c] / max(denom, 1e-30) } else { 0.0 });
        }
    }
}
"#;
    let aux_last_src = r#"
fn decode_aux_last<dim M, dim T, dim KV, dim G, dim W>(
    q:           &[M, KV, G, W] bf16,
    k:           &[T, KV, W] AffineK8,
    v:           &[T, KV, W] AffineV4,
    head_scales: &[M, KV, G] f32,
    sinks:       &[KV, G] f32,
    out:         &mut [M, KV, G, W] f16,
    lse:         &mut [M, KV, G] f32,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let qh: [W] f32 = par for c in 0..W { f32(q[row, kv, g, c]) };
        let h_scale: f32 = head_scales[row, kv, g];
        let (m, l, acc, ok): (f32, f32, [W] f32, bool) =
            reduce(OnlineSoftmax) for tok in 0..T {
                let kv_k: [W] f32 = par for c in 0..W { f32(k[tok, kv, c]) };
                let kv_v: [W] f32 = par for c in 0..W { f32(v[tok, kv, c]) };
                let dot: f32 = contract for c in 0..W { (qh[c], kv_k[c]) };
                online_softmax_term(dot * h_scale, kv_v)
            };
        let denom = softmax_sink(m, l, sinks[kv, g]);
        par for c in 0..W {
            out[row, kv, g, c] = f16(if ok { acc[c] / max(denom, 1e-30) } else { 0.0 });
        }
        lse[row, kv, g] = m + log(max(denom, 1e-30));
    }
}
"#;

    let inspect_src = |src: &str, entry: &str, k_tid: TensorId, v_tid: TensorId, has_sink: bool| {
        let parsed = parse_module(src).unwrap_or_else(|e| panic!("parse {entry}: {e:?}"));
        let checked = check_module(src, &parsed).unwrap_or_else(|e| panic!("check {entry}: {e:?}"));
        let mut b = StagedBindings::default();
        for (dim, val) in [("M", 1u32), ("KV", 4), ("G", 4), ("T", 1024), ("W", 128)] {
            b.known_dims.insert(dim.into(), val);
        }
        let mono = monomorphize_entry(
            &checked,
            entry,
            b,
            PrecisionContract::default_fidelity_margin(),
        )
        .unwrap_or_else(|e| panic!("mono {entry}: {e:?}"));
        let prog = lift_monomorphized_entry(&mono)
            .unwrap_or_else(|e| panic!("lift {entry}: {e:?}"))
            .program;
        let red_sid = find_online_softmax_stmt(&prog.body).expect("OnlineSoftmax Reduce stmt");
        DecodeLoweringEvidence::inspect_statement(
            &prog,
            red_sid,
            SoftmaxHomomorphism::Exp,
            has_sink,
            k_tid,
            v_tid,
        )
        .unwrap_or_else(|e| panic!("inspect {entry}: {e}"))
    };

    // In `aux_first`: head_scales=0, sinks=1, q=2, k=3, v=4, lse=5, out=6
    let ev_first = inspect_src(aux_first_src, "decode_aux_first", TensorId(3), TensorId(4), true);
    let acts_first = ev_first
        .activations()
        .expect("aux_first must extract exact Q/O via dataflow");
    assert_eq!(acts_first.q_format.name(), "bf16");
    assert_eq!(acts_first.o_format.name(), "f16");

    // In `aux_last`: q=0, k=1, v=2, head_scales=3, sinks=4, out=5, lse=6
    let ev_last = inspect_src(aux_last_src, "decode_aux_last", TensorId(1), TensorId(2), true);
    let acts_last = ev_last
        .activations()
        .expect("aux_last must extract exact Q/O via dataflow");
    assert_eq!(acts_last.q_format.name(), "bf16");
    assert_eq!(acts_last.o_format.name(), "f16");
    assert_eq!(
        acts_first, acts_last,
        "Q/O extraction must be completely independent of auxiliary tensor declaration/walk order"
    );

    // 2. Non-register-loop (`register_loops == None`, 2D outer loop `G == 1` with `f32` bias)
    //    must still derive exact `bf16` Q and `f16` O via `Q * K` dataflow!
    let g1_aux_src = r#"
fn decode_g1_aux<dim M, dim T, dim KV, dim W>(
    bias:  &[M, KV, T] f32,
    q:     &[M, KV, W] bf16,
    k:     &[T, KV, W] f16,
    v:     &[T, KV, W] f16,
    scale: f32,
    out:   &mut [M, KV, W] f16,
) {
    par for (row, kv) in (0..M, 0..KV) {
        let qh: [W] f32 = par for c in 0..W { f32(q[row, kv, c]) };
        let (_m, l, acc, ok): (f32, f32, [W] f32, bool) =
            reduce(OnlineSoftmax) for tok in 0..T {
                let b_val: f32 = bias[row, kv, tok];
                let kv_k: [W] f32 = par for c in 0..W { f32(k[tok, kv, c]) };
                let kv_v: [W] f32 = par for c in 0..W { f32(v[tok, kv, c]) };
                let dot: f32 = contract for c in 0..W { (qh[c], kv_k[c]) };
                online_softmax_term(dot * scale + b_val, kv_v)
            };
        par for c in 0..W {
            out[row, kv, c] = f16(if ok { acc[c] / max(l, 1e-30) } else { 0.0 });
        }
    }
}
"#;
    let parsed_g1 = parse_module(g1_aux_src).expect("parse g1_aux");
    let checked_g1 = check_module(g1_aux_src, &parsed_g1).expect("check g1_aux");
    let mut b_g1 = StagedBindings::default();
    for (dim, val) in [("M", 1u32), ("KV", 4), ("T", 512), ("W", 128)] {
        b_g1.known_dims.insert(dim.into(), val);
    }
    let mono_g1 = monomorphize_entry(
        &checked_g1,
        "decode_g1_aux",
        b_g1,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("mono g1_aux");
    let prog_g1 = lift_monomorphized_entry(&mono_g1).expect("lift g1_aux").program;
    let red_sid_g1 = find_online_softmax_stmt(&prog_g1.body).expect("OnlineSoftmax Reduce");
    // bias=0, q=1, k=2, v=3, out=4
    let ev_g1 = DecodeLoweringEvidence::inspect_statement(
        &prog_g1,
        red_sid_g1,
        SoftmaxHomomorphism::Exp,
        false,
        TensorId(2),
        TensorId(3),
    )
    .expect("inspect g1_aux");
    assert!(
        ev_g1.register_scratch().is_none(),
        "2D G==1 kernel exercises the non-register-loop Q*K dataflow path"
    );
    let acts_g1 = ev_g1
        .activations()
        .expect("non-register-loop Q*K dataflow must derive Q=bf16 and O=f16");
    assert_eq!(acts_g1.q_format.name(), "bf16");
    assert_eq!(acts_g1.o_format.name(), "f16");

    // 3. Conflicting Q formats (two head-indexed inputs `q_a: bf16` and `q_b: f32` both feeding `qh`)
    //    MUST fail closed (`activations() == None`) rather than picking the first one in walk order!
    let conflict_q_src = r#"
fn decode_conflict_q<dim M, dim T, dim KV, dim G, dim W>(
    q_a:   &[M, KV, G, W] bf16,
    q_b:   &[M, KV, G, W] f32,
    k:     &[T, KV, W] f16,
    v:     &[T, KV, W] f16,
    scale: f32,
    out:   &mut [M, KV, G, W] f16,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let qh: [W] f32 = par for c in 0..W { f32(q_a[row, kv, g, c]) + q_b[row, kv, g, c] };
        let (_m, l, acc, ok): (f32, f32, [W] f32, bool) =
            reduce(OnlineSoftmax) for tok in 0..T {
                let kv_k: [W] f32 = par for c in 0..W { f32(k[tok, kv, c]) };
                let kv_v: [W] f32 = par for c in 0..W { f32(v[tok, kv, c]) };
                let dot: f32 = contract for c in 0..W { (qh[c], kv_k[c]) };
                online_softmax_term(dot * scale, kv_v)
            };
        par for c in 0..W {
            out[row, kv, g, c] = f16(if ok { acc[c] / max(l, 1e-30) } else { 0.0 });
        }
    }
}
"#;
    let ev_conflict_q =
        inspect_src(conflict_q_src, "decode_conflict_q", TensorId(2), TensorId(3), false);
    assert!(
        ev_conflict_q.activations().is_none(),
        "conflicting Q formats (bf16 + f32 feeding qh) must fail closed with activations=None"
    );

    // 4. Conflicting O formats (two external outputs `out_f16` and `out_f32` both storing `acc`)
    //    MUST fail closed (`activations() == None`) rather than picking the first one!
    let conflict_o_src = r#"
fn decode_conflict_o<dim M, dim T, dim KV, dim G, dim W>(
    q:       &[M, KV, G, W] bf16,
    k:       &[T, KV, W] f16,
    v:       &[T, KV, W] f16,
    scale:   f32,
    out_f16: &mut [M, KV, G, W] f16,
    out_f32: &mut [M, KV, G, W] f32,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let qh: [W] f32 = par for c in 0..W { f32(q[row, kv, g, c]) };
        let (_m, l, acc, ok): (f32, f32, [W] f32, bool) =
            reduce(OnlineSoftmax) for tok in 0..T {
                let kv_k: [W] f32 = par for c in 0..W { f32(k[tok, kv, c]) };
                let kv_v: [W] f32 = par for c in 0..W { f32(v[tok, kv, c]) };
                let dot: f32 = contract for c in 0..W { (qh[c], kv_k[c]) };
                online_softmax_term(dot * scale, kv_v)
            };
        par for c in 0..W {
            let norm = if ok { acc[c] / max(l, 1e-30) } else { 0.0 };
            out_f16[row, kv, g, c] = f16(norm);
            out_f32[row, kv, g, c] = norm;
        }
    }
}
"#;
    let ev_conflict_o =
        inspect_src(conflict_o_src, "decode_conflict_o", TensorId(1), TensorId(2), false);
    assert!(
        ev_conflict_o.activations().is_none(),
        "conflicting O formats (f16 + f32 both storing acc) must fail closed with activations=None"
    );
}

#[test]
fn decode_lowering_evidence_witness_rejects_mismatched_statement_or_kv_tensors() {
    let physics = build_calibrated_gpu(&rtx_5090_params());
    let device = physics.spec();
    let f16 = OperandFormat::from_registry_name("f16").expect("f16");
    let evidence = inspected_canonical_decode_evidence("f16", "f16", "f16", "f16");

    let val_equiv = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device,
        val_equiv: &val_equiv,
        is_prefill: false,
        exact_precision: false,
    };

    let prob = DecodeAttentionProblem {
        origin: "witness_check".into(),
        head_dim_expr: SymExpr::Const(128),
        head_dim: Extent::exact_value(128).probe(None),
        group_heads: Extent::exact_value(4).probe(None),
        num_kv_heads: Extent::exact_value(4).probe(None),
        kv_seq_len: Extent::exact_value(1024).probe(None),
        batch_m: Extent::exact_value(1).probe(None),
        k_format: f16.clone(),
        v_format: f16,
        k_channel_independent: true,
        v_channel_independent: true,
        k_tensor: evidence.witness().k_tensor(),
        v_tensor: evidence.witness().v_tensor(),
        origin_align_bytes: 16,
        origin_byte_offset: 0,
    };
    let visits = DecodeVisitProvenance::from_problem_proven_uniform(&prob);

    // 1. Wrong StmtId -> fails closed!
    let wrong_stmt_origin = SourceOrigin {
        entry_instance: evidence.source_origin().entry_instance,
        stmt_id: StmtId(evidence.stmt_id().0.wrapping_add(999)),
    };
    assert!(
        propose_decode_attention_frontier_with_lowering(
            &prob,
            device,
            &ctx,
            wrong_stmt_origin,
            &evidence,
            visits,
        )
        .is_err(),
        "mismatched StmtId in witness must fail closed"
    );

    // 2. Wrong EntryInstanceId -> fails closed!
    let wrong_entry_origin = SourceOrigin {
        entry_instance: EntryInstanceId(evidence.source_origin().entry_instance.0.wrapping_add(1)),
        stmt_id: evidence.stmt_id(),
    };
    assert!(
        propose_decode_attention_frontier_with_lowering(
            &prob,
            device,
            &ctx,
            wrong_entry_origin,
            &evidence,
            visits,
        )
        .is_err(),
        "mismatched EntryInstanceId in witness must fail closed"
    );

    // 3. Wrong K or V tensor -> fails closed!
    let mut wrong_k_prob = prob.clone();
    wrong_k_prob.k_tensor = TensorId(99);
    assert!(
        propose_decode_attention_frontier_with_lowering(
            &wrong_k_prob,
            device,
            &ctx,
            evidence.source_origin(),
            &evidence,
            visits,
        )
        .is_err(),
        "mismatched k_tensor in witness must fail closed"
    );

    let mut wrong_v_prob = prob.clone();
    wrong_v_prob.v_tensor = TensorId(99);
    assert!(
        propose_decode_attention_frontier_with_lowering(
            &wrong_v_prob,
            device,
            &ctx,
            evidence.source_origin(),
            &evidence,
            visits,
        )
        .is_err(),
        "mismatched v_tensor in witness must fail closed"
    );

    // 4. Exact matching witness succeeds cleanly!
    let ok = propose_decode_attention_frontier_with_lowering(
        &prob,
        device,
        &ctx,
        evidence.source_origin(),
        &evidence,
        visits,
    )
    .expect("matching witness must succeed");
    assert!(!ok.alternatives.is_empty());
}

#[test]
fn production_pricing_fails_closed_without_kv_inferred_bytes_on_failed_qo_proof() {
    use seismic_schedule::planning::providers::FrontierCut;

    let physics = build_calibrated_gpu(&rtx_5090_params());
    let device = physics.spec();
    let val_equiv = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device,
        val_equiv: &val_equiv,
        is_prefill: false,
        exact_precision: false,
    };
    let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32");

    let lift_decode = |src: &str, entry: &str| {
        let parsed = parse_module(src).unwrap_or_else(|e| panic!("parse {entry}: {e:?}"));
        let checked = check_module(src, &parsed).unwrap_or_else(|e| panic!("check {entry}: {e:?}"));
        let mut b = StagedBindings::default();
        for (dim, val) in [("M", 1u32), ("KV", 4), ("G", 4), ("T", 512), ("W", 128)] {
            b.known_dims.insert(dim.into(), val);
        }
        let mono = monomorphize_entry(
            &checked,
            entry,
            b,
            PrecisionContract::default_fidelity_margin(),
        )
        .unwrap_or_else(|e| panic!("mono {entry}: {e:?}"));
        lift_monomorphized_entry(&mono)
            .unwrap_or_else(|e| panic!("lift {entry}: {e:?}"))
            .program
    };

    // Exact KV bytes for M=1, KV=4, G=4, T=512, W=128 with K=f32, V=f32 (4B + 4B = 8B/elem):
    // Any KV-inferred fallback would fabricate 4B/elem Q and 4B/elem O bytes (2 * 4 * 4 * 128 * 4 = 16,384 B).
    let exact_kv_bytes = 512u64 * 4 * (128 * 4 * 2);

    let assert_frontier_unproved_no_kv_fallback =
        |label: &str, frontier: &FeasibleFrontier, has_reg_split: bool| {
            assert!(!frontier.is_empty(), "{label}: legal execution candidates must still be enumerated");
            assert!(
                frontier.cuts.iter().any(|cut| match cut {
                    FrontierCut::Provider { detail } => detail.contains("Q/O activation proof failed"),
                    _ => false,
                }),
                "{label}: unproved Q/O must emit FrontierCut::Provider, got {:?}",
                frontier.cuts
            );
            let mut saw_direct = false;
            let mut saw_reg = false;
            for entry in frontier.entries() {
                assert!(
                    entry.local_cost_ns.is_infinite(),
                    "{label}: unproved Q/O candidate '{}' must stay unpriced (local_cost_ns == inf), got {}",
                    entry.alternative.physical_spec.id,
                    entry.local_cost_ns
                );
                assert!(
                    entry.alternative.physical_spec.is_symbolic(),
                    "{label}: unproved Q/O candidate '{}' must be symbolic",
                    entry.alternative.physical_spec.id
                );
                assert!(
                    entry
                        .alternative
                        .physical_spec
                        .instruction_demand
                        .unresolved
                        .contains(MissingServiceRates::TRANSFER),
                    "{label}: unproved Q/O summary must carry MissingServiceRates::TRANSFER, got {:?}",
                    entry.alternative.physical_spec.instruction_demand.unresolved
                );
                let cfg = extract_decode_cfg(entry);
                let launches = entry.alternative.launch_specs();
                for launch in &launches {
                    assert!(
                        launch
                            .instruction_demand
                            .unresolved
                            .contains(MissingServiceRates::TRANSFER),
                        "{label}: launch '{}' must carry MissingServiceRates::TRANSFER, got {:?}",
                        launch.id,
                        launch.instruction_demand.unresolved
                    );
                    assert!(
                        launch
                            .instruction_demand
                            .unresolved
                            .contains(MissingServiceRates::SYMBOLIC_DOMAIN),
                        "{label}: launch '{}' must carry MissingServiceRates::SYMBOLIC_DOMAIN, got {:?}",
                        launch.id,
                        launch.instruction_demand.unresolved
                    );
                }
                let g_blocks = 4u32.div_ceil(cfg.g_tile);
                let expected_kv_replay = exact_kv_bytes * u64::from(g_blocks - 1);
                match cfg.execution {
                    DecodeExecution::Direct => {
                        saw_direct = true;
                        assert_eq!(
                            launches[0].global_bytes, exact_kv_bytes,
                            "{label}: Direct must charge ZERO KV-inferred Q/O bytes (expected exact KV={exact_kv_bytes}, got {})",
                            launches[0].global_bytes
                        );
                        assert_eq!(
                            launches[0].repeated_read_bytes, expected_kv_replay,
                            "{label}: Direct repeated_read_bytes must equal KV replay only (0 KV-inferred Q reads)"
                        );
                    }
                    DecodeExecution::RegisterSplit(_) => {
                        saw_reg = true;
                        let p_bytes = 1u64 * 4 * 4 * u64::from(cfg.split_count) * (128 + 2) * 4;
                        assert_eq!(
                            launches[0].global_bytes,
                            exact_kv_bytes + p_bytes,
                            "{label}: RegisterSplit partial must charge ZERO KV-inferred Q bytes"
                        );
                        assert_eq!(
                            launches[1].global_bytes, p_bytes,
                            "{label}: RegisterSplit merge must charge ZERO KV-inferred O bytes"
                        );
                        assert_eq!(
                            launches[0].repeated_read_bytes, expected_kv_replay,
                            "{label}: RegisterSplit repeated_read_bytes must exclude fabricated KV-inferred Q reads"
                        );
                    }
                    DecodeExecution::CooperativeSplit => {
                        let p_bytes = 1u64 * 4 * 4 * u64::from(cfg.split_count) * (128 + 2) * 4;
                        assert_eq!(
                            launches[1].global_bytes,
                            2 * p_bytes,
                            "{label}: CooperativeSplit merge must charge ZERO KV-inferred O bytes"
                        );
                        assert_eq!(
                            launches[0].repeated_read_bytes, expected_kv_replay,
                            "{label}: CooperativeSplit repeated_read_bytes must equal KV replay only (0 KV-inferred Q reads)"
                        );
                    }
                }
                let dag = entry_to_dag(entry);
                let cost = evaluate_dag_plan_critical_path(&dag, &physics)
                    .expect("unproved DAG still evaluates to report missing rates");
                assert!(
                    cost.service_load
                        .missing
                        .contains(MissingServiceRates::TRANSFER),
                    "{label}: production pricing must surface MissingServiceRates::TRANSFER, got {:?}",
                    cost.service_load.missing
                );
            }
            assert!(saw_direct, "{label}: expected Direct candidate");
            if has_reg_split {
                assert!(saw_reg, "{label}: expected RegisterSplit candidate");
            }
        };

    // (a) Ambiguous Q: TWO distinct same-dtype `f16` query tensors (`q_a` and `q_b`) both
    //     feeding `qh` (with K/V = `f32`). Must fail Q/O proof AND fail closed in BOTH
    //     direct `propose_decode_attention_frontier_with_lowering` AND end-to-end production
    //     `partition.rs` pricing!
    let two_same_dtype_q_src = r#"
fn decode_two_f16_q<dim M, dim T, dim KV, dim G, dim W>(
    q_a:   &[M, KV, G, W] f16,
    q_b:   &[M, KV, G, W] f16,
    k:     &[T, KV, W] f32,
    v:     &[T, KV, W] f32,
    scale: f32,
    out:   &mut [M, KV, G, W] f16,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let qh: [W] f32 = par for c in 0..W { f32(q_a[row, kv, g, c]) + f32(q_b[row, kv, g, c]) };
        let (_m, l, acc, ok): (f32, f32, [W] f32, bool) =
            reduce(OnlineSoftmax) for tok in 0..T {
                let kv_k: [W] f32 = par for c in 0..W { k[tok, kv, c] };
                let kv_v: [W] f32 = par for c in 0..W { v[tok, kv, c] };
                let dot: f32 = contract for c in 0..W { (qh[c], kv_k[c]) };
                online_softmax_term(dot * scale, kv_v)
            };
        par for c in 0..W {
            out[row, kv, g, c] = f16(if ok { acc[c] / max(l, 1e-30) } else { 0.0 });
        }
    }
}
"#;
    // (b) Two distinct `F16` output tensors (`out_a` and `out_b`) both storing `acc`
    //     (with K/V = `f32`). Must fail single-O proof AND fail closed in production pricing!
    let two_same_dtype_o_src = r#"
fn decode_two_f16_o<dim M, dim T, dim KV, dim G, dim W>(
    q:     &[M, KV, G, W] f16,
    k:     &[T, KV, W] f32,
    v:     &[T, KV, W] f32,
    scale: f32,
    out_a: &mut [M, KV, G, W] f16,
    out_b: &mut [M, KV, G, W] f16,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let qh: [W] f32 = par for c in 0..W { f32(q[row, kv, g, c]) };
        let (_m, l, acc, ok): (f32, f32, [W] f32, bool) =
            reduce(OnlineSoftmax) for tok in 0..T {
                let kv_k: [W] f32 = par for c in 0..W { k[tok, kv, c] };
                let kv_v: [W] f32 = par for c in 0..W { v[tok, kv, c] };
                let dot: f32 = contract for c in 0..W { (qh[c], kv_k[c]) };
                online_softmax_term(dot * scale, kv_v)
            };
        par for c in 0..W {
            let norm = if ok { acc[c] / max(l, 1e-30) } else { 0.0 };
            out_a[row, kv, g, c] = f16(norm);
            out_b[row, kv, g, c] = f16(norm);
        }
    }
}
"#;

    for (label, src, entry, k_tid, v_tid) in [
        ("ambiguous_two_f16_q", two_same_dtype_q_src, "decode_two_f16_q", TensorId(2), TensorId(3)),
        ("two_distinct_f16_o", two_same_dtype_o_src, "decode_two_f16_o", TensorId(1), TensorId(2)),
    ] {
        let prog = lift_decode(src, entry);
        let red_sid = find_online_softmax_stmt(&prog.body).expect("OnlineSoftmax Reduce stmt");
        let evidence = DecodeLoweringEvidence::inspect_statement(
            &prog,
            red_sid,
            SoftmaxHomomorphism::Exp,
            false,
            k_tid,
            v_tid,
        )
        .unwrap_or_else(|e| panic!("{label}: inspect_statement failed: {e}"));
        assert!(
            evidence.activations().is_none(),
            "{label}: multiple distinct Q/O tensors (even same-dtype F16) must fail Q/O proof"
        );

        let prob = DecodeAttentionProblem {
            origin: label.into(),
            head_dim_expr: SymExpr::Const(128),
            head_dim: Extent::exact_value(128).probe(None),
            group_heads: Extent::exact_value(4).probe(None),
            num_kv_heads: Extent::exact_value(4).probe(None),
            kv_seq_len: Extent::exact_value(512).probe(None),
            batch_m: Extent::exact_value(1).probe(None),
            k_format: f32_fmt.clone(),
            v_format: f32_fmt.clone(),
            k_channel_independent: true,
            v_channel_independent: true,
            k_tensor: k_tid,
            v_tensor: v_tid,
            origin_align_bytes: 16,
            origin_byte_offset: 0,
        };
        let visits = DecodeVisitProvenance::from_problem_proven_uniform(&prob);
        let direct_frontier = propose_decode_attention_frontier_with_lowering(
            &prob,
            device,
            &ctx,
            evidence.source_origin(),
            &evidence,
            visits,
        )
        .unwrap_or_else(|e| panic!("{label}: frontier build failed: {e}"));
        assert_frontier_unproved_no_kv_fallback(label, &direct_frontier, true);

        // Full end-to-end production `partition.rs` pricing:
        let graph = build_plan_graph_for_device_spec(&prog, device, &prog.precision, Some(1), None)
            .unwrap_or_else(|e| panic!("{label}: build_plan_graph failed: {e:?}"));
        let proposals = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &prog,
            false,
            device,
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("{label}: propose_plan_graph_alternatives failed: {e:?}"));
        assert!(
            !proposals.alternatives.is_empty(),
            "{label}: production partition must enumerate legal unpriced alternatives"
        );
        for alt in &proposals.alternatives {
            assert!(
                alt.launch_units.iter().all(|u| {
                    u.launch_payload
                        .physical_spec
                        .instruction_demand
                        .unresolved
                        .contains(MissingServiceRates::TRANSFER)
                }),
                "{label}: every production launch must surface MissingServiceRates::TRANSFER"
            );
            let dag = DagPlanCandidate {
                id: alt.alternative.physical_spec.id.clone(),
                nodes: alt
                    .launch_units
                    .iter()
                    .map(|u| DagLaunchNode {
                        id: u.launch_payload.physical_spec.id.clone(),
                        launch: u.launch_payload.physical_spec.clone(),
                        residency: None,
                    })
                    .collect(),
                edges: alt.internal_edges.clone(),
                exchanges: Vec::new(),
            };
            let cost = evaluate_dag_plan_critical_path(&dag, &physics)
                .expect("production DAG evaluates with missing flags");
            assert!(
                cost.service_load
                    .missing
                    .contains(MissingServiceRates::TRANSFER),
                "{label}: production pricing must NEVER rank failed Q/O proof cleanly, got {:?}",
                cost.service_load.missing
            );
            // Verify the decode op's own OriginLaunchSubDag inside production `partition.rs`
            // carries ZERO KV-inferred Q/O bytes and surfaces `MissingServiceRates::TRANSFER`:
            let decode_sub = alt
                .origin_sub_dags
                .iter()
                .find(|sub| {
                    matches!(
                        sub.alternative.payload,
                        TypedOpExecutionPayload::ReduceAttention(
                            ReduceAttentionPayload::DecodeSplitKv(_)
                        )
                    )
                })
                .unwrap_or_else(|| panic!("{label}: missing DecodeSplitKv origin sub-DAG"));
            assert!(
                decode_sub
                    .alternative
                    .physical_spec
                    .instruction_demand
                    .unresolved
                    .contains(MissingServiceRates::TRANSFER),
                "{label}: decode origin sub-DAG must surface MissingServiceRates::TRANSFER"
            );
            if let TypedOpExecutionPayload::ReduceAttention(
                ReduceAttentionPayload::DecodeSplitKv(cfg),
            ) = decode_sub.alternative.payload
            {
                if cfg.execution == DecodeExecution::Direct {
                    assert_eq!(
                        decode_sub.alternative.physical_spec.global_bytes, exact_kv_bytes,
                        "{label}: production Direct DecodeSplitKv op must have ZERO KV-inferred Q/O bytes"
                    );
                }
            }
        }
    }

    // (c) Missing activation metadata: inspect a statement origin that produces NO
    //     `planned_online_softmax` metadata (outer `ParFor` `StmtId` rather than the inner
    //     `OnlineSoftmax` `Reduce`), then feed that sealed evidence into production
    //     `propose_decode_attention_frontier_with_lowering`.
    let canonical_prog = lift_decode(two_same_dtype_o_src, "decode_two_f16_o");
    let outer_par_for_sid = canonical_prog.body.stmts[0].0;
    let missing_meta_evidence = DecodeLoweringEvidence::inspect_statement(
        &canonical_prog,
        outer_par_for_sid,
        SoftmaxHomomorphism::Exp,
        false,
        TensorId(1),
        TensorId(2),
    )
    .expect("inspect_statement with absent planned_online_softmax metadata");
    assert!(missing_meta_evidence.activations().is_none());
    assert!(missing_meta_evidence.register_scratch().is_none());
    assert!(missing_meta_evidence.canonical_epilogue().is_none());

    let missing_prob = DecodeAttentionProblem {
        origin: "missing_activation_metadata".into(),
        head_dim_expr: SymExpr::Const(128),
        head_dim: Extent::exact_value(128).probe(None),
        group_heads: Extent::exact_value(4).probe(None),
        num_kv_heads: Extent::exact_value(4).probe(None),
        kv_seq_len: Extent::exact_value(512).probe(None),
        batch_m: Extent::exact_value(1).probe(None),
        k_format: f32_fmt.clone(),
        v_format: f32_fmt,
        k_channel_independent: true,
        v_channel_independent: true,
        k_tensor: TensorId(1),
        v_tensor: TensorId(2),
        origin_align_bytes: 16,
        origin_byte_offset: 0,
    };
    let missing_visits = DecodeVisitProvenance::from_problem_proven_uniform(&missing_prob);
    let missing_frontier = propose_decode_attention_frontier_with_lowering(
        &missing_prob,
        device,
        &ctx,
        missing_meta_evidence.source_origin(),
        &missing_meta_evidence,
        missing_visits,
    )
    .expect("missing metadata frontier must build unpriced");
    assert_frontier_unproved_no_kv_fallback("missing_activation_metadata", &missing_frontier, false);
}

// ============================================================================
// Track 4 V0a + V1: Vulkan Non-Matrix Wave64/Wave32 SIMT FA2 Prefill
// ============================================================================

fn build_vulkan_simt_gpu(
    sg_width: u32,
    shader_float16: bool,
    residency: ResidencyLimits,
    max_smem_bytes_per_cta: u32,
    matrix_atoms: Vec<MatrixAtomSpec>,
) -> DevicePhysics {
    let num_sms = 36u32;
    let l2_bytes = 4 * 1024 * 1024u64;
    let dram_bw_gb_s = 256.0;
    let l2_bw_gb_s = 1_000.0;
    let vec_fp32_tflops = 8.0;
    let spec = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x50u8.wrapping_add(sg_width as u8); 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(sg_width),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms,
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                storage_buffer_16bit: true,
                storage_buffer_8bit: true,
                workgroup_16bit: true,
                workgroup_explicit_layout_16bit: true,
                shader_int16: true,
                shader_float16,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_subgroups_per_cta: None,
            max_local_size: [1024, 1024, 64],
            residency,
            max_smem_bytes_per_cta,
            max_static_smem_bytes_per_cta: max_smem_bytes_per_cta,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65_535, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
        },
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(u64::from(max_smem_bytes_per_cta)),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(l2_bytes),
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
    .expect("valid Vulkan SIMT DeviceSpec");

    let mk_obs = |bytes: u64, bw_gb_s: f64| {
        ReadObservation::new(
            PrimedGridRead {
                bytes,
                grid_ctas: u64::from(num_sms),
                block_threads: sg_width,
                subgroup_width: sg_width,
            },
            [bw_gb_s; 5],
        )
        .expect("valid read observation")
    };
    let reads = vec![
        mk_obs(64 * 1024, l2_bw_gb_s),
        mk_obs(l2_bytes / 2, l2_bw_gb_s),
        mk_obs(l2_bytes * 2, dram_bw_gb_s),
        mk_obs(l2_bytes * 8, dram_bw_gb_s),
    ];
    spec.calibrate_operational(reads, |service| {
        Ok(match service {
            PhysicalService::DramRead => dram_bw_gb_s,
            PhysicalService::L2Read => l2_bw_gb_s,
            PhysicalService::LoadStore | PhysicalService::WorkgroupMemory => l2_bw_gb_s * 3.0,
            PhysicalService::WorkgroupBarrier => 20.0,
            PhysicalService::SubgroupBarrier => 10.0,
            PhysicalService::Launch => 3_000.0,
            PhysicalService::VectorF32 => vec_fp32_tflops * 1_000.0,
            PhysicalService::Matrix(_) => vec_fp32_tflops * 2_000.0,
            PhysicalService::GpuGroup
            | PhysicalService::GpuFmaStep
            | PhysicalService::GpuFmaWave => 1e6,
            _ => vec_fp32_tflops * 1_000.0,
        })
    })
    .expect("valid Vulkan SIMT DevicePhysics")
}

fn make_fa2_simt_problem(origin: &str, head_dim: u64, batch_m: u64, seq_len: u64) -> Fa2PrefillProblem {
    Fa2PrefillProblem {
        origin: origin.to_string(),
        k_tensor: TensorId(10),
        v_tensor: TensorId(11),
        batch_m: Extent::exact_value(batch_m).probe(None),
        history: PrefillHistory::Causal {
            last_row: Extent::exact_value(seq_len).probe(None),
        },
        num_kv_heads: Extent::exact_value(4).probe(None),
        group_heads: Extent::exact_value(4).probe(None),
        head_dim_k: Extent::exact_value(head_dim).probe(None),
        head_dim_v: Extent::exact_value(head_dim).probe(None),
        operand_bytes: 2,
    }
}

#[test]
fn vulkan_simt_fa2_admitted_without_shader_float16_on_wave64_and_wave32() {
    let val_equiv = ValEquiv::default();
    let problem = make_fa2_simt_problem("vulkan_no_f16_prefill", 128, 512, 4096);

    for (label, sg_width, smem_bytes) in [
        ("Polaris_Wave64", 64u32, 64 * 1024u32),
        ("Pascal_Wave32", 32u32, 48 * 1024u32),
    ] {
        // Attach a cooperative-matrix atom as well to prove `!shader_float16` still blocks
        // Matrix FA2 while admitting `FlashAttentionProduct::Simt`.
        let coop_atom = make_atom(
            16,
            16,
            16,
            MatrixLayoutTransparency::OpaqueCooperative,
            Some(sg_width),
        );
        let physics = build_vulkan_simt_gpu(
            sg_width,
            false,
            ResidencyLimits::CompilerManaged,
            smem_bytes,
            vec![coop_atom],
        );
        let device = physics.spec();
        assert!(
            !device.capabilities().storage.supports_float16_arithmetic(),
            "{label}: fixture must have supports_float16_arithmetic() == false"
        );
        let ctx = ProviderPlanContext {
            device,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };

        let frontier = propose_fa2_prefill_frontier_for_device_spec(&problem, device, &ctx)
            .unwrap_or_else(|err| panic!("{label}: SIMT FA2 must succeed without shader_float16: {err}"));
        assert!(
            !frontier.is_empty(),
            "{label}: SIMT FA2 frontier must be non-empty without shader_float16"
        );
        for entry in frontier.entries() {
            let cfg = extract_fa2_cfg(entry);
            assert!(
                matches!(cfg.product, FlashAttentionProduct::Simt),
                "{label}: without shader_float16 only FlashAttentionProduct::Simt is legal, got {:?}",
                cfg.product
            );
            assert!(!cfg.uses_coopmat(), "{label}: coopmat must stay blocked without shader_float16");
            assert_eq!(cfg.subgroup_width(), sg_width);
            assert!(cfg.layout.total_smem_bytes <= smem_bytes);
        }

        // Negative control: exact precision disables SIMT, so `!shader_float16` must fail closed.
        let exact_ctx = ProviderPlanContext {
            exact_precision: true,
            ..ctx
        };
        assert!(
            propose_fa2_prefill_frontier_for_device_spec(&problem, device, &exact_ctx).is_err(),
            "{label}: exact_precision without shader_float16 must fail closed"
        );

        // Negative control: missing Int16 or workgroup_explicit_layout_16bit still fails closed.
        for drop_int16 in [false, true] {
            let (id, mut caps, limits, dialect, hierarchy) = DeviceSpec::clone(device).into_parts();
            if drop_int16 {
                caps.storage.shader_int16 = false;
            } else {
                caps.storage.workgroup_explicit_layout_16bit = false;
            }
            let broken = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
            let broken_ctx = ProviderPlanContext {
                device: &broken,
                ..ctx
            };
            assert!(
                propose_fa2_prefill_frontier_for_device_spec(&problem, &broken, &broken_ctx).is_err(),
                "{label}: missing required 16-bit storage (drop_int16={drop_int16}) must fail closed"
            );
        }
    }
}

#[test]
fn vulkan_simt_fa2_preserves_odd_factor_single_subgroup_menus_w136_and_w144() {
    let val_equiv = ValEquiv::default();

    for (label, sg_width, head_dim, expected_kv, expected_panel, expected_live_o, expected_regs) in [
        ("Wave32_W136_17x8", 32u32, 136u32, 8u32, 8u32, 68u32, 82u32),
        ("Wave64_W144_9x16", 64u32, 144u32, 16u32, 16u32, 36u32, 50u32),
    ] {
        for shader_float16 in [false, true] {
            let physics = build_vulkan_simt_gpu(
                sg_width,
                shader_float16,
                ResidencyLimits::CompilerManaged,
                64 * 1024,
                Vec::new(),
            );
            let device = physics.spec();
            let ctx = ProviderPlanContext {
                device,
                val_equiv: &val_equiv,
                is_prefill: true,
                exact_precision: false,
            };
            let problem = Fa2PrefillProblem {
                origin: format!("{label}_f16_{shader_float16}"),
                k_tensor: TensorId(10),
                v_tensor: TensorId(11),
                batch_m: Extent::exact_value(256).probe(None),
                history: PrefillHistory::Causal {
                    last_row: Extent::exact_value(1024).probe(None),
                },
                num_kv_heads: Extent::exact_value(4).probe(None),
                group_heads: Extent::exact_value(1).probe(None),
                head_dim_k: Extent::exact_value(u64::from(head_dim)).probe(None),
                head_dim_v: Extent::exact_value(u64::from(head_dim)).probe(None),
                operand_bytes: 2,
            };

            let frontier = propose_fa2_prefill_frontier_for_device_spec(&problem, device, &ctx)
                .unwrap_or_else(|err| {
                    panic!("{label} (shader_float16={shader_float16}): SIMT menu must not be erased: {err}")
                });
            assert!(
                !frontier.is_empty(),
                "{label} (shader_float16={shader_float16}): SIMT frontier must be non-empty"
            );

            let matched = frontier
                .entries()
                .find(|entry| {
                    let cfg = extract_fa2_cfg(entry);
                    matches!(cfg.product, FlashAttentionProduct::Simt)
                        && cfg.subgroup_width() == sg_width
                        && cfg.layout.packed_g == 1
                        && cfg.layout.block_threads == sg_width
                        && cfg.layout.kv_tile == expected_kv
                        && cfg.layout.w_tile == expected_panel
                })
                .unwrap_or_else(|| {
                    panic!(
                        "{label} (shader_float16={shader_float16}): missing legal layout threads={sg_width}, kv={expected_kv}, panel={expected_panel}"
                    )
                });
            let cfg = extract_fa2_cfg(matched);
            assert_eq!(16 * head_dim / cfg.layout.block_threads, expected_live_o);
            assert_eq!(
                matched.alternative.physical_spec.regs_per_thread,
                expected_regs,
                "{label}: regs_per_thread must honestly model live_o={expected_live_o} + score + scratch"
            );
        }
    }
}

#[test]
fn vulkan_simt_fa2_w512_reported_vs_compiler_managed_residency() {
    let val_equiv = ValEquiv::default();
    let problem = make_fa2_simt_problem("vulkan_w512_simt", 512, 512, 4096);

    // 1. Reported physical register limits (`max_regs_per_thread = 256, max_regs_per_sm = 65536`):
    //    - Wave32: physically infeasible `threads = 32` (`live_o = 256`, `regs >= 270 > 256`) is
    //      rejected by real hardware limits, and `threads = 128` (`live_o = 64`) wins.
    //    - Wave64: exact register occupancy & throughput are modeled across `threads = 64 / 128 / 256`,
    //      and the higher-throughput bounded layout `threads = 128` (`live_o = 64`, `kv = 128`,
    //      `wt = 128`) beats `threads = 64` (`live_o = 128`, `regs >= 142`).
    let reported = ResidencyLimits::Reported(ReportedResidency {
        max_ctas_per_sm: 16,
        max_warps_per_sm: 32,
        max_regs_per_thread: 256,
        max_regs_per_sm: 65_536,
        reg_alloc_granularity: 8,
    });
    for (label, sg_width, smem_bytes, expect_sg_rejected, expected_threads, expected_live_o) in [
        ("Reported_Wave32_W512_48KiB", 32u32, 48 * 1024u32, true, 128u32, 64u32),
        ("Reported_Wave64_W512_64KiB", 64u32, 64 * 1024u32, false, 128u32, 64u32),
    ] {
        let physics = build_vulkan_simt_gpu(
            sg_width,
            false,
            reported,
            smem_bytes,
            Vec::new(),
        );
        let device = physics.spec();
        let ctx = ProviderPlanContext {
            device,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let frontier = propose_fa2_prefill_frontier_for_device_spec(&problem, device, &ctx)
            .unwrap_or_else(|err| panic!("{label}: W=512 SIMT frontier must succeed: {err}"));
        assert!(!frontier.is_empty());

        let specs: Vec<PhysicalCandidateSpec> = frontier
            .entries()
            .map(|e| e.alternative.physical_spec.clone())
            .collect();
        let single_sg_ids: Vec<&str> = frontier
            .entries()
            .filter_map(|e| {
                let cfg = extract_fa2_cfg(e);
                (matches!(cfg.product, FlashAttentionProduct::Simt)
                    && cfg.layout.block_threads == sg_width)
                    .then_some(e.alternative.physical_spec.id.as_str())
            })
            .collect();
        assert!(
            !single_sg_ids.is_empty(),
            "{label}: frontier must emit threads={sg_width} with honest regs_per_thread for planner residency"
        );

        let selected = evaluate_physical_candidates(&specs, &physics)
            .unwrap_or_else(|err| panic!("{label}: evaluate_physical_candidates must succeed: {err}"));
        if expect_sg_rejected {
            for sg_id in &single_sg_ids {
                let rej = selected
                    .rejected
                    .iter()
                    .find(|r| r.id == *sg_id)
                    .unwrap_or_else(|| {
                        panic!("{label}: physically infeasible {sg_id} (regs > 256) must be rejected by planner")
                    });
                assert!(
                    matches!(
                        rej.reason,
                        CandidateRejectReason::RegsExceedThreadLimit {
                            effective_regs,
                            limit: 256,
                        } if effective_regs > 256
                    ),
                    "{label}: expected RegsExceedThreadLimit(>256) for {sg_id}, got {:?}",
                    rej.reason
                );
            }
        } else {
            assert!(
                single_sg_ids.iter().all(|sg_id| {
                    !selected.rejected.iter().any(|r| {
                        r.id == *sg_id
                            && matches!(r.reason, CandidateRejectReason::RegsExceedThreadLimit { .. })
                    })
                }),
                "{label}: threads={sg_width} (regs <= 154 <= 256) must not hit RegsExceedThreadLimit under max_regs_per_thread=256"
            );
        }
        let winner_entry = frontier
            .entries()
            .find(|e| e.alternative.physical_spec.id == selected.winner.id)
            .expect("winner id must match a frontier entry");
        let winner_cfg = extract_fa2_cfg(winner_entry);
        assert_eq!(
            winner_cfg.layout.block_threads, expected_threads,
            "{label}: expected bounded threads={expected_threads} to win, got {} (id={})",
            winner_cfg.layout.block_threads, selected.winner.id
        );
        assert_eq!(
            16 * 512 / winner_cfg.layout.block_threads,
            expected_live_o,
            "{label}: expected winner live_o={expected_live_o}"
        );
    }

    // 2. CompilerManaged (live Vulkan without a proved per-lane hardware ceiling):
    //    both `threads = sg` and bounded `threads = 128` / `256` remain in the frontier with
    //    honestly modeled distinct `regs_per_thread` so loaded `FormedKernelResources` /
    //    downstream physics decides rather than a heuristic legality cutoff.
    for (label, sg_width, smem_bytes, bounded_threads, min_sg_regs, max_bounded_regs) in [
        ("CompilerManaged_Wave32_W512_48KiB", 32u32, 48 * 1024u32, 128u32, 270u32, 90u32),
        ("CompilerManaged_Wave64_W512_64KiB", 64u32, 64 * 1024u32, 256u32, 142u32, 58u32),
    ] {
        let physics = build_vulkan_simt_gpu(
            sg_width,
            false,
            ResidencyLimits::CompilerManaged,
            smem_bytes,
            Vec::new(),
        );
        let device = physics.spec();
        assert!(matches!(
            device.limits().residency,
            ResidencyLimits::CompilerManaged
        ));
        let ctx = ProviderPlanContext {
            device,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let frontier = propose_fa2_prefill_frontier_for_device_spec(&problem, device, &ctx)
            .unwrap_or_else(|err| panic!("{label}: W=512 SIMT frontier must succeed: {err}"));

        let sg_regs: Vec<u32> = frontier
            .entries()
            .filter_map(|e| {
                let cfg = extract_fa2_cfg(e);
                (matches!(cfg.product, FlashAttentionProduct::Simt)
                    && cfg.layout.block_threads == sg_width)
                    .then_some(e.alternative.physical_spec.regs_per_thread)
            })
            .collect();
        let bounded_regs: Vec<u32> = frontier
            .entries()
            .filter_map(|e| {
                let cfg = extract_fa2_cfg(e);
                (matches!(cfg.product, FlashAttentionProduct::Simt)
                    && cfg.layout.block_threads == bounded_threads)
                    .then_some(e.alternative.physical_spec.regs_per_thread)
            })
            .collect();
        assert!(
            !sg_regs.is_empty(),
            "{label}: CompilerManaged frontier must retain threads={sg_width} for downstream residency"
        );
        assert!(
            !bounded_regs.is_empty(),
            "{label}: CompilerManaged frontier must retain bounded threads={bounded_threads}"
        );
        let min_observed_sg = *sg_regs.iter().min().unwrap();
        let max_observed_bounded = *bounded_regs.iter().max().unwrap();
        assert!(
            min_observed_sg >= min_sg_regs,
            "{label}: threads={sg_width} must report honest register pressure >= {min_sg_regs}, got {min_observed_sg}"
        );
        assert!(
            max_observed_bounded <= max_bounded_regs,
            "{label}: bounded threads={bounded_threads} must report <= {max_bounded_regs} regs, got {max_observed_bounded}"
        );
        assert!(
            min_observed_sg > max_observed_bounded,
            "{label}: distinct register pressures must be preserved ({min_observed_sg} > {max_observed_bounded})"
        );
    }
}

#[test]
fn vulkan_simt_fa2_narrow_heads_preserve_single_subgroup_layouts() {
    let val_equiv = ValEquiv::default();

    for (sg_width, smem_bytes, max_live_o) in [
        (64u32, 64 * 1024u32, 32u32),
        (32u32, 48 * 1024u32, 64u32),
    ] {
        let physics = build_vulkan_simt_gpu(
            sg_width,
            false,
            ResidencyLimits::CompilerManaged,
            smem_bytes,
            Vec::new(),
        );
        let device = physics.spec();
        let ctx = ProviderPlanContext {
            device,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };

        for head_dim in [64u32, 128u32] {
            let problem = make_fa2_simt_problem(
                &format!("vulkan_narrow_sg{sg_width}_w{head_dim}"),
                u64::from(head_dim),
                512,
                4096,
            );
            let frontier = propose_fa2_prefill_frontier_for_device_spec(&problem, device, &ctx)
                .unwrap_or_else(|err| {
                    panic!("sg={sg_width} W={head_dim} SIMT frontier must succeed: {err}")
                });
            let single_sg_live_o = 16 * head_dim / sg_width;
            assert!(single_sg_live_o <= max_live_o);
            assert!(
                frontier.entries().any(|entry| {
                    let cfg = extract_fa2_cfg(entry);
                    matches!(cfg.product, FlashAttentionProduct::Simt)
                        && cfg.subgroup_width() == sg_width
                        && cfg.layout.block_threads == sg_width
                        && cfg.layout.num_subgroups == 1
                }),
                "sg={sg_width} W={head_dim} (live_o={single_sg_live_o} <= {max_live_o}) must still allow single-subgroup threads={sg_width}"
            );
        }
    }
}

