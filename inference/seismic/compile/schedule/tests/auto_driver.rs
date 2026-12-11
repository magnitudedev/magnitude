//! End-to-end integration tests for `seismic_schedule::schedule_program`
//! (`lift_entry -> schedule_program -> CompiledArtifact`).
//!
//! Provenance invariant: uses embedded `seismic_std::sources()` exclusively
//! (zero `CARGO_MANIFEST_DIR` or filesystem reads).

use seismic_lang::checked::check_source;
use seismic_lang::entry::ElementBindings;
use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::dense;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    lift_entry, AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, MemoryOrdering,
    PhysicalView, PureBinaryOp, PureExpr, RegionValue, Stmt, StmtId, StorageAccess, StorageId,
    SymExpr, SyncScope, TensorDecl, TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind,
    WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::{
    BackendTarget, BindRequirement, MmaElem, MmaSpec, TargetCapabilities,
};
use seismic_schedule::{
    schedule_program, schedule_program_with_options, DispatchGrid, ExecutionMapping,
    LinearRecurrenceFactorization, PlanOptimality, ScheduleError, ScheduleProgramOptions,
    ScheduledNodeKind, SlotRingLayout, StepEdgeKind, StepNode, TargetContext, SM120_NVFP4_MMA,
};

fn tf32_mma() -> MmaSpec {
    MmaSpec {
        m: 16,
        n: 8,
        k: 8,
        a: MmaElem::TF32,
        b: MmaElem::TF32,
        acc: MmaElem::F32,
        block_scaled: false,
    }
}

fn bf16_mma() -> MmaSpec {
    MmaSpec {
        m: 16,
        n: 8,
        k: 16,
        a: MmaElem::BF16,
        b: MmaElem::BF16,
        acc: MmaElem::F32,
        block_scaled: false,
    }
}

fn f16_wmma_16x16() -> MmaSpec {
    MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    }
}

fn sm120_target(mmas: Vec<MmaSpec>) -> TargetContext {
    TargetContext {
        name: "sm120-cuda".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 99 * 1024,
        max_smem_bytes_per_sm: 99 * 1024,
        max_regs_per_thread: 256,
        max_regs_per_sm: 65536,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: mmas,
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    }
}

fn apple_m5_target() -> TargetContext {
    TargetContext {
        name: "apple-m5-nax".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 32 * 1024,
        max_smem_bytes_per_sm: 32 * 1024,
        max_regs_per_thread: 128,
        max_regs_per_sm: 32768,
        reg_alloc_granularity: 4,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    }
}

fn rdna4_vulkan_target(mmas: Vec<MmaSpec>) -> TargetContext {
    TargetContext {
        name: "rdna4-gfx12-vulkan".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 64 * 1024,
        max_smem_bytes_per_sm: 64 * 1024,
        max_regs_per_thread: 128,
        max_regs_per_sm: 32768,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 64],
        supported_mmas: mmas,
        supports_in_dispatch_host_poll: false,
        supports_shared_u16: true,
        max_grid_dim: None,
    }
}

fn cpu_target() -> TargetContext {
    TargetContext {
        name: "arm64-cpu".to_string(),
        max_threads_per_cta: 64,
        max_ctas_per_sm: 8,
        max_smem_bytes_per_cta: 64 * 1024,
        max_smem_bytes_per_sm: 64 * 1024,
        max_regs_per_thread: 128,
        max_regs_per_sm: 16384,
        reg_alloc_granularity: 1,
        supported_subgroup_sizes: [1, 1],
        supported_mmas: vec![],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    }
}

fn cuda_caps(batch_m: u32) -> TargetCapabilities {
    TargetCapabilities {
        backend: BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        batch_m,
    }
}

fn lift_std_entry(name: &str, bindings: &ElementBindings, admit: AdmitContract) -> LoopProgram {
    let module = check_source(seismic_std::sources()).expect("check embedded seismic-std");
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("entry '{name}' not found in seismic-std"));
    let entry = module
        .entry(info.id, bindings)
        .unwrap_or_else(|e| panic!("instantiate '{name}': {e:?}"));
    lift_entry(&entry, admit)
}

fn f32_const(v: f32) -> PureExpr {
    PureExpr::Const(ReferenceScalar::F32(v.to_bits()))
}

// ============================================================================
// 1. Contraction (`linear`) across backends, M-crossover, and Exact mode
// ============================================================================

#[test]
fn linear_contraction_sm120_decode_vs_prefill_and_exact() {
    let bindings = ElementBindings::new()
        .bind("T", dense(DType::F32))
        .bind("U", dense(DType::F32))
        .bind("V", dense(DType::F32));
    let prog_std = lift_std_entry("linear", &bindings, AdmitContract::Standard);

    // SM120 decode (M = 4 <= 12): register-only hfma2, 0 SMEM, streaming loads.
    let target = sm120_target(vec![SM120_NVFP4_MMA, tf32_mma()]);
    let decode_art =
        schedule_program(&prog_std, &target, cuda_caps(4)).expect("SM120 decode linear");
    assert_eq!(decode_art.admit(), AdmitContract::Standard);
    assert!(decode_art
        .work_domains()
        .iter()
        .all(|(_, s)| !matches!(s, WorkDomainStatus::Unassigned)));

    let mut saw_contract = false;
    for node in decode_art.step_graph().nodes() {
        if let StepNode::Kernel(k) = node {
            assert_eq!(k.budget().smem_bytes, 0, "SM120 decode hfma2 uses 0 SMEM");
            for sn in &k.graph().nodes {
                if let ScheduledNodeKind::Contract {
                    streaming_loads,
                    use_cp_async,
                    recipes,
                    ..
                } = &sn.kind
                {
                    saw_contract = true;
                    assert!(*streaming_loads);
                    assert!(!*use_cp_async);
                    assert!(!recipes.is_empty());
                }
            }
        }
    }
    assert!(saw_contract, "Standard linear must emit a Contract node");

    // SM120 prefill for dense F32 (M = 128 > M_cross(F32) = 95): TensorCoreMma, cp.async + SMEM swizzle.
    let prefill_art =
        schedule_program(&prog_std, &target, cuda_caps(128)).expect("SM120 prefill linear");
    let mut saw_prefill_contract = false;
    for node in prefill_art.step_graph().nodes() {
        if let StepNode::Kernel(k) = node {
            for sn in &k.graph().nodes {
                if let ScheduledNodeKind::Contract {
                    use_cp_async,
                    smem_swizzle,
                    ..
                } = &sn.kind
                {
                    saw_prefill_contract = true;
                    assert!(*use_cp_async);
                    assert!(smem_swizzle.is_some());
                }
            }
        }
    }
    assert!(saw_prefill_contract);

    // Exact mode: ExactOrderedParallelOut (zero Contract/PartitionedReduce/ChunkedWy).
    let prog_exact = lift_std_entry("linear", &bindings, AdmitContract::Exact);
    let exact_art =
        schedule_program(&prog_exact, &target, cuda_caps(4)).expect("Exact linear");
    assert_eq!(exact_art.admit(), AdmitContract::Exact);
    for node in exact_art.step_graph().nodes() {
        if let StepNode::Kernel(k) = node {
            for sn in &k.graph().nodes {
                assert!(
                    !matches!(
                        sn.kind,
                        ScheduledNodeKind::Contract { .. }
                            | ScheduledNodeKind::PartitionedReduce { .. }
                            | ScheduledNodeKind::ChunkedWy { .. }
                    ),
                    "Exact mode must never emit reassociated node: {:?}",
                    sn.kind
                );
            }
        }
    }
}

#[test]
fn linear_contraction_metal_vulkan_and_cpu_targets() {
    let bindings = ElementBindings::new()
        .bind("T", dense(DType::F16))
        .bind("U", dense(DType::F16))
        .bind("V", dense(DType::F16));
    let prog = lift_std_entry("linear", &bindings, AdmitContract::Standard);

    // Apple M5 NAX (M = 4 >= 3 -> StaticExtentMatmul2d)
    let metal_caps = TargetCapabilities {
        backend: BackendTarget::Metal {
            gpu_family: 10,
            has_simdgroup_matrix: true,
            has_nax_int8: true,
            has_bf16: true,
        },
        batch_m: 4,
    };
    let metal_art = schedule_program(&prog, &apple_m5_target(), metal_caps)
        .expect("Apple M5 NAX linear");
    assert!(metal_art.step_graph().verify_acyclic().is_ok());

    // AMD RDNA4 Vulkan (M = 2 -> Wave32 OpSDot)
    let vk_caps = TargetCapabilities {
        backend: BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: true,
            has_int8_coop_mat: true,
            has_int_dot: true,
            has_bf16: true,
        },
        batch_m: 2,
    };
    let vk_art = schedule_program(&prog, &rdna4_vulkan_target(vec![f16_wmma_16x16()]), vk_caps)
        .expect("RDNA4 Vulkan linear");
    assert!(vk_art.step_graph().verify_acyclic().is_ok());

    // CPU target (NEON SDOT, no SME2 MMA) -> CpuSimd execution mapping
    let cpu_caps = TargetCapabilities {
        backend: BackendTarget::Cpu {
            has_sme2: false,
            has_neon_sdot: true,
            has_avx512_vnni: false,
        },
        batch_m: 1,
    };
    let cpu_art = schedule_program(&prog, &cpu_target(), cpu_caps).expect("CPU linear");
    let has_cpu_mapping = cpu_art.step_graph().nodes().iter().any(|n| match n {
        StepNode::Kernel(k) => k
            .graph()
            .nodes
            .iter()
            .any(|sn| matches!(sn.mapping, ExecutionMapping::CpuSimd { .. })),
        _ => false,
    });
    assert!(has_cpu_mapping, "CPU backend must map nodes to CpuSimd");
}

// ============================================================================
// 2. Elementwise / Norm (`rms_norm`, `gelu`)
// ============================================================================

#[test]
fn rms_norm_and_gelu_schedule_cleanly_in_standard_and_exact() {
    let target = sm120_target(vec![SM120_NVFP4_MMA, tf32_mma()]);

    // rms_norm (AssociativeReduce + Parallel epilogue)
    let rms_bindings = ElementBindings::new()
        .bind("T", dense(DType::F32))
        .bind("U", dense(DType::F32))
        .bind("V", dense(DType::F32));
    let rms_std = lift_std_entry("rms_norm", &rms_bindings, AdmitContract::Standard);
    let rms_art =
        schedule_program(&rms_std, &target, cuda_caps(1)).expect("Standard rms_norm");
    assert!(rms_art.step_graph().verify_acyclic().is_ok());
    assert!(rms_art
        .work_domains()
        .iter()
        .all(|(_, s)| !matches!(s, WorkDomainStatus::Unassigned)));

    let has_reduce = rms_art.step_graph().nodes().iter().any(|n| match n {
        StepNode::Kernel(k) => k
            .graph()
            .nodes
            .iter()
            .any(|sn| matches!(sn.kind, ScheduledNodeKind::PartitionedReduce { .. })),
        _ => false,
    });
    assert!(has_reduce, "Standard rms_norm must emit PartitionedReduce");

    // rms_norm in Exact mode
    let rms_exact = lift_std_entry("rms_norm", &rms_bindings, AdmitContract::Exact);
    let rms_exact_art =
        schedule_program(&rms_exact, &target, cuda_caps(1)).expect("Exact rms_norm");
    assert_eq!(rms_exact_art.admit(), AdmitContract::Exact);

    // gelu (pure Parallel elementwise)
    let gelu_bindings = ElementBindings::new()
        .bind("T", dense(DType::F32))
        .bind("U", dense(DType::F32));
    let gelu_prog = lift_std_entry("gelu", &gelu_bindings, AdmitContract::Standard);
    let gelu_art =
        schedule_program(&gelu_prog, &target, cuda_caps(1)).expect("Standard gelu");
    assert!(gelu_art.step_graph().verify_acyclic().is_ok());
    assert!(gelu_art
        .work_domains()
        .iter()
        .all(|(_, s)| !matches!(s, WorkDomainStatus::Unassigned)));
}

// ============================================================================
// 3. Recurrence (`delta_steps` from seismic-std + WY linear recurrence)
// ============================================================================

#[test]
fn delta_steps_and_linear_recurrence_wy_factorization() {
    let target = sm120_target(vec![SM120_NVFP4_MMA, tf32_mma()]);

    // Real linked seismic-std `delta_steps`
    let delta_bindings = ElementBindings::new().bind("A", dense(DType::F32));
    let delta_prog = lift_std_entry("delta_steps", &delta_bindings, AdmitContract::Standard);
    let delta_art =
        schedule_program(&delta_prog, &target, cuda_caps(1)).expect("Standard delta_steps");
    assert!(delta_art.step_graph().verify_acyclic().is_ok());
    assert!(delta_art
        .work_domains()
        .iter()
        .all(|(_, s)| !matches!(s, WorkDomainStatus::Unassigned)));

    // Constructive diagonal linear recurrence: S_t = alpha * S_{t-1} + b
    let state_val = ValId(0);
    let alpha_val = ValId(1);
    let b_val = ValId(2);
    let next_expr = PureExpr::Binary {
        op: PureBinaryOp::Add,
        lhs: Box::new(PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(PureExpr::Val(alpha_val)),
            rhs: Box::new(PureExpr::Val(state_val)),
            dtype: DType::F32,
        }),
        rhs: Box::new(PureExpr::Val(b_val)),
        dtype: DType::F32,
    };
    let rec_loop = Stmt::For {
        domain: WorkDomainId(1),
        axis: AxisId(0),
        start: SymExpr::Const(0),
        end: SymExpr::Const(64),
        step: SymExpr::Const(1),
        parallel: false,
        carries: vec![(state_val, DType::F32, f32_const(0.0), next_expr)],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };
    let rec_prog = LoopProgram {
        source_hash: 0xDEAD_BEEF,
        params: vec![],
        tensors: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(StmtId(0), rec_loop)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Scalar(PureExpr::Val(state_val), DType::F32),
        use_edges: vec![],
        admit: AdmitContract::Standard,
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::SequentialCarry,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let wy_art =
        schedule_program(&rec_prog, &target, cuda_caps(1)).expect("WY linear recurrence");
    let mut saw_wy = false;
    for node in wy_art.step_graph().nodes() {
        if let StepNode::Kernel(k) = node {
            for sn in &k.graph().nodes {
                if let ScheduledNodeKind::ChunkedWy {
                    chunk_size,
                    factorization: LinearRecurrenceFactorization::Diagonal { .. },
                    ..
                } = &sn.kind
                {
                    assert_eq!(*chunk_size, 16);
                    saw_wy = true;
                }
            }
        }
    }
    assert!(saw_wy, "Linear recurrence must factorize into ChunkedWy");

    // Side-effecting recurrence MUST NOT factorize into ChunkedWy.
    let mut se_prog = rec_prog.clone();
    se_prog.work_domains[1].has_observable_side_effect = true;
    let se_art =
        schedule_program(&se_prog, &target, cuda_caps(1)).expect("Side-effect recurrence");
    for node in se_art.step_graph().nodes() {
        if let StepNode::Kernel(k) = node {
            for sn in &k.graph().nodes {
                assert!(
                    !matches!(sn.kind, ScheduledNodeKind::ChunkedWy { .. }),
                    "Side-effecting recurrence must remain sequential"
                );
            }
        }
    }
}

// ============================================================================
// 4. Multi-stage Fusion (`linear_bias`) & `split_k > 1` Anti-Fusion Cut
// ============================================================================

#[test]
fn linear_bias_fuses_at_split_k_1_and_cuts_at_split_k_gt_1() {
    let target = sm120_target(vec![SM120_NVFP4_MMA, bf16_mma(), tf32_mma()]);
    let bindings = ElementBindings::new()
        .bind("T", dense(DType::F32))
        .bind("U", dense(DType::F32))
        .bind("B", dense(DType::F32))
        .bind("V", dense(DType::F32));
    let prog = lift_std_entry("linear_bias", &bindings, AdmitContract::Standard);

    // split_k = 1: fuses contraction + post-contraction bias epilogue with zero fusion cuts.
    let fused_art =
        schedule_program(&prog, &target, cuda_caps(1)).expect("linear_bias split_k=1");
    let fused_launches = fused_art.step_graph().nodes().len();
    assert!(fused_launches >= 1);
    assert!(matches!(
        fused_art.optimality(),
        PlanOptimality::AnalyticalHeuristic { .. }
    ));

    // split_k = 4: post-contraction bias epilogue cannot fuse across split_k > 1 boundary!
    let opts = ScheduleProgramOptions {
        split_k: 4,
        ..Default::default()
    };
    let split_art = schedule_program_with_options(&prog, &target, cuda_caps(1), &opts)
        .expect("linear_bias split_k=4");
    assert!(
        split_art.step_graph().nodes().len() > fused_launches,
        "split_k > 1 must insert a launch cut before post-contraction epilogue ({} vs {})",
        split_art.step_graph().nodes().len(),
        fused_launches
    );
    assert!(matches!(
        split_art.optimality(),
        PlanOptimality::CrossCutUnresolved { cuts } if cuts >= 1
    ));

    // `norm_projection` (with `q4g64` weights) derives its SWAR recipe generically
    // from `PackedPacketLayout` and schedules cleanly on SM120.
    let norm_proj = lift_std_entry(
        "norm_projection",
        &ElementBindings::new(),
        AdmitContract::Standard,
    );
    let norm_proj_art = schedule_program(&norm_proj, &target, cuda_caps(1))
        .expect("norm_projection with q4g64 must schedule cleanly");
    assert!(norm_proj_art.step_graph().nodes().iter().any(|n| {
        matches!(n, StepNode::Kernel(k) if k.graph().nodes.iter().any(|sn| {
            matches!(&sn.kind, ScheduledNodeKind::Contract { recipes, .. }
                if recipes.iter().any(|(_, r)| r.format().name() == "q4g64"))
        }))
    }));
}

// ============================================================================
// 5. NVFP4 Bind-Proof Propagation through Automatic Driver
// ============================================================================

#[test]
fn nvfp4_contraction_propagates_bind_requirement_automatically() {
    let nvfp4_repr = seismic_lang::registry::representation("gguf_nvfp4").expect("gguf_nvfp4");
    let prog = LoopProgram {
        source_hash: 0xF4F4,
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: TensorId(0),
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: nvfp4_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(16), SymExpr::Const(64)],
                    strides: vec![SymExpr::Const(64), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
                role: TensorRole::Input,
            },
            TensorDecl {
                id: TensorId(1),
                view: PhysicalView {
                    storage: StorageId(1),
                    repr: nvfp4_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(8), SymExpr::Const(64)],
                    strides: vec![SymExpr::Const(64), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
                role: TensorRole::Input,
            },
        ],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        admit: AdmitContract::Standard,
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };

    let target = sm120_target(vec![SM120_NVFP4_MMA]);
    let art = schedule_program(&prog, &target, cuda_caps(16))
        .expect("SM120 NVFP4 prefill contraction");
    assert!(art
        .bind_requirements()
        .iter()
        .any(|r| r.tensor == TensorId(0) && r.requirement == BindRequirement::NvFp4ScaleBit7Clear));
    assert!(art
        .bind_requirements()
        .iter()
        .any(|r| r.tensor == TensorId(1) && r.requirement == BindRequirement::NvFp4ScaleBit7Clear));
}

// ============================================================================
// 6. Protocol / Host-Device Wait (`InDispatch` vs `SplitAtPublication`) & Slab
// ============================================================================

#[test]
fn protocol_wait_selects_in_dispatch_on_cuda_and_split_at_publication_on_vulkan() {
    let u64_repr = dense(DType::U64);
    let f32_repr = dense(DType::F32);
    let slot_tid = TensorId(0);
    let slab_tid = TensorId(1);
    let out_tid = TensorId(2);

    let publish_stmt = Stmt::Atomic {
        scope_id: ControlScopeId(0),
        dst_val: ValId(0),
        op: AtomicOp::StoreReleaseU64,
        tensor: slot_tid,
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        args: vec![PureExpr::Const(ReferenceScalar::U64(1))],
        ordering: MemoryOrdering::Release,
        scope: SyncScope::System,
        dtype: DType::U64,
        slot_view: None,
    };
    let wait_stmt = Stmt::While {
        domain: WorkDomainId(1),
        cond_block: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![
                (
                    StmtId(1),
                    Stmt::Atomic {
                        scope_id: ControlScopeId(1),
                        dst_val: ValId(1),
                        op: AtomicOp::LoadAcquireU64,
                        tensor: slot_tid,
                        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                        args: vec![],
                        ordering: MemoryOrdering::Acquire,
                        scope: SyncScope::System,
                        dtype: DType::U64,
                        slot_view: None,
                    },
                ),
                (
                    StmtId(5),
                    Stmt::Atomic {
                        scope_id: ControlScopeId(1),
                        dst_val: ValId(2),
                        op: AtomicOp::LoadAcquireU64,
                        tensor: slot_tid,
                        indices: vec![PureExpr::Const(ReferenceScalar::U32(1))],
                        args: vec![],
                        ordering: MemoryOrdering::Acquire,
                        scope: SyncScope::System,
                        dtype: DType::U64,
                        slot_view: None,
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        cond: PureExpr::Binary {
            op: PureBinaryOp::LogicalAnd,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Eq,
                lhs: Box::new(PureExpr::Val(ValId(1))),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(1))),
                dtype: DType::Bool,
            }),
            rhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::LogicalAnd,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Ne,
                    lhs: Box::new(PureExpr::Val(ValId(2))),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(1))),
                    dtype: DType::Bool,
                }),
                rhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Ne,
                    lhs: Box::new(PureExpr::Val(ValId(2))),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(1u64 | (1u64 << 63)))),
                    dtype: DType::Bool,
                }),
                dtype: DType::Bool,
            }),
            dtype: DType::Bool,
        },
        carries: vec![],
        body: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(2),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };
    let consume_stmt = Stmt::If {
        cond: PureExpr::Binary {
            op: PureBinaryOp::LogicalAnd,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Eq,
                lhs: Box::new(PureExpr::Val(ValId(1))),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(1))),
                dtype: DType::Bool,
            }),
            rhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Eq,
                lhs: Box::new(PureExpr::Val(ValId(2))),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(1))),
                dtype: DType::Bool,
            }),
            dtype: DType::Bool,
        },
        then_block: Block {
            scope: ControlScopeId(4),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(6),
                Stmt::For {
                    domain: WorkDomainId(3),
                    axis: AxisId(0),
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(32),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(3),
                        domain: WorkDomainId(3),
                        params: vec![],
                        stmts: vec![(
                            StmtId(3),
                            Stmt::Store {
                                scope: ControlScopeId(3),
                                tensor: out_tid,
                                indices: vec![PureExpr::Axis(AxisId(0))],
                                value: f32_const(1.0),
                            },
                        )],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                },
            )],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        else_block: Block {
            scope: ControlScopeId(5),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        joins: vec![],
    };

    let prog = LoopProgram {
        source_hash: 0x9001,
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: slot_tid,
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: u64_repr,
                    decoded_dtype: DType::U64,
                    extents: vec![SymExpr::Const(2)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 7,
                    access: StorageAccess::Awaited,
                    slab: None,
                },
                role: TensorRole::InOut,
            },
            TensorDecl {
                id: slab_tid,
                view: PhysicalView {
                    storage: StorageId(1),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(32)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 7,
                    access: StorageAccess::Slab { writable: false },
                    slab: None,
                },
                role: TensorRole::Input,
            },
            TensorDecl {
                id: out_tid,
                view: PhysicalView {
                    storage: StorageId(2),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(32)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role: TensorRole::Output,
            },
        ],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (StmtId(0), publish_stmt),
                (StmtId(2), wait_stmt),
                (StmtId(4), consume_stmt),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(out_tid),
        use_edges: vec![],
        admit: AdmitContract::Standard,
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::ControlLoop,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(2),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(3),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    // CUDA (supports_in_dispatch_host_poll = true) -> InDispatch + PdlOverlap + RequestPages/AwaitPages
    let cuda_opts = ScheduleProgramOptions {
        slot_ring_layout: Some(SlotRingLayout {
            flight_slots: 1,
            slot_stride_bytes: 16,
            req_offset_bytes: 0,
            ans_offset_bytes: 8,
        }),
        page_lookahead_depth: 2,
        ..Default::default()
    };
    let cuda_art = schedule_program_with_options(
        &prog,
        &sm120_target(vec![SM120_NVFP4_MMA]),
        cuda_caps(1),
        &cuda_opts,
    )
    .expect("CUDA InDispatch protocol");
    assert!(cuda_art.step_graph().verify_acyclic().is_ok());
    assert!(cuda_art
        .step_graph()
        .nodes()
        .iter()
        .any(|n| matches!(n, StepNode::Kernel(k) if k.in_dispatch_wait().is_some())));
    assert!(cuda_art
        .step_graph()
        .nodes()
        .iter()
        .any(|n| matches!(n, StepNode::RequestPages(p) if p.lookahead_depth == 2)));
    assert!(cuda_art
        .step_graph()
        .nodes()
        .iter()
        .any(|n| matches!(n, StepNode::AwaitPages(_))));
    assert!(cuda_art
        .step_graph()
        .edges()
        .iter()
        .any(|e| e.kind == StepEdgeKind::PdlOverlap));
    assert!(!cuda_art
        .step_graph()
        .edges()
        .iter()
        .any(|e| e.kind == StepEdgeKind::SplitAtPublication));

    // Vulkan (supports_in_dispatch_host_poll = false) -> SplitAtPublication + HostWait
    let vk_caps = TargetCapabilities {
        backend: BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: false,
            has_int8_coop_mat: false,
            has_int_dot: true,
            has_bf16: true,
        },
        batch_m: 1,
    };
    let vk_art = schedule_program(&prog, &rdna4_vulkan_target(vec![]), vk_caps)
        .expect("Vulkan SplitAtPublication protocol");
    assert!(vk_art.step_graph().verify_acyclic().is_ok());
    assert!(vk_art
        .step_graph()
        .nodes()
        .iter()
        .any(|n| matches!(n, StepNode::HostWait(_))));
    assert!(vk_art
        .step_graph()
        .edges()
        .iter()
        .any(|e| e.kind == StepEdgeKind::SplitAtPublication));
}

// ============================================================================
// 7. Fail-Closed Rejection on Invalid Contracts & Unsupported Targets
// ============================================================================

#[test]
fn fail_closed_on_invalid_contracts_and_unsupported_targets() {
    let bindings = ElementBindings::new()
        .bind("T", dense(DType::F32))
        .bind("U", dense(DType::F32))
        .bind("V", dense(DType::F32));
    let prog_std = lift_std_entry("linear", &bindings, AdmitContract::Standard);
    let prog_exact = lift_std_entry("linear", &bindings, AdmitContract::Exact);
    let target = sm120_target(vec![SM120_NVFP4_MMA, tf32_mma()]);

    // 1. Both Exact and Standard programs schedule cleanly with a single TargetCapabilities
    //    (AdmitContractMismatch is unrepresentable by construction).
    assert!(schedule_program(&prog_exact, &target, cuda_caps(1)).is_ok());
    assert!(schedule_program(&prog_std, &target, cuda_caps(1)).is_ok());

    // 2. batch_m = 0 -> InvalidBatchSize
    assert!(matches!(
        schedule_program(&prog_std, &target, cuda_caps(0)),
        Err(ScheduleError::InvalidBatchSize { batch_m: 0 })
    ));

    // 4. Empty program (zero work_domains) -> EmptyProgram
    let mut empty_prog = prog_std.clone();
    empty_prog.work_domains.clear();
    assert_eq!(
        schedule_program(&empty_prog, &target, cuda_caps(1)),
        Err(ScheduleError::EmptyProgram)
    );

    // 5. SM120 prefill (M = 128 > M_cross(F32)) without any MMA advertised -> ContractionStrategy error
    let no_mma_sm120 = sm120_target(vec![]);
    assert!(matches!(
        schedule_program(&prog_std, &no_mma_sm120, cuda_caps(128)),
        Err(ScheduleError::ContractionStrategy { .. })
    ));

    // 6. SM120 prefill with NVFP4 MMA only (no TF32/F32 MMA for f32 operands) -> ContractionStrategy error
    let nvfp4_only_sm120 = sm120_target(vec![SM120_NVFP4_MMA]);
    assert!(matches!(
        schedule_program(&prog_std, &nvfp4_only_sm120, cuda_caps(128)),
        Err(ScheduleError::ContractionStrategy { .. })
    ));

    // 7. Target with impossibly tight register budget -> ResourceBudget error
    let mut tiny_target = target.clone();
    tiny_target.max_regs_per_thread = 4;
    assert!(matches!(
        schedule_program(&prog_std, &tiny_target, cuda_caps(1)),
        Err(ScheduleError::ResourceBudget { .. })
    ));
}

// ============================================================================
// 8. Corpus Gap Regressions: q4g64 Contraction, Empty Wrapper Domains, 0-SMEM Cut
// ============================================================================

#[test]
fn q4g64_contraction_schedules_cleanly_on_sm120() {
    let q4g64_repr = seismic_lang::registry::representation("q4g64").expect("q4g64");
    let f32_repr = dense(DType::F32);
    let prog = LoopProgram {
        source_hash: 0x9464_0001,
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: TensorId(0),
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(1), SymExpr::Const(64)],
                    strides: vec![SymExpr::Const(64), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
                role: TensorRole::Input,
            },
            TensorDecl {
                id: TensorId(1),
                view: PhysicalView {
                    storage: StorageId(1),
                    repr: q4g64_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(64), SymExpr::Const(64)],
                    strides: vec![SymExpr::Const(64), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
                role: TensorRole::Input,
            },
        ],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        admit: AdmitContract::Standard,
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };

    let f16_mma = MmaSpec {
        m: 16,
        n: 8,
        k: 16,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let target = sm120_target(vec![SM120_NVFP4_MMA, f16_mma, tf32_mma()]);
    for batch_m in [1u32, 12, 16] {
        let art = schedule_program(&prog, &target, cuda_caps(batch_m))
            .unwrap_or_else(|e| panic!("q4g64 contraction at M={batch_m} must succeed: {e}"));
        let has_q4_contract = art.step_graph().nodes().iter().any(|n| {
            matches!(n, StepNode::Kernel(k) if k.graph().nodes.iter().any(|sn| {
                matches!(&sn.kind, ScheduledNodeKind::Contract { recipes, .. }
                    if recipes.iter().any(|(tid, r)| *tid == TensorId(1) && r.mma() != Some(SM120_NVFP4_MMA)))
            }))
        });
        assert!(
            has_q4_contract,
            "M={batch_m} must emit non-NVFP4 Contract for q4g64"
        );
    }
}

#[test]
fn empty_parallel_and_if_else_wrapper_domains_never_emit_empty_exact_ordered_parallel_out() {
    let f32_repr = dense(DType::F32);
    // Program with:
    // - Outer parallel For (domain 1) containing an If whose then-branch has a hot
    //   AssociativeReduce (domain 3) and whose else-branch (domain 4) is EMPTY
    //   (mirrors `corrector_rows`, `routed_expert_norm`, `vision_norm`).
    // - Plus an unclaimed empty Parallel wrapper domain (domain 5).
    let reduce_loop = Stmt::For {
        domain: WorkDomainId(3),
        axis: AxisId(1),
        start: SymExpr::Const(0),
        end: SymExpr::Const(64),
        step: SymExpr::Const(1),
        parallel: false,
        carries: vec![(
            ValId(1),
            DType::F32,
            PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
            PureExpr::Val(ValId(1)),
        )],
        body: Block {
            scope: ControlScopeId(3),
            domain: WorkDomainId(3),
            params: vec![],
            stmts: vec![],
            yields: vec![RegionValue::Scalar(PureExpr::Val(ValId(1)), DType::F32)],
            local_scratches: Vec::new(),
        },
    };
    let if_stmt = Stmt::If {
        cond: PureExpr::Const(ReferenceScalar::Bool(true)),
        then_block: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(2),
            params: vec![],
            stmts: vec![(StmtId(2), reduce_loop)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        else_block: Block {
            scope: ControlScopeId(4),
            domain: WorkDomainId(4),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        joins: vec![],
    };
    let outer_for = Stmt::For {
        domain: WorkDomainId(1),
        axis: AxisId(0),
        start: SymExpr::Const(0),
        end: SymExpr::Const(16),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![(StmtId(1), if_stmt)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };

    let prog = LoopProgram {
        source_hash: 0x0606_0001,
        params: vec![],
        tensors: vec![TensorDecl {
            id: TensorId(0),
            view: PhysicalView {
                storage: StorageId(0),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(16), SymExpr::Const(64)],
                strides: vec![SymExpr::Const(64), SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 1,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
            role: TensorRole::Output,
        }],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(StmtId(0), outer_for)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        admit: AdmitContract::Standard,
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(2),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(3),
                kind: WorkDomainKind::AssociativeReduce,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(4),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(5),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let target = sm120_target(vec![SM120_NVFP4_MMA, tf32_mma()]);
    let art = schedule_program(&prog, &target, cuda_caps(1))
        .expect("empty wrapper domains must schedule without empty ExactOrderedParallelOut");

    // Verify no ExactOrderedParallelOut has empty stmts anywhere in the compiled artifact.
    for node in art.step_graph().nodes() {
        if let StepNode::Kernel(k) = node {
            for sn in &k.graph().nodes {
                if let ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. } = &sn.kind {
                    assert!(
                        !stmts.is_empty(),
                        "ExactOrderedParallelOut must never have empty stmts"
                    );
                }
            }
        }
    }
    // Empty wrapper domains (4 and 5) are cleanly eliminated.
    assert!(art.work_domains().iter().any(|(id, st)| {
        *id == WorkDomainId(4) && matches!(st, WorkDomainStatus::ProvenEliminated { .. })
    }));
    assert!(art.work_domains().iter().any(|(id, st)| {
        *id == WorkDomainId(5) && matches!(st, WorkDomainStatus::ProvenEliminated { .. })
    }));
}

#[test]
fn sm120_register_only_hfma2_cuts_fusion_boundary_before_smem_requiring_chunked_wy() {
    let f32_repr = dense(DType::F32);
    // Mirrors `vision_linear` / `vision_pool` on SM120 (M <= 12):
    // Outer parallel loop containing a Contraction (selects 0-SMEM UnifiedMultiRowHfma2)
    // followed by a SequentialCarry (emits ChunkedWy requiring 1024 B SMEM) consuming
    // the contraction's carry ValId.
    let contract_loop = Stmt::For {
        domain: WorkDomainId(2),
        axis: AxisId(1),
        start: SymExpr::Const(0),
        end: SymExpr::Const(64),
        step: SymExpr::Const(1),
        parallel: false,
        carries: vec![(
            ValId(1),
            DType::F32,
            PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
            PureExpr::Val(ValId(1)),
        )],
        body: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(2),
            params: vec![],
            stmts: vec![],
            yields: vec![RegionValue::Scalar(PureExpr::Val(ValId(1)), DType::F32)],
            local_scratches: Vec::new(),
        },
    };
    let seq_carry_loop = Stmt::For {
        domain: WorkDomainId(3),
        axis: AxisId(2),
        start: SymExpr::Const(0),
        end: SymExpr::Const(4),
        step: SymExpr::Const(1),
        parallel: false,
        carries: vec![(
            ValId(3),
            DType::F32,
            PureExpr::Val(ValId(1)), // consumes contraction carry ValId(1)
            PureExpr::Val(ValId(3)),
        )],
        body: Block {
            scope: ControlScopeId(3),
            domain: WorkDomainId(3),
            params: vec![],
            stmts: vec![],
            yields: vec![RegionValue::Scalar(PureExpr::Val(ValId(3)), DType::F32)],
            local_scratches: Vec::new(),
        },
    };
    let outer_for = Stmt::For {
        domain: WorkDomainId(1),
        axis: AxisId(0),
        start: SymExpr::Const(0),
        end: SymExpr::Const(32),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![(StmtId(1), contract_loop), (StmtId(2), seq_carry_loop)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };

    let prog = LoopProgram {
        source_hash: 0x0808_0001,
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: TensorId(0),
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(1), SymExpr::Const(64)],
                    strides: vec![SymExpr::Const(64), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
                role: TensorRole::Input,
            },
            TensorDecl {
                id: TensorId(1),
                view: PhysicalView {
                    storage: StorageId(1),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(32), SymExpr::Const(64)],
                    strides: vec![SymExpr::Const(64), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
                role: TensorRole::Input,
            },
        ],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(StmtId(0), outer_for)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        admit: AdmitContract::Standard,
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(2),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(3),
                kind: WorkDomainKind::SequentialCarry,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let target = sm120_target(vec![SM120_NVFP4_MMA, tf32_mma()]);
    for batch_m in [1u32, 8, 12] {
        let art = schedule_program(&prog, &target, cuda_caps(batch_m))
            .unwrap_or_else(|e| panic!("SM120 M={batch_m} Contraction+ChunkedWy must succeed: {e}"));

        // Must emit separate launches: Contract launch has 0 SMEM, ChunkedWy launch has >0 SMEM.
        let mut saw_zero_smem_contract = false;
        let mut saw_chunked_wy = false;
        for node in art.step_graph().nodes() {
            if let StepNode::Kernel(k) = node {
                let has_contract = k
                    .graph()
                    .nodes
                    .iter()
                    .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }));
                let has_wy = k
                    .graph()
                    .nodes
                    .iter()
                    .any(|n| matches!(n.kind, ScheduledNodeKind::ChunkedWy { .. }));
                assert!(
                    !(has_contract && has_wy),
                    "M={batch_m}: register-only UnifiedMultiRowHfma2 must not fuse with ChunkedWy"
                );
                if has_contract {
                    assert_eq!(
                        k.budget().smem_bytes,
                        0,
                        "M={batch_m}: UnifiedMultiRowHfma2 launch must have 0 SMEM"
                    );
                    saw_zero_smem_contract = true;
                }
                if has_wy {
                    saw_chunked_wy = true;
                }
            }
        }
        assert!(saw_zero_smem_contract, "M={batch_m}: expected 0-SMEM Contract launch");
        assert!(saw_chunked_wy, "M={batch_m}: expected ChunkedWy launch");
    }
}

// ============================================================================
// 9. Outer Parallel 2D Grid Mapping & Full StageDag Multi-Output Fusion
// ============================================================================

#[test]
fn outer_parallel_loops_over_inner_sequential_work_map_to_2d_cta_grid() {
    let f32_repr = dense(DType::F32);
    let m_ext = SymExpr::Extent {
        tensor: TensorId(0),
        axis: 0,
    };
    let kv_ext = SymExpr::Extent {
        tensor: TensorId(0),
        axis: 1,
    };

    // Mirrors `attention_decode` / `attention_prefill` outer `(row, kv_head)`
    // parallel loops (proven by `loop-ir::analyze_parallel_loops`) wrapping an
    // inner sequential `ControlLoop` (`for span in 0..8`).
    let inner_seq_loop = Stmt::For {
        domain: WorkDomainId(3),
        axis: AxisId(2),
        start: SymExpr::Const(0),
        end: SymExpr::Const(8),
        step: SymExpr::Const(1),
        parallel: false,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(3),
            domain: WorkDomainId(3),
            params: vec![],
            stmts: vec![(
                StmtId(3),
                Stmt::Store {
                    scope: ControlScopeId(3),
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(1))],
                    value: f32_const(1.0),
                },
            )],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };
    let kv_loop = Stmt::For {
        domain: WorkDomainId(2),
        axis: AxisId(1),
        start: SymExpr::Const(0),
        end: kv_ext.clone(),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(2),
            params: vec![],
            stmts: vec![(StmtId(2), inner_seq_loop)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };
    let row_loop = Stmt::For {
        domain: WorkDomainId(1),
        axis: AxisId(0),
        start: SymExpr::Const(0),
        end: m_ext.clone(),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![(StmtId(1), kv_loop)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };

    for admit in [AdmitContract::Standard, AdmitContract::Exact] {
        let prog = LoopProgram {
            source_hash: 0x2D00_0001,
            params: vec![],
            tensors: vec![TensorDecl {
                id: TensorId(0),
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(4), SymExpr::Const(8)],
                    strides: vec![SymExpr::Const(8), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role: TensorRole::Output,
            }],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(StmtId(0), row_loop.clone())],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(TensorId(0)),
            use_edges: vec![],
            admit,
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(3),
                    kind: WorkDomainKind::ControlLoop,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        };

        let target = sm120_target(vec![SM120_NVFP4_MMA, tf32_mma()]);
        let art = schedule_program(&prog, &target, cuda_caps(1))
            .expect("2D parallel outer over inner sequential must schedule cleanly");
        assert!(art.step_graph().verify_acyclic().is_ok());

        let kernels: Vec<_> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(kernels.len(), 1);
        let k = kernels[0];
        assert_eq!(
            k.grid(),
            &DispatchGrid::Direct([kv_ext.clone(), m_ext.clone(), SymExpr::Const(1)]),
            "outer 2D parallel loop must map (kv, row) onto 2D CTA grid [KV, M, 1]"
        );
        assert_eq!(k.block(), [1, 1, 1]);
        assert!(k.graph().nodes.iter().any(|sn| matches!(
            &sn.kind,
            ScheduledNodeKind::ExactOrderedParallelOut { parallel_output_axes, .. }
                if parallel_output_axes == &[0, 1]
        )));
    }
}

#[test]
fn outer_parallel_loops_with_loop_local_scratch_map_to_2d_cta_grid() {
    let f32_repr = dense(DType::F32);
    let m_ext = SymExpr::Extent {
        tensor: TensorId(0),
        axis: 0,
    };
    let kv_ext = SymExpr::Extent {
        tensor: TensorId(0),
        axis: 1,
    };

    // Inner sequential loop writes to loop-local `TensorId(1)` (unindexed by row/kv)
    // and then writes the final output `TensorId(0)[row, kv]`.
    let inner_seq_loop = Stmt::For {
        domain: WorkDomainId(3),
        axis: AxisId(2),
        start: SymExpr::Const(0),
        end: SymExpr::Const(8),
        step: SymExpr::Const(1),
        parallel: false,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(3),
            domain: WorkDomainId(3),
            params: vec![],
            stmts: vec![
                (
                    StmtId(3),
                    Stmt::Store {
                        scope: ControlScopeId(3),
                        tensor: TensorId(1),
                        indices: vec![PureExpr::Axis(AxisId(2))],
                        value: f32_const(1.0),
                    },
                ),
                (
                    StmtId(4),
                    Stmt::Store {
                        scope: ControlScopeId(3),
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(1))],
                        value: f32_const(2.0),
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };
    let kv_loop = Stmt::For {
        domain: WorkDomainId(2),
        axis: AxisId(1),
        start: SymExpr::Const(0),
        end: kv_ext.clone(),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(2),
            params: vec![],
            stmts: vec![(StmtId(2), inner_seq_loop)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };
    let row_loop = Stmt::For {
        domain: WorkDomainId(1),
        axis: AxisId(0),
        start: SymExpr::Const(0),
        end: m_ext.clone(),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![(StmtId(1), kv_loop)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };

    let prog = LoopProgram {
        source_hash: 0x2D00_0002,
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: TensorId(0),
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(4), SymExpr::Const(8)],
                    strides: vec![SymExpr::Const(8), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role: TensorRole::Output,
            },
            TensorDecl {
                id: TensorId(1),
                view: PhysicalView {
                    storage: StorageId(1),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(8)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role: TensorRole::Scratch,
            },
        ],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(StmtId(0), row_loop)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        admit: AdmitContract::Standard,
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(2),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(3),
                kind: WorkDomainKind::ControlLoop,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let target = sm120_target(vec![SM120_NVFP4_MMA, tf32_mma()]);
    let art = schedule_program(&prog, &target, cuda_caps(1))
        .expect("2D parallel outer with loop-local scratch must schedule cleanly");
    assert!(art.step_graph().verify_acyclic().is_ok());

    let kernels: Vec<_> = art
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert_eq!(kernels.len(), 1);
    assert_eq!(
        kernels[0].grid(),
        &DispatchGrid::Direct([kv_ext, m_ext, SymExpr::Const(1)]),
        "2D parallel loop with loop-local scratch must map onto 2D CTA grid [KV, M, 1]"
    );
    assert_eq!(kernels[0].block(), [1, 1, 1]);
}

#[test]
fn dag_fusion_horizontally_merges_same_grid_sibling_contractions_and_splits_mismatched_grids() {
    let f32_repr = dense(DType::F32);
    let make_tensor = |id: u32, rows: i64, cols: i64, role: TensorRole| TensorDecl {
        id: TensorId(id),
        view: PhysicalView {
            storage: StorageId(id),
            repr: f32_repr,
            decoded_dtype: DType::F32,
            extents: vec![SymExpr::Const(rows), SymExpr::Const(cols)],
            strides: vec![SymExpr::Const(cols), SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            generation: 1,
            access: match role {
                TensorRole::Input => StorageAccess::DeviceRead,
                _ => StorageAccess::DeviceReadWrite,
            },
            slab: None,
        },
        role,
    };

    let make_contract_nest = |base_wd: u32,
                              base_ax: u32,
                              base_stmt: u32,
                              base_val: u32,
                              n_extent: i64,
                              weight_tid: TensorId,
                              out_tid: TensorId| {
        let k_loop = Stmt::For {
            domain: WorkDomainId(base_wd + 2),
            axis: AxisId(base_ax + 2),
            start: SymExpr::Const(0),
            end: SymExpr::Const(64),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![(
                ValId(base_val),
                DType::F32,
                f32_const(0.0),
                PureExpr::Val(ValId(base_val)),
            )],
            body: Block {
                scope: ControlScopeId(base_wd + 2),
                domain: WorkDomainId(base_wd + 2),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(base_stmt + 3),
                        Stmt::Load {
                            scope: ControlScopeId(base_wd + 2),
                            dst: ValId(base_val + 1),
                            tensor: TensorId(0), // shared input `x`
                            indices: vec![
                                PureExpr::Axis(AxisId(base_ax)),
                                PureExpr::Axis(AxisId(base_ax + 2)),
                            ],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(base_stmt + 4),
                        Stmt::Load {
                            scope: ControlScopeId(base_wd + 2),
                            dst: ValId(base_val + 2),
                            tensor: weight_tid,
                            indices: vec![
                                PureExpr::Axis(AxisId(base_ax + 1)),
                                PureExpr::Axis(AxisId(base_ax + 2)),
                            ],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                ],
                yields: vec![RegionValue::Scalar(PureExpr::Val(ValId(base_val)), DType::F32)],
                local_scratches: Vec::new(),
            },
        };
        let store_out = Stmt::Store {
            scope: ControlScopeId(base_wd + 1),
            tensor: out_tid,
            indices: vec![
                PureExpr::Axis(AxisId(base_ax)),
                PureExpr::Axis(AxisId(base_ax + 1)),
            ],
            value: PureExpr::Val(ValId(base_val)),
        };
        let col_loop = Stmt::For {
            domain: WorkDomainId(base_wd + 1),
            axis: AxisId(base_ax + 1),
            start: SymExpr::Const(0),
            end: SymExpr::Const(n_extent),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(base_wd + 1),
                domain: WorkDomainId(base_wd + 1),
                params: vec![],
                stmts: vec![
                    (StmtId(base_stmt + 2), k_loop),
                    (StmtId(base_stmt + 5), store_out),
                ],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        };
        Stmt::For {
            domain: WorkDomainId(base_wd),
            axis: AxisId(base_ax),
            start: SymExpr::Const(0),
            end: SymExpr::Const(4),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(base_wd),
                domain: WorkDomainId(base_wd),
                params: vec![],
                stmts: vec![(StmtId(base_stmt + 1), col_loop)],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        }
    };

    // Case 1: Two sibling contractions with IDENTICAL grid `[128, 4, 1]` sharing input `TensorId(0)`
    // (mirrors `gate` + `up` in `dense_expand`) -> horizontally merged into ONE launch!
    let same_grid_prog = LoopProgram {
        source_hash: 0xDA60_0001,
        params: vec![],
        tensors: vec![
            make_tensor(0, 4, 64, TensorRole::Input),
            make_tensor(1, 128, 64, TensorRole::Input),
            make_tensor(2, 128, 64, TensorRole::Input),
            make_tensor(3, 4, 128, TensorRole::Output),
            make_tensor(4, 4, 128, TensorRole::Output),
        ],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (
                    StmtId(0),
                    make_contract_nest(1, 0, 0, 0, 128, TensorId(1), TensorId(3)),
                ),
                (
                    StmtId(10),
                    make_contract_nest(4, 3, 10, 10, 128, TensorId(2), TensorId(4)),
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(TensorId(3)),
        use_edges: vec![],
        admit: AdmitContract::Standard,
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(2),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(3),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(4),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(5),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(6),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let target = sm120_target(vec![SM120_NVFP4_MMA, tf32_mma()]);
    let same_art = schedule_program(&same_grid_prog, &target, cuda_caps(4))
        .expect("same-grid sibling contractions must schedule cleanly");
    assert_eq!(
        same_art.step_graph().nodes().len(),
        1,
        "StageDag horizontal sibling merge must fuse same-grid gate+up contractions into 1 launch"
    );
    if let StepNode::Kernel(k) = &same_art.step_graph().nodes()[0] {
        let contracts = k
            .graph()
            .nodes
            .iter()
            .filter(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }))
            .count();
        assert_eq!(contracts, 2, "fused launch must contain both sibling Contract nodes");
        assert!(
            k.block()[0] <= 32,
            "multi-contract launch must cap block_x to subgroup_size (got {})",
            k.block()[0]
        );
    }

    // Case 2: Two sibling contractions with DIFFERENT N grids (`[256, 4, 1]` vs `[64, 4, 1]`,
    // mirrors `Q` vs `K` in `attention_project`) -> MUST stay in separate launches!
    let mut diff_grid_prog = same_grid_prog.clone();
    diff_grid_prog.tensors[1] = make_tensor(1, 256, 64, TensorRole::Input);
    diff_grid_prog.tensors[2] = make_tensor(2, 64, 64, TensorRole::Input);
    diff_grid_prog.tensors[3] = make_tensor(3, 4, 256, TensorRole::Output);
    diff_grid_prog.tensors[4] = make_tensor(4, 4, 64, TensorRole::Output);
    diff_grid_prog.body.stmts = vec![
        (
            StmtId(0),
            make_contract_nest(1, 0, 0, 0, 256, TensorId(1), TensorId(3)),
        ),
        (
            StmtId(10),
            make_contract_nest(4, 3, 10, 10, 64, TensorId(2), TensorId(4)),
        ),
    ];

    let diff_art = schedule_program(&diff_grid_prog, &target, cuda_caps(4))
        .expect("mismatched-grid sibling contractions must schedule cleanly");
    assert_eq!(
        diff_art.step_graph().nodes().len(),
        2,
        "mismatched-grid sibling contractions (Q vs K) must remain in separate launches"
    );

    // Both production artifacts carry a verified post-legalization `DagScratchPlan`
    // aligned 1:1 with their finalized kernel launches and CTA SMEM budgets.
    let same_scratch = same_art
        .dag_scratch_plan()
        .expect("production CompiledArtifact must attach verified DagScratchPlan");
    assert_eq!(same_scratch.group_boundaries.len(), 1);
    assert_eq!(same_scratch.launch_staging_smem_bytes.len(), 1);
    assert!(
        same_scratch.total_launch_smem_bytes(0) <= target.max_smem_bytes_per_cta,
        "staging + scratch SMEM must respect CTA cap"
    );

    let diff_scratch = diff_art
        .dag_scratch_plan()
        .expect("multi-launch CompiledArtifact must attach verified DagScratchPlan");
    assert_eq!(diff_scratch.group_boundaries.len(), 2);
    assert_eq!(diff_scratch.launch_staging_smem_bytes.len(), 2);
    for l in 0..2 {
        assert!(diff_scratch.total_launch_smem_bytes(l) <= target.max_smem_bytes_per_cta);
    }
}

#[test]
fn while_loop_with_inner_hot_domain_is_not_flattened_into_linear_stages() {
    let f32_repr = dense(DType::F32);
    let make_tensor = |id: u32, len: i64, role: TensorRole| TensorDecl {
        id: TensorId(id),
        view: PhysicalView {
            storage: StorageId(id),
            repr: f32_repr,
            decoded_dtype: DType::F32,
            extents: vec![SymExpr::Const(len)],
            strides: vec![SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            generation: 1,
            access: match role {
                TensorRole::Input => StorageAccess::DeviceRead,
                _ => StorageAccess::DeviceReadWrite,
            },
            slab: None,
        },
        role,
    };

    // Inner AssociativeReduce inside a Stmt::While loop body.
    let inner_reduce = Stmt::For {
        domain: WorkDomainId(2),
        axis: AxisId(0),
        start: SymExpr::Const(0),
        end: SymExpr::Const(64),
        step: SymExpr::Const(1),
        parallel: false,
        carries: vec![(
            ValId(10),
            DType::F32,
            PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Val(ValId(10))),
                rhs: Box::new(PureExpr::Val(ValId(11))),
                dtype: DType::F32,
            },
        )],
        body: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(2),
            params: vec![],
            stmts: vec![(
                StmtId(2),
                Stmt::Load {
                    scope: ControlScopeId(2),
                    dst: ValId(11),
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Axis(AxisId(0))],
                    dtype: DType::F32,
                    component: None,
                },
            )],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };

    let while_stmt = Stmt::While {
        domain: WorkDomainId(1),
        carries: vec![(
            ValId(0),
            DType::I32,
            PureExpr::Const(ReferenceScalar::I32(0)),
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Val(ValId(0))),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                dtype: DType::I32,
            },
        )],
        cond_block: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        cond: PureExpr::Binary {
            op: PureBinaryOp::Lt,
            lhs: Box::new(PureExpr::Val(ValId(0))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(4))),
            dtype: DType::Bool,
        },
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![
                (StmtId(1), inner_reduce),
                (
                    StmtId(3),
                    Stmt::Store {
                        scope: ControlScopeId(1),
                        tensor: TensorId(1),
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                        value: PureExpr::Val(ValId(10)),
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };

    let prog = LoopProgram {
        source_hash: 0x0001_0001,
        params: vec![],
        tensors: vec![
            make_tensor(0, 64, TensorRole::Input),
            make_tensor(1, 1, TensorRole::Output),
        ],
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::ControlLoop,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(2),
                kind: WorkDomainKind::AssociativeReduce,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(StmtId(0), while_stmt)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(TensorId(1)),
        use_edges: vec![],
        admit: AdmitContract::Standard,
    };

    let target = sm120_target(vec![SM120_NVFP4_MMA, tf32_mma()]);
    let art = schedule_program(&prog, &target, cuda_caps(1))
        .expect("Stmt::While with inner hot domain must schedule cleanly without flattening");
    let nodes: Vec<_> = art
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|sn| match sn {
            StepNode::Kernel(k) => Some(k.graph().nodes.iter()),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(
        nodes.len(),
        1,
        "Stmt::While must remain a single intact scheduled node, never flattened into linear stages"
    );
    match &nodes[0].kind {
        ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. } => {
            assert!(
                stmts.contains(&StmtId(0)),
                "scheduled node must retain the enclosing Stmt::While (StmtId(0))"
            );
        }
        ScheduledNodeKind::ControlOrScalar { block } => {
            assert!(
                !block.stmts.is_empty(),
                "ControlOrScalar must never emit an empty block that drops Stmt::While"
            );
        }
        other => panic!("unexpected node kind for Stmt::While: {other:?}"),
    }
}

#[test]
fn three_independent_f32_sum_carries_do_not_pick_online_softmax_merge() {
    let f32_repr = dense(DType::F32);
    let make_tensor = |id: u32, len: i64, role: TensorRole| TensorDecl {
        id: TensorId(id),
        view: PhysicalView {
            storage: StorageId(id),
            repr: f32_repr,
            decoded_dtype: DType::F32,
            extents: vec![SymExpr::Const(len)],
            strides: vec![SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            generation: 1,
            access: match role {
                TensorRole::Input => StorageAccess::DeviceRead,
                _ => StorageAccess::DeviceReadWrite,
            },
            slab: None,
        },
        role,
    };
    let zero_f32 = PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits()));

    // Three independent F32 sum carries (NOT online softmax: no max, no exp).
    let reduce_stmt = Stmt::For {
        domain: WorkDomainId(1),
        axis: AxisId(0),
        start: SymExpr::Const(0),
        end: SymExpr::Const(128),
        step: SymExpr::Const(1),
        parallel: false,
        carries: vec![
            (
                ValId(0),
                DType::F32,
                zero_f32.clone(),
                PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Val(ValId(0))),
                    rhs: Box::new(PureExpr::Val(ValId(10))),
                    dtype: DType::F32,
                },
            ),
            (
                ValId(1),
                DType::F32,
                zero_f32.clone(),
                PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Val(ValId(1))),
                    rhs: Box::new(PureExpr::Val(ValId(10))),
                    dtype: DType::F32,
                },
            ),
            (
                ValId(2),
                DType::F32,
                zero_f32,
                PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Val(ValId(2))),
                    rhs: Box::new(PureExpr::Val(ValId(10))),
                    dtype: DType::F32,
                },
            ),
        ],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![(
                StmtId(1),
                Stmt::Load {
                    scope: ControlScopeId(1),
                    dst: ValId(10),
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Axis(AxisId(0))],
                    dtype: DType::F32,
                    component: None,
                },
            )],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };

    let prog = LoopProgram {
        source_hash: 0x0001_0002,
        params: vec![],
        tensors: vec![
            make_tensor(0, 128, TensorRole::Input),
            make_tensor(1, 1, TensorRole::Output),
        ],
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::AssociativeReduce,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (StmtId(0), reduce_stmt),
                (
                    StmtId(2),
                    Stmt::Store {
                        scope: ControlScopeId(0),
                        tensor: TensorId(1),
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                        value: PureExpr::Val(ValId(0)),
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(TensorId(1)),
        use_edges: vec![],
        admit: AdmitContract::Standard,
    };

    let target = sm120_target(vec![SM120_NVFP4_MMA, tf32_mma()]);
    let art = schedule_program(&prog, &target, cuda_caps(1))
        .expect("3 independent F32 sum carries must schedule cleanly");
    let mut saw_reduce = false;
    for sn in art.step_graph().nodes() {
        if let StepNode::Kernel(k) = sn {
            for node in &k.graph().nodes {
                if let ScheduledNodeKind::PartitionedReduce { merge, .. } = &node.kind {
                    saw_reduce = true;
                    let neg_inf = PureExpr::Const(ReferenceScalar::F32(f32::NEG_INFINITY.to_bits()));
                    assert_ne!(
                        merge.empty_identity.first(),
                        Some(&neg_inf),
                        "3 independent F32 sum carries must NEVER pick online_softmax_merge (-inf identity)"
                    );
                }
            }
        }
    }
    assert!(saw_reduce, "expected a PartitionedReduce node");
}

fn lift_direct_matmul(bindings: &ElementBindings) -> LoopProgram {
    use seismic_lang::checked::{SourceFile, SourceSet};
    let src = "\
fn matmul_direct[M, N, K](a: &tensor[M, K] T, b: &tensor[N, K] U, c: &mut tensor[M, N] V):
    parallel for m in 0..M:
        parallel for n in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = fma(f32(a[m, k]), f32(b[n, k]), acc)
            c[m, n] = acc
";
    let module = check_source(SourceSet::new(vec![SourceFile {
        path: "matmul_direct.seismic".into(),
        text: src.to_string(),
    }]))
    .expect("check matmul_direct");
    let info = module.entries().first().expect("entry");
    let entry = module.entry(info.id, bindings).expect("instantiate");
    lift_entry(&entry, AdmitContract::Standard)
}

#[test]
fn incompatible_matrix_unit_operand_reselects_entire_contraction_to_streaming_vector() {
    // Mixed F16 activation + BF16 weight on SM120 with both F16 and BF16 MMAs:
    // `plan_contraction` picks one MatrixUnit MMA (F16), which cannot satisfy
    // the BF16 operand. Rather than silently substituting BF16 MMA or a non-MMA
    // recipe inside a MatrixUnit plan, the ENTIRE contraction must atomically
    // reselect to `StreamingVector` (0 SMEM, InRegister non-MMA recipes for all operands).
    let bindings = ElementBindings::new()
        .bind("T", dense(DType::F16))
        .bind("U", dense(DType::BF16))
        .bind("V", dense(DType::F32));
    let prog = lift_direct_matmul(&bindings);

    let f16_mma = MmaSpec {
        m: 16,
        n: 8,
        k: 16,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let bf16_mma = MmaSpec {
        a: MmaElem::BF16,
        b: MmaElem::BF16,
        ..f16_mma
    };
    let target = sm120_target(vec![f16_mma, bf16_mma]);

    // M = 128 > M_cross(F16), so initial plan is MatrixUnit.
    let art = schedule_program(&prog, &target, cuda_caps(128))
        .expect("mixed F16/BF16 contraction must reselect cleanly to StreamingVector");

    let mut saw_contract = false;
    for node in art.step_graph().nodes() {
        if let StepNode::Kernel(k) = node {
            assert_eq!(
                k.budget().smem_bytes,
                0,
                "reselected StreamingVector contraction must have 0 SMEM budget"
            );
            for sn in &k.graph().nodes {
                if let ScheduledNodeKind::Contract {
                    recipes,
                    use_cp_async,
                    streaming_loads,
                    smem_swizzle,
                    stages,
                    ..
                } = &sn.kind
                {
                    saw_contract = true;
                    assert!(
                        *streaming_loads,
                        "reselected contraction must use StreamingVector streaming_loads"
                    );
                    assert!(
                        !*use_cp_async,
                        "reselected contraction must not use cp.async"
                    );
                    assert_eq!(*stages, 1, "reselected contraction must be single-stage");
                    assert!(
                        smem_swizzle.is_none(),
                        "reselected contraction must not attach SMEM swizzle"
                    );
                    assert_eq!(recipes.len(), 2, "both contraction operands must have recipes");
                    for (tid, rec) in recipes {
                        assert_eq!(
                            rec.mma(),
                            None,
                            "operand {tid:?} must have non-MMA recipe after StreamingVector reselection"
                        );
                        assert_eq!(
                            rec.placement(),
                            seismic_operand::DecodePlacement::InRegister,
                            "operand {tid:?} must use InRegister placement"
                        );
                    }
                }
            }
        }
    }
    assert!(saw_contract, "expected a reselected Contract node");
}

#[test]
fn metal_nax_32x32_dense_f16_schedules_via_single_operand_recipe_authority() {
    let bindings = ElementBindings::new()
        .bind("T", dense(DType::F16))
        .bind("U", dense(DType::F16))
        .bind("V", dense(DType::F32));
    let prog = lift_direct_matmul(&bindings);

    let nax_f16 = MmaSpec {
        m: 32,
        n: 32,
        k: 32,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let mut target = apple_m5_target();
    target.supported_mmas = vec![nax_f16];
    let metal_caps = TargetCapabilities {
        backend: BackendTarget::Metal {
            gpu_family: 10,
            has_simdgroup_matrix: true,
            has_nax_int8: true,
            has_bf16: true,
        },
        batch_m: 128,
    };

    let art = schedule_program(&prog, &target, metal_caps)
        .expect("Metal NAX 32x32 dense F16 must schedule via operand::derive_recipes");
    let mut saw_nax = false;
    for node in art.step_graph().nodes() {
        if let StepNode::Kernel(k) = node {
            for sn in &k.graph().nodes {
                if let ScheduledNodeKind::Contract { recipes, .. } = &sn.kind {
                    saw_nax = true;
                    assert_eq!(recipes.len(), 2);
                    for (_, rec) in recipes {
                        assert_eq!(rec.mma(), Some(nax_f16));
                    }
                }
            }
        }
    }
    assert!(saw_nax, "expected Metal NAX 32x32 Contract node");
}

#[test]
fn outer_2d_parallel_over_seq_with_inner_parallel_gets_multi_thread_block() {
    let f32_repr = dense(DType::F32);
    let m_ext = SymExpr::Extent {
        tensor: TensorId(0),
        axis: 0,
    };
    let kv_ext = SymExpr::Extent {
        tensor: TensorId(0),
        axis: 1,
    };
    let w_ext = SymExpr::Const(128);
    let prog = LoopProgram {
        source_hash: 0x2D00_0003,
        admit: AdmitContract::Standard,
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: TensorId(0),
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![m_ext.clone(), kv_ext.clone(), w_ext.clone()],
                    strides: vec![SymExpr::Const(1024), SymExpr::Const(128), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role: TensorRole::Input,
            },
            TensorDecl {
                id: TensorId(1),
                view: PhysicalView {
                    storage: StorageId(1),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![m_ext.clone(), kv_ext.clone(), w_ext.clone()],
                    strides: vec![SymExpr::Const(1024), SymExpr::Const(128), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role: TensorRole::Output,
            },
        ],
        result: RegionValue::Tensor(TensorId(1)),
        use_edges: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(0),
                Stmt::For {
                    domain: WorkDomainId(1),
                    axis: AxisId(0),
                    start: SymExpr::Const(0),
                    end: m_ext.clone(),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![(
                            StmtId(1),
                            Stmt::For {
                                domain: WorkDomainId(2),
                                axis: AxisId(1),
                                start: SymExpr::Const(0),
                                end: kv_ext.clone(),
                                step: SymExpr::Const(1),
                                parallel: true,
                                carries: vec![],
                                body: Block {
                                    scope: ControlScopeId(2),
                                    domain: WorkDomainId(2),
                                    params: vec![],
                                    stmts: vec![(
                                        StmtId(2),
                                        Stmt::For {
                                            domain: WorkDomainId(3),
                                            axis: AxisId(2),
                                            start: SymExpr::Const(0),
                                            end: SymExpr::Const(8),
                                            step: SymExpr::Const(1),
                                            parallel: false,
                                            carries: vec![],
                                            body: Block {
                                                scope: ControlScopeId(3),
                                                domain: WorkDomainId(3),
                                                params: vec![],
                                                stmts: vec![
                                                    (
                                                        StmtId(6),
                                                        Stmt::Store {
                                                            scope: ControlScopeId(3),
                                                            tensor: TensorId(1),
                                                            indices: vec![
                                                                PureExpr::Axis(AxisId(0)),
                                                                PureExpr::Axis(AxisId(1)),
                                                                PureExpr::Const(ReferenceScalar::U32(0)),
                                                            ],
                                                            value: PureExpr::Const(ReferenceScalar::F32(0)),
                                                        },
                                                    ),
                                                    (
                                                        StmtId(3),
                                                        Stmt::For {
                                                        domain: WorkDomainId(4),
                                                        axis: AxisId(3),
                                                        start: SymExpr::Const(0),
                                                        end: w_ext.clone(),
                                                        step: SymExpr::Const(1),
                                                        parallel: true,
                                                        carries: vec![],
                                                        body: Block {
                                                            scope: ControlScopeId(4),
                                                            domain: WorkDomainId(4),
                                                            params: vec![],
                                                            stmts: vec![
                                                                (
                                                                    StmtId(4),
                                                                    Stmt::Load {
                                                                        scope: ControlScopeId(4),
                                                                        dst: ValId(0),
                                                                        tensor: TensorId(0),
                                                                        indices: vec![
                                                                            PureExpr::Axis(AxisId(0)),
                                                                            PureExpr::Axis(AxisId(1)),
                                                                            PureExpr::Axis(AxisId(3)),
                                                                        ],
                                                                        dtype: DType::F32,
                                                                        component: None,
                                                                    },
                                                                ),
                                                                (
                                                                    StmtId(5),
                                                                    Stmt::Store {
                                                                        scope: ControlScopeId(4),
                                                                        tensor: TensorId(1),
                                                                        indices: vec![
                                                                            PureExpr::Axis(AxisId(0)),
                                                                            PureExpr::Axis(AxisId(1)),
                                                                            PureExpr::Axis(AxisId(3)),
                                                                        ],
                                                                        value: PureExpr::Val(ValId(0)),
                                                                    },
                                                                ),
                                                            ],
                                                            yields: vec![],
                                                            local_scratches: Vec::new(),
                                                        },
                                                    },
                                                    ),
                                                ],
                                                yields: vec![],
                                                            local_scratches: Vec::new(),
                                            },
                                        },
                                    )],
                                    yields: vec![],
                                                            local_scratches: Vec::new(),
                                },
                            },
                        )],
                        yields: vec![],
                                                            local_scratches: Vec::new(),
                    },
                },
            )],
            yields: vec![],
                                                            local_scratches: Vec::new(),
        },
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(2),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(3),
                kind: WorkDomainKind::ControlLoop,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(4),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let target = sm120_target(vec![SM120_NVFP4_MMA, tf32_mma()]);
    let art = schedule_program(&prog, &target, cuda_caps(1))
        .expect("2D parallel outer with inner parallel loop must schedule cleanly");
    let kernels: Vec<_> = art
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert_eq!(kernels.len(), 1);
    assert_eq!(
        kernels[0].grid(),
        &DispatchGrid::Direct([kv_ext, m_ext, SymExpr::Const(1)]),
    );
    assert_eq!(
        kernels[0].block(),
        [128, 1, 1],
        "2D parallel outer with cooperative inner parallel work must launch multi-warp 128-thread CTA"
    );
}

#[test]
fn nested_2d_leaf_parallel_m1_n14336_tiles_across_ctas() {
    let f32_repr = dense(DType::F32);
    let m_ext = SymExpr::Const(1);
    let n_ext = SymExpr::Const(14336);
    let prog = LoopProgram {
        source_hash: 0x2D00_0101,
        admit: AdmitContract::Standard,
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: TensorId(0),
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![m_ext.clone(), n_ext.clone()],
                    strides: vec![n_ext.clone(), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role: TensorRole::Input,
            },
            TensorDecl {
                id: TensorId(1),
                view: PhysicalView {
                    storage: StorageId(1),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![m_ext.clone(), n_ext.clone()],
                    strides: vec![n_ext.clone(), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role: TensorRole::Output,
            },
        ],
        result: RegionValue::Tensor(TensorId(1)),
        use_edges: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(0),
                Stmt::For {
                    domain: WorkDomainId(1),
                    axis: AxisId(0),
                    start: SymExpr::Const(0),
                    end: m_ext.clone(),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![(
                            StmtId(1),
                            Stmt::For {
                                domain: WorkDomainId(2),
                                axis: AxisId(1),
                                start: SymExpr::Const(0),
                                end: n_ext.clone(),
                                step: SymExpr::Const(1),
                                parallel: true,
                                carries: vec![],
                                body: Block {
                                    scope: ControlScopeId(2),
                                    domain: WorkDomainId(2),
                                    params: vec![],
                                    stmts: vec![
                                        (
                                            StmtId(2),
                                            Stmt::Load {
                                                scope: ControlScopeId(2),
                                                dst: ValId(0),
                                                tensor: TensorId(0),
                                                indices: vec![
                                                    PureExpr::Axis(AxisId(0)),
                                                    PureExpr::Axis(AxisId(1)),
                                                ],
                                                component: None,
                                                dtype: DType::F32,
                                            },
                                        ),
                                        (
                                            StmtId(3),
                                            Stmt::Store {
                                                scope: ControlScopeId(2),
                                                tensor: TensorId(1),
                                                indices: vec![
                                                    PureExpr::Axis(AxisId(0)),
                                                    PureExpr::Axis(AxisId(1)),
                                                ],
                                                value: PureExpr::Val(ValId(0)),
                                            },
                                        ),
                                    ],
                                    yields: vec![],
                                    local_scratches: Vec::new(),
                                },
                            },
                        )],
                        yields: vec![],
                                    local_scratches: Vec::new(),
                    },
                },
            )],
            yields: vec![],
                                    local_scratches: Vec::new(),
        },
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(2),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let target = sm120_target(vec![SM120_NVFP4_MMA, tf32_mma()]);
    let art = schedule_program(&prog, &target, cuda_caps(1))
        .expect("M=1, N=14336 2D leaf parallel loop must schedule cleanly");
    let kernels: Vec<_> = art
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert_eq!(kernels.len(), 1);
    let k = kernels[0];
    assert_eq!(k.block(), [256, 1, 1]);
    assert_eq!(
        k.grid(),
        &DispatchGrid::Direct([
            SymExpr::CeilDiv(Box::new(SymExpr::Const(14336)), Box::new(SymExpr::Const(256))),
            SymExpr::Const(1),
            SymExpr::Const(1),
        ]),
        "M=1, N=14336 2D leaf parallel loop must tile N across 56 CTAs instead of Grid=(1,1,1)"
    );
    assert!(
        k.coordinate_map().bindings.iter().any(|(ax, b)| {
            *ax == AxisId(1)
                && matches!(
                    b,
                    seismic_schedule::AxisBinding::CtaTiled {
                        dim: seismic_schedule::GpuAxisDim::X,
                        tile_size: 256,
                        ..
                    }
                )
        }),
        "coordinate_map must bind col axis as CtaTiled(X, 256)"
    );
}

#[test]
fn rms_norm_m1_launches_multi_thread_cta_coop() {
    let target = sm120_target(vec![SM120_NVFP4_MMA, tf32_mma()]);
    let rms_bindings = ElementBindings::new()
        .bind("T", dense(DType::F32))
        .bind("U", dense(DType::F32))
        .bind("V", dense(DType::F32));
    let rms_std = lift_std_entry("rms_norm", &rms_bindings, AdmitContract::Standard);
    let rms_art =
        schedule_program(&rms_std, &target, cuda_caps(1)).expect("Standard rms_norm");
    let kernels: Vec<_> = rms_art
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert!(!kernels.is_empty(), "rms_norm must emit at least one kernel");
    for k in &kernels {
        assert!(
            k.block()[0] >= 128,
            "rms_norm kernel must launch multi-thread CTA (block_x >= 128), got {:?} with grid {:?}",
            k.block(),
            k.grid()
        );
    }
}

#[test]
fn outer_2d_attention_m1_kv8_g4_launches_multi_cta_multi_warp() {
    let f32_repr = dense(DType::F32);
    let m_ext = SymExpr::Const(1);
    let kv_ext = SymExpr::Const(8);
    let g_ext = SymExpr::Const(4);
    let w_ext = SymExpr::Const(128);
    let prog = LoopProgram {
        source_hash: 0x2D00_0102,
        admit: AdmitContract::Standard,
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: TensorId(0),
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![m_ext.clone(), kv_ext.clone(), w_ext.clone()],
                    strides: vec![SymExpr::Const(1024), SymExpr::Const(128), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role: TensorRole::Input,
            },
            TensorDecl {
                id: TensorId(1),
                view: PhysicalView {
                    storage: StorageId(1),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![m_ext.clone(), kv_ext.clone(), w_ext.clone()],
                    strides: vec![SymExpr::Const(1024), SymExpr::Const(128), SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role: TensorRole::Output,
            },
        ],
        result: RegionValue::Tensor(TensorId(1)),
        use_edges: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(0),
                Stmt::For {
                    domain: WorkDomainId(1),
                    axis: AxisId(0),
                    start: SymExpr::Const(0),
                    end: m_ext.clone(),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![(
                            StmtId(1),
                            Stmt::For {
                                domain: WorkDomainId(2),
                                axis: AxisId(1),
                                start: SymExpr::Const(0),
                                end: kv_ext.clone(),
                                step: SymExpr::Const(1),
                                parallel: true,
                                carries: vec![],
                                body: Block {
                                    scope: ControlScopeId(2),
                                    domain: WorkDomainId(2),
                                    params: vec![],
                                    stmts: vec![(
                                        StmtId(2),
                                        Stmt::For {
                                            domain: WorkDomainId(3),
                                            axis: AxisId(2),
                                            start: SymExpr::Const(0),
                                            end: g_ext.clone(),
                                            step: SymExpr::Const(1),
                                            parallel: false,
                                            carries: vec![],
                                            body: Block {
                                                scope: ControlScopeId(3),
                                                domain: WorkDomainId(3),
                                                params: vec![],
                                                stmts: vec![
                                                    (
                                                        StmtId(6),
                                                        Stmt::Store {
                                                            scope: ControlScopeId(3),
                                                            tensor: TensorId(1),
                                                            indices: vec![
                                                                PureExpr::Axis(AxisId(0)),
                                                                PureExpr::Axis(AxisId(1)),
                                                                PureExpr::Const(ReferenceScalar::U32(0)),
                                                            ],
                                                            value: PureExpr::Const(ReferenceScalar::F32(0)),
                                                        },
                                                    ),
                                                    (
                                                        StmtId(3),
                                                        Stmt::For {
                                                        domain: WorkDomainId(4),
                                                        axis: AxisId(3),
                                                        start: SymExpr::Const(0),
                                                        end: w_ext.clone(),
                                                        step: SymExpr::Const(1),
                                                        parallel: true,
                                                        carries: vec![],
                                                        body: Block {
                                                            scope: ControlScopeId(4),
                                                            domain: WorkDomainId(4),
                                                            params: vec![],
                                                            stmts: vec![
                                                                (
                                                                    StmtId(4),
                                                                    Stmt::Load {
                                                                        scope: ControlScopeId(4),
                                                                        dst: ValId(0),
                                                                        tensor: TensorId(0),
                                                                        indices: vec![
                                                                            PureExpr::Axis(AxisId(0)),
                                                                            PureExpr::Axis(AxisId(1)),
                                                                            PureExpr::Axis(AxisId(3)),
                                                                        ],
                                                                        component: None,
                                                                        dtype: DType::F32,
                                                                    },
                                                                ),
                                                                (
                                                                    StmtId(5),
                                                                    Stmt::Store {
                                                                        scope: ControlScopeId(4),
                                                                        tensor: TensorId(1),
                                                                        indices: vec![
                                                                            PureExpr::Axis(AxisId(0)),
                                                                            PureExpr::Axis(AxisId(1)),
                                                                            PureExpr::Axis(AxisId(3)),
                                                                        ],
                                                                        value: PureExpr::Val(ValId(0)),
                                                                    },
                                                                ),
                                                            ],
                                                            yields: vec![],
                                                            local_scratches: Vec::new(),
                                                        },
                                                    },
                                                    ),
                                                ],
                                                yields: vec![],
                                                            local_scratches: Vec::new(),
                                            },
                                        },
                                    )],
                                    yields: vec![],
                                                            local_scratches: Vec::new(),
                                },
                            },
                        )],
                        yields: vec![],
                                                            local_scratches: Vec::new(),
                    },
                },
            )],
            yields: vec![],
                                                            local_scratches: Vec::new(),
        },
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(2),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(3),
                kind: WorkDomainKind::ControlLoop,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(4),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let target = sm120_target(vec![SM120_NVFP4_MMA, tf32_mma()]);
    let art = schedule_program(&prog, &target, cuda_caps(1))
        .expect("M=1, KV=8 attention-shaped 2D parallel-over-seq must schedule cleanly");
    let kernels: Vec<_> = art
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert_eq!(kernels.len(), 1);
    let k = kernels[0];
    assert_eq!(
        k.grid(),
        &DispatchGrid::Direct([SymExpr::Const(8), SymExpr::Const(1), SymExpr::Const(1)]),
        "M=1, KV=8 must distribute KV=8 across Grid.x (NOT Grid=(1,1,1))"
    );
    assert_eq!(
        k.block(),
        [128, 1, 1],
        "M=1, KV=8, G=4, W=128 must launch multi-warp 128-thread CTA (NOT 32-thread single warp)"
    );
}
