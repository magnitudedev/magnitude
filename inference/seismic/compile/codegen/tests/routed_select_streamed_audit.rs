use std::path::PathBuf;

use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_lang::checked::SourceSet;
use seismic_lang::entry::ElementBindings;
use seismic_lang::registry::dense;
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;
use seismic_loop_ir::{lift_entry, AdmitContract};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, TargetCapabilities};
use seismic_schedule::{schedule_program, ScheduledNodeKind, StepNode, TargetContext};

fn inference_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn apple_metal_target() -> (TargetContext, TargetCapabilities) {
    let target = TargetContext {
        name: "apple-m5-pro".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 32 * 1024,
        max_smem_bytes_per_sm: 32 * 1024,
        max_regs_per_thread: 128,
        max_regs_per_sm: 32768,
        reg_alloc_granularity: 4,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![MmaSpec {
            m: 8,
            n: 8,
            k: 8,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        }],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Metal {
            gpu_family: 9,
            has_simdgroup_matrix: true,
            has_nax_int8: false,
            has_bf16: true,
        },
        batch_m: 1,
    };
    (target, caps)
}

#[test]
fn routed_select_streamed_keeps_resolve_unified_and_64bit_clean() {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap()
        .module;
    let info = module
        .entries()
        .into_iter()
        .find(|e| e.name == "routed_select_streamed")
        .expect("routed_select_streamed entry");

    let mut bindings = ElementBindings::new();
    for p in &info.element_parameters {
        bindings = bindings.bind(p.as_str(), dense(DType::F32));
    }
    let entry = module.entry(info.id, &bindings).unwrap();
    let program = lift_entry(&entry, AdmitContract::Standard);

    let (target, caps) = apple_metal_target();
    let scheduled = schedule_program(&program, &target, caps).unwrap();
    let mut ctx = LoweringContext::default().with_program(&program);
    let mut next_buf = 0usize;
    let mut next_w = 0usize;
    for p in &program.params {
        match *p {
            seismic_loop_ir::RegionParam::Scalar(vid, _) => {
                ctx.abi.param_words.entry(vid).or_insert_with(|| {
                    let w = next_w;
                    next_w += 1;
                    w
                });
            }
            seismic_loop_ir::RegionParam::Tensor(tid) => {
                ctx.abi.tensor_ordinals.entry(tid).or_insert_with(|| {
                    let b = next_buf;
                    next_buf += 1;
                    b
                });
            }
        }
    }
    if let seismic_loop_ir::RegionValue::Tensor(res_tid) = program.result {
        ctx.abi.tensor_ordinals.entry(res_tid).or_insert_with(|| {
            let b = next_buf;
            next_buf += 1;
            b
        });
    }
    let workspace_ord = next_buf;
    for decl in &program.tensors {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert(workspace_ord);
        for ax in 0..decl.view.extents.len() {
            ctx.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                let w = next_w;
                next_w += 1;
                w
            });
        }
    }
    let buffer_count = workspace_ord + 1;

    let control_kernels: Vec<_> = scheduled
        .step_graph()
        .nodes()
        .iter()
        .enumerate()
        .filter_map(|(idx, node)| match node {
            StepNode::Kernel(k)
                if k.graph()
                    .nodes
                    .iter()
                    .all(|n| matches!(n.kind, ScheduledNodeKind::ControlOrScalar { .. })) =>
            {
                Some((idx, k.clone()))
            }
            _ => None,
        })
        .collect();

    assert_eq!(
        control_kernels.len(),
        1,
        "resolve() must stay in a single ControlOrScalar launch rather than splitting across sequential loops"
    );

    let (idx, kernel) = control_kernels.into_iter().next().unwrap();
    let msl = std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(move || {
            let emitter = MslEmitter::new(
                MslVersion::Metal3_2,
                &format!("routed_select_streamed_k{idx}"),
                seismic_codegen::DirectLaunchAbi {
                    buffer_count,
                    word_count: next_w,
                },
            );
            lower_scheduled_kernel(&emitter, &kernel, &ctx).unwrap();
            emitter.finish()
        })
        .unwrap()
        .join()
        .unwrap();

    assert!(
        !msl.contains("param_u64_"),
        "resolve() kernel must not emit unbound param_u64 parameters"
    );
    assert!(
        !msl.contains("<< u32_42") && !msl.contains("0x0000000000000020ul"),
        "u64 << 32 must lower via 64-bit mul_wide/add_base join, never truncated 32-bit shift"
    );
    assert!(
        msl.contains(
            "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));"
        ),
        "resolve() must emit MSL 3.2 system-scope (AIR scope 3) seq_cst release/acquire fences"
    );
    assert!(
        msl.contains("coherent(system) device uint8_t*"),
        "resolve() must qualify host-synchronized buffers with coherent(system)"
    );
    assert!(
        msl.contains("*reinterpret_cast<volatile coherent(system) device uint*>("),
        "resolve() payload stores (e.g. routing[record, RING_SEQUENCE]) must use volatile coherent(system) device uint*"
    );
    assert!(
        msl.contains("*reinterpret_cast<const volatile coherent(system) device uint*>("),
        "resolve() host-visible loads (e.g. map/tier/policy) must use const volatile coherent(system) device uint*"
    );
}

#[test]
fn routed_land_fuses_view_indexed_repack_with_record_ports() {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap()
        .module;
    let info = module
        .entries()
        .into_iter()
        .find(|e| e.name == "routed_land")
        .expect("routed_land entry");

    let gguf_nvfp4 = seismic_lang::registry::representation("gguf_nvfp4").unwrap();
    let res_nvfp4 = seismic_lang::registry::representation("nvfp4g16@rows32").unwrap();
    let mut bindings = ElementBindings::new();
    for p in &info.element_parameters {
        let repr = match p.as_str() {
            "SG" | "SU" | "SD" => gguf_nvfp4,
            "UG" | "UU" | "UD" => res_nvfp4,
            _ => dense(DType::BF16),
        };
        bindings = bindings.bind(p.as_str(), repr);
    }
    let entry = module.entry(info.id, &bindings).unwrap();
    let program = lift_entry(&entry, AdmitContract::Standard);

    // Every Stmt::Repack in routed_land must write directly to a non-scratch destination
    // with non-empty src_batch_indices (from) and dst_batch_indices (to).
    fn check_repacks(stmts: &[(seismic_loop_ir::StmtId, seismic_loop_ir::Stmt)], program: &seismic_loop_ir::LoopProgram, count: &mut usize) {
        for (_, s) in stmts {
            match s {
                seismic_loop_ir::Stmt::Repack { src, dst, src_batch_indices, src_byte_offset, dst_batch_indices, .. } => {
                    *count += 1;
                    assert!(!src_batch_indices.is_empty(), "src_batch_indices must capture [from]");
                    assert!(
                        src_byte_offset.is_some(),
                        "src_byte_offset must capture LANDING_LEAD_* for page-aligned staging reads"
                    );
                    assert!(!dst_batch_indices.is_empty(), "dst_batch_indices must capture [to]");
                    assert_ne!(
                        program.tensors[dst.0 as usize].role,
                        seismic_loop_ir::TensorRole::Scratch,
                        "repack destination must be fused directly into gate/up/down, not a scratch tensor"
                    );
                    assert_ne!(src, dst);
                }
                seismic_loop_ir::Stmt::If { then_block, else_block, .. } => {
                    check_repacks(&then_block.stmts, program, count);
                    check_repacks(&else_block.stmts, program, count);
                }
                seismic_loop_ir::Stmt::For { body, .. } => {
                    check_repacks(&body.stmts, program, count);
                }
                seismic_loop_ir::Stmt::While { cond_block, body, .. } => {
                    check_repacks(&cond_block.stmts, program, count);
                    check_repacks(&body.stmts, program, count);
                }
                _ => {}
            }
        }
    }
    let mut repack_count = 0usize;
    check_repacks(&program.body.stmts, &program, &mut repack_count);
    assert_eq!(repack_count, 3, "expected 3 fused Repack statements (gate, up, down)");

    let (target, caps) = apple_metal_target();
    let scheduled = schedule_program(&program, &target, caps).unwrap();
    let mut ctx = LoweringContext::default().with_program(&program);
    let mut next_w = 0usize;
    for p in &program.params {
        if let seismic_loop_ir::RegionParam::Scalar(vid, _) = *p {
            ctx.abi.param_words.entry(vid).or_insert_with(|| {
                let w = next_w;
                next_w += 1;
                w
            });
        }
    }
    for (ord, decl) in program.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        for ax in 0..decl.view.extents.len() {
            ctx.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                let w = next_w;
                next_w += 1;
                w
            });
        }
    }
    // Mark staging_* (t5..t7) and gate/up/down (t8..t10) as record ports, matching metal_streaming.seismic.
    for tid in 5..=10 {
        ctx.abi.record_port_tensors.insert(seismic_loop_ir::TensorId(tid));
    }
    let buffer_count = program.tensors.len() + 1;
    for (idx, node) in scheduled.step_graph().nodes().iter().enumerate() {
        let StepNode::Kernel(kernel) = node else { continue; };
        let k = kernel.clone();
        let c = ctx.clone();
        let msl = std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(move || {
                let emitter = MslEmitter::new(
                    MslVersion::Metal3_2,
                    &format!("routed_land_k{idx}"),
                    seismic_codegen::DirectLaunchAbi {
                        buffer_count,
                        word_count: next_w,
                    },
                );
                lower_scheduled_kernel(&emitter, &k, &c).unwrap();
                emitter.finish()
            })
            .unwrap()
            .join()
            .unwrap();
        assert!(!msl.is_empty());
    }
}

#[test]
fn routed_copy_emits_packed_identity_repack_with_record_ports() {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap()
        .module;
    let info = module
        .entries()
        .into_iter()
        .find(|e| e.name == "routed_copy")
        .expect("routed_copy entry");

    let res_nvfp4 = seismic_lang::registry::representation("nvfp4g16@rows32").unwrap();
    let bindings = ElementBindings::new().bind("U", res_nvfp4);
    let entry = module.entry(info.id, &bindings).unwrap();
    let program = lift_entry(&entry, AdmitContract::Standard);

    fn count_identity_repacks(
        stmts: &[(seismic_loop_ir::StmtId, seismic_loop_ir::Stmt)],
        expected_repr: seismic_lang::ids::RepresentationId,
        count: &mut usize,
    ) {
        for (_, s) in stmts {
            match s {
                seismic_loop_ir::Stmt::Repack {
                    op,
                    src_batch_indices,
                    dst_batch_indices,
                    ..
                } => {
                    assert_eq!(*op, seismic_loop_ir::RepackOp::Identity(expected_repr));
                    assert!(!src_batch_indices.is_empty());
                    assert!(!dst_batch_indices.is_empty());
                    *count += 1;
                }
                seismic_loop_ir::Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    count_identity_repacks(&then_block.stmts, expected_repr, count);
                    count_identity_repacks(&else_block.stmts, expected_repr, count);
                }
                seismic_loop_ir::Stmt::For { body, .. } => {
                    count_identity_repacks(&body.stmts, expected_repr, count);
                }
                seismic_loop_ir::Stmt::While {
                    cond_block, body, ..
                } => {
                    count_identity_repacks(&cond_block.stmts, expected_repr, count);
                    count_identity_repacks(&body.stmts, expected_repr, count);
                }
                _ => {}
            }
        }
    }
    let mut id_count = 0usize;
    count_identity_repacks(&program.body.stmts, res_nvfp4, &mut id_count);
    assert_eq!(id_count, 1, "expected 1 RepackOp::Identity in routed_copy");

    let (target, caps) = apple_metal_target();
    let scheduled = schedule_program(&program, &target, caps).unwrap();
    let mut ctx = LoweringContext::default().with_program(&program);
    let mut next_w = 0usize;
    for p in &program.params {
        if let seismic_loop_ir::RegionParam::Scalar(vid, _) = *p {
            ctx.abi.param_words.entry(vid).or_insert_with(|| {
                let w = next_w;
                next_w += 1;
                w
            });
        }
    }
    for (ord, decl) in program.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        for ax in 0..decl.view.extents.len() {
            ctx.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                let w = next_w;
                next_w += 1;
                w
            });
        }
    }
    ctx.abi.record_port_tensors.insert(seismic_loop_ir::TensorId(0));
    ctx.abi.record_port_tensors.insert(seismic_loop_ir::TensorId(3));
    for (idx, node) in scheduled.step_graph().nodes().iter().enumerate() {
        let StepNode::Kernel(kernel) = node else { continue; };
        let k = kernel.clone();
        let c = ctx.clone();
        let msl = std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(move || {
                let emitter = MslEmitter::new(MslVersion::Metal3_2, &format!("routed_copy_k{idx}"), c.direct_launch_abi());
                lower_scheduled_kernel(&emitter, &k, &c).unwrap();
                emitter.finish()
            })
            .unwrap()
            .join()
            .unwrap();
        assert!(!msl.is_empty());
    }
}

#[test]
fn packing_bound_stays_unified_under_runtime_direct_launch_abi() {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap()
        .module;
    let info = module
        .entries()
        .into_iter()
        .find(|e| e.name == "packing_bound")
        .expect("packing_bound entry");
    let repr = seismic_lang::registry::representation("nvfp4g16@rows32").unwrap();
    let entry = module
        .entry(info.id, &ElementBindings::new().bind("W", repr))
        .unwrap();
    let program = lift_entry(&entry, AdmitContract::Standard);
    let (target, caps) = apple_metal_target();
    let scheduled = schedule_program(&program, &target, caps).unwrap();
    let kernels: Vec<_> = scheduled
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert_eq!(
        kernels.len(),
        1,
        "packing_bound must stay in a single ExactOrderedParallelOut launch so scalar If joins and For carries are not severed"
    );
    let mut ctx = LoweringContext::default().with_program(&program);
    ctx.abi.tensor_ordinals.insert(seismic_loop_ir::TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(seismic_loop_ir::TensorId(1), 1);
    ctx.abi.extent_params.insert((seismic_loop_ir::TensorId(0), 0), 3);
    ctx.abi.extent_params.insert((seismic_loop_ir::TensorId(0), 1), 4);
    ctx.abi.extent_params.insert((seismic_loop_ir::TensorId(1), 0), 7);
    let emitter = MslEmitter::new(
        MslVersion::Metal3_2,
        "packing_bound_k0",
        seismic_codegen::DirectLaunchAbi {
            buffer_count: 2,
            word_count: 9,
        },
    );
    lower_scheduled_kernel(&emitter, kernels[0], &ctx).unwrap();
    let msl = emitter.finish();
    assert!(msl.contains("kernel void packing_bound_k0"));
}

#[test]
fn attention_rel_bias_lowers_under_runtime_direct_launch_abi() {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap()
        .module;
    let info = module
        .entries()
        .into_iter()
        .find(|e| e.name == "attention_rel_bias")
        .expect("attention_rel_bias entry");
    let entry = module
        .entry(info.id, &ElementBindings::new().bind("A", dense(DType::BF16)))
        .unwrap();
    let schema = entry.schema();
    let program = lift_entry(&entry, AdmitContract::Standard);
    let (target, caps) = apple_metal_target();
    let scheduled = schedule_program(&program, &target, caps).unwrap();
    let mut ctx = LoweringContext::default().with_program(&program);
    let mut next_buf = 0usize;
    let mut next_word = schema.dimensions().len();
    let mut pcur = 0usize;
    for p in schema.parameters() {
        match &p.kind {
            seismic_lang::entry::ParameterKind::Tensor { axes, .. } => {
                if let Some(&seismic_loop_ir::RegionParam::Tensor(tid)) = program.params.get(pcur) {
                    ctx.abi.tensor_ordinals.insert(tid, next_buf);
                    next_buf += 1;
                    for ax in 0..axes.len() {
                        ctx.abi.extent_params.insert((tid, ax), next_word + ax);
                    }
                }
                pcur += 1;
                next_word += axes.len() * 2;
            }
            seismic_lang::entry::ParameterKind::Range { .. } => {
                pcur += 2;
                next_word += 2;
            }
            _ => {
                if let Some(&seismic_loop_ir::RegionParam::Scalar(vid, _)) = program.params.get(pcur) {
                    ctx.abi.param_words.insert(vid, next_word);
                }
                pcur += 1;
                next_word += 1;
            }
        }
    }
    if let seismic_loop_ir::RegionValue::Tensor(res_tid) = program.result {
        ctx.abi.tensor_ordinals.insert(res_tid, next_buf);
        for ax in 0..3 {
            ctx.abi.extent_params.insert((res_tid, ax), next_word + ax);
        }
        next_buf += 1;
        next_word += 6;
    }
    for decl in &program.tensors {
        if !ctx.abi.tensor_ordinals.contains_key(&decl.id) {
            ctx.abi.tensor_ordinals.insert(decl.id, next_buf);
        }
    }
    ctx.abi.slab_rows_words.insert(seismic_loop_ir::TensorId(11), 81);
    ctx.abi.slab_rows_words.insert(seismic_loop_ir::TensorId(12), 81);
    assert_eq!(next_word, 88);
    for (idx, node) in scheduled.step_graph().nodes().iter().enumerate() {
        let StepNode::Kernel(kernel) = node else { continue; };
        let emitter = MslEmitter::new(
            MslVersion::Metal3_2,
            &format!("attention_rel_bias_k{idx}"),
            seismic_codegen::DirectLaunchAbi {
                buffer_count: next_buf + 1,
                word_count: next_word,
            },
        );
        lower_scheduled_kernel(&emitter, kernel, &ctx).unwrap();
        assert!(!emitter.finish().is_empty());
    }
}

#[test]
fn cross_launch_ssa_external_slot_spills_and_executes_bit_exact() {
    use std::collections::HashMap;

    use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_codegen::lower::{LaunchScratchLayout, LaunchValPlacement};
    use seismic_codegen::ptx::{PtxArch, PtxEmitter};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{
        Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp, PureExpr, RegionValue,
        Stmt, StmtId, StorageAccess, StorageId, SymExpr, TensorDecl, TensorId, TensorRole, ValId,
        WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_schedule::{
        DispatchGrid, ExecutionMapping, GlobalSlot, PlanBuilder, PlanOptimality, ResourceBudget,
        ScheduledGraph, ScheduledNode, ScratchValueKey, ValueReplicationScope,
    };

    let t_in = TensorId(0);
    let t_out = TensorId(1);
    let v_loaded = ValId(0);
    let v_derived = ValId(1);
    let v_flag = ValId(2);

    // Producer launch: Load v_loaded = t_in[0]; Let v_derived = v_loaded + 17; Let v_flag = v_derived > 40
    let producer_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![
            (
                StmtId(0),
                Stmt::Load {
                    dst: v_loaded,
                    tensor: t_in,
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    dtype: DType::U32,
                    component: None,
                    scope: ControlScopeId(0),
                },
            ),
            (
                StmtId(1),
                Stmt::Let {
                    dst: v_derived,
                    dtype: DType::U32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Val(v_loaded)),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(17))),
                        dtype: DType::U32,
                    },
                },
            ),
            (
                StmtId(2),
                Stmt::Let {
                    dst: v_flag,
                    dtype: DType::Bool,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Gt,
                        lhs: Box::new(PureExpr::Val(v_derived)),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(40))),
                        dtype: DType::Bool,
                    },
                },
            ),
        ],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    // Consumer launch: t_out[0] = v_loaded + v_derived; if v_flag { t_out[1] = 1 } else { t_out[1] = 0 }
    let consumer_block = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(1),
        params: vec![],
        stmts: vec![
            (
                StmtId(3),
                Stmt::Store {
                    tensor: t_out,
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Val(v_loaded)),
                        rhs: Box::new(PureExpr::Val(v_derived)),
                        dtype: DType::U32,
                    },
                    scope: ControlScopeId(1),
                },
            ),
            (
                StmtId(4),
                Stmt::If {
                    cond: PureExpr::Val(v_flag),
                    then_block: Block {
                        scope: ControlScopeId(2),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![(
                            StmtId(5),
                            Stmt::Store {
                                tensor: t_out,
                                indices: vec![PureExpr::Const(ReferenceScalar::U32(1))],
                                value: PureExpr::Const(ReferenceScalar::U32(1)),
                                scope: ControlScopeId(2),
                            },
                        )],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                    else_block: Block {
                        scope: ControlScopeId(3),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![(
                            StmtId(6),
                            Stmt::Store {
                                tensor: t_out,
                                indices: vec![PureExpr::Const(ReferenceScalar::U32(1))],
                                value: PureExpr::Const(ReferenceScalar::U32(0)),
                                scope: ControlScopeId(3),
                            },
                        )],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                    joins: vec![],
                },
            ),
        ],
        yields: vec![],
                        local_scratches: Vec::new(),
    };

    let prog = LoopProgram {
        source_hash: 0x55a0_55a1,
        admit: AdmitContract::Standard,
        params: vec![],
        tensors: vec![
            TensorDecl {
                id: t_in,
                role: TensorRole::Input,
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: dense(DType::U32),
                    decoded_dtype: DType::U32,
                    extents: vec![SymExpr::Const(1)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
            },
            TensorDecl {
                id: t_out,
                role: TensorRole::Output,
                view: PhysicalView {
                    storage: StorageId(1),
                    repr: dense(DType::U32),
                    decoded_dtype: DType::U32,
                    extents: vec![SymExpr::Const(2)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
            },
        ],
        body: producer_block.clone(),
        result: RegionValue::Tensor(t_out),
        use_edges: vec![],
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let (target, _) = apple_metal_target();
    let budget = ResourceBudget {
        regs_per_thread: 16,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };
    let mut builder = PlanBuilder::new(&prog, target);
    for block in [producer_block, consumer_block] {
        let dom = block.domain;
        builder
            .push_kernel(
                ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: vec![dom],
                        kind: ScheduledNodeKind::ControlOrScalar { block },
                        mapping: ExecutionMapping::GpuSimt {
                            cta_axes: [0, 1, 2],
                            warp_axis: 0,
                            lane_axis: 1,
                        },
                        outputs: vec![],
                    }],
                },
                DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
                [1, 1, 1],
                budget.clone(),
            )
            .unwrap();
    }
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .unwrap();
    let kernels: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(kernels.len(), 2);
    let producer_kernel = &kernels[0];
    let consumer_kernel = &kernels[1];

    let placements: HashMap<ScratchValueKey, LaunchValPlacement> = [
        (
            ScratchValueKey::Ssa(v_loaded),
            LaunchValPlacement {
                key: ScratchValueKey::Ssa(v_loaded),
                tensor: None,
                producer_launch: 0,
                local_forwarding: None,
                shared_slot: None,
                external_slot: Some(GlobalSlot::static_slot(0, 4, 4)),
                scope: ValueReplicationScope::Invocation,
            },
        ),
        (
            ScratchValueKey::Ssa(v_derived),
            LaunchValPlacement {
                key: ScratchValueKey::Ssa(v_derived),
                tensor: None,
                producer_launch: 0,
                local_forwarding: None,
                shared_slot: None,
                external_slot: Some(GlobalSlot::static_slot(4, 4, 4)),
                scope: ValueReplicationScope::Invocation,
            },
        ),
        (
            ScratchValueKey::Ssa(v_flag),
            LaunchValPlacement {
                key: ScratchValueKey::Ssa(v_flag),
                tensor: None,
                producer_launch: 0,
                local_forwarding: None,
                shared_slot: None,
                external_slot: Some(GlobalSlot::static_slot(8, 1, 1)),
                scope: ValueReplicationScope::Invocation,
            },
        ),
    ]
    .into_iter()
    .collect();

    let make_ctx = |launch_idx: usize| {
        let layout = LaunchScratchLayout {
            launch_idx,
            staging_smem_bytes: 0,
            scratch_smem_bytes: 0,
            workspace_buffer_ordinal: Some(2),
            global_arena_base: SymExpr::Const(0),
            cta_privatization: None,
            val_placements: placements.clone(),
            tensor_to_key: HashMap::new(),
            intra_stage_slots: HashMap::new(),
            intra_stage_shared_slots: HashMap::new(),
        };
        let mut ctx = LoweringContext::default().with_launch_scratch(layout);
        ctx.abi.tensor_ordinals.insert(t_in, 0);
        ctx.abi.tensor_ordinals.insert(t_out, 1);
        ctx.abi.tensor_dtypes.insert(t_in, DType::U32);
        ctx.abi.tensor_dtypes.insert(t_out, DType::U32);
        ctx.abi.tensor_strides.insert(t_in, vec![SymExpr::Const(1)]);
        ctx.abi.tensor_strides.insert(t_out, vec![SymExpr::Const(1)]);
        ctx.index = seismic_codegen::lower::ProgramIndex::builder()
            .val_dtype(v_loaded, DType::U32)
            .val_dtype(v_derived, DType::U32)
            .val_dtype(v_flag, DType::Bool)
            .build();
        ctx
    };

    let producer_ctx = make_ctx(0);
    let consumer_ctx = make_ctx(1);

    // 1. Verify PTX emits st.global in producer and ld.global in consumer (with matching u8 width for Bool).
    let ptx_prod = PtxEmitter::new(PtxArch::Sm120, "spill_prod", producer_ctx.direct_launch_abi());
    lower_scheduled_kernel(&ptx_prod, producer_kernel, &producer_ctx).unwrap();
    let prod_src = ptx_prod.finish();
    assert!(
        prod_src.contains("st.global.u32"),
        "producer launch must spill U32 SSA vals via st.global.u32:\n{prod_src}"
    );
    assert!(
        prod_src.contains("st.global.u8"),
        "producer launch must spill Bool SSA val via st.global.u8:\n{prod_src}"
    );

    let ptx_cons = PtxEmitter::new(PtxArch::Sm120, "spill_cons", consumer_ctx.direct_launch_abi());
    lower_scheduled_kernel(&ptx_cons, consumer_kernel, &consumer_ctx).unwrap();
    let cons_src = ptx_cons.finish();
    assert!(
        cons_src.contains("ld.global.u32"),
        "consumer launch must reload U32 SSA vals via ld.global.u32:\n{cons_src}"
    );
    assert!(
        cons_src.contains("ld.global.u8"),
        "consumer launch must reload Bool SSA val via ld.global.u8:\n{cons_src}"
    );

    // 2. Verify bit-exact execution across producer -> workspace -> consumer on CPU interpreter.
    for (input_val, expected_sum, expected_flag) in [(25u32, 67u32, 1u32), (10u32, 37u32, 0u32)] {
        let cpu_prod = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "spill_prod");
        lower_scheduled_kernel(&cpu_prod, producer_kernel, &producer_ctx).unwrap();
        let cpu_cons = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "spill_cons");
        lower_scheduled_kernel(&cpu_cons, consumer_kernel, &consumer_ctx).unwrap();

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, input_val.to_le_bytes().to_vec());
        mem.set_bytes(1, vec![0u8; 8]);
        mem.set_bytes(2, vec![0u8; 16]); // workspace starts zeroed

        let params = CpuExecParams::default();
        cpu_prod.execute(&mut mem, &params).unwrap();
        cpu_cons.execute(&mut mem, &params).unwrap();

        let out = mem.bytes(1).unwrap();
        let got_sum = u32::from_le_bytes(out[0..4].try_into().unwrap());
        let got_flag = u32::from_le_bytes(out[4..8].try_into().unwrap());
        assert_eq!(got_sum, expected_sum, "input={input_val}: cross-launch sum mismatch");
        assert_eq!(got_flag, expected_flag, "input={input_val}: cross-launch bool flag mismatch");
    }
}

/// Regression test for Wave 8 P0 #1: `project_rows` (`A=bf16, W=q8g32s@mma16, Y=f32`)
/// on an `sm_86` (RTX 3090, `max_smem_bytes_per_sm = 102_400`, `max_ctas_per_sm = 16`,
/// `max_warps_per_sm = 48`) target must clamp `min_ctas_per_sm` against the final SMEM
/// cap (`smem_bytes * min_ctas_per_sm <= 102_400`) so `PlanBuilder::validate` never
/// fails with `smem 8960 B * 12 CTAs/SM exceeds SM cap 102400 B`.
#[test]
fn project_rows_q8g32s_mma16_sm86_smem_cap_clamps_ctas_per_sm() {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap()
        .module;
    let info = module
        .entries()
        .into_iter()
        .find(|e| e.name == "project_rows")
        .expect("project_rows entry");

    let q8_mma16 = seismic_lang::registry::representation("q8g32s@mma16").unwrap();
    let mut bindings = ElementBindings::new();
    for p in &info.element_parameters {
        let repr = match p.as_str() {
            "A" => dense(DType::BF16),
            "W" => q8_mma16,
            "Y" => dense(DType::F32),
            _ => dense(DType::F32),
        };
        bindings = bindings.bind(p.as_str(), repr);
    }
    let entry = module.entry(info.id, &bindings).unwrap();
    let program = lift_entry(&entry, AdmitContract::Standard);

    let sm86_target = TargetContext {
        name: "cuda-sm86-rtx3090".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 99 * 1024,
        max_smem_bytes_per_sm: 102_400,
        max_regs_per_thread: 255,
        max_regs_per_sm: 65_536,
        reg_alloc_granularity: 4,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![
            MmaSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MmaElem::BF16,
                b: MmaElem::BF16,
                acc: MmaElem::F32,
                block_scaled: false,
            },
            MmaSpec {
                m: 16,
                n: 8,
                k: 32,
                a: MmaElem::S8,
                b: MmaElem::S8,
                acc: MmaElem::S32,
                block_scaled: false,
            },
        ],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: Some([2_147_483_647, 65_535, 65_535]),
    };

    for batch_m in [1u32, 8, 64] {
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 86,
                has_bf16: true,
                has_nvfp4_mma: false,
                has_dp4a: true,
            },
            batch_m,
        };
        let mut opts = seismic_schedule::ScheduleProgramOptions::for_tests();
        opts.physics.max_warps_per_sm = 48;
        opts.physics.num_sms = 82;
        let artifact = seismic_schedule::schedule_program_with_options(
            &program,
            &sm86_target,
            caps,
            &opts,
        )
        .unwrap_or_else(|e| {
            panic!("project_rows (bf16, q8g32s@mma16, f32) batch_m={batch_m} on sm_86 failed: {e}")
        });
        for node in artifact.step_graph().nodes() {
            if let StepNode::Kernel(k) = node {
                let b = k.budget();
                assert!(
                    b.smem_bytes.saturating_mul(b.min_ctas_per_sm)
                        <= sm86_target.max_smem_bytes_per_sm,
                    "batch_m={batch_m}: smem {} * min_ctas {} > sm_86 cap {}",
                    b.smem_bytes,
                    b.min_ctas_per_sm,
                    sm86_target.max_smem_bytes_per_sm
                );
            }
        }
    }
}
