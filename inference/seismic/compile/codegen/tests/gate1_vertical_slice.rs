//! Gate 1 Integrated Vertical Slice (`seismic-lang` -> `seismic-loop-ir` ->
//! `seismic-operand` -> `seismic-schedule` -> `seismic-codegen`).
//!
//! End-to-end integration tests exercising the REAL linked `.seismic` corpus
//! through lifting, operand recipe & GF(2) layout derivation, source-bound
//! scheduling & three-lifetime binding/retirement, protocol simulation, and
//! CUDA PTX lowering — with ZERO hand-constructed IR shortcuts and ZERO
//! `Err` catch-and-fallback.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;

use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::ptx::{PtxArch, PtxEmitter};
use seismic_lang::checked::{CheckedModule, SourceSet};
use seismic_lang::entry::{ElementBindings, LogicalEntry};
use seismic_lang::interp::{Arg, Interpreter, OutcomeValue, TensorData};
use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::{dense, representation};
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;
use seismic_loop_ir::{
    eval_program, lift_entry, AdmitContract, Block, ControlScopeId, InterpArg, InterpTensor,
    InterpValue, LoopProgram, MemoryOrdering, PureExpr, RegionValue, Stmt, StmtId, SymExpr,
    SyncScope, TensorId, ValId, WorkDomainId, WorkDomainKind,
};
use seismic_operand::{
    derive_recipes, BackendTarget, BindRequirement, LinearLayoutF2, MmaElem, MmaSpec, NarrowCode,
    OperandFormat, OperandView, PackedFloat, TargetCapabilities,
};
use seismic_schedule::{
    compute_attention_partition_state, compute_tensor_traffic, estimate_kernel_resources,
    eval_partial_merge, online_softmax_merge, plan_protocol_step, serial_softmax_attention,
    simulate_step_graph, BoundTensorView, DispatchGrid, ExecutionGap, ExecutionMapping,
    InvocationId, LinearRecurrenceFactorization, PlanBuilder, PlanOptimality, ProtocolEvent,
    ProtocolNode, ProtocolPlacement, ProtocolPublisher, ResourceBudget, ResultEdge, ScheduledGraph,
    ScheduledKernel, ScheduledNode, ScheduledNodeKind, SimMemory, SlotRingLayout, StepEdgeKind,
    StepNode, TargetContext, ValueResidency,
};

// ============================================================================
// Shared Real-Corpus & Target Helpers
// ============================================================================

fn inference_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("compile/")
        .parent()
        .expect("seismic/")
        .parent()
        .expect("inference/")
        .to_path_buf()
}

fn full_production_corpus() -> &'static CheckedModule {
    static CORPUS: OnceLock<CheckedModule> = OnceLock::new();
    CORPUS.get_or_init(|| {
        let inf = inference_root();
        let roots = [
            inf.join("seismic-std/lib"),
            inf.join("engine/kernels/kernels"),
        ];
        load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
            .unwrap_or_else(|e| panic!("failed to load linked production corpus: {e}"))
            .module
    })
}

fn build_entry(module: &CheckedModule, name: &str, bindings: ElementBindings) -> LogicalEntry {
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("entry `{name}` not found in linked corpus"));
    module
        .entry(info.id, &bindings)
        .unwrap_or_else(|e| panic!("failed to instantiate entry `{name}`: {e:?}"))
}

fn flatten_interp_value<'a>(val: &'a InterpValue, out: &mut Vec<&'a InterpValue>) {
    match val {
        InterpValue::Tuple(items) => {
            for item in items {
                flatten_interp_value(item, out);
            }
        }
        other => out.push(other),
    }
}

fn assert_interp_matches_oracle(
    entry: &LogicalEntry,
    oracle_args: Vec<(Option<TensorData>, Option<ReferenceScalar>)>,
    loop_args: &[InterpArg],
    admit: AdmitContract,
) {
    let program = lift_entry(entry, admit);
    let loop_out = eval_program(&program, loop_args);

    let mut oracle = Interpreter::new(entry);
    let mut flat_args = Vec::with_capacity(oracle_args.len());
    for (tensor, scalar) in oracle_args {
        if let Some(td) = tensor {
            let tid = oracle.add_tensor(td);
            flat_args.push(Arg::Tensor(tid));
        } else if let Some(sc) = scalar {
            flat_args.push(Arg::Scalar(sc));
        }
    }
    let oracle_out = oracle
        .run(&flat_args)
        .unwrap_or_else(|e| panic!("seismic-lang oracle failed: {e:?}"));

    let mut loop_leaves = Vec::new();
    flatten_interp_value(&loop_out.result, &mut loop_leaves);
    let oracle_results: Vec<_> = oracle_out.results().collect();
    assert_eq!(loop_leaves.len(), oracle_results.len());

    for (idx, (leaf, o_res)) in loop_leaves.iter().zip(oracle_results.iter()).enumerate() {
        match (leaf, o_res.value()) {
            (InterpValue::Scalar(ls), OutcomeValue::Scalar(os)) => {
                assert_eq!(
                    ls.bits(),
                    os.bits(),
                    "scalar result leaf {idx} bit mismatch: LoopIR={ls:?}, oracle={os:?}"
                );
            }
            (InterpValue::Tensor(lt), OutcomeValue::Tensor(ot)) => {
                assert_eq!(lt.shape, ot.shape(), "tensor result leaf {idx} shape mismatch");
                for i in 0..ot.element_count() {
                    let obits = ot.read_bits(i).expect("oracle tensor read_bits");
                    let lbits = lt.data[i].bits();
                    assert_eq!(
                        lbits, obits,
                        "tensor result leaf {idx} elem {i} bit mismatch: LoopIR=0x{lbits:x}, oracle=0x{obits:x}"
                    );
                }
            }
            (l, _) => panic!("result leaf {idx} kind mismatch: LoopIR={l:?}"),
        }
    }
}

fn count_stmts(block: &Block, pred: &dyn Fn(&Stmt) -> bool) -> usize {
    let mut count = 0;
    for (_, s) in &block.stmts {
        if pred(s) {
            count += 1;
        }
        match s {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                count += count_stmts(then_block, pred);
                count += count_stmts(else_block, pred);
            }
            Stmt::For { body, .. } => {
                count += count_stmts(body, pred);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                count += count_stmts(cond_block, pred);
                count += count_stmts(body, pred);
            }
            _ => {}
        }
    }
    count
}

fn collect_stmt_ids(block: &Block, out: &mut Vec<StmtId>) {
    for (id, s) in &block.stmts {
        out.push(*id);
        match s {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_stmt_ids(then_block, out);
                collect_stmt_ids(else_block, out);
            }
            Stmt::For { body, .. } => collect_stmt_ids(body, out),
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_stmt_ids(cond_block, out);
                collect_stmt_ids(body, out);
            }
            _ => {}
        }
    }
}

fn count_expr_fma(expr: &PureExpr) -> usize {
    match expr {
        PureExpr::Fma { a, b, c, .. } => 1 + count_expr_fma(a) + count_expr_fma(b) + count_expr_fma(c),
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => count_expr_fma(arg),
        PureExpr::Binary { lhs, rhs, .. } => count_expr_fma(lhs) + count_expr_fma(rhs),
        PureExpr::Math { args, .. } => args.iter().map(count_expr_fma).sum(),
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => count_expr_fma(cond) + count_expr_fma(then_val) + count_expr_fma(else_val),
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => 0,
    }
}

fn count_block_fma(block: &Block) -> usize {
    let mut n = 0;
    for (_, s) in &block.stmts {
        match s {
            Stmt::Let { expr, .. } => n += count_expr_fma(expr),
            Stmt::DivRem { lhs, rhs, .. } => n += count_expr_fma(lhs) + count_expr_fma(rhs),
            Stmt::Load { indices, .. } => n += indices.iter().map(count_expr_fma).sum::<usize>(),
            Stmt::Store { indices, value, .. } => {
                n += indices.iter().map(count_expr_fma).sum::<usize>() + count_expr_fma(value);
            }
            Stmt::Atomic { indices, args, .. } => {
                n += indices.iter().map(count_expr_fma).sum::<usize>()
                    + args.iter().map(count_expr_fma).sum::<usize>();
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                n += count_expr_fma(cond) + count_block_fma(then_block) + count_block_fma(else_block);
                for (_, t, e) in joins {
                    if let RegionValue::Scalar(ex, _) = t {
                        n += count_expr_fma(ex);
                    }
                    if let RegionValue::Scalar(ex, _) = e {
                        n += count_expr_fma(ex);
                    }
                }
            }
            Stmt::For { carries, body, .. } => {
                for (_, _, init, next) in carries {
                    n += count_expr_fma(init) + count_expr_fma(next);
                }
                n += count_block_fma(body);
            }
            Stmt::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                n += count_block_fma(cond_block) + count_expr_fma(cond) + count_block_fma(body);
                for (_, _, init, next) in carries {
                    n += count_expr_fma(init) + count_expr_fma(next);
                }
            }
            Stmt::Check { .. } | Stmt::Return { .. } | Stmt::Repack { .. } => {}
        }
    }
    n
}

fn find_first_while_with_acquire(block: &Block) -> Option<(StmtId, Stmt)> {
    for (id, s) in &block.stmts {
        match s {
            Stmt::While {
                cond_block, body, ..
            } => {
                let has_acq = cond_block.stmts.iter().any(|(_, cs)| {
                    matches!(
                        cs,
                        Stmt::Atomic {
                            op: AtomicOp::LoadAcquireU64,
                            ordering: MemoryOrdering::Acquire,
                            scope: SyncScope::System,
                            ..
                        }
                    )
                });
                if has_acq {
                    return Some((*id, s.clone()));
                }
                if let Some(found) = find_first_while_with_acquire(body) {
                    return Some(found);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(found) = find_first_while_with_acquire(then_block)
                    .or_else(|| find_first_while_with_acquire(else_block))
                {
                    return Some(found);
                }
            }
            Stmt::For { body, .. } => {
                if let Some(found) = find_first_while_with_acquire(body) {
                    return Some(found);
                }
            }
            _ => {}
        }
    }
    None
}

fn sm120_target(mmas: Vec<MmaSpec>) -> TargetContext {
    TargetContext {
        name: "sm_120".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 96 * 1024,
        max_smem_bytes_per_sm: 128 * 1024,
        max_regs_per_thread: 255,
        max_regs_per_sm: 65536,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: mmas,
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    }
}

fn sm86_target(mmas: Vec<MmaSpec>) -> TargetContext {
    TargetContext {
        name: "sm_86".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 96 * 1024,
        max_smem_bytes_per_sm: 100 * 1024,
        max_regs_per_thread: 255,
        max_regs_per_sm: 65536,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: mmas,
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    }
}

fn fixed_wave64_vulkan_target(mmas: Vec<MmaSpec>) -> TargetContext {
    TargetContext {
        name: "vulkan-wave64-fixed".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 64 * 1024,
        max_smem_bytes_per_sm: 64 * 1024,
        max_regs_per_thread: 128,
        max_regs_per_sm: 32768,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [64, 64],
        supported_mmas: mmas,
        supports_in_dispatch_host_poll: false,
        supports_shared_u16: true,
        max_grid_dim: None,
    }
}

fn cpu_sme2_target(mmas: Vec<MmaSpec>) -> TargetContext {
    TargetContext {
        name: "cpu-arm64-sme2".to_string(),
        max_threads_per_cta: 64,
        max_ctas_per_sm: 8,
        max_smem_bytes_per_cta: 128 * 1024,
        max_smem_bytes_per_sm: 128 * 1024,
        max_regs_per_thread: 64,
        max_regs_per_sm: 4096,
        reg_alloc_granularity: 1,
        supported_subgroup_sizes: [16, 16],
        supported_mmas: mmas,
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    }
}

fn gpu_mapping() -> ExecutionMapping {
    ExecutionMapping::GpuSimt {
        cta_axes: [0, 1, 2],
        warp_axis: 0,
        lane_axis: 1,
    }
}

fn cpu_mapping() -> ExecutionMapping {
    ExecutionMapping::CpuSimd {
        worker_axis: 0,
        simd_axis: 1,
        simd_lanes: 16,
    }
}

fn first_kernel(artifact: &seismic_schedule::CompiledArtifact) -> &ScheduledKernel {
    artifact
        .step_graph()
        .nodes()
        .iter()
        .find_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .expect("CompiledArtifact must contain a ScheduledKernel")
}

/// Partition `prog.work_domains` into `(hot_domains, control_or_parallel_domains)`.
fn split_domains(prog: &LoopProgram) -> (Vec<WorkDomainId>, Vec<WorkDomainId>) {
    let mut hot = Vec::new();
    let mut non_hot = Vec::new();
    for wd in &prog.work_domains {
        if matches!(
            wd.kind,
            WorkDomainKind::Contraction | WorkDomainKind::AssociativeReduce
        ) {
            hot.push(wd.id);
        } else {
            non_hot.push(wd.id);
        }
    }
    (hot, non_hot)
}

/// Populate a synthetic [`LoweringContext`] with deterministic buffer ordinals
/// and scalar/extent parameter words for every tensor and parameter in `prog`.
fn lowering_ctx_for_program(prog: &LoopProgram) -> LoweringContext {
    let mut ctx = LoweringContext::default().with_program(prog);
    let mut next_buf = 0usize;
    let mut next_word = 0usize;
    for p in &prog.params {
        match *p {
            seismic_loop_ir::RegionParam::Tensor(tid) => {
                ctx.abi.tensor_ordinals.insert(tid, next_buf);
                next_buf += 1;
            }
            seismic_loop_ir::RegionParam::Scalar(vid, _) => {
                ctx.abi.param_words.insert(vid, next_word);
                next_word += 1;
            }
        }
    }
    for decl in &prog.tensors {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert_with(|| {
            let ord = next_buf;
            next_buf += 1;
            ord
        });
        for ax in 0..decl.view.extents.len() {
            ctx.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                let w = next_word;
                next_word += 1;
                w
            });
        }
    }
    ctx
}

// ============================================================================
// Gate 1.1: Real linked `attention.seismic` (`block_read` guarded load +
//           partitioned online softmax with an empty partition)
// ============================================================================

#[test]
fn gate1_attention_block_read_guarded_load_and_partitioned_online_softmax() {
    let corpus = full_production_corpus();
    let entry = build_entry(corpus, "block_read", ElementBindings::new());
    let prog = lift_entry(&entry, AdmitContract::Standard);

    // 1. Structural guarded-load invariant on the real lifted `block_read` IR:
    //    the bitmap load MUST remain inside `Stmt::If`, never hoisted to root.
    let root_loads = prog
        .body
        .stmts
        .iter()
        .filter(|(_, s)| matches!(s, Stmt::Load { .. }))
        .count();
    assert_eq!(
        root_loads, 0,
        "guarded bitmap load must never be hoisted to root scope"
    );
    let nested_loads = count_stmts(&prog.body, &|s| matches!(s, Stmt::Load { .. }));
    assert_eq!(nested_loads, 1, "expected 1 guarded Stmt::Load inside Stmt::If");

    // 2. Differential oracle parity on B=1, ordinal=32, block_rows=1 (OOB if unguarded!)
    //    plus in-bounds and boundary cases.
    let bitmap_vals = [0x0000_0005u32]; // bits 0 and 2 set
    for (ordinal, block_rows) in [(32, 1), (0, 1), (1, 1), (2, 1), (-1, 1), (0, 0)] {
        let td = TensorData::dense(DType::U32, vec![1], vec![bitmap_vals[0] as f64]);
        let it = InterpTensor::from_u32(vec![1], &bitmap_vals);
        assert_interp_matches_oracle(
            &entry,
            vec![
                (Some(td), None),
                (None, Some(ReferenceScalar::I32(ordinal))),
                (None, Some(ReferenceScalar::I32(block_rows))),
            ],
            &[
                InterpArg::Tensor(it),
                InterpArg::Scalar(ReferenceScalar::I32(ordinal)),
                InterpArg::Scalar(ReferenceScalar::I32(block_rows)),
            ],
            AdmitContract::Exact,
        );
    }

    // 3. Schedule `block_read`'s UNCHANGED real lifted body PURELY for its guarded-load
    //    behavior (never appending unrelated softmax onto `block_read`).
    let all_domains: Vec<WorkDomainId> = prog.work_domains.iter().map(|d| d.id).collect();
    assert!(!all_domains.is_empty());

    let block_read_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: all_domains,
            kind: ScheduledNodeKind::ControlOrScalar {
                block: prog.body.clone(),
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };

    let target = sm120_target(vec![]);
    let br_budget = estimate_kernel_resources(&block_read_graph, [128, 1, 1], 2, Some(32), &target)
        .expect("block_read schedule passes analytical resource check");
    let mut pb_br = PlanBuilder::new(&prog, target.clone());
    pb_br
        .push_kernel(
            block_read_graph,
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [128, 1, 1],
            br_budget,
        )
        .expect("block_read kernel registers cleanly");
    let br_artifact = pb_br
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("block_read CompiledArtifact finishes cleanly");

    let e_br = PtxEmitter::new(PtxArch::Sm120, "gate1_attention_block_read_guarded", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let br_ctx = lowering_ctx_for_program(&prog);
    lower_scheduled_kernel(&e_br, first_kernel(&br_artifact), &br_ctx)
        .expect("unchanged block_read ScheduledKernel lowers to SM120 PTX");
    let ptx_br = e_br.finish();

    // Verify guarded load in `block_read` sits strictly AFTER `@!%p bra L_else_` (never hoisted),
    // and that the bit-shift / bit-mask (`shr.u32`, `and.b32`) from the unchanged body are emitted.
    let if_branch = ptx_br.find("bra L_else_").expect("structured if branch in PTX");
    let load_pos = ptx_br.find("ld.global.u32").expect("guarded bitmap load in PTX");
    assert!(
        load_pos > if_branch,
        "guarded bitmap load MUST NOT be hoisted above structured if branch:\n{ptx_br}"
    );
    assert!(ptx_br.contains("shr.u32"), "missing block_read bit shift in PTX:\n{ptx_br}");
    assert!(ptx_br.contains("and.b32"), "missing block_read bit mask in PTX:\n{ptx_br}");

    // 4. Test partitioned online softmax (`PartitionedReduce` + `online_softmax_merge`)
    //    on the REAL linked `.seismic` `attention_update` entry (which actually computes
    //    online softmax!).
    let attn_bindings = ElementBindings::new().bind("A", dense(DType::F16));
    let attn_entry = build_entry(corpus, "attention_update", attn_bindings);
    let attn_prog = lift_entry(&attn_entry, AdmitContract::Standard);
    let (attn_hot, attn_non_hot) = split_domains(&attn_prog);
    assert!(
        !attn_hot.is_empty(),
        "real attention_update must lift contraction/reduction work domains"
    );
    let mut attn_stmts = Vec::new();
    collect_stmt_ids(&attn_prog.body, &mut attn_stmts);

    let lanes = 4;
    let shared_layout = LinearLayoutF2::identity(4);
    let merge_spec = online_softmax_merge(
        SymExpr::Const(4),
        ValueResidency::Shared {
            smem_offset: 0,
            layout: shared_layout,
        },
        lanes,
    );
    let mut attn_nodes = vec![ScheduledNode {
        work_domains: attn_hot,
        kind: ScheduledNodeKind::PartitionedReduce {
            stmts: attn_stmts,
            merge: merge_spec.clone(),
        },
        mapping: gpu_mapping(),
        outputs: vec![ResultEdge {
            val: merge_spec.partial_state_vals[0],
            residency: ValueResidency::Global(TensorId(1)),
            consumers: vec![],
        }],
    }];
    if !attn_non_hot.is_empty() {
        attn_nodes.push(ScheduledNode {
            work_domains: attn_non_hot,
            kind: ScheduledNodeKind::ControlOrScalar {
                block: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        });
    }
    let attn_graph = ScheduledGraph { nodes: attn_nodes };
    let attn_budget =
        estimate_kernel_resources(&attn_graph, [128, 1, 1], 2, Some(32), &target)
            .expect("attention_update schedule passes analytical resource check");
    let mut pb_attn = PlanBuilder::new(&attn_prog, target);
    pb_attn
        .push_kernel(
            attn_graph,
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [128, 1, 1],
            attn_budget,
        )
        .expect("attention_update kernel registers cleanly");
    let attn_artifact = pb_attn
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        })
        .expect("attention_update CompiledArtifact finishes cleanly");

    let e_attn = PtxEmitter::new(PtxArch::Sm120, "gate1_attention_online_softmax", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let attn_ctx = lowering_ctx_for_program(&attn_prog);
    lower_scheduled_kernel(&e_attn, first_kernel(&attn_artifact), &attn_ctx)
        .expect("attention_update ScheduledKernel lowers to SM120 PTX");
    let ptx_attn = e_attn.finish();

    // Verify partitioned online softmax merge lowered with 32-bit shared loads + max + exp2.
    assert!(
        ptx_attn.contains("ld.shared.f32"),
        "missing 32-bit shared partial load:\n{ptx_attn}"
    );
    assert!(ptx_attn.contains("max.f32"), "missing online softmax max.f32:\n{ptx_attn}");
    assert!(
        ptx_attn.contains("ex2.approx.f32"),
        "missing online softmax exp2:\n{ptx_attn}"
    );
    assert!(
        !ptx_attn.contains("ld.shared.f32 [%rd"),
        "shared address must never be 64-bit:\n{ptx_attn}"
    );

    // 4. Verify transformed partitioned online softmax merge with an empty partition
    //    matches exact serial softmax with zero NaNs.
    let empty_p0 = compute_attention_partition_state(&[], &[], lanes);
    let scores_p1 = vec![1.25f32, -0.75, 2.5];
    let vals_p1 = vec![
        vec![0.5, -1.0, 2.0, 0.25],
        vec![1.5, 0.5, -0.5, 1.0],
        vec![-0.25, 3.0, 1.25, -2.0],
    ];
    let empty_p2 = compute_attention_partition_state(&[], &[], lanes);
    let scores_p3 = vec![3.1f32, 0.0, -2.2, 2.9];
    let vals_p3 = vec![
        vec![2.0, 1.0, -1.5, 0.75],
        vec![-1.0, 0.25, 0.5, 3.0],
        vec![0.1, -0.2, 0.3, -0.4],
        vec![1.25, -2.5, 0.0, 1.5],
    ];

    // Empty + Empty yields exact identity (-inf, 0.0, 0.0...) with zero NaNs.
    let merged_empty = eval_partial_merge(&merge_spec, &[empty_p0.clone(), empty_p2.clone()])
        .expect("empty + empty merge succeeds");
    assert_eq!(merged_empty[0], f32::NEG_INFINITY);
    assert_eq!(merged_empty[1], 0.0);
    assert!(merged_empty[2..].iter().all(|&v| !v.is_nan() && v == 0.0));

    let state_p1 = compute_attention_partition_state(&scores_p1, &vals_p1, lanes);
    let state_p3 = compute_attention_partition_state(&scores_p3, &vals_p3, lanes);
    let merged = eval_partial_merge(&merge_spec, &[empty_p0, state_p1, empty_p2, state_p3])
        .expect("partitioned softmax merge with empty partitions succeeds");
    assert!(merged.iter().all(|v| !v.is_nan()), "merged state must contain zero NaNs");
    let merged_out: Vec<f32> = merged[2..].iter().map(|&wv| wv / merged[1]).collect();

    let mut all_scores = scores_p1;
    all_scores.extend(scores_p3);
    let mut all_vals = vals_p1;
    all_vals.extend(vals_p3);
    let serial_out = serial_softmax_attention(&all_scores, &all_vals, lanes);

    for (a, b) in merged_out.iter().zip(serial_out.iter()) {
        assert!(
            (a - b).abs() < 1e-6,
            "partitioned softmax mismatch vs serial: {a} vs {b}"
        );
    }
}

// ============================================================================
// Gate 1.2: Real linked `dense.seismic` (`project_rows`) — same CompiledArtifact
//           rebound at M=1 vs M=512 + changed NVFP4 proof eligibility + PTX floor
// ============================================================================

#[test]
fn gate1_dense_project_rows_nvfp4_rebind_m1_vs_m512_proof_and_ptx_floor() {
    let corpus = full_production_corpus();
    let nvfp4_repr = representation("gguf_nvfp4").expect("registered gguf_nvfp4");
    let bindings = ElementBindings::new()
        .bind("A", dense(DType::F16))
        .bind("W", nvfp4_repr)
        .bind("Y", dense(DType::F32));
    let entry = build_entry(corpus, "project_rows", bindings);
    let prog = lift_entry(&entry, AdmitContract::Standard);

    let (hot_domains, non_hot_domains) = split_domains(&prog);
    assert!(
        !hot_domains.is_empty(),
        "real project_rows must lift at least one Contraction work domain"
    );

    // Derive SM120 recipes via `seismic_operand::derive_recipes` (ZERO hand-built shortcuts),
    // matching each tensor's actual representation: `A = F16` and `W = NVFP4`.
    let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16 format");
    let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4 format");
    let sm120_caps = |batch_m: u32| TargetCapabilities {
        backend: BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        batch_m,
    };

    let f16_decode_recipe = derive_recipes(&f16_fmt, sm120_caps(1))
        .into_iter()
        .next()
        .expect("SM120 M=1 must derive an F16 activation recipe");
    let decode_recipe = derive_recipes(&nvfp4_fmt, sm120_caps(1))
        .into_iter()
        .find(|r| {
            matches!(
                r.view(),
                OperandView::NativeUnpack {
                    from: NarrowCode::E2M1,
                    to: PackedFloat::F16x2
                }
            )
        })
        .expect("SM120 M=1 must derive NativeUnpack(E2M1 -> F16x2)");
    assert!(decode_recipe.mma().is_none());

    let f16_prefill_recipe = derive_recipes(&f16_fmt, sm120_caps(512))
        .into_iter()
        .find(|r| r.view() == OperandView::DirectNative(MmaElem::F16))
        .expect("SM120 M=512 must derive DirectNative(F16) for A=F16");
    let f16_mma = f16_prefill_recipe
        .mma()
        .expect("SM120 M=512 DirectNative(F16) must carry MmaSpec");
    assert!(
        !f16_prefill_recipe
            .bind_requirements()
            .contains(&BindRequirement::NvFp4ScaleBit7Clear),
        "F16 activation recipe must never require NvFp4ScaleBit7Clear"
    );

    let prefill_recipe = derive_recipes(&nvfp4_fmt, sm120_caps(512))
        .into_iter()
        .find(|r| r.view() == OperandView::DirectNative(MmaElem::NvFp4))
        .expect("SM120 M=512 must derive DirectNative(NvFp4) for W=NVFP4");
    let nvfp4_mma = prefill_recipe
        .mma()
        .expect("SM120 M=512 DirectNative(NvFp4) must carry MmaSpec");
    assert_eq!(nvfp4_mma.k, 64);
    assert!(nvfp4_mma.block_scaled);
    assert_eq!(
        prefill_recipe.tile_layout(),
        Some(&LinearLayoutF2::cuda_mma_m16n8k64_a())
    );
    assert!(
        prefill_recipe
            .bind_requirements()
            .contains(&BindRequirement::NvFp4ScaleBit7Clear),
        "DirectNative(NvFp4) must automatically attach NvFp4ScaleBit7Clear"
    );

    let source_tid = prog.tensors[0].id;
    let weight_tid = prog.tensors[1].id;
    let out_tid = match prog.result {
        RegionValue::Tensor(t) => t,
        ref other => panic!("project_rows returns a single tensor, got {other:?}"),
    };
    let mut stmts = Vec::new();
    collect_stmt_ids(&prog.body, &mut stmts);

    let empty_ctl_block = Block {
        scope: ControlScopeId(0),
        domain: prog.body.domain,
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    // Build M=1 decode CompiledArtifact from the real lifted `project_rows` LoopProgram,
    // binding `A=F16` to its F16 recipe and `W=NVFP4` to its NVFP4 NativeUnpack recipe.
    let decode_graph = ScheduledGraph {
        nodes: vec![
            ScheduledNode {
                work_domains: non_hot_domains.clone(),
                kind: ScheduledNodeKind::ControlOrScalar {
                    block: empty_ctl_block.clone(),
                },
                mapping: gpu_mapping(),
                outputs: vec![],
            },
            ScheduledNode {
                work_domains: hot_domains.clone(),
                kind: ScheduledNodeKind::Contract {
                    stmts: stmts.clone(),
                    recipes: vec![
                        (source_tid, f16_decode_recipe),
                        (weight_tid, decode_recipe),
                    ],
                    tile_m: 1,
                    tile_n: 32,
                    tile_k: 256,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: true,
                    smem_swizzle: None,
                },
                mapping: gpu_mapping(),
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Global(out_tid),
                    consumers: vec![],
                }],
            },
        ],
    };
    let sm120_decode_target = sm120_target(vec![]);
    let decode_budget = estimate_kernel_resources(&decode_graph, [128, 1, 1], 2, Some(32), &sm120_decode_target)
        .expect("M=1 decode budget valid");
    let mut pb_decode = PlanBuilder::new(&prog, sm120_decode_target);
    pb_decode
        .push_kernel(
            decode_graph,
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [128, 1, 1],
            decode_budget,
        )
        .expect("M=1 decode kernel valid");
    let decode_artifact = pb_decode
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        })
        .expect("M=1 decode artifact finishes");

    // Build M=512 prefill CompiledArtifact from the real lifted `project_rows` LoopProgram,
    // binding `A=F16` with its F16 recipe and `W=NVFP4` with its NVFP4 MMA recipe.
    let prefill_graph = ScheduledGraph {
        nodes: vec![
            ScheduledNode {
                work_domains: non_hot_domains,
                kind: ScheduledNodeKind::ControlOrScalar {
                    block: empty_ctl_block,
                },
                mapping: gpu_mapping(),
                outputs: vec![],
            },
            ScheduledNode {
                work_domains: hot_domains,
                kind: ScheduledNodeKind::Contract {
                    stmts,
                    recipes: vec![
                        (source_tid, f16_prefill_recipe),
                        (weight_tid, prefill_recipe),
                    ],
                    tile_m: 16,
                    tile_n: 8,
                    tile_k: 64,
                    stages: 2,
                    use_cp_async: true,
                    streaming_loads: false,
                    smem_swizzle: Some(LinearLayoutF2::smem_xor_swizzle_32x4b()),
                },
                mapping: gpu_mapping(),
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Global(out_tid),
                    consumers: vec![],
                }],
            },
        ],
    };
    let sm120_prefill_target = sm120_target(vec![f16_mma, nvfp4_mma]);
    let prefill_budget =
        estimate_kernel_resources(&prefill_graph, [128, 1, 1], 2, Some(32), &sm120_prefill_target)
            .expect("M=512 prefill budget valid");
    let mut pb_prefill = PlanBuilder::new(&prog, sm120_prefill_target);
    pb_prefill
        .push_kernel(
            prefill_graph,
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [128, 1, 1],
            prefill_budget,
        )
        .expect("M=512 prefill kernel valid");
    let prefill_artifact = pb_prefill
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 4,
        })
        .expect("M=512 prefill artifact finishes");

    // Verify per-tensor bind requirements: ONLY `weight_tid` (NVFP4) requires
    // `NvFp4ScaleBit7Clear`, NEVER `source_tid` (F16)!
    assert!(
        prefill_artifact
            .bind_requirements()
            .iter()
            .any(|r| r.tensor == weight_tid
                && r.requirement == BindRequirement::NvFp4ScaleBit7Clear),
        "weight_tid (NVFP4) must carry NvFp4ScaleBit7Clear requirement"
    );
    assert!(
        !prefill_artifact
            .bind_requirements()
            .iter()
            .any(|r| r.tensor == source_tid
                && r.requirement == BindRequirement::NvFp4ScaleBit7Clear),
        "source_tid (F16) must NEVER carry NvFp4ScaleBit7Clear requirement"
    );

    // 1. Rebinding prefill artifact with Tensor A verified + Tensor B (NVFP4) dirty MUST FAIL CLOSED.
    let dirty_err = prefill_artifact
        .bind(
            InvocationId(1),
            vec![
                BoundTensorView {
                    tensor: source_tid,
                    live_extents: vec![512, 4096],
                    generation: 1,
                    verified_proofs: vec![BindRequirement::NvFp4ScaleBit7Clear],
                },
                BoundTensorView {
                    tensor: weight_tid,
                    live_extents: vec![1024, 4096],
                    generation: 1,
                    verified_proofs: vec![], // dirty: missing NvFp4ScaleBit7Clear
                },
            ],
        )
        .expect_err("Tensor A verified + Tensor B dirty MUST fail closed");
    assert!(
        dirty_err.contains("NvFp4ScaleBit7Clear"),
        "expected NvFp4ScaleBit7Clear failure, got: {dirty_err}"
    );

    // 2. Rebind the SAME prefill CompiledArtifact at M=1 vs M=512 with ONLY `weight_tid`
    //    carrying `NvFp4ScaleBit7Clear` -> succeeds at distinct InvocationIds and produces
    //    honest RetirementReceipts derived from actual traffic & timed execution.
    let build_project_rows_views = |m: u64, generation: u64| -> Vec<BoundTensorView> {
        prog.tensors
            .iter()
            .map(|t| {
                let live_extents = if t.id == source_tid {
                    vec![m, 4096]
                } else if t.id == weight_tid {
                    vec![1024, 4096]
                } else if t.view.extents.len() == 1 {
                    vec![1]
                } else if t.view.repr == prog.tensors[0].view.repr {
                    vec![m, 4096]
                } else {
                    vec![m, 1024]
                };
                let verified_proofs = if t.id == weight_tid {
                    vec![BindRequirement::NvFp4ScaleBit7Clear]
                } else {
                    vec![]
                };
                BoundTensorView {
                    tensor: t.id,
                    live_extents,
                    generation,
                    verified_proofs,
                }
            })
            .collect()
    };
    let views_m1 = build_project_rows_views(1, 10);
    let views_m512 = build_project_rows_views(512, 11);

    // Bind `decode_artifact` for M=1 and `prefill_artifact` for M=512 (never cross-attaching).
    let bound_m1 = decode_artifact
        .bind(InvocationId(101), views_m1.clone())
        .expect("M=1 decode_artifact bind succeeds");
    let bound_m512 = prefill_artifact
        .bind(InvocationId(202), views_m512.clone())
        .expect("M=512 prefill_artifact bind with weight_tid verified succeeds");
    assert_ne!(bound_m1.invocation(), bound_m512.invocation());

    let traffic_m1 = compute_tensor_traffic(&prog, &views_m1, &[]).expect("traffic M=1");
    let traffic_m512 = compute_tensor_traffic(&prog, &views_m512, &[]).expect("traffic M=512");
    let src_m1 = traffic_m1.iter().find(|t| t.tensor == source_tid).unwrap();
    let src_m512 = traffic_m512.iter().find(|t| t.tensor == source_tid).unwrap();
    let w_m1 = traffic_m1.iter().find(|t| t.tensor == weight_tid).unwrap();
    let w_m512 = traffic_m512.iter().find(|t| t.tensor == weight_tid).unwrap();
    assert_eq!(src_m512.read_bytes, 512 * src_m1.read_bytes);
    assert_eq!(w_m512.read_bytes, w_m1.read_bytes);

    // Derive independent floor bounds directly from actual physical traffic bytes + FLOPs
    // (SM120 peak HBM bandwidth = 1792 B/ns, peak NVFP4 compute = 1.6e6 FLOPs/ns).
    let sm120_bw_bytes_per_ns = 1792.0_f64;
    let sm120_peak_flops_per_ns = 1_600_000.0_f64;
    let derive_floors = |m: u64, traffic: &[seismic_schedule::TensorTraffic]| -> (f64, f64) {
        let total_bytes: u64 = traffic.iter().map(|t| t.read_bytes + t.write_bytes).sum();
        let mem_floor_ns = total_bytes as f64 / sm120_bw_bytes_per_ns;
        let flops = 2.0 * (m as f64) * 1024.0 * 4096.0;
        let compute_floor_ns = flops / sm120_peak_flops_per_ns;
        let unpadded = mem_floor_ns.max(compute_floor_ns);
        // Strengthened lower bound accounts for tile_m=16 quantization on M.
        let padded_m = m.div_ceil(16) * 16;
        let padded_flops = 2.0 * (padded_m as f64) * 1024.0 * 4096.0;
        let strengthened = unpadded.max(padded_flops / sm120_peak_flops_per_ns);
        (unpadded, strengthened)
    };
    let (unpadded_m1, strengthened_m1) = derive_floors(1, &traffic_m1);
    let (unpadded_m512, strengthened_m512) = derive_floors(512, &traffic_m512);
    assert!(unpadded_m1 > 0.0 && strengthened_m1 >= unpadded_m1);
    assert!(unpadded_m512 > unpadded_m1 && strengthened_m512 >= unpadded_m512);

    // 3. Lower BOTH M=1 decode and M=512 prefill into SM120 PTX, keeping PTX
    //    compilation/emission timing explicitly separate from GPU execution timing.
    let t_compile_m1 = Instant::now();
    let e_dec = PtxEmitter::new(PtxArch::Sm120, "gate1_dense_nvfp4_decode_m1", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let mut dec_ctx = LoweringContext {
                          abi: seismic_codegen::lower::AbiLayout {
                              m_extent: Some(1),
                              n_extent: Some(1024),
                              k_extent: Some(4096),
                              ..seismic_codegen::lower::AbiLayout::default()
                          },
                          ..Default::default()
                      };
    dec_ctx.abi.tensor_ordinals.insert(source_tid, 0);
    dec_ctx.abi.tensor_ordinals.insert(weight_tid, 1);
    dec_ctx.abi.tensor_ordinals.insert(out_tid, 2);
    dec_ctx.abi.tensor_elem_bytes.insert(source_tid, 2);
    dec_ctx.abi.tensor_elem_bytes.insert(out_tid, 4);
    dec_ctx.abi.tensor_origin_aligned_16b.insert(source_tid);
    dec_ctx.abi.tensor_origin_aligned_16b.insert(weight_tid);
    lower_scheduled_kernel(&e_dec, first_kernel(&decode_artifact), &dec_ctx)
        .expect("M=1 decode lowers to SM120 PTX");
    let ptx_dec = e_dec.finish();
    let compile_emit_m1_ns = t_compile_m1.elapsed().as_secs_f64().max(1e-9) * 1e9;
    assert!(compile_emit_m1_ns > 0.0);

    let t_compile_m512 = Instant::now();
    let e_pre = PtxEmitter::new(PtxArch::Sm120, "gate1_dense_nvfp4_prefill_m512", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let mut pre_ctx = LoweringContext {
                          abi: seismic_codegen::lower::AbiLayout {
                              m_extent: Some(512),
                              n_extent: Some(1024),
                              k_extent: Some(4096),
                              ..seismic_codegen::lower::AbiLayout::default()
                          },
                          ..Default::default()
                      };
    pre_ctx.abi.tensor_ordinals.insert(source_tid, 0);
    pre_ctx.abi.tensor_ordinals.insert(weight_tid, 1);
    pre_ctx.abi.tensor_ordinals.insert(out_tid, 2);
    pre_ctx.abi.tensor_elem_bytes.insert(source_tid, 2);
    pre_ctx.abi.tensor_elem_bytes.insert(out_tid, 4);
    pre_ctx.abi.tensor_origin_aligned_16b.insert(source_tid);
    pre_ctx.abi.tensor_origin_aligned_16b.insert(weight_tid);
    lower_scheduled_kernel(&e_pre, first_kernel(&prefill_artifact), &pre_ctx)
        .expect("M=512 prefill lowers to SM120 PTX");
    let ptx_pre = e_pre.finish();
    let compile_emit_m512_ns = t_compile_m512.elapsed().as_secs_f64().max(1e-9) * 1e9;
    assert!(compile_emit_m512_ns > 0.0);

    // No GPU execution ran in this host unit test, so `observed_wall_ns` is `None`
    // (never conflating host PTX emission latency with GPU execution wall time).
    let receipt_m1 = bound_m1.retire(
        None,
        unpadded_m1,
        strengthened_m1,
        traffic_m1,
        0,
        0,
    );
    let receipt_m512 = bound_m512.retire(
        None,
        unpadded_m512,
        strengthened_m512,
        traffic_m512,
        0,
        0,
    );
    assert_ne!(receipt_m1.invocation(), receipt_m512.invocation());
    assert_eq!(receipt_m1.execution_gap(), ExecutionGap::Unknown);
    assert_eq!(receipt_m512.execution_gap(), ExecutionGap::Unknown);

    // M=0 zero-work step with positive observed wall time MUST report ZeroWorkOverheadNs (never 1.0!).
    let bound_m0 = prefill_artifact
        .bind(
            InvocationId(303),
            vec![
                BoundTensorView {
                    tensor: source_tid,
                    live_extents: vec![0, 4096],
                    generation: 12,
                    verified_proofs: vec![],
                },
                BoundTensorView {
                    tensor: weight_tid,
                    live_extents: vec![1024, 4096],
                    generation: 12,
                    verified_proofs: vec![BindRequirement::NvFp4ScaleBit7Clear],
                },
            ],
        )
        .expect("M=0 bind succeeds");
    let synthetic_launch_overhead_ns = 1250.0;
    let receipt_m0 = bound_m0.retire(Some(synthetic_launch_overhead_ns), 0.0, 0.0, vec![], 0, 0);
    assert_eq!(
        receipt_m0.execution_gap(),
        ExecutionGap::ZeroWorkOverheadNs(synthetic_launch_overhead_ns)
    );

    assert!(
        ptx_dec.contains("createpolicy.fractional.L2::evict_first.b64"),
        "M=1 missing L2 evict_first cache policy:\n{ptx_dec}"
    );
    assert!(
        ptx_dec.contains("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32")
            && ptx_dec.contains("ld.global.v4.u32")
            && ptx_dec.contains("prmt.b32"),
        "M=1 missing aligned streaming L2::cache_hint u32 weight loads, v4.u32 activation loads, or split-half prmt.b32:\n{ptx_dec}"
    );
    assert!(
        ptx_dec.contains("cvt.rn.f16x2.e2m1x2"),
        "M=1 missing native E2M1 unpack:\n{ptx_dec}"
    );
    assert!(ptx_dec.contains("fma.rn.f16x2"), "M=1 missing fma.rn.f16x2:\n{ptx_dec}");
    assert!(!ptx_dec.contains("cp.async"), "M=1 decode must emit ZERO cp.async:\n{ptx_dec}");
    let loop_start = ptx_dec.find("L_for_head_0:").expect("K loop header");
    let loop_end = ptx_dec.find("L_for_exit_1:").expect("K loop exit label");
    assert!(
        !ptx_dec[loop_start..loop_end].contains("add.u64"),
        "M=1 K loop must have zero 64-bit pointer increments"
    );

    assert!(
        ptx_pre.contains("cp.async.cg.shared.global"),
        "M=512 missing cp.async:\n{ptx_pre}"
    );
    assert!(
        ptx_pre.contains(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
        ),
        "M=512 missing block-scaled NVFP4 MMA:\n{ptx_pre}"
    );
    assert!(
        !ptx_pre.contains("cvt.rn.f16x2.e2m1x2"),
        "M=512 DirectNative MMA must not decode-then-requantize:\n{ptx_pre}"
    );
}

// ============================================================================
// Gate 1.3: Real linked `routed.seismic` (`routed_down_sited`) wait moved
//           across `InDispatch` (CUDA) vs `SplitAtPublication` (Vulkan)
// ============================================================================

#[test]
fn gate1_routed_down_sited_in_dispatch_vs_split_at_publication_ptx_and_sim() {
    let corpus = full_production_corpus();
    let bindings = ElementBindings::new()
        .bind("A", dense(DType::F32))
        .bind("R", dense(DType::F32));
    let entry = build_entry(corpus, "routed_down_sited", bindings);
    let prog = lift_entry(&entry, AdmitContract::Standard);

    // 1. Verify real lifted `routed_down_sited` preserves exact one-shot
    //    `LoadAcquireU64` (zero heuristic `Stmt::While` synthesis).
    assert!(
        find_first_while_with_acquire(&prog.body).is_none(),
        "routed_down_sited one-shot acquire must not synthesize heuristic Stmt::While"
    );

    let (hot_domains, non_hot_domains) = split_domains(&prog);
    assert!(!non_hot_domains.is_empty());

    // Split domains across publish and consume graphs so EVERY real `WorkDomainId`
    // of `routed_down_sited` is accounted for.
    let publish_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: non_hot_domains,
            kind: ScheduledNodeKind::ControlOrScalar {
                block: Block {
                    scope: ControlScopeId(0),
                    domain: prog.body.domain,
                    params: vec![],
                    stmts: vec![],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32");
    let f32_recipe = derive_recipes(
        &f32_fmt,
        TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        },
    )
    .into_iter()
    .next()
    .expect("f32 recipe");
    let consume_graph = ScheduledGraph {
        nodes: if hot_domains.is_empty() {
            vec![ScheduledNode {
                work_domains: vec![],
                kind: ScheduledNodeKind::ControlOrScalar {
                    block: Block {
                        scope: ControlScopeId(10),
                        domain: prog.body.domain,
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                },
                mapping: gpu_mapping(),
                outputs: vec![],
            }]
        } else {
            vec![ScheduledNode {
                work_domains: hot_domains,
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![StmtId(0)],
                    recipes: vec![(prog.tensors[0].id, f32_recipe)],
                    tile_m: 1,
                    tile_n: 16,
                    tile_k: 64,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: gpu_mapping(),
                outputs: vec![],
            }]
        },
    };

    let slot_tensor = TensorId(50);
    let failure_tensor = TensorId(51);
    let status_tensor = TensorId(52);
    let on_success = Block {
        scope: ControlScopeId(20),
        domain: prog.body.domain,
        params: vec![],
        stmts: vec![(
            StmtId(900),
            Stmt::Store {
                scope: ControlScopeId(20),
                tensor: status_tensor,
                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let on_failure = Block {
        scope: ControlScopeId(21),
        domain: prog.body.domain,
        params: vec![],
        stmts: vec![(
            StmtId(901),
            Stmt::Store {
                scope: ControlScopeId(21),
                tensor: status_tensor,
                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                value: PureExpr::Const(ReferenceScalar::F32((-1.0f32).to_bits())),
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let make_proto = |generation: u64, reusable: bool| ProtocolNode {
        slot_tensor,
        stamp_expr: PureExpr::Const(ReferenceScalar::U64(generation)),
        generation,
        slot_layout: SlotRingLayout {
            flight_slots: 2,
            slot_stride_bytes: 16,
            req_offset_bytes: 0,
            ans_offset_bytes: 8,
        },
        failure_tensor: Some(failure_tensor),
        cancel_supported: true,
        slot_reusable_while_issued: reusable,
        on_success: on_success.clone(),
        on_failure: on_failure.clone(),
    };
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);

    // 2. Plan & simulate BOTH CUDA (`InDispatch`) and Vulkan (`SplitAtPublication`).
    for (target, expected_placement, sg_size) in [
        (sm120_target(vec![]), ProtocolPlacement::InDispatch, 32),
        (
            fixed_wave64_vulkan_target(vec![]),
            ProtocolPlacement::SplitAtPublication,
            64,
        ),
    ] {
        let planned = plan_protocol_step(
            &prog,
            target,
            ProtocolPublisher::Kernel {
                graph: publish_graph.clone(),
                grid: grid.clone(),
                block: [64, 1, 1],
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(sg_size),
            },
            make_proto(7, true),
            consume_graph.clone(),
            grid.clone(),
            [64, 1, 1],
            1,
            Some(sg_size),
            PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 2,
            },
        )
        .expect("plan_protocol_step succeeds on real routed_down_sited");

        assert_eq!(planned.placement, expected_placement);
        let has_split = planned
            .artifact
            .step_graph()
            .edges()
            .iter()
            .any(|e| e.kind == StepEdgeKind::SplitAtPublication);
        assert_eq!(
            has_split,
            expected_placement == ProtocolPlacement::SplitAtPublication
        );

        // On CUDA, lower the real `InDispatch` consumer kernel (carrying `in_dispatch_wait`)
        // directly into PTX and verify `ld.acquire.sys.global.u64` sits strictly inside
        // the `while` poll loop!
        if expected_placement == ProtocolPlacement::InDispatch {
            let consume_kernel =
                match &planned.artifact.step_graph().nodes()[planned.consume_node.0 as usize] {
                StepNode::Kernel(k) => k,
                other => panic!("expected InDispatch consumer kernel, got {other:?}"),
            };
            assert!(
                consume_kernel.in_dispatch_wait().is_some(),
                "InDispatch consumer kernel must carry in_dispatch_wait"
            );
            let emitter = PtxEmitter::new(PtxArch::Sm120, "gate1_routed_wait_cuda", seismic_codegen::DirectLaunchAbi::new(16, 16));
            let mut wait_ctx = LoweringContext::default().with_program(&prog);
            wait_ctx.abi.tensor_ordinals.insert(slot_tensor, 0);
            wait_ctx.abi.tensor_ordinals.insert(status_tensor, 1);
            wait_ctx.abi.tensor_ordinals.insert(failure_tensor, 2);
            wait_ctx.abi.tensor_elem_bytes.insert(slot_tensor, 8);
            wait_ctx.abi.tensor_elem_bytes.insert(status_tensor, 4);
            wait_ctx.abi.tensor_elem_bytes.insert(failure_tensor, 8);
            lower_scheduled_kernel(&emitter, consume_kernel, &wait_ctx)
                .expect("routed_down_sited CUDA InDispatch consumer kernel lowers to PTX");
            let ptx = emitter.finish();
            let w_head = ptx.find("L_while_head_0:").expect("while head label");
            let w_back = ptx.find("bra L_while_head_0;").expect("while back-edge");
            let while_body = &ptx[w_head..w_back];
            assert!(
                while_body.contains("ld.acquire.sys.global.u64"),
                "expected ld.acquire.sys.global.u64 inside while poll loop:\n{while_body}"
            );
        }

        // (a) Success path
        let bound_ok = planned.artifact.bind(InvocationId(10), vec![]).unwrap();
        let mut mem = SimMemory::default();
        mem.insert_f32(status_tensor, vec![1], vec![0.0]);
        mem.insert_u64(slot_tensor, vec![1], vec![0]);
        mem.insert_u64(failure_tensor, vec![1], vec![0]);
        let mut ok_events = HashMap::new();
        ok_events.insert(planned.wait_node, ProtocolEvent::Success { generation: 7 });
        let (trace_ok, receipt_ok) =
            simulate_step_graph(&bound_ok, &mut mem, &ok_events, vec![], Some(50.0), 40.0, 40.0)
                .expect("protocol success simulation");
        assert_eq!(trace_ok.protocol_succeeded, 1);
        assert_eq!(trace_ok.protocol_cancelled, 0);
        assert_eq!(receipt_ok.cancelled_waits(), 0);
        assert_eq!(receipt_ok.released_leases(), 1);
        assert_eq!(mem.f32_tensors[&status_tensor][0], 1.0);

        // (b) Failure / cancellation path
        let bound_cancel = planned.artifact.bind(InvocationId(11), vec![]).unwrap();
        mem.f32_tensors.get_mut(&status_tensor).unwrap()[0] = 0.0;
        let mut cancel_events = HashMap::new();
        cancel_events.insert(planned.wait_node, ProtocolEvent::Cancelled);
        let (trace_c, receipt_c) = simulate_step_graph(
            &bound_cancel,
            &mut mem,
            &cancel_events,
            vec![],
            Some(25.0),
            0.0,
            0.0,
        )
        .expect("protocol cancellation simulation");
        assert_eq!(trace_c.protocol_cancelled, 1);
        assert_eq!(receipt_c.cancelled_waits(), 1);
        assert_eq!(receipt_c.released_leases(), 1);
        assert_eq!(mem.f32_tensors[&status_tensor][0], -1.0);

        // (c) Stale generation mismatch rejected
        let bound_stale = planned.artifact.bind(InvocationId(12), vec![]).unwrap();
        let mut stale_events = HashMap::new();
        stale_events.insert(planned.wait_node, ProtocolEvent::Success { generation: 6 });
        assert!(simulate_step_graph(
            &bound_stale,
            &mut mem,
            &stale_events,
            vec![],
            Some(50.0),
            40.0,
            40.0,
        )
        .is_err());

        // (d) 2-slot ring memory-resolved execution (`flight_slots = 2`, `q = 7` -> slot 1):
        //     slot 0 withdrawn (`req = 999, ans = 0`), slot 1 answered (`req = 7, ans = 7`).
        //     BOTH CUDA `InDispatch` and Vulkan `SplitAtPublication` read `ProtocolNode::slot_layout`!
        let bound_ring = planned.artifact.bind(InvocationId(13), vec![]).unwrap();
        let mut mem_ring = SimMemory::default();
        mem_ring.insert_f32(status_tensor, vec![1], vec![0.0]);
        mem_ring.insert_u64(slot_tensor, vec![4], vec![999, 0, 7, 7]);
        mem_ring.insert_u64(failure_tensor, vec![1], vec![0]);
        let (trace_ring, receipt_ring) = simulate_step_graph(
            &bound_ring,
            &mut mem_ring,
            &HashMap::new(),
            vec![],
            Some(50.0),
            40.0,
            40.0,
        )
        .expect("2-slot ring memory-resolved simulation");
        assert_eq!(trace_ring.protocol_succeeded, 1);
        assert_eq!(trace_ring.protocol_cancelled, 0);
        assert_eq!(receipt_ring.cancelled_waits(), 0);
        assert_eq!(mem_ring.f32_tensors[&status_tensor][0], 1.0);
    }

    // 3. In-flight slot reuse (`reusable = true` succeeds; `reusable = false` fails closed)
    //    and deadlock cycle rejection (`HostWait -> HostPublish` rejected by `PlanBuilder::finish`).
    let vulkan = fixed_wave64_vulkan_target(vec![]);
    let budget_vk = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(64),
    };
    for reusable in [true, false] {
        let mut b = PlanBuilder::new(&prog, vulkan.clone());
        let p1 = b.push_host_publish(make_proto(1, reusable));
        let p2 = b.push_host_publish(make_proto(2, reusable));
        let w1 = b.push_host_wait(make_proto(1, reusable));
        let w2 = b.push_host_wait(make_proto(2, reusable));
        let k1 = b
            .push_kernel(publish_graph.clone(), grid.clone(), [64, 1, 1], budget_vk)
            .unwrap();
        let k2 = b
            .push_kernel(consume_graph.clone(), grid.clone(), [64, 1, 1], budget_vk)
            .unwrap();
        b.push_edge(p1, p2, StepEdgeKind::Data);
        b.push_edge(p2, w1, StepEdgeKind::SplitAtPublication);
        b.push_edge(w1, w2, StepEdgeKind::Data);
        b.push_edge(w2, k1, StepEdgeKind::Data);
        b.push_edge(k1, k2, StepEdgeKind::Data);

        let art = b
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 2,
            })
            .unwrap();
        let bound = art.bind(InvocationId(99), vec![]).unwrap();
        let mut mem = SimMemory::default();
        mem.insert_f32(status_tensor, vec![1], vec![0.0]);
        mem.insert_u64(slot_tensor, vec![1], vec![0]);
        mem.insert_u64(failure_tensor, vec![1], vec![0]);
        let mut events = HashMap::new();
        events.insert(w1, ProtocolEvent::Success { generation: 1 });
        events.insert(w2, ProtocolEvent::Success { generation: 2 });

        let res = simulate_step_graph(&bound, &mut mem, &events, vec![], Some(10.0), 10.0, 10.0);
        if reusable {
            let (trace, receipt) = res.expect("in-flight slot reuse allowed");
            assert_eq!(trace.slot_reuses_while_issued, 1);
            assert_eq!(trace.protocol_succeeded, 2);
            assert_eq!(receipt.released_leases(), 2);
        } else {
            assert!(res.is_err(), "reusing occupied slot must fail when disallowed");
        }
    }

    // Deadlock cycle rejection: HostWait -> HostPublish creates cycle with auto PublishToWait edge.
    let mut cycle_b = PlanBuilder::new(&prog, vulkan);
    let p = cycle_b.push_host_publish(make_proto(1, true));
    let w = cycle_b.push_host_wait(make_proto(1, true));
    let _k1 = cycle_b
        .push_kernel(publish_graph, grid.clone(), [64, 1, 1], budget_vk)
        .unwrap();
    let _k2 = cycle_b
        .push_kernel(consume_graph, grid, [64, 1, 1], budget_vk)
        .unwrap();
    cycle_b.push_edge(w, p, StepEdgeKind::Data);
    let cycle_err = cycle_b
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect_err("deadlock cycle HostWait -> HostPublish MUST be rejected");
    assert!(
        cycle_err.contains("cycle") || cycle_err.contains("deadlock"),
        "expected cycle/deadlock error, got: {cycle_err}"
    );
}

// ============================================================================
// Gate 1.4: Real linked `streams.seismic` (`stream_mix_down` dual rounded /
//           unrounded uses) & `Exact` vs `Standard` contrast
// ============================================================================

#[test]
fn gate1_streams_dual_use_edges_and_exact_vs_standard_contract() {
    let corpus = full_production_corpus();
    let bindings = ElementBindings::new()
        .bind("A", dense(DType::F16))
        .bind("NW", dense(DType::F32))
        .bind("DW", dense(DType::F32))
        .bind("IW", dense(DType::F32));
    let entry = build_entry(corpus, "stream_mix_down", bindings);

    let prog_exact = lift_entry(&entry, AdmitContract::Exact);
    let prog_std = lift_entry(&entry, AdmitContract::Standard);

    // 1. Verify `RegionValue::Tuple` of 3 distinct tensors (low, inject, inverse)
    //    and `UseEdge` distinguishing rounded (F16) vs unrounded (None) uses.
    let RegionValue::Tuple(ref items) = prog_std.result else {
        panic!("stream_mix_down must return RegionValue::Tuple");
    };
    assert_eq!(items.len(), 3, "stream_mix_down returns 3 tensors");
    let tids: Vec<TensorId> = items
        .iter()
        .map(|r| match r {
            RegionValue::Tensor(t) => *t,
            other => panic!("expected Tensor in stream_mix_down tuple, got {other:?}"),
        })
        .collect();
    assert_ne!(tids[0], tids[1]);
    assert_ne!(tids[1], tids[2]);
    assert_ne!(tids[0], tids[2]);

    assert!(
        prog_std
            .use_edges
            .iter()
            .any(|e| e.rounded_repr == Some(dense(DType::F16))),
        "stream_mix_down must carry rounded_repr=Some(F16) UseEdge"
    );
    assert!(
        prog_std.use_edges.iter().any(|e| e.rounded_repr.is_none()),
        "stream_mix_down must carry rounded_repr=None UseEdge"
    );

    let (hot_domains, non_hot_domains) = split_domains(&prog_std);
    assert!(
        !hot_domains.is_empty(),
        "stream_mix_down must lift hot Contraction/AssociativeReduce domains"
    );

    let target = sm120_target(vec![]);
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);
    let empty_block = Block {
        scope: ControlScopeId(0),
        domain: prog_std.body.domain,
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    // 2. `Exact` plan: forbids `Contract` and `ChunkedWy`, admits `ExactOrderedParallelOut`.
    let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32");
    let exact_recipe = derive_recipes(
        &f32_fmt,
        TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        },
    )
    .into_iter()
    .next()
    .expect("exact recipe");

    let mut pb_exact = PlanBuilder::new(&prog_exact, target.clone());
    assert!(
        pb_exact
            .push_kernel(
                ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: hot_domains.clone(),
                        kind: ScheduledNodeKind::Contract {
                            stmts: vec![StmtId(0)],
                            recipes: vec![(TensorId(0), exact_recipe)],
                            tile_m: 1,
                            tile_n: 16,
                            tile_k: 64,
                            stages: 1,
                            use_cp_async: false,
                            streaming_loads: false,
                            smem_swizzle: None,
                        },
                        mapping: gpu_mapping(),
                        outputs: vec![],
                    }],
                },
                grid.clone(),
                [64, 1, 1],
                budget,
            )
            .is_err(),
        "Exact plan MUST forbid Contract"
    );
    assert!(
        pb_exact
            .push_kernel(
                ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: hot_domains.clone(),
                        kind: ScheduledNodeKind::ChunkedWy {
                            stmts: vec![StmtId(0)],
                            chunk_size: 32,
                            factorization: LinearRecurrenceFactorization::Diagonal {
                                alpha: PureExpr::Const(ReferenceScalar::F32(0.9f32.to_bits())),
                                b: PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                            },
                        },
                        mapping: gpu_mapping(),
                        outputs: vec![],
                    }],
                },
                grid.clone(),
                [64, 1, 1],
                budget,
            )
            .is_err(),
        "Exact plan MUST forbid ChunkedWy"
    );

    // Exact admits `ExactOrderedParallelOut` for hot domains + `ControlOrScalar` for control.
    let mut exact_stmts = Vec::new();
    collect_stmt_ids(&prog_exact.body, &mut exact_stmts);
    pb_exact
        .push_kernel(
            ScheduledGraph {
                nodes: vec![
                    ScheduledNode {
                        work_domains: non_hot_domains.clone(),
                        kind: ScheduledNodeKind::ControlOrScalar {
                            block: empty_block.clone(),
                        },
                        mapping: gpu_mapping(),
                        outputs: vec![],
                    },
                    ScheduledNode {
                        work_domains: hot_domains.clone(),
                        kind: ScheduledNodeKind::ExactOrderedParallelOut {
                            stmts: exact_stmts,
                            parallel_output_axes: vec![0, 1],
                        },
                        mapping: gpu_mapping(),
                        outputs: vec![ResultEdge {
                            val: ValId(0),
                            residency: ValueResidency::Global(tids[0]),
                            consumers: vec![],
                        }],
                    },
                ],
            },
            grid.clone(),
            [64, 1, 1],
            budget,
        )
        .expect("Exact plan MUST admit ExactOrderedParallelOut");
    let exact_artifact = pb_exact
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("Exact artifact finishes cleanly");
    assert_eq!(exact_artifact.admit(), AdmitContract::Exact);

    // Verify ExactOrderedParallelOut lowers the real lifted statements of `stream_mix_down`,
    // preserving explicit `PureExpr::Fma` 1-to-1 while never fusing separate `mul + add`,
    // and indexing outputs via parallel output axes (`ctaid.x` / `tid.x`).
    let e_exact = PtxEmitter::new(PtxArch::Sm120, "gate1_streams_exact_ordered", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let mut exact_ctx = lowering_ctx_for_program(&prog_exact);
    exact_ctx.abi.k_extent = Some(64);
    lower_scheduled_kernel(&e_exact, first_kernel(&exact_artifact), &exact_ctx)
        .expect("ExactOrderedParallelOut lowers to PTX");
    let ptx_exact = e_exact.finish();
    let expected_fmas = count_block_fma(&prog_exact.body);
    let expected_f32_divs = count_stmts(&prog_exact.body, &|s| {
        matches!(s, Stmt::DivRem { dtype: DType::F32, is_rem: false, .. })
    });
    let emitted_fmas = ptx_exact.matches("fma.rn.f32").count();
    assert_eq!(
        emitted_fmas,
        expected_fmas + expected_f32_divs,
        "Exact mode must emit fma.rn.f32 1-to-1 with explicit PureExpr::Fma ({expected_fmas}) + F32 DivRem Newton-Raphson ({expected_f32_divs}), got {emitted_fmas}"
    );
    assert!(ptx_exact.contains("mul.rn.f32"), "Exact missing separate mul.rn.f32:\n{ptx_exact}");
    assert!(ptx_exact.contains("add.rn.f32"), "Exact missing separate add.rn.f32:\n{ptx_exact}");
    assert!(ptx_exact.contains("%ctaid.x"), "Exact missing parallel output axis ctaid.x:\n{ptx_exact}");
    assert!(ptx_exact.contains("%tid.x"), "Exact missing parallel output axis tid.x:\n{ptx_exact}");

    // 3. `Standard` plan: MUST forbid hiding hot Contraction/AssociativeReduce in ControlOrScalar.
    let mut pb_std = PlanBuilder::new(&prog_std, target);
    let err = pb_std
        .push_kernel(
            ScheduledGraph {
                nodes: vec![
                    ScheduledNode {
                        work_domains: non_hot_domains,
                        kind: ScheduledNodeKind::ControlOrScalar {
                            block: empty_block.clone(),
                        },
                        mapping: gpu_mapping(),
                        outputs: vec![],
                    },
                    ScheduledNode {
                        work_domains: hot_domains,
                        kind: ScheduledNodeKind::ControlOrScalar { block: empty_block },
                        mapping: gpu_mapping(),
                        outputs: vec![],
                    },
                ],
            },
            grid,
            [64, 1, 1],
            budget,
        )
        .expect_err("Standard plan MUST forbid hiding hot contraction inside ControlOrScalar");
    assert!(
        err.contains("ControlOrScalar") && err.contains("Standard"),
        "unexpected error: {err}"
    );
}

// ============================================================================
// Gate 1.5: Contrasting target capabilities on the EXACT SAME `LoopProgram`
//           (`sm_120` vs `sm_86` vs fixed-64 Vulkan vs CPU SME2)
// ============================================================================

#[test]
fn gate1_contrasting_target_capabilities_sm120_sm86_vulkan_wave64_cpu_sme2() {
    let corpus = full_production_corpus();
    let nvfp4_repr = representation("gguf_nvfp4").expect("gguf_nvfp4");
    let bindings = ElementBindings::new()
        .bind("A", dense(DType::F16))
        .bind("W", nvfp4_repr)
        .bind("Y", dense(DType::F32));
    let entry = build_entry(corpus, "project_rows", bindings);
    let prog = lift_entry(&entry, AdmitContract::Standard);

    let (hot_domains, non_hot_domains) = split_domains(&prog);
    assert!(!hot_domains.is_empty());
    let source_tid = prog.tensors[0].id;
    let weight_tid = prog.tensors[1].id;
    let out_tid = match prog.result {
        RegionValue::Tensor(t) => t,
        ref other => panic!("expected Tensor return, got {other:?}"),
    };
    let empty_block = Block {
        scope: ControlScopeId(0),
        domain: prog.body.domain,
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);

    let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");
    let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16");

    // 1. SM120 binds matching recipes (`A=F16` -> DirectNative(F16), `W=NVFP4` -> DirectNative(NvFp4))
    //    and lowers cleanly to SM120 block-scaled NVFP4 MMA.
    let sm120_caps = TargetCapabilities {
        backend: BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        batch_m: 512,
    };
    let sm120_f16_recipe = derive_recipes(&f16_fmt, sm120_caps)
        .into_iter()
        .find(|r| r.view() == OperandView::DirectNative(MmaElem::F16))
        .expect("SM120 derives DirectNative(F16) for A=F16");
    let f16_mma = sm120_f16_recipe.mma().expect("SM120 F16 MmaSpec");
    let sm120_recipe = derive_recipes(&nvfp4_fmt, sm120_caps)
        .into_iter()
        .find(|r| r.view() == OperandView::DirectNative(MmaElem::NvFp4))
        .expect("SM120 derives DirectNative(NvFp4) for W=NVFP4");
    let nvfp4_mma = sm120_recipe.mma().expect("SM120 NVFP4 MmaSpec");

    let sm120_graph = ScheduledGraph {
        nodes: vec![
            ScheduledNode {
                work_domains: non_hot_domains.clone(),
                kind: ScheduledNodeKind::ControlOrScalar {
                    block: empty_block.clone(),
                },
                mapping: gpu_mapping(),
                outputs: vec![],
            },
            ScheduledNode {
                work_domains: hot_domains.clone(),
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![StmtId(0)],
                    recipes: vec![
                        (source_tid, sm120_f16_recipe),
                        (weight_tid, sm120_recipe),
                    ],
                    tile_m: 16,
                    tile_n: 8,
                    tile_k: 64,
                    stages: 2,
                    use_cp_async: true,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: gpu_mapping(),
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Global(out_tid),
                    consumers: vec![],
                }],
            },
        ],
    };
    let t_sm120 = sm120_target(vec![f16_mma, nvfp4_mma]);
    let b_sm120 = estimate_kernel_resources(&sm120_graph, [128, 1, 1], 2, Some(32), &t_sm120)
        .expect("SM120 resource check passes");
    let mut pb_120 = PlanBuilder::new(&prog, t_sm120);
    pb_120
        .push_kernel(sm120_graph.clone(), grid.clone(), [128, 1, 1], b_sm120)
        .expect("SM120 accepts NVFP4 MMA");
    let art_120 = pb_120
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        })
        .expect("SM120 artifact finishes");

    let e_120 = PtxEmitter::new(PtxArch::Sm120, "gate1_cap_sm120", seismic_codegen::DirectLaunchAbi::new(16, 16));
    let cap_ctx = lowering_ctx_for_program(&prog);
    lower_scheduled_kernel(&e_120, first_kernel(&art_120), &cap_ctx)
        .expect("SM120 lowers NVFP4 MMA");
    assert!(e_120.finish().contains("kind::mxf4nvf4.block_scale"));

    // 2. SM86 FAILS CLOSED on NVFP4 MMA at recipe derivation, scheduling, AND PTX lowering.
    let sm86_recipes = derive_recipes(
        &nvfp4_fmt,
        TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 86,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 512,
        },
    );
    assert!(
        sm86_recipes.iter().all(|r| r.mma().is_none()),
        "SM86 must not derive NVFP4 MMA"
    );
    let t_sm86 = sm86_target(vec![]);
    let mut pb_86 = PlanBuilder::new(&prog, t_sm86);
    assert!(
        pb_86
            .push_kernel(sm120_graph, grid.clone(), [128, 1, 1], b_sm120)
            .is_err(),
        "SM86 PlanBuilder MUST fail closed on NVFP4 MMA"
    );
    let e_86 = PtxEmitter::new(PtxArch::Sm86, "gate1_cap_sm86_fail", cap_ctx.direct_launch_abi());
    assert!(
        lower_scheduled_kernel(&e_86, first_kernel(&art_120), &cap_ctx).is_err(),
        "SM86 PtxEmitter MUST fail closed on NVFP4 MMA"
    );

    // 3. Fixed-64 Vulkan rejects Wave32 and accepts Wave64 CoopMat on the SAME LoopProgram.
    let vk_wave64_recipe = derive_recipes(
        &f16_fmt,
        TargetCapabilities {
            backend: BackendTarget::Vulkan {
                subgroup_size: 64,
                has_coop_mat: true,
                has_int8_coop_mat: true,
                has_int_dot: true,
                has_bf16: true,
            },
            batch_m: 512,
        },
    )
    .into_iter()
    .find(|r| r.mma().is_some())
    .expect("Vulkan Wave64 derives CoopMat F16 recipe");
    let vk_mma = vk_wave64_recipe.mma().unwrap();
    assert_eq!(
        vk_wave64_recipe.tile_layout(),
        Some(&LinearLayoutF2::vulkan_coopmat_16x16_wave64())
    );
    assert!(vk_wave64_recipe
        .bind_requirements()
        .contains(&BindRequirement::VulkanCoopMatScope { subgroup_size: 64 }));

    let vk_graph = ScheduledGraph {
        nodes: vec![
            ScheduledNode {
                work_domains: non_hot_domains.clone(),
                kind: ScheduledNodeKind::ControlOrScalar {
                    block: empty_block.clone(),
                },
                mapping: gpu_mapping(),
                outputs: vec![],
            },
            ScheduledNode {
                work_domains: hot_domains.clone(),
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![StmtId(0)],
                    recipes: vec![(source_tid, vk_wave64_recipe)],
                    tile_m: 16,
                    tile_n: 16,
                    tile_k: 16,
                    stages: 2,
                    use_cp_async: false,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: gpu_mapping(),
                outputs: vec![],
            },
        ],
    };
    let t_vk64 = fixed_wave64_vulkan_target(vec![vk_mma]);
    assert!(
        estimate_kernel_resources(&vk_graph, [128, 1, 1], 1, Some(32), &t_vk64).is_err(),
        "fixed-64 Vulkan MUST reject Wave32 in resource estimator"
    );
    let mut pb_vk_bad = PlanBuilder::new(&prog, t_vk64.clone());
    assert!(
        pb_vk_bad
            .push_kernel(
                vk_graph.clone(),
                grid.clone(),
                [128, 1, 1],
                ResourceBudget {
                    regs_per_thread: 32,
                    smem_bytes: 0,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: Some(32),
                },
            )
            .is_err(),
        "fixed-64 Vulkan PlanBuilder MUST reject Wave32"
    );
    let b_vk64 = estimate_kernel_resources(&vk_graph, [128, 1, 1], 1, Some(64), &t_vk64)
        .expect("fixed-64 Vulkan accepts Wave64");
    let mut pb_vk_ok = PlanBuilder::new(&prog, t_vk64);
    pb_vk_ok
        .push_kernel(vk_graph, grid.clone(), [128, 1, 1], b_vk64)
        .expect("fixed-64 Vulkan accepts Wave64 kernel");
    let _art_vk = pb_vk_ok
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        })
        .expect("fixed-64 Vulkan artifact finishes");

    // 4. CPU SME2 attaches `CpuSme2StreamingActive` and enforces it at bind time on the SAME LoopProgram.
    let sme2_recipe = derive_recipes(
        &f16_fmt,
        TargetCapabilities {
            backend: BackendTarget::Cpu {
                has_sme2: true,
                has_neon_sdot: true,
                has_avx512_vnni: false,
            },
            batch_m: 64,
        },
    )
    .into_iter()
    .next()
    .expect("CPU SME2 derives recipe");
    assert!(
        sme2_recipe
            .bind_requirements()
            .contains(&BindRequirement::CpuSme2StreamingActive),
        "CPU SME2 recipe MUST attach CpuSme2StreamingActive"
    );
    let sme2_mma = sme2_recipe.mma().expect("CPU SME2 outer-product MmaSpec");
    let t_cpu = cpu_sme2_target(vec![sme2_mma]);
    let cpu_graph = ScheduledGraph {
        nodes: vec![
            ScheduledNode {
                work_domains: non_hot_domains,
                kind: ScheduledNodeKind::ControlOrScalar { block: empty_block },
                mapping: cpu_mapping(),
                outputs: vec![],
            },
            ScheduledNode {
                work_domains: hot_domains,
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![StmtId(0)],
                    recipes: vec![(source_tid, sme2_recipe)],
                    tile_m: 16,
                    tile_n: 16,
                    tile_k: 1,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: cpu_mapping(),
                outputs: vec![],
            },
        ],
    };
    let b_cpu = estimate_kernel_resources(&cpu_graph, [16, 1, 1], 1, Some(16), &t_cpu)
        .expect("CPU SME2 budget valid");
    let mut pb_cpu = PlanBuilder::new(&prog, t_cpu);
    pb_cpu
        .push_kernel(cpu_graph, grid, [16, 1, 1], b_cpu)
        .expect("CPU SME2 kernel valid");
    let art_cpu = pb_cpu
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("CPU SME2 artifact finishes");
    assert!(
        art_cpu
            .bind_requirements()
            .iter()
            .any(|r| r.tensor == source_tid
                && r.requirement == BindRequirement::CpuSme2StreamingActive),
        "CPU SME2 CompiledArtifact must carry CpuSme2StreamingActive bind requirement"
    );

    // Binding without CpuSme2StreamingActive fails closed; binding with it succeeds.
    assert!(art_cpu
        .bind(
            InvocationId(500),
            vec![BoundTensorView {
                tensor: source_tid,
                live_extents: vec![64, 4096],
                generation: 1,
                verified_proofs: vec![],
            }],
        )
        .is_err());
    let bound_cpu = art_cpu
        .bind(
            InvocationId(501),
            vec![BoundTensorView {
                tensor: source_tid,
                live_extents: vec![64, 4096],
                generation: 1,
                verified_proofs: vec![BindRequirement::CpuSme2StreamingActive],
            }],
        )
        .expect("CPU SME2 bind succeeds when CpuSme2StreamingActive is verified");
    assert_eq!(bound_cpu.invocation(), InvocationId(501));
}

#[test]
fn gate1_protocol_runtime_stamp_and_failure_tensor_device_vs_split_parity() {
    // End-to-end executable parity between lowered device `InDispatch` (`lower.rs`
    // executed via `CpuSimdEmitter` AND audited as SM120 PTX) and `SplitAtPublication`
    // (`simulator.rs`) on Astra's exact Hold 1 counterexamples:
    // 1. `generation = 1`, runtime `stamp_expr = Val(q) = 2`, `FLIGHT = 2`,
    //    `slot0 = (req=2, ans=2)`, `slot1 = (req=999, ans=0)` withdrawn -> BOTH succeed on `slot0`.
    // 2. Failure with empty `on_failure` and `failure_tensor = Some(fail_tid)`:
    //    `slot0 = (req=2, ans=2 | (1<<63))`, `slot1 = withdrawn` -> BOTH write `2 | (1<<63)`
    //    to `failure_tensor[0]` and skip downstream consumer (`out == 0.0`).
    use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_loop_ir::{
        AdmitContract, LoopProgram, RegionValue, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_schedule::SimValue;

    let slot_tensor = TensorId(0);
    let out_tensor = TensorId(1);
    let fail_tensor = TensorId(2);
    let stamp_val = ValId(77);

    let empty_block = |domain: WorkDomainId| Block {
        scope: ControlScopeId(0),
        domain,
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let prog = LoopProgram {
        source_hash: 0x37A1,
        params: vec![],
        tensors: vec![],
        body: empty_block(WorkDomainId(0)),
        result: RegionValue::Tensor(out_tensor),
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
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let publish_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: empty_block(WorkDomainId(0)),
            },
            mapping: gpu_mapping(),
            outputs: vec![],
        }],
    };
    let consume_graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(1)],
            kind: ScheduledNodeKind::ControlOrScalar {
                block: Block {
                    scope: ControlScopeId(20),
                    domain: WorkDomainId(1),
                    params: vec![],
                    stmts: vec![(
                        StmtId(20),
                        Stmt::Store {
                            scope: ControlScopeId(20),
                            tensor: out_tensor,
                            indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                            value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                        },
                    )],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            },
            mapping: gpu_mapping(),
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(out_tensor),
                consumers: vec![],
            }],
        }],
    };

    let proto = ProtocolNode {
        slot_tensor,
        stamp_expr: PureExpr::Val(stamp_val),
        generation: 1,
        slot_layout: SlotRingLayout {
            flight_slots: 2,
            slot_stride_bytes: 16,
            req_offset_bytes: 0,
            ans_offset_bytes: 8,
        },
        failure_tensor: Some(fail_tensor),
        cancel_supported: true,
        slot_reusable_while_issued: true,
        on_success: empty_block(WorkDomainId(0)),
        on_failure: empty_block(WorkDomainId(0)),
    };
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);

    let cuda_plan = plan_protocol_step(
        &prog,
        sm120_target(vec![]),
        ProtocolPublisher::Kernel {
            graph: publish_graph.clone(),
            grid: grid.clone(),
            block: [32, 1, 1],
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        },
        proto.clone(),
        consume_graph.clone(),
        grid.clone(),
        [32, 1, 1],
        1,
        Some(32),
        PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        },
    )
    .expect("CUDA InDispatch plan");
    assert_eq!(cuda_plan.placement, ProtocolPlacement::InDispatch);

    let vulkan_plan = plan_protocol_step(
        &prog,
        fixed_wave64_vulkan_target(vec![]),
        ProtocolPublisher::Kernel {
            graph: publish_graph,
            grid: grid.clone(),
            block: [64, 1, 1],
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(64),
        },
        proto,
        consume_graph,
        grid,
        [64, 1, 1],
        1,
        Some(64),
        PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 2,
        },
    )
    .expect("Vulkan SplitAtPublication plan");
    assert_eq!(vulkan_plan.placement, ProtocolPlacement::SplitAtPublication);

    let consume_kernel =
        match &cuda_plan.artifact.step_graph().nodes()[cuda_plan.consume_node.0] {
            StepNode::Kernel(k) => k,
            other => panic!("expected InDispatch consumer kernel, got {other:?}"),
        };

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals.insert(slot_tensor, 0);
    ctx.abi.tensor_ordinals.insert(out_tensor, 1);
    ctx.abi.tensor_ordinals.insert(fail_tensor, 2);
    ctx.abi.tensor_elem_bytes.insert(slot_tensor, 8);
    ctx.abi.tensor_elem_bytes.insert(out_tensor, 4);
    ctx.abi.tensor_elem_bytes.insert(fail_tensor, 8);
    ctx.abi.param_words.insert(stamp_val, 0);

    // 1. PTX audit: verify `st.release.sys.global.u64` is emitted for `failure_tensor`.
    let ptx_emitter = PtxEmitter::new(PtxArch::Sm120, "gate1_in_dispatch_failure_tensor", ctx.direct_launch_abi());
    lower_scheduled_kernel(&ptx_emitter, consume_kernel, &ctx)
        .expect("lower InDispatch kernel to SM120 PTX");
    let ptx = ptx_emitter.finish();
    assert!(
        ptx.contains("st.release.sys.global.u64"),
        "InDispatch wait with failure_tensor must emit st.release.sys.global.u64:\n{ptx}"
    );

    // 2. Lower the exact same `InDispatch` consumer kernel to `CpuSimdEmitter` and execute it!
    let cpu_emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "gate1_in_dispatch_parity_exec");
    lower_scheduled_kernel(&cpu_emitter, consume_kernel, &ctx)
        .expect("lower InDispatch kernel to CpuSimdEmitter");

    let run_device_and_split = |slots: [u64; 4], label: &str| {
        // Device lowered execution (`lower_in_dispatch_wait`)
        let mut cpu_mem = CpuExecMemory::new();
        cpu_mem.set_u64s(0, &slots);
        cpu_mem.set_f32s(1, &[0.0]);
        cpu_mem.set_u64s(2, &[0]);
        let mut params = CpuExecParams::default();
        params.u64_params.insert(0, 2);
        cpu_emitter
            .execute(&mut cpu_mem, &params)
            .unwrap_or_else(|e| panic!("{label}: CpuSimdEmitter execute failed: {e}"));
        let dev_out = f32::from_bits(cpu_mem.read_u32(1, 0).expect("device out"));
        let dev_fail = cpu_mem.read_u64(2, 0).expect("device failure_tensor");

        // SplitAtPublication execution (`simulator.rs`)
        let bound_vk = vulkan_plan.artifact.bind(InvocationId(600), vec![]).unwrap();
        let mut sim_mem = SimMemory::default();
        sim_mem.bind_scalar(stamp_val, SimValue::U64(2));
        sim_mem.insert_u64(slot_tensor, vec![4], slots.to_vec());
        sim_mem.insert_f32(out_tensor, vec![1], vec![0.0]);
        sim_mem.insert_u64(fail_tensor, vec![1], vec![0]);
        let (_trace, _receipt) = simulate_step_graph(
            &bound_vk,
            &mut sim_mem,
            &HashMap::new(),
            vec![],
            Some(5.0),
            5.0,
            5.0,
        )
        .unwrap_or_else(|e| panic!("{label}: SplitAtPublication simulate failed: {e}"));
        let split_out = sim_mem.f32_tensors[&out_tensor][0];
        let split_fail = sim_mem.u64_tensors[&fail_tensor][0];

        assert_eq!(
            (dev_out, dev_fail),
            (split_out, split_fail),
            "{label}: lowered InDispatch device ({dev_out}, {dev_fail:#x}) diverged from SplitAtPublication ({split_out}, {split_fail:#x})"
        );
        (dev_out, dev_fail)
    };

    // Case A: q=2 -> slot0=(2,2), slot1=(999,0) withdrawn -> BOTH succeed on slot0!
    assert_eq!(
        run_device_and_split([2, 2, 999, 0], "runtime q=2 success on slot0"),
        (1.0, 0)
    );

    // Case B: q=2 -> slot0=(2, 2|(1<<63)), slot1=(999,0) withdrawn, empty on_failure ->
    // BOTH write failure_tensor[0] = 2|(1<<63) and skip consumer!
    let fail_code = 2u64 | (1u64 << 63);
    assert_eq!(
        run_device_and_split([2, fail_code, 999, 0], "failure with empty on_failure"),
        (0.0, fail_code)
    );
}
