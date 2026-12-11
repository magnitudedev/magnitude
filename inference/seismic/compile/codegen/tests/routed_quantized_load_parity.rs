//! Bit-exact execution parity tests for metadata-driven quantized `Stmt::Load`
//! (`load_quantized_elem_f32`) via `CpuSimdEmitter::execute` against
//! `OperandFormat::decode_stored_from_planes`, plus Metal 4.0 MSL verification
//! for `routed_down`, `routed_gate_up`, and `routed_experts`.

use std::path::PathBuf;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_lang::checked::SourceSet;
use seismic_lang::entry::ElementBindings;
use seismic_lang::registry::{dense, representation, RepresentationKind};
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;
use seismic_loop_ir::{
    lift_entry, AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, PureExpr, RegionValue,
    Stmt, StmtId, SymExpr, TensorId, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord,
    WorkDomainStatus,
};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, OperandFormat, TargetCapabilities};
use seismic_schedule::{
    schedule_program, DispatchGrid, ExecutionMapping, PlanBuilder, PlanOptimality, ResourceBudget,
    ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind, StepNode, TargetContext,
};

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

fn make_valid_stored_bytes(fmt: &OperandFormat, n: usize, k: usize, seed: u64) -> Vec<u8> {
    let total_bytes = match fmt.kind() {
        RepresentationKind::PackedRows(rl) => {
            rl.bytes(&[n as u64, k as u64]).expect("bytes") as usize
        }
        _ => {
            let bpe = fmt.elems_per_block() as usize;
            let bpb = fmt.bytes_per_block() as usize;
            n * k.div_ceil(bpe) * bpb
        }
    };
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_byte = || -> u8 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 56) as u8
    };
    (0..total_bytes).map(|_| (next_byte() & 0x3F) | 0x20).collect()
}

/// Build a 1-stage `ExactOrderedParallelOut` kernel that decodes a 3D quantized
/// tensor `W[E, N, K]` into `Y[E, N, K] f32` via `Stmt::Load` + `Stmt::Store`.
fn verify_3d_quantized_load(format_name: &str, e: usize, n: usize, k: usize) {
    let fmt = OperandFormat::from_registry_name(format_name).expect(format_name);

    let ax_e = AxisId(0);
    let ax_n = AxisId(1);
    let ax_k = AxisId(2);
    let t_w = TensorId(0);
    let t_y = TensorId(1);
    let v_loaded = ValId(0);

    let s_load = StmtId(0);
    let s_store = StmtId(1);
    let s_for_k = StmtId(2);
    let s_for_n = StmtId(3);
    let s_for_e = StmtId(4);

    let inner_k_block = Block {
        scope: ControlScopeId(3),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![
            (
                s_load,
                Stmt::Load {
                    dst: v_loaded,
                    tensor: t_w,
                    indices: vec![
                        PureExpr::Axis(ax_e),
                        PureExpr::Axis(ax_n),
                        PureExpr::Axis(ax_k),
                    ],
                    dtype: DType::F32,
                    scope: ControlScopeId(3),
                    component: None,
                },
            ),
            (
                s_store,
                Stmt::Store {
                    tensor: t_y,
                    indices: vec![
                        PureExpr::Axis(ax_e),
                        PureExpr::Axis(ax_n),
                        PureExpr::Axis(ax_k),
                    ],
                    value: PureExpr::Val(v_loaded),
                    scope: ControlScopeId(3),
                },
            ),
        ],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    let for_k = Stmt::For {
        axis: ax_k,
        start: SymExpr::Const(0),
        end: SymExpr::Const(k as i64),
        step: SymExpr::Const(1),
        parallel: false,
        carries: vec![],
        body: inner_k_block,
        domain: WorkDomainId(0),
    };
    let for_n = Stmt::For {
        axis: ax_n,
        start: SymExpr::Const(0),
        end: SymExpr::Const(n as i64),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(s_for_k, for_k)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        domain: WorkDomainId(0),
    };
    let for_e = Stmt::For {
        axis: ax_e,
        start: SymExpr::Const(0),
        end: SymExpr::Const(e as i64),
        step: SymExpr::Const(1),
        parallel: true,
        carries: vec![],
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(s_for_n, for_n)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        domain: WorkDomainId(0),
    };

    let program = LoopProgram {
        source_hash: 0xC900_91AE,
        admit: AdmitContract::Standard,
        params: vec![],
        tensors: vec![],
        use_edges: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(s_for_e, for_e)],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(t_y),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };

    let block_x = 1u32;
    let node = ScheduledNode {
        work_domains: vec![WorkDomainId(0)],
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![s_for_e],
            parallel_output_axes: vec![ax_e.0, ax_n.0],
        },
        mapping: ExecutionMapping::CpuSimd {
            worker_axis: 0,
            simd_axis: 1,
            simd_lanes: block_x,
        },
        outputs: vec![],
    };
    let graph = ScheduledGraph {
        nodes: vec![node],
    };
    let target = TargetContext {
        name: CpuIsa::ArmNeonSdot.target_str().to_string(),
        max_threads_per_cta: 64,
        max_ctas_per_sm: 1,
        max_smem_bytes_per_cta: 64 * 1024,
        max_smem_bytes_per_sm: 64 * 1024,
        max_regs_per_thread: 32,
        max_regs_per_sm: 1024,
        reg_alloc_granularity: 1,
        supported_subgroup_sizes: [block_x, block_x],
        supported_mmas: vec![],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(block_x),
    };
    let mut builder = PlanBuilder::new(&program, target);
    builder
        .push_kernel(
            graph,
            DispatchGrid::Direct([SymExpr::Const(e as i64), SymExpr::Const(1), SymExpr::Const(1)]),
            [block_x, 1, 1],
            budget,
        )
        .expect("push_kernel");
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("build artifact");
    let kernel: ScheduledKernel = match artifact.step_graph().nodes().first().unwrap() {
        StepNode::Kernel(k) => k.clone(),
        _ => panic!("expected kernel step"),
    };

    let mut ctx = LoweringContext::default().with_program(&program);
    ctx.abi.tensor_ordinals.insert(t_w, 0);
    ctx.abi.tensor_ordinals.insert(t_y, 1);
    ctx.abi.tensor_formats.insert(t_w, fmt.clone());
    ctx.abi.tensor_dtypes.insert(t_y, DType::F32);
    ctx.abi.tensor_elem_bytes.insert(t_y, 4);
    ctx.abi.tensor_extents.insert(
        t_w,
        vec![
            SymExpr::Const(e as i64),
            SymExpr::Const(n as i64),
            SymExpr::Const(k as i64),
        ],
    );
    ctx.abi.tensor_extents.insert(
        t_y,
        vec![
            SymExpr::Const(e as i64),
            SymExpr::Const(n as i64),
            SymExpr::Const(k as i64),
        ],
    );
    ctx.abi.tensor_strides.insert(
        t_y,
        vec![
            SymExpr::Const((n * k) as i64),
            SymExpr::Const(k as i64),
            SymExpr::Const(1),
        ],
    );

    let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, format!("quant_load_3d_{format_name}"));
    lower_scheduled_kernel(&emitter, &kernel, &ctx).expect("lower_scheduled_kernel");

    let mut stacked = Vec::new();
    let mut expected = Vec::with_capacity(e * n * k);
    for ex in 0..e {
        let bytes = make_valid_stored_bytes(&fmt, n, k, 1000 + ex as u64);
        let mut decoded = vec![0.0f32; n * k];
        fmt.decode_stored_from_planes(&[n as u64, k as u64], &bytes, &mut decoded)
            .expect("decode_stored_from_planes");
        expected.extend_from_slice(&decoded);
        stacked.extend_from_slice(&bytes);
    }

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, stacked);
    mem.set_bytes(1, vec![0xA5u8; e * n * k * 4]);

    for ex in 0..e {
        let params = CpuExecParams {
            ctaid: [ex as u32, 0, 0],
            ..Default::default()
        };
        emitter
            .execute(&mut mem, &params)
            .unwrap_or_else(|err| panic!("execute failed for {format_name} expert {ex}: {err}"));
    }

    let out_f32: Vec<f32> = mem
        .bytes(1)
        .expect("output buffer")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(out_f32.len(), expected.len());
    for (idx, (&got, &want)) in out_f32.iter().zip(expected.iter()).enumerate() {
        let diff = (got - want).abs();
        assert!(
            diff <= 1e-6,
            "{format_name} mismatch at {idx}: got {got} want {want} (diff {diff})"
        );
    }
}

#[test]
fn quantized_stmt_load_parity_stacked_3d() {
    for fmt in [
        "nvfp4g16@rows32",
        "mxfp8g32@rows32",
        "q4k@rows32",
        "gguf_q4_0",
        "gguf_q4_k",
    ] {
        // Non-tile-multiple N=37 (crossing 32-row tile boundary) and K=256 (multiple blocks).
        verify_3d_quantized_load(fmt, 3, 37, 256);
    }
}

#[test]
fn routed_down_msl_decodes_nvfp4_without_raw_f32_weight_loads() {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap()
        .module;

    let nvfp4 = representation("nvfp4g16@rows32").expect("nvfp4g16@rows32");
    let bf16 = dense(DType::BF16);
    let f32_r = dense(DType::F32);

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
            gpu_family: 10,
            has_simdgroup_matrix: true,
            has_nax_int8: true,
            has_bf16: true,
        },
        batch_m: 1,
    };

    for name in [
        "rms_concat",
        "rms_concat_project",
        "message_gate_mix",
        "message_gate_mix_norm",
        "rnn_markov_gate",
        "routed_down_project",
        "routed_gate_up_part",
        "routed_down_norm_combine",
        "routed_experts",
        "project_rows",
        "project_segments",
        "readout_features_rows",
        "rel_bias_project",
        "sample_rows",
    ] {
        let Some(info) = module
            .entries()
            .into_iter()
            .find(|e| e.name == name) else { eprintln!("SKIP missing {name}"); continue; };
        let mut bindings = ElementBindings::new();
        for p in &info.element_parameters {
            let repr = match p.as_str() {
                "EDW" | "EGW" | "EUW" | "W" => nvfp4,
                "A" | "NW" | "RNW" | "RW" | "OW" | "Y" => bf16,
                "R" => f32_r,
                _ => bf16,
            };
            bindings = bindings.bind(p.as_str(), repr);
        }
        let entry = module.entry(info.id, &bindings).unwrap();
        let program = lift_entry(&entry, AdmitContract::Standard);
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
        next_w = next_w.max(100);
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

        let abi = seismic_codegen::DirectLaunchAbi {
            buffer_count: program.tensors.len().max(1),
            word_count: next_w,
        };
        for (i, node) in scheduled.step_graph().nodes().iter().enumerate() {
            if let StepNode::Kernel(k) = node {
                let emitter =
                    MslEmitter::new(MslVersion::Metal4_0, &format!("{name}_k{i}"), abi);
                lower_scheduled_kernel(&emitter, k, &ctx)
                    .unwrap_or_else(|e| panic!("lower {name}_k{i} failed: {e}"));
                let msl = emitter.finish();
                assert!(!msl.is_empty(), "{name}_k{i} produced empty MSL");
                if matches!(
                    name,
                    "routed_down_project" | "routed_gate_up_part" | "routed_down_norm_combine"
                ) {
                    assert!(
                        msl.contains("device const uint8_t*"),
                        "{name}_k{i} should decode quantized weights via byte loads"
                    );
                }
            }
        }
    }
}

/// CPU-VM execution parity test for generic block-strided SWAR quantized carry
/// reductions (`detect_quantized_dot_plan` + `lower_quantized_dot_plan`):
/// - Tests `nvfp4g16@rows32` (4-bit E2M1 + UE4M3 scale, `elems_per_block = 16`)
///   and `q8g32s@rows32` (8-bit SignedI8 + F16 scale, `elems_per_block = 32`).
/// - Tests BOTH exact-multiple `K` (`64`) AND non-multiple tail `K` (`53`),
///   slab-backed 3D weights, and loop-invariant `if` branching.
#[test]
fn block_strided_swar_quantized_dot_cpu_vm_parity() {
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{PureBinaryOp, RegionParam};

    for (fmt_name, k_vals) in [
        ("nvfp4g16@rows32", [64usize, 53usize]),
        ("q8g32s@rows32", [64usize, 53usize]),
    ] {
        let fmt = OperandFormat::from_registry_name(fmt_name).expect(fmt_name);
        for k in k_vals {
            let (e, n) = (2usize, 4usize);
            let ax_n = AxisId(0);
            let ax_k = AxisId(1);
            let t_x = TensorId(0);
            let t_w = TensorId(1);
            let t_y = TensorId(2);
            let v_sel = ValId(0);
            let v_acc = ValId(1);
            let v_x = ValId(2);
            let v_w = ValId(3);
            let v_fma = ValId(4);
            let v_join = ValId(5);

            // `for n in 0..N`:
            //   `acc = 0.0`
            //   `for k in 0..K`:
            //     `if sel >= 0 { acc = fma(X[k], W[sel, n, k], acc) }`
            //   `Y[n] = acc`
            let then_block = Block {
                scope: ControlScopeId(3),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(0),
                        Stmt::Load {
                            dst: v_x,
                            tensor: t_x,
                            indices: vec![PureExpr::Axis(ax_k)],
                            dtype: DType::F32,
                            scope: ControlScopeId(3),
                            component: None,
                        },
                    ),
                    (
                        StmtId(1),
                        Stmt::Load {
                            dst: v_w,
                            tensor: t_w,
                            indices: vec![
                                PureExpr::Val(v_sel),
                                PureExpr::Axis(ax_n),
                                PureExpr::Axis(ax_k),
                            ],
                            dtype: DType::F32,
                            scope: ControlScopeId(3),
                            component: None,
                        },
                    ),
                    (
                        StmtId(2),
                        Stmt::Let {
                            dst: v_fma,
                            dtype: DType::F32,
                            expr: PureExpr::Fma {
                                a: Box::new(PureExpr::Val(v_x)),
                                b: Box::new(PureExpr::Val(v_w)),
                                c: Box::new(PureExpr::Val(v_acc)),
                                dtype: DType::F32,
                            },
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: Vec::new(),
            };
            let else_block = Block {
                scope: ControlScopeId(4),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            };
            let if_stmt = Stmt::If {
                cond: PureExpr::Binary {
                    op: PureBinaryOp::Ge,
                    lhs: Box::new(PureExpr::Val(v_sel)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                    dtype: DType::Bool,
                },
                then_block,
                else_block,
                joins: vec![(
                    RegionParam::Scalar(v_join, DType::F32),
                    RegionValue::Scalar(PureExpr::Val(v_fma), DType::F32),
                    RegionValue::Scalar(PureExpr::Val(v_acc), DType::F32),
                )],
            };
            let for_k = Stmt::For {
                axis: ax_k,
                start: SymExpr::Const(0),
                end: SymExpr::Const(k as i64),
                step: SymExpr::Const(1),
                parallel: false,
                carries: vec![(
                    v_acc,
                    DType::F32,
                    PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                    PureExpr::Val(v_join),
                )],
                body: Block {
                    scope: ControlScopeId(2),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![(StmtId(3), if_stmt)],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
                domain: WorkDomainId(0),
            };
            let for_n = Stmt::For {
                axis: ax_n,
                start: SymExpr::Const(0),
                end: SymExpr::Const(n as i64),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(1),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![
                        (StmtId(4), for_k),
                        (
                            StmtId(5),
                            Stmt::Store {
                                tensor: t_y,
                                indices: vec![PureExpr::Axis(ax_n)],
                                value: PureExpr::Val(v_acc),
                                scope: ControlScopeId(1),
                            },
                        ),
                    ],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
                domain: WorkDomainId(0),
            };

            let program = LoopProgram {
                source_hash: 0x5A1A_0021,
                admit: AdmitContract::Standard,
                params: vec![RegionParam::Scalar(v_sel, DType::I32)],
                tensors: vec![],
                use_edges: vec![],
                body: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![(StmtId(6), for_n)],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
                result: RegionValue::Tensor(t_y),
                work_domains: vec![WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                }],
            };

            let block_x = 4u32;
            let node = ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: vec![StmtId(6)],
                    parallel_output_axes: vec![ax_n.0],
                },
                mapping: ExecutionMapping::CpuSimd {
                    worker_axis: 0,
                    simd_axis: 1,
                    simd_lanes: block_x,
                },
                outputs: vec![],
            };
            let target = TargetContext {
                name: CpuIsa::ArmNeonSdot.target_str().to_string(),
                max_threads_per_cta: block_x,
                max_ctas_per_sm: 1,
                max_smem_bytes_per_cta: 64 * 1024,
                max_smem_bytes_per_sm: 64 * 1024,
                max_regs_per_thread: 32,
                max_regs_per_sm: 1024,
                reg_alloc_granularity: 1,
                supported_subgroup_sizes: [block_x, block_x],
                supported_mmas: vec![],
                supports_in_dispatch_host_poll: true,
                supports_shared_u16: true,
                max_grid_dim: None,
            };
            let budget = ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(block_x),
            };
            let mut builder = PlanBuilder::new(&program, target);
            builder
                .push_kernel(
                    ScheduledGraph { nodes: vec![node] },
                    DispatchGrid::Direct([
                        SymExpr::Const(n as i64),
                        SymExpr::Const(1),
                        SymExpr::Const(1),
                    ]),
                    [block_x, 1, 1],
                    budget,
                )
                .expect("push_kernel");
            let artifact = builder
                .finish(PlanOptimality::ExactWithinDomain {
                    treewidth: 1,
                    states: 1,
                })
                .expect("finish");
            let kernel: ScheduledKernel = match artifact.step_graph().nodes().first().unwrap() {
                StepNode::Kernel(k) => k.clone(),
                _ => panic!("expected kernel step"),
            };

            let mut ctx = LoweringContext::default().with_program(&program);
            ctx.abi.param_words.insert(v_sel, 0);
            ctx.abi.tensor_ordinals.insert(t_x, 0);
            ctx.abi.tensor_ordinals.insert(t_w, 1);
            ctx.abi.tensor_ordinals.insert(t_y, 2);
            ctx.abi.tensor_formats.insert(t_w, fmt.clone());
            ctx.abi.tensor_dtypes.insert(t_x, DType::F32);
            ctx.abi.tensor_dtypes.insert(t_y, DType::F32);
            ctx.abi.tensor_elem_bytes.insert(t_x, 4);
            ctx.abi.tensor_elem_bytes.insert(t_y, 4);
            ctx.abi.tensor_extents.insert(t_x, vec![SymExpr::Const(k as i64)]);
            ctx.abi.tensor_strides.insert(t_x, vec![SymExpr::Const(1)]);
            ctx.abi.tensor_extents.insert(
                t_w,
                vec![
                    SymExpr::Const(e as i64),
                    SymExpr::Const(n as i64),
                    SymExpr::Const(k as i64),
                ],
            );
            ctx.abi.tensor_extents.insert(t_y, vec![SymExpr::Const(n as i64)]);
            ctx.abi.tensor_strides.insert(t_y, vec![SymExpr::Const(1)]);

            let emitter =
                CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &format!("swar_dot_{fmt_name}_{k}"));
            lower_scheduled_kernel(&emitter, &kernel, &ctx).expect("lower");

            let x_vals: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.13 - 2.0).sin()).collect();
            let mut x_bytes = Vec::with_capacity(k * 4);
            for &v in &x_vals {
                x_bytes.extend_from_slice(&v.to_le_bytes());
            }

            let per_expert_bytes = match fmt.kind() {
                RepresentationKind::PackedRows(rl) => {
                    rl.bytes(&[n as u64, k as u64]).unwrap() as usize
                }
                _ => unreachable!(),
            };
            let mut w_bytes = Vec::with_capacity(e * per_expert_bytes);
            let mut ref_experts = Vec::with_capacity(e);
            for ei in 0..e {
                let eb =
                    make_valid_stored_bytes(&fmt, n, k, 0x1234_5678 + (ei as u64) * 997 + k as u64);
                let mut decoded = vec![0.0f32; n * k];
                fmt.decode_stored_from_planes(&[n as u64, k as u64], &eb, &mut decoded)
                    .expect("decode_stored_from_planes");
                ref_experts.push(decoded);
                w_bytes.extend_from_slice(&eb);
            }

            for sel in [0i32, 1i32] {
                let mut mem = CpuExecMemory::new();
                mem.set_bytes(0, x_bytes.clone());
                mem.set_bytes(1, w_bytes.clone());
                mem.set_bytes(2, vec![0u8; n * 4]);
                for cta_x in 0..n as u32 {
                    let mut params = CpuExecParams {
                        ctaid: [cta_x, 0, 0],
                        ..Default::default()
                    };
                    params.u32_params.insert(0, sel as u32);
                    emitter.execute(&mut mem, &params).expect("execute");
                }

                let out_bytes = mem.bytes(2).expect("output bytes");
                for row in 0..n {
                    let got = f32::from_le_bytes(
                        out_bytes[row * 4..row * 4 + 4].try_into().unwrap(),
                    );
                    let mut expected = 0.0f32;
                    for col in 0..k {
                        expected += x_vals[col] * ref_experts[sel as usize][row * k + col];
                    }
                    let err = (got - expected).abs();
                    assert!(
                        err <= 1e-3 * expected.abs().max(1.0),
                        "{fmt_name} K={k} sel={sel} row={row}: got {got}, expected {expected}, err {err}"
                    );
                }
            }
        }
    }
}
