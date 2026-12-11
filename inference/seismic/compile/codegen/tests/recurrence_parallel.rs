//! End-to-end verification for generic recurrence independent-axis
//! parallelization and state-row distribution (`gated_delta_step` and
//! `gated_delta_chunk`) at Qwen3.5-4B dimensions (`NV=32, NK=16, W=128, B=1`,
//! `M=1` decode and `M=8` chunk).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use seismic_codegen::cpu::{CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxArch, PtxEmitter};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
use seismic_lang::checked::{CheckedModule, SourceSet};
use seismic_lang::entry::ElementBindings;
use seismic_lang::registry::dense;
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;
use seismic_loop_ir::lift::try_lift_entry_with_statics;
use seismic_loop_ir::{
    AdmitContract, LoopProgram, StorageAccess, SymExpr, TensorId, TensorRole,
};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, TargetCapabilities};
use seismic_schedule::{
    schedule_program, DispatchGrid, StepNode, TargetContext, SM120_NVFP4_MMA,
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

fn load_corpus() -> CheckedModule {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap_or_else(|e| panic!("failed to load corpus: {e}"))
        .module
}

fn sm120_target() -> (TargetContext, TargetCapabilities) {
    let target = TargetContext {
        name: "sm120-cuda".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 99 * 1024,
        max_smem_bytes_per_sm: 99 * 1024,
        max_regs_per_thread: 256,
        max_regs_per_sm: 65536,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![
            SM120_NVFP4_MMA,
            MmaSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MmaElem::BF16,
                b: MmaElem::BF16,
                acc: MmaElem::F32,
                block_scaled: false,
            },
        ],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        batch_m: 1,
    };
    (target, caps)
}

fn lift_gated_delta(module: &CheckedModule, name: &str) -> LoopProgram {
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("entry `{name}` not found"));
    let bindings = ElementBindings::new()
        .bind("A", dense(DType::BF16))
        .bind("RN", dense(DType::F32));
    let entry = module
        .entry(info.id, &bindings)
        .unwrap_or_else(|e| panic!("failed to instantiate `{name}`: {e:?}"));
    seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard)
}

fn lift_gated_delta_with_statics(
    module: &CheckedModule,
    name: &str,
    statics: &BTreeMap<String, u64>,
) -> LoopProgram {
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("entry `{name}` not found"));
    let bindings = ElementBindings::new()
        .bind("A", dense(DType::BF16))
        .bind("RN", dense(DType::F32));
    let entry = module
        .entry(info.id, &bindings)
        .unwrap_or_else(|e| panic!("failed to instantiate `{name}`: {e:?}"));
    try_lift_entry_with_statics(&entry, AdmitContract::Standard, statics)
        .unwrap_or_else(|e| panic!("failed to lift `{name}` with statics {statics:?}: {e}"))
}

fn eval_sym(expr: &SymExpr, extents: &HashMap<(TensorId, usize), i64>) -> i64 {
    match expr {
        SymExpr::Const(c) => *c,
        SymExpr::Extent { tensor, axis } => *extents
            .get(&(*tensor, *axis))
            .unwrap_or_else(|| panic!("missing extent for ({tensor:?}, {axis})")),
        SymExpr::Add(a, b) => eval_sym(a, extents) + eval_sym(b, extents),
        SymExpr::Sub(a, b) => eval_sym(a, extents) - eval_sym(b, extents),
        SymExpr::Mul(a, b) => eval_sym(a, extents) * eval_sym(b, extents),
        SymExpr::FloorDiv(a, b) => eval_sym(a, extents).div_euclid(eval_sym(b, extents)),
        SymExpr::CeilDiv(a, b) => {
            let av = eval_sym(a, extents);
            let bv = eval_sym(b, extents);
            (av + bv - 1).div_euclid(bv)
        }
        SymExpr::Min(a, b) => eval_sym(a, extents).min(eval_sym(b, extents)),
        SymExpr::Max(a, b) => eval_sym(a, extents).max(eval_sym(b, extents)),
        other => panic!("unexpected symbolic term in grid: {other:?}"),
    }
}

fn qwen4_extents(m: i64, b: i64, nk: i64, nv: i64, w: i64, c: i64, t: i64) -> HashMap<(TensorId, usize), i64> {
    let ch = (2 * nk + nv) * w;
    let proj_cols = ch + nv * w + 2 * nv;
    let mut map = HashMap::new();
    map.insert((TensorId(0), 0), m);
    map.insert((TensorId(0), 1), proj_cols);
    map.insert((TensorId(1), 0), ch);
    map.insert((TensorId(1), 1), c);
    map.insert((TensorId(2), 0), nv);
    map.insert((TensorId(3), 0), nv);
    map.insert((TensorId(4), 0), w);
    map.insert((TensorId(6), 0), b);
    map.insert((TensorId(12), 1), t);
    map
}

fn build_lowering_ctx(prog: &LoopProgram) -> LoweringContext {
    let mut ctx = LoweringContext::default().with_program(prog);
    let mut next_param = 0usize;
    for (ord, decl) in prog.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.insert(decl.id, ord);
        if matches!(decl.view.access, StorageAccess::Slab { .. }) {
            ctx.abi.slab_rows_words.insert(decl.id, next_param);
            next_param += 1;
        }
        if decl.role != TensorRole::Scratch {
            for ax in 0..decl.view.extents.len() {
                ctx.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                    let p = next_param;
                    next_param += 1;
                    p
                });
            }
        }
    }
    for p in &prog.params {
        if let seismic_loop_ir::RegionParam::Scalar(vid, _) = *p {
            ctx.abi.param_words.insert(vid, next_param);
            next_param += 1;
        }
    }
    ctx
}

#[test]
fn gated_delta_step_and_chunk_zero_single_cta_and_4096_cta_state_distribution() {
    let module = load_corpus();
    let (target, caps) = sm120_target();
    let ext_m1 = qwen4_extents(1, 1, 16, 32, 128, 4, 0);
    let ext_m8 = qwen4_extents(8, 1, 16, 32, 128, 4, 0);

    for entry_name in ["gated_delta_step", "gated_delta_chunk"] {
        let prog = lift_gated_delta(&module, entry_name);
        let artifact = schedule_program(&prog, &target, caps).expect("schedule_program failed");
        let ctx = build_lowering_ctx(&prog);

        // Verify privatized 1D [W] state scratch (512 bytes for W=128 vs 2 MiB before!).
        let state_scratch_count = prog
            .tensors
            .iter()
            .filter(|t| {
                t.role == TensorRole::Scratch
                    && t.view.decoded_dtype == DType::F32
                    && t.view.extents.len() == 1
                    && eval_sym(&t.view.extents[0], &ext_m1) == 128
            })
            .count();
        assert_eq!(
            state_scratch_count, 1,
            "{entry_name}: state scratch must be privatized to 1D [W=128] (512B)"
        );

        let nodes = artifact.step_graph().nodes();
        let mut saw_state_update_4096 = false;
        let mut saw_convolve_8192 = false;

        eprintln!("=== {entry_name}: {} kernels ===", nodes.len());
        for (idx, step) in nodes.iter().enumerate() {
            let StepNode::Kernel(kernel) = step else {
                continue;
            };
            let kname = format!("{entry_name}_k{idx}");
            let emitter = PtxEmitter::new(PtxArch::Sm120, &kname, ctx.direct_launch_abi());
            lower_scheduled_kernel(&emitter, kernel, &ctx)
                .unwrap_or_else(|e| panic!("{kname} PTX lower failed: {e}"));
            let ptx = emitter.finish();

            let has_tid = ptx.contains("%tid.");
            let has_ctaid = ptx.contains("%ctaid.");
            let has_shfl = ptx.contains("shfl.sync");

            let DispatchGrid::Direct([gx, gy, gz]) = kernel.grid() else {
                panic!("{kname}: expected Direct grid");
            };
            let g1 = [
                eval_sym(gx, &ext_m1),
                eval_sym(gy, &ext_m1),
                eval_sym(gz, &ext_m1),
            ];
            let g8 = [
                eval_sym(gx, &ext_m8),
                eval_sym(gy, &ext_m8),
                eval_sym(gz, &ext_m8),
            ];
            eprintln!(
                "  k{idx}: grid(M=1)={g1:?} grid(M=8)={g8:?} block={:?} smem={}B tid={has_tid} ctaid={has_ctaid} shfl={has_shfl}",
                kernel.block(),
                kernel.budget().smem_bytes,
            );

            // 1. ZERO NO_TID! NO_CTAID! kernels anywhere in gated_delta_step / gated_delta_chunk!
            assert!(
                has_tid && has_ctaid,
                "{kname}: must use both %tid and %ctaid (got tid={has_tid}, ctaid={has_ctaid})"
            );
            // 2. ZERO Grid=(1, 1, 1) kernels for multi-step M=8!
            assert!(
                g8[0] * g8[1] * g8[2] > 1,
                "{kname}: grid must scale past (1,1,1) at M=8, got {g8:?}"
            );

            if g1 == [128, 32, 1] && has_shfl {
                saw_state_update_4096 = true;
            }
            if g1 == [8192, 1, 1] {
                saw_convolve_8192 = true;
            }

            // 3. Verify portable lowering across MSL 3.2, SPIR-V 1.3, and CPU SIMD too.
            let msl = MslEmitter::new(MslVersion::Metal3_2, &kname, seismic_codegen::DirectLaunchAbi::new(16, 16));
            lower_scheduled_kernel(&msl, kernel, &ctx)
                .unwrap_or_else(|e| panic!("{kname} MSL lower failed: {e}"));
            assert!(!msl.finish().is_empty());

            let spv = SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), &kname, seismic_codegen::DirectLaunchAbi::new(16, 16));
            lower_scheduled_kernel(&spv, kernel, &ctx)
                .unwrap_or_else(|e| panic!("{kname} SPIR-V lower failed: {e}"));
            assert!(!spv.finish().words.is_empty());

            let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &kname);
            lower_scheduled_kernel(&cpu, kernel, &ctx)
                .unwrap_or_else(|e| panic!("{kname} CPU SIMD lower failed: {e}"));
            assert!(!cpu.finish().is_empty());
        }

        assert!(
            saw_state_update_4096,
            "{entry_name}: expected state-update kernel with Grid=[128, 32, 1] (4,096 CTAs) + shfl.sync"
        );
        assert!(
            saw_convolve_8192,
            "{entry_name}: expected convolve kernel with Grid=[8192, 1, 1]"
        );
    }
}

#[test]
fn gated_delta_step_and_chunk_with_qwen4_static_dims() {
    let module = load_corpus();
    let (target, caps) = sm120_target();
    let ext_m1 = qwen4_extents(1, 1, 16, 32, 128, 4, 0);
    let ext_m8 = qwen4_extents(8, 1, 16, 32, 128, 4, 0);

    // Exact CUDA static dims for Qwen3.5-4B (`static (NK, NV, W, C)` in recurrent.seismic),
    // plus a second config where `B=1` is also statically specialized (unit-loop folding case).
    let cuda_statics: BTreeMap<String, u64> = [
        ("NK".to_string(), 16),
        ("NV".to_string(), 32),
        ("W".to_string(), 128),
        ("C".to_string(), 4),
    ]
    .into_iter()
    .collect();
    let unit_b_statics: BTreeMap<String, u64> = [
        ("NK".to_string(), 16),
        ("NV".to_string(), 32),
        ("W".to_string(), 128),
        ("C".to_string(), 4),
        ("B".to_string(), 1),
    ]
    .into_iter()
    .collect();

    for (label, statics) in [
        ("cuda_statics(NK=16,NV=32,W=128,C=4)", &cuda_statics),
        ("unit_b_statics(NK=16,NV=32,W=128,C=4,B=1)", &unit_b_statics),
    ] {
        for entry_name in ["gated_delta_step", "gated_delta_chunk"] {
            let prog = lift_gated_delta_with_statics(&module, entry_name, statics);
            let artifact = schedule_program(&prog, &target, caps).expect("schedule_program failed");
            let ctx = build_lowering_ctx(&prog);

            let state_scratch_count = prog
                .tensors
                .iter()
                .filter(|t| {
                    t.role == TensorRole::Scratch
                        && t.view.decoded_dtype == DType::F32
                        && t.view.extents.len() == 1
                        && eval_sym(&t.view.extents[0], &ext_m1) == 128
                })
                .count();

            let nodes = artifact.step_graph().nodes();
            let mut saw_state_update_4096 = false;
            let mut saw_convolve_8192 = false;

            eprintln!("=== {entry_name} [{label}]: {} kernels (1d_state_scratch={state_scratch_count}) ===", nodes.len());
            for (idx, step) in nodes.iter().enumerate() {
                let StepNode::Kernel(kernel) = step else {
                    continue;
                };
                let kname = format!("{entry_name}_k{idx}");
                let emitter = PtxEmitter::new(PtxArch::Sm120, &kname, ctx.direct_launch_abi());
                lower_scheduled_kernel(&emitter, kernel, &ctx)
                    .unwrap_or_else(|e| panic!("{kname} PTX lower failed: {e}"));
                let ptx = emitter.finish();

                let has_tid = ptx.contains("%tid.");
                let has_ctaid = ptx.contains("%ctaid.");
                let has_shfl = ptx.contains("shfl.sync");

                let DispatchGrid::Direct([gx, gy, gz]) = kernel.grid() else {
                    panic!("{kname}: expected Direct grid");
                };
                let g1 = [
                    eval_sym(gx, &ext_m1),
                    eval_sym(gy, &ext_m1),
                    eval_sym(gz, &ext_m1),
                ];
                let g8 = [
                    eval_sym(gx, &ext_m8),
                    eval_sym(gy, &ext_m8),
                    eval_sym(gz, &ext_m8),
                ];
                eprintln!(
                    "  k{idx}: grid(M=1)={g1:?} grid(M=8)={g8:?} block={:?} smem={}B tid={has_tid} ctaid={has_ctaid} shfl={has_shfl}",
                    kernel.block(),
                    kernel.budget().smem_bytes,
                );

                assert!(
                    has_tid && has_ctaid,
                    "{entry_name} [{label}] {kname}: must use both %tid and %ctaid (got tid={has_tid}, ctaid={has_ctaid}, g1={g1:?}, g8={g8:?})"
                );
                assert!(
                    g8[0] * g8[1] * g8[2] > 1,
                    "{entry_name} [{label}] {kname}: grid must scale past (1,1,1) at M=8, got {g8:?}"
                );

                if g1 == [128, 32, 1] && has_shfl {
                    saw_state_update_4096 = true;
                    let bfly_count = ptx.matches("shfl.sync.bfly.b32").count();
                    assert!(
                        bfly_count >= 10,
                        "{entry_name} [{label}] {kname}: both remembered and output column reductions must be warp-parallelized (>= 10 shfl.sync.bfly.b32, got {bfly_count})"
                    );
                    // Certify warp-parallel state-update store lane mapping (not just shuffle count):
                    // at least one innermost `for` loop must execute `st.global.f32` directly across
                    // all lanes without being bracketed by a lane-0 `bar.warp.sync` guard.
                    let lines: Vec<&str> = ptx.lines().map(str::trim).collect();
                    let mut saw_warp_parallel_state_store_loop = false;
                    for (i, line) in lines.iter().enumerate() {
                        let Some(rest) = line.strip_prefix("L_for_head_") else {
                            continue;
                        };
                        let Some(id) = rest.strip_suffix(':') else {
                            continue;
                        };
                        let backedge = format!("bra L_for_head_{id};");
                        let Some(rel_end) = lines[i + 1..].iter().position(|&l| l == backedge) else {
                            continue;
                        };
                        let body = &lines[i + 1..i + 1 + rel_end];
                        let is_innermost = !body.iter().any(|l| l.starts_with("L_for_head_"));
                        let has_state_store = body.iter().any(|l| l.contains("st.global.f32"));
                        let has_warp_barrier = body.iter().any(|l| l.contains("bar.warp.sync"));
                        if is_innermost && has_state_store && !has_warp_barrier {
                            saw_warp_parallel_state_store_loop = true;
                            break;
                        }
                    }
                    assert!(
                        saw_warp_parallel_state_store_loop,
                        "{entry_name} [{label}] {kname}: state-update column loop must emit warp-parallel st.global.f32 without lane-0 bar.warp.sync bracketing"
                    );
                    // Empty-slot guard (Wave 9B P0 #1): inside the `for slot in 0..B:`
                    // loop, the initial `delta[source, ...]` slab-table load (`buf_11`)
                    // must be dominated by `if lo < hi:` so empty padded slots with
                    // `previous_bank[slot] == -1` never index the `delta` slab table.
                    let slot_head_idx = lines
                        .iter()
                        .position(|l| l.starts_with("L_for_head_"))
                        .expect("expected outer slot loop header");
                    let first_delta_load_idx = lines[slot_head_idx..]
                        .iter()
                        .position(|l| l.contains("ld.param.u64") && l.contains("[buf_11]"))
                        .map(|rel| slot_head_idx + rel)
                        .expect("expected delta slab table load [buf_11]");
                    let has_empty_slot_guard = lines[slot_head_idx..first_delta_load_idx]
                        .iter()
                        .any(|l| l.starts_with("@!%p") && l.contains("bra L_else_"));
                    assert!(
                        has_empty_slot_guard,
                        "{entry_name} [{label}] {kname}: initial delta[source] slab load must be guarded by `if lo < hi:` inside the slot loop"
                    );
                }
                if g1 == [32, 1, 1] && kernel.block() == [256, 1, 1] {
                    saw_convolve_8192 = true;
                }
            }

            assert_eq!(
                state_scratch_count, 1,
                "{entry_name} [{label}]: state scratch must be privatized to 1D [W=128] (512B)"
            );
            assert!(
                saw_state_update_4096,
                "{entry_name} [{label}]: expected state-update kernel with Grid=[128, 32, 1] (4,096 CTAs) + shfl.sync"
            );
            assert!(
                saw_convolve_8192,
                "{entry_name} [{label}]: expected 1D thread-tiled convolve kernel with Grid=[32, 1, 1] x Block=[256, 1, 1]"
            );
        }
    }
}
