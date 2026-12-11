//! Witness tests for P16:
//! 1. Generic CTA-cooperative FirstMatch monoid reduction (`FirstMatchI32`) —
//!    bit-exact CPU-VM parity (including ties and multi-row `PerAxis` scratch)
//!    and SM120 PTX `shfl.sync.bfly.b32` emission on `draft_top_k`.
//! 2. Generic 1D parallel-axis thread-tiling (`LaunchGridMode::Tiled1dLeaf`) —
//!    verifying `gated_delta_step#1` tiles `8192` channels as `grid=[32,1,1]` x
//!    `block=[256,1,1]` with zero `bar.sync` barriers.

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel, lower_scheduled_kernel_with_scratch, LaunchScratchLayout,
    LoweringContext,
};
use seismic_codegen::ptx::{PtxArch, PtxEmitter};
use seismic_lang::checked::{CheckedModule, SourceSet};
use seismic_lang::entry::ElementBindings;
use seismic_lang::registry::dense;
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;
use seismic_loop_ir::lift::try_lift_entry_with_statics;
use seismic_loop_ir::{AdmitContract, LoopProgram, StorageAccess, SymExpr, TensorId, TensorRole};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, TargetCapabilities};
use seismic_schedule::{
    plan_program_scratch_workspace, schedule_program, AxisBinding, DispatchGrid, GpuAxisDim,
    StepNode, TargetContext, SM120_NVFP4_MMA,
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
fn draft_top_k_cta_first_match_ptx_and_cpu_vm_parity() {
    let module = load_corpus();
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == "draft_top_k")
        .expect("draft_top_k not found");
    let entry = module
        .entry(info.id, &ElementBindings::new())
        .expect("failed to instantiate draft_top_k");
    let prog = seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard);

    // 1. SM120 PTX: verify BOTH max-reduce (5 shfl) and FirstMatchI32 (5 shfl)
    //    run CTA-cooperatively across all threads in k1.
    let (target, caps) = sm120_target();
    let artifact = schedule_program(&prog, &target, caps).expect("schedule_program failed");
    let full_ks: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|s| match s {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert_eq!(full_ks.len(), 2, "expected 2 kernels for draft_top_k");
    let full_ctx = build_lowering_ctx(&prog);
    let ptx_k1 = PtxEmitter::new(PtxArch::Sm120, "draft_top_k_k1", full_ctx.direct_launch_abi());
    lower_scheduled_kernel(&ptx_k1, full_ks[1], &full_ctx).expect("PTX lower k1");
    let ptx_k1_str = ptx_k1.finish();
    let shfl_count = ptx_k1_str.matches("shfl.sync.bfly.b32").count();
    assert!(
        shfl_count >= 10,
        "draft_top_k k1 must emit shfl.sync.bfly.b32 for fused ArgMax, got {shfl_count}"
    );
    assert!(
        ptx_k1_str.contains("ld.global.v4.u32"),
        "draft_top_k k1 must emit vectorized 128-bit ld.global.v4.u32 loads (shfl_count={shfl_count}):\n{ptx_k1_str}"
    );
    // Verify the LoopIR pass fused `reduce(max)` + `first_match(x == best)` into
    // a single inner loop (10 shfl for single-pass ArgMax, not 20 from 2 loops).
    assert_eq!(
        shfl_count, 10,
        "draft_top_k k1 must fuse max + first_match into a single-pass ArgMax (10 shfls, got {shfl_count})"
    );

    // 2. Bit-exact CPU-VM execution with ties across 3 rows (M=3, V=16, K=3).
    let (mut cpu_target, cpu_caps) = sm120_target();
    cpu_target.max_threads_per_cta = 4;
    cpu_target.supported_subgroup_sizes = [4, 4];
    let cpu_art = schedule_program(&prog, &cpu_target, cpu_caps).expect("cpu schedule");
    let cpu_ks: Vec<_> = cpu_art
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|s| match s {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    let scratch_decls: Vec<_> = prog
        .tensors
        .iter()
        .filter(|t| t.role == TensorRole::Scratch)
        .collect();
    let mut cpu_ctx = LoweringContext::default().with_program(&prog);
    let cpu_refs: Vec<(HashSet<seismic_loop_ir::ValId>, HashSet<TensorId>)> = vec![
        (HashSet::new(), [TensorId(0), TensorId(3)].into_iter().collect()),
        (HashSet::new(), [TensorId(1), TensorId(2), TensorId(3)].into_iter().collect()),
    ];
    let cpu_ws = plan_program_scratch_workspace(
        &prog,
        cpu_art.dag_scratch_plans(),
        &cpu_ks,
        &scratch_decls,
        &HashSet::new(),
        &cpu_refs,
    )
    .expect("cpu plan_program_scratch_workspace");

    let mut next_ord = 0usize;
    for decl in &prog.tensors {
        if decl.role != TensorRole::Scratch {
            cpu_ctx.abi.tensor_ordinals.insert(decl.id, next_ord);
            next_ord += 1;
        }
    }
    let ws_ord = next_ord;
    for decl in &prog.tensors {
        if decl.role == TensorRole::Scratch {
            cpu_ctx.abi.tensor_ordinals.insert(decl.id, ws_ord);
        }
    }
    let mut next_param = 0usize;
    for decl in &prog.tensors {
        if decl.role != TensorRole::Scratch {
            for ax in 0..decl.view.extents.len() {
                cpu_ctx.abi.extent_params.insert((decl.id, ax), next_param);
                next_param += 1;
            }
        }
    }

    let m: usize = 3;
    let v: usize = 16;
    let k: usize = 3;
    let mut logits = vec![-10.0f32; m * v];
    // Row 0: distinct peaks at 7, 2, 11
    logits[0 * v + 7] = 9.0;
    logits[0 * v + 2] = 8.0;
    logits[0 * v + 11] = 7.0;
    // Row 1: exact ties at indices 5, 9, 13 (must break ties to lowest index: 5, 9, 13)
    logits[1 * v + 13] = 6.0;
    logits[1 * v + 5] = 6.0;
    logits[1 * v + 9] = 6.0;
    // Row 2: peaks including index 0 and 15
    logits[2 * v + 15] = 3.0;
    logits[2 * v + 0] = 2.0;
    logits[2 * v + 6] = 1.0;

    let mut logits_bytes = Vec::with_capacity(logits.len() * 4);
    for x in &logits {
        logits_bytes.extend_from_slice(&x.to_le_bytes());
    }
    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, logits_bytes);
    mem.set_bytes(1, vec![0u8; m * k * 2 * 4]);
    mem.set_bytes(2, vec![0u8; m * k * 4]);
    mem.set_bytes(ws_ord, vec![0u8; 64 * 1024]);

    let mut base_params = CpuExecParams::default();
    base_params.u32_params.insert(0, m as u32);
    base_params.u32_params.insert(1, v as u32);
    base_params.u32_params.insert(2, (m * k) as u32);
    base_params.u32_params.insert(3, 2u32);
    base_params.u32_params.insert(4, m as u32);
    base_params.u32_params.insert(5, k as u32);

    let eval = |e: &SymExpr| -> u32 {
        fn ev(e: &SymExpr, m: i64, v: i64, k: i64) -> i64 {
            match e {
                SymExpr::Const(c) => *c,
                SymExpr::Extent { tensor: TensorId(0), axis: 0 } => m,
                SymExpr::Extent { tensor: TensorId(0), axis: 1 } => v,
                SymExpr::Extent { tensor: TensorId(1), axis: 0 } => m * k,
                SymExpr::Extent { tensor: TensorId(1), axis: 1 } => 2,
                SymExpr::Extent { tensor: TensorId(2), axis: 0 } => m,
                SymExpr::Extent { tensor: TensorId(2), axis: 1 } => k,
                SymExpr::Add(a, b) => ev(a, m, v, k) + ev(b, m, v, k),
                SymExpr::Sub(a, b) => ev(a, m, v, k) - ev(b, m, v, k),
                SymExpr::Mul(a, b) => ev(a, m, v, k) * ev(b, m, v, k),
                SymExpr::CeilDiv(a, b) => {
                    let av = ev(a, m, v, k);
                    let bv = ev(b, m, v, k);
                    (av + bv - 1).div_euclid(bv)
                }
                other => panic!("unexpected sym: {other:?}"),
            }
        }
        ev(e, m as i64, v as i64, k as i64) as u32
    };

    for (k_idx, (kernel, spec)) in cpu_ks.iter().zip(cpu_ws.launch_specs.iter()).enumerate() {
        let layout = LaunchScratchLayout::from_dag_scratch_plan(
            &cpu_art.dag_scratch_plans()[spec.plan_index],
            spec.local_launch_idx,
            Some(ws_ord),
            spec.global_arena_base.clone(),
            spec.cta_privatization.clone(),
        )
        .expect("from_dag_scratch_plan")
        .with_intra_stage_allocations(&cpu_ws.intra_stage_allocations)
        .with_intra_stage_shared_allocations(k_idx, &cpu_ws.intra_stage_shared_allocations);
        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &format!("draft_top_k_cpu_k{k_idx}"));
        lower_scheduled_kernel_with_scratch(&emitter, kernel, &cpu_ctx, Some(&layout))
            .unwrap_or_else(|e| panic!("CPU lower k{k_idx} failed: {e}"));
        let DispatchGrid::Direct([gx, gy, gz]) = kernel.grid() else {
            panic!("expected direct grid");
        };
        let grid = [eval(gx), eval(gy), eval(gz)];
        for z in 0..grid[2] {
            for y in 0..grid[1] {
                for x in 0..grid[0] {
                    let mut p = base_params.clone();
                    p.ctaid = [x, y, z];
                    emitter
                        .execute_active(&mut mem, &p, kernel.block()[0] as usize)
                        .unwrap_or_else(|e| panic!("CPU exec k{k_idx} failed: {e}"));
                }
            }
        }
    }

    let cands: Vec<i32> = mem
        .bytes(1)
        .unwrap()
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let unaries: Vec<f32> = mem
        .bytes(2)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(cands, vec![7, 0, 2, 0, 11, 0, 5, 0, 9, 0, 13, 0, 15, 0, 0, 0, 6, 0]);
    assert_eq!(unaries, vec![9.0, 8.0, 7.0, 6.0, 6.0, 6.0, 3.0, 2.0, 1.0]);

    // 3. Also test odd unaligned V=17 across 3 rows (exercises both scalar tail
    //    on row 0 and unaligned fallback on rows 1 & 2 where 17*4=68 is not 16B-aligned).
    let v_odd: usize = 17;
    let mut logits_odd = vec![-10.0f32; m * v_odd];
    logits_odd[0 * v_odd + 16] = 9.5;
    logits_odd[0 * v_odd + 3] = 8.5;
    logits_odd[0 * v_odd + 12] = 7.5;
    logits_odd[1 * v_odd + 16] = 5.0;
    logits_odd[1 * v_odd + 4] = 5.0;
    logits_odd[1 * v_odd + 10] = 5.0;
    logits_odd[2 * v_odd + 1] = 4.0;
    logits_odd[2 * v_odd + 16] = 3.0;
    logits_odd[2 * v_odd + 0] = 2.0;

    let mut logits_odd_bytes = Vec::with_capacity(logits_odd.len() * 4);
    for x in &logits_odd {
        logits_odd_bytes.extend_from_slice(&x.to_le_bytes());
    }
    let mut mem_odd = CpuExecMemory::new();
    mem_odd.set_bytes(0, logits_odd_bytes);
    mem_odd.set_bytes(1, vec![0u8; m * k * 2 * 4]);
    mem_odd.set_bytes(2, vec![0u8; m * k * 4]);
    mem_odd.set_bytes(ws_ord, vec![0u8; 64 * 1024]);

    let mut odd_params = base_params.clone();
    odd_params.u32_params.insert(1, v_odd as u32);
    for (k_idx, (kernel, spec)) in cpu_ks.iter().zip(cpu_ws.launch_specs.iter()).enumerate() {
        let layout = LaunchScratchLayout::from_dag_scratch_plan(
            &cpu_art.dag_scratch_plans()[spec.plan_index],
            spec.local_launch_idx,
            Some(ws_ord),
            spec.global_arena_base.clone(),
            spec.cta_privatization.clone(),
        )
        .expect("from_dag_scratch_plan")
        .with_intra_stage_allocations(&cpu_ws.intra_stage_allocations)
        .with_intra_stage_shared_allocations(k_idx, &cpu_ws.intra_stage_shared_allocations);
        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &format!("draft_top_k_odd_k{k_idx}"));
        lower_scheduled_kernel_with_scratch(&emitter, kernel, &cpu_ctx, Some(&layout))
            .unwrap_or_else(|e| panic!("CPU lower odd k{k_idx} failed: {e}"));
        let DispatchGrid::Direct([gx, gy, gz]) = kernel.grid() else {
            panic!("expected direct grid");
        };
        let eval_odd = |e: &SymExpr| -> u32 {
            fn ev(e: &SymExpr, m: i64, v: i64, k: i64) -> i64 {
                match e {
                    SymExpr::Const(c) => *c,
                    SymExpr::Extent { tensor: TensorId(0), axis: 0 } => m,
                    SymExpr::Extent { tensor: TensorId(0), axis: 1 } => v,
                    SymExpr::Extent { tensor: TensorId(1), axis: 0 } => m * k,
                    SymExpr::Extent { tensor: TensorId(1), axis: 1 } => 2,
                    SymExpr::Extent { tensor: TensorId(2), axis: 0 } => m,
                    SymExpr::Extent { tensor: TensorId(2), axis: 1 } => k,
                    SymExpr::Add(a, b) => ev(a, m, v, k) + ev(b, m, v, k),
                    SymExpr::Sub(a, b) => ev(a, m, v, k) - ev(b, m, v, k),
                    SymExpr::Mul(a, b) => ev(a, m, v, k) * ev(b, m, v, k),
                    SymExpr::CeilDiv(a, b) => {
                        let av = ev(a, m, v, k);
                        let bv = ev(b, m, v, k);
                        (av + bv - 1).div_euclid(bv)
                    }
                    other => panic!("unexpected sym: {other:?}"),
                }
            }
            ev(e, m as i64, v_odd as i64, k as i64) as u32
        };
        let grid = [eval_odd(gx), eval_odd(gy), eval_odd(gz)];
        for z in 0..grid[2] {
            for y in 0..grid[1] {
                for x in 0..grid[0] {
                    let mut p = odd_params.clone();
                    p.ctaid = [x, y, z];
                    emitter
                        .execute_active(&mut mem_odd, &p, kernel.block()[0] as usize)
                        .unwrap_or_else(|e| panic!("CPU exec odd k{k_idx} failed: {e}"));
                }
            }
        }
    }
    let cands_odd: Vec<i32> = mem_odd
        .bytes(1)
        .unwrap()
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let unaries_odd: Vec<f32> = mem_odd
        .bytes(2)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(cands_odd, vec![16, 0, 3, 0, 12, 0, 4, 0, 10, 0, 16, 0, 1, 0, 16, 0, 0, 0]);
    assert_eq!(unaries_odd, vec![9.5, 8.5, 7.5, 5.0, 5.0, 5.0, 4.0, 3.0, 2.0]);

    // 4. Exact NaN parity (`m7wdvp`): V = K = 1, logits = [NaN] must preserve
    //    `unary[0, 0].is_nan()` and `candidates[0] = (0, 0)`, matching
    //    `reduce(remaining, 0, max)` in `oracle.rs`.
    let m_nan = 1usize;
    let v_nan = 1usize;
    let k_nan = 1usize;
    let mut mem_nan = CpuExecMemory::new();
    mem_nan.set_bytes(0, f32::NAN.to_le_bytes().to_vec());
    mem_nan.set_bytes(1, vec![0u8; m_nan * k_nan * 2 * 4]);
    mem_nan.set_bytes(2, vec![0u8; m_nan * k_nan * 4]);
    mem_nan.set_bytes(ws_ord, vec![0u8; 64 * 1024]);
    let mut nan_params = CpuExecParams::default();
    nan_params.u32_params.insert(0, m_nan as u32);
    nan_params.u32_params.insert(1, v_nan as u32);
    nan_params.u32_params.insert(2, (m_nan * k_nan) as u32);
    nan_params.u32_params.insert(3, 2);
    nan_params.u32_params.insert(4, m_nan as u32);
    nan_params.u32_params.insert(5, k_nan as u32);
    for (k_idx, (kernel, spec)) in cpu_ks.iter().zip(cpu_ws.launch_specs.iter()).enumerate() {
        let layout = LaunchScratchLayout::from_dag_scratch_plan(
            &cpu_art.dag_scratch_plans()[spec.plan_index],
            spec.local_launch_idx,
            Some(ws_ord),
            spec.global_arena_base.clone(),
            spec.cta_privatization.clone(),
        )
        .expect("from_dag_scratch_plan")
        .with_intra_stage_allocations(&cpu_ws.intra_stage_allocations)
        .with_intra_stage_shared_allocations(k_idx, &cpu_ws.intra_stage_shared_allocations);
        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &format!("draft_top_k_nan_k{k_idx}"));
        lower_scheduled_kernel_with_scratch(&emitter, kernel, &cpu_ctx, Some(&layout))
            .unwrap_or_else(|e| panic!("CPU lower nan k{k_idx} failed: {e}"));
        let DispatchGrid::Direct([gx, gy, gz]) = kernel.grid() else {
            panic!("expected direct grid");
        };
        let eval_nan = |e: &SymExpr| -> u32 {
            fn ev(e: &SymExpr, m: i64, v: i64, k: i64) -> i64 {
                match e {
                    SymExpr::Const(c) => *c,
                    SymExpr::Extent { tensor: TensorId(0), axis: 0 } => m,
                    SymExpr::Extent { tensor: TensorId(0), axis: 1 } => v,
                    SymExpr::Extent { tensor: TensorId(1), axis: 0 } => m * k,
                    SymExpr::Extent { tensor: TensorId(1), axis: 1 } => 2,
                    SymExpr::Extent { tensor: TensorId(2), axis: 0 } => m,
                    SymExpr::Extent { tensor: TensorId(2), axis: 1 } => k,
                    SymExpr::Add(a, b) => ev(a, m, v, k) + ev(b, m, v, k),
                    SymExpr::Sub(a, b) => ev(a, m, v, k) - ev(b, m, v, k),
                    SymExpr::Mul(a, b) => ev(a, m, v, k) * ev(b, m, v, k),
                    SymExpr::CeilDiv(a, b) => {
                        let av = ev(a, m, v, k);
                        let bv = ev(b, m, v, k);
                        (av + bv - 1).div_euclid(bv)
                    }
                    other => panic!("unexpected sym: {other:?}"),
                }
            }
            ev(e, m_nan as i64, v_nan as i64, k_nan as i64) as u32
        };
        let grid = [eval_nan(gx), eval_nan(gy), eval_nan(gz)];
        for z in 0..grid[2] {
            for y in 0..grid[1] {
                for x in 0..grid[0] {
                    let mut p = nan_params.clone();
                    p.ctaid = [x, y, z];
                    emitter
                        .execute_active(&mut mem_nan, &p, kernel.block()[0] as usize)
                        .unwrap_or_else(|e| panic!("CPU exec nan k{k_idx} failed: {e}"));
                }
            }
        }
    }
    let cands_nan: Vec<i32> = mem_nan
        .bytes(1)
        .unwrap()
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let unaries_nan: Vec<f32> = mem_nan
        .bytes(2)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(cands_nan, vec![0, 0]);
    assert!(
        unaries_nan[0].is_nan(),
        "m7wdvp: V=K=1 logits=[NaN] must preserve NaN in unary[0, 0], got {:?}",
        unaries_nan
    );

    // 5. `mz5tq3 #1`: exact `reduce(max)` + `first_match` parity on `[NaN, -inf]`
    //    (must select token 1 with value `-inf`, NOT token 0) and `[-0.0, +0.0]`
    //    (must publish `maxNum(-0.0, +0.0) = +0.0` with sign bit 0 and first
    //    matching token 0).
    let run_edge_case = |label: &str, m_c: usize, v_c: usize, k_c: usize, vals: &[f32]| {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &x in vals {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        let mut mem_c = CpuExecMemory::new();
        mem_c.set_bytes(0, bytes);
        mem_c.set_bytes(1, vec![0u8; m_c * k_c * 2 * 4]);
        mem_c.set_bytes(2, vec![0u8; m_c * k_c * 4]);
        mem_c.set_bytes(ws_ord, vec![0u8; 64 * 1024]);
        let mut params_c = CpuExecParams::default();
        params_c.u32_params.insert(0, m_c as u32);
        params_c.u32_params.insert(1, v_c as u32);
        params_c.u32_params.insert(2, (m_c * k_c) as u32);
        params_c.u32_params.insert(3, 2);
        params_c.u32_params.insert(4, m_c as u32);
        params_c.u32_params.insert(5, k_c as u32);
        for (k_idx, (kernel, spec)) in cpu_ks.iter().zip(cpu_ws.launch_specs.iter()).enumerate() {
            let layout = LaunchScratchLayout::from_dag_scratch_plan(
                &cpu_art.dag_scratch_plans()[spec.plan_index],
                spec.local_launch_idx,
                Some(ws_ord),
                spec.global_arena_base.clone(),
                spec.cta_privatization.clone(),
            )
            .expect("from_dag_scratch_plan")
            .with_intra_stage_allocations(&cpu_ws.intra_stage_allocations)
            .with_intra_stage_shared_allocations(k_idx, &cpu_ws.intra_stage_shared_allocations);
            let emitter =
                CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &format!("draft_top_k_{label}_k{k_idx}"));
            lower_scheduled_kernel_with_scratch(&emitter, kernel, &cpu_ctx, Some(&layout))
                .unwrap_or_else(|e| panic!("CPU lower {label} k{k_idx} failed: {e}"));
            let DispatchGrid::Direct([gx, gy, gz]) = kernel.grid() else {
                panic!("expected direct grid");
            };
            let eval_c = |e: &SymExpr| -> u32 {
                fn ev(e: &SymExpr, m: i64, v: i64, k: i64) -> i64 {
                    match e {
                        SymExpr::Const(c) => *c,
                        SymExpr::Extent { tensor: TensorId(0), axis: 0 } => m,
                        SymExpr::Extent { tensor: TensorId(0), axis: 1 } => v,
                        SymExpr::Extent { tensor: TensorId(1), axis: 0 } => m * k,
                        SymExpr::Extent { tensor: TensorId(1), axis: 1 } => 2,
                        SymExpr::Extent { tensor: TensorId(2), axis: 0 } => m,
                        SymExpr::Extent { tensor: TensorId(2), axis: 1 } => k,
                        SymExpr::Add(a, b) => ev(a, m, v, k) + ev(b, m, v, k),
                        SymExpr::Sub(a, b) => ev(a, m, v, k) - ev(b, m, v, k),
                        SymExpr::Mul(a, b) => ev(a, m, v, k) * ev(b, m, v, k),
                        SymExpr::CeilDiv(a, b) => {
                            let av = ev(a, m, v, k);
                            let bv = ev(b, m, v, k);
                            (av + bv - 1).div_euclid(bv)
                        }
                        other => panic!("unexpected sym: {other:?}"),
                    }
                }
                ev(e, m_c as i64, v_c as i64, k_c as i64) as u32
            };
            let grid = [eval_c(gx), eval_c(gy), eval_c(gz)];
            for z in 0..grid[2] {
                for y in 0..grid[1] {
                    for x in 0..grid[0] {
                        let mut p = params_c.clone();
                        p.ctaid = [x, y, z];
                        emitter
                            .execute_active(&mut mem_c, &p, kernel.block()[0] as usize)
                            .unwrap_or_else(|e| panic!("CPU exec {label} k{k_idx} failed: {e}"));
                    }
                }
            }
        }
        let cands: Vec<i32> = mem_c
            .bytes(1)
            .unwrap()
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let unaries: Vec<f32> = mem_c
            .bytes(2)
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        (cands, unaries)
    };

    let (cands_nan_ninf, unaries_nan_ninf) =
        run_edge_case("nan_ninf", 1, 2, 1, &[f32::NAN, f32::NEG_INFINITY]);
    assert_eq!(
        cands_nan_ninf,
        vec![1, 0],
        "mz5tq3 #1: [NaN, -inf] must select token 1, got {:?}",
        cands_nan_ninf
    );
    assert_eq!(
        unaries_nan_ninf,
        vec![f32::NEG_INFINITY],
        "mz5tq3 #1: [NaN, -inf] must publish -inf, got {:?}",
        unaries_nan_ninf
    );

    let (cands_s0, unaries_s0) = run_edge_case("signed_zero", 1, 2, 1, &[-0.0f32, 0.0f32]);
    assert_eq!(
        cands_s0,
        vec![0, 0],
        "mz5tq3 #1: [-0.0, +0.0] must keep first matching token 0, got {:?}",
        cands_s0
    );
    assert_eq!(
        unaries_s0[0].to_bits(),
        0.0f32.to_bits(),
        "mz5tq3 #1: [-0.0, +0.0] must publish maxNum(+0.0) (0x00000000), got 0x{:08x}",
        unaries_s0[0].to_bits()
    );
}

#[test]
fn gated_delta_step_k1_tiles_1d_8192_across_256_threads_zero_barriers() {
    let module = load_corpus();
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == "gated_delta_step")
        .expect("gated_delta_step not found");
    let bindings = ElementBindings::new()
        .bind("A", dense(DType::BF16))
        .bind("RN", dense(DType::F32));
    let entry = module
        .entry(info.id, &bindings)
        .expect("failed to instantiate gated_delta_step");
    let statics: BTreeMap<String, u64> = [
        ("NK".to_string(), 16),
        ("NV".to_string(), 32),
        ("W".to_string(), 128),
        ("C".to_string(), 4),
    ]
    .into_iter()
    .collect();
    let prog = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics).unwrap();
    let (target, caps) = sm120_target();
    let artifact = schedule_program(&prog, &target, caps).expect("schedule_program failed");
    let ctx = build_lowering_ctx(&prog);

    let StepNode::Kernel(kernel) = &artifact.step_graph().nodes()[1] else {
        panic!("expected k1 to be a Kernel");
    };
    assert_eq!(kernel.block(), [256, 1, 1], "k1 must use 256 threads/CTA");
    assert_eq!(
        kernel.grid(),
        &DispatchGrid::Direct([
            SymExpr::CeilDiv(Box::new(SymExpr::Const(8192)), Box::new(SymExpr::Const(256))),
            SymExpr::Const(1),
            SymExpr::Const(1),
        ]),
        "k1 must tile 8192 channels into CeilDiv(8192, 256) = 32 CTAs"
    );
    assert!(
        kernel.coordinate_map().bindings.iter().any(|(_, b)| matches!(
            b,
            AxisBinding::CtaTiled {
                dim: GpuAxisDim::X,
                extent: SymExpr::Const(8192),
                tile_size: 256,
                ..
            }
        )),
        "k1 must bind its 8192-channel axis as CtaTiled(X, 256)"
    );

    let emitter = PtxEmitter::new(PtxArch::Sm120, "gated_delta_step_k1", ctx.direct_launch_abi());
    lower_scheduled_kernel(&emitter, kernel, &ctx).expect("PTX lower failed");
    let ptx = emitter.finish();
    assert_eq!(
        ptx.matches("bar.sync").count(),
        0,
        "1D thread-tiled k1 must emit zero bar.sync barriers"
    );

    // Also verify gated_delta_step k5 (4,096-CTA state update) uses 1-warp CTAs
    // (`block=[32, 1, 1]`) with ZERO `bar.sync` barriers.
    let StepNode::Kernel(k5) = &artifact.step_graph().nodes()[5] else {
        panic!("expected k5 to be a Kernel");
    };
    assert_eq!(k5.block(), [32, 1, 1], "k5 must use 1-warp [32,1,1] CTAs on 4096-CTA grid");
    let em5 = PtxEmitter::new(PtxArch::Sm120, "gated_delta_step_k5", ctx.direct_launch_abi());
    lower_scheduled_kernel(&em5, k5, &ctx).expect("PTX lower k5 failed");
    let ptx5 = em5.finish();
    assert_eq!(
        ptx5.matches("bar.sync").count(),
        0,
        "1-warp k5 must emit zero bar.sync barriers"
    );
}

/// `mvrdbs #5`: under `AdmitContract::Exact`, an all-NaN `draft_top_k` row with
/// multiple distinct quiet NaN payloads (`0x7fc0_0001`, `0x7fc0_0002`) must
/// canonicalize `unary[0, 0]` to canonical quiet NaN (`0x7fc0_0000`), matching
/// `reduce(logits, 0, max)` (`reference_math::minmax`), across both Stage 1
/// (intra-partition `lo + 1 < hi`) and Stage 2 (cross-partition merge), while a
/// single-element `[qnan_a]` row preserves its unary bits identically to a
/// 1-element `reduce(max)`.
#[test]
fn mvrdbs_5_draft_top_k_exact_all_nan_payload_canonicalization() {
    let module = load_corpus();
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == "draft_top_k")
        .expect("draft_top_k not found");
    let entry = module
        .entry(info.id, &ElementBindings::new())
        .expect("failed to instantiate draft_top_k");
    let prog = seismic_loop_ir::lift_entry(&entry, AdmitContract::Exact);

    let (mut cpu_target, cpu_caps) = sm120_target();
    cpu_target.max_threads_per_cta = 4;
    cpu_target.supported_subgroup_sizes = [4, 4];
    let cpu_art = schedule_program(&prog, &cpu_target, cpu_caps).expect("cpu exact schedule");
    let cpu_ks: Vec<_> = cpu_art
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|s| match s {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert_eq!(cpu_ks.len(), 2, "expected 2 kernels for Exact draft_top_k");
    let scratch_decls: Vec<_> = prog
        .tensors
        .iter()
        .filter(|t| t.role == TensorRole::Scratch)
        .collect();
    let mut cpu_ctx = LoweringContext::default().with_program(&prog);
    cpu_ctx.policy.admit = AdmitContract::Exact;
    let cpu_refs: Vec<(HashSet<seismic_loop_ir::ValId>, HashSet<TensorId>)> = vec![
        (HashSet::new(), [TensorId(0), TensorId(3)].into_iter().collect()),
        (HashSet::new(), [TensorId(1), TensorId(2), TensorId(3)].into_iter().collect()),
    ];
    let cpu_ws = plan_program_scratch_workspace(
        &prog,
        cpu_art.dag_scratch_plans(),
        &cpu_ks,
        &scratch_decls,
        &HashSet::new(),
        &cpu_refs,
    )
    .expect("cpu plan_program_scratch_workspace");

    let mut next_ord = 0usize;
    for decl in &prog.tensors {
        if decl.role != TensorRole::Scratch {
            cpu_ctx.abi.tensor_ordinals.insert(decl.id, next_ord);
            next_ord += 1;
        }
    }
    let ws_ord = next_ord;
    for decl in &prog.tensors {
        if decl.role == TensorRole::Scratch {
            cpu_ctx.abi.tensor_ordinals.insert(decl.id, ws_ord);
        }
    }
    let mut next_param = 0usize;
    for decl in &prog.tensors {
        if decl.role != TensorRole::Scratch {
            for ax in 0..decl.view.extents.len() {
                cpu_ctx.abi.extent_params.insert((decl.id, ax), next_param);
                next_param += 1;
            }
        }
    }

    let run_exact_bits = |label: &str, v_c: usize, bits_in: &[u32]| -> (Vec<i32>, Vec<u32>) {
        let m_c = 1usize;
        let k_c = 1usize;
        let mut bytes = Vec::with_capacity(bits_in.len() * 4);
        for &b in bits_in {
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, bytes);
        mem.set_bytes(1, vec![0u8; m_c * k_c * 2 * 4]);
        mem.set_bytes(2, vec![0u8; m_c * k_c * 4]);
        mem.set_bytes(ws_ord, vec![0u8; 64 * 1024]);
        let mut params = CpuExecParams::default();
        params.u32_params.insert(0, m_c as u32);
        params.u32_params.insert(1, v_c as u32);
        params.u32_params.insert(2, (m_c * k_c) as u32);
        params.u32_params.insert(3, 2);
        params.u32_params.insert(4, m_c as u32);
        params.u32_params.insert(5, k_c as u32);
        for (k_idx, (kernel, spec)) in cpu_ks.iter().zip(cpu_ws.launch_specs.iter()).enumerate() {
            let layout = LaunchScratchLayout::from_dag_scratch_plan(
                &cpu_art.dag_scratch_plans()[spec.plan_index],
                spec.local_launch_idx,
                Some(ws_ord),
                spec.global_arena_base.clone(),
                spec.cta_privatization.clone(),
            )
            .expect("from_dag_scratch_plan")
            .with_intra_stage_allocations(&cpu_ws.intra_stage_allocations)
            .with_intra_stage_shared_allocations(k_idx, &cpu_ws.intra_stage_shared_allocations);
            let emitter = CpuSimdEmitter::new(
                CpuIsa::ArmNeonSdot,
                &format!("draft_top_k_exact_{label}_k{k_idx}"),
            );
            lower_scheduled_kernel_with_scratch(&emitter, kernel, &cpu_ctx, Some(&layout))
                .unwrap_or_else(|e| panic!("CPU lower exact {label} k{k_idx} failed: {e}"));
            let DispatchGrid::Direct([gx, gy, gz]) = kernel.grid() else {
                panic!("expected direct grid");
            };
            let eval_c = |e: &SymExpr| -> u32 {
                fn ev(e: &SymExpr, m: i64, v: i64, k: i64) -> i64 {
                    match e {
                        SymExpr::Const(c) => *c,
                        SymExpr::Extent { tensor: TensorId(0), axis: 0 } => m,
                        SymExpr::Extent { tensor: TensorId(0), axis: 1 } => v,
                        SymExpr::Extent { tensor: TensorId(1), axis: 0 } => m * k,
                        SymExpr::Extent { tensor: TensorId(1), axis: 1 } => 2,
                        SymExpr::Extent { tensor: TensorId(2), axis: 0 } => m,
                        SymExpr::Extent { tensor: TensorId(2), axis: 1 } => k,
                        SymExpr::Add(a, b) => ev(a, m, v, k) + ev(b, m, v, k),
                        SymExpr::Sub(a, b) => ev(a, m, v, k) - ev(b, m, v, k),
                        SymExpr::Mul(a, b) => ev(a, m, v, k) * ev(b, m, v, k),
                        SymExpr::CeilDiv(a, b) => {
                            let av = ev(a, m, v, k);
                            let bv = ev(b, m, v, k);
                            (av + bv - 1).div_euclid(bv)
                        }
                        other => panic!("unexpected sym: {other:?}"),
                    }
                }
                ev(e, m_c as i64, v_c as i64, k_c as i64) as u32
            };
            let grid = [eval_c(gx), eval_c(gy), eval_c(gz)];
            for z in 0..grid[2] {
                for y in 0..grid[1] {
                    for x in 0..grid[0] {
                        let mut p = params.clone();
                        p.ctaid = [x, y, z];
                        emitter
                            .execute_active(&mut mem, &p, kernel.block()[0] as usize)
                            .unwrap_or_else(|e| panic!("CPU exec exact {label} k{k_idx} failed: {e}"));
                    }
                }
            }
        }
        let cands: Vec<i32> = mem
            .bytes(1)
            .unwrap()
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let unary_bits: Vec<u32> = mem
            .bytes(2)
            .unwrap()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        (cands, unary_bits)
    };

    let qnan_a = 0x7fc0_0001u32;
    let qnan_b = 0x7fc0_0002u32;
    let canonical_qnan = 0x7fc0_0000u32;

    // 1. Two distinct quiet NaN payloads across 2 partitions (V=2, chunk=1 -> Stage 2 merge):
    //    must canonicalize to `0x7fc0_0000`.
    let (cands_2, bits_2) = run_exact_bits("two_qnan_stage2", 2, &[qnan_a, qnan_b]);
    assert_eq!(cands_2, vec![0, 0]);
    assert_eq!(
        bits_2,
        vec![canonical_qnan],
        "mvrdbs #5: two-NaN reduction across partitions must canonicalize to 0x7fc0_0000, got {:08x?}",
        bits_2
    );

    // 2. Two distinct quiet NaN payloads within partitions (V=128, chunk=2 -> Stage 1 + Stage 2):
    //    must canonicalize to `0x7fc0_0000`.
    let mut vals_128 = Vec::with_capacity(128);
    for i in 0..128 {
        vals_128.push(if i % 2 == 0 { qnan_a } else { qnan_b });
    }
    let (cands_128, bits_128) = run_exact_bits("two_qnan_stage1", 128, &vals_128);
    assert_eq!(cands_128, vec![0, 0]);
    assert_eq!(
        bits_128,
        vec![canonical_qnan],
        "mvrdbs #5: two-NaN reduction within partitions must canonicalize to 0x7fc0_0000, got {:08x?}",
        bits_128
    );

    // 3. Single quiet NaN payload (V=1): 1-element `reduce(max)` never applies binary `max`,
    //    so its exact payload bits are preserved.
    let (cands_1, bits_1) = run_exact_bits("one_qnan", 1, &[qnan_a]);
    assert_eq!(cands_1, vec![0, 0]);
    assert_eq!(
        bits_1,
        vec![qnan_a],
        "mvrdbs #5: single-element NaN reduction must preserve input payload {:08x}, got {:08x?}",
        qnan_a,
        bits_1
    );
}
