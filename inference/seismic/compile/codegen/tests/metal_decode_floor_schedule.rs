//! Regression tests for generic Metal decode & prefill floor scheduling and lowering:
//!
//! 1. `Promoted2dWarpTiled`: 2D delegated launches with F32 reduction inner loops
//!    (e.g. `routed_gate_up`, `routed_down`) tile output `N` across `grid.x = CeilDiv(N, warps_per_cta)`
//!    with `outer_1` on `grid.y` and `outer_0` on `grid.z`, reducing the inner K-loop
//!    warp-cooperatively via `simd_shuffle_xor` (zero divergent `threadgroup_barrier`s).
//! 2. `Outer2dCtaCoop` for `outer_1 == Const(1)` (M = 1 decode): kernels like
//!    `block_attn_res_mix_norm`, `message_gate_mix_norm`, and `rms_concat` run
//!    CTA-cooperatively (`block = [128, 1, 1]`, `simd_shuffle_xor`) instead of
//!    serializing onto `block = [1, 1, 1]` or `simd = 0`.
//! 3. `Tiled1dLeaf` & `Tiled2dLeaf` for small/non-coop inner loops:
//!    `short_conv_rows`, `causal_short_conv`, and `progressive_view` (`readout_*_rows`)
//!    tile 1 thread per output element with zero `threadgroup_barrier`s instead of
//!    launching 128–512 cooperating threads per element.
//! 4. `Outer2dFrom1dDelegated`: 1D outer parallel loops wrapping a scalar preamble
//!    and a single inner parallel CTA-coop axis (e.g. `attention_rel_bias`) promote
//!    to `[inner_ext, outer_0, 1]` instead of stranding `M = 1` on a single CTA.

use std::collections::BTreeMap;
use std::path::PathBuf;

use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_lang::checked::{CheckedModule, SourceSet};
use seismic_lang::entry::ElementBindings;
use seismic_lang::registry::{dense, representation};
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;
use seismic_loop_ir::lift::try_lift_entry_with_statics;
use seismic_loop_ir::{AdmitContract, RegionParam, SymExpr};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, TargetCapabilities};
use seismic_schedule::{
    schedule_program, AxisBinding, DispatchGrid, ScheduledKernel, StepNode, TargetContext,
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

fn m5_pro_target() -> TargetContext {
    TargetContext {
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
    }
}

fn m5_pro_caps(batch_m: u32) -> TargetCapabilities {
    TargetCapabilities {
        backend: BackendTarget::Metal {
            gpu_family: 10,
            has_simdgroup_matrix: true,
            has_nax_int8: true,
            has_bf16: true,
        },
        batch_m,
    }
}

fn compile_metal_entry(
    module: &CheckedModule,
    name: &str,
    w_repr_name: &str,
    a_dtype: DType,
    statics: &[(&str, i64)],
) -> Vec<(ScheduledKernel, String)> {
    let info = module
        .entries()
        .into_iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("missing entry {name}"));
    let w_repr = representation(w_repr_name).unwrap_or_else(|| dense(a_dtype));
    let a_repr = dense(a_dtype);
    let f32_repr = dense(DType::F32);

    let mut bindings = ElementBindings::new();
    for p in &info.element_parameters {
        let repr = match p.as_str() {
            "W" | "W0" | "W1" | "W2" | "W3" | "GW" | "UW" | "DW" | "BW" | "CW" | "XW"
            | "EGW" | "EUW" | "EDW" | "QW" | "KW" | "VW" | "OW" | "RW" | "LW" => w_repr,
            "R" => f32_repr,
            _ => a_repr,
        };
        bindings = bindings.bind(p.as_str(), repr);
    }
    let entry = module.entry(info.id, &bindings).unwrap();
    let static_map: BTreeMap<String, u64> = statics
        .iter()
        .map(|(k, v)| (k.to_string(), *v as u64))
        .collect();
    let program = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &static_map).unwrap();
    let scheduled = schedule_program(&program, &m5_pro_target(), m5_pro_caps(1))
        .unwrap_or_else(|e| panic!("schedule {name} failed: {e:?}"));

    let mut ctx = LoweringContext::default().with_program(&program);
    let mut next_w = 0usize;
    for p in &program.params {
        if let RegionParam::Scalar(vid, _) = *p {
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
        ctx.abi.tensor_origin_aligned_16b.insert(decl.id);
        ctx.abi.slab_rows_words.entry(decl.id).or_insert_with(|| {
            let w = next_w;
            next_w += 1;
            w
        });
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

    let mut out = Vec::new();
    for (i, node) in scheduled.step_graph().nodes().iter().enumerate() {
        if let StepNode::Kernel(k) = node {
            let emitter =
                MslEmitter::new(MslVersion::Metal4_0, &format!("{name}_k{i}"), abi);
            lower_scheduled_kernel(&emitter, k, &ctx)
                .unwrap_or_else(|e| panic!("lower {name}_k{i} failed: {e}"));
            out.push((k.clone(), emitter.finish()));
        }
    }
    out
}

#[test]
fn metal_decode_floor_passes_distribute_routed_mix_norm_short_conv_and_progressive() {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap()
        .module;

    // 1. routed_gate_up (NVFP4, dynamic M, static K=8, F=1152, H=2304 — matches real engine!):
    //    k1 must tile F across grid.x with 8 warps/CTA, zero threadgroup_barriers, and simd_shuffle_xor.
    let rgu = compile_metal_entry(
        &module,
        "routed_gate_up",
        "nvfp4g16@rows32",
        DType::BF16,
        &[
            ("H", 2304),
            ("E", 128),
            ("K", 8),
            ("F", 1152),
            ("GS", 0),
            ("US", 0),
            ("XS", 0),
            ("TR", 0),
            ("LB", 0),
        ],
    );
    let (rgu_k1, rgu_msl) = &rgu[1];
    assert!(
        matches!(
            rgu_k1.grid(),
            DispatchGrid::Direct([
                SymExpr::CeilDiv(n, d),
                SymExpr::Const(8),
                _,
            ]) if **n == SymExpr::Const(1152) && **d == SymExpr::Const(8)
        ),
        "routed_gate_up k1 (dynamic M) must tile F across grid.x, got {:?}",
        rgu_k1.grid()
    );
    assert_eq!(rgu_k1.block(), [256, 1, 1]);
    assert!(rgu_msl.contains("simd_shuffle_xor"), "routed_gate_up k1 must use warp simd_shuffle_xor");
    assert!(
        !rgu_msl.contains("threadgroup_barrier"),
        "routed_gate_up k1 must not emit threadgroup_barrier inside WarpTiled body"
    );

    // 2. routed_down (NVFP4, dynamic M, static K=8, H=2304, F=1152 — matches real engine!):
    //    k0 must tile H across grid.x with 8 warps/CTA + simd_shuffle_xor; k1 must be Tiled2dLeaf.
    let rd = compile_metal_entry(
        &module,
        "routed_down",
        "nvfp4g16@rows32",
        DType::BF16,
        &[
            ("H", 2304),
            ("E", 128),
            ("K", 8),
            ("F", 1152),
            ("XS", 0),
            ("TR", 0),
        ],
    );
    let (rd_k0, rd_k0_msl) = &rd[0];
    assert!(
        matches!(
            rd_k0.grid(),
            DispatchGrid::Direct([
                SymExpr::CeilDiv(n, d),
                SymExpr::Const(8),
                _,
            ]) if **n == SymExpr::Const(2304) && **d == SymExpr::Const(8)
        ),
        "routed_down k0 (dynamic M) must tile H across grid.x, got {:?}",
        rd_k0.grid()
    );
    assert_eq!(rd_k0.block(), [256, 1, 1]);
    assert!(rd_k0_msl.contains("simd_shuffle_xor"), "routed_down k0 must use warp simd_shuffle_xor");
    let (rd_k1, rd_k1_msl) = &rd[1];
    assert!(
        matches!(
            rd_k1.grid(),
            DispatchGrid::Direct([
                SymExpr::CeilDiv(n, d),
                _,
                SymExpr::Const(1),
            ]) if **n == SymExpr::Const(2304) && **d == SymExpr::Const(256)
        ),
        "routed_down k1 must tile H across threads, got {:?}",
        rd_k1.grid()
    );
    assert!(!rd_k1_msl.contains("threadgroup_barrier"));

    // 3. block_attn_res_mix_norm, message_gate_mix_norm, rms_concat (M=1 decode):
    //    all must run CTA-cooperatively (block = [128, 1, 1], simd_shuffle_xor), never [1, 1, 1].
    let barn = compile_metal_entry(
        &module,
        "block_attn_res_mix_norm",
        "nvfp4g16@rows32",
        DType::BF16,
        &[("S", 8), ("M", 1), ("H", 2304), ("Q", 1), ("NG", 1)],
    );
    assert_eq!(barn[0].0.block(), [128, 1, 1]);
    assert!(barn[0].1.contains("simd_shuffle_xor"));

    let mgmn = compile_metal_entry(
        &module,
        "message_gate_mix_norm",
        "nvfp4g16@rows32",
        DType::BF16,
        &[("M", 1), ("Q", 1), ("H", 2304)],
    );
    assert_eq!(mgmn[0].0.block(), [128, 1, 1]);
    assert!(mgmn[0].1.contains("simd_shuffle_xor"));

    let rc = compile_metal_entry(
        &module,
        "rms_concat",
        "nvfp4g16@rows32",
        DType::BF16,
        &[("QA", 1), ("Q", 3), ("M", 1), ("H", 2304)],
    );
    assert_eq!(rc[0].0.block(), [128, 1, 1]);
    assert!(rc[0].1.contains("simd_shuffle_xor"));

    // 4. short_conv_rows & causal_short_conv (C=3..4):
    //    k1 must be Tiled1dLeaf ([CeilDiv(CH, 256), 1, 1], block=[256,1,1], 0 barriers).
    let scr = compile_metal_entry(
        &module,
        "short_conv_rows",
        "q8g32s@rows16",
        DType::BF16,
        &[("M", 1), ("B", 1), ("S", 1), ("CH", 2048), ("C", 3), ("T", 0)],
    );
    assert_eq!(
        scr[1].0.grid(),
        &DispatchGrid::Direct([
            SymExpr::CeilDiv(Box::new(SymExpr::Const(2048)), Box::new(SymExpr::Const(256))),
            SymExpr::Const(1),
            SymExpr::Const(1),
        ])
    );
    assert_eq!(scr[1].0.block(), [256, 1, 1]);
    assert!(!scr[1].1.contains("threadgroup_barrier"));

    let csc = compile_metal_entry(
        &module,
        "causal_short_conv",
        "nvfp4g16@rows32",
        DType::BF16,
        &[("M", 1), ("B", 1), ("S", 1), ("CH", 2304), ("C", 4), ("T", 0), ("HD", 0)],
    );
    assert_eq!(
        csc[1].0.grid(),
        &DispatchGrid::Direct([
            SymExpr::CeilDiv(Box::new(SymExpr::Const(2304)), Box::new(SymExpr::Const(256))),
            SymExpr::Const(1),
            SymExpr::Const(1),
        ])
    );
    assert_eq!(csc[1].0.block(), [256, 1, 1]);
    assert!(!csc[1].1.contains("threadgroup_barrier"));

    // 5. readout_refine_rows:
    //    `progressive_view` (`view[V, D]`) must be completely deforested away (no
    //    `CeilDiv(D, 256) x V` materialized-view launch) and the post-mask pushed down.
    let rrr = compile_metal_entry(
        &module,
        "readout_refine_rows",
        "q8g32s@rows16",
        DType::BF16,
        &[("O", 1)],
    );
    assert!(
        rrr.iter().all(|(launch, _)| !matches!(
            launch.grid(),
            DispatchGrid::Direct([SymExpr::CeilDiv(_, d), y, SymExpr::Const(1)])
                if **d == SymExpr::Const(256) && *y != SymExpr::Const(1)
        )),
        "readout_refine_rows must deforest progressive_view instead of materializing [V, D], got grids: {:?}",
        rrr.iter().map(|(l, _)| l.grid()).collect::<Vec<_>>()
    );

    // 6. attention_rel_bias k0 (M=1):
    //    must promote kv_head onto grid.x instead of stranding on [1, 1, 1].
    let arb = compile_metal_entry(
        &module,
        "attention_rel_bias",
        "nvfp4g16@rows32",
        DType::BF16,
        &[("M", 1)],
    );
    assert!(
        !matches!(
            arb[0].0.grid(),
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)])
        ),
        "attention_rel_bias k0 must promote kv_head to multi-CTA grid, got {:?}",
        arb[0].0.grid()
    );
    assert_eq!(arb[0].0.block(), [128, 1, 1]);
}

#[test]
fn routed_down_promoted_2d_warp_tiled_keeps_cross_axis_scratch_producer_thread_strided() {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap()
        .module;

    // Regression guard: when `H == F` (e.g. `H = 64, F = 64`), the `down_row`
    // producer loop (`for feature in 0..F`) shares extent `64` with the
    // reduction loop (`for column in 0..H`), but `down_row` is read across all
    // `feature` indices inside `column`. `Promoted2dWarpTiled` must keep the
    // cross-axis scratch producer `ThreadStrided` (CTA-full fill + barrier)
    // while warp-tiling only `column`.
    for (h, f) in [(64i64, 64i64), (2304i64, 1152i64)] {
        let rd = compile_metal_entry(
            &module,
            "routed_down",
            "nvfp4g16@rows32",
            DType::BF16,
            &[("H", h), ("E", 8), ("K", 4), ("F", f), ("XS", 0), ("TR", 0)],
        );
        let (k0, k0_msl) = &rd[0];
        let bindings = &k0.coordinate_map().bindings;
        let thread_strided_count = bindings
            .iter()
            .filter(|(_, b)| matches!(b, AxisBinding::ThreadStrided { .. }))
            .count();
        let warp_tiled_count = bindings
            .iter()
            .filter(|(_, b)| matches!(b, AxisBinding::WarpTiled { .. }))
            .count();
        assert_eq!(
            thread_strided_count, 1,
            "routed_down (H={h}, F={f}) k0 must bind down_row fill as ThreadStrided, got {bindings:?}"
        );
        assert_eq!(
            warp_tiled_count, 1,
            "routed_down (H={h}, F={f}) k0 must bind only column reduction as WarpTiled, got {bindings:?}"
        );
        assert!(
            k0_msl.contains("threadgroup_barrier"),
            "routed_down (H={h}, F={f}) k0 must synchronize ThreadStrided down_row fill before WarpTiled reduction"
        );
        assert!(
            k0_msl.contains("simd_shuffle_xor"),
            "routed_down (H={h}, F={f}) k0 must warp-reduce inner feature loop via simd_shuffle_xor"
        );
    }
}

#[test]
fn metal_decode_and_prefill_floor_dynamic_shapes_and_routed_experts_warp_coop() {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap()
        .module;

    // 1. causal_short_conv with dynamic shapes (statics = &[], matching runtime):
    //    k1 must still hit Tiled1dLeaf ([CeilDiv(CH, 256), 1, 1], block=[256,1,1], 0 barriers).
    let csc = compile_metal_entry(&module, "causal_short_conv", "nvfp4g16@rows32", DType::BF16, &[]);
    assert!(
        matches!(
            csc[1].0.grid(),
            DispatchGrid::Direct([SymExpr::CeilDiv(_, d), SymExpr::Const(1), SymExpr::Const(1)])
                if **d == SymExpr::Const(256)
        ),
        "dynamic causal_short_conv k1 must use Tiled1dLeaf, got {:?}",
        csc[1].0.grid()
    );
    assert_eq!(csc[1].0.block(), [256, 1, 1]);
    assert!(!csc[1].1.contains("threadgroup_barrier"));

    // 2. rms_concat with dynamic shapes (statics = &[], matching runtime):
    //    must use Outer2dCtaCoop (block=[128,1,1], simd_shuffle_xor, <= 1 mem_device barrier).
    let rc = compile_metal_entry(&module, "rms_concat", "nvfp4g16@rows32", DType::BF16, &[]);
    assert_eq!(rc[0].0.block(), [128, 1, 1]);
    assert!(rc[0].1.contains("simd_shuffle_xor"));
    let rc_dev_barriers = rc[0].1.matches("mem_flags::mem_device").count();
    assert!(
        rc_dev_barriers <= 1,
        "dynamic rms_concat must emit <= 1 mem_device barrier (both loops CTA-coop), got {rc_dev_barriers}"
    );

    // 3. message_gate_mix_norm with dynamic shapes:
    //    outer `for h in 0..H` (disjoint store `y[h]` + `sq` carry reduction) must run
    //    CTA-cooperatively with <= 2 mem_device barriers (never barrier-per-h).
    let mgmn = compile_metal_entry(
        &module,
        "message_gate_mix_norm",
        "nvfp4g16@rows32",
        DType::BF16,
        &[],
    );
    assert_eq!(mgmn[0].0.block(), [128, 1, 1]);
    assert!(mgmn[0].1.contains("simd_shuffle_xor"));
    let mgmn_dev_barriers = mgmn[0].1.matches("mem_flags::mem_device").count();
    assert!(
        mgmn_dev_barriers <= 2,
        "dynamic message_gate_mix_norm must emit <= 2 mem_device barriers, got {mgmn_dev_barriers}"
    );

    // 4. block_attn_res_mix_norm with dynamic shapes:
    //    second `for h in 0..H` (`mixed[h]` + `sq_out`) must run CTA-cooperatively with
    //    <= 8 mem_device barriers total.
    let barn = compile_metal_entry(
        &module,
        "block_attn_res_mix_norm",
        "nvfp4g16@rows32",
        DType::BF16,
        &[],
    );
    assert_eq!(barn[0].0.block(), [128, 1, 1]);
    assert!(barn[0].1.contains("simd_shuffle_xor"));
    let barn_dev_barriers = barn[0].1.matches("mem_flags::mem_device").count();
    assert!(
        barn_dev_barriers <= 8,
        "dynamic block_attn_res_mix_norm must emit <= 8 mem_device barriers, got {barn_dev_barriers}"
    );

    // 5. routed_experts k2 (prefill MoE GEMM):
    //    must run CTA-cooperatively (block=[128,1,1]) with warp-cooperative simd_shuffle_xor
    //    instead of serializing on block=[1,1,1].
    let re = compile_metal_entry(
        &module,
        "routed_experts",
        "nvfp4g16@rows32",
        DType::BF16,
        &[
            ("H", 2304),
            ("F", 1152),
            ("T", 32),
            ("GS", 0),
            ("US", 0),
            ("LB", 0),
        ],
    );
    let (re_k2, re_k2_msl) = re.last().unwrap();
    assert_eq!(re_k2.block(), [128, 1, 1]);
    assert!(
        re_k2_msl.contains("simd_shuffle_xor"),
        "routed_experts k2 must use warp-cooperative simd_shuffle_xor"
    );
}

#[test]
fn nvfp4_routed_kernels_emit_block_strided_swar_vector_loads_and_hoisted_scales() {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap()
        .module;

    // 1. routed_gate_up k1 (NVFP4, dynamic M, static H=2304, F=1152, K=8)
    let rgu = compile_metal_entry(
        &module,
        "routed_gate_up",
        "nvfp4g16@rows32",
        DType::BF16,
        &[
            ("H", 2304),
            ("E", 128),
            ("K", 8),
            ("F", 1152),
            ("GS", 0),
            ("US", 0),
            ("XS", 0),
            ("TR", 0),
            ("LB", 0),
        ],
    );
    let rgu_msl = &rgu[1].1;

    // 2. routed_down k0 (NVFP4, dynamic M, static H=2304, F=1152, K=8)
    let rd = compile_metal_entry(
        &module,
        "routed_down",
        "nvfp4g16@rows32",
        DType::BF16,
        &[
            ("H", 2304),
            ("E", 128),
            ("K", 8),
            ("F", 1152),
            ("XS", 0),
            ("TR", 0),
        ],
    );
    let rd_msl = &rd[0].1;

    // 3. routed_experts k2 (NVFP4 prefill, static H=2304, F=1152, T=32)
    let re = compile_metal_entry(
        &module,
        "routed_experts",
        "nvfp4g16@rows32",
        DType::BF16,
        &[
            ("H", 2304),
            ("F", 1152),
            ("T", 32),
            ("GS", 0),
            ("US", 0),
            ("LB", 0),
        ],
    );
    let re_msl = &re.last().unwrap().1;

    for (label, msl, expected_v2_min, expected_u8_max) in [
        ("routed_gate_up_k1", rgu_msl.as_str(), 4usize, 4usize),
        ("routed_down_k0", rd_msl.as_str(), 2usize, 2usize),
        ("routed_experts_k2", re_msl.as_str(), 6usize, 6usize),
    ] {
        let v2_loads = msl.matches("uint2*>").count();
        let v4_loads = msl.matches("uint4*>").count();
        let u8_loads = msl.matches("uint8_t*>").count();
        assert!(
            v2_loads >= expected_v2_min,
            "{label} must emit vectorized 64-bit `uint2` NVFP4 block loads (>= {expected_v2_min}), got {v2_loads}:\n{msl}"
        );
        assert!(
            v4_loads >= expected_v2_min * 4,
            "{label} must emit vectorized 128-bit `uint4` F32 activation loads (>= {}), got {v4_loads}",
            expected_v2_min * 4
        );
        assert!(
            u8_loads <= expected_u8_max,
            "{label} must hoist scale byte loads once per 16-elem block (<= {expected_u8_max} `uint8_t*` loads total), got {u8_loads}"
        );
        assert!(
            msl.contains("seismic_e2m1_f32_lut["),
            "{label} must use constant E2M1 LUT decode on Metal"
        );
    }
}

#[test]
fn readout_progressive_deforestation_and_mask_pushdown_metal_schedule() {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap()
        .module;

    for (name, statics) in [
        ("readout_top_rows", &[][..]),
        ("readout_refine_rows", &[("O", 1)][..]),
        ("readout_exact_rows", &[("O", 1)][..]),
    ] {
        let kernels = compile_metal_entry(&module, name, "q8g32s@rows16", DType::BF16, statics);
        eprintln!("=== {name} ({} Metal kernels) ===", kernels.len());
        for (idx, (launch, msl)) in kernels.iter().enumerate() {
            let barriers = msl.matches("threadgroup_barrier").count();
            let has_simd_sum = msl.contains("simd_sum") || msl.contains("simd_shuffle_xor");
            eprintln!(
                "  k{idx}: grid={:?} block={:?} barriers={barriers} simd_reduce={has_simd_sum} len={}",
                launch.grid(),
                launch.block(),
                msl.len()
            );
        }
        assert!(!kernels.is_empty(), "{name} must compile to Metal kernels");
        // Verify no kernel has the materialized 2D `progressive_view` grid
        // `[CeilDiv(D, 256), V, 1]` (note `gumbel_rows` uses `[CeilDiv(V, 256), O, 1]`).
        let v_ext = match name {
            "readout_top_rows" => SymExpr::Extent {
                tensor: seismic_loop_ir::TensorId(2),
                axis: 0,
            },
            _ => SymExpr::Extent {
                tensor: seismic_loop_ir::TensorId(1),
                axis: 0,
            },
        };
        for (idx, (launch, _)) in kernels.iter().enumerate() {
            let is_progressive_view_grid = matches!(
                launch.grid(),
                DispatchGrid::Direct([SymExpr::CeilDiv(_, d), y, SymExpr::Const(1)])
                    if **d == SymExpr::Const(256) && *y == v_ext
            );
            assert!(
                !is_progressive_view_grid,
                "{name} k{idx} still has a materialized progressive_view grid: {:?}",
                launch.grid()
            );
        }
        // Verify the fused linear+progressive_view kernel uses warp-tiled SIMD
        // reduction (`grid.x = CeilDiv(v_ext, Const(tile_n))`, `tile_n >= 4`,
        // zero `threadgroup_barrier`, and warp `simd_sum`/`simd_shuffle_xor`).
        assert!(
            kernels.iter().any(|(launch, msl)| {
                let warp_tiled_v_grid = matches!(
                    launch.grid(),
                    DispatchGrid::Direct([SymExpr::CeilDiv(num, den), _, _])
                        if **num == v_ext
                            && matches!(**den, SymExpr::Const(tile_n) if tile_n >= 4)
                );
                let barriers = msl.matches("threadgroup_barrier").count();
                let has_simd_reduce =
                    msl.contains("simd_sum") || msl.contains("simd_shuffle_xor");
                warp_tiled_v_grid && barriers == 0 && has_simd_reduce
            }),
            "{name} must schedule fused linear+progressive_view as a warp-tiled V-parallel SIMD reduction with 0 barriers"
        );
    }
}

#[test]
fn p22_metal_floor_scopes_system_coherence_and_enables_mrw_for_dynamic_grouped_and_dense_gemv() {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap()
        .module;

    // 1. Dynamic-shape grouped `project_rows` (`nvfp4g16@rows32`, statics = &[]):
    //    Metal has full 32-bit grid.z, so dynamic G must still attach MultiRowWarpMapping
    //    (`block = [128, 1, 1]`, `tile_n = 16`, `rows_per_warp = 4`, zero barriers).
    let pr_dyn = compile_metal_entry(&module, "project_rows", "nvfp4g16@rows32", DType::BF16, &[]);
    let (pr_k1, pr_k1_msl) = &pr_dyn[1];
    assert_eq!(pr_k1.block(), [128, 1, 1]);
    let pr_mrw = pr_k1
        .multi_row_warp_mapping()
        .expect("dynamic project_rows k1 must attach MultiRowWarpMapping on Metal");
    assert_eq!(pr_mrw.tile_n, 16);
    assert_eq!(pr_mrw.rows_per_warp, 4);
    assert!(pr_k1_msl.contains("simd_shuffle_xor"));
    assert!(!pr_k1_msl.contains("threadgroup_barrier"));

    // 2. Dense BF16 `readout_head_rows` (`V=200058, D=2304`) & `project_rows` (`bf16`):
    //    must attach MultiRowWarpMapping (`grid.x = CeilDiv(V, 16)`, `block = [128, 1, 1]`,
    //    zero barriers, warp simd_shuffle_xor) instead of 200058x512 CTA reductions.
    let rhr_bf16 = compile_metal_entry(
        &module,
        "readout_head_rows",
        "bf16",
        DType::BF16,
        &[("V", 200058), ("D", 2304), ("PT", 1), ("NM", 2304), ("WS", 0)],
    );
    let (rhr_k1, rhr_k1_msl) = &rhr_bf16[1];
    assert_eq!(rhr_k1.block(), [128, 1, 1]);
    let rhr_mrw = rhr_k1
        .multi_row_warp_mapping()
        .expect("dense BF16 readout_head_rows k1 must attach MultiRowWarpMapping");
    assert_eq!(rhr_mrw.tile_n, 16);
    assert_eq!(rhr_mrw.rows_per_warp, 4);
    assert!(rhr_k1_msl.contains("simd_shuffle_xor"));
    assert!(!rhr_k1_msl.contains("threadgroup_barrier"));

    // 2b. `project_segments` with `K == N0 == N1` (`2304 == 2304`, `nvfp4g16@rows32`):
    //     must NOT inline `rows = source` prologue into the contraction launch, so
    //     BOTH the fused `(w0, w1)` launch and `w2` launch attach MultiRowWarpMapping
    //     (`block = [128, 1, 1]`, `tile_n = 16`, `rows_per_warp = 4`, zero barriers).
    let ps = compile_metal_entry(
        &module,
        "project_segments",
        "nvfp4g16@rows32",
        DType::BF16,
        &[
            ("K", 2304),
            ("N0", 2304),
            ("N1", 2304),
            ("N2", 512),
            ("N3", 0),
            ("WS0", 1),
            ("WS1", 1),
            ("WS2", 1),
            ("WS3", 0),
            ("WB0", 0),
            ("WB1", 0),
            ("WB2", 0),
            ("WB3", 0),
        ],
    );
    let ps_contracts: Vec<_> = ps
        .iter()
        .filter(|(k, _)| {
            k.graph()
                .nodes
                .iter()
                .any(|n| matches!(n.kind, seismic_schedule::ScheduledNodeKind::Contract { .. }))
        })
        .collect();
    assert_eq!(ps_contracts.len(), 2, "expected 2 contraction launches (w0+w1 fused, w2)");
    for (ci, (k, msl)) in ps_contracts.iter().enumerate() {
        assert_eq!(k.block(), [128, 1, 1], "project_segments contract {ci} must use 128 threads");
        let mrw = k
            .multi_row_warp_mapping()
            .unwrap_or_else(|| panic!("project_segments contract {ci} must attach MRW"));
        assert_eq!(mrw.tile_n, 16);
        assert_eq!(mrw.rows_per_warp, 4);
        assert!(msl.contains("simd_shuffle_xor"));
        assert!(!msl.contains("threadgroup_barrier"));
    }

    // 3. Per-buffer `coherent(system)` scoping on `routed_experts` k2 with `record_port_tensors`:
    //    `records_*` and `map` are `coherent(system)`, while resident NVFP4 weights (`expert_*`)
    //    and activations (`gate_rows`/`up_rows`/`down_row`) stay ordinary cached `device const`.
    let info = module
        .entries()
        .into_iter()
        .find(|e| e.name == "routed_experts")
        .unwrap();
    let w_repr = representation("nvfp4g16@rows32").unwrap();
    let a_repr = dense(DType::BF16);
    let mut bindings = ElementBindings::new();
    for p in &info.element_parameters {
        let repr = match p.as_str() {
            "EGW" | "EUW" | "EDW" => w_repr,
            _ => a_repr,
        };
        bindings = bindings.bind(p.as_str(), repr);
    }
    let entry = module.entry(info.id, &bindings).unwrap();
    let statics: BTreeMap<String, u64> = [
        ("H", 2304u64),
        ("F", 1152),
        ("T", 32),
        ("GS", 0),
        ("US", 0),
        ("LB", 0),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    let program = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics).unwrap();
    let scheduled = schedule_program(&program, &m5_pro_target(), m5_pro_caps(1)).unwrap();
    let mut ctx = LoweringContext::default().with_program(&program);
    let mut next_w = 0usize;
    for p in &program.params {
        if let RegionParam::Scalar(vid, _) = *p {
            ctx.abi.param_words.entry(vid).or_insert_with(|| {
                let w = next_w;
                next_w += 1;
                w
            });
        }
    }
    next_w = next_w.max(100);
    // Mark `records_gate`, `records_up`, `records_down` (params 11, 12, 13) as record_port_tensors
    // (never slab_rows_words, matching compile_bridge.rs).
    let mut tensor_params = Vec::new();
    for p in &program.params {
        if let RegionParam::Tensor(tid) = *p {
            tensor_params.push(tid);
        }
    }
    for &tid in &tensor_params[11..14] {
        ctx.abi.record_port_tensors.insert(tid);
    }
    for (ord, decl) in program.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        ctx.abi.tensor_origin_aligned_16b.insert(decl.id);
        if !ctx.abi.record_port_tensors.contains(&decl.id) {
            ctx.abi.slab_rows_words.entry(decl.id).or_insert_with(|| {
                let w = next_w;
                next_w += 1;
                w
            });
        }
        for ax in 0..decl.view.extents.len() {
            ctx.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                let w = next_w;
                next_w += 1;
                w
            });
        }
    }
    let k2 = scheduled
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .last()
        .unwrap();
    let abi = seismic_codegen::DirectLaunchAbi {
        buffer_count: program.tensors.len().max(1),
        word_count: next_w,
    };
    let emitter = MslEmitter::new(MslVersion::Metal4_0, "routed_experts_k2_scoped", abi);
    lower_scheduled_kernel(&emitter, k2, &ctx).unwrap();
    let msl = emitter.finish();

    assert!(
        msl.contains("const volatile coherent(system) device uint2*>"),
        "record-port streamed NVFP4 weight loads must remain volatile coherent(system)"
    );
    assert!(
        msl.contains("*reinterpret_cast<device const uint2*>"),
        "resident NVFP4 weight loads must use ordinary cached `device const uint2*`, not coherent(system)"
    );
    assert!(
        msl.contains("*reinterpret_cast<device const uint4*>"),
        "activation loads must use ordinary cached `device const uint4*`, not coherent(system)"
    );
}
