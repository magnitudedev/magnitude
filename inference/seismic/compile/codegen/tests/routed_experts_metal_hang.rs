//! Regression tests for the Metal GPU hang in `routed_experts`
//! (`EGW=nvfp4g16@rows32, EUW=nvfp4g16@rows32, EDW=nvfp4g16@rows32, A=bf16`,
//! `M = 17..129`).
//!
//! Root cause:
//! 1. `routed_experts` declares its per-row scratch tensors (`gate`, `up`,
//!    `product`, `down_row`) at function scope and reads `map` via read-only
//!    `load_acquire_u64` (`held()`). `analyze_parallel_loops` previously rejected
//!    both patterns, serializing the entire `(B, T)` expert GEMM onto a single
//!    GPU thread (`grid = [1, 1, 1]`, `if (tid_x == 0)`). Once system-coherent
//!    `volatile coherent(system)` byte loads were emitted for record-port
//!    kernels, that single-thread serial loop exceeded the Metal GPU watchdog.
//! 2. With dead-on-entry hoisted scratch analysis, read-only `LoadAcquireU64`
//!    handling, and 2D scalar-prefix grid recognition, `routed_experts` and
//!    `routed_experts_up` parallelize cleanly across `[T, B, 1]` CTAs with
//!    `PerCta` scratch privatization and zero divergent `threadgroup_barrier`s.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{LoweringContext, lower_scheduled_kernel};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_lang::checked::SourceSet;
use seismic_lang::entry::ElementBindings;
use seismic_lang::registry::{RepresentationKind, dense, representation};
use seismic_lang::source::{NativeAssets, load};
use seismic_lang::types::DType;
use seismic_loop_ir::{AdmitContract, RegionParam, SymExpr, TensorDecl, TensorId, TensorRole, ValId, lift_entry};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, OperandFormat, TargetCapabilities};
use seismic_schedule::{
    DispatchGrid, ScheduledKernel, ScratchPrivatizationMode, StepNode, TargetContext,
    plan_program_scratch_workspace, schedule_program,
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

/// Structural check: no `while (` loop, and no `threadgroup_barrier` inside any
/// `for (` loop or `tid_x`-dependent (thread-divergent) `if` block in emitted MSL.
/// CTA-uniform `if` guards (e.g. `block < used[0] && row >= 0`, `slot != -1`)
/// evaluate identically across every thread in the CTA and are barrier-safe.
fn assert_no_divergent_barriers_or_while(kernel_label: &str, msl: &str) {
    assert!(
        !msl.contains("while ("),
        "{kernel_label} emitted unexpected `while (` loop in MSL"
    );
    let mut tid_vars: HashSet<String> = HashSet::from(["tid_x".to_string()]);
    let mut stack: Vec<(bool, String)> = Vec::new(); // (is_divergent_or_loop, header)
    let contains_tid_var = |s: &str, vars: &HashSet<String>| -> bool {
        s.split(|c: char| !c.is_alphanumeric() && c != '_')
            .any(|tok| !tok.is_empty() && vars.contains(tok))
    };
    for (idx, raw_line) in msl.lines().enumerate() {
        let line = raw_line.trim();
        // Track variables transitively derived from `tid_x`.
        if let Some((lhs, rhs)) = line.split_once('=') {
            if !lhs.contains("==")
                && !lhs.contains("!=")
                && !lhs.contains("<=")
                && !lhs.contains(">=")
                && contains_tid_var(rhs, &tid_vars)
            {
                if let Some(var) = lhs.split_whitespace().last() {
                    let clean = var.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
                    if !clean.is_empty() {
                        tid_vars.insert(clean.to_string());
                    }
                }
            }
        }
        if line.contains("threadgroup_barrier(") {
            if let Some((_, hdr)) = stack.iter().find(|(bad, _)| *bad) {
                panic!(
                    "{kernel_label} line {} has threadgroup_barrier inside tid_x-divergent branch `{hdr}`: {line}",
                    idx + 1
                );
            }
        }
        let opens = line.chars().filter(|&c| c == '{').count();
        let closes = line.chars().filter(|&c| c == '}').count();
        for _ in 0..closes {
            stack.pop();
        }
        for _ in 0..opens {
            let is_divergent_branch = (line.starts_with("for (") || line.starts_with("if ("))
                && contains_tid_var(line, &tid_vars);
            stack.push((is_divergent_branch, line.to_string()));
        }
    }
}

fn build_lowering_ctx(program: &seismic_loop_ir::LoopProgram) -> (LoweringContext, usize) {
    let mut ctx = LoweringContext::default().with_program(program);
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
        for ax in 0..decl.view.extents.len() {
            ctx.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                let w = next_w;
                next_w += 1;
                w
            });
        }
    }
    (ctx, next_w)
}

#[test]
fn routed_experts_metal_parallel_and_barrier_uniform() {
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
    let target = m5_pro_target();
    let caps = TargetCapabilities {
        backend: BackendTarget::Metal {
            gpu_family: 10,
            has_simdgroup_matrix: true,
            has_nax_int8: true,
            has_bf16: true,
        },
        batch_m: 32,
    };

    for entry_name in ["routed_experts", "routed_experts_up"] {
        let info = module
            .entries()
            .into_iter()
            .find(|e| e.name == entry_name)
            .unwrap_or_else(|| panic!("missing entry {entry_name}"));
        let mut bindings = ElementBindings::new();
        for p in &info.element_parameters {
            let repr = match p.as_str() {
                "EDW" | "EGW" | "EUW" => nvfp4,
                "A" => bf16,
                _ => bf16,
            };
            bindings = bindings.bind(p.as_str(), repr);
        }
        let entry = module.entry(info.id, &bindings).unwrap();
        let program = lift_entry(&entry, AdmitContract::Standard);
        let scheduled = schedule_program(&program, &target, caps).unwrap();
        let kernels: Vec<&ScheduledKernel> = scheduled
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert!(
            kernels.len() >= 2,
            "{entry_name} must emit operand_rows + parallel expert kernel"
        );

        // The main expert kernel must NOT collapse to a single-thread `[1, 1, 1]` grid.
        let main_k = kernels.last().unwrap();
        match main_k.grid() {
            DispatchGrid::Direct([gx, gy, _]) => {
                assert_ne!(
                    (gx, gy),
                    (&SymExpr::Const(1), &SymExpr::Const(1)),
                    "{entry_name} main kernel collapsed to single-CTA serial [1, 1, 1] grid"
                );
            }
            other => panic!("{entry_name} unexpected grid: {other:?}"),
        }

        // Verify PerCta privatization for all intra-stage loop-local scratch tensors.
        let scratch_decls: Vec<&TensorDecl> = program
            .tensors
            .iter()
            .filter(|d| d.role == TensorRole::Scratch)
            .collect();
        let all_scratch: HashSet<TensorId> = scratch_decls.iter().map(|d| d.id).collect();
        let kernel_refs: Vec<(HashSet<ValId>, HashSet<TensorId>)> = kernels
            .iter()
            .enumerate()
            .map(|(ki, _)| {
                if ki + 1 == kernels.len() {
                    (HashSet::new(), all_scratch.clone())
                } else {
                    (HashSet::new(), HashSet::new())
                }
            })
            .collect();
        let ws = plan_program_scratch_workspace(
            &program,
            scheduled.dag_scratch_plans(),
            &kernels,
            &scratch_decls,
            &HashSet::new(),
            &kernel_refs,
        )
        .expect("plan_program_scratch_workspace");
        // Regression guard: tensor-backed SSA edges (e.g. acquire-prefix `[B, T] i32`
        // buffer) MUST use the backing tensor's full dynamic footprint (`B * T * 4`),
        // never a 4-byte scalar SSA footprint that would place `gate_rows` at
        // `Const(256)` and let `acq_record` overwrite `gate_rows[0, :]` with `-1` (NaN).
        for spec in &ws.launch_specs {
            for (&key, off) in &spec.slot_byte_offsets {
                if matches!(key, seismic_schedule::ScratchValueKey::Tensor(_)) {
                    assert_ne!(
                        *off,
                        SymExpr::Const(256),
                        "{entry_name} tensor scratch {key:?} placed at Const(256) — \
                         indicates tensor-backed SSA acquire-prefix slot was truncated to scalar size"
                    );
                }
            }
        }
        assert!(
            !ws.intra_stage_allocations.is_empty(),
            "{entry_name} must plan intra-stage scratch allocations"
        );
        for alloc in &ws.intra_stage_allocations {
            assert!(
                matches!(
                    alloc.privatization,
                    ScratchPrivatizationMode::PerCta { .. }
                        | ScratchPrivatizationMode::PerAxis { .. }
                ),
                "{entry_name} intra-stage scratch {:?} must be privatized (PerCta or PerAxis), got {:?}",
                alloc.tensor,
                alloc.privatization
            );
        }

        // Verify emitted MSL for both Metal 3.2 and Metal 4.0 has zero divergent barriers.
        let (ctx, word_count) = build_lowering_ctx(&program);
        let abi = seismic_codegen::DirectLaunchAbi {
            buffer_count: program.tensors.len().max(1),
            word_count,
        };
        for version in [MslVersion::Metal3_2, MslVersion::Metal4_0] {
            for (ki, k) in kernels.iter().enumerate() {
                let label = format!("{entry_name}_k{ki}_{version:?}");
                let emitter = MslEmitter::new(version, &label, abi);
                lower_scheduled_kernel(&emitter, k, &ctx)
                    .unwrap_or_else(|e| panic!("lower {label} failed: {e}"));
                let msl = emitter.finish();
                assert!(!msl.is_empty(), "{label} produced empty MSL");
                assert_no_divergent_barriers_or_while(&label, &msl);
            }
        }
    }
}

fn make_nvfp4_rows32_ones(fmt: &OperandFormat, e: usize, n: usize, k: usize) -> Vec<u8> {
    let per_matrix = match fmt.kind() {
        RepresentationKind::PackedRows(rl) => rl.bytes(&[n as u64, k as u64]).unwrap() as usize,
        _ => panic!("expected PackedRows for nvfp4g16@rows32"),
    };
    let mut out = vec![0u8; e * per_matrix];
    // Fill with non-zero valid E2M1 + UE4M3 bytes (0x22 = two +1.0 nibbles, 0x38 = 1.0 scale).
    for (idx, b) in out.iter_mut().enumerate() {
        *b = if idx % 3 == 0 { 0x38 } else { 0x22 };
    }
    out
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[test]
fn routed_experts_cpu_vm_finite_and_padding_zero() {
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
    let fmt = OperandFormat::from_registry_name("nvfp4g16@rows32").unwrap();

    let info = module
        .entries()
        .into_iter()
        .find(|e| e.name == "routed_experts")
        .expect("routed_experts");
    let bindings = ElementBindings::new()
        .bind("EGW", nvfp4)
        .bind("EUW", nvfp4)
        .bind("EDW", nvfp4)
        .bind("A", bf16);
    let entry = module.entry(info.id, &bindings).unwrap();
    let program = lift_entry(&entry, AdmitContract::Standard);

    let mut target = m5_pro_target();
    // Match `CpuSimdEmitter(ArmNeonSdot)`'s 4-lane SIMD width so CTA-cooperative
    // `routed_experts` k2 executes all 4 lanes of each CTA in-process on the CPU VM.
    target.max_threads_per_cta = 4;
    target.supported_subgroup_sizes = [4, 4];
    let caps = TargetCapabilities {
        backend: BackendTarget::Metal {
            gpu_family: 10,
            has_simdgroup_matrix: true,
            has_nax_int8: true,
            has_bf16: true,
        },
        batch_m: 32,
    };
    let scheduled = schedule_program(&program, &target, caps).unwrap();
    let kernels: Vec<&ScheduledKernel> = scheduled
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert_eq!(kernels.len(), 3);

    // Concrete small problem: M=4, H=32, E=2, F=32, B=2, T=2, GS=0, US=0, X=0, QS=0, R=1, LB=0, CD=1.
    let (m, h, e, f, b, t, r) = (4usize, 32usize, 2usize, 32usize, 2usize, 2usize, 1usize);
    let (ctx, word_count) = build_lowering_ctx(&program);

    let mut u32_params: HashMap<usize, u32> = HashMap::new();
    let mut u64_params: HashMap<usize, u64> = HashMap::new();
    // Scalar param `activation = 0` (SiLU).
    for p in &program.params {
        if let RegionParam::Scalar(vid, _) = *p {
            if let Some(&w) = ctx.abi.param_words.get(&vid) {
                u32_params.insert(w, 0);
                u64_params.insert(w, 0);
            }
        }
    }
    let _ = word_count;
    // Populate extent words matching `routed_experts` parameter tensor order:
    // 0: first[1], 1: rows[1], 2: normalized[M, H], 3: order[B, T], 4: blocks[B],
    // 5: used[1], 6: expert_gate[E, F, H], 7: expert_up[E, F, H], 8: expert_down[E, H, F],
    // 9: map[X, MAP_WORDS], 10: step[QS], 11: records_gate[R, F, H], 12: records_up[R, F, H],
    // 13: records_down[R, H, F], 14: gate_scale[GS], 15: up_scale[US], 16: glu_limit[0, LB],
    // 17: chunk_div[0, CD], 18: output[B, T, H], 19..25: scratch.
    let concrete_extents: HashMap<usize, Vec<usize>> = HashMap::from([
        (0, vec![1]),
        (1, vec![1]),
        (2, vec![m, h]),
        (3, vec![b, t]),
        (4, vec![b]),
        (5, vec![1]),
        (6, vec![e, f, h]),
        (7, vec![e, f, h]),
        (8, vec![e, h, f]),
        (9, vec![0, 6]),
        (10, vec![0]),
        (11, vec![r, f, h]),
        (12, vec![r, f, h]),
        (13, vec![r, h, f]),
        (14, vec![0]),
        (15, vec![0]),
        (16, vec![0, 0]),
        (17, vec![0, 1]),
        (18, vec![b, t, h]),
        (19, vec![1, f]),
        (20, vec![1, f]),
        (21, vec![1, f]),
        (22, vec![m, h]),
        (23, vec![m, h]),
        (24, vec![f]),
        (25, vec![1, f]),
        (26, vec![b, t]),
    ]);
    for (ord, decl) in program.tensors.iter().enumerate() {
        if let Some(exts) = concrete_extents.get(&ord) {
            for (ax, &val) in exts.iter().enumerate() {
                if let Some(&w) = ctx.abi.extent_params.get(&(decl.id, ax)) {
                    u32_params.insert(w, val as u32);
                    u64_params.insert(w, val as u64);
                }
            }
        }
    }

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, 0i32.to_le_bytes().to_vec());
    mem.set_bytes(1, (m as i32).to_le_bytes().to_vec());
    // normalized[M, H] BF16: distinct positive values per row.
    let mut norm_bytes = Vec::with_capacity(m * h * 2);
    for row in 0..m {
        let v = 0.25f32 * (row as f32 + 1.0);
        for _ in 0..h {
            norm_bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
    }
    mem.set_bytes(2, norm_bytes);
    // order[B=2, T=2] = [[0, 1], [2, -1]] (lane (1, 1) is padding).
    let order_vals: [i32; 4] = [0, 1, 2, -1];
    mem.set_bytes(
        3,
        order_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    // blocks[B=2] = [0, 1], used[1] = [2].
    mem.set_bytes(
        4,
        [0i32, 1i32].iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    mem.set_bytes(5, 2i32.to_le_bytes().to_vec());
    let w_gate = make_nvfp4_rows32_ones(&fmt, e, f, h);
    let w_up = make_nvfp4_rows32_ones(&fmt, e, f, h);
    let w_down = make_nvfp4_rows32_ones(&fmt, e, h, f);
    let r_gate = make_nvfp4_rows32_ones(&fmt, r, f, h);
    let r_up = make_nvfp4_rows32_ones(&fmt, r, f, h);
    let r_down = make_nvfp4_rows32_ones(&fmt, r, h, f);
    mem.set_bytes(6, w_gate);
    mem.set_bytes(7, w_up);
    mem.set_bytes(8, w_down);
    mem.set_bytes(9, vec![0u8; 64]);
    mem.set_bytes(10, vec![0u8; 64]);
    mem.set_bytes(11, r_gate);
    mem.set_bytes(12, r_up);
    mem.set_bytes(13, r_down);
    mem.set_bytes(14, vec![0u8; 16]);
    mem.set_bytes(15, vec![0u8; 16]);
    mem.set_bytes(16, vec![0u8; 16]);
    mem.set_bytes(17, vec![0u8; 16]);
    // Pre-fill output with non-zero sentinel to verify padding row is zeroed.
    mem.set_bytes(18, vec![0xFFu8; b * t * h * 2]);
    // Scratch buffers (19..25).
    for ord in 19..program.tensors.len() {
        mem.set_bytes(ord, vec![0u8; 4096]);
    }

    // Kernel 0: operand_rows on grid [1, M, 1], block [256, 1, 1].
    let k0_emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "routed_experts_cpu_k0");
    lower_scheduled_kernel(&k0_emitter, kernels[0], &ctx).expect("lower k0");
    for row in 0..m {
        for tid in 0..h {
            let params = CpuExecParams {
                u32_params: u32_params.clone(),
                u64_params: u64_params.clone(),
                ctaid: [0, row as u32, 0],
                tid_base: tid as u32,
                ..Default::default()
            };
            k0_emitter
                .execute(&mut mem, &params)
                .expect("execute k0 on CPU VM");
        }
    }

    // Kernel 1: strictly-sequential acquire pre-pass on grid [1, 1, 1] (preserves exact
    // sequential LoadAcquireU64 order across (block, lane) before the parallel GEMM).
    let k1_emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "routed_experts_cpu_k1_acq");
    lower_scheduled_kernel(&k1_emitter, kernels[1], &ctx).expect("lower k1");
    let acq_params = CpuExecParams {
        u32_params: u32_params.clone(),
        u64_params: u64_params.clone(),
        ctaid: [0, 0, 0],
        ..Default::default()
    };
    k1_emitter
        .execute(&mut mem, &acq_params)
        .expect("execute k1 (sequential acquire pre-pass) on CPU VM");

    // Kernel 2: parallel [T, B, 1] expert kernel, block [1, 1, 1].
    let k2_emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "routed_experts_cpu_k2");
    lower_scheduled_kernel(&k2_emitter, kernels[2], &ctx).expect("lower k2");
    for blk in 0..b {
        for lane in 0..t {
            let params = CpuExecParams {
                u32_params: u32_params.clone(),
                u64_params: u64_params.clone(),
                ctaid: [lane as u32, blk as u32, 0],
                ..Default::default()
            };
            k2_emitter
                .execute(&mut mem, &params)
                .expect("execute k2 on CPU VM");
        }
    }

    let out_bytes = mem.bytes(18).expect("output buffer");
    let out_f32: Vec<f32> = out_bytes
        .chunks_exact(2)
        .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    assert_eq!(out_f32.len(), b * t * h);

    for (idx, &v) in out_f32.iter().enumerate() {
        assert!(v.is_finite(), "output[{idx}] is non-finite: {v}");
    }
    // Live rows (0, 0), (0, 1), (1, 0) must produce non-zero finite outputs.
    for (blk, lane) in [(0, 0), (0, 1), (1, 0)] {
        let base = (blk * t + lane) * h;
        let row_slice = &out_f32[base..base + h];
        assert!(
            row_slice.iter().any(|&v| v != 0.0),
            "live row (block={blk}, lane={lane}) produced all zeros"
        );
    }
    // Padding row (block=1, lane=1, order=-1) must be exact 0.0.
    let pad_base = (1 * t + 1) * h;
    for (col, &v) in out_f32[pad_base..pad_base + h].iter().enumerate() {
        assert_eq!(
            v, 0.0,
            "padding row (1, 1) col {col} was not zeroed: {v}"
        );
    }
}
