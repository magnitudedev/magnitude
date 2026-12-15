//! Targeted CPU end-to-end tests for the 3 Seismic compiler lowering fixes
//! surfaced by `compiled_operators`:
//! 1. `sample_rows` enum status (`SampleStatus::Ok == 0`, `NoCompeting == 1`, `NonFinite == 2`)
//!    and pre-prune yield + 2-output ArgMax preservation.
//! 2. `routed_route` / `routed_select` general `TopK(k)` lowering (`k = 2, 4, 6, 8, 10`).
//! 3. `readout_selected_rows` indirect contract prologue + fission without Lane-to-Global escape.

use std::collections::HashMap;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchBinding, LoweringContext,
};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
};
use seismic_loop_ir::compute::lift::{lift_monomorphized_entry, LiftedKernelEntry};
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::{LoopProgram, RegionParam, SymExpr, TensorId, ValId};
use seismic_operand::{
    BackendTarget, CpuArchKind, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    EmpiricalRateInterval, EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind,
    HostNode, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity, RateUnits,
    StorageCapabilities, SubgroupContract, SubgroupOps, TargetCapabilities, TimingBoundary,
};
use seismic_schedule::{
    CompiledArtifact, ScheduleProgramOptions, StepNode,
};

fn computations_src(file: &str) -> String {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir
        .join("../../../engine/kernels/computations")
        .join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn target_cpu() -> (DeviceSpec, TargetCapabilities) {
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cpu {
            has_sme2: false,
            has_neon_sdot: true,
            has_avx512_vnni: false,
        },
        1,
    );
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xC1; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::NoSubgroup,
            subgroup_ops: SubgroupOps::NONE,
            matrix_atoms: caps.matrix_atoms.clone(),
            packed_dots: caps.packed_dots.clone(),
            storage: StorageCapabilities {
                workgroup_16bit: true,
                ..caps.storage.clone()
            },
            float_controls: Default::default(),
            execution_mode_edges: caps.execution_mode_edges.clone(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 4,
            max_local_size: [4, 4, 4],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 8,
                max_warps_per_sm: 8,
                max_regs_per_thread: 128,
                max_regs_per_sm: 32_768,
                reg_alloc_granularity: 1,
            }),
            max_smem_bytes_per_cta: 64 * 1024,
            max_static_smem_bytes_per_cta: 64 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 64,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CpuIsa {
            simd_lanes: 4,
            arch: CpuArchKind::Aarch64,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(64 * 1024),
                    effective_knee_bytes: Some(64 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(800.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(5.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(100.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(80.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![EmpiricalServiceRate {
                service: HardwareServiceKind::VectorCompute,
                operation: "fp32_fma".into(),
                timing_boundary: TimingBoundary::Device,
                rate: exact(1500.0, RateUnits::OpsPerNs),
                intercept_ns: None,
            }],
            barrier_overhead_ns: exact(5.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(500.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..16).collect(),
        },
    )
    .expect("valid CPU DeviceSpec");
    (target, caps)
}

fn compile_cpu(
    file: &str,
    entry_name: &str,
    bindings: StagedBindings,
) -> (LiftedKernelEntry, LoopProgram, std::sync::Arc<CompiledArtifact>) {
    let src = computations_src(file);
    let ast = parse_module(&src).expect("parse_module");
    let checked = check_module(&src, &ast).expect("check_module");
    let mono = monomorphize_entry(
        &checked,
        entry_name,
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .unwrap_or_else(|e| panic!("monomorphize {entry_name}: {e:?}"));
    let lifted = lift_monomorphized_entry(&mono)
        .unwrap_or_else(|e| panic!("lift {entry_name}: {e:?}"));
    verify_computation(&lifted.program)
        .unwrap_or_else(|e| panic!("verify {entry_name}: {e:?}"));

    let (target, caps) = target_cpu();
    let opts = ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
    let (artifact, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
        .unwrap_or_else(|e| panic!("schedule {entry_name} on CPU: {e}"));
    (lifted, lowered.program, artifact)
}

fn eval_sym(
    expr: &SymExpr,
    extents: &HashMap<(TensorId, usize), i64>,
    param_vals: &HashMap<ValId, i64>,
) -> i64 {
    match expr {
        SymExpr::Const(c) => *c,
        SymExpr::Param(vid) => *param_vals.get(vid).unwrap_or(&1),
        SymExpr::Extent { tensor, axis } => *extents.get(&(*tensor, *axis)).unwrap_or(&1),
        SymExpr::Add(a, b) => eval_sym(a, extents, param_vals) + eval_sym(b, extents, param_vals),
        SymExpr::Sub(a, b) => eval_sym(a, extents, param_vals) - eval_sym(b, extents, param_vals),
        SymExpr::Mul(a, b) => eval_sym(a, extents, param_vals) * eval_sym(b, extents, param_vals),
        SymExpr::FloorDiv(a, b) => {
            let bv = eval_sym(b, extents, param_vals).max(1);
            eval_sym(a, extents, param_vals) / bv
        }
        SymExpr::CeilDiv(a, b) => {
            let bv = eval_sym(b, extents, param_vals).max(1);
            (eval_sym(a, extents, param_vals) + bv - 1) / bv
        }
        SymExpr::Max(a, b) => {
            eval_sym(a, extents, param_vals).max(eval_sym(b, extents, param_vals))
        }
        SymExpr::Min(a, b) => {
            eval_sym(a, extents, param_vals).min(eval_sym(b, extents, param_vals))
        }
        _ => 1,
    }
}

fn execute_artifact_cpu(
    lifted: &LiftedKernelEntry,
    program: &LoopProgram,
    artifact: &CompiledArtifact,
    param_buffers: &[Vec<u8>],
    param_shapes: &[Vec<usize>],
    dim_values: &[(&str, i64)],
    scalar_f32: &[(&str, f32)],
) -> Vec<Vec<u8>> {
    execute_artifact_cpu_with_strides(
        lifted,
        program,
        artifact,
        param_buffers,
        param_shapes,
        &[],
        dim_values,
        scalar_f32,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_artifact_cpu_with_strides(
    lifted: &LiftedKernelEntry,
    program: &LoopProgram,
    artifact: &CompiledArtifact,
    param_buffers: &[Vec<u8>],
    param_shapes: &[Vec<usize>],
    param_strides: &[Option<Vec<u64>>],
    dim_values: &[(&str, i64)],
    scalar_f32: &[(&str, f32)],
) -> Vec<Vec<u8>> {
    let mut ctx = LoweringContext::default().with_program(program);
    let mut u32_params: HashMap<usize, u32> = HashMap::new();
    let mut u64_params: HashMap<usize, u64> = HashMap::new();
    let mut f32_params: HashMap<usize, f32> = HashMap::new();

    let mut val_id_to_i64: HashMap<ValId, i64> = HashMap::new();
    let mut val_id_to_f32: HashMap<ValId, f32> = HashMap::new();
    let mut param_tensor_ids: Vec<TensorId> = Vec::new();
    for p in &program.params {
        if let RegionParam::Tensor(tid) = *p {
            param_tensor_ids.push(tid);
        }
    }
    let mut concrete_extents: HashMap<(TensorId, usize), i64> = HashMap::new();
    for (idx, shape) in param_shapes.iter().enumerate() {
        let tid = param_tensor_ids[idx];
        let decl = program.tensors.iter().find(|t| t.id == tid).expect("param tensor decl");
        for (ax, &dim) in shape.iter().enumerate() {
            concrete_extents.insert((tid, ax), dim as i64);
            if let Some(SymExpr::Param(vid)) = decl.view.extents.get(ax) {
                val_id_to_i64.insert(*vid, dim as i64);
            }
        }
    }
    let _ = (lifted, dim_values);
    let mut f32_idx = 0usize;
    for p in &program.params {
        if let RegionParam::Scalar(vid, dt) = *p {
            if dt == seismic_lang::types::DType::F32 {
                if let Some(&(_, fv)) = scalar_f32.get(f32_idx) {
                    val_id_to_f32.insert(vid, fv);
                }
                f32_idx += 1;
            }
        }
    }

    let mut mem = CpuExecMemory::new();
    let mut param_tensor_ords: Vec<usize> = Vec::new();
    let mut word = 0usize;
    for p in &program.params {
        match *p {
            RegionParam::Tensor(tid) => {
                let ord = program
                    .tensors
                    .iter()
                    .position(|t| t.id == tid)
                    .expect("param tensor decl");
                ctx.abi.tensor_ordinals.insert(tid, ord);
                param_tensor_ords.push(ord);
            }
            RegionParam::Scalar(vid, _dt) => {
                let w = *ctx.abi.param_words.entry(vid).or_insert_with(|| {
                    let cur = word;
                    word += 1;
                    cur
                });
                word = word.max(w + 1);
                if let Some(&fv) = val_id_to_f32.get(&vid) {
                    f32_params.insert(w, fv);
                    u32_params.insert(w, fv.to_bits());
                    u64_params.insert(w, u64::from(fv.to_bits()));
                } else if let Some(&iv) = val_id_to_i64.get(&vid) {
                    u32_params.insert(w, iv as u32);
                    u64_params.insert(w, iv as u64);
                }
            }
        }
    }
    for (ord, decl) in program.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        for (ax, ext) in decl.view.extents.iter().enumerate() {
            let val = concrete_extents
                .get(&(decl.id, ax))
                .copied()
                .unwrap_or_else(|| eval_sym(ext, &concrete_extents, &val_id_to_i64))
                .max(0);
            concrete_extents.entry((decl.id, ax)).or_insert(val);
            let w = *ctx.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                let cur = word;
                word += 1;
                cur
            });
            word = word.max(w + 1);
            u32_params.insert(w, val as u32);
            u64_params.insert(w, val as u64);
        }
    }
    for (p_idx, strides_opt) in param_strides.iter().enumerate() {
        let Some(strides) = strides_opt else {
            continue;
        };
        let Some(&ord) = param_tensor_ords.get(p_idx) else {
            continue;
        };
        let tid = program.tensors[ord].id;
        for (ax, &st) in strides.iter().enumerate() {
            let w = *ctx.abi.stride_params.entry((tid, ax)).or_insert_with(|| {
                let cur = word;
                word += 1;
                cur
            });
            word = word.max(w + 1);
            u32_params.insert(w, st as u32);
            u64_params.insert(w, st);
        }
    }
    // Also populate any extent_params already registered by `with_program`.
    for (&(tid, ax), &w) in &ctx.abi.extent_params {
        if let Some(&val) = concrete_extents.get(&(tid, ax)) {
            u32_params.entry(w).or_insert(val as u32);
            u64_params.entry(w).or_insert(val as u64);
        }
    }
    // Fill any unmapped lower word indices with 0 so direct-ABI header loads never OOB.
    for w in 0..word.max(16) {
        u32_params.entry(w).or_insert(0);
        u64_params.entry(w).or_insert(0);
    }
    let workspace_ord = program.tensors.len();
    mem.set_bytes(workspace_ord, vec![0u8; 256 * 1024]);

    for (idx, buf) in param_buffers.iter().enumerate() {
        mem.set_bytes(param_tensor_ords[idx], buf.clone());
    }
    for (ord, decl) in program.tensors.iter().enumerate() {
        if mem.bytes(ord).is_some() {
            continue;
        }
        let elems: i64 = (0..decl.view.extents.len())
            .map(|ax| concrete_extents.get(&(decl.id, ax)).copied().unwrap_or(1).max(1))
            .product();
        mem.set_bytes(ord, vec![0u8; ((elems as usize) * 8).max(64)]);
    }

    let mut launch_idx = 0usize;
    for node in artifact.step_graph().nodes() {
        let StepNode::Kernel(kernel) = node else {
            continue;
        };
        let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(
                launch_idx,
                Some(workspace_ord),
                sp,
                None,
                None,
            )
        });
        let (isa, lane_step) = if kernel.coordinate_map().subgroup_size == 16 {
            (CpuIsa::X86Avx512Vnni, 16u32)
        } else {
            (CpuIsa::ArmNeonSdot, 4u32)
        };
        let emitter = CpuSimdEmitter::new(isa, &format!("cpu_k{launch_idx}"));
        lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
            .unwrap_or_else(|e| panic!("lower CPU kernel {launch_idx}: {e:?}"));

        let [gx, gy, gz] = match kernel.grid() {
            seismic_schedule::DispatchGrid::Direct([x, y, z]) => [
                eval_sym(x, &concrete_extents, &val_id_to_i64).max(1) as u32,
                eval_sym(y, &concrete_extents, &val_id_to_i64).max(1) as u32,
                eval_sym(z, &concrete_extents, &val_id_to_i64).max(1) as u32,
            ],
            _ => [1, 1, 1],
        };
        let bx = kernel.block()[0].max(1);
        for cz in 0..gz {
            for cy in 0..gy {
                for cx in 0..gx {
                    let mut tid = 0u32;
                    while tid < bx {
                        let params = CpuExecParams {
                            u32_params: u32_params.clone(),
                            u64_params: u64_params.clone(),
                            f32_params: f32_params.clone(),
                            ctaid: [cx, cy, cz],
                            tid_base: tid,
                            ..Default::default()
                        };
                        emitter
                            .execute(&mut mem, &params)
                            .unwrap_or_else(|e| panic!("execute CPU kernel {launch_idx}: {e:?}"));
                        tid += lane_step;
                    }
                }
            }
        }
        launch_idx += 1;
    }

    param_tensor_ords
        .iter()
        .take(param_buffers.len())
        .map(|&ord| mem.bytes(ord).expect("param buffer").to_vec())
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_to_u32(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn sample_rows_cpu_writes_sample_status_ordinals_and_exact_argmax() {
    let mut bindings = StagedBindings::default();
    bindings.optional_ports.insert("mask".into(), false);
    let (lifted, program, artifact) = compile_cpu("sampling.seismic", "sample_rows", bindings);

    // 3 rows x 8 vocab:
    // row 0: finite logits, max at token 5 -> Ok (0), token 5
    // row 1: all -inf -> NoCompeting (1), token u32::MAX (None)
    // row 2: contains NaN -> NonFinite (2), token u32::MAX (None)
    let sx = 3usize;
    let v = 8usize;
    let logits: Vec<f32> = vec![
        -1.0, 0.5, 2.0, -3.0, 1.5, 4.25, 3.0, 0.0,
        f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY,
        f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY,
        0.1, 0.2, f32::NAN, 0.3, 0.4, 0.5, 0.6, 0.7,
    ];
    let draws: Vec<u32> = vec![0u32; sx * 6]; // use_gumbel = false
    let tokens: Vec<u32> = vec![0xdead_beef; sx];
    let status: Vec<u32> = vec![0xdead_beef; sx];

    let out = execute_artifact_cpu(
        &lifted,
        &program,
        &artifact,
        &[f32_bytes(&logits), u32_bytes(&draws), u32_bytes(&tokens), u32_bytes(&status)],
        &[vec![sx, v], vec![sx, 6], vec![sx], vec![sx]],
        &[("SX", sx as i64), ("V", v as i64)],
        &[],
    );

    let got_tokens = bytes_to_u32(&out[2]);
    let got_status = bytes_to_u32(&out[3]);

    assert_eq!(
        got_status[0], 0,
        "row 0 must be SampleStatus::Ok (0), got {:#x}",
        got_status[0]
    );
    assert_eq!(got_tokens[0], 5, "row 0 winning token must be 5");

    assert_eq!(
        got_status[1], 1,
        "row 1 must be SampleStatus::NoCompeting (1), got {:#x}",
        got_status[1]
    );
    assert_eq!(got_tokens[1], u32::MAX, "row 1 token must be None (u32::MAX)");

    assert_eq!(
        got_status[2], 2,
        "row 2 must be SampleStatus::NonFinite (2), got {:#x}",
        got_status[2]
    );
    assert_eq!(got_tokens[2], u32::MAX, "row 2 token must be None (u32::MAX)");
}

#[test]
fn routed_route_and_routed_select_topk_compile_for_multiple_k_on_cpu() {
    let f32_id = registry::representation("f32").expect("f32");

    for k in [2u32, 4, 6, 8, 10] {
        let mut bindings = StagedBindings::default();
        bindings.consts.insert("K".into(), ConstValue::U32(k));
        bindings.consts.insert("NORMALIZE".into(), ConstValue::Bool(true));
        bindings.optional_ports.insert("norm".into(), true);
        bindings.optional_ports.insert("expert_scale".into(), false);
        for r in ["A", "NW", "RW", "SRW"] {
            bindings.reprs.insert(r.into(), f32_id);
        }
        let (_lifted, _prog, art) = compile_cpu("routed.seismic", "routed_route", bindings);
        assert!(
            !art.step_graph().nodes().is_empty(),
            "routed_route K={k} must produce scheduled CPU kernels"
        );
    }

    for k in [2u32, 4, 8] {
        let mut bindings = StagedBindings::default();
        bindings.consts.insert("K".into(), ConstValue::U32(k));
        bindings.consts.insert(
            "SCORE".into(),
            ConstValue::EnumVariant {
                enum_name: "RouterScore".into(),
                ordinal: 0, // Softmax
            },
        );
        bindings.consts.insert(
            "NORM_KIND".into(),
            ConstValue::EnumVariant {
                enum_name: "WeightNorm".into(),
                ordinal: 1, // Sum
            },
        );
        bindings.optional_ports.insert("bias".into(), false);
        bindings.optional_ports.insert("expert_scale".into(), false);
        for r in ["A", "NW", "RNW", "RW"] {
            bindings.reprs.insert(r.into(), f32_id);
        }
        let (_lifted, _prog, art) = compile_cpu("routed.seismic", "routed_select", bindings);
        assert!(
            !art.step_graph().nodes().is_empty(),
            "routed_select K={k} must produce scheduled CPU kernels"
        );
    }
}

#[test]
fn readout_selected_rows_compiles_and_matches_reference_on_cpu() {
    let f32_id = registry::representation("f32").expect("f32");
    let mut bindings = StagedBindings::default();
    bindings.optional_ports.insert("norm".into(), true);
    for r in ["A", "NW", "OW"] {
        bindings.reprs.insert(r.into(), f32_id);
    }
    let (lifted, program, artifact) = compile_cpu("readout.seismic", "readout_selected_rows", bindings);

    let m = 2usize;
    let o = 2usize;
    let v = 6usize;
    let d = 8usize;
    let pt = 1usize;
    let sv = 3usize;
    let eps = 1e-5f32;

    let hidden: Vec<f32> = (0..m * pt * d).map(|i| (i as f32) * 0.1 - 0.5).collect();
    let norm: Vec<f32> = (0..d).map(|i| 1.0 + 0.05 * (i as f32)).collect();
    let weight: Vec<f32> = (0..v * d).map(|i| ((i as f32) * 0.07).sin()).collect();
    let out_rows: Vec<u32> = vec![1, 0];
    let selected: Vec<u32> = vec![4, 1, 5];
    let out_init: Vec<f32> = vec![0.0; o * sv];

    let res = execute_artifact_cpu(
        &lifted,
        &program,
        &artifact,
        &[
            f32_bytes(&hidden),
            f32_bytes(&norm),
            f32_bytes(&weight),
            u32_bytes(&out_rows),
            u32_bytes(&selected),
            f32_bytes(&out_init),
        ],
        &[
            vec![m, pt, d],
            vec![d],
            vec![v, d],
            vec![o],
            vec![sv],
            vec![o, sv],
        ],
        &[
            ("M", m as i64),
            ("O", o as i64),
            ("V", v as i64),
            ("D", d as i64),
            ("PT", pt as i64),
            ("SV", sv as i64),
        ],
        &[("eps", eps)],
    );

    let got = bytes_to_f32(&res[5]);
    for r in 0..o {
        let src_row = out_rows[r] as usize;
        let sq: f32 = (0..d).map(|k| hidden[src_row * d + k].powi(2)).sum();
        let inv = 1.0 / (sq / (d as f32) + eps).sqrt();
        let feat: Vec<f32> = (0..d)
            .map(|k| hidden[src_row * d + k] * inv * norm[k])
            .collect();
        for c in 0..sv {
            let tok = selected[c] as usize;
            let expected: f32 = (0..d).map(|k| feat[k] * weight[tok * d + k]).sum();
            let actual = got[r * sv + c];
            assert!(
                (actual - expected).abs() <= 1e-4,
                "readout_selected_rows mismatch at ({r}, {c}): got {actual}, expected {expected}"
            );
        }
    }
}

#[test]
fn project_rows_cpu_parity_g1_and_g2_no_group_mixing() {
    // 1. Contiguous G=1 (no scale) and G=2 (with weight_scale) + distinct per-group weights/inputs.
    for (g, m, n, k, has_scale, scale_val) in [
        (1usize, 4usize, 8usize, 64usize, false, 1.0f32),
        (2usize, 5usize, 11usize, 64usize, true, 0.75f32),
    ] {
        let mut bindings = StagedBindings::default();
        bindings
            .reprs
            .insert("A".into(), registry::representation("f32").unwrap());
        bindings
            .reprs
            .insert("W".into(), registry::representation("f32").unwrap());
        bindings
            .reprs
            .insert("Y".into(), registry::representation("f32").unwrap());
        bindings
            .optional_ports
            .insert("weight_scale".into(), has_scale);
        bindings
            .optional_ports
            .insert("weight_bound".into(), false);

        let (lifted, loop_prog, artifact) =
            compile_cpu("dense.seismic", "project_rows", bindings);

        let source: Vec<f32> = (0..(m * g * k))
            .map(|i| {
                let row = i / (g * k);
                let grp = (i / k) % g;
                let kk = i % k;
                ((row * 13 + grp * 97 + kk * 3) as f32 * 0.01) - 0.3
            })
            .collect();
        let weight: Vec<f32> = (0..(g * n * k))
            .map(|i| {
                let grp = i / (n * k);
                let col = (i / k) % n;
                let kk = i % k;
                let sign = if grp % 2 == 0 { 1.0 } else { -1.5 };
                sign * (((col * 17 + kk * 5) as f32 * 0.005) - 0.1)
            })
            .collect();
        let out_init = vec![0.0f32; m * g * n];

        let mut bufs = vec![f32_bytes(&source), f32_bytes(&weight)];
        let mut shapes = vec![vec![m, g, k], vec![g, n, k]];
        if has_scale {
            bufs.push(f32_bytes(&[scale_val]));
            shapes.push(vec![1]);
        }
        bufs.push(f32_bytes(&out_init));
        shapes.push(vec![m, g, n]);

        let res = execute_artifact_cpu(
            &lifted,
            &loop_prog,
            &artifact,
            &bufs,
            &shapes,
            &[
                ("M", m as i64),
                ("G", g as i64),
                ("K", k as i64),
                ("N", n as i64),
            ],
            &[],
        );

        let out_idx = if has_scale { 3 } else { 2 };
        let got = bytes_to_f32(&res[out_idx]);
        for row in 0..m {
            for grp in 0..g {
                for col in 0..n {
                    let mut acc = 0.0f32;
                    for kk in 0..k {
                        acc += source[(row * g + grp) * k + kk]
                            * weight[(grp * n + col) * k + kk];
                    }
                    let expected = if has_scale { acc * scale_val } else { acc };
                    let actual = got[(row * g + grp) * n + col];
                    assert!(
                        (actual - expected).abs() <= 1e-3,
                        "project_rows (G={g}, M={m}, N={n}, scale={has_scale}) mismatch at ({row}, {grp}, {col}): got {actual}, expected {expected}"
                    );
                }
            }
        }
    }

    // 2. Odd M=13, odd N=19, G=3 with pitched row/group strides on `source` and `out`
    //    plus sentinel padding verifying zero out-of-bounds or cross-group writes.
    {
        let (m, g, k, n) = (13usize, 3usize, 64usize, 19usize);
        let scale_val = 0.625f32;
        let src_grp_stride = k + 7; // pitched between groups
        let src_row_stride = g * src_grp_stride + 11; // pitched between rows
        let out_grp_stride = n + 5; // pitched between groups
        let out_row_stride = g * out_grp_stride + 9; // pitched between rows
        let sentinel = -777.25f32;

        let mut bindings = StagedBindings::default();
        bindings
            .reprs
            .insert("A".into(), registry::representation("f32").unwrap());
        bindings
            .reprs
            .insert("W".into(), registry::representation("f32").unwrap());
        bindings
            .reprs
            .insert("Y".into(), registry::representation("f32").unwrap());
        bindings.optional_ports.insert("weight_scale".into(), true);
        bindings.optional_ports.insert("weight_bound".into(), false);

        let (lifted, loop_prog, artifact) =
            compile_cpu("dense.seismic", "project_rows", bindings);

        let mut source = vec![999.0f32; m * src_row_stride];
        for row in 0..m {
            for grp in 0..g {
                for kk in 0..k {
                    source[row * src_row_stride + grp * src_grp_stride + kk] =
                        ((row * 11 + grp * 73 + kk * 5) as f32 * 0.008) - 0.4;
                }
            }
        }
        let weight: Vec<f32> = (0..(g * n * k))
            .map(|i| {
                let grp = i / (n * k);
                let col = (i / k) % n;
                let kk = i % k;
                let g_factor = match grp {
                    0 => 1.0f32,
                    1 => -1.75f32,
                    _ => 2.25f32,
                };
                g_factor * (((col * 19 + kk * 7) as f32 * 0.004) - 0.15)
            })
            .collect();
        let out_init = vec![sentinel; m * out_row_stride];

        let bufs = vec![
            f32_bytes(&source),
            f32_bytes(&weight),
            f32_bytes(&[scale_val]),
            f32_bytes(&out_init),
        ];
        let shapes = vec![vec![m, g, k], vec![g, n, k], vec![1], vec![m, g, n]];
        let strides = vec![
            Some(vec![src_row_stride as u64, src_grp_stride as u64, 1]),
            None,
            None,
            Some(vec![out_row_stride as u64, out_grp_stride as u64, 1]),
        ];

        let res = execute_artifact_cpu_with_strides(
            &lifted,
            &loop_prog,
            &artifact,
            &bufs,
            &shapes,
            &strides,
            &[
                ("M", m as i64),
                ("G", g as i64),
                ("K", k as i64),
                ("N", n as i64),
            ],
            &[],
        );

        let got = bytes_to_f32(&res[3]);
        for row in 0..m {
            for grp in 0..g {
                for col in 0..n {
                    let mut acc = 0.0f32;
                    for kk in 0..k {
                        acc += source[row * src_row_stride + grp * src_grp_stride + kk]
                            * weight[(grp * n + col) * k + kk];
                    }
                    let expected = acc * scale_val;
                    let actual = got[row * out_row_stride + grp * out_grp_stride + col];
                    assert!(
                        (actual - expected).abs() <= 1e-3,
                        "pitched G=3 odd M=13 N=19 mismatch at ({row}, {grp}, {col}): got {actual}, expected {expected}"
                    );
                }
                // Verify group padding untouched.
                for pad in n..out_grp_stride {
                    assert_eq!(
                        got[row * out_row_stride + grp * out_grp_stride + pad],
                        sentinel,
                        "group padding overwritten at row={row} grp={grp} pad={pad}"
                    );
                }
            }
            // Verify row tail padding untouched.
            for pad in (g * out_grp_stride)..out_row_stride {
                assert_eq!(
                    got[row * out_row_stride + pad],
                    sentinel,
                    "row padding overwritten at row={row} pad={pad}"
                );
            }
        }
    }
}

#[test]
fn project_rows_decode_q8g32s_cpu_parity_g1_g2_g3() {
    use seismic_operand::OperandFormat;
    use seismic_schedule::ScheduledNodeKind;

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x7F_FFFF;
        if exp == 0 {
            return sign;
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            return sign;
        }
        let round = (frac + 0x1000) >> 13;
        sign | ((new_exp as u16) << 10) | (round as u16 & 0x03FF)
    }
    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = u32::from((h & 0x8000) != 0) << 31;
        let exp = u32::from((h >> 10) & 0x1F);
        let frac = u32::from(h & 0x03FF);
        if exp == 0 {
            return f32::from_bits(sign);
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }

    let w_fmt = OperandFormat::from_registry_name("q8g32s").expect("q8g32s format");
    let planes = w_fmt.planes().expect("q8g32s planes");
    let bpb = w_fmt.bytes_per_block() as usize;
    let group_elems = usize::from(planes.group_elems);
    let scale_off = usize::from(planes.scale_offset.expect("q8g32s scale_offset"));
    let codes_off = usize::from(planes.low_bits_offset);

    let encode_q8g32s_batched = |g_cnt: usize, n: usize, k: usize| -> (Vec<u8>, Vec<f32>) {
        let num_k_groups = k / group_elems;
        let group_bytes = n * num_k_groups * bpb;
        let mut all_bytes = vec![0u8; g_cnt * group_bytes];
        let mut all_ref = vec![0.0f32; g_cnt * n * k];
        for grp in 0..g_cnt {
            let mut grp_bytes = vec![0u8; group_bytes];
            for col in 0..n {
                for kg in 0..num_k_groups {
                    let pkt_off = (col * num_k_groups + kg) * bpb;
                    let s = match grp {
                        0 => 0.03125f32,
                        1 => 0.0625f32,
                        _ => 0.015625f32,
                    } * (1.0 + 0.0625 * ((col % 5) as f32));
                    let s_bits = f32_to_f16_bits(s);
                    grp_bytes[pkt_off + scale_off..pkt_off + scale_off + 2]
                        .copy_from_slice(&s_bits.to_le_bytes());
                    for j in 0..group_elems {
                        let kk = kg * group_elems + j;
                        let sign_g: i32 = if grp % 2 == 0 { 1 } else { -1 };
                        let q = (sign_g * ((((col * 11 + kk * 5 + grp * 23) % 17) as i32) - 8))
                            .clamp(-127, 127) as i8;
                        grp_bytes[pkt_off + codes_off + j] = q as u8;
                    }
                }
            }
            let mut grp_ref = vec![0.0f32; n * k];
            w_fmt
                .decode_stored_from_planes(&[n as u64, k as u64], &grp_bytes, &mut grp_ref)
                .expect("decode q8g32s group");
            all_bytes[grp * group_bytes..(grp + 1) * group_bytes].copy_from_slice(&grp_bytes);
            all_ref[grp * n * k..(grp + 1) * n * k].copy_from_slice(&grp_ref);
        }
        (all_bytes, all_ref)
    };

    // 1. Contiguous G=1 (no scale) and G=2 (with weight_scale) on Decode `q8g32s` + `f16` -> `f32`.
    for (g, m, n, k, has_scale, scale_val) in [
        (1usize, 1usize, 11usize, 64usize, false, 1.0f32),
        (2usize, 3usize, 13usize, 64usize, true, 0.75f32),
    ] {
        let mut bindings = StagedBindings::default();
        bindings
            .reprs
            .insert("A".into(), registry::representation("f16").unwrap());
        bindings
            .reprs
            .insert("W".into(), registry::representation("q8g32s").unwrap());
        bindings
            .reprs
            .insert("Y".into(), registry::representation("f32").unwrap());
        bindings
            .optional_ports
            .insert("weight_scale".into(), has_scale);
        bindings
            .optional_ports
            .insert("weight_bound".into(), false);

        let (lifted, loop_prog, artifact) =
            compile_cpu("dense.seismic", "project_rows", bindings);
        let kernels: Vec<_> = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let contract_kernels: Vec<_> = kernels
            .iter()
            .copied()
            .filter(|k| {
                k.graph()
                    .nodes
                    .iter()
                    .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }))
            })
            .collect();
        assert_eq!(
            contract_kernels.len(),
            1,
            "CPU Decode q8g32s project_rows must extract as Contract"
        );

        let mut src_bytes = vec![0u8; m * g * k * 2];
        let mut src_ref = vec![0.0f32; m * g * k];
        for row in 0..m {
            for grp in 0..g {
                for kk in 0..k {
                    let idx = (row * g + grp) * k + kk;
                    let v = ((row * 13 + grp * 71 + kk * 3) as f32 * 0.01) - 0.35;
                    let h = f32_to_f16_bits(v);
                    src_bytes[idx * 2..idx * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    src_ref[idx] = f16_bits_to_f32(h);
                }
            }
        }
        let (w_bytes, w_ref) = encode_q8g32s_batched(g, n, k);
        let out_init = vec![0.0f32; m * g * n];

        let mut bufs = vec![src_bytes, w_bytes];
        let mut shapes = vec![vec![m, g, k], vec![g, n, k]];
        if has_scale {
            bufs.push(f32_bytes(&[scale_val]));
            shapes.push(vec![1]);
        }
        bufs.push(f32_bytes(&out_init));
        shapes.push(vec![m, g, n]);

        let res = execute_artifact_cpu(
            &lifted,
            &loop_prog,
            &artifact,
            &bufs,
            &shapes,
            &[
                ("M", m as i64),
                ("G", g as i64),
                ("K", k as i64),
                ("N", n as i64),
            ],
            &[],
        );

        let out_idx = if has_scale { 3 } else { 2 };
        let got = bytes_to_f32(&res[out_idx]);
        for row in 0..m {
            for grp in 0..g {
                for col in 0..n {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        acc += f64::from(src_ref[(row * g + grp) * k + kk])
                            * f64::from(w_ref[(grp * n + col) * k + kk]);
                    }
                    let expected = if has_scale {
                        (acc as f32) * scale_val
                    } else {
                        acc as f32
                    };
                    let actual = got[(row * g + grp) * n + col];
                    assert!(
                        (actual - expected).abs() <= 1e-3,
                        "Decode q8g32s project_rows (G={g}, M={m}, N={n}, scale={has_scale}) mismatch at ({row}, {grp}, {col}): got {actual}, expected {expected}"
                    );
                }
            }
        }
    }

    // 2. Pitched G=3 (M=2 and M=5), odd tail N=19, K=64 with weight_scale and sentinel padding.
    for (m, g, k, n) in [(2usize, 3usize, 64usize, 19usize), (5usize, 3usize, 64usize, 19usize)] {
        let scale_val = 0.625f32;
        let src_grp_stride = k + 7;
        let src_row_stride = g * src_grp_stride + 11;
        let out_grp_stride = n + 5;
        let out_row_stride = g * out_grp_stride + 9;
        let sentinel = -777.25f32;

        let mut bindings = StagedBindings::default();
        bindings
            .reprs
            .insert("A".into(), registry::representation("f16").unwrap());
        bindings
            .reprs
            .insert("W".into(), registry::representation("q8g32s").unwrap());
        bindings
            .reprs
            .insert("Y".into(), registry::representation("f32").unwrap());
        bindings.optional_ports.insert("weight_scale".into(), true);
        bindings.optional_ports.insert("weight_bound".into(), false);

        let (lifted, loop_prog, artifact) =
            compile_cpu("dense.seismic", "project_rows", bindings);

        let mut src_bytes = vec![0u8; m * src_row_stride * 2];
        let mut src_ref = vec![999.0f32; m * src_row_stride];
        for row in 0..m {
            for grp in 0..g {
                for kk in 0..k {
                    let idx = row * src_row_stride + grp * src_grp_stride + kk;
                    let v = ((row * 11 + grp * 73 + kk * 5) as f32 * 0.008) - 0.4;
                    let h = f32_to_f16_bits(v);
                    src_bytes[idx * 2..idx * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    src_ref[idx] = f16_bits_to_f32(h);
                }
            }
        }
        let (w_bytes, w_ref) = encode_q8g32s_batched(g, n, k);
        let out_init = vec![sentinel; m * out_row_stride];

        let bufs = vec![
            src_bytes,
            w_bytes,
            f32_bytes(&[scale_val]),
            f32_bytes(&out_init),
        ];
        let shapes = vec![vec![m, g, k], vec![g, n, k], vec![1], vec![m, g, n]];
        let strides = vec![
            Some(vec![src_row_stride as u64, src_grp_stride as u64, 1]),
            None,
            None,
            Some(vec![out_row_stride as u64, out_grp_stride as u64, 1]),
        ];

        let res = execute_artifact_cpu_with_strides(
            &lifted,
            &loop_prog,
            &artifact,
            &bufs,
            &shapes,
            &strides,
            &[
                ("M", m as i64),
                ("G", g as i64),
                ("K", k as i64),
                ("N", n as i64),
            ],
            &[],
        );

        let got = bytes_to_f32(&res[3]);
        for row in 0..m {
            for grp in 0..g {
                for col in 0..n {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        acc += f64::from(src_ref[row * src_row_stride + grp * src_grp_stride + kk])
                            * f64::from(w_ref[(grp * n + col) * k + kk]);
                    }
                    let expected = (acc as f32) * scale_val;
                    let actual = got[row * out_row_stride + grp * out_grp_stride + col];
                    assert!(
                        (actual - expected).abs() <= 1e-3,
                        "pitched Decode q8g32s (M={m}, G={g}, N={n}) mismatch at ({row}, {grp}, {col}): got {actual}, expected {expected}"
                    );
                }
                for pad in n..out_grp_stride {
                    assert_eq!(
                        got[row * out_row_stride + grp * out_grp_stride + pad],
                        sentinel,
                        "group padding overwritten at row={row} grp={grp} pad={pad}"
                    );
                }
            }
            for pad in (g * out_grp_stride)..out_row_stride {
                assert_eq!(
                    got[row * out_row_stride + pad],
                    sentinel,
                    "row padding overwritten at row={row} pad={pad}"
                );
            }
        }
    }

    // 3. GPU `MultiRowWarpMapping` (`StreamingVector`) + `CtaGridStrided(Z)` beyond
    //    physical cap (`max_grid_dim[2] = 2`, `G = 5`, `M = 2`, tail `N = 19`, `K = 64`,
    //    pitched `source`/`out`, distinct per-group `q8g32s` weights/scales, sentinel padding)
    //    executed in the bounds-checked 16-lane `CpuSimdEmitter` (`X86Avx512Vnni`) interpreter.
    {
        let (m, g, k, n, cap_z) = (2usize, 5usize, 64usize, 19usize, 2u32);
        let scale_val = 0.625f32;
        let src_grp_stride = k + 7;
        let src_row_stride = g * src_grp_stride + 11;
        let out_grp_stride = n + 5;
        let out_row_stride = g * out_grp_stride + 9;
        let sentinel = -777.25f32;

        let mut bindings = StagedBindings::default();
        bindings
            .reprs
            .insert("A".into(), registry::representation("f16").unwrap());
        bindings
            .reprs
            .insert("W".into(), registry::representation("q8g32s").unwrap());
        bindings
            .reprs
            .insert("Y".into(), registry::representation("f32").unwrap());
        bindings.optional_ports.insert("weight_scale".into(), true);
        bindings.optional_ports.insert("weight_bound".into(), false);

        let src = computations_src("dense.seismic");
        let ast = parse_module(&src).expect("parse_module");
        let checked = check_module(&src, &ast).expect("check_module");
        let mono = monomorphize_entry(
            &checked,
            "project_rows",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize project_rows");
        let lifted = lift_monomorphized_entry(&mono).expect("lift project_rows");
        verify_computation(&lifted.program).expect("verify project_rows");

        let gpu_caps = TargetCapabilities::from_backend(
            BackendTarget::Cuda {
                sm_arch: 86,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            1,
        );
        let exact = |v: f64, u: RateUnits| {
            EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
        };
        let gpu_target = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x86; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(16),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![],
                packed_dots: gpu_caps.packed_dots.clone(),
                storage: StorageCapabilities {
                    workgroup_16bit: true,
                    ..gpu_caps.storage.clone()
                },
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 256,
                max_local_size: [256, 256, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 48 * 1024,
                max_static_smem_bytes_per_cta: 48 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, cap_z],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: false,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            OnChipHierarchySpec {
                memory_levels: vec![
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Workgroup,
                        level_name: "workgroup".into(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: Some(100 * 1024),
                        effective_knee_bytes: Some(48 * 1024),
                        shared_pool_id: None,
                        sustained_bw: exact(8400.0, RateUnits::BytesPerNs),
                        loaded_latency_ns: exact(18.0, RateUnits::NsPerEvent),
                    },
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Dram,
                        level_name: "dram".into(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: None,
                        effective_knee_bytes: None,
                        shared_pool_id: None,
                        sustained_bw: exact(936.0, RateUnits::BytesPerNs),
                        loaded_latency_ns: exact(320.0, RateUnits::NsPerEvent),
                    },
                ],
                shared_pools: vec![],
                service_rates: vec![EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(35_600.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                }],
                barrier_overhead_ns: exact(18.0, RateUnits::NsPerEvent),
                launch_overhead_ns: exact(2500.0, RateUnits::NsPerEvent),
                mode_edge_timings: vec![],
                host_numa_node: HostNode::Node(0),
                execution_domain_ids: (0..82).collect(),
            },
        )
        .expect("valid GPU DeviceSpec");
        let opts =
            ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &gpu_target, &opts.clone().with_row_range(1..u64::from(gpu_caps.batch_m) + 1))
                .expect("schedule GPU MRW + CtaGridStrided(Z)");
        let loop_prog = lowered.program;

        let contract_kernel = artifact
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k)
                    if k.graph()
                        .nodes
                        .iter()
                        .any(|sn| matches!(sn.kind, ScheduledNodeKind::Contract { .. })) =>
                {
                    Some(k)
                }
                _ => None,
            })
            .expect("must emit Contract kernel");
        assert!(
            contract_kernel.multi_row_warp_mapping().is_some(),
            "GPU Decode kernel must attach MultiRowWarpMapping"
        );
        assert!(
            contract_kernel
                .coordinate_map()
                .grid_stride_domains
                .iter()
                .any(|d| d.dim == seismic_schedule::GpuAxisDim::Z && d.physical_cap == cap_z),
            "GPU Decode kernel with max_grid_dim[2]={cap_z} must emit CtaGridStrideDomain(Z)"
        );

        let mut src_bytes = vec![0u8; m * src_row_stride * 2];
        let mut src_ref = vec![999.0f32; m * src_row_stride];
        for row in 0..m {
            for grp in 0..g {
                for kk in 0..k {
                    let idx = row * src_row_stride + grp * src_grp_stride + kk;
                    let v = ((row * 11 + grp * 73 + kk * 5) as f32 * 0.008) - 0.4;
                    let h = f32_to_f16_bits(v);
                    src_bytes[idx * 2..idx * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    src_ref[idx] = f16_bits_to_f32(h);
                }
            }
        }
        let (w_bytes, w_ref) = encode_q8g32s_batched(g, n, k);
        let out_init = vec![sentinel; m * out_row_stride];

        let bufs = vec![
            src_bytes,
            w_bytes,
            f32_bytes(&[scale_val]),
            f32_bytes(&out_init),
        ];
        let shapes = vec![vec![m, g, k], vec![g, n, k], vec![1], vec![m, g, n]];
        let strides = vec![
            Some(vec![src_row_stride as u64, src_grp_stride as u64, 1]),
            None,
            None,
            Some(vec![out_row_stride as u64, out_grp_stride as u64, 1]),
        ];

        let res = execute_artifact_cpu_with_strides(
            &lifted,
            &loop_prog,
            &artifact,
            &bufs,
            &shapes,
            &strides,
            &[
                ("M", m as i64),
                ("G", g as i64),
                ("K", k as i64),
                ("N", n as i64),
            ],
            &[],
        );

        let got = bytes_to_f32(&res[3]);
        for row in 0..m {
            for grp in 0..g {
                for col in 0..n {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        acc += f64::from(src_ref[row * src_row_stride + grp * src_grp_stride + kk])
                            * f64::from(w_ref[(grp * n + col) * k + kk]);
                    }
                    let expected = (acc as f32) * scale_val;
                    let actual = got[row * out_row_stride + grp * out_grp_stride + col];
                    assert!(
                        (actual - expected).abs() <= 1e-3,
                        "GPU MRW + CtaGridStrided(Z) (M={m}, G={g}, cap_z={cap_z}, N={n}) mismatch at ({row}, {grp}, {col}): got {actual}, expected {expected}"
                    );
                }
                for pad in n..out_grp_stride {
                    assert_eq!(
                        got[row * out_row_stride + grp * out_grp_stride + pad],
                        sentinel,
                        "MRW+GridStridedZ group padding overwritten at row={row} grp={grp} pad={pad}"
                    );
                }
            }
            for pad in (g * out_grp_stride)..out_row_stride {
                assert_eq!(
                    got[row * out_row_stride + pad],
                    sentinel,
                    "MRW+GridStridedZ row padding overwritten at row={row} pad={pad}"
                );
            }
        }
    }
}
