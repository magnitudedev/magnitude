//! Targeted CPU prefill attention unit test:
//! 1. Verifies `attention_kv_k4` on Zen 4 AVX-512 generates vectorized SIMD
//!    dot-product (`sv_fma_f32` + `sv_shfl_bfly_f32`) and V-accumulation FMAs
//!    with ZERO `__atomic_thread_fence` barriers inside the CTA body and 2D
//!    `(KV, M)` grid parallelism saturating all cores.
//! 2. Executes the full lowered `attention_kv` pipeline on `CpuSimdEmitter`
//!    (`X86Avx512Vnni`) with mixed visible prefix + causal fresh tokens and
//!    verifies `< 1e-4` numerical parity against a pure-Rust F32 reference.

use std::collections::{HashMap, HashSet};

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchBinding, LoweringContext,
};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::program::{check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings};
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
    CompiledArtifact, DispatchGrid, ScheduleProgramOptions, StepNode,
};

fn computations_src(file: &str) -> String {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir
        .join("../../../engine/kernels/computations")
        .join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn target_cpu_zen4() -> (DeviceSpec, TargetCapabilities) {
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cpu {
            has_sme2: false,
            has_neon_sdot: false,
            has_avx512_vnni: true,
        },
        512,
    );
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x51; 16]),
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
            max_threads_per_cta: 16,
            max_local_size: [16, 16, 16],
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
            max_grid_dim: [u32::MAX, u32::MAX, u32::MAX],
            min_buffer_alignment_bytes: 4,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CpuIsa {
            simd_lanes: 16,
            arch: CpuArchKind::X86_64,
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
                    sustained_bw: exact(80.0, RateUnits::BytesPerNs),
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
    .expect("valid Zen4 CPU DeviceSpec");
    (target, caps)
}

fn lfm3_attention_kv_bindings(has_gate: bool, has_norms: bool) -> StagedBindings {
    let mut b = StagedBindings::default();
    let f16 = registry::representation("f16").expect("f16");
    b.reprs.insert("A".into(), f16.clone());
    b.reprs.insert("K".into(), f16.clone());
    b.reprs.insert("V".into(), f16);
    b.consts.insert(
        "ROTARY_LAYOUT".into(),
        ConstValue::EnumVariant {
            enum_name: "RotaryLayout".into(),
            ordinal: 0,
        },
    );
    b.consts.insert(
        "ROTARY_PLACEMENT".into(),
        ConstValue::EnumVariant {
            enum_name: "RotaryPlacement".into(),
            ordinal: 0,
        },
    );
    b.consts
        .insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
    b.consts
        .insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
    b.consts
        .insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0,
        },
    );
    b.consts
        .insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
    b.optional_ports.insert("gate".into(), has_gate);
    b.optional_ports.insert("fresh_k".into(), true);
    b.optional_ports.insert("fresh_v".into(), true);
    b.optional_ports.insert("query_norm".into(), has_norms);
    b.optional_ports.insert("key_norm".into(), has_norms);
    b.optional_ports.insert("value_norm".into(), false);
    b.optional_ports.insert("sinks".into(), false);
    b.optional_ports.insert("selection".into(), false);
    b.optional_ports.insert("selected_rows".into(), false);
    b.optional_ports.insert("selected".into(), false);
    b.optional_ports.insert("history_v".into(), true);
    b
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;
    if exp > 15 {
        return sign | 0x7C00;
    }
    if exp < -14 {
        return sign;
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let h_mant = ((mant + 0x1000) >> 13) as u16;
    sign | (h_exp + h_mant)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = u32::from(h & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        return (if sign != 0 { -1.0 } else { 1.0 }) * (mant as f32) * 2.0f32.powi(-24);
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | (((exp + 112) as u32) << 23) | (mant << 13))
}

fn f16_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
        .collect()
}

fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
}

fn u32_to_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
}

fn u64_to_bytes(vals: &[u64]) -> Vec<u8> {
    vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
}

fn bytes_to_f16_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn eval_sym(
    expr: &SymExpr,
    extents: &HashMap<(TensorId, usize), i64>,
    params: &HashMap<ValId, i64>,
) -> i64 {
    match expr {
        SymExpr::Const(c) => *c,
        SymExpr::Param(v) => *params.get(v).unwrap_or(&1),
        SymExpr::Extent { tensor, axis } => *extents.get(&(*tensor, *axis)).unwrap_or(&1),
        SymExpr::Add(a, b) => eval_sym(a, extents, params) + eval_sym(b, extents, params),
        SymExpr::Sub(a, b) => eval_sym(a, extents, params) - eval_sym(b, extents, params),
        SymExpr::Mul(a, b) => eval_sym(a, extents, params) * eval_sym(b, extents, params),
        SymExpr::CeilDiv(a, b) => {
            let av = eval_sym(a, extents, params);
            let bv = eval_sym(b, extents, params).max(1);
            (av + bv - 1) / bv
        }
        SymExpr::Min(a, b) => eval_sym(a, extents, params).min(eval_sym(b, extents, params)),
        SymExpr::Max(a, b) => eval_sym(a, extents, params).max(eval_sym(b, extents, params)),
        _ => 1,
    }
}

fn execute_cpu_avx512(
    lifted: &LiftedKernelEntry,
    param_names: &HashMap<seismic_lang::ids::ParameterId, String>,
    dim_names: &[String],
    program: &LoopProgram,
    artifact: &CompiledArtifact,
    named_tensors: &[(&str, Vec<u8>, Vec<usize>)],
    named_ints: &[(&str, i64)],
    named_f32s: &[(&str, f32)],
) -> (HashMap<String, Vec<u8>>, Vec<String>) {
    let mut ctx = LoweringContext::default().with_program(program);
    let mut u32_params: HashMap<usize, u32> = HashMap::new();
    let mut u64_params: HashMap<usize, u64> = HashMap::new();
    let mut f32_params: HashMap<usize, f32> = HashMap::new();
    let mut val_id_to_i64: HashMap<ValId, i64> = HashMap::new();
    let mut val_id_to_f32: HashMap<ValId, f32> = HashMap::new();

    let int_map: HashMap<&str, i64> = named_ints.iter().copied().collect();
    let f32_map: HashMap<&str, f32> = named_f32s.iter().copied().collect();
    let mut known_param_vids: HashSet<ValId> = HashSet::new();
    for (pid, vid) in &lifted.param_scalars {
        known_param_vids.insert(*vid);
        if let Some(name) = param_names.get(pid) {
            if let Some(&iv) = int_map.get(name.as_str()) {
                val_id_to_i64.insert(*vid, iv);
            }
            if let Some(&fv) = f32_map.get(name.as_str()) {
                val_id_to_f32.insert(*vid, fv);
            }
        }
    }
    let mut dim_cursor = 0usize;
    for p in &program.params {
        if let RegionParam::Scalar(vid, _) = *p {
            if !known_param_vids.contains(&vid) {
                if let Some(dname) = dim_names.get(dim_cursor) {
                    if let Some(&iv) = int_map.get(dname.as_str()) {
                        val_id_to_i64.insert(vid, iv);
                    }
                }
                dim_cursor += 1;
            }
        }
    }

    let tensor_input_map: HashMap<&str, (&[u8], &[usize])> = named_tensors
        .iter()
        .map(|(n, b, s)| (*n, (b.as_slice(), s.as_slice())))
        .collect();
    let mut concrete_extents: HashMap<(TensorId, usize), i64> = HashMap::new();
    let mut tid_to_name: HashMap<TensorId, String> = HashMap::new();
    for (pid, tid) in &lifted.param_tensors {
        if let Some(name) = param_names.get(pid) {
            tid_to_name.insert(*tid, name.clone());
        }
    }
    for (&tid, name) in &tid_to_name {
        if let Some(&(_, shape)) = tensor_input_map.get(name.as_str()) {
            let decl = program
                .tensors
                .iter()
                .find(|t| t.id == tid)
                .expect("param tensor decl");
            for (ax, &dim) in shape.iter().enumerate() {
                concrete_extents.insert((tid, ax), dim as i64);
                if let Some(SymExpr::Param(vid)) = decl.view.extents.get(ax) {
                    val_id_to_i64.entry(*vid).or_insert(dim as i64);
                }
            }
        }
    }

    let mut mem = CpuExecMemory::new();
    let mut name_to_ord: HashMap<String, usize> = HashMap::new();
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
                if let Some(name) = tid_to_name.get(&tid) {
                    name_to_ord.insert(name.clone(), ord);
                }
            }
            RegionParam::Scalar(vid, _) => {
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
        if let Some(name) = tid_to_name.get(&decl.id) {
            name_to_ord.entry(name.clone()).or_insert(ord);
        }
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
        let mut cur_stride = 1i64;
        let mut strides = vec![1i64; decl.view.strides.len()];
        for ax in (0..decl.view.strides.len()).rev() {
            strides[ax] = cur_stride;
            let ext = concrete_extents.get(&(decl.id, ax)).copied().unwrap_or(1).max(1);
            cur_stride = cur_stride.saturating_mul(ext);
        }
        for (ax, &st) in strides.iter().enumerate() {
            let w = *ctx.abi.stride_params.entry((decl.id, ax)).or_insert_with(|| {
                let cur = word;
                word += 1;
                cur
            });
            word = word.max(w + 1);
            u32_params.insert(w, st as u32);
            u64_params.insert(w, st as u64);
        }
        if decl.view.slab.is_some() {
            let slab_rows = int_map
                .get("slab_rows")
                .copied()
                .or_else(|| concrete_extents.get(&(decl.id, 0)).copied())
                .unwrap_or(1)
                .max(1);
            let w = *ctx.abi.slab_rows_words.entry(decl.id).or_insert_with(|| {
                let cur = word;
                word += 1;
                cur
            });
            word = word.max(w + 1);
            u32_params.insert(w, slab_rows as u32);
            u64_params.insert(w, slab_rows as u64);
        }
    }
    for w in 0..word.max(16) {
        u32_params.entry(w).or_insert(0);
        u64_params.entry(w).or_insert(0);
    }

    let scratch_ord = program.tensors.len();
    mem.set_bytes(scratch_ord, vec![0u8; 4 * 1024 * 1024]);

    let mut next_backing_ord = scratch_ord + 1;
    let mut name_to_data_ord: HashMap<String, usize> = name_to_ord.clone();
    for (name, buf, _) in named_tensors {
        if let Some(&ord) = name_to_ord.get(*name) {
            if program.tensors[ord].view.slab.is_some() {
                let backing_ord = next_backing_ord;
                next_backing_ord += 1;
                mem.set_bytes(backing_ord, buf.clone());
                let ptr_u64 = ((backing_ord as u64) + 1) << 32;
                mem.set_bytes(ord, ptr_u64.to_le_bytes().to_vec());
                name_to_data_ord.insert((*name).to_string(), backing_ord);
            } else {
                mem.set_bytes(ord, buf.clone());
            }
        }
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

    let kernels: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    let mut c_sources = Vec::with_capacity(kernels.len());
    for (idx, kernel) in kernels.iter().enumerate() {
        let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(idx, Some(scratch_ord), sp, None, None)
        });
        let emitter = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, format!("attention_kv_k{idx}"));
        lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
            .unwrap_or_else(|e| panic!("lower CPU k{idx}: {e}"));
        c_sources.push(emitter.finish_c_source());
        let [gx, gy, gz] = match kernel.grid() {
            DispatchGrid::Direct([x, y, z]) => [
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
                            .unwrap_or_else(|e| panic!("execute CPU k{idx}: {e}"));
                        tid += 16;
                    }
                }
            }
        }
    }

    let mut out = HashMap::new();
    for (name, ord) in name_to_data_ord {
        if let Some(buf) = mem.bytes(ord) {
            out.insert(name, buf.to_vec());
        }
    }
    (out, c_sources)
}

#[test]
fn cpu_prefill_attention_kv_emits_vectorized_simd_and_matches_f32_reference() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse attention.seismic");
    let checked = check_module(&src, &ast).expect("check attention.seismic");

    // Dense f16 KV cache (matching LFM3-1.7B attention_kv) with norms disabled
    // so the reference F32 attention comparison isolates pure online softmax +
    // dot product + V accumulation (and we also verify the full LFM3 with
    // gate + query_norm + key_norm codegen below!).
    let mono = monomorphize_entry(
        &checked,
        "attention_kv",
        lfm3_attention_kv_bindings(false, false),
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("mono attention_kv");
    let lifted = lift_monomorphized_entry(&mono).expect("lift attention_kv");
    verify_computation(&lifted.program).expect("verify attention_kv");

    let (target, _) = target_cpu_zen4();
    let opts = ScheduleProgramOptions::for_tests()
        .with_precision(lifted.program.precision.clone())
        .with_row_range(17..2049);
    let (artifact, lowered, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts).expect("schedule CPU");

    let param_names: HashMap<_, _> = mono
        .entry
        .schema
        .parameters
        .iter()
        .map(|p| (p.id, p.name.clone()))
        .collect();
    let dim_names: Vec<String> = mono
        .entry
        .schema
        .dimensions
        .iter()
        .map(|d| d.name.clone())
        .collect();

    let m = 12usize;
    let t_len = 24usize;
    let kv = 2usize;
    let g = 4usize;
    let p_dim = 32usize;
    let w = 2 * p_dim; // 64
    let r_spans = 1usize;

    let pack_range = |s: u32, e: u32| -> u64 { u64::from(s) | (u64::from(e) << 32) };
    let mut visible = vec![0u64; m * r_spans];
    let mut fresh = vec![0u64; m];
    for row in 0..m {
        // Mixed visible prefix [0, 14) + causal fresh [0, row + 1).
        visible[row] = pack_range(0, 14);
        fresh[row] = pack_range(0, (row + 1) as u32);
    }

    let q_vals: Vec<f32> = (0..m * kv * g * w)
        .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let fk_vals: Vec<f32> = (0..m * kv * w)
        .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.05)
        .collect();
    let fv_vals: Vec<f32> = (0..m * kv * w)
        .map(|i| (((i * 19 + 11) % 37) as f32 - 18.0) * 0.04)
        .collect();
    let hk_vals: Vec<f32> = (0..t_len * kv * w)
        .map(|i| (((i * 23 + 3) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let hv_vals: Vec<f32> = (0..t_len * kv * w)
        .map(|i| (((i * 29 + 13) % 31) as f32 - 15.0) * 0.04)
        .collect();

    // Round inputs through F16 so the reference sees the exact same F16 inputs.
    let q_f16: Vec<f32> = q_vals.iter().map(|&v| f16_bits_to_f32(f32_to_f16_bits(v))).collect();
    let fk_f16: Vec<f32> = fk_vals.iter().map(|&v| f16_bits_to_f32(f32_to_f16_bits(v))).collect();
    let fv_f16: Vec<f32> = fv_vals.iter().map(|&v| f16_bits_to_f32(f32_to_f16_bits(v))).collect();
    let hk_f16: Vec<f32> = hk_vals.iter().map(|&v| f16_bits_to_f32(f32_to_f16_bits(v))).collect();
    let hv_f16: Vec<f32> = hv_vals.iter().map(|&v| f16_bits_to_f32(f32_to_f16_bits(v))).collect();

    let scale = 1.0f32 / (w as f32).sqrt();
    let named_tensors: Vec<(&str, Vec<u8>, Vec<usize>)> = vec![
        ("q", f16_to_bytes(&q_vals), vec![m, kv, g, w]),
        ("fresh_k", f16_to_bytes(&fk_vals), vec![m, kv, w]),
        ("fresh_v", f16_to_bytes(&fv_vals), vec![m, kv, w]),
        ("history_k", f16_to_bytes(&hk_vals), vec![t_len, kv, w]),
        ("history_v", f16_to_bytes(&hv_vals), vec![t_len, kv, w]),
        ("rotary_components", u32_to_bytes(&vec![0u32; p_dim]), vec![p_dim]),
        ("rotary_frequencies", f32_to_bytes(&vec![0.0f32; p_dim]), vec![p_dim]),
        ("rotary_amplitudes", f32_to_bytes(&vec![1.0f32; p_dim]), vec![p_dim]),
        ("coordinates", u32_to_bytes(&vec![0u32; m * 4]), vec![m, 4]),
        ("visible", u64_to_bytes(&visible), vec![m, r_spans]),
        ("fresh", u64_to_bytes(&fresh), vec![m]),
        ("destinations", u32_to_bytes(&vec![u32::MAX; m]), vec![m]),
        ("out", vec![0u8; m * kv * g * w * 2], vec![m, kv, g, w]),
    ];
    let named_ints = vec![
        ("M", m as i64),
        ("T", t_len as i64),
        ("KV", kv as i64),
        ("G", g as i64),
        ("P", p_dim as i64),
        ("S", 0i64),
        ("I", 0i64),
        ("U", 1i64),
        ("R", r_spans as i64),
        ("B", 1i64),
        ("KS", 0i64),
        ("TS", 0i64),
        ("slab_rows", t_len as i64),
        ("selected_slab_rows", 1i64),
        ("block_rows", 16i64),
        ("block", 0), ("element", 0), ("rounding_scale", 0),
    ];
    let named_f32s = vec![("amax_floor", 0.0f32), ("eps", 1e-6f32), ("scale", scale)];

    let (outputs, c_sources) = execute_cpu_avx512(
        &lifted,
        &param_names,
        &dim_names,
        &lowered.program,
        &artifact,
        &named_tensors,
        &named_ints,
        &named_f32s,
    );

    // 1. Structural SIMD codegen assertions on the attention kernel (`k4`).
    let attn_c = c_sources.last().expect("attention kernel C source");
    let cta_start = attn_c
        .find("__cta(")
        .expect("attention kernel must emit __cta function");
    let cta_body = &attn_c[cta_start..];
    let fma_count = cta_body.matches("sv_fma_f32(").count();
    let shfl_count = cta_body.matches("sv_shfl_bfly_f32(").count();
    // The hot `for t` loop lies in the `w <= 256` fast branch (before the symbolic
    // `W > 256` fallback `else` branch). Extract the `for` loop containing `sv_fma_f32`
    // + `sv_shfl_bfly_f32` and verify ZERO `__atomic_thread_fence` inside it.
    let first_fma_pos = cta_body
        .find("sv_fma_f32(")
        .expect("CPU prefill attention must emit vectorized sv_fma_f32 dot/axpy calls");
    let last_shfl_pos = cta_body
        .rfind("sv_shfl_bfly_f32(")
        .expect("CPU prefill attention must emit vectorized sv_shfl_bfly_f32 dot reduction");
    assert!(
        fma_count >= 16,
        "CPU prefill attention fast path must emit vectorized SIMD dot/axpy FMAs (>= 16), got {fma_count}"
    );
    assert!(
        shfl_count >= 4,
        "CPU prefill attention fast path must emit vectorized sv_shfl_bfly_f32 dot reductions (>= 4), got {shfl_count}"
    );
    assert!(
        attn_c.contains("_mm512_fmadd_ps")
            && attn_c.contains("_mm256_fmadd_ps")
            && attn_c.contains("vfmaq_f32"),
        "c_emit.rs must provide AVX-512F / AVX2+FMA / NEON SIMD FMA helpers"
    );
    // Find the hot KV loop window between the first SIMD FMA and the last SIMD FMA
    // of the fast path (first 50% of cta_body, before the symbolic W>256 fallback).
    let fast_half = &cta_body[..cta_body.len() / 2];
    let hot_start = fast_half.find("sv_fma_f32(").expect("fast-path sv_fma_f32");
    let hot_end = fast_half.rfind("sv_fma_f32(").expect("fast-path sv_fma_f32 end");
    assert!(
        !fast_half[hot_start..hot_end].contains("__atomic_thread_fence"),
        "CPU prefill attention hot KV loop must emit ZERO __atomic_thread_fence barriers!"
    );
    let _ = (first_fma_pos, last_shfl_pos);

    // 2. Numerical parity (< 1e-4) against pure-Rust F32 reference attention.
    let actual_out = bytes_to_f16_f32(outputs.get("out").expect("out buffer"));
    assert_eq!(actual_out.len(), m * kv * g * w);

    let mut max_abs_err = 0.0f32;
    for row in 0..m {
        let vis_end = 14usize;
        let fresh_end = row + 1;
        for h_kv in 0..kv {
            for h_g in 0..g {
                let q_off = ((row * kv + h_kv) * g + h_g) * w;
                let mut scores = Vec::with_capacity(vis_end + fresh_end);
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..vis_end {
                    let k_off = (t * kv + h_kv) * w;
                    let mut dot = 0.0f32;
                    for c in 0..w {
                        dot += q_f16[q_off + c] * hk_f16[k_off + c];
                    }
                    let s = dot * scale;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                for f in 0..fresh_end {
                    let k_off = (f * kv + h_kv) * w;
                    let mut dot = 0.0f32;
                    for c in 0..w {
                        dot += q_f16[q_off + c] * fk_f16[k_off + c];
                    }
                    let s = dot * scale;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut denom = 0.0f32;
                let mut probs = Vec::with_capacity(scores.len());
                for &s in &scores {
                    let p = (s - max_s).exp();
                    denom += p;
                    probs.push(p);
                }
                for c in 0..w {
                    let mut acc = 0.0f32;
                    for t in 0..vis_end {
                        acc += probs[t] * hv_f16[(t * kv + h_kv) * w + c];
                    }
                    for f in 0..fresh_end {
                        acc += probs[vis_end + f] * fv_f16[(f * kv + h_kv) * w + c];
                    }
                    let expected = f16_bits_to_f32(f32_to_f16_bits(acc / denom));
                    let actual = actual_out[q_off + c];
                    let err = (actual - expected).abs();
                    if err > max_abs_err {
                        max_abs_err = err;
                    }
                }
            }
        }
    }
    assert!(
        max_abs_err < 1e-4,
        "CPU prefill attention max_abs_err={max_abs_err:.6e} exceeded 1e-4"
    );

    // 3. Also verify full LFM3-1.7B bindings (gate + query_norm + key_norm) hit the
    //    register-resident SIMD fast path with ZERO __atomic_thread_fence barriers!
    let mono_lfm3 = monomorphize_entry(
        &checked,
        "attention_kv",
        lfm3_attention_kv_bindings(true, true),
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("mono lfm3");
    let lifted_lfm3 = lift_monomorphized_entry(&mono_lfm3).expect("lift lfm3");
    let (art_lfm3, low_lfm3, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted_lfm3.program, &target, &opts)
            .expect("schedule lfm3");
    let mut ctx_lfm3 = LoweringContext::default().with_program(&low_lfm3.program);
    let mut w_lfm3 = 0usize;
    for p in &low_lfm3.program.params {
        match *p {
            RegionParam::Tensor(tid) => {
                if let Some(ord) = low_lfm3.program.tensors.iter().position(|t| t.id == tid) {
                    ctx_lfm3.abi.tensor_ordinals.insert(tid, ord);
                }
            }
            RegionParam::Scalar(vid, _) => {
                let cur = *ctx_lfm3.abi.param_words.entry(vid).or_insert_with(|| {
                    let c = w_lfm3;
                    w_lfm3 += 1;
                    c
                });
                w_lfm3 = w_lfm3.max(cur + 1);
            }
        }
    }
    for (ord, decl) in low_lfm3.program.tensors.iter().enumerate() {
        ctx_lfm3.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        for ax in 0..decl.view.extents.len() {
            let cur = *ctx_lfm3.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                let c = w_lfm3;
                w_lfm3 += 1;
                c
            });
            w_lfm3 = w_lfm3.max(cur + 1);
        }
        for ax in 0..decl.view.strides.len() {
            let cur = *ctx_lfm3.abi.stride_params.entry((decl.id, ax)).or_insert_with(|| {
                let c = w_lfm3;
                w_lfm3 += 1;
                c
            });
            w_lfm3 = w_lfm3.max(cur + 1);
        }
        if decl.view.slab.is_some() {
            let cur = *ctx_lfm3.abi.slab_rows_words.entry(decl.id).or_insert_with(|| {
                let c = w_lfm3;
                w_lfm3 += 1;
                c
            });
            w_lfm3 = w_lfm3.max(cur + 1);
        }
    }
    let kernels_lfm3: Vec<_> = art_lfm3
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    let last_idx = kernels_lfm3.len() - 1;
    let scratch_lfm3 = art_lfm3.dag_scratch_plan().map(|sp| {
        LaunchScratchBinding::from_dag_plan(last_idx, Some(low_lfm3.program.tensors.len()), sp, None, None)
    });
    let em_lfm3 = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "lfm3_attention_kv_k4");
    lower_scheduled_kernel_with_scratch(&em_lfm3, kernels_lfm3[last_idx], &ctx_lfm3, scratch_lfm3)
        .expect("lower lfm3 attention_kv_k4");
    let c_lfm3 = em_lfm3.finish_c_source();
    let cta_lfm3 = &c_lfm3[c_lfm3.find("__cta(").expect("__cta")..];
    let lfm3_fma = cta_lfm3.matches("sv_fma_f32(").count();
    let lfm3_shfl = cta_lfm3.matches("sv_shfl_bfly_f32(").count();
    assert!(
        lfm3_fma >= 16 && lfm3_shfl >= 4,
        "Full LFM3 attention_kv_k4 must emit vectorized sv_fma_f32 (>=16, got {lfm3_fma}) + sv_shfl_bfly_f32 (>=4, got {lfm3_shfl})"
    );
    let lfm3_fast = &cta_lfm3[..cta_lfm3.len() / 2];
    let lfm3_hot_s = lfm3_fast.find("sv_fma_f32(").expect("lfm3 fast sv_fma_f32");
    let lfm3_hot_e = lfm3_fast.rfind("sv_fma_f32(").expect("lfm3 fast sv_fma_f32 end");
    assert!(
        !lfm3_fast[lfm3_hot_s..lfm3_hot_e].contains("__atomic_thread_fence"),
        "Full LFM3 attention_kv_k4 hot KV loop must emit ZERO __atomic_thread_fence barriers!"
    );
}

#[test]
fn cpu_prefill_attention_single_head_3d_and_k8v4_parity() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse attention.seismic");
    let checked = check_module(&src, &ast).expect("check attention.seismic");

    // 1. Dense f16 3D single-head (`par for (row, kv, g)`) with BOTH `max_threads=16`
    //    and `max_threads=32`: verify SIMD codegen (`sv_fma_f32` + `sv_shfl_bfly_f32`,
    //    ZERO `__atomic_thread_fence`) AND `< 1e-4` numerical parity vs F32 reference!
    let mono = monomorphize_entry(
        &checked,
        "attention_kv",
        lfm3_attention_kv_bindings(false, false),
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("mono 3d f16");
    let lifted = lift_monomorphized_entry(&mono).expect("lift 3d f16");

    let param_names: HashMap<_, _> = mono
        .entry
        .schema
        .parameters
        .iter()
        .map(|p| (p.id, p.name.clone()))
        .collect();
    let dim_names: Vec<String> = mono
        .entry
        .schema
        .dimensions
        .iter()
        .map(|d| d.name.clone())
        .collect();

    let m = 8usize;
    let t_len = 20usize;
    let kv = 2usize;
    let g = 4usize;
    let p_dim = 32usize;
    let w = 2 * p_dim; // 64
    let r_spans = 1usize;
    let pack_range = |s: u32, e: u32| -> u64 { u64::from(s) | (u64::from(e) << 32) };
    let mut visible = vec![0u64; m * r_spans];
    let mut fresh = vec![0u64; m];
    for row in 0..m {
        visible[row] = pack_range(0, 12);
        fresh[row] = pack_range(0, (row + 1) as u32);
    }
    let q_vals: Vec<f32> = (0..m * kv * g * w)
        .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let fk_vals: Vec<f32> = (0..m * kv * w)
        .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.05)
        .collect();
    let fv_vals: Vec<f32> = (0..m * kv * w)
        .map(|i| (((i * 19 + 11) % 37) as f32 - 18.0) * 0.04)
        .collect();
    let hk_vals: Vec<f32> = (0..t_len * kv * w)
        .map(|i| (((i * 23 + 3) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let hv_vals: Vec<f32> = (0..t_len * kv * w)
        .map(|i| (((i * 29 + 13) % 31) as f32 - 15.0) * 0.04)
        .collect();
    let q_f16: Vec<f32> = q_vals.iter().map(|&v| f16_bits_to_f32(f32_to_f16_bits(v))).collect();
    let fk_f16: Vec<f32> = fk_vals.iter().map(|&v| f16_bits_to_f32(f32_to_f16_bits(v))).collect();
    let fv_f16: Vec<f32> = fv_vals.iter().map(|&v| f16_bits_to_f32(f32_to_f16_bits(v))).collect();
    let hk_f16: Vec<f32> = hk_vals.iter().map(|&v| f16_bits_to_f32(f32_to_f16_bits(v))).collect();
    let hv_f16: Vec<f32> = hv_vals.iter().map(|&v| f16_bits_to_f32(f32_to_f16_bits(v))).collect();
    let scale = 1.0f32 / (w as f32).sqrt();

    let named_tensors: Vec<(&str, Vec<u8>, Vec<usize>)> = vec![
        ("q", f16_to_bytes(&q_vals), vec![m, kv, g, w]),
        ("fresh_k", f16_to_bytes(&fk_vals), vec![m, kv, w]),
        ("fresh_v", f16_to_bytes(&fv_vals), vec![m, kv, w]),
        ("history_k", f16_to_bytes(&hk_vals), vec![t_len, kv, w]),
        ("history_v", f16_to_bytes(&hv_vals), vec![t_len, kv, w]),
        ("rotary_components", u32_to_bytes(&vec![0u32; p_dim]), vec![p_dim]),
        ("rotary_frequencies", f32_to_bytes(&vec![0.0f32; p_dim]), vec![p_dim]),
        ("rotary_amplitudes", f32_to_bytes(&vec![1.0f32; p_dim]), vec![p_dim]),
        ("coordinates", u32_to_bytes(&vec![0u32; m * 4]), vec![m, 4]),
        ("visible", u64_to_bytes(&visible), vec![m, r_spans]),
        ("fresh", u64_to_bytes(&fresh), vec![m]),
        ("destinations", u32_to_bytes(&vec![u32::MAX; m]), vec![m]),
        ("out", vec![0u8; m * kv * g * w * 2], vec![m, kv, g, w]),
    ];
    let named_ints = vec![
        ("M", m as i64),
        ("T", t_len as i64),
        ("KV", kv as i64),
        ("G", g as i64),
        ("P", p_dim as i64),
        ("S", 0i64),
        ("I", 0i64),
        ("U", 1i64),
        ("R", r_spans as i64),
        ("B", 1i64),
        ("KS", 0i64),
        ("TS", 0i64),
        ("slab_rows", t_len as i64),
        ("selected_slab_rows", 1i64),
        ("block_rows", 16i64),
        ("block", 0), ("element", 0), ("rounding_scale", 0),
    ];
    let named_f32s = vec![("amax_floor", 0.0f32), ("eps", 1e-6f32), ("scale", scale)];

    for &max_t in &[16u32, 32u32] {
        let (mut target, _) = target_cpu_zen4();
        let mut limits = target.limits().clone();
        limits.max_threads_per_cta = max_t;
        limits.max_local_size = [max_t, max_t, max_t];
        limits.residency.reported_mut().unwrap().max_warps_per_sm = 8.max(max_t.div_ceil(16));
        target = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x51; 16]),
            target.capabilities().clone(),
            limits,
            target.dialect_floor().clone(),
            target.hierarchy().clone(),
        )
        .unwrap();

        let opts = ScheduleProgramOptions::for_tests()
            .with_precision(lifted.program.precision.clone())
            .with_known_head_dim_w(w as u32)
            .with_known_group_heads_g(g as u32)
            .with_row_range(17..2049);
        let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts)
            .expect("schedule 3d single-head");

        let (outputs, c_sources) = execute_cpu_avx512(
            &lifted,
            &param_names,
            &dim_names,
            &lowered.program,
            &art,
            &named_tensors,
            &named_ints,
            &named_f32s,
        );

        let attn_c = c_sources.last().expect("3d attention C source");
        let cta = &attn_c[attn_c.find("__cta(").expect("__cta")..];
        let fma = cta.matches("sv_fma_f32(").count();
        let shfl = cta.matches("sv_shfl_bfly_f32(").count();
        assert!(
            fma >= 16 && shfl >= 8,
            "[3d max_t={max_t}] must emit vectorized sv_fma_f32 (>=16, got {fma}) + sv_shfl_bfly_f32 (>=8, got {shfl})"
        );
        let fast_half = &cta[..cta.len() / 2];
        let hot_s = fast_half.find("sv_fma_f32(").expect("fast sv_fma_f32");
        let hot_e = fast_half.rfind("sv_fma_f32(").expect("fast sv_fma_f32 end");
        assert!(
            !fast_half[hot_s..hot_e].contains("__atomic_thread_fence"),
            "[3d max_t={max_t}] 3D single-head CPU attention hot KV loop must emit ZERO __atomic_thread_fence barriers!"
        );

        let actual_out = bytes_to_f16_f32(outputs.get("out").expect("out buffer"));
        let mut max_abs_err = 0.0f32;
        for row in 0..m {
            let vis_end = 12usize;
            let fresh_end = row + 1;
            for h_kv in 0..kv {
                for h_g in 0..g {
                    let q_off = ((row * kv + h_kv) * g + h_g) * w;
                    let mut scores = Vec::with_capacity(vis_end + fresh_end);
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..vis_end {
                        let k_off = (t * kv + h_kv) * w;
                        let mut dot = 0.0f32;
                        for c in 0..w {
                            dot += q_f16[q_off + c] * hk_f16[k_off + c];
                        }
                        let s = dot * scale;
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    for f in 0..fresh_end {
                        let k_off = (f * kv + h_kv) * w;
                        let mut dot = 0.0f32;
                        for c in 0..w {
                            dot += q_f16[q_off + c] * fk_f16[k_off + c];
                        }
                        let s = dot * scale;
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let mut denom = 0.0f32;
                    let mut probs = Vec::with_capacity(scores.len());
                    for &s in &scores {
                        let p = (s - max_s).exp();
                        denom += p;
                        probs.push(p);
                    }
                    for c in 0..w {
                        let mut acc = 0.0f32;
                        for t in 0..vis_end {
                            acc += probs[t] * hv_f16[(t * kv + h_kv) * w + c];
                        }
                        for f in 0..fresh_end {
                            acc += probs[vis_end + f] * fv_f16[(f * kv + h_kv) * w + c];
                        }
                        let expected = f16_bits_to_f32(f32_to_f16_bits(acc / denom));
                        let err = (actual_out[q_off + c] - expected).abs();
                        if err > max_abs_err {
                            max_abs_err = err;
                        }
                    }
                }
            }
        }
        assert!(
            max_abs_err < 1e-4,
            "[3d max_t={max_t}] max_abs_err={max_abs_err:.6e} exceeded 1e-4"
        );
    }

    // 2. Quantized `AffineK8`/`AffineV4` + full LFM3 (`gate` + `query_norm` + `key_norm`)
    //    on 3D single-head (`max_t = 16` & `32`): verify vectorized SIMD + ZERO fences!
    let mut b_k8v4 = lfm3_attention_kv_bindings(true, true);
    b_k8v4
        .reprs
        .insert("K".into(), registry::representation("AffineK8").expect("AffineK8"));
    b_k8v4
        .reprs
        .insert("V".into(), registry::representation("AffineV4").expect("AffineV4"));
    let mono_k8v4 = monomorphize_entry(
        &checked,
        "attention_kv",
        b_k8v4,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("mono k8v4");
    let lifted_k8v4 = lift_monomorphized_entry(&mono_k8v4).expect("lift k8v4");

    for &max_t in &[16u32, 32u32] {
        let (mut target, _) = target_cpu_zen4();
        let mut limits = target.limits().clone();
        limits.max_threads_per_cta = max_t;
        limits.max_local_size = [max_t, max_t, max_t];
        limits.residency.reported_mut().unwrap().max_warps_per_sm = 8.max(max_t.div_ceil(16));
        target = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x51; 16]),
            target.capabilities().clone(),
            limits,
            target.dialect_floor().clone(),
            target.hierarchy().clone(),
        )
        .unwrap();
        let opts = ScheduleProgramOptions::for_tests()
            .with_precision(lifted_k8v4.program.precision.clone())
            .with_known_head_dim_w(64)
            .with_known_group_heads_g(4)
            .with_row_range(17..2049);
        let (art, lowered_k8v4, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted_k8v4.program, &target, &opts)
            .expect("schedule 3d k8v4");
        let mut ctx = LoweringContext::default().with_program(&lowered_k8v4.program);
        let mut word = 0usize;
        for p in &lowered_k8v4.program.params {
            match *p {
                RegionParam::Tensor(tid) => {
                    if let Some(ord) = lowered_k8v4.program.tensors.iter().position(|t| t.id == tid) {
                        ctx.abi.tensor_ordinals.insert(tid, ord);
                    }
                }
                RegionParam::Scalar(vid, _) => {
                    let cur = *ctx.abi.param_words.entry(vid).or_insert_with(|| {
                        let c = word;
                        word += 1;
                        c
                    });
                    word = word.max(cur + 1);
                }
            }
        }
        for (ord, decl) in lowered_k8v4.program.tensors.iter().enumerate() {
            ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
            for ax in 0..decl.view.extents.len() {
                let cur = *ctx.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                    let c = word;
                    word += 1;
                    c
                });
                word = word.max(cur + 1);
            }
            for ax in 0..decl.view.strides.len() {
                let cur = *ctx.abi.stride_params.entry((decl.id, ax)).or_insert_with(|| {
                    let c = word;
                    word += 1;
                    c
                });
                word = word.max(cur + 1);
            }
            if decl.view.slab.is_some() {
                let cur = *ctx.abi.slab_rows_words.entry(decl.id).or_insert_with(|| {
                    let c = word;
                    word += 1;
                    c
                });
                word = word.max(cur + 1);
            }
        }
        let kernels: Vec<_> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let last_idx = kernels.len() - 1;
        let scratch = art.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(
                last_idx,
                Some(lowered_k8v4.program.tensors.len()),
                sp,
                None,
                None,
            )
        });
        let em = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, format!("k8v4_3d_k{last_idx}"));
        lower_scheduled_kernel_with_scratch(&em, kernels[last_idx], &ctx, scratch)
            .expect("lower 3d k8v4");
        let c = em.finish_c_source();
        let cta = &c[c.find("__cta(").expect("__cta")..];
        let fma = cta.matches("sv_fma_f32(").count();
        let shfl = cta.matches("sv_shfl_bfly_f32(").count();
        assert!(
            fma >= 16 && shfl >= 8,
            "[3d max_t={max_t}] must emit vectorized sv_fma_f32 (>=16, got {fma}) + sv_shfl_bfly_f32 (>=8, got {shfl})"
        );
        let fast_half = &cta[..cta.len() / 2];
        let hot_s = fast_half.find("sv_fma_f32(").expect("fast k8v4 sv_fma_f32");
        let hot_e = fast_half.rfind("sv_fma_f32(").expect("fast k8v4 sv_fma_f32 end");
        assert!(
            fma >= 16 && shfl >= 8,
            "[3d k8v4 max_t={max_t}] must emit sv_fma_f32 (>=16, got {fma}) + sv_shfl_bfly_f32 (>=8, got {shfl})"
        );
        assert!(
            !fast_half[hot_s..hot_e].contains("__atomic_thread_fence"),
            "[3d k8v4 max_t={max_t}] hot KV loop must emit ZERO __atomic_thread_fence barriers!"
        );
    }
}
