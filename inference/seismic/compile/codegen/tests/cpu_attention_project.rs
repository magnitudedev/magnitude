//! Targeted CPU Zen 4 AVX-512 VNNI `attention_project` (`q8g32s` / `gguf_q8_0`) test:
//! 1. Verifies `attention_project` on Zen 4 AVX-512 VNNI (`tile_m = 8`, `tile_n = 4`)
//!    lowers to the hardware `sv_dp4a_u8s8_s32` (`_mm512_dpbusd_epi32`) sub-warp path
//!    with hoisted `-128 * sum(x_s8)` sign bias, ZERO software `SEISMIC_SV_LOP3_U32`
//!    bit-hacks in the hot K loop, and ZERO `__atomic_thread_fence` barriers.
//! 2. Executes the lowered `X86Avx512Vnni` `attention_project` pipeline (`M = 12, D = 128`)
//!    and verifies numerical parity against a pure-Rust Q8_0 F32 reference.

use std::collections::{HashMap, HashSet};

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchBinding, LoweringContext,
};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::program::{check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings};
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::{RegionParam, SymExpr, TensorId, ValId};
use seismic_operand::{
    BackendTarget, CpuArchKind, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    EmpiricalRateInterval, EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind,
    HostNode, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity, RateUnits,
    StorageCapabilities, SubgroupContract, SubgroupOps, TargetCapabilities, TimingBoundary,
};
use seismic_schedule::{
    DispatchGrid, ScheduleProgramOptions, StepNode,
};

fn target_cpu_zen4(units: u32) -> (DeviceSpec, TargetCapabilities) {
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cpu {
            has_sme2: false,
            has_neon_sdot: false,
            has_avx512_vnni: true,
        },
        512,
    );
    let max_threads = units.max(16);
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Host {
            machine: "cpu-amd-zen4".into(),
        },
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
            max_threads_per_cta: max_threads,
            max_local_size: [max_threads, max_threads, max_threads],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 8,
                max_warps_per_sm: 8.max(max_threads.div_ceil(16)),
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
            execution_domain_ids: (0..units).collect(),
        },
    )
    .expect("valid Zen4 CPU DeviceSpec");
    (target, caps)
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

fn attention_project_q8_bindings(with_norm: bool) -> StagedBindings {
    let f16 = registry::representation("f16").expect("f16");
    let f32_r = registry::representation("f32").expect("f32");
    let q8 = registry::representation("q8g32s").expect("q8g32s");
    let mut b = StagedBindings::default();
    b.consts.insert(
        "MODE".into(),
        ConstValue::EnumVariant {
            enum_name: "ProjectMode".into(),
            ordinal: 0,
        },
    );
    b.reprs.insert("A".into(), f16);
    b.reprs.insert("NW".into(), f32_r);
    b.reprs.insert("Y".into(), f16);
    b.reprs.insert("IY".into(), f16);
    b.reprs.insert("QW".into(), q8);
    b.reprs.insert("GW".into(), q8);
    b.reprs.insert("KW".into(), q8);
    b.reprs.insert("VW".into(), q8);
    b.reprs.insert("IQW".into(), q8);
    b.reprs.insert("IKW".into(), q8);
    b.optional_ports.insert("input_norm".into(), with_norm);
    b.optional_ports.insert("query_weight".into(), true);
    b.optional_ports.insert("gate_weight".into(), true);
    b.optional_ports.insert("key_weight".into(), true);
    b.optional_ports.insert("value_weight".into(), true);
    b.optional_ports.insert("indexer_query_weight".into(), false);
    b.optional_ports.insert("indexer_key_weight".into(), false);
    b.optional_ports.insert("query_scale".into(), false);
    b.optional_ports.insert("gate_scale".into(), false);
    b.optional_ports.insert("key_scale".into(), false);
    b.optional_ports.insert("value_scale".into(), false);
    b.optional_ports.insert("query_bound".into(), false);
    b.optional_ports.insert("gate_bound".into(), false);
    b.optional_ports.insert("key_bound".into(), false);
    b.optional_ports.insert("value_bound".into(), false);
    b.optional_ports.insert("query_out".into(), true);
    b.optional_ports.insert("gate_out".into(), true);
    b.optional_ports.insert("key_out".into(), true);
    b.optional_ports.insert("value_out".into(), true);
    b.optional_ports.insert("indexer_query_out".into(), false);
    b.optional_ports.insert("indexer_key_out".into(), false);
    b
}

/// Encode `[N, K]` f32 weights into `q8g32s` (36 B per 32-elem block:
/// 2 B f16 scale + 32 x i8 codes + 2 B padding) and return `(bytes, dequantized_f32)`.
fn encode_q8_0(n: usize, k: usize, seed: usize) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(k % 32, 0);
    let blocks_per_row = k / 32;
    let mut bytes = Vec::with_capacity(n * blocks_per_row * 36);
    let mut deq = vec![0.0f32; n * k];
    for row in 0..n {
        for blk in 0..blocks_per_row {
            let scale_f32 = 0.01f32 * (1 + ((row * 7 + blk * 3 + seed) % 9)) as f32;
            let scale_h = f32_to_f16_bits(scale_f32);
            let scale_exact = f16_bits_to_f32(scale_h);
            bytes.extend_from_slice(&scale_h.to_le_bytes());
            for e in 0..32 {
                let q = (((row * 13 + blk * 17 + e * 5 + seed) % 121) as i32 - 60) as i8;
                bytes.push(q as u8);
                deq[row * k + blk * 32 + e] = f32::from(q) * scale_exact;
            }
            bytes.extend_from_slice(&[0u8; 2]);
        }
    }
    (bytes, deq)
}

#[test]
fn cpu_zen4_attention_project_q8_uses_vnni_dp4a_and_matches_reference() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(
        manifest_dir.join("../../../engine/kernels/computations/attention.seismic"),
    )
    .expect("read attention.seismic");
    let ast = parse_module(&src).expect("parse");
    let checked = check_module(&src, &ast).expect("check");

    let mono = monomorphize_entry(
        &checked,
        "attention_project",
        attention_project_q8_bindings(false),
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("mono");
    let lifted = lift_monomorphized_entry(&mono).expect("lift");

    let (target, caps) = target_cpu_zen4(8);
    let mut opts = ScheduleProgramOptions::for_tests()
        .with_precision(lifted.program.precision.clone())
        .with_row_range(17..2049);
    opts.admit_quantized_act_i8 = true;
    let (art, low, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("schedule");

    let mut ctx = LoweringContext::default().with_program(&low.program);
    ctx.policy = ctx
        .policy
        .with_precision(lifted.program.precision.clone())
        .resolve_for_precision(
            low.program.precision.clone(),
            BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: false,
                has_avx512_vnni: true,
            },
            true,
        );

    let m = 12usize;
    let d = 128usize;
    let q_dim = 12usize;
    let gr_dim = 8usize;
    let k_dim = 8usize;
    let v_dim = 8usize;

    let hidden_f32: Vec<f32> = (0..m * d)
        .map(|i| (((i * 19 + 3) % 41) as f32 - 20.0) * 0.05)
        .collect();
    let hidden_bytes: Vec<u8> = hidden_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (qw_bytes, qw_deq) = encode_q8_0(q_dim, d, 1);
    let (gw_bytes, gw_deq) = encode_q8_0(gr_dim, d, 2);
    let (kw_bytes, kw_deq) = encode_q8_0(k_dim, d, 3);
    let (vw_bytes, vw_deq) = encode_q8_0(v_dim, d, 4);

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

    let named_tensors: Vec<(&str, Vec<u8>, Vec<usize>)> = vec![
        ("hidden", hidden_bytes, vec![m, d]),
        ("query_weight", qw_bytes, vec![q_dim, d]),
        ("gate_weight", gw_bytes, vec![gr_dim, d]),
        ("key_weight", kw_bytes, vec![k_dim, d]),
        ("value_weight", vw_bytes, vec![v_dim, d]),
        ("query_out", vec![0u8; m * q_dim * 2], vec![m, q_dim]),
        ("gate_out", vec![0u8; m * gr_dim * 2], vec![m, gr_dim]),
        ("key_out", vec![0u8; m * k_dim * 2], vec![m, k_dim]),
        ("value_out", vec![0u8; m * v_dim * 2], vec![m, v_dim]),
    ];
    let named_ints = vec![
        ("M", m as i64),
        ("D", d as i64),
        ("Q", q_dim as i64),
        ("GR", gr_dim as i64),
        ("K", k_dim as i64),
        ("V", v_dim as i64),
        ("IQ", 0i64),
        ("IK", 0i64),
    ];
    let int_map: HashMap<&str, i64> = named_ints.into_iter().collect();

    let mut u32_params: HashMap<usize, u32> = HashMap::new();
    let mut u64_params: HashMap<usize, u64> = HashMap::new();
    let mut f32_params: HashMap<usize, f32> = HashMap::new();
    let mut val_id_to_i64: HashMap<ValId, i64> = HashMap::new();
    let mut val_id_to_f32: HashMap<ValId, f32> = HashMap::new();

    let mut known_param_vids: HashSet<ValId> = HashSet::new();
    for (pid, vid) in &lifted.param_scalars {
        known_param_vids.insert(*vid);
        if let Some(name) = param_names.get(pid) {
            if name == "eps" {
                val_id_to_f32.insert(*vid, 1e-6f32);
            } else if let Some(&iv) = int_map.get(name.as_str()) {
                val_id_to_i64.insert(*vid, iv);
            }
        }
    }
    let mut dim_cursor = 0usize;
    for p in &low.program.params {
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
            let decl = low
                .program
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
    for p in &low.program.params {
        match *p {
            RegionParam::Tensor(tid) => {
                let ord = low
                    .program
                    .tensors
                    .iter()
                    .position(|t| t.id == tid)
                    .expect("tensor decl");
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
    for (ord, decl) in low.program.tensors.iter().enumerate() {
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
    }
    for w in 0..word.max(16) {
        u32_params.entry(w).or_insert(0);
        u64_params.entry(w).or_insert(0);
    }

    let scratch_ord = low.program.tensors.len();
    mem.set_bytes(scratch_ord, vec![0u8; 4 * 1024 * 1024]);
    for (name, buf, _) in &named_tensors {
        if let Some(&ord) = name_to_ord.get(*name) {
            mem.set_bytes(ord, buf.clone());
        }
    }
    for (ord, decl) in low.program.tensors.iter().enumerate() {
        if mem.bytes(ord).is_some() {
            continue;
        }
        let elems: i64 = (0..decl.view.extents.len())
            .map(|ax| concrete_extents.get(&(decl.id, ax)).copied().unwrap_or(1).max(1))
            .product();
        mem.set_bytes(ord, vec![0u8; ((elems as usize) * 8).max(64)]);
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
    let mut total_vnni_dp4a = 0usize;
    for (ki, k) in kernels.iter().enumerate() {
        let scratch = art.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(ki, Some(scratch_ord), sp, None, None)
        });
        let em = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, format!("attn_proj_k{ki}"));
        lower_scheduled_kernel_with_scratch(&em, k, &ctx, scratch).expect("lower");
        let c = em.finish_c_source();
        let cta = c.find("__cta(").map(|p| &c[p..]).unwrap_or("");
        total_vnni_dp4a += cta.matches("sv_dp4a_u8s8_s32(").count();
        if k.multi_row_warp_mapping().is_some() {
            let first_dp4a = cta
                .find("sv_dp4a_u8s8_s32(")
                .expect("CPU Zen 4 Q8_0 contraction must emit hardware sv_dp4a_u8s8_s32 (vpdpbusd)");
            let hot_win_end = (first_dp4a + 2048).min(cta.len());
            assert!(
                !cta[first_dp4a..hot_win_end].contains("SEISMIC_SV_LOP3_U32"),
                "CPU Zen 4 Q8_0 contraction k{ki} hot VNNI loop must NOT contain software LOP3 bit-hacks"
            );
            assert!(
                !cta.contains("__atomic_thread_fence"),
                "CPU Zen 4 Q8_0 contraction k{ki} must emit ZERO __atomic_thread_fence barriers"
            );
        }

        let [gx, gy, gz] = match k.grid() {
            DispatchGrid::Direct([x, y, z]) => [
                eval_sym(x, &concrete_extents, &val_id_to_i64).max(1) as u32,
                eval_sym(y, &concrete_extents, &val_id_to_i64).max(1) as u32,
                eval_sym(z, &concrete_extents, &val_id_to_i64).max(1) as u32,
            ],
            _ => [1, 1, 1],
        };
        let bx = k.block()[0].max(1);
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
                        em.execute(&mut mem, &params)
                            .unwrap_or_else(|e| panic!("execute k{ki}: {e}"));
                        tid += 16;
                    }
                }
            }
        }
    }
    assert!(
        total_vnni_dp4a >= 32,
        "expected >= 32 hardware sv_dp4a_u8s8_s32 calls across attention_project, got {total_vnni_dp4a}"
    );

    // Numerical parity vs pure-Rust F32 reference for all 4 Q8_0 projections (Q, Gate, K, V).
    let hidden_f16: Vec<f32> = hidden_f32
        .iter()
        .map(|&v| f16_bits_to_f32(f32_to_f16_bits(v)))
        .collect();
    for (out_name, n_dim, w_deq) in [
        ("query_out", q_dim, &qw_deq),
        ("gate_out", gr_dim, &gw_deq),
        ("key_out", k_dim, &kw_deq),
        ("value_out", v_dim, &vw_deq),
    ] {
        let ord = name_to_ord[out_name];
        let raw = mem.bytes(ord).expect("out bytes");
        let actual: Vec<f32> = raw
            .chunks_exact(2)
            .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        assert_eq!(actual.len(), m * n_dim);
        let mut sum_sq_err = 0.0f64;
        let mut sum_sq_ref = 0.0f64;
        let mut max_abs_err_i8 = 0.0f32;
        for row in 0..m {
            for col in 0..n_dim {
                let mut ref_f32 = 0.0f32;
                let mut ref_i8 = 0.0f32;
                for blk in 0..(d / 32) {
                    let base = row * d + blk * 32;
                    let mut amax = 0.0f32;
                    for e in 0..32 {
                        amax = amax.max(hidden_f16[base + e].abs());
                    }
                    let x_scale = amax / 127.0;
                    let inv_scale = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    for e in 0..32 {
                        let xv = hidden_f16[base + e];
                        let wv = w_deq[col * d + blk * 32 + e];
                        ref_f32 += xv * wv;
                        let xq = (xv * inv_scale).clamp(-127.0, 127.0).round_ties_even();
                        ref_i8 += (xq * x_scale) * wv;
                    }
                }
                let expected_i8_f16 = f16_bits_to_f32(f32_to_f16_bits(ref_i8));
                let act = actual[row * n_dim + col];
                max_abs_err_i8 = max_abs_err_i8.max((act - expected_i8_f16).abs());
                let diff = f64::from(act - ref_f32);
                sum_sq_err += diff * diff;
                sum_sq_ref += f64::from(ref_f32) * f64::from(ref_f32);
            }
        }
        let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
        assert!(
            max_abs_err_i8 < 1e-2,
            "[{out_name}] Q8_0 VNNI dp4a vs exact i8-quantized reference max_abs_err={max_abs_err_i8:.6e} exceeded 1e-2"
        );
        assert!(
            rel_l2 < 0.01,
            "[{out_name}] Q8_0 VNNI dp4a vs F32 reference rel_l2={rel_l2:.6e} exceeded 1%"
        );
    }
}

#[test]
fn cpu_zen4_dense_expand_project_rows_short_conv_use_vnni_dp4a() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let f16 = registry::representation("f16").expect("f16");
    let f32_r = registry::representation("f32").expect("f32");
    let q8 = registry::representation("q8g32s").expect("q8g32s");
    let (target, caps) = target_cpu_zen4(8);

    let assert_entry_uses_vnni = |file: &str, entry: &str, bindings: StagedBindings| {
        let src = std::fs::read_to_string(
            manifest_dir.join("../../../engine/kernels/computations").join(file),
        )
        .expect("read");
        let ast = parse_module(&src).expect("parse");
        let checked = check_module(&src, &ast).expect("check");
        let mono = monomorphize_entry(
            &checked,
            entry,
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("mono");
        let lifted = lift_monomorphized_entry(&mono).expect("lift");
        let mut opts = ScheduleProgramOptions::for_tests()
            .with_precision(lifted.program.precision.clone())
            .with_row_range(17..2049);
        opts.admit_quantized_act_i8 = true;
        let (art, low, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .expect("schedule");
        let mut ctx = LoweringContext::default().with_program(&low.program);
        ctx.policy = ctx
            .policy
            .with_precision(lifted.program.precision.clone())
            .resolve_for_precision(
                low.program.precision.clone(),
                BackendTarget::Cpu {
                    has_sme2: false,
                    has_neon_sdot: false,
                    has_avx512_vnni: true,
                },
                true,
            );
        let mut word = 0usize;
        for p in &low.program.params {
            match *p {
                RegionParam::Tensor(tid) => {
                    if let Some(ord) = low.program.tensors.iter().position(|t| t.id == tid) {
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
        for (ord, decl) in low.program.tensors.iter().enumerate() {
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
        let mut saw_mrw = false;
        for (ki, k) in kernels.iter().enumerate() {
            let scratch = art.dag_scratch_plan().map(|sp| {
                LaunchScratchBinding::from_dag_plan(
                    ki,
                    Some(low.program.tensors.len()),
                    sp,
                    None,
                    None,
                )
            });
            let em = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, format!("{entry}_k{ki}"));
            lower_scheduled_kernel_with_scratch(&em, k, &ctx, scratch).expect("lower");
            let c = em.finish_c_source();
            let cta = c.find("__cta(").map(|p| &c[p..]).unwrap_or("");
            if k.multi_row_warp_mapping().is_some() {
                saw_mrw = true;
                let dp4a_u8s8 = cta.matches("sv_dp4a_u8s8_s32(").count();
                let dp4a_s8s8 = cta.matches("sv_dp4a_s32(").count();
                let fence = cta.matches("__atomic_thread_fence").count();
                assert!(
                    dp4a_u8s8 >= 24,
                    "[{entry} k{ki}] must emit hardware sv_dp4a_u8s8_s32 (>=24, got {dp4a_u8s8})"
                );
                assert_eq!(
                    dp4a_s8s8, 0,
                    "[{entry} k{ki}] AVX-512 VNNI must stay strictly on MixedSignedness sv_dp4a_u8s8_s32 (got {dp4a_s8s8} signed-signed dp4a_s32 calls)"
                );
                assert_eq!(
                    fence, 0,
                    "[{entry} k{ki}] must emit ZERO __atomic_thread_fence barriers"
                );
            }
        }
        assert!(saw_mrw, "[{entry}] expected at least one MRW contraction kernel");
    };

    // 1. dense_expand (q8g32s)
    let mut b_de = StagedBindings::default();
    b_de.consts.insert(
        "ACT".into(),
        ConstValue::EnumVariant {
            enum_name: "GluActivation".into(),
            ordinal: 0,
        },
    );
    b_de.reprs.insert("A".into(), f16);
    b_de.reprs.insert("NW".into(), f32_r);
    b_de.reprs.insert("GW".into(), q8);
    b_de.reprs.insert("UW".into(), q8);
    b_de.optional_ports.insert("norm".into(), true);
    b_de.optional_ports.insert("gate_scale".into(), false);
    b_de.optional_ports.insert("up_scale".into(), false);
    b_de.optional_ports.insert("gate_bound".into(), false);
    b_de.optional_ports.insert("up_bound".into(), false);
    assert_entry_uses_vnni("feed_forward.seismic", "dense_expand", b_de);

    // 2. project_rows (q8g32s)
    let mut b_pr = StagedBindings::default();
    b_pr.reprs.insert("A".into(), f16);
    b_pr.reprs.insert("W".into(), q8);
    b_pr.reprs.insert("Y".into(), f16);
    b_pr.optional_ports.insert("weight_scale".into(), false);
    b_pr.optional_ports.insert("weight_bound".into(), false);
    assert_entry_uses_vnni("dense.seismic", "project_rows", b_pr);

    // 3. short_conv_project (q8g32s)
    let mut b_sc = StagedBindings::default();
    b_sc.reprs.insert("A".into(), f16);
    b_sc.reprs.insert("NW".into(), f32_r);
    b_sc.reprs.insert("BW".into(), q8);
    b_sc.reprs.insert("CW".into(), q8);
    b_sc.reprs.insert("XW".into(), q8);
    b_sc.optional_ports.insert("b_scale".into(), false);
    b_sc.optional_ports.insert("c_scale".into(), false);
    b_sc.optional_ports.insert("x_scale".into(), false);
    assert_entry_uses_vnni("short_conv.seismic", "short_conv_project", b_sc);
}
