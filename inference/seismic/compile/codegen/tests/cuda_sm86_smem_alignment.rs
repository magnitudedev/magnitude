//! Static 16-byte SMEM alignment verification for every `ldmatrix`, `ld.shared.v4`,
//! and `st.shared.v4` instruction in `short_conv_project` and `dense_expand` on CUDA `sm_86`.

use std::collections::HashMap;

use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchBinding, LoweringContext,
};
use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::types::DType;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
};
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::{LoopProgram, RegionParam, TensorId, TensorRole};
use seismic_operand::recipe::PackedDotSignMode;
use seismic_operand::{
    BackendTarget, DeviceCapabilities, DeviceSpec, DialectVersionFloor, EmpiricalRateInterval,
    EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind, HostNode, MatrixAtomScope,
    MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport, MemoryBackingKind,
    MemoryLevelSpec, OnChipHierarchySpec, PackedDotSpec, PhysicalIdentity, RateUnits,
    StorageCapabilities, SubgroupContract, SubgroupOps, TargetCapabilities, TimingBoundary,
};
use seismic_schedule::{
    plan_program_scratch_workspace, ScheduleProgramOptions, StepNode,
};

fn computations_src(file: &str) -> String {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir
        .join("../../../engine/kernels/computations")
        .join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn target_cuda_sm86_full() -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let mk = |m, n, k, a, b, acc| MatrixAtomSpec {
        m,
        n,
        k,
        a,
        b,
        acc,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x86; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![
                mk(16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
                mk(16, 8, 16, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32),
                mk(16, 8, 8, MatrixElem::TF32, MatrixElem::TF32, MatrixElem::F32),
                mk(16, 8, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32),
            ],
            packed_dots: vec![PackedDotSpec {
                lanes_per_acc: 4,
                input_bits: 8,
                intermediate_bits: 32,
                acc_bits: 32,
                saturates_intermediate: false,
                saturates_acc: false,
                packed_4x8_input: true,
                hardware_accelerated: true,
                sign_modes: vec![
                    PackedDotSignMode::SignedSigned,
                    PackedDotSignMode::UnsignedUnsigned,
                    PackedDotSignMode::MixedSignedness,
                ],
            }],
            storage: StorageCapabilities {
                storage_buffer_16bit: true,
                storage_buffer_8bit: true,
                push_constant_16bit: true,
                workgroup_16bit: true,
                workgroup_explicit_layout_16bit: true,
                workgroup_8bit: true,
                buffer_device_address: true,
                descriptor_only_fallback: false,
                max_storage_buffer_range: u64::MAX,
                min_storage_buffer_offset_alignment: 16,
                native_shared_load_width_bytes: 16,
                device_coherent_memory: true,
                shader_int8: true,
                shader_int16: true,
                shader_float16: true,
                shader_int64: true,
                buffer_int64_atomics: true,
                workgroup_int64_atomics: true,
                shader_fma_float16: true,
                shader_fma_float32: true,
                shader_fma_float64: true,
            },
            float_controls: Default::default(),
            execution_mode_edges: vec![],
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 48,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: 99 * 1024,
            max_static_smem_bytes_per_cta: 48 * 1024,
            reserved_smem_bytes_per_cta: 1024,
            max_param_bytes: 4096,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: Some(32),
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
                    effective_knee_bytes: Some(96 * 1024),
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
            service_rates: vec![
                EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(35_600.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
                EmpiricalServiceRate {
                    service: HardwareServiceKind::MatrixCompute,
                    operation: "mma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(142_000.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
            ],
            barrier_overhead_ns: exact(18.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(2500.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..82).collect(),
        },
    )
    .expect("valid SM86 DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 86,
            has_nvfp4_mma: false,
            has_dp4a: true,
            has_bf16: true,
        },
        2048,
    );
    (target, caps)
}

fn build_lowering_ctx(
    program: &LoopProgram,
    caps: TargetCapabilities,
    precision: PrecisionContract,
    supports_poll: bool,
    dag_scratch_tids: &std::collections::HashSet<TensorId>,
) -> LoweringContext {
    let mut ctx = LoweringContext::default().with_program(program);
    ctx.policy = ctx
        .policy
        .clone()
        .resolve_for_precision(precision, caps.backend, supports_poll);

    let mut next_buf_ord = 0usize;
    let mut next_word = 0usize;
    for decl in &program.tensors {
        if decl.role != TensorRole::Scratch {
            ctx.abi.tensor_ordinals.insert(decl.id, next_buf_ord);
            next_buf_ord += 1;
        }
        for axis in 0..decl.view.extents.len() {
            ctx.abi.extent_params.insert((decl.id, axis), next_word);
            next_word += 1;
        }
        if decl.view.slab.is_some() {
            ctx.abi.slab_rows_words.insert(decl.id, next_word);
            next_word += 1;
        }
    }
    for decl in &program.tensors {
        if decl.role == TensorRole::Scratch && !dag_scratch_tids.contains(&decl.id) {
            ctx.abi.tensor_ordinals.insert(decl.id, next_buf_ord);
            next_buf_ord += 1;
        }
    }
    for param in &program.params {
        if let RegionParam::Scalar(vid, dtype) = *param {
            ctx.abi.param_words.insert(vid, next_word);
            next_word += if matches!(dtype, DType::U64) { 2 } else { 1 };
        }
    }
    let _ = next_buf_ord;
    ctx
}

/// Known-bits abstract domain for static mod-16 alignment of 32-bit PTX SMEM addresses.
/// For every bit `i` where `(mask >> i) & 1 == 1`, bit `i` of the value is known to be `(val >> i) & 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KnownBits {
    mask: u32,
    val: u32,
}

impl KnownBits {
    const UNKNOWN: Self = Self { mask: 0, val: 0 };
    const ALIGNED_16: Self = Self {
        mask: 0xF,
        val: 0,
    };

    const fn exact(v: u32) -> Self {
        Self {
            mask: u32::MAX,
            val: v,
        }
    }

    const fn as_const(self) -> Option<u32> {
        if self.mask == u32::MAX {
            Some(self.val)
        } else {
            None
        }
    }

    const fn trailing_known_zeros(self) -> u32 {
        (self.mask & !self.val).trailing_ones()
    }

    const fn is_aligned_16(self) -> bool {
        (self.mask & 0xF) == 0xF && (self.val & 0xF) == 0
    }

    fn add(self, other: Self) -> Self {
        if let (Some(a), Some(b)) = (self.as_const(), other.as_const()) {
            return Self::exact(a.wrapping_add(b));
        }
        // Known contiguous low bits starting from bit 0 are closed under addition.
        let low_k = self.mask.trailing_ones().min(other.mask.trailing_ones());
        let low_mask = if low_k == 32 {
            u32::MAX
        } else {
            (1u32 << low_k) - 1
        };
        Self {
            mask: low_mask,
            val: self.val.wrapping_add(other.val) & low_mask,
        }
    }

    fn sub(self, other: Self) -> Self {
        if let (Some(a), Some(b)) = (self.as_const(), other.as_const()) {
            return Self::exact(a.wrapping_sub(b));
        }
        let low_k = self.mask.trailing_ones().min(other.mask.trailing_ones());
        let low_mask = if low_k == 32 {
            u32::MAX
        } else {
            (1u32 << low_k) - 1
        };
        Self {
            mask: low_mask,
            val: self.val.wrapping_sub(other.val) & low_mask,
        }
    }

    fn mul(self, other: Self) -> Self {
        if let (Some(a), Some(b)) = (self.as_const(), other.as_const()) {
            return Self::exact(a.wrapping_mul(b));
        }
        let tz = (self.trailing_known_zeros() + other.trailing_known_zeros()).min(32);
        let tz_mask = if tz == 32 { u32::MAX } else { (1u32 << tz) - 1 };
        let low_k = self.mask.trailing_ones().min(other.mask.trailing_ones());
        let low_mask = if low_k == 32 {
            u32::MAX
        } else {
            (1u32 << low_k) - 1
        };
        let mask = tz_mask | low_mask;
        Self {
            mask,
            val: self.val.wrapping_mul(other.val) & mask,
        }
    }

    fn shl(self, shift: Self) -> Self {
        if let Some(s) = shift.as_const() {
            if s >= 32 {
                return Self::exact(0);
            }
            let low_ones = (1u32 << s) - 1;
            return Self {
                mask: (self.mask << s) | low_ones,
                val: self.val << s,
            };
        }
        Self::UNKNOWN
    }

    fn bitand(self, other: Self) -> Self {
        let zero_a = self.mask & !self.val;
        let zero_b = other.mask & !other.val;
        let one_a = self.mask & self.val;
        let one_b = other.mask & other.val;
        let zeros = zero_a | zero_b;
        let ones = one_a & one_b;
        Self {
            mask: zeros | ones,
            val: ones,
        }
    }

    fn bitxor(self, other: Self) -> Self {
        let mask = self.mask & other.mask;
        Self {
            mask,
            val: (self.val ^ other.val) & mask,
        }
    }

    fn join(self, other: Self) -> Self {
        let same = !(self.val ^ other.val);
        let mask = self.mask & other.mask & same;
        Self {
            mask,
            val: self.val & mask,
        }
    }
}

fn parse_u32_imm(tok: &str) -> Option<u32> {
    let t = tok.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u32>().ok()
    }
}

/// Statically verify that EVERY `ldmatrix.*`, `ld.shared.v4.*`, and `st.shared.v4.*`
/// in `ptx` uses a provably 16-byte aligned SMEM address register.
fn assert_ptx_16b_shared_alignment(label: &str, ptx: &str) -> (usize, usize) {
    let mut shared_syms: HashMap<String, u32> = HashMap::new();
    let mut regs: HashMap<String, KnownBits> = HashMap::new();
    let mut ldmatrix_count = 0usize;
    let mut v4_shared_count = 0usize;

    let eval_op = |tok: &str,
                   regs: &HashMap<String, KnownBits>,
                   shared_syms: &HashMap<String, u32>|
     -> KnownBits {
        let t = tok.trim();
        if let Some(v) = parse_u32_imm(t) {
            KnownBits::exact(v)
        } else if let Some(&align) = shared_syms.get(t) {
            if align >= 16 {
                KnownBits::ALIGNED_16
            } else {
                KnownBits::UNKNOWN
            }
        } else if t == "__seismic_dyn_smem" {
            KnownBits::ALIGNED_16
        } else {
            regs.get(t).copied().unwrap_or(KnownBits::UNKNOWN)
        }
    };

    for (line_no, raw_line) in ptx.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        if line.starts_with(".shared ") || line.starts_with(".extern .shared ") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if let Some(pos) = parts.iter().position(|&p| p == ".align") {
                if let Some(align) = parts.get(pos + 1).and_then(|s| s.parse::<u32>().ok()) {
                    if let Some(last) = parts.last() {
                        let name = last
                            .trim_end_matches(';')
                            .split('[')
                            .next()
                            .unwrap_or("")
                            .to_string();
                        shared_syms.insert(name, align);
                    }
                }
            }
            continue;
        }
        let body = if line.starts_with('@') {
            line.split_once(char::is_whitespace)
                .map_or("", |(_, rest)| rest.trim())
        } else {
            line
        };
        let body = body.trim_end_matches(';').trim();
        let Some((op, args_str)) = body.split_once(char::is_whitespace) else {
            continue;
        };
        let args_str = args_str.trim();

        if op.starts_with("ldmatrix.")
            || op.starts_with("ld.shared.v4.")
            || op.starts_with("st.shared.v4.")
        {
            if op.starts_with("ldmatrix.") {
                ldmatrix_count += 1;
            } else {
                v4_shared_count += 1;
            }
            let addr_start = args_str
                .find('[')
                .unwrap_or_else(|| panic!("[{label}] line {line_no}: missing '[' in `{line}`"));
            let addr_end = args_str[addr_start..]
                .find(']')
                .map(|i| addr_start + i)
                .unwrap_or_else(|| panic!("[{label}] line {line_no}: missing ']' in `{line}`"));
            let addr_expr = args_str[addr_start + 1..addr_end].trim();
            let align = if let Some((base, off)) = addr_expr.split_once('+') {
                eval_op(base, &regs, &shared_syms).add(eval_op(off, &regs, &shared_syms))
            } else {
                eval_op(addr_expr, &regs, &shared_syms)
            };
            assert!(
                align.is_aligned_16(),
                "[{label}] line {line_no}: 16-byte SMEM op `{line}` has non-16B-aligned address `{addr_expr}` (abstract mod-16 = {align:?})"
            );
            continue;
        }

        let args: Vec<&str> = args_str.split(',').map(str::trim).collect();
        if args.is_empty() || !args[0].starts_with("%r") {
            continue;
        }
        let dst = args[0].to_string();
        let val = match op {
            "mov.u32" | "mov.b32" if args.len() == 2 => eval_op(args[1], &regs, &shared_syms),
            "add.u32" | "add.s32" if args.len() == 3 => {
                eval_op(args[1], &regs, &shared_syms).add(eval_op(args[2], &regs, &shared_syms))
            }
            "sub.u32" | "sub.s32" if args.len() == 3 => {
                eval_op(args[1], &regs, &shared_syms).sub(eval_op(args[2], &regs, &shared_syms))
            }
            "mul.lo.u32" | "mul.lo.s32" if args.len() == 3 => {
                eval_op(args[1], &regs, &shared_syms).mul(eval_op(args[2], &regs, &shared_syms))
            }
            "mad.lo.u32" | "mad.lo.s32" if args.len() == 4 => eval_op(args[1], &regs, &shared_syms)
                .mul(eval_op(args[2], &regs, &shared_syms))
                .add(eval_op(args[3], &regs, &shared_syms)),
            "shl.b32" if args.len() == 3 => {
                eval_op(args[1], &regs, &shared_syms).shl(eval_op(args[2], &regs, &shared_syms))
            }
            "and.b32" if args.len() == 3 => {
                eval_op(args[1], &regs, &shared_syms).bitand(eval_op(args[2], &regs, &shared_syms))
            }
            "xor.b32" if args.len() == 3 => {
                eval_op(args[1], &regs, &shared_syms).bitxor(eval_op(args[2], &regs, &shared_syms))
            }
            "selp.u32" | "selp.b32" if args.len() == 4 => {
                eval_op(args[1], &regs, &shared_syms).join(eval_op(args[2], &regs, &shared_syms))
            }
            _ => KnownBits::UNKNOWN,
        };
        regs.insert(dst, val);
    }

    (ldmatrix_count, v4_shared_count)
}

fn compile_and_audit_entry_sm86(
    file: &str,
    entry_name: &str,
    bindings: StagedBindings,
    label: &str,
) -> (usize, usize) {
    let src = computations_src(file);
    let ast = parse_module(&src).expect("parse");
    let checked = check_module(&src, &ast).expect("check");
    let mono = monomorphize_entry(
        &checked,
        entry_name,
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize");
    let lifted = lift_monomorphized_entry(&mono).expect("lift");
    let (target, caps) = target_cuda_sm86_full();
    let mut opts = ScheduleProgramOptions::for_device(&target)
        .with_precision(lifted.program.precision.clone())
        .with_row_range(17..2049);
    opts.admit_quantized_act_i8 = true;
    let (artifact, lowered, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("schedule");
    let loop_prog = &lowered.program;

    let dag_scratch_tids: std::collections::HashSet<TensorId> = artifact
        .dag_scratch_plan()
        .map(|sp| {
            sp.allocations
                .keys()
                .filter_map(|k| match *k {
                    seismic_schedule::ScratchValueKey::Tensor(tid) => Some(tid),
                    _ => None,
                })
                .chain(sp.val_tensors.values().copied())
                .collect()
        })
        .unwrap_or_default();
    let kernels: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|s| match s {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    let scratch_decls: Vec<_> = loop_prog
        .tensors
        .iter()
        .filter(|d| d.role == TensorRole::Scratch)
        .collect();
    let all_scratches: std::collections::HashSet<TensorId> =
        scratch_decls.iter().map(|d| d.id).collect();
    let kernel_refs: Vec<(
        std::collections::HashSet<seismic_loop_ir::ValId>,
        std::collections::HashSet<TensorId>,
    )> = kernels
        .iter()
        .map(|_| (std::collections::HashSet::new(), all_scratches.clone()))
        .collect();
    let ws = plan_program_scratch_workspace(
        loop_prog,
        artifact.dag_scratch_plans(),
        &kernels,
        &scratch_decls,
        &std::collections::HashSet::new(),
        &kernel_refs,
    )
    .expect("plan_program_scratch_workspace");
    let ws_packed_tids: std::collections::HashSet<TensorId> = dag_scratch_tids
        .iter()
        .copied()
        .chain(ws.intra_stage_allocations.iter().map(|a| a.tensor))
        .collect();
    let mut ctx = build_lowering_ctx(
        loop_prog,
        caps,
        lifted.program.precision.clone(),
        target.limits().supports_in_dispatch_host_poll,
        &ws_packed_tids,
    );
    let direct_abi = ctx.abi.direct_launch_abi();
    let ws_ord = direct_abi.buffer_count;
    for alloc in &ws.intra_stage_allocations {
        ctx.abi.tensor_ordinals.insert(alloc.tensor, ws_ord);
    }

    let mut total_ldm = 0usize;
    let mut total_v4 = 0usize;
    for (k_idx, kernel) in kernels.iter().enumerate() {
        let scratch = LaunchScratchBinding::from_workspace_plan(
            k_idx,
            Some(ws_ord),
            &ws,
            artifact.dag_scratch_plans(),
            None,
        );
        let mut abi = direct_abi;
        abi.buffer_count += 1;
        let emitter = PtxEmitter::new(PtxTarget::SM86, &format!("{entry_name}_k{k_idx}"), abi);
        lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, Some(scratch))
            .unwrap_or_else(|e| panic!("[{label}] k{k_idx} lower ptx failed: {e}"));
        let ptx = emitter.finish();
        let (ldm, v4) = assert_ptx_16b_shared_alignment(&format!("{label}/k{k_idx}"), &ptx);
        total_ldm += ldm;
        total_v4 += v4;
    }
    (total_ldm, total_v4)
}

#[test]
fn short_conv_project_and_dense_expand_sm86_smem_16b_aligned() {
    for act in ["f16", "bf16"] {
        let mut b = StagedBindings::default();
        b.reprs
            .insert("A".into(), registry::representation(act).unwrap());
        b.reprs
            .insert("NW".into(), registry::representation("f32").unwrap());
        let q8 = registry::representation("q8g32s").unwrap();
        for r in ["BW", "CW", "XW"] {
            b.reprs.insert(r.into(), q8);
        }
        b.optional_ports.insert("b_scale".into(), false);
        b.optional_ports.insert("c_scale".into(), false);
        b.optional_ports.insert("x_scale".into(), false);

        let (ldm, _v4) = compile_and_audit_entry_sm86(
            "short_conv.seismic",
            "short_conv_project",
            b,
            &format!("short_conv_project[{act},q8g32s]"),
        );
        assert!(
            ldm > 0,
            "short_conv_project[{act},q8g32s] prefill on sm_86 must emit ldmatrix instructions"
        );
    }

    for act in ["f16", "bf16"] {
        let mut b = StagedBindings::default();
        b.consts.insert(
            "ACT".into(),
            ConstValue::EnumVariant {
                enum_name: "GluActivation".into(),
                ordinal: 0, // Silu
            },
        );
        b.reprs
            .insert("A".into(), registry::representation(act).unwrap());
        b.reprs
            .insert("NW".into(), registry::representation("f32").unwrap());
        let q8 = registry::representation("q8g32s").unwrap();
        b.reprs.insert("GW".into(), q8);
        b.reprs.insert("UW".into(), q8);
        b.optional_ports.insert("norm".into(), true);
        b.optional_ports.insert("gate_scale".into(), false);
        b.optional_ports.insert("up_scale".into(), false);
        b.optional_ports.insert("gate_bound".into(), false);
        b.optional_ports.insert("up_bound".into(), false);

        let (ldm, _v4) = compile_and_audit_entry_sm86(
            "feed_forward.seismic",
            "dense_expand",
            b,
            &format!("dense_expand[{act},q8g32s]"),
        );
        assert!(
            ldm > 0,
            "dense_expand[{act},q8g32s] prefill on sm_86 must emit ldmatrix instructions"
        );
    }
}
