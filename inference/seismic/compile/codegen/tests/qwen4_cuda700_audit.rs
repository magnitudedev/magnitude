//! Offline static + PTX audit for Qwen4-35B-A3B CUDA `sm_86` (RTX 3090)
//! `CUDA_ERROR_ILLEGAL_ADDRESS (700)` root-cause isolation.
//!
//! Compiles Qwen4-only `computations` entries (`stream_mix_*`, `stream_join`,
//! `stream_collapse`, `repeat_rows`, `ngram_rows`, `stored_rows`, `ngram_gate`,
//! `ngram_add`, `ngram_inject`, `routed_route`, `routed_expand`,
//! `routed_output`, `routed_group`, `routed_combine`, including quantized
//! `nvfp4g16@rows32` / `gguf_nvfp4` / `q4k` / `q8g32s` variants) for CUDA
//! `sm_86` with production `max_grid_dim = Some([2_147_483_647, 65_535, 65_535])`
//! at both `batch_m = 1` (decode) and `batch_m = 64` (prefill).
//!
//! Root cause isolated:
//!   `inference/seismic/compile/loop-ir/src/compute/lift_ast.rs` (`lift_if` L8308-8350,
//!   `lift_if_let` L8365-8520, and `Stmt::For` -> `Statement::SeqFor` L354-374)
//!   unconditionally restores `self.scalars = scalars_before` without emitting
//!   `Statement::If { joins }` or loop-carried `SeqFor` scalar carries.
//!   In `ngram_rows` (`computations/ngram.seismic:55-80`), `if stored == 0u32 { cut = true; }`
//!   becomes an empty branch, `cut` remains statically `false`, `if !cut` is
//!   constant-folded to always-taken, and on warm-up decode token 0 (`stored == 0u32`
//!   from zero-initialized `window`), `prev = stored - 1u32` underflows to
//!   `0xFFFF_FFFF` and loads `map[0xFFFF_FFFF]` (`&map[0] + 16 GiB`) -> instant
//!   `CUDA_ERROR_ILLEGAL_ADDRESS (700)`.

use std::collections::{BTreeMap, HashMap, HashSet};

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchBinding, LoweringContext,
};
use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::program::ast::{ConstTypeAst, ReprBoundAst, StagedParamAst};
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, CheckedProgram, ConstValue, StagedBindings,
};
use seismic_loop_ir::compute::lift::{lift_monomorphized_entry, LiftedKernelEntry};
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::{LoopProgram, RegionParam, SymExpr, TensorId, TensorRole, ValId};
use seismic_operand::{
    BackendTarget, CpuArchKind, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    HardExecutionLimits, MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
    MatrixScaleSupport, OnChipHierarchySpec, PhysicalIdentity, StorageCapabilities,
    SubgroupContract, SubgroupOps, TargetCapabilities,
};
use seismic_schedule::{
    AxisBinding, CompiledArtifact, ScheduleProgramOptions, StepNode,
};

fn computations_src(file: &str) -> String {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir
        .join("../../../engine/kernels/computations")
        .join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn target_rtx3090_sm86(batch_m: u32) -> (DeviceSpec, TargetCapabilities) {
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Host {
            machine: "cuda-sm86".into(),
        },
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![
                MatrixAtomSpec {
                    m: 16,
                    n: 8,
                    k: 16,
                    a: MatrixElem::F16,
                    b: MatrixElem::F16,
                    acc: MatrixElem::F32,
                    scope: MatrixAtomScope::Subgroup,
                    required_subgroup_size: Some(32),
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::ExplicitLaneMap,
                    saturating_accumulation: false,
                    mode_edge_index: None,
                    loader_a: None,
                    loader_b: None,
                },
                MatrixAtomSpec {
                    m: 16,
                    n: 8,
                    k: 16,
                    a: MatrixElem::BF16,
                    b: MatrixElem::BF16,
                    acc: MatrixElem::F32,
                    scope: MatrixAtomScope::Subgroup,
                    required_subgroup_size: Some(32),
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::ExplicitLaneMap,
                    saturating_accumulation: false,
                    mode_edge_index: None,
                    loader_a: None,
                    loader_b: None,
                },
                MatrixAtomSpec {
                    m: 16,
                    n: 8,
                    k: 32,
                    a: MatrixElem::S8,
                    b: MatrixElem::S8,
                    acc: MatrixElem::S32,
                    scope: MatrixAtomScope::Subgroup,
                    required_subgroup_size: Some(32),
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::ExplicitLaneMap,
                    saturating_accumulation: false,
                    mode_edge_index: None,
                    loader_a: None,
                    loader_b: None,
                },
            ],
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                workgroup_16bit: true,
                storage_buffer_16bit: true,
                shader_float16: true,
                shader_int8: true,
                shader_int16: true,
                shader_int64: true,
                buffer_int64_atomics: true,
                shader_fma_float32: true,
                ..Default::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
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
            max_smem_bytes_per_cta: 96 * 1024,
            max_static_smem_bytes_per_cta: 96 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        },
        OnChipHierarchySpec::default(),
    )
    .expect("valid cuda-sm86 DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 86,
            has_nvfp4_mma: false,
            has_dp4a: true,
            has_bf16: true,
        },
        batch_m,
    );
    (target, caps)
}

#[path = "../../tests/ports.rs"]
mod ports;

fn default_bindings(
    checked: &CheckedProgram,
    entry_name: &str,
    optional_present: bool,
    repr_override: &[(&str, &str)],
    const_override: &[(&str, ConstValue)],
    optional_override: &[(&str, bool)],
) -> StagedBindings {
    let entry = checked
        .entries
        .get(entry_name)
        .unwrap_or_else(|| panic!("missing checked entry `{entry_name}`"));
    let mut b = StagedBindings::default();
    let f16 = registry::representation("f16").expect("f16");
    let bf16 = registry::representation("bf16").expect("bf16");

    for sp in &entry.decl.staged_params {
        match sp {
            StagedParamAst::Dim { .. } => {}
            StagedParamAst::Repr { name, bound, .. } => {
                if let Some((_, repr_name)) = repr_override.iter().find(|(k, _)| k == name) {
                    let r = registry::representation(repr_name)
                        .unwrap_or_else(|| panic!("unknown repr `{repr_name}`"));
                    b.reprs.insert(name.clone(), r);
                } else {
                    let r = match bound {
                        Some(ReprBoundAst::Float) | Some(ReprBoundAst::Numeric) => bf16,
                        _ => f16,
                    };
                    b.reprs.insert(name.clone(), r);
                }
            }
            StagedParamAst::Const { name, ty, .. } => {
                if let Some((_, val)) = const_override.iter().find(|(k, _)| k == name) {
                    b.consts.insert(name.clone(), val.clone());
                    continue;
                }
                let val = match ty {
                    ConstTypeAst::Bool => Some(ConstValue::Bool(optional_present)),
                    ConstTypeAst::I32 => Some(ConstValue::I32(1)),
                    ConstTypeAst::U32 => Some(ConstValue::U32(4)),
                    ConstTypeAst::U64 => Some(ConstValue::U64(4)),
                    ConstTypeAst::F32 => Some(ConstValue::F32Bits(1.0f32.to_bits())),
                    ConstTypeAst::Named(enum_name) => Some(ConstValue::EnumVariant {
                        enum_name: enum_name.clone(),
                        ordinal: 0,
                    }),
                    ConstTypeAst::Option(_) => None,
                };
                if let Some(v) = val {
                    b.consts.insert(name.clone(), v);
                }
            }
        }
    }

    ports::OptionalPorts { values: optional_present, leases: optional_present }
        .bind(&entry.decl, &mut b);
    for &(name, present) in optional_override {
        b.optional_ports.insert(name.to_string(), present);
    }
    b
}

fn build_lowering_ctx(
    program: &seismic_loop_ir::LoopProgram,
    caps: TargetCapabilities,
    precision: PrecisionContract,
    supports_poll: bool,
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
        if decl.role == TensorRole::Scratch {
            ctx.abi.tensor_ordinals.insert(decl.id, next_buf_ord);
            next_buf_ord += 1;
        }
    }
    for param in &program.params {
        if let RegionParam::Scalar(vid, dtype) = *param {
            ctx.abi.param_words.insert(vid, next_word);
            next_word += if matches!(dtype, seismic_lang::types::DType::U64) {
                2
            } else {
                1
            };
        }
    }
    ctx
}

fn extract_regs(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_')
            {
                i += 1;
            }
            let tok = &s[start..i];
            if tok.len() >= 3
                && (tok.starts_with("%rd")
                    || tok.starts_with("%rh")
                    || tok.starts_with("%r")
                    || tok.starts_with("%f")
                    || tok.starts_with("%p"))
                && tok.as_bytes()[tok.len() - 1].is_ascii_digit()
            {
                out.push(tok.to_string());
            }
        } else {
            i += 1;
        }
    }
    out
}

/// Static PTX verifier for memory-safety and ABI invariants.
/// Returns a list of concrete hazard descriptions (empty = clean).
fn audit_ptx_hazards(sym: &str, ptx: &str, has_cta_grid_strided_y: bool) -> Vec<String> {
    let mut hazards = Vec::new();
    let mut declared_bufs: HashSet<String> = HashSet::new();
    let mut smem_sizes: BTreeMap<String, usize> = BTreeMap::new();
    let mut words_size: usize = 0;
    let mut defined_regs: HashSet<String> = HashSet::new();

    for (lineno, raw_line) in ptx.lines().enumerate() {
        let line_no = lineno + 1;
        let t = raw_line.trim();
        if t.is_empty() || t.starts_with("//") {
            continue;
        }
        // Track parameter declarations.
        if t.starts_with(".param") {
            if let Some(pos) = t.find("buf_") {
                let name: String = t[pos..]
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                declared_bufs.insert(name);
            }
            if let Some(pos) = t.find("seismic_words[") {
                let rest = &t[pos + "seismic_words[".len()..];
                if let Some(rb) = rest.find(']') {
                    if let Ok(sz) = rest[..rb].parse::<usize>() {
                        words_size = sz;
                    }
                }
            }
            continue;
        }
        // Track `.shared` declarations.
        if t.starts_with(".shared") {
            if let (Some(lb), Some(rb)) = (t.find('['), t.find(']')) {
                if let Ok(sz) = t[lb + 1..rb].trim().parse::<usize>() {
                    let before = t[..lb].trim();
                    let name = before.split_whitespace().last().unwrap_or("smem").to_string();
                    let elem_bytes = if before.contains(".b32")
                        || before.contains(".u32")
                        || before.contains(".f32")
                    {
                        4
                    } else if before.contains(".b16") || before.contains(".u16") {
                        2
                    } else if before.contains(".b64") || before.contains(".u64") {
                        8
                    } else {
                        1
                    };
                    smem_sizes.insert(name, sz * elem_bytes);
                }
            }
            continue;
        }
        if t.starts_with('.') || t.ends_with(':') || t == "{" || t == "}" || t == "ret;" {
            continue;
        }

        // Check `seismic_words+OFF` bounds.
        if let Some(pos) = t.find("seismic_words+") {
            let rest = &t[pos + "seismic_words+".len()..];
            let num_s: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(off) = num_s.parse::<usize>() {
                if off + 4 > words_size {
                    hazards.push(format!(
                        "{sym}:{line_no}: seismic_words+{off} exceeds seismic_words[{words_size}]"
                    ));
                }
            }
        }

        // Check `[buf_N]` uses against declared params.
        if let Some(pos) = t.find("[buf_") {
            let rest = &t[pos + 1..];
            let name: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !declared_bufs.contains(&name) {
                hazards.push(format!("{sym}:{line_no}: undeclared buffer param `{name}`"));
            }
        }

        // Check constant immediate shared offsets `[smem+OFF]`.
        if t.contains("ld.shared") || t.contains("st.shared") {
            if let (Some(lb), Some(rb)) = (t.find('['), t.find(']')) {
                let inner = &t[lb + 1..rb];
                if let Some((base, off_str)) = inner.split_once('+') {
                    if let (Some(&limit), Ok(off)) =
                        (smem_sizes.get(base.trim()), off_str.trim().parse::<usize>())
                    {
                        if off >= limit {
                            hazards.push(format!(
                                "{sym}:{line_no}: shared offset {off} >= {base}[{limit}] in `{t}`"
                            ));
                        }
                    }
                }
            }
        }

        // Check null-pointer literal global accesses.
        if (t.contains("ld.global") || t.contains("st.global")) && t.contains("[0]") {
            hazards.push(format!("{sym}:{line_no}: literal null global access `{t}`"));
        }

        // Register / predicate def-use check.
        let mut s = t;
        if s.starts_with('@') {
            if let Some(sp) = s.find(char::is_whitespace) {
                let pred_tok = &s[..sp];
                for r in extract_regs(pred_tok) {
                    if !defined_regs.contains(&r) {
                        hazards.push(format!(
                            "{sym}:{line_no}: undefined predicate {r} in `{t}`"
                        ));
                    }
                }
                s = s[sp..].trim_start();
            }
        }
        let s = s.trim_end_matches(';');
        let Some((op, ops)) = s.split_once(char::is_whitespace) else {
            continue;
        };
        let ops = ops.trim();
        if op.starts_with("st.") || op == "bra" || op.starts_with("bar") {
            for r in extract_regs(ops) {
                if !defined_regs.contains(&r) {
                    hazards.push(format!("{sym}:{line_no}: undefined reg {r} in `{t}`"));
                }
            }
        } else if !op.starts_with("atom") && !op.starts_with("cp.async") {
            let (dst_s, src_s) = if ops.starts_with('{') {
                if let Some(rb) = ops.find('}') {
                    (&ops[..=rb], &ops[rb + 1..])
                } else {
                    ("", ops)
                }
            } else if let Some((d, rest)) = ops.split_once(',') {
                (d, rest)
            } else {
                (ops, "")
            };
            for r in extract_regs(src_s) {
                if !defined_regs.contains(&r) {
                    hazards.push(format!("{sym}:{line_no}: undefined reg {r} in `{t}`"));
                }
            }
            for r in extract_regs(dst_s) {
                defined_regs.insert(r);
            }
        }
    }

    // Verify `CtaGridStrided` on Y emits the 64-bit trip-count loop with cap 65535.
    if has_cta_grid_strided_y
        && (!ptx.contains("0x000000000000FFFF") || !ptx.contains("div.u64"))
    {
        hazards.push(format!(
            "{sym}: CtaGridStrided(Y) missing 64-bit trip-count loop with 0xFFFF cap"
        ));
    }

    hazards
}

struct KernelSpec<'a> {
    file: &'a str,
    entry: &'a str,
    label: &'a str,
    optional_present: bool,
    reprs: &'a [(&'a str, &'a str)],
    consts: &'a [(&'a str, ConstValue)],
    optionals: &'a [(&'a str, bool)],
}

fn compile_spec_to_ptx(
    spec: &KernelSpec<'_>,
    batch_m: u32,
) -> Result<Vec<(String, bool, String)>, String> {
    let src = computations_src(spec.file);
    let ast = parse_module(&src).map_err(|e| format!("parse {}: {e}", spec.file))?;
    let checked = check_module(&src, &ast).map_err(|e| format!("check {}: {e}", spec.file))?;
    let bindings = default_bindings(
        &checked,
        spec.entry,
        spec.optional_present,
        spec.reprs,
        spec.consts,
        spec.optionals,
    );
    let mono = monomorphize_entry(
        &checked,
        spec.entry,
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .map_err(|e| format!("monomorphize {}: {e:?}", spec.label))?;
    let lifted = lift_monomorphized_entry(&mono)
        .map_err(|e| format!("lift {}: {e:?}", spec.label))?;

    let (target, caps) = target_rtx3090_sm86(batch_m);
    let opts =
        ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
    let (artifact, lowered_ir, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
            .map_err(|e| format!("schedule {}: {e}", spec.label))?;

    let ctx = build_lowering_ctx(
        &lowered_ir.program,
        caps,
        lifted.program.precision.clone(),
        target.limits().supports_in_dispatch_host_poll,
    );
    let direct_abi = ctx.abi.direct_launch_abi();

    let kernels: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|s| match s {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();

    let mut out = Vec::with_capacity(kernels.len());
    for (idx, kernel) in kernels.iter().enumerate() {
        let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(
                idx,
                Some(direct_abi.buffer_count),
                sp,
                None,
                None,
            )
        });
        let mut abi = direct_abi;
        if scratch_layout.is_some() {
            abi.buffer_count += 1;
        }
        let sym = format!("{}_m{}_k{}", spec.label, batch_m, idx);
        let emitter = PtxEmitter::new(PtxTarget::from_sm_code(86), &sym, abi);
        lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
            .map_err(|e| format!("lower {sym}: {e}"))?;
        let ptx = emitter
            .try_finish()
            .map_err(|e| format!("finish {sym}: {e}"))?;

        if let Ok(dump_dir) = std::env::var("QWEN4_AUDIT_DUMP_DIR") {
            let _ = std::fs::create_dir_all(&dump_dir);
            let _ = std::fs::write(std::path::Path::new(&dump_dir).join(format!("{sym}.ptx")), &ptx);
        }

        let has_grid_strided_y = kernel.coordinate_map().bindings.iter().any(|(_, b)| {
            matches!(
                b,
                AxisBinding::CtaGridStrided {
                    dim: seismic_schedule::GpuAxisDim::Y,
                    ..
                }
            )
        });
        out.push((sym, has_grid_strided_y, ptx));
    }
    Ok(out)
}

#[test]
fn qwen4_sm86_ptx_structural_audit() {
    let stream_join_diag_consts = [(
        "MODE",
        ConstValue::EnumVariant {
            enum_name: "StreamJoinMode".into(),
            ordinal: 1,
        },
    )];
    let specs = vec![
        // --- Streams ---
        KernelSpec {
            file: "streams.seismic",
            entry: "repeat_rows",
            label: "repeat_rows",
            optional_present: false,
            reprs: &[],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "streams.seismic",
            entry: "stream_mix_down",
            label: "stream_mix_down_with_inject",
            optional_present: true,
            reprs: &[("A", "bf16"), ("NW", "bf16"), ("DW", "bf16"), ("IW", "bf16")],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "streams.seismic",
            entry: "stream_mix_down",
            label: "stream_mix_down_q8g32s",
            optional_present: true,
            reprs: &[
                ("A", "bf16"),
                ("NW", "bf16"),
                ("DW", "q8g32s"),
                ("IW", "q8g32s"),
            ],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "streams.seismic",
            entry: "stream_mix_up",
            label: "stream_mix_up_bf16",
            optional_present: false,
            reprs: &[("A", "bf16"), ("NW", "bf16"), ("UW", "bf16")],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "streams.seismic",
            entry: "stream_mix_up",
            label: "stream_mix_up_q8g32s",
            optional_present: false,
            reprs: &[("A", "bf16"), ("NW", "bf16"), ("UW", "q8g32s")],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "streams.seismic",
            entry: "stream_join",
            label: "stream_join_diagonal",
            optional_present: true,
            reprs: &[],
            consts: &stream_join_diag_consts,
            optionals: &[("post", true), ("comb", false)],
        },
        KernelSpec {
            file: "streams.seismic",
            entry: "stream_collapse",
            label: "stream_collapse",
            optional_present: false,
            reprs: &[],
            consts: &[],
            optionals: &[],
        },
        // --- NGram ---
        KernelSpec {
            file: "ngram.seismic",
            entry: "ngram_rows",
            label: "ngram_rows_mapped",
            optional_present: true,
            reprs: &[],
            consts: &[],
            optionals: &[("map", true), ("boundary", true)],
        },
        KernelSpec {
            file: "target.seismic",
            entry: "stored_rows",
            label: "stored_rows_direct",
            optional_present: false,
            reprs: &[("A", "bf16"), ("E", "bf16")],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "target.seismic",
            entry: "stored_rows",
            label: "stored_rows_q8g32s",
            optional_present: false,
            reprs: &[("A", "bf16"), ("E", "q8g32s")],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "ngram.seismic",
            entry: "ngram_gate",
            label: "ngram_gate",
            optional_present: true,
            reprs: &[("NW", "bf16")],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "ngram.seismic",
            entry: "ngram_add",
            label: "ngram_add",
            optional_present: false,
            reprs: &[],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "ngram.seismic",
            entry: "ngram_inject",
            label: "ngram_inject",
            optional_present: false,
            reprs: &[("NW", "bf16")],
            consts: &[],
            optionals: &[],
        },
        // --- Routed MoE (BF16 + Quantized NVFP4 / GGUF / Q4K) ---
        KernelSpec {
            file: "routed.seismic",
            entry: "routed_route",
            label: "routed_route_norm",
            optional_present: true,
            reprs: &[("A", "bf16"), ("NW", "bf16"), ("RW", "bf16"), ("SRW", "bf16")],
            consts: &[("NORMALIZE", ConstValue::Bool(true))],
            optionals: &[("norm", true), ("expert_scale", false)],
        },
        KernelSpec {
            file: "routed.seismic",
            entry: "routed_expand",
            label: "routed_expand_bf16",
            optional_present: false,
            reprs: &[
                ("A", "bf16"),
                ("EGW", "bf16"),
                ("EUW", "bf16"),
                ("SGW", "bf16"),
                ("SUW", "bf16"),
            ],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "routed.seismic",
            entry: "routed_expand",
            label: "routed_expand_nvfp4",
            optional_present: false,
            reprs: &[
                ("A", "bf16"),
                ("EGW", "nvfp4g16@rows32"),
                ("EUW", "nvfp4g16@rows32"),
                ("SGW", "nvfp4g16@rows32"),
                ("SUW", "nvfp4g16@rows32"),
            ],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "routed.seismic",
            entry: "routed_expand",
            label: "routed_expand_q4k",
            optional_present: false,
            reprs: &[
                ("A", "bf16"),
                ("EGW", "q4k"),
                ("EUW", "q4k"),
                ("SGW", "q4k"),
                ("SUW", "q4k"),
            ],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "routed.seismic",
            entry: "routed_output",
            label: "routed_output_bf16",
            optional_present: false,
            reprs: &[("A", "bf16"), ("EDW", "bf16"), ("SDW", "bf16")],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "routed.seismic",
            entry: "routed_output",
            label: "routed_output_nvfp4",
            optional_present: false,
            reprs: &[
                ("A", "bf16"),
                ("EDW", "nvfp4g16@rows32"),
                ("SDW", "nvfp4g16@rows32"),
            ],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "routed.seismic",
            entry: "routed_output",
            label: "routed_output_q4k",
            optional_present: false,
            reprs: &[("A", "bf16"), ("EDW", "q4k"), ("SDW", "q4k")],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "routed.seismic",
            entry: "routed_group",
            label: "routed_group",
            optional_present: false,
            reprs: &[],
            consts: &[],
            optionals: &[],
        },
        KernelSpec {
            file: "routed.seismic",
            entry: "routed_combine",
            label: "routed_combine",
            optional_present: false,
            reprs: &[("A", "bf16"), ("Y", "bf16")],
            consts: &[],
            optionals: &[],
        },
    ];

    let mut all_hazards = Vec::new();
    for spec in &specs {
        for batch_m in [1u32, 64u32] {
            let kernels = compile_spec_to_ptx(spec, batch_m)
                .unwrap_or_else(|e| panic!("[{} M={batch_m}] compile failed: {e}", spec.label));
            for (sym, has_grid_strided_y, ptx) in &kernels {
                all_hazards.extend(audit_ptx_hazards(sym, ptx, *has_grid_strided_y));
            }
        }
    }

    assert!(
        all_hazards.is_empty(),
        "PTX structural hazards detected ({}):\n{}",
        all_hazards.len(),
        all_hazards.join("\n")
    );
}

/// Regression audit for the exact Qwen4-35B-A3B `rtx3090` CUDA_ERROR_ILLEGAL_ADDRESS (700)
/// smoking gun in `ngram_rows` (`computations/ngram.seismic:55-80`).
///
/// When `lift_ast.rs` drops scalar reassignments (`cut = true`) inside `lift_if` /
/// `lift_if_let`, `if stored == 0u32 { cut = true; }` lowers to an empty branch:
///   `@!%p11 bra L_else_14;`
///   `bra L_endif_15;`
/// and `if !cut { let prev = stored - 1u32; u64(m[prev]) } else { u64(fill) }` is
/// constant-folded to always-taken. On warm-up decode token 0, `window` is zero-initialized
/// (`stored == 0u32`), so `stored - 1u32 = 0xFFFF_FFFF` indexes `map[0xFFFF_FFFF]`
/// (`&map[0] + 16 GiB`) -> instant `CUDA_ERROR_ILLEGAL_ADDRESS (700)`.
#[test]
fn qwen4_ngram_rows_cut_flag_smoking_gun_audit() {
    let spec = KernelSpec {
        file: "ngram.seismic",
        entry: "ngram_rows",
        label: "ngram_rows_mapped",
        optional_present: true,
        reprs: &[],
        consts: &[],
        optionals: &[("map", true), ("boundary", true)],
    };

    for batch_m in [1u32, 64u32] {
        let kernels = compile_spec_to_ptx(&spec, batch_m)
            .unwrap_or_else(|e| panic!("ngram_rows M={batch_m} compile failed: {e}"));
        let (sym, _, ptx) = kernels
            .last()
            .expect("ngram_rows must emit main slot kernel");

        // 1. Detect empty `if stored == 0 { cut = true; }` branch in PTX:
        //    `@!%pX bra L_else_Y;` immediately followed by `bra L_endif_Z;` with no instructions.
        let lines: Vec<&str> = ptx.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        let mut empty_then_branches = Vec::new();
        for w in lines.windows(2) {
            if w[0].starts_with("@!") && w[0].contains(" bra L_else_") && w[1].starts_with("bra L_endif_") {
                empty_then_branches.push(format!("{} -> {}", w[0], w[1]));
            }
        }
        assert!(
            empty_then_branches.is_empty(),
            "[{sym}] SMOKING GUN (CUDA 700): `ngram_rows` emitted empty `if` branches \
             (dropped `cut = true` in `lift_ast.rs::lift_if` / `lift_if_let`), causing \
             `if !cut` to constant-fold to always-taken and `map[0u32 - 1u32]` (`map[0xFFFFFFFF]`) \
             to fault with CUDA_ERROR_ILLEGAL_ADDRESS (700) on warm-up decode token 0!\n\
             Empty branches found:\n  {}",
            empty_then_branches.join("\n  ")
        );
    }
}

fn target_cpu_oracle() -> (DeviceSpec, TargetCapabilities) {
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Host {
            machine: "cpu-neon-ngram-oracle".into(),
        },
        DeviceCapabilities {
            subgroup: SubgroupContract::NoSubgroup,
            subgroup_ops: SubgroupOps::NONE,
            matrix_atoms: Vec::new(),
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                workgroup_16bit: true,
                storage_buffer_16bit: true,
                shader_float16: true,
                shader_int8: true,
                shader_int16: true,
                shader_int64: true,
                buffer_int64_atomics: true,
                shader_fma_float32: true,
                ..Default::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 4,
            max_local_size: [4, 4, 4],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 8,
                max_warps_per_sm: 16,
                max_regs_per_thread: 128,
                max_regs_per_sm: 32_768,
                reg_alloc_granularity: 1,
            }),
            max_smem_bytes_per_cta: 64 * 1024,
            max_static_smem_bytes_per_cta: 64 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [u32::MAX, u32::MAX, u32::MAX],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CpuIsa {
            simd_lanes: 4,
            arch: CpuArchKind::Aarch64,
        },
        OnChipHierarchySpec::default(),
    )
    .expect("valid cpu-neon-ngram-oracle DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cpu {
            has_sme2: false,
            has_neon_sdot: true,
            has_avx512_vnni: false,
        },
        1,
    );
    (target, caps)
}

fn eval_sym_i64(
    expr: &SymExpr,
    extents: &HashMap<(TensorId, usize), i64>,
    param_vals: &HashMap<ValId, i64>,
) -> i64 {
    match expr {
        SymExpr::Const(c) => *c,
        SymExpr::Param(vid) => *param_vals.get(vid).unwrap_or(&1),
        SymExpr::Extent { tensor, axis } => *extents.get(&(*tensor, *axis)).unwrap_or(&1),
        SymExpr::Add(a, b) => eval_sym_i64(a, extents, param_vals) + eval_sym_i64(b, extents, param_vals),
        SymExpr::Sub(a, b) => eval_sym_i64(a, extents, param_vals) - eval_sym_i64(b, extents, param_vals),
        SymExpr::Mul(a, b) => eval_sym_i64(a, extents, param_vals) * eval_sym_i64(b, extents, param_vals),
        SymExpr::FloorDiv(a, b) => {
            let bv = eval_sym_i64(b, extents, param_vals).max(1);
            eval_sym_i64(a, extents, param_vals) / bv
        }
        SymExpr::CeilDiv(a, b) => {
            let bv = eval_sym_i64(b, extents, param_vals).max(1);
            (eval_sym_i64(a, extents, param_vals) + bv - 1) / bv
        }
        SymExpr::Max(a, b) => {
            eval_sym_i64(a, extents, param_vals).max(eval_sym_i64(b, extents, param_vals))
        }
        SymExpr::Min(a, b) => {
            eval_sym_i64(a, extents, param_vals).min(eval_sym_i64(b, extents, param_vals))
        }
        _ => 1,
    }
}

fn execute_cpu_named(
    lifted: &LiftedKernelEntry,
    param_names: &HashMap<seismic_lang::ids::ParameterId, String>,
    dim_names: &[String],
    program: &LoopProgram,
    artifact: &CompiledArtifact,
    named_tensors: &[(&str, Vec<u8>, Vec<usize>)],
    named_ints: &[(&str, i64)],
) -> HashMap<String, Vec<u8>> {
    let mut ctx = LoweringContext::default().with_program(program);
    let mut u32_params: HashMap<usize, u32> = HashMap::new();
    let mut u64_params: HashMap<usize, u64> = HashMap::new();
    let f32_params: HashMap<usize, f32> = HashMap::new();

    let mut val_id_to_i64: HashMap<ValId, i64> = HashMap::new();
    let int_map: HashMap<&str, i64> = named_ints.iter().copied().collect();
    let mut known_param_vids: HashSet<ValId> = HashSet::new();
    for (pid, vid) in &lifted.param_scalars {
        known_param_vids.insert(*vid);
        if let Some(name) = param_names.get(pid) {
            if let Some(&iv) = int_map.get(name.as_str()) {
                val_id_to_i64.insert(*vid, iv);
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
            RegionParam::Scalar(vid, _dt) => {
                let w = *ctx.abi.param_words.entry(vid).or_insert_with(|| {
                    let cur = word;
                    word += 1;
                    cur
                });
                word = word.max(w + 1);
                if let Some(&iv) = val_id_to_i64.get(&vid) {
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
                .unwrap_or_else(|| eval_sym_i64(ext, &concrete_extents, &val_id_to_i64))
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
        if decl.view.slab.is_some() {
            let slab_rows = concrete_extents
                .get(&(decl.id, 0))
                .copied()
                .unwrap_or(1)
                .max(1);
            let w = *ctx
                .abi
                .slab_rows_words
                .entry(decl.id)
                .or_insert_with(|| {
                    let cur = word;
                    word += 1;
                    cur
                });
            word = word.max(w + 1);
            u32_params.insert(w, slab_rows as u32);
            u64_params.insert(w, slab_rows as u64);
        }
    }
    for (&(tid, ax), &w) in &ctx.abi.extent_params {
        if let Some(&val) = concrete_extents.get(&(tid, ax)) {
            u32_params.entry(w).or_insert(val as u32);
            u64_params.entry(w).or_insert(val as u64);
        }
    }
    for w in 0..word.max(16) {
        u32_params.entry(w).or_insert(0);
        u64_params.entry(w).or_insert(0);
    }

    let workspace_ord = program.tensors.len();
    mem.set_bytes(workspace_ord, vec![0u8; 256 * 1024]);

    let mut next_backing_ord = workspace_ord + 1;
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

    let mut launch_idx = 0usize;
    for node in artifact.step_graph().nodes() {
        let StepNode::Kernel(kernel) = node else {
            continue;
        };
        let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(launch_idx, Some(workspace_ord), sp, None, None)
        });
        let (isa, lane_step) = if kernel.coordinate_map().subgroup_size == 16 {
            (CpuIsa::X86Avx512Vnni, 16u32)
        } else {
            (CpuIsa::ArmNeonSdot, 4u32)
        };
        let emitter = CpuSimdEmitter::new(isa, &format!("ngram_oracle_k{launch_idx}"));
        lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
            .unwrap_or_else(|e| panic!("lower CPU kernel {launch_idx}: {e:?}"));

        let [gx, gy, gz] = match kernel.grid() {
            seismic_schedule::DispatchGrid::Direct([x, y, z]) => [
                eval_sym_i64(x, &concrete_extents, &val_id_to_i64).max(1) as u32,
                eval_sym_i64(y, &concrete_extents, &val_id_to_i64).max(1) as u32,
                eval_sym_i64(z, &concrete_extents, &val_id_to_i64).max(1) as u32,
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

    name_to_data_ord
        .into_iter()
        .filter_map(|(name, ord)| mem.bytes(ord).map(|b| (name, b.to_vec())))
        .collect()
}

/// Independent pure-Rust reference oracle for `ngram.seismic::ngram_rows`.
#[allow(clippy::too_many_arguments)]
fn ngram_rows_rust_oracle(
    m: usize,
    c: usize,
    p: usize,
    t: usize,
    tokens: &[Option<u32>],
    multipliers: &[u64],
    sizes: &[u64],
    offsets: &[u64],
    map: Option<&[u32]>,
    boundary: Option<u32>,
    segments: &[(u32, u32)],
    stop: &[u32],
    previous_bank: &[u32],
    previous_tape: &[u32],
    following_bank: &[u32],
    window_in: &[u32],
    fill: u32,
) -> (Vec<i32>, Vec<u32>) {
    let heads = c * p;
    let width = c + t;
    let mut rows = vec![-1i32; m * heads];
    let mut window = window_in.to_vec();

    for slot in 0..segments.len() {
        let (lo, hi) = (segments[slot].0 as usize, segments[slot].1 as usize);
        let src = previous_bank[slot] as usize;
        let taped = previous_tape[slot] as usize;
        let dst = following_bank[slot] as usize;
        let stop_slot = stop[slot] as usize;
        let publish_row = lo + stop_slot;

        for row in lo..hi {
            let local = row - lo;
            let hashed: u64 = match tokens[row] {
                Some(tok) => match map {
                    Some(m_tbl) => u64::from(m_tbl[tok as usize]),
                    None => u64::from(tok),
                },
                None => u64::from(fill),
            };
            let mut mixed = hashed.wrapping_mul(multipliers[0]);
            let mut cut = false;
            for d_idx in 0..c {
                let distance = d_idx + 1;
                let stored: u32 = if local >= distance {
                    match tokens[row - distance] {
                        Some(tok) => tok + 1,
                        None => 0,
                    }
                } else {
                    window_in[src * width + taped + c + local - distance]
                };
                if stored == 0 {
                    cut = true;
                }
                if let Some(b) = boundary {
                    if stored == b + 1 {
                        cut = true;
                    }
                }
                let pred_val: u64 = if !cut {
                    let prev = stored - 1;
                    match map {
                        Some(m_tbl) => u64::from(m_tbl[prev as usize]),
                        None => u64::from(prev),
                    }
                } else {
                    u64::from(fill)
                };
                mixed ^= pred_val.wrapping_mul(multipliers[distance]);
                for p_idx in 0..p {
                    let head = d_idx * p + p_idx;
                    let idx = offsets[head] + (mixed % sizes[head]);
                    rows[row * heads + head] = if tokens[row].is_some() { idx as i32 } else { -1 };
                }
            }
        }

        if lo < hi {
            for tap in 0..width {
                if tap < c || publish_row + tap - c < hi {
                    window[dst * width + tap] = if stop_slot + tap < c {
                        window_in[src * width + taped + stop_slot + tap]
                    } else {
                        match tokens[publish_row + tap - c] {
                            Some(tok) => tok + 1,
                            None => 0,
                        }
                    };
                }
            }
        }
    }

    (rows, window)
}

/// Independent pure-Rust numerical oracle execution test for `ngram.seismic::ngram_rows`
/// (with `map: Some(...)` and `boundary: Some(...)`), compiled and executed on the native
/// CPU backend (`CpuSimdEmitter` + `CpuExecMemory`).
///
/// Proves exact bit-for-bit output parity against an independent Rust reference across all
/// 4 control-flow / loop-carried-scalar cases:
///   1. `stored = 0` (warm-up decode token 0 with zero-initialized `window`)
///   2. `valid -> 0 -> valid` (proves `cut = true` is carried across `d_idx` iterations)
///   3. `boundary` hit (`stored == boundary + 1` sets `cut = true` and carries)
///   4. `no-cut` (all valid tokens — proves `mixed` carries across every `d_idx` iteration)
#[test]
fn qwen4_ngram_rows_independent_numerical_oracle() {
    let src = computations_src("ngram.seismic");
    let ast = parse_module(&src).expect("parse ngram.seismic");
    let checked = check_module(&src, &ast).expect("check ngram.seismic");
    let bindings = default_bindings(
        &checked,
        "ngram_rows",
        true,
        &[],
        &[],
        &[("map", true), ("boundary", true)],
    );
    let mono = monomorphize_entry(
        &checked,
        "ngram_rows",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize ngram_rows");

    let param_names: HashMap<seismic_lang::ids::ParameterId, String> = mono
        .entry
        .schema
        .parameters
        .iter()
        .map(|p| (p.id, p.name.clone()))
        .collect();
    let dim_names: Vec<String> = checked
        .entries
        .get("ngram_rows")
        .expect("ngram_rows entry")
        .decl
        .staged_params
        .iter()
        .filter_map(|sp| match sp {
            StagedParamAst::Dim { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();

    let lifted = lift_monomorphized_entry(&mono).expect("lift ngram_rows");
    verify_computation(&lifted.program).expect("verify ngram_rows");
    let (target, caps) = target_cpu_oracle();
    let opts =
        ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
    let (artifact, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
        .expect("schedule ngram_rows on CPU");
    let loop_prog = lowered.program;

    let c = 3usize;
    let p = 2usize;
    let t = 2usize;
    let v = 32usize;
    let fill: u32 = 777;
    let boundary_tok: u32 = 5; // stored == 6 triggers boundary cut
    let multipliers: Vec<u64> = vec![
        0x9e37_79b9_7f4a_7c15,
        0xbf58_476d_1ce4_e5b9,
        0x94d0_49bb_1331_11eb,
        0x2545_f491_4f6c_dd1d,
    ];
    let sizes: Vec<u64> = vec![997, 1009, 1013, 1019, 1021, 1031];
    let offsets: Vec<u64> = vec![10, 2000, 4000, 6000, 8000, 10000];
    let map: Vec<u32> = (0..v as u32).map(|i| 100 + i * 37).collect();

    let to_bytes_u32 = |xs: &[u32]| -> Vec<u8> {
        xs.iter().flat_map(|x| x.to_le_bytes()).collect()
    };
    let to_bytes_i32 = |xs: &[i32]| -> Vec<u8> {
        xs.iter().flat_map(|x| x.to_le_bytes()).collect()
    };
    let to_bytes_u64 = |xs: &[u64]| -> Vec<u8> {
        xs.iter().flat_map(|x| x.to_le_bytes()).collect()
    };
    let from_bytes_i32 = |bytes: &[u8]| -> Vec<i32> {
        bytes
            .chunks_exact(4)
            .map(|ch| i32::from_le_bytes(ch.try_into().unwrap()))
            .collect()
    };
    let from_bytes_u32 = |bytes: &[u8]| -> Vec<u32> {
        bytes
            .chunks_exact(4)
            .map(|ch| u32::from_le_bytes(ch.try_into().unwrap()))
            .collect()
    };

    struct Case<'a> {
        name: &'a str,
        tokens: Vec<Option<u32>>,
        segments: Vec<(u32, u32)>,
        stop: Vec<u32>,
        previous_bank: Vec<u32>,
        previous_tape: Vec<u32>,
        following_bank: Vec<u32>,
        n_banks: usize,
        window_in: Vec<u32>,
    }

    let width = c + t;
    let cases = vec![
        // Case 1: stored = 0 (warm-up decode token 0, zero-initialized window).
        // Must NOT underflow `0u32 - 1u32` into `map[0xFFFF_FFFF]`, must use `fill`
        // for all 3 predecessor distances.
        Case {
            name: "case1_stored_zero_warmup_decode",
            tokens: vec![Some(12)],
            segments: vec![(0, 1)],
            stop: vec![1],
            previous_bank: vec![0],
            previous_tape: vec![0],
            following_bank: vec![1],
            n_banks: 2,
            window_in: vec![0u32; 2 * width],
        },
        // Case 2a: valid -> 0 -> valid via window (decode).
        // distance=1 reads window[0, 2] = 11 (tok 10, valid) -> cut=false, uses map[10]
        // distance=2 reads window[0, 1] = 0  (absent)        -> cut=true,  uses fill
        // distance=3 reads window[0, 0] = 21 (tok 20, valid) -> cut MUST stay true -> uses fill!
        Case {
            name: "case2a_valid_zero_valid_window",
            tokens: vec![Some(14)],
            segments: vec![(0, 1)],
            stop: vec![1],
            previous_bank: vec![0],
            previous_tape: vec![0],
            following_bank: vec![1],
            n_banks: 2,
            window_in: vec![
                21, 0, 11, 0, 0, // bank 0 (src): [dist=3 -> tok 20, dist=2 -> 0, dist=1 -> tok 10]
                0, 0, 0, 0, 0,   // bank 1 (dst)
            ],
        },
        // Case 2b: valid -> 0 -> valid in-segment (prefill local >= distance).
        // At row=3: dist=1 -> Some(10), dist=2 -> None (stored=0 -> cut=true),
        // dist=3 -> Some(20) (valid, MUST still use fill because cut carried).
        Case {
            name: "case2b_valid_zero_valid_in_segment",
            tokens: vec![Some(20), None, Some(10), Some(14)],
            segments: vec![(0, 4)],
            stop: vec![4],
            previous_bank: vec![0],
            previous_tape: vec![0],
            following_bank: vec![1],
            n_banks: 2,
            window_in: vec![0u32; 2 * width],
        },
        // Case 3a: boundary hit via window (`stored == boundary + 1 == 6`) + carry to dist=3.
        // distance=1 reads window[0, 2] = 11 (tok 10, valid)    -> cut=false, uses map[10]
        // distance=2 reads window[0, 1] = 6  (boundary tok 5)   -> cut=true,  uses fill
        // distance=3 reads window[0, 0] = 25 (tok 24, valid)    -> cut MUST stay true -> uses fill!
        Case {
            name: "case3a_boundary_hit_and_carry_window",
            tokens: vec![Some(17)],
            segments: vec![(0, 1)],
            stop: vec![1],
            previous_bank: vec![0],
            previous_tape: vec![0],
            following_bank: vec![1],
            n_banks: 2,
            window_in: vec![
                25, 6, 11, 0, 0, // bank 0 (src): [dist=3 -> tok 24, dist=2 -> boundary 5, dist=1 -> tok 10]
                0, 0, 0, 0, 0,   // bank 1 (dst)
            ],
        },
        // Case 3b: boundary hit in-segment (prefill) + carry.
        Case {
            name: "case3b_boundary_hit_and_carry_in_segment",
            tokens: vec![Some(24), Some(boundary_tok), Some(10), Some(17)],
            segments: vec![(0, 4)],
            stop: vec![4],
            previous_bank: vec![0],
            previous_tape: vec![0],
            following_bank: vec![1],
            n_banks: 2,
            window_in: vec![0u32; 2 * width],
        },
        // Case 4: no-cut (all valid, non-boundary tokens across both window and in-segment).
        // Proves `mixed = mixed ^ (pred_val * multipliers[distance])` carries across every `d_idx`.
        Case {
            name: "case4_no_cut_mixed_carry",
            tokens: vec![Some(2), Some(4), Some(7), Some(9), Some(13)],
            segments: vec![(0, 5)],
            stop: vec![5],
            previous_bank: vec![0],
            previous_tape: vec![0],
            following_bank: vec![1],
            n_banks: 2,
            window_in: vec![
                16, 8, 4, 0, 0, // bank 0 (src): all valid non-boundary [tok 15, tok 7, tok 3]
                0, 0, 0, 0, 0,  // bank 1 (dst)
            ],
        },
    ];

    for case in &cases {
        let m = case.tokens.len();
        let b = case.segments.len();
        let n = case.n_banks;

        let (expected_rows, expected_window) = ngram_rows_rust_oracle(
            m,
            c,
            p,
            t,
            &case.tokens,
            &multipliers,
            &sizes,
            &offsets,
            Some(&map),
            Some(boundary_tok),
            &case.segments,
            &case.stop,
            &case.previous_bank,
            &case.previous_tape,
            &case.following_bank,
            &case.window_in,
            fill,
        );

        let tokens_i32: Vec<i32> = case
            .tokens
            .iter()
            .map(|opt| opt.map_or(-1i32, |tok| tok as i32))
            .collect();
        let segments_u64: Vec<u64> = case
            .segments
            .iter()
            .map(|&(lo, hi)| (u64::from(hi) << 32) | u64::from(lo))
            .collect();
        let rows_init = vec![0i32; m * c * p];

        let outputs = execute_cpu_named(
            &lifted,
            &param_names,
            &dim_names,
            &loop_prog,
            &artifact,
            &[
                ("tokens", to_bytes_i32(&tokens_i32), vec![m]),
                ("multipliers", to_bytes_u64(&multipliers), vec![c + 1]),
                ("sizes", to_bytes_u64(&sizes), vec![c * p]),
                ("offsets", to_bytes_u64(&offsets), vec![c * p]),
                ("map", to_bytes_u32(&map), vec![v]),
                ("segments", to_bytes_u64(&segments_u64), vec![b]),
                ("stop", to_bytes_u32(&case.stop), vec![b]),
                ("previous_bank", to_bytes_u32(&case.previous_bank), vec![b]),
                ("previous_tape", to_bytes_u32(&case.previous_tape), vec![b]),
                ("following_bank", to_bytes_u32(&case.following_bank), vec![b]),
                ("window", to_bytes_u32(&case.window_in), vec![n, width]),
                ("rows", to_bytes_i32(&rows_init), vec![m, c * p]),
            ],
            &[
                ("M", m as i64),
                ("B", b as i64),
                ("N", n as i64),
                ("C", c as i64),
                ("P", p as i64),
                ("T", t as i64),
                ("V", v as i64),
                ("boundary", i64::from(boundary_tok)),
                ("fill", i64::from(fill)),
                ("slab_banks", n as i64),
            ],
        );

        let actual_rows = from_bytes_i32(outputs.get("rows").expect("rows output buffer"));
        let actual_window = from_bytes_u32(outputs.get("window").expect("window output buffer"));

        assert_eq!(
            actual_rows, expected_rows,
            "[{}] ngram_rows `rows` mismatch against independent Rust oracle!\n  actual:   {:?}\n  expected: {:?}",
            case.name, actual_rows, expected_rows
        );
        assert_eq!(
            actual_window, expected_window,
            "[{}] ngram_rows `window` mismatch against independent Rust oracle!\n  actual:   {:?}\n  expected: {:?}",
            case.name, actual_window, expected_window
        );
    }

    // Sanity-check that Case 2a (`valid -> 0 -> valid`) actually distinguishes carried `cut`
    // from a non-carried `cut` at `d_idx = 2`: if `cut` were dropped before `d_idx = 2`,
    // `pred_val` would be `map[20]` instead of `fill`, changing heads 4..6.
    let (case2a_rows, _) = ngram_rows_rust_oracle(
        1,
        c,
        p,
        t,
        &[Some(14)],
        &multipliers,
        &sizes,
        &offsets,
        Some(&map),
        Some(boundary_tok),
        &[(0, 1)],
        &[1],
        &[0],
        &[0],
        &[1],
        &[21, 0, 11, 0, 0, 0, 0, 0, 0, 0],
        fill,
    );
    let mut buggy_mixed = u64::from(map[14]).wrapping_mul(multipliers[0]);
    buggy_mixed ^= u64::from(map[10]).wrapping_mul(multipliers[1]); // d_idx=0: valid
    buggy_mixed ^= u64::from(fill).wrapping_mul(multipliers[2]); // d_idx=1: stored=0
    buggy_mixed ^= u64::from(map[20]).wrapping_mul(multipliers[3]); // BUG: dropped cut carry!
    let buggy_head4 = (offsets[4] + (buggy_mixed % sizes[4])) as i32;
    assert_ne!(
        case2a_rows[4], buggy_head4,
        "test vector sanity check: case2a must distinguish carried cut from dropped cut"
    );
}
