//! Full-corpus end-to-end compilation matrix audit:
//!   `seismic-lang` -> `seismic_loop_ir::lift_entry` ->
//!   `seismic_schedule::schedule_program` -> `seismic_codegen::lower_scheduled_kernel`
//! across CUDA PTX SM120, Metal 3.2 MSL, Vulkan 1.3 SPIR-V, and CPU SIMD
//! for every `.seismic` entry in `seismic-std/lib` and `engine/kernels/kernels`.

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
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
use seismic_loop_ir::{lift_entry, AdmitContract, LoopProgram};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, TargetCapabilities};
use seismic_schedule::{schedule_program, StepNode, TargetContext, SM120_NVFP4_MMA};

fn inference_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("compile/")
        .parent()
        .expect("seismic/")
        .parent()
        .expect("inference/")
        .to_path_buf()
}

fn load_full_corpus() -> CheckedModule {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap_or_else(|e| panic!("failed to load linked production corpus: {e}"))
        .module
}

fn tf32_mma() -> MmaSpec {
    MmaSpec {
        m: 16,
        n: 8,
        k: 8,
        a: MmaElem::TF32,
        b: MmaElem::TF32,
        acc: MmaElem::F32,
        block_scaled: false,
    }
}

fn bf16_mma() -> MmaSpec {
    MmaSpec {
        m: 16,
        n: 8,
        k: 16,
        a: MmaElem::BF16,
        b: MmaElem::BF16,
        acc: MmaElem::F32,
        block_scaled: false,
    }
}

fn f16_mma_16x8x16() -> MmaSpec {
    MmaSpec {
        m: 16,
        n: 8,
        k: 16,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    }
}

fn f16_simdgroup_8x8() -> MmaSpec {
    MmaSpec {
        m: 8,
        n: 8,
        k: 8,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    }
}

fn f16_wmma_16x16() -> MmaSpec {
    MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Backend {
    PtxSm120,
    Msl32,
    Spirv13,
    CpuSimd,
}

impl Backend {
    const ALL: [Self; 4] = [Self::PtxSm120, Self::Msl32, Self::Spirv13, Self::CpuSimd];

    fn label(self) -> &'static str {
        match self {
            Self::PtxSm120 => "PTX-SM120",
            Self::Msl32 => "MSL-3.2",
            Self::Spirv13 => "SPIRV-1.3",
            Self::CpuSimd => "CPU-SIMD",
        }
    }

    fn target_context(self) -> TargetContext {
        match self {
            Self::PtxSm120 => TargetContext {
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
                    tf32_mma(),
                    bf16_mma(),
                    f16_mma_16x8x16(),
                ],
                supports_in_dispatch_host_poll: true,
                supports_shared_u16: true,
                max_grid_dim: None,
            },
            Self::Msl32 => TargetContext {
                name: "apple-m4-metal".to_string(),
                max_threads_per_cta: 1024,
                max_ctas_per_sm: 16,
                max_smem_bytes_per_cta: 32 * 1024,
                max_smem_bytes_per_sm: 32 * 1024,
                max_regs_per_thread: 128,
                max_regs_per_sm: 32768,
                reg_alloc_granularity: 4,
                supported_subgroup_sizes: [32, 32],
                supported_mmas: vec![f16_simdgroup_8x8()],
                supports_in_dispatch_host_poll: true,
                supports_shared_u16: true,
                max_grid_dim: None,
            },
            Self::Spirv13 => TargetContext {
                name: "rdna4-gfx12-vulkan".to_string(),
                max_threads_per_cta: 1024,
                max_ctas_per_sm: 16,
                max_smem_bytes_per_cta: 64 * 1024,
                max_smem_bytes_per_sm: 64 * 1024,
                max_regs_per_thread: 128,
                max_regs_per_sm: 32768,
                reg_alloc_granularity: 8,
                supported_subgroup_sizes: [32, 64],
                supported_mmas: vec![f16_wmma_16x16()],
                supports_in_dispatch_host_poll: false,
                supports_shared_u16: true,
                max_grid_dim: None,
            },
            Self::CpuSimd => TargetContext {
                name: "arm64-cpu".to_string(),
                max_threads_per_cta: 64,
                max_ctas_per_sm: 8,
                max_smem_bytes_per_cta: 64 * 1024,
                max_smem_bytes_per_sm: 64 * 1024,
                max_regs_per_thread: 128,
                max_regs_per_sm: 16384,
                reg_alloc_granularity: 1,
                supported_subgroup_sizes: [1, 1],
                supported_mmas: vec![],
                supports_in_dispatch_host_poll: true,
                supports_shared_u16: true,
                max_grid_dim: None,
            },
        }
    }

    fn target_caps(self) -> TargetCapabilities {
        let backend = match self {
            Self::PtxSm120 => BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            Self::Msl32 => BackendTarget::Metal {
                gpu_family: 9,
                has_simdgroup_matrix: true,
                has_nax_int8: false,
                has_bf16: true,
            },
            Self::Spirv13 => BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: true,
                has_int_dot: true,
                has_bf16: true,
            },
            Self::CpuSimd => BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: true,
                has_avx512_vnni: false,
            },
        };
        TargetCapabilities {
            backend,
            batch_m: 1,
        }
    }
}

fn panic_payload_to_string(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

fn normalize_root_cause(msg: &str) -> String {
    // Take first line only and normalize volatile IDs/indices so identical
    // compiler constructs group cleanly together.
    let first = msg.lines().next().unwrap_or(msg).trim();
    // Truncate long messages after stripping obvious per-entry identifiers.
    let mut out = String::with_capacity(first.len());
    let mut chars = first.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '`' {
            // Keep short quoted tokens, normalize long ones.
            let mut inner = String::new();
            while let Some(&nc) = chars.peek() {
                chars.next();
                if nc == '`' {
                    break;
                }
                inner.push(nc);
            }
            if inner.len() <= 24 {
                out.push('`');
                out.push_str(&inner);
                out.push('`');
            } else {
                out.push_str("`<id>`");
            }
        } else if c.is_ascii_digit() {
            while chars.peek().is_some_and(|nc| nc.is_ascii_digit()) {
                chars.next();
            }
            out.push('#');
        } else {
            out.push(c);
        }
    }
    if out.len() > 140 {
        out.truncate(140);
        out.push_str("...");
    }
    out
}

#[derive(Debug)]
enum StageOutcome {
    Ok { kernels: usize },
    ScheduleErr(String),
    SchedulePanic(String),
    LowerErr(String),
    LowerPanic(String),
}

impl StageOutcome {
    fn is_scheduled(&self) -> bool {
        matches!(
            self,
            Self::Ok { .. } | Self::LowerErr(_) | Self::LowerPanic(_)
        )
    }

    fn is_lowered(&self) -> bool {
        matches!(self, Self::Ok { .. })
    }

    fn failure_tag_and_msg(&self) -> Option<(&'static str, &str)> {
        match self {
            Self::Ok { .. } => None,
            Self::ScheduleErr(m) => Some(("SCHED_ERR", m.as_str())),
            Self::SchedulePanic(m) => Some(("SCHED_PANIC", m.as_str())),
            Self::LowerErr(m) => Some(("LOWER_ERR", m.as_str())),
            Self::LowerPanic(m) => Some(("LOWER_PANIC", m.as_str())),
        }
    }
}

fn run_backend(entry_name: &str, program: &LoopProgram, backend: Backend) -> StageOutcome {
    let target = backend.target_context();
    let caps = backend.target_caps();

    let scheduled = match catch_unwind(AssertUnwindSafe(|| {
        schedule_program(program, &target, caps)
    })) {
        Ok(Ok(artifact)) => artifact,
        Ok(Err(e)) => return StageOutcome::ScheduleErr(e.to_string()),
        Err(p) => return StageOutcome::SchedulePanic(panic_payload_to_string(p)),
    };

    let ctx = LoweringContext::default().with_program(program);
    let mut kernel_count = 0usize;

    for (idx, node) in scheduled.step_graph().nodes().iter().enumerate() {
        let StepNode::Kernel(kernel) = node else {
            continue;
        };
        kernel_count += 1;
        let kname = format!("{entry_name}_k{idx}");
        let lower_res = catch_unwind(AssertUnwindSafe(|| match backend {
            Backend::PtxSm120 => {
                let emitter = PtxEmitter::new(PtxArch::Sm120, &kname, ctx.direct_launch_abi());
                lower_scheduled_kernel(&emitter, kernel, &ctx)?;
                let out = emitter.finish();
                if out.is_empty() {
                    return Err("empty PTX output".to_string());
                }
                Ok(())
            }
            Backend::Msl32 => {
                let emitter = MslEmitter::new(MslVersion::Metal3_2, &kname, ctx.direct_launch_abi());
                lower_scheduled_kernel(&emitter, kernel, &ctx)?;
                let out = emitter.finish();
                if out.is_empty() {
                    return Err("empty MSL output".to_string());
                }
                Ok(())
            }
            Backend::Spirv13 => {
                let emitter = SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), &kname, ctx.direct_launch_abi());
                lower_scheduled_kernel(&emitter, kernel, &ctx)?;
                let out = emitter.finish();
                if out.words.is_empty() {
                    return Err("empty SPIR-V output".to_string());
                }
                Ok(())
            }
            Backend::CpuSimd => {
                let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &kname);
                lower_scheduled_kernel(&emitter, kernel, &ctx)?;
                let out = emitter.finish();
                if out.is_empty() {
                    return Err("empty CPU SIMD output".to_string());
                }
                Ok(())
            }
        }));

        match lower_res {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return StageOutcome::LowerErr(e),
            Err(p) => return StageOutcome::LowerPanic(panic_payload_to_string(p)),
        }
    }

    StageOutcome::Ok {
        kernels: kernel_count,
    }
}

fn is_qwen4_op(name: &str) -> bool {
    const PATTERNS: &[&str] = &[
        "stream",
        "delta",
        "indexer",
        "topk",
        "attention",
        "kv_",
        "paged",
        "ngram",
        "routed",
        "rotary",
        "rope",
        "rms_norm",
        "gated_norm",
        "swiglu",
        "glu",
        "feed_forward",
        "readout",
        "sampling",
        "argmax",
        "linear",
        "projection",
        "logits",
        "embedding",
        "short_conv",
        "recurrent",
        "residual",
        "attn_res",
    ];
    PATTERNS.iter().any(|p| name.contains(p))
}

#[test]
fn qwen4_full_corpus_compilation_matrix() {
    let module = load_full_corpus();
    let mut entries: Vec<_> = module.entries().iter().collect();
    entries.sort_by(|a, b| a.name.cmp(&b.name));

    let total_entries = entries.len();
    let mut instantiated_ok = 0usize;
    let mut lifted_ok = 0usize;

    let mut instantiate_failures: BTreeMap<String, (String, Vec<String>)> = BTreeMap::new();
    let mut lift_failures: BTreeMap<String, (String, Vec<String>)> = BTreeMap::new();

    let mut sched_ok_by_backend: BTreeMap<Backend, usize> = BTreeMap::new();
    let mut lower_ok_by_backend: BTreeMap<Backend, usize> = BTreeMap::new();
    let mut backend_failures: BTreeMap<
        (Backend, &'static str, String),
        (String, Vec<String>),
    > = BTreeMap::new();
    // Cross-backend root cause grouping (deduped by entry per (stage, normalized_msg))
    let mut unified_failures: BTreeMap<(&'static str, String), (String, Vec<String>)> =
        BTreeMap::new();

    struct EntryRow {
        name: String,
        inst: bool,
        lifted: bool,
        backends: [Option<String>; 4],
    }
    let mut rows: Vec<EntryRow> = Vec::with_capacity(total_entries);

    for info in &entries {
        let mut bindings = ElementBindings::new();
        for p in &info.element_parameters {
            bindings = bindings.bind(p.as_str(), dense(DType::F32));
        }

        let entry = match catch_unwind(AssertUnwindSafe(|| module.entry(info.id, &bindings))) {
            Ok(Ok(e)) => {
                instantiated_ok += 1;
                e
            }
            Ok(Err(e)) => {
                let raw = format!("{e:?}");
                let norm = normalize_root_cause(&raw);
                instantiate_failures
                    .entry(norm)
                    .or_insert_with(|| (raw, Vec::new()))
                    .1
                    .push(info.name.clone());
                rows.push(EntryRow {
                    name: info.name.clone(),
                    inst: false,
                    lifted: false,
                    backends: [None, None, None, None],
                });
                continue;
            }
            Err(p) => {
                let raw = format!("PANIC: {}", panic_payload_to_string(p));
                let norm = normalize_root_cause(&raw);
                instantiate_failures
                    .entry(norm)
                    .or_insert_with(|| (raw, Vec::new()))
                    .1
                    .push(info.name.clone());
                rows.push(EntryRow {
                    name: info.name.clone(),
                    inst: false,
                    lifted: false,
                    backends: [None, None, None, None],
                });
                continue;
            }
        };

        let program = match catch_unwind(AssertUnwindSafe(|| {
            lift_entry(&entry, AdmitContract::Standard)
        })) {
            Ok(p) => {
                lifted_ok += 1;
                p
            }
            Err(p) => {
                let raw = panic_payload_to_string(p);
                let norm = normalize_root_cause(&raw);
                lift_failures
                    .entry(norm)
                    .or_insert_with(|| (raw, Vec::new()))
                    .1
                    .push(info.name.clone());
                rows.push(EntryRow {
                    name: info.name.clone(),
                    inst: true,
                    lifted: false,
                    backends: [None, None, None, None],
                });
                continue;
            }
        };

        let mut status_cells: [Option<String>; 4] = [None, None, None, None];
        for (bi, backend) in Backend::ALL.into_iter().enumerate() {
            let outcome = run_backend(&info.name, &program, backend);
            if outcome.is_scheduled() {
                *sched_ok_by_backend.entry(backend).or_insert(0) += 1;
            }
            if outcome.is_lowered() {
                *lower_ok_by_backend.entry(backend).or_insert(0) += 1;
            }
            match &outcome {
                StageOutcome::Ok { kernels } => {
                    status_cells[bi] = Some(format!("OK({kernels})"));
                }
                _ => {
                    if let Some((tag, msg)) = outcome.failure_tag_and_msg() {
                        status_cells[bi] = Some(tag.to_string());
                        let norm = normalize_root_cause(msg);
                        backend_failures
                            .entry((backend, tag, norm.clone()))
                            .or_insert_with(|| (msg.to_string(), Vec::new()))
                            .1
                            .push(info.name.clone());
                        let u = unified_failures
                            .entry((tag, norm))
                            .or_insert_with(|| (msg.to_string(), Vec::new()));
                        if !u.1.contains(&info.name) {
                            u.1.push(info.name.clone());
                        }
                    }
                }
            }
        }

        rows.push(EntryRow {
            name: info.name.clone(),
            inst: true,
            lifted: true,
            backends: status_cells,
        });
    }

    println!("\n======================================================================");
    println!("QWEN4 / FULL-CORPUS COMPILATION MATRIX AUDIT");
    println!("======================================================================");
    println!("Total entries discovered : {total_entries}");
    println!("Instantiated (F32 dense) : {instantiated_ok} / {total_entries}");
    println!("Lifted (lift_entry)      : {lifted_ok} / {total_entries}");
    for backend in Backend::ALL {
        let s = sched_ok_by_backend.get(&backend).copied().unwrap_or(0);
        let l = lower_ok_by_backend.get(&backend).copied().unwrap_or(0);
        println!(
            "  {:<10} : scheduled = {:>3} / {:>3}, lowered = {:>3} / {:>3}",
            backend.label(),
            s,
            total_entries,
            l,
            total_entries
        );
    }

    if !instantiate_failures.is_empty() {
        println!("\n--- INSTANTIATION FAILURES (grouped) ---");
        let mut items: Vec<_> = instantiate_failures.into_iter().collect();
        items.sort_by(|a, b| b.1 .1.len().cmp(&a.1 .1.len()));
        for (norm, (sample, ops)) in items {
            println!("  [count={:>3}] {norm}", ops.len());
            println!("      sample: {}", sample.lines().next().unwrap_or(&sample));
            println!("      entries: {}", ops.join(", "));
        }
    }

    if !lift_failures.is_empty() {
        println!("\n--- LIFT_ENTRY FAILURES (grouped by root cause) ---");
        let mut items: Vec<_> = lift_failures.into_iter().collect();
        items.sort_by(|a, b| b.1 .1.len().cmp(&a.1 .1.len()));
        for (norm, (sample, ops)) in items {
            println!("  [count={:>3}] {norm}", ops.len());
            println!("      sample: {}", sample.lines().next().unwrap_or(&sample));
            println!("      entries: {}", ops.join(", "));
        }
    }

    println!("\n--- UNIFIED SCHEDULE + LOWER FAILURES (ranked by unique entry count) ---");
    let mut uitems: Vec<_> = unified_failures.into_iter().collect();
    uitems.sort_by(|a, b| b.1 .1.len().cmp(&a.1 .1.len()));
    for ((tag, norm), (sample, ops)) in uitems {
        println!("  [count={:>3}] [{tag}] {norm}", ops.len());
        println!("      sample: {}", sample.lines().next().unwrap_or(&sample));
        let preview = if ops.len() <= 12 {
            ops.join(", ")
        } else {
            format!("{} ... (+{} more)", ops[..12].join(", "), ops.len() - 12)
        };
        println!("      entries: {preview}");
    }

    println!("\n--- PER-BACKEND FAILURE BREAKDOWN ---");
    for backend in Backend::ALL {
        let mut bitems: Vec<_> = backend_failures
            .iter()
            .filter(|((b, _, _), _)| *b == backend)
            .collect();
        bitems.sort_by(|a, b| b.1 .1.len().cmp(&a.1 .1.len()));
        println!("  Backend {} ({} distinct failure classes):", backend.label(), bitems.len());
        for ((_, tag, norm), (_, ops)) in bitems {
            println!("    [count={:>3}] [{tag}] {norm}", ops.len());
        }
    }

    println!("\n--- QWEN4 OPERATOR MATRIX ---");
    println!(
        "{:<42} {:<5} {:<5} {:<11} {:<11} {:<11} {:<11}",
        "ENTRY", "INST", "LIFT", "PTX-SM120", "MSL-3.2", "SPIRV-1.3", "CPU-SIMD"
    );
    for r in &rows {
        if !is_qwen4_op(&r.name) {
            continue;
        }
        println!(
            "{:<42} {:<5} {:<5} {:<11} {:<11} {:<11} {:<11}",
            r.name,
            if r.inst { "OK" } else { "FAIL" },
            if r.lifted { "OK" } else { "FAIL" },
            r.backends[0].as_deref().unwrap_or("-"),
            r.backends[1].as_deref().unwrap_or("-"),
            r.backends[2].as_deref().unwrap_or("-"),
            r.backends[3].as_deref().unwrap_or("-"),
        );
    }

    println!("\n--- ALL-CORPUS PASSING ALL 4 BACKENDS ---");
    let all4: Vec<&str> = rows
        .iter()
        .filter(|r| {
            r.backends
                .iter()
                .all(|b| b.as_deref().is_some_and(|s| s.starts_with("OK")))
        })
        .map(|r| r.name.as_str())
        .collect();
    println!("Count passing all 4 backends: {} / {}", all4.len(), total_entries);
    println!("Entries: {}", all4.join(", "));
}
