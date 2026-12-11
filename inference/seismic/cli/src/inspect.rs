//! Local 4-layer compiler X-ray (`seismic inspect`) and snapshot diff (`seismic inspect diff`).
//!
//! Runs the exact production 4-layer compilation pipeline via
//! `seismic_runtime::compile_bridge::compile_logical_entry_uncached_with_statics_and_vk_sat`
//! against either:
//! - `--profile <path.json>`: a serialized [`TargetProfile`] dumped from a real opened device, or
//! - `--backend <cuda|metal|vulkan|cpu>` (or default local device): the live host's opened device
//!   via `seismic_runtime::devices::Devices`.
//!
//! Zero hardcoded SKU presets and zero duplicated compiler logic.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

use seismic_codegen::lower::{LoweringContext, QuantAccumulationAdmission};
use seismic_lang::checked::{CheckedModule, SourceSet};
use seismic_lang::entry::ElementBindings;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry::representation;
use seismic_loop_ir::{AdmitContract, SymExpr};
use seismic_operand::{
    derive_recipes, derive_recipes_for_precision, recipe_is_lossy_narrowing, BackendTarget,
    ExecutableOperandRecipe, MmaElem, MmaSpec, OperandView,
};
use seismic_runtime::compile_bridge::{
    compile_logical_entry_uncached_with_statics_and_vk_sat, target_profile_from_device,
    CompiledLogicalEntry, NativeLaunchDispatch, TargetProfile,
};
use seismic_runtime::devices::Devices;
use seismic_schedule::{
    ContractionRoofline, DispatchGrid, OnlineSoftmaxSplitRole, ScheduleProgramOptions,
    ScheduledKernel, ScheduledNodeKind, SplitReduceRole, StepNode,
};
use seismic_topology::BackendName;
use serde::{Deserialize, Serialize};

const INSPECT_USAGE: &str = "usage:
  seismic inspect [--no-std] <file|dir>... --entry <name>
                  [--profile <path.json> | --backend <cuda|metal|vulkan|cpu>]
                  [--dims K=V,...] [--elems K=V,...] [--batch-m <N>]
                  [--exact] [--admit-i8] [--json]
  seismic inspect dump-profile [--backend <cuda|metal|vulkan|cpu>] [-o <path.json>]
  seismic inspect diff <before.json> <after.json>";

pub fn run(args: Vec<String>) -> Result<(), String> {
    let Some(first) = args.first().map(String::as_str) else {
        return Err(INSPECT_USAGE.to_string());
    };
    match first {
        "help" | "--help" | "-h" => {
            println!("{INSPECT_USAGE}");
            Ok(())
        }
        "dump-profile" => run_dump_profile(&args[1..]),
        "diff" => run_diff(&args[1..]),
        _ => run_inspect(&args),
    }
}

// ---------------------------------------------------------------------------
// `seismic inspect dump-profile`
// ---------------------------------------------------------------------------

fn run_dump_profile(args: &[String]) -> Result<(), String> {
    let mut backend: Option<BackendName> = None;
    let mut output: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" => {
                i += 1;
                let raw = args.get(i).ok_or("--backend requires a value")?;
                backend = Some(parse_backend(raw)?);
            }
            "-o" | "--output" => {
                i += 1;
                let raw = args.get(i).ok_or("-o/--output requires a path")?;
                output = Some(PathBuf::from(raw));
            }
            "--help" | "-h" => {
                println!("{INSPECT_USAGE}");
                return Ok(());
            }
            other => {
                return Err(format!(
                    "unknown option `{other}` for `inspect dump-profile`\n{INSPECT_USAGE}"
                ));
            }
        }
        i += 1;
    }

    let profile = load_local_device_profile(backend, 1)?;
    let json = serde_json::to_string_pretty(&profile)
        .map_err(|e| format!("failed to serialize TargetProfile: {e}"))?;
    if let Some(path) = output {
        std::fs::write(&path, format!("{json}\n"))
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
        eprintln!(
            "wrote TargetProfile ({}) to {}",
            profile.target.name,
            path.display()
        );
    } else {
        println!("{json}");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `seismic inspect`
// ---------------------------------------------------------------------------

struct InspectArgs {
    include_std: bool,
    paths: Vec<PathBuf>,
    entry: String,
    profile_path: Option<PathBuf>,
    backend: Option<BackendName>,
    dims: BTreeMap<String, u64>,
    elems: BTreeMap<String, String>,
    batch_m: Option<u32>,
    exact: bool,
    admit_i8: bool,
    json: bool,
}

fn parse_inspect_args(args: &[String]) -> Result<InspectArgs, String> {
    let mut include_std = true;
    let mut paths = Vec::new();
    let mut entry: Option<String> = None;
    let mut profile_path: Option<PathBuf> = None;
    let mut backend: Option<BackendName> = None;
    let mut dims = BTreeMap::new();
    let mut elems = BTreeMap::new();
    let mut batch_m: Option<u32> = None;
    let mut exact = false;
    let mut admit_i8 = false;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--no-std" => include_std = false,
            "--exact" => exact = true,
            "--admit-i8" => admit_i8 = true,
            "--json" => json = true,
            "--entry" => {
                i += 1;
                entry = Some(args.get(i).ok_or("--entry requires a name")?.clone());
            }
            "--profile" => {
                i += 1;
                profile_path = Some(PathBuf::from(
                    args.get(i).ok_or("--profile requires a JSON path")?,
                ));
            }
            "--backend" => {
                i += 1;
                let raw = args.get(i).ok_or("--backend requires a value")?;
                backend = Some(parse_backend(raw)?);
            }
            "--dims" => {
                i += 1;
                let raw = args.get(i).ok_or("--dims requires K=V,...")?;
                parse_u64_kv_list(raw, &mut dims)?;
            }
            "--elems" => {
                i += 1;
                let raw = args.get(i).ok_or("--elems requires K=V,...")?;
                parse_str_kv_list(raw, &mut elems)?;
            }
            "--batch-m" => {
                i += 1;
                let raw = args.get(i).ok_or("--batch-m requires an integer >= 1")?;
                let parsed: u32 = raw
                    .parse()
                    .map_err(|_| format!("invalid --batch-m `{raw}`"))?;
                if parsed == 0 {
                    return Err("--batch-m must be >= 1".to_string());
                }
                batch_m = Some(parsed);
            }
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option `{arg}`\n{INSPECT_USAGE}"));
            }
            path => paths.push(PathBuf::from(path)),
        }
        i += 1;
    }

    if profile_path.is_some() && backend.is_some() {
        return Err("--profile and --backend are mutually exclusive".to_string());
    }
    if paths.is_empty() {
        return Err(format!("missing <file|dir> argument\n{INSPECT_USAGE}"));
    }
    let entry = entry.ok_or_else(|| format!("missing required --entry <name>\n{INSPECT_USAGE}"))?;

    Ok(InspectArgs {
        include_std,
        paths,
        entry,
        profile_path,
        backend,
        dims,
        elems,
        batch_m,
        exact,
        admit_i8,
        json,
    })
}

fn run_inspect(args: &[String]) -> Result<(), String> {
    let parsed = parse_inspect_args(args)?;

    // Determine effective batch_m: explicit --batch-m > O in --dims > M in --dims > 1.
    let batch_m = parsed
        .batch_m
        .or_else(|| {
            parsed
                .dims
                .get("O")
                .or_else(|| parsed.dims.get("M"))
                .and_then(|&v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
        })
        .unwrap_or(1);

    let (mut profile, profile_source) = if let Some(ref path) = parsed.profile_path {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read profile {}: {e}", path.display()))?;
        let prof: TargetProfile = serde_json::from_str(&text)
            .map_err(|e| format!("failed to parse TargetProfile {}: {e}", path.display()))?;
        (prof, format!("profile:{}", path.display()))
    } else {
        let prof = load_local_device_profile(parsed.backend, batch_m)?;
        let src = format!("local:{}", prof.target.name);
        (prof, src)
    };
    profile.caps.batch_m = batch_m;

    let module = load_module(&parsed.paths, parsed.include_std)?;
    let entry_id = module.entry_named(&parsed.entry).ok_or_else(|| {
        let available: Vec<&str> = module.entries().iter().map(|e| e.name.as_str()).collect();
        format!(
            "entry `{}` not found; available entries: {}",
            parsed.entry,
            available.join(", ")
        )
    })?;
    let entry_info = module
        .entries()
        .iter()
        .find(|e| e.name == parsed.entry)
        .ok_or_else(|| format!("entry `{}` missing from module entries", parsed.entry))?;

    let mut elem_bindings = ElementBindings::new();
    let mut resolved_elems = BTreeMap::new();
    for (param, repr_name) in &parsed.elems {
        let repr = lookup_representation(repr_name).ok_or_else(|| {
            format!("unknown representation `{repr_name}` for element parameter `{param}`")
        })?;
        elem_bindings = elem_bindings.bind(param, repr);
        resolved_elems.insert(param.clone(), repr_name.clone());
    }
    for param in &entry_info.element_parameters {
        if elem_bindings.get(param).is_none() {
            return Err(format!(
                "missing --elems binding for entry `{}` element parameter `{param}` (required: {})",
                parsed.entry,
                entry_info.element_parameters.join(", ")
            ));
        }
    }

    let logical_entry = module
        .entry(entry_id, &elem_bindings)
        .map_err(|e| format!("failed to instantiate entry `{}`: {e}", parsed.entry))?;

    let mut options = ScheduleProgramOptions::for_physics(profile.physics);
    let mut lowering_ctx = LoweringContext::default();
    let admit = if parsed.exact {
        options.precision = PrecisionContract::Exact;
        lowering_ctx.policy.precision = PrecisionContract::Exact;
        AdmitContract::Exact
    } else {
        AdmitContract::Standard
    };
    if parsed.admit_i8 {
        options.admit_quantized_act_i8 = true;
        lowering_ctx.policy.quant_accum_admission = QuantAccumulationAdmission::QuantizedActI8;
        lowering_ctx.policy.quant_accum_explicit = true;
    }

    let compiled = compile_logical_entry_uncached_with_statics_and_vk_sat(
        &logical_entry,
        admit,
        &profile.target,
        profile.caps,
        &options,
        &lowering_ctx,
        &parsed.dims,
        profile.s8_coop_mat_saturating,
    )
    .map_err(|e| format!("compilation failed: {e}"))?;

    let report = build_report(
        &parsed.entry,
        &profile,
        &profile_source,
        &parsed.dims,
        &resolved_elems,
        admit,
        &options.precision,
        options.admit_quantized_act_i8,
        &compiled,
    );

    if parsed.json {
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        println!("{json}");
    } else {
        print_human_report(&report);
    }
    Ok(())
}

fn load_module(paths: &[PathBuf], include_std: bool) -> Result<CheckedModule, String> {
    let prelude = if include_std {
        seismic_std::sources()
    } else {
        SourceSet::default()
    };
    seismic_native_library::load(paths, prelude)
        .map(|loaded| loaded.module)
        .map_err(|e| e.to_string())
}

fn parse_backend(raw: &str) -> Result<BackendName, String> {
    match raw.to_ascii_lowercase().as_str() {
        "cuda" => Ok(BackendName::Cuda),
        "metal" => Ok(BackendName::Metal),
        "vulkan" => Ok(BackendName::Vulkan),
        "cpu" => Ok(BackendName::Cpu),
        _ => Err(format!(
            "unknown backend `{raw}` (expected cuda, metal, vulkan, or cpu)"
        )),
    }
}

fn load_local_device_profile(
    requested: Option<BackendName>,
    batch_m: u32,
) -> Result<TargetProfile, String> {
    let devices = Devices::discover(&[]).map_err(|e| format!("device discovery failed: {e}"))?;
    let backend = if let Some(b) = requested {
        b
    } else {
        let topo = devices.topology();
        let preferred = [
            BackendName::Metal,
            BackendName::Cuda,
            BackendName::Vulkan,
            BackendName::Cpu,
        ];
        preferred
            .into_iter()
            .find(|&b| topo.executors().iter().any(|ex| ex.backend() == b))
            .ok_or_else(|| "no local Seismic executors discovered".to_string())?
    };
    let device = devices
        .open_backend(backend)
        .map_err(|e| format!("failed to open local `{}` device: {e}", backend.as_str()))?;
    Ok(target_profile_from_device(&device, batch_m))
}

fn lookup_representation(name: &str) -> Option<seismic_lang::ids::RepresentationId> {
    if let Some(id) = representation(name)
        .or_else(|| representation(&name.to_ascii_lowercase()))
        .or_else(|| representation(&name.to_ascii_uppercase()))
    {
        return Some(id);
    }
    if let Some((stor, lay)) = name.split_once('@') {
        if let Some(layout) = seismic_lang::registry::Layout::parse(&lay.to_ascii_lowercase()) {
            if let Some(id) = seismic_lang::registry::storage(&stor.to_ascii_lowercase(), layout) {
                return Some(id);
            }
        }
    }
    let lower = name.to_ascii_lowercase();
    representation(&format!("gguf_{lower}"))
}

fn parse_u64_kv_list(raw: &str, out: &mut BTreeMap<String, u64>) -> Result<(), String> {
    for part in raw.split(',').filter(|s| !s.is_empty()) {
        let (k, v) = part
            .split_once('=')
            .ok_or_else(|| format!("expected K=V in `--dims`, got `{part}`"))?;
        let val: u64 = v
            .trim()
            .parse()
            .map_err(|_| format!("invalid integer `{v}` for dim `{k}`"))?;
        out.insert(k.trim().to_string(), val);
    }
    Ok(())
}

fn parse_str_kv_list(raw: &str, out: &mut BTreeMap<String, String>) -> Result<(), String> {
    for part in raw.split(',').filter(|s| !s.is_empty()) {
        let (k, v) = part
            .split_once('=')
            .ok_or_else(|| format!("expected K=V in `--elems`, got `{part}`"))?;
        out.insert(k.trim().to_string(), v.trim().to_string());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Structured X-ray report
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InspectReport {
    pub entry: String,
    pub target_name: String,
    pub target_source: String,
    pub backend: String,
    pub batch_m: u32,
    pub admit: String,
    pub dims: BTreeMap<String, u64>,
    pub elems: BTreeMap<String, String>,
    pub launch_count: usize,
    pub protocol_steps: Vec<String>,
    pub launches: Vec<LaunchReport>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LaunchReport {
    pub index: usize,
    pub kinds: Vec<String>,
    pub hardware_paths: Vec<String>,
    pub grid: String,
    pub resolved_grid: Option<[u64; 3]>,
    pub is_grid_collapsed: bool,
    pub block: [u32; 3],
    pub shared_bytes: u32,
    pub dynamic_smem_bytes: u32,
    pub regs_per_thread: u32,
    pub min_ctas_per_sm: u32,
    pub required_subgroup_size: Option<u32>,
    pub tiles: Vec<TileReport>,
    pub mrw: Option<MrwReport>,
    pub split_kv: Option<SplitKvReport>,
    pub split_reduce: Option<SplitReduceReport>,
    pub prequant_acts: usize,
    pub contractions: Vec<ContractionTraceReport>,
    pub instruction_histogram: BTreeMap<String, u64>,
    pub source_bytes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TileReport {
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u8,
    pub use_cp_async: bool,
    pub streaming_loads: bool,
    pub smem_swizzle: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MrwReport {
    pub tile_m: u32,
    pub tile_n: u32,
    pub rows_per_warp: u32,
    pub subgroup_size: u32,
    pub segments: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplitKvReport {
    pub role: String,
    pub split_count: String,
    pub exp_base: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplitReduceReport {
    pub role: String,
    pub partitions: u32,
    pub state_len: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContractionTraceReport {
    pub chosen_recipes: Vec<RecipeSummary>,
    pub candidates: Vec<CandidateTrace>,
    pub notes: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecipeSummary {
    pub tensor_id: u32,
    pub format: String,
    pub view: String,
    pub placement: String,
    pub mma: Option<String>,
    pub fold: Option<String>,
    pub bind_requirements: Vec<String>,
    pub exact_legal: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateTrace {
    pub format: String,
    pub view: String,
    pub mma: Option<String>,
    pub placement: String,
    pub status: String,
    pub reason: String,
}

#[allow(clippy::too_many_arguments)]
fn build_report(
    entry: &str,
    profile: &TargetProfile,
    profile_source: &str,
    dims: &BTreeMap<String, u64>,
    elems: &BTreeMap<String, String>,
    admit: AdmitContract,
    precision: &PrecisionContract,
    admit_i8: bool,
    compiled: &CompiledLogicalEntry,
) -> InspectReport {
    let backend_label = format_backend_target(profile.caps.backend);
    let protocol_steps: Vec<String> = compiled
        .protocol_steps
        .iter()
        .map(|s| format!("{:?}", s.kind))
        .collect();

    let kernels: Vec<&ScheduledKernel> = compiled
        .artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();

    let mut launches = Vec::with_capacity(kernels.len());
    for (idx, kernel) in kernels.iter().enumerate() {
        let source_text = if idx == 0 {
            compiled.source.text.as_str()
        } else {
            compiled
                .extra_sources
                .get(idx - 1)
                .map(|s| s.text.as_str())
                .unwrap_or("")
        };
        let cpu_c = compiled
            .cpu_c_sources
            .get(idx)
            .map(|c| c.c_source.as_str())
            .unwrap_or("");
        let spirv_words_owned: Option<Vec<u32>> = if idx == 0 {
            compiled.spirv_words.clone()
        } else if source_text.starts_with("SPIRV:") {
            decode_spirv_words(source_text)
        } else {
            None
        };

        let dynamic_smem_bytes = compiled
            .launch_dynamic_smem_bytes
            .get(idx)
            .copied()
            .unwrap_or(0);
        let dispatch = compiled.launch_dispatches.get(idx);

        launches.push(build_launch_report(
            idx,
            kernel,
            dispatch,
            profile,
            precision,
            admit_i8,
            dims,
            dynamic_smem_bytes,
            source_text,
            cpu_c,
            spirv_words_owned.as_deref(),
        ));
    }

    InspectReport {
        entry: entry.to_string(),
        target_name: profile.target.name.clone(),
        target_source: profile_source.to_string(),
        backend: backend_label,
        batch_m: profile.caps.batch_m,
        admit: format!("{admit:?}"),
        dims: dims.clone(),
        elems: elems.clone(),
        launch_count: launches.len(),
        protocol_steps,
        launches,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_launch_report(
    index: usize,
    kernel: &ScheduledKernel,
    dispatch: Option<&NativeLaunchDispatch>,
    profile: &TargetProfile,
    precision: &PrecisionContract,
    admit_i8: bool,
    dims: &BTreeMap<String, u64>,
    dynamic_smem_bytes: u32,
    source_text: &str,
    cpu_c_source: &str,
    spirv_words: Option<&[u32]>,
) -> LaunchReport {
    let mut kinds = Vec::new();
    let mut hardware_paths = Vec::new();
    let mut tiles = Vec::new();
    let mut contractions = Vec::new();

    if let Some(split) = kernel.online_softmax_split() {
        let role = match split.role {
            OnlineSoftmaxSplitRole::Partial => "Partial",
            OnlineSoftmaxSplitRole::Merge => "Merge",
        };
        hardware_paths.push(format!("SplitKv({role})"));
    }
    if let Some(sr) = kernel.split_reduce() {
        let role = match sr.role {
            SplitReduceRole::Partial => "Partial",
            SplitReduceRole::Merge => "Merge",
        };
        hardware_paths.push(format!("SplitReduce({role},P={})", sr.partitions));
    }
    if kernel.multi_row_warp_mapping().is_some() {
        hardware_paths.push("Mrw".to_string());
    }

    for node in &kernel.graph().nodes {
        match &node.kind {
            ScheduledNodeKind::ControlOrScalar { .. } => {
                kinds.push("ControlOrScalar".to_string());
            }
            ScheduledNodeKind::ExactOrderedParallelOut {
                parallel_output_axes,
                ..
            } => {
                kinds.push(format!(
                    "ExactOrderedParallelOut(axes={})",
                    parallel_output_axes.len()
                ));
                if !hardware_paths.iter().any(|p| p == "ExactOrderedParallelOut") {
                    hardware_paths.push("ExactOrderedParallelOut".to_string());
                }
            }
            ScheduledNodeKind::Contract {
                recipes,
                tile_m,
                tile_n,
                tile_k,
                stages,
                use_cp_async,
                streaming_loads,
                smem_swizzle,
                ..
            } => {
                kinds.push("Contract".to_string());
                tiles.push(TileReport {
                    tile_m: *tile_m,
                    tile_n: *tile_n,
                    tile_k: *tile_k,
                    stages: *stages,
                    use_cp_async: *use_cp_async,
                    streaming_loads: *streaming_loads,
                    smem_swizzle: smem_swizzle.is_some(),
                });
                let path_tag = classify_contract_path(recipes, profile.caps.backend, kernel);
                if !hardware_paths.contains(&path_tag) {
                    hardware_paths.push(path_tag);
                }
                contractions.push(build_contraction_trace(
                    recipes,
                    kernel,
                    profile,
                    precision,
                    admit_i8,
                ));
            }
            ScheduledNodeKind::PartitionedReduce { merge, .. } => {
                let parts = format_sym_expr(&merge.partitions);
                kinds.push(format!("PartitionedReduce(parts={parts})"));
                if kernel.online_softmax_split().is_none() && kernel.split_reduce().is_none() {
                    if merge.partial_state_vals.len() >= 3 {
                        hardware_paths.push("FlashAttention".to_string());
                    } else {
                        hardware_paths.push("PartitionedReduce".to_string());
                    }
                }
            }
            ScheduledNodeKind::ChunkedWy { chunk_size, .. } => {
                kinds.push(format!("ChunkedWy(C={chunk_size})"));
                hardware_paths.push(format!("Wy(C={chunk_size})"));
            }
            ScheduledNodeKind::PreQuantizeActI8 { spec } => {
                kinds.push(format!("PreQuantizeActI8(g={})", spec.group_elems));
                hardware_paths.push("PreQuantizeActI8".to_string());
            }
        }
    }

    if hardware_paths.is_empty() {
        hardware_paths.push("Scalar".to_string());
    }

    let grid = format_dispatch_grid(kernel.grid());
    let resolved_grid = dispatch.and_then(|d| resolve_native_grid(d, dims));
    let is_grid_collapsed = resolved_grid == Some([1, 1, 1]) || grid == "Direct([1, 1, 1])";

    let mrw = kernel.multi_row_warp_mapping().map(|m| MrwReport {
        tile_m: m.tile_m,
        tile_n: m.tile_n,
        rows_per_warp: m.rows_per_warp,
        subgroup_size: m.subgroup_size,
        segments: m.segments.len(),
    });
    let split_kv = kernel.online_softmax_split().map(|s| SplitKvReport {
        role: format!("{:?}", s.role),
        split_count: format_sym_expr(&s.split_count),
        exp_base: format!("{:?}", s.exp_base),
    });
    let split_reduce = kernel.split_reduce().map(|s| SplitReduceReport {
        role: format!("{:?}", s.role),
        partitions: s.partitions,
        state_len: s.state_len,
    });

    let instruction_histogram = match profile.caps.backend {
        BackendTarget::Cuda { .. } => histogram_ptx(source_text),
        BackendTarget::Metal { .. } => histogram_msl(source_text),
        BackendTarget::Vulkan { .. } => {
            if let Some(words) = spirv_words {
                histogram_spirv(words)
            } else {
                BTreeMap::new()
            }
        }
        BackendTarget::Cpu { .. } => histogram_cpu(source_text, cpu_c_source),
    };

    let budget = kernel.budget();
    LaunchReport {
        index,
        kinds,
        hardware_paths,
        grid,
        resolved_grid,
        is_grid_collapsed,
        block: kernel.block(),
        shared_bytes: budget.smem_bytes,
        dynamic_smem_bytes,
        regs_per_thread: budget.regs_per_thread,
        min_ctas_per_sm: budget.min_ctas_per_sm,
        required_subgroup_size: budget.required_subgroup_size,
        tiles,
        mrw,
        split_kv,
        split_reduce,
        prequant_acts: kernel.prequant_acts().len(),
        contractions,
        instruction_histogram,
        source_bytes: source_text.len(),
    }
}

fn classify_contract_path(
    recipes: &[(seismic_loop_ir::TensorId, ExecutableOperandRecipe)],
    backend: BackendTarget,
    kernel: &ScheduledKernel,
) -> String {
    if let Some(mma) = recipes.iter().find_map(|(_, r)| r.mma()) {
        let unit = match backend {
            BackendTarget::Cuda { .. } => "Mma",
            BackendTarget::Metal { gpu_family, .. } => {
                if gpu_family >= 10 && mma.m >= 32 {
                    "Nax"
                } else {
                    "SimdgroupMma"
                }
            }
            BackendTarget::Vulkan { .. } => "CoopMat",
            BackendTarget::Cpu { .. } => "Sme2",
        };
        return format!("{unit}({})", format_mma(mma));
    }
    if kernel.multi_row_warp_mapping().is_some() {
        if let Some((_, r)) = recipes.iter().find(|(_, r)| !matches!(r.view(), OperandView::ScalarDecoded(_))) {
            return format!("Mrw({})", format_view(r.view()));
        }
        return "Mrw".to_string();
    }
    if let Some((_, r)) = recipes
        .iter()
        .find(|(_, r)| !matches!(r.view(), OperandView::ScalarDecoded(_)))
    {
        return format!("Contract({})", format_view(r.view()));
    }
    "ScalarContract".to_string()
}

fn build_contraction_trace(
    recipes: &[(seismic_loop_ir::TensorId, ExecutableOperandRecipe)],
    kernel: &ScheduledKernel,
    profile: &TargetProfile,
    precision: &PrecisionContract,
    admit_i8: bool,
) -> ContractionTraceReport {
    let chosen_recipes: Vec<RecipeSummary> = recipes
        .iter()
        .map(|(tid, r)| RecipeSummary {
            tensor_id: tid.0,
            format: r.format().name().to_string(),
            view: format_view(r.view()),
            placement: format!("{:?}", r.placement()),
            mma: r.mma().map(format_mma),
            fold: r.fold().map(|f| {
                format!(
                    "g={}{}{}",
                    f.group_elems,
                    if f.has_min_bias { "+min" } else { "" },
                    if f.has_external_tensor_scale {
                        "+tscale"
                    } else {
                        ""
                    }
                )
            }),
            bind_requirements: r
                .bind_requirements()
                .iter()
                .map(|b| format!("{b:?}"))
                .collect(),
            exact_legal: r.exact_legal(),
        })
        .collect();

    let mut candidates = Vec::new();
    let mut notes = Vec::new();
    let prequant_a_hoisted = !kernel.prequant_acts().is_empty();

    for (_, chosen) in recipes {
        let fmt = chosen.format();
        let all_hw = derive_recipes(fmt, profile.caps);
        let admitted = derive_recipes_for_precision(fmt, profile.caps, precision);

        // Surface notable hardware-gated misses that aren't even in `all_hw`.
        if fmt.name().to_ascii_lowercase().contains("nvfp4") {
            if let BackendTarget::Cuda {
                sm_arch,
                has_nvfp4_mma,
                ..
            } = profile.caps.backend
            {
                if sm_arch < 120 || !has_nvfp4_mma {
                    notes.push(format!(
                        "{}: NVFP4 DirectNative MMA unavailable (sm_arch={sm_arch} < 120 or has_nvfp4_mma={has_nvfp4_mma})",
                        fmt.name()
                    ));
                }
            }
        }

        let roofline = ContractionRoofline::from_physics(&profile.physics, fmt);
        let m_cross = roofline.m_crossover();

        for cand in &all_hw {
            let is_chosen = cand == chosen;
            let (status, reason) = if is_chosen {
                ("chosen".to_string(), "selected by scheduler".to_string())
            } else if precision.is_exact() && !cand.exact_legal() {
                (
                    "rejected".to_string(),
                    "Exact precision contract forbids non-exact recipe".to_string(),
                )
            } else if !admitted.contains(cand) {
                if !precision.allows_i8_activation_quant()
                    && (matches!(cand.view(), OperandView::ExactSignedI8 { .. })
                        || cand.mma().is_some_and(|m| m.a == MmaElem::S8))
                {
                    (
                        "rejected".to_string(),
                        "i8 activation quantization disallowed by PrecisionContract".to_string(),
                    )
                } else if !precision.allows_lossy_narrowing()
                    && recipe_is_lossy_narrowing(fmt, cand)
                {
                    (
                        "rejected".to_string(),
                        "lossy narrowing disallowed by PrecisionContract".to_string(),
                    )
                } else {
                    (
                        "rejected".to_string(),
                        "filtered out by PrecisionContract".to_string(),
                    )
                }
            } else if let Some(spec) = cand.mma() {
                explain_skipped_mma(
                    spec,
                    chosen.mma(),
                    profile,
                    admit_i8,
                    prequant_a_hoisted,
                    m_cross,
                )
            } else {
                (
                    "skipped".to_string(),
                    "lower priority / dominated by chosen recipe".to_string(),
                )
            };

            candidates.push(CandidateTrace {
                format: fmt.name().to_string(),
                view: format_view(cand.view()),
                mma: cand.mma().map(format_mma),
                placement: format!("{:?}", cand.placement()),
                status,
                reason,
            });
        }
    }

    ContractionTraceReport {
        chosen_recipes,
        candidates,
        notes,
    }
}

fn explain_skipped_mma(
    spec: MmaSpec,
    chosen_mma: Option<MmaSpec>,
    profile: &TargetProfile,
    admit_i8: bool,
    prequant_a_hoisted: bool,
    m_cross: u32,
) -> (String, String) {
    if !profile.target.supports_mma(spec) {
        return (
            "rejected".to_string(),
            format!(
                "target.supported_mmas does not advertise {}",
                format_mma(spec)
            ),
        );
    }
    if spec.a == MmaElem::S8 && !admit_i8 {
        return (
            "rejected".to_string(),
            "admit_quantized_act_i8 = false".to_string(),
        );
    }
    if chosen_mma.is_none() && profile.caps.batch_m <= m_cross {
        return (
            "skipped".to_string(),
            format!(
                "M={} <= m_crossover={m_cross} (streaming vector / MRW cheaper than MMA)",
                profile.caps.batch_m
            ),
        );
    }
    if spec.a == MmaElem::S8
        && matches!(profile.caps.backend, BackendTarget::Vulkan { .. })
        && !prequant_a_hoisted
    {
        return (
            "skipped".to_string(),
            "prequant_a_hoisted = false (opaque S8 CoopMat without hoisted Q_X)".to_string(),
        );
    }
    if let Some(chosen) = chosen_mma {
        return (
            "skipped".to_string(),
            format!(
                "out-ranked by {} (prequant_a_hoisted={prequant_a_hoisted})",
                format_mma(chosen)
            ),
        );
    }
    (
        "skipped".to_string(),
        format!(
            "not selected for M={} (m_crossover={m_cross}, prequant_a_hoisted={prequant_a_hoisted})",
            profile.caps.batch_m
        ),
    )
}

// ---------------------------------------------------------------------------
// Emitted instruction histograms (PTX / MSL / SPIR-V / CPU)
// ---------------------------------------------------------------------------

fn histogram_ptx(ptx: &str) -> BTreeMap<String, u64> {
    let mut h = BTreeMap::new();
    for raw_line in ptx.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty()
            || line.starts_with('.')
            || line.starts_with('{')
            || line.starts_with('}')
            || line.ends_with(':')
        {
            continue;
        }
        // Strip optional predicate `@p0` / `@!p0`.
        let stmt = if line.starts_with('@') {
            line.split_whitespace().skip(1).collect::<Vec<_>>().join(" ")
        } else {
            line.to_string()
        };
        let Some(op) = stmt.split_whitespace().next() else {
            continue;
        };
        if op.starts_with("mma.sync") {
            *h.entry("mma.sync".to_string()).or_insert(0) += 1;
        } else if op.starts_with("dp4a.") {
            *h.entry("dp4a".to_string()).or_insert(0) += 1;
        } else if op.starts_with("cvt.") && op.contains("e2m1") {
            *h.entry("cvt.e2m1".to_string()).or_insert(0) += 1;
        } else if op.starts_with("cp.async") {
            *h.entry("cp.async".to_string()).or_insert(0) += 1;
        } else if op.starts_with("ld.global") {
            if op.contains(".v4.") {
                *h.entry("ld.global.v4".to_string()).or_insert(0) += 1;
            } else if op.contains(".v2.") {
                *h.entry("ld.global.v2".to_string()).or_insert(0) += 1;
            } else if op.ends_with(".u8") || op.ends_with(".s8") || op.ends_with(".b8") {
                *h.entry("ld.global.u8".to_string()).or_insert(0) += 1;
            } else {
                *h.entry("ld.global.scalar".to_string()).or_insert(0) += 1;
            }
        } else if op.starts_with("ld.shared") {
            *h.entry("ld.shared".to_string()).or_insert(0) += 1;
        } else if op.starts_with("st.shared") {
            *h.entry("st.shared".to_string()).or_insert(0) += 1;
        } else if op.starts_with("fma.") {
            if op.contains("f16x2") || op.contains("bf16x2") {
                *h.entry("fma.packed".to_string()).or_insert(0) += 1;
            } else {
                *h.entry("fma.scalar".to_string()).or_insert(0) += 1;
            }
        } else if op.starts_with("bar.sync") || op.starts_with("barrier.sync") {
            *h.entry("bar.sync".to_string()).or_insert(0) += 1;
        } else if op.starts_with("shfl.sync") {
            *h.entry("shfl.sync".to_string()).or_insert(0) += 1;
        } else if op.starts_with("lop3.") {
            *h.entry("lop3".to_string()).or_insert(0) += 1;
        } else if op.starts_with("prmt.") {
            *h.entry("prmt".to_string()).or_insert(0) += 1;
        }
    }
    h
}

fn histogram_msl(msl: &str) -> BTreeMap<String, u64> {
    let mut h = BTreeMap::new();
    for raw_line in msl.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.contains("matmul2d") {
            *h.entry("nax.matmul2d".to_string()).or_insert(0) += 1;
        }
        if line.contains("simdgroup_multiply_accumulate") {
            *h.entry("simdgroup_mma".to_string()).or_insert(0) += 1;
        }
        if line.contains("threadgroup_barrier") {
            *h.entry("threadgroup_barrier".to_string()).or_insert(0) += 1;
        }
        if line.contains("simd_shuffle") || line.contains("simd_sum") || line.contains("simd_max") {
            *h.entry("simd_shuffle".to_string()).or_insert(0) += 1;
        }
        if line.contains("fma(") {
            *h.entry("fma".to_string()).or_insert(0) += 1;
        }
        if line.contains("uint4") || line.contains("ulong2") || line.contains("float4") {
            *h.entry("vec4_load_or_op".to_string()).or_insert(0) += 1;
        }
        if line.contains("uint8_t*") || line.contains("int8_t*") || line.contains("uchar*") {
            *h.entry("scalar_u8_access".to_string()).or_insert(0) += 1;
        }
    }
    h
}

fn decode_spirv_words(text: &str) -> Option<Vec<u32>> {
    let rest = text.strip_prefix("SPIRV:")?;
    rest.split_whitespace()
        .map(|hex| u32::from_str_radix(hex, 16).ok())
        .collect()
}

fn histogram_spirv(words: &[u32]) -> BTreeMap<String, u64> {
    let mut h = BTreeMap::new();
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return h;
    }

    // Track basic scalar/vector type widths so we can distinguish vectorized vs u8 loads.
    const OP_EXT_INST: u16 = 12;
    const OP_TYPE_INT: u16 = 21;
    const OP_TYPE_VECTOR: u16 = 23;
    const OP_LOAD: u16 = 61;
    const OP_CONTROL_BARRIER: u16 = 224;
    const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
    const OP_SDOT: u16 = 4450;
    const OP_UDOT: u16 = 4451;
    const OP_COOP_MAT_LOAD: u16 = 4457;
    const OP_COOP_MAT_STORE: u16 = 4458;
    const OP_COOP_MAT_MUL_ADD: u16 = 4459;
    const GLSL_FMA: u32 = 50;

    let mut int_widths: BTreeMap<u32, u32> = BTreeMap::new();
    let mut vec_lens: BTreeMap<u32, (u32, u32)> = BTreeMap::new(); // id -> (elem_ty, count)

    let mut idx = 5usize;
    while idx < words.len() {
        let word = words[idx];
        let count = (word >> 16) as usize;
        let opcode = (word & 0xffff) as u16;
        if count == 0 || idx + count > words.len() {
            break;
        }
        let operands = &words[idx + 1..idx + count];
        match opcode {
            OP_TYPE_INT if operands.len() >= 2 => {
                int_widths.insert(operands[0], operands[1]);
            }
            OP_TYPE_VECTOR if operands.len() >= 3 => {
                vec_lens.insert(operands[0], (operands[1], operands[2]));
            }
            OP_COOP_MAT_MUL_ADD => {
                *h.entry("OpCooperativeMatrixMulAddKHR".to_string())
                    .or_insert(0) += 1;
            }
            OP_COOP_MAT_LOAD => {
                *h.entry("OpCooperativeMatrixLoadKHR".to_string())
                    .or_insert(0) += 1;
            }
            OP_COOP_MAT_STORE => {
                *h.entry("OpCooperativeMatrixStoreKHR".to_string())
                    .or_insert(0) += 1;
            }
            OP_SDOT | OP_UDOT => {
                *h.entry("OpSDot".to_string()).or_insert(0) += 1;
            }
            OP_CONTROL_BARRIER => {
                *h.entry("OpControlBarrier".to_string()).or_insert(0) += 1;
            }
            OP_GROUP_NON_UNIFORM_SHUFFLE | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR => {
                *h.entry("OpGroupNonUniformShuffle".to_string())
                    .or_insert(0) += 1;
            }
            OP_EXT_INST if operands.len() >= 4 && operands[3] == GLSL_FMA => {
                let res_ty = operands[0];
                if vec_lens.contains_key(&res_ty) {
                    *h.entry("fma.packed".to_string()).or_insert(0) += 1;
                } else {
                    *h.entry("fma.scalar".to_string()).or_insert(0) += 1;
                }
            }
            OP_LOAD if !operands.is_empty() => {
                let res_ty = operands[0];
                if let Some(&(_, len)) = vec_lens.get(&res_ty) {
                    if len >= 4 {
                        *h.entry("OpLoad.v4".to_string()).or_insert(0) += 1;
                    } else {
                        *h.entry("OpLoad.vec".to_string()).or_insert(0) += 1;
                    }
                } else if int_widths.get(&res_ty) == Some(&8) {
                    *h.entry("OpLoad.u8".to_string()).or_insert(0) += 1;
                } else {
                    *h.entry("OpLoad.scalar".to_string()).or_insert(0) += 1;
                }
            }
            _ => {}
        }
        idx += count;
    }
    h
}

fn histogram_cpu(asm_or_ir: &str, c_source: &str) -> BTreeMap<String, u64> {
    let mut h = BTreeMap::new();
    let combined = if !c_source.is_empty() {
        c_source
    } else {
        asm_or_ir
    };
    for raw_line in combined.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        if line.contains("_mm512_dpbusd") || line.contains("vpdpbusd") {
            *h.entry("avx512.vnni.dpbusd".to_string()).or_insert(0) += 1;
        }
        if line.contains("_mm512_fmadd") || line.contains("vfmadd") {
            *h.entry("avx512.fma".to_string()).or_insert(0) += 1;
        }
        if line.contains("vdotq_s32") || line.contains("sdot") {
            *h.entry("neon.sdot".to_string()).or_insert(0) += 1;
        }
        if line.contains("svmla") || line.contains("smopa") || line.contains("fmopa") {
            *h.entry("sme2.mopa".to_string()).or_insert(0) += 1;
        }
        if line.contains("vfmaq_f32") {
            *h.entry("neon.fma".to_string()).or_insert(0) += 1;
        }
        if line.contains("fmaf(") {
            *h.entry("fma.scalar".to_string()).or_insert(0) += 1;
        }
    }
    h
}

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------

fn format_backend_target(backend: BackendTarget) -> String {
    match backend {
        BackendTarget::Cuda {
            sm_arch,
            has_nvfp4_mma,
            has_dp4a,
            has_bf16,
        } => format!(
            "cuda(sm{sm_arch}, nvfp4_mma={has_nvfp4_mma}, dp4a={has_dp4a}, bf16={has_bf16})"
        ),
        BackendTarget::Metal {
            gpu_family,
            has_simdgroup_matrix,
            has_nax_int8,
            has_bf16,
        } => format!(
            "metal(family={gpu_family}, sg_mma={has_simdgroup_matrix}, nax_i8={has_nax_int8}, bf16={has_bf16})"
        ),
        BackendTarget::Vulkan {
            subgroup_size,
            has_coop_mat,
            has_int8_coop_mat,
            has_int_dot,
            has_bf16,
        } => format!(
            "vulkan(sg={subgroup_size}, coop_mat={has_coop_mat}, s8_coop_mat={has_int8_coop_mat}, int_dot={has_int_dot}, bf16={has_bf16})"
        ),
        BackendTarget::Cpu {
            has_sme2,
            has_neon_sdot,
            has_avx512_vnni,
        } => format!(
            "cpu(sme2={has_sme2}, neon_sdot={has_neon_sdot}, avx512_vnni={has_avx512_vnni})"
        ),
    }
}

fn format_mma(spec: MmaSpec) -> String {
    format!(
        "{}x{}x{} {:?}x{:?}->{:?}{}",
        spec.m,
        spec.n,
        spec.k,
        spec.a,
        spec.b,
        spec.acc,
        if spec.block_scaled { " [blk]" } else { "" }
    )
}

fn format_view(view: OperandView) -> String {
    match view {
        OperandView::DirectNative(elem) => format!("DirectNative({elem:?})"),
        OperandView::SwarPacked {
            bits,
            target,
            needs_prmt,
            ..
        } => format!(
            "SwarPacked({bits}b->{target:?}{})",
            if needs_prmt { "+prmt" } else { "" }
        ),
        OperandView::NativeUnpack { from, to } => format!("NativeUnpack({from:?}->{to:?})"),
        OperandView::ExactSignedI8 { code_multiplier } => {
            format!("ExactSignedI8(x{code_multiplier})")
        }
        OperandView::PackedLanes { lanes, carrier } => {
            format!("PackedLanes({lanes}x{carrier:?})")
        }
        OperandView::ScalarDecoded(dt) => format!("ScalarDecoded({dt:?})"),
    }
}

fn format_dispatch_grid(grid: &DispatchGrid) -> String {
    match grid {
        DispatchGrid::Direct([x, y, z]) => format!(
            "Direct([{}, {}, {}])",
            format_sym_expr(x),
            format_sym_expr(y),
            format_sym_expr(z)
        ),
        DispatchGrid::Indirect {
            command_tensor,
            max_grid: [x, y, z],
            ..
        } => format!(
            "Indirect(cmd=t{}, max=[{}, {}, {}])",
            command_tensor.0,
            format_sym_expr(x),
            format_sym_expr(y),
            format_sym_expr(z)
        ),
    }
}

fn format_sym_expr(expr: &SymExpr) -> String {
    match expr {
        SymExpr::Const(v) => v.to_string(),
        SymExpr::Param(v) => format!("p{}", v.0),
        SymExpr::Axis(a) => format!("ax{}", a.0),
        SymExpr::Extent { tensor, axis } => format!("t{}.d{axis}", tensor.0),
        SymExpr::Add(a, b) => format!("({} + {})", format_sym_expr(a), format_sym_expr(b)),
        SymExpr::Sub(a, b) => format!("({} - {})", format_sym_expr(a), format_sym_expr(b)),
        SymExpr::Mul(a, b) => format!("({} * {})", format_sym_expr(a), format_sym_expr(b)),
        SymExpr::FloorDiv(a, b) => {
            format!("floor({} / {})", format_sym_expr(a), format_sym_expr(b))
        }
        SymExpr::CeilDiv(a, b) => {
            format!("ceil({} / {})", format_sym_expr(a), format_sym_expr(b))
        }
        SymExpr::Max(a, b) => format!("max({}, {})", format_sym_expr(a), format_sym_expr(b)),
        SymExpr::Min(a, b) => format!("min({}, {})", format_sym_expr(a), format_sym_expr(b)),
    }
}

fn resolve_native_grid(
    dispatch: &NativeLaunchDispatch,
    dims: &BTreeMap<String, u64>,
) -> Option<[u64; 3]> {
    let exprs = match dispatch {
        NativeLaunchDispatch::Direct(g) => g,
        NativeLaunchDispatch::Indirect { bound_groups, .. } => bound_groups,
    };
    Some([
        eval_native_nat(&exprs[0], dims)?,
        eval_native_nat(&exprs[1], dims)?,
        eval_native_nat(&exprs[2], dims)?,
    ])
}

fn eval_native_nat(
    expr: &seismic_lang::checked::NativeNatExpr,
    dims: &BTreeMap<String, u64>,
) -> Option<u64> {
    use seismic_lang::checked::NativeNatExpr;
    match expr {
        NativeNatExpr::Constant(v) => Some(*v),
        NativeNatExpr::Dimension(name) => dims.get(name).copied(),
        NativeNatExpr::Add(a, b) => eval_native_nat(a, dims)?.checked_add(eval_native_nat(b, dims)?),
        NativeNatExpr::Sub(a, b) => Some(eval_native_nat(a, dims)?.saturating_sub(eval_native_nat(b, dims)?)),
        NativeNatExpr::Mul(a, b) => eval_native_nat(a, dims)?.checked_mul(eval_native_nat(b, dims)?),
        NativeNatExpr::Div(a, b) => {
            let d = eval_native_nat(b, dims)?;
            (d > 0).then(|| eval_native_nat(a, dims).map(|n| n / d))?
        }
        NativeNatExpr::CeilDiv(a, b) => {
            let d = eval_native_nat(b, dims)?;
            (d > 0).then(|| eval_native_nat(a, dims).map(|n| n.div_ceil(d)))?
        }
        NativeNatExpr::Min(a, b) => Some(eval_native_nat(a, dims)?.min(eval_native_nat(b, dims)?)),
        NativeNatExpr::Max(a, b) => Some(eval_native_nat(a, dims)?.max(eval_native_nat(b, dims)?)),
        _ => None,
    }
}

fn print_human_report(report: &InspectReport) {
    println!("=== seismic inspect: {} ===", report.entry);
    println!(
        "target:   {} [{}] ({})",
        report.target_name, report.target_source, report.backend
    );
    println!("admit:    {} | batch_m={}", report.admit, report.batch_m);
    if !report.elems.is_empty() {
        let s: Vec<String> = report.elems.iter().map(|(k, v)| format!("{k}={v}")).collect();
        println!("elems:    {}", s.join(", "));
    }
    if !report.dims.is_empty() {
        let s: Vec<String> = report.dims.iter().map(|(k, v)| format!("{k}={v}")).collect();
        println!("dims:     {}", s.join(", "));
    }
    println!(
        "launches: {}{}",
        report.launch_count,
        if report.protocol_steps.is_empty() {
            String::new()
        } else {
            format!(" | protocol_steps={}", report.protocol_steps.join(", "))
        }
    );

    for l in &report.launches {
        println!();
        let grid_str = match l.resolved_grid {
            Some([x, y, z]) => format!("[{x}, {y}, {z}] ({})", l.grid),
            None => l.grid.clone(),
        };
        println!(
            "--- launch[{}]: {} ---",
            l.index,
            l.hardware_paths.join(" + ")
        );
        println!("  nodes:   {}", l.kinds.join(" -> "));
        println!(
            "  geom:    grid={grid_str} | block={:?} | smem={}B (dyn={}B) | regs={} | min_cta/sm={}{}",
            l.block,
            l.shared_bytes,
            l.dynamic_smem_bytes,
            l.regs_per_thread,
            l.min_ctas_per_sm,
            l.required_subgroup_size
                .map(|sg| format!(" | req_sg={sg}"))
                .unwrap_or_default()
        );
        if l.is_grid_collapsed {
            println!("  WARNING: grid collapsed to [1, 1, 1]!");
        }
        for t in &l.tiles {
            println!(
                "  tile:    {}x{}x{} stages={} cp_async={} streaming={} swizzle={}",
                t.tile_m,
                t.tile_n,
                t.tile_k,
                t.stages,
                t.use_cp_async,
                t.streaming_loads,
                t.smem_swizzle
            );
        }
        if let Some(ref m) = l.mrw {
            println!(
                "  mrw:     tile_m={} tile_n={} rows/warp={} sg={} segments={}",
                m.tile_m, m.tile_n, m.rows_per_warp, m.subgroup_size, m.segments
            );
        }
        if let Some(ref skv) = l.split_kv {
            println!(
                "  splitkv: role={} split_count={} exp={}",
                skv.role, skv.split_count, skv.exp_base
            );
        }
        if let Some(ref sr) = l.split_reduce {
            println!(
                "  splitrd: role={} partitions={} state_len={}",
                sr.role, sr.partitions, sr.state_len
            );
        }
        for (cidx, c) in l.contractions.iter().enumerate() {
            println!("  contraction[{cidx}]:");
            for r in &c.chosen_recipes {
                let mma_s = r
                    .mma
                    .as_deref()
                    .map(|m| format!(" mma=[{m}]"))
                    .unwrap_or_default();
                let fold_s = r
                    .fold
                    .as_deref()
                    .map(|f| format!(" fold=({f})"))
                    .unwrap_or_default();
                println!(
                    "    chosen t{} ({}): {} @ {}{}{}",
                    r.tensor_id, r.format, r.view, r.placement, mma_s, fold_s
                );
            }
            for cand in &c.candidates {
                if cand.status == "chosen" {
                    continue;
                }
                let mma_s = cand
                    .mma
                    .as_deref()
                    .map(|m| format!(" mma=[{m}]"))
                    .unwrap_or_default();
                println!(
                    "    [{}] {} {} @ {}{} -- {}",
                    cand.status, cand.format, cand.view, cand.placement, mma_s, cand.reason
                );
            }
            for note in &c.notes {
                println!("    [note] {note}");
            }
        }
        if !l.instruction_histogram.is_empty() {
            let mut line = String::new();
            for (idx, (k, v)) in l.instruction_histogram.iter().enumerate() {
                if idx > 0 {
                    line.push_str(", ");
                }
                let _ = write!(line, "{k}={v}");
            }
            println!("  isa:     {line} ({} B)", l.source_bytes);
        }
    }
}

// ---------------------------------------------------------------------------
// `seismic inspect diff <before.json> <after.json>`
// ---------------------------------------------------------------------------

fn run_diff(args: &[String]) -> Result<(), String> {
    if args.len() != 2 {
        return Err(format!(
            "usage: seismic inspect diff <before.json> <after.json>\n{INSPECT_USAGE}"
        ));
    }
    let before_text = std::fs::read_to_string(&args[0])
        .map_err(|e| format!("failed to read {}: {e}", args[0]))?;
    let after_text = std::fs::read_to_string(&args[1])
        .map_err(|e| format!("failed to read {}: {e}", args[1]))?;
    let before: InspectReport = serde_json::from_str(&before_text)
        .map_err(|e| format!("failed to parse {}: {e}", args[0]))?;
    let after: InspectReport = serde_json::from_str(&after_text)
        .map_err(|e| format!("failed to parse {}: {e}", args[1]))?;

    let mut regressions = Vec::new();
    let mut changes = Vec::new();

    println!(
        "=== seismic inspect diff: {} ({}) -> {} ({}) ===",
        before.entry, before.target_name, after.entry, after.target_name
    );

    if before.launch_count != after.launch_count {
        let msg = format!("launch_count: {} -> {}", before.launch_count, after.launch_count);
        if after.launch_count > before.launch_count {
            regressions.push(format!("LAUNCH COUNT INCREASED: {msg}"));
        }
        changes.push(msg);
    }

    let max_launches = before.launches.len().max(after.launches.len());
    for i in 0..max_launches {
        match (before.launches.get(i), after.launches.get(i)) {
            (Some(b), Some(a)) => {
                if !b.is_grid_collapsed && a.is_grid_collapsed {
                    regressions.push(format!(
                        "launch[{i}] GRID COLLAPSED: {} -> {}",
                        b.grid, a.grid
                    ));
                }
                if b.grid != a.grid || b.resolved_grid != a.resolved_grid {
                    changes.push(format!(
                        "launch[{i}] grid: {} ({:?}) -> {} ({:?})",
                        b.grid, b.resolved_grid, a.grid, a.resolved_grid
                    ));
                }
                if b.block != a.block {
                    changes.push(format!("launch[{i}] block: {:?} -> {:?}", b.block, a.block));
                }
                if b.shared_bytes != a.shared_bytes || b.dynamic_smem_bytes != a.dynamic_smem_bytes
                {
                    changes.push(format!(
                        "launch[{i}] smem: {}B (dyn {}B) -> {}B (dyn {}B)",
                        b.shared_bytes,
                        b.dynamic_smem_bytes,
                        a.shared_bytes,
                        a.dynamic_smem_bytes
                    ));
                }
                if b.hardware_paths != a.hardware_paths {
                    changes.push(format!(
                        "launch[{i}] paths: {:?} -> {:?}",
                        b.hardware_paths, a.hardware_paths
                    ));
                    for hw_tag in [
                        "Mma(",
                        "Nax(",
                        "SimdgroupMma(",
                        "CoopMat(",
                        "Sme2(",
                        "SplitKv(",
                        "FlashAttention",
                        "Mrw",
                        "Wy(",
                    ] {
                        let had = b.hardware_paths.iter().any(|p| p.starts_with(hw_tag));
                        let has = a.hardware_paths.iter().any(|p| p.starts_with(hw_tag));
                        if had && !has {
                            regressions.push(format!(
                                "launch[{i}] LOST {hw_tag}*: {:?} -> {:?}",
                                b.hardware_paths, a.hardware_paths
                            ));
                        }
                    }
                    let was_scalar = b
                        .hardware_paths
                        .iter()
                        .any(|p| p == "Scalar" || p == "ScalarContract");
                    let is_scalar = a
                        .hardware_paths
                        .iter()
                        .any(|p| p == "Scalar" || p == "ScalarContract");
                    if !was_scalar && is_scalar {
                        regressions.push(format!(
                            "launch[{i}] SCALAR FALLBACK REGRESSION: {:?} -> {:?}",
                            b.hardware_paths, a.hardware_paths
                        ));
                    }
                }
                // Check ISA histogram deltas for high-signal instructions.
                let mut all_keys: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
                all_keys.extend(b.instruction_histogram.keys().map(String::as_str));
                all_keys.extend(a.instruction_histogram.keys().map(String::as_str));
                for key in all_keys {
                    let bv = b.instruction_histogram.get(key).copied().unwrap_or(0);
                    let av = a.instruction_histogram.get(key).copied().unwrap_or(0);
                    if bv != av {
                        changes.push(format!("launch[{i}] isa.{key}: {bv} -> {av}"));
                        let is_hw_accel = matches!(
                            key,
                            "mma.sync"
                                | "nax.matmul2d"
                                | "simdgroup_mma"
                                | "OpCooperativeMatrixMulAddKHR"
                                | "dp4a"
                                | "OpSDot"
                                | "avx512.vnni.dpbusd"
                                | "neon.sdot"
                                | "sme2.mopa"
                        );
                        if is_hw_accel && bv > 0 && av == 0 {
                            regressions.push(format!(
                                "launch[{i}] LOST HARDWARE INSTRUCTION {key}: {bv} -> 0"
                            ));
                        }
                        let is_scalar_u8 = matches!(
                            key,
                            "ld.global.u8" | "OpLoad.u8" | "scalar_u8_access"
                        );
                        if is_scalar_u8 && av > bv {
                            regressions.push(format!(
                                "launch[{i}] SCALAR U8 LOAD INCREASE {key}: {bv} -> {av}"
                            ));
                        }
                    }
                }
            }
            (Some(b), None) => {
                changes.push(format!("launch[{i}] REMOVED: {:?}", b.hardware_paths));
            }
            (None, Some(a)) => {
                changes.push(format!("launch[{i}] ADDED: {:?}", a.hardware_paths));
            }
            (None, None) => {}
        }
    }

    if changes.is_empty() {
        println!("no schedule or ISA differences.");
        return Ok(());
    }

    println!("\nChanges:");
    for c in &changes {
        println!("  - {c}");
    }
    if !regressions.is_empty() {
        println!("\nREGRESSIONS DETECTED ({}):", regressions.len());
        for r in &regressions {
            println!("  [!] {r}");
        }
    }
    Ok(())
}
