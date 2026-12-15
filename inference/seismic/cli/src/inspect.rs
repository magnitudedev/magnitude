//! Local Seismic compiler X-ray (`seismic inspect`) and snapshot diff (`seismic inspect diff`).
//!
//! The prepared artifact supplies launch plans, rejection reasons and lowered
//! programs. Inspections can target an opened device or its saved profile.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

use crate::checked_modules;
use seismic::inspection::{
    Entry, ExecutableManifest, Inspection, Launch, LaunchPlan, Options, ResourceResidency,
};
use seismic::{BackendName, DeviceSpec, Devices};
use serde::{Deserialize, Serialize};

const INSPECT_USAGE: &str = "usage:
  seismic inspect <file|dir>... --entry <name>
                  [--profile <path.json> | --backend <cuda|metal|vulkan|cpu>]
                  [--dims K=V,...] [--elems K=V,...] [--batch-m <N>]
                  [--consts K=V,...] [--optional K=true|false,...]
                  [--exact] [--admit-i8] [--explain] [--dump-isa] [--json]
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
        .map_err(|e| format!("failed to serialize device profile: {e}"))?;
    if let Some(path) = output {
        std::fs::write(&path, format!("{json}\n"))
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
        eprintln!(
            "wrote device profile ({}) to {}",
            profile.name(),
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
    paths: Vec<PathBuf>,
    entry: String,
    profile_path: Option<PathBuf>,
    backend: Option<BackendName>,
    dims: BTreeMap<String, u64>,
    elems: BTreeMap<String, String>,
    consts: BTreeMap<String, String>,
    optional: BTreeMap<String, String>,
    batch_m: Option<u32>,
    exact: bool,
    admit_i8: bool,
    explain: bool,
    dump_isa: bool,
    json: bool,
}

fn parse_inspect_args(args: &[String]) -> Result<InspectArgs, String> {
    let mut paths = Vec::new();
    let mut entry: Option<String> = None;
    let mut profile_path: Option<PathBuf> = None;
    let mut backend: Option<BackendName> = None;
    let mut dims = BTreeMap::new();
    let mut elems = BTreeMap::new();
    let mut consts = BTreeMap::new();
    let mut optional = BTreeMap::new();
    let mut batch_m: Option<u32> = None;
    let mut exact = false;
    let mut admit_i8 = false;
    let mut explain = false;
    let mut dump_isa = false;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--exact" => exact = true,
            "--admit-i8" => admit_i8 = true,
            "--explain" => explain = true,
            "--dump-isa" => dump_isa = true,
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
            flag @ ("--elems" | "--consts" | "--optional") => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| format!("{flag} requires K=V,..."))?;
                let target = match flag {
                    "--elems" => &mut elems,
                    "--consts" => &mut consts,
                    _ => &mut optional,
                };
                parse_str_kv_list(flag, raw, target)?;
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
        paths,
        entry,
        profile_path,
        backend,
        dims,
        elems,
        consts,
        optional,
        batch_m,
        exact,
        admit_i8,
        explain,
        dump_isa,
        json,
    })
}

fn run_inspect(args: &[String]) -> Result<(), String> {
    let parsed = parse_inspect_args(args)?;
    let modules = checked_modules(&parsed.paths).map_err(|e| e.to_string())?;
    let mut matching = modules
        .iter()
        .filter(|m| m.checked().entries().contains_key(&parsed.entry));
    let Some(source) = matching.next() else {
        let entries: Vec<_> = modules
            .iter()
            .flat_map(|m| m.checked().entries().keys().cloned())
            .collect();
        return Err(format!(
            "entry `{}` not found; available entries: {}",
            parsed.entry,
            entries.join(", ")
        ));
    };
    if let Some(other) = matching.next() {
        return Err(format!(
            "ambiguous entry `{}` in {} and {}",
            parsed.entry,
            source.path().display(),
            other.path().display()
        ));
    }
    let entry = parsed.bind(source)?;

    // Determine explicit batch_m override: --batch-m > O in --dims > M in --dims.
    let explicit_batch_m = parsed.batch_m.or_else(|| {
        parsed
            .dims
            .get("O")
            .or_else(|| parsed.dims.get("M"))
            .and_then(|&v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
    });

    let (mut profile, profile_source) = if let Some(ref path) = parsed.profile_path {
        let prof = load_profile_file(path)?;
        (prof, format!("profile:{}", path.display()))
    } else {
        let prof = load_local_device_profile(parsed.backend, explicit_batch_m.unwrap_or(1))?;
        let src = format!("local:{}", prof.name());
        (prof, src)
    };
    if let Some(m) = explicit_batch_m {
        profile.set_batch_m(m);
    }

    let compiled = entry.inspect(
        &profile.device_spec,
        Options {
            batch_m: profile.batch_m(),
            exact: parsed.exact,
            admit_i8: parsed.admit_i8,
        },
    )?;
    let report = build_report(&parsed, &profile, &profile_source, &compiled)?;

    if parsed.json {
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        println!("{json}");
    } else {
        print_human_report(&report, parsed.explain, parsed.dump_isa);
    }
    Ok(())
}

fn load_profile_file(path: &std::path::Path) -> Result<InspectProfile, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read profile {}: {e}", path.display()))?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| format!("failed to parse JSON in profile {}: {e}", path.display()))?;
    let profile = if value
        .as_object()
        .is_some_and(|obj| obj.contains_key("device_spec"))
    {
        serde_json::from_value::<InspectProfile>(value)
            .map_err(|e| format!("failed to parse InspectProfile {}: {e}", path.display()))?
    } else {
        serde_json::from_value::<DeviceSpec>(value)
            .map(|device_spec| InspectProfile {
                name: String::new(),
                device_spec,
                calibration: None,
                batch_m: 1,
            })
            .map_err(|e| format!("failed to parse DeviceSpec {}: {e}", path.display()))?
    };
    let _ = profile.restore_physics()?;
    Ok(profile)
}

impl InspectArgs {
    fn bind<'a>(&self, module: &'a seismic::source::CapturedModule) -> Result<Entry<'a>, String> {
        Entry::bind(
            module,
            &self.entry,
            &self.dims,
            &self.elems,
            &self.consts,
            &self.optional,
        )
    }
}
fn parse_backend(raw: &str) -> Result<BackendName, String> {
    BackendName::parse(&raw.to_ascii_lowercase())
        .ok_or_else(|| format!("unknown backend `{raw}` (expected cuda, metal, vulkan, or cpu)"))
}

fn default_batch_m() -> u32 {
    1
}

/// Serializable inspect device profile backed directly by the authoritative [`DeviceSpec`]
/// and optional calibrated [`seismic::CalibrationRecord`].
#[derive(Clone, Debug, Serialize, Deserialize)]
struct InspectProfile {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    name: String,
    device_spec: DeviceSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    calibration: Option<seismic::CalibrationRecord>,
    #[serde(default = "default_batch_m")]
    batch_m: u32,
}

impl InspectProfile {
    fn name(&self) -> String {
        if !self.name.is_empty() {
            self.name.clone()
        } else {
            self.device_spec.device_id().to_string()
        }
    }

    fn batch_m(&self) -> u32 {
        self.batch_m
    }

    fn set_batch_m(&mut self, batch_m: u32) {
        self.batch_m = batch_m;
    }

    fn restore_physics(&self) -> Result<Option<seismic::DevicePhysics>, String> {
        self.calibration
            .as_ref()
            .map(|record| {
                self.device_spec
                    .restore_calibration(record.clone())
                    .map_err(|e| format!("invalid persisted calibration for `{}`: {e}", self.name()))
            })
            .transpose()
    }
}

fn load_local_device_profile(
    requested: Option<BackendName>,
    batch_m: u32,
) -> Result<InspectProfile, String> {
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
    Ok(InspectProfile {
        name: device.info().name().to_string(),
        device_spec: device.device_spec()?.as_ref().clone(),
        calibration: Some(device.device_physics().observations()),
        batch_m,
    })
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

fn parse_str_kv_list(
    flag: &str,
    raw: &str,
    out: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    for part in raw.split(',').filter(|s| !s.is_empty()) {
        let (k, v) = part
            .split_once('=')
            .ok_or_else(|| format!("expected K=V in `{flag}`, got `{part}`"))?;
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
    #[serde(default)]
    pub consts: BTreeMap<String, String>,
    #[serde(default)]
    pub optional: BTreeMap<String, String>,
    pub manifest: Option<ExecutableManifest>,
    pub launch_count: usize,
    pub protocol_steps: Vec<String>,
    pub launches: Vec<LaunchReport>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LaunchReport {
    #[serde(flatten)]
    pub plan: LaunchPlan,
    pub instruction_histogram: BTreeMap<String, u64>,
    pub source_bytes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    resource_breakdown: Option<ResourceBreakdown>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ResourceBreakdown {
    #[serde(flatten)]
    residency: ResourceResidency,
    limiting_factor: String,
}

impl ResourceBreakdown {
    fn explain(residency: ResourceResidency) -> Self {
        let max = residency.max_feasible_ctas_per_sm;
        let mut factors = Vec::new();
        for (limit, label) in [
            (residency.ctas_by_smem, "smem"),
            (residency.ctas_by_regs, "regs"),
            (residency.ctas_by_warps, "warps"),
            (residency.max_ctas_per_sm, "cta_cap"),
        ] {
            if limit == max {
                factors.push(label);
            }
        }
        let limiting_factor = if factors.is_empty() {
            "threads_per_cta".to_string()
        } else {
            factors.join("+")
        };
        Self {
            residency,
            limiting_factor,
        }
    }
}

fn build_report(
    args: &InspectArgs,
    profile: &InspectProfile,
    profile_source: &str,
    compiled: &Inspection,
) -> Result<InspectReport, String> {
    let launches: Vec<_> = compiled
        .launches()
        .map(|launch| build_launch_report(launch, compiled.target(), args.explain, args.dump_isa))
        .collect::<Result<_, _>>()?;
    Ok(InspectReport {
        entry: compiled.entry_name().to_string(),
        target_name: profile.name(),
        target_source: profile_source.to_string(),
        backend: compiled.target().as_str().to_string(),
        batch_m: profile.batch_m(),
        admit: compiled.admit(),
        dims: args.dims.clone(),
        elems: args.elems.clone(),
        consts: args.consts.clone(),
        optional: args.optional.clone(),
        manifest: compiled.manifest().cloned(),
        launch_count: launches.len(),
        protocol_steps: compiled.protocol_steps().collect(),
        launches,
    })
}

fn build_launch_report(
    launch: Launch<'_>,
    backend: BackendName,
    explain: bool,
    dump_isa: bool,
) -> Result<LaunchReport, String> {
    let source_text = launch.text();
    let cpu_c_source = launch.cpu_c_source().unwrap_or_default();
    let spirv_words = launch.spirv_words();
    let instruction_histogram = match (backend, spirv_words) {
        (BackendName::Vulkan, Some(words)) => histogram_spirv(words),
        (BackendName::Vulkan, None) => {
            return Err(format!(
                "Vulkan launch #{} missing SPIR-V payload",
                launch.ordinal()
            ));
        }
        (other, Some(_)) => {
            return Err(format!(
                "backend `{}` launch #{} unexpectedly carried SPIR-V payload",
                other.as_str(),
                launch.ordinal()
            ));
        }
        (BackendName::Cuda, None) => histogram_ptx(source_text),
        (BackendName::Metal, None) => histogram_msl(source_text),
        (BackendName::Cpu, None) => histogram_cpu(source_text, cpu_c_source),
    };

    let emitted_source = if !cpu_c_source.is_empty() {
        cpu_c_source
    } else {
        source_text
    };
    let source = dump_isa.then(|| emitted_source.to_string());
    Ok(LaunchReport {
        plan: launch.plan(),
        instruction_histogram,
        source_bytes: emitted_source.len(),
        resource_breakdown: explain
            .then(|| launch.resources())
            .flatten()
            .map(ResourceBreakdown::explain),
        source,
    })
}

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
            line.split_whitespace()
                .skip(1)
                .collect::<Vec<_>>()
                .join(" ")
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
                *h.entry("OpGroupNonUniformShuffle".to_string()).or_insert(0) += 1;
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

fn print_human_report(report: &InspectReport, explain: bool, dump_isa: bool) {
    println!("=== seismic inspect: {} ===", report.entry);
    println!(
        "target:   {} [{}] ({})",
        report.target_name, report.target_source, report.backend
    );
    println!("admit:    {} | batch_m={}", report.admit, report.batch_m);
    if !report.elems.is_empty() {
        let s: Vec<String> = report
            .elems
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        println!("elems:    {}", s.join(", "));
    }
    if !report.dims.is_empty() {
        let s: Vec<String> = report
            .dims
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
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

    if explain {
        if let Some(manifest) = &report.manifest {
            for origin in &manifest.origin_manifests {
                println!(
                    "  {} -> {} (launches {:?}, predicted {} ns)",
                    origin.origin,
                    origin.chosen_recipe,
                    origin.realized_kernels,
                    origin.critical_path_ns
                );
                for reason in &origin.rejected_reasons {
                    println!("    rejected: {reason}");
                }
            }
        }
    }
    for l in &report.launches {
        println!();
        let grid_str = match l.plan.resolved_grid {
            Some([x, y, z]) => format!("[{x}, {y}, {z}] ({})", l.plan.grid),
            None => l.plan.grid.clone(),
        };
        println!(
            "--- launch[{}]: {} ---",
            l.plan.index,
            l.plan.hardware_paths.join(" + ")
        );
        println!("  nodes:   {}", l.plan.kinds.join(" -> "));
        println!(
            "  geom:    grid={grid_str} | block={:?} | smem={}B (dyn={}B) | regs={} | min_cta/sm={}{}",
            l.plan.block,
            l.plan.shared_bytes,
            l.plan.dynamic_smem_bytes,
            l.plan.regs_per_thread,
            l.plan.min_ctas_per_sm,
            l.plan.required_subgroup_size
                .map(|sg| format!(" | req_sg={sg}"))
                .unwrap_or_default()
        );
        if l.plan.is_grid_collapsed {
            println!("  WARNING: grid collapsed to [1, 1, 1]!");
        }
        for t in &l.plan.tiles {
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
        if let Some(ref m) = l.plan.mrw {
            println!(
                "  mrw:     tile_m={} tile_n={} rows/warp={} sg={} segments={}",
                m.tile_m, m.tile_n, m.rows_per_warp, m.subgroup_size, m.segments
            );
        }
        if let Some(ref skv) = l.plan.split_kv {
            println!(
                "  splitkv: role={} split_count={} exp={}",
                skv.role, skv.split_count, skv.exp_base
            );
        }
        if let Some(ref sr) = l.plan.split_reduce {
            println!(
                "  splitrd: role={} partitions={} state_len={}",
                sr.role, sr.partitions, sr.state_len
            );
        }
        for (cidx, c) in l.plan.contractions.iter().enumerate() {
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
        }
        if explain {
            if let Some(ResourceBreakdown {
                residency: rb,
                limiting_factor,
            }) = &l.resource_breakdown
            {
                println!(
                    "  budget:  max_cta/sm={} (limit={}) | smem={}/{}B per-cta (max/sm={}B -> {} cta) | regs={}/{} aligned/{} max/thr ({} max/sm -> {} cta) | warps={}/{} ({} thr, sg={} -> {} cta)",
                    rb.max_feasible_ctas_per_sm,
                    limiting_factor,
                    rb.smem_bytes,
                    rb.avail_smem_per_cta,
                    rb.max_smem_per_sm,
                    rb.ctas_by_smem,
                    rb.regs_per_thread,
                    rb.aligned_regs_per_thread,
                    rb.max_regs_per_thread,
                    rb.max_regs_per_sm,
                    rb.ctas_by_regs,
                    rb.warps_per_cta,
                    rb.max_warps_per_sm,
                    rb.block_threads,
                    rb.warp_size,
                    rb.ctas_by_warps,
                );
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
        if dump_isa {
            if let Some(ref src) = l.source {
                println!("--- launch[{}] source ({} B) ---", l.plan.index, src.len());
                println!("{src}");
                println!("--- end launch[{}] source ---", l.plan.index);
            }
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
        let msg = format!(
            "launch_count: {} -> {}",
            before.launch_count, after.launch_count
        );
        if after.launch_count > before.launch_count {
            regressions.push(format!("LAUNCH COUNT INCREASED: {msg}"));
        }
        changes.push(msg);
    }

    let max_launches = before.launches.len().max(after.launches.len());
    for i in 0..max_launches {
        match (before.launches.get(i), after.launches.get(i)) {
            (Some(b), Some(a)) => {
                if !b.plan.is_grid_collapsed && a.plan.is_grid_collapsed {
                    regressions.push(format!(
                        "launch[{i}] GRID COLLAPSED: {} -> {}",
                        b.plan.grid, a.plan.grid
                    ));
                }
                if b.plan.grid != a.plan.grid || b.plan.resolved_grid != a.plan.resolved_grid {
                    changes.push(format!(
                        "launch[{i}] grid: {} ({:?}) -> {} ({:?})",
                        b.plan.grid, b.plan.resolved_grid, a.plan.grid, a.plan.resolved_grid
                    ));
                }
                if b.plan.block != a.plan.block {
                    changes.push(format!(
                        "launch[{i}] block: {:?} -> {:?}",
                        b.plan.block, a.plan.block
                    ));
                }
                if b.plan.shared_bytes != a.plan.shared_bytes
                    || b.plan.dynamic_smem_bytes != a.plan.dynamic_smem_bytes
                {
                    changes.push(format!(
                        "launch[{i}] smem: {}B (dyn {}B) -> {}B (dyn {}B)",
                        b.plan.shared_bytes,
                        b.plan.dynamic_smem_bytes,
                        a.plan.shared_bytes,
                        a.plan.dynamic_smem_bytes
                    ));
                }
                if b.plan.hardware_paths != a.plan.hardware_paths {
                    changes.push(format!(
                        "launch[{i}] paths: {:?} -> {:?}",
                        b.plan.hardware_paths, a.plan.hardware_paths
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
                        let had = b.plan.hardware_paths.iter().any(|p| p.starts_with(hw_tag));
                        let has = a.plan.hardware_paths.iter().any(|p| p.starts_with(hw_tag));
                        if had && !has {
                            regressions.push(format!(
                                "launch[{i}] LOST {hw_tag}*: {:?} -> {:?}",
                                b.plan.hardware_paths, a.plan.hardware_paths
                            ));
                        }
                    }
                    let was_scalar = b
                        .plan
                        .hardware_paths
                        .iter()
                        .any(|p| p == "Scalar" || p == "ScalarContract");
                    let is_scalar = a
                        .plan
                        .hardware_paths
                        .iter()
                        .any(|p| p == "Scalar" || p == "ScalarContract");
                    if !was_scalar && is_scalar {
                        regressions.push(format!(
                            "launch[{i}] SCALAR FALLBACK REGRESSION: {:?} -> {:?}",
                            b.plan.hardware_paths, a.plan.hardware_paths
                        ));
                    }
                }
                // Check ISA histogram deltas for high-signal instructions.
                let mut all_keys: std::collections::BTreeSet<&str> =
                    std::collections::BTreeSet::new();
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
                        let is_scalar_u8 =
                            matches!(key, "ld.global.u8" | "OpLoad.u8" | "scalar_u8_access");
                        if is_scalar_u8 && av > bv {
                            regressions.push(format!(
                                "launch[{i}] SCALAR U8 LOAD INCREASE {key}: {bv} -> {av}"
                            ));
                        }
                    }
                }
            }
            (Some(b), None) => {
                changes.push(format!("launch[{i}] REMOVED: {:?}", b.plan.hardware_paths));
            }
            (None, Some(a)) => {
                changes.push(format!("launch[{i}] ADDED: {:?}", a.plan.hardware_paths));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_snapshot_preserves_flat_plan_and_resource_fields() {
        let snapshot = serde_json::json!({
            "index": 3, "kinds": ["Contract"], "hardware_paths": ["Mrw"],
            "grid": "[4,1,1]", "resolved_grid": [4,1,1], "is_grid_collapsed": false,
            "block": [32,1,1], "shared_bytes": 512, "dynamic_smem_bytes": 256,
            "regs_per_thread": 31, "min_ctas_per_sm": 1, "required_subgroup_size": 32,
            "tiles": [], "mrw": null, "split_kv": null, "split_reduce": null,
            "prequant_acts": 0, "contractions": [], "instruction_histogram": {"mma.sync": 1},
            "source_bytes": 8, "source": "mma.sync",
            "resource_breakdown": {
                "block_threads": 32, "warp_size": 32, "warps_per_cta": 1,
                "max_warps_per_sm": 64, "ctas_by_warps": 64, "smem_bytes": 512,
                "avail_smem_per_cta": 8192, "max_smem_per_sm": 8192, "ctas_by_smem": 16,
                "regs_per_thread": 31, "aligned_regs_per_thread": 32, "max_regs_per_thread": 255,
                "max_regs_per_sm": 16384, "ctas_by_regs": 16, "max_ctas_per_sm": 32,
                "max_feasible_ctas_per_sm": 16, "limiting_factor": "smem+regs"
            }
        });
        let mut launch: LaunchReport = serde_json::from_value(snapshot.clone()).unwrap();
        let resources = launch.resource_breakdown.take().unwrap();
        launch.resource_breakdown = Some(ResourceBreakdown::explain(resources.residency));
        assert_eq!(serde_json::to_value(&launch).unwrap(), snapshot);
    }

    #[test]
    fn inspect_uses_checked_dimensions_and_staged_representations() {
        let example = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../examples/native/elementwise.seismic");
        let mut parsed = parse_inspect_args(&[
            example.display().to_string(),
            "--entry".into(),
            "read_first".into(),
            "--dims".into(),
            "N=7".into(),
            "--elems".into(),
            "E=bf16".into(),
        ])
        .unwrap();
        let modules = checked_modules(&parsed.paths).unwrap();

        let module = &modules[0];
        let entry = parsed.bind(module).unwrap();
        assert_eq!(entry.dimension("N"), Some(7));
        assert_eq!(
            entry.element("E"),
            Some(seismic::Element::named("bf16").unwrap())
        );
        parsed.dims.insert("M".into(), 7);
        assert_eq!(parsed.bind(module).unwrap_err(), "unknown dimension `M`");
    }
}
