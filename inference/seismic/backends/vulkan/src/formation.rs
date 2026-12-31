//! Formation (§7.2): GLSL → SPIR-V with glslang, dead-code cleanup, the
//! kernel contract, the seal pass and SPIRV-Tools validation
//! ([`compile`]); then, for a module, the `OpFmaKHR` binding of `fma` on
//! devices with `VK_KHR_shader_fma` (§16.1) and one compute pipeline per
//! entry with its workgroup size and group-memory views as specialization
//! constants, full subgroups where the module reads its subgroups
//! ([`uniformity::reads_subgroups`]), a required subgroup size of 32 where
//! the device takes one, and a pipeline cache of its own, whose data is the
//! program's artifact ([`DirectModule::compile`]).

use crate::device::Device;
use crate::device_info::SUBGROUP_WIDTH;
use crate::numbering;
use crate::seal::{self, SEAL_VERSION};
use crate::uniformity;
use std::collections::HashMap;
pub use crate::uniformity::{ADDRESS_TABLE_BLOCK, ARGUMENT_BLOCK, INPUT_BLOCK};
use ash::vk;
use seismic_native_target::{NativeCompilationError, ProgramEntry, ProgramStatistic, StatisticValue};
use spirv_tools::opt::Optimizer;
use spirv_tools::val::Validator;

/// The GLSL compiler this crate links (pinned in its manifest).
pub const GLSLANG_RELEASE: &str = "glslang 0.8.1+275822a";

/// Opt-in environment variable that enables `VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR`
/// on Vulkan compute pipelines (used by tuning/evaluation spill checks).
///
/// Pipeline statistics are never read during model loading, assessment, or
/// inference, and enabling `CAPTURE_STATISTICS_KHR` unconditionally triggers
/// an AMDVLK/LLPC access violation (`0xC0000005`) inside `vkCreateComputePipelines`
/// on large packed compute modules (Issue #355).
pub const PIPELINE_STATISTICS_ENV: &str = "MAGNITUDE_PIPELINE_STATISTICS";

/// Everything besides the source that determines a formed module: the
/// compiler, target, seal passes and the device info they and the driver
/// consume (§7.5), and what every pipeline on the device is created with
/// ([`created_with`]).
pub(crate) fn formation(device: &Device) -> String {
    format!(
        "{};{};create {}",
        compiler(),
        device.info().formation_identity(device.properties()),
        created_with(device).as_raw()
    )
}

/// Whether pipeline statistics capture was opted into via
/// [`PIPELINE_STATISTICS_ENV`].
fn capture_statistics_requested() -> bool {
    std::env::var_os(PIPELINE_STATISTICS_ENV).is_some()
}

/// Pipeline creation flags derived from device capability (`has_executables`)
/// and explicit capture opt-in (`capture_statistics`).
fn pipeline_create_flags(has_executables: bool, capture_statistics: bool) -> vk::PipelineCreateFlags {
    if has_executables && capture_statistics {
        vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR
    } else {
        vk::PipelineCreateFlags::empty()
    }
}

/// What every pipeline on `device` is created with besides what its
/// operation adds: statistics capture only when explicitly requested via
/// [`PIPELINE_STATISTICS_ENV`] and supported by the device. A driver may key a
/// pipeline's cache data by it, so a load creates its pipelines with it as
/// their compile did, and it is part of the formation identity, so no load
/// meets data created without it.
fn created_with(device: &Device) -> vk::PipelineCreateFlags {
    pipeline_create_flags(
        device.inner.executables.is_some(),
        capture_statistics_requested(),
    )
}

/// The part of every formation identity the compiler determines: glslang,
/// the SPIR-V target and the seal passes. Offline formation, which forms no
/// pipeline on a device, is identified by this and the formation target.
pub fn compiler() -> String {
    format!("vulkan;{GLSLANG_RELEASE};spirv 1.6;seal {SEAL_VERSION}")
}

fn toolchain(error: impl std::fmt::Display) -> NativeCompilationError {
    NativeCompilationError::ToolchainFailure(error.to_string())
}

/// Map a Vulkan driver error from pipeline or shader creation, recording
/// logical-device loss and detaching the cached pre-TDR `VkInstance` whenever
/// the driver returns `VK_ERROR_DEVICE_LOST` so callers see `device.is_lost()`
/// and classify the failure as `DeviceLost` instead of a toolchain bug
/// (Issue #901).
fn pipeline_vk_error(
    inner: &crate::device::Inner,
    error: vk::Result,
    message: String,
) -> NativeCompilationError {
    if error == vk::Result::ERROR_DEVICE_LOST {
        let _ = inner.lose(seismic_compiler::errors::ExecutionError::DeviceLost(
            message.clone(),
        ));
    }
    toolchain(message)
}

fn malformed(error: seal::MalformedModule) -> NativeCompilationError {
    NativeCompilationError::MalformedToolchainOutput(error.0)
}

/// Form the launch `entry` of `source` for `environment`: its module
/// ([`compile`]), refused where it reads its subgroups and its workgroup
/// does not hold whole ones on every device ([`launch_size`]), counting a
/// read only the module of another device makes.
pub fn form(
    source: &str,
    entry: &ProgramEntry,
    environment: seal::Environment,
) -> Result<Vec<u32>, NativeCompilationError> {
    let (module, reads_subgroups) = compiled(source, &entry.symbol, environment)?;
    launch_size(entry, reads_subgroups)?;
    Ok(module)
}

/// Compile the launch `kernel` of `source` to SPIR-V, cleaned, sealed for
/// `environment` and validated, its 32-lane hardware joins removed
/// (`shipped`). A module holding a construct the emitted contract forbids
/// ([`seal::contract`], and on its `analysed` copy
/// [`seal::conditional_subtractions`]), or breaking the execution model
/// (`uniformity`, checked through [`execution_model`]), is refused, as glslang
/// refuses invalid source. The seal follows the check, which says whether
/// the module relies on the execution model's assumption, which the seal
/// then declares where the device can, and whether it relies on maximal
/// reconvergence, which the check accepts only where `environment` declares
/// it, so the seal declares it exactly where relied on.
pub fn compile(
    source: &str,
    kernel: &str,
    environment: seal::Environment,
) -> Result<Vec<u32>, NativeCompilationError> {
    compiled(source, kernel, environment).map(|(module, _)| module)
}

/// The variable naming a directory where formation writes the analysed copy
/// (`analysed`, or `inlined` where the execution model was checked on that:
/// [`execution_model`]) of each module it refuses for breaking the contract
/// or the execution model, as SPIR-V assembly in `<kernel>-<digest>.spvasm`, one
/// file per module: the module whose ids the refusal names.
pub const ANALYSED_DIRECTORY: &str = "SEISMIC_VULKAN_ANALYSED";

/// `module` as SPIR-V assembly, its ids as numbers.
fn assembly(module: &[u32]) -> Result<String, NativeCompilationError> {
    use spirv_tools::assembler::{Assembler, DisassembleOptions};
    Ok(spirv_tools::assembler::create(Some(target()))
        .disassemble(
            module,
            DisassembleOptions {
                print: false,
                color: false,
                indent: false,
                show_byte_offset: false,
                no_header: true,
                use_friendly_names: false,
                comment: false,
            },
        )
        .map_err(toolchain)?
        .expect("a disassembly not printed is returned"))
}

/// Shader-level opt-in directive requesting call inlining in shipped SPIR-V
/// regardless of the device's global `inline_calls` setting.
///
/// GLSL ignores unrecognized `#pragma` directives silently. Streaming landing
/// shaders (`lib/streaming/land.glsl`) include this top-level directive so
/// helper calls crossing `barrier()` and Workgroup LDS boundaries are always
/// inlined (avoiding cross-call races on Windows `amdvlk64.dll` LLPC,
/// Issue #355) without turning on global `InlineExhaustive` for general
/// kernels (which crashes `amdvlk64.dll` LLPC in `vkCreateComputePipelines`,
/// Issues #469/#473).
pub const INLINE_CALLS_PRAGMA: &str = "#pragma seismic_inline_calls";

fn requests_inline_calls(source: &str) -> bool {
    source.lines().any(|line| line.trim() == INLINE_CALLS_PRAGMA)
}

/// [`compile`]'s module, and whether it reads its subgroups on some device:
/// as formed for `environment`, or through a 32-lane hardware join, which
/// is a subgroup operation on 64 lanes.
fn compiled(
    source: &str,
    kernel: &str,
    environment: seal::Environment,
) -> Result<(Vec<u32>, bool), NativeCompilationError> {
    let cleaned = cleaned(source, kernel)?;
    let (joins, mut violations) = uniformity::hardware_joins(&cleaned).map_err(malformed)?;
    let Analysed { checked, numbered } = analysed(&cleaned, &joins)?;
    violations.extend(seal::contract(&cleaned).map_err(malformed)?);
    violations.extend(seal::conditional_subtractions(&numbered).map_err(malformed)?);
    let (findings, analysed) = execution_model(&cleaned, &joins, checked, environment.maximal_reconvergence)?;
    violations.extend(findings.violations);
    if !violations.is_empty() {
        if let Some(directory) = std::env::var_os(ANALYSED_DIRECTORY) {
            // One file per module: the specializations of a kernel differ.
            let digest = {
                use std::hash::{Hash, Hasher};
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                analysed.hash(&mut hasher);
                hasher.finish()
            };
            let path = std::path::Path::new(&directory).join(format!("{kernel}-{digest:016x}.spvasm"));
            std::fs::write(&path, assembly(&analysed)?)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        }
        // Written as glslang writes a diagnostic, so readers that keep a
        // toolchain failure's error lines keep it.
        return Err(toolchain(format!(
            "ERROR: `{kernel}` violates the Vulkan kernel contract: {}",
            violations
                .iter()
                .map(|violation| violation.0.as_str())
                .collect::<Vec<_>>()
                .join("; ")
        )));
    }
    let sealed = seal::seal(
        &cleaned,
        environment,
        findings.relies_on_reconvergence,
        findings.relies_on_maximal_reconvergence,
    )
    .map_err(malformed)?;
    validate(&sealed).map_err(NativeCompilationError::MalformedToolchainOutput)?;
    let reads_subgroups = !joins.is_empty() || uniformity::reads_subgroups(&sealed).map_err(malformed)?;
    // When the environment requests return merging (`AMD_PROPRIETARY` LLPC,
    // `QUALCOMM_PROPRIETARY`), prune dead branches, merge early returns, and
    // drop unreachable helpers across every module (not only those declaring
    // `MaximallyReconvergesKHR`) so statically-false macro branches (e.g.
    // `MAXM`/`ROWS`/`PAIRED` in GEMV shaders under `inline_calls = false`) do
    // not ship hundreds of dead subgroup ops and multi-return helpers (#716).
    let merges_returns = environment.merge_maximal_reconvergence_returns;
    let inline_calls = match environment.inline_calls {
        seal::InlineCalls::None if requests_inline_calls(source) => seal::InlineCalls::InlineOnly,
        other => other,
    };
    Ok((
        shipped(sealed, &joins, merges_returns, inline_calls)?,
        reads_subgroups,
    ))
}

/// The launch `kernel` of `source` compiled to SPIR-V by glslang and
/// cleaned ([`clean`]).
fn cleaned(source: &str, kernel: &str) -> Result<Vec<u32>, NativeCompilationError> {
    let compiler = glslang::Compiler::acquire().ok_or_else(|| {
        NativeCompilationError::ToolchainFailure("glslang could not be initialized".into())
    })?;
    let text = glslang::ShaderSource::from(source);
    let defines = [("SEISMIC_KERNEL", Some(kernel))];
    let input = glslang::ShaderInput::new(
        &text,
        glslang::ShaderStage::Compute,
        &options(),
        Some(&defines[..]),
        None,
    )
    .map_err(toolchain)?;
    let shader = glslang::Shader::new(compiler, input).map_err(toolchain)?;
    let compiled = shader.compile().map_err(toolchain)?;
    clean(&compiled)
}

/// The glslang options of every formation.
fn options() -> glslang::CompilerOptions {
    glslang::CompilerOptions {
        source_language: glslang::SourceLanguage::GLSL,
        target: glslang::Target::Vulkan {
            version: glslang::VulkanVersion::Vulkan1_3,
            spirv_version: glslang::SpirvVersion::SPIRV1_6,
        },
        version_profile: None,
        messages: glslang::ShaderMessage::DEFAULT,
    }
}

/// glslang's preprocessed text of `source` for the launch `kernel`, as
/// [`compile`] preprocesses it. glslang parses what it preprocesses, so
/// `source` must parse as a compute shader; a preprocessing failure (an
/// active `#error` among them) is a toolchain failure.
pub fn preprocess(source: &str, kernel: &str) -> Result<String, NativeCompilationError> {
    let compiler = glslang::Compiler::acquire().ok_or_else(|| {
        NativeCompilationError::ToolchainFailure("glslang could not be initialized".into())
    })?;
    let text = glslang::ShaderSource::from(source);
    let defines = [("SEISMIC_KERNEL", Some(kernel))];
    let input = glslang::ShaderInput::new(
        &text,
        glslang::ShaderStage::Compute,
        &options(),
        Some(&defines[..]),
        None,
    )
    .map_err(toolchain)?;
    let shader = glslang::Shader::new(compiler, input).map_err(toolchain)?;
    Ok(shader.get_preprocessed_code())
}

fn target() -> spirv_tools::TargetEnv {
    spirv_tools::TargetEnv::Vulkan_1_3
}

fn validator_options() -> spirv_tools::val::ValidatorOptions {
    spirv_tools::val::ValidatorOptions {
        scalar_block_layout: true,
        ..Default::default()
    }
}

/// SPIRV-Tools validation for the Vulkan 1.3 environment.
pub fn validate(module: &[u32]) -> Result<(), String> {
    spirv_tools::val::create(Some(target()))
        .validate(module, Some(validator_options()))
        .map_err(|error| error.to_string())
}

/// Dead-code cleanup only: the driver compiler does all optimization, and
/// the performance passes would rewrite float math.
///
/// `DeadBranchElim` runs first so statically-dead branches (e.g. `if (false)`,
/// `if (MAXM > 4u)`, `if (PAIRED)`) are folded away before dead-code,
/// dead-variable, and dead-function elimination rather than surviving into
/// shipped SPIR-V on targets that neither merge returns nor inline calls
/// (such as GCN/Vega `AMD_PROPRIETARY` LLPC without `maximal_reconvergence`,
/// Issue #832). `preserve_spec_constants` keeps every specialization-constant
/// branch intact.
///
/// `RemoveUnusedInterfaceVariables` runs before `DeadVariableElimination` so
/// unused `Workgroup` shared-memory views declared by the ABI prefix are
/// dropped from `OpEntryPoint` and deleted rather than surviving into
/// downstream passes (#688).
fn clean(module: &[u32]) -> Result<Vec<u32>, NativeCompilationError> {
    use spirv_tools::opt::Passes;
    let cleaned = optimized(
        module,
        &[
            Passes::DeadBranchElim,
            Passes::AggressiveDCE,
            Passes::RemoveUnusedInterfaceVariables,
            Passes::DeadVariableElimination,
            Passes::EliminateDeadFunctions,
            Passes::EliminateDeadConstant,
        ],
    )?;
    prune_dead_types(&cleaned).map_err(malformed)
}

/// The analysed copies of a cleaned module ([`analysed`]).
struct Analysed {
    /// The copy the execution model is checked on (`uniformity::check`): a
    /// call of a summarised function is a value of its own.
    checked: Vec<u32>,
    /// The copy the contract's value rules are checked on
    /// ([`seal::conditional_subtractions`]): the same, but a call of a
    /// summarised function is numbered as an operation of its arguments, so
    /// two calls with one function and arguments, the first dominating the
    /// second, are one value, as the inlined bodies of a straight-line
    /// function are.
    numbered: Vec<u32>,
}

/// The copies of a cleaned module the execution model and the contract's
/// value rules are checked on, never shipped. Each summarised function
/// ([`uniformity::summarised`]), pure, is kept as a function the analysis
/// summarises at its calls, its arguments passed as values ([`by_value`]);
/// every other call but a 32-lane hardware join's (`joins`, which the check
/// reads) is inlined. Then, in every function, returns are merged into
/// breaks from the function's body (after dead branches go, which the merge
/// requires), private variables made local, locals promoted to SSA, and
/// values numbered ([`numbering::numbered`]): a value computed again where
/// it is already held (an operation of the same operands, or a load of
/// read-only memory, dominated by its first) replaced by that, so the
/// checks run over SSA values and one value is one id. A pure function is
/// analysed once per call's argument state instead of once per inlined
/// copy: a helper unrolled callers call many times is one function, not
/// one body per call. None of these passes is held back by a module's
/// extensions, so the copies are the same in every environment.
fn analysed(module: &[u32], joins: &[uniformity::HardwareJoin]) -> Result<Analysed, NativeCompilationError> {
    use spirv_tools::opt::Passes;
    let module = joins_kept(module, joins);
    // Each function specialised to the constants its calls pass, and the
    // branches they decide pruned, before what it does is judged.
    let module = optimized(&specialised(&module, joins).map_err(malformed)?, &[Passes::DeadBranchElim])?;
    let summarised = uniformity::summarised(&module).map_err(malformed)?;
    let inlined = promoted(&by_value(&module, &summarised).map_err(malformed)?)?;
    Ok(Analysed {
        checked: numbering::numbered(&inlined, false).map_err(malformed)?,
        numbered: numbering::numbered(&inlined, true).map_err(malformed)?,
    })
}

/// The copy of a cleaned module the execution model is checked on without
/// summaries: every call but a 32-lane hardware join's (`joins`) inlined,
/// then as [`analysed`] makes its copies. Its check is the exact one
/// [`execution_model`] falls back to.
fn inlined(module: &[u32], joins: &[uniformity::HardwareJoin]) -> Result<Vec<u32>, NativeCompilationError> {
    numbering::numbered(&promoted(&joins_kept(module, joins))?, false).map_err(malformed)
}

/// `module` with its 32-lane hardware joins (`joins`) kept from inlining,
/// so the check reads each call of one.
fn joins_kept(module: &[u32], joins: &[uniformity::HardwareJoin]) -> Vec<u32> {
    let mut module = module.to_vec();
    for join in joins {
        module[join.at + 3] |= uniformity::DONT_INLINE;
    }
    module
}

/// `module` with every call inlined but those of functions marked
/// `DontInline`, after dead branches go; returns merged into breaks, private
/// variables made local and locals promoted to SSA: [`analysed`]'s and
/// [`inlined`]'s copies before numbering.
fn promoted(module: &[u32]) -> Result<Vec<u32>, NativeCompilationError> {
    use spirv_tools::opt::Passes;
    optimized(
        module,
        &[
            Passes::DeadBranchElim,
            Passes::MergeReturn,
            Passes::InlineExhaustive,
            Passes::EliminateDeadFunctions,
            Passes::PrivateToLocal,
            Passes::SSARewrite,
        ],
    )
}

/// The execution model's findings for `cleaned`, a cleaned module whose
/// 32-lane hardware joins are `joins`, in an environment that declares
/// maximal reconvergence or not, and the copy they name: the one function
/// formation checks the execution model through. `summarised`, the copy
/// with summaries ([`analysed`]), is checked first; summaries only
/// over-approximate (`uniformity`, "Summarised functions"), so where that
/// accepts, the module is accepted. Where it refuses, the copy with every
/// call inlined ([`inlined`]) is checked, the exact check, and its verdict
/// stands: a summary never refuses a module. A module the summarised copy
/// cannot be read in but the inlined one can is a fault of the summaries,
/// and panics rather than hide behind the exact check.
fn execution_model(
    cleaned: &[u32],
    joins: &[uniformity::HardwareJoin],
    summarised: Vec<u32>,
    maximal_reconvergence: bool,
) -> Result<(uniformity::Findings, Vec<u32>), NativeCompilationError> {
    let fault = match uniformity::check(&summarised, maximal_reconvergence) {
        Ok(findings) if findings.violations.is_empty() => return Ok((findings, summarised)),
        Ok(_) => None,
        Err(error) => Some(error),
    };
    let inlined = inlined(cleaned, joins)?;
    let findings = uniformity::check(&inlined, maximal_reconvergence).map_err(malformed)?;
    if let Some(error) = fault {
        panic!("invariant violated: the summarised copy cannot be checked ({error:?}) where the inlined one can");
    }
    Ok((findings, inlined))
}

/// `module` with each call passing constant arguments (scalar integers and
/// booleans, not specialization constants: as values, or through a variable
/// of the caller's that holds one, as glslang passes them) calling a copy of
/// its function specialised to them: the copy's body reads the constants
/// where it read those parameters, and each of its conditional branches whose condition
/// they decide (through compares, logical operations, selections, copies,
/// and phis of one value) branches on that constant, which
/// `DeadBranchElim` then prunes, as it prunes a switch on a constant. One
/// copy is made per function and tuple of constant arguments, and its own
/// calls are specialised in turn, so a constant passed down a chain of
/// calls reaches every body on it, as inlining carries it. A function keeps
/// its name in its copies. The entry point, the hardware joins (`joins`), a
/// function named as one, and a function holding an instruction the
/// analysis does not read, are never copied. This serves the analysed copy
/// alone: a summarised function is judged on what the constants its calls
/// pass leave of it (`uniformity`, "Summarised functions").
fn specialised(module: &[u32], joins: &[uniformity::HardwareJoin]) -> Result<Vec<u32>, seal::MalformedModule> {
    const OP_NAME: u32 = 5;
    const OP_LINE: u32 = 8;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_TYPE_BOOL: u32 = 20;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_CONSTANT_TRUE: u32 = 41;
    const OP_CONSTANT_FALSE: u32 = 42;
    const OP_CONSTANT: u32 = 43;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_PARAMETER: u32 = 55;
    const OP_FUNCTION_END: u32 = 56;
    const OP_FUNCTION_CALL: u32 = 57;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_STORE: u32 = 62;
    const OP_COPY_OBJECT: u32 = 83;
    const OP_LOGICAL_EQUAL: u32 = 164;
    const OP_LOGICAL_NOT_EQUAL: u32 = 165;
    const OP_LOGICAL_OR: u32 = 166;
    const OP_LOGICAL_AND: u32 = 167;
    const OP_LOGICAL_NOT: u32 = 168;
    const OP_SELECT: u32 = 169;
    const OP_PHI: u32 = 245;
    const OP_LABEL: u32 = 248;
    const OP_BRANCH_CONDITIONAL: u32 = 250;
    const OP_SWITCH: u32 = 251;
    const OP_NO_LINE: u32 = 317;
    const STORAGE_FUNCTION: u32 = 7;

    /// What copying reads of the module, and what it adds to it.
    struct Specialising {
        bound: u32,
        /// Scalar integer types → width.
        ints: HashMap<u32, u32>,
        boolean: Option<u32>,
        /// Scalar integer and boolean constants → their type and bits.
        constants: HashMap<u32, (u32, u64)>,
        /// Pointer types.
        pointers: std::collections::HashSet<u32>,
        /// The boolean constants false and true.
        truth: [Option<u32>; 2],
        /// Constants copies need, declared before the first function.
        declared: Vec<u32>,
    }

    impl Specialising {
        fn fresh(&mut self) -> u32 {
            self.bound += 1;
            self.bound - 1
        }

        /// The boolean constant `value`.
        fn truth(&mut self, boolean: u32, value: bool) -> u32 {
            if let Some(id) = self.truth[usize::from(value)] {
                return id;
            }
            let id = self.fresh();
            let opcode = if value { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE };
            self.declared.extend([(3 << 16) | opcode, boolean, id]);
            self.truth[usize::from(value)] = Some(id);
            id
        }

        /// A copy of `template`, a function, whose parameters with an
        /// argument (`substitutable`) read it: a value
        /// parameter is the constant, and each load of a pointer parameter
        /// is. None where an instruction's ids cannot all be told (a switch
        /// on a selector of unknown width).
        fn copy(&mut self, template: &[Vec<u32>], arguments: &[Option<u32>]) -> Option<Vec<Vec<u32>>> {
            // Each id the function defines → the copy's; a value parameter
            // with an argument, and a load of a pointer parameter with one,
            // → it. By id: its type.
            let mut renamed = HashMap::new();
            let mut types = HashMap::new();
            // The copy's parameters, in order; the pointer parameters with
            // an argument → it.
            let mut parameters = Vec::new();
            let mut pointed = HashMap::new();
            for words in template {
                let opcode = words[0] & 0xffff;
                let defined = match opcode {
                    OP_LABEL => Some(words[1]),
                    OP_FUNCTION => Some(words[2]),
                    OP_FUNCTION_PARAMETER => {
                        types.insert(words[2], words[1]);
                        let declared = self.fresh();
                        parameters.push(declared);
                        let argument = arguments.get(parameters.len() - 1).copied().flatten();
                        match argument {
                            Some(argument) if self.pointers.contains(&words[1]) => {
                                pointed.insert(words[2], argument);
                                renamed.insert(words[2], declared);
                            }
                            argument => {
                                renamed.insert(words[2], argument.unwrap_or(declared));
                            }
                        }
                        None
                    }
                    OP_FUNCTION_END | OP_LINE | OP_NO_LINE => None,
                    OP_LOAD if pointed.contains_key(&words[3]) => {
                        types.insert(words[2], words[1]);
                        renamed.insert(words[2], pointed[&words[3]]);
                        None
                    }
                    opcode => uniformity::shape(opcode)?.result.then(|| {
                        types.insert(words[2], words[1]);
                        words[2]
                    }),
                };
                if let Some(id) = defined {
                    let fresh = self.fresh();
                    renamed.insert(id, fresh);
                }
            }
            let rename = |id: u32| renamed.get(&id).copied().unwrap_or(id);
            // By id of the copy: its bits, where the constants decide them.
            let mut known = HashMap::<u32, u64>::new();
            let mut copy = Vec::with_capacity(template.len());
            let mut parameter = 0;
            for words in template {
                let opcode = words[0] & 0xffff;
                // A load of a pointer parameter with an argument is the
                // argument.
                if opcode == OP_LOAD && pointed.contains_key(&words[3]) {
                    continue;
                }
                let mut copied = words.clone();
                match opcode {
                    OP_LABEL => copied[1] = rename(words[1]),
                    OP_FUNCTION => copied[2] = rename(words[2]),
                    OP_FUNCTION_PARAMETER => {
                        copied[2] = parameters[parameter];
                        parameter += 1;
                    }
                    OP_FUNCTION_END | OP_LINE | OP_NO_LINE => {}
                    opcode => {
                        let shape = uniformity::shape(opcode).expect("a copied function's shapes are known");
                        if shape.result {
                            copied[2] = rename(words[2]);
                        }
                        for at in shape.positions(words) {
                            copied[at] = rename(words[at]);
                        }
                        match opcode {
                            // The parents.
                            OP_PHI => {
                                for at in (4..words.len()).step_by(2) {
                                    copied[at] = rename(words[at]);
                                }
                            }
                            // Each case: a literal of the selector's width,
                            // then its target.
                            OP_SWITCH => {
                                let width = types
                                    .get(&words[1])
                                    .or_else(|| self.constants.get(&words[1]).map(|(ty, _)| ty))
                                    .and_then(|ty| self.ints.get(ty))?;
                                let case = width.div_ceil(32) as usize + 1;
                                for at in (3..words.len()).skip(case - 1).step_by(case) {
                                    copied[at] = rename(words[at]);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                // What the constants decide.
                let bits = |id: u32| known.get(&id).copied().or_else(|| self.constants.get(&id).map(|(_, bits)| *bits));
                let decided = match opcode {
                    // Compares of integers of the first operand's width.
                    170..=179 => {
                        let width = types
                            .get(&words[3])
                            .or_else(|| self.constants.get(&copied[3]).map(|(ty, _)| ty))
                            .and_then(|ty| self.ints.get(ty))
                            .copied();
                        match (width, bits(copied[3]), bits(copied[4])) {
                            (Some(width), Some(first), Some(second)) => Some(u64::from(compare(opcode, width, first, second))),
                            _ => None,
                        }
                    }
                    OP_LOGICAL_EQUAL | OP_LOGICAL_NOT_EQUAL | OP_LOGICAL_OR | OP_LOGICAL_AND => {
                        match (bits(copied[3]), bits(copied[4])) {
                            (Some(first), Some(second)) => Some(u64::from(match opcode {
                                OP_LOGICAL_EQUAL => first == second,
                                OP_LOGICAL_NOT_EQUAL => first != second,
                                OP_LOGICAL_OR => first != 0 || second != 0,
                                _ => first != 0 && second != 0,
                            })),
                            // False of `&&` and true of `||` decide alone.
                            (Some(0), None) | (None, Some(0)) if opcode == OP_LOGICAL_AND => Some(0),
                            (Some(1), None) | (None, Some(1)) if opcode == OP_LOGICAL_OR => Some(1),
                            _ => None,
                        }
                    }
                    OP_LOGICAL_NOT => bits(copied[3]).map(|value| u64::from(value == 0)),
                    OP_SELECT => bits(copied[3]).and_then(|condition| bits(copied[if condition != 0 { 4 } else { 5 }])),
                    OP_COPY_OBJECT => bits(copied[3]),
                    // A phi whose incoming values are one value, each
                    // decided already.
                    OP_PHI => {
                        let values = copied[3..].iter().step_by(2).map(|id| bits(*id)).collect::<Vec<_>>();
                        values.first().copied().flatten().filter(|first| values.iter().all(|value| *value == Some(*first)))
                    }
                    _ => None,
                };
                let condition = if opcode == OP_BRANCH_CONDITIONAL { bits(copied[1]) } else { None };
                if let Some(value) = decided {
                    known.insert(copied[2], value);
                }
                if let (Some(boolean), Some(condition)) = (self.boolean, condition) {
                    copied[1] = self.truth(boolean, condition != 0);
                }
                copy.push(copied);
            }
            Some(copy)
        }
    }

    /// By parameter of `body`, a function: a constant argument can take its
    /// place. A value parameter's can; a pointer parameter's, where the
    /// function only loads it whole (glslang passes each argument so,
    /// through a variable of the caller's).
    fn substitutable(body: &[Vec<u32>], pointers: &std::collections::HashSet<u32>) -> Vec<bool> {
        let parameters = body
            .iter()
            .filter(|words| words[0] & 0xffff == OP_FUNCTION_PARAMETER)
            .map(|words| (words[2], pointers.contains(&words[1])))
            .collect::<Vec<_>>();
        let mut substitutable = vec![true; parameters.len()];
        let pointer_parameters = parameters
            .iter()
            .enumerate()
            .filter(|(_, (_, pointer))| *pointer)
            .map(|(index, (id, _))| (*id, index))
            .collect::<HashMap<_, _>>();
        for words in body {
            let opcode = words[0] & 0xffff;
            if matches!(opcode, OP_FUNCTION | OP_FUNCTION_PARAMETER | OP_FUNCTION_END | OP_LABEL | OP_LINE | OP_NO_LINE) {
                continue;
            }
            let Some(shape) = uniformity::shape(opcode) else { return vec![false; parameters.len()] };
            for at in shape.positions(words) {
                if let Some(index) = pointer_parameters.get(&words[at]) {
                    if !(opcode == OP_LOAD && at == 3) {
                        substitutable[*index] = false;
                    }
                }
            }
        }
        substitutable
    }

    /// The function variables of `body` that hold one constant wherever a
    /// call reads them, each with it: initialised or stored with it alone,
    /// and otherwise only loaded or passed to one call, which cannot have
    /// written it before (glslang's variable for an argument). Where the call
    /// comes before its store, it reads an undefined value, which any value,
    /// the constant's too, may be.
    fn holding(body: &[Vec<u32>], constants: &HashMap<u32, (u32, u64)>) -> HashMap<u32, u32> {
        // By variable: its one constant, if it has one yet; and the calls
        // passing it.
        let mut held = HashMap::<u32, (Option<u32>, usize)>::new();
        let mut other = std::collections::HashSet::new();
        for words in body {
            if words[0] & 0xffff == OP_VARIABLE && words[3] == STORAGE_FUNCTION {
                match words.get(4) {
                    Some(initializer) if !constants.contains_key(initializer) => {
                        other.insert(words[2]);
                    }
                    initializer => {
                        held.insert(words[2], (initializer.copied(), 0));
                    }
                }
            }
        }
        for words in body {
            let opcode = words[0] & 0xffff;
            if matches!(opcode, OP_FUNCTION | OP_FUNCTION_PARAMETER | OP_FUNCTION_END | OP_LABEL | OP_LINE | OP_NO_LINE | OP_VARIABLE) {
                continue;
            }
            let Some(shape) = uniformity::shape(opcode) else { return HashMap::new() };
            for at in shape.positions(words) {
                let Some((constant, calls)) = held.get_mut(&words[at]) else { continue };
                let kept = match (opcode, at) {
                    (OP_LOAD, 3) => true,
                    (OP_STORE, 1) => {
                        let stored = words[2];
                        let one = constants.contains_key(&stored) && constant.is_none_or(|held| held == stored);
                        *constant = Some(stored);
                        one
                    }
                    (OP_FUNCTION_CALL, _) => {
                        *calls += 1;
                        *calls == 1
                    }
                    _ => false,
                };
                if !kept {
                    other.insert(words[at]);
                }
            }
        }
        held.into_iter()
            .filter(|(variable, _)| !other.contains(variable))
            .filter_map(|(variable, (constant, _))| constant.map(|constant| (variable, constant)))
            .collect()
    }

    /// The compare `opcode` of `first` and `second`, integers of `width`.
    fn compare(opcode: u32, width: u32, first: u64, second: u64) -> bool {
        let shift = 64 - width.clamp(1, 64);
        let unsigned = |value: u64| (value << shift) >> shift;
        let signed = |value: u64| ((value << shift) as i64) >> shift;
        let (first_unsigned, second_unsigned) = (unsigned(first), unsigned(second));
        let (first_signed, second_signed) = (signed(first), signed(second));
        match opcode {
            170 => first_unsigned == second_unsigned,
            171 => first_unsigned != second_unsigned,
            172 => first_unsigned > second_unsigned,
            173 => first_signed > second_signed,
            174 => first_unsigned >= second_unsigned,
            175 => first_signed >= second_signed,
            176 => first_unsigned < second_unsigned,
            177 => first_signed < second_signed,
            178 => first_unsigned <= second_unsigned,
            _ => first_signed <= second_signed,
        }
    }

    let instructions = seal::instructions(module)?;
    let words_of = |instruction: &seal::Instruction| &module[instruction.start..instruction.start + instruction.words];
    let mut specialising = Specialising {
        bound: module[3],
        ints: HashMap::new(),
        boolean: None,
        constants: HashMap::new(),
        pointers: std::collections::HashSet::new(),
        truth: [None, None],
        declared: Vec::new(),
    };
    // Functions never copied: the entry point, the joins, and those named
    // as joins.
    let mut kept = joins.iter().map(|join| join.ids[0]).collect::<std::collections::HashSet<_>>();
    // Each function's instructions, and where the first starts.
    let mut functions: Vec<Vec<Vec<u32>>> = Vec::new();
    let mut first = None;
    for (index, instruction) in instructions.iter().enumerate() {
        let words = words_of(instruction);
        match instruction.opcode {
            OP_FUNCTION => {
                first = first.or(Some(index));
                functions.push(vec![words.to_vec()]);
            }
            _ if first.is_some() => functions.last_mut().expect("a function's instructions follow it").push(words.to_vec()),
            OP_NAME => {
                if seal::literal_string(&words[2..]).starts_with(uniformity::HARDWARE_JOIN) {
                    kept.insert(words[1]);
                }
            }
            OP_ENTRY_POINT => {
                kept.insert(words[2]);
            }
            OP_TYPE_POINTER => {
                specialising.pointers.insert(words[1]);
            }
            OP_TYPE_BOOL => specialising.boolean = Some(words[1]),
            OP_TYPE_INT => {
                specialising.ints.insert(words[1], words[2]);
            }
            OP_CONSTANT_TRUE | OP_CONSTANT_FALSE if Some(words[1]) == specialising.boolean => {
                let value = instruction.opcode == OP_CONSTANT_TRUE;
                specialising.truth[usize::from(value)] = specialising.truth[usize::from(value)].or(Some(words[2]));
                specialising.constants.insert(words[2], (words[1], u64::from(value)));
            }
            OP_CONSTANT if specialising.ints.get(&words[1]).is_some_and(|width| *width <= 64) => {
                let bits = words[3..].iter().rev().fold(0u64, |value, word| value << 32 | u64::from(*word));
                specialising.constants.insert(words[2], (words[1], bits));
            }
            _ => {}
        }
    }
    let Some(first) = first else { return Ok(module.to_vec()) };
    let templates = functions.clone();
    let template_of = templates.iter().map(|body| (body[0][2], body.as_slice())).collect::<HashMap<_, _>>();
    let substitutable = templates
        .iter()
        .map(|body| (body[0][2], substitutable(body, &specialising.pointers)))
        .collect::<HashMap<_, _>>();
    // By function and arguments (each a constant or not): its copy, if it
    // can be made.
    let mut made = HashMap::<(u32, Vec<Option<u32>>), Option<u32>>::new();
    // By function: its copies.
    let mut copies = HashMap::<u32, Vec<u32>>::new();
    let mut at = 0;
    while at < functions.len() {
        let held = holding(&functions[at], &specialising.constants);
        for position in 0..functions[at].len() {
            let words = &functions[at][position];
            if words[0] & 0xffff != OP_FUNCTION_CALL || kept.contains(&words[3]) || !template_of.contains_key(&words[3]) {
                continue;
            }
            let callee = words[3];
            // Each argument's constant: its own, or that of the variable it
            // points to.
            let arguments = words[4..]
                .iter()
                .zip(&substitutable[&callee])
                .map(|(argument, can)| {
                    let constant = if specialising.constants.contains_key(argument) {
                        Some(*argument)
                    } else {
                        held.get(argument).copied()
                    };
                    constant.filter(|_| *can)
                })
                .collect::<Vec<_>>();
            if arguments.iter().all(Option::is_none) {
                continue;
            }
            let key = (callee, arguments);
            let existing = made.get(&key).copied();
            let copy = match existing {
                Some(copy) => copy,
                None => {
                    let copy = specialising.copy(template_of[&callee], &key.1).map(|body| {
                        let id = body[0][2];
                        functions.push(body);
                        copies.entry(callee).or_default().push(id);
                        id
                    });
                    made.insert(key, copy);
                    copy
                }
            };
            if let Some(copy) = copy {
                functions[at][position][3] = copy;
            }
        }
        at += 1;
    }
    if copies.is_empty() {
        return Ok(module.to_vec());
    }
    let mut out = module[..5].to_vec();
    for instruction in &instructions[..first] {
        let words = words_of(instruction);
        out.extend_from_slice(words);
        if instruction.opcode == OP_NAME {
            for copy in copies.get(&words[1]).into_iter().flatten() {
                out.extend([words[0], *copy]);
                out.extend_from_slice(&words[2..]);
            }
        }
    }
    out.extend(specialising.declared);
    out.extend(functions.into_iter().flatten().flatten());
    out[3] = specialising.bound;
    Ok(out)
}

/// What [`by_value`] makes of a summarised function with a pointer
/// parameter.
struct ByValue {
    /// Its new function type.
    ty: u32,
    /// By parameter: the value a pointer parameter becomes.
    values: Vec<Option<u32>>,
    /// Its original parameter types.
    pointers: Vec<u32>,
    /// Where it writes through a pointer parameter: the struct it returns,
    /// whether its own result is void (else the struct's first member), and
    /// the parameters written, each with its pointee, in the struct's order.
    returned: Option<(u32, bool, Vec<(usize, u32)>)>,
    /// Its original result type.
    result: u32,
}

/// `module` with each summarised function (`summarised`: by parameter,
/// whether it is a pointer, and if so whether the function writes through
/// it) kept from inlining (`DontInline`), its pointer parameters passed by
/// value. Each becomes a value the function stores, at its start, to a
/// variable of its own that takes the parameter's place; where the function
/// writes any, it returns a struct of its result and the values those
/// variables end with. Each call loads the pointers it passes and passes
/// the values, and stores the values returned back through them. The call
/// writes no other memory, and no two of its pointers point into one
/// variable (`summarised`), so this is what it did to them, as GLSL defines
/// `in`, `out` and `inout`. SSA then promotes the variables, and the
/// function's operations read its arguments as values, as the inlined body
/// would.
fn by_value(
    module: &[u32],
    summarised: &HashMap<u32, Vec<Option<bool>>>,
) -> Result<Vec<u32>, seal::MalformedModule> {
    const OP_TYPE_VOID: u32 = 19;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_TYPE_FUNCTION: u32 = 33;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_PARAMETER: u32 = 55;
    const OP_FUNCTION_CALL: u32 = 57;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_STORE: u32 = 62;
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_LABEL: u32 = 248;
    const OP_RETURN: u32 = 253;
    const OP_RETURN_VALUE: u32 = 254;
    const STORAGE_FUNCTION: u32 = 7;
    fn op(opcode: u32, operands: &[u32]) -> Vec<u32> {
        std::iter::once(((operands.len() as u32 + 1) << 16) | opcode).chain(operands.iter().copied()).collect()
    }
    let instructions = seal::instructions(module)?;
    let words_of = |instruction: &seal::Instruction| &module[instruction.start..instruction.start + instruction.words];
    let mut bound = module[3];
    let mut fresh = || {
        bound += 1;
        bound - 1
    };
    // Pointer type → pointee; function type → its words past its id; void.
    let mut pointees = HashMap::new();
    let mut signatures = HashMap::<Vec<u32>, u32>::new();
    let mut signature_of = HashMap::new();
    let mut voids = std::collections::HashSet::new();
    for instruction in &instructions {
        let words = words_of(instruction);
        match instruction.opcode {
            OP_TYPE_VOID => {
                voids.insert(words[1]);
            }
            OP_TYPE_POINTER => {
                pointees.insert(words[1], words[3]);
            }
            OP_TYPE_FUNCTION => {
                signatures.entry(words[2..].to_vec()).or_insert(words[1]);
                signature_of.insert(words[1], words[2..].to_vec());
            }
            _ => {}
        }
    }
    // By summarised function with a pointer parameter: what it becomes; and
    // the types it needs, declared before the first function.
    let mut retyped = HashMap::<u32, ByValue>::new();
    let mut declared = Vec::new();
    for instruction in &instructions {
        let words = words_of(instruction);
        if instruction.opcode != OP_FUNCTION {
            continue;
        }
        let Some(parameters) = summarised.get(&words[2]) else { continue };
        if parameters.iter().all(Option::is_none) {
            continue;
        }
        let original = signature_of
            .get(&words[4])
            .cloned()
            .ok_or_else(|| seal::MalformedModule(format!("%{} has no function type", words[4])))?;
        let (result, pointers) = (original[0], original[1..].to_vec());
        let void = voids.contains(&result);
        let written = parameters
            .iter()
            .enumerate()
            .filter(|(_, written)| **written == Some(true))
            .map(|(index, _)| (index, pointees[&pointers[index]]))
            .collect::<Vec<_>>();
        let returned = (!written.is_empty()).then(|| {
            let ty = fresh();
            let members = (!void).then_some(result).into_iter().chain(written.iter().map(|(_, pointee)| *pointee));
            declared.extend(op(OP_TYPE_STRUCT, &std::iter::once(ty).chain(members).collect::<Vec<_>>()));
            (ty, void, written)
        });
        let mut signature = vec![returned.as_ref().map_or(result, |(ty, _, _)| *ty)];
        for (index, parameter) in parameters.iter().enumerate() {
            signature.push(if parameter.is_some() { pointees[&pointers[index]] } else { pointers[index] });
        }
        let ty = match signatures.get(&signature) {
            Some(ty) => *ty,
            None => {
                let ty = fresh();
                declared.extend(op(OP_TYPE_FUNCTION, &[&[ty][..], &signature].concat()));
                signatures.insert(signature, ty);
                ty
            }
        };
        let values = parameters.iter().map(|parameter| parameter.map(|_| fresh())).collect();
        retyped.insert(words[2], ByValue { ty, values, pointers, returned, result });
    }

    let mut out = module[..5].to_vec();
    let mut declared = Some(declared);
    // What the function being written becomes; its parameter, while they
    // come; the variables its first block opens with, each with the value
    // stored to it, until stored.
    let mut function: Option<&ByValue> = None;
    let mut parameter = 0;
    let mut copies = Vec::new();
    // By parameter written: the variable taking its place.
    let mut variables = HashMap::new();
    // Copies' stores follow the variables of the first block.
    let mut storing = false;
    for instruction in &instructions {
        let words = words_of(instruction);
        let opcode = instruction.opcode;
        if storing && opcode != OP_VARIABLE {
            for &(pointer, value, _) in &copies {
                out.extend(op(OP_STORE, &[pointer, value]));
            }
            copies.clear();
            storing = false;
        }
        match opcode {
            OP_FUNCTION => {
                if let Some(types) = declared.take() {
                    out.extend(types);
                }
                function = retyped.get(&words[2]);
                parameter = 0;
                variables.clear();
                let mut words = words.to_vec();
                if summarised.contains_key(&words[2]) {
                    words[3] = (words[3] & !0x1) | uniformity::DONT_INLINE;
                }
                if let Some(rewritten) = function {
                    words[1] = rewritten.returned.as_ref().map_or(rewritten.result, |(ty, _, _)| *ty);
                    words[4] = rewritten.ty;
                }
                out.extend(words);
            }
            OP_FUNCTION_PARAMETER => {
                let value = function.and_then(|rewritten| rewritten.values[parameter]);
                match value {
                    Some(value) => {
                        out.extend(op(OP_FUNCTION_PARAMETER, &[pointees[&words[1]], value]));
                        copies.push((words[2], value, words[1]));
                        variables.insert(parameter, words[2]);
                    }
                    None => out.extend_from_slice(words),
                }
                parameter += 1;
            }
            OP_LABEL if !copies.is_empty() && !storing => {
                out.extend_from_slice(words);
                for &(pointer, _, ty) in &copies {
                    out.extend(op(OP_VARIABLE, &[ty, pointer, STORAGE_FUNCTION]));
                }
                storing = true;
            }
            // A function writing a pointer parameter returns its result
            // with what the variables taking their places end with.
            OP_RETURN | OP_RETURN_VALUE
                if function.is_some_and(|rewritten| rewritten.returned.is_some()) =>
            {
                let rewritten = function.expect("a rewritten function is being written");
                let (ty, void, written) = rewritten.returned.as_ref().expect("the function returns its writes");
                let mut members = if *void { Vec::new() } else { vec![words[1]] };
                for (index, pointee) in written {
                    let loaded = fresh();
                    out.extend(op(OP_LOAD, &[*pointee, loaded, variables[index]]));
                    members.push(loaded);
                }
                let returned = fresh();
                out.extend(op(OP_COMPOSITE_CONSTRUCT, &[&[*ty, returned][..], &members].concat()));
                out.extend(op(OP_RETURN_VALUE, &[returned]));
            }
            OP_FUNCTION_CALL => {
                let mut call = words.to_vec();
                let Some(rewritten) = retyped.get(&words[3]) else {
                    out.extend(call);
                    continue;
                };
                for (index, value) in rewritten.values.iter().enumerate() {
                    if value.is_some() {
                        let loaded = fresh();
                        out.extend(op(OP_LOAD, &[pointees[&rewritten.pointers[index]], loaded, words[4 + index]]));
                        call[4 + index] = loaded;
                    }
                }
                let Some((ty, void, written)) = &rewritten.returned else {
                    out.extend(call);
                    continue;
                };
                // A void call's result names nothing: the struct takes it.
                let returned = if *void { words[2] } else { fresh() };
                call[1] = *ty;
                call[2] = returned;
                out.extend(call);
                if !*void {
                    out.extend(op(OP_COMPOSITE_EXTRACT, &[rewritten.result, words[2], returned, 0]));
                }
                for (member, (index, pointee)) in written.iter().enumerate() {
                    let value = fresh();
                    let member = member as u32 + u32::from(!*void);
                    out.extend(op(OP_COMPOSITE_EXTRACT, &[*pointee, value, returned, member]));
                    out.extend(op(OP_STORE, &[words[4 + index], value]));
                }
            }
            _ => out.extend_from_slice(words),
        }
    }
    out[3] = bound;
    Ok(out)
}

/// The module formation ships of `module`, a cleaned and sealed module whose
/// execution model holds: each call of a 32-lane hardware join (`joins`)
/// replaced by its argument, and the join's function, with its names and
/// decorations, dropped, as is a function type left unreferenced, so the
/// join costs nothing and the module is the one an identity macro would
/// give, but for the numbering of its ids. It is rewritten as SPIR-V
/// assembly, where every id is a token, and assembled again with its ids
/// kept and the header's version and generator glslang wrote (drivers key
/// workarounds on the generator), then validated as formation validates.
/// Where `merges_returns` (the module declares `MaximallyReconvergesKHR` and
/// the environment enables `merge_maximal_reconvergence_returns`), early
/// returns are merged into one return block per function and dead branches and
/// unreachable helper functions are pruned in a single optimizer pass
/// (`DeadBranchElim`, `MergeReturn`, `EliminateDeadFunctions`,
/// `AggressiveDCE`): `vk::DriverId::AMD_PROPRIETARY` (observed on Windows
/// `amdvlk64.dll` 32.0.31019.6049 / driver `26.10.19.06 (LLPC)`) segfaults
/// (`0xC0000005`) in `vkCreateComputePipelines` on `spirv-val`-valid modules
/// declaring `MaximallyReconvergesKHR` with early returns or dead branches. A
/// module without joins or merged returns is shipped as it is.
fn shipped(
    module: Vec<u32>,
    joins: &[uniformity::HardwareJoin],
    merges_returns: bool,
    inline_calls: seal::InlineCalls,
) -> Result<Vec<u32>, NativeCompilationError> {
    use spirv_tools::assembler::{Assembler, AssemblerOptions};
    const OP_FUNCTION_CALL: u32 = 57;
    let mut shipped = if joins.is_empty() {
        module
    } else {
        let functions = joins.iter().map(|join| join.ids[0]).collect::<std::collections::HashSet<_>>();
        // Each call's result, by the argument it is.
        let mut argument = std::collections::HashMap::new();
        for instruction in seal::instructions(&module).map_err(malformed)? {
            let words = &module[instruction.start..instruction.start + instruction.words];
            if instruction.opcode == OP_FUNCTION_CALL && functions.contains(&words[3]) {
                argument.insert(words[2], words[4]);
            }
        }
        let substitute = |mut id: u32| {
            while let Some(next) = argument.get(&id) {
                id = *next;
            }
            id
        };
        // Ids nothing shipped may name: the joins' own, and the calls'.
        let dropped = joins
            .iter()
            .flat_map(|join| join.ids)
            .chain(argument.keys().copied())
            .collect::<std::collections::HashSet<_>>();
        let text = assembly(&module)?;
        // Each kept line, with the function type it declares.
        let mut kept = Vec::new();
        let mut in_join = false;
        for line in text.lines() {
            let ids = named_ids(line);
            let mut tokens = line.split_whitespace();
            let first = tokens.next().expect("spirv-dis line has an opcode");
            let defined = first.starts_with('%').then(|| ids[0].1);
            let opcode = if defined.is_some() {
                tokens.nth(1).expect("spirv-dis line has an opcode")
            } else {
                first
            };
            if in_join {
                in_join = opcode != "OpFunctionEnd";
                continue;
            }
            if opcode == "OpFunction" && defined.is_some_and(|id| functions.contains(&id)) {
                in_join = true;
                continue;
            }
            if defined.is_some_and(|id| argument.contains_key(&id)) {
                continue;
            }
            if ids.iter().any(|(_, id)| dropped.contains(id)) {
                if matches!(opcode, "OpName" | "OpMemberName" | "OpDecorate" | "OpDecorateId" | "OpDecorateString" | "OpMemberDecorate") {
                    continue;
                }
                assert!(
                    ids.iter().all(|(_, id)| !dropped.contains(id) || argument.contains_key(id)),
                    "a hardware join is named other than by its calls: {line}"
                );
            }
            let mut rewritten = String::with_capacity(line.len());
            let mut at = 0;
            for (span, id) in &ids {
                rewritten.push_str(&line[at..span.start]);
                rewritten.push_str(&format!("%{}", substitute(*id)));
                at = span.end;
            }
            rewritten.push_str(&line[at..]);
            kept.push((rewritten, defined.filter(|_| opcode == "OpTypeFunction")));
        }
        // The ids the kept lines name besides those they declare.
        let named = kept
            .iter()
            .flat_map(|(line, _)| named_ids(line).into_iter().skip(usize::from(line.starts_with('%'))))
            .map(|(_, id)| id)
            .collect::<std::collections::HashSet<_>>();
        let text = kept
            .iter()
            .filter(|(_, function_type)| function_type.is_none_or(|id| named.contains(&id)))
            .map(|(line, _)| format!("{line}\n"))
            .collect::<String>();
        let mut shipped = spirv_tools::assembler::create(Some(target()))
            .assemble(&text, AssemblerOptions { preserve_numeric_ids: true })
            .map(|binary| binary.as_words().to_vec())
            .map_err(toolchain)?;
        shipped[1..3].copy_from_slice(&module[1..3]);
        shipped
    };
    let mut stripped = false;
    let merge_for_inline =
        inline_calls.is_enabled() && (merges_returns || has_called_early_return_helper(&shipped)?);
    if inline_calls.optimizes() {
        // 1. Inline helper calls (merging early returns first when required).
        let mut inline_passes = Vec::with_capacity(4);
        if merge_for_inline {
            inline_passes.push(spirv_tools::opt::Passes::DeadBranchElim);
            inline_passes.push(spirv_tools::opt::Passes::MergeReturn);
        }
        inline_passes.push(spirv_tools::opt::Passes::InlineExhaustive);
        inline_passes.push(spirv_tools::opt::Passes::EliminateDeadFunctions);
        shipped = optimized(&shipped, &inline_passes)?;

        // 2. Promote read-only `OpAccessChain` loads of `Function`-scope struct
        // locals (e.g. `projection_prologue`, `projection_weights`, `Out`,
        // `vision_linear_out`) to `OpLoad` + `OpCompositeExtract` so
        // `SSARewrite` + `InsertExtractElim` + `fold_constant_int_bool_branches`
        // + `DeadBranchElim` fold unreachable format/feature branches away even
        // though spirv-tools' `LocalAccessChainConvert` / `AggressiveDCE`
        // extension allowlists skip modules declaring
        // `SPV_KHR_maximal_reconvergence` or
        // `SPV_KHR_workgroup_memory_explicit_layout` (Issue #724).
        //
        // `spirv-tools`'s `Passes::InsertExtractElim` (`SimplificationPass`)
        // buggily folds `OpUConvert`/`OpSConvert`/`OpFConvert` on constant
        // operands into 8- or 16-bit `OpConstant`s without checking for
        // `OpCapability Int8`/`Int16`/`Float16` (e.g. inlined
        // `element_u8_put(addr, 0u)` in `repack_weight`), which `spirv-val`
        // rejects with `Cannot form constants of 8- or 16-bit types`.
        // `demote_limited_use_narrow_constants` immediately lowers any such
        // illegal narrow constant back into a legal 32-bit `OpConstant` plus
        // entry-block width conversion before the next validated pass.
        // `PrivateToLocal` is deliberately omitted from the shipped pipeline
        // (unlike the unshipped `promoted()` analysis pass): demoting file-scope
        // `Private` register-file arrays (e.g. `gemm.glsl`'s `projection_gemm_*`
        // arrays) into `Function` locals in `main` leaves dynamic `Function`-
        // array `OpAccessChain`s when loops are not unrolled, while `#724`'s
        // dead-branch folding only needs `Function`-scope struct/scalar locals.
        shipped = promote_function_struct_access_chains(&shipped).map_err(malformed)?;
        shipped = optimized(
            &shipped,
            &[
                spirv_tools::opt::Passes::SSARewrite,
                spirv_tools::opt::Passes::InsertExtractElim,
            ],
        )?;
        shipped = demote_limited_use_narrow_constants(&shipped).map_err(malformed)?;
        shipped = fold_constant_int_bool_branches(&shipped).map_err(malformed)?;
        shipped = optimized(
            &shipped,
            &[
                spirv_tools::opt::Passes::DeadBranchElim,
                spirv_tools::opt::Passes::CFGCleanup,
                spirv_tools::opt::Passes::BlockMerge,
            ],
        )?;

        // 3. Reclaim write-only `Function`-scope `OpVariable`s, their dead
        // `OpStore`s, and dead pure SSA chains left behind by `SSARewrite`
        // (without touching `Workgroup` variables, keeping aliased explicit-
        // layout shared blocks 100% intact), then prune dead globals/constants
        // and compact IDs.
        shipped = eliminate_dead_function_locals(&shipped).map_err(malformed)?;
        shipped = optimized(
            &shipped,
            &[
                spirv_tools::opt::Passes::RemoveUnusedInterfaceVariables,
                spirv_tools::opt::Passes::DeadVariableElimination,
                spirv_tools::opt::Passes::EliminateDeadConstant,
                spirv_tools::opt::Passes::CompactIds,
            ],
        )?;
        stripped = true;
    } else if inline_calls.is_enabled() {
        // Plain inlining (`QUALCOMM_PROPRIETARY` Adreno QGLC, Issue #688;
        // `#pragma seismic_inline_calls`): inline helper calls and drop dead
        // branches/variables/constants while preserving glslang's canonical
        // non-SSA CFG (zero `OpPhi`, unmerged 4-block `OpLoopMerge` loops).
        let mut passes = Vec::with_capacity(9);
        if merge_for_inline {
            passes.push(spirv_tools::opt::Passes::DeadBranchElim);
            passes.push(spirv_tools::opt::Passes::MergeReturn);
        }
        passes.extend_from_slice(&[
            spirv_tools::opt::Passes::InlineExhaustive,
            spirv_tools::opt::Passes::EliminateDeadFunctions,
            spirv_tools::opt::Passes::DeadBranchElim,
            spirv_tools::opt::Passes::AggressiveDCE,
            spirv_tools::opt::Passes::RemoveUnusedInterfaceVariables,
            spirv_tools::opt::Passes::DeadVariableElimination,
            spirv_tools::opt::Passes::EliminateDeadConstant,
        ]);
        shipped = optimized(&shipped, &passes)?;
        stripped = true;
    } else if merges_returns {
        shipped = optimized(
            &shipped,
            &[
                spirv_tools::opt::Passes::DeadBranchElim,
                spirv_tools::opt::Passes::MergeReturn,
                spirv_tools::opt::Passes::EliminateDeadFunctions,
                spirv_tools::opt::Passes::AggressiveDCE,
                spirv_tools::opt::Passes::RemoveUnusedInterfaceVariables,
                spirv_tools::opt::Passes::DeadVariableElimination,
                spirv_tools::opt::Passes::EliminateDeadConstant,
            ],
        )?;
        stripped = true;
    } else if !joins.is_empty() {
        validate(&shipped).map_err(NativeCompilationError::MalformedToolchainOutput)?;
    }
    let mut rewritten = false;
    let lowered = lower_unaliased_workgroup_blocks(&shipped).map_err(malformed)?;
    if lowered != shipped {
        shipped = lowered;
        rewritten = true;
    }
    if stripped || rewritten {
        let pruned = prune_dead_types(&shipped).map_err(malformed)?;
        if pruned.len() != shipped.len() {
            shipped = pruned;
            rewritten = true;
        }
    }
    if rewritten {
        validate(&shipped).map_err(NativeCompilationError::MalformedToolchainOutput)?;
    }
    Ok(shipped)
}

/// Rewrite read-only constant-index `OpAccessChain` loads of `Function`-scope
/// `OpTypeStruct` variables into `OpLoad` + `OpCompositeExtract` so
/// `spirv-opt`'s `SSARewrite` + `InsertExtractElim` +
/// `ConditionalConstantPropagation` + `DeadBranchElim` can promote inlined
/// struct parameters (`projection_prologue`, `projection_weights`, `Out`,
/// `vision_linear_out`, etc.) and fold compile-time constant branches even
/// when `LocalAccessChainConvertPass`'s extension allowlist skips the module
/// (Issue #724).
fn promote_function_struct_access_chains(module: &[u32]) -> Result<Vec<u32>, seal::MalformedModule> {
    const OP_NAME: u32 = 5;
    const OP_MEMBER_NAME: u32 = 6;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_CONSTANT: u32 = 43;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_DECORATE_ID: u32 = 332;
    const OP_DECORATE_STRING: u32 = 5632;
    const OP_MEMBER_DECORATE_STRING: u32 = 5633;
    const STORAGE_FUNCTION: u32 = 7;

    let instructions = seal::instructions(module)?;
    let words_of = |i: &seal::Instruction| &module[i.start..i.start + i.words];

    let mut int32_types = std::collections::HashSet::<u32>::new();
    let mut struct_types = std::collections::HashSet::<u32>::new();
    let mut func_ptr_pointee = HashMap::<u32, u32>::new();
    let mut u32_constants = HashMap::<u32, u32>::new();
    // Map `Function` struct variable ID -> struct type ID.
    let mut func_struct_vars = HashMap::<u32, u32>::new();

    for i in &instructions {
        let w = words_of(i);
        match i.opcode {
            OP_TYPE_INT if w.len() >= 4 && w[2] == 32 => {
                int32_types.insert(w[1]);
            }
            OP_TYPE_STRUCT if w.len() >= 2 => {
                struct_types.insert(w[1]);
            }
            OP_TYPE_POINTER if w.len() >= 4 && w[2] == STORAGE_FUNCTION => {
                func_ptr_pointee.insert(w[1], w[3]);
            }
            OP_CONSTANT if w.len() == 4 && int32_types.contains(&w[1]) => {
                u32_constants.insert(w[2], w[3]);
            }
            OP_VARIABLE if w.len() >= 4 && w[3] == STORAGE_FUNCTION => {
                if let Some(&pointee) = func_ptr_pointee.get(&w[1]) {
                    if struct_types.contains(&pointee) {
                        func_struct_vars.insert(w[2], pointee);
                    }
                }
            }
            _ => {}
        }
    }
    if func_struct_vars.is_empty() {
        return Ok(module.to_vec());
    }

    // Candidate access chains: `ac_id -> (base_var_id, struct_ty_id, literal_indices)`.
    let mut candidates = HashMap::<u32, (u32, u32, Vec<u32>)>::new();
    for i in &instructions {
        if i.opcode != OP_ACCESS_CHAIN && i.opcode != OP_IN_BOUNDS_ACCESS_CHAIN {
            continue;
        }
        let w = words_of(i);
        if w.len() < 5 {
            continue;
        }
        let Some(&struct_ty) = func_struct_vars.get(&w[3]) else {
            continue;
        };
        let mut indices = Vec::with_capacity(w.len() - 4);
        let mut all_const = true;
        for &idx_id in &w[4..] {
            if let Some(&val) = u32_constants.get(&idx_id) {
                indices.push(val);
            } else {
                all_const = false;
                break;
            }
        }
        if all_const {
            candidates.insert(w[2], (w[3], struct_ty, indices));
        }
    }
    if candidates.is_empty() {
        return Ok(module.to_vec());
    }

    // Disqualify any candidate access chain used by anything other than a plain
    // 4-word `OpLoad`, AND disqualify any base struct variable that has ANY use
    // other than whole-struct `OpStore` / `OpLoad` or an eligible read-only
    // candidate access chain. This guarantees every write to a promoted struct
    // variable is a whole-struct `OpStore` visible to `SSARewrite` (so mutable
    // field-stored structs like `seismic_walk` are never touched).
    let is_annotation_or_name = |op: u32| {
        matches!(
            op,
            OP_NAME
                | OP_MEMBER_NAME
                | OP_DECORATE
                | OP_MEMBER_DECORATE
                | OP_DECORATE_ID
                | OP_DECORATE_STRING
                | OP_MEMBER_DECORATE_STRING
        )
    };
    let mut disqualified_ac = std::collections::HashSet::<u32>::new();
    let mut disqualified_vars = std::collections::HashSet::<u32>::new();
    let mut store_counts = HashMap::<u32, usize>::new();
    let mut has_load = std::collections::HashSet::<u32>::new();
    for i in &instructions {
        if is_annotation_or_name(i.opcode) {
            continue;
        }
        let w = words_of(i);
        // Whole-struct variable declaration itself is allowed.
        if i.opcode == OP_VARIABLE && w.len() >= 4 && w[3] == STORAGE_FUNCTION && func_struct_vars.contains_key(&w[2]) {
            continue;
        }
        // Whole-struct store `OpStore %var %val` (3 words, no memory operands).
        if i.opcode == 62 && w.len() == 3 && func_struct_vars.contains_key(&w[1]) {
            *store_counts.entry(w[1]).or_insert(0) += 1;
            // If `%val` is itself a tracked var/ac, fall through and disqualify it.
            if func_struct_vars.contains_key(&w[2]) {
                disqualified_vars.insert(w[2]);
            }
            if candidates.contains_key(&w[2]) {
                disqualified_ac.insert(w[2]);
            }
            continue;
        }
        // Whole-struct load `OpLoad %ty %id %var` (4 words).
        if i.opcode == OP_LOAD && w.len() == 4 && func_struct_vars.contains_key(&w[3]) {
            continue;
        }
        // Candidate access chain definition `OpAccessChain %ty %ac %var %c0..`.
        if (i.opcode == OP_ACCESS_CHAIN || i.opcode == OP_IN_BOUNDS_ACCESS_CHAIN)
            && w.len() >= 5
            && candidates.contains_key(&w[2])
        {
            continue;
        }
        // Plain load through a candidate access chain `OpLoad %ty %id %ac`.
        if i.opcode == OP_LOAD && w.len() == 4 && candidates.contains_key(&w[3]) {
            has_load.insert(w[3]);
            continue;
        }
        // Any other use of a candidate access chain or base struct variable disqualifies it.
        for &word in &w[1..] {
            if let Some(&(base_var, _, _)) = candidates.get(&word) {
                disqualified_ac.insert(word);
                disqualified_vars.insert(base_var);
            }
            if func_struct_vars.contains_key(&word) {
                disqualified_vars.insert(word);
            }
        }
    }
    candidates.retain(|id, (base_var, _, _)| {
        !disqualified_ac.contains(id)
            && !disqualified_vars.contains(base_var)
            && store_counts.get(base_var).copied() == Some(1)
            && has_load.contains(id)
    });
    if candidates.is_empty() {
        return Ok(module.to_vec());
    }

    let mut next_id = module[3];
    let mut out = Vec::with_capacity(module.len() + candidates.len() * 6);
    out.extend_from_slice(&module[..5]);
    for i in &instructions {
        let w = words_of(i);
        if is_annotation_or_name(i.opcode) && w.len() >= 2 && candidates.contains_key(&w[1]) {
            continue;
        }
        if (i.opcode == OP_ACCESS_CHAIN || i.opcode == OP_IN_BOUNDS_ACCESS_CHAIN)
            && w.len() >= 3
            && candidates.contains_key(&w[2])
        {
            continue;
        }
        if i.opcode == OP_LOAD && w.len() == 4 {
            if let Some((base_var, struct_ty, indices)) = candidates.get(&w[3]) {
                let whole_id = next_id;
                next_id += 1;
                // `%whole_id = OpLoad %struct_ty %base_var`
                out.push((4u32 << 16) | OP_LOAD);
                out.push(*struct_ty);
                out.push(whole_id);
                out.push(*base_var);
                // `%load_id = OpCompositeExtract %field_ty %whole_id c0 ...`
                let ext_words = (4 + indices.len()) as u32;
                out.push((ext_words << 16) | OP_COMPOSITE_EXTRACT);
                out.push(w[1]);
                out.push(w[2]);
                out.push(whole_id);
                out.extend_from_slice(indices);
                continue;
            }
        }
        out.extend_from_slice(w);
    }
    out[3] = next_id;
    Ok(out)
}

/// Convert an IEEE-754 binary16 bit pattern to an IEEE-754 binary32 bit pattern.
fn f16_bits_to_f32_bits(bits: u16) -> u32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal binary16 -> normal binary32.
            let mut m = frac;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 0x1f {
        // Inf or NaN.
        sign | (0xffu32 << 23) | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    }
}

/// Lower any 8- or 16-bit `OpConstant` / `OpConstantNull` / `OpConstantComposite`
/// whose scalar type is restricted (missing `OpCapability Int8` / `Int16` /
/// `Float16`) back into a legal 32-bit `OpConstant` plus a function-entry
/// `OpUConvert` / `OpSConvert` / `OpFConvert`.
///
/// Works around the upstream `spirv-tools` `SimplificationPass`
/// (`Passes::InsertExtractElim`) bug where `FoldScalarUConvert` /
/// `FoldScalarSConvert` fold `OpUConvert %uchar %uint_0` into
/// `OpConstant %uchar 0` without checking for `Int8`/`Int16` capabilities,
/// causing `spirv-val` to fail with `Cannot form constants of 8- or 16-bit types`.
fn demote_limited_use_narrow_constants(module: &[u32]) -> Result<Vec<u32>, seal::MalformedModule> {
    const OP_NAME: u32 = 5;
    const OP_MEMBER_NAME: u32 = 6;
    const OP_CAPABILITY: u32 = 17;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_CONSTANT: u32 = 43;
    const OP_CONSTANT_COMPOSITE: u32 = 44;
    const OP_CONSTANT_NULL: u32 = 46;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_END: u32 = 56;
    const OP_VARIABLE: u32 = 59;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_UCONVERT: u32 = 113;
    const OP_SCONVERT: u32 = 114;
    const OP_FCONVERT: u32 = 115;
    const OP_LABEL: u32 = 248;
    const OP_DECORATE_ID: u32 = 332;
    const OP_DECORATE_STRING: u32 = 5632;
    const OP_MEMBER_DECORATE_STRING: u32 = 5633;
    const CAP_FLOAT16: u32 = 9;
    const CAP_INT16: u32 = 22;
    const CAP_INT8: u32 = 39;
    const STORAGE_FUNCTION: u32 = 7;

    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    enum WideKind {
        U32,
        I32,
        F32,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    enum NarrowScalar {
        U8,
        I8,
        U16,
        I16,
        F16,
    }

    impl NarrowScalar {
        fn wide_kind(self) -> WideKind {
            match self {
                Self::U8 | Self::U16 => WideKind::U32,
                Self::I8 | Self::I16 => WideKind::I32,
                Self::F16 => WideKind::F32,
            }
        }
        fn convert_op(self) -> u32 {
            match self {
                Self::U8 | Self::U16 => OP_UCONVERT,
                Self::I8 | Self::I16 => OP_SCONVERT,
                Self::F16 => OP_FCONVERT,
            }
        }
        fn widen_word(self, word: u32) -> u32 {
            match self {
                Self::U8 => word & 0xff,
                Self::I8 => ((word as u8) as i8) as i32 as u32,
                Self::U16 => word & 0xffff,
                Self::I16 => ((word as u16) as i16) as i32 as u32,
                Self::F16 => f16_bits_to_f32_bits(word as u16),
            }
        }
    }

    #[derive(Clone)]
    enum NarrowConst {
        Scalar {
            narrow_ty: u32,
            kind: NarrowScalar,
            wide_word: u32,
        },
        VectorNull {
            narrow_ty: u32,
            kind: NarrowScalar,
            count: u32,
        },
        VectorComposite {
            narrow_ty: u32,
            kind: NarrowScalar,
            count: u32,
            wide_words: Vec<u32>,
        },
    }

    impl NarrowConst {
        fn narrow_ty(&self) -> u32 {
            match *self {
                Self::Scalar { narrow_ty, .. }
                | Self::VectorNull { narrow_ty, .. }
                | Self::VectorComposite { narrow_ty, .. } => narrow_ty,
            }
        }
        fn convert_op(&self) -> u32 {
            match *self {
                Self::Scalar { kind, .. }
                | Self::VectorNull { kind, .. }
                | Self::VectorComposite { kind, .. } => kind.convert_op(),
            }
        }
    }

    let instructions = seal::instructions(module)?;
    let words_of = |i: &seal::Instruction| &module[i.start..i.start + i.words];

    let mut has_i8 = false;
    let mut has_i16 = false;
    let mut has_f16 = false;
    for i in &instructions {
        if i.opcode == OP_CAPABILITY && i.words >= 2 {
            match module[i.start + 1] {
                CAP_INT8 => has_i8 = true,
                CAP_INT16 => has_i16 = true,
                CAP_FLOAT16 => has_f16 = true,
                _ => {}
            }
        }
    }
    if has_i8 && has_i16 && has_f16 {
        return Ok(module.to_vec());
    }

    let mut wide_scalar_tys = HashMap::<WideKind, u32>::new();
    let mut wide_vec_tys = HashMap::<(WideKind, u32), u32>::new();
    let mut narrow_scalars = HashMap::<u32, NarrowScalar>::new();
    let mut narrow_vectors = HashMap::<u32, (NarrowScalar, u32)>::new();
    let mut existing_wide_consts = HashMap::<(u32, u32), u32>::new();
    let mut illegal_consts = HashMap::<u32, NarrowConst>::new();
    let mut illegal_indices = std::collections::HashSet::<usize>::new();

    for (idx, i) in instructions.iter().enumerate() {
        let w = words_of(i);
        match i.opcode {
            OP_TYPE_INT if w.len() >= 4 => match (w[2], w[3]) {
                (32, 0) => {
                    wide_scalar_tys.entry(WideKind::U32).or_insert(w[1]);
                }
                (32, 1) => {
                    wide_scalar_tys.entry(WideKind::I32).or_insert(w[1]);
                }
                (8, 0) if !has_i8 => {
                    narrow_scalars.insert(w[1], NarrowScalar::U8);
                }
                (8, 1) if !has_i8 => {
                    narrow_scalars.insert(w[1], NarrowScalar::I8);
                }
                (16, 0) if !has_i16 => {
                    narrow_scalars.insert(w[1], NarrowScalar::U16);
                }
                (16, 1) if !has_i16 => {
                    narrow_scalars.insert(w[1], NarrowScalar::I16);
                }
                _ => {}
            },
            OP_TYPE_FLOAT if w.len() >= 3 => match w[2] {
                32 => {
                    wide_scalar_tys.entry(WideKind::F32).or_insert(w[1]);
                }
                16 if !has_f16 => {
                    narrow_scalars.insert(w[1], NarrowScalar::F16);
                }
                _ => {}
            },
            OP_TYPE_VECTOR if w.len() >= 4 => {
                if let Some(&kind) = narrow_scalars.get(&w[2]) {
                    narrow_vectors.insert(w[1], (kind, w[3]));
                } else {
                    for (&wk, &tid) in &wide_scalar_tys {
                        if tid == w[2] {
                            wide_vec_tys.entry((wk, w[3])).or_insert(w[1]);
                        }
                    }
                }
            }
            OP_CONSTANT if w.len() == 4 => {
                if let Some(&kind) = narrow_scalars.get(&w[1]) {
                    illegal_consts.insert(
                        w[2],
                        NarrowConst::Scalar {
                            narrow_ty: w[1],
                            kind,
                            wide_word: kind.widen_word(w[3]),
                        },
                    );
                    illegal_indices.insert(idx);
                } else if wide_scalar_tys.values().any(|&tid| tid == w[1]) {
                    existing_wide_consts.entry((w[1], w[3])).or_insert(w[2]);
                }
            }
            OP_CONSTANT_NULL if w.len() >= 3 => {
                if let Some(&kind) = narrow_scalars.get(&w[1]) {
                    illegal_consts.insert(
                        w[2],
                        NarrowConst::Scalar {
                            narrow_ty: w[1],
                            kind,
                            wide_word: 0,
                        },
                    );
                    illegal_indices.insert(idx);
                } else if let Some(&(kind, count)) = narrow_vectors.get(&w[1]) {
                    illegal_consts.insert(
                        w[2],
                        NarrowConst::VectorNull {
                            narrow_ty: w[1],
                            kind,
                            count,
                        },
                    );
                    illegal_indices.insert(idx);
                }
            }
            OP_CONSTANT_COMPOSITE if w.len() >= 4 => {
                if let Some(&(kind, count)) = narrow_vectors.get(&w[1]) {
                    let mut wide_words = Vec::with_capacity(w.len() - 3);
                    let mut all_scalar = true;
                    for &cid in &w[3..] {
                        if let Some(NarrowConst::Scalar { wide_word, .. }) = illegal_consts.get(&cid) {
                            wide_words.push(*wide_word);
                        } else {
                            all_scalar = false;
                            break;
                        }
                    }
                    if all_scalar && wide_words.len() == count as usize {
                        illegal_consts.insert(
                            w[2],
                            NarrowConst::VectorComposite {
                                narrow_ty: w[1],
                                kind,
                                count,
                                wide_words,
                            },
                        );
                        illegal_indices.insert(idx);
                    }
                }
            }
            _ => {}
        }
    }

    if illegal_consts.is_empty() {
        return Ok(module.to_vec());
    }

    fn visit_value_operands(opcode: u32, w: &[u32], mut f: impl FnMut(usize, u32)) {
        const OP_LINE: u32 = 8;
        const OP_EXT_INST: u32 = 12;
        const OP_VARIABLE: u32 = 59;
        const OP_LOAD: u32 = 61;
        const OP_STORE: u32 = 62;
        const OP_COPY_MEMORY: u32 = 63;
        const OP_COPY_MEMORY_SIZED: u32 = 64;
        const OP_VECTOR_SHUFFLE: u32 = 79;
        const OP_COMPOSITE_EXTRACT: u32 = 81;
        const OP_COMPOSITE_INSERT: u32 = 82;
        const OP_IMAGE_WRITE: u32 = 99;
        const OP_ATOMIC_STORE: u32 = 228;
        const OP_PHI: u32 = 245;
        const OP_LOOP_MERGE: u32 = 246;
        const OP_SELECTION_MERGE: u32 = 247;
        const OP_LABEL: u32 = 248;
        const OP_BRANCH: u32 = 249;
        const OP_BRANCH_CONDITIONAL: u32 = 250;
        const OP_SWITCH: u32 = 251;
        const OP_RETURN: u32 = 253;
        const OP_RETURN_VALUE: u32 = 254;
        const OP_UNREACHABLE: u32 = 255;
        const OP_LIFETIME_START: u32 = 256;
        const OP_LIFETIME_STOP: u32 = 257;
        const OP_NO_LINE: u32 = 317;
        const OP_ATOMIC_FLAG_CLEAR: u32 = 320;
        const OP_COOP_MAT_LOAD_KHR: u32 = 4457;
        const OP_COOP_MAT_STORE_KHR: u32 = 4458;
        const OP_COOP_MAT_MUL_ADD_KHR: u32 = 4459;
        match opcode {
            OP_LINE | OP_NO_LINE | OP_VARIABLE | OP_LOOP_MERGE | OP_SELECTION_MERGE | OP_LABEL
            | OP_BRANCH | OP_RETURN | OP_UNREACHABLE => {}
            OP_EXT_INST => {
                for (k, &word) in w.iter().enumerate().skip(5) {
                    f(k, word);
                }
            }
            OP_LOAD | OP_COMPOSITE_EXTRACT => {
                if w.len() > 3 {
                    f(3, w[3]);
                }
            }
            OP_STORE | OP_COPY_MEMORY => {
                if w.len() > 1 {
                    f(1, w[1]);
                }
                if w.len() > 2 {
                    f(2, w[2]);
                }
            }
            OP_COPY_MEMORY_SIZED | OP_IMAGE_WRITE => {
                for (k, &word) in w.iter().enumerate().take(4).skip(1) {
                    f(k, word);
                }
            }
            OP_VECTOR_SHUFFLE | OP_COMPOSITE_INSERT => {
                if w.len() > 3 {
                    f(3, w[3]);
                }
                if w.len() > 4 {
                    f(4, w[4]);
                }
            }
            OP_ATOMIC_STORE => {
                if w.len() > 1 {
                    f(1, w[1]);
                }
                if w.len() > 4 {
                    f(4, w[4]);
                }
            }
            OP_ATOMIC_FLAG_CLEAR | OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_RETURN_VALUE
            | OP_LIFETIME_START | OP_LIFETIME_STOP => {
                if w.len() > 1 {
                    f(1, w[1]);
                }
            }
            OP_PHI => {
                let mut k = 3;
                while k < w.len() {
                    f(k, w[k]);
                    k += 2;
                }
            }
            350..=361 => {
                for (k, &word) in w.iter().enumerate().skip(5) {
                    f(k, word);
                }
            }
            OP_COOP_MAT_LOAD_KHR | OP_COOP_MAT_MUL_ADD_KHR => {
                for (k, &word) in w.iter().enumerate().take(6).skip(3) {
                    f(k, word);
                }
            }
            OP_COOP_MAT_STORE_KHR => {
                for (k, &word) in w.iter().enumerate().take(5).skip(1) {
                    f(k, word);
                }
            }
            _ => {
                for (k, &word) in w.iter().enumerate().skip(3) {
                    f(k, word);
                }
            }
        }
    }

    // Identify each function's entry-block insertion point (right after the
    // entry `OpLabel` and all leading `Function`-scope `OpVariable`s) and the
    // illegal narrow constants referenced inside that function.
    let mut fn_of = vec![None::<usize>; instructions.len()];
    let mut fn_insert_before = Vec::<usize>::new();
    let mut fn_uses = Vec::<Vec<u32>>::new();
    let mut cur_fn: Option<usize> = None;
    let mut in_entry_vars = false;
    for (idx, i) in instructions.iter().enumerate() {
        let w = words_of(i);
        if i.opcode == OP_FUNCTION {
            let f_idx = fn_insert_before.len();
            fn_insert_before.push(usize::MAX);
            fn_uses.push(Vec::new());
            cur_fn = Some(f_idx);
            in_entry_vars = false;
            continue;
        }
        if i.opcode == OP_FUNCTION_END {
            cur_fn = None;
            in_entry_vars = false;
            continue;
        }
        let Some(f_idx) = cur_fn else {
            continue;
        };
        fn_of[idx] = Some(f_idx);
        if i.opcode == OP_LABEL && fn_insert_before[f_idx] == usize::MAX {
            in_entry_vars = true;
            continue;
        }
        if in_entry_vars {
            if i.opcode == OP_VARIABLE && w.len() >= 4 && w[3] == STORAGE_FUNCTION {
                continue;
            }
            fn_insert_before[f_idx] = idx;
            in_entry_vars = false;
        }
        visit_value_operands(i.opcode, w, |_, word| {
            if illegal_consts.contains_key(&word) && !fn_uses[f_idx].contains(&word) {
                fn_uses[f_idx].push(word);
            }
        });
    }

    // Synthesize any needed 32-bit types and constants before the first function,
    // and allocate per-function conversion result IDs.
    let mut next_id = module[3];
    let mut new_globals = Vec::<Vec<u32>>::new();

    // Materialize the 32-bit constant ID for each actually-used illegal narrow constant.
    let mut wide_const_for_narrow = HashMap::<u32, u32>::new();
    let mut fn_conversions = vec![HashMap::<u32, u32>::new(); fn_uses.len()];
    let mut fn_conv_insns = vec![Vec::<[u32; 4]>::new(); fn_uses.len()];

    // Pre-ensure any wide scalar/vector types needed by used narrow constants so
    // types always precede constants in `new_globals`.
    for uses in &fn_uses {
        for &cid in uses {
            let (wk, vec_count) = match &illegal_consts[&cid] {
                NarrowConst::Scalar { kind, .. } => (kind.wide_kind(), None),
                NarrowConst::VectorNull { kind, count, .. }
                | NarrowConst::VectorComposite { kind, count, .. } => (kind.wide_kind(), Some(*count)),
            };
            let elem_ty = *wide_scalar_tys.entry(wk).or_insert_with(|| {
                let tid = next_id;
                next_id += 1;
                match wk {
                    WideKind::U32 => new_globals.push(vec![(4u32 << 16) | OP_TYPE_INT, tid, 32, 0]),
                    WideKind::I32 => new_globals.push(vec![(4u32 << 16) | OP_TYPE_INT, tid, 32, 1]),
                    WideKind::F32 => new_globals.push(vec![(3u32 << 16) | OP_TYPE_FLOAT, tid, 32]),
                }
                tid
            });
            if let Some(count) = vec_count {
                wide_vec_tys.entry((wk, count)).or_insert_with(|| {
                    let vty = next_id;
                    next_id += 1;
                    new_globals.push(vec![(4u32 << 16) | OP_TYPE_VECTOR, vty, elem_ty, count]);
                    vty
                });
            }
        }
    }

    for (f_idx, uses) in fn_uses.iter().enumerate() {
        for &cid in uses {
            let wide_cid = if let Some(&existing) = wide_const_for_narrow.get(&cid) {
                existing
            } else {
                let nc = &illegal_consts[&cid];
                let wcid = match nc {
                    NarrowConst::Scalar { kind, wide_word, .. } => {
                        let tid = wide_scalar_tys[&kind.wide_kind()];
                        if let Some(&c) = existing_wide_consts.get(&(tid, *wide_word)) {
                            c
                        } else {
                            let c = next_id;
                            next_id += 1;
                            existing_wide_consts.insert((tid, *wide_word), c);
                            new_globals.push(vec![(4u32 << 16) | OP_CONSTANT, tid, c, *wide_word]);
                            c
                        }
                    }
                    NarrowConst::VectorNull { kind, count, .. } => {
                        let vty = wide_vec_tys[&(kind.wide_kind(), *count)];
                        let c = next_id;
                        next_id += 1;
                        new_globals.push(vec![(3u32 << 16) | OP_CONSTANT_NULL, vty, c]);
                        c
                    }
                    NarrowConst::VectorComposite { kind, count, wide_words, .. } => {
                        let elem_ty = wide_scalar_tys[&kind.wide_kind()];
                        let vty = wide_vec_tys[&(kind.wide_kind(), *count)];
                        let mut elem_cids = Vec::with_capacity(wide_words.len());
                        for &w in wide_words {
                            let ec = if let Some(&c) = existing_wide_consts.get(&(elem_ty, w)) {
                                c
                            } else {
                                let c = next_id;
                                next_id += 1;
                                existing_wide_consts.insert((elem_ty, w), c);
                                new_globals.push(vec![(4u32 << 16) | OP_CONSTANT, elem_ty, c, w]);
                                c
                            };
                            elem_cids.push(ec);
                        }
                        let c = next_id;
                        next_id += 1;
                        let mut insn = Vec::with_capacity(3 + elem_cids.len());
                        insn.push((((3 + elem_cids.len()) as u32) << 16) | OP_CONSTANT_COMPOSITE);
                        insn.push(vty);
                        insn.push(c);
                        insn.extend_from_slice(&elem_cids);
                        new_globals.push(insn);
                        c
                    }
                };
                wide_const_for_narrow.insert(cid, wcid);
                wcid
            };
            let nc = &illegal_consts[&cid];
            let conv_id = next_id;
            next_id += 1;
            fn_conversions[f_idx].insert(cid, conv_id);
            fn_conv_insns[f_idx].push([(4u32 << 16) | nc.convert_op(), nc.narrow_ty(), conv_id, wide_cid]);
        }
    }

    let is_annotation_or_name = |op: u32| {
        matches!(
            op,
            OP_NAME
                | OP_MEMBER_NAME
                | OP_DECORATE
                | OP_MEMBER_DECORATE
                | OP_DECORATE_ID
                | OP_DECORATE_STRING
                | OP_MEMBER_DECORATE_STRING
        )
    };

    let mut inserted_globals = false;
    let mut out = Vec::with_capacity(module.len() + new_globals.len() * 4 + 16);
    out.extend_from_slice(&module[..5]);
    for (idx, i) in instructions.iter().enumerate() {
        if illegal_indices.contains(&idx) {
            continue;
        }
        let w = words_of(i);
        if is_annotation_or_name(i.opcode) && w.len() >= 2 && illegal_consts.contains_key(&w[1]) {
            continue;
        }
        if i.opcode == OP_FUNCTION && !inserted_globals {
            for insn in &new_globals {
                out.extend_from_slice(insn);
            }
            inserted_globals = true;
        }
        if let Some(f_idx) = fn_of[idx] {
            if fn_insert_before[f_idx] == idx {
                for conv in &fn_conv_insns[f_idx] {
                    out.extend_from_slice(conv);
                }
            }
            if !fn_conversions[f_idx].is_empty() {
                let start = out.len();
                out.extend_from_slice(w);
                let dst = &mut out[start..start + w.len()];
                let conv_map = &fn_conversions[f_idx];
                visit_value_operands(i.opcode, w, |pos, word| {
                    if let Some(&rep) = conv_map.get(&word) {
                        dst[pos] = rep;
                    }
                });
                continue;
            }
        }
        out.extend_from_slice(w);
    }
    out[3] = next_id;
    Ok(out)
}

/// Fold pure integer/boolean constant expressions and substitute known
/// `OpConstantTrue` / `OpConstantFalse` into `OpBranchConditional` conditions
/// so `DeadBranchElim` can prune unreachable format/feature branches after
/// `InlineExhaustive` + `SSARewrite` without touching any floating-point
/// instruction or triggering `spirv-opt`'s `CCPPass` unsettled-value assert on
/// struct extracts (Issue #724).
fn fold_constant_int_bool_branches(module: &[u32]) -> Result<Vec<u32>, seal::MalformedModule> {
    const OP_TYPE_BOOL: u32 = 20;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_MATRIX: u32 = 24;
    const OP_TYPE_ARRAY: u32 = 28;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_CONSTANT_TRUE: u32 = 41;
    const OP_CONSTANT_FALSE: u32 = 42;
    const OP_CONSTANT: u32 = 43;
    const OP_CONSTANT_NULL: u32 = 46;
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_COPY_OBJECT: u32 = 83;
    const OP_UCONVERT: u32 = 113;
    const OP_SCONVERT: u32 = 114;
    const OP_BITCAST: u32 = 124;
    const OP_IADD: u32 = 128;
    const OP_ISUB: u32 = 130;
    const OP_IMUL: u32 = 132;
    const OP_LOGICAL_EQUAL: u32 = 164;
    const OP_LOGICAL_NOT_EQUAL: u32 = 165;
    const OP_LOGICAL_OR: u32 = 166;
    const OP_LOGICAL_AND: u32 = 167;
    const OP_LOGICAL_NOT: u32 = 168;
    const OP_SELECT: u32 = 169;
    const OP_IEQUAL: u32 = 170;
    const OP_INOT_EQUAL: u32 = 171;
    const OP_UGT: u32 = 172;
    const OP_SGT: u32 = 173;
    const OP_UGE: u32 = 174;
    const OP_SGE: u32 = 175;
    const OP_ULT: u32 = 176;
    const OP_SLT: u32 = 177;
    const OP_ULE: u32 = 178;
    const OP_SLE: u32 = 179;
    const OP_BITWISE_OR: u32 = 197;
    const OP_BITWISE_XOR: u32 = 198;
    const OP_BITWISE_AND: u32 = 199;
    const OP_BRANCH_CONDITIONAL: u32 = 250;

    let instructions = seal::instructions(module)?;
    let words_of = |i: &seal::Instruction| &module[i.start..i.start + i.words];

    let mut bool_ty: Option<u32> = None;
    let mut true_id: Option<u32> = None;
    let mut false_id: Option<u32> = None;
    // `int_types[ty] = width` (32 or 64)
    let mut int_types = HashMap::<u32, u32>::new();
    let mut direct_composite_types = std::collections::HashSet::<u32>::new();
    let mut vector_component_counts = HashMap::<u32, usize>::new();
    // `(bits, width)` where `bits` is masked to `width` bits
    let mut const_int = HashMap::<u32, (u64, u32)>::new();
    let mut const_bool = HashMap::<u32, bool>::new();
    let mut composites = HashMap::<u32, Vec<u32>>::new();

    for i in &instructions {
        let w = words_of(i);
        match i.opcode {
            OP_TYPE_BOOL if w.len() >= 2 => bool_ty = Some(w[1]),
            OP_TYPE_INT if w.len() >= 4 && (w[2] == 32 || w[2] == 64) => {
                int_types.insert(w[1], w[2]);
            }
            OP_TYPE_VECTOR if w.len() >= 4 => {
                vector_component_counts.insert(w[1], w[3] as usize);
            }
            OP_TYPE_MATRIX | OP_TYPE_ARRAY | OP_TYPE_STRUCT if w.len() >= 2 => {
                direct_composite_types.insert(w[1]);
            }
            OP_CONSTANT_TRUE if w.len() >= 3 => {
                true_id = Some(w[2]);
                const_bool.insert(w[2], true);
            }
            OP_CONSTANT_FALSE if w.len() >= 3 => {
                false_id = Some(w[2]);
                const_bool.insert(w[2], false);
            }
            OP_CONSTANT if w.len() >= 4 => {
                if let Some(&width) = int_types.get(&w[1]) {
                    let val = if width == 64 && w.len() >= 5 {
                        u64::from(w[3]) | (u64::from(w[4]) << 32)
                    } else {
                        u64::from(w[3])
                    };
                    const_int.insert(w[2], (val, width));
                }
            }
            OP_CONSTANT_NULL if w.len() >= 3 => {
                if Some(w[1]) == bool_ty {
                    const_bool.insert(w[2], false);
                } else if let Some(&width) = int_types.get(&w[1]) {
                    const_int.insert(w[2], (0, width));
                }
            }
            _ => {}
        }
    }

    let as_signed = |val: u64, width: u32| -> i64 {
        if width == 32 {
            (val as u32 as i32) as i64
        } else {
            val as i64
        }
    };
    let mask_width = |val: u64, width: u32| -> u64 {
        if width == 32 {
            val & 0xffff_ffff
        } else {
            val
        }
    };

    // Propagate through pure SSA ops (up to 4 iterations for nested extracts/selects).
    for _ in 0..4 {
        let mut changed = false;
        for i in &instructions {
            let w = words_of(i);
            match i.opcode {
                OP_COMPOSITE_CONSTRUCT if w.len() >= 4 => {
                    // Only track 1:1 composite constructors: structs, arrays,
                    // matrices, or vectors whose constituent count equals the
                    // vector's component count (never sub-vector constructors
                    // like `ivec4(v2, 0, 1)` where operand index != lane index).
                    let is_direct_composite = direct_composite_types.contains(&w[1])
                        || vector_component_counts.get(&w[1]).copied() == Some(w.len() - 3);
                    if is_direct_composite && !composites.contains_key(&w[2]) {
                        composites.insert(w[2], w[3..].to_vec());
                        changed = true;
                    }
                }
                OP_COPY_OBJECT if w.len() >= 4 => {
                    if let Some(&v) = const_int.get(&w[3]) {
                        if const_int.insert(w[2], v).is_none() {
                            changed = true;
                        }
                    } else if let Some(&b) = const_bool.get(&w[3]) {
                        if const_bool.insert(w[2], b).is_none() {
                            changed = true;
                        }
                    } else if let Some(elems) = composites.get(&w[3]).cloned() {
                        if composites.insert(w[2], elems).is_none() {
                            changed = true;
                        }
                    }
                }
                OP_COMPOSITE_EXTRACT if w.len() >= 5 => {
                    let mut cur = w[3];
                    let mut ok = true;
                    for &idx in &w[4..] {
                        if let Some(elems) = composites.get(&cur) {
                            if let Some(&next) = elems.get(idx as usize) {
                                cur = next;
                            } else {
                                ok = false;
                                break;
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        if let Some(&v) = const_int.get(&cur) {
                            if const_int.insert(w[2], v).is_none() {
                                changed = true;
                            }
                        } else if let Some(&b) = const_bool.get(&cur) {
                            if const_bool.insert(w[2], b).is_none() {
                                changed = true;
                            }
                        } else if let Some(elems) = composites.get(&cur).cloned() {
                            if composites.insert(w[2], elems).is_none() {
                                changed = true;
                            }
                        }
                    }
                }
                OP_UCONVERT | OP_BITCAST if w.len() >= 4 => {
                    if let (Some(&dst_w), Some(&(val, _))) = (int_types.get(&w[1]), const_int.get(&w[3])) {
                        if const_int.insert(w[2], (mask_width(val, dst_w), dst_w)).is_none() {
                            changed = true;
                        }
                    }
                }
                OP_SCONVERT if w.len() >= 4 => {
                    if let (Some(&dst_w), Some(&(val, src_w))) = (int_types.get(&w[1]), const_int.get(&w[3])) {
                        let s = as_signed(val, src_w) as u64;
                        if const_int.insert(w[2], (mask_width(s, dst_w), dst_w)).is_none() {
                            changed = true;
                        }
                    }
                }
                OP_IADD | OP_ISUB | OP_IMUL | OP_BITWISE_OR | OP_BITWISE_XOR | OP_BITWISE_AND
                    if w.len() >= 5 =>
                {
                    if let (Some(&(a, wa)), Some(&(b, _))) = (const_int.get(&w[3]), const_int.get(&w[4])) {
                        let res = match i.opcode {
                            OP_IADD => a.wrapping_add(b),
                            OP_ISUB => a.wrapping_sub(b),
                            OP_IMUL => a.wrapping_mul(b),
                            OP_BITWISE_OR => a | b,
                            OP_BITWISE_XOR => a ^ b,
                            OP_BITWISE_AND => a & b,
                            _ => unreachable!(),
                        };
                        if const_int.insert(w[2], (mask_width(res, wa), wa)).is_none() {
                            changed = true;
                        }
                    }
                }
                OP_IEQUAL | OP_INOT_EQUAL | OP_UGT | OP_SGT | OP_UGE | OP_SGE | OP_ULT | OP_SLT
                | OP_ULE | OP_SLE
                    if w.len() >= 5 =>
                {
                    if let (Some(&(a, wa)), Some(&(b, wb))) = (const_int.get(&w[3]), const_int.get(&w[4])) {
                        if wa == wb {
                            let res = match i.opcode {
                                OP_IEQUAL => a == b,
                                OP_INOT_EQUAL => a != b,
                                OP_UGT => a > b,
                                OP_SGT => as_signed(a, wa) > as_signed(b, wb),
                                OP_UGE => a >= b,
                                OP_SGE => as_signed(a, wa) >= as_signed(b, wb),
                                OP_ULT => a < b,
                                OP_SLT => as_signed(a, wa) < as_signed(b, wb),
                                OP_ULE => a <= b,
                                OP_SLE => as_signed(a, wa) <= as_signed(b, wb),
                                _ => unreachable!(),
                            };
                            if const_bool.insert(w[2], res).is_none() {
                                changed = true;
                            }
                        }
                    }
                }
                OP_LOGICAL_NOT if w.len() >= 4 => {
                    if let Some(&b) = const_bool.get(&w[3]) {
                        if const_bool.insert(w[2], !b).is_none() {
                            changed = true;
                        }
                    }
                }
                OP_LOGICAL_EQUAL | OP_LOGICAL_NOT_EQUAL if w.len() >= 5 => {
                    if let (Some(&a), Some(&b)) = (const_bool.get(&w[3]), const_bool.get(&w[4])) {
                        let res = if i.opcode == OP_LOGICAL_EQUAL { a == b } else { a != b };
                        if const_bool.insert(w[2], res).is_none() {
                            changed = true;
                        }
                    }
                }
                OP_LOGICAL_AND if w.len() >= 5 => {
                    let res = match (const_bool.get(&w[3]), const_bool.get(&w[4])) {
                        (Some(&false), _) | (_, Some(&false)) => Some(false),
                        (Some(&true), Some(&true)) => Some(true),
                        _ => None,
                    };
                    if let Some(res) = res {
                        if const_bool.insert(w[2], res).is_none() {
                            changed = true;
                        }
                    }
                }
                OP_LOGICAL_OR if w.len() >= 5 => {
                    let res = match (const_bool.get(&w[3]), const_bool.get(&w[4])) {
                        (Some(&true), _) | (_, Some(&true)) => Some(true),
                        (Some(&false), Some(&false)) => Some(false),
                        _ => None,
                    };
                    if let Some(res) = res {
                        if const_bool.insert(w[2], res).is_none() {
                            changed = true;
                        }
                    }
                }
                OP_SELECT if w.len() >= 6 => {
                    if let Some(&cond) = const_bool.get(&w[3]) {
                        let chosen = if cond { w[4] } else { w[5] };
                        if let Some(&v) = const_int.get(&chosen) {
                            if const_int.insert(w[2], v).is_none() {
                                changed = true;
                            }
                        } else if let Some(&b) = const_bool.get(&chosen) {
                            if const_bool.insert(w[2], b).is_none() {
                                changed = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }

    let mut need_true = false;
    let mut need_false = false;
    let mut folded_any = false;
    for i in &instructions {
        if i.opcode == OP_BRANCH_CONDITIONAL && i.words >= 4 {
            let cond = module[i.start + 1];
            if let Some(&val) = const_bool.get(&cond) {
                if val {
                    if true_id.is_none() && bool_ty.is_some() {
                        need_true = true;
                        folded_any = true;
                    } else if true_id.is_some_and(|rep| rep != cond) {
                        folded_any = true;
                    }
                } else if false_id.is_none() && bool_ty.is_some() {
                    need_false = true;
                    folded_any = true;
                } else if false_id.is_some_and(|rep| rep != cond) {
                    folded_any = true;
                }
            }
        }
    }
    if !folded_any {
        return Ok(module.to_vec());
    }

    let mut next_id = module[3];
    if need_true {
        true_id = Some(next_id);
        next_id += 1;
    }
    if need_false {
        false_id = Some(next_id);
        next_id += 1;
    }

    let mut out = Vec::with_capacity(module.len() + 6);
    out.extend_from_slice(&module[..5]);
    for i in &instructions {
        let w = words_of(i);
        if i.opcode == OP_BRANCH_CONDITIONAL && w.len() >= 4 {
            let cond = w[1];
            let rep = const_bool.get(&cond).and_then(|&val| if val { true_id } else { false_id });
            if let Some(rep) = rep {
                out.push(w[0]);
                out.push(rep);
                out.extend_from_slice(&w[2..]);
                continue;
            }
        }
        out.extend_from_slice(w);
        if i.opcode == OP_TYPE_BOOL && w.len() >= 2 && Some(w[1]) == bool_ty {
            if need_true {
                out.push((3u32 << 16) | OP_CONSTANT_TRUE);
                out.push(w[1]);
                out.push(true_id.unwrap());
            }
            if need_false {
                out.push((3u32 << 16) | OP_CONSTANT_FALSE);
                out.push(w[1]);
                out.push(false_id.unwrap());
            }
        }
    }
    out[3] = next_id;
    Ok(out)
}

/// Remove write-only `Function`-scope `OpVariable`s, their dead `OpStore`s and
/// `OpAccessChain`s, and zero-use pure SSA instructions left behind after
/// `InlineExhaustive` + `SSARewrite` (Issue #724).
///
/// Unlike `spirv-opt`'s `AggressiveDCEPass`, this pass works on modules using
/// `SPV_KHR_maximal_reconvergence` and `SPV_KHR_workgroup_memory_explicit_layout`
/// while strictly leaving `Workgroup`, `Private`, `PhysicalStorageBuffer`,
/// barriers, atomics, and subgroup operations untouched.
fn eliminate_dead_function_locals(module: &[u32]) -> Result<Vec<u32>, seal::MalformedModule> {
    const OP_UNDEF: u32 = 1;
    const OP_NAME: u32 = 5;
    const OP_MEMBER_NAME: u32 = 6;
    const OP_EXT_INST_IMPORT: u32 = 11;
    const OP_EXT_INST: u32 = 12;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_END: u32 = 56;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_STORE: u32 = 62;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_COPY_OBJECT: u32 = 83;
    const OP_DECORATE_ID: u32 = 332;
    const OP_DECORATE_STRING: u32 = 5632;
    const OP_MEMBER_DECORATE_STRING: u32 = 5633;
    const OP_FMA_KHR: u32 = 4427;
    const GLSL_STD_450_MODF: u32 = 35;
    const GLSL_STD_450_FREXP: u32 = 51;
    const STORAGE_FUNCTION: u32 = 7;

    let instructions = seal::instructions(module)?;
    let words_of = |i: &seal::Instruction| &module[i.start..i.start + i.words];

    // Identify `GLSL.std.450` ext-inst import ID (all ops are pure except
    // `Modf` and `Frexp`, which write through a pointer operand).
    let mut glsl_std_450 = std::collections::HashSet::<u32>::new();
    for i in &instructions {
        if i.opcode == OP_EXT_INST_IMPORT {
            let w = words_of(i);
            if w.len() >= 3 {
                let bytes: Vec<u8> = w[2..]
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .take_while(|&b| b != 0)
                    .collect();
                if bytes == b"GLSL.std.450" {
                    glsl_std_450.insert(w[1]);
                }
            }
        }
    }

    let is_annotation_or_name = |op: u32| {
        matches!(
            op,
            OP_NAME
                | OP_MEMBER_NAME
                | OP_DECORATE
                | OP_MEMBER_DECORATE
                | OP_DECORATE_ID
                | OP_DECORATE_STRING
                | OP_MEMBER_DECORATE_STRING
        )
    };

    // Strict allowlist of pure side-effect-free SPIR-V opcodes inside a function.
    let is_pure_ssa = |op: u32, w: &[u32], func_ptrs: &std::collections::HashSet<u32>| -> bool {
        match op {
            // Pure GLSL.std.450 math intrinsics (Fma, Exp, Sqrt, Pack/Unpack, etc.),
            // excluding `Modf` (35) and `Frexp` (51) which store through a pointer.
            OP_EXT_INST => {
                w.len() >= 5
                    && glsl_std_450.contains(&w[3])
                    && !matches!(w[4], GLSL_STD_450_MODF | GLSL_STD_450_FREXP)
            }
            // Loads from Function-scope variables/access-chains only (never Workgroup/PSB)
            OP_LOAD => w.len() == 4 && func_ptrs.contains(&w[3]),
            // OpUndef, access chains / copies / composite / vector / conversion /
            // arithmetic / bitwise / logic / cmp / phi / OpFmaKHR.
            OP_UNDEF | 65 | 66 | 77..=83 | 109..=199 | 245 | OP_FMA_KHR => true,
            _ => false,
        }
    };

    // Collect indices of instructions inside function bodies.
    let mut in_func = vec![false; instructions.len()];
    let mut inside = false;
    for (idx, i) in instructions.iter().enumerate() {
        if i.opcode == OP_FUNCTION {
            inside = true;
            continue;
        }
        if i.opcode == OP_FUNCTION_END {
            inside = false;
            continue;
        }
        if inside {
            in_func[idx] = true;
        }
    }

    let mut dead = vec![false; instructions.len()];
    let mut dead_ids = std::collections::HashSet::<u32>::new();

    // Fixed-point loop: alternate write-only Function-var elimination and pure
    // zero-use SSA DCE. Usually converges in 3-6 iterations.
    loop {
        let mut changed = false;

        // 1. Track all live Function-scope variables and derived pointers.
        let mut ptr_root = HashMap::<u32, u32>::new();
        let mut func_vars = std::collections::HashSet::<u32>::new();
        for (idx, i) in instructions.iter().enumerate() {
            if dead[idx] || !in_func[idx] {
                continue;
            }
            let w = words_of(i);
            if i.opcode == OP_VARIABLE && w.len() >= 4 && w[3] == STORAGE_FUNCTION {
                func_vars.insert(w[2]);
                ptr_root.insert(w[2], w[2]);
            }
        }
        loop {
            let mut grew = false;
            for (idx, i) in instructions.iter().enumerate() {
                if dead[idx] || !in_func[idx] {
                    continue;
                }
                let w = words_of(i);
                if matches!(i.opcode, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_COPY_OBJECT)
                    && w.len() >= 4
                {
                    if let Some(&root) = ptr_root.get(&w[3]) {
                        if ptr_root.insert(w[2], root).is_none() {
                            grew = true;
                        }
                    }
                }
            }
            if !grew {
                break;
            }
        }

        // Mark any Function variable whose address (or derived pointer) is read
        // or escapes (anything other than OpStore's target operand or deriving
        // another pointer).
        let mut read_roots = std::collections::HashSet::<u32>::new();
        for (idx, i) in instructions.iter().enumerate() {
            if dead[idx]
                || is_annotation_or_name(i.opcode)
                || matches!(i.opcode, 2..=11 | 14..=17 | 43 | 46 | 50 | 317 | 330 | 331)
            {
                continue;
            }
            let w = words_of(i);
            match i.opcode {
                OP_VARIABLE if w.len() >= 4 && w[3] == STORAGE_FUNCTION => {
                    if w.len() >= 5 {
                        if let Some(&root) = ptr_root.get(&w[4]) {
                            read_roots.insert(root);
                        }
                    }
                }
                OP_STORE if w.len() >= 3 => {
                    // Operand 1 (`w[1]`) is the target pointer; operand 2 (`w[2]`)
                    // is the value being stored (a pointer value would escape).
                    if let Some(&root) = ptr_root.get(&w[2]) {
                        read_roots.insert(root);
                    }
                }
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_COPY_OBJECT if w.len() >= 4 => {
                    // Base pointer (`w[3]`) is tracked in `ptr_root`; any other
                    // operand referencing a pointer marks it read.
                    for &word in &w[4..] {
                        if let Some(&root) = ptr_root.get(&word) {
                            read_roots.insert(root);
                        }
                    }
                }
                _ => {
                    // Conservative scan of operands (skip result type/id where present;
                    // no-result-ID instructions start operands at w[1], OpExtInst at w[5]).
                    let op_start = match i.opcode {
                        62..=64 | 99 | 224 | 225 | 228 | 246 | 247 | 249..=255 | 320 | 4458 => 1,
                        OP_EXT_INST => 5,
                        _ if w.len() >= 3 => 3,
                        _ => 1,
                    };
                    for &word in &w[op_start.min(w.len())..] {
                        if let Some(&root) = ptr_root.get(&word) {
                            read_roots.insert(root);
                        }
                    }
                }
            }
        }

        // Kill unread Function variables, their derived pointers, and stores to them.
        if func_vars.len() > read_roots.len() {
            for (idx, i) in instructions.iter().enumerate() {
                if dead[idx] || !in_func[idx] {
                    continue;
                }
                let w = words_of(i);
                let kill = match i.opcode {
                    OP_VARIABLE if w.len() >= 4 && w[3] == STORAGE_FUNCTION => {
                        !read_roots.contains(&w[2])
                    }
                    OP_STORE if w.len() >= 3 => {
                        ptr_root.get(&w[1]).is_some_and(|root| !read_roots.contains(root))
                    }
                    OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_COPY_OBJECT if w.len() >= 4 => {
                        ptr_root.get(&w[2]).is_some_and(|root| !read_roots.contains(root))
                    }
                    _ => false,
                };
                if kill {
                    dead[idx] = true;
                    if i.opcode != OP_STORE && w.len() >= 3 {
                        dead_ids.insert(w[2]);
                    }
                    changed = true;
                }
            }
        }

        // 2. Pure zero-use SSA DCE inside functions.
        let func_ptrs: std::collections::HashSet<u32> = ptr_root.keys().copied().collect();
        let mut pure_defs = HashMap::<u32, usize>::new();
        for (idx, i) in instructions.iter().enumerate() {
            if dead[idx] || !in_func[idx] {
                continue;
            }
            let w = words_of(i);
            if w.len() >= 3 && is_pure_ssa(i.opcode, w, &func_ptrs) {
                pure_defs.insert(w[2], idx);
            }
        }
        let mut used = std::collections::HashSet::<u32>::new();
        for (idx, i) in instructions.iter().enumerate() {
            if dead[idx] || is_annotation_or_name(i.opcode) {
                continue;
            }
            let w = words_of(i);
            // Skip non-ID instructions (extensions, capabilities, source, constants).
            if matches!(i.opcode, 2..=11 | 14..=17 | 43 | 46 | 50 | 317 | 330 | 331) {
                continue;
            }
            // Start scanning operands after the instruction's own result ID so a
            // definition never marks itself used.
            let start = match i.opcode {
                // No result ID: OpStore, OpCopyMemory*, OpImageWrite, OpControlBarrier,
                // OpMemoryBarrier, OpAtomicStore, OpAtomicFlagClear, branch/switch/return/
                // selection/loop merge, coopMatStore.
                62..=64 | 99 | 224 | 225 | 228 | 246 | 247 | 249..=255 | 320 | 4458 => 1,
                // OpExtInst: w[1]=ty, w[2]=id, w[3]=set, w[4]=opcode_lit, w[5..]=arg IDs.
                OP_EXT_INST => 5,
                // OpCompositeExtract: w[1]=ty, w[2]=id, w[3]=composite_id, w[4..]=literal indices.
                81 => {
                    if w.len() >= 4 && pure_defs.contains_key(&w[3]) {
                        used.insert(w[3]);
                    }
                    continue;
                }
                // OpCompositeInsert: w[1]=ty, w[2]=id, w[3]=obj, w[4]=comp, w[5..]=literal indices.
                82 => {
                    if w.len() >= 4 && pure_defs.contains_key(&w[3]) {
                        used.insert(w[3]);
                    }
                    if w.len() >= 5 && pure_defs.contains_key(&w[4]) {
                        used.insert(w[4]);
                    }
                    continue;
                }
                // OpVectorShuffle: w[1]=ty, w[2]=id, w[3]=v1, w[4]=v2, w[5..]=literal comps.
                79 => {
                    if w.len() >= 4 && pure_defs.contains_key(&w[3]) {
                        used.insert(w[3]);
                    }
                    if w.len() >= 5 && pure_defs.contains_key(&w[4]) {
                        used.insert(w[4]);
                    }
                    continue;
                }
                // OpLabel has only w[1]=id.
                248 => continue,
                _ => 3,
            };
            for &word in &w[start.min(w.len())..] {
                if pure_defs.contains_key(&word) {
                    used.insert(word);
                }
            }
        }
        for (id, idx) in pure_defs {
            if !used.contains(&id) {
                dead[idx] = true;
                dead_ids.insert(id);
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    if dead_ids.is_empty() && !dead.iter().any(|&d| d) {
        return Ok(module.to_vec());
    }

    let mut out = Vec::with_capacity(module.len());
    out.extend_from_slice(&module[..5]);
    for (idx, i) in instructions.iter().enumerate() {
        if dead[idx] {
            continue;
        }
        let w = words_of(i);
        if is_annotation_or_name(i.opcode) && w.len() >= 2 && dead_ids.contains(&w[1]) {
            continue;
        }
        out.extend_from_slice(w);
    }
    Ok(out)
}

/// Eliminate `WorkgroupMemoryExplicitLayoutKHR` from shipped SPIR-V whenever
/// no multi-block workgroup aliasing remains:
///
/// - If 0 `Workgroup` variables remain (e.g. `repack_weight` after dead
///   interface variable removal), drop `WorkgroupMemoryExplicitLayout*`
///   capabilities and `"SPV_KHR_workgroup_memory_explicit_layout"`.
/// - If 1 `Workgroup` variable remains and it is a single-member `Block`
///   struct wrapping an `OpTypeArray` of `>= 32`-bit scalar/vector elements
///   whose uses are all `OpAccessChain`/`OpInBoundsAccessChain` indexing member
///   `0`, lower it to a plain `Workgroup` `OpTypeArray` variable (exact same
///   SPIR-V as `shared T a[N];`) and drop `WorkgroupMemoryExplicitLayout*` and
///   `"SPV_KHR_workgroup_memory_explicit_layout"`.
///
/// Qualcomm Adreno X2-90 QGLC (`E17.52.12.00`, driver `32.0.181.0`) rejects
/// single `shared` interface blocks (`WorkgroupMemoryExplicitLayoutKHR`) with
/// `VK_ERROR_UNKNOWN` while compiling plain spec-constant-sized `shared T a[N]`
/// cleanly (#688), and eliminating explicit-layout blocks on single-view and
/// shared-free shaders also prevents multi-block LDS aliasing hazards on AMD
/// RADV/AMDVLK (#716, #717, #757).
fn lower_unaliased_workgroup_blocks(module: &[u32]) -> Result<Vec<u32>, seal::MalformedModule> {
    const OP_NAME: u32 = 5;
    const OP_MEMBER_NAME: u32 = 6;
    const OP_EXTENSION: u32 = 10;
    const OP_CAPABILITY: u32 = 17;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_ARRAY: u32 = 28;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_CONSTANT: u32 = 43;
    const OP_CONSTANT_NULL: u32 = 46;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_END: u32 = 56;
    const OP_VARIABLE: u32 = 59;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_DECORATE_ID: u32 = 332;
    const OP_DECORATE_STRING: u32 = 5632;
    const OP_MEMBER_DECORATE_STRING: u32 = 5633;

    const DEC_BLOCK: u32 = 2;
    const DEC_ARRAY_STRIDE: u32 = 6;
    const DEC_ALIASED: u32 = 20;
    const STORAGE_WORKGROUP: u32 = 4;
    const CAP_WMEL: u32 = 4428;
    const CAP_WMEL_8BIT: u32 = 4429;
    const CAP_WMEL_16BIT: u32 = 4430;
    const EXT_WMEL: &str = "SPV_KHR_workgroup_memory_explicit_layout";

    let instructions = seal::instructions(module)?;
    let words_of = |i: &seal::Instruction| &module[i.start..i.start + i.words];

    let has_wmel = instructions.iter().any(|i| {
        let w = words_of(i);
        (i.opcode == OP_CAPABILITY && w.len() >= 2 && matches!(w[1], CAP_WMEL | CAP_WMEL_8BIT | CAP_WMEL_16BIT))
            || (i.opcode == OP_EXTENSION && w.len() >= 2 && seal::literal_string(&w[1..]) == EXT_WMEL)
    });
    if !has_wmel {
        return Ok(module.to_vec());
    }

    let mut int_widths = HashMap::<u32, u32>::new();
    let mut float_widths = HashMap::<u32, u32>::new();
    let mut vectors = HashMap::<u32, u32>::new();
    let mut arrays = HashMap::<u32, (u32, u32)>::new();
    let mut structs = HashMap::<u32, Vec<u32>>::new();
    let mut pointers = HashMap::<u32, (u32, u32)>::new();
    let mut zero_ints = std::collections::HashSet::<u32>::new();
    let mut block_types = std::collections::HashSet::<u32>::new();
    let mut wg_vars = Vec::<(u32, u32)>::new();

    for i in &instructions {
        let w = words_of(i);
        match i.opcode {
            OP_TYPE_INT if w.len() >= 4 => {
                int_widths.insert(w[1], w[2]);
            }
            OP_TYPE_FLOAT if w.len() >= 3 => {
                float_widths.insert(w[1], w[2]);
            }
            OP_TYPE_VECTOR if w.len() >= 4 => {
                vectors.insert(w[1], w[2]);
            }
            OP_TYPE_ARRAY if w.len() >= 4 => {
                arrays.insert(w[1], (w[2], w[3]));
            }
            OP_TYPE_STRUCT if w.len() >= 2 => {
                structs.insert(w[1], w[2..].to_vec());
            }
            OP_TYPE_POINTER if w.len() >= 4 => {
                pointers.insert(w[1], (w[2], w[3]));
            }
            OP_CONSTANT if w.len() >= 4 && int_widths.contains_key(&w[1]) && w[3..].iter().all(|&v| v == 0) => {
                zero_ints.insert(w[2]);
            }
            OP_CONSTANT_NULL if w.len() >= 3 && int_widths.contains_key(&w[1]) => {
                zero_ints.insert(w[2]);
            }
            OP_DECORATE if w.len() >= 3 && w[2] == DEC_BLOCK => {
                block_types.insert(w[1]);
            }
            OP_VARIABLE if w.len() >= 4 && w[3] == STORAGE_WORKGROUP => {
                wg_vars.push((w[2], w[1]));
            }
            _ => {}
        }
    }

    if wg_vars.len() > 1 {
        return Ok(module.to_vec());
    }

    // If 1 Workgroup variable survives, verify it is a single-member Block
    // struct wrapping an array of >= 32-bit scalar/vector elements and that
    // every use is an access chain indexing member 0.
    let single = if let [(var_id, ptr_ty)] = wg_vars.as_slice() {
        let Some(&(STORAGE_WORKGROUP, struct_ty)) = pointers.get(ptr_ty) else {
            return Ok(module.to_vec());
        };
        if !block_types.contains(&struct_ty) {
            // Already a plain Workgroup variable; just strip unused WMEL cap/ext below.
            None
        } else {
            let Some(members) = structs.get(&struct_ty) else {
                return Ok(module.to_vec());
            };
            if members.len() != 1 {
                return Ok(module.to_vec());
            }
            let arr_ty = members[0];
            let Some(&(elem_ty, _)) = arrays.get(&arr_ty) else {
                return Ok(module.to_vec());
            };
            let scalar_ty = vectors.get(&elem_ty).copied().unwrap_or(elem_ty);
            let elem_bits = int_widths
                .get(&scalar_ty)
                .or_else(|| float_widths.get(&scalar_ty))
                .copied()
                .unwrap_or(0);
            if elem_bits < 32 {
                // Plain 16-bit Workgroup arrays need Int16/Float16 instead of
                // WorkgroupMemoryExplicitLayout16BitAccessKHR; leave as-is.
                return Ok(module.to_vec());
            }
            // Ensure `ptr_ty`, `struct_ty`, and `arr_ty` are not shared with
            // any other declaration, and every in-function use of `var_id` is
            // an access chain starting with constant member index 0.
            let mut in_fn = false;
            for i in &instructions {
                let w = words_of(i);
                match i.opcode {
                    OP_FUNCTION => in_fn = true,
                    OP_FUNCTION_END => in_fn = false,
                    OP_TYPE_STRUCT if w[1] != struct_ty && w[2..].contains(&arr_ty) => {
                        return Ok(module.to_vec());
                    }
                    OP_TYPE_POINTER if w[1] != *ptr_ty && (w[3] == struct_ty || w[3] == arr_ty) => {
                        return Ok(module.to_vec());
                    }
                    OP_VARIABLE if w[2] != *var_id && w[1] == *ptr_ty => {
                        return Ok(module.to_vec());
                    }
                    OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if in_fn && w.len() >= 4 && w[3] == *var_id => {
                        if w.len() < 6 || !zero_ints.contains(&w[4]) {
                            return Ok(module.to_vec());
                        }
                    }
                    _ if in_fn => {
                        // Conservative check: reject if `var_id` or `ptr_ty` is
                        // referenced by any other in-function instruction.
                        if w[1..].iter().any(|&id| id == *var_id || id == *ptr_ty || id == struct_ty) {
                            return Ok(module.to_vec());
                        }
                    }
                    _ => {}
                }
            }
            Some((*var_id, *ptr_ty, struct_ty, arr_ty))
        }
    } else {
        None
    };

    let mut out = Vec::with_capacity(module.len());
    out.extend_from_slice(&module[..5]);
    for i in &instructions {
        let w = words_of(i);
        let drop = match i.opcode {
            OP_CAPABILITY if w.len() >= 2 => matches!(w[1], CAP_WMEL | CAP_WMEL_8BIT | CAP_WMEL_16BIT),
            OP_EXTENSION if w.len() >= 2 => seal::literal_string(&w[1..]) == EXT_WMEL,
            OP_TYPE_STRUCT | OP_NAME | OP_MEMBER_NAME | OP_MEMBER_DECORATE | OP_MEMBER_DECORATE_STRING
                if w.len() >= 2 =>
            {
                single.is_some_and(|(_, _, struct_ty, _)| w[1] == struct_ty)
            }
            OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING if w.len() >= 3 => {
                single.is_some_and(|(var_id, _, struct_ty, arr_ty)| {
                    w[1] == struct_ty
                        || (w[1] == var_id && w[2] == DEC_ALIASED)
                        || (w[1] == arr_ty && w[2] == DEC_ARRAY_STRIDE)
                })
            }
            _ => false,
        };
        if drop {
            continue;
        }
        if let Some((var_id, ptr_ty, _, arr_ty)) = single {
            if i.opcode == OP_TYPE_POINTER && w.len() >= 4 && w[1] == ptr_ty {
                out.extend([(4 << 16) | OP_TYPE_POINTER, ptr_ty, STORAGE_WORKGROUP, arr_ty]);
                continue;
            }
            if matches!(i.opcode, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                && w.len() >= 6
                && w[3] == var_id
            {
                let new_len = (w.len() - 1) as u32;
                out.push((new_len << 16) | i.opcode);
                out.extend_from_slice(&w[1..4]);
                out.extend_from_slice(&w[5..]);
                continue;
            }
        }
        out.extend_from_slice(w);
    }
    Ok(out)
}

/// Remove unreferenced type declarations (`OpType*`, `OpTypeForwardPointer`,
/// and any debug/annotation instructions naming them) left behind by
/// `EliminateDeadFunctions`, `DeadVariableElimination`, or
/// `lower_unaliased_workgroup_blocks` (#688).
fn prune_dead_types(module: &[u32]) -> Result<Vec<u32>, seal::MalformedModule> {
    const OP_NAME: u32 = 5;
    const OP_MEMBER_NAME: u32 = 6;
    const OP_TYPE_VOID: u32 = 19;
    const OP_TYPE_BOOL: u32 = 20;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_MATRIX: u32 = 24;
    const OP_TYPE_IMAGE: u32 = 25;
    const OP_TYPE_SAMPLER: u32 = 26;
    const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
    const OP_TYPE_ARRAY: u32 = 28;
    const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_OPAQUE: u32 = 31;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_TYPE_FUNCTION: u32 = 33;
    const OP_TYPE_FORWARD_POINTER: u32 = 39;
    const OP_FUNCTION: u32 = 54;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_DECORATE_ID: u32 = 332;
    const OP_DECORATE_STRING: u32 = 5632;
    const OP_MEMBER_DECORATE_STRING: u32 = 5633;
    const OP_TYPE_COOP_MAT_KHR: u32 = 4456;

    let is_type_def = |op: u32| matches!(op, OP_TYPE_VOID..=OP_TYPE_FUNCTION | OP_TYPE_COOP_MAT_KHR);
    let is_annotation_or_debug = |op: u32| {
        matches!(
            op,
            OP_NAME
                | OP_MEMBER_NAME
                | OP_DECORATE
                | OP_MEMBER_DECORATE
                | OP_DECORATE_ID
                | OP_DECORATE_STRING
                | OP_MEMBER_DECORATE_STRING
        )
    };
    let type_operands = |op: u32, w: &[u32]| -> Vec<u32> {
        match op {
            OP_TYPE_VOID | OP_TYPE_BOOL | OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_SAMPLER | OP_TYPE_OPAQUE => Vec::new(),
            OP_TYPE_VECTOR | OP_TYPE_MATRIX | OP_TYPE_IMAGE | OP_TYPE_SAMPLED_IMAGE | OP_TYPE_RUNTIME_ARRAY => {
                w.get(2).copied().into_iter().collect()
            }
            OP_TYPE_ARRAY => w.get(2).copied().into_iter().collect(),
            OP_TYPE_STRUCT | OP_TYPE_FUNCTION => w[2..].to_vec(),
            OP_TYPE_POINTER => w.get(3).copied().into_iter().collect(),
            OP_TYPE_COOP_MAT_KHR => w.get(2).copied().into_iter().collect(),
            _ => Vec::new(),
        }
    };

    let instructions = seal::instructions(module)?;
    let words_of = |i: &seal::Instruction| &module[i.start..i.start + i.words];

    let mut type_defs = HashMap::<u32, Vec<u32>>::new();
    let mut function_types = std::collections::HashSet::<u32>::new();
    for i in &instructions {
        let w = words_of(i);
        if is_type_def(i.opcode) && w.len() >= 2 {
            type_defs.insert(w[1], type_operands(i.opcode, w));
            if i.opcode == OP_TYPE_FUNCTION {
                function_types.insert(w[1]);
            }
        }
    }
    if type_defs.is_empty() {
        return Ok(module.to_vec());
    }

    // Opcodes that do NOT carry a result type in `words[1]` (header, control
    // flow, stores, barriers, debug, annotations). Skipping them avoids
    // colliding literal operands (e.g. capability numbers or source versions)
    // with type IDs.
    let untyped_word1 = |op: u32| {
        matches!(
            op,
            2..=8
                | 10
                | 11
                | 14..=17
                | 56
                | 62..=64
                | 224
                | 225
                | 228
                | 246..=255
                | 317
                | 330
                | 331
                | 4458
        )
    };

    // Seed live types from every non-type, non-annotation/debug instruction.
    // Every typed SPIR-V instruction carries its result type in `words[1]`
    // (never an `OpTypeFunction`), and `OpFunction` carries its `OpTypeFunction`
    // in `words[4]`.
    let mut live = std::collections::HashSet::<u32>::new();
    let mut stack = Vec::<u32>::new();
    for i in &instructions {
        if is_type_def(i.opcode)
            || i.opcode == OP_TYPE_FORWARD_POINTER
            || is_annotation_or_debug(i.opcode)
            || untyped_word1(i.opcode)
        {
            continue;
        }
        let w = words_of(i);
        if w.len() >= 2
            && type_defs.contains_key(&w[1])
            && !function_types.contains(&w[1])
            && live.insert(w[1])
        {
            stack.push(w[1]);
        }
        if i.opcode == OP_FUNCTION
            && w.len() >= 5
            && function_types.contains(&w[4])
            && live.insert(w[4])
        {
            stack.push(w[4]);
        }
    }
    while let Some(ty) = stack.pop() {
        if let Some(deps) = type_defs.get(&ty) {
            for &dep in deps {
                if type_defs.contains_key(&dep) && live.insert(dep) {
                    stack.push(dep);
                }
            }
        }
    }

    let dead: std::collections::HashSet<u32> = type_defs
        .keys()
        .copied()
        .filter(|id| !live.contains(id))
        .collect();
    if dead.is_empty() {
        return Ok(module.to_vec());
    }
    let mut out = Vec::with_capacity(module.len());
    out.extend_from_slice(&module[..5]);
    for i in &instructions {
        let w = words_of(i);
        let drop = (is_type_def(i.opcode)
            || i.opcode == OP_TYPE_FORWARD_POINTER
            || is_annotation_or_debug(i.opcode))
            && w.len() >= 2
            && dead.contains(&w[1]);
        if !drop {
            out.extend_from_slice(w);
        }
    }
    Ok(out)
}

/// Whether `module` contains any inlinable function targeted by an
/// `OpFunctionCall` whose `OpReturn` / `OpReturnValue` appears before its tail
/// basic block (which also covers returns inside loops).
///
/// SPIRV-Tools' `InlineExhaustive` refuses to inline such functions unless
/// `MergeReturn` runs first, and on every call site to an early-return callee
/// calls `DefInst().PrettyPrint()`, re-parsing the entire SPIR-V binary per
/// call site (`inline_pass.cpp`). Detecting this up front lets `shipped()` run
/// `DeadBranchElim` + `MergeReturn` before `InlineExhaustive` only when needed.
fn has_called_early_return_helper(module: &[u32]) -> Result<bool, NativeCompilationError> {
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_END: u32 = 56;
    const OP_FUNCTION_CALL: u32 = 57;
    const OP_LABEL: u32 = 248;
    const OP_RETURN: u32 = 253;
    const OP_RETURN_VALUE: u32 = 254;
    let instructions = seal::instructions(module).map_err(malformed)?;
    let mut called = std::collections::HashSet::new();
    for instruction in &instructions {
        if instruction.opcode == OP_FUNCTION_CALL {
            called.insert(module[instruction.start + 3]);
        }
    }
    if called.is_empty() {
        return Ok(false);
    }
    let mut in_called_inlinable = false;
    let mut saw_return = false;
    for instruction in &instructions {
        match instruction.opcode {
            OP_FUNCTION => {
                let id = module[instruction.start + 2];
                let control = module[instruction.start + 3];
                in_called_inlinable = called.contains(&id) && (control & uniformity::DONT_INLINE) == 0;
                saw_return = false;
            }
            OP_FUNCTION_END => {
                in_called_inlinable = false;
                saw_return = false;
            }
            OP_RETURN | OP_RETURN_VALUE if in_called_inlinable => {
                saw_return = true;
            }
            OP_LABEL if in_called_inlinable && saw_return => {
                return Ok(true);
            }
            _ => {}
        }
    }
    Ok(false)
}

/// The ids a line of SPIR-V assembly without friendly names names outside
/// its strings, with where each stands.
fn named_ids(line: &str) -> Vec<(std::ops::Range<usize>, u32)> {
    let bytes = line.as_bytes();
    let mut ids = Vec::new();
    let (mut at, mut quoted) = (0, false);
    while at < bytes.len() {
        match bytes[at] {
            b'\\' if quoted => at += 1,
            b'"' => quoted = !quoted,
            b'%' if !quoted => {
                let end = (at + 1..bytes.len()).find(|index| !bytes[*index].is_ascii_digit()).unwrap_or(bytes.len());
                let id = line[at + 1..end].parse().expect("assembly without friendly names names each id by its number");
                ids.push((at..end, id));
                at = end;
                continue;
            }
            _ => {}
        }
        at += 1;
    }
    ids
}

/// `module` through SPIRV-Tools `passes`, validated first as formation
/// validates.
fn optimized(module: &[u32], passes: &[spirv_tools::opt::Passes]) -> Result<Vec<u32>, NativeCompilationError> {
    let mut optimizer = spirv_tools::opt::create(Some(target()));
    for pass in passes {
        optimizer.register_pass(*pass);
    }
    let mut messages = Vec::new();
    let options = spirv_tools::opt::Options {
        validator_options: Some(validator_options()),
        preserve_spec_constants: true,
        ..Default::default()
    };
    optimizer
        .optimize(
            module,
            &mut |message: spirv_tools::error::Message| messages.push(message.message),
            Some(options),
        )
        .map(|binary| binary.as_words().to_vec())
        .map_err(|error| {
            NativeCompilationError::MalformedToolchainOutput(format!(
                "{error}: {}",
                messages.join("; ")
            ))
        })
}

/// The lanes of the widest hardware subgroup a device runs a kernel with
/// (GCN's fixed 64).
const WIDEST_SUBGROUP: u32 = 64;

/// The workgroup size of `entry`, whose module reads its subgroups where
/// `reads_subgroups`. A pipeline that reads its subgroups requires them
/// full, so none is ever partial: its X extent is a whole number of
/// hardware subgroups on every device, the widest included, so it forms
/// alike everywhere. One that does not cannot tell how its invocations are
/// grouped, and takes any X extent.
fn launch_size(entry: &ProgramEntry, reads_subgroups: bool) -> Result<[u32; 3], NativeCompilationError> {
    let threads = entry.group_size.ok_or_else(|| {
        NativeCompilationError::MalformedToolchainOutput(format!("`{}` carries no workgroup size", entry.symbol))
    })?;
    if reads_subgroups && threads[0] % WIDEST_SUBGROUP != 0 {
        return Err(toolchain(format!(
            "ERROR: `{}` violates the Vulkan kernel contract: it reads its subgroups, and its workgroup X extent {} is not a multiple of {WIDEST_SUBGROUP}, the widest hardware subgroup",
            entry.symbol, threads[0]
        )));
    }
    Ok(threads)
}

/// Threshold above which a completed Vulkan shader formation or
/// `vkCreateComputePipelines` call logs a slow-compilation warning.
const SLOW_COMPILE_WARN: std::time::Duration = std::time::Duration::from_secs(5);

/// Initial delay before logging an in-flight Vulkan shader compile that has
/// not yet returned (pinpoints driver hangs / OOMs inside `vkCreateComputePipelines`
/// or `formation::form` in `inference.log`, Issue #832).
const IN_FLIGHT_WARN_INITIAL: std::time::Duration = std::time::Duration::from_secs(10);

/// Repeat interval for still-in-flight Vulkan shader compile warnings.
const IN_FLIGHT_WARN_REPEAT: std::time::Duration = std::time::Duration::from_secs(15);

struct InFlightEntry {
    id: u64,
    phase: &'static str,
    symbol: String,
    words: Option<usize>,
    group_size: Option<[u32; 3]>,
    constants: Vec<u32>,
    started: std::time::Instant,
    next_warn: std::time::Instant,
}

struct InFlightMonitor {
    state: std::sync::Mutex<(u64, Vec<InFlightEntry>)>,
    wake: std::sync::Condvar,
}

impl InFlightMonitor {
    fn global() -> &'static Self {
        static MONITOR: std::sync::OnceLock<InFlightMonitor> = std::sync::OnceLock::new();
        MONITOR.get_or_init(|| {
            let monitor = Self {
                state: std::sync::Mutex::new((0, Vec::new())),
                wake: std::sync::Condvar::new(),
            };
            let _ = seismic_threads::spawn("vulkan-compile-watchdog", || Self::run(MONITOR.wait()));
            monitor
        })
    }

    fn run(monitor: &'static Self) {
        let mut guard = monitor
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            while guard.1.is_empty() {
                guard = monitor
                    .wake
                    .wait(guard)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            let now = std::time::Instant::now();
            let mut soonest = None::<std::time::Instant>;
            for item in &mut guard.1 {
                if now >= item.next_warn {
                    let elapsed = now.duration_since(item.started).as_secs_f64();
                    tracing::warn!(
                        entry = %item.symbol,
                        phase = item.phase,
                        words = item.words,
                        group_size = ?item.group_size,
                        constants = ?item.constants,
                        elapsed_s = format_args!("{elapsed:.1}"),
                        "vulkan shader compilation still in flight"
                    );
                    item.next_warn = now + IN_FLIGHT_WARN_REPEAT;
                }
                soonest = Some(match soonest {
                    Some(prev) => prev.min(item.next_warn),
                    None => item.next_warn,
                });
            }
            let wait = soonest
                .and_then(|t| t.checked_duration_since(std::time::Instant::now()))
                .unwrap_or(std::time::Duration::from_millis(250));
            let (next_guard, _) = monitor
                .wake
                .wait_timeout(guard, wait)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard = next_guard;
        }
    }
}

/// RAII diagnostic guard for one Vulkan shader `form` or
/// `vkCreateComputePipelines` call. Logs start/done at `debug`, warns on
/// completion if slower than [`SLOW_COMPILE_WARN`], and emits periodic `warn`
/// heartbeats while still in flight past [`IN_FLIGHT_WARN_INITIAL`] so driver
/// hangs or OOMs immediately pinpoint the exact entry and phase.
pub(crate) struct InFlightCompile {
    id: u64,
    phase: &'static str,
    symbol: String,
    words: Option<usize>,
    started: std::time::Instant,
}

impl InFlightCompile {
    pub(crate) fn begin(
        phase: &'static str,
        symbol: &str,
        words: Option<usize>,
        group_size: Option<[u32; 3]>,
        constants: &[u32],
    ) -> Self {
        let started = std::time::Instant::now();
        tracing::debug!(
            entry = %symbol,
            phase,
            words,
            group_size = ?group_size,
            constants = ?constants,
            "vulkan shader compile start"
        );
        let monitor = InFlightMonitor::global();
        let mut guard = monitor
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.0 = guard.0.wrapping_add(1);
        let id = guard.0;
        let was_empty = guard.1.is_empty();
        guard.1.push(InFlightEntry {
            id,
            phase,
            symbol: symbol.to_owned(),
            words,
            group_size,
            constants: constants.to_vec(),
            started,
            next_warn: started + IN_FLIGHT_WARN_INITIAL,
        });
        if was_empty {
            monitor.wake.notify_one();
        }
        Self {
            id,
            phase,
            symbol: symbol.to_owned(),
            words,
            started,
        }
    }

    pub(crate) fn set_words(&mut self, words: usize) {
        self.words = Some(words);
    }
}

impl Drop for InFlightCompile {
    fn drop(&mut self) {
        let monitor = InFlightMonitor::global();
        let mut guard = monitor
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(pos) = guard.1.iter().position(|item| item.id == self.id) {
            guard.1.swap_remove(pos);
        }
        drop(guard);
        let elapsed = self.started.elapsed();
        if elapsed >= SLOW_COMPILE_WARN {
            tracing::warn!(
                entry = %self.symbol,
                phase = self.phase,
                words = self.words,
                elapsed_s = format_args!("{:.2}", elapsed.as_secs_f64()),
                "vulkan shader compile slow"
            );
        } else {
            tracing::debug!(
                entry = %self.symbol,
                phase = self.phase,
                words = self.words,
                elapsed_ms = format_args!("{:.1}", elapsed.as_secs_f64() * 1000.0),
                "vulkan shader compile done"
            );
        }
    }
}

/// The pipelines of one specialization, one per launch in order.
pub struct DirectModule {
    device: Device,
    pipelines: Vec<vk::Pipeline>,
    /// Each pipeline's executables' statistics, as the driver names them;
    /// empty where the device reports none (`DeviceInfo::pipeline_statistics`).
    /// Read once every pipeline is held ([`DirectModule::read_statistics`]).
    statistics: Vec<Vec<ProgramStatistic>>,
}

impl DirectModule {
    /// The pipelines of `entries`, each from its sealed SPIR-V with its
    /// constants (the workgroup size, ids 0..3, then the rest), as the
    /// driver compiled them, and their pipeline cache data, which
    /// [`DirectModule::load`] may create them from without compiling. A
    /// pipeline-creation failure is a toolchain failure. Pipeline statistics
    /// are captured and read only when opted into ([`PIPELINE_STATISTICS_ENV`]).
    pub fn compile(
        device: &Device,
        entries: &[(&[u32], &ProgramEntry)],
    ) -> Result<(Self, Vec<u8>), NativeCompilationError> {
        Self::compile_with_flags(device, entries, created_with(device))
    }

    /// Like [`Self::compile`], but unconditionally captures pipeline executable
    /// statistics when the device supports `VK_KHR_pipeline_executable_properties`.
    /// Used by the register-file device probes (`probe::registers`).
    pub(crate) fn compile_with_statistics(
        device: &Device,
        entries: &[(&[u32], &ProgramEntry)],
    ) -> Result<(Self, Vec<u8>), NativeCompilationError> {
        Self::compile_with_flags(
            device,
            entries,
            pipeline_create_flags(device.inner.executables.is_some(), true),
        )
    }

    /// Like [`Self::compile`], but unconditionally binds `fma` to `OpFmaKHR`
    /// (`seal::fma_khr`) regardless of `device.properties().fma_32`. Used by
    /// the `shader_fma_32` device probe, which opens with unrun `Probed`.
    pub(crate) fn compile_with_fma_khr(
        device: &Device,
        entries: &[(&[u32], &ProgramEntry)],
    ) -> Result<(Self, Vec<u8>), NativeCompilationError> {
        let required_subgroup_size = device.info().requires_subgroup_size().then_some(SUBGROUP_WIDTH);
        Self::compile_with_options(device, entries, created_with(device), required_subgroup_size, true)
    }

    /// Like [`Self::compile`], but requests an explicit `required_subgroup_size`
    /// (for testing 64-lane subgroup paths on hardware whose subgroup size
    /// range spans `[32, 64]`).
    #[cfg(test)]
    pub(crate) fn compile_with_subgroup_size(
        device: &Device,
        entries: &[(&[u32], &ProgramEntry)],
        required_subgroup_size: Option<u32>,
    ) -> Result<(Self, Vec<u8>), NativeCompilationError> {
        Self::compile_with_options(
            device,
            entries,
            created_with(device),
            required_subgroup_size,
            device.properties().fma_32.holds(),
        )
    }

    fn compile_with_flags(
        device: &Device,
        entries: &[(&[u32], &ProgramEntry)],
        flags: vk::PipelineCreateFlags,
    ) -> Result<(Self, Vec<u8>), NativeCompilationError> {
        let required_subgroup_size = device.info().requires_subgroup_size().then_some(SUBGROUP_WIDTH);
        Self::compile_with_options(
            device,
            entries,
            flags,
            required_subgroup_size,
            device.properties().fma_32.holds(),
        )
    }

    fn compile_with_options(
        device: &Device,
        entries: &[(&[u32], &ProgramEntry)],
        flags: vk::PipelineCreateFlags,
        required_subgroup_size: Option<u32>,
        bind_fma_khr: bool,
    ) -> Result<(Self, Vec<u8>), NativeCompilationError> {
        let (mut module, data) = Self::created(
            device,
            entries,
            &[],
            flags,
            required_subgroup_size,
            bind_fma_khr,
            |vulkan, cache| {
                crate::instance::enumerate_bounded::<usize, u8>(
                    "vkGetPipelineCacheData",
                    |count, data| unsafe {
                        (vulkan.fp_v1_0().get_pipeline_cache_data)(
                            vulkan.handle(),
                            cache,
                            count,
                            data.cast(),
                        )
                    },
                )
                .map_err(|error| {
                    pipeline_vk_error(
                        &device.inner,
                        error,
                        format!("vkGetPipelineCacheData failed: {error}"),
                    )
                })
            },
        )?
        .expect("a creation that may compile never reports that it would have to");
        if flags.contains(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR) {
            module.read_statistics()?;
        }
        Ok((module, data))
    }

    /// The pipelines of `entries` from `pipelines`, the data
    /// [`DirectModule::compile`] made of them on this device and driver,
    /// or `None` where the driver does not serve one of them from it
    /// without compiling (`FAIL_ON_PIPELINE_COMPILE_REQUIRED`): the
    /// pipeline cache is a hint the driver may decline, so a declined load
    /// is a miss, never a failure.
    pub(crate) fn load(
        device: &Device,
        entries: &[(&[u32], &ProgramEntry)],
        pipelines: &[u8],
    ) -> Result<Option<Self>, NativeCompilationError> {
        let flags = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED | created_with(device);
        let required_subgroup_size = device.info().requires_subgroup_size().then_some(SUBGROUP_WIDTH);
        let Some((mut module, ())) = Self::created(
            device,
            entries,
            pipelines,
            flags,
            required_subgroup_size,
            device.properties().fma_32.holds(),
            |_, _| Ok(()),
        )?
        else {
            return Ok(None);
        };
        if flags.contains(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR) {
            module.read_statistics()?;
        }
        Ok(Some(module))
    }

    /// The pipelines of `entries`, created in a cache that starts as
    /// `kept`, with `after` run against the cache before it is destroyed
    /// (only [`DirectModule::compile`] reads the serialized cache data back);
    /// `None` where `flags` forbid compiling and a pipeline would need it.
    fn created<T>(
        device: &Device,
        entries: &[(&[u32], &ProgramEntry)],
        kept: &[u8],
        flags: vk::PipelineCreateFlags,
        required_subgroup_size: Option<u32>,
        bind_fma_khr: bool,
        after: impl FnOnce(&ash::Device, vk::PipelineCache) -> Result<T, NativeCompilationError>,
    ) -> Result<Option<(Self, T)>, NativeCompilationError> {
        let mut module = Self {
            device: device.clone(),
            pipelines: Vec::with_capacity(entries.len()),
            statistics: Vec::new(),
        };
        let vulkan = &device.inner.device;
        let cache = unsafe {
            vulkan.create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(kept),
                None,
            )
        }
        .map_err(|error| {
            pipeline_vk_error(
                &device.inner,
                error,
                format!("vkCreatePipelineCache failed: {error}"),
            )
        })?;
        let created = module.create(cache, entries, flags, required_subgroup_size, bind_fma_khr).and_then(|served| {
            served
                .then(|| after(vulkan, cache))
                .transpose()
        });
        unsafe { vulkan.destroy_pipeline_cache(cache, None) };
        Ok(created?.map(|value| (module, value)))
    }

    /// Create every pipeline of `entries` in order; `false`, with the
    /// pipelines created so far held for the module to destroy, at the
    /// first that `flags` forbid compiling and that would need it.
    fn create(
        &mut self,
        cache: vk::PipelineCache,
        entries: &[(&[u32], &ProgramEntry)],
        flags: vk::PipelineCreateFlags,
        required_subgroup_size: Option<u32>,
        bind_fma_khr: bool,
    ) -> Result<bool, NativeCompilationError> {
        for (words, entry) in entries {
            // The `OpFmaKHR` binding follows validation, which the linked
            // validator does not know.
            let pipeline = if bind_fma_khr {
                let bound = seal::fma_khr(words).map_err(malformed)?;
                self.pipeline(cache, &bound, entry, flags, required_subgroup_size)?
            } else {
                self.pipeline(cache, words, entry, flags, required_subgroup_size)?
            };
            let Some(pipeline) = pipeline else {
                return Ok(false);
            };
            self.pipelines.push(pipeline);
        }
        Ok(true)
    }

    fn pipeline(
        &self,
        cache: vk::PipelineCache,
        words: &[u32],
        entry: &ProgramEntry,
        flags: vk::PipelineCreateFlags,
        required_subgroup_size: Option<u32>,
    ) -> Result<Option<vk::Pipeline>, NativeCompilationError> {
        // Whether the module as shipped for this device reads its
        // subgroups; [`form`] also held its launch to whole ones where only
        // another device's module does.
        let full = uniformity::reads_subgroups(words).map_err(malformed)?;
        let threads = launch_size(entry, full)?;
        let inner = &self.device.inner;
        let device = &inner.device;
        let shader = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
        }
        .map_err(|error| {
            pipeline_vk_error(
                inner,
                error,
                format!("vkCreateShaderModule of `{}` failed: {error}", entry.symbol),
            )
        })?;
        let values = threads.iter().chain(&entry.constants).collect::<Vec<_>>();
        let entries = (0..values.len() as u32)
            .map(|id| vk::SpecializationMapEntry {
                constant_id: id,
                offset: id * 4,
                size: 4,
            })
            .collect::<Vec<_>>();
        let data = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<u8>>();
        let specialization = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&data);
        let mut subgroup = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(required_subgroup_size.unwrap_or(SUBGROUP_WIDTH));
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .flags(if full {
                vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS
            } else {
                vk::PipelineShaderStageCreateFlags::empty()
            })
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(c"main")
            .specialization_info(&specialization);
        let stage = if required_subgroup_size.is_some() {
            stage.push_next(&mut subgroup)
        } else {
            stage
        };
        let info = vk::ComputePipelineCreateInfo::default()
            .flags(flags)
            .stage(stage)
            .layout(inner.layout);
        let created = {
            let _in_flight = (!flags
                .contains(vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED))
            .then(|| {
                InFlightCompile::begin(
                    "vkCreateComputePipelines",
                    &entry.symbol,
                    Some(words.len()),
                    Some(threads),
                    &entry.constants,
                )
            });
            let _creating = crate::device::creating_pipelines();
            unsafe { device.create_compute_pipelines(cache, &[info], None) }
        };
        unsafe { device.destroy_shader_module(shader, None) };
        // `PIPELINE_COMPILE_REQUIRED` is a success code: the pipeline
        // returned with it is null, and nothing was compiled.
        match created {
            Ok(pipelines) if pipelines[0] != vk::Pipeline::null() => Ok(Some(pipelines[0])),
            Ok(_) | Err((_, vk::Result::PIPELINE_COMPILE_REQUIRED)) => Ok(None),
            Err((_, error)) => Err(pipeline_vk_error(
                inner,
                error,
                format!(
                    "vkCreateComputePipelines of `{}` failed: {error}",
                    entry.symbol
                ),
            )),
        }
    }

    pub(crate) fn pipeline_handle(&self, launch: usize) -> vk::Pipeline {
        self.pipelines[launch]
    }

    /// The statistics of launch `launch`'s pipeline, as the driver reports
    /// them; empty when statistics capture was not enabled
    /// ([`PIPELINE_STATISTICS_ENV`]).
    pub fn statistics(&self, launch: usize) -> &[ProgramStatistic] {
        self.statistics.get(launch).map_or(&[], Vec::as_slice)
    }

    /// Read every pipeline's statistics. The module holds its pipelines
    /// first, so a failure to read them destroys them with it.
    fn read_statistics(&mut self) -> Result<(), NativeCompilationError> {
        self.statistics = self
            .pipelines
            .iter()
            .map(|pipeline| self.statistics_of(*pipeline))
            .collect::<Result<_, _>>()?;
        Ok(())
    }

    /// Every statistic of every executable of `pipeline`, named and
    /// described as the driver reports it (an executable's name prefixes
    /// the statistic's where the pipeline has more than one); none where
    /// the device reports no statistics.
    ///
    /// The NVIDIA proprietary driver (595, RTX 3090) reports "Register
    /// Count", "Binary Size", "Stack Size", "Local Memory Size" and "Shared
    /// Memory Size". Two of them are not values: "Local Memory Size" reads
    /// 2^36 for every pipeline (a sentinel) and "Stack Size" reads 0 for
    /// every pipeline. Its spill signal is "Register Count" at the 255
    /// ceiling: the projection GEMM's 64x64 sub-tiles reach it, with binaries
    /// 2-3x larger, and run 6-7x slower than the best tile.
    fn statistics_of(&self, pipeline: vk::Pipeline) -> Result<Vec<ProgramStatistic>, NativeCompilationError> {
        let Some(executables) = &self.device.inner.executables else {
            return Ok(Vec::new());
        };
        let failed = |error| {
            pipeline_vk_error(
                &self.device.inner,
                error,
                format!("pipeline executable statistics: {error}"),
            )
        };
        let text = |raw: Result<&std::ffi::CStr, _>| {
            raw.expect("the driver null-terminates a pipeline executable's text").to_string_lossy().into_owned()
        };
        let pipeline_info = vk::PipelineInfoKHR::default().pipeline(pipeline);
        let properties = crate::instance::enumerate_bounded::<
            u32,
            vk::PipelineExecutablePropertiesKHR<'static>,
        >(
            "vkGetPipelineExecutablePropertiesKHR",
            |count, data| unsafe {
                (executables.fp().get_pipeline_executable_properties_khr)(
                    executables.device(),
                    &pipeline_info,
                    count,
                    data,
                )
            },
        )
        .map_err(failed)?;
        let several = properties.len() > 1;
        let mut statistics = Vec::new();
        for (index, executable) in properties.iter().enumerate() {
            let prefix = if several { format!("{}: ", text(executable.name_as_c_str())) } else { String::new() };
            let index = u32::try_from(index).expect("a pipeline's executables are counted in u32");
            let info = vk::PipelineExecutableInfoKHR::default().pipeline(pipeline).executable_index(index);
            let executable_stats = crate::instance::enumerate_bounded::<
                u32,
                vk::PipelineExecutableStatisticKHR<'static>,
            >(
                "vkGetPipelineExecutableStatisticsKHR",
                |count, data| unsafe {
                    (executables.fp().get_pipeline_executable_statistics_khr)(
                        executables.device(),
                        &info,
                        count,
                        data,
                    )
                },
            )
            .map_err(failed)?;
            for statistic in executable_stats {
                // SAFETY: `format` names the union's member the driver wrote.
                let value = unsafe {
                    match statistic.format {
                        vk::PipelineExecutableStatisticFormatKHR::BOOL32 => StatisticValue::Bool(statistic.value.b32 == vk::TRUE),
                        vk::PipelineExecutableStatisticFormatKHR::INT64 => StatisticValue::Int(statistic.value.i64),
                        vk::PipelineExecutableStatisticFormatKHR::UINT64 => StatisticValue::Uint(statistic.value.u64),
                        vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => StatisticValue::Float(statistic.value.f64),
                        other => panic!("the driver reported pipeline statistic format {other:?}, which the extension does not define"),
                    }
                };
                statistics.push(ProgramStatistic {
                    name: format!("{prefix}{}", text(statistic.name_as_c_str())),
                    description: text(statistic.description_as_c_str()),
                    value,
                });
            }
        }
        Ok(statistics)
    }
}

impl Drop for DirectModule {
    fn drop(&mut self) {
        // Submissions that use the pipelines keep the module alive until
        // they complete.
        for pipeline in &self.pipelines {
            unsafe { self.device.inner.device.destroy_pipeline(*pipeline, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENVIRONMENT: seal::Environment = seal::Environment {
        float16: false,
        rounding_rte_32: true,
        denorm_preserve_32: false,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: false,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seal::InlineCalls::None,
    };

    /// `body` as the launch `probe` of a source with a u64 and a float
    /// buffer.
    fn source(globals: &str, body: &str) -> String {
        format!(
            "#version 460\n\
             #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n\
             #extension GL_KHR_cooperative_matrix : require\n\
             #extension GL_KHR_memory_scope_semantics : require\n\
             #extension GL_KHR_shader_subgroup_arithmetic : require\n\
             layout(local_size_x = 32) in;\n\
             layout(set = 0, binding = 0, std430) buffer Output {{ uint64_t x[]; }} data;\n\
             layout(set = 0, binding = 1, std430) buffer Floats {{ float x[]; }} floats;\n\
             {globals}\n\
             void probe() {{ {body} }}\n\
             void main() {{ SEISMIC_KERNEL(); }}\n"
        )
    }

    /// The module of [`source`].
    fn form(globals: &str, body: &str) -> Result<Vec<u32>, NativeCompilationError> {
        compile(&source(globals, body), "probe", ENVIRONMENT)
    }

    fn refused(globals: &str, body: &str, construct: &str) {
        match form(globals, body) {
            Err(NativeCompilationError::ToolchainFailure(message)) => assert!(
                message.starts_with("ERROR: `probe` violates") && message.contains(construct),
                "{body}: {message}"
            ),
            other => panic!("{body}: expected a contract violation, got {other:?}"),
        }
    }

    fn formed(globals: &str, body: &str) {
        if let Err(error) = form(globals, body) {
            panic!("{body}: {error}");
        }
    }

    const OUT: &str = "data.x[gl_GlobalInvocationID.x]";

    #[test]
    fn a_64_bit_division_is_refused_wherever_it_runs() {
        refused(
            "",
            &format!("{OUT} = data.x[0] / data.x[1];"),
            "64-bit OpUDiv",
        );
        // A literal divisor still divides at run time.
        refused(
            "",
            &format!("{OUT} = data.x[0] / uint64_t(3);"),
            "64-bit OpUDiv",
        );
        refused(
            "",
            &format!("{OUT} = uint64_t(int64_t(data.x[0]) % int64_t(data.x[1]));"),
            "64-bit OpSMod",
        );
        refused(
            "",
            &format!(
                "u64vec2 a = u64vec2(data.x[0], data.x[1]), b = u64vec2(data.x[2], data.x[3]); {OUT} = (a / b).x;"
            ),
            "64-bit OpUDiv",
        );
    }

    #[test]
    fn folded_and_32_bit_division_form() {
        formed("", &format!("{OUT} = uint64_t(123) / uint64_t(3);"));
        formed(
            "",
            &format!("{OUT} = uint64_t(uint(data.x[0]) / uint(data.x[1]) + uint(data.x[2]) % 7u);"),
        );
    }

    #[test]
    fn a_constant_table_in_per_invocation_storage_is_refused() {
        let table = "const uint64_t t[4] = uint64_t[4](3, 5, 7, 11);";
        refused(
            "",
            &format!("{table} {OUT} = t[uint(data.x[0]) & 3u];"),
            "constant table",
        );
        let large = (0..256)
            .map(|value| (value * value + 3).to_string())
            .collect::<Vec<_>>();
        refused(
            "",
            &format!(
                "const uint64_t t[256] = uint64_t[256]({}); {OUT} = t[uint(data.x[0]) & 255u];",
                large.join(", ")
            ),
            "constant table",
        );
        refused(
            "",
            &format!(
                "const uint64_t t[2][2] = uint64_t[2][2](uint64_t[2](3, 5), uint64_t[2](7, 11)); uint i = uint(data.x[0]); {OUT} = t[i & 1u][(i >> 1) & 1u];"
            ),
            "constant table",
        );
        // Rows equal to each other are still tables.
        refused(
            "",
            &format!(
                "const uint64_t t[2][2] = uint64_t[2][2](uint64_t[2](3, 5), uint64_t[2](3, 5)); uint i = uint(data.x[0]); {OUT} = t[i & 1u][(i >> 1) & 1u];"
            ),
            "constant table",
        );
        refused(
            "",
            &format!("{table} uint64_t u[4] = t; {OUT} = u[uint(data.x[0]) & 3u];"),
            "constant table",
        );
        // A table passed to a function is copied into its parameter.
        refused(
            "const uint64_t T[4] = uint64_t[4](3, 5, 7, 11);\n\
             uint64_t pick(const uint64_t t[4], uint i) { return t[i]; }",
            &format!("{OUT} = pick(T, uint(data.x[0]) & 3u);"),
            "constant table",
        );
    }

    #[test]
    fn working_state_and_vectors_form() {
        formed(
            "",
            &format!("uint64_t t[4] = uint64_t[4](0, 0, 0, 0); t[uint(data.x[0]) & 3u] = data.x[1]; {OUT} = t[uint(data.x[2]) & 3u];"),
        );
        formed(
            "",
            &format!("uint64_t t[4] = uint64_t[4](7, 7, 7, 7); t[uint(data.x[1]) & 3u] = data.x[2]; {OUT} = t[uint(data.x[0]) & 3u];"),
        );
        formed(
            "",
            &format!("float t[8]; for (uint i = 0u; i < 8u; i++) t[i] = 0.0; t[uint(data.x[1]) & 7u] = 1.0; {OUT} = uint64_t(uint(t[uint(data.x[0]) & 7u]));"),
        );
        formed(
            "",
            &format!("uvec4 t = uvec4(0); t[uint(data.x[0]) & 3u] = uint(data.x[1]); {OUT} = t[uint(data.x[2]) & 3u];"),
        );
        formed(
            "",
            &format!("u64vec4 t = u64vec4(3, 5, 7, 11); {OUT} = t[uint(data.x[0]) & 3u];"),
        );
        // Constant indexing folds the table away.
        formed(
            "",
            &format!("const uint64_t t[4] = uint64_t[4](3, 5, 7, 11); {OUT} = t[2] + data.x[0];"),
        );
    }

    /// A splat whose equal elements are distinct constants is still a splat:
    /// equality is of values, not ids.
    #[test]
    fn splats_compare_by_value() {
        let module = form(
            "",
            &format!("uint64_t t[4] = uint64_t[4](7, 7, 7, 7); t[uint(data.x[1]) & 3u] = data.x[2]; {OUT} = t[uint(data.x[0]) & 3u];"),
        )
        .expect("a splat forms");
        // Give the composite's first element a fresh constant of equal value.
        let mut at = 5;
        let (mut seven, mut composite) = (None, None);
        while at < module.len() {
            let (words, opcode) = ((module[at] >> 16) as usize, module[at] & 0xffff);
            if opcode == 43 && module[at + 3] == 7 && words == 5 {
                seven = Some(at);
            }
            if opcode == 44 && seven.is_some_and(|seven| module[at + 3] == module[seven + 2]) {
                composite = Some(at);
            }
            at += words;
        }
        let (seven, composite) = (
            seven.expect("the constant 7"),
            composite.expect("the splat"),
        );
        let fresh = module[3];
        let mut patched = module.clone();
        patched[3] += 1;
        patched[composite + 3 + 1] = fresh;
        let copy = [
            module[seven],
            module[seven + 1],
            fresh,
            module[seven + 3],
            module[seven + 4],
        ];
        let after = seven + 5;
        patched.splice(after..after, copy);
        assert_eq!(seal::contract(&patched), Ok(vec![]));
        // An unequal element makes it a table.
        let mut unequal = patched.clone();
        unequal[after + 3] = 8;
        assert_eq!(seal::contract(&unequal).expect("parses").len(), 1);
    }

    #[test]
    fn a_float_converted_to_a_64_bit_integer_is_refused() {
        let value = "uintBitsToFloat(uint(data.x[0]))";
        refused("", &format!("{OUT} = uint64_t({value});"), "64-bit OpConvertFToU");
        refused(
            "",
            &format!("{OUT} = uint64_t(int64_t({value}));"),
            "64-bit OpConvertFToS",
        );
        refused(
            "",
            &format!("{OUT} = u64vec2({value}, 1.0).x;"),
            "64-bit OpConvertFToU",
        );
        formed("", &format!("{OUT} = uint64_t(uint({value}));"));
        formed("", &format!("{OUT} = uint64_t(int({value}));"));
    }

    const ACCUMULATOR: &str = "coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>";

    #[test]
    fn a_cooperative_matrix_constant_two_functions_read_is_refused() {
        let store = "coopMatStore(c, floats.x, 0, 16, gl_CooperativeMatrixLayoutRowMajor);";
        refused(
            &format!(
                "{ACCUMULATOR} zero_a() {{ return {ACCUMULATOR}(0.0); }}\n\
                 {ACCUMULATOR} zero_b() {{ return {ACCUMULATOR}(0.0); }}"
            ),
            &format!("{ACCUMULATOR} c = data.x[0] == 0ul ? zero_a() : zero_b(); {store}"),
            "cooperative-matrix constant",
        );
        // One function holds the constant; its callers read its result.
        formed(
            &format!(
                "{ACCUMULATOR} zero() {{ return {ACCUMULATOR}(0.0); }}\n\
                 {ACCUMULATOR} cleared() {{ return zero(); }}"
            ),
            &format!("{ACCUMULATOR} c = data.x[0] == 0ul ? zero() : cleared(); {store}"),
        );
    }

    #[test]
    fn a_64_bit_conditional_subtraction_is_a_select() {
        const CONSTRUCT: &str = "64-bit conditional subtraction";
        let operands = "uint64_t x = data.x[0], m = data.x[1];";
        let out = format!("{OUT} = x;");
        refused("", &format!("{operands} if (x >= m) x -= m; {out}"), CONSTRUCT);
        refused("", &format!("{operands} if (m <= x) x -= m; {out}"), CONSTRUCT);
        refused("", &format!("{operands} if (!(x < m)) x -= m; {out}"), CONSTRUCT);
        refused("", &format!("{operands} if (x < m) data.x[2] = 1ul; else x -= m; {out}"), CONSTRUCT);
        // `seismic_sqrt_rn`'s digit step: a subtrahend computed twice is one
        // value.
        refused(
            "",
            &format!("{operands} uint64_t r = data.x[2]; if (x >= r + m) x -= r + m; {out}"),
            CONSTRUCT,
        );
        // One a called function computes twice, each from its own read of
        // a parameter, is one value once the call is inlined.
        refused(REDUCE, &format!("{OUT} = reduce(data.x[0], data.x[1]);"), CONSTRUCT);
        // One a summarised function computes, called twice with one
        // argument, is one value in the copy the value rules read.
        refused(
            "uint64_t twice(uint64_t m) { return m * 2ul; }",
            &format!("{operands} if (x >= twice(m)) x -= twice(m); {out}"),
            CONSTRUCT,
        );
        refused(
            "",
            &format!("int64_t y = int64_t(data.x[0]), n = int64_t(data.x[1]); if (y > n) y -= n; {OUT} = uint64_t(y);"),
            CONSTRUCT,
        );
        // The select chooses between `m` and 0, not between `x` and `x - m`.
        formed("", &format!("{operands} x -= x >= m ? m : 0ul; {out}"));
        // A difference an arm only uses.
        formed("", &format!("{operands} if (x >= m) data.x[2] = x - m; {out}"));
        formed(
            "",
            &format!("uint x = uint(data.x[0]), m = uint(data.x[1]); if (x >= m) x -= m; {OUT} = uint64_t(x);"),
        );
    }

    /// A conditional subtraction whose subtrahend a function computes
    /// twice, each time from its own read of the parameter `m`.
    const REDUCE: &str = "uint64_t reduce(uint64_t x, uint64_t m) { if (x >= m * 2ul) x -= m * 2ul; return x; }";

    /// What a called function computes twice, the first computation
    /// dominating the second, is one id in the analysed copy: [`REDUCE`]'s
    /// two products of `m` are one. `reduce` is pure, so it stays one
    /// function, called, its parameters values, and is not inlined; the
    /// kernel that calls it is.
    #[test]
    fn a_value_a_summarised_function_computes_twice_is_one_id() {
        let cleaned = cleaned(&source(REDUCE, &format!("{OUT} = reduce(data.x[0], data.x[1]);")), "probe")
            .expect("compiles");
        let (joins, _) = uniformity::hardware_joins(&cleaned).expect("module");
        let Analysed { checked, numbered } = analysed(&cleaned, &joins).expect("analysed");
        let count = |module: &[u32], opcode: u32| {
            seal::instructions(module).expect("module").iter().filter(|instruction| instruction.opcode == opcode).count()
        };
        // `OpIMul`.
        assert_eq!(count(&cleaned, 132), 2);
        for module in [&checked, &numbered] {
            assert_eq!(count(module, 132), 1);
            // `OpFunction`: the entry point and `reduce`; `OpFunctionCall`:
            // the entry point's one call; no `OpFunctionParameter` is a
            // pointer, so no `OpLoad` is left in `reduce`.
            assert_eq!((count(module, 54), count(module, 57)), (2, 1));
        }
    }

    /// A pure function's call holds what its body returns of the call's
    /// arguments: a divergent argument steers control as the inlined body
    /// would, and the body's loops and selections count where the call is.
    #[test]
    fn a_summarised_call_steers_as_its_body_would() {
        let pick = "uint pick(uint x) { if (x > 3u) return x; return 7u; }";
        let store = "floats.x[gl_SubgroupID * 32u + gl_SubgroupInvocationID]";
        // A divergent argument makes the result divergent: a subgroup
        // operation under control it steers is refused; under a uniform
        // one's, it forms.
        refused(
            pick,
            &format!("if (pick(gl_SubgroupInvocationID) > 4u) {store} = subgroupAdd(1.0);"),
            "OpGroupNonUniformFAdd inside a divergent selection",
        );
        formed(pick, &format!("if (pick(gl_WorkGroupID.x) > 4u) {store} = subgroupAdd(1.0);"));
        // A loop the argument steers ends lane-varying at the call: a
        // subgroup operation after it needs maximal reconvergence.
        let steps = "uint steps(uint n) { uint s = 0u; for (uint i = 0u; i < n; ++i) s += i * i; return s; }";
        let after = |argument: &str| format!("{store} = float(subgroupAdd(steps({argument})));");
        refused(steps, &after("gl_SubgroupInvocationID"), "OpGroupNonUniformIAdd after a lane-varying loop");
        let maximal = seal::Environment { maximal_reconvergence: true, ..ENVIRONMENT };
        compile(&source(steps, &after("gl_SubgroupInvocationID")), "probe", maximal).expect("forms where declared");
        formed(steps, &after("gl_WorkGroupID.x"));
        // A loop of constant trips is not steered by a divergent argument
        // (the correctly rounded division's neighbour search).
        let nearest = "float nearest(float x) { float best = x; for (int s = -1; s <= 1; s += 2) { \
                       const float c = x + float(s); if (abs(c) < abs(best)) best = c; } return best; }";
        formed(nearest, &format!("{store} = subgroupAdd(nearest(floats.x[gl_SubgroupInvocationID]));"));
    }

    /// The calls left in the analysed copy of [`source`].
    fn calls(globals: &str, body: &str) -> usize {
        let cleaned = cleaned(&source(globals, body), "probe").expect("compiles");
        let (joins, _) = uniformity::hardware_joins(&cleaned).expect("module");
        let Analysed { checked, .. } = analysed(&cleaned, &joins).expect("analysed");
        seal::instructions(&checked).expect("module").iter().filter(|instruction| instruction.opcode == 57).count()
    }

    /// A function that reads workgroup or device memory, and writes none,
    /// is summarised, and its loads hold what the inlined body's would: a
    /// read of memory the launch writes is divergent; one of workgroup memory
    /// at a uniform address is uniform where a barrier orders the caller's
    /// stores before it, and divergent where one of them may race it.
    #[test]
    fn a_summarised_function_reads_memory_as_its_inlined_body_would() {
        let store = "floats.x[gl_SubgroupID * 32u + gl_SubgroupInvocationID]";
        let at = "float at(uint i) { return floats.x[i]; }";
        assert_eq!(calls(at, &format!("{store} = at(0u);")), 1);
        refused(at, &format!("if (at(0u) > 1.0) {store} = subgroupAdd(1.0);"), "inside a divergent selection");
        let shared = "shared float s[32]; float at(uint i) { return s[i]; }";
        let read = format!("if (at(0u) > 0.5) {store} = subgroupAdd(1.0);");
        formed(shared, &format!("s[gl_LocalInvocationIndex] = 1.0; barrier(); {read}"));
        refused(shared, &format!("s[gl_LocalInvocationIndex] = 1.0; {read}"), "inside a divergent selection");
    }

    /// A function is judged on what the constants its calls pass leave of
    /// it: a branch on a constant argument that stores to workgroup memory,
    /// which a call never takes, leaves the function summarised there.
    #[test]
    fn a_constant_argument_prunes_what_a_summarised_function_never_runs() {
        let pick = "shared float s[32]; \
                    float pick(const int kind, uint i) { if (kind == 1) { s[i] = 2.0; return 0.0; } return floats.x[i]; }";
        assert_eq!(calls(pick, "floats.x[gl_GlobalInvocationID.x] = pick(0, 3u);"), 1);
        assert_eq!(calls(pick, "floats.x[gl_GlobalInvocationID.x] = pick(1, 3u);"), 0);
    }

    /// A summary only accepts: where the check with summaries refuses, the
    /// check with every call inlined decides. Here the body's phi merges two
    /// arguments that are one value only through the call (`f(x, x)`), so
    /// with summaries the result is divergent under the body's divergent
    /// selection; inlined, the phi copies `x`, uniform, and the module forms.
    #[test]
    fn a_refusal_with_summaries_is_decided_inlined() {
        let either = "uint either(uint a, uint b, bool c) { uint r; if (c) r = a; else r = b; return r; }";
        let store = "floats.x[gl_SubgroupID * 32u + gl_SubgroupInvocationID]";
        let body = format!(
            "if (either(gl_WorkGroupID.x, gl_WorkGroupID.x, gl_SubgroupInvocationID > 3u) > 4u) {store} = subgroupAdd(1.0);"
        );
        let cleaned = cleaned(&source(either, &body), "probe").expect("compiles");
        let (joins, _) = uniformity::hardware_joins(&cleaned).expect("module");
        let summarised = analysed(&cleaned, &joins).expect("analysed").checked;
        let refusal = uniformity::check(&summarised, false).expect("module").violations;
        assert!(!refusal.is_empty(), "the summary over-approximates the phi");
        let (findings, _) = execution_model(&cleaned, &joins, summarised, false).expect("checked");
        assert!(findings.violations.is_empty(), "{:?}", findings.violations);
        formed(either, &body);
    }

    /// Workgroup memory is followed by byte where an access's address is a
    /// constant offset: invocation 0's store to word 1 does not race every
    /// invocation's read of word 0, which steers a loop or selection holding
    /// a barrier; a store that may touch word 0 does: to word 0 itself, at a
    /// variable offset, or to word 0 beside word 1.
    #[test]
    fn a_store_races_only_reads_of_the_words_it_may_touch() {
        let words = "shared uint w[4];";
        let steered = |store: &str, steer: &str| {
            format!("if (gl_LocalInvocationIndex == 0u) w[0] = 3u; barrier(); if (gl_LocalInvocationIndex == 0u) {{ {store} }} {steer}")
        };
        let looped = "for (uint i = 0u; i < w[0]; ++i) barrier();";
        let selected = "if (w[0] > 2u) barrier();";
        formed(words, &steered("w[1] = 7u;", looped));
        formed(words, &steered("w[1] = 7u;", selected));
        refused(words, &steered("w[0] = 7u;", looped), "OpControlBarrier inside a lane-varying loop");
        refused(words, &steered("w[0] = 7u;", selected), "OpControlBarrier inside a divergent selection");
        refused(words, &steered("w[gl_WorkGroupID.x % 4u] = 7u;", looped), "OpControlBarrier inside a lane-varying loop");
        refused(words, &steered("w[1] = 7u; w[0] = 5u;", looped), "OpControlBarrier inside a lane-varying loop");
    }

    /// A store in one way of a branch the whole workgroup takes alike does
    /// not race a read only the other way reaches in the interval: here the
    /// store's way crosses a barrier before rejoining, so no invocation is
    /// at both. The store races the read where its way reaches the read
    /// without a barrier, and where the branch may part the workgroup (its
    /// condition read beside a store).
    #[test]
    fn a_branch_the_workgroup_takes_alike_parts_its_ways_stores_from_the_others_reads() {
        let words = "shared uint w[4];";
        let parted = |before: &str, way: &str| {
            format!(
                "if (gl_LocalInvocationIndex == 0u) w[1] = 0u; barrier(); {before} \
                 if (w[1] == 0u) {{ if (gl_LocalInvocationIndex == 0u) w[0] = 3u; {way} }} \
                 if (w[0] > 2u) barrier();"
            )
        };
        formed(words, &parted("", "barrier();"));
        refused(words, &parted("", ""), "OpControlBarrier inside a divergent selection");
        refused(
            words,
            &parted("if (gl_LocalInvocationIndex == 1u) w[1] = 5u;", "barrier();"),
            "OpControlBarrier inside a divergent selection",
        );
    }

    /// A subgroup barrier after a lane-varying loop holds its whole subgroup
    /// only where the module declares maximal reconvergence: the check
    /// accepts it only when told the module does, and then says the module
    /// relies on it, so the seal declares it. Inside the loop it is refused
    /// either way. A workgroup barrier there keeps its own rule: legal where
    /// every invocation of the workgroup reaches it, in either mode, and
    /// relying on no reconvergence.
    #[test]
    fn a_subgroup_barrier_after_a_lane_varying_loop_needs_maximal_reconvergence() {
        let looped = |inside: &str, after: &str| {
            format!(
                "float acc = 0.0; for (uint i = gl_SubgroupInvocationID; i < 100u; i += 32u) {{ acc += floats.x[i]; {inside} }} \
                 {after} floats.x[gl_SubgroupID * 32u + gl_SubgroupInvocationID] = acc;"
            )
        };
        let findings = |body: &str, maximal_reconvergence: bool| {
            let cleaned = cleaned(&source("", body), "probe").expect("compiles");
            let (joins, _) = uniformity::hardware_joins(&cleaned).expect("module");
            uniformity::check(&analysed(&cleaned, &joins).expect("analysed").checked, maximal_reconvergence)
                .expect("module")
        };
        let after = looped("", "subgroupBarrier();");
        let relying = findings(&after, true);
        assert!(relying.violations.is_empty() && relying.relies_on_maximal_reconvergence, "{relying:?}");
        let refusal = findings(&after, false).violations;
        assert!(refusal.iter().any(|violation| violation.0.contains("OpControlBarrier of a subgroup after a lane-varying loop")), "{refusal:?}");
        refused("", &after, "OpControlBarrier of a subgroup after a lane-varying loop");
        let maximal = seal::Environment { maximal_reconvergence: true, ..ENVIRONMENT };
        compile(&source("", &after), "probe", maximal).expect("forms where declared");
        let inside = looped("subgroupBarrier();", "");
        for maximal_reconvergence in [false, true] {
            let refusal = findings(&inside, maximal_reconvergence).violations;
            assert!(refusal.iter().any(|violation| violation.0.contains("OpControlBarrier inside a lane-varying loop")), "{refusal:?}");
        }
        let workgroup = looped("", "barrier();");
        for maximal_reconvergence in [false, true] {
            let legal = findings(&workgroup, maximal_reconvergence);
            assert!(legal.violations.is_empty() && !legal.relies_on_maximal_reconvergence, "{legal:?}");
        }
    }

    #[test]
    fn a_launch_reading_its_subgroups_through_a_join_holds_whole_subgroups() {
        let join = "bool seismic_hardware_any(const bool value) { return value; }";
        let body = "if (seismic_hardware_any(gl_WorkGroupID.x > 3u)) data.x[gl_GlobalInvocationID.x] = 1ul;";
        let launch = |x: u32| ProgramEntry { symbol: "probe".into(), group_size: Some([x, 1, 1]), constants: Vec::new() };
        // The module shipped for 32 lanes reads no subgroups, but a 64-lane
        // device's subgroup vote does.
        let module = super::form(&source(join, body), &launch(64), ENVIRONMENT).expect("formed");
        assert!(!uniformity::reads_subgroups(&module).expect("module"));
        match super::form(&source(join, body), &launch(32), ENVIRONMENT) {
            Err(NativeCompilationError::ToolchainFailure(message)) => {
                assert!(message.contains("not a multiple of 64"), "{message}")
            }
            other => panic!("expected the launch refused, got {other:?}"),
        }
        super::form(&source("", "data.x[gl_GlobalInvocationID.x] = 1ul;"), &launch(32), ENVIRONMENT).expect("formed");
    }

    /// A lane-strided loop (`seismic_strided`): the plain loop, each lane
    /// leaving at its own bound, then a subgroup reduction; and the rounds
    /// form, whose trip count is uniform and whose bound is a guard inside.
    fn strided(plain: bool) -> String {
        let end = "gl_NumWorkGroups.x * 7u";
        let head = if plain {
            format!("for (uint i = gl_SubgroupInvocationID; i < {end}; i += 32u)")
        } else {
            format!("for (uint r = 0u, i = gl_SubgroupInvocationID; r < {end}; r += 32u, i += 32u) if (i < {end})")
        };
        format!(
            "float acc = 0.0; {head} acc += floats.x[i]; \
             data.x[gl_SubgroupID * 32u + gl_SubgroupInvocationID] = uint64_t(floatBitsToUint(subgroupAdd(acc)));"
        )
    }

    /// A subgroup operation after a lane-varying loop forms only for a
    /// module that declares maximal reconvergence, and the check says it
    /// relies on it; the rounds form forms either way and relies on none.
    #[test]
    fn a_subgroup_operation_after_a_lane_varying_loop_needs_maximal_reconvergence() {
        let maximal = seal::Environment { maximal_reconvergence: true, ..ENVIRONMENT };
        let findings = |plain: bool, maximal_reconvergence: bool| {
            let cleaned = cleaned(&source("", &strided(plain)), "probe").expect("compiles");
            let (joins, _) = uniformity::hardware_joins(&cleaned).expect("module");
            uniformity::check(&analysed(&cleaned, &joins).expect("analysed").checked, maximal_reconvergence)
                .expect("module")
        };
        compile(&source("", &strided(true)), "probe", maximal).expect("the plain loop forms where declared");
        refused("", &strided(true), "OpGroupNonUniformFAdd after a lane-varying loop");
        let relying = findings(true, true);
        assert!(relying.violations.is_empty() && relying.relies_on_maximal_reconvergence, "{relying:?}");
        for maximal_reconvergence in [false, true] {
            let rounds = findings(false, maximal_reconvergence);
            assert!(rounds.violations.is_empty() && !rounds.relies_on_maximal_reconvergence, "{rounds:?}");
        }
        compile(&source("", &strided(false)), "probe", maximal).expect("the rounds form forms where declared");
        formed("", &strided(false));
    }

    /// A module declaring `MaximallyReconvergesKHR` merges early returns only
    /// when `merge_maximal_reconvergence_returns` is set
    /// (`vk::DriverId::AMD_PROPRIETARY`); when false, the shipped SPIR-V is
    /// bit-for-bit identical to the sealed module (early returns preserved and
    /// no synthetic `OpLoopMerge` added).
    #[test]
    fn a_module_with_maximal_reconvergence_merges_early_returns() {
        const OP_FUNCTION: u32 = 54;
        const OP_FUNCTION_END: u32 = 56;
        const OP_RETURN: u32 = 253;
        const OP_RETURN_VALUE: u32 = 254;
        let max_returns = |module: &[u32]| {
            let (mut current, mut max) = (0usize, 0usize);
            for instruction in seal::instructions(module).expect("valid module") {
                match instruction.opcode {
                    OP_FUNCTION => current = 0,
                    OP_RETURN | OP_RETURN_VALUE => current += 1,
                    OP_FUNCTION_END => max = max.max(current),
                    _ => {}
                }
            }
            max
        };
        let helper = "void maybe_store(uint x) { if (x == 0u) return; data.x[x] = 1ul; }";
        let body = format!("maybe_store(gl_WorkGroupID.x); {}", strided(true));
        let glsl = source(helper, &body);
        let merged_env = seal::Environment {
            maximal_reconvergence: true,
            merge_maximal_reconvergence_returns: true,
            ..ENVIRONMENT
        };
        let merged = compile(&glsl, "probe", merged_env).expect("compiles");
        assert!(
            max_returns(&merged) <= 1,
            "expected at most one return per function when merging returns, found {}",
            max_returns(&merged)
        );
        let unmerged_env = seal::Environment {
            maximal_reconvergence: true,
            merge_maximal_reconvergence_returns: false,
            ..ENVIRONMENT
        };
        let unmerged = compile(&glsl, "probe", unmerged_env).expect("compiles");
        assert!(
            max_returns(&unmerged) > 1,
            "expected early returns preserved when merge_maximal_reconvergence_returns is false, found {}",
            max_returns(&unmerged)
        );
        // Without the workaround, `shipped()` must not rewrite the sealed SPIR-V at all.
        let cleaned = cleaned(&glsl, "probe").expect("cleaned");
        let sealed = seal::seal(&cleaned, unmerged_env, false, true).expect("sealed");
        assert_eq!(
            unmerged, sealed,
            "expected bit-for-bit identical SPIR-V when merge_maximal_reconvergence_returns is false"
        );
    }

    /// Helper calls are inlined into `main` only when `inline_calls` is set
    /// (`vk::DriverId::MESA_RADV`); when false, the shipped SPIR-V is
    /// bit-for-bit identical to the sealed module.
    #[test]
    fn a_module_inlines_calls_when_inline_calls_is_enabled() {
        const OP_FUNCTION_CALL: u32 = 57;
        let calls = |module: &[u32]| {
            seal::instructions(module)
                .expect("valid module")
                .into_iter()
                .filter(|instruction| instruction.opcode == OP_FUNCTION_CALL)
                .count()
        };
        let helper = "uint64_t helper(uint x) { return uint64_t(x) + 1ul; }";
        let glsl = source(helper, "data.x[gl_WorkGroupID.x] = helper(gl_WorkGroupID.x);");
        let inlined_env = seal::Environment {
            inline_calls: seal::InlineCalls::InlineAndOptimize,
            ..ENVIRONMENT
        };
        let inlined = compile(&glsl, "probe", inlined_env).expect("compiles");
        assert_eq!(
            calls(&inlined),
            0,
            "expected helper calls inlined when inline_calls is true"
        );
        let plain = compile(&glsl, "probe", ENVIRONMENT).expect("compiles");
        assert!(
            calls(&plain) > 0,
            "expected helper calls preserved when inline_calls is false"
        );
    }

    /// Statically-dead branches (such as `if (ATTENTION_FRESH)` when `F == 0`)
    /// are pruned universally in `clean()` along with any barriers inside them
    /// and any helper functions reachable only through them (Issues #355, #832),
    /// while `MergeReturn` still runs only when `merge_maximal_reconvergence_returns`
    /// is enabled so non-AMD targets remain bit-for-bit identical to their sealed
    /// module.
    #[test]
    fn a_module_with_merge_returns_prunes_dead_branch_and_dead_helpers() {
        const OP_FUNCTION: u32 = 54;
        const OP_CONTROL_BARRIER: u32 = 224;
        let count_op = |module: &[u32], opcode: u32| {
            seal::instructions(module)
                .expect("valid module")
                .into_iter()
                .filter(|instruction| instruction.opcode == opcode)
                .count()
        };
        let helper = "void dead_fresh(uint x) { data.x[x] = 42ul; }";
        let body = format!(
            "if (uint64_t(0ul) != 0ul) {{ subgroupBarrier(); dead_fresh(gl_WorkGroupID.x); }} {}",
            strided(true)
        );
        let glsl = source(helper, &body);
        let merged_env = seal::Environment {
            maximal_reconvergence: true,
            merge_maximal_reconvergence_returns: true,
            ..ENVIRONMENT
        };
        let merged = compile(&glsl, "probe", merged_env).expect("compiles");
        let unmerged_env = seal::Environment {
            maximal_reconvergence: true,
            merge_maximal_reconvergence_returns: false,
            ..ENVIRONMENT
        };
        let unmerged = compile(&glsl, "probe", unmerged_env).expect("compiles");
        assert_eq!(
            count_op(&merged, OP_CONTROL_BARRIER),
            0,
            "dead branch subgroupBarrier() should be pruned when merge_maximal_reconvergence_returns is true"
        );
        assert_eq!(
            count_op(&unmerged, OP_CONTROL_BARRIER),
            0,
            "dead branch subgroupBarrier() should also be pruned in clean() when merge_maximal_reconvergence_returns is false"
        );
        // `source()` defines `main` calling `probe`, plus `dead_fresh`;
        // `dead_fresh` must be eliminated universally once its dead branch is pruned.
        assert_eq!(count_op(&unmerged, OP_FUNCTION), 2);
        assert_eq!(
            count_op(&merged, OP_FUNCTION),
            2,
            "helper reachable only from dead branch should be eliminated"
        );
        let cleaned = cleaned(&glsl, "probe").expect("cleaned");
        let sealed = seal::seal(&cleaned, unmerged_env, false, true).expect("sealed");
        assert_eq!(
            unmerged, sealed,
            "expected bit-for-bit identical SPIR-V when merge_maximal_reconvergence_returns is false"
        );
    }

    /// Under `inline_calls` (`vk::DriverId::MESA_RADV`) with
    /// `merge_maximal_reconvergence_returns: false`, helper functions containing
    /// early returns (or returns inside loops) must still be inlined cleanly
    /// without hitting SPIRV-Tools' `InlinePass` early-return failure/warning
    /// path, while modules whose called helpers have no early returns avoid
    /// running `MergeReturn`.
    #[test]
    fn a_module_inlines_early_return_helpers_when_inline_calls_is_enabled() {
        const OP_FUNCTION_CALL: u32 = 57;
        const OP_LOOP_MERGE: u32 = 246;
        let count_op = |module: &[u32], opcode: u32| {
            seal::instructions(module)
                .expect("valid module")
                .into_iter()
                .filter(|instruction| instruction.opcode == opcode)
                .count()
        };

        // 1. Called helpers with early return and return-in-loop: must inline
        // completely (0 OpFunctionCall) when inline_calls is enabled, even with
        // merge_maximal_reconvergence_returns: false.
        let helpers = "\
            uint64_t early_helper(uint x) { if (x == 0u) return 0ul; return uint64_t(x) + 1ul; }\n\
            uint64_t loop_helper(uint n) { for (uint i = 0u; i < n; ++i) { if (i == 3u) return uint64_t(i); } return uint64_t(n); }";
        let glsl = source(
            helpers,
            "uint x = gl_WorkGroupID.x; data.x[x] = early_helper(x) + loop_helper(x);",
        );
        let radv_env = seal::Environment {
            inline_calls: seal::InlineCalls::InlineAndOptimize,
            merge_maximal_reconvergence_returns: false,
            ..ENVIRONMENT
        };
        let inlined = compile(&glsl, "probe", radv_env).expect("compiles");
        assert_eq!(
            count_op(&inlined, OP_FUNCTION_CALL),
            0,
            "expected early-return and loop-return helper calls to be inlined when inline_calls is true"
        );
        // Without inline_calls (e.g. NVIDIA / AMD_OPEN_SOURCE), SPIR-V stays
        // bit-for-bit identical to the sealed module.
        let plain = compile(&glsl, "probe", ENVIRONMENT).expect("compiles");
        let cleaned_plain = cleaned(&glsl, "probe").expect("cleaned");
        let sealed_plain = seal::seal(&cleaned_plain, ENVIRONMENT, false, false).expect("sealed");
        assert_eq!(
            plain, sealed_plain,
            "expected bit-for-bit identical SPIR-V when inline_calls and merge_maximal_reconvergence_returns are false"
        );

        // 2. Module with single-return helper and no loops: inline_calls must
        // inline without running MergeReturn (so no synthetic OpLoopMerge is
        // introduced).
        let simple_helper = "uint64_t simple(uint x) { uint64_t r = 0ul; if (x != 0u) { r = uint64_t(x) + 1ul; } return r; }";
        let simple_glsl = source(
            simple_helper,
            "data.x[gl_WorkGroupID.x] = simple(gl_WorkGroupID.x);",
        );
        let simple_inlined = compile(&simple_glsl, "probe", radv_env).expect("compiles");
        assert_eq!(
            count_op(&simple_inlined, OP_FUNCTION_CALL),
            0,
            "expected simple helper calls to be inlined when inline_calls is true"
        );
        assert_eq!(
            count_op(&simple_inlined, OP_LOOP_MERGE),
            0,
            "expected no synthetic OpLoopMerge when no called helper has an early return"
        );
    }

    /// A shader declaring top-level `#pragma seismic_inline_calls` inlines all
    /// helper calls (including early-return helpers) even when the device
    /// environment has `inline_calls: false` (e.g. `AMD_PROPRIETARY`), while
    /// shaders without the pragma (or with it commented out) keep their calls
    /// untouched.
    #[test]
    fn a_shader_with_inline_calls_pragma_inlines_when_env_inline_calls_is_false() {
        const OP_FUNCTION_CALL: u32 = 57;
        let calls = |module: &[u32]| {
            seal::instructions(module)
                .expect("valid module")
                .into_iter()
                .filter(|instruction| instruction.opcode == OP_FUNCTION_CALL)
                .count()
        };
        let helper = "uint64_t early_helper(uint x) { if (x == 0u) return 0ul; return uint64_t(x) + 1ul; }";
        let body = "data.x[gl_WorkGroupID.x] = early_helper(gl_WorkGroupID.x);";
        let amd_env = seal::Environment {
            maximal_reconvergence: true,
            merge_maximal_reconvergence_returns: true,
            inline_calls: seal::InlineCalls::None,
            ..ENVIRONMENT
        };

        let with_pragma = source(&format!("{INLINE_CALLS_PRAGMA}\n{helper}"), body);
        let inlined = compile(&with_pragma, "probe", amd_env).expect("compiles with pragma");
        validate(&inlined).expect("valid SPIR-V");
        assert_eq!(
            calls(&inlined),
            0,
            "expected `#pragma seismic_inline_calls` to inline all helper calls even when env.inline_calls is false"
        );

        let commented_pragma = source(&format!("// {INLINE_CALLS_PRAGMA}\n{helper}"), body);
        let kept = compile(&commented_pragma, "probe", amd_env).expect("compiles with commented pragma");
        assert!(
            calls(&kept) > 0,
            "commented pragma must not trigger call inlining when env.inline_calls is false"
        );
    }

    /// Under `merge_maximal_reconvergence_returns: true` (`AMD_PROPRIETARY` LLPC)
    /// with `inline_calls: false`, even modules that do NOT declare
    /// `MaximallyReconvergesKHR` prune dead branches, drop dead helpers, and
    /// merge early returns in helpers, while `merge_maximal_reconvergence_returns: false`
    /// keeps shipped SPIR-V bit-for-bit identical to the sealed module (#716).
    #[test]
    fn non_maximal_reconvergence_module_prunes_dead_branches_under_merge_returns() {
        const OP_FUNCTION: u32 = 54;
        const OP_FUNCTION_END: u32 = 56;
        const OP_RETURN: u32 = 253;
        const OP_RETURN_VALUE: u32 = 254;
        let max_returns = |module: &[u32]| {
            let (mut current, mut max) = (0usize, 0usize);
            for instruction in seal::instructions(module).expect("valid module") {
                match instruction.opcode {
                    OP_FUNCTION => current = 0,
                    OP_RETURN | OP_RETURN_VALUE => current += 1,
                    OP_FUNCTION_END => max = max.max(current),
                    _ => {}
                }
            }
            max
        };
        let fn_count = |module: &[u32]| {
            seal::instructions(module)
                .expect("valid module")
                .into_iter()
                .filter(|instruction| instruction.opcode == OP_FUNCTION)
                .count()
        };
        let helpers = "\
            uint64_t live_early(uint x) { if (x == 0u) return 0ul; return uint64_t(x) + 1ul; }\n\
            void dead_only(uint x) { data.x[x] = 99ul; }";
        let body = "if (uint(0u) != 0u) { dead_only(gl_WorkGroupID.x); } data.x[gl_WorkGroupID.x] = live_early(gl_WorkGroupID.x);";
        let glsl = source(helpers, body);

        let amd_env = seal::Environment {
            maximal_reconvergence: true,
            merge_maximal_reconvergence_returns: true,
            inline_calls: seal::InlineCalls::None,
            ..ENVIRONMENT
        };
        let amd = compile(&glsl, "probe", amd_env).expect("compiles for AMD LLPC");
        validate(&amd).expect("valid SPIR-V");
        assert!(
            max_returns(&amd) <= 1,
            "expected early returns merged in non-MR AMD LLPC module, found {}",
            max_returns(&amd)
        );
        assert_eq!(
            fn_count(&amd),
            3,
            "expected dead_only helper pruned (main + probe + live_early = 3)"
        );

        let plain = compile(&glsl, "probe", ENVIRONMENT).expect("compiles for default env");
        let cleaned_plain = cleaned(&glsl, "probe").expect("cleaned");
        let sealed_plain = seal::seal(&cleaned_plain, ENVIRONMENT, false, false).expect("sealed");
        assert_eq!(
            plain, sealed_plain,
            "expected bit-for-bit identical SPIR-V when merge_maximal_reconvergence_returns is false"
        );
    }

    /// Shaders opting into `#pragma use_vulkan_memory_model` compile to valid
    /// `OpMemoryModel PhysicalStorageBuffer64 Vulkan` SPIR-V (`spirv-val`
    /// clean) with `VulkanMemoryModel` + `VulkanMemoryModelDeviceScope`,
    /// explicit `MakeAvailable`/`MakeVisible` device barriers, `Acquire` atomic
    /// loads, and `NonPrivatePointer` + `MakePointerAvailable`/`Visible` on
    /// `coherent` buffer references — across default, `AMD_PROPRIETARY`
    /// (`merge_maximal_reconvergence_returns: true`), and `MESA_RADV`
    /// (`inline_calls: true`) environments.
    #[test]
    fn vulkan_memory_model_compiles_validates_and_forms_across_driver_modes() {
        const OP_CAPABILITY: u32 = 17;
        const OP_MEMORY_MODEL: u32 = 14;
        const CAP_VULKAN_MEMORY_MODEL: u32 = 5345;
        const CAP_VULKAN_MEMORY_MODEL_DEVICE_SCOPE: u32 = 5346;
        const ADDRESSING_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
        const MEMORY_MODEL_VULKAN: u32 = 3;

        let glsl = "\
#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shared_memory_block : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#pragma use_vulkan_memory_model
layout(local_size_x = 64) in;
layout(push_constant, scalar) uniform push_t { uint64_t a; uint64_t b; };
layout(buffer_reference, scalar, buffer_reference_align = 2) coherent buffer coh_u16 { uint16_t v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent volatile buffer cv_u32 { uint v; };
shared s_t { uint s[64]; };
bool arrive_last(const uint64_t counter, const uint expected) {
    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
        gl_SemanticsRelease | gl_SemanticsMakeAvailable);
    barrier();
    if (gl_LocalInvocationIndex == 0u) {
        const uint ticket = atomicAdd(cv_u32(counter).v, 1u,
            gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease);
        const bool is_last = (ticket == expected - 1u);
        if (is_last) {
            atomicStore(cv_u32(counter).v, 0u,
                gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsRelease);
        }
        s[0] = is_last ? 1u : 0u;
    }
    memoryBarrierShared();
    barrier();
    const bool is_last = (s[0] != 0u);
    if (is_last) {
        memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
            gl_SemanticsAcquire | gl_SemanticsMakeVisible);
    }
    return is_last;
}
void probe() {
    coh_u16(a + uint64_t(gl_LocalInvocationIndex) * 2ul).v = uint16_t(gl_LocalInvocationIndex);
    if (!arrive_last(b, 4u))
        return;
    const uint observed = atomicLoad(cv_u32(b + 4ul).v,
        gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquire);
    const uint16_t val = coh_u16(a + uint64_t(gl_LocalInvocationIndex) * 2ul).v;
    coh_u16(a + uint64_t(gl_LocalInvocationIndex) * 2ul).v = uint16_t(uint(val) + observed);
}
void main() { SEISMIC_KERNEL(); }
";
        let envs = [
            ("default", ENVIRONMENT),
            (
                "AMD_PROPRIETARY",
                seal::Environment {
                    maximal_reconvergence: true,
                    merge_maximal_reconvergence_returns: true,
                    inline_calls: seal::InlineCalls::None,
                    ..ENVIRONMENT
                },
            ),
            (
                "MESA_RADV",
                seal::Environment {
                    maximal_reconvergence: true,
                    merge_maximal_reconvergence_returns: false,
                    inline_calls: seal::InlineCalls::InlineAndOptimize,
                    ..ENVIRONMENT
                },
            ),
            (
                "QUALCOMM_PROPRIETARY",
                seal::Environment {
                    maximal_reconvergence: true,
                    merge_maximal_reconvergence_returns: true,
                    inline_calls: seal::InlineCalls::InlineOnly,
                    ..ENVIRONMENT
                },
            ),
        ];
        for (name, env) in envs {
            let module = compile(glsl, "probe", env)
                .unwrap_or_else(|error| panic!("{name} VMM formation failed: {error}"));
            validate(&module)
                .unwrap_or_else(|error| panic!("{name} shipped SPIR-V failed spirv-val: {error}"));
            let instructions = seal::instructions(&module).expect("valid module");
            let words_of = |instruction: &seal::Instruction| {
                &module[instruction.start..instruction.start + instruction.words]
            };
            assert!(
                instructions.iter().any(|i| {
                    i.opcode == OP_CAPABILITY && words_of(i)[1] == CAP_VULKAN_MEMORY_MODEL
                }),
                "{name}: missing OpCapability VulkanMemoryModel"
            );
            assert!(
                instructions.iter().any(|i| {
                    i.opcode == OP_CAPABILITY
                        && words_of(i)[1] == CAP_VULKAN_MEMORY_MODEL_DEVICE_SCOPE
                }),
                "{name}: missing OpCapability VulkanMemoryModelDeviceScope"
            );
            assert!(
                instructions.iter().any(|i| {
                    i.opcode == OP_MEMORY_MODEL
                        && words_of(i)[1] == ADDRESSING_PHYSICAL_STORAGE_BUFFER_64
                        && words_of(i)[2] == MEMORY_MODEL_VULKAN
                }),
                "{name}: expected OpMemoryModel PhysicalStorageBuffer64 Vulkan"
            );
            let dis = assembly(&module).expect("disassemble");
            assert!(
                dis.contains("MakePointerAvailable|NonPrivatePointer"),
                "{name}: expected coherent store to emit MakePointerAvailable|NonPrivatePointer"
            );
            assert!(
                dis.contains("MakePointerVisible|NonPrivatePointer"),
                "{name}: expected coherent load to emit MakePointerVisible|NonPrivatePointer"
            );
        }
    }

    /// Regression for Issue #355: `CAPTURE_STATISTICS_KHR` must be opt-in
    /// (`MAGNITUDE_PIPELINE_STATISTICS`) so normal model loads and assessments
    /// never trigger the AMDVLK/LLPC `0xC0000005` crash inside
    /// `vkCreateComputePipelines`, while explicit capture (probes / opt-in)
    /// sets the flag when the device supports executable properties.
    #[test]
    fn pipeline_statistics_capture_is_opt_in() {
        assert_eq!(
            pipeline_create_flags(true, false),
            vk::PipelineCreateFlags::empty(),
            "default pipeline creation must not set CAPTURE_STATISTICS_KHR"
        );
        assert_eq!(
            pipeline_create_flags(false, true),
            vk::PipelineCreateFlags::empty(),
            "devices without executable properties must not set CAPTURE_STATISTICS_KHR"
        );
        assert_eq!(
            pipeline_create_flags(true, true),
            vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR,
            "explicit opt-in on capable devices must set CAPTURE_STATISTICS_KHR"
        );
        assert_eq!(
            pipeline_create_flags(false, false),
            vk::PipelineCreateFlags::empty()
        );
    }

    /// Regression for Issue #653: Vulkan formation must reject any GLSL shader
    /// whose SPIR-V declares `OpCapability WorkgroupMemoryExplicitLayout8BitAccessKHR`
    /// (`4429`) while accepting base, 16-bit, and scalar explicit-layout shared
    /// blocks without emitting that capability.
    #[test]
    fn formation_forbids_8bit_explicit_workgroup_layout_and_allows_16_and_32bit() {
        const OP_CAPABILITY: u32 = 17;
        let shader_for = |elem: &str| {
            format!(
                "\
#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shared_memory_block : require
layout(local_size_x = 32) in;
layout(push_constant, scalar) uniform push_t {{ uint64_t a; }};
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer out_u32 {{ uint v[]; }};
shared s_t {{ {elem} s[32]; }};
void probe() {{
    const uint i = gl_LocalInvocationIndex;
    s[i] = {elem}(i);
    barrier();
    out_u32(a).v[i] = uint(s[31u - i]);
}}
void main() {{ SEISMIC_KERNEL(); }}
"
            )
        };

        let rejected = compile(&shader_for("uint8_t"), "probe", ENVIRONMENT)
            .expect_err("uint8_t explicit-layout shared block must fail the Vulkan contract");
        let message = rejected.to_string();
        assert!(
            message.contains("WorkgroupMemoryExplicitLayout8BitAccessKHR"),
            "expected WorkgroupMemoryExplicitLayout8BitAccessKHR violation, got: {message}"
        );

        for elem in ["uint16_t", "uint"] {
            let module = compile(&shader_for(elem), "probe", ENVIRONMENT)
                .unwrap_or_else(|error| panic!("{elem} explicit-layout shared block failed: {error}"));
            validate(&module)
                .unwrap_or_else(|error| panic!("{elem} module failed spirv-val: {error}"));
            let instructions = seal::instructions(&module).expect("valid module");
            assert!(
                !instructions.iter().any(|i| {
                    i.opcode == OP_CAPABILITY
                        && module[i.start + 1]
                            == seal::CAPABILITY_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_8_BIT_ACCESS
                }),
                "{elem} module must not emit OpCapability WorkgroupMemoryExplicitLayout8BitAccessKHR"
            );
        }
    }

    /// Regression for Issue #891: `compile` must refuse any shader that emits
    /// `OpCapability Int64Atomics` (e.g. 64-bit `atomicLoad`/`atomicStore` on
    /// a buffer reference), while allowing `devicecoherent uint64_t` loads and
    /// stores paired with Device-scope buffer memory barriers.
    #[test]
    fn compile_forbids_int64_atomics() {
        const OP_CAPABILITY: u32 = 17;
        let atomic_shader = "\
#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_atomic_int64 : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
layout(local_size_x = 32) in;
layout(push_constant, scalar) uniform push_t { uint64_t a; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer pair_t { devicecoherent uint64_t v; };
void probe() {
    uint64_t x = atomicLoad(pair_t(a).v, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquire);
    atomicStore(pair_t(a + 8ul).v, x, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsRelease);
}
void main() { SEISMIC_KERNEL(); }
";
        let rejected = compile(atomic_shader, "probe", ENVIRONMENT)
            .expect_err("64-bit buffer atomics must fail the Vulkan contract");
        let message = rejected.to_string();
        assert!(
            message.contains("Int64Atomics"),
            "expected Int64Atomics violation, got: {message}"
        );

        let fence_shader = "\
#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
layout(local_size_x = 32) in;
layout(push_constant, scalar) uniform push_t { uint64_t a; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer pair_t { devicecoherent uint64_t v; };
void probe() {
    uint64_t x = pair_t(a).v;
    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer,
        gl_SemanticsAcquireRelease | gl_SemanticsMakeAvailable | gl_SemanticsMakeVisible);
    pair_t(a + 8ul).v = x;
}
void main() { SEISMIC_KERNEL(); }
";
        let module = compile(fence_shader, "probe", ENVIRONMENT)
            .expect("devicecoherent uint64_t + device-scope memoryBarrier must compile cleanly");
        validate(&module).expect("devicecoherent uint64_t module must pass spirv-val");
        let instructions = seal::instructions(&module).expect("valid module");
        assert!(
            !instructions.iter().any(|i| {
                i.opcode == OP_CAPABILITY && module[i.start + 1] == seal::CAPABILITY_INT64_ATOMICS
            }),
            "devicecoherent uint64_t module must not emit OpCapability Int64Atomics"
        );
    }

    /// Regression for Issue #688: when BOTH `inline_calls` and
    /// `merge_maximal_reconvergence_returns` are enabled (`QUALCOMM_PROPRIETARY`),
    /// `DeadBranchElim` + `MergeReturn` + `InlineExhaustive` +
    /// `EliminateDeadFunctions` + `DeadBranchElim` + `AggressiveDCE` compose
    /// cleanly to produce `spirv-val`-valid SPIR-V with zero `OpFunctionCall`
    /// instructions and a single merged return in the entry point (even when
    /// both `main`/entry and helpers contain early returns and returns inside
    /// loops under `MaximallyReconvergesKHR`).
    #[test]
    fn combined_inline_calls_and_merge_returns_produces_single_return_inlined_spirv() {
        const OP_FUNCTION: u32 = 54;
        const OP_FUNCTION_END: u32 = 56;
        const OP_FUNCTION_CALL: u32 = 57;
        const OP_RETURN: u32 = 253;
        const OP_RETURN_VALUE: u32 = 254;
        let helpers = "\
            uint64_t early_helper(uint x) { if (x == 0u) return 0ul; if (x == 1u) return 1ul; return uint64_t(x) + 1ul; }\n\
            uint64_t loop_helper(uint n) { for (uint i = 0u; i < n; ++i) { if (i == 3u) return uint64_t(i); } return uint64_t(n); }";
        let body = format!(
            "if (gl_WorkGroupID.x == 999u) return; \
             data.x[gl_WorkGroupID.x] = early_helper(gl_WorkGroupID.x) + loop_helper(gl_WorkGroupID.x); \
             {}",
            strided(true)
        );
        let glsl = source(helpers, &body);
        let qualcomm_env = seal::Environment {
            float16: false,
            maximal_reconvergence: true,
            merge_maximal_reconvergence_returns: true,
            inline_calls: seal::InlineCalls::InlineOnly,
            ..ENVIRONMENT
        };
        let module = compile(&glsl, "probe", qualcomm_env).expect("QUALCOMM_PROPRIETARY formation succeeds");
        validate(&module).expect("QUALCOMM_PROPRIETARY shipped SPIR-V passes spirv-val");
        let instructions = seal::instructions(&module).expect("valid module");
        let calls = instructions.iter().filter(|i| i.opcode == OP_FUNCTION_CALL).count();
        assert_eq!(calls, 0, "expected 0 OpFunctionCall instructions, found {calls}");
        let functions = instructions.iter().filter(|i| i.opcode == OP_FUNCTION).count();
        assert_eq!(functions, 1, "expected only entry point function remaining, found {functions}");
        const OP_TYPE_FUNCTION: u32 = 33;
        let function_types = instructions
            .iter()
            .filter(|i| i.opcode == OP_TYPE_FUNCTION)
            .count();
        assert_eq!(
            function_types, 1,
            "expected only main's OpTypeFunction remaining after dead-function elimination (#688), found {function_types}"
        );
        let (mut current, mut max_returns) = (0usize, 0usize);
        for instruction in &instructions {
            match instruction.opcode {
                OP_FUNCTION => current = 0,
                OP_RETURN | OP_RETURN_VALUE => current += 1,
                OP_FUNCTION_END => max_returns = max_returns.max(current),
                _ => {}
            }
        }
        assert!(
            max_returns <= 1,
            "expected at most 1 return in entry point after MergeReturn + InlineExhaustive, found {max_returns}"
        );
    }

    /// Regression for Issue #688: `seal::contract` refuses signed `int8_t`
    /// `PhysicalStorageBuffer` loads and stores while accepting unsigned
    /// `uint8_t` BDA loads/stores with 32-bit sign extension.
    #[test]
    fn signed_int8_bda_is_rejected_and_unsigned_u8_bda_forms() {
        let shader = |refs: &str, body: &str| {
            format!(
                "#version 460\n\
                 #extension GL_EXT_buffer_reference : require\n\
                 #extension GL_EXT_buffer_reference2 : require\n\
                 #extension GL_EXT_scalar_block_layout : require\n\
                 #extension GL_EXT_shader_explicit_arithmetic_types : require\n\
                 #extension GL_EXT_shader_8bit_storage : require\n\
                 layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;\n\
                 layout(push_constant, scalar) uniform push_t {{ uint64_t seismic_arguments; uint64_t seismic_tables; }};\n\
                 layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer seismic_argument_block_t {{ uint64_t w[]; }};\n\
                 {refs}\n\
                 void probe() {{\n\
                     const uint64_t src = seismic_argument_block_t(seismic_arguments).w[0];\n\
                     const uint64_t dst = seismic_argument_block_t(seismic_arguments).w[1];\n\
                     {body}\n\
                 }}\n\
                 void main() {{ SEISMIC_KERNEL(); }}\n"
            )
        };

        let signed_load = shader(
            "layout(buffer_reference, scalar, buffer_reference_align = 1) readonly buffer ro_i8 { int8_t v; };\n\
             layout(buffer_reference, scalar, buffer_reference_align = 4) buffer wo_i32 { int v; };",
            "wo_i32(dst).v = int(ro_i8(src).v);",
        );
        let load_err = compile(&signed_load, "probe", ENVIRONMENT)
            .expect_err("signed int8_t BDA load must violate the Vulkan contract")
            .to_string();
        assert!(
            load_err.contains("signed 8-bit PhysicalStorageBuffer load"),
            "unexpected error for signed i8 load: {load_err}"
        );

        let signed_store = shader(
            "layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer ro_i32 { int v; };\n\
             layout(buffer_reference, scalar, buffer_reference_align = 1) buffer wo_i8 { int8_t v; };",
            "wo_i8(dst).v = int8_t(ro_i32(src).v);",
        );
        let store_err = compile(&signed_store, "probe", ENVIRONMENT)
            .expect_err("signed int8_t BDA store must violate the Vulkan contract")
            .to_string();
        assert!(
            store_err.contains("signed 8-bit PhysicalStorageBuffer store"),
            "unexpected error for signed i8 store: {store_err}"
        );

        let unsigned_rw = shader(
            "layout(buffer_reference, scalar, buffer_reference_align = 1) readonly buffer ro_u8 { uint8_t v; };\n\
             layout(buffer_reference, scalar, buffer_reference_align = 1) buffer wo_u8 { uint8_t v; };",
            "const uint raw = uint(ro_u8(src).v);\n\
             const int s = int(raw << 24u) >> 24;\n\
             wo_u8(dst).v = uint8_t(uint(s) & 0xffu);",
        );
        let module = compile(&unsigned_rw, "probe", ENVIRONMENT)
            .expect("unsigned uint8_t BDA load/store with 32-bit sign extension must form");
        validate(&module).expect("unsigned uint8_t BDA module passes spirv-val");
    }

    /// Regression for Issue #688: `seal::contract` refuses 8-bit `OpConvertSToF`
    /// (`vec4(unpack8(int(word)))`, miscompiled by Qualcomm Adreno QGLC) and
    /// 8-bit `OpConvertUToF` (`vec4(unpack8(word))`, miscompiled by NVIDIA
    /// R570), while accepting pure 32-bit IEEE-754 mantissa byte unpacking.
    #[test]
    fn eight_bit_int_to_float_conversions_are_rejected_and_32bit_mantissa_unpack_forms() {
        let shader = |body: &str| {
            format!(
                "#version 460\n\
                 #extension GL_EXT_buffer_reference : require\n\
                 #extension GL_EXT_buffer_reference2 : require\n\
                 #extension GL_EXT_scalar_block_layout : require\n\
                 #extension GL_EXT_shader_explicit_arithmetic_types : require\n\
                 layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;\n\
                 layout(push_constant, scalar) uniform push_t {{ uint64_t seismic_arguments; uint64_t seismic_tables; }};\n\
                 layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer seismic_argument_block_t {{ uint64_t w[]; }};\n\
                 layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer ro_u32 {{ uint v; }};\n\
                 layout(buffer_reference, scalar, buffer_reference_align = 16) buffer wo_vec4 {{ vec4 v; }};\n\
                 void probe() {{\n\
                     const uint word = ro_u32(seismic_argument_block_t(seismic_arguments).w[0]).v;\n\
                     const uint64_t dst = seismic_argument_block_t(seismic_arguments).w[1];\n\
                     {body}\n\
                 }}\n\
                 void main() {{ SEISMIC_KERNEL(); }}\n"
            )
        };

        let signed_err = compile(
            &shader("wo_vec4(dst).v = vec4(unpack8(int(word)));"),
            "probe",
            ENVIRONMENT,
        )
        .expect_err("8-bit signed OpConvertSToF must violate the Vulkan contract")
        .to_string();
        assert!(
            signed_err.contains("8-bit signed OpConvertSToF"),
            "unexpected error for 8-bit OpConvertSToF: {signed_err}"
        );

        let unsigned_err = compile(
            &shader("wo_vec4(dst).v = vec4(unpack8(word));"),
            "probe",
            ENVIRONMENT,
        )
        .expect_err("8-bit unsigned OpConvertUToF must violate the Vulkan contract")
        .to_string();
        assert!(
            unsigned_err.contains("8-bit unsigned OpConvertUToF"),
            "unexpected error for 8-bit OpConvertUToF: {unsigned_err}"
        );

        let safe_32bit = shader(
            "wo_vec4(dst).v = uintBitsToFloat(((uvec4(word ^ 0x80808080u) >> uvec4(0u, 8u, 16u, 24u)) & 0xffu) | 0x4b000000u) - 8388736.0;",
        );
        let module = compile(&safe_32bit, "probe", ENVIRONMENT)
            .expect("32-bit IEEE-754 mantissa signed byte unpack must form");
        validate(&module).expect("32-bit mantissa unpack module passes spirv-val");
    }

    /// Regression for Issue #688: `shipped` prunes unused `Workgroup` views and
    /// lowers shaders with 0 or 1 surviving 32-bit explicit-layout shared block
    /// to plain `Workgroup` arrays with zero `WorkgroupMemoryExplicitLayoutKHR`
    /// capability/extension, while preserving multi-block aliasing when 2+
    /// shared views are genuinely used.
    #[test]
    fn formation_lowers_zero_and_single_workgroup_blocks_to_plain_arrays() {
        const OP_EXTENSION: u32 = 10;
        const OP_CAPABILITY: u32 = 17;
        const OP_VARIABLE: u32 = 59;
        const OP_DECORATE: u32 = 71;
        const DEC_ALIASED: u32 = 20;
        const STORAGE_WORKGROUP: u32 = 4;
        const CAP_WMEL: u32 = 4428;
        const CAP_WMEL_16BIT: u32 = 4430;

        let shader = |body: &str| {
            format!(
                "#version 460\n\
                 #extension GL_EXT_buffer_reference : require\n\
                 #extension GL_EXT_buffer_reference2 : require\n\
                 #extension GL_EXT_scalar_block_layout : require\n\
                 #extension GL_EXT_shader_explicit_arithmetic_types : require\n\
                 #extension GL_EXT_shader_16bit_storage : require\n\
                 #extension GL_EXT_shared_memory_block : require\n\
                 #extension GL_KHR_memory_scope_semantics : require\n\
                 #pragma use_vulkan_memory_model\n\
                 layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;\n\
                 layout(push_constant, scalar) uniform push_t {{ uint64_t seismic_arguments; uint64_t seismic_tables; }};\n\
                 layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer seismic_argument_block_t {{ uint64_t w[]; }};\n\
                 layout(buffer_reference, scalar, buffer_reference_align = 4) buffer out_u32_t {{ uint v; }};\n\
                 layout(constant_id = 3) const uint SH_U32 = 256u;\n\
                 shared sh_u32_t {{ uint sh_u32[SH_U32]; }};\n\
                 layout(constant_id = 4) const uint SH_F32 = 256u;\n\
                 shared sh_f32_t {{ float sh_f32[SH_F32]; }};\n\
                 layout(constant_id = 5) const uint SH_U16 = 512u;\n\
                 shared sh_u16_t {{ uint16_t sh_u16[SH_U16]; }};\n\
                 void probe() {{\n\
                     const uint64_t dst = seismic_argument_block_t(seismic_arguments).w[0];\n\
                     const uint tid = gl_LocalInvocationID.x;\n\
                     {body}\n\
                 }}\n\
                 void main() {{ SEISMIC_KERNEL(); }}\n"
            )
        };
        let inspect = |module: &[u32]| {
            validate(module).expect("module passes spirv-val");
            let insns = seal::instructions(module).expect("valid module");
            let wg_var_ids: Vec<u32> = insns
                .iter()
                .filter(|i| i.opcode == OP_VARIABLE && module[i.start + 3] == STORAGE_WORKGROUP)
                .map(|i| module[i.start + 2])
                .collect();
            let aliased_wg_vars = insns
                .iter()
                .filter(|i| {
                    i.opcode == OP_DECORATE
                        && module[i.start + 2] == DEC_ALIASED
                        && wg_var_ids.contains(&module[i.start + 1])
                })
                .count();
            let has_wmel_cap = insns.iter().any(|i| {
                i.opcode == OP_CAPABILITY
                    && matches!(module[i.start + 1], CAP_WMEL | CAP_WMEL_16BIT)
            });
            let has_wmel_ext = insns.iter().any(|i| {
                i.opcode == OP_EXTENSION
                    && seal::literal_string(&module[i.start + 1..i.start + i.words])
                        == "SPV_KHR_workgroup_memory_explicit_layout"
            });
            (wg_var_ids.len(), aliased_wg_vars, has_wmel_cap, has_wmel_ext)
        };

        // 0 shared blocks used -> 0 Workgroup variables, zero Aliased, zero WMEL.
        let zero = compile(&shader("out_u32_t(dst + uint64_t(tid) * 4ul).v = tid;"), "probe", ENVIRONMENT)
            .expect("zero-shared shader forms");
        assert_eq!(inspect(&zero), (0, 0, false, false));

        // 1 shared block used (out of 3 declared) -> 1 plain Workgroup array, zero Aliased, zero WMEL.
        let one = compile(
            &shader("sh_u32[tid] = tid; barrier(); out_u32_t(dst + uint64_t(tid) * 4ul).v = sh_u32[tid ^ 1u];"),
            "probe",
            ENVIRONMENT,
        )
        .expect("single-shared shader forms");
        assert_eq!(inspect(&one), (1, 0, false, false));

        // 2 shared blocks genuinely aliased -> keeps 2 Aliased blocks + WMEL.
        let two = compile(
            &shader(
                "sh_u32[tid] = floatBitsToUint(float(tid)); barrier(); \
                 out_u32_t(dst + uint64_t(tid) * 4ul).v = floatBitsToUint(sh_f32[tid ^ 1u]);",
            ),
            "probe",
            ENVIRONMENT,
        )
        .expect("aliased two-shared shader forms");
        assert_eq!(inspect(&two), (2, 2, true, true));
    }

    /// Issue #724: under `inline_calls = true` with
    /// `SPV_KHR_maximal_reconvergence` and aliased
    /// `SPV_KHR_workgroup_memory_explicit_layout` blocks, post-inline struct
    /// access-chain promotion + integer/bool constant folding + dead Function
    /// local elimination must:
    /// 1. Fold dead branches gated on constant struct fields (eliminating the
    ///    dead branch's sentinel constant),
    /// 2. Reclaim dead `Function`-scope variables/stores left by `SSARewrite`,
    /// 3. Preserve aliased `Workgroup` stores (never deleting cross-block shared
    ///    writes), and
    /// 4. Preserve mutable field-stored structs and pass `spirv-val`.
    #[test]
    fn inline_calls_folds_struct_constants_reclaims_dead_locals_and_preserves_aliased_shared() {
        const OP_CONSTANT: u32 = 43;
        const OP_FUNCTION_CALL: u32 = 57;
        const OP_VARIABLE: u32 = 59;
        const STORAGE_WORKGROUP: u32 = 4;
        const STORAGE_FUNCTION: u32 = 7;
        const DEAD_SENTINEL: u32 = 0x5A5A_1234;

        let glsl = "\
#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shared_memory_block : require
#extension GL_KHR_shader_subgroup_basic : require
layout(local_size_x = 32) in;
layout(push_constant, scalar) uniform push_t { uint64_t dst; uint n; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer out_u32_t { uint v; };
shared aliased_u32_t { uint sh_u32[32]; };
shared aliased_f32_t { float sh_f32[32]; };
struct cfg_t { int mode; uint64_t dst; };
struct walk_t { uint idx; uint acc; };
void helper(cfg_t c, uint tid) {
    walk_t w = walk_t(tid, 0u);
    for (uint i = 0u; i < 4u; ++i) {
        w.acc += w.idx;
        w.idx += 1u;
    }
    uint val = w.acc;
    if (c.mode == 1) {
        val ^= 0x5A5A1234u;
    }
    sh_u32[tid] = floatBitsToUint(float(val));
    barrier();
    out_u32_t(c.dst + uint64_t(tid) * 4ul).v = floatBitsToUint(sh_f32[tid ^ 1u]);
}
void main() {
    const cfg_t c = cfg_t(0, dst);
    helper(c, gl_LocalInvocationIndex);
}
";
        let env = crate::seal::Environment {
            maximal_reconvergence: true,
            inline_calls: seal::InlineCalls::InlineAndOptimize,
            ..ENVIRONMENT
        };
        let module = compile(glsl, "main", env).expect("inline_calls shader forms");
        validate(&module).expect("formed module passes spirv-val");

        let insns = seal::instructions(&module).unwrap();
        let calls = insns.iter().filter(|i| i.opcode == OP_FUNCTION_CALL).count();
        assert_eq!(calls, 0, "all helper calls must be inlined");
        let has_dead_sentinel = insns
            .iter()
            .any(|i| i.opcode == OP_CONSTANT && i.words == 4 && module[i.start + 3] == DEAD_SENTINEL);
        assert!(
            !has_dead_sentinel,
            "dead struct-constant branch sentinel 0x{DEAD_SENTINEL:08x} must be folded and pruned"
        );
        let wg_vars = insns
            .iter()
            .filter(|i| i.opcode == OP_VARIABLE && i.words >= 4 && module[i.start + 3] == STORAGE_WORKGROUP)
            .count();
        assert_eq!(wg_vars, 2, "both aliased Workgroup blocks must be preserved");
        let fn_vars = insns
            .iter()
            .filter(|i| i.opcode == OP_VARIABLE && i.words >= 4 && module[i.start + 3] == STORAGE_FUNCTION)
            .count();
        assert!(
            fn_vars <= 4,
            "dead Function variables must be reclaimed, found {fn_vars}"
        );
    }

    #[test]
    fn fold_constant_int_bool_branches_does_not_flatten_subvector_construct() {
        const OP_CONSTANT: u32 = 43;
        const THEN_SENTINEL: u32 = 0x5A5A_1234;
        const ELSE_SENTINEL: u32 = 0x1357_2468;

        // `ivec4(v2, 0, 1)` produces `OpCompositeConstruct %v4int %v2 %0 %1`
        // (3 operands for a 4-component vector). Component index 1 (`.y`) is
        // `v2.y` (runtime), NOT operand 1 (`0`). Both branches must survive!
        let glsl = "\
#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 32) in;
layout(push_constant, scalar) uniform push_t { uint64_t src; uint64_t dst; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer in_ivec2_t { ivec2 v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer out_u32_t { uint v; };
void helper(ivec2 v2, uint64_t out_addr) {
    ivec4 v4 = ivec4(v2, 0, 1);
    uint res;
    if (v4.y == 0) {
        res = 0x5A5A1234u;
    } else {
        res = 0x13572468u;
    }
    out_u32_t(out_addr).v = res;
}
void main() {
    uint tid = gl_LocalInvocationIndex;
    ivec2 v2 = in_ivec2_t(src + uint64_t(tid) * 8ul).v;
    helper(v2, dst + uint64_t(tid) * 4ul);
}
";
        let env = crate::seal::Environment {
            maximal_reconvergence: true,
            inline_calls: seal::InlineCalls::InlineAndOptimize,
            ..ENVIRONMENT
        };
        let module = compile(glsl, "main", env).expect("subvector construct shader forms");
        validate(&module).expect("formed module passes spirv-val");

        let insns = seal::instructions(&module).unwrap();
        let has_then = insns
            .iter()
            .any(|i| i.opcode == OP_CONSTANT && i.words == 4 && module[i.start + 3] == THEN_SENTINEL);
        let has_else = insns
            .iter()
            .any(|i| i.opcode == OP_CONSTANT && i.words == 4 && module[i.start + 3] == ELSE_SENTINEL);
        assert!(
            has_then && has_else,
            "ivec4(runtime_v2, 0, 1).y must NOT be folded to 0 (has_then={has_then}, has_else={has_else})"
        );
    }

    #[test]
    fn eliminate_dead_function_locals_preserves_modf_and_frexp_side_effects() {
        use spirv_tools::assembler::{Assembler, AssemblerOptions};

        const OP_EXT_INST: u32 = 12;
        const GLSL_STD_450_MODF: u32 = 35;
        const GLSL_STD_450_FREXP: u32 = 51;

        // Explicitly construct SPIR-V using GLSL.std.450 `Modf` (35) and `Frexp` (51)
        // whose SSA return values are unused; their only live effects are writing
        // through their Function-scope pointer operands (`%whole`, `%exp_out`).
        let asm = "\
               OpCapability Shader
               OpCapability VulkanMemoryModel
          %1 = OpExtInstImport \"GLSL.std.450\"
               OpMemoryModel Logical Vulkan
               OpEntryPoint GLCompute %main \"main\" %out_buf
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %out_block Block
               OpMemberDecorate %out_block 0 Offset 0
               OpDecorate %out_buf DescriptorSet 0
               OpDecorate %out_buf Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
        %f32 = OpTypeFloat 32
        %i32 = OpTypeInt 32 1
  %out_block = OpTypeStruct %f32
  %ptr_ssbo  = OpTypePointer StorageBuffer %out_block
  %ptr_ssbo_f = OpTypePointer StorageBuffer %f32
   %ptr_fn_f = OpTypePointer Function %f32
   %ptr_fn_i = OpTypePointer Function %i32
     %zero_i = OpConstant %i32 0
        %val = OpConstant %f32 3.5
    %out_buf = OpVariable %ptr_ssbo StorageBuffer
       %main = OpFunction %void None %fn
      %entry = OpLabel
      %whole = OpVariable %ptr_fn_f Function
    %exp_out = OpVariable %ptr_fn_i Function
%unused_frac = OpExtInst %f32 %1 Modf %val %whole
%unused_mant = OpExtInst %f32 %1 Frexp %val %exp_out
       %w_ld = OpLoad %f32 %whole
       %e_ld = OpLoad %i32 %exp_out
       %e_f  = OpConvertSToF %f32 %e_ld
        %sum = OpFAdd %f32 %w_ld %e_f
    %out_ptr = OpAccessChain %ptr_ssbo_f %out_buf %zero_i
               OpStore %out_ptr %sum
               OpReturn
               OpFunctionEnd
";
        let assembled = spirv_tools::assembler::create(Some(target()))
            .assemble(asm, AssemblerOptions::default())
            .expect("assemble Modf/Frexp module")
            .as_words()
            .to_vec();
        validate(&assembled).expect("input module passes spirv-val");

        let dced = eliminate_dead_function_locals(&assembled).expect("DCE succeeds");
        validate(&dced).expect("DCE'd module passes spirv-val");

        let insns = seal::instructions(&dced).unwrap();
        let has_modf = insns
            .iter()
            .any(|i| i.opcode == OP_EXT_INST && i.words >= 5 && dced[i.start + 4] == GLSL_STD_450_MODF);
        let has_frexp = insns
            .iter()
            .any(|i| i.opcode == OP_EXT_INST && i.words >= 5 && dced[i.start + 4] == GLSL_STD_450_FREXP);
        assert!(
            has_modf && has_frexp,
            "Modf and Frexp out-parameter side effects must NOT be DCE'd (has_modf={has_modf}, has_frexp={has_frexp})"
        );
    }

    /// Regression for v0.3.55 P0 RADV cold-compile blocker:
    /// Inlining helpers that store compile-time constant 8-/16-bit values
    /// (`uint8_t(0u)` / `uint16_t(0u)` as in `repack_detail_zero_bytes` ->
    /// `element_u8_put`) under `StorageBuffer8BitAccess`/`StorageBuffer16BitAccess`
    /// without `OpCapability Int8`/`Int16` must NOT fold `OpUConvert` into an
    /// illegal 8-/16-bit `OpConstant` (`Cannot form constants of 8- or 16-bit types`).
    #[test]
    fn inline_calls_does_not_form_illegal_8bit_or_16bit_constants() {
        const OP_FUNCTION_CALL: u32 = 57;
        let glsl = "\
#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
layout(local_size_x = 32) in;
layout(push_constant, scalar) uniform push_t { uint64_t dst; uint count; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer wo_u8_t { uint8_t v; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer wo_u16_t { uint16_t v; };
void put_u8(uint64_t addr, uint value) { wo_u8_t(addr).v = uint8_t(value); }
void put_u16(uint64_t addr, uint value) { wo_u16_t(addr).v = uint16_t(value); }
void zero_tail(uint64_t base, uint n) {
    for (uint i = 0u; i < n; ++i) {
        put_u8(base + uint64_t(i), 0u);
        put_u16(base + 64ul + uint64_t(i) * 2ul, 0u);
    }
}
void main() {
    if (gl_LocalInvocationIndex == 0u) {
        zero_tail(dst, count);
    }
}
";
        let env = crate::seal::Environment {
            maximal_reconvergence: true,
            inline_calls: seal::InlineCalls::InlineAndOptimize,
            ..ENVIRONMENT
        };
        let module = compile(glsl, "main", env)
            .expect("inline_calls must form 8-/16-bit constant stores without Int8/Int16 capability");
        validate(&module).expect("formed module passes spirv-val");
        let calls = seal::instructions(&module)
            .unwrap()
            .iter()
            .filter(|i| i.opcode == OP_FUNCTION_CALL)
            .count();
        assert_eq!(calls, 0, "all helper calls must be inlined");
    }

    /// Regression for Issue #688 (`0.3.55` Qualcomm Adreno X2-90 regression):
    /// `InlineCalls::InlineOnly` (`QUALCOMM_PROPRIETARY`) must inline all
    /// helper calls and prune dead `OpTypeFunction` declarations while
    /// preserving glslang's canonical non-SSA CFG (0 `OpPhi`, unmerged 4-block
    /// `OpLoopMerge` loops whose header ends in `OpBranch` and whose continue
    /// target is distinct from the loop body), whereas
    /// `InlineCalls::InlineAndOptimize` (`MESA_RADV` / `INTEL_OPEN_SOURCE_MESA`)
    /// runs `#724`'s SSA/CFG reduction passes.
    #[test]
    fn inline_only_preserves_canonical_non_ssa_loop_cfg_for_qualcomm_adreno() {
        const OP_TYPE_FUNCTION: u32 = 33;
        const OP_FUNCTION: u32 = 54;
        const OP_FUNCTION_CALL: u32 = 57;
        const OP_PHI: u32 = 245;
        const OP_LOOP_MERGE: u32 = 246;
        const OP_BRANCH: u32 = 249;
        const OP_BRANCH_CONDITIONAL: u32 = 250;

        let glsl = "\
#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
layout(local_size_x = 32) in;
layout(push_constant, scalar) uniform push_t { uint64_t src; uint64_t dst; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer ro_f32 { float v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer wo_f32 { float v; };
float scale_val(float x) { return x * 2.0; }
void main() {
    uint lane = gl_SubgroupInvocationID;
    float acc = scale_val(ro_f32(src + uint64_t(lane) * 4ul).v);
    [[unroll]] for (uint mask = 16u; mask > 0u; mask >>= 1u) {
        acc = acc + subgroupShuffleXor(acc, mask);
    }
    uint pick = (lane == 0u) ? 1u : ((lane == 1u) ? 2u : 3u);
    wo_f32(dst + uint64_t(lane) * 4ul).v = acc + float(pick);
}
";
        let adreno_env = seal::Environment {
            inline_calls: seal::InlineCalls::InlineOnly,
            ..ENVIRONMENT
        };
        let adreno = compile(glsl, "main", adreno_env).expect("InlineOnly compiles");
        validate(&adreno).expect("InlineOnly passes spirv-val");
        let adreno_insns = seal::instructions(&adreno).unwrap();
        assert_eq!(adreno_insns.iter().filter(|i| i.opcode == OP_FUNCTION_CALL).count(), 0);
        assert_eq!(adreno_insns.iter().filter(|i| i.opcode == OP_FUNCTION).count(), 1);
        assert_eq!(adreno_insns.iter().filter(|i| i.opcode == OP_TYPE_FUNCTION).count(), 1);
        assert_eq!(
            adreno_insns.iter().filter(|i| i.opcode == OP_PHI).count(),
            0,
            "InlineOnly must emit 0 OpPhi for Qualcomm QGLC (#688)"
        );
        let loop_merges: Vec<usize> = adreno_insns
            .iter()
            .enumerate()
            .filter(|(_, i)| i.opcode == OP_LOOP_MERGE)
            .map(|(idx, _)| idx)
            .collect();
        assert!(!loop_merges.is_empty(), "expected at least one OpLoopMerge");
        for idx in loop_merges {
            assert_eq!(
                adreno_insns[idx + 1].opcode,
                OP_BRANCH,
                "InlineOnly OpLoopMerge must keep separate condition block (unconditional OpBranch)"
            );
        }

        // Mesa RADV/ANV (`InlineAndOptimize`) still runs SSA/CFG reduction.
        let mesa_env = seal::Environment {
            inline_calls: seal::InlineCalls::InlineAndOptimize,
            ..ENVIRONMENT
        };
        let mesa = compile(glsl, "main", mesa_env).expect("InlineAndOptimize compiles");
        validate(&mesa).expect("InlineAndOptimize passes spirv-val");
        let mesa_insns = seal::instructions(&mesa).unwrap();
        assert_eq!(mesa_insns.iter().filter(|i| i.opcode == OP_FUNCTION_CALL).count(), 0);
        assert!(
            mesa_insns.iter().any(|i| i.opcode == OP_PHI)
                || mesa_insns.windows(2).any(|w| w[0].opcode == OP_LOOP_MERGE && w[1].opcode == OP_BRANCH_CONDITIONAL),
            "InlineAndOptimize must still run #724 SSA/CFG optimization for Mesa ANV/RADV"
        );
        assert!(
            mesa.len() < adreno.len(),
            "InlineAndOptimize ({} words) should remain smaller than InlineOnly ({} words)",
            mesa.len(),
            adreno.len()
        );
    }

    /// `InlineCalls::InlineAndOptimize` must NOT run `PrivateToLocal` on the
    /// shipped module: file-scope `Private` register-file arrays with dynamic
    /// indexing (such as `gemm.glsl`'s `projection_gemm_*` arrays) must remain
    /// `Private` rather than becoming `Function`-scope arrays with dynamic
    /// `OpAccessChain`s, while `#724`'s constant struct-field dead-branch
    /// folding still eliminates unreachable branches.
    #[test]
    fn inline_and_optimize_keeps_private_arrays_private_while_folding_dead_branches() {
        const OP_TYPE_ARRAY: u32 = 28;
        const OP_TYPE_POINTER: u32 = 32;
        const OP_CONSTANT: u32 = 43;
        const OP_FUNCTION_CALL: u32 = 57;
        const OP_VARIABLE: u32 = 59;
        const STORAGE_PRIVATE: u32 = 6;
        const STORAGE_FUNCTION: u32 = 7;
        const DEAD_SENTINEL: u32 = 0x5A5A_7788;

        let glsl = "\
#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 32) in;
layout(push_constant, scalar) uniform push_t { uint64_t src; uint64_t dst; uint n; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer ro_u32_t { uint v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer wo_u32_t { uint v; };
uint priv_reg[8];
struct cfg_t { uint mode; uint64_t dst; };
void run_tile(cfg_t c, uint tid, uint count) {
    for (uint i = 0u; i < count; ++i) {
        priv_reg[i & 7u] = ro_u32_t(src + uint64_t(tid * 8u + i) * 4ul).v;
    }
    uint acc = priv_reg[(tid + count) & 7u];
    if (c.mode == 1u) {
        acc ^= 0x5A5A7788u;
    }
    wo_u32_t(c.dst + uint64_t(tid) * 4ul).v = acc;
}
void main() {
    const cfg_t c = cfg_t(0u, dst);
    run_tile(c, gl_LocalInvocationIndex, n);
}
";
        let env = seal::Environment {
            maximal_reconvergence: true,
            inline_calls: seal::InlineCalls::InlineAndOptimize,
            ..ENVIRONMENT
        };
        let module = compile(glsl, "main", env).expect("InlineAndOptimize shader forms");
        validate(&module).expect("formed module passes spirv-val");

        let insns = seal::instructions(&module).unwrap();
        assert_eq!(
            insns.iter().filter(|i| i.opcode == OP_FUNCTION_CALL).count(),
            0,
            "all helper calls must be inlined"
        );
        let has_dead_sentinel = insns
            .iter()
            .any(|i| i.opcode == OP_CONSTANT && i.words == 4 && module[i.start + 3] == DEAD_SENTINEL);
        assert!(
            !has_dead_sentinel,
            "dead struct-constant branch sentinel 0x{DEAD_SENTINEL:08x} must still be folded"
        );

        let mut array_types = std::collections::HashSet::new();
        let mut private_array_ptrs = std::collections::HashSet::new();
        let mut function_array_ptrs = std::collections::HashSet::new();
        for insn in &insns {
            match insn.opcode {
                OP_TYPE_ARRAY if insn.words >= 4 => {
                    array_types.insert(module[insn.start + 1]);
                }
                OP_TYPE_POINTER if insn.words >= 4 => {
                    let result_id = module[insn.start + 1];
                    let storage = module[insn.start + 2];
                    let pointee = module[insn.start + 3];
                    if array_types.contains(&pointee) {
                        if storage == STORAGE_PRIVATE {
                            private_array_ptrs.insert(result_id);
                        } else if storage == STORAGE_FUNCTION {
                            function_array_ptrs.insert(result_id);
                        }
                    }
                }
                _ => {}
            }
        }
        let private_array_vars = insns
            .iter()
            .filter(|i| {
                i.opcode == OP_VARIABLE
                    && i.words >= 4
                    && module[i.start + 3] == STORAGE_PRIVATE
                    && private_array_ptrs.contains(&module[i.start + 1])
            })
            .count();
        let function_array_vars = insns
            .iter()
            .filter(|i| {
                i.opcode == OP_VARIABLE
                    && i.words >= 4
                    && module[i.start + 3] == STORAGE_FUNCTION
                    && function_array_ptrs.contains(&module[i.start + 1])
            })
            .count();
        assert_eq!(
            private_array_vars, 1,
            "file-scope Private array must stay in Private storage class"
        );
        assert_eq!(
            function_array_vars, 0,
            "file-scope Private array must not be demoted to Function storage class"
        );
    }
}
