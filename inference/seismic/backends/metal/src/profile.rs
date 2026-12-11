//! Metal opened-device acquisition: immutable device-wide capabilities and
//! limits are assembled into `DeviceDescription<Metal>`, while fixed probe
//! observations on the production service become the separately bound
//! `ExecutionProfile<Metal>`.
//!
//! Unknown is distinct from unsupported: a dtype is advertised only when
//! its probe compiled and produced a pipeline.

use crate::device::MetalDevice;
use crate::device_info::{
    LanguageVersion, MatrixCombination, MetalDeviceInfo, MetalFamily, Properties,
    ARGUMENT_TABLE_ENTRIES, MSL_GRID_INDEX_MAX, RESERVED_ARGUMENT_ENTRIES,
};
use crate::BACKEND_REVISION;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSProcessInfo, NSString};
use objc2_metal::{
    MTLCompileOptions, MTLComputePipelineState, MTLDevice, MTLGPUFamily, MTLLanguageVersion,
    MTLLibrary, MTLLibraryError, MTLLibraryErrorDomain, MTLMathFloatingPointFunctions, MTLMathMode,
};
use seismic_lang::types::DType;
use seismic_native_target::errors::TargetError;
use seismic_native_target::{ArtifactKey, ArtifactStore, PROBES};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// The description of `device`, its capability probes' answers read from
/// `store` and the probes run only where it lacks them ([`probe_answers`]).
pub fn open_device(
    device: &MetalDevice,
    store: &dyn ArtifactStore,
) -> Result<MetalDeviceInfo, TargetError> {
    let answers = probe_answers(device.handle(), store);
    crate::pooled(|| discover_device(device, &answers))
}

/// Locked Metal semantic floor: `MTLGPUFamilyApple7` (Apple Silicon M1+) and
/// Metal Shading Language 3.1.
pub const MINIMUM_LANGUAGE_VERSION: LanguageVersion = LanguageVersion::V3_1;

/// Enforce the locked Metal semantic floor (`MTLGPUFamilyApple7` + `Metal 3.1`).
/// Capabilities above this floor (`Metal 3.2` `coherent(system)`, `Metal 4.0`
/// NAX) are queried at runtime.
pub(crate) fn admit_device_floor(
    name: &str,
    supports_apple7: bool,
    language: LanguageVersion,
) -> Result<(), TargetError> {
    if !supports_apple7 {
        return Err(TargetError::UnsupportedDevice(format!(
            "{name}: Metal requires MTLGPUFamilyApple7 (Apple Silicon M1+)"
        )));
    }
    if language < MINIMUM_LANGUAGE_VERSION {
        return Err(TargetError::UnsupportedToolchain(format!(
            "{name}: Metal Shading Language {} is below the Metal 3.1 baseline",
            language.label()
        )));
    }
    Ok(())
}

/// Gathers every Metal target capability and limit of one device, its probes
/// answered by `answers`.
fn discover_device(
    device: &MetalDevice,
    answers: &MetalProbeAnswers,
) -> Result<MetalDeviceInfo, TargetError> {
    let handle = device.handle();
    let raw = handle.raw();
    let MetalProbeAnswers::Accepted {
        language,
        max_total_threads_per_threadgroup,
        thread_execution_width,
        scalar_collective_dtypes,
        bfloat_arithmetic,
        matrix_dtypes,
        matrix_combinations,
        tensor_matmul_forms,
        tensor_int8_matmul_forms,
        tensor_headers_form: _,
    } = answers.clone()
    else {
        return Err(unsupported_language());
    };
    admit_device_floor(
        &handle.name(),
        raw.supportsFamily(MTLGPUFamily::Apple7),
        language,
    )?;
    let size = raw.maxThreadsPerThreadgroup();
    Ok(MetalDeviceInfo {
        device_name: handle.name(),
        architecture: architecture_name(raw),
        operating_system: operating_system(),
        registry_id: handle.registry_id(),
        unified_memory: handle.has_unified_memory(),
        families: observed_families(raw),
        language,
        max_threads_per_threadgroup: [size.width as u64, size.height as u64, size.depth as u64],
        max_total_threads_per_threadgroup,
        max_buffer_bytes: handle.max_allocation_bytes(),
        // What every buffer the device allocates satisfies: the least of its
        // kinds' alignments.
        buffer_alignment: crate::topology::kinds(handle.has_unified_memory())
            .iter()
            .map(|kind| raw.heapBufferSizeAndAlignWithLength_options(1, crate::device::storage(kind.id)).align as u64)
            .min()
            .expect("a Metal device has a kind"),
        scalar_collective_dtypes,
        bfloat_arithmetic,
        matrix_dtypes,
        matrix_combinations,
        tensor_int8_matmul_forms,
        properties: properties_at(
            raw,
            thread_execution_width,
            max_total_threads_per_threadgroup,
            tensor_matmul_forms,
        ),
        argument_table_entries: ARGUMENT_TABLE_ENTRIES,
        reserved_argument_entries: RESERVED_ARGUMENT_ENTRIES,
        backend_revision: BACKEND_REVISION,
    })
}

// ---------------------------------------------------------------------------
// Device queries
// ---------------------------------------------------------------------------

fn observed_families(device: &ProtocolObject<dyn MTLDevice>) -> BTreeSet<MetalFamily> {
    [
        (MTLGPUFamily::Metal3, MetalFamily::Metal3),
        (MTLGPUFamily::Metal4, MetalFamily::Metal4),
        (MTLGPUFamily::Apple1, MetalFamily::Apple(1)),
        (MTLGPUFamily::Apple2, MetalFamily::Apple(2)),
        (MTLGPUFamily::Apple3, MetalFamily::Apple(3)),
        (MTLGPUFamily::Apple4, MetalFamily::Apple(4)),
        (MTLGPUFamily::Apple5, MetalFamily::Apple(5)),
        (MTLGPUFamily::Apple6, MetalFamily::Apple(6)),
        (MTLGPUFamily::Apple7, MetalFamily::Apple(7)),
        (MTLGPUFamily::Apple8, MetalFamily::Apple(8)),
        (MTLGPUFamily::Apple9, MetalFamily::Apple(9)),
        (MTLGPUFamily::Apple10, MetalFamily::Apple(10)),
        (MTLGPUFamily::Mac2, MetalFamily::Mac2),
    ]
    .into_iter()
    .filter(|(native, _)| device.supportsFamily(*native))
    .map(|(_, family)| family)
    .collect()
}

// ---------------------------------------------------------------------------
// Compile and pipeline probes
// ---------------------------------------------------------------------------

pub(crate) fn native_language(language: LanguageVersion) -> MTLLanguageVersion {
    match language {
        LanguageVersion::V2_3 => MTLLanguageVersion::Version2_3,
        LanguageVersion::V2_4 => MTLLanguageVersion::Version2_4,
        LanguageVersion::V3_0 => MTLLanguageVersion::Version3_0,
        LanguageVersion::V3_1 => MTLLanguageVersion::Version3_1,
        LanguageVersion::V3_2 => MTLLanguageVersion::Version3_2,
        LanguageVersion::V4_0 => MTLLanguageVersion::Version4_0,
        // MTLLanguageVersion4_1, which the bindings do not name yet.
        LanguageVersion::V4_1 => MTLLanguageVersion((4 << 16) + 1),
    }
}

/// Compile options every probe and every production library share: the
/// probed language version, fast math off (§9.4).
pub(crate) fn compile_options(language: LanguageVersion) -> objc2::rc::Retained<MTLCompileOptions> {
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(native_language(language));
    // Math mode and floating-point function selection are macOS 15 APIs and
    // set the backend's macOS 15 floor. Default fast math may reassociate
    // ordered operations and erase publication casts.
    options.setMathMode(MTLMathMode::Safe);
    options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
    options
}

const PROBE_PRELUDE: &str = "#include <metal_stdlib>\nusing namespace metal;\n";

/// The OS version and build, as the OS reports it: the build ships the
/// Metal compiler.
pub fn operating_system() -> String {
    NSProcessInfo::processInfo()
        .operatingSystemVersionString()
        .to_string()
}

/// What a device's capability probes answered: whether its compiler
/// accepts a language version the backend emits, and, at the highest it
/// accepts, what compiles to a pipeline. Each answer is determined by the
/// probes, their compile options and this build's reading of them (the
/// formation build), the device, and the Metal compiler, which the OS build
/// ships, so it is kept in the program store under the key of exactly those
/// ([`probe_answers`]) and the probes run once per key.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum MetalProbeAnswers {
    /// The compiler accepts none of the language versions this backend
    /// emits.
    Unsupported,
    Accepted {
        /// The highest language version the compiler accepts.
        language: LanguageVersion,
        /// Device-wide `maxTotalThreadsPerThreadgroup` reflected from the
        /// trivial language-probe pipeline (<= 1024).
        max_total_threads_per_threadgroup: u64,
        /// Device-wide `threadExecutionWidth` reflected from the trivial
        /// language-probe pipeline (SIMD-group width).
        thread_execution_width: u64,
        /// Scalar dtypes whose SIMD-group reductions and shuffles form.
        scalar_collective_dtypes: BTreeSet<DType>,
        bfloat_arithmetic: bool,
        /// Element dtypes whose SIMD-group matrices load and store.
        matrix_dtypes: BTreeSet<DType>,
        matrix_combinations: BTreeSet<MatrixCombination>,
        /// Whether a tensor-operation `matmul2d` forms a pipeline
        /// (`seismic_lang::device::metal`'s `tensor_matmul_forms`).
        tensor_matmul_forms: bool,
        /// Whether a Metal 4 NAX `S8 x S8 -> S32` (`32x32x32`) `matmul2d`
        /// forms a compute pipeline on this GPU.
        tensor_int8_matmul_forms: bool,
        /// Whether the compiler forms the tensor-operation types and
        /// cooperative destinations (Metal 4), whatever the GPU executes.
        tensor_headers_form: bool,
    },
}

impl MetalProbeAnswers {
    /// The language version the backend compiles to, or why the device
    /// cannot run the backend's kernels.
    pub fn language(&self) -> Result<LanguageVersion, TargetError> {
        match self {
            Self::Accepted { language, .. } => Ok(*language),
            Self::Unsupported => Err(unsupported_language()),
        }
    }

    /// Hardware properties of `device`, whose probes these answers are, from
    /// the same queries and answers as the opened device (`properties_at`).
    pub fn properties(&self, device: &crate::DeviceHandle) -> Option<Properties> {
        match self {
            Self::Accepted {
                max_total_threads_per_threadgroup,
                thread_execution_width,
                tensor_matmul_forms,
                ..
            } => Some(properties_at(
                device.raw(),
                *thread_execution_width,
                *max_total_threads_per_threadgroup,
                *tensor_matmul_forms,
            )),
            Self::Unsupported => None,
        }
    }

    /// Whether `device`, whose probes these answers are, forms tensor
    /// operations: the property its opened description holds, from the
    /// same queries and answers, so planning before a device is opened and
    /// the opened device agree.
    pub fn forms_tensor_operations(&self, device: &crate::DeviceHandle) -> bool {
        self.properties(device).is_some_and(|properties| properties.tensor_ops.holds())
    }

    /// Whether this host's Metal compiler forms tensor-operation types and
    /// cooperative destinations, whatever the GPU executes: what forming a
    /// `SEISMIC_HAS_TENSOR_OPS` source needs.
    pub fn forms_tensor_headers(&self) -> bool {
        match self {
            Self::Accepted { tensor_headers_form, .. } => *tensor_headers_form,
            Self::Unsupported => false,
        }
    }

    /// Every probe run on `device`, at the highest language version its
    /// compiler accepts, and the probes that did not run to a verdict
    /// ([`Probe`]), each named by its kernel and language version: the
    /// answers hold beyond this process only when there are none.
    fn probe(device: &crate::DeviceHandle) -> (Self, Vec<String>) {
        let raw = device.raw();
        let mut not_run = Vec::new();
        let mut forms = |language: LanguageVersion, function: &str, body: &str, pipeline: bool| {
            match probe(raw, language, function, body, pipeline) {
                Probe::Formed => true,
                Probe::Rejected => false,
                Probe::NotRun(error) => {
                    not_run.push(format!("{function} (msl-{}: {error})", language.label()));
                    false
                }
            }
        };
        let language_probe = language_probe();
        let Some(language) = LANGUAGE_VERSIONS
            .into_iter()
            .find(|version| forms(*version, "seismic_language_probe", &language_probe, false))
        else {
            return (Self::Unsupported, not_run);
        };
        let mut collect = |dtypes: &mut dyn Iterator<Item = (ProbeDtype, String)>, function: &str| {
            dtypes
                .filter(|(_, body)| forms(language, function, body, true))
                .map(|(probe, _)| probe.dtype())
                .collect::<BTreeSet<_>>()
        };
        let scalar_collective_dtypes = collect(
            &mut ProbeDtype::ALL.into_iter().map(|probe| (probe, scalar_collective_probe(probe))),
            "seismic_scalar_probe",
        );
        let matrix_dtypes = collect(
            &mut ProbeDtype::ALL.into_iter().map(|probe| (probe, matrix_transfer_probe(probe))),
            "seismic_matrix_transfer_probe",
        );
        let bfloat_arithmetic = forms(language, "seismic_bfloat_probe", BFLOAT_PROBE, true);
        let mut matrix_combinations = BTreeSet::new();
        for accumulator in ProbeDtype::ALL {
            for left in ProbeDtype::ALL {
                for right in ProbeDtype::ALL {
                    let body = matrix_combination_probe(accumulator, left, right);
                    if forms(language, "seismic_matrix_probe", &body, true) {
                        matrix_combinations.insert(MatrixCombination {
                            accumulator: accumulator.dtype(),
                            left: left.dtype(),
                            right: right.dtype(),
                        });
                    }
                }
            }
        }
        let metal4 = language >= LanguageVersion::V4_0;
        let tensor_matmul_forms = metal4 && forms(language, "seismic_tensor_probe", TENSOR_PROBE, true);
        let tensor_int8_matmul_forms = tensor_matmul_forms
            && forms(language, "seismic_tensor_int8_probe", TENSOR_INT8_PROBE, true);
        let tensor_headers_form =
            metal4 && forms(language, "seismic_tensor_headers", TENSOR_HEADERS_PROBE, false);
        let axis_max = {
            let size = raw.maxThreadsPerThreadgroup();
            [size.width as u64, size.height as u64, size.depth as u64]
                .into_iter()
                .max()
                .unwrap_or(0)
        };
        let (max_total_threads_per_threadgroup, thread_execution_width) =
            match probe_pipeline(raw, language, "seismic_language_probe", &language_probe) {
                Ok(state) => (
                    (state.maxTotalThreadsPerThreadgroup() as u64).min(axis_max),
                    (state.threadExecutionWidth() as u64).max(1),
                ),
                Err(Probe::NotRun(error)) => {
                    not_run.push(format!(
                        "seismic_language_probe (msl-{}: {error})",
                        language.label()
                    ));
                    (axis_max, 32)
                }
                Err(Probe::Rejected | Probe::Formed) => (axis_max, 32),
            };
        let answers = Self::Accepted {
            language,
            max_total_threads_per_threadgroup,
            thread_execution_width,
            scalar_collective_dtypes,
            bfloat_arithmetic,
            matrix_dtypes,
            matrix_combinations,
            tensor_matmul_forms,
            tensor_int8_matmul_forms,
            tensor_headers_form,
        };
        (answers, not_run)
    }
}

/// The name of `device`'s GPU architecture (`MTLDevice.architecture.name`);
/// where Metal states none, the device's name (`MTLDevice.name`). An Intel
/// Mac's GPU (`MTLIGAccelDevice`, read on a Mac mini 2018 with UHD Graphics
/// 630 on macOS 15.8.2) answers nil, which objc2-metal's `architecture`
/// binding takes as never null and panics on.
pub(crate) fn architecture_name(device: &ProtocolObject<dyn MTLDevice>) -> String {
    // SAFETY: `architecture` is a property getter taking no arguments that returns an `MTLArchitecture` or nil.
    let architecture: Option<objc2::rc::Retained<objc2_metal::MTLArchitecture>> = unsafe { objc2::msg_send![device, architecture] };
    crate::pooled(|| {
        seismic_topology::resolve(
            &[("MTLDevice.architecture.name", &|| architecture.as_ref().map(|a| a.name().to_string()))],
            "MTLDevice.name",
            || device.name().to_string(),
        )
        .0
    })
}

/// The answers of `device`'s capability probes, under the key of everything
/// that determines them (this build's formation code, the device's name and
/// GPU architecture, and the OS build, which ships the Metal compiler): this
/// process's answers under that key, else `store`'s, else the probes' own,
/// run here once ([`probe_runs`]). Every answer a process has is held for
/// its life, so each key is read or probed once a process, and keys probe
/// apart. Answers are kept in `store` only when every probe reached a
/// verdict; otherwise a warning names the probes that did not, and a later
/// process probes again. Bytes under the key that do not decode are a miss.
/// A process's answers are its own whatever store a later call names: the
/// key covers what determines them, not where they are kept.
pub fn probe_answers(device: &crate::DeviceHandle, store: &dyn ArtifactStore) -> MetalProbeAnswers {
    static HELD: Mutex<BTreeMap<String, Arc<OnceLock<MetalProbeAnswers>>>> = Mutex::new(BTreeMap::new());
    let architecture = architecture_name(device.raw());
    let key = ArtifactKey::of(&[
        crate::toolchain::FORMATION_BUILD.as_bytes(),
        device.name().as_bytes(),
        architecture.as_bytes(),
        operating_system().as_bytes(),
    ]);
    let held = HELD
        .lock()
        .expect("held probe answers")
        .entry(key.as_str().to_owned())
        .or_default()
        .clone();
    held.get_or_init(|| {
        if let Some(bytes) = store.get(PROBES, &key) {
            match serde_json::from_slice(&bytes) {
                Ok(answers) => return answers,
                Err(error) => {
                    PROBE_MISSES.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(
                        device = %device.name(),
                        %error,
                        "stored Metal capability probe answers do not decode: a miss; probing again"
                    )
                }
            }
        }
        PROBE_RUNS.fetch_add(1, Ordering::Relaxed);
        let (answers, not_run) = crate::pooled(|| MetalProbeAnswers::probe(device));
        if not_run.is_empty() {
            let bytes = serde_json::to_vec(&answers).expect("probe answers serialize");
            store.put(PROBES, &key, &bytes);
        } else {
            tracing::warn!(
                device = %device.name(),
                not_run = %not_run.join(", "),
                "Metal capability probes did not run to the compiler's verdict; their answers serve \
                 this process only and are not kept, so a later process probes again"
            );
        }
        answers
    })
    .clone()
}

/// The times this process ran its devices' capability probes: once per
/// miss of both the store and the process's answers ([`probe_answers`]).
pub fn probe_runs() -> u64 {
    PROBE_RUNS.load(Ordering::Relaxed)
}

static PROBE_RUNS: AtomicU64 = AtomicU64::new(0);

/// The stored answers this process found damaged, which it probed again
/// ([`probe_answers`]).
pub fn probe_misses() -> u64 {
    PROBE_MISSES.load(Ordering::Relaxed)
}

static PROBE_MISSES: AtomicU64 = AtomicU64::new(0);

fn unsupported_language() -> TargetError {
    TargetError::UnsupportedToolchain(
        "the Metal compiler does not support the Metal 3.1 baseline".into(),
    )
}

/// The language versions the backend emits (Metal 3.1 baseline and newer),
/// highest first.
const LANGUAGE_VERSIONS: [LanguageVersion; 4] = [
    LanguageVersion::V4_1,
    LanguageVersion::V4_0,
    LanguageVersion::V3_2,
    LanguageVersion::V3_1,
];

/// How one probe came out.
enum Probe {
    Formed,
    /// A verdict against the probe: its library rejected by the compiler,
    /// or its pipeline refused by the device.
    Rejected,
    /// The compiler did not reach a verdict (interrupted, or its service
    /// failed): no answer. It names the error's domain and code.
    NotRun(String),
}

/// The `NSCocoaErrorDomain` codes of a broken connection to a service
/// (`NSXPCConnectionInterrupted`, `NSXPCConnectionInvalid`,
/// `NSXPCConnectionReplyInvalid`): the Metal compiler service failed, and
/// gave no verdict.
const XPC_FAILURES: [isize; 3] = [4097, 4099, 4101];

impl Probe {
    /// How a probe whose library failed to compile with `error` came out: a
    /// rejection for a compile failure or a language version the compiler
    /// does not support, both in the Metal library domain; otherwise not
    /// run.
    fn of_library(error: &NSError) -> Self {
        let library_domain = unsafe { MTLLibraryErrorDomain };
        let verdict = [MTLLibraryError::CompileFailure, MTLLibraryError::Unsupported]
            .iter()
            .any(|code| error.code() == code.0 as isize);
        match *error.domain() == *library_domain && verdict {
            true => Self::Rejected,
            false => Self::not_run(error),
        }
    }

    /// How a probe whose compiled library's pipeline failed to form with
    /// `error` came out: not run where the compiler service failed (the
    /// library domain's internal error, or a broken service connection);
    /// otherwise the device refused it, a rejection, whatever the domain
    /// its driver reports it in.
    fn of_pipeline(error: &NSError) -> Self {
        let library_domain = unsafe { MTLLibraryErrorDomain };
        let cocoa_domain = unsafe { objc2_foundation::NSCocoaErrorDomain };
        let service_failed = (*error.domain() == *library_domain
            && error.code() == MTLLibraryError::Internal.0 as isize)
            || (*error.domain() == *cocoa_domain && XPC_FAILURES.contains(&error.code()));
        if service_failed {
            return Self::not_run(error);
        }
        tracing::debug!(domain = %error.domain(), code = error.code(), "a Metal capability probe's pipeline was refused");
        Self::Rejected
    }

    fn not_run(error: &NSError) -> Self {
        Self::NotRun(format!("{} {}", error.domain(), error.code()))
    }
}

/// One probe kernel compiled at `language` and formed into a compute pipeline.
fn probe_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    language: LanguageVersion,
    function: &str,
    body: &str,
) -> Result<objc2::rc::Retained<ProtocolObject<dyn MTLComputePipelineState>>, Probe> {
    crate::pooled(|| {
        let source = NSString::from_str(&format!("{PROBE_PRELUDE}{body}"));
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&compile_options(language)))
            .map_err(|error| Probe::of_library(&error))?;
        let function = library
            .newFunctionWithName(&NSString::from_str(function))
            .unwrap_or_else(|| panic!("a compiled Metal probe library lacks its kernel `{function}`"));
        device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|error| Probe::of_pipeline(&error))
    })
}

/// One probe kernel compiled at `language`, and its pipeline formed where
/// `pipeline` ([`Probe::of_library`], [`Probe::of_pipeline`]).
fn probe(
    device: &ProtocolObject<dyn MTLDevice>,
    language: LanguageVersion,
    function: &str,
    body: &str,
    pipeline: bool,
) -> Probe {
    if pipeline {
        return match probe_pipeline(device, language, function, body) {
            Ok(_) => Probe::Formed,
            Err(outcome) => outcome,
        };
    }
    crate::pooled(|| {
        let source = NSString::from_str(&format!("{PROBE_PRELUDE}{body}"));
        let library = match device.newLibraryWithSource_options_error(&source, Some(&compile_options(language))) {
            Ok(library) => library,
            Err(error) => return Probe::of_library(&error),
        };
        let _function = library
            .newFunctionWithName(&NSString::from_str(function))
            .unwrap_or_else(|| panic!("a compiled Metal probe library lacks its kernel `{function}`"));
        Probe::Formed
    })
}

fn language_probe() -> String {
    "kernel void seismic_language_probe(device uint* output [[buffer(0)]]) { output[0] = 0u; }\n".into()
}

#[derive(Clone, Copy)]
enum ProbeDtype {
    F16,
    BF16,
    F32,
}

impl ProbeDtype {
    const ALL: [ProbeDtype; 3] = [ProbeDtype::F16, ProbeDtype::BF16, ProbeDtype::F32];

    fn msl(self) -> &'static str {
        match self {
            ProbeDtype::F16 => "half",
            ProbeDtype::BF16 => "bfloat",
            ProbeDtype::F32 => "float",
        }
    }

    fn dtype(self) -> DType {
        match self {
            ProbeDtype::F16 => DType::F16,
            ProbeDtype::BF16 => DType::BF16,
            ProbeDtype::F32 => DType::F32,
        }
    }
}

fn scalar_collective_probe(probe: ProbeDtype) -> String {
    let ty = probe.msl();
    format!(
        "kernel void seismic_scalar_probe(device {ty}* values [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {{ {ty} x = values[0]; values[0] = simd_shuffle(simd_sum(x) + simd_max(x) + simd_min(x), lane); }}\n"
    )
}

const BFLOAT_PROBE: &str = "kernel void seismic_bfloat_probe(device bfloat* values [[buffer(0)]]) { bfloat x = values[0]; values[0] = bfloat(fma(float(x), float(x), 1.0f)) * x; }\n";

fn matrix_transfer_probe(probe: ProbeDtype) -> String {
    let ty = probe.msl();
    format!(
        "kernel void seismic_matrix_transfer_probe(device {ty}* a [[buffer(0)]], device {ty}* c [[buffer(1)]]) {{ simdgroup_matrix<{ty}, 8, 8> f; simdgroup_load(f, a, 8); simdgroup_load(f, a, 8, ulong2(0, 0), true); simdgroup_store(f, c, 8); }}\n"
    )
}

fn matrix_combination_probe(accumulator: ProbeDtype, left: ProbeDtype, right: ProbeDtype) -> String {
    let (acc, l, r) = (accumulator.msl(), left.msl(), right.msl());
    format!(
        "kernel void seismic_matrix_probe(device {l}* a [[buffer(0)]], device {r}* b [[buffer(1)]], device {acc}* c [[buffer(2)]]) {{ simdgroup_matrix<{l}, 8, 8> af; simdgroup_matrix<{r}, 8, 8> bf; simdgroup_matrix<{acc}, 8, 8> cf; simdgroup_matrix<{acc}, 8, 8> df; simdgroup_load(af, a, 8); simdgroup_load(bf, b, 8); simdgroup_load(cf, c, 8); simdgroup_multiply_accumulate(df, af, bf, cf); simdgroup_store(df, c, 8); }}\n"
    )
}

/// The queries of a device's properties (`seismic_lang::device::metal`),
/// the tensor query answered by its probe ([`MetalProbeAnswers`]).
struct Queries<'d> {
    device: &'d ProtocolObject<dyn MTLDevice>,
    thread_execution_width: u64,
    max_threads_per_threadgroup: u64,
    tensor_matmul_forms: bool,
}

impl seismic_lang::device::metal::Queries for Queries<'_> {
    fn max_threadgroup_memory_length(&self) -> Option<u64> {
        Some(self.device.maxThreadgroupMemoryLength() as u64)
    }
    /// The cores resident launches are bound by
    /// ([`crate::registry_entry::gpu_cores`]).
    fn gpu_cores(&self) -> Option<u64> {
        Some(crate::registry_entry::gpu_cores(self.device.registryID()))
    }
    fn thread_execution_width(&self) -> Option<u64> {
        Some(self.thread_execution_width)
    }
    fn max_threads_per_threadgroup(&self) -> Option<u64> {
        Some(self.max_threads_per_threadgroup)
    }
    fn max_grid_dim(&self) -> Option<u64> {
        Some(MSL_GRID_INDEX_MAX)
    }
    fn apple10_family(&self) -> Option<bool> {
        Some(crate::pooled(|| self.device.supportsFamily(MTLGPUFamily::Apple10)))
    }
    fn tensor_matmul_forms(&self) -> Option<bool> {
        Some(self.tensor_matmul_forms)
    }
}

/// The device's properties, its tensor query answered by
/// `tensor_matmul_forms` (Metal declares no probes).
fn properties_at(
    device: &ProtocolObject<dyn MTLDevice>,
    thread_execution_width: u64,
    max_threads_per_threadgroup: u64,
    tensor_matmul_forms: bool,
) -> Properties {
    seismic_lang::device::metal::describe(
        &Queries {
            device,
            thread_execution_width,
            max_threads_per_threadgroup,
            tensor_matmul_forms,
        },
        &Default::default(),
    )
    .expect("every Metal property's query answers")
}

/// A `matmul2d` over a device and a threadgroup tensor into a cooperative
/// F32 destination: the tensor-operation facilities native sources use
/// under `SEISMIC_HAS_TENSOR_OPS`, which forms a pipeline where the GPU
/// executes them.
const TENSOR_PROBE: &str = "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
     kernel void seismic_tensor_probe(device bfloat* a [[buffer(0)]], device float* c [[buffer(1)]], uint t [[thread_index_in_threadgroup]]) { \
     threadgroup half b[256]; b[t % 256] = half(t); threadgroup_barrier(mem_flags::mem_threadgroup); \
     auto ta = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(a, dextents<int32_t, 2>(16, 16)); \
     auto tb = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(b, dextents<int32_t, 2>(16, 16)); \
     auto tc = tensor<device float, dextents<int32_t, 2>, tensor_inline>(c, dextents<int32_t, 2>(16, 16)); \
     constexpr auto d = mpp::tensor_ops::matmul2d_descriptor(16, 16, 16, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate); \
     mpp::tensor_ops::matmul2d<d, execution_simdgroups<1>> op; \
     auto acc = op.get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>(); \
     for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f; \
     op.run(ta, tb, acc); acc.store(tc); }\n";

/// A Metal 4 NAX `32x32x32` `int8_t x int8_t -> int32_t` `matmul2d` probe:
/// forms a compute pipeline only on Apple10+ NAX GPUs supporting native INT8
/// matrix acceleration.
const TENSOR_INT8_PROBE: &str = "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
     kernel void seismic_tensor_int8_probe(device int8_t* a [[buffer(0)]], device int32_t* c [[buffer(1)]], uint t [[thread_index_in_threadgroup]]) { \
     threadgroup int8_t b[1024]; b[t % 1024] = int8_t(t); threadgroup_barrier(mem_flags::mem_threadgroup); \
     auto ta = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(a, dextents<int32_t, 2>(32, 32)); \
     auto tb = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(b, dextents<int32_t, 2>(32, 32)); \
     auto tc = tensor<device int32_t, dextents<int32_t, 2>, tensor_inline>(c, dextents<int32_t, 2>(32, 32)); \
     constexpr auto d = mpp::tensor_ops::matmul2d_descriptor(32, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate); \
     mpp::tensor_ops::matmul2d<d, execution_simdgroups<1>> op; \
     auto acc = op.get_destination_cooperative_tensor<decltype(ta), decltype(tb), int32_t>(); \
     for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0; \
     op.run(ta, tb, acc); acc.store(tc); }\n";

/// Tensor-operation types and a cooperative destination, compiled only:
/// whether the compiler forms them, whatever the GPU executes.
const TENSOR_HEADERS_PROBE: &str = "#include <metal_tensor>\n\
     #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
     kernel void seismic_tensor_headers(device float* out [[buffer(0)]]) { \
     using shape = metal::extents<int32_t, 16, 16>; \
     using tile = metal::tensor<threadgroup half, shape, metal::tensor_inline>; \
     constexpr auto d = mpp::tensor_ops::matmul2d_descriptor(16, 16, 16, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate); \
     mpp::tensor_ops::matmul2d<d, metal::execution_simdgroups<1>> op; \
     auto acc = op.get_destination_cooperative_tensor<tile, tile, float>(); \
     out[0] = float(acc.get_capacity()); }\n";

#[cfg(test)]
mod probe_tests {
    use super::*;

    #[test]
    fn tensor_int8_probe_targets_32x32x32_s8_s8_s32_nax_matmul2d() {
        assert!(TENSOR_INT8_PROBE.contains("seismic_tensor_int8_probe"));
        assert!(TENSOR_INT8_PROBE.contains("device int8_t*"));
        assert!(TENSOR_INT8_PROBE.contains("threadgroup int8_t b[1024]"));
        assert!(TENSOR_INT8_PROBE.contains("matmul2d_descriptor(32, 32, 32,"));
        assert!(TENSOR_INT8_PROBE.contains("int32_t>()"));
    }

    #[test]
    fn metal_probe_answers_roundtrip_tensor_int8_matmul_forms() {
        let answers = MetalProbeAnswers::Accepted {
            language: LanguageVersion::V4_0,
            max_total_threads_per_threadgroup: 1024,
            thread_execution_width: 32,
            scalar_collective_dtypes: BTreeSet::new(),
            bfloat_arithmetic: true,
            matrix_dtypes: BTreeSet::new(),
            matrix_combinations: BTreeSet::new(),
            tensor_matmul_forms: true,
            tensor_int8_matmul_forms: true,
            tensor_headers_form: true,
        };
        let bytes = serde_json::to_vec(&answers).expect("serialize probe answers");
        let decoded: MetalProbeAnswers =
            serde_json::from_slice(&bytes).expect("deserialize probe answers");
        assert_eq!(decoded, answers);
    }

    #[test]
    fn metal_semantic_floor_enforces_apple7_and_metal3_1() {
        // Non-Apple7 GPUs (e.g. Intel/AMD Mac) are rejected.
        let err = admit_device_floor("AMD Radeon Pro", false, LanguageVersion::V3_2).unwrap_err();
        assert!(
            matches!(&err, TargetError::UnsupportedDevice(msg) if msg.contains("MTLGPUFamilyApple7")),
            "{err:?}"
        );
        // Language versions below Metal 3.1 are rejected.
        for old in [
            LanguageVersion::V2_3,
            LanguageVersion::V2_4,
            LanguageVersion::V3_0,
        ] {
            let err = admit_device_floor("Apple M1", true, old).unwrap_err();
            assert!(
                matches!(&err, TargetError::UnsupportedToolchain(msg) if msg.contains("Metal 3.1")),
                "{err:?}"
            );
        }
        // Apple7 + Metal 3.1/3.2/4.0/4.1 are admitted.
        for ok in [
            LanguageVersion::V3_1,
            LanguageVersion::V3_2,
            LanguageVersion::V4_0,
            LanguageVersion::V4_1,
        ] {
            admit_device_floor("Apple M1", true, ok).unwrap();
        }
        assert_eq!(LANGUAGE_VERSIONS.last(), Some(&LanguageVersion::V3_1));
    }
}


