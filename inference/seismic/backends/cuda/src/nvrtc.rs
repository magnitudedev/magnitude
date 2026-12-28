//! NVRTC: the bundled runtime compiler that forms authored CUDA C++ native
//! kernels for the opened device's exact architecture.
//!
//! NVRTC is an owned native dependency of the CUDA backend. It is loaded from
//! exactly one directory:
//!
//! - the installation's runtime directory, `runtime/` beside the executable's
//!   `bin/` directory (`<executable>/../runtime/`), where the release, the local
//!   development installation and every test layout place it; or
//! - the directory named by [`DIRECTORY_SETTING`], an explicit engine
//!   development setting for running outside an installation layout (for
//!   example a CUDA toolkit's library directory) that replaces the
//!   installation's runtime directory.
//!
//! There is no search-path fallback.
//!
//! The directory holds the NVRTC shared library (`libnvrtc.so.<major>` on
//! Linux, `nvrtc64_<major>0_0.dll` on Windows) and the builtins library of the
//! same release (`libnvrtc-builtins.so.<major>.<minor>` /
//! `nvrtc-builtins64_<major><minor>.dll`). NVRTC opens its builtins by file
//! name when it compiles; the loader binds the builtins from the same
//! directory first, so NVRTC never resolves them through the dynamic loader's
//! ambient search.

use seismic_native_target::library::LoadedLibrary;
use seismic_native_target::ToolchainUnavailable;
use std::ffi::{c_char, c_int, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

type NvrtcResult = c_int;
type Program = *mut std::ffi::c_void;

/// The NVRTC major version the backend bundles (release 13.5 on Windows ARM64,
/// where NVIDIA first shipped CUDA in the 13.x series; release 12.9 on all
/// other targets). It sets the driver floor: CUDA minor-version compatibility
/// guarantees its CUBIN on every driver of the same major
/// (`DriverApiVersion::MINIMUM`).
#[cfg(all(target_os = "windows", target_arch = "aarch64"))]
pub const BUNDLED_MAJOR: u32 = 13;

/// The NVRTC major version the backend bundles (release 12.9 on Linux and
/// Windows x64; release 13.5 on Windows ARM64). It sets the driver floor: CUDA
/// minor-version compatibility guarantees its CUBIN on every driver of the
/// same major (`DriverApiVersion::MINIMUM`).
#[cfg(not(all(target_os = "windows", target_arch = "aarch64")))]
pub const BUNDLED_MAJOR: u32 = 12;

/// Environment setting naming the directory that holds NVRTC and its
/// builtins, in place of the installation's runtime directory. It is an
/// engine development setting, not part of the installed runtime contract.
pub const DIRECTORY_SETTING: &str = "SEISMIC_NVRTC_DIRECTORY";

/// The NVRTC major versions accepted when [`DIRECTORY_SETTING`] overrides the
/// installation's runtime directory. [`BUNDLED_MAJOR`] is tried first so a
/// directory carrying both majors keeps the bundled ABI.
const OVERRIDE_MAJORS: &[u32] = match BUNDLED_MAJOR {
    12 => &[12, 13],
    13 => &[13],
    _ => unreachable!(),
};

/// The NVRTC shared library file name for CUDA `major`.
fn library_name(major: u32) -> String {
    if cfg!(target_os = "windows") {
        format!("nvrtc64_{major}0_0.dll")
    } else {
        format!("libnvrtc.so.{major}")
    }
}

/// The builtins library NVRTC `major.minor` opens by name.
fn builtins_library(major: u32, minor: u32) -> String {
    if cfg!(target_os = "windows") {
        format!("nvrtc-builtins64_{major}{minor}.dll")
    } else {
        format!("libnvrtc-builtins.so.{major}.{minor}")
    }
}

struct Nvrtc {
    error_string: unsafe extern "C" fn(NvrtcResult) -> *const c_char,
    create: unsafe extern "C" fn(
        *mut Program,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> NvrtcResult,
    destroy: unsafe extern "C" fn(*mut Program) -> NvrtcResult,
    compile: unsafe extern "C" fn(Program, c_int, *const *const c_char) -> NvrtcResult,
    log_size: unsafe extern "C" fn(Program, *mut usize) -> NvrtcResult,
    log: unsafe extern "C" fn(Program, *mut c_char) -> NvrtcResult,
    cubin_size: unsafe extern "C" fn(Program, *mut usize) -> NvrtcResult,
    cubin: unsafe extern "C" fn(Program, *mut c_char) -> NvrtcResult,
    ptx_size: unsafe extern "C" fn(Program, *mut usize) -> NvrtcResult,
    ptx: unsafe extern "C" fn(Program, *mut c_char) -> NvrtcResult,
    add_name_expression: unsafe extern "C" fn(Program, *const c_char) -> NvrtcResult,
    get_lowered_name:
        unsafe extern "C" fn(Program, *const c_char, *mut *const c_char) -> NvrtcResult,
    arch_count: unsafe extern "C" fn(*mut c_int) -> NvrtcResult,
    archs: unsafe extern "C" fn(*mut c_int) -> NvrtcResult,
    /// `(major, minor)` as reported by the loaded library.
    release: (u32, u32),
    /// Keeps the builtins bound for NVRTC's by-name open.
    _builtins: LoadedLibrary,
    _library: LoadedLibrary,
}

// Function pointers into libraries kept alive by the same value. NVRTC
// programs are created and destroyed per compilation; the API is thread-safe
// for distinct programs.
unsafe impl Send for Nvrtc {}
unsafe impl Sync for Nvrtc {}

static NVRTC: OnceLock<Result<Arc<Nvrtc>, ToolchainUnavailable>> = OnceLock::new();

/// The installation directory, beside `bin/`, that holds NVRTC.
const RUNTIME_DIRECTORY: &str = "runtime";

/// Where NVRTC is loaded from and which CUDA major versions that source
/// permits.
#[derive(Clone, Debug, PartialEq, Eq)]
struct NvrtcSource {
    directory: PathBuf,
    allowed_majors: &'static [u32],
}

/// The one directory and major-version policy NVRTC is loaded from.
fn source() -> Result<NvrtcSource, ToolchainUnavailable> {
    resolve_source(std::env::var_os(DIRECTORY_SETTING), std::env::current_exe)
}

/// The development setting when present (accepting [`OVERRIDE_MAJORS`]),
/// otherwise the runtime directory of the installation whose `bin/` holds
/// `executable` (strictly requiring [`BUNDLED_MAJOR`]).
fn resolve_source(
    setting: Option<std::ffi::OsString>,
    executable: impl FnOnce() -> std::io::Result<PathBuf>,
) -> Result<NvrtcSource, ToolchainUnavailable> {
    if let Some(directory) = setting {
        return Ok(NvrtcSource {
            directory: PathBuf::from(directory),
            allowed_majors: OVERRIDE_MAJORS,
        });
    }
    let executable = executable().map_err(|error| ToolchainUnavailable::Unlocated {
        reason: format!("the executable path is unavailable: {error}"),
    })?;
    let root = executable
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| ToolchainUnavailable::Unlocated {
            reason: format!(
                "{} is not inside an installation's bin directory",
                executable.display()
            ),
        })?;
    Ok(NvrtcSource {
        directory: root.join(RUNTIME_DIRECTORY),
        allowed_majors: &[BUNDLED_MAJOR],
    })
}

/// Find the first NVRTC shared library present in `directory` among
/// `allowed_majors`, returning `(major, library_file_name)`.
fn select_library(
    directory: &Path,
    allowed_majors: &[u32],
) -> Result<(u32, String), ToolchainUnavailable> {
    for &major in allowed_majors {
        let name = library_name(major);
        if directory.join(&name).is_file() {
            return Ok((major, name));
        }
    }
    let expected = allowed_majors
        .iter()
        .map(|&major| library_name(major))
        .collect::<Vec<_>>()
        .join(" or ");
    Err(ToolchainUnavailable::Missing {
        library: expected,
        directory: directory.to_path_buf(),
    })
}

fn validate_release(
    expected_major: u32,
    library: &str,
    path: &Path,
    major: c_int,
    minor: c_int,
) -> Result<(u32, u32), ToolchainUnavailable> {
    let (Ok(major), Ok(minor)) = (u32::try_from(major), u32::try_from(minor)) else {
        return Err(ToolchainUnavailable::Unusable {
            library: library.to_owned(),
            path: path.to_path_buf(),
            reason: format!("nvrtcVersion returned negative release {major}.{minor}"),
        });
    };
    if major != expected_major {
        return Err(ToolchainUnavailable::IncompatibleVersion {
            library: library.to_owned(),
            path: path.to_path_buf(),
            found: format!("{major}.{minor}"),
            required: format!("{expected_major}.x"),
        });
    }
    Ok((major, minor))
}

fn open(directory: &Path, library: &str) -> Result<(PathBuf, LoadedLibrary), ToolchainUnavailable> {
    let path = directory.join(library);
    if !path.is_file() {
        return Err(ToolchainUnavailable::Missing {
            library: library.to_owned(),
            directory: directory.to_path_buf(),
        });
    }
    // Both libraries are NVIDIA's documented redistributable C ABI. On Windows,
    // `open_from_directory` pins dependency search to `directory`, AppDir, and
    // System32 (`LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`).
    let loaded = unsafe { LoadedLibrary::open_from_directory(directory, library) }.map_err(|error| {
        ToolchainUnavailable::Unusable {
            library: library.to_owned(),
            path: path.clone(),
            reason: error.to_string(),
        }
    })?;
    Ok((loaded.path().to_path_buf(), loaded))
}

fn load_from(source: &NvrtcSource) -> Result<Nvrtc, ToolchainUnavailable> {
    let (expected_major, library_file) =
        select_library(&source.directory, source.allowed_majors)?;
    let (path, library) = open(&source.directory, &library_file)?;
    macro_rules! symbol {
        ($name:literal) => {
            *unsafe { library.get(concat!($name, "\0").as_bytes()) }.map_err(|error| {
                ToolchainUnavailable::Unusable {
                    library: library_file.clone(),
                    path: path.clone(),
                    reason: format!("{}: {error}", $name),
                }
            })?
        };
    }
    let version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> NvrtcResult =
        symbol!("nvrtcVersion");
    let (mut major, mut minor) = (0, 0);
    if unsafe { version(&mut major, &mut minor) } != 0 {
        return Err(ToolchainUnavailable::Unusable {
            library: library_file,
            path,
            reason: "nvrtcVersion failed".into(),
        });
    }
    let release = validate_release(expected_major, &library_file, &path, major, minor)?;
    let (_, builtins) = open(&source.directory, &builtins_library(release.0, release.1))?;
    Ok(Nvrtc {
        error_string: symbol!("nvrtcGetErrorString"),
        create: symbol!("nvrtcCreateProgram"),
        destroy: symbol!("nvrtcDestroyProgram"),
        compile: symbol!("nvrtcCompileProgram"),
        log_size: symbol!("nvrtcGetProgramLogSize"),
        log: symbol!("nvrtcGetProgramLog"),
        cubin_size: symbol!("nvrtcGetCUBINSize"),
        cubin: symbol!("nvrtcGetCUBIN"),
        ptx_size: symbol!("nvrtcGetPTXSize"),
        ptx: symbol!("nvrtcGetPTX"),
        add_name_expression: symbol!("nvrtcAddNameExpression"),
        get_lowered_name: symbol!("nvrtcGetLoweredName"),
        arch_count: symbol!("nvrtcGetNumSupportedArchs"),
        archs: symbol!("nvrtcGetSupportedArchs"),
        release,
        _builtins: builtins,
        _library: library,
    })
}

impl Nvrtc {
    fn get() -> Result<Arc<Self>, ToolchainUnavailable> {
        NVRTC
            .get_or_init(|| load_from(&source()?).map(Arc::new))
            .clone()
    }

    fn describe(&self, result: NvrtcResult) -> String {
        let text = unsafe { (self.error_string)(result) };
        if text.is_null() {
            format!("NVRTC error {result}")
        } else {
            unsafe { CStr::from_ptr(text) }
                .to_string_lossy()
                .into_owned()
        }
    }

    fn check(&self, result: NvrtcResult, operation: &'static str) -> Result<(), NvrtcError> {
        if result == 0 {
            Ok(())
        } else {
            Err(NvrtcError::Call {
                operation,
                message: self.describe(result),
            })
        }
    }

    fn supported_architectures(&self) -> Result<Vec<u32>, NvrtcError> {
        let mut count = 0;
        self.check(
            unsafe { (self.arch_count)(&mut count) },
            "architecture count",
        )?;
        let mut archs = vec![0 as c_int; usize::try_from(count).unwrap_or(0)];
        self.check(unsafe { (self.archs)(archs.as_mut_ptr()) }, "architectures")?;
        Ok(archs.into_iter().map(|arch| arch as u32).collect())
    }
}

/// A failed native CUDA formation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NvrtcError {
    Unavailable(ToolchainUnavailable),
    /// The device's architecture is outside the loaded NVRTC's target set.
    UnsupportedArchitecture {
        architecture: u32,
        supported: Vec<u32>,
    },
    /// NVRTC rejected the source; `log` is its program log.
    Compilation {
        log: String,
    },
    /// An NVRTC API call other than compilation failed.
    Call {
        operation: &'static str,
        message: String,
    },
}

impl std::fmt::Display for NvrtcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(error) => write!(f, "NVRTC is unavailable: {error}"),
            Self::UnsupportedArchitecture {
                architecture,
                supported,
            } => write!(
                f,
                "architecture sm_{architecture} is not supported by the loaded NVRTC ({supported:?})"
            ),
            Self::Compilation { log } => write!(f, "NVRTC compilation failed:\n{log}"),
            Self::Call { operation, message } => write!(f, "NVRTC {operation}: {message}"),
        }
    }
}

/// Options fixed for every native formation. Numerics-changing defaults are
/// pinned to IEEE-preserving values; kernels contract explicitly with
/// `seismic_fma_rn` (or use the explicit approximate helpers) where their
/// numerical contract allows. These options are part of every CUDA native
/// artifact identity.
pub const COMPILE_OPTIONS: &[&str] = &[
    "--std=c++17",
    "--fmad=false",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
];

/// How NVRTC targets a device architecture: directly to a native CUBIN when
/// NVRTC supports `sm_<architecture>`, or to forward-compatible baseline PTX
/// (`compute_<virtual_architecture>`) linked by the CUDA driver's JIT when the
/// device's architecture is newer than NVRTC's native target set (for example
/// Jetson AGX Thor `sm_110` or future architectures on bundled NVRTC 12.9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormationTarget {
    /// Direct CUBIN for `sm_<architecture>` (or `sm_<architecture>a` from 90 up).
    Cubin { architecture: u32 },
    /// Forward-compatible baseline PTX for `compute_<virtual_architecture>`,
    /// linked to a native CUBIN for `sm_<device_architecture>` by the driver JIT.
    Ptx {
        device_architecture: u32,
        virtual_architecture: u32,
    },
}

impl FormationTarget {
    /// The target device's numeric compute capability (`major * 10 + minor`).
    pub const fn device_architecture(self) -> u32 {
        match self {
            Self::Cubin { architecture } => architecture,
            Self::Ptx {
                device_architecture,
                ..
            } => device_architecture,
        }
    }

    /// The `-arch=...` value passed to NVRTC.
    pub fn nvrtc_arch_flag(self) -> String {
        match self {
            Self::Cubin { architecture } => target(architecture),
            Self::Ptx {
                virtual_architecture,
                ..
            } => format!("compute_{virtual_architecture}"),
        }
    }

    /// Whether this formation compiles natively for the `sm_12x` architecture-
    /// specific feature set (`sm_120a`/`sm_121a`), which enables `PROJECTION_FP4_MMA`.
    pub const fn supports_fp4_mma(self) -> bool {
        matches!(self, Self::Cubin { architecture } if architecture / 10 == 12)
    }

    /// Whether NVRTC emits forward-compatible PTX for the driver JIT rather
    /// than a native CUBIN directly.
    pub const fn is_ptx(self) -> bool {
        matches!(self, Self::Ptx { .. })
    }
}

/// Everything about one NVRTC formation that determines its output besides
/// the source: the compiler release, the target and the options.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Formation {
    pub release: (u32, u32),
    pub target: FormationTarget,
    pub options: &'static [&'static str],
}

impl Formation {
    /// A direct-CUBIN formation for `architecture` under `release` and
    /// [`COMPILE_OPTIONS`].
    pub const fn cubin(release: (u32, u32), architecture: u32) -> Self {
        Self {
            release,
            target: FormationTarget::Cubin { architecture },
            options: COMPILE_OPTIONS,
        }
    }

    /// The oldest CUDA driver API guaranteed to accept this formation's output:
    /// - direct CUBINs follow CUDA minor-version compatibility
    ///   ([`crate::DriverApiVersion::MINIMUM`], e.g. CUDA 12.0 / R525);
    /// - forward-compatible PTX carries NVRTC's own PTX ISA revision, which
    ///   requires a driver at least as new as NVRTC's `(major, minor)` release.
    pub const fn minimum_driver_api(&self) -> crate::DriverApiVersion {
        match self.target {
            FormationTarget::Cubin { .. } => crate::DriverApiVersion(self.release.0 * 1000),
            FormationTarget::Ptx { .. } => {
                crate::DriverApiVersion(self.release.0 * 1000 + self.release.1 * 10)
            }
        }
    }

    /// Check that `driver_api` meets [`Self::minimum_driver_api`], returning a
    /// human-readable explanation if the driver is too old for this formation.
    pub fn check_driver_api(&self, driver_api: crate::DriverApiVersion) -> Result<(), String> {
        let required = self.minimum_driver_api();
        if driver_api >= required {
            return Ok(());
        }
        let output = match self.target {
            FormationTarget::Cubin { .. } => "CUBIN",
            FormationTarget::Ptx { .. } => "forward-compatible PTX",
        };
        Err(format!(
            "driver API {driver_api} is below {required}: \
             {output} from NVRTC {}.{} for sm_{} requires a CUDA {required} driver",
            self.release.0,
            self.release.1,
            self.target.device_architecture(),
        ))
    }

    /// Whether this formation enables `sm_12xa` FP4 MMA instructions.
    pub const fn supports_fp4_mma(&self) -> bool {
        self.target.supports_fp4_mma()
    }
}

impl std::fmt::Display for Formation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.target {
            FormationTarget::Cubin { architecture } => write!(
                f,
                "nvrtc {}.{};{};{}",
                self.release.0,
                self.release.1,
                target(architecture),
                self.options.join(" ")
            ),
            FormationTarget::Ptx {
                device_architecture,
                virtual_architecture,
            } => write!(
                f,
                "nvrtc {}.{};compute_{virtual_architecture}->sm_{device_architecture};{}",
                self.release.0,
                self.release.1,
                self.options.join(" ")
            ),
        }
    }
}

/// Minimum compute capability of the CUDA backend's baseline kernels (`sm_80`).
const BASELINE_FLOOR: u32 = 80;

/// Whether `architecture` is a stable, forward-compatible baseline virtual
/// architecture for PTX emission (`compute_<architecture>` without `a`/`f`):
///
/// - At or above the `sm_80` kernel floor (`cp.async`, `mma.sync` bf16/f16/s8).
/// - A `.0` major baseline (`compute_80`, `compute_90`, `compute_100`, ...)
///   or `compute_89` (Ada baseline adding FP8 E4M3 conversions). Excludes
///   minor-specific or renamed targets such as `101` (which CUDA 13 replaced
///   with `110`) and `103`.
/// - Excludes the `12x` family (`120`/`121`), because CUDA kernel sources gate
///   `sm_120a`/`sm_121a` architecture-specific FP4 MMA instructions on
///   `__CUDA_ARCH__ / 100 == 12`, which are illegal in baseline PTX and not
///   forward-compatible beyond `12x`.
const fn is_forward_compatible_ptx_baseline(architecture: u32) -> bool {
    architecture >= BASELINE_FLOOR
        && architecture / 10 != 12
        && (architecture.is_multiple_of(10) || architecture == 89)
}

/// Resolve the NVRTC target for `device_architecture` against NVRTC's
/// `supported` architecture list.
///
/// Prefers a direct CUBIN when `supported` contains `device_architecture`;
/// otherwise selects the highest forward-compatible baseline virtual
/// architecture strictly below `device_architecture` in `supported`.
pub(crate) fn select_target(device_architecture: u32, supported: &[u32]) -> Option<FormationTarget> {
    if supported.contains(&device_architecture) {
        return Some(FormationTarget::Cubin {
            architecture: device_architecture,
        });
    }
    let virtual_architecture = supported
        .iter()
        .copied()
        .filter(|&arch| arch < device_architecture && is_forward_compatible_ptx_baseline(arch))
        .max()?;
    Some(FormationTarget::Ptx {
        device_architecture,
        virtual_architecture,
    })
}

/// The NVRTC target of `sm_<architecture>`: from compute capability 9.0 its
/// architecture-specific feature set (`sm_<architecture>a`), so a kernel may
/// use every instruction of the device it is compiled for (FP4 block-scaled
/// MMA on sm_120 and sm_121). The CUBIN runs on that architecture alone, as
/// every formation's does.
fn target(architecture: u32) -> String {
    if architecture_specific(architecture) {
        format!("sm_{architecture}a")
    } else {
        format!("sm_{architecture}")
    }
}

/// Whether the target of `sm_<architecture>` is its architecture-specific
/// feature set ([`target`]).
fn architecture_specific(architecture: u32) -> bool {
    architecture >= 90
}

/// The macros device compilation guarantees across supported CUDA toolkits
/// (including CUDA 12.8, which does not predefine CUDA 12.9's
/// `__CUDA_ARCH_SPECIFIC__` / `__CUDA_ARCH_FAMILY_SPECIFIC__` for `sm_*a`):
/// only `__CUDA_ARCH__`. Keeping this list to guaranteed macros lets native
/// coverage reject version-specific macros that would silently evaluate to 0
/// on older toolkits.
pub const ARCHITECTURE_MACROS: [&str; 1] = ["__CUDA_ARCH__"];

/// [`ARCHITECTURE_MACROS`] as `sm_<architecture>`'s target defines them.
pub fn architecture_macros(architecture: u32) -> Vec<(&'static str, u32)> {
    vec![("__CUDA_ARCH__", architecture * 10)]
}

/// What one NVRTC compilation produced.
pub enum CompiledOutput {
    /// Native CUBIN bytes ready for `cuModuleLoadData`.
    Cubin(Vec<u8>),
    /// Forward-compatible PTX text to link into a native CUBIN through the
    /// CUDA driver's JIT (`compile_image`).
    Ptx(String),
}

/// A compiled NVRTC output and the formation that produced it.
pub struct Compiled {
    pub output: CompiledOutput,
    pub formation: Formation,
    /// Linker symbols in the same order as the requested name expressions.
    pub lowered_names: Vec<String>,
}

/// A CUBIN (or NUL-terminated PTX fallback image) and the formation that produced it.
pub struct Cubin {
    pub image: Vec<u8>,
    pub formation: Formation,
    /// Linker symbols in the same order as the requested name expressions.
    pub lowered_names: Vec<String>,
}

/// The formation NVRTC of the resolved directory applies for
/// `sm_<architecture>`, without compiling: what, with the source, determines
/// its output.
pub fn formation(architecture: u32) -> Result<Formation, NvrtcError> {
    let nvrtc = Nvrtc::get().map_err(NvrtcError::Unavailable)?;
    let supported = nvrtc.supported_architectures()?;
    let target = select_target(architecture, &supported).ok_or(
        NvrtcError::UnsupportedArchitecture {
            architecture,
            supported,
        },
    )?;
    Ok(Formation {
        release: nvrtc.release,
        target,
        options: COMPILE_OPTIONS,
    })
}

/// The architectures the NVRTC of the resolved directory compiles for.
pub fn supported_architectures() -> Result<Vec<u32>, NvrtcError> {
    Nvrtc::get()
        .map_err(NvrtcError::Unavailable)?
        .supported_architectures()
}

/// The `(major, minor)` release of the NVRTC of the resolved directory.
pub fn release() -> Result<(u32, u32), NvrtcError> {
    Nvrtc::get()
        .map(|nvrtc| nvrtc.release)
        .map_err(NvrtcError::Unavailable)
}

/// Compile `source` for `sm_<architecture>` with the NVRTC of the resolved
/// directory, producing either a direct CUBIN or forward-compatible baseline
/// PTX ([`CompiledOutput`]), requesting each kernel by a C++ name expression
/// (a plain `extern "C"` name or a template instance). NVRTC gives their
/// linker symbols back in request order; callers retain those symbols
/// alongside the image when keeping it.
///
/// The compile runs on the thread that asks for it. A compile allocates and
/// frees tens of megabytes of host heap, which an allocator keeps for the
/// thread that freed it, so whoever owns a span of formation owns the
/// threads it compiles on and returns what they freed when it is done
/// ([`seismic_native_target::workers::Workers`],
/// [`seismic_native_target::process::return_freed_pages`]): this module
/// starts no thread and keeps none.
pub fn compile_named(
    source: &str,
    name: &str,
    architecture: u32,
    expressions: &[&str],
) -> Result<Compiled, NvrtcError> {
    Nvrtc::get()
        .map_err(NvrtcError::Unavailable)?
        .compile(source, name, architecture, expressions)
}

/// Compile `source` through NVRTC using an explicit [`FormationTarget`].
#[cfg(test)]
pub(crate) fn compile_target(
    source: &str,
    name: &str,
    formation_target: FormationTarget,
    expressions: &[&str],
) -> Result<Compiled, NvrtcError> {
    Nvrtc::get()
        .map_err(NvrtcError::Unavailable)?
        .compile_for_target(source, name, formation_target, expressions)
}

/// Compile `source` to a loadable image for `sm_<architecture>` (a direct
/// CUBIN when NVRTC supports `architecture`, or NUL-terminated PTX when
/// targeting a newer architecture via PTX forward-compatibility).
pub fn compile_cubin_named(
    source: &str,
    name: &str,
    architecture: u32,
    expressions: &[&str],
) -> Result<Cubin, NvrtcError> {
    let compiled = compile_named(source, name, architecture, expressions)?;
    let image = match compiled.output {
        CompiledOutput::Cubin(image) => image,
        CompiledOutput::Ptx(ptx) => CString::new(ptx)
            .map_err(|_| NvrtcError::Compilation {
                log: "NVRTC PTX output contains an interior NUL byte".into(),
            })?
            .into_bytes_with_nul(),
    };
    Ok(Cubin {
        image,
        formation: compiled.formation,
        lowered_names: compiled.lowered_names,
    })
}

impl Nvrtc {
    fn compile(
        &self,
        source: &str,
        name: &str,
        architecture: u32,
        expressions: &[&str],
    ) -> Result<Compiled, NvrtcError> {
        let supported = self.supported_architectures()?;
        let formation_target = select_target(architecture, &supported).ok_or(
            NvrtcError::UnsupportedArchitecture {
                architecture,
                supported,
            },
        )?;
        self.compile_for_target(source, name, formation_target, expressions)
    }

    fn compile_for_target(
        &self,
        source: &str,
        name: &str,
        formation_target: FormationTarget,
        expressions: &[&str],
    ) -> Result<Compiled, NvrtcError> {
        let nvrtc = self;
        let source = CString::new(source).map_err(|_| NvrtcError::Compilation {
            log: "native source contains a NUL byte".into(),
        })?;
        let name = CString::new(name).map_err(|_| NvrtcError::Compilation {
            log: "native source name contains a NUL byte".into(),
        })?;
        let mut program: Program = std::ptr::null_mut();
        nvrtc.check(
            unsafe {
                (nvrtc.create)(
                    &mut program,
                    source.as_ptr(),
                    name.as_ptr(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                )
            },
            "program creation",
        )?;
        struct Owned<'a>(&'a Nvrtc, Program);
        impl Drop for Owned<'_> {
            fn drop(&mut self) {
                unsafe { (self.0.destroy)(&mut self.1) };
            }
        }
        let owned = Owned(nvrtc, program);
        let names = expressions
            .iter()
            .map(|expression| {
                CString::new(*expression).map_err(|_| NvrtcError::Compilation {
                    log: "native kernel name expression contains a NUL byte".into(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        for expression in &names {
            nvrtc.check(
                unsafe { (nvrtc.add_name_expression)(owned.1, expression.as_ptr()) },
                "add name expression",
            )?;
        }
        let arch = CString::new(format!("-arch={}", formation_target.nvrtc_arch_flag()))
            .expect("no NUL");
        let fixed = COMPILE_OPTIONS
            .iter()
            .map(|option| CString::new(*option).expect("no NUL"))
            .collect::<Vec<_>>();
        let options = std::iter::once(arch.as_ptr())
            .chain(fixed.iter().map(|option| option.as_ptr()))
            .collect::<Vec<_>>();
        let status = unsafe { (nvrtc.compile)(owned.1, options.len() as c_int, options.as_ptr()) };
        if status != 0 {
            let mut size = 0usize;
            unsafe { (nvrtc.log_size)(owned.1, &mut size) };
            let mut log = vec![0u8; size.max(1)];
            unsafe { (nvrtc.log)(owned.1, log.as_mut_ptr().cast()) };
            let end = log.iter().position(|byte| *byte == 0).unwrap_or(log.len());
            return Err(NvrtcError::Compilation {
                log: format!(
                    "{}\n{}",
                    nvrtc.describe(status),
                    String::from_utf8_lossy(&log[..end])
                ),
            });
        }
        let lowered_names = names
            .iter()
            .map(|expression| {
                let mut lowered = std::ptr::null();
                nvrtc.check(
                    unsafe { (nvrtc.get_lowered_name)(owned.1, expression.as_ptr(), &mut lowered) },
                    "get lowered name",
                )?;
                if lowered.is_null() {
                    return Err(NvrtcError::Compilation {
                        log: "NVRTC returned a null lowered kernel name".into(),
                    });
                }
                Ok(unsafe { CStr::from_ptr(lowered) }
                    .to_string_lossy()
                    .into_owned())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let output = match formation_target {
            FormationTarget::Cubin { .. } => {
                let mut size = 0usize;
                nvrtc.check(
                    unsafe { (nvrtc.cubin_size)(owned.1, &mut size) },
                    "CUBIN size",
                )?;
                let mut image = vec![0u8; size];
                nvrtc.check(
                    unsafe { (nvrtc.cubin)(owned.1, image.as_mut_ptr().cast()) },
                    "CUBIN",
                )?;
                CompiledOutput::Cubin(image)
            }
            FormationTarget::Ptx { .. } => {
                let mut size = 0usize;
                nvrtc.check(
                    unsafe { (nvrtc.ptx_size)(owned.1, &mut size) },
                    "PTX size",
                )?;
                let mut buffer = vec![0u8; size.max(1)];
                nvrtc.check(
                    unsafe { (nvrtc.ptx)(owned.1, buffer.as_mut_ptr().cast()) },
                    "PTX",
                )?;
                let end = buffer
                    .iter()
                    .position(|byte| *byte == 0)
                    .unwrap_or(buffer.len());
                CompiledOutput::Ptx(String::from_utf8_lossy(&buffer[..end]).into_owned())
            }
        };
        // The compile holds its program and what it formed: a reading of
        // the footprint here is in the peak where the peak is of readings.
        if seismic_native_target::process::ProcessMemory::PEAK_IS_SAMPLED {
            seismic_native_target::process::ProcessMemory::footprint_now();
        }
        Ok(Compiled {
            output,
            lowered_names,
            formation: Formation {
                release: nvrtc.release,
                target: formation_target,
                options: COMPILE_OPTIONS,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn installation_root() -> PathBuf {
        std::env::temp_dir().join("seismic-nvrtc-installation")
    }

    /// Formation targets `sm_<arch>` (and `sm_<arch>a` from 90 up), while the
    /// guaranteed architecture macro across supported toolkits (including CUDA
    /// 12.8) is `__CUDA_ARCH__`.
    #[test]
    fn the_architecture_macros_are_those_of_the_formation_target() {
        assert_eq!(target(86), "sm_86");
        assert_eq!(architecture_macros(86), [("__CUDA_ARCH__", 860)]);
        assert_eq!(target(121), "sm_121a");
        assert_eq!(architecture_macros(121), [("__CUDA_ARCH__", 1210)]);
    }

    #[test]
    fn select_target_uses_direct_cubin_for_supported_and_baseline_ptx_for_newer_architectures() {
        // Exact supported list reported by bundled NVRTC 12.9.
        let nvrtc_12_9 = [
            50, 52, 53, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90, 100, 101, 103, 120, 121,
        ];

        // Every natively supported architecture compiles directly to CUBIN.
        for arch in [80, 86, 87, 89, 90, 100, 103, 120, 121] {
            assert_eq!(
                select_target(arch, &nvrtc_12_9),
                Some(FormationTarget::Cubin { architecture: arch }),
                "sm_{arch}"
            );
        }

        // Jetson AGX Thor (sm_110) is not in NVRTC 12.9: selects forward-compatible
        // compute_100 baseline PTX (skipping renamed sm_101 and minor sm_103).
        let thor = select_target(110, &nvrtc_12_9).expect("sm_110 resolves to PTX");
        assert_eq!(
            thor,
            FormationTarget::Ptx {
                device_architecture: 110,
                virtual_architecture: 100,
            }
        );
        assert_eq!(thor.nvrtc_arch_flag(), "compute_100");
        assert!(!thor.supports_fp4_mma());
        assert!(thor.is_ptx());

        // Future architectures beyond 12.x (e.g. Rubin sm_130) must skip 120/121
        // so PROJECTION_FP4_MMA (__CUDA_ARCH__/100 == 12) does not fire on baseline PTX.
        let rubin = select_target(130, &nvrtc_12_9).expect("sm_130 resolves to PTX");
        assert_eq!(
            rubin,
            FormationTarget::Ptx {
                device_architecture: 130,
                virtual_architecture: 100,
            }
        );
        assert_eq!(rubin.nvrtc_arch_flag(), "compute_100");
        assert!(!rubin.supports_fp4_mma());

        // Older NVRTC (e.g. 12.4 ending at sm_90) targeting sm_110 or sm_120 selects compute_90.
        let nvrtc_12_4 = [50, 60, 70, 75, 80, 86, 87, 89, 90];
        assert_eq!(
            select_target(110, &nvrtc_12_4),
            Some(FormationTarget::Ptx {
                device_architecture: 110,
                virtual_architecture: 90,
            })
        );
        let sm120_via_ptx = select_target(120, &nvrtc_12_4).expect("sm_120 via PTX");
        assert_eq!(
            sm120_via_ptx,
            FormationTarget::Ptx {
                device_architecture: 120,
                virtual_architecture: 90,
            }
        );
        assert!(
            !sm120_via_ptx.supports_fp4_mma(),
            "PTX fallback on sm_120 must not claim sm_120a FP4 MMA support"
        );

        // NVRTC lacking any baseline >= sm_80 below target returns None.
        assert_eq!(select_target(80, &[50, 60, 70, 75]), None);
        assert_eq!(select_target(110, &[50, 60, 70, 75]), None);
        // Unlisted architecture below sm_80 does not fall back to PTX.
        assert_eq!(select_target(78, &[50, 60, 70, 75, 80, 90]), None);
    }

    #[test]
    fn formation_identity_and_driver_floor_reflect_cubin_vs_ptx_mode() {
        let cubin = Formation::cubin((12, 9), 120);
        assert_eq!(cubin.minimum_driver_api(), crate::DriverApiVersion(12_000));
        assert!(cubin.supports_fp4_mma());
        assert!(cubin.to_string().starts_with("nvrtc 12.9;sm_120a;--std=c++17"));

        let cubin_13 = Formation::cubin((13, 5), 121);
        assert_eq!(cubin_13.minimum_driver_api(), crate::DriverApiVersion(13_000));
        assert!(cubin_13.supports_fp4_mma());
        assert!(cubin_13.to_string().starts_with("nvrtc 13.5;sm_121a;--std=c++17"));

        let ptx = Formation {
            release: (12, 9),
            target: FormationTarget::Ptx {
                device_architecture: 110,
                virtual_architecture: 100,
            },
            options: COMPILE_OPTIONS,
        };
        assert_eq!(ptx.minimum_driver_api(), crate::DriverApiVersion(12_090));
        assert!(!ptx.supports_fp4_mma());
        assert!(
            ptx.to_string()
                .starts_with("nvrtc 12.9;compute_100->sm_110;--std=c++17")
        );
    }

    #[test]
    fn bundled_nvrtc_library_and_builtins_match_target_platform() {
        #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
        {
            assert_eq!(BUNDLED_MAJOR, 13);
            assert_eq!(OVERRIDE_MAJORS, &[13]);
            assert_eq!(library_name(BUNDLED_MAJOR), "nvrtc64_130_0.dll");
        }
        #[cfg(all(target_os = "windows", not(target_arch = "aarch64")))]
        {
            assert_eq!(BUNDLED_MAJOR, 12);
            assert_eq!(OVERRIDE_MAJORS, &[12, 13]);
            assert_eq!(library_name(BUNDLED_MAJOR), "nvrtc64_120_0.dll");
        }
        #[cfg(not(target_os = "windows"))]
        {
            assert_eq!(BUNDLED_MAJOR, 12);
            assert_eq!(OVERRIDE_MAJORS, &[12, 13]);
            assert_eq!(library_name(BUNDLED_MAJOR), "libnvrtc.so.12");
        }

        if cfg!(target_os = "windows") {
            assert_eq!(library_name(12), "nvrtc64_120_0.dll");
            assert_eq!(library_name(13), "nvrtc64_130_0.dll");
            assert_eq!(builtins_library(12, 9), "nvrtc-builtins64_129.dll");
            assert_eq!(builtins_library(13, 0), "nvrtc-builtins64_130.dll");
            assert_eq!(builtins_library(13, 5), "nvrtc-builtins64_135.dll");
        } else {
            assert_eq!(library_name(12), "libnvrtc.so.12");
            assert_eq!(library_name(13), "libnvrtc.so.13");
            assert_eq!(builtins_library(12, 9), "libnvrtc-builtins.so.12.9");
            assert_eq!(builtins_library(13, 0), "libnvrtc-builtins.so.13.0");
            assert_eq!(builtins_library(13, 5), "libnvrtc-builtins.so.13.5");
        }
    }

    /// Driverless NVRTC smoke test gated on [`DIRECTORY_SETTING`] being set.
    /// Loads NVRTC from `SEISMIC_NVRTC_DIRECTORY` and compiles a trivial kernel
    /// plus a bf16 / `sm_121a` kernel to CUBIN without requiring a CUDA driver
    /// or GPU (usable on driverless CI/VM hosts such as Windows 11 ARM64).
    #[test]
    fn compile_cubin_from_directory_setting() {
        if std::env::var_os(DIRECTORY_SETTING).is_none() {
            eprintln!("{DIRECTORY_SETTING} is unset; skipping driverless NVRTC compile test");
            return;
        }
        let (major, minor) =
            release().expect("NVRTC loads from the directory named by SEISMIC_NVRTC_DIRECTORY");
        assert!(
            OVERRIDE_MAJORS.contains(&major),
            "unexpected NVRTC major {major} (expected one of {OVERRIDE_MAJORS:?})"
        );
        let supported = supported_architectures().expect("NVRTC reports supported architectures");
        assert!(!supported.is_empty());

        if major >= 13 || (major == 12 && minor >= 9) {
            assert!(
                supported.contains(&121),
                "NVRTC {major}.{minor} must support sm_121 (got {supported:?})"
            );
        }
        let arch = if supported.contains(&121) {
            121
        } else {
            *supported.last().expect("at least one architecture")
        };

        let trivial = compile_cubin_named(
            r#"
            extern "C" __global__ void probe_trivial(float *out) {
                out[threadIdx.x] = 1.0f;
            }
            "#,
            "probe_trivial.cu",
            arch,
            &["probe_trivial"],
        )
        .expect("trivial kernel compiles to CUBIN");
        assert!(trivial.image.starts_with(b"\x7fELF"), "CUBIN must be an ELF image");
        assert_eq!(trivial.formation.release, (major, minor));
        assert_eq!(
            trivial.formation.target,
            FormationTarget::Cubin { architecture: arch }
        );
        assert_eq!(trivial.lowered_names, ["probe_trivial"]);

        let bf16 = compile_cubin_named(
            r#"
            extern "C" __global__ void probe_bf16(const float *in, unsigned short *out) {
                unsigned short bits;
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(in[threadIdx.x]));
                out[threadIdx.x] = bits;
            }
            "#,
            "probe_bf16.cu",
            arch,
            &["probe_bf16"],
        )
        .expect("bf16 kernel compiles to CUBIN");
        assert!(bf16.image.starts_with(b"\x7fELF"), "bf16 CUBIN must be an ELF image");
        assert_eq!(bf16.lowered_names, ["probe_bf16"]);

        if supported.contains(&121) {
            let sm121 = compile_cubin_named(
                r#"
                static_assert(__CUDA_ARCH__ == 1210, "expected sm_121a");
                extern "C" __global__ void probe_sm121_bf16_fp4(
                    const float *in,
                    unsigned short *bf16_out,
                    const unsigned int *a,
                    const unsigned int *b,
                    unsigned int sa,
                    unsigned int sb,
                    float *fp4_out
                ) {
                    unsigned short bits;
                    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(in[threadIdx.x]));
                    bf16_out[threadIdx.x] = bits;

                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    unsigned int a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
                    unsigned int b0 = b[0], b1 = b[1];
                    asm volatile(
                        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32."
                        "ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb)
                    );
                    fp4_out[threadIdx.x * 4 + 0] = d0;
                    fp4_out[threadIdx.x * 4 + 1] = d1;
                    fp4_out[threadIdx.x * 4 + 2] = d2;
                    fp4_out[threadIdx.x * 4 + 3] = d3;
                }
                "#,
                "probe_sm121_bf16_fp4.cu",
                121,
                &["probe_sm121_bf16_fp4"],
            )
            .expect("sm_121a bf16 + FP4 MMA kernel compiles to CUBIN");
            assert!(sm121.image.starts_with(b"\x7fELF"), "sm_121a CUBIN must be an ELF image");
            assert_eq!(
                sm121.formation.target,
                FormationTarget::Cubin { architecture: 121 }
            );
            assert_eq!(sm121.lowered_names, ["probe_sm121_bf16_fp4"]);
        }
    }

    #[test]
    fn an_installed_executable_loads_nvrtc_from_the_runtime_directory_beside_bin() {
        let root = installation_root();
        let resolved = resolve_source(None, || Ok(root.join("bin").join("magnitude-inference")))
            .expect("an installed executable locates its runtime directory");
        assert_eq!(
            resolved,
            NvrtcSource {
                directory: root.join("runtime"),
                allowed_majors: &[BUNDLED_MAJOR],
            }
        );
    }

    #[test]
    fn the_development_setting_replaces_the_installation_runtime_directory() {
        let toolkit = std::env::temp_dir().join("cuda-13.5").join("lib64");
        let resolved = resolve_source(Some(toolkit.clone().into_os_string()), || {
            panic!("the executable is not consulted when the setting is present")
        })
        .expect("the setting names the directory");
        assert_eq!(
            resolved,
            NvrtcSource {
                directory: toolkit,
                allowed_majors: OVERRIDE_MAJORS,
            }
        );
    }

    #[test]
    fn an_executable_outside_a_bin_directory_is_typed_unlocated() {
        let root = installation_root();
        let top = root.ancestors().last().expect("a filesystem root").to_path_buf();
        match resolve_source(None, || Ok(top.join("magnitude-inference"))) {
            Err(ToolchainUnavailable::Unlocated { .. }) => {}
            other => panic!("expected an unlocated toolchain, got {other:?}"),
        }
    }

    #[test]
    fn an_unavailable_executable_path_is_typed_unlocated() {
        match resolve_source(None, || Err(std::io::Error::other("no /proc"))) {
            Err(ToolchainUnavailable::Unlocated { reason }) => assert!(reason.contains("no /proc")),
            other => panic!("expected an unlocated toolchain, got {other:?}"),
        }
    }

    #[test]
    fn a_directory_without_nvrtc_is_typed_missing() {
        let directory = std::env::temp_dir().join(format!(
            "seismic-nvrtc-absent-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).expect("scratch directory");

        let installed = NvrtcSource {
            directory: directory.clone(),
            allowed_majors: &[BUNDLED_MAJOR],
        };
        match load_from(&installed) {
            Err(ToolchainUnavailable::Missing {
                library,
                directory: reported,
            }) => {
                assert_eq!(library, library_name(BUNDLED_MAJOR));
                assert_eq!(reported, directory);
            }
            other => panic!("expected a missing library, got {:?}", other.err()),
        }

        let overridden = NvrtcSource {
            directory: directory.clone(),
            allowed_majors: OVERRIDE_MAJORS,
        };
        let expected_override = OVERRIDE_MAJORS
            .iter()
            .map(|&major| library_name(major))
            .collect::<Vec<_>>()
            .join(" or ");
        match load_from(&overridden) {
            Err(ToolchainUnavailable::Missing {
                library,
                directory: reported,
            }) => {
                assert_eq!(library, expected_override);
                assert_eq!(reported, directory);
            }
            other => panic!("expected a missing library, got {:?}", other.err()),
        }

        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn select_library_probes_allowed_majors_in_order() {
        let base = std::env::temp_dir().join(format!(
            "seismic-nvrtc-probe-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);

        let only_12 = base.join("cuda-12");
        let only_13 = base.join("cuda-13");
        let both = base.join("cuda-both");
        for dir in [&only_12, &only_13, &both] {
            std::fs::create_dir_all(dir).expect("probe directory");
        }
        std::fs::write(only_12.join(library_name(12)), b"").expect("stub 12");
        std::fs::write(only_13.join(library_name(13)), b"").expect("stub 13");
        std::fs::write(both.join(library_name(12)), b"").expect("stub both 12");
        std::fs::write(both.join(library_name(13)), b"").expect("stub both 13");

        // Override policy [12, 13] accepts CUDA 12, accepts CUDA 13, and prefers 12 when both exist.
        assert_eq!(
            select_library(&only_12, &[12, 13]),
            Ok((12, library_name(12)))
        );
        assert_eq!(
            select_library(&only_13, &[12, 13]),
            Ok((13, library_name(13)))
        );
        assert_eq!(
            select_library(&both, &[12, 13]),
            Ok((12, library_name(12)))
        );

        // Strict bundled policy rejects the other major as Missing.
        assert_eq!(
            select_library(&only_13, &[12]),
            Err(ToolchainUnavailable::Missing {
                library: library_name(12),
                directory: only_13.clone(),
            })
        );
        assert_eq!(
            select_library(&only_12, &[13]),
            Err(ToolchainUnavailable::Missing {
                library: library_name(13),
                directory: only_12.clone(),
            })
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn validate_release_checks_loaded_major_against_expected() {
        let lib12 = library_name(12);
        let lib13 = library_name(13);
        let path12 = PathBuf::from(&lib12);
        let path13 = PathBuf::from(&lib13);

        assert_eq!(validate_release(12, &lib12, &path12, 12, 9), Ok((12, 9)));
        assert_eq!(validate_release(13, &lib13, &path13, 13, 5), Ok((13, 5)));

        assert_eq!(
            validate_release(12, &lib12, &path12, 13, 5),
            Err(ToolchainUnavailable::IncompatibleVersion {
                library: lib12.clone(),
                path: path12.clone(),
                found: "13.5".into(),
                required: "12.x".into(),
            })
        );
        assert_eq!(
            validate_release(13, &lib13, &path13, 14, 0),
            Err(ToolchainUnavailable::IncompatibleVersion {
                library: lib13.clone(),
                path: path13.clone(),
                found: "14.0".into(),
                required: "13.x".into(),
            })
        );
        assert!(matches!(
            validate_release(13, &lib13, &path13, -1, 0),
            Err(ToolchainUnavailable::Unusable { .. })
        ));
    }

    /// When the resolved directory holds NVRTC and its builtins (the
    /// development setting naming a CUDA toolkit's library directory, or this
    /// test executable copied into an installation layout's `bin/` beside a
    /// staged `runtime/`), formation binds the builtins from that directory,
    /// not through the dynamic loader's search path.
    #[cfg(target_os = "linux")]
    #[test]
    fn formation_binds_the_builtins_of_the_resolved_directory() {
        let resolved = source().expect("the NVRTC source resolves");
        if select_library(&resolved.directory, resolved.allowed_majors).is_err() {
            eprintln!(
                "{} holds no supported NVRTC library ({:?}); nothing to verify",
                resolved.directory.display(),
                resolved.allowed_majors
            );
            return;
        }
        let directory = std::fs::canonicalize(&resolved.directory).expect("directory");
        let nvrtc = load_from(&NvrtcSource {
            directory: directory.clone(),
            allowed_majors: resolved.allowed_majors,
        })
        .expect("NVRTC loads from the named directory");
        let architecture = *nvrtc
            .supported_architectures()
            .expect("architectures")
            .last()
            .expect("at least one architecture");
        let cubin = nvrtc
            .compile(
                "extern \"C\" __global__ void probe(float *out) { out[threadIdx.x] = 1.0f; }",
                "probe.cu",
                architecture,
                &[],
            )
            .expect("probe compiles");
        assert!(matches!(cubin.output, CompiledOutput::Cubin(ref bytes) if !bytes.is_empty()));
        let templated = nvrtc
            .compile(
                "template<int N> __global__ void probe(float *out) { out[threadIdx.x] = N; }",
                "probe-template.cu",
                architecture,
                &["probe<2>", "probe<4>"],
            )
            .expect("named template instances compile");
        assert_eq!(templated.lowered_names.len(), 2);
        assert_ne!(templated.lowered_names[0], templated.lowered_names[1]);
        assert!(templated.lowered_names.iter().all(|name| !name.is_empty()));
        // Forward-compatible PTX compilation for an unlisted newer architecture
        // (such as Jetson AGX Thor sm_110 on bundled NVRTC 12.9) resolves
        // through `compile(..., 110, ...)` and compiles sm_80/sm_89/sm_90
        // kernel idioms (`cvt.rn.f16x2.e4m3x2`, `griddepcontrol`, templates).
        let thor_source = r#"
template<int N>
__global__ void thor_probe(unsigned short *out, unsigned short in_e4m3) {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
#if __CUDA_ARCH__ >= 890
    unsigned int pair;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"(in_e4m3));
    out[threadIdx.x] = static_cast<unsigned short>(pair + N);
#else
    out[threadIdx.x] = static_cast<unsigned short>(in_e4m3 + N);
#endif
}
"#;
        let ptx_probe = nvrtc
            .compile(thor_source, "thor-probe.cu", 110, &["thor_probe<3>"])
            .expect("sm_110 forward-compatible PTX probe compiles");
        assert_eq!(ptx_probe.lowered_names.len(), 1);
        assert!(!ptx_probe.lowered_names[0].is_empty());
        match ptx_probe.output {
            CompiledOutput::Ptx(ref text) => {
                assert!(
                    text.contains(".target sm_100") || text.contains(".target sm_90") || text.contains(".target sm_80"),
                    "unexpected PTX target:\n{text}"
                );
                assert!(text.contains(&ptx_probe.lowered_names[0]), "lowered symbol missing from PTX");
                assert!(!text.contains('\0'), "PTX text must not contain NUL bytes");
            }
            CompiledOutput::Cubin(_) => {
                // Allowed only if a future NVRTC 13+ natively lists sm_110.
                assert!(nvrtc.supported_architectures().unwrap().contains(&110));
            }
        }
        let builtins = builtins_library(nvrtc.release.0, nvrtc.release.1);
        let maps = std::fs::read_to_string("/proc/self/maps").expect("process maps");
        let mapped = maps
            .lines()
            .filter_map(|line| line.split_whitespace().nth(5))
            .filter(|path| path.contains("libnvrtc-builtins"))
            .map(|path| std::fs::canonicalize(path).expect("mapped path"))
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            mapped,
            [std::fs::canonicalize(directory.join(&builtins)).expect("builtins")]
                .into_iter()
                .collect(),
            "builtins mapped from {mapped:?}"
        );
    }
}
