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

use libloading::Library;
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

#[cfg(all(target_os = "windows", target_arch = "aarch64"))]
const LIBRARY: &str = "nvrtc64_130_0.dll";
#[cfg(all(target_os = "windows", not(target_arch = "aarch64")))]
const LIBRARY: &str = "nvrtc64_120_0.dll";
#[cfg(not(target_os = "windows"))]
const LIBRARY: &str = "libnvrtc.so.12";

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
    add_name_expression: unsafe extern "C" fn(Program, *const c_char) -> NvrtcResult,
    get_lowered_name:
        unsafe extern "C" fn(Program, *const c_char, *mut *const c_char) -> NvrtcResult,
    arch_count: unsafe extern "C" fn(*mut c_int) -> NvrtcResult,
    archs: unsafe extern "C" fn(*mut c_int) -> NvrtcResult,
    /// `(major, minor)` as reported by the loaded library.
    release: (u32, u32),
    /// Keeps the builtins bound for NVRTC's by-name open.
    _builtins: Library,
    _library: Library,
}

// Function pointers into libraries kept alive by the same value. NVRTC
// programs are created and destroyed per compilation; the API is thread-safe
// for distinct programs.
unsafe impl Send for Nvrtc {}
unsafe impl Sync for Nvrtc {}

static NVRTC: OnceLock<Result<Arc<Nvrtc>, ToolchainUnavailable>> = OnceLock::new();

/// The installation directory, beside `bin/`, that holds NVRTC.
const RUNTIME_DIRECTORY: &str = "runtime";

/// The one directory NVRTC is loaded from.
fn directory() -> Result<PathBuf, ToolchainUnavailable> {
    resolve_directory(std::env::var_os(DIRECTORY_SETTING), std::env::current_exe)
}

/// The development setting when present, otherwise the runtime directory of
/// the installation whose `bin/` holds `executable`.
fn resolve_directory(
    setting: Option<std::ffi::OsString>,
    executable: impl FnOnce() -> std::io::Result<PathBuf>,
) -> Result<PathBuf, ToolchainUnavailable> {
    if let Some(directory) = setting {
        return Ok(PathBuf::from(directory));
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
    Ok(root.join(RUNTIME_DIRECTORY))
}

fn open(directory: &Path, library: &str) -> Result<(PathBuf, Library), ToolchainUnavailable> {
    let path = directory.join(library);
    if !path.is_file() {
        return Err(ToolchainUnavailable::Missing {
            library: library.to_owned(),
            directory: directory.to_path_buf(),
        });
    }
    // Both libraries are NVIDIA's documented redistributable C ABI.
    let loaded =
        unsafe { Library::new(&path) }.map_err(|error| ToolchainUnavailable::Unusable {
            library: library.to_owned(),
            path: path.clone(),
            reason: error.to_string(),
        })?;
    Ok((path, loaded))
}

fn load_from(directory: &Path) -> Result<Nvrtc, ToolchainUnavailable> {
    let (path, library) = open(directory, LIBRARY)?;
    macro_rules! symbol {
        ($name:literal) => {
            *unsafe { library.get(concat!($name, "\0").as_bytes()) }.map_err(|error| {
                ToolchainUnavailable::Unusable {
                    library: LIBRARY.to_owned(),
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
            library: LIBRARY.to_owned(),
            path,
            reason: "nvrtcVersion failed".into(),
        });
    }
    let release = (major as u32, minor as u32);
    if release.0 != BUNDLED_MAJOR {
        return Err(ToolchainUnavailable::IncompatibleVersion {
            library: LIBRARY.to_owned(),
            path,
            found: format!("{}.{}", release.0, release.1),
            required: format!("{BUNDLED_MAJOR}.x"),
        });
    }
    let (_, builtins) = open(directory, &builtins_library(release.0, release.1))?;
    Ok(Nvrtc {
        error_string: symbol!("nvrtcGetErrorString"),
        create: symbol!("nvrtcCreateProgram"),
        destroy: symbol!("nvrtcDestroyProgram"),
        compile: symbol!("nvrtcCompileProgram"),
        log_size: symbol!("nvrtcGetProgramLogSize"),
        log: symbol!("nvrtcGetProgramLog"),
        cubin_size: symbol!("nvrtcGetCUBINSize"),
        cubin: symbol!("nvrtcGetCUBIN"),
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
            .get_or_init(|| load_from(&directory()?).map(Arc::new))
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

/// Everything about one NVRTC formation that determines its CUBIN besides
/// the source: the compiler release, the target architecture and the options.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Formation {
    pub release: (u32, u32),
    pub architecture: u32,
    pub options: &'static [&'static str],
}

impl std::fmt::Display for Formation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "nvrtc {}.{};{};{}",
            self.release.0,
            self.release.1,
            target(self.architecture),
            self.options.join(" ")
        )
    }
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

/// A CUBIN and the formation that produced it.
pub struct Cubin {
    pub image: Vec<u8>,
    pub formation: Formation,
    /// Linker symbols in the same order as the requested name expressions.
    pub lowered_names: Vec<String>,
}

/// The formation NVRTC of the resolved directory applies for
/// `sm_<architecture>`, without compiling: what, with the source, determines
/// a CUBIN.
pub fn formation(architecture: u32) -> Result<Formation, NvrtcError> {
    let nvrtc = Nvrtc::get().map_err(NvrtcError::Unavailable)?;
    let supported = nvrtc.supported_architectures()?;
    if !supported.contains(&architecture) {
        return Err(NvrtcError::UnsupportedArchitecture {
            architecture,
            supported,
        });
    }
    Ok(Formation {
        release: nvrtc.release,
        architecture,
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

/// Compile `source` to a CUBIN for `sm_<architecture>` with the NVRTC of the
/// resolved directory, requesting each kernel by a C++ name expression (a
/// plain `extern "C"` name or a template instance). NVRTC gives their linker
/// symbols back in request order; callers retain those symbols alongside the
/// image when keeping it.
///
/// The compile runs on the thread that asks for it. A compile allocates and
/// frees tens of megabytes of host heap, which an allocator keeps for the
/// thread that freed it, so whoever owns a span of formation owns the
/// threads it compiles on and returns what they freed when it is done
/// ([`seismic_native_target::workers::Workers`],
/// [`seismic_native_target::process::return_freed_pages`]): this module
/// starts no thread and keeps none.
pub fn compile_cubin_named(
    source: &str,
    name: &str,
    architecture: u32,
    expressions: &[&str],
) -> Result<Cubin, NvrtcError> {
    Nvrtc::get()
        .map_err(NvrtcError::Unavailable)?
        .compile(source, name, architecture, expressions)
}

impl Nvrtc {
    fn compile(
        &self,
        source: &str,
        name: &str,
        architecture: u32,
        expressions: &[&str],
    ) -> Result<Cubin, NvrtcError> {
        let nvrtc = self;
        let supported = nvrtc.supported_architectures()?;
        if !supported.contains(&architecture) {
            return Err(NvrtcError::UnsupportedArchitecture {
                architecture,
                supported,
            });
        }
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
        let arch = CString::new(format!("-arch={}", target(architecture))).expect("no NUL");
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
        // The compile holds its program and what it formed: a reading of
        // the footprint here is in the peak where the peak is of readings.
        if seismic_native_target::process::ProcessMemory::PEAK_IS_SAMPLED {
            seismic_native_target::process::ProcessMemory::footprint_now();
        }
        Ok(Cubin {
            image,
            lowered_names,
            formation: Formation {
                release: nvrtc.release,
                architecture,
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
    fn bundled_nvrtc_library_and_builtins_match_target_platform() {
        #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
        {
            assert_eq!(BUNDLED_MAJOR, 13);
            assert_eq!(LIBRARY, "nvrtc64_130_0.dll");
        }
        #[cfg(all(target_os = "windows", not(target_arch = "aarch64")))]
        {
            assert_eq!(BUNDLED_MAJOR, 12);
            assert_eq!(LIBRARY, "nvrtc64_120_0.dll");
        }
        #[cfg(not(target_os = "windows"))]
        {
            assert_eq!(BUNDLED_MAJOR, 12);
            assert_eq!(LIBRARY, "libnvrtc.so.12");
        }

        if cfg!(target_os = "windows") {
            assert_eq!(builtins_library(12, 9), "nvrtc-builtins64_129.dll");
            assert_eq!(builtins_library(13, 5), "nvrtc-builtins64_135.dll");
        } else {
            assert_eq!(builtins_library(12, 9), "libnvrtc-builtins.so.12.9");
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
        assert_eq!(major, BUNDLED_MAJOR);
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
        assert_eq!(trivial.formation.architecture, arch);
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
            assert_eq!(sm121.formation.architecture, 121);
            assert_eq!(sm121.lowered_names, ["probe_sm121_bf16_fp4"]);
        }
    }

    #[test]
    fn an_installed_executable_loads_nvrtc_from_the_runtime_directory_beside_bin() {
        let root = installation_root();
        let resolved = resolve_directory(None, || Ok(root.join("bin").join("magnitude-inference")))
            .expect("an installed executable locates its runtime directory");
        assert_eq!(resolved, root.join("runtime"));
    }

    #[test]
    fn the_development_setting_replaces_the_installation_runtime_directory() {
        let toolkit = std::env::temp_dir().join("cuda-12.9").join("lib64");
        let resolved = resolve_directory(Some(toolkit.clone().into_os_string()), || {
            panic!("the executable is not consulted when the setting is present")
        })
        .expect("the setting names the directory");
        assert_eq!(resolved, toolkit);
    }

    #[test]
    fn an_executable_outside_a_bin_directory_is_typed_unlocated() {
        let root = installation_root();
        let top = root.ancestors().last().expect("a filesystem root").to_path_buf();
        match resolve_directory(None, || Ok(top.join("magnitude-inference"))) {
            Err(ToolchainUnavailable::Unlocated { .. }) => {}
            other => panic!("expected an unlocated toolchain, got {other:?}"),
        }
    }

    #[test]
    fn an_unavailable_executable_path_is_typed_unlocated() {
        match resolve_directory(None, || Err(std::io::Error::other("no /proc"))) {
            Err(ToolchainUnavailable::Unlocated { reason }) => assert!(reason.contains("no /proc")),
            other => panic!("expected an unlocated toolchain, got {other:?}"),
        }
    }

    #[test]
    fn a_directory_without_nvrtc_is_typed_missing() {
        let directory = std::env::temp_dir().join("seismic-nvrtc-absent");
        std::fs::create_dir_all(&directory).expect("scratch directory");
        match load_from(&directory) {
            Err(ToolchainUnavailable::Missing {
                library,
                directory: reported,
            }) => {
                assert_eq!(library, LIBRARY);
                assert_eq!(reported, directory);
            }
            other => panic!("expected a missing library, got {:?}", other.err()),
        }
    }

    /// When the resolved directory holds NVRTC and its builtins (the
    /// development setting naming a CUDA toolkit's library directory, or this
    /// test executable copied into an installation layout's `bin/` beside a
    /// staged `runtime/`), formation binds the builtins from that directory,
    /// not through the dynamic loader's search path.
    #[cfg(target_os = "linux")]
    #[test]
    fn formation_binds_the_builtins_of_the_resolved_directory() {
        let directory = directory().expect("the NVRTC directory resolves");
        if !directory.join(LIBRARY).is_file() {
            eprintln!("{} holds no {LIBRARY}; nothing to verify", directory.display());
            return;
        }
        let directory = std::fs::canonicalize(directory).expect("directory");
        let nvrtc = load_from(&directory).expect("NVRTC loads from the named directory");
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
        assert!(!cubin.image.is_empty());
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
