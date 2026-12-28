//! Safe dynamic library loading and Windows DLL search-path hardening.
//!
//! On Windows, ambient `LoadLibraryW("name.dll")` searches the application
//! directory, current working directory, `PATH`, and already-loaded modules by
//! basename. Third-party applications (for example Electron/CEF apps) ship
//! incompatible `vulkan-1.dll` builds that can intercept `LoadLibraryW` and
//! crash during Vulkan initialization (#862).
//!
//! This module is the single owner of runtime dynamic library loading across
//! Seismic:
//! - [`LoadedLibrary::open_system`]: loads OS/driver-installed libraries
//!   (`vulkan-1.dll`, `nvcuda.dll`, `nvml.dll`) on Windows strictly from
//!   `%SystemRoot%\System32\<name>` with `LOAD_LIBRARY_SEARCH_SYSTEM32`. Passing
//!   the full System32 path prevents Windows from reusing an already-loaded
//!   foreign module with the same basename, while `LOAD_LIBRARY_SEARCH_SYSTEM32`
//!   restricts static dependency resolution to System32.
//! - [`LoadedLibrary::open_from_directory`]: loads an owned runtime library
//!   (`nvrtc64_*.dll`, `nvrtc-builtins64_*.dll`) from an explicit directory on
//!   Windows via an absolute path with
//!   `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`, so
//!   its dependencies resolve only from its own directory, AppDir, and System32
//!   (never CWD or `PATH`).
//! - [`harden_process_dll_search`]: restricts the process's default Windows DLL
//!   search order to `LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` at startup, removing CWD
//!   and `PATH` from ambient `LoadLibrary` calls.

use std::fmt;
use std::path::{Path, PathBuf};

/// Why a dynamic library could not be loaded.
#[derive(Debug)]
pub enum LoadError {
    /// A bare library filename was required, but the supplied name was empty or
    /// contained path components/separators.
    InvalidLibraryName { name: String },
    /// Querying the Windows system directory (`GetSystemDirectoryW`) failed.
    #[cfg(windows)]
    SystemDirectory {
        library: String,
        source: std::io::Error,
    },
    /// The OS dynamic loader failed to open the library.
    Load {
        path: PathBuf,
        source: libloading::Error,
    },
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLibraryName { name } => {
                write!(f, "invalid dynamic library filename `{name}`")
            }
            #[cfg(windows)]
            Self::SystemDirectory { library, source } => write!(
                f,
                "failed to resolve Windows System32 directory for `{library}`: {source}"
            ),
            Self::Load { path, source } => {
                write!(f, "failed to load `{}`: {source}", path.display())
            }
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidLibraryName { .. } => None,
            #[cfg(windows)]
            Self::SystemDirectory { source, .. } => Some(source),
            Self::Load { source, .. } => Some(source),
        }
    }
}

/// A dynamically loaded native library together with its resolved path.
pub struct LoadedLibrary {
    library: libloading::Library,
    path: PathBuf,
}

impl LoadedLibrary {
    /// Load an OS- or driver-installed system library by bare filename (for
    /// example `"vulkan-1.dll"`, `"nvcuda.dll"`, `"nvml.dll"`, or
    /// `"libvulkan.so.1"`).
    ///
    /// On Windows, the library is loaded exclusively from
    /// `%SystemRoot%\System32\<name>` with `LOAD_LIBRARY_SEARCH_SYSTEM32`.
    ///
    /// # Safety
    ///
    /// Loading a native dynamic library executes its OS initialization routines
    /// (`DllMain` / constructors) and unloading it executes its termination
    /// routines. The caller must ensure the named system library upholds those
    /// invariants and that no symbols resolved from it are used after drop.
    pub unsafe fn open_system(name: &str) -> Result<Self, LoadError> {
        validate_bare_filename(name)?;
        #[cfg(windows)]
        {
            let sys_dir = system_directory().map_err(|source| LoadError::SystemDirectory {
                library: name.to_owned(),
                source,
            })?;
            let path = system_library_path(&sys_dir, name)?;
            // SAFETY: caller upholds native library load safety. Loading by full
            // System32 path with `LOAD_LIBRARY_SEARCH_SYSTEM32` guarantees we
            // never resolve from AppDir, CWD, `PATH`, or an already-loaded
            // foreign DLL with the same basename.
            let os_lib = unsafe {
                libloading::os::windows::Library::load_with_flags(
                    &path,
                    libloading::os::windows::LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
            }
            .map_err(|source| LoadError::Load {
                path: path.clone(),
                source,
            })?;
            Ok(wrap_windows_library(os_lib, path))
        }
        #[cfg(not(windows))]
        {
            // SAFETY: caller upholds native library load safety.
            let library =
                unsafe { libloading::Library::new(name) }.map_err(|source| LoadError::Load {
                    path: PathBuf::from(name),
                    source,
                })?;
            Ok(Self {
                library,
                path: PathBuf::from(name),
            })
        }
    }

    /// Load a runtime library `filename` located directly inside `directory`.
    ///
    /// On Windows, `directory/filename` is converted to an absolute path and
    /// loaded with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
    /// LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`, keeping CWD and `PATH` out of
    /// dependency resolution.
    ///
    /// # Safety
    ///
    /// Same safety requirements as [`Self::open_system`].
    pub unsafe fn open_from_directory(
        directory: &Path,
        filename: &str,
    ) -> Result<Self, LoadError> {
        let path = resolve_directory_library_path(directory, filename)?;
        #[cfg(windows)]
        {
            // `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR` requires a fully qualified path.
            let load_path = std::path::absolute(&path).unwrap_or_else(|_| path.clone());
            let flags = libloading::os::windows::LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR
                | libloading::os::windows::LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
            // SAFETY: caller upholds native library load safety.
            let os_lib = unsafe {
                libloading::os::windows::Library::load_with_flags(&load_path, flags)
            }
            .map_err(|source| LoadError::Load {
                path: load_path.clone(),
                source,
            })?;
            Ok(wrap_windows_library(os_lib, load_path))
        }
        #[cfg(not(windows))]
        {
            // SAFETY: caller upholds native library load safety.
            let library =
                unsafe { libloading::Library::new(&path) }.map_err(|source| LoadError::Load {
                    path: path.clone(),
                    source,
                })?;
            Ok(Self { library, path })
        }
    }

    /// The resolved path of the loaded library (on Windows, reported by
    /// `GetModuleFileNameW` for the loaded module handle).
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Resolve a symbol exported by this library.
    ///
    /// # Safety
    ///
    /// `T` must match the ABI and type of the exported symbol, and any copied
    /// function pointer must not outlive `self`.
    pub unsafe fn get<T>(&self, symbol: &[u8]) -> Result<libloading::Symbol<'_, T>, libloading::Error> {
        // SAFETY: forwarded to `libloading::Library::get` with caller's invariants.
        unsafe { self.library.get(symbol) }
    }
}

/// Restrict Windows' process-wide default DLL search order to the application
/// directory, `%SystemRoot%\System32`, and any directories explicitly added via
/// `AddDllDirectory` (`LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`).
///
/// This removes the current working directory and `PATH` from all ambient
/// `LoadLibrary` calls made by the process or by system/driver DLLs. Call once
/// at process startup before starting worker threads or loading dynamic
/// libraries. On non-Windows platforms this is a no-op.
pub fn harden_process_dll_search() -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::LibraryLoader::{
            SetDefaultDllDirectories, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        };
        // SAFETY: `LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` is a valid flag mask for
        // `SetDefaultDllDirectories` on Windows 8 / Server 2012 and newer.
        if unsafe { SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Validate that `name` is a single bare filename with no path separators,
/// drive prefixes, NUL bytes, or directory traversal components.
fn validate_bare_filename(name: &str) -> Result<(), LoadError> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains(['/', '\\', ':', '\0'])
    {
        return Err(LoadError::InvalidLibraryName {
            name: name.to_owned(),
        });
    }
    Ok(())
}

/// Build the full System32 path for bare system library `name`.
#[cfg_attr(not(windows), allow(dead_code))]
fn system_library_path(system_dir: &Path, name: &str) -> Result<PathBuf, LoadError> {
    validate_bare_filename(name)?;
    Ok(system_dir.join(name))
}

/// Build the explicit path for bare runtime library `filename` inside `directory`.
fn resolve_directory_library_path(directory: &Path, filename: &str) -> Result<PathBuf, LoadError> {
    validate_bare_filename(filename)?;
    Ok(directory.join(filename))
}

#[cfg(windows)]
fn system_directory() -> Result<PathBuf, std::io::Error> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;

    const MAX_SYSTEM_DIR_CHARS: usize = 32_768;
    let mut buffer = vec![0u16; 260];
    loop {
        let capacity = u32::try_from(buffer.len()).unwrap_or(u32::MAX);
        // SAFETY: `buffer` has `capacity` writable UTF-16 code units.
        let len = unsafe { GetSystemDirectoryW(buffer.as_mut_ptr(), capacity) };
        if len == 0 {
            return Err(std::io::Error::last_os_error());
        }
        let len = len as usize;
        if len < buffer.len() {
            return Ok(PathBuf::from(OsString::from_wide(&buffer[..len])));
        }
        if len > MAX_SYSTEM_DIR_CHARS {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("GetSystemDirectoryW reported an oversized path ({len} UTF-16 units)"),
            ));
        }
        // When the buffer is too small, `GetSystemDirectoryW` returns the
        // required capacity including the terminating NUL.
        buffer.resize(len.max(buffer.len() + 1), 0);
    }
}

#[cfg(windows)]
fn module_path(handle: isize) -> Option<PathBuf> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;

    const MAX_MODULE_PATH_CHARS: usize = 32_768;
    let module = handle as HMODULE;
    let mut buffer = vec![0u16; 260];
    loop {
        let capacity = u32::try_from(buffer.len()).ok()?;
        // SAFETY: `module` is a live loaded `HMODULE` and `buffer` has
        // `capacity` writable UTF-16 code units.
        let len = unsafe { GetModuleFileNameW(module, buffer.as_mut_ptr(), capacity) } as usize;
        if len == 0 {
            return None;
        }
        if len < buffer.len() {
            return Some(PathBuf::from(OsString::from_wide(&buffer[..len])));
        }
        if buffer.len() >= MAX_MODULE_PATH_CHARS {
            return None;
        }
        buffer.resize((buffer.len() * 2).min(MAX_MODULE_PATH_CHARS), 0);
    }
}

#[cfg(windows)]
fn wrap_windows_library(
    os_lib: libloading::os::windows::Library,
    fallback_path: PathBuf,
) -> LoadedLibrary {
    let raw = os_lib.into_raw();
    // Re-wrap immediately before querying `GetModuleFileNameW` so the `HMODULE`
    // remains RAII-owned across every path.
    // SAFETY: `raw` was just returned by `os_lib.into_raw()`.
    let owned = unsafe { libloading::os::windows::Library::from_raw(raw) };
    let path = module_path(raw).unwrap_or(fallback_path);
    LoadedLibrary {
        library: libloading::Library::from(owned),
        path,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loaded_library_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LoadedLibrary>();
    }

    #[test]
    fn bare_filename_validation_accepts_system_names_and_rejects_paths() {
        for valid in [
            "vulkan-1.dll",
            "nvcuda.dll",
            "nvml.dll",
            "nvrtc64_120_0.dll",
            "nvrtc-builtins64_129.dll",
            "libvulkan.so.1",
            "libcuda.so.1",
            "libnvidia-ml.so.1",
        ] {
            assert!(
                validate_bare_filename(valid).is_ok(),
                "expected `{valid}` to be accepted"
            );
        }

        for invalid in [
            "",
            ".",
            "..",
            "CefView/vulkan-1.dll",
            r"CefView\vulkan-1.dll",
            r"C:\Windows\System32\vulkan-1.dll",
            "C:vulkan-1.dll",
            "../vulkan-1.dll",
            "vulkan-1.dll\0extra",
        ] {
            assert!(
                matches!(
                    validate_bare_filename(invalid),
                    Err(LoadError::InvalidLibraryName { .. })
                ),
                "expected `{invalid}` to be rejected"
            );
        }
    }

    #[test]
    fn system_library_path_joins_system32_and_rejects_path_injection() {
        let sys32 = Path::new(r"C:\Windows\System32");
        assert_eq!(
            system_library_path(sys32, "vulkan-1.dll").unwrap(),
            sys32.join("vulkan-1.dll")
        );
        assert_eq!(
            system_library_path(sys32, "nvcuda.dll").unwrap(),
            sys32.join("nvcuda.dll")
        );
        assert!(matches!(
            system_library_path(sys32, r"..\..\MONSTAR DECK\app\CefView\vulkan-1.dll"),
            Err(LoadError::InvalidLibraryName { .. })
        ));
    }

    #[test]
    fn directory_library_path_joins_explicit_directory_and_rejects_traversal() {
        let runtime = Path::new("/opt/magnitude/runtime");
        assert_eq!(
            resolve_directory_library_path(runtime, "nvrtc64_120_0.dll").unwrap(),
            runtime.join("nvrtc64_120_0.dll")
        );
        assert!(matches!(
            resolve_directory_library_path(runtime, "../bin/evil.dll"),
            Err(LoadError::InvalidLibraryName { .. })
        ));
    }

    #[test]
    fn open_system_and_directory_reject_invalid_names_and_missing_files() {
        let invalid = unsafe { LoadedLibrary::open_system("../vulkan-1.dll") };
        assert!(matches!(invalid, Err(LoadError::InvalidLibraryName { .. })));

        let missing =
            unsafe { LoadedLibrary::open_system("magnitude_nonexistent_system_lib_862.dll") };
        assert!(matches!(missing, Err(LoadError::Load { .. })));

        let missing_dir = unsafe {
            LoadedLibrary::open_from_directory(
                Path::new("/nonexistent/magnitude/runtime"),
                "nvrtc64_120_0.dll",
            )
        };
        assert!(matches!(missing_dir, Err(LoadError::Load { .. })));
    }

    #[test]
    fn harden_process_dll_search_succeeds() {
        harden_process_dll_search().expect("process DLL search hardening must succeed");
    }

    #[cfg(windows)]
    #[test]
    fn windows_open_system_loads_kernel32_from_system32() {
        let sys_dir = system_directory().expect("GetSystemDirectoryW succeeds");
        assert!(sys_dir.is_absolute());
        assert!(sys_dir.is_dir());

        // SAFETY: `kernel32.dll` is always present in System32 on Windows.
        let lib = unsafe { LoadedLibrary::open_system("kernel32.dll") }
            .expect("kernel32.dll loads from System32");
        let actual_parent = lib
            .path()
            .parent()
            .expect("loaded kernel32.dll path has a parent directory");
        assert!(
            actual_parent
                .to_string_lossy()
                .eq_ignore_ascii_case(&sys_dir.to_string_lossy()),
            "expected kernel32.dll from {}, got {}",
            sys_dir.display(),
            lib.path().display()
        );
    }
}
