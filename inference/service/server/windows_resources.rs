use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostOs {
    Windows,
    Unix,
}

impl HostOs {
    pub fn current() -> Self {
        if cfg!(windows) {
            Self::Windows
        } else {
            Self::Unix
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetEnv {
    Msvc,
    Gnu { llvm_abi: bool },
}

impl TargetEnv {
    pub fn parse(target_env: &str, target_abi: &str) -> Result<Self, String> {
        match target_env {
            "msvc" => Ok(Self::Msvc),
            "gnu" => Ok(Self::Gnu {
                llvm_abi: target_abi == "llvm",
            }),
            other => Err(format!(
                "unsupported Windows target env `{other}` for PE resource embedding"
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowsTarget {
    pub env: TargetEnv,
    pub arch: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindresOutputFormat {
    Coff,
    Res,
}

impl WindresOutputFormat {
    fn as_flag(self) -> &'static str {
        match self {
            Self::Coff => "coff",
            Self::Res => "res",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourceCompiler {
    /// Windows SDK `rc.exe`: compiles `.rc` -> `.res` for MSVC `link.exe`.
    RcExe(PathBuf),
    /// LLVM `llvm-rc`: compiles `.rc` -> `.res` for MSVC linkers on non-Windows hosts.
    LlvmRc(PathBuf),
    /// MinGW/LLVM `windres`: compiles `.rc` -> COFF `.o` for GNU `ld`/`lld`, or `.res`
    /// when cross-compiling MSVC targets from a non-Windows host.
    Windres {
        program: PathBuf,
        output_format: WindresOutputFormat,
        bfd_target: Option<&'static str>,
    },
}

impl ResourceCompiler {
    pub fn output_filename(&self) -> &'static str {
        match self {
            Self::RcExe(_)
            | Self::LlvmRc(_)
            | Self::Windres {
                output_format: WindresOutputFormat::Res,
                ..
            } => "magnitude-inference.res",
            Self::Windres {
                output_format: WindresOutputFormat::Coff,
                ..
            } => "magnitude-inference-res.o",
        }
    }

    pub fn display_program(&self) -> &Path {
        match self {
            Self::RcExe(path) | Self::LlvmRc(path) | Self::Windres { program: path, .. } => path,
        }
    }

    pub fn command(&self, rc_file: &Path, output_file: &Path) -> Command {
        match self {
            Self::RcExe(program) => {
                let mut cmd = Command::new(program);
                cmd.args(["/nologo", "/fo"]).arg(output_file).arg(rc_file);
                cmd
            }
            Self::LlvmRc(program) => {
                let mut cmd = Command::new(program);
                cmd.arg("/fo").arg(output_file).arg(rc_file);
                cmd
            }
            Self::Windres {
                program,
                output_format,
                bfd_target,
            } => {
                let mut cmd = Command::new(program);
                cmd.args(["-J", "rc", "-O", output_format.as_flag()]);
                if let Some(target) = bfd_target {
                    cmd.args(["-F", target]);
                }
                cmd.arg("-i").arg(rc_file).arg("-o").arg(output_file);
                cmd
            }
        }
    }
}

pub trait EnvLookup {
    fn var(&self, name: &str) -> Option<String>;
    fn path_dirs(&self) -> Vec<PathBuf>;
}

pub struct ProcessEnv;

impl EnvLookup for ProcessEnv {
    fn var(&self, name: &str) -> Option<String> {
        env::var(name).ok()
    }

    fn path_dirs(&self) -> Vec<PathBuf> {
        env::var_os("PATH")
            .map(|path| env::split_paths(&path).collect())
            .unwrap_or_default()
    }
}

pub fn resolve_compiler(
    target: &WindowsTarget,
    host: HostOs,
    env: &impl EnvLookup,
) -> Result<ResourceCompiler, String> {
    match (target.env, host) {
        (TargetEnv::Msvc, HostOs::Windows) => Ok(ResourceCompiler::RcExe(find_windows_rc(env))),
        (TargetEnv::Msvc, HostOs::Unix) => {
            if let Some(llvm_rc) = find_in_path("llvm-rc", host, env) {
                return Ok(ResourceCompiler::LlvmRc(llvm_rc));
            }
            let windres_names = windres_candidates(&target.arch, false);
            for name in &windres_names {
                if let Some(program) = find_in_path(name, host, env) {
                    return Ok(ResourceCompiler::Windres {
                        program,
                        output_format: WindresOutputFormat::Res,
                        bfd_target: None,
                    });
                }
            }
            let mut tried = vec!["llvm-rc".to_owned()];
            tried.extend(windres_names);
            Err(format!(
                "Windows MSVC cross-compile resource compiler not found (tried {}); install LLVM (`llvm-rc`) or MinGW-w64",
                tried.join(", ")
            ))
        }
        (TargetEnv::Gnu { llvm_abi }, _) => {
            let candidates = windres_candidates(&target.arch, llvm_abi);
            for name in &candidates {
                if let Some(program) = find_in_path(name, host, env) {
                    return Ok(ResourceCompiler::Windres {
                        program,
                        output_format: WindresOutputFormat::Coff,
                        bfd_target: windres_bfd_target(&target.arch),
                    });
                }
            }
            Err(format!(
                "Windows GNU resource compiler not found (tried {}); install MinGW-w64 (e.g. `brew install mingw-w64` on macOS or `apt install mingw-w64` on Linux)",
                candidates.join(", ")
            ))
        }
    }
}

pub fn strip_verbatim_prefix(path: &Path) -> String {
    let raw = path.to_string_lossy();
    raw.strip_prefix(r"\\?\").unwrap_or(&raw).to_owned()
}

pub fn render_manifest_xml(pkg_version: &str, target_arch: &str) -> String {
    let (maj, min, pat) = parse_numeric_version(pkg_version);
    let ver_dot = format!("{maj}.{min}.{pat}.0");
    let processor_arch = match target_arch {
        "x86_64" => "amd64",
        "aarch64" => "arm64",
        "x86" => "x86",
        _ => "*",
    };
    format!(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <assemblyIdentity version="{ver_dot}" processorArchitecture="{processor_arch}" name="Magnitude.Inference" type="win32"/>
  <description>Magnitude Inference Engine</description>
  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3">
    <security>
      <requestedPrivileges>
        <requestedExecutionLevel level="asInvoker" uiAccess="false"/>
      </requestedPrivileges>
    </security>
  </trustInfo>
  <compatibility xmlns="urn:schemas-microsoft-com:compatibility.v1">
    <application>
      <supportedOS Id="{{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}}"/>
    </application>
  </compatibility>
  <application xmlns="urn:schemas-microsoft-com:asm.v3">
    <windowsSettings>
      <longPathAware xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">true</longPathAware>
    </windowsSettings>
  </application>
</assembly>
"#
    )
}

pub fn render_rc_script(
    icon_path: &Path,
    manifest_path: &Path,
    pkg_version: &str,
    company: &str,
) -> String {
    let (maj, min, pat) = parse_numeric_version(pkg_version);
    let ver_comma = format!("{maj},{min},{pat},0");
    let ver_dot = format!("{maj}.{min}.{pat}.0");
    let icon_str = strip_verbatim_prefix(icon_path);
    let manifest_str = strip_verbatim_prefix(manifest_path);
    format!(
        r#"1 ICON "{icon}"
1 24 "{manifest}"
1 VERSIONINFO
FILEVERSION {ver_comma}
PRODUCTVERSION {ver_comma}
FILEFLAGSMASK 0x3fL
FILEFLAGS 0x0L
FILEOS 0x40004L
FILETYPE 0x1L
FILESUBTYPE 0x0L
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904b0"
    BEGIN
      VALUE "CompanyName", "{company}\0"
      VALUE "FileDescription", "Magnitude Inference Engine\0"
      VALUE "FileVersion", "{ver_dot}\0"
      VALUE "InternalName", "magnitude-inference\0"
      VALUE "LegalCopyright", "Copyright (c) {company}\0"
      VALUE "OriginalFilename", "magnitude-inference.exe\0"
      VALUE "ProductName", "Magnitude\0"
      VALUE "ProductVersion", "{pkg_version}\0"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x409, 1200
  END
END
"#,
        icon = rc_escape(&icon_str),
        manifest = rc_escape(&manifest_str),
        company = rc_escape(company),
        pkg_version = rc_escape(pkg_version),
    )
}

pub fn compile_resources(
    out_dir: &Path,
    icon_path: &Path,
    pkg_version: &str,
    company: &str,
    target_arch: &str,
    compiler: &ResourceCompiler,
) -> Result<PathBuf, String> {
    let app_manifest = out_dir.join("magnitude-inference.manifest");
    fs::write(&app_manifest, render_manifest_xml(pkg_version, target_arch))
        .map_err(|e| format!("failed to write {}: {e}", app_manifest.display()))?;

    let rc_file = out_dir.join("magnitude-inference.rc");
    let rc_content = render_rc_script(icon_path, &app_manifest, pkg_version, company);
    fs::write(&rc_file, rc_content)
        .map_err(|e| format!("failed to write {}: {e}", rc_file.display()))?;

    let output_file = out_dir.join(compiler.output_filename());
    let status = compiler
        .command(&rc_file, &output_file)
        .status()
        .map_err(|e| format!("failed to execute {}: {e}", compiler.display_program().display()))?;
    if !status.success() {
        return Err(format!(
            "{} failed with {status}",
            compiler.display_program().display()
        ));
    }
    Ok(output_file)
}

fn parse_numeric_version(pkg_version: &str) -> (u16, u16, u16) {
    let parts: Vec<u16> = pkg_version
        .split(['.', '-', '+'])
        .take(3)
        .map(|s| s.parse::<u16>().unwrap_or(0))
        .collect();
    (
        parts.first().copied().unwrap_or(0),
        parts.get(1).copied().unwrap_or(0),
        parts.get(2).copied().unwrap_or(0),
    )
}

fn rc_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\"\"")
}

fn mingw_arch_prefix(target_arch: &str) -> Option<&'static str> {
    match target_arch {
        "x86_64" => Some("x86_64"),
        "x86" => Some("i686"),
        "aarch64" => Some("aarch64"),
        _ => None,
    }
}

fn windres_bfd_target(target_arch: &str) -> Option<&'static str> {
    match target_arch {
        "x86_64" => Some("pe-x86-64"),
        "x86" => Some("pe-i386"),
        _ => None,
    }
}

fn windres_candidates(target_arch: &str, prefer_llvm: bool) -> Vec<String> {
    let prefixed =
        mingw_arch_prefix(target_arch).map(|arch| format!("{arch}-w64-mingw32-windres"));
    let mut candidates = Vec::with_capacity(3);
    if prefer_llvm {
        candidates.push("llvm-windres".to_owned());
        if let Some(p) = prefixed {
            candidates.push(p);
        }
        candidates.push("windres".to_owned());
    } else {
        if let Some(p) = prefixed {
            candidates.push(p);
        }
        candidates.push("windres".to_owned());
        candidates.push("llvm-windres".to_owned());
    }
    candidates
}

fn find_in_path(name: &str, host: HostOs, env: &impl EnvLookup) -> Option<PathBuf> {
    let mut file_names = Vec::with_capacity(2);
    if host == HostOs::Windows && !name.to_ascii_lowercase().ends_with(".exe") {
        file_names.push(format!("{name}.exe"));
    }
    file_names.push(name.to_owned());

    for dir in env.path_dirs() {
        for file_name in &file_names {
            let candidate = dir.join(file_name);
            if is_executable_file(&candidate, host) {
                return Some(candidate);
            }
        }
    }
    None
}

fn is_executable_file(path: &Path, host: HostOs) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    if host == HostOs::Unix {
        use std::os::unix::fs::PermissionsExt;
        return fs::metadata(path)
            .map(|meta| meta.permissions().mode() & 0o111 != 0)
            .unwrap_or(false);
    }
    let _ = host;
    true
}

fn find_windows_rc(env: &impl EnvLookup) -> PathBuf {
    let sdk_arches: &[&str] = if cfg!(target_arch = "aarch64") {
        &["arm64", "x64"]
    } else {
        &["x64"]
    };
    if let (Some(sdk_dir), Some(sdk_ver)) = (env.var("WindowsSdkDir"), env.var("WindowsSDKVersion"))
    {
        let ver_dir = Path::new(&sdk_dir)
            .join("bin")
            .join(sdk_ver.trim_end_matches(['\\', '/']));
        for arch in sdk_arches {
            let candidate = ver_dir.join(arch).join("rc.exe");
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    if let Some(pf86) = env.var("ProgramFiles(x86)") {
        let kits_bin = Path::new(&pf86).join("Windows Kits").join("10").join("bin");
        if let Ok(entries) = fs::read_dir(&kits_bin) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            for dir in dirs.into_iter().rev() {
                for arch in sdk_arches {
                    let candidate = dir.join(arch).join("rc.exe");
                    if candidate.is_file() {
                        return candidate;
                    }
                }
            }
        }
    }
    PathBuf::from("rc.exe")
}
