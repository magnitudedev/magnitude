use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    // Every input is a variable Cargo sets for the unit (`TARGET`, `PROFILE`,
    // `RUSTC`), whose change already rebuilds it; on Windows we also track the
    // shared application icon and optional publisher override.
    println!("cargo:rerun-if-changed=build.rs");
    emit(
        "SERVICE_BUILD_TARGET",
        &env::var("TARGET").expect("TARGET must be set"),
    );
    emit(
        "SERVICE_BUILD_PROFILE",
        &env::var("PROFILE").expect("PROFILE must be set"),
    );
    emit("SERVICE_RUSTC_VERSION", &rustc_version());
    // The installation layout keeps runtime-loaded libraries (NVRTC) in `runtime/` beside `bin/`.
    // Apple executables own no libraries and carry no rpath.
    match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") => println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../runtime"),
        Ok("windows") => embed_windows_resources(),
        _ => {}
    }
}

fn embed_windows_resources() {
    println!("cargo:rerun-if-env-changed=MAGNITUDE_WINDOWS_PUBLISHER");
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set"));
    let icon_path = manifest_dir
        .join("../../../packages/release/resources/windows/Magnitude.ico")
        .canonicalize()
        .unwrap_or_else(|e| panic!("failed to resolve Magnitude.ico: {e}"));
    // Strip Windows extended-length verbatim prefix `\\?\` because rc.exe rejects it.
    let icon_str = icon_path
        .to_string_lossy()
        .strip_prefix(r"\\?\")
        .unwrap_or(&icon_path.to_string_lossy())
        .to_owned();
    println!("cargo:rerun-if-changed={icon_str}");

    let pkg_version = env::var("CARGO_PKG_VERSION").expect("CARGO_PKG_VERSION must be set");
    let parts: Vec<u16> = pkg_version
        .split(['.', '-', '+'])
        .take(3)
        .map(|s| s.parse::<u16>().unwrap_or(0))
        .collect();
    let (maj, min, pat) = (
        parts.first().copied().unwrap_or(0),
        parts.get(1).copied().unwrap_or(0),
        parts.get(2).copied().unwrap_or(0),
    );
    let ver_comma = format!("{maj},{min},{pat},0");
    let ver_dot = format!("{maj}.{min}.{pat}.0");
    let company = env::var("MAGNITUDE_WINDOWS_PUBLISHER")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "Magnitude AI Inc.".to_owned());

    let app_manifest = out_dir.join("magnitude-inference.manifest");
    fs::write(
        &app_manifest,
        format!(
            r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <assemblyIdentity version="{ver_dot}" processorArchitecture="amd64" name="Magnitude.Inference" type="win32"/>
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
        ),
    )
    .expect("failed to write magnitude-inference.manifest");

    let rc_escape = |s: &str| s.replace('\\', "\\\\").replace('"', "\"\"");
    let manifest_str = app_manifest.to_string_lossy().to_owned();
    let rc_file = out_dir.join("magnitude-inference.rc");
    let res_file = out_dir.join("magnitude-inference.res");
    let rc_content = format!(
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
        company = rc_escape(&company),
    );
    fs::write(&rc_file, rc_content).expect("failed to write magnitude-inference.rc");

    let rc_exe = find_windows_rc();
    let status = Command::new(&rc_exe)
        .args(["/nologo", "/fo"])
        .arg(&res_file)
        .arg(&rc_file)
        .status()
        .unwrap_or_else(|e| panic!("failed to execute {}: {e}", rc_exe.display()));
    assert!(status.success(), "rc.exe failed with {status}");
    println!("cargo:rustc-link-arg-bin=magnitude-inference={}", res_file.display());
}

fn find_windows_rc() -> PathBuf {
    if let (Ok(sdk_dir), Ok(sdk_ver)) = (env::var("WindowsSdkDir"), env::var("WindowsSDKVersion")) {
        let candidate = Path::new(&sdk_dir)
            .join("bin")
            .join(sdk_ver.trim_end_matches(['\\', '/']))
            .join("x64")
            .join("rc.exe");
        if candidate.is_file() {
            return candidate;
        }
    }
    if let Ok(pf86) = env::var("ProgramFiles(x86)") {
        let kits_bin = Path::new(&pf86).join("Windows Kits").join("10").join("bin");
        if let Ok(entries) = fs::read_dir(&kits_bin) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            for dir in dirs.into_iter().rev() {
                let candidate = dir.join("x64").join("rc.exe");
                if candidate.is_file() {
                    return candidate;
                }
            }
        }
    }
    PathBuf::from("rc.exe")
}

fn rustc_version() -> String {
    let rustc = env::var_os("RUSTC").expect("RUSTC must be set");
    let output = Command::new(&rustc)
        .arg("--version")
        .output()
        .unwrap_or_else(|error| {
            panic!("failed to execute {}: {error}", Path::new(&rustc).display())
        });
    assert!(output.status.success(), "rustc --version failed");
    String::from_utf8(output.stdout)
        .expect("rustc --version must be UTF-8")
        .trim()
        .to_owned()
}

fn emit(name: &str, value: &str) {
    println!("cargo:rustc-env={name}={value}");
}
