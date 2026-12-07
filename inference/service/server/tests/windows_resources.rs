#[path = "../windows_resources.rs"]
mod windows_resources;

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use windows_resources::{
    EnvLookup, HostOs, ProcessEnv, ResourceCompiler, TargetEnv, WindresOutputFormat, WindowsTarget,
    compile_resources, render_manifest_xml, render_rc_script, resolve_compiler,
    strip_verbatim_prefix,
};

struct TestEnv {
    vars: HashMap<String, String>,
    path_dirs: Vec<PathBuf>,
}

impl TestEnv {
    fn new() -> Self {
        Self {
            vars: HashMap::new(),
            path_dirs: Vec::new(),
        }
    }

    fn with_var(mut self, key: &str, value: impl Into<String>) -> Self {
        self.vars.insert(key.to_owned(), value.into());
        self
    }

    fn with_path_dir(mut self, dir: PathBuf) -> Self {
        self.path_dirs.push(dir);
        self
    }
}

impl EnvLookup for TestEnv {
    fn var(&self, name: &str) -> Option<String> {
        self.vars.get(name).cloned()
    }

    fn path_dirs(&self) -> Vec<PathBuf> {
        self.path_dirs.clone()
    }
}

fn create_fake_tool(dir: &Path, name: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, "#!/bin/sh\n").expect("write fake tool");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755))
            .expect("chmod fake tool");
    }
    path
}

#[test]
fn native_windows_msvc_uses_sdk_rc_exe_and_res_output() {
    let temp = tempfile::tempdir().expect("tempdir");
    let sdk_root = temp.path().join("sdk");
    let arch_dir = if cfg!(target_arch = "aarch64") {
        "arm64"
    } else {
        "x64"
    };
    let rc_dir = sdk_root.join("bin").join("10.0.26100.0").join(arch_dir);
    fs::create_dir_all(&rc_dir).expect("create sdk rc dir");
    let rc_path = rc_dir.join("rc.exe");
    fs::write(&rc_path, b"").expect("write rc.exe");

    let env = TestEnv::new()
        .with_var("WindowsSdkDir", sdk_root.to_string_lossy().into_owned())
        .with_var("WindowsSDKVersion", "10.0.26100.0\\");
    let target = WindowsTarget {
        env: TargetEnv::Msvc,
        arch: "x86_64".to_owned(),
    };

    let compiler = resolve_compiler(&target, HostOs::Windows, &env).expect("resolve rc.exe");
    assert_eq!(compiler, ResourceCompiler::RcExe(rc_path.clone()));
    assert_eq!(compiler.output_filename(), "magnitude-inference.res");
    assert_eq!(compiler.display_program(), rc_path.as_path());

    let cmd = compiler.command(Path::new("in.rc"), Path::new("out.res"));
    let args: Vec<_> = cmd
        .get_args()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    assert_eq!(args, vec!["/nologo", "/fo", "out.res", "in.rc"]);
}

#[test]
fn native_windows_msvc_falls_back_to_rc_exe_on_path() {
    let env = TestEnv::new();
    let target = WindowsTarget {
        env: TargetEnv::Msvc,
        arch: "x86_64".to_owned(),
    };
    let compiler = resolve_compiler(&target, HostOs::Windows, &env).expect("fallback rc.exe");
    assert_eq!(compiler, ResourceCompiler::RcExe(PathBuf::from("rc.exe")));
}

#[test]
fn unix_host_windows_gnu_selects_prefixed_windres_coff_object() {
    let temp = tempfile::tempdir().expect("tempdir");
    let windres = create_fake_tool(temp.path(), "x86_64-w64-mingw32-windres");

    let env = TestEnv::new().with_path_dir(temp.path().to_path_buf());
    let target = WindowsTarget {
        env: TargetEnv::parse("gnu", "").expect("parse gnu"),
        arch: "x86_64".to_owned(),
    };

    let compiler = resolve_compiler(&target, HostOs::Unix, &env).expect("resolve windres");
    assert_eq!(
        compiler,
        ResourceCompiler::Windres {
            program: windres.clone(),
            output_format: WindresOutputFormat::Coff,
            bfd_target: Some("pe-x86-64"),
        }
    );
    assert_eq!(compiler.output_filename(), "magnitude-inference-res.o");
    assert_eq!(compiler.display_program(), windres.as_path());

    let cmd = compiler.command(Path::new("in.rc"), Path::new("out.o"));
    let args: Vec<_> = cmd
        .get_args()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        args,
        vec![
            "-J", "rc", "-O", "coff", "-F", "pe-x86-64", "-i", "in.rc", "-o", "out.o"
        ]
    );
}

#[test]
fn gnullvm_prefers_llvm_windres() {
    let temp = tempfile::tempdir().expect("tempdir");
    let llvm_windres = create_fake_tool(temp.path(), "llvm-windres");
    let _mingw_windres = create_fake_tool(temp.path(), "x86_64-w64-mingw32-windres");

    let env = TestEnv::new().with_path_dir(temp.path().to_path_buf());
    let target = WindowsTarget {
        env: TargetEnv::parse("gnu", "llvm").expect("parse gnullvm"),
        arch: "x86_64".to_owned(),
    };

    let compiler = resolve_compiler(&target, HostOs::Unix, &env).expect("resolve llvm-windres");
    assert_eq!(
        compiler,
        ResourceCompiler::Windres {
            program: llvm_windres,
            output_format: WindresOutputFormat::Coff,
            bfd_target: Some("pe-x86-64"),
        }
    );
}

#[test]
fn unix_host_windows_msvc_cross_compile_uses_llvm_rc_or_windres_res() {
    let temp_windres = tempfile::tempdir().expect("tempdir");
    let windres = create_fake_tool(temp_windres.path(), "x86_64-w64-mingw32-windres");
    let target = WindowsTarget {
        env: TargetEnv::Msvc,
        arch: "x86_64".to_owned(),
    };

    let compiler = resolve_compiler(
        &target,
        HostOs::Unix,
        &TestEnv::new().with_path_dir(temp_windres.path().to_path_buf()),
    )
    .expect("resolve windres -O res");
    assert_eq!(
        compiler,
        ResourceCompiler::Windres {
            program: windres,
            output_format: WindresOutputFormat::Res,
            bfd_target: None,
        }
    );
    assert_eq!(compiler.output_filename(), "magnitude-inference.res");

    let temp_llvm = tempfile::tempdir().expect("tempdir");
    let llvm_rc = create_fake_tool(temp_llvm.path(), "llvm-rc");
    let compiler = resolve_compiler(
        &target,
        HostOs::Unix,
        &TestEnv::new().with_path_dir(temp_llvm.path().to_path_buf()),
    )
    .expect("resolve llvm-rc");
    assert_eq!(compiler, ResourceCompiler::LlvmRc(llvm_rc));
    assert_eq!(compiler.output_filename(), "magnitude-inference.res");
}

#[test]
fn missing_gnu_compiler_fails_closed_with_actionable_error() {
    let env = TestEnv::new();
    let target = WindowsTarget {
        env: TargetEnv::Gnu { llvm_abi: false },
        arch: "x86_64".to_owned(),
    };
    let err = resolve_compiler(&target, HostOs::Unix, &env)
        .expect_err("missing windres must fail closed");
    assert!(err.contains("x86_64-w64-mingw32-windres"), "unexpected error: {err}");
    assert!(err.contains("mingw-w64"), "unexpected error: {err}");
}

#[test]
fn unsupported_target_env_fails_closed() {
    let err = TargetEnv::parse("unknown-env", "").expect_err("unknown env must fail");
    assert!(err.contains("unknown-env"), "unexpected error: {err}");
}

#[test]
fn manifest_and_rc_render_arch_version_and_escaping() {
    assert_eq!(
        strip_verbatim_prefix(Path::new(r"\\?\C:\repo\Magnitude.ico")),
        r"C:\repo\Magnitude.ico"
    );
    let manifest = render_manifest_xml("0.3.20-alpha.1", "x86_64");
    assert!(manifest.contains(r#"version="0.3.20.0""#));
    assert!(manifest.contains(r#"processorArchitecture="amd64""#));
    assert!(manifest.contains("longPathAware"));

    let arm64_manifest = render_manifest_xml("1.2.3", "aarch64");
    assert!(arm64_manifest.contains(r#"processorArchitecture="arm64""#));

    let rc = render_rc_script(
        Path::new(r"\\?\C:\repo\Magnitude.ico"),
        Path::new(r"C:\out\magnitude-inference.manifest"),
        "0.3.20-rc.1",
        r#"Magnitude "AI" Inc."#,
    );
    assert!(rc.contains(r#"1 ICON "C:\\repo\\Magnitude.ico""#));
    assert!(rc.contains(r#"1 24 "C:\\out\\magnitude-inference.manifest""#));
    assert!(rc.contains("FILEVERSION 0,3,20,0"));
    assert!(rc.contains(r#"VALUE "CompanyName", "Magnitude ""AI"" Inc.\0""#));
    assert!(rc.contains(r#"VALUE "ProductVersion", "0.3.20-rc.1\0""#));
}

#[test]
fn compiles_real_icon_and_resources_when_host_tool_is_available() {
    let icon_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../packages/release/resources/windows/Magnitude.ico")
        .canonicalize()
        .expect("resolve Magnitude.ico");

    let target = if HostOs::current() == HostOs::Windows {
        WindowsTarget {
            env: TargetEnv::Msvc,
            arch: "x86_64".to_owned(),
        }
    } else {
        WindowsTarget {
            env: TargetEnv::Gnu { llvm_abi: false },
            arch: "x86_64".to_owned(),
        }
    };

    let Ok(compiler) = resolve_compiler(&target, HostOs::current(), &ProcessEnv) else {
        // Host does not have MinGW windres installed; compiler selection unit tests above still run.
        return;
    };

    let out_dir = tempfile::tempdir().expect("tempdir");
    let artifact = compile_resources(
        out_dir.path(),
        &icon_path,
        "0.3.20",
        "Magnitude AI Inc.",
        &target.arch,
        &compiler,
    )
    .expect("compile real Windows PE resources");
    let metadata = fs::metadata(&artifact).expect("artifact exists");
    assert!(
        metadata.len() > 1024,
        "expected compiled resource artifact with embedded icon, got {} bytes",
        metadata.len()
    );
}
