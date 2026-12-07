mod windows_resources;

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    // Every input is a variable Cargo sets for the unit (`TARGET`, `PROFILE`,
    // `RUSTC`), whose change already rebuilds it; on Windows we also track the
    // shared application icon and optional publisher override.
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=windows_resources.rs");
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
    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"),
    );
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set"));
    let icon_path = manifest_dir
        .join("../../../packages/release/resources/windows/Magnitude.ico")
        .canonicalize()
        .unwrap_or_else(|e| panic!("failed to resolve Magnitude.ico: {e}"));
    // Strip Windows extended-length verbatim prefix `\\?\` because rc.exe rejects it.
    let icon_str = windows_resources::strip_verbatim_prefix(&icon_path);
    println!("cargo:rerun-if-changed={icon_str}");

    let pkg_version = env::var("CARGO_PKG_VERSION").expect("CARGO_PKG_VERSION must be set");
    let company = env::var("MAGNITUDE_WINDOWS_PUBLISHER")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "Magnitude AI Inc.".to_owned());

    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let target_abi = env::var("CARGO_CFG_TARGET_ABI").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").expect("CARGO_CFG_TARGET_ARCH must be set");
    let target = windows_resources::WindowsTarget {
        env: windows_resources::TargetEnv::parse(&target_env, &target_abi)
            .unwrap_or_else(|e| panic!("{e}")),
        arch: target_arch.clone(),
    };
    let compiler = windows_resources::resolve_compiler(
        &target,
        windows_resources::HostOs::current(),
        &windows_resources::ProcessEnv,
    )
    .unwrap_or_else(|e| panic!("{e}"));

    let resource_artifact = windows_resources::compile_resources(
        &out_dir,
        &icon_path,
        &pkg_version,
        &company,
        &target_arch,
        &compiler,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    println!(
        "cargo:rustc-link-arg-bin=magnitude-inference={}",
        resource_artifact.display()
    );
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
