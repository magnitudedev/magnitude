mod windows_resources;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    // Every input is a variable Cargo sets for the unit (`TARGET`, `PROFILE`,
    // `RUSTC`), whose change already rebuilds it; on Windows we also track the
    // shared application icon and optional publisher override.
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=windows_resources.rs");
    let target = env::var("TARGET").expect("TARGET must be set");
    let profile = env::var("PROFILE").expect("PROFILE must be set");
    let rustc = rustc_version();
    emit("SERVICE_BUILD_TARGET", &target);
    emit("SERVICE_BUILD_PROFILE", &profile);
    emit("SERVICE_RUSTC_VERSION", &rustc);
    write_build_metadata(&target, &profile, &rustc);
    // The installation layout keeps runtime-loaded libraries (NVRTC) in `runtime/` beside `bin/`.
    // Apple executables own no libraries and carry no rpath.
    match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") => println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../runtime"),
        Ok("windows") => embed_windows_resources(),
        _ => {}
    }
}

/// Writes `<OUT_DIR>/icn-build-metadata.json` with the build-time fields of
/// `IcnBinaryIdentity` (`version`, `api_version`, `capabilities`, `target`,
/// `profile`, `rustc`) so cross-compile builds can assemble `IcnBinaryIdentity`
/// without executing the target binary.
fn write_build_metadata(target: &str, profile: &str, rustc: &str) {
    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"),
    );
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set"));
    let version = env::var("CARGO_PKG_VERSION").expect("CARGO_PKG_VERSION must be set");

    let contracts_path = manifest_dir.join("../contracts/src/bootstrap_protocol.rs");
    let identity_path = manifest_dir.join("src/build_identity.rs");
    println!("cargo:rerun-if-changed={}", contracts_path.display());
    println!("cargo:rerun-if-changed={}", identity_path.display());

    let contracts_src = fs::read_to_string(&contracts_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", contracts_path.display()));
    let identity_src = fs::read_to_string(&identity_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", identity_path.display()));

    let api_version = parse_api_version(&contracts_src);
    let capabilities = parse_capabilities(&identity_src);
    let capabilities_json = capabilities
        .iter()
        .map(|cap| json_string(cap))
        .collect::<Vec<_>>()
        .join(",");

    let json = format!(
        "{{\"version\":{},\"api_version\":{},\"capabilities\":[{}],\"target\":{},\"profile\":{},\"rustc\":{}}}\n",
        json_string(&version),
        api_version,
        capabilities_json,
        json_string(target),
        json_string(profile),
        json_string(rustc),
    );
    let metadata_path = out_dir.join("icn-build-metadata.json");
    fs::write(&metadata_path, json)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", metadata_path.display()));
}

fn parse_api_version(source: &str) -> u32 {
    let marker = "pub const API_VERSION: u32 =";
    let rest = source
        .split_once(marker)
        .unwrap_or_else(|| panic!("missing `{marker}` in bootstrap_protocol.rs"))
        .1;
    let value = rest
        .split_once(';')
        .unwrap_or_else(|| panic!("unterminated `API_VERSION` constant in bootstrap_protocol.rs"))
        .0
        .trim();
    value
        .parse::<u32>()
        .unwrap_or_else(|e| panic!("invalid `API_VERSION` `{value}`: {e}"))
}

fn parse_capabilities(source: &str) -> Vec<String> {
    let after_field = source
        .split_once("capabilities:")
        .unwrap_or_else(|| panic!("missing `capabilities:` in build_identity.rs"))
        .1;
    let after_open = after_field
        .split_once('[')
        .unwrap_or_else(|| panic!("missing `[` for `capabilities` in build_identity.rs"))
        .1;
    let body = after_open
        .split_once(']')
        .unwrap_or_else(|| panic!("missing `]` for `capabilities` in build_identity.rs"))
        .0;
    let mut capabilities = Vec::new();
    let mut rest = body;
    while let Some((_, after_quote)) = rest.split_once('"') {
        let (item, tail) = after_quote
            .split_once('"')
            .unwrap_or_else(|| panic!("unterminated capability string in build_identity.rs"));
        capabilities.push(item.to_owned());
        rest = tail;
    }
    assert!(
        !capabilities.is_empty(),
        "parsed empty `capabilities` list from build_identity.rs"
    );
    capabilities
}

fn json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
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
