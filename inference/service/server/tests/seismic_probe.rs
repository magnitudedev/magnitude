//! Verifies that the compiled `magnitude-inference` binary serves `seismic-probe`
//! invocations before CLI parsing or heap-policy setup.

use std::process::Command;

#[test]
fn magnitude_inference_serves_seismic_probe_before_cli_parsing() {
    let binary = option_env!("CARGO_BIN_EXE_magnitude-inference").map(std::ffi::OsString::from)
        .or_else(|| std::env::var_os("CARGO_BIN_EXE_magnitude-inference"))
        .expect("cargo provides the magnitude-inference binary for integration tests");
    let output = Command::new(binary)
        .args([seismic::PROBE_COMMAND, "unsupported-backend", "dev", "probe"])
        .output()
        .expect("spawn magnitude-inference as a probe process");

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "probe process should reach serve_probe_if_asked() and exit 1, not clap exit 2; stderr: {stderr}"
    );
    assert!(
        stderr.contains("this build has no probes of backend"),
        "expected serve_probe_if_asked() error on stderr, got: {stderr}"
    );
    assert!(
        !stderr.contains("unrecognized subcommand"),
        "clap must not intercept seismic-probe; stderr: {stderr}"
    );
}
