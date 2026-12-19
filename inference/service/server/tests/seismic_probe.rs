//! Verifies that the compiled `magnitude-inference` binary serves `seismic-probe`
//! invocations before CLI parsing or heap-policy setup.

use std::process::Command;

#[test]
fn magnitude_inference_serves_seismic_probe_before_cli_parsing() {
    // Cargo only sets `CARGO_BIN_EXE_*` during `cargo test`, not during
    // `cargo clippy --all-targets` / `cargo check --all-targets`.
    let Some(bin) = option_env!("CARGO_BIN_EXE_magnitude-inference") else {
        panic!("CARGO_BIN_EXE_magnitude-inference is set by cargo test");
    };
    let output = Command::new(bin)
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
