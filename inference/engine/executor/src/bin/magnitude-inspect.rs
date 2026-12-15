//! `magnitude-inspect`: offline production-path verifier & failure replayer.
//!
//! Usage:
//!   magnitude-inspect verify [--backend <all|metal|vulkan|cuda|cuda-sm120|cpu>] [--profile <path.json>] [--models <all|list>] [--json]
//!   magnitude-inspect replay <CASE.json> [--emit-bundle <dir>] [--diff <before.json>]

use std::path::PathBuf;
use std::process::ExitCode;

use magnitude_executor::offline_verify::{
    OfflineVerifyConfig, ReplayOptions, diff_reports, load_profile, replay_case_with_options, run,
    targets_for_selector,
};

const USAGE: &str = "\
Usage:
  magnitude-inspect verify [--backend <all|metal|metal-apple10|vulkan|cuda|cuda-sm120|cpu>] [--profile <path.json>] [--models <all|list>] [--require-toolchain] [--diff <BEFORE.json>] [--out <AFTER.json>] [--emit-cases <dir>] [--measured-ms <ms> [--measured-delta-ms <ms>]] [--json]
  magnitude-inspect replay <CASE.json> [--emit-bundle <dir>] [--diff <before.json>]

  A measured time applies to one model and one target as an empirical comparison (requires --profile with calibration).
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match args[0].as_str() {
        "verify" => run_verify(&args[1..]),
        "replay" => run_replay(&args[1..]),
        other => {
            eprintln!("unknown subcommand `{other}`\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}

fn run_verify(args: &[String]) -> ExitCode {
    let mut backend = "all".to_owned();
    let mut profile: Option<PathBuf> = None;
    let mut models: Vec<String> = vec!["all".to_owned()];
    let mut measured_ms: Option<f64> = None;
    let mut measured_delta_ms: f64 = 0.0;
    let mut require_toolchain = false;
    let mut diff_before: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut emit_cases_dir: Option<PathBuf> = None;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("missing value for --backend\n{USAGE}");
                    return ExitCode::FAILURE;
                };
                backend = val.clone();
            }
            "--profile" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("missing value for --profile\n{USAGE}");
                    return ExitCode::FAILURE;
                };
                profile = Some(PathBuf::from(val));
            }
            "--models" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("missing value for --models\n{USAGE}");
                    return ExitCode::FAILURE;
                };
                models = val
                    .split(',')
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "--measured-ms" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("missing value for --measured-ms\n{USAGE}");
                    return ExitCode::FAILURE;
                };
                match val.parse::<f64>() {
                    Ok(v) if v.is_finite() && v > 0.0 => measured_ms = Some(v),
                    _ => {
                        eprintln!("invalid --measured-ms `{val}` (expected finite > 0)\n{USAGE}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--measured-delta-ms" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("missing value for --measured-delta-ms\n{USAGE}");
                    return ExitCode::FAILURE;
                };
                match val.parse::<f64>() {
                    Ok(v) if v.is_finite() && v >= 0.0 => measured_delta_ms = v,
                    _ => {
                        eprintln!("invalid --measured-delta-ms `{val}` (expected finite >= 0)\n{USAGE}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--require-toolchain" => require_toolchain = true,
            "--diff" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("missing value for --diff\n{USAGE}");
                    return ExitCode::FAILURE;
                };
                diff_before = Some(PathBuf::from(val));
            }
            "--out" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("missing value for --out\n{USAGE}");
                    return ExitCode::FAILURE;
                };
                out_path = Some(PathBuf::from(val));
            }
            "--emit-cases" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("missing value for --emit-cases\n{USAGE}");
                    return ExitCode::FAILURE;
                };
                emit_cases_dir = Some(PathBuf::from(val));
            }
            "--json" => json = true,
            "-h" | "--help" => {
                print!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("unknown argument `{other}`\n{USAGE}");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let targets = match profile {
        Some(path) => match load_profile(&path) {
            Ok(t) => vec![t],
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => match targets_for_selector(&backend) {
            Ok(ts) => ts,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        },
    };

    let before_json = if let Some(ref path) = diff_before {
        let raw = match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: failed to read --diff {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        };
        match serde_json::from_str::<serde_json::Value>(&raw) {
            Ok(v) => Some(v),
            Err(e) => {
                eprintln!("error: invalid JSON in --diff {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let config = OfflineVerifyConfig {
        targets,
        model_filters: models,
        write_failure_case_dir: Some(
            emit_cases_dir
                .unwrap_or_else(|| std::env::temp_dir().join("magnitude-inspect-cases")),
        ),
        measured_step_ms: measured_ms.map(|m| (m, measured_delta_ms)),
        require_toolchain,
    };

    match run(&config) {
        Ok(report) => {
            if let Some(ref path) = out_path {
                if let Some(parent) = path.parent() {
                    if !parent.as_os_str().is_empty() {
                        if let Err(e) = std::fs::create_dir_all(parent) {
                            eprintln!("error: failed to create {}: {e}", parent.display());
                            return ExitCode::FAILURE;
                        }
                    }
                }
                let serialized =
                    serde_json::to_string_pretty(&report).expect("serialize report");
                if let Err(e) = std::fs::write(path, format!("{serialized}\n")) {
                    eprintln!("error: failed to write --out {}: {e}", path.display());
                    return ExitCode::FAILURE;
                }
            }
            let diff = match before_json.as_ref() {
                Some(before) => match diff_reports(before, &report) {
                    Ok(d) => Some(d),
                    Err(e) => {
                        eprintln!("error: --diff failed: {e}");
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            if json {
                if let Some(ref diff) = diff {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "report": report,
                            "diff": diff,
                        }))
                        .expect("serialize report+diff")
                    );
                } else {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report).expect("serialize report")
                    );
                }
            } else {
                print!("{}", report.format_table());
                if let Some(ref diff) = diff {
                    print!("{}", diff.format_table());
                }
            }
            if report.is_ok() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run_replay(args: &[String]) -> ExitCode {
    let mut case_path: Option<PathBuf> = None;
    let mut opts = ReplayOptions::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--emit-bundle" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("missing value for --emit-bundle\n{USAGE}");
                    return ExitCode::FAILURE;
                };
                opts.emit_bundle_dir = Some(PathBuf::from(val));
            }
            "--diff" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("missing value for --diff\n{USAGE}");
                    return ExitCode::FAILURE;
                };
                opts.diff_before_path = Some(PathBuf::from(val));
            }
            "-h" | "--help" => {
                print!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            other if other.starts_with('-') => {
                eprintln!("unknown argument `{other}`\n{USAGE}");
                return ExitCode::FAILURE;
            }
            positional => {
                if case_path.is_some() {
                    eprintln!("unexpected extra positional argument `{positional}`\n{USAGE}");
                    return ExitCode::FAILURE;
                }
                case_path = Some(PathBuf::from(positional));
            }
        }
        i += 1;
    }

    let Some(path) = case_path else {
        eprintln!("missing <CASE.json>\n{USAGE}");
        return ExitCode::FAILURE;
    };

    match replay_case_with_options(&path, &opts) {
        Ok(msg) => {
            print!("{msg}");
            ExitCode::SUCCESS
        }
        Err(msg) => {
            eprint!("{msg}");
            ExitCode::FAILURE
        }
    }
}
