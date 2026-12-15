//! CLI entrypoint for `seismic-exec`.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use seismic_exec::replay_bundle::{replay_bundle, ReplayBackend, ReplayOptions};

#[derive(Debug, Parser)]
#[command(
    name = "seismic-exec",
    about = "Seismic live-silicon execution bridge and hardware replay bundle runner"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Execute trusted native programs from a ReplayBundleV1 directory.
    ReplayBundle {
        /// Path to the bundle directory containing `bundle.json` and kernel shader files.
        bundle_dir: PathBuf,
        /// Override the backend declared in `bundle.json`.
        #[arg(long)]
        backend: Option<ReplayBackend>,
        /// Run warm execution and changed-binding shifted-offset rebind verification.
        #[arg(long)]
        warm_rebind: bool,
        /// Emit the structured report as JSON instead of human-readable text.
        #[arg(long)]
        json: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Command::ReplayBundle {
            bundle_dir,
            backend,
            warm_rebind,
            json,
        } => {
            let options = ReplayOptions {
                backend_override: backend,
                warm_rebind,
            };
            // SAFETY: This CLI is a native program launcher. The operator
            // supplies trusted programs with matching ABI and buffer bounds.
            match unsafe { replay_bundle(&bundle_dir, &options) } {
                Ok(report) => {
                    if json {
                        match serde_json::to_string_pretty(&report) {
                            Ok(rendered) => println!("{rendered}"),
                            Err(e) => {
                                eprintln!("failed to serialize replay report to JSON: {e}");
                                return ExitCode::FAILURE;
                            }
                        }
                    } else {
                        print!("{}", report.format_human());
                    }
                    if report.overall_ok {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::FAILURE
                    }
                }
                Err(err) => {
                    if json {
                        let payload = serde_json::json!({
                            "overall_ok": false,
                            "error": err.to_string(),
                        });
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&payload).unwrap_or_else(|_| format!(
                                "{{\"overall_ok\":false,\"error\":\"{err}\"}}"
                            ))
                        );
                    } else {
                        eprintln!("replay-bundle error: {err}");
                    }
                    ExitCode::FAILURE
                }
            }
        }
    }
}
