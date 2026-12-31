#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context;
use clap::{Parser, Subcommand};
use magnitude_service_api::{AppState, ServerIdentity, app};
use magnitude_service_contracts::bootstrap_protocol::{
    API_VERSION, IcnStartupRecord, IcnStartupRecordType,
};
use magnitude_service_contracts::models::LocalModelsConfiguration;
use magnitude_service_models::InventoryConfig;
use magnitude_service_server::allocator;
use magnitude_service_server::build_identity;
use magnitude_service_server::configurations::LoadBounds;
use magnitude_service_server::machine_budget::{Duty, MachineBudget};
use magnitude_service_server::priority;
use magnitude_service_server::residency::worker::run_inference_worker;
use magnitude_service_server::store_runtime::{StoreRuntimeConfig, SwappableRuntime};
use magnitude_service_server::worker_process::{self, WorkerLauncher};
use tower_http::trace::{DefaultOnResponse, TraceLayer};

mod installation;
mod parent_control;
mod startup;
mod telemetry;

use startup::open_installation_catalog;

#[derive(Debug, Parser)]
#[command(
    name = env!("CARGO_BIN_NAME"),
    version,
    about = "Magnitude inference service"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

/// Parsed `--model-idle-timeout-minutes` value: `1..=65535` minutes, or `0`/`never` to disable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ModelIdleTimeoutArg(Option<std::num::NonZeroU16>);

impl ModelIdleTimeoutArg {
    fn as_duration(self) -> Option<std::time::Duration> {
        self.0
            .map(|minutes| std::time::Duration::from_secs(u64::from(minutes.get()) * 60))
    }
}

impl std::str::FromStr for ModelIdleTimeoutArg {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("never") || trimmed == "0" {
            return Ok(Self(None));
        }
        let parsed = trimmed
            .parse::<std::num::NonZeroU16>()
            .map_err(|_| format!("expected 1..=65535, 0, or \"never\", got \"{raw}\""))?;
        Ok(Self(Some(parsed)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum WorkerDutyArg {
    Serving,
    Background,
}

impl From<WorkerDutyArg> for Duty {
    fn from(value: WorkerDutyArg) -> Self {
        match value {
            WorkerDutyArg::Serving => Duty::Serving,
            WorkerDutyArg::Background => Duty::Background,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    Serve {
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: SocketAddr,
        /// Opaque owner-provided identity echoed by the startup and health protocols.
        #[arg(long, default_value = "standalone")]
        instance_id: String,
        /// Exit when the private owning process closes stdin.
        #[arg(long)]
        exit_on_stdin_eof: bool,
        /// Private owner capability. Prefer the environment-backed form used by managed launch.
        #[arg(long, env = "MAGNITUDE_ICN_AUTH_TOKEN", hide_env_values = true)]
        auth_token: Option<String>,
        /// Magnitude-owned model inventory and Hugging Face cache root.
        #[arg(long, visible_alias = "models-dir")]
        model_store: Option<PathBuf>,
        /// Magnitude-owned root for all disposable derived cache data, including formed kernels.
        #[arg(long)]
        cache_root: Option<PathBuf>,
        /// JSON local-models configuration (roots, added models, hidden models, drafters) in
        /// effect before the first scan; the owner replaces it at runtime.
        #[arg(long)]
        local_models_config: Option<PathBuf>,
        /// JSON GPU device selection (automatic or custom device IDs) in effect at startup;
        /// the owner replaces it at runtime via `PUT /api/v1/hardware/devices`.
        #[arg(long)]
        devices_config: Option<PathBuf>,
        /// JSON RAM/VRAM memory limits configuration in effect at startup;
        /// the owner replaces it at runtime via `PUT /api/v1/hardware/memory-limits`.
        #[arg(long)]
        memory_limits_config: Option<PathBuf>,
        /// Verified release or prepared development installation.
        #[arg(long)]
        installation: PathBuf,
        /// Minutes a loaded model stays resident without requests before it is unloaded (`0` or `never` disables idle unloading).
        #[arg(long, default_value = "60")]
        model_idle_timeout_minutes: ModelIdleTimeoutArg,
        /// Evaluation: the ceiling on every load's weights.
        #[arg(long, hide = true)]
        weight_cap: Option<u64>,
        /// Evaluation: the context every load serves, in place of its model's declared one.
        #[arg(long, hide = true)]
        context_tokens: Option<usize>,
        /// Evaluation: every load decodes plainly, its drafter left out.
        #[arg(long, hide = true)]
        plain: bool,
        /// Opt-in directory allowlist for confined MongrelKV page loading (repeatable; disabled when omitted).
        #[arg(long = "enable-mongrel-kv-dir")]
        mongrel_kv_dirs: Vec<PathBuf>,
        /// Allow base64-encoded inline MongrelKV page submission (default: disabled).
        #[arg(long)]
        allow_mongrel_kv_inline: bool,
        /// Shared RFC 2104 HMAC-SHA256 key for verifying MongrelKV page manifests.
        #[arg(long, env = "MAGNITUDE_MONGREL_KV_HMAC_KEY", hide_env_values = true)]
        mongrel_kv_hmac_key: Option<String>,
        /// File containing the shared RFC 2104 HMAC-SHA256 key (preferred over CLI arg).
        #[arg(long)]
        mongrel_kv_hmac_key_file: Option<PathBuf>,
        /// Path to `mindfall_base_fingerprint.json` pinning `vo_basis_sha256` and `is_oscar_rv_folded`.
        #[arg(long)]
        mongrel_kv_base_fingerprint: Option<PathBuf>,
        /// Pin expected `system_prompt_sha256` (requires manifest provenance).
        #[arg(long)]
        mongrel_kv_system_prompt_sha256: Option<String>,
        /// Require a verified companion manifest and combined checksum for every MongrelKV page.
        #[arg(long)]
        mongrel_kv_require_manifest: bool,
        /// Opt-in immutable path cache for MongrelKV pages (default: disabled; only enable for content-addressed/immutable directories).
        #[arg(long)]
        mongrel_kv_immutable_page_cache: bool,
    },
    Doctor,
    Version {
        #[arg(long)]
        json: bool,
    },
    /// The contained engine worker: load one model and serve it over its dedicated IPC pipe.
    #[command(hide = true)]
    InferenceWorker {
        /// The threads the worker may run at once: its share of the machine.
        #[arg(long)]
        threads: std::num::NonZeroUsize,
        /// Scheduling duty of this worker: serving runs at normal priority; background jobs run
        /// at reduced priority.
        #[arg(long, value_enum, default_value_t = WorkerDutyArg::Serving)]
        duty: WorkerDutyArg,
    },
}

fn main() -> anyhow::Result<()> {
    // SAFETY: no other thread has started yet.
    unsafe { magnitude_service_server::isolate_hub_credentials() };
    magnitude_executor::main_with_setup(
        "magnitude-main",
        || {
            let cli = Cli::parse();
            if uses_service_heap_policy(&cli.command) {
                allocator::configure();
                // Cap third-party rayon global thread pools (e.g. `tokenizers`) inside `serve`
                // so tokenizer/header processing never wakes `nproc` threads on high-core CPUs.
                // SAFETY: setup runs on the OS main thread before any other thread starts.
                unsafe {
                    std::env::set_var(
                        "RAYON_NUM_THREADS",
                        MachineBudget::host()
                            .service_split()
                            .pool_share
                            .get()
                            .to_string(),
                    );
                }
                priority::configure_service();
            }
            cli.command
        },
        serve,
    )
}

/// Whether `command` uses the service process's capped-arena heap policy (`M_ARENA_MAX=2`).
///
/// The inference worker runs parallel C++ shader compilation (`glslang` / `spirv-tools`)
/// across many threads and must keep default per-thread glibc arenas; it trims freed pages
/// explicitly after model load via `seismic::return_freed_pages()`.
fn uses_service_heap_policy(command: &Command) -> bool {
    matches!(command, Command::Serve { .. })
}

fn serve(command: Command) -> anyhow::Result<()> {
    match command {
        // The engine worker speaks framed IPC over stdin and its dedicated inherited write pipe
        // (stdout is redirected to stderr at spawn time). It exports no telemetry and runs no
        // async runtime of the service's; diagnostics go to stderr, which the service records.
        Command::InferenceWorker { threads, duty } => {
            priority::configure_worker(duty.into());
            worker_process::install_parent_watchdog()?;
            telemetry::init_worker()?;
            run_inference_worker(threads)
        }
        command => {
            if uses_service_heap_policy(&command) {
                priority::apply_current_thread_background();
                // The service's own pools (catalog assessment, inventory scans, the engine's
                // auxiliary pools it opens) are background work beside a serving worker.
                // Use `service_split().pool_share` so concurrent blocking assessments plus
                // `seismic-pool` helpers stay strictly within `Duty::Background`.
                seismic::threads::set_share(
                    MachineBudget::host().service_split().pool_share.get(),
                );
            }
            seismic_threads_tokio::runtime()
                .context("failed to start the service runtime")?
                .block_on(run(command))
        }
    }
}

const RUNTIME_SHUTDOWN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(12);

async fn shutdown_with_deadline(
    shutdown: impl std::future::Future<Output = ()>,
    timeout: std::time::Duration,
) -> bool {
    match tokio::time::timeout(timeout, shutdown).await {
        Ok(()) => true,
        Err(_) => {
            tracing::warn!(
                timeout_secs = timeout.as_secs(),
                "runtime shutdown exceeded deadline; continuing exit"
            );
            false
        }
    }
}

async fn run(command: Command) -> anyhow::Result<()> {
    let mut parent_shutdown = if matches!(
        &command,
        Command::Serve {
            exit_on_stdin_eof: true,
            ..
        }
    ) {
        Some(parent_control::install()?)
    } else {
        None
    };
    let _telemetry = telemetry::init(matches!(&command, Command::Serve { .. }))?;
    match command {
        Command::Serve {
            bind,
            instance_id,
            exit_on_stdin_eof: _,
            auth_token,
            model_store,
            cache_root,
            local_models_config,
            devices_config,
            memory_limits_config,
            installation,
            model_idle_timeout_minutes,
            weight_cap,
            context_tokens,
            plain,
            mongrel_kv_dirs,
            allow_mongrel_kv_inline,
            mongrel_kv_hmac_key,
            mongrel_kv_hmac_key_file,
            mongrel_kv_base_fingerprint,
            mongrel_kv_system_prompt_sha256,
            mongrel_kv_require_manifest,
            mongrel_kv_immutable_page_cache,
        } => {
            let mut mongrel_kv = magnitude_engine::mongrelkv::MongrelKvConfig::disabled();
            mongrel_kv.allowed_page_dirs = mongrel_kv_dirs;
            mongrel_kv.allow_inline_pages = allow_mongrel_kv_inline;
            mongrel_kv.immutable_page_cache = mongrel_kv_immutable_page_cache;
            if mongrel_kv_hmac_key.is_some() && mongrel_kv_hmac_key_file.is_some() {
                anyhow::bail!("specify either --mongrel-kv-hmac-key or --mongrel-kv-hmac-key-file, not both");
            }
            if let Some(key) = mongrel_kv_hmac_key {
                if key.is_empty() {
                    anyhow::bail!("--mongrel-kv-hmac-key must not be empty");
                }
                mongrel_kv.security_policy.manifest_hmac_key = Some(key.into_bytes());
            } else if let Some(ref key_path) = mongrel_kv_hmac_key_file {
                let key = magnitude_engine::mongrelkv::MongrelKvConfig::read_hmac_key_file(
                    key_path,
                )
                .with_context(|| {
                    format!(
                        "invalid --mongrel-kv-hmac-key-file at {}",
                        key_path.display()
                    )
                })?;
                mongrel_kv.security_policy.manifest_hmac_key = Some(key);
            }
            if let Some(ref bfp_path) = mongrel_kv_base_fingerprint {
                mongrel_kv = mongrel_kv
                    .with_base_fingerprint_file(bfp_path)
                    .with_context(|| {
                        format!(
                            "invalid --mongrel-kv-base-fingerprint at {}",
                            bfp_path.display()
                        )
                    })?;
            }
            if let Some(sys_sha) = mongrel_kv_system_prompt_sha256 {
                mongrel_kv.security_policy.expected_system_prompt_sha256 = Some(sys_sha);
                mongrel_kv.security_policy.require_system_prompt_sha256 = true;
            }
            if mongrel_kv_require_manifest {
                mongrel_kv.security_policy.require_manifest = true;
                mongrel_kv.security_policy.require_checksum = true;
            }
            mongrel_kv
                .validate_startup_policy()
                .context("invalid MongrelKV startup configuration")?;
            magnitude_service_utils::owner::spawn("the allocator's release of free memory", allocator::release_free_memory());
            let bounds = LoadBounds { weight_bound: weight_cap.map(magnitude_executor::WeightBound::Cap), context_tokens, plain };
            let installation = installation::Installation::load(&installation)
                .context("invalid ICN installation")?;
            let release_catalog = Arc::new(open_installation_catalog(&installation)?);
            let worker_launcher = WorkerLauncher::current()?;
            let inventory_root = match model_store {
                Some(root) => root,
                None => InventoryConfig::default_root()
                    .context("failed to determine default model store")?,
            };
            let cache_root = match cache_root {
                Some(root) => root,
                None => InventoryConfig::default_cache_root()
                    .context("failed to determine default cache root")?,
            };
            let initial_local_models = match local_models_config {
                Some(path) => read_local_models_configuration(&path)?,
                None => LocalModelsConfiguration::default(),
            };
            let initial_devices = match devices_config {
                Some(path) => {
                    let raw = std::fs::read_to_string(&path).with_context(|| {
                        format!("failed to read devices configuration at {}", path.display())
                    })?;
                    let parsed: magnitude_service_contracts::SetHardwareDevicesRequest =
                        serde_json::from_str(&raw).with_context(|| {
                            format!("failed to parse devices configuration at {}", path.display())
                        })?;
                    Some(parsed)
                }
                None => None,
            };
            let initial_memory_limits = match memory_limits_config {
                Some(path) => {
                    let raw = std::fs::read_to_string(&path).with_context(|| {
                        format!(
                            "failed to read memory limits configuration at {}",
                            path.display()
                        )
                    })?;
                    let parsed: magnitude_service_contracts::HardwareMemoryLimits =
                        serde_json::from_str(&raw).with_context(|| {
                            format!(
                                "failed to parse memory limits configuration at {}",
                                path.display()
                            )
                        })?;
                    Some(parsed)
                }
                None => None,
            };
            let runtime = SwappableRuntime::start_with_memory_limits(
                StoreRuntimeConfig {
                    cache_root,
                    release_catalog,
                    worker_launcher,
                    bounds,
                    instance_id: instance_id.clone(),
                    idle_timeout: model_idle_timeout_minutes.as_duration(),
                },
                inventory_root,
                initial_local_models,
                initial_devices,
                initial_memory_limits,
            )
            .await?;
            let native_build = build_identity::native_build();
            let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
            let shutdown_tx = Arc::new(shutdown_tx);
            let mut state = AppState::new()
                .with_shutdown(shutdown_rx.clone())
                .with_model_downloads(Arc::new(runtime.clone()))
                .with_hugging_face_catalog(Arc::new(runtime.clone()))
                .with_model_candidates(Arc::new(runtime.clone()))
                .with_identity(ServerIdentity {
                    instance_id: instance_id.clone(),
                    api_version: API_VERSION,
                    native_build: native_build.clone(),
                })
                .with_model_domains(
                    Arc::new(runtime.clone()),
                    Arc::new(runtime.clone()),
                )
                .with_model_assessments(Arc::new(runtime.clone()))
                .with_hardware(Arc::new(runtime.clone()))
                .with_hardware_devices(Arc::new(runtime.clone()))
                .with_hardware_memory_limits(Arc::new(runtime.clone()))
                .with_model_store(Arc::new(runtime.clone()))
                .with_model_idle_timeout(Arc::new(runtime.clone()))
                .with_model_controller(Arc::new(runtime.clone()));
            if let Some(auth_token) = auth_token {
                state = state.with_authorization(auth_token);
            }
            let serving = magnitude_serving::Serving::new(Arc::new(runtime.clone()))
                .with_shutdown(shutdown_rx)
                .with_mongrel_kv(mongrel_kv);
            let listener = tokio::net::TcpListener::bind(bind)
                .await
                .with_context(|| format!("failed to bind {bind}"))?;
            let address = listener
                .local_addr()
                .context("failed to read bound address")?;
            let app = app(state, serving).layer(
                TraceLayer::new_for_http()
                    .make_span_with(telemetry::http_request_span)
                    .on_response(DefaultOnResponse::new().level(tracing::Level::INFO)),
            );
            let startup = IcnStartupRecord {
                record_type: IcnStartupRecordType::IcnReady,
                protocol_version: 1,
                origin: format!("http://{address}"),
                instance_id: instance_id.clone(),
                pid: std::process::id(),
                api_version: API_VERSION,
                native_build,
            };
            println!("MAGNITUDE_ICN_READY {}", serde_json::to_string(&startup)?);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            tracing::info!(
                service.name = telemetry::SERVICE_NAME,
                server.address = %address,
                "inference service ready"
            );
            let graceful_shutdown_tx = Arc::clone(&shutdown_tx);
            let served = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    match parent_shutdown.as_mut() {
                        Some(receiver) => tokio::select! {
                            _ = interrupt_signal() => {},
                            _ = receiver.wait_for(|shutdown| *shutdown) => {},
                        },
                        None => interrupt_signal().await,
                    }
                    graceful_shutdown_tx.send_replace(true);
                })
                .await;
            shutdown_tx.send_replace(true);
            let _ = shutdown_with_deadline(runtime.shutdown(), RUNTIME_SHUTDOWN_TIMEOUT).await;
            served?;
            tracing::info!("inference service stopped");
        }
        Command::Doctor => println!("inference engine loaded successfully"),
        Command::Version { json } => {
            if json {
                println!("{}", serde_json::to_string(&build_identity::identity())?);
            } else {
                println!("{}", env!("CARGO_PKG_VERSION"));
            }
        }
        Command::InferenceWorker { .. } => {
            unreachable!("the inference worker runs without the service runtime")
        }
    }
    Ok(())
}

fn read_local_models_configuration(
    path: &std::path::Path,
) -> anyhow::Result<magnitude_service_contracts::models::LocalModelsConfiguration> {
    let bytes = std::fs::read(path).with_context(|| {
        format!(
            "failed to read local-models configuration {}",
            path.display()
        )
    })?;
    serde_json::from_slice(&bytes)
        .with_context(|| format!("invalid local-models configuration {}", path.display()))
}

#[cfg(unix)]
async fn interrupt_signal() {
    use tokio::signal::unix::{SignalKind, signal};
    let mut terminate = signal(SignalKind::terminate()).expect("SIGTERM handler must install");
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {},
        _ = terminate.recv() => {},
    }
}

#[cfg(not(unix))]
async fn interrupt_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_flag_aliases_parse() {
        let aliases = Cli::try_parse_from([
            env!("CARGO_BIN_NAME"),
            "serve",
            "--installation",
            "/tmp/installation.json",
            "--models-dir",
            "/tmp/models",
        ])
        .expect("documented inventory flag aliases should parse");
        let Command::Serve { model_store, .. } = aliases.command else {
            panic!("expected serve command")
        };
        assert_eq!(model_store, Some(PathBuf::from("/tmp/models")));
    }

    #[test]
    fn hugging_face_caches_come_only_from_the_local_models_configuration() {
        assert!(
            Cli::try_parse_from([
                env!("CARGO_BIN_NAME"),
                "serve",
                "--installation",
                "/tmp/installation.json",
                "--hf-cache",
                "/tmp/hf",
            ])
            .is_err()
        );
    }

    #[test]
    fn model_idle_timeout_defaults_to_an_hour_and_supports_never() {
        let parse = |extra: &[&str]| {
            let mut args = vec![
                env!("CARGO_BIN_NAME"),
                "serve",
                "--installation",
                "/tmp/installation.json",
            ];
            args.extend_from_slice(extra);
            Cli::try_parse_from(args).map(|cli| {
                let Command::Serve {
                    model_idle_timeout_minutes,
                    ..
                } = cli.command
                else {
                    panic!("expected serve command")
                };
                model_idle_timeout_minutes.0.map(std::num::NonZeroU16::get)
            })
        };
        assert_eq!(parse(&[]).expect("default"), Some(60));
        assert_eq!(
            parse(&["--model-idle-timeout-minutes", "15"]).expect("configured"),
            Some(15)
        );
        assert_eq!(
            parse(&["--model-idle-timeout-minutes", "0"]).expect("zero disables"),
            None
        );
        assert_eq!(
            parse(&["--model-idle-timeout-minutes", "never"]).expect("never disables"),
            None
        );
        assert!(parse(&["--model-idle-timeout-minutes", "65536"]).is_err());
        assert!(parse(&["--model-idle-timeout-minutes", "-1"]).is_err());
        assert!(parse(&["--model-idle-timeout-minutes", "invalid"]).is_err());
    }

    #[test]
    fn local_models_configuration_is_read_before_the_first_scan() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("local-models.json");
        std::fs::write(
            &path,
            serde_json::json!({
                "roots": [{ "kind": "Ollama", "path": "/home/u/.ollama/models", "enabled": true }],
                "added": [],
                "hidden": [],
                "drafters": []
            })
            .to_string(),
        )
        .expect("configuration file");
        let parsed = Cli::try_parse_from([
            env!("CARGO_BIN_NAME"),
            "serve",
            "--installation",
            "/tmp/installation.json",
            "--local-models-config",
            path.to_str().expect("utf-8 path"),
        ])
        .expect("the local-models configuration flag parses");
        let Command::Serve {
            local_models_config: Some(configured),
            ..
        } = parsed.command
        else {
            panic!("expected serve command with a local-models configuration")
        };
        let configuration =
            read_local_models_configuration(&configured).expect("valid configuration");
        assert_eq!(configuration.roots.len(), 1);

        std::fs::write(&path, b"{\"roots\": 3}").expect("invalid configuration file");
        assert!(read_local_models_configuration(&path).is_err());
    }

    #[test]
    fn managed_parent_pipe_flag_parses() {
        let managed = Cli::try_parse_from([
            env!("CARGO_BIN_NAME"),
            "serve",
            "--installation",
            "/tmp/installation.json",
            "--exit-on-stdin-eof",
        ])
        .expect("managed parent-pipe flag should parse");
        let Command::Serve {
            exit_on_stdin_eof, ..
        } = managed.command
        else {
            panic!("expected serve command")
        };
        assert!(exit_on_stdin_eof);
    }

    #[test]
    fn version_json_reports_native_and_build_provenance() {
        let value = build_identity::identity();
        assert_eq!(value.native_build, build_identity::native_build());
        assert_eq!(value.target, build_identity::TARGET);
        assert_eq!(value.profile, build_identity::PROFILE);
    }

    #[test]
    fn service_heap_policy_applies_only_to_serve_not_inference_worker() {
        let serve = Cli::try_parse_from([
            env!("CARGO_BIN_NAME"),
            "serve",
            "--installation",
            "/tmp/installation.json",
        ])
        .expect("serve parses");
        assert!(uses_service_heap_policy(&serve.command));

        let worker = Cli::try_parse_from([
            env!("CARGO_BIN_NAME"),
            "inference-worker",
            "--threads",
            "8",
        ])
        .expect("inference-worker parses with default serving duty");
        assert!(!uses_service_heap_policy(&worker.command));
        assert!(matches!(
            worker.command,
            Command::InferenceWorker {
                duty: WorkerDutyArg::Serving,
                ..
            }
        ));

        let bg_worker = Cli::try_parse_from([
            env!("CARGO_BIN_NAME"),
            "inference-worker",
            "--threads",
            "4",
            "--duty",
            "background",
        ])
        .expect("inference-worker parses with explicit background duty");
        assert!(matches!(
            bg_worker.command,
            Command::InferenceWorker {
                duty: WorkerDutyArg::Background,
                ..
            }
        ));

        let doctor = Cli::try_parse_from([env!("CARGO_BIN_NAME"), "doctor"]).expect("doctor parses");
        assert!(!uses_service_heap_policy(&doctor.command));
    }

    #[tokio::test(start_paused = true)]
    async fn runtime_shutdown_completes_within_deadline() {
        let completed = shutdown_with_deadline(
            async {
                tokio::time::sleep(std::time::Duration::from_secs(1)).await;
            },
            RUNTIME_SHUTDOWN_TIMEOUT,
        )
        .await;
        assert!(completed);
    }

    #[tokio::test(start_paused = true)]
    async fn runtime_shutdown_returns_when_deadline_expires() {
        let started = tokio::time::Instant::now();
        let completed = shutdown_with_deadline(
            std::future::pending::<()>(),
            RUNTIME_SHUTDOWN_TIMEOUT,
        )
        .await;
        assert!(!completed);
        assert_eq!(started.elapsed(), RUNTIME_SHUTDOWN_TIMEOUT);
    }

    #[tokio::test]
    async fn graceful_shutdown_does_not_deadlock_on_inflight_model_load_or_sse() {
        use futures_util::future::BoxFuture;
        use futures_util::stream::BoxStream;
        use magnitude_service_api::ModelInstanceController;
        use magnitude_service_contracts::InventoryError;
        use magnitude_service_contracts::models::{
            DrafterPruning, ExploreCatalog, ExploreResponse, LocalModelRemoval, LocalModels,
            LocalModelsConfiguration, LocalModelsResponse, ModelAssessmentDomainSnapshot,
            ModelAssessments, ModelAssessmentsInvalidation, ModelAssessmentsSnapshot,
            ModelDomainInvalidation, ModelDownload, ModelDownloadId, ModelDownloads,
            ModelDownloadsInvalidation, ModelDownloadsResponse, ModelId, ModelInstance,
            ModelInstanceId, ModelInstancesInvalidation, ModelInstancesSnapshot, ModelLoadPlan,
            StartModelDownloadRequest, StartModelDownloadResponse,
        };
        use magnitude_serving::{
            BoundInvocation, HostChat, LoadProgress, ModelLookup, ModelUnavailable, ServedModels,
            Serving, ServingError,
        };
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        struct DropNotify(Arc<tokio::sync::Notify>);
        impl Drop for DropNotify {
            fn drop(&mut self) {
                self.0.notify_one();
            }
        }

        struct BlockingController {
            started: Arc<tokio::sync::Notify>,
            dropped: Arc<tokio::sync::Notify>,
        }

        impl ModelInstanceController for BlockingController {
            fn preview_load(
                &self,
                _model_id: String,
            ) -> BoxFuture<'_, Result<ModelLoadPlan, InventoryError>> {
                Box::pin(std::future::pending())
            }

            fn ensure_resident(
                &self,
                _model_id: String,
            ) -> BoxFuture<'_, Result<ModelInstance, InventoryError>> {
                let started = Arc::clone(&self.started);
                let dropped = Arc::clone(&self.dropped);
                Box::pin(async move {
                    let _guard = DropNotify(dropped);
                    started.notify_one();
                    std::future::pending().await
                })
            }

            fn stop_instance(
                &self,
                _instance_id: ModelInstanceId,
            ) -> BoxFuture<'_, Result<(), InventoryError>> {
                Box::pin(async { Ok(()) })
            }

            fn instances(&self) -> BoxFuture<'_, Result<ModelInstancesSnapshot, InventoryError>> {
                Box::pin(async {
                    Ok(ModelInstancesSnapshot {
                        revision: 0,
                        instances: Vec::new(),
                    })
                })
            }

            fn watch_instances(&self) -> BoxStream<'static, ModelInstancesInvalidation> {
                Box::pin(futures_util::stream::pending())
            }
        }

        struct NoModels;
        impl ServedModels for NoModels {
            fn invoke(
                &self,
                model: Option<&str>,
                _progress: Option<LoadProgress>,
            ) -> BoxFuture<'_, Result<BoundInvocation, ServingError>> {
                let model = model.unwrap_or_default().to_owned();
                Box::pin(async move { Err(ServingError::Model(ModelUnavailable::NotFound(model))) })
            }

            fn host(
                &self,
                lookup: ModelLookup<'_>,
            ) -> BoxFuture<'_, Result<Arc<dyn HostChat>, ServingError>> {
                let model = match lookup {
                    ModelLookup::Inference(model) => model.unwrap_or_default().to_owned(),
                    ModelLookup::Exact(model) => model.to_owned(),
                };
                Box::pin(async move { Err(ServingError::Model(ModelUnavailable::NotFound(model))) })
            }
        }

        struct PendingEvents;
        impl ExploreCatalog for PendingEvents {
            fn explore(&self) -> BoxFuture<'_, Result<ExploreResponse, InventoryError>> {
                Box::pin(std::future::pending())
            }
        }
        impl LocalModels for PendingEvents {
            fn configuration(
                &self,
            ) -> BoxFuture<'_, Result<LocalModelsConfiguration, InventoryError>> {
                Box::pin(std::future::pending())
            }
            fn configure(
                &self,
                _configuration: LocalModelsConfiguration,
            ) -> BoxFuture<'_, Result<LocalModelsConfiguration, InventoryError>> {
                Box::pin(std::future::pending())
            }
            fn list_local(&self) -> BoxFuture<'_, Result<LocalModelsResponse, InventoryError>> {
                Box::pin(std::future::pending())
            }
            fn refresh_local(&self) -> BoxFuture<'_, Result<LocalModelsResponse, InventoryError>> {
                Box::pin(std::future::pending())
            }
            fn remove_local(
                &self,
                _model_id: &ModelId,
            ) -> BoxFuture<'_, Result<LocalModelRemoval, InventoryError>> {
                Box::pin(std::future::pending())
            }
            fn prune_drafters(&self) -> BoxFuture<'_, Result<DrafterPruning, InventoryError>> {
                Box::pin(std::future::pending())
            }
            fn watch_local(&self) -> BoxStream<'static, ModelDomainInvalidation> {
                Box::pin(futures_util::stream::pending())
            }
        }
        impl ModelDownloads for PendingEvents {
            fn start(
                &self,
                _request: StartModelDownloadRequest,
            ) -> BoxFuture<'_, Result<StartModelDownloadResponse, InventoryError>> {
                Box::pin(std::future::pending())
            }
            fn list(&self) -> BoxFuture<'_, Result<ModelDownloadsResponse, InventoryError>> {
                Box::pin(std::future::pending())
            }
            fn cancel(
                &self,
                _id: &ModelDownloadId,
            ) -> BoxFuture<'_, Result<ModelDownload, InventoryError>> {
                Box::pin(std::future::pending())
            }
            fn acknowledge_failure(
                &self,
                _id: &ModelDownloadId,
            ) -> BoxFuture<'_, Result<ModelDownload, InventoryError>> {
                Box::pin(std::future::pending())
            }
            fn watch(&self) -> BoxStream<'static, ModelDownloadsInvalidation> {
                Box::pin(futures_util::stream::pending())
            }
        }
        impl ModelAssessments for PendingEvents {
            fn snapshot(&self) -> BoxFuture<'_, Result<ModelAssessmentsSnapshot, InventoryError>> {
                Box::pin(async {
                    Ok(ModelAssessmentsSnapshot {
                        revision: 0,
                        environment_id:
                            magnitude_service_contracts::models::AssessmentEnvironmentId(
                                "test".to_owned(),
                            ),
                        models: ModelAssessmentDomainSnapshot::Pending { source_revision: 0 },
                        measurement:
                            magnitude_service_contracts::models::MeasurementState::Measured,
                    })
                })
            }
            fn watch(&self) -> BoxStream<'static, ModelAssessmentsInvalidation> {
                Box::pin(futures_util::stream::pending())
            }
        }

        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let (signal_tx, signal_rx) = tokio::sync::oneshot::channel::<()>();
        let started = Arc::new(tokio::sync::Notify::new());
        let dropped = Arc::new(tokio::sync::Notify::new());
        let events = Arc::new(PendingEvents);
        let state = AppState::new()
            .with_shutdown(shutdown_rx.clone())
            .with_model_controller(Arc::new(BlockingController {
                started: Arc::clone(&started),
                dropped: Arc::clone(&dropped),
            }))
            .with_model_domains(events.clone(), events.clone())
            .with_model_downloads(events.clone())
            .with_model_assessments(events);
        let serving = Serving::new(Arc::new(NoModels)).with_shutdown(shutdown_rx);
        let router = app(state, serving);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");

        let server = tokio::spawn(async move {
            axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    let _ = signal_rx.await;
                    shutdown_tx.send_replace(true);
                })
                .await
        });

        let started_wait = started.notified();
        let dropped_wait = dropped.notified();

        // Connection 1: in-flight POST /api/v1/instances blocked in ensure_resident.
        let mut load_stream = tokio::net::TcpStream::connect(addr)
            .await
            .expect("connect load client");
        let payload = r#"{"modelId":"hf:test/model/model-q4_k_m.gguf"}"#;
        let load_req = format!(
            "POST /api/v1/instances HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        load_stream
            .write_all(load_req.as_bytes())
            .await
            .expect("write load request");

        // Connection 2: long-lived SSE GET /api/v1/events.
        let mut sse_stream = tokio::net::TcpStream::connect(addr)
            .await
            .expect("connect sse client");
        let sse_req = format!("GET /api/v1/events HTTP/1.1\r\nHost: {addr}\r\n\r\n");
        sse_stream
            .write_all(sse_req.as_bytes())
            .await
            .expect("write sse request");

        // Wait until the SSE response headers arrive and ensure_resident is in flight.
        let mut sse_headers = vec![0_u8; 512];
        let n = tokio::time::timeout(
            std::time::Duration::from_millis(500),
            sse_stream.read(&mut sse_headers),
        )
        .await
        .expect("SSE headers must arrive")
        .expect("read SSE headers");
        assert!(
            String::from_utf8_lossy(&sse_headers[..n]).starts_with("HTTP/1.1 200 OK"),
            "unexpected SSE response: {}",
            String::from_utf8_lossy(&sse_headers[..n])
        );
        tokio::time::timeout(std::time::Duration::from_millis(500), started_wait)
            .await
            .expect("ensure_resident must start");

        // Trigger graceful shutdown just like SIGTERM in main().
        signal_tx.send(()).expect("trigger shutdown");

        // Both HTTP connections and axum::serve itself must complete promptly (<500ms).
        let mut load_resp = Vec::new();
        tokio::time::timeout(
            std::time::Duration::from_millis(500),
            load_stream.read_to_end(&mut load_resp),
        )
        .await
        .expect("POST /api/v1/instances must receive 503 promptly")
        .expect("read load response");
        let load_text = String::from_utf8_lossy(&load_resp);
        assert!(
            load_text.starts_with("HTTP/1.1 503 Service Unavailable"),
            "unexpected load response: {load_text}"
        );
        assert!(
            load_text.contains("server_shutting_down"),
            "expected server_shutting_down body: {load_text}"
        );

        let mut sse_rest = Vec::new();
        tokio::time::timeout(
            std::time::Duration::from_millis(500),
            sse_stream.read_to_end(&mut sse_rest),
        )
        .await
        .expect("SSE stream must reach EOF promptly on shutdown")
        .expect("read SSE tail");

        tokio::time::timeout(std::time::Duration::from_millis(500), dropped_wait)
            .await
            .expect("ensure_resident future must be dropped");

        tokio::time::timeout(std::time::Duration::from_millis(500), server)
            .await
            .expect("axum::serve graceful shutdown must finish promptly")
            .expect("server task must not panic")
            .expect("axum::serve must return Ok");
    }
}
