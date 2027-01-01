//! `magnitude-engine`: serve one explicit local model. The engine loads
//! in-process (the same worker and protocol a worker process runs), after
//! the model's Prepare in a worker process of this executable when the
//! kernel cache lacks tuning records (a load never searches), and the
//! engine's protocol library serves it, with the standalone routes the
//! benchmark adapters use: `/health`, `/v1/models` and `/v1/count`.
use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures_util::future::BoxFuture;
use magnitude_engine::chat::SessionLimits;
use magnitude_engine::composition::{EngineConfiguration, start_in_process};
use magnitude_engine::invocation::SingleEngine;
use magnitude_engine::options::{
    DraftPolicy, ExecutionManifest, ModelMethod, ModelPolicy, PackageOptions, ProjectorSelection,
    standard_service_limits,
};
use magnitude_engine::telemetry::{DEFAULT_TRACES_ENDPOINT, Telemetry, log_to_stderr};
use magnitude_engine::worker::transport::worker_process_transport;
use magnitude_engine::worker::{EngineClient, WorkerExit, serve_worker};
use magnitude_executor::platform::{DeviceRequest, ReleaseRate};
use magnitude_executor::{ExecutionPath, WeightBound, TuningSettings};
use magnitude_serving::engine::{EngineHost, EngineInvocation};
use magnitude_serving::{
    BoundInvocation, HostChat, LoadProgress, ModelInvocation, ModelLookup, ModelUnavailable,
    SamplingDefaults, ServedModels, Serving, ServingError,
};
use magnitude_state::KvCodec;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct Options {
    target_shards: Vec<PathBuf>,
    projector: ProjectorSelection,
    draft: Option<PathBuf>,
    host: String,
    port: u16,
    served_model: String,
    context_tokens: Option<usize>,
    output_capacity: usize,
    prefill_tokens: Option<usize>,
    method: ModelMethod,
    mtp_proposals: Option<u8>,
    draft_policy: Option<DraftPolicy>,
    kv_codec: Option<KvCodec>,
    numerical_profile: Option<magnitude_executor::NumericalProfile>,
    lookahead: bool,
    weight_bound: Option<WeightBound>,
    telemetry_endpoint: String,
    device: DeviceRequest,
    kernel_cache: Option<PathBuf>,
    tuning: TuningSettings,
    tuning_trace: Option<PathBuf>,
    mongrel_kv: magnitude_engine::mongrelkv::MongrelKvConfig,
}

const USAGE: &str = "magnitude-engine --model TARGET.gguf [--projector PROJECTOR.gguf | --no-projector] \
[--draft DRAFT.gguf] [--host ADDR] [--port N] [--served-model NAME] [--context-tokens N] \
[--output-capacity N] [--prefill-tokens N] [--method auto|plain|mtp|dflash|dspark|dflash2|lilicorr] [--mtp-proposals N] [--draft-budget JSON|adaptive] \
[--kv-codec dense|affine-k8v4] [--numerical-profile JSON_FILE] [--lookahead on|off] [--weight-cap BYTES | --device-room BYTES] [--telemetry URL] \
[--device auto|metal|cuda|vulkan|cpu|SELECTOR] [--cache-dir DIR] \
[--tuning-budget SECONDS] [--fresh-tuning] [--tuning-trace FILE] \
[--enable-mongrel-kv-dir DIR]... [--allow-mongrel-kv-inline] [--mongrel-kv-hmac-key KEY | --mongrel-kv-hmac-key-file PATH] \
[--mongrel-kv-base-fingerprint PATH] [--mongrel-kv-system-prompt-sha256 HEX] [--mongrel-kv-require-manifest] [--mongrel-kv-strict-disk-reverify]";

/// The load's one weight bound, `given`: `--weight-cap` and `--device-room`
/// bound the weights in ways of their own, so a load takes one of them.
fn bound(set: Option<WeightBound>, given: WeightBound) -> Result<Option<WeightBound>, String> {
    match set {
        None => Ok(Some(given)),
        Some(_) => Err("--weight-cap and --device-room are one bound each: give one, once".into()),
    }
}

/// `on` or `off`.
fn switch(flag: &str, value: &str) -> Result<bool, String> {
    match value {
        "on" => Ok(true),
        "off" => Ok(false),
        other => Err(format!("{flag} takes on or off, not {other}")),
    }
}

fn value(flag: &str, args: &mut impl Iterator<Item = String>) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn number<T: std::str::FromStr>(
    flag: &str,
    args: &mut impl Iterator<Item = String>,
) -> Result<T, String>
where
    T::Err: std::fmt::Display,
{
    value(flag, args)?
        .parse()
        .map_err(|error| format!("{flag}: {error}"))
}

fn parse() -> Result<Options, String> {
    let defaults = ModelPolicy::default();
    let mut target_shards = Vec::new();
    let mut projector = ProjectorSelection::Discover;
    let mut draft = None;
    let mut host = "127.0.0.1".to_owned();
    let mut port = 8080;
    let mut served_model = None;
    let mut context_tokens = None;
    let mut output_capacity = 256;
    let mut prefill_tokens = None;
    let mut method = ModelMethod::Auto;
    let mut mtp_proposals = None;
    let mut draft_policy = None;
    let mut kv_codec = defaults.kv_codec;
    let mut numerical_profile = defaults.numerical_profile;
    let mut lookahead = defaults.lookahead;
    let mut weight_bound = defaults.weight_bound;
    let mut telemetry_endpoint = DEFAULT_TRACES_ENDPOINT.to_owned();
    let mut device = DeviceRequest::Automatic;
    let mut kernel_cache = None;
    let mut tuning = TuningSettings::STANDARD;
    let mut tuning_trace = None;
    let mut mongrel_kv = magnitude_engine::mongrelkv::MongrelKvConfig::disabled();
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--model" => target_shards.push(PathBuf::from(value(&flag, &mut args)?)),
            "--projector" => {
                projector = ProjectorSelection::Explicit(PathBuf::from(value(&flag, &mut args)?))
            }
            "--no-projector" => projector = ProjectorSelection::Disabled,
            "--draft" => draft = Some(PathBuf::from(value(&flag, &mut args)?)),
            "--host" => host = value(&flag, &mut args)?,
            "--port" => port = number(&flag, &mut args)?,
            "--served-model" => served_model = Some(value(&flag, &mut args)?),
            "--context-tokens" => context_tokens = Some(number(&flag, &mut args)?),
            "--output-capacity" => output_capacity = number(&flag, &mut args)?,
            "--prefill-tokens" => prefill_tokens = Some(number(&flag, &mut args)?),
            "--method" => {
                let name = value(&flag, &mut args)?;
                method = ModelMethod::named(&name)
                    .ok_or_else(|| format!("unknown generation method: {name}"))?;
            }
            "--mtp-proposals" => mtp_proposals = Some(number(&flag, &mut args)?),
            "--draft-budget" => {
                let budget = value(&flag, &mut args)?;
                draft_policy = Some(if budget == "adaptive" {
                    DraftPolicy::Adaptive
                } else {
                    DraftPolicy::Fixed(
                        serde_json::from_str(&budget)
                            .map_err(|error| format!("--draft-budget: {error}"))?,
                    )
                });
            }
            "--kv-codec" => kv_codec = Some(value(&flag, &mut args)?.parse()?),
            "--numerical-profile" => {
                let path = value(&flag, &mut args)?;
                numerical_profile = Some(magnitude_executor::NumericalProfile::read(path.as_ref())?);
            }
            "--lookahead" => lookahead = switch(&flag, &value(&flag, &mut args)?)?,
            "--weight-cap" => weight_bound = bound(weight_bound, WeightBound::Cap(number(&flag, &mut args)?))?,
            "--device-room" => weight_bound = bound(weight_bound, WeightBound::Room(number(&flag, &mut args)?))?,
            "--telemetry" => telemetry_endpoint = value(&flag, &mut args)?,
            "--device" => {
                device = value(&flag, &mut args)?
                    .parse()
                    .map_err(|error| format!("--device: {error}"))?
            }
            "--cache-dir" => kernel_cache = Some(PathBuf::from(value(&flag, &mut args)?)),
            "--tuning-budget" => {
                let seconds: f64 = number(&flag, &mut args)?;
                tuning.budget = Duration::try_from_secs_f64(seconds)
                    .ok()
                    .filter(|budget| !budget.is_zero())
                    .ok_or("--tuning-budget takes a positive number of seconds")?;
            }
            "--fresh-tuning" => tuning.fresh = true,
            "--tuning-trace" => tuning_trace = Some(PathBuf::from(value(&flag, &mut args)?)),
            "--enable-mongrel-kv-dir" => {
                mongrel_kv
                    .allowed_page_dirs
                    .push(PathBuf::from(value(&flag, &mut args)?));
            }
            "--allow-mongrel-kv-inline" => mongrel_kv.allow_inline_pages = true,
            "--mongrel-kv-hmac-key" => {
                if mongrel_kv.security_policy.manifest_hmac_key.is_some() {
                    return Err(
                        "specify either --mongrel-kv-hmac-key or --mongrel-kv-hmac-key-file once, not both"
                            .into(),
                    );
                }
                let key = value(&flag, &mut args)?;
                if key.is_empty() {
                    return Err("--mongrel-kv-hmac-key must not be empty".into());
                }
                mongrel_kv.security_policy.manifest_hmac_key = Some(key.into_bytes());
            }
            "--mongrel-kv-hmac-key-file" => {
                if mongrel_kv.security_policy.manifest_hmac_key.is_some() {
                    return Err(
                        "specify either --mongrel-kv-hmac-key or --mongrel-kv-hmac-key-file once, not both"
                            .into(),
                    );
                }
                let path = PathBuf::from(value(&flag, &mut args)?);
                let key = magnitude_engine::mongrelkv::MongrelKvConfig::read_hmac_key_file(&path)
                    .map_err(|e| e.to_string())?;
                mongrel_kv.security_policy.manifest_hmac_key = Some(key);
            }
            "--mongrel-kv-base-fingerprint" => {
                let path = PathBuf::from(value(&flag, &mut args)?);
                mongrel_kv = mongrel_kv
                    .with_base_fingerprint_file(&path)
                    .map_err(|e| format!("--mongrel-kv-base-fingerprint: {e}"))?;
            }
            "--mongrel-kv-system-prompt-sha256" => {
                let digest = value(&flag, &mut args)?;
                mongrel_kv.security_policy.expected_system_prompt_sha256 = Some(digest);
                mongrel_kv.security_policy.require_system_prompt_sha256 = true;
            }
            "--mongrel-kv-require-manifest" => {
                mongrel_kv.security_policy.require_manifest = true;
                mongrel_kv.security_policy.require_checksum = true;
            }
            "--mongrel-kv-strict-disk-reverify" => {
                mongrel_kv.strict_disk_reverify = true;
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag: {other} (try --help)")),
        }
    }
    if target_shards.is_empty() {
        return Err("--model is required".into());
    }
    let served_model = match served_model {
        Some(name) => name,
        None => target_shards[0]
            .file_stem()
            .map(|name| name.to_string_lossy().into_owned())
            .ok_or("--served-model is required when the model path has no file name")?,
    };
    if context_tokens == Some(0) || output_capacity == 0 || prefill_tokens == Some(0) {
        return Err("context, output capacity, and prefill tokens must be positive".into());
    }
    if mongrel_kv.security_policy.manifest_hmac_key.is_none() {
        if let Ok(key) = std::env::var("MAGNITUDE_MONGREL_KV_HMAC_KEY") {
            if !key.is_empty() {
                mongrel_kv.security_policy.manifest_hmac_key = Some(key.into_bytes());
            }
        }
    }
    mongrel_kv
        .validate_startup_policy()
        .map_err(|e| e.to_string())?;
    Ok(Options {
        target_shards,
        projector,
        draft,
        host,
        port,
        served_model,
        context_tokens,
        output_capacity,
        prefill_tokens,
        method,
        mtp_proposals,
        draft_policy,
        kv_codec,
        numerical_profile,
        lookahead,
        weight_bound,
        telemetry_endpoint,
        device,
        kernel_cache,
        tuning,
        tuning_trace,
        mongrel_kv,
    })
}

/// The standalone engine's one served model.
struct Standalone {
    engine: SingleEngine,
    limits: SessionLimits,
}

impl ServedModels for Standalone {
    fn invoke(
        &self,
        model: Option<&str>,
        _progress: Option<LoadProgress>,
    ) -> BoxFuture<'_, Result<BoundInvocation, ServingError>> {
        let model = model.map(str::to_owned);
        Box::pin(async move {
            let invocation = self.engine.resolve_inference(model.as_deref()).map_err(|error| {
                match error {
                    magnitude_engine::invocation::InvocationError::UnknownModel { model } => {
                        ServingError::Model(ModelUnavailable::NotFound(format!(
                            "Model '{model}' is not served. Available model: '{}'.",
                            self.engine.name()
                        )))
                    }
                    other => ServingError::from(other),
                }
            })?;
            Ok(BoundInvocation {
                model: self.engine.name().to_owned(),
                invocation: Box::new(EngineInvocation::new(invocation, self.limits))
                    as Box<dyn ModelInvocation>,
                sampling_defaults: SamplingDefaults::default(),
            })
        })
    }

    fn host(
        &self,
        lookup: ModelLookup<'_>,
    ) -> BoxFuture<'_, Result<Arc<dyn HostChat>, ServingError>> {
        let result = match lookup {
            ModelLookup::Inference(model) => self.engine.resolve_inference(model),
            ModelLookup::Exact(model) => {
                // SingleEngine::resolve is synchronous.
                if model == self.engine.name() {
                    self.engine.resolve_inference(Some(model))
                } else {
                    Err(magnitude_engine::invocation::InvocationError::UnknownModel {
                        model: model.to_owned(),
                    })
                }
            }
        }
        .map(|invocation| Arc::new(EngineHost::new(invocation.host)) as Arc<dyn HostChat>)
        .map_err(|error| match error {
            magnitude_engine::invocation::InvocationError::UnknownModel { model } => {
                ServingError::Model(ModelUnavailable::NotFound(format!(
                    "Model '{model}' is not served. Available model: '{}'.",
                    self.engine.name()
                )))
            }
            other => ServingError::from(other),
        });
        Box::pin(std::future::ready(result))
    }
}

/// What `/health` and `/v1/models` report.
#[derive(Clone)]
struct Identity {
    model: String,
    context_tokens: u64,
    vocabulary: u64,
    /// What the load decodes with (`drafting`).
    drafting: serde_json::Value,
    engine: EngineClient,
}

/// What a load decodes with, as its resolved policy states it
/// (`ModelPolicy::resolve`): the method it serves (`plain` for a load that
/// drafts nothing, a drafter it could not admit included), the widest draft a
/// round may propose, and how rounds take their budget: `Adaptive` (each
/// round chooses), `{"Fixed": {"generated", "verified"}}`, or null for a
/// plain load or a fixed width alone (every round proposes `proposals`).
fn drafting(manifest: &ExecutionManifest) -> Result<serde_json::Value, String> {
    let model = &manifest.model;
    Ok(json!({
        "method": model.served_method(&manifest.definition)?.name(),
        "proposals": model.method.proposals(),
        "policy": model.draft_policy,
    }))
}

async fn health(State(identity): State<Identity>) -> Response {
    match identity.engine.check() {
        Ok(()) => Json(json!({
            "model": identity.model,
            "context_tokens": identity.context_tokens,
            "vocabulary": identity.vocabulary,
            "drafting": identity.drafting,
            "ready": true,
        }))
        .into_response(),
        Err(error) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": error.to_string(), "type": "server_error"}})),
        )
            .into_response(),
    }
}

async fn models(State(identity): State<Identity>) -> Json<serde_json::Value> {
    Json(json!({
        "object": "list",
        "data": [{"id": identity.model, "object": "model", "created": 0, "owned_by": "magnitude"}],
    }))
}

async fn memory(State(identity): State<Identity>) -> Response {
    match identity.engine.observe().await {
        Ok(observation) => Json(json!(observation)).into_response(),
        Err(error) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": error.to_string(), "type": "server_error"}})),
        )
            .into_response(),
    }
}

/// The argument this executable runs the engine's worker under: what it
/// starts itself as for a model's Prepare.
const WORKER_ARGUMENT: &str = "--worker";

fn main() {
    magnitude_executor::main("magnitude-main", start)
}

fn start() {
    if std::env::args().nth(1).as_deref() == Some(WORKER_ARGUMENT) {
        if let Err(error) = log_to_stderr() {
            eprintln!("magnitude-engine: {error}");
            std::process::exit(1);
        }
        let transport = match worker_process_transport() {
            Ok(transport) => transport,
            Err(error) => {
                eprintln!("magnitude-engine: failed to open worker transport: {error}");
                std::process::exit(1);
            }
        };
        let served = serve_worker(transport);
        let code = match &served.exit {
            WorkerExit::Prepared | WorkerExit::Shutdown => 0,
            exit => {
                eprintln!("magnitude-engine: worker ended: {exit:?}");
                1
            }
        };
        served.end_process(code);
    }
    if let Err(error) = run() {
        eprintln!("magnitude-engine: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let load_started = Instant::now();
    let options = parse()?;
    let _telemetry = Telemetry::open(&options.telemetry_endpoint);
    log_to_stderr()?;
    let mut service = standard_service_limits();
    if let Some(prefill_tokens) = options.prefill_tokens {
        service.prefill = magnitude_executor::PrefillAllowance::Explicit(prefill_tokens);
    }
    // The machine's figures live in the kernel cache, keyed by its host.
    let topology = match &options.kernel_cache {
        Some(_) => Some(seismic::Devices::discover(&[]).map_err(|error| error.to_string())?.topology()),
        None => None,
    };
    let release = ReleaseRate::of_machine(options.kernel_cache.as_deref().zip(topology.as_deref()));
    let mut resolved = EngineConfiguration {
        package: PackageOptions {
            target_shards: options.target_shards,
            projector: options.projector,
            draft: options.draft,
        },
        model: ModelPolicy {
            draft_policy: options.draft_policy,
            method: options.method,
            mtp_proposals: options.mtp_proposals,
            kv_codec: options.kv_codec,
            lookahead: options.lookahead,
            exported_logits_rows: 0,
            numerical_profile: options.numerical_profile,
            weight_bound: options.weight_bound,
            record_routes: false,
        },
        context_tokens: options.context_tokens,
        service,
        path: ExecutionPath::Native,
        device: options.device,
        kernel_cache: options.kernel_cache,
        release,
    }
    .resolve()
    .map_err(|error| error.to_string())?;
    resolved.manifest.tuning = options.tuning;
    resolved.manifest.tuning_trace = options.tuning_trace;
    eprintln!(
        "magnitude-engine: host resolution in {:.2} s",
        load_started.elapsed().as_secs_f64()
    );
    let geometry = &resolved.host.definition().decoder;
    let (context_tokens, vocabulary) = (geometry.context_limit, geometry.vocabulary);
    let drafting = drafting(&resolved.manifest)?;
    let worker_started = Instant::now();
    let mut reported = None;
    let mut worker = std::process::Command::new(
        std::env::current_exe().map_err(|error| format!("locating this executable: {error}"))?,
    );
    worker.arg(WORKER_ARGUMENT);
    let ready = start_in_process(resolved, worker, |progress| {
        // Each step once; its measured progress repeats per unit and weight.
        let step = std::mem::discriminant(&progress);
        if reported != Some(step) {
            reported = Some(step);
            eprintln!("magnitude-engine: load {progress:?}");
        }
    })
    .map_err(|error| error.to_string())?;
    eprintln!(
        "magnitude-engine: worker readiness in {:.2} s",
        worker_started.elapsed().as_secs_f64()
    );
    let backend = ready.ready_info().backend;
    let (host, engine, _) = ready.into_parts();
    let identity = Identity {
        model: options.served_model.clone(),
        context_tokens,
        vocabulary,
        drafting,
        engine: engine.clone(),
    };
    let serving = Serving::new(Arc::new(Standalone {
        engine: SingleEngine::new(options.served_model.clone(), host, engine),
        limits: SessionLimits {
            output_capacity: options.output_capacity,
            max_output_bytes: 8 << 20,
        },
    }))
    .with_mongrel_kv(options.mongrel_kv);
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/memory", get(memory))
        .with_state(identity)
        .merge(
            Router::new()
                .route(
                    "/v1/count",
                    post(magnitude_serving::chat::count_chat_tokens),
                )
                .with_state(serving.clone()),
        )
        .merge(magnitude_serving::router(serving));
    let runtime = seismic_threads_tokio::runtime().map_err(|error| error.to_string())?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind((options.host.as_str(), options.port))
            .await
            .map_err(|error| format!("binding {}:{}: {error}", options.host, options.port))?;
        let address = listener
            .local_addr()
            .map_err(|error| format!("reading bound listener address: {error}"))?;
        eprintln!(
            "magnitude-engine: model={} path=native backend={} context={} vocabulary={}",
            options.served_model,
            backend.as_str(),
            context_tokens,
            vocabulary,
        );
        eprintln!("magnitude-engine: serving http://{address}/v1/chat/completions");
        eprintln!(
            "magnitude-engine: load to serving in {:.2} s",
            load_started.elapsed().as_secs_f64()
        );
        axum::serve(listener, app)
            .await
            .map_err(|error| error.to_string())
    })
}
