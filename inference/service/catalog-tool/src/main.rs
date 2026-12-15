mod audit;
mod fixture_header;
mod gguf_source;
mod slice;

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::Context;
use clap::{Parser, Subcommand};
use gguf_source::{Gguf, GgufSource};
use magnitude_artifacts::catalog_headers::{self, HeaderIndex};
use magnitude_artifacts::gguf::{Array, Scalar, Value as GgufValue, inspect_header};
use serde_json::Map;
use magnitude_service_contracts::ModelDownloadEvent;
use magnitude_service_contracts::models::{ModelId, SpeculativeMethod};
use magnitude_service_models::{
    AcquiredCatalogModel, AcquiredFile, CatalogLockAdvance, InventoryConfig, ManagedModelStore,
    ResolvingRecommendableCatalog, WeightSample, advance_model_catalog_lock, catalog_lock_digest,
    load_release_catalog,
};
use serde_json::{Value, json};

#[derive(Debug, Parser)]
#[command(
    name = env!("CARGO_BIN_NAME"),
    about = "Build Magnitude's release model catalog and produce and inspect its model files"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Advance the curated model source lock to current upstream commits.
    ///
    /// Without `--model`, every catalog model advances. With it, only the named
    /// models advance and every other entry keeps its locked revisions.
    UpdateLock {
        #[arg(long)]
        output: PathBuf,
        #[arg(long = "model")]
        models: Vec<String>,
        #[command(flatten)]
        store: StoreArgs,
    },
    /// Recompute every scored model's intelligence from its ECI and Epoch AI's benchmark
    /// difficulties (`https://epoch.ai/data/edi_scores.csv`), print it beside the catalog's, and fail
    /// when any differs.
    Intelligence {
        #[arg(long)]
        benchmark_difficulties: PathBuf,
    },
    /// Build the assessment header bundle from the pinned catalog revisions.
    BuildBundle {
        #[arg(long)]
        output: PathBuf,
        #[command(flatten)]
        store: StoreArgs,
    },
    /// Export every catalog component's exact header at its locked revision, and each pinned
    /// artifact's outside the catalog, for header-only tests: builds the header bundle under
    /// `output` (only when it is not current for the lock), then writes the headers to
    /// `output/headers/` with their index (`magnitude_artifacts::catalog_headers`) unless that
    /// export is of the current lock and artifacts.
    Headers {
        #[arg(long)]
        output: PathBuf,
        #[command(flatten)]
        store: StoreArgs,
    },
    /// Download (only what is missing) and verify one catalog model's target, drafter and
    /// projector at their locked revisions, then print their paths as JSON.
    Acquire {
        /// Catalog model ID, `<model id>:<variant id>` (for example `qwen3.5-4b:gguf:q4`).
        #[arg(long)]
        model: String,
        #[command(flatten)]
        store: StoreArgs,
    },
    /// Fetch one GGUF header for the assessment fixtures by range requests only, trim it (keep
    /// every metadata key, the vocabulary's length and token kinds and the tensor directory;
    /// empty `tokenizer.ggml.merges` and blank the text and score of every normal token no
    /// special-token key names) and gzip it to `<output-dir>/<file name>.gz`.
    FixtureHeader {
        #[arg(long)]
        repository: String,
        /// An immutable commit.
        #[arg(long)]
        revision: String,
        /// The file's path in the repository.
        #[arg(long)]
        path: PathBuf,
        /// The fixture headers' directory, `engine/fixtures/assessment/headers` of the tree.
        #[arg(long)]
        output_dir: PathBuf,
        #[command(flatten)]
        store: StoreArgs,
    },
    /// Write one GGUF's weight sample for the weight-lineage tests to `<output-dir>/<name>.json`,
    /// as `WeightSample` serializes it, reading the header and then only the sampled values.
    WeightSample {
        #[arg(long)]
        name: String,
        /// The weight samples' directory, `engine/fixtures/assessment/weight-samples` of the tree.
        #[arg(long)]
        output_dir: PathBuf,
        #[command(subcommand)]
        source: SampleSource,
    },
    /// Print a GGUF's metadata and tensor directory as JSON: arrays longer than 64 as their
    /// length and first 8 values, each tensor as its shape (innermost first) and type. A split
    /// GGUF is named by its first shard and printed whole.
    Header {
        #[command(subcommand)]
        source: GgufSource,
    },
    /// Write a truncated real-weight GGUF: the global tensors, a selection of main layers
    /// renumbered from 0 and the MTP layers after them, reading only the kept tensors' bytes.
    ///
    /// The default selection is the shortest prefix of the main layers holding every layer
    /// variant (a layer's tensor names and shapes and its per-layer metadata entries) and at
    /// least `--minimum` layers. A provenance record `<output>.json` lists the source files,
    /// kept layers, renaming and output sha256.
    Slice {
        #[arg(long, required_unless_present = "list")]
        output: Option<PathBuf>,
        /// Comma-separated ascending main-layer indices.
        #[arg(long, value_delimiter = ',')]
        layers: Option<Vec<usize>>,
        /// Minimum main layers in the default prefix.
        #[arg(long, default_value_t = 4)]
        minimum: usize,
        /// Drop the trailing MTP layers.
        #[arg(long)]
        no_mtp: bool,
        /// Print the variants and the default selection only.
        #[arg(long)]
        list: bool,
        /// Concurrent tensor range reads.
        #[arg(long, default_value_t = NonZeroUsize::new(8).unwrap())]
        parallel: NonZeroUsize,
        #[command(subcommand)]
        source: GgufSource,
    },
    /// Write the provenance record `<OUTPUT>.json` of a local slice another tool wrote (a
    /// converter's slice of a checkpoint's main layers), in `slice`'s format.
    SliceRecord {
        /// The source files as provenance names them (`REPO@REVISION/PATH`), in order.
        #[arg(long = "source", required = true)]
        source: Vec<String>,
        /// The source main layers the slice keeps, ascending, comma-separated.
        #[arg(long, value_delimiter = ',', required = true)]
        layers: Vec<usize>,
        output: PathBuf,
    },
    /// Audit the tensor types of the locked catalog: tally each catalog component file's tensor
    /// encodings from the header export (see `headers`) under `--headers`, written first unless
    /// it is current, into `--output`. Fails when a file declares a tensor type the parser
    /// doesn't know.
    Audit {
        #[arg(long)]
        headers: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[command(flatten)]
        store: StoreArgs,
    },
}

/// The managed model store a command reads the Hub through and downloads into.
#[derive(Debug, clap::Args)]
struct StoreArgs {
    #[arg(long)]
    model_store: PathBuf,
    /// Derived-cache root for repository metadata and GGUF headers.
    #[arg(long)]
    cache_root: Option<PathBuf>,
    /// Hugging Face caches whose files the store copies (cloned where the volume can) instead of
    /// downloading them.
    #[arg(long = "hf-cache")]
    hf_caches: Vec<PathBuf>,
}

impl StoreArgs {
    /// The absolute model store and cache roots; the cache root defaults to the derived cache's.
    fn roots(&self) -> anyhow::Result<(PathBuf, PathBuf)> {
        let cache_root = match &self.cache_root {
            Some(cache_root) => cache_root.clone(),
            None => InventoryConfig::default_cache_root()?,
        };
        Ok((
            std::path::absolute(&self.model_store)?,
            std::path::absolute(cache_root)?,
        ))
    }

    /// The store, presenting a resolved Hugging Face Hub token when configured via environment or
    /// cached login token file (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_TOKEN_PATH`,
    /// `$HF_HOME/token`, `$XDG_CACHE_HOME/huggingface/token`, or `~/.cache/huggingface/token`).
    async fn open(&self) -> anyhow::Result<Arc<ManagedModelStore>> {
        let (model_store, cache_root) = self.roots()?;
        let models = open_catalog_models(model_store, cache_root, self.hf_caches.clone()).await?;
        if let Some(token) = resolve_hub_token() {
            models.configure_hub_credential(Some(token))?;
        }
        Ok(models)
    }
}

fn resolve_hub_token() -> Option<String> {
    resolve_hub_token_with(|key| std::env::var_os(key))
}

fn resolve_hub_token_with(
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Option<String> {
    if env("HF_HUB_DISABLE_IMPLICIT_TOKEN").is_some_and(|value| !value.is_empty()) {
        return None;
    }
    for key in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Some(value) = env(key)
            && let Ok(text) = value.into_string()
        {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    if let Some(path) = env("HF_TOKEN_PATH").filter(|value| !value.is_empty())
        && let Some(token) = read_token_file(Path::new(&path))
    {
        return Some(token);
    }
    let hf_home = env("HF_HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env("XDG_CACHE_HOME")
                .filter(|value| !value.is_empty())
                .map(|xdg| PathBuf::from(xdg).join("huggingface"))
        })
        .or_else(|| {
            env("HOME")
                .or_else(|| env("USERPROFILE"))
                .filter(|value| !value.is_empty())
                .map(|home| PathBuf::from(home).join(".cache").join("huggingface"))
        })?;
    read_token_file(&hf_home.join("token"))
}

fn read_token_file(path: &Path) -> Option<String> {
    let contents = std::fs::read_to_string(path).ok()?;
    let trimmed = contents.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

/// Where a weight sample is read from.
#[derive(Debug, Subcommand)]
enum SampleSource {
    #[command(flatten)]
    Gguf(GgufSource),
    /// A model layer blob of the Ollama registry's library model, read by range requests.
    Ollama {
        /// The library model (`registry.ollama.ai/library/<model>`).
        #[arg(long)]
        model: String,
        /// The blob's digest, `sha256:<hex>`.
        #[arg(long)]
        digest: String,
        #[command(flatten)]
        store: StoreArgs,
    },
}

async fn fixture_header(
    repository: String,
    revision: String,
    path: PathBuf,
    output_dir: PathBuf,
    store: StoreArgs,
) -> anyhow::Result<()> {
    let store = store.open().await?;
    let snapshot = gguf_source::pinned_snapshot(&store, &repository, &revision).await?;
    let header = fixture_header::trim(&gguf_source::hub_header(&store, &snapshot, &path).await?)?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .context("the path names no file")?;
    let output = output_dir.join(format!("{name}.gz"));
    fixture_header::write_gzip(&output, name, &header)?;
    println!("{}: {} header bytes", output.display(), header.len());
    Ok(())
}

async fn weight_sample(
    source: SampleSource,
    name: String,
    output_dir: PathBuf,
) -> anyhow::Result<()> {
    let sample = match &source {
        SampleSource::Gguf(GgufSource::Local { path }) => {
            let directory = magnitude_service_models::gguf::known_tensors(inspect_header(path))
                .with_context(|| format!("failed to read {}", path.display()))?;
            WeightSample::read_file(&directory, path)?
        }
        SampleSource::Gguf(GgufSource::Hub {
            repository,
            revision,
            path,
            store,
        }) => {
            let store = store.open().await?;
            let snapshot = gguf_source::pinned_snapshot(&store, repository, revision).await?;
            store.hub_weight_sample(&snapshot, path).await?
        }
        SampleSource::Ollama {
            model,
            digest,
            store,
        } => {
            store
                .open()
                .await?
                .ollama_registry_weight_sample(model, digest)
                .await?
        }
    }
    .context("too few sampled tensors carry values")?;
    let output = output_dir.join(format!("{name}.json"));
    std::fs::write(&output, [sample.encode(), b"\n".to_vec()].concat())?;
    println!("{}: {} tensors", output.display(), sample.tensors().count());
    Ok(())
}

/// A GGUF's metadata, long arrays as their length and first values, and its tensor directory.
fn describe(gguf: &Gguf) -> anyhow::Result<Value> {
    let scalar = |scalar: Scalar| match scalar {
        Scalar::String(value) => json!(value),
        Scalar::Bool(value) => json!(value),
        Scalar::Unsigned(value) => json!(value),
        Scalar::Signed(value) => json!(value),
        Scalar::Float(value) => json!(value),
    };
    let elements = |array: &Array, count: usize| -> anyhow::Result<Value> {
        Ok(Value::Array(
            array
                .elements()?
                .iter()
                .take(count)
                .map(|element| scalar(element.to_scalar()))
                .collect(),
        ))
    };
    let metadata = gguf
        .first()
        .metadata
        .iter()
        .map(|entry| -> anyhow::Result<(String, Value)> {
            let value = match &entry.value {
                GgufValue::Scalar(value) => scalar(value.clone()),
                GgufValue::Array(array) if array.len() > 64 => {
                    json!({ "length": array.len(), "head": elements(array, 8)? })
                }
                GgufValue::Array(array) => elements(array, array.len())?,
            };
            Ok((entry.name.clone(), value))
        })
        .collect::<anyhow::Result<Map<_, _>>>()?;
    let tensors = gguf
        .tensors()
        .map(|tensor| {
            let shape = tensor.shape.iter().rev().collect::<Vec<_>>();
            (
                tensor.name.clone(),
                json!([shape, tensor.encoding.ggml_name()]),
            )
        })
        .collect::<Map<_, _>>();
    Ok(json!({ "metadata": metadata, "tensors": tensors }))
}

async fn update_lock(
    output: PathBuf,
    advance: CatalogLockAdvance,
    store: &StoreArgs,
) -> anyhow::Result<()> {
    let models = store.open().await?;
    eprintln!("Resolving current catalog revisions...");
    let lock = advance_model_catalog_lock(Arc::clone(&models), advance).await?;
    eprintln!("Validating candidate catalog lock...");
    let generated = ResolvingRecommendableCatalog::new(models)
        .resolve_release_catalog_with_lock(lock.clone(), report_progress)
        .await
        .context("failed to validate candidate model catalog lock")?;
    ensure_catalog_resolved(&generated)?;
    let encoded = serde_json::to_vec_pretty(&lock)?;
    publish(&output, [encoded.as_slice(), b"\n"].concat()).await?;
    println!("updated {}", output.display());
    Ok(())
}

async fn open_catalog_models(
    model_store: PathBuf,
    cache_root: PathBuf,
    hf_caches: Vec<PathBuf>,
) -> anyhow::Result<Arc<ManagedModelStore>> {
    let mut config = InventoryConfig::with_roots(model_store, cache_root)
        .context("invalid catalog-build inventory configuration")?;
    config.add_hugging_face_caches(hf_caches);
    // A catalog build reads every header back once it has read them all, so none may be evicted to
    // make room while it runs: on a slow machine the build outlasts the eviction grace.
    config.header_cache_capacity = u64::MAX;
    let root = config.root.clone();
    let space = Arc::new(move |_| seismic_io::volume_space(&root).map(|space| space.available));
    Ok(Arc::new(ManagedModelStore::open(config, space).await?))
}

fn ensure_catalog_resolved(
    generated: &magnitude_service_models::GeneratedReleaseCatalog,
) -> anyhow::Result<()> {
    for diagnostic in &generated.catalog.diagnostics {
        eprintln!(
            "Catalog resolution failed for {} variant {}: {}",
            diagnostic.model_id, diagnostic.variant_id, diagnostic.failure.message
        );
    }
    anyhow::ensure!(
        generated.catalog.diagnostics.is_empty(),
        "catalog resolution failed for {} entries",
        generated.catalog.diagnostics.len()
    );
    Ok(())
}

async fn build_bundle(output: PathBuf, store: &StoreArgs) -> anyhow::Result<()> {
    if output.is_file()
        && load_release_catalog(&output)
            .and_then(|catalog| catalog.verify_all_headers())
            .is_ok()
    {
        eprintln!("Model catalog bundle is already current.");
        return Ok(());
    }
    let models = store.open().await?;
    eprintln!("Resolving pinned catalog models...");
    let generated = ResolvingRecommendableCatalog::new(models)
        .resolve_release_catalog(report_progress)
        .await
        .context("failed to resolve curated model catalog")?;
    ensure_catalog_resolved(&generated)?;
    eprintln!("Encoding planner input bundle...");
    let bytes = generated.encode_planner_bundle(|completed, total| {
        report_progress("Encoded planner inputs", completed, total);
    })?;
    publish(&output, bytes).await?;
    eprintln!("Validating published planner input bundle...");
    let published = load_release_catalog(&output)
        .context("built planner inputs do not satisfy the runtime contract")?;
    published
        .verify_all_headers()
        .context("built planner inputs contain a corrupt header chunk")?;
    anyhow::ensure!(
        serde_json::to_vec(published.catalog())? == serde_json::to_vec(&generated.catalog)?,
        "built planner inputs changed the resolved catalog"
    );
    println!("generated {}", output.display());
    Ok(())
}

/// Writes the header export under `output` unless it is current, and returns its directory.
async fn headers(output: PathBuf, store: &StoreArgs) -> anyhow::Result<PathBuf> {
    let output = normalize_output_path(&output)?;
    let bundle = output.join("model-planner-inputs.bundle");
    build_bundle(bundle.clone(), store).await?;
    let exported = output.join("headers");
    let artifacts = catalog_headers::artifacts();
    // An export of another lock or other artifacts, or none, is replaced.
    let current = std::fs::read(exported.join(catalog_headers::INDEX))
        .ok()
        .and_then(|index| serde_json::from_slice::<HeaderIndex>(&index).ok())
        .is_some_and(|index| index.lock == catalog_lock_digest() && index.artifacts == artifacts);
    if current {
        eprintln!("Catalog headers are already current.");
    } else {
        // Staged under a name of its own and published whole (`seismic_io::Store::stage`): a run
        // exporting at once with this one, or reading the export, never finds it part written.
        let staging = seismic_io::Store::open(output.clone(), seismic_io::Privacy::Shared)?.stage(Path::new("headers"))?;
        let components = load_release_catalog(&bundle)?.export_headers(staging.path())?;
        let models = store.open().await?;
        for artifact in &artifacts {
            models.export_artifact_header(artifact, staging.path()).await?;
        }
        let index = HeaderIndex {
            lock: catalog_lock_digest(),
            components,
            artifacts,
        };
        let encoded = serde_json::to_vec_pretty(&index)?;
        tokio::fs::write(staging.path().join(catalog_headers::INDEX), encoded).await?;
        staging.publish()?;
    }
    Ok(exported)
}

async fn acquire(model: String, store: &StoreArgs) -> anyhow::Result<()> {
    let models = store.open().await?;
    let resolved = ResolvingRecommendableCatalog::new(Arc::clone(&models))
        .resolve_catalog_model(&model)
        .await
        .with_context(|| format!("failed to resolve catalog model {model}"))?;
    let last_report = Mutex::new(None::<Instant>);
    let acquired = models
        .acquire_catalog_model(&resolved, |event| report_download(event, &last_report))
        .await
        .with_context(|| format!("failed to acquire catalog model {model}"))?;
    println!("{}", serde_json::to_string_pretty(&acquisition_json(&model, &acquired))?);
    Ok(())
}

fn report_download(event: &ModelDownloadEvent, last_report: &Mutex<Option<Instant>>) {
    match event {
        ModelDownloadEvent::Resolving {
            repository,
            revision,
            ..
        } => eprintln!("Acquiring {repository}@{revision}"),
        ModelDownloadEvent::Progress {
            stage,
            completed_bytes,
            total_bytes,
            file,
            ..
        } => {
            let mut last = last_report.lock().expect("download report lock");
            if last.is_some_and(|last| last.elapsed() < Duration::from_secs(5)) {
                return;
            }
            *last = Some(Instant::now());
            eprintln!(
                "{stage:?} {}: {completed_bytes}/{total_bytes} bytes",
                file.path.display()
            );
        }
        ModelDownloadEvent::Ready { .. } => eprintln!("Verified and published"),
        ModelDownloadEvent::CheckingSpace { .. }
        | ModelDownloadEvent::Cancelled { .. }
        | ModelDownloadEvent::Failed { .. } => {}
    }
}

/// The evaluation contract's catalog-acquisition object.
fn acquisition_json(model: &str, acquired: &AcquiredCatalogModel) -> Value {
    let file = |file: &AcquiredFile| json!({ "path": file.path, "sha256": file.sha256 });
    let target_files: Vec<&Path> = if acquired.target_files.is_empty() {
        vec![acquired.target.path.as_path()]
    } else {
        acquired
            .target_files
            .iter()
            .map(|file| file.path.as_path())
            .collect()
    };
    json!({
        "model": model,
        "target": acquired.target.path,
        "target_files": target_files,
        "target_sha256": acquired.target.sha256,
        "drafter": acquired.drafter.as_ref().map(|drafter| json!({
            "method": speculative_method_name(&drafter.method),
            "path": drafter.file.path,
            "sha256": drafter.file.sha256,
        })),
        "projector": acquired.projector.as_ref().map(file),
    })
}

/// The catalog's own spelling of a speculative-decoding method.
fn speculative_method_name(method: &SpeculativeMethod) -> &'static str {
    match method {
        SpeculativeMethod::Mtp => "mtp",
        SpeculativeMethod::DFlash => "dflash",
        SpeculativeMethod::DFlash2 => "dflash2",
        SpeculativeMethod::DSpark => "dspark",
        SpeculativeMethod::LiLiCorr => "lilicorr",
    }
}

fn report_progress(stage: &str, completed: usize, total: usize) {
    if completed == 1 || completed.is_multiple_of(5) || completed == total {
        eprintln!("{stage}: {completed}/{total}");
    }
}

/// Resolves `path` against the working directory without touching the filesystem, so a bare
/// relative filename like `slice.gguf` always has a non-empty `parent()`.
pub(crate) fn normalize_output_path(path: &Path) -> anyhow::Result<PathBuf> {
    std::path::absolute(path)
        .with_context(|| format!("failed to resolve output path {}", path.display()))
}

/// Resolves `output` to an absolute file path and ensures its parent directory exists.
pub(crate) fn prepare_output_file(output: &Path) -> anyhow::Result<PathBuf> {
    let output = normalize_output_path(output)?;
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    Ok(output)
}

/// Write `bytes` at `output` whole, through the store of its directory ([`seismic_io::Store`]): a
/// reader, or another run writing it at once, finds it as it was or as one run wrote it, never
/// part written.
async fn publish(output: &Path, bytes: Vec<u8>) -> anyhow::Result<()> {
    let output = normalize_output_path(output)?;
    let parent = output
        .parent()
        .context("catalog output must have a parent directory")?
        .to_owned();
    let name = output
        .file_name()
        .context("catalog output must name a file")?
        .to_owned();
    tokio::task::spawn_blocking(move || -> Result<(), seismic_io::StoreError> {
        let store = seismic_io::Store::open(parent, seismic_io::Privacy::Shared)?;
        store.shared()?.publish(Path::new(&name), seismic_io::Durability::Volatile, |file| {
            std::io::Write::write_all(file, &bytes)
        })
    })
    .await??;
    Ok(())
}

fn main() -> anyhow::Result<()> {
    seismic_threads::main("magnitude-catalog", || {
        let command = Cli::parse().command;
        seismic_threads_tokio::runtime()
            .context("failed to start the catalog tool runtime")?
            .block_on(run(command))
    })
}

fn intelligence(benchmark_difficulties: &Path) -> anyhow::Result<()> {
    let csv = std::fs::read_to_string(benchmark_difficulties)
        .with_context(|| format!("failed to read {}", benchmark_difficulties.display()))?;
    let checks = magnitude_service_models::catalog_intelligence_check(&csv)?;
    let mut differing = 0;
    for check in &checks {
        let mark = if check.declared == check.computed { "" } else { "  differs" };
        if !mark.is_empty() {
            differing += 1;
        }
        println!(
            "{:34} ECI {:7.2}  declared {:3}%  computed {:3}%{mark}",
            check.model, check.eci, check.declared, check.computed
        );
    }
    anyhow::ensure!(differing == 0, "{differing} declared intelligence values differ from their ECI");
    Ok(())
}

/// The command's work, boxed: the futures of every command together would
/// otherwise fill the one frame that polls them.
async fn run(command: Command) -> anyhow::Result<()> {
    let work: futures_util::future::LocalBoxFuture<'static, anyhow::Result<()>> = match command {
        Command::UpdateLock {
            output,
            models,
            store,
        } => Box::pin(async move {
            let advance = if models.is_empty() {
                CatalogLockAdvance::All
            } else {
                CatalogLockAdvance::Models(models.into_iter().collect())
            };
            update_lock(output, advance, &store).await
        }),
        Command::Intelligence {
            benchmark_difficulties,
        } => Box::pin(async move { intelligence(&benchmark_difficulties) }),
        Command::BuildBundle { output, store } => {
            Box::pin(async move { build_bundle(output, &store).await })
        }
        Command::Headers { output, store } => Box::pin(async move {
            let exported = headers(output, &store).await?;
            println!("{}", exported.display());
            Ok(())
        }),
        Command::Acquire { model, store } => Box::pin(async move { acquire(model, &store).await }),
        Command::FixtureHeader {
            repository,
            revision,
            path,
            output_dir,
            store,
        } => Box::pin(fixture_header(
            repository, revision, path, output_dir, store,
        )),
        Command::WeightSample {
            source,
            name,
            output_dir,
        } => Box::pin(weight_sample(source, name, output_dir)),
        Command::Header { source } => Box::pin(async move {
            let gguf = Gguf::open(&source).await?;
            println!("{}", serde_json::to_string_pretty(&describe(&gguf)?)?);
            Ok(())
        }),
        Command::Slice {
            output,
            layers,
            minimum,
            no_mtp,
            list,
            parallel,
            source,
        } => Box::pin(slice::run(slice::Options {
            source,
            output,
            layers,
            minimum,
            no_mtp,
            list,
            parallel,
        })),
        Command::SliceRecord {
            source,
            layers,
            output,
        } => Box::pin(slice::record_existing(slice::RecordOptions {
            output,
            source,
            layers,
        })),
        Command::Audit {
            headers: output,
            output: report,
            store,
        } => Box::pin(async move {
            let exported = headers(output, &store).await?;
            audit::run(&exported, &report)
        }),
    };
    work.await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, sha256: &str) -> AcquiredFile {
        AcquiredFile {
            path: PathBuf::from(path),
            sha256: sha256.to_owned(),
        }
    }

    #[test]
    fn acquisition_json_matches_the_contract() {
        let model = "qwen3.5-4b:gguf:q4";
        let acquired = AcquiredCatalogModel {
            target: file("/store/target.gguf", "aa"),
            target_files: vec![file("/store/target.gguf", "aa")],
            drafter: Some(magnitude_service_models::AcquiredDrafter {
                method: SpeculativeMethod::DFlash,
                file: file("/store/draft.gguf", "bb"),
            }),
            projector: Some(file("/store/mmproj.gguf", "cc")),
        };
        assert_eq!(
            acquisition_json(model, &acquired),
            json!({
                "model": "qwen3.5-4b:gguf:q4",
                "target": "/store/target.gguf",
                "target_files": ["/store/target.gguf"],
                "target_sha256": "aa",
                "drafter": { "method": "dflash", "path": "/store/draft.gguf", "sha256": "bb" },
                "projector": { "path": "/store/mmproj.gguf", "sha256": "cc" },
            })
        );
    }

    #[test]
    fn acquisition_json_preserves_all_sharded_and_engram_target_files() {
        let model = "deepseek-v4.1-flash:gguf:iq2-xxs";
        let shard1 = file("/store/DeepSeek-V4.1-Flash-00001-of-00006.gguf", "aa");
        let shard2 = file("/store/DeepSeek-V4.1-Flash-00002-of-00006.gguf", "bb");
        let engram = file("/store/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf", "cc");
        let acquired = AcquiredCatalogModel {
            target: shard1.clone(),
            target_files: vec![shard1, shard2, engram],
            drafter: None,
            projector: None,
        };
        let value = acquisition_json(model, &acquired);
        assert_eq!(value["target"], "/store/DeepSeek-V4.1-Flash-00001-of-00006.gguf");
        assert_eq!(
            value["target_files"],
            json!([
                "/store/DeepSeek-V4.1-Flash-00001-of-00006.gguf",
                "/store/DeepSeek-V4.1-Flash-00002-of-00006.gguf",
                "/store/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf",
            ])
        );
    }

    #[test]
    fn absent_drafter_and_projector_are_null() {
        let model = "bonsai-8b-q1:gguf:q1";
        let acquired = AcquiredCatalogModel {
            target: file("/store/target.gguf", "aa"),
            target_files: vec![file("/store/target.gguf", "aa")],
            drafter: None,
            projector: None,
        };
        let value = acquisition_json(model, &acquired);
        assert_eq!(value["drafter"], Value::Null);
        assert_eq!(value["projector"], Value::Null);
    }

    #[test]
    fn model_argument_accepts_legacy_and_hf_ids() {
        assert!(Cli::try_parse_from(["catalog", "acquire", "--model", "qwen3.5-4b:gguf:q4", "--model-store", "/m"]).is_ok());
        assert!(Cli::try_parse_from(["catalog", "acquire", "--model", "hf:unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf", "--model-store", "/m"]).is_ok());
    }

    /// A local source needs no model store; a remote one requires it.
    #[test]
    fn only_remote_sources_take_a_model_store() {
        let parses = |arguments: &[&str]| {
            Cli::try_parse_from([&["catalog"], arguments].concat()).is_ok()
        };
        let hub = ["hub", "--repository", "o/r", "--revision", "c", "--path", "m.gguf"];
        assert!(parses(&["header", "local", "m.gguf"]));
        assert!(!parses(&["header", "local", "m.gguf", "--model-store", "/m"]));
        assert!(!parses(&[&["header"], &hub[..]].concat()));
        assert!(parses(&[&["header"], &hub[..], &["--model-store", "/m"]].concat()));
        assert!(parses(&["slice", "--output", "s.gguf", "local", "m.gguf"]));
        assert!(parses(&["slice-record", "--source", "r@c/a", "--source", "r@c/b", "--layers", "0,3", "s.gguf"]));
        assert!(!parses(&["slice-record", "--layers", "0,3", "s.gguf"]));
        assert!(parses(&["weight-sample", "--name", "n", "--output-dir", "/w", "local", "m.gguf"]));
        assert!(!parses(&["weight-sample", "--name", "n", "--output-dir", "/w", "ollama", "--model", "q", "--digest", "sha256:0"]));
    }

    #[test]
    fn slice_parallel_rejects_zero() {
        assert!(
            Cli::try_parse_from([
                "catalog",
                "slice",
                "--parallel",
                "0",
                "--output",
                "s.gguf",
                "local",
                "m.gguf",
            ])
            .is_err()
        );
        let parsed = Cli::try_parse_from([
            "catalog",
            "slice",
            "--parallel",
            "4",
            "--output",
            "s.gguf",
            "local",
            "m.gguf",
        ])
        .expect("non-zero parallel parses");
        let Command::Slice { parallel, .. } = parsed.command else {
            panic!("expected slice command");
        };
        assert_eq!(parallel.get(), 4);
    }

    #[test]
    fn normalize_output_path_gives_bare_filename_a_parent() {
        let normalized = normalize_output_path(Path::new("slice.gguf")).expect("normalized");
        assert!(normalized.is_absolute());
        assert_eq!(
            normalized.file_name().and_then(|name| name.to_str()),
            Some("slice.gguf")
        );
        let parent = normalized.parent().expect("bare filename has a parent");
        assert!(!parent.as_os_str().is_empty());
        assert_eq!(parent, std::env::current_dir().expect("cwd"));
    }

    #[test]
    fn resolve_hub_token_follows_huggingface_precedence() {
        let dir = std::env::temp_dir().join(format!(
            "catalog-tool-token-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        struct RemoveOnDrop(PathBuf);
        impl Drop for RemoveOnDrop {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = RemoveOnDrop(dir.clone());
        let explicit_file = dir.join("explicit-token");
        let hf_home = dir.join("hf-home");
        let home_dir = dir.join("home");
        std::fs::create_dir_all(&hf_home).expect("hf_home");
        std::fs::create_dir_all(home_dir.join(".cache/huggingface")).expect("home cache");
        std::fs::write(&explicit_file, "hf_explicit_file\n").expect("explicit token file");
        std::fs::write(hf_home.join("token"), "hf_home_token\n").expect("hf_home token");
        std::fs::write(home_dir.join(".cache/huggingface/token"), "hf_cached_token\n")
            .expect("cached token");

        let lookup = |pairs: &[(&str, &std::ffi::OsStr)]| {
            let map: std::collections::HashMap<String, std::ffi::OsString> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect();
            resolve_hub_token_with(move |key| map.get(key).cloned())
        };

        assert_eq!(
            lookup(&[
                ("HF_TOKEN", " hf_primary ".as_ref()),
                ("HUGGING_FACE_HUB_TOKEN", "hf_legacy".as_ref()),
                ("HF_TOKEN_PATH", explicit_file.as_os_str()),
            ]),
            Some("hf_primary".to_owned())
        );
        assert_eq!(
            lookup(&[
                ("HF_TOKEN", "   ".as_ref()),
                ("HUGGING_FACE_HUB_TOKEN", "hf_legacy".as_ref()),
            ]),
            Some("hf_legacy".to_owned())
        );
        assert_eq!(
            lookup(&[
                ("HF_TOKEN_PATH", explicit_file.as_os_str()),
                ("HF_HOME", hf_home.as_os_str()),
            ]),
            Some("hf_explicit_file".to_owned())
        );
        assert_eq!(
            lookup(&[
                ("HF_HOME", hf_home.as_os_str()),
                ("HOME", home_dir.as_os_str()),
            ]),
            Some("hf_home_token".to_owned())
        );
        assert_eq!(
            lookup(&[("HOME", home_dir.as_os_str())]),
            Some("hf_cached_token".to_owned())
        );
        assert_eq!(
            lookup(&[
                ("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1".as_ref()),
                ("HF_TOKEN", "hf_primary".as_ref()),
            ]),
            None
        );
    }
}
