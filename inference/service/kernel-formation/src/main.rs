//! Check the generated catalog and form every admitted model's typed
//! specializations and actual composed serving launches on the selected GPU
//! profiles. Missing specializations are explicit gaps in formation coverage.

mod forming;
mod ledger;

use anyhow::{Context, ensure};
use clap::{Parser, ValueEnum};
use forming::Ledgered;
use ledger::{Key, Ledger};
use magnitude_kernels::entries::{ENTRY_NAMES, IDENTITY, SOURCE_MODULES};
use magnitude_service_server::assessment::catalog_kernels::{
    offline_verify::{self, OfflineBackendTarget, OfflineHost},
    visit_catalog_kernels,
};
use seismic::BackendName;
use seismic::source::declarations;
use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};

#[derive(Parser)]
struct Arguments {
    #[arg(value_enum)]
    backend: Backend,
    /// The ledger of what earlier runs established.
    #[arg(long)]
    ledger: PathBuf,
    /// The release header bundle the catalog is read from.
    #[arg(long)]
    catalog: PathBuf,
}

#[derive(Clone, Copy, ValueEnum)]
enum Backend {
    Vulkan,
    Cuda,
    Metal,
}

impl From<Backend> for BackendName {
    fn from(backend: Backend) -> Self {
        match backend {
            Backend::Vulkan => Self::Vulkan,
            Backend::Cuda => Self::Cuda,
            Backend::Metal => Self::Metal,
        }
    }
}

/// The process's work runs on the owner's stack, never on the platform's main thread.
fn main() -> ExitCode {
    seismic::threads::main("magnitude-main", start)
}

fn start() -> ExitCode {
    let arguments = Arguments::parse();
    match form(
        arguments.backend.into(),
        &arguments.ledger,
        &arguments.catalog,
    ) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}

/// Check every module with the production frontend. The ledger completion
/// certifies only this source check. Model planning always runs.
fn check_catalog(ledger: &Ledger) -> anyhow::Result<()> {
    let key = Key::of(&[
        b"checked kernel sources",
        IDENTITY.as_bytes(),
        seismic::SEISMIC_COMPILER_BUILD_ID.as_bytes(),
        env!("KERNEL_FORMATION_SOURCES").as_bytes(),
    ]);
    if let Some(summary) = ledger.completion(&key) {
        println!("Sources unchanged since last check. {summary}");
        return Ok(());
    }
    let mut names = BTreeSet::new();
    for &(path, source) in SOURCE_MODULES {
        for entry in declarations(path, source).with_context(|| format!("checking {path}"))? {
            ensure!(names.insert(entry.clone()), "{path} repeats entry {entry}");
        }
    }
    ensure!(!names.is_empty(), "the kernel catalog is empty");
    ensure!(
        names
            .iter()
            .map(String::as_str)
            .eq(ENTRY_NAMES.iter().copied()),
        "the generated entry set differs from the checked modules"
    );
    let summary = format!(
        "Checked {} entries in {} modules",
        names.len(),
        SOURCE_MODULES.len()
    );
    println!("{summary}");
    ledger.complete(&key, &summary);
    Ok(())
}

fn form(backend: BackendName, path: &Path, catalog: &Path) -> anyhow::Result<bool> {
    let ledger = Ledger::open(path).with_context(|| format!("opening {}", path.display()))?;
    check_catalog(&ledger)?;
    let mut complete = true;
    let targets = offline_verify::targets_for_selector("all").map_err(anyhow::Error::msg)?;
    let host = OfflineHost::open().map_err(anyhow::Error::msg)?;
    let mut profiles = 0;
    for target in targets
        .into_iter()
        .filter(|target| target.backend == backend)
    {
        profiles += 1;
        let forming = Ledgered::open(&ledger, &target.device_spec)
            .with_context(|| format!("opening the {} toolchain", target.name))?;
        complete &= form_target(&host, &target, &forming, catalog)?;
    }
    ensure!(profiles > 0, "no offline target for {}", backend.as_str());
    ledger
        .compact()
        .context("compacting the formation ledger")?;
    Ok(complete)
}

fn form_target(
    host: &OfflineHost,
    target: &OfflineBackendTarget,
    forming: &Ledgered<'_>,
    catalog: &Path,
) -> anyhow::Result<bool> {
    let name = &target.name;
    let mut plans = 0;
    let mut failures = 0;
    let mut seen = HashSet::new();
    let mut missing = BTreeSet::from_iter(ENTRY_NAMES.iter().copied());
    let started = Instant::now();
    let unsupported = std::thread::scope(|scope| {
        let (finished, waiting) = std::sync::mpsc::channel::<()>();
        seismic::threads::spawn_scoped(scope, "kernel-formation", move || {
            while let Err(RecvTimeoutError::Timeout) = waiting.recv_timeout(Duration::from_secs(30))
            {
                #[cfg(all(target_os = "linux", target_env = "gnu"))]
                unsafe {
                    libc::malloc_trim(0);
                }
                println!(
                    "{name} after {}s: {}",
                    started.elapsed().as_secs(),
                    forming.activity()
                );
            }
        })
        .expect("the host starts a thread");
        let result = visit_catalog_kernels(catalog, target.backend, |model, plan| {
            plans += 1;
            for spec in plan.specializations() {
                if !seen.insert(spec.clone()) {
                    continue;
                }
                if let Err(reason) =
                    spec.inspect(&target.device_spec, |kernel| forming.form(kernel))
                {
                    failures += 1;
                    eprintln!("{name} {model} {}: {reason}", spec.entry());
                } else {
                    missing.remove(spec.entry());
                }
            }
            if let Err(reason) =
                plan.inspect_step(host, model, target, |_, kernel| forming.form(kernel))
            {
                failures += 1;
                eprintln!("{name} {model} composed step: {reason}");
            }
        });
        drop(finished);
        result
    })?;
    for (model, reason) in &unsupported {
        eprintln!("{name} {model} unsupported: {reason}");
    }
    if !missing.is_empty() {
        eprintln!("{name} entries without a successful formation: {missing:?}");
    }
    println!(
        "{name}: {plans} plans, {} distinct specializations, {} unsupported models, {failures} failures, {}",
        seen.len(),
        unsupported.len(),
        forming.activity(),
    );
    Ok(plans != 0 && missing.is_empty() && failures == 0 && unsupported.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_catalog_matches_checked_modules() {
        let directory = tempfile::tempdir().unwrap();
        let ledger = Ledger::open(&directory.path().join("test.ledger")).unwrap();
        check_catalog(&ledger).unwrap();
    }
}
