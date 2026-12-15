//! Run the native operator checks against the acquired model's actual
//! specialization inventory. Stop before graph sealing and model import.
use super::*;
use crate::composition::EngineConfiguration;
use crate::options::{
    ModelMethod, ModelPolicy, PackageOptions, ProjectorSelection, standard_service_limits,
};
use magnitude_executor::{EVALUATION_PREFILL_ROWS, ExecutionPath, QualificationCase};
use std::path::PathBuf;

#[test]
#[ignore = "requires mrig test --model qwen3.5-4b:gguf:q4 and an explicit backend"]
fn numerical_qualification_real_operator_probes() {
    #[derive(serde::Deserialize)]
    struct Acquisition {
        target: PathBuf,
        #[serde(default)]
        target_files: Vec<PathBuf>,
    }
    let path = std::env::var_os("MAGNITUDE_ARTIFACTS").expect("mrig test --model");
    let acquisition: Acquisition = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let target_shards = if acquisition.target_files.is_empty() {
        vec![acquisition.target]
    } else {
        acquisition.target_files
    };
    let backend = std::env::var("SEISMIC_TEST_BACKEND").expect("mrig test --backend");
    let device = DeviceRequest::Backend(BackendName::parse(&backend).expect("explicit backend"));
    let mut service = standard_service_limits();
    service.decode_tokens = 1;
    let manifest = EngineConfiguration {
        package: PackageOptions {
            target_shards,
            projector: ProjectorSelection::Disabled,
            draft: None,
        },
        model: ModelPolicy {
            method: ModelMethod::Plain,
            exported_logits_rows: EVALUATION_PREFILL_ROWS,
            lookahead: false,
            ..Default::default()
        },
        context_tokens: Some(EVALUATION_PREFILL_ROWS),
        service,
        path: ExecutionPath::Native,
        device,
        kernel_cache: None,
        release: platform::ReleaseRate::of_machine(None),
    }
    .resolve()
    .unwrap()
    .manifest;
    let package = Package::open_manifest(&manifest.package).unwrap();
    let catalog = seismic::testing::discover_for_numerical_qualification(&[]).unwrap();
    let _load = OpenChange::begin(Ledgers::process().changes());
    let planned = plan_on_device(Rc::new(catalog), &manifest, &package, &|_| {}).unwrap();
    let prepared = prepare_from_planned(planned, &manifest, &package, Rc::new(|_| {})).unwrap();
    let device = prepared.opened.device();
    assert!(device.qualification_dispatch_count().is_some_and(|n| n > 0));
    let report = prepared.programs.qualification();
    let programs = prepared.draft.programs();
    assert_eq!(
        report.storage_probes().len(),
        programs.imports().len() + programs.state().copies().len(),
        "each import and state representation requires its own observation",
    );
    let probes = report
        .decoder_probes()
        .iter()
        .map(|(spec, _)| spec.entry())
        .collect::<Vec<_>>();
    eprintln!(
        "decoder probes {probes:?}, storage probes {}",
        report.storage_probes().len()
    );
    for entry in [
        "embedding_rows",
        "gated_delta",
        "attention_project",
        "attention_kv",
        "dense_expand",
        "dense_output",
        "sample_rows",
    ] {
        assert!(probes.contains(&entry), "no observed {entry}");
    }
    assert!(report.cases().contains(&QualificationCase::Readout));
}
