//! Build-time bindings, filesystem reads and offline snapshots all preserve each
//! closed module and the checked entry names derived from it.
use magnitude_kernels::entries;
use seismic::kernel::RowRegime;
use seismic_lang::bundle::{decode_source_bundle, encode_source_bundle, ProgramAssets};
use seismic_lang::source::{self, SourceFile, SourceSet};
use std::collections::BTreeMap;
use std::path::Path;

fn roundtrip(files: &SourceSet) -> Vec<String> {
    let snapshot = encode_source_bundle(files, &ProgramAssets::new());
    let (decoded, assets) = decode_source_bundle(&snapshot).expect("check captured sources");
    assert_eq!(encode_source_bundle(decoded.files(), &assets), snapshot);
    decoded.program.entries().keys().cloned().collect()
}

#[test]
fn embedded_kernel_bundle_round_trips_byte_identically() {
    let mut actual = Vec::new();
    for &(path, text) in entries::SOURCE_MODULES {
        actual.extend(roundtrip(&SourceSet::new(vec![SourceFile {
            path: path.into(),
            text: text.into(),
        }])));
    }
    actual.sort();
    assert_eq!(actual, entries::ENTRY_NAMES);
}

#[test]
fn embedded_kernel_bundle_matches_its_checked_sources() {
    let roots = [Path::new(env!("CARGO_MANIFEST_DIR")).join("computations")];
    let paths = source::source_paths(&roots).unwrap();
    let roots = source::source_roots(&roots).unwrap();
    let mut files: BTreeMap<_, _> = paths
        .into_iter()
        .map(|path| {
            (
                source::logical_source_path(&path, &roots),
                std::fs::read_to_string(path).unwrap(),
            )
        })
        .collect();
    for &(name, text) in entries::SOURCE_MODULES {
        assert_eq!(files.remove(name).as_deref(), Some(text), "{name}");
    }
    assert!(files.is_empty(), "unbound sources {:?}", files.keys());
}

#[test]
fn standard_library_round_trips_byte_identically() {
    assert!(!roundtrip(&SourceSet::std_kernels()).is_empty());
}

#[test]
fn verification_rows_never_route_to_prefill() {
    let decode = RowRegime::Decode.served_row_range().unwrap();
    let verify = RowRegime::Verify.served_row_range().unwrap();
    let prefill = RowRegime::Prefill.served_row_range().unwrap();
    assert_eq!(decode, 1..2);
    assert_eq!(verify, decode.end..entries::constants::VERIFY_ROWS + 1);
    assert_eq!(verify.end, prefill.start);
    for rows in 1..=entries::constants::VERIFY_ROWS {
        assert_ne!(decode.contains(&rows), verify.contains(&rows));
        assert!(!prefill.contains(&rows));
    }
}
