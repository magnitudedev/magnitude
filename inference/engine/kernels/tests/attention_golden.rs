//! Exact attention output and history bytes for two geometries, dense and
//! K8/V4 storage, speculative decode, mixed rows and prefill across slab edges.
//! Each call starts from fresh history. The general and row-specific plans
//! must agree. Recording additionally checks repeatability for both.
//!
//! Set ATTENTION_GOLDEN_MODE to record or compare, ATTENTION_GOLDEN_DIR to
//! the baseline directory, and ATTENTION_GOLDEN_BACKEND to the backend name.
#![allow(dead_code)]

mod common;
#[path = "common/evaluate.rs"]
mod evaluate;
#[path = "common/golden.rs"]
mod golden_digest;
#[path = "attention_common/run.rs"]
mod run;

use golden_digest::hash;
use seismic::{kernel::RowRegime, BackendName, Device};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

include!("attention_common/fixtures.rs");
include!("attention_common/affine.rs");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Decode,
    Prefill,
    DecodeK8V4,
    PrefillK8V4,
}

impl Kind {
    fn affine(self) -> bool {
        matches!(self, Kind::DecodeK8V4 | Kind::PrefillK8V4)
    }
    fn decode(self) -> bool {
        matches!(self, Kind::Decode | Kind::DecodeK8V4)
    }
    fn name(self) -> &'static str {
        match self {
            Kind::Decode => "decode",
            Kind::Prefill => "prefill",
            Kind::DecodeK8V4 => "decode_k8v4",
            Kind::PrefillK8V4 => "prefill_k8v4",
        }
    }
}

/// Splits each logical span at slab edges: a history span never crosses one.
fn slab_rows_spans(rows: Vec<Row>, slab_rows: i32) -> Vec<Row> {
    rows.into_iter()
        .map(|row| Row {
            spans: row
                .spans
                .iter()
                .flat_map(|&(lo, hi)| {
                    let mut pieces = Vec::new();
                    let mut at = lo;
                    while at < hi {
                        let end = hi.min((at / slab_rows + 1) * slab_rows);
                        pieces.push((at, end));
                        at = end;
                    }
                    pieces
                })
                .collect(),
            ..row
        })
        .collect()
}

/// One named case: geometry, rows and slab size.
struct Named {
    label: String,
    case: Case,
    slab_rows: usize,
}

fn named(
    label: &str,
    geometry: Geometry,
    history_rows: usize,
    rows: Vec<Row>,
    slab_rows: usize,
    seed: u64,
) -> Named {
    let rows = slab_rows_spans(rows, slab_rows as i32);
    let spans = rows.iter().map(|row| row.spans.len()).max().unwrap().max(1);
    let history_rows = history_rows.div_ceil(slab_rows) * slab_rows;
    Named {
        label: label.into(),
        case: Case::new(geometry, history_rows, spans, &rows, seed),
        slab_rows,
    }
}

fn cases(kind: Kind, geometry: Geometry) -> Vec<Named> {
    if kind.decode() {
        vec![
            named(
                "spec1@256",
                geometry,
                256 + 64,
                speculative_rows(1, 256),
                512,
                11,
            ),
            named(
                "spec8@4096",
                geometry,
                4096 + 64,
                speculative_rows(8, 4096),
                1024,
                12,
            ),
            named("mixed4@300", geometry, 300 + 128, decode_rows(300), 128, 13),
            named("spec2@1", geometry, 64, speculative_rows(2, 1), 64, 14),
        ]
    } else {
        vec![
            named("m16@0", geometry, 256, prefill_rows(16, 0), 256, 20),
            named(
                "m40@300",
                geometry,
                300 + 256,
                prefill_rows(40, 300),
                128,
                21,
            ),
            named(
                "m128@1000",
                geometry,
                1000 + 256,
                prefill_rows(128, 1000),
                512,
                22,
            ),
        ]
    }
}

fn geometries() -> [(&'static str, Geometry); 2] {
    [("qwen", QWEN), ("small", SMALL)]
}

fn open(backend: &str) -> Device {
    let backend = match backend {
        "metal" => BackendName::Metal,
        "cuda" => BackendName::Cuda,
        "vulkan" => BackendName::Vulkan,
        "cpu" => BackendName::Cpu,
        other => panic!("ATTENTION_GOLDEN_BACKEND={other}: expected metal, cuda, vulkan or cpu"),
    };
    seismic::Devices::discover(&[])
        .unwrap()
        .open_backend(backend)
        .unwrap()
}

/// The schedule field documents the run that produced the observation.
/// It is never interpreted as a request to force a particular launch.
/// Every stable reference, including multiple schedules of one case,
/// must agree with the exact output for that case and plane.
fn compare(reference: &str, actual: &BTreeMap<String, String>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut uncovered = actual.keys().map(String::as_str).collect::<BTreeSet<_>>();
    let mut mismatches = Vec::new();
    for line in reference.lines() {
        let (key, expected) = line.split_once('\t').expect("golden key and digest");
        assert!(seen.insert(key), "duplicate golden key {key}");
        let [kind, geometry, _schedule, case, plane]: [&str; 5] = key
            .split('|')
            .collect::<Vec<_>>()
            .try_into()
            .expect("kind, geometry, schedule, case and plane");
        let observation = format!("{kind}|{geometry}|exact|{case}|{plane}");
        match actual.get(&observation) {
            None => mismatches.push(format!("{key}: no observation")),
            Some(_) if expected == "NONDET" => continue,
            Some(digest) => {
                uncovered.remove(observation.as_str());
                if expected != digest.as_str() {
                    mismatches.push(format!("{key}: golden {expected}, observed {digest}"));
                }
            }
        }
    }
    mismatches.extend(
        uncovered
            .into_iter()
            .map(|key| format!("{key}: missing stable reference")),
    );
    mismatches
}

#[test]
fn every_recorded_schedule_and_history_plane_must_agree() {
    let actual = BTreeMap::from([
        ("decode|qwen|exact|one|result".into(), "abc".into()),
        ("decode|qwen|exact|one|history0".into(), "def".into()),
    ]);
    let references = concat!(
        "decode|qwen|a|one|result\tabc\n",
        "decode|qwen|b|one|result\tabc\n",
        "decode|qwen|a|one|history0\tdef\n",
    );
    assert!(compare(references, &actual).is_empty());
    assert_eq!(
        compare(&references.replacen("abc", "bad", 1), &actual).len(),
        1
    );
    assert_eq!(
        compare(&references.replace("def", "NONDET"), &actual).len(),
        1
    );
    assert_eq!(
        compare(&references.replace("history0", "history1"), &actual).len(),
        2
    );
}

#[test]
#[ignore = "golden capture/compare; run explicitly with ATTENTION_GOLDEN_MODE and ATTENTION_GOLDEN_DIR"]
fn attention_golden() {
    let record = match std::env::var("ATTENTION_GOLDEN_MODE").as_deref() {
        Ok("record") => true,
        Ok("compare") => false,
        other => panic!("ATTENTION_GOLDEN_MODE must be record or compare, got {other:?}"),
    };
    let backend = std::env::var("ATTENTION_GOLDEN_BACKEND").expect("ATTENTION_GOLDEN_BACKEND");
    let device = open(&backend);
    let path = std::path::PathBuf::from(
        std::env::var("ATTENTION_GOLDEN_DIR").expect("ATTENTION_GOLDEN_DIR"),
    )
    .join(format!("{backend}.golden"));
    let started = std::time::Instant::now();
    let mut lines = BTreeMap::new();
    for kind in [
        Kind::Decode,
        Kind::Prefill,
        Kind::DecodeK8V4,
        Kind::PrefillK8V4,
    ] {
        for (geometry_label, geometry) in geometries() {
            for named in cases(kind, geometry) {
                let input = named.case.input(named.slab_rows);
                let planes = kind
                    .affine()
                    .then(|| Planes::new(&named.case).planes(geometry.w()));
                let observe = |regime| match &planes {
                    Some(planes) => input.dispatch(&device, regime, false, planes, false),
                    None => input.dense(&device, regime, false, false),
                };
                let key = format!("{}|{geometry_label}|exact|{}", kind.name(), named.label);
                let first = observe(input.regime());
                assert_eq!(
                    first.history.len(),
                    if kind.affine() { 4 } else { 2 },
                    "{key}"
                );
                assert_eq!(
                    first.out.len(),
                    2 * input.m * input.kv * input.g * input.width(),
                    "{key}"
                );
                let verify = |regime| {
                    let current = observe(regime);
                    assert!(
                        current.out == first.out,
                        "{key}: result differs under {regime:?}"
                    );
                    assert_eq!(
                        current.history.len(),
                        first.history.len(),
                        "{key}: plane count"
                    );
                    for (index, (a, b)) in first.history.iter().zip(&current.history).enumerate() {
                        assert!(a == b, "{key}: history{index} differs under {regime:?}");
                    }
                };
                verify(RowRegime::General);
                if record {
                    verify(input.regime());
                    verify(RowRegime::General);
                }
                assert!(lines
                    .insert(format!("{key}|result"), hash(&first.out))
                    .is_none());
                for (index, plane) in first.history.iter().enumerate() {
                    let expected_bytes = if let Some(p) = &planes {
                        p[index].bytes.len()
                    } else {
                        2 * input.t * input.kv * input.width()
                    };
                    assert_eq!(plane.len(), expected_bytes, "{key}|history{index}");
                    assert!(lines
                        .insert(format!("{key}|history{index}"), hash(plane))
                        .is_none());
                }
            }
        }
    }
    if record {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut text = String::new();
        for (key, value) in &lines {
            writeln!(text, "{key}\t{value}").unwrap();
        }
        std::fs::write(&path, text).unwrap();
        println!(
            "recorded {} keys to {} in {:.1}s",
            lines.len(),
            path.display(),
            started.elapsed().as_secs_f64()
        );
        return;
    }
    let reference =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mismatches = compare(&reference, &lines);
    for line in &mismatches {
        println!("MISMATCH {line}");
    }
    println!(
        "compared {} keys, {} mismatches, {:.1}s",
        lines.len(),
        mismatches.len(),
        started.elapsed().as_secs_f64()
    );
    assert!(
        mismatches.is_empty(),
        "{} golden mismatches",
        mismatches.len()
    );
}
