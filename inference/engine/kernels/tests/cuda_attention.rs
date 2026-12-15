//! CUDA dense attention against independent host equations. General and
//! row-specialized execution start from fresh history and must produce
//! identical BF16 output and history bytes under exact precision.
#![allow(dead_code)]
mod common;
#[path = "common/evaluate.rs"]
mod evaluate;
#[path = "attention_common/run.rs"]
mod run;

use seismic::{kernel::RowRegime, BackendName, Device};

include!("attention_common/fixtures.rs");
include!("attention_common/dense.rs");

fn cuda() -> Option<Device> {
    seismic_native_tests::devices(&[BackendName::Cuda])
        .into_iter()
        .next()
}

fn compare(device: &Device, label: &str, case: &Case, slab: usize, portable: bool) {
    let expected = case.expected();
    let input = case.input(slab);
    if portable {
        check_portable(
            &format!("{label} interpreter"),
            case,
            input.portable(),
            &expected,
        );
    }
    let regime = input.regime();
    assert_ne!(
        regime,
        RowRegime::General,
        "{label} requires a row specialization"
    );
    let reference = input.dense(device, regime, false, false);
    check(label, case, reference.dense(), &expected);
    let run = |mode, reused| {
        let observed = input.dense(device, mode, false, reused);
        assert!(
            reference == observed,
            "{label}: {regime:?} and {mode:?} (reused={reused}) differ"
        );
    };
    run(RowRegime::General, false);
    if case.history_rows.div_ceil(slab) >= 3 {
        // Repeat both plans after freeing and recycling an interior slab.
        run(regime, true);
        run(RowRegime::General, true);
    }
}

#[test]
fn cuda_decode_matches_portable_body() {
    let Some(device) = cuda() else { return };
    // A single row selects Decode. The speculative batch selects Verify.
    let rows = decode_rows(5);
    for (label, batch) in [
        ("cuda single decode", &rows[..1]),
        ("cuda speculative decode", &rows[..]),
    ] {
        let case = Case::new(SMALL, 64, 2, batch, 11);
        compare(&device, label, &case, case.history_rows, true);
    }
}

#[test]
fn cuda_decode_reads_spans_crossing_history_slabs() {
    let Some(device) = cuda() else { return };
    compare(&device, "cuda crossing spans", &crossing_spans(), 32, false);
}

#[test]
fn cuda_prefill_matches_portable_body() {
    let Some(device) = cuda() else { return };
    let case = Case::new(SMALL, 128, 2, &prefill_rows(20, 23), 23);
    compare(
        &device,
        "cuda small prefill",
        &case,
        case.history_rows,
        true,
    );
}

fn grouped(geometry: Geometry, contexts: &[usize], batches: &[(usize, i32)]) {
    let Some(device) = cuda() else { return };
    for &context in contexts {
        let case = Case::new(
            geometry,
            context + 128,
            2,
            &decode_rows(context as i32 - 40),
            5,
        );
        let label = format!("cuda group-{} decode context {context}", geometry.g);
        compare(&device, &label, &case, case.history_rows, false);
    }
    for &(rows, history) in batches {
        let case = Case::new(
            geometry,
            history as usize + 256,
            2,
            &prefill_rows(rows, history),
            7,
        );
        let label = format!(
            "cuda group-{} prefill {rows} rows history {history}",
            geometry.g
        );
        compare(&device, &label, &case, case.history_rows, false);
    }
}

#[test]
fn cuda_qwen_geometry_decode_and_prefill_match_host_model() {
    grouped(QWEN, &[256, 4096, 16384], &[(40, 300), (128, 1000)]);
}

#[test]
fn cuda_eight_query_group_decode_and_prefill_match_host_model() {
    grouped(QWEN35B, &[256, 4096], &[(40, 300), (128, 1000), (64, 4096)]);
}
