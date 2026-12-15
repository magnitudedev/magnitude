use seismic::{BackendName, Element, PrecisionContract, Tensor};
use seismic_native_tests::{double_values, scale_rows};

#[test]
fn different_native_entries_complete_in_one_metal_batch() {
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Metal) else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let rows = device
        .prepare_kernel::<scale_rows::Entry>(&scale_rows::Spec {
            precision: PrecisionContract::Exact,
        })
        .unwrap();
    let doubled = device
        .prepare_kernel::<double_values::Entry>(&double_values::Spec {
            precision: PrecisionContract::Exact,
        })
        .unwrap();
    let first_values = [1.0f32, -2.0, 3.0, 4.0];
    let second_values = [2.0f32, 0.5, -3.0, 8.0, 1.0, -1.0, 0.0];
    let bytes = |values: &[f32]| {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let first =
        Tensor::from_host(&charges, Element::f32(), &[2, 2], &bytes(&first_values)).unwrap();
    let second = Tensor::from_host(&charges, Element::f32(), &[7], &bytes(&second_values)).unwrap();
    // SAFETY: both authored entries write every f32 result element.
    let mut first_result =
        unsafe { Tensor::uninitialized(&charges, Element::f32(), &[2, 2]) }.unwrap();
    let mut second_result =
        unsafe { Tensor::uninitialized(&charges, Element::f32(), &[7]) }.unwrap();
    let mut batch = device.batch();
    batch
        .enqueue(
            &rows,
            &scale_rows::Args {
                x: &first,
                factor: 3.0,
                out: &mut first_result,
            },
            &Default::default(),
        )
        .unwrap();
    batch
        .enqueue(
            &doubled,
            &double_values::Args { x: &second },
            &double_values::OutputArgs {
                value: &mut second_result,
            },
        )
        .unwrap();
    batch.submit().unwrap().wait().unwrap();
    assert_eq!(
        first_result.read_to_host().unwrap(),
        bytes(&first_values.map(|value| value * 3.0))
    );
    assert_eq!(
        second_result.read_to_host().unwrap(),
        bytes(&second_values.map(|value| value * 2.0))
    );
}

/// Launch pairs Metal lets one process sample at once: 32 sample buffers
/// of 2048 pairs (`seismic-metal` `tests/sample_buffers.rs`).
const SAMPLED_PAIRS: usize = 32 * 2_048;

/// Times `batches` batches of `launches` launches each under one
/// launch-detail trace, submitted back to back and collected once: every
/// launch is timed, each after the one before, and the results are right.
fn time_batches(batches: usize, launches: usize) {
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Metal) else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let rows = device
        .prepare_kernel::<scale_rows::Entry>(&scale_rows::Spec {
            precision: PrecisionContract::Exact,
        })
        .unwrap();
    let values = [1.0f32, -2.0, 3.0, 4.0];
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let input = Tensor::from_host(&charges, Element::f32(), &[2, 2], &bytes).unwrap();
    // SAFETY: the authored entry writes every f32 result element.
    let mut result = unsafe { Tensor::uninitialized(&charges, Element::f32(), &[2, 2]) }.unwrap();
    let trace = device
        .trace_submissions(seismic::TraceDetail::Launches)
        .unwrap();
    let mut completions = Vec::new();
    for _ in 0..batches {
        let mut batch = device.batch();
        for _ in 0..launches {
            batch
                .enqueue(
                    &rows,
                    &scale_rows::Args {
                        x: &input,
                        factor: 3.0,
                        out: &mut result,
                    },
                    &Default::default(),
                )
                .unwrap();
        }
        completions.push(batch.submit().unwrap());
    }
    let submissions = trace.collect().unwrap();
    for completion in completions {
        completion.wait().unwrap();
    }
    let intervals = submissions
        .iter()
        .flat_map(|submission| &submission.launches)
        .map(|launch| launch.device.expect("every launch is timed"))
        .collect::<Vec<_>>();
    assert_eq!(intervals.len(), batches * launches);
    assert!(intervals.iter().all(|(start, end)| end >= start));
    assert!(
        intervals.windows(2).all(|pair| pair[1].0 >= pair[0].1),
        "each launch runs after the one before"
    );
    assert_eq!(
        result.read_to_host().unwrap(),
        values
            .map(|value| value * 3.0)
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    );
}

/// One batch with more launches than the process can sample at once
/// commits its command buffers page by page and reuses the pages.
#[test]
fn a_launch_trace_times_a_batch_longer_than_every_sample_buffer() {
    time_batches(1, SAMPLED_PAIRS + 2_048 + 52);
}

/// Batches that together take more pages than the process can hold, never
/// collected in between, reuse the pages of the completed ones.
#[test]
fn a_launch_trace_times_batches_past_every_sample_buffer() {
    // Two pages each, 80 in all.
    time_batches(40, 2_049);
}
