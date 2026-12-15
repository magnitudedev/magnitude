const QWEN35B: Geometry = Geometry {
    kv: 2,
    g: 8,
    p: 32,
    s: 192,
};
/// A continuous span crossing several 32-row slabs, followed by a sequence
/// with a gap crossing the same slab boundaries.
fn crossing_spans() -> Case {
    let rows = [
        Row {
            spans: vec![(0, 200)],
            fresh: (0, 1),
            destination: 200,
            position: 200,
        },
        Row {
            spans: vec![(7, 150), (170, 199)],
            fresh: (1, 2),
            destination: 201,
            position: 199,
        },
    ];
    Case::new(SMALL, 224, 2, &rows, 43)
}

type DenseOutput = (Vec<f32>, Vec<f32>, Vec<f32>);

fn check_portable(label: &str, case: &Case, actual: DenseOutput, expected: &DenseOutput) {
    check_dense(label, case, actual, expected, 1.0e-3, 8.0e-3)
}

fn check(label: &str, case: &Case, actual: DenseOutput, expected: &DenseOutput) {
    check_dense(label, case, actual, expected, 4.0e-3, 1.6e-2)
}

fn check_dense(
    label: &str,
    case: &Case,
    (actual, key, value): DenseOutput,
    expected: &DenseOutput,
    absolute: f32,
    relative: f32,
) {
    assert_eq!(actual.len(), expected.0.len(), "{label}: gated shape");
    let mut worst = 0.0f32;
    for (index, (a, e)) in actual.iter().zip(&expected.0).enumerate() {
        let error = (a - e).abs();
        worst = worst.max(error);
        assert!(
            error <= absolute + relative * e.abs(),
            "{label}: gated[{index}] (row {}, head {}, column {}) actual {a} expected {e}",
            index / (case.geometry.kv * case.geometry.g * case.geometry.w()),
            index / case.geometry.w() % (case.geometry.kv * case.geometry.g),
            index % case.geometry.w()
        );
    }
    assert_eq!(key.len(), expected.1.len());
    for (index, (a, e)) in key.iter().zip(&expected.1).enumerate() {
        assert!(
            (a - e).abs() <= 8.0e-3 * e.abs().max(1.0),
            "{label}: history_key[{index}] actual {a} expected {e}"
        );
    }
    assert_eq!(value, expected.2, "{label}: history_value");
    eprintln!("{label}: max |gated error| {worst:.2e}");
}
