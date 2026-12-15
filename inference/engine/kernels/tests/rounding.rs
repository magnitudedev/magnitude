// `block_round` (attention.seismic) bit for bit against an independent host
// model of DeepSeek's three trained roundings (the window's E4M3/UE8M0, the
// indexer's E2M1/UE8M0, the compressed rows' E2M1/E4M3), over runs that
// reach every edge: all zeros (the floor's scale), signed zeros, exact ties
// on both element grids, saturation (an E4M3 scale below a / 6), subnormal
// element codes and subnormal E4M3 scales, and random rows.

mod common;
mod rounding_model;
mod versions_common;

use magnitude_kernels::entries::block_round::{Args, BlockElement, BlockScale, Entry, Spec};
use rounding_model::{COMPRESSED, INDEX, NONE, Rounding, WINDOW};
use seismic::{BackendName, Device, Element, PrecisionContract};
use versions_common::{Random, bf16_round, first_difference, read, same_bits, tensor};

fn spec(rounding: Rounding) -> Spec {
    Spec {
        block: rounding.block.try_into().unwrap(),
        elem: match rounding.element {
            0 => BlockElement::E4M3,
            1 => BlockElement::E2M1,
            code => panic!("unknown element code {code}"),
        },
        scale: match rounding.scale {
            0 => BlockScale::Ue8m0,
            1 => BlockScale::E4M3,
            code => panic!("unknown scale code {code}"),
        },
        precision: PrecisionContract::Exact,
    }
}

fn run(device: &Device, rounding: Rounding, row: &[f32]) -> Vec<f32> {
    let shape = &[row.len() as u64];
    let input = tensor(device, Element::f32(), shape, row);
    let mut out = tensor(device, Element::f32(), shape, &vec![f32::NAN; row.len()]);
    device
        .prepare_kernel::<Entry>(&spec(rounding))
        .expect("prepare block_round")
        .dispatch_in_place(&Args {
            x: &input,
            amax_floor: rounding.amax_floor,
            out: &mut out,
        })
        .expect("dispatch block_round");
    read(&out)
}

/// Runs of `block` values reaching the edges of `rounding`, then random
/// rows at several magnitudes.
fn rows(rounding: Rounding) -> Vec<f32> {
    let block = rounding.block.max(16) as usize;
    let mut runs: Vec<Vec<f32>> = Vec::new();
    let run = |values: &[f32]| {
        (0..block)
            .map(|i| values[i % values.len()])
            .collect::<Vec<_>>()
    };
    // All zeros, and signed zeros beside a value.
    runs.push(vec![0.0; block]);
    runs.push(run(&[-0.0, 0.0, 1.0, -0.0]));
    // Ties: with amax 6 (E2M1) the UE8M0 scale is 1, with amax 448 (E4M3)
    // as well, so the quotients are the values themselves.
    runs.push(run(&[
        6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -2.5, -5.0, 0.125,
    ]));
    runs.push(run(&[
        448.0,
        17.0,
        19.0,
        21.0,
        0.0029296875,
        -0.0048828125,
        2.0f32.powi(-10),
        3.0 * 2.0f32.powi(-10),
    ]));
    // An E4M3 scale below a / 6 (a / 6 = 0.9375 + 2^-6 rounds down to
    // 0.9375), so the largest quotient saturates.
    runs.push(run(&[
        6.0 * (0.9375 + 2.0f32.powi(-6)),
        -6.0 * (0.9375 + 2.0f32.powi(-6)),
        1.0,
        0.1,
    ]));
    // Tiny runs: subnormal E4M3 scales (a / 6 below 2^-6) and the floors.
    runs.push(run(&[6.0 * 2.0f32.powi(-8), 1e-5, -3e-6]));
    runs.push(run(&[5e-5, -2e-5, 1e-6]));
    runs.push(run(&[1e-30, -2e-31]));
    // A wide magnitude spread: subnormal element codes beside the largest.
    runs.push(run(&[300.0, 0.01, -0.002, 1e-4, 7.0]));
    let mut random = Random(0x5eed);
    for magnitude in [1e-3f32, 1.0, 37.0, 3e3] {
        for _ in 0..4 {
            runs.push((0..block).map(|_| random.next() * magnitude).collect());
        }
    }
    runs.concat()
}

fn check(device: &Device, rounding: Rounding, label: &str) {
    let row = rows(rounding);
    let expected = rounding_model::round(rounding, &row);
    let actual = run(device, rounding, &row);
    assert!(
        same_bits(&actual, &expected),
        "{label} {:?}: block_round differs from the host model at {:?}",
        device.backend(),
        first_difference(&actual, &expected)
    );
    if rounding.block > 0 {
        assert!(
            expected
                .iter()
                .all(|x| bf16_round(*x).to_bits() == x.to_bits()),
            "{label}: rounded values are exact in BF16"
        );

        // A short final run has its own peak. The model takes full runs,
        // so zero-pad only the reference and leave device storage unpadded.
        let mut tail = row[..rounding.block as usize + 5].to_vec();
        tail[rounding.block as usize..].copy_from_slice(&[2.5, -1.75, 1., -0., 6.]);
        let actual = run(device, rounding, &tail);
        let n = tail.len();
        tail.resize(2 * rounding.block as usize, 0.);
        let reference = rounding_model::round(rounding, &tail);
        assert!(
            same_bits(&actual, &reference[..n]),
            "{label} {:?}: partial run differs at {:?}",
            device.backend(),
            first_difference(&actual, &reference[..n])
        );
    }
}

#[test]
fn block_round_equals_the_reference_roundings() {
    let cases = [
        (WINDOW, "window"),
        (INDEX, "index"),
        (COMPRESSED, "compressed"),
        (NONE, "none"),
    ];
    let devices = seismic_native_tests::setup(
        &[
            BackendName::Cpu,
            BackendName::Metal,
            BackendName::Cuda,
            BackendName::Vulkan,
        ],
        |setup| {
            for (rounding, _) in cases {
                setup.admit::<Entry>(&spec(rounding));
            }
        },
    );
    for device in devices {
        for (rounding, label) in cases {
            check(&device, rounding, label);
        }
    }
}
