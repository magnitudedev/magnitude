//! Exact publication of stored values on each device. Each payload occupies
//! every position within a vector, including the first and last column.

use seismic::{BackendName, Element, PrecisionContract, Tensor};
use seismic_native_tests::owner_publish;

/// NaNs of every class: both signs, quiet and signalling, a payload
/// (`0x1234`), all ones, the registry's own, and payloads a truncating or
/// carrying narrowing turns into an infinity (`0x7f800001`, `0x7f807fff`,
/// `0x7f800fff`, `0x7f801000`), a zero (`0xffffffff` + bf16's rounding
/// bias), or another NaN (`0x7fbfffff`).
const NANS: [u32; 13] = [
    0x7f80_0001,
    0xff80_0001,
    0x7fc0_1234,
    0xffc0_0000,
    0xffff_ffff,
    0x7fbf_ffff,
    0x7fc0_0000,
    0x7fff_ffff,
    0xff80_1234,
    0x7f80_7fff,
    0x7f80_0fff,
    0x7f80_1000,
    0x7fa0_0000,
];

/// Finite values and infinities: exact in every element, and rounding ties
/// and overflows of the 16-bit elements.
const VALUES: [u32; 16] = [
    0x0000_0000, // +0
    0x8000_0000, // -0
    0x3f80_0000, // 1
    0xc020_0000, // -2.5
    0x4380_0000, // 256
    0xbec0_0000, // -0.375
    0x3580_0000, // 2^-20: an f16 subnormal
    0x477f_e000, // 65504: f16's largest; bf16 rounds it up
    0x477f_f000, // 65520: f16 ties to infinity
    0x3f80_8000, // a bf16 tie (to even, down)
    0x3f80_1000, // 1 + 2^-11: an f16 tie (to even, down)
    0x7f7f_ffff, // f32's largest: both 16-bit elements overflow
    0x0daa_c19c, // about 1e-30: zero in f16, normal in bf16
    0xc77f_ffff, // -65535.996: f16 overflows to -infinity
    0x7f80_0000, // +infinity
    0xff80_0000, // -infinity
];

/// The element's stored bits of `bits` (16-bit elements in the low half), as
/// the registry defines them.
fn stored(element: &str, bits: u32) -> u32 {
    let value = f32::from_bits(bits);
    match (element, value.is_nan()) {
        ("f32", true) => 0x7fc0_0000,
        ("f32", false) => bits,
        ("bf16", true) => 0x7fc0,
        ("bf16", false) => u32::from(bf16_bits(value)),
        ("f16", true) => 0x7e00,
        ("f16", false) => u32::from(f16_bits(value)),
        _ => unreachable!("an element of the test"),
    }
}

use seismic_native_tests::rounding::{bf16_bits, f16_bits};

/// One row of the input: every payload at every position of an eight-element
/// span (so in both halves of every pair and every lane of every vector
/// store), `x[8a + b] = payloads[(a + b) % P]`.
fn row() -> Vec<u32> {
    let payloads = NANS.iter().chain(&VALUES).copied().collect::<Vec<_>>();
    let count = payloads.len();
    (0..count)
        .flat_map(|a| (0..8).map(move |b| (a, b)))
        .map(|(a, b)| payloads[(a + b) % count])
        .collect()
}

const ELEMENTS: [&str; 3] = ["f32", "bf16", "f16"];

fn element(name: &str) -> Element {
    match name {
        "f32" => Element::f32(),
        "bf16" => Element::bf16(),
        "f16" => Element::f16(),
        _ => unreachable!("an element of the test"),
    }
}

fn spec(name: &str) -> owner_publish::Spec {
    owner_publish::Spec {
        e: element(name),
        precision: PrecisionContract::Exact,
    }
}

#[test]
fn every_owner_write_publishes_the_registrys_one_nan() {
    use BackendName::{Cpu, Cuda, Metal, Vulkan};
    let x = row();
    let n = x.len();
    let devices = seismic_native_tests::setup(&[Cpu, Metal, Cuda, Vulkan], |setup| {
        for name in ELEMENTS {
            setup.admit::<owner_publish::Entry>(&spec(name));
        }
    });
    let mut failures = Vec::new();
    for device in devices {
        let backend = device.backend();
        let charges = seismic::Charges::tally(&device);
        // Rotate by a lane on each row to cover unaligned payloads as well.
        let rows = 8;
        let values = (0..rows)
            .flat_map(|r| (0..n).map(|c| x[(c + r) % n]).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let bytes = values
            .iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect::<Vec<_>>();
        let shape = [rows as u64, n as u64];
        let input =
            Tensor::from_host(&charges, Element::f32(), &shape, &bytes).expect("host tensor");
        for name in ELEMENTS {
            let kernel = device
                .prepare_kernel::<owner_publish::Entry>(&spec(name))
                .unwrap_or_else(|error| panic!("owner_publish {name} on {backend:?}: {error}"));
            let width = if name == "f32" { 4 } else { 2 };
            let mut out =
                Tensor::from_host(&charges, element(name), &shape, &vec![0; rows * n * width])
                    .unwrap();
            kernel
                .dispatch_in_place(&owner_publish::Args {
                    x: &input,
                    out: &mut out,
                })
                .expect("call");
            let published = out.read_to_host().expect("host read");
            assert_eq!(published.len(), rows * n * width, "{backend:?} {name}");
            for (index, word) in published.chunks_exact(width).enumerate() {
                let got = word
                    .iter()
                    .rev()
                    .fold(0u32, |bits, byte| bits << 8 | u32::from(*byte));
                let (r, column) = (index / n, index % n);
                let expected = stored(name, values[index]);
                if got != expected {
                    failures.push(format!(
                        "{backend:?} {name} row {r}: {:#010x} published {got:#x}, expected {expected:#x} (column {column})",
                        values[index]
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} published elements differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
