//! The host's row conversions (`seismic::cpu::repack`), which land streamed
//! expert records into a host tier (`experts::landing`), against the device's
//! `repack_weight`, which imports the same weights resident: for every
//! registered conversion into the device's resident layout, the bytes a
//! landing writes, converted piece by piece as a landing converts them,
//! equal the device repack's byte for byte. An expert record of a format the
//! two convert differently would read differently streamed than resident.

mod declared;
mod random;

use magnitude_kernels::repack_weight;
use random::Rng;
use seismic::{Device, Element};

/// The source bytes a landing converts at once (`experts::landing`'s
/// `CONVERSION_PIECE`): pieces of whole stored tiles of at most this many.
const CONVERSION_PIECE: usize = 128 << 10;

/// Expert matrices `[N, K]` at served models' widths: an up projection
/// (Qwen3.6 35B-A3B's 512 features of a 2048 hidden) and its down
/// projection.
const MATRICES: [[usize; 2]; 2] = [[512, 2048], [2048, 512]];

/// An external packet format a routed expert is stored in, and where its
/// packet's float scales lie: f16 words, and UE4M3 bytes. Records are
/// random packets whose scales are finite and in range, as a quantizer
/// writes them: a random scale may be a NaN, whose payload a conversion
/// need not keep.
struct Streamed {
    source: &'static str,
    packet: usize,
    f16: &'static [usize],
    e4m3: &'static [usize],
}

/// The formats served catalog models store routed experts in (Q4_K, Q5_K,
/// Q6_K, Q8_0 and Q5_1 GGUF variants, NVFP4, IQ2_XXS), IQ2_XS, and MXFP4,
/// the withheld DeepSeek V4.1's (its E8M0 scale moves bit for bit): each
/// must have a host conversion into the resident layout that the device
/// repack matches.
const STREAMED: [Streamed; 9] = [
    Streamed { source: "gguf_q4_k", packet: 144, f16: &[0, 2], e4m3: &[] },
    Streamed { source: "gguf_q5_k", packet: 176, f16: &[0, 2], e4m3: &[] },
    Streamed { source: "gguf_q6_k", packet: 210, f16: &[208], e4m3: &[] },
    Streamed { source: "gguf_q8_0", packet: 34, f16: &[0], e4m3: &[] },
    Streamed { source: "gguf_q5_1", packet: 24, f16: &[0, 2], e4m3: &[] },
    Streamed { source: "gguf_nvfp4", packet: 36, f16: &[], e4m3: &[0, 1, 2, 3] },
    Streamed { source: "gguf_iq2_xxs", packet: 66, f16: &[0], e4m3: &[] },
    Streamed { source: "gguf_iq2_xs", packet: 74, f16: &[0], e4m3: &[] },
    Streamed { source: "gguf_mxfp4", packet: 17, f16: &[], e4m3: &[] },
];

impl Streamed {
    /// `packets` random packets, their scales finite and in range.
    fn record(&self, packets: usize, rng: &mut Rng) -> Vec<u8> {
        let mut bytes = (0..packets * self.packet).map(|_| rng.byte()).collect::<Vec<_>>();
        for packet in bytes.chunks_exact_mut(self.packet) {
            for &at in self.f16 {
                let scale = seismic_lang::registry::f16_bits(rng.uniform(1e-4, 1e-1));
                packet[at..at + 2].copy_from_slice(&scale.to_le_bytes());
            }
            for &at in self.e4m3 {
                // Exponent 1..=14, any mantissa: normal, never the NaN 0x7f.
                packet[at] = ((1 + rng.byte() % 14) << 3) | (rng.byte() & 7);
            }
        }
        bytes
    }
}

#[test]
fn host_landing_conversions_equal_the_device_repack() {
    for device in seismic_native_tests::devices(&[seismic::BackendName::Metal, seismic::BackendName::Cuda, seismic::BackendName::Vulkan]) {
        conversions_equal_on(&device);
    }
}

fn conversions_equal_on(device: &Device) {
    let charges = seismic::Charges::tally(device);
    let layout = device.backend().resident_layout();
    let mut compared = Vec::new();
    let mut unreferenced = Vec::new();
    for conversion in seismic::cpu::repack::conversions() {
        let Some(streamed) = STREAMED.iter().find(|streamed| streamed.source == conversion.source()) else {
            continue;
        };
        let (Some(source), Some(target)) = (Element::named(conversion.source()), Element::named(conversion.target())) else {
            continue;
        };
        if target.layout() != layout {
            continue;
        }
        let entry = repack_weight::native_entry_with(repack_weight::Elements { E: source, U: target });
        let Ok(specialization) = declared::declared(device, &entry, |name| panic!("unexpected static {name}"), &[]) else {
            unreferenced.push(conversion.source());
            continue;
        };
        let Ok(kernel) = entry.prepare(device, &specialization) else {
            unreferenced.push(conversion.source());
            continue;
        };
        for [rows, k] in MATRICES {
            if k % conversion.group() != 0 {
                continue;
            }
            let form = format!("{:?}: {} -> {} [{rows}, {k}]", device.backend(), conversion.source(), conversion.target());
            let mut rng = Rng::new(0x5eed ^ (rows * k) as u64);
            assert_eq!(conversion.source_bytes(1, conversion.group()), streamed.packet, "{form}: packet bytes");
            let stored = streamed.record(rows * k / conversion.group(), &mut rng);
            // The host's, as a landing converts a stored record.
            let row = conversion.stored_row_bytes(k).unwrap_or_else(|| panic!("{form}: the target holds no such row"));
            let mut host = vec![0u8; rows.next_multiple_of(conversion.tile()) * row];
            let tiles = std::num::NonZeroUsize::new((CONVERSION_PIECE / conversion.source_bytes(conversion.tile(), k)).max(1)).unwrap();
            for (from, to) in conversion.pieces(k, rows, tiles).unwrap() {
                conversion.piece(k, rows, from, &stored, &mut host[to]).unwrap_or_else(|| panic!("{form}: a piece did not convert"));
            }
            // The device's.
            let tensor = seismic::Tensor::from_host(&charges, source, &[1, rows as u64, k as u64], &stored).unwrap();
            let device_bytes = kernel.call(&charges, repack_weight::Args { source: &tensor }).unwrap().value.read_to_host().unwrap();
            assert_eq!(device_bytes.len(), host.len(), "{form}: record bytes");
            if let Some(first) = device_bytes.iter().zip(&host).position(|(device, host)| device != host) {
                let differing = device_bytes.iter().zip(&host).filter(|(device, host)| device != host).count();
                panic!("{form}: {differing} of {} bytes differ, the first at {first} (row {})", host.len(), first / row);
            }
        }
        compared.push(conversion.source());
    }
    eprintln!("{:?}: host conversions equal the device repack for {compared:?}; no device repack for {unreferenced:?}", device.backend());
    assert!(unreferenced.is_empty(), "{:?}: no device repack to compare for {unreferenced:?}", device.backend());
    let uncovered = STREAMED.iter().map(|streamed| streamed.source).filter(|source| !compared.contains(source)).collect::<Vec<_>>();
    assert!(uncovered.is_empty(), "{:?}: no host and device repack compared for streamed formats {uncovered:?}", device.backend());
}

/// Explicit `@mma16` NVFP4 W4A4 (`fp4_mma = true`) and W4A16 (`fp4_mma = false`)
/// parity against host repack on a tagged, nonuniform `N = 16, K = 64` tile
/// across every GPU backend admitting `@mma16` `repack_weight` (including Metal,
/// whose default resident layout is `rows32`).
#[test]
fn fp4_mma16_device_repack_equals_host_across_backends() {
    let streamed = STREAMED.iter().find(|s| s.source == "gguf_nvfp4").unwrap();
    let source = Element::named("gguf_nvfp4").unwrap();
    let (rows, k) = (16usize, 64usize);
    for device in seismic_native_tests::devices(&[seismic::BackendName::Metal, seismic::BackendName::Cuda]) {
        let charges = seismic::Charges::tally(&device);
        for target_name in ["nvfp4g16a4f@mma16", "nvfp4g16@mma16"] {
            let target = Element::named(target_name).unwrap();
            let conversion = seismic::cpu::repack::conversions()
                .find(|c| c.source() == "gguf_nvfp4" && c.target() == target_name)
                .unwrap_or_else(|| panic!("missing host conversion gguf_nvfp4 -> {target_name}"));
            let entry = repack_weight::native_entry_with(repack_weight::Elements { E: source, U: target });
            let specialization = declared::declared(&device, &entry, |name| panic!("unexpected static {name}"), &[]).unwrap();
            let kernel = entry.prepare(&device, &specialization).unwrap();
            let mut rng = Rng::new(0x4f50_4d4d ^ target_name.len() as u64);
            let stored = streamed.record(rows * k / conversion.group(), &mut rng);
            let row = conversion.stored_row_bytes(k).unwrap();
            let mut host = vec![0u8; rows.next_multiple_of(conversion.tile()) * row];
            let tiles = std::num::NonZeroUsize::new(1).unwrap();
            for (from, to) in conversion.pieces(k, rows, tiles).unwrap() {
                conversion.piece(k, rows, from, &stored, &mut host[to]).unwrap();
            }
            let tensor = seismic::Tensor::from_host(&charges, source, &[1, rows as u64, k as u64], &stored).unwrap();
            let device_bytes = kernel.call(&charges, repack_weight::Args { source: &tensor }).unwrap().value.read_to_host().unwrap();
            assert_eq!(device_bytes, host, "{:?}: gguf_nvfp4 -> {target_name} [16, 64] mismatch", device.backend());
        }
    }
}

#[test]
fn elastic_all_device_repack_equals_host_across_backends() {
    let cases = [
        ("gguf_elastic_1", "el4p1"),
        ("gguf_elastic_2", "el4p2"),
        ("gguf_elastic_3", "el4p3"),
        ("gguf_elastic_4", "el4p4"),
        ("gguf_elastic_5", "el5"),
        ("gguf_elastic_6", "el6"),
        ("gguf_elastic_7", "el7"),
        ("gguf_elastic_8", "el8"),
        ("gguf_elastic_6_legacy", "el6_legacy"),
        ("gguf_elastic_8_legacy", "el8_legacy"),
    ];
    for device in seismic_native_tests::devices(&[
        seismic::BackendName::Metal,
        seismic::BackendName::Cuda,
        seismic::BackendName::Vulkan,
    ]) {
        let charges = seismic::Charges::tally(&device);
        let layout = device.backend().resident_layout();
        for (src_name, dst_base) in cases {
            let source = Element::named(src_name).unwrap();
            let target = Element::stored(dst_base, layout).unwrap();
            let shape = [1u64, 17, 512];
            let length = source.canonical_byte_len(&shape).unwrap();
            let bytes = target
                .repack_source(
                    source,
                    &shape,
                    (0..length)
                        .map(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
                        .collect(),
                )
                .unwrap();
            let expected = target.repack_host(source, &shape, &bytes).unwrap();
            let entry = repack_weight::native_entry_with(repack_weight::Elements { E: source, U: target });
            let spec = declared::declared(&device, &entry, |name| panic!("unexpected static {name}"), &[]).unwrap();
            let kernel = entry.prepare(&device, &spec).unwrap();
            let tensor = seismic::Tensor::from_host(&charges, source, &shape, &bytes).unwrap();
            let got = kernel
                .call(&charges, repack_weight::Args { source: &tensor })
                .unwrap()
                .value
                .read_to_host()
                .unwrap();
            if got != expected {
                let first = got.iter().zip(&expected).position(|(a, b)| a != b).unwrap();
                let count = got.iter().zip(&expected).filter(|(a, b)| a != b).count();
                panic!(
                    "{:?} {src_name} -> {}: {count}/{} bytes differ, first at byte {first} (got={:#04x}, want={:#04x})",
                    device.backend(),
                    target.name(),
                    expected.len(),
                    got[first],
                    expected[first],
                );
            }
        }
    }
}
