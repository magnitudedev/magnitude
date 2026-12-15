//! Routed experts. Every fixture calls the checked entry with its public specification.
//! The independent references cover ordering, arithmetic, placement and lifetime.
#![allow(clippy::disallowed_methods, reason = "host references run in parallel")]
#[path = "common/bound.rs"]
mod bound;
#[path = "routed/decode.rs"]
mod decode;
#[path = "routed/experts.rs"]
mod experts;
#[path = "routed/group.rs"]
mod group;
#[path = "common/grouped.rs"]
mod grouped;
mod operands;
#[path = "routed/routing.rs"]
mod routing;
#[path = "routed/streaming.rs"]
mod streaming;
#[path = "common/tensors.rs"]
mod tensors;

use registry::bf16_round;
use seismic::{kernel::CertifiedTensor, Device, Element, PrecisionContract, Tensor};
use seismic_lang::interp::TensorData;
use seismic_lang::{registry, types::DType};
use tensors::{f32_tensor, i32_tensor, read_f32, read_i32, read_u32, u32_tensor};

use tensors::pattern;

#[path = "common/numerical.rs"]
mod numerical;
use numerical::numerical_device;

fn expert_scales(experts: usize) -> Vec<f32> {
    const SCALES: [f32; 4] = [0.4125, 0.7312, 1.3688, 0.2075];
    (0..experts)
        .map(|expert| SCALES[expert % 4] * (1.0 + 0.01 * (expert / 4) as f32))
        .collect()
}

/// The blocks B of `tile` rows that hold `choices` grouped choices when at
/// most `receivers` experts receive one (`routed_group`): a block per
/// `tile` choices, plus one partial block per receiving expert. The
/// executor's bound takes min(E, choices) receivers; E receivers pads for
/// every expert.
fn group_blocks(choices: u64, receivers: u64, tile: u64) -> u64 {
    (choices + receivers * (tile - 1)).div_ceil(tile)
}
fn parallel<T: Send>(count: usize, item: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(count);
    let mut items = std::thread::scope(|scope| {
        let work = || {
            let mut taken = Vec::new();
            loop {
                let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if index >= count {
                    return taken;
                }
                taken.push((index, item(index)));
            }
        };
        let workers = (0..workers).map(|_| scope.spawn(work)).collect::<Vec<_>>();
        workers
            .into_iter()
            .flat_map(|worker| {
                worker
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect::<Vec<_>>()
    });
    items.sort_unstable_by_key(|(index, _)| *index);
    items.into_iter().map(|(_, item)| item).collect()
}
fn dot(x: &[f32], w: &[f32]) -> f32 {
    x.iter().zip(w).fold(0.0f32, |acc, (x, w)| x.mul_add(*w, acc))
}
fn assert_near(name: &str, actual: &[f32], expected: &[f32], relative: f32, absolute_fraction: f32) {
    assert_eq!(actual.len(), expected.len(), "{name} length");
    let scale = expected.iter().fold(0.0f32, |max, value| max.max(value.abs()));
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= relative * expected.abs() + absolute_fraction * scale,
            "{name}[{index}]: native {actual}, reference {expected} (scale {scale})"
        );
    }
}
/// The resident row layout of the device's backend.
fn resident_layout(device: &seismic::Device) -> registry::Layout {
    device.backend().resident_layout()
}

/// A weight of `representation` in the device's resident row layout with
/// pseudo-random planes, and its decoded values (the registry's reference
/// recipe).
fn packed_weight(
    device: &seismic::Device,
    representation: &str,
    shape: &[u64],
    seed: u32,
) -> (seismic::Tensor, Vec<f32>) {
    let (element, bytes, values) = packed_planes(device, representation, shape, seed);
    (
        seismic::Tensor::from_host(&seismic::Charges::tally(device), element, shape, &bytes).unwrap(),
        values,
    )
}
type Planes = (seismic::Element, Vec<u8>, Vec<f32>);

/// The resident element, layout bytes and decoded values of a
/// `representation` weight of `shape` with pseudo-random planes. Decoding
/// through the reference recipe is slow in a test build, so every device and
/// test shares one decoding of the packets, and every device and test of one
/// resident layout one placement of them.
fn packed_planes(device: &seismic::Device, representation: &str, shape: &[u64], seed: u32) -> Planes {
    type Key = (String, Vec<u64>, u32);
    static DECODED: std::sync::Mutex<Vec<(Key, Packets)>> = std::sync::Mutex::new(Vec::new());
    let key = (representation.to_owned(), shape.to_vec(), seed);
    let layout = resident_layout(device);
    let mut decoded = DECODED.lock().unwrap();
    let index = match decoded.iter().position(|(known, _)| *known == key) {
        Some(index) => index,
        None => {
            decoded.push((key, Packets::decoded(representation, shape, seed)));
            decoded.len() - 1
        }
    };
    let packets = &mut decoded[index].1;
    let rows_id = registry::storage(representation, layout).unwrap();
    let registry::RepresentationKind::PackedRows(rows) = &registry::representation_info(rows_id).kind else {
        panic!("{representation} resident storage is a row layout")
    };
    let placed = match packets.placed.iter().find(|(known, _)| *known == layout) {
        Some((_, placed)) => placed.clone(),
        None => {
            let placed = rows.place(shape, &packets.bytes);
            packets.placed.push((layout, placed.clone()));
            placed
        }
    };
    let element = seismic::Element::named(registry::representation_info(rows_id).name).unwrap();
    (element, placed, packets.values.clone())
}

/// A packed weight's pseudo-random packets, their decoded values, and their
/// placements in the resident layouts asked for so far.
struct Packets {
    bytes: Vec<u8>,
    values: Vec<f32>,
    placed: Vec<(registry::Layout, Vec<u8>)>,
}

impl Packets {
    /// The packets of a `representation` weight of `shape` from `seed`,
    /// decoded in the packet layout, whose values every row layout's
    /// placement keeps: each packet row decodes on its own, across the
    /// host's cores.
    fn decoded(representation: &str, shape: &[u64], seed: u32) -> Self {
        let packet_id = registry::storage(representation, registry::Layout::Packet).unwrap();
        let registry::RepresentationKind::Packed(packet) = &registry::representation_info(packet_id).kind
        else {
            panic!("{representation} is packed")
        };
        let mut bytes = random_packets(packet, shape, seed);
        // Keep E4M3 finite before either decoding or device placement.
        if representation == "mxfp8g32a8" {
            for byte in &mut bytes {
                if *byte & 127 == 127 {
                    *byte = 0;
                }
            }
        }
        let (&last, leading) = shape.split_last().unwrap();
        let row_bytes = bytes.len() / leading.iter().product::<u64>() as usize;
        let values = parallel(bytes.len() / row_bytes, |row| {
            TensorData::encoded(
                packet_id,
                vec![1, last as usize],
                bytes[row * row_bytes..(row + 1) * row_bytes].to_vec(),
            )
            .unwrap()
            .values()
            .unwrap()
        })
        .into_iter()
        .flatten()
        .map(|value| value as f32)
        .collect();
        Self {
            bytes,
            values,
            placed: Vec::new(),
        }
    }
}

/// Pseudo-random packets of a weight of `shape` in `packet`'s form, with
/// GGUF-like scale magnitudes.
fn random_packets(packet: &registry::PackedPacketLayout, shape: &[u64], seed: u32) -> Vec<u8> {
    let (last, leading) = shape.split_last().unwrap();
    let packets = leading.iter().product::<u64>() * last.div_ceil(u64::from(packet.group));
    let size = packet.packet_size as usize;
    let mut bytes = vec![0u8; packets as usize * size];
    let noise = pattern(bytes.len(), seed, 1.0);
    for (index, packet_bytes) in bytes.chunks_exact_mut(size).enumerate() {
        for plane in &packet.planes {
            let start = plane.offset as usize;
            let end = start + plane.bytes_per_group as usize;
            if plane.storage_dtype == DType::F16 {
                for (field, pair) in packet_bytes[start..end].chunks_exact_mut(2).enumerate() {
                    let unit = noise[(index * size + start + 2 * field) % noise.len()].abs();
                    // GGUF-like magnitudes: decoded weights of order 0.01-0.3.
                    let factor = (1.0 + 3.0 * unit) / 4096.0;
                    pair.copy_from_slice(&registry::f16_bits(factor).to_le_bytes());
                }
            } else if plane.storage_dtype == DType::F32 {
                for (field, word) in packet_bytes[start..end].chunks_exact_mut(4).enumerate() {
                    let unit = noise[(index * size + start + 4 * field) % noise.len()].abs();
                    word.copy_from_slice(&((1.0 + 3.0 * unit) / 4096.0).to_le_bytes());
                }
            } else if plane.name == "block_scale" {
                // Floating scale codes of GGUF-like magnitudes: E8M0 2^-10 ..
                // 2^-7, UE4M3 2^-6 .. 2^-4 with every mantissa.
                for (offset, byte) in packet_bytes[start..end].iter_mut().enumerate() {
                    let unit = noise[(index * size + start + offset) % noise.len()].abs();
                    let code = (unit * 32.0) as u8 % 32;
                    *byte = match plane.encoding {
                        registry::PlaneEncoding::FloatCode {
                            format: registry::FloatCodeFormat::E8M0,
                        } => 117 + code % 4,
                        _ => (1 + code / 8) << 3 | code % 8,
                    };
                }
            } else {
                for (offset, byte) in packet_bytes[start..end].iter_mut().enumerate() {
                    let unit = noise[(index * size + start + offset) % noise.len()];
                    *byte = ((unit + 1.0) * 127.5) as u8;
                }
            }
        }
    }
    bytes
}
/// A dense bf16 weight of `shape` with pseudo-random values of GGUF-like
/// magnitude, and its values.
fn bf16_weight(device: &seismic::Device, shape: &[u64], seed: u32) -> (seismic::Tensor, Vec<f32>) {
    let count = shape.iter().product::<u64>() as usize;
    let values = pattern(count, seed, 0.1)
        .into_iter()
        .map(bf16_round)
        .collect::<Vec<_>>();
    (bf16_tensor(device, shape, &values), values)
}

fn bf16_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    tensors::tensor(device, seismic_lang::types::DType::BF16, shape, values)
}
fn read_bf16(t: &Tensor) -> Vec<f32> {
    tensors::read_floats(seismic_lang::types::DType::BF16, t)
}
fn poison(device: &Device, shape: &[u64]) -> Tensor {
    f32_tensor(
        device,
        shape,
        &vec![f32::NAN; shape.iter().product::<u64>() as usize],
    )
}
