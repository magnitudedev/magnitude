// Shared fixtures of the bank-version mixer entry tests (`short_conv.rs`,
// `state_space.rs`): slots over bank versions, deterministic values, device
// discovery over every backend, host and slab-stored device tensors, and the
// portable-body interpreter.

#![allow(dead_code)]

use seismic::{BackendName, Device, Element, SlabRegion, SlabTensor, Tensor};

pub const SENTINEL: f32 = 7.25;

/// One slot: its rows, published prefix, the version it reads (accepted bank
/// and its tape rows) and its successor bank.
#[derive(Clone, Copy, Debug)]
pub struct SlotCase {
    pub rows: usize,
    pub stop: usize,
    pub previous: usize,
    pub following: usize,
    pub taped: usize,
}

/// A slot reading bank `previous` with no tape rows.
pub fn slot(rows: usize, stop: usize, previous: usize, following: usize) -> SlotCase {
    SlotCase {
        rows,
        stop,
        previous,
        following,
        taped: 0,
    }
}

/// A slot reading version (`previous`, `taped`).
pub fn version(
    rows: usize,
    stop: usize,
    previous: usize,
    following: usize,
    taped: usize,
) -> SlotCase {
    SlotCase {
        rows,
        stop,
        previous,
        following,
        taped,
    }
}

/// The `segments` rows of `slots` packed from row 0, one pair per slot.
pub fn segments(slots: &[SlotCase], rows: usize) -> Vec<i32> {
    let mut segments = Vec::new();
    let mut row = 0;
    for slot in slots {
        segments.extend([row as i32, (row + slot.rows) as i32]);
        row += slot.rows;
    }
    assert!(row <= rows);
    segments
}

/// The first row of every slot.
pub fn firsts(slots: &[SlotCase]) -> Vec<usize> {
    let mut first = 0;
    slots
        .iter()
        .map(|slot| {
            let at = first;
            first += slot.rows;
            at
        })
        .collect()
}

pub struct Random(pub u64);

impl Random {
    /// Uniform in [-1, 1).
    pub fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

pub fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// Every backend the host has, or a requested one alone
/// ([`seismic_native_tests::devices`]).
pub fn devices() -> Vec<Device> {
    use BackendName::{Cpu, Cuda, Metal, Vulkan};
    seismic_native_tests::devices(&[Metal, Cuda, Vulkan, Cpu])
}

pub fn is_cpu(device: &Device) -> bool {
    device.backend() == BackendName::Cpu
}

pub fn bytes(element: Element, values: &[f32]) -> Vec<u8> {
    if element == Element::bf16() {
        values
            .iter()
            .flat_map(|value| ((bf16_round(*value).to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    } else {
        // 32-bit words (`u32`, `i32`) travel as the bits of their f32 values.
        assert!([Element::f32(), Element::u32(), Element::i32()].contains(&element));
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }
}

pub fn tensor(device: &Device, element: Element, shape: &[u64], values: &[f32]) -> Tensor {
    let charges = seismic::Charges::tally(device);
    Tensor::from_host(&charges, element, shape, &bytes(element, values)).unwrap()
}

pub fn ints(device: &Device, shape: &[u64], values: &[i32]) -> Tensor {
    let charges = seismic::Charges::tally(device);
    Tensor::from_host(
        &charges,
        Element::i32(),
        shape,
        &values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

pub fn read(tensor: &Tensor) -> Vec<f32> {
    let bytes = tensor.read_to_host().unwrap();
    if tensor.element() == Element::bf16() {
        bytes
            .chunks_exact(2)
            .map(|word| {
                f32::from_bits(u32::from(u16::from_le_bytes(word.try_into().unwrap())) << 16)
            })
            .collect()
    } else {
        bytes
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
            .collect()
    }
}

/// The slot control tensors of an entry.
pub struct SlotTensors {
    pub segments: Tensor,
    pub stop: Tensor,
    pub previous: Tensor,
    pub previous_tape: Tensor,
    pub following: Tensor,
}

impl SlotTensors {
    pub fn new(device: &Device, slots: &[SlotCase], rows: usize) -> Self {
        Self::padded(device, slots, rows, slots.len())
    }

    /// Pad with empty segments at the end of the active rows. Each destination
    /// stays distinct and in the existing bank arena. Empty slots must leave
    /// its sentinel bytes unchanged even though the source is the zero bank.
    pub fn padded(device: &Device, slots: &[SlotCase], rows: usize, padded_slots: usize) -> Self {
        assert!(padded_slots >= slots.len());
        let mut controls = slots.to_vec();
        for bank in 1.. {
            if controls.len() == padded_slots {
                break;
            }
            if !slots
                .iter()
                .any(|s| s.previous == bank || s.following == bank)
            {
                controls.push(slot(0, 0, 0, bank));
            }
        }
        let mut row = 0u32;
        let mut packed = Vec::with_capacity(controls.len() * 8);
        for s in &controls {
            packed.extend(row.to_le_bytes());
            row += u32::try_from(s.rows).unwrap();
            packed.extend(row.to_le_bytes());
        }
        assert!(row as usize <= rows);
        let shape = [controls.len() as u64];
        let charges = seismic::Charges::tally(device);
        let indices = |value: fn(&SlotCase) -> usize| {
            let words = controls
                .iter()
                .flat_map(|s| u32::try_from(value(s)).unwrap().to_le_bytes())
                .collect::<Vec<_>>();
            Tensor::from_host(&charges, Element::u32(), &shape, &words).unwrap()
        };
        Self {
            segments: Tensor::from_host(&charges, Element::u64(), &shape, &packed).unwrap(),
            stop: indices(|s| s.stop),
            previous: indices(|s| s.previous),
            previous_tape: indices(|s| s.taped),
            following: indices(|s| s.following),
        }
    }
}

/// One bank arena: its element, the shape of one bank, and every bank's
/// values (banks × bank elements).
pub struct Arena<'a> {
    pub element: Element,
    pub bank_shape: Vec<u64>,
    pub values: &'a [f32],
}

/// Bank arenas stored in slabs of `slab_banks` banks, in one slab tensor
/// (one region per arena). With `reuse`, slab 1 is freed and its index
/// reused, so bank placement skips a released slot as it does after
/// compaction. Returns the slab tensor (kept alive by the caller) and each
/// arena's logical tensor.
pub fn slab_arenas(
    device: &Device,
    banks: usize,
    slab_banks: u64,
    arenas: &[Arena],
    reuse: bool,
) -> (SlabTensor, Vec<Tensor>) {
    let regions = arenas
        .iter()
        .map(|arena| SlabRegion {
            element: arena.element,
            row_shape: arena.bank_shape.clone(),
        })
        .collect::<Vec<_>>();
    let slabs = crate::common::slab_tensor(device, slab_banks, banks as u64, &regions);
    let count = (banks as u64).div_ceil(slab_banks);
    for slab in 0..count {
        assert_eq!(
            slabs.add_slab(seismic::SlabFill::Zeroed).unwrap(),
            slab as usize
        );
    }
    if reuse {
        assert!(count >= 3);
        slabs.free_slab(1).unwrap();
        assert_eq!(slabs.add_slab(seismic::SlabFill::Zeroed).unwrap(), 1);
    }
    for (region, arena) in arenas.iter().enumerate() {
        let contents = bytes(arena.element, arena.values);
        let row_bytes = contents.len() / banks;
        for slab in 0..count {
            let start = slab * slab_banks;
            let rows = slab_banks.min(banks as u64 - start);
            slabs
                .region_rows(region, start, rows)
                .unwrap()
                .write_from_host(
                    &contents[start as usize * row_bytes..(start + rows) as usize * row_bytes],
                )
                .unwrap();
        }
    }
    let logical = (0..arenas.len())
        .map(|region| slabs.logical_region(region).unwrap())
        .collect();
    (slabs, logical)
}

/// The largest absolute difference relative to the reference's RMS.
pub fn relative_max(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let scale = (expected.iter().map(|v| (*v as f64).powi(2)).sum::<f64>()
        / expected.len().max(1) as f64)
        .sqrt()
        .max(1e-12);
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| {
            assert!(a.is_finite(), "non-finite output");
            (*a as f64 - *e as f64).abs() / scale
        })
        .fold(0.0, f64::max)
}

pub fn same_bits(actual: &[f32], expected: &[f32]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, e)| a.to_bits() == e.to_bits())
}

/// The index of the first differing element, for messages.
pub fn first_difference(actual: &[f32], expected: &[f32]) -> Option<(usize, f32, f32)> {
    actual
        .iter()
        .zip(expected)
        .enumerate()
        .find(|(_, (a, e))| a.to_bits() != e.to_bits())
        .map(|(index, (a, e))| (index, *a, *e))
}
