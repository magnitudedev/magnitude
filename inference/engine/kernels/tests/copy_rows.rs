mod common;
#[path = "common/evaluate.rs"]
mod evaluate;

use magnitude_kernels::entries::copy_rows;
use seismic::kernel::CertifiedTensor;
use seismic_lang::reference_math::conversion::canonical_nan;
use seismic_lang::types::DType;

fn slabbed_rows(
    device: &seismic::Device,
    element: seismic::Element,
    rows: u64,
    row_shape: &[u64],
    bytes: &[u8],
    slab_rows: u64,
) -> seismic::SlabTensor {
    let slabs = crate::common::slab_tensor(
        device,
        slab_rows,
        rows,
        &[seismic::SlabRegion {
            element,
            row_shape: row_shape.to_vec(),
        }],
    );
    let row_bytes = bytes.len() / rows as usize;
    for index in 0..rows.div_ceil(slab_rows) {
        slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
        let start = index * slab_rows;
        let count = slab_rows.min(rows - start);
        slabs
            .region_rows(0, start, count)
            .unwrap()
            .write_from_host(
                &bytes[start as usize * row_bytes..(start + count) as usize * row_bytes],
            )
            .unwrap();
    }
    slabs
}

#[test]
fn portable_copy_moves_only_the_indexed_dense_rows() {
    use evaluate::*;
    let data = portable::<copy_rows::Entry>(
        &spec(seismic::Element::u32()),
        &[("N", 4), ("T", 4), ("KV", 2), ("W", 3)],
        vec![
            ("rows", unsigned([4, 2, 3], &(0..24).collect::<Vec<_>>())),
            // Either missing endpoint suppresses the entire row transfer.
            ("from", signed([4], &[3, 1, -1, 0])),
            ("to", signed([4], &[0, 2, 1, -1])),
            ("slab_rows", u32_arg(2)),
        ],
        &["rows"],
    );
    let data = read_words(&data["rows"]);
    assert_eq!(&data[0..6], &[18, 19, 20, 21, 22, 23]);
    assert_eq!(&data[6..12], &[6, 7, 8, 9, 10, 11]);
    assert_eq!(&data[12..18], &[6, 7, 8, 9, 10, 11]);
    assert_eq!(&data[18..24], &[18, 19, 20, 21, 22, 23]);
}

fn spec(a: seismic::Element) -> copy_rows::Spec {
    copy_rows::Spec {
        a,
        precision: Default::default(),
    }
}

#[test]
fn generated_surface_exposes_dense_plane_bindings() {
    use seismic::kernel::KernelEntry;
    assert_eq!(copy_rows::Entry::ENTRY_NAME, "copy_rows");
    assert_eq!(
        copy_rows::Entry::encode_spec(&spec(seismic::Element::u32())).reprs["A"],
        seismic::Element::u32().id()
    );
}

#[test]
fn native_copies_indexed_word_plane_rows_bit_exactly_on_every_device() {
    for device in seismic_native_tests::devices(&[
        seismic::BackendName::Metal,
        seismic::BackendName::Cuda,
        seismic::BackendName::Vulkan,
        seismic::BackendName::Cpu,
    ]) {
        copy_word_plane_rows(&device);
    }
}

fn copy_word_plane_rows(device: &seismic::Device) {
    let charges = seismic::Charges::tally(device);
    let element = seismic::Element::u32();
    let source = (0_u32..24).collect::<Vec<_>>();
    let source_bytes = source
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let indices = |values: &[i32]| {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let rows = slabbed_rows(device, element, 4, &[2, 3], &source_bytes, 2);
    let mut rows_region = rows.logical_region(0).unwrap();
    let from =
        seismic::Tensor::from_host(&charges, seismic::Element::i32(), &[2], &indices(&[3, 1]))
            .unwrap();
    let to = seismic::Tensor::from_host(&charges, seismic::Element::i32(), &[2], &indices(&[0, 2]))
        .unwrap();
    device
        .prepare_kernel::<copy_rows::Entry>(&spec(element))
        .unwrap()
        .dispatch_in_place(&copy_rows::Args {
            rows: &mut rows_region,
            from: CertifiedTensor::host(&from),
            to: CertifiedTensor::host(&to),
            slab_rows: 2,
        })
        .unwrap();
    let actual = rows_region
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(&actual[0..6], &source[18..24], "{:?}", device.backend());
    assert_eq!(&actual[6..12], &source[6..12], "{:?}", device.backend());
    assert_eq!(&actual[12..18], &source[6..12], "{:?}", device.backend());
    assert_eq!(&actual[18..24], &source[18..24], "{:?}", device.backend());
}

/// The host's GPU (Metal on macOS, else Vulkan when present), then the CPU;
/// a requested backend among them alone
/// ([`seismic_native_tests::first_and_cpu`]).
fn devices() -> Vec<seismic::Device> {
    use seismic::BackendName::{Cpu, Metal, Vulkan};
    let gpu = if cfg!(target_os = "macos") {
        Metal
    } else {
        Vulkan
    };
    seismic_native_tests::first_and_cpu(&[gpu], &[gpu, Cpu])
}

fn assert_native_two_byte_plane_copy(
    device: &seismic::Device,
    element: seismic::Element,
    source: &[u16],
) {
    let charges = seismic::Charges::tally(device);
    let source_bytes = source
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let indices = |values: &[i32]| {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let rows = slabbed_rows(device, element, 4, &[2, 3], &source_bytes, 2);
    let mut rows_region = rows.logical_region(0).unwrap();
    let from =
        seismic::Tensor::from_host(&charges, seismic::Element::i32(), &[2], &indices(&[3, 1]))
            .unwrap();
    let to = seismic::Tensor::from_host(&charges, seismic::Element::i32(), &[2], &indices(&[0, 2]))
        .unwrap();

    device
        .prepare_kernel::<copy_rows::Entry>(&spec(element))
        .unwrap()
        .dispatch_in_place(&copy_rows::Args {
            rows: &mut rows_region,
            from: CertifiedTensor::host(&from),
            to: CertifiedTensor::host(&to),
            slab_rows: 2,
        })
        .unwrap();

    let actual = rows_region
        .read_to_host()
        .unwrap()
        .chunks_exact(2)
        .map(|bytes| u16::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    // The source as it reads out of the engine: a NaN is the registry's one NaN.
    let (infinity, dtype) = if element == seismic::Element::f16() {
        (0x7c00, DType::F16)
    } else {
        (0x7f80, DType::BF16)
    };
    let nan = canonical_nan(dtype) as u16;
    let source = source
        .iter()
        .map(|&bits| if bits & 0x7fff > infinity { nan } else { bits })
        .collect::<Vec<u16>>();
    assert_eq!(&actual[0..6], &source[18..24], "{:?}", device.backend());
    assert_eq!(&actual[6..12], &source[6..12], "{:?}", device.backend());
    assert_eq!(&actual[12..18], &source[6..12], "{:?}", device.backend());
    assert_eq!(&actual[18..24], &source[18..24], "{:?}", device.backend());
}

/// Each indexed F16 and BF16 row lands at its destination with every value
/// it held (infinities and signed zero included), the other rows keep theirs,
/// and a NaN reads out as the registry's one NaN. Read from the host, a bit
/// move and a store of the widened value agree on every non-NaN value, so this
/// checks where rows land and that no value changes, not that the copy moves
/// bits.
#[test]
fn native_copies_f16_and_bf16_plane_rows_value_exactly() {
    for device in devices() {
        native_copies_f16_and_bf16_plane_rows_value_exactly_on(&device);
    }
}

fn native_copies_f16_and_bf16_plane_rows_value_exactly_on(device: &seismic::Device) {
    // NaNs, infinities, signed zero and ordinary values.
    let f16 = [
        0x0000, 0x8000, 0x3c00, 0xbc00, 0x7c00, 0xfc00, 0x7e01, 0x3555, 0x0400, 0x7bff, 0x1234,
        0xabcd, 0x0101, 0x0202, 0x0303, 0x0404, 0x0505, 0x0606, 0x0707, 0x0808, 0x0909, 0x0a0a,
        0x0b0b, 0x0c0c,
    ];
    let bf16 = [
        0x0000, 0x8000, 0x3f80, 0xbf80, 0x7f80, 0xff80, 0x7fc1, 0x3eaa, 0x0080, 0x7f7f, 0x1234,
        0xabcd, 0x1010, 0x2020, 0x3030, 0x4040, 0x5050, 0x6060, 0x7070, 0x8080, 0x9090, 0xa0a0,
        0xb0b0, 0xc0c0,
    ];
    assert_native_two_byte_plane_copy(device, seismic::Element::f16(), &f16);
    assert_native_two_byte_plane_copy(device, seismic::Element::bf16(), &bf16);
}

#[test]
fn native_copy_across_slab_boundary() {
    for device in devices() {
        native_copy_across_slab_boundary_on(&device);
    }
}

fn native_copy_across_slab_boundary_on(device: &seismic::Device) {
    let charges = seismic::Charges::tally(device);
    let element = seismic::Element::u32();
    let words = |values: &[u32]| {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let rows = slabbed_rows(
        device,
        element,
        3,
        &[1, 4],
        &words(&[2, 3, 5, 7, 99, 99, 99, 99, 99, 99, 99, 99]),
        2,
    );
    let mut rows_region = rows.logical_region(0).unwrap();
    let from = seismic::Tensor::from_host(
        &charges,
        seismic::Element::i32(),
        &[1],
        &0_i32.to_le_bytes(),
    )
    .unwrap();
    let to = seismic::Tensor::from_host(
        &charges,
        seismic::Element::i32(),
        &[1],
        &2_i32.to_le_bytes(),
    )
    .unwrap();
    device
        .prepare_kernel::<copy_rows::Entry>(&spec(element))
        .unwrap()
        .dispatch_in_place(&copy_rows::Args {
            rows: &mut rows_region,
            from: CertifiedTensor::host(&from),
            to: CertifiedTensor::host(&to),
            slab_rows: 2,
        })
        .unwrap();
    let actual = rows_region
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(&actual[0..4], &[2, 3, 5, 7], "{:?}", device.backend());
    assert_eq!(&actual[4..8], &[99; 4], "{:?}", device.backend());
    assert_eq!(&actual[8..12], &[2, 3, 5, 7], "{:?}", device.backend());
}
