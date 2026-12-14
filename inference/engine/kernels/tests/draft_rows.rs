//! `draft_rows` on every device the host has (each accelerator and the CPU),
//! over its resident layout (Metal `rows32`, Vulkan and CPU `rows16`, CUDA
//! `mma16`): the embedding table and the combine weight are GGUF packets
//! repacked to that layout, and the result is checked against a host model of
//! the entry's contract. The table takes every form a target embedding table
//! a draft head reads is stored in (Q8_0, Q4_0, Q4_K, Q6_K, BF16).

mod declared;
mod random;

use magnitude_kernels::{draft_rows, repack_weight};
use random::Rng;
use seismic::{Device, Element, Layout, NativeKernel, Tensor};

fn f16_bits(value: f32) -> u16 {
    seismic_lang::registry::f16_bits(value)
}

fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

impl Rng {
    fn code(&mut self) -> i8 {
        (self.next() % 255) as i8
    }
    /// Uniform over the thousandths in [-1, 1].
    fn thousandths(&mut self) -> f32 {
        (self.next() % 2001) as f32 / 1000.0 - 1.0
    }
}

/// The resident layout of the device's backend.
fn resident_layout(device: &Device) -> Layout {
    device.backend().resident_layout()
}

/// The resident q8 element of the device's backend.
fn resident_q8(device: &Device) -> Element {
    Element::stored("q8g32s", resident_layout(device)).unwrap()
}

/// The form of an embedding table: a GGUF block format, or BF16.
#[derive(Clone, Copy, Debug)]
enum TableForm {
    Q8_0,
    Q4_0,
    Q4K,
    Q6K,
    Bf16,
}

/// A GGUF block format: its external element, the resident representation
/// it loads as, its block bytes and values, and the offset of each f16 block
/// scale with the largest code magnitude that scale multiplies.
struct GgufBlocks {
    external: &'static str,
    resident: &'static str,
    block_bytes: usize,
    block_values: usize,
    scales: &'static [(usize, f32)],
}

impl TableForm {
    const ALL: [TableForm; 5] = [Self::Q8_0, Self::Q4_0, Self::Q4K, Self::Q6K, Self::Bf16];

    fn gguf(self) -> Option<GgufBlocks> {
        let blocks = |external, resident, block_bytes, block_values, scales| GgufBlocks {
            external,
            resident,
            block_bytes,
            block_values,
            scales,
        };
        match self {
            Self::Q8_0 => Some(blocks("gguf_q8_0", "q8g32s", 34, 32, &[(0, 127.0)])),
            Self::Q4_0 => Some(blocks("gguf_q4_0", "q4g32s", 18, 32, &[(0, 8.0)])),
            Self::Q4K => Some(blocks(
                "gguf_q4_k",
                "q4k",
                144,
                256,
                &[(0, 63.0 * 15.0), (2, 63.0 * 63.0)],
            )),
            Self::Q6K => Some(blocks("gguf_q6_k", "q6k", 210, 256, &[(208, 127.0 * 32.0)])),
            Self::Bf16 => None,
        }
    }
}

/// A `[rows, columns]` embedding table of `form` with values of magnitude
/// about `scale`, in `layout` (a GGUF table through the device repack, as
/// loading places it: the resident layout, or a streamed table's `rows16`),
/// and its logical values (the host reference decode of the registry's
/// conversion).
fn table_weight(
    device: &Device,
    form: TableForm,
    layout: Layout,
    rows: usize,
    columns: usize,
    scale: f32,
    random: &mut Rng,
) -> (Tensor, Vec<f32>) {
    let charges = seismic::Charges::tally(device);
    let Some(GgufBlocks {
        external,
        resident,
        block_bytes,
        block_values,
        scales,
    }) = form.gguf()
    else {
        let values = (0..rows * columns)
            .map(|_| bf16_round(scale * random.thousandths()))
            .collect::<Vec<_>>();
        return (
            bf16_tensor(device, &[rows as u64, columns as u64], &values),
            values,
        );
    };
    assert_eq!(columns % block_values, 0);
    let mut bytes = Vec::with_capacity(rows * columns / block_values * block_bytes);
    for _ in 0..rows * columns / block_values {
        let mut block = (0..block_bytes)
            .map(|_| random.next() as u8)
            .collect::<Vec<_>>();
        for &(offset, codes) in scales {
            let factor = scale / codes * (0.5 + 0.5 * (random.thousandths() + 1.0));
            block[offset..offset + 2].copy_from_slice(&f16_bits(factor).to_le_bytes());
        }
        bytes.extend(block);
    }
    let external = Element::named(external).unwrap();
    let shape = [rows as u64, columns as u64];
    let host = Element::stored(resident, Layout::Rows16).unwrap();
    let bytes = host.repack_source(external, &shape, bytes).unwrap();
    let values = host
        .decode_host(&shape, &host.repack_host(external, &shape, &bytes).unwrap())
        .unwrap()
        .into_iter()
        .map(|value| value as f32)
        .collect::<Vec<_>>();
    let source =
        Tensor::from_host(&charges, external, &[1, rows as u64, columns as u64], &bytes).unwrap();
    let table = at_defaults(
        device,
        repack_weight::native_entry_with(repack_weight::Elements {
            E: external,
            U: Element::stored(resident, layout).unwrap(),
        }),
    )
    .call(&charges, repack_weight::Args { source: &source })
    .unwrap()
    .value
    .reshape(&shape)
    .unwrap();
    (table, values)
}

/// A `[rows, columns]` GGUF Q8_0 weight repacked to the resident q8 layout,
/// and its logical values.
fn q8_weight(
    device: &Device,
    rows: usize,
    columns: usize,
    scale: f32,
    random: &mut Rng,
) -> (Tensor, Vec<f32>) {
    let charges = seismic::Charges::tally(device);
    assert_eq!(columns % 32, 0);
    let scale_bits = f16_bits(scale);
    let scale = half_to_f32(scale_bits);
    let mut bytes = Vec::new();
    let mut values = Vec::with_capacity(rows * columns);
    for _ in 0..rows * columns / 32 {
        bytes.extend_from_slice(&scale_bits.to_le_bytes());
        for _ in 0..32 {
            let code = random.code();
            bytes.push(code as u8);
            values.push(scale * f32::from(code));
        }
    }
    let external = Element::named("gguf_q8_0").unwrap();
    let source =
        Tensor::from_host(&charges, external, &[1, rows as u64, columns as u64], &bytes).unwrap();
    // Declared parameters (the CPU's rows per work item) take their defaults.
    let weight = at_defaults(
        device,
        repack_weight::native_entry_with(repack_weight::Elements {
            E: external,
            U: resident_q8(device),
        }),
    )
    .call(&charges, repack_weight::Args { source: &source })
    .unwrap()
    .value
    .reshape(&[rows as u64, columns as u64])
    .unwrap();
    (weight, values)
}

/// `entry` prepared at its declared default configuration as its bound
/// elements form it; it has no statics.
fn at_defaults<E: seismic::Entry>(device: &Device, entry: seismic::BoundEntry<E>) -> NativeKernel<E> {
    let specialization =
        declared::declared(device, &entry, |name| panic!("unexpected static {name}"), &[]).unwrap();
    entry.prepare(device, &specialization).unwrap()
}

/// `draft_rows` at `elements` and width D, at its declared defaults as those
/// elements form it, the CPU's int8 combine pinned to `int8`.
fn draft_rows_at(
    device: &Device,
    elements: draft_rows::Elements,
    width: usize,
    int8: bool,
) -> NativeKernel<draft_rows::Entry> {
    let entry = draft_rows::native_entry_with(elements);
    let mut specialization = declared::declared(device, &entry, |name| {
        assert_eq!(name, "D", "draft_rows may only fix D");
        width as u64
    }, &[]).unwrap();
    if device.backend() == seismic::BackendName::Cpu {
        specialization = specialization.with_param("INT8", u64::from(int8));
    }
    entry.prepare(device, &specialization).unwrap()
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    match exponent {
        0 => sign * mantissa * 2f32.powi(-24),
        _ => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
    }
}

fn i32_tensor(device: &Device, shape: &[u64], values: &[i32]) -> Tensor {
    let charges = seismic::Charges::tally(device);
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    Tensor::from_host(&charges, Element::i32(), shape, &bytes).unwrap()
}

fn bf16_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    let charges = seismic::Charges::tally(device);
    let bytes = values
        .iter()
        .flat_map(|value| ((bf16_round(*value).to_bits() >> 16) as u16).to_le_bytes())
        .collect::<Vec<_>>();
    Tensor::from_host(&charges, Element::bf16(), shape, &bytes).unwrap()
}

fn f16_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    let charges = seismic::Charges::tally(device);
    let bytes = values
        .iter()
        .flat_map(|value| f16_bits(*value).to_le_bytes())
        .collect::<Vec<_>>();
    Tensor::from_host(&charges, Element::f16(), shape, &bytes).unwrap()
}

fn f32_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    let charges = seismic::Charges::tally(device);
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    Tensor::from_host(&charges, Element::f32(), shape, &bytes).unwrap()
}

/// A `[rows, columns]` dense (`bf16`, `f16`, or `f32`) combine weight and its
/// rounded logical values.
fn dense_combine_weight(
    device: &Device,
    element: Element,
    rows: usize,
    columns: usize,
    scale: f32,
    random: &mut Rng,
) -> (Tensor, Vec<f32>) {
    let shape = [rows as u64, columns as u64];
    if element == Element::bf16() {
        let values = (0..rows * columns)
            .map(|_| bf16_round(scale * random.thousandths()))
            .collect::<Vec<_>>();
        (bf16_tensor(device, &shape, &values), values)
    } else if element == Element::f16() {
        let values = (0..rows * columns)
            .map(|_| half_to_f32(f16_bits(scale * random.thousandths())))
            .collect::<Vec<_>>();
        (f16_tensor(device, &shape, &values), values)
    } else if element == Element::f32() {
        let values = (0..rows * columns)
            .map(|_| scale * random.thousandths())
            .collect::<Vec<_>>();
        (f32_tensor(device, &shape, &values), values)
    } else {
        panic!("unsupported dense combine element: {element:?}");
    }
}

/// The entry's contract on the host: both RMS norms rounded to bf16, then the
/// F32 combine projection. Returns the result and, per output, the sum of
/// |w * x| that bounds the effect of one-ulp rounding differences.
fn reference(
    tokens: &[i32],
    table: &[f32],
    conditioning: &[f32],
    embedding_norm: &[f32],
    hidden_norm: &[f32],
    combine: &[f32],
    width: usize,
    epsilon: f32,
) -> (Vec<f32>, Vec<f32>) {
    let normalized = |values: &[f32], norm: &[f32]| {
        let squares = values.iter().map(|v| v * v).sum::<f32>();
        let inverse = 1.0 / (squares / width as f32 + epsilon).sqrt();
        values
            .iter()
            .zip(norm)
            .map(|(v, w)| bf16_round(v * inverse * w))
            .collect::<Vec<_>>()
    };
    let mut result = Vec::new();
    let mut magnitude = Vec::new();
    for (row, &token) in tokens.iter().enumerate() {
        // A selection that names no row embeds zeros.
        let embedded = match usize::try_from(token) {
            Ok(token) => table[token * width..][..width]
                .iter()
                .map(|v| bf16_round(*v))
                .collect::<Vec<_>>(),
            Err(_) => vec![0.0; width],
        };
        let mut joined = normalized(&embedded, embedding_norm);
        joined.extend(normalized(
            &conditioning[row * width..][..width],
            hidden_norm,
        ));
        for output in 0..width {
            let weights = &combine[output * 2 * width..][..2 * width];
            result.push(weights.iter().zip(&joined).map(|(w, x)| w * x).sum());
            magnitude.push(
                weights
                    .iter()
                    .zip(&joined)
                    .map(|(w, x)| (w * x).abs())
                    .sum(),
            );
        }
    }
    (result, magnitude)
}

#[test]
fn draft_rows_match_the_host_model_over_resident_weights() {
    for device in seismic_native_tests::devices(&[seismic::BackendName::Metal, seismic::BackendName::Cuda, seismic::BackendName::Vulkan, seismic::BackendName::Cpu]) {
        draft_rows_match_on(&device);
    }
}

fn draft_rows_match_on(device: &Device) {
    let charges = seismic::Charges::tally(device);
    // Vulkan fixes the width D at preparation (it sizes the shared joined
    // row); the other backends declare no statics. Declared parameters (the
    // CPU's weight rows per work item) take their defaults.
    let prepare = |width: usize, int8: bool| {
        draft_rows_at(
            device,
            draft_rows::Elements {
                C: Element::bf16(),
                EW: resident_q8(device),
                A: Element::bf16(),
                EN: Element::bf16(),
                HN: Element::bf16(),
                CW: resident_q8(device),
            },
            width,
            int8,
        )
    };
    let epsilon = 1.0e-6;
    // Widths of whole 64-column k-blocks, below and past one block's 32
    // outputs, decode rows and the partial/full tiles of Metal prompt GEMM.
    for (width, vocabulary, rows) in [
        (64, 5, 1),
        (128, 7, 3),
        (192, 4, 2),
        (64, 5, 17),
        (128, 7, 64),
        (192, 4, 65),
    ] {
        let kernel = prepare(width, false);
        let mut random = Rng(width as u64 * 31 + rows as u64);
        let (table, table_values) = q8_weight(&device, vocabulary, width, 0.03125, &mut random);
        let (combine, combine_values) =
            q8_weight(&device, width, 2 * width, 0.0078125, &mut random);
        let embedding_norm_values = (0..width)
            .map(|_| bf16_round(1.0 + 0.25 * random.thousandths()))
            .collect::<Vec<_>>();
        let hidden_norm_values = (0..width)
            .map(|_| bf16_round(1.0 + 0.25 * random.thousandths()))
            .collect::<Vec<_>>();
        let conditioning_values = (0..rows * width)
            .map(|_| bf16_round(2.0 * random.thousandths()))
            .collect::<Vec<_>>();
        // Selection rows (token, status); the last is a failed selection,
        // which embeds zeros.
        let selections = (0..rows)
            .map(|row| {
                if row + 1 == rows {
                    [-1, 1]
                } else {
                    [(random.next() % vocabulary as u32) as i32, 0]
                }
            })
            .collect::<Vec<_>>();
        let token_values = selections.iter().map(|[token, _]| *token).collect::<Vec<_>>();
        let token_bytes = selections
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let tokens =
            Tensor::from_host(&charges, Element::i32(), &[rows as u64, 2], &token_bytes).unwrap();
        let conditioning = bf16_tensor(&device, &[rows as u64, width as u64], &conditioning_values);
        let embedding_norm = bf16_tensor(&device, &[width as u64], &embedding_norm_values);
        let hidden_norm = bf16_tensor(&device, &[width as u64], &hidden_norm_values);
        // An empty directory: the selections are the table's rows.
        let direct = i32_tensor(device, &[0, 1], &[]);
        let result = kernel
            .call(&charges, draft_rows::Args {
                tokens: &tokens,
                directory: &direct,
                table: &table,
                conditioning: &conditioning,
                embedding_norm: &embedding_norm,
                hidden_norm: &hidden_norm,
                combine: &combine,
                epsilon,
            })
            .unwrap()
            .value;
        let actual = result
            .read_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        let (expected, magnitude) = reference(
            &token_values,
            &table_values,
            &conditioning_values,
            &embedding_norm_values,
            &hidden_norm_values,
            &combine_values,
            width,
            epsilon,
        );
        assert_eq!(actual.len(), expected.len());
        for (index, ((actual, expected), magnitude)) in
            actual.iter().zip(&expected).zip(&magnitude).enumerate()
        {
            // One bf16 ulp of any joined input, plus F32 reassociation.
            let bound = magnitude * 2f32.powi(-8) + 1.0e-5;
            assert!(
                (actual - expected).abs() <= bound,
                "{:?} width {width} rows {rows} index {index}: {actual} vs {expected} (bound {bound})",
                device.backend()
            );
        }
        // Through a directory of a table's slots: a selection reads its
        // row's slot, exactly as a direct read of that slot does. Every
        // other logical row has a slot; a row without one and a failed
        // selection read zeros, as a selection of no row does directly.
        let logical = 3 * vocabulary;
        let directory_values = (0..logical)
            .map(|row| {
                if row % 2 == 0 {
                    ((row / 2 + 1) % vocabulary) as i32
                } else {
                    -1
                }
            })
            .collect::<Vec<_>>();
        let selected = (0..rows)
            .map(|row| match row % 4 {
                3 => [-1, 1],
                _ => [((row * 5 + 1) % logical) as i32, (row % 2) as i32],
            })
            .collect::<Vec<_>>();
        let slots = selected
            .iter()
            .map(|[row, status]| {
                let slot = usize::try_from(*row).map_or(-1, |row| directory_values[row]);
                [slot, *status]
            })
            .collect::<Vec<_>>();
        let read = |tokens: &[[i32; 2]], directory: &Tensor| {
            kernel
                .call(&charges, draft_rows::Args {
                    tokens: &i32_tensor(device, &[rows as u64, 2], tokens.as_flattened()),
                    directory,
                    table: &table,
                    conditioning: &conditioning,
                    embedding_norm: &embedding_norm,
                    hidden_norm: &hidden_norm,
                    combine: &combine,
                    epsilon,
                })
                .unwrap()
                .value
                .read_to_host()
                .unwrap()
        };
        assert_eq!(
            read(
                &selected,
                &i32_tensor(device, &[logical as u64, 1], &directory_values)
            ),
            read(&slots, &direct),
            "{:?} width {width} rows {rows}: a read through the directory",
            device.backend()
        );
        if device.backend() == seismic::BackendName::Cpu {
            let quantized = prepare(width, true)
                .call(&charges, draft_rows::Args {
                    tokens: &tokens,
                    directory: &direct,
                    table: &table,
                    conditioning: &conditioning,
                    embedding_norm: &embedding_norm,
                    hidden_norm: &hidden_norm,
                    combine: &combine,
                    epsilon,
                })
                .unwrap()
                .value;
            let quantized = quantized.read_to_host().unwrap();
            let quantized = quantized
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>();
            let error = actual
                .iter()
                .zip(&quantized)
                .map(|(exact, int8)| (exact - int8).powi(2))
                .sum::<f32>();
            let scale = actual.iter().map(|value| value.powi(2)).sum::<f32>();
            assert!(
                error <= 0.05f32.powi(2) * scale,
                "CPU INT8 draft width {width} rows {rows}: relative error {}",
                (error / scale).sqrt()
            );
        }
    }
}

#[test]
fn draft_rows_preserve_distinct_f32_streams() {
    for device in seismic_native_tests::devices(&[seismic::BackendName::Cuda, seismic::BackendName::Metal, seismic::BackendName::Cpu, seismic::BackendName::Vulkan]) {
        let backend = device.backend();
        let charges = seismic::Charges::tally(&device);
        let width = 64;
        let streams = 4;
        for rows in [1, 4, 5, 16, 17, 65] {
            let mut random = Rng(291 + rows as u64);
            let (table, tv) = q8_weight(&device, 3, width, 0.03125, &mut random);
            let (combine, cv) = q8_weight(&device, width, 2 * width, 0.0078125, &mut random);
            let hv = (0..rows * streams * width)
                .map(|i| random.thousandths() * (1 + i / width % streams) as f32 + 0.00317)
                .collect::<Vec<_>>();
            let hn = (0..streams * width)
                .map(|i| bf16_round(0.5 + i as f32 / (streams * width) as f32))
                .collect::<Vec<_>>();
            let en = vec![1.0; width];
            let tokens = i32_tensor(
                &device,
                &[rows as u64, 2],
                &(0..rows)
                    .flat_map(|i| [(i % 3) as i32, 0])
                    .collect::<Vec<_>>(),
            );
            let conditioning = Tensor::from_host(
                &charges,
                Element::f32(),
                &[rows as u64, (streams * width) as u64],
                &hv.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
            )
            .unwrap();
            let embedding_norm = bf16_tensor(&device, &[width as u64], &en);
            let hidden_norm = bf16_tensor(&device, &[(streams * width) as u64], &hn);
            let direct = i32_tensor(&device, &[0, 1], &[]);
            let kernel = draft_rows_at(
                &device,
                draft_rows::Elements {
                    C: Element::f32(),
                    A: Element::bf16(),
                    EW: resident_q8(&device),
                    EN: Element::bf16(),
                    HN: Element::bf16(),
                    CW: resident_q8(&device),
                },
                width,
                false,
            );
            let result = kernel
                .call(&charges, draft_rows::Args {
                    tokens: &tokens,
                    directory: &direct,
                    table: &table,
                    conditioning: &conditioning,
                    embedding_norm: &embedding_norm,
                    hidden_norm: &hidden_norm,
                    combine: &combine,
                    epsilon: 1e-6,
                })
                .unwrap()
                .value;
            assert_eq!(result.extents(), &[rows as u64, (streams * width) as u64]);
            let actual = result
                .read_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>();
            for row in 0..rows {
                for stream in 0..streams {
                    let offset = (row * streams + stream) * width;
                    let (expected, magnitude) = reference(
                        &[(row % 3) as i32],
                        &tv,
                        &hv[offset..offset + width],
                        &en,
                        &hn[stream * width..(stream + 1) * width],
                        &cv,
                        width,
                        1e-6,
                    );
                    for column in 0..width {
                        let bound = magnitude[column] * 2f32.powi(-8) + 1e-5;
                        assert!(
                            (actual[offset + column] - expected[column]).abs() <= bound,
                            "{backend:?}: row {row} stream {stream} column {column}: {} vs {}",
                            actual[offset + column],
                            expected[column]
                        );
                    }
                }
            }
        }
    }
}

/// Every table form at the widths of real draft heads (Qwen3.5 0.8B: 1024,
/// Gemma 4 E2B: 1536): decode rows and a prompt class, tokens spread over a
/// table whose rows are not a whole number of any tile, held whole (the
/// resident layout) and streamed (`rows16` slots).
#[test]
fn draft_rows_match_the_host_model_over_every_table_form() {
    for device in seismic_native_tests::devices(&[seismic::BackendName::Metal, seismic::BackendName::Cuda, seismic::BackendName::Vulkan, seismic::BackendName::Cpu]) {
        let mut layouts = vec![resident_layout(&device), Layout::Rows16];
        layouts.dedup();
        for layout in layouts {
            for form in TableForm::ALL {
                for width in [1024, 1536] {
                    for rows in [1, 3, 17] {
                        draft_rows_match_with_table(&device, form, layout, width, 37, rows);
                    }
                }
            }
        }
    }
}

fn draft_rows_match_with_table(
    device: &Device,
    form: TableForm,
    layout: Layout,
    width: usize,
    vocabulary: usize,
    rows: usize,
) {
    let charges = seismic::Charges::tally(device);
    let mut random = Rng(width as u64 * 131 + rows as u64 * 7 + form as u64);
    let (table, table_values) =
        table_weight(device, form, layout, vocabulary, width, 1.0, &mut random);
    let kernel = draft_rows_at(
        device,
        draft_rows::Elements {
            C: Element::bf16(),
            EW: table.element(),
            A: Element::bf16(),
            EN: Element::bf16(),
            HN: Element::bf16(),
            CW: resident_q8(device),
        },
        width,
        false,
    );
    let (combine, combine_values) = q8_weight(device, width, 2 * width, 0.0009765625, &mut random);
    let embedding_norm_values = (0..width)
        .map(|_| bf16_round(1.0 + 0.25 * random.thousandths()))
        .collect::<Vec<_>>();
    let hidden_norm_values = (0..width)
        .map(|_| bf16_round(1.0 + 0.25 * random.thousandths()))
        .collect::<Vec<_>>();
    let conditioning_values = (0..rows * width)
        .map(|_| bf16_round(2.0 * random.thousandths()))
        .collect::<Vec<_>>();
    // The last and odd rows of the table, then spread rows.
    let token_values = (0..rows)
        .map(|row| match row {
            0 => vocabulary as i32 - 1,
            1 => 1,
            _ => (random.next() % vocabulary as u32) as i32,
        })
        .collect::<Vec<_>>();
    let tokens = i32_tensor(
        device,
        &[rows as u64, 2],
        &token_values
            .iter()
            .flat_map(|token| [*token, 0])
            .collect::<Vec<_>>(),
    );
    let actual = kernel
        .call(&charges, draft_rows::Args {
            tokens: &tokens,
            directory: &i32_tensor(device, &[0, 1], &[]),
            table: &table,
            conditioning: &bf16_tensor(device, &[rows as u64, width as u64], &conditioning_values),
            embedding_norm: &bf16_tensor(device, &[width as u64], &embedding_norm_values),
            hidden_norm: &bf16_tensor(device, &[width as u64], &hidden_norm_values),
            combine: &combine,
            epsilon: 1.0e-6,
        })
        .unwrap()
        .value
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    let (expected, magnitude) = reference(
        &token_values,
        &table_values,
        &conditioning_values,
        &embedding_norm_values,
        &hidden_norm_values,
        &combine_values,
        width,
        1.0e-6,
    );
    assert_eq!(actual.len(), expected.len());
    let failures = (0..expected.len())
        .filter(|&index| {
            let bound = magnitude[index] * 2f32.powi(-8) + 1.0e-5;
            !((actual[index] - expected[index]).abs() <= bound)
        })
        .collect::<Vec<_>>();
    assert!(
        failures.is_empty(),
        "{:?} table {form:?} in {layout:?} width {width} rows {rows}: {} of {} outside tolerance; first {:?}",
        device.backend(),
        failures.len(),
        expected.len(),
        failures
            .iter()
            .take(4)
            .map(|&index| (index, actual[index], expected[index]))
            .collect::<Vec<_>>()
    );
}

/// Dense (`bf16`, `f16`, and on CUDA `f32`) combine weights (`nextn.eh_proj.weight`)
/// across all three launch regimes (`M * S <= 16`, `16 < M * S <= 64`, and
/// `M * S > 64`), single- and multi-stream. Regression test for CUDA issue #569
/// where `STAGE_DENSE` shared-memory staging exceeded `draft.seismic`'s
/// declared `shared_bytes` and trapped with `CUDA_ERROR_LAUNCH_FAILED (719)`.
#[test]
fn draft_rows_match_the_host_model_over_dense16_combine_weights() {
    for device in seismic_native_tests::devices(&[
        seismic::BackendName::Cuda,
        seismic::BackendName::Metal,
        seismic::BackendName::Vulkan,
        seismic::BackendName::Cpu,
    ]) {
        let mut combine_elements = vec![Element::bf16(), Element::f16()];
        if device.backend() == seismic::BackendName::Cuda {
            combine_elements.push(Element::f32());
        }
        for combine_element in combine_elements {
            for (width, rows, streams) in [
                (128, 1, 1),
                (128, 4, 4),
                (128, 17, 1),
                (128, 8, 4),
                (128, 64, 1),
                (128, 65, 1),
                (128, 32, 4),
                (192, 17, 1),
                (192, 65, 1),
            ] {
                draft_rows_match_with_dense_combine(
                    &device,
                    combine_element,
                    width,
                    7,
                    rows,
                    streams,
                );
            }
        }
    }
}

fn draft_rows_match_with_dense_combine(
    device: &Device,
    combine_element: Element,
    width: usize,
    vocabulary: usize,
    rows: usize,
    streams: usize,
) {
    let charges = seismic::Charges::tally(device);
    let epsilon = 1.0e-6;
    let seed = width as u64 * 173
        + rows as u64 * 37
        + streams as u64 * 13
        + if combine_element == Element::f16() {
            1
        } else if combine_element == Element::f32() {
            2
        } else {
            0
        };
    let mut random = Rng(seed);
    let (table, table_values) =
        table_weight(device, TableForm::Bf16, resident_layout(device), vocabulary, width, 0.5, &mut random);
    let (combine, combine_values) =
        dense_combine_weight(device, combine_element, width, 2 * width, 0.25, &mut random);
    let embedding_norm_values = (0..width)
        .map(|_| bf16_round(1.0 + 0.25 * random.thousandths()))
        .collect::<Vec<_>>();
    let hidden_norm_values = (0..streams * width)
        .map(|_| bf16_round(1.0 + 0.25 * random.thousandths()))
        .collect::<Vec<_>>();
    let conditioning_values = (0..rows * streams * width)
        .map(|_| bf16_round(2.0 * random.thousandths()))
        .collect::<Vec<_>>();
    let token_values = (0..rows)
        .map(|row| {
            if row + 1 == rows {
                -1
            } else {
                (random.next() % vocabulary as u32) as i32
            }
        })
        .collect::<Vec<_>>();
    let tokens = i32_tensor(
        device,
        &[rows as u64, 2],
        &token_values
            .iter()
            .flat_map(|token| [*token, i32::from(*token < 0)])
            .collect::<Vec<_>>(),
    );
    let kernel = draft_rows_at(
        device,
        draft_rows::Elements {
            C: Element::bf16(),
            EW: table.element(),
            A: Element::bf16(),
            EN: Element::bf16(),
            HN: Element::bf16(),
            CW: combine_element,
        },
        width,
        false,
    );
    let actual = kernel
        .call(
            &charges,
            draft_rows::Args {
                tokens: &tokens,
                directory: &i32_tensor(device, &[0, 1], &[]),
                table: &table,
                conditioning: &bf16_tensor(
                    device,
                    &[rows as u64, (streams * width) as u64],
                    &conditioning_values,
                ),
                embedding_norm: &bf16_tensor(device, &[width as u64], &embedding_norm_values),
                hidden_norm: &bf16_tensor(
                    device,
                    &[(streams * width) as u64],
                    &hidden_norm_values,
                ),
                combine: &combine,
                epsilon,
            },
        )
        .unwrap()
        .value
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(actual.len(), rows * streams * width);
    for row in 0..rows {
        for stream in 0..streams {
            let offset = (row * streams + stream) * width;
            let (expected, magnitude) = reference(
                &[token_values[row]],
                &table_values,
                &conditioning_values[offset..offset + width],
                &embedding_norm_values,
                &hidden_norm_values[stream * width..(stream + 1) * width],
                &combine_values,
                width,
                epsilon,
            );
            for column in 0..width {
                let bound = magnitude[column] * 2f32.powi(-8) + 1.0e-5;
                assert!(
                    (actual[offset + column] - expected[column]).abs() <= bound,
                    "{:?} combine {combine_element:?} width {width} rows {rows} streams {streams} row {row} stream {stream} col {column}: {} vs {} (bound {bound})",
                    device.backend(),
                    actual[offset + column],
                    expected[column]
                );
            }
        }
    }
}
