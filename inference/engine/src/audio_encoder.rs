//! Experimental host CPU execution of the qwen3a audio tower.
//!
//! This is deliberately a reference implementation used while the native
//! executor path is built: it consumes the validated audio contract and the
//! projector artifact, and produces decoder-width F32 rows.

use magnitude_artifacts::gguf::{Encoding, GgufArtifact};
use magnitude_family_contracts::{
    AudioDescription, AudioPositions, VisionActivation, VisionLinear, VisionNorm, VisionUp,
    WeightDescriptor,
};
use seismic_threads::pool;

#[derive(Clone, Debug)]
pub(crate) struct Tensor {
    pub(crate) shape: Vec<usize>,
    pub(crate) values: Vec<f32>,
}

fn f16(value: u16) -> f32 {
    let sign = u32::from(value >> 15) << 31;
    let exponent = u32::from((value >> 10) & 0x1f);
    let fraction = u32::from(value & 0x3ff);
    let bits = if exponent == 0 {
        if fraction == 0 {
            sign
        } else {
            let mut fraction = fraction;
            let mut exponent = 127 - 15 + 1;
            while fraction & 0x400 == 0 {
                fraction <<= 1;
                exponent -= 1;
            }
            fraction &= 0x3ff;
            sign | (exponent << 23) | (fraction << 13)
        }
    } else if exponent == 0x1f {
        sign | 0x7f80_0000 | (fraction << 13)
    } else {
        sign | ((exponent + 127 - 15) << 23) | (fraction << 13)
    };
    f32::from_bits(bits)
}

pub(crate) fn decode_values(
    bytes: &[u8],
    elements: usize,
    encoding: Encoding,
    name: &str,
) -> Result<Vec<f32>, String> {
    match encoding {
        Encoding::F32 => {
            if bytes.len() != elements * 4 {
                return Err(format!("{name}: F32 payload size mismatch"));
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect())
        }
        Encoding::F16 => {
            if bytes.len() != elements * 2 {
                return Err(format!("{name}: F16 payload size mismatch"));
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|x| f16(u16::from_le_bytes(x.try_into().unwrap())))
                .collect())
        }
        Encoding::BF16 => {
            if bytes.len() != elements * 2 {
                return Err(format!("{name}: BF16 payload size mismatch"));
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|x| f32::from_bits(u32::from(u16::from_le_bytes(x.try_into().unwrap())) << 16))
                .collect())
        }
        Encoding::Q8_0 => {
            let blocks = elements.div_ceil(32);
            if elements % 32 != 0 || bytes.len() != blocks * 34 {
                return Err(format!("{name}: Q8_0 payload size mismatch"));
            }
            let mut out = Vec::with_capacity(elements);
            for block in bytes.chunks_exact(34) {
                let scale = f16(u16::from_le_bytes(block[..2].try_into().unwrap()));
                for &q in &block[2..] {
                    out.push(scale * f32::from(q as i8));
                }
            }
            Ok(out)
        }
        other => Err(format!(
            "{name}: unsupported audio weight encoding {other:?}"
        )),
    }
}

fn tensor(artifact: &GgufArtifact, descriptor: &WeightDescriptor) -> Result<Tensor, String> {
    let slice = artifact
        .tensor(&descriptor.name)
        .map_err(|error| format!("{}: {error}", descriptor.name))?;
    let stored_elements = slice
        .shape
        .iter()
        .try_fold(1usize, |a, &x| {
            a.checked_mul(usize::try_from(x).ok()?).filter(|x| *x > 0)
        })
        .ok_or_else(|| format!("{}: invalid tensor shape", descriptor.name))?;
    let logical_elements = descriptor
        .shape
        .iter()
        .try_fold(1usize, |a, &x| {
            a.checked_mul(usize::try_from(x).ok()?).filter(|x| *x > 0)
        })
        .ok_or_else(|| format!("{}: invalid logical shape", descriptor.name))?;
    if stored_elements != logical_elements {
        return Err(format!(
            "{}: stored/logical element count mismatch",
            descriptor.name
        ));
    }
    let bytes = slice
        .read()
        .map_err(|error| format!("{}: {error}", descriptor.name))?;
    let values = decode_values(&bytes, logical_elements, slice.encoding, &descriptor.name)?;
    Ok(Tensor {
        shape: descriptor.shape.iter().map(|&x| x as usize).collect(),
        values,
    })
}

fn optional_tensor(
    artifact: &GgufArtifact,
    descriptor: &Option<WeightDescriptor>,
) -> Result<Option<Tensor>, String> {
    descriptor.as_ref().map(|d| tensor(artifact, d)).transpose()
}

pub(crate) fn linear_apply(
    weight: &Tensor,
    bias: Option<&Tensor>,
    input: &[f32],
    rows: usize,
    width: usize,
) -> Result<Vec<f32>, String> {
    let weight_width = weight.shape.iter().skip(1).product::<usize>();
    if input.len() != rows * width || weight.shape.len() < 2 || weight_width != width {
        return Err("linear input width mismatch".into());
    }
    let outputs = weight.shape[0];
    // Column-major input lets every SIMD lane carry a different row. An
    // eight-output microkernel keeps the small row panel in registers while
    // streaming every weight row exactly once; row-first multiplication
    // rereads the large pointwise weights and is memory-bound.
    let mut transposed = vec![0.0f32; width * rows];
    for row in 0..rows {
        for column in 0..width {
            transposed[column * rows + row] = input[row * width + column];
        }
    }
    let vector_avx2 = cfg!(target_arch = "x86_64")
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma");
    let vector_avx512 = cfg!(target_arch = "x86_64")
        && std::arch::is_x86_feature_detected!("avx512f");
    const OUTPUT_BLOCK: usize = 8;
    let indices: Vec<usize> = (0..outputs.div_ceil(OUTPUT_BLOCK)).collect();
    let done = pool::par_for_results(&indices, |&block| {
        let first_output = block * OUTPUT_BLOCK;
        let block_outputs = (outputs - first_output).min(OUTPUT_BLOCK);
        let mut local = vec![0.0f32; rows * block_outputs];
        if vector_avx512 {
            // CPU capability is checked immediately above; the exact output,
            // input and weight extents are validated by the shapes here.
            unsafe {
                linear_output_block_avx512(
                    &transposed,
                    &weight.values,
                    &mut local,
                    first_output,
                    block_outputs,
                    rows,
                    width,
                );
            }
        } else if vector_avx2 {
            // CPU capability is checked immediately above; the exact output,
            // input and weight extents are validated by the shapes here.
            unsafe {
                linear_output_block_avx2(
                    &transposed,
                    &weight.values,
                    &mut local,
                    first_output,
                    block_outputs,
                    rows,
                    width,
                );
            }
        } else {
            for output in 0..block_outputs {
                let weights = &weight.values[(first_output + output) * width..(first_output + output + 1) * width];
                for row in 0..rows {
                    let mut sum = 0.0f32;
                    for column in 0..width {
                        sum += transposed[column * rows + row] * weights[column];
                    }
                    local[row * block_outputs + output] = sum;
                }
            }
        }
        Ok::<Vec<f32>, String>(local)
    })?;
    let mut result = vec![0.0f32; rows * outputs];
    for (block, local) in done.into_iter().enumerate() {
        let first_output = block * OUTPUT_BLOCK;
        let block_outputs = (outputs - first_output).min(OUTPUT_BLOCK);
        for row in 0..rows {
            for output in 0..block_outputs {
                result[row * outputs + first_output + output] = local[row * block_outputs + output];
            }
        }
    }
    if let Some(bias) = bias {
        for row in result.chunks_exact_mut(outputs) {
            for (x, b) in row.iter_mut().zip(&bias.values) {
                *x += *b;
            }
        }
    }
    Ok(result)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn linear_output_block_avx2(
    input_t: &[f32],
    weight: &[f32],
    out: &mut [f32],
    first_output: usize,
    outputs: usize,
    rows: usize,
    width: usize,
) {
    use std::arch::x86_64::*;
    for row in (0..rows).step_by(8) {
        let lanes = (rows - row).min(8);
        let mut sums = [_mm256_setzero_ps(); 8];
        for column in 0..width {
            let x = if lanes == 8 {
                unsafe { _mm256_loadu_ps(input_t.as_ptr().add(column * rows + row)) }
            } else {
                let mut values = [0.0f32; 8];
                values[..lanes].copy_from_slice(&input_t[column * rows + row..column * rows + row + lanes]);
                unsafe { _mm256_loadu_ps(values.as_ptr()) }
            };
            for output in 0..outputs {
                let w = _mm256_set1_ps(weight[(first_output + output) * width + column]);
                sums[output] = _mm256_fmadd_ps(x, w, sums[output]);
            }
        }
        for output in 0..outputs {
            let mut values = [0.0f32; 8];
            unsafe { _mm256_storeu_ps(values.as_mut_ptr(), sums[output]) };
            for lane in 0..lanes {
                out[(row + lane) * outputs + output] = values[lane];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn linear_output_block_avx512(
    input_t: &[f32],
    weight: &[f32],
    out: &mut [f32],
    first_output: usize,
    outputs: usize,
    rows: usize,
    width: usize,
) {
    use std::arch::x86_64::*;

    if outputs == 8 {
        let zero = _mm512_setzero_ps();
        for first_row in (0..rows).step_by(48) {
            let panel_rows = (rows - first_row).min(48);
            let mut sums = [[zero; 3]; 8];
            for column in 0..width {
                let input = input_t.as_ptr().add(column * rows + first_row);
                let first_lanes = panel_rows.min(16);
                let second_lanes = panel_rows.saturating_sub(16).min(16);
                let third_lanes = panel_rows.saturating_sub(32).min(16);
                let first_mask = if first_lanes == 16 { 0xffff } else { (1u16 << first_lanes) - 1 };
                let second_mask = if second_lanes == 16 { 0xffff } else { (1u16 << second_lanes) - 1 };
                let third_mask = if third_lanes == 16 { 0xffff } else { (1u16 << third_lanes) - 1 };
                let x0 = _mm512_maskz_loadu_ps(first_mask, input);
                let x1 = if panel_rows > 16 { _mm512_maskz_loadu_ps(second_mask, input.add(16)) } else { zero };
                let x2 = if panel_rows > 32 { _mm512_maskz_loadu_ps(third_mask, input.add(32)) } else { zero };
                macro_rules! accumulate {
                    ($output:literal) => {{
                        let w = _mm512_set1_ps(unsafe {
                            *weight.get_unchecked((first_output + $output) * width + column)
                        });
                        sums[$output][0] = _mm512_fmadd_ps(x0, w, sums[$output][0]);
                        // Short tails multiply zero-masked lanes rather than
                        // branching here: control flow in this loop keeps the
                        // accumulator panel out of registers.
                        sums[$output][1] = _mm512_fmadd_ps(x1, w, sums[$output][1]);
                        sums[$output][2] = _mm512_fmadd_ps(x2, w, sums[$output][2]);
                    }};
                }
                accumulate!(0);
                accumulate!(1);
                accumulate!(2);
                accumulate!(3);
                accumulate!(4);
                accumulate!(5);
                accumulate!(6);
                accumulate!(7);
            }
            for output in 0..8 {
                for (row_block, lanes) in [(0, first_lanes(panel_rows)), (16, second_lanes(panel_rows)), (32, third_lanes(panel_rows))] {
                    if lanes == 0 {
                        continue;
                    }
                    let mut values = [0.0f32; 16];
                    _mm512_storeu_ps(values.as_mut_ptr(), sums[output][row_block / 16]);
                    for lane in 0..lanes {
                        out[(first_row + row_block + lane) * 8 + output] = values[lane];
                    }
                }
            }
        }
        return;
    }

    // Output tails smaller than the eight-output register block are rare;
    // keep their output panel cache-resident, still streaming each weight once.
    let mut accumulated = vec![0.0f32; outputs * rows];
    for column in 0..width {
        for output in 0..outputs {
            let w = _mm512_set1_ps(weight[(first_output + output) * width + column]);
            for row in (0..rows).step_by(16) {
                let lanes = (rows - row).min(16);
                let mask = if lanes == 16 { 0xffff } else { (1u16 << lanes) - 1 };
                let x = _mm512_maskz_loadu_ps(mask, input_t.as_ptr().add(column * rows + row));
                let at = accumulated.as_mut_ptr().add(output * rows + row);
                let sum = _mm512_maskz_loadu_ps(mask, at);
                _mm512_mask_storeu_ps(at, mask, _mm512_fmadd_ps(x, w, sum));
            }
        }
    }
    for output in 0..outputs {
        for row in 0..rows {
            out[row * outputs + output] = accumulated[output * rows + row];
        }
    }

    fn first_lanes(rows: usize) -> usize {
        rows.min(16)
    }
    fn second_lanes(rows: usize) -> usize {
        rows.saturating_sub(16).min(16)
    }
    fn third_lanes(rows: usize) -> usize {
        rows.saturating_sub(32).min(16)
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn linear_output_block_avx512(
    _input_t: &[f32],
    _weight: &[f32],
    _out: &mut [f32],
    _first_output: usize,
    _outputs: usize,
    _rows: usize,
    _width: usize,
) {
    unreachable!("AVX-512 is unavailable outside x86_64")
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn linear_output_block_avx2(
    _input_t: &[f32],
    _weight: &[f32],
    _out: &mut [f32],
    _first_output: usize,
    _outputs: usize,
    _rows: usize,
    _width: usize,
) {
    unreachable!("AVX2 is unavailable outside x86_64")
}

#[derive(Clone)]
struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Linear {
    fn load(artifact: &GgufArtifact, source: &VisionLinear) -> Result<Self, String> {
        Ok(Self {
            weight: tensor(artifact, &source.weight)?,
            bias: optional_tensor(artifact, &source.bias)?,
        })
    }

    fn apply(&self, input: &[f32], rows: usize, width: usize) -> Result<Vec<f32>, String> {
        linear_apply(&self.weight, self.bias.as_ref(), input, rows, width)
    }
}

#[derive(Clone)]
struct Norm {
    weight: Option<Tensor>,
    bias: Option<Tensor>,
    epsilon: f32,
    layer: bool,
}

impl Norm {
    fn load(artifact: &GgufArtifact, source: &VisionNorm) -> Result<Self, String> {
        match source {
            VisionNorm::Layer {
                weight,
                bias,
                epsilon,
            } => Ok(Self {
                weight: Some(tensor(artifact, weight)?),
                bias: Some(tensor(artifact, bias)?),
                epsilon: *epsilon as f32,
                layer: true,
            }),
            VisionNorm::Rms { weight, epsilon } => Ok(Self {
                weight: optional_tensor(artifact, weight)?,
                bias: None,
                epsilon: *epsilon as f32,
                layer: false,
            }),
        }
    }

    fn apply(&self, values: &mut [f32], width: usize) {
        for row in values.chunks_exact_mut(width) {
            let (scale, shift) = if self.layer {
                let mean = row.iter().sum::<f32>() / width as f32;
                let variance =
                    row.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / width as f32;
                for x in row.iter_mut() {
                    *x -= mean;
                }
                (1.0 / (variance + self.epsilon).sqrt(), 0.0)
            } else {
                let mean_square = row.iter().map(|x| x * x).sum::<f32>() / width as f32;
                (1.0 / (mean_square + self.epsilon).sqrt(), 0.0)
            };
            for (i, x) in row.iter_mut().enumerate() {
                *x *= scale * self.weight.as_ref().map_or(1.0, |w| w.values[i]);
                *x += self.bias.as_ref().map_or(shift, |b| b.values[i]);
            }
        }
    }
}

pub fn erf(x: f32) -> f32 {
    let magnitude = x.abs();
    if magnitude < 0.84375 {
        if magnitude < 3.725290298461914e-9 {
            return 0.125 * (8.0 * x + 1.0270333290e+00 * x);
        }
        let z = x * x;
        let numerator = 1.2837916613e-01
            + z * (-3.2504209876e-01
                + z * (-2.8481749818e-02 + z * (-5.7702702470e-03 + z * (-2.3763017452e-05))));
        let denominator = 1.0
            + z * (3.9791721106e-01
                + z * (6.5022252500e-02
                    + z * (5.0813062117e-03 + z * (1.3249473704e-04 + z * (-3.9602282413e-06)))));
        return x + x * (numerator / denominator);
    }
    let mut positive = 1.0f32;
    if magnitude < 1.25 {
        let s = magnitude - 1.0;
        let numerator = -2.3621185683e-03
            + s * (4.1485610604e-01
                + s * (-3.7220788002e-01
                    + s * (3.1834661961e-01
                        + s * (-1.1089469492e-01
                            + s * (3.5478305072e-02 + s * (-2.1663755178e-03))))));
        let denominator = 1.0
            + s * (1.0642088205e-01
                + s * (5.4039794207e-01
                    + s * (7.1828655899e-02
                        + s * (1.2617121637e-01
                            + s * (1.3637083583e-02 + s * (1.1984500103e-02))))));
        let complement = (1.0 - 8.4506291151e-01) - numerator / denominator;
        positive = 1.0 - complement;
    } else if magnitude < 6.0 {
        let s = 1.0 / (magnitude * magnitude);
        let (numerator, denominator) = if magnitude < 2.857142925262451 {
            (
                -9.8649440333e-03
                    + s * (-6.9385856390e-01
                        + s * (-1.0558626175e+01
                            + s * (-6.2375331879e+01
                                + s * (-1.6239666748e+02
                                    + s * (-1.8460508728e+02
                                        + s * (-8.1287437439e+01 + s * (-9.8143291473e+00))))))),
                1.0 + s
                    * (1.9651271820e+01
                        + s * (1.3765776062e+02
                            + s * (4.3456588745e+02
                                + s * (6.4538726807e+02
                                    + s * (4.2900814819e+02
                                        + s * (1.0863500214e+02
                                            + s * (6.5702495575e+00
                                                + s * (-6.0424413532e-02)))))))),
            )
        } else {
            (
                -9.8649431020e-03
                    + s * (-7.9928326607e-01
                        + s * (-1.7757955551e+01
                            + s * (-1.6063638306e+02
                                + s * (-6.3756646729e+02
                                    + s * (-1.0250950928e+03 + s * (-4.8351919556e+02)))))),
                1.0 + s
                    * (3.0338060379e+01
                        + s * (3.2579251099e+02
                            + s * (1.5367296143e+03
                                + s * (3.1998581543e+03
                                    + s * (2.5530502930e+03
                                        + s * (4.7452853394e+02 + s * (-2.2440952301e+01))))))),
            )
        };
        // The truncation has at most 11 significant bits on [1.25, 6), so
        // z * z is exact; the residual restores the discarded fraction.
        let z = (magnitude * 256.0) as i32 as f32 / 256.0;
        let complement = (-z * z - 0.5625).exp()
            * ((z - magnitude) * (z + magnitude) + numerator / denominator).exp()
            / magnitude;
        positive = 1.0 - complement;
    }
    if x.is_nan() {
        x
    } else if x < 0.0 {
        -positive
    } else {
        positive
    }
}

/// The portable erf-form `gelu`: `0.5 * x * (1 + erf(x / sqrt(2)))`.
#[inline(always)]
pub fn gelu_erf(value: f32) -> f32 {
    0.5 * value * (1.0 + erf(value * core::f32::consts::FRAC_1_SQRT_2))
}

fn activation(kind: VisionActivation, x: f32) -> f32 {
    match kind {
        VisionActivation::GeluErf => gelu_erf(x),
        VisionActivation::GeluTanh => {
            let z = 0.7978845608028654 * (x + 0.044715 * x * x * x);
            0.5 * x * (1.0 + z.tanh())
        }
        VisionActivation::GeluQuick => x / (1.0 + (-1.702 * x).exp()),
        VisionActivation::ReluSquared => x.max(0.0).powi(2),
        VisionActivation::Silu => x / (1.0 + (-x).exp()),
    }
}

#[derive(Clone)]
struct Block {
    attention_norm: Norm,
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    feedforward_norm: Norm,
    up: Linear,
    gate: Option<Linear>,
    activation: VisionActivation,
    down: Linear,
}

#[derive(Clone)]
struct Convolution {
    weight: Tensor,
    bias: Tensor,
}

/// Decoded qwen3a audio tower weights and its CPU reference execution.
pub struct Qwen3aCpuEncoder {
    description: AudioDescription,
    convolutions: Vec<Convolution>,
    convolution_output: Linear,
    positions: Tensor,
    blocks: Vec<Block>,
    output_norm: Norm,
    projector_up: Linear,
    projector_activation: VisionActivation,
    projector_down: Linear,
}

impl Qwen3aCpuEncoder {
    pub fn load(artifact: &GgufArtifact, description: &AudioDescription) -> Result<Self, String> {
        let convolutions = description
            .convolutions
            .iter()
            .map(|x| {
                Ok(Convolution {
                    weight: tensor(artifact, &x.weight)?,
                    bias: tensor(artifact, &x.bias)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let AudioPositions::RepeatPerChunk { table } = &description.positions;
        let positions = tensor(artifact, table)?;
        let block_indices = (0..description.blocks.len()).collect::<Vec<_>>();
        let blocks = pool::par_for_results(&block_indices, |&index| {
            let source = &description.blocks[index];
            let (up, gate) = match &source.feedforward.up {
                VisionUp::Plain(up) => (up, None),
                VisionUp::Gated { gate, up, .. } => (up, Some(gate)),
            };
            Ok::<Block, String>(Block {
                attention_norm: Norm::load(artifact, &source.attention_norm)?,
                query: Linear::load(artifact, &source.attention.query)?,
                key: Linear::load(artifact, &source.attention.key)?,
                value: Linear::load(artifact, &source.attention.value)?,
                output: Linear::load(artifact, &source.attention.output)?,
                feedforward_norm: Norm::load(artifact, &source.feedforward_norm)?,
                up: Linear::load(artifact, up)?,
                gate: gate.map(|g| Linear::load(artifact, g)).transpose()?,
                activation: source.feedforward.activation,
                down: Linear::load(artifact, &source.feedforward.down)?,
            })
        })?;
        let (projector_up, projector_gate) = match &description.projector.up {
            VisionUp::Plain(up) => (up, None),
            VisionUp::Gated { gate, up, .. } => (up, Some(gate)),
        };
        if projector_gate.is_some() {
            return Err("qwen3a projector must not be gated".into());
        }
        Ok(Self {
            convolution_output: Linear::load(artifact, &description.convolution_output)?,
            output_norm: Norm::load(artifact, &description.output_norm)?,
            projector_up: Linear::load(artifact, projector_up)?,
            projector_activation: description.projector.activation,
            projector_down: Linear::load(artifact, &description.projector.down)?,
            description: description.clone(),
            convolutions,
            positions,
            blocks,
        })
    }

    fn conv2d(
        &self,
        input: &[f32],
        width: usize,
        height: usize,
        channels: usize,
        convolution: &Convolution,
    ) -> Result<(Vec<f32>, usize, usize, usize), String> {
        let out_width = (width - 1) / 2 + 1;
        let out_height = (height - 1) / 2 + 1;
        let out_channels = convolution.weight.shape[0];
        let positions = out_width * out_height;
        let kernel = channels * 9;
        let mut columns = vec![0.0f32; positions * kernel];
        for oy in 0..out_height {
            for ox in 0..out_width {
                let row = (oy * out_width + ox) * kernel;
                for ic in 0..channels {
                    for ky in 0..3 {
                        let y = oy * 2 + ky;
                        if y == 0 || y > height {
                            continue;
                        }
                        let y = y - 1;
                        for kx in 0..3 {
                            let x = ox * 2 + kx;
                            if x == 0 || x > width {
                                continue;
                            }
                            let x = x - 1;
                            columns[row + ic * 9 + ky * 3 + kx] =
                                input[(ic * height + y) * width + x];
                        }
                    }
                }
            }
        }
        let projected = linear_apply(
            &convolution.weight,
            Some(&convolution.bias),
            &columns,
            positions,
            kernel,
        )?;
        let mut output = vec![0.0f32; out_channels * out_height * out_width];
        for position in 0..positions {
            let oy = position / out_width;
            let ox = position % out_width;
            for oc in 0..out_channels {
                let x = projected[position * out_channels + oc];
                output[(oc * out_height + oy) * out_width + ox] = gelu_erf(x);
            }
        }
        Ok((output, out_width, out_height, out_channels))
    }

    fn attention(
        &self,
        block: &Block,
        input: &[f32],
        rows: usize,
        width: usize,
        windows: &[usize],
    ) -> Result<Vec<f32>, String> {
        let heads = self.description.blocks[0].attention.heads as usize;
        let head_width = self.description.blocks[0].attention.width as usize;
        let scale = self.description.blocks[0].attention.scale as f32;
        let q = block.query.apply(input, rows, width)?;
        let k = block.key.apply(input, rows, width)?;
        let v = block.value.apply(input, rows, width)?;
        let mut mixed = vec![0.0f32; rows * width];
        let mut first = 0usize;
        for &window in windows {
            let end = first + window;
            for head in 0..heads {
                let base = head * head_width;
                for row in first..end {
                    let qrow = &q[row * width + base..row * width + base + head_width];
                    let mut scores = Vec::with_capacity(window);
                    let mut maximum = f32::NEG_INFINITY;
                    for col in first..end {
                        let krow = &k[col * width + base..col * width + base + head_width];
                        let score = qrow.iter().zip(krow).map(|(a, b)| a * b).sum::<f32>() * scale;
                        maximum = maximum.max(score);
                        scores.push(score);
                    }
                    let mut total = 0.0f32;
                    for score in &mut scores {
                        *score = (*score - maximum).exp();
                        total += *score;
                    }
                    for d in 0..head_width {
                        let mut out = 0.0f32;
                        for (offset, score) in scores.iter().enumerate() {
                            out += score * v[(first + offset) * width + base + d];
                        }
                        mixed[row * width + base + d] = out / total;
                    }
                }
            }
            first = end;
        }
        block.output.apply(&mixed, rows, width)
    }

    /// Encode one clip's mel-major features into decoder-width rows.
    pub fn encode(
        &self,
        features: &[f32],
        frames: usize,
        windows: &[usize],
    ) -> Result<Vec<f32>, String> {
        let mel = self.description.preprocessing.mel_bins as usize;
        let chunk_frames = self.description.preprocessing.chunk_frames as usize;
        if features.len() != mel * frames || frames == 0 {
            return Err("audio feature geometry mismatch".into());
        }
        let chunks = frames.div_ceil(chunk_frames);
        let mut hidden_rows = Vec::new();
        for chunk in 0..chunks {
            let valid = chunk_frames.min(frames - chunk * chunk_frames);
            let mut current = vec![0.0f32; mel * chunk_frames];
            for m in 0..mel {
                let source = m * frames + chunk * chunk_frames;
                let target = m * chunk_frames;
                current[target..target + valid].copy_from_slice(&features[source..source + valid]);
            }
            let mut width = chunk_frames;
            let mut height = mel;
            let mut channels = 1;
            for convolution in &self.convolutions {
                let next = self.conv2d(&current, width, height, channels, convolution)?;
                current = next.0;
                width = next.1;
                height = next.2;
                channels = next.3;
            }
            let rows = width;
            let flattened = channels * height;
            let mut columns = vec![0.0f32; rows * flattened];
            for row in 0..rows {
                for oc in 0..channels {
                    for h in 0..height {
                        columns[row * flattened + h + height * oc] =
                            current[(oc * height + h) * width + row];
                    }
                }
            }
            let mut encoded = self.convolution_output.apply(&columns, rows, flattened)?;
            let hidden = self.description.hidden as usize;
            for row in 0..rows {
                for d in 0..hidden {
                    encoded[row * hidden + d] += self.positions.values[row * hidden + d];
                }
            }
            hidden_rows.extend(encoded);
        }

        let hidden = self.description.hidden as usize;
        let valid_rows = self
            .description
            .output_rows(frames)
            .map_err(|e| e.to_string())?;
        hidden_rows.truncate(valid_rows * hidden);
        let mut states = hidden_rows;
        let mut attention_windows = Vec::new();
        let rows_per_window = self
            .description
            .output_rows(self.description.preprocessing.window_frames as usize)
            .map_err(|e| e.to_string())?;
        for &window in windows {
            let rows = self
                .description
                .output_rows(window)
                .map_err(|e| e.to_string())?;
            let mut remaining = rows;
            while remaining >= rows_per_window {
                attention_windows.push(rows_per_window);
                remaining -= rows_per_window;
            }
            if remaining > 0 {
                attention_windows.push(remaining);
            }
        }
        if attention_windows.iter().sum::<usize>() != valid_rows {
            return Err("audio attention windows do not cover output rows".into());
        }

        for block in &self.blocks {
            let mut normalized = states.clone();
            block.attention_norm.apply(&mut normalized, hidden);
            let attention =
                self.attention(block, &normalized, valid_rows, hidden, &attention_windows)?;
            for (x, y) in states.iter_mut().zip(attention) {
                *x += y;
            }
            let mut normalized = states.clone();
            block.feedforward_norm.apply(&mut normalized, hidden);
            let intermediate_width = block.up.weight.shape[0];
            let mut ff = block.up.apply(&normalized, valid_rows, hidden)?;
            if let Some(gate) = &block.gate {
                let gate = gate.apply(&normalized, valid_rows, hidden)?;
                for (x, g) in ff.iter_mut().zip(gate) {
                    *x *= g;
                }
            }
            for x in &mut ff {
                *x = activation(block.activation, *x);
            }
            let ff = block.down.apply(&ff, valid_rows, intermediate_width)?;
            for (x, y) in states.iter_mut().zip(ff) {
                *x += y;
            }
        }
        self.output_norm.apply(&mut states, hidden);
        let intermediate_width = self.projector_up.weight.shape[0];
        let mut projected = self.projector_up.apply(&states, valid_rows, hidden)?;
        for x in &mut projected {
            *x = activation(self.projector_activation, *x);
        }
        self.projector_down
            .apply(&projected, valid_rows, intermediate_width)
    }
}
