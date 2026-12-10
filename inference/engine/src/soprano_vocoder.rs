//! Experimental host CPU execution of Soprano's Vocos decoder.
//!
//! The decoder consumes the backbone hidden row that selected each codec
//! frame. It is host-owned while the numerical executor's native audio-output
//! path is built; the implementation follows the upstream Vocos geometry
//! exactly and returns one PCM WAV container.

use crate::audio_encoder::{decode_values, linear_apply, Tensor};
use magnitude_artifacts::gguf::GgufArtifact;

fn tensor(artifact: &GgufArtifact, name: &str) -> Result<Tensor, String> {
    let slice = artifact
        .tensor(name)
        .map_err(|error| format!("{name}: {error}"))?;
    let elements = slice
        .shape
        .iter()
        .try_fold(1usize, |a, &x| {
            a.checked_mul(usize::try_from(x).ok()?).filter(|x| *x > 0)
        })
        .ok_or_else(|| format!("{name}: invalid tensor shape"))?;
    let bytes = slice
        .read()
        .map_err(|error| format!("{name}: {error}"))?;
    let values = decode_values(&bytes, elements, slice.encoding, name)?;
    Ok(Tensor {
        shape: slice.shape.iter().map(|&x| x as usize).collect(),
        values,
    })
}

fn layernorm(rows: &mut [f32], width: usize, weight: &[f32], bias: &[f32]) {
    for row in rows.chunks_exact_mut(width) {
        let mean = row.iter().map(|&x| f64::from(x)).sum::<f64>() as f32 / width as f32;
        let variance = row
            .iter()
            .map(|&x| {
                let centered = x - mean;
                f64::from(centered * centered)
            })
            .sum::<f64>() as f32
            / width as f32;
        let scale = (variance + 1e-6).sqrt().recip();
        for ((x, &w), &b) in row.iter_mut().zip(weight).zip(bias) {
            *x = (*x - mean) * scale * w + b;
        }
    }
}

fn linear_rows(
    input: &[f32],
    rows: usize,
    width: usize,
    weight: &Tensor,
    bias: &Tensor,
    outputs: usize,
) -> Result<Vec<f32>, String> {
    if weight.shape.first().copied() != Some(outputs) || bias.values.len() != outputs {
        return Err("vocos linear shape mismatch".into());
    }
    linear_apply(weight, Some(bias), input, rows, width)
}
fn depthwise_conv3(input: &[f32], rows: usize, channels: usize, weight: &Tensor, bias: &Tensor) -> Result<Vec<f32>, String> {
    if input.len() != rows * channels
        || weight.values.len() != channels * 3
        || bias.values.len() != channels
    {
        return Err("vocos depthwise convolution shape mismatch".into());
    }
    let mut out = vec![0.0f32; input.len()];
    for row in 0..rows {
        for channel in 0..channels {
            let mut sum = bias.values[channel];
            for offset in 0..3 {
                let source = row + offset;
                if source > 0 && source < rows + 1 {
                    let source = source - 1;
                    sum += input[source * channels + channel] * weight.values[channel * 3 + offset];
                }
            }
            out[row * channels + channel] = sum;
        }
    }
    Ok(out)
}

fn gelu_erf(x: &mut [f32]) {
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    for value in x {
        *value = 0.5 * *value * (1.0 + erf(*value * INV_SQRT2));
    }
}

fn erf(x: f32) -> f32 {
    crate::audio_encoder::erf(x)
}
fn upsample(features: &[Vec<f32>], factor: usize) -> Result<Vec<f32>, String> {
    if features.len() < 2 || features.iter().any(|row| row.len() != features[0].len()) {
        return Err("Soprano needs at least two equal-width feature rows".into());
    }
    let frames = features.len();
    let width = features[0].len();
    let rows = factor * (frames - 1) + 1;
    let mut out = vec![0.0f32; rows * width];
    for frame in 0..frames - 1 {
        for part in 0..factor {
            let alpha = part as f32 / factor as f32;
            let target = (factor * frame + part) * width;
            for column in 0..width {
                out[target + column] = (1.0 - alpha) * features[frame][column]
                    + alpha * features[frame + 1][column];
            }
        }
    }
    let last = (rows - 1) * width;
    out[last..last + width].copy_from_slice(&features[frames - 1]);
    Ok(out)
}

pub struct SopranoVocoder {
    input: Tensor,
    input_bias: Tensor,
    norm: Tensor,
    norm_bias: Tensor,
    blocks: Vec<VocosBlock>,
    output_norm: Tensor,
    output_norm_bias: Tensor,
    output: Tensor,
    output_bias: Tensor,
}

struct VocosBlock {
    gamma: Tensor,
    depthwise: Tensor,
    depthwise_bias: Tensor,
    norm: Tensor,
    norm_bias: Tensor,
    pw1: Tensor,
    pw1_bias: Tensor,
    pw2: Tensor,
    pw2_bias: Tensor,
}

impl SopranoVocoder {
    pub fn load(artifact: &GgufArtifact) -> Result<Self, String> {
        let blocks = (0..32)
            .take_while(|index| artifact.directory().tensor(&format!("a.gen.wav.up.blk.{index}.gamma")).is_some())
            .map(|index| {
                let prefix = format!("a.gen.wav.up.blk.{index}.");
                let tensor = |name| tensor(artifact, &format!("{prefix}{name}"));
                Ok(VocosBlock {
                    gamma: tensor("gamma")?,
                    depthwise: tensor("dwconv.weight")?,
                    depthwise_bias: tensor("dwconv.bias")?,
                    norm: tensor("norm.weight")?,
                    norm_bias: tensor("norm.bias")?,
                    pw1: tensor("pw1.weight")?,
                    pw1_bias: tensor("pw1.bias")?,
                    pw2: tensor("pw2.weight")?,
                    pw2_bias: tensor("pw2.bias")?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        if blocks.is_empty() {
            return Err("Soprano projector has no Vocos blocks".into());
        }
        Ok(Self {
            input: tensor(artifact, "a.gen.wav.input.weight")?,
            input_bias: tensor(artifact, "a.gen.wav.input.bias")?,
            norm: tensor(artifact, "a.gen.wav.norm.weight")?,
            norm_bias: tensor(artifact, "a.gen.wav.norm.bias")?,
            blocks,
            output_norm: tensor(artifact, "a.gen.wav.output_norm.weight")?,
            output_norm_bias: tensor(artifact, "a.gen.wav.output_norm.bias")?,
            output: tensor(artifact, "a.gen.wav.output.weight")?,
            output_bias: tensor(artifact, "a.gen.wav.output.bias")?,
        })
    }

    /// Decode raw executor feature rows into 16-bit mono PCM WAV bytes at
    /// 32 kHz. Executor rows are backend activations: F32 or BF16. Their
    /// width is inferred from this projector's input width.
    pub fn wav_rows(&self, rows: &[Vec<u8>]) -> Result<Vec<u8>, String> {
        let hidden = self.input.values.len() / self.input_bias.values.len();
        let features = rows
            .iter()
            .map(|row| {
                if row.len() == hidden * 4 {
                    Ok(row
                        .chunks_exact(4)
                        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four bytes")))
                        .collect::<Vec<_>>())
                } else if row.len() == hidden * 2 {
                    Ok(row
                        .chunks_exact(2)
                        .map(|bytes| {
                            f32::from_bits(
                                u32::from(u16::from_le_bytes(bytes.try_into().expect("two bytes"))) << 16,
                            )
                        })
                        .collect::<Vec<_>>())
                } else {
                    Err(format!(
                        "Soprano feature row has {} bytes, expected {hidden} F32 or BF16 values",
                        row.len()
                    ))
                }
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.wav(&features)
    }

    /// Decode hidden rows into 16-bit mono PCM WAV bytes at 32 kHz.
    pub fn wav(&self, features: &[Vec<f32>]) -> Result<Vec<u8>, String> {
        let pcm = self.decode(features)?;
        let data_len = pcm.len() * 2;
        let mut wav = Vec::with_capacity(44 + data_len);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36u32 + data_len as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&32000u32.to_le_bytes());
        wav.extend_from_slice(&64000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data_len as u32).to_le_bytes());
        for value in pcm {
            wav.extend_from_slice(&((value.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
        }
        Ok(wav)
    }

    fn decode(&self, features: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        let hidden = features[0].len();
        let width = self.input_bias.values.len();
        let upsampled = upsample(features, 4)?;
        let rows = upsampled.len() / hidden;
        let mut cur = linear_rows(&upsampled, rows, hidden, &self.input, &self.input_bias, width)?;
        layernorm(&mut cur, width, &self.norm.values, &self.norm_bias.values);
        for block in &self.blocks {
            let residual = cur.clone();
            cur = depthwise_conv3(&cur, rows, width, &block.depthwise, &block.depthwise_bias)?;
            layernorm(&mut cur, width, &block.norm.values, &block.norm_bias.values);
            cur = linear_rows(&cur, rows, width, &block.pw1, &block.pw1_bias, block.pw1_bias.values.len())?;
            gelu_erf(&mut cur);
            cur = linear_rows(&cur, rows, block.pw1_bias.values.len(), &block.pw2, &block.pw2_bias, width)?;
            for ((current, residual), gamma) in cur.iter_mut().zip(residual).zip(block.gamma.values.iter().cycle()) {
                *current = residual + *current * gamma;
            }
        }
        layernorm(&mut cur, width, &self.output_norm.values, &self.output_norm_bias.values);
        let spectrum_width = self.output_bias.values.len();
        let spectrum = linear_rows(&cur, rows, width, &self.output, &self.output_bias, spectrum_width)?;
        let bins = spectrum_width / 2;
        let mut real = Vec::with_capacity(rows * bins);
        let mut imag = Vec::with_capacity(rows * bins);
        for row in spectrum.chunks_exact(spectrum_width) {
            for (&magnitude, &phase) in row[..bins].iter().zip(&row[bins..]) {
                let magnitude = magnitude.exp().min(100.0);
                real.push(magnitude * phase.cos());
                imag.push(magnitude * phase.sin());
            }
        }
        istft_overlap_add(&real, &imag, rows, bins)
    }
}

fn istft_overlap_add(real: &[f32], imag: &[f32], frames: usize, bins: usize) -> Result<Vec<f32>, String> {
    let n_fft = (bins - 1) * 2;
    let hop = n_fft / 4;
    if n_fft.count_ones() != 1 || real.len() != frames * bins || imag.len() != frames * bins {
        return Err("invalid Soprano spectrum shape".into());
    }
    let window = (0..n_fft)
        .map(|n| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * n as f32 / n_fft as f32).cos())
        .collect::<Vec<_>>();
    let total = (frames - 1) * hop + n_fft;
    let mut pcm = vec![0.0f32; total];
    let mut envelope = vec![0.0f32; total];
    for frame in 0..frames {
        let mut spectrum = vec![(0.0f32, 0.0f32); n_fft];
        for bin in 0..bins {
            let index = frame * bins + bin;
            spectrum[bin] = (real[index], imag[index]);
            if bin > 0 && bin < bins - 1 {
                spectrum[n_fft - bin] = (real[index], -imag[index]);
            }
        }
        let inverse = inverse_fft(&spectrum);
        let start = frame * hop;
        for n in 0..n_fft {
            let value = inverse[n] * window[n];
            pcm[start + n] += value;
            envelope[start + n] += window[n] * window[n];
        }
    }
    for (value, envelope) in pcm.iter_mut().zip(envelope) {
        if envelope > 1e-8 {
            *value /= envelope;
        }
    }
    let half = n_fft / 2;
    let trimmed = if total > n_fft { &pcm[half..total - half] } else { &[] };
    Ok(trimmed[..((frames - 1) * hop).min(trimmed.len())].to_vec())
}

/// Inverse complex FFT for power-of-two inputs, scaled by 1/N. Returns the
/// real component; Soprano's Hermitian spectrum makes the imaginary component
/// numerical noise.
fn inverse_fft(spectrum: &[(f32, f32)]) -> Vec<f32> {
    let len = spectrum.len();
    let bits = len.trailing_zeros();
    let mut data = vec![(0.0f32, 0.0f32); len];
    for (index, &value) in spectrum.iter().enumerate() {
        data[index.reverse_bits() >> (usize::BITS - bits)] = value;
    }
    let mut width = 2;
    while width <= len {
        let half = width / 2;
        let angle_step = 2.0 * std::f32::consts::PI / width as f32;
        for start in (0..len).step_by(width) {
            for j in 0..half {
                let angle = angle_step * j as f32;
                let twiddle = (angle.cos(), angle.sin());
                let a = data[start + j];
                let (br, bi) = data[start + j + half];
                let product = (br * twiddle.0 - bi * twiddle.1, br * twiddle.1 + bi * twiddle.0);
                data[start + j] = (a.0 + product.0, a.1 + product.1);
                data[start + j + half] = (a.0 - product.0, a.1 - product.1);
            }
        }
        width *= 2;
    }
    data.iter().map(|&(real, _)| real / len as f32).collect()
}
