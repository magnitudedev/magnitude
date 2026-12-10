//! Audio encoder/projector descriptions.
//!
//! The structures here describe the numerical ownership of an audio tower
//! without naming one artifact's tensor policy. Families bind artifact weights
//! into them; input preparation and execution consume only this contract.

use crate::{
    ActivationDType, DefinitionError, VisionFeedForward, VisionLinear, VisionNorm, VisionUp,
    WeightDescriptor, checked_product, expect_shape,
};
use magnitude_artifacts::AudioProcessorConfig;
use serde::{Deserialize, Serialize};

/// Host feature extraction and encoder chunking geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioPreprocessing {
    pub sample_rate: u64,
    pub n_fft: u64,
    pub hop_length: u64,
    pub mel_bins: u64,
    /// Mel frames in one convolution chunk (`n_window * 2` in qwen3a).
    pub chunk_frames: u64,
    /// Mel frames in one inference attention window (`n_window_infer` in
    /// qwen3a). Longer clips are consecutive windows of at most this length.
    pub window_frames: u64,
}

impl AudioPreprocessing {
    fn validate(&self) -> Result<(), DefinitionError> {
        if self.sample_rate == 0
            || self.n_fft == 0
            || self.n_fft % 2 != 0
            || self.hop_length == 0
            || self.mel_bins == 0
            || self.chunk_frames == 0
            || self.window_frames == 0
            || self.window_frames % self.chunk_frames != 0
        {
            return Err(DefinitionError::new("invalid audio preprocessing"));
        }
        checked_product(&[self.mel_bins, self.window_frames])?;
        Ok(())
    }

    /// The host processor contract corresponding to this numerical geometry.
    pub fn processor_config(&self) -> Result<AudioProcessorConfig, DefinitionError> {
        self.validate()?;
        let size = |value: u64, what: &str| {
            usize::try_from(value)
                .map_err(|_| DefinitionError::new(format!("audio {what} exceeds host domain")))
        };
        let config = AudioProcessorConfig {
            sample_rate: size(self.sample_rate, "sample rate")?,
            n_fft: size(self.n_fft, "FFT size")?,
            hop_length: size(self.hop_length, "hop length")?,
            mel_bins: size(self.mel_bins, "mel-bin count")?,
            window_frames: size(self.window_frames, "window length")?,
        };
        Ok(config)
    }
}

/// Output length of one stride-2, kernel-3, padding-1 convolution.
fn conv2d_out(length: u64) -> u64 {
    if length == 0 { 0 } else { (length - 1) / 2 + 1 }
}

fn conv3_out(length: u64) -> u64 {
    conv2d_out(conv2d_out(conv2d_out(length)))
}

/// Encoder output rows of one clip of `frames` mel frames, with the final
/// partial convolution chunk evaluated without its zero padding.
pub fn audio_output_rows(frames: u64, chunk_frames: u64) -> Result<u64, DefinitionError> {
    if frames == 0 || chunk_frames == 0 {
        return Err(DefinitionError::new("audio frame geometry is empty"));
    }
    let full = frames / chunk_frames;
    let tail = frames % chunk_frames;
    let full_rows = full
        .checked_mul(conv3_out(chunk_frames))
        .ok_or_else(|| DefinitionError::new("audio output row count overflows"))?;
    let tail_rows = if tail == 0 { 0 } else { conv3_out(tail) };
    full_rows
        .checked_add(tail_rows)
        .ok_or_else(|| DefinitionError::new("audio output row count overflows"))
}

/// One stride-2 3×3 convolution of the audio stem.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioConvolution {
    /// `[out_channels, in_channels, 3, 3]`.
    pub weight: WeightDescriptor,
    /// `[out_channels]`.
    pub bias: WeightDescriptor,
}

impl AudioConvolution {
    fn validate(&self, out_channels: u64, in_channels: u64) -> Result<(), DefinitionError> {
        expect_shape(
            &self.weight,
            &[out_channels, in_channels, 3, 3],
            "audio convolution",
        )?;
        expect_shape(&self.bias, &[out_channels], "audio convolution bias")
    }

    fn channels(&self) -> u64 {
        self.weight.shape.first().copied().unwrap_or(0)
    }
}

/// Full-attention transformer row mixer of an audio tower. Attention windows
/// are the inference windows declared in [`AudioPreprocessing`]; there is no
/// rotary or relative position term inside the transformer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioAttention {
    pub heads: u64,
    /// Key and value heads; query head `h` reads head `h / (heads / kv_heads)`.
    pub kv_heads: u64,
    /// Head width.
    pub width: u64,
    /// Attention logit scale.
    pub scale: f64,
    pub query: VisionLinear,
    pub key: VisionLinear,
    pub value: VisionLinear,
    pub output: VisionLinear,
}

/// One pre-norm transformer block: attention residual, then feed-forward
/// residual.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioBlock {
    pub attention_norm: VisionNorm,
    pub attention: AudioAttention,
    pub feedforward_norm: VisionNorm,
    pub feedforward: VisionFeedForward,
}

/// How the encoder positions its convolution output rows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioPositions {
    /// Repeat the first rows of one learned table for every convolution
    /// chunk: positions restart at each chunk, they do not advance across the
    /// whole clip (qwen3a).
    RepeatPerChunk { table: WeightDescriptor },
}

/// A convolution-stem/transformer/MLP audio tower whose output rows enter
/// the decoder directly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioDescription {
    /// Element of the tower's published intermediates. The residual stream
    /// and the audio features are F32.
    pub activation_dtype: ActivationDType,
    /// Width of the tower's residual stream.
    pub hidden: u64,
    /// Width of the audio features (the decoder's hidden width).
    pub output_hidden: u64,
    pub preprocessing: AudioPreprocessing,
    /// Exactly three stride-2 convolutions.
    pub convolutions: Vec<AudioConvolution>,
    /// `[hidden, channels · frequency_rows]` projection of the flattened
    /// convolution output.
    pub convolution_output: VisionLinear,
    pub positions: AudioPositions,
    pub blocks: Vec<AudioBlock>,
    pub output_norm: VisionNorm,
    /// Two-layer MLP projector; its down projection produces `output_hidden`.
    pub projector: VisionFeedForward,
}

impl AudioDescription {
    /// Encoder output rows of one clip of `frames` mel frames.
    pub fn output_rows(&self, frames: usize) -> Result<usize, DefinitionError> {
        let rows = audio_output_rows(frames as u64, self.preprocessing.chunk_frames)?;
        usize::try_from(rows)
            .map_err(|_| DefinitionError::new("audio output rows exceed host domain"))
    }

    /// The host processor contract this tower consumes.
    pub fn audio_processor_config(&self) -> Result<AudioProcessorConfig, DefinitionError> {
        self.preprocessing.processor_config()
    }

    fn validate_feedforward(
        feedforward: &VisionFeedForward,
        input_width: u64,
        output_width: u64,
        role: &str,
    ) -> Result<(), DefinitionError> {
        let intermediate = feedforward.intermediate();
        if intermediate == 0 {
            return Err(DefinitionError::new("invalid audio feed-forward width"));
        }
        match &feedforward.up {
            VisionUp::Plain(up) => up.validate(intermediate, input_width, role)?,
            VisionUp::Gated { gate, up, limit } => {
                if limit.is_some_and(|limit| !limit.is_finite() || limit <= 0.0) {
                    return Err(DefinitionError::new("invalid audio feed-forward limit"));
                }
                gate.validate(intermediate, input_width, role)?;
                up.validate(intermediate, input_width, role)?;
            }
        }
        feedforward.down.validate(output_width, intermediate, role)
    }

    fn validate_attention(&self, attention: &AudioAttention) -> Result<(), DefinitionError> {
        let hidden = self.hidden;
        let inner = checked_product(&[attention.heads, attention.width])?;
        let kv_inner = checked_product(&[attention.kv_heads, attention.width])?;
        if attention.heads == 0
            || attention.kv_heads == 0
            || attention.heads % attention.kv_heads != 0
            || attention.width == 0
            || !attention.scale.is_finite()
            || attention.scale <= 0.0
        {
            return Err(DefinitionError::new("invalid audio attention"));
        }
        attention.query.validate(inner, hidden, "audio query")?;
        attention.key.validate(kv_inner, hidden, "audio key")?;
        attention.value.validate(kv_inner, hidden, "audio value")?;
        attention.output.validate(hidden, inner, "audio attention output")
    }

    pub fn validate(&self) -> Result<(), DefinitionError> {
        self.preprocessing.validate()?;
        if self.hidden == 0
            || self.output_hidden == 0
            || self.convolutions.len() != 3
            || self.blocks.is_empty()
        {
            return Err(DefinitionError::new("invalid audio description"));
        }
        let channels = self.convolutions[0].channels();
        if channels == 0 {
            return Err(DefinitionError::new("audio convolution has no channels"));
        }
        let mut input_channels = 1;
        for convolution in &self.convolutions {
            convolution.validate(channels, input_channels)?;
            input_channels = channels;
        }
        let frequency_rows = conv3_out(self.preprocessing.mel_bins);
        let flattened = checked_product(&[channels, frequency_rows])?;
        self.convolution_output
            .validate(self.hidden, flattened, "audio convolution output")?;
        let chunk_rows = audio_output_rows(
            self.preprocessing.chunk_frames,
            self.preprocessing.chunk_frames,
        )?;
        match &self.positions {
            AudioPositions::RepeatPerChunk { table } => {
                let rows = table.shape.first().copied().unwrap_or(0);
                if rows < chunk_rows {
                    return Err(DefinitionError::new(
                        "audio position table does not cover one convolution chunk",
                    ));
                }
                expect_shape(table, &[rows, self.hidden], "audio position table")?;
            }
        }
        for block in &self.blocks {
            block
                .attention_norm
                .validate(self.hidden, "audio attention norm")?;
            self.validate_attention(&block.attention)?;
            block
                .feedforward_norm
                .validate(self.hidden, "audio feed-forward norm")?;
            Self::validate_feedforward(
                &block.feedforward,
                self.hidden,
                self.hidden,
                "audio feed-forward",
            )?;
        }
        self.output_norm
            .validate(self.hidden, "audio output norm")?;
        Self::validate_feedforward(
            &self.projector,
            self.hidden,
            self.output_hidden,
            "audio projector",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::audio_output_rows;

    #[test]
    fn qwen3a_output_rows_match_the_convolution_chunk_geometry() {
        assert_eq!(audio_output_rows(1, 100).unwrap(), 1);
        assert_eq!(audio_output_rows(32, 100).unwrap(), 4);
        assert_eq!(audio_output_rows(100, 100).unwrap(), 13);
        assert_eq!(audio_output_rows(332, 100).unwrap(), 43);
        assert_eq!(audio_output_rows(800, 100).unwrap(), 104);
        assert_eq!(audio_output_rows(900, 100).unwrap(), 117);
    }
}
