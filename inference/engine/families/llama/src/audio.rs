//! The Qwen3-ASR audio encoder/projector (`qwen3a`).

use crate::Error;
use magnitude_artifacts::gguf::{Directory, Scalar, Value, PROJECTOR_ARCHITECTURE};
use magnitude_family_common::ProjectorMetadata;
use magnitude_family_contracts::{
    ActivationDType, AudioAttention, AudioBlock, AudioConvolution, AudioDescription,
    AudioPositions, AudioPreprocessing, VisionActivation, VisionFeedForward, VisionLinear,
    VisionNorm, VisionUp, WeightDescriptor,
};

fn invalid(message: impl Into<String>) -> Error {
    Error::Geometry(format!("qwen3a audio projector: {}", message.into()))
}

fn invalid_soprano(message: impl Into<String>) -> Error {
    Error::Geometry(format!("soprano audio projector: {}", message.into()))
}

fn linear(weight: WeightDescriptor, bias: Option<WeightDescriptor>) -> VisionLinear {
    VisionLinear {
        weight,
        bias,
        clamp: None,
    }
}

/// Validate the generated-audio projector metadata of Soprano's codec-token
/// backbone. The vocoder's tensor inventory remains owned by the host loader;
/// this family admission check is the contract that the artifact is actually
/// a Soprano projector whose conditioning width feeds this decoder.
pub fn validate_soprano_projector(directory: &Directory, target_width: u64) -> Result<(), Error> {
    if directory
        .value("general.architecture")
        .and_then(Value::string)
        != Some(PROJECTOR_ARCHITECTURE)
        || directory.value("general.type").and_then(Value::string) != Some("mmproj")
    {
        return Err(Error::Projector);
    }
    if !matches!(
        directory.value("clip.has_gen_audio_encoder"),
        Some(Value::Scalar(Scalar::Bool(true)))
    ) {
        return Err(invalid_soprano("not a generated-audio projector"));
    }
    let meta = ProjectorMetadata::new(directory);
    meta.ignore("clip.has_gen_audio_encoder");
    if meta.string("clip.gen.audio.projector_type")? != "soprano" {
        return Err(invalid_soprano("generated-audio projector type is not soprano"));
    }
    let projection = meta.integer("clip.gen.audio.projection_dim")?;
    if projection != target_width {
        return Err(invalid_soprano(format!(
            "projector width {projection} differs from the target's {target_width}"
        )));
    }
    let hidden = meta.integer("clip.gen.audio.embedding_length")?;
    let intermediate = meta.integer("clip.gen.audio.feed_forward_length")?;
    let depth = meta.bounded_block_count("clip.gen.audio.block_count")?;
    let heads = meta.integer("clip.gen.audio.attention.head_count")?;
    meta.positive_number("clip.gen.audio.attention.layer_norm_epsilon")?;
    if hidden == 0 || intermediate == 0 || depth == 0 || heads == 0 || hidden % heads != 0 {
        return Err(invalid_soprano("generated-audio encoder geometry is inconsistent"));
    }
    meta.finish()?;
    Ok(())
}

/// Interpret a validated Qwen3-ASR mmproj inventory for a target of
/// `target_width` without importing it.
pub fn describe_audio_projector(
    directory: &Directory,
    target_width: u64,
) -> Result<Box<AudioDescription>, Error> {
    if directory
        .value("general.architecture")
        .and_then(Value::string)
        != Some(PROJECTOR_ARCHITECTURE)
        || directory.value("general.type").and_then(Value::string) != Some("mmproj")
    {
        return Err(Error::Projector);
    }
    if matches!(
        directory.value("clip.has_vision_encoder"),
        Some(Value::Scalar(Scalar::Bool(true)))
    ) {
        return Err(invalid("mixed vision/audio projectors are unsupported"));
    }
    let meta = ProjectorMetadata::new(directory);
    meta.ignore("clip.has_audio_encoder");
    if meta.string("clip.audio.projector_type")? != "qwen3a" {
        return Err(invalid("audio projector type is not qwen3a"));
    }
    let depth = meta.bounded_block_count("clip.audio.block_count")?;
    let hidden = meta.integer("clip.audio.embedding_length")?;
    let intermediate = meta.integer("clip.audio.feed_forward_length")?;
    let heads = meta.integer("clip.audio.attention.head_count")?;
    let mel_bins = meta.integer("clip.audio.num_mel_bins")?;
    let output_hidden = meta.integer("clip.audio.projection_dim")?;
    let epsilon = meta.positive_number("clip.audio.attention.layer_norm_epsilon")?;
    if output_hidden != target_width {
        return Err(invalid(format!(
            "projector width {output_hidden} differs from the target's {target_width}"
        )));
    }
    if heads == 0 || hidden % heads != 0 {
        return Err(invalid("attention heads do not divide the encoder width"));
    }
    let head_width = hidden / heads;
    let mut tensors = meta.tensors()?;
    meta.finish()?;

    let channels = match tensors.shape("a.conv2d.1.weight")? {
        [channels, 1, 3, 3] => *channels,
        shape => {
            return Err(invalid(format!(
                "first convolution has unexpected shape {shape:?}"
            )));
        }
    };
    let vector = |tensors: &mut magnitude_family_common::Tensors<'_>,
                  name: &str,
                  length: u64|
     -> Result<WeightDescriptor, Error> {
        match tensors.shape(name)? {
            shape if shape == [length] => Ok(tensors.bind(name, &[length])?),
            shape if shape == [length, 1, 1] => Ok(tensors.bind_transformed(
                name,
                &[length, 1, 1],
                vec![magnitude_family_contracts::ImportTransform::Flatten],
            )?),
            shape => Err(invalid(format!(
                "{name:?} is not a vector of {length}: {shape:?}"
            ))),
        }
    };
    let mut convolution = |index| -> Result<AudioConvolution, Error> {
        let input = if index == 1 { 1 } else { channels };
        Ok(AudioConvolution {
            weight: tensors.bind(
                &format!("a.conv2d.{index}.weight"),
                &[channels, input, 3, 3],
            )?,
            bias: vector(&mut tensors, &format!("a.conv2d.{index}.bias"), channels)?,
        })
    };
    let convolutions = vec![convolution(1)?, convolution(2)?, convolution(3)?];
    let frequency_rows = conv2d_out(conv2d_out(conv2d_out(mel_bins)));
    let flattened = channels
        .checked_mul(frequency_rows)
        .ok_or_else(|| invalid("convolution output width overflows"))?;
    let convolution_output = linear(
        tensors.bind("a.conv_out.weight", &[hidden, flattened])?,
        if tensors.contains("a.conv_out.bias") {
            Some(vector(&mut tensors, "a.conv_out.bias", hidden)?)
        } else {
            None
        },
    );
    let (position_rows, position_width) =
        tensors.matrix_or_batched_shape("a.position_embd.weight")?;
    if position_width != hidden {
        return Err(invalid(
            "position embedding width differs from encoder width",
        ));
    }
    let positions = AudioPositions::RepeatPerChunk {
        table: tensors.bind_matrix_or_batched("a.position_embd.weight", position_rows, hidden)?,
    };

    let layer_norm = |weight: WeightDescriptor, bias: WeightDescriptor| VisionNorm::Layer {
        weight,
        bias,
        epsilon,
    };
    let mut blocks = Vec::with_capacity(depth as usize);
    for index in 0..depth {
        let prefix = format!("a.blk.{index}.");
        macro_rules! weight {
            ($name:literal, $shape:expr) => {
                tensors.bind(&format!("{prefix}{}", $name), $shape)
            };
        }
        macro_rules! bias {
            ($name:literal, $length:expr) => {
                vector(&mut tensors, &format!("{prefix}{}", $name), $length)
            };
        }
        let query = linear(
            weight!("attn_q.weight", &[hidden, hidden])?,
            Some(bias!("attn_q.bias", hidden)?),
        );
        let key = linear(
            weight!("attn_k.weight", &[hidden, hidden])?,
            Some(bias!("attn_k.bias", hidden)?),
        );
        let value = linear(
            weight!("attn_v.weight", &[hidden, hidden])?,
            Some(bias!("attn_v.bias", hidden)?),
        );
        let attention_output = linear(
            weight!("attn_out.weight", &[hidden, hidden])?,
            Some(bias!("attn_out.bias", hidden)?),
        );
        let up = linear(
            weight!("ffn_up.weight", &[intermediate, hidden])?,
            Some(bias!("ffn_up.bias", intermediate)?),
        );
        let down = linear(
            weight!("ffn_down.weight", &[hidden, intermediate])?,
            Some(bias!("ffn_down.bias", hidden)?),
        );
        blocks.push(AudioBlock {
            attention_norm: layer_norm(
                weight!("ln1.weight", &[hidden])?,
                bias!("ln1.bias", hidden)?,
            ),
            attention: AudioAttention {
                heads,
                kv_heads: heads,
                width: head_width,
                scale: 1.0 / (head_width as f64).sqrt(),
                query,
                key,
                value,
                output: attention_output,
            },
            feedforward_norm: layer_norm(
                weight!("ln2.weight", &[hidden])?,
                bias!("ln2.bias", hidden)?,
            ),
            feedforward: VisionFeedForward {
                up: VisionUp::Plain(up),
                activation: VisionActivation::GeluErf,
                down,
            },
        });
    }
    let output_norm = layer_norm(
        tensors.bind("a.post_ln.weight", &[hidden])?,
        vector(&mut tensors, "a.post_ln.bias", hidden)?,
    );
    let projector = VisionFeedForward {
        up: VisionUp::Plain(linear(
            tensors.bind("mm.a.mlp.1.weight", &[hidden, hidden])?,
            Some(vector(&mut tensors, "mm.a.mlp.1.bias", hidden)?),
        )),
        activation: VisionActivation::GeluErf,
        down: linear(
            tensors.bind("mm.a.mlp.2.weight", &[output_hidden, hidden])?,
            Some(vector(&mut tensors, "mm.a.mlp.2.bias", output_hidden)?),
        ),
    };
    tensors.finish()?;

    // The qwen3a GGUF carries no preprocessor geometry metadata; these values
    // are the architecture's fixed Whisper-style contract (16 kHz, FFT 400,
    // hop 160), 100-frame convolution chunks and 800-frame inference windows.
    let description = Box::new(AudioDescription {
        activation_dtype: ActivationDType::F16,
        hidden,
        output_hidden,
        preprocessing: AudioPreprocessing {
            sample_rate: 16_000,
            n_fft: 400,
            hop_length: 160,
            mel_bins,
            chunk_frames: 100,
            window_frames: 800,
        },
        convolutions,
        convolution_output,
        positions,
        blocks,
        output_norm,
        projector,
    });
    description.validate().map_err(Error::Definition)?;
    Ok(description)
}

fn conv2d_out(length: u64) -> u64 {
    if length == 0 {
        0
    } else {
        (length - 1) / 2 + 1
    }
}
