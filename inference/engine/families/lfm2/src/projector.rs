//! The LFM3-VL projector (`clip.vision.projector_type = lfm3vl`): a tower of
//! gated 3 × 3 depthwise convolution blocks and bidirectional grouped-query
//! attention blocks over each image's patches, embedded by a two-frame linear
//! patchifier and placed by axial rotary alone, then a layer norm and a 2 × 2
//! cell concatenation into a two-stage GELU projector.

use crate::Error;
use magnitude_artifacts::gguf::Directory;
use magnitude_family_common::{ProjectorMetadata, Tensors, projector_type};
use magnitude_family_contracts::{
    checked_product, ActivationDType, CellReduction, MergerStage, RmsNorm,
    VisionActivation, VisionAttention, VisionAttentionScale, VisionAttentionSpan, VisionRotary,
    VisionBlock, VisionDescription, VisionFeedForward, VisionGatedConvolution, VisionLinear,
    VisionMerger, VisionNorm, VisionOperator, VisionPreprocessing, VisionResampling, VisionResize,
    VisionStem, VisionUp, WeightDescriptor,
};

/// The tower's axial rotary base (`vision_config.rope_parameters.rope_theta`
/// in the released configuration); the converter does not store it.
const ROTARY_BASE: f64 = 1.0e6;

/// The projector layer norm's epsilon (`projector_layer_norm_eps`); the
/// converter does not store it.
const MERGER_NORM_EPSILON: f64 = 1.0e-6;

/// The frames of one still image the patchifier reads (`temporal_patch_size`):
/// the converter splits its linear into one patch weight per frame.
const PATCH_FRAMES: [&str; 2] = ["v.patch_embd.weight", "v.patch_embd.weight.1"];

fn invalid(message: impl Into<String>) -> Error {
    Error::invalid(message)
}

fn rms(weight: WeightDescriptor, epsilon: f64) -> VisionNorm {
    VisionNorm::Rms {
        weight: Some(weight),
        epsilon,
    }
}

fn linear(weight: WeightDescriptor) -> VisionLinear {
    VisionLinear {
        weight,
        bias: None,
        clamp: None,
    }
}

struct BlockGeometry {
    hidden: u64,
    intermediate: u64,
    heads: u64,
    kv_heads: u64,
    width: u64,
    gated_rows: u64,
    kv_rows: u64,
    epsilon: f64,
}

fn describe_block(
    directory: &Directory,
    tensors: &mut Tensors<'_>,
    index: u64,
    geom: &BlockGeometry,
) -> Result<VisionBlock, Error> {
    let p = format!("v.blk.{index}.");
    let mut weight = |name: &str, shape: &[u64]| tensors.bind(&format!("{p}{name}"), shape);
    // A block convolves where it stores a convolution and attends
    // otherwise; the tensor inventory is the only source of the pattern.
    let operator = if directory
        .tensor(&format!("{p}conv2d_in_proj.weight"))
        .is_some()
    {
        // `in_proj` stores the B, C and X projections as consecutive row
        // blocks of the tower width.
        let fused = weight("conv2d_in_proj.weight", &[geom.gated_rows, geom.hidden])?;
        let chunk = |block: u64| -> Result<VisionLinear, Error> {
            Ok(linear(
                fused
                    .slice_rows(block * geom.hidden, geom.hidden)
                    .map_err(|error| invalid(error.to_string()))?,
            ))
        };
        let kernel = directory
            .tensor(&format!("{p}conv2d_spatial.weight"))
            .and_then(|tensor| tensor.shape.last().copied())
            .ok_or_else(|| invalid("missing projector convolution kernel"))?;
        VisionOperator::GatedConvolution(VisionGatedConvolution {
            input_gate: chunk(0)?,
            output_gate: chunk(1)?,
            value: chunk(2)?,
            kernel: weight(
                "conv2d_spatial.weight",
                &[geom.hidden, 1, kernel, kernel],
            )?,
            output: linear(weight(
                "conv2d_out_proj.weight",
                &[geom.hidden, geom.hidden],
            )?),
        })
    } else {
        VisionOperator::Attention(VisionAttention {
            heads: geom.heads,
            kv_heads: geom.kv_heads,
            width: geom.width,
            query: linear(weight("attn_q.weight", &[geom.hidden, geom.hidden])?),
            key: linear(weight("attn_k.weight", &[geom.kv_rows, geom.hidden])?),
            value: linear(weight("attn_v.weight", &[geom.kv_rows, geom.hidden])?),
            query_norm: Some(RmsNorm {
                weight: weight("attn_q_norm.weight", &[geom.width])?,
                epsilon: geom.epsilon,
            }),
            key_norm: Some(RmsNorm {
                weight: weight("attn_k_norm.weight", &[geom.width])?,
                epsilon: geom.epsilon,
            }),
            value_norm: None,
            rotary: Some(VisionRotary::standard(ROTARY_BASE)),
            scale: VisionAttentionScale::InverseSqrtWidth,
            span: VisionAttentionSpan::Full,
            output: linear(weight("attn_out.weight", &[geom.hidden, geom.hidden])?),
        })
    };
    Ok(VisionBlock {
        operator_norm: rms(weight("ln1.weight", &[geom.hidden])?, geom.epsilon),
        operator,
        operator_post_norm: None,
        feedforward_norm: rms(weight("ln2.weight", &[geom.hidden])?, geom.epsilon),
        feedforward: VisionFeedForward {
            up: VisionUp::Gated {
                limit: None,
                gate: linear(weight(
                    "ffn_gate.weight",
                    &[geom.intermediate, geom.hidden],
                )?),
                up: linear(weight("ffn_up.weight", &[geom.intermediate, geom.hidden])?),
            },
            activation: VisionActivation::Silu,
            down: linear(weight(
                "ffn_down.weight",
                &[geom.hidden, geom.intermediate],
            )?),
        },
        feedforward_post_norm: None,
        ls1: None,
        ls2: None,
    })
}

/// Interpret an LFM3-VL projector inventory for a target of `target_width`
/// without importing it.
pub fn describe_projector(
    directory: &Directory,
    target_width: u64,
) -> Result<Box<VisionDescription>, Error> {
    projector_type(directory, &[("lfm3vl", ())], target_width)?;
    let meta = ProjectorMetadata::open(directory);
    meta.ignore("clip.vision.image_size");
    // The tower's feed-forward is SwiGLU and its pixels are resampled
    // bicubically; anything else is another projector.
    meta.invariant_flag("clip.use_silu", true, "true (SwiGLU feed-forward)")?;
    if meta
        .optional_string("clip.vision.image_resize_algo")?
        .is_some_and(|algo| algo != "bicubic")
    {
        return Err(invalid("LFM3-VL projector resampling must be bicubic"));
    }
    let depth = meta.bounded_block_count("clip.vision.block_count")?;
    let hidden = meta.integer("clip.vision.embedding_length")?;
    let intermediate = meta.integer("clip.vision.feed_forward_length")?;
    let heads = meta.integer("clip.vision.attention.head_count")?;
    let kv_heads = meta.integer("clip.vision.attention.head_count_kv")?;
    let patch = meta.integer("clip.vision.patch_size")?;
    let merge = meta.integer("clip.vision.spatial_merge_size")?;
    let output_hidden = meta.integer("clip.vision.projection_dim")?;
    let min_pixels = meta.integer("clip.vision.image_min_pixels")?;
    let max_pixels = meta.integer("clip.vision.image_max_pixels")?;
    let epsilon = meta.positive_number("clip.vision.attention.layer_norm_epsilon")?;
    let mean = meta.f64_array("clip.vision.image_mean")?;
    let std = meta.f64_array("clip.vision.image_std")?;
    let mut tensors = meta.tensors()?;
    meta.finish()?;
    if hidden % heads != 0 || heads % kv_heads != 0 {
        return Err(invalid("projector heads do not group over the tower width"));
    }
    let width = hidden / heads;
    let product = |dimensions: &[u64]| {
        checked_product(dimensions).map_err(|error| invalid(error.to_string()))
    };

    let frames = PATCH_FRAMES
        .into_iter()
        .map(|name| tensors.bind(name, &[hidden, 3, patch, patch]))
        .collect::<Result<Vec<_>, _>>()?;
    let stem_norm = rms(tensors.bind("v.embedding_norm.weight", &[hidden])?, epsilon);
    let block_geom = BlockGeometry {
        hidden,
        intermediate,
        heads,
        kv_heads,
        width,
        gated_rows: product(&[3, hidden])?,
        kv_rows: product(&[kv_heads, width])?,
        epsilon,
    };
    let mut blocks = Vec::with_capacity(depth as usize);
    for index in 0..depth {
        blocks.push(describe_block(directory, &mut tensors, index, &block_geom)?);
    }
    let merger_norm = VisionNorm::Layer {
        weight: tensors.bind("mm.input_norm.weight", &[hidden])?,
        bias: tensors.bind("mm.input_norm.bias", &[hidden])?,
        epsilon: MERGER_NORM_EPSILON,
    };
    let merger_hidden = product(&[hidden, merge, merge])?;
    let projector_hidden = directory
        .tensor("mm.0.weight")
        .and_then(|tensor| tensor.shape.first().copied())
        .ok_or_else(|| invalid("missing projector merger stage"))?;
    let stages = vec![
        MergerStage {
            norm: None,
            linear: VisionLinear {
                weight: tensors.bind("mm.0.weight", &[projector_hidden, merger_hidden])?,
                bias: Some(tensors.bind("mm.0.bias", &[projector_hidden])?),
                clamp: None,
            },
            activation: Some(VisionActivation::GeluErf),
        },
        MergerStage {
            norm: None,
            linear: VisionLinear {
                weight: tensors.bind("mm.2.weight", &[output_hidden, projector_hidden])?,
                bias: Some(tensors.bind("mm.2.bias", &[output_hidden])?),
                clamp: None,
            },
            activation: None,
        },
    ];
    tensors.finish()?;
    let description = Box::new(VisionDescription {
        // f16 intermediates around an F32 residual stream, the precision the
        // vision kernel family measured for its towers.
        activation_dtype: ActivationDType::F16,
        hidden,
        output_hidden,
        preprocessing: VisionPreprocessing {
            resize: VisionResize::PixelBounds {
                min_pixels,
                max_pixels,
            },
            resampling: VisionResampling::Bicubic,
            mean,
            std,
            channels: 3,
            patch,
            merge,
        },
        stem: VisionStem::Patch {
            frames,
            bias: None,
            positions: None,
            norm: Some(stem_norm),
            registers: None,
            register_positions: None,
        },
        window: None,
        blocks,
        merger: VisionMerger {
            norm: Some(merger_norm),
            reduction: CellReduction::Concatenate,
            padding: Default::default(),
            standardize: None,
            projection_norm: None,
            stages,
            feed_forward: None,
            output_norm: None,
            framing: None,
        },
    });
    description
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    Ok(description)
}
