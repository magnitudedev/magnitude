//! DeepSeek V4.1 Flash vision projector (`deepseek41v`): a native-resolution
//! ViT over 14-pixel patches with 2-D rotary embeddings, pre-norm RMS blocks,
//! biased fused QKV and output projections, and bias-free SwiGLU feed-forwards,
//! followed by a post RMS norm, zero-padded 3 × 3 `F.unfold` cell interleave,
//! two-layer erf-GELU aligner MLP (`mm.1`, `mm.2`), and learned decoder-width
//! framing rows (`v.token_embd.img_start`, `v.image_newline`,
//! `v.token_embd.img_end`).
//!
//! Reference: `deepseek-ai/DeepSeek-V4.1-Flash-1017` `inference/vision.py` and
//! `inference/image_processor.py`.

use crate::product;
use magnitude_artifacts::gguf::Directory;
use magnitude_family_common::{ProjectorMetadata, projector_type};
use magnitude_family_contracts::{
    ActivationDType, CellGridPadding, CellReduction, FamilyError, MergerStage, VisionActivation,
    VisionAttention, VisionAttentionScale, VisionAttentionSpan, VisionBlock, VisionDescription,
    VisionRotary,
    VisionFeatureFraming, VisionFeedForward, VisionLinear, VisionMerger, VisionNorm,
    VisionOperator, VisionPreprocessing, VisionResampling, VisionResize, VisionStem, VisionUp,
    WeightDescriptor,
};

/// The GGUF projector type written by the converter (`clip.projector_type`).
const PROJECTOR_TYPE: &str = "deepseek41v";

/// The tower's 2-D rotary base (`vision_rope_theta` in `config.json`; the
/// converter asserts `10000` and does not write a separate GGUF key).
const ROTARY_BASE: f64 = 10_000.0;

/// Maximum framed decoder token budget per image (`vision_max_n_token` in
/// `config.json`; the converter asserts `1024`).
const MAX_IMAGE_TOKENS: u64 = 1024;

fn invalid(message: impl Into<String>) -> FamilyError {
    FamilyError::invalid(message)
}

/// Interpret a DeepSeek V4.1 Flash (`deepseek41v`) vision projector for a
/// decoder of width `target_width`.
pub fn describe_projector(
    directory: &Directory,
    target_width: u64,
) -> Result<Box<VisionDescription>, FamilyError> {
    projector_type(directory, &[(PROJECTOR_TYPE, ())], target_width)?;
    let meta = ProjectorMetadata::open(directory);
    meta.invariant_flag("clip.use_silu", true, "true (SwiGLU feed-forward)")?;
    let depth = meta.bounded_block_count("clip.vision.block_count")?;
    let hidden = meta.integer("clip.vision.embedding_length")?;
    let intermediate = meta.integer("clip.vision.feed_forward_length")?;
    let heads = meta.integer("clip.vision.attention.head_count")?;
    let patch = meta.integer("clip.vision.patch_size")?;
    let merge = meta.integer("clip.vision.projector.scale_factor")?;
    let output_hidden = meta.integer("clip.vision.projection_dim")?;
    meta.optional_integer("clip.vision.image_size")?;
    let min_pixels = meta.integer("clip.vision.image_min_pixels")?;
    let epsilon = meta.positive_number("clip.vision.attention.layer_norm_epsilon")?;
    let mean = meta.f64_array("clip.vision.image_mean")?;
    let std = meta.f64_array("clip.vision.image_std")?;

    if !hidden.is_multiple_of(heads) || !(hidden / heads).is_multiple_of(4) {
        return Err(invalid("projector heads do not split into 2-D rotary heads"));
    }
    let width = hidden / heads;

    let mut tensors = meta.tensors()?;
    let mut tensor = |name: &str, shape: &[u64]| tensors.bind(name, shape);
    let rms = |weight: WeightDescriptor| VisionNorm::Rms {
        weight: Some(weight),
        epsilon,
    };
    let biased = |weight: WeightDescriptor, bias: WeightDescriptor| VisionLinear {
        weight,
        bias: Some(bias),
        clamp: None,
    };
    let unbiased = |weight: WeightDescriptor| VisionLinear {
        weight,
        bias: None,
        clamp: None,
    };

    let stem = VisionStem::Patch {
        frames: vec![tensor("v.patch_embd.weight", &[hidden, 3, patch, patch])?],
        bias: Some(tensor("v.patch_embd.bias", &[hidden])?),
        positions: None,
        norm: None,
        registers: None,
        register_positions: None,
    };

    let qkv_rows = product(&[3, hidden])?;
    let part = |stored: &WeightDescriptor, index: u64| {
        stored
            .slice_rows(index * hidden, hidden)
            .map_err(|error| invalid(error.to_string()))
    };
    let mut blocks = Vec::with_capacity(depth as usize);
    for index in 0..depth {
        let p = format!("v.blk.{index}.");
        let mut weight = |name: &str, shape: &[u64]| tensor(&format!("{p}{name}"), shape);
        let qkv = weight("attn_qkv.weight", &[qkv_rows, hidden])?;
        let qkv_bias = weight("attn_qkv.bias", &[qkv_rows])?;
        let split = |slot: u64| -> Result<VisionLinear, FamilyError> {
            Ok(biased(part(&qkv, slot)?, part(&qkv_bias, slot)?))
        };
        blocks.push(VisionBlock {
            operator_norm: rms(weight("ln1.weight", &[hidden])?),
            operator: VisionOperator::Attention(VisionAttention {
                heads,
                kv_heads: heads,
                width,
                query: split(0)?,
                key: split(1)?,
                value: split(2)?,
                query_norm: None,
                key_norm: None,
                value_norm: None,
                rotary: Some(VisionRotary::standard(ROTARY_BASE)),
                scale: VisionAttentionScale::InverseSqrtWidth,
                span: VisionAttentionSpan::Full,
                output: biased(
                    weight("attn_out.weight", &[hidden, hidden])?,
                    weight("attn_out.bias", &[hidden])?,
                ),
            }),
            operator_post_norm: None,
            ls1: None,
            feedforward_norm: rms(weight("ln2.weight", &[hidden])?),
            feedforward: VisionFeedForward {
                up: VisionUp::Gated {
                    gate: unbiased(weight("ffn_gate.weight", &[intermediate, hidden])?),
                    up: unbiased(weight("ffn_up.weight", &[intermediate, hidden])?),
                    limit: None,
                },
                activation: VisionActivation::Silu,
                down: unbiased(weight("ffn_down.weight", &[hidden, intermediate])?),
            },
            feedforward_post_norm: None,
            ls2: None,
        });
    }

    let post_norm = rms(tensor("v.post_ln.weight", &[hidden])?);
    let aligner_in = product(&[hidden, merge, merge])?;
    let aligner_hidden = tensors.rows("mm.1.weight")?;
    let stages = vec![
        MergerStage {
            linear: biased(
                tensors.bind("mm.1.weight", &[aligner_hidden, aligner_in])?,
                tensors.bind("mm.1.bias", &[aligner_hidden])?,
            ),
            norm: None,
            activation: Some(VisionActivation::GeluErf),
        },
        MergerStage {
            linear: biased(
                tensors.bind("mm.2.weight", &[output_hidden, aligner_hidden])?,
                tensors.bind("mm.2.bias", &[output_hidden])?,
            ),
            norm: None,
            activation: None,
        },
    ];
    let framing = VisionFeatureFraming {
        start: Some(tensors.bind("v.token_embd.img_start", &[output_hidden])?),
        row_end: Some(tensors.bind("v.image_newline", &[output_hidden])?),
        end: Some(tensors.bind("v.token_embd.img_end", &[output_hidden])?),
        row_end_on_last_row: true,
    };

    tensors.finish()?;
    meta.finish()?;

    let description = Box::new(VisionDescription {
        activation_dtype: ActivationDType::BF16,
        hidden,
        output_hidden,
        preprocessing: VisionPreprocessing {
            resize: VisionResize::FramedTokenBudget {
                min_pixels,
                max_tokens: MAX_IMAGE_TOKENS,
            },
            resampling: VisionResampling::Bicubic,
            mean,
            std,
            channels: 3,
            patch,
            merge,
        },
        stem,
        window: None,
        blocks,
        merger: VisionMerger {
            norm: Some(post_norm),
            reduction: CellReduction::Interleave,
            padding: CellGridPadding::ZeroPad,
            standardize: None,
            projection_norm: None,
            stages,
            feed_forward: None,
            output_norm: None,
            framing: Some(framing),
        },
    });
    description
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    Ok(description)
}
