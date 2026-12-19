//! Pixtral vision projector (`clip.projector_type = "pixtral"`) for Mistral 5
//! ("NemoChonk").
//!
//! Architecture:
//! - 30-layer ViT (`hidden = 2048`, `heads = 16`, `width = 128`, SwiGLU FFN
//!   `6144`, RMSNorm, 2-D RoPE `theta = 10000`), bias-free projections,
//!   patch stem (`patch = 14`) followed by `v.pre_ln` RMSNorm.
//! - Query and key projections are stored in Mistral/Pixtral adjacent-pair
//!   2-D RoPE order; `rotary::half_split_rows` maps them to Magnitude's vision
//!   rotary contract `(i, i + 2P)` at import.
//! - Merger: pre-merger RMSNorm (`mm.input_norm`), `merge × merge` (`2 × 2`)
//!   channel-outer `F.unfold` reduction (`CellReduction::Interleave`), linear
//!   `mm.patch_merger` (`hidden × (hidden · merge²)`), then two-layer GELU-tanh
//!   adapter `mm.1` (`output_hidden × hidden`) -> `mm.2`
//!   (`output_hidden × output_hidden`).
//! - Framing: `row_end = v.token_embd.img_break` between rows only
//!   (`row_end_on_last_row = false`), plus optional `end = v.token_embd.img_end`
//!   when bundled in the `mmproj` GGUF (otherwise `[IMG_END]` is emitted as a
//!   trailing text token by the input adapter).
//! - Preprocessing: `VisionResize::LongestEdge` (`preproc_image_size` or
//!   `image_size`, 1540), `VisionResampling::BicubicF32` when
//!   `clip.vision.image_resize_algo == "bicubic_f32"` (else `Bicubic`), CLIP
//!   mean/std, `patch = 14`, `merge = 2`.

use crate::product;
use magnitude_artifacts::gguf::Directory;
use magnitude_family_common::{projector_type, rotary, ProjectorMetadata, Tensors};
use magnitude_family_contracts::{
    ActivationDType, CellGridPadding, CellReduction, FamilyError, ImportTransform, MergerStage,
    VisionActivation, VisionAttention, VisionAttentionScale, VisionAttentionSpan, VisionBlock,
    VisionRotary,
    VisionDescription, VisionFeatureFraming, VisionFeedForward, VisionLinear, VisionMerger,
    VisionNorm, VisionOperator, VisionPreprocessing, VisionResampling, VisionResize, VisionStem,
    VisionUp, WeightDescriptor,
};

const PROJECTOR_TYPE: &str = "pixtral";
const DEFAULT_ROTARY_BASE: f64 = 10_000.0;

fn invalid(message: impl Into<String>) -> FamilyError {
    FamilyError::invalid(message)
}

fn optional_linear(
    tensors: &mut Tensors,
    weight_name: &str,
    bias_name: &str,
    outputs: u64,
    inputs: u64,
    transforms: Vec<ImportTransform>,
) -> Result<VisionLinear, FamilyError> {
    let weight = tensors.bind_transformed(weight_name, &[outputs, inputs], transforms.clone())?;
    let bias = if tensors.contains(bias_name) {
        Some(tensors.bind_transformed(bias_name, &[outputs], transforms)?)
    } else {
        None
    };
    Ok(VisionLinear {
        weight,
        bias,
        clamp: None,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn describe_block(
    tensors: &mut Tensors<'_>,
    index: u64,
    hidden: u64,
    intermediate: u64,
    heads: u64,
    width: u64,
    rotary_base: f64,
    epsilon: f64,
    rotary_permute: &[ImportTransform],
) -> Result<VisionBlock, FamilyError> {
    let rms = |weight: WeightDescriptor| VisionNorm::Rms {
        weight: Some(weight),
        epsilon,
    };
    let p = format!("v.blk.{index}.");
    let ln1 = rms(tensors.bind(&format!("{p}ln1.weight"), &[hidden])?);
    let query = optional_linear(
        tensors,
        &format!("{p}attn_q.weight"),
        &format!("{p}attn_q.bias"),
        hidden,
        hidden,
        rotary_permute.to_vec(),
    )?;
    let key = optional_linear(
        tensors,
        &format!("{p}attn_k.weight"),
        &format!("{p}attn_k.bias"),
        hidden,
        hidden,
        rotary_permute.to_vec(),
    )?;
    let value = optional_linear(
        tensors,
        &format!("{p}attn_v.weight"),
        &format!("{p}attn_v.bias"),
        hidden,
        hidden,
        Vec::new(),
    )?;
    let output = optional_linear(
        tensors,
        &format!("{p}attn_out.weight"),
        &format!("{p}attn_out.bias"),
        hidden,
        hidden,
        Vec::new(),
    )?;
    let ln2 = rms(tensors.bind(&format!("{p}ln2.weight"), &[hidden])?);
    let gate = optional_linear(
        tensors,
        &format!("{p}ffn_gate.weight"),
        &format!("{p}ffn_gate.bias"),
        intermediate,
        hidden,
        Vec::new(),
    )?;
    let up = optional_linear(
        tensors,
        &format!("{p}ffn_up.weight"),
        &format!("{p}ffn_up.bias"),
        intermediate,
        hidden,
        Vec::new(),
    )?;
    let down = optional_linear(
        tensors,
        &format!("{p}ffn_down.weight"),
        &format!("{p}ffn_down.bias"),
        hidden,
        intermediate,
        Vec::new(),
    )?;
    Ok(VisionBlock {
        operator_norm: ln1,
        operator: VisionOperator::Attention(VisionAttention {
            heads,
            kv_heads: heads,
            width,
            query,
            key,
            value,
            query_norm: None,
            key_norm: None,
            value_norm: None,
            rotary: Some(VisionRotary::interleaved(rotary_base)),
            scale: VisionAttentionScale::InverseSqrtWidth,
            span: VisionAttentionSpan::Full,
            output,
        }),
        operator_post_norm: None,
        ls1: None,
        feedforward_norm: ln2,
        feedforward: VisionFeedForward {
            up: VisionUp::Gated {
                gate,
                up,
                limit: None,
            },
            activation: VisionActivation::Silu,
            down,
        },
        feedforward_post_norm: None,
        ls2: None,
    })
}

#[inline(never)]
fn describe_merger(
    tensors: &mut Tensors<'_>,
    hidden: u64,
    merge: u64,
    output_hidden: u64,
    epsilon: f64,
) -> Result<VisionMerger, FamilyError> {
    let rms = |weight: WeightDescriptor| VisionNorm::Rms {
        weight: Some(weight),
        epsilon,
    };
    let merger_norm = if tensors.contains("mm.input_norm.weight") {
        Some(rms(tensors.bind("mm.input_norm.weight", &[hidden])?))
    } else if tensors.contains("v.post_ln.weight") {
        Some(rms(tensors.bind("v.post_ln.weight", &[hidden])?))
    } else {
        None
    };

    let merged_in = product(&[hidden, merge, merge])?;
    let mut stages = Vec::with_capacity(3);
    let adapter_in = if tensors.contains("mm.patch_merger.weight") {
        let linear = optional_linear(
            tensors,
            "mm.patch_merger.weight",
            "mm.patch_merger.bias",
            hidden,
            merged_in,
            Vec::new(),
        )?;
        stages.push(MergerStage {
            linear,
            norm: None,
            activation: None,
        });
        hidden
    } else {
        merged_in
    };

    stages.push(MergerStage {
        linear: optional_linear(
            tensors,
            "mm.1.weight",
            "mm.1.bias",
            output_hidden,
            adapter_in,
            Vec::new(),
        )?,
        norm: None,
        activation: Some(VisionActivation::GeluTanh),
    });
    stages.push(MergerStage {
        linear: optional_linear(
            tensors,
            "mm.2.weight",
            "mm.2.bias",
            output_hidden,
            output_hidden,
            Vec::new(),
        )?,
        norm: None,
        activation: None,
    });

    // Multi-row Pixtral vision requires `v.token_embd.img_break` to delimit
    // merged rows; `v.token_embd.img_end` is optional because `family.rs` falls
    // back to a literal `[IMG_END]` text token when absent.
    let img_break = Some(tensors.bind("v.token_embd.img_break", &[output_hidden])?);
    let img_end = if tensors.contains("v.token_embd.img_end") {
        Some(tensors.bind("v.token_embd.img_end", &[output_hidden])?)
    } else {
        None
    };
    let framing = Some(VisionFeatureFraming {
        start: None,
        row_end: img_break,
        end: img_end,
        row_end_on_last_row: false,
    });

    Ok(VisionMerger {
        norm: merger_norm,
        // Mistral3 / Pixtral `patch_merger` uses `F.unfold` (channel-outer
        // pixel shuffle): channel `c`, spatial member `s` at `c · G + s`.
        reduction: if merge > 1 {
            CellReduction::Interleave
        } else {
            CellReduction::Concatenate
        },
        padding: CellGridPadding::Exact,
        standardize: None,
        projection_norm: None,
        stages,
        feed_forward: None,
        output_norm: None,
        framing,
    })
}

/// Interpret a Pixtral (`pixtral`) vision projector for a NemoChonk decoder of
/// width `target_width`.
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
    let merge = meta.default_count("clip.vision.spatial_merge_size", 1)?;
    if merge == 0 {
        return Err(invalid("clip.vision.spatial_merge_size must be positive"));
    }
    let output_hidden = meta.integer("clip.vision.projection_dim")?;
    let image_size = meta.integer("clip.vision.image_size")?;
    let max_size = meta
        .optional_integer("clip.vision.preproc_image_size")?
        .unwrap_or(image_size);
    let resampling = match meta.optional_string("clip.vision.image_resize_algo")? {
        Some("bicubic_f32" | "bicubic_opencv") => VisionResampling::BicubicF32,
        Some("bicubic") | None => VisionResampling::Bicubic,
        Some(other) => {
            return Err(FamilyError::metadata(
                "clip.vision.image_resize_algo",
                format!("unsupported Pixtral resize algorithm {other:?}"),
            ));
        }
    };
    let rotary_base = match meta.optional_positive_number("clip.rope.freq_base")? {
        Some(base) => {
            let _ = meta.optional_positive_number("clip.vision.rope.freq_base")?;
            base
        }
        None => meta
            .optional_positive_number("clip.vision.rope.freq_base")?
            .unwrap_or(DEFAULT_ROTARY_BASE),
    };
    let epsilon = meta.positive_number("clip.vision.attention.layer_norm_epsilon")?;
    let mean = meta.f64_array("clip.vision.image_mean")?;
    let std = meta.f64_array("clip.vision.image_std")?;

    if !hidden.is_multiple_of(heads) || !(hidden / heads).is_multiple_of(4) {
        return Err(invalid("projector heads do not split into 2-D rotary heads"));
    }
    let width = hidden / heads;

    let mut tensors = meta.tensors()?;
    let rms = |weight: WeightDescriptor| VisionNorm::Rms {
        weight: Some(weight),
        epsilon,
    };

    let patch_weight = tensors.bind("v.patch_embd.weight", &[hidden, 3, patch, patch])?;
    let patch_bias = if tensors.contains("v.patch_embd.bias") {
        Some(tensors.bind("v.patch_embd.bias", &[hidden])?)
    } else {
        None
    };
    let stem_norm = if tensors.contains("v.pre_ln.weight") {
        Some(rms(tensors.bind("v.pre_ln.weight", &[hidden])?))
    } else {
        None
    };
    let stem = VisionStem::Patch {
        frames: vec![patch_weight],
        bias: patch_bias,
        positions: None,
        norm: stem_norm,
        registers: None,
        register_positions: None,
    };

    // Pixtral native weights store Q/K in adjacent rotary pairs `(2j, 2j + 1)`
    // (`h` frequencies in the first half, `w` in the second); Magnitude's vision
    // rotary pairs `(i, i + 2P)` for `i < 2P`.
    let rotary_permute = vec![rotary::half_split_rows(width, width)];
    let mut blocks = Vec::with_capacity(depth as usize);
    for index in 0..depth {
        blocks.push(describe_block(
            &mut tensors,
            index,
            hidden,
            intermediate,
            heads,
            width,
            rotary_base,
            epsilon,
            &rotary_permute,
        )?);
    }

    let merger = describe_merger(&mut tensors, hidden, merge, output_hidden, epsilon)?;

    tensors.finish()?;
    meta.finish()?;

    let description = Box::new(VisionDescription {
        activation_dtype: ActivationDType::BF16,
        hidden,
        output_hidden,
        preprocessing: VisionPreprocessing {
            resize: VisionResize::LongestEdge { max_size },
            resampling,
            mean,
            std,
            channels: 3,
            patch,
            merge,
        },
        stem,
        window: None,
        blocks,
        merger,
    });
    description
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    Ok(description)
}
