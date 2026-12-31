//! Gemma 4 artifact recognition and family-specific numerical interpretation.
//!
//! This adapter recognizes `gemma4` GGUF metadata and binds every stored
//! tensor to the family-neutral decoder contract, except the key/value
//! weights a converter may keep in layers that reuse an earlier layer's
//! history, which are checked and never imported. Everything that varies
//! between Gemma 4 models is read from metadata and tensor shapes: the
//! window/full layer pattern, per-layer head widths and key/value heads,
//! per-layer feed-forward widths, layers that reuse an earlier layer's
//! history, layers whose values are their keys, per-layer inputs and routed
//! experts.

mod assistant;
mod family;
pub mod inputs;
mod projector;

pub use assistant::{inspect_assistant, ASSISTANT_ARCHITECTURE};
pub use family::Gemma4Family;
pub use projector::describe_projector;

use magnitude_artifacts::{
    gguf::{Directory, Encoding, Value},
    Package, PackageIdentity,
};
use magnitude_family_common::{rotary, HeaderError, Metadata, Tensors};
use magnitude_family_contracts::{
    checked_product, ActivationDType, ActivationFunction, Attention, AttentionGate, AttentionSinks,
    Block, Branch,
    BranchOutput, Decoder, DenseFfn, EmbeddingScale, EntryForm, ExitForm, ExitNorm,
    ExpertSelection, FamilyId, FeedForwardUp, HeadNorm, HistoryRows, HistorySource,
    ImportTransform, InputNorm, InputSemantics, MediaRowAttention, ModelDefinition,
    ProjectedRows, RowProducer, RowRounding, TokenDomain,
    Operator, OutputForm, OutputProjection, PerLayerEntry, PerLayerInput,
    QueryKeys, QueryProjection, ResidualForm, RmsNorm, Rotary,
    RouteNormalization, RoutedFfn, Router, RouterBiasSpace, RouterInput,
    ScoreFunction, Sublayer, SublayerIndex,
    UnweightedRms, ValueNorm, ValueSource, WeightDescriptor,
};

/// The GGUF architecture and family identity.
pub const ARCHITECTURE: &str = "gemma4";

/// Full-attention layers rotate only the first quarter of each head's pairs
/// ("proportional" rotary, `partial_rotary_factor = 0.25` in the released
/// configuration), with frequencies taken over the whole head width; the other
/// pairs pass through unrotated. The GGUF records this fraction only in the
/// values of `rope_freqs.weight` (divisor 1 for rotated pairs, 1e30 for the
/// rest), which headers do not carry; the importer checks those values
/// against the table at load.
const FULL_ROTATED_PAIR_FRACTION: u64 = 4;

/// Per-layer inputs of media rows read this table row in place of a token
/// (the released model maps every non-text id to row 0).
const PER_LAYER_MEDIA_ROW: u64 = 0;

/// Failure to recognize or interpret a Gemma 4 artifact: the family error,
/// which names every unsupported feature a header carries.
pub use magnitude_family_contracts::FamilyError as Error;

fn invalid(message: impl Into<String>) -> Error {
    Error::invalid(message)
}

fn product(dimensions: &[u64]) -> Result<u64, Error> {
    checked_product(dimensions).map_err(|error| invalid(error.to_string()))
}

/// Recognize a Gemma 4 target without interpreting its geometry.
pub fn recognize(directory: &Directory) -> Result<(), Error> {
    match directory
        .value("general.architecture")
        .and_then(Value::string)
        .ok_or_else(|| invalid("missing GGUF architecture"))?
    {
        ARCHITECTURE => Ok(()),
        architecture => Err(invalid(format!(
            "unsupported Gemma GGUF architecture {architecture:?}"
        ))),
    }
}

pub fn inspect_package(package: &Package) -> Result<ModelDefinition, Error> {
    inspect_components(
        package.target().directory(),
        package.projector().map(|projector| projector.directory()),
        package.identity(),
    )
}

/// Attention kind of one layer, from the window pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LayerKind {
    Window,
    Full,
}

/// The attention geometry every layer of one kind shares.
struct KindGeometry {
    width: u64,
    rotary: Rotary,
    domain: TokenDomain,
    media_rows: MediaRowAttention,
}

/// How image rows attend within their block on window layers. The released
/// configurations set `use_bidirectional_attention = "vision"` for 12B,
/// 26B-A4B and 31B, and leave it unset for E2B and E4B (transformers 5.17
/// `Gemma4Model`: with "vision", rows of one image block see each other on
/// sliding layers only; full layers stay causal; unset, every layer is
/// causal). The GGUF does not carry the key; the models without it are
/// exactly those with per-layer inputs, so that is what decides it.
fn window_media_rows(per_layer_inputs: bool) -> MediaRowAttention {
    if per_layer_inputs {
        MediaRowAttention::Causal
    } else {
        MediaRowAttention::Bidirectional
    }
}

/// The geometry of window layers: whole heads rotated at the window base,
/// reading the last `attention.sliding_window` rows.
fn window_geometry(m: &Metadata, media_rows: MediaRowAttention) -> Result<KindGeometry, Error> {
    let width = m.integer("attention.key_length_swa")?;
    m.invariant_count(
        "attention.value_length_swa",
        width,
        "equal to attention.key_length_swa",
    )?;
    m.invariant_count(
        "rope.dimension_count_swa",
        width,
        "equal to attention.key_length_swa",
    )?;
    Ok(KindGeometry {
        width,
        rotary: rotary::table(width, width, m.positive_number("rope.freq_base_swa")?)?,
        domain: TokenDomain::Window {
            tokens: m.integer("attention.sliding_window")?,
        },
        media_rows,
    })
}

/// The geometry of full layers, binding the stored rotary divisors.
fn full_geometry(m: &Metadata, b: &mut Tensors) -> Result<KindGeometry, Error> {
    let width = m.integer("attention.key_length")?;
    m.invariant_count(
        "attention.value_length",
        width,
        "equal to attention.key_length",
    )?;
    m.invariant_count(
        "rope.dimension_count",
        width,
        "equal to attention.key_length",
    )?;
    // The stored divisors encode the rotated fraction; the importer checks
    // them against this table.
    let divisors = b.bind("rope_freqs.weight", &[width / 2])?;
    Ok(KindGeometry {
        width,
        rotary: rotary::zero_tail(
            width,
            m.positive_number("rope.freq_base")?,
            width / 2 / FULL_ROTATED_PAIR_FRACTION,
            divisors,
        )?,
        domain: TokenDomain::Token,
        media_rows: MediaRowAttention::Causal,
    })
}

/// Each layer's attention kind, from the per-layer window flags.
fn layer_kinds(m: &Metadata, layers: u64) -> Result<Vec<LayerKind>, Error> {
    let flags = m
        .flags("attention.sliding_window_pattern", layers)
        .map_err(|error| match error {
            HeaderError::MetadataType { .. } => {
                invalid("the Gemma window pattern must hold one flag per layer")
            }
            error => error.into(),
        })?;
    Ok(flags
        .into_iter()
        .map(|window| {
            if window {
                LayerKind::Window
            } else {
                LayerKind::Full
            }
        })
        .collect())
}

/// Expert geometry of a routed artifact.
struct Experts {
    count: u64,
    selected: u64,
    intermediate: u64,
}

/// Geometry every layer shares.
struct Shape {
    hidden: u64,
    heads: u64,
    epsilon: f64,
}

impl Shape {
    fn rms(&self, weight: WeightDescriptor) -> RmsNorm {
        RmsNorm {
            weight,
            epsilon: self.epsilon,
        }
    }
}

/// Inspect already-opened package components. This exists for composition
/// roots and header-only fixtures; component ownership remains with `Package`.
pub fn inspect_components(
    directory: &Directory,
    projector: Option<&Directory>,
    identity: PackageIdentity,
) -> Result<ModelDefinition, Error> {
    recognize(directory)?;
    let m = Metadata::new(directory, ARCHITECTURE);
    let input_basis = m.input_basis()?;
    let layers = m.bounded_block_count("block_count")?;
    let shape = Shape {
        hidden: m.integer("embedding_length")?,
        heads: m.integer("attention.head_count")?,
        epsilon: m.positive_number("attention.layer_norm_rms_epsilon")?,
    };
    let hidden = shape.hidden;
    if let Some(basis) = input_basis {
        if !hidden.is_multiple_of(magnitude_family_common::INPUT_BASIS_BLOCK_SIZE) {
            return Err(invalid(format!(
                "Gemma 4: {} input basis requires embedding_length ({hidden}) to be divisible by {}",
                basis.kind_name(),
                magnitude_family_common::INPUT_BASIS_BLOCK_SIZE,
            )));
        }
    }
    let context_limit = m.integer("context_length")?;
    let kv_heads = m.per_layer("attention.head_count_kv", layers)?;
    let feed_forward = m.per_layer("feed_forward_length", layers)?;
    let kinds = layer_kinds(&m, layers)?;
    let softcap = m.positive_number("final_logit_softcapping")?;
    let shared = m.default_count("attention.shared_kv_layers", 0)?;
    let per_layer_width = m.default_count("embedding_length_per_layer_input", 0)?;
    let owning = layers
        .checked_sub(shared)
        .filter(|owning| *owning > 0)
        .ok_or_else(|| invalid("Gemma shares history into more layers than it has"))?;
    let experts = match m.optional_count("expert_count")?.filter(|&count| count > 0) {
        None => None,
        Some(count) => Some(Experts {
            count,
            selected: m.integer("expert_used_count")?,
            intermediate: m.integer("expert_feed_forward_length")?,
        }),
    };

    let window = window_geometry(&m, window_media_rows(per_layer_width > 0))?;

    let mut b = Tensors::new(&m)?;
    let vocabulary = m.vocab_size(b.rows("token_embd.weight")?)?;
    let embedding = b.bind("token_embd.weight", &[vocabulary, hidden])?;
    let output_norm = b.bind("output_norm.weight", &[hidden])?;
    let full = full_geometry(&m, &mut b)?;

    let per_layer = if per_layer_width == 0 {
        None
    } else {
        let rows = product(&[layers, per_layer_width])?;
        Some(PerLayerEntry {
            width: per_layer_width,
            layers,
            table: b.bind("per_layer_token_embd.weight", &[vocabulary, rows])?,
            table_scale: (per_layer_width as f64).sqrt(),
            projection: b.bind("per_layer_model_proj.weight", &[rows, hidden])?,
            projection_scale: 1.0 / (hidden as f64).sqrt(),
            projection_norm: shape.rms(b.bind("per_layer_proj_norm.weight", &[per_layer_width])?),
            combine_scale: std::f64::consts::FRAC_1_SQRT_2,
            media_row: PER_LAYER_MEDIA_ROW,
        })
    };

    let mut blocks = Vec::with_capacity(layers as usize);
    let mut routed_layers = 0u64;
    for layer in 0..layers {
        let index = layer as usize;
        let p = format!("blk.{layer}.");
        let kind = kinds[index];
        let geometry = match kind {
            LayerKind::Window => &window,
            LayerKind::Full => &full,
        };
        let key_value = if layer < owning {
            None
        } else {
            // A sharing layer reads the history of the last owning layer of
            // its kind.
            let source = kinds[..owning as usize]
                .iter()
                .rposition(|owner| *owner == kind)
                .ok_or_else(|| {
                    invalid(format!(
                        "Gemma layer {layer} shares no earlier layer's history"
                    ))
                })?;
            Some(source)
        };
        let attention = attention(&mut b, &shape, &p, geometry, kv_heads[index], key_value)?;
        if key_value.is_some() {
            // Converted checkpoints may keep a sharing layer's own key and
            // value projections and key norm. The layer never computes keys
            // or values (it reads its source's history), so they are checked
            // and never imported. An assistant has no such excuse: its
            // layers read the target's history and must store no keys.
            let kv_rows = product(&[kv_heads[index], geometry.width])?;
            b.bind_unused(&format!("{p}attn_k.weight"), &[kv_rows, shape.hidden])?;
            b.bind_unused(&format!("{p}attn_v.weight"), &[kv_rows, shape.hidden])?;
            b.bind_unused(&format!("{p}attn_k_norm.weight"), &[geometry.width])?;
        }
        let (input, op) = if b.contains(&format!("{p}ffn_gate_inp.weight")) {
            let experts = experts.as_ref().ok_or_else(|| {
                invalid(format!(
                    "Gemma layer {layer} routes without expert metadata"
                ))
            })?;
            routed_layers += 1;
            let dense = Branch {
                input: InputNorm::Rms(
                    shape.rms(b.bind(&format!("{p}ffn_norm.weight"), &[hidden])?),
                ),
                op: dense(&mut b, &p, hidden, feed_forward[index])?,
                output: BranchOutput::Norm(
                    shape.rms(b.bind(&format!("{p}post_ffw_norm_1.weight"), &[hidden])?),
                ),
            };
            let routed = Branch {
                input: InputNorm::Rms(
                    shape.rms(b.bind(&format!("{p}pre_ffw_norm_2.weight"), &[hidden])?),
                ),
                op: routed(
                    &mut b,
                    &shape,
                    &p,
                    u32::try_from(layer).map_err(|_| invalid("layer index exceeds u32"))?,
                    experts,
                    input_basis,
                )?,
                output: BranchOutput::Norm(
                    shape.rms(b.bind(&format!("{p}post_ffw_norm_2.weight"), &[hidden])?),
                ),
            };
            (InputNorm::None, Operator::Parallel(vec![dense, routed]))
        } else {
            (
                InputNorm::Rms(shape.rms(b.bind(&format!("{p}ffn_norm.weight"), &[hidden])?)),
                dense(&mut b, &p, hidden, feed_forward[index])?,
            )
        };
        let post_feed_forward =
            shape.rms(b.bind(&format!("{p}post_ffw_norm.weight"), &[hidden])?);
        // The layer scale multiplies the whole stream after the layer's last
        // sublayer.
        let layer_scale = b.bind(&format!("{p}layer_output_scale.weight"), &[1])?;
        let mut sublayers = vec![attention];
        match &per_layer {
            None => sublayers.push(Sublayer {
                input,
                op,
                post_conv: None,
                output: OutputForm::ScaledPostNorm {
                    norm: post_feed_forward,
                    layer_scale,
                },
            }),
            Some(entry) => {
                sublayers.push(Sublayer {
                    input,
                    op,
                    post_conv: None,
                    output: OutputForm::PostNorm(post_feed_forward),
                });
                sublayers.push(Sublayer {
                    input: InputNorm::None,
                    op: Operator::PerLayerInput(Box::new(PerLayerInput {
                        layer,
                        width: entry.width,
                        activation: ActivationFunction::GeluTanh,
                        gate: b.bind(&format!("{p}inp_gate.weight"), &[entry.width, hidden])?,
                        projection: b.bind(&format!("{p}proj.weight"), &[hidden, entry.width])?,
                    })),
                    post_conv: None,
                    output: OutputForm::ScaledPostNorm {
                        norm: shape.rms(b.bind(&format!("{p}post_norm.weight"), &[hidden])?),
                        layer_scale,
                    },
                });
            }
        }
        blocks.push(Block {
            sublayers,
            transition: None,
        });
    }
    if experts.is_some() && routed_layers == 0 {
        return Err(invalid("Gemma expert metadata names no routed layer"));
    }
    m.finish()?;
    b.finish()?;
    let vision = projector
        .map(|projector| describe_projector(projector, hidden))
        .transpose()?;
    let definition = ModelDefinition {
        family: FamilyId(ARCHITECTURE.into()),
        artifact_identity: identity,
        inputs: InputSemantics {
            coordinate_axes: 1,
        },
        decoder: Decoder {
            activation_dtype: ActivationDType::BF16,
            hidden,
            vocabulary,
            context_limit,
            residual: ResidualForm::Single,
            entry: EntryForm {
                embedding: embedding.clone(),
                scale: EmbeddingScale::SqrtHidden,
                norm: None,
                per_layer,
            },
            blocks,
            exit: ExitForm {
                norm: ExitNorm::Rms(shape.rms(output_norm)),
                output: embedding,
                softcap: Some(softcap),
                unpadded_vocabulary: None,
            },
            input_basis: input_basis.map(|b| b.to_contract()),
        },
        head: None,
        vision,
        draft: None,
    };
    definition
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    Ok(definition)
}

/// The attention sublayer of the layer at `p`. `shared` names the earlier
/// layer whose history a sharing layer reads.
fn attention(
    b: &mut Tensors,
    shape: &Shape,
    p: &str,
    geometry: &KindGeometry,
    kv_heads: u64,
    shared: Option<usize>,
) -> Result<Sublayer, Error> {
    let (hidden, width) = (shape.hidden, geometry.width);
    let head_rows = product(&[shape.heads, width])?;
    let kv_rows = product(&[kv_heads, width])?;
    let query = QueryProjection::Full(b.bind(&format!("{p}attn_q.weight"), &[head_rows, hidden])?);
    let query_norm =
        HeadNorm::Rms(shape.rms(b.bind(&format!("{p}attn_q_norm.weight"), &[width])?));
    let rows = match shared {
        None => {
            let value_name = format!("{p}attn_v.weight");
            HistoryRows::Own(RowProducer::Projected(ProjectedRows {
                key: b.bind(&format!("{p}attn_k.weight"), &[kv_rows, hidden])?,
                // Full layers without their own value projection use their
                // raw keys as values.
                value: if b.contains(&value_name) {
                    ValueSource::Projected(b.bind(&value_name, &[kv_rows, hidden])?)
                } else {
                    ValueSource::RawKey
                },
                key_conv: None,
                value_conv: None,
                key_norm: HeadNorm::Rms(
                    shape.rms(b.bind(&format!("{p}attn_k_norm.weight"), &[width])?),
                ),
                value_norm: ValueNorm::RmsUnweighted(UnweightedRms {
                    epsilon: shape.epsilon,
                }),
                domain: geometry.domain,
                rounding: RowRounding::None,
            }))
        }
        Some(source) => HistoryRows::Shared {
            source: SublayerIndex {
                block: source as u32,
                sublayer: 0,
            },
            part: 0,
        },
    };
    Ok(Sublayer {
        input: InputNorm::Rms(shape.rms(b.bind(&format!("{p}attn_norm.weight"), &[hidden])?)),
        op: Operator::Attention(Box::new(Attention {
            heads: shape.heads,
            kv_heads,
            width,
            query,
            query_keys: QueryKeys::Direct,
            gate: AttentionGate::None,
            query_norm,
            history: vec![HistorySource::visible(rows)],
            rotary: geometry.rotary.clone(),
            relative_bias: None,
            log_scale: None,
            scale: 1.0,
            media_rows: geometry.media_rows,
            sinks: AttentionSinks::None,
            output: OutputProjection::Full(
                b.bind(&format!("{p}attn_output.weight"), &[hidden, head_rows])?,
            ),
        })),
        post_conv: None,
        output: OutputForm::PostNorm(
            shape.rms(b.bind(&format!("{p}post_attention_norm.weight"), &[hidden])?),
        ),
    })
}

/// The GELU-tanh gated feed-forward of the layer at `p`.
fn dense(b: &mut Tensors, p: &str, hidden: u64, intermediate: u64) -> Result<Operator, Error> {
    Ok(Operator::DenseFfn(Box::new(DenseFfn {
        intermediate,
        up: FeedForwardUp::Gated {
            activation: ActivationFunction::GeluTanh,
            limit: None,
            gate: b.bind(&format!("{p}ffn_gate.weight"), &[intermediate, hidden])?,
            up: b.bind(&format!("{p}ffn_up.weight"), &[intermediate, hidden])?,
        },
        down: b.bind(&format!("{p}ffn_down.weight"), &[hidden, intermediate])?,
    })))
}

/// The routed experts of the layer at `p`: a softmax router over
/// `RMS(residual)·scale/√D` choosing the top experts with renormalized
/// weights, each expert's gate and up (stored fused as gate‖up, split by
/// rows, or as two stacks), and a per-expert output scale.
fn routed(
    b: &mut Tensors,
    shape: &Shape,
    p: &str,
    layer: u32,
    experts: &Experts,
    input_basis: Option<magnitude_family_common::InputBasisSpec>,
) -> Result<Operator, Error> {
    let hidden = shape.hidden;
    let fused = format!("{p}ffn_gate_up_exps.weight");
    let gate_name = format!("{p}ffn_gate_exps.weight");
    let up_name = format!("{p}ffn_up_exps.weight");
    let down = format!("{p}ffn_down_exps.weight");
    let use_fused = b.contains(&fused);
    let routed_input_basis = if let Some(basis) = input_basis {
        let names: &[&str] = if use_fused {
            &[fused.as_str(), down.as_str()]
        } else {
            &[gate_name.as_str(), up_name.as_str(), down.as_str()]
        };
        let (mut any_elastic, mut all_elastic) = (false, true);
        for &n in names {
            let is_elastic = b.encoding(n)?.is_elastic();
            any_elastic |= is_elastic;
            all_elastic &= is_elastic;
        }
        if any_elastic && !all_elastic {
            return Err(Error::invalid(format!(
                "Gemma 4 layer {layer}: routed expert weights cannot mix Elastic and non-Elastic encodings under {}",
                basis.kind_name()
            )));
        }
        if all_elastic {
            if !experts
                .intermediate
                .is_multiple_of(magnitude_family_common::INPUT_BASIS_BLOCK_SIZE)
            {
                return Err(invalid(format!(
                    "Gemma 4 layer {layer}: {} input basis requires expert intermediate ({}) to be divisible by {}",
                    basis.kind_name(),
                    experts.intermediate,
                    magnitude_family_common::INPUT_BASIS_BLOCK_SIZE,
                )));
            }
            Some(basis.for_layer(layer))
        } else {
            None
        }
    } else {
        None
    };
    let (gate, up) = if use_fused {
        let fused_shape = [experts.count, product(&[2, experts.intermediate])?, hidden];
        let fused = b.bind(&fused, &fused_shape)?;
        let rows = |start| {
            fused
                .slice_rows(start, experts.intermediate)
                .map_err(|error| Error::invalid(error.to_string()))
        };
        (rows(0)?, rows(experts.intermediate)?)
    } else {
        let stacked = [experts.count, experts.intermediate, hidden];
        (b.bind(&gate_name, &stacked)?, b.bind(&up_name, &stacked)?)
    };
    let expert_up = FeedForwardUp::Gated {
        activation: ActivationFunction::GeluTanh,
        limit: None,
        gate,
        up,
    };
    // Bind architectural `.scale` tensors before their `.weight` counterparts
    // so `Tensors::companion_scale` treats them as model parameters rather than
    // quantization companion scales.
    let router_input = b.bind_transformed(
        &format!("{p}ffn_gate_inp.scale"),
        &[hidden],
        vec![ImportTransform::Scale {
            factor: 1.0 / (hidden as f64).sqrt(),
        }],
    )?;
    let down_scale = format!("{p}ffn_down_exps.scale");
    let expert_scale = match b.encoding(&down)? {
        Encoding::Nvfp4 => None,
        _ => Some(b.bind(&down_scale, &[experts.count])?),
    };
    let expert_down = b.bind(&down, &[experts.count, hidden, experts.intermediate])?;
    if expert_scale.is_none()
        && !expert_down
            .transforms
            .iter()
            .any(|t| matches!(t, ImportTransform::ScaleByTensor { .. }))
    {
        return Err(HeaderError::MissingWeight(down_scale).into());
    }
    Ok(Operator::RoutedFfn(Box::new(RoutedFfn {
        experts: experts.count,
        selected: experts.selected,
        intermediate: experts.intermediate,
        router: Router {
            weight: b.bind(&format!("{p}ffn_gate_inp.weight"), &[experts.count, hidden])?,
            input: RouterInput::Residual(shape.rms(router_input)),
            score: ScoreFunction::Softmax,
            selection: ExpertSelection::TopK {
                bias: None,
                bias_space: RouterBiasSpace::Score,
            },
            media_bias: None,
            // The released router divides the selected probabilities by
            // their plain sum.
            normalization: RouteNormalization::Sum,
            scale: 1.0,
        },
        expert_up,
        expert_down,
        expert_scale,
        expert_output_norm: None,
        input_basis: routed_input_basis,
        latent: None,
        shared: None,
        routed_input: None,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_artifacts::gguf::{ByteOrder, TensorDescriptor};

    fn nvfp4_routed_directory(include_down_scale: bool) -> Directory {
        let mut tensors = vec![
            TensorDescriptor {
                name: "blk.0.ffn_gate_exps.weight".into(),
                shape: vec![4, 16, 32],
                encoding: Encoding::Nvfp4,
                offset: 0,
                nbytes: 0,
            },
            TensorDescriptor {
                name: "blk.0.ffn_gate_exps.scale".into(),
                shape: vec![4],
                encoding: Encoding::F32,
                offset: 0,
                nbytes: 0,
            },
            TensorDescriptor {
                name: "blk.0.ffn_up_exps.weight".into(),
                shape: vec![4, 16, 32],
                encoding: Encoding::Nvfp4,
                offset: 0,
                nbytes: 0,
            },
            TensorDescriptor {
                name: "blk.0.ffn_up_exps.scale".into(),
                shape: vec![4],
                encoding: Encoding::F32,
                offset: 0,
                nbytes: 0,
            },
            TensorDescriptor {
                name: "blk.0.ffn_gate_inp.scale".into(),
                shape: vec![32],
                encoding: Encoding::F32,
                offset: 0,
                nbytes: 0,
            },
            TensorDescriptor {
                name: "blk.0.ffn_gate_inp.weight".into(),
                shape: vec![4, 32],
                encoding: Encoding::F32,
                offset: 0,
                nbytes: 0,
            },
            TensorDescriptor {
                name: "blk.0.ffn_down_exps.weight".into(),
                shape: vec![4, 32, 16],
                encoding: Encoding::Nvfp4,
                offset: 0,
                nbytes: 0,
            },
        ];
        if include_down_scale {
            tensors.push(TensorDescriptor {
                name: "blk.0.ffn_down_exps.scale".into(),
                shape: vec![4],
                encoding: Encoding::F32,
                offset: 0,
                nbytes: 0,
            });
        }
        Directory {
            version: 3,
            byte_order: ByteOrder::Little,
            alignment: 32,
            data_offset: 0,
            metadata: Vec::new(),
            tensors,
        }
    }

    #[test]
    fn nvfp4_routed_requires_down_exps_scale() {
        let shape = Shape {
            hidden: 32,
            heads: 2,
            epsilon: 1e-6,
        };
        let experts = Experts {
            count: 4,
            selected: 2,
            intermediate: 16,
        };

        let valid = nvfp4_routed_directory(true);
        let meta = Metadata::new(&valid, ARCHITECTURE);
        let mut tensors = Tensors::new(&meta).unwrap();
        let Operator::RoutedFfn(op) =
            routed(&mut tensors, &shape, "blk.0.", 0, &experts, None).unwrap()
        else {
            panic!("expected RoutedFfn");
        };
        assert!(op.expert_scale.is_none());
        assert!(matches!(
            op.expert_down.transforms.as_slice(),
            [ImportTransform::ScaleByTensor { tensor, .. }] if tensor == "blk.0.ffn_down_exps.scale"
        ));
        tensors.finish().unwrap();

        let missing = nvfp4_routed_directory(false);
        let meta = Metadata::new(&missing, ARCHITECTURE);
        let mut tensors = Tensors::new(&meta).unwrap();
        let err = routed(&mut tensors, &shape, "blk.0.", 0, &experts, None).unwrap_err();
        assert_eq!(
            err.to_string(),
            "missing weight \"blk.0.ffn_down_exps.scale\""
        );
    }
}
