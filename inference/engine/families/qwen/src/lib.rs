//! What the Qwen families share: the metadata reader, the decoder geometry of
//! the Qwen 3.5 lineage and the builders of its sublayers (attention with an
//! interleaved gate, gated delta, dense and routed feed-forward), the Qwen3-VL
//! projector description and the input adapter. A family names its own
//! architectures and composes these; numerical facts that differ between
//! families stay in the family.

pub mod inputs;
mod projector;

pub use projector::describe_projector;

use magnitude_artifacts::gguf::Directory;
use magnitude_family_common::{
    HeaderError, INPUT_BASIS_BLOCK_SIZE, InputBasisSpec, Metadata, Tensors,
};
use magnitude_family_contracts::{
    ActivationFunction, Attention, AttentionGate, AttentionSinks, DenseFfn, ExpertSelection,
    FeedForwardUp,
    GateFunction, GateNormOrder, GatedDelta, HeadNorm, HistoryRows, HistorySource, MediaRowAttention,
    GateProjection, Operator, ProjectedRows, RecurrentDecay, RecurrentGate, RowProducer, RowRounding, TokenDomain, OutputProjection, QueryKeys, QueryProjection, RecurrentHeadMapping, RmsNorm,
    Rotary, RouteNormalization, RoutedFfn, Router, RouterBiasSpace,
    RouterInput, ScoreFunction, SharedExpert, SharedExpertGate, ValueNorm, ValueSource,
    WeightDescriptor, checked_product,
};

/// Failure to recognize or interpret a Qwen artifact: the family error,
/// which names every unsupported feature a header carries.
pub use magnitude_family_contracts::FamilyError as Error;

pub fn product(dimensions: &[u64]) -> Result<u64, Error> {
    checked_product(dimensions).map_err(|error| Error::invalid(error.to_string()))
}

/// Binds a block's weight by its name within the block.
pub type Weight<'a> = dyn FnMut(&str, &[u64]) -> Result<WeightDescriptor, Error> + 'a;

/// The trailing prediction blocks `nextn_predict_layers` declares among the
/// `block_count` stored blocks. More than one is not admitted until its GGUF
/// roles and execution semantics are qualified.
pub fn prediction_blocks(m: &Metadata, block_count: u64) -> Result<u64, Error> {
    match m.optional_count("nextn_predict_layers")? {
        None => Ok(0),
        Some(layers) if layers <= 1 && layers < block_count => Ok(layers),
        Some(_) => {
            let key = m.key("nextn_predict_layers");
            Err(Error::metadata(
                &key,
                format!("{key} must be at most one prediction layer"),
            ))
        }
    }
}

/// Whether any tensor of the prediction blocks after `layers` decoder layers
/// is stored. A conversion that drops the MTP weights can still count their
/// blocks in `block_count`, `nextn_predict_layers` and
/// `attention.recurrent_layers`; with none of them stored the decoder runs
/// without a built-in head, and a partly stored block is bound and refused.
pub fn stores_prediction_blocks(directory: &Directory, layers: u64, predictions: u64) -> bool {
    (layers..layers + predictions).any(|index| {
        let prefix = format!("blk.{index}.");
        directory
            .tensors
            .iter()
            .any(|tensor| tensor.name.starts_with(&prefix))
    })
}

/// The mixer of one decoder layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerKind {
    Attention,
    Recurrent,
}

/// Every decoder layer's mixer, read as llama.cpp reads it:
/// `attention.recurrent_layers` flags every stored block, the
/// attention-only prediction blocks last and never recurrent; without it,
/// one layer in every `full_attention_interval` is attention. A header
/// carrying both must have them agree.
pub fn mixer_kinds(
    m: &Metadata,
    layer_count: u64,
    predictions: u64,
) -> Result<Vec<MixerKind>, Error> {
    const FLAGS: &str = "attention.recurrent_layers";
    let by_interval = |interval: u64| -> Vec<MixerKind> {
        (0..layer_count)
            .map(|i| {
                if (i + 1) % interval == 0 {
                    MixerKind::Attention
                } else {
                    MixerKind::Recurrent
                }
            })
            .collect()
    };
    let blocks = layer_count + predictions;
    let Some(flags) = m.optional_flags(FLAGS, blocks).map_err(|error| match error {
        HeaderError::MetadataType { .. } => {
            let key = m.key(FLAGS);
            Error::metadata(
                &key,
                format!("{key} must be one flag for each of the {blocks} blocks"),
            )
        }
        error => error.into(),
    })? else {
        return Ok(by_interval(m.integer("full_attention_interval")?));
    };
    let (decoder, prediction) = flags.split_at(layer_count as usize);
    if prediction.iter().any(|recurrent| *recurrent) {
        let key = m.key(FLAGS);
        return Err(Error::metadata(
            &key,
            format!("{key} must be false for the attention-only prediction blocks"),
        ));
    }
    let kinds = decoder
        .iter()
        .map(|recurrent| {
            if *recurrent {
                MixerKind::Recurrent
            } else {
                MixerKind::Attention
            }
        })
        .collect::<Vec<_>>();
    if let Some(interval) = m.optional_integer("full_attention_interval")? {
        if kinds != by_interval(interval) {
            let key = m.key(FLAGS);
            return Err(Error::metadata(
                &key,
                format!("{key} must match the layer order full_attention_interval {interval} places"),
            ));
        }
    }
    Ok(kinds)
}

/// Expert widths of a routed artifact.
#[derive(Clone, Debug)]
pub struct Experts {
    pub count: u64,
    pub selected: u64,
    pub intermediate: u64,
    pub shared_intermediate: u64,
}

/// The decoder geometry of the Qwen 3.5 lineage.
#[derive(Clone, Debug)]
pub struct Geometry {
    pub hidden: u64,
    pub attention_heads: u64,
    pub kv_heads: u64,
    pub attention_width: u64,
    pub epsilon: f64,
    pub rotary: Rotary,
    pub convolution_width: u64,
    pub recurrent_key_heads: u64,
    pub recurrent_value_heads: u64,
    pub recurrent_width: u64,
    pub recurrent_inner: u64,
    pub recurrent_channels: u64,
    pub experts: Option<Experts>,
    /// The dense feed-forward width, or the expert width when routed.
    pub intermediate: u64,
    /// Optional artifact-level input-basis rotation (`rht256` or `wht256`) for routed experts.
    pub input_basis: Option<InputBasisSpec>,
}

impl Geometry {
    pub fn read(m: &Metadata, routed: bool) -> Result<Self, Error> {
        m.reject_rope_scaling()?;
        let sections = <[u64; 4]>::try_from(m.counts("rope.dimension_sections")?).map_err(|_| {
            Error::invalid("Qwen rotary sections must contain four nonnegative integers")
        })?;
        if sections[3] != 0 {
            return Err(Error::invalid("Qwen rotary fourth section must be zero"));
        }
        let experts = if routed {
            // Converters write dense `feed_forward_length` (Ollama's as zero)
            // beside routed keys; it sizes no sublayer of an all-routed decoder.
            m.ignore("feed_forward_length");
            Some(Experts {
                count: m.integer("expert_count")?,
                selected: m.integer("expert_used_count")?,
                intermediate: m.integer("expert_feed_forward_length")?,
                shared_intermediate: m.integer("expert_shared_feed_forward_length")?,
            })
        } else {
            None
        };
        let hidden = m.integer("embedding_length")?;
        let intermediate = match &experts {
            Some(experts) => experts.intermediate,
            None => m.integer("feed_forward_length")?,
        };
        let attention_heads = m.integer("attention.head_count")?;
        let kv_heads = m.integer("attention.head_count_kv")?;
        let attention_width = m.integer("attention.key_length")?;
        let recurrent_key_heads = m.integer("ssm.group_count")?;
        let recurrent_value_heads = m.integer("ssm.time_step_rank")?;
        let recurrent_width = m.integer("ssm.state_size")?;
        let recurrent_inner = product(&[recurrent_value_heads, recurrent_width])?;
        m.invariant_count(
            "attention.value_length",
            attention_width,
            "equal to attention.key_length",
        )?;
        m.invariant_count(
            "ssm.inner_size",
            recurrent_inner,
            "equal to ssm.time_step_rank * ssm.state_size",
        )?;
        let epsilon = m.positive_number("attention.layer_norm_rms_epsilon")?;
        let rotary = Rotary::Interleaved {
            width: m.integer("rope.dimension_count")?,
            base: m.number("rope.freq_base")?,
            sections: sections.into(),
            axis_pattern: vec![0, 1, 2],
        };
        let convolution_width = m.integer("ssm.conv_kernel")?;
        let recurrent_channels = product(&[
            recurrent_key_heads
                .checked_mul(2)
                .and_then(|heads| heads.checked_add(recurrent_value_heads))
                .ok_or_else(|| Error::invalid("Qwen recurrent dimensions overflow"))?,
            recurrent_width,
        ])?;
        let input_basis = m.input_basis()?;
        if let Some(basis) = input_basis {
            if !hidden.is_multiple_of(INPUT_BASIS_BLOCK_SIZE) {
                return Err(Error::invalid(format!(
                    "Qwen: {} input basis requires embedding_length ({hidden}) to be divisible by {INPUT_BASIS_BLOCK_SIZE}",
                    basis.kind_name(),
                )));
            }
            if let Some(ref e) = experts {
                if !e.intermediate.is_multiple_of(INPUT_BASIS_BLOCK_SIZE) {
                    return Err(Error::invalid(format!(
                        "Qwen: {} input basis requires expert_feed_forward_length ({}) to be divisible by {INPUT_BASIS_BLOCK_SIZE}",
                        basis.kind_name(),
                        e.intermediate
                    )));
                }
            }
        }
        Ok(Self {
            hidden,
            attention_heads,
            kv_heads,
            attention_width,
            epsilon,
            rotary,
            convolution_width,
            recurrent_key_heads,
            recurrent_value_heads,
            recurrent_width,
            recurrent_inner,
            recurrent_channels,
            experts,
            intermediate,
            input_basis,
        })
    }

    pub fn rms(&self, weight: WeightDescriptor) -> RmsNorm {
        RmsNorm {
            weight,
            epsilon: self.epsilon,
        }
    }

    /// Attention with a sigmoid gate interleaved in the query rows, head
    /// norms on queries and keys, and its own token history.
    pub fn attention(&self, weight: &mut Weight) -> Result<Attention, Error> {
        let (heads, kv_heads, width, hidden) = (
            self.attention_heads,
            self.kv_heads,
            self.attention_width,
            self.hidden,
        );
        Ok(Attention {
            heads,
            kv_heads,
            width,
            query: QueryProjection::Full(weight(
                "attn_q.weight",
                &[product(&[2, heads, width])?, hidden],
            )?),
            query_keys: QueryKeys::Direct,
            gate: AttentionGate::Interleaved {
                function: GateFunction::Sigmoid,
            },
            query_norm: HeadNorm::Rms(self.rms(weight("attn_q_norm.weight", &[width])?)),
            history: vec![HistorySource::visible(HistoryRows::Own(RowProducer::Projected(
                ProjectedRows {
                    key: weight("attn_k.weight", &[product(&[kv_heads, width])?, hidden])?,
                    value: ValueSource::Projected(weight(
                        "attn_v.weight",
                        &[product(&[kv_heads, width])?, hidden],
                    )?),
                    key_conv: None,
                    value_conv: None,
                    key_norm: HeadNorm::Rms(self.rms(weight("attn_k_norm.weight", &[width])?)),
                    value_norm: ValueNorm::None,
                    domain: TokenDomain::Token,
                    rounding: RowRounding::None,
                },
            )))],
            rotary: self.rotary.clone(),
            relative_bias: None,
            log_scale: None,
            scale: 1.0 / (width as f64).sqrt(),
            media_rows: MediaRowAttention::Causal,
            sinks: AttentionSinks::None,
            output: OutputProjection::Full(weight(
                "attn_output.weight",
                &[hidden, product(&[heads, width])?],
            )?),
        })
    }

    /// Gated DeltaNet with tiled heads.
    pub fn gated_delta(
        &self,
        tensors: &mut Tensors,
        prefix: &str,
        output_gate: GateFunction,
    ) -> Result<GatedDelta, Error> {
        let (channels, inner, value_heads, hidden) = (
            self.recurrent_channels,
            self.recurrent_inner,
            self.recurrent_value_heads,
            self.hidden,
        );
        let convolution = tensors.bind_conv1d(
            &format!("{prefix}ssm_conv1d.weight"),
            channels,
            self.convolution_width,
        )?;
        let (query_key_value, gate_projection) = {
            let merged_name = format!("{prefix}attn_qkv_gate.weight");
            if tensors.contains(&merged_name) {
                let total = channels
                    .checked_add(inner)
                    .ok_or_else(|| Error::invalid("Qwen recurrent qkv_gate dimensions overflow"))?;
                let merged = tensors.bind(&merged_name, &[total, hidden])?;
                let qkv = merged
                    .slice_rows(0, channels)
                    .map_err(|error| Error::invalid(error.to_string()))?;
                let gate = merged
                    .slice_rows(channels, inner)
                    .map_err(|error| Error::invalid(error.to_string()))?;
                (qkv, gate)
            } else {
                (
                    tensors.bind(&format!("{prefix}attn_qkv.weight"), &[channels, hidden])?,
                    tensors.bind(&format!("{prefix}attn_gate.weight"), &[inner, hidden])?,
                )
            }
        };
        let (beta, alpha) = {
            let merged_name = format!("{prefix}ssm_beta_alpha.weight");
            if tensors.contains(&merged_name) {
                let total = product(&[2, value_heads])?;
                let merged = tensors.bind(&merged_name, &[total, hidden])?;
                let beta = merged
                    .slice_rows(0, value_heads)
                    .map_err(|error| Error::invalid(error.to_string()))?;
                let alpha = merged
                    .slice_rows(value_heads, value_heads)
                    .map_err(|error| Error::invalid(error.to_string()))?;
                (beta, alpha)
            } else {
                (
                    tensors.bind(&format!("{prefix}ssm_beta.weight"), &[value_heads, hidden])?,
                    tensors.bind(&format!("{prefix}ssm_alpha.weight"), &[value_heads, hidden])?,
                )
            }
        };
        let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
            Ok(tensors.bind(&format!("{prefix}{name}"), shape)?)
        };
        Ok(GatedDelta {
            convolution_width: self.convolution_width,
            key_heads: self.recurrent_key_heads,
            value_heads,
            width: self.recurrent_width,
            value_width: None,
            householder_steps: 1,
            head_mapping: RecurrentHeadMapping::Tiled,
            query_key_value,
            convolution,
            beta,
            decay: RecurrentDecay::PerHead {
                alpha,
                time_bias: weight("ssm_dt.bias", &[value_heads])?,
                decay: weight("ssm_a", &[value_heads])?,
                decay_min: None,
            },
            // The engine's own choice, not the model's: Qwen's L2 norm of q and
            // k (FLA's l2norm) adds 1e-6 to the sum of squares, and the engine
            // adds the RMS epsilon scaled by the head width, as it did before
            // the definition stated it; its KL against the reference is
            // judged with that choice.
            key_norm_epsilon: self.epsilon * self.recurrent_width as f64,
            norm: self.rms(weight("ssm_norm.weight", &[self.recurrent_width])?),
            gate_norm_order: GateNormOrder::NormBeforeGate,
            output_gate: RecurrentGate {
                projection: GateProjection::Full(gate_projection),
                function: output_gate,
            },
            output: weight("ssm_out.weight", &[hidden, inner])?,
        })
    }

    /// The routed feed-forward with a sigmoid-gated shared expert, or the
    /// dense one of `intermediate` width.
    pub fn feed_forward(
        &self,
        tensors: &mut Tensors,
        prefix: &str,
        layer: u32,
        intermediate: u64,
    ) -> Result<Operator, Error> {
        let hidden = self.hidden;
        let bind = |tensors: &mut Tensors, name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
            Ok(tensors.bind(&format!("{prefix}{name}"), shape)?)
        };
        Ok(if let Some(e) = &self.experts {
            let canon_gate = format!("{prefix}ffn_gate_exps.weight");
            let canon_up = format!("{prefix}ffn_up_exps.weight");
            let canon_down = format!("{prefix}ffn_down_exps.weight");
            let rht_gate = format!("{prefix}ffn_gate_exps.rht256.weight");
            let rht_up = format!("{prefix}ffn_up_exps.rht256.weight");
            let rht_down = format!("{prefix}ffn_down_exps.rht256.weight");
            let wht_gate = format!("{prefix}ffn_gate_exps.wht256.weight");
            let wht_up = format!("{prefix}ffn_up_exps.wht256.weight");
            let wht_down = format!("{prefix}ffn_down_exps.wht256.weight");
            let (exp_gate, exp_up, exp_down, input_basis) = match self.input_basis {
                Some(basis) => {
                    let (suffix_gate, suffix_up, suffix_down, other_gate, other_up, other_down) =
                        match basis {
                            InputBasisSpec::Rht256 { .. } => (
                                &rht_gate, &rht_up, &rht_down, &wht_gate, &wht_up, &wht_down,
                            ),
                            InputBasisSpec::Wht256 => (
                                &wht_gate, &wht_up, &wht_down, &rht_gate, &rht_up, &rht_down,
                            ),
                        };
                    if tensors.contains(other_gate)
                        || tensors.contains(other_up)
                        || tensors.contains(other_down)
                    {
                        return Err(Error::invalid(format!(
                            "Qwen layer {layer}: routed expert input-basis suffix disagrees with magnitude.input_basis.kind = {:?}",
                            basis.kind_name()
                        )));
                    }
                    let has_suffix = tensors.contains(suffix_gate)
                        || tensors.contains(suffix_up)
                        || tensors.contains(suffix_down);
                    let has_canon = tensors.contains(&canon_gate)
                        || tensors.contains(&canon_up)
                        || tensors.contains(&canon_down);
                    if has_suffix && has_canon {
                        return Err(Error::invalid(format!(
                            "Qwen layer {layer}: canonical and {} routed expert weights cannot coexist",
                            basis.kind_name()
                        )));
                    }
                    let (g, u, d, rotated) = if has_suffix {
                        (suffix_gate, suffix_up, suffix_down, true)
                    } else {
                        let names = [&canon_gate, &canon_up, &canon_down];
                        let any_elastic = names
                            .iter()
                            .any(|n| tensors.encoding(n).is_ok_and(|enc| enc.is_elastic()));
                        let all_elastic = names
                            .iter()
                            .all(|n| tensors.encoding(n).is_ok_and(|enc| enc.is_elastic()));
                        if any_elastic && !all_elastic {
                            return Err(Error::invalid(format!(
                                "Qwen layer {layer}: canonical routed expert weights cannot mix Elastic and non-Elastic encodings under {}",
                                basis.kind_name()
                            )));
                        }
                        (&canon_gate, &canon_up, &canon_down, all_elastic)
                    };
                    (
                        tensors.bind(g, &[e.count, e.intermediate, hidden])?,
                        tensors.bind(u, &[e.count, e.intermediate, hidden])?,
                        tensors.bind(d, &[e.count, hidden, e.intermediate])?,
                        rotated.then(|| basis.for_layer(layer)),
                    )
                }
                None => {
                    if tensors.contains(&rht_gate)
                        || tensors.contains(&rht_up)
                        || tensors.contains(&rht_down)
                        || tensors.contains(&wht_gate)
                        || tensors.contains(&wht_up)
                        || tensors.contains(&wht_down)
                    {
                        return Err(Error::invalid(format!(
                            "Qwen layer {layer}: found rotated routed expert weight without magnitude.input_basis metadata"
                        )));
                    }
                    (
                        tensors.bind(&canon_gate, &[e.count, e.intermediate, hidden])?,
                        tensors.bind(&canon_up, &[e.count, e.intermediate, hidden])?,
                        tensors.bind(&canon_down, &[e.count, hidden, e.intermediate])?,
                        None,
                    )
                }
            };
            Operator::RoutedFfn(Box::new(RoutedFfn {
                experts: e.count,
                selected: e.selected,
                intermediate: e.intermediate,
                router: Router {
                    weight: bind(tensors, "ffn_gate_inp.weight", &[e.count, hidden])?,
                    input: RouterInput::Operator,
                    score: ScoreFunction::Softmax,
                    selection: ExpertSelection::TopK {
                        bias: None,
                        bias_space: RouterBiasSpace::Score,
                    },
                    media_bias: None,
                    normalization: RouteNormalization::Sum,
                    scale: 1.0,
                },
                expert_up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit: None,
                    gate: exp_gate,
                    up: exp_up,
                },
                expert_down: exp_down,
                expert_scale: None,
                expert_output_norm: None,
                input_basis,
                latent: None,
                shared: Some({
                    let gate_name = format!("{prefix}ffn_gate_shexp.weight");
                    let up_name = format!("{prefix}ffn_up_shexp.weight");
                    let down_name = format!("{prefix}ffn_down_shexp.weight");
                    let shared_elastic = [gate_name.as_str(), up_name.as_str(), down_name.as_str()]
                        .into_iter()
                        .any(|n| tensors.encoding(n).is_ok_and(|e| e.is_elastic()));
                    SharedExpert {
                        intermediate: e.shared_intermediate,
                        up: FeedForwardUp::Gated {
                            activation: ActivationFunction::Silu,
                            limit: None,
                            gate: bind(
                                tensors,
                                "ffn_gate_shexp.weight",
                                &[e.shared_intermediate, hidden],
                            )?,
                            up: bind(
                                tensors,
                                "ffn_up_shexp.weight",
                                &[e.shared_intermediate, hidden],
                            )?,
                        },
                        down: bind(
                            tensors,
                            "ffn_down_shexp.weight",
                            &[hidden, e.shared_intermediate],
                        )?,
                        gate: SharedExpertGate::Sigmoid(bind(
                            tensors,
                            "ffn_gate_inp_shexp.weight",
                            &[hidden],
                        )?),
                        output_norm: None,
                        input_basis: shared_elastic
                            .then(|| self.input_basis.map(|b| b.to_contract()))
                            .flatten(),
                    }
                }),
                routed_input: None,
            }))
        } else {
            Operator::DenseFfn(Box::new(DenseFfn {
                intermediate,
                up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit: None,
                    gate: bind(tensors, "ffn_gate.weight", &[intermediate, hidden])?,
                    up: bind(tensors, "ffn_up.weight", &[intermediate, hidden])?,
                },
                down: bind(tensors, "ffn_down.weight", &[hidden, intermediate])?,
            }))
        })
    }
}
