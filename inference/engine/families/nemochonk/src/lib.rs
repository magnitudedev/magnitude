//! Mistral 5 ("NemoChonk", `nemochonk`) artifact recognition and numerical
//! interpretation, from llama.cpp-convention GGUFs (both Nano and Flash, full
//! checkpoints and golden slices, with embedded or separate MTP heads and
//! Pixtral vision projectors).
//!
//! Architecture summary:
//! - Residual stream: static 3-stream hyper-connections
//!   (`ResidualForm::HyperConnections { streams, mixing: Static }`) with
//!   pre-activated per-site `hc_*_read`, `hc_*_write`, `hc_*_mix` weights and
//!   static exit read `hc_head_read` followed by `output_norm`.
//! - Mixers (selected per block by `attention.head_count_kv[b]`):
//!   - `0`: Gated DeltaProduct (`P = 3` Householder steps, rectangular state
//!     `DK = 128`, `DV = 64`, `GateNormOrder::GateBeforeNorm`, optional
//!     log-decay lower bound `ssm.decay_min`, L2 key/query norm epsilon `1e-6`,
//!     separate `attn_q`, `attn_k`, `attn_v` bound via `AppendRows`).
//!   - `1`: Sparse MQA without RoPE (`Rotary::None`, `scale = 1 / sqrt(head_dim)`),
//!     paired with a per-layer Lightning Indexer (`CenteredNorm` pre-norm on
//!     hidden query input, `LayerNorm` token keys at `rate = 1`, projected head
//!     weights, `scale = (heads · width)^(-1/2)`).
//! - Feed-forwards (selected per block by `feed_forward_length[b]` and
//!   `expert_feed_forward_length[b]`):
//!   - Dense FFN: clamped ReLU² (`cap = 16.0`).
//!   - Routed Latent MoE: sigmoid routing with `score` (Nano) or `logit` (Flash)
//!     selection bias, optional sum normalization, `routed_scale`, latent down /
//!     clamped ReLU² experts / latent RMSNorm (`ffn_routed_norm`) / latent up,
//!     clamped ReLU² shared expert, and pre-mixer shortcut input (`hc_moe_read`
//!     + `ffn_pre_exp_norm`) when present.
//!   - Mixer-only block (1 sublayer) when both widths are 0.
//! - MTP head (`nextn_predict_layers = 1`): single residual stream, Megatron
//!   `enorm`/`hnorm`/`eh_proj` combination, Sparse MQA + Latent MoE (with
//!   single-stream shortcut when `ffn_pre_exp_norm` exists on Nano, without on
//!   Flash), `shared_head_norm`, and shared target readout; supported both
//!   embedded (`HeadComponent::Target`) and as a separate draft GGUF
//!   (`HeadComponent::Draft`).

mod family;
mod head;
pub mod projector;

pub use family::{NemochonkFamily, IMAGE_END_TOKEN, IMAGE_PLACEHOLDER, IMAGE_WITH_END_PLACEHOLDER};
pub use head::inspect_head;

use magnitude_artifacts::{
    gguf::{Directory, Value},
    PackageIdentity,
};
use magnitude_family_common::{Metadata, Tensors};
use magnitude_family_contracts::{
    checked_product, ActivationDType, ActivationFunction, Attention, AttentionGate, AttentionSinks,
    Block, Candidates, CenteredNorm, Decoder, DenseFfn, EmbeddingScale, EntryForm, ExitForm,
    ExitNorm, ExitSite, ExpertSelection, FamilyError, FamilyId, FeedForwardUp, GateFunction,
    GateNormOrder, GateProjection, GatedDelta, GluCap, HeadComponent, HeadNorm, HeadWeights,
    HistoryReads, HistoryRows, HistorySource, HyperConnectionExit, HyperConnectionInput,
    HyperConnectionMixing, HyperConnectionWeights, HyperConnections, ImportTransform, Indexer,
    IndexerInput, IndexerKeys, IndexerQuery, InputNorm, InputSemantics, LatentExperts, LayerNorm,
    MediaRowAttention, ModelDefinition, Operator, OutputForm, OutputProjection, Pool, PoolNorm,
    PooledRows, ProjectedRows, QueryKeys, QueryProjection, RecurrentDecay, RecurrentGate,
    RecurrentHeadMapping, ResidualForm, RmsNorm, Rotary, RouteNormalization, RoutedFfn, Router,
    RouterBiasSpace, RouterInput, RowProducer, RowRounding, ScoreFunction, Selection, SharedExpert,
    SharedExpertGate, ShortcutInput, StaticSite, Sublayer, TokenDomain, ValueNorm, ValueSource,
    WeightDescriptor,
};

pub const FAMILY_ID: &str = "nemochonk";
pub const MISTRAL5_ARCH: &str = "mistral5";
pub const ARCHITECTURES: &[&str] = &[FAMILY_ID, MISTRAL5_ARCH];

/// llama.cpp GGUF dialect for Mistral 5 ("NemoChonk"):
/// - `Nemochonk` (`general.architecture = "nemochonk"`, PR #35028): pre-activated
///   `hc_*` wide-residual tensors and Householder-major `[P, H, ...]` GDP layout.
/// - `Mistral5` (`general.architecture = "mistral5"`): raw `wide_res_*` logits
///   with `wide_residual.max_forget` and head-major `[H, P, ...]` GDP layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dialect {
    Nemochonk,
    Mistral5,
}

impl Dialect {
    pub(crate) fn architecture(self) -> &'static str {
        match self {
            Self::Nemochonk => FAMILY_ID,
            Self::Mistral5 => MISTRAL5_ARCH,
        }
    }
}

/// llama.cpp's `expert_gating_func` for sigmoid scores
/// (`LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`).
const SIGMOID: u64 = 2;

/// Default Gated DeltaProduct Householder update count (`P`).
const DEFAULT_HOUSEHOLDER_STEPS: u64 = 3;

/// Default clamped ReLU² softcap (`squared_relu_tanh_clamp_scale`).
const DEFAULT_RELU_CLAMP: f64 = 16.0;

/// Gated DeltaProduct q/k L2 normalization epsilon (`1e-6`).
const GDP_KEY_NORM_EPSILON: f64 = 1e-6;

pub fn recognize(directory: &Directory) -> Result<&'static str, FamilyError> {
    match directory
        .value("general.architecture")
        .and_then(Value::string)
    {
        Some(FAMILY_ID) => Ok(FAMILY_ID),
        Some(MISTRAL5_ARCH) => Ok(MISTRAL5_ARCH),
        architecture => Err(FamilyError::invalid(format!(
            "GGUF architecture {architecture:?} is not one of {ARCHITECTURES:?}"
        ))),
    }
}

pub(crate) fn recognize_dialect(directory: &Directory) -> Result<Dialect, FamilyError> {
    match recognize(directory)? {
        FAMILY_ID => Ok(Dialect::Nemochonk),
        MISTRAL5_ARCH => Ok(Dialect::Mistral5),
        other => unreachable!("recognize only returns known architectures, got {other:?}"),
    }
}

/// Permutation from head-major `[H, P]` to Householder-major `[P, H]`.
fn gdp_beta_permute_order(heads: u64, steps: u64) -> Result<Vec<u64>, FamilyError> {
    let total = usize::try_from(product(&[steps, heads])?)
        .map_err(|_| FamilyError::invalid("nemochonk GDP beta permutation overflows usize"))?;
    let mut order = Vec::with_capacity(total);
    for p in 0..steps {
        for h in 0..heads {
            order.push(h * steps + p);
        }
    }
    Ok(order)
}

/// Permutation over concatenated `[Q, K, V]` channels from head-major
/// `K: [H_k, P, D_k], V: [H_v, P, D_v]` to Householder-major
/// `K: [P, H_k, D_k], V: [P, H_v, D_v]` (leaving `Q` untouched).
fn gdp_qkv_permute_order(g: &GdpGeometry) -> Result<Vec<u64>, FamilyError> {
    let q_rows = product(&[g.key_heads, g.key_width])?;
    let k_rows = product(&[g.householder_steps, g.key_heads, g.key_width])?;
    let v_rows = product(&[g.householder_steps, g.value_heads, g.value_width])?;
    let channels = q_rows
        .checked_add(k_rows)
        .and_then(|n| n.checked_add(v_rows))
        .ok_or_else(|| FamilyError::invalid("nemochonk GDP channel permutation overflows"))?;
    let total = usize::try_from(channels)
        .map_err(|_| FamilyError::invalid("nemochonk GDP channel permutation overflows usize"))?;
    let mut order = Vec::with_capacity(total);
    order.extend(0..q_rows);
    for p in 0..g.householder_steps {
        for h in 0..g.key_heads {
            let src_base = q_rows + (h * g.householder_steps + p) * g.key_width;
            order.extend(src_base..src_base + g.key_width);
        }
    }
    let v_base = q_rows + k_rows;
    for p in 0..g.householder_steps {
        for h in 0..g.value_heads {
            let src_base = v_base + (h * g.householder_steps + p) * g.value_width;
            order.extend(src_base..src_base + g.value_width);
        }
    }
    Ok(order)
}

pub(crate) fn product(dimensions: &[u64]) -> Result<u64, FamilyError> {
    checked_product(dimensions).map_err(|error| FamilyError::invalid(error.to_string()))
}

/// A block's mixer (`attention.head_count_kv`: 0 = Gated DeltaProduct, 1 = Sparse MQA).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mixer {
    DeltaProduct,
    SparseMqa,
}

/// A block's feed-forward kind, inferred from `feed_forward_length[b]` and
/// `expert_feed_forward_length[b]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FeedForwardKind {
    None,
    Dense(u64),
    Routed(u64),
}

/// Per-layer binder helper over a shared [`Tensors`] directory.
pub(crate) struct Layer<'a, 'b> {
    pub(crate) tensors: &'a mut Tensors<'b>,
    pub(crate) prefix: String,
}

impl<'a, 'b> Layer<'a, 'b> {
    pub(crate) fn name(&self, suffix: &str) -> String {
        format!("{}{suffix}", self.prefix)
    }

    pub(crate) fn contains(&self, suffix: &str) -> bool {
        self.tensors.contains(&self.name(suffix))
    }

    pub(crate) fn weight(&mut self, suffix: &str, shape: &[u64]) -> Result<WeightDescriptor, FamilyError> {
        let name = self.name(suffix);
        Ok(self.tensors.bind(&name, shape)?)
    }

    pub(crate) fn transformed(
        &mut self,
        suffix: &str,
        stored: &[u64],
        transforms: Vec<ImportTransform>,
    ) -> Result<WeightDescriptor, FamilyError> {
        let name = self.name(suffix);
        Ok(self.tensors.bind_transformed(&name, stored, transforms)?)
    }

    pub(crate) fn conv1d(
        &mut self,
        suffix: &str,
        channels: u64,
        taps: u64,
    ) -> Result<WeightDescriptor, FamilyError> {
        let name = self.name(suffix);
        Ok(self.tensors.bind_conv1d(&name, channels, taps)?)
    }

    pub(crate) fn parts(
        &mut self,
        first: (&str, &[u64]),
        appended: &[(&str, &[u64])],
        merge_leading_axes: bool,
    ) -> Result<WeightDescriptor, FamilyError> {
        let first_name = self.name(first.0);
        let names = appended
            .iter()
            .map(|(name, _)| self.name(name))
            .collect::<Vec<_>>();
        let appended = names
            .iter()
            .zip(appended)
            .map(|(name, (_, shape))| (name.as_str(), *shape))
            .collect::<Vec<_>>();
        Ok(self
            .tensors
            .bind_rows((first_name.as_str(), first.1), &appended, merge_leading_axes)?)
    }
}

/// MoE geometry shared across every routed block (absent only on a slice with no
/// routed blocks and no expert metadata).
#[derive(Clone, Debug)]
pub(crate) struct MoeGeometry {
    pub(crate) experts: u64,
    pub(crate) selected: u64,
    pub(crate) shared_count: u64,
    pub(crate) shared_width_override: Option<u64>,
    pub(crate) latent_width: u64,
    pub(crate) normalization: RouteNormalization,
    pub(crate) scale: f64,
    pub(crate) bias_space: RouterBiasSpace,
}

/// Gated DeltaProduct geometry shared across recurrent blocks.
#[derive(Clone, Debug)]
pub(crate) struct GdpGeometry {
    pub(crate) conv_kernel: u64,
    pub(crate) key_heads: u64,
    pub(crate) value_heads: u64,
    pub(crate) key_width: u64,
    pub(crate) value_width: u64,
    pub(crate) householder_steps: u64,
    pub(crate) decay_min: Option<f64>,
}

/// Architecture geometry parsed from `nemochonk.*` or `mistral5.*` metadata.
pub(crate) struct Geometry {
    pub(crate) dialect: Dialect,
    pub(crate) hidden: u64,
    pub(crate) heads: u64,
    pub(crate) head_dim: u64,
    pub(crate) epsilon: f64,
    pub(crate) indexer_epsilon: f64,
    pub(crate) indexer_heads: u64,
    pub(crate) indexer_width: u64,
    pub(crate) indexer_top_k: u64,
    pub(crate) streams: u64,
    pub(crate) max_forget: Option<f64>,
    pub(crate) relu_cap: GluCap,
    pub(crate) gdp: GdpGeometry,
    pub(crate) moe: Option<MoeGeometry>,
    pub(crate) mixers: Vec<Mixer>,
    pub(crate) ffns: Vec<FeedForwardKind>,
}

impl Geometry {
    pub(crate) fn read(m: &Metadata, dialect: Dialect, blocks: u64) -> Result<Self, FamilyError> {
        // NemoChonk is NoPE; TextModel::set_gguf_parameters still writes
        // rope.freq_base from params.json's rope_theta.
        m.ignore("rope.freq_base");
        m.invariant_count("rope.dimension_count", 0, "0 (no rotary positions)")?;

        let hidden = m.integer("embedding_length")?;
        let heads = match m.value("attention.head_count") {
            Some(Value::Array(_)) => {
                let heads_arr = m.layer_counts("attention.head_count", blocks)?;
                let first = heads_arr[0];
                if first == 0 || heads_arr.iter().any(|&h| h != first) {
                    let key = m.key("attention.head_count");
                    return Err(FamilyError::metadata(
                        &key,
                        format!("{key} must be a positive uniform integer across layers"),
                    ));
                }
                first
            }
            _ => m.integer("attention.head_count")?,
        };
        let kv_counts = m.uniform_or_layer_counts("attention.head_count_kv", blocks)?;
        let kv_key = m.key("attention.head_count_kv");
        let mixers = kv_counts
            .into_iter()
            .enumerate()
            .map(|(block, kv)| match kv {
                0 => Ok(Mixer::DeltaProduct),
                1 => Ok(Mixer::SparseMqa),
                other => Err(FamilyError::metadata(
                    &kv_key,
                    format!("{kv_key}: block {block} states {other} kv heads (expected 0 or 1)"),
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(indexer_types) = m.optional_flags("attention.indexer.types", blocks)? {
            for (block, (&has_indexer, &mixer)) in indexer_types.iter().zip(&mixers).enumerate() {
                let expected = mixer == Mixer::SparseMqa;
                if has_indexer != expected {
                    let key = m.key("attention.indexer.types");
                    return Err(FamilyError::metadata(
                        &key,
                        format!(
                            "{key}: block {block} states {has_indexer} but attention.head_count_kv expects {expected}"
                        ),
                    ));
                }
            }
        }

        let head_dim = match m.optional_integer("attention.key_length")? {
            Some(width) => width,
            None => {
                if !hidden.is_multiple_of(heads) {
                    return Err(FamilyError::metadata(
                        m.key("attention.key_length"),
                        "missing attention.key_length and embedding_length is not divisible by head_count",
                    ));
                }
                hidden / heads
            }
        };
        m.invariant_count(
            "attention.value_length",
            head_dim,
            "equal to attention.key_length",
        )?;

        let epsilon = m.positive_number("attention.layer_norm_rms_epsilon")?;
        let indexer_epsilon = m.positive_number("attention.layer_norm_epsilon")?;
        let indexer_heads = m.integer("attention.indexer.head_count")?;
        let indexer_width = m.integer("attention.indexer.key_length")?;
        let indexer_top_k = m.integer("attention.indexer.top_k")?;
        let streams = match m.optional_integer("hyper_connection.count")? {
            Some(count) => count,
            None => m.integer("wide_residual.stream_count")?,
        };
        let max_forget = match m.optional_number("wide_residual.max_forget")? {
            None => None,
            Some(v) if (0.0..=1.0).contains(&v) => Some(v),
            Some(_) => {
                let key = m.key("wide_residual.max_forget");
                return Err(FamilyError::metadata(
                    &key,
                    format!("{key} must lie in [0, 1]"),
                ));
            }
        };

        let conv_kernel = m.integer("ssm.conv_kernel")?;
        let key_heads = m.integer("ssm.group_count")?;
        let value_heads = m.integer("ssm.time_step_rank")?;
        let key_width = m.integer("ssm.state_size")?;
        let ssm_inner = m.integer("ssm.inner_size")?;
        if !ssm_inner.is_multiple_of(value_heads) {
            let key = m.key("ssm.inner_size");
            return Err(FamilyError::metadata(
                &key,
                format!("{key} ({ssm_inner}) is not divisible by ssm.time_step_rank ({value_heads})"),
            ));
        }
        let value_width = ssm_inner / value_heads;
        let householder_steps = match m.optional_integer("ssm.householder_count")? {
            Some(v) => v,
            None => m
                .optional_integer("gdp.householder_count")?
                .unwrap_or(DEFAULT_HOUSEHOLDER_STEPS),
        };
        let decay_key = if m.value("ssm.decay_min").is_some() {
            "ssm.decay_min"
        } else {
            "gdp.decay_lower_bound"
        };
        let decay_min = match m.optional_number(decay_key)? {
            None | Some(0.0) => None,
            Some(v) if v < 0.0 => Some(v),
            Some(_) => {
                let key = m.key(decay_key);
                return Err(FamilyError::metadata(
                    &key,
                    format!("{key} must be non-positive"),
                ));
            }
        };

        let relu_key = if m.value("relu_clamp").is_some() {
            "relu_clamp"
        } else {
            "activation.relu_sqr_clamp"
        };
        let relu_clamp_value = m
            .optional_positive_number(relu_key)?
            .unwrap_or(DEFAULT_RELU_CLAMP);
        let relu_cap = GluCap::new(relu_clamp_value).map_err(|error| {
            FamilyError::metadata(m.key(relu_key), error.to_string())
        })?;

        let dense_lengths = m.uniform_or_layer_counts("feed_forward_length", blocks)?;
        let expert_lengths = match m.value("expert_feed_forward_length") {
            Some(_) => m.uniform_or_layer_counts("expert_feed_forward_length", blocks)?,
            None => vec![0; blocks as usize],
        };
        let mut ffns = Vec::with_capacity(blocks as usize);
        for (block, (&dense, &routed)) in dense_lengths.iter().zip(&expert_lengths).enumerate() {
            match (dense > 0, routed > 0) {
                (false, false) => ffns.push(FeedForwardKind::None),
                (true, false) => ffns.push(FeedForwardKind::Dense(dense)),
                (false, true) => ffns.push(FeedForwardKind::Routed(routed)),
                (true, true) => {
                    return Err(FamilyError::invalid(format!(
                        "{FAMILY_ID}: block {block} declares both dense ({dense}) and routed ({routed}) feed-forward widths"
                    )));
                }
            }
        }

        let has_routed = ffns.iter().any(|f| matches!(f, FeedForwardKind::Routed(_)));
        let moe = if has_routed || m.value("expert_count").is_some() {
            m.invariant_count("expert_gating_func", SIGMOID, "2 (sigmoid)")?;
            m.invariant_count("expert_group_count", 1, "1 (no expert groups)")?;
            m.invariant_count("expert_group_used_count", 1, "1 (no expert groups)")?;
            let experts = m.integer("expert_count")?;
            let selected = m.integer("expert_used_count")?;
            let shared_count = m.default_count("expert_shared_count", 1)?;
            let shared_width_override = m.optional_integer("expert_shared_feed_forward_length")?;
            let latent_width = match m.optional_integer("moe_latent_size")? {
                Some(width) => {
                    m.invariant_count("expert_latent_length", width, "equal to moe_latent_size")?;
                    width
                }
                None => m.integer("expert_latent_length")?,
            };
            let normalize = m.flag("expert_weights_norm")?;
            let scale = m.positive_number("expert_weights_scale")?;
            let bias_space = match m.optional_string("router_bias_space")? {
                Some("score") => RouterBiasSpace::Score,
                Some("logit") => RouterBiasSpace::Logit,
                Some(other) => {
                    let key = m.key("router_bias_space");
                    return Err(FamilyError::metadata(
                        &key,
                        format!("{key}: unsupported router bias space {other:?} (expected \"score\" or \"logit\")"),
                    ));
                }
                None => match m.optional_flag("expert_bias_in_logits")? {
                    Some(false) => RouterBiasSpace::Score,
                    Some(true) => RouterBiasSpace::Logit,
                    None => {
                        let key = m.key(match dialect {
                            Dialect::Nemochonk => "router_bias_space",
                            Dialect::Mistral5 => "expert_bias_in_logits",
                        });
                        return Err(FamilyError::metadata(&key, format!("missing {key}")));
                    }
                },
            };
            Some(MoeGeometry {
                experts,
                selected,
                shared_count,
                shared_width_override,
                latent_width,
                normalization: if normalize {
                    RouteNormalization::Sum
                } else {
                    RouteNormalization::None
                },
                scale,
                bias_space,
            })
        } else {
            None
        };

        Ok(Self {
            dialect,
            hidden,
            heads,
            head_dim,
            epsilon,
            indexer_epsilon,
            indexer_heads,
            indexer_width,
            indexer_top_k,
            streams,
            max_forget,
            relu_cap,
            gdp: GdpGeometry {
                conv_kernel,
                key_heads,
                value_heads,
                key_width,
                value_width,
                householder_steps,
                decay_min,
            },
            moe,
            mixers,
            ffns,
        })
    }

    pub(crate) fn rms(&self, weight: WeightDescriptor) -> RmsNorm {
        RmsNorm {
            weight,
            epsilon: self.epsilon,
        }
    }

    /// Static hyper-connection sublayer (trunk blocks).
    pub(crate) fn sited(
        &self,
        layer: &mut Layer,
        site: &str,
        norm: &str,
        op: Operator,
    ) -> Result<Sublayer, FamilyError> {
        let s = self.streams;
        let hc_read = format!("hc_{site}_read.weight");
        let static_site = if layer.contains(&hc_read) {
            StaticSite {
                read: layer.weight(&hc_read, &[s])?,
                write: layer.weight(&format!("hc_{site}_write.weight"), &[s])?,
                mix: layer.weight(&format!("hc_{site}_mix.weight"), &[s, s])?,
            }
        } else {
            let max_forget = self.max_forget.ok_or_else(|| {
                FamilyError::metadata(
                    format!("{}.wide_residual.max_forget", self.dialect.architecture()),
                    "wide_res_retention requires wide_residual.max_forget metadata",
                )
            })?;
            StaticSite {
                read: layer.transformed(
                    &format!("{site}_wide_res_read.weight"),
                    &[s],
                    vec![ImportTransform::SigmoidScale { scale: 1.0 }],
                )?,
                write: layer.transformed(
                    &format!("{site}_wide_res_write.weight"),
                    &[s],
                    vec![ImportTransform::SigmoidScale { scale: 2.0 }],
                )?,
                mix: layer.transformed(
                    &format!("{site}_wide_res_retention.weight"),
                    &[s],
                    vec![ImportTransform::DiagonalRetention { max_forget }],
                )?,
            }
        };
        Ok(Sublayer {
            input: InputNorm::HyperConnectionMix(HyperConnectionInput {
                site: HyperConnectionWeights::Static(static_site),
                norm: Some(self.rms(layer.weight(&format!("{norm}.weight"), &[self.hidden])?)),
            }),
            op,
            post_conv: None,
            output: OutputForm::Scatter,
        })
    }

    /// Plain single-stream residual sublayer (MTP blocks).
    pub(crate) fn plain(
        &self,
        layer: &mut Layer,
        norm: &str,
        op: Operator,
    ) -> Result<Sublayer, FamilyError> {
        Ok(Sublayer {
            input: InputNorm::Rms(self.rms(layer.weight(&format!("{norm}.weight"), &[self.hidden])?)),
            op,
            post_conv: None,
            output: OutputForm::Residual,
        })
    }

    pub(crate) fn mixer(&self, layer: &mut Layer, kind: Mixer) -> Result<Operator, FamilyError> {
        match kind {
            Mixer::DeltaProduct => Ok(Operator::GatedDelta(Box::new(self.delta_product(layer)?))),
            Mixer::SparseMqa => Ok(Operator::Attention(Box::new(self.sparse_mqa(layer)?))),
        }
    }

    /// Gated DeltaProduct (`M` block): `P = 3` sequential Householder updates,
    /// rectangular `[DV, DK]` state, `GateBeforeNorm`, separate `attn_q`,
    /// `attn_k`, `attn_v` joined via `AppendRows`.
    fn delta_product(&self, layer: &mut Layer) -> Result<GatedDelta, FamilyError> {
        let g = &self.gdp;
        let hidden = self.hidden;
        let q_rows = product(&[g.key_heads, g.key_width])?;
        let k_rows = product(&[g.householder_steps, g.key_heads, g.key_width])?;
        let inner = product(&[g.value_heads, g.value_width])?;
        let v_rows = product(&[g.householder_steps, inner])?;
        let channels = q_rows
            .checked_add(k_rows)
            .and_then(|n| n.checked_add(v_rows))
            .ok_or_else(|| FamilyError::invalid("nemochonk gated delta channels overflow"))?;
        let beta_rows = product(&[g.householder_steps, g.value_heads])?;

        let mut query_key_value = layer.parts(
            ("attn_q.weight", &[q_rows, hidden]),
            &[
                ("attn_k.weight", &[k_rows, hidden]),
                ("attn_v.weight", &[v_rows, hidden]),
            ],
            false,
        )?;
        let mut convolution = layer.conv1d("ssm_conv1d.weight", channels, g.conv_kernel)?;
        let mut beta = layer.weight("ssm_beta.weight", &[beta_rows, hidden])?;
        if self.dialect == Dialect::Mistral5 && g.householder_steps > 1 {
            let qkv_order = gdp_qkv_permute_order(g)?;
            query_key_value
                .transforms
                .push(ImportTransform::PermuteRows {
                    order: qkv_order.clone(),
                });
            convolution
                .transforms
                .push(ImportTransform::PermuteRows { order: qkv_order });
            beta.transforms.push(ImportTransform::PermuteRows {
                order: gdp_beta_permute_order(g.value_heads, g.householder_steps)?,
            });
        }
        let alpha = layer.weight("ssm_alpha.weight", &[g.value_heads, hidden])?;
        let time_bias = layer.weight("ssm_dt.bias", &[g.value_heads])?;
        let decay_name = if layer.contains("ssm_a.weight") {
            "ssm_a.weight"
        } else {
            "ssm_a"
        };
        let decay = layer.weight(decay_name, &[g.value_heads])?;
        let gate = layer.weight("attn_gate.weight", &[inner, hidden])?;
        let norm = self.rms(layer.weight("ssm_norm.weight", &[inner])?);
        let output_name = if layer.contains("attn_output.weight") {
            "attn_output.weight"
        } else {
            "ssm_out.weight"
        };
        let output = layer.weight(output_name, &[hidden, inner])?;

        Ok(GatedDelta {
            convolution_width: g.conv_kernel,
            key_heads: g.key_heads,
            value_heads: g.value_heads,
            width: g.key_width,
            value_width: Some(g.value_width),
            householder_steps: g.householder_steps,
            head_mapping: RecurrentHeadMapping::Grouped,
            query_key_value,
            convolution,
            beta,
            decay: RecurrentDecay::PerHead {
                alpha,
                time_bias,
                decay,
                decay_min: g.decay_min,
            },
            key_norm_epsilon: GDP_KEY_NORM_EPSILON,
            norm,
            gate_norm_order: GateNormOrder::GateBeforeNorm,
            output_gate: RecurrentGate {
                projection: GateProjection::Full(gate),
                function: GateFunction::Silu,
            },
            output,
        })
    }

    /// Sparse MQA (`*` block): `kv_heads = 1`, `Rotary::None`, own Lightning
    /// Indexer over token history.
    pub(crate) fn sparse_mqa(&self, layer: &mut Layer) -> Result<Attention, FamilyError> {
        let hidden = self.hidden;
        let q_rows = product(&[self.heads, self.head_dim])?;
        let kv_rows = self.head_dim;

        let q = layer.weight("attn_q.weight", &[q_rows, hidden])?;
        let k = layer.weight("attn_k.weight", &[kv_rows, hidden])?;
        let v = layer.weight("attn_v.weight", &[kv_rows, hidden])?;
        let o = layer.weight("attn_output.weight", &[hidden, q_rows])?;
        let indexer = self.indexer(layer)?;

        Ok(Attention {
            heads: self.heads,
            kv_heads: 1,
            width: self.head_dim,
            query: QueryProjection::Full(q),
            query_keys: QueryKeys::Direct,
            gate: AttentionGate::None,
            query_norm: HeadNorm::None,
            history: vec![HistorySource {
                rows: HistoryRows::Own(RowProducer::Projected(ProjectedRows {
                    key: k,
                    value: ValueSource::Projected(v),
                    key_conv: None,
                    value_conv: None,
                    key_norm: HeadNorm::None,
                    value_norm: ValueNorm::None,
                    domain: TokenDomain::Token,
                    rounding: RowRounding::None,
                })),
                reads: HistoryReads::Selected(Selection::Own(Box::new(indexer))),
            }],
            rotary: Rotary::None,
            relative_bias: None,
            log_scale: None,
            scale: (self.head_dim as f64).powf(-0.5),
            media_rows: MediaRowAttention::Causal,
            sinks: AttentionSinks::None,
            output: OutputProjection::Full(o),
        })
    }

    fn indexer(&self, layer: &mut Layer) -> Result<Indexer, FamilyError> {
        let hidden = self.hidden;
        let heads = self.indexer_heads;
        let width = self.indexer_width;
        let q_rows = product(&[heads, width])?;

        Ok(Indexer {
            heads,
            width,
            query: IndexerQuery {
                input: IndexerInput::Hidden,
                pre_norm: Some(CenteredNorm {
                    weight: layer.weight("indexer.q_norm.weight", &[hidden])?,
                    bias: layer.weight("indexer.q_norm.bias", &[hidden])?,
                    epsilon: self.indexer_epsilon,
                }),
                projection: layer.weight("indexer.attn_q_b.weight", &[q_rows, hidden])?,
                norm: HeadNorm::None,
                rounding: RowRounding::None,
            },
            keys: IndexerKeys::Pooled(PooledRows {
                rate: 1,
                projection: layer.weight("indexer.attn_k.weight", &[width, hidden])?,
                pool: Pool::Identity,
                norm: PoolNorm::Token {
                    norm: LayerNorm {
                        weight: layer.weight("indexer.k_norm.weight", &[width])?,
                        epsilon: self.indexer_epsilon,
                    },
                    bias: layer.weight("indexer.k_norm.bias", &[width])?,
                },
                rounding: RowRounding::None,
            }),
            head_weights: HeadWeights::Projected(layer.weight("indexer.proj.weight", &[heads, hidden])?),
            scale: ((width * heads) as f64).powf(-0.5),
            top: self.indexer_top_k,
            candidates: Candidates::All,
        })
    }

    pub(crate) fn dense_ffn(
        &self,
        layer: &mut Layer,
        intermediate: u64,
    ) -> Result<DenseFfn, FamilyError> {
        Ok(DenseFfn {
            intermediate,
            up: FeedForwardUp::Plain {
                activation: ActivationFunction::ReluSquared,
                limit: Some(self.relu_cap),
                up: layer.weight("ffn_up.weight", &[intermediate, self.hidden])?,
            },
            down: layer.weight("ffn_down.weight", &[self.hidden, intermediate])?,
        })
    }

    /// Routed Latent MoE (`E` block). `has_streams` is true on trunk blocks
    /// (static hyper-connections) and false on single-residual MTP blocks.
    pub(crate) fn routed_ffn(
        &self,
        layer: &mut Layer,
        intermediate: u64,
        has_streams: bool,
    ) -> Result<RoutedFfn, FamilyError> {
        let moe = self.moe.as_ref().ok_or_else(|| {
            FamilyError::invalid("routed feed-forward block without expert metadata")
        })?;
        let hidden = self.hidden;
        let experts = moe.experts;
        let latent_width = moe.latent_width;

        let routed_input = if layer.contains("ffn_pre_exp_norm.weight") {
            let stream_read = if has_streams {
                Some(layer.weight("hc_moe_read.weight", &[self.streams])?)
            } else {
                None
            };
            let norm = self.rms(layer.weight("ffn_pre_exp_norm.weight", &[hidden])?);
            Some(ShortcutInput { stream_read, norm })
        } else if layer.contains("ffn_shortcut_norm.weight") {
            let stream_read = if has_streams {
                Some(layer.transformed(
                    "ffn_shortcut_wide_res_read.weight",
                    &[self.streams],
                    vec![ImportTransform::SigmoidScale { scale: 1.0 }],
                )?)
            } else {
                None
            };
            let norm = self.rms(layer.weight("ffn_shortcut_norm.weight", &[hidden])?);
            Some(ShortcutInput { stream_read, norm })
        } else {
            None
        };

        let shared = if moe.shared_count > 0 {
            let shared_width = match moe.shared_width_override {
                Some(width) => width,
                None => product(&[moe.shared_count, intermediate])?,
            };
            Some(SharedExpert {
                intermediate: shared_width,
                up: FeedForwardUp::Plain {
                    activation: ActivationFunction::ReluSquared,
                    limit: Some(self.relu_cap),
                    up: layer.weight("ffn_up_shexp.weight", &[shared_width, hidden])?,
                },
                down: layer.weight("ffn_down_shexp.weight", &[hidden, shared_width])?,
                gate: SharedExpertGate::None,
                output_norm: None,
                input_basis: None,
            })
        } else {
            None
        };

        Ok(RoutedFfn {
            experts,
            selected: moe.selected,
            intermediate,
            router: Router {
                weight: layer.weight("ffn_gate_inp.weight", &[experts, hidden])?,
                input: RouterInput::Operator,
                score: ScoreFunction::Sigmoid,
                selection: ExpertSelection::TopK {
                    bias: Some(layer.weight("exp_probs_b.bias", &[experts])?),
                    bias_space: moe.bias_space,
                },
                media_bias: None,
                normalization: moe.normalization,
                scale: moe.scale,
            },
            expert_up: FeedForwardUp::Plain {
                activation: ActivationFunction::ReluSquared,
                limit: Some(self.relu_cap),
                up: layer.weight("ffn_up_exps.weight", &[experts, intermediate, latent_width])?,
            },
            expert_down: layer.weight("ffn_down_exps.weight", &[experts, latent_width, intermediate])?,
            expert_scale: None,
            expert_output_norm: None,
            input_basis: None,
            latent: Some(LatentExperts {
                width: latent_width,
                down: layer.weight(
                    if layer.contains("ffn_latent_down.weight") {
                        "ffn_latent_down.weight"
                    } else {
                        "ffn_routed_down.weight"
                    },
                    &[latent_width, hidden],
                )?,
                norm: Some(self.rms(layer.weight("ffn_routed_norm.weight", &[latent_width])?)),
                up: layer.weight(
                    if layer.contains("ffn_latent_up.weight") {
                        "ffn_latent_up.weight"
                    } else {
                        "ffn_routed_up.weight"
                    },
                    &[hidden, latent_width],
                )?,
            }),
            shared,
            routed_input,
        })
    }
}

/// Inspect already-opened package components.
pub fn inspect_components(
    directory: &Directory,
    projector: Option<&Directory>,
    identity: PackageIdentity,
) -> Result<ModelDefinition, FamilyError> {
    let dialect = recognize_dialect(directory)?;
    let m = Metadata::new(directory, dialect.architecture());
    let blocks = m.bounded_block_count("block_count")?;
    let predicted = m.default_count("nextn_predict_layers", 0)?;
    if predicted > 1 {
        let key = m.key("nextn_predict_layers");
        return Err(FamilyError::metadata(
            &key,
            format!("{key} must be 0 or 1, found {predicted}"),
        ));
    }
    let trunk = blocks
        .checked_sub(predicted)
        .filter(|trunk| *trunk > 0)
        .ok_or_else(|| {
            let key = m.key("nextn_predict_layers");
            FamilyError::metadata(&key, format!("{key} leaves no trunk block"))
        })?;
    if predicted > 0 && directory.tensor("blk.0.attn_norm.weight").is_none() {
        return Err(FamilyError::invalid(
            "nemochonk MTP-only package must be loaded as a draft head",
        ));
    }

    let geometry = Geometry::read(&m, dialect, blocks)?;
    let hidden = geometry.hidden;
    let mut tensors = Tensors::new(&m)?;
    let vocabulary = m.vocab_size(tensors.rows("token_embd.weight")?)?;
    let embedding = tensors.bind("token_embd.weight", &[vocabulary, hidden])?;
    let output = tensors.bind("output.weight", &[vocabulary, hidden])?;
    let output_norm = geometry.rms(tensors.bind("output_norm.weight", &[hidden])?);
    let hc_head_read = if tensors.contains("hc_head_read.weight") {
        tensors.bind("hc_head_read.weight", &[geometry.streams])?
    } else {
        tensors.bind_transformed(
            "wide_res_readout.weight",
            &[geometry.streams],
            vec![ImportTransform::SigmoidScale { scale: 1.0 }],
        )?
    };

    let trunk_blocks = (0..trunk)
        .map(|block| {
            let layer = &mut Layer {
                tensors: &mut tensors,
                prefix: format!("blk.{block}."),
            };
            let mixer = geometry.mixer(layer, geometry.mixers[block as usize])?;
            let mut sublayers = vec![geometry.sited(layer, "attn", "attn_norm", mixer)?];
            match geometry.ffns[block as usize] {
                FeedForwardKind::None => {}
                FeedForwardKind::Dense(width) => {
                    let ffn = Operator::DenseFfn(Box::new(geometry.dense_ffn(layer, width)?));
                    sublayers.push(geometry.sited(layer, "ffn", "ffn_norm", ffn)?);
                }
                FeedForwardKind::Routed(width) => {
                    let ffn = Operator::RoutedFfn(Box::new(geometry.routed_ffn(layer, width, true)?));
                    sublayers.push(geometry.sited(layer, "ffn", "ffn_norm", ffn)?);
                }
            }
            Ok(Block {
                sublayers,
                transition: None,
            })
        })
        .collect::<Result<Vec<_>, FamilyError>>()?;

    let head = (predicted > 0)
        .then(|| {
            let mtp_block = trunk;
            head::build_head(
                &geometry,
                &mut tensors,
                mtp_block,
                HeadComponent::Target,
            )
        })
        .transpose()?;

    tensors.finish()?;
    let vision = projector
        .map(|projector| projector::describe_projector(projector, hidden))
        .transpose()?;

    let definition = ModelDefinition {
        family: FamilyId(FAMILY_ID.into()),
        artifact_identity: identity,
        inputs: InputSemantics { coordinate_axes: 1 },
        decoder: Decoder {
            activation_dtype: ActivationDType::BF16,
            hidden,
            vocabulary,
            context_limit: m.integer("context_length")?,
            residual: ResidualForm::HyperConnections(HyperConnections {
                streams: geometry.streams,
                mixing: HyperConnectionMixing::Static,
            }),
            entry: EntryForm {
                embedding,
                scale: EmbeddingScale::Unit,
                norm: None,
                per_layer: None,
            },
            blocks: trunk_blocks,
            exit: ExitForm {
                norm: ExitNorm::HyperConnectionHead(HyperConnectionExit {
                    site: ExitSite::Static { read: hc_head_read },
                    norm: Some(output_norm),
                }),
                output,
                softcap: None,
                unpadded_vocabulary: None,
            },
            input_basis: None,
        },
        head,
        vision,
        draft: None,
    };
    m.finish()?;
    definition
        .validate()
        .map_err(|error| FamilyError::invalid(error.to_string()))?;
    Ok(definition)
}
