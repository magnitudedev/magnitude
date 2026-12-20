//! Amazon Ergo (`ergo`) artifact recognition and numerical interpretation.
//!
//! Each block pairs an attention sublayer (local sliding-window attention with
//! QK RMSNorm and adjacent-pair RoPE, or global full-context NoPE attention
//! with optional global attention scaling) with a squared-ReLU feed-forward
//! sublayer (dense on leading dense layers, or sigmoid-routed MoE with
//! per-expert and shared-expert output RMSNorms). Every sublayer rejoins the
//! residual stream through a per-channel spherical gated post-norm
//! (`OutputForm::GatedPostNorm`).
//!
//! Local attention's adjacent-pair RoPE weights (`attn_q`, `attn_k`,
//! `attn_q_norm`, `attn_k_norm`) are permuted to half-split pairs at import
//! via [`rotary::half_split_rows`] so every backend executes on the base
//! `RotaryLayout::HALF_SPLIT_LEADING` path.

mod family;

pub use family::ErgoFamily;

use magnitude_artifacts::{
    PackageIdentity,
    gguf::{Directory, Value},
};
use magnitude_family_common::{Metadata, Tensors, binders, rotary};
use magnitude_family_contracts::{
    ActivationDType, ActivationFunction, Attention, AttentionGate, AttentionSinks, Block, Decoder,
    DenseFfn, EmbeddingScale, EntryForm, ExitForm, ExitNorm, ExpertSelection, FamilyError,
    FamilyId, FeedForwardUp, HeadNorm, HistoryRows, HistorySource, ImportTransform, InputNorm,
    InputSemantics, MediaRowAttention, ModelDefinition, Operator, OutputForm, OutputProjection,
    ProjectedRows, QueryKeys, QueryProjection, ResidualForm, RmsNorm, Rotary, RouteNormalization,
    RoutedFfn, RoutedInputBasis, Router, RouterBiasSpace, RouterInput, RowProducer, RowRounding, ScoreFunction,
    SharedExpert, SharedExpertGate, Sublayer, TokenDomain, ValueNorm, ValueSource,
    WeightDescriptor, checked_product,
};
use std::collections::HashSet;

/// The GGUF architecture and family identity.
pub const ARCHITECTURE: &str = "ergo";

/// Recognize an `ergo` artifact from `general.architecture`.
pub fn recognize(directory: &Directory) -> Result<(), FamilyError> {
    match directory
        .value("general.architecture")
        .and_then(Value::string)
    {
        Some(ARCHITECTURE) => Ok(()),
        architecture => Err(FamilyError::invalid(format!(
            "unsupported Ergo GGUF architecture {architecture:?}"
        ))),
    }
}

fn product(dimensions: &[u64]) -> Result<u64, FamilyError> {
    checked_product(dimensions).map_err(|error| FamilyError::invalid(error.to_string()))
}

const INPUT_BASIS_PREFIX: &str = "magnitude.input_basis.";
const INPUT_BASIS_VERSION_KEY: &str = "magnitude.input_basis.version";
const INPUT_BASIS_KIND_KEY: &str = "magnitude.input_basis.kind";
const INPUT_BASIS_SEED_KEY: &str = "magnitude.input_basis.seed";
const INPUT_BASIS_VERSION_V1: u64 = 1;
const INPUT_BASIS_KIND_RHT256: &str = "rht256";
const RHT256_BLOCK_SIZE: u64 = 256;

/// Parse and strictly validate optional `magnitude.input_basis.*` metadata.
///
/// Returns `Ok(Some(seed))` for a valid v1 `rht256` declaration, `Ok(None)`
/// when no `magnitude.input_basis.*` keys exist, and `Err` on any partial,
/// duplicate, unknown, or unsupported declaration.
fn parse_input_basis_seed(directory: &Directory) -> Result<Option<u64>, FamilyError> {
    let mut version: Option<&Value> = None;
    let mut kind: Option<&Value> = None;
    let mut seed: Option<&Value> = None;

    for entry in &directory.metadata {
        if !entry.name.starts_with(INPUT_BASIS_PREFIX) {
            continue;
        }
        match entry.name.as_str() {
            INPUT_BASIS_VERSION_KEY => {
                if version.replace(&entry.value).is_some() {
                    return Err(FamilyError::metadata(
                        INPUT_BASIS_VERSION_KEY,
                        "duplicate metadata key",
                    ));
                }
            }
            INPUT_BASIS_KIND_KEY => {
                if kind.replace(&entry.value).is_some() {
                    return Err(FamilyError::metadata(
                        INPUT_BASIS_KIND_KEY,
                        "duplicate metadata key",
                    ));
                }
            }
            INPUT_BASIS_SEED_KEY => {
                if seed.replace(&entry.value).is_some() {
                    return Err(FamilyError::metadata(
                        INPUT_BASIS_SEED_KEY,
                        "duplicate metadata key",
                    ));
                }
            }
            unknown => {
                return Err(FamilyError::metadata(
                    unknown,
                    format!("unsupported input_basis metadata key {unknown}"),
                ));
            }
        }
    }

    if version.is_none() && kind.is_none() && seed.is_none() {
        return Ok(None);
    }

    let version_val = version
        .ok_or_else(|| {
            FamilyError::missing_metadata(
                INPUT_BASIS_VERSION_KEY,
                "missing magnitude.input_basis.version",
            )
        })?
        .unsigned()
        .ok_or_else(|| {
            FamilyError::metadata(
                INPUT_BASIS_VERSION_KEY,
                "magnitude.input_basis.version must be an unsigned integer",
            )
        })?;
    if version_val != INPUT_BASIS_VERSION_V1 {
        return Err(FamilyError::metadata(
            INPUT_BASIS_VERSION_KEY,
            format!("unsupported magnitude.input_basis.version {version_val} (expected {INPUT_BASIS_VERSION_V1})"),
        ));
    }

    let kind_val = kind
        .ok_or_else(|| {
            FamilyError::missing_metadata(
                INPUT_BASIS_KIND_KEY,
                "missing magnitude.input_basis.kind",
            )
        })?
        .string()
        .ok_or_else(|| {
            FamilyError::metadata(
                INPUT_BASIS_KIND_KEY,
                "magnitude.input_basis.kind must be a string",
            )
        })?;
    if kind_val != INPUT_BASIS_KIND_RHT256 {
        return Err(FamilyError::metadata(
            INPUT_BASIS_KIND_KEY,
            format!("unsupported magnitude.input_basis.kind {kind_val:?} (expected {INPUT_BASIS_KIND_RHT256:?})"),
        ));
    }

    let seed_val = seed
        .ok_or_else(|| {
            FamilyError::missing_metadata(
                INPUT_BASIS_SEED_KEY,
                "missing magnitude.input_basis.seed",
            )
        })?
        .unsigned()
        .ok_or_else(|| {
            FamilyError::metadata(
                INPUT_BASIS_SEED_KEY,
                "magnitude.input_basis.seed must be an unsigned integer (u64)",
            )
        })?;

    Ok(Some(seed_val))
}

fn reject_duplicate_tensor_names(directory: &Directory) -> Result<(), FamilyError> {
    let mut seen = HashSet::with_capacity(directory.tensors.len());
    for tensor in &directory.tensors {
        if !seen.insert(tensor.name.as_str()) {
            return Err(FamilyError::invalid(format!(
                "duplicate tensor name {:?}",
                tensor.name
            )));
        }
    }
    Ok(())
}

struct Experts {
    counts: Vec<u64>,
    selected: u64,
    intermediate: u64,
    shared_intermediate: u64,
    scale: f64,
}

struct Geometry {
    hidden: u64,
    heads: u64,
    kv_heads: u64,
    head_dim: u64,
    query_rows: u64,
    kv_rows: u64,
    epsilon: f64,
    sliding_window: u64,
    global_scale: f64,
    local_rotary: Rotary,
    half_split: ImportTransform,
    dense_ffn: Option<u64>,
    experts: Option<Experts>,
    rht256_seed: Option<u64>,
}

impl Geometry {
    fn rms(&self, weight: WeightDescriptor) -> RmsNorm {
        RmsNorm {
            weight,
            epsilon: self.epsilon,
        }
    }

    fn bind_vector_transformed(
        tensors: &mut Tensors<'_>,
        name: &str,
        length: u64,
        transform: ImportTransform,
    ) -> Result<WeightDescriptor, FamilyError> {
        let mut weight = tensors.bind(name, &[length])?;
        weight.transforms.push(transform);
        Ok(weight)
    }

    /// Bind a sublayer's post-norm and spherical residual scale across all
    /// Ergo GGUF conventions:
    /// - Magnitude raw (`raw_norm` + `raw_scale`): applies `MultiplyBySigmoid`
    ///   and `SphericalResidualSkip`.
    /// - llama.cpp pre-merged (`raw_norm` + `merged_scale`): already multiplied
    ///   by `sigmoid(w)` and `sqrt(1 - sigmoid(w)^2)`, bound without transforms.
    /// - ergo.cpp raw (`alt_raw_norm` + `alt_raw_scale`): applies
    ///   `MultiplyBySigmoid` and `SphericalResidualSkip`.
    fn bind_gated_post_norm(
        &self,
        tensors: &mut Tensors<'_>,
        raw_norm: &str,
        raw_scale: &str,
        merged_scale: &str,
        alt_raw_norm: &str,
        alt_raw_scale: &str,
    ) -> Result<OutputForm, FamilyError> {
        let hidden = self.hidden;
        if tensors.contains(merged_scale) {
            let norm = self.rms(tensors.bind(raw_norm, &[hidden])?);
            let residual_scale = tensors.bind(merged_scale, &[hidden])?;
            return Ok(OutputForm::GatedPostNorm {
                norm,
                residual_scale,
            });
        }
        let (norm_name, scale_name) = if !tensors.contains(raw_scale) && tensors.contains(alt_raw_scale) {
            (alt_raw_norm, alt_raw_scale)
        } else {
            (raw_norm, raw_scale)
        };
        let norm = self.rms(Self::bind_vector_transformed(
            tensors,
            norm_name,
            hidden,
            ImportTransform::MultiplyBySigmoid {
                tensor: scale_name.to_owned(),
            },
        )?);
        let residual_scale = Self::bind_vector_transformed(
            tensors,
            scale_name,
            hidden,
            ImportTransform::SphericalResidualSkip,
        )?;
        Ok(OutputForm::GatedPostNorm {
            norm,
            residual_scale,
        })
    }

    fn bind_qkv(
        &self,
        tensors: &mut Tensors<'_>,
        prefix: &str,
        layer: u64,
        is_swa: bool,
    ) -> Result<(WeightDescriptor, WeightDescriptor, WeightDescriptor), FamilyError> {
        let hidden = self.hidden;
        let qkv_name = format!("{prefix}attn_qkv.weight");
        let q_name = format!("{prefix}attn_q.weight");
        let k_name = format!("{prefix}attn_k.weight");
        let v_name = format!("{prefix}attn_v.weight");
        if tensors.contains(&qkv_name) {
            if tensors.contains(&q_name) || tensors.contains(&k_name) || tensors.contains(&v_name) {
                return Err(FamilyError::invalid(format!(
                    "Ergo layer {layer}: fused attn_qkv.weight cannot coexist with split attn_q/attn_k/attn_v weights"
                )));
            }
            let total_rows = self
                .query_rows
                .checked_add(self.kv_rows)
                .and_then(|n| n.checked_add(self.kv_rows))
                .ok_or_else(|| FamilyError::invalid("Ergo fused QKV row count overflow"))?;
            let qkv = tensors.bind(&qkv_name, &[total_rows, hidden])?;
            let mut q = qkv
                .slice_rows(0, self.query_rows)
                .map_err(|error| FamilyError::invalid(error.to_string()))?;
            let mut k = qkv
                .slice_rows(self.query_rows, self.kv_rows)
                .map_err(|error| FamilyError::invalid(error.to_string()))?;
            let v = qkv
                .slice_rows(self.query_rows + self.kv_rows, self.kv_rows)
                .map_err(|error| FamilyError::invalid(error.to_string()))?;
            if is_swa {
                q.transforms.push(self.half_split.clone());
                k.transforms.push(self.half_split.clone());
            }
            Ok((q, k, v))
        } else if is_swa {
            let perm = vec![self.half_split.clone()];
            Ok((
                tensors.bind_transformed(&q_name, &[self.query_rows, hidden], perm.clone())?,
                tensors.bind_transformed(&k_name, &[self.kv_rows, hidden], perm)?,
                tensors.bind(&v_name, &[self.kv_rows, hidden])?,
            ))
        } else {
            Ok((
                tensors.bind(&q_name, &[self.query_rows, hidden])?,
                tensors.bind(&k_name, &[self.kv_rows, hidden])?,
                tensors.bind(&v_name, &[self.kv_rows, hidden])?,
            ))
        }
    }

    #[inline(never)]
    fn block(
        &self,
        tensors: &mut Tensors<'_>,
        m: &Metadata<'_>,
        layer: u64,
        is_swa: bool,
        is_moe: bool,
    ) -> Result<Block, FamilyError> {
        let p = format!("blk.{layer}.");
        let hidden = self.hidden;
        let head_dim = self.head_dim;

        let attn_norm = self.rms(tensors.bind(&format!("{p}attn_norm.weight"), &[hidden])?);
        let (q, k, v) = self.bind_qkv(tensors, &p, layer, is_swa)?;
        let (q_norm, k_norm, domain, rotary, scale) = if is_swa {
            let perm = vec![self.half_split.clone()];
            (
                tensors.bind_transformed(
                    &format!("{p}attn_q_norm.weight"),
                    &[head_dim],
                    perm.clone(),
                )?,
                tensors.bind_transformed(&format!("{p}attn_k_norm.weight"), &[head_dim], perm)?,
                TokenDomain::Window {
                    tokens: self.sliding_window,
                },
                self.local_rotary.clone(),
                1.0 / (head_dim as f64).sqrt(),
            )
        } else {
            (
                tensors.bind(&format!("{p}attn_q_norm.weight"), &[head_dim])?,
                tensors.bind(&format!("{p}attn_k_norm.weight"), &[head_dim])?,
                TokenDomain::Token,
                Rotary::None,
                (1.0 / (head_dim as f64).sqrt()) * self.global_scale,
            )
        };
        let o = tensors.bind(&format!("{p}attn_output.weight"), &[hidden, self.query_rows])?;
        let attn_output = self.bind_gated_post_norm(
            tensors,
            &format!("{p}post_attention_norm.weight"),
            &format!("{p}post_attention_res_scale.weight"),
            &format!("{p}attn_resid_scale.weight"),
            &format!("{p}post_attn_norm.weight"),
            &format!("{p}attn_residual.weight"),
        )?;

        let attention = Operator::Attention(Box::new(Attention {
            heads: self.heads,
            kv_heads: self.kv_heads,
            width: head_dim,
            query: QueryProjection::Full(q),
            query_keys: QueryKeys::Direct,
            gate: AttentionGate::None,
            query_norm: HeadNorm::Rms(self.rms(q_norm)),
            history: vec![HistorySource::visible(HistoryRows::Own(
                RowProducer::Projected(ProjectedRows {
                    key: k,
                    value: ValueSource::Projected(v),
                    key_conv: None,
                    value_conv: None,
                    key_norm: HeadNorm::Rms(self.rms(k_norm)),
                    value_norm: ValueNorm::None,
                    domain,
                    rounding: RowRounding::None,
                }),
            ))],
            rotary,
            relative_bias: None,
            log_scale: None,
            scale,
            media_rows: MediaRowAttention::Causal,
            sinks: AttentionSinks::None,
            output: OutputProjection::Full(o),
        }));

        let ffn_norm = self.rms(tensors.bind(&format!("{p}ffn_norm.weight"), &[hidden])?);
        let ffn = if is_moe {
            let e = self.experts.as_ref().ok_or_else(|| {
                let key = m.key("expert_count");
                FamilyError::missing_metadata(
                    &key,
                    format!("missing Ergo metadata {key} for routed layer {layer}"),
                )
            })?;
            let count = e.counts[layer as usize];
            let router_w = tensors.bind(&format!("{p}ffn_gate_inp.weight"), &[count, hidden])?;
            let bias_name = format!("{p}exp_probs_b.bias");
            let alt_bias_name = format!("{p}exp_probs_b.weight");
            let router_bias = if !tensors.contains(&bias_name) && tensors.contains(&alt_bias_name) {
                tensors.bind(&alt_bias_name, &[count])?
            } else {
                tensors.bind(&bias_name, &[count])?
            };
            let canon_up = format!("{p}ffn_up_exps.weight");
            let canon_down = format!("{p}ffn_down_exps.weight");
            let rot_up = format!("{p}ffn_up_exps.rht256.weight");
            let rot_down = format!("{p}ffn_down_exps.rht256.weight");
            let (exp_up, exp_down, input_basis) = match self.rht256_seed {
                Some(seed) => {
                    if tensors.contains(&canon_up) || tensors.contains(&canon_down) {
                        return Err(FamilyError::invalid(format!(
                            "Ergo layer {layer}: canonical and rht256 routed expert weights cannot coexist"
                        )));
                    }
                    let exp_up = tensors.bind(&rot_up, &[count, e.intermediate, hidden])?;
                    let exp_down = tensors.bind(&rot_down, &[count, hidden, e.intermediate])?;
                    let layer_u32 = u32::try_from(layer).map_err(|_| {
                        FamilyError::invalid(format!("Ergo layer index {layer} exceeds u32"))
                    })?;
                    (
                        exp_up,
                        exp_down,
                        Some(RoutedInputBasis::Rht256 {
                            seed,
                            layer: layer_u32,
                        }),
                    )
                }
                None => {
                    if tensors.contains(&rot_up) || tensors.contains(&rot_down) {
                        return Err(FamilyError::invalid(format!(
                            "Ergo layer {layer}: found rht256 routed expert weight without magnitude.input_basis metadata"
                        )));
                    }
                    let exp_up = tensors.bind(&canon_up, &[count, e.intermediate, hidden])?;
                    let exp_down = tensors.bind(&canon_down, &[count, hidden, e.intermediate])?;
                    (exp_up, exp_down, None)
                }
            };
            let exp_norm_name = [
                format!("{p}ffn_exp_out_norm.weight"),
                format!("{p}ffn_post_exp_norm.weight"),
                format!("{p}ffn_exp_norm.weight"),
            ]
            .into_iter()
            .find(|name| tensors.contains(name))
            .unwrap_or_else(|| format!("{p}ffn_exp_out_norm.weight"));
            let exp_out_norm = self.rms(tensors.bind(&exp_norm_name, &[count, hidden])?);
            let shexp_up = tensors.bind(
                &format!("{p}ffn_up_shexp.weight"),
                &[e.shared_intermediate, hidden],
            )?;
            let shexp_down = tensors.bind(
                &format!("{p}ffn_down_shexp.weight"),
                &[hidden, e.shared_intermediate],
            )?;
            let shexp_norm_name = [
                format!("{p}ffn_shexp_out_norm.weight"),
                format!("{p}ffn_post_shexp_norm.weight"),
                format!("{p}ffn_shexp_norm.weight"),
            ]
            .into_iter()
            .find(|name| tensors.contains(name))
            .unwrap_or_else(|| format!("{p}ffn_shexp_out_norm.weight"));
            let shexp_out_norm = self.rms(tensors.bind(&shexp_norm_name, &[hidden])?);

            Operator::RoutedFfn(Box::new(RoutedFfn {
                experts: count,
                selected: e.selected,
                intermediate: e.intermediate,
                router: Router {
                    weight: router_w,
                    input: RouterInput::Operator,
                    score: ScoreFunction::Sigmoid,
                    selection: ExpertSelection::TopK {
                        bias: Some(router_bias),
                        bias_space: RouterBiasSpace::Score,
                    },
                    media_bias: None,
                    normalization: RouteNormalization::SumPlusEpsilon(binders::ROUTE_EPSILON),
                    scale: e.scale,
                },
                expert_up: FeedForwardUp::Plain {
                    activation: ActivationFunction::ReluSquared,
                    limit: None,
                    up: exp_up,
                },
                expert_down: exp_down,
                expert_scale: None,
                expert_output_norm: Some(exp_out_norm),
                input_basis,
                latent: None,
                shared: Some(SharedExpert {
                    intermediate: e.shared_intermediate,
                    up: FeedForwardUp::Plain {
                        activation: ActivationFunction::ReluSquared,
                        limit: None,
                        up: shexp_up,
                    },
                    down: shexp_down,
                    gate: SharedExpertGate::None,
                    output_norm: Some(shexp_out_norm),
                }),
                routed_input: None,
            }))
        } else {
            let intermediate = self.dense_ffn.ok_or_else(|| {
                let key = m.key("feed_forward_length");
                FamilyError::missing_metadata(
                    &key,
                    format!("missing Ergo metadata {key} for dense layer {layer}"),
                )
            })?;
            Operator::DenseFfn(Box::new(DenseFfn {
                intermediate,
                up: FeedForwardUp::Plain {
                    activation: ActivationFunction::ReluSquared,
                    limit: None,
                    up: tensors.bind(&format!("{p}ffn_up.weight"), &[intermediate, hidden])?,
                },
                down: tensors.bind(&format!("{p}ffn_down.weight"), &[hidden, intermediate])?,
            }))
        };
        let ffn_output = self.bind_gated_post_norm(
            tensors,
            &format!("{p}post_ffw_norm.weight"),
            &format!("{p}post_ffw_res_scale.weight"),
            &format!("{p}ffn_resid_scale.weight"),
            &format!("{p}post_ffn_norm.weight"),
            &format!("{p}ffn_residual.weight"),
        )?;

        Ok(Block {
            sublayers: vec![
                Sublayer {
                    input: InputNorm::Rms(attn_norm),
                    op: attention,
                    post_conv: None,
                    output: attn_output,
                },
                Sublayer {
                    input: InputNorm::Rms(ffn_norm),
                    op: ffn,
                    post_conv: None,
                    output: ffn_output,
                },
            ],
            transition: None,
        })
    }
}

/// Inspect already-opened package components.
pub fn inspect_components(
    directory: &Directory,
    projector: Option<&Directory>,
    identity: PackageIdentity,
) -> Result<ModelDefinition, FamilyError> {
    recognize(directory)?;
    if projector.is_some() {
        return Err(FamilyError::mismatch("Ergo has no vision projector"));
    }
    reject_duplicate_tensor_names(directory)?;
    let rht256_seed = parse_input_basis_seed(directory)?;

    let m = Metadata::new(directory, ARCHITECTURE);
    let block_count = m.bounded_block_count("block_count")?;
    let context_limit = m.integer("context_length")?;
    let hidden = m.integer("embedding_length")?;
    let dense_ffn = m.optional_integer("feed_forward_length")?;

    let heads = m.integer("attention.head_count")?;
    let kv_heads = m.integer("attention.head_count_kv")?;
    if !heads.is_multiple_of(kv_heads) {
        return Err(FamilyError::invalid(format!(
            "Ergo: {heads} attention heads are not a multiple of {kv_heads} key/value heads"
        )));
    }
    let head_dim = m.integer("attention.key_length")?;
    m.invariant_count(
        "attention.value_length",
        head_dim,
        "equal to attention.key_length",
    )?;
    let epsilon = m.positive_number("attention.layer_norm_rms_epsilon")?;
    let sliding_window = m.integer("attention.sliding_window")?;
    let swa_pattern = m.optional_flags("attention.sliding_window_pattern", block_count)?;
    let global_period = m.optional_integer("attention.global_period")?;
    let is_swa = match (swa_pattern, global_period) {
        (Some(pattern), Some(period)) => {
            let expected: Vec<bool> = (0..block_count)
                .map(|layer| (layer + 1) % period != 0)
                .collect();
            if pattern != expected {
                let key = m.key("attention.global_period");
                return Err(FamilyError::metadata(
                    &key,
                    format!("{key} ({period}) disagrees with ergo.attention.sliding_window_pattern"),
                ));
            }
            pattern
        }
        (Some(pattern), None) => pattern,
        (None, Some(period)) => (0..block_count)
            .map(|layer| (layer + 1) % period != 0)
            .collect(),
        (None, None) => {
            let key = m.key("attention.sliding_window_pattern");
            return Err(FamilyError::missing_metadata(
                &key,
                format!("missing Ergo metadata {key} (or ergo.attention.global_period)"),
            ));
        }
    };
    let global_scale = m
        .optional_positive_number("attention.global_scale")?
        .unwrap_or(1.0);

    m.reject_rope_scaling()?;
    let rope_base = m.positive_number("rope.freq_base")?;
    let rope_dim = m.optional_integer("rope.dimension_count")?.unwrap_or(head_dim);
    let local_rotary = rotary::table(rope_dim, head_dim, rope_base)?;
    let half_split = rotary::half_split_rows(rope_dim, head_dim);

    let layer_is_moe = match m.optional_flags("layer_is_moe", block_count)? {
        Some(flags) => {
            let leading_dense = flags.iter().take_while(|&&moe| !moe).count() as u64;
            m.invariant_count(
                "leading_dense_block_count",
                leading_dense,
                "equal to the leading non-MoE prefix of layer_is_moe",
            )?;
            flags
        }
        None => {
            let leading_dense = m.count("leading_dense_block_count")?;
            if leading_dense > block_count {
                let key = m.key("leading_dense_block_count");
                return Err(FamilyError::metadata(
                    &key,
                    format!("{key} ({leading_dense}) exceeds block_count ({block_count})"),
                ));
            }
            (0..block_count).map(|layer| layer >= leading_dense).collect()
        }
    };

    m.invariant_count("expert_shared_count", 1, "1 (Ergo has one shared expert)")?;
    // Non-semantic provenance and ergo.cpp runtime preloading hints.
    m.ignore("calibration.sha256");
    m.ignore("expert_preload_order");

    let expert_counts = if m.value("expert_count").is_some() {
        Some(m.uniform_or_layer_counts("expert_count", block_count)?)
    } else {
        None
    };
    if let Some(layer_counts) = m.optional_counts("layer_expert_counts")? {
        if expert_counts.as_deref() != Some(layer_counts.as_slice()) {
            let key = m.key("layer_expert_counts");
            return Err(FamilyError::metadata(
                &key,
                format!("{key} must match ergo.expert_count"),
            ));
        }
    }
    let experts = match expert_counts.filter(|counts| counts.iter().any(|&c| c > 0)) {
        None => None,
        Some(counts) => {
            let selected = m.integer("expert_used_count")?;
            for (layer, (&is_moe, &count)) in layer_is_moe.iter().zip(&counts).enumerate() {
                if !is_moe {
                    continue;
                }
                if count == 0 {
                    let key = m.key("expert_count");
                    return Err(FamilyError::metadata(
                        &key,
                        format!("{key}[{layer}] must be positive for routed layer {layer}"),
                    ));
                }
                if selected > count {
                    let key = m.key("expert_used_count");
                    return Err(FamilyError::metadata(
                        &key,
                        format!("{key} ({selected}) exceeds expert_count[{layer}] ({count})"),
                    ));
                }
            }
            let intermediate = m.integer("expert_feed_forward_length")?;
            let shared_intermediate = m.integer("expert_shared_feed_forward_length")?;
            let scale = m.positive_number("expert_weights_scale")?;
            m.invariant_flag(
                "expert_weights_norm",
                true,
                "true (Ergo normalizes routed expert weights)",
            )?;
            m.invariant_count("expert_gating_func", 2, "2 (sigmoid)")?;
            Some(Experts {
                counts,
                selected,
                intermediate,
                shared_intermediate,
                scale,
            })
        }
    };

    if rht256_seed.is_some() {
        let Some(ref e) = experts else {
            return Err(FamilyError::invalid(
                "Ergo: magnitude.input_basis requires MoE layers",
            ));
        };
        if !layer_is_moe.iter().any(|&moe| moe) {
            return Err(FamilyError::invalid(
                "Ergo: magnitude.input_basis requires at least one MoE layer",
            ));
        }
        if !hidden.is_multiple_of(RHT256_BLOCK_SIZE)
            || !e.intermediate.is_multiple_of(RHT256_BLOCK_SIZE)
        {
            return Err(FamilyError::invalid(format!(
                "Ergo: rht256 input basis requires embedding_length ({hidden}) and expert_feed_forward_length ({}) to be divisible by {RHT256_BLOCK_SIZE}",
                e.intermediate
            )));
        }
    }

    let geometry = Geometry {
        hidden,
        heads,
        kv_heads,
        head_dim,
        query_rows: product(&[heads, head_dim])?,
        kv_rows: product(&[kv_heads, head_dim])?,
        epsilon,
        sliding_window,
        global_scale,
        local_rotary,
        half_split,
        dense_ffn,
        experts,
        rht256_seed,
    };

    let mut tensors = Tensors::new(&m)?;
    let vocabulary = m.vocab_size(tensors.rows("token_embd.weight")?)?;
    let embedding = tensors.bind("token_embd.weight", &[vocabulary, hidden])?;
    let output_norm = geometry.rms(tensors.bind("output_norm.weight", &[hidden])?);
    let output = tensors.bind("output.weight", &[vocabulary, hidden])?;

    let mut blocks = Vec::with_capacity(block_count as usize);
    for layer in 0..block_count {
        let index = layer as usize;
        blocks.push(geometry.block(
            &mut tensors,
            &m,
            layer,
            is_swa[index],
            layer_is_moe[index],
        )?);
    }

    m.finish()?;
    tensors.finish()?;

    let definition = ModelDefinition {
        family: FamilyId(ARCHITECTURE.into()),
        artifact_identity: identity,
        inputs: InputSemantics { coordinate_axes: 1 },
        decoder: Decoder {
            activation_dtype: ActivationDType::BF16,
            hidden,
            vocabulary,
            context_limit,
            residual: ResidualForm::Single,
            entry: EntryForm {
                embedding,
                scale: EmbeddingScale::Unit,
                norm: None,
                per_layer: None,
            },
            blocks,
            exit: ExitForm {
                norm: ExitNorm::Rms(output_norm),
                output,
                softcap: None,
                unpadded_vocabulary: None,
            },
        },
        head: None,
        vision: None,
        draft: None,
    };
    definition
        .validate()
        .map_err(|error| FamilyError::invalid(error.to_string()))?;
    Ok(definition)
}
