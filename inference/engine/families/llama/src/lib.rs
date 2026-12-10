//! Llama-architecture recognition and numerical interpretation.
//!
//! `llama` is a catch-all GGUF architecture string shared by many unrelated
//! checkpoints, so this family is strict: it claims the architecture but
//! admits exactly one feature set (plain grouped-query attention with full
//! rotary, a dense SwiGLU feed-forward, pre-norm residuals and an untied
//! head). Rope scaling, biases, per-layer variation, q/k norms, a tied head and
//! any tensor role outside that set are refused, each by name.
//!
//! GGUF stores `attn_q`/`attn_k` rows in the adjacent-pair (NORM) rotary
//! layout; import permutes them into the engine's half-split (NEOX) pairs, so
//! the definition's rotary is a plain frequency table.

mod audio;
mod family;

pub use audio::describe_audio_projector;
pub use family::{LlamaFamily, Qwen3Family, Qwen3VlFamily};

use magnitude_artifacts::{
    gguf::{Directory, Value},
    PackageIdentity, UnsupportedReason,
};
use magnitude_family_common::{rotary, HeaderError, Metadata, Tensors};
use magnitude_family_contracts::{
    checked_product, ActivationDType, ActivationFunction, Attention, AttentionGate, AttentionSinks,
    Block, Decoder, DefinitionError, DenseFfn, EmbeddingScale, EntryForm, ExitForm, ExitNorm,
    FamilyError, FamilyId, FeedForwardUp, HeadNorm, HistoryRows, HistorySource, InputNorm,
    InputSemantics, MediaRowAttention, ModelDefinition, Operator, OutputForm, OutputProjection,
    OutputRotary, ProjectedRows, QueryKeys, QueryProjection, ResidualForm, RmsNorm, Rotary,
    RotaryDivisors, RotaryLayout, RotaryPair, RowProducer, RowRounding, Sublayer, TokenDomain,
    ValueNorm, ValueSource, WeightDescriptor,
};
use std::{error, fmt};

/// The family identity every definition this crate builds carries.
pub const FAMILY_ID: &str = "llama";

/// The dense Qwen3 decoder architecture used by Soprano's codec-token backbone.
pub const QWEN3_ARCHITECTURE: &str = "qwen3";

/// The dense Qwen3-VL decoder architecture used by Qwen3-ASR.
pub const QWEN3VL_ARCHITECTURE: &str = "qwen3vl";

/// A feature of a `llama` artifact outside the admitted set: an unknown
/// key, an admitted key given per layer, rope scaling, a tensor no admitted
/// role binds, or a head tied to the embedding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Feature {
    UnknownMetadata(String),
    PerLayerMetadata(String),
    RopeScaling(String),
    Tensor(String),
    TiedOutput,
}

impl Feature {
    fn reason(&self) -> UnsupportedReason {
        match self {
            Self::UnknownMetadata(key) | Self::PerLayerMetadata(key) => {
                UnsupportedReason::UnrecognizedMetadata { key: key.clone() }
            }
            Self::RopeScaling(kind) => UnsupportedReason::RopeScaling { kind: kind.clone() },
            Self::Tensor(name) => UnsupportedReason::UnrecognizedTensor { name: name.clone() },
            Self::TiedOutput => UnsupportedReason::TiedOutputHead,
        }
    }
}

impl fmt::Display for Feature {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownMetadata(key) => write!(formatter, "metadata {key:?}"),
            Self::PerLayerMetadata(key) => write!(formatter, "per-layer metadata {key:?}"),
            Self::RopeScaling(kind) => write!(formatter, "rope scaling {kind:?}"),
            Self::Tensor(name) => write!(formatter, "tensor {name:?}"),
            Self::TiedOutput => formatter.write_str("a head tied to the embedding"),
        }
    }
}

/// Failure to admit or interpret a `llama` artifact. `Unadmitted` names every
/// feature outside the admitted set at once.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Architecture(Option<String>),
    Unadmitted(Vec<Feature>),
    Metadata {
        key: String,
        expected: &'static str,
    },
    Geometry(String),
    /// A metadata array whose payload doesn't read or decode.
    Payload(String),
    Projector,
    MissingWeight(String),
    WeightShape {
        name: String,
        expected: Vec<u64>,
        received: Vec<u64>,
    },
    UnboundWeights(Vec<String>),
    Definition(DefinitionError),
}

impl Error {
    /// The unsupported features this error names; a header missing a key
    /// names it, one missing a weight the family needs, or whose values
    /// contradict each other, is `Unreadable`, and a projector given to this
    /// text-only family does not fit it.
    pub fn reasons(&self) -> Vec<UnsupportedReason> {
        match self {
            Self::Unadmitted(features) => features.iter().map(Feature::reason).collect(),
            Self::UnboundWeights(names) => names
                .iter()
                .map(|name| UnsupportedReason::UnrecognizedTensor { name: name.clone() })
                .collect(),
            Self::WeightShape { name, .. } => {
                vec![UnsupportedReason::UnrecognizedTensor { name: name.clone() }]
            }
            Self::Architecture(Some(architecture)) => vec![UnsupportedReason::Architecture {
                architecture: architecture.clone(),
            }],
            Self::Metadata {
                key,
                expected: PRESENT,
            } => vec![UnsupportedReason::MissingMetadata { key: key.clone() }],
            Self::Metadata { key, .. } => {
                vec![UnsupportedReason::UnrecognizedMetadata { key: key.clone() }]
            }
            Self::Projector => vec![UnsupportedReason::TargetMismatch {
                detail: self.to_string(),
            }],
            Self::Architecture(None)
            | Self::Geometry(_)
            | Self::Payload(_)
            | Self::MissingWeight(_)
            | Self::Definition(_) => vec![UnsupportedReason::Unreadable],
        }
    }
}

/// What a [`Error::Metadata`] for a missing key expects.
const PRESENT: &str = "present";

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Architecture(Some(architecture)) => {
                write!(
                    formatter,
                    "GGUF architecture {architecture:?} is not \"llama\""
                )
            }
            Self::Architecture(None) => formatter.write_str("missing GGUF architecture"),
            Self::Unadmitted(features) => {
                formatter.write_str("llama features outside the admitted set: ")?;
                for (index, feature) in features.iter().enumerate() {
                    if index > 0 {
                        formatter.write_str(", ")?;
                    }
                    feature.fmt(formatter)?;
                }
                Ok(())
            }
            Self::Metadata { key, expected } => {
                write!(formatter, "llama metadata {key:?} must be {expected}")
            }
            Self::Geometry(message) => write!(formatter, "llama geometry: {message}"),
            Self::Payload(message) => formatter.write_str(message),
            Self::Projector => formatter.write_str("llama has no vision projector"),
            Self::MissingWeight(name) => write!(formatter, "missing llama weight {name:?}"),
            Self::WeightShape {
                name,
                expected,
                received,
            } => write!(
                formatter,
                "llama weight {name:?}: expected {expected:?}, received {received:?}"
            ),
            Self::UnboundWeights(names) => {
                write!(
                    formatter,
                    "llama artifact contains unbound weight roles {names:?}"
                )
            }
            Self::Definition(error) => write!(formatter, "llama definition: {error}"),
        }
    }
}

impl error::Error for Error {}

impl From<Error> for FamilyError {
    fn from(error: Error) -> Self {
        FamilyError::unsupported(error.reasons(), error.to_string())
    }
}

impl From<HeaderError> for Error {
    fn from(error: HeaderError) -> Self {
        match error {
            HeaderError::UnknownMetadata(keys) => {
                Self::Unadmitted(keys.into_iter().map(Feature::UnknownMetadata).collect())
            }
            HeaderError::MissingMetadata(key) => Self::Metadata {
                key,
                expected: PRESENT,
            },
            HeaderError::MetadataType { key, expected } => Self::Metadata { key, expected },
            HeaderError::MissingWeight(name) => Self::MissingWeight(name),
            HeaderError::WeightShape {
                name,
                expected,
                received,
            } => Self::WeightShape {
                name,
                expected,
                received,
            },
            HeaderError::UnboundWeights(names) => Self::UnboundWeights(names),
            HeaderError::Definition(error) => Self::Definition(error),
            HeaderError::RopeScaling(kind) => Self::Unadmitted(vec![Feature::RopeScaling(kind)]),
            error @ (HeaderError::NotMatrix { .. }
            | HeaderError::CompanionScale { .. }
            | HeaderError::OperandRecipe { .. }
            | HeaderError::Rotary { .. }
            | HeaderError::Yarn) => Self::Geometry(error.to_string()),
            error @ HeaderError::Payload { .. } => Self::Payload(error.to_string()),
        }
    }
}

fn product(dimensions: &[u64]) -> Result<u64, Error> {
    checked_product(dimensions).map_err(Error::Definition)
}

/// Build the numerical definition of a recognized `llama` package from its
/// headers.
pub fn inspect_components(
    directory: &Directory,
    projector: Option<&Directory>,
    identity: PackageIdentity,
) -> Result<ModelDefinition, Error> {
    inspect_architecture(directory, projector, identity, FAMILY_ID)
}

/// Build the numerical definition of the dense `qwen3` decoder used by
/// Soprano's codec-token backbone.
pub fn inspect_qwen3_components(
    directory: &Directory,
    projector: Option<&Directory>,
    identity: PackageIdentity,
) -> Result<ModelDefinition, Error> {
    inspect_architecture(directory, projector, identity, QWEN3_ARCHITECTURE)
}

/// Build the numerical definition of the dense `qwen3vl` decoder used by
/// Qwen3-ASR. The audio projector is admitted but not interpreted yet.
pub fn inspect_qwen3vl_components(
    directory: &Directory,
    projector: Option<&Directory>,
    identity: PackageIdentity,
) -> Result<ModelDefinition, Error> {
    inspect_architecture(directory, projector, identity, QWEN3VL_ARCHITECTURE)
}

/// Llama 3.2 1B/3B rope scaling. These GGUFs store the resulting divisors
/// in `rope_freqs.weight` but omit the scaling parameters from metadata.
/// The values are the standard Llama 3.2 configuration: factor 32, low/high
/// frequency factors 1/4, original context 8192.
fn llama32_scaled_rotary(
    width: u64,
    base: f64,
    context_limit: u64,
    hidden: u64,
    divisors: WeightDescriptor,
) -> Option<Rotary> {
    if context_limit != 131_072
        || ![2_048, 3_072].contains(&hidden)
        || (base - 500_000.0).abs() > 1e-6
    {
        return None;
    }
    let pairs = width / 2;
    const FACTOR: f64 = 32.0;
    const LOW: f64 = 1.0;
    const HIGH: f64 = 4.0;
    const ORIGINAL_CONTEXT: f64 = 8_192.0;
    let mut bases = Vec::with_capacity(pairs as usize);
    let mut frequencies = Vec::with_capacity(pairs as usize);
    let base32 = base as f32;
    for pair in 0..pairs {
        // GGUF conversion performs this calculation in f32, and the stored
        // divisors carry those rounding edges. Reproduce them bit for bit so
        // the importer can validate the tensor rather than approximate it.
        let exponent = 2.0 * pair as f32 / width as f32;
        let unscaled32 = 1.0f32 / base32.powf(exponent);
        let wavelength = 2.0f32 * std::f32::consts::PI / unscaled32;
        let original = ORIGINAL_CONTEXT as f32;
        let low = LOW as f32;
        let high = HIGH as f32;
        let divisor32 = if wavelength < original / high {
            1.0
        } else if wavelength > original / low {
            FACTOR as f32
        } else {
            let smooth = (original / wavelength - low) / (high - low);
            1.0f32 / ((1.0f32 - smooth) / FACTOR as f32 + smooth)
        };
        let unscaled = f64::from(unscaled32);
        bases.push(unscaled);
        frequencies.push(RotaryPair {
            frequency: unscaled / f64::from(divisor32),
            amplitude: 1.0,
        });
    }
    Some(Rotary::Table {
        pairs: frequencies,
        layout: RotaryLayout::HALF_SPLIT_LEADING,
        divisors: Some(RotaryDivisors {
            weight: divisors,
            bases,
        }),
        output: OutputRotary::None,
    })
}

fn inspect_architecture(
    directory: &Directory,
    projector: Option<&Directory>,
    identity: PackageIdentity,
    architecture_id: &'static str,
) -> Result<ModelDefinition, Error> {
    match directory
        .value("general.architecture")
        .and_then(Value::string)
    {
        Some(architecture) if architecture == architecture_id => {}
        architecture => return Err(Error::Architecture(architecture.map(str::to_owned))),
    }
    let qwen3vl = architecture_id == QWEN3VL_ARCHITECTURE;
    let qwen3 = architecture_id == QWEN3_ARCHITECTURE;
    if projector.is_some() && !(qwen3vl || qwen3) {
        return Err(Error::Projector);
    }
    let m = Metadata::new(directory, architecture_id);
    m.reject_rope_scaling()?;
    let block_count = m.bounded_block_count("block_count")?;
    let context_limit = m.integer("context_length")?;
    let hidden = m.integer("embedding_length")?;
    let intermediate = m.integer("feed_forward_length")?;
    let heads = m.integer("attention.head_count")?;
    let kv_heads = m.optional_integer("attention.head_count_kv")?.unwrap_or(heads);
    // As llama.cpp reads them, absent head widths are the embedding width per head and an absent
    // rotary dimension is the whole head.
    if !hidden.is_multiple_of(heads) {
        return Err(Error::Geometry(
            "embedding width is not a whole number of heads".into(),
        ));
    }
    let width = m
        .optional_integer("attention.key_length")?
        .unwrap_or(hidden / heads);
    let epsilon = m.positive_number("attention.layer_norm_rms_epsilon")?;
    let base = m.positive_number("rope.freq_base")?;
    if m.optional_integer("attention.value_length")?.unwrap_or(width) != width {
        return Err(Error::Geometry(
            "value head width differs from key head width".into(),
        ));
    }
    if m.optional_integer("rope.dimension_count")?.unwrap_or(width) != width
        || !width.is_multiple_of(2)
    {
        return Err(Error::Geometry(
            "rotary must cover the whole even head width".into(),
        ));
    }
    let query_rows = product(&[heads, width])?;
    let key_rows = product(&[kv_heads, width])?;
    let rms = |weight: WeightDescriptor| RmsNorm { weight, epsilon };
    let mut tensors = Tensors::new(&m)?;
    let rope_freqs = if tensors.contains("rope_freqs.weight") {
        Some(tensors.bind("rope_freqs.weight", &[width / 2])?)
    } else {
        None
    };
    // Pair `p` rotates dimensions `(p, p + W/2)` at `base^(-2p/W)`.
    let rotary = if qwen3vl {
        let sections = <[u64; 4]>::try_from(m.counts("rope.dimension_sections")?).map_err(|_| {
            Error::Geometry("qwen3vl rotary sections must contain four integers".into())
        })?;
        if sections[3] != 0 {
            return Err(Error::Geometry(
                "qwen3vl rotary fourth section must be zero".into(),
            ));
        }
        m.ignore("n_deepstack_layers");
        Rotary::Interleaved {
            width,
            base,
            sections: sections.into(),
            axis_pattern: vec![0, 1, 2],
        }
    } else if let Some(weight) = rope_freqs {
        llama32_scaled_rotary(width, base, context_limit, hidden, weight)
            .unwrap_or(rotary::table(width, width, base)?)
    } else {
        rotary::table(width, width, base)?
    };
    // GGUF stores llama query and key rows in adjacent pairs; qwen3vl rows
    // already use the interleaved section layout the kernels consume.
    let half_split = rotary::half_split_rows(width, width);

    let vocabulary = m.vocab_size(tensors.rows("token_embd.weight")?)?;
    let embedding = tensors.bind("token_embd.weight", &[vocabulary, hidden])?;
    let output_norm = tensors.bind("output_norm.weight", &[hidden])?;
    let output = if tensors.contains("output.weight") {
        tensors.bind("output.weight", &[vocabulary, hidden])?
    } else {
        // Llama 3.2 1B/3B tie the output projection to the embedding in
        // GGUF. The experimental engine probe admits that form by reusing
        // the embedding descriptor rather than rejecting the artifact.
        embedding.clone()
    };
    let blocks = (0..block_count)
        .map(|index| {
            let role = |role: &str| format!("blk.{index}.{role}");
            let (query, key) = if qwen3vl || qwen3 {
                (
                    tensors.bind(&role("attn_q.weight"), &[query_rows, hidden])?,
                    tensors.bind(&role("attn_k.weight"), &[key_rows, hidden])?,
                )
            } else {
                (
                    tensors.bind_transformed(
                        &role("attn_q.weight"),
                        &[query_rows, hidden],
                        vec![half_split.clone()],
                    )?,
                    tensors.bind_transformed(
                        &role("attn_k.weight"),
                        &[key_rows, hidden],
                        vec![half_split.clone()],
                    )?,
                )
            };
            let mut weight = |name: &str, shape: &[u64]| tensors.bind(&role(name), shape);
            let attention_norm = weight("attn_norm.weight", &[hidden])?;
            let (query_norm, key_norm) = if qwen3vl || qwen3 {
                (
                    HeadNorm::Rms(rms(weight("attn_q_norm.weight", &[width])?)),
                    HeadNorm::Rms(rms(weight("attn_k_norm.weight", &[width])?)),
                )
            } else {
                (HeadNorm::None, HeadNorm::None)
            };
            let attention = Attention {
                heads,
                kv_heads,
                width,
                query: QueryProjection::Full(query),
                query_keys: QueryKeys::Direct,
                gate: AttentionGate::None,
                query_norm,
                history: vec![HistorySource::visible(HistoryRows::Own(
                    RowProducer::Projected(ProjectedRows {
                        key,
                        value: ValueSource::Projected(
                            weight("attn_v.weight", &[key_rows, hidden])?,
                        ),
                        key_conv: None,
                        value_conv: None,
                        key_norm,
                        value_norm: ValueNorm::None,
                        domain: TokenDomain::Token,
                        rounding: RowRounding::None,
                    }),
                ))],
                rotary: rotary.clone(),
                relative_bias: None,
                log_scale: None,
                scale: 1.0 / (width as f64).sqrt(),
                media_rows: MediaRowAttention::Causal,
                sinks: AttentionSinks::None,
                output: OutputProjection::Full(weight(
                    "attn_output.weight",
                    &[hidden, query_rows],
                )?),
            };
            let feed_forward = DenseFfn {
                intermediate,
                up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit: None,
                    gate: weight("ffn_gate.weight", &[intermediate, hidden])?,
                    up: weight("ffn_up.weight", &[intermediate, hidden])?,
                },
                down: weight("ffn_down.weight", &[hidden, intermediate])?,
            };
            Ok(Block {
                sublayers: vec![
                    Sublayer {
                        input: InputNorm::Rms(rms(attention_norm)),
                        op: Operator::Attention(Box::new(attention)),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                    Sublayer {
                        input: InputNorm::Rms(rms(weight("ffn_norm.weight", &[hidden])?)),
                        op: Operator::DenseFfn(Box::new(feed_forward)),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                ],
                transition: None,
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    m.finish()?;
    tensors.finish()?;
    let audio = if qwen3vl {
        projector
            .map(|projector| describe_audio_projector(projector, hidden))
            .transpose()?
    } else {
        None
    };

    let definition = ModelDefinition {
        family: FamilyId(architecture_id.into()),
        artifact_identity: identity,
        inputs: InputSemantics {
            coordinate_axes: if qwen3vl { 3 } else { 1 },
        },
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
                norm: ExitNorm::Rms(rms(output_norm)),
                output,
                softcap: None,
                unpadded_vocabulary: None,
            },
        },
        head: None,
        vision: None,
        audio,
        draft: None,
    };
    definition.validate().map_err(Error::Definition)?;
    Ok(definition)
}
