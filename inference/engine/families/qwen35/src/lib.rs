//! Qwen 3.5 artifact recognition and family-specific numerical interpretation.
//!
//! This adapter contains only facts that can vary across model families. It
//! recognizes Qwen 3.5 GGUF metadata and binds stored tensor names to the
//! family-neutral numerical contracts consumed by the engine, through the
//! builders the Qwen families share.

mod family;
pub mod minicpm;

pub use family::Qwen35Family;

use magnitude_artifacts::{
    Package, PackageIdentity,
    gguf::{Directory, Value},
};
use magnitude_family_common::{Metadata, Tensors};
use magnitude_family_contracts::{
    ActivationDType, Block, Decoder, EmbeddingScale, EntryForm, ExitForm, ExitNorm, FamilyId,
    GateFunction, Head, HeadBlock, HeadChain, HeadComponent, HeadHistory, HeadInput, HeadReadout,
    InputNorm, InputSemantics, ModelDefinition, Operator, OutputForm, ResidualForm, Sublayer,
    VocabularyProjection, WeightDescriptor,
};
use magnitude_family_qwen::{
    Geometry, MixerKind, mixer_kinds, prediction_blocks, product, stores_prediction_blocks,
};

pub use magnitude_family_qwen::Error;

/// Qwen 3.5 architecture recognized from literal artifact metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    Dense,
    Routed,
}

impl Architecture {
    pub const fn family_id(self) -> &'static str {
        match self {
            Self::Dense => "qwen35",
            Self::Routed => "qwen35moe",
        }
    }

    const fn is_routed(self) -> bool {
        matches!(self, Self::Routed)
    }
}

/// The family ids of every Qwen 3.5 architecture.
pub const FAMILY_IDS: &[&str] = &["qwen35", "qwen35moe"];

fn invalid(message: impl Into<String>) -> Error {
    Error::invalid(message)
}

/// The rotary section order the catalog's MiniCPM-V conversions declare:
/// the only declared order qualified on this family's rotary. Any other
/// declared order is refused.
const SECTION_ORDER: &str = "zyxt";

/// Recognize the supported Qwen 3.5 architecture without interpreting its
/// geometry or tensor roles.
pub fn recognize(directory: &Directory) -> Result<Architecture, Error> {
    match directory
        .value("general.architecture")
        .and_then(Value::string)
        .ok_or_else(|| invalid("missing GGUF architecture"))?
    {
        "qwen35" => Ok(Architecture::Dense),
        "qwen35moe" => Ok(Architecture::Routed),
        architecture => Err(invalid(format!(
            "unsupported Qwen GGUF architecture {architecture:?}"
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

/// One attention or gated delta sublayer and one feed-forward sublayer, as
/// every target layer and every MTP block has them.
fn block(
    geometry: &Geometry,
    tensors: &mut Tensors,
    prefix: &str,
    layer: u32,
    kind: MixerKind,
    intermediate: u64,
) -> Result<Block, Error> {
    let mixer = match kind {
        MixerKind::Attention => {
            let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
                Ok(tensors.bind(&format!("{prefix}{name}"), shape)?)
            };
            Operator::Attention(Box::new(geometry.attention(&mut weight)?))
        }
        MixerKind::Recurrent => Operator::GatedDelta(Box::new(
            geometry.gated_delta(tensors, prefix, GateFunction::Silu)?,
        )),
    };
    let feed_forward = geometry.feed_forward(tensors, prefix, layer, intermediate)?;
    let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
        Ok(tensors.bind(&format!("{prefix}{name}"), shape)?)
    };
    let hidden = geometry.hidden;
    Ok(Block {
        sublayers: vec![
            Sublayer {
                input: InputNorm::Rms(geometry.rms(weight("attn_norm.weight", &[hidden])?)),
                op: mixer,
                post_conv: None,
                output: OutputForm::Residual,
            },
            Sublayer {
                input: InputNorm::Rms(
                    geometry.rms(weight("post_attention_norm.weight", &[hidden])?),
                ),
                op: feed_forward,
                post_conv: None,
                output: OutputForm::Residual,
            },
        ],
        transition: None,
    })
}

/// Inspect already-opened package components. This exists for composition roots
/// and header-only fixtures; component ownership remains with `Package`.
pub fn inspect_components(
    directory: &Directory,
    projector: Option<&Directory>,
    identity: PackageIdentity,
) -> Result<ModelDefinition, Error> {
    let architecture = recognize(directory)?;
    let family_id = architecture.family_id();
    let m = Metadata::new(directory, family_id);
    if m.optional_string("rope.section_order")?
        .is_some_and(|order| order != SECTION_ORDER)
    {
        let key = m.key("rope.section_order");
        return Err(Error::metadata(&key, format!("{key} must be \"zyxt\"")));
    }
    let block_count = m.bounded_block_count("block_count")?;
    let speculative = prediction_blocks(&m, block_count)?;
    let layer_count = block_count - speculative;
    let layers = mixer_kinds(&m, layer_count, speculative)?;
    let geometry = Geometry::read(&m, architecture.is_routed())?;
    let hidden = geometry.hidden;
    let context_limit = m.integer("context_length")?;
    let mut tensors = Tensors::new(&m)?;
    let vocabulary = m.vocab_size(tensors.rows("token_embd.weight")?)?;
    let embedding = tensors.bind("token_embd.weight", &[vocabulary, hidden])?;
    let output_norm = tensors.bind("output_norm.weight", &[hidden])?;
    let output = tensors.bind(
        if tensors.contains("output.weight") {
            "output.weight"
        } else {
            &embedding.name
        },
        &[vocabulary, hidden],
    )?;
    let blocks = layers
        .iter()
        .enumerate()
        .map(|(i, kind)| {
            let p = format!("blk.{i}.");
            block(&geometry, &mut tensors, &p, i as u32, *kind, geometry.intermediate)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let head = if !stores_prediction_blocks(directory, layer_count, speculative) {
        None
    } else {
        let mut head_blocks = Vec::with_capacity(speculative as usize);
        for offset in 0..speculative {
            let p = format!("blk.{}.", layer_count + offset);
            let block = block(
                &geometry,
                &mut tensors,
                &p,
                (layer_count + offset) as u32,
                MixerKind::Attention,
                geometry.intermediate,
            )?;
            let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
                Ok(tensors.bind(&format!("{p}{name}"), shape)?)
            };
            head_blocks.push(HeadBlock {
                residual: magnitude_family_contracts::ResidualForm::Single,
                input: HeadInput::Combine {
                    embedding_norm: geometry.rms(weight("nextn.enorm.weight", &[hidden])?),
                    hidden_norm: geometry.rms(weight("nextn.hnorm.weight", &[hidden])?),
                    combine: weight("nextn.eh_proj.weight", &[hidden, product(&[2, hidden])?])?,
                },
                blocks: vec![block],
                output_norm: ExitNorm::Rms(
                    geometry.rms(weight("nextn.shared_head_norm.weight", &[hidden])?),
                ),
                readout: HeadReadout::full(VocabularyProjection::Target),
                chain: HeadChain::Output,
            });
        }
        Some(Head {
            blocks: head_blocks,
            history: HeadHistory::Own,
            component: HeadComponent::Target,
        })
    };
    m.finish()?;
    tensors.finish()?;
    let vision = projector
        .map(|projector| {
            #[derive(Clone, Copy)]
            enum Reader {
                MiniCpm,
                Qwen,
            }
            match magnitude_family_common::projector_type(
                projector,
                &[("minicpmv4_7", Reader::MiniCpm), ("qwen3vl_merger", Reader::Qwen)],
                hidden,
            )? {
                Reader::MiniCpm => minicpm::describe_projector(projector, hidden),
                Reader::Qwen => magnitude_family_qwen::describe_projector(projector, hidden),
            }
        })
        .transpose()?;
    let definition = ModelDefinition {
        family: FamilyId(family_id.into()),
        artifact_identity: identity,
        inputs: InputSemantics { coordinate_axes: 3 },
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
                norm: ExitNorm::Rms(geometry.rms(output_norm)),
                output,
                softcap: None,
                unpadded_vocabulary: None,
            },
            input_basis: geometry.input_basis.map(|b| b.to_contract()),
        },
        head,
        vision,
        draft: None,
    };
    definition
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    Ok(definition)
}
