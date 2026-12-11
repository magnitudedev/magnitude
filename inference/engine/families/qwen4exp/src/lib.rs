//! Qwen4 experimental (`qwen4exp`, Qwen3.8 Flash Next) artifact recognition
//! and numerical interpretation.
//!
//! The decoder is the Qwen 3.5 routed decoder built from the shared Qwen
//! builders, with four differences read from the header: hyper-connection
//! streams around every sublayer, a sigmoid gated delta output gate, selected
//! attention history scored by an indexer, and hashed n-gram rows gated into
//! the streams at the layers `ple.layers` names.

mod family;

pub use family::Qwen4ExpFamily;

use magnitude_artifacts::{
    Package, PackageIdentity,
    gguf::{Directory, Value},
};
use magnitude_family_common::{Metadata, Tensors};
use magnitude_family_contracts::{
    ActivationDType, Block, Decoder, EmbeddingScale, EntryForm, ExitForm, ExitNorm, FamilyId,
    ExitSite, GateFunction, HeadComponent, HeadNorm, HeadWeights, HistoryReads,
    HyperConnectionExit, HyperConnectionInput, HyperConnectionMixing, HyperConnectionWeights,
    HyperConnections, Indexer, IndexerInput, IndexerKeys, IndexerQuery, InputNorm, Pool,
    PoolNorm, PooledRows, RowRounding, Selection,
    LowRankGatedSite, InputSemantics, ModelDefinition, NGramConvolution, NGramGate, NGramHash,
    NGramInput, NGramMedia,
    Operator, OutputForm, ResidualForm, Sublayer, WeightDescriptor,
};
use magnitude_family_qwen::{
    Geometry, MixerKind, Weight, describe_projector, mixer_kinds, prediction_blocks, product,
    stores_prediction_blocks,
};

pub use magnitude_family_qwen::Error;

mod head;
pub use head::inspect_head;

pub const FAMILY_ID: &str = "qwen4exp";

/// The family ids of every Qwen4 experimental architecture.
pub const FAMILY_IDS: &[&str] = &[FAMILY_ID];

fn invalid(message: impl Into<String>) -> Error {
    Error::invalid(message)
}

pub fn recognize(directory: &Directory) -> Result<(), Error> {
    match directory
        .value("general.architecture")
        .and_then(Value::string)
        .ok_or_else(|| invalid("missing GGUF architecture"))?
    {
        FAMILY_ID => Ok(()),
        architecture => Err(invalid(format!(
            "unsupported Qwen4 GGUF architecture {architecture:?}"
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

/// The header facts beyond the Qwen 3.5 geometry.
struct Extensions {
    streams: u64,
    rank: u64,
    indexer_heads: u64,
    indexer_width: u64,
    /// Selected tokens per row.
    selected: u64,
    /// Per layer, its selection block (0 where it has none).
    blocks: Vec<u64>,
    ngram: Option<NGramSite>,
}

struct NGramSite {
    layers: Vec<u64>,
    hash: NGramHash,
    width: u64,
    kernel: u64,
    dilation: u64,
}

impl Extensions {
    /// `predictions` blocks follow the decoder's layers; their ratios are
    /// the prediction head's to check.
    fn read(m: &Metadata, layers: &[MixerKind], predictions: u64) -> Result<Self, Error> {
        let blocks = m.counts("attention.compress_ratios")?;
        if blocks.len() as u64 != layers.len() as u64 + predictions
            || layers
                .iter()
                .zip(&blocks)
                .any(|(kind, block)| (*kind == MixerKind::Attention) != (*block > 0))
        {
            return Err(invalid(
                "qwen4exp compress ratios must name exactly the attention layers",
            ));
        }
        let ngram = match m.optional_counts("ple.layers")? {
            None => None,
            Some(ngram_layers) if ngram_layers.is_empty() => None,
            Some(ngram_layers) => {
                for &layer in &ngram_layers {
                    if layer >= layers.len() as u64 {
                        return Err(invalid("qwen4exp n-gram layer exceeds the block count"));
                    }
                }
                let ngram_size = m.integer("ple.ngram_size")?;
                if ngram_size < 2 {
                    return Err(invalid("qwen4exp n-grams span at least two tokens"));
                }
                let eos = m.count("ple.eos_token_id")?;
                let hash = NGramHash {
                    context: ngram_size - 1,
                    heads_per_order: m.integer("ple.heads_per_ngram")?,
                    multipliers: m.counts("ple.layer_multipliers")?,
                    sizes: m.counts("ple.head_vocab_sizes")?,
                    offsets: m.counts("ple.head_offsets")?,
                    // Raw ids hash as themselves; the end of a sequence cuts the
                    // lookback and is what a cut predecessor reads.
                    token_map: None,
                    fill: eos,
                    boundary: Some(eos),
                    media: NGramMedia::Hashed,
                };
                // Media rows hash the token that stands in their place, which this
                // key names.
                m.optional_count("ple.image_token_id")?;
                Some(NGramSite {
                    layers: ngram_layers,
                    hash,
                    width: m.integer("embedding_length_per_layer_input")?,
                    kernel: m.integer("ple.conv_kernel")?,
                    // The convolution steps over whole n-grams.
                    dilation: ngram_size,
                })
            }
        };
        Ok(Self {
            streams: m.integer("hyper_connection.count")?,
            rank: m.integer("hyper_connection.low_rank")?,
            indexer_heads: m.integer("attention.indexer.head_count")?,
            indexer_width: m.integer("attention.indexer.key_length")?,
            selected: m.integer("attention.indexer.top_k")?,
            blocks,
            ngram,
        })
    }

    fn wide(&self, hidden: u64) -> Result<u64, Error> {
        product(&[self.streams, hidden])
    }

    /// One hyper-connection site named `site` (`hc_attn`, `hc_ffn`,
    /// `output_hc`) under tensor prefix `prefix`.
    fn site(
        &self,
        geometry: &Geometry,
        tensors: &mut Tensors,
        prefix: &str,
        site: &str,
        inject: bool,
    ) -> Result<LowRankGatedSite, Error> {
        hyper_site(geometry, tensors, prefix, site, self.streams, self.rank, inject)
    }

    fn reads(
        &self,
        geometry: &Geometry,
        weight: &mut Weight,
        block: u64,
    ) -> Result<HistoryReads, Error> {
        qsa_reads(
            geometry,
            weight,
            self.indexer_heads,
            self.indexer_width,
            self.selected,
            block,
        )
    }

    fn ngram(
        &self,
        site: &NGramSite,
        geometry: &Geometry,
        tensors: &mut Tensors,
        prefix: &str,
        table: &WeightDescriptor,
    ) -> Result<Sublayer, Error> {
        let hidden = geometry.hidden;
        let wide = self.wide(hidden)?;
        let embedding = product(&[site.hash.context, site.hash.heads_per_order, site.width])?;
        let taps = tensors.bind_conv1d(&format!("{prefix}ple_conv1d.weight"), wide, site.kernel)?;
        let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
            Ok(tensors.bind(&format!("{prefix}{name}"), shape)?)
        };
        Ok(Sublayer {
            input: InputNorm::None,
            op: Operator::NGramInput(Box::new(NGramInput {
                hash: site.hash.clone(),
                width: site.width,
                table: table.clone(),
                key: weight("ple_key.weight", &[wide, embedding])?,
                value: weight("ple_value.weight", &[hidden, embedding])?,
                gate: NGramGate::Norms {
                    key: weight("ple_norm_key.weight", &[wide])?,
                    query: weight("ple_norm_query.weight", &[wide])?,
                },
                epsilon: geometry.epsilon,
                mixing: Some(NGramConvolution {
                    norm: weight("ple_norm_conv.weight", &[wide])?,
                    taps,
                    kernel: site.kernel,
                    dilation: site.dilation,
                }),
            })),
            post_conv: None,
            output: OutputForm::Residual,
        })
    }
}

/// QSA pooled indexer reads shared by decoder attention layers and QSA
/// prediction heads.
pub(crate) fn qsa_reads(
    geometry: &Geometry,
    weight: &mut Weight,
    heads: u64,
    width: u64,
    selected: u64,
    block: u64,
) -> Result<HistoryReads, Error> {
    if !selected.is_multiple_of(block) {
        return Err(invalid(
            "qwen4exp selection is not a whole number of blocks",
        ));
    }
    let hidden = geometry.hidden;
    let query = IndexerQuery {
        input: IndexerInput::Hidden,
        projection: weight("indexer.q_proj.weight", &[product(&[heads, width])?, hidden])?,
        norm: HeadNorm::Rms(geometry.rms(weight("indexer.q_norm.weight", &[width])?)),
        rounding: RowRounding::None,
    };
    // Each block key is the mean of its rows' raw keys; a one-row block's
    // mean is the row itself.
    let keys = IndexerKeys::Pooled(PooledRows {
        rate: block,
        projection: weight("indexer.k_proj.weight", &[width, hidden])?,
        pool: if block == 1 { Pool::Identity } else { Pool::Mean },
        norm: PoolNorm::Pooled(geometry.rms(weight("indexer.k_norm.weight", &[width])?)),
        rounding: RowRounding::None,
    });
    Ok(HistoryReads::Selected(Selection::Own(Box::new(Indexer {
        heads,
        width,
        query,
        keys,
        head_weights: HeadWeights::Uniform,
        scale: 1.0 / (width as f64).sqrt(),
        top: selected / block,
        candidates: magnitude_family_contracts::Candidates::All,
    }))))
}

/// One decoder layer: the mixer and the dense or routed feed-forward, each
/// between its own mix site and scatter.
fn block(
    geometry: &Geometry,
    extensions: &Extensions,
    tensors: &mut Tensors,
    prefix: &str,
    layer: u64,
    kind: MixerKind,
) -> Result<Block, Error> {
    let mut sublayers = Vec::with_capacity(3);
    let mixer = match kind {
        MixerKind::Attention => {
            let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
                Ok(tensors.bind(&format!("{prefix}{name}"), shape)?)
            };
            let mut attention = geometry.attention(&mut weight)?;
            attention.history[0].reads =
                extensions.reads(geometry, &mut weight, extensions.blocks[layer as usize])?;
            Operator::Attention(Box::new(attention))
        }
        MixerKind::Recurrent => {
            let mut delta = geometry.gated_delta(tensors, prefix, GateFunction::Sigmoid)?;
            // The Qwen4 GDN reference adds epsilon to the sum of squares.
            delta.key_norm_epsilon = geometry.epsilon;
            Operator::GatedDelta(Box::new(delta))
        }
    };
    let attn_site = extensions.site(geometry, tensors, prefix, "hc_attn", true)?;
    let ffn_site = extensions.site(geometry, tensors, prefix, "hc_ffn", true)?;
    let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
        Ok(tensors.bind(&format!("{prefix}{name}"), shape)?)
    };
    let feed_forward = geometry.feed_forward(&mut weight, geometry.intermediate)?;
    sublayers.push(Sublayer {
        input: mix_input(attn_site),
        op: mixer,
        post_conv: None,
        output: OutputForm::Scatter,
    });
    sublayers.push(Sublayer {
        input: mix_input(ffn_site),
        op: feed_forward,
        post_conv: None,
        output: OutputForm::Scatter,
    });
    Ok(Block {
        sublayers,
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
    recognize(directory)?;
    let m = Metadata::new(directory, FAMILY_ID);
    let block_count = m.bounded_block_count("block_count")?;
    let predictions = prediction_blocks(&m, block_count)?;
    let layer_count = block_count - predictions;
    let layers = mixer_kinds(&m, layer_count, predictions)?;
    let extensions = Extensions::read(&m, &layers, predictions)?;
    let routed = m.optional_count("expert_count")?.unwrap_or(0) > 0;
    let geometry = Geometry::read(&m, routed)?;
    let hidden = geometry.hidden;
    let context_limit = m.integer("context_length")?;
    let mut tensors = Tensors::new(&m)?;
    let vocabulary = m.vocab_size(tensors.rows("token_embd.weight")?)?;
    // A weight stored with an NVFP4 second-level scale is scaled by it.
    let embedding = tensors.bind("token_embd.weight", &[vocabulary, hidden])?;
    let ngram_table = extensions
        .ngram
        .as_ref()
        .map(|site| {
            let table_rows = tensors.rows("per_layer_token_embd.weight")?;
            Ok::<_, Error>(tensors.bind("per_layer_token_embd.weight", &[table_rows, site.width])?)
        })
        .transpose()?;
    let output = tensors.bind(
        if tensors.contains("output.weight") {
            "output.weight"
        } else {
            &embedding.name
        },
        &[vocabulary, hidden],
    )?;
    let exit = extensions.site(&geometry, &mut tensors, "", "output_hc", false)?;
    let mut blocks = layers
        .iter()
        .enumerate()
        .map(|(layer, kind)| {
            let p = format!("blk.{layer}.");
            block(
                &geometry,
                &extensions,
                &mut tensors,
                &p,
                layer as u64,
                *kind,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Each n-gram input enters the streams between layers: the trailing
    // sublayer of the block before the layer the header names (its weights
    // keep that layer's names).
    if let (Some(site), Some(table)) = (extensions.ngram.as_ref(), ngram_table.as_ref()) {
        for &layer in &site.layers {
            let before = layer
                .checked_sub(1)
                .and_then(|before| blocks.get_mut(before as usize))
                .ok_or_else(|| {
                    invalid("qwen4exp n-gram input layer must follow a decoder layer")
                })?;
            let p = format!("blk.{layer}.");
            before
                .sublayers
                .push(extensions.ngram(site, &geometry, &mut tensors, &p, table)?);
        }
    }
    let vision = projector
        .map(|projector| describe_projector(projector, hidden))
        .transpose()?;
    let mut definition = ModelDefinition {
        family: FamilyId(FAMILY_ID.into()),
        artifact_identity: identity,
        inputs: InputSemantics { coordinate_axes: 3 },
        decoder: Decoder {
            activation_dtype: ActivationDType::BF16,
            hidden,
            vocabulary,
            context_limit,
            residual: ResidualForm::HyperConnections(HyperConnections {
                streams: extensions.streams,
                mixing: HyperConnectionMixing::LowRankGated {
                    rank: extensions.rank,
                },
            }),
            entry: EntryForm {
                embedding,
                scale: EmbeddingScale::Unit,
                norm: None,
                per_layer: None,
            },
            blocks,
            exit: ExitForm {
                norm: exit_norm(exit),
                output,
                softcap: None,
                unpadded_vocabulary: None,
            },
        },
        head: None,
        vision,
        draft: None,
    };
    if stores_prediction_blocks(directory, layer_count, predictions) {
        let p = format!("blk.{layer_count}.");
        definition.head = Some(head::prediction_head(
            &m,
            &definition,
            HeadComponent::Target,
            &mut tensors,
            &p,
        )?);
    }
    m.finish()?;
    tensors.finish()?;
    definition
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    Ok(definition)
}

/// A low-rank gated mixing site, shared by target and prediction blocks.
/// Supports both separate `{site}_down` + `{site}_inject` weights and the
/// merged `{site}_down_inject` layout emitted by llama.cpp.
pub(crate) fn hyper_site(
    geometry: &Geometry,
    tensors: &mut Tensors,
    prefix: &str,
    site: &str,
    streams: u64,
    rank: u64,
    inject: bool,
) -> Result<LowRankGatedSite, Error> {
    let wide = product(&[streams, geometry.hidden])?;
    let norm = geometry.rms(tensors.bind(&format!("{prefix}{site}_norm.weight"), &[wide])?);
    let up = tensors.bind(&format!("{prefix}{site}_up.weight"), &[wide, rank])?;
    let (down, inject) = if inject {
        let merged_name = format!("{prefix}{site}_down_inject.weight");
        if tensors.contains(&merged_name) {
            let total = rank
                .checked_add(streams)
                .ok_or_else(|| invalid("qwen4exp hyper-connection dimensions overflow"))?;
            let merged = tensors.bind(&merged_name, &[total, wide])?;
            let down = merged
                .slice_rows(0, rank)
                .map_err(|error| invalid(error.to_string()))?;
            let inject = merged
                .slice_rows(rank, streams)
                .map_err(|error| invalid(error.to_string()))?;
            (down, Some(inject))
        } else {
            (
                tensors.bind(&format!("{prefix}{site}_down.weight"), &[rank, wide])?,
                Some(tensors.bind(&format!("{prefix}{site}_inject.weight"), &[streams, wide])?),
            )
        }
    } else {
        (
            tensors.bind(&format!("{prefix}{site}_down.weight"), &[rank, wide])?,
            None,
        )
    };
    Ok(LowRankGatedSite {
        norm,
        down,
        up,
        inject,
    })
}

/// A sublayer's input through its low-rank site: the mixed row is the
/// operator's input as it is.
fn mix_input(site: LowRankGatedSite) -> InputNorm {
    InputNorm::HyperConnectionMix(HyperConnectionInput {
        site: HyperConnectionWeights::LowRankGated(site),
        norm: None,
    })
}

/// The exit through its own low-rank site, unnormalized after the mix.
fn exit_norm(site: LowRankGatedSite) -> ExitNorm {
    ExitNorm::HyperConnectionHead(HyperConnectionExit {
        site: ExitSite::Own(site),
        norm: None,
    })
}
