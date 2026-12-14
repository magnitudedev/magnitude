//! Prediction blocks sharing the target's token tables: packaged
//! separately, or stored after the target's last block in its own file.

use super::{Error, FAMILY_ID, exit_norm, hyper_site, mix_input, qsa_reads, recognize};
use magnitude_artifacts::gguf::Directory;
use magnitude_family_common::{Metadata, Tensors};
use magnitude_family_contracts::{
    Block, Head, HeadBlock, HeadChain, HeadComponent, HeadHistory, HeadInput, HeadReadout,
    HyperConnectionMixing, ModelDefinition, Operator, OutputForm, ResidualForm, Sublayer,
    VocabularyProjection, WeightDescriptor,
};
use magnitude_family_qwen::{Geometry, product};

/// Bind a separate prediction package to its Qwen4 `target`: the draft head
/// it is. A package that is not a head of this target is a mismatch.
pub fn inspect_head(draft: &Directory, target: &ModelDefinition) -> Result<Head, Error> {
    recognize(draft)?;
    if target.family.0 != FAMILY_ID || target.head.is_some() || target.draft.is_some() {
        return Err(Error::mismatch(
            "Qwen4 prediction head requires a Qwen4 target without a drafter",
        ));
    }
    let m = Metadata::new(draft, FAMILY_ID);
    // The prediction package repeats its target's attention layout and per-layer
    // embedding metadata, which its own prediction block does not read.
    m.ignore("full_attention_interval");
    m.ignore("attention.recurrent_layers");
    m.ignore_prefix("ple.");
    m.ignore("embedding_length_per_layer_input");
    if let Some(vocab_size) = m.optional_integer("vocab_size")? {
        if vocab_size != target.decoder.vocabulary {
            return Err(Error::mismatch(format!(
                "prediction head vocabulary size {vocab_size} differs from target {}",
                target.decoder.vocabulary
            )));
        }
    }
    let predict_layers = m.integer("nextn_predict_layers")?;
    if predict_layers != 1 {
        return Err(Error::mismatch(format!(
            "prediction package must declare one nextn prediction layer (found {predict_layers})"
        )));
    }
    let expected_blocks = target.decoder.blocks.len() as u64 + 1;
    let block_count = m.integer("block_count")?;
    if block_count != expected_blocks {
        return Err(Error::mismatch(format!(
            "prediction package block_count {block_count} does not match target block count + 1 ({expected_blocks})"
        )));
    }
    if m.optional_flag("nextn_shared_target_tensors")? == Some(false) {
        return Err(Error::mismatch(
            "prediction package declares unshared target tensors (nextn_shared_target_tensors = false)",
        ));
    }
    if draft.tensor("token_embd.weight").is_some() || draft.tensor("output.weight").is_some() {
        return Err(Error::mismatch(
            "prediction package must share its target's token_embd.weight and output.weight tables",
        ));
    }
    let prefix = format!("blk.{}.", target.decoder.blocks.len());
    let mut tensors = Tensors::new(&m)?;
    let head = prediction_head(&m, target, HeadComponent::Draft, &mut tensors, &prefix)?;
    m.finish()?;
    tensors.finish()?;
    Ok(head)
}

/// The prediction head after `target`'s last block, read from `m` with
/// `tensors` binding its block's roles under `prefix`: a separate package's
/// (`HeadComponent::Draft`), whose disagreement with the target is a
/// mismatch, or the target file's own (`HeadComponent::Target`), whose
/// disagreement is a header that contradicts itself.
pub(crate) fn prediction_head(
    m: &Metadata,
    target: &ModelDefinition,
    component: HeadComponent,
    tensors: &mut Tensors,
    prefix: &str,
) -> Result<Head, Error> {
    let refuse = |message: &str| match component {
        HeadComponent::Draft => Error::mismatch(message),
        HeadComponent::Target => Error::invalid(message),
    };
    let decoder = &target.decoder;
    let ResidualForm::HyperConnections(form) = &decoder.residual else {
        return Err(refuse("prediction target has no residual streams"));
    };
    let HyperConnectionMixing::LowRankGated { rank } = form.mixing else {
        return Err(refuse(
            "prediction target does not use low-rank gated mixing",
        ));
    };
    let routed = m.optional_count("expert_count")?.unwrap_or(0) > 0;
    let geometry = Geometry::read(m, routed)?;
    if geometry.hidden != decoder.hidden
        || m.integer("hyper_connection.count")? != form.streams
        || m.integer("hyper_connection.low_rank")? != rank
        || m.integer("context_length")? < decoder.context_limit
    {
        return Err(refuse("prediction head geometry differs from its target"));
    }
    let hidden = decoder.hidden;
    let wide = product(&[hidden, form.streams])?;
    let input = {
        let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
            Ok(tensors.bind(&format!("{prefix}{name}"), shape)?)
        };
        HeadInput::Combine {
            embedding_norm: geometry.rms(weight("nextn.enorm.weight", &[hidden])?),
            hidden_norm: geometry.rms(weight("nextn.hnorm.weight", &[wide])?),
            combine: weight("nextn.eh_proj.weight", &[hidden, product(&[2, hidden])?])?,
        }
    };
    let mut attention = {
        let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
            Ok(tensors.bind(&format!("{prefix}{name}"), shape)?)
        };
        geometry.attention(&mut weight)?
    };
    let target_attention = decoder
        .sublayers()
        .find_map(|(_, sublayer)| match &sublayer.op {
            Operator::Attention(attention) => Some(attention),
            _ => None,
        })
        .ok_or_else(|| refuse("prediction target has no attention"))?;
    if attention.heads != target_attention.heads
        || attention.kv_heads != target_attention.kv_heads
        || attention.width != target_attention.width
        || attention.rotary != target_attention.rotary
        || attention.scale != target_attention.scale
    {
        return Err(refuse(
            "prediction attention geometry differs from its target",
        ));
    }
    let ratios = m.counts("attention.compress_ratios")?;
    let Some(&block_ratio) = ratios
        .len()
        .eq(&(decoder.blocks.len() + 1))
        .then(|| ratios.last())
        .flatten()
    else {
        return Err(refuse(
            "prediction head compress ratios must cover the target and prediction block",
        ));
    };
    let indexer_width = m.integer("attention.indexer.key_length")?;
    let indexer_heads = m.integer("attention.indexer.head_count")?;
    if block_ratio == 0 {
        // Packages with compress_ratio == 0 on the prediction block retain the
        // indexer weights even though they use ordinary causal attention.
        m.ignore("attention.indexer.top_k");
        for (name, shape) in [
            ("indexer.k_norm.weight", vec![indexer_width]),
            ("indexer.k_proj.weight", vec![indexer_width, hidden]),
            ("indexer.q_norm.weight", vec![indexer_width]),
            (
                "indexer.q_proj.weight",
                vec![product(&[indexer_heads, indexer_width])?, hidden],
            ),
        ] {
            tensors.bind(&format!("{prefix}{name}"), &shape)?;
        }
    } else {
        let selected = m.integer("attention.indexer.top_k")?;
        let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
            Ok(tensors.bind(&format!("{prefix}{name}"), shape)?)
        };
        attention.history[0].reads = qsa_reads(
            &geometry,
            &mut weight,
            indexer_heads,
            indexer_width,
            selected,
            block_ratio,
        )?;
    }
    let feed_forward = {
        let mut weight = |name: &str, shape: &[u64]| -> Result<WeightDescriptor, Error> {
            Ok(tensors.bind(&format!("{prefix}{name}"), shape)?)
        };
        geometry.feed_forward(&mut weight, geometry.intermediate)?
    };
    match &feed_forward {
        Operator::RoutedFfn(ffn) => {
            let target_feed_forward = decoder
                .sublayers()
                .find_map(|(_, sublayer)| match &sublayer.op {
                    Operator::RoutedFfn(ffn) => Some(ffn),
                    _ => None,
                })
                .ok_or_else(|| refuse("prediction target has no routed feed-forward"))?;
            if ffn.experts != target_feed_forward.experts
                || ffn.selected != target_feed_forward.selected
                || ffn.intermediate != target_feed_forward.intermediate
            {
                return Err(refuse("prediction expert geometry differs from its target"));
            }
        }
        Operator::DenseFfn(ffn) => {
            let target_feed_forward = decoder
                .sublayers()
                .find_map(|(_, sublayer)| match &sublayer.op {
                    Operator::DenseFfn(ffn) => Some(ffn),
                    _ => None,
                })
                .ok_or_else(|| refuse("prediction target has no dense feed-forward"))?;
            if ffn.intermediate != target_feed_forward.intermediate {
                return Err(refuse("prediction dense geometry differs from its target"));
            }
        }
        _ => return Err(refuse("unsupported prediction head feed-forward")),
    }

    let attn_site = hyper_site(&geometry, tensors, prefix, "hc_attn", form.streams, rank, true)?;
    let ffn_site = hyper_site(&geometry, tensors, prefix, "hc_ffn", form.streams, rank, true)?;
    let output_norm = exit_norm(hyper_site(
        &geometry,
        tensors,
        prefix,
        "nextn.hc_head",
        form.streams,
        rank,
        false,
    )?);
    let block = Block {
        sublayers: vec![
            Sublayer {
                input: mix_input(attn_site),
                op: Operator::Attention(Box::new(attention)),
                post_conv: None,
                output: OutputForm::Scatter,
            },
            Sublayer {
                input: mix_input(ffn_site),
                op: feed_forward,
                post_conv: None,
                output: OutputForm::Scatter,
            },
        ],
        transition: None,
    };
    let head = Head {
        blocks: vec![HeadBlock {
            residual: decoder.residual.clone(),
            input,
            blocks: vec![block],
            output_norm,
            readout: HeadReadout::full(VocabularyProjection::Target),
            chain: HeadChain::Residual,
        }],
        history: HeadHistory::Own,
        component,
    };
    head.validate(decoder, target.inputs.coordinate_axes)
        .map_err(|error| refuse(&error.to_string()))?;
    Ok(head)
}
