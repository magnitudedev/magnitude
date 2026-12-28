//! NemoChonk MTP prediction head: supported both embedded after the trunk
//! (`HeadComponent::Target`) and packaged as a separate draft GGUF
//! (`HeadComponent::Draft`).

use crate::{product, recognize_dialect, FeedForwardKind, Geometry, Layer, Mixer, FAMILY_ID};
use magnitude_artifacts::gguf::Directory;
use magnitude_family_common::{Metadata, Tensors};
use magnitude_family_contracts::{
    Block, ExitNorm, FamilyError, Head, HeadBlock, HeadChain, HeadComponent, HeadHistory,
    HeadInput, HeadReadout, ModelDefinition, Operator, ResidualForm, VocabularyProjection,
};

/// Build a NemoChonk MTP head from `geometry` and `tensors` at block index
/// `mtp_block`.
pub(crate) fn build_head(
    geometry: &Geometry,
    tensors: &mut Tensors,
    mtp_block: u64,
    component: HeadComponent,
) -> Result<Head, FamilyError> {
    let refuse = |message: &str| match component {
        HeadComponent::Draft => FamilyError::mismatch(message),
        HeadComponent::Target => FamilyError::invalid(message),
    };
    if geometry.mixers[mtp_block as usize] != Mixer::SparseMqa {
        return Err(refuse("nemochonk MTP block must use Sparse MQA attention"));
    }
    let ffn_kind = geometry.ffns[mtp_block as usize];
    let hidden = geometry.hidden;
    let layer = &mut Layer {
        tensors,
        prefix: format!("blk.{mtp_block}."),
    };

    let input = HeadInput::Combine {
        embedding_norm: geometry.rms(layer.weight("nextn.enorm.weight", &[hidden])?),
        hidden_norm: geometry.rms(layer.weight("nextn.hnorm.weight", &[hidden])?),
        combine: layer.weight("nextn.eh_proj.weight", &[hidden, product(&[2, hidden])?])?,
    };
    let attention = Operator::Attention(Box::new(geometry.sparse_mqa(layer)?));
    let mut sublayers = vec![geometry.plain(layer, "attn_norm", attention)?];
    match ffn_kind {
        FeedForwardKind::Routed(width) => {
            let ffn = Operator::RoutedFfn(Box::new(geometry.routed_ffn(layer, width, false)?));
            sublayers.push(geometry.plain(layer, "ffn_norm", ffn)?);
        }
        FeedForwardKind::Dense(width) => {
            let ffn = Operator::DenseFfn(Box::new(geometry.dense_ffn(layer, width)?));
            sublayers.push(geometry.plain(layer, "ffn_norm", ffn)?);
        }
        FeedForwardKind::None => {
            return Err(refuse("nemochonk MTP block must declare a feed-forward layer"));
        }
    }
    let output_norm = ExitNorm::Rms(
        geometry.rms(layer.weight("nextn.shared_head_norm.weight", &[hidden])?),
    );

    Ok(Head {
        blocks: vec![HeadBlock {
            residual: ResidualForm::Single,
            input,
            blocks: vec![Block {
                sublayers,
                transition: None,
            }],
            output_norm,
            readout: HeadReadout::full(VocabularyProjection::Target),
            chain: HeadChain::Output,
        }],
        history: HeadHistory::Own,
        component,
    })
}

/// Bind a separate NemoChonk MTP GGUF (`--mtp`) to its `target` decoder.
///
/// Accepts both llama.cpp PR #35028's layout (`block_count = trunk + 1`,
/// tensors under `blk.{trunk}.*`, with `token_embd.weight` and `output.weight`
/// repeated) and a compact standalone layout (`block_count = 1`, tensors under
/// `blk.0.*`, with or without repeated token tables).
pub fn inspect_head(draft: &Directory, target: &ModelDefinition) -> Result<Head, FamilyError> {
    let dialect = recognize_dialect(draft)?;
    if target.family.0 != FAMILY_ID || target.head.is_some() || target.draft.is_some() {
        return Err(FamilyError::mismatch(
            "nemochonk prediction head requires a nemochonk target without a drafter",
        ));
    }

    let m = Metadata::new(draft, dialect.architecture());
    let decoder = &target.decoder;
    if let Some(vocab_size) = m.optional_integer("vocab_size")? {
        if vocab_size != decoder.vocabulary {
            return Err(FamilyError::mismatch(format!(
                "prediction head vocabulary size {vocab_size} differs from target {}",
                decoder.vocabulary
            )));
        }
    }
    let predict_layers = m.integer("nextn_predict_layers")?;
    if predict_layers != 1 {
        return Err(FamilyError::mismatch(format!(
            "prediction package must declare one nextn prediction layer (found {predict_layers})"
        )));
    }
    if m.optional_flag("nextn_shared_target_tensors")? == Some(false) {
        return Err(FamilyError::mismatch(
            "prediction package declares unshared target tensors (nextn_shared_target_tensors = false)",
        ));
    }
    let block_count = m.integer("block_count")?;
    let trunk_blocks = decoder.blocks.len() as u64;
    let mtp_block = if block_count == trunk_blocks + 1 {
        trunk_blocks
    } else if block_count == 1 {
        0
    } else {
        return Err(FamilyError::mismatch(format!(
            "prediction package block_count {block_count} matches neither target blocks + 1 ({}) nor 1",
            trunk_blocks + 1
        )));
    };
    if m.integer("context_length")? < decoder.context_limit {
        return Err(FamilyError::mismatch(
            "prediction head context_length is shorter than its target",
        ));
    }

    let geometry = Geometry::read(&m, dialect, block_count)?;
    if geometry.hidden != decoder.hidden {
        return Err(FamilyError::mismatch(format!(
            "prediction head hidden width {} differs from target {}",
            geometry.hidden, decoder.hidden
        )));
    }

    let mut tensors = Tensors::new(&m)?;
    // PR #35028 exports token_embd.weight and output.weight in the separate
    // MTP GGUF; the head shares the target's tables via VocabularyProjection::Target.
    tensors.bind_unused("token_embd.weight", &[decoder.vocabulary, decoder.hidden])?;
    tensors.bind_unused("output.weight", &[decoder.vocabulary, decoder.hidden])?;

    let head = build_head(&geometry, &mut tensors, mtp_block, HeadComponent::Draft)?;
    m.finish()?;
    tensors.finish()?;
    head.validate(decoder, target.inputs.coordinate_axes)
        .map_err(|error| FamilyError::mismatch(error.to_string()))?;
    Ok(head)
}
