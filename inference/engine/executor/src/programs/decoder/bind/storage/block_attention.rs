//! Per-step block residual storage shared across logical visits.
use super::*;
use crate::operators::block_attn_res::BlockAttnResPlan;
use magnitude_family_contracts::{BlockTransition, CrossPassInput, HistoryRows, RowProducer};

#[derive(Clone)]
pub(crate) struct BlockAttentionScratch<T> {
    pub max_sources: u64,
    pub max_bank: u64,
    hidden: u64,
    pub stack: T,
    pub prelude: Option<T>,
    pub bank: Option<T>,
    pub mixed: Option<T>,
    norm_streams: u64,
    pub norm: T,
    pub message: Option<T>,
    pub concat: Option<T>,
    pub low: Option<T>,
    pub gates: Option<T>,
    pub attention: HashMap<BlockAttentionKey, AttentionViews<T>>,
}

/// Only dynamic taps consume scratch. K and V have independent filters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BlockAttentionKey {
    heads: u64,
    kv: u64,
    width: u64,
    rel: u64,
    key_taps: Option<u64>,
    value_taps: Option<u64>,
}

impl BlockAttentionKey {
    pub(in crate::programs::decoder::bind) fn new(
        a: &magnitude_family_contracts::Attention,
        rel: u64,
        key: &magnitude_family_contracts::CausalShortConv,
        value: &magnitude_family_contracts::CausalShortConv,
    ) -> Self {
        Self {
            heads: a.heads,
            kv: a.kv_heads,
            width: a.width,
            rel,
            key_taps: key.dynamic.as_ref().map(|_| key.kernel_size),
            value_taps: value.dynamic.as_ref().map(|_| value.kernel_size),
        }
    }
}

#[derive(Clone)]
pub(crate) struct AttentionViews<T> {
    pub key_conv: T,
    pub value_conv: T,
    pub query_ready: T,
    pub relative: T,
    pub relative_ready: T,
    pub sinks: T,
    pub key_taps: Option<T>,
    pub value_taps: Option<T>,
}

pub(in crate::programs::decoder) fn block_attention_bytes(
    decoder: &Decoder,
    rows: u64,
) -> Result<u64, String> {
    let projection = StorageProjection::default();
    allocate(&projection, decoder, rows)?;
    Ok(projection.0.get().claim.device)
}

pub(super) fn allocate<L: BufferLayout>(
    layout: &L,
    decoder: &Decoder,
    m: u64,
) -> Result<Option<BlockAttentionScratch<L::Buffer>>, L::Error> {
    if !matches!(decoder.residual, ResidualForm::BlockAttention { .. }) {
        return Ok(None);
    }
    let plan = BlockAttnResPlan::of(decoder).map_err(|error| error.to_string())?;
    let max_sources = plan.max_sources as u64;
    let max_bank = plan.max_bank as u64;
    let snapshot = plan
        .blocks
        .iter()
        .any(|b| matches!(b.transition, Some(BlockTransition::SnapshotPrelude)));
    let h = decoder.hidden;
    let a = match decoder.activation_dtype {
        ActivationDType::F16 => Element::f16(),
        ActivationDType::BF16 => Element::bf16(),
    };
    let f = Element::f32();
    let mut rank = 0;
    let mut norm_streams = 1;
    let mut attention = HashMap::new();
    for sublayer in decoder.blocks.iter().flat_map(|b| &b.sublayers) {
        if let InputNorm::BlockAttention(input) = &sublayer.input {
            norm_streams = norm_streams.max(
                crate::programs::decoder::builder::block_attention::stream_count(input) as u64,
            );
            rank = rank.max(match &input.cross_pass {
                CrossPassInput::None => 0,
                CrossPassInput::Single(msg) => msg.controller.rank,
                CrossPassInput::SplitQkv { query, key, value } => query
                    .controller
                    .rank
                    .max(key.controller.rank)
                    .max(value.controller.rank),
            });
        }
        let Operator::Attention(attn) = &sublayer.op else {
            continue;
        };
        let HistoryRows::Own(RowProducer::Projected(rows)) = &attn.fresh().rows else {
            return Err("block attention requires projected history".into());
        };
        let rel = attn
            .relative_bias
            .as_ref()
            .ok_or("missing block relative bias")?
            .d_rel;
        let key = rows
            .key_conv
            .as_ref()
            .ok_or("missing block key convolution")?;
        let value = rows
            .value_conv
            .as_ref()
            .ok_or("missing block value convolution")?;
        let geometry = BlockAttentionKey::new(attn, rel, key, value);
        if let std::collections::hash_map::Entry::Vacant(entry) = attention.entry(geometry) {
            let BlockAttentionKey {
                heads,
                kv,
                width,
                rel,
                key_taps,
                value_taps,
            } = geometry;
            let taps = |size: Option<u64>| size.map(|k| layout.zeros(f, &[m, kv, k])).transpose();
            entry.insert(AttentionViews {
                key_conv: layout.zeros(a, &[m, kv, width])?,
                value_conv: layout.zeros(a, &[m, kv, width])?,
                query_ready: layout.zeros(a, &[m, heads, width])?,
                relative: layout.zeros(a, &[m, heads, rel])?,
                relative_ready: layout.zeros(a, &[m, heads, rel])?,
                sinks: layout.zeros(f, &[m, heads])?,
                key_taps: taps(key_taps)?,
                value_taps: taps(value_taps)?,
            });
        }
    }
    let controller = rank != 0;
    Ok(Some(BlockAttentionScratch {
        max_sources,
        max_bank,
        hidden: h,
        stack: layout.zeros(f, &[max_sources, m, h])?,
        // Only the partial row changes. Completed prelude sources stay frozen.
        prelude: snapshot.then(|| layout.zeros(f, &[m, h])).transpose()?,
        bank: (max_bank > 0)
            .then(|| layout.zeros(f, &[max_bank, m, h]))
            .transpose()?,
        mixed: controller
            .then(|| layout.zeros(f, &[1, m, h]))
            .transpose()?,
        norm_streams,
        norm: layout.zeros(a, &[norm_streams, m, h])?,
        message: controller
            .then(|| layout.zeros(f, &[1, m, h]))
            .transpose()?,
        concat: controller
            .then(|| {
                layout.zeros(
                    a,
                    &[m, h.checked_mul(2).ok_or("controller width overflow")?],
                )
            })
            .transpose()?,
        low: controller
            .then(|| layout.zeros(a, &[m, rank]))
            .transpose()?,
        gates: controller
            .then(|| layout.zeros(f, &[2, m, h]))
            .transpose()?,
        attention,
    }))
}

impl<T: ActiveView> BlockAttentionScratch<T> {
    pub(in crate::programs::decoder::bind) fn slice_from(
        &mut self,
        src: &Self,
        m: u64,
        cap: u64,
    ) -> Result<(), String> {
        // A new step writes every source. Repack its row stride from capacity
        // to active rows so even the multi-stream tensors stay contiguous.
        let h = src.hidden;
        let packed = |t: &T, streams: u64| -> Result<T, String> {
            if m == cap {
                return Ok(t.clone());
            }
            let rows = |n| streams.checked_mul(n).ok_or("block stream rows overflow");
            t.reshape(&[rows(cap)?, h])?
                .slice_rows(0, rows(m)?)?
                .reshape(&[streams, m, h])
        };
        self.stack = packed(&src.stack, src.max_sources)?;
        self.prelude = slice_opt_leading_rows(&src.prelude, m, cap)?;
        self.bank = src
            .bank
            .as_ref()
            .map(|t| packed(t, src.max_bank))
            .transpose()?;
        self.mixed = src.mixed.as_ref().map(|t| packed(t, 1)).transpose()?;
        self.norm = packed(&src.norm, src.norm_streams)?;
        self.message = src.message.as_ref().map(|t| packed(t, 1)).transpose()?;
        self.concat = slice_opt_leading_rows(&src.concat, m, cap)?;
        self.low = slice_opt_leading_rows(&src.low, m, cap)?;
        self.gates = src.gates.as_ref().map(|t| packed(t, 2)).transpose()?;
        for (key, dst) in &mut self.attention {
            let views = &src.attention[key];
            dst.key_conv = slice_leading_rows(&views.key_conv, m, cap)?;
            dst.value_conv = slice_leading_rows(&views.value_conv, m, cap)?;
            dst.query_ready = slice_leading_rows(&views.query_ready, m, cap)?;
            dst.relative = slice_leading_rows(&views.relative, m, cap)?;
            dst.relative_ready = slice_leading_rows(&views.relative_ready, m, cap)?;
            dst.sinks = slice_leading_rows(&views.sinks, m, cap)?;
            dst.key_taps = slice_opt_leading_rows(&views.key_taps, m, cap)?;
            dst.value_taps = slice_opt_leading_rows(&views.value_taps, m, cap)?;
        }
        Ok(())
    }
}

#[test]
fn block_attention_storage_tracks_logical_visits_and_packed_rows() {
    use crate::operators::block_attn_res::tests::make_test_inkling2_decoder;
    use crate::programs::decoder::bind::workload::{Shapes, TemplateView};

    for (looped, sources, bytes_per_row) in [(false, 3, 1888), (true, 4, 3952)] {
        let decoder = make_test_inkling2_decoder(looped);
        let visits = block_recurrent_slots(&decoder);
        for (i, slots) in visits.iter().enumerate() {
            assert_eq!(
                *slots,
                BlockRecurrentSlots::BlockAttention {
                    key: 4 * i,
                    value: 4 * i + 1,
                    attention_post: 4 * i + 2,
                    ffn_post: 4 * i + 3,
                }
            );
        }
        let (windows, semantics) =
            crate::programs::decoder::recurrent_bank_contract(&decoder, None);
        assert_eq!(windows.len(), visits.len() * 4);
        for group in windows.chunks_exact(4) {
            for (window, channels) in group.iter().zip([32, 32, 64, 64]) {
                assert_eq!(window.row_shape, [4, channels]);
                assert_eq!(window.element, Element::f32());
            }
        }
        if !looped {
            let mut single = decoder.clone();
            single.blocks.truncate(1);
            let one = allocate(&Shapes, &single, 11).unwrap().unwrap();
            let mut narrowed = one.clone();
            narrowed.slice_from(&one, 2, 11).unwrap();
            assert_eq!(narrowed.norm.extents(), &[1, 2, 64]);
            assert_eq!(
                block_attention_bytes(&single, 1).unwrap(),
                2 * 256 + 128 + 336
            );
        }
        let mut changed = decoder.clone();
        changed.blocks[1].sublayers[1]
            .post_conv
            .as_mut()
            .unwrap()
            .residual_scale = 0.25;
        let (_, changed_semantics) =
            crate::programs::decoder::recurrent_bank_contract(&changed, None);
        assert_ne!(semantics, changed_semantics);
        if !looped {
            let Operator::Attention(a) = &mut changed.blocks[1].sublayers[0].op else {
                unreachable!()
            };
            let HistoryRows::Own(RowProducer::Projected(rows)) = &mut a.history[0].rows else {
                unreachable!()
            };
            rows.value_conv.as_mut().unwrap().dynamic = None;
            let asymmetric = allocate(&Shapes, &changed, 1).unwrap().unwrap();
            assert!(
                asymmetric
                    .attention
                    .values()
                    .any(|v| v.key_taps.is_some() && v.value_taps.is_none())
            );
            assert_eq!(
                block_attention_bytes(&changed, 1).unwrap(),
                bytes_per_row - 2 * 4 * 4
            );
        }
        let backing = allocate(&Shapes, &decoder, 11).unwrap().unwrap();
        let mut active = backing.clone();
        for m in [3, 1, 11] {
            active.slice_from(&backing, m, 11).unwrap();
            assert_eq!(active.stack.extents(), &[sources, m, 64]);
            assert_eq!(active.norm.extents(), &[3, m, 64]);
            assert_eq!(active.bank.is_some(), looped);
            assert_eq!(active.mixed.is_some(), looped);
            assert_eq!(active.prelude.is_some(), looped);
            assert_eq!(active.low.is_some(), looped);
            if looped {
                assert_eq!(active.bank.as_ref().unwrap().extents(), &[1, m, 64]);
                assert_eq!(active.prelude.as_ref().unwrap().extents(), &[m, 64]);
                assert_eq!(active.low.as_ref().unwrap().extents(), &[m, 8]);
                assert_eq!(active.gates.as_ref().unwrap().extents(), &[2, m, 64]);
            }
            assert_eq!(active.attention.len(), 2);
            let key = |taps| BlockAttentionKey {
                heads: 4,
                kv: 2,
                width: 16,
                rel: 4,
                key_taps: taps,
                value_taps: taps,
            };
            assert_eq!(
                active.attention[&key(Some(4))]
                    .key_taps
                    .as_ref()
                    .unwrap()
                    .extents(),
                &[m, 2, 4]
            );
            assert!(active.attention[&key(None)].key_taps.is_none());
            // Both geometries together use 736 B. A stack row is 256 B,
            // each norm stream 128 B, and the loop adds controller and snapshot storage.
            assert_eq!(
                block_attention_bytes(&decoder, m).unwrap(),
                bytes_per_row * m
            );
        }
    }
}
