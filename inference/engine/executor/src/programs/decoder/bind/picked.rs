//! One allocation walk for the step graph, live buffers and storage quote.
//! Scratch normally dies at its block boundary. Picks and candidate spans
//! survive through the last block that reads the named producer.

use super::*;
use crate::operators::attention::{PickedSource, list_scores, picked_source};
use crate::operators::compiled::{
    CandidateScratch, PickedScratch, PickedStageConfig, PooledScratch,
};
use crate::planning::{CandidatesBinding, IndexerBinding, PickedBinding};

pub(crate) struct PickedDimensions {
    pub rate: u64,
    pub scores: u64,
    pub blocks: u64,
    pub indexer: IndexerBinding,
}

/// Target workspace cap for a sparse indexer's `[tile_rows, N]` F32 score
/// table in device-agnostic compiled step graphs: half of Seismic's 256 MiB
/// transfer window (`128 MiB`), fitting one 256-byte-aligned 32-row tile at
/// 1M context (`32 * 1_048_576 * 4 = 128 MiB`, ~`144 MiB` with candidate
/// blocks), keeping decode/verify (`M <= 16`) and short contexts (`<= 64K`)
/// untiled (`1` chunk), and reducing 1M prefill workspace from >`2,304 MiB`
/// to ~`144 MiB`.
pub(crate) const INDEXER_SCORE_TILE_BUDGET_BYTES: u64 = 128 << 20;

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Smallest leading-row quantum whose byte stride is a multiple of
/// `seismic::sizing::BUFFER_ALIGNMENT` given a guaranteed byte divisor of one
/// row (`row_bytes_divisor > 0`).
pub(crate) const fn aligned_row_step(row_bytes_divisor: u64) -> u64 {
    let align = seismic::sizing::BUFFER_ALIGNMENT;
    let divisor = if row_bytes_divisor == 0 {
        1
    } else {
        row_bytes_divisor
    };
    align / gcd_u64(align, divisor)
}

/// Minimum aligned row step so every leading-axis slice of a pooled indexer's
/// `picks` (`[M, top] i32`), `pool` (`[M, blocks + R] u64`), `visible`
/// (`[M, R] u64`), `coordinates` (`[M, 4] i32`), and optional `head_weights`
/// (`[M, H] act`) begins on a `BUFFER_ALIGNMENT` (256 B) boundary.
pub(crate) const fn pooled_align_rows(
    top: u64,
    heads: u64,
    act_bytes: u64,
    produces: bool,
) -> u64 {
    let mut step = aligned_row_step(top.saturating_mul(4));
    let coord = aligned_row_step(16);
    if coord > step {
        step = coord;
    }
    let visible = aligned_row_step(8);
    if visible > step {
        step = visible;
    }
    let hw = aligned_row_step(heads.saturating_mul(act_bytes));
    if hw > step {
        step = hw;
    }
    if produces {
        let pool = aligned_row_step(8);
        if pool > step {
            step = pool;
        }
    }
    step
}

/// Leading-row tile step `tile_rows` for scoring `rows` query rows over
/// `scores` candidates per row within `score_budget_bytes`, rounded down to a
/// power of two and aligned to `align_rows` (a power-of-two divisor of
/// `BUFFER_ALIGNMENT`).
pub(crate) fn indexer_row_tile_for_budget(
    rows: u64,
    scores: u64,
    align_rows: u64,
    score_budget_bytes: u64,
) -> u64 {
    let align_rows = align_rows.max(1);
    let score_row_bytes = scores.saturating_mul(4);
    if rows == 0
        || score_row_bytes == 0
        || rows.saturating_mul(score_row_bytes) <= score_budget_bytes
    {
        return rows;
    }
    let raw = score_budget_bytes / score_row_bytes;
    let floored = if raw == 0 {
        1
    } else {
        1u64 << (63 - raw.leading_zeros())
    };
    floored.max(align_rows).next_multiple_of(align_rows).min(rows)
}

/// Default problem-geometry row tile (`INDEXER_SCORE_TILE_BUDGET_BYTES`).
pub(crate) fn indexer_row_tile(rows: u64, scores: u64, align_rows: u64) -> u64 {
    indexer_row_tile_for_budget(rows, scores, align_rows, INDEXER_SCORE_TILE_BUDGET_BYTES)
}

/// Single-owner `(tile_rows, chunks)` for one picked block in `class`.
pub(in crate::programs::decoder) fn tile_geometry(
    dims: &PickedDimensions,
    class: RowClass,
    act: Element,
) -> (u64, u32) {
    let m = class.rows() as u64;
    let act_bytes = if act == Element::f32() { 4u64 } else { 2u64 };
    let produces = matches!(dims.indexer.candidates, CandidatesBinding::Produce(_));
    let align_rows = pooled_align_rows(dims.indexer.top, dims.indexer.heads, act_bytes, produces);
    let tile_rows = indexer_row_tile(m, dims.scores, align_rows);
    let chunks = if m == 0 || tile_rows >= m {
        1
    } else {
        u32::try_from(m.div_ceil(tile_rows)).expect("picked tile chunk count exceeds u32")
    };
    (tile_rows, chunks)
}

fn binding(plan: &TargetProgramPlan, block: usize) -> Option<PickedBinding> {
    match plan.blocks().get(block)?.mixer() {
        MixerProgramSlot::Attention(attention) => attention.picked,
        _ => None,
    }
}

// Batch and mesh packers derive the class from all domains. A caller
// supplying its own packed tables must also cover the B + R candidate
// output. Complete this check before qualifying or forming the graph.
pub(super) fn admit_spans(
    plan: &TargetProgramPlan,
    class: RowClass,
    tables: &[DomainTablePack],
) -> Result<(), String> {
    let capacity = class.segments();
    for (domain, table) in tables.iter().enumerate() {
        if table.visible_ranges.len() <= capacity && capacity != 0 {
            continue;
        }
        if capacity == 0
            || table
                .visible_offsets
                .windows(2)
                .take(class.rows())
                .any(|offsets| {
                    offsets[1]
                        .checked_sub(offsets[0])
                        .is_none_or(|n| n as usize > capacity)
                })
        {
            if (0..plan.blocks().len()).any(|block| {
                matches!(
                    binding(plan, block)
                        .and_then(|picked| picked.indexer())
                        .map(|ix| ix.candidates),
                    Some(CandidatesBinding::Produce(_))
                )
            }) {
                return Err(format!(
                    "history domain {domain} exceeds candidate class of {capacity} spans per row"
                ));
            }
            break;
        }
    }
    Ok(())
}

pub(crate) fn picked_dims(
    plan: &TargetProgramPlan,
    block: usize,
    context: u64,
) -> Result<Option<PickedDimensions>, String> {
    let (rate, indexer) = match binding(plan, block) {
        Some(PickedBinding::Own(owner)) => (owner.rate, owner.indexer),
        Some(PickedBinding::Reindex {
            source,
            part,
            indexer,
        }) => {
            let Some(PickedBinding::Own(owner)) = binding(plan, source as usize) else {
                return Err(format!(
                    "picked layer {block} has no pooled owner at {source}"
                ));
            };
            if owner.part != part || source as usize >= block {
                return Err(format!(
                    "invalid pooled source {source}:{part} at layer {block}"
                ));
            }
            (owner.rate, indexer)
        }
        Some(PickedBinding::Reused) | None => return Ok(None),
    };
    let scores = match indexer.candidates {
        CandidatesBinding::Restrict(pool) => pool.units().max(pool.top),
        _ => list_scores(context, rate),
    };
    let blocks = match indexer.candidates {
        CandidatesBinding::Produce(pool) => scores.div_ceil(pool.block_units),
        _ => 0,
    };
    Ok(Some(PickedDimensions {
        rate,
        scores,
        blocks,
        indexer,
    }))
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Read {
    Picks(usize),
    Pool(usize),
}

fn dependency(
    decoder: &Decoder,
    block: usize,
    picked: PickedBinding,
) -> Result<Option<Read>, String> {
    match picked {
        PickedBinding::Reused => {
            let index = SublayerIndex {
                block: block as u32,
                sublayer: 0,
            };
            let attention = decoder
                .attention(index)
                .ok_or_else(|| format!("no attention at layer {block}"))?;
            let Some(PickedSource::Reused { picker, .. }) =
                picked_source(attention).map_err(|e| e.to_string())?
            else {
                return Err(format!("no picker for reused layer {block}"));
            };
            if picker.sublayer != 0 || picker.block as usize >= block {
                return Err(format!("invalid picker {picker:?} at layer {block}"));
            }
            Ok(Some(Read::Picks(picker.block as usize)))
        }
        // picked_source validates that the keys, rows and candidate pool
        // of a restricted indexer all name the same earlier owner.
        PickedBinding::Reindex {
            source, indexer, ..
        } if matches!(indexer.candidates, CandidatesBinding::Restrict(_)) => {
            Ok(Some(Read::Pool(source as usize)))
        }
        _ => Ok(None),
    }
}

pub(in crate::programs::decoder) fn stage(
    decoder: &Decoder,
    block: usize,
    picked: Option<PickedBinding>,
    slots: &HashMap<usize, PickedScratch<ScratchSlotId>>,
) -> Result<Option<PickedStageConfig>, String> {
    let Some(picked) = picked else {
        return Ok(None);
    };
    let missing = || format!("no picked scratch producer for layer {block}");
    Ok(Some(match dependency(decoder, block, picked)? {
        Some(Read::Picks(owner)) => PickedStageConfig::Reuse {
            picks: slots.get(&owner).ok_or_else(missing)?.picks,
        },
        read => PickedStageConfig::Index {
            scratch: *slots.get(&block).ok_or_else(missing)?,
            restrict: if let Some(Read::Pool(owner)) = read {
                Some(
                    slots
                        .get(&owner)
                        .and_then(|s| s.candidates)
                        .ok_or_else(missing)?
                        .pool,
                )
            } else {
                None
            },
        },
    }))
}

fn reserve<T: Clone, E>(
    slots: &mut Vec<(usize, T)>,
    block: usize,
    through: usize,
    allocate: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    if let Some((end, slot)) = slots.iter_mut().find(|(end, _)| *end < block) {
        *end = through;
        return Ok(slot.clone());
    }
    let value = allocate()?;
    slots.push((through, value.clone()));
    Ok(value)
}

pub(in crate::programs::decoder) fn layout<T: Clone, E: From<String> + From<&'static str>>(
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    class: RowClass,
    act: Element,
    mut allocate: impl FnMut(Element, &[u64]) -> Result<T, E>,
    reshape: impl Fn(&T, &[u64]) -> Result<T, String>,
) -> Result<HashMap<usize, PickedScratch<T>>, E> {
    let mut last_read = HashMap::new();
    for block in 0..plan.blocks().len() {
        if let Some(picked) = binding(plan, block) {
            if let Some(read) = dependency(decoder, block, picked)? {
                last_read.insert(read, block);
            }
        }
    }
    let m = class.rows() as u64;
    let mut by_shape = HashMap::new();
    let mut result = HashMap::new();
    for (block, layer) in plan.blocks().iter().enumerate() {
        let MixerProgramSlot::Attention(attention) = layer.mixer() else {
            continue;
        };
        let Some(dims) = picked_dims(plan, block, decoder.context_limit)? else {
            continue;
        };
        let ix = dims.indexer;
        let mut buffer = |element, shape: &[u64], output: Option<Read>| {
            let through = output
                .and_then(|r| last_read.get(&r).copied())
                .unwrap_or(block);
            let slots = by_shape.entry((element, shape.to_vec())).or_default();
            reserve(slots, block, through, || allocate(element, shape))
        };
        let query_width = ix
            .heads
            .checked_mul(ix.width)
            .ok_or("picked query width overflow")?;
        let query_2d = buffer(act, &[m, query_width], None)?;
        let query_3d = reshape(&query_2d, &[m, ix.heads, ix.width])?;
        let head_weights = ix
            .head_weights
            .map(|_| buffer(act, &[m, ix.heads], None))
            .transpose()?;
        let producer = if let Some(PickedBinding::Own(owner)) = attention.picked {
            let projection = [m, attention.shape.widths.width];
            Some(PooledScratch {
                u: buffer(Element::f32(), &projection, None)?,
                g: owner
                    .gate
                    .map(|_| buffer(Element::f32(), &projection, None))
                    .transpose()?,
                latent: buffer(Element::f32(), &projection, None)?,
                latent_rows: buffer(Element::i32(), &[m], None)?,
                latent_coordinates: buffer(Element::i32(), &[m, 4], None)?,
                key: buffer(act, &[m, ix.width], None)?,
            })
        } else {
            None
        };
        let (tile_rows, _chunks) = tile_geometry(&dims, class, act);
        let scores = buffer(Element::f32(), &[tile_rows, dims.scores], None)?;
        let picks = buffer(Element::i32(), &[m, ix.top], Some(Read::Picks(block)))?;
        let candidates = if let CandidatesBinding::Produce(pool) = ix.candidates {
            let spans = pool
                .blocks
                .checked_add(class.segments() as u64)
                .ok_or("candidate span count overflow")?;
            Some(CandidateScratch {
                scores: buffer(Element::f32(), &[tile_rows, dims.blocks], None)?,
                lists: buffer(Element::u64(), &[tile_rows, 1], None)?,
                blocks: buffer(Element::i32(), &[tile_rows, pool.blocks], None)?,
                pool: buffer(Element::u64(), &[m, spans], Some(Read::Pool(block)))?,
            })
        } else {
            None
        };
        result.insert(
            block,
            PickedScratch {
                query_2d,
                query_3d,
                head_weights,
                scores,
                picks,
                producer,
                candidates,
                tile_rows,
                total_rows: m,
            },
        );
    }
    Ok(result)
}

pub(super) fn slice<T: ActiveView>(
    active: &mut HashMap<usize, PickedScratch<T>>,
    backing: &HashMap<usize, PickedScratch<T>>,
    rows: u64,
    cap: u64,
) -> Result<(), String> {
    let view = |t: &T| slice_leading_rows(t, rows, cap);
    for (&block, s) in backing {
        let dst = active
            .get_mut(&block)
            .expect("same picked layers as capacity");
        let tile_active = rows.min(s.tile_rows);
        let tile_view = |t: &T| slice_leading_rows(t, tile_active, s.tile_rows);
        *dst = PickedScratch {
            query_2d: view(&s.query_2d)?,
            query_3d: view(&s.query_3d)?,
            head_weights: s.head_weights.as_ref().map(view).transpose()?,
            scores: tile_view(&s.scores)?,
            picks: view(&s.picks)?,
            producer: s
                .producer
                .as_ref()
                .map(|p| {
                    Ok::<_, String>(PooledScratch {
                        u: view(&p.u)?,
                        g: p.g.as_ref().map(view).transpose()?,
                        latent: view(&p.latent)?,
                        latent_rows: view(&p.latent_rows)?,
                        latent_coordinates: view(&p.latent_coordinates)?,
                        key: view(&p.key)?,
                    })
                })
                .transpose()?,
            candidates: s
                .candidates
                .as_ref()
                .map(|c| {
                    Ok::<_, String>(CandidateScratch {
                        scores: tile_view(&c.scores)?,
                        lists: tile_view(&c.lists)?,
                        blocks: tile_view(&c.blocks)?,
                        pool: view(&c.pool)?,
                    })
                })
                .transpose()?,
            tile_rows: s.tile_rows,
            total_rows: s.total_rows,
        };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picked_slots_match_active_history_and_reject_a_short_class() {
        use crate::operators::attention::tests::selected;
        use crate::{
            ComponentSelection, ExecutionPath, ModelLoadPlan, PlannedMethod, resident_layout,
        };
        use workload::Shape;
        let (definition, manifest) = selected::compressed(selected::SMALL_POOL);
        let plan = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            resident_layout(ExecutionPath::Native, seismic::BackendName::Cpu),
            PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
        )
        .unwrap()
        .program_plan(&definition, magnitude_state::KvCodec::Dense)
        .unwrap();
        let target = plan.target();
        let class = RowClass::from_shape(8, 3);
        let mut tables = [
            DomainTablePack::with_capacity(0, 1),
            DomainTablePack::with_capacity(1, 1),
        ];
        tables[1].push_row(0, &[[0, 1], [3, 5], [7, 9]], [0, 1]);
        admit_spans(target, class, &tables).unwrap();
        assert!(admit_spans(target, RowClass::from_shape(8, 2), &tables).is_err());
        let backing = layout(
            &definition.decoder,
            target,
            class,
            Element::bf16(),
            |_, shape| Ok::<_, String>(Shape(shape.to_vec())),
            storage::ScratchView::reshape,
        )
        .unwrap();
        let mut active = backing.clone();
        slice(&mut active, &backing, 5, 8).unwrap();
        let candidates = active[&0].candidates.as_ref().unwrap();
        assert_eq!(candidates.pool.0, [5, 5]);
        assert_eq!(candidates.lists.0, [5, 1]);
        assert_eq!(
            candidates.scores.0,
            [5, definition.decoder.context_limit.div_ceil(2)]
        );
        assert_eq!(active[&1].scores.0, [5, 4]);
        assert_eq!(active[&1].picks.0, [5, 2]);
        assert!(active[&1].producer.is_none());
        assert!(active[&1].candidates.is_none());
        slice(&mut active, &backing, 8, 8).unwrap();
        assert_eq!(active, backing);
    }

    #[test]
    fn picked_slots_survive_through_the_last_reader() {
        let mut slots = Vec::new();
        let a = reserve::<_, std::convert::Infallible>(&mut slots, 0, 3, || Ok(1)).unwrap();
        let b = reserve::<_, std::convert::Infallible>(&mut slots, 1, 1, || Ok(2)).unwrap();
        assert_ne!(a, b);
        assert_eq!(reserve::<_, std::convert::Infallible>(&mut slots, 3, 5, || panic!()).unwrap(), b);
        assert_eq!(reserve::<_, std::convert::Infallible>(&mut slots, 4, 4, || panic!()).unwrap(), a);
    }

    #[test]
    fn row_tiling_bounds_1m_deepseek_sparse_indexer_and_preserves_decode_and_partial_slices() {
        use crate::operators::attention::tests::selected;
        use crate::programs::decoder::builder::{SelectionMode, build_target_step_graph_with_specs};
        use crate::{
            ComponentSelection, ExecutionPath, ModelLoadPlan, PlannedMethod, resident_layout,
        };
        use workload::Shape;

        const ONE_M: u64 = 1_048_576;
        const TWO_GIB: u64 = 2 * (1 << 30);

        // Alignment math: 256 B alignment for odd-R u64 spans/pool requires 32 rows.
        assert_eq!(aligned_row_step(8), 32);
        assert_eq!(aligned_row_step(16), 16);
        assert_eq!(aligned_row_step(2048), 1);
        assert_eq!(pooled_align_rows(512, 32, 2, true), 32);

        // Parameterized budget: 1M context fits in 32-row tiles under 128 MiB,
        // 64-row tiles under 256 MiB, and remains untiled for decode (M <= 16)
        // or short context (<= 64K at M = 512).
        assert_eq!(indexer_row_tile(1, ONE_M, 32), 1);
        assert_eq!(indexer_row_tile(16, ONE_M, 32), 16);
        assert_eq!(indexer_row_tile(512, 32_768, 32), 512);
        assert_eq!(indexer_row_tile(512, 65_536, 32), 512);
        assert_eq!(indexer_row_tile(512, ONE_M, 32), 32);
        assert_eq!(indexer_row_tile(2048, ONE_M, 32), 32);
        assert_eq!(indexer_row_tile_for_budget(512, ONE_M, 32, 256 << 20), 64);

        let (mut definition, manifest) = selected::compressed(selected::SMALL_POOL);
        definition.decoder.context_limit = ONE_M;
        let plan = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            resident_layout(ExecutionPath::Native, seismic::BackendName::Cpu),
            PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
        )
        .unwrap()
        .program_plan(&definition, magnitude_state::KvCodec::Dense)
        .unwrap();
        let target = plan.target();

        // Decode stays untiled (1 chunk).
        let decode_class = RowClass::Decode { segments: 1 };
        let decode_layout = layout(
            &definition.decoder,
            target,
            decode_class,
            Element::bf16(),
            |_, shape| Ok::<_, String>(Shape(shape.to_vec())),
            storage::ScratchView::reshape,
        )
        .unwrap();
        assert_eq!(decode_layout[&0].chunks(), 1);
        assert_eq!(decode_layout[&0].scores.0, [1, ONE_M]);

        // 1M prefill (M = 512) row-tiles Block 0's scores & candidate scratch to 32 rows (128 MiB),
        // keeping picks & pool at full M = 512, well below 2 GiB max_allocation_bytes.
        let prefill_class = RowClass::Prefill {
            rows: 512,
            segments: 3,
        };
        let mut alloc_bytes = Vec::new();
        let prefill_layout = layout(
            &definition.decoder,
            target,
            prefill_class,
            Element::bf16(),
            |elem, shape| {
                let (bytes, _) = Tensor::canonical_layout(elem, shape).map_err(|e| e.to_string())?;
                alloc_bytes.push(bytes);
                Ok::<_, String>(Shape(shape.to_vec()))
            },
            storage::ScratchView::reshape,
        )
        .unwrap();
        let b0 = &prefill_layout[&0];
        assert_eq!(b0.tile_rows, 32);
        assert_eq!(b0.total_rows, 512);
        assert_eq!(b0.chunks(), 16);
        assert_eq!(b0.scores.0, [32, ONE_M]);
        assert_eq!(b0.picks.0[0], 512);
        let c0 = b0.candidates.as_ref().expect("block 0 produces candidate pool");
        assert_eq!(c0.scores.0[0], 32);
        assert_eq!(c0.lists.0, [32, 1]);
        assert_eq!(c0.blocks.0[0], 32);
        assert_eq!(c0.pool.0[0], 512);
        let largest = alloc_bytes.iter().copied().max().unwrap();
        let total: u64 = alloc_bytes.iter().copied().sum();
        assert_eq!(largest, 128 << 20, "scores tile must cap at 128 MiB");
        assert!(
            total < 256 << 20 && largest < TWO_GIB,
            "tiled 1M sparse-indexer workspace ({total} B, max {largest} B) must stay far below 2 GiB"
        );
        // Restricted Block 1 stays untiled (scores over small pool).
        assert_eq!(prefill_layout[&1].chunks(), 1);

        // Partial active_rows slicing: active = 100 > tile_rows (32) keeps scores at 32 rows;
        // active = 12 < tile_rows (32) slices scores to 12 rows.
        let mut active = prefill_layout.clone();
        slice(&mut active, &prefill_layout, 100, 512).unwrap();
        assert_eq!(active[&0].picks.0[0], 100);
        assert_eq!(active[&0].candidates.as_ref().unwrap().pool.0[0], 100);
        assert_eq!(active[&0].scores.0, [32, ONE_M]);
        assert_eq!(active[&0].candidates.as_ref().unwrap().scores.0[0], 32);
        slice(&mut active, &prefill_layout, 12, 512).unwrap();
        assert_eq!(active[&0].picks.0[0], 12);
        assert_eq!(active[&0].scores.0, [12, ONE_M]);
        assert_eq!(active[&0].candidates.as_ref().unwrap().scores.0[0], 12);

        // Pure-host step graph + region specs build cleanly for the 16-chunk tiled 1M prefill class.
        let (graph, _scratch, step_layout) = build_target_step_graph_with_specs(
            seismic::DeviceId(0),
            &definition.decoder,
            target,
            None,
            prefill_class,
            Demand::SELECT,
            SelectionMode::default_for(target, prefill_class, Demand::SELECT),
            0,
            &[],
            false,
        )
        .expect("tiled 1M sparse-indexer step graph must build purely on host");
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            resident_layout(ExecutionPath::Native, seismic::BackendName::Cpu),
            PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
        )
        .unwrap();
        let regions = build_target_region_specs(
            &definition.decoder,
            target,
            RegionWeights::Planned(&load),
            &step_layout,
            &crate::ResolvedNumericalProfile::standard().contract(),
            false,
            graph.nodes().len(),
            None,
        )
        .expect("tiled 1M sparse-indexer region specs must register every chunk node");
        assert_eq!(regions.entry_specs.len(), graph.nodes().len());
    }
}
