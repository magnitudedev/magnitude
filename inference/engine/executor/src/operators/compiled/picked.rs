//! The second history source. Its keys belong to the row producer, while
//! picks belong to the most recent indexer named by the consuming block.

use super::*;
use crate::planning::{CandidatesBinding, PickedBinding};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickedScratch<T> {
    /// Two views of one allocation, with one logical scratch ID.
    pub query_2d: T,
    pub query_3d: T,
    pub head_weights: Option<T>,
    pub scores: T,
    pub picks: T,
    pub producer: Option<PooledScratch<T>>,
    pub candidates: Option<CandidateScratch<T>>,
    /// Leading-row tile extent for `scores` and temporary `candidates` buffers
    /// (`<= total_rows`; equal to `total_rows` when untiled).
    pub tile_rows: u64,
    /// Total padded rows of the step class (`class.rows()`).
    pub total_rows: u64,
}

impl<T> PickedScratch<T> {
    /// Number of sequential row-tile chunks emitted for `scores -> topk`
    /// (and `candidate_blocks -> block_topk -> candidate_rows` when producing).
    pub fn chunks(&self) -> u32 {
        if self.total_rows == 0 || self.tile_rows >= self.total_rows {
            1
        } else {
            u32::try_from(self.total_rows.div_ceil(self.tile_rows))
                .expect("picked tile chunk count exceeds u32")
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PooledScratch<T> {
    pub u: T,
    pub g: Option<T>,
    pub latent: T,
    pub latent_rows: T,
    pub latent_coordinates: T,
    pub key: T,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandidateScratch<T> {
    pub scores: T,
    pub lists: T,
    pub blocks: T,
    pub pool: T,
}

pub enum PickedPoolSpec {
    Identity(entries::pool_identity::Spec),
    Rows(entries::pool_rows::Spec),
}

pub struct PickedOwnerSpecs {
    pub project: entries::attention_project::Spec,
    pub pool: PickedPoolSpec,
    pub key_project: entries::attention_project::Spec,
    pub keys: entries::indexer_keys::Spec,
}

pub struct CandidateSpecs {
    pub blocks: entries::candidate_blocks::Spec,
    pub topk: entries::rows_topk::Spec,
    pub rows: entries::candidate_rows::Spec,
}

pub struct PickedSpecs {
    pub query: entries::attention_project::Spec,
    pub heads: Option<entries::attention_project::Spec>,
    pub own: Option<PickedOwnerSpecs>,
    pub score: entries::indexer_score::Spec,
    pub topk: entries::rows_topk::Spec,
    pub candidates: Option<CandidateSpecs>,
}

/// Reuse has no local kernels. Reindex shares the earlier owner's row and
/// key planes, and may score only the spans produced by a candidate pool.
pub fn picked_specs(
    binding: &AttentionBinding,
    has_input_norm: bool,
    precision: PrecisionContract,
) -> Result<Option<PickedSpecs>, &'static str> {
    let Some(picked) = binding.picked else {
        return Ok(None);
    };
    let Some(indexer) = picked.indexer() else {
        return Ok(None);
    };
    let rank = binding
        .low_rank_query
        .ok_or("a picked query requires a low-rank query")?;
    let project = |norm, q, g| {
        projection_pair_spec(
            binding,
            norm,
            ProjectionPair::Scaled(q, g),
            precision.clone(),
        )
        .expect("a picked projection has at least one weight")
    };
    let mut query = project(true, Some(indexer.query), None);
    query.nw = rank.norm;
    let heads = indexer
        .head_weights
        .map(|w| project(has_input_norm, Some(w), None));
    let form = &binding.shape.form;
    let own = if let PickedBinding::Own(rows) = picked {
        // Gate and token products share x. Both reach the pool in F32.
        let mut tokens = project(has_input_norm, rows.gate, Some(rows.projection));
        tokens.y = Element::f32();
        let pool = if rows.rate == 1 {
            use entries::pool_identity::*;
            PickedPoolSpec::Identity(Spec {
                norm: PoolNorm::Pooled,
                layout: if form.rotary_adjacent {
                    RotaryLayout::Adjacent
                } else {
                    RotaryLayout::HalfSplit
                },
                placement: if form.rotary_trailing {
                    RotaryPlacement::Trailing
                } else {
                    RotaryPlacement::Leading
                },
                round_in_act: rows.rounding.rounds(),
                a: binding.activation,
                y: binding.activation,
                has_bias: false,
                precision: precision.clone(),
            })
        } else {
            use entries::pool_rows::*;
            PickedPoolSpec::Rows(Spec {
                rate: u32::try_from(rows.rate).map_err(|_| "pooling rate exceeds u32")?,
                mode: if rows.gate.is_some() {
                    PoolMode::SoftmaxGated
                } else {
                    PoolMode::Mean
                },
                norm: PoolNorm::Pooled,
                layout: if form.rotary_adjacent {
                    RotaryLayout::Adjacent
                } else {
                    RotaryLayout::HalfSplit
                },
                placement: if form.rotary_trailing {
                    RotaryPlacement::Trailing
                } else {
                    RotaryPlacement::Leading
                },
                round_in_act: rows.rounding.rounds(),
                a: binding.activation,
                y: binding.activation,
                has_g: rows.gate.is_some(),
                has_position: false,
                has_bias: false,
                precision: precision.clone(),
            })
        };
        let keys = {
            use entries::indexer_keys::*;
            Spec {
                a: binding.activation,
                layout: if form.rotary_adjacent {
                    RotaryLayout::Adjacent
                } else {
                    RotaryLayout::HalfSplit
                },
                placement: if form.rotary_trailing {
                    RotaryPlacement::Trailing
                } else {
                    RotaryPlacement::Leading
                },
                rounding: indexer.key_rounding.rounds(),
                precision: precision.clone(),
            }
        };
        Some(PickedOwnerSpecs {
            project: tokens,
            pool,
            key_project: project(false, Some(rows.key), None),
            keys,
        })
    } else {
        None
    };
    let topk = |k: u64| {
        Ok::<_, &'static str>(entries::rows_topk::Spec {
            k: u32::try_from(k).map_err(|_| "number of picks exceeds u32")?,
            precision: precision.clone(),
        })
    };
    let candidates = if let CandidatesBinding::Produce(pool) = indexer.candidates {
        let bu = u32::try_from(pool.block_units).map_err(|_| "candidate block size exceeds u32")?;
        Some(CandidateSpecs {
            blocks: entries::candidate_blocks::Spec {
                bu,
                precision: precision.clone(),
            },
            topk: topk(pool.blocks)?,
            rows: entries::candidate_rows::Spec {
                bu,
                k: u32::try_from(pool.top).map_err(|_| "restricted top-k exceeds u32")?,
                precision: precision.clone(),
            },
        })
    } else {
        None
    };
    Ok(Some(PickedSpecs {
        query,
        heads,
        own,
        score: indexer_score_spec(binding, &indexer, precision.clone()),
        topk: topk(indexer.top)?,
        candidates,
    }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickedStageConfig {
    Index {
        scratch: PickedScratch<ScratchSlotId>,
        restrict: Option<ScratchSlotId>,
    },
    Reuse {
        picks: ScratchSlotId,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickedOwnerNodes {
    pub project: StepNodeId,
    pub pool: StepNodeId,
    pub key_project: StepNodeId,
    pub keys: StepNodeId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandidateNodes {
    pub blocks: StepNodeId,
    pub topk: StepNodeId,
    pub rows: StepNodeId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickedChunkNodes {
    pub score: StepNodeId,
    pub topk: StepNodeId,
    pub candidates: Option<CandidateNodes>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickedStageNodes {
    pub query: StepNodeId,
    pub heads: Option<StepNodeId>,
    pub own: Option<PickedOwnerNodes>,
    pub score: StepNodeId,
    pub topk: StepNodeId,
    pub candidates: Option<CandidateNodes>,
}

impl PickedStageNodes {
    /// Node IDs for `chunk` in `0..chunks`, derived from the last chunk's IDs
    /// stored on `self` (guaranteed by construction in [`PickedStageConfig::append`]).
    pub fn chunk_nodes(self, chunk: u32, chunks: u32) -> PickedChunkNodes {
        assert!(
            chunks >= 1 && chunk < chunks,
            "picked chunk index {chunk} out of 0..{chunks}"
        );
        let stride = if self.candidates.is_some() { 5u32 } else { 2u32 };
        let back = (chunks - 1 - chunk) * stride;
        PickedChunkNodes {
            score: StepNodeId(self.score.0 - back),
            topk: StepNodeId(self.topk.0 - back),
            candidates: self.candidates.map(|c| CandidateNodes {
                blocks: StepNodeId(c.blocks.0 - back),
                topk: StepNodeId(c.topk.0 - back),
                rows: StepNodeId(c.rows.0 - back),
            }),
        }
    }
}

impl PickedStageConfig {
    pub(super) fn picks(self) -> ScratchSlotId {
        match self {
            Self::Index { scratch, .. } => scratch.picks,
            Self::Reuse { picks } => picks,
        }
    }

    /// The decoder orders blocks through each attention tail. Its earlier
    /// owners' key planes and persistent picks/pool slots are live across
    /// the intervening blocks. Only local producers add new nodes.
    pub(super) fn append(
        self,
        composer: &mut StepGraphComposer,
        prefix: &str,
        inputs: Vec<StepNodeId>,
        wide: Option<(StepNodeId, ScratchSlotId)>,
    ) -> Result<Option<PickedStageNodes>, StepGraphError> {
        let Self::Index {
            scratch: s,
            restrict,
        } = self
        else {
            return Ok(None);
        };
        let (wide, rank) = wide.expect("an admitted picked indexer takes the low-rank query");
        assert_eq!(
            s.query_2d, s.query_3d,
            "the score reads the projected query"
        );
        let mut add = |name: &str, predecessors: Vec<_>, reads: Vec<_>, writes: Vec<_>| {
            let mut spec = KernelNodeSpec::new(
                format!("{prefix}_picked_{name}"),
                composer.device_id(),
                predecessors,
                NodeWorkloadMetrics::default(),
            );
            spec.scratch_reads = reads;
            spec.scratch_writes = writes
                .into_iter()
                .map(|slot| ScratchWriteSpec {
                    slot,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                })
                .collect();
            composer.add_kernel_node(spec)
        };
        let query = add("query", vec![wide], vec![rank], vec![s.query_2d])?;
        let heads = s
            .head_weights
            .map(|h| add("heads", inputs.clone(), vec![], vec![h]))
            .transpose()?;
        let own = if let Some(p) = s.producer {
            let mut projected = vec![p.u];
            projected.extend(p.g);
            let project = add("project", inputs, vec![], projected.clone())?;
            let pool = add(
                "pool",
                vec![project],
                projected,
                vec![p.latent, p.latent_rows, p.latent_coordinates],
            )?;
            let key_project = add("key_project", vec![pool], vec![p.latent], vec![p.key])?;
            let keys = add(
                "keys",
                vec![key_project],
                vec![p.key, p.latent_rows, p.latent_coordinates],
                vec![],
            )?;
            Some(PickedOwnerNodes {
                project,
                pool,
                key_project,
                keys,
            })
        } else {
            None
        };
        let chunks = s.chunks();
        let stride = if s.candidates.is_some() { 5u32 } else { 2u32 };
        let mut first_score_id = None;
        let mut prev_tail: Vec<StepNodeId> = Vec::new();
        let mut last_score = None;
        let mut last_topk = None;
        let mut last_candidates = None;

        for chunk in 0..chunks {
            let tag = |name: &str| {
                if chunks == 1 {
                    name.to_owned()
                } else {
                    format!("{name}_c{chunk}")
                }
            };
            let mut dependencies = vec![query];
            dependencies.extend(heads);
            dependencies.extend(own.map(|p| p.keys));
            dependencies.extend(prev_tail.iter().copied());
            let mut reads = vec![s.query_3d];
            reads.extend(s.head_weights);
            reads.extend(restrict);
            let score = add(&tag("score"), dependencies, reads, vec![s.scores])?;
            let base_id = *first_score_id.get_or_insert(score.0);
            assert_eq!(
                score.0,
                base_id + chunk * stride,
                "picked chunk score node id stride violated"
            );
            let mut ranked = vec![s.scores];
            ranked.extend(restrict);
            let topk = add(&tag("topk"), vec![score], ranked, vec![s.picks])?;
            assert_eq!(topk.0, score.0 + 1, "picked chunk topk node id stride violated");
            // Block ranking and unit ranking independently read the original
            // scores. candidate_rows needs the picked blocks and original spans.
            let candidates = if let Some(c) = s.candidates {
                let blocks = add(
                    &tag("blocks"),
                    vec![score],
                    vec![s.scores],
                    vec![c.scores, c.lists],
                )?;
                assert_eq!(blocks.0, score.0 + 2, "picked chunk blocks node id stride violated");
                let block_topk = add(
                    &tag("block_topk"),
                    vec![blocks],
                    vec![c.scores, c.lists],
                    vec![c.blocks],
                )?;
                assert_eq!(
                    block_topk.0,
                    score.0 + 3,
                    "picked chunk block_topk node id stride violated"
                );
                let rows = add(&tag("rows"), vec![block_topk], vec![c.blocks], vec![c.pool])?;
                assert_eq!(rows.0, score.0 + 4, "picked chunk rows node id stride violated");
                Some(CandidateNodes {
                    blocks,
                    topk: block_topk,
                    rows,
                })
            } else {
                None
            };
            prev_tail.clear();
            prev_tail.push(topk);
            if let Some(c) = candidates {
                prev_tail.push(c.rows);
            }
            last_score = Some(score);
            last_topk = Some(topk);
            last_candidates = candidates;
        }
        Ok(Some(PickedStageNodes {
            query,
            heads,
            own,
            score: last_score.expect("at least one picked chunk"),
            topk: last_topk.expect("at least one picked chunk"),
            candidates: last_candidates,
        }))
    }
}
