//! Vocab-sharded readout, zero-traffic grammar bitmask slicing, exact
//! online-softmax / top-k reduction on rank 0, and certified progressive
//! readout merge.
//!
//! Because every rank's vocabulary slice `[v_start, v_end)` is aligned to
//! `VOCAB_BITMASK_ALIGN` (`32`), the host grammar bitmask `&[u32]` of length
//! `ceil(V / 32)` slices contiguously into `[v_start / 32 .. ceil(v_end / 32)]`
//! with **zero cross-GPU grammar traffic**.
//!
//! Each rank computes a compact [`LocalLogitSummary`] (< 1 KB: `max_logit`,
//! `sum_exp`, and local top-k candidates) over its local shard and sends only
//! that summary to rank 0, which combines all ranks via exact online softmax
//! to match unsharded logits, greedy argmax, top-k/top-p sampling, and
//! certified progressive readout.

use crate::mesh::plan::VocabShard;
use magnitude_cost_model::VOCAB_BITMASK_ALIGN;

/// Contiguous slice of the host grammar bitmask `[ceil(V / 32)]` for one rank.
#[derive(Clone, Copy, Debug)]
pub struct GrammarMaskSlice<'a> {
    pub v_start: u64,
    pub v_end: u64,
    pub words: &'a [u32],
}

impl<'a> GrammarMaskSlice<'a> {
    /// Slice the full host grammar bitmask `&[u32]` for `shard` with zero
    /// allocation and zero cross-GPU communication.
    pub fn slice_for(full_mask: &'a [u32], shard: &VocabShard) -> Result<Self, String> {
        if !shard.range.start.is_multiple_of(VOCAB_BITMASK_ALIGN) {
            return Err(format!(
                "vocab shard start {} is not aligned to {VOCAB_BITMASK_ALIGN}",
                shard.range.start
            ));
        }
        let (start_word, end_word) = shard.grammar_word_range();
        if end_word > full_mask.len() {
            return Err(format!(
                "grammar mask len {} too short for shard words [{start_word}..{end_word})",
                full_mask.len()
            ));
        }
        Ok(Self {
            v_start: shard.range.start,
            v_end: shard.range.end,
            words: &full_mask[start_word..end_word],
        })
    }

    /// True iff `local_index` (`0 .. v_end - v_start`) is permitted by the
    /// grammar bitmask.
    #[inline]
    pub fn is_allowed(&self, local_index: usize) -> bool {
        let word = local_index / 32;
        let bit = local_index % 32;
        self.words
            .get(word)
            .is_some_and(|&w| ((w >> bit) & 1) != 0)
    }

    /// Apply this grammar mask slice in place to a rank's local logits, setting
    /// disallowed tokens to `f32::NEG_INFINITY`.
    pub fn mask_logits_in_place(&self, local_logits: &mut [f32]) -> Result<(), String> {
        let expected = (self.v_end - self.v_start) as usize;
        if local_logits.len() != expected {
            return Err(format!(
                "local logits len {} != shard width {expected}",
                local_logits.len()
            ));
        }
        for (i, logit) in local_logits.iter_mut().enumerate() {
            if !self.is_allowed(i) {
                *logit = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }
}

/// One candidate `(global_token_id, logit)` in a compact per-rank summary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogitCandidate {
    pub token_id: u32,
    pub logit: f32,
}

/// Compact per-rank logit summary (< 1 KB for typical `top_k <= 64`) sent to
/// rank 0 for exact global reduction.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalLogitSummary {
    pub rank: usize,
    pub v_start: u64,
    pub v_end: u64,
    /// Maximum masked logit on this rank (`-inf` if all tokens masked).
    pub max_logit: f32,
    /// `sum_{v in shard} exp((logit[v] - max_logit) / temperature)` (`0.0` if
    /// all tokens masked).
    pub sum_exp: f64,
    /// Local top-k candidates sorted descending by `logit` (tie-break by
    /// ascending `token_id`).
    pub top_k: Vec<LogitCandidate>,
}

impl LocalLogitSummary {
    /// Summarize one rank's local masked logits for `temperature > 0` and
    /// `top_k` candidates.
    pub fn from_local_logits(
        rank: usize,
        shard: &VocabShard,
        local_logits: &[f32],
        temperature: f32,
        top_k: usize,
    ) -> Result<Self, String> {
        let width = (shard.range.end - shard.range.start) as usize;
        if local_logits.len() != width {
            return Err(format!(
                "rank {rank} local logits len {} != shard width {width}",
                local_logits.len()
            ));
        }
        let inv_temp = if temperature > 0.0 {
            1.0 / f64::from(temperature)
        } else {
            1.0
        };
        let mut max_logit = f32::NEG_INFINITY;
        for &l in local_logits {
            if l > max_logit {
                max_logit = l;
            }
        }
        let sum_exp = if max_logit.is_finite() {
            local_logits.iter().fold(0.0f64, |acc, &l| {
                if l.is_finite() {
                    acc + ((f64::from(l) - f64::from(max_logit)) * inv_temp).exp()
                } else {
                    acc
                }
            })
        } else {
            0.0
        };
        let k = top_k.max(1).min(local_logits.len());
        let mut candidates: Vec<LogitCandidate> = local_logits
            .iter()
            .enumerate()
            .filter(|(_, &l)| l.is_finite())
            .map(|(i, &logit)| LogitCandidate {
                token_id: (shard.range.start + i as u64) as u32,
                logit,
            })
            .collect();
        candidates.sort_by(|a, b| {
            b.logit
                .total_cmp(&a.logit)
                .then_with(|| a.token_id.cmp(&b.token_id))
        });
        candidates.truncate(k);
        Ok(Self {
            rank,
            v_start: shard.range.start,
            v_end: shard.range.end,
            max_logit,
            sum_exp,
            top_k: candidates,
        })
    }

    /// Serialized wire footprint in bytes (confirming < 1 KB for `top_k <= 64`).
    pub fn wire_bytes(&self) -> usize {
        // max_logit (4) + sum_exp (8) + top_k * (token_id: 4 + logit: 4)
        12 + self.top_k.len() * 8
    }
}

/// Exact global reduction across all ranks' [`LocalLogitSummary`] values on
/// rank 0.
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalLogitReduction {
    pub global_max: f32,
    pub global_sum_exp: f64,
    pub top_k: Vec<LogitCandidate>,
}

impl GlobalLogitReduction {
    /// Combine per-rank summaries via exact online softmax:
    /// `global_max = max_r(max_r)`
    /// `global_sum_exp = sum_r(sum_exp_r * exp((max_r - global_max) / temperature))`.
    pub fn reduce(
        summaries: &[LocalLogitSummary],
        temperature: f32,
        top_k: usize,
    ) -> Result<Self, String> {
        if summaries.is_empty() {
            return Err("GlobalLogitReduction requires at least one rank summary".into());
        }
        let inv_temp = if temperature > 0.0 {
            1.0 / f64::from(temperature)
        } else {
            1.0
        };
        let global_max = summaries
            .iter()
            .map(|s| s.max_logit)
            .fold(f32::NEG_INFINITY, f32::max);
        let global_sum_exp = if global_max.is_finite() {
            summaries.iter().fold(0.0f64, |acc, s| {
                if s.max_logit.is_finite() && s.sum_exp > 0.0 {
                    acc + s.sum_exp
                        * ((f64::from(s.max_logit) - f64::from(global_max)) * inv_temp).exp()
                } else {
                    acc
                }
            })
        } else {
            0.0
        };
        let mut merged: Vec<LogitCandidate> = summaries
            .iter()
            .flat_map(|s| s.top_k.iter().copied())
            .collect();
        merged.sort_by(|a, b| {
            b.logit
                .total_cmp(&a.logit)
                .then_with(|| a.token_id.cmp(&b.token_id))
        });
        merged.truncate(top_k.max(1));
        Ok(Self {
            global_max,
            global_sum_exp,
            top_k: merged,
        })
    }

    /// Exact global greedy argmax token ID (deterministic tie-break by lowest
    /// `token_id`).
    pub fn argmax_token(&self) -> Option<u32> {
        self.top_k.first().map(|c| c.token_id)
    }

    /// Exact global probability of `candidate` under `temperature`.
    pub fn probability_of(&self, candidate: LogitCandidate, temperature: f32) -> f64 {
        if !self.global_max.is_finite() || self.global_sum_exp <= 0.0 {
            return 0.0;
        }
        let inv_temp = if temperature > 0.0 {
            1.0 / f64::from(temperature)
        } else {
            1.0
        };
        ((f64::from(candidate.logit) - f64::from(self.global_max)) * inv_temp).exp()
            / self.global_sum_exp
    }
}

/// Per-rank certified progressive readout result over one N-sliced vocab shard.
#[derive(Clone, Debug, PartialEq)]
pub struct ProgressiveShardCertification {
    pub rank: usize,
    /// Exact logits for tokens that survived progressive refinement on this
    /// rank (`exact_candidates` contains every token whose upper bound could
    /// exceed the rank's local cutoff).
    pub exact_candidates: Vec<LogitCandidate>,
    /// Certified upper bound on every pruned (non-refined) token in this rank's
    /// shard.
    pub pruned_upper_bound: f32,
}

/// Merge certified progressive readout shards on rank 0, verifying that the
/// global top-1 (or top-k) token strictly exceeds every rank's pruned upper
/// bound (exact certification invariant).
pub fn merge_certified_progressive(
    shards: &[ProgressiveShardCertification],
) -> Result<LogitCandidate, String> {
    if shards.is_empty() {
        return Err("certified progressive merge requires at least one shard".into());
    }
    let global_pruned_upper = shards
        .iter()
        .map(|s| s.pruned_upper_bound)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut best: Option<LogitCandidate> = None;
    for shard in shards {
        for &cand in &shard.exact_candidates {
            best = Some(match best {
                None => cand,
                Some(cur) => {
                    if cand.logit > cur.logit
                        || (cand.logit == cur.logit && cand.token_id < cur.token_id)
                    {
                        cand
                    } else {
                        cur
                    }
                }
            });
        }
    }
    let winner = best.ok_or("no exact candidates produced by progressive readout")?;
    if winner.logit < global_pruned_upper {
        return Err(format!(
            "progressive readout certification violated: winner logit {} < global pruned upper bound {}",
            winner.logit, global_pruned_upper
        ));
    }
    Ok(winner)
}
