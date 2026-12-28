//! CPU decision on a bounded, certified sample of vocabulary shards.
use super::*;
use magnitude_executor::mesh::compact::{CompactRow, Consumer, SampleLayout};

// The full sampler preserves temperature=1 after reciprocal rounding.
fn temper(v: f32, temperature: f32) -> f32 {
    if 1.0 / temperature == 1.0 {
        v
    } else {
        v / temperature
    }
}

struct Candidates {
    kept: Vec<(u32, f32)>,
    maximum: f32,
    ceiling: f32,
    missing: usize,
    k: usize,
}

/// Apply the same penalties, temperature and mask to known scores and a
/// conservative upper bound to every score that stayed on the device.
fn candidates(row: &CompactRow, spec: &SelectSpec) -> Option<Candidates> {
    let shape = spec.shaping;
    // For a fixed count the repetition transform is monotone. Even a
    // negative penalty (a boost) cannot raise any hidden logit past the
    // worst count applied to the largest omission. No history is sent to
    // the GPU. Its proof remains reusable across requests and round slots.
    let mut limit = row.omitted;
    let mut counts = Vec::new();
    if shape.uses_history() {
        let mut recent: Vec<_> = spec
            .history
            .as_deref()
            .unwrap_or_default()
            .iter()
            .filter_map(|&t| u32::try_from(t).ok())
            .collect();
        recent.sort_unstable();
        for group in recent.chunk_by(|a, b| a == b) {
            if !(shape.frequency_penalty * group.len() as f32).is_finite() {
                return None;
            }
            limit = limit.max(penalized(row.omitted, group.len(), &shape));
            counts.push((group[0], group.len()));
        }
    }
    let ceiling = temper(limit, shape.temperature);
    if ceiling.is_nan() || ceiling == f32::INFINITY {
        return None;
    }
    let mut kept = Vec::with_capacity(row.candidates.len());
    let mut maximum = f32::NEG_INFINITY;
    for &(id, raw) in &row.candidates {
        let raw = if !counts.is_empty() {
            match counts.binary_search_by_key(&id, |c| c.0) {
                Ok(i) => penalized(raw, counts[i].1, &shape),
                Err(_) => raw,
            }
        } else {
            raw
        };
        let v = temper(raw, shape.temperature);
        if v.is_nan() || v == f32::INFINITY {
            return None;
        }
        if !v.is_finite()
            || spec.mask.as_ref().is_some_and(|m| {
                m.get((id / 32) as usize).copied().unwrap_or(0) & (1u32 << (id % 32)) == 0
            })
        {
            continue;
        }
        maximum = maximum.max(v);
        kept.push((id, v));
    }
    Some(Candidates {
        kept,
        maximum,
        ceiling,
        missing: row.missing,
        k: shape.top_k as usize,
    })
}

/// Narrow the support only when no unseen score can pass the cutoff.
/// Preserve every tie, including those created by temperature rounding.
fn filtered(row: &CompactRow, spec: &SelectSpec) -> Option<Candidates> {
    let shape = spec.shaping;
    let Candidates {
        mut kept,
        maximum,
        mut ceiling,
        mut missing,
        mut k,
    } = candidates(row, spec)?;
    // If even the entire mask fits under k, the top-k filter cannot
    // remove a finite eligible score. Only unseen set bits can contribute
    // unknown mass. Stop counting as soon as the mask is too wide.
    if let Some(rest) = spec
        .mask
        .as_deref()
        .filter(|_| k != 0 && kept.len() <= k && row.tail.is_none())
        .and_then(|mask| {
            mask.iter()
                .try_fold(k, |left, word| left.checked_sub(word.count_ones() as usize))
        })
    {
        missing = missing.min((k - rest).checked_sub(kept.len())?);
        if missing == 0 {
            ceiling = f32::NEG_INFINITY;
        }
        k = 0;
    }
    if !maximum.is_finite() || maximum <= ceiling {
        return None;
    }

    if k > 0 && k <= kept.len() {
        let (_, &mut (_, kth), _) = kept.select_nth_unstable_by(k - 1, |a, b| {
            finite_ordered_key(b.1).cmp(&finite_ordered_key(a.1))
        });
        if ceiling < kth {
            kept.retain(|&(_, v)| v >= kth);
            ceiling = f32::NEG_INFINITY;
        }
    }
    // A wide top-k is sometimes uncertain but all its uncertain places
    // are outside the nucleus. Prove that case with the tail intervals too.
    if k > 0
        && ceiling.is_finite()
        && (row.tail.is_none() || shape.top_p == 1.0 || shape.uses_history())
    {
        return None;
    }
    if shape.min_p > 0.0 {
        if (ceiling - maximum).exp() < shape.min_p {
            ceiling = f32::NEG_INFINITY;
        }
        kept.retain(|&(_, v)| (v - maximum).exp() >= shape.min_p);
    }
    Some(Candidates {
        kept,
        maximum,
        ceiling,
        missing,
        k,
    })
}

/// Return a draw only when all tokens capable of changing it are present.
/// Masked omissions are conservatively counted as available. A strict cutoff
/// is essential: top-k retains *every* tie, even after temperature rounding.
fn choose(row: &CompactRow, spec: &SelectSpec) -> Option<TokenId> {
    let shape = spec.shaping.validate().ok()?;
    if (shape.uses_history() && shape.top_k == 0)
        || shape.temperature <= 0.0
        || !matches!(spec.sampling, Sampling::Categorical)
    {
        return None;
    }
    let Candidates {
        mut kept,
        maximum,
        ceiling,
        missing,
        k,
    } = filtered(row, spec)?;
    let draw = selection_draw(spec);
    let mut best = None;
    let mut best_score = f32::NEG_INFINITY;
    if shape.top_p == 1.0 {
        for (id, v) in kept {
            let z = gumbel_score(v, id, &draw);
            if z > best_score || (z == best_score && best.is_none_or(|TokenId(prev)| id < prev)) {
                best = Some(TokenId(id));
                best_score = z;
            }
        }
        // Even the largest possible Gumbel must lose to this draw.
        return (ceiling + MAX_GUMBEL_NOISE < best_score)
            .then_some(best)
            .flatten();
    }
    let total: u64 = kept.iter().map(|&(_, v)| mass_from_diff(v - maximum)).sum();
    // Bound the *same* integer masses used by the full sampler. Counts
    // in the ordered tail intervals refer to raw logits before masking,
    // temperature and min-p. A mask may remove the entire hidden tail.
    let (mut lower, mut upper) = (total, total);
    if ceiling.is_finite() {
        if let Some(bins) = &row.tail {
            // If k is active here, fewer than k known scores beat the
            // ceiling. Only that prefix is definitely retained by top-k.
            // Treat the rest (and every hidden token) as optional.
            if k > 0 {
                lower = kept
                    .iter()
                    .filter(|(_, v)| *v > ceiling)
                    .map(|&(_, v)| mass_from_diff(v - maximum))
                    .sum();
            }
            let mass = |raw| {
                let diff = temper(raw, shape.temperature) - maximum;
                if shape.min_p > 0. && diff.exp() < shape.min_p {
                    0
                } else {
                    mass_from_diff(diff)
                }
            };
            for bin in bins {
                let count = u64::from(bin.count);
                if k == 0 && spec.mask.is_none() {
                    lower = lower.checked_add(mass(bin.low).checked_mul(count)?)?;
                }
                upper = upper.checked_add(mass(bin.high).checked_mul(count)?)?;
            }
        } else {
            upper = upper
                .checked_add(mass_from_diff(ceiling - maximum).checked_mul(missing as u64)?)?;
        }
    }
    // The true integer target lies in [low, high]. Only an identical
    // winner for *every* possible endpoint in this interval is conclusive.
    let low = top_p_target(shape.top_p, lower);
    let high = top_p_target(shape.top_p, upper);
    kept.sort_unstable_by_key(|&(id, v)| (!finite_ordered_key(v), id));
    let mut cumulative = 0u64;
    for (id, v) in kept {
        if v <= ceiling {
            return None;
        }
        let z = gumbel_score(v, id, &draw);
        if z > best_score || (z == best_score && best.is_none_or(|TokenId(prev)| id < prev)) {
            if cumulative >= low {
                return None;
            }
            best = Some(TokenId(id));
            best_score = z;
        }
        cumulative += mass_from_diff(v - maximum);
        if cumulative >= high {
            return best;
        }
    }
    None
}

/// Keep selection on the serving thread, outside any graph. A graph may
/// safely replay with a different seed, mask, sampling policy or prompt.
pub(super) struct Attempt<'a> {
    specs: &'a [SelectSpec],
    selected: Vec<Option<TokenId>>,
}

impl<'a> Attempt<'a> {
    pub(super) fn new(specs: &'a [SelectSpec]) -> Self {
        Self {
            specs,
            selected: Vec::new(),
        }
    }

    pub(super) fn request(&mut self, needs_logits: bool) -> LogitRequest<'_> {
        // A failed attempt can be retried after reclaiming memory.
        self.selected.clear();
        if !needs_logits {
            return LogitRequest::Argmax;
        }
        let eligible = self.specs.iter().all(|s| {
            // Intentionally exhaustive. Each new shaping field must take
            // part in the proof or route the request to the full sampler.
            let magnitude_executor::Shaping {
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty: _,
                presence_penalty: _,
                frequency_penalty: _,
            } = s.shaping;
            // Two ordered shards expose 2 * 64 individual scores. Beyond
            // that, skip the speculative readback and ask for all scores.
            // This is a cost heuristic, never a change to the requested k.
            matches!(s.sampling, Sampling::Categorical)
                && s.shaping.validate().is_ok()
                && temperature > 0.0
                && (!s.shaping.uses_history() || top_k > 0)
                && top_k <= 2 * SampleLayout::ORDERED_HEAD_LEN
                && (top_k > 0 || top_p < 1.0 || min_p > 0.0)
        });
        if !eligible || self.specs.is_empty() {
            return LogitRequest::Scores;
        }
        LogitRequest::Sample(self)
    }

    pub(super) fn selected(&self, index: usize) -> Option<TokenId> {
        self.selected.get(index).copied().flatten()
    }
}

impl Consumer for Attempt<'_> {
    fn layout(&self) -> SampleLayout {
        // A rank can own every token inside the requested cutoff. When
        // that exceeds the short prefix, reuse the ordered graph so the
        // proof can see more candidates and bound the remaining mass.
        if self.specs.iter().any(|s| {
            let k = s.shaping.top_k;
            k > SampleLayout::SHORTLIST_LEN || (k == 0 && s.shaping.top_p < 1.)
        }) {
            SampleLayout::Ordered
        } else {
            SampleLayout::Shortlist
        }
    }

    fn choose(&mut self, rows: &[CompactRow]) -> bool {
        if rows.len() != self.specs.len() {
            return false;
        }
        // If a sibling row needs a full read, still keep the rows already
        // proved here. The original sampler handles every missing decision.
        self.selected.extend(
            self.specs
                .iter()
                .zip(rows)
                .map(|(spec, row)| choose(row, spec)),
        );
        !self.selected.is_empty() && self.selected.iter().all(Option::is_some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_executor::Shaping;

    fn proposal(k: u32, p: f32, seed: u64) -> SelectSpec {
        SelectSpec {
            sampling: Sampling::Categorical,
            seed: (seed << 32) + 421 * seed,
            position: 87 + 319 * seed as usize,
            domain: seed as u32 % 3,
            mask: None,
            history: None,
            shaping: Shaping {
                top_k: k,
                top_p: p,
                ..Shaping::default()
            },
        }
    }

    fn keep(scores: &[f32], ids: &[usize]) -> CompactRow {
        let mut row = CompactRow::default();
        for (i, &x) in scores.iter().enumerate() {
            if ids.contains(&i) {
                row.candidates.push((i as u32, x));
            } else {
                row.omitted = row.omitted.max(x);
                row.missing += 1;
            }
        }
        row.candidates.reverse();
        row
    }

    #[test]
    fn compact_matches_global_draw_ties_cutoffs_and_mask() {
        let mut scores = vec![-19.; 12005];
        let keep_ids = [12004, 110, 8194, 0, 65, 2733, 812, 34, 385, 30, 11, 66, 420];
        for (i, &id) in keep_ids.iter().enumerate() {
            scores[id] = 4. - (i / 2) as f32 * 0.71;
        }
        let row = keep(&scores, &keep_ids);
        for i in 0..96 {
            let mut s = proposal(
                [1, 4, 5, 8, 11][i % 5],
                [1., 0.95, 0.5, 0.01][i % 4],
                (i + 1) as u64,
            );
            s.shaping.temperature = [0.6, 1., 1.4][i % 3];
            if i % 3 == 1 {
                s.shaping.min_p = 0.25;
            }
            if i % 4 == 0 {
                let mut m = vec![u32::MAX; scores.len().div_ceil(32)];
                m[0] &= !1;
                m[3] &= !(1 << 14);
                s.mask = Some(Arc::from(m));
            }
            assert_eq!(
                choose(&row, &s),
                Some(select_token_from_spec_owned(scores.clone(), &s).unwrap()),
                "case {i}"
            );
        }
    }

    #[test]
    fn min_p_without_top_k_respects_the_inclusive_boundary() {
        let scores = [0.0f32, -5.3, -0.75, -9.0, f32::NEG_INFINITY];
        let just_short = keep(&scores, &[0, 2]);
        let included = keep(&scores, &[0, 1, 2]);
        let boundary = scores[1].exp();
        assert!(boundary < 0.005);
        for seed in 0..128 {
            let mut s = proposal(0, 1.0, seed);
            s.shaping.temperature = 1.0;
            s.shaping.min_p = 0.005;
            let expected = select_token_from_spec_owned(scores.to_vec(), &s).unwrap();
            assert_eq!(choose(&just_short, &s), Some(expected));

            // Exactly equal to min_p still competes. The missing logit can
            // no longer be discarded just because of its score.
            s.shaping.min_p = boundary;
            let expected = select_token_from_spec_owned(scores.to_vec(), &s).unwrap();
            assert_eq!(choose(&included, &s), Some(expected));
            if let Some(draw) = choose(&just_short, &s) {
                assert_eq!(draw, expected);
            }
            if seed == 0 {
                assert_eq!(choose(&just_short, &s), None);
            }
        }
    }

    #[test]
    fn small_mask_bounds_omissions_even_when_k_exceeds_known_support() {
        let mut scores = vec![-25.; 67];
        scores[0] = 4.;
        scores[34] = 2.;
        scores[65] = 2.;
        scores[56] = 1.;
        let mut row = keep(&scores, &[34, 65, 0]);
        // A rank with a masked high score can have a looser ceiling than
        // the winning eligible score on another rank.
        row.omitted = 4.;
        for seed in 0..96 {
            let mut s = proposal(20, [0.2, 0.95, 1.][seed as usize % 3], seed);
            s.mask = Some(Arc::from([0, 4, 2]));
            s.shaping.temperature = [0.6, 1., 1.2][seed as usize % 3];
            s.shaping.presence_penalty = 1.5;
            s.history = Some(Arc::from([34, 34, 42]));
            assert_eq!(
                choose(&row, &s),
                Some(select_token_from_spec_owned(scores.clone(), &s).unwrap())
            );
            s.mask = Some(Arc::from([0, 4 | (1 << 24), 2]));
            assert_eq!(choose(&row, &s), None);
            s.mask = Some(Arc::from([0, 1 << 24]));
            assert_eq!(choose(&row, &s), None);
        }
        let row = keep(&scores, &[0, 34, 56, 65]);
        let mut s = proposal(20, 0.95, 8);
        s.mask = Some(Arc::from([0, 4, 3]));
        assert_eq!(
            choose(&row, &s),
            Some(select_token_from_spec_owned(scores.clone(), &s).unwrap())
        );
        s.mask = Some(Arc::from([0, 0, 0]));
        assert_eq!(choose(&row, &s), None);
    }

    #[test]
    fn small_mask_exhaustive_draws_match_with_history_and_ties() {
        let mut proved = 0;
        let mut declined = 0;
        let logits = [3., 1., 1., -1., 0., -3., -15., f32::NEG_INFINITY];
        let row = keep(&logits, &[0, 1, 2, 4]);
        for mask in 0..256 {
            for i in 0..32 {
                let mut spec = proposal([1, 2, 4, 20][i % 4], [1., 0.95, 0.25][i % 3], i as u64);
                spec.mask = Some(Arc::from([mask]));
                spec.shaping.temperature = [0.6, 1., 1.3][i % 3];
                spec.shaping.min_p = [0., 0.005][i % 2];
                spec.shaping.presence_penalty = [1.5, 0., -1.][i % 3];
                spec.history = Some(Arc::from([1, 1, 3, 5]));
                if let Some(id) = choose(&row, &spec) {
                    assert_eq!(
                        id,
                        select_token_from_spec_owned(logits.to_vec(), &spec).unwrap()
                    );
                    proved += 1;
                } else {
                    declined += 1;
                }
            }
        }
        assert!(proved > 100 && declined > 100);
    }

    #[test]
    fn compact_declines_if_an_omission_can_compete() {
        let row = keep(&[1., 2., 3., 1., 0.], &[0, 1, 2]);
        assert_eq!(choose(&row, &proposal(1, 1., 1)), Some(TokenId(2)));
        for spec in [proposal(3, 0.95, 1), proposal(5, 1., 1), proposal(0, 1., 1)] {
            assert_eq!(choose(&row, &spec), None);
        }
        let mut s = proposal(2, 0.95, 1);
        s.mask = Some(Arc::from([1u32]));
        assert_eq!(choose(&row, &s), Some(TokenId(0)));
        s.mask = Some(Arc::from([9u32]));
        assert_eq!(choose(&row, &s), None);
        s.mask = None;
        s.shaping.presence_penalty = 0.8;
        s.shaping.top_k = 0;
        assert_eq!(choose(&row, &s), None);
    }

    #[test]
    fn compact_proves_nucleus_only_when_omissions_cannot_change_draw() {
        use magnitude_executor::mesh::compact::Bin;
        // A single near competitor among 2048 weak tokens. Using the
        // ceiling for all of them would incorrectly force a full readback.
        let mut scores = vec![-17.; 2048];
        scores[..4].copy_from_slice(&[0., -0.5, -2., -4.]);
        let mut row = keep(&scores, &[0, 1, 2]);
        assert_eq!(choose(&row, &proposal(0, 0.95, 10)), None);
        row.tail = Some(vec![
            Bin {
                low: -4.,
                high: -4.,
                count: 1,
            },
            Bin {
                low: -17.,
                high: -16.75,
                count: 2044,
            },
        ]);
        for i in 1..96 {
            let mut s = proposal(0, 0.95, i);
            s.shaping.temperature = [0.6, 1., 1.15][i as usize % 3];
            if i % 6 == 0 {
                s.shaping.min_p = 0.01;
            }
            if i % 8 == 0 {
                let mut m = vec![u32::MAX; scores.len().div_ceil(32)];
                m[0] &= !(1 << 3);
                s.mask = Some(Arc::from(m));
            }
            assert_eq!(
                choose(&row, &s),
                Some(select_token_from_spec_owned(scores.clone(), &s).unwrap()),
                "seed {i}"
            );
        }
        // The global kth value is hidden. The known prefix nevertheless
        // decides this draw, even counting every tail bin in full.
        let s = proposal(4, 0.95, 4);
        assert_eq!(
            choose(&row, &s),
            Some(select_token_from_spec_owned(scores, &s).unwrap())
        );

        // Identical summary, different exact cutoffs. The winner can
        // change within the interval, so the proof must sometimes decline.
        let a = vec![0., -0.1, -1.75, -1.5];
        let b = vec![0., -0.1, -1.51, -1.5];
        let mut partial = keep(&a, &[0, 1]);
        partial.tail = Some(vec![Bin {
            low: -1.75,
            high: -1.5,
            count: 2,
        }]);
        let mut ambiguous = 0;
        for i in 0..96 {
            let s = proposal(0, 0.43, i);
            let one = select_token_from_spec_owned(a.clone(), &s).unwrap();
            let two = select_token_from_spec_owned(b.clone(), &s).unwrap();
            if one != two {
                assert_eq!(choose(&partial, &s), None);
                ambiguous += 1;
            } else if let Some(pick) = choose(&partial, &s) {
                assert_eq!(pick, one);
            }
        }
        assert!(ambiguous > 0);
    }

    #[test]
    fn compact_history_penalties_adjust_both_logits_and_hidden_ceiling() {
        let scores = [2.4, -0.5, 1.3, -1.6, -2.0, -21.2, -15.5, -17.3];
        let row = keep(&scores, &[1, 0, 4, 3, 2]);
        for i in 0..96 {
            let mut s = proposal(3, [0.7, 1., 0.95][i % 3], (i + 1) as u64);
            s.history = Some(Arc::from([0, 1, -1, 2, 1, 1, 6, 9, 0]));
            s.shaping.temperature = [0.8, 1., 1.4][i % 3];
            s.shaping.repetition_penalty = [1.1, 1., 0.85][i % 3];
            s.shaping.presence_penalty = [0.5, -0.5][i % 2];
            s.shaping.frequency_penalty = [0.15, 0., -0.1][i % 3];
            assert_eq!(
                choose(&row, &s),
                Some(select_token_from_spec_owned(scores.to_vec(), &s).unwrap()),
                "case {i}"
            );
        }
        let mut s = proposal(1, 1., 7);
        s.history = Some(Arc::from([6; 10]));
        s.shaping.frequency_penalty = -2.;
        assert_eq!(
            select_token_from_spec_owned(scores.to_vec(), &s).unwrap(),
            TokenId(6)
        );
        assert_eq!(choose(&row, &s), None);
    }

    #[test]
    fn compact_signed_zero_and_negative_infinity() {
        let scores = [-0., 0., -0., f32::NEG_INFINITY, -12.0];
        let row = keep(&scores, &[0, 1, 2]);
        for seed in 0..40 {
            let s = proposal(1, 0.95, seed);
            assert_eq!(
                choose(&row, &s),
                Some(select_token_from_spec_owned(scores.to_vec(), &s).unwrap())
            );
        }
        assert_eq!(choose(&keep(&scores, &[0]), &proposal(1, 1., 1)), None);
    }

    #[test]
    fn mixed_proofs_use_only_certified_rows_and_clear_on_retry() {
        let specs = [proposal(1, 1., 19), proposal(3, 1., 49)];
        let rows = [
            keep(&[1., 2., 3., 1.], &[2, 0]),
            keep(&[1., 2., 3., 1.], &[2, 0]),
        ];
        let mut a = Attempt::new(&specs);
        assert!(matches!(a.request(true), LogitRequest::Sample(_)));
        assert!(!a.choose(&rows));
        assert_eq!(a.selected(0), Some(TokenId(2)));
        assert_eq!(a.selected(1), None);
        assert!(matches!(a.request(true), LogitRequest::Sample(_)));
        assert_eq!(a.selected(0), None);
        assert!(a.choose(&[
            keep(&[1., 2., 3., 1.], &[2, 0]),
            keep(&[1., 2., 3., 1.], &[0, 1, 2, 3])
        ],));
        assert!(matches!(a.request(false), LogitRequest::Argmax));
        assert_eq!(a.selected(0), None);
    }

    #[test]
    fn prefer_ordered_for_wider_cutoffs_and_keep_default_compact() {
        for (k, p, expected) in [
            (0, 0.95, SampleLayout::Ordered),
            (0, 1., SampleLayout::Shortlist),
            (20, 0.95, SampleLayout::Shortlist),
            (32, 0.95, SampleLayout::Shortlist),
            (40, 0.95, SampleLayout::Ordered),
            (64, 1., SampleLayout::Ordered),
            (128, 0.95, SampleLayout::Ordered),
        ] {
            let mut s = proposal(k, p, 42);
            if k == 0 && p == 1. {
                s.shaping.min_p = 0.005;
            }
            let specs = [proposal(20, 0.95, 4), s];
            let mut attempt = Attempt::new(&specs);
            assert!(matches!(attempt.request(true), LogitRequest::Sample(_)));
            assert_eq!(attempt.layout(), expected, "k={k} p={p}");
        }
    }

    #[test]
    fn unconstrained_and_unsupported_shapes_use_all_scores() {
        for (k, p) in [(0, 1.), (129, 0.95)] {
            let specs = [proposal(k, p, 18)];
            let mut a = Attempt::new(&specs);
            assert!(matches!(a.request(true), LogitRequest::Scores));
        }
    }
    #[test]
    fn random_partition_proofs_match_reference_with_hidden_penalties() {
        use magnitude_executor::mesh::compact::Bin;
        let mut rng = 49383u32;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng
        };
        let mut proven = [0; 2];
        let mut declined = 0;
        for i in 1..=2400 {
            let n = (next() as usize % 337) + 35;
            let mut scores: Vec<_> = (0..n).map(|_| -((next() % 126) as f32) * 0.125).collect();
            for x in &mut scores {
                if next() % 120 == 0 {
                    *x = f32::NEG_INFINITY;
                }
            }
            scores[0] = if i % 2 == 0 { 0.0 } else { 9.0 };
            let mut sorted: Vec<_> = (0..n).filter(|&j| scores[j].is_finite()).collect();
            sorted.sort_unstable_by_key(|&j| !finite_ordered_key(scores[j]));
            let take = (1 + (next() % 30) as usize).min(sorted.len());
            let mut row = keep(&scores, &sorted[..take]);
            let mut tail = std::collections::BTreeMap::new();
            for &id in &sorted[take..] {
                *tail.entry((scores[id] * 4.).floor() as i32).or_insert(0u32) += 1;
            }
            row.tail = Some(
                tail.into_iter()
                    .map(|(key, count)| Bin {
                        low: key as f32 * 0.25,
                        high: ((key + 1) as f32 * 0.25).min(row.omitted),
                        count,
                    })
                    .collect(),
            );
            let k = [0, 0, 1, 7, 20, 40, 64][(next() % 7) as usize];
            let mut s = proposal(k, [0.95, 0.68, 0.1, 0.99999][(next() % 4) as usize], i);
            s.shaping.temperature = [0.6, 1., 1.4][(next() % 3) as usize];
            s.shaping.repetition_penalty = [1.05, 1., 0.9][(next() % 3) as usize];
            s.shaping.presence_penalty = [0.42, 0., -0.1][(next() % 3) as usize];
            s.shaping.frequency_penalty = [0.2, 0., -0.31][(next() % 3) as usize];
            s.shaping.min_p = [0., 0.1, 0.01][(next() % 3) as usize];
            s.history = Some(
                (0..40)
                    .map(|_| (next() % (n as u32)) as i32)
                    .collect::<Vec<_>>()
                    .into(),
            );
            if k == 0 || i % 3 == 0 {
                s.shaping.repetition_penalty = 1.;
                s.shaping.presence_penalty = 0.;
                s.shaping.frequency_penalty = 0.;
            }
            if i % 4 == 0 {
                let mut m: Vec<u32> = (0..n.div_ceil(32)).map(|_| next()).collect();
                m[0] |= 1;
                s.mask = Some(m.into());
            }
            if let Some(id) = choose(&row, &s) {
                assert_eq!(
                    id,
                    select_token_from_spec_owned(scores, &s).unwrap(),
                    "case {i} k={k}"
                );
                proven[usize::from(k != 0)] += 1;
            } else {
                declined += 1
            }
        }
        assert!(
            proven[0] > 100 && proven[1] > 200 && declined > 100,
            "{proven:?} {declined}"
        );
    }
}
