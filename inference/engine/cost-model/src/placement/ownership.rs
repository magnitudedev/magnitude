//! Uniform distinct-ID routing and ordered whole-expert ownership.
use super::*;
use num_bigint::{BigUint, ToBigUint};
use num_traits::{Num, ToPrimitive};

// Cancel the denominator first. Every coefficient of any partial product
// through degree d <= E/2 is bounded by C(E,d), including partial sums.
fn factors(n: u64, i: u64) -> (u64, u64) {
    let numerator = n - i + 1;
    let (mut a, mut b) = (numerator, i);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    (i / a, numerator / a)
}

fn choose<C: Num + From<u64>>(n: u64, k: u64) -> C {
    if k > n {
        return C::zero();
    }
    (1..=k.min(n - k)).fold(C::one(), |x, i| {
        let (div, mul) = factors(n, i);
        x / C::from(div) * C::from(mul)
    })
}

fn probability<C: ToPrimitive + ToBigUint>(mass: &C, total: &C) -> f64 {
    let denominator = total.to_f64().unwrap();
    if denominator.is_finite() {
        return mass.to_f64().unwrap() / denominator;
    }
    // Avoid inf/inf even when the space of subsets exceeds f64::MAX.
    let big = total.to_biguint().unwrap();
    let shift = big.bits() - 1023;
    (mass.to_biguint().unwrap() >> shift).to_f64().unwrap() / (big >> shift).to_f64().unwrap()
}

/// Compute E[max_r service(r, hits_r)] without assuming independent ranks.
/// Choosing the omitted IDs instead bounds the degree by E/2.
pub(super) fn peak(counts: &[u64], k: u64, service: impl Fn(usize, u64) -> f64) -> f64 {
    let total: u64 = counts.iter().sum();
    assert!(k <= total);
    if k == 0 || k == total || counts.len() == 1 {
        return counts
            .iter()
            .enumerate()
            .map(|(r, &n)| service(r, n.min(k)))
            .fold(0., f64::max);
    }
    let degree = k.min(total - k);
    if let Some(denominator) = (1..=degree).try_fold(1u128, |x, i| {
        let (div, mul) = factors(total, i);
        (x / u128::from(div)).checked_mul(u128::from(mul))
    }) {
        joint(counts, total, k, &service, denominator)
    } else {
        joint(counts, total, k, &service, choose::<BigUint>(total, degree))
    }
}

fn joint<C: Num + From<u64> + ToPrimitive + ToBigUint + Clone>(
    counts: &[u64],
    total: u64,
    k: u64,
    service: &impl Fn(usize, u64) -> f64,
    denominator: C,
) -> f64 {
    // At K<=3 only one rank can have two or more hits. When every
    // nonempty rank has the same first-hit time and idle time is zero,
    // the excess over that baseline is an additive interval charge.
    let first = service(0, 1);
    if k <= 3
        && (0..counts.len())
            .all(|r| service(r, 0) == 0. && (1..=k).all(|x| service(r, x) == service(0, x)))
    {
        let mut answer = first;
        let mut tail = C::zero();
        for x in (2..=k).rev() {
            tail = counts.iter().fold(tail, |a, &n| {
                a + choose::<C>(n, x) * choose::<C>(total - n, k - x)
            });
            answer += (service(0, x) - service(0, x - 1)) * probability(&tail, &denominator);
        }
        return answer;
    }

    let d = k.min(total - k) as usize;
    // Keep a common threshold order across placements when bounding
    // balanced completions. Equal real-valued tails then round identically.
    let mut levels = Vec::new();
    if k <= total - k {
        for r in 0..counts.len() {
            levels.extend((0..=k).map(|x| service(r, x)));
        }
    }
    let polynomials: Vec<Vec<_>> = counts
        .iter()
        .enumerate()
        .map(|(r, &n)| {
            let mut coefficient = C::one();
            (0..=n.min(d as u64))
                .map(|j| {
                    if j > 0 {
                        let (div, mul) = factors(n, j);
                        coefficient = coefficient.clone() / C::from(div) * C::from(mul);
                    }
                    let time = service(r, if k > total - k { n - j } else { j });
                    if k > total - k {
                        levels.push(time);
                    }
                    (time, coefficient.clone())
                })
                .collect()
        })
        .collect();
    levels.sort_unstable_by(f64::total_cmp);
    levels.dedup();
    let mut expected = levels[0];
    let mut coefficients = vec![C::zero(); d + 1];
    for pair in levels.windows(2) {
        // Coefficient j counts j-subsets where every processed rank can
        // finish by this threshold. Multiplying in descending order keeps
        // a single degree-truncated vector.
        coefficients.fill(C::zero());
        coefficients[0] = C::one();
        for local in &polynomials {
            for i in (0..=d).rev() {
                let mut ways = C::zero();
                for (j, (time, weight)) in local.iter().take(i + 1).enumerate() {
                    if *time <= pair[0] {
                        ways = ways + coefficients[i - j].clone() * weight.clone();
                    }
                }
                coefficients[i] = ways;
            }
        }
        let tail = denominator.clone() - coefficients[d].clone();
        expected += (pair[1] - pair[0]) * probability(&tail, &denominator);
    }
    expected
}

#[derive(Clone)]
struct OffsetPmf {
    offset: u64,
    probs: Vec<f64>,
}

const PMF_TRIM_REL_CUTOFF: f64 = 1e-12;

impl OffsetPmf {
    fn deterministic(value: u64) -> Self {
        Self {
            offset: value,
            probs: vec![1.0],
        }
    }

    fn trim_and_normalize(mut offset: u64, mut weights: Vec<f64>) -> Self {
        let max_w = weights.iter().copied().fold(0.0f64, f64::max);
        if max_w <= 0.0 || !max_w.is_finite() {
            return Self::deterministic(offset);
        }
        let cutoff = max_w * PMF_TRIM_REL_CUTOFF;
        let first = weights
            .iter()
            .position(|&w| w >= cutoff)
            .unwrap_or(0);
        let last = weights
            .iter()
            .rposition(|&w| w >= cutoff)
            .unwrap_or(first);
        weights.truncate(last + 1);
        weights.drain(..first);
        offset += first as u64;
        let sum: f64 = weights.iter().sum();
        if sum > 0.0 && sum.is_finite() {
            for w in &mut weights {
                *w /= sum;
            }
        }
        Self {
            offset,
            probs: weights,
        }
    }
}

fn convolve_pmf(lhs: &OffsetPmf, rhs: &OffsetPmf) -> OffsetPmf {
    if lhs.probs.len() == 1 {
        return OffsetPmf {
            offset: lhs.offset + rhs.offset,
            probs: rhs.probs.clone(),
        };
    }
    if rhs.probs.len() == 1 {
        return OffsetPmf {
            offset: lhs.offset + rhs.offset,
            probs: lhs.probs.clone(),
        };
    }
    let mut out = vec![0.0f64; lhs.probs.len() + rhs.probs.len() - 1];
    for (i, &p) in lhs.probs.iter().enumerate() {
        if p == 0.0 {
            continue;
        }
        for (j, &q) in rhs.probs.iter().enumerate() {
            out[i + j] += p * q;
        }
    }
    OffsetPmf::trim_and_normalize(lhs.offset + rhs.offset, out)
}

fn pow_pmf(base: &OffsetPmf, mut exp: u64) -> OffsetPmf {
    if exp == 0 {
        return OffsetPmf::deterministic(0);
    }
    if base.probs.len() == 1 {
        return OffsetPmf::deterministic(base.offset * exp);
    }
    if base.probs.len() == 2 {
        // Exact two-point support `{z0, z0 + 1}`: sum of `exp` i.i.d. draws is
        // `exp * z0 + Binomial(exp, q_upper)` in O(sqrt(exp)) with zero convolutions.
        let bin = binomial_pmf(exp, base.probs[1]);
        return OffsetPmf {
            offset: base.offset * exp + bin.offset,
            probs: bin.probs,
        };
    }
    let mut acc: Option<OffsetPmf> = None;
    let mut cur = base.clone();
    while exp > 0 {
        if exp & 1 == 1 {
            acc = Some(match acc {
                None => cur.clone(),
                Some(prev) => convolve_pmf(&prev, &cur),
            });
        }
        exp >>= 1;
        if exp > 0 {
            cur = convolve_pmf(&cur, &cur);
        }
    }
    acc.unwrap_or_else(|| OffsetPmf::deterministic(0))
}

/// Stable mode-centered `Binomial(n, p)` PMF trimmed to relative weight `>= PMF_TRIM_REL_CUTOFF`.
fn binomial_pmf(n: u64, p: f64) -> OffsetPmf {
    if n == 0 || p <= 0.0 {
        return OffsetPmf::deterministic(0);
    }
    if p >= 1.0 {
        return OffsetPmf::deterministic(n);
    }
    let mode = ((n as f64 + 1.0) * p).floor().clamp(0.0, n as f64) as u64;
    let ratio = p / (1.0 - p);
    let inv_ratio = (1.0 - p) / p;

    let mut upper = Vec::new();
    let mut w = 1.0f64;
    for x in (mode + 1)..=n {
        w *= ((n - x + 1) as f64 / x as f64) * ratio;
        if w < PMF_TRIM_REL_CUTOFF * 0.1 {
            break;
        }
        upper.push(w);
    }

    let mut lower = Vec::new();
    let mut w = 1.0f64;
    for x in (0..mode).rev() {
        w *= ((x + 1) as f64 / (n - x) as f64) * inv_ratio;
        if w < PMF_TRIM_REL_CUTOFF * 0.1 {
            break;
        }
        lower.push(w);
    }

    let offset = mode - lower.len() as u64;
    let mut weights = Vec::with_capacity(lower.len() + 1 + upper.len());
    weights.extend(lower.into_iter().rev());
    weights.push(1.0);
    weights.extend(upper);
    OffsetPmf::trim_and_normalize(offset, weights)
}

/// Conditional PMF of `Z = ceil(X / tile_rows) | X > 0` for `X ~ Binomial(rows, p_hit)`.
fn single_expert_positive_tiles_pmf(rows: u64, p_hit: f64, tile_rows: u64) -> OffsetPmf {
    let tile_rows = tile_rows.max(1);
    if rows <= tile_rows {
        return OffsetPmf::deterministic(1);
    }
    let mode = ((rows as f64 + 1.0) * p_hit).floor().clamp(0.0, rows as f64) as u64;
    let ratio = p_hit / (1.0 - p_hit);
    let inv_ratio = (1.0 - p_hit) / p_hit;

    let z_mode = mode.max(1).div_ceil(tile_rows);
    let mut upper = Vec::<f64>::new();
    let mut lower = Vec::<f64>::new();
    let mut at_mode = if mode >= 1 { 1.0 } else { 0.0 };

    let mut w = 1.0f64;
    for x in (mode + 1)..=rows {
        w *= ((rows - x + 1) as f64 / x as f64) * ratio;
        if w < 1e-16 {
            break;
        }
        let z = x.div_ceil(tile_rows);
        if z == z_mode {
            at_mode += w;
        } else {
            let idx = (z - z_mode - 1) as usize;
            if idx >= upper.len() {
                upper.resize(idx + 1, 0.0);
            }
            upper[idx] += w;
        }
    }

    let mut w = 1.0f64;
    for x in (1..mode).rev() {
        w *= ((x + 1) as f64 / (rows - x) as f64) * inv_ratio;
        if w < 1e-16 {
            break;
        }
        let z = x.div_ceil(tile_rows);
        if z == z_mode {
            at_mode += w;
        } else {
            let idx = (z_mode - z - 1) as usize;
            if idx >= lower.len() {
                lower.resize(idx + 1, 0.0);
            }
            lower[idx] += w;
        }
    }

    let offset = z_mode - lower.len() as u64;
    let mut weights = Vec::with_capacity(lower.len() + 1 + upper.len());
    weights.extend(lower.into_iter().rev());
    weights.push(at_mode);
    weights.extend(upper);
    OffsetPmf::trim_and_normalize(offset, weights)
}

/// Per-rank discrete distribution of `(touched_r, padded_tiles_r)` for a rank
/// owning `n` experts under `rows` independent uniform top-`k` rows.
fn rank_prefill_support(
    n: u64,
    p_touch: f64,
    pos_tiles: &OffsetPmf,
) -> Vec<(u64, u64, f64)> {
    if n == 0 {
        return vec![(0, 0, 1.0)];
    }
    let a_pmf = binomial_pmf(n, p_touch);
    if pos_tiles.probs.len() == 1 {
        let z0 = pos_tiles.offset;
        return a_pmf
            .probs
            .iter()
            .enumerate()
            .filter_map(|(idx, &p_a)| {
                (p_a > 0.0).then(|| {
                    let a = a_pmf.offset + idx as u64;
                    (a, a * z0, p_a)
                })
            })
            .collect();
    }
    let mut u_pmf = pow_pmf(pos_tiles, a_pmf.offset);
    let mut pairs = Vec::with_capacity(a_pmf.probs.len() * u_pmf.probs.len().max(1));
    for (idx, &p_a) in a_pmf.probs.iter().enumerate() {
        let a = a_pmf.offset + idx as u64;
        if idx > 0 {
            u_pmf = if pos_tiles.probs.len() == 2 {
                pow_pmf(pos_tiles, a)
            } else {
                convolve_pmf(&u_pmf, pos_tiles)
            };
        }
        if p_a == 0.0 {
            continue;
        }
        for (u_idx, &p_u) in u_pmf.probs.iter().enumerate() {
            let p_joint = p_a * p_u;
            if p_joint > 0.0 {
                pairs.push((a, u_pmf.offset + u_idx as u64, p_joint));
            }
        }
    }
    pairs
}

/// Build one rank's sorted deduplicated CDF from `(cost, prob)` pairs.
fn build_rank_cdf(mut points: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut cdf: Vec<(f64, f64)> = Vec::with_capacity(points.len());
    let mut cum = 0.0f64;
    for (cost, prob) in points {
        cum += prob;
        if let Some(last) = cdf.last_mut().filter(|(t, _)| *t == cost) {
            last.1 = cum;
        } else {
            cdf.push((cost, cum));
        }
    }
    if let Some(last) = cdf.last_mut() {
        last.1 = 1.0;
    }
    cdf
}

/// Zero-allocation (for `P <= 16`) k-way merge order-statistic survival integral
/// `t_0 + sum_i (t_{i+1} - t_i) * (1 - prod_r F_r(t_i))` with sorted per-level
/// CDF products for bit-exact rank permutation invariance and exact degree-1
/// homogeneity under time-unit scaling (H1).
fn integrate_rank_cdfs(cdfs: &[&[(f64, f64)]]) -> f64 {
    let p = cdfs.len();
    if p == 0 || cdfs.iter().any(|c| c.is_empty()) {
        return 0.0;
    }
    let mut cursors_arr = [0usize; 16];
    let mut cursors_vec = if p > 16 { vec![0usize; p] } else { Vec::new() };
    let cursors: &mut [usize] = if p <= 16 {
        &mut cursors_arr[..p]
    } else {
        &mut cursors_vec
    };

    let mut rank_f_arr = [0.0f64; 16];
    let mut rank_f_vec = if p > 16 { vec![0.0f64; p] } else { Vec::new() };
    let rank_f: &mut [f64] = if p <= 16 {
        &mut rank_f_arr[..p]
    } else {
        &mut rank_f_vec
    };

    let mut sorted_arr = [0.0f64; 16];
    let mut sorted_vec = if p > 16 { vec![0.0f64; p] } else { Vec::new() };
    let sorted_f: &mut [f64] = if p <= 16 {
        &mut sorted_arr[..p]
    } else {
        &mut sorted_vec
    };

    let mut t_cur = cdfs[0][0].0;
    for cdf in &cdfs[1..] {
        if cdf[0].0.total_cmp(&t_cur).is_lt() {
            t_cur = cdf[0].0;
        }
    }
    let mut expected = t_cur;
    loop {
        let mut t_next: Option<f64> = None;
        for r in 0..p {
            let cdf = cdfs[r];
            while cursors[r] < cdf.len() && cdf[cursors[r]].0 <= t_cur {
                rank_f[r] = cdf[cursors[r]].1;
                cursors[r] += 1;
            }
            if cursors[r] < cdf.len() {
                let cand = cdf[cursors[r]].0;
                t_next = Some(match t_next {
                    None => cand,
                    Some(prev) => {
                        if cand.total_cmp(&prev).is_lt() {
                            cand
                        } else {
                            prev
                        }
                    }
                });
            }
        }
        let Some(next) = t_next else {
            break;
        };
        sorted_f.copy_from_slice(rank_f);
        sorted_f.sort_unstable_by(f64::total_cmp);
        let joint_cdf: f64 = sorted_f.iter().copied().product();
        let tail = (1.0 - joint_cdf).max(0.0);
        expected += (next - t_cur) * tail;
        t_cur = next;
    }
    expected
}

/// Reusable per-search exact cache for [`prefill_peak`] and
/// [`prefill_touched_peak`] across candidate cuts sharing `(total, k, rows, tile_rows)`.
///
/// Pure memoization of the exact per-count distributions and per-`(rank, count)`
/// CDFs — zero global state, zero approximation, bit-identical to uncached calls.
pub(super) struct PrefillCutCache {
    total: u64,
    k: u64,
    rows: u64,
    tile_rows: u64,
    p_touch: f64,
    pos_tiles: OffsetPmf,
    touched_by_n: std::cell::RefCell<std::collections::HashMap<u64, OffsetPmf>>,
    support_by_n: std::cell::RefCell<std::collections::HashMap<u64, Vec<(u64, u64, f64)>>>,
    owned_cdfs: std::cell::RefCell<std::collections::HashMap<(usize, u64), Vec<(f64, f64)>>>,
    miss_cdfs: std::cell::RefCell<std::collections::HashMap<(usize, u64), Vec<(f64, f64)>>>,
}

impl PrefillCutCache {
    pub(super) fn new(total: u64, k: u64, rows: u64, tile_rows: u64) -> Self {
        let total = total.max(1);
        let k = k.min(total);
        let tile_rows = tile_rows.max(1);
        let p_hit = (k as f64 / total as f64).clamp(0.0, 1.0);
        let p_touch = if rows == 0 || k == 0 {
            0.0
        } else if k == total {
            1.0
        } else {
            -((rows as f64 * (-p_hit).ln_1p()).exp_m1())
        };
        let pos_tiles = if rows <= 1 || k == 0 || k == total {
            OffsetPmf::deterministic(1)
        } else {
            single_expert_positive_tiles_pmf(rows, p_hit, tile_rows)
        };
        Self {
            total,
            k,
            rows,
            tile_rows,
            p_touch,
            pos_tiles,
            touched_by_n: std::cell::RefCell::default(),
            support_by_n: std::cell::RefCell::default(),
            owned_cdfs: std::cell::RefCell::default(),
            miss_cdfs: std::cell::RefCell::default(),
        }
    }

    pub(super) fn eval_peak(
        &self,
        counts: &[u64],
        rank_cost: impl Fn(usize, u64, u64) -> f64,
    ) -> f64 {
        if counts.is_empty() {
            return 0.0;
        }
        debug_assert_eq!(counts.iter().sum::<u64>(), self.total);
        if self.k == 0 || self.rows == 0 {
            return counts
                .iter()
                .enumerate()
                .map(|(r, _)| rank_cost(r, 0, 0))
                .fold(0.0, f64::max);
        }
        if self.k == self.total {
            let tiles_per_expert = self.rows.div_ceil(self.tile_rows);
            return counts
                .iter()
                .enumerate()
                .map(|(r, &n)| rank_cost(r, n, n * tiles_per_expert))
                .fold(0.0, f64::max);
        }
        if self.rows == 1 {
            return peak(counts, self.k, |r, hits| rank_cost(r, hits, hits));
        }
        if counts.len() == 1 {
            let mut supports = self.support_by_n.borrow_mut();
            let support = supports
                .entry(counts[0])
                .or_insert_with(|| rank_prefill_support(counts[0], self.p_touch, &self.pos_tiles));
            return support
                .iter()
                .map(|&(touched, tiles, prob)| prob * rank_cost(0, touched, tiles))
                .sum();
        }
        {
            let mut cdfs = self.owned_cdfs.borrow_mut();
            let mut supports = self.support_by_n.borrow_mut();
            for (r, &n) in counts.iter().enumerate() {
                cdfs.entry((r, n)).or_insert_with(|| {
                    let support = supports
                        .entry(n)
                        .or_insert_with(|| rank_prefill_support(n, self.p_touch, &self.pos_tiles));
                    let points = support
                        .iter()
                        .map(|&(touched, tiles, prob)| (rank_cost(r, touched, tiles), prob))
                        .collect();
                    build_rank_cdf(points)
                });
            }
        }
        let cdfs = self.owned_cdfs.borrow();
        let mut slices_arr: [&[(f64, f64)]; 16] = [&[]; 16];
        let mut slices_vec: Vec<&[(f64, f64)]> = if counts.len() > 16 {
            Vec::with_capacity(counts.len())
        } else {
            Vec::new()
        };
        if counts.len() <= 16 {
            for (r, &n) in counts.iter().enumerate() {
                slices_arr[r] = cdfs[&(r, n)].as_slice();
            }
            integrate_rank_cdfs(&slices_arr[..counts.len()])
        } else {
            for (r, &n) in counts.iter().enumerate() {
                slices_vec.push(cdfs[&(r, n)].as_slice());
            }
            integrate_rank_cdfs(&slices_vec)
        }
    }

    pub(super) fn eval_touched_peak(
        &self,
        counts: &[u64],
        rank_cost: impl Fn(usize, u64) -> f64,
    ) -> f64 {
        if counts.is_empty() {
            return 0.0;
        }
        debug_assert_eq!(counts.iter().sum::<u64>(), self.total);
        if self.k == 0 || self.rows == 0 {
            return counts
                .iter()
                .enumerate()
                .map(|(r, _)| rank_cost(r, 0))
                .fold(0.0, f64::max);
        }
        if self.k == self.total {
            return counts
                .iter()
                .enumerate()
                .map(|(r, &n)| rank_cost(r, n))
                .fold(0.0, f64::max);
        }
        if self.rows == 1 {
            return peak(counts, self.k, rank_cost);
        }
        if counts.len() == 1 {
            let mut touched = self.touched_by_n.borrow_mut();
            let a_pmf = touched
                .entry(counts[0])
                .or_insert_with(|| binomial_pmf(counts[0], self.p_touch));
            return a_pmf
                .probs
                .iter()
                .enumerate()
                .map(|(i, &prob)| prob * rank_cost(0, a_pmf.offset + i as u64))
                .sum();
        }
        {
            let mut cdfs = self.miss_cdfs.borrow_mut();
            let mut touched = self.touched_by_n.borrow_mut();
            for (r, &n) in counts.iter().enumerate() {
                cdfs.entry((r, n)).or_insert_with(|| {
                    let a_pmf = touched
                        .entry(n)
                        .or_insert_with(|| binomial_pmf(n, self.p_touch));
                    let points = a_pmf
                        .probs
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &prob)| {
                            (prob > 0.0).then(|| (rank_cost(r, a_pmf.offset + i as u64), prob))
                        })
                        .collect();
                    build_rank_cdf(points)
                });
            }
        }
        let cdfs = self.miss_cdfs.borrow();
        let mut slices_arr: [&[(f64, f64)]; 16] = [&[]; 16];
        let mut slices_vec: Vec<&[(f64, f64)]> = if counts.len() > 16 {
            Vec::with_capacity(counts.len())
        } else {
            Vec::new()
        };
        if counts.len() <= 16 {
            for (r, &n) in counts.iter().enumerate() {
                slices_arr[r] = cdfs[&(r, n)].as_slice();
            }
            integrate_rank_cdfs(&slices_arr[..counts.len()])
        } else {
            for (r, &n) in counts.iter().enumerate() {
                slices_vec.push(cdfs[&(r, n)].as_slice());
            }
            integrate_rank_cdfs(&slices_vec)
        }
    }
}

/// Compute `E[max_r rank_cost(r, touched_r, padded_tiles_r)]` over prefill of
/// `rows` independent uniform distinct-top-`k` rows with tile height `tile_rows`.
///
/// - At `rows == 1`, delegates directly to [`peak`] (exact joint hypergeometric
///   subset convolution across ranks, matching `peak` to machine precision).
/// - At `rows >= 2`, constructs each rank's exact discrete distribution over
///   `(touched_r, padded_tiles_r)` and integrates the order-statistic survival
///   function via [`integrate_rank_cdfs`].
pub(super) fn prefill_peak(
    counts: &[u64],
    k: u64,
    rows: u64,
    tile_rows: u64,
    rank_cost: impl Fn(usize, u64, u64) -> f64,
) -> f64 {
    if counts.is_empty() {
        return 0.0;
    }
    let total: u64 = counts.iter().sum();
    assert!(k <= total);
    PrefillCutCache::new(total, k, rows, tile_rows).eval_peak(counts, rank_cost)
}

/// Specialization of [`prefill_peak`] when `rank_cost` depends strictly on
/// `touched_r` (e.g. streamed expert miss transfers), avoiding the 2D tile-sum
/// convolution while producing the identical order-statistic survival integral.
pub(super) fn prefill_touched_peak(
    counts: &[u64],
    k: u64,
    rows: u64,
    rank_cost: impl Fn(usize, u64) -> f64,
) -> f64 {
    if counts.is_empty() {
        return 0.0;
    }
    let total: u64 = counts.iter().sum();
    assert!(k <= total);
    PrefillCutCache::new(total, k, rows, 1).eval_touched_peak(counts, rank_cost)
}

pub(super) fn cuts(
    experts: u64,
    per_expert: NonZeroU64,
    caps: &[&CalibratedDevice],
    owner: SharedExpertOwner,
    price: impl Fn(&[IndexRange]) -> ExpertOwnedPrice,
    objective: impl Fn(ExpertOwnedPrice) -> Option<f64>,
    offer: impl FnMut(Vec<IndexRange>, ExpertOwnedPrice) -> bool,
) -> graph_cuts::CutSearchReport {
    let slots: Vec<graph_cuts::RankCutSlot<(u64, u64, bool)>> = caps
        .iter()
        .enumerate()
        .map(|(rank, dev)| graph_cuts::RankCutSlot {
            class: (
                dev.bandwidth_bytes_per_sec().to_bits(),
                dev.compute_flops_per_sec().to_bits(),
                owner == SharedExpertOwner::Rank(rank),
            ),
            limit: (dev.vram_available_bytes / per_expert.get()).min(experts),
            rank,
        })
        .collect();
    graph_cuts::solve_uniform_cuts(experts, &slots, price, |p| objective(*p), offer)
}

/// Exact uniform contiguous rank-cut search for bank-streamed multi-GPU MoE
/// (`StreamedEp`), routed through the single [`graph_cuts::solve_uniform_cuts`]
/// authority. Equivalence classes include per-rank VRAM and elastic reserve so
/// ranks with distinct elastic-bank miss rates are never collapsed.
pub(super) fn streamed_cuts<P: Copy>(
    experts: u64,
    caps: &[&CalibratedDevice],
    owner: SharedExpertOwner,
    price: impl Fn(&[IndexRange]) -> P,
    objective: impl Fn(P) -> Option<f64>,
    offer: impl FnMut(Vec<IndexRange>, P) -> bool,
) -> graph_cuts::CutSearchReport {
    let slots: Vec<graph_cuts::RankCutSlot<(u64, u64, u64, u64, bool)>> = caps
        .iter()
        .enumerate()
        .map(|(rank, dev)| graph_cuts::RankCutSlot {
            class: (
                dev.bandwidth_bytes_per_sec().to_bits(),
                dev.compute_flops_per_sec().to_bits(),
                dev.vram_available_bytes,
                dev.elastic_bank_reserve_bytes,
                owner == SharedExpertOwner::Rank(rank),
            ),
            limit: experts,
            rank,
        })
        .collect();
    graph_cuts::solve_uniform_cuts(experts, &slots, price, |p| objective(*p), offer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn brute(n: &[u64], k: u64, service: impl Fn(usize, u64) -> u64) -> (u64, u64) {
        let mut mass = 0;
        let mut value = 0;
        for bits in 0u64..1 << n.iter().sum::<u64>() {
            if u64::from(bits.count_ones()) != k {
                continue;
            }
            let mut offset = 0;
            let mut time = 0;
            for (r, &len) in n.iter().enumerate() {
                let hits = ((bits >> offset) & ((1 << len) - 1)).count_ones();
                offset += len;
                time = time.max(service(r, u64::from(hits)));
            }
            value += time;
            mass += 1;
        }
        (value, mass)
    }

    #[test]
    fn joint_peak_matches_subsets_including_idle_shared_owner_and_complements() {
        for n in [[1, 2, 4], [0, 3, 4], [3, 2, 2], [1, 1, 5]] {
            for k in 0..=7 {
                for (speeds, overhead) in [([1, 1, 1], 0), ([3, 5, 5], 0), ([7, 1, 2], 6)] {
                    let service = |r: usize, x| speeds[r] * x + if r == 1 { overhead } else { 0 };
                    let (total, mass) = brute(&n, k, service);
                    let result = peak(&n, k, |r, x| service(r, x) as f64);
                    assert!((result * mass as f64 - total as f64).abs() < 1e-10);
                }
            }
        }
        // A denominator too large even for a finite f64.
        assert_eq!(peak(&[600, 600], 600, |_, _| 7.), 7.);
        assert_eq!(
            peak(&[100, 100], 100, |r, x| if r == 0 && x > 0 {
                2.
            } else {
                1.
            }),
            2.
        );
    }

    fn price(v: f64) -> ExpertOwnedPrice {
        ExpertOwnedPrice {
            decode_compute_seconds: v,
            decode_allreduce_seconds: 0.,
            prefill_compute_seconds: 0.,
            prefill_allreduce_seconds: 0.,
        }
    }

    #[test]
    fn histogram_search_preserves_labeled_cuts_and_reverses_union_bound() {
        let fast = CalibratedDevice::new(5., 100., 7, 0.);
        let slow = CalibratedDevice::new(3., 100., 7, 0.);
        let mut expected = BTreeSet::new();
        for a in 1..=5 {
            for b in 1..=6 - a {
                expected.insert(vec![a, b, 7 - a - b]);
            }
        }
        let service = |r: usize, x: u64| x * [3, 5, 5][r];
        for bounded in [false, true] {
            let mut seen = BTreeSet::new();
            let mut best = u64::MAX;
            let mut winners = Vec::new();
            cuts(
                7,
                NonZeroU64::new(1).unwrap(),
                &[&fast, &slow, &slow],
                SharedExpertOwner::NoneInModel,
                |ranges| {
                    price(peak(
                        &ranges.iter().map(|r| r.len()).collect::<Vec<_>>(),
                        5,
                        |r, x| service(r, x) as f64,
                    ))
                },
                |p| bounded.then_some(p.decode_compute_seconds),
                |ranges, p| {
                    let lengths = ranges.iter().map(|r| r.len()).collect::<Vec<_>>();
                    let (value, mass) = brute(&lengths, 5, service);
                    assert!((p.decode_compute_seconds * mass as f64 - value as f64).abs() < 1e-10);
                    assert!(seen.insert(lengths.clone()));
                    if value < best {
                        best = value;
                        winners.clear();
                    }
                    if value == best {
                        winners.push(lengths);
                    }
                    true
                },
            );
            if !bounded {
                assert_eq!(seen, expected);
            }
            assert_eq!(best, 206);
            assert_eq!(winners, vec![vec![3, 2, 2]]);
        }
    }

    #[test]
    fn top_three_and_uniform_histogram_match_all_feasible_labeled_minima() {
        for k in 1..=4u64 {
            let a = CalibratedDevice::new(4., 10., 2, 0.);
            let b = CalibratedDevice::new(4., 10., 7, 0.);
            let mut all = BTreeSet::new();
            let mut optimum = u64::MAX;
            for i in 1..=2 {
                for j in 1..8 - i {
                    let n = vec![i, j, 8 - i - j];
                    let (v, _) = brute(&n, k, |_, x| x);
                    if v < optimum {
                        optimum = v;
                        all.clear();
                    }
                    if v == optimum {
                        all.insert(n);
                    }
                }
            }
            let mut reached = BTreeSet::new();
            cuts(
                8,
                NonZeroU64::new(1).unwrap(),
                &[&a, &b, &b],
                SharedExpertOwner::NoneInModel,
                |ranges| {
                    price(peak(
                        &ranges.iter().map(|r| r.len()).collect::<Vec<_>>(),
                        k,
                        |_, x| x as f64,
                    ))
                },
                |p| Some(p.decode_compute_seconds),
                |ranges, _| {
                    let n = ranges.iter().map(|r| r.len()).collect::<Vec<_>>();
                    assert!(n[0] <= 2);
                    if brute(&n, k, |_, x| x).0 == optimum {
                        assert!(reached.insert(n));
                    }
                    true
                },
            );
            assert_eq!(all, reached);
        }
    }

    #[test]
    fn prefill_peak_matches_decode_peak_at_rows_one() {
        for n in [&[1u64, 2, 4][..], &[0, 3, 4], &[3, 2, 2], &[4, 4]] {
            let total: u64 = n.iter().sum();
            for k in 0..=total {
                for (speeds, overhead) in [([1.0, 1.0, 1.0], 0.0), ([3.0, 5.0, 5.0], 2.5)] {
                    let rank_cost = |r: usize, touched: u64, tiles: u64| {
                        assert_eq!(touched, tiles, "at rows=1 touched == padded_tiles");
                        let speed = speeds[r % speeds.len()];
                        speed * touched as f64 + if r == 1 { overhead } else { 0.0 }
                    };
                    let via_peak = peak(n, k, |r, x| rank_cost(r, x, x));
                    let via_prefill = prefill_peak(n, k, 1, 16, rank_cost);
                    assert_eq!(
                        via_prefill.to_bits(),
                        via_peak.to_bits(),
                        "prefill_peak(rows=1) must match ownership::peak bit-for-bit for n={n:?}, k={k}"
                    );
                }
            }
        }
    }

    #[test]
    fn prefill_peak_strictly_exceeds_jensen_mean_max_on_symmetric_ranks() {
        for p in [2usize, 4usize] {
            let e_total = 64u64;
            let counts = vec![e_total / p as u64; p];
            let k = 4u64;
            let tile_rows = 16u64;

            // Bandwidth-dominated prefill (M = 16, partial expert coverage).
            let rows_bw = 16u64;
            let p_hit = k as f64 / e_total as f64;
            let mean_touched = (e_total / p as u64) as f64 * (1.0 - (1.0 - p_hit).powi(rows_bw as i32));
            let jensen_bw = mean_touched * 1.0;
            let exact_bw = prefill_peak(&counts, k, rows_bw, tile_rows, |_, touched, _| touched as f64);
            assert!(
                exact_bw > jensen_bw,
                "symmetric P={p} BW prefill_peak ({exact_bw}) must strictly exceed max_r E[T_r] ({jensen_bw})"
            );

            // Compute-dominated prefill (M = 512, full expert coverage, tile variance).
            let rows_comp = 512u64;
            let mean_tiles = (e_total / p as u64) as f64
                * super::expected_binomial_tiles(rows_comp, p_hit, tile_rows);
            let exact_comp = prefill_peak(&counts, k, rows_comp, tile_rows, |_, _, tiles| tiles as f64);
            assert!(
                exact_comp > mean_tiles,
                "symmetric P={p} compute prefill_peak ({exact_comp}) must strictly exceed max_r E[T_r] ({mean_tiles})"
            );
        }
    }

    #[test]
    fn prefill_peak_h1_permutation_and_time_unit_scaling_invariance() {
        let base_counts = [10u64, 18, 22, 14];
        let base_bw = [400e9_f64, 700e9, 900e9, 550e9];
        let base_flops = [80e12_f64, 150e12, 220e12, 120e12];
        let base_shared = [1e6_f64, 0.0, 0.0, 0.0];
        let k = 6u64;
        let rows = 128u64;
        let tile_rows = 16u64;

        let eval = |perm: &[usize], scale: f64| {
            let counts: Vec<u64> = perm.iter().map(|&i| base_counts[i]).collect();
            prefill_peak(&counts, k, rows, tile_rows, |r, touched, tiles| {
                let i = perm[r];
                let mem = (touched as f64 * 4e6 + base_shared[i]) / (base_bw[i] / scale);
                let comp = ((tiles * tile_rows) as f64 * 2e9) / (base_flops[i] / scale);
                mem.max(comp)
            })
        };

        let ref_val = eval(&[0, 1, 2, 3], 1.0);
        assert!(ref_val.is_finite() && ref_val > 0.0);

        // Exhaustive 4! = 24 permutation invariance (bit-for-bit!).
        let mut p = [0usize, 1, 2, 3];
        let mut perms = Vec::new();
        fn gen(k: usize, a: &mut [usize; 4], out: &mut Vec<[usize; 4]>) {
            if k == 1 {
                out.push(*a);
                return;
            }
            gen(k - 1, a, out);
            for i in 0..k - 1 {
                if k % 2 == 0 {
                    a.swap(i, k - 1);
                } else {
                    a.swap(0, k - 1);
                }
                gen(k - 1, a, out);
            }
        }
        gen(4, &mut p, &mut perms);
        for perm in perms {
            assert_eq!(
                eval(&perm, 1.0).to_bits(),
                ref_val.to_bits(),
                "prefill_peak must be bit-for-bit permutation invariant for perm={perm:?}"
            );
        }

        // Physical time-unit scaling invariance across decades.
        for c in [1e-3_f64, 0.125, 7.5, 1e3] {
            let scaled = eval(&[2, 0, 3, 1], c);
            let rel_err = ((scaled - c * ref_val) / (c * ref_val)).abs();
            assert!(
                rel_err < 1e-13,
                "time-unit scaling c={c} failed: scaled={scaled}, expected={}, rel_err={rel_err}",
                c * ref_val
            );
        }
    }
}
