//! Exact fast-subclass contiguous expert-ownership cuts for uniform
//! distinct-ID routing.
//!
//! Model contract: `E` ordered expert IDs `0..E` are partitioned into `P`
//! nonempty consecutive ranges `[start_r, end_r)` in fixed rank order, subject
//! to per-rank capacity `1 <= end_r - start_r <= caps[r]`.

use super::{counts_to_ranges, IndexRange};
use std::collections::BTreeMap;

/// Exact fast subclass selected by the contiguous rank-cut solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CutSubclass {
    /// Single rank (`P == 1`): trivial `[0, E)` cut.
    SingleRank,
    /// Two ranks (`P == 2`): exact `O(E)` single-split scan / objective-sorted search.
    TwoRankScan,
    /// Uniform distinct-ID routing with `P >= 3`: exact class-histogram & Pascal-balanced
    /// suffix lower bound with complete labeled-cut witness recovery.
    UniformClassHistogram,
}

/// Provenance summary of one production contiguous cut search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutSearchReport {
    pub subclass: CutSubclass,
    pub cuts_priced: usize,
    pub cuts_offered: usize,
}

/// One rank's service-equivalence key and maximum expert capacity for uniform
/// contiguous rank-cut decomposition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankCutSlot<K> {
    pub rank: usize,
    pub class: K,
    pub limit: u64,
}

struct UniformHistogramSearch<'a, K, P> {
    slots: &'a [RankCutSlot<K>],
    counts: Vec<u64>,
    price: &'a dyn Fn(&[IndexRange]) -> P,
    objective: &'a dyn Fn(&P) -> Option<f64>,
    offer: &'a mut dyn FnMut(Vec<IndexRange>, P) -> bool,
    best: f64,
    cuts_priced: usize,
    cuts_offered: usize,
}

impl<K: Eq, P: Copy> UniformHistogramSearch<'_, K, P> {
    // A sorted multiset fits its class iff matching it to sorted capacities
    // succeeds. Recover all labeled cuts by consuming one available length
    // per rank, skipping repeated copies with the same successor histogram.
    fn labels(&mut self, i: usize, labeled: &mut [u64], price: P) {
        if i == self.slots.len() {
            self.cuts_offered += 1;
            if (self.offer)(counts_to_ranges(labeled), price) {
                if let Some(value) = (self.objective)(&price) {
                    self.best = self.best.min(value);
                }
            }
            return;
        }
        let slot = &self.slots[i];
        for j in i..self.slots.len() {
            if self.slots[j].class != slot.class {
                break;
            }
            let n = self.counts[j];
            if n > slot.limit {
                break;
            }
            if j > i && self.counts[j - 1] == n {
                continue;
            }
            labeled[slot.rank] = n;
            self.counts[i..=j].rotate_right(1);
            self.labels(i + 1, labeled, price);
            self.counts[i..=j].rotate_left(1);
        }
    }

    fn intervals(&mut self, i: usize, left: u64, labeled: &mut [u64]) {
        let slots = &self.slots[i..];
        let same = slots
            .iter()
            .take_while(|s| s.class == slots[0].class)
            .count();
        let lower = if i > 0 && self.slots[i - 1].class == slots[0].class {
            self.counts[i - 1]
        } else {
            1
        };
        let low = lower.max(
            slots[1..]
                .iter()
                .fold(left, |n, s| n.saturating_sub(s.limit)),
        );
        let high = slots[0]
            .limit
            .min(left.saturating_sub((slots.len() - same) as u64) / same as u64);
        if low > high {
            return;
        }
        // Visit near-balanced counts first when multiple equivalence classes
        // remain (`same < slots.len()`) so `self.best` tightens immediately on
        // the first leaf and Pascal suffix pruning cuts off unbalanced subtrees
        // without changing the set of visited counts.
        let mut order = Vec::with_capacity((high - low + 1) as usize);
        if same < slots.len() {
            let mid = (left / slots.len() as u64).clamp(low, high);
            order.push(mid);
            let mut step = 1u64;
            loop {
                let mut added = false;
                if let Some(lo) = mid.checked_sub(step).filter(|&v| v >= low) {
                    order.push(lo);
                    added = true;
                }
                if let Some(hi) = mid.checked_add(step).filter(|&v| v <= high) {
                    order.push(hi);
                    added = true;
                }
                if !added {
                    break;
                }
                step += 1;
            }
        } else {
            order.extend((low..=high).rev());
        }
        for n in order {
            self.counts[i] = n;
            let rest = left - n;
            let terminal = slots.len() == 1;
            if terminal || (same == slots.len() && self.best.is_finite()) {
                // For identical monotone service, balancing two lengths
                // a>=b+2 increases every threshold's feasible subset count
                // coefficientwise (Pascal's identity), and never raises the
                // largest prefill load. Relax suffix capacity only for this
                // lower bound. Equality always reaches labeled admission.
                if !terminal {
                    let tail = (slots.len() - 1) as u64;
                    for j in 0..tail {
                        self.counts[i + 1 + j as usize] =
                            rest / tail + u64::from(j >= tail - rest % tail);
                    }
                }
                for (slot, &count) in self.slots.iter().zip(&self.counts) {
                    labeled[slot.rank] = count;
                }
                self.cuts_priced += 1;
                let price = (self.price)(&counts_to_ranges(labeled));
                if (self.objective)(&price).is_some_and(|value| value > self.best) {
                    continue;
                }
                if terminal {
                    self.labels(0, labeled, price);
                    return;
                }
            }
            self.intervals(i + 1, rest, labeled);
        }
    }
}

/// Exact contiguous rank-cut solver for uniform distinct-ID routing,
/// dispatching directly to the fastest proven exact subclass:
///
/// - `P == 1`: [`CutSubclass::SingleRank`]
/// - `P == 2`: [`CutSubclass::TwoRankScan`] — exact `O(E)` single-split scan
///   with symmetric same-class deduplication and ascending objective sorting
///   (preserving full tie sets and handling projection rejections).
/// - `P >= 3`: [`CutSubclass::UniformClassHistogram`] — speed-class histogram
///   decomposition with Pascal's-identity balanced-suffix lower bound and
///   complete labeled-cut witness recovery.
pub fn solve_uniform_cuts<K, P>(
    experts: u64,
    slots: &[RankCutSlot<K>],
    price: impl Fn(&[IndexRange]) -> P,
    objective: impl Fn(&P) -> Option<f64>,
    mut offer: impl FnMut(Vec<IndexRange>, P) -> bool,
) -> CutSearchReport
where
    K: Ord + Copy,
    P: Copy,
{
    let p = slots.len();
    let subclass = match p {
        0 | 1 => CutSubclass::SingleRank,
        2 => CutSubclass::TwoRankScan,
        _ => CutSubclass::UniformClassHistogram,
    };
    if experts == 0
        || p == 0
        || experts < p as u64
        || slots.iter().any(|s| s.limit == 0)
        || slots.iter().map(|s| u128::from(s.limit)).sum::<u128>() < u128::from(experts)
    {
        return CutSearchReport {
            subclass,
            cuts_priced: 0,
            cuts_offered: 0,
        };
    }

    if p == 1 {
        let ranges = vec![IndexRange::new(0, experts)];
        let priced = price(&ranges);
        let _ = offer(ranges, priced);
        return CutSearchReport {
            subclass: CutSubclass::SingleRank,
            cuts_priced: 1,
            cuts_offered: 1,
        };
    }

    if p == 2 {
        let (s0, s1) = if slots[0].rank == 0 {
            (slots[0], slots[1])
        } else {
            (slots[1], slots[0])
        };
        debug_assert_eq!((s0.rank, s1.rank), (0, 1));
        let low = 1u64.max(experts.saturating_sub(s1.limit));
        let high = s0.limit.min(experts - 1);
        if low > high {
            return CutSearchReport {
                subclass: CutSubclass::TwoRankScan,
                cuts_priced: 0,
                cuts_offered: 0,
            };
        }

        // Deduplicate symmetric `(a, b)` / `(b, a)` pricing when both ranks
        // belong to the same service equivalence class.
        let mut groups: Vec<(P, Option<f64>, Vec<u64>)> = Vec::new();
        let mut cuts_priced = 0usize;
        if s0.class == s1.class {
            let min_canon = low.min(experts - high);
            let max_canon = experts / 2;
            for a in min_canon..=max_canon {
                let b = experts - a;
                let mut orientations = Vec::with_capacity(2);
                if a >= low && a <= high {
                    orientations.push(a);
                }
                if b != a && b >= low && b <= high {
                    orientations.push(b);
                }
                if orientations.is_empty() {
                    continue;
                }
                let rep = orientations[0];
                let rep_ranges = [IndexRange::new(0, rep), IndexRange::new(rep, experts)];
                let priced = price(&rep_ranges);
                cuts_priced += 1;
                let obj = objective(&priced);
                groups.push((priced, obj, orientations));
            }
        } else {
            for n0 in low..=high {
                let ranges = [IndexRange::new(0, n0), IndexRange::new(n0, experts)];
                let priced = price(&ranges);
                cuts_priced += 1;
                let obj = objective(&priced);
                groups.push((priced, obj, vec![n0]));
            }
        }

        let all_scalar = groups.iter().all(|(_, obj, _)| obj.is_some());
        if all_scalar {
            groups.sort_by(|a, b| {
                a.1.unwrap()
                    .total_cmp(&b.1.unwrap())
                    .then_with(|| a.2[0].cmp(&b.2[0]))
            });
        }

        let mut best = f64::INFINITY;
        let mut cuts_offered = 0usize;
        for (priced, obj, orientations) in groups {
            if all_scalar {
                let val = obj.unwrap();
                if val > best {
                    break;
                }
                for n0 in orientations {
                    let ranges = vec![IndexRange::new(0, n0), IndexRange::new(n0, experts)];
                    cuts_offered += 1;
                    if offer(ranges, priced) {
                        best = best.min(val);
                    }
                }
            } else {
                for n0 in orientations {
                    let ranges = vec![IndexRange::new(0, n0), IndexRange::new(n0, experts)];
                    cuts_offered += 1;
                    let _ = offer(ranges, priced);
                }
            }
        }

        return CutSearchReport {
            subclass: CutSubclass::TwoRankScan,
            cuts_priced,
            cuts_offered,
        };
    }

    let mut ordered = slots.to_vec();
    let mut multiplicity = BTreeMap::new();
    for slot in &ordered {
        *multiplicity.entry(slot.class).or_insert(0usize) += 1;
    }
    // Largest equivalence class last exposes the longest balanceable suffix.
    ordered.sort_by_key(|s| (multiplicity[&s.class], s.class, s.limit, s.rank));
    let mut search = UniformHistogramSearch {
        slots: &ordered,
        counts: vec![0; ordered.len()],
        price: &price,
        objective: &objective,
        offer: &mut offer,
        best: f64::INFINITY,
        cuts_priced: 0,
        cuts_offered: 0,
    };
    search.intervals(0, experts, &mut vec![0; ordered.len()]);
    CutSearchReport {
        subclass: CutSubclass::UniformClassHistogram,
        cuts_priced: search.cuts_priced,
        cuts_offered: search.cuts_offered,
    }
}
