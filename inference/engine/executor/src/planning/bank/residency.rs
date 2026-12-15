//! Exact funded residency search and its executable grow/shrink witnesses.
use super::{BankGroup, BankLayer};
#[cfg(test)]
use super::tests::SkewedTrace;
#[cfg(test)]
use magnitude_family_contracts::WeightScope;

/// Scalar coordinates name points on an installed legal resize path.
/// Coordinates have no ordering significance between two different plans.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidencyOrder {
    prefix: Vec<Vec<u64>>,
    max_slots: u64,
    prefill: Option<u64>,
}

impl ResidencyOrder {
    /// Historical density baseline used only by the comparison fixtures.
    #[cfg(test)]
    pub fn compute(
        groups: &[BankGroup],
        layers: &[BankLayer],
        decode_rows: u64,
        head_steps: u64,
        miss_s_per_byte: &[f64],
    ) -> Self {
        assert!(
            !groups.is_empty(),
            "invariant violated: a bank has at least one group"
        );
        assert_eq!(
            miss_s_per_byte.len(),
            layers.len(),
            "invariant violated: per-layer miss cost count must match streamed layers"
        );
        let group_widest: Vec<u64> = groups
            .iter()
            .map(|group| group.layers.max_of(|&idx| layers[idx].experts))
            .collect();
        // Single-group fast path: 1:1 identity `0..=widest`.
        if groups.len() == 1 {
            let widest = group_widest[0];
            let prefix = vec![(0..=widest).collect()];
            return Self {
                prefix,
                max_slots: widest,
                prefill: None,
            };
        }
        let max_possible: u64 = group_widest.iter().sum();
        let cap_steps = usize::try_from(max_possible).expect("total bank slots fit usize");
        let models: Vec<SkewedTrace> = layers
            .iter()
            .map(|layer| SkewedTrace::new(layer.experts, layer.selected))
            .collect();
        let workloads: Vec<(f64, f64)> = layers
            .iter()
            .map(|layer| layer_workload(layer.scope, decode_rows, head_steps))
            .collect();
        let mut current = vec![0u64; groups.len()];
        let mut prefix: Vec<Vec<u64>> = (0..groups.len())
            .map(|_| {
                let mut col = Vec::with_capacity(cap_steps + 1);
                col.push(0);
                col
            })
            .collect();
        let group_mv = |g: usize, v: u64| -> f64 {
            let mut active = 0u64;
            let mut sum = 0.0f64;
            for &layer_idx in groups[g].layers.iter() {
                let layer = &layers[layer_idx];
                if v < layer.experts {
                    active += 1;
                    let (passes, rows) = workloads[layer_idx];
                    let delta_u = passes * models[layer_idx].marginal_hits(v, rows);
                    let cost = miss_s_per_byte[layer_idx];
                    sum += delta_u * cost;
                }
            }
            if active == 0 {
                0.0
            } else {
                sum / active as f64
            }
        };
        let mut next_mv: Vec<f64> = (0..groups.len())
            .map(|g| {
                if current[g] < group_widest[g] {
                    group_mv(g, 0)
                } else {
                    -1.0
                }
            })
            .collect();
        let mut total_steps = 0usize;
        while current.iter().zip(&group_widest).any(|(&c, &w)| c < w) {
            // Find the maximum marginal value per VRAM byte across all
            // unfinished groups, then advance every group tied at that
            // maximum together (so identical-workload mixed-quant target
            // groups advance 1:1 in lockstep with `max_slots == widest`,
            // while groups with distinct `MV` advance one at a time).
            let mut best_mv = -1.0f64;
            for g in 0..groups.len() {
                if current[g] < group_widest[g] && next_mv[g] > best_mv {
                    best_mv = next_mv[g];
                }
            }
            for g in 0..groups.len() {
                if current[g] < group_widest[g] && best_mv == next_mv[g] {
                    current[g] += 1;
                    next_mv[g] = if current[g] < group_widest[g] {
                        group_mv(g, current[g])
                    } else {
                        -1.0
                    };
                }
            }
            for (g, col) in prefix.iter_mut().enumerate() {
                col.push(current[g]);
            }
            total_steps += 1;
        }
        let max_slots = u64::try_from(total_steps).expect("total steps fit u64");
        debug_assert!(
            prefix
                .iter()
                .zip(&group_widest)
                .all(|(col, &w)| col.len() == total_steps + 1 && col[total_steps] == w),
            "invariant violated: ResidencyOrder must end at every group's widest expert count"
        );
        Self {
            prefix,
            max_slots,
            prefill: None,
        }
    }

    /// Before pricing, a requested slot count means that many records
    /// per layer. No rates or relative group priorities are inferred.
    pub fn default_for(groups: &[BankGroup], layers: &[BankLayer]) -> Self {
        let widths = groups
            .iter()
            .map(|group| group.layers.max_of(|&idx| layers[idx].experts))
            .collect::<Vec<_>>();
        let max_slots = *widths.iter().max().expect("a bank has a group");
        let prefix = widths
            .into_iter()
            .map(|width| (0..=max_slots).map(|v| v.min(width)).collect())
            .collect();
        Self {
            prefix,
            max_slots,
            prefill: None,
        }
    }

    /// Maximum 1D coordinate where every group holds all of its experts.
    pub fn max_slots(&self) -> u64 {
        self.max_slots
    }

    /// O(1) lookup of VRAM slots per layer committed for `group` at bank
    /// coordinate `slots`.
    pub fn group_slots(&self, group: usize, slots: u64) -> u64 {
        let index = usize::try_from(slots.min(self.max_slots)).expect("slots fit usize");
        self.prefix[group][index]
    }

    /// O(1) lookup of VRAM slots committed for `layer` at bank coordinate
    /// `slots`.
    pub fn layer_slots(&self, layer: &BankLayer, slots: u64) -> u64 {
        self.group_slots(layer.group, slots).min(layer.experts)
    }
}

/// `(passes_per_round, rows_per_pass)` for a streamed layer's scope:
/// - Target layers run 1 verify pass of `decode_rows` rows per round.
/// - Separate block-diffusion draft layers (`DraftSublayer`, e.g. DSpark /
///   DFlash) run 1 parallel block pass of `(decode_rows - 1).max(1)` rows per
///   round.
/// - Embedded causal MTP head layers (`HeadSublayer`) run `head_steps` chained
///   single-row passes per round.
#[cfg(test)]
fn layer_workload(scope: WeightScope, decode_rows: u64, head_steps: u64) -> (f64, f64) {
    match scope {
        WeightScope::DraftSublayer(_) => (1.0, decode_rows.saturating_sub(1).max(1) as f64),
        WeightScope::HeadSublayer(_) => (head_steps.max(1) as f64, 1.0),
        _ => (1.0, decode_rows.max(1) as f64),
    }
}

use super::{BankTier, ExpertBankPlan};
use magnitude_cost_model::{BankPrices, HeldSlots};
use std::cmp::Reverse;
use std::collections::BTreeMap;

/// A grant in physical group coordinates. Charge each physical stack once,
/// but price every visit. The host grant belongs to the decode reference
/// and survives prompt shrink.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ResidencyAllocation {
    groups: Vec<u64>,
    device: u64,
    host_growth: u64,
    host_slots: u64,
    records: u64,
    whole: bool,
}

impl ResidencyAllocation {
    pub(crate) fn whole(&self) -> bool {
        self.whole
    }
    pub(crate) fn device_bytes(&self) -> u64 {
        self.device
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.device + self.host_growth
    }
    fn layer(&self, layer: &BankLayer) -> u64 {
        self.groups[layer.group].min(layer.experts)
    }

    fn fits(&self, decode: &Self) -> bool {
        self.groups.iter().zip(&decode.groups).all(|(p, d)| p <= d)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ResidencyChoice {
    pub decode: ResidencyAllocation,
    pub prefill: ResidencyAllocation,
    limits: Limits,
}

#[derive(Clone, Copy, Debug)]
struct Limits {
    decode: u64,
    prefill: u64,
    cap: u64,
    steps: f64,
    requests: f64,
    park: f64,
    read_delta: f64,
}

impl Limits {
    fn objective(self, decode: f64, prompt: f64) -> f64 {
        self.steps * (decode + self.read_delta) + self.requests * (prompt + self.park)
    }
}

#[derive(Debug)]
struct Decode {
    grant: ResidencyAllocation,
    seconds: f64,
    family: usize,
    first_prompt: usize,
}

/// Store one prompt table per host shape, not all (decode, prompt) pairs.
/// Any equality, including one induced by rounding the final sum, can be
/// reconstructed by replaying the same addition at the selected decode.
#[derive(Debug)]
pub(crate) struct ResidencyFrontier {
    limits: Limits,
    best: f64,
    decodes: Vec<Decode>,
    prompts: Vec<Vec<(ResidencyAllocation, f64)>>,
}

impl ResidencyFrontier {
    pub(crate) fn best_seconds(&self) -> Option<f64> {
        (!self.decodes.is_empty()).then_some(self.best)
    }

    fn retain(
        &mut self,
        grant: ResidencyAllocation,
        family: usize,
        seconds: f64,
        prompt: f64,
    ) -> Result<(), String> {
        let total = self.limits.objective(seconds, prompt);
        if !total.is_finite() || total < 0. {
            return Err("invalid bank occupancy service time".into());
        }
        if total < self.best {
            self.best = total;
            self.decodes.clear();
        }
        if total == self.best {
            self.decodes.push(Decode {
                grant,
                seconds,
                family,
                first_prompt: if family == 0 {
                    self.prompts[0].len() - 1
                } else {
                    0
                },
            });
        }
        Ok(())
    }

    pub(crate) fn choices(&self) -> impl Iterator<Item = ResidencyChoice> + '_ {
        self.decodes.iter().flat_map(move |d| {
            self.prompts[d.family]
                .iter()
                .skip(d.first_prompt)
                .take(if d.family == 0 { 1 } else { usize::MAX })
                .filter_map(move |(p, prompt)| {
                    // The runtime takes the rightmost affordable coordinate.
                    // When decode itself fits at prompt, that coordinate is D.
                    if (d.grant.device <= self.limits.prefill && p.groups != d.grant.groups)
                        || !p.fits(&d.grant)
                        || self.limits.objective(d.seconds, *prompt) != self.best
                    {
                        return None;
                    }
                    let mut prefill = p.clone();
                    prefill.host_growth = d.grant.host_growth;
                    prefill.host_slots = d.grant.host_slots;
                    Some(ResidencyChoice {
                        decode: d.grant.clone(),
                        prefill,
                        limits: self.limits,
                    })
                })
        })
    }

    fn finish(&mut self) {
        let key = |d: &Decode| {
            let p = &self.prompts[d.family][d.first_prompt].0;
            (
                d.grant.bytes(),
                p.device + d.grant.host_growth,
                Reverse(d.grant.records),
                Reverse(p.records),
            )
        };
        self.decodes.sort_unstable_by(|a, b| {
            key(a)
                .cmp(&key(b))
                .then_with(|| a.grant.groups.cmp(&b.grant.groups))
        });
    }
}

/// Enumerate a down-set lazily. An over-budget partial assignment excludes
/// every extension because all remaining groups start at their physical
/// minima. This argument concerns bytes only. Service need not be monotone.
fn visit_funded(
    slots: &mut [u64],
    upper: &[u64],
    group: usize,
    charge: &impl Fn(&[u64]) -> Result<u64, String>,
    limit: u64,
    visit: &mut impl FnMut(&[u64], u64, usize) -> Result<bool, String>,
) -> Result<(), String> {
    let start = slots[group];
    let mut lo = start;
    let mut hi = upper[group];
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        slots[group] = mid;
        if charge(slots)? <= limit {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    for offset in 0..=lo - start {
        slots[group] = lo - offset;
        let bytes = charge(slots)?;
        if bytes > limit {
            break;
        }
        if visit(slots, bytes, group + 1)? && group + 1 < slots.len() {
            visit_funded(slots, upper, group + 1, charge, limit, visit)?;
        }
    }
    slots[group] = start;
    Ok(())
}

/// A range minimum over the funded, non-eliminated prompt witnesses in
/// commitment order. The componentwise floor is only a rejection bound.
/// Only a real witness can settle a query. Subtrees dominated for one D
/// remain available for every other D and for tie reconstruction.
struct PromptRange {
    low: Vec<u64>,
    least: usize,
    branch: Option<Box<[PromptRange; 2]>>,
}

type Prompt = (ResidencyAllocation, f64);

impl PromptRange {
    fn of(points: &[Prompt], start: usize, end: usize) -> Self {
        if end == start + 1 {
            return Self {
                low: points[start].0.groups.clone(),
                least: start,
                branch: None,
            };
        }
        let mid = start + (end - start) / 2;
        let a = Self::of(points, start, mid);
        let b = Self::of(points, mid, end);
        let low = a.low.iter().zip(&b.low).map(|(&x, &y)| x.min(y)).collect();
        let least = if points[a.least].1 <= points[b.least].1 {
            a.least
        } else {
            b.least
        };
        Self {
            low,
            least,
            branch: Some(Box::new([a, b])),
        }
    }

    fn below(&self, d: &ResidencyAllocation) -> bool {
        self.low.iter().zip(&d.groups).all(|(p, d)| p <= d)
    }

    fn minimum(&self, points: &[Prompt], d: &ResidencyAllocation, best: f64) -> f64 {
        let (p, time) = &points[self.least];
        if *time >= best || !self.below(d) {
            return best;
        }
        if p.fits(d) {
            return *time;
        }
        let [a, b] = self.branch.as_deref().expect("a feasible leaf fits");
        let (a, b) = if points[a.least].1 <= points[b.least].1 {
            (a, b)
        } else {
            (b, a)
        };
        b.minimum(points, d, a.minimum(points, d, best))
    }

    fn first(&self, points: &[Prompt], d: &Decode, limits: Limits, score: f64) -> Option<usize> {
        if !self.below(&d.grant) || limits.objective(d.seconds, points[self.least].1) > score {
            return None;
        }
        match self.branch.as_deref() {
            None => Some(self.least),
            Some([a, b]) => a
                .first(points, d, limits, score)
                .or_else(|| b.first(points, d, limits, score)),
        }
    }
}

impl ExpertBankPlan {
    pub(crate) fn held_slots_at(&self, grant: &ResidencyAllocation, host: u64) -> HeldSlots {
        self.holdings(|layer| grant.layer(layer), host)
    }

    fn allocation_charge(&self, groups: &[u64]) -> Result<u64, String> {
        self.records_charge(BankTier::Bank, |g| self.group_records(g, groups[g]))
    }

    fn group_floor(&self) -> Vec<u64> {
        (0..self.groups().len())
            .map(|g| {
                let least = self.least_records(g);
                let mut lo = 0;
                let mut hi = self.widest_member(g);
                while lo < hi {
                    let mid = lo + (hi - lo).div_ceil(2);
                    if self.group_records(g, mid) == least {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                lo
            })
            .collect()
    }

    fn priced_holdings(&self, grant: &ResidencyAllocation, host: &[u64]) -> HeldSlots {
        HeldSlots::per_layer(
            self.layers()
                .iter()
                .zip(host)
                .map(|(layer, &h)| {
                    let v = grant.layer(layer);
                    (v as usize, h.min(layer.experts - v) as usize)
                })
                .collect(),
        )
    }

    /// Exact within one fixed path, pass, and physical grant. A single
    /// host shape is the vector of per-visit supplied records. In particular
    /// a device-whole layer that owns no tier at decode cannot magically
    /// acquire tier backing during prompt shrink.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn residency_frontier(
        &self,
        decode_limit: u64,
        prefill_limit: u64,
        host_growth: u64,
        cap_resident_bytes: u64,
        prices: &BankPrices,
        launches: u64,
        park_seconds: f64,
        read_delta: f64,
        mut accepts_decode: impl FnMut(&ResidencyAllocation) -> Result<bool, String>,
    ) -> Result<ResidencyFrontier, String> {
        let rates = prices.rates();
        let limits = Limits {
            decode: decode_limit.min(cap_resident_bytes),
            prefill: prefill_limit.min(decode_limit),
            cap: cap_resident_bytes,
            steps: rates.decode_steps_per_s,
            requests: rates.requests_per_s,
            park: park_seconds,
            read_delta,
        };
        if ![limits.steps, limits.requests, limits.park]
            .into_iter()
            .all(|x| x.is_finite() && x >= 0.)
            || !read_delta.is_finite()
        {
            return Err("invalid residency workload".into());
        }
        let mut result = ResidencyFrontier {
            limits,
            best: f64::INFINITY,
            decodes: Vec::new(),
            prompts: Vec::new(),
        };
        let upper = (0..self.groups().len())
            .map(|g| self.widest_member(g))
            .collect::<Vec<_>>();
        let floor = self.group_floor();
        if self.allocation_charge(&floor)? > limits.prefill.min(limits.decode) {
            return Ok(result);
        }
        let grant_at = |slots: &[u64], device| ResidencyAllocation {
            groups: slots.to_vec(),
            device,
            host_growth: 0,
            host_slots: 0,
            whole: slots == upper.as_slice(),
            records: self
                .layers()
                .stack_representatives()
                .iter()
                .map(|&i| self.layers()[i].experts.min(slots[self.layers()[i].group]))
                .sum(),
        };
        let bounds = prices.residency_bounds(launches);
        let h_max = if self.tiered() {
            self.host_cap
                .map_or(self.widest().get(), |cap| cap.min(self.widest().get()))
        } else {
            0
        };
        // Full backing even at the most expensive decode point. A whole
        // device layer can never need a file at decode, even without a host.
        let file_free = if h_max == self.widest().get() {
            let full = self.host_charge_for(|_| 0, h_max, self.paths)?;
            full <= host_growth.min(limits.cap - limits.decode)
        } else {
            false
        };
        // Family zero contains the candidates whose decode grant is also
        // affordable during prompt. They require no subvector table.
        result.prompts.push(Vec::new());
        let mut families = BTreeMap::<Vec<u64>, Vec<(ResidencyAllocation, f64)>>::new();
        let mut incumbent = f64::INFINITY;
        let mut optimistic = upper.clone();
        let mut start = floor.clone();
        visit_funded(
            &mut start,
            &upper,
            0,
            &|v| self.allocation_charge(v),
            limits.decode,
            &mut |slots, device, fixed| {
                if incumbent.is_finite() {
                    optimistic[..fixed].copy_from_slice(&slots[..fixed]);
                    optimistic[fixed..].copy_from_slice(&upper[fixed..]);
                    let generous = HeldSlots::per_layer(
                        self.layers()
                            .iter()
                            .map(|l| {
                                (
                                    optimistic[l.group].min(l.experts) as usize,
                                    h_max.min(l.experts) as usize,
                                )
                            })
                            .collect(),
                    );
                    let lower = limits.objective(
                        bounds.step_seconds(&generous, file_free),
                        bounds.prompt_seconds(&generous),
                    );
                    // Only a strict loss prunes. Neither score nor the chosen
                    // distribution of holdings has to vary monotonically.
                    if lower > incumbent {
                        return Ok(false);
                    }
                }
                if fixed < slots.len() {
                    return Ok(true);
                }
                let mut grant = grant_at(slots, device);
                if self.tiered() {
                    let held = |l: &BankLayer| if grant.whole { 0 } else { grant.layer(l) };
                    let max = self
                        .layers()
                        .iter()
                        .filter(|l| held(l) < l.experts)
                        .map(|l| l.experts)
                        .max()
                        .unwrap_or(0);
                    let charge = |h| self.host_charge_for(held, h, self.paths);
                    let base = charge(0)?;
                    let mut hi = self.host_cap.map_or(max, |cap| cap.min(max));
                    let mut lo = 0;
                    // A whole bank can acquire tier rights after a later
                    // shrink. No host records are committed at decode, and
                    // asynchronous growth cannot be credited at prompt.
                    let budget = if grant.whole {
                        limits.cap - device
                    } else {
                        host_growth.min(limits.cap - device)
                    };
                    while lo < hi {
                        let mid = lo + (hi - lo).div_ceil(2);
                        if charge(mid)? - base <= budget {
                            lo = mid;
                        } else {
                            hi = mid - 1;
                        }
                    }
                    grant.host_growth = if grant.whole { 0 } else { charge(lo)? - base };
                    grant.host_slots = lo;
                }
                if !accepts_decode(&grant)? {
                    return Ok(false);
                }
                let host = self
                    .layers()
                    .iter()
                    .map(|l| self.host_for_layer(l, grant.layer(l), grant.host_slots))
                    .collect::<Vec<_>>();
                let held = self.priced_holdings(&grant, &host);
                let seconds = bounds.step_quote(&held);
                if !seconds.is_finite() || seconds < 0. {
                    return Err("invalid decode residency time".into());
                }
                if device <= limits.prefill {
                    let prompt = bounds.prompt_quote(&held);
                    if !prompt.is_finite() || prompt < 0. {
                        return Err("invalid prompt residency time".into());
                    }
                    incumbent = incumbent.min(limits.objective(seconds, prompt));
                    if limits.objective(seconds, prompt) > incumbent {
                        return Ok(false);
                    }
                    if limits.objective(seconds, prompt) < result.best {
                        result.prompts[0].clear();
                    }
                    result.prompts[0].push((grant.clone(), prompt));
                    result.retain(grant, 0, seconds, prompt)?;
                } else {
                    if incumbent.is_infinite() {
                        // Quote an executable shrink from this D before
                        // branching. Along this path only bytes are ordered.
                        // Its quoted score is an attainable upper bound.
                        let at = |level| {
                            floor
                                .iter()
                                .zip(slots)
                                .map(|(&lo, &hi)| hi.min(lo.max(level)))
                                .collect::<Vec<_>>()
                        };
                        let mut lo = 0;
                        let mut hi = self.widest().get();
                        while lo < hi {
                            let mid = lo + (hi - lo).div_ceil(2);
                            if self.allocation_charge(&at(mid))? <= limits.prefill {
                                lo = mid;
                            } else {
                                hi = mid - 1;
                            }
                        }
                        let groups = at(lo);
                        let seed = grant_at(&groups, self.allocation_charge(&groups)?);
                        let prompt = bounds.prompt_quote(&self.priced_holdings(&seed, &host));
                        if !prompt.is_finite() || prompt < 0. {
                            return Err("invalid prompt residency time".into());
                        }
                        incumbent = limits.objective(seconds, prompt);
                    }
                    families.entry(host).or_default().push((grant, seconds));
                }
                Ok(false)
            },
        )?;
        for (host, candidates) in families {
            // A prompt is funded only up to the surviving decodes' envelope.
            let mut max = floor.clone();
            for (grant, _) in &candidates {
                for (v, &d) in max.iter_mut().zip(&grant.groups) {
                    *v = (*v).max(d);
                }
            }
            let min_step = candidates
                .iter()
                .map(|(_, s)| *s)
                .fold(f64::INFINITY, f64::min);
            let mut prompts = Vec::new();
            let family = result.prompts.len();
            visit_funded(
                &mut start,
                &max,
                0,
                &|v| self.allocation_charge(v),
                limits.prefill,
                &mut |slots, device, fixed| {
                    optimistic[..fixed].copy_from_slice(&slots[..fixed]);
                    optimistic[fixed..].copy_from_slice(&max[fixed..]);
                    // The upper bound for host must retain the un-clamped
                    // decode grant, as smaller P can use more of that tier.
                    let generous = HeldSlots::per_layer(
                        self.layers()
                            .iter()
                            .zip(&host)
                            .map(|(l, &h)| {
                                (optimistic[l.group].min(l.experts) as usize, h as usize)
                            })
                            .collect(),
                    );
                    if limits.objective(min_step, bounds.prompt_seconds(&generous)) > incumbent {
                        return Ok(false);
                    }
                    if fixed < slots.len() {
                        return Ok(true);
                    }
                    let p = grant_at(slots, device);
                    let seconds = bounds.prompt_quote(&self.priced_holdings(&p, &host));
                    if !seconds.is_finite() || seconds < 0. {
                        return Err("invalid prompt residency time".into());
                    }
                    if limits.objective(min_step, seconds) <= incumbent {
                        prompts.push((p, seconds));
                    }
                    Ok(false)
                },
            )?;
            if prompts.is_empty() {
                continue;
            }
            prompts.sort_unstable_by(|(a, _), (b, _)| {
                (a.device, Reverse(a.records), &a.groups).cmp(&(
                    b.device,
                    Reverse(b.records),
                    &b.groups,
                ))
            });
            let range = PromptRange::of(&prompts, 0, prompts.len());
            for (grant, seconds) in candidates {
                let prompt = range.minimum(&prompts, &grant, f64::INFINITY);
                if !prompt.is_finite() {
                    continue;
                }
                result.retain(grant, family, seconds, prompt)?;
                incumbent = incumbent.min(result.best);
            }
            for d in result
                .decodes
                .iter_mut()
                .rev()
                .take_while(|d| d.family == family)
            {
                d.first_prompt = range
                    .first(&prompts, d, limits, result.best)
                    .expect("a priced decode minimum has a funded prompt witness");
            }
            result.prompts.push(prompts);
        }
        result.finish();
        Ok(result)
    }

    /// Freeze the selected anchors only after comparison. This is a
    /// serialization of one legal shrink/grow witness, not a restriction on
    /// the vectors considered by the solver. No intermediate point may take
    /// a phase past its own anchor while that phase's room is unchanged.
    pub(crate) fn with_residency(
        &self,
        choice: &ResidencyChoice,
        ceiling_bytes: u64,
    ) -> Result<Self, String> {
        let d = &choice.decode;
        let p = &choice.prefill;
        let ceiling_bytes = ceiling_bytes.min(choice.limits.cap - d.host_growth);
        if d.device > ceiling_bytes
            || self.allocation_charge(&d.groups)? != d.device
            || self.allocation_charge(&p.groups)? != p.device
            || !p.fits(d)
        {
            return Err("residency grant changed before installation".into());
        }
        let floor = self.group_floor();
        let upper = (0..self.groups().len())
            .map(|g| self.widest_member(g))
            .collect::<Vec<_>>();
        let mut order = ResidencyOrder {
            prefix: vec![vec![0]; upper.len()],
            max_slots: 0,
            prefill: None,
        };
        let mut segment =
            |from: &[u64], to: &[u64], skip_through: Option<u64>| -> Result<u64, String> {
                let mut current = from.to_vec();
                while current != to {
                    for (value, &end) in current.iter_mut().zip(to) {
                        assert!(*value <= end, "a bank can only grow toward its next anchor");
                        if *value < end {
                            *value += 1;
                        }
                    }
                    if current != to {
                        if let Some(bound) = skip_through {
                            if self.allocation_charge(&current)? <= bound {
                                continue;
                            }
                        }
                    }
                    for (column, &value) in order.prefix.iter_mut().zip(&current) {
                        column.push(value);
                    }
                    order.max_slots += 1;
                }
                Ok(order.max_slots)
            };
        segment(&vec![0; upper.len()], &floor, None)?;
        let prefill = segment(&floor, &p.groups, None)?;
        let decode = segment(&p.groups, &d.groups, Some(choice.limits.prefill))?;
        segment(&d.groups, &upper, Some(choice.limits.decode))?;
        order.prefill = Some(prefill);
        let mut bank = self.clone();
        bank.residency = order;
        bank.slots = decode;
        bank.resident = d.whole;
        if bank.tiered() {
            bank.host_cap = Some(d.host_slots);
            bank.host_slots = d.host_slots.min(bank.host_saturation_at(decode));
        }
        bank.ceiling = decode;
        for s in decode + 1..=bank.max_slots() {
            let charge = bank.resident_charge(s)?;
            if charge <= choice.limits.decode || charge > ceiling_bytes {
                break;
            }
            bank.ceiling = s;
        }
        Ok(bank)
    }

    pub(crate) fn prefill_slots(&self) -> u64 {
        self.residency.prefill.unwrap_or(self.slots)
    }
}
