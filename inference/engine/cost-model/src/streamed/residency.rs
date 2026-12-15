//! Certified lower envelopes over a rectangular set of bank holdings.
//! The only workload here is the same planning prior as BankPrices.
//! In particular these bounds do not apply to live observations.
use super::{
    FormSeconds, HeldSlots, LayerLoad, PeriodCounts, ReadLine, RoutingModel, StreamedLayers,
    TierTransfer, generic_shares,
};
use std::collections::HashMap;

/// A partial assignment may relax remaining layers independently. These
/// envelopes are for pruning strictly worse completions only. Equality can
/// still be an optimum. A final quote always goes through BankPrices.
pub struct ResidencyBounds<'a> {
    plan: &'a StreamedLayers,
    layer_run: Vec<usize>,
    compute: FormSeconds,
    file_compute: f64,
    read: ReadLine,
    period: usize,
    layers: usize,
    decode: Vec<Run<Decode>>,
    prompt: Vec<Pass>,
}

struct Run<T> {
    routed: f64,
    counts: Vec<PeriodCounts>,
    layers: usize,
    // Entry i bounds every device count <= i, including zero.
    prefix: Vec<T>,
}

struct Decode {
    quote: (f64, f64),
    service: f64,
    link: f64,
    file_bytes: u128,
}

struct Pass {
    rows: f64,
    transfer: TierTransfer,
    costs: Vec<HashMap<u64, Stage>>,
    times: u64,
    compute: f64,
    runs: Vec<Run<Stage>>,
}

#[derive(Clone, Copy)]
struct Stage {
    tier: f64,
    file: f64,
}

// Nonnegative additions and multiplications by positive integers lose
// at most one relative epsilon per operation. Subnormal results of these
// operations are exact. Bernoulli bounds the product along the longest
// path from a layer's charge to the weighted sum, regardless of grouping.
fn rounded_sum_floor(x: f64, depth: usize) -> f64 {
    if !x.is_finite() || depth as u128 >= 1u128 << f64::MANTISSA_DIGITS.saturating_sub(1) {
        return 0.;
    }
    let factor = 1. - f64::EPSILON * depth as f64;
    (x * factor).next_down().max(0.)
}

fn period_mean_floor(sum: f64, period: usize, layers: usize) -> f64 {
    // Integer byte conversion, run count multiplier, sum across layers, multiplicity of a distinct
    // pattern and sum across patterns. Division is common and monotone.
    rounded_sum_floor(sum, layers + period + 3) / period as f64
}

impl StreamedLayers {
    pub(crate) fn streamed_floor(&self, compute: f64) -> f64 {
        // In step_no_ahead overlap is 1, head is 0 and service >= 0.
        // Charge the worst rounding on the no-wait timeline. Any route
        // already above compute stays above it. Below compute, let u be
        // the largest possible rounding unit. tau=compute/L loses <=u,
        // advance(t,tau,busy) loses <=3u in busy+(tau-(busy-t)).
        // Repeating a settled run subtracts route, multiplies by remaining
        // layers and adds to end, losing <=3u per repeated layer. This
        // also covers the simpler t+tau path. The weighted mean then
        // rounds each multiplicity and each addition once.
        let period = self.period_length();
        let layers = self.layers();
        let unit = compute.next_up() - compute;
        let losses = (1 + 3 + 3) * layers;
        let schedule = (compute - losses as f64 * unit).next_down().max(0.);
        let sum = (schedule * period as f64).next_down().max(0.);
        compute.min(rounded_sum_floor(sum, period + 1) / period as f64)
    }

    pub(crate) fn decode_envelope(
        &self,
        compute: FormSeconds,
        read: ReadLine,
    ) -> ResidencyBounds<'_> {
        let period = self.period_length();
        let mut layer = 0;
        let decode = self
            .runs
            .iter()
            .map(|run| {
                let lines = &self.lines[layer];
                layer += run.layers;
                let routed = run.model.routed(1.);
                let quiet = LayerLoad {
                    routed,
                    rows: run.choices as f64 / routed,
                    ..LayerLoad::default()
                };
                let mut best = Decode {
                    quote: (0., 0.),
                    service: f64::INFINITY,
                    link: f64::INFINITY,
                    file_bytes: u128::MAX,
                };
                let shares =
                    |v: usize| generic_shares(&run.model, v as f64 / run.experts as f64, 1.);
                let mut table = Vec::with_capacity(run.experts as usize + 1);
                let prefix = (0..=run.experts as usize)
                    .map(|v| {
                        let counts = PeriodCounts::of(&shares, routed, (v, 0), 1., period);
                        table.push(counts);
                        let (service, link) = counts.tier_means(lines, quiet, period);
                        best.service = best.service.min(service);
                        best.link = best.link.min(link);
                        best.file_bytes = best
                            .file_bytes
                            .min(counts.total as u128 * lines.host.record_bytes() as u128);
                        Decode {
                            quote: (service, link),
                            ..best
                        }
                    })
                    .collect();
                Run {
                    routed,
                    counts: table,
                    layers: run.layers,
                    prefix,
                }
            })
            .collect();
        ResidencyBounds {
            plan: self,
            layer_run: self
                .runs
                .iter()
                .enumerate()
                .flat_map(|(i, run)| std::iter::repeat_n(i, run.layers))
                .collect(),
            compute,
            file_compute: self.streamed_floor(compute.streamed),
            read,
            period,
            layers: self.layers(),
            decode,
            prompt: Vec::new(),
        }
    }
}

impl<T> Run<T> {
    fn at(&self, (v, h): (usize, usize)) -> PeriodCounts {
        let n = self.counts.len() - 1;
        let mut counts = self.counts[v.min(n)];
        counts.filed = counts
            .total
            .min(self.counts[v.saturating_add(h).min(n)].total);
        counts
    }
}

impl ResidencyBounds<'_> {
    pub(crate) fn add_pass(&mut self, rows: u64, times: u64, compute: f64, transfer: TierTransfer) {
        if times == 0 {
            return;
        }
        let rows = rows as f64;
        let mut layer = 0;
        let plan = self.plan;
        let mut stage_tables = Vec::with_capacity(plan.runs.len());
        let runs = plan
            .runs
            .iter()
            .map(|run| {
                let lines = &plan.lines[layer];
                layer += run.layers;
                let (routed, misses) = run.model.holding_curve(rows);
                let mut costs = HashMap::new();
                let mut best = Stage {
                    tier: f64::INFINITY,
                    file: f64::INFINITY,
                };
                let shares = |v: usize| super::Shares {
                    misses: misses[v],
                    requests: run.model.requests(v as f64 / run.experts as f64),
                };
                let mut table = Vec::with_capacity(run.experts as usize + 1);
                let prefix = (0..=run.experts as usize)
                    .map(|v| {
                        let counts = PeriodCounts::of(&shares, routed, (v, 0), rows, self.period);
                        table.push(counts);
                        let mut sum = Stage { tier: 0., file: 0. };
                        let layer_transfer = transfer.resolve_for_layer(&lines.host.tier);
                        for (n, steps) in counts.histogram(self.period) {
                            // All available immediately is optimistic even with a
                            // mix of tiers. Group moves obey max(ready, end)+move.
                            // With no host slots every miss is necessarily filed.
                            let cost = costs.entry(n).or_insert_with(|| Stage {
                                tier: lines.group_stage_with_dma(&self.read, layer_transfer, n, 0),
                                file: lines.group_stage_with_dma(&self.read, layer_transfer, 0, n),
                            });
                            let add = |x: f64, y: f64| {
                                (x + (y * steps as f64).next_down().max(0.))
                                    .next_down()
                                    .max(0.)
                            };
                            sum.tier = add(sum.tier, cost.tier);
                            sum.file = add(sum.file, cost.file);
                        }
                        best.tier = best.tier.min(sum.tier);
                        best.file = best.file.min(sum.file);
                        best
                    })
                    .collect();
                stage_tables.push(costs);
                Run {
                    routed,
                    counts: table,
                    layers: run.layers,
                    prefix,
                }
            })
            .collect();
        self.prompt.push(Pass {
            rows,
            transfer,
            costs: stage_tables,
            times,
            compute,
            runs,
        });
    }

    fn patterns<T>(
        &self,
        runs: &[Run<T>],
        held: &HeldSlots,
        rows: f64,
    ) -> Vec<(Vec<super::LayerRun>, usize)> {
        let cached = |i: usize, pair| (runs[i].routed, runs[i].at(pair));
        StreamedLayers::patterns(self.plan.fill_period(RoutingModel::GenericPrior, held, rows, Some(&cached)))
    }

    /// Exact BankPrices quote. The tables replace only the calculation of
    /// integer counts and independent service. Preserve coalescing, order,
    /// weighted period, floating-point grouping and the shared file queue.
    pub fn step_quote(&self, held: &HeldSlots) -> f64 {
        if self.plan.whole(held) {
            return self.compute.resident;
        }
        if !held.is_per_layer() {
            return self
                .plan
                .step_seconds(RoutingModel::GenericPrior, self.read, held, 1., self.compute)
                .total_seconds;
        }
        let (mut svc, mut link) = (0., 0.);
        for (i, &run_index) in self.layer_run.iter().enumerate() {
            let run = &self.decode[run_index];
            let pair = held.layer(i);
            if run.at(pair).filed != 0 {
                let patterns = self.patterns(&self.decode, held, 1.);
                return super::StreamedPeriod {
                    layers: self.plan,
                    kind: super::PeriodKind::WithFile(patterns),
                }
                .step_seconds(self.read, self.compute)
                .total_seconds;
            }
            let (s, l) = run.prefix[pair.0.min(run.prefix.len() - 1)].quote;
            svc += s;
            link += l;
        }
        (self.compute.streamed + svc).max(link)
    }

    /// Exact prompt price for the pass geometry of these bounds.
    pub fn prompt_quote(&self, held: &HeldSlots) -> f64 {
        let whole = self.plan.whole(held);
        self.prompt
            .iter()
            .map(|pass| {
                let reads = if whole {
                    0.
                } else {
                    let patterns = self.patterns(&pass.runs, held, pass.rows);
                    StreamedLayers::mean_stage(&patterns, |layer, tier, file| {
                        let costs = &pass.costs[self.layer_run[layer]];
                        if file == 0 {
                            costs[&tier].tier
                        } else if tier == 0 {
                            costs[&file].file
                        } else {
                            let lines = &self.plan.lines[layer];
                            let layer_transfer = pass.transfer.resolve_for_layer(&lines.host.tier);
                            lines.group_stage_with_dma(&self.read, layer_transfer, tier, file)
                        }
                    })
                };
                pass.times as f64 * (pass.compute + reads)
            })
            .fold(0., |sum, pass| sum + pass)
    }

    /// Lower bound when each layer's device and host holdings are at
    /// most those in upper. Set all_file_free only with proof every
    /// completion covers each layer's experts in device plus host. The
    /// layerwise service bound assumes concrete per-layer holdings.
    pub fn step_seconds(&self, upper: &HeldSlots, all_file_free: bool) -> f64 {
        let (mut service, mut link, mut bytes) = (0., 0., 0u128);
        let mut layer = 0;
        let mut whole_possible = true;
        for run in &self.decode {
            let e = run.prefix.len() - 1;
            for i in layer..layer + run.layers {
                let (v, h) = upper.layer(i);
                whole_possible &= v >= e;
                let costs = &run.prefix[v.min(e)];
                service += costs.service;
                link += costs.link;
                bytes = bytes.saturating_add(run.prefix[v.saturating_add(h).min(e)].file_bytes);
            }
            layer += run.layers;
        }
        let mut lower = if all_file_free && upper.is_per_layer() {
            // Same order and multiplicity as no_file_means for per-layer
            // grants. Independent minima are safe even at a queue switch.
            (self.compute.streamed + service).max(link)
        } else {
            // Fill's per-request differences telescope to the filed count
            // over a period. Count exact integer bytes before converting.
            let sum = (bytes as f64).next_down().max(0.);
            let mean = period_mean_floor(sum, self.period, self.layers);
            self.file_compute.max(mean * self.read.seconds_per_byte())
        };
        if whole_possible {
            lower = lower.min(self.compute.resident);
        }
        lower
    }

    /// Same ordered whole passes and partial tail as routed_prompt_seconds.
    pub fn prompt_seconds(&self, upper: &HeldSlots) -> f64 {
        self.prompt
            .iter()
            .map(|pass| {
                let mut layer = 0;
                let mut staged = 0.;
                for run in &pass.runs {
                    for i in layer..layer + run.layers {
                        let (v, h) = upper.layer(i);
                        let prices = run.prefix[v.min(run.prefix.len() - 1)];
                        let price = if h == 0 { prices.file } else { prices.tier };
                        staged = (staged + price).next_down().max(0.);
                    }
                    layer += run.layers;
                }
                let reads = period_mean_floor(staged, self.period, self.layers);
                pass.times as f64 * (pass.compute + reads)
            })
            .fold(0., |sum, pass| sum + pass)
    }
}
