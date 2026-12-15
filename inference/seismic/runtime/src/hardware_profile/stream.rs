//! A stream observation is useful for pricing only with evidence that the
//! measured traversal reaches beyond a resident set. This is a ranking input.
//! Cache replacement, compression, concurrency and physical bus traffic are
//! not determined by a timing experiment.

use seismic_operand::SampledRate;
use seismic_topology::CacheSize;
use serde::{Deserialize, Serialize};

use super::round_sig3;

type Samples = [f64; 5];

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
enum CacheEvidence {
    Reported(u64),
    /// At these two largest footprints the observed ranges intersect.
    /// At a smaller footprint every sample was faster than either large set.
    Observed {
        reported_bytes: u64,
        half: Samples,
        hot_bytes: u64,
        hot: Samples,
    },
}

/// Sustained useful read bandwidth on the observed large-set regime, in GB/s.
/// The full working set is read exactly once per sample. Each sample has the
/// same launch geometry and timing boundary as its controls.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamMeasurement {
    bytes: u64,
    rates: Samples,
    cache: CacheEvidence,
}

fn ordered(samples: &Samples) -> bool {
    samples[0] > 0.0 && samples[4].is_finite() && samples.is_sorted()
}

/// Three directly measured warm one-pass traversals under identical probe
/// geometry. Exact matches only. No assumption about the serving cache tier
/// or interpolation across unobserved footprints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkingSetResponse {
    hot: (u64, Samples),
    middle: (u64, Samples),
    large: (u64, Samples),
}

impl WorkingSetResponse {
    pub fn traversals(self) -> [(u64, Samples); 3] {
        [self.hot, self.middle, self.large]
    }

    pub fn at(self, bytes: u64) -> Result<SampledRate, String> {
        self.traversals()
            .into_iter()
            .find(|(size, _)| *size == bytes)
            .map(|(_, rates)| interval(rates))
            .ok_or_else(|| format!("no observation for a primed {bytes}-byte stream"))
    }
}

fn interval(rates: Samples) -> SampledRate {
    let [lo, _, nominal, _, hi] = rates.map(round_sig3);
    SampledRate::new(lo, nominal, hi, rates.len() as u32).expect("validated stream samples")
}

impl StreamMeasurement {
    pub fn working_set_response(self) -> Result<WorkingSetResponse, &'static str> {
        let CacheEvidence::Observed {
            half,
            hot_bytes,
            hot,
            ..
        } = self.cache
        else {
            return Err("no matched working-set controls");
        };
        if !self.valid() {
            return Err("invalid working-set controls");
        }
        Ok(WorkingSetResponse {
            hot: (hot_bytes, hot),
            middle: (self.bytes / 2, half),
            large: (self.bytes, self.rates),
        })
    }

    /// Record measurements of a traversal spanning at least two reported
    /// last-level cache capacities. At most one capacity could have been
    /// resident before this pass on that cache, even under ideal replacement.
    pub fn from_reported_cache(bytes: u64, capacity: u64, mut rates: Samples) -> Option<Self> {
        rates.sort_by(f64::total_cmp);
        let observation = Self {
            bytes,
            rates,
            cache: CacheEvidence::Reported(capacity),
        };
        observation.valid().then_some(observation)
    }

    pub(super) fn valid(self) -> bool {
        if !ordered(&self.rates) || !self.bytes.is_multiple_of(16) {
            return false;
        }
        match self.cache {
            CacheEvidence::Reported(capacity) => capacity > 0 && capacity <= self.bytes / 2,
            CacheEvidence::Observed {
                reported_bytes,
                half,
                hot_bytes,
                hot,
            } => {
                self.bytes / 2 > reported_bytes
                    && hot_bytes > 0
                    && hot_bytes <= self.bytes / 4
                    && ordered(&half)
                    && ordered(&hot)
                    && half[0] <= self.rates[4]
                    && self.rates[0] <= half[4]
                    && hot[0] > half[4].max(self.rates[4])
            }
        }
    }

    pub fn working_set_bytes(self) -> u64 {
        self.bytes
    }

    /// Which cache the opening actually reported. A working-set knee does
    /// not identify the lowest visible memory tier.
    pub fn cache_report(self) -> CacheSize {
        match self.cache {
            CacheEvidence::Reported(bytes) => CacheSize {
                bytes,
                is_last_level: true,
            },
            CacheEvidence::Observed { reported_bytes, .. } => CacheSize {
                bytes: reported_bytes,
                is_last_level: false,
            },
        }
    }

    /// Only a traversal beyond a reported last-level cache is attributed
    /// to the external store. Inferred transitions can rank similar reads.
    pub fn is_external_tier(self) -> bool {
        self.cache_report().is_last_level
    }

    pub(crate) fn external_tier(self) -> Option<Self> {
        self.is_external_tier().then_some(self)
    }

    pub(crate) fn operation(self) -> String {
        match self.cache {
            CacheEvidence::Reported(llc) => format!("stream:bytes={}:llc={llc}", self.bytes),
            CacheEvidence::Observed {
                hot_bytes,
                reported_bytes,
                ..
            } => {
                format!(
                    "working_set_stream:bytes={}:reported={reported_bytes}:hot={hot_bytes}",
                    self.bytes
                )
            }
        }
    }

    pub fn measured_knee_bytes(self) -> Option<u64> {
        match self.cache {
            CacheEvidence::Reported(_) => None,
            CacheEvidence::Observed { hot_bytes, .. } => Some(hot_bytes),
        }
    }

    /// Nominal useful read rate for the observed footprint.
    pub fn nominal_gb_s(self) -> f64 {
        round_sig3(self.rates[2])
    }

    pub fn interval(self) -> SampledRate {
        interval(self.rates)
    }

    pub fn relative_iqr(self) -> Option<f32> {
        seismic_measure::probes::relative_iqr(&self.rates)
    }
}

/// Descending working-set knots from `bytes` down to `>= minimum`, inserting a
/// `1.5×` half-octave midpoint (`lo + (hi - lo) / 2`) aligned down to `align`
/// in every octave interval `[lo, hi]`.
///
/// Preserves exact endpoints (`bytes` first, smallest valid halving last),
/// strict descending order, and required byte alignment (`16 * workers` on CPU,
/// `16` on GPU).
pub(super) fn working_set_knots(bytes: u64, minimum: u64, align: u64) -> Vec<u64> {
    let align = align.max(16);
    if minimum == 0 || bytes < minimum || !bytes.is_multiple_of(align) {
        return Vec::new();
    }
    let mut octaves = vec![bytes];
    let mut size = bytes / 2;
    while size >= minimum && size.is_multiple_of(align) {
        octaves.push(size);
        size /= 2;
    }
    let mut knots = Vec::with_capacity(octaves.len() * 2);
    for pair in octaves.windows(2) {
        let [hi, lo] = [pair[0], pair[1]];
        knots.push(hi);
        let raw_mid = lo + (hi - lo) / 2;
        let mid = (raw_mid / align) * align;
        if mid > lo && mid < hi && mid >= minimum {
            knots.push(mid);
        }
    }
    knots.push(*octaves.last().expect("nonempty octave spine"));
    knots
}

/// Time a *single* pass after an untimed traversal of the same range. Across
/// the full pass each input address is unique. A warmup or replay never adds
/// to the footprint. The actual allocated size, including any fallback, wins.
///
/// Without a reported capacity we require both an observed regime change and
/// a second, larger footprint in the slower regime. If the largest two ranges
/// disagree, the probe cannot distinguish a cache transition from noise.
#[cfg(test)]
pub(super) fn measure<E>(
    bytes: u64,
    cache: CacheSize,
    minimum: u64,
    seconds: impl FnMut(u64) -> Result<f64, E>,
) -> Result<Option<StreamMeasurement>, E> {
    measure_observed(bytes, cache, minimum, 16, seconds, None)
}

/// Maximum relative harmonic-time prediction error permitted across an
/// adjacent knot interval before adaptive bisection refines it.
const PREDICTION_ERROR_TOLERANCE: f64 = 0.05;
/// Maximum recursive bisections per cliff interval (narrows a `1.5×` interval
/// by `8×` while bounding extra calibration probes per transition).
const MAX_BISECT_DEPTH: u8 = 3;
/// Hard deterministic cap on total adaptively inserted knots across one sweep.
const MAX_EXTRA_KNOTS: usize = 16;

/// A steep working-set interval that remained above [`PREDICTION_ERROR_TOLERANCE`]
/// and above replicate noise when bisection hit its deterministic cap or byte
/// alignment floor. Deterministically rederived from any sorted slice of
/// [`seismic_operand::ReadObservation`] via [`unresolved_cliffs`] so fresh and
/// restored profiles report identical unresolved intervals with zero redundant
/// serialized state.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnresolvedCliff {
    pub lo_bytes: u64,
    pub hi_bytes: u64,
    pub lo_rate_gb_s: f64,
    pub hi_rate_gb_s: f64,
    pub max_pred_err: f64,
    pub replicate_noise: f64,
}

impl UnresolvedCliff {
    /// True iff `bytes` lies strictly inside this unresolved cliff interval
    /// `(lo_bytes, hi_bytes)`.
    pub const fn contains_interior(self, bytes: u64) -> bool {
        bytes > self.lo_bytes && bytes < self.hi_bytes
    }

    /// True iff this cliff's open byte interval `(lo_bytes, hi_bytes)` overlaps
    /// `other`'s open byte interval `(other.lo_bytes, other.hi_bytes)`.
    pub const fn overlaps(self, other: Self) -> bool {
        self.lo_bytes < other.hi_bytes && other.lo_bytes < self.hi_bytes
    }
}

/// Single-authority deterministic rederivation of still-unresolved steep
/// working-set intervals from any strictly descending slice of
/// [`seismic_operand::ReadObservation`] (fresh `HardwareProfile::working_set_reads`,
/// restored `HardwareProfile`, or restored `OperationalReads::observations()`).
///
/// Uses the exact same harmonic-time prediction-error and replicate-noise
/// predicate as live adaptive bisection (`cliff_prediction_excess`), so cap
/// exhaustion (`MAX_BISECT_DEPTH` / `MAX_EXTRA_KNOTS`) and alignment-limited
/// cliffs are preserved bit-for-bit across serialize/restore.
pub fn unresolved_cliffs(reads: &[seismic_operand::ReadObservation]) -> Vec<UnresolvedCliff> {
    let Some(first) = reads.first() else {
        return Vec::new();
    };
    let align = match first.key() {
        seismic_operand::ReadTraversal::Grid(_) => 16u64,
        seismic_operand::ReadTraversal::WorkerPool { workers, .. } => {
            16 * u64::from(workers).max(1)
        }
    };
    let mut out = Vec::new();
    for pair in reads.windows(2) {
        let hi = pair[0].key().bytes();
        let lo = pair[1].key().bytes();
        if lo >= hi {
            continue;
        }
        let r_hi = pair[0].samples_bytes_per_ns();
        let r_lo = pair[1].samples_bytes_per_ns();
        let probe_mid = aligned_midpoint(lo, hi, align).unwrap_or(lo + (hi - lo) / 2);
        if let Some((max_pred_err, replicate_noise)) =
            cliff_prediction_excess(lo, r_lo, hi, r_hi, probe_mid)
        {
            out.push(UnresolvedCliff {
                lo_bytes: lo,
                hi_bytes: hi,
                lo_rate_gb_s: r_lo[2],
                hi_rate_gb_s: r_hi[2],
                max_pred_err,
                replicate_noise,
            });
        }
    }
    out
}

/// Returns the unresolved steep working-set interval strictly containing
/// `bytes`, if any (single-authority lookup over `unresolved_cliffs`).
pub fn unresolved_cliff_at(
    reads: &[seismic_operand::ReadObservation],
    bytes: u64,
) -> Option<UnresolvedCliff> {
    unresolved_cliffs(reads)
        .into_iter()
        .find(|c| c.contains_interior(bytes))
}

/// Exact harmonic-time interpolated rate at `mid` (`lo < mid < hi`), matching
/// `seismic_operand::OperationalReads::interpolate_at`.
fn harmonic_time_interp_rate(lo: u64, r_lo: f64, hi: u64, r_hi: f64, mid: u64) -> f64 {
    debug_assert!(lo < mid && mid < hi);
    let weight = ((mid - lo) as f64 / (hi - lo) as f64) * (hi as f64 / mid as f64);
    let scale = r_lo.min(r_hi);
    scale / ((1.0 - weight) * (scale / r_lo) + weight * (scale / r_hi))
}

/// Worst-case relative harmonic-time prediction error at `mid` across a
/// monotone cache-tier transition inside `[lo, hi]`.
fn interval_prediction_error(lo: u64, r_lo: f64, hi: u64, r_hi: f64, mid: u64) -> f64 {
    let interp = harmonic_time_interp_rate(lo, r_lo, hi, r_hi, mid);
    let err_lo = (interp - r_lo).abs() / r_lo;
    let err_hi = (interp - r_hi).abs() / r_hi;
    err_lo.max(err_hi)
}

fn ranges_disjoint(a: Samples, b: Samples) -> bool {
    a[4] < b[0] || b[4] < a[0]
}

fn replicate_spread(samples: Samples) -> f64 {
    // Robust interquartile spread (central 3 of 5 sorted samples) so a single
    // OS scheduling / thermal outlier does not blind bisection to a real
    // multi-fold L3 / Infinity Cache cliff, while genuine noisy plateaus stay
    // suppressed.
    (samples[3] - samples[1]) / samples[2]
}

/// Decide whether `[lo, hi]` can exceed [`PREDICTION_ERROR_TOLERANCE`] above
/// replicate noise at its aligned interior midpoint `mid`.
///
/// Returns `Some((max_pred_err, replicate_noise))` only when:
/// 1. Both endpoints have valid positive sorted samples,
/// 2. Bandwidth strictly drops as footprint grows (`r_hi[2] < r_lo[2]`): this
///    scopes adaptive bisection specifically to cache-capacity drops so
///    bisection budget is not consumed by constant-time dispatch-floor ramps
///    (note: rising rate alone does not guarantee affine time — e.g.
///    `B = 1, 2, 3`, `t = 1, 1.8, 2` has rising rates `1.0, 1.11, 1.5` yet
///    16.7% harmonic midpoint error — so independent hold-out verification
///    still tests a non-cliff rising-rate interval directly),
/// 3. Their 5-sample ranges are disjoint (ruling out replicate overlap/jitter),
/// 4. Worst-case harmonic-time prediction error at `mid` exceeds `5%`, AND
/// 5. That prediction error strictly exceeds the endpoint replicate spread.
fn cliff_prediction_excess(
    lo: u64,
    r_lo: Samples,
    hi: u64,
    r_hi: Samples,
    mid: u64,
) -> Option<(f64, f64)> {
    if !ordered(&r_lo) || !ordered(&r_hi) || !(lo < mid && mid < hi) {
        return None;
    }
    if r_hi[2] >= r_lo[2] {
        return None;
    }
    if !ranges_disjoint(r_lo, r_hi) {
        return None;
    }
    let max_pred_err = interval_prediction_error(lo, r_lo[2], hi, r_hi[2], mid);
    let noise = replicate_spread(r_lo).max(replicate_spread(r_hi));
    (max_pred_err > PREDICTION_ERROR_TOLERANCE && max_pred_err > noise)
        .then_some((max_pred_err, noise))
}

fn aligned_midpoint(lo: u64, hi: u64, align: u64) -> Option<u64> {
    if hi.saturating_sub(lo) < 2 * align {
        return None;
    }
    let raw_mid = lo + (hi - lo) / 2;
    let mid = (raw_mid / align) * align;
    (mid > lo && mid < hi).then_some(mid)
}

#[allow(clippy::too_many_arguments)]
fn bisect_cliff<E>(
    lo: u64,
    r_lo: Samples,
    hi: u64,
    r_hi: Samples,
    align: u64,
    depth: u8,
    extra_knots: &mut usize,
    sample_and_observe: &mut impl FnMut(u64) -> Result<Option<Samples>, E>,
    observed: &mut std::collections::BTreeMap<u64, Samples>,
    unresolved: &mut Vec<UnresolvedCliff>,
) -> Result<(), E> {
    let Some(mid) = aligned_midpoint(lo, hi, align) else {
        let probe_mid = lo + (hi - lo) / 2;
        if let Some((max_pred_err, replicate_noise)) =
            cliff_prediction_excess(lo, r_lo, hi, r_hi, probe_mid)
        {
            unresolved.push(UnresolvedCliff {
                lo_bytes: lo,
                hi_bytes: hi,
                lo_rate_gb_s: r_lo[2],
                hi_rate_gb_s: r_hi[2],
                max_pred_err,
                replicate_noise,
            });
        }
        return Ok(());
    };
    let Some((max_pred_err, replicate_noise)) = cliff_prediction_excess(lo, r_lo, hi, r_hi, mid)
    else {
        return Ok(());
    };
    if depth >= MAX_BISECT_DEPTH || *extra_knots >= MAX_EXTRA_KNOTS || observed.contains_key(&mid) {
        unresolved.push(UnresolvedCliff {
            lo_bytes: lo,
            hi_bytes: hi,
            lo_rate_gb_s: r_lo[2],
            hi_rate_gb_s: r_hi[2],
            max_pred_err,
            replicate_noise,
        });
        return Ok(());
    }
    let Some(r_mid) = sample_and_observe(mid)? else {
        unresolved.push(UnresolvedCliff {
            lo_bytes: lo,
            hi_bytes: hi,
            lo_rate_gb_s: r_lo[2],
            hi_rate_gb_s: r_hi[2],
            max_pred_err,
            replicate_noise,
        });
        return Ok(());
    };
    observed.insert(mid, r_mid);
    *extra_knots += 1;
    // Recurse descending (`[mid, hi]` then `[lo, mid]`) so working-set probes
    // keep descending traversal locality as closely as possible.
    bisect_cliff(
        mid,
        r_mid,
        hi,
        r_hi,
        align,
        depth + 1,
        extra_knots,
        sample_and_observe,
        observed,
        unresolved,
    )?;
    bisect_cliff(
        lo,
        r_lo,
        mid,
        r_mid,
        align,
        depth + 1,
        extra_knots,
        sample_and_observe,
        observed,
        unresolved,
    )?;
    Ok(())
}

/// An operational read remains observable even when its serving tier cannot
/// be identified. Each knot's `observe` callback runs IMMEDIATELY after its
/// first-pass sample (same thermal/clock cohort) — both during the half-octave
/// spine sweep and during immediate local cliff bisection. Callers that require
/// strictly descending storage order sort their paired collections afterward;
/// unresolved steep cliffs are deterministically rederived on fresh and restored
/// observations via [`unresolved_cliffs`].
pub(super) fn measure_observed<E>(
    bytes: u64,
    cache: CacheSize,
    minimum: u64,
    align: u64,
    mut seconds: impl FnMut(u64) -> Result<f64, E>,
    observe: Option<&mut dyn FnMut(u64, Samples) -> Result<(), E>>,
) -> Result<Option<StreamMeasurement>, E> {
    measure_observed_batched(
        bytes,
        cache,
        minimum,
        align,
        |size| {
            seconds(size)?; // prime pages, dispatch and cache before timing
            let mut times = [0.0; 5];
            for slot in &mut times {
                *slot = seconds(size)?;
            }
            Ok(times)
        },
        observe,
    )
}

/// Batched single-authority variant of [`measure_observed`] where `sample_five`
/// primes `[0..size)` (with steady-state GPU clocks and normal cached loads)
/// and collects 5 independently timed back-to-back single-pass durations in
/// seconds with zero inter-pass host sync/verify idle gaps.
pub(super) fn measure_observed_batched<E>(
    bytes: u64,
    cache: CacheSize,
    minimum: u64,
    align: u64,
    sample_five: impl FnMut(u64) -> Result<[f64; 5], E>,
    observe: Option<&mut dyn FnMut(u64, Samples) -> Result<(), E>>,
) -> Result<Option<StreamMeasurement>, E> {
    let (stream, unresolved) =
        measure_observed_with_report_batched(bytes, cache, minimum, align, sample_five, observe)?;
    for cliff in &unresolved {
        tracing::debug!(
            lo_bytes = cliff.lo_bytes,
            hi_bytes = cliff.hi_bytes,
            lo_gb_s = cliff.lo_rate_gb_s,
            hi_gb_s = cliff.hi_rate_gb_s,
            max_pred_err_pct = cliff.max_pred_err * 100.0,
            replicate_noise_pct = cliff.replicate_noise * 100.0,
            "unresolved steep working-set cliff retained for deterministic rederivation"
        );
    }
    Ok(stream)
}

#[cfg(test)]
pub(super) fn measure_observed_with_report<E>(
    bytes: u64,
    cache: CacheSize,
    minimum: u64,
    align: u64,
    mut seconds: impl FnMut(u64) -> Result<f64, E>,
    observe: Option<&mut dyn FnMut(u64, Samples) -> Result<(), E>>,
) -> Result<(Option<StreamMeasurement>, Vec<UnresolvedCliff>), E> {
    measure_observed_with_report_batched(
        bytes,
        cache,
        minimum,
        align,
        |size| {
            seconds(size)?;
            let mut times = [0.0; 5];
            for slot in &mut times {
                *slot = seconds(size)?;
            }
            Ok(times)
        },
        observe,
    )
}

pub(super) fn measure_observed_with_report_batched<E>(
    bytes: u64,
    cache: CacheSize,
    minimum: u64,
    align: u64,
    mut sample_five: impl FnMut(u64) -> Result<[f64; 5], E>,
    mut observe: Option<&mut dyn FnMut(u64, Samples) -> Result<(), E>>,
) -> Result<(Option<StreamMeasurement>, Vec<UnresolvedCliff>), E> {
    let align = align.max(16);
    // A partial cache report is a lower bound only. Both of the largest
    // controls have to escape it before a regime change is informative.
    let insufficient = if cache.is_last_level {
        cache.bytes == 0 || bytes / 2 < cache.bytes
    } else {
        bytes / 2 <= cache.bytes || bytes / 4 < minimum
    };
    if minimum == 0
        || bytes < minimum
        || !bytes.is_multiple_of(align)
        || (insufficient && observe.is_none())
    {
        return Ok((None, Vec::new()));
    }
    let operational = observe.is_some();
    let mut sample_and_report = |size| -> Result<Option<Samples>, E> {
        let times = sample_five(size)?;
        let mut rates = [0.0; 5];
        for (rate, secs) in rates.iter_mut().zip(times) {
            *rate = size as f64 / secs / 1e9;
        }
        rates.sort_by(f64::total_cmp);
        if let Some(report) = &mut observe {
            report(size, rates)?;
        }
        Ok(ordered(&rates).then_some(rates))
    };
    let Some(rates) = sample_and_report(bytes)? else {
        return Ok((None, Vec::new()));
    };
    // Acquire the half-octave working-set curve independent of relative speeds.
    // Immediately after each spine step `hi -> lo`, adaptively bisect `[lo, hi]`
    // in-place while both endpoints are in the same thermal/clock cohort, calling
    // `observe` right after each knot's first-pass sample.
    let mut unresolved = Vec::new();
    if operational {
        let mut observed = std::collections::BTreeMap::new();
        observed.insert(bytes, rates);
        let mut prev = (bytes, rates);
        let mut extra_knots = 0usize;
        for &size in &working_set_knots(bytes, minimum, align)[1..] {
            let Some(knot_rates) = sample_and_report(size)? else {
                continue;
            };
            observed.insert(size, knot_rates);
            let (hi, r_hi) = prev;
            bisect_cliff(
                size,
                knot_rates,
                hi,
                r_hi,
                align,
                0,
                &mut extra_knots,
                &mut sample_and_report,
                &mut observed,
                &mut unresolved,
            )?;
            prev = (size, knot_rates);
        }
    }
    if cache.is_last_level && !insufficient {
        return Ok((
            StreamMeasurement::from_reported_cache(bytes, cache.bytes, rates),
            unresolved,
        ));
    }
    if operational {
        return Ok((None, unresolved));
    }
    if bytes / 2 < minimum || !(bytes / 2).is_multiple_of(align) {
        return Ok((None, unresolved));
    }
    let Some(half) = sample_and_report(bytes / 2)? else {
        return Ok((None, unresolved));
    };
    if half[0] > rates[4] || rates[0] > half[4] {
        return Ok((None, unresolved));
    }
    let mut hot_bytes = bytes / 4;
    while hot_bytes >= minimum && hot_bytes.is_multiple_of(align) {
        let Some(hot) = sample_and_report(hot_bytes)? else {
            return Ok((None, unresolved));
        };
        let observation = StreamMeasurement {
            bytes,
            rates,
            cache: CacheEvidence::Observed {
                reported_bytes: cache.bytes,
                half,
                hot_bytes,
                hot,
            },
        };
        if !insufficient && observation.valid() {
            return Ok((Some(observation), unresolved));
        }
        hot_bytes /= 2;
    }
    Ok((None, unresolved))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn half_octave_knots_preserve_cpu_worker_alignment_and_endpoints() {
        // GPU 256 MiB -> includes 192, 128, 96, 64, 48, 32 MiB and exact endpoints.
        let gpu_256 = working_set_knots(256 * MIB, 4096, 16);
        assert_eq!(gpu_256[0], 256 * MIB);
        assert_eq!(*gpu_256.last().unwrap(), 4096);
        assert_eq!(
            &gpu_256[..7],
            [
                256 * MIB,
                192 * MIB,
                128 * MIB,
                96 * MIB,
                64 * MIB,
                48 * MIB,
                32 * MIB,
            ]
        );
        assert!(gpu_256.windows(2).all(|w| w[0] > w[1]));
        assert!(gpu_256.iter().all(|k| k.is_multiple_of(16)));

        // M4 80 MiB non-power-of-two allocation preserves 80 -> 60 -> 40 -> 30 -> 20 -> 15 -> 10 -> 5 MiB.
        let m4_80 = working_set_knots(80 * MIB, 5 * MIB, 16);
        assert_eq!(
            m4_80,
            [
                80 * MIB,
                60 * MIB,
                40 * MIB,
                30 * MIB,
                20 * MIB,
                15 * MIB,
                10 * MIB,
                (15 * MIB) / 2,
                5 * MIB,
            ]
        );

        // CPU worker counts (including odd/non-power-of-two) preserve exact 16 * workers alignment.
        for workers in [1u64, 3, 7, 12, 24, 32] {
            let align = 16 * workers;
            let top = align * 1024;
            let knots = working_set_knots(top, align, align);
            assert_eq!(knots.first().copied(), Some(top));
            assert_eq!(knots.last().copied(), Some(align));
            assert!(knots.windows(2).all(|w| w[0] > w[1]));
            for &k in &knots {
                assert!(
                    k.is_multiple_of(align),
                    "workers={workers}: knot {k} not aligned to {align}"
                );
            }
            // Half-octave midpoints appear for every octave above 2 * align.
            assert!(knots.contains(&(align * 768)));
            assert!(knots.contains(&(align * 384)));
            assert!(knots.contains(&(align * 3)));
        }
    }

    #[test]
    fn operational_reads_survive_unresolved_regimes() {
        for (half_rate, hot_rate) in [(100., 100.), (200., 100.), (100., 300.)] {
            let rate_fn = |size: u64| {
                if size >= 6 * MIB {
                    100.
                } else if size >= 4 * MIB {
                    half_rate
                } else {
                    hot_rate
                }
            };
            let mut reads = Vec::new();
            let last_sampled = std::cell::Cell::new(0u64);
            let stream = measure_observed::<()>(
                8 * MIB,
                CacheSize {
                    bytes: 0,
                    is_last_level: false,
                },
                MIB,
                16,
                |size| {
                    last_sampled.set(size);
                    Ok(size as f64 / (rate_fn(size) * 1e9))
                },
                Some(&mut |size, rates| {
                    // Paired `observe` MUST fire immediately after its own
                    // first-pass `sample` (zero cohort separation!).
                    assert_eq!(last_sampled.get(), size);
                    reads.push((size, rates.map(round_sig3)));
                    Ok(())
                }),
            )
            .unwrap();
            assert!(stream.is_none());
            reads.sort_by(|a, b| b.0.cmp(&a.0));
            assert!(reads.windows(2).all(|w| w[0].0 > w[1].0));
            for &(size, rates) in &reads {
                assert!(size.is_multiple_of(16));
                assert_eq!(rates, [rate_fn(size); 5]);
            }
            let spine = [
                (8 * MIB, [100.; 5]),
                (6 * MIB, [100.; 5]),
                (4 * MIB, [half_rate; 5]),
                (3 * MIB, [hot_rate; 5]),
                (2 * MIB, [hot_rate; 5]),
                ((3 * MIB) / 2, [hot_rate; 5]),
                (MIB, [hot_rate; 5]),
            ];
            if half_rate == 100. && hot_rate == 100. {
                assert_eq!(reads, spine);
            } else {
                for entry in &spine {
                    assert!(reads.contains(entry), "missing spine knot {entry:?}");
                }
                assert!(reads.len() > spine.len());
                assert!(reads.len() <= spine.len() + MAX_EXTRA_KNOTS);
            }
        }
    }

    #[test]
    fn adaptive_bisection_resolves_infinity_cache_cliff_and_preserves_unresolved_across_restore() {
        // 1. Sharp 64 MiB Infinity Cache step cliff (`1338 GB/s <= 64 MiB`, `377 GB/s > 64 MiB`)
        //    on a 192 MiB sweep (half-octave spine has `72 MiB` and `48 MiB` adjacent, so `60 MiB`
        //    is the unbisected midpoint).
        let step_rate = |bytes: u64| if bytes <= 64 * MIB { 1338.0 } else { 377.0 };
        let spine = working_set_knots(192 * MIB, 4096, 16);
        assert!(spine.windows(2).any(|w| w == [72 * MIB, 48 * MIB]));
        let raw_60_pred = harmonic_time_interp_rate(48 * MIB, 1338.0, 72 * MIB, 377.0, 60 * MIB);
        let raw_60_err = (raw_60_pred - step_rate(60 * MIB)).abs() / step_rate(60 * MIB);
        assert!(
            raw_60_err > 0.07,
            "unbisected 60 MiB error should exceed 7%, got {:.2}%",
            raw_60_err * 100.0
        );

        let mut reads = Vec::new();
        let (_, unresolved) = measure_observed_with_report::<()>(
            192 * MIB,
            CacheSize {
                bytes: 64 * MIB,
                is_last_level: true,
            },
            4096,
            16,
            |size| Ok(size as f64 / (step_rate(size) * 1e9)),
            Some(&mut |size, rates| {
                reads.push((size, rates));
                Ok(())
            }),
        )
        .unwrap();
        reads.sort_by(|a, b| b.0.cmp(&a.0));
        assert!(reads.windows(2).all(|w| w[0].0 > w[1].0));
        assert!(reads.iter().all(|(b, _)| b.is_multiple_of(16)));
        let extra = reads.len() - spine.len();
        assert_eq!(
            extra, 3,
            "3 bisection levels on [48, 72] MiB should insert exactly 3 extra knots (60, 66, 63 MiB)"
        );
        for expected in [66 * MIB, 63 * MIB, 60 * MIB] {
            assert!(
                reads.iter().any(|(b, _)| *b == expected),
                "missing bisected cliff knot {expected}"
            );
        }
        let interp_from = |reads: &[(u64, Samples)], query: u64| -> f64 {
            let idx = reads.partition_point(|(b, _)| *b > query);
            if idx < reads.len() && reads[idx].0 == query {
                return reads[idx].1[2];
            }
            let (hi, r_hi) = reads[idx - 1];
            let (lo, r_lo) = reads[idx];
            harmonic_time_interp_rate(lo, r_lo[2], hi, r_hi[2], query)
        };
        for query in [54 * MIB, 60 * MIB, (123 * MIB) / 2, 69 * MIB] {
            let pred = interp_from(&reads, query);
            let actual = step_rate(query);
            let err = (pred - actual).abs() / actual;
            assert!(
                err < 0.02,
                "post-bisection error at {:.2} MiB = {:.2}% >= 2%",
                query as f64 / MIB as f64,
                err * 100.0
            );
        }
        // Discontinuous step at 64 MiB hits MAX_BISECT_DEPTH on [63, 66] MiB.
        assert_eq!(unresolved.len(), 1);
        assert_eq!(unresolved[0].lo_bytes, 63 * MIB);
        assert_eq!(unresolved[0].hi_bytes, 66 * MIB);

        // Single-authority deterministic rederivation preserves UnresolvedCliff
        // bit-for-bit across ReadObservation / CalibrationRecord serialize -> restore!
        let spec = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let width = spec.capabilities().subgroup.fixed_width_or_scalar();
        let read_obs: Vec<seismic_operand::ReadObservation> = reads
            .iter()
            .map(|&(bytes, rates)| {
                seismic_operand::ReadObservation::new(
                    seismic_operand::PrimedGridRead {
                        bytes,
                        grid_ctas: 64,
                        block_threads: 256,
                        subgroup_width: width,
                    },
                    rates,
                )
                .unwrap()
            })
            .collect();
        let physics = spec
            .calibrate_with_launch(
                false,
                false,
                read_obs.clone(),
                Ok(seismic_operand::LaunchRate::differential(
                    SampledRate::single(1000.0).unwrap(),
                )
                .unwrap()),
                |_| SampledRate::single(100.0),
            )
            .unwrap();
        let encoded = postcard::to_allocvec(&physics.observations()).unwrap();
        let decoded: seismic_operand::CalibrationRecord = postcard::from_bytes(&encoded).unwrap();
        let restored = spec.restore_calibration(decoded).unwrap();
        let rederived_fresh = unresolved_cliffs(&read_obs);
        let rederived_restored = unresolved_cliffs(restored.memory().curve().observations());
        assert_eq!(rederived_fresh, unresolved);
        assert_eq!(rederived_restored, unresolved);
        assert!(rederived_restored[0].contains_interior(64 * MIB));
        assert!(!rederived_restored[0].contains_interior(60 * MIB));
        assert_eq!(
            unresolved_cliff_at(restored.memory().curve().observations(), 64 * MIB),
            Some(rederived_restored[0])
        );
        assert_eq!(
            unresolved_cliff_at(restored.memory().curve().observations(), 60 * MIB),
            None
        );
        assert!(rederived_restored[0].overlaps(rederived_fresh[0]));
        let disjoint = UnresolvedCliff {
            lo_bytes: 16 * MIB,
            hi_bytes: 24 * MIB,
            ..rederived_restored[0]
        };
        assert!(!rederived_restored[0].overlaps(disjoint));

        // 2. MAX_EXTRA_KNOTS cap exhaustion across many cliffs ALSO survives
        //    serialize -> restore with EVERY remaining unrefined cliff surfaced!
        let mut multi_reads = Vec::new();
        let (_, multi_unresolved) = measure_observed_with_report::<()>(
            256 * MIB,
            CacheSize::UNREPORTED,
            4096,
            16,
            |size| {
                // Alternating staircase across every octave forces > MAX_EXTRA_KNOTS demand.
                let bucket = size.ilog2();
                let rate = if bucket % 2 == 0 { 1200.0 } else { 300.0 };
                Ok(size as f64 / (rate * 1e9))
            },
            Some(&mut |size, rates| {
                multi_reads.push((size, rates));
                Ok(())
            }),
        )
        .unwrap();
        multi_reads.sort_by(|a, b| b.0.cmp(&a.0));
        assert!(
            multi_reads.len() <= working_set_knots(256 * MIB, 4096, 16).len() + MAX_EXTRA_KNOTS
        );
        assert!(
            multi_unresolved.len() > 1,
            "cap exhaustion must surface every remaining unresolved steep interval"
        );
        let multi_obs: Vec<seismic_operand::ReadObservation> = multi_reads
            .iter()
            .map(|&(bytes, rates)| {
                seismic_operand::ReadObservation::cpu(bytes, 1, rates).unwrap()
            })
            .collect();
        let multi_encoded = postcard::to_allocvec(&multi_obs).unwrap();
        let multi_decoded: Vec<seismic_operand::ReadObservation> =
            postcard::from_bytes(&multi_encoded).unwrap();
        let mut live_sorted = multi_unresolved.clone();
        live_sorted.sort_by(|a, b| b.hi_bytes.cmp(&a.hi_bytes));
        assert_eq!(unresolved_cliffs(&multi_decoded), live_sorted);

        // 3. Smooth V710-like roll-off across [48, 72] MiB (`60 MiB` has > 7% raw
        //    harmonic-time error before bisection; after bisection EVERY unseen
        //    interior midpoint across [48, 72] MiB has < 2% error).
        let smooth_rate = |bytes: u64| -> f64 {
            let x = bytes as f64 / MIB as f64;
            let t = 1.0 / (1.0 + ((x - 58.0) / 3.2).exp());
            377.0 + (1338.0 - 377.0) * t
        };
        let smooth_raw_pred = harmonic_time_interp_rate(
            48 * MIB,
            smooth_rate(48 * MIB),
            72 * MIB,
            smooth_rate(72 * MIB),
            60 * MIB,
        );
        let smooth_raw_err =
            (smooth_raw_pred - smooth_rate(60 * MIB)).abs() / smooth_rate(60 * MIB);
        assert!(
            smooth_raw_err > 0.07,
            "smooth cliff raw 60 MiB error should exceed 7%, got {:.2}%",
            smooth_raw_err * 100.0
        );
        let mut smooth_reads = Vec::new();
        measure_observed::<()>(
            192 * MIB,
            CacheSize {
                bytes: 64 * MIB,
                is_last_level: true,
            },
            4096,
            16,
            |size| Ok(size as f64 / (smooth_rate(size) * 1e9)),
            Some(&mut |size, rates| {
                smooth_reads.push((size, rates));
                Ok(())
            }),
        )
        .unwrap();
        smooth_reads.sort_by(|a, b| b.0.cmp(&a.0));
        assert!(smooth_reads.windows(2).all(|w| w[0].0 > w[1].0));
        for pair in smooth_reads.windows(2) {
            let hi = pair[0].0;
            let lo = pair[1].0;
            if hi <= 72 * MIB && lo >= 48 * MIB {
                let mid = ((lo + (hi - lo) / 2) / 16) * 16;
                let pred = interp_from(&smooth_reads, mid);
                let actual = smooth_rate(mid);
                let err = (pred - actual).abs() / actual;
                assert!(
                    err < 0.02,
                    "smooth cliff unseen midpoint {:.2} MiB in [{:.2}, {:.2}] had error {:.2}% >= 2%",
                    mid as f64 / MIB as f64,
                    lo as f64 / MIB as f64,
                    hi as f64 / MIB as f64,
                    err * 100.0
                );
            }
        }
    }

    #[test]
    fn adaptive_bisection_ignores_replicate_noise_equal_endpoints_and_preserves_cpu_alignment() {
        // 1. Overlapping / high-noise replicate spreads must NOT trigger wasted bisections.
        let mut call_idx = 0usize;
        let mut reads = Vec::new();
        let (_, unresolved) = measure_observed_with_report::<()>(
            16 * MIB,
            CacheSize::UNREPORTED,
            MIB,
            16,
            |size| {
                let base = if size >= 8 * MIB { 100.0 } else { 115.0 };
                let jitter = [0.82, 0.92, 1.00, 1.08, 1.18][call_idx % 5];
                call_idx += 1;
                Ok(size as f64 / (base * jitter * 1e9))
            },
            Some(&mut |size, rates| {
                reads.push((size, rates));
                Ok(())
            }),
        )
        .unwrap();
        assert_eq!(reads.len(), working_set_knots(16 * MIB, MIB, 16).len());
        assert!(unresolved.is_empty());

        // 1b. Rising constant-time dispatch ramp `t(B) = 5 us + B / 1338 GB/s`
        //     below 1 MiB paired with a real falling 64 MiB cache cliff
        //     (`1338 -> 377 GB/s`) must emit ZERO extra knots and ZERO
        //     `UnresolvedCliff`s on the rising ramp while devoting 100% of
        //     bisection budget to the real falling cliff!
        let ramp_and_cliff_seconds = |bytes: u64| -> f64 {
            let x = bytes as f64 / MIB as f64;
            let t = 1.0 / (1.0 + ((x - 58.0) / 3.2).exp());
            let bw_gbs = 377.0 + (1338.0 - 377.0) * t;
            5.0e-6 + (bytes as f64) / (bw_gbs * 1e9)
        };
        let mut ramp_reads = Vec::new();
        let (_, ramp_unresolved) = measure_observed_with_report::<()>(
            192 * MIB,
            CacheSize {
                bytes: 64 * MIB,
                is_last_level: true,
            },
            4096,
            16,
            |size| Ok(ramp_and_cliff_seconds(size)),
            Some(&mut |size, rates| {
                ramp_reads.push((size, rates));
                Ok(())
            }),
        )
        .unwrap();
        ramp_reads.sort_by(|a, b| b.0.cmp(&a.0));
        let spine_sub_mib: Vec<u64> = working_set_knots(192 * MIB, 4096, 16)
            .into_iter()
            .filter(|&b| b <= MIB)
            .collect();
        let actual_sub_mib: Vec<u64> = ramp_reads
            .iter()
            .map(|&(b, _)| b)
            .filter(|&b| b <= MIB)
            .collect();
        assert_eq!(
            actual_sub_mib, spine_sub_mib,
            "rising constant-time dispatch ramp below 1 MiB must spend zero extra bisection knots"
        );
        assert!(
            ramp_unresolved.iter().all(|c| c.lo_bytes >= MIB),
            "rising constant-time dispatch ramp must emit zero UnresolvedCliffs, got {ramp_unresolved:?}"
        );
        for pair in ramp_reads.windows(2) {
            let hi = pair[0].0;
            let lo = pair[1].0;
            let mid = ((lo + (hi - lo) / 2) / 16) * 16;
            if hi <= 72 * MIB && lo >= 48 * MIB {
                let pred = harmonic_time_interp_rate(lo, pair[1].1[2], hi, pair[0].1[2], mid);
                let actual = mid as f64 / ramp_and_cliff_seconds(mid) / 1e9;
                let err = (pred - actual).abs() / actual;
                assert!(
                    err < 0.02,
                    "real falling cliff midpoint {:.2} MiB must resolve to < 2% error, got {:.2}%",
                    mid as f64 / MIB as f64,
                    err * 100.0
                );
            }
        }

        // 2. Smooth-looking equal endpoints (`100` / `100` with a hidden `60` interior
        //    dip at `5 MiB` inside `[4, 6] MiB`) trigger ZERO adaptive refinement,
        //    demonstrating why independent holdout tests must still sample smooth
        //    intervals.
        let mut dip_reads = Vec::new();
        let (_, dip_unresolved) = measure_observed_with_report::<()>(
            8 * MIB,
            CacheSize::UNREPORTED,
            MIB,
            16,
            |size| {
                let rate = if size == 5 * MIB { 60.0 } else { 100.0 };
                Ok(size as f64 / (rate * 1e9))
            },
            Some(&mut |size, rates| {
                dip_reads.push((size, rates));
                Ok(())
            }),
        )
        .unwrap();
        assert_eq!(dip_reads.len(), working_set_knots(8 * MIB, MIB, 16).len());
        assert!(!dip_reads.iter().any(|(b, _)| *b == 5 * MIB));
        assert!(dip_unresolved.is_empty());

        // 3. Non-power-of-two CPU worker alignments (7, 12, 24 workers) preserve
        //    exact `16 * workers` alignment on every adaptively bisected knot.
        for workers in [7u64, 12, 24] {
            let align = 16 * workers;
            let top = align * 1024;
            let cliff = align * 400;
            let mut cpu_reads = Vec::new();
            measure_observed::<()>(
                top,
                CacheSize::UNREPORTED,
                align * 64,
                align,
                |size| {
                    let rate = if size <= cliff { 800.0 } else { 200.0 };
                    Ok(size as f64 / (rate * 1e9))
                },
                Some(&mut |size, rates| {
                    cpu_reads.push((size, rates));
                    Ok(())
                }),
            )
            .unwrap();
            cpu_reads.sort_by(|a, b| b.0.cmp(&a.0));
            assert!(cpu_reads.windows(2).all(|w| w[0].0 > w[1].0));
            assert!(cpu_reads.len() > working_set_knots(top, align * 64, align).len());
            for &(size, _) in &cpu_reads {
                assert!(
                    size.is_multiple_of(align),
                    "workers={workers}: bisected knot {size} not aligned to {align}"
                );
            }
        }
    }

    #[test]
    fn device_local_cuda_stream_needs_one_verified_footprint_even_without_a_knee() {
        let devices = seismic_topology::fixtures::recorded::rtx3090();
        let cuda = devices
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic_topology::BackendName::Cuda)
            .unwrap();
        let cache = devices.physical_device(cuda.physical()).unwrap().cache();
        let bytes = 32 * MIB;
        let mut calls = 0;
        // Synthetic flat timings would fail the partial-report knee test.
        let stream = measure::<()>(bytes, cache, 82 * 8 * 256 * 16, |size| {
            calls += 1;
            assert_eq!(size, bytes);
            Ok(size as f64 / 500e9)
        })
        .unwrap()
        .expect("32 MiB spans more than twice the reported 6 MiB");
        assert_eq!(calls, 6);
        assert_eq!(stream.cache_report(), cache);
        assert_eq!(stream.measured_knee_bytes(), None);
        assert!(stream.is_external_tier());
        assert_eq!(stream.external_tier(), Some(stream));
        assert_eq!(
            stream.interval(),
            SampledRate::new(500., 500., 500., 5).unwrap()
        );
    }

    #[test]
    fn reduced_allocation_cannot_replay_its_way_out_of_cache() {
        for bytes in [MIB, 32 * MIB, 64 * MIB, 128 * MIB] {
            assert_eq!(
                measure::<()>(
                    bytes,
                    CacheSize {
                        bytes: 96 * MIB,
                        is_last_level: true
                    },
                    16,
                    |_| panic!("cache-sized probe")
                )
                .unwrap(),
                None
            );
        }
        let mut passes = 0;
        let stream = measure::<()>(
            256 * MIB,
            CacheSize {
                bytes: 96 * MIB,
                is_last_level: true,
            },
            16,
            |bytes| {
                let rates = [2000., 500., 410., 480., 470., 550.];
                passes += 1;
                Ok(bytes as f64 / (rates[passes - 1] * 1e9))
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(passes, 6);
        assert_eq!(
            stream.interval(),
            SampledRate::new(410., 480., 550., 5).unwrap()
        );
        assert_eq!(stream.working_set_bytes(), 256 * MIB);
        assert_eq!(stream.external_tier(), Some(stream));
        assert!(stream.relative_iqr().unwrap() > 0.0);
    }

    #[test]
    fn unknown_cache_requires_separate_hot_and_sustained_observations() {
        let probe = |small, half, large| {
            measure::<()>(64 * MIB, CacheSize::UNREPORTED, MIB, |bytes| {
                let rate = if bytes <= 4 * MIB {
                    small
                } else if bytes < 64 * MIB {
                    half
                } else {
                    large
                };
                Ok(bytes as f64 / (rate * 1e9))
            })
            .unwrap()
        };
        assert_eq!(probe(2000., 2000., 2000.), None);
        assert_eq!(probe(2000., 2000., 500.), None);
        let observation = probe(2000., 500., 500.).unwrap();
        assert_eq!(observation.measured_knee_bytes(), Some(4 * MIB));
        assert_eq!(observation.cache_report(), CacheSize::UNREPORTED);
        assert!(!observation.is_external_tier());
        assert!(observation.external_tier().is_none());
        assert_eq!(observation.nominal_gb_s(), 500.0);
        let response = observation.working_set_response().unwrap();
        assert_eq!(response.at(4 * MIB).unwrap(), interval([2000.0; 5]));
        assert_eq!(response.at(32 * MIB).unwrap(), interval([500.0; 5]));
        assert_eq!(response.at(64 * MIB).unwrap(), observation.interval());
        assert!(response.at(8 * MIB).is_err());
        assert!(response.at(128 * MIB).is_err());
    }

    #[test]
    fn partial_cache_report_cannot_identify_an_external_tier() {
        let cache = CacheSize {
            bytes: 32 * MIB,
            is_last_level: false,
        };
        let unresolved =
            measure::<()>(64 * MIB, cache, MIB, |_| panic!("half fits reported cache"));
        assert_eq!(unresolved.unwrap(), None);
        let flat = measure::<()>(128 * MIB, cache, MIB, |bytes| Ok(bytes as f64 / 2e12));
        assert_eq!(flat.unwrap(), None);
    }

    #[test]
    fn invalid_clocks_and_invalid_capacity_are_never_prices() {
        for elapsed in [0., -1., f64::INFINITY, f64::NAN] {
            assert_eq!(
                measure::<()>(
                    64 * MIB,
                    CacheSize {
                        bytes: MIB,
                        is_last_level: true
                    },
                    16,
                    |_| Ok(elapsed)
                )
                .unwrap(),
                None
            );
        }
        assert!(StreamMeasurement::from_reported_cache(64 * MIB, 0, [1.; 5]).is_none());
        assert!(StreamMeasurement::from_reported_cache(64 * MIB, u64::MAX, [1.; 5]).is_none());
    }
}
