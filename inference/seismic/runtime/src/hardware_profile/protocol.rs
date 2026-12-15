//! Direct and balanced timings. Signed contrasts remain inspectable even
//! when a differential rate cannot be identified.
use seismic_operand::{LaunchRate, SampledRate};
use serde::{Deserialize, Serialize};

pub(super) fn positive(v: f64) -> Result<f64, String> {
    if v.is_finite() && v > 0. {
        Ok(v)
    } else {
        Err(format!("invalid probe quantity {v}"))
    }
}

fn non_negative(v: f64) -> Result<f64, String> {
    if v.is_finite() && v >= 0. {
        Ok(v)
    } else {
        Err(format!("invalid probe quantity {v}"))
    }
}

fn observed<const N: usize>(mut values: [f64; N]) -> Result<SampledRate, String> {
    if N == 0 {
        return Err("empty measurement set".into());
    }
    for &v in &values {
        positive(v)?;
    }
    let nominal = super::median_f64(&mut values);
    SampledRate::new(
        values[0],
        nominal,
        values[N - 1],
        u32::try_from(N).map_err(|e| e.to_string())?,
    )
}

/// Entire elapsed windows, including setup and dispatch. Do not add another
/// dispatch to this measurement. Result unit is work per nanosecond.
pub(super) fn achieved<const N: usize>(
    work: f64,
    seconds: [f64; N],
) -> Result<SampledRate, String> {
    body(work, seconds).map(SampledRate::inclusive)
}

/// Throughput over a measured body that excludes dispatch.
pub(super) fn body<const N: usize>(work: f64, seconds: [f64; N]) -> Result<SampledRate, String> {
    positive(work)?;
    for &s in &seconds {
        positive(s)?;
    }
    observed(seconds.map(|s| work / s / 1e9))
}

pub(super) const WINDOW_ARMS: usize = 12;
pub(super) const PILOT_ARMS: usize = 6;
/// Per-chunk conservative budget ceiling (150 ms < 0.1 * 2s TDR).
/// Derived from observed arm durations as a conservative runtime estimate;
/// it bounds predicted chunk work before enqueue, never a hard physical
/// wall-clock guarantee against exogenous OS/GPU preemption or stalls.
pub(super) const WATCHDOG_CAP_SECONDS: f64 = 0.150;
/// Maximum batch repetition multiplier when resolving exact `0.0` timer ties.
pub(super) const MAX_BATCH_SCALE: u32 = 1 << 16;

/// Caller-owned watchdog policy and sink-queue bound for a probe family.
///
/// Restored records NEVER self-authorize their own policy or `max_queued`:
/// every validation and replay entrypoint takes the probe family's expected
/// `WatchdogPolicy` (including its `max_queued` sink bound) and rejects any
/// persisted record whose policy, `max_queued`, dynamic chunk widths,
/// escalation history, or stopping behavior disagrees with that expected policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WatchdogPolicy {
    /// Production GPU probes: 150 ms conservative per-chunk budget ceiling with
    /// first-long projection, dynamic per-chunk re-budgeting bounded by the
    /// caller-owned sink capacity `max_queued` (`1..=WINDOW_ARMS`), and
    /// mandatory stopping.
    GpuChunkCap { max_queued: u8 },
    /// Unbounded synthetic schedules (test-only; never passed by GPU probe families).
    #[cfg(test)]
    Unbounded,
}

impl WatchdogPolicy {
    pub(super) fn gpu_chunk_cap(max_queued: usize) -> Result<Self, String> {
        if !(1..=WINDOW_ARMS).contains(&max_queued) {
            return Err(format!(
                "invalid GPU max_queued {max_queued} (must be in 1..={WINDOW_ARMS})"
            ));
        }
        Ok(Self::GpuChunkCap {
            max_queued: max_queued as u8,
        })
    }

    pub(super) const fn gpu_full_window() -> Self {
        Self::GpuChunkCap {
            max_queued: WINDOW_ARMS as u8,
        }
    }

    pub(super) fn validate(self) -> Result<(), String> {
        match self {
            Self::GpuChunkCap { max_queued }
                if (1..=WINDOW_ARMS).contains(&usize::from(max_queued)) =>
            {
                Ok(())
            }
            Self::GpuChunkCap { max_queued } => Err(format!(
                "invalid GPU max_queued {max_queued} (must be in 1..={WINDOW_ARMS})"
            )),
            #[cfg(test)]
            Self::Unbounded => Ok(()),
        }
    }

    pub(super) const fn cap_seconds(self) -> Option<f64> {
        match self {
            Self::GpuChunkCap { .. } => Some(WATCHDOG_CAP_SECONDS),
            #[cfg(test)]
            Self::Unbounded => None,
        }
    }

    pub(super) const fn max_queued(self) -> usize {
        match self {
            Self::GpuChunkCap { max_queued } => max_queued as usize,
            #[cfg(test)]
            Self::Unbounded => WINDOW_ARMS,
        }
    }
}

fn drifting([a, b, c]: [f64; 3]) -> bool {
    (a < b && b < c) || (a > b && b > c)
}

/// Conservative maximum chunk width (`1..=max_queued`) whose predicted total
/// duration `chunk_arms * arm_ub` does not exceed `cap`, using the observed
/// running maximum `arm_ub` as a conservative runtime estimate (not a physical
/// wall-clock guarantee). Returns `None` if even a single arm exceeds `cap`.
fn budgeted_chunk_arms(max_queued: usize, arm_ub: f64, cap: f64) -> Option<usize> {
    if !arm_ub.is_finite() || arm_ub <= 0.0 || arm_ub > cap {
        return None;
    }
    let max_q = max_queued.clamp(1, WINDOW_ARMS);
    let mut fit = ((cap / arm_ub).floor() as usize).min(max_q);
    while fit > 1 && (fit as f64) * arm_ub > cap {
        fit -= 1;
    }
    if fit == 0 || (fit as f64) * arm_ub > cap {
        None
    } else {
        Some(fit)
    }
}

fn max_chunk_sum_for_widths(arms: &[f64], widths: &[u8]) -> f64 {
    let mut offset = 0usize;
    let mut worst = 0.0_f64;
    for &w in widths {
        let len = usize::from(w);
        let end = (offset + len).min(arms.len());
        let sum: f64 = arms[offset..end].iter().sum();
        worst = worst.max(sum);
        offset = end;
    }
    worst
}

/// Replay dynamic per-chunk re-budgeting over a flat slice of observed arms,
/// verifying that every recorded chunk width matches the deterministic width
/// derived from the running conservative arm estimate before that chunk was
/// submitted, and advancing `running_ub` after every completed chunk.
fn replay_adaptive_chunks(
    arms: &[f64],
    recorded_widths: &[u8],
    max_queued: usize,
    cap: Option<f64>,
    running_ub: &mut f64,
    label: &str,
) -> Result<(), String> {
    let mut offset = 0usize;
    let mut idx = 0usize;
    while offset < arms.len() {
        let expected_width = match cap {
            Some(cap) => budgeted_chunk_arms(max_queued, *running_ub, cap).ok_or_else(|| {
                format!(
                    "{label}: observed arm {:.3}s exceeds watchdog ceiling {:.3}s before chunk {idx}",
                    *running_ub, cap
                )
            })?,
            None => max_queued,
        };
        let expected_len = (arms.len() - offset).min(expected_width);
        let recorded = *recorded_widths
            .get(idx)
            .ok_or_else(|| format!("{label}: missing recorded chunk width at chunk {idx}"))?;
        if usize::from(recorded) != expected_len {
            return Err(format!(
                "{label}: chunk {idx} recorded width {recorded}, expected budgeted width {expected_len}"
            ));
        }
        for &t in &arms[offset..offset + expected_len] {
            *running_ub = running_ub.max(t);
        }
        offset += expected_len;
        idx += 1;
    }
    if idx != recorded_widths.len() {
        return Err(format!(
            "{label}: extraneous recorded chunk widths ({} vs {idx})",
            recorded_widths.len()
        ));
    }
    Ok(())
}

/// Replay dynamic per-chunk re-budgeting over a completed slice of arms
/// without checking recorded widths (used to advance `running_ub` across
/// completed pilot rounds inside an [`UnresolvedAttempt`]).
fn replay_completed_round(
    arms: &[f64],
    max_queued: usize,
    cap: Option<f64>,
    running_ub: &mut f64,
    label: &str,
) -> Result<(), String> {
    let mut offset = 0usize;
    let mut idx = 0usize;
    while offset < arms.len() {
        let expected_width = match cap {
            Some(cap) => budgeted_chunk_arms(max_queued, *running_ub, cap).ok_or_else(|| {
                format!(
                    "{label}: observed arm {:.3}s exceeds watchdog ceiling {:.3}s before chunk {idx}",
                    *running_ub, cap
                )
            })?,
            None => max_queued,
        };
        let expected_len = (arms.len() - offset).min(expected_width);
        for &t in &arms[offset..offset + expected_len] {
            positive(t)?;
            *running_ub = running_ub.max(t);
        }
        offset += expected_len;
        idx += 1;
    }
    Ok(())
}

/// Replay dynamic per-chunk re-budgeting over the failing phase's prefix up to
/// the exact chunk boundary that observed at least one `0.0` tie, updating
/// `running_ub` with every non-zero arm observed across prior chunks and the
/// failing chunk itself.
fn replay_prefix_to_zero_tie(
    prefix: &[f64],
    total_arms: usize,
    max_queued: usize,
    cap: Option<f64>,
    running_ub: &mut f64,
    label: &str,
) -> Result<(), String> {
    if prefix.is_empty() || prefix.len() > total_arms {
        return Err(format!(
            "{label}: invalid unresolved prefix length {}",
            prefix.len()
        ));
    }
    let mut offset = 0usize;
    let mut idx = 0usize;
    while offset < prefix.len() {
        let expected_width = match cap {
            Some(cap) => budgeted_chunk_arms(max_queued, *running_ub, cap).ok_or_else(|| {
                format!(
                    "{label}: observed arm {:.3}s exceeds watchdog ceiling {:.3}s before chunk {idx}",
                    *running_ub, cap
                )
            })?,
            None => max_queued,
        };
        let expected_len = (total_arms - offset).min(expected_width);
        if offset + expected_len > prefix.len() {
            return Err(format!(
                "{label}: unresolved prefix length {} does not end on budgeted chunk boundary {}",
                prefix.len(),
                offset + expected_len
            ));
        }
        let chunk = &prefix[offset..offset + expected_len];
        for &t in chunk {
            non_negative(t)?;
        }
        let has_zero = chunk.contains(&0.0);
        let is_final = offset + expected_len == prefix.len();
        if is_final && !has_zero {
            return Err(format!(
                "{label}: final unresolved chunk missing exact 0.0 observation"
            ));
        }
        if !is_final && has_zero {
            return Err(format!(
                "{label}: unresolved prefix continued past chunk {idx} after observing 0.0"
            ));
        }
        for &t in chunk {
            if t > 0.0 {
                *running_ub = running_ub.max(t);
            }
        }
        offset += expected_len;
        idx += 1;
    }
    Ok(())
}

fn validate_preflight_pair(
    preflight: [f64; 2],
    short: u64,
    long: u64,
    max_queued: usize,
    cap: Option<f64>,
) -> Result<f64, String> {
    positive(preflight[0])?;
    positive(preflight[1])?;
    if let Some(cap) = cap {
        if preflight[0] > cap {
            return Err(format!(
                "preflight short arm {:.3}s exceeds watchdog ceiling {:.3}s",
                preflight[0], cap
            ));
        }
        let projected_first_long = preflight[0] * (long as f64 / short as f64);
        if projected_first_long > cap {
            return Err(format!(
                "preflight first-long projection {:.3}s exceeds watchdog ceiling {:.3}s",
                projected_first_long, cap
            ));
        }
    }
    let running_ub = preflight[0].max(preflight[1]);
    if let Some(cap) = cap {
        if budgeted_chunk_arms(max_queued, running_ub, cap).is_none() {
            return Err(format!(
                "preflight long arm {:.3}s exceeds watchdog ceiling {:.3}s",
                preflight[1], cap
            ));
        }
    }
    Ok(running_ub)
}

/// Why an attempted pre-flight, pilot, or balanced block was restarted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnresolvedReason {
    /// At least one arm tied at exact `0.0` seconds (sub-resolution clock/event
    /// quantization); both arms were scaled together by doubling `batch_scale`.
    ZeroDurationTie,
}

/// Complete prior-phase observations retained for an unresolved attempt so
/// restore replays the exact same `running_ub` and escalation eligibility as
/// the fresh collection path.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum UnresolvedStage {
    /// Exact `0.0` observed on the 1-arm `short` pre-flight.
    PreflightShort,
    /// Exact `0.0` observed on the 1-arm `long` pre-flight after positive `t_short`.
    PreflightLong { t_short: f64 },
    /// Exact `0.0` observed in pilot round `completed_pilots.len()` after
    /// `preflight` and any earlier completed pilot rounds.
    Pilot {
        preflight: [f64; 2],
        completed_pilots: Vec<[f64; PILOT_ARMS]>,
        prefix: Vec<f64>,
    },
    /// Exact `0.0` observed in the 12-arm balanced window after `preflight`
    /// and the completed pilot round(s).
    Window {
        preflight: [f64; 2],
        completed_pilots: Vec<[f64; PILOT_ARMS]>,
        prefix: Vec<f64>,
    },
}

/// Full retained record of an unresolved attempt before whole-block restart.
/// Never drops or clips prior-phase observations and never selectively retries
/// a single arm.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnresolvedAttempt {
    pub batch_scale: u32,
    pub reason: UnresolvedReason,
    pub stage: UnresolvedStage,
}

impl UnresolvedAttempt {
    /// Single-authority escalation validator shared identically by BOTH fresh
    /// `Paired::collect` and restored `Paired::differences`.
    ///
    /// Replays all prior-phase observations (`preflight`, `completed_pilots`,
    /// and the failing phase `prefix`) under the caller's expected
    /// `WatchdogPolicy`, reconstructs the exact `running_ub` across all
    /// observed non-zero arms, and enforces `worst_nonzero * 2.0 <= cap`.
    fn validate_escalation(
        &self,
        short: u64,
        long: u64,
        expected: WatchdogPolicy,
    ) -> Result<(), String> {
        let cap = expected.cap_seconds();
        let max_queued = expected.max_queued();
        match self.reason {
            UnresolvedReason::ZeroDurationTie => {}
        }
        let worst_nonzero = match &self.stage {
            UnresolvedStage::PreflightShort => 0.0,
            UnresolvedStage::PreflightLong { t_short } => {
                positive(*t_short)?;
                if let Some(cap) = cap {
                    if *t_short > cap {
                        return Err(format!(
                            "unresolved attempt preflight short {:.3}s exceeds watchdog ceiling {:.3}s",
                            t_short, cap
                        ));
                    }
                    let projected = *t_short * (long as f64 / short as f64);
                    if projected > cap {
                        return Err(format!(
                            "unresolved attempt first-long projection {:.3}s exceeds watchdog ceiling {:.3}s",
                            projected, cap
                        ));
                    }
                }
                *t_short
            }
            UnresolvedStage::Pilot {
                preflight,
                completed_pilots,
                prefix,
            } => {
                if completed_pilots.len() > 1 {
                    return Err("unresolved pilot attempt has >1 completed pilot rounds".into());
                }
                let mut running_ub =
                    validate_preflight_pair(*preflight, short, long, max_queued, cap)?;
                if let Some(round0) = completed_pilots.first() {
                    replay_completed_round(
                        round0,
                        max_queued,
                        cap,
                        &mut running_ub,
                        "unresolved pilot round 0",
                    )?;
                    if !drifting([round0[1], round0[3], round0[5]]) {
                        return Err(
                            "unresolved pilot round 1 occurred after non-drifting pilot round 0"
                                .into(),
                        );
                    }
                }
                replay_prefix_to_zero_tie(
                    prefix,
                    PILOT_ARMS,
                    max_queued,
                    cap,
                    &mut running_ub,
                    "unresolved pilot prefix",
                )?;
                running_ub
            }
            UnresolvedStage::Window {
                preflight,
                completed_pilots,
                prefix,
            } => {
                let first = completed_pilots
                    .first()
                    .ok_or("unresolved window attempt missing completed pilot round")?;
                let mut running_ub =
                    validate_preflight_pair(*preflight, short, long, max_queued, cap)?;
                let expected_rounds = 1 + usize::from(drifting([first[1], first[3], first[5]]));
                if completed_pilots.len() != expected_rounds {
                    return Err("unresolved window attempt has invalid pilot round count".into());
                }
                for (r_idx, round) in completed_pilots.iter().enumerate() {
                    replay_completed_round(
                        round,
                        max_queued,
                        cap,
                        &mut running_ub,
                        &format!("unresolved window pilot round {r_idx}"),
                    )?;
                }
                replay_prefix_to_zero_tie(
                    prefix,
                    WINDOW_ARMS,
                    max_queued,
                    cap,
                    &mut running_ub,
                    "unresolved window prefix",
                )?;
                running_ub
            }
        };
        if let Some(cap) = cap {
            // Doubling `batch_scale` scales every observed non-zero arm by ~2x;
            // if even a single arm (chunk_width = 1) would exceed `cap`, fail closed.
            if worst_nonzero * 2.0 > cap {
                return Err(format!(
                    "unresolved exact 0.0 probe duration at batch_scale={} (doubling from {:.3}s would exceed watchdog cap {:.3}s)",
                    self.batch_scale, worst_nonzero, cap
                ));
            }
        }
        Ok(())
    }
}

enum ChunkOutcome {
    Completed,
    ZeroTie(Vec<f64>),
}

/// Three contrasts are the minimum for a median robust to a single delayed
/// block. Each block has both orders, with equal mean issue position.
/// B is the long arm. The final timed invocation leaves B's sink available.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Paired {
    short: u64,
    long: u64,
    /// Batch repetition multiplier applied identically to BOTH short and long
    /// arms (`>= 1`, power of two) to resolve exact `0.0` timer quantization ties.
    batch_scale: u32,
    /// Small 1-arm pre-flight `[t_short, t_long]` measured BEFORE submitting
    /// the full 6-arm pilot or 12-arm window.
    preflight: [f64; 2],
    /// Policy (including `max_queued` sink bound) under which this trial was
    /// collected. Always verified against the caller's expected probe-family
    /// `WatchdogPolicy`; never self-authorizing.
    policy: WatchdogPolicy,
    /// Retained unresolved attempts (with full prior-phase observations) that
    /// forced a whole-block restart at a doubled `batch_scale`.
    attempts: Vec<UnresolvedAttempt>,
    /// One or two balanced long-arm pilot triplets preceding the independent
    /// contrasts (paired 1:1 with `short_pilots`).
    pilots: Vec<[f64; 3]>,
    /// Balanced short-arm pilot observations proving both arms resolved before
    /// entering the independent 12-arm balanced window.
    short_pilots: Vec<[f64; 3]>,
    /// Exact dynamically budgeted chunk widths submitted for each pilot round.
    pilot_chunks: Vec<Vec<u8>>,
    /// Chronological BAAB, ABBA, BAAB at `batch_scale`. No clipping or deletion.
    seconds: [[f64; 4]; 3],
    /// Exact dynamically budgeted chunk widths submitted for the 12-arm window.
    window_chunks: Vec<u8>,
    /// True iff mandatory stopping halted expansion to the next span in `longs`
    /// because an observed chunk or conservative next-span projection exceeded `WATCHDOG_CAP_SECONDS`.
    watchdog_stopped: bool,
}

impl Paired {
    pub fn short(&self) -> u64 {
        self.short
    }
    pub fn long(&self) -> u64 {
        self.long
    }
    pub fn batch_scale(&self) -> u32 {
        self.batch_scale
    }
    pub fn max_queued(&self) -> u8 {
        self.policy.max_queued() as u8
    }
    pub fn preflight(&self) -> [f64; 2] {
        self.preflight
    }
    pub fn policy(&self) -> WatchdogPolicy {
        self.policy
    }
    pub fn attempts(&self) -> &[UnresolvedAttempt] {
        &self.attempts
    }
    pub fn seconds(&self) -> &[[f64; 4]; 3] {
        &self.seconds
    }
    pub fn pilots(&self) -> &[[f64; 3]] {
        &self.pilots
    }
    pub fn short_pilots(&self) -> &[[f64; 3]] {
        &self.short_pilots
    }
    pub fn pilot_chunks(&self) -> &[Vec<u8>] {
        &self.pilot_chunks
    }
    pub fn window_chunks(&self) -> &[u8] {
        &self.window_chunks
    }
    pub fn watchdog_stopped(&self) -> bool {
        self.watchdog_stopped
    }

    fn raw_short_arms(&self) -> [f64; 6] {
        let [x, y, z] = self.seconds;
        [x[1], x[2], y[0], y[3], z[1], z[2]]
    }

    fn raw_long_arms(&self) -> [f64; 6] {
        let [x, y, z] = self.seconds;
        [x[0], x[3], y[1], y[2], z[0], z[3]]
    }

    /// Maximum observed duration across EVERY actually submitted chunk
    /// (pre-flight arms, every pilot round's chunks, and every 12-arm window chunk).
    fn max_observed_chunk_seconds(&self) -> f64 {
        let mut worst = self.preflight[0].max(self.preflight[1]);
        for ((s, l), widths) in self
            .short_pilots
            .iter()
            .zip(&self.pilots)
            .zip(&self.pilot_chunks)
        {
            let round = [s[0], l[0], s[1], l[1], s[2], l[2]];
            worst = worst.max(max_chunk_sum_for_widths(&round, widths));
        }
        worst.max(max_chunk_sum_for_widths(
            self.seconds.as_flattened(),
            &self.window_chunks,
        ))
    }

    /// Single-authority mandatory-stopping predicate used identically by BOTH
    /// `windowed_series_inner` (fresh path) and `final_trial` (restored path).
    ///
    /// Includes ALL observed arms (short & long pre-flight, ALL short & long
    /// pilot rounds, and ALL 12 balanced window arms) plus ALL submitted chunks:
    /// expansion to `next_long` MUST stop if any observed chunk already exceeded
    /// `cap`, OR if the conservative linear projection of `next_long` from either
    /// the worst observed long arm or worst observed short arm exceeds `cap`.
    fn must_stop_before_next(&self, next_long: u64, cap: f64) -> bool {
        let observed_chunk = self.max_observed_chunk_seconds();
        let max_long_arm = self
            .raw_long_arms()
            .into_iter()
            .chain(self.pilots.iter().flatten().copied())
            .fold(self.preflight[1], f64::max);
        let max_short_arm = self
            .raw_short_arms()
            .into_iter()
            .chain(self.short_pilots.iter().flatten().copied())
            .fold(self.preflight[0], f64::max);
        let projected_from_long = max_long_arm * (next_long as f64 / self.long as f64);
        let projected_from_short = max_short_arm * (next_long as f64 / self.short as f64);
        observed_chunk > cap || projected_from_long > cap || projected_from_short > cap
    }

    /// Compare fixed-work response at entry and across the held-out window,
    /// normalized per single repetition (`batch_scale`).
    /// Preserve chronology. Neither excursion nor drift invalidates timing.
    pub fn long_seconds(&self) -> [f64; 6] {
        let scale = f64::from(self.batch_scale);
        self.raw_long_arms().map(|t| t / scale)
    }

    fn collect(
        short: u64,
        long: u64,
        policy: WatchdogPolicy,
        mut window: impl FnMut(&[u64], u32, &mut [f64]) -> Result<(), String>,
    ) -> Result<Self, String> {
        policy.validate()?;
        if short >= long {
            return Err("probe workloads must increase".into());
        }
        let max_queued = policy.max_queued();
        let watchdog_cap = policy.cap_seconds();
        let mut batch_scale = 1u32;
        let mut attempts = Vec::new();

        let escalate = |batch_scale: &mut u32,
                        attempts: &mut Vec<UnresolvedAttempt>,
                        stage: UnresolvedStage|
         -> Result<(), String> {
            let attempt = UnresolvedAttempt {
                batch_scale: *batch_scale,
                reason: UnresolvedReason::ZeroDurationTie,
                stage,
            };
            // Run the exact same escalation validator used on restore so fresh
            // and restored paths cannot diverge on prior-phase `running_ub`.
            attempt.validate_escalation(short, long, policy)?;
            attempts.push(attempt);
            let Some(next) = batch_scale
                .checked_mul(2)
                .filter(|&n| n <= MAX_BATCH_SCALE)
            else {
                return Err(format!(
                    "unresolved exact 0.0 probe duration after {} attempts (exhausted batch_scale={})",
                    attempts.len(),
                    *batch_scale
                ));
            };
            *batch_scale = next;
            Ok(())
        };

        // Re-budget chunk width BEFORE EVERY SINGLE CHUNK from the live running
        // conservative arm estimate `running_ub`, updating `running_ub` immediately
        // after each chunk completes (including repeat pilot rounds).
        let run_adaptive_chunks =
            |window: &mut dyn FnMut(&[u64], u32, &mut [f64]) -> Result<(), String>,
             plan: &[u64],
             scale: u32,
             running_ub: &mut f64,
             out: &mut [f64],
             widths: &mut Vec<u8>|
             -> Result<ChunkOutcome, String> {
                let mut offset = 0usize;
                while offset < plan.len() {
                    let chunk_width = match watchdog_cap {
                        Some(cap) => budgeted_chunk_arms(max_queued, *running_ub, cap)
                            .ok_or_else(|| {
                                format!(
                                    "observed arm {:.3}s exceeded watchdog ceiling {:.3}s before next chunk at ({short}, {long}, scale={scale})",
                                    *running_ub, cap
                                )
                            })?,
                        None => max_queued,
                    };
                    let len = (plan.len() - offset).min(chunk_width);
                    let chunk = &plan[offset..offset + len];
                    let slots = &mut out[offset..offset + len];
                    window(chunk, scale, slots)?;
                    for &t in slots.iter() {
                        non_negative(t)?;
                    }
                    if slots.contains(&0.0) {
                        return Ok(ChunkOutcome::ZeroTie(out[..offset + len].to_vec()));
                    }
                    for &t in slots.iter() {
                        *running_ub = running_ub.max(t);
                    }
                    widths.push(len as u8);
                    offset += len;
                }
                Ok(ChunkOutcome::Completed)
            };

        'attempt: loop {
            // Step 1: Small 1-arm pre-flight on `short` BEFORE submitting any `long` arm.
            let mut t_short = [0.0_f64; 1];
            window(&[short], batch_scale, &mut t_short)?;
            non_negative(t_short[0])?;
            if t_short[0] == 0.0 {
                escalate(&mut batch_scale, &mut attempts, UnresolvedStage::PreflightShort)?;
                continue 'attempt;
            }
            if let Some(cap) = watchdog_cap {
                if t_short[0] > cap {
                    return Err(format!(
                        "probe pre-flight short arm {:.3}s exceeded watchdog ceiling {:.3}s at (short={short}, scale={batch_scale})",
                        t_short[0], cap
                    ));
                }
                // Conservatively project first `long` from `t_short` via linear scaling
                // BEFORE submitting the `long` pre-flight arm (fail closed if > cap).
                let projected_first_long = t_short[0] * (long as f64 / short as f64);
                if projected_first_long > cap {
                    return Err(format!(
                        "conservative projection of first long arm ({:.3}s = {:.3}s * {long}/{short}) exceeded watchdog ceiling {:.3}s before submitting long",
                        projected_first_long, t_short[0], cap
                    ));
                }
            }

            // Step 2: Small 1-arm pre-flight on `long` BEFORE submitting the 6-arm pilot.
            let mut running_ub = t_short[0];
            let mut t_long = [0.0_f64; 1];
            window(&[long], batch_scale, &mut t_long)?;
            non_negative(t_long[0])?;
            if t_long[0] == 0.0 {
                escalate(
                    &mut batch_scale,
                    &mut attempts,
                    UnresolvedStage::PreflightLong {
                        t_short: t_short[0],
                    },
                )?;
                continue 'attempt;
            }
            running_ub = running_ub.max(t_long[0]);
            if let Some(cap) = watchdog_cap {
                if budgeted_chunk_arms(max_queued, running_ub, cap).is_none() {
                    return Err(format!(
                        "probe pre-flight long arm {:.3}s exceeded watchdog ceiling {:.3}s at ({short}, {long}, scale={batch_scale})",
                        t_long[0], cap
                    ));
                }
            }
            let preflight = [t_short[0], t_long[0]];

            // Step 3: Balanced adaptive pilot (3 interleaved (short, long) pairs per
            // round, re-budgeted AFTER EVERY COMPLETED CHUNK including repeat round 2).
            let mut pilots = Vec::new();
            let mut short_pilots = Vec::new();
            let mut completed_pilot_rounds: Vec<[f64; PILOT_ARMS]> = Vec::new();
            let mut pilot_chunks = Vec::new();
            let pilot_plan = [short, long, short, long, short, long];
            loop {
                let mut raw = [0.; PILOT_ARMS];
                let mut widths = Vec::new();
                match run_adaptive_chunks(
                    &mut window,
                    &pilot_plan,
                    batch_scale,
                    &mut running_ub,
                    &mut raw,
                    &mut widths,
                )? {
                    ChunkOutcome::Completed => {}
                    ChunkOutcome::ZeroTie(obs) => {
                        escalate(
                            &mut batch_scale,
                            &mut attempts,
                            UnresolvedStage::Pilot {
                                preflight,
                                completed_pilots: completed_pilot_rounds,
                                prefix: obs,
                            },
                        )?;
                        continue 'attempt;
                    }
                }
                let s_triple = [raw[0], raw[2], raw[4]];
                let l_triple = [raw[1], raw[3], raw[5]];
                short_pilots.push(s_triple);
                pilots.push(l_triple);
                completed_pilot_rounds.push(raw);
                pilot_chunks.push(widths);
                if !drifting(l_triple) || pilots.len() == 2 {
                    break;
                }
            }

            // Step 4: Independent 12-arm balanced BAAB/ABBA/BAAB window, re-budgeted
            // AFTER EVERY COMPLETED CHUNK from the live running conservative estimate.
            let [a, b] = [short, long];
            let plan = [b, a, a, b, a, b, b, a, b, a, a, b];
            let mut seconds = [[0.; 4]; 3];
            let mut window_chunks = Vec::new();
            match run_adaptive_chunks(
                &mut window,
                &plan,
                batch_scale,
                &mut running_ub,
                seconds.as_flattened_mut(),
                &mut window_chunks,
            )? {
                ChunkOutcome::Completed => {}
                ChunkOutcome::ZeroTie(obs) => {
                    // Restart the whole pre-flight + pilot + balanced block at a larger
                    // batch_scale, retaining ALL prior-phase observations for restore parity.
                    escalate(
                        &mut batch_scale,
                        &mut attempts,
                        UnresolvedStage::Window {
                            preflight,
                            completed_pilots: completed_pilot_rounds,
                            prefix: obs,
                        },
                    )?;
                    continue 'attempt;
                }
            }

            let result = Self {
                short,
                long,
                batch_scale,
                preflight,
                policy,
                attempts,
                pilots,
                short_pilots,
                pilot_chunks,
                seconds,
                window_chunks,
                watchdog_stopped: false,
            };
            result.differences(policy)?;
            return Ok(result);
        }
    }

    /// Validate all recorded observations, dynamic chunk widths, escalation
    /// history (including full prior-phase observations), and caller-owned
    /// [`WatchdogPolicy`] (including `max_queued`) before returning the three
    /// per-repetition signed contrasts.
    pub fn differences(&self, expected: WatchdogPolicy) -> Result<[f64; 3], String> {
        expected.validate()?;
        if self.policy != expected {
            return Err(format!(
                "recorded watchdog policy {:?} disagrees with expected probe-family policy {:?}",
                self.policy, expected
            ));
        }
        if self.short >= self.long {
            return Err("probe workloads must increase".into());
        }
        if self.batch_scale == 0
            || !self.batch_scale.is_power_of_two()
            || self.batch_scale > MAX_BATCH_SCALE
        {
            return Err(format!("invalid probe batch_scale {}", self.batch_scale));
        }
        let max_queued = expected.max_queued();
        // Replay and validate the complete adaptive escalation history leading to
        // `batch_scale` using the exact same validator as fresh collection.
        let mut expected_scale = 1u32;
        for attempt in &self.attempts {
            if attempt.batch_scale != expected_scale {
                return Err("adaptive pilot attempts violate doubling schedule".into());
            }
            attempt.validate_escalation(self.short, self.long, expected)?;
            expected_scale = expected_scale
                .checked_mul(2)
                .ok_or("adaptive pilot scale overflow")?;
        }
        if expected_scale != self.batch_scale {
            return Err("batch_scale disagrees with adaptive pilot attempts".into());
        }

        let first = *self.pilots.first().ok_or("missing timing pilots")?;
        if self.pilots.len() != 1 + usize::from(drifting(first))
            || self.short_pilots.len() != self.pilots.len()
            || self.pilot_chunks.len() != self.pilots.len()
        {
            return Err("invalid timing pilot sequence".into());
        }
        for &t in self.pilots.iter().chain(&self.short_pilots).flatten() {
            positive(t)?;
        }
        for &t in self.seconds.as_flattened() {
            positive(t)?;
        }

        // Replay pre-flight projection and dynamic per-chunk re-budgeting
        // deterministically under the caller's expected WatchdogPolicy.
        let cap = expected.cap_seconds();
        let mut running_ub =
            validate_preflight_pair(self.preflight, self.short, self.long, max_queued, cap)?;
        for (round_idx, ((s, l), widths)) in self
            .short_pilots
            .iter()
            .zip(&self.pilots)
            .zip(&self.pilot_chunks)
            .enumerate()
        {
            let round = [s[0], l[0], s[1], l[1], s[2], l[2]];
            replay_adaptive_chunks(
                &round,
                widths,
                max_queued,
                cap,
                &mut running_ub,
                &format!("pilot round {round_idx}"),
            )?;
        }
        replay_adaptive_chunks(
            self.seconds.as_flattened(),
            &self.window_chunks,
            max_queued,
            cap,
            &mut running_ub,
            "balanced window",
        )?;

        let scale = f64::from(self.batch_scale);
        let mut diff = [0.; 3];
        for (i, &[a, b, c, d]) in self.seconds.iter().enumerate() {
            let outside = ((a - b) / 2. + (d - c) / 2.) / scale;
            diff[i] = if i % 2 == 0 { outside } else { -outside };
        }
        Ok(diff)
    }

    /// Per-block throughput extrema require three positive increments.
    /// A flat or negative increment is valid elapsed evidence without a
    /// resolved differential. Keep all observations when increasing work.
    pub fn differential(
        &self,
        work_per_iteration: f64,
        expected: WatchdogPolicy,
    ) -> Result<Option<SampledRate>, String> {
        positive(work_per_iteration)?;
        let differences = self.differences(expected)?;
        if differences.iter().any(|d| *d <= 0.) {
            return Ok(None);
        }
        body(
            work_per_iteration * (self.long - self.short) as f64,
            differences,
        )
        .map(Some)
    }

    /// Direct measured rate on the long arm, without subtracting a fitted intercept.
    pub fn achieved(
        &self,
        work_per_iteration: f64,
        expected: WatchdogPolicy,
    ) -> Result<SampledRate, String> {
        self.differences(expected)?;
        achieved(work_per_iteration * self.long as f64, self.long_seconds())
    }

    /// `PhysicalService::Launch` estimator: strictly orthogonal to
    /// `SampledRate::includes_dispatch` (never tags `Launch` `.inclusive()`).
    pub(super) fn launch_rate(&self, expected: WatchdogPolicy) -> Result<LaunchRate, String> {
        let differences = self.differences(expected)?;
        if differences.iter().all(|&d| d > 0.) {
            let rate = observed(differences.map(|s| s * 1e9 / (self.long - self.short) as f64))?;
            return LaunchRate::differential(rate);
        }
        let rate = observed(self.long_seconds().map(|s| s * 1e9 / self.long as f64))?;
        LaunchRate::amortized_batch(rate)
    }

    /// Non-Launch serial event latency (e.g. workgroup/subgroup barriers).
    /// Flat responses tag `.inclusive()` because the measured window includes dispatch.
    pub(super) fn event_ns(&self, expected: WatchdogPolicy) -> Result<SampledRate, String> {
        let launch = self.launch_rate(expected)?;
        Ok(if launch.is_amortized_batch() {
            launch.rate().inclusive()
        } else {
            launch.rate()
        })
    }
}

/// Minimum certified contrast bounds for accepting a dispatch-free differential
/// rate on a [`Paired`] trial (and for stopping span escalation in
/// [`windowed_series_certified`] / replaying the stop decision in
/// [`final_trial_certified`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ContrastFloor {
    pub(super) timer_unit_s: f64,
    pub(super) min_ticks: f64,
    pub(super) min_snr: f64,
}

impl ContrastFloor {
    pub(super) fn validate(self) -> Result<(), String> {
        if !self.timer_unit_s.is_finite() || self.timer_unit_s <= 0.0 {
            return Err(format!("invalid backend timer unit {}", self.timer_unit_s));
        }
        if !self.min_ticks.is_finite() || self.min_ticks <= 0.0 {
            return Err(format!("invalid min contrast ticks {}", self.min_ticks));
        }
        if !self.min_snr.is_finite() || self.min_snr <= 0.0 {
            return Err(format!("invalid min contrast SNR {}", self.min_snr));
        }
        Ok(())
    }
}

impl Paired {
    /// True iff this balanced trial satisfies positive differential contrast
    /// AND, when `floor` is given, meets BOTH the timer-unit quantization floor
    /// (`delta >= min_ticks * timer_unit_s`) and replicate-SNR floor
    /// (`delta >= min_snr * half_spread`). Single-authority predicate shared by
    /// fresh span escalation, cache-restore validation, and `certified_paired_rate`.
    pub(super) fn is_certified(
        &self,
        expected: WatchdogPolicy,
        floor: Option<ContrastFloor>,
    ) -> Result<bool, String> {
        let diffs = self.differences(expected)?;
        if diffs.iter().any(|&d| d <= 0.0) {
            return Ok(false);
        }
        let Some(floor) = floor else {
            return Ok(true);
        };
        floor.validate()?;
        let scale = f64::from(self.batch_scale());
        let mut batch_diffs = diffs.map(|d| d * scale);
        batch_diffs.sort_by(f64::total_cmp);
        let delta = batch_diffs[1];
        let half_spread = 0.5 * (batch_diffs[2] - batch_diffs[0]);
        Ok(delta >= floor.min_ticks * floor.timer_unit_s && delta >= floor.min_snr * half_spread)
    }
}

/// Increase the work span under [`WatchdogPolicy::GpuChunkCap`] only when a
/// positive coefficient is unresolved. Retain the full ordered prefix.
#[cfg(test)]
pub(super) fn series(
    short: u64,
    longs: &[u64],
    mut measure: impl FnMut(u64) -> Result<f64, String>,
) -> Result<Vec<Paired>, String> {
    windowed_series_inner(
        short,
        longs,
        WatchdogPolicy::gpu_full_window(),
        None,
        |plan, scale, seconds| {
            for (&n, slot) in plan.iter().zip(seconds) {
                let scaled = n
                    .checked_mul(u64::from(scale))
                    .ok_or_else(|| "scaled workload overflow".to_string())?;
                *slot = measure(scaled)?;
            }
            Ok(())
        },
    )
}

#[cfg(test)]
fn series_unbounded(
    short: u64,
    longs: &[u64],
    mut measure: impl FnMut(u64) -> Result<f64, String>,
) -> Result<Vec<Paired>, String> {
    windowed_series_unbounded(short, longs, |plan, seconds| {
        for (&n, slot) in plan.iter().zip(seconds) {
            *slot = measure(n)?;
        }
        Ok(())
    })
}

#[cfg(test)]
fn windowed_series_unbounded(
    short: u64,
    longs: &[u64],
    mut measure: impl FnMut(&[u64], &mut [f64]) -> Result<(), String>,
) -> Result<Vec<Paired>, String> {
    windowed_series_inner(
        short,
        longs,
        WatchdogPolicy::Unbounded,
        None,
        |plan, scale, seconds| {
            if scale == 1 {
                measure(plan, seconds)
            } else {
                let scaled: Vec<u64> = plan
                    .iter()
                    .map(|&n| {
                        n.checked_mul(u64::from(scale))
                            .ok_or_else(|| "scaled workload overflow".to_string())
                    })
                    .collect::<Result<_, _>>()?;
                measure(&scaled, seconds)
            }
        },
    )
}

/// Production GPU series with first-long projection, dynamic per-chunk
/// re-budgeting (`max_queued` = physical sink capacity in `1..=WINDOW_ARMS`),
/// balanced adaptive `batch_scale`, and mandatory stopping under
/// [`WatchdogPolicy::GpuChunkCap`].
pub(super) fn windowed_series_guarded(
    short: u64,
    longs: &[u64],
    max_queued: usize,
    measure: impl FnMut(&[u64], u32, &mut [f64]) -> Result<(), String>,
) -> Result<Vec<Paired>, String> {
    let policy = WatchdogPolicy::gpu_chunk_cap(max_queued)?;
    windowed_series_inner(short, longs, policy, None, measure)
}

/// Production GPU series that escalates across `longs` until the trial meets
/// [`ContrastFloor`] (timer-unit quantization AND replicate-SNR bounds), or
/// mandatory watchdog stop / ladder exhaustion is reached.
pub(super) fn windowed_series_certified(
    short: u64,
    longs: &[u64],
    max_queued: usize,
    floor: ContrastFloor,
    measure: impl FnMut(&[u64], u32, &mut [f64]) -> Result<(), String>,
) -> Result<Vec<Paired>, String> {
    floor.validate()?;
    let policy = WatchdogPolicy::gpu_chunk_cap(max_queued)?;
    windowed_series_inner(short, longs, policy, Some(floor), measure)
}

fn windowed_series_inner(
    short: u64,
    longs: &[u64],
    policy: WatchdogPolicy,
    floor: Option<ContrastFloor>,
    mut measure: impl FnMut(&[u64], u32, &mut [f64]) -> Result<(), String>,
) -> Result<Vec<Paired>, String> {
    policy.validate()?;
    if let Some(f) = floor {
        f.validate()?;
    }
    if longs.is_empty() {
        return Err("empty work span ladder".into());
    }
    let watchdog_cap = policy.cap_seconds();
    let mut trials = Vec::new();
    for (idx, &long) in longs.iter().enumerate() {
        let mut trial = Paired::collect(short, long, policy, &mut measure)?;
        let resolved = trial.is_certified(policy, floor)?;
        if resolved {
            trials.push(trial);
            break;
        }
        if let (Some(cap), Some(&next_long)) = (watchdog_cap, longs.get(idx + 1)) {
            if trial.must_stop_before_next(next_long, cap) {
                trial.watchdog_stopped = true;
                trials.push(trial);
                break;
            }
        }
        trials.push(trial);
    }
    Ok(trials)
}

/// Replay and validate the complete adaptive work schedule against the
/// caller-owned probe-family [`WatchdogPolicy`] (including first-long
/// projection, dynamic per-chunk re-budgeting, balanced pilot escalation, and
/// mandatory watchdog stopping identically across fresh and restored paths).
pub(super) fn final_trial<'a>(
    trials: &'a [Paired],
    short: u64,
    longs: &[u64],
    expected: WatchdogPolicy,
) -> Result<&'a Paired, String> {
    final_trial_inner(trials, short, longs, expected, None)
}

/// Replay and validate a [`windowed_series_certified`] schedule against the
/// exact same [`WatchdogPolicy`] and [`ContrastFloor`] across fresh and
/// restored paths.
pub(super) fn final_trial_certified<'a>(
    trials: &'a [Paired],
    short: u64,
    longs: &[u64],
    expected: WatchdogPolicy,
    floor: ContrastFloor,
) -> Result<&'a Paired, String> {
    floor.validate()?;
    final_trial_inner(trials, short, longs, expected, Some(floor))
}

fn final_trial_inner<'a>(
    trials: &'a [Paired],
    short: u64,
    longs: &[u64],
    expected: WatchdogPolicy,
    floor: Option<ContrastFloor>,
) -> Result<&'a Paired, String> {
    if trials.is_empty() || trials.len() > longs.len() {
        return Err("incomplete timing series".into());
    }
    let cap = expected.cap_seconds();
    for (i, t) in trials.iter().enumerate() {
        let resolved = t.is_certified(expected, floor)?;
        let is_last = i + 1 == trials.len();
        let must_stop = cap.is_some_and(|cap| {
            i + 1 < longs.len() && t.must_stop_before_next(longs[i + 1], cap)
        });
        if resolved && t.watchdog_stopped {
            return Err("watchdog_stopped invalid on resolved span".into());
        }
        if !resolved && t.watchdog_stopped != must_stop {
            return Err(if must_stop {
                "timing series failed to enforce mandatory watchdog stop".into()
            } else {
                "watchdog_stopped set without exceeding watchdog ceiling".into()
            });
        }
        if (t.short, t.long) != (short, longs[i])
            || (resolved || i + 1 == longs.len() || t.watchdog_stopped) != is_last
        {
            return Err("timing series violates its work schedule".into());
        }
    }
    Ok(&trials[trials.len() - 1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_operand::DispatchEstimatorOrigin;

    #[test]
    fn differential_cancels_linear_issue_drift_and_retains_signed_delays() {
        let mut index = 0;
        let paired = series_unbounded(2, &[8], |n| {
            index += 1;
            Ok(40. + (n * 2) as f64 + index as f64)
        })
        .unwrap()
        .remove(0);
        assert_eq!(paired.differences(WatchdogPolicy::Unbounded).unwrap(), [12.; 3]);
        let sample = paired
            .differential(4., WatchdogPolicy::Unbounded)
            .unwrap()
            .unwrap();
        assert!(!sample.includes_dispatch());
        assert_eq!(sample.nominal(), 2. / 1e9);
        let mut interrupted = paired;
        interrupted.seconds[1][0] += 40.;
        assert_eq!(
            interrupted.differences(WatchdogPolicy::Unbounded).unwrap(),
            [12., -8., 12.]
        );
        assert!(interrupted
            .differential(4., WatchdogPolicy::Unbounded)
            .unwrap()
            .is_none());
        assert!(interrupted
            .achieved(4., WatchdogPolicy::Unbounded)
            .unwrap()
            .includes_dispatch());
    }

    #[test]
    fn pilots_bound_the_lead_and_never_select_the_paid_window() {
        for (first, expected) in [
            ([1., 2., 3.], 2),
            ([3., 2., 1.], 2),
            ([1., 3., 2.], 1),
            ([2.; 3], 1),
        ] {
            let mut calls = 0;
            let trials = windowed_series_unbounded(1, &[4], |plan, seconds| {
                calls += 1;
                if plan.len() == 1 {
                    seconds[0] = if plan[0] == 1 { 0.5 } else { first[0] };
                } else if plan.len() == PILOT_ARMS {
                    assert_eq!(plan, [1, 4, 1, 4, 1, 4]);
                    seconds[0] = 0.5;
                    seconds[1] = first[0];
                    seconds[2] = 0.5;
                    seconds[3] = first[1];
                    seconds[4] = 0.5;
                    seconds[5] = first[2];
                } else {
                    assert_eq!(plan.len(), WINDOW_ARMS);
                    for (&n, time) in plan.iter().zip(seconds) {
                        *time = n as f64 * 10.;
                    }
                }
                Ok(())
            })
            .unwrap();
            // 2 pre-flight 1-arm calls + `expected` 6-arm pilots + 1 12-arm window.
            assert_eq!(calls, 2 + expected + 1);
            assert_eq!(trials[0].pilots(), vec![first; expected]);
            assert_eq!(trials[0].short_pilots(), vec![[0.5; 3]; expected]);
            assert_eq!(trials[0].long_seconds(), [40.; 6]);
            assert_eq!(
                trials[0].differences(WatchdogPolicy::Unbounded).unwrap(),
                [30.; 3]
            );
        }
    }

    #[test]
    fn flat_windows_preserve_elapsed_without_fabricating_increment() {
        let windows = [4, 16];
        let trials = series_unbounded(1, &windows, |_| Ok(1.)).unwrap();
        assert!(final_trial(&trials[..1], 1, &windows, WatchdogPolicy::Unbounded).is_err());
        let last = final_trial(&trials, 1, &windows, WatchdogPolicy::Unbounded).unwrap();
        assert_eq!(
            last.differential(8., WatchdogPolicy::Unbounded).unwrap(),
            None
        );
        assert_eq!(
            last.achieved(8., WatchdogPolicy::Unbounded)
                .unwrap()
                .nominal(),
            128. / 1e9
        );

        let amortized = last.launch_rate(WatchdogPolicy::Unbounded).unwrap();
        assert_eq!(amortized.origin(), DispatchEstimatorOrigin::AmortizedBatch);
        assert!(!amortized.rate().includes_dispatch());
        assert_eq!(amortized.nominal(), 1e9 / 16.);

        let flat_event = last.event_ns(WatchdogPolicy::Unbounded).unwrap();
        assert!(flat_event.includes_dispatch());
        assert_eq!(flat_event.nominal(), 1e9 / 16.);

        let increasing = series_unbounded(1, &windows, |n| Ok(n as f64)).unwrap();
        assert_eq!(increasing.len(), 1);
        let diff = increasing[0].launch_rate(WatchdogPolicy::Unbounded).unwrap();
        assert_eq!(diff.origin(), DispatchEstimatorOrigin::DifferentialSlope);
        assert!(!diff.rate().includes_dispatch());
        assert_eq!(diff.nominal(), 1e9);

        for invalid in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(series_unbounded(1, &[4], |_| Ok(invalid)).is_err());
            assert!(achieved(1., [invalid]).is_err());
        }
    }

    #[test]
    fn first_long_projected_from_short_never_submits_long() {
        // short = 60 ms, long = 4 * short -> linear projection is 240 ms > 150 ms.
        // Callback log must prove 0 long submissions ever occurred.
        let mut log: Vec<(Vec<u64>, u32)> = Vec::new();
        let err = windowed_series_guarded(1, &[4], WINDOW_ARMS, |plan, scale, seconds| {
            log.push((plan.to_vec(), scale));
            assert_eq!(plan, [1], "must fail closed before ever submitting long");
            seconds[0] = 0.060;
            Ok(())
        });
        assert!(err.is_err());
        assert_eq!(log, vec![(vec![1], 1)]);

        // Also verify oversized short alone (> 150 ms) rejects with 0 long submissions.
        let mut log_short_over: Vec<Vec<u64>> = Vec::new();
        let err = windowed_series_guarded(1, &[4], WINDOW_ARMS, |plan, _scale, seconds| {
            log_short_over.push(plan.to_vec());
            seconds[0] = 0.160;
            Ok(())
        });
        assert!(err.is_err());
        assert_eq!(log_short_over, vec![vec![1]]);

        // And short = 10 ms (projected long = 40 ms <= 150 ms) admits 1-arm long pre-flight,
        // which observes 160 ms > 150 ms and rejects BEFORE submitting the 6-arm pilot.
        let mut log_long_over: Vec<Vec<u64>> = Vec::new();
        let err = windowed_series_guarded(1, &[4], WINDOW_ARMS, |plan, _scale, seconds| {
            log_long_over.push(plan.to_vec());
            for (&n, slot) in plan.iter().zip(seconds) {
                *slot = if n == 1 { 0.010 } else { 0.160 };
            }
            Ok(())
        });
        assert!(err.is_err());
        assert_eq!(log_long_over, vec![vec![1], vec![4]]);
    }

    #[test]
    fn mid_pilot_timing_increase_rebudgets_every_chunk_including_repeats_and_stops() {
        // Sub-case A: Mid-pilot rise triggers dynamic chunk tightening BEFORE the
        // next chunk AND before repeat pilot round 2, with zero predicted over-budget
        // submissions in the callback log.
        let mut call_idx = 0usize;
        let mut log: Vec<(Vec<u64>, f64)> = Vec::new();
        let mut running_ub = 0.0_f64;
        let trials = windowed_series_guarded(1, &[4], 4, |plan, _scale, seconds| {
            call_idx += 1;
            // Verify predicted chunk total under prior observed running_ub never exceeds cap.
            if call_idx > 2 {
                let predicted = (plan.len() as f64) * running_ub;
                assert!(
                    predicted <= WATCHDOG_CAP_SECONDS,
                    "call {call_idx} submitted {} arms with running_ub={running_ub:.3}s (predicted {predicted:.3}s > cap)",
                    plan.len()
                );
            }
            match call_idx {
                1 => {
                    assert_eq!(plan, [1]);
                    seconds[0] = 0.010;
                }
                2 => {
                    assert_eq!(plan, [4]);
                    seconds[0] = 0.025; // -> initial chunk width = min(4, floor(150/25)) = 4
                }
                3 => {
                    // Pilot round 1 chunk 0 (4 arms): timings rise to 55 ms!
                    assert_eq!(plan, [1, 4, 1, 4]);
                    seconds.copy_from_slice(&[0.010, 0.050, 0.010, 0.055]);
                }
                4 => {
                    // Pilot round 1 chunk 1 MUST be dynamically re-budgeted to <= 2 arms (floor(150/55) = 2)!
                    // Third long pilot = 60 ms -> drifting [50, 55, 60] triggers repeat pilot round 2!
                    assert_eq!(plan, [1, 4]);
                    seconds.copy_from_slice(&[0.010, 0.060]);
                }
                5..=7 => {
                    // Repeat pilot round 2 MUST ALSO use re-budgeted width 2 (floor(150/60) = 2), NOT stale 4!
                    assert_eq!(plan.len(), 2, "repeat pilot round must re-budget to 2 arms");
                    seconds[0] = 0.010;
                    seconds[1] = 0.060;
                }
                _ => {
                    // 12-arm balanced window MUST stay within <= 2 arms (and tighten to 1 if an arm hits 80 ms!).
                    if call_idx == 8 {
                        assert_eq!(plan.len(), 2);
                        seconds[0] = 0.080; // rises to 80 ms -> remaining chunks MUST tighten to 1!
                        seconds[1] = 0.010;
                    } else {
                        assert_eq!(
                            plan.len(),
                            1,
                            "window chunk after 80 ms arm must tighten to 1 arm"
                        );
                        seconds[0] = if plan[0] == 1 { 0.010 } else { 0.080 };
                    }
                }
            }
            for &t in seconds.iter() {
                running_ub = running_ub.max(t);
            }
            log.push((plan.to_vec(), seconds.iter().sum()));
            Ok(())
        })
        .unwrap();
        let policy4 = WatchdogPolicy::gpu_chunk_cap(4).unwrap();
        let trial = final_trial(&trials, 1, &[4], policy4).unwrap();
        assert_eq!(trial.pilot_chunks(), &[vec![4, 2], vec![2, 2, 2]]);
        assert_eq!(trial.window_chunks(), &[2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
        assert!(trial.differences(policy4).is_ok());

        // Sub-case B: Mid-pilot arm spikes > 150 ms -> immediately stops BEFORE
        // submitting pilot chunk 1 or any 12-arm window chunk.
        let mut spike_log: Vec<Vec<u64>> = Vec::new();
        let err = windowed_series_guarded(1, &[4], 4, |plan, _scale, seconds| {
            spike_log.push(plan.to_vec());
            match spike_log.len() {
                1 => seconds[0] = 0.010,
                2 => seconds[0] = 0.030,
                3 => seconds.copy_from_slice(&[0.010, 0.030, 0.010, 0.160]),
                _ => panic!("must stop immediately after 160 ms pilot arm before submitting next chunk"),
            }
            Ok(())
        });
        assert!(err.is_err());
        assert_eq!(spike_log, vec![vec![1], vec![4], vec![1, 4, 1, 4]]);
    }

    #[test]
    fn long_pilot_maximum_enforces_mandatory_stop_on_next_span() {
        // short = 2, longs = [4, 16]: pre-flight and window arms are flat 20 ms,
        // EXCEPT one long pilot arm takes 45 ms -> conservative next-span projection
        // 45 ms * (16 / 4) = 180 ms > 150 ms MUST stop before submitting long = 16!
        let mut saw_16 = false;
        let mut pilot_long_count = 0usize;
        let trials = windowed_series_guarded(2, &[4, 16], WINDOW_ARMS, |plan, _scale, seconds| {
            for (&n, slot) in plan.iter().zip(seconds) {
                if n == 16 {
                    saw_16 = true;
                }
                // Inject 45 ms on the 2nd long pilot arm (during 6-arm pilot).
                if plan.len() == PILOT_ARMS && n == 4 {
                    pilot_long_count += 1;
                    *slot = if pilot_long_count == 2 { 0.045 } else { 0.020 };
                } else {
                    *slot = 0.020;
                }
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(
            pilot_long_count, 3,
            "6-arm pilot must execute and inject 45 ms on the 2nd long pilot arm"
        );
        assert!(!saw_16, "long pilot maximum must prevent submitting long=16");
        assert_eq!(trials.len(), 1);
        assert!(trials[0].watchdog_stopped());
        assert!(final_trial(&trials, 2, &[4, 16], WatchdogPolicy::gpu_full_window()).is_ok());
    }

    #[test]
    fn chunk_only_excess_and_forged_policy_restore_rejection() {
        // Individual arms 13 ms / 14 ms (< 150 ms), but 12 * 14 = 168 ms > 150 ms.
        // Pre-enqueue budgeting splits window into chunks of <= 10 arms (<= 140 ms).
        let mut max_chunk_seen = 0usize;
        let trials = windowed_series_guarded(1, &[4], WINDOW_ARMS, |plan, _scale, seconds| {
            max_chunk_seen = max_chunk_seen.max(plan.len());
            for (&n, slot) in plan.iter().zip(seconds.iter_mut()) {
                *slot = if n == 1 { 0.013 } else { 0.014 };
            }
            let total: f64 = seconds.iter().sum();
            assert!(total <= WATCHDOG_CAP_SECONDS, "chunk total {total:.3}s > cap");
            Ok(())
        })
        .unwrap();
        let full = WatchdogPolicy::gpu_full_window();
        let trial = final_trial(&trials, 1, &[4], full).unwrap();
        assert_eq!(trial.window_chunks(), &[10, 2]);
        assert!(max_chunk_seen <= 10);

        // Tampering window_chunks to claim unsplit [12] is rejected on restore.
        let mut forged_chunk = trial.clone();
        forged_chunk.window_chunks = vec![12];
        assert!(forged_chunk.differences(full).is_err());

        // Mandatory stopping + forged-policy restore rejection:
        // short = 2, longs = [4, 16, 64], flat 40 ms -> projected long=4 is 80 ms <= 150 ms,
        // projected next span long=16 is 160 ms > 150 ms -> mandatory stop at long=4.
        let stopped = windowed_series_guarded(2, &[4, 16, 64], WINDOW_ARMS, |plan, _scale, seconds| {
            assert!(plan.len() <= 3, "chunk width must be <= floor(150/40) = 3");
            seconds.fill(0.040);
            Ok(())
        })
        .unwrap();
        assert_eq!(stopped.len(), 1);
        assert!(stopped[0].watchdog_stopped());
        let last = final_trial(&stopped, 2, &[4, 16, 64], full).unwrap();
        let launch = last.launch_rate(full).unwrap();
        assert_eq!(launch.origin(), DispatchEstimatorOrigin::AmortizedBatch);
        assert!(!launch.rate().includes_dispatch());

        // Forging policy = Unbounded and clearing watchdog_stopped with an illegal
        // continuation MUST be rejected when validated against the probe family's
        // expected `WatchdogPolicy::GpuChunkCap { max_queued: 12 }`!
        let mut forged_first = stopped[0].clone();
        forged_first.policy = WatchdogPolicy::Unbounded;
        forged_first.watchdog_stopped = false;
        let forged_second = Paired {
            long: 16,
            policy: WatchdogPolicy::Unbounded,
            watchdog_stopped: false,
            ..forged_first.clone()
        };
        assert!(
            final_trial(
                &[forged_first.clone(), forged_second.clone()],
                2,
                &[4, 16, 64],
                full,
            )
            .is_err(),
            "forged Unbounded policy must never bypass GpuChunkCap restore validation"
        );
        // Even keeping policy = GpuChunkCap while clearing watchdog_stopped & continuing fails!
        forged_first.policy = full;
        let mut illegal_second = forged_second;
        illegal_second.policy = full;
        assert!(
            final_trial(&[forged_first, illegal_second], 2, &[4, 16, 64], full).is_err()
        );
    }

    #[test]
    fn zero_tie_doubling_resolves_and_respects_watchdog_budget() {
        // Sub-case 1: short=1 ties at 0.0 for scale=1 and scale=2, resolves at scale=4
        // where long=4 takes 40 ms -> window chunks tighten to floor(150/40) = 3.
        let trials = windowed_series_guarded(1, &[4, 16], WINDOW_ARMS, |plan, scale, seconds| {
            for (&n, slot) in plan.iter().zip(seconds.iter_mut()) {
                if n == 1 {
                    let raw = f64::from(scale) * 0.2e-6;
                    *slot = if raw < 0.5e-6 { 0.0 } else { raw };
                } else {
                    *slot = f64::from(scale) * 0.010;
                }
            }
            let total: f64 = seconds.iter().sum();
            assert!(total <= WATCHDOG_CAP_SECONDS, "chunk exceeded cap: {total}");
            Ok(())
        })
        .unwrap();
        let full = WatchdogPolicy::gpu_full_window();
        let trial = final_trial(&trials, 1, &[4, 16], full).unwrap();
        assert_eq!(trial.batch_scale(), 4);
        assert_eq!(trial.window_chunks(), &[3, 3, 3, 3]);
        assert_eq!(trial.attempts().len(), 2);
        assert_eq!(trial.attempts()[0].batch_scale, 1);
        assert_eq!(trial.attempts()[0].reason, UnresolvedReason::ZeroDurationTie);
        assert_eq!(trial.attempts()[0].stage, UnresolvedStage::PreflightShort);
        assert_eq!(trial.attempts()[1].batch_scale, 2);
        assert_eq!(trial.attempts()[1].reason, UnresolvedReason::ZeroDurationTie);
        assert_eq!(trial.attempts()[1].stage, UnresolvedStage::PreflightShort);
        for d in trial.differences(full).unwrap() {
            assert!((d - (0.010 - 0.2e-6)).abs() < 1e-12, "got {d}");
        }
        let mut tampered = trial.clone();
        tampered.batch_scale = 2;
        assert!(tampered.differences(full).is_err());

        // Sub-case 2: unresolved 0.0 in balanced window restarts the whole block
        // and retains full prior-phase observations (preflight + completed pilots + window prefix).
        let mut window_calls = 0usize;
        let trials = windowed_series_guarded(1, &[4], WINDOW_ARMS, |plan, scale, seconds| {
            if plan.len() == WINDOW_ARMS {
                window_calls += 1;
            }
            for (idx, (&n, slot)) in plan.iter().zip(seconds).enumerate() {
                if plan.len() == WINDOW_ARMS && scale == 1 && idx == 7 {
                    *slot = 0.0;
                } else {
                    *slot = (n * u64::from(scale)) as f64 * 1e-6;
                }
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(window_calls, 2, "must restart whole balanced block");
        let trial = final_trial(&trials, 1, &[4], full).unwrap();
        assert_eq!(trial.batch_scale(), 2);
        assert_eq!(trial.attempts().len(), 1);
        match &trial.attempts()[0].stage {
            UnresolvedStage::Window {
                preflight,
                completed_pilots,
                prefix,
            } => {
                assert_eq!(*preflight, [1e-6, 4e-6]);
                assert_eq!(completed_pilots.len(), 1);
                assert_eq!(prefix.len(), WINDOW_ARMS);
            }
            other => panic!("expected UnresolvedStage::Window, got {other:?}"),
        }

        // Sub-case 3: zero tie when long arm is already 80 ms -> doubling would hit
        // 160 ms > 150 ms, so escalation rejects BEFORE submitting any scale=2 arm.
        let mut blown_log: Vec<(Vec<u64>, u32)> = Vec::new();
        let blown = windowed_series_guarded(1, &[4], WINDOW_ARMS, |plan, scale, seconds| {
            blown_log.push((plan.to_vec(), scale));
            match blown_log.len() {
                1 => {
                    assert_eq!(plan, [1]);
                    seconds[0] = 0.001;
                }
                2 => {
                    assert_eq!(plan, [4]);
                    seconds[0] = 0.080;
                }
                3 => {
                    // Pilot chunk 0 has width floor(150/80) = 1: first short pilot ties at 0.0.
                    assert_eq!((plan, scale), ([1].as_slice(), 1));
                    seconds[0] = 0.0;
                }
                _ => panic!("must fail closed before submitting scale=2 (0.080 * 2 > 0.150)"),
            }
            Ok(())
        });
        assert!(blown.is_err());
        assert_eq!(blown_log, vec![(vec![1], 1), (vec![4], 1), (vec![1], 1)]);
    }

    #[test]
    fn low_capacity_single_sink_respects_single_arm_budget() {
        let mut max_submitted = 0usize;
        let trials = windowed_series_guarded(1, &[4], 1, |plan, _scale, seconds| {
            assert_eq!(plan.len(), 1, "single-sink capacity must never submit > 1 arm");
            max_submitted = max_submitted.max(plan.len());
            seconds[0] = if plan[0] == 1 { 0.013 } else { 0.014 };
            Ok(())
        })
        .unwrap();
        assert_eq!(max_submitted, 1);
        let single = WatchdogPolicy::gpu_chunk_cap(1).unwrap();
        let trial = final_trial(&trials, 1, &[4], single).unwrap();
        assert_eq!(trial.max_queued(), 1);
        assert_eq!(trial.window_chunks(), &[1; 12]);
        assert!(!trial.watchdog_stopped());
        for d in trial.differences(single).unwrap() {
            assert!((d - 0.001).abs() < 1e-12);
        }
        // Validating a single-sink trial against a caller expecting full-window
        // capacity (max_queued = 12) MUST fail closed.
        assert!(trial.differences(WatchdogPolicy::gpu_full_window()).is_err());
    }

    #[test]
    fn forged_escalation_and_max_queued_tamper_rejected_on_fresh_and_restore() {
        let full = WatchdogPolicy::gpu_full_window();

        // 1. Fresh path: preflight=[1 ms, 4 ms], pilot round observes an 80 ms long arm
        //    (so window chunk 0 tightens to floor(150/80) = 1), then window chunk 0
        //    returns [0.0]. Doubling from 80 ms would reach 160 ms > 150 ms -> MUST
        //    reject BEFORE submitting any scale=2 arm!
        let mut fresh_log: Vec<(Vec<u64>, u32)> = Vec::new();
        let fresh_err = windowed_series_guarded(1, &[4], WINDOW_ARMS, |plan, scale, seconds| {
            fresh_log.push((plan.to_vec(), scale));
            match fresh_log.len() {
                1 => {
                    assert_eq!((plan, scale), ([1].as_slice(), 1));
                    seconds[0] = 0.001;
                }
                2 => {
                    assert_eq!((plan, scale), ([4].as_slice(), 1));
                    seconds[0] = 0.004;
                }
                3 => {
                    // 6-arm pilot: non-drifting [0.080, 0.004, 0.004] with 80 ms arm!
                    assert_eq!((plan, scale), ([1, 4, 1, 4, 1, 4].as_slice(), 1));
                    seconds.copy_from_slice(&[0.001, 0.080, 0.001, 0.004, 0.001, 0.004]);
                }
                4 => {
                    // Window chunk 0 tightened to 1 arm after 80 ms pilot -> returns [0.0].
                    assert_eq!((plan, scale), ([4].as_slice(), 1));
                    seconds[0] = 0.0;
                }
                _ => panic!("must fail closed before submitting scale=2 after 80 ms pilot"),
            }
            Ok(())
        });
        assert!(fresh_err.is_err());
        assert_eq!(fresh_log.len(), 4);
        assert!(fresh_log.iter().all(|(_, scale)| *scale == 1));

        // 2. Restored path: start from a legitimate scale=2 trial and forge its
        //    scale=1 attempt to record the illegal 80 ms pilot + [0.0] window chunk.
        //    Restore MUST reject identically to fresh!
        let valid_scale2 = windowed_series_guarded(1, &[4], WINDOW_ARMS, |plan, scale, seconds| {
            for (&n, slot) in plan.iter().zip(seconds) {
                *slot = if scale == 1 && n == 1 {
                    0.0
                } else {
                    (n * u64::from(scale)) as f64 * 0.002
                };
            }
            Ok(())
        })
        .unwrap();
        let base = final_trial(&valid_scale2, 1, &[4], full).unwrap();
        assert_eq!(base.batch_scale(), 2);

        let mut forged_80ms_pilot = base.clone();
        forged_80ms_pilot.attempts = vec![UnresolvedAttempt {
            batch_scale: 1,
            reason: UnresolvedReason::ZeroDurationTie,
            stage: UnresolvedStage::Window {
                preflight: [0.001, 0.004],
                completed_pilots: vec![[0.001, 0.080, 0.001, 0.004, 0.001, 0.004]],
                prefix: vec![0.0],
            },
        }];
        assert!(
            forged_80ms_pilot.differences(full).is_err(),
            "restore must reject 80 ms prior-phase pilot + [0.0] window escalation identically to fresh"
        );
        assert!(final_trial(&[forged_80ms_pilot], 1, &[4], full).is_err());

        // Stripping completed_pilots to hide the 80 ms pilot MUST ALSO be rejected!
        let mut stripped_pilots = base.clone();
        stripped_pilots.attempts = vec![UnresolvedAttempt {
            batch_scale: 1,
            reason: UnresolvedReason::ZeroDurationTie,
            stage: UnresolvedStage::Window {
                preflight: [0.001, 0.004],
                completed_pilots: vec![],
                prefix: vec![0.0],
            },
        }];
        assert!(
            stripped_pilots.differences(full).is_err(),
            "window attempt without completed pilot rounds must be rejected on restore"
        );

        // Forging an invalid chunk boundary in Window prefix MUST be rejected!
        let mut bad_boundary = base.clone();
        bad_boundary.attempts = vec![UnresolvedAttempt {
            batch_scale: 1,
            reason: UnresolvedReason::ZeroDurationTie,
            stage: UnresolvedStage::Window {
                preflight: [0.001, 0.004],
                completed_pilots: vec![[0.001, 0.004, 0.001, 0.004, 0.001, 0.004]],
                // With max_ub = 4 ms and max_queued = 12, window chunk 0 is 12 arms, not 1!
                prefix: vec![0.0],
            },
        }];
        assert!(
            bad_boundary.differences(full).is_err(),
            "prefix not ending on budgeted chunk boundary must be rejected on restore"
        );

        // 3. Tampering `max_queued` (downward 12 -> 1 or upward 1 -> 12) in persisted
        //    policy MUST be rejected against the caller's expected WatchdogPolicy!
        let mut tampered_down = base.clone();
        tampered_down.policy = WatchdogPolicy::gpu_chunk_cap(1).unwrap();
        tampered_down.pilot_chunks = vec![vec![1; PILOT_ARMS]];
        tampered_down.window_chunks = vec![1; WINDOW_ARMS];
        assert!(
            tampered_down.differences(full).is_err(),
            "tampered max_queued=1 must be rejected when caller expects max_queued=12"
        );
        assert!(
            final_trial(&[tampered_down], 1, &[4], full).is_err(),
            "final_trial must reject tampered max_queued"
        );
    }

    #[test]
    fn certified_series_escalates_past_subfloor_positive_long0_and_replays_strictly() {
        let full = WatchdogPolicy::gpu_full_window();
        let floor = ContrastFloor {
            timer_unit_s: 1.0e-6,
            min_ticks: 100.0,
            min_snr: 20.0,
        };

        // 1. Sub-timer-unit positive `long0 = 2` (`40 us` < `100 us`) escalates to
        //    `longs[1] = 8` (`280 us` >= `100 us`), and `final_trial_certified`
        //    accepts the 2-trial series while rejecting a premature stop at `long0`.
        let trials = windowed_series_certified(1, &[2, 8], WINDOW_ARMS, floor, |plan, scale, out| {
            for (&n, slot) in plan.iter().zip(out) {
                *slot = (50e-6 + n as f64 * 40e-6) * f64::from(scale);
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(trials.len(), 2, "must escalate past positive sub-floor long0");
        assert!(final_trial_certified(&trials[..1], 1, &[2, 8], full, floor).is_err());
        let last = final_trial_certified(&trials, 1, &[2, 8], full, floor).unwrap();
        assert_eq!(last.long(), 8);
        assert!(last.is_certified(full, Some(floor)).unwrap());

        // 2. Noisy positive `long0 = 2` (`delta = 200 us` >= `100 us`, but 6%
        //    half-spread > 5% SNR floor) escalates to clean `longs[1] = 8`!
        let mut call_on_long0 = 0usize;
        let noisy_trials =
            windowed_series_certified(1, &[2, 8], WINDOW_ARMS, floor, |plan, scale, out| {
                for (&n, slot) in plan.iter().zip(out) {
                    let jitter = if n == 2 {
                        call_on_long0 += 1;
                        if call_on_long0 > 4 {
                            match (call_on_long0 - 5) / 2 % 3 {
                                0 => -15e-6,
                                1 => 0.0,
                                _ => 15e-6,
                            }
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    *slot = (50e-6 + n as f64 * 200e-6 + jitter) * f64::from(scale);
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(
            noisy_trials.len(),
            2,
            "must escalate past noisy below-SNR long0"
        );
        let last_noisy = final_trial_certified(&noisy_trials, 1, &[2, 8], full, floor).unwrap();
        assert_eq!(last_noisy.long(), 8);
        assert!(last_noisy.is_certified(full, Some(floor)).unwrap());
    }
}
