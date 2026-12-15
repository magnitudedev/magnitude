//! Effective parallelism of a dependent FMA chain at native subgroup width.
//! `confirmed()` is kept internally to calibrate `GpuFmaStep`, `GpuFmaWave`,
//! and `WorkgroupMemory` (`PhysicalService::Occupancy` has been retired).

use super::super::{
    Allocation, DirectLaunchAbi, FmaOutput, FormedProgramsSnapshot, PROBE_FMA_SEED_A,
    PROBE_FMA_SEED_C, PROBE_FMA_SEED_X0, PreparedGpuProbe, admit_grid, allocate_probe_buffer,
    emit_probe_for_backend, emit_vec_fma, oracle_charge, protocol, queued_gpu_window,
    submit_gpu_batch, warmup_gpu,
};
use super::ProbeContext;
use seismic_operand::{PhysicalService, SampledRate};

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub(super) struct Point {
    groups: u32,
    threads: u32,
    work_per_thread: u64,
    seconds: [f64; 3],
    #[serde(rename = "median_rate_bits", serialize_with = "rate_bits")]
    rate: SampledRate,
}

// Preserve the exact rate across JSON readers with different decimal parsers.
fn rate_bits<S: serde::Serializer>(rate: &SampledRate, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_u64(rate.nominal().to_bits())
}

impl Point {
    pub(super) fn groups(&self) -> u32 {
        self.groups
    }

    pub(super) fn rate(&self) -> SampledRate {
        self.rate
    }

    pub(super) fn observe(
        groups: u32,
        threads: u32,
        work_per_thread: u64,
        seconds: [f64; 3],
    ) -> Result<Self, String> {
        let work = f64::from(groups) * f64::from(threads) * work_per_thread as f64;
        let rate = protocol::achieved(work, seconds)?;
        Ok(Self {
            groups,
            threads,
            work_per_thread,
            seconds,
            rate,
        })
    }
}

/// Select on search medians and reserve independent samples for estimation.
/// An isolated slow or fast dispatch cannot dictate the chosen grid.
fn select(points: &[Point]) -> Result<u32, String> {
    points
        .iter()
        .skip(1)
        .max_by(|a, b| {
            a.rate
                .nominal()
                .total_cmp(&b.rate.nominal())
                .then_with(|| b.groups.cmp(&a.groups))
        })
        .map(|best| best.groups)
        .ok_or_else(|| "no multi-group response".into())
}

/// Search and confirmation are independent. Both the chosen grid and the
/// one-group reference are remeasured, and only the new samples are billed.
/// No claim is made about an unobserved grid.
pub(super) fn confirmed(
    ctx: &ProbeContext<'_>,
    service: PhysicalService,
    max_groups: u32,
    mut observe: impl FnMut(u32) -> Result<Point, String>,
) -> Result<(Point, Point), String> {
    let points = std::iter::successors(Some(1u32), |n| n.checked_mul(2))
        .take_while(|&n| n <= max_groups)
        .map(&mut observe)
        .collect::<Result<Vec<_>, _>>()?;
    ctx.record("grid_response", (service, &points));
    let groups = select(&points)?;
    let single = observe(1)?;
    let parallel = observe(groups)?;
    ctx.record("grid_confirmation", (service, single, parallel));
    Ok((single, parallel))
}

/// Power-of-two grid search needs no tail past the largest sampled grid.
/// Reserve both the device sink and every host oracle together. Only a
/// capacity refusal may narrow the legal experiment.
/// Admit `sink_count` disjoint device sinks (`>= 1`) together with host oracles,
/// stepping the power-of-two grid down on capacity refusal.
pub(super) fn allocate_grid_sinks(
    ctx: &ProbeContext<'_>,
    threads: u32,
    max_groups: u32,
    windows: u64,
    sink_count: usize,
) -> Result<(Vec<std::sync::Arc<Allocation>>, u32, crate::memory::Charge), String> {
    let stride = u64::from(threads) * 4;
    let bound = u64::from(max_groups.min(ctx.spec.limits().max_grid_dim[0]))
        .min(u64::from(u32::MAX) / stride);
    let initial = 1u64 << bound.checked_ilog2().ok_or("no launchable probe grid")?;
    let (groups, (sinks, charge)) = admit_grid(initial, |groups| {
        let bytes = stride * groups;
        let charge = oracle_charge(ctx.memory, 3 * windows * bytes)?;
        let mut sinks = Vec::with_capacity(sink_count);
        for _ in 0..sink_count {
            let (sink, _) = allocate_probe_buffer(ctx.kind, ctx.memory, &[bytes])?;
            sinks.push(sink);
        }
        Ok((sinks, charge))
    })
    .map_err(|e| e.to_string())?;
    if groups == 1 && max_groups > 1 {
        return Err("insufficient capacity for a two-group probe".into());
    }
    Ok((sinks, groups as u32, charge))
}

pub(super) fn allocate_grid(
    ctx: &ProbeContext<'_>,
    threads: u32,
    max_groups: u32,
    windows: u64,
) -> Result<(std::sync::Arc<Allocation>, u32, crate::memory::Charge), String> {
    let (mut sinks, groups, charge) = allocate_grid_sinks(ctx, threads, max_groups, windows, 1)?;
    Ok((sinks.swap_remove(0), groups, charge))
}

pub(super) struct FmaMeasurements {
    step: SampledRate,
    wave: SampledRate,
}

pub(super) fn measure(
    ctx: &ProbeContext<'_>,
    service: PhysicalService,
) -> Result<SampledRate, String> {
    let measured = ctx
        .gpu_fma
        .get_or_init(|| fma(ctx))
        .as_ref()
        .map_err(Clone::clone)?;
    Ok(match service {
        PhysicalService::GpuFmaStep => measured.step,
        PhysicalService::GpuFmaWave => measured.wave,
        _ => unreachable!(),
    })
}

/// Single-authority contrast arm pair `(short, long)` for GPU issue-rate
/// differential measurements (`GpuGroup`, `GpuFmaStep`, `GpuFmaWave`).
///
/// Requires `long >= 2` and sets `short = long.div_ceil(4)` so the ratio
/// `long / short <= 4` and `short < long` hold for every `long >= 2`, never
/// amplifying fixed dispatch overhead (`~50 µs`) by `4096×–16384×` inside
/// `protocol::projected_first_long`, while preserving exact affine
/// launch-overhead cancellation across `T(n) = a + b·n`.
pub(crate) fn contrast_arms(long: u64) -> Result<(u64, u64), String> {
    if long < 2 {
        return Err(format!("GPU issue contrast requires long >= 2, got {long}"));
    }
    Ok((long.div_ceil(4), long))
}

/// Independent contrasts retain the measured long-arm response when issue
/// latency hides an increment. The planner knows whether launch is included.
fn contrast_windowed(
    ctx: &ProbeContext<'_>,
    service: PhysicalService,
    short: u64,
    long: u64,
    work: u32,
    max_queued: usize,
    measure: impl FnMut(&[u64], u32, &mut [f64]) -> Result<(), String>,
) -> Result<SampledRate, String> {
    let policy = protocol::WatchdogPolicy::gpu_chunk_cap(max_queued)?;
    let trials = protocol::windowed_series_guarded(short, &[long], max_queued, measure)?;
    let trial = protocol::final_trial(&trials, short, &[long], policy)?;
    ctx.record("gpu_issue_contrast", (service, work, trial));
    match trial.differential(f64::from(work), policy)? {
        Some(rate) => Ok(rate),
        None => trial.achieved(f64::from(work), policy),
    }
}

fn group_kernel<B: seismic_codegen::SimtBuilder>(b: &B) -> Result<(), String> {
    b.set_kernel_meta(super::super::probe_meta(1, 1));
    let gid = b.ctaid_x();
    b.st_global_u32(b.load_buf_base(0), b.shl_u32(gid, b.const_u32(2)), gid);
    Ok(())
}

/// Includes one observable sink store per group. This is a group issuance
/// response, not a counter of independent scheduler clock ticks.
fn emit_group(
    spec: &seismic_operand::DeviceSpec,
) -> Result<super::super::CompiledProbeSource, String> {
    emit_probe_for_backend(
        spec,
        "seismic_probe_group",
        DirectLaunchAbi::new(1, 0),
        1,
        |b| group_kernel(b),
        |b| group_kernel(b),
        |b| group_kernel(b),
    )
}

pub(super) fn group_issue(ctx: &ProbeContext<'_>) -> Result<SampledRate, String> {
    let source = emit_group(ctx.spec)?;
    let probe = PreparedGpuProbe::prepare_one(ctx.kind, ctx.programs, &source)
        .map_err(|e| e.to_string())?;
    let formed_before = FormedProgramsSnapshot::capture(ctx.programs);
    let (sinks, groups, _charge) =
        allocate_grid_sinks(ctx, 1, GRID, 1, protocol::WINDOW_ARMS)?;
    let mut output =
        super::super::CheckedOutput::new((0..groups).flat_map(u32::to_le_bytes).collect());

    warmup_gpu(
        ctx.kind,
        &probe,
        &[sinks[0].as_ref()],
        &[],
        [u64::from(groups), 1, 1],
        [1; 3],
    )?;

    let (short_groups, long_groups) = contrast_arms(u64::from(groups))?;
    let rate = contrast_windowed(
        ctx,
        PhysicalService::GpuGroup,
        short_groups,
        long_groups,
        1,
        protocol::WINDOW_ARMS,
        |plan, reps, times| {
            queued_gpu_window(
                &mut output,
                &sinks,
                plan,
                times,
                |output, n, dst| output.poison(dst, n as usize * 4),
                |n, dst| {
                    submit_gpu_batch(
                        ctx.kind,
                        &probe,
                        &[&[dst.as_ref()]],
                        false,
                        &[],
                        [n, 1, 1],
                        [1; 3],
                        reps as usize,
                    )
                    .map_err(|e| e.to_string())
                },
                |output, n, dst| output.verify(dst, n as usize * 4),
            )
        },
    )?;
    formed_before.assert_zero_delta(ctx.programs, "occupancy::group_issue")?;
    Ok(rate)
}

// Shared experiment size only. No cost or launch eligibility derives from it.
const GRID: u32 = 1 << 14;

fn fma(ctx: &ProbeContext<'_>) -> Result<FmaMeasurements, String> {
    let subgroup = &ctx.spec.capabilities().subgroup;
    let width = subgroup.preferred_fixed_width();
    let limits = ctx.spec.limits();
    // Independent threads need no subgroup operations. On variable-width
    // hardware align to the whole width domain without pinning a width.
    let threads = ctx.spec.gpu_fma_width();
    if threads == 0 || threads > limits.max_threads_per_cta || threads > limits.max_local_size[0] {
        return Err("unsupported saturation probe block".into());
    }
    let source = emit_probe_for_backend(
        ctx.spec,
        "seismic_probe_saturation",
        DirectLaunchAbi::new(1, 4),
        threads,
        |b| emit_vec_fma(b, threads, width.unwrap_or(1), 1),
        |b| emit_vec_fma(b, threads, width.unwrap_or(1), 1),
        |b| emit_vec_fma(b, threads, width.unwrap_or(1), 1),
    )?;
    let probe = PreparedGpuProbe::prepare_one(ctx.kind, ctx.programs, &source)
        .map_err(|e| e.to_string())?;
    let formed_before = FormedProgramsSnapshot::capture(ctx.programs);

    // The grid budget bounds the experiment only.
    let (sinks, max_groups, _charge) =
        allocate_grid_sinks(ctx, threads, GRID, 2, protocol::WINDOW_ARMS)?;
    let sink = sinks[0].clone();
    const LONG: u64 = 4096;
    let (short_iters, long_iters) = contrast_arms(LONG)?;
    ctx.record("dependent_fma", (threads, short_iters, long_iters));

    // Precompute the largest FmaOutput once outside any timed interval, then
    // sustain GPU DVFS clocks before sweeping grid sizes.
    let warm_words = [
        LONG,
        u64::from(PROBE_FMA_SEED_A.to_bits()),
        u64::from(PROBE_FMA_SEED_C.to_bits()),
        u64::from(PROBE_FMA_SEED_X0.to_bits()),
    ];
    warmup_gpu(
        ctx.kind,
        &probe,
        &[sink.as_ref()],
        &warm_words,
        [u64::from(max_groups), 1, 1],
        [u64::from(threads), 1, 1],
    )?;

    let observe = |groups| {
        let mut output = FmaOutput::new(u64::from(groups) * u64::from(threads), LONG, 1)?;
        let mut time = || {
            output.sample(
                ctx.kind,
                &probe,
                std::slice::from_ref(&sink),
                u64::from(groups),
                threads,
                LONG,
            )
        };
        // Warm separately, so stale warm-up output cannot validate a skipped dispatch.
        time()?;
        let seconds = [time()?, time()?, time()?];
        Point::observe(groups, threads, LONG, seconds)
    };
    let (_single, parallel) = confirmed(ctx, PhysicalService::GpuFmaWave, max_groups, observe)?;

    // The parallel grid was selected independently above. Count one SIMD
    // chain step per group per loop iteration, regardless of thread width.
    let response = |service, groups: u32| {
        let lanes = u64::from(groups) * u64::from(threads);
        // Hoist FmaOutput::new outside the measurement window.
        let mut short_out = FmaOutput::new(lanes, short_iters, 1)?;
        let mut long_out = FmaOutput::new(lanes, long_iters, 1)?;
        warmup_gpu(
            ctx.kind,
            &probe,
            &[sinks[0].as_ref()],
            &warm_words,
            [u64::from(groups), 1, 1],
            [u64::from(threads), 1, 1],
        )?;
        contrast_windowed(
            ctx,
            service,
            short_iters,
            long_iters,
            groups,
            protocol::WINDOW_ARMS,
            |plan, reps, times| {
            queued_gpu_window(
                &mut (&mut short_out, &mut long_out),
                &sinks,
                plan,
                times,
                |(short_out, long_out), iterations, dst| {
                    let out: &FmaOutput = if iterations == short_iters {
                        short_out
                    } else {
                        long_out
                    };
                    out.poison(std::slice::from_ref(dst))
                },
                |iterations, dst| {
                    FmaOutput::enqueue_reps(
                        ctx.kind,
                        &probe,
                        std::slice::from_ref(dst),
                        u64::from(groups),
                        threads,
                        iterations,
                        reps as usize,
                    )
                },
                |(short_out, long_out), iterations, dst| {
                    let out: &mut FmaOutput = if iterations == short_iters {
                        short_out
                    } else {
                        long_out
                    };
                    out.verify(std::slice::from_ref(dst), iterations)
                },
            )
        })
    };
    let step = response(PhysicalService::GpuFmaStep, 1)?;
    let wave = response(PhysicalService::GpuFmaWave, parallel.groups)?;
    formed_before.assert_zero_delta(ctx.programs, "occupancy::fma")?;
    Ok(FmaMeasurements { step, wave })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(groups: u32, duration: f64) -> Point {
        Point::observe(groups, 32, 64, [duration; 3]).unwrap()
    }

    #[test]
    fn group_issue_forms_on_all_gpu_dialects() {
        use crate::compile_bridge::{
            cuda_device_spec_from_props, metal_device_spec_from_props,
            vulkan_device_spec_from_props,
        };
        for spec in [
            cuda_device_spec_from_props(None, Some((8, 6))),
            metal_device_spec_from_props(None, false),
            vulkan_device_spec_from_props(None),
        ] {
            emit_group(&spec).unwrap();
            let width = spec.gpu_fma_width();
            assert!(width > 0 && width <= spec.limits().max_threads_per_cta);
        }
    }

    #[test]
    fn fma_seed_distinguishes_lanes_and_chain_counts() {
        use super::super::super::fma_reference;
        let hash = fma_reference(0, 512, 8);
        assert_ne!(hash, fma_reference(1, 512, 8));
        assert_ne!(hash, fma_reference(0, 512, 1));
        assert_ne!(hash, fma_reference(0, 128, 8));
    }

    #[test]
    fn effective_concurrency_preserves_variance_without_a_plateau() {
        let points = [point(1, 1.), point(2, 1.), point(4, 1.5), point(8, 2.5)];
        assert_eq!(select(&points).unwrap(), 8);
        assert_eq!(
            select(&[point(1, 1.), point(2, 1.), point(4, 2.)]).unwrap(),
            2
        );
        assert_eq!(select(&[point(1, 1.), point(2, 2.)]).unwrap(), 2);
        let spike = Point::observe(8, 32, 64, [0.1, 8., 9.]).unwrap();
        assert_eq!(select(&[points[0], points[1], spike]).unwrap(), 2);
        for bad in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(Point::observe(1, 32, 64, [1., bad, 1.]).is_err());
        }
    }

    #[test]
    fn contrast_arms_covers_small_and_full_grids_and_rejects_degenerate() {
        assert!(contrast_arms(0).is_err());
        assert!(contrast_arms(1).is_err());
        assert_eq!(contrast_arms(2).unwrap(), (1, 2));
        assert_eq!(contrast_arms(4).unwrap(), (1, 4));
        assert_eq!(contrast_arms(7).unwrap(), (2, 7));
        assert_eq!(contrast_arms(8).unwrap(), (2, 8));
        assert_eq!(contrast_arms(4096).unwrap(), (1024, 4096));
        assert_eq!(contrast_arms(u64::from(GRID)).unwrap(), (4096, 16384));
    }

    #[test]
    fn contrast_arms_avoids_fixed_overhead_projection_inflation() {
        let fixed_us = 50e-6_f64;
        let slope_s = 2.0e-7_f64;
        let policy = protocol::WatchdogPolicy::gpu_full_window();
        for long in [2u64, 4, 8, 4096, u64::from(GRID)] {
            let (short, long) = contrast_arms(long).unwrap();
            let trials = protocol::windowed_series_guarded(
                short,
                &[long],
                protocol::WINDOW_ARMS,
                |plan, reps, times| {
                    for (&n, slot) in plan.iter().zip(times.iter_mut()) {
                        *slot = f64::from(reps) * (fixed_us + (n as f64) * slope_s);
                    }
                    Ok(())
                },
            )
            .expect("50us fixed + linear slope must pass guarded watchdog with contrast_arms");
            let trial = protocol::final_trial(&trials, short, &[long], policy).unwrap();
            let rate = trial
                .differential(1.0, policy)
                .unwrap()
                .expect("affine positive slope must resolve differential rate");
            let expected = 1.0 / (slope_s * 1e9);
            let rel_err = (rate.nominal() - expected).abs() / expected;
            assert!(
                rel_err < 1e-9,
                "long={long} short={short}: expected slope {expected}, got {} (rel_err={rel_err})",
                rate.nominal()
            );
        }
    }
}
