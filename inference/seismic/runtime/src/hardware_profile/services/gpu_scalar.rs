mod kernel;

use std::collections::HashMap;

use super::super::{
    ArmRepsUnresolvedReason, CheckedOutput, FormedProgramsSnapshot, PreparedGpuProbe,
    ResolvedArmReps, admit_grid, allocate_probe_buffer, backend_timer_unit_seconds,
    certified_paired_rate, gpu_contrast_floor, oracle_charge, protocol, queued_gpu_window,
    resolve_gpu_arm_reps, submit_gpu_batch, warmup_gpu,
};
use super::{ProbeContext, issue, scalar};
use seismic_operand::{GpuScalarOp, SampledRate};

/// Batch-prepared GPU scalar probes for `DeviceSpec::gpu_scalar_ops()`,
/// owned by `ProbeContext` so their strong `Formed<...>` handles stay live
/// across every `gpu_scalar::measure` warmup and timed measurement arm.
pub(super) struct PreparedScalarProbes {
    block: u32,
    probes: HashMap<GpuScalarOp, PreparedGpuProbe>,
}

fn prepare_all(ctx: &ProbeContext<'_>) -> Result<PreparedScalarProbes, String> {
    let (block, _) = issue::geometry(ctx)?;
    let ops = ctx.spec.gpu_scalar_ops();
    let sources = ops
        .iter()
        .map(|&op| kernel::emit(ctx.spec, op, block))
        .collect::<Result<Vec<_>, _>>()?;
    let prepared = PreparedGpuProbe::prepare_batch(ctx.kind, ctx.programs, &sources)
        .map_err(|e| e.to_string())?;
    let mut probes = HashMap::with_capacity(ops.len());
    for (op, probe) in ops.into_iter().zip(prepared) {
        let prev = probes.insert(op, probe);
        assert!(
            prev.is_none(),
            "duplicate GpuScalarOp {op:?} in DeviceSpec::gpu_scalar_ops()"
        );
    }
    Ok(PreparedScalarProbes { block, probes })
}

pub(super) fn measure(ctx: &ProbeContext<'_>, op: GpuScalarOp) -> Result<SampledRate, String> {
    // Use the issue trial geometry and protocol. Every turn reads and
    // writes a fresh element so none of the operations can be hoisted.
    let (block, groups) = issue::geometry(ctx)?;
    let prepared_set = ctx
        .gpu_scalar_probes
        .get_or_init(|| prepare_all(ctx))
        .as_ref()
        .map_err(Clone::clone)?;
    if prepared_set.block != block {
        return Err(format!(
            "prepared gpu_scalar block {} disagrees with issue geometry block {block}",
            prepared_set.block
        ));
    }
    let probe = prepared_set.probes.get(&op).ok_or_else(|| {
        format!("gpu_scalar op {op:?} missing from DeviceSpec::gpu_scalar_ops()")
    })?;
    let formed_before = FormedProgramsSnapshot::capture(ctx.programs);
    let in_width = kernel::in_width_bytes(op);
    let out_width = kernel::out_width_bytes(op);
    let longs = [2, 4];
    let (groups, (threads, src, dst, _charge)) = admit_grid(groups, |groups| {
        let threads = groups * u64::from(block);
        let n = threads * longs[1];
        let charge = oracle_charge(ctx.memory, n * (in_width + 3 * out_width))?;
        let src = allocate_probe_buffer(ctx.kind, ctx.memory, &[n * in_width])?.0;
        let dst = allocate_probe_buffer(ctx.kind, ctx.memory, &[n * out_width])?.0;
        Ok((threads, src, dst, charge))
    })
    .map_err(|e| e.to_string())?;
    let n = (threads * longs[1]) as usize;
    let mut input = Vec::with_capacity(n * in_width as usize);
    let mut expected = Vec::with_capacity(n * out_width as usize);
    for i in 0..n.min(kernel::PERIOD as usize) {
        let (x, y) = kernel::words(op, i as u32);
        input.extend_from_slice(&x.to_le_bytes()[..in_width as usize]);
        expected.extend_from_slice(&y.to_le_bytes()[..out_width as usize]);
    }
    for (bytes, size) in [
        (&mut input, n * in_width as usize),
        (&mut expected, n * out_width as usize),
    ] {
        while bytes.len() < size {
            bytes.extend_from_within(..bytes.len().min(size - bytes.len()));
        }
    }

    // For native approx ops (RsqrtF32, DivF32, Exp2F32), run an independent
    // off-center verification pass outside timing against exact f64 references
    // using contract-derived dialect bounds (preserving tight exact-center bounds).
    let mut off_center_ulp = None;
    if kernel::is_native_approx(op) {
        let samples = scalar::native_off_center_samples(kernel::to_cpu_scalar_op(op));
        let lanes = samples.len().min(threads as usize);
        let mut off_in = vec![0u8; threads as usize * 4];
        let mut refs = Vec::with_capacity(lanes);
        for (i, &(x, exact_y)) in samples.iter().take(lanes).enumerate() {
            off_in[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
            refs.push(exact_y);
        }
        // Fill remaining lanes with lane 0 so no thread observes invalid input.
        let fill_x = samples[0].0.to_le_bytes();
        for i in lanes..threads as usize {
            off_in[i * 4..i * 4 + 4].copy_from_slice(&fill_x);
        }
        src.storage().write(0, &off_in).map_err(|e| e.to_string())?;
        let poison = vec![0xffu8; threads as usize * 4];
        dst.storage().write(0, &poison).map_err(|e| e.to_string())?;
        let words = kernel::param_words(op, 1, threads * 4);
        let sub = submit_gpu_batch(
            ctx.kind,
            probe,
            &[&[&*src, &*dst]],
            false,
            &words,
            [groups, 1, 1],
            [u64::from(block), 1, 1],
            1,
        )
        .map_err(|e| e.to_string())?;
        sub().map_err(|e| e.to_string())?;
        let mut received = vec![0u8; lanes * 4];
        dst.storage()
            .read(0, &mut received)
            .map_err(|e| e.to_string())?;
        off_center_ulp = Some(kernel::verify_native_off_center(
            ctx.spec, op, &refs, &received,
        )?);
    }

    src.storage().write(0, &input).map_err(|e| e.to_string())?;
    let mut oracle = CheckedOutput::new(expected);

    // Pre-allocate up to WINDOW_ARMS disjoint destination sinks for zero-gap
    // queued arm submission, stepping down gracefully on capacity refusal.
    let dst_bytes = threads * longs[1] * out_width;
    let mut sinks = vec![dst];
    while sinks.len() < protocol::WINDOW_ARMS {
        match allocate_probe_buffer(ctx.kind, ctx.memory, &[dst_bytes]) {
            Ok((buf, _)) => sinks.push(buf),
            Err(e) if e.capacity_refusal().is_some() => break,
            Err(e) => return Err(e.to_string()),
        }
    }

    // Sustained DVFS warmup using the first sink before poisoning and timing.
    // Use `longs[1]` turns (already backed by `src` and `sinks[0]`) for higher
    // GPU work per warmup dispatch.
    let warm_words = kernel::param_words(op, longs[1], threads * 4);
    warmup_gpu(
        ctx.kind,
        probe,
        &[&*src, &*sinks[0]],
        &warm_words,
        [groups, 1, 1],
        [u64::from(block), 1, 1],
    )?;

    let max_queued = sinks.len().min(protocol::WINDOW_ARMS);
    let policy = protocol::WatchdogPolicy::gpu_chunk_cap(max_queued)?;
    // Derive base batch repetitions from backend timer unit, replicate spread,
    // and host-sync duty cycle under the exact WatchdogPolicy preflight cap.
    let short_words = kernel::param_words(op, 1, threads * 4);
    let long0_words = kernel::param_words(op, longs[0], threads * 4);
    let arm_reps = resolve_gpu_arm_reps(
        ctx.kind,
        probe,
        &[&*src, &*sinks[0]],
        1,
        longs[0],
        &short_words,
        &long0_words,
        [groups, 1, 1],
        [u64::from(block), 1, 1],
        max_queued,
    )?;
    if let ResolvedArmReps::Unresolved {
        base_reps,
        observed_max_arm_s,
        achieved_delta_s,
        replicate_err_s,
        required_delta_s,
        reason,
    } = arm_reps
    {
        if observed_max_arm_s == 0.0 || reason == ArmRepsUnresolvedReason::ZeroDurationTie {
            return Err(format!("gpu_scalar {op:?} unresolved timer: {reason:?}"));
        }
        tracing::warn!(
            ?op,
            base_reps,
            achieved_delta_us = achieved_delta_s * 1e6,
            replicate_err_us = replicate_err_s * 1e6,
            required_delta_us = required_delta_s * 1e6,
            ?reason,
            "gpu_scalar base arm contrast unresolved at long0; deferring to protocol span escalation and final-trial certification"
        );
    }
    let base_reps = arm_reps.base_reps();
    let timer_unit_s = backend_timer_unit_seconds(ctx.kind)?;
    let floor = gpu_contrast_floor(timer_unit_s);

    let mut witnesses = Vec::new();
    let trials = protocol::windowed_series_certified(
        1,
        &longs,
        max_queued,
        floor,
        |plan, reps, times| {
        queued_gpu_window(
            &mut (&mut oracle, &mut witnesses),
            &sinks,
            plan,
            times,
            |(oracle, _), count, sink| {
                let len = (threads * count * out_width) as usize;
                oracle.poison(sink, len)
            },
            |count, sink| {
                let words = kernel::param_words(op, count, threads * 4);
                let total_reps = arm_reps.checked_total_reps(reps, policy)?;
                submit_gpu_batch(
                    ctx.kind,
                    probe,
                    &[&[&*src, &**sink]],
                    false,
                    &words,
                    [groups, 1, 1],
                    [u64::from(block), 1, 1],
                    total_reps,
                )
                .map_err(|e| e.to_string())
            },
            |(oracle, witnesses), count, sink| {
                let len = (threads * count * out_width) as usize;
                if kernel::is_native_approx(op) {
                    let ulp = oracle.verify_with(sink, len, |expected, received| {
                        kernel::verify_native(ctx.spec, op, expected, received)
                    })?;
                    witnesses.push((count, ulp));
                    Ok(())
                } else {
                    oracle
                        .verify(sink, len)
                        .map_err(|e| format!("{op:?} at {count} turns: {e}"))
                }
            },
        )
    })?;
    formed_before.assert_zero_delta(ctx.programs, &format!("gpu_scalar::{op:?}"))?;
    ctx.record(
        "gpu_scalar",
        (
            op,
            groups,
            block,
            base_reps,
            arm_reps,
            off_center_ulp,
            witnesses,
            &trials,
        ),
    );
    let final_trial = protocol::final_trial_certified(&trials, 1, &longs, policy, floor)?;
    certified_paired_rate(
        final_trial,
        (threads * u64::from(base_reps)) as f64,
        policy,
        timer_unit_s,
    )
}
