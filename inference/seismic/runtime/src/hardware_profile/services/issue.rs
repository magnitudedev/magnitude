//! Observed useful issue rates. The copy counts requested load plus store
//! bytes, without claiming which cache or bus served them. Each packed dot
//! contributes four multiplies and four adds of the requested signedness.
use super::super::{
    ArmRepsUnresolvedReason, CheckedOutput, CompiledProbeSource, FormedProgramsSnapshot,
    PreparedGpuProbe, ResolvedArmReps, allocate_probe_buffer, backend_timer_unit_seconds,
    certified_paired_rate, emit_probe_for_backend, fill_non_cancelling_stream_words,
    gpu_contrast_floor, probe_meta, protocol, queued_gpu_window, resolve_gpu_arm_reps,
    submit_gpu_batch, warmup_gpu,
};
use super::ProbeContext;
use seismic_codegen::{DirectLaunchAbi, SimtBuilder, Window16B};
use seismic_operand::{PhysicalService, SampledRate, recipe::PackedDotSignMode as Sign};

// The same 16-byte packet supplies the copy and the four independent chains.
// A dot consumes its predecessor as packed input, so repeated steps cannot
// become a multiply by the iteration count. All dot results fit in 32 bits.
const PACKET: u32 = 16;
const B: u32 = 0xec43_81f1;
const ADDEND: i32 = 0x1234;

fn kernel<G: SimtBuilder>(
    g: &G,
    block: u32,
    sign: Option<Sign>,
    dot: impl Fn(&G, Sign, G::U32, G::U32) -> Result<G::U32, String>,
) -> Result<(), String> {
    // Independent threads, with no subgroup instruction or pin.
    g.set_kernel_meta(probe_meta(block, 1));
    let src = g.load_buf_base(0);
    let dst = g.load_buf_base(1);
    let count = g.load_param_u32(0);
    let tid = g.add_u32(g.mul_u32(g.ctaid_x(), g.const_u32(block)), g.tid_x());
    let packet = |g: &G, offset| {
        let window = Window16B::from_proven_alignment(src, offset, PACKET, PACKET)
            .map_err(|e| format!("issue probe: {e}"))?;
        Ok::<_, String>(g.ld_global_v4_u32(window, false))
    };
    let store = |g: &G, offset, words: [G::U32; 4]| {
        for (index, word) in words.into_iter().enumerate() {
            g.st_global_u32(dst, g.add_u32(offset, g.const_u32(index as u32 * 4)), word);
        }
    };
    let start = g.mul_u32(tid, g.const_u32(PACKET));
    if let Some(sign) = sign {
        let rhs = g.load_param_u32(1);
        let acc = packet(g, start)?.map(|v| g.alloc_u32(v));
        g.for_loop_u32(g.const_u32(0), count, g.const_u32(1), Some(4), |g, _| {
            for &word in &acc {
                g.assign_u32(word, dot(g, sign, word, rhs)?);
            }
            Ok(())
        })?;
        store(g, start, acc);
    } else {
        let stride = g.load_param_u32(1);
        g.for_loop_u32(g.const_u32(0), count, g.const_u32(1), Some(4), |g, step| {
            let offset = g.add_u32(start, g.mul_u32(step, stride));
            store(g, offset, packet(g, offset)?);
            Ok(())
        })?;
    }
    Ok(())
}

fn emit(
    spec: &seismic_operand::DeviceSpec,
    block: u32,
    sign: Option<Sign>,
) -> Result<CompiledProbeSource, String> {
    let symbol = match sign {
        None => "seismic_probe_copy",
        Some(Sign::SignedSigned) => "seismic_probe_sdot",
        Some(Sign::UnsignedUnsigned) => "seismic_probe_udot",
        Some(Sign::MixedSignedness) => "seismic_probe_sudot",
    };
    // PTX and SPIR-V expose the same signedness-specific operations.
    macro_rules! integer_kernel {
        ($g:expr) => {
            kernel($g, block, sign, |g, mode, a, b| match mode {
                Sign::SignedSigned => {
                    Ok(g.bitcast_s32_to_u32(g.dp4a_s32(a, b, g.const_s32(ADDEND))?))
                }
                Sign::MixedSignedness => {
                    Ok(g.bitcast_s32_to_u32(g.sudot_4x8_packed(a, b, g.const_s32(ADDEND))?))
                }
                Sign::UnsignedUnsigned => g.udot_4x8_packed(a, b, g.const_u32(ADDEND as u32)),
            })
        };
    }
    emit_probe_for_backend(
        spec,
        symbol,
        DirectLaunchAbi::new(2, 2),
        block,
        |g| {
            kernel(g, block, sign, |_, _, _, _| {
                Err("Metal has no packed integer dot emitter".into())
            })
        },
        |g| integer_kernel!(g),
        |g| integer_kernel!(g),
    )
}

fn reference(word: u32, sign: Sign) -> u32 {
    let extend = |byte: u8, signed| {
        if signed {
            i32::from(byte as i8)
        } else {
            i32::from(byte)
        }
    };
    word.to_le_bytes()
        .into_iter()
        .zip(B.to_le_bytes())
        .fold(ADDEND, |acc, (a, b)| {
            acc + extend(a, sign != Sign::UnsignedUnsigned) * extend(b, sign == Sign::SignedSigned)
        }) as u32
}

// The first dot maps every u32 into a small closed interval: the
// addend plus four byte products. Compose that scalar reference by
// squaring over the interval. This checks every lane without running
// billions of serial host dots. The measured lengths are 1 + powers of two.
fn dot_expected(input: &[u32], sign: Sign, count: u64) -> Vec<u8> {
    const RADIUS: i32 = 4 * 255 * 255;
    const LOW: i32 = ADDEND - RADIUS;
    let steps = count - 1;
    assert!(steps.is_power_of_two());
    let index = |v: u32| (v as i32 - LOW) as usize;
    let mut jump = (LOW..=ADDEND + RADIUS)
        .map(|v| reference(v as u32, sign))
        .collect::<Vec<_>>();
    for _ in 0..steps.ilog2() {
        jump = jump.iter().map(|&v| jump[index(v)]).collect();
    }
    input
        .iter()
        .flat_map(|&v| jump[index(reference(v, sign))].to_le_bytes())
        .collect()
}

pub(super) fn issue_rate(
    trials: &[protocol::Paired],
    short: u64,
    longs: &[u64],
    work: f64,
    max_queued: usize,
    timer_unit_s: f64,
) -> Result<SampledRate, String> {
    let policy = protocol::WatchdogPolicy::gpu_chunk_cap(max_queued)?;
    let floor = gpu_contrast_floor(timer_unit_s);
    let trial = protocol::final_trial_certified(trials, short, longs, policy, floor)?;
    certified_paired_rate(trial, work, policy, timer_unit_s)
}

pub(super) fn geometry(ctx: &ProbeContext<'_>) -> Result<(u32, u64), String> {
    // Fixed trial budget across backends, independent of reported SMs or
    // resident waves. At most 16 MiB per copy buffer, 4 MiB per dot buffer.
    let limits = ctx.spec.limits();
    let block = limits
        .max_threads_per_cta
        .min(limits.max_local_size[0])
        .min(256);
    let groups = u64::from(limits.max_grid_dim[0].min(1024));
    if block == 0 || groups == 0 {
        return Err("no legal issue probe geometry".into());
    }
    Ok((block, groups))
}

pub(super) fn measure(
    ctx: &ProbeContext<'_>,
    service: PhysicalService,
) -> Result<SampledRate, String> {
    let sign = match service {
        PhysicalService::LoadStore => None,
        PhysicalService::PackedIntDot(index, sign) => {
            // Single shared PackedDotSpec eligibility witness via `DeviceSpec::legal_packed_dots`.
            let legal = ctx
                .spec
                .legal_packed_dots()
                .into_iter()
                .find(|d| d.capability_index() == index && d.sign() == sign)
                .ok_or_else(|| format!("unsupported packed dot {index} for {sign:?}"))?;
            Some(legal.sign())
        }
        _ => unreachable!("GPU issue probe called for {service:?}"),
    };
    let (block, groups) = geometry(ctx)?;
    // The copy touches disjoint packets each turn. The four dot chains
    // reuse one packet as input for both loop lengths.
    let (short, longs, turns, per_thread) = if sign.is_some() {
        (65u64, [257u64, 1025], 1u64, 4 * 8)
    } else {
        (1, [2, 4], 4, 2 * u64::from(PACKET))
    };
    let source = emit(ctx.spec, block, sign)?;
    let probe = PreparedGpuProbe::prepare_one(ctx.kind, ctx.programs, &source)
        .map_err(|e| e.to_string())?;
    let formed_before = FormedProgramsSnapshot::capture(ctx.programs);
    let (groups, (threads, stride, bytes, src, dst, _charge)) =
        super::super::admit_grid(groups, |groups| {
            let threads = groups * u64::from(block);
            let stride = threads * u64::from(PACKET);
            let bytes = stride * turns;
            // Copy owns one seed and one validation triple. Each of three
            // dot windows needs its own triple plus two shared seed arrays.
            let host = if sign.is_some() {
                11 * bytes + 2 * 4 * (2 * 4 * 255 * 255 + 1)
            } else {
                4 * bytes
            };
            let charge = super::super::oracle_charge(ctx.memory, host)?;
            let src = allocate_probe_buffer(ctx.kind, ctx.memory, &[bytes])?.0;
            let dst = allocate_probe_buffer(ctx.kind, ctx.memory, &[bytes])?.0;
            Ok((threads, stride, bytes, src, dst, charge))
        })
        .map_err(|err| err.to_string())?;
    let seed = 0xA5A5_5A5B;
    let mut input = vec![0u32; bytes as usize / 4];
    fill_non_cancelling_stream_words(&mut input, seed);
    let source = input
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    src.storage().write(0, &source).map_err(|e| e.to_string())?;
    let operand = if sign.is_some() { u64::from(B) } else { stride };

    // Pre-allocate up to WINDOW_ARMS disjoint destination sinks for zero-gap
    // queued submission, stepping down gracefully on capacity refusal.
    let mut sinks = vec![dst];
    while sinks.len() < protocol::WINDOW_ARMS {
        match allocate_probe_buffer(ctx.kind, ctx.memory, &[bytes]) {
            Ok((buf, _)) => sinks.push(buf),
            Err(e) if e.capacity_refusal().is_some() => break,
            Err(e) => return Err(e.to_string()),
        }
    }

    let max_queued = sinks.len().min(protocol::WINDOW_ARMS);
    let policy = protocol::WatchdogPolicy::gpu_chunk_cap(max_queued)?;
    let timer_unit_s = backend_timer_unit_seconds(ctx.kind)?;
    let floor = gpu_contrast_floor(timer_unit_s);
    let resolve_reps = |probe: &PreparedGpuProbe| -> Result<ResolvedArmReps, String> {
        let arm_reps = resolve_gpu_arm_reps(
            ctx.kind,
            probe,
            &[&*src, &*sinks[0]],
            short,
            longs[0],
            &[short, operand],
            &[longs[0], operand],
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
                return Err(format!("issue {service:?} unresolved timer: {reason:?}"));
            }
            tracing::warn!(
                ?service,
                base_reps,
                achieved_delta_us = achieved_delta_s * 1e6,
                replicate_err_us = replicate_err_s * 1e6,
                required_delta_us = required_delta_s * 1e6,
                ?reason,
                "issue base arm contrast unresolved at long0; deferring to protocol span escalation and final-trial certification"
            );
        }
        Ok(arm_reps)
    };
    let (arm_reps, trials) = match sign {
        Some(mode) => {
            // Construct references before warming. Table composition between
            // timed arms would idle the device unevenly across the pair.
            let mut dots = [short, longs[0], longs[1]]
                .map(|n| (n, CheckedOutput::new(dot_expected(&input, mode, n))));
            warmup_gpu(
                ctx.kind,
                &probe,
                &[&*src, &*sinks[0]],
                &[short, operand],
                [groups, 1, 1],
                [u64::from(block), 1, 1],
            )?;
            let arm_reps = resolve_reps(&probe)?;
            let trials = protocol::windowed_series_certified(
                short,
                &longs,
                max_queued,
                floor,
                |plan, reps, times| {
                queued_gpu_window(
                    &mut dots,
                    &sinks,
                    plan,
                    times,
                    |dots, count, dst| {
                        let (_, oracle) = dots
                            .iter()
                            .find(|(n, _)| *n == count)
                            .expect("paired protocol uses only declared lengths");
                        oracle.poison(dst, stride as usize)
                    },
                    |count, dst| {
                        let total_reps = arm_reps.checked_total_reps(reps, policy)?;
                        submit_gpu_batch(
                            ctx.kind,
                            &probe,
                            &[&[&*src, dst.as_ref()]],
                            false,
                            &[count, operand],
                            [groups, 1, 1],
                            [u64::from(block), 1, 1],
                            total_reps,
                        )
                        .map_err(|e| e.to_string())
                    },
                    |dots, count, dst| {
                        let (_, oracle) = dots
                            .iter_mut()
                            .find(|(n, _)| *n == count)
                            .expect("paired protocol uses only declared lengths");
                        oracle
                            .verify(dst, stride as usize)
                            .map_err(|e| format!("{service:?} at {count} turns: {e}"))
                    },
                )
            })?;
            (arm_reps, trials)
        }
        None => {
            let mut copy = CheckedOutput::new(source);
            warmup_gpu(
                ctx.kind,
                &probe,
                &[&*src, &*sinks[0]],
                &[short, operand],
                [groups, 1, 1],
                [u64::from(block), 1, 1],
            )?;
            let arm_reps = resolve_reps(&probe)?;
            let trials = protocol::windowed_series_certified(
                short,
                &longs,
                max_queued,
                floor,
                |plan, reps, times| {
                queued_gpu_window(
                    &mut copy,
                    &sinks,
                    plan,
                    times,
                    |copy, count, dst| copy.poison(dst, (count * stride) as usize),
                    |count, dst| {
                        let total_reps = arm_reps.checked_total_reps(reps, policy)?;
                        submit_gpu_batch(
                            ctx.kind,
                            &probe,
                            &[&[&*src, dst.as_ref()]],
                            false,
                            &[count, operand],
                            [groups, 1, 1],
                            [u64::from(block), 1, 1],
                            total_reps,
                        )
                        .map_err(|e| e.to_string())
                    },
                    |copy, count, dst| {
                        copy.verify(dst, (count * stride) as usize)
                            .map_err(|e| format!("{service:?} at {count} turns: {e}"))
                    },
                )
            })?;
            (arm_reps, trials)
        }
    };
    let base_reps = arm_reps.base_reps();
    formed_before.assert_zero_delta(ctx.programs, &format!("issue::{service:?}"))?;
    ctx.record(
        "issue",
        (
            service, groups, block, stride, seed, operand, per_thread, base_reps, arm_reps, &trials,
        ),
    );
    issue_rate(
        &trials,
        short,
        &longs,
        (threads * per_thread * u64::from(base_reps)) as f64,
        max_queued,
        timer_unit_s,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composed_dot_oracle_matches_every_serial_output() {
        let mut input = vec![0; 513];
        fill_non_cancelling_stream_words(&mut input, 0xA5A5_5A5B);
        input[0] = 0;
        input[1] = u32::MAX;
        for sign in [
            Sign::SignedSigned,
            Sign::UnsignedUnsigned,
            Sign::MixedSignedness,
        ] {
            for count in [65, 257, 1025] {
                let expected = dot_expected(&input, sign, count);
                for (actual, &word) in expected.chunks_exact(4).zip(&input) {
                    let direct = (0..count).fold(word, |v, _| reference(v, sign));
                    assert_eq!(actual, direct.to_le_bytes());
                }
            }
        }
    }

    #[test]
    fn issue_uses_the_complete_window_when_the_increment_is_unresolved() {
        let widths = [2, 4];
        let unit = 1.0e-6;
        let floor = gpu_contrast_floor(unit);
        let flat = protocol::windowed_series_certified(
            1,
            &widths,
            protocol::WINDOW_ARMS,
            floor,
            |plan, scale, out| {
                for slot in out.iter_mut().take(plan.len()) {
                    *slot = 2e-6 * f64::from(scale);
                }
                Ok(())
            },
        )
        .unwrap();
        let rate = issue_rate(&flat, 1, &widths, 32., protocol::WINDOW_ARMS, unit).unwrap();
        assert!(rate.includes_dispatch());
        assert!((rate.nominal() - 128. / 2000.).abs() < 1e-12);
        let linear = protocol::windowed_series_certified(
            1,
            &widths,
            protocol::WINDOW_ARMS,
            floor,
            |plan, scale, out| {
                for (&count, slot) in plan.iter().zip(out) {
                    *slot = (200. + count as f64 * 120.) * 1e-6 * f64::from(scale);
                }
                Ok(())
            },
        )
        .unwrap();
        let rate = issue_rate(&linear, 1, &widths, 32., protocol::WINDOW_ARMS, unit).unwrap();
        assert!(!rate.includes_dispatch());
        assert!((rate.nominal() - 32. / 120_000.).abs() < 1e-12);
    }

    #[test]
    fn issue_probe_preserves_sign_modes_and_packet_footprint() {
        let cuda = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let copy = emit(&cuda, 128, None).unwrap();
        assert!(
            copy.source
                .text
                .lines()
                .any(|line| line.contains("ld.global") && line.contains(".v4.u32"))
        );
        assert!(!copy.source.text.contains("dp4a."));
        for (mode, instruction, expected) in [
            (Sign::SignedSigned, "dp4a.s32.s32", -(-15 - 127 + 67 - 20)),
            (
                Sign::MixedSignedness,
                "dp4a.s32.u32",
                -(241 + 129 + 67 + 236),
            ),
            (
                Sign::UnsignedUnsigned,
                "dp4a.u32.u32",
                255 * (241 + 129 + 67 + 236),
            ),
        ] {
            let source = emit(&cuda, 128, Some(mode)).unwrap().source.text;
            assert!(source.contains(instruction), "{source}");
            assert_eq!(reference(u32::MAX, mode), (ADDEND + expected) as u32);
        }
        let metal = crate::compile_bridge::metal_device_spec_from_props(None, false);
        assert!(emit(&metal, 128, None).is_ok());
        assert!(emit(&metal, 128, Some(Sign::SignedSigned)).is_err());
    }
}
