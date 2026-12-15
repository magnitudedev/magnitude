//! Uniform partner exchange. Every round has two synchronization events:
//! publish the writes, then finish all reads before reusing the same words.
//! Latency includes the dependent shared store/load, measured with one block.
//! For throughput, independent planes share each pair of barriers.
use super::super::{
    CheckedOutput, FormedProgramsSnapshot, PreparedGpuProbe, allocate_probe_buffer,
    emit_probe_for_backend, probe_meta, protocol, queued_gpu_window, submit_gpu_batch, warmup_gpu,
};
use super::{
    ProbeContext,
    occupancy::{Point, allocate_grid_sinks, confirmed},
};
use seismic_codegen::{DirectLaunchAbi, SimtBuilder};
use seismic_operand::{LaunchResourceRequest, PhysicalService, SampledRate, SubgroupContract};

struct Exchange {
    threads: u32,
    subgroup: bool,
    planes: u32,
}

const SEED: u32 = 0xa781_d08f;
const HASH: u32 = 16777619;

impl Exchange {
    fn bytes(&self) -> u32 {
        self.planes * self.threads * 4
    }

    fn request(
        &self,
        caps: &SubgroupContract,
        groups: u32,
    ) -> Result<LaunchResourceRequest, String> {
        // Full participation is semantic. The pipeline pin is needed only
        // when the hardware does not already guarantee that width.
        let pinned_subgroup_size = caps
            .launch_pin(self.subgroup.then_some(self.threads))
            .map_err(|e| format!("unsupported exchange width: {e:?}"))?;
        Ok(LaunchResourceRequest {
            local_size: [self.threads, 1, 1],
            grid_dim: [groups, 1, 1],
            static_smem_bytes_per_cta: self.bytes(),
            pinned_subgroup_size,
            require_full_subgroups: self.subgroup,
            ..Default::default()
        })
    }

    fn emit<B: SimtBuilder>(&self, b: &B) -> Result<(), String> {
        let mut meta = probe_meta(self.threads, if self.subgroup { self.threads } else { 1 });
        meta.max_smem_bytes = self.bytes();
        b.set_kernel_meta(meta);
        let dst = b.load_buf_base(0);
        let rounds = b.load_param_u32(0);
        let seed = b.load_param_u32(1);
        let tid = b.tid_x();
        let gid = b.add_u32(b.mul_u32(b.ctaid_x(), b.const_u32(self.threads)), tid);
        let base = b.shared_alloc("exchange", 4, self.bytes());
        let mate = b.xor_u32(tid, b.const_u32(self.threads / 2));
        let planes = (0..self.planes)
            .map(|i| {
                let addr = |lane| {
                    b.add_u32(
                        b.add_u32(base, b.const_u32(4 * i * self.threads)),
                        b.mul_u32(lane, b.const_u32(4)),
                    )
                };
                let salt = b.const_u32(2 * i + 1);
                let init = b.add_u32(seed, b.mul_u32(gid, salt));
                (addr(tid), addr(mate), salt, b.alloc_u32(init))
            })
            .collect::<Vec<_>>();
        let sync = |g: &B| {
            if self.subgroup {
                g.subgroup_barrier_shared()
            } else {
                g.barrier_shared()
            }
        };
        b.for_loop_u32(b.const_u32(0), rounds, b.const_u32(1), None, |g, _| {
            for &(own, _, _, word) in &planes {
                g.st_shared_u32(own, word);
            }
            sync(g);
            for &(_, peer, salt, word) in &planes {
                g.assign_u32(word, g.add_u32(g.ld_shared_u32(peer), salt));
            }
            sync(g);
            Ok(())
        })?;
        let hash = planes.iter().fold(seed, |h, &(_, _, _, word)| {
            b.xor_u32(b.mul_u32(h, b.const_u32(HASH)), word)
        });
        b.st_global_u32(dst, b.mul_u32(gid, b.const_u32(4)), hash);
        Ok(())
    }

    fn expected(&self, gid: u32, rounds: u32) -> u32 {
        let src = if rounds % 2 == 0 {
            gid
        } else {
            gid ^ (self.threads / 2)
        };
        (0..self.planes).fold(SEED, |h, i| {
            h.wrapping_mul(HASH)
                ^ SEED.wrapping_add(src.wrapping_add(rounds).wrapping_mul(2 * i + 1))
        })
    }
}

// Each round has two synchronization events. All round counts are odd
// so even the shortest arm must observe a different lane's shared data.
const SHORT_EVENTS: u64 = 2 * 511;
const LONG_EVENTS: [u64; 4] = [2 * 2049, 2 * 8193, 2 * 32769, 2 * 65537];

// Barrier-free, bank-conflict-free SMEM bandwidth probe constants.
const BW_UNROLL: u32 = 4;
const BW_SEARCH_ROUNDS: u32 = 256;
const BW_SHORT_ROUNDS: u64 = 64;
const BW_LONG_ROUNDS: [u64; 3] = [256, 1024, 4096];

/// Barrier-free, bank-conflict-free, high-ILP shared-memory bandwidth kernel.
///
/// Each thread owns `planes` disjoint `u32` slots strided by `threads`, so
/// adjacent threads in a subgroup hit distinct 4-byte shared-memory banks with
/// zero conflicts. A runtime uniform `lane_xor` parameter (invoked with `0`)
/// prevents register promotion and store-to-load forwarding across the rotated
/// load/store stream without requiring any barriers inside the timed loop; the
/// single entry and exit barriers cancel in the differential window.
struct SharedBandwidth {
    threads: u32,
    planes: u32,
}

impl SharedBandwidth {
    fn select(limits: &seismic_operand::HardExecutionLimits) -> Result<Self, String> {
        let max_threads = limits.max_local_size[0].min(limits.max_threads_per_cta);
        let target = max_threads.min(256);
        let threads = 1u32 << target.checked_ilog2().ok_or("invalid shared bandwidth CTA width")?;
        if threads < 2 {
            return Err(format!("invalid shared bandwidth CTA width {threads}"));
        }
        let max_smem = limits
            .max_static_smem_bytes_per_cta
            .min(limits.max_smem_bytes_per_cta);
        let max_planes = max_smem / (threads * 4);
        let planes = 8u32.min(max_planes);
        if planes < 2 {
            return Err(format!(
                "insufficient static shared memory ({max_smem} B) for {threads}-thread bandwidth probe"
            ));
        }
        Ok(Self { threads, planes })
    }

    fn bytes(&self) -> u32 {
        self.planes * self.threads * 4
    }

    fn bytes_per_thread_per_round(&self) -> u64 {
        u64::from(BW_UNROLL) * 2 * u64::from(self.planes) * 4
    }

    fn request(&self, groups: u32) -> LaunchResourceRequest {
        LaunchResourceRequest {
            local_size: [self.threads, 1, 1],
            grid_dim: [groups, 1, 1],
            static_smem_bytes_per_cta: self.bytes(),
            ..Default::default()
        }
    }

    fn emit<B: SimtBuilder>(&self, b: &B) -> Result<(), String> {
        let mut meta = probe_meta(self.threads, 1);
        meta.max_smem_bytes = self.bytes();
        b.set_kernel_meta(meta);
        let dst = b.load_buf_base(0);
        let rounds = b.load_param_u32(0);
        let seed = b.load_param_u32(1);
        let lane_xor = b.load_param_u32(2);
        let tid = b.tid_x();
        let peer = b.xor_u32(tid, lane_xor);
        let gid = b.add_u32(b.mul_u32(b.ctaid_x(), b.const_u32(self.threads)), tid);
        let base = b.shared_alloc("shared_bw", 4, self.bytes());

        let slots: Vec<_> = (0..self.planes)
            .map(|i| {
                let plane_base = b.add_u32(base, b.const_u32(4 * i * self.threads));
                let own = b.add_u32(plane_base, b.mul_u32(tid, b.const_u32(4)));
                let peer_addr = b.add_u32(plane_base, b.mul_u32(peer, b.const_u32(4)));
                let salt = b.const_u32(2 * i + 1);
                let init = b.add_u32(seed, b.mul_u32(gid, salt));
                b.st_shared_u32(own, init);
                (own, peer_addr, salt)
            })
            .collect();
        b.barrier_shared();

        let p = self.planes as usize;
        b.for_loop_u32(b.const_u32(0), rounds, b.const_u32(1), None, |g, _| {
            for _ in 0..BW_UNROLL {
                let loaded: Vec<_> = slots
                    .iter()
                    .map(|&(_, peer_addr, salt)| g.add_u32(g.ld_shared_u32(peer_addr), salt))
                    .collect();
                for (i, val) in loaded.into_iter().enumerate() {
                    let next = (i + 1) % p;
                    g.st_shared_u32(slots[next].0, val);
                }
            }
            Ok(())
        })?;

        b.barrier_shared();
        let hash = slots.iter().fold(seed, |h, &(_, peer_addr, _)| {
            let word = b.ld_shared_u32(peer_addr);
            b.xor_u32(b.mul_u32(h, b.const_u32(HASH)), word)
        });
        b.st_global_u32(dst, b.mul_u32(gid, b.const_u32(4)), hash);
        Ok(())
    }

    fn expected(&self, gid: u32, rounds: u32) -> u32 {
        let p = self.planes;
        let steps = rounds.wrapping_mul(BW_UNROLL);
        let cycles = steps / p;
        let rem = steps % p;
        let cycle_delta = cycles.wrapping_mul(p.wrapping_mul(p));
        (0..p).fold(SEED, |h, j| {
            let src = (j + p - rem) % p;
            let init = SEED.wrapping_add(gid.wrapping_mul(2 * src + 1));
            let rem_delta = (0..rem).fold(0u32, |acc, k| {
                acc.wrapping_add(2 * ((src + k) % p) + 1)
            });
            let word = init.wrapping_add(cycle_delta).wrapping_add(rem_delta);
            h.wrapping_mul(HASH) ^ word
        })
    }
}

fn measure_bandwidth(ctx: &ProbeContext<'_>) -> Result<SampledRate, String> {
    let name = "seismic_probe_shared";
    let limits = ctx.spec.limits();
    let bw = SharedBandwidth::select(limits)?;
    let max_groups = limits.max_grid_dim[0].min(1 << 14);
    ctx.spec
        .check_launch(&bw.request(max_groups))
        .map_err(|e| format!("{name}: {e:?}"))?;
    let source = emit_probe_for_backend(
        ctx.spec,
        name,
        DirectLaunchAbi::new(1, 3),
        bw.threads,
        |b| bw.emit(b),
        |b| bw.emit(b),
        |b| bw.emit(b),
    )?;
    let probe = PreparedGpuProbe::prepare_one(ctx.kind, ctx.programs, &source)
        .map_err(|e| e.to_string())?;
    let formed_before = FormedProgramsSnapshot::capture(ctx.programs);
    let windows = 1 + BW_LONG_ROUNDS.len() as u64;
    let (sinks, max_groups, _charge) =
        allocate_grid_sinks(ctx, bw.threads, max_groups, windows, protocol::WINDOW_ARMS)?;
    let sink = sinks[0].clone();
    ctx.record(name, (bw.threads, bw.planes, BW_UNROLL, SEED));

    let mut search_oracle = CheckedOutput::new(
        (0..max_groups * bw.threads)
            .flat_map(|id| bw.expected(id, BW_SEARCH_ROUNDS).to_le_bytes())
            .collect(),
    );
    warmup_gpu(
        ctx.kind,
        &probe,
        &[sink.as_ref()],
        &[u64::from(BW_SEARCH_ROUNDS), u64::from(SEED), 0],
        [u64::from(max_groups), 1, 1],
        [u64::from(bw.threads), 1, 1],
    )?;
    let bytes_per_thread_search = u64::from(BW_SEARCH_ROUNDS) * bw.bytes_per_thread_per_round();
    ctx.record("shared_bw_search_rounds", BW_SEARCH_ROUNDS);
    let mut point = |groups: u32| {
        let bytes = (groups * bw.threads * 4) as usize;
        let run_once = |oracle: &mut CheckedOutput| -> Result<f64, String> {
            oracle.poison(&sink, bytes)?;
            let sample = submit_gpu_batch(
                ctx.kind,
                &probe,
                &[&[sink.as_ref()]],
                false,
                &[u64::from(BW_SEARCH_ROUNDS), u64::from(SEED), 0],
                [u64::from(groups), 1, 1],
                [u64::from(bw.threads), 1, 1],
                1,
            )
            .map_err(|e| e.to_string())?;
            let seconds = sample().map_err(|e| e.to_string())?;
            oracle.verify(&sink, bytes).map_err(|e| {
                format!("{name}: after {BW_SEARCH_ROUNDS} rounds in {groups} groups: {e}")
            })?;
            protocol::positive(seconds)
        };
        run_once(&mut search_oracle)?;
        let seconds = [
            run_once(&mut search_oracle)?,
            run_once(&mut search_oracle)?,
            run_once(&mut search_oracle)?,
        ];
        Point::observe(groups, bw.threads, bytes_per_thread_search, seconds)
    };
    let (_, parallel) = confirmed(ctx, PhysicalService::WorkgroupMemory, max_groups, &mut point)?;
    let groups = parallel.groups();

    // Differential short-vs-long windowing on the saturating grid eliminates
    // dispatch latency and the two amortized outer barriers.
    let mut oracles = std::collections::BTreeMap::new();
    for &rounds in std::iter::once(&BW_SHORT_ROUNDS).chain(&BW_LONG_ROUNDS) {
        oracles.insert(
            rounds,
            CheckedOutput::new(
                (0..groups * bw.threads)
                    .flat_map(|id| bw.expected(id, rounds as u32).to_le_bytes())
                    .collect(),
            ),
        );
    }
    let bytes = (groups * bw.threads * 4) as usize;
    let max_queued = sinks.len().min(protocol::WINDOW_ARMS);
    let trials = protocol::windowed_series_guarded(
        BW_SHORT_ROUNDS,
        &BW_LONG_ROUNDS,
        max_queued,
        |plan, reps, times| {
            queued_gpu_window(
                &mut oracles,
                &sinks,
                plan,
                times,
                |oracles, rounds, dst| oracles[&rounds].poison(dst, bytes),
                |rounds, dst| {
                    submit_gpu_batch(
                        ctx.kind,
                        &probe,
                        &[&[dst.as_ref()]],
                        false,
                        &[rounds, u64::from(SEED), 0],
                        [u64::from(groups), 1, 1],
                        [u64::from(bw.threads), 1, 1],
                        reps as usize,
                    )
                    .map_err(|e| e.to_string())
                },
                |oracles, rounds, dst| {
                    oracles
                        .get_mut(&rounds)
                        .expect("prepared shared bandwidth oracle")
                        .verify(dst, bytes)
                        .map_err(|e| format!("{name}: after {rounds} rounds in {groups} groups: {e}"))
                },
            )
        },
    )?;
    formed_before.assert_zero_delta(ctx.programs, name)?;
    let bytes_per_round =
        f64::from(groups) * f64::from(bw.threads) * bw.bytes_per_thread_per_round() as f64;
    ctx.record(
        "workgroup_bandwidth_trials",
        (groups, bw.threads, bytes_per_round, &trials),
    );
    let policy = protocol::WatchdogPolicy::gpu_chunk_cap(max_queued)?;
    let trial = protocol::final_trial(&trials, BW_SHORT_ROUNDS, &BW_LONG_ROUNDS, policy)?;
    match trial.differential(bytes_per_round, policy)? {
        Some(rate) => Ok(rate),
        None => trial.achieved(bytes_per_round, policy),
    }
}

fn barrier_ns(trials: &[protocol::Paired], max_queued: usize) -> Result<SampledRate, String> {
    let policy = protocol::WatchdogPolicy::gpu_chunk_cap(max_queued)?;
    let trial = protocol::final_trial(trials, SHORT_EVENTS, &LONG_EVENTS, policy)?;
    // A flat response identifies only the measured full window. The
    // planner bounds additional serial time between zero and this value.
    trial.event_ns(policy)
}

pub(super) fn measure(
    ctx: &ProbeContext<'_>,
    service: PhysicalService,
) -> Result<SampledRate, String> {
    if service == PhysicalService::WorkgroupMemory {
        return measure_bandwidth(ctx);
    }
    let (name, subgroup) = match service {
        PhysicalService::WorkgroupBarrier => ("seismic_probe_block_sync", false),
        PhysicalService::SubgroupBarrier => ("seismic_probe_subgroup_sync", true),
        _ => unreachable!(),
    };
    let limits = ctx.spec.limits();
    let caps = &ctx.spec.capabilities().subgroup;
    let max = limits.max_local_size[0].min(limits.max_threads_per_cta);
    let threads = if subgroup {
        caps.full_widths()
            .find(|&w| w <= max)
            .ok_or("no legal full subgroup")?
    } else {
        let target = caps
            .max_width()
            .map_or(max, |w| w.saturating_mul(2).min(max));
        1u32 << target.checked_ilog2().ok_or("invalid exchange width")?
    };
    if threads < 2 || !threads.is_power_of_two() {
        return Err(format!("invalid exchange width {threads}"));
    }
    let exchange = Exchange {
        threads,
        subgroup,
        planes: 1,
    };
    let max_groups = 1;
    ctx.spec
        .check_launch(&exchange.request(caps, max_groups)?)
        .map_err(|e| format!("{name}: {e:?}"))?;
    let source = emit_probe_for_backend(
        ctx.spec,
        name,
        DirectLaunchAbi::new(1, 2),
        threads,
        |b| exchange.emit(b),
        |b| exchange.emit(b),
        |b| exchange.emit(b),
    )?;
    let probe = PreparedGpuProbe::prepare_one(ctx.kind, ctx.programs, &source)
        .map_err(|e| e.to_string())?;
    let formed_before = FormedProgramsSnapshot::capture(ctx.programs);
    let windows = 1 + LONG_EVENTS.len() as u64;
    let (sink, _max_groups, _charge) =
        super::occupancy::allocate_grid(ctx, threads, max_groups, windows)?;
    ctx.record(name, (threads, exchange.planes, SEED));

    // Precompute ALL barrier oracles before DVFS warmup and timing.
    let mut oracles = std::collections::BTreeMap::new();
    for &events in std::iter::once(&SHORT_EVENTS).chain(&LONG_EVENTS) {
        let rounds = (events / 2) as u32;
        oracles.insert(
            events,
            CheckedOutput::new(
                (0..threads)
                    .flat_map(|id| exchange.expected(id, rounds).to_le_bytes())
                    .collect(),
            ),
        );
    }
    let bytes = (threads * 4) as usize;
    let mut sinks = vec![sink];
    while sinks.len() < protocol::WINDOW_ARMS {
        match allocate_probe_buffer(ctx.kind, ctx.memory, &[bytes as u64]) {
            Ok((buf, _)) => sinks.push(buf),
            Err(e) if e.capacity_refusal().is_some() => break,
            Err(e) => return Err(e.to_string()),
        }
    }
    // Sustained DVFS warmup outside retained trials.
    warmup_gpu(
        ctx.kind,
        &probe,
        &[sinks[0].as_ref()],
        &[SHORT_EVENTS / 2, u64::from(SEED)],
        [1, 1, 1],
        [u64::from(threads), 1, 1],
    )?;
    let max_queued = sinks.len().min(protocol::WINDOW_ARMS);
    let trials = protocol::windowed_series_guarded(
        SHORT_EVENTS,
        &LONG_EVENTS,
        max_queued,
        |plan, reps, times| {
            queued_gpu_window(
                &mut oracles,
                &sinks,
                plan,
                times,
                |oracles, events, dst| oracles[&events].poison(dst, bytes),
                |events, dst| {
                    let rounds = events / 2;
                    submit_gpu_batch(
                        ctx.kind,
                        &probe,
                        &[&[dst.as_ref()]],
                        false,
                        &[rounds, u64::from(SEED)],
                        [1, 1, 1],
                        [u64::from(threads), 1, 1],
                        reps as usize,
                    )
                    .map_err(|e| e.to_string())
                },
                |oracles, events, dst| {
                    let rounds = (events / 2) as u32;
                    oracles
                        .get_mut(&events)
                        .expect("prepared barrier oracle")
                        .verify(dst, bytes)
                        .map_err(|e| format!("{name}: after {rounds} rounds in 1 group: {e}"))
                },
            )
        },
    )?;
    formed_before.assert_zero_delta(ctx.programs, name)?;
    ctx.record("single_block_barrier_seconds", (service, &trials));
    barrier_ns(&trials, max_queued)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn barrier_samples_tolerate_jitter_and_reject_invalid_time() {
        let sample = |measure: fn(u64) -> Result<f64, String>| {
            protocol::series(SHORT_EVENTS, &LONG_EVENTS, measure)
        };
        let flat = sample(|_| Ok(12.704e-6)).unwrap();
        assert_eq!(flat.len(), LONG_EVENTS.len());
        let measured = barrier_ns(&flat, protocol::WINDOW_ARMS).unwrap();
        assert!(measured.includes_dispatch());
        assert_eq!(measured.nominal(), 12.704e-6 * 1e9 / LONG_EVENTS[3] as f64);
        let reversed = sample(|n| {
            Ok(if n == SHORT_EVENTS {
                12.704e-6
            } else {
                12.576e-6
            })
        })
        .unwrap();
        assert!(barrier_ns(&reversed, protocol::WINDOW_ARMS).unwrap().includes_dispatch());
        let incremental = sample(|n| Ok((500. + n as f64 * 7.) * 1e-9)).unwrap();
        let measured = barrier_ns(&incremental, protocol::WINDOW_ARMS).unwrap();
        assert!(!measured.includes_dispatch());
        assert!((measured.nominal() - 7.).abs() < 1e-10);
        for invalid in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(protocol::series(SHORT_EVENTS, &LONG_EVENTS, |_| Ok(invalid)).is_err());
        }
        assert!(barrier_ns(&[], protocol::WINDOW_ARMS).is_err());
    }

    #[test]
    fn full_subgroup_does_not_imply_a_pipeline_pin() {
        let mut exchange = Exchange {
            threads: 32,
            subgroup: true,
            planes: 1,
        };
        let fixed = exchange
            .request(&SubgroupContract::GuaranteedFixed(32), 1)
            .unwrap();
        assert_eq!(fixed.pinned_subgroup_size, None);
        assert!(fixed.require_full_subgroups);
        assert!(
            exchange
                .request(&SubgroupContract::GuaranteedFixed(64), 1)
                .is_err()
        );
        let variable = SubgroupContract::RequestableSet {
            sizes: vec![32, 64],
            require_full_subgroups: true,
        };
        assert_eq!(
            exchange.request(&variable, 1).unwrap().pinned_subgroup_size,
            Some(32)
        );
        exchange.subgroup = false;
        let block = exchange.request(&variable, 1).unwrap();
        assert_eq!(block.pinned_subgroup_size, None);
        assert!(!block.require_full_subgroups);
    }

    #[test]
    fn exchange_emits_both_fences_for_each_gpu_dialect() {
        use seismic_codegen::{
            msl::{MslEmitter, MslVersion},
            ptx::{PtxEmitter, PtxTarget},
            spirv::{SpirvEmitter, SpirvTarget},
        };
        for (subgroup, planes) in [(true, 1), (false, 1), (false, 8)] {
            let exchange = Exchange {
                threads: if subgroup { 32 } else { 64 },
                subgroup,
                planes,
            };
            let abi = DirectLaunchAbi::new(1, 2);
            let ptx = PtxEmitter::new(PtxTarget::SM90, "exchange_test", abi);
            exchange.emit(&ptx).unwrap();
            let sync = if subgroup {
                "bar.warp.sync"
            } else {
                "bar.sync"
            };
            assert_eq!(ptx.try_finish().unwrap().matches(sync).count(), 2);
            let msl = MslEmitter::new(MslVersion::Metal3_2, "exchange_test", abi);
            exchange.emit(&msl).unwrap();
            let sync = if subgroup {
                "simdgroup_barrier("
            } else {
                "threadgroup_barrier("
            };
            assert_eq!(msl.try_finish().unwrap().matches(sync).count(), 2);
            let spv = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "main", abi);
            exchange.emit(&spv).unwrap();
            let module = spv.try_finish().unwrap();
            let mut instructions = &module.words[5..];
            let mut barriers = 0;
            while let Some(&word) = instructions.first() {
                if word & 0xffff == 224 {
                    barriers += 1;
                } // OpControlBarrier
                let length = (word >> 16) as usize;
                assert_ne!(length, 0);
                instructions = &instructions[length..];
            }
            assert_eq!(barriers, 2);
        }
    }

    #[test]
    fn partner_exchange_keeps_groups_disjoint() {
        let cfg = Exchange {
            threads: 4,
            planes: 8,
            subgroup: false,
        };
        let mut states = (0u32..8)
            .map(|id| std::array::from_fn::<_, 8, _>(|i| SEED + id * (2 * i as u32 + 1)))
            .collect::<Vec<_>>();
        for round in 1..=3 {
            for block in states.chunks_exact_mut(4) {
                block.rotate_left(2);
            }
            for (id, words) in states.iter_mut().enumerate() {
                for (i, word) in words.iter_mut().enumerate() {
                    *word += 2 * i as u32 + 1;
                }
                assert_eq!(
                    cfg.expected(id as u32, round),
                    words
                        .iter()
                        .fold(SEED, |hash, word| hash.wrapping_mul(HASH) ^ word)
                );
            }
        }
    }

    #[test]
    fn shared_bandwidth_oracle_matches_step_by_step_rotation_and_emits_only_outer_barriers() {
        use seismic_codegen::{
            msl::{MslEmitter, MslVersion},
            ptx::{PtxEmitter, PtxTarget},
            spirv::{SpirvEmitter, SpirvTarget},
        };
        let bw = SharedBandwidth {
            threads: 256,
            planes: 8,
        };
        for gid in [0u32, 1, 31, 257] {
            let mut slots: Vec<u32> = (0..bw.planes)
                .map(|i| SEED.wrapping_add(gid.wrapping_mul(2 * i + 1)))
                .collect();
            for round in 0..=5u32 {
                let hash = slots
                    .iter()
                    .fold(SEED, |h, &w| h.wrapping_mul(HASH) ^ w);
                assert_eq!(bw.expected(gid, round), hash);
                for _ in 0..BW_UNROLL {
                    let loaded: Vec<u32> = (0..bw.planes as usize)
                        .map(|i| slots[i].wrapping_add(2 * i as u32 + 1))
                        .collect();
                    let p = bw.planes as usize;
                    for (i, val) in loaded.into_iter().enumerate() {
                        slots[(i + 1) % p] = val;
                    }
                }
            }
        }
        let abi = DirectLaunchAbi::new(1, 3);
        let ptx = PtxEmitter::new(PtxTarget::SM90, "shared_bw_test", abi);
        bw.emit(&ptx).unwrap();
        let ptx_src = ptx.try_finish().unwrap();
        assert_eq!(ptx_src.matches("bar.sync").count(), 2);
        let msl = MslEmitter::new(MslVersion::Metal3_2, "shared_bw_test", abi);
        bw.emit(&msl).unwrap();
        assert_eq!(
            msl.try_finish().unwrap().matches("threadgroup_barrier(").count(),
            2
        );
        let spv = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "main", abi);
        bw.emit(&spv).unwrap();
        let module = spv.try_finish().unwrap();
        let mut instructions = &module.words[5..];
        let mut barriers = 0;
        while let Some(&word) = instructions.first() {
            if word & 0xffff == 224 {
                barriers += 1;
            }
            let length = (word >> 16) as usize;
            assert_ne!(length, 0);
            instructions = &instructions[length..];
        }
        assert_eq!(barriers, 2);
    }
}
