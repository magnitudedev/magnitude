// Experimental, tightly scoped to packed five-request verification. Use the
// existing launcher pool and the same rank-local queue and flight machinery
// as the normal parallel layer. No second executor or second model instance.
fn mesh_stage_dual_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("MAGNITUDE_MESH_STAGE_DUAL")
        .as_deref() == Some(std::ffi::OsStr::new("1")))
}

// One request has an anchor + one proposal, the other four have an
// anchor + two proposals. Rotate complete requests to fit two existing,
// distinct graph classes and the ordinary stage_pair_split admission.
fn stage_dual_rotation(widths: &[usize]) -> Option<usize> {
    let mut lanes: [usize; 5] = widths.try_into().ok()?;
    if lanes.iter().filter(|&&width| width == 2).count() != 1
        || lanes.iter().any(|&width| !matches!(width, 2 | 3))
    {
        return None;
    }
    for rotation in 0..5 {
        if lanes[..2] == [3, 3] && stage_pair_split(&lanes) == Some((2, 6)) {
            return Some(rotation);
        }
        lanes.rotate_left(1);
    }
    None
}

// Compare the same 14-row shape only. Warm both graph classes, then take
// two paired blocks in opposite order. Stay packed on ties or noise. No
// periodic split probes after a loss and no retries after a failed launch.
#[derive(Default)]
struct StageDualPolicy {
    count: usize,
    measured: [[u64; 4]; 2],
    split: bool,
    failed: bool,
    flow: StageFlow,
}

// Cover consecutive successful packed waves. A single sample every 64th
// launch can miss periodic stalls. Use only existing wall clocks, never a
// new GPU event or an additional synchronization on the critical path.
#[derive(Default)]
struct StageFlow {
    last: Option<(u64, Instant)>,
    n: usize,
    summed: [f64; 9],
    maxima: [f64; 2],
    rank: Option<[f64; 3]>,
}

impl StageFlow {
    fn record(&mut self, round: u64, start: Instant, end: Instant, t: MeshStepTiming) {
        let previous = self.last.replace((round, end));
        let rank = self.rank.take();
        let (Some((prior, finish)), Some([a, b, bridge])) = (previous, rank) else {
            self.reset_block();
            return;
        };
        // Do not charge another workload, admission or idle time to this
        // block. Report only runs of 64 consecutive 14-row packed verifies.
        if prior.checked_add(1) != Some(round) || start < finish {
            self.reset_block();
            return;
        }
        let gap = start.duration_since(finish).as_secs_f64() * 1e3;
        let verify = end.duration_since(start).as_secs_f64() * 1e3;
        let fields = [verify, gap, a, b, bridge, t.host_queue_ms, t.device_drain_ms,
                      t.readout_ms, t.other_host_ms];
        for (total, value) in self.summed.iter_mut().zip(fields) {
            *total += value;
        }
        self.maxima[0] = self.maxima[0].max(verify);
        self.maxima[1] = self.maxima[1].max(gap);
        self.n += 1;
        if self.n == 64 {
            let [verify, gap, a, b, bridge, queue, drain, readout, other] = self.summed.map(|x| x / 64.0);
            eprintln!("mesh-stage-dual-flow end={round} n=64 cycle_ms={:.3} verify_ms={verify:.3} gap_ms={gap:.3} rank0_ms={a:.3} rank1_ms={b:.3} bridge_ms={bridge:.3} queue_ms={queue:.3} drain_ms={drain:.3} readout_ms={readout:.3} other_ms={other:.3} max_verify_ms={:.3} max_gap_ms={:.3}",
                verify + gap, self.maxima[0], self.maxima[1]);
            self.reset_block();
        }
    }
    fn reset_block(&mut self) {
        self.n = 0;
        self.summed = [0.0; 9];
        self.maxima = [0.0; 2];
    }
}

impl StageDualPolicy {
    const TRIAL: [bool; 12] = [
        false, false, true, true, // untimed admission and warm-up
        false, false, true, true,
        true, true, false, false,
    ];

    fn pair(&self) -> bool {
        !self.failed && Self::TRIAL.get(self.count).copied().unwrap_or(self.split)
    }

    fn record(&mut self, split: bool, elapsed: std::time::Duration) {
        if self.count >= Self::TRIAL.len() || self.failed {
            return;
        }
        debug_assert_eq!(self.pair(), split);
        if self.count >= 4 {
            let index = Self::TRIAL[4..self.count].iter().filter(|&&s| s == split).count();
            self.measured[usize::from(split)][index] = elapsed.as_micros().clamp(1, 60_000_000) as u64;
        }
        self.count += 1;
        if self.count == Self::TRIAL.len() {
            let [packed, paired] = self.measured.map(|mut block| {
                block.sort_unstable();
                (block[1] + block[2]) / 2
            });
            self.split = paired * 100 < packed * 93
                && self.measured[1].iter().sum::<u64>() < self.measured[0].iter().sum::<u64>();
            eprintln!("mesh-stage-dual-policy rows=14 packed_median_us={packed} pair_median_us={paired} favor_split={}", self.split);
        }
    }
}

struct StageDualLayer<'a> {
    key: ShardedClassKey,
    bindings: magnitude_state::OwnedAdvanceBindings<'a>,
    sequence: Option<u64>,
    pending: &'a mut Option<NativeGraphSequence>,
    ngrams: &'a mut Vec<usize>,
    residual: &'a mut Tensor,
    address: &'a mut u64,
    pre: &'a mut Option<Tensor>,
}

struct StageFollowerLayer<'a> {
    work: StageDualLayer<'a>,
    delta: &'a mut RankSubmitDelta,
}

// Extract only Send-capable borrows. The enclosing row class owns Rc-backed
// ledgers and stays on the coordinator, as do both advances and PLE guards.
fn stage_dual_task<'a>(
    rank: &'a mut ShardedRank,
    layer_idx: usize,
    work: StageDualLayer<'a>,
) -> Result<impl FnOnce() -> (RankSubmitDelta, Result<(), String>) + Send + 'a, String> {
    let r = rank.rank;
    let device = &rank.device;
    let charges = &rank.charges;
    let bank = rank.bank.as_deref().ok_or("missing paired stage bank")?;
    let seq_id = work.sequence.ok_or("missing paired stage sequence")?;
    let g = rank.graphs.get_mut(&work.key)
        .ok_or_else(|| format!("rank {r} paired stage graph missing"))?;
    let controls = PlaceControlRefs {
        coords_buf: &g.coords_buf,
        domain_controls: &g.domain_controls,
        stop_buf: &g.stop_buf,
        prev_bank_buf: &g.prev_bank_buf,
        prev_tape_buf: &g.prev_tape_buf,
        next_bank_buf: &g.next_bank_buf,
    };
    let layer = g.layers.get_mut(layer_idx)
        .ok_or_else(|| format!("rank {r} paired stage layer {layer_idx} missing"))?;
    let mixer = &mut layer.mixer;
    let Some(ShardedFfnGraph::Whole(ffn)) = layer.ffn.as_mut() else {
        return Err(format!("rank {r} paired stage requires a whole FFN"));
    };
    if mixer.needs_all_reduce() || ffn.sharded {
        return Err(format!("rank {r} paired stage cannot use a rank collective"));
    }
    Ok(move || {
        let mut delta = RankSubmitDelta::default();
        let result = (|| -> Result<(), String> {
            let mut join = None;
            let mut shortcut = None;
            let mut partial = None;
            let mut partial_ptr = 0;
            queue_rank_mixer_layer(
                r, device, charges, mixer, controls, layer_idx, &work.bindings,
                work.pending, work.residual, work.address, work.pre,
                &mut join, &mut shortcut, &mut partial_ptr, &mut partial, false,
            )?;
            let sequence = work.pending.get_or_insert_with(|| device.native_sequence(NativeQueue::Compute));
            let (out, generation) = queue_rank_whole_ffn_fast(
                charges, Some(bank), ffn, layer_idx, work.key.rows, work.residual,
                work.pre.as_ref(), shortcut.as_ref(), Some(seq_id), sequence,
            )?;
            if let Some(pre) = out.pre {
                *work.pre = Some(pre);
            }
            *work.address = out.output.device_address();
            *work.residual = out.output;
            if generation.is_some() {
                submit_pending_rank_sequence_delta(work.pending, work.ngrams, &mut delta, Some(bank), generation)?;
            }
            Ok(())
        })();
        (delta, result)
    })
}

// Both outcomes are consumed even when the first task failed. Its peer may
// have submitted a live GPU sequence. Never move the PLE indices between groups.
fn stage_dual_outcomes(
    results: Vec<Result<(RankSubmitDelta, Result<(), String>), String>>,
    b0: &mut RankSubmitDelta,
    a1: &mut RankSubmitDelta,
) -> Result<(), String> {
    if results.len() != 2 {
        b0.any_unfenced = true;
        a1.any_unfenced = true;
        return Err("missing paired rank launch outcome".into());
    }
    let mut errors = Vec::new();
    for (r, (outcome, target)) in results.into_iter().zip([b0, a1]).enumerate() {
        match outcome {
            Ok((delta, result)) => {
                *target = delta;
                if let Err(err) = result {
                    errors.push(format!("paired rank {r}: {err}"));
                }
            }
            Err(err) => {
                target.any_unfenced = true;
                errors.push(format!("paired rank {r} panicked: {err}"));
            }
        }
    }
    if errors.is_empty() { Ok(()) } else { Err(errors.join(", ")) }
}

impl ShardedMeshExecutor {
    fn stage_dual_available(&self) -> bool {
        let [first, second] = self.ranks.as_slice() else { return false };
        self.uses_layer_stages() && !self.quarantined && self.launch_pool.is_some()
            && self.router_probe.is_none() && self.decode_pipe.is_none()
            && first.rank == 0 && second.rank == 1
            && self.ranks.iter().all(|rank| rank.device.backend() == seismic::BackendName::Cuda
                && rank.bar.is_none() && rank.overlap_hold.is_none())
            && matches!((&first.bank, &second.bank), (Some(a), Some(b)) if !Arc::ptr_eq(a, b))
    }

    fn submit_stage_dual_layer(
        &mut self,
        layer_idx: usize,
        b0: StageFollowerLayer<'_>,
        a1: StageDualLayer<'_>,
        a1_delta: &mut RankSubmitDelta,
    ) -> Result<(), String> {
        let pool = self.launch_pool.as_ref().ok_or("missing paired launch pool")?;
        let [first, second] = self.ranks.as_mut_slice() else {
            return Err("paired launch requires two ranks".into());
        };
        if b0.work.key.rows != 8 || a1.key.rows != 6
            || first.overlap_hold != Some(a1.key) || second.overlap_hold != Some(a1.key)
        {
            return Err("paired stage row classes changed during submission".into());
        }
        // Both tasks are validated before either can launch. Rank 0 is the
        // follower on the coordinator. Rank 1 runs on its persistent worker.
        let left = stage_dual_task(first, layer_idx, b0.work)?;
        let right = stage_dual_task(second, layer_idx, a1)?;
        let results = pool.run_scoped(vec![left, right]);
        stage_dual_outcomes(results, b0.delta, a1_delta)
    }

    fn dispatch_stage_dual(&mut self, group: StageGroup<'_>) -> Result<StageSuccess, StageFailure> {
        let Some(rotation) = stage_dual_rotation(group.widths) else {
            return self.run_mesh_group(group, StageInterleave::Alone);
        };
        if self.stage_dual.failed || !self.stage_dual_available()
            || group.selects.is_some_and(|specs| specs.iter().any(|s| !s.is_raw_greedy()))
        {
            return self.run_mesh_group(group, StageInterleave::Alone);
        }
        let split = self.stage_dual.pair();
        let start = Instant::now();
        let result = if split {
            self.dual_rotated_group(group, rotation)
        } else {
            self.run_mesh_group(group, StageInterleave::Alone)
        };
        let end = Instant::now();
        let elapsed = end.duration_since(start);
        match &result {
            Ok((_, output)) if !split => {
                self.stage_dual.flow.record(self.batch_count, start, end, output.timing);
            }
            _ => self.stage_dual.flow = StageFlow::default(),
        }
        if self.stage_dual.count < StageDualPolicy::TRIAL.len() || self.batch_count % 64 == 0 {
            eprintln!("mesh-stage-dual rows=14 split={split} rotation={rotation} wall_us={} ok={}",
                elapsed.as_micros(), result.is_ok());
        }
        if result.is_ok() {
            self.stage_dual.record(split, elapsed);
        } else {
            // Recovery belongs to the worker and the original owner of the
            // advances. No second attempt can follow a partially issued pair.
            self.stage_dual.failed = true;
        }
        result
    }

    fn dual_rotated_group(&mut self, mut group: StageGroup<'_>, rotation: usize)
        -> Result<StageSuccess, StageFailure>
    {
        let leading_rows: usize = group.widths[..rotation].iter().sum();
        let mut widths = group.widths.to_vec();
        let mut tokens = group.tokens.to_vec();
        let mut coords = group.coords.to_vec();
        let mut selects = group.selects.map(<[_]>::to_vec);
        group.sequences.rotate_left(rotation);
        widths.rotate_left(rotation);
        tokens.rotate_left(leading_rows);
        coords.rotate_left(leading_rows);
        if let Some(specs) = &mut selects {
            specs.rotate_left(leading_rows);
        }
        match self.step_stage_pair(
            group.sequences, &tokens, &coords, &widths, group.collect_full_logits,
            group.mtp, selects.as_deref(), (2, 6),
        ) {
            Ok((mut advances, mut output)) => {
                advances.rotate_right(rotation);
                if let Err(e) = unrotate_stage_output(&mut output, leading_rows) {
                    return Err((advances.into_iter().map(|a| self.abort_verify(a)).collect(), e));
                }
                Ok((advances, output))
            }
            Err((mut sequences, err)) => {
                sequences.rotate_right(rotation);
                Err((sequences, err))
            }
        }
    }
}

#[cfg(test)]
mod stage_dual_tests {
    use super::*;

    #[test]
    fn mesh_r12_flow_excludes_discontinuities_and_spans_exactly_64_intervals() {
        let mut f = StageFlow::default();
        let base = Instant::now();
        let submit = |f: &mut StageFlow, round| {
            let t = base + std::time::Duration::from_millis(12 * round);
            f.rank = Some([1.0, 2.0, 0.5]);
            f.record(round, t, t + std::time::Duration::from_millis(10), MeshStepTiming::default());
        };
        submit(&mut f, 1);
        submit(&mut f, 2);
        assert_eq!(f.n, 1);
        assert_eq!(&f.summed[..5], &[10.0, 2.0, 1.0, 2.0, 0.5]);
        submit(&mut f, 4);
        assert_eq!(f.n, 0);
        for k in 5..=67 { submit(&mut f, k); }
        assert_eq!(f.n, 63);
        submit(&mut f, 68);
        assert_eq!((f.n, f.summed), (0, [0.0; 9]));
        submit(&mut f, 69);
        assert_eq!(f.n, 1);
    }


    #[test]
    fn dual_accepts_each_short_lane_without_splitting_a_request() {
        for short in 0..5 {
            let mut widths = [3; 5];
            widths[short] = 2;
            let rotate = stage_dual_rotation(&widths).expect("one short lane");
            let shift = widths[..rotate].iter().sum::<usize>();
            let mut rows: Vec<_> = widths.iter().enumerate()
                .flat_map(|(i, &w)| (0..w).map(move |j| (i, j))).collect();
            let original = rows.clone();
            widths.rotate_left(rotate);
            rows.rotate_left(shift);
            assert_eq!(stage_pair_split(&widths), Some((2, 6)));
            assert_eq!(rows[6].1, 0);
            assert_eq!(widths[2..].iter().sum::<usize>(), 8);
            rows.rotate_right(shift);
            assert_eq!(rows, original);
        }
        assert!(stage_dual_rotation(&[3; 5]).is_none());
        assert!(stage_dual_rotation(&[2, 2, 4, 2, 4]).is_none());
        assert!(stage_dual_rotation(&[3, 3, 3, 3]).is_none());
    }

    #[test]
    fn dual_prefers_packed_on_ties_noise_or_failures() {
        for (micros, expected) in [(88, true), (93, false), (100, false), (130, false)] {
            let mut policy = StageDualPolicy::default();
            for (i, want) in StageDualPolicy::TRIAL.into_iter().enumerate() {
                assert_eq!(policy.pair(), want);
                let cost = if i < 4 { 10000 } else if want { micros } else { 100 };
                policy.record(want, std::time::Duration::from_micros(cost));
            }
            assert_eq!(policy.pair(), expected);
            policy.failed = true;
            assert!(!policy.pair());
        }
    }

    #[test]
    fn dual_scoped_submissions_overlap_and_both_results_return() {
        let pool = RankLaunchPool::<seismic::CompiledWholeStep>::try_new(2)
            .expect("start rank 1 worker");
        let (tx0, rx0) = std::sync::mpsc::channel();
        let (tx1, rx1) = std::sync::mpsc::channel();
        let tasks = [(tx0, rx1), (tx1, rx0)].into_iter().map(|(tx, rx)| move || {
            let here = std::thread::current().id();
            tx.send(here).map_err(|_| "peer disconnected")?;
            let other = rx.recv_timeout(std::time::Duration::from_secs(5))
                .map_err(|_| "peer did not launch")?;
            Ok::<_, &str>(here != other)
        }).collect();
        let results = pool.run_scoped(tasks);
        assert_eq!(results, vec![Ok(Ok(true)), Ok(Ok(true))]);
    }

    #[test]
    fn dual_preserves_peer_fences_and_ngram_ownership_on_errors() {
        let mut b0 = RankSubmitDelta::default();
        let mut a1 = RankSubmitDelta::default();
        let b = RankSubmitDelta { issued_ngrams: vec![1], ..Default::default() };
        let a = RankSubmitDelta { uncertain_ngrams: vec![9], any_unfenced: true, ..Default::default() };
        let err = stage_dual_outcomes(vec![Ok((b, Err("B0 error".into()))),
            Ok((a, Err("A1 error".into())))], &mut b0, &mut a1).unwrap_err();
        assert!(err.contains("B0 error") && err.contains("A1 error"));
        assert_eq!(b0.issued_ngrams, [1]);
        assert_eq!(a1.uncertain_ngrams, [9]);
        assert!(!b0.any_unfenced && a1.any_unfenced);
        let result = stage_dual_outcomes(vec![Err("panic".into()),
            Ok((RankSubmitDelta::default(), Ok(())))], &mut b0, &mut a1);
        assert!(result.is_err() && b0.any_unfenced && !a1.any_unfenced);
    }
}
