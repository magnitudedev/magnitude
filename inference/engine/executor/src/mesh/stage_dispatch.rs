fn mesh_packed_16_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("MAGNITUDE_MESH_PACKED_16").as_deref() == Some(std::ffi::OsStr::new("1"))
    })
}

// Checked after per-rank, per-lane and total row admission. This option
// affects scheduling only and cannot increase a bank's decode capacity.
fn stage_packed_16(mtp: bool, lanes: usize, rows: usize, enabled: bool) -> bool {
    enabled && mtp && lanes == 5 && rows == 16
}

// The K3 controller compares equal dispatch paths. A fourteen-row control
// sample must not also teach the independent split-stage controllers.
fn mesh_k3_comparison_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        mesh_packed_16_enabled()
            && ["MAGNITUDE_MESH_K3_ADAPT", "MAGNITUDE_MESH_K3_WIDE",
                "MAGNITUDE_MESH_CONFIDENT_K3"].iter().all(|key| {
                    std::env::var_os(key).as_deref() == Some(std::ffi::OsStr::new("1"))
                })
    })
}

// Shape and occupancy have already been checked against the real rank banks.
// Keep public verification, non-K3 and reduced-capacity calls on their old path.
fn stage_k3_comparison(
    mtp: bool, selected: bool, lanes: usize, rows: usize, capacity: usize,
    lane_cap: usize, enabled: bool,
) -> bool {
    enabled && mtp && selected && lanes == 5 && rows == 14 &&
        capacity >= 16 && lane_cap == 4
}

// Learn only from real, committed submissions with the same number of
// target rows. Avoid admitting a new pair of graphs for each draft pattern.
#[derive(Default)]
struct StageDispatch {
    // 0 = packed 16; 1 = whole-lane 6+10.
    samples: [u64; 2],
    micros: [u64; 2],
    split: bool,
}

impl StageDispatch {
    fn pair(&self) -> bool {
        let seen = self.samples.iter().sum::<u64>();
        // Alternate matched blocks during calibration; rarely recheck the
        // losing path afterwards in case contention or residency changed.
        if seen < 24 { return (seen / 4) % 2 == 0; }
        if (seen - 24) % 128 >= 124 { !self.split } else { self.split }
    }

    fn record(&mut self, split: bool, elapsed: std::time::Duration) {
        let k = usize::from(split);
        self.samples[k] += 1;
        let us = elapsed.as_micros().clamp(1, 60_000_000) as u64;
        // Do not train on graph admission. Clip isolated stalls but keep
        // sustained stalls visible to the decision rule.
        if self.samples[k] >= 2 {
            let old = self.micros[k];
            self.micros[k] = if old == 0 { us } else {
                (7 * old + us.clamp((old / 3).max(1), 3 * old)) / 8
            };
        }
        let previous = self.split;
        let seen = self.samples.iter().sum::<u64>();
        if seen >= 24 && self.micros.iter().all(|&t| t > 0) {
            let [full,pair] = self.micros;
            if pair * 100 < full * 93 { self.split = true; }
            if full * 100 < pair * 93 { self.split = false; }
        }
        if seen == 24 || seen % 64 == 0 || previous != self.split {
            eprintln!("mesh-stage-policy full_n={} pair_n={} full_ema_us={} pair_ema_us={} favor_split={}",
                self.samples[0],self.samples[1],self.micros[0],self.micros[1],self.split);
        }
    }
}

impl ShardedMeshExecutor {
    fn dispatch_stage_target(&mut self, mut g: StageGroup<'_>) -> Result<StageSuccess, StageFailure> {
        let Some((rotate, left)) = stage_rotation(g.widths) else {
            return self.run_mesh_group(g,StageInterleave::Alone);
        };
        let split = self.stage_dispatch.pair();
        let start = std::time::Instant::now();
        let result = if !split {
            self.run_mesh_group(g,StageInterleave::Alone)
        } else if rotate == 0 {
            self.step_stage_pair(g.sequences,g.tokens,g.coords,g.widths,g.collect_full_logits,g.mtp,g.selects,(left,6))
        } else {
            let lead:usize = g.widths[..rotate].iter().sum();
            let mut widths = g.widths.to_vec();
            let mut tokens = g.tokens.to_vec();
            let mut coords = g.coords.to_vec();
            let mut selects = g.selects.map(<[_]>::to_vec);
            g.sequences.rotate_left(rotate);
            widths.rotate_left(rotate);
            tokens.rotate_left(lead);
            coords.rotate_left(lead);
            if let Some(s) = &mut selects { s.rotate_left(lead); }
            match self.step_stage_pair(g.sequences,&tokens,&coords,&widths,g.collect_full_logits,
                g.mtp,selects.as_deref(),(left,6)) {
                Ok((mut pending,mut out)) => {
                    pending.rotate_right(rotate);
                    match unrotate_stage_output(&mut out,lead) {
                        Ok(()) => Ok((pending,out)),
                        Err(err) => Err((pending.into_iter().map(|a|self.abort_verify(a)).collect(),err)),
                    }
                }
                Err((mut restored,err)) => {
                    restored.rotate_right(rotate);
                    Err((restored,err))
                }
            }
        };
        if result.is_ok() { self.stage_dispatch.record(split,start.elapsed()); }
        result
    }
}

#[cfg(test)]
mod mesh_r15_packed_tests {
    use super::{MESH_VERIFY_ROWS, stage_dual_rotation, stage_packed_16, stage_rotation, valid_mesh_widths, stage_k3_comparison};

    #[test]
    fn mesh_r20_packed_pair_does_not_capture_public_or_ineligible_work() {
        for lanes in 1..=5 {
            for rows in 1..=16 {
                assert_eq!(stage_k3_comparison(true, true, lanes, rows, 16, 4, true),
                    lanes == 5 && rows == 14);
                assert!(!stage_k3_comparison(true, true, lanes, rows, 16, 4, false));
                assert!(!stage_k3_comparison(true, false, lanes, rows, 16, 4, true));
                assert!(!stage_k3_comparison(false, true, lanes, rows, 16, 4, true));
                assert!(!stage_k3_comparison(true, true, lanes, rows, 15, 4, true));
                assert!(!stage_k3_comparison(true, true, lanes, rows, 16, 3, true));
            }
        }
    }

    #[test]
    fn mesh_r20_packed_pair_bypasses_split_only_for_the_two_planned_shapes() {
        for rows in 5..=16 {
            let narrow = stage_k3_comparison(true, true, 5, rows, 16, 4, true);
            let wide = stage_packed_16(true, 5, rows, true);
            assert!(!(narrow && wide));
            assert_eq!(narrow || wide, matches!(rows, 14 | 16));
        }
    }

    #[test]
    fn mesh_r15_packed_16_leaves_fourteen_and_other_shapes_to_existing_dispatch() {
        assert_eq!(MESH_VERIFY_ROWS, 16);
        for n in 1..=5 {
            for rows in 1..=MESH_VERIFY_ROWS {
                assert!(!stage_packed_16(true, n, rows, false));
                assert!(!stage_packed_16(false, n, rows, true));
                assert_eq!(stage_packed_16(true, n, rows, true), n == 5 && rows == 16);
            }
        }
        for short in 0..5 {
            let mut widths = [3; 5];
            widths[short] = 2;
            assert!(stage_dual_rotation(&widths).is_some());
            assert!(!stage_packed_16(true, widths.len(), widths.iter().sum(), true));
        }
    }

    #[test]
    fn mesh_r15_packed_16_covers_every_admitted_k3_order_without_relaxing_caps() {
        let mut count = 0;
        let mut eligible_for_rotation = 0;
        for mut code in 0..3usize.pow(5) {
            let widths: [usize; 5] = std::array::from_fn(|_| {
                let width = 2 + code % 3;
                code /= 3;
                width
            });
            let rows = widths.iter().sum::<usize>();
            if rows != 16 {
                continue;
            }
            assert!(valid_mesh_widths(&widths, rows, 16, 4));
            assert!(!valid_mesh_widths(&widths, rows, 15, 4));
            assert!(!valid_mesh_widths(&widths, rows, 16, 3));
            assert!(stage_packed_16(true, widths.len(), rows, true));
            assert!(stage_dual_rotation(&widths).is_none());
            eligible_for_rotation += usize::from(stage_rotation(&widths).is_some());
            count += 1;
        }
        assert_eq!((count, eligible_for_rotation), (45, 40));
    }
}

#[cfg(test)]
mod mesh_r5_dispatch {
    use super::StageDispatch;
    use std::time::Duration;
    #[test]
    fn mesh_r5_dispatch_explores_then_prefers_faster_shape() {
        for faster in [true,false] {
            let mut d=StageDispatch::default();
            for _ in 0..24 {
                let split=d.pair();
                d.record(split,Duration::from_millis(if split==faster {80}else{140}));
            }
            assert_eq!(d.samples,[12,12]);
            assert_eq!(d.pair(),faster);
            for _ in 0..384 {
                let split=d.pair();
                d.record(split,Duration::from_millis(if split==faster {190}else{50}));
            }
            assert_eq!(d.split,!faster);
        }
    }
    #[test]
    fn mesh_r5_dispatch_filters_first_admission_and_small_deltas() {
        let mut d=StageDispatch::default();
        for _ in 0..24 {
            let split=d.pair();
            let ms=if d.samples[usize::from(split)]==0 {6000} else if split {96} else {100};
            d.record(split,Duration::from_millis(ms));
        }
        assert!(!d.split);
        assert_eq!(d.micros,[100000,96000]);
    }
}
