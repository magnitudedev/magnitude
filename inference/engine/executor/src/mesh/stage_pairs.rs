// Included at module scope in mesh/sharded.rs. A and B borrow disjoint rows,
// but each owns whole sequences, including the anchor and its proposals.
struct StageGroup<'a> {
    sequences: Vec<MeshSequenceState>,
    tokens: &'a [i32],
    coords: &'a [[i32; 3]],
    widths: &'a [usize],
    collect_full_logits: bool,
    mtp: bool,
    selects: Option<&'a [&'a crate::SelectSpec]>,
}

// These two in-flight graphs require distinct row classes. Both must use
// independent-lane state, even when there are several tokens in one lane.
fn stage_pair_split(widths: &[usize]) -> Option<(usize, usize)> {
    if widths.len() < 4 {
        return None;
    }
    let plan = stage_pipeline::StageSchedule::plan(widths).ok()?;
    let [a, b] = plan.groups() else { return None };
    if a.lanes.len() >= 2 && b.lanes.len() >= 2 && a.rows.len() != b.rows.len() {
        return Some((a.lanes.end, a.rows.end));
    }
    // The best unconstrained split can be 1+4 or equal-sized row classes.
    // Search only whole-lane cuts in the already validated schedule.
    let total = b.rows.end;
    (2..=widths.len() - 2)
        .rev()
        .map(|lane| (lane, widths[..lane].iter().sum::<usize>()))
        .filter(|&(_, row)| row != total - row)
        .min_by_key(|&(_, row)| row.abs_diff(total - row))
}

fn check_stage_rows(
    out: &MeshVerifyOutput,
    rows: usize,
    vocab: u64,
    full: bool,
    mtp: bool,
    selects: Option<&[&crate::SelectSpec]>,
) -> Result<(), String> {
    if out.argmax_tokens.len() != rows || out.argmax_tokens.iter().any(|&id| u64::from(id) >= vocab)
        || selects.is_some_and(|s| s.len() != rows)
    {
        return Err("invalid stage winner rows".into());
    }
    if out.features.as_ref().map(|f| f.rows()) != mtp.then_some(rows) {
        return Err("invalid stage conditioning row count".into());
    }
    if !full {
        if out.full_logits.is_some() || out.reductions.is_some()
            || selects.is_some_and(|s| s.iter().any(|spec| !spec.is_raw_greedy()))
        {
            return Err("stage argmax-only readout mismatch".into());
        }
        return Ok(());
    }
    let logits = out.full_logits.as_ref().ok_or("missing stage logits")?;
    if logits.len() != rows || out.reductions.as_ref().is_some_and(|r| r.len() != rows)
        || (selects.is_none() && out.reductions.is_none())
    {
        return Err("invalid stage logit or reduction count".into());
    }
    for (i, row) in logits.iter().enumerate() {
        if row.len() as u64 == vocab {
            continue;
        }
        if !row.is_empty() || !selects.is_some_and(|s| s[i].accepts_mesh_winner(out.argmax_tokens[i])) {
            return Err(format!("stage logit row {i} is incomplete or uncertified"));
        }
    }
    Ok(())
}

// In the layer-by-layer path, A's queue interval spans the call to B, from
// before B's t0 through its t6. Remove that nested interval before assigning
// B's phases. The wrapper also measures reservation and output assembly.
fn stage_pair_timing(mut a: MeshStepTiming, b: MeshStepTiming, wall_ms: f64) -> MeshStepTiming {
    a.host_queue_ms = (a.host_queue_ms - b.wall_ms).max(0.0);
    a.host_enqueue_ms = (a.host_enqueue_ms - b.wall_ms).max(0.0);
    a.accumulate_chunk(b);
    a.finalize_with_wall_ms(wall_ms)
}

fn merge_stage_rows(
    mut a: MeshVerifyOutput,
    mut b: MeshVerifyOutput,
    rows: [usize; 2],
    vocab: u64,
    full: bool,
    mtp: bool,
    selects: Option<&[&crate::SelectSpec]>,
) -> Result<MeshVerifyOutput, String> {
    if selects.is_some_and(|s| s.len() != rows[0] + rows[1]) {
        return Err("stage selection count mismatch".into());
    }
    check_stage_rows(&a, rows[0], vocab, full, mtp, selects.map(|s| &s[..rows[0]]))?;
    check_stage_rows(&b, rows[1], vocab, full, mtp, selects.map(|s| &s[rows[0]..]))?;
    a.features = match (a.features, b.features) {
        (None, None) => None,
        (Some(x), Some(y)) if x.row_bytes() == y.row_bytes() => {
            Some(x.concat(&y).map_err(|e| format!("merge stage conditioning: {e:?}"))?)
        }
        _ => return Err("incompatible stage conditioning widths".into()),
    };
    a.argmax_tokens.append(&mut b.argmax_tokens);
    // Move the existing row buffers, including any certified empty rows.
    if let (Some(x), Some(y)) = (&mut a.full_logits, &mut b.full_logits) {
        x.append(y);
    }
    // The selected-batch API allows only a complete summary or no summary.
    a.reductions = match (a.reductions, b.reductions) {
        (Some(mut x), Some(mut y)) => {
            x.append(&mut y);
            Some(x)
        }
        _ => None,
    };
    Ok(a)
}

// A post-launch validation failure must release both sets of tentative rows.
#[allow(clippy::type_complexity)]
fn finish_stage_pair<A, S>(
    mut left: Vec<A>,
    mut right: Vec<A>,
    output: Result<MeshVerifyOutput, String>,
    abort: impl FnMut(A) -> S,
) -> Result<(Vec<A>, MeshVerifyOutput), (Vec<S>, String)> {
    left.append(&mut right);
    match output {
        Ok(out) => Ok((left, out)),
        Err(e) => Err((left.into_iter().map(abort).collect(), e)),
    }
}

impl ShardedMeshExecutor {
    // Call after step_independent_rows admission, before reserving satellites.
    // run_stage_pair(a: StageGroup<'_>, b: StageGroup<'_>) returns
    // Result<[(Vec<MeshVerifyAdvance>, MeshVerifyOutput); 2],
    //        (Vec<MeshSequenceState>, String)> in input order. On failure the
    // runner must drain work and return ALL restored states, including B.
    #[allow(clippy::too_many_arguments, clippy::result_large_err, clippy::type_complexity)]
    fn step_stage_pair(
        &mut self,
        mut sequences: Vec<MeshSequenceState>,
        tokens: &[i32],
        coords: &[[i32; 3]],
        widths: &[usize],
        collect_full_logits: bool,
        mtp: bool,
        selects: Option<&[&crate::SelectSpec]>,
        cut: (usize, usize),
    ) -> Result<(Vec<MeshVerifyAdvance>, MeshVerifyOutput), (Vec<MeshSequenceState>, String)> {
        let start = std::time::Instant::now();
        let (lane, row) = cut;
        if sequences.len() != widths.len() || tokens.len() != coords.len()
            || selects.is_some_and(|s| s.len() != tokens.len())
            || (stage_pair_split(widths) != Some(cut) && !(cut == (2,6) && stage_rotation(widths)==Some((0,2)))) || widths.iter().sum::<usize>() != tokens.len()
        {
            return Err((sequences, "invalid stage pair inputs".into()));
        }
        let expected: Vec<_> = sequences.iter().map(|s| (s.request_id(), s.position())).collect();
        let tail = sequences.split_off(lane);
        let a = StageGroup {
            sequences, tokens: &tokens[..row], coords: &coords[..row], widths: &widths[..lane],
            collect_full_logits, mtp, selects: selects.map(|s| &s[..row]),
        };
        let b = StageGroup {
            sequences: tail, tokens: &tokens[row..], coords: &coords[row..], widths: &widths[lane..],
            collect_full_logits, mtp, selects: selects.map(|s| &s[row..]),
        };
        let [(left, a), (right, b)] = self.run_stage_pair(a, b)?;
        let timings = [a.timing, b.timing];
        let output = (|| {
            if left.len() != lane || right.len() != widths.len() - lane {
                return Err("stage advance count mismatch".into());
            }
            let ngram = left[0].ngram_tokens.is_some();
            let mut offset = 0;
            for (i, item) in left.iter().chain(&right).enumerate() {
                let (id, position) = expected[i];
                let end = offset + widths[i];
                if item.advance.request_id() != id
                    || (0..2).any(|rank| item.advance.rank(rank).is_none_or(|r|
                        r.position() != position || r.rows() != widths[i]))
                    || item.ngram_tokens.as_deref() != ngram.then_some(&tokens[offset..end])
                {
                    return Err(format!("stage advance mismatch in lane {i}"));
                }
                offset = end;
            }
            merge_stage_rows(a, b, [row, tokens.len() - row], self.vocab, collect_full_logits, mtp, selects)
        })();
        let (advances, mut out) = finish_stage_pair(left, right, output, |v| self.abort_verify(v))?;
        out.timing = stage_pair_timing(timings[0], timings[1], start.elapsed().as_secs_f64() * 1000.0);
        self.batch_count += 1;
        if self.batch_count <= 3 || self.batch_count.is_power_of_two() || self.batch_count % 64 == 0 {
            eprintln!("mesh-batch round={} rows={} lanes={} mtp={} widths={:?} full_logits={} wall_ms={:.2} upload_ms={:.2} queue_ms={:.2} device_ms={:.2} readout_ms={:.2} stage_pair_rows={:?}",
                self.batch_count, tokens.len(), widths.len(), mtp, widths, collect_full_logits, out.timing.wall_ms,
                out.timing.host_upload_ms, out.timing.host_queue_ms, out.timing.device_drain_ms, out.timing.readout_ms,
                [row, tokens.len() - row]);
        }
        Ok((advances, out))
    }
}

#[cfg(test)]
mod stage_pair_tests {
    use super::*;

    fn output(ids: &[u32]) -> MeshVerifyOutput {
        MeshVerifyOutput {
            argmax_tokens: ids.to_vec(),
            reductions: None,
            full_logits: None,
            features: None,
            timing: MeshStepTiming::default(),
        }
    }

    fn dense(ids: &[u32]) -> MeshVerifyOutput {
        let mut out = output(ids);
        out.reductions = Some(ids.iter().map(|&id| GlobalLogitReduction {
            global_max: id as f32, global_sum_exp: 1.0, top_k: Vec::new(),
        }).collect());
        out.full_logits = Some(ids.iter().map(|&id| vec![id as f32; 8]).collect());
        out
    }

    #[test]
    fn mesh_r5_stage_pair_requires_two_lanes_and_different_row_classes() {
        assert_eq!(stage_pair_split(&[1; 5]), Some((3, 3)));
        assert_eq!(stage_pair_split(&[1; 4]), None);
        assert_eq!(stage_pair_split(&[2, 1, 1]), None);
        assert_eq!(stage_pair_split(&[1, 4, 1, 3]), Some((2, 5)));
        assert_eq!(stage_pair_split(&[2, 2, 2, 3, 3]), Some((2, 4)));
        assert_eq!(stage_pair_split(&[8, 1, 1, 1, 1]), Some((2, 9)));
        assert_eq!(stage_pair_split(&[1, 0, 1, 1, 1]), None);
        assert_eq!(stage_pair_split(&[usize::MAX, 1, 1, 1, 1]), None);
    }

    #[test]
    fn mesh_r5_stage_pair_checks_features_and_preserves_order() {
        let mut a = output(&[1, 2, 3]);
        let mut b = output(&[4, 5]);
        a.features = Some(crate::FeatureRows::new(vec![1, 1, 2, 2, 3, 3].into(), 3).unwrap());
        let join = |b| merge_stage_rows(a.clone(), b, [3, 2], 8, false, true, None);
        assert!(join(b.clone()).is_err());
        b.features = Some(crate::FeatureRows::new(vec![4, 5].into(), 2).unwrap());
        assert!(join(b.clone()).is_err());
        b.features = Some(crate::FeatureRows::new(vec![4, 4].into(), 1).unwrap());
        assert!(join(b.clone()).is_err());
        b.features = Some(crate::FeatureRows::new(vec![4, 4, 5, 5].into(), 2).unwrap());
        let merged = join(b).unwrap();
        assert_eq!(merged.argmax_tokens, [1, 2, 3, 4, 5]);
        let features = merged.features.unwrap();
        assert_eq!(features.rows(), 5);
        assert_eq!(features.bytes(), &[1, 1, 2, 2, 3, 3, 4, 4, 5, 5]);
    }

    #[test]
    fn mesh_r5_stage_pair_dense_readout_moves_rows_and_rejects_incomplete_summaries() {
        let a = dense(&[1, 2]);
        let mut b = dense(&[3, 4, 5]);
        let pointer = b.full_logits.as_ref().unwrap()[1].as_ptr();
        let merged = merge_stage_rows(a.clone(), b, [2, 3], 8, true, false, None).unwrap();
        assert_eq!(merged.full_logits.unwrap()[3].as_ptr(), pointer);
        assert_eq!(merged.reductions.unwrap()[4].global_max, 5.0);
        b = dense(&[3, 4, 5]);
        b.reductions = None;
        assert!(merge_stage_rows(a, b, [2, 3], 8, true, false, None).is_err());
    }

    #[test]
    fn mesh_r5_stage_pair_certifies_sparse_rows_against_their_own_selects() {
        let greedy = crate::SelectSpec {
            sampling: crate::Sampling::Greedy, seed: 0, position: 0, domain: 0,
            mask: None, shaping: Default::default(), history: None,
        };
        let sampled = crate::SelectSpec { sampling: crate::Sampling::Categorical, ..greedy.clone() };
        let mut a = output(&[1, 2, 3]);
        a.full_logits = Some(vec![vec![], vec![1.0; 8], vec![]]);
        let b = dense(&[4, 5]);
        let selects = [&greedy, &sampled, &greedy, &sampled, &sampled];
        let merged = merge_stage_rows(a.clone(), b.clone(), [3, 2], 8, true, false, Some(&selects)).unwrap();
        assert!(merged.reductions.is_none());
        assert_eq!(merged.full_logits.unwrap().iter().map(Vec::len).collect::<Vec<_>>(), [0, 8, 0, 8, 8]);
        let wrong = [&sampled, &greedy, &greedy, &sampled, &sampled];
        assert!(merge_stage_rows(a, b, [3, 2], 8, true, false, Some(&wrong)).is_err());
    }

    #[test]
    fn mesh_r5_stage_pair_timing_counts_wall_once() {
        let a = MeshStepTiming {
            host_enqueue_ms: 9.0, host_upload_ms: 1.0, host_queue_ms: 8.0,
            device_drain_ms: 1.0, first_launch_to_last_done_ms: 1.0,
            readout_ms: 0.5, wall_ms: 11.0, ..MeshStepTiming::default()
        };
        let b = MeshStepTiming {
            host_enqueue_ms: 1.0, host_upload_ms: 0.25, host_queue_ms: 0.75,
            device_drain_ms: 4.0, first_launch_to_last_done_ms: 4.0,
            readout_ms: 0.5, wall_ms: 6.0, ..MeshStepTiming::default()
        };
        let t = stage_pair_timing(a, b, 12.0);
        assert_eq!(t.wall_ms, 12.0);
        assert_eq!(t.host_queue_ms, 2.75);
        assert_eq!(t.host_enqueue_ms, 4.0);
        assert_eq!(t.host_upload_ms, 1.25);
        assert_eq!(t.device_drain_ms, 5.0);
        assert_eq!(t.readout_ms, 1.0);
        assert_eq!(t.host_enqueue_ms + t.device_drain_ms + t.readout_ms + t.other_host_ms, t.wall_ms);
        assert_eq!(t.first_launch_to_last_done_ms, t.host_submit_ms + t.device_drain_ms);
        assert_eq!(t.other_host_ms, 2.0);
    }

    #[test]
    fn mesh_r5_stage_pair_aborts_every_lane_once_on_merge_failure() {
        let result = merge_stage_rows(output(&[1, 2, 3]), output(&[4, 8]), [3, 2], 8, false, false, None);
        let (restored, _) = finish_stage_pair(vec![1, 2, 3], vec![4, 5], result, |lane| lane + 10).unwrap_err();
        assert_eq!(restored, [11, 12, 13, 14, 15]);
        let (advances, _) = finish_stage_pair(vec![1, 2], vec![3, 4], Ok(output(&[])), |_| -> () {
            panic!("a successful pair must remain tentative")
        }).unwrap();
        assert_eq!(advances, [1, 2, 3, 4]);
    }
}
