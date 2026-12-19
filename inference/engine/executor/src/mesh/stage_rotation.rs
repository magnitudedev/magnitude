// Pick the smallest left rotation that gives the two in-flight groups
// exactly 6 and 10 rows. Never split an anchor from its speculative rows.
fn stage_rotation(widths: &[usize]) -> Option<(usize, usize)> {
    if widths.len() != 5 || widths.contains(&0)
        || widths.iter().try_fold(0usize, |sum, &w| sum.checked_add(w))? != 16
    {
        return None;
    }
    (0..5).find(|&i| widths[i] + widths[(i + 1) % 5] == 6).map(|i| (i, 2))
}

// Inputs were rotated left by whole lanes. Outputs are indexed by token,
// so move the original leading token rows from the tail back to the front.
fn unrotate_stage_output(out: &mut MeshVerifyOutput, leading_rows: usize) -> Result<(), String> {
    let rows = out.argmax_tokens.len();
    if rows == 0 || leading_rows > rows
        || out.reductions.as_ref().is_some_and(|r| r.len() != rows)
        || out.full_logits.as_ref().is_some_and(|r| r.len() != rows)
        || out.features.as_ref().is_some_and(|f| f.rows() != rows)
    {
        return Err("stage rotation output row count mismatch".into());
    }
    if leading_rows == 0 || leading_rows == rows {
        return Ok(());
    }
    // FeatureRows shares immutable host bytes. Build its replacement first
    // so any error leaves every output in the same order. Only the outer
    // Vec of logit rows rotates, preserving sparse rows and all [V] buffers.
    if let Some(features) = &out.features {
        let mut bytes = std::sync::Arc::<[u8]>::from(features.bytes());
        std::sync::Arc::make_mut(&mut bytes).rotate_right(leading_rows * features.row_bytes());
        out.features = Some(crate::FeatureRows::new(bytes, rows)
            .map_err(|e| format!("restore stage conditioning order: {e:?}"))?);
    }
    out.argmax_tokens.rotate_right(leading_rows);
    if let Some(reductions) = &mut out.reductions {
        reductions.rotate_right(leading_rows);
    }
    if let Some(logits) = &mut out.full_logits {
        logits.rotate_right(leading_rows);
    }
    Ok(())
}

#[cfg(test)]
mod stage_rotation_tests {
    use super::*;

    #[test]
    fn mesh_r5_rotation_finds_first_adjacent_pair_including_wraparound() {
        for (mut widths, expected) in [
            ([3, 3, 3, 3, 4], 0),
            ([4, 3, 3, 3, 3], 1),
            ([2, 3, 4, 3, 4], 4),
        ] {
            let (shift, lanes) = stage_rotation(&widths).unwrap();
            assert_eq!((shift, lanes), (expected, 2));
            widths.rotate_left(shift);
            assert_eq!(widths[..lanes].iter().sum::<usize>(), 6);
            assert_eq!(widths[lanes..].iter().sum::<usize>(), 10);
        }
    }

    #[test]
    fn mesh_r5_rotation_rejects_wrong_shape_or_missing_pair() {
        assert_eq!(stage_rotation(&[3, 3, 5, 5]), None);
        assert_eq!(stage_rotation(&[3, 3, 3, 3, 3]), None);
        assert_eq!(stage_rotation(&[3, 3, 0, 5, 5]), None);
        assert_eq!(stage_rotation(&[1, 3, 4, 4, 4]), None);
        assert_eq!(stage_rotation(&[3, 3, usize::MAX, 6, 5]), None);
    }

    fn rotated() -> MeshVerifyOutput {
        let ids = (12u32..16).chain(0..12).collect::<Vec<_>>();
        let bytes = ids.iter().flat_map(|&id| [id as u8, 99]).collect::<Vec<_>>();
        MeshVerifyOutput {
            reductions: Some(ids.iter().map(|&id| GlobalLogitReduction {
                global_max: id as f32, global_sum_exp: 1.0, top_k: Vec::new(),
            }).collect()),
            full_logits: Some(ids.iter().map(|&id| vec![id as f32; 4]).collect()),
            features: Some(crate::FeatureRows::new(bytes.into(), 16).unwrap()),
            argmax_tokens: ids,
            timing: MeshStepTiming { wall_ms: 3.0, ..Default::default() },
        }
    }

    #[test]
    fn mesh_r5_rotation_restores_features_reductions_and_owned_logit_rows() {
        let mut out = rotated();
        let original = out.features.clone().unwrap();
        let first = out.full_logits.as_ref().unwrap()[4].as_ptr();
        unrotate_stage_output(&mut out, 12).unwrap();
        assert_eq!(out.argmax_tokens, (0..16).collect::<Vec<u32>>());
        assert_eq!(out.full_logits.as_ref().unwrap()[0].as_ptr(), first);
        assert_eq!(original.bytes()[0], 12);
        assert_eq!(out.timing.wall_ms, 3.0);
        for i in 0..16 {
            assert_eq!(out.reductions.as_ref().unwrap()[i].global_max, i as f32);
            assert_eq!(out.full_logits.as_ref().unwrap()[i], [i as f32; 4]);
            assert_eq!(&out.features.as_ref().unwrap().bytes()[i * 2..i * 2 + 2], &[i as u8, 99]);
        }
    }

    #[test]
    fn mesh_r5_rotation_preserves_sparse_readout_and_validates_before_mutation() {
        let mut out = rotated();
        let initial = out.argmax_tokens.clone();
        let ptr = out.features.as_ref().unwrap().bytes().as_ptr();
        unrotate_stage_output(&mut out, 0).unwrap();
        assert_eq!(out.features.as_ref().unwrap().bytes().as_ptr(), ptr);
        assert!(unrotate_stage_output(&mut out, 17).is_err());
        out.reductions.as_mut().unwrap().pop();
        assert!(unrotate_stage_output(&mut out, 12).is_err());
        assert_eq!(out.argmax_tokens, initial);
        assert_eq!(out.features.as_ref().unwrap().bytes().as_ptr(), ptr);
        out.features = None;
        out.reductions = None;
        out.full_logits.as_mut().unwrap()[1].clear();
        unrotate_stage_output(&mut out, 12).unwrap();
        assert!(out.full_logits.as_ref().unwrap()[13].is_empty());
        assert_eq!(out.argmax_tokens[13], 13);
    }
}
