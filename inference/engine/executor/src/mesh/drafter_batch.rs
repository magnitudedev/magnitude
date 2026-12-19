//! Rank-zero, independent-history MTP. One graph per group, with one
//! multi-slot projection and selection at each dependent draft depth.
use super::{MESH_WIDTH, ShardedDrafterRuntime, ShardedMeshExecutor, mesh_mtp_enabled};
use crate::programs::{HeadSelected, ProgramSubmission, native_head::head_admits_launch};
use crate::{DraftForm, HeadFeatures, HeadPhase, Operation, Outcome, PlannedMethod, Selected};
use magnitude_family_contracts::ModelDefinition;
use magnitude_state::{OwnedAdvanceResolution, OwnedStateAdvance, SequenceState, TentativeAdvance};

impl ShardedMeshExecutor {
    /// The caller retains frozen checkpoints and transfers the only live
    /// sequence per lane. Publish the returned states as a group. On refusal
    /// the caller can restore from its checkpoints once these states drop.
    /// An uncertain device completion disables retries.
    #[inline(never)]
    pub fn step_drafter_batch(
        &mut self,
        heads: Vec<SequenceState>,
        operations: &[&Operation],
    ) -> Result<Vec<(SequenceState, Outcome)>, String> {
        if self.quarantined || !mesh_mtp_enabled() || self.ranks.len() != 2
            || !(2..=MESH_WIDTH).contains(&heads.len()) || heads.len() != operations.len()
            || !matches!(self.drafter_method(), PlannedMethod::Mtp { .. })
        {
            return Err("sharded MTP head group unavailable or invalid".into());
        }
        self.ensure_drafter_bound()?;
        let rank = &mut self.ranks[0];
        let drafter = rank.drafter.as_mut().ok_or("missing rank-zero MTP head")?;
        drafter.step_group(
            &rank.definition, rank.load_plan.head_has_bank(), heads, operations,
            &mut self.quarantined,
        )
    }
}

impl ShardedDrafterRuntime {
    #[inline(never)]
    fn step_group(
        &mut self,
        definition: &ModelDefinition,
        banked: bool,
        heads: Vec<SequenceState>,
        operations: &[&Operation],
        quarantined: &mut bool,
    ) -> Result<Vec<(SequenceState, Outcome)>, String> {
        let count = heads.len();
        let mut widths = Vec::with_capacity(count);
        let mut conditioning = Vec::with_capacity(count);
        let mut entries = 0usize;
        for (i, (seq, &op)) in heads.iter().zip(operations).enumerate() {
            op.validate().map_err(|e| format!("MTP head lane {i}: {e}"))?;
            let Operation::Head {
                form: DraftForm::Chained,
                phase: HeadPhase::Generation,
                conditioning: HeadFeatures::Host(features),
                proposals, position, tokens, ..
            } = op else {
                return Err("MTP head group requires host-conditioned chained generation".into());
            };
            if proposals.is_empty() || tokens.is_empty() || seq.position() != *position
                || !seq.belongs_to(&self.head_store)
                || operations[..i].iter().any(|prior| prior.request() == op.request())
            {
                return Err(format!("MTP head lane {i} has invalid identity, position or width"));
            }
            entries = entries.checked_add(tokens.len()).ok_or("MTP head entry overflow")?;
            widths.push(proposals.len());
            conditioning.push(features.clone());
        }
        let steps = widths.iter().copied().max().ok_or("empty MTP head group")?;
        if !head_admits_launch(self.limits, self.method.draft_rows(), banked, count, entries, steps) {
            return Err(format!("MTP head class not admitted: {count} slots, {entries} rows, K={steps}"));
        }
        // One sibling may already have extended the common page. Detach
        // all blocked tails before computing growth or starting advances.
        let heads = super::head_tail::detach_group(
            &mut self.head_bindings, &self.charges.device(), heads, quarantined,
        )?;
        let demands = heads.iter().zip(operations)
            .flat_map(|(seq, op)| seq.demands(op.row_count())).collect::<Vec<_>>();
        // Provision all real writes before deriving slot destinations.
        // build_head_slot pads shorter chains with destination -1, so neither
        // their padding nor graph-class padding consumes any history.
        self.head_bindings.provision(&demands, count)
            .map_err(|e| format!("MTP head group state: {e}"))?;
        let mut advances = Vec::with_capacity(count);
        let mut slots = Vec::with_capacity(count);
        for (seq, &op) in heads.into_iter().zip(operations) {
            let Operation::Head { position, tokens, proposals, .. } = op else {
                return Err("unexpected non-head operation in MTP group".into());
            };
            let advance = OwnedStateAdvance::begin_rows(
                seq, op.committed_rows(), op.acceptable_rows(), op.front_rows(),
            ).map_err(|(_, e)| format!("MTP head group advance: {e}"))?;
            let tentative = TentativeAdvance::Accepted(advance);
            let rows = tokens.len().checked_add(steps - 1).ok_or("MTP head row overflow")?;
            let coordinates = (0..rows).map(|j| {
                let p = position.checked_add(j).and_then(|v| i32::try_from(v).ok())
                    .ok_or("MTP head coordinate overflow")?;
                Ok::<_, &str>([p, p, p, 0])
            }).collect::<Result<Vec<_>, _>>()?;
            slots.push(crate::domain::head::build_head_slot(
                &self.head_store, tokens, proposals, &tentative, steps, &coordinates,
            )?);
            advances.push(tentative);
        }
        let batch = crate::batching::ValidatedHeadBatch::from_slots(
            &slots,
            definition.decoder.active_vocabulary() as usize,
            crate::batching::ClassLimits {
                rows: self.limits.max_launch_rows,
                segments: self.head_store.max_span_limit(),
                slots: self.limits.max_launch_slots,
            },
        ).map_err(|e| format!("MTP head slots: {e}"))?;
        let inputs = crate::HeadLaunchInputs::new(
            batch, advances, crate::HeadConditioning::Rows(conditioning), true,
            self.pool.acquire_workspace().map_err(|e| format!("MTP head workspace: {e}"))?,
            self.pool.acquire_output().map_err(|e| format!("MTP head output: {e}"))?,
        );
        let launch = crate::ValidatedHeadLaunch::new(
            inputs, &self.head_store, &self.domain, self.conditioning_bytes,
        ).map_err(|(_, e)| format!("MTP head group validation: {e}"))?;
        let program = self.program.as_mut().ok_or("unbound MTP head")?;
        let submission = crate::HeadProgram::submit(program, launch).map_err(|(e, _)| {
            *quarantined |= e.is_device_lost();
            format!("MTP head group submit: {e}")
        })?;
        let completed = submission.finish().map_err(|e| {
            *quarantined = true;
            format!("MTP head group device completion failed: {e}")
        })?;
        let (core, mut output) = completed.into_parts();
        output.complete_landed_reads().map_err(|e| {
            *quarantined |= e.is_device_lost();
            format!("MTP head group expert reads: {e}")
        })?;
        let crate::HeadState::Owned { advances, .. } = core.into_state() else {
            return Err("MTP head group returned target state".into());
        };
        if advances.len() != count {
            return Err("MTP head group state count mismatch".into());
        }
        let outcomes = read_group_selections(output.selected, &widths)?;
        // Nothing escapes on a partial failure. Each lane publishes only
        // its entry rows; target verification decides which drafts to keep.
        advances.into_iter().zip(operations).zip(outcomes).map(|((advance, op), outcome)| {
            let TentativeAdvance::Accepted(advance) = advance else {
                return Err("unexpected in-flight MTP head successor".into());
            };
            let resolved = advance.commit(op.committed_rows())
                .map_err(|(_, e)| format!("MTP head group commit: {e}"))?;
            match resolved {
                OwnedAdvanceResolution::Committed(seq) => Ok((seq, outcome)),
                _ => Err("MTP head group did not commit its entry".into()),
            }
        }).collect()
    }
}

fn read_group_selections(selected: HeadSelected, widths: &[usize]) -> Result<Vec<Outcome>, String> {
    let HeadSelected::Proposals(selections) = selected else {
        return Err("MTP head group returned no proposal matrix".into());
    };
    let bytes = selections.tokens.tensor().read_to_host()
        .map_err(|e| format!("MTP head group proposal transfer: {e}"))?;
    let selected = crate::domain::in_flight::decode_selected(&bytes)?;
    let confidence = selections.confidence.as_ref().map(|tensor| {
        let bytes = tensor.tensor().read_to_host()
            .map_err(|e| format!("MTP head group confidence transfer: {e}"))?;
        if bytes.len() % 4 != 0 {
            return Err("MTP head group truncated confidence".to_string());
        }
        Ok(bytes.chunks_exact(4).map(|word| {
            f32::from_le_bytes([word[0], word[1], word[2], word[3]])
        }).collect::<Vec<_>>())
    }).transpose()?;
    split_group_selections(&selected, confidence.as_deref(), widths)
}

/// Native head outputs are [step, padded_slot]. Both the lanes beyond
/// actual_slots and each short chain's extra columns are discarded.
fn split_group_selections(
    selected: &[Selected],
    confidence: Option<&[f32]>,
    widths: &[usize],
) -> Result<Vec<Outcome>, String> {
    let slots = magnitude_batching::row_class(widths.len()).ok_or("invalid MTP head slot count")?;
    let steps = widths.iter().copied().max().ok_or("empty MTP head group")?;
    if widths.contains(&0) || slots.checked_mul(steps) != Some(selected.len())
        || confidence.is_some_and(|c| c.len() != selected.len())
    {
        return Err("MTP head group selection layout mismatch".into());
    }
    Ok(widths.iter().enumerate().map(|(lane, &width)| Outcome::Head {
        proposals: (0..width).map(|step| selected[step * slots + lane]).collect(),
        confidence: confidence.map(|values| {
            (0..width).map(|step| values[step * slots + lane]).collect()
        }),
    }).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_r4_mtp_head_five_requests_use_eight_padded_rows() {
        let mut limits = super::super::default_sharded_limits(16);
        limits.max_launch_slots = 5;
        limits.max_drafting_slots = 5;
        limits.max_selected_rows = 16;
        for banked in [false, true] {
            assert!(head_admits_launch(limits, 3, banked, 5, 5, 3));
            assert!(head_admits_launch(limits, 3, banked, 5, 13, 1));
            assert!(!head_admits_launch(limits, 3, banked, 6, 6, 3));
            assert!(!head_admits_launch(limits, 3, banked, 5, 5, 4));
            let mut reduced = limits;
            reduced.max_drafting_slots = 4;
            assert!(!head_admits_launch(reduced, 3, banked, 5, 5, 1));
        }
    }

    #[test]
    fn mesh_r4_mtp_head_splits_padded_mixed_width_proposals_and_confidence() {
        let selected = (0..24).map(|i| Selected::Token(crate::TokenId(i))).collect::<Vec<_>>();
        let confidence = (0..24).map(|i| i as f32).collect::<Vec<_>>();
        let result = split_group_selections(&selected, Some(&confidence), &[3, 1, 3, 1, 3]).unwrap();
        assert_eq!(result.len(), 5);
        assert_eq!(result[1], Outcome::Head {
            proposals: vec![selected[1]], confidence: Some(vec![1.0]),
        });
        assert_eq!(result[4], Outcome::Head {
            proposals: vec![selected[4], selected[12], selected[20]],
            confidence: Some(vec![4.0, 12.0, 20.0]),
        });
        assert!(split_group_selections(&selected[..23], None, &[3; 5]).is_err());
        assert!(split_group_selections(&selected, Some(&confidence[..23]), &[3; 5]).is_err());
        assert!(split_group_selections(&selected, None, &[3, 0, 3, 3, 3]).is_err());
    }
}
