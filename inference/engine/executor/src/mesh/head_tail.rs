//! The drafter owns one rank-zero store, independent of the target mesh.
//! A fork of either checkpoint may need its own partial history page.
use super::{Device, FailedRankDisposition, Tensor, classify_launch_error};
use magnitude_state::{OwnedTailRelocation, SequenceState, StoreBindings, StoreCopy};

enum CopyFailure {
    Refused(String),
    Uncertain(String),
}

// Resolve the logical slab views to physical slices. A run can cross a slab
// boundary on one side only, so split on either side and for every KV plane.
fn physical_runs(copy: &StoreCopy) -> Result<Vec<(Tensor, Tensor)>, String> {
    let slab = copy.slab_rows() as usize;
    if slab == 0 || copy.rows() == 0 {
        return Err("empty head tail geometry".into());
    }
    let mut result = Vec::new();
    for plan in copy.copies() {
        let plane = copy.planes().get(plan.plane_index).ok_or("missing head KV plane")?;
        if plan.from.len() != copy.rows() || plan.to.len() != copy.rows() {
            return Err("mismatched head tail row maps".into());
        }
        let mut i = 0;
        while i < plan.from.len() {
            let (src, dst) = (plan.from[i], plan.to[i]);
            let limit = (slab - src % slab).min(slab - dst % slab).min(plan.from.len() - i);
            let mut count = 1;
            while count < limit && plan.from[i + count] == src + count
                && plan.to[i + count] == dst + count
            {
                count += 1;
            }
            let slice = |row: usize| plane.physical_slab_slice(row as u64, (row + count) as u64)
                .map_err(|e| format!("head tail slab slice: {e}"));
            result.push((slice(src)?, slice(dst)?));
            i += count;
        }
    }
    Ok(result)
}

fn copy_tail(device: &Device, copy: &StoreCopy) -> Result<(), CopyFailure> {
    let pairs = physical_runs(copy).map_err(CopyFailure::Refused)?;
    let runs = pairs.iter().map(|(src, dst)| seismic::TransferRun {
        source: src,
        source_offset: 0,
        destination: dst,
        destination_offset: 0,
        bytes: src.byte_len(),
    }).collect::<Vec<_>>();
    let completion = device.submit_fill_copies(&runs).map_err(|error| {
        let message = format!("head tail submit: {error}");
        if error.is_device_lost()
            || matches!(classify_launch_error(&error), FailedRankDisposition::Uncertain)
        {
            CopyFailure::Uncertain(message)
        } else {
            CopyFailure::Refused(message)
        }
    })?;
    completion.wait().map_err(|error| CopyFailure::Uncertain(format!("head tail wait: {error}")))
}

// Some(sequence) is always safe to retry. None means completion could not
// be proven and the caller must quarantine the executor before returning.
#[allow(clippy::result_large_err)]
fn detach_with(
    bindings: &mut StoreBindings,
    mut sequence: SequenceState,
    mut transfer: impl FnMut(&StoreCopy) -> Result<(), CopyFailure>,
) -> Result<SequenceState, (Option<SequenceState>, String)> {
    if !sequence.belongs_to(bindings) {
        return Err((Some(sequence), "sharded drafter head state belongs to another store".into()));
    }
    let demands = sequence.relocation_demands();
    if demands.is_empty() {
        return Ok(sequence);
    }
    if let Err(error) = bindings.provision(&demands, 0) {
        return Err((Some(sequence), format!("provision sharded drafter head state for tail relocation: {error}")));
    }
    // Provisioning can release a previous page owner. Always recheck
    // ownership, and detach siblings one at a time so the last may stay.
    for domain in sequence.blocked_tails() {
        let relocation = OwnedTailRelocation::prepare(sequence, domain)
            .map_err(|(back, error)| (Some(back), format!("prepare sharded head tail: {error}")))?;
        match transfer(relocation.copy()) {
            Ok(()) => {
                let copied = relocation.copy().rows();
                sequence = relocation.commit();
                tracing::info!(position = sequence.position(), copied, ?domain, "mesh-head-tail: detached shared KV page");
            }
            Err(CopyFailure::Refused(error)) => return Err((Some(relocation.abort()), error)),
            Err(CopyFailure::Uncertain(error)) => {
                // Keep the source and destination claims and all physical
                // backing pinned until process teardown. No reuse or retry.
                std::mem::forget(relocation);
                return Err((None, error));
            }
        }
    }
    Ok(sequence)
}

#[allow(clippy::result_large_err)]
pub(super) fn detach(
    bindings: &mut StoreBindings,
    device: &Device,
    sequence: SequenceState,
) -> Result<SequenceState, (Option<SequenceState>, String)> {
    detach_with(bindings, sequence, |copy| copy_tail(device, copy))
}

pub(super) fn detach_group(
    bindings: &mut StoreBindings,
    device: &Device,
    heads: Vec<SequenceState>,
    quarantined: &mut bool,
) -> Result<Vec<SequenceState>, String> {
    // No tentative head advancement or output is published here. A
    // refused group is restored from its worker-owned frozen checkpoints.
    if heads.iter().all(|head| head.belongs_to(bindings) && head.blocked_tails().is_empty()) {
        return Ok(heads);
    }
    let mut result = Vec::with_capacity(heads.len());
    for head in heads {
        match detach(bindings, device, head) {
            Ok(head) => result.push(head),
            Err((back, error)) => {
                *quarantined |= back.is_none();
                return Err(error);
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_state::{
        BankCapacity, CodecSpec, ComponentDescriptor, HistoryDomainId, HistoryDomainLayout,
        HistoryDomainPlan, LayerRef, OwnedAdvanceResolution, OwnedStateAdvance, StateCheckpoint,
        StateStore,
    };
    use seismic::{BackendName, Charges, Contract, DType, Devices, Pool, PoolCharges};

    const DOMAIN: HistoryDomainId = HistoryDomainId(0);
    const HEAD_ROWS: usize = 4488;

    fn advance(seq: SequenceState, rows: usize) -> SequenceState {
        let advance = OwnedStateAdvance::begin(seq, rows).map_err(|(_, e)| e).unwrap();
        let OwnedAdvanceResolution::Committed(seq) =
            advance.commit_all().map_err(|(_, e)| e).unwrap() else { panic!("unexpected abort") };
        seq
    }

    fn tail(seq: &SequenceState) -> (usize, usize) {
        let (start, count) = *seq.history_ranges(DOMAIN).last().unwrap();
        let rows = HEAD_ROWS % 256;
        assert!(count >= rows);
        (start + count - rows, start + count)
    }

    // The tensor host API canonicalizes F32 NaNs. Arbitrary byte ramps
    // include signaling/quiet NaNs. Use distinct, exactly representable
    // finite values, preserving a strict byte-for-byte comparison.
    fn test_payload(plane: usize, nbytes: u64) -> Vec<u8> {
        assert_eq!(nbytes % 4, 0);
        (0..nbytes / 4).flat_map(|i| {
            let value = 1 + plane as u64 * 65536 + i;
            assert!(value < (1 << 24));
            (value as f32).to_le_bytes()
        }).collect()
    }

    // CPU uses the same physical slab API and completion fence. Give each
    // plane distinct data on the exact non-aligned head boundary seen in
    // the four-document trace, then let the leader continue the old page.
    fn shared() -> (Device, StoreBindings, StateCheckpoint, SequenceState) {
        let catalog = Devices::discover(&[]).unwrap();
        let (device, _tally) = seismic::testing::open_backend_tallied(
            &catalog, BackendName::Cpu, Default::default(),
        ).unwrap();
        let charges = Charges::tally(&device);
        let pool = Pool::open(&PoolCharges::one(&charges), Contract::DeviceOnly, 65536, 65536).unwrap();
        let component = ComponentDescriptor::new(
            LayerRef::Head(0), CodecSpec::dense(DType::F32, 4, 4), 1,
        ).unwrap();
        let (_, mut bindings) = StateStore::new(
            &charges, pool, 8192, HEAD_ROWS,
            vec![HistoryDomainPlan {
                layout: HistoryDomainLayout::Token { components: vec![component] },
                logical_rows: 8192,
            }],
            Vec::new(), BankCapacity { active: 5, in_flight: 5, retained: 1 },
        ).unwrap();
        assert_eq!(bindings.history_page_rows(DOMAIN), 256);
        let seq = bindings.create().unwrap();
        bindings.provision(&seq.demands(HEAD_ROWS), 1).unwrap();
        let seq = advance(seq, HEAD_ROWS);
        let (first, end) = tail(&seq);
        let planes = bindings.history_planes().unwrap();
        assert!(planes.len() >= 2);
        for (i, plane) in planes.iter().enumerate() {
            let mut view = plane.buffer.physical_slab_slice(first as u64, end as u64).unwrap();
            let bytes = test_payload(i,view.byte_len());
            view.write_from_host(&bytes).unwrap();
        }
        let checkpoint = seq.checkpoint();
        drop(seq);
        let leader = advance(checkpoint.fork(), 1);
        (device, bindings, checkpoint, leader)
    }

    fn assert_copy(store: &StoreBindings, seq: &SequenceState) {
        assert_eq!(seq.position(), HEAD_ROWS);
        let (first, end) = tail(seq);
        for (i, plane) in store.history_planes().unwrap().iter().enumerate() {
            let view = plane.buffer.physical_slab_slice(first as u64, end as u64).unwrap();
            let bytes = test_payload(i,view.byte_len());
            assert_eq!(view.read_to_host().unwrap(), bytes);
        }
    }

    #[test]
    fn mesh_r27_single_head_refusal_restores_then_retry_copies_every_plane() {
        let (device, mut store, checkpoint, leader) = shared();
        let Err((seq, _)) = OwnedStateAdvance::begin(checkpoint.fork(), 1) else {
            panic!("the follower must be blocked before copy-on-write")
        };
        let old = seq.history_ranges(DOMAIN);
        let Err((Some(seq), _)) = detach_with(&mut store, seq, |_| {
            Err(CopyFailure::Refused("injected pre-submit refusal".into()))
        }) else { panic!("refusal must return the live head") };
        assert_eq!(seq.history_ranges(DOMAIN), old);
        assert_copy(&store, &seq);
        let detached = detach(&mut store, &device, seq).map_err(|(_, e)| e).unwrap();
        assert_ne!(detached.history_ranges(DOMAIN), old);
        assert!(detached.blocked_tails().is_empty());
        assert_copy(&store, &detached);
        let private = detached.history_ranges(DOMAIN);
        let same = detach_with(&mut store, detached, |_| panic!("private tail copied twice"))
            .map_err(|(_, e)| e).unwrap();
        assert_eq!(same.history_ranges(DOMAIN), private);
        assert_eq!(advance(same, 2).position(), HEAD_ROWS + 2);
        assert_eq!(leader.position(), HEAD_ROWS + 1);
        assert_eq!(checkpoint.history_ranges(DOMAIN), old);
    }

    #[test]
    fn mesh_r27_group_head_three_followers_extend_distinct_private_pages() {
        let (device, mut store, checkpoint, leader) = shared();
        let heads = (0..3).map(|_| checkpoint.fork()).collect::<Vec<_>>();
        let mut quarantined = false;
        let ready = detach_group(&mut store, &device, heads, &mut quarantined).unwrap();
        assert!(!quarantined);
        let mut ends = std::collections::BTreeSet::from([tail(&checkpoint.fork()).1]);
        let mut pending = Vec::new();
        for seq in ready {
            assert!(seq.blocked_tails().is_empty());
            assert_copy(&store, &seq);
            assert!(ends.insert(tail(&seq).1));
            pending.push(OwnedStateAdvance::begin_rows(seq, 1, 2, 0).map_err(|(_, e)| e).unwrap());
        }
        assert_eq!(ends.len(), 4);
        for advance in pending {
            let OwnedAdvanceResolution::Committed(seq) =
                advance.commit(1).map_err(|(_, e)| e).unwrap() else { panic!("unexpected abort") };
            assert_eq!(seq.position(), HEAD_ROWS + 1);
        }
        assert_eq!(leader.position(), HEAD_ROWS + 1);
        assert_copy(&store, &checkpoint.fork());
    }
}
