//! Timed replays of a single ordered F32 reduction cohort.
use crate::{
    CollectiveError, CollectiveWirePrecision, CudaCollectiveGroup, FailedRankDisposition,
    ReduceWriteMode,
};
use seismic_cuda::peer::{PeerDeviceBuffer, PeerGraph, PeerGraphExec};
use std::time::Instant;

struct Buffers {
    src: PeerDeviceBuffer,
    dst: PeerDeviceBuffer,
}

struct Replay {
    exec: PeerGraphExec,
    slots: Vec<Buffers>,
}

/// Results belong to this ordered sequence and the prepared physical layout.
/// Compilation, input poisoning and output verification are outside the timer.
pub fn measure_whole_step(
    group: &mut CudaCollectiveGroup,
    sequence: &[(usize, ReduceWriteMode)],
) -> Result<Option<(bool, [f64; 3])>, CollectiveError> {
    if !group.supports_whole_step_graph()
        || group.wire_precision() != CollectiveWirePrecision::ExactF32
        || sequence.is_empty()
    {
        return Ok(None);
    }
    let width = sequence.iter().map(|x| x.0).max().expect("nonempty cohort");
    if sequence
        .iter()
        .any(|(bytes, _)| *bytes == 0 || !bytes.is_multiple_of(4))
    {
        return Err(CollectiveError::InvalidShape(
            "expected positive F32 payloads".into(),
        ));
    }
    // Only a capacity refusal before any graph is issued leaves the
    // selected stream plan eligible. Timing and validation errors propagate.
    let (scratch, ranks) = match capture(group, sequence, width) {
        Ok(Some(backing)) => backing,
        Ok(None) => return Ok(None),
        Err(CollectiveError::Driver(err)) if err.is_capacity_refusal() => return Ok(None),
        Err(err) => return Err(err),
    };
    // SAFETY: this fresh allocation is used only by synchronous host copies.
    let data = unsafe {
        scratch.host_ptr().write_bytes(0, width);
        std::slice::from_raw_parts_mut(scratch.host_ptr(), width)
    };
    let p2p = group.whole_step_uses_p2p();
    let order = group.issue_order();
    let mut samples = [0.0; 3];
    // Rotate both nonzero partials. The offset is halfway between odd
    // and even F16 values and below half a BF16 ulp throughout [1, 2).
    // Each precision and residual mode produces a distinct exact result.
    for trial in 0..=samples.len() {
        for (rank, replay) in ranks.iter().enumerate() {
            let ctx = group.context(rank);
            for (ordinal, (slot, &(bytes, mode))) in replay.slots.iter().zip(sequence).enumerate() {
                let primary = ordinal % ranks.len();
                let value = if rank == primary {
                    base(ordinal, trial)
                } else if rank == (primary + 1) % ranks.len() {
                    3.0 / 2048.0
                } else {
                    0.0
                };
                fill(&mut data[..bytes], value);
                ctx.upload_sync(slot.src.device_ptr(), &data[..bytes])?;
                fill(
                    &mut data[..bytes],
                    if mode.is_overwrite() { f32::NAN } else { -1.0 },
                );
                ctx.upload_sync(slot.dst.device_ptr(), &data[..bytes])?;
            }
        }
        let start = Instant::now();
        let gate = group.prepare_whole_step(sequence.len(), width)?;
        // Match production launch ordering across overlapping communicators.
        let admission = order.acquire();
        let mut failed = None;
        for (rank, replay) in ranks.iter().enumerate() {
            if let Err((err, submitted)) = replay.exec.launch_tracked(group.stream(rank)) {
                // Only the unsubmitted suffix may be impersonated. Post-enqueue
                // fence failure still leaves a real launched rank to drain.
                group
                    .abort_partial_launch(
                        &gate,
                        rank + usize::from(submitted),
                        FailedRankDisposition::NotSubmitted,
                    )
                    .expect("active probe gate");
                failed = Some(err);
                break;
            }
        }
        if failed.is_none() {
            group.commit_all_launched(&gate).expect("active probe gate");
        }
        drop(admission);
        let mut drained = true;
        for rank in 0..ranks.len() {
            if let Err(err) = group.context(rank).stream_synchronize(group.stream(rank)) {
                drained = false;
                failed.get_or_insert(err);
            }
        }
        if !drained {
            // Never free graph operands still referenced by an unfenced rank.
            std::mem::forget(ranks);
            group.finish_whole_step(gate, false)?;
            return Err(failed.expect("failed drain").into());
        }
        group.finish_whole_step(gate, true)?;
        let elapsed = start.elapsed().as_secs_f64();
        if let Some(err) = failed {
            return Err(err.into());
        }
        if !elapsed.is_finite() || elapsed <= 0.0 {
            return Err(CollectiveError::Backend(
                "invalid graph replay duration".into(),
            ));
        }
        if trial > 0 {
            samples[trial - 1] = elapsed;
        }
        for (rank, replay) in ranks.iter().enumerate() {
            for (ordinal, (slot, &(bytes, mode))) in replay.slots.iter().zip(sequence).enumerate() {
                group
                    .context(rank)
                    .download_sync(slot.dst.device_ptr(), &mut data[..bytes])?;
                let delta = match mode.rounding() {
                    None => 3.0 / 2048.0,
                    Some(crate::ReduceRounding::Bf16) => 0.0,
                    Some(crate::ReduceRounding::F16) => 4.0 / 2048.0,
                };
                let expected =
                    base(ordinal, trial) + delta - if mode.is_overwrite() { 0.0 } else { 1.0 };
                if data[..bytes]
                    .chunks_exact(4)
                    .any(|word| word != expected.to_ne_bytes())
                {
                    return Err(CollectiveError::Backend(format!(
                        "graph probe mismatch at rank {rank}, barrier {ordinal}, trial {trial}"
                    )));
                }
            }
        }
    }
    Ok(Some((p2p, samples)))
}

fn capture(
    group: &mut CudaCollectiveGroup,
    sequence: &[(usize, ReduceWriteMode)],
    width: usize,
) -> Result<Option<(seismic_cuda::peer::PortableMapped, Vec<Replay>)>, CollectiveError> {
    let scratch = group.context(0).alloc_portable_mapped(width)?;
    let setup = group.prepare_whole_step(sequence.len(), width)?;
    let captured = (|| -> Result<Option<Vec<Replay>>, CollectiveError> {
        let mut ranks = Vec::with_capacity(group.ranks());
        for rank in 0..group.ranks() {
            let ctx = group.context(rank);
            let mut graph = PeerGraph::new(ctx)?;
            let mut slots = Vec::with_capacity(sequence.len());
            // SAFETY: the gate is pinned in this exclusive group throughout replay.
            unsafe {
                group
                    .start_gate_wait_op(rank)?
                    .add_to_peer_graph(&mut graph)?;
            }
            for (ordinal, &(bytes, mode)) in sequence.iter().enumerate() {
                let src = ctx.alloc_device(bytes)?;
                let dst = ctx.alloc_device(bytes)?;
                if !src.device_ptr().is_multiple_of(16) || !dst.device_ptr().is_multiple_of(16) {
                    return Err(CollectiveError::InvalidShape(
                        "unaligned whole-step probe".into(),
                    ));
                }
                let ops = group.barrier_all_reduce_ops(
                    rank,
                    ordinal,
                    bytes / 4,
                    src.device_ptr(),
                    dst.device_ptr(),
                    mode,
                )?;
                if ops.len() > 1 && !ctx.supports_graph_batch_mem_op() {
                    return Ok(None);
                }
                for op in ops {
                    // SAFETY: slots stay live through every graph retirement.
                    unsafe {
                        op.add_to_peer_graph(&mut graph)?;
                    }
                }
                slots.push(Buffers { src, dst });
            }
            ranks.push(Replay {
                exec: graph.instantiate()?,
                slots,
            });
        }
        Ok(Some(ranks))
    })();
    group.finish_whole_step(setup, true)?;
    Ok(captured?.map(|ranks| (scratch, ranks)))
}

fn base(ordinal: usize, trial: usize) -> f32 {
    1.0 + ((ordinal % 32) * 4 + trial) as f32 / 128.0
}

fn fill(bytes: &mut [u8], value: f32) {
    for word in bytes.chunks_exact_mut(4) {
        word.copy_from_slice(&value.to_ne_bytes());
    }
}
