//! Ordered buffer moves run on the CUDA compute stream. Fill copies run on a
//! separate stream and use completion events to order conflicting accesses.

use super::EncodeFailure;
use crate::api::CallError;
use crate::backends::cuda_buffer;
use crate::completion::{Committed, DeviceCompletion};
use crate::storage::Allocation;
use seismic_cuda::direct::{DirectBatch, DirectSubmission};
use seismic_cuda::NativeStream;
use seismic_native_target::errors::ExecutionError;
use std::sync::Arc;

fn commit_batch(batch: DirectBatch) -> Result<Committed, EncodeFailure> {
    batch
        .commit()
        .map(Committed::Cuda)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))
}

/// Encode ordered moves on the compute stream after any conflicting fills.
/// Only an unissued batch can be retried. A lost fence closes all domains.
///
/// For [`super::moves::MoveSubmitMode::IfUnheld`] (`Slots::adopt` Phase 2
/// copies), atomically checks inside `device.native.order` via non-blocking
/// [`seismic_cuda::Device::try_drain_host_gated_flights`] that no host-gated
/// `WAIT_VALUE_32` flight is active before enqueueing `MoveStep::Copy` (so
/// `AdoptFence` is never trapped behind a parked host gate, while preserving
/// strict lock order `device.native.order < StackGrowth::memory_gate`).
/// Ordinary table repoints (`MoveSubmitMode::Normal`, `NoHeldWait`) enqueue
/// asynchronously without touching `memory_gate`.
///
/// # Panics
/// Where issuing failed after a step was issued (`super::moves::submit`).
pub(super) fn encode_moves_with(
    device: &seismic_cuda::Device,
    after: &[Arc<dyn DeviceCompletion>],
    steps: &[super::moves::MoveStep<'_>],
    mode: super::moves::MoveSubmitMode,
    address: impl Fn(&Arc<Allocation>, u64) -> u64,
) -> Result<Option<Committed>, ExecutionError> {
    use super::moves::{MoveStep, MoveSubmitMode};
    let _no_host_gated = match mode {
        MoveSubmitMode::IfUnheld => match device.try_drain_host_gated_flights()? {
            Some(guard) => Some(guard),
            None => return Ok(None),
        },
        MoveSubmitMode::Normal | MoveSubmitMode::NoHeldWait => None,
    };
    let mut batch = DirectBatch::unobserved(device, NativeStream::Compute)?;
    follow_fences(&mut batch, after)?;
    for (index, step) in steps.iter().enumerate() {
        let issued = match *step {
            MoveStep::Copy {
                source,
                source_offset,
                destination,
                destination_offset,
                bytes,
            } => batch.copy(
                address(destination, destination_offset),
                address(source, source_offset),
                bytes,
            ),
            MoveStep::Word {
                destination,
                offset,
                value,
            } => batch.write_u64(address(destination, offset), value),
        };
        if let Err(error) = issued {
            // Drain the issued prefix before reporting a broken atomic move.
            // On loss, the caller must quarantine *all* affected domains.
            let drained = batch.abandon().and_then(|prefix| match prefix {
                Some(submission) => submission.finish(),
                None => Ok(()),
            });
            if let Err(completion) = drained {
                if completion.is_unfenced() {
                    return Err(ExecutionError::IssueAndCompletionFailed {
                        issue: Box::new(error),
                        completion: Box::new(completion),
                    });
                }
            }
            assert!(index == 0, "invariant violated: ordered moves failed after {index} of them were issued: {error}");
            return Err(error);
        }
    }
    let committed = match batch.commit() {
        Ok(submission) => submission,
        Err(error) if error.is_unfenced() => return Err(error),
        Err(error) => panic!(
            "invariant violated: ordered moves were issued but their end was not recorded: {error}"
        ),
    };
    Ok(Some(Committed::Cuda(committed)))
}

/// Encode a batch of host-to-device (`cuMemcpyHtoDAsync`) and device-to-device
/// (`cuMemcpyDtoDAsync`) byte copies on `NativeStream::Fill`, after `after`
/// (cross-queue fences from `Allocation::queue_order`), ending with
/// `cuEventRecord` (`DirectBatch::commit`) so subsequent compute work reading
/// the written allocations waits via `DirectBatch::follow` (`cuStreamWaitEvent`).
pub(super) fn encode_fill_copies(
    device: &seismic_cuda::Device,
    after: &[Arc<dyn DeviceCompletion>],
    runs: &[super::FillCopyRun<'_>],
) -> Result<Committed, EncodeFailure> {
    enum CheckedCopy {
        Upload {
            source: *const u8,
            destination: u64,
            bytes: u64,
        },
        Within {
            source: u64,
            destination: u64,
            bytes: u64,
        },
    }
    let refused = |why: &str| {
        EncodeFailure::uncommitted(CallError::Execution(ExecutionError::SubmissionFailed(
            why.into(),
        )))
    };
    let mut checked = Vec::with_capacity(runs.len());
    for run in runs {
        if run.bytes == 0 {
            continue;
        }
        let src_buf = cuda_buffer(run.source.allocation());
        let dst_buf = cuda_buffer(run.destination.allocation());
        let src_off = run.source.byte_offset() + run.source_offset;
        let dst_off = run.destination.byte_offset() + run.destination_offset;
        let dst_ptr = dst_buf.pointer() + dst_off;
        let src_host = run.source.allocation().storage().host_address();
        let dst_host = run.destination.allocation().storage().host_address();
        match (src_host, dst_host) {
            (Some(mapped), None) => {
                let offset = usize::try_from(src_off)
                    .map_err(|_| refused("fill copy source offset exceeds host address space"))?;
                // SAFETY: `src_off + run.bytes <= source.byte_len()` was verified by the caller.
                let source = unsafe { mapped.as_ptr().add(offset) };
                checked.push(CheckedCopy::Upload {
                    source,
                    destination: dst_ptr,
                    bytes: run.bytes,
                });
            }
            (None, None) => {
                checked.push(CheckedCopy::Within {
                    source: src_buf.pointer() + src_off,
                    destination: dst_ptr,
                    bytes: run.bytes,
                });
            }
            (_, Some(_)) => {
                return Err(refused("fill DMA destination must be device memory"));
            }
        }
    }
    let mut batch = DirectBatch::unobserved(device, NativeStream::Fill)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    follow_fences(&mut batch, after)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    for step in checked {
        let issued = match step {
            // SAFETY: caller retains every source and destination allocation until completion.
            CheckedCopy::Upload {
                source,
                destination,
                bytes,
            } => unsafe { batch.upload(destination, source, bytes) },
            CheckedCopy::Within {
                source,
                destination,
                bytes,
            } => batch.copy(destination, source, bytes),
        };
        if let Err(error) = issued {
            let error = CallError::Execution(error);
            return Err(match batch.abandon() {
                Ok(fenced) => EncodeFailure {
                    error,
                    committed: fenced.map(Committed::Cuda),
                },
                Err(completion) => EncodeFailure::uncommitted(error.with_completion(completion)),
            });
        }
    }
    commit_batch(batch)
}

/// Queue waits on `batch` for every prior native submission in `after`.
fn follow_fences(
    batch: &mut DirectBatch,
    after: &[Arc<dyn DeviceCompletion>],
) -> Result<(), ExecutionError> {
    for fence in after {
        batch.follow(cuda_submission(fence.as_ref()))?;
    }
    Ok(())
}

/// A native queue fence's CUDA submission.
fn cuda_submission(fence: &dyn DeviceCompletion) -> &DirectSubmission {
    let route = fence
        .native()
        .expect("a native queue's fence is native work");
    let Committed::Cuda(submission) = route.committed() else {
        unreachable!("one device's native work is of its backend");
    };
    submission
}
