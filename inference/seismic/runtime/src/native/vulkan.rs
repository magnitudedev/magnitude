//! Ordered Vulkan moves and fill copies. Typed compute submissions and their
//! measured traces are issued by `execution::dispatch`.

use super::EncodeFailure;
use crate::api::CallError;
use crate::completion::{Committed, VulkanWait};
use seismic_native_target::errors::ExecutionError;
use seismic_vulkan::direct::{DirectBatch, DirectSubmission, Unmeasured};
use std::sync::{Arc, Mutex};

/// Lazily-created side-queue transfer queue used by `submit_fill_copies` on
/// Vulkan devices that expose a distinct `side_family`.
pub(crate) struct VulkanFillQueue {
    queue: Arc<seismic_vulkan::transfer::TransferQueue>,
    next: std::sync::atomic::AtomicU64,
}

/// Collect GPU-side `(semaphore, value, owner)` waits from cross-queue
/// allocation fences (`after`) and explicit transfer handles
/// (`after_transfers`), deduplicating to the maximum value per semaphore. Any
/// fence that is not backed by a GPU-submitted Vulkan timeline (or is still
/// held behind a host gate) is waited on the host so we never emit a "wait
/// before signal".
pub(crate) fn collect_device_waits(
    device_id: u64,
    after: &[Arc<dyn crate::completion::DeviceCompletion>],
    after_transfers: &[super::transfer::TransferSync],
) -> Result<Vec<VulkanWait>, ExecutionError> {
    let mut waits: Vec<VulkanWait> = Vec::new();
    let mut push_wait = |semaphore: seismic_vulkan::vk::Semaphore,
                         value: u64,
                         owner: Option<Arc<dyn std::any::Any + Send + Sync>>| {
        if let Some((_, highest, retained)) = waits.iter_mut().find(|wait| wait.0 == semaphore) {
            *highest = (*highest).max(value);
            if retained.is_none() {
                *retained = owner;
            }
        } else {
            waits.push((semaphore, value, owner));
        }
    };
    for fence in after {
        if fence.completed()? {
            continue;
        }
        if let Some((semaphore, value, owner)) = fence.ready_vulkan_wait() {
            push_wait(semaphore, value, owner);
        } else {
            fence.ended()?;
        }
    }
    for sync in after_transfers {
        if sync.id().device_id != device_id {
            return Err(ExecutionError::SubmissionFailed(format!(
                "transfer sync {:?} belongs to device {}, not Vulkan device {device_id}",
                sync.id(),
                sync.id().device_id,
            )));
        }
        let Some((semaphore, value, owner)) = sync.vulkan_wait() else {
            return Err(ExecutionError::SubmissionFailed(format!(
                "transfer sync {:?} is not backed by a Vulkan timeline semaphore",
                sync.id(),
            )));
        };
        push_wait(semaphore, value, Some(owner));
    }
    Ok(waits)
}

/// A copy on the compute queue or a timeline point on the dedicated
/// transfer queue. The completion owns the queue until the point retires.
pub(crate) enum VulkanSubmission {
    Compute(DirectSubmission<Unmeasured>),
    Fill {
        producer: Arc<VulkanFillQueue>,
        value: u64,
    },
}

pub(crate) fn attach_waits<T: seismic_vulkan::direct::Timing>(
    batch: &mut DirectBatch<T>,
    waits: Vec<VulkanWait>,
) {
    for (semaphore, value, owner) in waits {
        match owner {
            Some(keep) => batch.wait_device_semaphore_owned(semaphore, value, keep),
            None => batch.wait_device_semaphore(semaphore, value),
        }
    }
}

/// Encode ordered moves (`super::moves`) as one queue submission of
/// copies and word writes (`DirectBatch::transfer`), which the queue runs
/// after every earlier submission and any fill copies in `after`, with
/// explicit host-gate handling ([`super::moves::MoveSubmitMode`]): refused,
/// nothing submitted, where a step is refused or the submission fails.
pub(super) fn encode_moves_with(
    device: &seismic_vulkan::Device,
    device_id: u64,
    after: &[Arc<dyn crate::completion::DeviceCompletion>],
    steps: &[super::moves::MoveStep<'_>],
    mode: super::moves::MoveSubmitMode,
) -> Result<Option<Committed>, ExecutionError> {
    use super::moves::{MoveStep, MoveSubmitMode};
    use crate::backends::vulkan_transfer_end;
    let (mut copies, mut words) = (Vec::new(), Vec::new());
    for step in steps {
        match *step {
            MoveStep::Copy {
                source,
                source_offset,
                destination,
                destination_offset,
                bytes,
            } => copies.push((
                vulkan_transfer_end(source, source_offset),
                vulkan_transfer_end(destination, destination_offset),
                bytes,
            )),
            MoveStep::Word {
                destination,
                offset,
                value,
            } => words.push((vulkan_transfer_end(destination, offset), value)),
        }
    }
    let device_waits = collect_device_waits(device_id, after, &[])?;
    let mut batch = match mode {
        MoveSubmitMode::Normal => DirectBatch::unmeasured(device)?,
        MoveSubmitMode::IfUnheld => match DirectBatch::unmeasured_if_unheld(device)? {
            Some(batch) => batch,
            None => return Ok(None),
        },
        MoveSubmitMode::NoHeldWait => DirectBatch::unmeasured_without_held_wait(device)?,
    };
    attach_waits(&mut batch, device_waits);
    batch.transfer(&copies, &words)?;
    let submission = match mode {
        MoveSubmitMode::Normal | MoveSubmitMode::NoHeldWait => batch.commit()?,
        MoveSubmitMode::IfUnheld => match batch.commit_if_unheld()? {
            Some(submission) => submission,
            None => return Ok(None),
        },
    };
    Ok(Some(Committed::Vulkan(VulkanSubmission::Compute(submission))))
}

/// Encode a batch of byte copies on Vulkan: on `side_family` via
/// `TransferQueue::copy_after` when the device exposes a side queue (waiting
/// on compute readers in `after` at `TRANSFER` so no slot is overwritten until
/// the final reader retires, and retaining its timeline semaphore for GPU
/// waits), or on the compute queue via `DirectBatch::transfer` on
/// single-queue Vulkan devices.
pub(super) fn encode_fill_copies(
    device: &seismic_vulkan::Device,
    fill_queue_slot: &Mutex<Option<Arc<VulkanFillQueue>>>,
    device_id: u64,
    after: &[Arc<dyn crate::completion::DeviceCompletion>],
    runs: &[super::FillCopyRun<'_>],
) -> Result<Committed, EncodeFailure> {
    use crate::backends::vulkan_transfer_end;
    let device_waits = collect_device_waits(device_id, after, &[])
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    if !device.has_side_queue() {
        let copies = runs
            .iter()
            .filter(|run| run.bytes > 0)
            .map(|run| {
                (
                    vulkan_transfer_end(
                        run.source.allocation(),
                        run.source.byte_offset() + run.source_offset,
                    ),
                    vulkan_transfer_end(
                        run.destination.allocation(),
                        run.destination.byte_offset() + run.destination_offset,
                    ),
                    run.bytes,
                )
            })
            .collect::<Vec<_>>();
        let mut batch = DirectBatch::unmeasured(device)
            .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
        attach_waits(&mut batch, device_waits);
        batch
            .transfer(&copies, &[])
            .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
        let submission = batch
            .commit()
            .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
        return Ok(Committed::Vulkan(VulkanSubmission::Compute(submission)));
    }
    let fill_queue = {
        let mut slot = fill_queue_slot
            .lock()
            .expect("vulkan fill queue lock is never poisoned");
        if let Some(existing) = slot.as_ref() {
            Arc::clone(existing)
        } else {
            let queue = Arc::new(
                seismic_vulkan::transfer::TransferQueue::new(device)
                    .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?,
            );
            let created = Arc::new(VulkanFillQueue {
                queue,
                next: std::sync::atomic::AtomicU64::new(1),
            });
            *slot = Some(Arc::clone(&created));
            created
        }
    };
    let items: Vec<seismic_vulkan::transfer::TransferItem<'_>> = runs
        .iter()
        .map(|run| {
            seismic_vulkan::transfer::TransferItem::Run(seismic_vulkan::transfer::TransferRun {
                source: vulkan_transfer_end(
                    run.source.allocation(),
                    run.source.byte_offset() + run.source_offset,
                ),
                destination: vulkan_transfer_end(
                    run.destination.allocation(),
                    run.destination.byte_offset() + run.destination_offset,
                ),
                bytes: run.bytes,
            })
        })
        .collect();
    let raw_waits: Vec<(seismic_vulkan::vk::Semaphore, u64)> = device_waits
        .iter()
        .map(|(semaphore, value, _)| (*semaphore, *value))
        .collect();
    let wait_owners: Vec<Arc<dyn std::any::Any + Send + Sync>> = device_waits
        .into_iter()
        .filter_map(|(_, _, owner)| owner)
        .collect();
    // Caller holds `device.native.order`, serializing value assignment and
    // submission on `fill_queue` so timeline values are strictly increasing.
    let value = fill_queue.next.load(std::sync::atomic::Ordering::Relaxed);
    let next = value.checked_add(1).expect("Vulkan transfer timeline exhausted");
    fill_queue
        .queue
        .copy_after(&items, value, &raw_waits, wait_owners)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    fill_queue.next.store(next, std::sync::atomic::Ordering::Relaxed);
    Ok(Committed::Vulkan(VulkanSubmission::Fill {
        producer: fill_queue,
        value,
    }))
}

impl VulkanSubmission {
    /// A parked compute batch has no submitted signal. The caller must wait
    /// on the host before issuing anything that depends on it.
    pub(crate) fn ready_timeline_wait(&self) -> Option<VulkanWait> {
        match self {
            Self::Compute(submission) => submission.handed().is_some().then(|| {
                let (semaphore, value) = submission.timeline_wait();
                (semaphore, value, None)
            }),
            Self::Fill { producer, value } => Some((
                producer.queue.semaphore(),
                *value,
                Some(producer.queue.semaphore_owner() as Arc<dyn std::any::Any + Send + Sync>),
            )),
        }
    }

    pub(crate) fn completed(&self) -> Result<bool, ExecutionError> {
        match self {
            Self::Compute(submission) => submission.completed(),
            Self::Fill { producer, value } => producer.queue.reached(*value),
        }
    }

    pub(crate) fn finish(&self) -> Result<(), ExecutionError> {
        match self {
            Self::Compute(submission) => submission.finish(),
            Self::Fill { producer, value } => producer.queue.finish(*value),
        }
    }

    pub(crate) fn device_seconds(&self) -> Result<f64, ExecutionError> {
        Err(ExecutionError::SubmissionFailed(
            "Vulkan transfers are submitted without device timestamps".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_waits_coalesce_in_order_retain_owners_and_drain_host_gates() {
        use crate::completion::DeviceCompletion;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct Fence {
            signal: Option<VulkanWait>,
            waited: Arc<AtomicBool>,
        }

        impl DeviceCompletion for Fence {
            fn completed(&self) -> Result<bool, ExecutionError> {
                Ok(false)
            }
            fn ended(&self) -> Result<(), ExecutionError> {
                assert!(self.signal.is_none(), "submitted signal must stay on the GPU");
                self.waited.store(true, Ordering::Release);
                Ok(())
            }
            fn ready_vulkan_wait(&self) -> Option<VulkanWait> {
                self.signal.clone()
            }
        }

        let owner = Arc::new(());
        let waited = Arc::new(AtomicBool::new(false));
        let sem = seismic_vulkan::vk::Semaphore::default();
        let fences: Vec<Arc<dyn DeviceCompletion>> = [
            Some((sem, 9, None)),
            Some((
                sem,
                4,
                Some(owner.clone() as Arc<dyn std::any::Any + Send + Sync>),
            )),
            None,
        ]
        .into_iter()
        .map(|signal| {
            Arc::new(Fence {
                signal,
                waited: Arc::clone(&waited),
            }) as Arc<dyn DeviceCompletion>
        })
        .collect();
        let waits = collect_device_waits(42, &fences, &[]).unwrap();
        drop(fences);
        assert_eq!(waits.len(), 1);
        assert_eq!(waits[0].1, 9);
        assert!(waited.load(Ordering::Acquire));
        assert_eq!(Arc::strong_count(&owner), 2);
        drop(waits);
        assert_eq!(Arc::strong_count(&owner), 1);
    }

    #[test]
    fn collect_device_waits_rejects_foreign_and_non_vulkan_sync() {
        let foreign = super::super::transfer::TransferSync::cpu_for_test(99, 1);
        let err = collect_device_waits(42, &[], &[foreign])
            .err()
            .expect("foreign-device sync must be rejected");
        assert!(err.to_string().contains("belongs to device 99"));

        let non_vulkan = super::super::transfer::TransferSync::cpu_for_test(42, 1);
        let err = collect_device_waits(42, &[], &[non_vulkan])
            .err()
            .expect("non-Vulkan sync must be rejected");
        assert!(err
            .to_string()
            .contains("not backed by a Vulkan timeline semaphore"));
    }
}
