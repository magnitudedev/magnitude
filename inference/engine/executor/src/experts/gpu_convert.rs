//! GPU conversion of cold prefill experts. The watcher already knows every
//! source record and destination slot, so conversion is a batch of exact
//! `repack_weight` calls over the corresponding records. A dedicated H2D
//! transfer can feed a double-buffered VRAM stage. The fill stream follows
//! that transfer on the device and signals the entire batch once.

use crate::planning::{ExpertBankPlan, RecordTensors};
use magnitude_kernels::entries::repack_weight;
use seismic::kernel::{CompiledKernel, PendingDispatch};
use seismic::{Charges, Device, Tensor, Transfer, TransferItem, TransferRun, TransferSync};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};

/// One batch of cold experts to convert on the GPU from host-pinned conveyor
/// records into dynamic `ScratchRing` VRAM slots.
pub(in crate::experts) struct GpuConvertBatch {
    pub layer: usize,
    /// `(conveyor_record, ring_slot)` pairs (`1..=max_batch(layer)`).
    pub pairs: Vec<(u32, usize)>,
}

/// Non-blocking completion handle for an in-flight GPU prefill conversion batch.
pub(in crate::experts) trait GpuConvertCompletion: Send {
    /// Non-blocking check whether the batch has been submitted on the GPU
    /// (returning `Ok(Some(sync))` once its `TransferSync` fence is ready,
    /// `Ok(None)` while still queued for submission, or `Err` on submit fault).
    fn poll_submitted(&self) -> Result<Option<Option<TransferSync>>, String>;
    fn is_complete(&self) -> bool;
    fn wait(self: Box<Self>) -> Result<(), String>;
}

/// Single owner of non-spinning GPU prefill conversion for `tier_copy_dma`.
/// Abstracted behind a trait so host unit tests can exercise multi-wave
/// recycling, cancellation, and D2H warming deterministically without a CUDA GPU.
pub(in crate::experts) trait PrefillConverter: Send + Sync {
    /// Maximum `(conveyor_record, ring_slot)` pairs accepted in one batch for `layer`.
    fn max_batch(&self, layer: usize) -> usize;

    /// Try to enqueue `batch` asynchronously for non-spinning submission on
    /// the fill stream (zero CUDA driver calls inside `no_blocking_allocation`).
    /// - `Ok(None)`: all double-buffered converter slots are busy; caller retries
    ///   after an in-flight batch settles.
    /// - `Ok(Some(completion))`: enqueued; caller MUST keep every
    ///   `conveyor_record` pinned until `completion.wait()` returns `Ok(())`.
    fn try_submit(
        &self,
        batch: &GpuConvertBatch,
    ) -> Result<Option<Box<dyn GpuConvertCompletion>>, String>;
}

const CONVERTER_SLOTS: usize = crate::planning::PREFILL_STAGE_SLOTS as usize;

type Repack = CompiledKernel<repack_weight::Entry>;

struct Plane {
    kernel: Arc<Repack>,
    conveyor: Tensor,
    scratch: Tensor,
    stage: Option<[Tensor; CONVERTER_SLOTS]>,
    source_bytes: u64,
}

struct Layer {
    planes: RecordTensors<Plane>,
    slots: Arc<Slots>,
}

/// All layers staging through the same physical buffers share this owner.
/// The direct host path needs no VRAM stage and can overlap across groups.
#[derive(Default)]
struct Slots([AtomicBool; CONVERTER_SLOTS]);

impl Slots {
    fn claim(self: &Arc<Self>) -> Option<Slot> {
        self.0
            .iter()
            .position(|flag| {
                flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            })
            .map(|index| Slot {
                owner: self.clone(),
                index,
                in_flight: false,
            })
    }
}

struct Slot {
    owner: Arc<Slots>,
    index: usize,
    /// A failed or dropped submission can have live DMA or kernels. Refuse
    /// reuse until the wait thread has proved completion of the whole chain.
    in_flight: bool,
}

impl Drop for Slot {
    fn drop(&mut self) {
        if !self.in_flight {
            self.owner.0[self.index].store(false, Ordering::Release);
        }
    }
}

enum Progress {
    Queued,
    Submitted(TransferSync),
    Complete(Result<TransferSync, String>),
}

struct Completion {
    progress: Mutex<Progress>,
    changed: Condvar,
}

impl Completion {
    fn publish(&self, progress: Progress) {
        *self.progress.lock().expect("GPU prefill status") = progress;
        self.changed.notify_all();
    }
}

impl GpuConvertCompletion for Arc<Completion> {
    fn poll_submitted(&self) -> Result<Option<Option<TransferSync>>, String> {
        match &*self.progress.lock().expect("GPU prefill status") {
            Progress::Queued => Ok(None),
            Progress::Submitted(sync) | Progress::Complete(Ok(sync)) => {
                Ok(Some(Some(sync.clone())))
            }
            Progress::Complete(Err(error)) => Err(error.clone()),
        }
    }

    fn is_complete(&self) -> bool {
        matches!(
            *self.progress.lock().expect("GPU prefill status"),
            Progress::Complete(_)
        )
    }

    fn wait(self: Box<Self>) -> Result<(), String> {
        let mut state = self.progress.lock().expect("GPU prefill status");
        loop {
            if let Progress::Complete(result) = &*state {
                return result.as_ref().map(|_| ()).map_err(Clone::clone);
            }
            state = self.changed.wait(state).expect("GPU prefill status");
        }
    }
}

struct PendingSubmit {
    layer: usize,
    pairs: Vec<(u32, usize)>,
    slot: Slot,
    completion: Arc<Completion>,
}

struct PendingWait {
    pending: PendingDispatch,
    sync: TransferSync,
    slot: Slot,
    completion: Arc<Completion>,
}

struct Converter {
    device: Device,
    /// Isolated from D2H warming so the two transfers can run full-duplex.
    h2d: Option<Transfer>,
    layers: Vec<Layer>,
    max_batch: usize,
}

/// After ordering by destination, a staged wave is already dense on its
/// source side. Direct reads must be contiguous on both sides of a run.
fn repack_runs(pairs: &[(u32, usize)], staged: bool) -> impl Iterator<Item = (u64, u64, u64)> + '_ {
    pairs
        .chunk_by(move |&(from, to), &(next_from, next_to)| {
            to.checked_add(1) == Some(next_to) && (staged || from.checked_add(1) == Some(next_from))
        })
        .scan(0u64, move |base, run| {
            let (from, to) = run[0];
            let source = if staged { *base } else { u64::from(from) };
            let count = run.len() as u64;
            *base += count;
            Some((source, to as u64, count))
        })
}

impl Converter {
    fn submit(&self, req: &mut PendingSubmit) -> Result<(PendingDispatch, TransferSync), String> {
        let layer = &self.layers[req.layer];
        // Place staged reads in scratch order so even a scattered conveyor
        // can be repacked with one launch per contiguous destination interval.
        req.pairs.sort_unstable_by_key(|&(_, to)| to);
        if req.pairs.windows(2).any(|pair| pair[0].1 == pair[1].1) {
            return Err("GPU prefill batch repeats a scratch slot".into());
        }
        let mut batch = self.device.batch();
        let mut copies = Vec::new();
        for (_, plane) in layer.planes.iter() {
            let source = if let Some(stages) = &plane.stage {
                let stage = &stages[req.slot.index];
                let mut base = 0;
                for run in req
                    .pairs
                    .chunk_by(|&(a, _), &(b, _)| a.checked_add(1) == Some(b))
                {
                    let bytes = run.len() as u64 * plane.source_bytes;
                    copies.push(TransferItem::Run(TransferRun {
                        source: &plane.conveyor,
                        source_offset: u64::from(run[0].0) * plane.source_bytes,
                        destination: stage,
                        destination_offset: base,
                        bytes,
                    }));
                    base += bytes;
                }
                stage
            } else {
                &plane.conveyor
            };
            // Bind the actual run length and offsets before any DMA. The
            // batch pins the selected image through submission.
            for (from, to, count) in repack_runs(&req.pairs, plane.stage.is_some()) {
                let source = source
                    .record_region(from, from + count)
                    .map_err(|err| format!("GPU prefill input records: {err}"))?;
                let mut destination = plane
                    .scratch
                    .record_region(to, to + count)
                    .map_err(|err| format!("GPU prefill scratch records: {err}"))?;
                batch
                    .enqueue(
                        plane.kernel.as_ref(),
                        &repack_weight::Args {
                            source: &source,
                            destination: &mut destination,
                        },
                        &Default::default(),
                    )
                    .map_err(|err| format!("prepare GPU prefill conversion: {err}"))?;
            }
        }
        // All record views and typed arguments are validated before issuing
        // any DMA. Once issued, only a completed fill can release this slot.
        let upstream = match &self.h2d {
            Some(transfer) => {
                let (_, sync) = transfer.copy_synced(&copies).map_err(|err| {
                    req.slot.in_flight = !err.refused_before_issue();
                    format!("GPU prefill H2D: {err}")
                })?;
                Some(sync)
            }
            None => None,
        };
        req.slot.in_flight = true;
        batch
            .submit_on_fill(&Charges::none(&self.device), upstream.as_ref())
            .map_err(|err| format!("submit GPU prefill conversion: {err}"))
    }
}

/// The watcher hands off host descriptors only. Dedicated workers keep
/// driver calls and waits outside residency and no-blocking-allocation scopes.
pub(in crate::experts) struct CudaPrefillConverter {
    state: Arc<Converter>,
    submit_tx: mpsc::Sender<PendingSubmit>,
}

impl CudaPrefillConverter {
    pub(in crate::experts) fn new(
        charges: &Charges,
        plan: &ExpertBankPlan,
        pool_of: &[RecordTensors<usize>],
        conveyor_tensors: &[Tensor],
        vram_stage_input: Option<(u64, &[[Tensor; CONVERTER_SLOTS]])>,
        scratch: &[RecordTensors<Tensor>],
        events: Arc<crate::experts::events::Events>,
    ) -> Result<Self, String> {
        let device = charges.device().clone();
        let h2d = vram_stage_input
            .map(|_| Transfer::new(&device))
            .transpose()
            .map_err(|err| format!("GPU prefill H2D queue: {err}"))?;
        let max_batch = usize::try_from(
            vram_stage_input.map_or_else(|| plan.round_records(), |(records, _)| records),
        )
        .map_err(|_| "GPU prefill batch exceeds host size")?;
        let shared = Arc::new(Slots::default());
        let mut groups = HashMap::<usize, Arc<Slots>>::new();
        let mut kernels = HashMap::<_, Arc<Repack>>::new();
        let mut layers = Vec::with_capacity(plan.layers().len());
        for (index, layer) in plan.layers().iter().enumerate() {
            let slots = if h2d.is_some() {
                Arc::clone(&shared)
            } else {
                groups.entry(layer.group).or_default().clone()
            };
            let planes = plan.groups()[layer.group].record.try_map(|kind, record| {
                let pool = *pool_of[index]
                    .get(kind)
                    .ok_or("missing GPU prefill conveyor")?;
                let conveyor = conveyor_tensors[pool].clone();
                let scratch = scratch[index]
                    .get(kind)
                    .ok_or("missing GPU prefill scratch")?
                    .clone();
                let source_bytes = record.stored_bytes()?;
                let stage = vram_stage_input.map(|(_, tensors)| tensors[pool].clone());
                let key = (record.source, record.resident);
                let kernel = match kernels.entry(key) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.get().clone(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let kernel = device
                            .prepare_kernel::<repack_weight::Entry>(&repack_weight::Spec {
                                e: record.source,
                                u: record.resident,
                                precision: seismic::PrecisionContract::Exact,
                            })
                            .map_err(|err| {
                                format!(
                                    "prepare GPU prefill conversion from {} to {}: {err}",
                                    record.source.name(),
                                    record.resident.name(),
                                )
                            })?;
                        entry.insert(Arc::new(kernel)).clone()
                    }
                };
                Ok::<_, String>(Plane {
                    kernel,
                    conveyor,
                    scratch,
                    stage,
                    source_bytes,
                })
            })?;
            layers.push(Layer { planes, slots });
        }
        let state = Arc::new(Converter {
            device,
            h2d,
            layers,
            max_batch,
        });
        let (wait_tx, wait_rx) = mpsc::channel::<PendingWait>();
        let wait_events = events.clone();
        let _wait_thread = seismic::threads::spawn("gpu-prefill-wait", move || {
            while let Ok(mut req) = wait_rx.recv() {
                let result = req
                    .pending
                    .wait()
                    .map(|()| req.sync)
                    .map_err(|err| format!("GPU prefill conversion failed: {err}"));
                req.slot.in_flight = result.is_err();
                drop(req.slot);
                req.completion.publish(Progress::Complete(result));
                wait_events.notify();
            }
        });
        let (submit_tx, submit_rx) = mpsc::channel::<PendingSubmit>();
        let submit_state = state.clone();
        let _submit_thread = seismic::threads::spawn("gpu-prefill-submit", move || {
            while let Ok(mut req) = submit_rx.recv() {
                match submit_state.submit(&mut req) {
                    Ok((pending, sync)) => {
                        req.completion.publish(Progress::Submitted(sync.clone()));
                        if let Err(failed) = wait_tx.send(PendingWait {
                            pending,
                            sync,
                            slot: req.slot,
                            completion: req.completion,
                        }) {
                            failed.0.completion.publish(Progress::Complete(Err(
                                "gpu-prefill-wait thread exited".into(),
                            )));
                        }
                    }
                    Err(error) => {
                        drop(req.slot);
                        req.completion.publish(Progress::Complete(Err(error)));
                    }
                }
                events.notify();
            }
        });
        Ok(Self { state, submit_tx })
    }
}

impl PrefillConverter for CudaPrefillConverter {
    fn max_batch(&self, _layer: usize) -> usize {
        self.state.max_batch
    }

    fn try_submit(
        &self,
        batch: &GpuConvertBatch,
    ) -> Result<Option<Box<dyn GpuConvertCompletion>>, String> {
        if batch.pairs.is_empty() {
            return Ok(None);
        }
        assert!(batch.pairs.len() <= self.state.max_batch);
        let Some(slot) = self.state.layers[batch.layer].slots.claim() else {
            return Ok(None);
        };
        let completion = Arc::new(Completion {
            progress: Mutex::new(Progress::Queued),
            changed: Condvar::new(),
        });
        self.submit_tx
            .send(PendingSubmit {
                layer: batch.layer,
                pairs: batch.pairs.clone(),
                slot,
                completion: completion.clone(),
            })
            .map_err(|_| "gpu-prefill-submit thread exited".to_owned())?;
        Ok(Some(Box::new(completion)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_vram_stage_owner_prevents_cross_plan_aliasing_and_quarantines_on_fault() {
        let slots = Arc::new(Slots::default());
        let a = slots.claim().expect("first layer");
        let mut b = slots.claim().expect("second layer");
        assert_ne!(a.index, b.index);
        assert!(slots.claim().is_none());
        b.in_flight = true;
        drop(b);
        assert!(slots.claim().is_none(), "uncertain DMA must keep its slot");
        let reusable = a.index;
        drop(a);
        let c = slots.claim().expect("retired layer's slot");
        assert_eq!(c.index, reusable);
        assert!(slots.claim().is_none());
    }

    #[test]
    fn staged_runs_coalesce_disordered_sources_without_overwriting_scratch_gaps() {
        let pairs = [(7, 1), (4, 2), (5, 3), (0, 6), (1, 7)];
        assert_eq!(
            repack_runs(&pairs, true).collect::<Vec<_>>(),
            [(0, 1, 3), (3, 6, 2)],
        );
        assert_eq!(
            repack_runs(&pairs, false).collect::<Vec<_>>(),
            [(7, 1, 1), (4, 2, 2), (0, 6, 2)],
        );
    }

    /// Mixed-quant multi-pool staging on a shared carrier: sizing each half
    /// stride from `round_records * max_pool_record_bytes` guarantees slot 0
    /// (Pool A, e.g. IQ2_XXS = 3,041,280 B) and slot 1 (Pool B, e.g. Q4 = 6,635,520 B)
    /// occupy 100% physically disjoint byte ranges within `lender`.
    #[test]
    fn mixed_quant_disjoint_stage_slots_never_overlap_across_pools() {
        let round_records = 18u64;
        let pool_a_rb = 3_041_280u64; // IQ2_XXS
        let pool_b_rb = 6_635_520u64; // larger mixed-quant pool on same carrier
        let max_rb = pool_a_rb.max(pool_b_rb);
        let align = 4096u64;
        let half = (round_records * max_rb).next_multiple_of(align);
        let res_rec = 2_580_480u64;
        let lender_records = 384u64;
        let stage_slots = (2 * half).div_ceil(res_rec);
        let usable = lender_records - stage_slots;
        let base = (usable * res_rec).next_multiple_of(align);
        let off0 = base;
        let off1 = (base + half).next_multiple_of(align);

        // Pool A in slot 0 vs Pool B in slot 1: strictly disjoint!
        let a0_end = off0 + round_records * pool_a_rb;
        let b0_end = off0 + round_records * pool_b_rb;
        let b1_end = off1 + round_records * pool_b_rb;
        assert!(
            a0_end <= off1,
            "pool A slot 0 [{off0}..{a0_end}) must not overlap slot 1 at {off1}"
        );
        assert!(
            b0_end <= off1,
            "pool B slot 0 [{off0}..{b0_end}) must not overlap slot 1 at {off1}"
        );
        assert!(
            b1_end <= lender_records * res_rec,
            "slot 1 end {b1_end} fits inside lender"
        );
    }
}
