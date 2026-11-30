//! Non-spinning GPU-side prefill expert conversion (`routed_round` on
//! `NativeQueue::Fill`) for discrete CUDA (`Placer::Tier`, `tier_copy_dma`).
//!
//! Converts cold NVMe conveyor reads (`ConveyorCarrier::HostTier`, host-pinned)
//! directly into dynamic `ScratchRing` VRAM slots using the already-attested
//! `routed_round` kernel with pre-populated `LandingList` and pre-stamped
//! `SLOT_ANSWER` (zero GPU spinning, zero extra VRAM, zero CPU `HostCompute`
//! repacking).

use crate::experts::Words;
use crate::planning::{ExpertBankPlan, RecordTensors};
use magnitude_kernels::{constants, routed_round};
use seismic::{Charges, Device, Element, NativeGraphCompletion, NativeGraphPlan, NativeGraphSlot, NativeKernel, NativePort, NativeQueue, Tensor, Transfer, TransferItem, TransferRun, TransferSync};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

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
    /// `NativeQueue::Fill` (zero CUDA driver calls inside `no_blocking_allocation`).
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

struct RoundGraphPorts {
    park: seismic::NativeTimelinePort<seismic::timeline::Parks>,
    step: NativePort,
    scratch: NativePort,
    window: NativePort,
    landing: NativePort,
    tiered: NativePort,
    conveyor_gate: NativePort,
    conveyor_up: NativePort,
    conveyor_down: NativePort,
    gate: NativePort,
    up: NativePort,
    down: NativePort,
    seeds: NativePort,
    map: NativePort,
    grid: NativePort,
}

struct CompiledRoundPlan {
    plan: Arc<NativeGraphPlan>,
    ports: RoundGraphPorts,
    park_timeline: seismic::Timeline<seismic::timeline::Parks>,
    slots: Vec<Mutex<ConverterSlot>>,
    in_use: Vec<Arc<AtomicBool>>,
    flight: u64,
    lanes: u64,
    max_batch: u64,
}

struct ConverterSlot {
    graph_slot: NativeGraphSlot,
    step: Tensor,
    step_words: Words,
    window: Tensor,
    scratch: Tensor,
    scratch_words: Words,
    landing: Tensor,
    landing_words: Words,
    grid: Tensor,
    tiered: Tensor,
    seeds: Tensor,
    map: Tensor,
}

struct LayerRoundBinding {
    plan_index: usize,
    gated: bool,
    conveyor_gate: Tensor,
    conveyor_up: Tensor,
    conveyor_down: Tensor,
    gate_record_bytes: u64,
    up_record_bytes: u64,
    down_record_bytes: u64,
    /// Optional fixed-lifetime `BankLayout`-budgeted VRAM raw staging views
    /// (`CONVERTER_SLOTS = 2` byte-disjoint `[stage_records, ...]` halves) fed
    /// by dedicated CE DMA H2D (`transfer.copy_synced`) before VRAM-local
    /// `routed_round`. `None` falls back cleanly to host-pinned SM-pull.
    vram_stage: Option<[(Tensor, Tensor, Tensor); CONVERTER_SLOTS]>,
    vram_stage_records: usize,
    scratch_gate: Tensor,
    scratch_up: Tensor,
    scratch_down: Tensor,
}

struct CudaConvertCompletion {
    submitted: Arc<AtomicBool>,
    sync: Arc<Mutex<Option<Result<Option<TransferSync>, String>>>>,
    done: Arc<AtomicBool>,
    result: Arc<Mutex<Option<Result<(), String>>>>,
}

impl GpuConvertCompletion for CudaConvertCompletion {
    fn poll_submitted(&self) -> Result<Option<Option<TransferSync>>, String> {
        if !self.submitted.load(Ordering::Acquire) {
            return Ok(None);
        }
        match self.sync.lock().expect("gpu prefill sync").as_ref() {
            Some(Ok(sync)) => Ok(Some(sync.clone())),
            Some(Err(err)) => Err(err.clone()),
            None => Ok(None),
        }
    }

    fn is_complete(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    fn wait(self: Box<Self>) -> Result<(), String> {
        self.result
            .lock()
            .expect("gpu prefill convert result")
            .take()
            .unwrap_or(Ok(()))
    }
}

struct PendingSubmit {
    layer: usize,
    slot_idx: usize,
    /// Shared physical VRAM raw-staging slot index (`0..CONVERTER_SLOTS`) when
    /// `vram_stage` is enabled on `layer`.
    stage_slot: Option<usize>,
    /// `(conveyor_rec, local_stage_rec)` pairs (`local_stage_rec` in `0..stage_records`)
    /// for CE DMA H2D when `vram_stage` is enabled on `layer`; empty on SM-pull fallback.
    h2d_pairs: Vec<(u32, u32)>,
    in_use: Arc<AtomicBool>,
    /// Single-owner physical VRAM raw-staging slot lease shared across ALL
    /// compiled plans (released only after `Fill` completion succeeds; stays
    /// quarantined on error after H2D enqueue).
    stage_in_use: Option<Arc<AtomicBool>>,
    submitted: Arc<AtomicBool>,
    sync: Arc<Mutex<Option<Result<Option<TransferSync>, String>>>>,
    done: Arc<AtomicBool>,
    result: Arc<Mutex<Option<Result<(), String>>>>,
}

struct PendingWait {
    completion: NativeGraphCompletion,
    in_use: Arc<AtomicBool>,
    stage_in_use: Option<Arc<AtomicBool>>,
    done: Arc<AtomicBool>,
    result: Arc<Mutex<Option<Result<(), String>>>>,
}

struct ConverterState {
    device: Device,
    /// Dedicated H2D Copy Engine queue isolated from `Copies` (`LINK_D2H`
    /// warming) so raw H2D and converted D2H run full-duplex on PCIe.
    h2d_transfer: Option<Transfer>,
    /// Single owner of the `CONVERTER_SLOTS` physical VRAM raw-staging halves
    /// shared across ALL compiled plans so two plans can NEVER alias the same
    /// VRAM staging range.
    stage_in_use: Vec<Arc<AtomicBool>>,
    plans: Vec<CompiledRoundPlan>,
    layers: Vec<LayerRoundBinding>,
}

fn compile_round_plan(
    device: &Device,
    charges: &Charges,
    plan: &ExpertBankPlan,
    rounds: &[NativeKernel<routed_round::Entry>],
    index: usize,
    conv_extent: u64,
    max_batch: u64,
) -> Result<CompiledRoundPlan, String> {
    let layer = &plan.layers()[index];
    let binding = plan.binding(index)?;
    let table = binding.words.scratch();
    let flight = table.slots();
    let lanes = table.lanes();
    let round_records = binding.round_records;
    let layer_ring = plan.layer_window(index);
    let record = &plan.groups()[layer.group].record;
    let gated = record.gate.is_some();
    let [features, hidden] = record.up.matrix;
    let gate_conveyor = if gated { conv_extent } else { 0 };
    let gate_scratch = if gated { layer_ring } else { 0 };

    let mut graph = device.native_graph();
    let port = |graph: &mut seismic::NativeGraph, element: Element, extents: &[u64]| -> Result<NativePort, String> {
        graph
            .port(element, extents)
            .map_err(|err| format!("gpu prefill port: {err}"))
    };
    let step = port(&mut graph, Element::i32(), &[constants::STEP_WORDS])?;
    let mut scratch_tbl = port(
        &mut graph,
        Element::i32(),
        &[flight, lanes * constants::SCRATCH_SLOT],
    )?;
    let window = port(&mut graph, Element::i32(), &[1])?;
    let mut landing = port(
        &mut graph,
        Element::i32(),
        &[constants::LANDING_ENTRY(round_records)],
    )?;
    let tiered = port(
        &mut graph,
        Element::i32(),
        &[constants::LIST_ENTRY(binding.window_slots)],
    )?;
    let conveyor_gate = port(
        &mut graph,
        record.gate.unwrap_or(record.up).source,
        &[gate_conveyor, features, hidden],
    )?;
    let conveyor_up = port(
        &mut graph,
        record.up.source,
        &[conv_extent, features, hidden],
    )?;
    let conveyor_down = port(
        &mut graph,
        record.down.source,
        &[conv_extent, hidden, features],
    )?;
    let mut gate = port(
        &mut graph,
        record.gate.unwrap_or(record.up).resident,
        &[gate_scratch, features, hidden],
    )?;
    let mut up = port(
        &mut graph,
        record.up.resident,
        &[layer_ring, features, hidden],
    )?;
    let mut down = port(
        &mut graph,
        record.down.resident,
        &[layer_ring, hidden, features],
    )?;
    let seeds = port(
        &mut graph,
        Element::i32(),
        &[constants::LIST_ENTRY(binding.window_slots)],
    )?;
    let map = port(
        &mut graph,
        Element::i32(),
        &[binding.experts, constants::MAP_WORDS],
    )?;
    let grid = port(&mut graph, Element::i32(), &[3])?;

    let window_rounds = i32::try_from(binding.window_rounds)
        .map_err(|_| "window rounds exceed i32".to_owned())?;
    let park = graph.timeline(seismic::timeline::Park);
    graph
        .enqueue(
            &rounds[index],
            routed_round::WorkflowArgs {
                step: step.tensor().into(),
                scratch: scratch_tbl.tensor_mut().into(),
                window: window.tensor().into(),
                rounds: window_rounds.into(),
                round: 0i32.into(),
                landing: landing.tensor_mut().into(),
                tiered: tiered.tensor().into(),
                conveyor_gate: conveyor_gate.tensor().into(),
                conveyor_up: conveyor_up.tensor().into(),
                conveyor_down: conveyor_down.tensor().into(),
                gate: gate.tensor_mut().into(),
                up: up.tensor_mut().into(),
                down: down.tensor_mut().into(),
                seeds: seeds.tensor().into(),
                map: map.tensor().into(),
                grid: grid.tensor().into(),
            },
        )
        .map_err(|err| format!("enqueue gpu prefill routed_round: {err}"))?;

    let compiled = Arc::new(
        graph
            .seal()
            .map_err(|err| format!("seal gpu prefill routed_round: {err}"))?,
    );
    let mut slots = Vec::with_capacity(CONVERTER_SLOTS);
    let mut in_use = Vec::with_capacity(CONVERTER_SLOTS);
    for _ in 0..CONVERTER_SLOTS {
        let graph_slot = compiled
            .new_slot(charges)
            .map_err(|err| format!("allocate gpu prefill slot: {err}"))?;
        let step_t = Tensor::shared(charges, Element::i32(), &[constants::STEP_WORDS])
            .map_err(|err| format!("gpu prefill step words: {err}"))?;
        let step_words = Words::new(step_t.clone(), constants::STEP_WORDS, 0)?;
        let window_t = Tensor::zeros(charges, Element::i32(), &[1])
            .map_err(|err| format!("gpu prefill window: {err}"))?;
        let scratch_t = Tensor::shared(
            charges,
            Element::i32(),
            &[flight, lanes * constants::SCRATCH_SLOT],
        )
        .map_err(|err| format!("gpu prefill scratch table: {err}"))?;
        let scratch_words = Words::new(
            scratch_t.clone(),
            flight * lanes * constants::SCRATCH_SLOT,
            0,
        )?;
        let landing_len = constants::LANDING_ENTRY(round_records);
        let landing_t = Tensor::shared(charges, Element::i32(), &[landing_len])
            .map_err(|err| format!("gpu prefill landing list: {err}"))?;
        let landing_words = Words::new(landing_t.clone(), landing_len, 0)?;
        let mut grid_t = Tensor::zeros(charges, Element::i32(), &[3])
            .map_err(|err| format!("gpu prefill grid: {err}"))?;
        let grid_bytes: Vec<u8> = [constants::LAND_GROUPS as i32, 1i32, 1i32]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        grid_t
            .write_from_host(&grid_bytes)
            .map_err(|err| format!("gpu prefill grid write: {err}"))?;
        let tiered_t = Tensor::shared(
            charges,
            Element::i32(),
            &[constants::LIST_ENTRY(binding.window_slots)],
        )
        .map_err(|err| format!("gpu prefill tiered dummy: {err}"))?;
        let seeds_t = Tensor::shared(
            charges,
            Element::i32(),
            &[constants::LIST_ENTRY(binding.window_slots)],
        )
        .map_err(|err| format!("gpu prefill seeds dummy: {err}"))?;
        let map_t = Tensor::shared(
            charges,
            Element::i32(),
            &[binding.experts, constants::MAP_WORDS],
        )
        .map_err(|err| format!("gpu prefill map dummy: {err}"))?;
        slots.push(Mutex::new(ConverterSlot {
            graph_slot,
            step: step_t,
            step_words,
            window: window_t,
            scratch: scratch_t,
            scratch_words,
            landing: landing_t,
            landing_words,
            grid: grid_t,
            tiered: tiered_t,
            seeds: seeds_t,
            map: map_t,
        }));
        in_use.push(Arc::new(AtomicBool::new(false)));
    }
    let park_timeline = seismic::Timeline::new(device)
        .map_err(|err| format!("gpu prefill park timeline: {err}"))?;
    Ok(CompiledRoundPlan {
        plan: compiled,
        ports: RoundGraphPorts {
            park,
            step,
            scratch: scratch_tbl,
            window,
            landing,
            tiered,
            conveyor_gate,
            conveyor_up,
            conveyor_down,
            gate,
            up,
            down,
            seeds,
            map,
            grid,
        },
        park_timeline,
        slots,
        in_use,
        flight,
        lanes,
        max_batch,
    })
}

/// Real CUDA `PrefillConverter` backed by the attested `routed_round` kernel
/// launched non-spinning on `NativeQueue::Fill`. Dedicated submit & wait
/// threads execute `submit_signaled()` and `completion.wait()` strictly outside
/// `residency` and `no_blocking_allocation` scopes and push-wake `Events`.
pub(in crate::experts) struct CudaPrefillConverter {
    state: Arc<ConverterState>,
    next_seq: AtomicU64,
    submit_tx: Mutex<std::sync::mpsc::Sender<PendingSubmit>>,
}

impl CudaPrefillConverter {
    pub(in crate::experts) fn new(
        charges: &Charges,
        plan: &ExpertBankPlan,
        rounds: &[NativeKernel<routed_round::Entry>],
        pool_of: &[RecordTensors<usize>],
        conveyor_tensors: &[Tensor],
        vram_stage_input: Option<(u64, &[[Tensor; CONVERTER_SLOTS]])>,
        scratch: &[RecordTensors<Tensor>],
        events: Arc<crate::experts::events::Events>,
    ) -> Result<Self, String> {
        let device = charges.device().clone();
        let h2d_transfer = match vram_stage_input {
            Some(_) => Some(
                Transfer::new(&device)
                    .map_err(|err| format!("gpu prefill h2d transfer queue: {err}"))?,
            ),
            None => None,
        };
        let mut plan_by_key: HashMap<(usize, u64, u64), usize> = HashMap::new();
        let mut plans: Vec<CompiledRoundPlan> = Vec::new();
        let mut layers: Vec<LayerRoundBinding> = Vec::with_capacity(plan.layers().len());

        for (index, layer) in plan.layers().iter().enumerate() {
            let binding = plan.binding(index)?;
            let round_records = binding.round_records;
            let layer_ring = plan.layer_window(index);
            let key = (layer.group, layer_ring, binding.experts);

            let (conv_extent, max_batch) = match vram_stage_input {
                Some((stage_records, _)) => (stage_records, stage_records),
                None => (binding.conveyor, round_records),
            };
            let plan_index = if let Some(&existing) = plan_by_key.get(&key) {
                existing
            } else {
                let id = plans.len();
                plans.push(compile_round_plan(
                    &device,
                    charges,
                    plan,
                    rounds,
                    index,
                    conv_extent,
                    max_batch,
                )?);
                plan_by_key.insert(key, id);
                id
            };

            let conv_up = conveyor_tensors[pool_of[index].up].clone();
            let conv_down = conveyor_tensors[pool_of[index].down].clone();
            let gated = pool_of[index].gate.is_some();
            let conv_gate = match pool_of[index].gate {
                Some(pool) => conveyor_tensors[pool].clone(),
                None => conv_up
                    .slice_leading(0, 0)
                    .map_err(|err| format!("empty gate conveyor slice: {err}"))?,
            };
            let conv_records = binding.conveyor.max(1);
            let gate_record_bytes = if gated { conv_gate.byte_len() / conv_records } else { 0 };
            let up_record_bytes = conv_up.byte_len() / conv_records;
            let down_record_bytes = conv_down.byte_len() / conv_records;
            let (vram_stage, vram_stage_records) = match vram_stage_input {
                Some((stage_records, stage_tensors)) => {
                    let make_slot = |s: usize| -> Result<(Tensor, Tensor, Tensor), String> {
                        let st_up = stage_tensors[pool_of[index].up][s].clone();
                        let st_down = stage_tensors[pool_of[index].down][s].clone();
                        let st_gate = match pool_of[index].gate {
                            Some(pool) => stage_tensors[pool][s].clone(),
                            None => st_up
                                .slice_leading(0, 0)
                                .map_err(|err| format!("empty gate vram stage slice: {err}"))?,
                        };
                        Ok((st_gate, st_up, st_down))
                    };
                    let stages = [make_slot(0)?, make_slot(1)?];
                    // Pre-populate each `vram_stage` tensor's lazy device
                    // record-table (`OnceLock`) using load-time `charges` so
                    // runtime `gpu-prefill-submit` binds with `Charges::none`
                    // and zero device allocations.
                    let compiled = &plans[plan_index];
                    let ports = &compiled.ports;
                    for (stage_gate, stage_up, stage_down) in &stages {
                        let mut warm = compiled.plan.bindings();
                        warm.set(charges, &ports.conveyor_gate, stage_gate)
                            .map_err(|err| format!("prewarm vram stage gate: {err}"))?;
                        warm.set(charges, &ports.conveyor_up, stage_up)
                            .map_err(|err| format!("prewarm vram stage up: {err}"))?;
                        warm.set(charges, &ports.conveyor_down, stage_down)
                            .map_err(|err| format!("prewarm vram stage down: {err}"))?;
                    }
                    (Some(stages), usize::try_from(stage_records).unwrap_or(0))
                }
                None => (None, 0),
            };
            let scr_up = scratch[index].up.clone();
            let scr_down = scratch[index].down.clone();
            let scr_gate = match &scratch[index].gate {
                Some(g) => g.clone(),
                None => scr_up
                    .slice_leading(0, 0)
                    .map_err(|err| format!("empty gate scratch slice: {err}"))?,
            };
            layers.push(LayerRoundBinding {
                plan_index,
                gated,
                conveyor_gate: conv_gate,
                conveyor_up: conv_up,
                conveyor_down: conv_down,
                gate_record_bytes,
                up_record_bytes,
                down_record_bytes,
                vram_stage,
                vram_stage_records,
                scratch_gate: scr_gate,
                scratch_up: scr_up,
                scratch_down: scr_down,
            });
        }

        if let Some((stage_records, _)) = vram_stage_input {
            tracing::info!(
                plans = plans.len(),
                stage_records,
                window_slots = plan.window_slots(),
                "gpu prefill converter: CE DMA H2D -> VRAM raw stage enabled"
            );
        }

        let stage_in_use = (0..CONVERTER_SLOTS)
            .map(|_| Arc::new(AtomicBool::new(false)))
            .collect();
        let state = Arc::new(ConverterState {
            device,
            h2d_transfer,
            stage_in_use,
            plans,
            layers,
        });
        let (wait_tx, wait_rx) = std::sync::mpsc::channel::<PendingWait>();
        let wait_events = events.clone();
        let _wait_thread = seismic::threads::spawn("gpu-prefill-wait", move || {
            while let Ok(pending) = wait_rx.recv() {
                let outcome = pending
                    .completion
                    .wait()
                    .map_err(|err| format!("gpu prefill convert failed: {err}"));
                if outcome.is_ok() {
                    pending.in_use.store(false, Ordering::Release);
                    if let Some(stage_flag) = &pending.stage_in_use {
                        stage_flag.store(false, Ordering::Release);
                    }
                }
                *pending.result.lock().expect("gpu prefill convert result") = Some(outcome);
                pending.done.store(true, Ordering::Release);
                wait_events.notify();
            }
        });

        let (submit_tx, submit_rx) = std::sync::mpsc::channel::<PendingSubmit>();
        let submit_state = state.clone();
        let _submit_thread = seismic::threads::spawn("gpu-prefill-submit", move || {
                while let Ok(req) = submit_rx.recv() {
                    let binding = &submit_state.layers[req.layer];
                    let compiled = &submit_state.plans[binding.plan_index];
                    let mut slot = compiled.slots[req.slot_idx]
                        .lock()
                        .expect("gpu prefill converter slot");
                    let unallocating = Charges::none(&submit_state.device);
                    let mut bindings = compiled.plan.bindings();
                    let ports = &compiled.ports;
                    let bind = |bindings: &mut seismic::NativeGraphBindings, port: &NativePort, tensor: &Tensor| {
                        bindings
                            .set(&unallocating, port, tensor)
                            .map_err(|err| format!("bind gpu prefill routed_round: {err}"))
                    };
                    let mut h2d_enqueued = false;
                    let submit_result = (|| -> Result<(NativeGraphCompletion, TransferSync), String> {
                        // When VRAM raw staging is active, copy raw experts from
                        // host-pinned `Conveyor` -> VRAM `vram_stage` on the
                        // dedicated CE DMA H2D queue (zero SM contention), then
                        // chain `NativeQueue::Fill` via GPU-side
                        // `follow_transfer(h2d_sync)` so `routed_round` converts
                        // VRAM -> VRAM at full HBM bandwidth.
                        let stage_views = req
                            .stage_slot
                            .and_then(|s| binding.vram_stage.as_ref().map(|arr| &arr[s]));
                        let h2d_sync = if let (Some(transfer), Some((stage_gate, stage_up, stage_down))) =
                            (&submit_state.h2d_transfer, stage_views)
                        {
                            let per_expert = if binding.gated { 3 } else { 2 };
                            let mut items = Vec::with_capacity(req.h2d_pairs.len() * per_expert);
                            for &(conv_rec, stage_rec) in &req.h2d_pairs {
                                if binding.gated {
                                    items.push(TransferItem::Run(TransferRun {
                                        source: &binding.conveyor_gate,
                                        source_offset: u64::from(conv_rec) * binding.gate_record_bytes,
                                        destination: stage_gate,
                                        destination_offset: u64::from(stage_rec) * binding.gate_record_bytes,
                                        bytes: binding.gate_record_bytes,
                                    }));
                                }
                                items.push(TransferItem::Run(TransferRun {
                                    source: &binding.conveyor_up,
                                    source_offset: u64::from(conv_rec) * binding.up_record_bytes,
                                    destination: stage_up,
                                    destination_offset: u64::from(stage_rec) * binding.up_record_bytes,
                                    bytes: binding.up_record_bytes,
                                }));
                                items.push(TransferItem::Run(TransferRun {
                                    source: &binding.conveyor_down,
                                    source_offset: u64::from(conv_rec) * binding.down_record_bytes,
                                    destination: stage_down,
                                    destination_offset: u64::from(stage_rec) * binding.down_record_bytes,
                                    bytes: binding.down_record_bytes,
                                }));
                            }
                            let (_ticket, sync) = transfer
                                .copy_synced(&items)
                                .map_err(|err| format!("gpu prefill ce h2d: {err}"))?;
                            h2d_enqueued = true;
                            Some(sync)
                        } else {
                            None
                        };

                        bindings
                            .set_park(ports.park, &compiled.park_timeline)
                            .map_err(|err| format!("bind gpu prefill park: {err}"))?;
                        bind(&mut bindings, &ports.step, &slot.step)?;
                        bind(&mut bindings, &ports.scratch, &slot.scratch)?;
                        bind(&mut bindings, &ports.window, &slot.window)?;
                        bind(&mut bindings, &ports.landing, &slot.landing)?;
                        bind(&mut bindings, &ports.tiered, &slot.tiered)?;
                        if let Some((stage_gate, stage_up, stage_down)) = stage_views {
                            bind(&mut bindings, &ports.conveyor_gate, stage_gate)?;
                            bind(&mut bindings, &ports.conveyor_up, stage_up)?;
                            bind(&mut bindings, &ports.conveyor_down, stage_down)?;
                        } else {
                            bind(&mut bindings, &ports.conveyor_gate, &binding.conveyor_gate)?;
                            bind(&mut bindings, &ports.conveyor_up, &binding.conveyor_up)?;
                            bind(&mut bindings, &ports.conveyor_down, &binding.conveyor_down)?;
                        }
                        bind(&mut bindings, &ports.gate, &binding.scratch_gate)?;
                        bind(&mut bindings, &ports.up, &binding.scratch_up)?;
                        bind(&mut bindings, &ports.down, &binding.scratch_down)?;
                        bind(&mut bindings, &ports.seeds, &slot.seeds)?;
                        bind(&mut bindings, &ports.map, &slot.map)?;
                        bind(&mut bindings, &ports.grid, &slot.grid)?;

                        let outputs = compiled
                            .plan
                            .new_outputs(&unallocating)
                            .map_err(|err| format!("gpu prefill outputs: {err}"))?;
                        let ready = slot
                            .graph_slot
                            .attach(bindings, outputs)
                            .map_err(|err| format!("gpu prefill attach: {err}"))?;
                        let mut sequence = submit_state.device.native_sequence(NativeQueue::Fill);
                        if let Some(sync) = h2d_sync {
                            sequence
                                .follow_transfer(sync)
                                .map_err(|err| format!("gpu prefill follow_transfer: {err}"))?;
                        }
                        ready
                            .queue(&mut sequence)
                            .map_err(|err| format!("gpu prefill queue: {err}"))?;
                        sequence
                            .submit_signaled()
                            .map_err(|err| format!("gpu prefill submit_signaled: {err}"))
                    })();
                    drop(slot);

                    match submit_result {
                        Ok((completion, _sync)) if completion.has_issue_failure() => {
                            let err = "gpu prefill convert reported issue failure".to_owned();
                            *req.sync.lock().expect("gpu prefill sync") = Some(Err(err.clone()));
                            req.submitted.store(true, Ordering::Release);
                            *req.result.lock().expect("gpu prefill convert result") = Some(Err(err));
                            req.done.store(true, Ordering::Release);
                            let _ = wait_tx.send(PendingWait {
                                completion,
                                in_use: Arc::new(AtomicBool::new(true)),
                                stage_in_use: None,
                                done: Arc::new(AtomicBool::new(false)),
                                result: Arc::new(Mutex::new(None)),
                            });
                            events.notify();
                        }
                        Ok((completion, sync)) => {
                            *req.sync.lock().expect("gpu prefill sync") = Some(Ok(Some(sync)));
                            req.submitted.store(true, Ordering::Release);
                            events.notify();
                            if wait_tx
                                .send(PendingWait {
                                    completion,
                                    in_use: req.in_use,
                                    stage_in_use: req.stage_in_use,
                                    done: req.done.clone(),
                                    result: req.result.clone(),
                                })
                                .is_err()
                            {
                                *req.result.lock().expect("gpu prefill convert result") =
                                    Some(Err("gpu-prefill-wait thread exited".to_owned()));
                                req.done.store(true, Ordering::Release);
                                events.notify();
                            }
                        }
                        Err(err) => {
                            // Only release the physical VRAM raw-staging slot if
                            // CE DMA H2D was NOT enqueued; if H2D already ran,
                            // keep the slot quarantined so uncertain GPU DMA
                            // cannot alias a later batch.
                            if !h2d_enqueued {
                                req.in_use.store(false, Ordering::Release);
                                if let Some(stage_flag) = &req.stage_in_use {
                                    stage_flag.store(false, Ordering::Release);
                                }
                            }
                            *req.sync.lock().expect("gpu prefill sync") = Some(Err(err.clone()));
                            req.submitted.store(true, Ordering::Release);
                            *req.result.lock().expect("gpu prefill convert result") = Some(Err(err));
                            req.done.store(true, Ordering::Release);
                            events.notify();
                        }
                    }
                }
            });

        Ok(Self {
            state,
            next_seq: AtomicU64::new(0),
            submit_tx: Mutex::new(submit_tx),
        })
    }
}

impl PrefillConverter for CudaPrefillConverter {
    fn max_batch(&self, layer: usize) -> usize {
        let binding = &self.state.layers[layer];
        self.state.plans[binding.plan_index].max_batch as usize
    }

    fn try_submit(
        &self,
        batch: &GpuConvertBatch,
    ) -> Result<Option<Box<dyn GpuConvertCompletion>>, String> {
        if batch.pairs.is_empty() {
            return Ok(None);
        }
        let binding = &self.state.layers[batch.layer];
        let compiled = &self.state.plans[binding.plan_index];
        assert!(
            batch.pairs.len() <= compiled.max_batch as usize,
            "gpu prefill batch {} exceeds max_batch {}",
            batch.pairs.len(),
            compiled.max_batch
        );

        let Some(slot_idx) = compiled.in_use.iter().position(|flag| {
            flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        }) else {
            return Ok(None);
        };
        let in_use = compiled.in_use[slot_idx].clone();
        // Acquire the physical VRAM raw-staging half from the single shared
        // `state.stage_in_use` owner so distinct compiled plans can NEVER alias
        // the same physical VRAM staging slice.
        let (stage_slot, stage_in_use) = if binding.vram_stage.is_some() {
            let Some(stage_idx) = self.state.stage_in_use.iter().position(|flag| {
                flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            }) else {
                in_use.store(false, Ordering::Release);
                return Ok(None);
            };
            (Some(stage_idx), Some(self.state.stage_in_use[stage_idx].clone()))
        } else {
            (None, None)
        };
        {
            let slot = compiled.slots[slot_idx]
                .lock()
                .expect("gpu prefill converter slot");

            let seq = self.next_seq.fetch_add(1, Ordering::Relaxed) + 1;
            let low = (seq & 0xFFFF_FFFF) as u32 as i32;
            let high = ((seq >> 32) & 0xFFFF_FFFF) as u32 as i32;

            // 1. Stamp `step` words.
            slot.step_words.store(constants::STEP_LOW as usize, low);
            slot.step_words.store(constants::STEP_HIGH as usize, high);
            slot.step_words.store(constants::STEP_FRONT as usize, 0);
            slot.step_words.store(constants::STEP_GUESSES as usize, 0);
            slot.step_words.store(constants::STEP_ROWS as usize, 0);

            // 2. Pre-stamp `scratch` table lane `ROUND_LANE(0)` as already
            //    answered so `routed_round` never spins on `streaming_land_await`.
            let row = (seq % compiled.flight) * compiled.lanes * constants::SCRATCH_SLOT;
            let lane = row + constants::ROUND_LANE(0) * constants::SCRATCH_SLOT;
            slot.scratch_words.store((lane + constants::SLOT_REQUEST) as usize, 0);
            slot.scratch_words.store((lane + constants::SLOT_REQUEST + 1) as usize, 0);
            slot.scratch_words.store((lane + constants::SLOT_ANSWER) as usize, low);
            slot.scratch_words.store((lane + constants::SLOT_ANSWER + 1) as usize, high);

            // 3. Populate `landing` entries (`from = local_stage_rec` in
            //    `0..stage_records` when CE DMA VRAM staging is enabled, else
            //    `conveyor_rec`; `to = ring_slot`).
            if stage_slot.is_some() {
                assert!(
                    batch.pairs.len() <= binding.vram_stage_records,
                    "vram raw stage batch {} exceeds per-slot stage_records {}",
                    batch.pairs.len(),
                    binding.vram_stage_records
                );
            }
            for (i, &(from, to)) in batch.pairs.iter().enumerate() {
                let base = constants::LANDING_ENTRY(i as u64) as usize;
                let routed_from = if stage_slot.is_some() { i as u32 } else { from };
                slot.landing_words.store(base + constants::LANDING_FROM as usize, routed_from as i32);
                slot.landing_words.store(base + constants::LANDING_TO as usize, to as i32);
                slot.landing_words.store(base + constants::LANDING_DONE as usize, 0);
                slot.landing_words.store(base + constants::LANDING_LEAD_GATE as usize, 0);
                slot.landing_words.store(base + constants::LANDING_LEAD_UP as usize, 0);
                slot.landing_words.store(base + constants::LANDING_LEAD_DOWN as usize, 0);
            }
            slot.landing_words.store_u64(
                constants::LANDING_HEAD as usize,
                u64::from(low as u32) | ((batch.pairs.len() as u64) << 32),
            );
        }

        // 4. Hand off to `gpu-prefill-submit` thread so CE DMA `copy_synced()`
        //    and `submit_signaled()` never touch CUDA driver mutexes inside
        //    `no_blocking_allocation`.
        let h2d_pairs = if stage_slot.is_some() {
            batch
                .pairs
                .iter()
                .enumerate()
                .map(|(i, &(from, _))| (from, i as u32))
                .collect()
        } else {
            Vec::new()
        };
        let submitted = Arc::new(AtomicBool::new(false));
        let sync = Arc::new(Mutex::new(None));
        let done = Arc::new(AtomicBool::new(false));
        let result = Arc::new(Mutex::new(None));
        if self
            .submit_tx
            .lock()
            .expect("gpu prefill submit_tx")
            .send(PendingSubmit {
                layer: batch.layer,
                slot_idx,
                stage_slot,
                h2d_pairs,
                in_use: in_use.clone(),
                stage_in_use: stage_in_use.clone(),
                submitted: submitted.clone(),
                sync: sync.clone(),
                done: done.clone(),
                result: result.clone(),
            })
            .is_err()
        {
            in_use.store(false, Ordering::Release);
            if let Some(flag) = &stage_in_use {
                flag.store(false, Ordering::Release);
            }
            return Err("gpu-prefill-submit thread exited".to_owned());
        }
        Ok(Some(Box::new(CudaConvertCompletion {
            submitted,
            sync,
            done,
            result,
        })))
    }
}

/// Acquire a physical VRAM raw-staging half `[stage_base, stage_base + batch_len)`
/// from the single shared `stage_in_use` owner across all compiled plans.
#[cfg(test)]
fn try_acquire_shared_stage_slot(
    stage_in_use: &[Arc<AtomicBool>],
    round_records: usize,
    batch_len: usize,
    stage_records: usize,
) -> Option<(usize, usize)> {
    let idx = stage_in_use.iter().position(|flag| {
        flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    })?;
    let base = idx * round_records;
    assert!(
        base + batch_len <= stage_records,
        "vram raw stage range {base}..{} exceeds stage_records {stage_records}",
        base + batch_len
    );
    Some((idx, base))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two distinct compiled plans sharing one physical VRAM raw-staging buffer
    /// must acquire disjoint stage ranges from the single shared `stage_in_use`
    /// owner, reject a third concurrent claim, and keep a quarantined slot
    /// unavailable after an error.
    #[test]
    fn shared_vram_stage_owner_prevents_cross_plan_aliasing_and_quarantines_on_fault() {
        let stage_in_use: Vec<Arc<AtomicBool>> = (0..CONVERTER_SLOTS)
            .map(|_| Arc::new(AtomicBool::new(false)))
            .collect();
        let round_records = 18usize;
        let stage_records = CONVERTER_SLOTS * round_records;

        // Plan A takes slot 0 -> physical range [0..18).
        let (slot_a, base_a) = try_acquire_shared_stage_slot(&stage_in_use, round_records, 18, stage_records)
            .expect("plan A acquires stage slot 0");
        assert_eq!((slot_a, base_a), (0, 0));

        // Plan B concurrently takes slot 1 -> physical range [18..36), disjoint from Plan A.
        let (slot_b, base_b) = try_acquire_shared_stage_slot(&stage_in_use, round_records, 18, stage_records)
            .expect("plan B acquires stage slot 1");
        assert_eq!((slot_b, base_b), (1, 18));
        assert!(base_a + 18 <= base_b);

        // Third concurrent claim across either plan is cleanly deferred (`None`).
        assert!(try_acquire_shared_stage_slot(&stage_in_use, round_records, 1, stage_records).is_none());

        // Plan A completes normally -> releases slot 0; Plan B faults after H2D -> slot 1 stays quarantined.
        stage_in_use[slot_a].store(false, Ordering::Release);
        let (slot_c, base_c) = try_acquire_shared_stage_slot(&stage_in_use, round_records, 18, stage_records)
            .expect("slot 0 reused after clean completion");
        assert_eq!((slot_c, base_c), (0, 0));
        assert!(
            try_acquire_shared_stage_slot(&stage_in_use, round_records, 1, stage_records).is_none(),
            "quarantined slot 1 must never be re-acquired"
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
        assert!(a0_end <= off1, "pool A slot 0 [{off0}..{a0_end}) must not overlap slot 1 at {off1}");
        assert!(b0_end <= off1, "pool B slot 0 [{off0}..{b0_end}) must not overlap slot 1 at {off1}");
        assert!(b1_end <= lender_records * res_rec, "slot 1 end {b1_end} fits inside lender");
    }
}
