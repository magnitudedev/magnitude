//! Whether the watcher serves: the end of serving, the requests a watcher
//! that stopped refuses, and the exchange's watchdog over the load
//! ([`watch`]): its tables, its bound and what each owner reports.

use super::core::Core;
use super::requests::Service;
use super::residency::Residency;
use super::steps::Steps;
use super::telemetry::CompletionError;
use super::{Shared, decode, scratch};
use magnitude_cost_model::FileLine;
use crate::experts::ExchangeTable;
use crate::experts::exchange::{Bound, Bounds, FAILED, Kind, Probe, Progress, Trip, Watchdog, Watched, Witness};
use crate::experts::yielding::Yielding;
use magnitude_kernels::constants;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::watched::{MULTIPLE, UNPRICED_PROGRESS, VolumeBound};

/// What bounds every answer of the load's exchange, fixed as the watcher
/// starts beside the read line, which the run measures as it goes.
pub(super) struct Answers {
    /// Every record a read can land into at once: the staging records and
    /// the conveyor's. No answer waits on more reads than these: a read
    /// past them waits for a record the device frees, so for another lane.
    pub(super) records: u64,
    /// The stored bytes of the largest expert of any streamed layer.
    pub(super) bytes: u64,
    /// Each sited layer, its rows and most distinct experts of a request.
    pub(super) sites: Vec<(usize, f64, f64)>,
    /// The model store's read line the load's plan was priced on: the line
    /// answers are bounded at until the load's reads measure one.
    pub(super) planned: Option<magnitude_cost_model::ReadLine>,
}

impl Answers {
    /// The longest any answer can take while the host progresses, at the
    /// served file's read line `line`, and how it was derived: every record
    /// in flight read one after another, then landed (a layer whose
    /// landings are unmeasured lands no slower than it reads the same
    /// records: a landing reads and writes each byte once in host memory),
    /// beside the CPU's longest request and `rest`, the longer of the
    /// serving threads' rests now (`requests::Rest`) before one looks
    /// again. `landings` are each layer's landing
    /// lines now, and `priced` its lines as the load refines them
    /// (`Telemetry::refined`): the CPU's longest request is, per
    /// sited layer with lines, its distinct experts at most each cold over
    /// every row, and the handshake.
    pub(super) fn longest(&self, line: magnitude_cost_model::ReadLine, landings: &[Option<FileLine>], priced: Option<&[magnitude_cost_model::ExpertLines]>, rest: Duration) -> Bound {
        // Every term is a measured line's at its records, and no line's
        // term is negative (`assessment::Terms`), so none shortens the bound.
        let read = self.records as f64 * line.seconds(self.bytes);
        let unmeasured = landings.iter().filter(|landing| landing.is_none()).count();
        let landing = landings.iter().map(|landing| landing.map_or(read, |landing| landing.seconds(self.records))).fold(0.0, f64::max);
        let cpu = self
            .sites
            .iter()
            .filter_map(|&(layer, rows, distinct)| {
                let lines = priced?[layer].host.cpu?;
                Some((distinct * lines.expert.nanoseconds(rows) + lines.handshake.get()) * 1e-9)
            })
            .fold(0.0, f64::max);
        let seconds = read + landing + cpu + rest.as_secs_f64();
        Bound {
            limit: Duration::from_secs_f64(seconds) * MULTIPLE,
            derivation: format!(
                "{MULTIPLE} × ({} records of {} bytes read {read:.3} s at {:.3} ms + {:.3} ms/GB + landed {landing:.3} s ({unmeasured} layers' landings unmeasured, at their reads) \
                 + the CPU's longest request {:.3} s + the longest rest now {rest:?})",
                self.records,
                self.bytes,
                line.latency_seconds() * 1e3,
                line.seconds_per_byte() * 1e12,
                cpu
            ),
        }
    }
}

/// The exchange's watchdog over the load: every table of every streamed
/// layer, bounded by [`Answers::longest`] at the run's read line, reporting
/// the steps, the request service, residency, the transfer queue, the
/// parks, the CPU site and serving's life.
#[allow(clippy::too_many_arguments)]
pub(super) fn watch(
    core: &Core,
    shared: &Arc<Shared>,
    residency: Arc<Yielding<Residency>>,
    service: Arc<Mutex<Service>>,
    copies: Option<crate::experts::copies::Copies>,
    answers: Answers,
    bounds: Option<Box<dyn Fn() -> Bounds + Send>>,
    trip: Trip,
) -> Result<Watchdog, String> {
    let mut tables = Vec::new();
    for (layer, served) in core.layers.iter().enumerate() {
        tables.push(Watched { kind: Kind::File, layer, slots: served.file.clone() });
        tables.push(Watched { kind: Kind::Scratch, layer, slots: served.scratch.clone() });
        if let Some(site) = &served.site {
            tables.push(Watched { kind: Kind::Site, layer, slots: site.clone() });
        }
    }
    // The request service's rest and the parks' keeper's, as each sets it.
    let rests = [service.lock().expect("the request service is never left by a panic").rested(), shared.parks.rested()];
    let custom_bounds = bounds.is_some();
    let tier_copy_dma = core.extents.tier_copy_dma;
    let scratch_tables: Vec<ExchangeTable> = core.layers.iter().map(|served| served.scratch.clone()).collect();
    let bounds = bounds.unwrap_or_else(|| {
        let shared = shared.clone();
        Box::new(move || {
            // The drive's line as the load's reads measure it, else as the
            // plan was priced on.
            match shared.telemetry.line().or(answers.planned) {
                Some(line) => {
                    let priced = shared.priced().map(|lines| shared.telemetry.refined(&lines));
                    let rest = rests[0].get().max(rests[1].get());
                    let lane = answers.longest(line, &shared.telemetry.landing_lines(), priced.as_deref(), rest);
                    Bounds { lane, volumes: VolumeBound(Some(line)) }
                }
                None => Bounds::unpriced(),
            }
        })
    });
    let reads = Box::new(core.table.source().reads());
    let witnesses = vec![
        Witness { name: "steps", report: Arc::new({ let shared = shared.clone(); move || shared.steps.describe() }) },
        Witness { name: "request service", report: Arc::new(move || held(|| service.try_lock(), Service::report)) },
        Witness { name: "residency", report: Arc::new(move || held(|| residency.try_hold(), Residency::describe)) },
        Witness {
            name: "transfer queue",
            report: Arc::new(move || copies.as_ref().map_or_else(|| "none".into(), crate::experts::copies::Copies::describe)),
        },
        Witness {
            name: "parks",
            report: Arc::new({
                let shared = shared.clone();
                move || shared.parks.describe().unwrap_or_else(|| "held by another thread".into())
            }),
        },
        Witness { name: "CPU site", report: Arc::new({ let shared = shared.clone(); move || shared.compute.report() }) },
        Witness {
            name: "transport",
            report: Arc::new({
                let shared = shared.clone();
                move || shared.transport.describe_prefill()
            }),
        },
        Witness {
            name: "decode reactor",
            report: Arc::new({
                let shared = shared.clone();
                move || shared.transport.describe_decode_reactor()
            }),
        },
        Witness {
            name: "serving",
            report: Arc::new({
                let shared = shared.clone();
                move || format!("ended {:?}, stopping {}", shared.life.ended(), shared.life.stopping())
            }),
        },
    ];
    let ended = {
        let steps = shared.steps.clone();
        Box::new(move |step| steps.ended(step))
    };
    let active = {
        let shared = shared.clone();
        Box::new(move || {
            shared.steps.in_flight() > 0
                || shared.resizing.waiting().is_some()
                || shared.transport.decode_reactor_active()
        })
    };
    // GPU prefill compute before the next layer's arrival (e.g. long-context
    // attention or leading dense layers) is not priced by `Answers::longest`'s
    // host I/O bound alone. Floor production bounds at `UNPRICED_PROGRESS`
    // (60 s) for both `tier_copy_dma` (`prefill_wait_progress`) and in-kernel
    // (`prefill_step_progress`) prefill probes so slow legitimate layers never
    // false-positive while genuine GPU/queue deadlocks still trip promptly.
    let prefill_min_limit = prefill_progress_floor(custom_bounds);
    let mut probes: Vec<Probe> = vec![
        Box::new({
            let shared = shared.clone();
            move || {
                if shared.life.ended().is_some() {
                    return None;
                }
                let (seq, at, kind) = shared.resizing.waiting()?;
                Some(Progress {
                    token: seq,
                    summary: format!("resize ask ({kind}) waiting for {:?}", at.elapsed()),
                    min_limit: None,
                })
            }
        }),
        Box::new({
            let shared = shared.clone();
            move || {
                if shared.life.ended().is_some() {
                    return None;
                }
                let p = shared.transport.decode_reactor_progress()?;
                if !p.is_active() {
                    return None;
                }
                // Mix settled, completed, and cursor into one progress token:
                // any advance on GPU completion or host reactor progress resets
                // the stall timer.
                let token = p
                    .completed
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ p.settled.wrapping_mul(0xbf58_476d_1ce4_e5b9)
                    ^ p.cursor.wrapping_mul(0x94d0_49bb_1331_11eb);
                Some(Progress {
                    token,
                    summary: format!(
                        "decode reactor (submitted={}, settled={}, completed={}, cursor={}, phase={})",
                        p.submitted, p.settled, p.completed, p.cursor, p.phase
                    ),
                    min_limit: None,
                })
            }
        }),
        Box::new({
            let shared = shared.clone();
            move || {
                if shared.life.ended().is_some() {
                    return None;
                }
                prefill_wait_progress(&shared.transport, prefill_min_limit)
            }
        }),
    ];
    if !tier_copy_dma {
        let shared = shared.clone();
        probes.push(Box::new(move || {
            if shared.life.ended().is_some() {
                return None;
            }
            prefill_step_progress(&shared.steps, &scratch_tables, prefill_min_limit)
        }));
    }
    let parked = {
        let shared = shared.clone();
        Box::new(move || shared.parks.reached())
    };
    Watchdog::start(tables, parked, ended, active, probes, shared.events().clone(), reads, bounds, witnesses, trip)
}

/// `describe` of what `try_lock` takes, once it is free within a short
/// while: a thread that holds it longer is stuck inside it, which is
/// itself the report.
fn held<'a, T: 'a>(try_lock: impl Fn() -> std::sync::TryLockResult<std::sync::MutexGuard<'a, T>>, describe: fn(&T) -> String) -> String {
    let deadline = std::time::Instant::now() + Duration::from_millis(100);
    loop {
        match try_lock() {
            Ok(guard) => return describe(&guard),
            Err(std::sync::TryLockError::Poisoned(_)) => return "left by a panic".into(),
            Err(std::sync::TryLockError::WouldBlock) if std::time::Instant::now() < deadline => std::thread::yield_now(),
            Err(std::sync::TryLockError::WouldBlock) => return "held by its thread past 100 ms: stuck inside a pass".into(),
        }
    }
}

/// Whether serving goes on: why it ended, and whether the load stops.
pub(super) struct Life {
    /// Why the watcher's serving ended: a fault of the device, a demand
    /// read that left the served file with no read line, or a copy into the
    /// bank that failed. Recorded before any request is
    /// refused for it.
    ended: Mutex<Option<String>>,
    stopping: AtomicBool,
}

impl Life {
    pub(super) fn new() -> Self {
        Self {
            ended: Mutex::new(None),
            stopping: AtomicBool::new(false),
        }
    }

    pub(super) fn ended(&self) -> Option<String> {
        self.ended.lock().expect("watcher ended").clone()
    }

    /// End serving for `reason`, unless it ended already
    /// ([`Shared::end_serving`]).
    fn end(&self, reason: String) {
        self.ended.lock().expect("watcher ended").get_or_insert(reason);
    }

    /// The load stops: every serving thread returns as it next looks (the
    /// stop's event wakes it, `Watcher::drop`).
    pub(super) fn stop(&self) {
        self.stopping.store(true, Ordering::Release);
    }

    pub(super) fn stopping(&self) -> bool {
        self.stopping.load(Ordering::Acquire)
    }
}

/// The request service's pass once serving ended: fail every request the
/// device may wait on, so its waiting launches return: a file request not
/// answered, and a scratch request whose last round is not (every round of
/// it fails with it). One of a step that ended has nothing waiting on it.
pub(super) fn refuse(core: &Core, shared: &Shared) -> bool {
    let reason = || "the expert watcher stopped serving".to_owned();
    // The steps `slots` holds requests of in `lane`, begun and not ended,
    // whose lane `answered` is not answered.
    let open = |slots: &ExchangeTable, lane: u64, answered: u64| {
        (0..slots.table().slots())
            .map(|slot| slots.held(slot, lane).0)
            .filter(|&step| step != 0 && !shared.steps.ended(step) && slots.answer_of(step, answered).is_none())
            .collect::<Vec<_>>()
    };
    let mut refused = false;
    for (layer, served) in core.layers.iter().enumerate() {
        for sequence in open(&served.file, 0, 0) {
            decode::fail(core, shared, layer, sequence, reason());
            refused = true;
        }
        let last = served.scratch.table().lanes() - 1;
        for sequence in open(&served.scratch, constants::SCRATCH_ASK, last) {
            scratch::fail(core, shared, sequence, reason());
            refused = true;
        }
    }
    refused
}

impl Shared {
    /// End the watcher's serving for `reason`, unless it ended already,
    /// and wake an owner waiting for a resize's answer, which never comes;
    /// an event, so the request service turns to refusing at once.
    pub(super) fn end_serving(&self, reason: String) {
        self.transport.end_serving(reason.clone());
        self.life.end(reason);
        self.resizing.close();
        self.events().notify();
        self.telemetry.shadow_events().notify();
    }

    /// Cleanly stop the watcher on teardown: single authority that marks
    /// `life` stopping, ends transport prefill/decode rendezvous, closes
    /// `resizing`, and wakes every event/shadow waiter so no caller can block
    /// after shutdown.
    pub(super) fn stop_serving(&self) {
        self.life.stop();
        self.transport.end_serving("watcher stopped".into());
        self.resizing.close();
        self.events().notify();
        self.telemetry.shadow_events().notify();
    }

    /// Count a read step `sequence`'s decode request at `layer` named that
    /// landed (`Telemetry::landed`).
    pub(super) fn landed(
        &self,
        layer: usize,
        sequence: super::Step,
        read: std::time::Duration,
        timed: Option<(u64, std::time::Duration)>,
        queued: std::time::Duration,
    ) {
        self.telemetry.landed(layer, sequence, read, timed, queued);
    }

    /// Why serving ends that no serving thread met itself: the device lost
    /// under the parks.
    pub(super) fn fault(&self) -> Option<String> {
        self.parks.lost()
    }

    /// A completed step's costs could not be recorded (`error`): serving
    /// ends.
    pub(super) fn failed_completion(&self, error: CompletionError) {
        let CompletionError { layer, error } = error;
        self.end_serving(format!("streamed layer {layer}'s sampled block stamps: {error}"));
    }
}

/// Minimum stall bound for prefill probes whose GPU compute before the next
/// layer's arrival (e.g. long-context attention or leading dense layers) is
/// not priced by [`Answers::longest`]'s host I/O bound alone. Production runs
/// floor at [`UNPRICED_PROGRESS`] (60 s); tests that inject custom bounds keep
/// their explicit bound unfloored.
fn prefill_progress_floor(custom_bounds: bool) -> Option<Duration> {
    (!custom_bounds).then_some(UNPRICED_PROGRESS)
}

/// Non-blocking liveness progress snapshot for a `tier_copy_dma` thread
/// awaiting prefill DMA readiness (`ExpertTransport::prefill_wait_progress`).
fn prefill_wait_progress(
    transport: &crate::experts::transport::ExpertTransport,
    min_limit: Option<Duration>,
) -> Option<Progress> {
    let (token, summary) = transport.prefill_wait_progress()?;
    Some(Progress { token, summary, min_limit })
}

/// Lock-free liveness progress snapshot for an in-kernel (`!tier_copy_dma`)
/// scratch-served prefill group.
///
/// Combines the earliest running scratch group's identity (`first`, `ended`),
/// `steps.frontier()`, and atomic `SCRATCH_ASK` / `ROUND_LANE` request and
/// answer counts/frontiers across all streamed layers. Any forward progress
/// (front ask published, ask answered, round arrived, round answered, or step
/// retired) changes the progress token; stalling between Layer `L`'s last
/// answered round and Layer `L+1`'s `ROUND_LANE(0)` arrival (when zero lanes
/// are unanswered) freezes the token so the watchdog trips cleanly.
fn prefill_step_progress(
    steps: &Steps,
    scratch_tables: &[ExchangeTable],
    min_limit: Option<Duration>,
) -> Option<Progress> {
    let (first, count, ended, frontier) = steps.active_scratch_group()?;
    let end = first.saturating_add(count);
    let mut ask_req_count = 0u64;
    let mut ask_ans_count = 0u64;
    let mut round_req_count = 0u64;
    let mut round_ans_count = 0u64;
    let mut highest_ask_layer: Option<usize> = None;
    let mut highest_round_req: Option<(usize, u64, u64)> = None;
    let mut highest_round_ans: Option<(usize, u64, u64)> = None;

    for (layer, table) in scratch_tables.iter().enumerate() {
        let shape = table.table();
        let slots = shape.slots();
        let lanes = shape.lanes();
        if slots == 0 {
            continue;
        }
        for step in first..end {
            let slot = step % slots;
            let (req, ans) = table.held(slot, constants::SCRATCH_ASK);
            if req == step {
                ask_req_count += 1;
                highest_ask_layer = Some(layer);
            }
            if (ans & !FAILED) == step {
                ask_ans_count += 1;
            }
            for lane in constants::ROUND_LANE(0)..lanes {
                let (req, ans) = table.held(slot, lane);
                if req == step {
                    round_req_count += 1;
                    highest_round_req = Some((layer, step, lane));
                }
                if (ans & !FAILED) == step {
                    round_ans_count += 1;
                    highest_round_ans = Some((layer, step, lane));
                }
            }
        }
    }

    let mix = |acc: u64, v: u64| -> u64 {
        let mut x = acc ^ v.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^ (x >> 27)
    };
    let mut token = 0u64;
    token = mix(token, first);
    token = mix(token, ended);
    token = mix(token, frontier);
    token = mix(token, ask_req_count);
    token = mix(token, ask_ans_count);
    token = mix(token, round_req_count);
    token = mix(token, round_ans_count);
    if let Some(layer) = highest_ask_layer {
        token = mix(token, (layer as u64).wrapping_add(1));
    }
    if let Some((layer, step, lane)) = highest_round_req {
        token = mix(token, ((layer as u64) << 32) ^ step ^ (lane << 16));
    }
    if let Some((layer, step, lane)) = highest_round_ans {
        token = mix(token, ((layer as u64) << 33) ^ step ^ (lane << 17));
    }

    Some(Progress {
        token,
        summary: format!(
            "in-kernel prefill step (group={first}..{end}, ended={ended}, frontier={frontier}, \
             asks={ask_req_count}/{ask_ans_count}, rounds={round_req_count}/{round_ans_count}, \
             last_ask_layer={highest_ask_layer:?}, last_round_req={highest_round_req:?}, last_round_ans={highest_round_ans:?})"
        ),
        min_limit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FlightDepth;
    use crate::experts::exchange::{Park, Pulse};
    use crate::watched::Reads;
    use magnitude_kernels::SlotTable;
    use seismic::{BackendName, Devices, Element, Tensor};
    use seismic_io::EngineWork;
    use std::collections::HashMap;
    use std::sync::mpsc;

    fn scratch_table(slots: u64, rounds: u64, pulse: &Pulse) -> ExchangeTable {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let table = SlotTable::scratch(slots, rounds);
        ExchangeTable::new(
            Tensor::shared(&seismic::Charges::tally(&device), Element::i32(), &[table.words()]).unwrap(),
            table,
            pulse,
        )
        .unwrap()
    }

    #[test]
    fn prefill_step_progress_advances_across_layer_milestones_and_trips_watchdog_on_inter_layer_stall() {
        let steps = Arc::new(Steps::new(FlightDepth::SERIAL, 4, Pulse::new()));
        let layer0 = scratch_table(4, 2, steps.pulse());
        let layer1 = scratch_table(4, 2, steps.pulse());
        let tables = vec![layer0.clone(), layer1.clone()];

        // Inactive when no scratch-served group is running.
        assert!(prefill_step_progress(&steps, &tables, None).is_none());

        // Start a 2-step scratch prompt group.
        let first = steps.begin_scratch_group(2);
        let p0 = prefill_step_progress(&steps, &tables, None).expect("active scratch group reports progress");

        // Layer 0 front publishes SCRATCH_ASK -> token advances.
        layer0.request(first, constants::SCRATCH_ASK);
        let p1 = prefill_step_progress(&steps, &tables, None).unwrap();
        assert_ne!(p0.token, p1.token, "SCRATCH_ASK request must advance progress token");

        // Layer 0 fill arrives at ROUND_LANE(0) -> token advances.
        layer0.request(first, constants::ROUND_LANE(0));
        let p2 = prefill_step_progress(&steps, &tables, None).unwrap();
        assert_ne!(p1.token, p2.token, "ROUND_LANE(0) request must advance progress token");

        // Host answers Layer 0 ROUND_LANE(0) -> token advances, and NO lane is unanswered now!
        layer0.answer(first, constants::ROUND_LANE(0), false);
        let p3 = prefill_step_progress(&steps, &tables, None).unwrap();
        assert_ne!(p2.token, p3.token, "ROUND_LANE(0) answer must advance progress token");

        // Now simulate the Issue #807 blind spot: Layer 0's round was answered,
        // so zero waited lanes are unanswered, yet Layer 1 never arrives.
        let limit = Duration::from_millis(25);
        let (tx, rx) = mpsc::channel();
        let steps_probe = Arc::clone(&steps);
        let tables_probe = tables.clone();
        let watchdog = Watchdog::start(
            vec![
                Watched { kind: Kind::Scratch, layer: 0, slots: layer0.clone() },
                Watched { kind: Kind::Scratch, layer: 1, slots: layer1.clone() },
            ],
            Box::new(|| Park::Clear),
            {
                let steps = Arc::clone(&steps);
                Box::new(move |step| steps.ended(step))
            },
            {
                let steps = Arc::clone(&steps);
                Box::new(move || steps.in_flight() > 0)
            },
            vec![Box::new(move || prefill_step_progress(&steps_probe, &tables_probe, None))],
            steps.events().clone(),
            Box::new(|| Reads {
                outstanding: false,
                engine: EngineWork { ended: 0, reading: Vec::new(), last_ended: HashMap::new() },
            }),
            Box::new(move || Bounds {
                lane: Bound { limit, derivation: "test".into() },
                volumes: VolumeBound(None),
            }),
            Vec::new(),
            Box::new(move |report| {
                let _ = tx.send(report);
            }),
        )
        .unwrap();

        let report = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("watchdog must trip on inter-layer prefill stall with zero unanswered lanes");
        assert!(report.contains("in-kernel prefill step"), "{report}");
        assert!(report.contains("last_round_ans=Some((0, 1, 1))"), "{report}");
        drop(watchdog);

        // Once all steps of the scratch group end, the probe goes inactive again.
        steps.end_played(first);
        let p4 = prefill_step_progress(&steps, &tables, None).expect("one step still running");
        assert_ne!(p3.token, p4.token, "ending a step must advance progress token");
        steps.end_played(first + 1);
        assert!(prefill_step_progress(&steps, &tables, None).is_none());
    }

    /// Issue #972: `tier_copy_dma` prefill sync waits (`prefill_wait_progress`)
    /// span unpriced GPU prefill compute (e.g. >145K-context attention) before
    /// the next layer arrives. Production runs must floor the probe at
    /// `UNPRICED_PROGRESS` (60 s) so an `Answers::longest` host I/O bound of
    /// ~9.43 s does not false-positive and abort the worker, while genuine
    /// stalls past 60 s are still caught.
    #[test]
    fn prefill_wait_progress_floors_production_bound_at_unpriced_progress() {
        use crate::experts::exchange::Watch;
        use crate::experts::transport::{ExpertTransport, ScratchGenId};
        use std::time::Instant;

        let transport = ExpertTransport::new_registry_only();
        assert!(prefill_wait_progress(&transport, prefill_progress_floor(false)).is_none());

        let waiter_transport = transport.clone();
        let waiter = std::thread::spawn(move || {
            waiter_transport.take_prefill_sync_while(
                1,
                7,
                0,
                Duration::from_millis(2),
                || Ok::<(), String>(()),
                |e| e,
            )
        });

        // Wait briefly for the waiter thread to register in `waiting_sync`.
        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while transport.prefill_wait_progress().is_none() {
            assert!(Instant::now() < wait_deadline, "waiter thread never entered waiting_sync");
            std::thread::sleep(Duration::from_millis(1));
        }

        let prod_floor = prefill_progress_floor(false);
        assert_eq!(prod_floor, Some(UNPRICED_PROGRESS));
        assert_eq!(prefill_progress_floor(true), None);

        let snap = prefill_wait_progress(&transport, prod_floor).expect("active waiter reports progress");
        assert_eq!(snap.min_limit, Some(UNPRICED_PROGRESS));
        assert!(snap.summary.contains("prefill sync wait"), "{}", snap.summary);

        let lane_limit = Duration::from_millis(9_430);
        let bounds = Bounds {
            lane: Bound { limit: lane_limit, derivation: "Answers::longest 9.43s".into() },
            volumes: VolumeBound(None),
        };
        let began = Instant::now();
        let probe_transport = transport.clone();
        let mut watch = Watch::new(
            Vec::new(),
            Box::new(|| Park::Clear),
            Box::new(|_| false),
            vec![Box::new(move || prefill_wait_progress(&probe_transport, prod_floor))],
            Arc::default(),
            Box::new(|| Reads {
                outstanding: false,
                engine: EngineWork { ended: 0, reading: Vec::new(), last_ended: HashMap::new() },
            }),
            vec![Witness { name: "transport", report: Arc::new(|| "ok".into()) }],
            began,
        );

        let period = lane_limit / 10;
        let mut now = began;
        // Advance past `lane_limit` (9.43 s) up to 59 s (< 60 s floor): must not trip.
        while now.duration_since(began) + period < UNPRICED_PROGRESS {
            now += period;
            assert!(
                watch.look(now, &bounds).is_none(),
                "prefill_wait_progress false-positived at {:?} (lane bound {lane_limit:?}, floor {UNPRICED_PROGRESS:?})",
                now.duration_since(began),
            );
        }
        assert!(
            now.duration_since(began) > lane_limit * 5,
            "test must verify well past 9.43s lane bound (reached {:?})",
            now.duration_since(began),
        );

        // Once `UNPRICED_PROGRESS` (60 s) elapses without progress, a real stall must trip.
        let mut report = None;
        for _ in 0..5 {
            now += period;
            if let Some(tripped) = watch.look(now, &bounds) {
                report = Some(tripped);
                break;
            }
        }
        let report = report.expect("stalled prefill_wait_progress must still trip past UNPRICED_PROGRESS (60s)");
        assert!(report.contains("prefill sync wait"), "{report}");
        assert!(report.contains(&format!("{UNPRICED_PROGRESS:?}")), "{report}");

        // Release the waiter cleanly and confirm probe returns to idle.
        transport.publish_prefill_sync(1, 7, 0, ScratchGenId(1), Vec::new());
        let ready = waiter.join().expect("waiter thread panicked").expect("expected PrefillReady");
        assert_eq!(ready.generation, ScratchGenId(1));
        assert!(prefill_wait_progress(&transport, prod_floor).is_none());
    }
}
