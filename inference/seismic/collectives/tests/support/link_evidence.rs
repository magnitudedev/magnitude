//! Attribute production low-latency fits without inserting a clock read
//! inside production's enqueue/wait loop or replacing any measured point.

use super::*;
use seismic_collectives::{CollectiveTransport, LinkRecordKey};
use seismic_cuda::peer::{PeerDeviceBuffer, PeerStreamRef};
use seismic_measure::{
    Record, RecordStore, StoreError, Timing,
    links::{DEFAULT_LOW_LATENCY_THRESHOLD_BYTES, LinkCurve},
};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    time::{Duration, Instant},
};

#[derive(Default)]
pub(super) struct Evidence {
    store: HeldStore,
    cached: std::cell::Cell<bool>,
    started: std::cell::Cell<Option<[u64; 3]>>,
    schedule: RefCell<Vec<Option<[u64; 3]>>>,
    fresh: RefCell<BTreeMap<LinkRecordKey, Timing>>,
    hits: RefCell<BTreeMap<LinkRecordKey, Timing>>,
}

impl RecordStore<LinkRecordKey> for Evidence {
    fn load(&self, key: &LinkRecordKey) -> Result<Option<Record>, StoreError> {
        let record = self.store.load(key)?;
        if self.cached.get() {
            assert!(
                matches!(record, Some(Record::Measured(_))),
                "missing cached {key:?}"
            );
        }
        if let Some(Record::Measured(point)) = &record {
            assert!(
                self.hits
                    .borrow_mut()
                    .insert(key.clone(), point.timing)
                    .is_none()
            );
        }
        if record.is_none() {
            self.started.set(scheduler());
        }
        Ok(record)
    }

    fn store(&self, key: &LinkRecordKey, record: &Record) -> Result<(), StoreError> {
        self.schedule
            .borrow_mut()
            .push(scheduler_delta(self.started.take()));
        assert!(!self.cached.get(), "remeasured cached {key:?}");
        let Record::Measured(point) = record else {
            panic!("missing observation {key:?}")
        };
        assert!(
            self.fresh
                .borrow_mut()
                .insert(key.clone(), point.timing)
                .is_none(),
            "remeasured {key:?}"
        );
        self.store.store(key, record)
    }
}

impl Evidence {
    pub(super) fn expect_cached(&self) {
        self.cached.set(true);
    }

    pub(super) fn verify_hits(&self, count: usize) {
        assert_eq!(self.fresh.borrow().len(), count);
        assert_eq!(*self.hits.borrow(), *self.fresh.borrow());
        eprintln!("R5 cache exact fresh={count} hits={count} remeasurements=0");
    }

    pub(super) fn explain(
        &self,
        cuda: &mut CudaCollectiveGroup,
        ids: [&Identity; 2],
        curves: [&LinkCurve; 3],
        options: &MeasureLinksOptions,
    ) {
        // Buffer until the final production point to avoid logging between
        // samples. The order is group, copy01, copy10 in payload order.
        let schedule = self.schedule.borrow();
        assert_eq!(schedule.len(), 3 * options.payloads.len());
        for (name, counters) in ["group", "copy01", "copy10"]
            .into_iter()
            .zip(schedule.chunks_exact(options.payloads.len()))
        {
            eprintln!("R5 fresh {name} scheduler=[cpu_ns,runqueue_ns,timeslices]={counters:?}");
        }
        let max = DEFAULT_LOW_LATENCY_THRESHOLD_BYTES;
        assert_eq!(cuda.staged_capacity(), max);
        let data = Exchange::new(cuda);
        let stage = cuda.context(0).alloc_portable_mapped(max).unwrap();
        let events = [0, 1].map(|r| cuda.context(r).create_stream_event().unwrap());
        let direct = matches!(cuda.transport(), CollectiveTransport::DirectP2p { .. });
        eprintln!(
            "R5 graph_transport={:?} stream_transport={:?}",
            cuda.transport(),
            cuda.staged_transport()
        );
        for (path, curve) in curves.into_iter().enumerate() {
            assert_eq!(
                curve.submission(),
                seismic_measure::links::SubmitAccounting::IncludedInExchange
            );
            let name = ["copy01", "copy10", "group"][path];
            let mut points = Vec::new();
            for (key, timing) in self.fresh.borrow().iter() {
                let bytes = match key {
                    LinkRecordKey::Directed(k)
                        if path < 2 && &k.from == ids[path] && &k.to == ids[1 - path] =>
                    {
                        k.payload_bytes
                    }
                    LinkRecordKey::GroupSchedule(k)
                        if path == 2 && k.exchange == CudaExchange::Staged =>
                    {
                        k.payload_bytes
                    }
                    _ => continue,
                };
                if bytes > max {
                    continue;
                }
                let passes = (options.measure.min_sample_seconds / timing.median).ceil() as usize;
                // SAFETY: one outstanding operation. The two rank streams,
                // device buffers and portable staging remain live through
                // each synchronous wait. The event orders both copy legs.
                let phases = replay(passes.max(1), || unsafe {
                    if path == 2 {
                        return data.pass(cuda, bytes);
                    }
                    let (from, to) = (cuda.context(path), cuda.context(1 - path));
                    let (src, dst) = (cuda.stream(path), cuda.stream(1 - path));
                    if direct {
                        from.memcpy_peer_async(
                            data.dst[1 - path],
                            to,
                            data.src[path],
                            from,
                            bytes,
                            src,
                        )
                        .unwrap();
                        let issued = Instant::now();
                        from.stream_synchronize(src).unwrap();
                        issued
                    } else {
                        from.memcpy_dtoh_async(stage.host_ptr(), data.src[path], bytes, src)
                            .unwrap();
                        from.event_record(&events[path], src).unwrap();
                        to.stream_wait_event(dst, &events[path]).unwrap();
                        to.memcpy_htod_async(data.dst[1 - path], stage.host_ptr(), bytes, dst)
                            .unwrap();
                        let issued = Instant::now();
                        to.stream_synchronize(dst).unwrap();
                        issued
                    }
                });
                eprintln!(
                    "R5 {name} bytes={bytes} fresh_s={timing:?} passes={passes} replay_us=[submit,wait]={:?}",
                    phases.map(|v| v * 1e6)
                );
                points.push((bytes, timing.median, phases));
            }
            assert_eq!(
                points.len(),
                options.payloads.iter().filter(|&&b| b <= max).count()
            );
            let mut fresh = seismic_measure::Sums::<2>::default();
            for &(x, y, _) in &points {
                fresh.add([1., x as f64], y, 1. / (y * y));
            }
            assert_eq!(
                fresh.fit().unwrap().unwrap().fixed(),
                curve.low_latency_terms().fixed()
            );
            let replay = project(name, &points);
            eprintln!(
                "R5 {name} fresh_t0_us={} fresh_minus_replay_t0_us={} B_GB_s={} mechanisms={:?}",
                curve.latency_seconds() * 1e6,
                (curve.latency_seconds() - replay) * 1e6,
                curve.bandwidth_bytes_per_sec() / 1e9,
                curve.transports
            );
            if path == 2
                && matches!(
                    cuda.transport(),
                    CollectiveTransport::HostStaged {
                        sync: HostSyncMode::BatchMemOp
                    }
                )
            {
                assert_eq!(
                    cuda.staged_transport(),
                    CollectiveTransport::HostStaged {
                        sync: HostSyncMode::CudaEvent,
                    },
                    "default HostStaged group must execute CudaEvent on non-graphed staged streams"
                );
                // A second communicator must not perturb the original fit or replays.
                paired_sync(cuda, &data, &points, options);
            }
        }
    }
}

// Linux exposes cumulative CPU time, runnable delay and scheduling count.
// These bracket whole windows outside timing. Missing counters are unknown.
fn scheduler() -> Option<[u64; 3]> {
    let text = std::fs::read_to_string("/proc/thread-self/schedstat").ok()?;
    let mut fields = text.split_whitespace();
    Some([
        fields.next()?.parse().ok()?,
        fields.next()?.parse().ok()?,
        fields.next()?.parse().ok()?,
    ])
}

fn scheduler_delta(start: Option<[u64; 3]>) -> Option<[u64; 3]> {
    let end = scheduler()?;
    let [a, b, c] = start?;
    Some([
        end[0].checked_sub(a)?,
        end[1].checked_sub(b)?,
        end[2].checked_sub(c)?,
    ])
}

#[derive(Clone, Copy, Debug, Default)]
struct Window {
    phases: [f64; 2],
    scheduler: Option<[u64; 3]>,
}

impl Window {
    fn total(&self) -> f64 {
        self.phases[0] + self.phases[1]
    }
    fn report(&self) -> ([f64; 2], Option<[u64; 3]>) {
        (self.phases.map(|s| s * 1e6), self.scheduler)
    }
}

fn replay(passes: usize, mut operation: impl FnMut() -> Instant) -> [f64; 2] {
    operation();
    let mut windows: [_; 5] = std::array::from_fn(|_| window(passes, &mut operation));
    eprintln!(
        "R5 windows [submit_us,wait_us],scheduler={:?}",
        windows.map(|w| w.report())
    );
    windows.sort_by(|a, b| a.total().total_cmp(&b.total()));
    windows[2].phases
}

fn window(passes: usize, mut operation: impl FnMut() -> Instant) -> Window {
    let sched = scheduler();
    let mut submit = Duration::ZERO;
    let start = Instant::now();
    let mut last = start;
    for _ in 0..passes {
        let issued = operation();
        submit += issued - last;
        last = Instant::now();
    }
    Window {
        phases: [submit, last - start - submit].map(|t| t.as_secs_f64() / passes as f64),
        scheduler: scheduler_delta(sched),
    }
}

struct Exchange {
    _buffers: [[PeerDeviceBuffer; 2]; 2],
    src: [u64; 2],
    dst: [u64; 2],
    streams: [*mut std::ffi::c_void; 2],
}

impl Exchange {
    fn new(cuda: &CudaCollectiveGroup) -> Self {
        let size = cuda.staged_capacity();
        let buffers = [0, 1].map(|r| {
            let pair = [0, 1].map(|_| cuda.context(r).alloc_device(size).unwrap());
            cuda.context(r)
                .upload_sync(
                    pair[0].device_ptr(),
                    &fill_pattern(CollectiveDType::F32, size / 4, r),
                )
                .unwrap();
            pair
        });
        Self {
            src: buffers.each_ref().map(|p| p[0].device_ptr()),
            dst: buffers.each_ref().map(|p| p[1].device_ptr()),
            streams: [0, 1].map(|r| PeerStreamRef::from(cuda.stream(r)).raw()),
            _buffers: buffers,
        }
    }

    fn pass(&self, cuda: &mut CudaCollectiveGroup, bytes: usize) -> Instant {
        // Both callers use the opening that owns the rank streams and keep
        // disjoint source and destination allocations live through the wait.
        let ticket = unsafe {
            cuda.issue_stream_exchange(
                CudaExchange::Staged,
                CollectiveDType::F32,
                bytes / 4,
                &self.src,
                &self.dst,
                &self.streams,
                ReduceWriteMode::OverwriteDst,
            )
        }
        .unwrap();
        let issued = Instant::now();
        cuda.wait_stream_collective(ticket).unwrap();
        issued
    }
}

fn paired_sync(
    event: &mut CudaCollectiveGroup,
    data: &Exchange,
    points: &[(usize, f64, [f64; 2])],
    options: &MeasureLinksOptions,
) {
    assert_eq!(
        event.staged_transport(),
        CollectiveTransport::HostStaged {
            sync: HostSyncMode::CudaEvent,
        }
    );
    let mut config = CudaCollectiveConfig::new(vec![0, 1]);
    config.force_sync_mode = Some(HostSyncMode::BatchMemOp);
    let (mut batch, activity) = open_pair(config);
    assert_eq!(
        batch.staged_transport(),
        CollectiveTransport::HostStaged {
            sync: HostSyncMode::BatchMemOp,
        }
    );
    assert_ne!(
        batch.staged_transport(),
        event.staged_transport(),
        "paired arms must exercise genuinely distinct stream sync modes"
    );
    let capacity = event.staged_capacity();
    assert_eq!(batch.staged_capacity(), capacity);
    let batch_data = Exchange::new(&batch);
    let mut samples = [Vec::new(), Vec::new()];
    for (index, &(bytes, fresh, _)) in points.iter().filter(|&&(b, _, _)| b <= capacity).enumerate() {
        let passes = ((options.measure.min_sample_seconds / fresh).ceil() as usize).max(1);
        let inputs = [0, 1].map(|r| fill_pattern(CollectiveDType::F32, bytes / 4, r));
        let expected = reference_allreduce_sum(CollectiveDType::F32, &[&inputs[0], &inputs[1]]);
        let mut arms = [(batch.as_mut(), &batch_data), (&mut *event, data)];
        for (group, buffers) in &mut arms {
            buffers.pass(group, bytes);
            let mut out = vec![0; bytes];
            for rank in 0..2 {
                group
                    .context(rank)
                    .download_sync(buffers.dst[rank], &mut out)
                    .unwrap();
                assert!(
                    out == expected,
                    "staged rank {rank} bytes={bytes} {:?}",
                    group.staged_transport()
                );
            }
        }
        // Equal-length AB and BA windows, reversing first arm across sizes.
        let mut observations = [[Window::default(); 6]; 2];
        for pair in 0..6 {
            let first = (pair + index) % 2;
            for arm in [first, 1 - first] {
                let (group, buffers) = &mut arms[arm];
                observations[arm][pair] = window(passes, || buffers.pass(group, bytes));
            }
        }
        eprintln!(
            "R5 paired bytes={bytes} passes={passes} alternating_first={} [batch,event][pair]([submit_us,wait_us],scheduler)={:?}",
            index % 2,
            observations.map(|pairs| pairs.map(|w| w.report()))
        );
        for (series, mut windows) in samples.iter_mut().zip(observations) {
            windows.sort_by(|a, b| a.total().total_cmp(&b.total()));
            let phases =
                std::array::from_fn(|i| (windows[2].phases[i] + windows[3].phases[i]) / 2.);
            series.push((bytes, fresh, phases));
        }
    }
    activity.group_completed(batch.drain_all());
    for (name, series) in ["paired batch", "paired event"].into_iter().zip(samples) {
        project(name, &series);
    }
}

// The intercept weights must come from the very same windows as the
// phases. The independently timed fresh fit can have a different NNLS face.
fn project(name: &str, points: &[(usize, f64, [f64; 2])]) -> f64 {
    let mut sums = seismic_measure::Sums::<2>::default();
    for &(x, _, [issue, wait]) in points {
        let y = issue + wait;
        sums.add([1., x as f64], y, 1. / (y * y));
    }
    let line = sums.fit().unwrap().unwrap();
    let [[a, b], [_, c]] = sums.xx;
    let mut parts = [0.; 2];
    for &(x, _, [issue, wait]) in points {
        let y = issue + wait;
        let leverage = if line.fixed() == 0. {
            0.
        } else if line.slope() == 0. {
            1. / a
        } else {
            (c - b * x as f64) / (a * c - b * b)
        };
        for (part, value) in parts.iter_mut().zip([issue, wait]) {
            *part += leverage * value / (y * y);
        }
    }
    assert!((parts.iter().sum::<f64>() - line.fixed()).abs() < 1e-12);
    eprintln!(
        "R5 {name} matched_t0_us={} projected_us=[submit,wait]={:?} slope_ns_per_byte={}",
        line.fixed() * 1e6,
        parts.map(|v| v * 1e6),
        line.slope() * 1e9
    );
    line.fixed()
}
