use super::*;
use seismic_io::Want;
use std::time::{Duration, Instant};

/// Recorded topologies (lscpu, 2026-11-03): each node's cores, core `c`'s
/// threads `c` and `c + siblings`.
fn node(id: usize, memory: bool, cores: std::ops::Range<usize>, siblings: usize) -> seismic::MemoryNode {
    let cores = cores.map(|core| seismic::Core { threads: vec![core, core + siblings], performance: true }).collect();
    seismic::MemoryNode { id, memory, cores }
}

/// The read engine's share of the recorded hosts: two cores.
const READS: f64 = 2.;

/// The machine of `nodes`, the process allowed on `allowed`.
fn processors(nodes: Vec<seismic::MemoryNode>, allowed: std::ops::Range<usize>) -> seismic::Processors {
    let quota = std::num::NonZeroUsize::new(allowed.len()).unwrap();
    seismic::Processors::new(nodes, allowed.collect(), quota).unwrap()
}

/// An EPYC 7313, 4 nodes of 4 cores (`0-3,16-19`, …), every CPU
/// allowed, a cgroup quota of 15.36 CPUs (`available_parallelism` 15).
fn epyc_7313() -> Machine {
    let nodes = (0..4).map(|index| node(index, true, index * 4..index * 4 + 4, 16)).collect::<Vec<_>>();
    Machine::of(&processors(nodes, 0..32), 15, busy_threads(1, READS), seismic::HostNode::Any)
}

/// A Xeon E5-2696 v3, one node of 18 cores (`0-35`), a quota of
/// 34.56 CPUs.
fn xeon_e5_2696() -> Machine {
    Machine::of(&processors(vec![node(0, true, 0..18, 18)], 0..36), 34, busy_threads(1, READS), seismic::HostNode::Node(0))
}

fn counts(candidates: &[ComputeThreads]) -> Vec<usize> {
    candidates.iter().map(ComputeThreads::count).collect()
}

/// A request's time from a recorded line: `expert` µs an expert of a
/// decode request's eight, a 20 µs handshake, resolved to `resolution` µs.
fn line(expert: f64, resolution: f64) -> magnitude_cost_model::Sample {
    magnitude_cost_model::Sample { seconds: (20. + 8. * expert) * 1e-6, resolution: resolution * 1e-6 }
}

/// Sized on the EPYC's line (cold, an expert: 48.7 µs at 4 threads, 47.7
/// at 8): of the quota's 15 less the runtime's busy threads, whole nodes
/// and powers of two of the first fit; 8 workers on nodes 0 and 1, and
/// every other thread on nodes 2 and 3, both hardware threads of each core.
#[test]
fn an_epyc_takes_two_whole_nodes_and_leaves_the_others_to_the_runtime() {
    let machine = epyc_7313();
    assert_eq!(busy_threads(1, READS), 6, "the submitter, the watcher's two, the read engine's two, the resize thread");
    assert_eq!(counts(&machine.candidates()), vec![1, 2, 4, 8], "12 is past 15 less 6");
    let curve = [(1, 160.), (2, 90.), (4, 48.7), (8, 47.7)];
    let threads = machine.sized(|threads| Ok(line(curve.iter().find(|(count, _)| *count == threads.count()).unwrap().1, 0.5))).unwrap();
    assert_eq!(threads.nodes, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]);
    assert_eq!(threads.runtime.to_vec(), (8..16).chain(24..32).collect::<Vec<_>>(), "whole cores: the workers' siblings 16-23 free");
}

/// The EPYC's GPU hangs off node 1: the workers fill nodes 0 and 2, and
/// node 1, the GPU's, is the runtime's with node 3, so the device's own
/// threads sit beside it. A device of no known node (above) orders none.
#[test]
fn an_epyc_keeps_the_gpus_node_for_the_runtime() {
    let nodes = (0..4).map(|index| node(index, true, index * 4..index * 4 + 4, 16)).collect::<Vec<_>>();
    let machine = Machine::of(&processors(nodes, 0..32), 15, busy_threads(1, READS), seismic::HostNode::Node(1));
    let threads = machine.candidates().pop().unwrap();
    assert_eq!(threads.nodes, vec![vec![0, 1, 2, 3], vec![8, 9, 10, 11]]);
    assert_eq!(threads.runtime.to_vec(), (4..8).chain(12..16).chain(20..24).chain(28..32).collect::<Vec<_>>());
}

/// Sized on the Xeon's flat line (93.3 µs at 4, 84.4 at 8, 91.3 at 16, about 85
/// at 18): the fewest workers within the least's resolution.
#[test]
fn a_xeon_takes_the_fewest_workers_on_its_flat_curve() {
    let machine = xeon_e5_2696();
    assert_eq!(counts(&machine.candidates()), vec![1, 2, 4, 8, 16, 18], "powers of two within its one node, and the node");
    let curve = [(1, 300.), (2, 170.), (4, 93.3), (8, 84.4), (16, 91.3), (18, 84.9)];
    let threads = machine.sized(|threads| Ok(line(curve.iter().find(|(count, _)| *count == threads.count()).unwrap().1, 1.0))).unwrap();
    assert_eq!(threads.nodes, vec![(0..8).collect::<Vec<_>>()]);
    assert_eq!(threads.runtime.to_vec(), (8..18).chain(26..36).collect::<Vec<_>>(), "whole cores: the workers' siblings 18-25 free");
    // Where 18 resolves faster than 8, it is taken.
    let faster = [(1, 300.), (2, 170.), (4, 93.3), (8, 84.4), (16, 91.3), (18, 80.)];
    let threads = machine.sized(|threads| Ok(line(faster.iter().find(|(count, _)| *count == threads.count()).unwrap().1, 1.0))).unwrap();
    assert_eq!(threads.count(), 18);
}

/// A machine with no quota (`available_parallelism` is its every allowed
/// CPU): the runtime's busy threads still come off it. A 2990WX:
/// two of its four nodes have memory (0 and 2), so only theirs serve, and
/// the dies without memory are the runtime's; an affinity that excludes a
/// core's first thread places its worker on the second.
#[test]
fn a_machine_without_a_quota_and_nodes_without_memory() {
    let quota = 8;
    let small = Machine::of(&processors(vec![node(0, true, 0..4, 4)], 0..8), quota, busy_threads(1, READS), seismic::HostNode::Any);
    assert_eq!(counts(&small.candidates()), vec![1, 2], "8 CPUs less 6 busy");
    let b = vec![node(0, true, 0..8, 32), node(1, false, 16..24, 32), node(2, true, 8..16, 32), node(3, false, 24..32, 32)];
    let machine = Machine::of(&processors(b.clone(), 1..64), 30, busy_threads(1, READS), seismic::HostNode::Any);
    assert_eq!(counts(&machine.candidates()), vec![1, 2, 4, 8, 16]);
    let widest = machine.widest().unwrap();
    assert_eq!(widest.nodes, vec![vec![32, 1, 2, 3, 4, 5, 6, 7], (8..16).collect::<Vec<_>>()]);
    assert!(widest.runtime.iter().all(|cpu| (16..32).contains(cpu) || (48..64).contains(cpu)), "{:?}", widest.runtime);
    // Past the quota, one worker for the landings, whatever the runtime.
    assert_eq!(counts(&Machine::of(&processors(b.clone(), 0..64), 3, busy_threads(1, READS), seismic::HostNode::Any).candidates()), vec![1]);
    // No memory-attached core the process may run on: no pool.
    assert!(Machine::of(&processors(b.to_vec(), 16..32), 30, 1, seismic::HostNode::Any).widest().is_err());
}

/// The job sizes a pool with no reads beside it: a load whose reads leave
/// fewer workers takes the widest pool within both.
#[test]
fn a_stored_pool_stays_within_what_a_loads_reads_leave() {
    let nodes = (0..2).map(|index| node(index, true, index * 8..index * 8 + 8, 16)).collect::<Vec<_>>();
    let unread = Machine::of(&processors(nodes.clone(), 0..32), 24, busy_threads(1, 0.), seismic::HostNode::Any);
    assert_eq!(unread.at_most(16).unwrap().count(), 16, "the stored pool itself, whole");
    let read = Machine::of(&processors(nodes, 0..32), 24, busy_threads(1, 6.), seismic::HostNode::Any);
    assert_eq!(counts(&read.candidates()), vec![1, 2, 4, 8]);
    assert_eq!(read.at_most(16).unwrap().count(), 8, "16 is past 24 less 10");
    assert_eq!(read.at_most(2).unwrap().count(), 2);
}

/// The busy threads are the device's own on the host, the watcher's, the
/// read engine's and the resize thread's: a CPU device's pool takes its
/// participants, so the executor keeps off the cores the device computes
/// on.
#[test]
fn this_machine_sizes_beside_its_device() {
    let cpu = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
    assert!(cpu.host_threads() >= 1, "a CPU device's pool has its submitter");
    // The read engine's share of the host, as a probe measures it, to the
    // nearest whole core: GB10's 0.77–1.38 reserves one in every process.
    let reads = 1.4;
    let others = cpu.host_threads() + super::super::watcher::THREADS + super::super::bank::RESIZE_THREADS;
    assert_eq!(busy_threads(cpu.host_threads(), reads), others + 1);
    assert_eq!(busy_threads(cpu.host_threads(), 0.77), others + 1);
    assert_eq!(busy_threads(cpu.host_threads(), 1.6), others + 2);
    let _placement = crate::test_support::process_placement();
    let processors = &cpu.topology().host().processors;
    let quota = processors.quota().get();
    let machine = Machine::discover(&cpu, reads).unwrap();
    assert_eq!(cpu.host_node(), seismic::HostNode::Any, "a CPU device sits on no bus");
    assert_eq!(machine, Machine::of(processors, quota, busy_threads(cpu.host_threads(), reads), seismic::HostNode::Any));
    assert!(machine.widest().unwrap().count() >= 1);
}

/// A job of `pieces` pieces counting each run, and its ends.
struct Counted {
    pieces: usize,
    runs: Vec<AtomicUsize>,
    ended: AtomicUsize,
    /// The pieces run when the end ran.
    at_end: AtomicUsize,
    urgency: Arc<Urgency>,
    /// Its place among the ends of the jobs sharing `order`.
    order: Arc<AtomicUsize>,
    ended_at: AtomicUsize,
}

impl Counted {
    fn new(pieces: usize) -> Arc<Self> {
        Self::ordered(pieces, None, Arc::default())
    }

    fn ordered(pieces: usize, ahead: Option<Want>, order: Arc<AtomicUsize>) -> Arc<Self> {
        Arc::new(Self {
            pieces,
            runs: (0..pieces).map(|_| AtomicUsize::new(0)).collect(),
            ended: AtomicUsize::new(0),
            at_end: AtomicUsize::new(0),
            urgency: ahead.map_or_else(Urgency::waited, Urgency::ahead),
            order,
            ended_at: AtomicUsize::new(usize::MAX),
        })
    }
}

impl Job for Counted {
    fn pieces(&self) -> usize {
        self.pieces
    }
    fn piece(&self, index: usize) {
        self.runs[index].fetch_add(1, Ordering::AcqRel);
    }
    fn end(&self) {
        let run = self.runs.iter().map(|runs| runs.load(Ordering::Acquire)).sum();
        self.at_end.store(run, Ordering::Release);
        self.ended_at.store(self.order.fetch_add(1, Ordering::AcqRel), Ordering::Release);
        self.ended.fetch_add(1, Ordering::AcqRel);
    }
    fn want(&self) -> Want {
        self.urgency.get()
    }
    fn priority_key(&self) -> u64 {
        self.urgency.key()
    }
}

fn until(condition: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !condition() {
        assert!(Instant::now() < deadline, "the executor never got there");
        std::thread::sleep(Duration::from_micros(50));
    }
}

/// Jobs run on parked workers: a submission wakes them, every piece runs
/// once, and the end once after the last; with no flight issued the workers
/// park again. An executor of no site layer
/// issues no flight. A job submitted once the executor stopped never runs.
#[test]
fn jobs_run_each_piece_once_then_end_once() {
    for workers in [1usize, 3] {
        let compute = HostCompute::start(Vec::new(), &ComputeThreads::placeable(workers)).unwrap();
        let handle = compute.handle();
        assert!(handle.flight().is_none(), "no site layer, no flight");
        let jobs = (0..4).map(|job| Counted::new(job * 5)).collect::<Vec<_>>();
        for job in &jobs {
            handle.submit(job.clone());
        }
        until(|| jobs.iter().all(|job| job.ended.load(Ordering::Acquire) == 1));
        for job in &jobs {
            assert!(job.runs.iter().all(|runs| runs.load(Ordering::Acquire) == 1), "{workers} workers: each piece once");
            assert_eq!(job.at_end.load(Ordering::Acquire), job.pieces, "{workers} workers: the end after every piece");
        }
        // Parked: no flight, nothing queued.
        until(|| handle.inner.jobs.lock().unwrap().is_empty());
        drop(compute);
        let late = Counted::new(2);
        handle.submit(late.clone());
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!(late.ended.load(Ordering::Acquire), 0, "a stopped executor runs nothing");
    }
}

/// A worker takes the most urgent job's pieces first, a job hastened while
/// it waits among them, and the equally urgent in submission order: on one
/// worker, held busy while the queue fills, the jobs end due first by
/// deadline (the hastened hint due from its hastening), then the hints.
#[test]
fn the_most_urgent_job_runs_first_in_submission_order() {
    struct Gate(Arc<std::sync::Barrier>);
    impl Job for Gate {
        fn pieces(&self) -> usize {
            1
        }
        fn piece(&self, _: usize) {
            self.0.wait();
        }
        fn end(&self) {}
        fn want(&self) -> Want {
            Want::now()
        }
    }
    let compute = HostCompute::start(Vec::new(), &ComputeThreads::placeable(1)).unwrap();
    let handle = compute.handle();
    let gate = Arc::new(std::sync::Barrier::new(2));
    handle.submit(Arc::new(Gate(gate.clone())));
    // The worker holds the gate's one piece.
    until(|| handle.inner.jobs.lock().unwrap().iter().all(|job| job.next.load(Ordering::Acquire) == 1));
    let order = Arc::new(AtomicUsize::new(0));
    let ahead = Some(Want::expected(0, 0.));
    let kinds = [ahead, None, ahead, ahead, None];
    let jobs = kinds.map(|ahead| Counted::ordered(2, ahead, order.clone()));
    for job in &jobs {
        handle.submit(job.clone());
    }
    let due = jobs[1].urgency.get();
    jobs[2].urgency.hasten();
    jobs[1].urgency.hasten();
    assert_eq!(jobs[1].urgency.get(), due, "a due job is not made later");
    assert!(jobs[2].urgency.is_waited() && !jobs[3].urgency.is_waited());
    gate.wait();
    until(|| jobs.iter().all(|job| job.ended.load(Ordering::Acquire) == 1));
    let ends = jobs.each_ref().map(|job| job.ended_at.load(Ordering::Acquire));
    // The due jobs by deadline (the hastened one due last), then those not
    // due in submission order.
    assert_eq!(ends, [3, 0, 2, 4, 1]);
}

/// A `due` job preempts a large backlog of `ahead` jobs immediately in O(1)
/// without waiting for or scanning the `ahead` queue.
#[test]
fn due_job_preempts_ahead_backlog_in_o1() {
    struct Gate(Arc<std::sync::Barrier>);
    impl Job for Gate {
        fn pieces(&self) -> usize {
            1
        }
        fn piece(&self, _: usize) {
            self.0.wait();
        }
        fn end(&self) {}
        fn want(&self) -> Want {
            Want::now()
        }
    }
    let compute = HostCompute::start(Vec::new(), &ComputeThreads::placeable(1)).unwrap();
    let handle = compute.handle();
    let gate = Arc::new(std::sync::Barrier::new(2));
    handle.submit(Arc::new(Gate(gate.clone())));
    until(|| handle.inner.jobs.lock().unwrap().is_empty());

    let order = Arc::new(AtomicUsize::new(0));
    let ahead_jobs: Vec<_> = (0..256)
        .map(|i| Counted::ordered(1, Some(Want::undated(i as f64)), order.clone()))
        .collect();
    for job in &ahead_jobs {
        handle.submit(job.clone());
    }
    assert_eq!(handle.ahead_queued(), 256);

    let demand = Counted::ordered(2, None, order.clone());
    handle.submit(demand.clone());

    gate.wait();
    until(|| demand.ended.load(Ordering::Acquire) == 1);
    assert_eq!(demand.ended_at.load(Ordering::Acquire), 0, "due job must complete ahead of all 256 ahead jobs");
    until(|| ahead_jobs.iter().all(|job| job.ended.load(Ordering::Acquire) == 1));
    assert_eq!(handle.ahead_queued(), 0);
}

/// Regression for issue #536: if a container's `cpuset` is dynamically
/// rebalanced (e.g. Proxmox LXC) so previously planned worker or runtime CPU
/// IDs are no longer permitted (`sched_setaffinity` returns `EINVAL`),
/// `HostCompute::serving_with_placement` must degrade gracefully and run jobs
/// unpinned rather than failing model load.
#[test]
fn stale_disallowed_cpus_fall_back_gracefully_instead_of_failing_start() {
    let _placement = crate::test_support::process_placement();
    // Pick a CPU ID guaranteed not to be in this process's allowed set
    // (still `< CPU_SETSIZE` = 1024 on Linux so `sched_setaffinity` is actually
    // invoked and returns `EINVAL`).
    let allowed = seismic::discover_processors();
    let stale_cpu = (0..1024usize)
        .rev()
        .find(|cpu| !allowed.allowed().contains(cpu))
        .expect("at least one disallowed CPU ID below 1024");
    let threads = ComputeThreads {
        nodes: vec![vec![stale_cpu]],
        runtime: Arc::from([stale_cpu]),
    };
    let compute = HostCompute::serving_with_placement(Vec::new(), &threads, true)
        .expect("stale cpuset must not fail HostCompute startup");
    let job = Counted::new(4);
    compute.handle().submit(job.clone());
    until(|| job.ended.load(Ordering::Acquire) == 1);
    assert_eq!(job.runs.iter().map(|r| r.load(Ordering::Acquire)).sum::<usize>(), 4);
}

#[test]
fn adaptive_idle_transitions_from_spin_to_yield_to_park_and_resets() {
    let t0 = Instant::now();
    let mut idle = AdaptiveIdle::default();

    // Noticer window: spin < 50 us, yield < 2 ms, park >= 2 ms.
    assert_eq!(idle.step_at(t0, NOTICER_SPIN_WINDOW, NOTICER_YIELD_WINDOW), IdleStep::Spin);
    assert_eq!(idle.step_at(t0 + Duration::from_micros(49), NOTICER_SPIN_WINDOW, NOTICER_YIELD_WINDOW), IdleStep::Spin);
    assert_eq!(idle.step_at(t0 + Duration::from_micros(50), NOTICER_SPIN_WINDOW, NOTICER_YIELD_WINDOW), IdleStep::Yield);
    assert_eq!(idle.step_at(t0 + Duration::from_micros(300), NOTICER_SPIN_WINDOW, NOTICER_YIELD_WINDOW), IdleStep::Yield);
    assert_eq!(idle.step_at(t0 + Duration::from_micros(1_999), NOTICER_SPIN_WINDOW, NOTICER_YIELD_WINDOW), IdleStep::Yield);
    assert_eq!(idle.step_at(t0 + Duration::from_millis(2), NOTICER_SPIN_WINDOW, NOTICER_YIELD_WINDOW), IdleStep::Park);
    // Subsequent timeouts after parking stay parked without re-spinning.
    assert_eq!(idle.step_at(t0 + Duration::from_millis(5), NOTICER_SPIN_WINDOW, NOTICER_YIELD_WINDOW), IdleStep::Park);

    // Real work resets the window from the next idle instant.
    idle.reset();
    let t1 = t0 + Duration::from_millis(5);
    assert_eq!(idle.step_at(t1, NOTICER_SPIN_WINDOW, NOTICER_YIELD_WINDOW), IdleStep::Spin);
    assert_eq!(idle.step_at(t1 + Duration::from_micros(50), NOTICER_SPIN_WINDOW, NOTICER_YIELD_WINDOW), IdleStep::Yield);
    assert_eq!(idle.step_at(t1 + Duration::from_millis(2), NOTICER_SPIN_WINDOW, NOTICER_YIELD_WINDOW), IdleStep::Park);

    // Sibling waiting window: spin < 50 us, yield < 500 us, park >= 500 us.
    idle.reset();
    assert_eq!(idle.step_at(t1, WORKER_SPIN_WINDOW, WORKER_YIELD_WINDOW), IdleStep::Spin);
    assert_eq!(idle.step_at(t1 + Duration::from_micros(250), WORKER_SPIN_WINDOW, WORKER_YIELD_WINDOW), IdleStep::Yield);
    assert_eq!(idle.step_at(t1 + Duration::from_micros(500), WORKER_SPIN_WINDOW, WORKER_YIELD_WINDOW), IdleStep::Park);
}

/// A minimal 1-expert f32 site layer for testing `HostCompute` flight and
/// noticer parking behavior.
fn tiny_site_layer() -> (SiteLayer, super::super::site::SiteShape) {
    use super::super::site::{SiteRecords, SiteScales, SiteShape, SiteTensors};
    use seismic::Tensor;

    let cpu = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
    let charges = seismic::Charges::tally(&cpu);
    let (h, f, experts) = (64usize, 64usize, 1usize);
    let shape = SiteShape {
        table: magnitude_kernels::SlotTable::site(2, 1),
        rows: 1,
        choices: 1,
        experts,
        hidden: h,
        features: f,
        function: magnitude_kernels::cpu_library::cpu::lib::core::functions::SILU,
        limit: None,
        expert_output_norm: None,
        input_basis: None,
    };
    let make_records = |r: usize, c: usize| {
        let bytes = vec![0u8; experts * r * c * 4];
        let tensor = Tensor::shared(&charges, seismic::Element::f32(), &[experts as u64, r as u64, c as u64]).unwrap();
        let records = Records::rows(&tensor, (r * c * 4) as u64, experts as u64).unwrap();
        // SAFETY: no worker reads these records yet.
        unsafe { records.tensor(0).write_shared(0, &bytes).unwrap() };
        SiteRecords::new(records, r, c, seismic::Element::f32()).unwrap()
    };
    let tensors = SiteTensors {
        gate: None,
        up: make_records(f, h),
        down: make_records(h, f),
    };
    let scales = SiteScales {
        gate: None,
        up: None,
        down: None,
        output_norm: None,
    };
    (SiteLayer::owned(&charges, tensors, scales, shape).unwrap(), shape)
}

fn wait_site_answer(layer: &SiteLayer, slot: usize, step: u64) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while (layer.ready(slot) & !super::super::site::FAILED) < step {
        assert!(Instant::now() < deadline, "site never answered slot {slot} step {step}");
        std::hint::spin_loop();
    }
    assert_eq!(layer.ready(slot), step, "site failed slot {slot} step {step}");
}

/// During an active flight on non-macOS hosts, the noticing worker stays
/// unparked across >200 µs inter-request gaps (avoiding Windows sub-ms timer
/// stalls) and still parks cleanly once idle past `NOTICER_YIELD_WINDOW` or
/// when the flight ends.
#[test]
fn noticer_stays_responsive_across_inter_layer_gaps_and_parks_when_idle() {
    let (layer, shape) = tiny_site_layer();
    let compute = HostCompute::start(vec![layer], &ComputeThreads::placeable(2)).unwrap();
    let handle = compute.handle();
    let x = vec![0.25f32; shape.hidden];

    // No flight active: workers are parked with no noticer claimed.
    assert!(!handle.inner.site.has_noticer());
    assert!(!handle.inner.noticer_parked.load(Ordering::Acquire));

    let flight = handle.flight().expect("site layer must issue a flight");
    let layer = &handle.layers()[0];
    let mut step = 1u64;

    #[cfg(not(target_os = "macos"))]
    {
        let mut verified_gap = false;
        for _ in 0..5 {
            let slot = shape.slot(step);
            layer.request(step, &[(0, 0, 1.0, 0)], &x);
            wait_site_answer(layer, slot, step);
            step += 1;

            let gap_start = Instant::now();
            let mut parked_during_gap = false;
            while gap_start.elapsed() < Duration::from_micros(300) {
                if handle.inner.noticer_parked.load(Ordering::Acquire) {
                    parked_during_gap = true;
                    break;
                }
                std::thread::yield_now();
            }
            if gap_start.elapsed() < Duration::from_millis(1) {
                assert!(
                    !parked_during_gap,
                    "noticer parked during a {} us inter-request gap (window {:?})",
                    gap_start.elapsed().as_micros(),
                    NOTICER_YIELD_WINDOW
                );
                verified_gap = true;
                break;
            }
        }
        assert!(verified_gap, "could not observe an un-stalled >300 us inter-request gap");
    }

    // Issue a follow-up request and verify it completes cleanly.
    let slot = shape.slot(step);
    layer.request(step, &[(0, 0, 1.0, 0)], &x);
    wait_site_answer(layer, slot, step);
    step += 1;

    // With no further requests during the flight, the noticer eventually parks
    // instead of burning CPU indefinitely.
    until(|| handle.inner.noticer_parked.load(Ordering::Acquire));

    // Explicit wake + request still completes promptly after parking.
    let slot = shape.slot(step);
    layer.request(step, &[(0, 0, 1.0, 0)], &x);
    handle.wake_noticer();
    wait_site_answer(layer, slot, step);

    // Dropping the flight releases noticing and parks all workers cleanly.
    drop(flight);
    until(|| !handle.inner.site.has_noticer() && !handle.inner.noticer_parked.load(Ordering::Acquire));
}
