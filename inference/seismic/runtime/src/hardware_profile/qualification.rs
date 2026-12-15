//! Opt-in live qualification. Open the requested executor, force a new
//! measurement into an isolated store, then verify exact reuse on that device.
use super::services::ServiceTraces;
use super::{ArtifactKey, ArtifactStore, Calibration, OpenedKind, Origin, load_or_probe};
use crate::{api::tensor::TensorInner, devices::Devices, memory::Charges};
use seismic_lang::{registry, types::DType};
use seismic_native_target::MemoryStore;
use seismic_operand::{
    CalibrationRecord, CpuScalarOp, DevicePhysics, ExecutionPhysics, GpuPhysics, MemoryPhysics,
    PhysicalService,
};
use std::sync::Mutex;

#[derive(Default)]
struct ProbeStore {
    memory: MemoryStore,
    writes: Mutex<Vec<ArtifactKey>>,
    hits: Mutex<Vec<ArtifactKey>>,
}

impl ArtifactStore for ProbeStore {
    fn get(&self, namespace: &str, key: &ArtifactKey) -> Option<Vec<u8>> {
        let value = self.memory.get(namespace, key)?;
        self.hits.lock().unwrap().push(key.clone());
        Some(value)
    }

    fn put(&self, namespace: &str, key: &ArtifactKey, bytes: &[u8]) {
        self.memory.put(namespace, key, bytes);
        self.writes.lock().unwrap().push(key.clone());
    }
}

#[derive(serde::Deserialize)]
struct Point {
    groups: u32,
    threads: u32,
    work_per_thread: u64,
    seconds: [f64; 3],
    median_rate_bits: u64,
}

impl Point {
    fn rates(&self) -> [f64; 3] {
        let work = self.groups as f64 * self.threads as f64 * self.work_per_thread as f64;
        let mut rates = self.seconds.map(|seconds| {
            assert!(seconds > 0. && seconds.is_finite());
            work / (seconds * 1e9)
        });
        rates.sort_by(f64::total_cmp);
        assert!(rates[0] > 0. && rates[2].is_finite());
        rates
    }
}

fn confirm(traces: &ServiceTraces, physics: &DevicePhysics, key: PhysicalService) {
    let mut responses = traces
        .iter()
        .filter(|(name, _)| name == "grid_response")
        .map(|(_, json)| serde_json::from_str::<(PhysicalService, Vec<Point>)>(json).unwrap())
        .filter(|(service, _)| *service == key);
    let (_, points) = responses.next().expect("missing search trace");
    assert!(responses.next().is_none());
    let mut confirmations = traces
        .iter()
        .filter(|(name, _)| name == "grid_confirmation")
        .map(|(_, json)| serde_json::from_str::<(PhysicalService, Point, Point)>(json).unwrap())
        .filter(|(service, ..)| *service == key);
    let (_, single, parallel) = confirmations
        .next()
        .expect("missing independent confirmation");
    assert!(confirmations.next().is_none());
    assert_eq!(single.groups, 1);
    assert!(parallel.groups > 1);
    assert_eq!(single.threads, parallel.threads);
    for point in [&single, &parallel] {
        assert!(points
            .iter()
            .any(|p| p.groups == point.groups && p.threads == point.threads));
    }
    // Decimal parsing may perturb the last bit. This is a roundtrip
    // arithmetic check, independent of variation between dispatches.
    for point in points.iter().chain([&single, &parallel]) {
        let median = f64::from_bits(point.median_rate_bits);
        assert!((median / point.rates()[1] - 1.).abs() <= 8. * f64::EPSILON);
    }
    let _many = f64::from_bits(parallel.median_rate_bits);
    if key == PhysicalService::WorkgroupMemory {
        assert!(physics.get(key).unwrap() > 0.0);
    }
}

/// Predictions must remain distinct from exact traversal receipts. Remove a
/// real interior point and the largest point to exercise both model regimes
/// without making any assumption about measured cache ordering or variance.
fn check_read_model(
    physics: &DevicePhysics,
    reads: &seismic_operand::OperationalReads,
    kind: &OpenedKind,
) {
    use seismic_operand::ReadTraversal;
    let observed = reads.observations();
    let first = observed[0].key();
    match (kind, first) {
        (OpenedKind::Cpu(cpu), ReadTraversal::WorkerPool { workers, .. }) => {
            assert_eq!(workers as usize, cpu.executor().workers());
        }
        (OpenedKind::Cpu(_), _) | (_, ReadTraversal::WorkerPool { .. }) => {
            panic!("working-set traversal differs from the opened executor");
        }
        (_, ReadTraversal::Grid(_)) => {}
    }
    for observation in observed {
        let bytes = observation.key().bytes();
        assert_eq!(first.with_bytes(bytes), observation.key());
        let rates = observation.samples_bytes_per_ns();
        let rate = reads.rate(bytes);
        let first_pass = reads.cost(bytes, bytes).first_pass_ns();
        let repeated = reads.cost(bytes, 2 * bytes);
        assert_eq!(
            first_pass.includes_dispatch(),
            observation.includes_dispatch()
        );
        assert_eq!(first_pass.nominal(), bytes as f64 / rate.nominal());
        if let Some(rep) = repeated.resolved() {
            assert!(rep.nominal().is_finite() && rep.nominal() >= first_pass.nominal());
            if matches!(kind, OpenedKind::Cpu(_)) {
                assert!(!rep.includes_dispatch());
                assert!((rep.nominal() / first_pass.nominal() - 2.).abs() <= 8. * f64::EPSILON);
            }
        }
        assert_eq!(
            [rate.lo(), rate.nominal(), rate.hi()],
            [rates[0], rates[2], rates[4]]
        );
    }
    let unseen = first.with_bytes(first.bytes() + 16);
    assert!(reads.at(unseen).is_err());
    assert_eq!(reads.rate(unseen.bytes()), reads.rate(first.bytes()));
    if observed.len() >= 3 {
        for removed in [0, 1] {
            let mut training = observed.to_vec();
            let held = training.remove(removed);
            let subset = physics
                .spec()
                .calibrate_with_launch(
                    false,
                    false,
                    training,
                    Ok(physics.launch_rate()),
                    |key| physics.get_samples(key).map_err(|e| e.to_string()),
                )
                .unwrap();
            assert_eq!(subset.launch_origin(), physics.launch_origin());
            let MemoryPhysics::Operational { curve: model, .. } = subset.memory() else {
                panic!("held-out data changed attribution")
            };
            assert!(model.at(held.key()).is_err());
            check_price(&subset, held.key().bytes());
            let prediction = model.rate(held.key().bytes());
            assert!(prediction.nominal().is_finite() && prediction.nominal() > 0.);
            if removed == 0 {
                assert_eq!(prediction, model.rate(observed[1].key().bytes()));
            } else {
                let a = observed[0].samples_bytes_per_ns()[2];
                let b = observed[2].samples_bytes_per_ns()[2];
                let ratio = prediction.nominal() / a.max(b);
                assert!(ratio <= 1. + 8. * f64::EPSILON);
                assert!(prediction.nominal() / a.min(b) >= 1. - 8. * f64::EPSILON);
            }
            let samples = model.interpolated_samples(held.key().bytes());
            let extrapolated = model.extrapolates(held.key().bytes());
            let measured = held.samples_bytes_per_ns();
            let relative_error = prediction.nominal() / measured[2] - 1.;
            assert_eq!(prediction.nominal(), samples.nominal());
            eprintln!(
                "held out {:?} measured {measured:?} relative_error={relative_error} \
                 extrapolated={extrapolated} sample_projection={samples:?} response_sensitivity={prediction:?}",
                held.key(),
            );
        }
    }
}

/// Exercise the production evaluator with nonzero independent demand and
/// serialized events. A complete census that cannot price this fails here.
fn check_price(physics: &DevicePhysics, bytes: u64) {
    use seismic_schedule::planner::{
        ComputeDemand, EventDemand, ResourceServiceDemand, evaluate_resource_services,
    };
    use PhysicalService::*;
    let rate = |key| physics.get(key).unwrap();
    let groups = matches!(physics.execution(), ExecutionPhysics::Gpu(_));
    let demand = ResourceServiceDemand {
        compute: ComputeDemand::vector_fp32(2048.),
        dram_bytes: bytes / 2,
        l2_bytes: bytes - bytes / 2,
        smem_read_bytes: if groups { 128 } else { 0 },
        smem_write_bytes: if groups { 256 } else { 0 },
        barrier_count: EventDemand::Exact(if groups { 2 } else { 0 }),
        lsu_service_bytes: 512,
        launch_count: 1,
        ..Default::default()
    };
    let quote =
        evaluate_resource_services(&demand, physics).expect("complete optimized service price");
    let per_us = |key| rate(key) * 1000.;
    assert_eq!(quote.compute_us, demand.compute.vector_fp32_ops() / per_us(VectorF32));
    assert_eq!(
        quote.lsu_us,
        demand.lsu_service_bytes as f64 / per_us(LoadStore)
    );
    assert_eq!(quote.launch_us, rate(Launch) / 1000.);
    if groups {
        assert_eq!(quote.smem_us, 384. / per_us(WorkgroupMemory));
        let barrier = 2. * (rate(WorkgroupBarrier) / 1000.);
        let expected = if physics
            .get_samples(WorkgroupBarrier)
            .unwrap()
            .includes_dispatch()
        {
            (0., barrier)
        } else {
            (barrier, 0.)
        };
        assert_eq!((quote.barrier_us, quote.inclusive_barrier_us), expected);
    }
    match physics.memory() {
        MemoryPhysics::Operational { curve: reads, .. } => {
            assert_eq!((quote.dram_us, quote.l2_us), (0., 0.));
            assert_eq!(
                quote.working_set_us,
                reads.cost(bytes, bytes).first_pass_ns().nominal() / 1000.
            );
        }
        MemoryPhysics::Attributed { .. } => {
            assert_eq!(quote.working_set_us, 0.);
            assert_eq!(quote.dram_us, demand.dram_bytes as f64 / per_us(DramRead));
            assert_eq!(quote.l2_us, demand.l2_bytes as f64 / per_us(L2Read));
        }
    }
    let mut longest = [0.0_f64; 2];
    let mut add = |samples: seismic_operand::SampledRate, cost: f64| {
        let i = usize::from(samples.includes_dispatch());
        longest[i] = longest[i].max(cost);
    };
    add(physics.vector_f32_samples(), quote.compute_us);
    add(physics.load_store_samples(), quote.lsu_us);
    if groups {
        add(physics.get_samples(WorkgroupMemory).unwrap(), quote.smem_us);
    }
    match physics.memory() {
        MemoryPhysics::Operational { curve: reads, .. } => {
            add(reads.cost(bytes, bytes).first_pass_ns(), quote.working_set_us)
        }
        MemoryPhysics::Attributed { .. } => {
            add(physics.get_samples(DramRead).unwrap(), quote.dram_us);
            add(physics.get_samples(L2Read).unwrap(), quote.l2_us);
        }
    }
    let [body, inclusive] = longest;
    assert_eq!(
        quote.total_us,
        (body + quote.launch_us)
            .max(inclusive)
            .max(quote.inclusive_barrier_us)
            + quote.barrier_us
    );
    assert!(quote.total_us.is_finite() && quote.total_us > 0.);
    eprintln!("priced {bytes} bytes with measured services {quote:?}");
}

fn receipt(phase: &str, calibration: &Calibration) {
    let launch = calibration.physics.launch_rate();
    assert_eq!(calibration.profile.launch_rate().unwrap(), launch);
    eprintln!(
        "calibration phase={phase} revision={} profile={:?} services={:?} profile_id={} launch={launch:?}",
        super::HARDWARE_PROBE_REV,
        calibration.profile_origin,
        calibration.services_origin,
        calibration.service_key.as_str(),
    );
}

fn check(phase: &str, calibration: &Calibration, kind: &OpenedKind) {
    receipt(phase, calibration);
    let profile = &calibration.profile;
    let physics = calibration.physics.as_ref();
    let spec = physics.spec();
    use PhysicalService::*;
    eprintln!("profile {profile:?}");
    profile.validate().expect("valid observed profile");
    let required = physics.required_services();
    eprintln!("required {required:?}");
    check_price(physics, 4096);
    let mut census = std::collections::HashSet::from([LoadStore, Launch, VectorF32]);
    for key in &required {
        let value = physics.get(*key).unwrap();
        let samples = physics.get_samples(*key).unwrap();
        assert_eq!(samples.nominal(), value);
        assert!(samples.sample_count() > 0 && samples.lo() > 0. && samples.hi().is_finite());
        assert!(samples.lo() <= value && value <= samples.hi());
        let unit = match key {
            DramRead | L2Read | LoadStore | WorkgroupMemory => "bytes/ns",
            WorkgroupBarrier | SubgroupBarrier | Launch => "ns/event",
            VectorF32 | Matrix(_) | PackedIntDot(..) => "ops/ns",
            CpuScalar(..) | CpuQ8(..) => "packets/ns",
            CpuTileSession => "tile sessions/ns",
            GpuScalar(_) => "evaluations/ns",
            GpuGroup => "one-thread groups/ns",
            GpuFmaStep => "dependent FMA steps/ns on one group",
            GpuFmaWave => "group-wide FMA steps/ns on confirmed grid",
        };
        eprintln!("{key:?} {value} {unit}");
        assert!(value.is_finite() && value > 0., "{key:?} {value}");
    }
    match physics.memory() {
        MemoryPhysics::Attributed { .. } => {
            census.extend([DramRead, L2Read]);
            assert_eq!(
                physics.get_samples(DramRead).unwrap(),
                profile.dram_samples().unwrap()
            );
            assert_eq!(
                physics.get_samples(L2Read).unwrap(),
                profile.worker_samples(L2Read).unwrap()
            );
        }
        MemoryPhysics::Operational {
            dram_read,
            l2_read,
            curve: reads,
        } => {
            assert!(!reads.observations().is_empty());
            assert_eq!(reads.observations(), profile.working_set_reads.as_slice());
            if dram_read.is_some() {
                census.insert(DramRead);
                assert_eq!(
                    physics.get_samples(DramRead).unwrap(),
                    profile.dram_samples().unwrap()
                );
            } else {
                assert!(physics.get(DramRead).is_err());
            }
            if l2_read.is_some() {
                census.insert(L2Read);
                assert_eq!(
                    physics.get_samples(L2Read).unwrap(),
                    profile.worker_samples(L2Read).unwrap()
                );
            } else {
                assert!(physics.get(L2Read).is_err());
            }
            for observation in reads.observations() {
                let key = observation.key();
                let samples = observation.samples_bytes_per_ns();
                assert!(samples.is_sorted() && samples.iter().all(|x| x.is_finite() && *x > 0.));
                assert_eq!(reads.at(key).unwrap(), observation);
                eprintln!("primed read {key:?} {samples:?} bytes/ns");
            }
            check_read_model(physics, reads, kind);
        }
    }
    assert_eq!(physics.launch_rate(), profile.launch_rate().unwrap());
    assert!(!physics.launch_samples().includes_dispatch());
    let vector = physics.vector_f32_samples();
    assert_eq!(vector, profile.vector_f32_samples().unwrap());
    assert_eq!(physics.get(VectorF32).unwrap(), vector.nominal());
    assert!(vector.sample_count() > 0);
    eprintln!("VectorF32 within-protocol samples {vector:?} ops/ns");

    if matches!(kind, OpenedKind::Cpu(_)) {
        assert!(matches!(physics.execution(), ExecutionPhysics::Cpu(_)));
        for op in spec.gpu_scalar_ops() {
            assert!(physics.get(GpuScalar(op)).is_err());
        }
        for active in 1..=spec.cpu_simd_lanes().unwrap() {
            for op in CpuScalarOp::ALL {
                let key = CpuScalar(op, active);
                census.insert(key);
                let sample = physics.get_samples(key).unwrap();
                assert!(!sample.includes_dispatch());
            }
        }
        for key in [
            WorkgroupMemory,
            WorkgroupBarrier,
            SubgroupBarrier,
            GpuGroup,
            GpuFmaStep,
            GpuFmaWave,
        ] {
            assert!(physics.get(key).is_err(), "extraneous {key:?}");
        }
    } else {
        let ExecutionPhysics::Gpu(gpu) = physics.execution() else {
            panic!("GPU opening must produce ExecutionPhysics::Gpu");
        };
        census.extend([
            WorkgroupMemory,
            WorkgroupBarrier,
            GpuGroup,
            GpuFmaStep,
            GpuFmaWave,
        ]);
        assert!(physics.get(WorkgroupMemory).is_ok());
        assert!(physics.get(WorkgroupBarrier).is_ok());
        match gpu {
            GpuPhysics::Subgroups { .. } => {
                census.insert(SubgroupBarrier);
                assert!(physics.get(SubgroupBarrier).is_ok());
            }
            GpuPhysics::Workgroups { .. } => {
                assert!(physics.get(SubgroupBarrier).is_err());
            }
        }
        for op in spec.gpu_scalar_ops() {
            let key = GpuScalar(op);
            census.insert(key);
            assert!(physics.get(key).is_ok(), "missing GPU scalar {op:?}");
        }
        for op in CpuScalarOp::ALL {
            assert!(physics.get(CpuScalar(op, 1)).is_err());
        }
    }

    // Single-authority matrix atoms and packed dots.
    for legal in spec.legal_matrix_atoms() {
        let key = Matrix(legal.id());
        census.insert(key);
        let measured = physics.matrix(legal).unwrap();
        assert_eq!(measured.capability_index(), legal.capability_index());
        assert_eq!(measured.chosen_width(), legal.chosen_width());
        assert_eq!(measured.atom(), legal.spec());
        assert_eq!(measured.ops_per_ns(), physics.get_samples(key).unwrap());
    }
    for legal in spec.legal_packed_dots() {
        let key = PackedIntDot(legal.capability_index(), legal.sign());
        census.insert(key);
        let measured = physics
            .packed_dots()
            .iter()
            .find(|m| m.index == legal.capability_index() && m.sign == legal.sign())
            .unwrap();
        assert_eq!(&measured.instruction, legal.spec());
        assert_eq!(measured.ops_per_ns, physics.get_samples(key).unwrap());
    }
    if spec.amx_tile_input().is_some() {
        assert!(!physics.get_samples(CpuTileSession).unwrap().includes_dispatch());
        census.insert(CpuTileSession);
    }
    if spec.cpu_q8_dot().is_some() {
        for valid in 1..=seismic_lang::cpu::CPU_Q8_GROUP as u32 {
            let key = CpuQ8(valid);
            let sample = physics.get_samples(key).unwrap();
            assert!(!sample.includes_dispatch());
            census.insert(key);
        }
    }
    assert_eq!(required.len(), census.len(), "missing or duplicate service");
    assert_eq!(
        required
            .into_iter()
            .collect::<std::collections::HashSet<_>>(),
        census
    );
}

#[test]
#[ignore = "live calibration on the backend explicitly requested by mrig"]
fn opened_executor_measures_every_required_service() {
    let requested = registry::requested_test_backend();
    registry::record_test_asked(requested);
    let backend = requested.expect("qualify one requested backend");
    let devices = Devices::discover(&[]).unwrap();
    let device = devices.open_backend(backend).unwrap();
    let info = device.info();
    assert_eq!(info.backend(), backend);
    let topology = device.topology();
    let identity = topology.executor_identity(info.id()).unwrap();
    let physical = topology.physical_device(info.physical()).unwrap();
    eprintln!(
        "backend {backend:?}, executor {identity:?}, cache {:?}",
        physical.cache()
    );

    // The ordinary open may reuse a user-store hit. This first pass cannot.
    let store = ProbeStore::default();
    let read = || {
        load_or_probe(
            &store,
            &identity,
            physical,
            info,
            &device.kind,
            device.properties(),
            &device.programs,
            &device.memory,
        )
        .unwrap()
    };
    let fresh = read();
    assert_eq!(fresh.profile_origin, Origin::Measured);
    assert_eq!(fresh.services_origin, Origin::Measured);
    let physics = fresh.physics.as_ref();
    check("private-fresh", &fresh, &device.kind);

    // Exercise a real device transfer of the complete calibration record.
    // Keep all f64 bits and context bytes intact, including a partial word.
    let primary = super::hardware_profile_key(&identity, super::HARDWARE_PROBE_REV);
    let writes = store.writes.lock().unwrap().clone();
    assert_eq!(
        writes.len(),
        2,
        "expected profile and complete service record"
    );
    assert!(writes.contains(&primary));
    let secondary = &fresh.service_key;
    assert!(writes.contains(secondary));
    let mut bytes = store
        .memory
        .get(crate::probes::NAMESPACE, secondary)
        .unwrap();
    let (record, traces): (CalibrationRecord, ServiceTraces) =
        postcard::from_bytes(&bytes).unwrap();
    assert_eq!(record, physics.observations());
    for (name, trace) in &traces {
        eprintln!("probe {name} {trace}");
    }
    if !matches!(&device.kind, OpenedKind::Cpu(_)) {
        confirm(&traces, physics, PhysicalService::GpuFmaWave);
        for key in [
            PhysicalService::GpuGroup,
            PhysicalService::GpuFmaStep,
            PhysicalService::GpuFmaWave,
        ] {
            let mut matching = traces
                .iter()
                .filter(|(name, _)| name == "gpu_issue_contrast")
                .map(|(_, json)| {
                    serde_json::from_str::<(PhysicalService, u32, super::protocol::Paired)>(json)
                        .unwrap()
                })
                .filter(|(k, _, _)| *k == key);
            let (_, per_iteration, trial) = matching.next().expect("ordered GPU issue trial");
            assert!(matching.next().is_none());
            let (expected_short, _) = super::services::contrast_arms(trial.long())
                .expect("qualified GPU issue contrast must have long >= 2");
            assert_eq!(trial.short(), expected_short);
            if key == PhysicalService::GpuFmaWave {
                assert!(per_iteration > 1);
            } else {
                assert_eq!(per_iteration, 1);
            }
            let work = f64::from(per_iteration);
            let full = super::protocol::WatchdogPolicy::gpu_full_window();
            let restored = trial
                .differential(work, full)
                .unwrap()
                .unwrap_or_else(|| trial.achieved(work, full).unwrap());
            let actual = physics.get_samples(key).unwrap();
            assert_eq!(actual.includes_dispatch(), restored.includes_dispatch());
            assert_eq!(actual.sample_count(), restored.sample_count());
        }
        confirm(&traces, physics, PhysicalService::WorkgroupMemory);
    }
    let length = bytes.len();
    bytes.resize(length.next_multiple_of(4), 0);
    let payload = TensorInner::from_host(
        &Charges::tally(&device),
        registry::dense(DType::U32),
        &[(bytes.len() / 4) as u64],
        &bytes,
    )
    .unwrap();
    let result = payload.read_to_host().unwrap();
    assert_eq!(result, bytes);
    let (received, received_traces): (CalibrationRecord, ServiceTraces) =
        postcard::from_bytes(&result[..length]).unwrap();
    assert_eq!(received_traces, traces);
    let restored = physics.spec().restore_calibration(received).unwrap();
    assert_eq!(&restored, physics);

    assert!(store.hits.lock().unwrap().is_empty());
    let warm = read();
    assert_eq!(
        *store.writes.lock().unwrap(),
        writes,
        "warm pass remeasured"
    );
    assert_eq!(
        *store.hits.lock().unwrap(),
        vec![primary, secondary.clone()],
        "warm pass missed stored evidence"
    );
    assert_eq!(warm.profile_origin, Origin::Restored);
    assert_eq!(warm.services_origin, Origin::Restored);
    assert_eq!(warm.service_key, fresh.service_key);
    assert_eq!(warm.profile, fresh.profile);
    assert_eq!(warm.physics, fresh.physics);
    receipt("private-reload", &warm);

    // The original open can reuse a different valid calibration.
    check("device-open", &device.calibration, &device.kind);
}

/// Deliberately outside the calibration sweep. Anchor revisits measure drift
/// between the frozen curve and the independent allocation in each order.
#[test]
#[ignore = "V710 Vulkan blind interpolation and same-dispatch reuse via mrig"]
fn v710_blind_interpolation_72_and_144_mib() {
    use super::{
        CheckedOutput, DirectLaunchAbi, PreparedGpuProbe, STAGING_BYTES, allocate_probe_buffer,
        emit_probe_for_backend, emit_stream_bw, host_scratch, init_stream_probe_buffer,
        oracle_charge, protocol, stream, submit_gpu_batch, traversal,
    };
    use seismic_operand::ReadTraversal;

    const MIB: u64 = 1 << 20;
    const SIZES: [u64; 5] = [48, 72, 96, 144, 192];
    let backend = registry::requested_test_backend();
    registry::record_test_asked(backend);
    assert_eq!(backend, Some(registry::BackendName::Vulkan));
    let devices = Devices::discover(&[]).unwrap();
    let device = devices.open_backend(backend.unwrap()).unwrap();
    let info = device.info();
    let topology = device.topology();
    let identity = topology.executor_identity(info.id()).unwrap();
    let physical = topology.physical_device(info.physical()).unwrap();
    let Calibration {
        profile, physics, ..
    } = load_or_probe(
        &ProbeStore::default(),
        &identity,
        physical,
        info,
        &device.kind,
        device.properties(),
        &device.programs,
        &device.memory,
    )
    .unwrap();
    let curve = physics.memory().curve();
    let first = curve.observations()[0].key();
    let ReadTraversal::Grid(grid) = first else {
        panic!("expected grid reads");
    };
    assert_eq!(grid.bytes, 192 * MIB);
    assert_eq!(
        (grid.grid_ctas, grid.block_threads, grid.subgroup_width),
        (384, 256, 32)
    );
    assert_eq!(curve.observations(), profile.working_set_reads.as_slice());
    eprintln!("blind executor={identity:?} grid={grid:?}");
    for mib in SIZES {
        let bytes = mib * MIB;
        // Half-octave knots now directly cover 72 and 144 MiB on 192 MiB.
        assert!(curve.at(first.with_bytes(bytes)).is_ok());
        let one = curve.cost(bytes, bytes).first_pass_ns();
        let two = curve.cost(bytes, 2 * bytes);
        let marginal_ns = two.resolved().map(|t| t.nominal() - one.nominal());
        let separate_ns = 2. * one.nominal();
        let upper = curve
            .observations()
            .iter()
            .rev()
            .find(|o| o.key().bytes() >= bytes)
            .unwrap();
        let upper_knot_ns = bytes as f64 / upper.samples_bytes_per_ns()[2];
        eprintln!(
            "prediction mib={mib} one_ns={one:?} two_ns={two:?} marginal_ns={marginal_ns:?} separate_ns={separate_ns} upper_knot_ns={upper_knot_ns}"
        );
    }

    let largest = grid.bytes;
    let block = grid.block_threads;
    let lanes = grid.grid_ctas * u64::from(block);
    let output = lanes * 4;
    let alloc = |bytes| {
        allocate_probe_buffer(&device.kind, &device.memory, &[bytes])
            .unwrap()
            .0
    };
    let sink = alloc(output);
    let source = alloc(largest);
    let mut stage = host_scratch::<u8>(&device.memory, STAGING_BYTES).unwrap();
    init_stream_probe_buffer(&source, largest, &mut stage).unwrap();
    let _charge = oracle_charge(&device.memory, 2 * 3 * output).unwrap();
    let source_probe = emit_probe_for_backend(
        physics.spec(),
        "seismic_probe_stream_bw",
        DirectLaunchAbi::new(2, 3),
        block,
        |b| emit_stream_bw(b, block, grid.subgroup_width, true),
        |b| emit_stream_bw(b, block, grid.subgroup_width, true),
        |b| emit_stream_bw(b, block, grid.subgroup_width, true),
    )
    .unwrap();
    let probe = PreparedGpuProbe::prepare_one(&device.kind, &device.programs, &source_probe)
        .unwrap();

    for reverse in [false, true] {
        let mut sizes = SIZES;
        if reverse {
            sizes.reverse();
        }
        for mib in sizes {
            let bytes = mib * MIB;
            let mut oracles = [1, 2].map(|passes| {
                CheckedOutput::new(traversal::read_output(bytes, lanes, block, passes))
            });
            let mut dispatch = |passes: u64| -> Result<f64, String> {
                let oracle = &mut oracles[passes as usize - 1];
                oracle.poison(&sink, output as usize)?;
                let submit = submit_gpu_batch(
                    &device.kind,
                    &probe,
                    &[&[&source, &sink]],
                    false,
                    &[bytes / 16, passes, lanes],
                    [grid.grid_ctas, 1, 1],
                    [u64::from(block), 1, 1],
                    1,
                )
                .map_err(|e| e.to_string())?;
                let seconds = submit().map_err(|e| e.to_string())?;
                oracle.verify(&sink, output as usize)?;
                protocol::positive(seconds)
            };

            // Run exactly one size through the production prime + five reads.
            let mut raw = Vec::new();
            stream::measure_observed(
                bytes,
                physical.cache(),
                bytes,
                16,
                |_| {
                    let seconds = dispatch(1)?;
                    raw.push(seconds);
                    Ok::<_, String>(seconds)
                },
                Some(&mut |_, _| Ok(())),
            )
            .unwrap();
            // Keep each dispatch separately checked. Sum only device durations,
            // excluding the poison and verification between two submissions.
            for split in [reverse, !reverse] {
                let mut arms = Vec::new();
                let trials = protocol::series(1, &[2], |passes| {
                    let a = dispatch(if split { 1 } else { passes })?;
                    arms.push(a);
                    if split && passes == 2 {
                        let b = dispatch(1)?;
                        arms.push(b);
                        Ok(a + b)
                    } else {
                        Ok(a)
                    }
                })
                .unwrap();
                let trial = &trials[0];
                eprintln!(
                    "blind sample reverse={reverse} mib={mib} split={split} prime_and_five_s={raw:?} pilots_s={:?} paired_s={:?} contrast_s={:?} dispatch_s={arms:?}",
                    trial.pilots(),
                    trial.seconds(),
                    trial
                        .differences(protocol::WatchdogPolicy::gpu_full_window())
                        .unwrap()
                );
            }
        }
    }
    // Direct probe submissions bypass the usual executor recorder.
    device.ran_work();
    assert_eq!(curve.observations(), profile.working_set_reads.as_slice());
}
