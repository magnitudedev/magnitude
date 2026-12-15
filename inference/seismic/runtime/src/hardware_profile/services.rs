//! One complete measurement pass per opened execution context. Discovery
//! profiles remain useful diagnostics when a probe fails. Only complete
//! observations may be persisted as selection evidence.

use super::{
    ArtifactKey, ArtifactStore, DevicePrograms, DeviceSpec, DeviceStores, HARDWARE_PROBE_REV,
    HardwareProfile, Identity, OpenedKind, Origin,
};
use seismic_operand::{
    CalibrationFailure, DevicePhysics, MemoryPhysics, PhysicalService, SampledRate,
};

mod cpu;
mod cuda;
mod gpu_scalar;
mod issue;
#[cfg(target_os = "macos")]
mod metal;
mod occupancy;
pub(super) use occupancy::contrast_arms;
pub mod port_incidence;
mod scalar;
#[cfg(not(target_os = "macos"))]
mod vulkan;
mod workgroup;

pub(super) type ServiceTraces = Vec<(String, String)>;

struct ProbeContext<'a> {
    kind: &'a OpenedKind,
    programs: &'a DevicePrograms,
    memory: &'a DeviceStores,
    spec: &'a DeviceSpec,
    profile: &'a HardwareProfile,
    traces: std::cell::RefCell<ServiceTraces>,
    gpu_fma: std::cell::OnceCell<Result<occupancy::FmaMeasurements, String>>,
    gpu_scalar_probes: std::cell::OnceCell<Result<gpu_scalar::PreparedScalarProbes, String>>,
    cpu_programs: cpu::ScalarPrograms,
    q8: std::cell::OnceCell<cpu::NativeProgram>,
}

impl ProbeContext<'_> {
    fn record(&self, name: &str, data: impl serde::Serialize) {
        let data = serde_json::to_string(&data).expect("probe traces serialize");
        self.traces.borrow_mut().push((name.to_owned(), data));
    }

    fn common(&self, service: PhysicalService) -> Result<SampledRate, String> {
        use PhysicalService::*;
        let hp = self.profile;
        match service {
            DramRead => hp.dram_samples(),
            L2Read => {
                if self.spec.reported_l2_capacity_bytes().is_some() {
                    hp.worker_samples(L2Read)
                } else {
                    Err("no qualified cache-resident read measurement".into())
                }
            }
            Launch => hp.launch_ns_samples(),
            VectorF32 => hp.vector_f32_samples(),
            Matrix(id) => {
                let legal = self
                    .spec
                    .legal_matrix_atom(id)
                    .ok_or_else(|| format!("matrix atom {id:?} is not legal for this device"))?;
                hp.matrix.samples(legal.spec(), legal.chosen_width())
            }
            LoadStore | PackedIntDot(..) | WorkgroupMemory | WorkgroupBarrier | SubgroupBarrier
            | CpuScalar(..) | CpuQ8(..) | CpuTileSession | GpuScalar(..) | GpuGroup
            | GpuFmaStep | GpuFmaWave => unreachable!("these require backend probes"),
        }
    }

    fn measure(&self, service: PhysicalService) -> Result<SampledRate, String> {
        match self.kind {
            OpenedKind::Cpu(_) => cpu::measure(self, service),
            OpenedKind::Cuda(_) => cuda::measure(self, service),
            #[cfg(target_os = "macos")]
            OpenedKind::Metal(_) => metal::measure(self, service),
            #[cfg(not(target_os = "macos"))]
            OpenedKind::Vulkan(_) => vulkan::measure(self, service),
        }
    }
}

/// Binds the service cache and receipt to the ordered primary observations.
pub(super) fn service_key(
    identity: &Identity,
    scope: &str,
    profile: &HardwareProfile,
) -> ArtifactKey {
    ArtifactKey::of(&[
        crate::probes::NAMESPACE.as_bytes(),
        b"measured_physics",
        &HARDWARE_PROBE_REV.to_le_bytes(),
        &postcard::to_allocvec(identity).expect("executor identity serializes"),
        scope.as_bytes(),
        &postcard::to_allocvec(profile).expect("hardware observations serialize"),
    ])
}

/// Exhaustive outcome of checking the persisted service calibration cache.
enum ServiceCacheLookup {
    /// Cached `DevicePhysics` decoded and matched every primary profile invariant.
    Restored(Box<DevicePhysics>),
    /// No entry existed in the store under the service key.
    Absent,
    /// An entry existed but failed to decode, restore, or match the primary profile.
    Damaged,
}

#[allow(clippy::too_many_arguments)]
fn lookup_cached_physics(
    store: &dyn ArtifactStore,
    namespace: &str,
    key: &ArtifactKey,
    spec: &DeviceSpec,
    profile: &HardwareProfile,
    attributed: bool,
    dram_sample: Option<SampledRate>,
    l2_sample: Option<SampledRate>,
) -> ServiceCacheLookup {
    let Some(bytes) = store.get(namespace, key) else {
        return ServiceCacheLookup::Absent;
    };
    if let Ok((entries, _)) =
        postcard::from_bytes::<(seismic_operand::CalibrationRecord, ServiceTraces)>(&bytes)
    {
        if let Ok(measured) = spec.restore_calibration(entries) {
            let matched = match measured.memory() {
                MemoryPhysics::Attributed {
                    dram_read,
                    l2_read,
                    l2_capacity_bytes,
                    curve,
                } => {
                    attributed
                        && Some(*l2_capacity_bytes) == spec.reported_l2_capacity_bytes()
                        && curve.observations() == profile.working_set_reads.as_slice()
                        && Some(*dram_read) == dram_sample
                        && Some(*l2_read) == l2_sample
                }
                MemoryPhysics::Operational {
                    dram_read,
                    l2_read,
                    curve,
                } => {
                    !attributed
                        && curve.observations() == profile.working_set_reads.as_slice()
                        && *dram_read == dram_sample
                        && *l2_read == l2_sample
                }
            };
            if matched
                && profile.vector_f32_samples() == Ok(measured.vector_f32_samples())
                && profile.launch_rate() == Ok(measured.launch_rate())
            {
                return ServiceCacheLookup::Restored(Box::new(measured));
            }
        }
    }
    ServiceCacheLookup::Damaged
}

pub(super) fn calibrate(
    store: &dyn ArtifactStore,
    identity: &Identity,
    scope: &str,
    kind: &OpenedKind,
    programs: &DevicePrograms,
    memory: &DeviceStores,
    profile: &HardwareProfile,
    spec: &DeviceSpec,
) -> Result<(DevicePhysics, Origin, ArtifactKey), CalibrationFailure> {
    let dram_sample = profile.dram_samples().ok();
    let l2_sample = spec
        .reported_l2_capacity_bytes()
        .and_then(|_| profile.worker_samples(PhysicalService::L2Read).ok());
    let include_dram = dram_sample.is_some();
    let include_l2 = l2_sample.is_some();
    let attributed = include_dram && include_l2;

    let namespace = crate::probes::NAMESPACE;
    let key = service_key(identity, scope, profile);
    match lookup_cached_physics(
        store,
        namespace,
        &key,
        spec,
        profile,
        attributed,
        dram_sample,
        l2_sample,
    ) {
        ServiceCacheLookup::Restored(measured) => {
            return Ok((*measured, Origin::Restored, key));
        }
        ServiceCacheLookup::Damaged => {
            crate::probes::record_probe_miss();
            crate::probes::record_probe_run();
        }
        ServiceCacheLookup::Absent => {
            crate::probes::record_probe_run();
        }
    }

    let ctx = ProbeContext {
        kind,
        programs,
        memory,
        spec,
        profile,
        traces: Default::default(),
        gpu_fma: Default::default(),
        gpu_scalar_probes: Default::default(),
        cpu_programs: Default::default(),
        q8: Default::default(),
    };
    let reads = profile.working_set_reads.clone();
    let calibration = spec.calibrate_with_launch(
        include_dram,
        include_l2,
        reads,
        profile.launch_rate(),
        |service| ctx.measure(service),
    );
    let traces = ctx.traces.into_inner();
    match calibration {
        Ok(measured) => {
            let bytes = postcard::to_allocvec(&(&measured, &traces))
                .expect("complete measurements serialize");
            store.put(namespace, &key, &bytes);
            Ok((measured, Origin::Measured, key))
        }
        Err(reason) => {
            tracing::warn!(?identity, %reason, ?traces, "device calibration failed");
            Err(reason)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware_profile::{MatrixMeasurements, StreamMeasurement};
    use seismic_native_target::MemoryStore;
    use seismic_topology::BackendName;

    #[test]
    fn service_cache_lookup_distinguishes_absent_damaged_and_restored() {
        let store = MemoryStore::default();
        let spec = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let width = spec.capabilities().subgroup.fixed_width_or_scalar();
        let reads = [32u64, 16]
            .into_iter()
            .map(|bytes| {
                seismic_operand::ReadObservation::new(
                    seismic_operand::PrimedGridRead {
                        bytes,
                        grid_ctas: 1,
                        block_threads: width,
                        subgroup_width: width,
                    },
                    [500.0; 5],
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let profile = HardwareProfile {
            stream: StreamMeasurement::from_reported_cache(64 << 20, 16 << 20, [123.45; 5]),
            working_set_reads: reads.clone(),
            launch_trials: Vec::new(),
            traversal_trials: Vec::new(),
            vector_samples: Vec::new(),
            l2_bw_gb_s: Some(456.78),
            vec_fp32_tflops: 1.234,
            matrix: MatrixMeasurements::fixture(2.345, Some(4.567)),
            launch_overhead_us: 1.234,
            l1d_bytes: 0,
        };
        let identity = Identity {
            physical: seismic_topology::PhysicalIdentity::Registry(1),
            backend: BackendName::Cuda,
            driver: "test".into(),
        };
        let key = service_key(&identity, "scope", &profile);
        let namespace = crate::probes::NAMESPACE;
        let dram_sample = profile.dram_samples().ok();
        let include_dram = dram_sample.is_some();

        // 1. Absent key -> `ServiceCacheLookup::Absent` (never misclassified as Damaged).
        assert!(matches!(
            lookup_cached_physics(
                &store,
                namespace,
                &key,
                &spec,
                &profile,
                false,
                dram_sample,
                None,
            ),
            ServiceCacheLookup::Absent
        ));

        // 2. Corrupt bytes -> `ServiceCacheLookup::Damaged`.
        store.put(namespace, &key, b"corrupt-service-bytes");
        assert!(matches!(
            lookup_cached_physics(
                &store,
                namespace,
                &key,
                &spec,
                &profile,
                false,
                dram_sample,
                None,
            ),
            ServiceCacheLookup::Damaged
        ));

        // 3. Valid persisted calibration -> `ServiceCacheLookup::Restored`.
        let physics = spec
            .calibrate_with_launch(
                include_dram,
                false,
                reads,
                profile.launch_rate(),
                |svc| match svc {
                    PhysicalService::DramRead => profile.dram_samples(),
                    PhysicalService::VectorF32 => profile.vector_f32_samples(),
                    _ => SampledRate::single(100.0),
                },
            )
            .unwrap();
        let bytes = postcard::to_allocvec(&(&physics, &ServiceTraces::new())).unwrap();
        store.put(namespace, &key, &bytes);
        match lookup_cached_physics(
            &store,
            namespace,
            &key,
            &spec,
            &profile,
            false,
            dram_sample,
            None,
        ) {
            ServiceCacheLookup::Restored(restored) => assert_eq!(*restored, physics),
            ServiceCacheLookup::Absent | ServiceCacheLookup::Damaged => {
                panic!("valid cached service record must restore")
            }
        }
    }
}
