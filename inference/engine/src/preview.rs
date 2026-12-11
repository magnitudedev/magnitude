//! Read-only load planning (integration spec §4.2, §7.3): which executor a
//! load of a resolved configuration would use and how much it claims at
//! startup, charged along the executor's placement. Opens no
//! device, reads no weight payload and allocates nothing; a load repeats
//! device resolution and makes live claims.

use crate::error::{classify_plan_on, classify_platform, PlanOutcome, PreviewError};
use crate::options::ExecutionManifest;
use crate::planning::{plan_banked, plan_resident, ExecutionPlanningError};
use magnitude_executor::{MemoryBudget, PlanForm};
use seismic::{BackendName, Devices, ExecutorSelector};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadPreview {
    /// The served context ceiling.
    pub context_tokens: u64,
    /// The primary executor a load would open (rank 0 for multi-device loads),
    /// by its cross-process identity.
    pub device: ExecutorSelector,
    /// All active executors a load would open, in rank order (`[device]` for
    /// single-device loads, every participating GPU for sharded loads).
    #[serde(default)]
    pub devices: Vec<ExecutorSelector>,
    pub backend: BackendName,
    /// The load's startup peak claim, across the stores of the executor's
    /// placement: resident weights, initial state, prepared resources and
    /// the startup transient. History growth is elastic and claimed as it
    /// grows, so it is not included.
    pub required_bytes: u64,
    /// The plan form decided once against the live memory budget (`Whole` vs
    /// `Streamed`), stamped onto `ExecutionManifest` before Prepare and Load.
    pub form: PlanForm,
}

fn internal(reason: impl Into<String>) -> PreviewError {
    PreviewError::Internal {
        reason: reason.into(),
    }
}

/// The output of `future`, which a host that does each step in its own
/// thread made of values already computed: it is ready at its first poll.
pub fn now<F: std::future::Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    match future.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())) {
        std::task::Poll::Ready(output) => output,
        std::task::Poll::Pending => panic!("a step done in this thread is ready at once"),
    }
}

impl ExecutionManifest {
    /// The native HIP decoder owns one resident sequence on one device. Qualify
    /// the model before preferring that device during automatic selection.
    pub(crate) fn hip_executor(&self, catalog: &Devices) -> Result<Option<seismic::Executor>, String> {
        use crate::options::{DeviceSelection, ResolvedMethod};
        use magnitude_executor::platform::{select, DeviceRequest};

        let request = self.primary_device_request();
        if let DeviceSelection::Mesh(devices) = &self.device_selection {
            if devices.len() > 1 && devices.iter().any(|d| d.backend() == BackendName::Hip) {
                return Err("native HIP supports a single device per load".into());
            }
        }
        let explicit = matches!(request, DeviceRequest::Backend(BackendName::Hip)
            | DeviceRequest::Selector(ExecutorSelector::Hip { .. }));
        if !explicit && (request != DeviceRequest::Automatic || !matches!(self.definition.family.0.as_str(), "lfm2" | "qwen4exp")) {
            return Ok(None);
        }

        let topology = catalog.topology();
        if !explicit && topology.executors().iter().any(|e| {
            matches!(e.backend(), BackendName::Cuda | BackendName::Metal)
                && matches!(e.availability(), seismic::Availability::Available)
        }) {
            return Ok(None);
        }
        let requested = if explicit { request } else { DeviceRequest::Backend(BackendName::Hip) };
        let candidate = select(&topology, self.path, requested).map_err(|e| e.to_string()).and_then(|info| {
            if self.model.method != ResolvedMethod::Plain || self.model.numerical_profile.is_some() {
                return Err("native HIP requires plain execution with the default numerical profile".into());
            }
            if !self.model.kv_codec_automatic && self.model.kv_codec != magnitude_state::KvCodec::Dense {
                return Err("native HIP requires the dense KV codec".into());
            }
            magnitude_executor_hip::required_bytes(&self.definition, &self.package.target.tensors)?;
            Ok(info)
        });
        if explicit { candidate.map(Some) } else { Ok(candidate.ok()) }
    }

    /// Preview a load of this manifest on `catalog`. Only the manifest is read, so a host that
    /// shares its host artifacts elsewhere can still preview.
    pub fn preview(&self, catalog: &Devices) -> Result<LoadPreview, PreviewError> {
        let _planning = seismic::PlanningSession::begin();
        let manifest = self;
        if let Some(info) = self.hip_executor(catalog).map_err(internal)? {
            let plan = magnitude_executor_hip::MemoryPlan::from_headers(&self.definition, &self.package.target.tensors)
                .map_err(internal)?;
            let context = self.definition.decoder.context_limit;
            let topology = catalog.topology();
            let store = topology.first_store(&info, seismic::Contract::DeviceOnly).ok_or_else(|| internal("HIP store unavailable"))?;
            let capacity = topology.store(store).expect("device store").capacity().value;
            let (required_bytes, _, _) = plan.placement(context, capacity, self.model.weight_bound.map(|b| b.bytes())).map_err(internal)?;
            return Ok(LoadPreview {
                context_tokens: self.definition.decoder.context_limit,
                device: info.selector(),
                devices: vec![info.selector()],
                backend: BackendName::Hip,
                required_bytes,
                form: if plan.streaming.is_some() { PlanForm::Streamed } else { PlanForm::Whole },
            });
        }
        let selected = if !manifest.device_selection.is_single() {
            let candidates = crate::planning::select_mesh_devices(catalog, manifest)
                .map_err(|error| PreviewError::from(classify_platform(error)))?;
            if candidates.len() >= 2 {
                let primary = candidates[0].clone();
                let classify_mesh = |error: ExecutionPlanningError| -> PreviewError {
                    match error {
                        ExecutionPlanningError::Plan(error) => classify_plan_on(
                            error,
                            &primary.reading.topology,
                            &primary.info,
                        )
                        .into(),
                        error => PreviewError::from(PlanOutcome::Internal(error.to_string())),
                    }
                };
                let (target_kv_budget_bytes, _) =
                    crate::planning::requested_kv_plan(manifest, &candidates[0])
                        .map_err(classify_mesh)?;
                let auto_mesh = matches!(
                    manifest.device_selection,
                    crate::options::DeviceSelection::AutoMesh { .. }
                );
                let group_links =
                    if crate::planning::sharded_mesh_unsupported_output_form(&manifest.definition)
                        .is_some()
                    {
                        std::collections::BTreeMap::new()
                    } else {
                        crate::planning::topology_group_links_for(
                            &catalog.topology(),
                            &candidates,
                            auto_mesh,
                        )
                    };
                let mesh_plan = crate::planning::plan_mesh_execution::<
                    magnitude_executor::AssessmentMemoryCharge,
                >(manifest, candidates, group_links, target_kv_budget_bytes)
                .map_err(classify_mesh)?;
                if !mesh_plan.placement.is_single_device() {
                    let mut total_required: u64 = 0;
                    for (rank, dev) in mesh_plan.devices.iter().enumerate() {
                        let rank_req = mesh_plan
                            .placement
                            .device_weight_bytes
                            .get(rank)
                            .copied()
                            .unwrap_or(0)
                            .saturating_add(
                                mesh_plan
                                    .placement
                                    .device_kv_bytes
                                    .get(rank)
                                    .copied()
                                    .unwrap_or(0),
                            )
                            .saturating_add(
                                mesh_plan
                                    .placement
                                    .device_overlap_bytes
                                    .get(rank)
                                    .copied()
                                    .unwrap_or(0),
                            )
                            .saturating_add(
                                mesh_plan
                                    .per_rank_overhead_bytes
                                    .get(rank)
                                    .copied()
                                    .unwrap_or(0),
                            );
                        let avail = mesh_plan
                            .budget
                            .devices
                            .get(rank)
                            .map(|d| d.available)
                            .unwrap_or(0);
                        if rank_req > avail {
                            let store = crate::error::device_allocation_store(
                                &catalog.topology(),
                                &dev.info,
                            );
                            return Err(PreviewError::InsufficientMemory {
                                store,
                                memory: crate::error::InsufficientMemory {
                                    required: rank_req,
                                    available: avail,
                                },
                            });
                        }
                        total_required = total_required.saturating_add(rank_req);
                    }
                    let devices: Vec<ExecutorSelector> = mesh_plan
                        .devices
                        .iter()
                        .map(|dev| dev.info.selector())
                        .collect();
                    let device = devices[0];
                    let backend = mesh_plan.devices[0].info.backend();
                    let form = if mesh_plan.placement.streamed_experts {
                        PlanForm::Streamed
                    } else {
                        PlanForm::Whole
                    };
                    return Ok(LoadPreview {
                        context_tokens: manifest.definition.decoder.context_limit,
                        device,
                        devices,
                        backend,
                        required_bytes: total_required,
                        form,
                    });
                }
                // Collapsed to `P == 1`: preview on the exact collapsed device
                // that `search()` and `load_mesh_domain()` target.
                mesh_plan.devices.into_iter().next().expect("P == 1 device")
            } else {
                candidates
                    .into_iter()
                    .next()
                    .ok_or_else(|| internal("mesh device selection returned no devices"))?
            }
        } else {
            crate::planning::select_load_device(catalog, manifest)
                .map_err(|error| PreviewError::from(classify_platform(error)))?
        };
        let backend = selected.info.backend();
        let classify = |error: ExecutionPlanningError| -> PreviewError {
            match error {
                ExecutionPlanningError::Plan(error) => {
                    classify_plan_on(error, &selected.reading.topology, &selected.info).into()
                }
                error => PreviewError::from(PlanOutcome::Internal(error.to_string())),
            }
        };
        let budget = MemoryBudget::of_selected_live(&selected)
            .map_err(|error| PreviewError::from(classify_plan_on(error, &selected.reading.topology, &selected.info)))?;
        let resident = plan_resident(manifest, &selected).map_err(classify)?;
        let (planned, form) = plan_banked::<magnitude_executor::AssessmentMemoryCharge>(
            manifest,
            &selected,
            resident,
            manifest.plan_form,
            &budget,
        )
        .map_err(classify)?;
        let required_bytes = planned
            .charge()
            .startup_required_bytes(&selected.reading.topology, &selected.info)
            .map_err(internal)?;
        let device = selected.info.selector();
        Ok(LoadPreview {
            context_tokens: manifest.definition.decoder.context_limit,
            device,
            devices: vec![device],
            backend,
            required_bytes,
            form,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::{run_priced, PricedError, PricedFailure};
    use magnitude_executor::{fixtures, platform::{DeviceRequest, ReleaseRate}, ExecutionPath};
    use std::cell::Cell;

    /// A load on a host with nothing of its executor's costs measured plans
    /// as every host's first load does: its plan is pending, it asks the
    /// job for the standing figures and waits, the job stores them (here
    /// fixed, as a test's measurements are), and the plan is taken again
    /// and priced. Pending ends nothing; the request is stored for the job.
    #[test]
    fn a_load_on_a_host_with_nothing_measured_requests_its_prices_then_plans() {
        let cache = tempfile::tempdir().unwrap();
        let definition = fixtures::tiny_definition();
        let model = crate::options::ModelPolicy::default().resolve(&definition).unwrap();
        let manifest = ExecutionManifest::new(
            fixtures::tiny_manifest(&definition),
            definition,
            model,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Backend(BackendName::Cpu),
            Some(cache.path().to_owned()),
            Some(cache.path().to_owned()),
            ReleaseRate::of_machine(None),
        )
        .unwrap();
        let catalog = Devices::discover(&[]).unwrap();
        let selected = crate::planning::select_load_device(&catalog, &manifest).unwrap();
        assert!(matches!(manifest.preview(&catalog), Err(PreviewError::PricesPending { .. })), "nothing is measured yet");
        let (requests, jobs) = (Cell::new(0), Cell::new(0));
        let ((), preview, ()) = now(run_priced(
            || std::future::ready(manifest.preview(&catalog)),
            || {
                requests.set(requests.get() + 1);
                let result = manifest.request_prices(&catalog).and_then(|()| {
                    jobs.set(jobs.get() + 1);
                    // The request is stored for the job before it runs.
                    let records = magnitude_executor::KernelCache::measurement_records(cache.path());
                    let costs = magnitude_executor::assessment::ExecutorCosts::stored(&catalog.topology(), &selected.info, &records).unwrap().outstanding();
                    let outstanding = magnitude_executor::assessment::PointRequests::new(cache.path())
                        .outstanding(&catalog.topology(), &selected.info, cache.path(), &records, costs)
                        .unwrap();
                    assert!(!outstanding.is_empty(), "the job has the load's figures to measure");
                    crate::execution::store_fixed_costs(&catalog.topology(), &selected.info, cache.path());
                    match jobs.get() {
                        1 => Ok(crate::worker::SettleProgress::Progressed),
                        _ => Err("a job that stored the costs left the plan pending".to_owned()),
                    }
                });
                std::future::ready(result)
            },
            || std::future::ready(Ok(())),
            |()| {},
            (),
            |_, &(), ()| std::future::ready(Ok::<_, PricedFailure<String, (), ()>>(())),
        ))
        .expect("the plan is priced once its costs are stored");
        assert_eq!(preview.backend, BackendName::Cpu);
        assert_eq!((requests.get(), jobs.get()), (1, 1), "asked once, measured once, planned again");
    }

    /// A step the host's measuring fails ends the operation with its
    /// failure; a preview that fails otherwise is returned as it failed,
    /// never waited on.
    #[test]
    fn only_a_failed_measurement_or_a_plan_that_fails_ends_a_priced_preview() {
        let sample_pending = crate::error::PendingPrices::new(
            magnitude_executor::assessment::Outstanding {
                standing: vec![magnitude_executor::assessment::PointRequest::GraphCost],
                loads: Vec::new(),
            },
        )
        .unwrap();
        let failed = now(run_priced(
            || {
                std::future::ready(Err::<(), _>(PreviewError::PricesPending {
                    reason: "nothing is measured".into(),
                    pending: sample_pending.clone(),
                }))
            },
            || std::future::ready(Err::<crate::worker::SettleProgress, _>("the job measured nothing")),
            || std::future::ready(Ok(())),
            |()| {},
            (),
            |_, &(), ()| std::future::ready(Ok::<_, PricedFailure<&str, (), ()>>(())),
        ));
        assert!(matches!(failed, Err(PricedError::Host("the job measured nothing"))));
        let unsupported = now(run_priced(
            || std::future::ready(Err::<(), _>(PreviewError::Internal { reason: "no plan".into() })),
            || std::future::ready(Err::<crate::worker::SettleProgress, &str>("never asked")),
            || std::future::ready(Ok(())),
            |()| {},
            (),
            |_, &(), ()| std::future::ready(Ok::<_, PricedFailure<&str, (), ()>>(())),
        ));
        assert!(matches!(
            unsupported,
            Err(PricedError::Preview(PreviewError::Internal { ref reason })) if reason == "no plan"
        ));
    }

    /// `LoadPreview::required_bytes` delegates directly to the planned
    /// charge's `startup_required_bytes` for the selected device.
    #[test]
    fn preview_required_bytes_matches_planned_charge_startup_required_bytes() {
        let cache = tempfile::tempdir().unwrap();
        let definition = fixtures::tiny_definition();
        let model = crate::options::ModelPolicy::default().resolve(&definition).unwrap();
        let manifest = ExecutionManifest::new(
            fixtures::tiny_manifest(&definition),
            definition,
            model,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Backend(BackendName::Cpu),
            Some(cache.path().to_owned()),
            Some(cache.path().to_owned()),
            ReleaseRate::of_machine(None),
        )
        .unwrap();
        let catalog = Devices::discover(&[]).unwrap();
        let selected = crate::planning::select_load_device(&catalog, &manifest).unwrap();
        crate::execution::store_fixed_costs(&catalog.topology(), &selected.info, cache.path());
        let preview = manifest.preview(&catalog).unwrap();
        let planned = crate::planning::plan_execution::<magnitude_executor::AssessmentMemoryCharge>(&manifest, &selected).unwrap();
        let expected = planned
            .charge()
            .startup_required_bytes(&selected.reading.topology, &selected.info)
            .unwrap();
        assert_eq!(preview.required_bytes, expected);
        assert_eq!(preview.form, PlanForm::Whole);
    }

    #[test]
    fn preview_gates_unsupported_output_forms_to_single_device_and_propagates_pending() {
        use magnitude_family_contracts::{OutputForm, RmsNorm, WeightDescriptor};

        let catalog = Devices::discover(&[]).unwrap();
        let base_def = fixtures::tiny_definition();
        let hidden = base_def.decoder.hidden;
        let norm = RmsNorm {
            weight: WeightDescriptor::stored("blk.0.post_attn_norm.weight", vec![hidden]),
            epsilon: 1e-6,
        };
        let cases: [(&str, OutputForm); 3] = [
            ("PostNorm", OutputForm::PostNorm(norm.clone())),
            (
                "ScaledPostNorm",
                OutputForm::ScaledPostNorm {
                    norm: norm.clone(),
                    layer_scale: WeightDescriptor::stored("blk.0.layer_scale.weight", vec![1]),
                },
            ),
            (
                "GatedPostNorm",
                OutputForm::GatedPostNorm {
                    norm,
                    residual_scale: WeightDescriptor::stored(
                        "blk.0.residual_scale.weight",
                        vec![hidden],
                    ),
                },
            ),
        ];

        for (label, output_form) in cases {
            let cache = tempfile::tempdir().unwrap();
            let mut def = base_def.clone();
            def.decoder.blocks[0].sublayers[0].output = output_form;
            let model = crate::options::ModelPolicy::default().resolve(&def).unwrap();
            let manifest = ExecutionManifest::new(
                fixtures::tiny_manifest(&def),
                def,
                model,
                crate::options::standard_service_limits(),
                ExecutionPath::Native,
                DeviceRequest::Backend(BackendName::Cpu),
                Some(cache.path().to_owned()),
                Some(cache.path().to_owned()),
                ReleaseRate::of_machine(None),
            )
            .unwrap()
            .with_device_selection(crate::options::DeviceSelection::AutoMesh {
                backend: Some(BackendName::Cpu),
            });

            // Without stored costs, preview must surface PricesPending (never Internal).
            assert!(
                matches!(manifest.preview(&catalog), Err(PreviewError::PricesPending { .. })),
                "{label} preview without measurements must return PricesPending"
            );

            let selected = crate::planning::select_load_device(&catalog, &manifest).unwrap();
            crate::execution::store_fixed_costs(&catalog.topology(), &selected.info, cache.path());
            let preview = manifest
                .preview(&catalog)
                .unwrap_or_else(|e| panic!("{label} preview must succeed once measured: {e}"));
            assert_eq!(preview.devices.len(), 1, "{label} preview must collapse to 1 device");
            assert_eq!(preview.device, preview.devices[0]);
        }
    }
}
