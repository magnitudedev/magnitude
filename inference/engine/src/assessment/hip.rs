//! Model and capacity admission for the single-stream native HIP executor.
use super::*;
use magnitude_executor::assessment::{DomainFit, MemoryBreakdown, ModelPlacement};
use magnitude_executor_hip::MemoryPlan;
use seismic::{BackendName, Contract, StoreId};

pub(super) fn prepare(
    target: &AdmittedTarget,
    structure: &AssessmentStructure,
    package: &ModelPackagePaths,
) -> Result<Option<PreparedModelAssessment>, ModelAssessmentError> {
    let explicit = structure.selected.info.backend() == BackendName::Hip;
    if !explicit
        && (!matches!(
            structure.device_selection,
            crate::options::DeviceSelection::Single(DeviceRequest::Automatic)
                | crate::options::DeviceSelection::AutoMesh { backend: None }
        ) || !matches!(
            structure.selected.info.backend(),
            BackendName::Cpu | BackendName::Vulkan
        ) || !matches!(target.definition.family.0.as_str(), "lfm2" | "qwen4exp"))
    {
        return Ok(None);
    }
    let device = if explicit {
        structure.selected.info.clone()
    } else {
        let Ok(device) = platform::select(
            &structure.topology,
            ExecutionPath::Native,
            DeviceRequest::Backend(BackendName::Hip),
        ) else {
            return Ok(None);
        };
        device
    };
    let directory = target.headers.target();
    let plan = MemoryPlan::from_headers(&target.definition, &directory.tensors).and_then(|plan| {
        if (explicit && structure.devices.len() > 1)
            || package.draft.is_some()
            || !matches!(package.method, ModelMethod::Auto | ModelMethod::Plain)
            || structure.policy.numerical_profile.is_some()
            || structure
                .policy
                .kv_codec
                .is_some_and(|codec| codec != magnitude_state::KvCodec::Dense)
        {
            Err("native HIP requires a single device, dense KV and plain text generation".into())
        } else {
            Ok(plan)
        }
    });
    let fingerprint = || ModelFingerprint::from_directory(directory).ok();
    let plan = match plan {
        Err(reason) if explicit => {
            return Ok(Some(PreparedModelAssessment::Unsupported {
                unsupported: UnsupportedModel::reason(
                    UnsupportedReason::Backend {
                        backend: "hip".to_owned(),
                    },
                    reason,
                ),
                fingerprint: fingerprint(),
            }))
        }
        Err(_) => return Ok(None),
        Ok(plan) => plan,
    };
    let context_limit = crate::host::resolve_served_context(
        structure.served_context,
        target.definition.decoder.context_limit,
    )
    .map_err(|error| ModelAssessmentError::Configuration(error.to_string()))?;
    let context_limit = u32::try_from(context_limit)
        .map_err(|_| ModelAssessmentError::ContextLimit(context_limit))?;
    let chat = match target.bundle.inspect_cached() {
        Ok(chat) => chat,
        Err(reason) => {
            return Ok(Some(PreparedModelAssessment::Unsupported {
                unsupported: UnsupportedModel::chat_template(reason),
                fingerprint: fingerprint(),
            }))
        }
    };
    let store = structure
        .topology
        .first_store(&device, Contract::DeviceOnly)
        .ok_or_else(|| ModelAssessmentError::Planning("HIP device has no local memory".into()))?;
    let capacity = structure
        .topology
        .store(store)
        .expect("executor store")
        .capacity()
        .value;
    Ok(Some(PreparedModelAssessment::Hip {
        facts: Box::new(model_facts(
            false,
            chat,
            context_limit,
            fingerprint(),
            target.projector.clone(),
            PreparedDrafter::None,
        )),
        plan,
        store,
        capacity,
        tiers: if structure.served_context.is_some() {
            vec![context_limit]
        } else {
            served_contexts(context_limit)
        },
    }))
}

pub(super) fn fit(
    plan: &MemoryPlan,
    store: StoreId,
    capacity: u64,
    tiers: &[u32],
    weight_limit: Option<u64>,
) -> Result<ModelExecution, ModelAssessmentError> {
    let mut shortfall = None;
    for &tokens in tiers {
        let (required, state) = plan
            .at_context(u64::from(tokens))
            .map_err(ModelAssessmentError::Planning)?;
        let (required, device_bytes, slots) = if required <= capacity {
            plan.placement(u64::from(tokens), capacity, weight_limit)
                .map_err(ModelAssessmentError::Planning)?
        } else {
            (required, plan.weights, 0)
        };
        let remaining = i128::from(capacity) - i128::from(required);
        let domains = vec![DomainFit {
            role: magnitude_executor::platform::DomainRole::Allocation,
            domain: store,
            capacity_bytes: capacity,
            required_bytes: required,
            remaining_bytes: remaining.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64,
        }];
        if let Some(deficit_bytes) = std::num::NonZeroU64::new(required.saturating_sub(capacity)) {
            shortfall = Some(ExecutionShortfall {
                fit_context_tokens: tokens,
                domains,
                limiting: store,
                deficit_bytes,
            });
            continue;
        }
        let breakdown = MemoryBreakdown::from_domains(&domains, device_bytes, state)
            .map_err(ModelAssessmentError::Planning)?;
        let performance = Performance::Unavailable {
            reason: "Native HIP throughput has no calibrated estimate".into(),
        };
        let mut placement = ModelPlacement {
            device_bytes,
            host_bytes: 0,
            disk_bytes: 0,
            lookup_disk_bytes: 0,
        };
        let residency = match &plan.streaming {
            Some(bank) if slots < bank.entries => {
                placement.lookup_disk_bytes = bank.lookup_bytes;
                // Layer encodings differ. Report the proportional payload represented by the bank.
                let resident_experts = (u128::from(bank.expert_bytes) * u128::from(slots)
                    / u128::from(bank.entries)) as u64;
                placement.disk_bytes = bank.expert_bytes - resident_experts;
                ModelResidency::Streamed {
                    shares: ExpertShares::new(
                        1,
                        slots,
                        std::num::NonZeroU64::new(bank.entries).expect("routed entries"),
                        magnitude_executor::assessment::ColdSource::File(
                            magnitude_executor::assessment::FileOnly::OnDemand,
                        ),
                    ),
                    floor_performance: performance.clone(),
                    performance,
                }
            }
            _ => {
                placement.lookup_disk_bytes = plan.streaming.as_ref().map_or(0, |b| b.lookup_bytes);
                ModelResidency::Resident { performance }
            }
        };
        return Ok(ModelExecution::Fits {
            fit: ExecutionFit {
                fit_context_tokens: tokens,
                domains,
                breakdown,
                placement,
                bank: None,
                short_context_resident: matches!(residency, ModelResidency::Resident { .. }),
            },
            residency,
        });
    }
    shortfall.map(ModelExecution::DoesNotFit).ok_or_else(|| {
        ModelAssessmentError::Configuration("HIP assessment requires a context tier".into())
    })
}
