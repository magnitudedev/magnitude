//! One uncached resident step experiment. Only a live, isolated calibration
//! opening can authorize measurement of a legal candidate without a ranking.
use super::{LoadAttempt, LoadError, NativeDomain, build, internal};
use crate::options::{DeviceSelection, ExecutionManifest, ResolvedMethod, ResourcePlanSummary};
use magnitude_artifacts::Package;
use magnitude_executor::{
    ExecutionPath, ExecutorDomain, NumericalProfile, PlanForm, StateBindings, TuningSettings,
    UnpreparedUnits,
    platform::{DeviceRequest, ReleaseRate},
};
use serde_json::{Value, json};
use std::{rc::Rc, sync::Arc};

impl NativeDomain {
    /// Common description of the admitted model and limits. No timing or
    /// numerical authority follows from this metadata.
    pub(crate) fn realized_plan(&self, manifest: &ExecutionManifest) -> Result<Value, String> {
        let limits = self.domain.execution_limits();
        Ok(json!({
            "resources": ResourcePlanSummary::from_plan(&self.plan)?,
            "package": manifest.package.identity,
            "selector": self.device.to_string(),
            "model": manifest.model,
            "numerical_profile": manifest.model.numerical_profile.clone().unwrap_or_else(NumericalProfile::standard),
            "context_tokens": manifest.definition.decoder.context_limit,
            "prefill_rows": limits.max_prefill_rows,
            "max_launch_rows": limits.max_launch_rows,
            "max_selected_rows": limits.max_selected_rows,
            "exported_logits_rows": limits.exported_logits_rows,
            "chain_capacity": limits.chain_capacity,
            "conversations": limits.conversations,
            "expert_bank_slots": self.domain.expert_bank_plan().map(|bank| bank.slots),
        }))
    }
}

fn validate(manifest: &ExecutionManifest) -> Result<(), LoadError> {
    if manifest.kernel_cache.is_some()
        || manifest.tuning_trace.is_some()
        || manifest.tuning != TuningSettings::STANDARD
        || manifest.release != ReleaseRate::of_machine(None)
    {
        return Err(internal(
            "step experiment requires an uncached, untuned load",
        ));
    }
    if manifest.path != ExecutionPath::Native
        || manifest.device == DeviceRequest::Automatic
        || manifest.device_selection != DeviceSelection::Single(manifest.device)
        || manifest.model.method != ResolvedMethod::Plain
        || manifest.model.draft_policy.is_some()
        || manifest.package.draft.is_some()
        || manifest.package.projector.is_some()
        || manifest.model.lookahead
        || manifest.model.record_routes
        || manifest.model.exported_logits_rows != 0
        || manifest.model.weight_bound.is_some()
        || manifest.plan_form == Some(PlanForm::Streamed)
    {
        return Err(internal(
            "step experiment requires a plain resident step on an explicit single device",
        ));
    }
    Ok(())
}

/// Load the harness's actual target, state and resource plan in a private
/// measurement opening. No worker, preparation marker, model cache or tuning
/// trace may convey the experiment's selection to another load.
pub fn load_step_experiment(
    manifest: &ExecutionManifest,
    package: Arc<Package>,
) -> Result<(Box<ExecutorDomain>, StateBindings, Value), LoadError> {
    validate(manifest)?;
    let manifest = manifest.clone().with_plan_form(PlanForm::Whole);
    let catalog = seismic::testing::discover_for_step_experiment(&[])
        .map_err(|error| internal(error.to_string()))?;
    let LoadAttempt::Loaded(built) = build(
        Rc::new(catalog),
        &manifest,
        package,
        UnpreparedUnits::ServeDefaults,
        Rc::new(|_| {}),
    )?
    else {
        unreachable!("an uncached load has no preparation marker")
    };
    if !built.opened_device.is_step_experiment() || built.opened_device.is_qualification() {
        return Err(internal(
            "step experiment lost its private measurement opening",
        ));
    }
    let mut plan = built.realized_plan(&manifest).map_err(internal)?;
    plan["plan_form"] = json!(manifest.plan_form);
    plan["load_prices_unavailable"] = json!(super::UNPRICED);
    Ok((built.domain, built.bindings, plan))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::{ModelMethod, ModelPolicy};

    #[test]
    fn step_experiment_refuses_cached_or_numerical_loads_before_opening() {
        let mut manifest = crate::options::tests::manifest_with_kernel_cache(None);
        manifest.model = ModelPolicy {
            method: ModelMethod::Plain,
            lookahead: false,
            exported_logits_rows: 0,
            ..Default::default()
        }
        .resolve(&manifest.definition)
        .unwrap();
        validate(&manifest).unwrap();
        let attempts: &[fn(&mut ExecutionManifest)] = &[
            |m| m.kernel_cache = Some("serving".into()),
            |m| m.tuning_trace = Some("trace".into()),
            |m| m.tuning.fresh = true,
            |m| m.tuning.budget = std::time::Duration::ZERO,
            |m| m.device_selection = DeviceSelection::AutoMesh { backend: None },
            |m| m.model.exported_logits_rows = 1,
            |m| m.model.record_routes = true,
            |m| m.model.lookahead = true,
            |m| m.plan_form = Some(PlanForm::Streamed),
        ];
        for change in attempts {
            let mut invalid = manifest.clone();
            change(&mut invalid);
            assert!(validate(&invalid).is_err());
        }
    }
}
