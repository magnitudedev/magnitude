//! Header inventory, warmup and serving all build decoder steps from one set
//! of logical inputs. A sampled class never certifies a different launch.

use crate::inventory::KernelSpecialization;
use crate::programs::decoder::{
    CompiledPlanKey, RowClass, StepPlanKey, TargetStepInputs, TargetStepSource, bind::RegionWeights,
};
use crate::{Demand, ModelLoadPlan, TargetProgramPlan};
use magnitude_family_contracts::Decoder;
use seismic::kernel::KernelEntry;
use seismic::{Charges, PrecisionContract};
use seismic::DeviceId;
use std::any::{Any, TypeId};
use std::collections::{HashMap, HashSet};

/// Temporary typed inputs for isolated numerical checks. This structure owns
/// no executable, and is never read by submission, pricing or admission.
#[derive(Default)]
pub(crate) struct DiagnosticSpecs {
    entries: HashMap<TypeId, Box<dyn Any>>,
}

impl DiagnosticSpecs {
    pub(crate) fn record<E: KernelEntry>(&mut self, spec: E::Spec)
    where
        E::Spec: 'static,
    {
        self.entries
            .entry(TypeId::of::<E>())
            .or_insert_with(|| Box::<HashSet<E::Spec>>::default())
            .downcast_mut::<HashSet<E::Spec>>()
            .expect("each entry has exactly one spec type")
            .insert(spec);
    }

    pub(crate) fn specs_for<E: KernelEntry>(&self) -> impl Iterator<Item = &E::Spec>
    where
        E::Spec: 'static,
    {
        self.entries
            .get(&TypeId::of::<E>())
            .into_iter()
            .flat_map(|entry| {
                entry
                    .downcast_ref::<HashSet<E::Spec>>()
                    .expect("each entry has exactly one spec type")
            })
    }
}

/// A finite set of warm, ordinary requests. Dynamic masks, segment counts,
/// selection policies, overlays and router probes still select their own
/// executable on demand. Never promote a warm representative to coverage.
pub(crate) fn ordinary_steps<'a>(
    plan: &'a TargetProgramPlan,
    precision: &'a PrecisionContract,
    max_rows: usize,
) -> impl Iterator<Item = CompiledPlanKey> + 'a {
    let mut last = None;
    magnitude_batching::row_classes(max_rows)
        .into_iter()
        .filter_map(move |rows| {
            let class = RowClass::from_shape(rows, 1);
            let regime = class.regime();
            if last.replace(regime) == Some(regime) {
                return None;
            }
            let demand = if class.is_prefill() {
                Demand::NONE
            } else {
                Demand::SELECT
            };
            Some(CompiledPlanKey::unmasked(
                plan,
                StepPlanKey::new(class, demand),
                precision,
            ))
        })
}

/// The header inventory is a set of component inputs extracted from real
/// graphs. It contains neither winners nor a claim to have compiled them.
pub(crate) fn target_specializations(
    decoder: &Decoder,
    load: &ModelLoadPlan,
    target: &TargetProgramPlan,
    precision: PrecisionContract,
) -> Result<HashSet<KernelSpecialization>, String> {
    let mut kernels = HashSet::new();
    for ordinary in ordinary_steps(target, &precision, magnitude_batching::MAX_CLASS_ROWS) {
        let class = ordinary.row_class();
        let select =
            CompiledPlanKey::unmasked(target, StepPlanKey::new(class, Demand::SELECT), &precision);
        let mut keys = vec![select];
        if ordinary != keys[0] {
            keys.push(ordinary);
        }
        if target.shard().is_none() {
            let mut demand = Demand::SELECT | Demand::LOGITS;
            if target.features().is_some() {
                demand |= Demand::FEATURES;
            }
            if target.taps().is_some() {
                demand |= Demand::TAPS;
            }
            keys.push(
                CompiledPlanKey::unmasked(target, StepPlanKey::new(class, demand), &precision)
                    .shaped(),
            );
        }
        for key in keys {
            let inputs = TargetStepInputs::build(
                DeviceId(target.shard().map_or(0, |shard| shard.rank as u32)),
                decoder,
                target,
                RegionWeights::Planned(load),
                None,
                &key,
                TargetStepInputs::DEFAULT_CAPTURE,
                None,
            )
            .map_err(|e| e.to_string())?;
            kernels.extend(
                inputs
                    .regions
                    .entry_specs
                    .into_iter()
                    .map(|spec| KernelSpecialization::from_region(spec, class.regime())),
            );
        }
    }
    Ok(kernels)
}

/// Prepare every original entry. Only fully specialized requests and
/// numerical qualification witnesses can be formed before a serving bind.
/// A dynamic request still contributes all its independent fixture probes.
pub(super) fn warm_target(
    charges: &Charges,
    decoder: &Decoder,
    draft: &crate::ExecutionPlanDraft,
    catalog: &mut super::TargetCatalog,
) -> Result<DiagnosticSpecs, String> {
    let plan = draft.programs().target();
    let mut diagnostics = DiagnosticSpecs::default();
    let precision = catalog.precision().clone();
    let device = catalog.device().clone();
    for key in ordinary_steps(plan, &precision, draft.policy().limits().max_launch_rows) {
        let source = TargetStepSource {
            device: &device,
            charges,
            device_id: DeviceId(plan.shard().map_or(0, |shard| shard.rank as u32)),
            geometry: decoder,
            plan,
            state_plan: None,
            weights: RegionWeights::Planned(draft.load()),
            graph_captured: draft.load().target_graph_capture(
                key.row_class().rows(), draft.policy().limits(),
            ),
            source_overrides: None,
            search: Default::default(),
            rank_exchanges: None,
        };
        let inputs = source
            .inputs(&key, Some(&mut diagnostics))
            .map_err(|e| e.to_string())?;
        if !device.is_qualification() {
            // Check the entire graph even when its first entry is dynamic.
            // One missing extent can change every partition across that
            // boundary. Preserve the ordered request for bound re-selection.
            let mut fully_bound = true;
            for entry in &inputs.regions.entry_specs {
                fully_bound &= entry.prepare_contract(&precision)
                    .map_err(|e| format!("prepare {}: {e}", entry.entry_name))?;
            }
            if !fully_bound {
                continue;
            }
        }
        if plan.shard().is_some() {
            // Retain all reduction boundaries. Opened peers will provide the
            // transport and choose a fresh partition before any rank runs.
            // Only identical local artifacts can hit this cache.
            seismic::step::warm_regions(
                source.device,
                &inputs.regions.entry_specs,
                key.row_class().regime(),
                key.row_class().rows() as u32,
                &precision,
                &mut catalog.regions,
                &inputs.graph,
            )
            .map_err(|e| e.to_string())?;
        } else {
            source
                .form_inputs(&key, &mut catalog.regions, inputs)
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(diagnostics)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::fixtures::{LIMITS, fixture_definition, fixture_manifest};
    use crate::{ComponentSelection, ModelLoadPlan, PlannedMethod};
    use magnitude_state::KvCodec;
    use seismic::Layout;
    use seismic::kernel::RowRegime;
    const REGIMES: [RowRegime; 3] = [RowRegime::Decode, RowRegime::Verify, RowRegime::Prefill];

    #[test]
    fn cpu_catalog_evidence() {
        let mut definition = crate::domain::fixtures::tiny_definition();
        definition.decoder.context_limit = 2048;
        let mut limits = crate::domain::fixtures::limits(512, 4, false);
        limits.max_launch_slots = 4;
        let load = ModelLoadPlan::derive(
            &fixture_manifest(&definition), &definition,
            ComponentSelection { head: false, vision: false }, Layout::Rows16,
            PlannedMethod::Plain, limits,
        ).unwrap();
        let programs = load.program_plan(&definition, KvCodec::Dense).unwrap();
        let precision = crate::ResolvedNumericalProfile::standard().contract();
        let mut diagnostics = DiagnosticSpecs::default();
        for key in ordinary_steps(programs.target(), &precision, limits.max_launch_rows) {
            TargetStepInputs::build(
                DeviceId(0), &definition.decoder, programs.target(), RegionWeights::Planned(&load),
                None, &key, TargetStepInputs::DEFAULT_CAPTURE, Some(&mut diagnostics),
            ).unwrap();
        }
        let devices = seismic::testing::discover_for_numerical_qualification(&[]).unwrap();
        let id = devices.resolve(seismic::ExecutorSelector::HostCpu).unwrap();
        let host = seismic::testing::open_numerical_fixture(&devices, id).unwrap();
        let target = host.device_spec().unwrap();
        let catalog = crate::native::TargetCatalog::with_precision(host, precision).unwrap();
        let probes = crate::native::inspect_probe_bindings(
            &catalog, &target, definition.decoder.hidden, &programs, &diagnostics,
        ).unwrap();
        let mut failures = Vec::new();
        for (name, regime, result) in probes {
            match result {
                Ok(()) => eprintln!("priced {name} {regime:?}"),
                Err(error) => failures.push(format!("{name} {regime:?} {error}")),
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[test]
    fn decoder_inventory_covers_served_regimes_including_affine_history() {
        let definition = fixture_definition();
        let load = ModelLoadPlan::derive(
            &fixture_manifest(&definition),
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            Layout::Rows16,
            PlannedMethod::Plain,
            LIMITS,
        )
        .unwrap();
        for codec in [KvCodec::Dense, KvCodec::AffineK8V4] {
            let programs = load.program_plan(&definition, codec).unwrap();
            // The normal pre-import workload carries no live tensors.
            // Every contract must check, including entries after the first
            // dynamic request, but no static workload may be fabricated.
            let precision = PrecisionContract::Exact;
            let target = programs.target();
            let ordinary = ordinary_steps(target, &precision, magnitude_batching::MAX_CLASS_ROWS)
                .next().expect("decode warm request");
            let inputs = TargetStepInputs::build(
                DeviceId(0), &definition.decoder, target, RegionWeights::Planned(&load),
                None, &ordinary, TargetStepInputs::DEFAULT_CAPTURE, None,
            ).unwrap();
            let mut dynamic = false;
            for entry in inputs.regions.entry_specs {
                dynamic |= !entry.prepare_contract(&precision).unwrap_or_else(|e| {
                    panic!("{}: {e}", entry.entry_name)
                });
            }
            assert!(dynamic);
            let kernels = target_specializations(
                &definition.decoder,
                &load,
                programs.target(),
                PrecisionContract::Exact,
            )
            .unwrap();
            for entry in ["embedding_rows", "sample_rows", "attention_kv"] {
                assert!(
                    kernels.iter().any(|k| k.entry() == entry),
                    "{codec:?} lacks {entry}"
                );
            }
            for regime in REGIMES {
                for entry in [
                    "embedding_rows",
                    "sample_rows",
                    "attention_kv",
                    "shape_selection_rows",
                ] {
                    assert!(
                        kernels
                            .iter()
                            .any(|k| k.entry() == entry && k.regime() == regime),
                        "{codec:?} lacks {entry} in {regime:?}"
                    );
                }
            }
        }
    }
}
