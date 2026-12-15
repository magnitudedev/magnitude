//! Resident representations must be interchangeable at every numeric weight
//! port. Exercise the typed declarations before any target-specific emission.
#[path = "common/formation.rs"]
mod formation;
use seismic::{BackendName, PrecisionContract};
use seismic_lang::program::{
    ast::{ReprBoundAst, StagedParamAst},
    monomorphize_entry,
};
use seismic_lang::registry::{self, RepresentationKind};

#[test]
fn weight_slots_take_every_resident_representation() {
    let modules = formation::corpus().collect::<Vec<_>>();
    for backend in [
        BackendName::Vulkan,
        BackendName::Cuda,
        BackendName::Metal,
        BackendName::Cpu,
    ] {
        let layout = backend.resident_layout();
        let rows = registry::representations()
            .iter()
            .filter(
                |rep| matches!(&rep.kind,RepresentationKind::PackedRows(row) if row.layout==layout),
            )
            .collect::<Vec<_>>();
        assert!(!rows.is_empty(), "{backend:?} has no resident packed rows");
        let mut exercised = 0;
        for (_, module) in &modules {
            for (name, entry) in module.entries() {
                let mut bindings = formation::base(entry);
                for parameter in &entry.decl().staged_params {
                    let StagedParamAst::Repr {
                        name: slot,
                        bound: Some(ReprBoundAst::Numeric),
                        ..
                    } = parameter
                    else {
                        continue;
                    };
                    let original = bindings.reprs[slot];
                    let mut refusals = Vec::new();
                    for rep in &rows {
                        bindings.reprs.insert(slot.clone(), rep.id);
                        if let Err(e) = monomorphize_entry(
                            module,
                            name,
                            bindings.clone(),
                            PrecisionContract::default(),
                        ) {
                            refusals.push(format!("{}: {e:?}", rep.name));
                        }
                    }
                    bindings.reprs.insert(slot.clone(), original);
                    if refusals.len() < rows.len() {
                        exercised += 1;
                        assert!(
                            refusals.is_empty(),
                            "{backend:?} {name}.{slot}: {refusals:?}"
                        );
                    }
                }
            }
        }
        assert!(
            exercised > 0,
            "no {backend:?} resident weight slots exercised"
        );
    }
}
