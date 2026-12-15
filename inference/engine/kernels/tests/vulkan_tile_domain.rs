//! Test the actual contraction launch budgets against resource-constrained
//! Vulkan targets, including small workgroups and subgroups without matrix ops.
#[path = "common/formation.rs"]
mod formation;
use magnitude_kernels::entries::routed_experts;
use seismic::{kernel::RowRegime, Element, PrecisionContract};
use seismic_lang::{
    program::ast::{ReprBoundAst, StagedParamAst},
    registry::Layout,
};

#[test]
fn vulkan_projection_users_fit_their_register_and_shared_memory_limits() {
    let target = formation::vulkan_profile(128, 16 * 1024, 32, true);
    let mut users = 0;
    for (source, module) in formation::corpus() {
        for (name, entry) in module.entries() {
            if !entry.decl().staged_params.iter().any(|p| {
                matches!(
                    p,
                    StagedParamAst::Repr {
                        bound: Some(ReprBoundAst::Numeric),
                        ..
                    }
                )
            }) {
                continue;
            }
            let bindings = formation::base(entry);
            let prepared = formation::compile(
                &target,
                source,
                &name,
                &bindings,
                PrecisionContract::default(),
                RowRegime::Prefill,
            );
            users += usize::from(!prepared.lowered_kernels().is_empty());
        }
    }
    assert!(users > 0);
}

#[test]
fn vulkan_routed_experts_respects_workgroup_and_matrix_capabilities() {
    let mut b = formation::bindings::<routed_experts::Entry>();
    for (slot, repr) in [("EGW", "iq2xs"), ("EUW", "iq2xs"), ("EDW", "iq3xxs")] {
        *b.reprs.get_mut(slot).unwrap() = Element::stored(repr, Layout::Rows16).unwrap().id();
    }
    b.reprs.insert("A".into(), Element::bf16().id());
    b.known_dims = [
        ("M", 1024),
        ("H", 2048),
        ("F", 512),
        ("E", 256),
        ("R", 1),
        ("TR", 256),
        ("B", 256),
        ("T", 32),
    ]
    .map(|(n, d)| (n.into(), d))
    .into();
    for threads in [128, 256, 512, 1024] {
        for matrix in [false, true] {
            let target = formation::vulkan_profile(threads, 16 * 1024, 32, matrix);
            let prepared =
                formation::form::<routed_experts::Entry>(&target, &b, RowRegime::Prefill);
            assert!(!prepared.lowered_kernels().is_empty());
        }
    }
}
