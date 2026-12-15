//! Check a source declaration against its actual scheduled launch ABI, on
//! each backend. The checked parameter schema is independent of dispatch
//! layout allocation, target-specific scheduling, and emitted binary shape.
#[path = "common/formation.rs"]
mod formation;
use magnitude_kernels::entries::*;
use seismic::{
    kernel::{DeviceSpec, KernelEntry, PreparedCompiledKernel, RowRegime, StagedBindings},
    BackendName, Element, PrecisionContract,
};
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ParameterKind, ViewBacking, ViewDomain,
};
use std::collections::BTreeSet;
const TARGETS: [BackendName; 4] = [
    BackendName::Cpu,
    BackendName::Vulkan,
    BackendName::Metal,
    BackendName::Cuda,
];

fn parity<E: KernelEntry>(
    target: &DeviceSpec,
    b: &StagedBindings,
    regime: RowRegime,
) -> PreparedCompiledKernel {
    let source = E::SOURCE_MODULE;
    let module = check_module(source, &parse_module(source).unwrap()).unwrap();
    let mono = monomorphize_entry(
        &module,
        E::ENTRY_NAME,
        b.clone(),
        PrecisionContract::default(),
    )
    .unwrap();
    let compiled = formation::form::<E>(target, b, regime);
    let layout = compiled.dispatch_layout();
    assert_eq!(compiled.entry_name(), E::ENTRY_NAME);
    let mut ordinals = BTreeSet::new();
    for p in &mono.entry.schema.parameters {
        match &p.kind {
            ParameterKind::View(view) => {
                let mut params = layout.tensor_params.iter().filter(|t| t.name == p.name);
                if !p.present {
                    assert!(
                        params.next().is_none(),
                        "absent {}.{} is bound",
                        E::ENTRY_NAME,
                        p.name
                    );
                    continue;
                }
                let t = params
                    .next()
                    .unwrap_or_else(|| panic!("missing {}.{}", E::ENTRY_NAME, p.name));
                assert!(params.next().is_none(), "duplicated {}", p.name);
                if let ViewDomain::Rectangular(extents) = &view.domain {
                    assert_eq!(
                        t.extents.len(),
                        extents.len(),
                        "{}.{} rank",
                        E::ENTRY_NAME,
                        p.name
                    )
                }
                if let ViewBacking::Storage(s) = &view.backing {
                    assert_eq!(
                        t.is_slab,
                        s.slab.is_some(),
                        "{}.{} backing",
                        E::ENTRY_NAME,
                        p.name
                    )
                }
                assert!(
                    ordinals.insert(t.buffer_ordinal),
                    "{} duplicate ordinal {}",
                    E::ENTRY_NAME,
                    t.buffer_ordinal
                );
                for aux in &t.aux_planes {
                    assert!(ordinals.insert(aux.buffer_ordinal));
                }
            }
            ParameterKind::Scalar { dtype, .. } => {
                let found = layout.scalar_params.iter().find(|t| t.name == p.name);
                assert_eq!(
                    found.map(|v| v.dtype),
                    p.present.then_some(*dtype),
                    "{}.{} scalar",
                    E::ENTRY_NAME,
                    p.name
                );
            }
            ParameterKind::Refined(_) | ParameterKind::Ring(_) | ParameterKind::Lease(_) => {}
        }
    }
    let mut dimensions = BTreeSet::new();
    for dim in layout
        .explicit_dim_params
        .iter()
        .chain(&layout.inferred_dim_params)
    {
        assert!(
            dimensions.insert(&dim.name),
            "duplicate dimension {}",
            dim.name
        );
        assert!(mono
            .entry
            .schema
            .dimensions
            .iter()
            .any(|d| d.name == dim.name));
    }
    compiled
}

fn all<E: KernelEntry>(regime: RowRegime, setup: impl Fn(&mut StagedBindings, BackendName)) {
    for backend in TARGETS {
        let mut b = formation::bindings::<E>();
        setup(&mut b, backend);
        let p = parity::<E>(&formation::floor(backend), &b, regime);
        assert_eq!(p.target(), backend);
        assert!(!p.lowered_kernels().is_empty());
    }
}

#[test]
fn dense_expand_parity_all_backends() {
    for norm in [false, true] {
        all::<dense_expand::Entry>(RowRegime::Prefill, |b, _| {
            *b.optional_ports.get_mut("norm").unwrap() = norm;
            b.known_dims = [("H".into(), 2048), ("F".into(), 4096)].into();
        });
    }
}
#[test]
fn dense_output_parity_all_backends() {
    for (sn, inject) in [(1, 0), (2, 2), (2, 6)] {
        all::<dense_output::Entry>(RowRegime::General, |b, _| {
            *b.optional_ports.get_mut("inject").unwrap() = inject > 0;
            b.known_dims = [("SN".into(), sn), ("F".into(), 2048)].into();
            if inject > 0 {
                b.known_dims.insert("IN".into(), inject);
            }
        });
    }
}
#[test]
fn readout_project_rows_parity_all_backends() {
    for gathered in [true, false] {
        all::<readout_project_rows::Entry>(RowRegime::Decode, |b, _| {
            *b.optional_ports.get_mut("token_rows").unwrap() = gathered;
            b.known_dims = [
                ("V".into(), 65536),
                ("D".into(), 2560),
                ("S".into(), if gathered { 128 } else { 65536 }),
            ]
            .into();
        })
    }
}
#[test]
fn attention_decode_parity_all_backends() {
    for affine in [false, true] {
        all::<attention_kv::Entry>(RowRegime::Decode, |b, _| {
            if affine {
                b.reprs
                    .insert("K".into(), Element::named("AffineK8").unwrap().id());
                b.reprs
                    .insert("V".into(), Element::named("AffineV4").unwrap().id());
            }
            b.known_dims = [
                ("KV".into(), 4),
                ("G".into(), 8),
                ("P".into(), 32),
                ("S".into(), 192),
            ]
            .into();
        })
    }
}
#[test]
fn repack_and_elementwise_parity_all_backends() {
    all::<repack_weight::Entry>(RowRegime::General, |b, backend| {
        b.reprs
            .insert("E".into(), Element::named("gguf_q4_k").unwrap().id());
        b.reprs.insert(
            "U".into(),
            Element::stored("q4k", backend.resident_layout())
                .unwrap()
                .id(),
        );
    });
    all::<vision_activate::Entry>(RowRegime::General, |_, _| {});
    all::<copy_rows::Entry>(RowRegime::General, |_, _| {});
}
#[test]
fn packed_and_non_float_element_admission_parity() {
    for backend in TARGETS {
        let element = Element::stored("q4k", backend.resident_layout()).unwrap();
        let mut b = formation::bindings::<project_rows::Entry>();
        b.reprs.insert("W".into(), element.id());
        let target = formation::floor(backend);
        parity::<project_rows::Entry>(&target, &b, RowRegime::General);
        for invalid in [element, Element::u32()] {
            b.reprs.insert("A".into(), invalid.id());
            let rejected = seismic::kernel::compile_for_device_with_regime(
                project_rows::Entry::SOURCE_MODULE,
                project_rows::Entry::ENTRY_NAME,
                &b,
                PrecisionContract::default(),
                &target,
                RowRegime::General,
            );
            assert!(rejected.is_err(), "Float activation accepted {invalid:?}");
        }
    }
}
#[test]
fn every_entry_has_one_checked_parameter_schema() {
    let mut checked = BTreeSet::new();
    for (_, module) in formation::corpus() {
        for (name, entry) in module.entries() {
            assert!(checked.insert(name.clone()), "duplicate {name}");
            let schema = monomorphize_entry(
                &module,
                name,
                formation::base(entry),
                PrecisionContract::default(),
            )
            .unwrap()
            .entry
            .schema;
            assert_eq!(schema.parameters.len(), entry.parameters().len());
            for (before, after) in entry.parameters().iter().zip(&schema.parameters) {
                assert_eq!(
                    (
                        before.id,
                        &before.name,
                        before.source_ordinal,
                        &before.tuple_path
                    ),
                    (
                        after.id,
                        &after.name,
                        after.source_ordinal,
                        &after.tuple_path
                    )
                );
            }
        }
    }
    assert_eq!(checked.into_iter().collect::<Vec<_>>(), ENTRY_NAMES);
}
#[test]
fn projection_group_and_head_geometry_survive_formation() {
    for g in [1, 8, 64] {
        all::<project_rows::Entry>(RowRegime::Decode, |b, _| {
            b.known_dims = [("G".into(), g), ("K".into(), 512), ("N".into(), 256)].into();
        });
    }
}
fn routed(backend: BackendName, weight: &str, h: u32, k: u32) {
    let repr = Element::stored(weight, backend.resident_layout()).unwrap();
    let mut b = formation::bindings::<routed_gate_up::Entry>();
    for slot in ["EGW", "EUW"] {
        *b.reprs.get_mut(slot).unwrap() = repr.id();
    }
    b.known_dims = [
        ("H".into(), h),
        ("F".into(), 768),
        ("K".into(), k),
        ("E".into(), 256),
        ("R".into(), 256),
    ]
    .into();
    parity::<routed_gate_up::Entry>(&formation::floor(backend), &b, RowRegime::Decode);
}
#[test]
fn metal_routed_decode_narrow_and_gathered() {
    for weight in ["q2g64", "iq4g32s", "nvfp4g16", "mxfp8g32"] {
        for k in [4, 8] {
            routed(BackendName::Metal, weight, 2048, k)
        }
    }
}
#[test]
fn cuda_routed_gather_and_wide_k() {
    for h in [2048, 2560, 5120] {
        routed(BackendName::Cuda, "q4k", h, 8)
    }
}
#[test]
fn cpu_gated_delta_short_and_long_chunks() {
    for m in [1, 16, 128, 1024] {
        let mut b = formation::bindings::<gated_delta::Entry>();
        for repr in b.reprs.values_mut() {
            *repr = Element::f32().id()
        }
        b.known_dims = [
            ("M".into(), m),
            ("NK".into(), 8),
            ("NV".into(), 16),
            ("W".into(), 128),
            ("C".into(), 4),
        ]
        .into();
        parity::<gated_delta::Entry>(&formation::floor(BackendName::Cpu), &b, RowRegime::General);
    }
}
#[test]
fn vulkan_ordered_gemm_admitted_on_16kib_matrix_target() {
    let target = formation::vulkan_profile(1024, 16384, 32, true);
    let mut b = formation::bindings::<project_rows::Entry>();
    b.known_dims = [("G".into(), 1), ("K".into(), 4096), ("N".into(), 1024)].into();
    let p = parity::<project_rows::Entry>(&target, &b, RowRegime::Prefill);
    assert!(!p.lowered_kernels().is_empty());
}
#[test]
fn canonical_decode_launches_fit_resident_registers() {
    all::<routed_down::Entry>(RowRegime::Decode, |_, _| {});
    all::<routed_output::Entry>(RowRegime::Decode, |_, _| {});
    all::<attention_output::Entry>(RowRegime::Decode, |_, _| {});
}
#[test]
fn cuda_shared_row_respects_device_smem_limit() {
    for smem in [16384, 32768, 49152] {
        let (id, caps, mut limits, dialect, hierarchy) =
            formation::floor(BackendName::Cuda).into_parts();
        limits.max_smem_bytes_per_cta = smem;
        limits.max_static_smem_bytes_per_cta = smem - limits.reserved_smem_bytes_per_cta;
        let target = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
        for weight in ["nvfp4g16a4", "iq1s"] {
            let mut b = formation::bindings::<project_rows::Entry>();
            b.reprs.insert(
                "W".into(),
                Element::stored(weight, BackendName::Cuda.resident_layout())
                    .unwrap()
                    .id(),
            );
            b.known_dims = [("G".into(), 1), ("K".into(), 5120), ("N".into(), 2048)].into();
            parity::<project_rows::Entry>(&target, &b, RowRegime::Decode);
        }
    }
}

#[test]
fn optional_axis_constraints_follow_the_port() {
    use seismic_lang::program::MonomorphError;

    fn check<E: KernelEntry>(axes: &[(&str, &str)]) {
        let source = E::SOURCE_MODULE;
        let module = check_module(source, &parse_module(source).unwrap()).unwrap();
        let entry = &module.entries()[E::ENTRY_NAME];
        let mut bindings = formation::base(entry);
        for dim in entry.dimensions() {
            bindings.known_dims.insert(dim.name.clone(), 4);
        }
        for &(port, axis) in axes {
            for (present, width, allowed) in [(false, 0, true), (true, 0, false), (true, 1, true)] {
                let mut b = bindings.clone();
                b.optional_ports.insert(port.into(), present);
                b.known_dims.insert(axis.into(), width);
                let result = monomorphize_entry(&module, E::ENTRY_NAME, b, PrecisionContract::Exact);
                let accepted = match result {
                    Ok(_) => true,
                    Err(MonomorphError::UnsatisfiedWherePredicate { .. }) => false,
                    Err(e) => panic!("{}: {e}", E::ENTRY_NAME),
                };
                assert_eq!(accepted, allowed, "{} {port}={present} {axis}={width}", E::ENTRY_NAME);
            }
        }
    }

    check::<embedding_rows::Entry>(&[("directory", "F")]);
    check::<stored_rows::Entry>(&[("directory", "F")]);
    check::<draft_rows::Entry>(&[("directory", "F")]);
    check::<head_l2_clip::Entry>(&[("scale", "SC")]);
    check::<attention_rel_bias::Entry>(&[("sinks", "SK")]);
    check::<rel_bias_project::Entry>(&[("scale", "SC")]);
    check::<inkling_head_prep::Entry>(&[("q_scale", "SQ"), ("k_scale", "SK"), ("r_scale", "SR")]);
}
