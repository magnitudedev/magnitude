//! Vulkan native shader-library form & table-staging invariants against the
//! engine's kernel catalog.

use seismic_lang::checked::{
    CheckedModule, CmpOp, ElementQuery, ElementSummary, NativeCondition, NativeNatExpr,
    NativeSpecialization, ParameterSummaryKind, SourceSet,
};
use seismic_lang::device::{BackendFloor, VULKAN_FLOOR_SHARED_BYTES};
use seismic_lang::entry::ElementBindings;
use seismic_lang::forms::Form;
use seismic_lang::native_name::native_macro;
use seismic_lang::registry::{self, BackendName};
use std::path::PathBuf;
use std::sync::OnceLock;

/// The engine's kernel sources, checked once with the embedded GPU native library.
fn kernels() -> &'static CheckedModule {
    static KERNELS: OnceLock<CheckedModule> = OnceLock::new();
    KERNELS.get_or_init(|| {
        let manifest = PathBuf::from(
            std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"),
        );
        let roots = [
            manifest.join("../../seismic-std/lib"),
            manifest.join("../../engine/kernels/kernels"),
        ];
        seismic_native_library::load(&roots, SourceSet::default())
            .expect("engine kernels load with seismic-native-library")
            .module
    })
}

/// The suffixes of a Vulkan projection's launches that decode its weights:
/// `dense`'s GEMVs and GEMMs, `routed`'s grouped GEMMs (`expand`, `down`).
const DECODING: [&str; 13] = [
    "gemv1", "gemv2", "gemv4", "gemv8", "gemm", "ordered_gemv", "ordered_gemv1", "ordered_gemv2",
    "ordered_gemv4", "ordered_gemv8", "ordered_gemm", "expand", "down",
];

/// The parameter prefix a native source line binds a packet decoder
/// slot to (`#define KERNEL_W<n> SEISMIC_<PARAMETER>`, `packets.glsl`).
fn slot_binding(line: &str) -> Option<&str> {
    let slot = line.trim_start().strip_prefix("#define KERNEL_W")?;
    let bound = slot.strip_prefix(|digit: char| digit.is_ascii_digit())?;
    bound.strip_prefix(char::is_whitespace)?.split_whitespace().next()
}

/// Whether `conjuncts` (a native's `where`, its projections' included)
/// hold only where `form(element, DECODED) == 1`.
fn admits_only_decoded(conjuncts: &[&NativeCondition], element: &str, vulkan_decoded: Form) -> bool {
    let admission = |condition: &NativeCondition| {
        let NativeCondition::Compare {
            comparison: CmpOp::Eq,
            left,
            right,
        } = condition
        else {
            return false;
        };
        matches!(
            (left, right),
            (NativeNatExpr::Element(read, ElementQuery::Form(form)), NativeNatExpr::Constant(1))
                | (NativeNatExpr::Constant(1), NativeNatExpr::Element(read, ElementQuery::Form(form)))
                if read == element && *form == vulkan_decoded
        )
    };
    let mut guards: Vec<&NativeCondition> = Vec::new();
    for &conjunct in conjuncts {
        if admission(conjunct) {
            return true;
        }
        if let NativeCondition::Or(left, right) = conjunct {
            if admission(right) {
                guards.push(left);
            } else if admission(left) {
                guards.push(right);
            }
        }
    }
    let mut names = Vec::new();
    let mut constants = std::collections::BTreeSet::new();
    for guard in &guards {
        guard.dimensions(&mut names);
        guard.constants(&mut constants);
    }
    names.sort();
    names.dedup();
    let [name] = names.as_slice() else {
        return false;
    };
    let past = constants.last().map_or(0, |greatest| greatest + 1);
    (0..=past).all(|value| {
        guards.iter().any(|guard| {
            guard.decided(
                &|dimension: &str| (dimension == name.as_str()).then_some(value),
                &|_: &str| None,
            ) == Some(false)
        })
    })
}

#[test]
fn vulkan_natives_bind_only_decoded_weights() {
    let vulkan_decoded = Form::named(BackendName::Vulkan, "DECODED").unwrap();
    let module = kernels();
    let mut bound = 0;
    let mut unadmitted = Vec::new();
    for entry in module.entries() {
        let Some(native) = module.native_implementation(entry.id, BackendName::Vulkan) else {
            continue;
        };
        let asset = module
            .native_asset(entry.id, BackendName::Vulkan)
            .expect("a Vulkan native has a source");
        let mut conjuncts = Vec::new();
        if let Some(constraint) = &native.constraint {
            constraint.conjuncts(&mut conjuncts);
        }
        let slots: std::collections::BTreeSet<&str> =
            asset.text.lines().filter_map(slot_binding).collect();
        for slot in slots {
            let parameter = entry
                .parameters
                .iter()
                .find(|parameter| format!("SEISMIC_{}", native_macro(&parameter.name)) == slot)
                .unwrap_or_else(|| {
                    panic!(
                        "`{}` binds a weight slot to `{slot}`, no parameter of its entry",
                        entry.name
                    )
                });
            let ParameterSummaryKind::Tensor { element, .. } = &parameter.kind else {
                panic!(
                    "`{}` binds a weight slot to `{}`, which is no tensor",
                    entry.name, parameter.name
                );
            };
            bound += 1;
            let admitted = match element {
                ElementSummary::Fixed(name) => {
                    registry::representation(name).is_some_and(|id| vulkan_decoded.of(id) == 1)
                }
                ElementSummary::Parameter(element) => {
                    admits_only_decoded(&conjuncts, element, vulkan_decoded)
                }
            };
            if !admitted {
                unadmitted.push(format!("{} ({}): {}", entry.name, native.declared_in, parameter.name));
            }
        }
    }
    assert!(bound > 0, "some Vulkan native binds a weight");
    assert!(
        unadmitted.is_empty(),
        "Vulkan natives bind weights they do not admit by `form(W, DECODED) == 1`: {unadmitted:#?}"
    );
}

#[test]
fn vulkan_tables_are_held_where_every_device_holds_them() {
    let floor = VULKAN_FLOOR_SHARED_BYTES;
    let module = kernels();
    let id = |name: &str| registry::representation(name).expect("a registered representation");
    let regions = |entry: &str, bindings: ElementBindings, statics: &[(&str, u64)]| {
        let entry = module
            .entries()
            .iter()
            .find(|candidate| candidate.name == entry)
            .expect("the entry");
        let native = module
            .native_implementation(entry.id, BackendName::Vulkan)
            .expect("a Vulkan native");
        let bound = native
            .at_device(&BackendFloor(BackendName::Vulkan))
            .at_elements(&bindings)
            .expect("the weights form");
        let specialization = statics.iter().fold(
            NativeSpecialization::new(),
            |spec, (name, value)| spec.with_static(*name, *value),
        );
        let configuration = bound
            .default_specialization(&specialization)
            .expect("the statics are admissible");
        let mut regions = Vec::new();
        for rows in [1u64, 512] {
            let dimension = |name: &str| match name {
                "M" | "O" => Some(rows),
                _ => configuration.static_value(name),
            };
            for (ordinal, launch) in bound.launches.iter().enumerate() {
                let decoding = launch
                    .kernel
                    .strip_prefix(entry.name.as_str())
                    .and_then(|rest| rest.strip_prefix('_'))
                    .is_some_and(|suffix| DECODING.contains(&suffix));
                if !decoding {
                    continue;
                }
                let parameter =
                    |name: &str| configuration.launch_param(ordinal, name).or(configuration.param(name));
                let bytes = launch
                    .shared_bytes
                    .evaluate(&dimension, &parameter)
                    .expect("the region evaluates");
                regions.push((format!("{} M {rows}", launch.kernel), bytes));
            }
        }
        regions
    };
    let iq1s = id("iq1s@rows16");
    let output = |weight| {
        regions(
            "dense_output",
            ElementBindings::new().bind("A", id("bf16")).bind("DW", weight),
            &[("H", 4096), ("SN", 1), ("IN", 0), ("F", 12288), ("DS", 0)],
        )
    };
    let expand = regions(
        "dense_expand",
        ElementBindings::new()
            .bind("A", id("bf16"))
            .bind("NW", id("f32"))
            .bind("GW", iq1s)
            .bind("UW", iq1s),
        &[("H", 4096), ("PT", 1), ("NM", 4096), ("F", 12288), ("GS", 0), ("US", 0), ("LB", 0)],
    );
    let held = |regions: &[(String, u64)], launch: &str| {
        regions
            .iter()
            .any(|(kernel, bytes)| kernel.contains(launch) && (bytes / 4) % 2 == 1)
    };
    for (regions, gemv, gemm) in [
        (expand, false, false),
        (output(iq1s), true, true),
        (output(id("iq2xxs@rows16")), true, true),
    ] {
        assert!(!regions.is_empty(), "the projection decodes");
        for (launch, bytes) in &regions {
            assert!(
                16 * bytes.div_ceil(16) <= floor,
                "{launch}: {bytes} bytes past the {floor}-byte floor"
            );
            assert_eq!(bytes % 4, 0, "{launch}: a whole u32 length");
        }
        assert_eq!(
            [held(&regions, "gemv1 "), held(&regions, "gemm ")],
            [gemv, gemm],
            "{regions:?}"
        );
    }
}

#[test]
fn vulkan_staged_tables_are_in_their_launches_shared_regions() {
    fn reads(expression: &NativeNatExpr, element: &str, form: Form) -> bool {
        match expression {
            NativeNatExpr::Element(read, ElementQuery::Form(read_form)) => {
                read == element && *read_form == form
            }
            NativeNatExpr::Add(a, b)
            | NativeNatExpr::Sub(a, b)
            | NativeNatExpr::Mul(a, b)
            | NativeNatExpr::Div(a, b)
            | NativeNatExpr::Rem(a, b)
            | NativeNatExpr::CeilDiv(a, b)
            | NativeNatExpr::Min(a, b)
            | NativeNatExpr::Max(a, b) => reads(a, element, form) || reads(b, element, form),
            _ => false,
        }
    }
    let forms = [Form::named(BackendName::Vulkan, "TABLE").unwrap()];
    let module = kernels();
    let mut staging = 0;
    let mut unaccounted = Vec::new();
    for entry in module.entries() {
        let Some(native) = module.native_implementation(entry.id, BackendName::Vulkan) else {
            continue;
        };
        let asset = module
            .native_asset(entry.id, BackendName::Vulkan)
            .expect("a Vulkan native has a source");
        if !asset
            .text
            .lines()
            .any(|line| line.trim() == "#define PACKETS_CONFIG_STAGED_TABLES 1")
        {
            continue;
        }
        staging += 1;
        let elements: std::collections::BTreeSet<&str> = asset
            .text
            .lines()
            .filter_map(slot_binding)
            .filter_map(|slot| {
                let parameter = entry
                    .parameters
                    .iter()
                    .find(|parameter| format!("SEISMIC_{}", native_macro(&parameter.name)) == slot)?;
                match &parameter.kind {
                    ParameterSummaryKind::Tensor {
                        element: ElementSummary::Parameter(element),
                        ..
                    } => Some(element.as_str()),
                    _ => None,
                }
            })
            .collect();
        for launch in &native.launches {
            let Some(suffix) = launch
                .kernel
                .strip_prefix(entry.name.as_str())
                .and_then(|rest| rest.strip_prefix('_'))
            else {
                continue;
            };
            if !DECODING.contains(&suffix) {
                continue;
            }
            for element in &elements {
                for form in &forms {
                    if !reads(&launch.shared_bytes, element, *form) {
                        unaccounted.push(format!(
                            "{} {}: {element} {}",
                            entry.name,
                            launch.kernel,
                            form.name()
                        ));
                    }
                }
            }
        }
    }
    assert!(staging > 0, "some Vulkan native stages its tables");
    assert!(
        unaccounted.is_empty(),
        "decoding launches whose shared regions omit a slot's table: {unaccounted:#?}"
    );
}
