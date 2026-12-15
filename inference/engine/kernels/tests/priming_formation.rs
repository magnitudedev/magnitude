//! Verify the emitted Vulkan ABI of projection and history priming. Physical
//! multi-plane outputs must stay separate even when query projection is absent.
#[path = "common/formation.rs"]
mod formation;
use magnitude_kernels::entries::{attention_append, attention_project, dense_output};
use seismic::{kernel::RowRegime, BackendName, Element};
use seismic_lang::{
    program::ConstValue,
    registry::{self, Layout, OperandRecipe, RepresentationKind},
};

fn projection(q: u32, weights: [Element; 3]) {
    let target = formation::floor(BackendName::Vulkan);
    let mut b = formation::bindings::<attention_project::Entry>();
    for id in b.reprs.values_mut() {
        *id = Element::bf16().id()
    }
    for (slot, element) in ["QW", "KW", "VW"].into_iter().zip(weights) {
        *b.reprs.get_mut(slot).unwrap() = element.id();
    }
    b.known_dims = [("D".into(), 2560), ("K".into(), 1024), ("V".into(), 1024)].into();
    if q != 0 {
        b.known_dims.insert("Q".into(), q);
    }
    b.consts.insert(
        "MODE".into(),
        ConstValue::EnumVariant {
            enum_name: "ProjectMode".into(),
            ordinal: u32::from(q == 0),
        },
    );
    for name in ["query_weight", "query_out"] {
        *b.optional_ports.get_mut(name).unwrap() = q != 0;
    }
    *b.optional_ports.get_mut("input_norm").unwrap() = true;
    let compiled = formation::form::<attention_project::Entry>(&target, &b, RowRegime::Prefill);
    let has = |name: &str| {
        compiled
            .dispatch_layout()
            .tensor_params
            .iter()
            .any(|p| p.name == name)
    };
    assert_eq!(has("query_out"), q != 0);
    assert_eq!(has("query_weight"), q != 0);
    assert!(has("key_out") && has("value_out"));
}

#[test]
fn vulkan_priming_abi_forms() {
    let target = formation::floor(BackendName::Vulkan);
    for affine in [false, true] {
        for fresh in [false, true] {
            for key_norm in [false, true] {
                for value_norm in [false, true] {
                    let mut b = formation::bindings::<attention_append::Entry>();
                    for id in b.reprs.values_mut() {
                        *id = Element::bf16().id()
                    }
                    if affine {
                        b.reprs
                            .insert("K".into(), Element::named("AffineK8").unwrap().id());
                        b.reprs
                            .insert("V".into(), Element::named("AffineV4").unwrap().id());
                    }
                    b.known_dims = [("KV".into(), 4), ("P".into(), 32), ("S".into(), 192)].into();
                    for (name, live) in [
                        ("fresh_v", fresh),
                        ("key_norm", key_norm),
                        ("value_norm", value_norm),
                    ] {
                        *b.optional_ports.get_mut(name).unwrap() = live;
                    }
                    let prepared =
                        formation::form::<attention_append::Entry>(&target, &b, RowRegime::Prefill);
                    for name in ["history_k", "history_v"] {
                        let t = prepared
                            .dispatch_layout()
                            .tensor_params
                            .iter()
                            .find(|t| t.name == name)
                            .unwrap();
                        assert!(t.is_slab);
                        assert_eq!(t.multi_plane.is_some(), affine);
                        assert_eq!(t.aux_planes.len(), usize::from(affine));
                        for aux in &t.aux_planes {
                            assert_ne!(t.buffer_ordinal, aux.buffer_ordinal)
                        }
                    }
                }
            }
        }
    }
    for q in [0, 8192] {
        for w in [
            Element::bf16(),
            Element::stored("q8g32s", Layout::Rows16).unwrap(),
        ] {
            projection(q, [w; 3]);
        }
    }
}

#[test]
fn vulkan_staged_table_projections_form() {
    let target = formation::floor(BackendName::Vulkan);
    // The compiler owns table staging. Exercise every resident row layout,
    // including table-backed recipes even when the selected launch streams them.
    let mut rounded = Vec::new();
    for rep in registry::representations() {
        if !matches!(&rep.kind,RepresentationKind::PackedRows(rows) if rows.layout==Layout::Rows16)
        {
            continue;
        }
        let mut b = formation::bindings::<dense_output::Entry>();
        b.reprs.insert("DW".into(), rep.id);
        b.reprs.insert("A".into(), Element::bf16().id());
        b.known_dims = [("H".into(), 2048), ("F".into(), 4096)].into();
        formation::form::<dense_output::Entry>(&target, &b, RowRegime::Prefill);
        if rep.operands == OperandRecipe::Rounded {
            rounded.push(Element::from_id(rep.id));
        }
    }
    assert!(rounded.len() >= 2);
    let plain = Element::stored("q8g32s", Layout::Rows16).unwrap();
    for (i, &weight) in rounded.iter().enumerate() {
        projection(8192, [weight, rounded[(i + 1) % rounded.len()], plain]);
    }
}
