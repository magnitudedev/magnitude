//! The Vulkan projection GEMM's sub-tile domain, over every kernel the crate
//! declares.

mod common;

use seismic_lang::native_source::identifiers;

/// Every Vulkan implementation whose source includes the projection GEMM
/// template and tunes its sub-tile cannot hold the sub-tile the template
/// states it cannot run, whatever its declaration lists. The implementations
/// are derived from their sources, not listed, and the constraint is asked
/// whether it can hold there, so elements, statics and the rule's spelling do
/// not matter.
#[test]
fn every_vulkan_user_of_the_projection_gemm_excludes_its_spilling_sub_tile() {
    let module = common::kernels();
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    let directory = std::path::Path::new(&manifest).join("kernels");
    let template = std::fs::read_to_string(directory.join("vulkan/lib/projection/gemm.glsl"))
        .expect("the template is readable");
    let stated = |name: &str| -> u64 {
        template
            .lines()
            .find_map(|line| line.strip_prefix(&format!("#define {name} ")))
            .unwrap_or_else(|| panic!("the template states {name}"))
            .trim()
            .parse()
            .expect("the template states an integer")
    };
    let spilling = (
        stated("PROJECTION_GEMM_SPILLING_SUB_M"),
        stated("PROJECTION_GEMM_SPILLING_SUB_N"),
    );
    let mut users = 0;
    for entry in module.entries() {
        let Some(native) = module.native_implementation(entry.id, seismic::BackendName::Vulkan) else {
            continue;
        };
        let asset = module
            .native_asset(entry.id, seismic::BackendName::Vulkan)
            .unwrap_or_else(|| panic!("{} has a Vulkan source", entry.name));
        // The checker's own tokenizer: identifiers outside comments and literals.
        let tokens = identifiers(asset.text);
        let reads = |name: &str| tokens.iter().any(|(token, _)| *token == name);
        let tunes_sub_tile = reads("SEISMIC_TUNE_SUB_M") && reads("SEISMIC_TUNE_SUB_N");
        let includes_template = reads("PROJECTION_GEMM_SPILLING_SUB_M");
        let constraint = native.constraint.as_ref();
        // Whether the constraint can hold with the sub-tile at `at` and every
        // other name unknown.
        let can_hold = |at: (u64, u64)| {
            constraint.map_or(true, |constraint| {
                constraint.may_hold(&|_| None, &|name| match name {
                    "SUB_M" => Some((at.0, at.0)),
                    "SUB_N" => Some((at.1, at.1)),
                    _ => None,
                })
            })
        };
        if tunes_sub_tile && includes_template {
            users += 1;
            assert!(!can_hold(spilling), "{} can hold the spilling sub-tile", entry.name);
            assert!(can_hold((32, 32)), "{} holds no sub-tile at all", entry.name);
        } else {
            assert!(
                can_hold(spilling),
                "{} is constrained though it is not a user of the template",
                entry.name
            );
        }
    }
    assert!(users > 0, "no implementation uses the template");
}

#[test]
fn vulkan_routed_experts_default_sub_m_respects_128_thread_matrix_device() {
    use magnitude_kernels::routed_experts;
    use seismic::{BackendName, Element, EntryContract};
    use seismic_lang::registry::Layout;

    struct OverrideDevice {
        overrides: &'static [(&'static str, u64)],
    }

    impl seismic::device::DeviceValues for OverrideDevice {
        fn value(&self, name: &str) -> u64 {
            self.overrides
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| *v)
                .unwrap_or_else(|| seismic::device::BackendFloor(BackendName::Vulkan).value(name))
        }

        fn measured(&self, name: &str) -> Option<u64> {
            seismic::device::BackendFloor(BackendName::Vulkan).measured(name)
        }
    }

    let bf16 = Element::bf16();
    let iq2xs = Element::stored("iq2xs", Layout::Rows16).unwrap();
    let iq3xxs = Element::stored("iq3xxs", Layout::Rows16).unwrap();
    let elements = [
        ("A", bf16),
        ("EGW", iq2xs),
        ("EUW", iq2xs),
        ("EDW", iq3xxs),
    ];
    let dims = [
        ("H", 2048u64),
        ("F", 512),
        ("E", 256),
        ("GS", 0),
        ("US", 0),
        ("X", 0),
        ("QS", 0),
        ("R", 1),
        ("LB", 0),
        ("M", 1024),
        ("B", 256),
        ("T", 32),
    ];

    for (label, overrides, expected_sub_m) in [
        ("128-thread matrix device", &[("matrix", 1u64), ("max_group_threads", 128u64)][..], 64u64),
        ("256-thread matrix device", &[("matrix", 1u64), ("max_group_threads", 256u64)][..], 32u64),
        ("512-thread matrix device", &[("matrix", 1u64), ("max_group_threads", 512u64)][..], 16u64),
        ("1024-thread matrix device", &[("matrix", 1u64), ("max_group_threads", 1024u64)][..], 16u64),
        ("128-thread non-matrix device", &[("matrix", 0u64), ("max_group_threads", 128u64)][..], 64u64),
        ("1024-thread non-matrix device", &[("matrix", 0u64), ("max_group_threads", 1024u64)][..], 32u64),
    ] {
        let dev = OverrideDevice { overrides };
        let params = routed_experts::Entry::contract_default_params(
            BackendName::Vulkan,
            Some(&dev),
            &elements,
            &dims,
        )
        .unwrap_or_else(|e| panic!("{label}: default params failed: {e}"));
        let sub_m = params
            .iter()
            .find(|(k, _)| *k == "SUB_M")
            .map(|(_, v)| *v)
            .expect("SUB_M present");
        assert_eq!(sub_m, expected_sub_m, "{label}: unexpected default SUB_M ({params:?})");
        routed_experts::Entry::contract_admit(
            BackendName::Vulkan,
            Some(&dev),
            &elements,
            &dims,
            &params,
        )
        .unwrap_or_else(|e| panic!("{label}: default params failed contract_admit ({params:?}): {e}"));
    }
}
