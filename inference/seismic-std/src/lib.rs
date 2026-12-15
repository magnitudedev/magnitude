//! The embedded standard library sources.
//!
//! This crate has zero normal dependencies so `seismic-lang` can depend on
//! `seismic-std` directly without a Cargo cycle. Nothing here is checked or
//! compiled at crate build time: the crate is pure embedded source text.

/// Declarative Seismic representation definitions (all 7 scalar `DType`s,
/// all 29 resident packed formats, and all 28 external GGUF wire formats).
pub const REPR_SOURCES: &[(&str, &str)] = &[
    (
        "std/reprs/scalar.seismic",
        include_str!("../lib/reprs/scalar.seismic"),
    ),
    (
        "std/reprs/affine.seismic",
        include_str!("../lib/reprs/affine.seismic"),
    ),
    (
        "std/reprs/kquants.seismic",
        include_str!("../lib/reprs/kquants.seismic"),
    ),
    (
        "std/reprs/iq_lut.seismic",
        include_str!("../lib/reprs/iq_lut.seismic"),
    ),
    (
        "std/reprs/minifloat.seismic",
        include_str!("../lib/reprs/minifloat.seismic"),
    ),
];

/// Declarative Seismic KV-cache multi-plane affine representation definitions
/// (`AffineK8`, `AffineV4`). Kept separate from [`REPR_SOURCES`] so the locked
/// weight/GGUF representation catalog (`registry::representations()`) is unchanged.
pub const KV_REPR_SOURCES: &[(&str, &str)] = &[(
    "std/reprs/kv_affine.seismic",
    include_str!("../lib/reprs/kv_affine.seismic"),
)];

macro_rules! kernel_sources {
    ($($path:literal),* $(,)?) => {
        &[$((concat!("std/", $path), include_str!(concat!("../lib/", $path)))),*]
    };
}

/// Each standard module checks independently and exports distinct entry names.
pub const KERNEL_SOURCES: &[(&str, &str)] = kernel_sources![
    "constructs/matmul.seismic",
    "kernels/argmax.seismic",
    "kernels/attention.seismic",
    "kernels/attention_gate.seismic",
    "kernels/delta_step.seismic",
    "kernels/elementwise.seismic",
    "kernels/embedding.seismic",
    "kernels/embedding_row.seismic",
    "kernels/gate_projection_add.seismic",
    "kernels/gated_norm.seismic",
    "kernels/gated_projection.seismic",
    "kernels/gelu.seismic",
    "kernels/kv_append.seismic",
    "kernels/layer_norm.seismic",
    "kernels/linear.seismic",
    "kernels/logits.seismic",
    "kernels/norm_gated_projection.seismic",
    "kernels/norm_logits.seismic",
    "kernels/norm_projection.seismic",
    "kernels/projection.seismic",
    "kernels/projection_add.seismic",
    "kernels/recurrent_prepare.seismic",
    "kernels/rms_norm.seismic",
    "kernels/rotary_prepare.seismic",
    "kernels/sampling.seismic",
    "kernels/weight_import.seismic",
];

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use seismic_lang::program::{check, parser};

    #[test]
    fn embedded_kernel_sources_cover_the_library() {
        let mut paths = BTreeSet::new();
        for dir in ["kernels", "constructs"] {
            let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("lib")
                .join(dir);
            for item in std::fs::read_dir(root).unwrap() {
                let name = item.unwrap().file_name().into_string().unwrap();
                if name.ends_with(".seismic") {
                    paths.insert(format!("std/{dir}/{name}"));
                }
            }
        }
        let embedded = super::KERNEL_SOURCES
            .iter()
            .map(|(path, _)| path.to_string())
            .collect();
        assert_eq!(paths, embedded);
    }

    #[test]
    fn embedded_kernel_library_checks() {
        let mut entries = BTreeSet::new();
        for &(path, src) in super::KERNEL_SOURCES {
            let ast = parser::parse_module(src)
                .unwrap_or_else(|e| panic!("failed to parse `{path}`: {e}"));
            let checked = check::check_module(src, &ast)
                .unwrap_or_else(|e| panic!("failed to check `{path}`: {e}"));
            assert!(!checked.entries().is_empty(), "empty module {path}");
            for name in checked.entries().keys() {
                assert!(
                    entries.insert(name.clone()),
                    "duplicate kernel {name} in {path}"
                );
            }
        }
    }

    #[test]
    fn declarative_repr_library_parses_and_checks_with_exact_counts() {
        let mut scalar_reprs = BTreeSet::new();
        let mut packed_reprs = BTreeSet::new();
        let mut wire_names = BTreeSet::new();
        let mut total_wires = 0usize;

        for &(path, src) in super::REPR_SOURCES {
            let ast = parser::parse_module(src)
                .unwrap_or_else(|e| panic!("failed to parse `{path}`: {e}"));
            let checked = check::check_module(src, &ast)
                .unwrap_or_else(|e| panic!("failed to check `{path}`: {e}"));

            for (name, rdecl) in checked.reprs() {
                let is_scalar = path == "std/reprs/scalar.seismic";
                if is_scalar {
                    assert!(
                        scalar_reprs.insert(name.clone()),
                        "duplicate scalar repr `{name}`"
                    );
                } else {
                    assert!(
                        packed_reprs.insert(name.clone()),
                        "duplicate packed repr `{name}`"
                    );
                }
                for wire in &rdecl.wires {
                    assert!(
                        wire_names.insert(wire.name.clone()),
                        "duplicate wire `{}` in repr `{name}`",
                        wire.name
                    );
                    total_wires += 1;
                }
            }
        }

        let expected_scalars: BTreeSet<String> =
            ["f32", "bf16", "f16", "i32", "u32", "bool", "u64"]
                .into_iter()
                .map(str::to_owned)
                .collect();
        assert_eq!(scalar_reprs, expected_scalars, "scalar repr set mismatch");
        assert_eq!(scalar_reprs.len(), 7);

        let expected_packed: BTreeSet<String> = [
            "q4g64",
            "q4g32",
            "q4g32s",
            "q5g32",
            "q5g32s",
            "q8g32s",
            "q8g32",
            "q2g256",
            "q2g64",
            "q1g128",
            "q2k",
            "q3k",
            "q4k",
            "q5k",
            "q6k",
            "iq4g32s",
            "iq4xs",
            "iq1s",
            "iq1m",
            "iq2xxs",
            "iq2xs",
            "iq2s",
            "iq3xxs",
            "iq3s",
            "nvfp4_e2m1_block16",
            "nvfp4g16",
            "mxfp4g32",
            "mxfp8g32",
            "fp8g128",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        assert_eq!(packed_reprs, expected_packed, "packed repr set mismatch");
        assert_eq!(packed_reprs.len(), 29);

        let expected_wires: BTreeSet<String> = [
            "gguf_q3_k",
            "gguf_iq3_s",
            "gguf_q4_k",
            "gguf_q5_k",
            "gguf_q6_k",
            "gguf_q8_0",
            "gguf_iq4_nl",
            "gguf_iq4_xs",
            "gguf_q4_0",
            "gguf_q5_0",
            "gguf_q5_1",
            "gguf_mxfp4",
            "gguf_nvfp4",
            "gguf_iq2_xs",
            "gguf_iq3_xxs",
            "gguf_iq2_xxs",
            "gguf_q4_1",
            "gguf_q2_k",
            "gguf_tq2_0",
            "gguf_q1_0",
            "gguf_q2_0",
            "gguf_iq2_s",
            "gguf_iq1_s",
            "gguf_iq1_m",
            "gguf_tq1_0",
            "gguf_f8_e4m3_e8m0_1x32",
            "gguf_f8_e4m3_e8m0_32x32",
            "gguf_f8_e4m3_f32_128x128",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        assert_eq!(wire_names, expected_wires, "GGUF wire set mismatch");
        assert_eq!(total_wires, 28);
    }

    #[test]
    fn kv_repr_library_parses_and_checks() {
        let mut names = BTreeSet::new();
        for &(path, src) in super::KV_REPR_SOURCES {
            let ast = parser::parse_module(src)
                .unwrap_or_else(|e| panic!("failed to parse `{path}`: {e}"));
            let checked = check::check_module(src, &ast)
                .unwrap_or_else(|e| panic!("failed to check `{path}`: {e}"));
            for name in checked.reprs().keys() {
                assert!(names.insert(name.clone()), "duplicate KV repr `{name}`");
            }
        }
        let expected: BTreeSet<String> = ["AffineK8", "AffineV4"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert_eq!(names, expected);
    }
}
