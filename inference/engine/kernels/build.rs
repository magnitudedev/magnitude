use std::path::{Path, PathBuf};

include!("tests/gguf_formats/widths.rs");

fn main() {
    println!("cargo:rerun-if-changed=tests/gguf_formats/widths.rs");
    let _artifacts = seismic_build::Build::new("kernels")
        .source("kernels")
        .mode(seismic_build::EmitMode::Facade {
            bundle_crate: "magnitude_kernels_bundle".to_owned(),
            contracts_crate: "magnitude_kernels_contracts".to_owned(),
            cpu_crate: "magnitude_kernels_cpu".to_owned(),
        })
        .run()
        .unwrap_or_else(|error| {
            panic!("checking engine Seismic sources and generating facade bindings failed: {error}")
        });

    let _v2_artifacts = seismic_build::v2::BuildV2::new("kernels_v2")
        .source("kernels_v2")
        .run()
        .unwrap_or_else(|error| {
            panic!("checking Seismic v2 kernel sources and generating v2 bindings failed: {error}")
        });

    gguf_format_tests(&PathBuf::from(
        std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"),
    ));
}

/// Writes `gguf_format_tests.rs`: the macro `gguf_format_tests!`, whose arm
/// for a layout (`rows16; every: [..]; partial_block: [..]; own_storage:
/// [..]`) expands to `mod gguf` with one module for each storage the
/// registry converts GGUF formats into in that layout, holding one module
/// for each such format, in ggml id order, a format under a scale grid
/// named for it too (`gguf::q2g256::tq2_0`, `gguf::mxfp8g32::f8_e4m3_e8m0_32x32`,
/// `gguf::fp8g128::f8_e4m3_f32_128x128`).
fn gguf_format_tests(out: &Path) {
    use magnitude_ggml::Encoding;
    use seismic_lang::registry::{self, GgufScales, Grid, Layout, OperandRecipe};
    let mut arms = String::new();
    for layout in Layout::ALL {
        let mut storages: Vec<(String, String)> = Vec::new();
        for (encoding, scales) in Encoding::ALL
            .into_iter()
            .flat_map(|encoding| GgufScales::ALL.map(|scales| (encoding, scales)))
        {
            let Some(source) = registry::gguf_packet_source(encoding, scales) else {
                continue;
            };
            let packet = registry::external_packet(source).expect("a GGUF source is external storage");
            let block = u64::from(packet.logical_group);
            let (module, scales) = match scales {
                GgufScales::Own => (
                    encoding.ggml_name().to_ascii_lowercase(),
                    "::seismic::GgufScales::Own".to_owned(),
                ),
                GgufScales::Grid(Grid { scale, tile: [rows, columns] }) => (
                    registry::representation_info(source)
                        .name
                        .strip_prefix("gguf_")
                        .expect("a GGUF source's name is `gguf_` and its own")
                        .to_owned(),
                    format!(
                        "::seismic::GgufScales::Grid(::seismic::Grid {{ scale: ::seismic::GridScale::{scale:?}, tile: [{rows}, {columns}] }})"
                    ),
                ),
            };
            for operands in OperandRecipe::ALL {
                let Some(element) = registry::conversion_destination(source, layout, operands)
                else {
                    continue;
                };
                let name = format!(
                    "{}{}",
                    registry::representation_info(element).representation,
                    operands.suffix()
                );
                let index = storages
                    .iter()
                    .position(|(known, _)| *known == name)
                    .unwrap_or_else(|| {
                        let own = if operands == OperandRecipe::Rounded {
                            format!(
                                " crate::gguf_format_tests!(@tests {encoding:?} [{scales}] {operands:?}: $($own)*);"
                            )
                        } else {
                            String::new()
                        };
                        storages.push((name, own));
                        storages.len() - 1
                    });
                let mut tests = String::from("$($every)*");
                if partial_block_widths(block as usize).next().is_some() {
                    tests.push_str(" $($partial)*");
                }
                storages[index].1.push_str(&format!(
                    " pub mod {module} {{ crate::gguf_format_tests!(@tests {encoding:?} [{scales}] {operands:?}: {tests}); }}"
                ));
            }
        }
        let modules: String = storages
            .iter()
            .map(|(name, body)| format!("            pub mod {name} {{{body} }}\n"))
            .collect();
        arms.push_str(&format!(
            "    ({}; every: [$($every:ident)*]; partial_block: [$($partial:ident)*]; own_storage: [$($own:ident)*] $(;)?) => {{\n        mod gguf {{\n{modules}        }}\n    }};\n",
            layout.as_str()
        ));
    }
    let text = format!(
        "/// Generated by `build.rs` (`gguf_format_tests`) from the registry.\nmacro_rules! gguf_format_tests {{\n{arms}    (@tests $encoding:ident [$scales:expr] $operands:ident: $($test:ident)*) => {{\n        $(\n            #[test]\n            fn $test() {{\n                crate::$test(crate::Format {{\n                    encoding: ::magnitude_ggml::Encoding::$encoding,\n                    scales: $scales,\n                    operands: ::seismic::OperandRecipe::$operands,\n                }});\n            }}\n        )*\n    }};\n}}\n"
    );
    let path = out.join("gguf_format_tests.rs");
    if std::fs::read_to_string(&path).ok().as_deref() != Some(text.as_str()) {
        std::fs::write(&path, text)
            .unwrap_or_else(|error| panic!("writing gguf_format_tests.rs: {error}"));
    }
}
