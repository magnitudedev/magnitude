//! Lane E1 Seismic v2 Corpus Migration Verification Test.
//!
//! Loads all 13 assigned v2 kernel files in `inference/engine/kernels/kernels_v2/`,
//! parses and typechecks every module through `seismic_lang::v2`, monomorphizes
//! every `fn` entry, lifts it into `LoopProgramV2`, and runs `verify_program_v2`.

use std::path::PathBuf;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::v2::ast::{ConstTypeAst, ReprBoundAst, StagedParamAst};
use seismic_lang::v2::{
    check_module, monomorphize_entry, parse_module, CheckedEntryV2, CheckedModuleV2, ConstValue,
    StagedBindings,
};
use seismic_loop_ir::v2::lift::lift_monomorphized_entry_v2;
use seismic_loop_ir::v2::verify::verify_program_v2;

const LANE_E1_FILES: &[&str] = &[
    "functions.seismic",
    "rounding.seismic",
    "residual.seismic",
    "per_layer_gate.seismic",
    "import.seismic",
    "sampling.seismic",
    "draft.seismic",
    "guess.seismic",
    "verify_rows.seismic",
    "dflash.seismic",
    "target.seismic",
    "ngram.seismic",
    "pooled.seismic",
];

fn kernels_v2_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../engine/kernels/kernels_v2")
}

fn default_bindings_for_entry(
    module: &CheckedModuleV2,
    entry: &CheckedEntryV2,
) -> StagedBindings {
    let f16_repr = registry::representation("f16").expect("f16 representation");
    let f32_repr = registry::representation("f32").expect("f32 representation");

    let mut b = StagedBindings::default();
    for sp in &entry.decl.staged_params {
        match sp {
            StagedParamAst::Dim { .. } => {}
            StagedParamAst::Const { name, ty, .. } => {
                let val = match ty {
                    ConstTypeAst::Bool => ConstValue::Bool(false),
                    ConstTypeAst::I32 => ConstValue::I32(4),
                    ConstTypeAst::U32 => ConstValue::U32(4),
                    ConstTypeAst::U64 => ConstValue::U64(4),
                    ConstTypeAst::F32 => ConstValue::from_f32(1.0),
                    ConstTypeAst::Option(_) => continue,
                    ConstTypeAst::Named(enum_name) => {
                        assert!(
                            module.enums.contains_key(enum_name),
                            "entry `{}` references unknown const enum `{enum_name}`",
                            entry.decl.name
                        );
                        ConstValue::EnumVariant {
                            enum_name: enum_name.clone(),
                            ordinal: 0,
                        }
                    }
                };
                b.consts.insert(name.clone(), val);
            }
            StagedParamAst::Repr { name, bound, .. } => {
                let repr = match bound {
                    Some(ReprBoundAst::Float) => f16_repr,
                    _ => f32_repr,
                };
                b.reprs.insert(name.clone(), repr);
            }
        }
    }
    for port in &entry.optional_ports {
        b.optional_ports.insert(port.clone(), false);
    }
    b
}

#[test]
fn lane_e1_corpus_parse_check_monomorphize_lift_verify() {
    let root = kernels_v2_dir();
    let precision = PrecisionContract::default_fidelity_margin();

    let mut total_files = 0usize;
    let mut total_fns = 0usize;
    let mut total_consts = 0usize;
    let mut errors = Vec::new();

    for file_name in LANE_E1_FILES {
        let path = root.join(file_name);
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));

        let ast = match parse_module(&src) {
            Ok(a) => a,
            Err(e) => {
                errors.push(format!("{file_name}: parse_module failed: {e}"));
                continue;
            }
        };
        let checked = match check_module(&src, &ast) {
            Ok(c) => c,
            Err(e) => {
                errors.push(format!("{file_name}: check_module failed: {e}"));
                continue;
            }
        };

        total_files += 1;
        total_consts += checked.consts.len();

        for (entry_name, entry) in &checked.entries {
            let bindings = default_bindings_for_entry(&checked, entry);
            let mono = match monomorphize_entry(&checked, entry_name, bindings, precision.clone()) {
                Ok(m) => m,
                Err(e) => {
                    errors.push(format!(
                        "{file_name}::{entry_name}: monomorphize_entry failed: {e}"
                    ));
                    continue;
                }
            };
            let lifted = match lift_monomorphized_entry_v2(&mono) {
                Ok(l) => l,
                Err(e) => {
                    errors.push(format!(
                        "{file_name}::{entry_name}: lift_monomorphized_entry_v2 failed: {e}"
                    ));
                    continue;
                }
            };
            if let Err(e) = verify_program_v2(&lifted.program) {
                errors.push(format!(
                    "{file_name}::{entry_name}: verify_program_v2 failed: {e:?}"
                ));
                continue;
            }
            total_fns += 1;
        }
    }

    assert!(
        errors.is_empty(),
        "Lane E1 verification errors ({}):\n{}",
        errors.len(),
        errors.join("\n")
    );

    assert_eq!(total_files, 13, "expected all 13 Lane E1 files");
    assert_eq!(total_consts, 2, "expected 2 consts in verify_rows.seismic");
    assert!(
        total_fns >= 55,
        "expected all Lane E1 fn entries to be verified, got {total_fns}"
    );
    eprintln!(
        "Lane E1 verified: {total_files} files, {total_fns} fn entries, {total_consts} consts"
    );
}
