// Shared inputs for the compiler tests that specialize the engine corpus.
use seismic_lang::program::ast::{ConstTypeAst, FnDecl, ReprBoundAst, StagedParamAst};
use seismic_lang::program::{ConstValue, StagedBindings};
use seismic_lang::registry::representation;

mod ports {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/ports.rs"));
}
pub use ports::OptionalPorts;

/// Preserve the hard-clamp witness for the general corpus. Dedicated SITU
/// witnesses specialize the paired F32 caps instead. The optional pool
/// projections select the corresponding mode and normalization together.
pub fn bindings(decl: &FnDecl, weight: &str, ports: OptionalPorts) -> StagedBindings {
    let mut b = StagedBindings::default();
    for sp in &decl.staged_params {
        match sp {
            StagedParamAst::Dim { .. } => {}
            StagedParamAst::Repr { name, bound, .. } => {
                let repr = if matches!(bound, Some(ReprBoundAst::Float)) {
                    "f16"
                } else {
                    weight
                };
                b.reprs
                    .insert(name.clone(), representation(repr).expect(repr));
            }
            StagedParamAst::Const { name, ty, .. } => {
                let value = match ty {
                    ConstTypeAst::Bool => ConstValue::Bool(name == "STORED_KEY_VALUE" && !ports.values),
                    ConstTypeAst::I32 => ConstValue::I32(1),
                    ConstTypeAst::U32 => ConstValue::U32(4),
                    ConstTypeAst::U64 => ConstValue::U64(1),
                    ConstTypeAst::F32 => ConstValue::from_f32(1.0),
                    ConstTypeAst::Named(en) => ConstValue::EnumVariant {
                        enum_name: en.clone(),
                        ordinal: u32::from(
                            ports.values && matches!(en.as_str(), "PoolMode" | "PoolNorm"),
                        ),
                    },
                    ConstTypeAst::Option(_) if matches!(name.as_str(), "GLU_LIMIT" | "SOFTCAP") => {
                        ConstValue::from_f32(7.0)
                    }
                    ConstTypeAst::Option(_) => continue,
                };
                b.consts.insert(name.clone(), value);
            }
        }
    }
    ports.bind(decl, &mut b);
    b
}
