//! Lower the language's exact floating-point recipes to SIMT word operations.
//! Floating inputs and results cross this boundary as payloads. A target can
//! replace only a rounded operation explicitly witnessed by the recipe.

use std::sync::Arc;

use super::expr::pred_to_u32;
use crate::{SimtBuilder, SimtCmp};
use seismic_lang::intrinsics::MathOp;
use seismic_lang::reference_math::{
    CmpOp, RecipeStep, ReferenceNode, ReferenceRecipe, ReferenceValue, RoundedF32, ScalarOp,
    WordOp, scalar_recipe,
};
use seismic_lang::syntax::ast::BinaryOp;
use seismic_lang::types::DType;
use seismic_loop_ir::{PureBinaryOp, PureMathOp};

/// One definition per language-interned recipe, in deterministic order of
/// first use. Retain the Arc so host addresses never enter generated code.
pub(crate) struct WordFunctions<T>(Vec<(Arc<ReferenceRecipe>, usize, T)>);

impl<T> WordFunctions<T> {
    pub(crate) fn new() -> Self {
        Self(Vec::new())
    }

    pub(crate) fn definitions(&self) -> impl Iterator<Item = &T> {
        self.0.iter().map(|(_, _, definition)| definition)
    }

    pub(crate) fn intern(
        &mut self,
        recipe: &Arc<ReferenceRecipe>,
        arity: usize,
        build: impl FnOnce(usize) -> Result<T, String>,
    ) -> Result<&T, String> {
        let index = match self.0.iter().position(|(r, _, _)| Arc::ptr_eq(r, recipe)) {
            Some(index) => {
                assert_eq!(self.0[index].1, arity, "exact word recipe arity");
                index
            }
            None => {
                let count = recipe.nodes().iter()
                    .filter(|node| matches!(node, ReferenceNode::Input { .. })).count();
                assert_eq!(count, arity, "exact word recipe arity");
                let index = self.0.len();
                self.0.push((recipe.clone(), count, build(index)?));
                index
            }
        };
        Ok(&self.0[index].2)
    }
}

fn rounded<B: SimtBuilder>(
    b: &B,
    op: RoundedF32,
    inputs: &[ReferenceValue],
    get: impl Fn(ReferenceValue) -> B::U32,
) -> B::U32 {
    let arg = |i: usize| b.bitcast_u32_to_f32(get(inputs[i]));
    let result = match op {
        RoundedF32::Add => b.add_f32(arg(0), arg(1)),
        RoundedF32::Sub => {
            let neg = b.xor_u32(get(inputs[1]), b.const_u32(1 << 31));
            b.add_f32(arg(0), b.bitcast_u32_to_f32(neg))
        }
        RoundedF32::Mul => b.mul_f32(arg(0), arg(1)),
        RoundedF32::Div => b.div_f32(arg(0), arg(1)),
        RoundedF32::Sqrt => b.sqrt_f32(arg(0)),
        RoundedF32::Fma => b.fma_f32(arg(0), arg(1), arg(2)),
    };
    canonical_bits(b, result)
}

fn canonical_bits<B: SimtBuilder>(b: &B, result: B::F32) -> B::U32 {
    // Native NaN sign and payload are not portable.
    let bits = b.bitcast_f32_to_u32(result);
    let magnitude = b.and_u32(bits, b.const_u32(0x7fff_ffff));
    let nan = b.cmp_u32(SimtCmp::Gt, magnitude, b.const_u32(0x7f80_0000));
    b.selp_u32(b.const_u32(0x7fc0_0000), bits, nan)
}

/// Floating recipes operate on 32-bit limbs, including in the wide fixed-point
/// kernels. Never truncate a 64-bit word or drop a checked operation's failure.
pub(crate) fn emit_inline<B: SimtBuilder>(
    b: &B,
    recipe: &ReferenceRecipe,
    inputs: &[B::U32],
) -> Result<B::U32, String> {
    if !recipe.failures().is_empty() {
        return Err("floating arithmetic recipe has unhandled failure predicates".into());
    }
    let mut values: Vec<Option<B::U32>> = vec![None; recipe.nodes().len()];
    for (ordinal, step) in recipe.steps(|op| b.supports_rounded_f32(op)) {
        let get =
            |value: ReferenceValue| values[value.ordinal()].expect("recipe use before definition");
        let word = match step {
            RecipeStep::Rounded(op, operands) => rounded(b, op, operands, get),
            RecipeStep::Terminal(node) => match *node {
                ReferenceNode::Input { operand, dtype } => {
                    if dtype == DType::U64 {
                        return Err("wide input to a floating word recipe".into());
                    }
                    inputs[operand as usize]
                }
                ReferenceNode::Constant(value) => {
                    if value.dtype() == DType::U64 {
                        return Err("wide constant in a floating word recipe".into());
                    }
                    b.const_u32(value.bits() as u32)
                }
                ReferenceNode::Word { op, a, b: c } => match op {
                    WordOp::Add => b.add_u32(get(a), get(c)),
                    WordOp::Sub => b.sub_u32(get(a), get(c)),
                    WordOp::Mul => b.mul_u32(get(a), get(c)),
                    WordOp::And => b.and_u32(get(a), get(c)),
                    WordOp::Or => b.or_u32(get(a), get(c)),
                    WordOp::Xor => b.xor_u32(get(a), get(c)),
                    WordOp::Shl => b.shl_u32(get(a), get(c)),
                    WordOp::Shr => b.shr_u32(get(a), get(c)),
                },
                ReferenceNode::Compare { op, a, b: c } => {
                    let cmp = match op {
                        CmpOp::Eq => SimtCmp::Eq,
                        CmpOp::Ne => SimtCmp::Ne,
                        CmpOp::Lt => SimtCmp::Lt,
                        CmpOp::Le => SimtCmp::Le,
                        CmpOp::Gt => SimtCmp::Gt,
                        CmpOp::Ge => SimtCmp::Ge,
                    };
                    pred_to_u32(b, b.cmp_u32(cmp, get(a), get(c)))
                }
                ReferenceNode::And { a, b: c } => b.and_u32(get(a), get(c)),
                ReferenceNode::Not { value } => b.xor_u32(get(value), b.const_u32(1)),
                ReferenceNode::Select { condition, yes, no } => {
                    let pred = b.cmp_u32(SimtCmp::Ne, get(condition), b.const_u32(0));
                    b.selp_u32(get(yes), get(no), pred)
                }
                ReferenceNode::Bits { value } => get(value),
                ReferenceNode::FromBits { value, dtype } => match dtype {
                    DType::F16 | DType::BF16 => b.and_u32(get(value), b.const_u32(0xffff)),
                    DType::Bool => b.and_u32(get(value), b.const_u32(1)),
                    DType::F32 | DType::U32 | DType::I32 => get(value),
                    DType::U64 => return Err("wide type in a floating word recipe".into()),
                },
                ReferenceNode::Resize { .. } => {
                    return Err("wide resize in a floating word recipe".into());
                }
            },
        };
        values[ordinal] = Some(word);
    }
    Ok(values[recipe.output().ordinal()].expect("live recipe output"))
}

fn cast<B: SimtBuilder>(b: &B, word: B::U32, from: DType, to: DType) -> Result<B::U32, String> {
    if from == to {
        return Ok(word);
    }
    b.emit_word_recipe(&scalar_recipe(ScalarOp::Cast(to), &[from]), &[word])
}

/// Emit the storage rounding used by a typed RoundTo expression, including
/// canonical NaN handling under exact math.
pub fn round_to<B: SimtBuilder>(
    b: &B,
    value: B::F32,
    dtype: DType,
    exact: bool,
) -> Result<B::F32, String> {
    if dtype == DType::F32 {
        return Ok(value);
    }
    if !dtype.is_float() {
        return Err(format!("non-floating rounding boundary {dtype:?}"));
    }
    if !exact || b.supports_exact_storage_rounding(dtype) {
        let widened = match dtype {
            DType::F16 => b.cvt_f16_to_f32(b.cvt_f32_to_f16(value)),
            DType::BF16 => b.cvt_bf16_to_f32(b.cvt_f32_to_bf16(value)),
            _ => unreachable!("only narrow float storage reaches conversion"),
        };
        return Ok(if exact {
            b.bitcast_u32_to_f32(canonical_bits(b, widened))
        } else {
            widened
        });
    }
    let narrow = cast(b, b.bitcast_f32_to_u32(value), DType::F32, dtype)?;
    Ok(b.bitcast_u32_to_f32(cast(b, narrow, dtype, DType::F32)?))
}

fn apply<B: SimtBuilder>(
    b: &B,
    recipe: &Arc<ReferenceRecipe>,
    args: &[B::F32],
    dtype: DType,
) -> Result<B::F32, String> {
    let words = args
        .iter()
        .map(|&arg| cast(b, b.bitcast_f32_to_u32(arg), DType::F32, dtype))
        .collect::<Result<Vec<_>, _>>()?;
    let result = b.emit_word_recipe(recipe, &words)?;
    Ok(b.bitcast_u32_to_f32(cast(b, result, dtype, DType::F32)?))
}

pub(super) fn math<B: SimtBuilder>(
    b: &B,
    op: PureMathOp,
    args: &[B::F32],
    dtype: DType,
) -> Result<B::F32, String> {
    apply(b, &op.reference_recipe(dtype), args, dtype)
}

pub(super) fn binary<B: SimtBuilder>(
    b: &B,
    op: PureBinaryOp,
    x: B::F32,
    y: B::F32,
    dtype: DType,
) -> Result<B::F32, String> {
    let op = match op {
        PureBinaryOp::Add => ScalarOp::Binary(BinaryOp::Add),
        PureBinaryOp::Sub => ScalarOp::Binary(BinaryOp::Sub),
        PureBinaryOp::Mul => ScalarOp::Binary(BinaryOp::Mul),
        PureBinaryOp::Max => ScalarOp::Math(MathOp::Max),
        PureBinaryOp::Min => ScalarOp::Math(MathOp::Min),
        _ => return Err(format!("invalid floating arithmetic operator {op:?}")),
    };
    apply(b, &scalar_recipe(op, &[dtype; 2]), &[x, y], dtype)
}

pub(super) fn fma<B: SimtBuilder>(
    b: &B,
    x: B::F32,
    y: B::F32,
    z: B::F32,
    dtype: DType,
) -> Result<B::F32, String> {
    let recipe = scalar_recipe(ScalarOp::Math(MathOp::Fma), &[dtype; 3]);
    apply(b, &recipe, &[x, y, z], dtype)
}

pub(super) fn div_rem<B: SimtBuilder>(
    b: &B,
    x: B::F32,
    y: B::F32,
    remainder: bool,
    dtype: DType,
) -> Result<B::F32, String> {
    let op = if remainder {
        BinaryOp::Rem
    } else {
        BinaryOp::Div
    };
    let recipe = scalar_recipe(ScalarOp::Binary(op), &[dtype; 2]);
    apply(b, &recipe, &[x, y], dtype)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use seismic_lang::reference_math::{ReferenceScalar, evaluate};

    #[test]
    fn emitted_word_math_matches_the_language_on_boundary_payloads() {
        let b = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "exact_word_math");
        let x = b.bitcast_u32_to_f32(b.load_param_u32(0));
        let out = b.load_buf_base(0);
        let ops = [PureMathOp::Rint, PureMathOp::Sqrt];
        for (i, op) in ops.into_iter().enumerate() {
            let y = math(&b, op, &[x], DType::F32).unwrap();
            b.st_global_u32(out, b.const_u32(i as u32 * 4), b.bitcast_f32_to_u32(y));
        }
        for bits in [
            0x8000_0000,
            1,
            0x4020_0000,
            0xbfc0_0000,
            0xff80_0001,
            0x7f80_0000,
        ] {
            let mut mem = CpuExecMemory::new();
            mem.set_u32s(0, &[0; 2]);
            let mut params = CpuExecParams::default();
            params.u32_params.insert(0, bits);
            b.execute(&mut mem, &params).unwrap();
            for (i, op) in ops.into_iter().enumerate() {
                let recipe = op.reference_recipe(DType::F32);
                let expected = evaluate(&recipe, &[ReferenceScalar::F32(bits)]).unwrap();
                assert_eq!(
                    mem.read_u32(0, i).unwrap(),
                    expected.bits() as u32,
                    "{op:?} on {bits:x}"
                );
            }
        }
    }

    #[test]
    fn exact_cpu_storage_rounding_matches_the_reference_at_conversion_boundaries() {
        let b = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "rounded_storage");
        b.set_exact_math(true);
        let x = b.bitcast_u32_to_f32(b.load_param_u32(0));
        let types = [DType::F16, DType::BF16];
        let recipes = types.map(|ty| {
            (
                scalar_recipe(ScalarOp::Cast(ty), &[DType::F32]),
                scalar_recipe(ScalarOp::Cast(DType::F32), &[ty]),
            )
        });
        for (i, ty) in types.into_iter().enumerate() {
            assert!(b.supports_exact_storage_rounding(ty));
            let y = round_to(&b, x, ty, true).unwrap();
            b.st_global_u32(b.load_buf_base(0), b.const_u32(i as u32 * 4), b.bitcast_f32_to_u32(y));
        }
        for bits in [
            0, 1, 0x0000_8000, 0x0000_8001, 0x0001_8000, 0x3300_0000,
            0x3300_0001, 0x387f_e000, 0x3f80_1000, 0x3f80_3000, 0x477f_f000,
            0x7f7f_ffff, 0x7f80_0000, 0x7f80_0001, 0x7fc0_1234,
        ] {
            for payload in [bits, bits | 0x8000_0000] {
                let mut mem = CpuExecMemory::new();
                mem.set_u32s(0, &[0, 0]);
                let mut params = CpuExecParams::default();
                params.u32_params.insert(0, payload);
                b.execute(&mut mem, &params).unwrap();
                for (i, (narrow, widen)) in recipes.iter().enumerate() {
                    let stored = evaluate(narrow, &[ReferenceScalar::F32(payload)]).unwrap();
                    let expected = evaluate(widen, &[stored]).unwrap();
                    assert_eq!(mem.read_u32(0, i).unwrap(), expected.bits() as u32,
                        "storage {:?} at {payload:08x}", types[i]);
                }
            }
        }
    }

    #[test]
    fn forwarded_storage_rounding_survives_a_wider_consumer() {
        use crate::lower::{LowerEnv, LoweringContext, expr::eval_pure_expr_f32};
        use seismic_loop_ir::PureExpr;

        // Exactly halfway from 1.0 to the next positive binary16 value.
        let expr = PureExpr::RoundTo {
            arg: Box::new(PureExpr::Const(ReferenceScalar::F32(0x3f80_1000))),
            repr: seismic_lang::registry::dense(DType::F16),
            dtype: DType::F32,
        };
        for exact in [false, true] {
            let b = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "forwarded_rounding");
            let ctx = LoweringContext::default();
            let mut env = LowerEnv::new(&ctx);
            env.exact_math = exact;
            let value = eval_pure_expr_f32(&b, &expr, &env).unwrap();
            b.st_global_u32(
                b.load_buf_base(0),
                b.const_u32(0),
                b.bitcast_f32_to_u32(value),
            );
            let mut mem = CpuExecMemory::new();
            mem.set_u32s(0, &[0]);
            b.execute(&mut mem, &CpuExecParams::default()).unwrap();
            assert_eq!(mem.read_u32(0, 0).unwrap(), 1.0f32.to_bits());
        }
    }

    #[test]
    #[cfg(unix)]
    fn exact_cpu_primitives_are_bounded_and_match_the_word_oracle() {
        let isa = if cfg!(target_arch = "aarch64") {
            CpuIsa::ArmNeonSdot
        } else {
            CpuIsa::X86Avx512Vnni
        };
        let b = CpuSimdEmitter::new(isa, "exact_cpu_primitives");
        b.set_exact_math(true);
        let inputs = b.load_buf_base(0);
        let output = b.load_buf_base(1);
        let lanes = b.subgroup_size() as usize;
        let stride = lanes as u32 * 4;
        let offset = |plane: usize| {
            b.add_u32(
                b.mul_u32(b.tid_x(), b.const_u32(4)),
                b.const_u32(plane as u32 * stride),
            )
        };
        let args = [0, 1, 2].map(|index| b.ld_global_u32(inputs, offset(index), false));
        let operations = [
            (ScalarOp::Binary(BinaryOp::Add), 2),
            (ScalarOp::Binary(BinaryOp::Sub), 2),
            (ScalarOp::Binary(BinaryOp::Mul), 2),
            (ScalarOp::Binary(BinaryOp::Div), 2),
            (ScalarOp::Math(MathOp::Sqrt), 1),
            (ScalarOp::Math(MathOp::Fma), 3),
            (ScalarOp::Math(MathOp::Rsqrt), 1),
        ];
        let recipes = operations.map(|(op, n)| (scalar_recipe(op, &[DType::F32; 3][..n]), n));
        for (i, (recipe, n)) in recipes.iter().enumerate() {
            // Each primitive consumes only its inputs. Rsqrt also needs one
            // constant and a distinct rounded root before the division.
            let count = recipe.steps(|op| b.supports_rounded_f32(op)).count();
            assert!(count <= *n + 3, "primitive {i} expanded into {count} nodes");
            let word = b.emit_word_recipe(recipe, &args[..*n]).unwrap();
            b.st_global_u32(output, offset(i), word);
        }
        let product = b.emit_word_recipe(&recipes[2].0, &args[..2]).unwrap();
        let sum = b.emit_word_recipe(&recipes[0].0, &[product, args[2]]).unwrap();
        b.st_global_u32(output, offset(recipes.len()), sum);
        let compiled = b.compile_native().unwrap();
        let vectors = [
            [0x3f80_0001, 0x3f7f_fffe, 0xbf80_0000], // FMA differs from separate rounding
            [0x0000_0001, 0x3f80_0000, 0x8000_0000], // smallest subnormal
            [0x8000_0000, 0, 0x8000_0000],
            [0xff80_0001, 0x7f80_0000, 0x3f80_0000], // signaling NaN
            [0x7f80_0000, 0, 0xff80_0000],
            [0x4020_0000, 0x4040_0000, 0xbf80_0000],
        ];
        for chunk in vectors.chunks(lanes) {
            let mut input = vec![0; 3 * lanes];
            for (lane, vector) in chunk.iter().enumerate() {
                for (i, bits) in vector.iter().enumerate() {
                    input[i * lanes + lane] = *bits;
                }
            }
            let mut mem = CpuExecMemory::new();
            mem.set_u32s(0, &input);
            mem.set_u32s(1, &vec![0; lanes * (recipes.len() + 1)]);
            compiled
                .execute_memory(&mut mem, &CpuExecParams::default())
                .unwrap();
            for (lane, vector) in chunk.iter().enumerate() {
                let values = vector.map(ReferenceScalar::F32);
                for (i, (recipe, n)) in recipes.iter().enumerate() {
                    let expected = evaluate(recipe, &values[..*n]).unwrap();
                    assert_eq!(
                        mem.read_u32(1, i * lanes + lane).unwrap(),
                        expected.bits() as u32,
                        "operation {i}, inputs {vector:x?}"
                    );
                }
                let product = evaluate(&recipes[2].0, &values[..2]).unwrap();
                let sum = evaluate(&recipes[0].0, &[product, values[2]]).unwrap();
                assert_eq!(
                    mem.read_u32(1, recipes.len() * lanes + lane).unwrap(),
                    sum.bits() as u32,
                    "separately rounded product and sum, inputs {vector:x?}"
                );
            }
        }
    }

    #[test]
    fn reciprocal_root_substitution_requires_two_separate_roundings() {
        let recipe = PureMathOp::Rsqrt.reference_recipe(DType::F32);
        let selected = |supports: fn(RoundedF32) -> bool| {
            recipe
                .steps(supports)
                .filter_map(|(_, step)| match step {
                    RecipeStep::Rounded(op, _) => Some(op),
                    RecipeStep::Terminal(_) => None,
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(selected(|_| true), [RoundedF32::Sqrt, RoundedF32::Div]);
        assert_eq!(selected(|op| op == RoundedF32::Sqrt), [RoundedF32::Sqrt]);
        assert!(selected(|_| false).is_empty());
    }
}
