//! Operations shared by the checker, scalar recipes and code generators.
//! The registry interns target capability signatures into typed identities.

use crate::syntax::ast::UnaryOp;
use crate::types::DType;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Operation vocabularies
// ---------------------------------------------------------------------------

/// Mathematical operations admitted by the source `max`, `min`, `fma`, … calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MathOp {
    Fma,
    /// Nearest integral value, ties to even, in the operand dtype.
    Rint,
    Exp,
    Exp2,
    Rsqrt,
    Sqrt,
    Log,
    Sin,
    Cos,
    Abs,
    Max,
    Min,
}

impl MathOp {
    pub const ALL: [MathOp; 12] = [
        MathOp::Fma,
        MathOp::Rint,
        MathOp::Exp,
        MathOp::Exp2,
        MathOp::Rsqrt,
        MathOp::Sqrt,
        MathOp::Log,
        MathOp::Sin,
        MathOp::Cos,
        MathOp::Abs,
        MathOp::Max,
        MathOp::Min,
    ];

    pub fn name(self) -> &'static str {
        match self {
            MathOp::Fma => "fma",
            MathOp::Rint => "rint",
            MathOp::Exp => "exp",
            MathOp::Exp2 => "exp2",
            MathOp::Rsqrt => "rsqrt",
            MathOp::Sqrt => "sqrt",
            MathOp::Log => "log",
            MathOp::Sin => "sin",
            MathOp::Cos => "cos",
            MathOp::Abs => "abs",
            MathOp::Max => "max",
            MathOp::Min => "min",
        }
    }

    pub fn parse(name: &str) -> Option<MathOp> {
        MathOp::ALL.into_iter().find(|op| op.name() == name)
    }

    pub fn arity(self) -> usize {
        match self {
            MathOp::Fma => 3,
            MathOp::Max | MathOp::Min => 2,
            _ => 1,
        }
    }

    /// `true` when the operation is defined on numeric (not only float)
    /// operands.
    pub fn numeric_operands(self) -> bool {
        matches!(self, MathOp::Max | MathOp::Min | MathOp::Abs)
    }
}

/// The four reductions. `argmax` returns `i32` and chooses the smaller
/// coordinate on ties; it never accepts reassociation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReduceOp {
    Sum,
    Max,
    Min,
    Argmax,
}

impl ReduceOp {
    pub const ALL: [ReduceOp; 4] = [
        ReduceOp::Sum,
        ReduceOp::Max,
        ReduceOp::Min,
        ReduceOp::Argmax,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ReduceOp::Sum => "sum",
            ReduceOp::Max => "max",
            ReduceOp::Min => "min",
            ReduceOp::Argmax => "argmax",
        }
    }

    pub fn parse(name: &str) -> Option<ReduceOp> {
        ReduceOp::ALL.into_iter().find(|op| op.name() == name)
    }
}

/// The operands a unary operator is defined on (L28). Each domain admits
/// its scalar dtypes both as scalars and as the element of a dense tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OperandDomain {
    /// `not`: `bool`.
    Bool,
    /// `~`: the integer words `i32` and `u32`.
    IntegerWord,
    /// `-`: every numeric dtype, and the exact quantities `Integer` and
    /// `index`.
    NumericOrQuantity,
}

impl OperandDomain {
    pub fn admits_dtype(self, dtype: DType) -> bool {
        match self {
            OperandDomain::Bool => dtype == DType::Bool,
            OperandDomain::IntegerWord => dtype.is_int(),
            OperandDomain::NumericOrQuantity => dtype.is_numeric(),
        }
    }

    pub fn admits_quantity(self) -> bool {
        matches!(self, OperandDomain::NumericOrQuantity)
    }
}

/// The operand domain of a unary operator: the only owner of which operands
/// `not`, `~` and `-` accept.
pub fn unary_operand_domain(op: UnaryOp) -> OperandDomain {
    match op {
        UnaryOp::Not => OperandDomain::Bool,
        UnaryOp::BitNot => OperandDomain::IntegerWord,
        UnaryOp::Neg => OperandDomain::NumericOrQuantity,
    }
}

/// The combining or memory-ordering operation of an `atomic` access. `add` is
/// the registry load/add/round/store; `max` and `min` are exact and
/// order-independent (NaN operands are ignored, as in the reference
/// reductions). `LoadAcquireU64` and `StoreReleaseU64` perform aligned 64-bit
/// acquire loads and release stores over an even-aligned pair of adjacent `i32`
/// words (low word first, little-endian). `AwaitSlot` awaits a host-device
/// exchange slot (`SLOT_REQUEST` at `+0`, `SLOT_ANSWER` at `+2`, with optional
/// `SLOT_PULSE`/`SLOT_EXPIRED` watchdog at `+4`/`+6`) for step `q` on an
/// `&await` / `&await mut` `i32` tensor, returning `bool` (`req == q && ans == q`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AtomicOp {
    Add,
    Max,
    Min,
    LoadAcquireU64,
    StoreReleaseU64,
    AwaitSlot,
}

impl AtomicOp {
    pub const ALL: [AtomicOp; 3] = [AtomicOp::Add, AtomicOp::Max, AtomicOp::Min];

    pub fn name(self) -> &'static str {
        match self {
            AtomicOp::Add => "add",
            AtomicOp::Max => "max",
            AtomicOp::Min => "min",
            AtomicOp::LoadAcquireU64 => "load_acquire_u64",
            AtomicOp::StoreReleaseU64 => "store_release_u64",
            AtomicOp::AwaitSlot => "await_slot",
        }
    }

    pub fn parse(name: &str) -> Option<AtomicOp> {
        AtomicOp::ALL.into_iter().find(|op| op.name() == name)
    }

    /// Whether this operation is a commuting read-modify-write update
    /// (`add`/`max`/`min`) that may execute concurrently across `parallel for`
    /// iterations without visit separation.
    pub fn is_commuting_rmw(self) -> bool {
        matches!(self, AtomicOp::Add | AtomicOp::Max | AtomicOp::Min)
    }
}

// ---------------------------------------------------------------------------
// Reduction schema
// ---------------------------------------------------------------------------

/// The accumulator and result dtype of a reduction (registry decision):
/// floating `sum` of f16/bf16/f32 accumulates and results in f32; integer
/// `sum` retains the input dtype and wraps; `max`/`min` retain the input
/// dtype; `argmax` results in i32.
fn accumulator_dtype(op: ReduceOp, input: DType) -> DType {
    match op {
        ReduceOp::Sum if input.is_float() => DType::F32,
        ReduceOp::Argmax => DType::I32,
        _ => input,
    }
}

/// The element the fold starts from (registry semantics).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceIdentity {
    /// `sum`: the additive identity of the accumulator dtype.
    Zero,
    /// `max`/`min`: no identity; the fold starts from the first (ascending)
    /// element, so the reduced axis must be nonempty.
    FirstElement,
    /// `argmax`: no identity, smaller-index ties, nonempty input required.
    FirstElementNonEmpty,
}

/// How ties are resolved. The registry admits exactly one rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TieRule {
    /// The smaller coordinate index wins.
    SmallerCoordinateIndex,
}

/// The algebraic combination law of a reduction operator over its
/// accumulator: what reorderings of the fold are meaning-preserving in exact
/// arithmetic. The numerical transfer of any reassociation under finite
/// precision is the compiler's numerical analysis, not the registry's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CombineLaw {
    /// Regrouping and reordering both preserve meaning.
    AssociativeCommutative,
    /// Only the ascending reference fold defines the result.
    OrderedOnly,
}

/// The complete reduction schema of one operator over one input dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReduceSchema {
    /// Dtype of the running combined value: the `accumulator_dtype` for
    /// `sum`/`max`/`min`; the input dtype (the running extremum) for
    /// `argmax`, whose running coordinate is an implicit `i32`.
    pub accumulator: DType,
    /// Dtype of the published result (`accumulator_dtype`).
    pub result: DType,
    pub identity: ReduceIdentity,
    pub ties: TieRule,
    pub combine: CombineLaw,
}

/// The reduction schema of `op` over inputs of dtype `input`. Exhaustive
/// over `ReduceOp`.
pub fn reduce_schema(op: ReduceOp, input: DType) -> ReduceSchema {
    let result = accumulator_dtype(op, input);
    match op {
        ReduceOp::Sum => ReduceSchema {
            accumulator: result,
            result,
            identity: ReduceIdentity::Zero,
            ties: TieRule::SmallerCoordinateIndex,
            combine: CombineLaw::AssociativeCommutative,
        },
        ReduceOp::Max | ReduceOp::Min => ReduceSchema {
            accumulator: result,
            result,
            identity: ReduceIdentity::FirstElement,
            ties: TieRule::SmallerCoordinateIndex,
            combine: CombineLaw::AssociativeCommutative,
        },
        ReduceOp::Argmax => ReduceSchema {
            accumulator: input,
            result,
            identity: ReduceIdentity::FirstElementNonEmpty,
            ties: TieRule::SmallerCoordinateIndex,
            combine: CombineLaw::OrderedOnly,
        },
    }
}

/// Whether a dtype admits `atomic`: f32, f16, bf16, i32, u32. Bool is
/// rejected because bool addition is undefined.
pub fn atomic_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::I32 | DType::U32
    )
}

// ---------------------------------------------------------------------------
// Capability intrinsic table (crate-private: interned by `registry`)
// ---------------------------------------------------------------------------

/// One row of the static capability table, before interning. Representations
/// are dense dtypes here; `registry` maps them to `RepresentationId`.
pub(crate) struct CapabilityRow {
    pub backend: crate::registry::BackendName,
    pub capability: &'static str,
    pub name: &'static str,
    pub arguments: Vec<(&'static str, RowOperand)>,
    pub result: RowResult,
    pub execution: crate::registry::IntrinsicExecution,
    pub participation: crate::registry::IntrinsicParticipation,
    pub result_uniformity: crate::registry::IntrinsicUniformity,
    pub denotation: crate::registry::IntrinsicDenotation,
    pub numerics: crate::registry::IntrinsicNumerics,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RowOperand {
    Scalar(DType),
    /// A readable dense tensor of the dtype and rank.
    Readable(DType, u32),
    /// A readable tensor in one named packed representation.
    ReadableRepresentation(&'static str, u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RowResult {
    Scalar(DType),
    Owned(DType, &'static [crate::registry::IntrinsicResultAxis]),
}

/// The complete author-visible capability table, in interning order: every
/// backend that exposes capabilities, its namespaces in name order, and each
/// namespace's signatures in declaration order.
pub(crate) fn capability_rows() -> Vec<CapabilityRow> {
    use crate::registry::{
        BackendName, IntrinsicDenotation, IntrinsicExecution, IntrinsicNumerics,
        IntrinsicParticipation, IntrinsicUniformity,
    };
    const MATRIX_AXES: &[crate::registry::IntrinsicResultAxis] = &[
        crate::registry::IntrinsicResultAxis {
            argument: 0,
            axis: 0,
        },
        crate::registry::IntrinsicResultAxis {
            argument: 1,
            axis: 1,
        },
    ];
    /// The fixed workgroup size of the CUDA NVFP4 block-scaled matrix rows.
    const NVFP4_WORKGROUP: u32 = 128;
    let mut out = Vec::new();
    for backend in [BackendName::Metal, BackendName::Cuda] {
        // `matrix` sorts before `subgroup`.
        let matrix_elements: &[DType] = match backend {
            BackendName::Metal => &[DType::F16, DType::F32],
            BackendName::Cuda => &[DType::F16, DType::BF16],
            BackendName::Cpu | BackendName::Vulkan => &[],
        };
        for &elem in matrix_elements {
            out.push(CapabilityRow {
                backend,
                capability: "matrix",
                name: "matmul",
                arguments: vec![
                    ("left", RowOperand::Readable(elem, 2)),
                    ("right", RowOperand::Readable(elem, 2)),
                ],
                result: RowResult::Owned(DType::F32, MATRIX_AXES),
                execution: IntrinsicExecution::WholeTensor { result: 0 },
                participation: IntrinsicParticipation::FullWorkgroup,
                result_uniformity: IntrinsicUniformity::Varying,
                denotation: IntrinsicDenotation::MatrixProduct { accumulate: false },
                numerics: IntrinsicNumerics::Reassociated {
                    accumulator: DType::F32,
                },
            });
            out.push(CapabilityRow {
                backend,
                capability: "matrix",
                name: "matmul_add",
                arguments: vec![
                    ("left", RowOperand::Readable(elem, 2)),
                    ("right", RowOperand::Readable(elem, 2)),
                    ("accumulator", RowOperand::Readable(DType::F32, 2)),
                ],
                result: RowResult::Owned(DType::F32, MATRIX_AXES),
                execution: IntrinsicExecution::WholeTensor { result: 0 },
                participation: IntrinsicParticipation::FullWorkgroup,
                result_uniformity: IntrinsicUniformity::Varying,
                denotation: IntrinsicDenotation::MatrixProduct { accumulate: true },
                numerics: IntrinsicNumerics::Reassociated {
                    accumulator: DType::F32,
                },
            });
        }
        // Ordinary packed matrix rows are generated from the representation
        // table itself. Both native matrix paths stage the registry decode
        // into dense tiles, so every resident f32-decoded integer-code format
        // has the same semantic operation; block-float NVFP4 remains its
        // explicitly scaled CUDA family below.
        for representation in crate::repr::all().iter().filter(|representation| {
            !matches!(representation.coding.codes(), crate::repr::CodeStorage::Float(_))
        }) {
            out.push(CapabilityRow {
                backend,
                capability: "matrix",
                name: "matmul",
                arguments: vec![
                    ("left", RowOperand::Readable(DType::F32, 2)),
                    (
                        "right",
                        RowOperand::ReadableRepresentation(representation.name, 2),
                    ),
                ],
                result: RowResult::Owned(DType::F32, MATRIX_AXES),
                execution: IntrinsicExecution::WholeTensor { result: 0 },
                participation: IntrinsicParticipation::FullWorkgroup,
                result_uniformity: IntrinsicUniformity::Varying,
                denotation: IntrinsicDenotation::MatrixProduct { accumulate: false },
                numerics: IntrinsicNumerics::Reassociated {
                    accumulator: DType::F32,
                },
            });
            out.push(CapabilityRow {
                backend,
                capability: "matrix",
                name: "matmul_add",
                arguments: vec![
                    ("left", RowOperand::Readable(DType::F32, 2)),
                    (
                        "right",
                        RowOperand::ReadableRepresentation(representation.name, 2),
                    ),
                    ("accumulator", RowOperand::Readable(DType::F32, 2)),
                ],
                result: RowResult::Owned(DType::F32, MATRIX_AXES),
                execution: IntrinsicExecution::WholeTensor { result: 0 },
                participation: IntrinsicParticipation::FullWorkgroup,
                result_uniformity: IntrinsicUniformity::Varying,
                denotation: IntrinsicDenotation::MatrixProduct { accumulate: true },
                numerics: IntrinsicNumerics::Reassociated {
                    accumulator: DType::F32,
                },
            });
        }
        if backend == BackendName::Cuda {
            out.push(CapabilityRow {
                backend,
                capability: "matrix",
                name: "nvfp4_matmul",
                arguments: vec![
                    (
                        "left",
                        RowOperand::ReadableRepresentation("nvfp4_e2m1_block16", 2),
                    ),
                    (
                        "right",
                        RowOperand::ReadableRepresentation("nvfp4_e2m1_block16", 2),
                    ),
                    ("left_global_scale", RowOperand::Scalar(DType::F32)),
                    ("right_global_scale", RowOperand::Scalar(DType::F32)),
                ],
                result: RowResult::Owned(DType::F32, MATRIX_AXES),
                execution: IntrinsicExecution::WholeTensor { result: 0 },
                participation: IntrinsicParticipation::FixedWorkgroup(NVFP4_WORKGROUP),
                result_uniformity: IntrinsicUniformity::Varying,
                denotation: IntrinsicDenotation::MatrixProduct { accumulate: false },
                numerics: IntrinsicNumerics::Reassociated {
                    accumulator: DType::F32,
                },
            });
            out.push(CapabilityRow {
                backend,
                capability: "matrix",
                name: "nvfp4_matmul_add",
                arguments: vec![
                    (
                        "left",
                        RowOperand::ReadableRepresentation("nvfp4_e2m1_block16", 2),
                    ),
                    (
                        "right",
                        RowOperand::ReadableRepresentation("nvfp4_e2m1_block16", 2),
                    ),
                    ("left_global_scale", RowOperand::Scalar(DType::F32)),
                    ("right_global_scale", RowOperand::Scalar(DType::F32)),
                    ("accumulator", RowOperand::Readable(DType::F32, 2)),
                ],
                result: RowResult::Owned(DType::F32, MATRIX_AXES),
                execution: IntrinsicExecution::WholeTensor { result: 0 },
                participation: IntrinsicParticipation::FixedWorkgroup(NVFP4_WORKGROUP),
                result_uniformity: IntrinsicUniformity::Varying,
                denotation: IntrinsicDenotation::MatrixProduct { accumulate: true },
                numerics: IntrinsicNumerics::Reassociated {
                    accumulator: DType::F32,
                },
            });
        }
        out.push(CapabilityRow {
            backend,
            capability: "subgroup",
            name: "lane_index",
            arguments: vec![],
            result: RowResult::Scalar(DType::I32),
            execution: IntrinsicExecution::WithinEnclosingParallel,
            participation: IntrinsicParticipation::Independent,
            result_uniformity: IntrinsicUniformity::Varying,
            denotation: IntrinsicDenotation::ParticipantIndex,
            numerics: IntrinsicNumerics::Exact,
        });
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            out.push(CapabilityRow {
                backend,
                capability: "subgroup",
                name: "shuffle",
                arguments: vec![
                    ("value", RowOperand::Scalar(dtype)),
                    ("participant", RowOperand::Scalar(DType::I32)),
                ],
                result: RowResult::Scalar(dtype),
                execution: IntrinsicExecution::WithinEnclosingParallel,
                participation: IntrinsicParticipation::FullSubgroup,
                result_uniformity: IntrinsicUniformity::Varying,
                denotation: IntrinsicDenotation::Exchange,
                numerics: IntrinsicNumerics::Exact,
            });
            for (name, op) in [
                ("simd_sum", ReduceOp::Sum),
                ("simd_max", ReduceOp::Max),
                ("simd_min", ReduceOp::Min),
            ] {
                out.push(CapabilityRow {
                    backend,
                    capability: "subgroup",
                    name,
                    arguments: vec![("value", RowOperand::Scalar(dtype))],
                    result: RowResult::Scalar(dtype),
                    execution: IntrinsicExecution::WithinEnclosingParallel,
                    participation: IntrinsicParticipation::FullSubgroup,
                    result_uniformity: IntrinsicUniformity::Subgroup,
                    denotation: IntrinsicDenotation::CohortFold { op },
                    numerics: match op {
                        ReduceOp::Sum => IntrinsicNumerics::Reassociated { accumulator: dtype },
                        _ => IntrinsicNumerics::Exact,
                    },
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floating_ordered_reduction_uses_f32_accumulator() {
        for input in [DType::F16, DType::BF16, DType::F32] {
            assert_eq!(accumulator_dtype(ReduceOp::Sum, input), DType::F32);
        }
        for input in [DType::I32, DType::U32, DType::Bool] {
            assert_eq!(accumulator_dtype(ReduceOp::Sum, input), input);
            assert_eq!(accumulator_dtype(ReduceOp::Max, input), input);
        }
        assert_eq!(accumulator_dtype(ReduceOp::Argmax, DType::F16), DType::I32);
    }

    #[test]
    fn reduce_schema_agrees_with_accumulator_dtype_and_laws() {
        for input in DType::ALL {
            for op in [ReduceOp::Sum, ReduceOp::Max, ReduceOp::Min] {
                let schema = reduce_schema(op, input);
                assert_eq!(schema.result, accumulator_dtype(op, input));
                assert_eq!(schema.accumulator, schema.result);
                assert_eq!(schema.combine, CombineLaw::AssociativeCommutative);
            }
            let argmax = reduce_schema(ReduceOp::Argmax, input);
            assert_eq!(argmax.result, DType::I32);
            assert_eq!(argmax.accumulator, input);
            assert_eq!(argmax.combine, CombineLaw::OrderedOnly);
        }
    }

    #[test]
    fn capability_rows_are_grouped_by_backend_and_namespace() {
        let rows = capability_rows();
        let keys: Vec<(crate::registry::BackendName, &str)> =
            rows.iter().map(|r| (r.backend, r.capability)).collect();
        let mut sorted = keys.clone();
        sorted.dedup();
        assert_eq!(
            keys.iter().collect::<std::collections::BTreeSet<_>>().len(),
            sorted.len()
        );
        assert!(atomic_dtype(DType::F32));
        assert!(!atomic_dtype(DType::Bool));
    }

    #[test]
    fn unary_operand_domains_are_the_recipe_domains() {
        let not = unary_operand_domain(UnaryOp::Not);
        let bit_not = unary_operand_domain(UnaryOp::BitNot);
        let neg = unary_operand_domain(UnaryOp::Neg);
        for dtype in DType::ALL {
            assert_eq!(not.admits_dtype(dtype), dtype == DType::Bool);
            assert_eq!(
                bit_not.admits_dtype(dtype),
                matches!(dtype, DType::I32 | DType::U32 | DType::U64)
            );
            assert_eq!(neg.admits_dtype(dtype), dtype != DType::Bool);
        }
        assert!(neg.admits_quantity());
        assert!(!not.admits_quantity());
        assert!(!bit_not.admits_quantity());
    }
}
