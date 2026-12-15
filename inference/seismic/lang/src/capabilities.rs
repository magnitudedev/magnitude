//! Interned capability and intrinsic signature registry (spec §7.1, §9.2).

use std::sync::OnceLock;

use crate::backend::BackendName;
use crate::ids::{CapabilityId, IntrinsicId, RepresentationId};
use crate::intrinsics::{RowOperand, RowResult, capability_rows};
use crate::registry::Table;
use crate::registry::internals::{Positions, identify, std_catalog};
use crate::types::DType;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityInfo {
    pub id: CapabilityId,
    pub backend: BackendName,
    /// Namespace name within the backend (`matrix`, `subgroup`).
    pub name: &'static str,
}

/// Exact typed signature of one intrinsic, as the kernel builder accepts it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntrinsicSignature {
    pub id: IntrinsicId,
    pub capability: CapabilityId,
    pub name: &'static str,
    pub arguments: Vec<IntrinsicArgument>,
    pub result: IntrinsicResultType,
    pub execution: IntrinsicExecution,
    pub effects: IntrinsicEffects,
    pub numerical: IntrinsicNumerics,
}

/// The logical iteration domain in which an intrinsic executes. Physical
/// workgroup/tile geometry remains a compiler decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntrinsicExecution {
    /// Executes inside a source-authored `parallel for` domain. Lane and
    /// subgroup identities have meaning only in that enclosing domain.
    WithinEnclosingParallel,
    /// Defines a whole-tensor collective. `result` selects the tensor result
    /// whose axes are the logical iteration domain.
    WholeTensor { result: u8 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntrinsicArgument {
    pub name: &'static str,
    pub category: OperandCategory,
}

/// Operand categories the kernel builder distinguishes (§7.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OperandCategory {
    Scalar(DType),
    /// A readable tensor place of a given representation and rank.
    Readable {
        representation: RepresentationId,
        rank: u32,
    },
    /// A writable tensor place.
    Writable {
        representation: RepresentationId,
        rank: u32,
    },
    /// A backend-opaque value produced by another intrinsic of the same
    /// capability.
    Opaque {
        capability: CapabilityId,
        name: &'static str,
    },
    /// A compile-time constant.
    Constant(DType),
}

impl OperandCategory {
    fn admits(&self, operand: &OperandElement) -> bool {
        match (self, operand) {
            (OperandCategory::Scalar(dtype), OperandElement::Scalar(actual)) => dtype == actual,
            (
                OperandCategory::Readable {
                    representation,
                    rank,
                },
                OperandElement::Tensor {
                    representation: actual,
                    rank: actual_rank,
                },
            ) => representation == actual && rank == actual_rank,
            (OperandCategory::Scalar(_), OperandElement::Tensor { .. })
            | (OperandCategory::Readable { .. }, OperandElement::Scalar(_)) => false,
            (
                OperandCategory::Writable { .. }
                | OperandCategory::Opaque { .. }
                | OperandCategory::Constant(_),
                _,
            ) => unreachable!("intrinsic rows declare only scalar and readable operands"),
        }
    }
}

/// One result axis projected from an actual tensor argument. The ordered
/// projections define result rank as well as geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntrinsicResultAxis {
    pub argument: u32,
    pub axis: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntrinsicResultType {
    Void,
    Scalar(DType),
    Owned {
        representation: RepresentationId,
        axes: &'static [IntrinsicResultAxis],
    },
    Opaque {
        capability: CapabilityId,
        name: &'static str,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct IntrinsicEffects {
    /// Indices of `Writable` arguments the intrinsic writes.
    pub writes: Vec<u32>,
    /// Which execution cohort must participate together. This owns tail
    /// legality; backends may not infer masked-lane semantics for a full
    /// subgroup/workgroup intrinsic.
    pub participation: IntrinsicParticipation,
    /// Strongest execution scope at which every result is guaranteed equal.
    /// This is a semantic property of the intrinsic, not an emitter guess.
    pub result_uniformity: IntrinsicUniformity,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum IntrinsicParticipation {
    #[default]
    Independent,
    FullSubgroup,
    FullWorkgroup,
    /// A full workgroup of exactly this many participants. A placement fact
    /// like `FullWorkgroup`; the size is consumed by physical construction.
    FixedWorkgroup(u32),
}

/// Language meaning of one intrinsic row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntrinsicDenotation {
    /// Lane index within the cohort of the enclosing parallel loop.
    ParticipantIndex,
    /// Value of the named cohort member.
    Exchange,
    /// Fold over the cohort; association unspecified for `Sum`, exact for
    /// `Max`/`Min`.
    CohortFold { op: crate::intrinsics::ReduceOp },
    /// `out[i, j] = (acc[i, j] +) sum_k a[i, k] * b[k, j]`, association
    /// unspecified.
    MatrixProduct { accumulate: bool },
}

/// The element category of one actual intrinsic operand, as overload
/// resolution compares it against a row's `OperandCategory`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OperandElement {
    Scalar(DType),
    Tensor {
        representation: RepresentationId,
        rank: u32,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IntrinsicUniformity {
    Workgroup,
    Subgroup,
    #[default]
    Varying,
}

/// Exact numerical contract of one intrinsic (§9.2). `Unknown` intrinsics
/// are selectable only under an unconstrained policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntrinsicNumerics {
    Exact,
    /// Association topology of a reduction or matrix accumulation.
    Reassociated {
        accumulator: DType,
    },
    Approximate {
        ulps: u32,
    },
    Unknown,
}

struct CapabilityTables {
    capabilities: Vec<CapabilityInfo>,
    /// `[start, end)` into `capabilities` per backend, in `BackendName::ALL` order.
    capability_ranges: Vec<(usize, usize)>,
    intrinsics: Vec<IntrinsicSignature>,
    denotations: Vec<IntrinsicDenotation>,
    /// `[start, end)` into `intrinsics` per capability.
    intrinsic_ranges: Vec<(usize, usize)>,
    /// Every row of one capability sharing one name, in declaration order.
    overloads: Vec<(CapabilityId, &'static str, Vec<IntrinsicId>)>,
    capability_positions: Positions,
    intrinsic_positions: Positions,
}

fn build() -> CapabilityTables {
    let representations = &std_catalog().representations;
    let dense_id = |dtype: DType| representations[usize::from(dtype.ordinal())].id;

    let rows = capability_rows();
    let mut capabilities: Vec<CapabilityInfo> = Vec::new();
    let mut capability_ranges = Vec::new();
    let mut intrinsics = Vec::new();
    let mut denotations = Vec::new();
    let mut intrinsic_ranges = Vec::new();
    let mut overloads: Vec<(CapabilityId, &'static str, Vec<IntrinsicId>)> = Vec::new();
    for backend in BackendName::ALL {
        let start = capabilities.len();
        for row in rows.iter().filter(|row| row.backend == backend) {
            let capability = match capabilities
                .iter()
                .position(|c| c.backend == backend && c.name == row.capability)
            {
                Some(index) => capabilities[index].id,
                None => {
                    let id = identify(
                        Table::Capability,
                        &format!("{}/{}", backend.as_str(), row.capability),
                        capabilities.len(),
                        CapabilityId::new,
                    );
                    capabilities.push(CapabilityInfo {
                        id,
                        backend,
                        name: row.capability,
                    });
                    intrinsic_ranges.push((intrinsics.len(), intrinsics.len()));
                    id
                }
            };
            // An overload is named by its place among the earlier rows
            // of its capability and name.
            let overload = overloads
                .iter()
                .find(|(owner, name, _)| *owner == capability && *name == row.name)
                .map_or(0, |(_, _, rows)| rows.len());
            let id = identify(
                Table::Intrinsic,
                &format!(
                    "{}/{}/{}#{overload}",
                    backend.as_str(),
                    row.capability,
                    row.name
                ),
                intrinsics.len(),
                IntrinsicId::new,
            );
            let result = match row.result {
                RowResult::Scalar(dtype) => IntrinsicResultType::Scalar(dtype),
                RowResult::Owned(dtype, axes) => IntrinsicResultType::Owned {
                    representation: dense_id(dtype),
                    axes,
                },
            };
            if let IntrinsicResultType::Owned { axes, .. } = &result {
                for projection in *axes {
                    let (_, operand) = row
                        .arguments
                        .get(projection.argument as usize)
                        .expect("result axis selects an actual intrinsic argument");
                    let rank = match operand {
                        RowOperand::Readable(_, rank)
                        | RowOperand::ReadableRepresentation(_, rank) => *rank,
                        RowOperand::Scalar(_) => {
                            panic!("result axis cannot select a scalar argument")
                        }
                    };
                    assert!(
                        projection.axis < rank,
                        "result axis lies within its argument rank"
                    );
                }
            }
            if let IntrinsicExecution::WholeTensor {
                result: result_index,
            } = row.execution
            {
                assert_eq!(result_index, 0, "intrinsic has exactly one result");
                assert!(matches!(result, IntrinsicResultType::Owned { .. }));
            }
            intrinsics.push(IntrinsicSignature {
                id,
                capability,
                name: row.name,
                arguments: row
                    .arguments
                    .iter()
                    .map(|(name, operand)| IntrinsicArgument {
                        name,
                        category: match *operand {
                            RowOperand::Scalar(dtype) => OperandCategory::Scalar(dtype),
                            RowOperand::Readable(dtype, rank) => OperandCategory::Readable {
                                representation: dense_id(dtype),
                                rank,
                            },
                            RowOperand::ReadableRepresentation(name, rank) => {
                                let representation = representations
                                    .iter()
                                    .find(|representation| representation.name == name)
                                    .unwrap_or_else(|| {
                                        panic!("intrinsic row names unknown representation `{name}`")
                                    })
                                    .id;
                                OperandCategory::Readable {
                                    representation,
                                    rank,
                                }
                            }
                        },
                    })
                    .collect(),
                result,
                execution: row.execution,
                effects: IntrinsicEffects {
                    writes: Vec::new(),
                    participation: row.participation,
                    result_uniformity: row.result_uniformity,
                },
                numerical: row.numerics.clone(),
            });
            denotations.push(row.denotation);
            intrinsic_ranges[capability.position()].1 = intrinsics.len();
            match overloads
                .iter_mut()
                .find(|(owner, name, _)| *owner == capability && *name == row.name)
            {
                Some((_, _, rows)) => {
                    let categories = |row: IntrinsicId| {
                        intrinsics[row.position()]
                            .arguments
                            .iter()
                            .map(|argument| &argument.category)
                            .collect::<Vec<_>>()
                    };
                    assert!(
                        rows.iter()
                            .all(|other| categories(*other) != categories(id)),
                        "two rows of one intrinsic overload declare the same operands"
                    );
                    rows.push(id);
                }
                None => overloads.push((capability, row.name, vec![id])),
            }
        }
        capability_ranges.push((start, capabilities.len()));
    }
    let capability_positions = Positions::of(
        Table::Capability,
        capabilities
            .iter()
            .map(|info| (info.id.key(), info.id.position())),
    );
    let intrinsic_positions = Positions::of(
        Table::Intrinsic,
        intrinsics
            .iter()
            .map(|signature| (signature.id.key(), signature.id.position())),
    );
    CapabilityTables {
        capabilities,
        capability_ranges,
        intrinsics,
        denotations,
        intrinsic_ranges,
        overloads,
        capability_positions,
        intrinsic_positions,
    }
}

fn tables() -> &'static CapabilityTables {
    static TABLES: OnceLock<CapabilityTables> = OnceLock::new();
    TABLES.get_or_init(build)
}

pub fn capability(backend: BackendName, name: &str) -> Option<CapabilityId> {
    capabilities(backend)
        .iter()
        .find(|c| c.name == name)
        .map(|c| c.id)
}

pub fn capability_info(id: CapabilityId) -> &'static CapabilityInfo {
    tables().capabilities.get(id.position()).unwrap_or_else(|| {
        panic!("StaticRegistry produced a CapabilityId outside its capability table (§13.3.1)")
    })
}

pub fn capabilities(backend: BackendName) -> &'static [CapabilityInfo] {
    let t = tables();
    let (start, end) = t.capability_ranges[backend as usize];
    &t.capabilities[start..end]
}

/// Every row of `capability` named `name`, in declaration order. Empty when
/// the capability has no intrinsic of that name.
pub fn intrinsic_overloads(capability: CapabilityId, name: &str) -> &'static [IntrinsicId] {
    tables()
        .overloads
        .iter()
        .find(|(owner, member, _)| *owner == capability && *member == name)
        .map_or(&[], |(_, _, rows)| rows.as_slice())
}

/// The row of `overload` whose declared arguments are exactly `operands`.
/// Rows of one overload have pairwise distinct argument lists (the table is
/// built that way), so at most one row matches.
pub fn resolve_intrinsic(
    overload: &[IntrinsicId],
    operands: &[OperandElement],
) -> Option<IntrinsicId> {
    overload.iter().copied().find(|id| {
        let arguments = &intrinsic_signature(*id).arguments;
        arguments.len() == operands.len()
            && arguments
                .iter()
                .zip(operands)
                .all(|(argument, operand)| argument.category.admits(operand))
    })
}

/// The language meaning of one intrinsic row.
pub fn intrinsic_denotation(id: IntrinsicId) -> IntrinsicDenotation {
    *tables().denotations.get(id.position()).unwrap_or_else(|| {
        panic!("StaticRegistry produced an IntrinsicId outside its denotation table (§13.3.1)")
    })
}

pub fn intrinsic_signature(id: IntrinsicId) -> &'static IntrinsicSignature {
    tables().intrinsics.get(id.position()).unwrap_or_else(|| {
        panic!("StaticRegistry produced an IntrinsicId outside its intrinsic table (§13.3.1)")
    })
}

pub fn intrinsics(capability: CapabilityId) -> &'static [IntrinsicSignature] {
    let t = tables();
    let (start, end) = *t
        .intrinsic_ranges
        .get(capability.position())
        .unwrap_or_else(|| {
            panic!("StaticRegistry produced a CapabilityId outside its intrinsic ranges (§13.3.1)")
        });
    &t.intrinsics[start..end]
}

pub(crate) fn capability_position(key: u32) -> Option<u32> {
    tables().capability_positions.get(key)
}

pub(crate) fn intrinsic_position(key: u32) -> Option<u32> {
    tables().intrinsic_positions.get(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::dense;

    #[test]
    fn overloads_resolve_each_row_by_its_operands() {
        for backend in BackendName::ALL {
            for info in capabilities(backend) {
                for signature in intrinsics(info.id) {
                    let overload = intrinsic_overloads(info.id, signature.name);
                    assert!(overload.contains(&signature.id));
                    assert!(
                        overload
                            .windows(2)
                            .all(|pair| pair[0].position() < pair[1].position())
                    );
                    let operands = signature
                        .arguments
                        .iter()
                        .map(|argument| match argument.category {
                            OperandCategory::Scalar(dtype) => OperandElement::Scalar(dtype),
                            OperandCategory::Readable {
                                representation,
                                rank,
                            } => OperandElement::Tensor {
                                representation,
                                rank,
                            },
                            _ => panic!("row declares a non-readable operand"),
                        })
                        .collect::<Vec<_>>();
                    assert_eq!(resolve_intrinsic(overload, &operands), Some(signature.id));
                }
                assert!(intrinsic_overloads(info.id, "no_such_intrinsic").is_empty());
            }
        }
        let matrix = capability(BackendName::Metal, "matrix").unwrap();
        let matmul = intrinsic_overloads(matrix, "matmul");
        assert!(matmul.len() > 1);
        let f16 = OperandElement::Tensor {
            representation: dense(DType::F16),
            rank: 2,
        };
        let resolved = resolve_intrinsic(matmul, &[f16, f16]).unwrap();
        assert_eq!(
            intrinsic_denotation(resolved),
            IntrinsicDenotation::MatrixProduct { accumulate: false }
        );
        assert_eq!(resolve_intrinsic(matmul, &[f16]), None);
        assert_eq!(
            resolve_intrinsic(matmul, &[OperandElement::Scalar(DType::F16), f16]),
            None
        );
    }

    #[test]
    fn denotations_and_participation_follow_the_rows() {
        let subgroup = capability(BackendName::Metal, "subgroup").unwrap();
        let sum = intrinsic_overloads(subgroup, "simd_sum")[0];
        assert_eq!(
            intrinsic_denotation(sum),
            IntrinsicDenotation::CohortFold {
                op: crate::intrinsics::ReduceOp::Sum
            }
        );
        let lane = intrinsic_overloads(subgroup, "lane_index")[0];
        assert_eq!(
            intrinsic_denotation(lane),
            IntrinsicDenotation::ParticipantIndex
        );
        let cuda_matrix = capability(BackendName::Cuda, "matrix").unwrap();
        for name in ["nvfp4_matmul", "nvfp4_matmul_add"] {
            for id in intrinsic_overloads(cuda_matrix, name) {
                assert_eq!(
                    intrinsic_signature(*id).effects.participation,
                    IntrinsicParticipation::FixedWorkgroup(128)
                );
            }
        }
    }
}
