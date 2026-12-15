//! Metal matrix instruction selection, handles and NAX descriptor contracts.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NaxAddrSpace {
    Threadgroup,
    Device,
}

impl NaxAddrSpace {
    pub(super) const fn msl_str(self) -> &'static str {
        match self {
            Self::Threadgroup => "threadgroup",
            Self::Device => "device",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NaxTensorExtents {
    /// Compile-time static extents `metal::extents<int32_t, d0, d1>` (including padded SMEM tiles).
    Static { d0: u32, d1: u32 },
    /// Runtime dynamic extents `metal::dextents<int32_t, 2>` (for `DeviceTensorTile`).
    Dynamic,
}

#[derive(Clone, Debug)]
pub(super) struct NaxDescDecl {
    pub(super) id: u32,
    pub(super) spec: MatrixAtomSpec,
    pub(super) a_trans: bool,
    pub(super) b_trans: bool,
    pub(super) a_space: NaxAddrSpace,
    pub(super) b_space: NaxAddrSpace,
    pub(super) a_extents: NaxTensorExtents,
    pub(super) b_extents: NaxTensorExtents,
    pub(super) finalized: bool,
}

/// Opaque Metal MMA accumulator handle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MslMmaAcc {
    /// Metal 3.2 `simdgroup_matrix<float, 8, 8>`.
    Simdgroup8x8 { spec: MatrixAtomSpec, id: u32 },
    /// Metal 4.0 Apple10 NAX `mpp::tensor_ops::matmul2d` cooperative destination tensor.
    NaxMatmul2d { spec: MatrixAtomSpec, id: u32 },
}

impl MslMmaAcc {
    pub fn spec(&self) -> &MatrixAtomSpec {
        match self {
            Self::Simdgroup8x8 { spec, .. } | Self::NaxMatmul2d { spec, .. } => spec,
        }
    }
}

/// Opaque Metal MMA fragment handle (used to hoist `simdgroup_load` out of
/// the inner `mp × np` MMA loop on Metal `simdgroup_matrix<T, 8, 8>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MslMmaFrag {
    var_name: String,
    role: MmaFragRole,
    elem_dtype: MatrixElem,
    m: u32,
    n: u32,
    k: u32,
}

mod epilogue;
mod product;

fn msl_elem_bytes(elem: MatrixElem) -> Result<u32, String> {
    match elem {
        MatrixElem::S8 => Ok(1),
        MatrixElem::F16 | MatrixElem::BF16 => Ok(2),
        MatrixElem::F32 | MatrixElem::S32 => Ok(4),
        other => Err(format!("unsupported Metal MMA element type {other:?}")),
    }
}

pub(super) fn msl_elem_type(elem: MatrixElem) -> Result<&'static str, String> {
    match elem {
        MatrixElem::F16 => Ok("half"),
        MatrixElem::BF16 => Ok("bfloat"),
        MatrixElem::S8 => Ok("int8_t"),
        MatrixElem::F32 => Ok("float"),
        MatrixElem::S32 => Ok("int32_t"),
        other => Err(format!("unsupported Metal MMA element type {other:?}")),
    }
}

/// Resolved Metal MMA instruction family for a validated `(MslVersion, MatrixAtomSpec)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MetalMmaInstruction {
    Simdgroup8x8,
    NaxMatmul2d,
}

fn resolve_metal_mma_instruction(
    version: MslVersion,
    spec: &MatrixAtomSpec,
) -> Result<MetalMmaInstruction, String> {
    let threadgroup = matches!(spec.scope, MatrixAtomScope::Threadgroup { .. })
        && spec.layout == MatrixLayoutTransparency::OpaqueCooperative
        && spec.required_subgroup_size == Some(32)
        && version == MslVersion::Metal4_0;
    if (spec.scope != MatrixAtomScope::Subgroup && !threadgroup) || spec.saturating_accumulation {
        return Err(format!(
            "unsupported Metal matrix scope or saturation for {spec:?}"
        ));
    }
    if !matches!(spec.scale_support, MatrixScaleSupport::None) {
        return Err(format!(
            "block-scaled MMA ({spec:?}) is unsupported on Metal ({})",
            version.version_str()
        ));
    }
    match version {
        MslVersion::Metal3_1 | MslVersion::Metal3_2 => {
            match (spec.m, spec.n, spec.k, spec.a, spec.b, spec.acc) {
                (8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32 | MatrixElem::F16)
                | (
                    8,
                    8,
                    8,
                    MatrixElem::BF16,
                    MatrixElem::BF16,
                    MatrixElem::F32 | MatrixElem::BF16,
                )
                | (8, 8, 8, MatrixElem::F32, MatrixElem::F32, MatrixElem::F32) => {
                    Ok(MetalMmaInstruction::Simdgroup8x8)
                }
                _ => Err(format!(
                    "Metal {} simdgroup_matrix requires 8x8x8 F16/BF16/F32 -> F32 (or F16->F16 / BF16->BF16), got {spec:?}",
                    version.version_str()
                )),
            }
        }
        MslVersion::Metal4_0 => {
            if spec.layout == MatrixLayoutTransparency::ExplicitLaneMap {
                return resolve_metal_mma_instruction(MslVersion::Metal3_2, spec);
            }
            let valid_shape = spec.m >= 8
                && spec.n >= 8
                && spec.k >= 16
                && spec.m <= 128
                && spec.n <= 128
                && spec.k <= 128
                && spec.m % 8 == 0
                && spec.n % 8 == 0
                && (spec.m % 16 == 0 || spec.n % 16 == 0)
                && spec.k % 16 == 0;
            let valid_types = matches!(
                (spec.a, spec.b, spec.acc),
                (
                    MatrixElem::F16 | MatrixElem::BF16 | MatrixElem::F32,
                    MatrixElem::F16 | MatrixElem::BF16 | MatrixElem::F32,
                    MatrixElem::F32
                ) | (MatrixElem::F16, MatrixElem::F16, MatrixElem::F16)
                    | (MatrixElem::BF16, MatrixElem::BF16, MatrixElem::BF16)
                    | (MatrixElem::S8, MatrixElem::S8, MatrixElem::S32)
            );
            if valid_shape && valid_types {
                Ok(MetalMmaInstruction::NaxMatmul2d)
            } else {
                Err(format!(
                    "unsupported Metal 4.0 NAX matmul2d MatrixAtomSpec {spec:?}"
                ))
            }
        }
    }
}

pub fn validate_matrix_atom(version: MslVersion, spec: &MatrixAtomSpec) -> Result<(), String> {
    resolve_metal_mma_instruction(version, spec).map(|_| ())
}

impl MslEmitter<'_> {
    fn resolve_matrix_atom(
        &self,
        version: MslVersion,
        spec: &MatrixAtomSpec,
    ) -> Result<MetalMmaInstruction, String> {
        self.matrix_support.require(spec, 32)?;
        resolve_metal_mma_instruction(version, spec)
    }
}

impl MslState {
    /// The MPP execution scope owns both control-flow convergence and
    /// descriptor spelling. Multiple independent SIMD groups are never
    /// interchangeable with a whole threadgroup of the same width.
    pub(super) fn check_nax_geometry(&self, spec: &MatrixAtomSpec) -> Result<(), String> {
        let threads = self.meta.map(|meta| meta.block_threads);
        match spec.scope {
            MatrixAtomScope::Subgroup if threads.is_none_or(|t| t % 32 == 0) => Ok(()),
            MatrixAtomScope::Threadgroup { simdgroups }
                if threads == Some(32 * u32::from(simdgroups.get())) => Ok(()),
            scope => Err(format!("Metal NAX {scope:?} incompatible with block_threads={threads:?}")),
        }
    }

    fn check_nax_collective(&mut self, spec: &MatrixAtomSpec) -> Result<(), String> {
        self.check_nax_geometry(spec)?;
        if matches!(spec.scope, MatrixAtomScope::Threadgroup { .. })
            && self.verifier.scopes.current_uniformity() != crate::verify::Uniformity::Workgroup
        {
            return Err("Metal NAX threadgroup collective requires workgroup-uniform control".into());
        }
        self.verifier.check_subgroup_op("metal::matmul2d");
        Ok(())
    }
}
