//! Seismic v2 direct contraction scheduling (`ContractSpec` -> `ScheduledContractV2`).
//!
//! Zero AST reverse-engineering: consumes `seismic_loop_ir::v2::ContractSpec` directly
//! for paired sibling contraction sharing (via `seismic_operand::v2::can_share_input_transform`),
//! dtype-checked tile regime selection (MMA / NAX / CoopMat / CpuSimd / MRW / Split-K / SerialExact),
//! and absorbed epilogue fusion.

use seismic_lang::precision::{DeclaredProvenance, PrecisionContract};
use seismic_lang::registry::representation_info;
use seismic_lang::types::DType;
use seismic_lang::v2::ExactFloorSet;
use seismic_loop_ir::v2::{
    ContractAxis, ContractOperand, ContractSpec, InputTransform, InputTransformProfile,
};
use seismic_loop_ir::{SymExpr, TensorId, ValId, WorkDomainId};
use seismic_operand::v2::{
    can_share_input_transform as operand_can_share_input_transform,
    check_lossy_narrowing_legality, is_exact_floor_active, InputTransformKey,
    InputTransformProfileV2, NarrowingTarget,
};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec};

use crate::{EpilogueFusionPolicy, TargetContext};

/// Convert `seismic_loop_ir::v2::InputTransform` to `seismic_operand::v2::InputTransformKey`.
#[inline]
pub const fn to_operand_transform_key(t: &InputTransform) -> InputTransformKey {
    let profile = match t.profile {
        InputTransformProfile::PreQuantizeActI8Symmetric => {
            InputTransformProfileV2::PreQuantizeActI8Symmetric
        }
        InputTransformProfile::PreQuantizeActI8Affine => {
            InputTransformProfileV2::PreQuantizeActI8Affine
        }
        InputTransformProfile::PreQuantizeActFp4E2M1 => {
            InputTransformProfileV2::PreQuantizeActFp4E2M1
        }
        InputTransformProfile::PackDenseFragment => InputTransformProfileV2::PackDenseFragment,
    };
    InputTransformKey {
        profile,
        source_view: t.source_view.0,
        source_version: t.source_version,
        group_size: t.group_size,
    }
}

/// Typed wrapper delegating to `seismic_operand::v2::can_share_input_transform`.
#[inline]
pub const fn can_share_contract_input_transform(a: &InputTransform, b: &InputTransform) -> bool {
    let ka = to_operand_transform_key(a);
    let kb = to_operand_transform_key(b);
    operand_can_share_input_transform(&ka, &kb)
}

/// Hardware execution tile regime selected directly from `ContractSpec` + target capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileRegimeV2 {
    /// Hardware MMA (`sm_86`/`sm_120` PTX `mma.sync`, Apple7-9 `simdgroup_multiply_accumulate`).
    Mma {
        spec: MmaSpec,
        tile_m: u32,
        tile_n: u32,
        tile_k: u32,
    },
    /// Apple Metal 4.0 NAX direct tensor matmul (`mpp::tensor_ops::matmul2d`, Apple10+ / M5+ only).
    Nax {
        spec: MmaSpec,
        tile_m: u32,
        tile_n: u32,
        tile_k: u32,
    },
    /// Vulkan `SPV_KHR_cooperative_matrix`.
    CoopMat {
        spec: MmaSpec,
        tile_m: u32,
        tile_n: u32,
        tile_k: u32,
    },
    /// Native CPU SIMD / matrix-extension tile (`SME2`, `AVX-512 VNNI`, `NEON SDOT`).
    CpuSimd {
        tile_m: u32,
        tile_n: u32,
        tile_k: u32,
    },
    /// Multi-row warp kernel (small static `M` / bandwidth-bound).
    Mrw { rows_per_warp: u32, tile_k: u32 },
    /// Split-K parallel reduction across K slices (small `M` & `N`, large `K`).
    SplitK { split_k: u32, inner_tile_k: u32 },
    /// Strict source-ordered contraction (required under `Exact` or `exact` floor).
    SerialExact,
}

/// Absorbed epilogue descriptor carried directly from `ContractSpec::epilogue`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbsorbedEpilogueV2 {
    pub accum_val: ValId,
    pub output_tensor: Option<TensorId>,
    pub fusion_policy: EpilogueFusionPolicy,
}

/// Directly scheduled v2 contraction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledContractV2 {
    pub domain: WorkDomainId,
    pub regime: TileRegimeV2,
    pub accum_dtype: DType,
    pub outputs: Vec<(ValId, DType)>,
    pub lhs_tensor: TensorId,
    pub rhs_tensor: TensorId,
    pub lhs_transform: Option<InputTransform>,
    pub rhs_transform: Option<InputTransform>,
    pub lhs_narrowing_admitted: bool,
    pub rhs_narrowing_admitted: bool,
    pub epilogue: Option<AbsorbedEpilogueV2>,
    pub exact_required: bool,
}

/// A group of sibling contractions that legally share one hoisted `InputTransform`
/// (e.g., `gate_weight` & `up_weight` sharing a single `PreQuantizeActI8` buffer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairedContractionGroupV2 {
    pub shared_transform: Option<InputTransform>,
    /// Indices into the input `specs` slice belonging to this group.
    pub member_indices: Vec<usize>,
    pub scheduled: Vec<ScheduledContractV2>,
}

fn transform_narrowing_target(profile: InputTransformProfile) -> Option<NarrowingTarget> {
    match profile {
        InputTransformProfile::PreQuantizeActI8Symmetric
        | InputTransformProfile::PreQuantizeActI8Affine => Some(NarrowingTarget::I8),
        InputTransformProfile::PreQuantizeActFp4E2M1 => Some(NarrowingTarget::Fp4),
        InputTransformProfile::PackDenseFragment => None,
    }
}

fn operand_allows_transform(
    operand: &ContractOperand,
    spec: &ContractSpec,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    provenance: &DeclaredProvenance,
) -> bool {
    let Some(t) = operand.input_transform else {
        return false;
    };
    let Some(target) = transform_narrowing_target(t.profile) else {
        return true;
    };
    check_lossy_narrowing_legality(
        spec.accum_dtype,
        target,
        precision,
        exact_floors,
        spec.exact_floor || operand.exact_floor,
        Some(&spec.precision_target),
        provenance,
    )
    .is_ok()
}

fn static_axes_product(axes: &[ContractAxis]) -> Option<u32> {
    if axes.is_empty() {
        return None;
    }
    let mut prod: u64 = 1;
    for ax in axes {
        match ax.extent.simplify() {
            SymExpr::Const(v) if v > 0 => {
                prod = prod.saturating_mul(v as u64);
            }
            _ => return None,
        }
    }
    u32::try_from(prod).ok()
}

fn operand_mma_elem(operand: &ContractOperand, admitted_transform: Option<InputTransform>) -> MmaElem {
    if let Some(t) = admitted_transform {
        match t.profile {
            InputTransformProfile::PreQuantizeActI8Symmetric
            | InputTransformProfile::PreQuantizeActI8Affine => return MmaElem::S8,
            InputTransformProfile::PreQuantizeActFp4E2M1 => return MmaElem::NvFp4,
            InputTransformProfile::PackDenseFragment => {}
        }
    }
    let name = representation_info(operand.use_repr).name;
    if name.contains("bf16") {
        MmaElem::BF16
    } else if name.contains("f16") {
        MmaElem::F16
    } else if name.contains("fp4") || name.contains("e2m1") {
        MmaElem::NvFp4
    } else if name.contains("i8") || name.contains("s8") || name.contains("q8") || name.contains("q4") {
        MmaElem::S8
    } else {
        MmaElem::F16
    }
}

fn accum_mma_elem(dtype: DType) -> MmaElem {
    match dtype {
        DType::I32 | DType::U32 => MmaElem::S32,
        DType::F16 => MmaElem::F16,
        _ => MmaElem::F32,
    }
}

fn mma_supported_by_backend(mma: &MmaSpec, backend: BackendTarget) -> bool {
    match backend {
        BackendTarget::Cuda {
            has_nvfp4_mma,
            has_bf16,
            ..
        } => {
            if (mma.a == MmaElem::NvFp4 || mma.b == MmaElem::NvFp4) && !has_nvfp4_mma {
                return false;
            }
            if (mma.a == MmaElem::BF16 || mma.b == MmaElem::BF16) && !has_bf16 {
                return false;
            }
            true
        }
        BackendTarget::Vulkan {
            has_coop_mat,
            has_int8_coop_mat,
            has_bf16,
            ..
        } => {
            if !has_coop_mat {
                return false;
            }
            if (mma.a == MmaElem::S8 || mma.b == MmaElem::S8) && !has_int8_coop_mat {
                return false;
            }
            if (mma.a == MmaElem::BF16 || mma.b == MmaElem::BF16) && !has_bf16 {
                return false;
            }
            true
        }
        BackendTarget::Metal { .. } => {
            // Metal simdgroup/NAX matrix ops support F16/BF16/F32.
            !matches!(mma.a, MmaElem::NvFp4 | MmaElem::MxFp4 | MmaElem::S8)
                && !matches!(mma.b, MmaElem::NvFp4 | MmaElem::MxFp4 | MmaElem::S8)
        }
        BackendTarget::Cpu { .. } => false,
    }
}

/// Select the best dtype-compatible [`MmaSpec`] from `target.supported_mmas` for `spec`.
/// Never blindly picks `supported_mmas.first()` without checking `(a, b, acc)` compatibility
/// and `backend` capability flags.
fn select_compatible_mma(
    spec: &ContractSpec,
    lhs_transform: Option<InputTransform>,
    rhs_transform: Option<InputTransform>,
    backend: BackendTarget,
    target: &TargetContext,
) -> Option<MmaSpec> {
    let want_a = operand_mma_elem(&spec.lhs, lhs_transform);
    let want_b = operand_mma_elem(&spec.rhs, rhs_transform);
    let want_acc = accum_mma_elem(spec.accum_dtype);
    let operands_exact = spec.lhs.exact_floor || spec.rhs.exact_floor;

    // 1. Exact dtype match `(want_a, want_b, want_acc)`.
    if let Some(&mma) = target.supported_mmas.iter().find(|m| {
        m.a == want_a
            && m.b == want_b
            && m.acc == want_acc
            && mma_supported_by_backend(m, backend)
    }) {
        return Some(mma);
    }

    // 2. If operands allow widening/narrowing (not exact_floor), allow F16/BF16 F32-accum
    //    fallback for decoded quantized or float operands (never mixing S32/F32 accumulators).
    if !operands_exact && want_acc == MmaElem::F32 {
        if let Some(&mma) = target.supported_mmas.iter().find(|m| {
            m.acc == MmaElem::F32
                && matches!(m.a, MmaElem::F16 | MmaElem::BF16)
                && matches!(m.b, MmaElem::F16 | MmaElem::BF16)
                && mma_supported_by_backend(m, backend)
        }) {
            return Some(mma);
        }
    }

    None
}

/// Directly schedule a `ContractSpec` into [`ScheduledContractV2`].
pub fn schedule_contract_v2(
    spec: &ContractSpec,
    backend: BackendTarget,
    target: &TargetContext,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    provenance: &DeclaredProvenance,
) -> ScheduledContractV2 {
    let exact_floor_active =
        is_exact_floor_active(exact_floors, spec.exact_floor, Some(&spec.precision_target));
    let contract_exact = precision.is_exact()
        || precision
            .effective_bounds_for(&spec.precision_target, provenance)
            .iter()
            .any(|b| b.is_exact());
    let exact_required = exact_floor_active || contract_exact;

    let lhs_narrowing_admitted = !exact_required
        && operand_allows_transform(&spec.lhs, spec, precision, exact_floors, provenance);
    let rhs_narrowing_admitted = !exact_required
        && operand_allows_transform(&spec.rhs, spec, precision, exact_floors, provenance);

    let lhs_transform = if lhs_narrowing_admitted {
        spec.lhs.input_transform
    } else {
        None
    };
    let rhs_transform = if rhs_narrowing_admitted {
        spec.rhs.input_transform
    } else {
        None
    };

    let static_m = static_axes_product(&spec.m_axes);
    let static_n = static_axes_product(&spec.n_axes);
    let static_k = static_axes_product(&spec.k_axes);

    let regime = if exact_required {
        TileRegimeV2::SerialExact
    } else if let BackendTarget::Cpu {
        has_sme2,
        has_avx512_vnni,
        ..
    } = backend
    {
        let tile_m = if has_sme2 { 16 } else { 8 };
        let tile_n = if has_sme2 {
            16
        } else if has_avx512_vnni {
            16
        } else {
            8
        };
        TileRegimeV2::CpuSimd {
            tile_m,
            tile_n,
            tile_k: 32,
        }
    } else if matches!(static_m, Some(m) if m <= 8) {
        let n = static_n.unwrap_or(1024);
        let k = static_k.unwrap_or(1024);
        if n <= 64 && k >= 2048 {
            let split_k = (k / 512).clamp(2, 16);
            TileRegimeV2::SplitK {
                split_k,
                inner_tile_k: 64,
            }
        } else {
            let rows_per_warp = if n >= 512 { 4 } else { 2 };
            TileRegimeV2::Mrw {
                rows_per_warp,
                tile_k: 64,
            }
        }
    } else {
        let compatible_mma =
            select_compatible_mma(spec, lhs_transform, rhs_transform, backend, target);
        match (backend, compatible_mma) {
            // Metal NAX is Apple10+ (M5+) ONLY; Apple7-9 use simdgroup Mma.
            (BackendTarget::Metal { gpu_family, .. }, Some(mma)) if gpu_family >= 10 => {
                TileRegimeV2::Nax {
                    spec: mma,
                    tile_m: 32,
                    tile_n: 32,
                    tile_k: 32,
                }
            }
            (BackendTarget::Metal { .. }, Some(mma)) => TileRegimeV2::Mma {
                spec: mma,
                tile_m: (mma.m * 4).max(32),
                tile_n: (mma.n * 4).max(32),
                tile_k: (mma.k * 2).max(16),
            },
            (BackendTarget::Vulkan { .. }, Some(mma)) => TileRegimeV2::CoopMat {
                spec: mma,
                tile_m: mma.m,
                tile_n: mma.n,
                tile_k: mma.k,
            },
            (BackendTarget::Cuda { .. }, Some(mma)) => TileRegimeV2::Mma {
                spec: mma,
                tile_m: (mma.m * 4).max(32),
                tile_n: (mma.n * 8).max(64),
                tile_k: (mma.k * 2).max(32),
            },
            (_, None) => TileRegimeV2::Mrw {
                rows_per_warp: 4,
                tile_k: 64,
            },
            (BackendTarget::Cpu { .. }, _) => unreachable!(),
        }
    };

    let epilogue = spec.epilogue.as_ref().map(|ep| AbsorbedEpilogueV2 {
        accum_val: ep.accum_val,
        output_tensor: ep.output_tensor,
        fusion_policy: if ep.output_tensor.is_some() {
            EpilogueFusionPolicy::RegisterFusedConsumer
        } else {
            EpilogueFusionPolicy::DirectStoreMasked
        },
    });

    ScheduledContractV2 {
        domain: spec.domain,
        regime,
        accum_dtype: spec.accum_dtype,
        outputs: spec.outputs.clone(),
        lhs_tensor: spec.lhs.tensor,
        rhs_tensor: spec.rhs.tensor,
        lhs_transform,
        rhs_transform,
        lhs_narrowing_admitted,
        rhs_narrowing_admitted,
        epilogue,
        exact_required,
    }
}

/// Group sibling contractions (e.g. `gate` and `up` in SwiGLU MLP) that legally share
/// a hoisted `InputTransform` via `seismic_operand::v2::can_share_input_transform`.
pub fn pair_sibling_contractions_v2(
    specs: &[ContractSpec],
    backend: BackendTarget,
    target: &TargetContext,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    provenance: &DeclaredProvenance,
) -> Vec<PairedContractionGroupV2> {
    let mut groups: Vec<PairedContractionGroupV2> = Vec::new();
    for (idx, spec) in specs.iter().enumerate() {
        let sched = schedule_contract_v2(
            spec,
            backend,
            target,
            precision,
            exact_floors,
            provenance,
        );
        let candidate_transform = sched.lhs_transform.or(sched.rhs_transform);

        let mut merged = false;
        if let Some(t) = candidate_transform {
            for group in &mut groups {
                if let Some(existing) = group.shared_transform {
                    if can_share_contract_input_transform(&existing, &t) {
                        group.member_indices.push(idx);
                        group.scheduled.push(sched.clone());
                        merged = true;
                        break;
                    }
                }
            }
        }
        if !merged {
            groups.push(PairedContractionGroupV2 {
                shared_transform: candidate_transform,
                member_indices: vec![idx],
                scheduled: vec![sched],
            });
        }
    }
    groups
}
