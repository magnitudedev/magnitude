//! Seismic direct contraction scheduling (`ContractSpec` -> `ScheduledContract`).
//!
//! Zero AST reverse-engineering: consumes `seismic_loop_ir::compute::ContractSpec` directly
//! for paired sibling contraction sharing (via `seismic_operand::views::can_share_input_transform`),
//! dtype-checked tile regime selection (MMA / NAX / CoopMat / CpuSimd / MRW / SerialExact),
//! and absorbed epilogue fusion.

use seismic_lang::ids::RepresentationId;
use seismic_lang::precision::{DeclaredProvenance, PrecisionContract};
use seismic_lang::registry::{
    representation_conversion, representation_info, representations, CodeInterpretation,
    FloatCodeFormat, PackedPacketLayout, PlaneEncoding, RepresentationKind,
};
use seismic_lang::types::DType;
use seismic_lang::program::ExactFloorSet;
use seismic_loop_ir::compute::{
    ContractAxis, ContractOperand, ContractSpec, InputTransform, InputTransformProfile,
};
use seismic_loop_ir::{StmtId, SymExpr, TensorId, ValId, WorkDomainId};
use seismic_operand::views::{
    can_share_input_transform as operand_can_share_input_transform,
    check_lossy_narrowing_legality, InputTransformKey,
    NarrowingTarget,
};
use seismic_operand::format::{CodeSemantics, OperandFormat, ScaleLayout};
use seismic_operand::recipe::{
    ExecutableOperandRecipe, MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
    NarrowCode, OperandView, PackedDotSpec, PackedFloat, PackedIntDotSemantics, PackedIntElem,
};
use seismic_operand::{
    DeviceSpec, ResidentCodeOrder, ResidentRowGeometry, ResidentScaleOrder,
};

use crate::EpilogueFusionPolicy;

/// Convert `seismic_loop_ir::compute::InputTransform` to `seismic_operand::views::InputTransformKey`.
#[inline]
pub const fn to_operand_transform_key(t: &InputTransform) -> InputTransformKey {
    InputTransformKey {
        profile: t.profile,
        source_view: t.source_view.0,
        source_version: t.source_version,
        group_size: t.group_size,
    }
}

/// Typed wrapper delegating to `seismic_operand::views::can_share_input_transform`.
#[inline]
pub const fn can_share_contract_input_transform(a: &InputTransform, b: &InputTransform) -> bool {
    let ka = to_operand_transform_key(a);
    let kb = to_operand_transform_key(b);
    operand_can_share_input_transform(&ka, &kb)
}

/// Schedule-owned resident split-plane operand layout classification.
///
/// Single owner shared between `seismic-schedule` and `seismic-codegen`
/// (`contract.rs`, `contract_pipeline.rs`, `contract_quantized.rs`),
/// replacing ad-hoc `(ResidentCodeOrder, ResidentScaleOrder)` tuple
/// re-derivation in codegen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResidentOperandPath {
    /// Split-plane row-major sequential codes + contiguous row-major scales (`@rows16`).
    RowMajorSequential,
    /// Split-plane MMA-16 FP4 B-fragment codes + interleaved tile-factor scales (`@mma16`).
    Mma16Fp4 { packets_per_sb: u32 },
}

impl ResidentOperandPath {
    /// Classify a [`ResidentRowGeometry`] once in `seismic-schedule`.
    #[inline]
    pub const fn classify(geom: &ResidentRowGeometry) -> Option<Self> {
        match (geom.code_order, geom.scale_order) {
            (ResidentCodeOrder::RowMajorSequential, ResidentScaleOrder::RowMajorContiguous) => {
                Some(Self::RowMajorSequential)
            }
            (
                ResidentCodeOrder::Mma16Fp4BFragment,
                ResidentScaleOrder::Mma16TileFactors { packets_per_sb },
            ) => Some(Self::Mma16Fp4 { packets_per_sb }),
            _ => None,
        }
    }

    /// True iff this layout is resident MMA-16 FP4 (`@mma16`).
    #[inline]
    pub const fn is_mma16_fp4(self) -> bool {
        matches!(self, Self::Mma16Fp4 { .. })
    }
}

/// Schedule-owned quantized / resident contraction kernel dispatch path.
///
/// Selected once in `seismic-schedule` and matched exhaustively in
/// `seismic-codegen`'s contraction lowerers (`contract.rs`,
/// `contract_pipeline.rs`, `contract_quantized.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantizedContractKernelPath {
    /// Register-only Split-K GEMV fast path for `NativeUnpack { E2M1 -> F16x2 }`
    /// with resident `@rows16` split-plane weights (`K % 64 == 0`).
    E2M1ResidentRows16,
    /// Register-only Split-K GEMV fast path for `NativeUnpack { E2M1 -> F16x2 }`
    /// with resident `@mma16` split-plane weights (`K % 64 == 0`).
    E2M1ResidentMma16 { packets_per_sb: u32 },
    /// Register-only Split-K GEMV fast path for `NativeUnpack { E2M1 -> F16x2 }`
    /// with interleaved FP4 blocks (`K % 32 == 0`).
    E2M1Interleaved,
    /// General quantized contraction lowering (`lower_contract_quantized`).
    GeneralQuantized,
}

/// Legal context evaluated by `seismic-schedule` to select [`QuantizedContractKernelPath`].
#[derive(Clone, Copy, Debug)]
pub struct QuantizedContractDispatchInputs<'a> {
    pub primary_recipe: &'a ExecutableOperandRecipe,
    pub activation_dtype: DType,
    pub const_k: Option<u32>,
    pub weight_physical_k: Option<u32>,
    pub activation_physical_k_ok: bool,
    pub resident_geom: Option<&'a ResidentRowGeometry>,
    pub offsets_fast_ok: bool,
    pub is_lane_per_row: bool,
    pub nonstandard_k_domain: bool,
    pub mrw_present: bool,
    pub has_fused_mrw_consumer: bool,
}

impl QuantizedContractKernelPath {
    /// Authoritative schedule-owned selector for quantized / resident
    /// `NativeUnpack` contraction lowering.
    pub fn select(inputs: QuantizedContractDispatchInputs<'_>) -> Self {
        let is_e2m1_f16x2 = matches!(
            inputs.primary_recipe.view(),
            OperandView::NativeUnpack {
                from: NarrowCode::E2M1,
                to: PackedFloat::F16x2,
            }
        );
        if !is_e2m1_f16x2 {
            return Self::GeneralQuantized;
        }
        let group_elems_16 = inputs
            .primary_recipe
            .format()
            .planes()
            .is_some_and(|p| p.group_elems == 16);
        if !inputs.offsets_fast_ok
            || inputs.is_lane_per_row
            || inputs.nonstandard_k_domain
            || inputs.activation_dtype != DType::F16
            || !group_elems_16
            || !inputs.activation_physical_k_ok
        {
            return Self::GeneralQuantized;
        }
        let required_k_align = if inputs.resident_geom.is_some() { 64 } else { 32 };
        let k_ok = inputs.const_k.is_some_and(|k| {
            k > 0
                && k % required_k_align == 0
                && inputs
                    .weight_physical_k
                    .is_some_and(|pk| pk >= k && pk % required_k_align == 0)
        });
        if !k_ok {
            return Self::GeneralQuantized;
        }
        match inputs.resident_geom {
            Some(geom) => match ResidentOperandPath::classify(geom) {
                Some(ResidentOperandPath::RowMajorSequential) => Self::E2M1ResidentRows16,
                Some(ResidentOperandPath::Mma16Fp4 { packets_per_sb }) => {
                    if inputs.has_fused_mrw_consumer {
                        Self::GeneralQuantized
                    } else {
                        Self::E2M1ResidentMma16 { packets_per_sb }
                    }
                }
                None => Self::GeneralQuantized,
            },
            None => {
                if inputs.mrw_present {
                    Self::GeneralQuantized
                } else {
                    Self::E2M1Interleaved
                }
            }
        }
    }
}

/// Hardware execution tile regime selected directly from `ContractSpec` + target capabilities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TileRegime {
    /// Hardware MMA (`sm_86`/`sm_120` PTX `mma.sync`, Apple7-9 `simdgroup_multiply_accumulate`).
    Mma {
        spec: MatrixAtomSpec,
        tile_m: u32,
        tile_n: u32,
        tile_k: u32,
    },
    /// Apple Metal 4.0 NAX direct tensor matmul (`mpp::tensor_ops::matmul2d`, Apple10+ / M5+ only).
    Nax {
        spec: MatrixAtomSpec,
        tile_m: u32,
        tile_n: u32,
        tile_k: u32,
    },
    /// Vulkan `SPV_KHR_cooperative_matrix`.
    CoopMat {
        spec: MatrixAtomSpec,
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
    /// Strict source-ordered contraction (required under `Exact` or `exact` floor).
    SerialExact,
}

/// Absorbed epilogue descriptor carried directly from `ContractSpec::epilogue`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbsorbedEpilogue {
    pub accum_val: ValId,
    pub output_tensor: Option<TensorId>,
    pub fusion_policy: EpilogueFusionPolicy,
}

/// Directly scheduled contraction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledContract {
    pub domain: WorkDomainId,
    pub regime: TileRegime,
    pub accum_dtype: DType,
    pub outputs: Vec<(ValId, DType)>,
    pub lhs_tensor: TensorId,
    pub rhs_tensor: TensorId,
    pub lhs_transform: Option<InputTransform>,
    pub rhs_transform: Option<InputTransform>,
    pub lhs_narrowing_admitted: bool,
    pub rhs_narrowing_admitted: bool,
    pub epilogue: Option<AbsorbedEpilogue>,
    pub exact_required: bool,
}

/// A group of sibling contractions that legally share one hoisted `InputTransform`
/// (e.g., `gate_weight` & `up_weight` sharing a single `PreQuantizeActI8` buffer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairedContractionGroup {
    pub shared_transform: Option<InputTransform>,
    /// Indices into the input slice (or `PlanGraph::ops`) belonging to this group.
    pub member_indices: Vec<usize>,
    /// Stable `StmtId`s of the member contractions in exact program order
    /// (populated by `PlanGraph`; empty for standalone slice-based pairing).
    pub stmt_ids: Vec<StmtId>,
    /// Enclosing `RegionId` shared by all members of this group (`None` for standalone helper).
    pub region_id: Option<usize>,
    pub scheduled: Vec<ScheduledContract>,
}

impl PairedContractionGroup {
    /// True iff this group pairs at least two sibling contractions sharing one hoisted transform.
    pub fn is_paired(&self) -> bool {
        self.scheduled.len() >= 2 && self.shared_transform.is_some()
    }
}

pub(super) fn contract_requires_exact(
    spec: &ContractSpec,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    provenance: &DeclaredProvenance,
) -> bool {
    exact_floors.requires_exact(
        precision,
        spec.exact_floor || spec.lhs.exact_floor || spec.rhs.exact_floor,
        spec.precision_target.as_ref(),
        provenance,
    )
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
        spec.precision_target.as_ref(),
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

fn resolve_packed_format(
    repr: RepresentationId,
) -> (Option<OperandFormat>, Option<&'static PackedPacketLayout>) {
    let info = representation_info(repr);
    let fmt = OperandFormat::from_registry_name(info.name).ok();
    if fmt.as_ref().is_some_and(|f| f.planes().is_some()) {
        let packet = match &info.kind {
            RepresentationKind::Packed(p) => Some(p),
            RepresentationKind::PackedRows(r) => Some(&r.packet),
            _ => None,
        };
        return (fmt, packet);
    }
    match &info.kind {
        RepresentationKind::Packed(p) => (fmt, Some(p)),
        RepresentationKind::PackedRows(r) => (fmt, Some(&r.packet)),
        RepresentationKind::External(_) => {
            if let Some(dst) = representations()
                .iter()
                .find(|dst| representation_conversion(repr, dst.id).is_some())
            {
                let dst_fmt = OperandFormat::from_registry_name(dst.name).ok();
                let dst_packet = match &dst.kind {
                    RepresentationKind::Packed(p) => Some(p),
                    RepresentationKind::PackedRows(r) => Some(&r.packet),
                    _ => None,
                };
                return (dst_fmt.or(fmt), dst_packet);
            }
            (fmt, None)
        }
        RepresentationKind::Dense(_) => (fmt, None),
    }
}

fn operand_matrix_elem(
    operand: &ContractOperand,
    admitted_transform: Option<InputTransform>,
) -> MatrixElem {
    if let Some(t) = admitted_transform {
        match t.profile {
            InputTransformProfile::PreQuantizeActI8Symmetric
            | InputTransformProfile::PreQuantizeActI8Affine => return MatrixElem::S8,
            InputTransformProfile::PreQuantizeActFp4E2M1 => return MatrixElem::NvFp4,
            InputTransformProfile::PackDenseFragment => {}
        }
    }
    let info = representation_info(operand.use_repr);
    match &info.kind {
        RepresentationKind::Dense(dtype) => match dtype {
            DType::BF16 => MatrixElem::BF16,
            DType::F16 => MatrixElem::F16,
            DType::F32 => MatrixElem::F32,
            DType::I32 => MatrixElem::S32,
            DType::U32 => MatrixElem::U32,
            DType::U64 | DType::Bool => MatrixElem::F16,
        },
        RepresentationKind::Packed(_)
        | RepresentationKind::PackedRows(_)
        | RepresentationKind::External(_) => {
            let (fmt, packet) = resolve_packed_format(operand.use_repr);
            if let Some(planes) = fmt.as_ref().and_then(OperandFormat::planes) {
                let total_bits = planes.low_bits_width.saturating_add(planes.high_bits_width);
                return match planes.code_semantics {
                    CodeSemantics::FloatE2M1 => match planes.scale_layout {
                        ScaleLayout::DirectE8m0 { .. } => MatrixElem::MxFp4,
                        _ => MatrixElem::NvFp4,
                    },
                    CodeSemantics::FloatE4M3 => match planes.scale_layout {
                        ScaleLayout::DirectE8m0 { .. } => MatrixElem::MxFp8,
                        _ => MatrixElem::F8E4M3,
                    },
                    CodeSemantics::SignedI8 => MatrixElem::S8,
                    CodeSemantics::Unsigned if total_bits == 8 => MatrixElem::U8,
                    CodeSemantics::Unsigned | CodeSemantics::Offset(_)
                        if total_bits > 0 && total_bits <= 8 =>
                    {
                        MatrixElem::S8
                    }
                    _ => MatrixElem::F16,
                };
            }
            if let Some(code_plane) = packet.and_then(|p| p.planes.first()) {
                return match &code_plane.encoding {
                    PlaneEncoding::FloatCode {
                        format: FloatCodeFormat::E2M1,
                    } => MatrixElem::NvFp4,
                    PlaneEncoding::FloatCode {
                        format: FloatCodeFormat::E4M3,
                    } => MatrixElem::F8E4M3,
                    PlaneEncoding::Packed {
                        bits: 8,
                        interpretation: CodeInterpretation::Unsigned,
                    } => MatrixElem::U8,
                    PlaneEncoding::Packed { bits, .. } if *bits > 0 && *bits <= 8 => {
                        MatrixElem::S8
                    }
                    PlaneEncoding::Dense(DType::BF16) => MatrixElem::BF16,
                    PlaneEncoding::Dense(DType::F32) => MatrixElem::F32,
                    _ => MatrixElem::F16,
                };
            }
            MatrixElem::F16
        }
    }
}

fn accum_matrix_elem(dtype: DType) -> MatrixElem {
    match dtype {
        DType::I32 | DType::U32 => MatrixElem::S32,
        DType::F16 => MatrixElem::F16,
        _ => MatrixElem::F32,
    }
}

/// Derive the narrow integer element type for an operand when its active
/// transform or representation is a packed integer operand (`I8`/`U8`/`I4`/`U4`).
/// Returns `None` for floating-point operands so float contractions never bind
/// to unrelated integer packed-dot instructions.
fn operand_packed_int_elem(
    operand: &ContractOperand,
    admitted_transform: Option<InputTransform>,
) -> Option<PackedIntElem> {
    if let Some(t) = admitted_transform {
        match t.profile {
            InputTransformProfile::PreQuantizeActI8Symmetric => return Some(PackedIntElem::I8),
            InputTransformProfile::PreQuantizeActI8Affine => return Some(PackedIntElem::U8),
            InputTransformProfile::PreQuantizeActFp4E2M1 => return None,
            InputTransformProfile::PackDenseFragment => {}
        }
    }
    let info = representation_info(operand.use_repr);
    match &info.kind {
        RepresentationKind::Dense(_) => None,
        RepresentationKind::Packed(_)
        | RepresentationKind::PackedRows(_)
        | RepresentationKind::External(_) => {
            let (fmt, packet) = resolve_packed_format(operand.use_repr);
            if let Some(planes) = fmt.as_ref().and_then(OperandFormat::planes) {
                let total_bits = planes.low_bits_width.saturating_add(planes.high_bits_width);
                return match (planes.code_semantics, total_bits) {
                    (CodeSemantics::SignedI8, 8) => Some(PackedIntElem::I8),
                    (CodeSemantics::Unsigned, 8) => Some(PackedIntElem::U8),
                    (CodeSemantics::Unsigned, 4) => Some(PackedIntElem::U4),
                    (CodeSemantics::Offset(off), 8) if off > 0 => Some(PackedIntElem::I8),
                    (CodeSemantics::Offset(off), 4) if off > 0 => Some(PackedIntElem::I4),
                    _ => None,
                };
            }
            let code_plane = packet.and_then(|p| p.planes.first())?;
            match &code_plane.encoding {
                PlaneEncoding::Packed {
                    bits: 8,
                    interpretation: CodeInterpretation::Unsigned,
                } => Some(PackedIntElem::U8),
                PlaneEncoding::Packed {
                    bits: 8,
                    interpretation:
                        CodeInterpretation::TwosComplement | CodeInterpretation::Offset(_),
                } => Some(PackedIntElem::I8),
                PlaneEncoding::Packed {
                    bits: 4,
                    interpretation: CodeInterpretation::Unsigned,
                } => Some(PackedIntElem::U4),
                PlaneEncoding::Packed {
                    bits: 4,
                    interpretation:
                        CodeInterpretation::TwosComplement | CodeInterpretation::Offset(_),
                } => Some(PackedIntElem::I4),
                _ => None,
            }
        }
    }
}

/// Select the highest-throughput feasible hardware [`PackedDotSpec`] and its
/// ordered [`PackedIntDotSemantics`] strictly matching `(a_elem, b_elem)` via
/// [`PackedIntDotSemantics::matches_ordered_pair`] and intermediate overflow
/// legality from a validated [`DeviceSpec`].
pub fn select_feasible_packed_dot_for_device_spec<'a>(
    spec: &ContractSpec,
    lhs_transform: Option<InputTransform>,
    rhs_transform: Option<InputTransform>,
    device: &'a DeviceSpec,
) -> Option<(&'a PackedDotSpec, PackedIntDotSemantics)> {
    select_feasible_packed_dot_from_slice(
        spec,
        lhs_transform,
        rhs_transform,
        &device.capabilities().packed_dots,
    )
}

fn select_feasible_packed_dot_from_slice<'a>(
    spec: &ContractSpec,
    lhs_transform: Option<InputTransform>,
    rhs_transform: Option<InputTransform>,
    packed_dots: &'a [PackedDotSpec],
) -> Option<(&'a PackedDotSpec, PackedIntDotSemantics)> {
    let a_elem = operand_packed_int_elem(&spec.lhs, lhs_transform)?;
    let b_elem = operand_packed_int_elem(&spec.rhs, rhs_transform)?;
    packed_dots
        .iter()
        .filter(|dot| dot.hardware_accelerated && dot.lanes_per_acc > 0)
        .filter_map(|dot| {
            let sem = dot.ordered_int_semantics(a_elem, b_elem)?;
            if !sem.matches_ordered_pair(a_elem, b_elem) {
                return None;
            }
            if sem.saturates_intermediate
                && !sem.is_intermediate_overflow_free(
                    a_elem.min_value(),
                    a_elem.max_value(),
                    b_elem.min_value(),
                    b_elem.max_value(),
                )
            {
                return None;
            }
            Some((dot, sem))
        })
        .max_by_key(|(dot, sem)| (dot.lanes_per_acc, sem.acc_bits, !sem.saturates_intermediate))
}

fn atom_storage_supported(atom: &MatrixAtomSpec, device: &DeviceSpec) -> bool {
    let uses_16bit = matches!(atom.a, MatrixElem::F16 | MatrixElem::BF16)
        || matches!(atom.b, MatrixElem::F16 | MatrixElem::BF16);
    !uses_16bit || device.capabilities().storage.storage_buffer_16bit
}

/// Select the best dtype-compatible subgroup [`MatrixAtomSpec`] directly from
/// `device.capabilities().matrix_atoms`.
fn select_compatible_matrix_atom<'a>(
    spec: &ContractSpec,
    lhs_transform: Option<InputTransform>,
    rhs_transform: Option<InputTransform>,
    device: &'a DeviceSpec,
) -> Option<&'a MatrixAtomSpec> {
    let want_a = operand_matrix_elem(&spec.lhs, lhs_transform);
    let want_b = operand_matrix_elem(&spec.rhs, rhs_transform);
    let want_acc = accum_matrix_elem(spec.accum_dtype);
    let operands_exact = spec.lhs.exact_floor || spec.rhs.exact_floor;
    let atoms = &device.capabilities().matrix_atoms;

    // 1. Exact dtype match `(want_a, want_b, want_acc)`.
    if let Some(atom) = atoms
        .iter()
        .filter(|a| {
            a.scope == MatrixAtomScope::Subgroup
                && a.a == want_a
                && a.b == want_b
                && a.acc == want_acc
                && atom_storage_supported(a, device)
        })
        .max_by_key(|a| a.m.saturating_mul(a.n))
    {
        return Some(atom);
    }

    // 2. If operands allow widening/narrowing (not exact_floor), allow F16/BF16 F32-accum
    //    fallback for decoded quantized or float operands (never mixing S32/F32 accumulators).
    if !operands_exact && want_acc == MatrixElem::F32 {
        if let Some(atom) = atoms
            .iter()
            .filter(|a| {
                a.scope == MatrixAtomScope::Subgroup
                    && a.acc == MatrixElem::F32
                    && matches!(a.a, MatrixElem::F16 | MatrixElem::BF16)
                    && matches!(a.b, MatrixElem::F16 | MatrixElem::BF16)
                    && atom_storage_supported(a, device)
            })
            .max_by_key(|a| a.m.saturating_mul(a.n))
        {
            return Some(atom);
        }
    }

    None
}

/// DeviceSpec-native contraction scheduler driven strictly by [`DeviceSpec`]
/// (`capabilities`, `limits`, `hierarchy`) and [`MatrixAtomSpec`].
#[allow(clippy::too_many_arguments)]
pub fn schedule_contract_for_device_spec(
    spec: &ContractSpec,
    device: &DeviceSpec,
    served_batch_m: Option<u32>,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    provenance: &DeclaredProvenance,
) -> ScheduledContract {
    let caps = device.capabilities();
    let exact_required = contract_requires_exact(spec, precision, exact_floors, provenance);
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
    let effective_m = static_m.or(served_batch_m);
    let sg = caps.subgroup.full_width_or_scalar();

    let cpu = super::device_is_cpu(device);
    let regime = if exact_required || (!cpu && sg == 1) {
        TileRegime::SerialExact
    } else if cpu {
        let want_a = operand_matrix_elem(&spec.lhs, lhs_transform);
        let want_b = operand_matrix_elem(&spec.rhs, rhs_transform);
        let want_acc = accum_matrix_elem(spec.accum_dtype);
        let operands_exact = spec.lhs.exact_floor || spec.rhs.exact_floor;
        let has_thread_matrix = caps.matrix_atoms.iter().any(|atom| {
            atom.scope == MatrixAtomScope::Thread
                && ((atom.a == want_a && atom.b == want_b && atom.acc == want_acc)
                    || (!operands_exact
                        && want_acc == MatrixElem::F32
                        && atom.acc == MatrixElem::F32
                        && matches!(atom.a, MatrixElem::F16 | MatrixElem::BF16)
                        && matches!(atom.b, MatrixElem::F16 | MatrixElem::BF16)))
        });
        let selected_dot =
            select_feasible_packed_dot_for_device_spec(spec, lhs_transform, rhs_transform, device);
        let tile_m = if has_thread_matrix { 16 } else { 8 };
        let tile_n = if has_thread_matrix {
            16
        } else if let Some((dot, _sem)) = selected_dot {
            if dot.lanes_per_acc >= 4 {
                16
            } else {
                8
            }
        } else {
            8
        };
        let tile_k = if let Some((dot, _sem)) = selected_dot {
            u32::from(dot.lanes_per_acc).saturating_mul(8).max(16)
        } else {
            32
        };
        TileRegime::CpuSimd {
            tile_m,
            tile_n,
            tile_k,
        }
    } else if matches!(effective_m, Some(m) if m <= 8) {
        // This structural hint only decides whether adjacent contractions
        // can share an activation. Partitioning K belongs to the executable
        // alternatives, where both launches and their traffic are visible.
        let info = representation_info(spec.rhs.use_repr);
        let block = match &info.kind {
            seismic_lang::registry::RepresentationKind::Dense(_) => 1,
            seismic_lang::registry::RepresentationKind::PackedRows(rl) => rl.packet.group,
            seismic_lang::registry::RepresentationKind::Packed(pk) => pk.group,
            seismic_lang::registry::RepresentationKind::External(ext) => ext.logical_group,
        };
        TileRegime::Mrw {
            rows_per_warp: 2,
            tile_k: block.max(32),
        }
    } else {
        let compatible_atom =
            select_compatible_matrix_atom(spec, lhs_transform, rhs_transform, device);
        match compatible_atom {
            Some(atom)
                if atom.layout == MatrixLayoutTransparency::OpaqueCooperative
                    && atom.m >= 32
                    && atom.n >= 32 =>
            {
                TileRegime::Nax {
                    spec: atom.clone(),
                    tile_m: atom.m,
                    tile_n: atom.n,
                    tile_k: atom.k,
                }
            }
            Some(atom)
                if atom.layout == MatrixLayoutTransparency::OpaqueCooperative
                    && atom.m >= 16
                    && atom.n >= 16 =>
            {
                TileRegime::CoopMat {
                    spec: atom.clone(),
                    tile_m: atom.m,
                    tile_n: atom.n,
                    tile_k: atom.k,
                }
            }
            Some(atom) if atom.layout == MatrixLayoutTransparency::OpaqueCooperative => {
                TileRegime::Mma {
                    spec: atom.clone(),
                    tile_m: (atom.m * 4).max(32),
                    tile_n: (atom.n * 4).max(32),
                    tile_k: (atom.k * 2).max(16),
                }
            }
            Some(atom) => TileRegime::Mma {
                spec: atom.clone(),
                tile_m: (atom.m * 4).max(32),
                tile_n: (atom.n * 8).max(64),
                tile_k: (atom.k * 2).max(32),
            },
            None => TileRegime::Mrw {
                rows_per_warp: 4,
                tile_k: 64,
            },
        }
    };

    let epilogue = spec.epilogue.as_ref().map(|ep| AbsorbedEpilogue {
        accum_val: ep.accum_val,
        output_tensor: ep.output_tensor,
        fusion_policy: if ep.output_tensor.is_some() {
            EpilogueFusionPolicy::RegisterFusedConsumer
        } else {
            EpilogueFusionPolicy::DirectStoreMasked
        },
    });

    ScheduledContract {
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
/// a hoisted `InputTransform` via `seismic_operand::views::can_share_input_transform`
/// directly against [`DeviceSpec`].
pub fn pair_sibling_contractions_for_device_spec(
    specs: &[ContractSpec],
    device: &DeviceSpec,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    provenance: &DeclaredProvenance,
) -> Vec<PairedContractionGroup> {
    let mut groups: Vec<PairedContractionGroup> = Vec::new();
    for (idx, spec) in specs.iter().enumerate() {
        let sched = schedule_contract_for_device_spec(
            spec,
            device,
            None,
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
            groups.push(PairedContractionGroup {
                shared_transform: candidate_transform,
                member_indices: vec![idx],
                stmt_ids: Vec::new(),
                region_id: None,
                scheduled: vec![sched],
            });
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
    use seismic_loop_ir::compute::{
        ContractAxis, ContractOperand, ContractSpec, InputTransform, InputTransformProfile,
    };
    use seismic_loop_ir::{AxisId, SymExpr, TensorId, ValId, WorkDomainId};
    use seismic_operand::recipe::{
        PackedDotSignMode, PackedDotSpec, StorageCapabilities, SubgroupContract, SubgroupOps,
    };
    use seismic_operand::{
        CpuArchKind, DeviceCapabilities, DialectVersionFloor, HardExecutionLimits,
        OnChipHierarchySpec, OperandFormat, PhysicalIdentity,
    };

    fn cpu_device_spec(dots: Vec<PackedDotSpec>) -> DeviceSpec {
        DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x77; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::NoSubgroup,
                subgroup_ops: SubgroupOps::NONE,
                matrix_atoms: vec![],
                packed_dots: dots,
                storage: StorageCapabilities::default(),
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1,
                max_subgroups_per_cta: None,
                max_local_size: [1, 1, 1],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 1,
                    max_warps_per_sm: 1,
                    max_regs_per_thread: 64,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 1,
                }),
                max_smem_bytes_per_cta: 0,
                max_static_smem_bytes_per_cta: 0,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 1, 1],
                min_buffer_alignment_bytes: 64,
                supports_in_dispatch_host_poll: true,
            },
            DialectVersionFloor::CpuIsa {
                simd_lanes: 4,
                arch: CpuArchKind::Aarch64,
            },
            OnChipHierarchySpec::default(),
        )
        .unwrap()
    }

    fn make_contract(
        lhs_repr: &str,
        rhs_repr: &str,
        lhs_transform: Option<InputTransform>,
        accum_dtype: DType,
    ) -> ContractSpec {
        ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(128),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(128),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(128),
            }],
            lhs: ContractOperand {
                tensor: TensorId(0),
                use_repr: OperandFormat::from_registry_name(lhs_repr).expect("lhs repr").repr(),
                access_map: vec![],
                aux_planes: vec![],
                input_transform: lhs_transform,
                exact_floor: false,
            },
            rhs: ContractOperand {
                tensor: TensorId(1),
                use_repr: OperandFormat::from_registry_name(rhs_repr).expect("rhs repr").repr(),
                access_map: vec![],
                aux_planes: vec![],
                input_transform: None,
                exact_floor: false,
            },
            accum_dtype,
            outputs: vec![(ValId(0), accum_dtype)],
            epilogue: None,
            precision_target: Some(ObservableTarget::result(0)),
            exact_floor: false,
        }
    }

    #[test]
    fn cpu_simd_packed_dot_ties_tile_width_strictly_to_selected_feasible_dot() {
        let precision = PrecisionContract::default();
        let exact_floors = ExactFloorSet::default();
        let provenance = DeclaredProvenance::default();

        let vnni_mixed_dot = PackedDotSpec {
            lanes_per_acc: 4,
            input_bits: 8,
            intermediate_bits: 32,
            acc_bits: 32,
            saturates_intermediate: false,
            saturates_acc: false,
            packed_4x8_input: true,
            hardware_accelerated: true,
            sign_modes: vec![PackedDotSignMode::MixedSignedness],
        };
        let saturating_mixed_dot = PackedDotSpec {
            lanes_per_acc: 2,
            input_bits: 8,
            intermediate_bits: 16,
            acc_bits: 32,
            saturates_intermediate: true,
            saturates_acc: false,
            packed_4x8_input: false,
            hardware_accelerated: true,
            sign_modes: vec![PackedDotSignMode::MixedSignedness],
        };
        let signed_only_dot = PackedDotSpec {
            lanes_per_acc: 4,
            input_bits: 8,
            intermediate_bits: 32,
            acc_bits: 32,
            saturates_intermediate: false,
            saturates_acc: false,
            packed_4x8_input: true,
            hardware_accelerated: true,
            sign_modes: vec![PackedDotSignMode::SignedSigned],
        };

        // 1. Float F16xF16 contraction MUST NOT inherit tile_n=16 from an unrelated
        //    accelerated mixed-sign integer packed dot!
        let f16_contract = make_contract("f16", "f16", None, DType::F32);
        let dev_with_mixed = cpu_device_spec(vec![vnni_mixed_dot.clone()]);
        assert!(select_feasible_packed_dot_for_device_spec(
            &f16_contract,
            None,
            None,
            &dev_with_mixed
        )
        .is_none());
        let sched_f16 = schedule_contract_for_device_spec(
            &f16_contract,
            &dev_with_mixed,
            Some(128),
            &precision,
            &exact_floors,
            &provenance,
        );
        assert_eq!(
            sched_f16.regime,
            TileRegime::CpuSimd {
                tile_m: 8,
                tile_n: 8,
                tile_k: 32,
            }
        );

        // 2. Integer (U8, I8) contraction (via PreQuantizeActI8Affine lhs + q8_0 rhs):
        //    - SignedSigned-only dot does NOT match (U8, I8) -> tile_n stays 8.
        //    - Saturating 16-bit intermediate dot overflows full (U8, I8) -> rejected, tile_n stays 8.
        //    - Non-saturating 4-lane MixedSignedness dot matches (U8, I8) -> tile_n widens to 16!
        let affine_u8_transform = InputTransform {
            profile: InputTransformProfile::PreQuantizeActI8Affine,
            source_view: TensorId(0),
            source_version: 0,
            group_size: 32,
        };
        let u8_i8_contract = make_contract("f16", "q8_0", Some(affine_u8_transform), DType::F32);

        let dev_signed_only = cpu_device_spec(vec![signed_only_dot]);
        assert!(select_feasible_packed_dot_for_device_spec(
            &u8_i8_contract,
            Some(affine_u8_transform),
            None,
            &dev_signed_only,
        )
        .is_none());
        let sched_signed_only = schedule_contract_for_device_spec(
            &u8_i8_contract,
            &dev_signed_only,
            Some(128),
            &precision,
            &exact_floors,
            &provenance,
        );
        assert_eq!(
            sched_signed_only.regime,
            TileRegime::CpuSimd {
                tile_m: 8,
                tile_n: 8,
                tile_k: 32,
            }
        );

        let dev_sat = cpu_device_spec(vec![saturating_mixed_dot]);
        assert!(select_feasible_packed_dot_for_device_spec(
            &u8_i8_contract,
            Some(affine_u8_transform),
            None,
            &dev_sat,
        )
        .is_none());

        let (dot, sem) = select_feasible_packed_dot_for_device_spec(
            &u8_i8_contract,
            Some(affine_u8_transform),
            None,
            &dev_with_mixed,
        )
        .expect("non-saturating MixedSignedness dot must match (U8, I8)");
        assert_eq!(dot.lanes_per_acc, 4);
        assert!(sem.matches_ordered_pair(PackedIntElem::U8, PackedIntElem::I8));
        assert!(!sem.matches_ordered_pair(PackedIntElem::I8, PackedIntElem::U8));

        let sched_vnni = schedule_contract_for_device_spec(
            &u8_i8_contract,
            &dev_with_mixed,
            Some(128),
            &precision,
            &exact_floors,
            &provenance,
        );
        assert_eq!(
            sched_vnni.regime,
            TileRegime::CpuSimd {
                tile_m: 8,
                tile_n: 16,
                tile_k: 32,
            }
        );
    }

    #[test]
    fn operand_matrix_and_packed_int_elem_derive_from_typed_representation_metadata() {
        let op = |name: &str| ContractOperand {
            tensor: TensorId(0),
            use_repr: OperandFormat::from_registry_name(name)
                .unwrap_or_else(|e| panic!("unknown repr {name}: {e}"))
                .repr(),
            access_map: vec![],
            aux_planes: vec![],
            input_transform: None,
            exact_floor: false,
        };

        assert_eq!(operand_matrix_elem(&op("f16"), None), MatrixElem::F16);
        assert_eq!(operand_matrix_elem(&op("bf16"), None), MatrixElem::BF16);
        assert_eq!(operand_matrix_elem(&op("f32"), None), MatrixElem::F32);
        assert_eq!(operand_matrix_elem(&op("q8_0"), None), MatrixElem::S8);
        assert_eq!(operand_matrix_elem(&op("q4_k"), None), MatrixElem::S8);
        assert_eq!(operand_matrix_elem(&op("q4_0"), None), MatrixElem::S8);
        assert_eq!(operand_matrix_elem(&op("nvfp4"), None), MatrixElem::NvFp4);
        assert_eq!(operand_matrix_elem(&op("mxfp4"), None), MatrixElem::MxFp4);
        assert_eq!(operand_matrix_elem(&op("mxfp8g32"), None), MatrixElem::MxFp8);
        assert_eq!(operand_matrix_elem(&op("AffineK8"), None), MatrixElem::U8);
        assert_eq!(operand_matrix_elem(&op("AffineV4"), None), MatrixElem::S8);

        assert_eq!(operand_packed_int_elem(&op("f16"), None), None);
        assert_eq!(operand_packed_int_elem(&op("bf16"), None), None);
        assert_eq!(operand_packed_int_elem(&op("nvfp4"), None), None);
        assert_eq!(operand_packed_int_elem(&op("mxfp8g32"), None), None);
        assert_eq!(
            operand_packed_int_elem(&op("q8_0"), None),
            Some(PackedIntElem::I8)
        );
        assert_eq!(
            operand_packed_int_elem(&op("AffineK8"), None),
            Some(PackedIntElem::U8)
        );
        assert_eq!(
            operand_packed_int_elem(&op("AffineV4"), None),
            Some(PackedIntElem::U4)
        );
        assert_eq!(
            operand_packed_int_elem(&op("q4_k"), None),
            Some(PackedIntElem::U4)
        );
        assert_eq!(
            operand_packed_int_elem(&op("q4_0"), None),
            Some(PackedIntElem::I4)
        );
    }
}
