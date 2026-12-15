//! Seismic direct operand mapping & precision legality (`seismic_operand::views`).
//!
//! Consumes `seismic_lang::program::ViewType` (`TractableLayout`, `WriteGranularity`,
//! `MultiPlaneQuant`), `PrecisionContract`, and `ExactFloorSet` directly with
//! zero AST reverse-engineering.

use serde::{Deserialize, Serialize};

use seismic_lang::ids::RepresentationId;
use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use seismic_lang::types::DType;
use seismic_lang::program::{
    ExactFloorSet, LayoutMode, MultiPlaneQuant, QuantPlaneRole, StorageBacking, TractableLayout,
    ViewBacking, ViewElem, ViewType, WriteGranularity,
};

use crate::{OperandFormat, PlaneId};

use seismic_lang::program::InputTransformProfile;

/// Typed key identifying one per-use input transform attached to a contraction operand.
///
/// Sharing a hoisted quantized activation buffer (e.g., `PreQuantizeActI8` across
/// paired `gate_weight` & `up_weight` sibling contractions) is legal **only** when
/// `(profile, source_view, source_version, group_size)` match identically and
/// `group_size > 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InputTransformKey {
    pub profile: InputTransformProfile,
    pub source_view: u32,
    /// SSA / memory version of `source_view` at this use site (prevents aliasing across writes).
    pub source_version: u64,
    pub group_size: u32,
}

/// Exact legality predicate for sharing a hoisted input transform across two
/// contraction operand uses.
///
/// Enforces exact equality of `(profile, source_view, source_version, group_size)`
/// and rejects invalid `group_size == 0`.
#[inline]
pub const fn can_share_input_transform(a: &InputTransformKey, b: &InputTransformKey) -> bool {
    a.group_size > 0
        && a.group_size == b.group_size
        && a.source_view == b.source_view
        && a.source_version == b.source_version
        && matches!(
            (a.profile, b.profile),
            (
                InputTransformProfile::PreQuantizeActI8Symmetric,
                InputTransformProfile::PreQuantizeActI8Symmetric
            ) | (
                InputTransformProfile::PreQuantizeActI8Affine,
                InputTransformProfile::PreQuantizeActI8Affine
            ) | (
                InputTransformProfile::PreQuantizeActFp4E2M1,
                InputTransformProfile::PreQuantizeActFp4E2M1
            ) | (
                InputTransformProfile::PackDenseFragment,
                InputTransformProfile::PackDenseFragment
            )
        )
}

/// Target operand narrowing format evaluated against `PrecisionContract` + `ExactFloorSet`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NarrowingTarget {
    F16,
    Bf16,
    Tf32,
    I8,
    Fp4,
}

/// Outcome of verifying lossy operand narrowing legality.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NarrowingDecision {
    /// Conversion is lossless (same dtype or exact widening).
    Lossless,
    /// Lossy narrowing is legally admitted under the caller's `PrecisionContract`
    /// with no blocking `ExactFloorSet` or exact observable bound.
    AdmittedLossy {
        src: DType,
        target: NarrowingTarget,
    },
}

/// Reason a requested operand narrowing was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NarrowingRejectReason {
    /// A source-declared non-relaxable `exact` floor (`exact fn`, `exact` target, or site floor) forbids narrowing.
    ExactFloorActive,
    /// Caller `PrecisionContract` is globally `Exact`.
    CallerContractExact,
    /// An observable target (or an aliased storage target in `DeclaredProvenance`) has an `Exact` bound.
    ObservableContractExact,
    /// A `RelativeRms` or `FidelityMargin` bound is stricter than the narrowing format's quantization noise floor.
    ToleranceTooTight,
    /// Narrowing is unsupported for the given source dtype (e.g. non-float scalar).
    UnsupportedSourceDType(DType),
}

/// Strictly separated three-axis admission report for a candidate narrowing
/// format (hardware capability, numerical admissibility + range proof, and
/// relative speed ratio).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NarrowingAdmissionReport {
    pub hardware_capable: bool,
    pub numerically_admissible: bool,
    pub range_proof_required: bool,
    pub relative_speed_ratio: Option<f32>,
}

/// Separate range-proof witnesses for contraction weight and activation operands.
///
/// By construction, `weight_fits_f16` (discharged by `BindRequirement::DecodedWeightFitsF16`)
/// NEVER proves activation range safety when narrowing wider-exponent activations
/// (`BF16` or `F32`, 8-bit exponent up to `3.4e38`) into `F16` (5-bit exponent, max `65504.0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NarrowingRangeProof {
    pub weight_fits_f16: bool,
    pub activation_range_proven: bool,
}

impl NarrowingRangeProof {
    /// Returns `true` iff every range obligation for `(src_dtype -> dst_dtype)` is discharged.
    ///
    /// - `F16 -> F16`: activation is already in F16 range; only `weight_fits_f16` is needed.
    /// - `BF16 | F32 -> F16`: BOTH `weight_fits_f16` AND `activation_range_proven` are required.
    /// - Other targets (`Bf16`, `Tf32`, block-scaled `I8`/`Fp4`): no unscaled F16 exponent overflow.
    #[inline]
    pub const fn is_proven_for(self, src_dtype: DType, dst_dtype: NarrowingTarget) -> bool {
        match (src_dtype, dst_dtype) {
            (DType::F16, NarrowingTarget::F16) => self.weight_fits_f16,
            (DType::BF16 | DType::F32, NarrowingTarget::F16) => {
                self.weight_fits_f16 && self.activation_range_proven
            }
            _ => true,
        }
    }
}

/// Returns `true` when narrowing `src_dtype -> dst_dtype` shrinks exponent dynamic range
/// without per-group scaling, requiring an explicit range proof to prevent `±Inf` overflow
/// or subnormal underflow (e.g. `BF16 -> F16`, `F32 -> F16`).
#[inline]
pub const fn narrowing_requires_range_proof(src_dtype: DType, dst_dtype: NarrowingTarget) -> bool {
    matches!(
        (src_dtype, dst_dtype),
        (DType::BF16 | DType::F32, NarrowingTarget::F16)
    )
}

/// Three-way independent narrowing admission separating:
/// 1. `hardware_capable`: whether the target silicon supports `dst_dtype` MMA/compute
///    (e.g. Apple8 supports `8x8x8 F16` MMA).
/// 2. `numerically_admissible`: whether the precision contract AND any required range proof
///    admit narrowing `src_dtype -> dst_dtype` (weight `DecodedWeightFitsF16` alone NEVER
///    proves `BF16` activation range safety!).
/// 3. `relative_speed_ratio`: cost-model preference, strictly independent of legality.
pub fn evaluate_narrowing_admission(
    src_dtype: DType,
    dst_dtype: NarrowingTarget,
    precision_contract: &PrecisionContract,
    hardware_supports_dst_mma: bool,
    range_proven: bool,
    relative_speed_ratio: Option<f32>,
) -> NarrowingAdmissionReport {
    evaluate_narrowing_admission_with_floors(
        src_dtype,
        dst_dtype,
        precision_contract,
        &ExactFloorSet::default(),
        false,
        None,
        &DeclaredProvenance::default(),
        hardware_supports_dst_mma,
        range_proven,
        relative_speed_ratio,
    )
}

/// Three-way independent narrowing admission with explicit source [`ExactFloorSet`],
/// site floor, observable target, and [`DeclaredProvenance`].
#[allow(clippy::too_many_arguments)]
pub fn evaluate_narrowing_admission_with_floors(
    src_dtype: DType,
    dst_dtype: NarrowingTarget,
    precision_contract: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    site_exact_floor: bool,
    observable: Option<&ObservableTarget>,
    provenance: &DeclaredProvenance,
    hardware_supports_dst_mma: bool,
    range_proven: bool,
    relative_speed_ratio: Option<f32>,
) -> NarrowingAdmissionReport {
    let range_proof_required = narrowing_requires_range_proof(src_dtype, dst_dtype);
    let contract_admits = check_lossy_narrowing_legality(
        src_dtype,
        dst_dtype,
        precision_contract,
        exact_floors,
        site_exact_floor,
        observable,
        provenance,
    )
    .is_ok();
    let numerically_admissible = contract_admits && (!range_proof_required || range_proven);

    NarrowingAdmissionReport {
        hardware_capable: hardware_supports_dst_mma,
        numerically_admissible,
        range_proof_required,
        relative_speed_ratio,
    }
}

/// Minimum achievable relative RMS quantization noise floor for `target`.
fn narrowing_min_rel_rms(target: NarrowingTarget) -> f64 {
    match target {
        NarrowingTarget::F16 | NarrowingTarget::Tf32 => 2.5e-4,
        NarrowingTarget::Bf16 => 1.6e-3,
        NarrowingTarget::I8 => seismic_lang::precision::I8_ACTIVATION_MIN_REL_RMS,
        NarrowingTarget::Fp4 => 5.0e-2,
    }
}

/// Returns `true` when `(src, target)` represents a lossless identity conversion.
const fn is_lossless_narrowing(src: DType, target: NarrowingTarget) -> bool {
    matches!(
        (src, target),
        (DType::F16, NarrowingTarget::F16) | (DType::BF16, NarrowingTarget::Bf16)
    )
}

/// Verify legality of operand narrowing (`f32 -> bf16/f16/tf32/i8/fp4`, etc.)
/// against the unified precision rule:
/// - Source `ExactFloorSet` and `site_exact_floor` are non-relaxable floors (never overridden by caller `Standard`).
/// - Caller `PrecisionContract::Exact` or any exact effective bound on `observable` (including storage aliases) rejects lossy narrowing.
pub fn check_lossy_narrowing_legality(
    src_dtype: DType,
    target: NarrowingTarget,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    site_exact_floor: bool,
    observable: Option<&ObservableTarget>,
    provenance: &DeclaredProvenance,
) -> Result<NarrowingDecision, NarrowingRejectReason> {
    if is_lossless_narrowing(src_dtype, target) {
        return Ok(NarrowingDecision::Lossless);
    }

    if !matches!(src_dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Err(NarrowingRejectReason::UnsupportedSourceDType(src_dtype));
    }

    if site_exact_floor || exact_floors.applies_to(observable, provenance) {
        return Err(NarrowingRejectReason::ExactFloorActive);
    }

    if precision.is_exact() {
        return Err(NarrowingRejectReason::CallerContractExact);
    }

    if !precision.allows_narrowing_floor(narrowing_min_rel_rms(target), observable, provenance) {
        return Err(if observable.map_or_else(
            || precision.has_any_exact_observable(),
            |obs| precision.exact_for(obs, provenance),
        ) {
            NarrowingRejectReason::ObservableContractExact
        } else {
            NarrowingRejectReason::ToleranceTooTight
        });
    }

    Ok(NarrowingDecision::AdmittedLossy {
        src: src_dtype,
        target,
    })
}

/// Map `seismic_lang::program::QuantPlaneRole` directly to `seismic_operand::PlaneId`.
#[inline]
pub const fn map_quant_plane_role(role: QuantPlaneRole) -> PlaneId {
    match role {
        QuantPlaneRole::CodeLow => PlaneId::CodeLow,
        QuantPlaneRole::CodeHigh => PlaneId::CodeHigh,
        QuantPlaneRole::Scale => PlaneId::Scale,
        QuantPlaneRole::Bias => PlaneId::Bias,
    }
}

/// Descriptor for one physical plane of a operand view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperandPlaneDescriptor {
    pub plane: PlaneId,
    pub repr: Option<RepresentationId>,
    pub scalar_dtype: Option<DType>,
    pub elems_per_unit: u32,
    pub resolved_format: Option<OperandFormat>,
}

/// Storage backing metadata for an operand view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OperandBacking {
    Storage {
        slab_addressed: bool,
        record_addressed: bool,
        aux_plane_count: usize,
    },
}

/// Tractable layout summary extracted directly from `seismic_lang::program::TractableLayout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TractableLayoutSummary {
    pub leaf_mode_count: usize,
    pub is_hierarchical: bool,
    pub is_canonical_contiguous: bool,
    pub min_origin_align_bytes: u32,
}

impl TractableLayoutSummary {
    pub fn from_layout(layout: &TractableLayout) -> Self {
        fn count_leaves(modes: &[LayoutMode]) -> (usize, bool) {
            let mut leaves = 0usize;
            let mut nested = false;
            for mode in modes {
                match mode {
                    LayoutMode::Leaf { .. } => leaves += 1,
                    LayoutMode::Tuple(children) => {
                        nested = true;
                        let (sub_leaves, _) = count_leaves(children);
                        leaves += sub_leaves;
                    }
                }
            }
            (leaves, nested)
        }
        let (leaf_mode_count, is_hierarchical) = count_leaves(&layout.modes);
        Self {
            leaf_mode_count,
            is_hierarchical,
            is_canonical_contiguous: layout.is_canonical_contiguous,
            min_origin_align_bytes: layout.min_origin_align_bytes,
        }
    }
}

/// Direct operand layout descriptor derived from `seismic_lang::program::ViewType`
/// (`TractableLayout`, `WriteGranularity`, `MultiPlaneQuant`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewLayoutDescriptor {
    pub layout: Option<TractableLayoutSummary>,
    pub granularity: WriteGranularity,
    pub backing: OperandBacking,
    pub planes: Vec<OperandPlaneDescriptor>,
    pub decoded_dtype: DType,
    pub factored_accum: bool,
    /// Proven safe vector load width in bytes (`16 | 8 | 4 | 2 | 1`) derived from
    /// `TractableLayout::min_origin_align_bytes` and `WriteGranularity::data_word_bytes`.
    pub max_vector_load_bytes: u32,
    /// True when the view carries a scale-block write granularity (data + scale disjointness).
    pub has_scale_block_granularity: bool,
}

/// Error returned when a `ViewType` violates structural operand invariants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ViewOperandError {
    ZeroDataWordGranularity,
    ZeroScaleBlockGranularity,
    EmptyMultiPlaneQuant { name: String },
    StorageViewMissingLayout,
}

fn derive_max_vector_load_bytes(
    layout: Option<&TractableLayoutSummary>,
    granularity: WriteGranularity,
) -> u32 {
    let origin_align = layout.map_or(granularity.data_word_bytes, |l| {
        if l.min_origin_align_bytes == 0 {
            granularity.data_word_bytes
        } else {
            l.min_origin_align_bytes
        }
    });
    let contiguous = layout.map_or(true, |l| l.is_canonical_contiguous);
    let cap = if contiguous {
        origin_align.min(16)
    } else {
        origin_align.min(granularity.data_word_bytes).min(16)
    };
    for width in [16u32, 8, 4, 2, 1] {
        if cap >= width && origin_align % width == 0 {
            return width;
        }
    }
    1
}

/// Map a `seismic_lang::program::ViewType` directly to [`ViewLayoutDescriptor`].
pub fn map_view_type_to_operand(view: &ViewType) -> Result<ViewLayoutDescriptor, ViewOperandError> {
    if view.granularity.data_word_elems == 0 || view.granularity.data_word_bytes == 0 {
        return Err(ViewOperandError::ZeroDataWordGranularity);
    }
    if view.granularity.scale_block_elems == Some(0) || view.granularity.scale_block_bytes == Some(0)
    {
        return Err(ViewOperandError::ZeroScaleBlockGranularity);
    }

    let backing = match &view.backing {
        ViewBacking::Storage(StorageBacking {
            slab,
            record_addressed,
            aux_plane_params,
            ..
        }) => {
            if view.layout.is_none() {
                return Err(ViewOperandError::StorageViewMissingLayout);
            }
            OperandBacking::Storage {
                slab_addressed: slab.is_some(),
                record_addressed: *record_addressed,
                aux_plane_count: aux_plane_params.len(),
            }
        }
    };

    let layout = view
        .layout
        .as_ref()
        .map(TractableLayoutSummary::from_layout);

    let (planes, decoded_dtype, factored_accum) = match &view.elem {
        ViewElem::Scalar(dtype) => (
            vec![OperandPlaneDescriptor {
                plane: PlaneId::CodeLow,
                repr: None,
                scalar_dtype: Some(*dtype),
                elems_per_unit: view.granularity.data_word_elems,
                resolved_format: None,
            }],
            *dtype,
            false,
        ),
        ViewElem::Refined(refined) => {
            let storage = refined.storage_dtype();
            (
                vec![OperandPlaneDescriptor {
                    plane: PlaneId::CodeLow,
                    repr: None,
                    scalar_dtype: Some(storage),
                    elems_per_unit: view.granularity.data_word_elems,
                    resolved_format: None,
                }],
                storage,
                false,
            )
        }
        ViewElem::Packed(repr) => {
            let info = seismic_lang::registry::representation_info(*repr);
            let resolved_format = OperandFormat::from_registry_name(info.name).ok();
            let decoded = DType::F32;
            (
                vec![OperandPlaneDescriptor {
                    plane: PlaneId::CodeLow,
                    repr: Some(*repr),
                    scalar_dtype: None,
                    elems_per_unit: view.granularity.data_word_elems,
                    resolved_format,
                }],
                decoded,
                false,
            )
        }
        ViewElem::MultiPlane(MultiPlaneQuant {
            name,
            decoded_dtype,
            planes: quant_planes,
            factored_accum,
        }) => {
            if quant_planes.is_empty() {
                return Err(ViewOperandError::EmptyMultiPlaneQuant { name: name.clone() });
            }
            let mapped = quant_planes
                .iter()
                .map(|p| OperandPlaneDescriptor {
                    plane: map_quant_plane_role(p.role),
                    repr: Some(p.repr),
                    scalar_dtype: None,
                    elems_per_unit: p.elems_per_unit.max(1),
                    resolved_format: OperandFormat::from_registry_name(
                        seismic_lang::registry::representation_info(p.repr).name,
                    )
                    .ok(),
                })
                .collect();
            (mapped, *decoded_dtype, *factored_accum)
        }
    };

    let max_vector_load_bytes = derive_max_vector_load_bytes(layout.as_ref(), view.granularity);
    let has_scale_block_granularity = view.granularity.scale_block_elems.is_some();

    Ok(ViewLayoutDescriptor {
        layout,
        granularity: view.granularity,
        backing,
        planes,
        decoded_dtype,
        factored_accum,
        max_vector_load_bytes,
        has_scale_block_granularity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::entry::TensorAccess;
    use seismic_lang::expr::ExprArena;
    use seismic_lang::precision::{PrecisionBound, PrecisionContract};
    use seismic_lang::registry::representation;
    use seismic_lang::program::{MultiPlaneQuant, QuantPlaneDesc, QuantPlaneRole, ViewDomain};

    #[test]
    fn can_share_input_transform_enforces_all_four_fields() {
        let base = InputTransformKey {
            profile: InputTransformProfile::PreQuantizeActI8Symmetric,
            source_view: 7,
            source_version: 3,
            group_size: 32,
        };
        assert!(can_share_input_transform(&base, &base));

        // Different profile -> cannot share.
        let diff_profile = InputTransformKey {
            profile: InputTransformProfile::PreQuantizeActI8Affine,
            ..base
        };
        assert!(!can_share_input_transform(&base, &diff_profile));

        // Different source view -> cannot share.
        let diff_view = InputTransformKey {
            source_view: 8,
            ..base
        };
        assert!(!can_share_input_transform(&base, &diff_view));

        // Different source version (aliased across write) -> cannot share.
        let diff_version = InputTransformKey {
            source_version: 4,
            ..base
        };
        assert!(!can_share_input_transform(&base, &diff_version));

        // Different group size -> cannot share.
        let diff_group = InputTransformKey {
            group_size: 64,
            ..base
        };
        assert!(!can_share_input_transform(&base, &diff_group));

        // Zero group size is never valid for sharing.
        let zero_group = InputTransformKey {
            group_size: 0,
            ..base
        };
        assert!(!can_share_input_transform(&zero_group, &zero_group));
    }

    #[test]
    fn lossy_narrowing_respects_precision_contract_and_exact_floor_set() {
        let std_contract = PrecisionContract::default_fidelity_margin();
        let exact_contract = PrecisionContract::Exact;
        let provenance = DeclaredProvenance::default();
        let empty_floors = ExactFloorSet::default();

        let ret = ObservableTarget::result(0);
        // Fine storage admits BF16 and i8, but the FP4 noise floor exceeds its margin.
        assert_eq!(
            check_lossy_narrowing_legality(
                DType::F32,
                NarrowingTarget::Bf16,
                &std_contract,
                &empty_floors,
                false,
                Some(&ret),
                &provenance,
            ),
            Ok(NarrowingDecision::AdmittedLossy {
                src: DType::F32,
                target: NarrowingTarget::Bf16,
            })
        );
        assert!(check_lossy_narrowing_legality(
            DType::F32,
            NarrowingTarget::I8,
            &std_contract,
            &empty_floors,
            false,
            Some(&ret),
            &provenance,
        )
        .is_ok());
        let check_fp4 = |prov: &DeclaredProvenance| check_lossy_narrowing_legality(
            DType::F32, NarrowingTarget::Fp4, &std_contract, &empty_floors,
            false, Some(&ret), prov,
        );
        assert_eq!(check_fp4(&provenance), Err(NarrowingRejectReason::ToleranceTooTight));
        let mut coarse = DeclaredProvenance::default();
        coarse.set_weight_noise(ret.clone(), seismic_lang::precision::Finite::new(0.1).unwrap());
        assert!(check_fp4(&coarse).is_ok());
        let aliased = ObservableTarget::MutableParam(3);
        coarse.add_alias_group(vec![ret.clone(), aliased.clone()]);
        assert_eq!(check_fp4(&coarse), Err(NarrowingRejectReason::ToleranceTooTight));
        let alias_floor = ExactFloorSet { whole_entry: false, exact_targets: vec![aliased] };
        assert_eq!(check_lossy_narrowing_legality(
            DType::F32, NarrowingTarget::I8, &std_contract, &alias_floor,
            false, Some(&ret), &coarse,
        ), Err(NarrowingRejectReason::ExactFloorActive));

        // Exact caller contract rejects lossy narrowing.
        assert_eq!(
            check_lossy_narrowing_legality(
                DType::F32,
                NarrowingTarget::I8,
                &exact_contract,
                &empty_floors,
                false,
                Some(&ret),
                &provenance,
            ),
            Err(NarrowingRejectReason::CallerContractExact)
        );

        // Source exact floor overrides Standard caller contract.
        let floor_whole = ExactFloorSet {
            whole_entry: true,
            exact_targets: vec![],
        };
        assert_eq!(
            check_lossy_narrowing_legality(
                DType::F32,
                NarrowingTarget::Bf16,
                &std_contract,
                &floor_whole,
                false,
                Some(&ret),
                &provenance,
            ),
            Err(NarrowingRejectReason::ExactFloorActive)
        );

        let floor_target = ExactFloorSet {
            whole_entry: false,
            exact_targets: vec![ret.clone()],
        };
        assert_eq!(
            check_lossy_narrowing_legality(
                DType::F32,
                NarrowingTarget::Fp4,
                &std_contract,
                &floor_target,
                false,
                Some(&ret),
                &provenance,
            ),
            Err(NarrowingRejectReason::ExactFloorActive)
        );

        // PerObservable Exact on result(0) rejects narrowing on result(0), admits on another target.
        let per_obs = PrecisionContract::try_per_observable(
            PrecisionBound::fidelity_margin_default(),
            [(ret.clone(), vec![PrecisionBound::Exact])],
        )
        .unwrap();
        assert_eq!(
            check_lossy_narrowing_legality(
                DType::F32,
                NarrowingTarget::I8,
                &per_obs,
                &empty_floors,
                false,
                Some(&ret),
                &provenance,
            ),
            Err(NarrowingRejectReason::ObservableContractExact)
        );
        assert!(check_lossy_narrowing_legality(
            DType::F32,
            NarrowingTarget::I8,
            &per_obs,
            &empty_floors,
            false,
            Some(&ObservableTarget::Checkpoint(0)),
            &provenance,
        )
        .is_ok());
    }

    #[test]
    fn maps_multi_plane_quant_views_directly() {
        let mut arena = ExprArena::new();
        let d_n = arena.nat(128);
        let d_k = arena.nat(256);
        let s1 = arena.nat(1);
        let s_k = arena.nat(256);
        let f16_repr = representation("f16").unwrap();

        let mp_view = ViewType {
            domain: ViewDomain::Rectangular(vec![d_n, d_k]),
            layout: Some(TractableLayout {
                modes: vec![
                    LayoutMode::Leaf {
                        extent: d_n,
                        stride: s_k,
                    },
                    LayoutMode::Leaf {
                        extent: d_k,
                        stride: s1,
                    },
                ],
                is_canonical_contiguous: true,
                min_origin_align_bytes: 16,
            }),
            elem: ViewElem::MultiPlane(MultiPlaneQuant {
                name: "AffineK8".into(),
                decoded_dtype: DType::F32,
                planes: vec![
                    QuantPlaneDesc {
                        role: QuantPlaneRole::CodeLow,
                        repr: f16_repr,
                        elems_per_unit: 1,
                    },
                    QuantPlaneDesc {
                        role: QuantPlaneRole::Scale,
                        repr: f16_repr,
                        elems_per_unit: 32,
                    },
                    QuantPlaneDesc {
                        role: QuantPlaneRole::Bias,
                        repr: f16_repr,
                        elems_per_unit: 32,
                    },
                ],
                factored_accum: true,
            }),
            granularity: WriteGranularity {
                data_word_elems: 4,
                data_word_bytes: 4,
                scale_block_elems: Some(32),
                scale_block_bytes: Some(4),
                packed_axis: Some(1),
            },
            backing: ViewBacking::Storage(StorageBacking {
                access: TensorAccess::Shared,
                slab: None,
                record_addressed: false,
                aux_plane_params: vec![],
            }),
        };

        let desc = map_view_type_to_operand(&mp_view).unwrap();
        assert_eq!(desc.planes.len(), 3);
        assert_eq!(desc.planes[0].plane, PlaneId::CodeLow);
        assert_eq!(desc.planes[1].plane, PlaneId::Scale);
        assert_eq!(desc.planes[2].plane, PlaneId::Bias);
        assert!(desc.factored_accum);
        assert!(desc.has_scale_block_granularity);
        assert_eq!(desc.max_vector_load_bytes, 16);
        assert!(matches!(desc.backing, OperandBacking::Storage { .. }));

        let missing_layout_view = ViewType {
            layout: None,
            ..mp_view
        };
        assert_eq!(
            map_view_type_to_operand(&missing_layout_view),
            Err(ViewOperandError::StorageViewMissingLayout)
        );
    }
}
