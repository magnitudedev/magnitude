//! Seismic v2 direct operand mapping & precision legality (`seismic_operand::v2`).
//!
//! Consumes `seismic_lang::v2::ViewType` (`TractableLayout`, `WriteGranularity`,
//! `MultiPlaneQuant`), `PrecisionContract`, and `ExactFloorSet` directly with
//! zero AST reverse-engineering.

use serde::{Deserialize, Serialize};

use seismic_lang::ids::RepresentationId;
use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use seismic_lang::types::DType;
use seismic_lang::v2::{
    ExactFloorSet, LayoutMode, LazyTableDesc, MultiPlaneQuant, QuantPlaneRole, RefinedIndexTy,
    StorageBacking, TractableLayout, ViewBacking, ViewElem, ViewType, WriteGranularity,
};

use crate::{OperandFormat, PlaneId};

/// Per-use input transform profile governing hoisted activation quantization / packing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InputTransformProfileV2 {
    PreQuantizeActI8Symmetric,
    PreQuantizeActI8Affine,
    PreQuantizeActFp4E2M1,
    PackDenseFragment,
}

/// Typed key identifying one per-use input transform attached to a contraction operand.
///
/// Sharing a hoisted quantized activation buffer (e.g., `PreQuantizeActI8` across
/// paired `gate_weight` & `up_weight` sibling contractions) is legal **only** when
/// `(profile, source_view, source_version, group_size)` match identically and
/// `group_size > 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InputTransformKey {
    pub profile: InputTransformProfileV2,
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
                InputTransformProfileV2::PreQuantizeActI8Symmetric,
                InputTransformProfileV2::PreQuantizeActI8Symmetric
            ) | (
                InputTransformProfileV2::PreQuantizeActI8Affine,
                InputTransformProfileV2::PreQuantizeActI8Affine
            ) | (
                InputTransformProfileV2::PreQuantizeActFp4E2M1,
                InputTransformProfileV2::PreQuantizeActFp4E2M1
            ) | (
                InputTransformProfileV2::PackDenseFragment,
                InputTransformProfileV2::PackDenseFragment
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

/// Minimum achievable relative RMS quantization noise floor for `target`.
fn narrowing_min_rel_rms(target: NarrowingTarget) -> f64 {
    match target {
        NarrowingTarget::F16 | NarrowingTarget::Tf32 => 2.5e-4,
        NarrowingTarget::Bf16 => 1.6e-3,
        NarrowingTarget::I8 => 2.0e-3,
        NarrowingTarget::Fp4 => 5.0e-2,
    }
}

fn check_bound_admits_narrowing(
    bound: seismic_lang::precision::PrecisionBound,
    target: NarrowingTarget,
) -> Result<(), NarrowingRejectReason> {
    use seismic_lang::precision::PrecisionBound;
    if bound.is_exact() {
        return Err(NarrowingRejectReason::ObservableContractExact);
    }
    match bound {
        PrecisionBound::Exact => Err(NarrowingRejectReason::ObservableContractExact),
        PrecisionBound::RelativeRms(limit) => {
            if limit.get() < narrowing_min_rel_rms(target) {
                Err(NarrowingRejectReason::ToleranceTooTight)
            } else {
                Ok(())
            }
        }
        PrecisionBound::FidelityMargin { margin_bits, .. } => {
            // Margin >= 24 bits exceeds f32 significand precision — effectively exact.
            if margin_bits.get() >= 24.0 {
                Err(NarrowingRejectReason::ToleranceTooTight)
            } else {
                Ok(())
            }
        }
    }
}

/// Returns `true` when `exact_floors` pins the entire entry or `observable` to `exact`.
pub fn is_exact_floor_active(
    exact_floors: &ExactFloorSet,
    site_exact_floor: bool,
    observable: Option<&ObservableTarget>,
) -> bool {
    if exact_floors.whole_entry || site_exact_floor {
        return true;
    }
    if let Some(target) = observable {
        return exact_floors.exact_targets.contains(target);
    }
    false
}

/// Returns `true` when `(src, target)` represents a lossless identity conversion.
const fn is_lossless_narrowing(src: DType, target: NarrowingTarget) -> bool {
    matches!(
        (src, target),
        (DType::F16, NarrowingTarget::F16) | (DType::BF16, NarrowingTarget::Bf16)
    )
}

/// Verify legality of operand narrowing (`f32 -> bf16/f16/tf32/i8/fp4`, etc.)
/// against the unified v2 precision rule:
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

    if is_exact_floor_active(exact_floors, site_exact_floor, observable) {
        return Err(NarrowingRejectReason::ExactFloorActive);
    }

    if precision.is_exact() {
        return Err(NarrowingRejectReason::CallerContractExact);
    }

    match observable {
        Some(obs) => {
            let bounds = precision.effective_bounds_for(obs, provenance);
            for bound in bounds {
                check_bound_admits_narrowing(bound, target)?;
            }
        }
        None => {
            // Fail closed when observable is unspecified: reject if ANY observable
            // or the contract default is exact, or if the contract's global/default
            // bound is stricter than the narrowing format's noise floor.
            if precision.has_any_exact_observable() {
                return Err(NarrowingRejectReason::ObservableContractExact);
            }
            match precision {
                PrecisionContract::Exact => {
                    return Err(NarrowingRejectReason::CallerContractExact);
                }
                PrecisionContract::RelativeRms(limit) => {
                    check_bound_admits_narrowing(
                        seismic_lang::precision::PrecisionBound::RelativeRms(*limit),
                        target,
                    )?;
                }
                PrecisionContract::FidelityMargin {
                    margin_bits,
                    floor_rms,
                } => {
                    check_bound_admits_narrowing(
                        seismic_lang::precision::PrecisionBound::FidelityMargin {
                            margin_bits: *margin_bits,
                            floor_rms: *floor_rms,
                        },
                        target,
                    )?;
                }
                PrecisionContract::PerObservable {
                    default,
                    per_observable,
                } => {
                    check_bound_admits_narrowing(*default, target)?;
                    for bounds in per_observable.values() {
                        for &b in bounds.as_slice() {
                            check_bound_admits_narrowing(b, target)?;
                        }
                    }
                }
            }
        }
    }

    Ok(NarrowingDecision::AdmittedLossy {
        src: src_dtype,
        target,
    })
}

/// Map `seismic_lang::v2::QuantPlaneRole` directly to `seismic_operand::PlaneId`.
#[inline]
pub const fn map_quant_plane_role(role: QuantPlaneRole) -> PlaneId {
    match role {
        QuantPlaneRole::CodeLow => PlaneId::CodeLow,
        QuantPlaneRole::CodeHigh => PlaneId::CodeHigh,
        QuantPlaneRole::Scale => PlaneId::Scale,
        QuantPlaneRole::Bias => PlaneId::Bias,
    }
}

/// Descriptor for one physical plane of a v2 operand view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperandPlaneDescriptorV2 {
    pub plane: PlaneId,
    pub repr: Option<RepresentationId>,
    pub scalar_dtype: Option<DType>,
    pub elems_per_unit: u32,
    pub resolved_format: Option<OperandFormat>,
}

/// Storage vs pure computed `LazyTable` backing for a v2 operand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OperandBackingV2 {
    Storage {
        slab_addressed: bool,
        record_addressed: bool,
        aux_plane_count: usize,
    },
    LazyTable(LazyTableDesc),
}

/// Tractable layout summary extracted directly from `seismic_lang::v2::TractableLayout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TractableLayoutSummaryV2 {
    pub leaf_mode_count: usize,
    pub is_hierarchical: bool,
    pub is_canonical_contiguous: bool,
    pub min_origin_align_bytes: u32,
}

impl TractableLayoutSummaryV2 {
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

/// Direct operand layout descriptor derived from `seismic_lang::v2::ViewType`
/// (`TractableLayout`, `WriteGranularity`, `MultiPlaneQuant`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewLayoutDescriptorV2 {
    pub layout: Option<TractableLayoutSummaryV2>,
    pub granularity: WriteGranularity,
    pub backing: OperandBackingV2,
    pub planes: Vec<OperandPlaneDescriptorV2>,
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
pub enum ViewOperandErrorV2 {
    ZeroDataWordGranularity,
    ZeroScaleBlockGranularity,
    EmptyMultiPlaneQuant { name: String },
    StorageViewMissingLayout,
    LazyTableHasPhysicalLayout,
}

fn refined_storage_dtype(ty: &RefinedIndexTy) -> DType {
    match ty {
        RefinedIndexTy::Index { storage, .. }
        | RefinedIndexTy::Range { storage, .. }
        | RefinedIndexTy::OptIndex { storage, .. } => *storage,
        RefinedIndexTy::NicheEnum(e) => e.storage,
    }
}

fn derive_max_vector_load_bytes(
    layout: Option<&TractableLayoutSummaryV2>,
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

/// Map a `seismic_lang::v2::ViewType` directly to [`ViewLayoutDescriptorV2`].
pub fn map_view_type_to_operand(view: &ViewType) -> Result<ViewLayoutDescriptorV2, ViewOperandErrorV2> {
    if view.granularity.data_word_elems == 0 || view.granularity.data_word_bytes == 0 {
        return Err(ViewOperandErrorV2::ZeroDataWordGranularity);
    }
    if view.granularity.scale_block_elems == Some(0) || view.granularity.scale_block_bytes == Some(0)
    {
        return Err(ViewOperandErrorV2::ZeroScaleBlockGranularity);
    }

    let backing = match &view.backing {
        ViewBacking::Storage(StorageBacking {
            slab,
            record_addressed,
            aux_plane_params,
            ..
        }) => {
            if view.layout.is_none() {
                return Err(ViewOperandErrorV2::StorageViewMissingLayout);
            }
            OperandBackingV2::Storage {
                slab_addressed: slab.is_some(),
                record_addressed: *record_addressed,
                aux_plane_count: aux_plane_params.len(),
            }
        }
        ViewBacking::LazyTable(desc) => {
            if view.layout.is_some() {
                return Err(ViewOperandErrorV2::LazyTableHasPhysicalLayout);
            }
            OperandBackingV2::LazyTable(desc.clone())
        }
    };

    let layout = view
        .layout
        .as_ref()
        .map(TractableLayoutSummaryV2::from_layout);

    let (planes, decoded_dtype, factored_accum) = match &view.elem {
        ViewElem::Scalar(dtype) => (
            vec![OperandPlaneDescriptorV2 {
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
            let storage = refined_storage_dtype(refined);
            (
                vec![OperandPlaneDescriptorV2 {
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
                vec![OperandPlaneDescriptorV2 {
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
                return Err(ViewOperandErrorV2::EmptyMultiPlaneQuant { name: name.clone() });
            }
            let mapped = quant_planes
                .iter()
                .map(|p| OperandPlaneDescriptorV2 {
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

    Ok(ViewLayoutDescriptorV2 {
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
    use seismic_lang::v2::{
        LazyTableKind, MultiPlaneQuant, QuantPlaneDesc, QuantPlaneRole, ViewDomain,
    };

    #[test]
    fn can_share_input_transform_enforces_all_four_fields() {
        let base = InputTransformKey {
            profile: InputTransformProfileV2::PreQuantizeActI8Symmetric,
            source_view: 7,
            source_version: 3,
            group_size: 32,
        };
        assert!(can_share_input_transform(&base, &base));

        // Different profile -> cannot share.
        let diff_profile = InputTransformKey {
            profile: InputTransformProfileV2::PreQuantizeActI8Affine,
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
        // Standard + no exact floor admits f32 -> bf16 / i8 / fp4.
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
        assert!(check_lossy_narrowing_legality(
            DType::F32,
            NarrowingTarget::Fp4,
            &std_contract,
            &empty_floors,
            false,
            Some(&ret),
            &provenance,
        )
        .is_ok());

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
    fn maps_multi_plane_quant_and_lazy_table_views_directly() {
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

        let lazy_view = ViewType {
            domain: ViewDomain::Rectangular(vec![d_n]),
            layout: None,
            elem: ViewElem::Scalar(DType::F32),
            granularity: WriteGranularity {
                data_word_elems: 1,
                data_word_bytes: 4,
                scale_block_elems: None,
                scale_block_bytes: None,
                packed_axis: None,
            },
            backing: ViewBacking::LazyTable(LazyTableDesc {
                table_id: 1,
                name: "rope_cos".into(),
                kind: LazyTableKind::PureFormula,
            }),
        };
        let lazy_desc = map_view_type_to_operand(&lazy_view).unwrap();
        assert!(lazy_desc.layout.is_none());
        assert!(matches!(lazy_desc.backing, OperandBackingV2::LazyTable(_)));
    }
}
