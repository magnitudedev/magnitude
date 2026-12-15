//! Unified 4-part Operand Model (`operand-optimization.md` §9) and
//! target-driven recipe derivation (`derive_recipes`).

use crate::format::{CodeSemantics, OperandFormat, ScaleLayout};
use crate::layout::LinearLayoutF2;
use seismic_lang::registry::{Layout, RepresentationKind, RowPlaneContent};
use seismic_lang::types::DType;

/// Packed half-precision register carrier for vector FMA / SWAR decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum PackedFloat {
    F16x2,
    BF16x2,
}

/// Narrow code type decoded by native hardware unpack instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum NarrowCode {
    E2M1,
    E4M3,
    U4,
    S4,
    U2,
    S8,
}

/// Identifies which operand slot of a [`MatrixAtomSpec`] (`atom.a` vs `atom.b`)
/// a recipe is being derived for.
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    serde::Serialize,
    serde::Deserialize,
)]
pub enum MatrixOperandRole {
    /// Left-hand operand (`atom.a`, typically activations).
    LhsA,
    /// Right-hand operand (`atom.b`, typically weights).
    RhsB,
}

impl MatrixOperandRole {
    /// Return the exact [`MatrixElem`] required by `atom` for this operand role.
    pub const fn atom_elem(self, atom: &MatrixAtomSpec) -> MatrixElem {
        match self {
            Self::LhsA => atom.a,
            Self::RhsB => atom.b,
        }
    }
}

/// How stored bits reach a multiplier (`operand-optimization.md` §9).
///
/// Crucially, `DirectNative(MatrixElem::NvFp4)` feeds stored packed words + scale
/// bytes straight to `mma.sync` — decoding to `f32` and requantizing is unrepresentable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum OperandView {
    /// Stored packed bytes + block scales passed directly to native MMA / dp4a.
    DirectNative(MatrixElem),
    /// In-register SWAR magic-bias fabrication (`lop3.b32` + `0x6400`/`0x5400`/`0x4300` + `hfma2`).
    SwarPacked {
        bits: u8,
        magic_bias: u32,
        target: PackedFloat,
        needs_prmt: bool,
    },
    /// Native narrow unpack instruction (e.g. Blackwell `cvt.rn.f16x2.e2m1x2`).
    NativeUnpack { from: NarrowCode, to: PackedFloat },
    /// Exact integer scaling into signed 8-bit matrix operands (e.g. NVFP4
    /// `E2M1 × 2 = {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12} -> i8` with `code_multiplier = 2`,
    /// folding `(1 / code_multiplier) * scale_w * scale_x` once per group).
    ExactSignedI8 { code_multiplier: u8 },
    /// Quantize dense activations dynamically using the selected weight group's
    /// extent. Unlike exact recoding of stored weights, this needs lossy admission.
    QuantizeActivationI8,
    /// Quantize F16 A on the fly into E2M1 with one UE4M3 scale per
    /// 16 values. The source has no stored codes or scale plane.
    QuantizeActivationNvFp4,
    /// Multi-lane float-container value packing (e.g. Apple M1–M4 `G2` 2-lane prefill).
    PackedLanes { lanes: u8, carrier: DType },
    /// Scalar decoded value (admitted only for non-hot elementwise or `Exact` mode).
    ScalarDecoded(DType),
}

impl OperandView {
    /// Return the exact [`MatrixElem`] produced by this operand view, if any.
    pub const fn produced_matrix_elem(&self) -> Option<MatrixElem> {
        match self {
            Self::DirectNative(elem) => Some(*elem),
            Self::SwarPacked {
                target: PackedFloat::F16x2,
                ..
            }
            | Self::NativeUnpack {
                to: PackedFloat::F16x2,
                ..
            } => Some(MatrixElem::F16),
            Self::SwarPacked {
                target: PackedFloat::BF16x2,
                ..
            }
            | Self::NativeUnpack {
                to: PackedFloat::BF16x2,
                ..
            } => Some(MatrixElem::BF16),
            Self::QuantizeActivationNvFp4 => Some(MatrixElem::NvFp4),
            Self::ExactSignedI8 { .. } | Self::QuantizeActivationI8 => Some(MatrixElem::S8),
            Self::PackedLanes { carrier, .. } | Self::ScalarDecoded(carrier) => match carrier {
                DType::F16 => Some(MatrixElem::F16),
                DType::BF16 => Some(MatrixElem::BF16),
                DType::F32 => Some(MatrixElem::F32),
                DType::I32 => Some(MatrixElem::S32),
                DType::U32 => Some(MatrixElem::U32),
                DType::Bool | DType::U64 => None,
            },
        }
    }
}

/// Exact integer mapping for 4-bit E2M1 nibble multiplied by 2:
/// `E2M1(nibble) * 2 ∈ {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12} ⊂ i8` (zero quantization loss).
pub const fn e2m1_nibble_to_exact_i8_x2(nibble: u8) -> i8 {
    let mag: i8 = match nibble & 0x7 {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5 => 6,
        6 => 8,
        _ => 12,
    };
    if (nibble & 0x8) != 0 {
        -mag
    } else {
        mag
    }
}

/// Block-scale fold policy: applies scale/min once per group, never per element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct GroupFold {
    pub group_elems: u32,
    pub has_min_bias: bool,
    pub has_external_tensor_scale: bool,
}

/// Where operand decode executes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum DecodePlacement {
    InRegister,
    SharedTile,
    ProducerWarp,
}

/// Per-plane alignment proof unifying origin, row stride, pitch, group, slab,
/// and lane contiguity guarantees for vectorized loads and staging.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct PlaneAlignProof {
    pub origin_align_bytes: u32,
    pub row_stride_align_bytes: u32,
    pub pitch_align_bytes: u32,
    pub group_align_bytes: u32,
    pub slab_align_bytes: u32,
    pub lane_contiguous: bool,
}

/// Hardware staging mechanism used to deliver a loaded plane fragment to compute lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum StagingMode {
    DirectLaneRegister,
    SubgroupBroadcast,
    SubgroupExchange,
    SmemTile { align_bytes: u32 },
}

/// One enumerated legal vector load width candidate and its staging cost.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VectorWidthCandidate {
    pub width_elems: u8,
    pub width_bytes: u8,
    pub legal_tail: bool,
    pub staging: StagingMode,
    pub estimated_cost_ns: f32,
}

/// Machine-readable physical codec & scale descriptor for one operand plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PlaneCodecKind {
    Dense(DType),
    PackedCodes { bits: u8 },
    GridCodes { bits: u8 },
    BlockFactors { bytes_per_group: u16 },
    InterleavedPacket { bytes_per_block: u32, elems_per_block: u32 },
    KvAffineCodes { code_bits: u8, group_elems: u32 },
    KvAffineCoeffs { coeff_dtype: DType, coeffs_per_group: u8 },
    ReadoutTop { p_planes: u8 },
    ReadoutBit3,
    ReadoutScales,
    ReadoutFeatures,
}

impl PlaneCodecKind {
    /// Deterministic human-readable summary derived strictly from the typed codec.
    pub fn display_desc(self) -> String {
        match self {
            Self::Dense(dt) => format!("dense:{dt:?}"),
            Self::PackedCodes { bits } => format!("packed_codes:{bits}b"),
            Self::GridCodes { bits } => format!("grid_codes:{bits}b"),
            Self::BlockFactors { bytes_per_group } => format!("block_factors:{bytes_per_group}B"),
            Self::InterleavedPacket {
                bytes_per_block,
                elems_per_block,
            } => format!("interleaved_packet:{bytes_per_block}B/{elems_per_block}e"),
            Self::KvAffineCodes {
                code_bits,
                group_elems,
            } => format!("kv_affine_codes:u{code_bits}_g{group_elems}"),
            Self::KvAffineCoeffs {
                coeff_dtype,
                coeffs_per_group,
            } => format!("kv_affine_coeffs:{coeffs_per_group}x{coeff_dtype:?}"),
            Self::ReadoutTop { p_planes } => format!("readout:top_P{p_planes}"),
            Self::ReadoutBit3 => "readout:bit3".to_string(),
            Self::ReadoutScales => "readout:scales_f16".to_string(),
            Self::ReadoutFeatures => "readout:features_f16".to_string(),
        }
    }
}

/// Machine-readable destination register / tile layout for one operand plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PlaneDestLayout {
    LaneRegisterOrMmaTile,
    Mma16FragmentRegister,
    RowTileRegister,
    GroupScaleRegister,
    InterleavedPacketRegister,
    DirectKvLaneRegs,
    DirectKvGroupCoeffReg,
    SubgroupSmemKvTile,
    SubgroupBroadcastCoeff,
    ReadoutGroupRegister,
}

impl PlaneDestLayout {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LaneRegisterOrMmaTile => "lane_register_or_mma_tile",
            Self::Mma16FragmentRegister => "mma16_fragment_register",
            Self::RowTileRegister => "row_tile_register",
            Self::GroupScaleRegister => "group_scale_register",
            Self::InterleavedPacketRegister => "interleaved_packet_register",
            Self::DirectKvLaneRegs => "direct_kv_lane_regs",
            Self::DirectKvGroupCoeffReg => "direct_kv_group_coeff_reg",
            Self::SubgroupSmemKvTile => "subgroup_smem_kv_tile",
            Self::SubgroupBroadcastCoeff => "subgroup_broadcast_coeff",
            Self::ReadoutGroupRegister => "readout_group_register",
        }
    }
}

/// Machine-readable numerical rounding point along a plane's decode/consume path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum RoundingPoint {
    StorageToF32Exact(DType),
    StorageToF32Lossy(DType),
    CodeDecodeToF32 { bits: u8 },
    ScaleUe4m3ToF32,
    ScaleE8m0ToF32,
    ScaleFoldF32(DType),
    BiasFoldF32(DType),
    SuperScaleFoldF32,
    SuperMinBiasFoldF32,
    KvCodeToF32 { code_bits: u8 },
    KvScaleFoldF32(DType),
    KvBiasFoldF32(DType),
    ReadoutTopReconstructF32,
    ReadoutBit3DeltaF32,
}

impl RoundingPoint {
    pub fn display_desc(self) -> String {
        match self {
            Self::StorageToF32Exact(dt) => format!("storage_{dt:?}_to_f32_exact"),
            Self::StorageToF32Lossy(dt) => format!("storage_{dt:?}_to_f32"),
            Self::CodeDecodeToF32 { bits } => format!("code_decode_{bits}b_to_f32"),
            Self::ScaleUe4m3ToF32 => "scale_ue4m3_to_f32".to_string(),
            Self::ScaleE8m0ToF32 => "scale_e8m0_to_f32".to_string(),
            Self::ScaleFoldF32(dt) => format!("scale_{dt:?}_fold_f32"),
            Self::BiasFoldF32(dt) => format!("bias_{dt:?}_fold_f32"),
            Self::SuperScaleFoldF32 => "super_scale_fold_f32".to_string(),
            Self::SuperMinBiasFoldF32 => "super_min_bias_fold_f32".to_string(),
            Self::KvCodeToF32 { code_bits } => format!("kv_code_u{code_bits}_to_f32"),
            Self::KvScaleFoldF32(dt) => format!("kv_scale_{dt:?}_fold_f32"),
            Self::KvBiasFoldF32(dt) => format!("kv_bias_{dt:?}_fold_f32"),
            Self::ReadoutTopReconstructF32 => "bitplane_top_reconstruct_f32".to_string(),
            Self::ReadoutBit3DeltaF32 => "bitplane_bit3_delta_f32".to_string(),
        }
    }
}

/// Machine-readable selected per-plane execution plan, separated from the
/// enumerated candidate set on [`PlaneAccessRecipe`].
///
/// `BindRequirement`s are derived strictly from a [`SelectedPlanePlan`] (never
/// from `vector_candidates.first()` independently of chosen staging).
#[derive(Clone, Debug, PartialEq)]
pub struct SelectedPlanePlan {
    pub plane_index: u8,
    pub codec: PlaneCodecKind,
    pub dest_layout: PlaneDestLayout,
    pub rounding: Vec<RoundingPoint>,
    pub per_access_live_bound: crate::address::LiveByteBound,
    pub align_proofs: PlaneAlignProof,
    pub selected_candidate: VectorWidthCandidate,
    /// Optional advisory cost hint; final pricing is owned by the joint physical planner.
    pub advisory_cost_ns: Option<f32>,
}

/// Single-owner per-plane access recipe carrying addressing, live byte window,
/// alignment proofs, machine-readable codec/dest/rounding metadata, and
/// enumerated vector width / staging candidates.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct PlaneAccessRecipe {
    pub plane_index: u8,
    pub address_plan: crate::PhysicalAddressPlan,
    pub live_byte_window: (u64, u64),
    pub per_access_live_bound: crate::address::LiveByteBound,
    pub align_proofs: PlaneAlignProof,
    pub codec: PlaneCodecKind,
    pub dest_layout: PlaneDestLayout,
    pub rounding: Vec<RoundingPoint>,
    #[serde(skip)]
    pub codec_scale_desc: String,
    #[serde(skip)]
    pub dest_layout_desc: String,
    #[serde(skip)]
    pub rounding_points: Vec<String>,
    #[serde(serialize_with = "serialize_candidate_shapes")]
    pub vector_candidates: Vec<VectorWidthCandidate>,
}

// The formation key commits the ordered legal loads. Repricing and
// human-readable descriptions cannot change these instructions.
fn serialize_candidate_shapes<S: serde::Serializer>(
    candidates: &[VectorWidthCandidate],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(candidates.iter().map(|VectorWidthCandidate {
        width_elems, width_bytes, legal_tail, staging, estimated_cost_ns: _,
    }| (width_elems, width_bytes, legal_tail, staging)))
}

impl PlaneAccessRecipe {
    /// Select a concrete [`SelectedPlanePlan`] from `self.vector_candidates`,
    /// optionally constrained to a specific [`StagingMode`] chosen by the joint planner.
    ///
    /// Returns `None` when no legal candidate matches (e.g. zero-byte window or
    /// narrow sub-atom live window requiring an explicit masked tail).
    pub fn select_plan(&self, required_staging: Option<StagingMode>) -> Option<SelectedPlanePlan> {
        self.select_plan_up_to(required_staging, u32::MAX)
    }

    /// A scalar access can use a narrower physical transaction but cannot
    /// acquire a vector-width precondition from a different implementation.
    pub fn select_plan_up_to(
        &self,
        required_staging: Option<StagingMode>,
        max_bytes: u32,
    ) -> Option<SelectedPlanePlan> {
        let chosen = self.vector_candidates.iter().find(|candidate| {
            u32::from(candidate.width_bytes) <= max_bytes
                && required_staging.is_none_or(|staging| candidate.staging == staging)
        }).copied()?;
        Some(SelectedPlanePlan {
            plane_index: self.plane_index,
            codec: self.codec,
            dest_layout: self.dest_layout,
            rounding: self.rounding.clone(),
            per_access_live_bound: self.per_access_live_bound,
            align_proofs: self.align_proofs,
            selected_candidate: chosen,
            advisory_cost_ns: Some(chosen.estimated_cost_ns),
        })
    }
}

/// Bind-time physical or runtime proof required before an [`ExecutableOperandRecipe`]
/// may be bound into a live `BoundVariant`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum BindRequirement {
    /// NVFP4 UE4M3 scale bytes must have bit 7 clear (PTX `scale_vec::4X` legality vs GGML `0xff`).
    NvFp4ScaleBit7Clear,
    /// Zero-copy UMA buffer alignment (e.g. Apple Silicon 16,384-byte VM page).
    AlignedPageBytes(u32),
    /// Narrowing / half-staging permitted by source use-edge rights (note:
    /// `attention.seismic:218–223` refuses narrowing when `AB == 1`).
    MlaHalfStagingAllowed,
    /// Apple M1–M4 `G2` float-container packing certified partner-lane bounds.
    G2CertifiedPartnerBounds,
    /// Vulkan cooperative-matrix subgroup/scope capability active.
    VulkanCoopMatScope { subgroup_size: u32 },
    /// CPU ARM SME2 streaming state active on executing worker.
    CpuSme2StreamingActive,
    /// Tensor storage must have canonical row-major contiguous strides
    /// (required when a rank-3 dense activation is flattened into a flat 2D
    /// contraction walk so strided/sliced runtime views fail closed).
    ContiguousLayout,
    /// Decoded quantized weights are proven at bind/load time to stay within
    /// finite IEEE-754 F16 range (`max_block_scale * max_code_abs + max_bias <= 65504.0`).
    DecodedWeightFitsF16,
    /// Ring-slot physical view layout proof enforced at runtime bind (direct &
    /// graph): discharges canonical contiguous layout, origin byte alignment
    /// (`byte_offset % align_bytes == 0`), and minimum byte length (`>= min_bytes`)
    /// on the actual bound view for every `RingSlotRef` / `PortBinding::Awaited` tensor.
    RingSlotLayout {
        align_bytes: u32,
        contiguous: bool,
        min_bytes: u64,
    },
    /// Per-plane stride byte alignment required for vectorized loads.
    AlignedStride {
        plane_index: u8,
        align_bytes: u32,
    },
}

/// Single-owner executable operand recipe derived from `(OperandFormat, TargetCapabilities)`
/// — unifying load, unpack/view, group fold, optional MMA tuple, and bind-time
/// proof requirements so `seismic-schedule` cannot attach an incompatible scale
/// or unverified MMA tuple to a kernel.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct ExecutableOperandRecipe {
    format: OperandFormat,
    view: OperandView,
    fold: Option<GroupFold>,
    placement: DecodePlacement,
    mma: Option<MatrixAtomSpec>,
    matrix_atom_contract: Option<MatrixAtomContract>,
    tile_layout: Option<LinearLayoutF2>,
    bind_requirements: Vec<BindRequirement>,
    exact_legal: bool,
    pub plane_recipes: Vec<PlaneAccessRecipe>,
}

impl ExecutableOperandRecipe {
    /// Construct a verified operand recipe, automatically attaching mandatory
    /// physical bind requirements (e.g. `NvFp4ScaleBit7Clear` for NVFP4 MMA,
    /// `G2CertifiedPartnerBounds` for `PackedLanes`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        format: OperandFormat,
        view: OperandView,
        fold: Option<GroupFold>,
        placement: DecodePlacement,
        mma: Option<MatrixAtomSpec>,
        tile_layout: Option<LinearLayoutF2>,
        mut bind_requirements: Vec<BindRequirement>,
        exact_legal: bool,
    ) -> Result<Self, String> {
        if let Some(ref spec) = mma {
            if exact_legal {
                return Err("hardware MMA recipe cannot be marked exact_legal".to_string());
            }
            let view_elem = view.produced_matrix_elem();
            if let Some(ve) = view_elem {
                if ve != spec.a && ve != spec.b {
                    return Err(format!(
                        "recipe view {view:?} produces {ve:?}, which matches neither atom.a ({:?}) nor atom.b ({:?})",
                        spec.a, spec.b
                    ));
                }
            }
            let atom_has_block_scaled = spec.a.is_block_scaled() || spec.b.is_block_scaled();
            if atom_has_block_scaled && !spec.is_block_scaled() {
                return Err(format!(
                    "block-scaled MMA operand ({:?}, {:?}) requires block_scaled scale_support",
                    spec.a, spec.b
                ));
            }
            if !atom_has_block_scaled && spec.is_block_scaled() {
                return Err(format!(
                    "block_scaled MMA requires a block-scaled operand element, got ({:?}, {:?})",
                    spec.a, spec.b
                ));
            }
            if let Some(elem) = view_elem.filter(|e| {
                e.is_block_scaled() && matches!(view, OperandView::DirectNative(_))
            }) {
                let reqs = format.block_scale_mma_requirements(elem).ok_or_else(|| {
                    format!(
                        "format '{}' ({:?}) is not block-scaled {elem:?} MMA compatible",
                        format.name(),
                        format.repr()
                    )
                })?;
                for req in reqs {
                    if !bind_requirements.contains(&req) {
                        bind_requirements.push(req);
                    }
                }
            }
        }
        if view == OperandView::QuantizeActivationNvFp4
            && !mma.as_ref().is_some_and(|m| online_nvfp4_input(&format, m))
        {
            return Err("online NVFP4 requires F16 A and a matching E2M1/UE4M3 atom".into());
        }
        if view == OperandView::QuantizeActivationI8 {
            let dot = match mma.as_ref() {
                Some(m) => m.a == MatrixElem::S8 && m.b == MatrixElem::S8 && m.acc == MatrixElem::S32,
                None => placement == DecodePlacement::InRegister,
            };
            if exact_legal || !dot || !matches!(format.kind(),
                RepresentationKind::Dense(DType::F16 | DType::BF16 | DType::F32))
            {
                return Err("activation quantization needs non-exact dense float input and signed dot products".into());
            }
        }
        if let OperandView::ExactSignedI8 { code_multiplier } = view {
            if code_multiplier == 0 {
                return Err("OperandView::ExactSignedI8 requires code_multiplier > 0".to_string());
            }
        }
        if matches!(view, OperandView::PackedLanes { .. })
            && !bind_requirements.contains(&BindRequirement::G2CertifiedPartnerBounds)
        {
            bind_requirements.push(BindRequirement::G2CertifiedPartnerBounds);
        }
        Ok(Self {
            format,
            view,
            fold,
            placement,
            mma,
            matrix_atom_contract: None,
            tile_layout,
            bind_requirements,
            exact_legal,
            plane_recipes: Vec::new(),
        })
    }

    pub fn format(&self) -> &OperandFormat {
        &self.format
    }
    pub fn view(&self) -> OperandView {
        self.view
    }
    pub fn fold(&self) -> Option<GroupFold> {
        self.fold
    }
    pub fn placement(&self) -> DecodePlacement {
        self.placement
    }
    pub fn mma(&self) -> Option<&MatrixAtomSpec> {
        self.mma.as_ref()
    }
    pub fn matrix_atom_contract(&self) -> Option<&MatrixAtomContract> {
        self.matrix_atom_contract.as_ref()
    }
    pub fn with_matrix_atom_contract(mut self, contract: MatrixAtomContract) -> Self {
        self.matrix_atom_contract = Some(contract);
        self
    }
    pub fn tile_layout(&self) -> Option<&LinearLayoutF2> {
        self.tile_layout.as_ref()
    }
    pub fn bind_requirements(&self) -> &[BindRequirement] {
        &self.bind_requirements
    }

    /// A direct native loader constrains the global tile origin. Staged
    /// and converted operands read a local tile. The row pitch is an
    /// independent constraint on the physical axis selected by the provider.
    pub fn direct_global_origin_alignment(
        &self,
        role: MatrixOperandRole,
        direct_global: bool,
    ) -> Option<u32> {
        if !direct_global || !matches!(self.view, OperandView::DirectNative(_)) {
            return None;
        }
        let contract = self.matrix_atom_contract().expect("selected matrix loader");
        let alignment = match role {
            MatrixOperandRole::LhsA => contract.loader_a.min_align_bytes,
            MatrixOperandRole::RhsB => contract.loader_b.min_align_bytes,
        };
        (alignment > MatrixAtomSpec::elem_min_bytes(role.atom_elem(&contract.atom)))
            .then_some(alignment)
    }

    pub fn exact_legal(&self) -> bool {
        self.exact_legal
    }
    pub fn plane_recipes(&self) -> &[PlaneAccessRecipe] {
        &self.plane_recipes
    }

    /// Attach a deduplicated bind-time requirement onto this recipe.
    pub fn add_bind_requirement(&mut self, req: BindRequirement) {
        if !self.bind_requirements.contains(&req) {
            self.bind_requirements.push(req);
        }
    }

    /// Builder helper attaching pre-synthesized [`PlaneAccessRecipe`]s onto this recipe.
    pub fn with_plane_recipes(mut self, recipes: Vec<PlaneAccessRecipe>) -> Self {
        self.plane_recipes = recipes;
        self
    }

    /// Builder helper attaching synthesized [`PlaneAccessRecipe`]s AND deriving
    /// [`BindRequirement`]s strictly from the caller's chosen [`SelectedPlanePlan`]s.
    pub fn with_selected_planes(
        mut self,
        recipes: Vec<PlaneAccessRecipe>,
        selected: &[SelectedPlanePlan],
    ) -> Self {
        for req in derive_bind_requirements_for_selected_plans(selected) {
            self.add_bind_requirement(req);
        }
        self.plane_recipes = recipes;
        self
    }

    /// Builder helper synthesizing and attaching [`PlaneAccessRecipe`]s via the
    /// single-owner [`synthesize_plane_access_recipes`] authority, selecting each
    /// plane's default candidate and recording the [`BindRequirement`]s for those
    /// selected plans.
    pub fn with_synthesized_planes(
        self,
        spec: &OperandFamilySpec,
        ctx: &PlaneSynthesisContext,
    ) -> Self {
        let recipes = synthesize_plane_access_recipes(spec, ctx);
        let selected: Vec<SelectedPlanePlan> =
            recipes.iter().filter_map(|r| r.select_plan(None)).collect();
        self.with_selected_planes(recipes, &selected)
    }

    /// Derive the single-owner, checked 64-bit symbolic [`crate::PhysicalAddressPlan`]
    /// for this recipe's operand format.
    pub fn physical_address_plan(&self) -> Result<crate::PhysicalAddressPlan, String> {
        self.format.physical_address_plan()
    }
}

/// Kind of progressive readout plane synthesized by [`synthesize_plane_access_recipes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ReadoutPlaneKind {
    /// Top bit-planes `[V, G, P+1]` of `u32` (`P=3` -> 16B `uint4`, `P=1` -> 8B `uint2`).
    Top { p_planes: u8 },
    /// Middle refinement bit-plane `[V, G]` of `u32` (4B).
    Bit3,
    /// Per-group `f16` scales `[V, G]` (2B).
    Scales,
    /// Input features `[O, D]` of `f16` (16B `uint4` / `half8`).
    Features,
}

/// Physical geometry of one progressive readout plane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadoutPlaneSpec {
    pub kind: ReadoutPlaneKind,
    /// Number of rows (`V` for `top`/`bit3`/`scales`, `O` for `features`).
    pub rows: Option<u64>,
    /// Number of 32-element groups `G = D / 32` (for `top`/`bit3`/`scales`)
    /// or inner feature dimension `D` (for `features`).
    pub inner_groups_or_dim: u64,
    /// Optional explicit element strides ordered outermost-to-innermost
    /// (e.g. `Some(vec![5 * G, 5, 1])` for padded `top`). `None` uses canonical
    /// tightly-packed contiguous strides.
    pub element_strides: Option<Vec<u64>>,
}

/// Unified operand family input for [`synthesize_plane_access_recipes`].
///
/// Covers all three operand families identically through one single-owner authority:
/// 1. Dense & quantized contraction weights (`f16`, `bf16`, `f32`, `q8g32s`, `q4k`/`q5k`/`q6k`,
///    `nvfp4g16`, `mxfp4g32`, etc.)
/// 2. KV-cache planes (dense `f16`/`bf16`/`f32` and multi-plane `AffineK8` / `AffineV4`)
/// 3. Progressive readout planes (`top`, `bit3`, `scales`, `features`)
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OperandFamilySpec {
    Contraction {
        format: OperandFormat,
        static_n: Option<u64>,
        static_k: Option<u64>,
    },
    KvCache {
        format: OperandFormat,
        /// Exact row width, if known. A tile cap does not prove row
        /// alignment, lane divisibility or a per-row live byte window.
        head_dim: Option<u64>,
        seq_len: Option<u64>,
        subgroup_size: u32,
        /// True when each lane's channel addresses along `head_dim` are independent
        /// (no cross-lane unpack or bank-conflicting remap required).
        channel_independent: bool,
    },
    ProgressiveReadout(ReadoutPlaneSpec),
}

/// Target dialect family for plane-access synthesis and advisory pricing.
///
/// Carries zero hardware capability booleans — only the dialect family needed
/// for UMA page-alignment rules and advisory load-latency weighting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlaneDialect {
    Cuda,
    Metal,
    Vulkan,
    Cpu,
}

impl PlaneDialect {
    pub const fn from_dialect_floor(floor: crate::device_spec::DialectVersionFloor) -> Self {
        match floor {
            crate::device_spec::DialectVersionFloor::CudaPtx { .. } => Self::Cuda,
            crate::device_spec::DialectVersionFloor::MetalMsl { .. } => Self::Metal,
            crate::device_spec::DialectVersionFloor::VulkanSpirv { .. } => Self::Vulkan,
            crate::device_spec::DialectVersionFloor::CpuIsa { .. } => Self::Cpu,
        }
    }

    pub const fn from_backend(backend: BackendTarget) -> Self {
        match backend {
            BackendTarget::Cuda { .. } => Self::Cuda,
            BackendTarget::Metal { .. } => Self::Metal,
            BackendTarget::Vulkan { .. } => Self::Vulkan,
            BackendTarget::Cpu { .. } => Self::Cpu,
        }
    }
}

/// Physical binding & target context passed to [`synthesize_plane_access_recipes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaneSynthesisContext {
    pub dialect: PlaneDialect,
    /// Proven base allocation alignment in bytes (e.g. 16, 256, 16384; or 1 when unproven).
    pub origin_align_bytes: u32,
    /// Byte offset from the base allocation (`0` for unoffset views; non-zero reduces alignment).
    pub origin_byte_offset: u64,
    /// Proven slab / page alignment in bytes (e.g. 16384 for UMA Metal, 256 for CUDA).
    pub slab_align_bytes: u32,
    /// Optional explicit live byte span override.
    pub live_bytes_override: Option<u64>,
}

impl PlaneSynthesisContext {
    /// Construct a [`PlaneSynthesisContext`] directly from a validated
    /// [`crate::device_spec::DeviceSpec`] and a proven base alignment in bytes.
    ///
    /// Uses `device.dialect_floor()` and `device.limits().min_buffer_alignment_bytes`
    /// directly — never synthesizes a mirror [`BackendTarget`] and never assumes
    /// 16-byte alignment when `base_align_bytes` is unproven (`0` or `1`).
    pub fn from_device_spec(
        device: &crate::device_spec::DeviceSpec,
        base_align_bytes: u32,
    ) -> Self {
        let dialect = PlaneDialect::from_dialect_floor(device.dialect_floor());
        let default_slab = match dialect {
            PlaneDialect::Metal => 16_384,
            PlaneDialect::Cuda | PlaneDialect::Vulkan => 256,
            PlaneDialect::Cpu => 64,
        };
        let min_buf_align = device.limits().min_buffer_alignment_bytes;
        let slab_align_bytes = if min_buf_align > 0 {
            min_buf_align
        } else {
            default_slab
        };
        let origin_align_bytes =
            crate::address::pow2_alignment_u32(u64::from(base_align_bytes.max(1)), 1);
        Self {
            dialect,
            origin_align_bytes,
            origin_byte_offset: 0,
            slab_align_bytes,
            live_bytes_override: None,
        }
    }

    /// Canonical 16B-aligned context for `backend` with zero origin offset.
    pub fn aligned_16b(backend: BackendTarget) -> Self {
        let dialect = PlaneDialect::from_backend(backend);
        let slab_align_bytes = match dialect {
            PlaneDialect::Metal => 16_384,
            PlaneDialect::Cuda | PlaneDialect::Vulkan => 256,
            PlaneDialect::Cpu => 64,
        };
        Self {
            dialect,
            origin_align_bytes: 16,
            origin_byte_offset: 0,
            slab_align_bytes,
            live_bytes_override: None,
        }
    }
}

/// Internal normalized per-plane specification produced by all three families
/// before running the single shared candidate-enumeration & advisory-cost builder.
struct NormalizedPlaneDesc {
    plane_index: u8,
    address_plan: crate::PhysicalAddressPlan,
    live_byte_window: (u64, u64),
    per_access_live_bound: crate::address::LiveByteBound,
    align_proofs: PlaneAlignProof,
    atom_bytes: u8,
    bits_per_elem: u16,
    natural_max_width_bytes: u8,
    is_blocked_stride: bool,
    allow_direct_lane_register: bool,
    allow_subgroup_broadcast: bool,
    allow_subgroup_exchange: bool,
    smem_tile_align_bytes: u32,
    codec: PlaneCodecKind,
    dest_layout: PlaneDestLayout,
    rounding: Vec<RoundingPoint>,
}

/// Advisory per-candidate latency estimate (ns); the joint physical planner owns
/// final cost pricing and candidate selection.
fn advisory_candidate_cost_ns(
    dialect: PlaneDialect,
    width_bytes: u8,
    staging: StagingMode,
) -> f32 {
    let base_ns: f32 = match dialect {
        PlaneDialect::Cuda => 4.0,
        PlaneDialect::Metal => 4.5,
        PlaneDialect::Vulkan => 5.0,
        PlaneDialect::Cpu => 3.5,
    };
    let width_factor = 16.0 / f32::from(width_bytes.max(1));
    let staging_overhead = match staging {
        StagingMode::DirectLaneRegister => 0.0,
        StagingMode::SubgroupBroadcast => 0.75,
        StagingMode::SubgroupExchange => 1.5,
        StagingMode::SmemTile { .. } => 3.5,
    };
    base_ns * (0.65 + 0.35 * width_factor) + staging_overhead
}

fn build_plane_access_recipe(
    norm: NormalizedPlaneDesc,
    dialect: PlaneDialect,
) -> PlaneAccessRecipe {
    let legal_widths = crate::address::legal_vector_widths_bytes(
        &norm.align_proofs,
        norm.atom_bytes,
        norm.natural_max_width_bytes,
        norm.is_blocked_stride,
        norm.per_access_live_bound,
    );

    let mut vector_candidates = Vec::new();
    for (width_bytes, legal_tail) in legal_widths {
        let total_bits = u32::from(width_bytes) * 8;
        let bits_per_elem = u32::from(norm.bits_per_elem.max(1));
        let width_elems = (total_bits / bits_per_elem).clamp(1, u32::from(u8::MAX)) as u8;

        if norm.allow_direct_lane_register {
            let staging = StagingMode::DirectLaneRegister;
            vector_candidates.push(VectorWidthCandidate {
                width_elems,
                width_bytes,
                legal_tail,
                staging,
                estimated_cost_ns: advisory_candidate_cost_ns(dialect, width_bytes, staging),
            });
        }
        if norm.allow_subgroup_broadcast {
            let staging = StagingMode::SubgroupBroadcast;
            vector_candidates.push(VectorWidthCandidate {
                width_elems,
                width_bytes,
                legal_tail,
                staging,
                estimated_cost_ns: advisory_candidate_cost_ns(dialect, width_bytes, staging),
            });
        }
        if norm.allow_subgroup_exchange {
            let staging = StagingMode::SubgroupExchange;
            vector_candidates.push(VectorWidthCandidate {
                width_elems,
                width_bytes,
                legal_tail,
                staging,
                estimated_cost_ns: advisory_candidate_cost_ns(dialect, width_bytes, staging),
            });
        }
        let smem = StagingMode::SmemTile {
            align_bytes: norm.smem_tile_align_bytes.max(u32::from(width_bytes)),
        };
        vector_candidates.push(VectorWidthCandidate {
            width_elems,
            width_bytes,
            legal_tail,
            staging: smem,
            estimated_cost_ns: advisory_candidate_cost_ns(dialect, width_bytes, smem),
        });
    }

    // Deterministic order: lowest advisory cost first, then widest vector width.
    vector_candidates.sort_by(|a, b| {
        a.estimated_cost_ns
            .total_cmp(&b.estimated_cost_ns)
            .then_with(|| b.width_bytes.cmp(&a.width_bytes))
    });

    let codec_scale_desc = norm.codec.display_desc();
    let dest_layout_desc = norm.dest_layout.as_str().to_string();
    let rounding_points = norm.rounding.iter().map(|r| r.display_desc()).collect();

    PlaneAccessRecipe {
        plane_index: norm.plane_index,
        address_plan: norm.address_plan,
        live_byte_window: norm.live_byte_window,
        per_access_live_bound: norm.per_access_live_bound,
        align_proofs: norm.align_proofs,
        codec: norm.codec,
        dest_layout: norm.dest_layout,
        rounding: norm.rounding,
        codec_scale_desc,
        dest_layout_desc,
        rounding_points,
        vector_candidates,
    }
}

fn contraction_rounding_points(format: &OperandFormat) -> Vec<RoundingPoint> {
    match format.kind() {
        RepresentationKind::Dense(DType::F32) => Vec::new(),
        RepresentationKind::Dense(DType::F16) => vec![RoundingPoint::StorageToF32Exact(DType::F16)],
        RepresentationKind::Dense(DType::BF16) => {
            vec![RoundingPoint::StorageToF32Exact(DType::BF16)]
        }
        RepresentationKind::Dense(dt) => vec![RoundingPoint::StorageToF32Lossy(*dt)],
        _ => {
            let mut pts = Vec::new();
            if let Some(p) = format.planes() {
                let bits = p.low_bits_width.saturating_add(p.high_bits_width);
                pts.push(RoundingPoint::CodeDecodeToF32 { bits });
                match p.scale_layout {
                    ScaleLayout::DirectUe4m3 { .. } => pts.push(RoundingPoint::ScaleUe4m3ToF32),
                    ScaleLayout::DirectE8m0 { .. } => pts.push(RoundingPoint::ScaleE8m0ToF32),
                    ScaleLayout::DirectF16 { bias_offset, .. } => {
                        pts.push(RoundingPoint::ScaleFoldF32(DType::F16));
                        if bias_offset.is_some() {
                            pts.push(RoundingPoint::BiasFoldF32(DType::F16));
                        }
                    }
                    ScaleLayout::DirectBf16 { bias_offset, .. } => {
                        pts.push(RoundingPoint::ScaleFoldF32(DType::BF16));
                        if bias_offset.is_some() {
                            pts.push(RoundingPoint::BiasFoldF32(DType::BF16));
                        }
                    }
                    ScaleLayout::DirectF32 { bias_offset, .. } => {
                        pts.push(RoundingPoint::ScaleFoldF32(DType::F32));
                        if bias_offset.is_some() {
                            pts.push(RoundingPoint::BiasFoldF32(DType::F32));
                        }
                    }
                    ScaleLayout::SuperF16Packed4ScaleMin { .. }
                    | ScaleLayout::SuperF16Packed6ScaleMin { .. }
                    | ScaleLayout::HierarchicalPacked {
                        bias_factor_offset: Some(_),
                        ..
                    } => {
                        pts.push(RoundingPoint::SuperScaleFoldF32);
                        pts.push(RoundingPoint::SuperMinBiasFoldF32);
                    }
                    ScaleLayout::SuperF16Packed6Offset32 { .. }
                    | ScaleLayout::SuperF16SignedI8 { .. }
                    | ScaleLayout::HierarchicalPacked {
                        bias_factor_offset: None,
                        ..
                    } => {
                        pts.push(RoundingPoint::SuperScaleFoldF32);
                    }
                }
            }
            pts
        }
    }
}

fn normalize_contraction_planes(
    format: &OperandFormat,
    static_n: Option<u64>,
    static_k: Option<u64>,
    ctx: &PlaneSynthesisContext,
) -> Vec<NormalizedPlaneDesc> {
    let plan = format
        .physical_address_plan()
        .unwrap_or_else(|e| panic!("valid OperandFormat '{}' must build PhysicalAddressPlan: {e}", format.name()));
    let rounding = contraction_rounding_points(format);

    match format.kind() {
        RepresentationKind::Dense(dtype) => {
            let elem_bytes = crate::format::dense_dtype_bytes(*dtype) as u8;
            let (align_proofs, live_byte_window, per_access_live_bound) = plan
                .prove_plane_access(
                    0,
                    static_n,
                    static_k,
                    ctx.origin_align_bytes,
                    ctx.origin_byte_offset,
                    None,
                    ctx.slab_align_bytes,
                    true,
                    ctx.live_bytes_override,
                )
                .expect("dense plane 0 proof");
            vec![NormalizedPlaneDesc {
                plane_index: 0,
                address_plan: plan,
                live_byte_window,
                per_access_live_bound,
                align_proofs,
                atom_bytes: elem_bytes,
                bits_per_elem: u16::from(elem_bytes) * 8,
                natural_max_width_bytes: 16,
                is_blocked_stride: false,
                allow_direct_lane_register: true,
                allow_subgroup_broadcast: false,
                allow_subgroup_exchange: false,
                smem_tile_align_bytes: 16,
                codec: PlaneCodecKind::Dense(*dtype),
                dest_layout: PlaneDestLayout::LaneRegisterOrMmaTile,
                rounding,
            }]
        }
        RepresentationKind::PackedRows(rl) => {
            let mut out = Vec::with_capacity(rl.planes.len());
            for (idx, plane) in rl.planes.iter().enumerate() {
                let (align_proofs, live_byte_window, per_access_live_bound) = plan
                    .prove_plane_access(
                        idx,
                        static_n,
                        static_k,
                        ctx.origin_align_bytes,
                        ctx.origin_byte_offset,
                        None,
                        ctx.slab_align_bytes,
                        true,
                        ctx.live_bytes_override,
                    )
                    .expect("PackedRows plane proof");
                let (atom_bytes, bits_per_elem, max_w, is_scale_plane, codec) = match &plane.content
                {
                    RowPlaneContent::Codes { bits, .. } => {
                        let atom = if rl.layout == Layout::Mma16 { 4 } else { 1 };
                        let b8 = (*bits).min(u32::from(u8::MAX)) as u8;
                        (
                            atom,
                            u16::from(b8),
                            16u8,
                            false,
                            PlaneCodecKind::PackedCodes { bits: b8 },
                        )
                    }
                    RowPlaneContent::Grids { bits, .. }
                    | RowPlaneContent::GridHigh { bits, .. } => {
                        let b8 = (*bits).min(u32::from(u8::MAX)) as u8;
                        (
                            1u8,
                            u16::from(b8),
                            16u8,
                            false,
                            PlaneCodecKind::GridCodes { bits: b8 },
                        )
                    }
                    RowPlaneContent::Groups { .. }
                    | RowPlaneContent::TileFactors { .. }
                    | RowPlaneContent::Records { .. } => {
                        let bpg = plane.bytes_per_group.max(1);
                        let atom = crate::address::pow2_alignment_u32(u64::from(bpg), 1).min(4) as u8;
                        let max_w = (bpg.next_power_of_two()).min(16) as u8;
                        (
                            atom,
                            u16::from(atom) * 8,
                            max_w.max(atom),
                            true,
                            PlaneCodecKind::BlockFactors {
                                bytes_per_group: bpg.min(u32::from(u16::MAX)) as u16,
                            },
                        )
                    }
                };
                out.push(NormalizedPlaneDesc {
                    plane_index: idx as u8,
                    address_plan: plan.clone(),
                    live_byte_window,
                    per_access_live_bound,
                    align_proofs,
                    atom_bytes,
                    bits_per_elem,
                    natural_max_width_bytes: max_w,
                    is_blocked_stride: is_scale_plane,
                    allow_direct_lane_register: true,
                    allow_subgroup_broadcast: is_scale_plane,
                    allow_subgroup_exchange: false,
                    smem_tile_align_bytes: 16,
                    codec,
                    dest_layout: if is_scale_plane {
                        PlaneDestLayout::GroupScaleRegister
                    } else if rl.layout == Layout::Mma16 {
                        PlaneDestLayout::Mma16FragmentRegister
                    } else {
                        PlaneDestLayout::RowTileRegister
                    },
                    rounding: rounding.clone(),
                });
            }
            out
        }
        RepresentationKind::External(ext) if ext.planes.is_some() => {
            let planes_meta = ext.planes.as_ref().expect("checked is_some");
            let mut out = Vec::with_capacity(2);
            for idx in 0..2usize {
                let (align_proofs, live_byte_window, per_access_live_bound) = plan
                    .prove_plane_access(
                        idx,
                        static_n,
                        static_k,
                        ctx.origin_align_bytes,
                        ctx.origin_byte_offset,
                        None,
                        ctx.slab_align_bytes,
                        true,
                        ctx.live_bytes_override,
                    )
                    .expect("ExternalGrid plane proof");
                let is_scale = idx == 1;
                let (atom_bytes, bits_per_elem, max_w, codec) = if is_scale {
                    let sb = u8::try_from(planes_meta.scale_bytes.clamp(1, 4)).unwrap_or(4);
                    (
                        sb,
                        u16::from(sb) * 8,
                        sb.max(4).min(16),
                        PlaneCodecKind::BlockFactors {
                            bytes_per_group: u16::from(sb),
                        },
                    )
                } else {
                    (1u8, 8u16, 16u8, PlaneCodecKind::PackedCodes { bits: 8 })
                };
                out.push(NormalizedPlaneDesc {
                    plane_index: idx as u8,
                    address_plan: plan.clone(),
                    live_byte_window,
                    per_access_live_bound,
                    align_proofs,
                    atom_bytes,
                    bits_per_elem,
                    natural_max_width_bytes: max_w,
                    is_blocked_stride: true,
                    allow_direct_lane_register: true,
                    allow_subgroup_broadcast: is_scale,
                    allow_subgroup_exchange: false,
                    smem_tile_align_bytes: 16,
                    codec,
                    dest_layout: if is_scale {
                        PlaneDestLayout::GroupScaleRegister
                    } else {
                        PlaneDestLayout::RowTileRegister
                    },
                    rounding: rounding.clone(),
                });
            }
            out
        }
        RepresentationKind::Packed(_) | RepresentationKind::External(_) => {
            let (align_proofs, live_byte_window, per_access_live_bound) = plan
                .prove_plane_access(
                    0,
                    static_n,
                    static_k,
                    ctx.origin_align_bytes,
                    ctx.origin_byte_offset,
                    None,
                    ctx.slab_align_bytes,
                    true,
                    ctx.live_bytes_override,
                )
                .expect("interleaved packet plane proof");
            let total_bits = format
                .planes()
                .map_or(8u16, |p| u16::from(p.low_bits_width + p.high_bits_width).max(1));
            vec![NormalizedPlaneDesc {
                plane_index: 0,
                address_plan: plan,
                live_byte_window,
                per_access_live_bound,
                align_proofs,
                atom_bytes: 1,
                bits_per_elem: total_bits,
                natural_max_width_bytes: 16,
                is_blocked_stride: true,
                allow_direct_lane_register: true,
                allow_subgroup_broadcast: false,
                allow_subgroup_exchange: false,
                smem_tile_align_bytes: 16,
                codec: PlaneCodecKind::InterleavedPacket {
                    bytes_per_block: format.bytes_per_block(),
                    elems_per_block: format.elems_per_block(),
                },
                dest_layout: PlaneDestLayout::InterleavedPacketRegister,
                rounding,
            }]
        }
    }
}

fn normalize_kv_cache_planes(
    format: &OperandFormat,
    head_dim: Option<u64>,
    seq_len: Option<u64>,
    subgroup_size: u32,
    channel_independent: bool,
    ctx: &PlaneSynthesisContext,
) -> Vec<NormalizedPlaneDesc> {
    let sg = u64::from(subgroup_size.max(1));

    // Multi-plane SoA KV codecs (`AffineK8`, `AffineV4`) resolved directly from registry.
    if let Some(proj) = seismic_lang::registry::multi_plane_projection(format.repr()) {
        let group_elems = u64::from(proj.group.max(1));
        let word_bytes = crate::format::dense_dtype_bytes(proj.word_dtype) as u64;
        let coeff_scalar_bytes = crate::format::dense_dtype_bytes(proj.coeff_dtype) as u64;
        let coeff_record_bytes = u64::from(proj.coeffs_per_group)
            .checked_mul(coeff_scalar_bytes)
            .expect("KV coeff record byte size overflow");

        let direct_lane_legal = channel_independent
            && head_dim.is_some_and(|w| w > 0 && w % group_elems == 0)
            && (sg % group_elems == 0 || group_elems % sg == 0);

        let code_words_per_row =
            head_dim.map(|w| w.div_ceil(u64::from(proj.elems_per_word.max(1))));
        let code_plan = crate::PhysicalAddressPlan::from_representation_kind(
            &RepresentationKind::Dense(proj.word_dtype),
        )
        .expect("u32 code plane plan");
        let (code_align, code_window, code_bound) = code_plan
            .prove_plane_access(
                0,
                seq_len,
                code_words_per_row,
                ctx.origin_align_bytes,
                ctx.origin_byte_offset,
                None,
                ctx.slab_align_bytes,
                direct_lane_legal,
                ctx.live_bytes_override,
            )
            .expect("KV code plane proof");

        let coeff_plan = crate::PhysicalAddressPlan::from_representation_kind(
            &RepresentationKind::Dense(DType::U32),
        )
        .expect("coeff plane plan");
        let coeff_words_per_row = head_dim.map(|w| {
            w.div_ceil(group_elems)
                .checked_mul(coeff_record_bytes)
                .expect("KV coeff row bytes overflow")
                .div_ceil(4)
        });
        let (coeff_align, coeff_window, coeff_bound) = coeff_plan
            .prove_plane_access(
                0,
                seq_len,
                coeff_words_per_row,
                ctx.origin_align_bytes,
                ctx.origin_byte_offset,
                None,
                ctx.slab_align_bytes,
                true,
                None,
            )
            .expect("KV coeff plane proof");

        let mut rounding = vec![
            RoundingPoint::KvCodeToF32 {
                code_bits: proj.code_bits as u8,
            },
            RoundingPoint::KvScaleFoldF32(proj.coeff_dtype),
        ];
        if proj.bias_slot.is_some() {
            rounding.push(RoundingPoint::KvBiasFoldF32(proj.coeff_dtype));
        }

        let code_plane = NormalizedPlaneDesc {
            plane_index: 0,
            address_plan: code_plan,
            live_byte_window: code_window,
            per_access_live_bound: code_bound,
            align_proofs: code_align,
            atom_bytes: word_bytes.min(4) as u8,
            bits_per_elem: proj.code_bits as u16,
            natural_max_width_bytes: 16,
            is_blocked_stride: false,
            allow_direct_lane_register: direct_lane_legal,
            allow_subgroup_broadcast: false,
            allow_subgroup_exchange: !direct_lane_legal,
            smem_tile_align_bytes: 16,
            codec: PlaneCodecKind::KvAffineCodes {
                code_bits: proj.code_bits as u8,
                group_elems: proj.group,
            },
            dest_layout: if direct_lane_legal {
                PlaneDestLayout::DirectKvLaneRegs
            } else {
                PlaneDestLayout::SubgroupSmemKvTile
            },
            rounding: rounding.clone(),
        };

        let coeff_plane = NormalizedPlaneDesc {
            plane_index: 1,
            address_plan: coeff_plan,
            live_byte_window: coeff_window,
            per_access_live_bound: coeff_bound,
            align_proofs: coeff_align,
            atom_bytes: coeff_record_bytes.min(4) as u8,
            bits_per_elem: (coeff_record_bytes * 8).min(u64::from(u16::MAX)) as u16,
            natural_max_width_bytes: coeff_record_bytes.min(16) as u8,
            is_blocked_stride: false,
            allow_direct_lane_register: direct_lane_legal,
            allow_subgroup_broadcast: true,
            allow_subgroup_exchange: false,
            smem_tile_align_bytes: 16,
            codec: PlaneCodecKind::KvAffineCoeffs {
                coeff_dtype: proj.coeff_dtype,
                coeffs_per_group: proj.coeffs_per_group as u8,
            },
            dest_layout: if direct_lane_legal {
                PlaneDestLayout::DirectKvGroupCoeffReg
            } else {
                PlaneDestLayout::SubgroupBroadcastCoeff
            },
            rounding,
        };

        return vec![code_plane, coeff_plane];
    }

    // Dense KV cache (`f16`, `bf16`, `f32`).
    let plan = format
        .physical_address_plan()
        .unwrap_or_else(|e| panic!("dense KV format '{}' must build PhysicalAddressPlan: {e}", format.name()));
    let (dtype, elem_bytes) = match format.kind() {
        RepresentationKind::Dense(dt) => (*dt, crate::format::dense_dtype_bytes(*dt) as u8),
        _ => (DType::F16, 2),
    };
    let direct_lane_legal =
        channel_independent && head_dim.is_some_and(|w| w > 0 && (w % sg == 0 || sg % w == 0));
    let (align_proofs, live_byte_window, per_access_live_bound) = plan
        .prove_plane_access(
            0,
            seq_len,
            head_dim,
            ctx.origin_align_bytes,
            ctx.origin_byte_offset,
            None,
            ctx.slab_align_bytes,
            direct_lane_legal,
            ctx.live_bytes_override,
        )
        .expect("dense KV plane proof");

    vec![NormalizedPlaneDesc {
        plane_index: 0,
        address_plan: plan,
        live_byte_window,
        per_access_live_bound,
        align_proofs,
        atom_bytes: elem_bytes,
        bits_per_elem: u16::from(elem_bytes) * 8,
        natural_max_width_bytes: 16,
        is_blocked_stride: false,
        allow_direct_lane_register: direct_lane_legal,
        allow_subgroup_broadcast: false,
        allow_subgroup_exchange: !direct_lane_legal,
        smem_tile_align_bytes: 16,
        codec: PlaneCodecKind::Dense(dtype),
        dest_layout: if direct_lane_legal {
            PlaneDestLayout::DirectKvLaneRegs
        } else {
            PlaneDestLayout::SubgroupSmemKvTile
        },
        rounding: contraction_rounding_points(format),
    }]
}

fn normalize_readout_plane(
    spec: &ReadoutPlaneSpec,
    ctx: &PlaneSynthesisContext,
) -> Vec<NormalizedPlaneDesc> {
    let (dtype, atom_bytes, group_elems, natural_max_w, codec, rounding) = match spec.kind {
        ReadoutPlaneKind::Top { p_planes } => {
            let words_per_group = u64::from(p_planes) + 1;
            let group_bytes = (words_per_group * 4).min(16) as u8;
            (
                DType::U32,
                4u8,
                words_per_group,
                group_bytes,
                PlaneCodecKind::ReadoutTop { p_planes },
                vec![RoundingPoint::ReadoutTopReconstructF32],
            )
        }
        ReadoutPlaneKind::Bit3 => (
            DType::U32,
            4u8,
            1u64,
            4u8,
            PlaneCodecKind::ReadoutBit3,
            vec![RoundingPoint::ReadoutBit3DeltaF32],
        ),
        ReadoutPlaneKind::Scales => (
            DType::F16,
            2u8,
            1u64,
            2u8,
            PlaneCodecKind::ReadoutScales,
            vec![RoundingPoint::StorageToF32Exact(DType::F16)],
        ),
        ReadoutPlaneKind::Features => (
            DType::F16,
            2u8,
            1u64,
            16u8,
            PlaneCodecKind::ReadoutFeatures,
            vec![RoundingPoint::StorageToF32Exact(DType::F16)],
        ),
    };

    let elem_bytes = u64::from(atom_bytes);
    let inner_elems = spec
        .inner_groups_or_dim
        .checked_mul(group_elems)
        .expect("readout inner_elems u64 overflow");
    let canonical_row_payload_bytes = inner_elems
        .checked_mul(elem_bytes)
        .expect("readout row payload bytes u64 overflow");
    let canonical_group_payload_bytes = group_elems
        .checked_mul(elem_bytes)
        .expect("readout group payload bytes u64 overflow");

    let plan = crate::PhysicalAddressPlan::from_representation_kind(&RepresentationKind::Dense(
        dtype,
    ))
    .expect("readout plane PhysicalAddressPlan");

    let (lane_contiguous, row_stride_bytes, pitch_bytes, group_stride_bytes, is_blocked) =
        if let Some(strides) = &spec.element_strides {
            let innermost = strides.last().copied().unwrap_or(1);
            let contiguous_inner = innermost == 1;
            let (grp_stride, row_stride, outer_pitch) = match (spec.kind, strides.as_slice()) {
                (ReadoutPlaneKind::Top { .. }, [s_row, s_grp, _s_word]) => {
                    let g_b = s_grp
                        .checked_mul(elem_bytes)
                        .expect("readout group stride overflow");
                    let r_b = s_row
                        .checked_mul(elem_bytes)
                        .expect("readout row stride overflow");
                    let pitch_gcd = crate::gcd_u64(g_b, r_b);
                    (g_b, r_b, pitch_gcd)
                }
                (_, [s_row, _s_inner]) => {
                    let r_b = s_row
                        .checked_mul(elem_bytes)
                        .expect("readout row stride overflow");
                    (canonical_group_payload_bytes, r_b, r_b)
                }
                (_, [s_only]) => {
                    let b = s_only
                        .checked_mul(elem_bytes)
                        .expect("readout 1D stride overflow");
                    (b, b, b)
                }
                _ => {
                    let r_b = strides
                        .first()
                        .copied()
                        .unwrap_or(inner_elems)
                        .checked_mul(elem_bytes)
                        .expect("readout outer stride overflow");
                    let g_b = strides
                        .get(strides.len().saturating_sub(2))
                        .copied()
                        .unwrap_or(group_elems)
                        .checked_mul(elem_bytes)
                        .expect("readout inner group stride overflow");
                    (g_b, r_b, crate::gcd_u64(g_b, r_b))
                }
            };
            (
                contiguous_inner,
                row_stride,
                outer_pitch,
                grp_stride,
                matches!(spec.kind, ReadoutPlaneKind::Top { .. }),
            )
        } else {
            let pitch_b = if matches!(spec.kind, ReadoutPlaneKind::Top { .. }) {
                crate::gcd_u64(canonical_group_payload_bytes, canonical_row_payload_bytes)
            } else {
                canonical_row_payload_bytes
            };
            (
                true,
                canonical_row_payload_bytes,
                pitch_b,
                canonical_group_payload_bytes,
                matches!(spec.kind, ReadoutPlaneKind::Top { .. }),
            )
        };

    let base_origin = crate::address::pow2_alignment_u32(u64::from(ctx.origin_align_bytes), 1);
    let eff_origin =
        base_origin.min(crate::address::pow2_alignment_u32(ctx.origin_byte_offset, base_origin));
    let align_proofs = PlaneAlignProof {
        origin_align_bytes: eff_origin,
        row_stride_align_bytes: crate::address::pow2_alignment_u32(row_stride_bytes, eff_origin),
        pitch_align_bytes: crate::address::pow2_alignment_u32(pitch_bytes, eff_origin),
        group_align_bytes: crate::address::pow2_alignment_u32(group_stride_bytes, 1),
        slab_align_bytes: crate::address::pow2_alignment_u32(u64::from(ctx.slab_align_bytes), 1),
        lane_contiguous,
    };

    // Single contiguous per-access payload:
    // - For `Top`, one group's contiguous live payload (`(P+1)*4` bytes), NEVER crossing
    //   inter-group or inter-row padding.
    // - For 2D planes (`Features`, `Bit3`, `Scales`), strictly ONE row's live payload
    //   (`canonical_row_payload_bytes`), NEVER `rows * row_stride_bytes` across padded rows!
    // - `rows == Some(0)`, `inner_groups_or_dim == 0`, or `live_bytes_override == Some(0)`
    //   all yield `LiveByteBound::Known(0)` (never conflated with `Dynamic`!).
    let single_access_payload = if matches!(spec.kind, ReadoutPlaneKind::Top { .. }) {
        if spec.inner_groups_or_dim == 0 {
            0
        } else {
            canonical_group_payload_bytes
        }
    } else {
        canonical_row_payload_bytes
    };

    let (total_span, per_access_live_bound) = if let Some(override_len) = ctx.live_bytes_override {
        let capped = override_len.min(single_access_payload);
        (override_len, crate::address::LiveByteBound::Known(capped))
    } else if spec.rows == Some(0) || spec.inner_groups_or_dim == 0 {
        (0, crate::address::LiveByteBound::Known(0))
    } else {
        let total = match spec.rows {
            Some(r) => r
                .checked_mul(row_stride_bytes)
                .expect("readout total byte span u64 overflow"),
            None => row_stride_bytes,
        };
        (
            total,
            crate::address::LiveByteBound::Known(single_access_payload),
        )
    };

    let end_byte = ctx
        .origin_byte_offset
        .checked_add(total_span)
        .expect("readout live_byte_window end u64 overflow");
    let live_byte_window = (ctx.origin_byte_offset, end_byte);

    vec![NormalizedPlaneDesc {
        plane_index: 0,
        address_plan: plan,
        live_byte_window,
        per_access_live_bound,
        align_proofs,
        atom_bytes,
        bits_per_elem: u16::from(atom_bytes) * 8,
        natural_max_width_bytes: natural_max_w,
        is_blocked_stride: is_blocked,
        allow_direct_lane_register: true,
        allow_subgroup_broadcast: matches!(
            spec.kind,
            ReadoutPlaneKind::Bit3 | ReadoutPlaneKind::Scales
        ),
        allow_subgroup_exchange: false,
        smem_tile_align_bytes: u32::from(natural_max_w.max(4)),
        codec,
        dest_layout: PlaneDestLayout::ReadoutGroupRegister,
        rounding,
    }]
}

/// Single-owner per-plane access recipe synthesizer covering:
/// 1. Dense & quantized contraction weights
/// 2. KV-cache planes (dense & `AffineK8`/`AffineV4`)
/// 3. Progressive readout planes (`top`, `bit3`, `scales`, `features`)
///
/// All three families normalize into one internal plane descriptor and share one
/// alignment proof, vector-width enumeration, staging-mode, and advisory-cost pass.
pub fn synthesize_plane_access_recipes(
    spec: &OperandFamilySpec,
    ctx: &PlaneSynthesisContext,
) -> Vec<PlaneAccessRecipe> {
    let normalized = match spec {
        OperandFamilySpec::Contraction {
            format,
            static_n,
            static_k,
        } => normalize_contraction_planes(format, *static_n, *static_k, ctx),
        OperandFamilySpec::KvCache {
            format,
            head_dim,
            seq_len,
            subgroup_size,
            channel_independent,
        } => normalize_kv_cache_planes(
            format,
            *head_dim,
            *seq_len,
            *subgroup_size,
            *channel_independent,
            ctx,
        ),
        OperandFamilySpec::ProgressiveReadout(readout) => normalize_readout_plane(readout, ctx),
    };

    normalized
        .into_iter()
        .map(|norm| build_plane_access_recipe(norm, ctx.dialect))
        .collect()
}

/// Emit all runtime [`BindRequirement`]s strictly from a slice of chosen
/// [`SelectedPlanePlan`]s (`AlignedStride`).
///
/// Global stride alignment follows the selected source vector width. SMEM
/// alignment belongs to the destination tile in the local layout.
///
/// Note: UMA zero-copy buffer mapping alignment (`AlignedPageBytes(16384)`) is a
/// backing-slab mapping property enforced at Metal buffer creation time, NOT a
/// per-operand tensor-view access alignment requirement (a legal 16 KiB-mapped
/// backing with a `+256B` subview or an internal 256B-aligned `TensorRole::Scratch`
/// sub-allocation still satisfies 16B vector load alignment).
pub fn derive_bind_requirements_for_selected_plans(
    selected: &[SelectedPlanePlan],
) -> Vec<BindRequirement> {
    let mut reqs = Vec::new();
    for plan in selected {
        let required_align = u32::from(plan.selected_candidate.width_bytes);
        if required_align > 1 {
            let req = BindRequirement::AlignedStride {
                plane_index: plan.plane_index,
                align_bytes: required_align,
            };
            if !reqs.contains(&req) {
                reqs.push(req);
            }
        }
    }
    reqs
}

/// Legal subgroup / warp / SIMD-group operation mask.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct SubgroupOps {
    pub basic: bool,
    pub vote: bool,
    pub ballot: bool,
    pub shuffle: bool,
    pub arithmetic: bool,
    pub quad: bool,
}

impl From<&seismic_lang::device::VulkanSubgroupCapabilities> for SubgroupOps {
    fn from(caps: &seismic_lang::device::VulkanSubgroupCapabilities) -> Self {
        Self {
            basic: caps.basic,
            vote: caps.vote,
            ballot: caps.ballot,
            shuffle: caps.shuffle,
            arithmetic: caps.arithmetic,
            quad: caps.quad,
        }
    }
}

impl SubgroupOps {
    pub const NONE: Self = Self {
        basic: false,
        vote: false,
        ballot: false,
        shuffle: false,
        arithmetic: false,
        quad: false,
    };

    pub const FULL: Self = Self {
        basic: true,
        vote: true,
        ballot: true,
        shuffle: true,
        arithmetic: true,
        quad: true,
    };

    /// Minimum subgroup operations required for subgroup-level reductions.
    pub const fn supports_reduction(self) -> bool {
        self.shuffle || self.arithmetic
    }
}

pub use seismic_lang::device::SubgroupContract;

/// Scalar element type participating in an enumerated hardware matrix atom.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum MatrixElem {
    F16,
    BF16,
    TF32,
    F32,
    F8E4M3,
    F8E5M2,
    S8,
    U8,
    S32,
    U32,
    NvFp4,
    MxFp4,
    MxFp8,
}

impl MatrixElem {
    /// True iff this matrix operand element is a hardware block-scaled microfloat
    /// requiring non-`None` [`MatrixAtomSpec::scale_support`] and format-verified scale planes.
    pub const fn is_block_scaled(self) -> bool {
        matches!(self, Self::NvFp4 | Self::MxFp4 | Self::MxFp8)
    }
}

/// Whether a hardware matrix atom exposes a known lane-to-element bijection or
/// an architecturally opaque cooperative fragment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum MatrixLayoutTransparency {
    /// Element-to-lane mapping is architecturally specified (e.g. explicit GF(2)
    /// fragment lane maps or CPU tile registers).
    ExplicitLaneMap,
    /// Fragment layout is architecturally opaque; element coordinates require
    /// staging or an explicit multidimensional index query, never hardcoded lane math.
    OpaqueCooperative,
}

/// Scale-factor encoding for block-scaled hardware matrix atoms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum MatrixScaleFormat {
    Ue4m3,
    Ue8m0,
}

/// Hardware block-scaling contract attached to a [`MatrixAtomSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum MatrixScaleSupport {
    #[default]
    None,
    BlockScaled {
        group_elems: u32,
        scale_vec_factor: u8,
        scale_format: MatrixScaleFormat,
    },
}

/// Execution scope that executes a single hardware matrix atom.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum MatrixAtomScope {
    /// Single thread or CPU core (e.g. tile matrix engine).
    Thread,
    /// Single subgroup / warp / SIMD-group.
    Subgroup,
    /// Multi-subgroup warpgroup (e.g. 4-warp asynchronous matrix atom).
    Warpgroup { warps: u8 },
    /// CTA or multi-CTA cluster matrix engine.
    CtaGroup { ctas: u8 },
    /// Every SIMD-group in this threadgroup owns one tile together.
    /// Distinct from both independent subgroups and partitioned warpgroups.
    Threadgroup { simdgroups: std::num::NonZeroU8 },
}

impl MatrixAtomScope {
    /// Number of threads that cooperate to execute a single matrix atom tile
    /// for a given hardware `subgroup_width`. Returns `None` when the scope's
    /// participant width is invalid (`0`) or depends on CTA/cluster size rather
    /// than subgroup width alone (`CtaGroup`).
    pub const fn participants_per_owner(self, subgroup_width: u32) -> Option<u32> {
        match self {
            Self::Thread => Some(1),
            Self::Subgroup => {
                if subgroup_width > 0 {
                    Some(subgroup_width)
                } else {
                    None
                }
            }
            Self::Warpgroup { warps } => {
                let Some(participants) = (warps as u32).checked_mul(subgroup_width) else {
                    return None;
                };
                if participants > 0 {
                    Some(participants)
                } else {
                    None
                }
            }
            Self::Threadgroup { simdgroups } => {
                let Some(participants) = (simdgroups.get() as u32).checked_mul(subgroup_width)
                else {
                    return None;
                };
                if participants > 0 {
                    Some(participants)
                } else {
                    None
                }
            }
            Self::CtaGroup { .. } => None,
        }
    }

    /// Number of independent matrix atom owners (output tiles) per CTA for
    /// `threads_per_cta` threads and hardware `subgroup_width`.
    ///
    /// Returns `None` when the CTA geometry is incompatible with this scope
    /// (zero threads, misaligned warpgroup/subgroup count, mismatched
    /// threadgroup SIMD-group count, or multi-CTA cluster `ctas != 1`).
    pub const fn owners_per_cta(self, threads_per_cta: u32, subgroup_width: u32) -> Option<u32> {
        if threads_per_cta == 0 {
            return None;
        }
        match self {
            Self::Thread => Some(threads_per_cta),
            Self::Subgroup => {
                if subgroup_width > 0 && threads_per_cta % subgroup_width == 0 {
                    Some(threads_per_cta / subgroup_width)
                } else {
                    None
                }
            }
            Self::Warpgroup { warps } => {
                let Some(participants) = self.participants_per_owner(subgroup_width) else {
                    return None;
                };
                if warps > 0 && threads_per_cta % participants == 0 {
                    Some(threads_per_cta / participants)
                } else {
                    None
                }
            }
            Self::Threadgroup { .. } => {
                let Some(participants) = self.participants_per_owner(subgroup_width) else {
                    return None;
                };
                if threads_per_cta == participants {
                    Some(1)
                } else {
                    None
                }
            }
            Self::CtaGroup { ctas } => {
                if ctas == 1 {
                    Some(1)
                } else {
                    None
                }
            }
        }
    }
}

/// Enumerated hardware matrix multiply-accumulate atom capability witness.
///
/// Covers arbitrary `(m, n, k)` geometries (`8x8x4`, `8x16x32`, `16x8x16`,
/// `16x16x16`, `32x32x32`, `64x64x16`, etc.), operand/accumulator dtypes,
/// block-scaling, layout transparency, and optional stateful mode edge index.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct MatrixAtomSpec {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a: MatrixElem,
    pub b: MatrixElem,
    pub acc: MatrixElem,
    pub scope: MatrixAtomScope,
    /// Subgroup width required by this atom when `scope == Subgroup`, if any.
    pub required_subgroup_size: Option<u32>,
    pub scale_support: MatrixScaleSupport,
    pub layout: MatrixLayoutTransparency,
    /// True when the hardware atom saturates its accumulator on overflow.
    pub saturating_accumulation: bool,
    /// Optional index into [`TargetCapabilities::execution_mode_edges`] for
    /// stateful matrix engines requiring explicit enter/exit transitions.
    pub mode_edge_index: Option<u16>,
    /// Optional explicit operand A loader realization contract (alignment, pitch,
    /// and allowed address mappings / transpose support). When `None`, defaults
    /// conservatively to `LinearOnly { transpose_supported: false }` with
    /// element-width alignment and pitch.
    #[serde(default)]
    pub loader_a: Option<MatrixOperandLoaderConstraint>,
    /// Optional explicit operand B loader realization contract. When `None`,
    /// defaults conservatively to `LinearOnly { transpose_supported: false }`
    /// with element-width alignment and pitch.
    #[serde(default)]
    pub loader_b: Option<MatrixOperandLoaderConstraint>,
}

impl MatrixAtomSpec {
    /// A width encoded in a matrix instruction must be guaranteed at launch.
    /// An unpinnable runtime range containing that width is insufficient.
    pub fn admits_subgroup(&self, contract: &SubgroupContract) -> bool {
        self.required_subgroup_size
            .is_none_or(|width| contract.supports_fixed_width(width))
    }

    /// Minimum storage element size in bytes for `elem` (rounded up to 1 byte
    /// for sub-byte formats).
    pub const fn elem_min_bytes(elem: MatrixElem) -> u32 {
        match elem {
            MatrixElem::F32 | MatrixElem::TF32 | MatrixElem::S32 | MatrixElem::U32 => 4,
            MatrixElem::F16 | MatrixElem::BF16 => 2,
            MatrixElem::F8E4M3
            | MatrixElem::F8E5M2
            | MatrixElem::S8
            | MatrixElem::U8
            | MatrixElem::MxFp8
            | MatrixElem::NvFp4
            | MatrixElem::MxFp4 => 1,
        }
    }

    /// Effective operand A loader realization contract: returns the explicitly
    /// witnessed [`Self::loader_a`] or the conservative `LinearOnly` fallback.
    pub fn effective_loader_a(&self) -> MatrixOperandLoaderConstraint {
        self.loader_a
            .clone()
            .unwrap_or_else(|| MatrixOperandLoaderConstraint::conservative_linear(self.a))
    }

    /// Effective operand B loader realization contract: returns the explicitly
    /// witnessed [`Self::loader_b`] or the conservative `LinearOnly` fallback.
    pub fn effective_loader_b(&self) -> MatrixOperandLoaderConstraint {
        self.loader_b
            .clone()
            .unwrap_or_else(|| MatrixOperandLoaderConstraint::conservative_linear(self.b))
    }

    /// True iff this hardware matrix atom uses hardware block-scaling.
    pub const fn is_block_scaled(&self) -> bool {
        !matches!(self.scale_support, MatrixScaleSupport::None)
    }

    /// Construct a non-block-scaled [`MatrixAtomSpec`] with default loader
    /// constraints, non-saturating accumulation, and no execution mode edge.
    #[allow(clippy::too_many_arguments)]
    pub const fn new_dense(
        m: u32,
        n: u32,
        k: u32,
        a: MatrixElem,
        b: MatrixElem,
        acc: MatrixElem,
        scope: MatrixAtomScope,
        required_subgroup_size: Option<u32>,
        layout: MatrixLayoutTransparency,
    ) -> Self {
        Self {
            m,
            n,
            k,
            a,
            b,
            acc,
            scope,
            required_subgroup_size,
            scale_support: MatrixScaleSupport::None,
            layout,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        }
    }

    /// Full 16-row, 64-byte AMX tile configuration shared by the native
    /// instruction probe, contraction provider and C emitter. An operand
    /// type alone cannot distinguish an AVX-512 dot from an AMX product.
    pub fn amx_input(&self, edges: &[ExecutionModeEdge]) -> Option<MatrixElem> {
        let edge = edges.get(usize::from(self.mode_edge_index?))?;
        if edge.kind != ExecutionModeKind::TileConfig
            || self.scope != MatrixAtomScope::Thread || self.required_subgroup_size.is_some()
            || self.layout != MatrixLayoutTransparency::ExplicitLaneMap
            || self.scale_support != MatrixScaleSupport::None || self.saturating_accumulation
            || self.loader_a.is_some() || self.loader_b.is_some() || self.a != self.b
        {
            return None;
        }
        match (self.m, self.n, self.k, self.a, self.acc) {
            (16, 16, 32, MatrixElem::BF16 | MatrixElem::F16, MatrixElem::F32)
            | (16, 16, 64, MatrixElem::S8, MatrixElem::S32) => Some(self.a),
            _ => None,
        }
    }

    /// Look up the associated stateful [`ExecutionModeEdge`] on `caps`, if any.
    pub fn mode_edge<'a>(&self, caps: &'a TargetCapabilities) -> Option<&'a ExecutionModeEdge> {
        self.mode_edge_index
            .and_then(|idx| caps.execution_mode_edges.get(usize::from(idx)))
    }
}

/// Allowed memory addressing / layout mapping for a matrix atom operand loader
/// (binds transpose capability directly to the address mapping rather than using
/// independent boolean bags; never inferred from `MatrixLayoutTransparency`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum MatrixAddressMapping {
    /// Contiguous linear storage (`transpose_supported` explicitly witnessed).
    LinearOnly { transpose_supported: bool },
    /// Row-major pitched matrix storage (`transpose_supported` explicitly witnessed).
    RowMajor { transpose_supported: bool },
    /// Column-major pitched matrix storage (`transpose_supported` explicitly witnessed).
    ColumnMajor { transpose_supported: bool },
    /// Hardware-swizzled or tiled shared/register fragment layout (only when
    /// explicitly witnessed by a loader realization).
    SwizzledTile,
}

/// Fragment ownership / result layout produced by a hardware matrix atom.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum MatrixFragmentResult {
    /// Explicit lane-to-coordinate bijection (e.g. PTX MMA / CPU tile registers).
    ExplicitLaneMap,
    /// Opaque cooperative fragment requiring cooperative load/store or staging.
    OpaqueCooperative,
}

/// Explicit per-operand loader realization contract for a hardware matrix atom
/// (operand load alignment, pitch multiple, and allowed address mappings).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct MatrixOperandLoaderConstraint {
    /// Minimum operand load alignment in bytes (distinct from storage buffer
    /// descriptor offset alignment).
    pub min_align_bytes: u32,
    /// Required pitch/stride multiple in bytes.
    pub pitch_multiple_bytes: u32,
    /// Explicitly witnessed memory address mappings (with transpose bound to
    /// each mapping; never invented from `MatrixLayoutTransparency`).
    pub allowed_mappings: Vec<MatrixAddressMapping>,
}

impl MatrixOperandLoaderConstraint {
    /// Conservative fallback loader contract when no richer loader realization
    /// is explicitly witnessed: `LinearOnly { transpose_supported: false }`,
    /// element-width alignment, and element-width pitch multiple.
    pub fn conservative_linear(elem: MatrixElem) -> Self {
        let elem_bytes = MatrixAtomSpec::elem_min_bytes(elem);
        Self {
            min_align_bytes: elem_bytes,
            pitch_multiple_bytes: elem_bytes,
            allowed_mappings: vec![MatrixAddressMapping::LinearOnly {
                transpose_supported: false,
            }],
        }
    }

    /// Returns `true` iff a concrete operand layout `(align_bytes, pitch_bytes, mapping)`
    /// satisfies this loader realization contract.
    pub fn admits(
        &self,
        align_bytes: u32,
        pitch_bytes: u32,
        mapping: MatrixAddressMapping,
    ) -> bool {
        let min_align = self.min_align_bytes.max(1);
        let pitch_mult = self.pitch_multiple_bytes.max(1);
        if align_bytes < min_align || align_bytes % min_align != 0 {
            return false;
        }
        if pitch_bytes == 0 || pitch_bytes % pitch_mult != 0 {
            return false;
        }
        self.allowed_mappings.iter().any(|&allowed| match (allowed, mapping) {
            (
                MatrixAddressMapping::LinearOnly {
                    transpose_supported: a_t,
                },
                MatrixAddressMapping::LinearOnly {
                    transpose_supported: req_t,
                },
            )
            | (
                MatrixAddressMapping::RowMajor {
                    transpose_supported: a_t,
                },
                MatrixAddressMapping::RowMajor {
                    transpose_supported: req_t,
                },
            )
            | (
                MatrixAddressMapping::ColumnMajor {
                    transpose_supported: a_t,
                },
                MatrixAddressMapping::ColumnMajor {
                    transpose_supported: req_t,
                },
            ) => !req_t || a_t,
            (MatrixAddressMapping::SwizzledTile, MatrixAddressMapping::SwizzledTile) => true,
            _ => false,
        })
    }
}

/// Concrete operand loader demand supplied by a contraction site when deriving
/// hardware matrix recipes from a validated [`crate::DeviceSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MatrixOperandDemand {
    pub a_align_bytes: u32,
    pub a_pitch_bytes: u32,
    pub a_mapping: MatrixAddressMapping,
    pub b_align_bytes: u32,
    pub b_pitch_bytes: u32,
    pub b_mapping: MatrixAddressMapping,
}

/// Full context-bound hardware matrix atom contract carried through recipe
/// derivation without lossy projection.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct MatrixAtomContract {
    /// Full enumerated [`MatrixAtomSpec`] (shape, dtypes, scope, subgroup,
    /// scale_support, layout, saturating_accumulation, mode_edge_index).
    pub atom: MatrixAtomSpec,
    /// Resolved legality-only execution mode requirements when `atom.mode_edge_index`
    /// is `Some(_)`, validated against `TargetCapabilities::execution_mode_edges`.
    pub mode_requirements: Option<crate::device_spec::ExecutionModeRequirements>,
    /// Loader constraints for operand A.
    pub loader_a: MatrixOperandLoaderConstraint,
    /// Loader constraints for operand B.
    pub loader_b: MatrixOperandLoaderConstraint,
    /// Result fragment transparency contract.
    pub fragment_result: MatrixFragmentResult,
}

/// Ordered narrow integer input element type for packed integer dot products.
///
/// Positional `(a_elem, b_elem)` is the sole sign authority: `(U8, I8)` and
/// `(I8, U8)` are distinct contracts (e.g. x86 `vpdpbusd`/`vpmaddubsw` takes
/// `(U8, I8)`, never `(I8, U8)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PackedIntElem {
    I4,
    U4,
    I8,
    U8,
}

impl PackedIntElem {
    pub const fn bits(self) -> u8 {
        match self {
            Self::I4 | Self::U4 => 4,
            Self::I8 | Self::U8 => 8,
        }
    }

    pub const fn is_signed(self) -> bool {
        matches!(self, Self::I4 | Self::I8)
    }

    pub const fn min_value(self) -> i32 {
        match self {
            Self::I4 => -8,
            Self::U4 => 0,
            Self::I8 => -128,
            Self::U8 => 0,
        }
    }

    pub const fn max_value(self) -> i32 {
        match self {
            Self::I4 => 7,
            Self::U4 => 15,
            Self::I8 => 127,
            Self::U8 => 255,
        }
    }

    /// Decode a raw byte as this 8-bit integer element type (`None` for 4-bit types).
    pub const fn decode_byte(self, raw: u8) -> Option<i32> {
        match self {
            Self::I8 => Some(raw as i8 as i32),
            Self::U8 => Some(raw as i32),
            Self::I4 | Self::U4 => None,
        }
    }
}

/// Ordered floating-point input element type for packed float dot products
/// (e.g. `bfdot`), structurally disjoint from integer sign modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PackedFloatElem {
    F16,
    BF16,
    F8E4M3,
    F8E5M2,
}

/// Floating-point accumulation rounding contract for packed float dots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PackedFloatRounding {
    /// IEEE-754 round-to-nearest-even per FMA / dot step.
    RoundToNearestEven,
    /// Hardware-defined fused dot accumulation rounding (e.g. ARM `bfdot`).
    FusedDotAccumulate,
}

/// Integer intermediate grouping, widening, and saturation semantics for
/// packed integer dot products with positional `(a_elem, b_elem)` sign authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct PackedIntDotSemantics {
    /// Ordered element type of operand A (sole sign authority for A).
    pub a_elem: PackedIntElem,
    /// Ordered element type of operand B (sole sign authority for B).
    pub b_elem: PackedIntElem,
    /// Number of narrow element products summed per intermediate group.
    pub intermediate_group_lanes: u8,
    /// Bit width of the intermediate group sum before widening to accumulator.
    pub intermediate_bits: u8,
    /// Whether the intermediate sum saturates on overflow.
    pub saturates_intermediate: bool,
    /// Bit width of the final integer accumulator lane.
    pub acc_bits: u8,
    /// Whether the final integer accumulator saturates on overflow.
    pub saturates_acc: bool,
}

impl PackedIntDotSemantics {
    /// Strict positional check: `(U8, I8)` matches ONLY `(U8, I8)`, never `(I8, U8)`.
    pub const fn matches_ordered_pair(&self, a: PackedIntElem, b: PackedIntElem) -> bool {
        self.a_elem as u8 == a as u8 && self.b_elem as u8 == b as u8
    }

    /// Returns `true` iff both input element types are unsigned.
    pub const fn is_unsigned_product(&self) -> bool {
        !self.a_elem.is_signed() && !self.b_elem.is_signed()
    }

    /// Exact inclusive `[min, max]` bounds for a `bits`-wide signed or unsigned integer
    /// (`1..=63`), computed in `i128` so `bits == 63` unsigned never overflows `1i64 << 63`.
    #[inline]
    const fn int_bit_bounds_i128(bits: u8, unsigned: bool) -> (i128, i128) {
        if unsigned {
            (0i128, (1i128 << bits) - 1)
        } else {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        }
    }

    /// Evaluate the exact integer dot product of equal-length byte slices `a_bytes`
    /// and `b_bytes`, decoding `a_bytes` strictly as `self.a_elem` and `b_bytes`
    /// strictly as `self.b_elem`, applying intermediate grouping/saturation and
    /// widening to `self.acc_bits`.
    pub fn eval_dot_bytes(&self, a_bytes: &[u8], b_bytes: &[u8]) -> Option<i64> {
        if a_bytes.len() != b_bytes.len()
            || self.intermediate_group_lanes == 0
            || self.intermediate_bits == 0
            || self.intermediate_bits > 63
            || self.acc_bits == 0
            || self.acc_bits > 63
        {
            return None;
        }
        let group = usize::from(self.intermediate_group_lanes);
        let unsigned = self.is_unsigned_product();
        let (inter_min, inter_max) = Self::int_bit_bounds_i128(self.intermediate_bits, unsigned);
        let (acc_min, acc_max) = Self::int_bit_bounds_i128(self.acc_bits, unsigned);

        let mut acc: i128 = 0;
        for (a_chunk, b_chunk) in a_bytes.chunks(group).zip(b_bytes.chunks(group)) {
            let mut group_sum: i128 = 0;
            for (&ab, &bb) in a_chunk.iter().zip(b_chunk.iter()) {
                let av = i128::from(self.a_elem.decode_byte(ab)?);
                let bv = i128::from(self.b_elem.decode_byte(bb)?);
                group_sum = group_sum.checked_add(av.checked_mul(bv)?)?;
            }
            if self.saturates_intermediate {
                group_sum = group_sum.clamp(inter_min, inter_max);
            }
            acc = acc.checked_add(group_sum)?;
            if self.saturates_acc {
                acc = acc.clamp(acc_min, acc_max);
            }
        }
        i64::try_from(acc).ok()
    }

    /// Structural overflow-freedom proof for static operand bounds within
    /// `(self.a_elem, self.b_elem)`.
    pub fn is_intermediate_overflow_free(
        &self,
        a_min: i32,
        a_max: i32,
        b_min: i32,
        b_max: i32,
    ) -> bool {
        if self.intermediate_group_lanes == 0
            || self.intermediate_bits == 0
            || self.intermediate_bits > 63
            || a_min > a_max
            || b_min > b_max
            || a_min < self.a_elem.min_value()
            || a_max > self.a_elem.max_value()
            || b_min < self.b_elem.min_value()
            || b_max > self.b_elem.max_value()
        {
            return false;
        }
        let corners = [
            i128::from(a_min) * i128::from(b_min),
            i128::from(a_min) * i128::from(b_max),
            i128::from(a_max) * i128::from(b_min),
            i128::from(a_max) * i128::from(b_max),
        ];
        let prod_min = corners.into_iter().min().unwrap_or(0);
        let prod_max = corners.into_iter().max().unwrap_or(0);
        let lanes = i128::from(self.intermediate_group_lanes);
        let sum_min = prod_min * lanes;
        let sum_max = prod_max * lanes;
        let (min_b, max_b) =
            Self::int_bit_bounds_i128(self.intermediate_bits, self.is_unsigned_product());
        sum_min >= min_b && sum_max <= max_b
    }
}

/// Floating-point accumulation and rounding semantics for packed float dots
/// (structurally carries zero integer sign vectors or integer saturation flags).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct PackedFloatDotSemantics {
    pub a_elem: PackedFloatElem,
    pub b_elem: PackedFloatElem,
    pub lanes_per_acc: u8,
    pub acc_bits: u8,
    pub rounding: PackedFloatRounding,
}

/// Typed arithmetic semantics of a hardware packed dot product, structurally
/// splitting integer intermediate grouping/widening/saturation from floating
/// accumulation/rounding (making BF16 + integer sign vector unrepresentable).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PackedDotSemantics {
    Integer(PackedIntDotSemantics),
    Float(PackedFloatDotSemantics),
}

/// Sign-combination mode supported by a packed integer dot-product instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PackedDotSignMode {
    /// Signed × Signed (e.g. `OpSDot`, `dp4a.s32.s32`, `sdot`, `vpdpbssd`).
    SignedSigned,
    /// Unsigned × Unsigned (e.g. `OpUDot`, `dp4a.u32.u32`, `udot`).
    UnsignedUnsigned,
    /// Signed × Unsigned or Unsigned × Signed (e.g. `OpSUDot`, `dp4a.s32.u32`,
    /// `vpmaddubsw`, `vpdpbusd`, `usdot`).
    MixedSignedness,
}

/// Hardware packed integer dot-product capability witness.
///
/// Explicitly carries `intermediate_bits`, `saturates_intermediate`, and
/// `sign_modes` so saturation and overflow laws are structural properties.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct PackedDotSpec {
    /// Number of narrow elements dotted per accumulator lane (e.g. `4` for
    /// 4×8-bit packed dot, `2` for pairwise 16-bit intermediate dot).
    pub lanes_per_acc: u8,
    /// Bit width of each packed input element (e.g. `8`).
    pub input_bits: u8,
    /// Bit width of the intermediate dot sum before widening (e.g. `16` for
    /// saturating pairwise dot, `32` for direct 32-bit dot).
    pub intermediate_bits: u8,
    /// Bit width of the final accumulator lane (e.g. `32` or `16`).
    pub acc_bits: u8,
    /// True when the intermediate sum saturates on overflow (e.g. 16-bit
    /// signed saturation in `[-32768, 32767]`).
    pub saturates_intermediate: bool,
    /// True when the final accumulator saturates on overflow.
    pub saturates_acc: bool,
    /// True when inputs are passed as packed 32-bit words without requiring
    /// native 8-bit vector types (e.g. `DotProductInput4x8BitPacked`).
    pub packed_4x8_input: bool,
    /// True when the instruction is hardware-accelerated (not driver-emulated).
    pub hardware_accelerated: bool,
    /// Supported sign combinations for this instruction.
    pub sign_modes: Vec<PackedDotSignMode>,
}

impl PackedDotSpec {
    pub fn supports_direct(&self, sign_mode: PackedDotSignMode) -> bool {
        self.hardware_accelerated
            && self.packed_4x8_input
            && self.lanes_per_acc == 4
            && self.input_bits == 8
            && self.intermediate_bits >= 32
            && self.acc_bits == 32
            && !self.saturates_intermediate
            && !self.saturates_acc
            && self.supports_sign_mode(sign_mode)
    }

    /// Returns `true` iff this dot instruction supports `mode`.
    pub fn supports_sign_mode(&self, mode: PackedDotSignMode) -> bool {
        self.sign_modes.contains(&mode)
    }

    /// Derive typed [`PackedIntDotSemantics`] for an explicit ordered pair
    /// `(a_elem, b_elem)` when this `PackedDotSpec` supports its bit width and
    /// sign combination.
    ///
    /// Positional `(a_elem, b_elem)` becomes the sole sign authority.
    pub fn ordered_int_semantics(
        &self,
        a_elem: PackedIntElem,
        b_elem: PackedIntElem,
    ) -> Option<PackedIntDotSemantics> {
        if a_elem.bits() != self.input_bits || b_elem.bits() != self.input_bits {
            return None;
        }
        let needed_mode = match (a_elem.is_signed(), b_elem.is_signed()) {
            (true, true) => PackedDotSignMode::SignedSigned,
            (false, false) => PackedDotSignMode::UnsignedUnsigned,
            (true, false) | (false, true) => PackedDotSignMode::MixedSignedness,
        };
        if !self.supports_sign_mode(needed_mode) {
            return None;
        }
        Some(PackedIntDotSemantics {
            a_elem,
            b_elem,
            intermediate_group_lanes: self.lanes_per_acc,
            intermediate_bits: self.intermediate_bits,
            saturates_intermediate: self.saturates_intermediate,
            acc_bits: self.acc_bits,
            saturates_acc: self.saturates_acc,
        })
    }

    /// Evaluate a packed integer dot product using explicit positional input types
    /// `(a_elem, b_elem)`.
    pub fn eval_ordered_dot_bytes(
        &self,
        a_elem: PackedIntElem,
        b_elem: PackedIntElem,
        a_bytes: &[u8],
        b_bytes: &[u8],
    ) -> Option<i64> {
        self.ordered_int_semantics(a_elem, b_elem)?
            .eval_dot_bytes(a_bytes, b_bytes)
    }

    /// Structural overflow/saturation proof for one packed dot step over static
    /// operand value bounds `a ∈ [a_min, a_max]`, `b ∈ [b_min, b_max]`.
    ///
    /// Returns `true` iff every sum of `lanes_per_acc` products stays strictly
    /// within the representable `intermediate_bits` domain (zero saturation and
    /// zero wraparound).
    pub fn is_intermediate_overflow_free(
        &self,
        a_min: i32,
        a_max: i32,
        b_min: i32,
        b_max: i32,
    ) -> bool {
        if self.lanes_per_acc == 0 || self.intermediate_bits == 0 || self.intermediate_bits > 63 {
            return false;
        }
        let corners = [
            i64::from(a_min) * i64::from(b_min),
            i64::from(a_min) * i64::from(b_max),
            i64::from(a_max) * i64::from(b_min),
            i64::from(a_max) * i64::from(b_max),
        ];
        let prod_min = corners.into_iter().min().unwrap_or(0);
        let prod_max = corners.into_iter().max().unwrap_or(0);
        let lanes = i64::from(self.lanes_per_acc);
        let sum_min = prod_min.saturating_mul(lanes);
        let sum_max = prod_max.saturating_mul(lanes);
        let unsigned_only = self.sign_modes.len() == 1
            && self.sign_modes[0] == PackedDotSignMode::UnsignedUnsigned
            && a_min >= 0
            && b_min >= 0;
        if unsigned_only {
            let max_u = (1i64 << self.intermediate_bits) - 1;
            sum_min >= 0 && sum_max <= max_u
        } else {
            let min_s = -(1i64 << (self.intermediate_bits - 1));
            let max_s = (1i64 << (self.intermediate_bits - 1)) - 1;
            sum_min >= min_s && sum_max <= max_s
        }
    }
}

/// Independence of floating-point execution-mode controls across bit widths
/// (`VkShaderFloatControlsIndependence` in Vulkan 1.2 / `VK_KHR_shader_float_controls`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum FloatControlsIndependence {
    /// All bit widths that specify the execution mode must agree.
    #[default]
    None,
    /// 32-bit float may differ from 16-bit/64-bit, which must agree with each other.
    Bits32Only,
    /// 16-bit, 32-bit, and 64-bit floats may each specify the execution mode independently.
    All,
}

/// Per-width IEEE-754 floating-point execution-mode witnesses (for `f16`, `f32`, or `f64`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct FloatWidthControlCapabilities {
    #[serde(default)]
    pub denorm_preserve: bool,
    #[serde(default)]
    pub denorm_flush_to_zero: bool,
    #[serde(default)]
    pub signed_zero_inf_nan_preserve: bool,
    #[serde(default)]
    pub rounding_mode_rte: bool,
    #[serde(default)]
    pub rounding_mode_rtz: bool,
}

/// Requested denorm execution mode for one float bit width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum FloatDenormMode {
    Preserve,
    FlushToZero,
}

/// Requested rounding execution mode for one float bit width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum FloatRoundingMode {
    Rte,
    Rtz,
}

/// Per-width float-control capability witnesses plus joint cross-width independence
/// matching `VkPhysicalDeviceFloatControlsProperties`.
///
/// Prevents SPIR-V codegen from emitting illegal or trapping `RoundingModeRTE` /
/// `DenormPreserve` combinations across widths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct FloatControlCapabilities {
    #[serde(default)]
    pub f16: FloatWidthControlCapabilities,
    #[serde(default)]
    pub f32: FloatWidthControlCapabilities,
    #[serde(default)]
    pub f64: FloatWidthControlCapabilities,
    #[serde(default)]
    pub denorm_behavior_independence: FloatControlsIndependence,
    #[serde(default)]
    pub rounding_mode_independence: FloatControlsIndependence,
}

impl FloatControlCapabilities {
    /// Returns `true` iff the requested per-width denorm execution modes are
    /// individually supported AND jointly legal under `denorm_behavior_independence`.
    pub const fn supports_denorm_modes(
        &self,
        f16: Option<FloatDenormMode>,
        f32: Option<FloatDenormMode>,
        f64: Option<FloatDenormMode>,
    ) -> bool {
        const fn ok_width(
            caps: FloatWidthControlCapabilities,
            mode: Option<FloatDenormMode>,
        ) -> bool {
            match mode {
                None => true,
                Some(FloatDenormMode::Preserve) => caps.denorm_preserve,
                Some(FloatDenormMode::FlushToZero) => caps.denorm_flush_to_zero,
            }
        }
        const fn eq_opt(a: Option<FloatDenormMode>, b: Option<FloatDenormMode>) -> bool {
            !matches!(
                (a, b),
                (
                    Some(FloatDenormMode::Preserve),
                    Some(FloatDenormMode::FlushToZero)
                ) | (
                    Some(FloatDenormMode::FlushToZero),
                    Some(FloatDenormMode::Preserve)
                )
            )
        }
        if !ok_width(self.f16, f16) || !ok_width(self.f32, f32) || !ok_width(self.f64, f64) {
            return false;
        }
        match self.denorm_behavior_independence {
            FloatControlsIndependence::All => true,
            FloatControlsIndependence::Bits32Only => eq_opt(f16, f64),
            FloatControlsIndependence::None => {
                eq_opt(f16, f32) && eq_opt(f16, f64) && eq_opt(f32, f64)
            }
        }
    }

    /// Returns `true` iff the requested per-width rounding execution modes are
    /// individually supported AND jointly legal under `rounding_mode_independence`.
    pub const fn supports_rounding_modes(
        &self,
        f16: Option<FloatRoundingMode>,
        f32: Option<FloatRoundingMode>,
        f64: Option<FloatRoundingMode>,
    ) -> bool {
        const fn ok_width(
            caps: FloatWidthControlCapabilities,
            mode: Option<FloatRoundingMode>,
        ) -> bool {
            match mode {
                None => true,
                Some(FloatRoundingMode::Rte) => caps.rounding_mode_rte,
                Some(FloatRoundingMode::Rtz) => caps.rounding_mode_rtz,
            }
        }
        const fn eq_opt(a: Option<FloatRoundingMode>, b: Option<FloatRoundingMode>) -> bool {
            !matches!(
                (a, b),
                (Some(FloatRoundingMode::Rte), Some(FloatRoundingMode::Rtz))
                    | (Some(FloatRoundingMode::Rtz), Some(FloatRoundingMode::Rte))
            )
        }
        if !ok_width(self.f16, f16) || !ok_width(self.f32, f32) || !ok_width(self.f64, f64) {
            return false;
        }
        match self.rounding_mode_independence {
            FloatControlsIndependence::All => true,
            FloatControlsIndependence::Bits32Only => eq_opt(f16, f64),
            FloatControlsIndependence::None => {
                eq_opt(f16, f32) && eq_opt(f16, f64) && eq_opt(f32, f64)
            }
        }
    }
}

/// Native storage, addressing, shared/workgroup memory, and explicit non-implied
/// arithmetic/atomic/FMA capability witnesses.
///
/// Storage witnesses (`storage_buffer_8bit`, `storage_buffer_16bit`,
/// `buffer_device_address`) NEVER imply general arithmetic, 64-bit integer
/// atomics, or `OpFmaKHR` support.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct StorageCapabilities {
    /// Native 16-bit storage buffer load/store (`storageBuffer16BitAccess` / native half/u16).
    pub storage_buffer_16bit: bool,
    /// Native 8-bit storage buffer load/store (`storageBuffer8BitAccess` / native byte).
    pub storage_buffer_8bit: bool,
    /// Native 16-bit push constant / uniform parameter access (`storagePushConstant16`).
    pub push_constant_16bit: bool,
    /// Native 16-bit workgroup/shared memory load/store without atomic RMW
    /// emulation (non-Block 16-bit workgroup array or native shared `u16`).
    pub workgroup_16bit: bool,
    /// Explicit-layout aliased 16-bit workgroup memory (`workgroupMemoryExplicitLayout16BitAccess`).
    pub workgroup_explicit_layout_16bit: bool,
    /// Native 8-bit workgroup/shared memory access.
    pub workgroup_8bit: bool,
    /// 64-bit physical storage buffer / buffer device address support.
    pub buffer_device_address: bool,
    /// True when the target must fall back to 32-bit descriptor-indexed storage
    /// buffers (no 64-bit physical storage buffer addresses).
    pub descriptor_only_fallback: bool,
    /// Maximum byte range addressable by one storage buffer descriptor (`u64::MAX` when unbounded).
    pub max_storage_buffer_range: u64,
    /// Minimum storage buffer binding offset alignment in bytes.
    pub min_storage_buffer_offset_alignment: u32,
    /// Maximum native vectorized shared/workgroup load width in bytes
    /// (e.g. `16` for `ld_shared_u32x4` / `ds_read_b128`, `4` for scalar-only).
    pub native_shared_load_width_bytes: u8,
    /// Device-scope coherent memory & fence support.
    pub device_coherent_memory: bool,
    /// Explicit general 8-bit integer arithmetic (`shaderInt8` / SPIR-V `Int8`).
    /// Never implied by `storage_buffer_8bit`.
    #[serde(default)]
    pub shader_int8: bool,
    /// Explicit general 16-bit integer arithmetic (`shaderInt16` / SPIR-V `Int16`).
    /// Never implied by `storage_buffer_16bit`.
    #[serde(default)]
    pub shader_int16: bool,
    /// Explicit general 16-bit floating-point arithmetic (`shaderFloat16` / SPIR-V `Float16`).
    /// Never implied by `storage_buffer_16bit`.
    #[serde(default)]
    pub shader_float16: bool,
    /// Explicit 64-bit integer arithmetic (`shaderInt64` / SPIR-V `Int64`).
    /// Never implied by `buffer_device_address`.
    #[serde(default)]
    pub shader_int64: bool,
    /// Explicit 64-bit storage-buffer atomics (`shaderBufferInt64Atomics`).
    /// Never implied by `shader_int64` or `buffer_device_address`.
    #[serde(default)]
    pub buffer_int64_atomics: bool,
    /// Explicit 64-bit workgroup/shared-memory atomics (`shaderSharedInt64Atomics`).
    /// Never implied by `buffer_int64_atomics` or `shader_int64`.
    #[serde(default)]
    pub workgroup_int64_atomics: bool,
    /// Explicit `VK_KHR_shader_fma` / `OpFmaKHR` for 16-bit float.
    /// Never inferred from `shader_float16`.
    #[serde(default)]
    pub shader_fma_float16: bool,
    /// Explicit `VK_KHR_shader_fma` / `OpFmaKHR` for 32-bit float.
    /// Never inferred from general FP32 support.
    #[serde(default)]
    pub shader_fma_float32: bool,
    /// Explicit `VK_KHR_shader_fma` / `OpFmaKHR` for 64-bit float.
    /// Never inferred from general FP64 support.
    #[serde(default)]
    pub shader_fma_float64: bool,
}

impl StorageCapabilities {
    /// True iff general 8-bit integer arithmetic (`Int8`) is explicitly witnessed.
    pub const fn supports_int8_arithmetic(&self) -> bool {
        self.shader_int8
    }

    /// True iff general 16-bit integer arithmetic (`Int16`) is explicitly witnessed.
    pub const fn supports_int16_arithmetic(&self) -> bool {
        self.shader_int16
    }

    /// True iff general 16-bit float arithmetic (`Float16`) is explicitly witnessed.
    pub const fn supports_float16_arithmetic(&self) -> bool {
        self.shader_float16
    }

    /// True iff general 64-bit integer arithmetic (`Int64`) is explicitly witnessed.
    pub const fn supports_int64_arithmetic(&self) -> bool {
        self.shader_int64
    }

    /// True iff 64-bit storage-buffer atomics (`Int64` + `Int64Atomics`) are legally witnessed.
    pub const fn supports_buffer_int64_atomics(&self) -> bool {
        self.buffer_int64_atomics && self.shader_int64
    }

    /// True iff 64-bit workgroup/shared-memory atomics (`Int64` + `Int64Atomics`) are legally witnessed.
    pub const fn supports_workgroup_int64_atomics(&self) -> bool {
        self.workgroup_int64_atomics && self.shader_int64
    }

    /// True iff `PhysicalStorageBuffer64` addressing (`bufferDeviceAddress && shaderInt64`) is legal.
    pub const fn supports_physical_storage_buffer_64(&self) -> bool {
        self.buffer_device_address && self.shader_int64
    }

    /// True iff `OpFmaKHR` for 16-bit float is explicitly witnessed alongside `shader_float16`.
    pub const fn supports_fma_khr_f16(&self) -> bool {
        self.shader_fma_float16 && self.shader_float16
    }

    /// True iff `OpFmaKHR` for 32-bit float is explicitly witnessed.
    pub const fn supports_fma_khr_f32(&self) -> bool {
        self.shader_fma_float32
    }

    /// True iff `OpFmaKHR` for 64-bit float is explicitly witnessed.
    pub const fn supports_fma_khr_f64(&self) -> bool {
        self.shader_fma_float64
    }
}

impl Default for StorageCapabilities {
    fn default() -> Self {
        Self {
            storage_buffer_16bit: true,
            storage_buffer_8bit: true,
            push_constant_16bit: false,
            workgroup_16bit: true,
            workgroup_explicit_layout_16bit: false,
            workgroup_8bit: true,
            buffer_device_address: true,
            descriptor_only_fallback: false,
            max_storage_buffer_range: u64::MAX,
            min_storage_buffer_offset_alignment: 16,
            native_shared_load_width_bytes: 16,
            device_coherent_memory: true,
            // Explicit arithmetic/atomic/FMA witnesses default to `false` (fail-closed)
            // so storage or BDA support NEVER implies arithmetic, atomics, or OpFmaKHR.
            shader_int8: false,
            shader_int16: false,
            shader_float16: false,
            shader_int64: false,
            buffer_int64_atomics: false,
            workgroup_int64_atomics: false,
            shader_fma_float16: false,
            shader_fma_float32: false,
            shader_fma_float64: false,
        }
    }
}

/// Kind of stateful hardware execution mode transition required around a kernel
/// or matrix loop (e.g. tile-config vs streaming-matrix state).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ExecutionModeKind {
    /// Tile register configuration state (`ldtilecfg` / `tilerelease`).
    TileConfig,
    /// Streaming vector/matrix state (`smstart` / `smstop`).
    StreamingMatrix,
}

/// Stateful execution mode transition edge cost and register-clobber witness.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ExecutionModeEdge {
    pub kind: ExecutionModeKind,
    /// Entry transition latency cost in nanoseconds.
    pub enter_cost_ns: u32,
    /// Exit transition latency cost in nanoseconds.
    pub exit_cost_ns: u32,
    /// True when entering or exiting the mode clobbers general vector registers.
    pub clobbers_vector_regs: bool,
    /// True when the matrix unit is shared across cores in a cluster.
    pub cluster_shared_unit: bool,
}

/// Backend-specific silicon capabilities governing operand recipe derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum BackendTarget {
    Cuda {
        sm_arch: u16,
        has_nvfp4_mma: bool,
        has_dp4a: bool,
        has_bf16: bool,
    },
    Metal {
        gpu_family: u32,
        has_simdgroup_matrix: bool,
        has_nax_int8: bool,
        has_bf16: bool,
    },
    Vulkan {
        subgroup_size: u32,
        has_coop_mat: bool,
        has_int8_coop_mat: bool,
        has_int_dot: bool,
        has_bf16: bool,
    },
    Cpu {
        has_sme2: bool,
        has_neon_sdot: bool,
        has_avx512_vnni: bool,
    },
}

/// Complete target capability context passed to [`derive_recipes`] and shared
/// across operand derivation, scheduling, and codegen (single owner — no
/// separate capability catalog or manifest sidecar).
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct TargetCapabilities {
    pub backend: BackendTarget,
    /// Active token / row batch size used to order emitted recipes deterministically
    /// (never suppresses hardware-legal recipes).
    pub batch_m: u32,
    /// Subgroup / warp / SIMD-group execution contract.
    pub subgroup: SubgroupContract,
    /// Legal subgroup operations mask.
    pub subgroup_ops: SubgroupOps,
    /// Enumerated hardware matrix multiply-accumulate atoms.
    pub matrix_atoms: Vec<MatrixAtomSpec>,
    /// Enumerated hardware packed integer dot-product instructions.
    pub packed_dots: Vec<PackedDotSpec>,
    /// Native storage, addressing, and shared/workgroup memory witnesses.
    pub storage: StorageCapabilities,
    /// Stateful execution mode transition edges referenced by [`MatrixAtomSpec::mode_edge_index`].
    pub execution_mode_edges: Vec<ExecutionModeEdge>,
}

/// Candidate hardware matrix multiply-accumulate atoms for a CUDA target.
/// The opened device intersects these with its driver's PTX ceiling and the
/// emitter's instruction contracts.
///
/// Enforces non-monotonic SM architecture gating:
/// - Hopper `sm_90`: emits `MatrixAtomScope::Warpgroup { warps: 4 }` (`wgmma`,
///   strictly `sm_90a`-only; rejected on `sm < 90`, `sm_100` Datacenter Blackwell,
///   and `sm_120+` Consumer Blackwell).
/// - Datacenter Blackwell `sm_100..=sm_109`: emits `MatrixAtomScope::CtaGroup { ctas: 1 | 2 }`
///   (`tcgen05` / TMEM, dense and block-scaled; strictly rejected on `sm < 100`
///   and `sm_120+` Consumer Blackwell).
/// - Consumer/Workstation Blackwell `sm_120` / `sm_121`: emits warp-level
///   `MatrixAtomScope::Subgroup` block-scaled atoms (`NvFp4`, `MxFp4`, `MxFp8`),
///   with neither `Warpgroup` nor `CtaGroup`.
pub fn cuda_matrix_candidates(sm: u16, bf16: bool, block_scaled: bool) -> Vec<MatrixAtomSpec> {
    use MatrixElem::{BF16, F16, F32, F8E4M3, F8E5M2, S8, S32};
    let mut atoms = Vec::new();
    let mut add = |m, k, a, b, acc, scale_support| atoms.push(MatrixAtomSpec {
        m, n: 8, k, a, b, acc, scale_support,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    });
    match sm {
        70..=74 => add(8, 4, F16, F16, F32, MatrixScaleSupport::None),
        75..=79 => add(16, 8, F16, F16, F32, MatrixScaleSupport::None),
        80.. => {
            for acc in [F32, F16] {
                add(16, 16, F16, F16, acc, MatrixScaleSupport::None);
            }
            if bf16 {
                add(16, 16, BF16, BF16, F32, MatrixScaleSupport::None);
            }
            add(16, 32, S8, S8, S32, MatrixScaleSupport::None);
        }
        _ => {}
    }
    if sm >= 89 {
        for a in [F8E4M3, F8E5M2] {
            for b in [F8E4M3, F8E5M2] {
                for acc in [F32, F16] {
                    add(16, 32, a, b, acc, MatrixScaleSupport::None);
                }
            }
        }
    }
    if block_scaled && matches!(sm, 120 | 121) {
        for (elem, k, group_elems, scale_vec_factor, scale_format) in [
            (MatrixElem::NvFp4, 64, 16, 4, MatrixScaleFormat::Ue4m3),
            (MatrixElem::MxFp4, 64, 32, 2, MatrixScaleFormat::Ue8m0),
            (MatrixElem::MxFp8, 32, 32, 1, MatrixScaleFormat::Ue8m0),
        ] {
            add(16, k, elem, elem, F32, MatrixScaleSupport::BlockScaled {
                group_elems, scale_vec_factor, scale_format,
            });
        }
    }
    // Hopper `sm_90a` 4-warp asynchronous WGMMA (`wgmma.mma_async`).
    // Strictly gated to `sm == 90`: unsupported on `sm < 90`, replaced by
    // `tcgen05` on Datacenter Blackwell (`sm_100a`), and absent on Consumer
    // Blackwell (`sm_120`/`sm_121`).
    if sm == 90 {
        let mut add_wgmma = |m, n, k, a, b, acc| {
            atoms.push(MatrixAtomSpec {
                m,
                n,
                k,
                a,
                b,
                acc,
                scope: MatrixAtomScope::Warpgroup { warps: 4 },
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            });
        };
        for acc in [F32, F16] {
            add_wgmma(64, 64, 16, F16, F16, acc);
        }
        if bf16 {
            add_wgmma(64, 64, 16, BF16, BF16, F32);
        }
        for a in [F8E4M3, F8E5M2] {
            for b in [F8E4M3, F8E5M2] {
                for acc in [F32, F16] {
                    add_wgmma(64, 64, 32, a, b, acc);
                }
            }
        }
        add_wgmma(64, 64, 32, S8, S8, S32);
    }
    // Datacenter Blackwell `sm_100a`-family CTA-group TMEM MMA (`tcgen05`).
    // Strictly gated to `sm_major == 10` (`100..=109`): unsupported on Hopper
    // (`sm_90`) and Consumer/Workstation Blackwell (`sm_120`/`sm_121`).
    if (100..110).contains(&sm) {
        let mut add_tcgen05 = |ctas, m, n, k, a, b, acc, scale_support| {
            atoms.push(MatrixAtomSpec {
                m,
                n,
                k,
                a,
                b,
                acc,
                scope: MatrixAtomScope::CtaGroup { ctas },
                required_subgroup_size: Some(32),
                scale_support,
                layout: MatrixLayoutTransparency::OpaqueCooperative,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            });
        };
        for ctas in [1u8, 2] {
            for acc in [F32, F16] {
                add_tcgen05(ctas, 128, 128, 16, F16, F16, acc, MatrixScaleSupport::None);
            }
            if bf16 {
                add_tcgen05(ctas, 128, 128, 16, BF16, BF16, F32, MatrixScaleSupport::None);
            }
            for a in [F8E4M3, F8E5M2] {
                for b in [F8E4M3, F8E5M2] {
                    for acc in [F32, F16] {
                        add_tcgen05(ctas, 128, 128, 32, a, b, acc, MatrixScaleSupport::None);
                    }
                }
            }
            add_tcgen05(ctas, 128, 128, 32, S8, S8, S32, MatrixScaleSupport::None);
        }
        if block_scaled {
            for (ctas, m, n) in [(1u8, 128u32, 128u32), (2u8, 256u32, 128u32)] {
                for (elem, k, group_elems, scale_vec_factor, scale_format) in [
                    (MatrixElem::NvFp4, 64, 16, 4, MatrixScaleFormat::Ue4m3),
                    (MatrixElem::MxFp4, 64, 32, 2, MatrixScaleFormat::Ue8m0),
                    (MatrixElem::MxFp8, 32, 32, 1, MatrixScaleFormat::Ue8m0),
                ] {
                    add_tcgen05(
                        ctas,
                        m,
                        n,
                        k,
                        elem,
                        elem,
                        F32,
                        MatrixScaleSupport::BlockScaled {
                            group_elems,
                            scale_vec_factor,
                            scale_format,
                        },
                    );
                }
            }
        }
    }
    atoms
}

impl Default for TargetCapabilities {
    fn default() -> Self {
        Self::from_backend(
            BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: false,
                has_avx512_vnni: false,
            },
            1,
        )
    }
}

impl TargetCapabilities {
    /// Construct [`TargetCapabilities`] from `(backend, batch_m)`, populating
    /// canonical default capability witnesses (`subgroup`, `subgroup_ops`,
    /// `matrix_atoms`, `packed_dots`, `storage`, `execution_mode_edges`) directly
    /// from `backend`. Callers with richer device discovery (e.g. Vulkan
    /// `DeviceInfo`) should override with the exact queried witnesses via the
    /// `with_*` builders.
    pub fn from_backend(backend: BackendTarget, batch_m: u32) -> Self {
        let mut matrix_atoms = Vec::new();
        let mut packed_dots = Vec::new();
        let mut execution_mode_edges = Vec::new();
        let (subgroup, subgroup_ops, storage) = match backend {
            BackendTarget::Cuda {
                sm_arch,
                has_nvfp4_mma,
                has_dp4a,
                has_bf16,
            } => {
                matrix_atoms = cuda_matrix_candidates(sm_arch, has_bf16, has_nvfp4_mma);
                if has_dp4a || sm_arch >= 61 {
                    packed_dots.push(PackedDotSpec {
                        lanes_per_acc: 4,
                        input_bits: 8,
                        intermediate_bits: 32,
                        acc_bits: 32,
                        saturates_intermediate: false,
                        saturates_acc: false,
                        packed_4x8_input: true,
                        hardware_accelerated: true,
                        sign_modes: vec![
                            PackedDotSignMode::SignedSigned,
                            PackedDotSignMode::UnsignedUnsigned,
                            PackedDotSignMode::MixedSignedness,
                        ],
                    });
                }
                (
                    SubgroupContract::GuaranteedFixed(32),
                    SubgroupOps::FULL,
                    StorageCapabilities {
                        storage_buffer_16bit: true,
                        storage_buffer_8bit: true,
                        push_constant_16bit: true,
                        workgroup_16bit: true,
                        workgroup_explicit_layout_16bit: true,
                        workgroup_8bit: true,
                        buffer_device_address: true,
                        descriptor_only_fallback: false,
                        max_storage_buffer_range: u64::MAX,
                        min_storage_buffer_offset_alignment: 16,
                        native_shared_load_width_bytes: 16,
                        device_coherent_memory: true,
                        shader_int8: true,
                        shader_int16: true,
                        shader_float16: sm_arch >= 53,
                        shader_int64: true,
                        buffer_int64_atomics: true,
                        workgroup_int64_atomics: true,
                        ..StorageCapabilities::default()
                    },
                )
            }
            BackendTarget::Metal {
                gpu_family,
                has_simdgroup_matrix,
                has_nax_int8,
                has_bf16,
            } => {
                if has_simdgroup_matrix {
                    for elem in [MatrixElem::F16, MatrixElem::F32] {
                        matrix_atoms.push(MatrixAtomSpec {
                            m: 8,
                            n: 8,
                            k: 8,
                            a: elem,
                            b: elem,
                            acc: MatrixElem::F32,
                            scope: MatrixAtomScope::Subgroup,
                            required_subgroup_size: Some(32),
                            scale_support: MatrixScaleSupport::None,
                            layout: MatrixLayoutTransparency::OpaqueCooperative,
                            saturating_accumulation: false,
                            mode_edge_index: None,
                            loader_a: None,
                            loader_b: None,
                        });
                    }
                    if has_bf16 {
                        matrix_atoms.push(MatrixAtomSpec {
                            m: 8,
                            n: 8,
                            k: 8,
                            a: MatrixElem::BF16,
                            b: MatrixElem::BF16,
                            acc: MatrixElem::F32,
                            scope: MatrixAtomScope::Subgroup,
                            required_subgroup_size: Some(32),
                            scale_support: MatrixScaleSupport::None,
                            layout: MatrixLayoutTransparency::OpaqueCooperative,
                            saturating_accumulation: false,
                            mode_edge_index: None,
                            loader_a: None,
                            loader_b: None,
                        });
                    }
                }
                if gpu_family >= 10 || has_nax_int8 {
                    matrix_atoms.push(MatrixAtomSpec {
                        m: 32,
                        n: 32,
                        k: 32,
                        a: MatrixElem::F16,
                        b: MatrixElem::F16,
                        acc: MatrixElem::F32,
                        scope: MatrixAtomScope::Subgroup,
                        required_subgroup_size: Some(32),
                        scale_support: MatrixScaleSupport::None,
                        layout: MatrixLayoutTransparency::OpaqueCooperative,
                        saturating_accumulation: false,
                        mode_edge_index: None,
                            loader_a: None,
                            loader_b: None,
                    });
                    if has_bf16 {
                        matrix_atoms.push(MatrixAtomSpec {
                            m: 32,
                            n: 32,
                            k: 32,
                            a: MatrixElem::BF16,
                            b: MatrixElem::BF16,
                            acc: MatrixElem::F32,
                            scope: MatrixAtomScope::Subgroup,
                            required_subgroup_size: Some(32),
                            scale_support: MatrixScaleSupport::None,
                            layout: MatrixLayoutTransparency::OpaqueCooperative,
                            saturating_accumulation: false,
                            mode_edge_index: None,
                            loader_a: None,
                            loader_b: None,
                        });
                    }
                }
                if has_nax_int8 {
                    for k in [16u32, 32] {
                        matrix_atoms.push(MatrixAtomSpec {
                            m: 32,
                            n: 32,
                            k,
                            a: MatrixElem::S8,
                            b: MatrixElem::S8,
                            acc: MatrixElem::S32,
                            scope: MatrixAtomScope::Subgroup,
                            required_subgroup_size: Some(32),
                            scale_support: MatrixScaleSupport::None,
                            layout: MatrixLayoutTransparency::OpaqueCooperative,
                            saturating_accumulation: false,
                            mode_edge_index: None,
                            loader_a: None,
                            loader_b: None,
                        });
                    }
                }
                (
                    SubgroupContract::GuaranteedFixed(32),
                    SubgroupOps::FULL,
                    StorageCapabilities {
                        storage_buffer_16bit: true,
                        storage_buffer_8bit: true,
                        push_constant_16bit: true,
                        workgroup_16bit: true,
                        workgroup_explicit_layout_16bit: true,
                        workgroup_8bit: true,
                        buffer_device_address: true,
                        descriptor_only_fallback: false,
                        max_storage_buffer_range: u64::MAX,
                        min_storage_buffer_offset_alignment: 16,
                        native_shared_load_width_bytes: 16,
                        device_coherent_memory: gpu_family >= 7,
                        shader_int8: true,
                        shader_int16: true,
                        shader_float16: true,
                        shader_int64: true,
                        buffer_int64_atomics: gpu_family >= 9,
                        workgroup_int64_atomics: false,
                        ..StorageCapabilities::default()
                    },
                )
            }
            BackendTarget::Vulkan {
                subgroup_size,
                has_coop_mat,
                has_int8_coop_mat,
                has_int_dot,
                has_bf16,
            } => {
                let sg_contract = if subgroup_size > 0 && subgroup_size.is_power_of_two() {
                    SubgroupContract::GuaranteedFixed(subgroup_size)
                } else {
                    SubgroupContract::NoSubgroup
                };
                if has_coop_mat {
                    matrix_atoms.push(MatrixAtomSpec {
                        m: 16,
                        n: 16,
                        k: 16,
                        a: MatrixElem::F16,
                        b: MatrixElem::F16,
                        acc: MatrixElem::F32,
                        scope: MatrixAtomScope::Subgroup,
                        required_subgroup_size: Some(subgroup_size),
                        scale_support: MatrixScaleSupport::None,
                        layout: MatrixLayoutTransparency::OpaqueCooperative,
                        saturating_accumulation: false,
                        mode_edge_index: None,
                            loader_a: None,
                            loader_b: None,
                    });
                    if has_bf16 {
                        matrix_atoms.push(MatrixAtomSpec {
                            m: 16,
                            n: 16,
                            k: 16,
                            a: MatrixElem::BF16,
                            b: MatrixElem::BF16,
                            acc: MatrixElem::F32,
                            scope: MatrixAtomScope::Subgroup,
                            required_subgroup_size: Some(subgroup_size),
                            scale_support: MatrixScaleSupport::None,
                            layout: MatrixLayoutTransparency::OpaqueCooperative,
                            saturating_accumulation: false,
                            mode_edge_index: None,
                            loader_a: None,
                            loader_b: None,
                        });
                    }
                    if has_int8_coop_mat {
                        for k in [16u32, 32] {
                            matrix_atoms.push(MatrixAtomSpec {
                                m: 16,
                                n: 16,
                                k,
                                a: MatrixElem::S8,
                                b: MatrixElem::S8,
                                acc: MatrixElem::S32,
                                scope: MatrixAtomScope::Subgroup,
                                required_subgroup_size: Some(subgroup_size),
                                scale_support: MatrixScaleSupport::None,
                                layout: MatrixLayoutTransparency::OpaqueCooperative,
                                saturating_accumulation: false,
                                mode_edge_index: None,
                            loader_a: None,
                            loader_b: None,
                            });
                        }
                    }
                }
                if has_int_dot {
                    packed_dots.push(PackedDotSpec {
                        lanes_per_acc: 4,
                        input_bits: 8,
                        intermediate_bits: 32,
                        acc_bits: 32,
                        saturates_intermediate: false,
                        saturates_acc: false,
                        packed_4x8_input: true,
                        hardware_accelerated: true,
                        sign_modes: vec![
                            PackedDotSignMode::SignedSigned,
                            PackedDotSignMode::UnsignedUnsigned,
                            PackedDotSignMode::MixedSignedness,
                        ],
                    });
                }
                (
                    sg_contract,
                    SubgroupOps {
                        basic: true,
                        vote: true,
                        ballot: true,
                        shuffle: true,
                        arithmetic: true,
                        quad: false,
                    },
                    StorageCapabilities::default(),
                )
            }
            BackendTarget::Cpu {
                has_sme2,
                has_neon_sdot,
                has_avx512_vnni,
            } => {
                if has_sme2 {
                    let edge_idx = execution_mode_edges.len() as u16;
                    execution_mode_edges.push(ExecutionModeEdge {
                        kind: ExecutionModeKind::StreamingMatrix,
                        enter_cost_ns: 100,
                        exit_cost_ns: 100,
                        clobbers_vector_regs: true,
                        cluster_shared_unit: true,
                    });
                    for (a, b, acc, k) in [
                        (MatrixElem::F32, MatrixElem::F32, MatrixElem::F32, 1),
                        (MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, 2),
                        (MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, 2),
                        (MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, 4),
                    ] {
                        matrix_atoms.push(MatrixAtomSpec {
                            m: 16,
                            n: 16,
                            k,
                            a,
                            b,
                            acc,
                            scope: MatrixAtomScope::Thread,
                            required_subgroup_size: None,
                            scale_support: MatrixScaleSupport::None,
                            layout: MatrixLayoutTransparency::ExplicitLaneMap,
                            saturating_accumulation: false,
                            mode_edge_index: Some(edge_idx),
                            loader_a: None,
                            loader_b: None,
                        });
                    }
                }
                if has_neon_sdot {
                    packed_dots.push(PackedDotSpec {
                        lanes_per_acc: 4,
                        input_bits: 8,
                        intermediate_bits: 32,
                        acc_bits: 32,
                        saturates_intermediate: false,
                        saturates_acc: false,
                        packed_4x8_input: false,
                        hardware_accelerated: true,
                        sign_modes: vec![
                            PackedDotSignMode::SignedSigned,
                            PackedDotSignMode::UnsignedUnsigned,
                        ],
                    });
                }
                if has_avx512_vnni {
                    packed_dots.push(PackedDotSpec {
                        lanes_per_acc: 4,
                        input_bits: 8,
                        intermediate_bits: 32,
                        acc_bits: 32,
                        saturates_intermediate: false,
                        saturates_acc: false,
                        packed_4x8_input: false,
                        hardware_accelerated: true,
                        sign_modes: vec![PackedDotSignMode::MixedSignedness],
                    });
                }
                (
                    SubgroupContract::NoSubgroup,
                    SubgroupOps::NONE,
                    StorageCapabilities {
                        storage_buffer_16bit: true,
                        storage_buffer_8bit: true,
                        push_constant_16bit: true,
                        workgroup_16bit: true,
                        workgroup_explicit_layout_16bit: false,
                        workgroup_8bit: true,
                        buffer_device_address: true,
                        descriptor_only_fallback: false,
                        max_storage_buffer_range: u64::MAX,
                        min_storage_buffer_offset_alignment: 1,
                        native_shared_load_width_bytes: 64,
                        device_coherent_memory: true,
                        shader_int8: true,
                        shader_int16: true,
                        shader_float16: true,
                        shader_int64: true,
                        buffer_int64_atomics: true,
                        workgroup_int64_atomics: true,
                        ..StorageCapabilities::default()
                    },
                )
            }
        };
        Self {
            backend,
            batch_m,
            subgroup,
            subgroup_ops,
            matrix_atoms,
            packed_dots,
            storage,
            execution_mode_edges,
        }
    }

    pub fn with_subgroup(mut self, subgroup: SubgroupContract, ops: SubgroupOps) -> Self {
        self.subgroup = subgroup;
        self.subgroup_ops = ops;
        self
    }

    pub fn with_matrix_atoms(mut self, matrix_atoms: Vec<MatrixAtomSpec>) -> Self {
        self.matrix_atoms = matrix_atoms;
        self
    }

    pub fn with_packed_dots(mut self, packed_dots: Vec<PackedDotSpec>) -> Self {
        self.packed_dots = packed_dots;
        self
    }

    pub fn with_storage(mut self, storage: StorageCapabilities) -> Self {
        self.storage = storage;
        self
    }

    pub fn with_execution_mode_edges(mut self, edges: Vec<ExecutionModeEdge>) -> Self {
        self.execution_mode_edges = edges;
        self
    }

    /// True iff `self.packed_dots` contains a hardware-accelerated packed dot
    /// supporting `sign_mode` whose intermediate precision does not overflow or
    /// saturate for static input bounds `a ∈ [a_min, a_max]`, `b ∈ [b_min, b_max]`.
    pub fn has_safe_packed_dot(
        &self,
        sign_mode: PackedDotSignMode,
        a_min: i32,
        a_max: i32,
        b_min: i32,
        b_max: i32,
    ) -> bool {
        self.packed_dots.iter().any(|dot| {
            dot.hardware_accelerated
                && dot.supports_sign_mode(sign_mode)
                && dot.is_intermediate_overflow_free(a_min, a_max, b_min, b_max)
        })
    }

    /// Return all enumerated [`MatrixAtomSpec`]s matching `(a, b, acc)`.
    pub fn matrix_atoms_matching(
        &self,
        a: MatrixElem,
        b: MatrixElem,
        acc: MatrixElem,
    ) -> impl Iterator<Item = &MatrixAtomSpec> {
        self.matrix_atoms
            .iter()
            .filter(move |atom| atom.a == a && atom.b == b && atom.acc == acc)
    }
}

/// Construct and push a built-in catalog recipe, panicking on any invariant
/// violation instead of silently dropping broken recipes.
#[allow(clippy::too_many_arguments)]
fn push_verified_recipe(
    out: &mut Vec<ExecutableOperandRecipe>,
    format: OperandFormat,
    view: OperandView,
    fold: Option<GroupFold>,
    placement: DecodePlacement,
    mma: Option<MatrixAtomSpec>,
    tile_layout: Option<LinearLayoutF2>,
    bind_requirements: Vec<BindRequirement>,
    exact_legal: bool,
) {
    let fmt_name = format.name();
    let recipe = ExecutableOperandRecipe::try_new(
        format,
        view,
        fold,
        placement,
        mma,
        tile_layout,
        bind_requirements,
        exact_legal,
    )
    .unwrap_or_else(|err| {
        panic!("built-in operand recipe catalog invariant violated for '{fmt_name}': {err}")
    });
    out.push(recipe);
}

/// Source-order scalar decoding never depends on the device's MMA catalog.
pub fn derive_exact_recipe(format: &OperandFormat) -> ExecutableOperandRecipe {
    ExecutableOperandRecipe::try_new(
        format.clone(),
        OperandView::ScalarDecoded(DType::F32),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        Vec::new(),
        true,
    ).expect("scalar decoding preserves the declared source format")
}

/// Derive canonical [`GroupFold`] from a format's [`crate::format::BlockPlaneLayout`].
fn derive_base_fold(format: &OperandFormat) -> Option<GroupFold> {
    format.planes().map(|p| {
        let has_min_bias = matches!(
            p.scale_layout,
            ScaleLayout::SuperF16Packed4ScaleMin { .. }
                | ScaleLayout::SuperF16Packed6ScaleMin { .. }
                | ScaleLayout::HierarchicalPacked {
                    bias_factor_offset: Some(_),
                    ..
                }
                | ScaleLayout::DirectF16 {
                    bias_offset: Some(_),
                    ..
                }
                | ScaleLayout::DirectBf16 {
                    bias_offset: Some(_),
                    ..
                }
                | ScaleLayout::DirectF32 {
                    bias_offset: Some(_),
                    ..
                }
        );
        let has_external_tensor_scale = matches!(p.code_semantics, CodeSemantics::FloatE2M1)
            && matches!(p.scale_layout, ScaleLayout::DirectUe4m3 { .. });
        GroupFold {
            group_elems: u32::from(p.group_elems),
            has_min_bias,
            has_external_tensor_scale,
        }
    })
}

/// Derive all legal [`ExecutableOperandRecipe`]s for `(format, target_caps)`.
///
/// Emits every target-legal recipe (both in-register and shared-tile / MMA
/// whenever hardware supports them — gated strictly on hardware and format
/// legality, never a hardcoded `batch_m` cutoff), ordered deterministically
/// according to `caps.batch_m` relative to the hardware MMA M-tile.
pub fn derive_recipes(
    format: &OperandFormat,
    caps: TargetCapabilities,
) -> Vec<ExecutableOperandRecipe> {
    let mut out = Vec::new();

    // Derive canonical GroupFold from BlockPlaneLayout (single source of truth).
    let base_fold = derive_base_fold(format);

    match caps.backend {
        BackendTarget::Cuda {
            sm_arch,
            has_nvfp4_mma,
            has_dp4a,
            has_bf16,
        } => {
            derive_cuda_recipes(
                format,
                base_fold,
                sm_arch,
                has_nvfp4_mma,
                has_dp4a,
                has_bf16,
                &mut out,
            );
        }
        BackendTarget::Metal {
            gpu_family,
            has_simdgroup_matrix,
            has_nax_int8,
            has_bf16,
        } => {
            derive_metal_recipes(
                format,
                base_fold,
                gpu_family,
                has_simdgroup_matrix,
                has_nax_int8,
                has_bf16,
                &mut out,
            );
        }
        BackendTarget::Vulkan {
            subgroup_size,
            has_coop_mat,
            has_int8_coop_mat,
            has_int_dot,
            has_bf16,
        } => {
            derive_vulkan_recipes(
                format,
                base_fold,
                subgroup_size,
                has_coop_mat,
                has_int8_coop_mat,
                has_int_dot,
                has_bf16,
                &mut out,
            );
        }
        BackendTarget::Cpu {
            has_sme2,
            has_neon_sdot,
            has_avx512_vnni,
        } => {
            derive_cpu_recipes(
                format,
                base_fold,
                has_sme2,
                has_neon_sdot,
                has_avx512_vnni,
                &mut out,
            );
        }
    }

    // Canonicalize backend-synthesized MMA specs onto the authoritative
    // `DeviceSpec` atoms carried in `caps.matrix_atoms` so downstream
    // `PlanBuilder` / `TilePipelineSpec` validation sees the exact device atom
    // metadata (`required_subgroup_size`, `layout`, `scale_support`, etc.).
    if !caps.matrix_atoms.is_empty() {
        for recipe in &mut out {
            if let Some(ref mut spec) = recipe.mma {
                if let Some(auth) = caps.matrix_atoms.iter().find(|atom| {
                    atom.m == spec.m
                        && atom.n == spec.n
                        && atom.k == spec.k
                        && atom.a == spec.a
                        && atom.b == spec.b
                        && atom.acc == spec.acc
                        && atom.is_block_scaled() == spec.is_block_scaled()
                }) {
                    *spec = auth.clone();
                }
            }
        }
    }

    // Emit recipes for any additional enumerated `MatrixAtomSpec`s (e.g.
    // non-16x16x16 shapes like 8x16x32, Volta 8x8x4, Hopper 64x64x16) that
    // match `format` and were not already emitted above.
    push_enumerated_matrix_atom_recipes(format, base_fold, &caps, &mut out);

    out
}

/// Single-owner structural legality check for whether `atom`'s execution
/// `scope` (and warp/CTA multiplicity) is physically supported on `dialect`.
///
/// Enforces non-monotonic CUDA SM architecture gating:
/// - Hopper `Warpgroup { warps: 4 }` (`wgmma`) is strictly `sm_90` (`ptx >= 8.0`)
///   and never block-scaled; rejected on `sm < 90`, `sm_100` (`tcgen05`),
///   `sm_120+` (Consumer Blackwell), and non-CUDA dialects.
/// - Datacenter Blackwell `CtaGroup { ctas: 1 | 2 }` (`tcgen05`) is strictly
///   `sm_100..=sm_109` (`ptx >= 8.6`); rejected on `sm < 100`, `sm_120+`, and
///   non-CUDA dialects.
/// - Metal `Threadgroup { simdgroups }` requires Metal 4.0+ on `gpu_family >= 10`
///   with `simdgroups <= 32`.
pub const fn matrix_atom_scope_legal_for_dialect(
    atom: &MatrixAtomSpec,
    dialect: crate::DialectVersionFloor,
) -> bool {
    match atom.scope {
        MatrixAtomScope::Thread | MatrixAtomScope::Subgroup => true,
        MatrixAtomScope::Threadgroup { simdgroups } => {
            matches!(
                dialect,
                crate::DialectVersionFloor::MetalMsl {
                    gpu_family: 10..,
                    msl_major: 4..,
                    ..
                }
            ) && simdgroups.get() <= 32
        }
        MatrixAtomScope::Warpgroup { warps } => {
            warps == 4
                && !atom.is_block_scaled()
                && matches!(
                    dialect,
                    crate::DialectVersionFloor::CudaPtx {
                        sm_arch: 90,
                        ptx_major,
                        ..
                    } if ptx_major >= 8
                )
        }
        MatrixAtomScope::CtaGroup { ctas } => {
            matches!(ctas, 1 | 2)
                && matches!(
                    dialect,
                    crate::DialectVersionFloor::CudaPtx {
                        sm_arch,
                        ptx_major,
                        ptx_minor,
                    } if sm_arch >= 100
                        && sm_arch < 110
                        && (ptx_major > 8 || (ptx_major == 8 && ptx_minor >= 6))
                )
        }
    }
}

/// Explicit, machine-checkable exclusion certificate explaining why a
/// `(format, atom, role, dialect)` query cannot legally emit a single-side
/// operand view (or why an additional paired-lane view is excluded).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum MatrixAtomViewExclusion {
    /// Atom execution scope / multiplicity is illegal for the target dialect
    /// (e.g. Hopper `Warpgroup { warps: 4 }` on SM < 90 / SM100 / SM120+,
    /// or `CtaGroup` on SM90 / SM120+).
    UnsupportedAtomScopeForDialect,
    /// Dense float activation -> hardware block-scaled MXFP8 (`Ue8m0`, group 32)
    /// has no online activation quantizer; MXFP8 atoms require a pre-quantized
    /// `DirectE8m0` block-scaled source operand.
    DenseToMxFp8RequiresPreQuantizedSource,
    /// Dense float activation -> hardware block-scaled MXFP4 (`Ue8m0`, group 32)
    /// has no online activation quantizer; MXFP4 atoms require a pre-quantized
    /// `DirectE8m0` block-scaled source operand.
    DenseToMxFp4RequiresPreQuantizedSource,
    /// Online NVFP4 activation quantization (`QuantizeActivationNvFp4`) is only
    /// defined for dense `F16` on `LhsA` targeting `m16n8k64` `Subgroup`
    /// `ExplicitLaneMap` `NvFp4` (`group_elems: 16, scale_vec_factor: 4, Ue4m3`).
    DenseToNvFp4ContractMismatch,
    /// Multi-lane float-container paired-Q8 / G2 packing (`low + 2^shift_bits * high`)
    /// cannot be certified by a single-side operand recipe: without joint
    /// partner-lane magnitude bounds and a paired unpacking epilogue, finite
    /// `F16` inputs collide in `F32` mantissa precision.
    PairedQ8RequiresCertifiedPartnerBounds {
        carrier: DType,
        shift_bits: u8,
    },
    /// Quantized / packed format targeting a hardware block-scaled element lacks
    /// matching block-scale planes or a block-scaled atom contract.
    BlockScaleContractMismatch,
    /// Format cannot be converted to the target matrix atom element on this role.
    UnsupportedElementConversion,
}

/// Result of resolving legal operand views for `(format, atom, role, dialect)`,
/// pairing every legal view with explicit [`MatrixAtomViewExclusion`]
/// certificates for any excluded single-side or paired-lane realizations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixAtomViewResolution {
    pub views: Vec<(OperandView, DecodePlacement, Vec<BindRequirement>)>,
    pub exclusions: Vec<MatrixAtomViewExclusion>,
}

/// Exactness predicate for two-lane float-container packing
/// `packed = low + 2^shift_bits * high` in an IEEE-754 `f32` carrier.
///
/// Returns `true` iff `low`, `high`, `scaled_high`, and `packed` are finite,
/// `low` is recovered bit-exactly from `packed - scaled_high`, and changing
/// `low` from `0.0` to `low` produces a distinct carrier value whenever
/// `low != 0.0` (detecting mantissa-absorption collisions such as
/// `1.0 + 4096.0 * 16384.0 == 0.0 + 4096.0 * 16384.0`).
pub fn paired_f32_carrier_is_exact(low: f32, high: f32, shift_bits: u8) -> bool {
    if !low.is_finite() || !high.is_finite() || shift_bits > 24 {
        return false;
    }
    let scale = f32::from_bits(((127u32 + u32::from(shift_bits)) & 0xFF) << 23);
    let scaled_high = high * scale;
    let packed = low + scaled_high;
    if !scaled_high.is_finite() || !packed.is_finite() {
        return false;
    }
    if low != 0.0 && packed.to_bits() == scaled_high.to_bits() {
        return false;
    }
    (packed - scaled_high) == low
}

/// The online loader reads dense F16 and forms one 64-wide A fragment,
/// including four 16-value scales. It cannot produce MX scale encodings.
fn online_nvfp4_input(format: &OperandFormat, atom: &MatrixAtomSpec) -> bool {
    matches!(format.kind(), RepresentationKind::Dense(DType::F16))
        && matches!(atom, MatrixAtomSpec {
            m: 16, n: 8, k: 64,
            a: MatrixElem::NvFp4, b: MatrixElem::NvFp4, acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            scale_support: MatrixScaleSupport::BlockScaled {
                group_elems: 16, scale_vec_factor: 4, scale_format: MatrixScaleFormat::Ue4m3,
            },
            ..
        })
}

/// Resolve legal operand views and explicit [`MatrixAtomViewExclusion`]
/// certificates for `(format, atom, role, dialect)`.
///
/// Single owner shared by `resolve_views_for_matrix_atom`,
/// `derive_recipes_for_device_spec_for_role`, and certification callers.
pub fn resolve_matrix_atom_views_with_exclusions(
    format: &OperandFormat,
    atom: &MatrixAtomSpec,
    role: MatrixOperandRole,
    dialect: crate::DialectVersionFloor,
) -> MatrixAtomViewResolution {
    if !matrix_atom_scope_legal_for_dialect(atom, dialect) {
        return MatrixAtomViewResolution {
            views: Vec::new(),
            exclusions: vec![MatrixAtomViewExclusion::UnsupportedAtomScopeForDialect],
        };
    }
    let (view, reqs, exclusions) = match matrix_element_conversion_with_exclusion(format, atom, role)
    {
        Ok(ok) => ok,
        Err(excl) => {
            return MatrixAtomViewResolution {
                views: Vec::new(),
                exclusions: vec![excl],
            };
        }
    };
    let placement = match atom.scope {
        MatrixAtomScope::Thread => DecodePlacement::InRegister,
        _ => DecodePlacement::SharedTile,
    };
    let cuda_fragment = matches!(dialect, crate::DialectVersionFloor::CudaPtx { sm_arch: 80.., .. })
        && role == MatrixOperandRole::RhsB
        && matches!(view, OperandView::SwarPacked { .. } | OperandView::NativeUnpack { .. })
        && matches!(atom, MatrixAtomSpec {
            m: 16, n: 8, k: 16, scope: MatrixAtomScope::Subgroup,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            b: MatrixElem::F16 | MatrixElem::BF16,
            a: MatrixElem::F16 | MatrixElem::BF16,
            ..
        })
        && (atom.b != MatrixElem::F16 || format.decoded_range_fits_f16())
        && is_cuda_mma16_inreg_quant(format);
    let mut feeds = vec![(view, placement, reqs)];
    if cuda_fragment {
        feeds.push((view, DecodePlacement::InRegister, feeds[0].2.clone()));
    }
    MatrixAtomViewResolution {
        views: feeds,
        exclusions,
    }
}

/// A conversion and its placement are independent witnesses. The same
/// packed codes can be decoded into a shared tile or into paired B
/// fragments without allocating any B tile. Keep both until tile pricing.
fn resolve_views_for_matrix_atom(
    format: &OperandFormat,
    atom: &MatrixAtomSpec,
    role: MatrixOperandRole,
    dialect: crate::DialectVersionFloor,
) -> Vec<(OperandView, DecodePlacement, Vec<BindRequirement>)> {
    resolve_matrix_atom_views_with_exclusions(format, atom, role, dialect).views
}

/// Resolve the representation conversion for this exact side of the atom.
/// G2 requires a proof about a second operand and a paired unpacking
/// epilogue. No single-side operand recipe can certify either.
#[cfg(test)]
fn matrix_element_conversion(
    format: &OperandFormat,
    atom: &MatrixAtomSpec,
    role: MatrixOperandRole,
) -> Option<(OperandView, Vec<BindRequirement>)> {
    matrix_element_conversion_with_exclusion(format, atom, role)
        .ok()
        .map(|(view, reqs, _)| (view, reqs))
}

fn matrix_element_conversion_with_exclusion(
    format: &OperandFormat,
    atom: &MatrixAtomSpec,
    role: MatrixOperandRole,
) -> Result<(OperandView, Vec<BindRequirement>, Vec<MatrixAtomViewExclusion>), MatrixAtomViewExclusion>
{
    let target_elem = role.atom_elem(atom);

    if let RepresentationKind::Dense(dtype) = format.kind() {
        if role == MatrixOperandRole::LhsA && atom.a == MatrixElem::S8
            && atom.b == MatrixElem::S8 && atom.acc == MatrixElem::S32
            && matches!(dtype, DType::F16 | DType::BF16 | DType::F32)
        {
            return Ok((OperandView::QuantizeActivationI8, Vec::new(), Vec::new()));
        }
        if target_elem.is_block_scaled() {
            return match target_elem {
                MatrixElem::NvFp4 => {
                    if role == MatrixOperandRole::LhsA && online_nvfp4_input(format, atom) {
                        Ok((OperandView::QuantizeActivationNvFp4, Vec::new(), Vec::new()))
                    } else {
                        Err(MatrixAtomViewExclusion::DenseToNvFp4ContractMismatch)
                    }
                }
                MatrixElem::MxFp8 => {
                    Err(MatrixAtomViewExclusion::DenseToMxFp8RequiresPreQuantizedSource)
                }
                MatrixElem::MxFp4 => {
                    Err(MatrixAtomViewExclusion::DenseToMxFp4RequiresPreQuantizedSource)
                }
                _ => Err(MatrixAtomViewExclusion::BlockScaleContractMismatch),
            };
        }
        let native_elem = match dtype {
            DType::F16 => Some(MatrixElem::F16),
            DType::BF16 => Some(MatrixElem::BF16),
            DType::F32 => Some(MatrixElem::F32),
            DType::I32 => Some(MatrixElem::S32),
            DType::U32 => Some(MatrixElem::U32),
            _ => None,
        };
        if native_elem == Some(target_elem) {
            return Ok((OperandView::DirectNative(target_elem), Vec::new(), Vec::new()));
        }
        if *dtype == DType::F32 && target_elem == MatrixElem::TF32 {
            return Ok((OperandView::DirectNative(MatrixElem::TF32), Vec::new(), Vec::new()));
        }
        // Lossless float widening (`F16/BF16 -> F32`) and cross-format float
        // conversions (`BF16 <-> F16`, `F32 -> F16/BF16`) materialize into
        // `target_elem` during SMEM staging; precision legality and range
        // obligations are governed downstream by `evaluate_matrix_side_admission`.
        match (dtype, target_elem) {
            (DType::F16 | DType::BF16, MatrixElem::F32) => {
                return Ok((OperandView::ScalarDecoded(DType::F32), Vec::new(), Vec::new()));
            }
            (DType::BF16 | DType::F32, MatrixElem::F16) => {
                return Ok((OperandView::ScalarDecoded(DType::F16), Vec::new(), Vec::new()));
            }
            (DType::F16 | DType::F32, MatrixElem::BF16) => {
                return Ok((OperandView::ScalarDecoded(DType::BF16), Vec::new(), Vec::new()));
            }
            _ => {}
        }
        return Err(MatrixAtomViewExclusion::UnsupportedElementConversion);
    }

    let Some(planes) = format.planes() else {
        return Err(MatrixAtomViewExclusion::UnsupportedElementConversion);
    };

    // Block-scaled side element requires format-verified block-scale planes AND
    // a block-scaled atom contract.
    if target_elem.is_block_scaled() {
        if !atom.is_block_scaled() {
            return Err(MatrixAtomViewExclusion::BlockScaleContractMismatch);
        }
        let Some(block_reqs) = format.block_scale_mma_requirements(target_elem) else {
            return Err(MatrixAtomViewExclusion::BlockScaleContractMismatch);
        };
        return Ok((OperandView::DirectNative(target_elem), block_reqs, Vec::new()));
    }

    // Non-block-scaled side element fed from a quantized/packed format: strictly
    // derive a view that produces `target_elem` (never falling back to the opposite side).
    let total_bits = planes.low_bits_width + planes.high_bits_width;
    match target_elem {
        MatrixElem::S8 => {
            if matches!(planes.code_semantics, CodeSemantics::SignedI8) {
                return Ok((OperandView::DirectNative(MatrixElem::S8), Vec::new(), Vec::new()));
            }
            if let Some(code_multiplier) = planes.exact_signed_i8_multiplier() {
                return Ok((
                    OperandView::ExactSignedI8 { code_multiplier },
                    Vec::new(),
                    Vec::new(),
                ));
            }
            Err(MatrixAtomViewExclusion::UnsupportedElementConversion)
        }
        MatrixElem::F16 => {
            let view = match planes.code_semantics {
                CodeSemantics::Unsigned | CodeSemantics::Offset(_)
                    if matches!(total_bits, 2 | 3 | 4 | 5 | 6) =>
                {
                    let f16_magic = match total_bits {
                        4 | 5 => 0x6400_6400,
                        _ => 0x5400_5400,
                    };
                    OperandView::SwarPacked {
                        bits: total_bits,
                        magic_bias: f16_magic,
                        target: PackedFloat::F16x2,
                        needs_prmt: false,
                    }
                }
                CodeSemantics::SignedI8 => OperandView::NativeUnpack {
                    from: NarrowCode::S8,
                    to: PackedFloat::F16x2,
                },
                CodeSemantics::FloatE2M1 => OperandView::NativeUnpack {
                    from: NarrowCode::E2M1,
                    to: PackedFloat::F16x2,
                },
                CodeSemantics::FloatE4M3 => OperandView::NativeUnpack {
                    from: NarrowCode::E4M3,
                    to: PackedFloat::F16x2,
                },
                _ => OperandView::ScalarDecoded(DType::F16),
            };
            let mut reqs = Vec::new();
            if !format.decoded_range_fits_f16() {
                reqs.push(BindRequirement::DecodedWeightFitsF16);
            }
            Ok((view, reqs, Vec::new()))
        }
        MatrixElem::BF16 => {
            let view = match planes.code_semantics {
                CodeSemantics::Unsigned | CodeSemantics::Offset(_)
                    if matches!(total_bits, 2 | 3 | 4 | 5 | 6) =>
                {
                    OperandView::SwarPacked {
                        bits: total_bits,
                        magic_bias: 0x4300_4300,
                        target: PackedFloat::BF16x2,
                        needs_prmt: true,
                    }
                }
                CodeSemantics::SignedI8 => OperandView::NativeUnpack {
                    from: NarrowCode::S8,
                    to: PackedFloat::BF16x2,
                },
                CodeSemantics::FloatE2M1 => OperandView::NativeUnpack {
                    from: NarrowCode::E2M1,
                    to: PackedFloat::BF16x2,
                },
                CodeSemantics::FloatE4M3 => OperandView::NativeUnpack {
                    from: NarrowCode::E4M3,
                    to: PackedFloat::BF16x2,
                },
                _ => OperandView::ScalarDecoded(DType::BF16),
            };
            Ok((view, Vec::new(), Vec::new()))
        }
        MatrixElem::F32 => {
            let mut exclusions = Vec::new();
            if matches!(planes.code_semantics, CodeSemantics::SignedI8) {
                // Single-side operand resolution emits exact `ScalarDecoded(F32)`
                // and explicitly certifies why multi-lane paired-Q8 (`low + 4096 * high`)
                // is excluded without joint partner-lane magnitude bounds.
                exclusions.push(
                    MatrixAtomViewExclusion::PairedQ8RequiresCertifiedPartnerBounds {
                        carrier: DType::F32,
                        shift_bits: 12,
                    },
                );
            }
            Ok((OperandView::ScalarDecoded(DType::F32), Vec::new(), exclusions))
        }
        _ => Err(MatrixAtomViewExclusion::UnsupportedElementConversion),
    }
}

/// Derive legal [`ExecutableOperandRecipe`]s directly from a validated
/// [`crate::DeviceSpec`] for a specific matrix operand slot (`role`:
/// [`MatrixOperandRole::LhsA`] for `atom.a`, [`MatrixOperandRole::RhsB`] for `atom.b`).
///
/// Supports both dense and quantized/packed formats as well as mixed-operand
/// atoms (`atom.a != atom.b`), preserving per-atom `loader_a`/`loader_b`
/// constraints and verifying that the derived view produces `role.atom_elem(atom)`.
///
/// Surviving realizations are canonically ordered so reversing or permuting
/// `matrix_atoms` on `DeviceSpec` yields bit-identical recipes and obligations.
pub fn derive_recipes_for_device_spec_for_role(
    format: &OperandFormat,
    spec: &crate::device_spec::DeviceSpec,
    demand: Option<MatrixOperandDemand>,
    role: MatrixOperandRole,
) -> Vec<ExecutableOperandRecipe> {
    let base_fold = derive_base_fold(format);

    let mut realizations: Vec<(
        MatrixAtomContract,
        OperandView,
        DecodePlacement,
        Vec<BindRequirement>,
    )> = Vec::new();

    for handle in spec.matrix_atom_handles() {
        let atom = handle.spec();
        if !handle.is_subgroup_legal() {
            continue;
        }
        let loader_a = handle.loader_a();
        let loader_b = handle.loader_b();
        if let Some(d) = demand {
            if !loader_a.admits(d.a_align_bytes, d.a_pitch_bytes, d.a_mapping)
                || !loader_b.admits(d.b_align_bytes, d.b_pitch_bytes, d.b_mapping)
            {
                continue;
            }
        }

        let mode_requirements = handle.mode_requirements();
        let fragment_result = match atom.layout {
            MatrixLayoutTransparency::ExplicitLaneMap => MatrixFragmentResult::ExplicitLaneMap,
            MatrixLayoutTransparency::OpaqueCooperative => MatrixFragmentResult::OpaqueCooperative,
        };
        let contract = MatrixAtomContract {
            atom: atom.clone(),
            mode_requirements,
            loader_a: loader_a.clone(),
            loader_b: loader_b.clone(),
            fragment_result,
        };

        let mut reqs = Vec::new();
        if atom.layout == MatrixLayoutTransparency::OpaqueCooperative {
            if let Some(sg) = atom.required_subgroup_size {
                reqs.push(BindRequirement::VulkanCoopMatScope { subgroup_size: sg });
            }
        }
        if mode_requirements
            .is_some_and(|m| m.kind == ExecutionModeKind::StreamingMatrix)
        {
            reqs.push(BindRequirement::CpuSme2StreamingActive);
        }
        for (view, placement, mut requirements) in
            resolve_views_for_matrix_atom(format, atom, role, spec.dialect_floor())
        {
            debug_assert_eq!(view.produced_matrix_elem(), Some(role.atom_elem(atom)));
            requirements.extend_from_slice(&reqs);
            let feed = (contract.clone(), view, placement, requirements);
            if !realizations.contains(&feed) {
                realizations.push(feed);
            }
        }
    }

    // Canonical order ensures reversing `matrix_atoms` produces bit-identical results.
    realizations.sort_by(|(a, _, _, _), (b, _, _, _)| {
        (
            (a.atom.m, a.atom.scope, a.atom.layout),
            a.atom.n,
            a.atom.k,
            a.atom.a,
            a.atom.b,
            a.atom.acc,
            a.atom.scale_support,
            a.atom.required_subgroup_size,
            a.atom.saturating_accumulation,
            a.atom.mode_edge_index,
            &a.loader_a,
            &a.loader_b,
        )
            .cmp(&(
                (b.atom.m, b.atom.scope, b.atom.layout),
                b.atom.n,
                b.atom.k,
                b.atom.a,
                b.atom.b,
                b.atom.acc,
                b.atom.scale_support,
                b.atom.required_subgroup_size,
                b.atom.saturating_accumulation,
                b.atom.mode_edge_index,
                &b.loader_a,
                &b.loader_b,
            ))
    });

    let mut out = Vec::with_capacity(realizations.len());
    for (contract, view, placement, reqs) in realizations {
        let atom = contract.atom.clone();
        let recipe = ExecutableOperandRecipe::try_new(
            format.clone(),
            view,
            base_fold,
            placement,
            Some(atom),
            None,
            reqs,
            false,
        ).expect("matrix feed was derived for this exact format and atom");
        out.push(recipe.with_matrix_atom_contract(contract));
    }
    out
}

/// Derive role-unambiguous [`ExecutableOperandRecipe`]s from a validated
/// [`crate::DeviceSpec`] for symmetric atoms (`atom.a == atom.b`).
///
/// For asymmetric / mixed-operand atoms (`atom.a != atom.b`), callers MUST use
/// [`derive_recipes_for_device_spec_for_role`] with an explicit [`MatrixOperandRole`]
/// (`LhsA` vs `RhsB`) so opposite operand types can never be silently cross-matched.
pub fn derive_recipes_for_device_spec(
    format: &OperandFormat,
    spec: &crate::device_spec::DeviceSpec,
    demand: Option<MatrixOperandDemand>,
) -> Vec<ExecutableOperandRecipe> {
    derive_recipes_for_device_spec_for_role(format, spec, demand, MatrixOperandRole::LhsA)
        .into_iter()
        .filter(|rec| rec.mma().is_some_and(|atom| atom.a == atom.b)
            && !matches!(rec.view(), OperandView::QuantizeActivationI8 | OperandView::QuantizeActivationNvFp4))
        .collect()
}

fn push_enumerated_matrix_atom_recipes(
    format: &OperandFormat,
    fold: Option<GroupFold>,
    caps: &TargetCapabilities,
    out: &mut Vec<ExecutableOperandRecipe>,
) {
    if caps.matrix_atoms.is_empty() {
        return;
    }
    let RepresentationKind::Dense(dtype) = format.kind() else {
        return;
    };
    let target_elem = match dtype {
        DType::F16 => MatrixElem::F16,
        DType::BF16 => MatrixElem::BF16,
        DType::F32 => MatrixElem::F32,
        _ => return,
    };

    // Ambient context-wide bind requirements shared by every base recipe for this
    // target (e.g. UMA page alignment on Metal) — derived from the base recipes
    // themselves rather than hardcoding backend names or page sizes here.
    let ambient_reqs: Vec<BindRequirement> = out
        .first()
        .map(|first| {
            first
                .bind_requirements()
                .iter()
                .filter(|req| {
                    out.iter()
                        .all(|r| r.bind_requirements().contains(req))
                })
                .cloned()
                .collect()
        })
        .unwrap_or_default();

    // Collect every legal context-bound `MatrixAtomContract` BEFORE deduplicating
    // (never silently treat dangling `mode_edge_index` as `None`).
    let mut legal_contracts: Vec<(MatrixAtomContract, DecodePlacement, Vec<BindRequirement>)> =
        Vec::new();
    for atom in &caps.matrix_atoms {
        if atom.m == 0 || atom.n == 0 || atom.k == 0 {
            continue;
        }
        if atom.a != target_elem || atom.b != target_elem {
            continue;
        }
        // Dense formats do not supply hardware block scales.
        if atom.scale_support != MatrixScaleSupport::None {
            continue;
        }
        if !atom.admits_subgroup(&caps.subgroup) {
            continue;
        }
        // Structural mode-edge resolution: dangling `Some(idx)` fails closed!
        let mode_requirements = match atom.mode_edge_index {
            None => None,
            Some(idx) => {
                let Some(edge) = caps.execution_mode_edges.get(usize::from(idx)) else {
                    continue;
                };
                Some(crate::device_spec::ExecutionModeRequirements::from_edge(edge))
            }
        };

        // Explicit loader realization contracts (conservative `LinearOnly`
        // fallback when not explicitly witnessed — never invented from
        // `MatrixLayoutTransparency` or descriptor offset alignment).
        let loader_a = atom.effective_loader_a();
        let loader_b = atom.effective_loader_b();
        let fragment_result = match atom.layout {
            MatrixLayoutTransparency::ExplicitLaneMap => MatrixFragmentResult::ExplicitLaneMap,
            MatrixLayoutTransparency::OpaqueCooperative => MatrixFragmentResult::OpaqueCooperative,
        };
        let contract = MatrixAtomContract {
            atom: atom.clone(),
            mode_requirements,
            loader_a,
            loader_b,
            fragment_result,
        };

        // Derive bind requirements strictly from structural contract properties
        // plus ambient target-wide requirements (no hardcoded Metal 16384B page
        // or backend-name checks).
        let mut reqs = ambient_reqs.clone();
        if atom.layout == MatrixLayoutTransparency::OpaqueCooperative {
            if let Some(sg) = atom.required_subgroup_size {
                let req = BindRequirement::VulkanCoopMatScope { subgroup_size: sg };
                if !reqs.contains(&req) {
                    reqs.push(req);
                }
            }
        }
        if mode_requirements
            .is_some_and(|m| m.kind == ExecutionModeKind::StreamingMatrix)
        {
            if !reqs.contains(&BindRequirement::CpuSme2StreamingActive) {
                reqs.push(BindRequirement::CpuSme2StreamingActive);
            }
        }

        let placement = match atom.scope {
            MatrixAtomScope::Thread => DecodePlacement::InRegister,
            MatrixAtomScope::Subgroup
            | MatrixAtomScope::Warpgroup { .. }
            | MatrixAtomScope::Threadgroup { .. }
            | MatrixAtomScope::CtaGroup { .. } => DecodePlacement::SharedTile,
        };

        // Deduplicate ONLY on the full context-bound `MatrixAtomContract`.
        if legal_contracts.iter().any(|(c, _, _)| c == &contract) {
            continue;
        }
        legal_contracts.push((contract, placement, reqs));
    }

    for (contract, placement, reqs) in legal_contracts {
        if out
            .iter()
            .any(|r| r.matrix_atom_contract() == Some(&contract))
        {
            continue;
        }
        let atom = contract.atom.clone();
        if let Ok(recipe) = ExecutableOperandRecipe::try_new(
            format.clone(),
            OperandView::DirectNative(atom.a),
            fold,
            placement,
            Some(atom),
            None,
            reqs,
            false,
        ) {
            out.push(recipe.with_matrix_atom_contract(contract));
        }
    }
}

fn push_swar_recipes(
    format: &OperandFormat,
    fold: Option<GroupFold>,
    placement: DecodePlacement,
    has_bf16: bool,
    extra_reqs: &[BindRequirement],
    out: &mut Vec<ExecutableOperandRecipe>,
) {
    let Some(planes) = format.planes() else {
        return;
    };
    let total_bits = planes.low_bits_width + planes.high_bits_width;
    if !matches!(total_bits, 2 | 3 | 4 | 5 | 6)
        || !matches!(
            planes.code_semantics,
            CodeSemantics::Unsigned | CodeSemantics::Offset(_)
        )
    {
        return;
    }
    // F16x2 SWAR: 0x64006400 for 4-bit/5-bit unsigned low nibbles; 0x54005400 for 2-bit/3-bit/6-bit.
    let f16_magic = match total_bits {
        4 | 5 => 0x6400_6400,
        _ => 0x5400_5400,
    };
    push_verified_recipe(
        out,
        format.clone(),
        OperandView::SwarPacked {
            bits: total_bits,
            magic_bias: f16_magic,
            target: PackedFloat::F16x2,
            needs_prmt: false,
        },
        fold,
        placement,
        None,
        None,
        extra_reqs.to_vec(),
        false,
    );
    if has_bf16 {
        push_verified_recipe(
            out,
            format.clone(),
            OperandView::SwarPacked {
                bits: total_bits,
                magic_bias: 0x4300_4300,
                target: PackedFloat::BF16x2,
                needs_prmt: true,
            },
            fold,
            placement,
            None,
            None,
            extra_reqs.to_vec(),
            false,
        );
    }
}

fn is_cuda_mma16_inreg_quant(format: &OperandFormat) -> bool {
    let RepresentationKind::PackedRows(rl) = format.kind() else {
        return false;
    };
    if rl.layout != Layout::Mma16 || rl.fp4_mma {
        return false;
    }
    let Some(planes) = format.planes() else {
        return false;
    };
    let group_elems = u32::from(planes.group_elems);
    let elems_per_block = u32::from(rl.packet.group);
    if group_elems == 0
        || group_elems > 32
        || group_elems % 16 != 0
        || elems_per_block == 0
        || elems_per_block % group_elems != 0
        || !(elems_per_block % 64 == 0 || 64 % elems_per_block == 0)
    {
        return false;
    }
    let mut has_code = false;
    for plane in &rl.planes {
        if let RowPlaneContent::Codes { bits, .. } = plane.content {
            has_code = true;
            if !matches!(bits, 1 | 2 | 4 | 8) {
                return false;
            }
        }
    }
    has_code
}

fn push_cuda_mma16_inreg_mma_recipes(
    format: &OperandFormat,
    fold: Option<GroupFold>,
    sm_arch: u16,
    has_bf16: bool,
    out: &mut Vec<ExecutableOperandRecipe>,
) {
    for elem in [MatrixElem::BF16, MatrixElem::F16] {
        if elem == MatrixElem::BF16 && !has_bf16 {
            continue;
        }
        let atom = MatrixAtomSpec::new_dense(
            16, 8, 16, elem, elem, MatrixElem::F32, MatrixAtomScope::Subgroup,
            Some(32), MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let cuda = crate::DialectVersionFloor::CudaPtx { sm_arch, ptx_major: 8, ptx_minor: 0 };
        for (view, placement, requirements) in resolve_views_for_matrix_atom(
            format, &atom, MatrixOperandRole::RhsB, cuda,
        ) {
            if placement == DecodePlacement::InRegister {
                push_verified_recipe(
                    out, format.clone(), view, fold, placement, Some(atom.clone()),
                    None, requirements, false,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
    /// Emit universal `ExactSignedI8` recipes for every quantized format whose
    /// stored codes map losslessly to `i8` (`SignedI8`, `Unsigned <= 7b`,
    /// `Offset` in `[-128, 127]`, `FloatE2M1` with `code_multiplier = 2`).
    fn push_exact_signed_i8_recipes(
        format: &OperandFormat,
        planes: &crate::format::BlockPlaneLayout,
        fold: Option<GroupFold>,
        placement: DecodePlacement,
        mma_specs: &[Option<MatrixAtomSpec>],
        tile_layout: Option<&LinearLayoutF2>,
        bind_requirements: &[BindRequirement],
        out: &mut Vec<ExecutableOperandRecipe>,
    ) {
        let Some(code_multiplier) = planes.exact_signed_i8_multiplier() else {
            return;
        };
        let view = OperandView::ExactSignedI8 { code_multiplier };
        for mma in mma_specs {
            push_verified_recipe(
                out,
                format.clone(),
                view,
                fold,
                placement,
                mma.clone(),
                tile_layout.cloned(),
                bind_requirements.to_vec(),
                false,
            );
        }
    }

fn derive_cuda_recipes(
    format: &OperandFormat,
    fold: Option<GroupFold>,
    sm_arch: u16,
    has_nvfp4_mma: bool,
    has_dp4a: bool,
    has_bf16: bool,
    out: &mut Vec<ExecutableOperandRecipe>,
) {
    if let RepresentationKind::Dense(dtype) = format.kind() {
        let mma_elem = match dtype {
            DType::F16 => Some(MatrixElem::F16),
            DType::BF16 if has_bf16 => Some(MatrixElem::BF16),
            DType::F32 => Some(MatrixElem::TF32),
            _ => None,
        };
        if let Some(elem) = mma_elem {
            push_verified_recipe(
                out,
                format.clone(),
                OperandView::DirectNative(elem),
                None,
                DecodePlacement::InRegister,
                None,
                None,
                vec![],
                false,
            );
            if sm_arch >= 80 {
                let k = if elem == MatrixElem::TF32 { 8 } else { 16 };
                push_verified_recipe(
                    out,
                    format.clone(),
                    OperandView::DirectNative(elem),
                    None,
                    DecodePlacement::SharedTile,
                    Some(MatrixAtomSpec::new_dense(
                        16,
                        8,
                        k,
                        elem,
                        elem,
                        MatrixElem::F32,
                        MatrixAtomScope::Subgroup,
                        Some(32),
                        MatrixLayoutTransparency::ExplicitLaneMap,
                    )),
                    Some(LinearLayoutF2::cuda_mma_m16n8k16_a()),
                    vec![],
                    false,
                );
            }
        } else {
            push_verified_recipe(
                out,
                format.clone(),
                OperandView::ScalarDecoded(*dtype),
                None,
                DecodePlacement::InRegister,
                None,
                None,
                vec![],
                false,
            );
        }
        return;
    }

    let Some(planes) = format.planes() else {
        push_verified_recipe(
            out,
            format.clone(),
            OperandView::ScalarDecoded(DType::F32),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        );
        return;
    };

    match planes.code_semantics {
        CodeSemantics::FloatE2M1 => {
            // Native unpack to F16x2 in-register streaming is always legal on CUDA.
            push_verified_recipe(
                out,
                format.clone(),
                OperandView::NativeUnpack {
                    from: NarrowCode::E2M1,
                    to: PackedFloat::F16x2,
                },
                fold,
                DecodePlacement::InRegister,
                None,
                None,
                vec![],
                false,
            );
            if sm_arch >= 120
                && has_nvfp4_mma
                && format.block_scale_mma_requirements(MatrixElem::NvFp4).is_some()
            {
                // SM120 NVFP4 W4A4: DirectNative m16n8k64 block_scaled MMA + derived bind requirements.
                push_verified_recipe(
                    out,
                    format.clone(),
                    OperandView::DirectNative(MatrixElem::NvFp4),
                    fold,
                    DecodePlacement::SharedTile,
                    Some(MatrixAtomSpec {
                        m: 16,
                        n: 8,
                        k: 64,
                        a: MatrixElem::NvFp4,
                        b: MatrixElem::NvFp4,
                        acc: MatrixElem::F32,
                        scope: MatrixAtomScope::Subgroup,
                        required_subgroup_size: Some(32),
                        scale_support: MatrixScaleSupport::BlockScaled {
                            group_elems: 16,
                            scale_vec_factor: 4,
                            scale_format: MatrixScaleFormat::Ue4m3,
                        },
                        layout: MatrixLayoutTransparency::ExplicitLaneMap,
                        saturating_accumulation: false,
                        mode_edge_index: None,
                        loader_a: None,
                        loader_b: None,
                    }),
                    Some(LinearLayoutF2::cuda_mma_m16n8k64_a()),
                    vec![],
                    false,
                );
            }
            if sm_arch >= 80 {
                // CUDA W4A16 NVFP4 / MXFP4 (sm_80..=sm_120+, including BF16/F16 activations on SM120):
                // - Zero-SMEM in-register Mma16 F16/BF16 Tensor Core `m16n8k16` recipes.
                // - SharedTile W4A16 F16/BF16 Tensor Core `m16n8k16` recipes (`SwarToSmem`).
                // - SharedTile `NativeUnpack(E2M1 -> F16x2)` non-MMA fallback.
                push_cuda_mma16_inreg_mma_recipes(format, fold, sm_arch, has_bf16, out);
                if has_bf16 {
                    push_verified_recipe(
                        out,
                        format.clone(),
                        OperandView::NativeUnpack {
                            from: NarrowCode::E2M1,
                            to: PackedFloat::BF16x2,
                        },
                        fold,
                        DecodePlacement::SharedTile,
                        Some(MatrixAtomSpec::new_dense(
                            16,
                            8,
                            16,
                            MatrixElem::BF16,
                            MatrixElem::BF16,
                            MatrixElem::F32,
                            MatrixAtomScope::Subgroup,
                            Some(32),
                            MatrixLayoutTransparency::ExplicitLaneMap,
                        )),
                        None,
                        vec![],
                        false,
                    );
                }
                if format.decoded_range_fits_f16() {
                    push_verified_recipe(
                        out,
                        format.clone(),
                        OperandView::NativeUnpack {
                            from: NarrowCode::E2M1,
                            to: PackedFloat::F16x2,
                        },
                        fold,
                        DecodePlacement::SharedTile,
                        Some(MatrixAtomSpec::new_dense(
                            16,
                            8,
                            16,
                            MatrixElem::F16,
                            MatrixElem::F16,
                            MatrixElem::F32,
                            MatrixAtomScope::Subgroup,
                            Some(32),
                            MatrixLayoutTransparency::ExplicitLaneMap,
                        )),
                        None,
                        vec![],
                        false,
                    );
                }
                push_verified_recipe(
                    out,
                    format.clone(),
                    OperandView::NativeUnpack {
                        from: NarrowCode::E2M1,
                        to: PackedFloat::F16x2,
                    },
                    fold,
                    DecodePlacement::SharedTile,
                    None,
                    None,
                    vec![],
                    false,
                );
            }
        }
        CodeSemantics::FloatE4M3 => {
            if sm_arch >= 120
                && has_nvfp4_mma
                && matches!(planes.scale_layout, ScaleLayout::DirectE8m0 { .. })
            {
                push_verified_recipe(
                    out,
                    format.clone(),
                    OperandView::DirectNative(MatrixElem::MxFp8),
                    fold,
                    DecodePlacement::SharedTile,
                    Some(MatrixAtomSpec {
                        m: 16,
                        n: 8,
                        k: 32,
                        a: MatrixElem::MxFp8,
                        b: MatrixElem::MxFp8,
                        acc: MatrixElem::F32,
                        scope: MatrixAtomScope::Subgroup,
                        required_subgroup_size: Some(32),
                        scale_support: MatrixScaleSupport::BlockScaled {
                            group_elems: 32,
                            scale_vec_factor: 1,
                            scale_format: MatrixScaleFormat::Ue8m0,
                        },
                        layout: MatrixLayoutTransparency::ExplicitLaneMap,
                        saturating_accumulation: false,
                        mode_edge_index: None,
                        loader_a: None,
                        loader_b: None,
                    }),
                    None,
                    vec![],
                    false,
                );
            }
            push_verified_recipe(
                out,
                format.clone(),
                OperandView::NativeUnpack {
                    from: NarrowCode::E4M3,
                    to: PackedFloat::F16x2,
                },
                fold,
                DecodePlacement::InRegister,
                None,
                None,
                vec![],
                false,
            );
            push_verified_recipe(
                out,
                format.clone(),
                OperandView::NativeUnpack {
                    from: NarrowCode::E4M3,
                    to: PackedFloat::F16x2,
                },
                fold,
                DecodePlacement::SharedTile,
                None,
                None,
                vec![],
                false,
            );
        }
        CodeSemantics::SignedI8 => {
            if has_dp4a || sm_arch >= 80 {
                push_verified_recipe(
                    out,
                    format.clone(),
                    OperandView::DirectNative(MatrixElem::S8),
                    fold,
                    DecodePlacement::InRegister,
                    None,
                    None,
                    vec![],
                    false,
                );
                if sm_arch >= 80 {
                    push_verified_recipe(
                        out,
                        format.clone(),
                        OperandView::DirectNative(MatrixElem::S8),
                        fold,
                        DecodePlacement::SharedTile,
                        Some(MatrixAtomSpec::new_dense(
                            16,
                            8,
                            32,
                            MatrixElem::S8,
                            MatrixElem::S8,
                            MatrixElem::S32,
                            MatrixAtomScope::Subgroup,
                            Some(32),
                            MatrixLayoutTransparency::ExplicitLaneMap,
                        )),
                        None,
                        vec![],
                        false,
                    );
                    push_cuda_mma16_inreg_mma_recipes(format, fold, sm_arch, has_bf16, out);
                }
            } else {
                for placement in [DecodePlacement::InRegister, DecodePlacement::SharedTile] {
                    push_verified_recipe(
                        out,
                        format.clone(),
                        OperandView::ScalarDecoded(DType::F32),
                        fold,
                        placement,
                        None,
                        None,
                        vec![],
                        false,
                    );
                }
            }
        }
        CodeSemantics::Unsigned | CodeSemantics::Offset(_) => {
            push_cuda_mma16_inreg_mma_recipes(format, fold, sm_arch, has_bf16, out);
            push_swar_recipes(format, fold, DecodePlacement::InRegister, has_bf16, &[], out);
            push_swar_recipes(format, fold, DecodePlacement::SharedTile, has_bf16, &[], out);
            if out.is_empty() {
                for placement in [DecodePlacement::InRegister, DecodePlacement::SharedTile] {
                    push_verified_recipe(
                        out,
                        format.clone(),
                        OperandView::ScalarDecoded(DType::F32),
                        fold,
                        placement,
                        None,
                        None,
                        vec![],
                        false,
                    );
                }
            }
        }
        CodeSemantics::Odd(_) | CodeSemantics::Table(_) | CodeSemantics::Grid { .. } => {
            for placement in [DecodePlacement::InRegister, DecodePlacement::SharedTile] {
                push_verified_recipe(
                    out,
                    format.clone(),
                    OperandView::ScalarDecoded(DType::F32),
                    fold,
                    placement,
                    None,
                    None,
                    vec![],
                    false,
                );
            }
        }
    }

    if sm_arch >= 80 {
        push_exact_signed_i8_recipes(
            format,
            planes,
            fold,
            DecodePlacement::SharedTile,
            &[Some(MatrixAtomSpec::new_dense(
                16,
                8,
                32,
                MatrixElem::S8,
                MatrixElem::S8,
                MatrixElem::S32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::ExplicitLaneMap,
            ))],
            None,
            &[],
            out,
        );
    }
}

fn derive_metal_recipes(
    format: &OperandFormat,
    fold: Option<GroupFold>,
    gpu_family: u32,
    has_simdgroup_matrix: bool,
    has_nax_int8: bool,
    has_bf16: bool,
    out: &mut Vec<ExecutableOperandRecipe>,
) {
    // UMA zero-copy buffer mapping alignment (`AlignedPageBytes(16384)`) is checked
    // at Metal buffer creation time, not as a per-operand tensor-view alignment requirement.
    let page_req: [BindRequirement; 0] = [];

    if let RepresentationKind::Dense(dtype) = format.kind() {
        let elem = match dtype {
            DType::F16 => Some(MatrixElem::F16),
            DType::BF16 if has_bf16 => Some(MatrixElem::BF16),
            DType::F32 => Some(MatrixElem::F32),
            _ => None,
        };
        if let Some(elem) = elem {
            push_verified_recipe(
                out,
                format.clone(),
                OperandView::DirectNative(elem),
                None,
                DecodePlacement::InRegister,
                None,
                None,
                page_req.to_vec(),
                false,
            );
            if has_simdgroup_matrix {
                push_verified_recipe(
                    out,
                    format.clone(),
                    OperandView::DirectNative(elem),
                    None,
                    DecodePlacement::SharedTile,
                    Some(MatrixAtomSpec::new_dense(
                        8,
                        8,
                        8,
                        elem,
                        elem,
                        MatrixElem::F32,
                        MatrixAtomScope::Subgroup,
                        Some(32),
                        MatrixLayoutTransparency::OpaqueCooperative,
                    )),
                    Some(LinearLayoutF2::metal_simdgroup_8x8()),
                    page_req.to_vec(),
                    false,
                );
            }
            if (gpu_family >= 10 || has_nax_int8)
                && matches!(elem, MatrixElem::F16 | MatrixElem::BF16)
            {
                push_verified_recipe(
                    out,
                    format.clone(),
                    OperandView::DirectNative(elem),
                    None,
                    DecodePlacement::SharedTile,
                    Some(MatrixAtomSpec::new_dense(
                        32,
                        32,
                        32,
                        elem,
                        elem,
                        MatrixElem::F32,
                        MatrixAtomScope::Subgroup,
                        Some(32),
                        MatrixLayoutTransparency::OpaqueCooperative,
                    )),
                    None,
                    page_req.to_vec(),
                    false,
                );
            }
        } else {
            push_verified_recipe(
                out,
                format.clone(),
                OperandView::ScalarDecoded(*dtype),
                None,
                DecodePlacement::InRegister,
                None,
                None,
                page_req.to_vec(),
                false,
            );
        }
        return;
    }

    let Some(planes) = format.planes() else {
        push_verified_recipe(
            out,
            format.clone(),
            OperandView::ScalarDecoded(DType::F32),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            page_req.to_vec(),
            false,
        );
        return;
    };

    // Apple M1-M4 float-only simdgroup_matrix (without NAX int8): G2 2-lane F32 packing.
    if has_simdgroup_matrix
        && !has_nax_int8
        && matches!(
            planes.code_semantics,
            CodeSemantics::Unsigned
                | CodeSemantics::Offset(_)
                | CodeSemantics::SignedI8
                | CodeSemantics::Odd(_)
        )
    {
        push_verified_recipe(
            out,
            format.clone(),
            OperandView::PackedLanes {
                lanes: 2,
                carrier: DType::F32,
            },
            fold,
            DecodePlacement::SharedTile,
            Some(MatrixAtomSpec::new_dense(
                8,
                8,
                8,
                MatrixElem::F32,
                MatrixElem::F32,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::OpaqueCooperative,
            )),
            Some(LinearLayoutF2::metal_simdgroup_8x8()),
            page_req.to_vec(),
            false,
        );
    }

    // Apple M5+ NAX native int8 MMA & quantized 32x32x32 DequantToSmem prefill.
    let is_nax = gpu_family >= 10 || has_nax_int8;
    if has_nax_int8 && matches!(planes.code_semantics, CodeSemantics::SignedI8) {
        push_verified_recipe(
            out,
            format.clone(),
            OperandView::DirectNative(MatrixElem::S8),
            fold,
            DecodePlacement::SharedTile,
            Some(MatrixAtomSpec::new_dense(
                8,
                8,
                32,
                MatrixElem::S8,
                MatrixElem::S8,
                MatrixElem::S32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::OpaqueCooperative,
            )),
            Some(LinearLayoutF2::metal_simdgroup_8x8()),
            page_req.to_vec(),
            false,
        );
    }
    if has_nax_int8 {
        let mut nax_s8_specs = vec![Some(MatrixAtomSpec::new_dense(
            32,
            32,
            32,
            MatrixElem::S8,
            MatrixElem::S8,
            MatrixElem::S32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::OpaqueCooperative,
        ))];
        if planes.group_elems == 16 {
            nax_s8_specs.push(Some(MatrixAtomSpec::new_dense(
                32,
                32,
                16,
                MatrixElem::S8,
                MatrixElem::S8,
                MatrixElem::S32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::OpaqueCooperative,
            )));
        }
        push_exact_signed_i8_recipes(
            format,
            planes,
            fold,
            DecodePlacement::SharedTile,
            &nax_s8_specs,
            None,
            &page_req,
            out,
        );
    }
    if is_nax || has_simdgroup_matrix {
        let total_bits = planes.low_bits_width + planes.high_bits_width;
        let (f16_view, bf16_view) = match planes.code_semantics {
            CodeSemantics::Unsigned | CodeSemantics::Offset(_)
                if matches!(total_bits, 2 | 3 | 4 | 5 | 6) =>
            {
                let f16_magic = match total_bits {
                    4 | 5 => 0x6400_6400,
                    _ => 0x5400_5400,
                };
                (
                    OperandView::SwarPacked {
                        bits: total_bits,
                        magic_bias: f16_magic,
                        target: PackedFloat::F16x2,
                        needs_prmt: false,
                    },
                    OperandView::SwarPacked {
                        bits: total_bits,
                        magic_bias: 0x4300_4300,
                        target: PackedFloat::BF16x2,
                        needs_prmt: true,
                    },
                )
            }
            CodeSemantics::SignedI8 => (
                OperandView::NativeUnpack {
                    from: NarrowCode::S8,
                    to: PackedFloat::F16x2,
                },
                OperandView::NativeUnpack {
                    from: NarrowCode::S8,
                    to: PackedFloat::BF16x2,
                },
            ),
            CodeSemantics::FloatE2M1 => (
                OperandView::NativeUnpack {
                    from: NarrowCode::E2M1,
                    to: PackedFloat::F16x2,
                },
                OperandView::NativeUnpack {
                    from: NarrowCode::E2M1,
                    to: PackedFloat::BF16x2,
                },
            ),
            CodeSemantics::FloatE4M3 => (
                OperandView::NativeUnpack {
                    from: NarrowCode::E4M3,
                    to: PackedFloat::F16x2,
                },
                OperandView::NativeUnpack {
                    from: NarrowCode::E4M3,
                    to: PackedFloat::BF16x2,
                },
            ),
            _ => (
                OperandView::ScalarDecoded(DType::F16),
                OperandView::ScalarDecoded(DType::BF16),
            ),
        };
        // Metal 3.1/3.2 (Apple7-9, e.g. M1-M4) quantized 8x8x8 DequantToSmem prefill.
        if has_simdgroup_matrix {
            if has_bf16 {
                push_verified_recipe(
                    out,
                    format.clone(),
                    bf16_view,
                    fold,
                    DecodePlacement::SharedTile,
                    Some(MatrixAtomSpec::new_dense(
                        8,
                        8,
                        8,
                        MatrixElem::BF16,
                        MatrixElem::BF16,
                        MatrixElem::F32,
                        MatrixAtomScope::Subgroup,
                        Some(32),
                        MatrixLayoutTransparency::OpaqueCooperative,
                    )),
                    Some(LinearLayoutF2::metal_simdgroup_8x8()),
                    page_req.to_vec(),
                    false,
                );
            }
            let mut f16_reqs = page_req.to_vec();
            if !format.decoded_range_fits_f16() {
                f16_reqs.push(BindRequirement::DecodedWeightFitsF16);
            }
            push_verified_recipe(
                out,
                format.clone(),
                f16_view,
                fold,
                DecodePlacement::SharedTile,
                Some(MatrixAtomSpec::new_dense(
                    8,
                    8,
                    8,
                    MatrixElem::F16,
                    MatrixElem::F16,
                    MatrixElem::F32,
                    MatrixAtomScope::Subgroup,
                    Some(32),
                    MatrixLayoutTransparency::OpaqueCooperative,
                )),
                Some(LinearLayoutF2::metal_simdgroup_8x8()),
                f16_reqs,
                false,
            );
            if !format.decoded_range_fits_f16() {
                push_verified_recipe(
                    out,
                    format.clone(),
                    OperandView::ScalarDecoded(DType::F32),
                    fold,
                    DecodePlacement::SharedTile,
                    Some(MatrixAtomSpec::new_dense(
                        8,
                        8,
                        8,
                        MatrixElem::F32,
                        MatrixElem::F32,
                        MatrixElem::F32,
                        MatrixAtomScope::Subgroup,
                        Some(32),
                        MatrixLayoutTransparency::OpaqueCooperative,
                    )),
                    Some(LinearLayoutF2::metal_simdgroup_8x8()),
                    page_req.to_vec(),
                    false,
                );
            }
        }
        if is_nax {
            if has_bf16 {
                push_verified_recipe(
                    out,
                    format.clone(),
                    bf16_view,
                    fold,
                    DecodePlacement::SharedTile,
                    Some(MatrixAtomSpec::new_dense(
                        32,
                        32,
                        32,
                        MatrixElem::BF16,
                        MatrixElem::BF16,
                        MatrixElem::F32,
                        MatrixAtomScope::Subgroup,
                        Some(32),
                        MatrixLayoutTransparency::OpaqueCooperative,
                    )),
                    None,
                    page_req.to_vec(),
                    false,
                );
            }
            if format.decoded_range_fits_f16() {
                push_verified_recipe(
                    out,
                    format.clone(),
                    f16_view,
                    fold,
                    DecodePlacement::SharedTile,
                    Some(MatrixAtomSpec::new_dense(
                        32,
                        32,
                        32,
                        MatrixElem::F16,
                        MatrixElem::F16,
                        MatrixElem::F32,
                        MatrixAtomScope::Subgroup,
                        Some(32),
                        MatrixLayoutTransparency::OpaqueCooperative,
                    )),
                    None,
                    page_req.to_vec(),
                    false,
                );
            }
        }
    }

    push_swar_recipes(
        format,
        fold,
        DecodePlacement::InRegister,
        has_bf16,
        &page_req,
        out,
    );
    push_swar_recipes(
        format,
        fold,
        DecodePlacement::SharedTile,
        has_bf16,
        &page_req,
        out,
    );

    let has_in_reg = out
        .iter()
        .any(|r| r.placement() == DecodePlacement::InRegister);
    let has_shared = out
        .iter()
        .any(|r| r.placement() == DecodePlacement::SharedTile);
    if !has_in_reg || !has_shared {
        let view = match planes.code_semantics {
            CodeSemantics::FloatE2M1 => OperandView::NativeUnpack {
                from: NarrowCode::E2M1,
                to: PackedFloat::F16x2,
            },
            CodeSemantics::FloatE4M3 => OperandView::NativeUnpack {
                from: NarrowCode::E4M3,
                to: PackedFloat::F16x2,
            },
            _ => OperandView::ScalarDecoded(DType::F32),
        };
        if !has_in_reg {
            push_verified_recipe(
                out,
                format.clone(),
                view,
                fold,
                DecodePlacement::InRegister,
                None,
                None,
                page_req.to_vec(),
                false,
            );
        }
        if !has_shared {
            push_verified_recipe(
                out,
                format.clone(),
                view,
                fold,
                DecodePlacement::SharedTile,
                None,
                None,
                page_req.to_vec(),
                false,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn derive_vulkan_recipes(
    format: &OperandFormat,
    fold: Option<GroupFold>,
    subgroup_size: u32,
    has_coop_mat: bool,
    has_int8_coop_mat: bool,
    has_int_dot: bool,
    has_bf16: bool,
    out: &mut Vec<ExecutableOperandRecipe>,
) {
    let coop_req = BindRequirement::VulkanCoopMatScope { subgroup_size };
    let coop_layout = if subgroup_size == 64 {
        LinearLayoutF2::vulkan_coopmat_16x16_wave64()
    } else {
        LinearLayoutF2::vulkan_coopmat_16x16()
    };

    if let RepresentationKind::Dense(dtype) = format.kind() {
        let elem = match dtype {
            DType::F16 => Some(MatrixElem::F16),
            DType::BF16 if has_bf16 => Some(MatrixElem::BF16),
            DType::F32 => Some(MatrixElem::F32),
            _ => None,
        };
        if let Some(elem) = elem {
            push_verified_recipe(
                out,
                format.clone(),
                OperandView::DirectNative(elem),
                None,
                DecodePlacement::InRegister,
                None,
                None,
                vec![],
                false,
            );
            if has_coop_mat && matches!(elem, MatrixElem::F16 | MatrixElem::BF16) {
                push_verified_recipe(
                    out,
                    format.clone(),
                    OperandView::DirectNative(elem),
                    None,
                    DecodePlacement::SharedTile,
                    Some(MatrixAtomSpec::new_dense(
                        16,
                        16,
                        16,
                        elem,
                        elem,
                        MatrixElem::F32,
                        MatrixAtomScope::Subgroup,
                        Some(subgroup_size),
                        MatrixLayoutTransparency::OpaqueCooperative,
                    )),
                    Some(coop_layout),
                    vec![coop_req],
                    false,
                );
            }
        } else {
            push_verified_recipe(
                out,
                format.clone(),
                OperandView::ScalarDecoded(*dtype),
                None,
                DecodePlacement::InRegister,
                None,
                None,
                vec![],
                false,
            );
        }
        return;
    }

    let Some(planes) = format.planes() else {
        push_verified_recipe(
            out,
            format.clone(),
            OperandView::ScalarDecoded(DType::F32),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        );
        return;
    };

    if has_coop_mat {
        if has_int8_coop_mat && matches!(planes.code_semantics, CodeSemantics::SignedI8) {
            push_verified_recipe(
                out,
                format.clone(),
                OperandView::DirectNative(MatrixElem::S8),
                fold,
                DecodePlacement::SharedTile,
                Some(MatrixAtomSpec::new_dense(
                    16,
                    16,
                    32,
                    MatrixElem::S8,
                    MatrixElem::S8,
                    MatrixElem::S32,
                    MatrixAtomScope::Subgroup,
                    Some(subgroup_size),
                    MatrixLayoutTransparency::OpaqueCooperative,
                )),
                Some(coop_layout.clone()),
                vec![coop_req.clone()],
                false,
            );
        }
        if has_int8_coop_mat {
            push_exact_signed_i8_recipes(
                format,
                planes,
                fold,
                DecodePlacement::SharedTile,
                &[
                    Some(MatrixAtomSpec::new_dense(
                        16,
                        16,
                        16,
                        MatrixElem::S8,
                        MatrixElem::S8,
                        MatrixElem::S32,
                        MatrixAtomScope::Subgroup,
                        Some(subgroup_size),
                        MatrixLayoutTransparency::OpaqueCooperative,
                    )),
                    Some(MatrixAtomSpec::new_dense(
                        16,
                        16,
                        32,
                        MatrixElem::S8,
                        MatrixElem::S8,
                        MatrixElem::S32,
                        MatrixAtomScope::Subgroup,
                        Some(subgroup_size),
                        MatrixLayoutTransparency::OpaqueCooperative,
                    )),
                ],
                Some(&coop_layout),
                std::slice::from_ref(&coop_req),
                out,
            );
        }
        let total_bits = planes.low_bits_width + planes.high_bits_width;
        let coop_dequant_views: Option<(OperandView, OperandView)> = match planes.code_semantics {
            CodeSemantics::Unsigned | CodeSemantics::Offset(_)
                if matches!(total_bits, 2 | 3 | 4 | 5 | 6) =>
            {
                let f16_magic = match total_bits {
                    4 | 5 => 0x6400_6400,
                    _ => 0x5400_5400,
                };
                Some((
                    OperandView::SwarPacked {
                        bits: total_bits,
                        magic_bias: f16_magic,
                        target: PackedFloat::F16x2,
                        needs_prmt: false,
                    },
                    OperandView::SwarPacked {
                        bits: total_bits,
                        magic_bias: 0x4300_4300,
                        target: PackedFloat::BF16x2,
                        needs_prmt: true,
                    },
                ))
            }
            CodeSemantics::SignedI8 => Some((
                OperandView::NativeUnpack {
                    from: NarrowCode::S8,
                    to: PackedFloat::F16x2,
                },
                OperandView::NativeUnpack {
                    from: NarrowCode::S8,
                    to: PackedFloat::BF16x2,
                },
            )),
            CodeSemantics::FloatE2M1 => Some((
                OperandView::NativeUnpack {
                    from: NarrowCode::E2M1,
                    to: PackedFloat::F16x2,
                },
                OperandView::NativeUnpack {
                    from: NarrowCode::E2M1,
                    to: PackedFloat::BF16x2,
                },
            )),
            CodeSemantics::FloatE4M3 => Some((
                OperandView::NativeUnpack {
                    from: NarrowCode::E4M3,
                    to: PackedFloat::F16x2,
                },
                OperandView::NativeUnpack {
                    from: NarrowCode::E4M3,
                    to: PackedFloat::BF16x2,
                },
            )),
            _ => None,
        };
        if let Some((f16_view, bf16_view)) = coop_dequant_views {
            if has_bf16 {
                push_verified_recipe(
                    out,
                    format.clone(),
                    bf16_view,
                    fold,
                    DecodePlacement::SharedTile,
                    Some(MatrixAtomSpec::new_dense(
                        16,
                        16,
                        16,
                        MatrixElem::BF16,
                        MatrixElem::BF16,
                        MatrixElem::F32,
                        MatrixAtomScope::Subgroup,
                        Some(subgroup_size),
                        MatrixLayoutTransparency::OpaqueCooperative,
                    )),
                    Some(coop_layout.clone()),
                    vec![coop_req.clone()],
                    false,
                );
            }
            // Always emit the F16 16x16x16 coopmat recipe when `has_coop_mat` is
            // true (attaching `DecodedWeightFitsF16` when `!decoded_range_fits_f16()`),
            // because scalar `has_bf16` does not imply BF16 cooperative matrix support
            // (e.g. RDNA3 has `shaderBFloat16Type=true` but `shaderBFloat16CooperativeMatrix=false`).
            // Planner/extractor prefer BF16 coopmat when supported and fall back to F16 otherwise.
            let mut reqs = vec![coop_req];
            if !format.decoded_range_fits_f16() {
                reqs.push(BindRequirement::DecodedWeightFitsF16);
            }
            push_verified_recipe(
                out,
                format.clone(),
                f16_view,
                fold,
                DecodePlacement::SharedTile,
                Some(MatrixAtomSpec::new_dense(
                    16,
                    16,
                    16,
                    MatrixElem::F16,
                    MatrixElem::F16,
                    MatrixElem::F32,
                    MatrixAtomScope::Subgroup,
                    Some(subgroup_size),
                    MatrixLayoutTransparency::OpaqueCooperative,
                )),
                Some(coop_layout),
                reqs,
                false,
            );
        }
    }

    if has_int_dot && matches!(planes.code_semantics, CodeSemantics::SignedI8) {
        push_verified_recipe(
            out,
            format.clone(),
            OperandView::DirectNative(MatrixElem::S8),
            fold,
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        );
    }

    push_swar_recipes(format, fold, DecodePlacement::InRegister, has_bf16, &[], out);
    push_swar_recipes(format, fold, DecodePlacement::SharedTile, has_bf16, &[], out);

    let has_in_reg = out
        .iter()
        .any(|r| r.placement() == DecodePlacement::InRegister);
    let has_shared = out
        .iter()
        .any(|r| r.placement() == DecodePlacement::SharedTile);
    if !has_in_reg || !has_shared {
        let view = match planes.code_semantics {
            CodeSemantics::FloatE2M1 => OperandView::NativeUnpack {
                from: NarrowCode::E2M1,
                to: PackedFloat::F16x2,
            },
            CodeSemantics::FloatE4M3 => OperandView::NativeUnpack {
                from: NarrowCode::E4M3,
                to: PackedFloat::F16x2,
            },
            _ => OperandView::ScalarDecoded(DType::F32),
        };
        if !has_in_reg {
            push_verified_recipe(
                out,
                format.clone(),
                view,
                fold,
                DecodePlacement::InRegister,
                None,
                None,
                vec![],
                false,
            );
        }
        if !has_shared {
            push_verified_recipe(
                out,
                format.clone(),
                view,
                fold,
                DecodePlacement::SharedTile,
                None,
                None,
                vec![],
                false,
            );
        }
    }
}

fn derive_cpu_recipes(
    format: &OperandFormat,
    fold: Option<GroupFold>,
    has_sme2: bool,
    has_neon_sdot: bool,
    has_avx512_vnni: bool,
    out: &mut Vec<ExecutableOperandRecipe>,
) {
    let mut reqs = Vec::new();
    if has_sme2 {
        reqs.push(BindRequirement::CpuSme2StreamingActive);
    }

    if let RepresentationKind::Dense(dtype) = format.kind() {
        let elem = match dtype {
            DType::F16 => Some(MatrixElem::F16),
            DType::BF16 => Some(MatrixElem::BF16),
            DType::F32 => Some(MatrixElem::F32),
            _ => None,
        };
        if let Some(elem) = elem {
            push_verified_recipe(
                out,
                format.clone(),
                OperandView::DirectNative(elem),
                None,
                DecodePlacement::InRegister,
                None,
                None,
                reqs.clone(),
                false,
            );
            if has_sme2 {
                push_verified_recipe(
                    out,
                    format.clone(),
                    OperandView::DirectNative(elem),
                    None,
                    DecodePlacement::InRegister,
                    Some(MatrixAtomSpec::new_dense(
                        16,
                        16,
                        1,
                        elem,
                        elem,
                        MatrixElem::F32,
                        MatrixAtomScope::Thread,
                        None,
                        MatrixLayoutTransparency::ExplicitLaneMap,
                    )),
                    None,
                    reqs,
                    false,
                );
            }
        } else {
            push_verified_recipe(
                out,
                format.clone(),
                OperandView::ScalarDecoded(*dtype),
                None,
                DecodePlacement::InRegister,
                None,
                None,
                reqs,
                false,
            );
        }
        return;
    }

    let Some(planes) = format.planes() else {
        push_verified_recipe(
            out,
            format.clone(),
            OperandView::ScalarDecoded(DType::F32),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            reqs,
            false,
        );
        return;
    };

    if has_sme2 || has_neon_sdot || has_avx512_vnni {
        if matches!(planes.code_semantics, CodeSemantics::SignedI8) {
            push_verified_recipe(
                out,
                format.clone(),
                OperandView::DirectNative(MatrixElem::S8),
                fold,
                DecodePlacement::InRegister,
                None,
                None,
                reqs.clone(),
                false,
            );
            if has_sme2 {
                push_verified_recipe(
                    out,
                    format.clone(),
                    OperandView::DirectNative(MatrixElem::S8),
                    fold,
                    DecodePlacement::InRegister,
                    Some(MatrixAtomSpec::new_dense(
                        16,
                        16,
                        4,
                        MatrixElem::S8,
                        MatrixElem::S8,
                        MatrixElem::S32,
                        MatrixAtomScope::Thread,
                        None,
                        MatrixLayoutTransparency::ExplicitLaneMap,
                    )),
                    None,
                    reqs.clone(),
                    false,
                );
            }
        }
        let mut cpu_s8_specs: Vec<Option<MatrixAtomSpec>> = vec![None];
        if has_sme2 {
            cpu_s8_specs.push(Some(MatrixAtomSpec::new_dense(
                16,
                16,
                4,
                MatrixElem::S8,
                MatrixElem::S8,
                MatrixElem::S32,
                MatrixAtomScope::Thread,
                None,
                MatrixLayoutTransparency::ExplicitLaneMap,
            )));
        }
        push_exact_signed_i8_recipes(
            format,
            planes,
            fold,
            DecodePlacement::InRegister,
            &cpu_s8_specs,
            None,
            &reqs,
            out,
        );
        if matches!(planes.code_semantics, CodeSemantics::SignedI8) {
            return;
        }
    }

    push_verified_recipe(
        out,
        format.clone(),
        OperandView::ScalarDecoded(DType::F32),
        fold,
        DecodePlacement::InRegister,
        None,
        None,
        reqs,
        false,
    );
}

#[cfg(test)]
mod block_scale_mma_tests {
    use super::*;

    #[test]
    fn block_scale_mma_requirements_generalizes_nvfp4_mxfp4_mxfp8() {
        let gguf_nvfp4 = OperandFormat::from_registry_name("gguf_nvfp4").unwrap();
        assert_eq!(
            gguf_nvfp4.block_scale_mma_requirements(MatrixElem::NvFp4),
            Some(vec![BindRequirement::NvFp4ScaleBit7Clear])
        );
        assert_eq!(gguf_nvfp4.block_scale_mma_requirements(MatrixElem::MxFp4), None);

        let mma16_nvfp4 = OperandFormat::from_registry_name("nvfp4g16a4@mma16").unwrap();
        assert_eq!(
            mma16_nvfp4.block_scale_mma_requirements(MatrixElem::NvFp4),
            Some(vec![BindRequirement::NvFp4ScaleBit7Clear])
        );

        let non_mma_nvfp4 = OperandFormat::from_registry_name("nvfp4g16@mma16").unwrap();
        assert_eq!(non_mma_nvfp4.block_scale_mma_requirements(MatrixElem::NvFp4), None);

        let mxfp4 = OperandFormat::from_registry_name("mxfp4g32").unwrap();
        assert_eq!(
            mxfp4.block_scale_mma_requirements(MatrixElem::MxFp4),
            Some(vec![])
        );
        assert_eq!(mxfp4.block_scale_mma_requirements(MatrixElem::NvFp4), None);

        let mxfp8_packed = OperandFormat::from_registry_name("mxfp8g32").unwrap();
        assert_eq!(
            mxfp8_packed.block_scale_mma_requirements(MatrixElem::MxFp8),
            Some(vec![])
        );
        let mxfp8 = OperandFormat::from_registry_name("mxfp8g32@mma16").unwrap();
        assert_eq!(
            mxfp8.block_scale_mma_requirements(MatrixElem::MxFp8),
            Some(vec![])
        );
        assert_eq!(mxfp8.block_scale_mma_requirements(MatrixElem::NvFp4), None);

        // `ExecutableOperandRecipe::try_new` enforces block_scaled compatibility for all block-scaled MatrixElems.
        let mxfp4_spec = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 64,
            a: MatrixElem::MxFp4,
            b: MatrixElem::MxFp4,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::BlockScaled {
                group_elems: 32,
                scale_vec_factor: 2,
                scale_format: MatrixScaleFormat::Ue8m0,
            },
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let ok = ExecutableOperandRecipe::try_new(
            mxfp4,
            OperandView::DirectNative(MatrixElem::MxFp4),
            None,
            DecodePlacement::SharedTile,
            Some(mxfp4_spec.clone()),
            None,
            vec![],
            false,
        );
        assert!(ok.is_ok(), "mxfp4g32 must be accepted for MxFp4 block-scaled MMA");

        let bad = ExecutableOperandRecipe::try_new(
            gguf_nvfp4,
            OperandView::DirectNative(MatrixElem::MxFp4),
            None,
            DecodePlacement::SharedTile,
            Some(mxfp4_spec),
            None,
            vec![],
            false,
        );
        assert!(bad.is_err(), "gguf_nvfp4 must be rejected for MxFp4 MMA");
    }

    #[test]
    fn derive_recipes_emits_all_hardware_legal_recipes_across_batch_m_without_cutoff() {
        let sm120 = |batch_m| {
            TargetCapabilities::from_backend(
                BackendTarget::Cuda {
                    sm_arch: 120,
                    has_nvfp4_mma: true,
                    has_dp4a: true,
                    has_bf16: true,
                },
                batch_m,
            )
        };

        let nvfp4 = OperandFormat::from_registry_name("gguf_nvfp4").unwrap();
        for m in [1u32, 8, 12, 16, 64] {
            let recs = derive_recipes(&nvfp4, sm120(m));
            assert!(
                recs.iter().any(|r| {
                    r.placement() == DecodePlacement::InRegister && r.mma().is_none()
                }),
                "M={m}: must emit InRegister decode recipe without batch_m suppression"
            );
            assert!(
                recs.iter().any(|r| {
                    r.view() == OperandView::DirectNative(MatrixElem::NvFp4) && r.mma().is_some()
                }),
                "M={m}: must emit DirectNative NVFP4 MMA recipe without batch_m suppression"
            );
            // Recipe ordering is batch_m-invariant: `seismic-operand` emits all
            // hardware-legal recipes without a `batch_m` heuristic cutoff.
            assert_eq!(recs, derive_recipes(&nvfp4, sm120(1)));
        }

        // Dense F16 also emits both InRegister and SharedTile MMA at all batch sizes.
        let f16 = OperandFormat::from_registry_name("f16").unwrap();
        for m in [1u32, 8, 12, 64] {
            let recs = derive_recipes(&f16, sm120(m));
            assert!(recs.iter().any(|r| r.placement() == DecodePlacement::InRegister && r.mma().is_none()));
            assert!(recs.iter().any(|r| r.placement() == DecodePlacement::SharedTile && r.mma().is_some()));
        }

        // Metal M4 Q4K emits both InRegister SWAR and G2 PackedLanes MMA at M=1 and M=64.
        let q4k = OperandFormat::from_registry_name("q4k").unwrap();
        for m in [1u32, 64] {
            let m4_caps = TargetCapabilities::from_backend(
                BackendTarget::Metal {
                    gpu_family: 10,
                    has_simdgroup_matrix: true,
                    has_nax_int8: false,
                    has_bf16: true,
                },
                m,
            );
            let recs = derive_recipes(&q4k, m4_caps);
            assert!(recs.iter().any(|r| r.placement() == DecodePlacement::InRegister && r.mma().is_none()));
            assert!(recs.iter().any(|r| matches!(r.view(), OperandView::PackedLanes { .. }) && r.mma().is_some()));
        }
    }

    #[test]
    fn exact_signed_i8_scale2_nvfp4_cpu_oracle_parity() {
        const E2M1_REF: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        // 1. Exhaustive bit-exact check for all 16 E2M1 nibbles: E2M1(n) * 2 == exact i8.
        for nib in 0u8..16 {
            let exact_i8 = e2m1_nibble_to_exact_i8_x2(nib);
            assert_eq!(
                f32::from(exact_i8),
                E2M1_REF[nib as usize] * 2.0,
                "nibble {nib:#x}: E2M1*2 must be exact integer"
            );
            assert!(
                (-12..=12).contains(&exact_i8),
                "nibble {nib:#x} out of [-12, 12]: {exact_i8}"
            );
        }

        // 2. Multi-group dot-product parity: `0.5 * scale_w * scale_x * sum(q_x * w_i8)`
        //    vs reference `sum(x * (scale_w * E2M1(nib)))` across 4 groups (K = 64).
        let scales_w = [0.25f32, 1.5, 0.0625, 3.75];
        let mut nibs = [0u8; 64];
        let mut xs = [0.0f32; 64];
        for k in 0..64 {
            nibs[k] = ((k * 7 + 3) & 0xF) as u8;
            xs[k] = ((k as f32) * 0.13 - 4.0).sin() * 2.5;
        }

        let mut ref_sum = 0.0f64;
        let mut deq_x_ref_sum = 0.0f64;
        let mut l1_w_amax = 0.0f64;
        let mut i8_sum = 0.0f64;
        for g in 0..4 {
            let sw = scales_w[g];
            let x_slice = &xs[g * 16..(g + 1) * 16];
            let n_slice = &nibs[g * 16..(g + 1) * 16];
            let amax = x_slice.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let sx = amax / 127.0;
            let inv_sx = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let mut int_dot: i32 = 0;
            for i in 0..16 {
                let w_f = sw * E2M1_REF[n_slice[i] as usize];
                ref_sum += f64::from(x_slice[i]) * f64::from(w_f);

                let qx = (x_slice[i] * inv_sx).round().clamp(-127.0, 127.0) as i8;
                let qw = e2m1_nibble_to_exact_i8_x2(n_slice[i]);
                deq_x_ref_sum += f64::from(f32::from(qx) * sx) * f64::from(w_f);
                l1_w_amax += f64::from(w_f.abs()) * f64::from(sx * 0.5);
                int_dot += i32::from(qx) * i32::from(qw);
            }
            assert!(
                (-24_384..=24_384).contains(&int_dot),
                "16-elem dot product must fit in i23 SWAR range"
            );
            i8_sum += f64::from(int_dot) * f64::from(0.5 * sw * sx);
        }

        // Exactness of E2M1×2 -> i8 + `0.5 * scale_w * scale_x` fold: zero weight quantization error!
        let exact_err = (deq_x_ref_sum - i8_sum).abs();
        assert!(
            exact_err < 1e-4,
            "E2M1×2 -> ExactSignedI8 fold must be exact vs quantized-X reference: ref={deq_x_ref_sum}, i8={i8_sum}, err={exact_err}"
        );
        // Against unquantized F32 X: error is strictly within the analytical i8 rounding bound.
        let total_err = (ref_sum - i8_sum).abs();
        assert!(
            total_err <= l1_w_amax + 1e-4,
            "total error {total_err} exceeded analytical i8 activation quantization bound {l1_w_amax}"
        );

        // 3. Verify derive_recipes emits ExactSignedI8 for gguf_nvfp4 on Vulkan INT8 coopmat & Metal M5 NAX.
        let nvfp4 = OperandFormat::from_registry_name("gguf_nvfp4").unwrap();
        let vk_caps = TargetCapabilities::from_backend(
            BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: true,
                has_int_dot: true,
                has_bf16: false,
            },
            64,
        );
        let vk_recs = derive_recipes(&nvfp4, vk_caps);
        assert!(vk_recs.iter().any(|r| {
            matches!(r.view(), OperandView::ExactSignedI8 { code_multiplier: 2 })
                && r.mma().is_some_and(|m| m.k == 16 && m.a == MatrixElem::S8 && m.b == MatrixElem::S8)
        }));
    }

    #[test]
    fn exact_recipe_preserves_source_format_without_mma() {
        for name in ["f16", "bf16", "f32", "q8_0"] {
            let format = OperandFormat::from_registry_name(name).unwrap();
            let recipe = derive_exact_recipe(&format);
            assert!(recipe.exact_legal);
            assert_eq!(recipe.format(), &format);
            assert_eq!(recipe.view(), OperandView::ScalarDecoded(DType::F32));
            assert!(recipe.mma().is_none());
        }
    }

    #[test]
    fn universal_exact_signed_i8_recipes_emitted_across_all_four_backends() {
        let formats: &[(&str, u8)] = &[
            ("q8g32s", 1),
            ("q4g32s", 1),
            ("q4k", 1),
            ("q6k", 1),
            ("nvfp4g16a4", 2),
            ("mxfp4g32", 2),
        ];

        let cuda_caps = TargetCapabilities::from_backend(
            BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            64,
        );
        let metal_caps = TargetCapabilities::from_backend(
            BackendTarget::Metal {
                gpu_family: 10,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
                has_bf16: true,
            },
            64,
        );
        let vulkan_caps = TargetCapabilities::from_backend(
            BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: true,
                has_int_dot: true,
                has_bf16: false,
            },
            64,
        );
        let cpu_caps = TargetCapabilities::from_backend(
            BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: false,
                has_avx512_vnni: true,
            },
            64,
        );

        for &(name, expected_mult) in formats {
            let fmt = OperandFormat::from_registry_name(name)
                .unwrap_or_else(|e| panic!("resolve {name}: {e}"));
            let expected_view = OperandView::ExactSignedI8 {
                code_multiplier: expected_mult,
            };

            let cuda_recs = derive_recipes(&fmt, cuda_caps.clone());
            assert!(
                cuda_recs.iter().any(|r| {
                    r.view() == expected_view
                        && r.mma().is_some_and(|m| {
                            m.m == 16
                                && m.n == 8
                                && m.k == 32
                                && m.a == MatrixElem::S8
                                && m.b == MatrixElem::S8
                                && m.acc == MatrixElem::S32
                                && !m.is_block_scaled()
                        })
                }),
                "CUDA 16x8x32 ExactSignedI8({expected_mult}) missing for {name}"
            );

            let metal_recs = derive_recipes(&fmt, metal_caps.clone());
            assert!(
                metal_recs.iter().any(|r| {
                    r.view() == expected_view
                        && r.mma().is_some_and(|m| {
                            m.m == 32
                                && m.n == 32
                                && m.k == 32
                                && m.a == MatrixElem::S8
                                && m.b == MatrixElem::S8
                                && m.acc == MatrixElem::S32
                                && !m.is_block_scaled()
                        })
                }),
                "Metal NAX 32x32x32 ExactSignedI8({expected_mult}) missing for {name}"
            );

            let vk_recs = derive_recipes(&fmt, vulkan_caps.clone());
            assert!(
                vk_recs.iter().any(|r| {
                    r.view() == expected_view
                        && r.mma().is_some_and(|m| {
                            m.m == 16
                                && m.n == 16
                                && m.k == 16
                                && m.a == MatrixElem::S8
                                && m.b == MatrixElem::S8
                                && m.acc == MatrixElem::S32
                                && !m.is_block_scaled()
                        })
                }),
                "Vulkan 16x16x16 ExactSignedI8({expected_mult}) missing for {name}"
            );
            assert!(
                vk_recs.iter().any(|r| {
                    r.view() == expected_view
                        && r.mma().is_some_and(|m| {
                            m.m == 16
                                && m.n == 16
                                && m.k == 32
                                && m.a == MatrixElem::S8
                                && m.b == MatrixElem::S8
                                && m.acc == MatrixElem::S32
                                && !m.is_block_scaled()
                        })
                }),
                "Vulkan 16x16x32 ExactSignedI8({expected_mult}) missing for {name}"
            );

            let cpu_recs = derive_recipes(&fmt, cpu_caps.clone());
            assert!(
                cpu_recs
                    .iter()
                    .any(|r| r.view() == expected_view && r.placement() == DecodePlacement::InRegister),
                "CPU AVX-512 VNNI ExactSignedI8({expected_mult}) missing for {name}"
            );
        }
    }

    #[test]
    fn sm86_nvfp4_mma16_gets_f16_bf16_m16n8k16_recipes_without_direct_nvfp4() {
        let sm86_caps = TargetCapabilities::from_backend(
            BackendTarget::Cuda {
                sm_arch: 86,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            64,
        );
        let sm120_caps = TargetCapabilities::from_backend(
            BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            64,
        );
        let f16_mma = MatrixAtomSpec::new_dense(
            16,
            8,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let bf16_mma = MatrixAtomSpec::new_dense(
            16,
            8,
            16,
            MatrixElem::BF16,
            MatrixElem::BF16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        );

        let fmt = OperandFormat::from_registry_name("nvfp4g16@mma16").unwrap();
        let recs_86 = derive_recipes(&fmt, sm86_caps.clone());
        assert!(
            recs_86.iter().any(|r| {
                r.placement() == DecodePlacement::SharedTile
                    && r.mma() == Some(&f16_mma)
                    && matches!(
                        r.view(),
                        OperandView::NativeUnpack {
                            from: NarrowCode::E2M1,
                            to: PackedFloat::F16x2
                        }
                    )
            }),
            "sm_86 nvfp4g16@mma16 must emit SharedTile F16 m16n8k16 recipe"
        );
        assert!(
            recs_86.iter().any(|r| {
                r.placement() == DecodePlacement::SharedTile
                    && r.mma() == Some(&bf16_mma)
                    && matches!(
                        r.view(),
                        OperandView::NativeUnpack {
                            from: NarrowCode::E2M1,
                            to: PackedFloat::BF16x2
                        }
                    )
            }),
            "sm_86 nvfp4g16@mma16 must emit SharedTile BF16 m16n8k16 recipe"
        );
        assert!(
            recs_86.iter().any(|r| {
                r.placement() == DecodePlacement::InRegister && r.mma() == Some(&f16_mma)
            }),
            "sm_86 nvfp4g16@mma16 must emit InRegister F16 m16n8k16 recipe"
        );
        assert!(
            !recs_86
                .iter()
                .any(|r| matches!(r.view(), OperandView::DirectNative(MatrixElem::NvFp4))),
            "sm_86 must never emit DirectNative(NvFp4)"
        );

        let fmt_a4 = OperandFormat::from_registry_name("nvfp4g16a4@mma16").unwrap();
        let recs_a4_86 = derive_recipes(&fmt_a4, sm86_caps);
        assert!(
            recs_a4_86
                .iter()
                .any(|r| r.placement() == DecodePlacement::SharedTile && r.mma() == Some(&bf16_mma)),
            "sm_86 nvfp4g16a4@mma16 must emit SharedTile BF16 m16n8k16 recipe"
        );
        assert!(
            !recs_a4_86
                .iter()
                .any(|r| matches!(r.view(), OperandView::DirectNative(MatrixElem::NvFp4))),
            "sm_86 nvfp4g16a4@mma16 must not emit DirectNative(NvFp4)"
        );
        let recs_a4_120 = derive_recipes(&fmt_a4, sm120_caps);
        assert!(
            recs_a4_120
                .iter()
                .any(|r| matches!(r.view(), OperandView::DirectNative(MatrixElem::NvFp4))),
            "sm_120 nvfp4g16a4@mma16 must still emit DirectNative(NvFp4)"
        );
    }

    #[test]
    fn sm80_sm86_sm89_float_e2m1_selects_shared_tile_w4a16_m16n8k16_and_sm120_keeps_native_fp4() {
        let bf16_mma = MatrixAtomSpec::new_dense(
            16,
            8,
            16,
            MatrixElem::BF16,
            MatrixElem::BF16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let f16_mma = MatrixAtomSpec::new_dense(
            16,
            8,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let nvfp4_mma = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 64,
            a: MatrixElem::NvFp4,
            b: MatrixElem::NvFp4,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::BlockScaled {
                group_elems: 16,
                scale_vec_factor: 4,
                scale_format: MatrixScaleFormat::Ue4m3,
            },
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };

        for sm_arch in [80u16, 86, 89] {
            let caps = TargetCapabilities::from_backend(
                BackendTarget::Cuda {
                    sm_arch,
                    has_nvfp4_mma: false,
                    has_dp4a: true,
                    has_bf16: true,
                },
                64,
            );
            // NVFP4 formats (F16-safe UE4M3 scales) admit BOTH BF16 and F16 SharedTile W4A16 m16n8k16.
            for fmt_name in ["gguf_nvfp4", "nvfp4g16a4", "nvfp4g16@mma16", "nvfp4g16a4@mma16"] {
                let fmt = OperandFormat::from_registry_name(fmt_name).unwrap();
                let recs = derive_recipes(&fmt, caps.clone());
                assert!(
                    recs.iter().any(|r| {
                        r.placement() == DecodePlacement::SharedTile
                            && r.mma() == Some(&bf16_mma)
                            && matches!(
                                r.view(),
                                OperandView::NativeUnpack {
                                    from: NarrowCode::E2M1,
                                    to: PackedFloat::BF16x2
                                }
                            )
                    }),
                    "sm_{sm_arch} {fmt_name} must admit SharedTile W4A16 BF16 m16n8k16"
                );
                assert!(
                    recs.iter().any(|r| {
                        r.placement() == DecodePlacement::SharedTile
                            && r.mma() == Some(&f16_mma)
                            && matches!(
                                r.view(),
                                OperandView::NativeUnpack {
                                    from: NarrowCode::E2M1,
                                    to: PackedFloat::F16x2
                                }
                            )
                    }),
                    "sm_{sm_arch} {fmt_name} must admit SharedTile W4A16 F16 m16n8k16"
                );
                assert!(
                    !recs
                        .iter()
                        .any(|r| matches!(r.view(), OperandView::DirectNative(MatrixElem::NvFp4))),
                    "sm_{sm_arch} {fmt_name} must never emit DirectNative(NvFp4)"
                );
            }
            // MXFP4 (E8M0 scales exceed F16 range) admits SharedTile W4A16 BF16 m16n8k16 without F16 overflow.
            let mxfp4 = OperandFormat::from_registry_name("mxfp4g32").unwrap();
            let mx_recs = derive_recipes(&mxfp4, caps);
            assert!(
                mx_recs.iter().any(|r| {
                    r.placement() == DecodePlacement::SharedTile
                        && r.mma() == Some(&bf16_mma)
                        && matches!(
                            r.view(),
                            OperandView::NativeUnpack {
                                from: NarrowCode::E2M1,
                                to: PackedFloat::BF16x2
                            }
                        )
                }),
                "sm_{sm_arch} mxfp4g32 must admit SharedTile W4A16 BF16 m16n8k16"
            );
            assert!(
                !mx_recs
                    .iter()
                    .any(|r| r.placement() == DecodePlacement::SharedTile && r.mma() == Some(&f16_mma)),
                "sm_{sm_arch} mxfp4g32 must not admit F16 m16n8k16 (E8M0 scale exceeds F16 max)"
            );
        }

        // SM120 keeps native block-scaled NVFP4 m16n8k64 intact.
        let sm120_caps = TargetCapabilities::from_backend(
            BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            64,
        );
        for fmt_name in ["gguf_nvfp4", "nvfp4g16a4@mma16"] {
            let fmt = OperandFormat::from_registry_name(fmt_name).unwrap();
            let recs = derive_recipes(&fmt, sm120_caps.clone());
            assert!(
                recs.iter().any(|r| {
                    r.placement() == DecodePlacement::SharedTile
                        && r.view() == OperandView::DirectNative(MatrixElem::NvFp4)
                        && r.mma() == Some(&nvfp4_mma)
                }),
                "sm_120 {fmt_name} must keep DirectNative(NvFp4) m16n8k64 intact"
            );
        }
    }

    #[test]
    fn metal32_m4_pro_emits_8x8x8_shared_tile_bf16_and_f16_recipes() {
        let m4_pro_caps = TargetCapabilities::from_backend(
            BackendTarget::Metal {
                gpu_family: 9,
                has_simdgroup_matrix: true,
                has_nax_int8: false,
                has_bf16: true,
            },
            64,
        );
        let sg_bf16 = MatrixAtomSpec::new_dense(
            8,
            8,
            8,
            MatrixElem::BF16,
            MatrixElem::BF16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::OpaqueCooperative,
        );
        let sg_f16 = MatrixAtomSpec::new_dense(
            8,
            8,
            8,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::OpaqueCooperative,
        );
        let sg_layout = Some(LinearLayoutF2::metal_simdgroup_8x8());

        // q8g32s (Q8_0): emits SharedTile 8x8x8 BF16 (NativeUnpack S8->BF16x2), no 32x32x32 NAX.
        let q8 = OperandFormat::from_registry_name("gguf_q8_0").unwrap();
        let q8_recs = derive_recipes(&q8, m4_pro_caps.clone());
        assert!(
            q8_recs.iter().any(|r| {
                r.placement() == DecodePlacement::SharedTile
                    && r.mma() == Some(&sg_bf16)
                    && r.tile_layout() == sg_layout.as_ref()
                    && matches!(
                        r.view(),
                        OperandView::NativeUnpack {
                            from: NarrowCode::S8,
                            to: PackedFloat::BF16x2
                        }
                    )
            }),
            "M4 Pro q8g32s must emit SharedTile 8x8x8 BF16 recipe, got: {q8_recs:?}"
        );
        assert!(
            !q8_recs.iter().any(|r| r.mma().is_some_and(|m| m.m == 32)),
            "M4 Pro (non-NAX) must not emit 32x32x32 NAX recipes"
        );

        // q4g32s (Q4_0): DirectF16 scale * 8 can exceed F16 max, so BF16 8x8x8 is emitted.
        let q4 = OperandFormat::from_registry_name("gguf_q4_0").unwrap();
        let q4_recs = derive_recipes(&q4, m4_pro_caps.clone());
        assert!(
            q4_recs.iter().any(|r| {
                r.placement() == DecodePlacement::SharedTile
                    && r.mma() == Some(&sg_bf16)
                    && r.tile_layout() == sg_layout.as_ref()
                    && matches!(
                        r.view(),
                        OperandView::SwarPacked {
                            target: PackedFloat::BF16x2,
                            ..
                        }
                    )
            }),
            "M4 Pro q4g32s must emit SharedTile 8x8x8 BF16 recipe, got: {q4_recs:?}"
        );

        // gguf_nvfp4: UE4M3 scale * 6 = 2688 fits F16, so BOTH 8x8x8 BF16 and 8x8x8 F16 are emitted.
        let nvfp4 = OperandFormat::from_registry_name("gguf_nvfp4").unwrap();
        let nvfp4_recs = derive_recipes(&nvfp4, m4_pro_caps);
        assert!(
            nvfp4_recs.iter().any(|r| {
                r.placement() == DecodePlacement::SharedTile
                    && r.mma() == Some(&sg_bf16)
                    && r.tile_layout() == sg_layout.as_ref()
                    && matches!(
                        r.view(),
                        OperandView::NativeUnpack {
                            from: NarrowCode::E2M1,
                            to: PackedFloat::BF16x2
                        }
                    )
            }),
            "M4 Pro gguf_nvfp4 must emit SharedTile 8x8x8 BF16 recipe, got: {nvfp4_recs:?}"
        );
        assert!(
            nvfp4_recs.iter().any(|r| {
                r.placement() == DecodePlacement::SharedTile
                    && r.mma() == Some(&sg_f16)
                    && r.tile_layout() == sg_layout.as_ref()
                    && matches!(
                        r.view(),
                        OperandView::NativeUnpack {
                            from: NarrowCode::E2M1,
                            to: PackedFloat::F16x2
                        }
                    )
            }),
            "M4 Pro gguf_nvfp4 must emit SharedTile 8x8x8 F16 recipe, got: {nvfp4_recs:?}"
        );
    }

    #[test]
    fn metal_apple8_m2_pro_emits_8x8x8_shared_tile_f32_when_no_bf16_and_f16_overflows() {
        let m2_pro_caps = TargetCapabilities::from_backend(
            BackendTarget::Metal {
                gpu_family: 8,
                has_simdgroup_matrix: true,
                has_nax_int8: false,
                has_bf16: false,
            },
            64,
        );
        let sg_f32 = MatrixAtomSpec::new_dense(
            8,
            8,
            8,
            MatrixElem::F32,
            MatrixElem::F32,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::OpaqueCooperative,
        );
        let sg_f16 = MatrixAtomSpec::new_dense(
            8,
            8,
            8,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::OpaqueCooperative,
        );
        let sg_layout = Some(LinearLayoutF2::metal_simdgroup_8x8());

        // q8g32s (gguf_q8_0) and q4g32s (gguf_q4_0): decoded range exceeds F16, and !has_bf16,
        // so Apple7/8 emits BOTH:
        // - SharedTile 8x8x8 F16 WITH `BindRequirement::DecodedWeightFitsF16` (for A=F16), and
        // - SharedTile 8x8x8 F32 ScalarDecoded(F32) fallback (for A=F32/BF16), with NO BF16 recipes.
        for repr_name in ["gguf_q8_0", "gguf_q4_0"] {
            let fmt = OperandFormat::from_registry_name(repr_name).unwrap();
            let recs = derive_recipes(&fmt, m2_pro_caps.clone());
            assert!(
                recs.iter().any(|r| {
                    r.placement() == DecodePlacement::SharedTile
                        && r.mma() == Some(&sg_f32)
                        && r.tile_layout() == sg_layout.as_ref()
                        && r.view() == OperandView::ScalarDecoded(DType::F32)
                        && !r.bind_requirements().contains(&BindRequirement::DecodedWeightFitsF16)
                }),
                "Apple8 {repr_name} must emit SharedTile 8x8x8 F32 ScalarDecoded(F32) fallback recipe, got: {recs:?}"
            );
            assert!(
                recs.iter().any(|r| {
                    r.placement() == DecodePlacement::SharedTile
                        && r.mma() == Some(&sg_f16)
                        && r.tile_layout() == sg_layout.as_ref()
                        && r.bind_requirements().contains(&BindRequirement::DecodedWeightFitsF16)
                }),
                "Apple8 {repr_name} must emit SharedTile 8x8x8 F16 recipe gated by DecodedWeightFitsF16, got: {recs:?}"
            );
            assert!(
                !recs.iter().any(|r| r.mma().is_some_and(|m| m.b == MatrixElem::BF16)),
                "Apple8 (!has_bf16) {repr_name} must not emit BF16 MMA recipes"
            );
        }

        // gguf_nvfp4: decoded range fits F16, so Apple8 emits 8x8x8 F16 (not ScalarDecoded(F32)).
        let nvfp4 = OperandFormat::from_registry_name("gguf_nvfp4").unwrap();
        let nvfp4_recs = derive_recipes(&nvfp4, m2_pro_caps);
        assert!(
            nvfp4_recs.iter().any(|r| {
                r.placement() == DecodePlacement::SharedTile
                    && r.mma() == Some(&sg_f16)
                    && r.tile_layout() == sg_layout.as_ref()
            }),
            "Apple8 gguf_nvfp4 must emit SharedTile 8x8x8 F16 recipe, got: {nvfp4_recs:?}"
        );
        assert!(
            !nvfp4_recs.iter().any(|r| {
                r.placement() == DecodePlacement::SharedTile
                    && r.mma() == Some(&sg_f32)
                    && r.view() == OperandView::ScalarDecoded(DType::F32)
            }),
            "Apple8 gguf_nvfp4 fits F16 and must not emit ScalarDecoded(F32) SharedTile"
        );
    }

    #[test]
    fn packed_dot_spec_structural_overflow_laws() {
        // AVX2 vpmaddubsw: 2-lane u8*s8 -> saturating s16 intermediate.
        let avx2_maddubs = PackedDotSpec {
            lanes_per_acc: 2,
            input_bits: 8,
            intermediate_bits: 16,
            acc_bits: 16,
            saturates_intermediate: true,
            saturates_acc: false,
            packed_4x8_input: false,
            hardware_accelerated: true,
            sign_modes: vec![PackedDotSignMode::MixedSignedness],
        };
        // u4 [0, 15] x s8 [-128, 127] => [-3840, 3810] fits s16.
        assert!(avx2_maddubs.is_intermediate_overflow_free(0, 15, -128, 127));
        // u7 [0, 127] x s8 [-128, 127] => [-32512, 32258] fits s16.
        assert!(avx2_maddubs.is_intermediate_overflow_free(0, 127, -128, 127));
        // Full u8 [0, 255] x s8 [-128, 127] => [-65280, 64770] saturates s16!
        assert!(!avx2_maddubs.is_intermediate_overflow_free(0, 255, -128, 127));

        // Base NEON vmlal_s8 (2-step s8*s8 into s16): (-128)*(-128)*2 = +32768 > 32767 wraps!
        let neon_vmlal_2 = PackedDotSpec {
            lanes_per_acc: 2,
            input_bits: 8,
            intermediate_bits: 16,
            acc_bits: 16,
            saturates_intermediate: false,
            saturates_acc: false,
            packed_4x8_input: false,
            hardware_accelerated: true,
            sign_modes: vec![PackedDotSignMode::SignedSigned],
        };
        assert!(!neon_vmlal_2.is_intermediate_overflow_free(-128, 127, -128, 127));

        // AVX-512 VNNI vpdpbusd: 4-lane u8*s8 -> non-saturating s32.
        let vnni = PackedDotSpec {
            lanes_per_acc: 4,
            input_bits: 8,
            intermediate_bits: 32,
            acc_bits: 32,
            saturates_intermediate: false,
            saturates_acc: false,
            packed_4x8_input: false,
            hardware_accelerated: true,
            sign_modes: vec![PackedDotSignMode::MixedSignedness],
        };
        assert!(vnni.is_intermediate_overflow_free(0, 255, -128, 127));

        // Per-tuple acceleration: signed accelerated, mixed emulated -> mixed rejected by has_safe_packed_dot.
        let caps = TargetCapabilities::default().with_packed_dots(vec![
            PackedDotSpec {
                lanes_per_acc: 4,
                input_bits: 8,
                intermediate_bits: 32,
                acc_bits: 32,
                saturates_intermediate: false,
                saturates_acc: false,
                packed_4x8_input: true,
                hardware_accelerated: true,
                sign_modes: vec![PackedDotSignMode::SignedSigned],
            },
            PackedDotSpec {
                lanes_per_acc: 4,
                input_bits: 8,
                intermediate_bits: 32,
                acc_bits: 32,
                saturates_intermediate: false,
                saturates_acc: false,
                packed_4x8_input: true,
                hardware_accelerated: false,
                sign_modes: vec![PackedDotSignMode::MixedSignedness],
            },
        ]);
        assert!(caps.has_safe_packed_dot(PackedDotSignMode::SignedSigned, -128, 127, -128, 127));
        assert!(!caps.has_safe_packed_dot(PackedDotSignMode::MixedSignedness, 0, 255, -128, 127));
    }

    #[test]
    fn enumerated_matrix_atoms_support_arbitrary_shapes_and_mode_edges() {
        // Non-16x16x16 Vulkan cooperative matrix (e.g. Intel Xe 8x16x32 F16 -> F32).
        let caps = TargetCapabilities::from_backend(
            BackendTarget::Vulkan {
                subgroup_size: 16,
                has_coop_mat: false,
                has_int8_coop_mat: false,
                has_int_dot: true,
                has_bf16: false,
            },
            64,
        )
        .with_subgroup(
            SubgroupContract::RequestableSet {
                sizes: vec![8, 16, 32],
                require_full_subgroups: true,
            },
            SubgroupOps::FULL,
        )
        .with_matrix_atoms(vec![MatrixAtomSpec {
            m: 8,
            n: 16,
            k: 32,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(16),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
                            loader_a: None,
                            loader_b: None,
        }]);

        let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
        let recs = derive_recipes(&f16_fmt, caps);
        assert!(
            recs.iter().any(|r| {
                r.mma().is_some_and(|m| {
                    m.m == 8
                        && m.n == 16
                        && m.k == 32
                        && m.a == MatrixElem::F16
                        && m.b == MatrixElem::F16
                        && m.acc == MatrixElem::F32
                        && !m.is_block_scaled()
                })
                    && r.bind_requirements()
                        .contains(&BindRequirement::VulkanCoopMatScope { subgroup_size: 16 })
            }),
            "enumerated 8x16x32 F16 matrix atom must produce a corresponding recipe"
        );

        // Stateful CPU AMX tilecfg mode edge linkage.
        let amx_caps = TargetCapabilities::from_backend(
            BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: false,
                has_avx512_vnni: true,
            },
            64,
        )
        .with_execution_mode_edges(vec![ExecutionModeEdge {
            kind: ExecutionModeKind::TileConfig,
            enter_cost_ns: 250,
            exit_cost_ns: 150,
            clobbers_vector_regs: false,
            cluster_shared_unit: false,
        }])
        .with_matrix_atoms(vec![MatrixAtomSpec {
            m: 16,
            n: 16,
            k: 64,
            a: MatrixElem::S8,
            b: MatrixElem::S8,
            acc: MatrixElem::S32,
            scope: MatrixAtomScope::Thread,
            required_subgroup_size: None,
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: Some(0),
            loader_a: None,
            loader_b: None,
        }]);
        let atom = &amx_caps.matrix_atoms[0];
        let edge = atom.mode_edge(&amx_caps).expect("AMX mode edge");
        assert_eq!(edge.kind, ExecutionModeKind::TileConfig);
        assert_eq!(edge.enter_cost_ns, 250);
    }

    #[test]
    fn matrix_atom_paired_q8_needs_partner_bounds() {
        // G2 works for certified binary rows. Even one exact Q8 weight
        // (+1 with unit scale) cannot recover an unrestricted low lane:
        // two ordinary finite F16 inputs collide in the F32 carrier.
        let pair = |low: f32, high: f32| low + 4096.0 * high;
        assert_eq!(pair(1., 16384.), pair(0., 16384.));
        assert_eq!(pair(2f32.powi(-14), 1.), pair(0., 1.));
        assert!(!paired_f32_carrier_is_exact(1.0, 16384.0, 12));
        assert!(!paired_f32_carrier_is_exact(2f32.powi(-14), 1.0, 12));
        // Certified bounded Q8 integer lanes [-128, 127]^2 round-trip bit-exactly.
        for low in [-128i16, -127, -1, 0, 1, 127] {
            for high in [-128i16, -127, -1, 0, 1, 127] {
                assert!(
                    paired_f32_carrier_is_exact(f32::from(low), f32::from(high), 12),
                    "bounded Q8 pair ({low}, {high}) must be exact in f32 carrier"
                );
            }
        }
    }

    #[test]
    fn cuda_matrix_candidates_gate_hopper_wgmma_and_blackwell_tcgen05_strictly() {
        // SM < 90: neither Warpgroup nor CtaGroup nor block-scaled.
        for sm in [70u16, 75, 80, 86, 89] {
            let atoms = cuda_matrix_candidates(sm, true, true);
            assert!(
                atoms
                    .iter()
                    .all(|a| a.scope == MatrixAtomScope::Subgroup && !a.is_block_scaled()),
                "sm_{sm} must only emit dense Subgroup atoms"
            );
        }

        // Hopper SM90: emits Warpgroup { warps: 4 } (m64n64) and Subgroup; ZERO CtaGroup.
        let sm90 = cuda_matrix_candidates(90, true, true);
        let wg90: Vec<_> = sm90
            .iter()
            .filter(|a| a.scope == MatrixAtomScope::Warpgroup { warps: 4 })
            .collect();
        assert!(!wg90.is_empty(), "sm_90 must emit Warpgroup {{ warps: 4 }} atoms");
        assert!(wg90.iter().any(|a| {
            a.m == 64 && a.n == 64 && a.k == 16 && a.a == MatrixElem::F16 && a.acc == MatrixElem::F32
        }));
        assert!(wg90.iter().any(|a| {
            a.m == 64 && a.n == 64 && a.k == 16 && a.a == MatrixElem::BF16 && a.acc == MatrixElem::F32
        }));
        assert!(wg90.iter().any(|a| {
            a.m == 64 && a.n == 64 && a.k == 32 && a.a == MatrixElem::F8E4M3 && a.acc == MatrixElem::F32
        }));
        assert!(wg90.iter().any(|a| {
            a.m == 64 && a.n == 64 && a.k == 32 && a.a == MatrixElem::S8 && a.acc == MatrixElem::S32
        }));
        assert!(
            sm90.iter()
                .all(|a| !matches!(a.scope, MatrixAtomScope::CtaGroup { .. }) && !a.is_block_scaled()),
            "sm_90 must not emit CtaGroup or block-scaled atoms"
        );

        // Datacenter Blackwell SM100/SM103: emits CtaGroup { ctas: 1 | 2 } (dense + block-scaled),
        // ZERO Warpgroup { warps: 4 } (wgmma is strictly sm_90a-only).
        for sm in [100u16, 103] {
            let atoms = cuda_matrix_candidates(sm, true, true);
            assert!(
                atoms
                    .iter()
                    .any(|a| a.scope == MatrixAtomScope::CtaGroup { ctas: 1 } && !a.is_block_scaled()),
                "sm_{sm} must emit dense CtaGroup {{ ctas: 1 }}"
            );
            assert!(
                atoms
                    .iter()
                    .any(|a| a.scope == MatrixAtomScope::CtaGroup { ctas: 2 } && a.a == MatrixElem::MxFp8),
                "sm_{sm} must emit block-scaled CtaGroup {{ ctas: 2 }} MxFp8"
            );
            assert!(
                atoms
                    .iter()
                    .all(|a| !matches!(a.scope, MatrixAtomScope::Warpgroup { .. })),
                "sm_{sm} must not emit sm_90a-only Warpgroup atoms"
            );
        }

        // Consumer Blackwell SM120/SM121: warp Subgroup block-scaled ONLY; ZERO Warpgroup, ZERO CtaGroup.
        for sm in [120u16, 121] {
            let atoms = cuda_matrix_candidates(sm, true, true);
            assert!(atoms.iter().all(|a| a.scope == MatrixAtomScope::Subgroup));
            assert!(atoms.iter().any(|a| a.a == MatrixElem::NvFp4 && a.is_block_scaled()));
            assert!(atoms.iter().any(|a| a.a == MatrixElem::MxFp8 && a.is_block_scaled()));
        }
    }

    #[test]
    fn matrix_atom_view_resolution_certifies_exclusions_and_wrong_sm_rejection() {
        use crate::DialectVersionFloor::*;
        use MatrixOperandRole::{LhsA, RhsB};

        let fmt = |name| OperandFormat::from_registry_name(name).unwrap();
        let sm90_dialect = CudaPtx { sm_arch: 90, ptx_major: 8, ptx_minor: 0 };
        let sm100_dialect = CudaPtx { sm_arch: 100, ptx_major: 8, ptx_minor: 6 };
        let sm120_dialect = CudaPtx { sm_arch: 120, ptx_major: 8, ptx_minor: 7 };

        // 1. Hopper Warpgroup accepted ONLY on sm_90 (ptx >= 8.0), rejected on all wrong SMs & dialects.
        let wgmma = MatrixAtomSpec::new_dense(
            64,
            64,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixAtomScope::Warpgroup { warps: 4 },
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let ok_sm90 = resolve_matrix_atom_views_with_exclusions(&fmt("f16"), &wgmma, LhsA, sm90_dialect);
        assert_eq!(
            ok_sm90.views,
            vec![(OperandView::DirectNative(MatrixElem::F16), DecodePlacement::SharedTile, vec![])]
        );
        assert!(ok_sm90.exclusions.is_empty());

        for bad_dialect in [
            CudaPtx { sm_arch: 80, ptx_major: 8, ptx_minor: 0 },
            CudaPtx { sm_arch: 86, ptx_major: 8, ptx_minor: 0 },
            CudaPtx { sm_arch: 89, ptx_major: 8, ptx_minor: 4 },
            CudaPtx { sm_arch: 90, ptx_major: 7, ptx_minor: 8 },
            sm100_dialect,
            sm120_dialect,
            CudaPtx { sm_arch: 121, ptx_major: 8, ptx_minor: 8 },
            MetalMsl { gpu_family: 10, msl_major: 4, msl_minor: 0 },
            VulkanSpirv { api_major: 1, api_minor: 3, spirv_major: 1, spirv_minor: 6 },
        ] {
            let rej = resolve_matrix_atom_views_with_exclusions(&fmt("f16"), &wgmma, LhsA, bad_dialect);
            assert!(rej.views.is_empty(), "wgmma must be rejected on {bad_dialect:?}");
            assert_eq!(
                rej.exclusions,
                vec![MatrixAtomViewExclusion::UnsupportedAtomScopeForDialect]
            );
        }

        // 2. Datacenter Blackwell CtaGroup accepted on sm_100 (ptx >= 8.6), rejected on sm_90 & sm_120.
        let tcgen05 = MatrixAtomSpec::new_dense(
            128,
            128,
            16,
            MatrixElem::BF16,
            MatrixElem::BF16,
            MatrixElem::F32,
            MatrixAtomScope::CtaGroup { ctas: 2 },
            Some(32),
            MatrixLayoutTransparency::OpaqueCooperative,
        );
        let ok_sm100 =
            resolve_matrix_atom_views_with_exclusions(&fmt("bf16"), &tcgen05, LhsA, sm100_dialect);
        assert_eq!(
            ok_sm100.views,
            vec![(OperandView::DirectNative(MatrixElem::BF16), DecodePlacement::SharedTile, vec![])]
        );
        for bad in [
            sm90_dialect,
            sm120_dialect,
            CudaPtx { sm_arch: 100, ptx_major: 8, ptx_minor: 5 },
        ] {
            let rej = resolve_matrix_atom_views_with_exclusions(&fmt("bf16"), &tcgen05, LhsA, bad);
            assert!(rej.views.is_empty());
            assert_eq!(
                rej.exclusions,
                vec![MatrixAtomViewExclusion::UnsupportedAtomScopeForDialect]
            );
        }

        // 3. Dense -> MXFP8 / MXFP4 & paired-Q8 carry explicit certified exclusions.
        let sm120_atoms = cuda_matrix_candidates(120, true, true);
        let mx8 = sm120_atoms.iter().find(|a| a.a == MatrixElem::MxFp8).unwrap();
        let mx4 = sm120_atoms.iter().find(|a| a.a == MatrixElem::MxFp4).unwrap();
        let dense_mx8 = resolve_matrix_atom_views_with_exclusions(&fmt("f16"), mx8, LhsA, sm120_dialect);
        assert!(dense_mx8.views.is_empty());
        assert_eq!(
            dense_mx8.exclusions,
            vec![MatrixAtomViewExclusion::DenseToMxFp8RequiresPreQuantizedSource]
        );
        let dense_mx4 = resolve_matrix_atom_views_with_exclusions(&fmt("f16"), mx4, LhsA, sm120_dialect);
        assert!(dense_mx4.views.is_empty());
        assert_eq!(
            dense_mx4.exclusions,
            vec![MatrixAtomViewExclusion::DenseToMxFp4RequiresPreQuantizedSource]
        );
        let stored_mx8 =
            resolve_matrix_atom_views_with_exclusions(&fmt("mxfp8g32@mma16"), mx8, LhsA, sm120_dialect);
        assert_eq!(
            stored_mx8.views,
            vec![(OperandView::DirectNative(MatrixElem::MxFp8), DecodePlacement::SharedTile, vec![])]
        );
        assert!(stored_mx8.exclusions.is_empty());

        let f32_atom = MatrixAtomSpec::new_dense(
            8,
            8,
            8,
            MatrixElem::F32,
            MatrixElem::F32,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::OpaqueCooperative,
        );
        let paired_q8 = resolve_matrix_atom_views_with_exclusions(
            &fmt("q8g32s@mma16"),
            &f32_atom,
            RhsB,
            MetalMsl { gpu_family: 9, msl_major: 3, msl_minor: 2 },
        );
        assert_eq!(
            paired_q8.views,
            vec![(OperandView::ScalarDecoded(DType::F32), DecodePlacement::SharedTile, vec![])]
        );
        assert_eq!(
            paired_q8.exclusions,
            vec![MatrixAtomViewExclusion::PairedQ8RequiresCertifiedPartnerBounds {
                carrier: DType::F32,
                shift_bits: 12,
            }]
        );
    }

    #[test]
    fn matrix_atom_views_distinguish_local_decoders_and_block_scale_sources() {
        use crate::DialectVersionFloor::*;
        use MatrixOperandRole::{LhsA, RhsB};
        let cuda = CudaPtx { sm_arch: 120, ptx_major: 8, ptx_minor: 7 };
        let metal = MetalMsl { gpu_family: 9, msl_major: 3, msl_minor: 2 };
        let vk = VulkanSpirv { api_major: 1, api_minor: 3, spirv_major: 1, spirv_minor: 6 };
        let atoms = cuda_matrix_candidates(120, true, true);
        let atom = |elem| atoms.iter().find(|m| m.b == elem && m.acc == MatrixElem::F32).unwrap();
        let fmt = |name| OperandFormat::from_registry_name(name).unwrap();
        for name in ["q4k@mma16", "q8g32s@mma16"] {
            let packed = fmt(name);
            let bf16 = atom(MatrixElem::BF16);
            let feeds = resolve_views_for_matrix_atom(&packed, bf16, RhsB, cuda);
            assert_eq!(feeds.iter().map(|f| f.1).collect::<Vec<_>>(),
                [DecodePlacement::SharedTile, DecodePlacement::InRegister]);
            for dialect in [metal, vk] {
                let other = resolve_views_for_matrix_atom(&packed, bf16, RhsB, dialect);
                assert_eq!(other, feeds[..1]);
            }
        }
        let nv = atom(MatrixElem::NvFp4);
        assert_eq!(resolve_views_for_matrix_atom(&fmt("f16"), nv, LhsA, cuda),
            [(OperandView::QuantizeActivationNvFp4, DecodePlacement::SharedTile, vec![])]);
        assert!(resolve_views_for_matrix_atom(&fmt("f16"), nv, RhsB, cuda).is_empty());
        assert!(resolve_views_for_matrix_atom(&fmt("bf16"), nv, LhsA, cuda).is_empty());
        let mx = atom(MatrixElem::MxFp8);
        assert!(resolve_views_for_matrix_atom(&fmt("f16"), mx, LhsA, cuda).is_empty());
        assert_eq!(resolve_views_for_matrix_atom(&fmt("mxfp8g32@mma16"), mx, RhsB, cuda),
            [(OperandView::DirectNative(MatrixElem::MxFp8), DecodePlacement::SharedTile, vec![])]);
    }

    #[test]
    fn matrix_atom_distinguishes_lossy_activation_from_stored_i8() {
        let s8_atom = MatrixAtomSpec::new_dense(
            16,
            8,
            32,
            MatrixElem::S8,
            MatrixElem::S8,
            MatrixElem::S32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let f16_atom = MatrixAtomSpec::new_dense(
            16,
            8,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        );
        for name in ["f16", "bf16", "f32"] {
            let fmt = OperandFormat::from_registry_name(name).unwrap();
            let (view, reqs) =
                matrix_element_conversion(&fmt, &s8_atom, MatrixOperandRole::LhsA)
                    .expect("dense floating point LHS needs explicit quantization");
            assert_eq!(view, OperandView::QuantizeActivationI8);
            assert!(reqs.is_empty());
            assert!(
                matrix_element_conversion(&fmt, &s8_atom, MatrixOperandRole::RhsB).is_none(),
                "RHS must not use dense activation S8 helper"
            );
            assert_ne!(
                matrix_element_conversion(&fmt, &f16_atom, MatrixOperandRole::LhsA)
                    .map(|(view, _)| view),
                Some(OperandView::QuantizeActivationI8),
            );
        }
        let q8 = OperandFormat::from_registry_name("gguf_q8_0").unwrap();
        assert_eq!(
            matrix_element_conversion(&q8, &s8_atom, MatrixOperandRole::RhsB)
                .map(|(view, _)| view),
            Some(OperandView::DirectNative(MatrixElem::S8)),
        );
    }

    #[test]
    fn packed_int_dot_63bit_unsigned_bounds_do_not_overflow() {
        let dot = PackedIntDotSemantics {
            a_elem: PackedIntElem::U8,
            b_elem: PackedIntElem::U8,
            intermediate_group_lanes: 4,
            intermediate_bits: 63,
            acc_bits: 63,
            saturates_intermediate: true,
            saturates_acc: true,
        };
        assert!(dot.is_intermediate_overflow_free(0, 255, 0, 255));
        assert_eq!(
            dot.eval_dot_bytes(&[255, 255, 255, 255], &[255, 255, 255, 255]),
            Some(4 * 255 * 255)
        );
    }
}
