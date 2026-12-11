//! Unified 4-part Operand Model (`operand-optimization.md` §9) and
//! target-driven recipe derivation (`derive_recipes`).

use crate::format::{CodeSemantics, OperandFormat, ScaleLayout};
use crate::layout::LinearLayoutF2;
use seismic_lang::registry::{Layout, RepresentationKind, RowPlaneContent};
use seismic_lang::types::DType;

/// Native MMA tile descriptor shared between `seismic-schedule` and `seismic-codegen`
/// (single owner — codegen never chooses MMA shape/dtypes/scales independently).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct MmaSpec {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a: MmaElem,
    pub b: MmaElem,
    pub acc: MmaElem,
    pub block_scaled: bool,
}

/// Packed half-precision register carrier for vector FMA / SWAR decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PackedFloat {
    F16x2,
    BF16x2,
}

/// Narrow code type decoded by native hardware unpack instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NarrowCode {
    E2M1,
    E4M3,
    U4,
    S4,
    U2,
    S8,
}

/// Native MMA operand element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum MmaElem {
    F16,
    BF16,
    TF32,
    S8,
    NvFp4,
    MxFp4,
    MxFp8,
    F32,
    S32,
}

impl MmaElem {
    /// True iff this MMA operand element is a hardware block-scaled microfloat
    /// requiring `MmaSpec::block_scaled == true` and format-verified scale planes.
    pub const fn is_block_scaled(self) -> bool {
        matches!(self, Self::NvFp4 | Self::MxFp4 | Self::MxFp8)
    }
}

/// How stored bits reach a multiplier (`operand-optimization.md` §9).
///
/// Crucially, `DirectNative(MmaElem::NvFp4)` feeds stored packed words + scale
/// bytes straight to `mma.sync` — decoding to `f32` and requantizing is unrepresentable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OperandView {
    /// Stored packed bytes + block scales passed directly to native MMA / dp4a.
    DirectNative(MmaElem),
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
    /// Multi-lane float-container value packing (e.g. Apple M1–M4 `G2` 2-lane prefill).
    PackedLanes { lanes: u8, carrier: DType },
    /// Scalar decoded value (admitted only for non-hot elementwise or `Exact` mode).
    ScalarDecoded(DType),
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GroupFold {
    pub group_elems: u32,
    pub has_min_bias: bool,
    pub has_external_tensor_scale: bool,
}

/// Where operand decode executes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DecodePlacement {
    InRegister,
    SharedTile,
    ProducerWarp,
}

/// Bind-time physical or runtime proof required before an [`ExecutableOperandRecipe`]
/// may be bound into a live `BoundVariant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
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
}

/// Single-owner executable operand recipe derived from `(OperandFormat, TargetCapabilities)`
/// — unifying load, unpack/view, group fold, optional MMA tuple, and bind-time
/// proof requirements so `seismic-schedule` cannot attach an incompatible scale
/// or unverified MMA tuple to a kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutableOperandRecipe {
    format: OperandFormat,
    view: OperandView,
    fold: Option<GroupFold>,
    placement: DecodePlacement,
    mma: Option<MmaSpec>,
    tile_layout: Option<LinearLayoutF2>,
    bind_requirements: Vec<BindRequirement>,
    exact_legal: bool,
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
        mma: Option<MmaSpec>,
        tile_layout: Option<LinearLayoutF2>,
        mut bind_requirements: Vec<BindRequirement>,
        exact_legal: bool,
    ) -> Result<Self, String> {
        if let Some(spec) = mma {
            if exact_legal {
                return Err("hardware MMA recipe cannot be marked exact_legal".to_string());
            }
            let block_elem = if spec.a.is_block_scaled() {
                Some(spec.a)
            } else if spec.b.is_block_scaled() {
                Some(spec.b)
            } else {
                None
            };
            if let Some(elem) = block_elem {
                if !spec.block_scaled {
                    return Err(format!(
                        "{elem:?} MMA recipe requires block_scaled = true"
                    ));
                }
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
            } else if spec.block_scaled {
                return Err(format!(
                    "block_scaled MMA requires a block-scaled operand element, got ({:?}, {:?})",
                    spec.a, spec.b
                ));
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
            tile_layout,
            bind_requirements,
            exact_legal,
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
    pub fn mma(&self) -> Option<MmaSpec> {
        self.mma
    }
    pub fn tile_layout(&self) -> Option<&LinearLayoutF2> {
        self.tile_layout.as_ref()
    }
    pub fn bind_requirements(&self) -> &[BindRequirement] {
        &self.bind_requirements
    }
    pub fn exact_legal(&self) -> bool {
        self.exact_legal
    }

    /// Derive the single-owner, checked 64-bit symbolic [`crate::PhysicalAddressPlan`]
    /// for this recipe's operand format.
    pub fn physical_address_plan(&self) -> Result<crate::PhysicalAddressPlan, String> {
        self.format.physical_address_plan()
    }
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

/// Complete target capability context passed to [`derive_recipes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct TargetCapabilities {
    pub backend: BackendTarget,
    /// Active token / row batch size used to order emitted recipes deterministically
    /// (never suppresses hardware-legal recipes).
    pub batch_m: u32,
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
    mma: Option<MmaSpec>,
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

/// Derive the single strictly ordered `Exact`-legal [`ExecutableOperandRecipe`]
/// for `(format, backend)`.
///
/// Called by `seismic-schedule` when `PrecisionContract::is_exact()` holds
/// (single source of truth for admission policy; `TargetCapabilities` carries
/// only hardware/dispatch capabilities).
pub fn derive_exact_recipe(
    format: &OperandFormat,
    backend: BackendTarget,
) -> ExecutableOperandRecipe {
    let mut reqs = Vec::new();
    if matches!(backend, BackendTarget::Metal { .. }) {
        reqs.push(BindRequirement::AlignedPageBytes(16_384));
    }
    let mut out = Vec::with_capacity(1);
    push_verified_recipe(
        &mut out,
        format.clone(),
        OperandView::ScalarDecoded(DType::F32),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        reqs,
        true,
    );
    out.pop().expect("push_verified_recipe pushes one recipe")
}

/// Derive all [`ExecutableOperandRecipe`]s legal under `(format, caps, precision)`.
///
/// - Under [`PrecisionContract::Exact`] (or any contract where `is_exact()` is
///   `true`), returns ONLY [`derive_exact_recipe`], rejecting all lossy
///   narrowing (`f16 -> bf16`, `f32 -> tf32`), `i8` activation quantization,
///   and reassociated MMA tile views.
/// - Under non-exact contracts (`FidelityMargin`, `RelativeRms`, etc.), returns
///   every hardware-legal recipe admitted by `precision`, filtering out recipes
///   that require disallowed lossy narrowing or `i8` activation quantization.
pub fn derive_recipes_for_precision(
    format: &OperandFormat,
    caps: TargetCapabilities,
    precision: &seismic_lang::precision::PrecisionContract,
) -> Vec<ExecutableOperandRecipe> {
    if precision.is_exact() {
        return vec![derive_exact_recipe(format, caps.backend)];
    }
    let allow_narrow = precision.allows_lossy_narrowing();
    let allow_i8_act = precision.allows_i8_activation_quant();
    let is_dense_float = matches!(
        format.kind(),
        RepresentationKind::Dense(DType::F16 | DType::BF16 | DType::F32)
    );
    let mut recipes = derive_recipes(format, caps);
    recipes.retain(|recipe| {
        if !allow_i8_act && is_dense_float {
            if matches!(recipe.view(), OperandView::ExactSignedI8 { .. })
                || recipe.mma().is_some_and(|m| m.a == MmaElem::S8)
            {
                return false;
            }
        }
        if !allow_narrow && recipe_is_lossy_narrowing(format, recipe) {
            return false;
        }
        true
    });
    if recipes.is_empty() {
        recipes.push(derive_exact_recipe(format, caps.backend));
    }
    recipes
}

/// Returns `true` when `recipe` narrows `format`'s source representation into a
/// lower-mantissa or quantized view (e.g. `f16 -> bf16`, `f32 -> tf32`,
/// `f32 -> bf16/f16`, or dense float -> `i8` / microfloat).
pub fn recipe_is_lossy_narrowing(
    format: &OperandFormat,
    recipe: &ExecutableOperandRecipe,
) -> bool {
    match format.kind() {
        RepresentationKind::Dense(DType::F16) => matches!(
            recipe.view(),
            OperandView::DirectNative(
                MmaElem::BF16 | MmaElem::NvFp4 | MmaElem::MxFp4 | MmaElem::MxFp8 | MmaElem::S8
            ) | OperandView::NativeUnpack {
                to: PackedFloat::BF16x2,
                ..
            } | OperandView::SwarPacked {
                target: PackedFloat::BF16x2,
                ..
            } | OperandView::ScalarDecoded(DType::BF16)
                | OperandView::ExactSignedI8 { .. }
        ) || recipe.mma().is_some_and(|m| {
            matches!(
                m.a,
                MmaElem::BF16 | MmaElem::NvFp4 | MmaElem::MxFp4 | MmaElem::MxFp8 | MmaElem::S8
            )
        }),
        RepresentationKind::Dense(DType::F32) => matches!(
            recipe.view(),
            OperandView::DirectNative(
                MmaElem::TF32
                    | MmaElem::BF16
                    | MmaElem::F16
                    | MmaElem::NvFp4
                    | MmaElem::MxFp4
                    | MmaElem::MxFp8
                    | MmaElem::S8
            ) | OperandView::ExactSignedI8 { .. }
        ) || recipe.mma().is_some_and(|m| {
            matches!(
                m.a,
                MmaElem::TF32
                    | MmaElem::BF16
                    | MmaElem::F16
                    | MmaElem::NvFp4
                    | MmaElem::MxFp4
                    | MmaElem::MxFp8
                    | MmaElem::S8
            )
        }),
        RepresentationKind::Dense(DType::BF16) => matches!(
            recipe.view(),
            OperandView::DirectNative(
                MmaElem::F16 | MmaElem::NvFp4 | MmaElem::MxFp4 | MmaElem::MxFp8 | MmaElem::S8
            ) | OperandView::ExactSignedI8 { .. }
        ) || recipe.mma().is_some_and(|m| {
            matches!(
                m.a,
                MmaElem::F16 | MmaElem::NvFp4 | MmaElem::MxFp4 | MmaElem::MxFp8 | MmaElem::S8
            )
        }),
        _ => false,
    }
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
    let base_fold = format.planes().map(|p| {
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
    });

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

    out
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
    if sm_arch < 80 || !is_cuda_mma16_inreg_quant(format) {
        return;
    }
    let Some(planes) = format.planes() else {
        return;
    };
    let (f16_view, bf16_view) = match planes.code_semantics {
        CodeSemantics::Unsigned | CodeSemantics::Offset(_) => {
            let total_bits = planes.low_bits_width + planes.high_bits_width;
            if !matches!(total_bits, 2 | 3 | 4 | 5 | 6) {
                return;
            }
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
        _ => return,
    };
    // Prefer BF16 MMA (full F32 exponent range — zero overflow or clamping)
    // whenever the target supports BF16. Only admit F16 MMA when the format's
    // finite decoded range is provably within [-65504, 65504].
    if has_bf16 {
        push_verified_recipe(
            out,
            format.clone(),
            bf16_view,
            fold,
            DecodePlacement::InRegister,
            Some(MmaSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MmaElem::BF16,
                b: MmaElem::BF16,
                acc: MmaElem::F32,
                block_scaled: false,
            }),
            None,
            vec![],
            false,
        );
    }
    if format.decoded_range_fits_f16() {
        push_verified_recipe(
            out,
            format.clone(),
            f16_view,
            fold,
            DecodePlacement::InRegister,
            Some(MmaSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MmaElem::F16,
                b: MmaElem::F16,
                acc: MmaElem::F32,
                block_scaled: false,
            }),
            None,
            vec![],
            false,
        );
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
        mma_specs: &[Option<MmaSpec>],
        tile_layout: Option<&LinearLayoutF2>,
        bind_requirements: &[BindRequirement],
        out: &mut Vec<ExecutableOperandRecipe>,
    ) {
        let Some(code_multiplier) = planes.exact_signed_i8_multiplier() else {
            return;
        };
        let view = OperandView::ExactSignedI8 { code_multiplier };
        for &mma in mma_specs {
            push_verified_recipe(
                out,
                format.clone(),
                view,
                fold,
                placement,
                mma,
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
            DType::F16 => Some(MmaElem::F16),
            DType::BF16 if has_bf16 => Some(MmaElem::BF16),
            DType::F32 => Some(MmaElem::TF32),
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
                let k = if elem == MmaElem::TF32 { 8 } else { 16 };
                push_verified_recipe(
                    out,
                    format.clone(),
                    OperandView::DirectNative(elem),
                    None,
                    DecodePlacement::SharedTile,
                    Some(MmaSpec {
                        m: 16,
                        n: 8,
                        k,
                        a: elem,
                        b: elem,
                        acc: MmaElem::F32,
                        block_scaled: false,
                    }),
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
            if sm_arch >= 120 && has_nvfp4_mma {
                if format.block_scale_mma_requirements(MmaElem::NvFp4).is_some() {
                    // SM120 NVFP4: DirectNative m16n8k64 block_scaled MMA + derived bind requirements.
                    push_verified_recipe(
                        out,
                        format.clone(),
                        OperandView::DirectNative(MmaElem::NvFp4),
                        fold,
                        DecodePlacement::SharedTile,
                        Some(MmaSpec {
                            m: 16,
                            n: 8,
                            k: 64,
                            a: MmaElem::NvFp4,
                            b: MmaElem::NvFp4,
                            acc: MmaElem::F32,
                            block_scaled: true,
                        }),
                        Some(LinearLayoutF2::cuda_mma_m16n8k64_a()),
                        vec![],
                        false,
                    );
                } else {
                    // SM120 W4A16 NVFP4 / MXFP4 (e.g. nvfp4g16@mma16, mxfp4g32@mma16):
                    // unpack E2M1 -> F16x2 into shared tile.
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
            } else if sm_arch >= 80 {
                // Pre-SM120 CUDA W4A16 NVFP4 / MXFP4 (sm_80/sm_86/sm_89/sm_90):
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
                        Some(MmaSpec {
                            m: 16,
                            n: 8,
                            k: 16,
                            a: MmaElem::BF16,
                            b: MmaElem::BF16,
                            acc: MmaElem::F32,
                            block_scaled: false,
                        }),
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
                        Some(MmaSpec {
                            m: 16,
                            n: 8,
                            k: 16,
                            a: MmaElem::F16,
                            b: MmaElem::F16,
                            acc: MmaElem::F32,
                            block_scaled: false,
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
                    OperandView::DirectNative(MmaElem::MxFp8),
                    fold,
                    DecodePlacement::SharedTile,
                    Some(MmaSpec {
                        m: 16,
                        n: 8,
                        k: 32,
                        a: MmaElem::MxFp8,
                        b: MmaElem::MxFp8,
                        acc: MmaElem::F32,
                        block_scaled: true,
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
                    OperandView::DirectNative(MmaElem::S8),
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
                        OperandView::DirectNative(MmaElem::S8),
                        fold,
                        DecodePlacement::SharedTile,
                        Some(MmaSpec {
                            m: 16,
                            n: 8,
                            k: 32,
                            a: MmaElem::S8,
                            b: MmaElem::S8,
                            acc: MmaElem::S32,
                            block_scaled: false,
                        }),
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
            &[Some(MmaSpec {
                m: 16,
                n: 8,
                k: 32,
                a: MmaElem::S8,
                b: MmaElem::S8,
                acc: MmaElem::S32,
                block_scaled: false,
            })],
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
    let page_req = [BindRequirement::AlignedPageBytes(16_384)];

    if let RepresentationKind::Dense(dtype) = format.kind() {
        let elem = match dtype {
            DType::F16 => Some(MmaElem::F16),
            DType::BF16 if has_bf16 => Some(MmaElem::BF16),
            DType::F32 => Some(MmaElem::F32),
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
                    Some(MmaSpec {
                        m: 8,
                        n: 8,
                        k: 8,
                        a: elem,
                        b: elem,
                        acc: MmaElem::F32,
                        block_scaled: false,
                    }),
                    Some(LinearLayoutF2::metal_simdgroup_8x8()),
                    page_req.to_vec(),
                    false,
                );
            }
            if (gpu_family >= 10 || has_nax_int8)
                && matches!(elem, MmaElem::F16 | MmaElem::BF16)
            {
                push_verified_recipe(
                    out,
                    format.clone(),
                    OperandView::DirectNative(elem),
                    None,
                    DecodePlacement::SharedTile,
                    Some(MmaSpec {
                        m: 32,
                        n: 32,
                        k: 32,
                        a: elem,
                        b: elem,
                        acc: MmaElem::F32,
                        block_scaled: false,
                    }),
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
            Some(MmaSpec {
                m: 8,
                n: 8,
                k: 8,
                a: MmaElem::F32,
                b: MmaElem::F32,
                acc: MmaElem::F32,
                block_scaled: false,
            }),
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
            OperandView::DirectNative(MmaElem::S8),
            fold,
            DecodePlacement::SharedTile,
            Some(MmaSpec {
                m: 8,
                n: 8,
                k: 32,
                a: MmaElem::S8,
                b: MmaElem::S8,
                acc: MmaElem::S32,
                block_scaled: false,
            }),
            Some(LinearLayoutF2::metal_simdgroup_8x8()),
            page_req.to_vec(),
            false,
        );
    }
    if has_nax_int8 {
        let mut nax_s8_specs = vec![Some(MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        })];
        if planes.group_elems == 16 {
            nax_s8_specs.push(Some(MmaSpec {
                m: 32,
                n: 32,
                k: 16,
                a: MmaElem::S8,
                b: MmaElem::S8,
                acc: MmaElem::S32,
                block_scaled: false,
            }));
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
    if is_nax {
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
        if has_bf16 {
            push_verified_recipe(
                out,
                format.clone(),
                bf16_view,
                fold,
                DecodePlacement::SharedTile,
                Some(MmaSpec {
                    m: 32,
                    n: 32,
                    k: 32,
                    a: MmaElem::BF16,
                    b: MmaElem::BF16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                }),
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
                Some(MmaSpec {
                    m: 32,
                    n: 32,
                    k: 32,
                    a: MmaElem::F16,
                    b: MmaElem::F16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                }),
                None,
                page_req.to_vec(),
                false,
            );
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
            DType::F16 => Some(MmaElem::F16),
            DType::BF16 if has_bf16 => Some(MmaElem::BF16),
            DType::F32 => Some(MmaElem::F32),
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
            if has_coop_mat && matches!(elem, MmaElem::F16 | MmaElem::BF16) {
                push_verified_recipe(
                    out,
                    format.clone(),
                    OperandView::DirectNative(elem),
                    None,
                    DecodePlacement::SharedTile,
                    Some(MmaSpec {
                        m: 16,
                        n: 16,
                        k: 16,
                        a: elem,
                        b: elem,
                        acc: MmaElem::F32,
                        block_scaled: false,
                    }),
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
                OperandView::DirectNative(MmaElem::S8),
                fold,
                DecodePlacement::SharedTile,
                Some(MmaSpec {
                    m: 16,
                    n: 16,
                    k: 32,
                    a: MmaElem::S8,
                    b: MmaElem::S8,
                    acc: MmaElem::S32,
                    block_scaled: false,
                }),
                Some(coop_layout.clone()),
                vec![coop_req],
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
                    Some(MmaSpec {
                        m: 16,
                        n: 16,
                        k: 16,
                        a: MmaElem::S8,
                        b: MmaElem::S8,
                        acc: MmaElem::S32,
                        block_scaled: false,
                    }),
                    Some(MmaSpec {
                        m: 16,
                        n: 16,
                        k: 32,
                        a: MmaElem::S8,
                        b: MmaElem::S8,
                        acc: MmaElem::S32,
                        block_scaled: false,
                    }),
                ],
                Some(&coop_layout),
                &[coop_req],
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
                    Some(MmaSpec {
                        m: 16,
                        n: 16,
                        k: 16,
                        a: MmaElem::BF16,
                        b: MmaElem::BF16,
                        acc: MmaElem::F32,
                        block_scaled: false,
                    }),
                    Some(coop_layout.clone()),
                    vec![coop_req],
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
                Some(MmaSpec {
                    m: 16,
                    n: 16,
                    k: 16,
                    a: MmaElem::F16,
                    b: MmaElem::F16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                }),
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
            OperandView::DirectNative(MmaElem::S8),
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
            DType::F16 => Some(MmaElem::F16),
            DType::BF16 => Some(MmaElem::BF16),
            DType::F32 => Some(MmaElem::F32),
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
                    Some(MmaSpec {
                        m: 16,
                        n: 16,
                        k: 1,
                        a: elem,
                        b: elem,
                        acc: MmaElem::F32,
                        block_scaled: false,
                    }),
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
                OperandView::DirectNative(MmaElem::S8),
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
                    OperandView::DirectNative(MmaElem::S8),
                    fold,
                    DecodePlacement::InRegister,
                    Some(MmaSpec {
                        m: 16,
                        n: 16,
                        k: 4,
                        a: MmaElem::S8,
                        b: MmaElem::S8,
                        acc: MmaElem::S32,
                        block_scaled: false,
                    }),
                    None,
                    reqs.clone(),
                    false,
                );
            }
        }
        let mut cpu_s8_specs: Vec<Option<MmaSpec>> = vec![None];
        if has_sme2 {
            cpu_s8_specs.push(Some(MmaSpec {
                m: 16,
                n: 16,
                k: 4,
                a: MmaElem::S8,
                b: MmaElem::S8,
                acc: MmaElem::S32,
                block_scaled: false,
            }));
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
            gguf_nvfp4.block_scale_mma_requirements(MmaElem::NvFp4),
            Some(vec![BindRequirement::NvFp4ScaleBit7Clear])
        );
        assert_eq!(gguf_nvfp4.block_scale_mma_requirements(MmaElem::MxFp4), None);

        let mma16_nvfp4 = OperandFormat::from_registry_name("nvfp4g16a4@mma16").unwrap();
        assert_eq!(
            mma16_nvfp4.block_scale_mma_requirements(MmaElem::NvFp4),
            Some(vec![BindRequirement::NvFp4ScaleBit7Clear])
        );

        let non_mma_nvfp4 = OperandFormat::from_registry_name("nvfp4g16@mma16").unwrap();
        assert_eq!(non_mma_nvfp4.block_scale_mma_requirements(MmaElem::NvFp4), None);

        let mxfp4 = OperandFormat::from_registry_name("mxfp4g32").unwrap();
        assert_eq!(
            mxfp4.block_scale_mma_requirements(MmaElem::MxFp4),
            Some(vec![])
        );
        assert_eq!(mxfp4.block_scale_mma_requirements(MmaElem::NvFp4), None);

        let mxfp8_packed = OperandFormat::from_registry_name("mxfp8g32").unwrap();
        assert_eq!(
            mxfp8_packed.block_scale_mma_requirements(MmaElem::MxFp8),
            Some(vec![])
        );
        let mxfp8 = OperandFormat::from_registry_name("mxfp8g32@mma16").unwrap();
        assert_eq!(
            mxfp8.block_scale_mma_requirements(MmaElem::MxFp8),
            Some(vec![])
        );
        assert_eq!(mxfp8.block_scale_mma_requirements(MmaElem::NvFp4), None);

        // `ExecutableOperandRecipe::try_new` enforces block_scaled compatibility for all block-scaled MmaElems.
        let mxfp4_spec = MmaSpec {
            m: 16,
            n: 8,
            k: 64,
            a: MmaElem::MxFp4,
            b: MmaElem::MxFp4,
            acc: MmaElem::F32,
            block_scaled: true,
        };
        let ok = ExecutableOperandRecipe::try_new(
            mxfp4,
            OperandView::DirectNative(MmaElem::MxFp4),
            None,
            DecodePlacement::SharedTile,
            Some(mxfp4_spec),
            None,
            vec![],
            false,
        );
        assert!(ok.is_ok(), "mxfp4g32 must be accepted for MxFp4 block-scaled MMA");

        let bad = ExecutableOperandRecipe::try_new(
            gguf_nvfp4,
            OperandView::DirectNative(MmaElem::MxFp4),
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
        let sm120 = |batch_m| TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m,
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
                    r.view() == OperandView::DirectNative(MmaElem::NvFp4) && r.mma().is_some()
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
            let m4_caps = TargetCapabilities {
                backend: BackendTarget::Metal {
                    gpu_family: 10,
                    has_simdgroup_matrix: true,
                    has_nax_int8: false,
                    has_bf16: true,
                },
                batch_m: m,
            };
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
        let vk_caps = TargetCapabilities {
            backend: BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: true,
                has_int_dot: true,
                has_bf16: false,
            },
            batch_m: 64,
        };
        let vk_recs = derive_recipes(&nvfp4, vk_caps);
        assert!(vk_recs.iter().any(|r| {
            matches!(r.view(), OperandView::ExactSignedI8 { code_multiplier: 2 })
                && r.mma().is_some_and(|m| m.k == 16 && m.a == MmaElem::S8 && m.b == MmaElem::S8)
        }));
    }

    #[test]
    fn derive_recipes_for_precision_exact_rejects_lossy_narrowing_and_i8_quant() {
        use seismic_lang::precision::PrecisionContract;

        let sm120 = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 64,
        };
        let f32_fmt = OperandFormat::from_registry_name("f32").unwrap();
        let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();

        // Exact rejects F32 -> TF32 narrowing and MMA tile reassociation.
        let f32_exact = derive_recipes_for_precision(&f32_fmt, sm120, &PrecisionContract::Exact);
        assert_eq!(f32_exact.len(), 1);
        assert!(f32_exact[0].exact_legal);
        assert_eq!(f32_exact[0].view(), OperandView::ScalarDecoded(DType::F32));
        assert!(f32_exact[0].mma().is_none());

        let f16_exact = derive_recipes_for_precision(&f16_fmt, sm120, &PrecisionContract::Exact);
        assert_eq!(f16_exact.len(), 1);
        assert!(f16_exact[0].exact_legal);
        assert!(f16_exact[0].mma().is_none());

        // FidelityMargin::default() admits native MMA / narrowing recipes.
        let f32_std = derive_recipes_for_precision(
            &f32_fmt,
            sm120,
            &PrecisionContract::default_fidelity_margin(),
        );
        assert!(
            f32_std.iter().any(|r| r.mma().is_some_and(|m| m.a == MmaElem::TF32)),
            "FidelityMargin::default() should admit TF32 MMA on SM120"
        );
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

        let cuda_caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 64,
        };
        let metal_caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 10,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
                has_bf16: true,
            },
            batch_m: 64,
        };
        let vulkan_caps = TargetCapabilities {
            backend: BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: true,
                has_int_dot: true,
                has_bf16: false,
            },
            batch_m: 64,
        };
        let cpu_caps = TargetCapabilities {
            backend: BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: false,
                has_avx512_vnni: true,
            },
            batch_m: 64,
        };

        for &(name, expected_mult) in formats {
            let fmt = OperandFormat::from_registry_name(name)
                .unwrap_or_else(|e| panic!("resolve {name}: {e}"));
            let expected_view = OperandView::ExactSignedI8 {
                code_multiplier: expected_mult,
            };

            let cuda_recs = derive_recipes(&fmt, cuda_caps);
            assert!(
                cuda_recs.iter().any(|r| {
                    r.view() == expected_view
                        && r.mma()
                            == Some(MmaSpec {
                                m: 16,
                                n: 8,
                                k: 32,
                                a: MmaElem::S8,
                                b: MmaElem::S8,
                                acc: MmaElem::S32,
                                block_scaled: false,
                            })
                }),
                "CUDA 16x8x32 ExactSignedI8({expected_mult}) missing for {name}"
            );

            let metal_recs = derive_recipes(&fmt, metal_caps);
            assert!(
                metal_recs.iter().any(|r| {
                    r.view() == expected_view
                        && r.mma()
                            == Some(MmaSpec {
                                m: 32,
                                n: 32,
                                k: 32,
                                a: MmaElem::S8,
                                b: MmaElem::S8,
                                acc: MmaElem::S32,
                                block_scaled: false,
                            })
                }),
                "Metal NAX 32x32x32 ExactSignedI8({expected_mult}) missing for {name}"
            );

            let vk_recs = derive_recipes(&fmt, vulkan_caps);
            assert!(
                vk_recs.iter().any(|r| {
                    r.view() == expected_view
                        && r.mma()
                            == Some(MmaSpec {
                                m: 16,
                                n: 16,
                                k: 16,
                                a: MmaElem::S8,
                                b: MmaElem::S8,
                                acc: MmaElem::S32,
                                block_scaled: false,
                            })
                }),
                "Vulkan 16x16x16 ExactSignedI8({expected_mult}) missing for {name}"
            );
            assert!(
                vk_recs.iter().any(|r| {
                    r.view() == expected_view
                        && r.mma()
                            == Some(MmaSpec {
                                m: 16,
                                n: 16,
                                k: 32,
                                a: MmaElem::S8,
                                b: MmaElem::S8,
                                acc: MmaElem::S32,
                                block_scaled: false,
                            })
                }),
                "Vulkan 16x16x32 ExactSignedI8({expected_mult}) missing for {name}"
            );

            let cpu_recs = derive_recipes(&fmt, cpu_caps);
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
        let sm86_caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 86,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 64,
        };
        let sm120_caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 64,
        };
        let f16_mma = Some(MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        });
        let bf16_mma = Some(MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        });

        let fmt = OperandFormat::from_registry_name("nvfp4g16@mma16").unwrap();
        let recs_86 = derive_recipes(&fmt, sm86_caps);
        assert!(
            recs_86.iter().any(|r| {
                r.placement() == DecodePlacement::SharedTile
                    && r.mma() == f16_mma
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
                    && r.mma() == bf16_mma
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
                r.placement() == DecodePlacement::InRegister && r.mma() == f16_mma
            }),
            "sm_86 nvfp4g16@mma16 must emit InRegister F16 m16n8k16 recipe"
        );
        assert!(
            !recs_86
                .iter()
                .any(|r| matches!(r.view(), OperandView::DirectNative(MmaElem::NvFp4))),
            "sm_86 must never emit DirectNative(NvFp4)"
        );

        let fmt_a4 = OperandFormat::from_registry_name("nvfp4g16a4@mma16").unwrap();
        let recs_a4_86 = derive_recipes(&fmt_a4, sm86_caps);
        assert!(
            recs_a4_86
                .iter()
                .any(|r| r.placement() == DecodePlacement::SharedTile && r.mma() == bf16_mma),
            "sm_86 nvfp4g16a4@mma16 must emit SharedTile BF16 m16n8k16 recipe"
        );
        assert!(
            !recs_a4_86
                .iter()
                .any(|r| matches!(r.view(), OperandView::DirectNative(MmaElem::NvFp4))),
            "sm_86 nvfp4g16a4@mma16 must not emit DirectNative(NvFp4)"
        );
        let recs_a4_120 = derive_recipes(&fmt_a4, sm120_caps);
        assert!(
            recs_a4_120
                .iter()
                .any(|r| matches!(r.view(), OperandView::DirectNative(MmaElem::NvFp4))),
            "sm_120 nvfp4g16a4@mma16 must still emit DirectNative(NvFp4)"
        );
    }
}
