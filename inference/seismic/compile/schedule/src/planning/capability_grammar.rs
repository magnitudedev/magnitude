//! Machine-checkable closed capability grammar & floor-exclusion negative control (Claim `P6`).
//!
//! Matches the mathematical specification in:
//! - `optimality.md` ("Preserve or account for every lost opportunity")
//! - `provider-closure.md` ("A checkable physical proof", "Evidence needed before claiming closure")
//! - `packed-provider-closure.md` ("What the search must cover", "A finite completeness proof")
//! - `provider_closure.py::cover()` (exact cover DP vs exhaustive subset oracle & dual violation control)
//!
//! Core invariant (correct by construction):
//! For a given [`DeviceSpec`], [`enumerate_legal_grammar_families`] derives the closed set of
//! physically legal primitive, layout/decoder, transport/staging, and composition families.
//! [`certify_menu_completeness`] returns [`MenuCompletenessCertificate::CertifiedComplete`]
//! **ONLY** when every legal family carries a machine-verified witness of one of:
//! 1. [`FamilyWitness::Reachable`] — backed by an active provider in [`ProviderCatalog`] covering that family,
//! 2. [`FamilyWitness::PreservingTranslation`] — acyclic translation with valid overhead bound terminating in a reachable family, or
//! 3. [`FamilyWitness::DualLowerBoundExcluded`] — exact rational LP weak-duality witness (`y >= 0`, `z >= 0`, `C^T z <= 1`, `A^T y <= D^T z` on every operation in the family, and `b^T y >= bound >= incumbent_upper_bound`).
//!
//! Any missing family, [`FamilyWitness::FrontierResidual`], removed provider, cyclic translation,
//! or violated dual inequality prevents certification and returns [`MenuCompletenessCertificate::Incomplete`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use seismic_operand::recipe::{
    ExecutionModeKind, MatrixAtomScope, MatrixElem, MatrixLayoutTransparency, MatrixScaleFormat,
    MatrixScaleSupport, PackedDotSignMode, SubgroupContract,
};
use seismic_operand::{CpuArchKind, DeviceSpec, DialectVersionFloor};

use crate::planning::providers::{
    active_production_provider_mask, ContractMapPayload, ExecutableAlternative, FeasibleFrontier,
    FrontierCut, OrderedProtocolPayload, ProductionProviderId, ProductionProviderMask,
    ReduceAttentionPayload, ScanWyPayload, TypedOpExecutionPayload,
};
use crate::{ExecutionMapping, InlineDequantStage, TileAsyncLoadKind};

// ============================================================================
// Exact Rational Arithmetic (Zero-Approximation Dual & Overhead Certificates)
// ============================================================================

/// Exact reduced rational number `num / den` with `den > 0` and `gcd(|num|, den) == 1`.
///
/// Mirrors Python's `fractions.Fraction` used in `provider_closure.py` so dual
/// feasibility checks (`A^T y <= D^T z`, `C^T z <= 1`, `b^T y >= U`) are exact
/// and immune to floating-point rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ExactRational {
    num: i128,
    den: i128,
}

impl ExactRational {
    pub const ZERO: Self = Self { num: 0, den: 1 };
    pub const ONE: Self = Self { num: 1, den: 1 };

    /// Construct a reduced rational `num / den`. Returns `None` if `den == 0` or
    /// if `num == i128::MIN` / `den == i128::MIN` cannot be negated safely.
    pub const fn new(num: i128, den: i128) -> Option<Self> {
        if den == 0 || num == i128::MIN || den == i128::MIN {
            return None;
        }
        let (n, d) = if den < 0 { (-num, -den) } else { (num, den) };
        if n == 0 {
            return Some(Self::ZERO);
        }
        let g = gcd_u128(n.unsigned_abs(), d.unsigned_abs()) as i128;
        Some(Self {
            num: n / g,
            den: d / g,
        })
    }

    /// Construct an integer rational `n / 1`.
    pub const fn from_int(n: i128) -> Self {
        Self { num: n, den: 1 }
    }

    pub const fn num(self) -> i128 {
        self.num
    }

    pub const fn den(self) -> i128 {
        self.den
    }

    pub const fn is_zero(self) -> bool {
        self.num == 0
    }

    pub const fn is_nonnegative(self) -> bool {
        self.num >= 0
    }

    pub const fn is_positive(self) -> bool {
        self.num > 0
    }

    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        let g = gcd_u128(self.den.unsigned_abs(), rhs.den.unsigned_abs()) as i128;
        let lhs_scale = rhs.den / g;
        let rhs_scale = self.den / g;
        let Some(a) = self.num.checked_mul(lhs_scale) else {
            return None;
        };
        let Some(b) = rhs.num.checked_mul(rhs_scale) else {
            return None;
        };
        let Some(num) = a.checked_add(b) else {
            return None;
        };
        let Some(den) = self.den.checked_mul(lhs_scale) else {
            return None;
        };
        Self::new(num, den)
    }

    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        if rhs.num == i128::MIN {
            return None;
        }
        self.checked_add(Self {
            num: -rhs.num,
            den: rhs.den,
        })
    }

    pub const fn checked_mul(self, rhs: Self) -> Option<Self> {
        if self.num == 0 || rhs.num == 0 {
            return Some(Self::ZERO);
        }
        let g1 = gcd_u128(self.num.unsigned_abs(), rhs.den.unsigned_abs()) as i128;
        let g2 = gcd_u128(rhs.num.unsigned_abs(), self.den.unsigned_abs()) as i128;
        let Some(num) = (self.num / g1).checked_mul(rhs.num / g2) else {
            return None;
        };
        let Some(den) = (self.den / g2).checked_mul(rhs.den / g1) else {
            return None;
        };
        Self::new(num, den)
    }

    pub const fn checked_div(self, rhs: Self) -> Option<Self> {
        if rhs.num == 0 {
            return None;
        }
        let Some(inv) = Self::new(rhs.den, rhs.num) else {
            return None;
        };
        self.checked_mul(inv)
    }
}

const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    if a == 0 { 1 } else { a }
}

impl Ord for ExactRational {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        if let (Some(lhs), Some(rhs)) = (
            self.num.checked_mul(other.den),
            other.num.checked_mul(self.den),
        ) {
            return lhs.cmp(&rhs);
        }
        // Fallback for extreme values: compare integer parts, then remainders.
        let (q1, r1) = (self.num.div_euclid(self.den), self.num.rem_euclid(self.den));
        let (q2, r2) = (
            other.num.div_euclid(other.den),
            other.num.rem_euclid(other.den),
        );
        q1.cmp(&q2).then_with(|| {
            // 0 <= r1 < self.den, 0 <= r2 < other.den; compare r1/d1 vs r2/d2 via u128 widening.
            let a = (r1 as u128).checked_mul(other.den as u128);
            let b = (r2 as u128).checked_mul(self.den as u128);
            match (a, b) {
                (Some(x), Some(y)) => x.cmp(&y),
                _ => {
                    // Compare via f64 only if both remainders overflow u128 (> 2^64).
                    let f1 = (r1 as f64) / (self.den as f64);
                    let f2 = (r2 as f64) / (other.den as f64);
                    f1.total_cmp(&f2)
                }
            }
        })
    }
}

impl PartialOrd for ExactRational {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for ExactRational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

// ============================================================================
// Closed Capability Grammar
// ============================================================================

/// High-level axis of the closed capability grammar.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum CapabilityGrammarCategory {
    Primitive,
    LayoutAndDecoder,
    TransportAndStaging,
    Composition,
}

/// Exhaustive, machine-checkable closed capability grammar covering every legal
/// target primitive, layout/decoder, transport/staging, and composition family.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum CapabilityGrammarFamily {
    // --- Compute & Matrix Primitives ---
    /// Exact ordered serial / scalar fallback (always legal on every target).
    ScalarExact,
    /// CUDA subgroup warp-level MMA (`mma.sync`, `MatrixAtomScope::Subgroup`).
    CudaWarpMma,
    /// Hopper 4-warp asynchronous WGMMA (`MatrixAtomScope::Warpgroup { warps: 4 }`, SM90+ / PTX 8.0+).
    CudaHopperWgmma,
    /// Blackwell CTA-group tensor-memory MMA (`tcgen05`, `MatrixAtomScope::CtaGroup { ctas: 1 | 2 }`, SM100+ / PTX 8.6+).
    CudaBlackwellTcgen05,
    /// Metal SIMD-group explicit-lane matrix (`simdgroup_matrix`).
    MetalSimdgroupMatrix,
    /// Metal Apple10+ / MSL 4+ opaque cooperative tensor/NAX (`metal_mma_uses_nax`).
    MetalNax,
    /// Vulkan `VK_KHR_cooperative_matrix` (`Subgroup` + `OpaqueCooperative`).
    VulkanCooperativeMatrix,
    /// Vulkan subgroup modes (pipeline-creation width pinning, `REQUIRE_FULL_SUBGROUPS_BIT`, subgroup ops).
    VulkanSubgroupModes,
    /// CPU vector SIMD (`CpuIsa { simd_lanes >= 4, .. }`: AVX2/AVX-512/NEON).
    CpuSimd,
    /// Intel AMX stateful tile matrix (`TileConfig`, 16×16×32 BF16/F16 or 16×16×64 S8).
    CpuAmx,
    /// ARM SME / SME2 streaming matrix (`StreamingMatrix`).
    CpuSme,

    // --- Layouts & Packed Decoders ---
    /// 4-bit quantized decoder (`q4_0` / `q4_k` SWAR or bit-extract decode).
    PackedQ4Decoder,
    /// 8-bit quantized decoder (`q8_0` / `q8g32s` unpack & scale fold).
    PackedQ8Decoder,
    /// Hardware 4×8-bit packed integer dot (`dp4a` / `OpSDot` / `sdot` / `vpdpbssd` / S8 MMA).
    PackedQ8IntDot,
    /// Multi-lane float-container paired-Q8 / G2 decoder (`x0 + 4096*x1` on certified domain).
    PairedQ8Decoder,
    /// Native hardware block-scaled NVFP4 (`MatrixElem::NvFp4`, group 16, `Ue4m3`).
    NativeNvFp4,
    /// Native hardware block-scaled MXFP8 (`MatrixElem::MxFp8`, group 32, `Ue8m0`).
    NativeMxFp8,

    // --- Transports & Staging ---
    /// Direct synchronous global-to-register load.
    DirectLoad,
    /// CTA / workgroup / threadgroup shared-memory staged tile (`max_smem_bytes_per_cta > 0`).
    SharedTileStaging,
    /// CUDA SM80+ asynchronous global-to-SMEM copy (`cp.async`).
    CudaCpAsync,
    /// CUDA SM90+ 2D Tensor Memory Accelerator bulk transfer (`TmaBulk2D` + mbarrier).
    CudaTmaBulk2D,

    // --- Composition & Decomposition ---
    /// Subgroup-cooperative multi-row-warp / subwarp decode.
    MultiRowWarpDecode,
    /// Split-K contraction / Split-KV reduction with explicit partial + merge.
    SplitKDecomposition,
    /// Non-interval convex order-ideal join across independent DAG parents.
    NonIntervalOrderIdealJoin,
    /// Shared input/activation transform across sibling contractions (`PreQuantizeActI8`).
    InputTransformSharing,
    /// Matrix-State Chunked WY recurrence scan (`Rank1Affine` / Gated Delta).
    ScanMatrixChunkedWy,
    /// FlashAttention-2 tiled prefill attention.
    AttentionFa2Prefill,
    /// Decode Split-KV attention (partial + merge).
    AttentionDecodeSplitKv,
    /// Multi-rank collective exchange (`Statement::Collective`).
    CollectiveExchange,
}

impl CapabilityGrammarFamily {
    /// Complete closed enumeration of every grammar family.
    pub const ALL: &'static [Self] = &[
        Self::ScalarExact,
        Self::CudaWarpMma,
        Self::CudaHopperWgmma,
        Self::CudaBlackwellTcgen05,
        Self::MetalSimdgroupMatrix,
        Self::MetalNax,
        Self::VulkanCooperativeMatrix,
        Self::VulkanSubgroupModes,
        Self::CpuSimd,
        Self::CpuAmx,
        Self::CpuSme,
        Self::PackedQ4Decoder,
        Self::PackedQ8Decoder,
        Self::PackedQ8IntDot,
        Self::PairedQ8Decoder,
        Self::NativeNvFp4,
        Self::NativeMxFp8,
        Self::DirectLoad,
        Self::SharedTileStaging,
        Self::CudaCpAsync,
        Self::CudaTmaBulk2D,
        Self::MultiRowWarpDecode,
        Self::SplitKDecomposition,
        Self::NonIntervalOrderIdealJoin,
        Self::InputTransformSharing,
        Self::ScanMatrixChunkedWy,
        Self::AttentionFa2Prefill,
        Self::AttentionDecodeSplitKv,
        Self::CollectiveExchange,
    ];

    pub const fn category(self) -> CapabilityGrammarCategory {
        match self {
            Self::ScalarExact
            | Self::CudaWarpMma
            | Self::CudaHopperWgmma
            | Self::CudaBlackwellTcgen05
            | Self::MetalSimdgroupMatrix
            | Self::MetalNax
            | Self::VulkanCooperativeMatrix
            | Self::VulkanSubgroupModes
            | Self::CpuSimd
            | Self::CpuAmx
            | Self::CpuSme => CapabilityGrammarCategory::Primitive,
            Self::PackedQ4Decoder
            | Self::PackedQ8Decoder
            | Self::PackedQ8IntDot
            | Self::PairedQ8Decoder
            | Self::NativeNvFp4
            | Self::NativeMxFp8 => CapabilityGrammarCategory::LayoutAndDecoder,
            Self::DirectLoad
            | Self::SharedTileStaging
            | Self::CudaCpAsync
            | Self::CudaTmaBulk2D => CapabilityGrammarCategory::TransportAndStaging,
            Self::MultiRowWarpDecode
            | Self::SplitKDecomposition
            | Self::NonIntervalOrderIdealJoin
            | Self::InputTransformSharing
            | Self::ScanMatrixChunkedWy
            | Self::AttentionFa2Prefill
            | Self::AttentionDecodeSplitKv
            | Self::CollectiveExchange => CapabilityGrammarCategory::Composition,
        }
    }

    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::ScalarExact => "primitive.scalar_exact",
            Self::CudaWarpMma => "primitive.cuda_warp_mma",
            Self::CudaHopperWgmma => "primitive.cuda_hopper_wgmma",
            Self::CudaBlackwellTcgen05 => "primitive.cuda_blackwell_tcgen05",
            Self::MetalSimdgroupMatrix => "primitive.metal_simdgroup_matrix",
            Self::MetalNax => "primitive.metal_nax",
            Self::VulkanCooperativeMatrix => "primitive.vulkan_cooperative_matrix",
            Self::VulkanSubgroupModes => "primitive.vulkan_subgroup_modes",
            Self::CpuSimd => "primitive.cpu_simd",
            Self::CpuAmx => "primitive.cpu_amx",
            Self::CpuSme => "primitive.cpu_sme",
            Self::PackedQ4Decoder => "decoder.packed_q4",
            Self::PackedQ8Decoder => "decoder.packed_q8",
            Self::PackedQ8IntDot => "decoder.packed_q8_int_dot",
            Self::PairedQ8Decoder => "decoder.paired_q8",
            Self::NativeNvFp4 => "decoder.native_nvfp4",
            Self::NativeMxFp8 => "decoder.native_mxfp8",
            Self::DirectLoad => "transport.direct_load",
            Self::SharedTileStaging => "transport.shared_tile_staging",
            Self::CudaCpAsync => "transport.cuda_cp_async",
            Self::CudaTmaBulk2D => "transport.cuda_tma_bulk_2d",
            Self::MultiRowWarpDecode => "composition.multi_row_warp_decode",
            Self::SplitKDecomposition => "composition.split_k_decomposition",
            Self::NonIntervalOrderIdealJoin => "composition.non_interval_order_ideal_join",
            Self::InputTransformSharing => "composition.input_transform_sharing",
            Self::ScanMatrixChunkedWy => "composition.scan_matrix_chunked_wy",
            Self::AttentionFa2Prefill => "composition.attention_fa2_prefill",
            Self::AttentionDecodeSplitKv => "composition.attention_decode_split_kv",
            Self::CollectiveExchange => "composition.collective_exchange",
        }
    }

    /// Determine whether this grammar family is physically legal on `device`,
    /// intersecting `dialect_floor`, `capabilities`, and `limits`.
    pub fn is_legal_on(self, device: &DeviceSpec) -> bool {
        let caps = device.capabilities();
        let limits = device.limits();
        let floor = device.dialect_floor();

        match self {
            Self::ScalarExact
            | Self::DirectLoad
            | Self::PackedQ4Decoder
            | Self::NonIntervalOrderIdealJoin
            | Self::InputTransformSharing
            | Self::CollectiveExchange => true,

            Self::SharedTileStaging => limits.max_smem_bytes_per_cta > 0,

            Self::SplitKDecomposition => limits.max_grid_dim.iter().any(|&d| d > 1),

            Self::MultiRowWarpDecode => {
                caps.subgroup != SubgroupContract::NoSubgroup
                    && caps.subgroup_ops.supports_reduction()
            }

            Self::ScanMatrixChunkedWy => {
                crate::physics::device_avail_smem_per_cta(device) > 0
                    && caps.subgroup_ops.basic
                    && caps.subgroup_ops.shuffle
                    && caps.subgroup.full_widths().next().is_some()
            }

            Self::AttentionFa2Prefill => {
                limits.max_smem_bytes_per_cta > 0
                    && caps.subgroup != SubgroupContract::NoSubgroup
                    && caps.subgroup_ops.supports_reduction()
            }

            Self::AttentionDecodeSplitKv => {
                caps.subgroup != SubgroupContract::NoSubgroup
                    && caps.subgroup_ops.supports_reduction()
                    && limits.max_grid_dim.iter().any(|&d| d > 1)
            }

            Self::PackedQ8Decoder => caps.storage.storage_buffer_8bit,

            Self::PairedQ8Decoder => caps.storage.storage_buffer_8bit,

            Self::PackedQ8IntDot => {
                caps.packed_dots.iter().any(|dot| {
                    dot.hardware_accelerated
                        && dot.input_bits == 8
                        && (dot.supports_sign_mode(PackedDotSignMode::SignedSigned)
                            || dot.supports_sign_mode(PackedDotSignMode::MixedSignedness))
                }) || caps.matrix_atoms.iter().any(|atom| {
                    (atom.a == MatrixElem::S8 || atom.b == MatrixElem::S8)
                        && caps.has_matrix_atom(atom)
                })
            }

            Self::NativeNvFp4 => caps.matrix_atoms.iter().any(|atom| {
                (atom.a == MatrixElem::NvFp4 || atom.b == MatrixElem::NvFp4)
                    && matches!(
                        atom.scale_support,
                        MatrixScaleSupport::BlockScaled {
                            group_elems: 16,
                            scale_format: MatrixScaleFormat::Ue4m3,
                            ..
                        }
                    )
                    && caps.has_matrix_atom(atom)
            }),

            Self::NativeMxFp8 => caps.matrix_atoms.iter().any(|atom| {
                (atom.a == MatrixElem::MxFp8 || atom.b == MatrixElem::MxFp8)
                    && matches!(
                        atom.scale_support,
                        MatrixScaleSupport::BlockScaled {
                            group_elems: 32,
                            scale_format: MatrixScaleFormat::Ue8m0,
                            ..
                        }
                    )
                    && caps.has_matrix_atom(atom)
            }),

            Self::CudaWarpMma => {
                matches!(floor, DialectVersionFloor::CudaPtx { .. })
                    && caps.matrix_atoms.iter().any(|atom| {
                        atom.scope == MatrixAtomScope::Subgroup && caps.has_matrix_atom(atom)
                    })
            }

            Self::CudaHopperWgmma => {
                matches!(
                    floor,
                    DialectVersionFloor::CudaPtx {
                        sm_arch,
                        ptx_major,
                        ..
                    } if sm_arch >= 90 && ptx_major >= 8
                ) && limits.max_threads_per_cta >= 128
                    && caps.matrix_atoms.iter().any(|atom| {
                        matches!(atom.scope, MatrixAtomScope::Warpgroup { warps: 4 })
                            && caps.has_matrix_atom(atom)
                    })
            }

            Self::CudaBlackwellTcgen05 => {
                matches!(
                    floor,
                    DialectVersionFloor::CudaPtx {
                        sm_arch,
                        ptx_major,
                        ptx_minor,
                    } if (100..120).contains(&sm_arch)
                        && (ptx_major > 8 || (ptx_major == 8 && ptx_minor >= 6))
                ) && caps.matrix_atoms.iter().any(|atom| {
                    matches!(atom.scope, MatrixAtomScope::CtaGroup { ctas: 1 | 2 })
                        && caps.has_matrix_atom(atom)
                })
            }

            Self::CudaCpAsync => {
                matches!(
                    floor,
                    DialectVersionFloor::CudaPtx { sm_arch, .. } if sm_arch >= 80
                ) && limits.max_smem_bytes_per_cta > 0
            }

            Self::CudaTmaBulk2D => {
                matches!(
                    floor,
                    DialectVersionFloor::CudaPtx {
                        sm_arch,
                        ptx_major,
                        ..
                    } if sm_arch >= 90 && ptx_major >= 8
                ) && limits.max_smem_bytes_per_cta > 0
            }

            Self::MetalSimdgroupMatrix => {
                matches!(floor, DialectVersionFloor::MetalMsl { .. })
                    && caps.matrix_atoms.iter().any(|atom| {
                        atom.scope == MatrixAtomScope::Subgroup
                            && atom.layout == MatrixLayoutTransparency::ExplicitLaneMap
                            && caps.has_matrix_atom(atom)
                    })
            }

            Self::MetalNax => {
                matches!(
                    floor,
                    DialectVersionFloor::MetalMsl {
                        gpu_family,
                        msl_major,
                        ..
                    } if gpu_family >= 10 && msl_major >= 4
                ) && caps.matrix_atoms.iter().any(|atom| {
                    atom.layout == MatrixLayoutTransparency::OpaqueCooperative
                        && caps.has_matrix_atom(atom)
                })
            }

            Self::VulkanCooperativeMatrix => {
                matches!(floor, DialectVersionFloor::VulkanSpirv { .. })
                    && caps.matrix_atoms.iter().any(|atom| {
                        atom.scope == MatrixAtomScope::Subgroup
                            && atom.layout == MatrixLayoutTransparency::OpaqueCooperative
                            && caps.has_matrix_atom(atom)
                    })
            }

            Self::VulkanSubgroupModes => {
                matches!(floor, DialectVersionFloor::VulkanSpirv { .. })
                    && caps.subgroup != SubgroupContract::NoSubgroup
                    && (caps.subgroup.can_pin_size_at_pipeline_creation()
                        || caps.subgroup.supports_require_full_subgroups()
                        || caps.subgroup_ops.supports_reduction())
            }

            Self::CpuSimd => {
                matches!(
                    floor,
                    DialectVersionFloor::CpuIsa { simd_lanes, .. } if simd_lanes >= 4
                )
            }

            Self::CpuAmx => {
                matches!(
                    floor,
                    DialectVersionFloor::CpuIsa {
                        arch: CpuArchKind::X86_64,
                        ..
                    }
                ) && caps
                    .matrix_atoms
                    .iter()
                    .any(|atom| atom.amx_input(&caps.execution_mode_edges).is_some())
            }

            Self::CpuSme => {
                matches!(
                    floor,
                    DialectVersionFloor::CpuIsa {
                        arch: CpuArchKind::Aarch64,
                        ..
                    }
                ) && caps.matrix_atoms.iter().any(|atom| {
                    atom.scope == MatrixAtomScope::Thread
                        && atom.mode_edge_index.is_some_and(|idx| {
                            caps.execution_mode_edges
                                .get(usize::from(idx))
                                .is_some_and(|edge| edge.kind == ExecutionModeKind::StreamingMatrix)
                        })
                })
            }
        }
    }
}

/// Derive the complete closed set of capability grammar families legally
/// realizable on `device`.
pub fn enumerate_legal_grammar_families(device: &DeviceSpec) -> BTreeSet<CapabilityGrammarFamily> {
    CapabilityGrammarFamily::ALL
        .iter()
        .copied()
        .filter(|family| family.is_legal_on(device))
        .collect()
}

// ============================================================================
// Real Production Provider Catalog & Checkable Family Witnesses
// ============================================================================

/// Derive the exact set of [`CapabilityGrammarFamily`]s actually constructed by
/// a real [`ProductionProviderId`] on `device`.
///
/// Reflects the real production constructors in `providers/{contract_map,
/// reduce_attention, scan_wy, ordered_protocol}.rs` and `partition.rs` using
/// their single-owner legality predicates (`matrix_atom_supported_by_tiled_mma`,
/// `metal_mma_uses_nax`, `MatrixAtomSpec::amx_input`, `device_avail_smem_per_cta`,
/// subgroup contracts, etc.). Unimplemented hardware families (such as
/// Blackwell `tcgen05`, CUDA `TmaBulk2D`, ARM `CpuSme`, and `PairedQ8Decoder`)
/// are intentionally NOT claimed by any provider so completeness certification
/// keeps them honestly open as [`FamilyWitness::FrontierResidual`] until
/// implemented or closed by an exact dual/translation witness.
pub fn production_provider_covered_families(
    provider: ProductionProviderId,
    device: &DeviceSpec,
) -> BTreeSet<CapabilityGrammarFamily> {
    use CapabilityGrammarFamily::*;

    let caps = device.capabilities();
    let limits = device.limits();
    let floor = device.dialect_floor();
    let mut covered = BTreeSet::new();

    match provider {
        ProductionProviderId::ContractTensorCoreMma => {
            // `contract_map.rs` GPU tiled MMA branch gates every matrix atom on
            // `crate::matrix_atom_supported_by_tiled_mma(atom, floor)`.
            let tiled_atoms: Vec<_> = caps
                .matrix_atoms
                .iter()
                .filter(|atom| {
                    caps.has_matrix_atom(atom)
                        && crate::matrix_atom_supported_by_tiled_mma(atom, floor)
                })
                .collect();

            if !tiled_atoms.is_empty() {
                if limits.max_smem_bytes_per_cta > 0 {
                    covered.insert(SharedTileStaging);
                }

                match floor {
                    DialectVersionFloor::CudaPtx { .. } => {
                        if tiled_atoms
                            .iter()
                            .any(|atom| atom.scope == MatrixAtomScope::Subgroup)
                            && CudaWarpMma.is_legal_on(device)
                        {
                            covered.insert(CudaWarpMma);
                        }
                        if tiled_atoms
                            .iter()
                            .any(|atom| matches!(atom.scope, MatrixAtomScope::Warpgroup { warps: 4 }))
                            && CudaHopperWgmma.is_legal_on(device)
                        {
                            covered.insert(CudaHopperWgmma);
                        }
                        // Note: `CudaCpAsync` is intentionally NOT inferred from
                        // `DeviceSpec` legality alone. It requires an actual emitted
                        // `TileAsyncLoadKind::CpAsync16` tiled-pipeline witness via
                        // `ProviderCatalog::observe_frontier` / `observe_alternative`.
                        if tiled_atoms.iter().any(|atom| {
                            (atom.a == MatrixElem::NvFp4 || atom.b == MatrixElem::NvFp4)
                                && matches!(
                                    atom.scale_support,
                                    MatrixScaleSupport::BlockScaled {
                                        group_elems: 16,
                                        scale_format: MatrixScaleFormat::Ue4m3,
                                        ..
                                    }
                                )
                        }) && NativeNvFp4.is_legal_on(device)
                        {
                            covered.insert(NativeNvFp4);
                        }
                        if tiled_atoms.iter().any(|atom| {
                            (atom.a == MatrixElem::MxFp8 || atom.b == MatrixElem::MxFp8)
                                && matches!(
                                    atom.scale_support,
                                    MatrixScaleSupport::BlockScaled {
                                        group_elems: 32,
                                        scale_format: MatrixScaleFormat::Ue8m0,
                                        ..
                                    }
                                )
                        }) && NativeMxFp8.is_legal_on(device)
                        {
                            covered.insert(NativeMxFp8);
                        }
                    }
                    DialectVersionFloor::MetalMsl { .. } => {
                        if tiled_atoms.iter().any(|atom| {
                            atom.scope == MatrixAtomScope::Subgroup
                                && atom.layout == MatrixLayoutTransparency::ExplicitLaneMap
                                && !crate::metal_mma_uses_nax(floor, atom)
                        }) && MetalSimdgroupMatrix.is_legal_on(device)
                        {
                            covered.insert(MetalSimdgroupMatrix);
                        }
                        if tiled_atoms
                            .iter()
                            .any(|atom| crate::metal_mma_uses_nax(floor, atom))
                            && MetalNax.is_legal_on(device)
                        {
                            covered.insert(MetalNax);
                        }
                    }
                    DialectVersionFloor::VulkanSpirv { .. } => {
                        if tiled_atoms.iter().any(|atom| {
                            atom.scope == MatrixAtomScope::Subgroup
                                && atom.layout == MatrixLayoutTransparency::OpaqueCooperative
                        }) && VulkanCooperativeMatrix.is_legal_on(device)
                        {
                            covered.insert(VulkanCooperativeMatrix);
                        }
                    }
                    DialectVersionFloor::CpuIsa { .. } => {}
                }

                if tiled_atoms
                    .iter()
                    .any(|atom| atom.a == MatrixElem::S8 || atom.b == MatrixElem::S8)
                    && PackedQ8IntDot.is_legal_on(device)
                {
                    covered.insert(PackedQ8IntDot);
                }
            }
        }

        ProductionProviderId::ContractCpuMatrix => {
            // `contract_map.rs` CPU thread-matrix branch currently constructs
            // x86_64 Intel AMX (`TileConfig`) BF16/F16 tiles; ARM SME is open.
            if matches!(
                floor,
                DialectVersionFloor::CpuIsa {
                    arch: CpuArchKind::X86_64,
                    ..
                }
            ) && caps.matrix_atoms.iter().any(|atom| {
                matches!(
                    atom.amx_input(&caps.execution_mode_edges),
                    Some(MatrixElem::BF16 | MatrixElem::F16)
                )
            }) && CpuAmx.is_legal_on(device)
            {
                covered.insert(CpuAmx);
            }
        }

        ProductionProviderId::ContractMultiRowWarp => {
            if MultiRowWarpDecode.is_legal_on(device) {
                covered.insert(MultiRowWarpDecode);
            }
            if CpuSimd.is_legal_on(device) {
                covered.insert(CpuSimd);
            }
            if VulkanSubgroupModes.is_legal_on(device) {
                covered.insert(VulkanSubgroupModes);
            }
            if PackedQ4Decoder.is_legal_on(device) {
                covered.insert(PackedQ4Decoder);
            }
            if PackedQ8Decoder.is_legal_on(device) {
                covered.insert(PackedQ8Decoder);
            }
            if caps.packed_dots.iter().any(|dot| {
                dot.hardware_accelerated
                    && dot.input_bits == 8
                    && (dot.supports_sign_mode(PackedDotSignMode::SignedSigned)
                        || dot.supports_sign_mode(PackedDotSignMode::MixedSignedness))
            }) && PackedQ8IntDot.is_legal_on(device)
            {
                covered.insert(PackedQ8IntDot);
            }
        }

        ProductionProviderId::ContractSplitK => {
            // `contract_map.rs::DenseSplitDomain` requires subgroup shuffle
            // reduction plus a multi-slice Z grid (`max_grid_dim[2] >= 2`).
            if caps.subgroup != SubgroupContract::NoSubgroup
                && caps.subgroup_ops.shuffle
                && limits.max_grid_dim[2] >= 2
                && SplitKDecomposition.is_legal_on(device)
            {
                covered.insert(SplitKDecomposition);
            }
        }

        ProductionProviderId::ContractExactSerial => {
            covered.insert(ScalarExact);
            covered.insert(DirectLoad);
        }

        ProductionProviderId::MovementMap | ProductionProviderId::MovementIndexedAccess => {
            covered.insert(DirectLoad);
        }

        ProductionProviderId::AttentionFa2Prefill => {
            if AttentionFa2Prefill.is_legal_on(device) {
                covered.insert(AttentionFa2Prefill);
                if SharedTileStaging.is_legal_on(device) {
                    covered.insert(SharedTileStaging);
                }
            }
        }

        ProductionProviderId::AttentionDecodeSplitKv => {
            if AttentionDecodeSplitKv.is_legal_on(device) {
                covered.insert(AttentionDecodeSplitKv);
            }
        }

        ProductionProviderId::AttentionPreparedKNorm => {
            if SharedTileStaging.is_legal_on(device)
                && caps.subgroup != SubgroupContract::NoSubgroup
                && caps.subgroup_ops.supports_reduction()
            {
                covered.insert(SharedTileStaging);
            }
        }

        ProductionProviderId::AttentionProgressiveReadout
        | ProductionProviderId::ReducePartitioned
        | ProductionProviderId::ScanTokenByToken
        | ProductionProviderId::OrderedProtocol
        | ProductionProviderId::OrderedRegion => {
            covered.insert(DirectLoad);
        }

        ProductionProviderId::ScanMatrixChunkedWy => {
            if ScanMatrixChunkedWy.is_legal_on(device) {
                covered.insert(ScanMatrixChunkedWy);
            }
        }

        ProductionProviderId::OrderedCollective => {
            if CollectiveExchange.is_legal_on(device) {
                covered.insert(CollectiveExchange);
            }
        }

        ProductionProviderId::PartitionRegionComposite => {
            if NonIntervalOrderIdealJoin.is_legal_on(device) {
                covered.insert(NonIntervalOrderIdealJoin);
            }
            if InputTransformSharing.is_legal_on(device) {
                covered.insert(InputTransformSharing);
            }
        }
    }

    covered
}

/// Extract the exact set of [`CapabilityGrammarFamily`]s directly witnessed by
/// an actually emitted production [`ExecutableAlternative`] on `device`.
///
/// Unlike static legality predicates, this inspects the concrete emitted
/// payload (`TilePipelineSpec::a_load`/`b_load` for `CpAsync16`/`TmaBulk2D`,
/// `TilePipelineSpec::mma`, `InlineDequantStage`, `ContractMrwRealization::split`,
/// `ScanWyPayload::MatrixChunkedWy`, `ReduceAttentionPayload`, etc.) so
/// transport and lowering families such as [`CapabilityGrammarFamily::CudaCpAsync`]
/// are never claimed without an actual emitted pipeline witness.
pub fn observed_grammar_families_from_alternative(
    alt: &ExecutableAlternative,
    device: &DeviceSpec,
) -> BTreeSet<CapabilityGrammarFamily> {
    use CapabilityGrammarFamily::*;

    let caps = device.capabilities();
    let floor = device.dialect_floor();
    let mut witnessed = BTreeSet::new();

    match &alt.payload {
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma {
            realization,
            ..
        }) => {
            let tp = &realization.tile_pipeline;
            match realization.mapping {
                ExecutionMapping::GpuSimt { .. } => {
                    if (tp.smem_layout.total_smem_bytes > 0 || alt.physical_spec.smem_bytes > 0)
                        && SharedTileStaging.is_legal_on(device)
                    {
                        witnessed.insert(SharedTileStaging);
                    }
                    if realization.use_cp_async
                        && (matches!(tp.a_load, TileAsyncLoadKind::CpAsync16 { .. })
                            || matches!(tp.b_load, TileAsyncLoadKind::CpAsync16 { .. }))
                        && CudaCpAsync.is_legal_on(device)
                    {
                        witnessed.insert(CudaCpAsync);
                    }
                    if (matches!(tp.a_load, TileAsyncLoadKind::TmaBulk2D { .. })
                        || matches!(tp.b_load, TileAsyncLoadKind::TmaBulk2D { .. }))
                        && CudaTmaBulk2D.is_legal_on(device)
                    {
                        witnessed.insert(CudaTmaBulk2D);
                    }
                    match floor {
                        DialectVersionFloor::CudaPtx { .. } => {
                            if tp.mma.scope == MatrixAtomScope::Subgroup
                                && CudaWarpMma.is_legal_on(device)
                            {
                                witnessed.insert(CudaWarpMma);
                            }
                            if matches!(tp.mma.scope, MatrixAtomScope::Warpgroup { warps: 4 })
                                && CudaHopperWgmma.is_legal_on(device)
                            {
                                witnessed.insert(CudaHopperWgmma);
                            }
                            if matches!(tp.mma.scope, MatrixAtomScope::CtaGroup { ctas: 1 | 2 })
                                && CudaBlackwellTcgen05.is_legal_on(device)
                            {
                                witnessed.insert(CudaBlackwellTcgen05);
                            }
                        }
                        DialectVersionFloor::MetalMsl { .. } => {
                            if crate::metal_mma_uses_nax(floor, &tp.mma)
                                && MetalNax.is_legal_on(device)
                            {
                                witnessed.insert(MetalNax);
                            } else if tp.mma.scope == MatrixAtomScope::Subgroup
                                && tp.mma.layout == MatrixLayoutTransparency::ExplicitLaneMap
                                && MetalSimdgroupMatrix.is_legal_on(device)
                            {
                                witnessed.insert(MetalSimdgroupMatrix);
                            }
                        }
                        DialectVersionFloor::VulkanSpirv { .. } => {
                            if tp.mma.scope == MatrixAtomScope::Subgroup
                                && tp.mma.layout == MatrixLayoutTransparency::OpaqueCooperative
                                && VulkanCooperativeMatrix.is_legal_on(device)
                            {
                                witnessed.insert(VulkanCooperativeMatrix);
                            }
                        }
                        DialectVersionFloor::CpuIsa { .. } => {}
                    }
                    for stage in [&tp.a_dequant, &tp.b_dequant] {
                        match stage {
                            InlineDequantStage::BlockScaledNative { .. } => {
                                if (tp.mma.a == MatrixElem::NvFp4 || tp.mma.b == MatrixElem::NvFp4)
                                    && NativeNvFp4.is_legal_on(device)
                                {
                                    witnessed.insert(NativeNvFp4);
                                }
                                if (tp.mma.a == MatrixElem::MxFp8 || tp.mma.b == MatrixElem::MxFp8)
                                    && NativeMxFp8.is_legal_on(device)
                                {
                                    witnessed.insert(NativeMxFp8);
                                }
                            }
                            InlineDequantStage::QuantizedInt8GroupFold { .. } => {
                                if PackedQ8IntDot.is_legal_on(device) {
                                    witnessed.insert(PackedQ8IntDot);
                                }
                            }
                            InlineDequantStage::SwarToSmem { .. }
                            | InlineDequantStage::SwarToReg { .. } => {
                                witnessed.insert(PackedQ4Decoder);
                            }
                            InlineDequantStage::None => {}
                        }
                    }
                }
                ExecutionMapping::CpuSimd { .. } => {
                    if tp.mma.amx_input(&caps.execution_mode_edges).is_some()
                        && CpuAmx.is_legal_on(device)
                    {
                        witnessed.insert(CpuAmx);
                    }
                    if tp.mma.scope == MatrixAtomScope::Thread
                        && tp.mma.mode_edge_index.is_some_and(|idx| {
                            caps.execution_mode_edges
                                .get(usize::from(idx))
                                .is_some_and(|e| e.kind == ExecutionModeKind::StreamingMatrix)
                        })
                        && CpuSme.is_legal_on(device)
                    {
                        witnessed.insert(CpuSme);
                    }
                }
            }
        }
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
            realization,
            ..
        }) => {
            if realization.split.is_some() {
                if SplitKDecomposition.is_legal_on(device) {
                    witnessed.insert(SplitKDecomposition);
                }
            } else {
                match realization.mapping {
                    ExecutionMapping::CpuSimd { .. } => {
                        if CpuSimd.is_legal_on(device) {
                            witnessed.insert(CpuSimd);
                        }
                    }
                    ExecutionMapping::GpuSimt { .. } => {
                        if MultiRowWarpDecode.is_legal_on(device) {
                            witnessed.insert(MultiRowWarpDecode);
                        }
                        if VulkanSubgroupModes.is_legal_on(device) {
                            witnessed.insert(VulkanSubgroupModes);
                        }
                    }
                }
            }
        }
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractExactSerial { .. }) => {
            witnessed.insert(ScalarExact);
            witnessed.insert(DirectLoad);
        }
        TypedOpExecutionPayload::ContractMap(
            ContractMapPayload::Map { .. } | ContractMapPayload::IndexedAccess { .. },
        ) => {
            witnessed.insert(DirectLoad);
        }
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(_)) => {
            if AttentionFa2Prefill.is_legal_on(device) {
                witnessed.insert(AttentionFa2Prefill);
            }
            if alt.physical_spec.smem_bytes > 0 && SharedTileStaging.is_legal_on(device) {
                witnessed.insert(SharedTileStaging);
            }
        }
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(_)) => {
            if AttentionDecodeSplitKv.is_legal_on(device) {
                witnessed.insert(AttentionDecodeSplitKv);
            }
        }
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::PreparedKNorm {
            normed_smem_bytes,
            ..
        }) => {
            if *normed_smem_bytes > 0 && SharedTileStaging.is_legal_on(device) {
                witnessed.insert(SharedTileStaging);
            }
        }
        TypedOpExecutionPayload::ReduceAttention(
            ReduceAttentionPayload::ProgressiveReadout { .. }
            | ReduceAttentionPayload::PartitionedReduce(_),
        ) => {
            witnessed.insert(DirectLoad);
        }
        TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(_)) => {
            if ScanMatrixChunkedWy.is_legal_on(device) {
                witnessed.insert(ScanMatrixChunkedWy);
            }
        }
        TypedOpExecutionPayload::ScanWy(ScanWyPayload::TokenByToken { .. }) => {
            witnessed.insert(DirectLoad);
        }
        TypedOpExecutionPayload::OrderedProtocol(OrderedProtocolPayload::Collective { .. }) => {
            witnessed.insert(CollectiveExchange);
        }
        TypedOpExecutionPayload::OrderedProtocol(
            OrderedProtocolPayload::Protocol { .. } | OrderedProtocolPayload::OrderedRegion { .. },
        ) => {
            witnessed.insert(DirectLoad);
        }
        TypedOpExecutionPayload::RegionComposite(_) => {
            witnessed.insert(NonIntervalOrderIdealJoin);
            witnessed.insert(InputTransformSharing);
        }
    }

    witnessed
}

/// Registry of active real production compiler providers and the grammar
/// families each provider actually constructs on a target [`DeviceSpec`].
///
/// Keyed strictly by [`ProductionProviderId`] (never synthetic strings) and
/// constructed exclusively from the real production provider registry plus
/// concrete emitted-candidate witnesses observed via [`Self::observe_frontier`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderCatalog {
    mask: ProductionProviderMask,
    providers: BTreeMap<ProductionProviderId, BTreeSet<CapabilityGrammarFamily>>,
    observed_families: BTreeMap<CapabilityGrammarFamily, ProductionProviderId>,
}

impl ProviderCatalog {
    /// Construct a [`ProviderCatalog`] for `device` strictly from the real
    /// production providers enabled in `mask`.
    pub fn from_production_mask(device: &DeviceSpec, mask: ProductionProviderMask) -> Self {
        let mut providers = BTreeMap::new();
        for provider in mask.enabled_providers() {
            let covered = production_provider_covered_families(provider, device);
            if !covered.is_empty() {
                providers.insert(provider, covered);
            }
        }
        Self {
            mask,
            providers,
            observed_families: BTreeMap::new(),
        }
    }

    /// Construct a [`ProviderCatalog`] for `device` from the currently active
    /// live [`ProductionProviderMask`] governing production frontier search.
    pub fn from_active_production(device: &DeviceSpec) -> Self {
        Self::from_production_mask(device, active_production_provider_mask())
    }

    /// Construct a [`ProviderCatalog`] for `device` with all real production
    /// providers enabled ([`ProductionProviderMask::ALL`]).
    pub fn from_all_production(device: &DeviceSpec) -> Self {
        Self::from_production_mask(device, ProductionProviderMask::ALL)
    }

    /// Record concrete grammar-family witnesses directly observed on an actual
    /// emitted [`ExecutableAlternative`], gated strictly on `self.mask`.
    pub fn observe_alternative(&mut self, device: &DeviceSpec, alt: &ExecutableAlternative) {
        let provider = alt.production_provider_id();
        if !self.mask.is_enabled(provider) {
            return;
        }
        let observed = observed_grammar_families_from_alternative(alt, device);
        if observed.is_empty() {
            return;
        }
        let entry = self.providers.entry(provider).or_default();
        for family in observed {
            if family.is_legal_on(device) {
                entry.insert(family);
                self.observed_families.entry(family).or_insert(provider);
            }
        }
    }

    /// Record concrete grammar-family witnesses from every surviving candidate
    /// in a real production [`FeasibleFrontier`], gated strictly on `self.mask`.
    pub fn observe_frontier(&mut self, device: &DeviceSpec, frontier: &FeasibleFrontier) {
        for entry in frontier.entries() {
            self.observe_alternative(device, &entry.alternative);
        }
    }

    /// Return a cloned catalog enriched with concrete emitted-candidate
    /// witnesses observed on `frontier`.
    pub fn with_observed_frontier(&self, device: &DeviceSpec, frontier: &FeasibleFrontier) -> Self {
        let mut next = self.clone();
        next.observe_frontier(device, frontier);
        next
    }

    /// Whether `family` was witnessed by an actual emitted production candidate
    /// (as opposed to static registry capability alone).
    pub fn has_emitted_witness(&self, family: CapabilityGrammarFamily) -> bool {
        self.observed_families
            .get(&family)
            .is_some_and(|&provider| self.covers(provider, family))
    }

    /// All grammar families backed by at least one observed emitted candidate.
    pub fn observed_families(&self) -> &BTreeMap<CapabilityGrammarFamily, ProductionProviderId> {
        &self.observed_families
    }

    /// The exact [`ProductionProviderMask`] represented by this catalog.
    pub const fn mask(&self) -> ProductionProviderMask {
        self.mask
    }

    /// Remove a real production provider completely (updating the live mask,
    /// family coverage, and emitted-candidate witnesses).
    pub fn remove_provider(&mut self, id: ProductionProviderId) -> bool {
        let was_enabled = self.mask.is_enabled(id);
        self.mask = self.mask.with_disabled(id);
        let removed_entry = self.providers.remove(&id).is_some();
        self.observed_families.retain(|_, provider| *provider != id);
        was_enabled || removed_entry
    }

    /// Return a cloned catalog with `id` disabled.
    pub fn with_disabled_provider(&self, id: ProductionProviderId) -> Self {
        let mut next = self.clone();
        next.remove_provider(id);
        next
    }

    /// Remove all coverage for a single grammar family across active providers.
    pub fn remove_family(&mut self, family: CapabilityGrammarFamily) -> usize {
        let mut removed = 0;
        for families in self.providers.values_mut() {
            if families.remove(&family) {
                removed += 1;
            }
        }
        self.providers.retain(|_, families| !families.is_empty());
        self.observed_families.remove(&family);
        removed
    }

    pub fn contains(&self, id: ProductionProviderId) -> bool {
        self.mask.is_enabled(id) && self.providers.contains_key(&id)
    }

    pub fn covers(&self, id: ProductionProviderId, family: CapabilityGrammarFamily) -> bool {
        self.mask.is_enabled(id)
            && self
                .providers
                .get(&id)
                .is_some_and(|families| families.contains(&family))
    }

    pub fn provider_for(&self, family: CapabilityGrammarFamily) -> Option<ProductionProviderId> {
        self.providers
            .iter()
            .find_map(|(&id, families)| families.contains(&family).then_some(id))
    }

    pub fn providers_for(&self, family: CapabilityGrammarFamily) -> Vec<ProductionProviderId> {
        self.providers
            .iter()
            .filter_map(|(&id, families)| families.contains(&family).then_some(id))
            .collect()
    }

    pub fn len(&self) -> usize {
        self.providers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.providers.is_empty()
    }
}

/// Construct a witness table from `catalog`: every legal family covered by an
/// enabled real production provider receives [`FamilyWitness::Reachable`];
/// every uncovered legal family receives [`FamilyWitness::FrontierResidual`].
pub fn build_witness_table_from_catalog(
    device: &DeviceSpec,
    catalog: &ProviderCatalog,
) -> BTreeMap<CapabilityGrammarFamily, FamilyWitness> {
    let mut witnesses = BTreeMap::new();
    for family in enumerate_legal_grammar_families(device) {
        if let Some(provider_id) = catalog.provider_for(family) {
            witnesses.insert(family, FamilyWitness::Reachable(provider_id));
        } else {
            let detail = if family == CapabilityGrammarFamily::CudaCpAsync {
                "no emitted TileAsyncLoadKind::CpAsync16 pipeline witness observed for transport.cuda_cp_async".to_string()
            } else {
                format!(
                    "no active production provider covers legal grammar family {}",
                    family.canonical_name()
                )
            };
            witnesses.insert(
                family,
                FamilyWitness::FrontierResidual(FrontierCut::Provider { detail }),
            );
        }
    }
    witnesses
}

/// Certified overhead bound for a [`FamilyWitness::PreservingTranslation`].
///
/// A cost-preserving translation satisfies `cost(translated) <= multiplicative_factor * cost(source) + additive_cost`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct TranslationOverheadBound {
    /// Multiplicative factor (must be `>= 1`).
    pub multiplicative_factor: ExactRational,
    /// Additive cost overhead (must be `>= 0`).
    pub additive_cost: ExactRational,
}

impl TranslationOverheadBound {
    /// Zero-overhead exact preservation (`1 * cost + 0`).
    pub const EXACT_ZERO: Self = Self {
        multiplicative_factor: ExactRational::ONE,
        additive_cost: ExactRational::ZERO,
    };

    pub const fn new(
        multiplicative_factor: ExactRational,
        additive_cost: ExactRational,
    ) -> Self {
        Self {
            multiplicative_factor,
            additive_cost,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.multiplicative_factor >= ExactRational::ONE
            && self.additive_cost >= ExactRational::ZERO
    }

    pub fn is_exact_zero(&self) -> bool {
        self.multiplicative_factor == ExactRational::ONE
            && self.additive_cost == ExactRational::ZERO
    }
}

/// One permitted operation `i` in a physical family's service-cover model:
/// covers `coverage[j] = a_{ji}` of obligation `j` and consumes `service[r] = d_{ri}`
/// of resource `r`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperationServiceRow {
    pub label: String,
    pub coverage: Vec<ExactRational>,
    pub service: Vec<ExactRational>,
}

/// Failure reason when machine-checking a [`DualLowerBoundWitness`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DualWitnessError {
    EmptyObligations,
    EmptyResources,
    EmptyOperations,
    DimensionMismatch {
        detail: &'static str,
    },
    NegativeValue {
        detail: &'static str,
    },
    NonPositiveCapacity {
        resource_index: usize,
    },
    ArithmeticOverflow,
    /// `C^T z > 1` violates the dual normalization constraint.
    CapacityWeightExceeded {
        capacity_dot_z: ExactRational,
    },
    /// Operation `i` violates `A_i^T y <= D_i^T z` (exposes an omitted or underpriced faster action).
    DualInequalityViolated {
        op_label: String,
        lhs: ExactRational,
        rhs: ExactRational,
    },
    /// Claimed lower bound exceeds the certified dual objective `b^T y`.
    ClaimedBoundExceedsDual {
        claimed: ExactRational,
        dual_objective: ExactRational,
    },
    /// Claimed lower bound does not reach the demonstrated incumbent upper bound `U`.
    BoundBelowIncumbent {
        claimed: ExactRational,
        incumbent: ExactRational,
    },
}

/// Independently checkable LP weak-duality witness (`provider-closure.md` §"A checkable physical proof"):
///
/// For obligations `j` with demand `b_j >= 0`, resources `r` with capacity `C_r > 0`,
/// and every permitted operation `i` in the family with coverage `a_{ji}` and service `d_{ri}`,
/// nonnegative prices `y >= 0` and weights `z >= 0` certify `b^T y <= T*` whenever:
/// - `C^T z <= 1`
/// - `A_i^T y <= D_i^T z` for **every** permitted operation `i` (including any omitted operation!)
/// - `b^T y >= bound >= incumbent_upper_bound`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DualLowerBoundWitness {
    pub obligation_prices: Vec<ExactRational>,
    pub obligation_demands: Vec<ExactRational>,
    pub resource_weights: Vec<ExactRational>,
    pub resource_capacities: Vec<ExactRational>,
    pub family_operations: Vec<OperationServiceRow>,
    pub incumbent_upper_bound: ExactRational,
}

impl DualLowerBoundWitness {
    /// Compute the exact dual objective `b^T y`.
    pub fn dual_objective(&self) -> Result<ExactRational, DualWitnessError> {
        if self.obligation_prices.len() != self.obligation_demands.len() {
            return Err(DualWitnessError::DimensionMismatch {
                detail: "obligation_prices.len() != obligation_demands.len()",
            });
        }
        let mut acc = ExactRational::ZERO;
        for (&b, &y) in self
            .obligation_demands
            .iter()
            .zip(self.obligation_prices.iter())
        {
            let term = b
                .checked_mul(y)
                .ok_or(DualWitnessError::ArithmeticOverflow)?;
            acc = acc
                .checked_add(term)
                .ok_or(DualWitnessError::ArithmeticOverflow)?;
        }
        Ok(acc)
    }

    /// Check whether a single operation satisfies `A_i^T y <= D_i^T z`.
    ///
    /// Used both inside [`Self::verify`] and in negative-control tests to show
    /// that restoring an omitted floor-critical operation immediately breaks a
    /// dual certificate constructed from the restricted menu.
    pub fn check_operation_against_dual(
        &self,
        op: &OperationServiceRow,
    ) -> Result<(), DualWitnessError> {
        if op.coverage.len() != self.obligation_prices.len() {
            return Err(DualWitnessError::DimensionMismatch {
                detail: "operation coverage length != obligation_prices.len()",
            });
        }
        if op.service.len() != self.resource_weights.len() {
            return Err(DualWitnessError::DimensionMismatch {
                detail: "operation service length != resource_weights.len()",
            });
        }
        let mut lhs = ExactRational::ZERO;
        for (&a, &y) in op.coverage.iter().zip(self.obligation_prices.iter()) {
            let term = a
                .checked_mul(y)
                .ok_or(DualWitnessError::ArithmeticOverflow)?;
            lhs = lhs
                .checked_add(term)
                .ok_or(DualWitnessError::ArithmeticOverflow)?;
        }
        let mut rhs = ExactRational::ZERO;
        for (&d, &z) in op.service.iter().zip(self.resource_weights.iter()) {
            let term = d
                .checked_mul(z)
                .ok_or(DualWitnessError::ArithmeticOverflow)?;
            rhs = rhs
                .checked_add(term)
                .ok_or(DualWitnessError::ArithmeticOverflow)?;
        }
        if lhs > rhs {
            return Err(DualWitnessError::DualInequalityViolated {
                op_label: op.label.clone(),
                lhs,
                rhs,
            });
        }
        Ok(())
    }

    /// Machine-check every dual feasibility and exclusion inequality for `claimed_bound`.
    pub fn verify(&self, claimed_bound: ExactRational) -> Result<ExactRational, DualWitnessError> {
        if self.obligation_prices.is_empty() {
            return Err(DualWitnessError::EmptyObligations);
        }
        if self.resource_weights.is_empty() {
            return Err(DualWitnessError::EmptyResources);
        }
        if self.family_operations.is_empty() {
            return Err(DualWitnessError::EmptyOperations);
        }
        if self.obligation_prices.len() != self.obligation_demands.len() {
            return Err(DualWitnessError::DimensionMismatch {
                detail: "obligation_prices.len() != obligation_demands.len()",
            });
        }
        if self.resource_weights.len() != self.resource_capacities.len() {
            return Err(DualWitnessError::DimensionMismatch {
                detail: "resource_weights.len() != resource_capacities.len()",
            });
        }
        if !claimed_bound.is_nonnegative() {
            return Err(DualWitnessError::NegativeValue {
                detail: "claimed_bound must be >= 0",
            });
        }
        if !self.incumbent_upper_bound.is_nonnegative() {
            return Err(DualWitnessError::NegativeValue {
                detail: "incumbent_upper_bound must be >= 0",
            });
        }
        if self.obligation_prices.iter().any(|y| !y.is_nonnegative()) {
            return Err(DualWitnessError::NegativeValue {
                detail: "obligation_prices must all be >= 0",
            });
        }
        if self.obligation_demands.iter().any(|b| !b.is_nonnegative()) {
            return Err(DualWitnessError::NegativeValue {
                detail: "obligation_demands must all be >= 0",
            });
        }
        if self.resource_weights.iter().any(|z| !z.is_nonnegative()) {
            return Err(DualWitnessError::NegativeValue {
                detail: "resource_weights must all be >= 0",
            });
        }
        for (idx, c) in self.resource_capacities.iter().enumerate() {
            if !c.is_positive() {
                return Err(DualWitnessError::NonPositiveCapacity {
                    resource_index: idx,
                });
            }
        }

        // Check C^T z <= 1.
        let mut cap_dot_z = ExactRational::ZERO;
        for (&c, &z) in self
            .resource_capacities
            .iter()
            .zip(self.resource_weights.iter())
        {
            let term = c
                .checked_mul(z)
                .ok_or(DualWitnessError::ArithmeticOverflow)?;
            cap_dot_z = cap_dot_z
                .checked_add(term)
                .ok_or(DualWitnessError::ArithmeticOverflow)?;
        }
        if cap_dot_z > ExactRational::ONE {
            return Err(DualWitnessError::CapacityWeightExceeded {
                capacity_dot_z: cap_dot_z,
            });
        }

        // Check A_i^T y <= D_i^T z for every permitted operation in the family.
        for op in &self.family_operations {
            self.check_operation_against_dual(op)?;
        }

        // Check b^T y >= claimed_bound >= incumbent_upper_bound.
        let dual_obj = self.dual_objective()?;
        if claimed_bound > dual_obj {
            return Err(DualWitnessError::ClaimedBoundExceedsDual {
                claimed: claimed_bound,
                dual_objective: dual_obj,
            });
        }
        if claimed_bound < self.incumbent_upper_bound {
            return Err(DualWitnessError::BoundBelowIncumbent {
                claimed: claimed_bound,
                incumbent: self.incumbent_upper_bound,
            });
        }
        Ok(dual_obj)
    }
}

/// Explicit, machine-checkable witness required for every legal grammar family
/// on a target [`DeviceSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FamilyWitness {
    /// Directly constructed by an active real production compiler provider in [`ProviderCatalog`].
    Reachable(ProductionProviderId),
    /// Reduced to another legal grammar family with a certified overhead bound
    /// (must terminate acyclically in a [`Self::Reachable`] family).
    PreservingTranslation {
        target: CapabilityGrammarFamily,
        overhead_bound: TranslationOverheadBound,
    },
    /// Excluded by an exact, independently checkable LP weak-duality lower bound
    /// `bound >= incumbent_upper_bound` covering every operation in the family.
    DualLowerBoundExcluded {
        bound: ExactRational,
        witness: DualLowerBoundWitness,
    },
    /// Explicitly unresolved frontier cut — structurally prevents false
    /// optimality certification.
    FrontierResidual(FrontierCut),
}

// ============================================================================
// Menu Completeness Certification
// ============================================================================

/// Machine-checked failure on an individual family witness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WitnessValidationError {
    UnknownOrRemovedProvider {
        family: CapabilityGrammarFamily,
        provider_id: ProductionProviderId,
    },
    ProviderDoesNotCoverFamily {
        family: CapabilityGrammarFamily,
        provider_id: ProductionProviderId,
    },
    InvalidTranslationOverhead {
        family: CapabilityGrammarFamily,
        overhead_bound: TranslationOverheadBound,
    },
    TranslationTargetIllegal {
        family: CapabilityGrammarFamily,
        target: CapabilityGrammarFamily,
    },
    TranslationCycle {
        chain: Vec<CapabilityGrammarFamily>,
    },
    TranslationDoesNotTerminateInReachable {
        family: CapabilityGrammarFamily,
        terminal_family: CapabilityGrammarFamily,
    },
    InvalidDualWitness {
        family: CapabilityGrammarFamily,
        error: DualWitnessError,
    },
}

/// Certificate emitted ONLY when every legal grammar family on a [`DeviceSpec`]
/// is accounted for by a verified witness with zero unhandled residuals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompleteMenuCertificate {
    pub legal_families: BTreeSet<CapabilityGrammarFamily>,
    pub reachable_count: usize,
    pub translated_count: usize,
    pub dual_excluded_count: usize,
    pub max_translation_factor: ExactRational,
    pub max_translation_additive: ExactRational,
}

/// Report emitted whenever one or more legal grammar families are missing,
/// unresolved (`FrontierResidual`), or carry an invalid witness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncompleteMenuReport {
    pub legal_families: BTreeSet<CapabilityGrammarFamily>,
    pub certified_families: BTreeSet<CapabilityGrammarFamily>,
    pub missing_families: Vec<CapabilityGrammarFamily>,
    pub residuals: Vec<(CapabilityGrammarFamily, FrontierCut)>,
    pub invalid_witnesses: Vec<WitnessValidationError>,
}

/// Result of [`certify_menu_completeness`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MenuCompletenessCertificate {
    CertifiedComplete(CompleteMenuCertificate),
    Incomplete(IncompleteMenuReport),
}

impl MenuCompletenessCertificate {
    pub const fn is_certified_complete(&self) -> bool {
        matches!(self, Self::CertifiedComplete(_))
    }

    pub const fn complete_certificate(&self) -> Option<&CompleteMenuCertificate> {
        match self {
            Self::CertifiedComplete(cert) => Some(cert),
            Self::Incomplete(_) => None,
        }
    }

    pub const fn incomplete_report(&self) -> Option<&IncompleteMenuReport> {
        match self {
            Self::CertifiedComplete(_) => None,
            Self::Incomplete(report) => Some(report),
        }
    }
}

/// Certify capability-grammar completeness on `device` directly from a real
/// [`ProviderCatalog`] (without additional translation or dual-exclusion
/// witnesses). Any legal family lacking an enabled real production provider
/// becomes an explicit [`FamilyWitness::FrontierResidual`] and refuses
/// certification.
pub fn certify_production_catalog_completeness(
    device: &DeviceSpec,
    catalog: &ProviderCatalog,
) -> MenuCompletenessCertificate {
    let witnesses = build_witness_table_from_catalog(device, catalog);
    certify_completeness(device, catalog, &witnesses)
}

/// Alias for [`certify_menu_completeness`].
pub fn certify_completeness(
    device: &DeviceSpec,
    catalog: &ProviderCatalog,
    witnesses: &BTreeMap<CapabilityGrammarFamily, FamilyWitness>,
) -> MenuCompletenessCertificate {
    certify_menu_completeness(device, catalog, witnesses)
}

/// Machine-check that every capability grammar family legally realizable on
/// `device` is accounted for in `witnesses` against the active real production
/// `catalog`.
///
/// Returns [`MenuCompletenessCertificate::CertifiedComplete`] **ONLY** when:
/// - Every legal family has a witness,
/// - Zero families are [`FamilyWitness::FrontierResidual`],
/// - Every [`FamilyWitness::Reachable`] names an active [`ProductionProviderId`]
///   in `catalog` that actually covers that family,
/// - Every [`FamilyWitness::PreservingTranslation`] has a valid overhead bound
///   and terminates acyclically in a valid [`FamilyWitness::Reachable`] family,
/// - Every [`FamilyWitness::DualLowerBoundExcluded`] passes [`DualLowerBoundWitness::verify`].
pub fn certify_menu_completeness(
    device: &DeviceSpec,
    catalog: &ProviderCatalog,
    witnesses: &BTreeMap<CapabilityGrammarFamily, FamilyWitness>,
) -> MenuCompletenessCertificate {
    let legal_families = enumerate_legal_grammar_families(device);
    let mut certified_families = BTreeSet::new();
    let mut missing_families = Vec::new();
    let mut residuals = Vec::new();
    let mut invalid_witnesses = Vec::new();

    let mut reachable_count = 0usize;
    let mut translated_count = 0usize;
    let mut dual_excluded_count = 0usize;
    let mut max_translation_factor = ExactRational::ONE;
    let mut max_translation_additive = ExactRational::ZERO;

    for &family in &legal_families {
        let Some(witness) = witnesses.get(&family) else {
            missing_families.push(family);
            continue;
        };

        match witness {
            FamilyWitness::Reachable(provider_id) => {
                if !catalog.contains(*provider_id) {
                    invalid_witnesses.push(WitnessValidationError::UnknownOrRemovedProvider {
                        family,
                        provider_id: *provider_id,
                    });
                } else if !catalog.covers(*provider_id, family) {
                    invalid_witnesses.push(WitnessValidationError::ProviderDoesNotCoverFamily {
                        family,
                        provider_id: *provider_id,
                    });
                } else {
                    certified_families.insert(family);
                    reachable_count += 1;
                }
            }

            FamilyWitness::PreservingTranslation {
                target,
                overhead_bound,
            } => {
                if !overhead_bound.is_valid() {
                    invalid_witnesses.push(WitnessValidationError::InvalidTranslationOverhead {
                        family,
                        overhead_bound: *overhead_bound,
                    });
                    continue;
                }
                if !legal_families.contains(target) {
                    invalid_witnesses.push(WitnessValidationError::TranslationTargetIllegal {
                        family,
                        target: *target,
                    });
                    continue;
                }
                match validate_translation_chain(
                    family,
                    *target,
                    &legal_families,
                    catalog,
                    witnesses,
                ) {
                    Ok(()) => {
                        certified_families.insert(family);
                        translated_count += 1;
                        if overhead_bound.multiplicative_factor > max_translation_factor {
                            max_translation_factor = overhead_bound.multiplicative_factor;
                        }
                        if overhead_bound.additive_cost > max_translation_additive {
                            max_translation_additive = overhead_bound.additive_cost;
                        }
                    }
                    Err(err) => invalid_witnesses.push(err),
                }
            }

            FamilyWitness::DualLowerBoundExcluded { bound, witness } => {
                match witness.verify(*bound) {
                    Ok(_) => {
                        certified_families.insert(family);
                        dual_excluded_count += 1;
                    }
                    Err(error) => {
                        invalid_witnesses.push(WitnessValidationError::InvalidDualWitness {
                            family,
                            error,
                        });
                    }
                }
            }

            FamilyWitness::FrontierResidual(cut) => {
                residuals.push((family, cut.clone()));
            }
        }
    }

    if missing_families.is_empty() && residuals.is_empty() && invalid_witnesses.is_empty() {
        MenuCompletenessCertificate::CertifiedComplete(CompleteMenuCertificate {
            legal_families,
            reachable_count,
            translated_count,
            dual_excluded_count,
            max_translation_factor,
            max_translation_additive,
        })
    } else {
        MenuCompletenessCertificate::Incomplete(IncompleteMenuReport {
            legal_families,
            certified_families,
            missing_families,
            residuals,
            invalid_witnesses,
        })
    }
}

fn validate_translation_chain(
    origin: CapabilityGrammarFamily,
    first_target: CapabilityGrammarFamily,
    legal_families: &BTreeSet<CapabilityGrammarFamily>,
    catalog: &ProviderCatalog,
    witnesses: &BTreeMap<CapabilityGrammarFamily, FamilyWitness>,
) -> Result<(), WitnessValidationError> {
    let mut chain = vec![origin];
    let mut current = first_target;

    loop {
        if chain.contains(&current) {
            chain.push(current);
            return Err(WitnessValidationError::TranslationCycle { chain });
        }
        if !legal_families.contains(&current) {
            return Err(WitnessValidationError::TranslationTargetIllegal {
                family: origin,
                target: current,
            });
        }
        chain.push(current);

        match witnesses.get(&current) {
            Some(FamilyWitness::Reachable(provider_id))
                if catalog.contains(*provider_id) && catalog.covers(*provider_id, current) =>
            {
                return Ok(());
            }
            Some(FamilyWitness::PreservingTranslation {
                target,
                overhead_bound,
            }) if overhead_bound.is_valid() => {
                current = *target;
            }
            _ => {
                return Err(
                    WitnessValidationError::TranslationDoesNotTerminateInReachable {
                        family: origin,
                        terminal_family: current,
                    },
                );
            }
        }
    }
}

