//! Layer 2: Operand & Layout Algebra (`seismic-operand`).
//!
//! Single owner of:
//! 1. [`OperandFormat`] & [`BlockPlaneLayout`] — wraps `seismic-lang::RepresentationId` +
//!    `magnitude-ggml::Encoding` with a single generic plane-driven decoder
//!    ([`OperandFormat::decode_block_from_planes`]) and reference delegation
//!    ([`OperandFormat::decode_block_reference`]).
//! 2. Unified 4-part Operand Model (`operand-optimization.md` §9):
//!    `(OperandFormat, OperandView, GroupFold, DecodePlacement)` + [`ExecutableOperandRecipe`]
//!    derived via [`derive_recipes`].
//! 3. [`AffineAddr`] + [`AlignmentInterval`] (`u64`-checked outer global addressing).
//! 4. [`LinearLayoutF2`] (GF(2) bit-matrix XOR algebra for intra-tile lane, warp,
//!    SMEM bank-conflict swizzle, and hardware MMA fragment mapping).

pub mod address;
pub mod device_spec;
mod measured;
pub use measured::{
    AmortizedBatchWorld, AmortizedWorldObjective, CalibrationFailure, CalibrationRecord,
    ConcaveBoundError, ConcaveKnot, CpuPacketRates, CpuPhysics, CpuScalarOp, DevicePhysics,
    DispatchEstimatorOrigin, ExecutionPhysics, GpuBf16NarrowRate, GpuBf16WidenRate,
    GpuF16StorageRates, GpuNarrowCvtOp, GpuPhysics, GpuScalarOp, GpuScalarRates,
    GpuUniversalScalarOp, LaunchRate, LegalMatrixAtom, LegalMatrixAtomId, LegalPackedDot,
    MatrixAtomIdentity, MatrixService, MatrixServiceRef, MemoryPhysics, OperationalReads,
    PackedService, PhysicalService, PrimedGridRead, ReadCost, ReadObservation, ReadTraversal,
    RepeatMarginal, SameWorldOrder, SampledRate, SmallSizeConcaveBound, UnsupportedService,
    WorkgroupServices,
};
pub mod format;
pub mod layout;
pub mod recipe;
pub mod repack;
pub mod views;

#[cfg(test)]
mod tests;

pub use address::{
    mma16_tile_factor_record_slot, AddrEnv, AddrExpr64, AddrParam, BoundAddress,
    BoundPhysicalView, BoundViewOrigin, PairedTileFactorSpan, PhysicalAddressPlan,
    SymbolicPackedGeometry,
};
pub use device_spec::{
    CpuArchKind, DeviceCapabilities, DeviceLegalityKey, DeviceSpec, DeviceSpecError,
    DialectVersionFloor, ExecutionModeRequirements, HardExecutionLimits, HostNode,
    LaunchLimitViolation, LaunchResourceRequest, MatrixAtomHandle, MemoryBackingKind,
    MemoryLevelRole, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity, RegisterDemand,
    ReportedResidency, ResidencyLimits, SharedPoolSpec,
};
pub use format::{
    BiasField, BiasSign, BlockPlaneLayout, CodeSemantics, CoeffSemantics, NibbleOrder,
    OperandFormat, ScaleLayout,
};
pub use layout::{DimKind, DimSpec, LinearLayoutF2};
pub use recipe::{
    derive_exact_recipe, derive_recipes,
    derive_recipes_for_device_spec, derive_recipes_for_device_spec_for_role,
    e2m1_nibble_to_exact_i8_x2,
    BackendTarget, BindRequirement, DecodePlacement, ExecutableOperandRecipe, ExecutionModeEdge,
    FloatControlCapabilities, FloatControlsIndependence, FloatDenormMode, FloatRoundingMode,
    FloatWidthControlCapabilities, GroupFold, MatrixAddressMapping, MatrixAtomContract,
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixFragmentResult, MatrixLayoutTransparency,
    MatrixOperandDemand, MatrixOperandLoaderConstraint, MatrixOperandRole, MatrixScaleFormat,
    MatrixScaleSupport, NarrowCode, OperandView, PackedDotSemantics, PackedDotSpec, PackedFloat,
    PackedFloatDotSemantics, PackedFloatElem, PackedFloatRounding, PackedIntDotSemantics,
    PackedIntElem, PlaneAccessRecipe, PlaneAlignProof, PlaneDialect, PlaneSynthesisContext,
    StagingMode, StorageCapabilities, SubgroupContract, SubgroupOps, TargetCapabilities,
    VectorWidthCandidate,
};
pub use repack::{
    decode_resident_nvfp4, repack_gguf_nvfp4, repack_gguf_nvfp4_block_to_packet,
    repack_gguf_nvfp4_into, repack_packet_to_gguf_nvfp4_block,
    verify_resident_nvfp4_scales_bit7_clear, ResidentCodeOrder, ResidentPlaneLayout,
    ResidentRowGeometry, ResidentScaleOrder, GGUF_NVFP4_BLOCK_BYTES, GGUF_NVFP4_BLOCK_ELEMS,
};
pub use seismic_lang::ids::RepresentationId;
pub use seismic_lang::types::DType;

/// `u64`-checked affine byte address `base_offset + index * stride` for outer global loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AffineAddr {
    pub base_offset: u64,
    pub stride: u64,
}

impl AffineAddr {
    /// Checked byte offset for element/block `index`; `None` on `u64` overflow.
    pub const fn checked_byte_offset(&self, index: u64) -> Option<u64> {
        let Some(delta) = index.checked_mul(self.stride) else {
            return None;
        };
        self.base_offset.checked_add(delta)
    }

    /// Derive a checked [`AlignmentInterval`] covering `count` accesses of `elem_bytes` each.
    pub const fn to_interval(
        &self,
        base_align: u64,
        count: u64,
        elem_bytes: u64,
        alloc_bytes: Option<u64>,
    ) -> Option<AlignmentInterval> {
        if count == 0 || elem_bytes == 0 {
            return Some(AlignmentInterval {
                base_align,
                stride_gcd: self.stride,
                min_byte: self.base_offset,
                max_byte_exclusive: Some(self.base_offset),
                alloc_bytes,
            });
        }
        let Some(last_start) = self.checked_byte_offset(count - 1) else {
            return None;
        };
        let Some(max_byte_exclusive) = last_start.checked_add(elem_bytes) else {
            return None;
        };
        Some(AlignmentInterval {
            base_align,
            stride_gcd: self.stride,
            min_byte: self.base_offset,
            max_byte_exclusive: Some(max_byte_exclusive),
            alloc_bytes,
        })
    }
}

/// `u64`-checked alignment & bounds interval for safe outer global loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlignmentInterval {
    pub base_align: u64,
    pub stride_gcd: u64,
    pub min_byte: u64,
    pub max_byte_exclusive: Option<u64>,
    pub alloc_bytes: Option<u64>,
}

impl AlignmentInterval {
    /// Largest proven-safe vector load width in bytes (`Some(16|8|4|2|1)`), or
    /// `None` when the allocation is empty, out of bounds, or unproven.
    /// Uses checked arithmetic so `max_b = alloc = u64::MAX` can never overflow.
    pub fn max_safe_load_bytes(&self) -> Option<u32> {
        let alloc = self.alloc_bytes?;
        let max_b = self.max_byte_exclusive?;
        if alloc == 0 || max_b <= self.min_byte || max_b > alloc || self.min_byte >= alloc {
            return None;
        }
        let addr_align = gcd_u64(gcd_u64(self.base_align, self.stride_gcd), self.min_byte);
        let available_from_min = alloc - self.min_byte;
        for width in [16u64, 8, 4, 2, 1] {
            if addr_align % width != 0 || available_from_min < width {
                continue;
            }
            let rem = max_b % width;
            let rounded_end = if rem == 0 {
                Some(max_b)
            } else {
                max_b.checked_add(width - rem)
            };
            if rounded_end.is_some_and(|end| end <= alloc) {
                return Some(width as u32);
            }
        }
        None
    }
}

pub(crate) const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    if a == 0 { 1 } else { a }
}

/// Identifies which physical byte plane within a block or split-plane tensor is addressed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlaneId {
    /// Primary / low-bit quantized code plane (`qs`, `ql`, `words`).
    CodeLow,
    /// Secondary / high-bit quantized code plane (`qh`, `hmask`).
    CodeHigh,
    /// Block or sub-block scale plane (`d`, UE4M3, E8M0, packed 6-bit scales).
    Scale,
    /// Optional super-min / bias plane (`dmin`, f16 bias).
    Bias,
}

/// Kind of outer integer axis in [`AffineOuterMap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OuterAxisKind {
    BatchM,
    RowOrTileN,
    SuperblockK,
    ExpertSlot,
}

/// One outer integer axis in [`AffineOuterMap`] (e.g. `RowOrTileN`, `SuperblockK`, `ExpertSlot`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OuterAxis {
    pub kind: OuterAxisKind,
    /// Exact element span per unit step along this outer axis (always a power of two
    /// for block-quantized K, or arbitrary for dynamic M/N/Expert).
    pub elem_span: u64,
    /// Byte stride per unit step along this outer axis (arbitrary non-pow2 `u64`,
    /// e.g. `18`, `36`, `110`, `144`, `210`).
    pub byte_stride: u64,
}

/// Multi-dimensional `u64`-checked affine outer byte map generalizing [`AffineAddr`].
///
/// Models arbitrary non-power-of-two GGUF superblock strides (`36 B` NVFP4, `144 B` Q4_K,
/// `210 B` Q6_K, `110 B` Q3_K, `18 B` Q4_0) while composing cleanly with a power-of-two
/// inner [`LinearLayoutF2`] byte span (`1 << inner_byte_bits`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AffineOuterMap {
    pub plane: PlaneId,
    /// Constant byte offset of this plane inside the base allocation / superblock
    /// (e.g. `+4` for `gguf_nvfp4` codes, `+16` for `gguf_q4_k` `qs`, `+128` for `gguf_q6_k` `qh`).
    pub plane_base_offset: u64,
    /// Guaranteed alignment of the tensor base pointer in bytes (e.g. 16, 256, 16384).
    pub base_align: u64,
    /// Power-of-two inner byte span addressed by `LinearLayoutF2` (`1 << inner_byte_bits`).
    pub inner_byte_bits: u8,
    /// Outer axes ordered slowest-to-fastest.
    pub axes: Vec<OuterAxis>,
    /// Optional total allocation byte size for bounds proofs.
    pub alloc_bytes: Option<u64>,
}

impl AffineOuterMap {
    /// Checked outer base byte offset for coordinate tuple `coords` (`coords.len() == self.axes.len()`).
    pub fn checked_outer_byte(&self, coords: &[u64]) -> Option<u64> {
        if coords.len() != self.axes.len() {
            return None;
        }
        let mut acc = self.plane_base_offset;
        for (axis, &q) in self.axes.iter().zip(coords.iter()) {
            acc = acc.checked_add(q.checked_mul(axis.byte_stride)?)?;
        }
        Some(acc)
    }

    /// GCD of base pointer alignment, plane offset, and all outer strides.
    pub fn alignment_gcd(&self) -> u64 {
        let mut g = gcd_u64(self.base_align, self.plane_base_offset);
        for axis in &self.axes {
            g = gcd_u64(g, axis.byte_stride);
        }
        g
    }

    /// Carry-Free Collapse check: true iff `outer_byte + inner_byte == outer_byte | inner_byte`
    /// (zero carry into bits `>= inner_byte_bits`), i.e. `2^inner_byte_bits | alignment_gcd()`.
    pub fn is_carry_free_with_inner(&self) -> bool {
        if self.inner_byte_bits >= 64 {
            return false;
        }
        let inner_span = 1u64 << self.inner_byte_bits;
        self.alignment_gcd() % inner_span == 0
    }

    /// Derive the exact [`AlignmentInterval`] for a bounded outer domain `extents`,
    /// reusing [`AlignmentInterval::max_safe_load_bytes`] as single alignment authority.
    pub fn to_alignment_interval(&self, extents: &[u64]) -> Option<AlignmentInterval> {
        if extents.len() != self.axes.len() || self.inner_byte_bits >= 64 {
            return None;
        }
        let inner_bytes = 1u64 << self.inner_byte_bits;
        if extents.iter().any(|&e| e == 0) {
            return Some(AlignmentInterval {
                base_align: self.base_align,
                stride_gcd: self.alignment_gcd(),
                min_byte: self.plane_base_offset,
                max_byte_exclusive: Some(self.plane_base_offset),
                alloc_bytes: self.alloc_bytes,
            });
        }
        let mut last_outer = self.plane_base_offset;
        for (axis, &ext) in self.axes.iter().zip(extents.iter()) {
            last_outer = last_outer.checked_add((ext - 1).checked_mul(axis.byte_stride)?)?;
        }
        let max_byte_exclusive = last_outer.checked_add(inner_bytes)?;
        Some(AlignmentInterval {
            base_align: self.base_align,
            stride_gcd: self.alignment_gcd(),
            min_byte: self.plane_base_offset,
            max_byte_exclusive: Some(max_byte_exclusive),
            alloc_bytes: self.alloc_bytes,
        })
    }

    /// Largest proven-safe vectorized load width in bytes (`16 | 8 | 4 | 2 | 1`) for the
    /// given outer `extents`, bounded by the inner plane span (`1 << inner_byte_bits`).
    /// Delegates to [`AlignmentInterval::max_safe_load_bytes`] (single alignment authority).
    pub fn max_safe_load_bytes(&self, extents: &[u64]) -> Option<u32> {
        let interval_max = self.to_alignment_interval(extents)?.max_safe_load_bytes()?;
        let inner_span = 1u64 << self.inner_byte_bits;
        let capped = (interval_max as u64).min(inner_span);
        Some(capped as u32)
    }
}

/// Tail-bounds guard policy for a runtime dimension when not statically divisible by tile size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TailGuard {
    /// Checked once per outer block/tile (e.g. `tile_n_base + inner_n < N`).
    PerLaneMask,
    /// Masked load returning zeroed out-of-bounds elements (for reduction / MMA K-tail).
    ZeroFillOob,
}

/// Symbolic dynamic bounds predicate guarding `M`, `N`, `K` and zero-extent launches.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ValidityPredicate {
    /// Zero-extent guard: if any listed runtime dim is 0, CTA exits immediately.
    pub guard_zero_m: bool,
    pub guard_zero_n: bool,
    /// Per-axis tail guard: `None` means statically proven divisible (predicate elided at codegen).
    pub m_tail_guard: Option<TailGuard>,
    pub n_tail_guard: Option<TailGuard>,
    pub k_tail_guard: Option<TailGuard>,
}

impl ValidityPredicate {
    /// Derive a minimal predicate from tile sizes and optional statically known `(M, N, K)`.
    /// Elides tail guards whenever a runtime dimension is statically proven divisible by its tile.
    pub fn for_dims(
        m_tile: u64,
        n_tile: u64,
        k_tile: u64,
        static_m: Option<u64>,
        static_n: Option<u64>,
        static_k: Option<u64>,
    ) -> Self {
        let guard_zero_m = static_m.map_or(true, |m| m == 0);
        let guard_zero_n = static_n.map_or(true, |n| n == 0);
        let m_tail_guard = match static_m {
            Some(m) if m_tile > 0 && m % m_tile == 0 => None,
            _ => Some(TailGuard::PerLaneMask),
        };
        let n_tail_guard = match static_n {
            Some(n) if n_tile > 0 && n % n_tile == 0 => None,
            _ => Some(TailGuard::PerLaneMask),
        };
        let k_tail_guard = match static_k {
            Some(k) if k_tile > 0 && k % k_tile == 0 => None,
            _ => Some(TailGuard::ZeroFillOob),
        };
        Self {
            guard_zero_m,
            guard_zero_n,
            m_tail_guard,
            n_tail_guard,
            k_tail_guard,
        }
    }
}

/// Complete physical operand mapping composing outer Z-strides, inner F2 bit-layout, and bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhysicalOperandMapping {
    pub outer: AffineOuterMap,
    pub inner: LinearLayoutF2,
    pub validity: ValidityPredicate,
}

impl PhysicalOperandMapping {
    /// True iff outer byte address and inner F2 byte offset compose without integer carry.
    pub fn is_carry_free(&self) -> bool {
        self.outer.is_carry_free_with_inner()
    }

    /// Largest proven-safe vectorized load width in bytes for the given outer extents.
    pub fn max_safe_load_bytes(&self, extents: &[u64]) -> Option<u32> {
        self.outer.max_safe_load_bytes(extents)
    }
}
