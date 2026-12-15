use super::*;

// ============================================================================
// Hopper (`sm_90a`, PTX 8.0+) `wgmma.mma_async` Types & Descriptor Encoding
// ============================================================================

/// Hopper `wgmma` 64-bit SMEM matrix descriptor swizzle mode (bits `[63:62]`).
///
/// **Non-monotonic hardware encoding:** `0 = None`, `1 = 128B`, `2 = 64B`, `3 = 32B`
/// (the reverse of `CUtensorMapSwizzle` where `32B=1, 64B=2, 128B=3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtxWgmmaSwizzle {
    None = 0,
    B128 = 1,
    B64 = 2,
    B32 = 3,
}

impl PtxWgmmaSwizzle {
    /// Construct from TMA/SMEM swizzle width in bytes (`0`, `32`, `64`, or `128`).
    pub const fn from_swizzle_bytes(bytes: u32) -> Result<Self, &'static str> {
        match bytes {
            0 => Ok(Self::None),
            32 => Ok(Self::B32),
            64 => Ok(Self::B64),
            128 => Ok(Self::B128),
            _ => Err("wgmma swizzle width must be 0, 32, 64, or 128 bytes"),
        }
    }

    pub const fn swizzle_bits(self) -> u64 {
        self as u64
    }

    pub const fn swizzle_bytes(self) -> u32 {
        match self {
            Self::None => 0,
            Self::B32 => 32,
            Self::B64 => 64,
            Self::B128 => 128,
        }
    }
}

/// Valid non-zero Hopper `wgmma` hardware swizzle width (`32B`, `64B`, or `128B`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtxWgmmaSwizzleWidth {
    B32 = 32,
    B64 = 64,
    B128 = 128,
}

impl PtxWgmmaSwizzleWidth {
    pub const fn bytes(self) -> u32 {
        self as u32
    }

    pub const fn into_swizzle(self) -> PtxWgmmaSwizzle {
        match self {
            Self::B32 => PtxWgmmaSwizzle::B32,
            Self::B64 => PtxWgmmaSwizzle::B64,
            Self::B128 => PtxWgmmaSwizzle::B128,
        }
    }
}

/// Explicit Hopper `sm_90a` `wgmma` SMEM tile layout contract.
///
/// Hopper `wgmma` No-Swizzle mode (`swizzle = 0`) does NOT support flat row-major
/// tiles with `row_stride_bytes >= 32`: it strictly requires 16-byte-stride `8×16B`
/// core-matrix interleaving with explicit `(lbo_bytes, sbo_bytes)`. Flat row-major
/// tiles of stride 32/64/128 bytes MUST use matching hardware swizzle (`32B`/`64B`/`128B`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtxWgmmaSmemLayout {
    /// Hardware-swizzled row-major SMEM tile (`32B`, `64B`, or `128B` swizzle width).
    RowMajorSwizzled(PtxWgmmaSwizzleWidth),
    /// Unswizzled `8×16B` core-matrix interleaved SMEM tile with explicit
    /// `(lbo_bytes, sbo_bytes)` descriptor strides.
    CoreMatrixInterleaved { lbo_bytes: u32, sbo_bytes: u32 },
}

/// Matrix operand layout majorness for `wgmma` / `tcgen05` SMEM descriptors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtxWgmmaLayout {
    /// K-contiguous (`imm-trans = 0`).
    KMajor = 0,
    /// M/N-contiguous (`imm-trans = 1`; valid for FP16/BF16 `wgmma` and dense `tcgen05`).
    MnMajor = 1,
}

impl PtxWgmmaLayout {
    pub const fn trans_imm(self) -> u8 {
        self as u8
    }
}

/// Compile-time operand sign scale (`1` or `-1`) for floating-point `wgmma.mma_async`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtxWgmmaImmScale {
    Pos1,
    Neg1,
}

impl PtxWgmmaImmScale {
    pub const fn as_i8(self) -> i8 {
        match self {
            Self::Pos1 => 1,
            Self::Neg1 => -1,
        }
    }
}

/// Accumulator `scale-d` operand for `wgmma.mma_async` (`0` = clear, `1` = accumulate,
/// or dynamic `.u32` register).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtxWgmmaScaleD {
    Clear,
    Accumulate,
    Reg(PtxU32),
}

/// Operand A source for Hopper `wgmma.mma_async` (SS = SMEM descriptor, RS = 4× `.b32` reg frag).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtxWgmmaOperandA {
    SmemDesc(PtxU64),
    RegFrag([PtxU32; 4]),
}

/// Encode a Hopper `sm_90a` 64-bit SMEM matrix descriptor per PTX ISA 8.0+.
///
/// Bit layout:
/// - `[13:0]`: `(smem_addr & 0x3FFFF) >> 4` (16-byte aligned, `< 256 KiB`)
/// - `[29:16]`: `(lbo_bytes & 0x3FFFF) >> 4` (16-byte aligned, `< 256 KiB`)
/// - `[45:32]`: `(sbo_bytes & 0x3FFFF) >> 4` (16-byte aligned, `< 256 KiB`)
/// - `[51:49]`: `base_offset` (`0..=7`)
/// - `[63:62]`: `swizzle` (`0=None, 1=128B, 2=64B, 3=32B`)
pub fn encode_wgmma_smem_desc(
    smem_addr: u32,
    lbo_bytes: u32,
    sbo_bytes: u32,
    base_offset: u8,
    swizzle: PtxWgmmaSwizzle,
) -> Result<u64, String> {
    if smem_addr % 16 != 0 || smem_addr >= 0x4_0000 {
        return Err(format!(
            "wgmma smem_addr must be 16-byte aligned and < 256 KiB, got {smem_addr}"
        ));
    }
    if lbo_bytes % 16 != 0 || lbo_bytes >= 0x4_0000 {
        return Err(format!(
            "wgmma lbo_bytes must be 16-byte aligned and < 256 KiB, got {lbo_bytes}"
        ));
    }
    if sbo_bytes % 16 != 0 || sbo_bytes >= 0x4_0000 {
        return Err(format!(
            "wgmma sbo_bytes must be 16-byte aligned and < 256 KiB, got {sbo_bytes}"
        ));
    }
    if base_offset > 7 {
        return Err(format!(
            "wgmma base_offset must be in 0..=7, got {base_offset}"
        ));
    }
    Ok(((smem_addr >> 4) as u64)
        | (((lbo_bytes >> 4) as u64) << 16)
        | (((sbo_bytes >> 4) as u64) << 32)
        | (((base_offset & 0x7) as u64) << 49)
        | ((swizzle.swizzle_bits() & 0x3) << 62))
}

/// Strongly-typed Hopper `sm_90a` warpgroup (128-thread, 4-warp) `wgmma` accumulator.
///
/// Distinct from warp-level [`PtxMmaAcc`] by construction:
/// - `.f32` / `.s32`: `N / 2` registers per thread (`N ∈ {8, 16, ..., 256}`).
/// - `.f16`: `N / 4` packed `.b32` (`.f16x2`) registers per thread.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PtxWgmmaAcc {
    F32 {
        spec: MatrixAtomSpec,
        regs: Vec<PtxF32>,
    },
    F16x2 {
        spec: MatrixAtomSpec,
        regs: Vec<PtxF16x2>,
    },
    S32 {
        spec: MatrixAtomSpec,
        regs: Vec<PtxS32>,
    },
}

impl PtxWgmmaAcc {
    pub fn spec(&self) -> &MatrixAtomSpec {
        match self {
            Self::F32 { spec, .. } | Self::F16x2 { spec, .. } | Self::S32 { spec, .. } => spec,
        }
    }

    pub fn reg_count(&self) -> usize {
        match self {
            Self::F32 { regs, .. } => regs.len(),
            Self::F16x2 { regs, .. } => regs.len(),
            Self::S32 { regs, .. } => regs.len(),
        }
    }

    pub fn f32_regs(&self) -> Option<&[PtxF32]> {
        match self {
            Self::F32 { regs, .. } => Some(regs),
            _ => None,
        }
    }

    pub fn f16x2_regs(&self) -> Option<&[PtxF16x2]> {
        match self {
            Self::F16x2 { regs, .. } => Some(regs),
            _ => None,
        }
    }

    pub fn s32_regs(&self) -> Option<&[PtxS32]> {
        match self {
            Self::S32 { regs, .. } => Some(regs),
            _ => None,
        }
    }

    /// Exact PTX ISA 8.0+ `(row, col)` coordinate in the `64 × N` tile owned by
    /// `(warp_in_wg ∈ 0..4, lane ∈ 0..32, reg_idx)`.
    ///
    /// For `F16x2`, returns `(row, col_lo)` where the low 16 bits hold `(row, col_lo)`
    /// and the high 16 bits hold `(row, col_lo + 1)`.
    pub fn lane_coord(
        &self,
        warp_in_wg: u32,
        lane: u32,
        reg_idx: usize,
    ) -> Result<(u32, u32), String> {
        if warp_in_wg >= 4 {
            return Err(format!(
                "wgmma warp_in_wg must be in 0..4, got {warp_in_wg}"
            ));
        }
        if lane >= 32 {
            return Err(format!("wgmma lane must be in 0..32, got {lane}"));
        }
        if reg_idx >= self.reg_count() {
            return Err(format!(
                "wgmma reg_idx {reg_idx} out of bounds for {} regs",
                self.reg_count()
            ));
        }
        let group_id = lane >> 2;
        let tid_in_group = lane & 3;
        match self {
            Self::F32 { .. } | Self::S32 { .. } => {
                let n_block = (reg_idx / 4) as u32;
                let sub = (reg_idx % 4) as u32;
                let row = warp_in_wg * 16 + group_id + if sub >= 2 { 8 } else { 0 };
                let col = n_block * 8 + tid_in_group * 2 + (sub & 1);
                Ok((row, col))
            }
            Self::F16x2 { .. } => {
                let n_block = (reg_idx / 2) as u32;
                let sub = (reg_idx % 2) as u32;
                let row = warp_in_wg * 16 + group_id + if sub == 1 { 8 } else { 0 };
                let col_lo = n_block * 8 + tid_in_group * 2;
                Ok((row, col_lo))
            }
        }
    }
}

impl<'d> PtxEmitter<'d> {
    // ---- Hopper (`sm_90a`, PTX 8.0+) Warpgroup `wgmma.mma_async` ----

    /// True iff Hopper `sm_90a`-only `wgmma.*` instructions are supported on this target.
    pub fn supports_wgmma(&self) -> bool {
        self.supports_matrix_family(PtxInstReq::WGMMA_SM90A)
    }

    /// Build a Hopper `sm_90a` 64-bit SMEM matrix descriptor from a dynamic shared-memory
    /// byte address (`%r`) and compile-time `(lbo_bytes, sbo_bytes, base_offset, swizzle)`.
    pub fn make_wgmma_smem_desc(
        &self,
        smem_addr: PtxU32,
        lbo_bytes: u32,
        sbo_bytes: u32,
        base_offset: u8,
        swizzle: PtxWgmmaSwizzle,
    ) -> Result<PtxU64, String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::WGMMA_SM90A, "make_wgmma_smem_desc")?;
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, smem_addr.0));
        let hi_bits = encode_wgmma_smem_desc(0, lbo_bytes, sbo_bytes, base_offset, swizzle)?;
        let masked = s.fresh_u32(u);
        let enc = s.fresh_u32(u);
        let lo = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        let dst = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        s.emit(&format!("and.b32 {masked}, {smem_addr}, 262143;"));
        s.emit(&format!("shr.u32 {enc}, {masked}, 4;"));
        s.emit(&format!("cvt.u64.u32 {lo}, {enc};"));
        s.emit(&format!("or.b64 {dst}, {lo}, 0x{hi_bits:016x};"));
        Ok(dst)
    }

    /// Advance a Hopper `wgmma` SMEM matrix descriptor's start address by `delta_bytes`
    /// (must be 16-byte aligned and `< 256 KiB`) without rebuilding high descriptor fields.
    pub fn advance_wgmma_smem_desc(
        &self,
        desc: PtxU64,
        delta_bytes: u32,
    ) -> Result<PtxU64, String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::WGMMA_SM90A, "advance_wgmma_smem_desc")?;
        if delta_bytes % 16 != 0 || delta_bytes >= 0x4_0000 {
            return Err(format!(
                "wgmma descriptor delta_bytes must be 16-byte aligned and < 256 KiB, got {delta_bytes}"
            ));
        }
        let u = s.verifier.use_val(ValueKey::new(RegClass::U64, desc.0));
        let dst = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        s.emit(&format!("add.u64 {dst}, {desc}, {};", delta_bytes >> 4));
        Ok(dst)
    }

    /// Allocate and zero-initialize a strongly-typed Hopper `wgmma` warpgroup accumulator
    /// (`N/2` `.f32`/`.s32` registers or `N/4` `.f16x2` registers per thread).
    pub fn wgmma_zero_acc(&self, spec: &MatrixAtomSpec) -> Result<PtxWgmmaAcc, String> {
        let mut s = self.state.borrow_mut();
        let req = validate_matrix_atom(s.target, spec)?;
        if req != PtxInstReq::WGMMA_SM90A {
            return Err(format!(
                "wgmma_zero_acc requires a 4-warp Hopper wgmma MatrixAtomSpec, got {spec:?}"
            ));
        }
        s.check_isa_req(PtxInstReq::WGMMA_SM90A, "wgmma_zero_acc")?;
        let n = spec.n as usize;
        match spec.acc {
            MatrixElem::F32 => Ok(PtxWgmmaAcc::F32 {
                spec: spec.clone(),
                regs: (0..n / 2).map(|_| s.zero_acc_f32()).collect(),
            }),
            MatrixElem::F16 => Ok(PtxWgmmaAcc::F16x2 {
                spec: spec.clone(),
                regs: (0..n / 4).map(|_| s.zero_acc_f16x2()).collect(),
            }),
            MatrixElem::S32 => Ok(PtxWgmmaAcc::S32 {
                spec: spec.clone(),
                regs: (0..n / 2).map(|_| s.zero_acc_s32()).collect(),
            }),
            other => Err(format!("unsupported wgmma accumulator element {other:?}")),
        }
    }

    /// Emit `wgmma.fence.sync.aligned;` (mandatory before issuing `wgmma.mma_async`
    /// after generic instructions write accumulator or RS operand registers).
    pub fn wgmma_fence(&self) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::WGMMA_SM90A, "wgmma.fence.sync.aligned")?;
        s.emit("wgmma.fence.sync.aligned;");
        Ok(())
    }

    /// Emit `wgmma.commit_group.sync.aligned;` to close pending `wgmma.mma_async` ops
    /// into one committed warpgroup FIFO group.
    pub fn wgmma_commit_group(&self) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::WGMMA_SM90A, "wgmma.commit_group.sync.aligned")?;
        s.emit("wgmma.commit_group.sync.aligned;");
        Ok(())
    }

    /// Emit `wgmma.wait_group.sync.aligned {pending};` (`pending ∈ 0..=63`).
    pub fn wgmma_wait_group(&self, pending: u8) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::WGMMA_SM90A, "wgmma.wait_group.sync.aligned")?;
        if pending > 63 {
            return Err(format!(
                "wgmma.wait_group pending count must be in 0..=63, got {pending}"
            ));
        }
        s.emit(&format!("wgmma.wait_group.sync.aligned {pending};"));
        Ok(())
    }

    /// Emit a Hopper `sm_90a` `wgmma.mma_async.sync.aligned.m64n<N>k<K>` instruction
    /// (SS or RS mode) gated strictly on `MatrixAtomSpec` and `PtxInstReq::WGMMA_SM90A`.
    #[allow(clippy::too_many_arguments)]
    pub fn wgmma_mma_async(
        &self,
        spec: &MatrixAtomSpec,
        a: PtxWgmmaOperandA,
        desc_b: PtxU64,
        acc: PtxWgmmaAcc,
        scale_d: PtxWgmmaScaleD,
        scale_a: PtxWgmmaImmScale,
        scale_b: PtxWgmmaImmScale,
        layout_a: PtxWgmmaLayout,
        layout_b: PtxWgmmaLayout,
    ) -> Result<PtxWgmmaAcc, String> {
        let mut s = self.state.borrow_mut();
        let req = validate_matrix_atom(s.target, spec)?;
        if req != PtxInstReq::WGMMA_SM90A {
            return Err(format!(
                "wgmma_mma_async requires a 4-warp Hopper wgmma MatrixAtomSpec, got {spec:?}"
            ));
        }
        crate::require_accumulator_atom(spec, acc.spec())?;
        s.check_isa_req(PtxInstReq::WGMMA_SM90A, "wgmma.mma_async")?;

        let n = spec.n as usize;
        let (d_list, d_ty) = match (&acc, spec.acc) {
            (PtxWgmmaAcc::F32 { regs, .. }, MatrixElem::F32) if regs.len() == n / 2 => {
                let list = regs
                    .iter()
                    .map(|r| r.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                (format!("{{{list}}}"), "f32")
            }
            (PtxWgmmaAcc::F16x2 { regs, .. }, MatrixElem::F16) if regs.len() == n / 4 => {
                let list = regs
                    .iter()
                    .map(|r| r.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                (format!("{{{list}}}"), "f16")
            }
            (PtxWgmmaAcc::S32 { regs, .. }, MatrixElem::S32) if regs.len() == n / 2 => {
                let list = regs
                    .iter()
                    .map(|r| r.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                (format!("{{{list}}}"), "s32")
            }
            _ => {
                return Err(format!(
                    "wgmma accumulator variant/register count mismatch for m{}n{}k{} ({:?}): got {} regs",
                    spec.m,
                    spec.n,
                    spec.k,
                    spec.acc,
                    acc.reg_count()
                ));
            }
        };

        let (a_op, is_rs) = match a {
            PtxWgmmaOperandA::SmemDesc(desc_a) => (desc_a.to_string(), false),
            PtxWgmmaOperandA::RegFrag([a0, a1, a2, a3]) => {
                (format!("{{{a0}, {a1}, {a2}, {a3}}}"), true)
            }
        };
        let scale_d_str = match scale_d {
            PtxWgmmaScaleD::Clear => "0".to_string(),
            PtxWgmmaScaleD::Accumulate => "1".to_string(),
            PtxWgmmaScaleD::Reg(r) => r.to_string(),
        };

        match (spec.k, spec.a, spec.b) {
            (16, MatrixElem::F16, MatrixElem::F16) | (16, MatrixElem::BF16, MatrixElem::BF16) => {
                let elem_ty = if spec.a == MatrixElem::F16 {
                    "f16"
                } else {
                    "bf16"
                };
                let sa = scale_a.as_i8();
                let sb = scale_b.as_i8();
                let ta = layout_a.trans_imm();
                let tb = layout_b.trans_imm();
                if is_rs {
                    s.emit(&format!(
                        "wgmma.mma_async.sync.aligned.m64n{}k16.{d_ty}.{elem_ty}.{elem_ty} \
                         {d_list}, {a_op}, {desc_b}, {scale_d_str}, {sa}, {sb}, {tb};",
                        spec.n
                    ));
                } else {
                    s.emit(&format!(
                        "wgmma.mma_async.sync.aligned.m64n{}k16.{d_ty}.{elem_ty}.{elem_ty} \
                         {d_list}, {a_op}, {desc_b}, {scale_d_str}, {sa}, {sb}, {ta}, {tb};",
                        spec.n
                    ));
                }
            }
            (
                32,
                a_elem @ (MatrixElem::F8E4M3 | MatrixElem::F8E5M2),
                b_elem @ (MatrixElem::F8E4M3 | MatrixElem::F8E5M2),
            ) => {
                if layout_a != PtxWgmmaLayout::KMajor || layout_b != PtxWgmmaLayout::KMajor {
                    return Err(
                        "FP8 wgmma.mma_async requires K-major layout for both A and B (imm-trans unsupported)"
                            .to_string(),
                    );
                }
                let aty = if a_elem == MatrixElem::F8E5M2 {
                    "e5m2"
                } else {
                    "e4m3"
                };
                let bty = if b_elem == MatrixElem::F8E5M2 {
                    "e5m2"
                } else {
                    "e4m3"
                };
                let sa = scale_a.as_i8();
                let sb = scale_b.as_i8();
                s.emit(&format!(
                    "wgmma.mma_async.sync.aligned.m64n{}k32.{d_ty}.{aty}.{bty} \
                     {d_list}, {a_op}, {desc_b}, {scale_d_str}, {sa}, {sb};",
                    spec.n
                ));
            }
            (
                32,
                a_elem @ (MatrixElem::S8 | MatrixElem::U8),
                b_elem @ (MatrixElem::S8 | MatrixElem::U8),
            ) => {
                if layout_a != PtxWgmmaLayout::KMajor || layout_b != PtxWgmmaLayout::KMajor {
                    return Err(
                        "INT8 wgmma.mma_async requires K-major layout for both A and B".to_string(),
                    );
                }
                if scale_a != PtxWgmmaImmScale::Pos1 || scale_b != PtxWgmmaImmScale::Pos1 {
                    return Err(
                        "INT8 wgmma.mma_async does not support negative operand scale immediates"
                            .to_string(),
                    );
                }
                let aty = if a_elem == MatrixElem::S8 { "s8" } else { "u8" };
                let bty = if b_elem == MatrixElem::S8 { "s8" } else { "u8" };
                let sat = if spec.saturating_accumulation {
                    ".satfinite"
                } else {
                    ""
                };
                s.emit(&format!(
                    "wgmma.mma_async.sync.aligned.m64n{}k32.s32.{aty}.{bty}{sat} \
                     {d_list}, {a_op}, {desc_b}, {scale_d_str};",
                    spec.n
                ));
            }
            _ => {
                return Err(format!("unsupported wgmma.mma_async spec {spec:?}"));
            }
        }
        let exact = s.exact_math;
        s.verifier.matrix_sites.record(spec, exact);
        Ok(acc)
    }
}

impl<'d> PtxEmitter<'d> {
    /// Emit one Hopper `sm_90a` 4-warp warpgroup `wgmma.mma_async` step with
    /// explicit [`PtxWgmmaSmemLayout`] provenance for SMEM tile operands.
    pub fn mma_step_warpgroup_with_layout(
        &self,
        spec: &MatrixAtomSpec,
        a: &MmaOperand<Self>,
        b: &MmaOperand<Self>,
        acc: PtxMmaAcc,
        layout_a_smem: Option<PtxWgmmaSmemLayout>,
        layout_b_smem: PtxWgmmaSmemLayout,
    ) -> Result<PtxMmaAcc, String> {
        let PtxMmaAcc::Wgmma(wgmma_acc) = acc else {
            return Err(format!(
                "mma_step_warpgroup requires PtxMmaAcc::Wgmma accumulator for {spec:?}"
            ));
        };

        let resolve_desc = |role: &str,
                            offset: PtxU32,
                            row_stride_bytes: u32,
                            smem_layout: PtxWgmmaSmemLayout|
         -> Result<PtxU64, String> {
            match smem_layout {
                PtxWgmmaSmemLayout::RowMajorSwizzled(width) => {
                    let swz_w = width.bytes();
                    if row_stride_bytes != swz_w {
                        return Err(format!(
                            "wgmma {role} swizzled SmemTile row_stride_bytes ({row_stride_bytes}) must equal swizzle width ({swz_w}B)"
                        ));
                    }
                    self.make_wgmma_smem_desc(offset, 16u32, 8u32 * swz_w, 0, width.into_swizzle())
                }
                PtxWgmmaSmemLayout::CoreMatrixInterleaved {
                    lbo_bytes,
                    sbo_bytes,
                } => {
                    if row_stride_bytes == 0 || row_stride_bytes % 16 != 0 {
                        return Err(format!(
                            "wgmma {role} CoreMatrixInterleaved requires 16B-aligned row_stride_bytes, got {row_stride_bytes}B"
                        ));
                    }
                    if lbo_bytes < 16 || sbo_bytes < 128 {
                        return Err(format!(
                            "wgmma {role} CoreMatrixInterleaved requires lbo_bytes >= 16 and sbo_bytes >= 128 (8x16B core matrix), got lbo={lbo_bytes}B sbo={sbo_bytes}B"
                        ));
                    }
                    self.make_wgmma_smem_desc(
                        offset,
                        lbo_bytes,
                        sbo_bytes,
                        0,
                        PtxWgmmaSwizzle::None,
                    )
                }
            }
        };

        let (a_op, layout_a) = match a {
            MmaOperand::SmemTile {
                offset,
                row_stride_bytes,
                transpose,
                elem_dtype,
            } => {
                if *elem_dtype != spec.a {
                    return Err(format!(
                        "wgmma A SmemTile elem_dtype mismatch: expected {:?}, got {:?}",
                        spec.a, elem_dtype
                    ));
                }
                let smem_layout = layout_a_smem.ok_or_else(|| {
                    "wgmma A SmemTile requires an explicit PtxWgmmaSmemLayout".to_string()
                })?;
                let layout = if *transpose {
                    PtxWgmmaLayout::MnMajor
                } else {
                    PtxWgmmaLayout::KMajor
                };
                let desc = resolve_desc("A", *offset, *row_stride_bytes, smem_layout)?;
                (PtxWgmmaOperandA::SmemDesc(desc), layout)
            }
            MmaOperand::OpaqueFragment(frag) => {
                if frag.role != MmaFragRole::A || frag.elem_dtype != spec.a || frag.word_count != 4
                {
                    return Err(format!(
                        "wgmma RS A operand requires 4-word MmaFragRole::A with elem {:?}, got role={:?} elem={:?} words={}",
                        spec.a, frag.role, frag.elem_dtype, frag.word_count
                    ));
                }
                (
                    PtxWgmmaOperandA::RegFrag(frag.words),
                    PtxWgmmaLayout::KMajor,
                )
            }
            MmaOperand::DeviceTensorTile { .. } => {
                return Err(
                    "Hopper wgmma does not support DeviceTensorTile for A; stage into SMEM first"
                        .to_string(),
                );
            }
        };

        let (desc_b, layout_b) = match b {
            MmaOperand::SmemTile {
                offset,
                row_stride_bytes,
                transpose,
                elem_dtype,
            } => {
                if *elem_dtype != spec.b {
                    return Err(format!(
                        "wgmma B SmemTile elem_dtype mismatch: expected {:?}, got {:?}",
                        spec.b, elem_dtype
                    ));
                }
                // `MmaOperand::SmemTile { transpose: true }` means SMEM stores B as `[N, K]`
                // (K-contiguous = `KMajor` for `wgmma`).
                let layout = if *transpose {
                    PtxWgmmaLayout::KMajor
                } else {
                    PtxWgmmaLayout::MnMajor
                };
                let desc = resolve_desc("B", *offset, *row_stride_bytes, layout_b_smem)?;
                (desc, layout)
            }
            _ => {
                return Err("Hopper wgmma requires MmaOperand::SmemTile for B".to_string());
            }
        };

        let updated = self.wgmma_mma_async(
            spec,
            a_op,
            desc_b,
            wgmma_acc,
            PtxWgmmaScaleD::Accumulate,
            PtxWgmmaImmScale::Pos1,
            PtxWgmmaImmScale::Pos1,
            layout_a,
            layout_b,
        )?;
        Ok(PtxMmaAcc::Wgmma(updated))
    }

    /// Emit one Hopper `sm_90a` 4-warp warpgroup `wgmma.mma_async` step via the
    /// unified [`SimtBuilder`] operand/accumulator types.
    ///
    /// Rejects unswizzled (`swizzle_bytes == 0`) flat row-major SMEM tiles when
    /// `row_stride_bytes >= 32` because Hopper No-Swizzle requires 16B-stride
    /// `8×16B` core-matrix interleaving; callers with interleaved tiles should
    /// call [`Self::mma_step_warpgroup_with_layout`] with
    /// [`PtxWgmmaSmemLayout::CoreMatrixInterleaved`].
    pub fn mma_step_warpgroup_atom(
        &self,
        spec: &MatrixAtomSpec,
        a: &MmaOperand<Self>,
        b: &MmaOperand<Self>,
        acc: PtxMmaAcc,
        swizzle_a_bytes: u32,
        swizzle_b_bytes: u32,
    ) -> Result<PtxMmaAcc, String> {
        let layout_for_operand = |role: &str,
                                  op: &MmaOperand<Self>,
                                  swz_bytes: u32|
         -> Result<Option<PtxWgmmaSmemLayout>, String> {
            let MmaOperand::SmemTile {
                row_stride_bytes, ..
            } = op
            else {
                return Ok(None);
            };
            match PtxWgmmaSwizzle::from_swizzle_bytes(swz_bytes)
                .map_err(|e| format!("wgmma {role} swizzle: {e}"))?
            {
                PtxWgmmaSwizzle::B32 => Ok(Some(PtxWgmmaSmemLayout::RowMajorSwizzled(
                    PtxWgmmaSwizzleWidth::B32,
                ))),
                PtxWgmmaSwizzle::B64 => Ok(Some(PtxWgmmaSmemLayout::RowMajorSwizzled(
                    PtxWgmmaSwizzleWidth::B64,
                ))),
                PtxWgmmaSwizzle::B128 => Ok(Some(PtxWgmmaSmemLayout::RowMajorSwizzled(
                    PtxWgmmaSwizzleWidth::B128,
                ))),
                PtxWgmmaSwizzle::None => {
                    if *row_stride_bytes >= 32 {
                        return Err(format!(
                            "wgmma {role} rejects unswizzled flat row-major SmemTile with row_stride_bytes={row_stride_bytes}B >= 32B \
                             (Hopper No-Swizzle requires 16B-stride 8x16B CoreMatrixInterleaved layout; use 32B/64B/128B swizzle or mma_step_warpgroup_with_layout)"
                        ));
                    }
                    Ok(Some(PtxWgmmaSmemLayout::CoreMatrixInterleaved {
                        lbo_bytes: 16,
                        sbo_bytes: 128,
                    }))
                }
            }
        };

        let layout_a_smem = layout_for_operand("A", a, swizzle_a_bytes)?;
        let layout_b_smem = layout_for_operand("B", b, swizzle_b_bytes)?
            .ok_or_else(|| "Hopper wgmma requires MmaOperand::SmemTile for B".to_string())?;
        self.mma_step_warpgroup_with_layout(spec, a, b, acc, layout_a_smem, layout_b_smem)
    }
}
