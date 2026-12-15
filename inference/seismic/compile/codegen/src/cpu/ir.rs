//! Structured CPU SIMD IR (`CpuOp`), builder state, and [`SimtBuilder`] implementation.

use std::collections::HashMap;

use seismic_operand::recipe::{
    ExecutionModeEdge, ExecutionModeKind, MatrixAtomSpec, MatrixElem, MatrixScaleSupport,
    PackedDotSignMode,
};

use crate::verify::{EmissionVerifier, RegClass, Uniformity, ValueKey};
use crate::{
    AtomicRmw, ExecScope, KernelMeta, MemDomain, MemOrder, MemScope, MmaFragRole, MmaOperand,
    MmaScaleOperand, SimtBuilder, SimtCmp, Window16B,
};

use super::target::{CpuTarget, Int8ValueBounds, PackedDotLowering};
use super::{
    CpuBF16x2, CpuF16x2, CpuF32, CpuIsa, CpuMmaAcc, CpuMmaFrag, CpuPred, CpuS32, CpuSimdEmitter,
    CpuU16, CpuU32, CpuU64,
};

/// Typed 2D matrix operand lowered into `CpuOp::MmaStep`.
#[derive(Clone, Debug)]
pub(super) enum CpuMmaOperand {
    /// Shared-memory (CPU L1 packed panel) 2D tile with explicit `row_stride_bytes`.
    SmemTile {
        offset: CpuU32,
        row_stride_bytes: u32,
        transpose: bool,
        elem_dtype: MatrixElem,
    },
    /// Direct global / device memory 2D tile with explicit runtime bounds and stride.
    DeviceTensorTile {
        base: CpuU64,
        byte_offset: CpuU64,
        rows: CpuU32,
        cols: CpuU32,
        row_stride_elems: CpuU32,
        transpose: bool,
        elem_dtype: MatrixElem,
        streaming: bool,
    },
    /// Lane-wise SIMD register fragment (`MmaOperand::OpaqueFragment`).
    OpaqueFragment {
        words: Vec<CpuU32>,
        elem_dtype: MatrixElem,
    },
}


#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum ParamKind {
    Buf(usize),
    U32(usize),
    U64(usize),
    F32(usize),
}

#[derive(Clone, Copy, Debug)]
pub(super) enum ActivationInput {
    /// Legacy subblock arithmetic, ties to even. 0 F32, 1 F16, 2 BF16.
    Symmetric(u8),
    /// A 32-value F32 packet on the CPU Q8 grid, ties away from zero.
    CpuQ8 { valid: u32 },
}

#[derive(Clone, Debug)]
pub(super) enum CpuOp {
    // ABI & constants
    LoadBufBase { dst: CpuU64, ordinal: usize },
    LoadParamU32 { dst: CpuU32, word_idx: usize },
    LoadParamU64 { dst: CpuU64, word_idx: usize },
    LoadParamF32 { dst: CpuF32, word_idx: usize },
    ConstU32 { dst: CpuU32, val: u32 },
    ConstS32 { dst: CpuS32, val: i32 },
    ConstU64 { dst: CpuU64, val: u64 },
    ConstF32 { dst: CpuF32, val: f32 },
    ConstPred { dst: CpuPred, val: bool },

    // Mutable cells
    MovF32 { dst: CpuF32, src: CpuF32 },
    MovF16x2 { dst: CpuF16x2, src: CpuF16x2 },
    MovU32 { dst: CpuU32, src: CpuU32 },
    MovU64 { dst: CpuU64, src: CpuU64 },

    // Vector integer & bitwise ALU
    AddU32 { dst: CpuU32, a: CpuU32, b: CpuU32 },
    SubU32 { dst: CpuU32, a: CpuU32, b: CpuU32 },
    MulU32 { dst: CpuU32, a: CpuU32, b: CpuU32 },
    ShlU32 { dst: CpuU32, a: CpuU32, shift: CpuU32 },
    ShrU32 { dst: CpuU32, a: CpuU32, shift: CpuU32 },
    ShrI32 { dst: CpuU32, a: CpuU32, shift: CpuU32 },
    AndU32 { dst: CpuU32, a: CpuU32, b: CpuU32 },
    OrU32 { dst: CpuU32, a: CpuU32, b: CpuU32 },
    XorU32 { dst: CpuU32, a: CpuU32, b: CpuU32 },
    NotU32 { dst: CpuU32, a: CpuU32 },
    DivU32 { dst: CpuU32, a: CpuU32, b: CpuU32 },
    RemU32 { dst: CpuU32, a: CpuU32, b: CpuU32 },
    RemU64U32 { dst: CpuU32, lhs: CpuU64, rhs: u32 },
    SubU64 { dst: CpuU64, a: CpuU64, b: CpuU64 },
    MulU64 { dst: CpuU64, a: CpuU64, b: CpuU64 },
    ShrU64 { dst: CpuU64, a: CpuU64, shift: CpuU32 },
    DivU64 { dst: CpuU64, a: CpuU64, b: CpuU64 },
    RemU64 { dst: CpuU64, a: CpuU64, b: CpuU64 },
    MulWideU32 { dst: CpuU64, a: CpuU32, b: CpuU32 },
    Lop3U32 { dst: CpuU32, a: CpuU32, b: CpuU32, c: CpuU32, imm_lut: u8 },
    PrmtU32 { dst: CpuU32, a: CpuU32, b: CpuU32, selector: u32 },

    // Vector FP32 ALU
    AddF32 { dst: CpuF32, a: CpuF32, b: CpuF32 },
    MulF32 { dst: CpuF32, a: CpuF32, b: CpuF32 },
    FmaF32 { dst: CpuF32, a: CpuF32, b: CpuF32, c: CpuF32 },
    MinU32 { dst: CpuU32, a: CpuU32, b: CpuU32 },
    MaxU32 { dst: CpuU32, a: CpuU32, b: CpuU32 },
    MinI32 { dst: CpuU32, a: CpuU32, b: CpuU32 },
    MaxI32 { dst: CpuU32, a: CpuU32, b: CpuU32 },
    MaxF32 { dst: CpuF32, a: CpuF32, b: CpuF32 },
    Exp2F32 { dst: CpuF32, a: CpuF32 },
    ExpF32 { dst: CpuF32, a: CpuF32 },
    LogF32 { dst: CpuF32, a: CpuF32 },
    CosF32 { dst: CpuF32, a: CpuF32 },
    SinF32 { dst: CpuF32, a: CpuF32 },
    RsqrtF32 { dst: CpuF32, a: CpuF32 },
    SqrtF32 { dst: CpuF32, a: CpuF32 },
    DivF32 { dst: CpuF32, a: CpuF32, b: CpuF32 },

    // Conversions & packed half-precision
    CvtU32ToU64 { dst: CpuU64, src: CpuU32 },
    CvtU64ToU32 { dst: CpuU32, src: CpuU64 },
    CvtF16ToF32 { dst: CpuF32, src: CpuU16 },
    CvtF32ToF16 { dst: CpuU16, src: CpuF32 },
    CvtBF16ToF32 { dst: CpuF32, src: CpuU16 },
    CvtF32ToBF16 { dst: CpuU16, src: CpuF32 },
    CvtS32ToF32 { dst: CpuF32, src: CpuS32 },
    CvtF32ToS32Rz { dst: CpuS32, src: CpuF32 },
    BitcastU32ToF32 { dst: CpuF32, src: CpuU32 },
    BitcastF32ToU32 { dst: CpuU32, src: CpuF32 },
    BitcastS32ToU32 { dst: CpuU32, src: CpuS32 },
    BitcastU32ToF16x2 { dst: CpuF16x2, src: CpuU32 },
    BitcastU32ToBF16x2 { dst: CpuBF16x2, src: CpuU32 },
    FmaF16x2 { dst: CpuF16x2, a: CpuF16x2, b: CpuF16x2, c: CpuF16x2 },
    FmaBF16x2 { dst: CpuBF16x2, a: CpuBF16x2, b: CpuBF16x2, c: CpuBF16x2 },
    F16x2SumToF32 { dst: CpuF32, src: CpuF16x2 },

    // Predicates & structured control flow
    CmpU32 { dst: CpuPred, op: SimtCmp, a: CpuU32, b: CpuU32 },
    CmpU64 { dst: CpuPred, op: SimtCmp, a: CpuU64, b: CpuU64 },
    AndPred { dst: CpuPred, a: CpuPred, b: CpuPred },
    SelpU32 { dst: CpuU32, t: CpuU32, f: CpuU32, pred: CpuPred },
    SelpF32 { dst: CpuF32, t: CpuF32, f: CpuF32, pred: CpuPred },
    ExitUnless { valid: CpuPred },
    IfElse {
        pred: CpuPred,
        then_ops: Vec<CpuOp>,
        else_ops: Vec<CpuOp>,
    },
    ForU32 {
        iter_reg: CpuU32,
        init: CpuU32,
        limit: CpuU32,
        step: CpuU32,
        unroll: Option<u32>,
        body_ops: Vec<CpuOp>,
    },
    While {
        cond_ops: Vec<CpuOp>,
        cond_pred: CpuPred,
        body_ops: Vec<CpuOp>,
    },

    // Global & scratchpad (shared) memory
    AddBaseU64 { dst: CpuU64, base: CpuU64, delta: CpuU64 },
    LdGlobalV4U32 {
        dst: [CpuU32; 4],
        base: CpuU64,
        byte_offset: CpuU32,
        streaming: bool,
    },
    LdGlobalU8 { dst: CpuU32, base: CpuU64, byte_offset: CpuU32 },
    StGlobalU8 { base: CpuU64, byte_offset: CpuU32, val: CpuU32 },
    LdGlobalU16 { dst: CpuU16, base: CpuU64, byte_offset: CpuU32 },
    LdGlobalU16Zext { dst: CpuU32, base: CpuU64, byte_offset: CpuU32 },
    StGlobalU16 { base: CpuU64, byte_offset: CpuU32, val: CpuU16 },
    LdGlobalU32 { dst: CpuU32, base: CpuU64, byte_offset: CpuU32, streaming: bool },
    StGlobalU32 { base: CpuU64, byte_offset: CpuU32, val: CpuU32 },
    LdGlobalF32 { dst: CpuF32, base: CpuU64, byte_offset: CpuU32 },
    StGlobalF32 { base: CpuU64, byte_offset: CpuU32, val: CpuF32 },

    SharedAlloc { dst: CpuU32, name: String, offset_bytes: u32 },
    LdSharedU16 { dst: CpuU16, smem_offset: CpuU32 },
    StSharedU16 { smem_offset: CpuU32, val: CpuU16 },
    LdSharedU32 { dst: CpuU32, smem_offset: CpuU32 },
    StSharedU32 { smem_offset: CpuU32, val: CpuU32 },
    LdSharedF32 { dst: CpuF32, smem_offset: CpuU32 },
    StSharedF32 { smem_offset: CpuU32, val: CpuF32 },

    // Atomics, barriers & SIMD lane geometry
    LoadAcquireU32 { dst: CpuU32, scope: MemScope, base: CpuU64, byte_offset: CpuU32 },
    LdConstTableU32 {
        dst: CpuU32,
        name: String,
        values: std::sync::Arc<[u32]>,
        idx: CpuU32,
    },
    LoadAcquireU64 { dst: CpuU64, scope: MemScope, base: CpuU64, byte_offset: CpuU32 },
    StoreReleaseU64 { scope: MemScope, base: CpuU64, byte_offset: CpuU32, val: CpuU64 },
    AtomicRmwU32 {
        dst: CpuU32,
        op: AtomicRmw,
        scope: MemScope,
        base: CpuU64,
        byte_offset: CpuU32,
        val: CpuU32,
        cmp: Option<CpuU32>,
    },
    Barrier { scope: MemScope, domain: MemDomain },
    SubgroupBarrier { scope: MemScope, domain: MemDomain },
    TidX { dst: CpuU32 },
    CtaIdX { dst: CpuU32 },
    CtaIdY { dst: CpuU32 },
    CtaIdZ { dst: CpuU32 },
    ShflBflyF32 { dst: CpuF32, val: CpuF32, offset: u32 },
    ShflIdxF32 { dst: CpuF32, val: CpuF32, src_lane: CpuU32 },

    // Hardware dot & opaque 2D matrix tiles
    /// Overflow-checked packed 4×8-bit dot lowered via [`PackedDotLowering`].
    PackedDot {
        dst: CpuS32,
        a: CpuU32,
        b: CpuU32,
        acc: CpuS32,
        lowering: PackedDotLowering,
    },
    /// Structured stateful execution-mode region (`ldtilecfg`/`tilerelease` or `smstart`/`smstop`).
    ExecutionModeScope {
        edge: ExecutionModeEdge,
        uses_za: bool,
        body_ops: Vec<CpuOp>,
    },
    AddS32 { dst: CpuS32, a: CpuS32, b: CpuS32 },
    /// Uniform SIMD symmetric-`i8` quantization of a contiguous `group_elems` activation sub-block
    QuantizeSubblockI8 {
        x_base: CpuU64,
        x_byte_off: CpuU32,
        input: ActivationInput,
        group_elems: u32,
        dst_q4: Vec<CpuU32>,
        dst_scale: CpuF32,
        dst_x_sum: Option<CpuF32>,
    },
    /// Software prefetch hint for global memory at `base + byte_off`.
    PrefetchGlobal {
        base: CpuU64,
        byte_off: CpuU32,
    },
    MmaZero { spec: MatrixAtomSpec, acc: CpuMmaAcc },
    MmaStep {
        spec: MatrixAtomSpec,
        a: CpuMmaOperand,
        b: CpuMmaOperand,
        acc: CpuMmaAcc,
    },
    MmaMapElementsF32 {
        spec: MatrixAtomSpec,
        acc: CpuMmaAcc,
        row_var: CpuU32,
        col_var: CpuU32,
        val_var: CpuF32,
        out_var: CpuF32,
        body_ops: Vec<CpuOp>,
    },
    MmaStoreShared {
        spec: MatrixAtomSpec,
        acc: CpuMmaAcc,
        smem_offset: CpuU32,
        row_stride_bytes: CpuU32,
    },
    MmaStoreGlobalMasked {
        spec: MatrixAtomSpec,
        acc: CpuMmaAcc,
        dst_base: CpuU64,
        dst_byte_offset: CpuU32,
        row_stride_bytes: CpuU64,
        valid_m: CpuU32,
        valid_n: CpuU32,
    },
}

pub(super) struct CpuState {
    pub(super) target: CpuTarget,
    pub(super) isa: CpuIsa,
    pub(super) kernel_name: String,
    pub(super) meta: Option<KernelMeta>,
    pub(super) exact_math: bool,
    pub(super) params: Vec<ParamKind>,
    pub(super) shared_decls: Vec<(String, u32, u32, u32)>, // (name, align, bytes, offset)
    pub(super) next_shared_offset: u32,
    pub(super) u16_cnt: u32,
    pub(super) u32_cnt: u32,
    pub(super) s32_cnt: u32,
    pub(super) u64_cnt: u32,
    pub(super) f32_cnt: u32,
    pub(super) f16x2_cnt: u32,
    pub(super) bf16x2_cnt: u32,
    pub(super) pred_cnt: u32,
    pub(super) mma_tiles: Vec<CpuMmaAcc>,
    pub(super) uses_sme_za: bool,
    pub(super) loop_depth: u32,
    pub(super) active_mode_edge: Option<ExecutionModeEdge>,
    pub(super) active_mode_uses_za: bool,
    pub(super) kernel_mode_edge: Option<ExecutionModeEdge>,
    pub(super) has_explicit_mode_scope: bool,
    pub(super) const_u32s: HashMap<u32, u32>,
    pub(super) tid_x_regs: std::collections::HashSet<u32>,
    pub(super) const_u32_tables: std::collections::BTreeMap<String, std::sync::Arc<[u32]>>,
    pub(super) block_stack: Vec<Vec<CpuOp>>,
    pub(super) prolog_len: usize,
    pub(super) verifier: EmissionVerifier,
}

impl CpuState {
    pub(super) fn new(target: CpuTarget, kernel_name: String) -> Self {
        let isa = target.isa;
        Self {
            target,
            isa,
            kernel_name,
            meta: None,
            exact_math: false,
            params: Vec::new(),
            shared_decls: Vec::new(),
            next_shared_offset: 0,
            u16_cnt: 0,
            u32_cnt: 0,
            s32_cnt: 0,
            u64_cnt: 0,
            f32_cnt: 0,
            f16x2_cnt: 0,
            bf16x2_cnt: 0,
            pred_cnt: 0,
            mma_tiles: Vec::new(),
            uses_sme_za: false,
            loop_depth: 0,
            active_mode_edge: None,
            active_mode_uses_za: false,
            kernel_mode_edge: None,
            has_explicit_mode_scope: false,
            const_u32s: HashMap::new(),
            tid_x_regs: std::collections::HashSet::new(),
            const_u32_tables: std::collections::BTreeMap::new(),
            block_stack: vec![Vec::new()],
            prolog_len: 0,
            verifier: EmissionVerifier::new_strict(),
        }
    }

    fn record_mma_mode_edge(&mut self, spec: &MatrixAtomSpec) -> Result<(), String> {
        let Some(edge) = self.target.mode_edge_for_mma(spec)? else {
            return Ok(());
        };
        if let Some(active) = self.active_mode_edge {
            if active.kind != edge.kind {
                return Err(format!(
                    "MMA {spec:?} requires ExecutionModeKind::{:?}, but active mode scope is {:?}",
                    edge.kind, active.kind
                ));
            }
            if edge.kind == ExecutionModeKind::StreamingMatrix {
                self.active_mode_uses_za = true;
            }
            return Ok(());
        }
        if let Some(existing) = self.kernel_mode_edge {
            if existing.kind != edge.kind {
                return Err(format!(
                    "MMA {spec:?} requires ExecutionModeKind::{:?}, conflicting with kernel mode {:?}",
                    edge.kind, existing.kind
                ));
            }
        } else {
            self.kernel_mode_edge = Some(edge);
        }
        if edge.kind == ExecutionModeKind::StreamingMatrix {
            self.uses_sme_za = true;
        }
        Ok(())
    }

    fn push_entry_hoisted(&mut self, op: CpuOp) {
        self.block_stack[0].insert(self.prolog_len, op);
        self.prolog_len += 1;
    }

    fn record_param(&mut self, kind: ParamKind) {
        if !self.params.contains(&kind) {
            self.params.push(kind);
        }
    }

    pub(super) fn push_op_raw(&mut self, op: CpuOp) {
        self.block_stack
            .last_mut()
            .expect("CPU emitter block stack must be non-empty")
            .push(op);
    }

    pub(super) fn push_op(&mut self, op: CpuOp) {
        self.track_op(&op);
        self.push_op_raw(op);
    }

    /// Single-owner structural verifier tracking for every `CpuOp` emitted into
    /// the active block. Exhaustive match guarantees by construction that no
    /// new `CpuOp` can silently omit operand use-checks or result definitions.
    fn track_op(&mut self, op: &CpuOp) {
        let use_u16 = |v: &mut EmissionVerifier, r: CpuU16| {
            v.use_val(ValueKey::new(RegClass::U16, r.0))
        };
        let use_u32 = |v: &mut EmissionVerifier, r: CpuU32| {
            v.use_val(ValueKey::new(RegClass::U32, r.0))
        };
        let use_s32 = |v: &mut EmissionVerifier, r: CpuS32| {
            v.use_val(ValueKey::new(RegClass::S32, r.0))
        };
        let use_u64 = |v: &mut EmissionVerifier, r: CpuU64| {
            v.use_val(ValueKey::new(RegClass::U64, r.0))
        };
        let use_f32 = |v: &mut EmissionVerifier, r: CpuF32| {
            v.use_val(ValueKey::new(RegClass::F32, r.0))
        };
        let use_f16x2 = |v: &mut EmissionVerifier, r: CpuF16x2| {
            v.use_val(ValueKey::new(RegClass::F16x2, r.0))
        };
        let use_bf16x2 = |v: &mut EmissionVerifier, r: CpuBF16x2| {
            v.use_val(ValueKey::new(RegClass::BF16x2, r.0))
        };
        let use_pred = |v: &mut EmissionVerifier, r: CpuPred| {
            v.use_val(ValueKey::new(RegClass::Pred, r.0))
        };

        let v = &mut self.verifier;
        match op {
            // Entry-hoisted ops & mutable cells & control flow & barriers/shuffles
            // are verified at their structured emission sites.
            CpuOp::LoadBufBase { .. }
            | CpuOp::LoadParamU32 { .. }
            | CpuOp::LoadParamU64 { .. }
            | CpuOp::LoadParamF32 { .. }
            | CpuOp::SharedAlloc { .. }
            | CpuOp::MovF32 { .. }
            | CpuOp::MovF16x2 { .. }
            | CpuOp::MovU32 { .. }
            | CpuOp::MovU64 { .. }
            | CpuOp::ExitUnless { .. }
            | CpuOp::IfElse { .. }
            | CpuOp::ExecutionModeScope { .. }
            | CpuOp::ForU32 { .. }
            | CpuOp::While { .. }
            | CpuOp::Barrier { .. }
            | CpuOp::SubgroupBarrier { .. }
            | CpuOp::ShflBflyF32 { .. }
            | CpuOp::ShflIdxF32 { .. }
            | CpuOp::MmaZero { .. }
            | CpuOp::MmaMapElementsF32 { .. } => {}

            // Constants
            CpuOp::ConstU32 { dst, .. } => {
                v.define(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            }
            CpuOp::ConstS32 { dst, .. } => {
                v.define(ValueKey::new(RegClass::S32, dst.0), Uniformity::Workgroup);
            }
            CpuOp::ConstU64 { dst, .. } => {
                v.define(ValueKey::new(RegClass::U64, dst.0), Uniformity::Workgroup);
            }
            CpuOp::ConstF32 { dst, .. } => {
                v.define(ValueKey::new(RegClass::F32, dst.0), Uniformity::Workgroup);
            }
            CpuOp::ConstPred { dst, .. } => {
                v.define(ValueKey::new(RegClass::Pred, dst.0), Uniformity::Workgroup);
            }

            // Lane / CTA geometry
            CpuOp::TidX { dst } => {
                self.tid_x_regs.insert(dst.0);
                v.define(ValueKey::new(RegClass::U32, dst.0), Uniformity::Thread);
            }
            CpuOp::CtaIdX { dst } | CpuOp::CtaIdY { dst } | CpuOp::CtaIdZ { dst } => {
                v.define(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            }

            // Integer & bitwise ALU
            CpuOp::AddU32 { dst, a, b }
            | CpuOp::SubU32 { dst, a, b }
            | CpuOp::MulU32 { dst, a, b }
            | CpuOp::AndU32 { dst, a, b }
            | CpuOp::OrU32 { dst, a, b }
            | CpuOp::XorU32 { dst, a, b }
            | CpuOp::RemU32 { dst, a, b }
            | CpuOp::MinU32 { dst, a, b }
            | CpuOp::MaxU32 { dst, a, b }
            | CpuOp::MinI32 { dst, a, b }
            | CpuOp::MaxI32 { dst, a, b }
            | CpuOp::PrmtU32 { dst, a, b, .. } => {
                let u = use_u32(v, *a).join(use_u32(v, *b));
                v.define(ValueKey::new(RegClass::U32, dst.0), u);
            }
            CpuOp::DivU32 { dst, a, b } => {
                let ua = use_u32(v, *a);
                let ub = use_u32(v, *b);
                let sg = self.target.simd_lanes;
                let u = if self.tid_x_regs.contains(&a.0)
                    && self
                        .const_u32s
                        .get(&b.0)
                        .is_some_and(|&d| d >= sg && d % sg == 0)
                {
                    let d = self.const_u32s[&b.0];
                    if self
                        .meta
                        .is_some_and(|m| m.block_threads > 0 && d >= m.block_threads)
                    {
                        Uniformity::Workgroup
                    } else {
                        Uniformity::Subgroup
                    }
                } else {
                    ua.join(ub)
                };
                v.define(ValueKey::new(RegClass::U32, dst.0), u);
            }
            CpuOp::ShrU32 { dst, a, shift } => {
                let ua = use_u32(v, *a);
                let us = use_u32(v, *shift);
                let sg = self.target.simd_lanes;
                let u = if self.tid_x_regs.contains(&a.0)
                    && self
                        .const_u32s
                        .get(&shift.0)
                        .is_some_and(|&s| (s & 31) >= sg.trailing_zeros())
                {
                    let eff_s = self.const_u32s[&shift.0] & 31;
                    if self.meta.is_some_and(|m| {
                        m.block_threads > 0 && ((m.block_threads - 1) >> eff_s) == 0
                    }) {
                        Uniformity::Workgroup
                    } else {
                        Uniformity::Subgroup
                    }
                } else {
                    ua.join(us)
                };
                v.define(ValueKey::new(RegClass::U32, dst.0), u);
            }
            CpuOp::ShlU32 { dst, a, shift } | CpuOp::ShrI32 { dst, a, shift } => {
                let u = use_u32(v, *a).join(use_u32(v, *shift));
                v.define(ValueKey::new(RegClass::U32, dst.0), u);
            }
            CpuOp::NotU32 { dst, a } => {
                let u = use_u32(v, *a);
                v.define(ValueKey::new(RegClass::U32, dst.0), u);
            }
            CpuOp::Lop3U32 { dst, a, b, c, .. } => {
                let u = use_u32(v, *a).join(use_u32(v, *b)).join(use_u32(v, *c));
                v.define(ValueKey::new(RegClass::U32, dst.0), u);
            }
            CpuOp::RemU64U32 { dst, lhs, .. } => {
                let u = use_u64(v, *lhs);
                v.define(ValueKey::new(RegClass::U32, dst.0), u);
            }
            CpuOp::SubU64 { dst, a, b }
            | CpuOp::MulU64 { dst, a, b }
            | CpuOp::DivU64 { dst, a, b }
            | CpuOp::RemU64 { dst, a, b } => {
                let u = use_u64(v, *a).join(use_u64(v, *b));
                v.define(ValueKey::new(RegClass::U64, dst.0), u);
            }
            CpuOp::ShrU64 { dst, a, shift } => {
                let u = use_u64(v, *a).join(use_u32(v, *shift));
                v.define(ValueKey::new(RegClass::U64, dst.0), u);
            }
            CpuOp::MulWideU32 { dst, a, b } => {
                let u = use_u32(v, *a).join(use_u32(v, *b));
                v.define(ValueKey::new(RegClass::U64, dst.0), u);
            }
            CpuOp::AddBaseU64 { dst, base, delta } => {
                let u = use_u64(v, *base).join(use_u64(v, *delta));
                v.define(ValueKey::new(RegClass::U64, dst.0), u);
            }
            CpuOp::AddS32 { dst, a, b } => {
                let u = use_s32(v, *a).join(use_s32(v, *b));
                v.define(ValueKey::new(RegClass::S32, dst.0), u);
            }
            CpuOp::PackedDot { dst, a, b, acc, .. } => {
                let u = use_u32(v, *a).join(use_u32(v, *b)).join(use_s32(v, *acc));
                v.define(ValueKey::new(RegClass::S32, dst.0), u);
            }

            // FP32 & packed half-precision ALU
            CpuOp::AddF32 { dst, a, b }
            | CpuOp::MulF32 { dst, a, b }
            | CpuOp::MaxF32 { dst, a, b }
            | CpuOp::DivF32 { dst, a, b } => {
                let u = use_f32(v, *a).join(use_f32(v, *b));
                v.define(ValueKey::new(RegClass::F32, dst.0), u);
            }
            CpuOp::FmaF32 { dst, a, b, c } => {
                let u = use_f32(v, *a).join(use_f32(v, *b)).join(use_f32(v, *c));
                v.define(ValueKey::new(RegClass::F32, dst.0), u);
            }
            CpuOp::Exp2F32 { dst, a }
            | CpuOp::ExpF32 { dst, a }
            | CpuOp::LogF32 { dst, a }
            | CpuOp::CosF32 { dst, a }
            | CpuOp::SinF32 { dst, a }
            | CpuOp::RsqrtF32 { dst, a }
            | CpuOp::SqrtF32 { dst, a } => {
                let u = use_f32(v, *a);
                v.define(ValueKey::new(RegClass::F32, dst.0), u);
            }
            CpuOp::FmaF16x2 { dst, a, b, c } => {
                let u = use_f16x2(v, *a)
                    .join(use_f16x2(v, *b))
                    .join(use_f16x2(v, *c));
                v.define(ValueKey::new(RegClass::F16x2, dst.0), u);
            }
            CpuOp::FmaBF16x2 { dst, a, b, c } => {
                let u = use_bf16x2(v, *a)
                    .join(use_bf16x2(v, *b))
                    .join(use_bf16x2(v, *c));
                v.define(ValueKey::new(RegClass::BF16x2, dst.0), u);
            }
            CpuOp::F16x2SumToF32 { dst, src } => {
                let u = use_f16x2(v, *src);
                v.define(ValueKey::new(RegClass::F32, dst.0), u);
            }

            // Conversions & bitcasts
            CpuOp::CvtU32ToU64 { dst, src } => {
                let u = use_u32(v, *src);
                v.define(ValueKey::new(RegClass::U64, dst.0), u);
            }
            CpuOp::CvtU64ToU32 { dst, src } => {
                let u = use_u64(v, *src);
                v.define(ValueKey::new(RegClass::U32, dst.0), u);
            }
            CpuOp::CvtF16ToF32 { dst, src } | CpuOp::CvtBF16ToF32 { dst, src } => {
                let u = use_u16(v, *src);
                v.define(ValueKey::new(RegClass::F32, dst.0), u);
            }
            CpuOp::CvtF32ToF16 { dst, src } | CpuOp::CvtF32ToBF16 { dst, src } => {
                let u = use_f32(v, *src);
                v.define(ValueKey::new(RegClass::U16, dst.0), u);
            }
            CpuOp::CvtS32ToF32 { dst, src } => {
                let u = use_s32(v, *src);
                v.define(ValueKey::new(RegClass::F32, dst.0), u);
            }
            CpuOp::CvtF32ToS32Rz { dst, src } => {
                let u = use_f32(v, *src);
                v.define(ValueKey::new(RegClass::S32, dst.0), u);
            }
            CpuOp::BitcastU32ToF32 { dst, src } => {
                let u = use_u32(v, *src);
                v.define(ValueKey::new(RegClass::F32, dst.0), u);
            }
            CpuOp::BitcastF32ToU32 { dst, src } => {
                let u = use_f32(v, *src);
                v.define(ValueKey::new(RegClass::U32, dst.0), u);
            }
            CpuOp::BitcastS32ToU32 { dst, src } => {
                let u = use_s32(v, *src);
                v.define(ValueKey::new(RegClass::U32, dst.0), u);
            }
            CpuOp::BitcastU32ToF16x2 { dst, src } => {
                let u = use_u32(v, *src);
                v.define(ValueKey::new(RegClass::F16x2, dst.0), u);
            }
            CpuOp::BitcastU32ToBF16x2 { dst, src } => {
                let u = use_u32(v, *src);
                v.define(ValueKey::new(RegClass::BF16x2, dst.0), u);
            }

            // Predicates & selects
            CpuOp::CmpU32 { dst, op, a, b } => {
                let ua = use_u32(v, *a);
                let ub = use_u32(v, *b);
                // `tid_x < C` where `C >= block_threads` is statically true for all lanes in the CTA.
                let is_tautological_cta_bound = *op == SimtCmp::Lt
                    && self.tid_x_regs.contains(&a.0)
                    && self.meta.is_some_and(|m| {
                        m.block_threads > 0
                            && self
                                .const_u32s
                                .get(&b.0)
                                .is_some_and(|&rhs| rhs >= m.block_threads)
                    });
                let u = if is_tautological_cta_bound {
                    Uniformity::Workgroup
                } else {
                    ua.join(ub)
                };
                v.define(ValueKey::new(RegClass::Pred, dst.0), u);
            }
            CpuOp::CmpU64 { dst, a, b, .. } => {
                let u = use_u64(v, *a).join(use_u64(v, *b));
                v.define(ValueKey::new(RegClass::Pred, dst.0), u);
            }
            CpuOp::AndPred { dst, a, b } => {
                let u = use_pred(v, *a).join(use_pred(v, *b));
                v.define(ValueKey::new(RegClass::Pred, dst.0), u);
            }
            CpuOp::SelpU32 { dst, t, f, pred } => {
                let u = use_u32(v, *t).join(use_u32(v, *f)).join(use_pred(v, *pred));
                v.define(ValueKey::new(RegClass::U32, dst.0), u);
            }
            CpuOp::SelpF32 { dst, t, f, pred } => {
                let u = use_f32(v, *t).join(use_f32(v, *f)).join(use_pred(v, *pred));
                v.define(ValueKey::new(RegClass::F32, dst.0), u);
            }

            // Global & shared memory
            CpuOp::LdGlobalV4U32 {
                dst,
                base,
                byte_offset,
                ..
            } => {
                let u = use_u64(v, *base).join(use_u32(v, *byte_offset));
                for r in dst {
                    v.define(ValueKey::new(RegClass::U32, r.0), u);
                }
            }
            CpuOp::LdGlobalU8 {
                dst,
                base,
                byte_offset,
            }
            | CpuOp::LdGlobalU16Zext {
                dst,
                base,
                byte_offset,
            }
            | CpuOp::LdGlobalU32 {
                dst,
                base,
                byte_offset,
                ..
            }
            | CpuOp::LoadAcquireU32 {
                dst,
                base,
                byte_offset,
                ..
            } => {
                let u = use_u64(v, *base).join(use_u32(v, *byte_offset));
                v.define(ValueKey::new(RegClass::U32, dst.0), u);
            }
            CpuOp::LdGlobalU16 {
                dst,
                base,
                byte_offset,
            } => {
                let u = use_u64(v, *base).join(use_u32(v, *byte_offset));
                v.define(ValueKey::new(RegClass::U16, dst.0), u);
            }
            CpuOp::LdGlobalF32 {
                dst,
                base,
                byte_offset,
            } => {
                let u = use_u64(v, *base).join(use_u32(v, *byte_offset));
                v.define(ValueKey::new(RegClass::F32, dst.0), u);
            }
            CpuOp::LoadAcquireU64 {
                dst,
                base,
                byte_offset,
                ..
            } => {
                let u = use_u64(v, *base).join(use_u32(v, *byte_offset));
                v.define(ValueKey::new(RegClass::U64, dst.0), u);
            }
            CpuOp::LdConstTableU32 { dst, idx, .. } => {
                let u = use_u32(v, *idx);
                v.define(ValueKey::new(RegClass::U32, dst.0), u);
            }
            CpuOp::StGlobalU8 {
                base,
                byte_offset,
                val,
            }
            | CpuOp::StGlobalU32 {
                base,
                byte_offset,
                val,
            } => {
                let _ = use_u64(v, *base);
                let _ = use_u32(v, *byte_offset);
                let _ = use_u32(v, *val);
            }
            CpuOp::StGlobalU16 {
                base,
                byte_offset,
                val,
            } => {
                let _ = use_u64(v, *base);
                let _ = use_u32(v, *byte_offset);
                let _ = use_u16(v, *val);
            }
            CpuOp::StGlobalF32 {
                base,
                byte_offset,
                val,
            } => {
                let _ = use_u64(v, *base);
                let _ = use_u32(v, *byte_offset);
                let _ = use_f32(v, *val);
            }
            CpuOp::StoreReleaseU64 {
                base,
                byte_offset,
                val,
                ..
            } => {
                let _ = use_u64(v, *base);
                let _ = use_u32(v, *byte_offset);
                let _ = use_u64(v, *val);
            }
            CpuOp::AtomicRmwU32 {
                dst,
                base,
                byte_offset,
                val,
                cmp,
                ..
            } => {
                let _ = use_u64(v, *base);
                let _ = use_u32(v, *byte_offset);
                let _ = use_u32(v, *val);
                if let Some(c) = cmp {
                    let _ = use_u32(v, *c);
                }
                v.define(ValueKey::new(RegClass::U32, dst.0), Uniformity::Thread);
            }
            CpuOp::LdSharedU16 { dst, smem_offset } => {
                let u = use_u32(v, *smem_offset);
                v.define(ValueKey::new(RegClass::U16, dst.0), u);
            }
            CpuOp::StSharedU16 { smem_offset, val } => {
                let _ = use_u32(v, *smem_offset);
                let _ = use_u16(v, *val);
            }
            CpuOp::LdSharedU32 { dst, smem_offset } => {
                let u = use_u32(v, *smem_offset);
                v.define(ValueKey::new(RegClass::U32, dst.0), u);
            }
            CpuOp::StSharedU32 { smem_offset, val } => {
                let _ = use_u32(v, *smem_offset);
                let _ = use_u32(v, *val);
            }
            CpuOp::LdSharedF32 { dst, smem_offset } => {
                let u = use_u32(v, *smem_offset);
                v.define(ValueKey::new(RegClass::F32, dst.0), u);
            }
            CpuOp::StSharedF32 { smem_offset, val } => {
                let _ = use_u32(v, *smem_offset);
                let _ = use_f32(v, *val);
            }

            // Quantize, prefetch & MMA
            CpuOp::QuantizeSubblockI8 {
                x_base,
                x_byte_off,
                dst_q4,
                dst_scale,
                dst_x_sum,
                ..
            } => {
                let u = use_u64(v, *x_base).join(use_u32(v, *x_byte_off));
                for r in dst_q4 {
                    v.define(ValueKey::new(RegClass::U32, r.0), u);
                }
                v.define(ValueKey::new(RegClass::F32, dst_scale.0), u);
                if let Some(xs) = dst_x_sum {
                    v.define(ValueKey::new(RegClass::F32, xs.0), u);
                }
            }
            CpuOp::PrefetchGlobal { base, byte_off } => {
                let _ = use_u64(v, *base);
                let _ = use_u32(v, *byte_off);
            }
            CpuOp::MmaStep { a, b, .. } => {
                for opnd in [a, b] {
                    match opnd {
                        CpuMmaOperand::SmemTile { offset, .. } => {
                            let _ = use_u32(v, *offset);
                        }
                        CpuMmaOperand::DeviceTensorTile {
                            base,
                            byte_offset,
                            rows,
                            cols,
                            row_stride_elems,
                            ..
                        } => {
                            let _ = use_u64(v, *base);
                            let _ = use_u64(v, *byte_offset);
                            let _ = use_u32(v, *rows);
                            let _ = use_u32(v, *cols);
                            let _ = use_u32(v, *row_stride_elems);
                        }
                        CpuMmaOperand::OpaqueFragment { words, .. } => {
                            for w in words {
                                let _ = use_u32(v, *w);
                            }
                        }
                    }
                }
            }
            CpuOp::MmaStoreShared {
                smem_offset,
                row_stride_bytes,
                ..
            } => {
                let _ = use_u32(v, *smem_offset);
                let _ = use_u32(v, *row_stride_bytes);
            }
            CpuOp::MmaStoreGlobalMasked {
                dst_base,
                dst_byte_offset,
                row_stride_bytes,
                valid_m,
                valid_n,
                ..
            } => {
                let _ = use_u64(v, *dst_base);
                let _ = use_u32(v, *dst_byte_offset);
                let _ = use_u64(v, *row_stride_bytes);
                let _ = use_u32(v, *valid_m);
                let _ = use_u32(v, *valid_n);
            }
        }
    }

    fn push_block(&mut self) {
        self.block_stack.push(Vec::new());
    }

    fn pop_block(&mut self) -> Vec<CpuOp> {
        assert!(
            self.block_stack.len() > 1,
            "cannot pop root block from CPU emitter"
        );
        self.block_stack.pop().unwrap()
    }

    fn fresh_u16(&mut self) -> CpuU16 {
        let id = self.u16_cnt;
        self.u16_cnt += 1;
        CpuU16(id)
    }
    fn fresh_u32(&mut self) -> CpuU32 {
        let id = self.u32_cnt;
        self.u32_cnt += 1;
        CpuU32(id)
    }
    pub(super) fn fresh_s32(&mut self) -> CpuS32 {
        let id = self.s32_cnt;
        self.s32_cnt += 1;
        CpuS32(id)
    }
    fn fresh_u64(&mut self) -> CpuU64 {
        let id = self.u64_cnt;
        self.u64_cnt += 1;
        CpuU64(id)
    }
    fn fresh_f32(&mut self) -> CpuF32 {
        let id = self.f32_cnt;
        self.f32_cnt += 1;
        CpuF32(id)
    }
    fn fresh_f16x2(&mut self) -> CpuF16x2 {
        let id = self.f16x2_cnt;
        self.f16x2_cnt += 1;
        CpuF16x2(id)
    }
    fn fresh_bf16x2(&mut self) -> CpuBF16x2 {
        let id = self.bf16x2_cnt;
        self.bf16x2_cnt += 1;
        CpuBF16x2(id)
    }
    fn fresh_pred(&mut self) -> CpuPred {
        let id = self.pred_cnt;
        self.pred_cnt += 1;
        CpuPred(id)
    }
}


fn validate_cpu_matrix_atom(isa: CpuIsa, spec: &MatrixAtomSpec) -> Result<(), String> {
    if !matches!(spec.scale_support, MatrixScaleSupport::None) {
        return Err(format!(
            "block-scaled GPU MMA {spec:?} is unsupported on CPU ISA {}",
            isa.target_str()
        ));
    }
    match (spec.a, spec.b, spec.acc) {
        (MatrixElem::S8, MatrixElem::S8, MatrixElem::S32)
        | (MatrixElem::F16, MatrixElem::F16, MatrixElem::F32)
        | (MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32)
        | (MatrixElem::F32, MatrixElem::F32, MatrixElem::F32) => Ok(()),
        _ => Err(format!(
            "unsupported CPU MatrixAtomSpec {spec:?} on {}",
            isa.target_str()
        )),
    }
}

impl SimtBuilder for CpuSimdEmitter {
    type U16 = CpuU16;
    type U32 = CpuU32;
    type S32 = CpuS32;
    type U64 = CpuU64;
    type F32 = CpuF32;
    type F16x2 = CpuF16x2;
    type BF16x2 = CpuBF16x2;
    type Pred = CpuPred;
    type MmaAcc = CpuMmaAcc;
    type MmaFrag = CpuMmaFrag;

    // ---- Kernel Metadata & ABI ----

    fn set_kernel_meta(&self, meta: KernelMeta) {
        self.state.borrow_mut().meta = Some(meta);
    }

    fn supports_rounded_f32(&self, op: seismic_lang::reference_math::RoundedF32) -> bool {
        use seismic_lang::reference_math::RoundedF32::*;
        // Native CPU participants enter StrictFloatEnvironment (RNE, gradual
        // underflow). The exact C renderer disables contraction, uses explicit
        // fmaf/fused instructions for Fma, and emits division and sqrt directly.
        // The recipe consumer canonicalizes each native result's NaN bits.
        match op {
            Add | Sub | Mul | Div | Sqrt | Fma => self.state.borrow().exact_math,
        }
    }

    fn supports_exact_storage_rounding(&self, ty: seismic_lang::types::DType) -> bool {
        use seismic_lang::types::DType;
        // The CPU worker's strict environment, vector conversions and scalar
        // tails all preserve gradual underflow and round halfway to even.
        self.state.borrow().exact_math && matches!(ty, DType::F16 | DType::BF16)
    }

    fn set_exact_math(&self, exact: bool) {
        self.state.borrow_mut().exact_math = exact;
    }

    fn block_threads(&self) -> Option<u32> {
        self.state.borrow().meta.map(|m| m.block_threads)
    }

    fn load_buf_base(&self, ordinal: usize) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        s.record_param(ParamKind::Buf(ordinal));
        let dst = s.fresh_u64();
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U64, dst.0), Uniformity::Workgroup);
        s.push_entry_hoisted(CpuOp::LoadBufBase { dst, ordinal });
        dst
    }

    fn load_param_u32(&self, word_idx: usize) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        s.record_param(ParamKind::U32(word_idx));
        let dst = s.fresh_u32();
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
        s.push_entry_hoisted(CpuOp::LoadParamU32 { dst, word_idx });
        dst
    }

    fn load_param_u64(&self, word_idx: usize) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        s.record_param(ParamKind::U64(word_idx));
        let dst = s.fresh_u64();
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U64, dst.0), Uniformity::Workgroup);
        s.push_entry_hoisted(CpuOp::LoadParamU64 { dst, word_idx });
        dst
    }

    fn load_param_f32(&self, word_idx: usize) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        s.record_param(ParamKind::F32(word_idx));
        let dst = s.fresh_f32();
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::F32, dst.0), Uniformity::Workgroup);
        s.push_entry_hoisted(CpuOp::LoadParamF32 { dst, word_idx });
        dst
    }

    fn const_u32(&self, v: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.const_u32s.insert(dst.0, v);
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
        s.push_entry_hoisted(CpuOp::ConstU32 { dst, val: v });
        dst
    }

    fn const_s32(&self, v: i32) -> Self::S32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_s32();
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::S32, dst.0), Uniformity::Workgroup);
        s.push_entry_hoisted(CpuOp::ConstS32 { dst, val: v });
        dst
    }

    fn const_u64(&self, v: u64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U64, dst.0), Uniformity::Workgroup);
        s.push_entry_hoisted(CpuOp::ConstU64 { dst, val: v });
        dst
    }

    fn const_f32(&self, v: f32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::F32, dst.0), Uniformity::Workgroup);
        s.push_entry_hoisted(CpuOp::ConstF32 { dst, val: v });
        dst
    }

    fn const_pred(&self, v: bool) -> Self::Pred {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_pred();
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::Pred, dst.0), Uniformity::Workgroup);
        s.push_entry_hoisted(CpuOp::ConstPred { dst, val: v });
        dst
    }

    // ---- Mutable Loop-Carried Cells ----

    fn alloc_f32(&self, init: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, init.0));
        let dst = s.fresh_f32();
        s.verifier
            .define_mutable(ValueKey::new(RegClass::F32, dst.0), u);
        s.push_op_raw(CpuOp::MovF32 { dst, src: init });
        dst
    }

    fn assign_f32(&self, dst: Self::F32, val: Self::F32) {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, val.0));
        s.verifier
            .assign_mutable(ValueKey::new(RegClass::F32, dst.0), u);
        s.push_op_raw(CpuOp::MovF32 { dst, src: val });
    }

    fn alloc_f16x2(&self, init: Self::F16x2) -> Self::F16x2 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F16x2, init.0));
        let dst = s.fresh_f16x2();
        s.verifier
            .define_mutable(ValueKey::new(RegClass::F16x2, dst.0), u);
        s.push_op_raw(CpuOp::MovF16x2 { dst, src: init });
        dst
    }

    fn assign_f16x2(&self, dst: Self::F16x2, val: Self::F16x2) {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F16x2, val.0));
        s.verifier
            .assign_mutable(ValueKey::new(RegClass::F16x2, dst.0), u);
        s.push_op_raw(CpuOp::MovF16x2 { dst, src: val });
    }

    fn alloc_u32(&self, init: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U32, init.0));
        let dst = s.fresh_u32();
        s.verifier
            .define_mutable(ValueKey::new(RegClass::U32, dst.0), u);
        s.push_op_raw(CpuOp::MovU32 { dst, src: init });
        dst
    }

    fn assign_u32(&self, dst: Self::U32, val: Self::U32) {
        let mut s = self.state.borrow_mut();
        s.const_u32s.remove(&dst.0);
        s.tid_x_regs.remove(&dst.0);
        let u = s.verifier.use_val(ValueKey::new(RegClass::U32, val.0));
        s.verifier
            .assign_mutable(ValueKey::new(RegClass::U32, dst.0), u);
        s.push_op_raw(CpuOp::MovU32 { dst, src: val });
    }

    fn alloc_u64(&self, init: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U64, init.0));
        let dst = s.fresh_u64();
        s.verifier
            .define_mutable(ValueKey::new(RegClass::U64, dst.0), u);
        s.push_op_raw(CpuOp::MovU64 { dst, src: init });
        dst
    }

    fn assign_u64(&self, dst: Self::U64, val: Self::U64) {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U64, val.0));
        s.verifier
            .assign_mutable(ValueKey::new(RegClass::U64, dst.0), u);
        s.push_op_raw(CpuOp::MovU64 { dst, src: val });
    }

    // ---- Scalar & Bitwise ALU ----

    fn add_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::AddU32 { dst, a, b });
        dst
    }

    fn sub_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::SubU32 { dst, a, b });
        dst
    }

    fn mul_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::MulU32 { dst, a, b });
        dst
    }

    fn shl_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::ShlU32 { dst, a, shift });
        dst
    }

    fn shr_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::ShrU32 { dst, a, shift });
        dst
    }

    fn shr_i32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::ShrI32 { dst, a, shift });
        dst
    }

    fn and_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::AndU32 { dst, a, b });
        dst
    }

    fn or_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::OrU32 { dst, a, b });
        dst
    }

    fn xor_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::XorU32 { dst, a, b });
        dst
    }

    fn not_u32(&self, a: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::NotU32 { dst, a });
        dst
    }

    fn div_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::DivU32 { dst, a, b });
        dst
    }

    fn rem_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::RemU32 { dst, a, b });
        dst
    }

    fn rem_u64_u32(&self, lhs: Self::U64, rhs: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::RemU64U32 { dst, lhs, rhs });
        dst
    }

    fn sub_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.push_op(CpuOp::SubU64 { dst, a, b });
        dst
    }

    fn mul_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.push_op(CpuOp::MulU64 { dst, a, b });
        dst
    }

    fn shr_u64(&self, a: Self::U64, shift: Self::U32) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.push_op(CpuOp::ShrU64 { dst, a, shift });
        dst
    }

    fn div_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.push_op(CpuOp::DivU64 { dst, a, b });
        dst
    }

    fn rem_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.push_op(CpuOp::RemU64 { dst, a, b });
        dst
    }

    fn mul_wide_u32(&self, a: Self::U32, b: Self::U32) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.push_op(CpuOp::MulWideU32 { dst, a, b });
        dst
    }

    fn lop3_u32(&self, a: Self::U32, b: Self::U32, c: Self::U32, imm_lut: u8) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::Lop3U32 { dst, a, b, c, imm_lut });
        dst
    }

    fn prmt_u32(&self, a: Self::U32, b: Self::U32, selector: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::PrmtU32 { dst, a, b, selector });
        dst
    }

    fn add_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::AddF32 { dst, a, b });
        dst
    }

    fn mul_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::MulF32 { dst, a, b });
        dst
    }

    fn fma_f32(&self, a: Self::F32, b: Self::F32, c: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::FmaF32 { dst, a, b, c });
        dst
    }

    fn min_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::MinU32 { dst, a, b });
        dst
    }

    fn max_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::MaxU32 { dst, a, b });
        dst
    }

    fn min_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::MinI32 { dst, a, b });
        dst
    }

    fn max_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::MaxI32 { dst, a, b });
        dst
    }

    fn max_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::MaxF32 { dst, a, b });
        dst
    }

    fn exp2_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::Exp2F32 { dst, a });
        dst
    }

    fn exp_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::ExpF32 { dst, a });
        dst
    }

    fn log_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::LogF32 { dst, a });
        dst
    }

    fn cos_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::CosF32 { dst, a });
        dst
    }

    fn sin_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::SinF32 { dst, a });
        dst
    }

    fn rsqrt_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::RsqrtF32 { dst, a });
        dst
    }

    fn sqrt_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::SqrtF32 { dst, a });
        dst
    }

    fn div_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::DivF32 { dst, a, b });
        dst
    }

    // ---- Packed Half-Precision, Conversions & Narrow Unpack ----

    fn cvt_u32_to_u64(&self, v: Self::U32) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.push_op(CpuOp::CvtU32ToU64 { dst, src: v });
        dst
    }

    fn cvt_u64_to_u32(&self, v: Self::U64) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::CvtU64ToU32 { dst, src: v });
        dst
    }

    fn cvt_f16_to_f32(&self, bits: Self::U16) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::CvtF16ToF32 { dst, src: bits });
        dst
    }

    fn cvt_f32_to_f16(&self, v: Self::F32) -> Self::U16 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u16();
        s.push_op(CpuOp::CvtF32ToF16 { dst, src: v });
        dst
    }

    fn cvt_bf16_to_f32(&self, bits: Self::U16) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::CvtBF16ToF32 { dst, src: bits });
        dst
    }

    fn cvt_f32_to_bf16(&self, v: Self::F32) -> Self::U16 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u16();
        s.push_op(CpuOp::CvtF32ToBF16 { dst, src: v });
        dst
    }

    fn cvt_s32_to_f32(&self, v: Self::S32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::CvtS32ToF32 { dst, src: v });
        dst
    }

    fn cvt_f32_to_s32_rz(&self, v: Self::F32) -> Self::S32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_s32();
        s.push_op(CpuOp::CvtF32ToS32Rz { dst, src: v });
        dst
    }

    fn bitcast_u32_to_f32(&self, v: Self::U32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::BitcastU32ToF32 { dst, src: v });
        dst
    }

    fn bitcast_f32_to_u32(&self, v: Self::F32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::BitcastF32ToU32 { dst, src: v });
        dst
    }

    fn bitcast_s32_to_u32(&self, v: Self::S32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::BitcastS32ToU32 { dst, src: v });
        dst
    }

    fn add_s32(&self, a: Self::S32, b: Self::S32) -> Option<Self::S32> {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_s32();
        s.push_op(CpuOp::AddS32 { dst, a, b });
        Some(dst)
    }

    fn bitcast_u32_to_f16x2(&self, v: Self::U32) -> Self::F16x2 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f16x2();
        s.push_op(CpuOp::BitcastU32ToF16x2 { dst, src: v });
        dst
    }

    fn bitcast_u32_to_bf16x2(&self, v: Self::U32) -> Self::BF16x2 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_bf16x2();
        s.push_op(CpuOp::BitcastU32ToBF16x2 { dst, src: v });
        dst
    }

    fn fma_f16x2(&self, a: Self::F16x2, b: Self::F16x2, c: Self::F16x2) -> Self::F16x2 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f16x2();
        s.push_op(CpuOp::FmaF16x2 { dst, a, b, c });
        dst
    }

    fn fma_bf16x2(&self, a: Self::BF16x2, b: Self::BF16x2, c: Self::BF16x2) -> Self::BF16x2 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_bf16x2();
        s.push_op(CpuOp::FmaBF16x2 { dst, a, b, c });
        dst
    }

    fn f16x2_sum_to_f32(&self, v: Self::F16x2) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::F16x2SumToF32 { dst, src: v });
        dst
    }

    fn cvt_e2m1x2_f16x2(&self, _packed_u32: Self::U32, _pair_idx: u8) -> Result<Self::F16x2, String> {
        Err(format!(
            "cvt_e2m1x2_f16x2 is GPU SM120-only; unsupported on CPU ISA {}",
            self.isa().target_str()
        ))
    }

    // ---- Predicates & Structured Control Flow ----

    fn cmp_u32(&self, op: SimtCmp, a: Self::U32, b: Self::U32) -> Self::Pred {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_pred();
        s.push_op(CpuOp::CmpU32 { dst, op, a, b });
        dst
    }

    fn cmp_u64(&self, op: SimtCmp, a: Self::U64, b: Self::U64) -> Self::Pred {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_pred();
        s.push_op(CpuOp::CmpU64 { dst, op, a, b });
        dst
    }

    fn and_pred(&self, a: Self::Pred, b: Self::Pred) -> Self::Pred {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_pred();
        s.push_op(CpuOp::AndPred { dst, a, b });
        dst
    }

    fn selp_u32(&self, t: Self::U32, f: Self::U32, p: Self::Pred) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::SelpU32 { dst, t, f, pred: p });
        dst
    }

    fn selp_f32(&self, t: Self::F32, f: Self::F32, p: Self::Pred) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::SelpF32 { dst, t, f, pred: p });
        dst
    }

    fn exit_unless(&self, valid: Self::Pred) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.verifier.record_lane_exit(valid.0);
        s.push_op(CpuOp::ExitUnless { valid });
        Ok(())
    }

    fn if_else<F1, F2>(&self, pred: Self::Pred, then_fn: F1, else_fn: F2) -> Result<(), String>
    where
        F1: FnOnce(&Self) -> Result<(), String>,
        F2: FnOnce(&Self) -> Result<(), String>,
    {
        let pred_u = {
            let mut s = self.state.borrow_mut();
            let pu = s.verifier.use_val(ValueKey::new(RegClass::Pred, pred.0));
            s.push_block();
            s.verifier.scopes.push_scope(pu);
            pu
        };
        let then_res = then_fn(self);
        let then_ops = {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.pop_block()
        };
        then_res?;

        {
            let mut s = self.state.borrow_mut();
            s.push_block();
            s.verifier.scopes.push_scope(pred_u);
        }
        let else_res = else_fn(self);
        let else_ops = {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.pop_block()
        };
        else_res?;

        self.state.borrow_mut().push_op(CpuOp::IfElse {
            pred,
            then_ops,
            else_ops,
        });
        Ok(())
    }

    fn for_loop_u32<F>(
        &self,
        init: Self::U32,
        limit: Self::U32,
        step: Self::U32,
        unroll: Option<u32>,
        body: F,
    ) -> Result<(), String>
    where
        F: FnOnce(&Self, Self::U32) -> Result<(), String>,
    {
        let iter_reg = {
            let mut s = self.state.borrow_mut();
            let loop_u = s
                .verifier
                .use_val(ValueKey::new(RegClass::U32, init.0))
                .join(s.verifier.use_val(ValueKey::new(RegClass::U32, limit.0)))
                .join(s.verifier.use_val(ValueKey::new(RegClass::U32, step.0)));
            let r = s.fresh_u32();
            s.push_block();
            s.loop_depth += 1;
            s.verifier.scopes.push_scope(loop_u);
            s.verifier.define(ValueKey::new(RegClass::U32, r.0), loop_u);
            r
        };
        let body_res = body(self, iter_reg);
        let body_ops = {
            let mut s = self.state.borrow_mut();
            s.loop_depth = s.loop_depth.saturating_sub(1);
            s.verifier.scopes.pop_scope();
            s.pop_block()
        };
        body_res?;

        self.state.borrow_mut().push_op(CpuOp::ForU32 {
            iter_reg,
            init,
            limit,
            step,
            unroll,
            body_ops,
        });
        Ok(())
    }

    fn while_loop<FC, FB>(&self, cond: FC, body: FB) -> Result<(), String>
    where
        FC: FnOnce(&Self) -> Result<Self::Pred, String>,
        FB: FnOnce(&Self) -> Result<(), String>,
    {
        {
            let mut s = self.state.borrow_mut();
            s.push_block();
            let cur_u = s.verifier.scopes.current_uniformity();
            s.verifier.scopes.push_scope(cur_u);
        }
        let cond_res = cond(self);
        let cond_ops = self.state.borrow_mut().pop_block();
        let cond_pred = match cond_res {
            Ok(p) => p,
            Err(e) => {
                self.state.borrow_mut().verifier.scopes.pop_scope();
                return Err(e);
            }
        };

        {
            let mut s = self.state.borrow_mut();
            let pu = s.verifier.use_val(ValueKey::new(RegClass::Pred, cond_pred.0));
            s.push_block();
            s.loop_depth += 1;
            s.verifier.scopes.push_scope(pu);
        }
        let body_res = body(self);
        let body_ops = {
            let mut s = self.state.borrow_mut();
            s.loop_depth = s.loop_depth.saturating_sub(1);
            s.verifier.scopes.pop_scope();
            s.verifier.scopes.pop_scope();
            s.pop_block()
        };
        body_res?;

        self.state.borrow_mut().push_op(CpuOp::While {
            cond_ops,
            cond_pred,
            body_ops,
        });
        Ok(())
    }

    // ---- Hoisted-Base Global & 32-Bit Shared Memory ----

    fn add_base_u64(&self, base: Self::U64, byte_delta: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.push_op(CpuOp::AddBaseU64 {
            dst,
            base,
            delta: byte_delta,
        });
        dst
    }

    fn ld_global_v4_u32(
        &self,
        window: Window16B<Self::U64, Self::U32>,
        streaming: bool,
    ) -> [Self::U32; 4] {
        let base = window.base();
        let byte_offset = window.byte_offset();
        let mut s = self.state.borrow_mut();
        let dst = [s.fresh_u32(), s.fresh_u32(), s.fresh_u32(), s.fresh_u32()];
        s.push_op(CpuOp::LdGlobalV4U32 {
            dst,
            base,
            byte_offset,
            streaming,
        });
        dst
    }

    fn ld_global_u8(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::LdGlobalU8 {
            dst,
            base,
            byte_offset,
        });
        dst
    }

    fn st_global_u8(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32) {
        self.state.borrow_mut().push_op(CpuOp::StGlobalU8 {
            base,
            byte_offset,
            val,
        });
    }

    fn ld_global_u16(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U16 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u16();
        s.push_op(CpuOp::LdGlobalU16 {
            dst,
            base,
            byte_offset,
        });
        dst
    }

    fn ld_global_u16_zext(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::LdGlobalU16Zext {
            dst,
            base,
            byte_offset,
        });
        dst
    }

    fn st_global_u16(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U16) {
        self.state.borrow_mut().push_op(CpuOp::StGlobalU16 {
            base,
            byte_offset,
            val,
        });
    }

    fn ld_global_u32(&self, base: Self::U64, byte_offset: Self::U32, streaming: bool) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::LdGlobalU32 {
            dst,
            base,
            byte_offset,
            streaming,
        });
        dst
    }

    fn st_global_u32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32) {
        self.state.borrow_mut().push_op(CpuOp::StGlobalU32 {
            base,
            byte_offset,
            val,
        });
    }

    fn ld_global_f32(&self, base: Self::U64, byte_offset: Self::U32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::LdGlobalF32 {
            dst,
            base,
            byte_offset,
        });
        dst
    }

    fn st_global_f32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::F32) {
        self.state.borrow_mut().push_op(CpuOp::StGlobalF32 {
            base,
            byte_offset,
            val,
        });
    }

    fn shared_alloc(&self, name: &str, align: u32, bytes: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let align = align.max(16);
        let bytes = bytes.max(16);
        let aligned = (s.next_shared_offset + (align - 1)) & !(align - 1);
        s.next_shared_offset = aligned + bytes;
        let sym = if s.shared_decls.iter().any(|(n, _, _, _)| n == name) {
            format!("{name}_{}", s.shared_decls.len())
        } else {
            name.to_string()
        };
        s.shared_decls.push((sym.clone(), align, bytes, aligned));
        let dst = s.fresh_u32();
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
        s.push_entry_hoisted(CpuOp::SharedAlloc {
            dst,
            name: sym,
            offset_bytes: aligned,
        });
        dst
    }

    fn ld_shared_u16(&self, smem_offset: Self::U32) -> Result<Self::U16, String> {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u16();
        s.push_op(CpuOp::LdSharedU16 { dst, smem_offset });
        Ok(dst)
    }

    fn st_shared_u16(&self, smem_offset: Self::U32, val: Self::U16) -> Result<(), String> {
        self.state
            .borrow_mut()
            .push_op(CpuOp::StSharedU16 { smem_offset, val });
        Ok(())
    }

    fn ld_shared_u32(&self, smem_offset: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::LdSharedU32 { dst, smem_offset });
        dst
    }

    fn st_shared_u32(&self, smem_offset: Self::U32, val: Self::U32) {
        self.state
            .borrow_mut()
            .push_op(CpuOp::StSharedU32 { smem_offset, val });
    }

    fn ld_shared_f32(&self, smem_offset: Self::U32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.push_op(CpuOp::LdSharedF32 { dst, smem_offset });
        dst
    }

    fn st_shared_f32(&self, smem_offset: Self::U32, val: Self::F32) {
        self.state
            .borrow_mut()
            .push_op(CpuOp::StSharedF32 { smem_offset, val });
    }

    fn cp_async_g2s_16b(
        &self,
        _smem_offset: Self::U32,
        _window: Window16B<Self::U64, Self::U32>,
        _pred: Self::Pred,
    ) -> Result<(), String> {
        Err(format!(
            "cp_async_g2s_16b is GPU-only; unsupported on CPU ISA {}",
            self.isa().target_str()
        ))
    }

    fn cp_async_commit(&self) -> Result<(), String> {
        Err(format!(
            "cp_async_commit is GPU-only; unsupported on CPU ISA {}",
            self.isa().target_str()
        ))
    }

    fn cp_async_wait_group(&self, _max_pending: u32) -> Result<(), String> {
        Err(format!(
            "cp_async_wait_group is GPU-only; unsupported on CPU ISA {}",
            self.isa().target_str()
        ))
    }

    // ---- Atomics, Protocol & Subgroup ----

    fn load_acquire_u32(
        &self,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
    ) -> Result<Self::U32, String> {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::LoadAcquireU32 {
            dst,
            scope,
            base,
            byte_offset,
        });
        Ok(dst)
    }

    fn ld_const_u32_table(
        &self,
        name: &str,
        values: &[u32],
        idx: Self::U32,
    ) -> Result<Self::U32, String> {
        let mut s = self.state.borrow_mut();
        let table = s
            .const_u32_tables
            .entry(name.to_string())
            .or_insert_with(|| std::sync::Arc::<[u32]>::from(values))
            .clone();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::LdConstTableU32 {
            dst,
            name: name.to_string(),
            values: table,
            idx,
        });
        Ok(dst)
    }

    fn load_acquire_u64(
        &self,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
    ) -> Result<Self::U64, String> {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.push_op(CpuOp::LoadAcquireU64 {
            dst,
            scope,
            base,
            byte_offset,
        });
        Ok(dst)
    }

    fn store_release_u64(
        &self,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
        val: Self::U64,
    ) -> Result<(), String> {
        self.state.borrow_mut().push_op(CpuOp::StoreReleaseU64 {
            scope,
            base,
            byte_offset,
            val,
        });
        Ok(())
    }

    fn atomic_rmw_u32(
        &self,
        op: AtomicRmw,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
        val: Self::U32,
        cmp: Option<Self::U32>,
    ) -> Result<Self::U32, String> {
        if op == AtomicRmw::CasU32 && cmp.is_none() {
            return Err("AtomicRmw::CasU32 requires cmp operand".to_string());
        }
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::AtomicRmwU32 {
            dst,
            op,
            scope,
            base,
            byte_offset,
            val,
            cmp,
        });
        Ok(dst)
    }

    fn barrier_explicit(
        &self,
        exec: ExecScope,
        mem: MemScope,
        _order: MemOrder,
        domain: MemDomain,
    ) {
        let mut s = self.state.borrow_mut();
        s.verifier.check_barrier(exec);
        let op = match exec {
            ExecScope::Workgroup => CpuOp::Barrier { scope: mem, domain },
            ExecScope::Subgroup => CpuOp::SubgroupBarrier { scope: mem, domain },
        };
        s.push_op(op);
    }

    fn subgroup_size(&self) -> u32 {
        self.state.borrow().target.simd_lanes
    }

    fn native_simd_lanes(&self) -> u32 {
        self.state.borrow().target.simd_lanes
    }

    fn tid_x(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::TidX { dst });
        dst
    }

    fn ctaid_x(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::CtaIdX { dst });
        dst
    }

    fn ctaid_y(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::CtaIdY { dst });
        dst
    }

    fn ctaid_z(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.push_op(CpuOp::CtaIdZ { dst });
        dst
    }

    fn shfl_bfly_f32(&self, val: Self::F32, offset: u32) -> Self::F32 {
        let sg = self.subgroup_size();
        let block_threads = self.state.borrow().meta.map(|m| m.block_threads);
        let active_lanes = block_threads.filter(|&bt| bt > 0 && bt < sg).unwrap_or(sg);
        let full_mask = if active_lanes >= 32 {
            0xffff_ffffu32
        } else {
            (1u32 << active_lanes) - 1
        };
        self.shfl_bfly_f32_masked(val, offset, full_mask)
    }

    fn shfl_bfly_f32_masked(&self, val: Self::F32, offset: u32, member_mask: u32) -> Self::F32 {
        let sg = self.subgroup_size();
        let mut s = self.state.borrow_mut();
        let block_threads = s.meta.map(|m| m.block_threads);
        let _ = s.verifier.use_val(ValueKey::new(RegClass::F32, val.0));
        s.verifier
            .check_masked_shuffle("cpu", sg, block_threads, offset, member_mask, false);
        let dst = s.fresh_f32();
        s.verifier
            .define(ValueKey::new(RegClass::F32, dst.0), Uniformity::Thread);
        s.push_op(CpuOp::ShflBflyF32 { dst, val, offset });
        dst
    }

    fn shfl_idx_f32(&self, val: Self::F32, src_lane: Self::U32) -> Self::F32 {
        let sg = self.subgroup_size();
        let mut s = self.state.borrow_mut();
        let block_threads = s.meta.map(|m| m.block_threads);
        let _ = s.verifier.use_val(ValueKey::new(RegClass::F32, val.0));
        let src_lane_u = s.verifier.use_val(ValueKey::new(RegClass::U32, src_lane.0));
        s.verifier.check_subgroup_op("shfl_idx_f32");
        let dst = s.fresh_f32();
        let dst_u = EmissionVerifier::shfl_idx_result_uniformity(src_lane_u, sg, block_threads);
        s.verifier
            .define(ValueKey::new(RegClass::F32, dst.0), dst_u);
        s.push_op(CpuOp::ShflIdxF32 { dst, val, src_lane });
        dst
    }

    fn ldmatrix_x4(
        &self,
        _smem_offset: Self::U32,
        _trans: bool,
    ) -> Result<[Self::U32; 4], String> {
        Err(format!(
            "ldmatrix_x4 is GPU warp-only; unsupported on CPU ISA {}",
            self.isa().target_str()
        ))
    }

    // ---- Hardware Dot & Opaque MMA ----

    fn dp4a_s32(&self, a: Self::U32, b: Self::U32, acc: Self::S32) -> Result<Self::S32, String> {
        let policy = self.state.borrow().target.default_dot_overflow_policy;
        self.dp4a_bounded_s32(
            a, b, acc,
            PackedDotSignMode::SignedSigned,
            Int8ValueBounds::S8,
            Int8ValueBounds::S8,
            policy,
        )
    }

    fn prefers_u8s8_dp4a(&self) -> bool {
        self.state.borrow().target.has_x86_vnni_u8s8()
    }

    fn dp4a_u8s8_s32(&self, a: Self::U32, b: Self::U32, acc: Self::S32) -> Result<Self::S32, String> {
        let policy = self.state.borrow().target.default_dot_overflow_policy;
        self.dp4a_bounded_s32(
            a, b, acc,
            PackedDotSignMode::MixedSignedness,
            Int8ValueBounds::U8,
            Int8ValueBounds::S8,
            policy,
        )
    }

    fn quantize_subblock_i8(
        &self,
        x_base: Self::U64,
        x_byte_off: Self::U32,
        x_dtype: seismic_lang::types::DType,
        group_elems: u32,
        needs_x_sum: bool,
    ) -> Option<(Vec<Self::U32>, Self::F32, Option<Self::F32>)> {
        let dtype_code = match x_dtype {
            seismic_lang::types::DType::F32 => 0u8,
            seismic_lang::types::DType::F16 => 1u8,
            seismic_lang::types::DType::BF16 => 2u8,
            _ => return None,
        };
        if group_elems == 0 || group_elems % 4 != 0 || group_elems > 64 {
            return None;
        }
        let mut s = self.state.borrow_mut();
        let num_quads = (group_elems / 4) as usize;
        let dst_q4: Vec<CpuU32> = (0..num_quads).map(|_| s.fresh_u32()).collect();
        let dst_scale = s.fresh_f32();
        let dst_x_sum = needs_x_sum.then(|| s.fresh_f32());
        s.push_op(CpuOp::QuantizeSubblockI8 {
            x_base,
            x_byte_off,
            input: ActivationInput::Symmetric(dtype_code),
            group_elems,
            dst_q4: dst_q4.clone(),
            dst_scale,
            dst_x_sum,
        });
        Some((dst_q4, dst_scale, dst_x_sum))
    }

    fn supports_cpu_q8_dot(&self) -> bool {
        let state = self.state.borrow();
        state.target.has_x86_vnni_u8s8()
            || state.target.has_packed_dot_32bit(PackedDotSignMode::SignedSigned)
    }

    fn quantize_cpu_q8(
        &self,
        x_base: Self::U64,
        valid: u32,
    ) -> Result<([Self::U32; 8], Self::F32), String> {
        let group_elems = seismic_lang::cpu::CPU_Q8_GROUP as u32;
        if valid == 0 || valid > group_elems {
            return Err(format!("invalid Q8 activation packet length {valid}"));
        }
        let x_byte_off = self.const_u32(0);
        let mut s = self.state.borrow_mut();
        let words: [CpuU32; 8] = std::array::from_fn(|_| s.fresh_u32());
        let scale = s.fresh_f32();
        s.push_op(CpuOp::QuantizeSubblockI8 {
            x_base,
            x_byte_off,
            input: ActivationInput::CpuQ8 { valid },
            group_elems,
            dst_q4: words.to_vec(),
            dst_scale: scale,
            dst_x_sum: None,
        });
        Ok((words, scale))
    }

    fn prefetch_global(&self, base: Self::U64, byte_off: Self::U32) {
        self.state
            .borrow_mut()
            .push_op(CpuOp::PrefetchGlobal { base, byte_off });
    }

    fn mma_pack_fragment(
        &self,
        role: MmaFragRole,
        elem_dtype: MatrixElem,
        words: &[Self::U32],
    ) -> Result<Self::MmaFrag, String> {
        if words.is_empty() {
            return Err(format!(
                "CPU mma_pack_fragment({role:?}, {elem_dtype:?}) requires non-empty words"
            ));
        }
        Ok(CpuMmaFrag {
            role,
            elem_dtype,
            words: words.to_vec(),
        })
    }

    fn mma_zero(&self, spec: &MatrixAtomSpec) -> Result<Self::MmaAcc, String> {
        let mut s = self.state.borrow_mut();
        validate_cpu_matrix_atom(s.isa, spec)?;
        s.record_mma_mode_edge(spec)?;
        let lanes = s.target.simd_lanes;
        let tile_id = s.mma_tiles.len() as u32;
        if s.isa == CpuIsa::ArmSme2 {
            s.uses_sme_za = true;
            if s.active_mode_edge.is_some() {
                s.active_mode_uses_za = true;
            }
        }
        let mr = spec.m.max(1);
        let nr_vecs = spec.n.max(lanes).div_ceil(lanes);
        let nr = nr_vecs * lanes;
        let acc = CpuMmaAcc {
            spec: spec.clone(),
            tile_id,
            mr,
            nr_vecs,
            nr,
            za_tile: (tile_id % 4) as u8,
        };
        s.mma_tiles.push(acc.clone());
        s.push_op(CpuOp::MmaZero {
            spec: spec.clone(),
            acc: acc.clone(),
        });
        Ok(acc)
    }

    fn mma_step(
        &self,
        spec: &MatrixAtomSpec,
        a: &MmaOperand<Self>,
        b: &MmaOperand<Self>,
        acc: Self::MmaAcc,
        scales: Option<MmaScaleOperand<Self>>,
    ) -> Result<Self::MmaAcc, String> {
        let mut s = self.state.borrow_mut();
        validate_cpu_matrix_atom(s.isa, spec)?;
        s.record_mma_mode_edge(spec)?;
        if scales.is_some() {
            return Err(format!(
                "block-scaled MMA operands are unsupported on CPU ISA {}",
                s.isa.target_str()
            ));
        }
        let convert_operand = |op: &MmaOperand<Self>,
                               expected_role: MmaFragRole,
                               expected_elem: MatrixElem,
                               label: &str|
         -> Result<CpuMmaOperand, String> {
            match op {
                MmaOperand::SmemTile {
                    offset,
                    row_stride_bytes,
                    transpose,
                    elem_dtype,
                } => {
                    let elem_dtype = *elem_dtype;
                    if elem_dtype != expected_elem {
                        return Err(format!(
                            "CPU mma_step {label} SmemTile elem_dtype mismatch: expected {expected_elem:?}, got {elem_dtype:?}"
                        ));
                    }
                    if *row_stride_bytes == 0 {
                        return Err(format!(
                            "CPU mma_step {label} SmemTile requires non-zero row_stride_bytes"
                        ));
                    }
                    Ok(CpuMmaOperand::SmemTile {
                        offset: *offset,
                        row_stride_bytes: *row_stride_bytes,
                        transpose: *transpose,
                        elem_dtype,
                    })
                }
                MmaOperand::DeviceTensorTile {
                    base,
                    byte_offset,
                    rows,
                    cols,
                    row_stride_elems,
                    transpose,
                    elem_dtype,
                    access_mode,
                } => {
                    let elem_dtype = *elem_dtype;
                    if elem_dtype != expected_elem {
                        return Err(format!(
                            "CPU mma_step {label} DeviceTensorTile elem_dtype mismatch: expected {expected_elem:?}, got {elem_dtype:?}"
                        ));
                    }
                    Ok(CpuMmaOperand::DeviceTensorTile {
                        base: *base,
                        byte_offset: *byte_offset,
                        rows: *rows,
                        cols: *cols,
                        row_stride_elems: *row_stride_elems,
                        transpose: *transpose,
                        elem_dtype,
                        streaming: access_mode.is_streaming(),
                    })
                }
                MmaOperand::OpaqueFragment(frag) => {
                    if frag.role != expected_role {
                        return Err(format!(
                            "CPU mma_step {label} operand requires {expected_role:?}, got {:?}",
                            frag.role
                        ));
                    }
                    if frag.elem_dtype != expected_elem {
                        return Err(format!(
                            "CPU mma_step {label} fragment elem_dtype mismatch: expected {expected_elem:?}, got {:?}",
                            frag.elem_dtype
                        ));
                    }
                    Ok(CpuMmaOperand::OpaqueFragment {
                        words: frag.words.clone(),
                        elem_dtype: frag.elem_dtype,
                    })
                }
            }
        };
        let cpu_a = convert_operand(a, MmaFragRole::A, spec.a, "A")?;
        let cpu_b = convert_operand(b, MmaFragRole::B, spec.b, "B")?;
        if matches!(cpu_a, CpuMmaOperand::OpaqueFragment { .. })
            != matches!(cpu_b, CpuMmaOperand::OpaqueFragment { .. })
        {
            return Err(
                "CPU mma_step cannot mix OpaqueFragment with 2D SmemTile/DeviceTensorTile operands"
                    .to_string(),
            );
        }
        s.push_op(CpuOp::MmaStep {
            spec: spec.clone(),
            a: cpu_a,
            b: cpu_b,
            acc: acc.clone(),
        });
        Ok(acc)
    }

    fn mma_map_elements_f32<F>(
        &self,
        spec: &MatrixAtomSpec,
        acc: Self::MmaAcc,
        mut f: F,
    ) -> Result<Self::MmaAcc, String>
    where
        F: FnMut(&Self, Self::U32, Self::U32, Self::F32) -> Result<Self::F32, String>,
    {
        let (row_var, col_var, val_var) = {
            let mut s = self.state.borrow_mut();
            validate_cpu_matrix_atom(s.isa, spec)?;
            if spec.acc != MatrixElem::F32 {
                return Err(format!(
                    "CPU mma_map_elements_f32 requires F32 accumulator, got {:?}",
                    spec.acc
                ));
            }
            let r = s.fresh_u32();
            let c = s.fresh_u32();
            let v = s.fresh_f32();
            s.block_stack.push(Vec::new());
            s.verifier.scopes.push_scope(Uniformity::Thread);
            s.verifier.define(ValueKey::new(RegClass::U32, r.0), Uniformity::Thread);
            s.verifier.define(ValueKey::new(RegClass::U32, c.0), Uniformity::Thread);
            s.verifier.define(ValueKey::new(RegClass::F32, v.0), Uniformity::Thread);
            (r, c, v)
        };
        let out_var = match f(self, row_var, col_var, val_var) {
            Ok(out) => out,
            Err(e) => {
                let mut s = self.state.borrow_mut();
                s.verifier.scopes.pop_scope();
                s.block_stack.pop();
                return Err(e);
            }
        };
        let mut s = self.state.borrow_mut();
        let _ = s.verifier.use_val(ValueKey::new(RegClass::F32, out_var.0));
        s.verifier.scopes.pop_scope();
        let body_ops = s
            .block_stack
            .pop()
            .expect("mma_map_elements_f32 block stack");
        s.push_op(CpuOp::MmaMapElementsF32 {
            spec: spec.clone(),
            acc: acc.clone(),
            row_var,
            col_var,
            val_var,
            out_var,
            body_ops,
        });
        Ok(acc)
    }

    fn mma_store_shared(
        &self,
        spec: &MatrixAtomSpec,
        acc: &Self::MmaAcc,
        smem_offset: Self::U32,
        row_stride_bytes: Self::U32,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        validate_cpu_matrix_atom(s.isa, spec)?;
        s.push_op(CpuOp::MmaStoreShared {
            spec: spec.clone(),
            acc: acc.clone(),
            smem_offset,
            row_stride_bytes,
        });
        Ok(())
    }

    fn mma_store_global_masked(
        &self,
        spec: &MatrixAtomSpec,
        acc: &Self::MmaAcc,
        dst_base: Self::U64,
        dst_byte_offset: Self::U32,
        row_stride_bytes: Self::U64,
        valid_m: Self::U32,
        valid_n: Self::U32,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        validate_cpu_matrix_atom(s.isa, spec)?;
        s.push_op(CpuOp::MmaStoreGlobalMasked {
            spec: spec.clone(),
            acc: acc.clone(),
            dst_base,
            dst_byte_offset,
            row_stride_bytes,
            valid_m,
            valid_n,
        });
        Ok(())
    }
}

