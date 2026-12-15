//! In-process executable SIMD reference evaluator (`SimdVm`).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use seismic_lang::intrinsics::MathOp;
use seismic_lang::reference_math::{
    evaluate as eval_ref_math, scalar_recipe, ReferenceRecipe, ReferenceScalar, ScalarOp,
};
use seismic_lang::types::DType;
use seismic_operand::recipe::{MatrixElem, PackedDotSignMode};

fn ref_math_unary_f32(op: MathOp, x: f32) -> f32 {
    static EXP_RECIPE: OnceLock<Arc<ReferenceRecipe>> = OnceLock::new();
    static EXP2_RECIPE: OnceLock<Arc<ReferenceRecipe>> = OnceLock::new();
    let recipe = match op {
        MathOp::Exp => EXP_RECIPE
            .get_or_init(|| scalar_recipe(ScalarOp::Math(MathOp::Exp), &[DType::F32])),
        MathOp::Exp2 => EXP2_RECIPE
            .get_or_init(|| scalar_recipe(ScalarOp::Math(MathOp::Exp2), &[DType::F32])),
        other => unreachable!("unsupported exact unary ref_math op {other:?}"),
    };
    match eval_ref_math(recipe, &[ReferenceScalar::F32(x.to_bits())]) {
        Ok(ReferenceScalar::F32(bits)) => f32::from_bits(bits),
        other => panic!("reference_math {op:?} returned unexpected result {other:?}"),
    }
}

use crate::{AtomicRmw, SimtCmp};

use super::ir::{CpuMmaOperand, CpuOp, CpuState};
use super::target::PackedDotLowering;
use super::MAX_LANES;

// ===========================================================================
// In-Process Executable SIMD Reference Evaluator
// ===========================================================================

/// Bounds-checked global memory buffers for executing [`CpuSimdEmitter`] kernels.
#[derive(Clone, Debug, Default)]
pub struct CpuExecMemory {
    pub(super) buffers: HashMap<usize, Vec<u8>>,
}

impl CpuExecMemory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_bytes(&mut self, ordinal: usize, bytes: Vec<u8>) {
        self.buffers.insert(ordinal, bytes);
    }

    pub fn set_u32s(&mut self, ordinal: usize, vals: &[u32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.buffers.insert(ordinal, bytes);
    }

    pub fn set_f32s(&mut self, ordinal: usize, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.buffers.insert(ordinal, bytes);
    }

    pub fn set_u64s(&mut self, ordinal: usize, vals: &[u64]) {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.buffers.insert(ordinal, bytes);
    }

    pub fn bytes(&self, ordinal: usize) -> Option<&[u8]> {
        self.buffers.get(&ordinal).map(Vec::as_slice)
    }

    pub fn read_u32(&self, ordinal: usize, elem_idx: usize) -> Result<u32, String> {
        let b = self.read_slice(ordinal, elem_idx * 4, 4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn read_i32(&self, ordinal: usize, elem_idx: usize) -> Result<i32, String> {
        Ok(self.read_u32(ordinal, elem_idx)? as i32)
    }

    pub fn read_f32(&self, ordinal: usize, elem_idx: usize) -> Result<f32, String> {
        Ok(f32::from_bits(self.read_u32(ordinal, elem_idx)?))
    }

    pub fn read_u64(&self, ordinal: usize, elem_idx: usize) -> Result<u64, String> {
        let b = self.read_slice(ordinal, elem_idx * 8, 8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn encode_base(ordinal: usize) -> u64 {
        ((ordinal as u64) + 1) << 32
    }

    fn decode_addr(base: u64, byte_offset: u32) -> Result<(usize, usize), String> {
        Self::decode_addr_u64(base, u64::from(byte_offset))
    }

    fn decode_addr_u64(base: u64, byte_offset: u64) -> Result<(usize, usize), String> {
        let tag = base >> 32;
        if tag == 0 {
            return Err(format!("invalid null/untagged global base 0x{base:016x}"));
        }
        let ordinal = (tag - 1) as usize;
        let base_off = (base & 0xFFFF_FFFF) as usize;
        let off = base_off
            .checked_add(byte_offset as usize)
            .ok_or_else(|| "global byte offset overflow".to_string())?;
        Ok((ordinal, off))
    }

    fn read_slice(&self, ordinal: usize, offset: usize, width: usize) -> Result<&[u8], String> {
        let buf = self
            .buffers
            .get(&ordinal)
            .ok_or_else(|| format!("unmapped global buffer buf_{ordinal}"))?;
        let end = offset
            .checked_add(width)
            .ok_or_else(|| format!("offset overflow on buf_{ordinal}"))?;
        if end > buf.len() {
            return Err(format!(
                "out-of-bounds global read on buf_{ordinal}: [{offset}..{end}) > len {}",
                buf.len()
            ));
        }
        Ok(&buf[offset..end])
    }

    fn write_slice(&mut self, ordinal: usize, offset: usize, data: &[u8]) -> Result<(), String> {
        let buf = self
            .buffers
            .get_mut(&ordinal)
            .ok_or_else(|| format!("unmapped global buffer buf_{ordinal}"))?;
        let end = offset
            .checked_add(data.len())
            .ok_or_else(|| format!("offset overflow on buf_{ordinal}"))?;
        if end > buf.len() {
            return Err(format!(
                "out-of-bounds global write on buf_{ordinal}: [{offset}..{end}) > len {}",
                buf.len()
            ));
        }
        buf[offset..end].copy_from_slice(data);
        Ok(())
    }
}

/// Scalar kernel parameters & launch coordinates for [`CpuSimdEmitter::execute`].
#[derive(Clone, Debug)]
pub struct CpuExecParams {
    pub u32_params: HashMap<usize, u32>,
    pub u64_params: HashMap<usize, u64>,
    pub f32_params: HashMap<usize, f32>,
    pub tid_base: u32,
    pub ctaid: [u32; 3],
    pub max_loop_iters: usize,
}

impl Default for CpuExecParams {
    fn default() -> Self {
        Self {
            u32_params: HashMap::new(),
            u64_params: HashMap::new(),
            f32_params: HashMap::new(),
            tid_base: 0,
            ctaid: [0, 0, 0],
            max_loop_iters: 1_000_000,
        }
    }
}

pub(super) struct SimdVm<'p> {
    pub(super) lanes: usize,
    retired: [bool; MAX_LANES],
    params: &'p CpuExecParams,
    exact_math: bool,
    u16_regs: Vec<[u16; MAX_LANES]>,
    u32_regs: Vec<[u32; MAX_LANES]>,
    s32_regs: Vec<[i32; MAX_LANES]>,
    u64_regs: Vec<[u64; MAX_LANES]>,
    f32_regs: Vec<[f32; MAX_LANES]>,
    f16x2_regs: Vec<[u32; MAX_LANES]>,
    bf16x2_regs: Vec<[u32; MAX_LANES]>,
    pred_regs: Vec<[bool; MAX_LANES]>,
    mma_f32_tiles: Vec<Vec<f32>>,
    mma_s32_tiles: Vec<Vec<i32>>,
    scratchpad: Vec<u8>,
}

impl<'p> SimdVm<'p> {
    pub(super) fn new(s: &CpuState, params: &'p CpuExecParams) -> Self {
        let lanes = s.target.simd_lanes as usize;
        let smem_size = s.next_shared_offset.max(64) as usize;
        let mma_f32_tiles = s
            .mma_tiles
            .iter()
            .map(|t| vec![0.0f32; t.total_elems()])
            .collect();
        let mma_s32_tiles = s
            .mma_tiles
            .iter()
            .map(|t| vec![0i32; t.total_elems()])
            .collect();
        Self {
            lanes,
            params,
            retired: [false; MAX_LANES],
            exact_math: s.exact_math,
            u16_regs: vec![[0; MAX_LANES]; s.u16_cnt as usize],
            u32_regs: vec![[0; MAX_LANES]; s.u32_cnt as usize],
            s32_regs: vec![[0; MAX_LANES]; s.s32_cnt as usize],
            u64_regs: vec![[0; MAX_LANES]; s.u64_cnt as usize],
            f32_regs: vec![[0.0; MAX_LANES]; s.f32_cnt as usize],
            f16x2_regs: vec![[0; MAX_LANES]; s.f16x2_cnt as usize],
            bf16x2_regs: vec![[0; MAX_LANES]; s.bf16x2_cnt as usize],
            pred_regs: vec![[false; MAX_LANES]; s.pred_cnt as usize],
            mma_f32_tiles,
            mma_s32_tiles,
            scratchpad: vec![0u8; smem_size],
        }
    }

    pub(super) fn exec_ops(
        &mut self,
        ops: &[CpuOp],
        active: &[bool; MAX_LANES],
        mem: &mut CpuExecMemory,
    ) -> Result<(), String> {
        let mut enabled = *active;
        for op in ops {
            self.exec_op(op, &enabled, mem)?;
            if matches!(op, CpuOp::ExitUnless { .. } | CpuOp::IfElse { .. }
                | CpuOp::ForU32 { .. } | CpuOp::While { .. } | CpuOp::ExecutionModeScope { .. })
            {
                for (lane, active) in enabled.iter_mut().enumerate().take(self.lanes) {
                    *active &= !self.retired[lane];
                }
                if !enabled.contains(&true) {
                    break;
                }
            }
        }
        Ok(())
    }

    fn exec_op(
        &mut self,
        op: &CpuOp,
        active: &[bool; MAX_LANES],
        mem: &mut CpuExecMemory,
    ) -> Result<(), String> {
        let lanes = self.lanes;
        match op {
            CpuOp::LoadBufBase { dst, ordinal } => {
                let base = CpuExecMemory::encode_base(*ordinal);
                for l in 0..lanes {
                    if active[l] {
                        self.u64_regs[dst.0 as usize][l] = base;
                    }
                }
            }
            CpuOp::LoadParamU32 { dst, word_idx } => {
                let v = *self.params.u32_params.get(word_idx).ok_or_else(|| {
                    format!("CPU interp: out-of-bounds u32 parameter load at word_idx={word_idx}")
                })?;
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = v;
                    }
                }
            }
            CpuOp::LoadParamU64 { dst, word_idx } => {
                let v = *self.params.u64_params.get(word_idx).ok_or_else(|| {
                    format!("CPU interp: out-of-bounds u64 parameter load at word_idx={word_idx}")
                })?;
                for l in 0..lanes {
                    if active[l] {
                        self.u64_regs[dst.0 as usize][l] = v;
                    }
                }
            }
            CpuOp::LoadParamF32 { dst, word_idx } => {
                let v = *self.params.f32_params.get(word_idx).ok_or_else(|| {
                    format!("CPU interp: out-of-bounds f32 parameter load at word_idx={word_idx}")
                })?;
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] = v;
                    }
                }
            }
            CpuOp::ConstU32 { dst, val } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = *val;
                    }
                }
            }
            CpuOp::ConstS32 { dst, val } => {
                for l in 0..lanes {
                    if active[l] {
                        self.s32_regs[dst.0 as usize][l] = *val;
                    }
                }
            }
            CpuOp::ConstU64 { dst, val } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u64_regs[dst.0 as usize][l] = *val;
                    }
                }
            }
            CpuOp::ConstF32 { dst, val } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] = *val;
                    }
                }
            }
            CpuOp::ConstPred { dst, val } => {
                for l in 0..lanes {
                    if active[l] {
                        self.pred_regs[dst.0 as usize][l] = *val;
                    }
                }
            }
            CpuOp::MovF32 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] = self.f32_regs[src.0 as usize][l];
                    }
                }
            }
            CpuOp::MovF16x2 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f16x2_regs[dst.0 as usize][l] = self.f16x2_regs[src.0 as usize][l];
                    }
                }
            }
            CpuOp::MovU32 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = self.u32_regs[src.0 as usize][l];
                    }
                }
            }
            CpuOp::MovU64 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u64_regs[dst.0 as usize][l] = self.u64_regs[src.0 as usize][l];
                    }
                }
            }
            CpuOp::AddU32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = self.u32_regs[a.0 as usize][l]
                            .wrapping_add(self.u32_regs[b.0 as usize][l]);
                    }
                }
            }
            CpuOp::SubU32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = self.u32_regs[a.0 as usize][l]
                            .wrapping_sub(self.u32_regs[b.0 as usize][l]);
                    }
                }
            }
            CpuOp::MulU32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = self.u32_regs[a.0 as usize][l]
                            .wrapping_mul(self.u32_regs[b.0 as usize][l]);
                    }
                }
            }
            CpuOp::ShlU32 { dst, a, shift } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = self.u32_regs[a.0 as usize][l]
                            .wrapping_shl(self.u32_regs[shift.0 as usize][l]);
                    }
                }
            }
            CpuOp::ShrU32 { dst, a, shift } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = self.u32_regs[a.0 as usize][l]
                            .wrapping_shr(self.u32_regs[shift.0 as usize][l]);
                    }
                }
            }
            CpuOp::ShrI32 { dst, a, shift } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = (self.u32_regs[a.0 as usize][l] as i32)
                            .wrapping_shr(self.u32_regs[shift.0 as usize][l])
                            as u32;
                    }
                }
            }
            CpuOp::AndU32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] =
                            self.u32_regs[a.0 as usize][l] & self.u32_regs[b.0 as usize][l];
                    }
                }
            }
            CpuOp::OrU32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] =
                            self.u32_regs[a.0 as usize][l] | self.u32_regs[b.0 as usize][l];
                    }
                }
            }
            CpuOp::XorU32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] =
                            self.u32_regs[a.0 as usize][l] ^ self.u32_regs[b.0 as usize][l];
                    }
                }
            }
            CpuOp::NotU32 { dst, a } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = !self.u32_regs[a.0 as usize][l];
                    }
                }
            }
            CpuOp::DivU32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        let denom = self.u32_regs[b.0 as usize][l];
                        self.u32_regs[dst.0 as usize][l] = if denom == 0 {
                            0
                        } else {
                            self.u32_regs[a.0 as usize][l] / denom
                        };
                    }
                }
            }
            CpuOp::RemU32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        let denom = self.u32_regs[b.0 as usize][l];
                        self.u32_regs[dst.0 as usize][l] = if denom == 0 {
                            0
                        } else {
                            self.u32_regs[a.0 as usize][l] % denom
                        };
                    }
                }
            }
            CpuOp::RemU64U32 { dst, lhs, rhs } => {
                for l in 0..lanes {
                    if active[l] {
                        let denom = u64::from(*rhs);
                        self.u32_regs[dst.0 as usize][l] = if denom == 0 {
                            0
                        } else {
                            (self.u64_regs[lhs.0 as usize][l] % denom) as u32
                        };
                    }
                }
            }
            CpuOp::SubU64 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u64_regs[dst.0 as usize][l] = self.u64_regs[a.0 as usize][l]
                            .wrapping_sub(self.u64_regs[b.0 as usize][l]);
                    }
                }
            }
            CpuOp::MulU64 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u64_regs[dst.0 as usize][l] = self.u64_regs[a.0 as usize][l]
                            .wrapping_mul(self.u64_regs[b.0 as usize][l]);
                    }
                }
            }
            CpuOp::ShrU64 { dst, a, shift } => {
                for l in 0..lanes {
                    if active[l] {
                        let sh = self.u32_regs[shift.0 as usize][l] & 63;
                        self.u64_regs[dst.0 as usize][l] = self.u64_regs[a.0 as usize][l] >> sh;
                    }
                }
            }
            CpuOp::DivU64 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        let denom = self.u64_regs[b.0 as usize][l];
                        self.u64_regs[dst.0 as usize][l] = if denom == 0 {
                            0
                        } else {
                            self.u64_regs[a.0 as usize][l] / denom
                        };
                    }
                }
            }
            CpuOp::RemU64 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        let denom = self.u64_regs[b.0 as usize][l];
                        self.u64_regs[dst.0 as usize][l] = if denom == 0 {
                            0
                        } else {
                            self.u64_regs[a.0 as usize][l] % denom
                        };
                    }
                }
            }
            CpuOp::MulWideU32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u64_regs[dst.0 as usize][l] =
                            u64::from(self.u32_regs[a.0 as usize][l])
                                .wrapping_mul(u64::from(self.u32_regs[b.0 as usize][l]));
                    }
                }
            }
            CpuOp::Lop3U32 { dst, a, b, c, imm_lut } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = eval_lop3(
                            self.u32_regs[a.0 as usize][l],
                            self.u32_regs[b.0 as usize][l],
                            self.u32_regs[c.0 as usize][l],
                            *imm_lut,
                        );
                    }
                }
            }
            CpuOp::PrmtU32 { dst, a, b, selector } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = eval_prmt(
                            self.u32_regs[a.0 as usize][l],
                            self.u32_regs[b.0 as usize][l],
                            *selector,
                        );
                    }
                }
            }
            CpuOp::AddF32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] =
                            self.f32_regs[a.0 as usize][l] + self.f32_regs[b.0 as usize][l];
                    }
                }
            }
            CpuOp::MulF32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] =
                            self.f32_regs[a.0 as usize][l] * self.f32_regs[b.0 as usize][l];
                    }
                }
            }
            CpuOp::FmaF32 { dst, a, b, c } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] = self.f32_regs[a.0 as usize][l]
                            .mul_add(self.f32_regs[b.0 as usize][l], self.f32_regs[c.0 as usize][l]);
                    }
                }
            }
            CpuOp::MinU32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] =
                            self.u32_regs[a.0 as usize][l].min(self.u32_regs[b.0 as usize][l]);
                    }
                }
            }
            CpuOp::MaxU32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] =
                            self.u32_regs[a.0 as usize][l].max(self.u32_regs[b.0 as usize][l]);
                    }
                }
            }
            CpuOp::MinI32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        let av = self.u32_regs[a.0 as usize][l] as i32;
                        let bv = self.u32_regs[b.0 as usize][l] as i32;
                        self.u32_regs[dst.0 as usize][l] = av.min(bv) as u32;
                    }
                }
            }
            CpuOp::MaxI32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        let av = self.u32_regs[a.0 as usize][l] as i32;
                        let bv = self.u32_regs[b.0 as usize][l] as i32;
                        self.u32_regs[dst.0 as usize][l] = av.max(bv) as u32;
                    }
                }
            }
            CpuOp::MaxF32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] =
                            self.f32_regs[a.0 as usize][l].max(self.f32_regs[b.0 as usize][l]);
                    }
                }
            }
            CpuOp::Exp2F32 { dst, a } => {
                for l in 0..lanes {
                    if active[l] {
                        let x = self.f32_regs[a.0 as usize][l];
                        self.f32_regs[dst.0 as usize][l] = if self.exact_math {
                            ref_math_unary_f32(seismic_lang::intrinsics::MathOp::Exp2, x)
                        } else {
                            x.exp2()
                        };
                    }
                }
            }
            CpuOp::ExpF32 { dst, a } => {
                for l in 0..lanes {
                    if active[l] {
                        let x = self.f32_regs[a.0 as usize][l];
                        self.f32_regs[dst.0 as usize][l] = if self.exact_math {
                            ref_math_unary_f32(seismic_lang::intrinsics::MathOp::Exp, x)
                        } else {
                            x.exp()
                        };
                    }
                }
            }
            CpuOp::LogF32 { dst, a } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] = self.f32_regs[a.0 as usize][l].ln();
                    }
                }
            }
            CpuOp::CosF32 { dst, a } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] = self.f32_regs[a.0 as usize][l].cos();
                    }
                }
            }
            CpuOp::SinF32 { dst, a } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] = self.f32_regs[a.0 as usize][l].sin();
                    }
                }
            }
            CpuOp::RsqrtF32 { dst, a } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] = 1.0 / self.f32_regs[a.0 as usize][l].sqrt();
                    }
                }
            }
            CpuOp::SqrtF32 { dst, a } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] = self.f32_regs[a.0 as usize][l].sqrt();
                    }
                }
            }
            CpuOp::DivF32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] =
                            self.f32_regs[a.0 as usize][l] / self.f32_regs[b.0 as usize][l];
                    }
                }
            }
            CpuOp::CvtU32ToU64 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u64_regs[dst.0 as usize][l] = u64::from(self.u32_regs[src.0 as usize][l]);
                    }
                }
            }
            CpuOp::CvtU64ToU32 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = self.u64_regs[src.0 as usize][l] as u32;
                    }
                }
            }
            CpuOp::CvtF16ToF32 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] = f16_to_f32(self.u16_regs[src.0 as usize][l]);
                    }
                }
            }
            CpuOp::CvtF32ToF16 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u16_regs[dst.0 as usize][l] = f32_to_f16(self.f32_regs[src.0 as usize][l]);
                    }
                }
            }
            CpuOp::CvtBF16ToF32 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] = bf16_to_f32(self.u16_regs[src.0 as usize][l]);
                    }
                }
            }
            CpuOp::CvtF32ToBF16 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u16_regs[dst.0 as usize][l] = f32_to_bf16(self.f32_regs[src.0 as usize][l]);
                    }
                }
            }
            CpuOp::CvtS32ToF32 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] = self.s32_regs[src.0 as usize][l] as f32;
                    }
                }
            }
            CpuOp::CvtF32ToS32Rz { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.s32_regs[dst.0 as usize][l] = self.f32_regs[src.0 as usize][l].trunc() as i32;
                    }
                }
            }
            CpuOp::BitcastU32ToF32 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] =
                            f32::from_bits(self.u32_regs[src.0 as usize][l]);
                    }
                }
            }
            CpuOp::BitcastF32ToU32 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = self.f32_regs[src.0 as usize][l].to_bits();
                    }
                }
            }
            CpuOp::BitcastS32ToU32 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = self.s32_regs[src.0 as usize][l] as u32;
                    }
                }
            }
            CpuOp::BitcastU32ToF16x2 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f16x2_regs[dst.0 as usize][l] = self.u32_regs[src.0 as usize][l];
                    }
                }
            }
            CpuOp::BitcastU32ToBF16x2 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        self.bf16x2_regs[dst.0 as usize][l] = self.u32_regs[src.0 as usize][l];
                    }
                }
            }
            CpuOp::FmaF16x2 { dst, a, b, c } => {
                for l in 0..lanes {
                    if active[l] {
                        let aw = self.f16x2_regs[a.0 as usize][l];
                        let bw = self.f16x2_regs[b.0 as usize][l];
                        let cw = self.f16x2_regs[c.0 as usize][l];
                        let lo = f16_to_f32(aw as u16)
                            .mul_add(f16_to_f32(bw as u16), f16_to_f32(cw as u16));
                        let hi = f16_to_f32((aw >> 16) as u16)
                            .mul_add(f16_to_f32((bw >> 16) as u16), f16_to_f32((cw >> 16) as u16));
                        self.f16x2_regs[dst.0 as usize][l] =
                            u32::from(f32_to_f16(lo)) | (u32::from(f32_to_f16(hi)) << 16);
                    }
                }
            }
            CpuOp::FmaBF16x2 { dst, a, b, c } => {
                for l in 0..lanes {
                    if active[l] {
                        let aw = self.bf16x2_regs[a.0 as usize][l];
                        let bw = self.bf16x2_regs[b.0 as usize][l];
                        let cw = self.bf16x2_regs[c.0 as usize][l];
                        let lo = bf16_to_f32(aw as u16)
                            .mul_add(bf16_to_f32(bw as u16), bf16_to_f32(cw as u16));
                        let hi = bf16_to_f32((aw >> 16) as u16)
                            .mul_add(bf16_to_f32((bw >> 16) as u16), bf16_to_f32((cw >> 16) as u16));
                        self.bf16x2_regs[dst.0 as usize][l] =
                            u32::from(f32_to_bf16(lo)) | (u32::from(f32_to_bf16(hi)) << 16);
                    }
                }
            }
            CpuOp::F16x2SumToF32 { dst, src } => {
                for l in 0..lanes {
                    if active[l] {
                        let w = self.f16x2_regs[src.0 as usize][l];
                        self.f32_regs[dst.0 as usize][l] =
                            f16_to_f32(w as u16) + f16_to_f32((w >> 16) as u16);
                    }
                }
            }
            CpuOp::CmpU32 { dst, op, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.pred_regs[dst.0 as usize][l] = eval_cmp(
                            *op,
                            self.u32_regs[a.0 as usize][l],
                            self.u32_regs[b.0 as usize][l],
                        );
                    }
                }
            }
            CpuOp::CmpU64 { dst, op, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.pred_regs[dst.0 as usize][l] = eval_cmp(
                            *op,
                            self.u64_regs[a.0 as usize][l],
                            self.u64_regs[b.0 as usize][l],
                        );
                    }
                }
            }
            CpuOp::AndPred { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.pred_regs[dst.0 as usize][l] =
                            self.pred_regs[a.0 as usize][l] && self.pred_regs[b.0 as usize][l];
                    }
                }
            }
            CpuOp::SelpU32 { dst, t, f, pred } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = if self.pred_regs[pred.0 as usize][l] {
                            self.u32_regs[t.0 as usize][l]
                        } else {
                            self.u32_regs[f.0 as usize][l]
                        };
                    }
                }
            }
            CpuOp::SelpF32 { dst, t, f, pred } => {
                for l in 0..lanes {
                    if active[l] {
                        self.f32_regs[dst.0 as usize][l] = if self.pred_regs[pred.0 as usize][l] {
                            self.f32_regs[t.0 as usize][l]
                        } else {
                            self.f32_regs[f.0 as usize][l]
                        };
                    }
                }
            }
            CpuOp::ExitUnless { valid } => {
                for l in 0..lanes {
                    self.retired[l] |= active[l] && !self.pred_regs[valid.0 as usize][l];
                }
            }
            CpuOp::IfElse { pred, then_ops, else_ops } => {
                let mut then_active = [false; MAX_LANES];
                let mut else_active = [false; MAX_LANES];
                let mut any_then = false;
                let mut any_else = false;
                for l in 0..lanes {
                    if active[l] {
                        if self.pred_regs[pred.0 as usize][l] {
                            then_active[l] = true;
                            any_then = true;
                        } else {
                            else_active[l] = true;
                            any_else = true;
                        }
                    }
                }
                if any_then {
                    self.exec_ops(then_ops, &then_active, mem)?;
                }
                if any_else {
                    self.exec_ops(else_ops, &else_active, mem)?;
                }
            }
            CpuOp::ForU32 { iter_reg, init, limit, step, body_ops, .. } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[iter_reg.0 as usize][l] = self.u32_regs[init.0 as usize][l];
                    }
                }
                for iter_count in 0..=self.params.max_loop_iters {
                    let mut iter_active = [false; MAX_LANES];
                    let mut any = false;
                    for l in 0..lanes {
                        if active[l] && !self.retired[l]
                            && self.u32_regs[iter_reg.0 as usize][l]
                                < self.u32_regs[limit.0 as usize][l]
                        {
                            iter_active[l] = true;
                            any = true;
                        }
                    }
                    if !any {
                        break;
                    }
                    if iter_count == self.params.max_loop_iters {
                        return Err("for_loop_u32 exceeded max_loop_iters".to_string());
                    }
                    self.exec_ops(body_ops, &iter_active, mem)?;
                    for l in 0..lanes {
                        if iter_active[l] {
                            self.u32_regs[iter_reg.0 as usize][l] = self.u32_regs
                                [iter_reg.0 as usize][l]
                                .wrapping_add(self.u32_regs[step.0 as usize][l]);
                        }
                    }
                }
            }
            CpuOp::While { cond_ops, cond_pred, body_ops } => {
                for iter_count in 0..=self.params.max_loop_iters {
                    let mut testing = *active;
                    for l in 0..lanes {
                        testing[l] &= !self.retired[l];
                    }
                    if !testing.contains(&true) {
                        break;
                    }
                    self.exec_ops(cond_ops, &testing, mem)?;
                    let mut loop_active = [false; MAX_LANES];
                    let mut any = false;
                    for l in 0..lanes {
                        if testing[l] && !self.retired[l] && self.pred_regs[cond_pred.0 as usize][l] {
                            loop_active[l] = true;
                            any = true;
                        }
                    }
                    if !any {
                        break;
                    }
                    if iter_count == self.params.max_loop_iters {
                        return Err("while_loop exceeded max_loop_iters".to_string());
                    }
                    self.exec_ops(body_ops, &loop_active, mem)?;
                }
            }
            CpuOp::AddBaseU64 { dst, base, delta } => {
                for l in 0..lanes {
                    if active[l] {
                        let b = self.u64_regs[base.0 as usize][l];
                        let d = self.u64_regs[delta.0 as usize][l];
                        let tag = b & 0xFFFF_FFFF_0000_0000;
                        if tag == 0 || d >= (1u64 << 32) {
                            self.u64_regs[dst.0 as usize][l] = b.wrapping_add(d);
                        } else {
                            let new_off = (b & 0xFFFF_FFFF)
                                .checked_add(d)
                                .filter(|&o| o <= u64::from(u32::MAX))
                                .ok_or_else(|| {
                                    "add_base_u64 exceeded 32-bit buffer window".to_string()
                                })?;
                            self.u64_regs[dst.0 as usize][l] = tag | new_off;
                        }
                    }
                }
            }
            CpuOp::LdGlobalV4U32 { dst, base, byte_offset, .. } => {
                for l in 0..lanes {
                    if active[l] {
                        let (ord, off) = CpuExecMemory::decode_addr(
                            self.u64_regs[base.0 as usize][l],
                            self.u32_regs[byte_offset.0 as usize][l],
                        )?;
                        let bytes = mem.read_slice(ord, off, 16)?;
                        for (i, reg) in dst.iter().enumerate() {
                            let w = u32::from_le_bytes([
                                bytes[i * 4],
                                bytes[i * 4 + 1],
                                bytes[i * 4 + 2],
                                bytes[i * 4 + 3],
                            ]);
                            self.u32_regs[reg.0 as usize][l] = w;
                        }
                    }
                }
            }
            CpuOp::LdGlobalU8 { dst, base, byte_offset } => {
                for l in 0..lanes {
                    if active[l] {
                        let (ord, off) = CpuExecMemory::decode_addr(
                            self.u64_regs[base.0 as usize][l],
                            self.u32_regs[byte_offset.0 as usize][l],
                        )?;
                        let b = mem.read_slice(ord, off, 1)?;
                        self.u32_regs[dst.0 as usize][l] = u32::from(b[0]);
                    }
                }
            }
            CpuOp::LdGlobalU16Zext { dst, base, byte_offset } => {
                for l in 0..lanes {
                    if active[l] {
                        let (ord, off) = CpuExecMemory::decode_addr(
                            self.u64_regs[base.0 as usize][l],
                            self.u32_regs[byte_offset.0 as usize][l],
                        )?;
                        let b = mem.read_slice(ord, off, 2)?;
                        self.u32_regs[dst.0 as usize][l] =
                            u32::from(u16::from_le_bytes([b[0], b[1]]));
                    }
                }
            }
            CpuOp::LdGlobalU16 { dst, base, byte_offset } => {
                for l in 0..lanes {
                    if active[l] {
                        let (ord, off) = CpuExecMemory::decode_addr(
                            self.u64_regs[base.0 as usize][l],
                            self.u32_regs[byte_offset.0 as usize][l],
                        )?;
                        let b = mem.read_slice(ord, off, 2)?;
                        self.u16_regs[dst.0 as usize][l] = u16::from_le_bytes([b[0], b[1]]);
                    }
                }
            }
            CpuOp::StGlobalU8 { base, byte_offset, val } => {
                for l in 0..lanes {
                    if active[l] {
                        let (ord, off) = CpuExecMemory::decode_addr(
                            self.u64_regs[base.0 as usize][l],
                            self.u32_regs[byte_offset.0 as usize][l],
                        )?;
                        let byte = [self.u32_regs[val.0 as usize][l] as u8];
                        mem.write_slice(ord, off, &byte)?;
                    }
                }
            }
            CpuOp::StGlobalU16 { base, byte_offset, val } => {
                for l in 0..lanes {
                    if active[l] {
                        let (ord, off) = CpuExecMemory::decode_addr(
                            self.u64_regs[base.0 as usize][l],
                            self.u32_regs[byte_offset.0 as usize][l],
                        )?;
                        let bytes = self.u16_regs[val.0 as usize][l].to_le_bytes();
                        mem.write_slice(ord, off, &bytes)?;
                    }
                }
            }
            CpuOp::LdGlobalU32 { dst, base, byte_offset, .. } => {
                for l in 0..lanes {
                    if active[l] {
                        let (ord, off) = CpuExecMemory::decode_addr(
                            self.u64_regs[base.0 as usize][l],
                            self.u32_regs[byte_offset.0 as usize][l],
                        )?;
                        let b = mem.read_slice(ord, off, 4)?;
                        self.u32_regs[dst.0 as usize][l] = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    }
                }
            }
            CpuOp::StGlobalU32 { base, byte_offset, val } => {
                for l in 0..lanes {
                    if active[l] {
                        let (ord, off) = CpuExecMemory::decode_addr(
                            self.u64_regs[base.0 as usize][l],
                            self.u32_regs[byte_offset.0 as usize][l],
                        )?;
                        let bytes = self.u32_regs[val.0 as usize][l].to_le_bytes();
                        mem.write_slice(ord, off, &bytes)?;
                    }
                }
            }
            CpuOp::LdGlobalF32 { dst, base, byte_offset } => {
                for l in 0..lanes {
                    if active[l] {
                        let (ord, off) = CpuExecMemory::decode_addr(
                            self.u64_regs[base.0 as usize][l],
                            self.u32_regs[byte_offset.0 as usize][l],
                        )?;
                        let b = mem.read_slice(ord, off, 4)?;
                        self.f32_regs[dst.0 as usize][l] =
                            f32::from_bits(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                    }
                }
            }
            CpuOp::StGlobalF32 { base, byte_offset, val } => {
                for l in 0..lanes {
                    if active[l] {
                        let (ord, off) = CpuExecMemory::decode_addr(
                            self.u64_regs[base.0 as usize][l],
                            self.u32_regs[byte_offset.0 as usize][l],
                        )?;
                        let bytes = self.f32_regs[val.0 as usize][l].to_bits().to_le_bytes();
                        mem.write_slice(ord, off, &bytes)?;
                    }
                }
            }
            CpuOp::SharedAlloc { dst, offset_bytes, .. } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = *offset_bytes;
                    }
                }
            }
            CpuOp::LdSharedU16 { dst, smem_offset } => {
                for l in 0..lanes {
                    if active[l] {
                        let off = self.u32_regs[smem_offset.0 as usize][l] as usize;
                        if off + 2 > self.scratchpad.len() {
                            return Err(format!("out-of-bounds scratchpad u16 read at {off}"));
                        }
                        self.u16_regs[dst.0 as usize][l] = u16::from_le_bytes([
                            self.scratchpad[off],
                            self.scratchpad[off + 1],
                        ]);
                    }
                }
            }
            CpuOp::StSharedU16 { smem_offset, val } => {
                for l in 0..lanes {
                    if active[l] {
                        let off = self.u32_regs[smem_offset.0 as usize][l] as usize;
                        if off + 2 > self.scratchpad.len() {
                            return Err(format!("out-of-bounds scratchpad u16 write at {off}"));
                        }
                        let bytes = self.u16_regs[val.0 as usize][l].to_le_bytes();
                        self.scratchpad[off..off + 2].copy_from_slice(&bytes);
                    }
                }
            }
            CpuOp::LdSharedU32 { dst, smem_offset } => {
                for l in 0..lanes {
                    if active[l] {
                        let off = self.u32_regs[smem_offset.0 as usize][l] as usize;
                        if off + 4 > self.scratchpad.len() {
                            return Err(format!("out-of-bounds scratchpad read at {off}"));
                        }
                        self.u32_regs[dst.0 as usize][l] = u32::from_le_bytes([
                            self.scratchpad[off],
                            self.scratchpad[off + 1],
                            self.scratchpad[off + 2],
                            self.scratchpad[off + 3],
                        ]);
                    }
                }
            }
            CpuOp::StSharedU32 { smem_offset, val } => {
                for l in 0..lanes {
                    if active[l] {
                        let off = self.u32_regs[smem_offset.0 as usize][l] as usize;
                        if off + 4 > self.scratchpad.len() {
                            return Err(format!("out-of-bounds scratchpad write at {off}"));
                        }
                        let bytes = self.u32_regs[val.0 as usize][l].to_le_bytes();
                        self.scratchpad[off..off + 4].copy_from_slice(&bytes);
                    }
                }
            }
            CpuOp::LdSharedF32 { dst, smem_offset } => {
                for l in 0..lanes {
                    if active[l] {
                        let off = self.u32_regs[smem_offset.0 as usize][l] as usize;
                        if off + 4 > self.scratchpad.len() {
                            return Err(format!("out-of-bounds scratchpad read at {off}"));
                        }
                        self.f32_regs[dst.0 as usize][l] = f32::from_bits(u32::from_le_bytes([
                            self.scratchpad[off],
                            self.scratchpad[off + 1],
                            self.scratchpad[off + 2],
                            self.scratchpad[off + 3],
                        ]));
                    }
                }
            }
            CpuOp::StSharedF32 { smem_offset, val } => {
                for l in 0..lanes {
                    if active[l] {
                        let off = self.u32_regs[smem_offset.0 as usize][l] as usize;
                        if off + 4 > self.scratchpad.len() {
                            return Err(format!("out-of-bounds scratchpad write at {off}"));
                        }
                        let bytes = self.f32_regs[val.0 as usize][l].to_bits().to_le_bytes();
                        self.scratchpad[off..off + 4].copy_from_slice(&bytes);
                    }
                }
            }
            CpuOp::LoadAcquireU32 { dst, base, byte_offset, .. } => {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                for l in 0..lanes {
                    if active[l] {
                        let (ord, off) = CpuExecMemory::decode_addr(
                            self.u64_regs[base.0 as usize][l],
                            self.u32_regs[byte_offset.0 as usize][l],
                        )?;
                        let b = mem.read_slice(ord, off, 4)?;
                        self.u32_regs[dst.0 as usize][l] =
                            u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    }
                }
            }
            CpuOp::LdConstTableU32 { dst, name, values, idx } => {
                for l in 0..lanes {
                    if active[l] {
                        let i = self.u32_regs[idx.0 as usize][l] as usize;
                        self.u32_regs[dst.0 as usize][l] = *values.get(i).ok_or_else(|| {
                            format!("const_u32_table `{name}` index {i} out of bounds ({})", values.len())
                        })?;
                    }
                }
            }
            CpuOp::LoadAcquireU64 { dst, base, byte_offset, .. } => {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                for l in 0..lanes {
                    if active[l] {
                        let (ord, off) = CpuExecMemory::decode_addr(
                            self.u64_regs[base.0 as usize][l],
                            self.u32_regs[byte_offset.0 as usize][l],
                        )?;
                        let b = mem.read_slice(ord, off, 8)?;
                        self.u64_regs[dst.0 as usize][l] = u64::from_le_bytes([
                            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                        ]);
                    }
                }
            }
            CpuOp::StoreReleaseU64 { base, byte_offset, val, .. } => {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                for l in 0..lanes {
                    if active[l] {
                        let (ord, off) = CpuExecMemory::decode_addr(
                            self.u64_regs[base.0 as usize][l],
                            self.u32_regs[byte_offset.0 as usize][l],
                        )?;
                        let bytes = self.u64_regs[val.0 as usize][l].to_le_bytes();
                        mem.write_slice(ord, off, &bytes)?;
                    }
                }
            }
            CpuOp::AtomicRmwU32 { dst, op, base, byte_offset, val, cmp, .. } => {
                std::sync::atomic::fence(std::sync::atomic::Ordering::AcqRel);
                for l in 0..lanes {
                    if active[l] {
                        let (ord, off) = CpuExecMemory::decode_addr(
                            self.u64_regs[base.0 as usize][l],
                            self.u32_regs[byte_offset.0 as usize][l],
                        )?;
                        let b = mem.read_slice(ord, off, 4)?;
                        let old = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        let arg = self.u32_regs[val.0 as usize][l];
                        let new_val = match op {
                            AtomicRmw::AddU32 => old.wrapping_add(arg),
                            AtomicRmw::ExchU32 => arg,
                            AtomicRmw::CasU32 => {
                                let expected = self.u32_regs[cmp.expect("CasU32").0 as usize][l];
                                if old == expected { arg } else { old }
                            }
                            AtomicRmw::MaxU32 => old.max(arg),
                            AtomicRmw::MinU32 => old.min(arg),
                            AtomicRmw::MaxS32 => ((old as i32).max(arg as i32)) as u32,
                            AtomicRmw::MinS32 => ((old as i32).min(arg as i32)) as u32,
                        };
                        mem.write_slice(ord, off, &new_val.to_le_bytes())?;
                        self.u32_regs[dst.0 as usize][l] = old;
                    }
                }
            }
            CpuOp::Barrier { .. } | CpuOp::SubgroupBarrier { .. } => {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            }
            CpuOp::TidX { dst } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = self.params.tid_base + (l as u32);
                    }
                }
            }
            CpuOp::CtaIdX { dst } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = self.params.ctaid[0];
                    }
                }
            }
            CpuOp::CtaIdY { dst } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = self.params.ctaid[1];
                    }
                }
            }
            CpuOp::CtaIdZ { dst } => {
                for l in 0..lanes {
                    if active[l] {
                        self.u32_regs[dst.0 as usize][l] = self.params.ctaid[2];
                    }
                }
            }
            CpuOp::ShflBflyF32 { dst, val, offset } => {
                let src_vals = self.f32_regs[val.0 as usize];
                for l in 0..lanes {
                    if active[l] {
                        let peer = (l ^ (*offset as usize)) % lanes;
                        self.f32_regs[dst.0 as usize][l] = src_vals[peer];
                    }
                }
            }
            CpuOp::ShflIdxF32 { dst, val, src_lane } => {
                let src_vals = self.f32_regs[val.0 as usize];
                for l in 0..lanes {
                    if active[l] {
                        let peer = (self.u32_regs[src_lane.0 as usize][l] as usize) % lanes;
                        self.f32_regs[dst.0 as usize][l] = src_vals[peer];
                    }
                }
            }
            CpuOp::PackedDot { dst, a, b, acc, lowering } => {
                let sign_mode = lowering.sign_mode();
                for l in 0..lanes {
                    if active[l] {
                        let aw = self.u32_regs[a.0 as usize][l];
                        let bw = self.u32_regs[b.0 as usize][l];
                        let acc_v = self.s32_regs[acc.0 as usize][l];
                        let res = match lowering {
                            PackedDotLowering::SignBitSplit16Bit => {
                                // R4.1 Option A: exact sign-bit split u = (u & 0x7F) + 128*(u >> 7).
                                let mut sum_lo: i32 = 0;
                                let mut sum_hi: i32 = 0;
                                for pair in 0..2u32 {
                                    let mut pair_lo: i32 = 0;
                                    let mut pair_hi: i32 = 0;
                                    for j in 0..2u32 {
                                        let shift = 8 * (2 * pair + j);
                                        let u = ((aw >> shift) & 0xFF) as u8;
                                        let s = ((bw >> shift) & 0xFF) as i8 as i32;
                                        pair_lo += i32::from(u & 0x7F) * s;
                                        pair_hi += i32::from(u >> 7) * s;
                                    }
                                    debug_assert!(
                                        (i32::from(i16::MIN)..=i32::from(i16::MAX)).contains(&pair_lo)
                                            && (i32::from(i16::MIN)..=i32::from(i16::MAX))
                                                .contains(&pair_hi),
                                        "SignBitSplit16Bit pairwise sum must never saturate i16"
                                    );
                                    sum_lo = sum_lo.wrapping_add(pair_lo);
                                    sum_hi = sum_hi.wrapping_add(pair_hi);
                                }
                                acc_v.wrapping_add(sum_lo.wrapping_add(sum_hi.wrapping_shl(7)))
                            }
                            PackedDotLowering::Direct16BitPairwise { .. }
                            | PackedDotLowering::Direct32Bit { .. }
                            | PackedDotLowering::WidenedExact { .. } => {
                                let mut sum = acc_v;
                                for i in 0..4u32 {
                                    let ab = ((aw >> (8 * i)) & 0xFF) as u8;
                                    let bb = ((bw >> (8 * i)) & 0xFF) as u8;
                                    let (av, bv) = match sign_mode {
                                        PackedDotSignMode::SignedSigned => {
                                            (ab as i8 as i32, bb as i8 as i32)
                                        }
                                        PackedDotSignMode::UnsignedUnsigned => {
                                            (ab as i32, bb as i32)
                                        }
                                        PackedDotSignMode::MixedSignedness => {
                                            (ab as i32, bb as i8 as i32)
                                        }
                                    };
                                    sum = sum.wrapping_add(av.wrapping_mul(bv));
                                }
                                sum
                            }
                        };
                        self.s32_regs[dst.0 as usize][l] = res;
                    }
                }
            }
            CpuOp::ExecutionModeScope { body_ops, .. } => {
                self.exec_ops(body_ops, active, mem)?;
            }
            CpuOp::AddS32 { dst, a, b } => {
                for l in 0..lanes {
                    if active[l] {
                        self.s32_regs[dst.0 as usize][l] = self.s32_regs[a.0 as usize][l]
                            .wrapping_add(self.s32_regs[b.0 as usize][l]);
                    }
                }
            }
            CpuOp::PrefetchGlobal { .. } => {}
            CpuOp::QuantizeSubblockI8 {
                x_base,
                x_byte_off,
                input,
                group_elems,
                dst_q4,
                dst_scale,
                dst_x_sum,
            } => {
                if active.iter().take(lanes).any(|&a| a) {
                    let first_lane = active.iter().take(lanes).position(|&a| a).unwrap_or(0);
                    let (ord, off) = CpuExecMemory::decode_addr(
                        self.u64_regs[x_base.0 as usize][first_lane],
                        self.u32_regs[x_byte_off.0 as usize][first_lane],
                    )?;
                    let dtype_code = match input {
                        super::ir::ActivationInput::Symmetric(dtype) => dtype,
                        super::ir::ActivationInput::CpuQ8 { valid } => {
                            use seismic_lang::cpu::{F32Grid, code, scale_on};
                            let raw = mem.read_slice(ord, off, *valid as usize * 4)?;
                            let mut values = [0.0_f32; seismic_lang::cpu::CPU_Q8_GROUP as usize];
                            for (dst, bytes) in values.iter_mut().zip(raw.chunks_exact(4)) {
                                *dst = f32::from_le_bytes(bytes.try_into().expect("four bytes"));
                            }
                            let peak = values.iter().map(|v| v.abs().to_bits()).max().unwrap();
                            let peak = f32::from_bits(peak);
                            let d = if peak.is_finite() { scale_on::<F32Grid>(peak) } else { f32::NAN };
                            for l in 0..lanes {
                                if active[l] {
                                    self.f32_regs[dst_scale.0 as usize][l] = d;
                                    for (dst, xs) in dst_q4.iter().zip(values.chunks_exact(4)) {
                                        let word = u32::from_le_bytes(std::array::from_fn(|i| code(xs[i], d) as u8));
                                        self.u32_regs[dst.0 as usize][l] = word;
                                    }
                                }
                            }
                            return Ok(());
                        }
                    };
                    let n = *group_elems as usize;
                    let elem_bytes = if *dtype_code == 0 { 4 } else { 2 };
                    let raw = mem.read_slice(ord, off, n * elem_bytes)?;
                    let mut vals = vec![0.0f32; n];
                    let mut amax = 0.0f32;
                    for i in 0..n {
                        let v = match *dtype_code {
                            0 => {
                                let b = &raw[i * 4..i * 4 + 4];
                                f32::from_bits(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                            }
                            1 => {
                                let b = &raw[i * 2..i * 2 + 2];
                                f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
                            }
                            _ => {
                                let b = &raw[i * 2..i * 2 + 2];
                                f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)
                            }
                        };
                        amax = amax.max(v.abs());
                        vals[i] = v;
                    }
                    // For tiny finite subnormals (`0 < amax < 1e-30`), `127.0 / amax`
                    // overflows F32 to `+Inf`. Prescale both `x` and `amax` by exact
                    // `2^64` so `127.0 / (amax * 2^64)` stays finite and matches native C.
                    let pre_scale = if amax > 0.0 && amax < 1e-30f32 {
                        18_446_744_073_709_551_616.0f32 // 2^64 exact
                    } else {
                        1.0f32
                    };
                    let inv_scale = if amax > 0.0 {
                        127.0f32 / (amax * pre_scale)
                    } else {
                        0.0f32
                    };
                    let x_scale = amax * (1.0f32 / 127.0f32);
                    let mut q_sum = 0i32;
                    for (q_idx, dst_reg) in dst_q4.iter().enumerate() {
                        let mut word = 0u32;
                        for b_idx in 0..4usize {
                            let s = (vals[q_idx * 4 + b_idx] * pre_scale) * inv_scale;
                            let qi = (s.round_ties_even() as i32).clamp(-127, 127);
                            q_sum += qi;
                            word |= ((qi as i8 as u8) as u32) << (b_idx * 8);
                        }
                        for l in 0..lanes {
                            if active[l] {
                                self.u32_regs[dst_reg.0 as usize][l] = word;
                            }
                        }
                    }
                    let x_sum = x_scale * (q_sum as f32);
                    for l in 0..lanes {
                        if active[l] {
                            self.f32_regs[dst_scale.0 as usize][l] = x_scale;
                            if let Some(xs) = dst_x_sum {
                                self.f32_regs[xs.0 as usize][l] = x_sum;
                            }
                        }
                    }
                }
            }
            CpuOp::MmaZero { spec, acc } => {
                let tidx = acc.tile_index() as usize;
                match spec.acc {
                    MatrixElem::S32 => self.mma_s32_tiles[tidx].fill(0),
                    _ => self.mma_f32_tiles[tidx].fill(0.0),
                }
            }
            CpuOp::MmaStep { spec, a, b, acc } => {
                let tidx = acc.tile_index() as usize;
                let mr = acc.mr as usize;
                let nr_pad = acc.nr as usize;
                let spec_n = spec.n as usize;
                let spec_k = spec.k as usize;
                match (a, b) {
                    (
                        CpuMmaOperand::OpaqueFragment {
                            words: a_words, ..
                        },
                        CpuMmaOperand::OpaqueFragment {
                            words: b_words, ..
                        },
                    ) => {
                        for l in 0..lanes {
                            if !active[l] {
                                continue;
                            }
                            for (i, a_reg) in a_words.iter().enumerate() {
                                let aw = self.u32_regs[a_reg.0 as usize][l];
                                let bw = self.u32_regs[b_words[i % b_words.len()].0 as usize][l];
                                match (spec.a, spec.acc) {
                                    (MatrixElem::S8, MatrixElem::S32) => {
                                        self.mma_s32_tiles[tidx][l] =
                                            eval_dp4a_s32(aw, bw, self.mma_s32_tiles[tidx][l]);
                                    }
                                    (MatrixElem::F16, MatrixElem::F32) => {
                                        let a0 = f16_to_f32(aw as u16);
                                        let a1 = f16_to_f32((aw >> 16) as u16);
                                        let b0 = f16_to_f32(bw as u16);
                                        let b1 = f16_to_f32((bw >> 16) as u16);
                                        self.mma_f32_tiles[tidx][l] += a0 * b0 + a1 * b1;
                                    }
                                    (MatrixElem::BF16, MatrixElem::F32) => {
                                        let a0 = bf16_to_f32(aw as u16);
                                        let a1 = bf16_to_f32((aw >> 16) as u16);
                                        let b0 = bf16_to_f32(bw as u16);
                                        let b1 = bf16_to_f32((bw >> 16) as u16);
                                        self.mma_f32_tiles[tidx][l] += a0 * b0 + a1 * b1;
                                    }
                                    (MatrixElem::F32, MatrixElem::F32) => {
                                        self.mma_f32_tiles[tidx][l] +=
                                            f32::from_bits(aw) * f32::from_bits(bw);
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    _ => {
                        let read_elem = |op: &CpuMmaOperand,
                                         logical_r: usize,
                                         logical_c: usize,
                                         scratch: &[u8],
                                         mem: &CpuExecMemory|
                         -> Result<Option<(f32, i32)>, String> {
                            let elem_size = |dt: MatrixElem| -> usize {
                                match dt {
                                    MatrixElem::F32 | MatrixElem::S32 => 4,
                                    MatrixElem::F16 | MatrixElem::BF16 => 2,
                                    MatrixElem::S8 => 1,
                                    _ => 4,
                                }
                            };
                            let decode_bytes = |bytes: &[u8], dt: MatrixElem| -> (f32, i32) {
                                match dt {
                                    MatrixElem::F32 => {
                                        let v = f32::from_le_bytes([
                                            bytes[0], bytes[1], bytes[2], bytes[3],
                                        ]);
                                        (v, v as i32)
                                    }
                                    MatrixElem::F16 => {
                                        let v = f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
                                        (v, v as i32)
                                    }
                                    MatrixElem::BF16 => {
                                        let v =
                                            bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
                                        (v, v as i32)
                                    }
                                    MatrixElem::S8 => {
                                        let v = bytes[0] as i8 as i32;
                                        (v as f32, v)
                                    }
                                    _ => (0.0, 0),
                                }
                            };
                            match op {
                                CpuMmaOperand::SmemTile {
                                    offset,
                                    row_stride_bytes,
                                    transpose,
                                    elem_dtype,
                                } => {
                                    let (mem_r, mem_c) = if *transpose {
                                        (logical_c, logical_r)
                                    } else {
                                        (logical_r, logical_c)
                                    };
                                    let es = elem_size(*elem_dtype);
                                    let base = self.u32_regs[offset.0 as usize][0] as usize;
                                    let off = base + mem_r * (*row_stride_bytes as usize) + mem_c * es;
                                    if off + es > scratch.len() {
                                        return Err(format!(
                                            "out-of-bounds SmemTile read at {off}..{} (smem len {})",
                                            off + es,
                                            scratch.len()
                                        ));
                                    }
                                    Ok(Some(decode_bytes(&scratch[off..off + es], *elem_dtype)))
                                }
                                CpuMmaOperand::DeviceTensorTile {
                                    base,
                                    byte_offset,
                                    rows,
                                    cols,
                                    row_stride_elems,
                                    transpose,
                                    elem_dtype,
                                    ..
                                } => {
                                    let (mem_r, mem_c) = if *transpose {
                                        (logical_c, logical_r)
                                    } else {
                                        (logical_r, logical_c)
                                    };
                                    let max_r = self.u32_regs[rows.0 as usize][0] as usize;
                                    let max_c = self.u32_regs[cols.0 as usize][0] as usize;
                                    if mem_r >= max_r || mem_c >= max_c {
                                        return Ok(None);
                                    }
                                    let stride =
                                        self.u32_regs[row_stride_elems.0 as usize][0] as usize;
                                    let es = elem_size(*elem_dtype);
                                    let (ord, base_off) = CpuExecMemory::decode_addr_u64(
                                        self.u64_regs[base.0 as usize][0],
                                        self.u64_regs[byte_offset.0 as usize][0],
                                    )?;
                                    let off = base_off + (mem_r * stride + mem_c) * es;
                                    let bytes = mem.read_slice(ord, off, es)?;
                                    Ok(Some(decode_bytes(bytes, *elem_dtype)))
                                }
                                CpuMmaOperand::OpaqueFragment { .. } => {
                                    unreachable!("mixed operands rejected at emit time")
                                }
                            }
                        };

                        for r in 0..mr {
                            for c in 0..spec_n {
                                for kk in 0..spec_k {
                                    let Some((af, ai)) =
                                        read_elem(a, r, kk, &self.scratchpad, mem)?
                                    else {
                                        continue;
                                    };
                                    let Some((bf, bi)) =
                                        read_elem(b, kk, c, &self.scratchpad, mem)?
                                    else {
                                        continue;
                                    };
                                    match spec.acc {
                                        MatrixElem::S32 => {
                                            self.mma_s32_tiles[tidx][r * nr_pad + c] =
                                                self.mma_s32_tiles[tidx][r * nr_pad + c]
                                                    .wrapping_add(ai.wrapping_mul(bi));
                                        }
                                        _ => {
                                            self.mma_f32_tiles[tidx][r * nr_pad + c] = af.mul_add(
                                                bf,
                                                self.mma_f32_tiles[tidx][r * nr_pad + c],
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            CpuOp::MmaMapElementsF32 {
                spec,
                acc,
                row_var,
                col_var,
                val_var,
                out_var,
                body_ops,
            } => {
                let tidx = acc.tile_index() as usize;
                let mr = acc.mr as usize;
                let nr_pad = acc.nr as usize;
                let spec_n = spec.n as usize;
                for r in 0..mr {
                    let mut c = 0usize;
                    while c < spec_n {
                        let mut map_active = [false; MAX_LANES];
                        for l in 0..lanes {
                            if c + l < spec_n {
                                map_active[l] = true;
                                self.u32_regs[row_var.0 as usize][l] = r as u32;
                                self.u32_regs[col_var.0 as usize][l] = (c + l) as u32;
                                self.f32_regs[val_var.0 as usize][l] =
                                    self.mma_f32_tiles[tidx][r * nr_pad + c + l];
                            }
                        }
                        self.exec_ops(body_ops, &map_active, mem)?;
                        for l in 0..lanes {
                            if map_active[l] {
                                self.mma_f32_tiles[tidx][r * nr_pad + c + l] =
                                    self.f32_regs[out_var.0 as usize][l];
                            }
                        }
                        c += lanes;
                    }
                }
            }
            CpuOp::MmaStoreShared {
                spec,
                acc,
                smem_offset,
                row_stride_bytes,
            } => {
                let tidx = acc.tile_index() as usize;
                let base_off = self.u32_regs[smem_offset.0 as usize][0] as usize;
                let stride_b = self.u32_regs[row_stride_bytes.0 as usize][0] as usize;
                let mr = acc.mr as usize;
                let nr_pad = acc.nr as usize;
                let spec_n = spec.n as usize;
                for r in 0..mr {
                    for c in 0..spec_n {
                        let off = base_off + r * stride_b + c * 4;
                        if off + 4 > self.scratchpad.len() {
                            return Err(format!("out-of-bounds mma_store_shared at {off}"));
                        }
                        let bits = match spec.acc {
                            MatrixElem::S32 => self.mma_s32_tiles[tidx][r * nr_pad + c] as u32,
                            _ => self.mma_f32_tiles[tidx][r * nr_pad + c].to_bits(),
                        };
                        self.scratchpad[off..off + 4].copy_from_slice(&bits.to_le_bytes());
                    }
                }
            }
            CpuOp::MmaStoreGlobalMasked {
                spec,
                acc,
                dst_base,
                dst_byte_offset,
                row_stride_bytes,
                valid_m,
                valid_n,
            } => {
                let tidx = acc.tile_index() as usize;
                let vm = (self.u32_regs[valid_m.0 as usize][0] as usize).min(acc.mr as usize);
                let vn = (self.u32_regs[valid_n.0 as usize][0] as usize).min(spec.n as usize);
                if vm == 0 || vn == 0 {
                    return Ok(());
                }
                let stride_b = self.u64_regs[row_stride_bytes.0 as usize][0] as usize;
                let nr_pad = acc.nr as usize;
                let (ord, base_off) = CpuExecMemory::decode_addr(
                    self.u64_regs[dst_base.0 as usize][0],
                    self.u32_regs[dst_byte_offset.0 as usize][0],
                )?;
                for r in 0..vm {
                    for c in 0..vn {
                        let bits = match spec.acc {
                            MatrixElem::S32 => self.mma_s32_tiles[tidx][r * nr_pad + c] as u32,
                            _ => self.mma_f32_tiles[tidx][r * nr_pad + c].to_bits(),
                        };
                        mem.write_slice(
                            ord,
                            base_off + r * stride_b + c * 4,
                            &bits.to_le_bytes(),
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
}

// ===========================================================================
// Exact Scalar / Bitwise / IEEE-754 Reference Helpers
// ===========================================================================

fn eval_cmp<T: Ord>(op: SimtCmp, a: T, b: T) -> bool {
    match op {
        SimtCmp::Eq => a == b,
        SimtCmp::Ne => a != b,
        SimtCmp::Lt => a < b,
        SimtCmp::Le => a <= b,
        SimtCmp::Gt => a > b,
        SimtCmp::Ge => a >= b,
    }
}

fn eval_lop3(a: u32, b: u32, c: u32, imm_lut: u8) -> u32 {
    let mut out = 0u32;
    for bit_idx in 0..8u8 {
        if (imm_lut >> bit_idx) & 1 != 0 {
            let ma = if (bit_idx & 4) != 0 { a } else { !a };
            let mb = if (bit_idx & 2) != 0 { b } else { !b };
            let mc = if (bit_idx & 1) != 0 { c } else { !c };
            out |= ma & mb & mc;
        }
    }
    out
}

fn eval_prmt(a: u32, b: u32, selector: u32) -> u32 {
    let ab = a.to_le_bytes();
    let bb = b.to_le_bytes();
    let src = [ab[0], ab[1], ab[2], ab[3], bb[0], bb[1], bb[2], bb[3]];
    let mut dst = [0u8; 4];
    for (i, slot) in dst.iter_mut().enumerate() {
        let sel = ((selector >> (4 * i)) & 0xF) as usize;
        let byte = src[sel & 7];
        *slot = if (sel & 8) != 0 {
            if (byte & 0x80) != 0 { 0xFF } else { 0x00 }
        } else {
            byte
        };
    }
    u32::from_le_bytes(dst)
}

fn eval_dp4a_s32(a: u32, b: u32, acc: i32) -> i32 {
    let ab = a.to_le_bytes();
    let bb = b.to_le_bytes();
    let mut sum = acc;
    for i in 0..4 {
        sum = sum.wrapping_add(i32::from(ab[i] as i8) * i32::from(bb[i] as i8));
    }
    sum
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16
        let val = (mant as f32) * 2.0f32.powi(-24);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        let f32_bits = sign | 0x7F80_0000 | (mant << 13);
        return f32::from_bits(f32_bits);
    }
    let f32_exp = (exp + 127 - 15) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // Inf
    }
    if unbiased < -25 {
        return sign; // Underflow to signed zero
    }
    if unbiased < -14 {
        // Include the halfway binade at 2^-25. A carry can produce min-normal.
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) + 13;
        let halfway = 1u32 << (shift - 1);
        let rounded = full_mant + halfway - 1 + ((full_mant >> shift) & 1);
        return sign | (rounded >> shift) as u16;
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let round_bit = 1u32 << 12;
    let rounded = mant + round_bit - 1 + ((mant >> 13) & 1);
    if rounded >= 0x0080_0000 {
        sign | (h_exp + 0x0400)
    } else {
        sign | h_exp | ((rounded >> 13) as u16)
    }
}

#[test]
fn binary16_subnormal_midpoints_round_to_even_including_signed_zero_and_min_normal() {
    // Adjacent binary16 subnormals are 2^-24 apart. Their midpoints are
    // exactly representable in f32, including the last one below min-normal.
    for lo in 0..0x400u16 {
        let midpoint = (f32::from(2 * lo + 1) * f32::from_bits(0x3300_0000)).to_bits();
        for (bits, nearest) in [
            (midpoint - 1, lo),
            (midpoint, lo + (lo & 1)),
            (midpoint + 1, lo + 1),
        ] {
            for sign in [0u16, 0x8000] {
                let value = f32::from_bits(bits | (u32::from(sign) << 16));
                assert_eq!(f32_to_f16(value), sign | nearest, "bits {:x}", value.to_bits());
            }
        }
    }
}
