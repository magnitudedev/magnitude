//! Thin CUDA PTX floor emitter (`sm_86` Ampere + `sm_120` Blackwell).
//!
//! Implements [`SimtBuilder`] directly against verified floor-ISA PTX
//! instructions:
//! - `.maxntid` + `.minnctapersm` occupancy directives (never blind `.maxnreg`).
//! - Hoisted 64-bit base pointers (`%rd`) + 32-bit inner-loop byte offsets (`%r`)
//!   combined via `mad.wide.u32` (or `[%rd + imm]` for constant offsets) so inner
//!   K loops emit zero 64-bit pointer increments (`add.u64` is emitted only by
//!   `add_base_u64` for outer >4 GiB window rebasing).
//! - 128-bit streaming loads (`ld.global.v4.nc.L1::no_allocate.L2::256B.u32`),
//!   32-bit `.shared` loads/stores, `cp.async.cg.shared.global`, `ldmatrix`.
//! - `lop3.b32`, `prmt.b32`, `fma.rn.f16x2`, `fma.rn.bf16x2`, and SM120-only
//!   `cvt.rn.f16x2.e2m1x2` + `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X`
//!   (both fail-closed `Err` on `sm_86`).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fmt;

use seismic_operand::recipe::{
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixScaleFormat, MatrixScaleSupport,
};
use seismic_operand::{DeviceSpec, DialectVersionFloor};

use crate::verify::{EmissionVerifier, PdlPhase, RegClass, Uniformity, ValueKey, VerifyError};
use crate::{
    AtomicRmw, DirectLaunchAbi, ExecScope, KernelMeta, MemDomain, MemOrder, MemScope, MmaFragRole,
    MmaOperand, MmaScaleOperand, ScaleVecMode, SimtBuilder, SimtCmp, StorageCoherence, Window16B,
};

mod abi;
mod builder;
mod collectives;
mod control;
mod conversion;
mod emitter;
mod float;
mod integer;
mod matrix;
mod memory;
mod mma;
mod mma_load;
mod mma_output;
mod occupancy;
mod pdl;
mod registers;
mod state;
mod subgroup;
mod target;
mod tma;
mod wgmma;

pub use abi::{
    validate_separate_rounding, PtxModule, PtxParam, PtxSignature, CUDA_MAX_PARAM_BYTES,
};
pub use matrix::{validate_matrix_atom, PtxMmaAcc, PtxMmaFrag};
pub use mma_output::sm70_m8n8k4_store_coord;
pub use registers::{PtxBF16x2, PtxF16x2, PtxF32, PtxPred, PtxS32, PtxU16, PtxU32, PtxU64};
pub use target::{PtxArch, PtxArchConstraint, PtxInstReq, PtxTarget, PTX_MIN_SM_FLOOR};
pub use wgmma::{
    encode_wgmma_smem_desc, PtxWgmmaAcc, PtxWgmmaImmScale, PtxWgmmaLayout, PtxWgmmaOperandA,
    PtxWgmmaScaleD, PtxWgmmaSmemLayout, PtxWgmmaSwizzle, PtxWgmmaSwizzleWidth,
};

use abi::PtxAbi;
use integer::cmp_str;
use matrix::validate_block_scale_selectors;

struct PtxState<'d> {
    target: PtxTarget<'d>,
    requires_arch_suffix: bool,
    min_ptx_version: (u8, u8),
    abi: PtxAbi,
    kernel_name: String,
    meta: Option<KernelMeta>,
    buf_coherence: HashMap<usize, StorageCoherence>,
    u64_buf_ordinal: Vec<Option<usize>>,
    u64_coherence: Vec<StorageCoherence>,
    tma_ordinals: Vec<usize>,
    shared_decls: Vec<(String, u32, u32, u32)>,
    uses_setmaxnreg: bool,
    u16_cnt: u32,
    u32_cnt: u32,
    s32_cnt: u32,
    u64_cnt: u32,
    f32_cnt: u32,
    f16x2_cnt: u32,
    bf16x2_cnt: u32,
    pred_cnt: u32,
    b8_cnt: u32,
    label_cnt: u32,
    const_u32s: HashMap<u32, u32>,
    const_u32_tables: std::collections::BTreeMap<String, Vec<u32>>,
    evict_first_policy: Option<PtxU64>,
    evict_last_policy: Option<PtxU64>,
    exact_math: bool,
    prolog: String,
    body: String,
    indent: usize,
    verifier: EmissionVerifier,
    pdl_phase: PdlPhase,
    pdl_independent_bufs: HashSet<usize>,
    explicit_pdl_wait_emitted: bool,
    explicit_pdl_launch_emitted: bool,
}

/// Thin CUDA PTX emitter implementing [`SimtBuilder`].
pub struct PtxEmitter<'d> {
    state: RefCell<PtxState<'d>>,
}

#[cfg(test)]
mod tests;
