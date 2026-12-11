//! Thin CPU SIMD / Matrix floor emitter (`ArmNeonSdot`, `ArmSme2`, `X86Avx512Vnni`).
//!
//! Implements [`SimtBuilder`] with genuine native SIMD lane width
//! (`native_simd_lanes() == 4` on 128-bit NEON, `16` on 512-bit SME2 and
//! AVX-512 VNNI) — never scalar thread-loop emulation.
//!
//! Single-authority design:
//! - Every `SimtBuilder` call builds a single structured [`CpuOp`] SIMD IR.
//! - [`CpuSimdEmitter::finish`] renders that IR to exact target floor-ISA
//!   assembly (`sdot`/`smmla`/`ld1`/`ldar`/`stlr` on NEON;
//!   `fmopa`/`bfmopa`/`smopa`/`luti4`/`ld1w`/`ldar`/`stlr` on SME2;
//!   `vpdpbusd`/`vfmadd231ps`/`vpternlogd`/`vmovdqu32`/`mfence` on AVX-512 VNNI).
//! - [`CpuSimdEmitter::execute`] evaluates the exact same structured SIMD IR
//!   in-process across all `native_simd_lanes()` lanes with strict memory
//!   bounds checking, real 64-bit acquire/release atomics, and signed
//!   `MaxS32`/`MinS32` semantics.
//! - GPU-only ops (`cp_async_*`, `ldmatrix_x4`, `cvt_e2m1x2_f16x2`) have no
//!   representation in `CpuOp` and fail closed (`Err`) at emit time.


mod asm;
mod c_emit;
mod interp;
mod ir;
mod probe;

use std::cell::RefCell;

use seismic_operand::{MmaElem, MmaSpec};

use crate::MmaFragRole;

use self::asm::AsmRenderer;
use self::c_emit::{CRenderer, sanitize_c_ident};
use self::interp::SimdVm;
use self::ir::CpuState;

pub use self::c_emit::{CompiledCpuKernel, CpuGridKernelFn, CpuKernelFn, CpuThreadPool};
pub use self::interp::{CpuExecMemory, CpuExecParams};
pub use self::probe::CpuDeviceInfo;

/// Maximum SIMD lane width supported by the in-process evaluator (512-bit / 32-bit = 16).
const MAX_LANES: usize = 16;

/// Target CPU SIMD / Matrix ISA.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CpuIsa {
    /// AArch64 128-bit NEON + SDOT/SMMLA (`4` x 32-bit lanes).
    ArmNeonSdot,
    /// AArch64 512-bit SME2 (`16` x 32-bit lanes, `ZA` outer-product tiles, `luti4`).
    ArmSme2,
    /// x86-64 512-bit AVX-512 VNNI (`16` x 32-bit lanes, `zmm`, `vpdpbusd`, `vpternlogd`).
    X86Avx512Vnni,
}

impl CpuIsa {
    /// Native 32-bit SIMD lane width (`4` on NEON, `16` on SME2 and AVX-512 VNNI).
    pub const fn native_simd_lanes(self) -> u32 {
        match self {
            Self::ArmNeonSdot => 4,
            Self::ArmSme2 | Self::X86Avx512Vnni => 16,
        }
    }

    /// Vector register width in bits (`128` on NEON, `512` on SME2 and AVX-512 VNNI).
    pub const fn vector_bits(self) -> u32 {
        self.native_simd_lanes() * 32
    }

    pub const fn target_str(self) -> &'static str {
        match self {
            Self::ArmNeonSdot => "aarch64-neon-sdot",
            Self::ArmSme2 => "aarch64-sme2",
            Self::X86Avx512Vnni => "x86_64-avx512-vnni",
        }
    }

    pub const fn is_aarch64(self) -> bool {
        matches!(self, Self::ArmNeonSdot | Self::ArmSme2)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CpuU16(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CpuU32(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CpuS32(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CpuU64(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CpuF32(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CpuF16x2(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CpuBF16x2(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CpuPred(pub u32);

/// Genuine 2D register-tiled CPU matrix accumulator (`mr` rows × `nr_vecs` SIMD vectors).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuMmaAcc {
    pub spec: MmaSpec,
    pub tile_id: u32,
    /// Number of logical rows held simultaneously in the tile (`spec.m`).
    pub mr: u32,
    /// Number of SIMD vectors per row (`spec.n.max(lanes).div_ceil(lanes)`).
    pub nr_vecs: u32,
    /// Padded logical column width (`nr_vecs * lanes`, always `>= spec.n`).
    pub nr: u32,
    /// Hardware SME2 ZA tile index (`tile_id % 4`) when targeting `CpuIsa::ArmSme2`.
    pub za_tile: u8,
}

impl CpuMmaAcc {
    fn tile_index(&self) -> u32 {
        self.tile_id
    }

    fn total_elems(&self) -> usize {
        (self.mr as usize) * (self.nr as usize)
    }
}


/// Opaque role-typed CPU SIMD register fragment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuMmaFrag {
    role: MmaFragRole,
    elem_dtype: MmaElem,
    words: Vec<CpuU32>,
}


/// Thin CPU SIMD / Matrix emitter implementing [`SimtBuilder`].
pub struct CpuSimdEmitter {
    state: RefCell<CpuState>,
}

impl CpuSimdEmitter {
    pub fn new(isa: CpuIsa, kernel_name: impl Into<String>) -> Self {
        Self {
            state: RefCell::new(CpuState::new(isa, kernel_name.into())),
        }
    }

    pub fn isa(&self) -> CpuIsa {
        self.state.borrow().isa
    }

    /// Sanitized C11 symbol name for the emitted kernel entry point.
    pub fn c_entry_name(&self) -> String {
        sanitize_c_ident(&self.state.borrow().kernel_name)
    }

    /// Verify and render the structured SIMD IR to target floor-ISA assembly.
    pub fn try_finish(&self) -> Result<String, String> {
        let s = self.state.borrow();
        s.verifier.finish()?;
        let mut renderer = AsmRenderer::new(s.isa, &s.const_u32s);
        Ok(renderer.render_module(&s))
    }

    /// Render the structured SIMD IR to target floor-ISA assembly.
    pub fn finish(&self) -> String {
        self.try_finish()
            .unwrap_or_else(|e| panic!("CpuSimdEmitter::finish invariant violation: {e}"))
    }

    /// Render the structured SIMD IR to self-contained C11 + SIMD source
    /// (`arm_neon.h` / `immintrin.h` guarded by `#ifdef __aarch64__` /
    /// `#ifdef __AVX512F__`) exposing the standard [`CpuKernelFn`] C ABI.
    pub fn try_finish_c_source(&self) -> Result<String, String> {
        let s = self.state.borrow();
        s.verifier.finish()?;
        let mut renderer = CRenderer::new(s.isa);
        renderer.render_module(&s)
    }

    /// Render the structured SIMD IR to self-contained C11 + SIMD source,
    /// panicking if C11 emission fails an invariant (use
    /// [`Self::try_finish_c_source`] for fallible callers).
    pub fn finish_c_source(&self) -> String {
        self.try_finish_c_source()
            .unwrap_or_else(|e| panic!("seismic C11 emit failed: {e}"))
    }

    /// Compile the emitted C11 + SIMD kernel to a native shared library with
    /// the system C compiler (`cc -std=c11 -O3 -march=native -shared`) and load
    /// its [`CpuKernelFn`] and [`CpuGridKernelFn`] entry points via `dlopen` / `dlsym`.
    pub fn compile_native(&self) -> Result<CompiledCpuKernel, String> {
        let entry_name = self.c_entry_name();
        let isa = self.isa();
        let c_source = self.try_finish_c_source()?;
        CompiledCpuKernel::compile_from_c_source(isa, entry_name, c_source)
    }

    /// Like [`Self::compile_native`], backed by the process-wide content-addressed
    /// single-flight cache so identical kernels compile at most once.
    pub fn compile_native_cached(&self) -> Result<std::sync::Arc<CompiledCpuKernel>, String> {
        let entry_name = self.c_entry_name();
        let isa = self.isa();
        let c_source = self.try_finish_c_source()?;
        CompiledCpuKernel::compile_from_c_source_cached(isa, entry_name, c_source)
    }

    /// Execute the emitted SIMD kernel in-process with native SIMD lane width
    /// (`self.isa().native_simd_lanes()`), strict memory bounds checking, and
    /// real signed/unsigned atomic and SWAR semantics.
    pub fn execute(
        &self,
        mem: &mut CpuExecMemory,
        params: &CpuExecParams,
    ) -> Result<(), String> {
        let lanes = self.isa().native_simd_lanes() as usize;
        self.execute_active(mem, params, lanes)
    }

    /// Execute the emitted SIMD kernel in-process with the first `active_lanes`
    /// lanes active (clamped to `self.isa().native_simd_lanes()`). Use this
    /// when a scheduled CTA has `block_x < native_simd_lanes()` (e.g. `block = [1, 1, 1]`).
    pub fn execute_active(
        &self,
        mem: &mut CpuExecMemory,
        params: &CpuExecParams,
        active_lanes: usize,
    ) -> Result<(), String> {
        let s = self.state.borrow();
        s.verifier.finish()?;
        let mut vm = SimdVm::new(&s, params);
        let root_ops = &s.block_stack[0];
        let mut active = [false; MAX_LANES];
        for lane in active.iter_mut().take(active_lanes.min(vm.lanes)) {
            *lane = true;
        }
        vm.exec_ops(root_ops, &active, mem)
    }
}
