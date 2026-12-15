//! CPU SIMD code generation.
//!
//! [`CpuTarget`] carries packet width and independent instruction permissions.
//! [`CpuSimdEmitter`] builds one structured IR. The native compiler consumes
//! [`CpuSimdEmitter::try_finish_c_source`] and the interpreter checks semantics.

mod c_emit;
mod interp;
mod ir;
pub mod ordered;
mod probe;
mod target;

use std::cell::RefCell;

use seismic_operand::recipe::{ExecutionModeEdge, MatrixAtomSpec, MatrixElem, PackedDotSignMode};
use seismic_operand::DeviceSpec;

use crate::MmaFragRole;

use self::c_emit::{CRenderer, sanitize_c_ident};
use self::interp::SimdVm;
use self::ir::CpuState;

pub use self::c_emit::{CompiledCpuKernel, CpuGridKernelFn, CpuKernelFn, CpuThreadPool};
pub use self::interp::{CpuExecMemory, CpuExecParams};
pub use self::probe::CpuDeviceInfo;
pub use self::target::{CpuTarget, Int8ValueBounds, PackedDotLowering, PackedDotOverflowPolicy};

/// Maximum SIMD lane width supported by the in-process evaluator (512-bit / 32-bit = 16).
const MAX_LANES: usize = 16;

/// Target CPU SIMD / Matrix ISA.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CpuIsa {
    /// AArch64 128-bit NEON + SDOT/UDOT (`4` x 32-bit lanes).
    ArmNeonSdot,
    /// AArch64 512-bit SME2 (`16` x 32-bit lanes, `ZA` outer-product tiles).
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

    /// Derive [`CpuIsa`] directly from a single-owner [`DeviceSpec`]
    /// (`capabilities`, `limits`, `dialect_floor`) with zero vendor-name hardcoding.
    pub fn from_device_spec(spec: &DeviceSpec) -> Result<Self, String> {
        CpuTarget::from_device_spec(spec).map(|target| target.isa)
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
    pub spec: MatrixAtomSpec,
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
    elem_dtype: MatrixElem,
    words: Vec<CpuU32>,
}


/// Thin CPU SIMD / Matrix emitter implementing [`SimtBuilder`].
pub struct CpuSimdEmitter {
    state: RefCell<CpuState>,
}

impl CpuSimdEmitter {
    pub fn new(isa: CpuIsa, kernel_name: impl Into<String>) -> Self {
        Self::with_target(CpuTarget::from_isa(isa), kernel_name)
    }

    /// Construct a [`CpuSimdEmitter`] directly from a single-owner [`DeviceSpec`].
    pub fn from_device_spec(
        spec: &DeviceSpec,
        kernel_name: impl Into<String>,
    ) -> Result<Self, String> {
        let target = CpuTarget::from_device_spec(spec)?;
        Ok(Self::with_target(target, kernel_name))
    }

    /// Construct a [`CpuSimdEmitter`] from an explicit [`CpuTarget`].
    pub fn with_target(target: CpuTarget, kernel_name: impl Into<String>) -> Self {
        Self {
            state: RefCell::new(CpuState::new(target, kernel_name.into())),
        }
    }

    pub fn isa(&self) -> CpuIsa {
        self.state.borrow().isa
    }

    pub fn target(&self) -> CpuTarget {
        self.state.borrow().target.clone()
    }

    /// Configure the default overflow policy used by unbounded `SimtBuilder::dp4a_*` calls.
    pub fn set_dot_overflow_policy(&self, policy: PackedDotOverflowPolicy) {
        self.state.borrow_mut().target.default_dot_overflow_policy = policy;
    }

    /// Emit a packed 4×8-bit integer dot product with explicit static operand
    /// value bounds checked against [`seismic_operand::PackedDotSpec::is_intermediate_overflow_free`].
    pub fn dp4a_bounded_s32(
        &self,
        a: CpuU32,
        b: CpuU32,
        acc: CpuS32,
        sign_mode: PackedDotSignMode,
        a_bounds: Int8ValueBounds,
        b_bounds: Int8ValueBounds,
        policy: PackedDotOverflowPolicy,
    ) -> Result<CpuS32, String> {
        let mut s = self.state.borrow_mut();
        let lowering = s
            .target
            .select_packed_dot_lowering(sign_mode, a_bounds, b_bounds, policy)?;
        let dst = s.fresh_s32();
        s.push_op(ir::CpuOp::PackedDot {
            dst,
            a,
            b,
            acc,
            lowering,
        });
        Ok(dst)
    }

    /// Emit a structured stateful execution-mode region (`ldtilecfg`/`tilerelease`
    /// for [`seismic_operand::ExecutionModeKind::TileConfig`], or `smstart`/`smstop`
    /// for [`seismic_operand::ExecutionModeKind::StreamingMatrix`]).
    ///
    /// Fails closed if `edge` is illegal for the target architecture, nested inside
    /// a loop, or nested inside another execution-mode scope.
    pub fn with_execution_mode_scope<F, T>(
        &self,
        edge: ExecutionModeEdge,
        body: F,
    ) -> Result<T, String>
    where
        F: FnOnce(&Self) -> Result<T, String>,
    {
        {
            let mut s = self.state.borrow_mut();
            s.target.validate_mode_edge(edge)?;
            if s.loop_depth > 0 {
                return Err(format!(
                    "stateful execution mode {:?} cannot be entered inside a loop (loop_depth={})",
                    edge.kind, s.loop_depth
                ));
            }
            if let Some(active) = s.active_mode_edge {
                return Err(format!(
                    "cannot nest execution mode {:?} inside active mode {:?}",
                    edge.kind, active.kind
                ));
            }
            s.active_mode_edge = Some(edge);
            s.active_mode_uses_za = false;
            s.block_stack.push(Vec::new());
        }
        let result = body(self);
        let mut s = self.state.borrow_mut();
        s.active_mode_edge = None;
        let uses_za = s.active_mode_uses_za;
        s.active_mode_uses_za = false;
        let body_ops = s
            .block_stack
            .pop()
            .expect("execution mode scope block stack");
        match result {
            Ok(val) => {
                s.has_explicit_mode_scope = true;
                s.push_op_raw(ir::CpuOp::ExecutionModeScope {
                    edge,
                    uses_za,
                    body_ops,
                });
                Ok(val)
            }
            Err(e) => Err(e),
        }
    }

    /// Sanitized C11 symbol name for the emitted kernel entry point.
    pub fn c_entry_name(&self) -> String {
        sanitize_c_ident(&self.state.borrow().kernel_name)
    }

    /// Legacy pseudo-assembly renderer was removed; native compilation consumes
    /// [`Self::try_finish_c_source`].
    pub fn try_finish(&self) -> Result<String, String> {
        let s = self.state.borrow();
        s.verifier.finish()?;
        Err(format!(
            "no assembly renderer for {} (use try_finish_c_source)",
            s.target.target_str()
        ))
    }

    /// Render the structured SIMD IR to self-contained C11 + SIMD source
    /// (`arm_neon.h` / `immintrin.h` capability-gated by `CpuTarget` and
    /// compiler ISA macros) exposing the standard [`CpuKernelFn`] C ABI.
    pub fn try_finish_c_source(&self) -> Result<String, String> {
        let s = self.state.borrow();
        s.verifier.finish()?;
        let mut renderer = CRenderer::new(&s.target);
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
    /// (`self.target().simd_lanes`), strict memory bounds checking, and
    /// real signed/unsigned atomic and SWAR semantics.
    pub fn execute(
        &self,
        mem: &mut CpuExecMemory,
        params: &CpuExecParams,
    ) -> Result<(), String> {
        let lanes = self.target().simd_lanes as usize;
        self.execute_active(mem, params, lanes)
    }

    /// Execute the emitted SIMD kernel in-process with the first `active_lanes`
    /// lanes active (clamped to `self.target().simd_lanes`). Use this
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
