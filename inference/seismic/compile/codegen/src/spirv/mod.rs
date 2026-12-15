//! Vulkan SPIR-V 1.5 / 1.6 emitter for Vulkan 1.2 / 1.3.
//!
//! Implements [`SimtBuilder`] directly against enabled device capabilities and
//! SPIR-V binary instructions:
//! - `SPV_KHR_physical_storage_buffer` (`PhysicalStorageBuffer64`): 64-bit BDA
//!   base pointers hoisted in Push Constants (`Uniform`/SGPR) + 32-bit
//!   inner-loop offsets (avoiding SSBO bounds-check VGPR bloat and 64-bit
//!   inner-loop pointer increments).
//! - `SPV_KHR_maximal_reconvergence` (`MaximallyReconvergesKHR`) +
//!   `VK_EXT_subgroup_size_control` metadata (`Wave32` via
//!   `KernelMeta::required_subgroup_size`).
//! - 128-bit coalesced `uvec4` loads (`ld_global_v4_u32` with `Aligned 16`),
//!   packed `f16vec2` FMA (`GLSL.std.450 Fma`), `(a & b) | c` SWAR dequantization,
//!   and `OpGroupNonUniformShuffleXor` / `OpGroupNonUniformShuffle`.
//! - `SPV_KHR_cooperative_matrix` (`OpTypeCooperativeMatrixKHR`,
//!   `OpCooperativeMatrixLoadKHR`, `OpCooperativeMatrixMulAddKHR`,
//!   `OpCooperativeMatrixStoreKHR`) — fail-closed `Err` when disabled or when
//!   SM120-only `NvFp4` / `cvt_e2m1x2_f16x2` / `cp.async` is requested.
//! - 64-bit `Int64Atomics` `OpAtomicLoad` / `OpAtomicStore` with
//!   `Acquire`/`Release` on `Device`/`Workgroup` scope, and fail-closed `Err`
//!   on `MemScope::System` (Vulkan non-parked boundary rule).
//! - Signed `OpAtomicSMax` / `OpAtomicSMin` for `AtomicRmw::{MaxS32, MinS32}`.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use seismic_lang::reference_math::ReferenceRecipe;
use crate::lower::reference::WordFunctions;

use seismic_operand::recipe::{
    FloatControlCapabilities, FloatControlsIndependence, FloatDenormMode, FloatRoundingMode,
    FloatWidthControlCapabilities, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
    MatrixLayoutTransparency, MatrixScaleSupport, PackedDotSignMode,
};
use seismic_operand::{DeviceSpec, DialectVersionFloor};

use crate::verify::{EmissionVerifier, RegClass, Uniformity, ValueKey, VerifyError};
use crate::{
    AtomicRmw, DirectLaunchAbi, ExecScope, KernelMeta, MemDomain, MemOrder, MemScope, MmaFragRole,
    MmaOperand, MmaScaleOperand, SimtBuilder, SimtCmp, StorageCoherence, Window16B,
};

mod binary;
mod emitter;
mod operands;
mod target;

#[cfg(test)]
mod tests;

use binary::*;
pub use binary::{SPIRV_MAGIC, SPIRV_VERSION_1_5, SPIRV_VERSION_1_6};
pub use emitter::{
    PairIndexDomain, ParticipantHalfPair, ParticipantWordMapping, SpirvEmitter, SpirvMmaAcc,
    SpirvMmaFrag, SpirvModule, WholeWordPairProof,
};
pub use operands::*;
pub use target::{SpirvCapFlags, SpirvTarget};
