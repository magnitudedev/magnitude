//! Thin Apple Metal 3.2 / 4.0 MSL floor emitter (`msl`).
//!
//! Implements [`SimtBuilder`] directly against verified Apple Silicon floor
//! primitives:
//! - Standard `uint4` 128-bit coalesced device loads (`ld_global_v4_u32`) over
//!   hoisted `device [const] uint8_t*` base pointers + 32-bit `uint` inner-loop
//!   byte offsets (zero 64-bit pointer increments inside inner K loops).
//! - Packed `half2` / `bfloat2` FMA (`fma(a, b, c)`) and portable
//!   `(val & mask) | magic` SWAR dequantization (`0x64006400` / `0x54005400` /
//!   `0x43004300`).
//! - `simd_shuffle_xor` / `simd_shuffle` subgroup reductions (zero threadgroup
//!   memory for `M = 1` decode).
//! - Opaque `MmaAcc`:
//!   - [`MslVersion::Metal3_2`]: `simdgroup_matrix<float, 8, 8>` via
//!     `simdgroup_multiply_accumulate`.
//!   - [`MslVersion::Metal4_0`]: Apple10 NAX `mpp::tensor_ops::matmul2d`.
//!   - **Forbids** undocumented `air.*` / `__metal_simdgroup_async_copy_2d`
//!     intrinsics (broken in Metal 4).
//! - Real 64-bit `volatile` (`coherent(device)` for `MemScope::Device`,
//!   `coherent(system)` for `MemScope::System`) device `ulong` load +
//!   `atomic_thread_fence(..., memory_order_seq_cst, ...)` (acquire) and
//!   `atomic_thread_fence` + `volatile` device `ulong` store (release) — MSL 3.2
//!   `<metal_atomic>` only supports `atomic_ulong` in
//!   `atomic_min_explicit`/`atomic_max_explicit`, not
//!   `atomic_load_explicit`/`atomic_store_explicit` — paired with
//!   `coherent(device)` / `coherent(system)` buffer qualification under
//!   `#pragma METAL internals : enable`, `static_cast<thread_scope>(3)` for
//!   `MemScope::System` (Metal AIR system scope 3), strong-CAS retry loop on
//!   `AtomicRmw::CasU32`, and signed `atomic_fetch_max_explicit` /
//!   `atomic_fetch_min_explicit` on `device atomic_int*`.
//! - Fail-closed `Err(...)` for CUDA-only `cp_async_*`, `cvt_e2m1x2_f16x2`, and
//!   `dp4a_s32` (zero silent fallback).
//! - `16,384`-byte page alignment helpers for zero-copy UMA `MTLBuffer`s.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write as _};

use seismic_operand::{MmaElem, MmaSpec};

use crate::verify::{EmissionVerifier, RegClass, Uniformity, ValueKey, VerifyError};
use crate::{
    AtomicRmw, DirectLaunchAbi, ExecScope, KernelMeta, MemDomain, MemOrder, MemScope, MmaOperand,
    MmaScaleOperand, SimtBuilder, SimtCmp, StorageCoherence, Window16B,
};

/// Apple Silicon UMA page alignment requirement (16 KiB) for zero-copy `MTLBuffer`s.
pub const METAL_UMA_PAGE_ALIGN_BYTES: usize = 16_384;

/// Apple Silicon maximum threadgroup memory per threadgroup (32 KiB).
pub const METAL_MAX_THREADGROUP_MEMORY_BYTES: u32 = 32_768;

/// Apple Silicon maximum `[[buffer(N)]]` argument table slots (`0..=30`).
pub const METAL_MAX_BUFFER_SLOTS: usize = 31;

/// Round `bytes` up to the nearest [`METAL_UMA_PAGE_ALIGN_BYTES`] (16,384-byte) boundary.
#[must_use]
pub const fn align_up_uma_page(bytes: usize) -> usize {
    let rem = bytes % METAL_UMA_PAGE_ALIGN_BYTES;
    if rem == 0 {
        bytes
    } else {
        bytes + (METAL_UMA_PAGE_ALIGN_BYTES - rem)
    }
}

/// Return `true` iff `addr_or_size` is aligned to [`METAL_UMA_PAGE_ALIGN_BYTES`] (16,384 bytes).
#[must_use]
pub const fn is_uma_page_aligned(addr_or_size: usize) -> bool {
    addr_or_size % METAL_UMA_PAGE_ALIGN_BYTES == 0
}

/// Validate that a zero-copy UMA `MTLBuffer` base address and byte length are both
/// aligned to [`METAL_UMA_PAGE_ALIGN_BYTES`] (16,384 bytes).
pub fn check_uma_page_aligned(addr: usize, bytes: usize) -> Result<(), String> {
    if !is_uma_page_aligned(addr) {
        return Err(format!(
            "Metal zero-copy UMA buffer address 0x{addr:x} is not {METAL_UMA_PAGE_ALIGN_BYTES}-byte page aligned"
        ));
    }
    if bytes == 0 || !is_uma_page_aligned(bytes) {
        return Err(format!(
            "Metal zero-copy UMA buffer length {bytes} is not a non-zero multiple of {METAL_UMA_PAGE_ALIGN_BYTES} bytes"
        ));
    }
    Ok(())
}

/// Target Metal Shading Language version (`Metal3_1 < Metal3_2 < Metal4_0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MslVersion {
    /// Metal 3.1 (macOS 14 / Apple7–9 baseline: 32-wide simdgroup, `simdgroup_matrix` 8×8, BF16).
    Metal3_1,
    /// Metal 3.2 (`coherent(system)` / `#pragma METAL internals : enable`, `simdgroup_matrix<float, 8, 8>`).
    Metal3_2,
    /// Metal 4.0 (Apple10 NAX `mpp::tensor_ops::matmul2d`).
    Metal4_0,
}

/// Declarative Metal feature requirements for monotonic header/version derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MslFeature {
    SimdgroupMatrix8x8,
    BFloat16,
    MetalInternalsCoherent,
    NaxMatmul2d,
}

impl MslFeature {
    pub const fn min_version(self) -> MslVersion {
        match self {
            Self::SimdgroupMatrix8x8 | Self::BFloat16 => MslVersion::Metal3_1,
            Self::MetalInternalsCoherent => MslVersion::Metal3_2,
            Self::NaxMatmul2d => MslVersion::Metal4_0,
        }
    }
}

impl MslVersion {
    pub const fn std_flag(self) -> &'static str {
        match self {
            Self::Metal3_1 => "-std=metal3.1",
            Self::Metal3_2 => "-std=metal3.2",
            Self::Metal4_0 => "-std=metal4.0",
        }
    }

    pub const fn version_str(self) -> &'static str {
        match self {
            Self::Metal3_1 => "metal3.1",
            Self::Metal3_2 => "metal3.2",
            Self::Metal4_0 => "metal4.0",
        }
    }
}

/// Sealed MSL register handles (`.0` is private; formatted strictly via `Display`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MslU16(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MslU32(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MslS32(u32);

/// 64-bit value in MSL: either a hoisted `device [const] uint8_t*` buffer pointer
/// (preserving Metal's address-space pointer rules) or a scalar `ulong`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MslU64 {
    /// Direct reference to kernel parameter `buf_{ordinal}` (function-wide scope).
    Buf(usize),
    /// Rebased device pointer `ptr_{id}` derived from `buf_{buf_ordinal}`.
    Ptr { id: u32, buf_ordinal: usize },
    /// Scalar 64-bit unsigned integer `u64_{id}`.
    Scalar(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MslF32(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MslF16x2(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MslBF16x2(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MslPred(u32);

impl fmt::Display for MslU16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "u16_{}", self.0)
    }
}
impl fmt::Display for MslU32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "u32_{}", self.0)
    }
}
impl fmt::Display for MslS32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "s32_{}", self.0)
    }
}
impl fmt::Display for MslF32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "f32_{}", self.0)
    }
}
impl fmt::Display for MslF16x2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "h2_{}", self.0)
    }
}
impl fmt::Display for MslBF16x2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bf2_{}", self.0)
    }
}
impl fmt::Display for MslPred {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pred_{}", self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NaxAddrSpace {
    Threadgroup,
    Device,
}

impl NaxAddrSpace {
    const fn msl_str(self) -> &'static str {
        match self {
            Self::Threadgroup => "threadgroup",
            Self::Device => "device",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NaxTensorExtents {
    /// Compile-time static extents `metal::extents<int32_t, d0, d1>` (including padded SMEM tiles).
    Static { d0: u32, d1: u32 },
    /// Runtime dynamic extents `metal::dextents<int32_t, 2>` (for `DeviceTensorTile`).
    Dynamic,
}

#[derive(Clone, Copy, Debug)]
struct NaxDescDecl {
    id: u32,
    spec: MmaSpec,
    a_trans: bool,
    b_trans: bool,
    a_space: NaxAddrSpace,
    b_space: NaxAddrSpace,
    a_extents: NaxTensorExtents,
    b_extents: NaxTensorExtents,
    simdgroups: u32,
    finalized: bool,
}

/// Opaque Metal MMA accumulator handle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MslMmaAcc {
    /// Metal 3.2 `simdgroup_matrix<float, 8, 8>`.
    Simdgroup8x8 { spec: MmaSpec, id: u32 },
    /// Metal 4.0 Apple10 NAX `mpp::tensor_ops::matmul2d` cooperative destination tensor.
    NaxMatmul2d { spec: MmaSpec, id: u32 },
}

/// Opaque Metal MMA fragment handle (unconstructible via raw register slices;
/// Metal 3.2 `simdgroup_matrix` and Metal 4.0 NAX consume `SmemTile` or
/// `DeviceTensorTile` operands directly).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MslMmaFrag {
    _private: (),
}

struct MslState {
    version: MslVersion,
    abi: DirectLaunchAbi,
    kernel_name: String,
    meta: Option<KernelMeta>,
    buf_written: HashSet<usize>,
    buf_coherent: HashSet<usize>,
    buf_coherence: HashMap<usize, StorageCoherence>,
    scalar_coherence: HashMap<u32, StorageCoherence>,
    ptr_coherence: HashMap<u32, StorageCoherence>,
    uses_metal_internals: bool,
    uses_e2m1_f32_lut: bool,
    uses_e2m1_f16_lut: bool,
    uses_tid_x: bool,
    uses_ctaid: bool,
    uses_simd_lane: bool,
    uses_simdgroup_id: bool,
    uses_nax_headers: bool,
    smem_total_bytes: u32,
    shared_decls: Vec<(String, u32, u32)>,
    nax_descs: Vec<NaxDescDecl>,
    u16_cnt: u32,
    u32_cnt: u32,
    s32_cnt: u32,
    u64_cnt: u32,
    ptr_cnt: u32,
    f32_cnt: u32,
    f16x2_cnt: u32,
    bf16x2_cnt: u32,
    pred_cnt: u32,
    mma_cnt: u32,
    tmp_cnt: u32,
    const_u32s: HashMap<u32, u32>,
    const_u32_tables: std::collections::BTreeMap<String, Vec<u32>>,
    /// Reused per-simdgroup threadgroup staging buffer `(base_offset, per_sg_bytes)`
    /// for Metal 3.2 `simdgroup_matrix` masked boundary-tail stores.
    mma_epilogue_stage: Option<(MslU32, u32)>,
    /// Device pointers defined inside nested control-flow blocks (`indent > 1`),
    /// hoisted to function scope in `try_finish` once `buf_written` / `buf_coherent`
    /// qualifiers are finalized.
    hoisted_ptrs: Vec<(u32, usize)>,
    prolog: String,
    body: String,
    indent: usize,
    exact_math: bool,
    required_version: MslVersion,
    verifier: EmissionVerifier,
}

impl MslState {
    fn new(version: MslVersion, kernel_name: String, abi: DirectLaunchAbi) -> Self {
        Self {
            version,
            abi,
            kernel_name,
            meta: None,
            buf_written: HashSet::new(),
            buf_coherent: HashSet::new(),
            buf_coherence: HashMap::new(),
            scalar_coherence: HashMap::new(),
            ptr_coherence: HashMap::new(),
            uses_metal_internals: false,
            uses_e2m1_f32_lut: false,
            uses_e2m1_f16_lut: false,
            uses_tid_x: false,
            uses_ctaid: false,
            uses_simd_lane: false,
            uses_simdgroup_id: false,
            uses_nax_headers: false,
            smem_total_bytes: 0,
            shared_decls: Vec::new(),
            nax_descs: Vec::new(),
            u16_cnt: 0,
            u32_cnt: 0,
            s32_cnt: 0,
            u64_cnt: 0,
            ptr_cnt: 0,
            f32_cnt: 0,
            f16x2_cnt: 0,
            bf16x2_cnt: 0,
            pred_cnt: 0,
            mma_cnt: 0,
            tmp_cnt: 0,
            const_u32s: HashMap::new(),
            const_u32_tables: std::collections::BTreeMap::new(),
            mma_epilogue_stage: None,
            hoisted_ptrs: Vec::new(),
            prolog: String::with_capacity(512),
            body: String::with_capacity(4096),
            indent: 1,
            exact_math: false,
            required_version: MslVersion::Metal3_1,
            verifier: EmissionVerifier::new_strict(),
        }
    }

    fn require_feature(&mut self, feature: MslFeature, op: &'static str) {
        let min_v = feature.min_version();
        if self.version < min_v {
            self.verifier.record_error(VerifyError::UnsupportedIsa {
                target: self.version.version_str().to_string(),
                required: min_v.version_str().to_string(),
                op,
            });
            return;
        }
        if min_v > self.required_version {
            self.required_version = min_v;
        }
        match feature {
            MslFeature::MetalInternalsCoherent => self.uses_metal_internals = true,
            MslFeature::NaxMatmul2d => self.uses_nax_headers = true,
            MslFeature::SimdgroupMatrix8x8 | MslFeature::BFloat16 => {}
        }
    }

    fn buf_ordinal(base: MslU64) -> Option<usize> {
        match base {
            MslU64::Buf(ord) | MslU64::Ptr { buf_ordinal: ord, .. } => Some(ord),
            MslU64::Scalar(_) => None,
        }
    }

    fn mark_buf_written(&mut self, base: MslU64) {
        if let Some(ord) = Self::buf_ordinal(base) {
            self.buf_written.insert(ord);
        }
    }

    fn mark_buf_for_scope(&mut self, scope: MemScope, base: MslU64) {
        self.mark_buf_written(base);
        match scope {
            MemScope::Subgroup | MemScope::Workgroup => {}
            MemScope::Device => {
                if let Some(ord) = Self::buf_ordinal(base) {
                    self.buf_coherent.insert(ord);
                }
                // `coherent(device)` atomics are legal on Metal 3.1+; only
                // `coherent(system)` / `MemScope::System` require Metal 3.2.
                self.uses_metal_internals = true;
            }
            MemScope::System => {
                if let Some(ord) = Self::buf_ordinal(base) {
                    self.promote_buf_coherence(ord, StorageCoherence::HostVisible);
                }
                self.require_feature(MslFeature::MetalInternalsCoherent, "MemScope::System");
            }
        }
    }

    fn atomic_scope_msl(scope: MemScope) -> (&'static str, &'static str) {
        match scope {
            MemScope::Subgroup => ("thread_scope_simdgroup", "device"),
            MemScope::Workgroup => ("thread_scope_threadgroup", "device"),
            MemScope::Device => ("thread_scope_device", "coherent(device) device"),
            // Metal AIR system memory scope (scope 3), matching `streaming/control.h`.
            MemScope::System => ("static_cast<thread_scope>(3)", "coherent(system) device"),
        }
    }

    fn fresh_u16(&mut self) -> MslU16 {
        let id = self.u16_cnt;
        self.u16_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::U16, id), Uniformity::Workgroup);
        MslU16(id)
    }

    fn fresh_u32(&mut self) -> MslU32 {
        let id = self.u32_cnt;
        self.u32_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::U32, id), Uniformity::Workgroup);
        MslU32(id)
    }

    fn fresh_s32(&mut self) -> MslS32 {
        let id = self.s32_cnt;
        self.s32_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::S32, id), Uniformity::Workgroup);
        MslS32(id)
    }

    fn fresh_u64_scalar(&mut self) -> MslU64 {
        let id = self.u64_cnt;
        self.u64_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::U64, id), Uniformity::Workgroup);
        MslU64::Scalar(id)
    }

    fn fresh_ptr(&mut self, buf_ordinal: usize) -> MslU64 {
        let id = self.ptr_cnt;
        self.ptr_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::U64, id), Uniformity::Workgroup);
        MslU64::Ptr { id, buf_ordinal }
    }

    fn fresh_f32(&mut self) -> MslF32 {
        let id = self.f32_cnt;
        self.f32_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::F32, id), Uniformity::Workgroup);
        MslF32(id)
    }

    fn fresh_f16x2(&mut self) -> MslF16x2 {
        let id = self.f16x2_cnt;
        self.f16x2_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::F16x2, id), Uniformity::Workgroup);
        MslF16x2(id)
    }

    fn fresh_bf16x2(&mut self) -> MslBF16x2 {
        let id = self.bf16x2_cnt;
        self.bf16x2_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::BF16x2, id), Uniformity::Workgroup);
        MslBF16x2(id)
    }

    fn fresh_pred(&mut self) -> MslPred {
        let id = self.pred_cnt;
        self.pred_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::Pred, id), Uniformity::Workgroup);
        MslPred(id)
    }

    fn fresh_mma(&mut self) -> u32 {
        let id = self.mma_cnt;
        self.mma_cnt += 1;
        id
    }

    fn fresh_tmp(&mut self) -> u32 {
        let id = self.tmp_cnt;
        self.tmp_cnt += 1;
        id
    }

    fn emit(&mut self, line: &str) {
        for _ in 0..self.indent {
            self.body.push_str("    ");
        }
        self.body.push_str(line);
        self.body.push('\n');
    }

    fn emit_prolog(&mut self, line: &str) {
        self.prolog.push_str("    ");
        self.prolog.push_str(line);
        self.prolog.push('\n');
    }

    fn promote_buf_coherence(&mut self, ord: usize, coherence: StorageCoherence) {
        let entry = self
            .buf_coherence
            .entry(ord)
            .or_insert(StorageCoherence::DeviceLocal);
        *entry = entry.merge(coherence);
        if entry.is_system_coherent() {
            self.require_feature(MslFeature::MetalInternalsCoherent, "coherent(system)");
        }
    }

    fn base_coherence(&self, base: MslU64) -> StorageCoherence {
        match base {
            MslU64::Buf(ord) => self
                .buf_coherence
                .get(&ord)
                .copied()
                .unwrap_or(StorageCoherence::DeviceLocal),
            MslU64::Ptr {
                id,
                buf_ordinal: ord,
            } => {
                let bc = self
                    .buf_coherence
                    .get(&ord)
                    .copied()
                    .unwrap_or(StorageCoherence::DeviceLocal);
                let pc = self
                    .ptr_coherence
                    .get(&id)
                    .copied()
                    .unwrap_or(StorageCoherence::DeviceLocal);
                bc.merge(pc)
            }
            MslU64::Scalar(id) => self
                .scalar_coherence
                .get(&id)
                .copied()
                .unwrap_or(StorageCoherence::DeviceLocal),
        }
    }

    fn global_load_qual(&mut self, base: MslU64) -> &'static str {
        match self.base_coherence(base) {
            StorageCoherence::DeviceLocal => "device const",
            StorageCoherence::HostVisible => {
                self.require_feature(
                    MslFeature::MetalInternalsCoherent,
                    "HostVisible coherent(system) load",
                );
                "const coherent(system) device"
            }
            StorageCoherence::Awaited => {
                self.require_feature(
                    MslFeature::MetalInternalsCoherent,
                    "Awaited coherent(system) load",
                );
                "const volatile coherent(system) device"
            }
        }
    }

    fn global_store_qual(&mut self, base: MslU64) -> &'static str {
        match self.base_coherence(base) {
            StorageCoherence::DeviceLocal => "device",
            StorageCoherence::HostVisible => {
                self.require_feature(
                    MslFeature::MetalInternalsCoherent,
                    "HostVisible coherent(system) store",
                );
                "coherent(system) device"
            }
            StorageCoherence::Awaited => {
                self.require_feature(
                    MslFeature::MetalInternalsCoherent,
                    "Awaited coherent(system) store",
                );
                "volatile coherent(system) device"
            }
        }
    }

    fn buf_ptr_qual(&self, ord: usize) -> &'static str {
        match self
            .buf_coherence
            .get(&ord)
            .copied()
            .unwrap_or(StorageCoherence::DeviceLocal)
        {
            StorageCoherence::Awaited => "coherent(system) device uint8_t*",
            StorageCoherence::HostVisible => {
                if self.buf_written.contains(&ord) {
                    "coherent(system) device uint8_t*"
                } else {
                    "coherent(system) device const uint8_t*"
                }
            }
            StorageCoherence::DeviceLocal => {
                if self.buf_coherent.contains(&ord) {
                    "coherent(device) device uint8_t*"
                } else if self.buf_written.contains(&ord) {
                    "device uint8_t*"
                } else {
                    "device const uint8_t*"
                }
            }
        }
    }

    fn emit_ssa(&mut self, ty: &str, zero: &str, name: &str, expr: &str, is_const: bool) {
        if self.indent > 1 {
            // Hoist declarations out of nested C++/MSL `{ ... }` blocks so every
            // SimtBuilder SSA register has function-wide lexical scope (matching
            // PTX, SPIR-V, and CPU backends).
            self.emit_prolog(&format!("{ty} {name} = {zero};"));
            self.emit(&format!("{name} = {expr};"));
        } else if is_const {
            self.emit(&format!("const {ty} {name} = {expr};"));
        } else {
            self.emit(&format!("{ty} {name} = {expr};"));
        }
    }

    fn emit_u16(&mut self, dst: MslU16, expr: &str) {
        let name = format!("u16_{}", dst.0);
        self.emit_ssa("ushort", "0u", &name, expr, true);
    }

    fn emit_u32(&mut self, dst: MslU32, expr: &str) {
        let name = format!("u32_{}", dst.0);
        self.emit_ssa("uint", "0u", &name, expr, true);
    }

    fn emit_u32_mut(&mut self, dst: MslU32, expr: &str) {
        let name = format!("u32_{}", dst.0);
        self.emit_ssa("uint", "0u", &name, expr, false);
    }

    fn emit_s32(&mut self, dst: MslS32, expr: &str) {
        let name = format!("s32_{}", dst.0);
        self.emit_ssa("int", "0", &name, expr, true);
    }

    fn emit_u64(&mut self, id: u32, expr: &str) {
        let name = format!("u64_{id}");
        self.emit_ssa("ulong", "0ul", &name, expr, true);
    }

    fn emit_u64_mut(&mut self, id: u32, expr: &str) {
        let name = format!("u64_{id}");
        self.emit_ssa("ulong", "0ul", &name, expr, false);
    }

    fn emit_ptr(&mut self, id: u32, buf_ordinal: usize, expr: &str) {
        if self.indent > 1 {
            self.hoisted_ptrs.push((id, buf_ordinal));
            self.emit(&format!("ptr_{id} = {expr};"));
        } else {
            self.emit(&format!("auto ptr_{id} = {expr};"));
        }
    }

    fn emit_f32(&mut self, dst: MslF32, expr: &str) {
        let name = format!("f32_{}", dst.0);
        self.emit_ssa("float", "0.0f", &name, expr, true);
    }

    fn emit_f32_mut(&mut self, dst: MslF32, expr: &str) {
        let name = format!("f32_{}", dst.0);
        self.emit_ssa("float", "0.0f", &name, expr, false);
    }

    fn emit_f16x2(&mut self, dst: MslF16x2, expr: &str) {
        let name = format!("h2_{}", dst.0);
        self.emit_ssa("half2", "as_type<half2>(0u)", &name, expr, true);
    }

    fn emit_f16x2_mut(&mut self, dst: MslF16x2, expr: &str) {
        let name = format!("h2_{}", dst.0);
        self.emit_ssa("half2", "as_type<half2>(0u)", &name, expr, false);
    }

    fn emit_bf16x2(&mut self, dst: MslBF16x2, expr: &str) {
        let name = format!("bf2_{}", dst.0);
        self.emit_ssa("bfloat2", "as_type<bfloat2>(0u)", &name, expr, true);
    }

    fn emit_pred(&mut self, dst: MslPred, expr: &str) {
        let name = format!("pred_{}", dst.0);
        self.emit_ssa("bool", "false", &name, expr, true);
    }

    fn base_expr(&self, base: MslU64) -> String {
        match base {
            MslU64::Buf(ord) => format!("buf_{ord}"),
            MslU64::Ptr { id, .. } => format!("ptr_{id}"),
            MslU64::Scalar(id) => format!("u64_{id}"),
        }
    }

    fn global_byte_ptr_expr(&self, base: MslU64, byte_offset: MslU32) -> String {
        let b = self.base_expr(base);
        if let Some(&0) = self.const_u32s.get(&byte_offset.0) {
            b
        } else {
            format!("({b} + u32_{})", byte_offset.0)
        }
    }

    fn global_byte_ptr_u64_expr(&self, base: MslU64, byte_offset: MslU64) -> String {
        format!("({} + {})", self.base_expr(base), self.base_expr(byte_offset))
    }

    fn smem_byte_ptr_expr(&self, smem_offset: MslU32) -> String {
        if let Some(&0) = self.const_u32s.get(&smem_offset.0) {
            "smem_arena".to_string()
        } else {
            format!("(smem_arena + u32_{})", smem_offset.0)
        }
    }

    fn alloc_smem_bytes(&mut self, name: &str, align: u32, bytes: u32) -> u32 {
        let align = align.max(16);
        let rem = self.smem_total_bytes % align;
        let base_off = if rem == 0 {
            self.smem_total_bytes
        } else {
            self.smem_total_bytes + (align - rem)
        };
        let alloc_bytes = bytes.max(16);
        self.smem_total_bytes = base_off + alloc_bytes;
        self.shared_decls
            .push((name.to_string(), base_off, alloc_bytes));
        base_off
    }
}

/// Thin Apple Metal 3.2 / 4.0 MSL emitter implementing [`SimtBuilder`].
pub struct MslEmitter {
    state: RefCell<MslState>,
}

impl MslEmitter {
    pub fn new(
        version: MslVersion,
        kernel_name: impl Into<String>,
        abi: DirectLaunchAbi,
    ) -> Self {
        Self {
            state: RefCell::new(MslState::new(version, kernel_name.into(), abi)),
        }
    }

    pub fn version(&self) -> MslVersion {
        self.state.borrow().version
    }

    pub fn abi(&self) -> DirectLaunchAbi {
        self.state.borrow().abi
    }

    /// Assemble the complete Metal Shading Language source module, failing closed
    /// when Apple Silicon threadgroup-memory (`32 KiB`) or `[[buffer(...)]]`
    /// slot (`31`) hardware ABI ceilings are exceeded.
    pub fn try_finish(&self) -> Result<String, String> {
        let s = self.state.borrow();
        s.verifier.finish()?;
        if let Some(meta) = s.meta {
            if meta.block_threads > 1024 {
                return Err(format!(
                    "Metal kernel `{}` block_threads ({}) exceeds Apple Silicon 1024-thread ceiling",
                    s.kernel_name, meta.block_threads
                ));
            }
        }
        if s.smem_total_bytes > METAL_MAX_THREADGROUP_MEMORY_BYTES {
            return Err(format!(
                "Metal kernel `{}` threadgroup memory {}B exceeds Apple Silicon {}B (32 KiB) ceiling",
                s.kernel_name, s.smem_total_bytes, METAL_MAX_THREADGROUP_MEMORY_BYTES
            ));
        }
        let DirectLaunchAbi {
            buffer_count,
            word_count,
        } = s.abi;
        let total_buffer_slots = buffer_count + usize::from(word_count > 0);
        if total_buffer_slots > METAL_MAX_BUFFER_SLOTS {
            return Err(format!(
                "Metal kernel `{}` requires {total_buffer_slots} [[buffer(...)]] slots, exceeding Apple Silicon {METAL_MAX_BUFFER_SLOTS}-slot ABI ceiling",
                s.kernel_name
            ));
        }

        let mut out = String::with_capacity(s.prolog.len() + s.body.len() + 1024);

        let _ = writeln!(out, "// Seismic Metal floor emitter ({})", s.version.version_str());
        let _ = writeln!(out, "#include <metal_stdlib>");
        let _ = writeln!(out, "#include <metal_simdgroup_matrix>");
        let _ = writeln!(out, "#include <metal_atomic>");
        if s.uses_nax_headers || s.version == MslVersion::Metal4_0 {
            let _ = writeln!(out, "#include <metal_tensor>");
            let _ = writeln!(
                out,
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>"
            );
        }
        if s.uses_metal_internals {
            let _ = writeln!(out, "#pragma METAL internals : enable");
        }
        let _ = writeln!(out, "using namespace metal;\n");
        if s.uses_e2m1_f32_lut {
            let _ = writeln!(
                out,
                "constant float seismic_e2m1_f32_lut[16] = {{ 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f }};\n"
            );
        }
        if s.uses_e2m1_f16_lut {
            let _ = writeln!(
                out,
                "constant half seismic_e2m1_f16_lut[16] = {{ 0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h, -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h }};\n"
            );
        }
        for (name, values) in &s.const_u32_tables {
            let _ = write!(out, "constant uint32_t {name}[{}] = {{", values.len());
            for (i, &v) in values.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "0x{v:08X}u");
            }
            let _ = writeln!(out, "}};\n");
        }

        if let Some(meta) = s.meta {
            if meta.block_threads > 0 {
                let _ = writeln!(
                    out,
                    "[[max_total_threads_per_threadgroup({})]]",
                    meta.block_threads
                );
            }
        }

        let _ = writeln!(out, "kernel void {}(", s.kernel_name);

        let mut arg_lines: Vec<String> = Vec::new();
        for ord in 0..buffer_count {
            let qual = s.buf_ptr_qual(ord);
            arg_lines.push(format!("    {qual} buf_{ord} [[buffer({ord})]]"));
        }
        if word_count > 0 {
            arg_lines.push(format!(
                "    constant const ulong* seismic_words [[buffer({buffer_count})]]"
            ));
        }
        if s.uses_tid_x {
            arg_lines.push("    uint tid_x [[thread_index_in_threadgroup]]".to_string());
        }
        if s.uses_ctaid {
            arg_lines.push("    uint3 tgid [[threadgroup_position_in_grid]]".to_string());
        }
        if s.uses_simd_lane {
            arg_lines.push("    uint simd_lane [[thread_index_in_simdgroup]]".to_string());
        }
        if s.uses_simdgroup_id {
            arg_lines.push("    uint simd_id [[simdgroup_index_in_threadgroup]]".to_string());
        }

        for (i, line) in arg_lines.iter().enumerate() {
            let comma = if i + 1 < arg_lines.len() { "," } else { "" };
            let _ = writeln!(out, "{line}{comma}");
        }
        let _ = writeln!(out, ") {{");

        if s.smem_total_bytes > 0 {
            for (name, off, bytes) in &s.shared_decls {
                let _ = writeln!(out, "    // shared \"{name}\": offset={off}B, size={bytes}B");
            }
            let _ = writeln!(
                out,
                "    alignas(16) threadgroup uint8_t smem_arena[{}];",
                s.smem_total_bytes
            );
        }

        for decl in &s.nax_descs {
            let a_ty = msl_elem_type(decl.spec.a).expect("validated NAX A elem");
            let b_ty = msl_elem_type(decl.spec.b).expect("validated NAX B elem");
            let (m, n, k) = (decl.spec.m, decl.spec.n, decl.spec.k);
            let a_space = decl.a_space.msl_str();
            let b_space = decl.b_space.msl_str();
            let id = decl.id;
            match decl.a_extents {
                NaxTensorExtents::Dynamic => {
                    let _ = writeln!(out, "    using nax_ta_ext_{id} = metal::dextents<int32_t, 2>;");
                }
                NaxTensorExtents::Static { d0, d1 } => {
                    let _ = writeln!(
                        out,
                        "    using nax_ta_ext_{id} = metal::extents<int32_t, {d0}, {d1}>;"
                    );
                }
            }
            match decl.b_extents {
                NaxTensorExtents::Dynamic => {
                    let _ = writeln!(out, "    using nax_tb_ext_{id} = metal::dextents<int32_t, 2>;");
                }
                NaxTensorExtents::Static { d0, d1 } => {
                    let _ = writeln!(
                        out,
                        "    using nax_tb_ext_{id} = metal::extents<int32_t, {d0}, {d1}>;"
                    );
                }
            }
            let _ = writeln!(
                out,
                "    using nax_ta_t_{id} = metal::tensor<{a_space} {a_ty}, nax_ta_ext_{id}, metal::tensor_inline>;"
            );
            let _ = writeln!(
                out,
                "    using nax_tb_t_{id} = metal::tensor<{b_space} {b_ty}, nax_tb_ext_{id}, metal::tensor_inline>;"
            );
            let _ = writeln!(
                out,
                "    constexpr auto nax_desc_{id} = mpp::tensor_ops::matmul2d_descriptor({m}, {n}, {k}, {}, {}, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);",
                decl.a_trans, decl.b_trans
            );
            let _ = writeln!(
                out,
                "    mpp::tensor_ops::matmul2d<nax_desc_{id}, metal::execution_simdgroups<{}>> nax_op_{id};",
                decl.simdgroups
            );
        }
        for &(id, ord) in &s.hoisted_ptrs {
            let qual = s.buf_ptr_qual(ord);
            let _ = writeln!(out, "    {qual} ptr_{id} = nullptr;");
        }
        if !s.prolog.is_empty() {
            out.push_str(&s.prolog);
        }
        out.push_str(&s.body);
        let _ = writeln!(out, "}}");
        Ok(out)
    }

    /// Assemble the complete Metal Shading Language source module, panicking if
    /// Apple Silicon threadgroup-memory or `[[buffer(...)]]` ABI ceilings are exceeded.
    pub fn finish(&self) -> String {
        self.try_finish()
            .unwrap_or_else(|e| panic!("MslEmitter::finish failed: {e}"))
    }

}

fn cmp_op_str(op: SimtCmp) -> &'static str {
    match op {
        SimtCmp::Eq => "==",
        SimtCmp::Ne => "!=",
        SimtCmp::Lt => "<",
        SimtCmp::Le => "<=",
        SimtCmp::Gt => ">",
        SimtCmp::Ge => ">=",
    }
}

fn format_f32_lit(v: f32) -> String {
    if v.is_infinite() {
        return if v.is_sign_negative() {
            "(-INFINITY)".to_string()
        } else {
            "INFINITY".to_string()
        };
    }
    if v.is_nan() {
        return format!("as_type<float>(0x{:08X}u)", v.to_bits());
    }
    if v == 0.0 && v.is_sign_positive() {
        return "0.0f".to_string();
    }
    if v == 1.0 {
        return "1.0f".to_string();
    }
    if v == -1.0 {
        return "(-1.0f)".to_string();
    }
    if v == 2.0 {
        return "2.0f".to_string();
    }
    format!("as_type<float>(0x{:08X}u)", v.to_bits())
}

fn format_s32_lit(v: i32) -> String {
    if v == i32::MIN {
        "(-2147483647 - 1)".to_string()
    } else if v < 0 {
        format!("({v})")
    } else {
        format!("{v}")
    }
}

fn msl_elem_bytes(elem: MmaElem) -> Result<u32, String> {
    match elem {
        MmaElem::S8 => Ok(1),
        MmaElem::F16 | MmaElem::BF16 => Ok(2),
        MmaElem::F32 | MmaElem::S32 => Ok(4),
        other => Err(format!("unsupported Metal MMA element type {other:?}")),
    }
}

fn msl_elem_type(elem: MmaElem) -> Result<&'static str, String> {
    match elem {
        MmaElem::F16 => Ok("half"),
        MmaElem::BF16 => Ok("bfloat"),
        MmaElem::S8 => Ok("int8_t"),
        MmaElem::F32 => Ok("float"),
        MmaElem::S32 => Ok("int32_t"),
        other => Err(format!(
            "unsupported Metal MMA element type {other:?}"
        )),
    }
}

fn validate_mma_spec(version: MslVersion, spec: MmaSpec) -> Result<(), String> {
    if spec.block_scaled {
        return Err(format!(
            "block-scaled MMA ({spec:?}) is unsupported on Metal ({})",
            version.version_str()
        ));
    }
    match version {
        MslVersion::Metal3_1 | MslVersion::Metal3_2 => match (spec.m, spec.n, spec.k, spec.a, spec.b, spec.acc) {
            (8, 8, 8, MmaElem::F16, MmaElem::F16, MmaElem::F32)
            | (8, 8, 8, MmaElem::BF16, MmaElem::BF16, MmaElem::F32)
            | (8, 8, 8, MmaElem::F32, MmaElem::F32, MmaElem::F32) => Ok(()),
            _ => Err(format!(
                "Metal {} simdgroup_matrix requires 8x8x8 F16/BF16/F32 -> F32, got {spec:?}",
                version.version_str()
            )),
        },
        MslVersion::Metal4_0 => {
            let valid_shape = spec.m >= 8
                && spec.n >= 8
                && spec.k >= 8
                && spec.m <= 128
                && spec.n <= 128
                && spec.k <= 128
                && spec.m % 8 == 0
                && spec.n % 8 == 0
                && spec.k % 8 == 0;
            let valid_types = matches!(
                (spec.a, spec.b, spec.acc),
                (
                    MmaElem::F16 | MmaElem::BF16 | MmaElem::F32,
                    MmaElem::F16 | MmaElem::BF16 | MmaElem::F32,
                    MmaElem::F32
                ) | (MmaElem::S8, MmaElem::S8, MmaElem::S32)
            );
            if valid_shape && valid_types {
                Ok(())
            } else {
                Err(format!(
                    "unsupported Metal 4.0 NAX matmul2d MmaSpec {spec:?}"
                ))
            }
        }
    }
}

fn format_lop3_expr(a: &str, b: &str, c: &str, imm_lut: u8) -> String {
    match imm_lut {
        // Canonical SWAR idiom: (val & mask) | magic
        0xEA => format!("(({a} & {b}) | {c})"),
        0xE8 => format!("(({a} & {b}) | ({c} & ({a} | {b})))"),
        0x96 => format!("({a} ^ {b} ^ {c})"),
        0xC0 => format!("({a} & {b})"),
        0xFC => format!("({a} | {b})"),
        0xFA => format!("({a} | {c})"),
        0xF0 => a.to_string(),
        0xCC => b.to_string(),
        0xAA => c.to_string(),
        0x00 => "0u".to_string(),
        0xFF => "0xFFFFFFFFu".to_string(),
        lut => {
            let mut terms = Vec::new();
            for bit in 0..8u8 {
                if (lut & (1u8 << bit)) != 0 {
                    let ta = if (bit & 4) != 0 {
                        a.to_string()
                    } else {
                        format!("(~{a})")
                    };
                    let tb = if (bit & 2) != 0 {
                        b.to_string()
                    } else {
                        format!("(~{b})")
                    };
                    let tc = if (bit & 1) != 0 {
                        c.to_string()
                    } else {
                        format!("(~{c})")
                    };
                    terms.push(format!("({ta} & {tb} & {tc})"));
                }
            }
            format!("({})", terms.join(" | "))
        }
    }
}

fn format_prmt_expr(a: &str, b: &str, b_is_zero: bool, selector: u32) -> String {
    let mut parts = Vec::new();
    for out_byte in 0..4u32 {
        let sel = (selector >> (out_byte * 4)) & 0xF;
        let idx = sel & 0x7;
        let sign_ext = (sel & 0x8) != 0;
        let (src, byte_in_word) = if idx < 4 {
            (a, idx)
        } else {
            if b_is_zero {
                continue;
            }
            (b, idx - 4)
        };
        let raw_byte = if byte_in_word == 0 {
            format!("({src} & 0xFFu)")
        } else {
            format!("(({src} >> {}u) & 0xFFu)", byte_in_word * 8)
        };
        let byte_val = if sign_ext {
            format!("((({raw_byte} & 0x80u) != 0u) ? 0xFFu : 0x00u)")
        } else {
            raw_byte
        };
        if out_byte == 0 {
            parts.push(byte_val);
        } else {
            parts.push(format!("({byte_val} << {}u)", out_byte * 8));
        }
    }
    if parts.is_empty() {
        "0u".to_string()
    } else {
        format!("({})", parts.join(" | "))
    }
}

impl SimtBuilder for MslEmitter {
    type U16 = MslU16;
    type U32 = MslU32;
    type S32 = MslS32;
    type U64 = MslU64;
    type F32 = MslF32;
    type F16x2 = MslF16x2;
    type BF16x2 = MslBF16x2;
    type Pred = MslPred;
    type MmaAcc = MslMmaAcc;
    type MmaFrag = MslMmaFrag;

    // ---- Kernel Metadata & ABI ----

    fn set_kernel_meta(&self, meta: KernelMeta) {
        self.state.borrow_mut().meta = Some(meta);
    }

    fn set_exact_math(&self, exact: bool) {
        self.state.borrow_mut().exact_math = exact;
    }

    fn set_buffer_coherence(&self, buf_ordinal: usize, coherence: StorageCoherence) {
        self.state
            .borrow_mut()
            .promote_buf_coherence(buf_ordinal, coherence);
    }

    fn mark_ptr_system_coherent(&self, ptr: Self::U64) {
        let mut s = self.state.borrow_mut();
        match ptr {
            MslU64::Buf(ord) | MslU64::Ptr { buf_ordinal: ord, .. } => {
                s.promote_buf_coherence(ord, StorageCoherence::Awaited);
            }
            MslU64::Scalar(id) => {
                s.require_feature(MslFeature::MetalInternalsCoherent, "mark_ptr_system_coherent");
                s.scalar_coherence
                    .entry(id)
                    .and_modify(|c| *c = c.merge(StorageCoherence::Awaited))
                    .or_insert(StorageCoherence::Awaited);
            }
        }
    }

    fn is_base_system_coherent(&self, ptr: Self::U64) -> bool {
        self.state.borrow().base_coherence(ptr).is_system_coherent()
    }

    fn block_threads(&self) -> Option<u32> {
        self.state.borrow().meta.map(|m| m.block_threads)
    }

    fn load_buf_base(&self, ordinal: usize) -> Self::U64 {
        let s = self.state.borrow();
        let buffer_count = s.abi.buffer_count;
        assert!(
            ordinal < buffer_count,
            "load_buf_base({ordinal}) out of bounds for DirectLaunchAbi buffer_count={buffer_count}"
        );
        // Direct reference to hoisted function parameter `buf_{ordinal}` (function-wide scope).
        MslU64::Buf(ordinal)
    }

    fn load_param_u32(&self, word_idx: usize) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let word_count = s.abi.word_count;
        assert!(
            word_idx < word_count,
            "load_param_u32({word_idx}) out of bounds for DirectLaunchAbi word_count={word_count}"
        );
        let dst = s.fresh_u32();
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
        s.emit_prolog(&format!("const uint {dst} = (uint)seismic_words[{word_idx}];"));
        dst
    }

    fn load_param_u64(&self, word_idx: usize) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let word_count = s.abi.word_count;
        assert!(
            word_idx < word_count,
            "load_param_u64({word_idx}) out of bounds for DirectLaunchAbi word_count={word_count}"
        );
        let dst = s.fresh_u64_scalar();
        if let MslU64::Scalar(id) = dst {
            s.verifier
                .define_at_entry(ValueKey::new(RegClass::U64, id), Uniformity::Workgroup);
            s.emit_prolog(&format!("const ulong u64_{id} = seismic_words[{word_idx}];"));
        }
        dst
    }

    fn load_param_f32(&self, word_idx: usize) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let word_count = s.abi.word_count;
        assert!(
            word_idx < word_count,
            "load_param_f32({word_idx}) out of bounds for DirectLaunchAbi word_count={word_count}"
        );
        let dst = s.fresh_f32();
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::F32, dst.0), Uniformity::Workgroup);
        s.emit_prolog(&format!(
            "const float {dst} = as_type<float>((uint)seismic_words[{word_idx}]);"
        ));
        dst
    }

    fn const_u32(&self, v: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.const_u32s.insert(dst.0, v);
        if s.indent > 1 {
            s.verifier
                .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit_prolog(&format!("const uint {dst} = 0x{v:08X}u;"));
        } else {
            s.verifier
                .define(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit_u32(dst, &format!("0x{v:08X}u"));
        }
        dst
    }

    fn const_s32(&self, v: i32) -> Self::S32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_s32();
        let lit = format_s32_lit(v);
        if s.indent > 1 {
            s.emit_prolog(&format!("const int s32_{} = {lit};", dst.0));
        } else {
            s.emit_s32(dst, &lit);
        }
        dst
    }

    fn const_u64(&self, v: u64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64_scalar();
        if let MslU64::Scalar(id) = dst {
            if s.indent > 1 {
                s.emit_prolog(&format!("const ulong u64_{id} = 0x{v:016X}ul;"));
            } else {
                s.emit_u64(id, &format!("0x{v:016X}ul"));
            }
        }
        dst
    }

    fn const_f32(&self, v: f32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        let lit = format_f32_lit(v);
        if s.indent > 1 {
            s.emit_prolog(&format!("const float f32_{} = {lit};", dst.0));
        } else {
            s.emit_f32(dst, &lit);
        }
        dst
    }

    fn const_pred(&self, v: bool) -> Self::Pred {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_pred();
        if s.indent > 1 {
            s.emit_prolog(&format!("const bool pred_{} = {v};", dst.0));
        } else {
            s.emit_pred(dst, &format!("{v}"));
        }
        dst
    }

    // ---- Mutable Loop-Carried Cells ----

    fn alloc_f32(&self, init: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit_f32_mut(dst, &format!("f32_{}", init.0));
        dst
    }

    fn assign_f32(&self, dst: Self::F32, val: Self::F32) {
        self.state
            .borrow_mut()
            .emit(&format!("f32_{} = f32_{};", dst.0, val.0));
    }

    fn alloc_f16x2(&self, init: Self::F16x2) -> Self::F16x2 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f16x2();
        s.emit_f16x2_mut(dst, &format!("h2_{}", init.0));
        dst
    }

    fn assign_f16x2(&self, dst: Self::F16x2, val: Self::F16x2) {
        self.state
            .borrow_mut()
            .emit(&format!("h2_{} = h2_{};", dst.0, val.0));
    }

    fn alloc_u32(&self, init: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        // Mutable cell: intentionally NOT recorded in const_u32s.
        s.emit_u32_mut(dst, &format!("u32_{}", init.0));
        dst
    }

    fn assign_u32(&self, dst: Self::U32, val: Self::U32) {
        let mut s = self.state.borrow_mut();
        s.const_u32s.remove(&dst.0);
        s.emit(&format!("u32_{} = u32_{};", dst.0, val.0));
    }

    fn alloc_u64(&self, init: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let init_coh = s.base_coherence(init);
        match init {
            MslU64::Buf(ord) | MslU64::Ptr { buf_ordinal: ord, .. } => {
                let src = s.base_expr(init);
                let dst = s.fresh_ptr(ord);
                if let MslU64::Ptr { id, .. } = dst {
                    if init_coh != StorageCoherence::DeviceLocal {
                        s.require_feature(MslFeature::MetalInternalsCoherent, "alloc_u64(coherent)");
                        s.ptr_coherence.insert(id, init_coh);
                    }
                    s.emit_ptr(id, ord, &src);
                }
                dst
            }
            MslU64::Scalar(src_id) => {
                let dst = s.fresh_u64_scalar();
                if let MslU64::Scalar(id) = dst {
                    if init_coh != StorageCoherence::DeviceLocal {
                        s.require_feature(MslFeature::MetalInternalsCoherent, "alloc_u64(coherent)");
                        s.scalar_coherence.insert(id, init_coh);
                    }
                    s.emit_u64_mut(id, &format!("u64_{src_id}"));
                }
                dst
            }
        }
    }

    fn assign_u64(&self, dst: Self::U64, val: Self::U64) {
        let mut s = self.state.borrow_mut();
        let val_coh = s.base_coherence(val);
        if val_coh != StorageCoherence::DeviceLocal {
            match dst {
                MslU64::Buf(ord) => s.promote_buf_coherence(ord, val_coh),
                MslU64::Ptr { id, .. } => {
                    s.require_feature(MslFeature::MetalInternalsCoherent, "assign_u64(coherent)");
                    s.ptr_coherence
                        .entry(id)
                        .and_modify(|c| *c = c.merge(val_coh))
                        .or_insert(val_coh);
                }
                MslU64::Scalar(id) => {
                    s.require_feature(MslFeature::MetalInternalsCoherent, "assign_u64(coherent)");
                    s.scalar_coherence
                        .entry(id)
                        .and_modify(|c| *c = c.merge(val_coh))
                        .or_insert(val_coh);
                }
            }
        }
        let d = s.base_expr(dst);
        let v = s.base_expr(val);
        s.emit(&format!("{d} = {v};"));
    }

    // ---- Scalar & Bitwise ALU ----

    fn add_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, a.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::U32, b.0)));
        let dst = s.fresh_u32();
        s.verifier.define(ValueKey::new(RegClass::U32, dst.0), u);
        s.emit_u32(dst, &format!("{a} + {b}"));
        dst
    }

    fn sub_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("u32_{} - u32_{}", a.0, b.0));
        dst
    }

    fn mul_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("u32_{} * u32_{}", a.0, b.0));
        dst
    }

    fn shl_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        // Avoids MSL/C++ UB when `shift >= 32`; fold compile-time constants to immediate shifts.
        if let Some(&c) = s.const_u32s.get(&shift.0) {
            let imm = c & 31;
            s.emit_u32(dst, &format!("u32_{} << {imm}u", a.0));
        } else {
            s.emit_u32(dst, &format!("u32_{} << (u32_{} & 31u)", a.0, shift.0));
        }
        dst
    }

    fn shr_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        // Avoids MSL/C++ UB when `shift >= 32`; fold compile-time constants to immediate shifts.
        if let Some(&c) = s.const_u32s.get(&shift.0) {
            let imm = c & 31;
            s.emit_u32(dst, &format!("u32_{} >> {imm}u", a.0));
        } else {
            s.emit_u32(dst, &format!("u32_{} >> (u32_{} & 31u)", a.0, shift.0));
        }
        dst
    }

    fn shr_i32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        if let Some(&c) = s.const_u32s.get(&shift.0) {
            let imm = c & 31;
            s.emit_u32(
                dst,
                &format!("as_type<uint>(as_type<int>(u32_{}) >> {imm}u)", a.0),
            );
        } else {
            s.emit_u32(
                dst,
                &format!("as_type<uint>(as_type<int>(u32_{}) >> (u32_{} & 31u))", a.0, shift.0),
            );
        }
        dst
    }

    fn and_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("u32_{} & u32_{}", a.0, b.0));
        dst
    }

    fn or_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("u32_{} | u32_{}", a.0, b.0));
        dst
    }

    fn xor_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("u32_{} ^ u32_{}", a.0, b.0));
        dst
    }

    fn not_u32(&self, a: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("~u32_{}", a.0));
        dst
    }

    fn div_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(
            dst,
            &format!("(u32_{} != 0u ? (u32_{} / u32_{}) : 0u)", b.0, a.0, b.0),
        );
        dst
    }

    fn rem_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(
            dst,
            &format!("(u32_{} != 0u ? (u32_{} % u32_{}) : 0u)", b.0, a.0, b.0),
        );
        dst
    }

    fn rem_u64_u32(&self, lhs: Self::U64, rhs: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let lhs_expr = s.base_expr(lhs);
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("uint({lhs_expr} % ulong({rhs}u))"));
        dst
    }

    fn sub_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let ae = s.base_expr(a);
        let be = s.base_expr(b);
        let dst = s.fresh_u64_scalar();
        if let MslU64::Scalar(id) = dst {
            s.emit_u64(id, &format!("({ae} - {be})"));
        }
        dst
    }

    fn mul_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let ae = s.base_expr(a);
        let be = s.base_expr(b);
        let dst = s.fresh_u64_scalar();
        if let MslU64::Scalar(id) = dst {
            s.emit_u64(id, &format!("({ae} * {be})"));
        }
        dst
    }

    fn shr_u64(&self, a: Self::U64, shift: Self::U32) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let ae = s.base_expr(a);
        let dst = s.fresh_u64_scalar();
        if let MslU64::Scalar(id) = dst {
            s.emit_u64(id, &format!("({ae} >> (u32_{} & 63u))", shift.0));
        }
        dst
    }

    fn div_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let ae = s.base_expr(a);
        let be = s.base_expr(b);
        let dst = s.fresh_u64_scalar();
        if let MslU64::Scalar(id) = dst {
            s.emit_u64(id, &format!("({ae} / {be})"));
        }
        dst
    }

    fn rem_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let ae = s.base_expr(a);
        let be = s.base_expr(b);
        let dst = s.fresh_u64_scalar();
        if let MslU64::Scalar(id) = dst {
            s.emit_u64(id, &format!("({ae} % {be})"));
        }
        dst
    }

    fn mul_wide_u32(&self, a: Self::U32, b: Self::U32) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64_scalar();
        if let MslU64::Scalar(id) = dst {
            s.emit_u64(id, &format!("ulong(u32_{}) * ulong(u32_{})", a.0, b.0));
        }
        dst
    }

    fn lop3_u32(&self, a: Self::U32, b: Self::U32, c: Self::U32, imm_lut: u8) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        let expr = format_lop3_expr(
            &format!("u32_{}", a.0),
            &format!("u32_{}", b.0),
            &format!("u32_{}", c.0),
            imm_lut,
        );
        s.emit_u32(dst, &expr);
        dst
    }

    fn prmt_u32(&self, a: Self::U32, b: Self::U32, selector: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let b_is_zero = matches!(s.const_u32s.get(&b.0), Some(&0));
        let dst = s.fresh_u32();
        let expr = format_prmt_expr(
            &format!("u32_{}", a.0),
            &format!("u32_{}", b.0),
            b_is_zero,
            selector,
        );
        s.emit_u32(dst, &expr);
        dst
    }

    fn add_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit_f32(dst, &format!("f32_{} + f32_{}", a.0, b.0));
        dst
    }

    fn mul_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit_f32(dst, &format!("f32_{} * f32_{}", a.0, b.0));
        dst
    }

    fn fma_f32(&self, a: Self::F32, b: Self::F32, c: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit_f32(dst, &format!("fma(f32_{}, f32_{}, f32_{})", a.0, b.0, c.0));
        dst
    }

    fn min_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("min(u32_{}, u32_{})", a.0, b.0));
        dst
    }

    fn max_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("max(u32_{}, u32_{})", a.0, b.0));
        dst
    }

    fn min_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(
            dst,
            &format!("as_type<uint>(min(as_type<int>(u32_{}), as_type<int>(u32_{})))", a.0, b.0),
        );
        dst
    }

    fn max_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(
            dst,
            &format!("as_type<uint>(max(as_type<int>(u32_{}), as_type<int>(u32_{})))", a.0, b.0),
        );
        dst
    }

    fn max_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit_f32(dst, &format!("fmax(f32_{}, f32_{})", a.0, b.0));
        dst
    }

    fn exp2_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        let fn_name = if s.exact_math {
            "metal::precise::exp2"
        } else {
            "exp2"
        };
        s.emit_f32(dst, &format!("{fn_name}(f32_{})", a.0));
        dst
    }

    fn exp_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        let fn_name = if s.exact_math {
            "metal::precise::exp"
        } else {
            "exp"
        };
        s.emit_f32(dst, &format!("{fn_name}(f32_{})", a.0));
        dst
    }

    fn log_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        let fn_name = if s.exact_math {
            "metal::precise::log"
        } else {
            "metal::log"
        };
        s.emit_f32(dst, &format!("{fn_name}(f32_{})", a.0));
        dst
    }

    fn cos_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        let fn_name = if s.exact_math {
            "metal::precise::cos"
        } else {
            "metal::cos"
        };
        s.emit_f32(dst, &format!("{fn_name}(f32_{})", a.0));
        dst
    }

    fn sin_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        let fn_name = if s.exact_math {
            "metal::precise::sin"
        } else {
            "metal::sin"
        };
        s.emit_f32(dst, &format!("{fn_name}(f32_{})", a.0));
        dst
    }

    fn rsqrt_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        let fn_name = if s.exact_math {
            "metal::precise::rsqrt"
        } else {
            "rsqrt"
        };
        s.emit_f32(dst, &format!("{fn_name}(f32_{})", a.0));
        dst
    }

    fn sqrt_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        let fn_name = if s.exact_math {
            "metal::precise::sqrt"
        } else {
            "metal::sqrt"
        };
        s.emit_f32(dst, &format!("{fn_name}(f32_{})", a.0));
        dst
    }

    fn div_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit_f32(dst, &format!("f32_{} / f32_{}", a.0, b.0));
        dst
    }

    // ---- Packed Half-Precision, Conversions & Narrow Unpack ----

    fn cvt_u32_to_u64(&self, v: Self::U32) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64_scalar();
        if let MslU64::Scalar(id) = dst {
            s.emit_u64(id, &format!("ulong(u32_{})", v.0));
        }
        dst
    }

    fn cvt_u64_to_u32(&self, v: Self::U64) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let src = s.base_expr(v);
        let dst = s.fresh_u32();
        match v {
            MslU64::Buf(_) | MslU64::Ptr { .. } => {
                s.emit_u32(dst, &format!("uint(reinterpret_cast<ulong>({src}))"));
            }
            MslU64::Scalar(_) => {
                s.emit_u32(dst, &format!("uint({src})"));
            }
        }
        dst
    }

    fn cvt_f16_to_f32(&self, bits: Self::U16) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit_f32(dst, &format!("float(as_type<half>(u16_{}))", bits.0));
        dst
    }

    fn cvt_f32_to_f16(&self, v: Self::F32) -> Self::U16 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u16();
        s.emit_u16(dst, &format!("as_type<ushort>(half(f32_{}))", v.0));
        dst
    }

    fn cvt_bf16_to_f32(&self, bits: Self::U16) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        s.require_feature(MslFeature::BFloat16, "cvt_bf16_to_f32");
        let dst = s.fresh_f32();
        s.emit_f32(dst, &format!("float(as_type<bfloat>(u16_{}))", bits.0));
        dst
    }

    fn cvt_f32_to_bf16(&self, v: Self::F32) -> Self::U16 {
        let mut s = self.state.borrow_mut();
        s.require_feature(MslFeature::BFloat16, "cvt_f32_to_bf16");
        let dst = s.fresh_u16();
        s.emit_u16(dst, &format!("as_type<ushort>(bfloat(f32_{}))", v.0));
        dst
    }

    fn pack_f32x2_to_f16x2_u32(&self, lo: Self::F32, hi: Self::F32) -> Result<Self::U32, String> {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(
            dst,
            &format!("as_type<uint>(half2(half(f32_{}), half(f32_{})))", lo.0, hi.0),
        );
        Ok(dst)
    }

    fn pack_f32x2_to_bf16x2_u32(&self, lo: Self::F32, hi: Self::F32) -> Result<Self::U32, String> {
        let mut s = self.state.borrow_mut();
        s.require_feature(MslFeature::BFloat16, "pack_f32x2_to_bf16x2_u32");
        let dst = s.fresh_u32();
        s.emit_u32(
            dst,
            &format!(
                "as_type<uint>(bfloat2(bfloat(f32_{}), bfloat(f32_{})))",
                lo.0, hi.0
            ),
        );
        Ok(dst)
    }

    fn cvt_s32_to_f32(&self, v: Self::S32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit_f32(dst, &format!("float(s32_{})", v.0));
        dst
    }

    fn cvt_f32_to_s32_rz(&self, v: Self::F32) -> Self::S32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_s32();
        s.emit_s32(dst, &format!("int(trunc(f32_{}))", v.0));
        dst
    }

    fn bitcast_u32_to_f32(&self, v: Self::U32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit_f32(dst, &format!("as_type<float>(u32_{})", v.0));
        dst
    }

    fn bitcast_f32_to_u32(&self, v: Self::F32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("as_type<uint>(f32_{})", v.0));
        dst
    }

    fn bitcast_s32_to_u32(&self, v: Self::S32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("as_type<uint>(s32_{})", v.0));
        dst
    }

    fn bitcast_u32_to_f16x2(&self, v: Self::U32) -> Self::F16x2 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f16x2();
        s.emit_f16x2(dst, &format!("as_type<half2>(u32_{})", v.0));
        dst
    }

    fn bitcast_f16x2_to_u32(&self, v: Self::F16x2) -> Option<Self::U32> {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("as_type<uint>(h2_{})", v.0));
        Some(dst)
    }

    fn bitcast_u32_to_bf16x2(&self, v: Self::U32) -> Self::BF16x2 {
        let mut s = self.state.borrow_mut();
        s.require_feature(MslFeature::BFloat16, "bitcast_u32_to_bf16x2");
        let dst = s.fresh_bf16x2();
        s.emit_bf16x2(dst, &format!("as_type<bfloat2>(u32_{})", v.0));
        dst
    }

    fn fma_f16x2(&self, a: Self::F16x2, b: Self::F16x2, c: Self::F16x2) -> Self::F16x2 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f16x2();
        s.emit_f16x2(dst, &format!("fma(h2_{}, h2_{}, h2_{})", a.0, b.0, c.0));
        dst
    }

    fn fma_bf16x2(&self, a: Self::BF16x2, b: Self::BF16x2, c: Self::BF16x2) -> Self::BF16x2 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_bf16x2();
        s.emit_bf16x2(dst, &format!("fma(bf2_{}, bf2_{}, bf2_{})", a.0, b.0, c.0));
        dst
    }

    fn f16x2_sum_to_f32(&self, v: Self::F16x2) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit_f32(dst, &format!("float(h2_{}.x) + float(h2_{}.y)", v.0, v.0));
        dst
    }

    fn unpack_f16x2_to_f32(&self, v: Self::U32) -> [Self::F32; 2] {
        let mut s = self.state.borrow_mut();
        let h = s.fresh_f16x2();
        s.emit_f16x2(h, &format!("as_type<half2>(u32_{})", v.0));
        let lo = s.fresh_f32();
        s.emit_f32(lo, &format!("float(h2_{}.x)", h.0));
        let hi = s.fresh_f32();
        s.emit_f32(hi, &format!("float(h2_{}.y)", h.0));
        [lo, hi]
    }

    fn cvt_e2m1x2_f16x2(&self, _packed_u32: Self::U32, _pair_idx: u8) -> Result<Self::F16x2, String> {
        Err(format!(
            "cvt_e2m1x2_f16x2 (Blackwell native E2M1 unpack) is unsupported on Metal ({}); use SWAR or LUT decode",
            self.state.borrow().version.version_str()
        ))
    }

    fn decode_e2m1_f32(&self, raw_nibble: Self::U32) -> Option<Self::F32> {
        let mut s = self.state.borrow_mut();
        s.uses_e2m1_f32_lut = true;
        let dst = s.fresh_f32();
        s.emit_f32(
            dst,
            &format!("seismic_e2m1_f32_lut[u32_{} & 15u]", raw_nibble.0),
        );
        Some(dst)
    }

    fn decode_e2m1x2_f16x2_lut(&self, packed_u32: Self::U32, pair_idx: u8) -> Option<Self::F16x2> {
        if pair_idx >= 4 {
            return None;
        }
        let mut s = self.state.borrow_mut();
        s.uses_e2m1_f16_lut = true;
        let dst = s.fresh_f16x2();
        let shift = u32::from(pair_idx) * 8;
        let expr = if shift == 0 {
            format!(
                "half2(seismic_e2m1_f16_lut[u32_{p} & 15u], seismic_e2m1_f16_lut[(u32_{p} >> 4u) & 15u])",
                p = packed_u32.0
            )
        } else {
            format!(
                "half2(seismic_e2m1_f16_lut[(u32_{p} >> {sh}u) & 15u], seismic_e2m1_f16_lut[(u32_{p} >> {sh_hi}u) & 15u])",
                p = packed_u32.0,
                sh = shift,
                sh_hi = shift + 4
            )
        };
        s.emit_f16x2(dst, &expr);
        Some(dst)
    }

    // ---- Predicates & Structured Control Flow ----

    fn cmp_u32(&self, op: SimtCmp, a: Self::U32, b: Self::U32) -> Self::Pred {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, a.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::U32, b.0)));
        let dst = s.fresh_pred();
        s.verifier.define(ValueKey::new(RegClass::Pred, dst.0), u);
        s.emit_pred(dst, &format!("({a} {} {b})", cmp_op_str(op)));
        dst
    }

    fn cmp_u64(&self, op: SimtCmp, a: Self::U64, b: Self::U64) -> Self::Pred {
        let mut s = self.state.borrow_mut();
        let ua = match a {
            MslU64::Buf(_) => Uniformity::Workgroup,
            MslU64::Scalar(id) | MslU64::Ptr { id, .. } => {
                s.verifier.use_val(ValueKey::new(RegClass::U64, id))
            }
        };
        let ub = match b {
            MslU64::Buf(_) => Uniformity::Workgroup,
            MslU64::Scalar(id) | MslU64::Ptr { id, .. } => {
                s.verifier.use_val(ValueKey::new(RegClass::U64, id))
            }
        };
        let ae = s.base_expr(a);
        let be = s.base_expr(b);
        let dst = s.fresh_pred();
        s.verifier
            .define(ValueKey::new(RegClass::Pred, dst.0), ua.join(ub));
        s.emit_pred(dst, &format!("({ae} {} {be})", cmp_op_str(op)));
        dst
    }

    fn and_pred(&self, a: Self::Pred, b: Self::Pred) -> Self::Pred {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::Pred, a.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::Pred, b.0)));
        let dst = s.fresh_pred();
        s.verifier.define(ValueKey::new(RegClass::Pred, dst.0), u);
        s.emit_pred(dst, &format!("({a} && {b})"));
        dst
    }

    fn selp_u32(&self, t: Self::U32, f: Self::U32, p: Self::Pred) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, t.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::U32, f.0)))
            .join(s.verifier.use_val(ValueKey::new(RegClass::Pred, p.0)));
        let dst = s.fresh_u32();
        s.verifier.define(ValueKey::new(RegClass::U32, dst.0), u);
        s.emit_u32(dst, &format!("({p} ? {t} : {f})"));
        dst
    }

    fn selp_f32(&self, t: Self::F32, f: Self::F32, p: Self::Pred) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::F32, t.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::F32, f.0)))
            .join(s.verifier.use_val(ValueKey::new(RegClass::Pred, p.0)));
        let dst = s.fresh_f32();
        s.verifier.define(ValueKey::new(RegClass::F32, dst.0), u);
        s.emit_f32(dst, &format!("({p} ? {t} : {f})"));
        dst
    }

    fn if_else<F1, F2>(&self, pred: Self::Pred, then_fn: F1, else_fn: F2) -> Result<(), String>
    where
        F1: FnOnce(&Self) -> Result<(), String>,
        F2: FnOnce(&Self) -> Result<(), String>,
    {
        let pred_u = {
            let mut s = self.state.borrow_mut();
            let pu = s.verifier.use_val(ValueKey::new(RegClass::Pred, pred.0));
            s.emit(&format!("if ({pred}) {{"));
            s.indent += 1;
            s.verifier.scopes.push_scope(pu);
            pu
        };
        let then_res = then_fn(self);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit("} else {");
            s.indent += 1;
            s.verifier.scopes.push_scope(pred_u);
        }
        if let Err(err) = then_res {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            return Err(err);
        }

        let else_res = else_fn(self);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit("}");
        }
        else_res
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
        let idx = {
            let mut s = self.state.borrow_mut();
            let loop_u = s
                .verifier
                .use_val(ValueKey::new(RegClass::U32, init.0))
                .join(s.verifier.use_val(ValueKey::new(RegClass::U32, limit.0)))
                .join(s.verifier.use_val(ValueKey::new(RegClass::U32, step.0)));
            if let Some(u) = unroll {
                if u <= 1 {
                    s.emit("#pragma clang loop unroll(disable)");
                } else {
                    s.emit(&format!("#pragma clang loop unroll_count({u})"));
                }
            }
            let idx = s.fresh_u32();
            s.emit(&format!(
                "for (uint {idx} = {init}; {idx} < {limit}; {idx} += {step}) {{"
            ));
            s.indent += 1;
            s.verifier.scopes.push_scope(loop_u);
            s.verifier
                .define(ValueKey::new(RegClass::U32, idx.0), loop_u);
            idx
        };

        let body_res = body(self, idx);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit("}");
        }
        body_res
    }

    fn while_loop<FC, FB>(&self, cond: FC, body: FB) -> Result<(), String>
    where
        FC: FnOnce(&Self) -> Result<Self::Pred, String>,
        FB: FnOnce(&Self) -> Result<(), String>,
    {
        {
            let mut s = self.state.borrow_mut();
            s.emit("while (true) {");
            s.indent += 1;
            let cur_u = s.verifier.scopes.current_uniformity();
            s.verifier.scopes.push_scope(cur_u);
        }
        let pred = match cond(self) {
            Ok(p) => p,
            Err(e) => {
                let mut s = self.state.borrow_mut();
                s.verifier.scopes.pop_scope();
                s.indent -= 1;
                s.emit("}");
                return Err(e);
            }
        };
        {
            let mut s = self.state.borrow_mut();
            let pu = s.verifier.use_val(ValueKey::new(RegClass::Pred, pred.0));
            s.emit(&format!("if (!{pred}) {{ break; }}"));
            s.verifier.scopes.push_scope(pu);
        }

        let body_res = body(self);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit("}");
        }
        body_res
    }

    // ---- Hoisted-Base Global & 32-Bit Shared Memory ----

    fn add_base_u64(&self, base: Self::U64, byte_delta: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let base_coh = s.base_coherence(base);
        let b_expr = s.base_expr(base);
        let d_expr = s.base_expr(byte_delta);
        match base {
            MslU64::Buf(ord) | MslU64::Ptr { buf_ordinal: ord, .. } => {
                let dst = s.fresh_ptr(ord);
                if let MslU64::Ptr { id, .. } = dst {
                    if base_coh != StorageCoherence::DeviceLocal {
                        s.ptr_coherence.insert(id, base_coh);
                    }
                    s.emit_ptr(id, ord, &format!("{b_expr} + {d_expr}"));
                }
                dst
            }
            MslU64::Scalar(_) => {
                let dst = s.fresh_u64_scalar();
                if let MslU64::Scalar(id) = dst {
                    if base_coh != StorageCoherence::DeviceLocal {
                        s.scalar_coherence.insert(id, base_coh);
                    }
                    s.emit_u64(id, &format!("{b_expr} + {d_expr}"));
                }
                dst
            }
        }
    }

    fn ld_global_v4_u32(
        &self,
        window: Window16B<Self::U64, Self::U32>,
        _streaming: bool,
    ) -> [Self::U32; 4] {
        let base = window.base();
        let byte_offset = window.byte_offset();
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, byte_offset.0));
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let qual = s.global_load_qual(base);
        let v_id = s.fresh_tmp();
        s.emit(&format!(
            "const uint4 v4_{v_id} = *reinterpret_cast<{qual} uint4*>({ptr});"
        ));
        let r0 = s.fresh_u32();
        let r1 = s.fresh_u32();
        let r2 = s.fresh_u32();
        let r3 = s.fresh_u32();
        for r in [r0, r1, r2, r3] {
            s.verifier.define(ValueKey::new(RegClass::U32, r.0), u);
        }
        s.emit_u32(r0, &format!("v4_{v_id}.x"));
        s.emit_u32(r1, &format!("v4_{v_id}.y"));
        s.emit_u32(r2, &format!("v4_{v_id}.z"));
        s.emit_u32(r3, &format!("v4_{v_id}.w"));
        [r0, r1, r2, r3]
    }

    fn ld_global_v2_u32_with_mode(
        &self,
        base: Self::U64,
        byte_offset: Self::U32,
        _mode: seismic_schedule::AccessMode,
    ) -> [Self::U32; 2] {
        let mut s = self.state.borrow_mut();
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let qual = s.global_load_qual(base);
        let v_id = s.fresh_tmp();
        s.emit(&format!(
            "const uint2 v2_{v_id} = *reinterpret_cast<{qual} uint2*>({ptr});"
        ));
        let r0 = s.fresh_u32();
        let r1 = s.fresh_u32();
        s.emit_u32(r0, &format!("v2_{v_id}.x"));
        s.emit_u32(r1, &format!("v2_{v_id}.y"));
        [r0, r1]
    }

    fn ld_global_u8(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let qual = s.global_load_qual(base);
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("uint(*reinterpret_cast<{qual} uint8_t*>({ptr}))"));
        dst
    }

    fn st_global_u8(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32) {
        let mut s = self.state.borrow_mut();
        s.mark_buf_written(base);
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let qual = s.global_store_qual(base);
        s.emit(&format!(
            "*reinterpret_cast<{qual} uint8_t*>({ptr}) = uint8_t(u32_{});",
            val.0
        ));
    }

    fn ld_global_u16(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U16 {
        let mut s = self.state.borrow_mut();
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let qual = s.global_load_qual(base);
        let dst = s.fresh_u16();
        s.emit_u16(dst, &format!("*reinterpret_cast<{qual} ushort*>({ptr})"));
        dst
    }

    fn st_global_u16(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U16) {
        let mut s = self.state.borrow_mut();
        s.mark_buf_written(base);
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let qual = s.global_store_qual(base);
        s.emit(&format!(
            "*reinterpret_cast<{qual} ushort*>({ptr}) = u16_{};",
            val.0
        ));
    }

    fn ld_global_u32(&self, base: Self::U64, byte_offset: Self::U32, _streaming: bool) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let qual = s.global_load_qual(base);
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("*reinterpret_cast<{qual} uint*>({ptr})"));
        dst
    }

    fn st_global_u32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32) {
        let mut s = self.state.borrow_mut();
        s.mark_buf_written(base);
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let qual = s.global_store_qual(base);
        s.emit(&format!(
            "*reinterpret_cast<{qual} uint*>({ptr}) = u32_{};",
            val.0
        ));
    }

    fn ld_global_f32(&self, base: Self::U64, byte_offset: Self::U32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let qual = s.global_load_qual(base);
        let dst = s.fresh_f32();
        s.emit_f32(dst, &format!("*reinterpret_cast<{qual} float*>({ptr})"));
        dst
    }

    fn st_global_f32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::F32) {
        let mut s = self.state.borrow_mut();
        s.mark_buf_written(base);
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let qual = s.global_store_qual(base);
        s.emit(&format!(
            "*reinterpret_cast<{qual} float*>({ptr}) = f32_{};",
            val.0
        ));
    }

    fn shared_alloc(&self, name: &str, align: u32, bytes: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let base_off = s.alloc_smem_bytes(name, align, bytes);
        let dst = s.fresh_u32();
        s.const_u32s.insert(dst.0, base_off);
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
        s.emit_prolog(&format!("const uint {dst} = {base_off}u;"));
        dst
    }

    fn ld_shared_u16(&self, smem_offset: Self::U32) -> Result<Self::U16, String> {
        let mut s = self.state.borrow_mut();
        let ptr = s.smem_byte_ptr_expr(smem_offset);
        let dst = s.fresh_u16();
        s.emit_u16(
            dst,
            &format!("*reinterpret_cast<threadgroup const ushort*>({ptr})"),
        );
        Ok(dst)
    }

    fn st_shared_u16(&self, smem_offset: Self::U32, val: Self::U16) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        let ptr = s.smem_byte_ptr_expr(smem_offset);
        s.emit(&format!(
            "*reinterpret_cast<threadgroup ushort*>({ptr}) = u16_{};",
            val.0
        ));
        Ok(())
    }

    fn ld_shared_u32(&self, smem_offset: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ptr = s.smem_byte_ptr_expr(smem_offset);
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("*reinterpret_cast<threadgroup const uint*>({ptr})"));
        dst
    }

    fn st_shared_u32(&self, smem_offset: Self::U32, val: Self::U32) {
        let mut s = self.state.borrow_mut();
        let ptr = s.smem_byte_ptr_expr(smem_offset);
        s.emit(&format!(
            "*reinterpret_cast<threadgroup uint*>({ptr}) = u32_{};",
            val.0
        ));
    }

    fn ld_shared_f32(&self, smem_offset: Self::U32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ptr = s.smem_byte_ptr_expr(smem_offset);
        let dst = s.fresh_f32();
        s.emit_f32(dst, &format!("*reinterpret_cast<threadgroup const float*>({ptr})"));
        dst
    }

    fn st_shared_f32(&self, smem_offset: Self::U32, val: Self::F32) {
        let mut s = self.state.borrow_mut();
        let ptr = s.smem_byte_ptr_expr(smem_offset);
        s.emit(&format!(
            "*reinterpret_cast<threadgroup float*>({ptr}) = f32_{};",
            val.0
        ));
    }

    fn cp_async_g2s_16b(
        &self,
        _smem_offset: Self::U32,
        _window: Window16B<Self::U64, Self::U32>,
        _pred: Self::Pred,
    ) -> Result<(), String> {
        Err(format!(
            "cp_async_g2s_16b is CUDA-only; Metal ({}) forbids undocumented async copy intrinsics",
            self.state.borrow().version.version_str()
        ))
    }

    fn cp_async_commit(&self) -> Result<(), String> {
        Err(format!(
            "cp_async_commit is CUDA-only; unsupported on Metal ({})",
            self.state.borrow().version.version_str()
        ))
    }

    fn cp_async_wait_group(&self, _max_pending: u32) -> Result<(), String> {
        Err(format!(
            "cp_async_wait_group is CUDA-only; unsupported on Metal ({})",
            self.state.borrow().version.version_str()
        ))
    }

    // ---- Atomics, Protocol & Subgroup ----

    fn load_acquire_u32(
        &self,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
    ) -> Result<Self::U32, String> {
        let (fence_scope, ptr_qual) = MslState::atomic_scope_msl(scope);
        let mut s = self.state.borrow_mut();
        s.mark_buf_for_scope(scope, base);
        s.uses_metal_internals = true;
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let dst = s.fresh_u32();
        s.emit_u32(
            dst,
            &format!("*reinterpret_cast<const volatile {ptr_qual} uint*>({ptr})"),
        );
        s.emit(&format!(
            "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, {fence_scope});"
        ));
        Ok(dst)
    }

    fn ld_const_u32_table(
        &self,
        name: &str,
        values: &[u32],
        idx: Self::U32,
    ) -> Result<Self::U32, String> {
        let mut s = self.state.borrow_mut();
        s.const_u32_tables
            .entry(name.to_string())
            .or_insert_with(|| values.to_vec());
        let dst = s.fresh_u32();
        s.emit_u32(dst, &format!("{name}[u32_{}]", idx.0));
        Ok(dst)
    }

    fn load_acquire_u64(
        &self,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
    ) -> Result<Self::U64, String> {
        let (fence_scope, ptr_qual) = MslState::atomic_scope_msl(scope);
        let mut s = self.state.borrow_mut();
        s.mark_buf_for_scope(scope, base);
        s.uses_metal_internals = true;
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let dst = s.fresh_u64_scalar();
        if let MslU64::Scalar(id) = dst {
            // MSL 3.2 `<metal_atomic>` restricts `atomic_load_explicit` to 32-bit
            // int/uint/float/bool (`atomic_ulong` only supports min/max). A naturally
            // aligned `volatile` (`coherent(device)` for device scope, `coherent(system)`
            // for system scope) 64-bit `ulong` load paired with a trailing `memory_order_seq_cst`
            // `atomic_thread_fence` compiles cleanly under Apple GPUCompiler and preserves
            // acquire ordering without loop hoisting.
            s.emit_u64(
                id,
                &format!("*reinterpret_cast<const volatile {ptr_qual} ulong*>({ptr})"),
            );
            s.emit(&format!(
                "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, {fence_scope});"
            ));
        }
        Ok(dst)
    }

    fn store_release_u64(
        &self,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
        val: Self::U64,
    ) -> Result<(), String> {
        let (fence_scope, ptr_qual) = MslState::atomic_scope_msl(scope);
        let mut s = self.state.borrow_mut();
        s.mark_buf_for_scope(scope, base);
        s.uses_metal_internals = true;
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let v_expr = s.base_expr(val);
        // Preceding `memory_order_seq_cst` `atomic_thread_fence` + `volatile`
        // (`coherent(device)` for device scope, `coherent(system)` for system scope)
        // 64-bit `ulong` store gives release ordering under MSL 3.2 where
        // `atomic_store_explicit` rejects `atomic_ulong`.
        s.emit(&format!(
            "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, {fence_scope});"
        ));
        s.emit(&format!(
            "*reinterpret_cast<volatile {ptr_qual} ulong*>({ptr}) = {v_expr};"
        ));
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
        let mut s = self.state.borrow_mut();
        s.mark_buf_for_scope(scope, base);
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let dst = s.fresh_u32();
        match op {
            AtomicRmw::AddU32 => {
                s.emit_u32(
                    dst,
                    &format!(
                        "atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>({ptr}), u32_{}, memory_order_relaxed)",
                        val.0
                    ),
                );
                Ok(dst)
            }
            AtomicRmw::ExchU32 => {
                s.emit_u32(
                    dst,
                    &format!(
                        "atomic_exchange_explicit(reinterpret_cast<device atomic_uint*>({ptr}), u32_{}, memory_order_relaxed)",
                        val.0
                    ),
                );
                Ok(dst)
            }
            AtomicRmw::CasU32 => {
                let cmp_reg =
                    cmp.ok_or_else(|| "AtomicRmw::CasU32 requires cmp operand".to_string())?;
                s.emit_u32_mut(dst, &format!("u32_{}", cmp_reg.0));
                s.emit(&format!(
                    "while (!atomic_compare_exchange_weak_explicit(reinterpret_cast<device atomic_uint*>({ptr}), &u32_{dst_id}, u32_{val_id}, memory_order_relaxed, memory_order_relaxed) && u32_{dst_id} == u32_{cmp_id}) {{}}",
                    dst_id = dst.0,
                    val_id = val.0,
                    cmp_id = cmp_reg.0,
                ));
                Ok(dst)
            }
            AtomicRmw::MaxU32 => {
                s.emit_u32(
                    dst,
                    &format!(
                        "atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>({ptr}), u32_{}, memory_order_relaxed)",
                        val.0
                    ),
                );
                Ok(dst)
            }
            AtomicRmw::MinU32 => {
                s.emit_u32(
                    dst,
                    &format!(
                        "atomic_fetch_min_explicit(reinterpret_cast<device atomic_uint*>({ptr}), u32_{}, memory_order_relaxed)",
                        val.0
                    ),
                );
                Ok(dst)
            }
            AtomicRmw::MaxS32 => {
                s.emit_u32(
                    dst,
                    &format!(
                        "as_type<uint>(atomic_fetch_max_explicit(reinterpret_cast<device atomic_int*>({ptr}), as_type<int>(u32_{}), memory_order_relaxed))",
                        val.0
                    ),
                );
                Ok(dst)
            }
            AtomicRmw::MinS32 => {
                s.emit_u32(
                    dst,
                    &format!(
                        "as_type<uint>(atomic_fetch_min_explicit(reinterpret_cast<device atomic_int*>({ptr}), as_type<int>(u32_{}), memory_order_relaxed))",
                        val.0
                    ),
                );
                Ok(dst)
            }
        }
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
        if mem == MemScope::System && domain != MemDomain::Shared {
            s.require_feature(MslFeature::MetalInternalsCoherent, "barrier_explicit(System)");
            s.emit(
                "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));",
            );
        }
        let flags = match domain {
            MemDomain::Shared => "mem_flags::mem_threadgroup",
            MemDomain::Device => "mem_flags::mem_device",
            MemDomain::SharedAndDevice => "mem_flags::mem_device | mem_flags::mem_threadgroup",
        };
        match exec {
            ExecScope::Workgroup => s.emit(&format!("threadgroup_barrier({flags});")),
            ExecScope::Subgroup => s.emit(&format!("simdgroup_barrier({flags});")),
        }
    }

    fn subgroup_size(&self) -> u32 {
        32
    }

    fn tid_x(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        s.uses_tid_x = true;
        let dst = s.fresh_u32();
        if s.indent > 1 {
            s.verifier
                .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Thread);
            s.emit_prolog(&format!("const uint {dst} = tid_x;"));
        } else {
            s.verifier
                .define(ValueKey::new(RegClass::U32, dst.0), Uniformity::Thread);
            s.emit_u32(dst, "tid_x");
        }
        dst
    }

    fn ctaid_x(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        s.uses_ctaid = true;
        let dst = s.fresh_u32();
        if s.indent > 1 {
            s.verifier
                .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit_prolog(&format!("const uint {dst} = tgid.x;"));
        } else {
            s.verifier
                .define(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit_u32(dst, "tgid.x");
        }
        dst
    }

    fn ctaid_y(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        s.uses_ctaid = true;
        let dst = s.fresh_u32();
        if s.indent > 1 {
            s.verifier
                .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit_prolog(&format!("const uint {dst} = tgid.y;"));
        } else {
            s.verifier
                .define(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit_u32(dst, "tgid.y");
        }
        dst
    }

    fn ctaid_z(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        s.uses_ctaid = true;
        let dst = s.fresh_u32();
        if s.indent > 1 {
            s.verifier
                .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit_prolog(&format!("const uint {dst} = tgid.z;"));
        } else {
            s.verifier
                .define(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit_u32(dst, "tgid.z");
        }
        dst
    }

    fn shfl_bfly_f32(&self, val: Self::F32, offset: u32) -> Self::F32 {
        let block_threads = self.state.borrow().meta.map(|m| m.block_threads);
        let active_lanes = block_threads.filter(|&bt| bt > 0 && bt < 32).unwrap_or(32);
        let full_mask = if active_lanes >= 32 {
            0xffff_ffffu32
        } else {
            (1u32 << active_lanes) - 1
        };
        self.shfl_bfly_f32_masked(val, offset, full_mask)
    }

    fn shfl_bfly_f32_masked(&self, val: Self::F32, offset: u32, member_mask: u32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let block_threads = s.meta.map(|m| m.block_threads);
        let _ = s.verifier.use_val(ValueKey::new(RegClass::F32, val.0));
        s.verifier
            .check_masked_shuffle("msl", 32, block_threads, offset, member_mask, false);
        let dst = s.fresh_f32();
        s.verifier
            .define(ValueKey::new(RegClass::F32, dst.0), Uniformity::Thread);
        s.emit_f32(dst, &format!("simd_shuffle_xor({val}, ushort({offset}u))"));
        dst
    }

    fn shfl_idx_f32(&self, val: Self::F32, src_lane: Self::U32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let _ = s.verifier.use_val(ValueKey::new(RegClass::F32, val.0));
        let _ = s.verifier.use_val(ValueKey::new(RegClass::U32, src_lane.0));
        let dst = s.fresh_f32();
        s.verifier
            .define(ValueKey::new(RegClass::F32, dst.0), Uniformity::Subgroup);
        s.emit_f32(dst, &format!("simd_shuffle({val}, ushort({src_lane}))"));
        dst
    }

    fn ldmatrix_x4(
        &self,
        _smem_offset: Self::U32,
        _trans: bool,
    ) -> Result<[Self::U32; 4], String> {
        Err(format!(
            "ldmatrix_x4 is PTX warp-only and unsupported on Metal ({}); pass MmaOperand::SmemTile or MmaOperand::DeviceTensorTile directly to mma_step",
            self.state.borrow().version.version_str()
        ))
    }

    // ---- Hardware Dot & Opaque MMA ----

    fn dp4a_s32(&self, _a: Self::U32, _b: Self::U32, _acc: Self::S32) -> Result<Self::S32, String> {
        Err(format!(
            "dp4a_s32 is unsupported on Metal ({})",
            self.state.borrow().version.version_str()
        ))
    }

    fn mma_zero(&self, spec: MmaSpec) -> Result<Self::MmaAcc, String> {
        let mut s = self.state.borrow_mut();
        validate_mma_spec(s.version, spec)?;
        let id = s.fresh_mma();
        match s.version {
            MslVersion::Metal3_1 | MslVersion::Metal3_2 => {
                s.require_feature(MslFeature::SimdgroupMatrix8x8, "mma_zero(simdgroup_matrix)");
                if s.indent > 1 {
                    s.emit_prolog(&format!("simdgroup_matrix<float, 8, 8> sg_acc_{id};"));
                    s.emit(&format!(
                        "sg_acc_{id} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
                    ));
                } else {
                    s.emit(&format!(
                        "simdgroup_matrix<float, 8, 8> sg_acc_{id} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
                    ));
                }
                Ok(MslMmaAcc::Simdgroup8x8 { spec, id })
            }
            MslVersion::Metal4_0 => {
                s.require_feature(MslFeature::NaxMatmul2d, "mma_zero(nax_matmul2d)");
                let acc_ty = msl_elem_type(spec.acc)?;
                let acc_zero = match spec.acc {
                    MmaElem::S32 => "0",
                    _ => "0.0f",
                };
                s.nax_descs.push(NaxDescDecl {
                    id,
                    spec,
                    a_trans: false,
                    b_trans: false,
                    a_space: NaxAddrSpace::Threadgroup,
                    b_space: NaxAddrSpace::Threadgroup,
                    a_extents: NaxTensorExtents::Static {
                        d0: spec.k,
                        d1: spec.m,
                    },
                    b_extents: NaxTensorExtents::Static {
                        d0: spec.n,
                        d1: spec.k,
                    },
                    simdgroups: 1,
                    finalized: false,
                });
                s.emit(&format!(
                    "auto nax_acc_{id} = nax_op_{id}.get_destination_cooperative_tensor<nax_ta_t_{id}, nax_tb_t_{id}, {acc_ty}>();"
                ));
                s.emit("#pragma unroll");
                s.emit(&format!(
                    "for (uint16_t nax_i_{id} = 0; nax_i_{id} < nax_acc_{id}.get_capacity(); ++nax_i_{id}) {{ if (nax_acc_{id}.is_valid_element(nax_i_{id})) {{ nax_acc_{id}[nax_i_{id}] = {acc_zero}; }} }}"
                ));
                Ok(MslMmaAcc::NaxMatmul2d { spec, id })
            }
        }
    }

    fn mma_step(
        &self,
        spec: MmaSpec,
        a: &MmaOperand<Self>,
        b: &MmaOperand<Self>,
        acc: Self::MmaAcc,
        scales: Option<MmaScaleOperand<Self>>,
    ) -> Result<Self::MmaAcc, String> {
        let mut s = self.state.borrow_mut();
        validate_mma_spec(s.version, spec)?;
        if scales.is_some() {
            return Err("Metal MMA does not accept hardware block scales".to_string());
        }
        let a_ty = msl_elem_type(spec.a)?;
        let b_ty = msl_elem_type(spec.b)?;
        let a_elem_bytes = msl_elem_bytes(spec.a)?;
        let b_elem_bytes = msl_elem_bytes(spec.b)?;
        let step_id = s.fresh_tmp();

        // Validate operand dtypes, address spaces, and explicit strides upfront.
        let describe_operand = |op: &MmaOperand<Self>,
                                expected_elem: MmaElem,
                                elem_bytes: u32,
                                rows_logical: u32,
                                cols_logical: u32,
                                label: &str|
         -> Result<(bool, NaxAddrSpace, NaxTensorExtents), String> {
            match op {
                MmaOperand::SmemTile {
                    row_stride_bytes,
                    transpose,
                    elem_dtype,
                    ..
                } => {
                    if *elem_dtype != expected_elem {
                        return Err(format!(
                            "Metal mma_step {label} elem_dtype mismatch: expected {expected_elem:?}, got {elem_dtype:?}"
                        ));
                    }
                    if *row_stride_bytes == 0 || *row_stride_bytes % elem_bytes != 0 {
                        return Err(format!(
                            "Metal mma_step {label} SmemTile row_stride_bytes ({row_stride_bytes}) must be a positive multiple of elem_bytes ({elem_bytes})"
                        ));
                    }
                    let (d0, d1) = if *transpose {
                        (rows_logical, cols_logical)
                    } else {
                        (cols_logical, rows_logical)
                    };
                    let stride_elems = *row_stride_bytes / elem_bytes;
                    if stride_elems < d0 {
                        return Err(format!(
                            "Metal mma_step {label} SmemTile row_stride_bytes ({row_stride_bytes}B = {stride_elems} elems) is smaller than leading dim ({d0} elems)"
                        ));
                    }
                    Ok((
                        *transpose,
                        NaxAddrSpace::Threadgroup,
                        NaxTensorExtents::Static {
                            d0: stride_elems,
                            d1,
                        },
                    ))
                }
                MmaOperand::DeviceTensorTile {
                    base,
                    transpose,
                    elem_dtype,
                    ..
                } => {
                    if *elem_dtype != expected_elem {
                        return Err(format!(
                            "Metal mma_step {label} elem_dtype mismatch: expected {expected_elem:?}, got {elem_dtype:?}"
                        ));
                    }
                    if s.base_coherence(*base).is_system_coherent() {
                        return Err(format!(
                            "Metal mma_step {label} refuses non-coherent direct DeviceTensorTile read on {:?} storage; stage through coherent loads into threadgroup memory",
                            s.base_coherence(*base)
                        ));
                    }
                    Ok((*transpose, NaxAddrSpace::Device, NaxTensorExtents::Dynamic))
                }
                MmaOperand::OpaqueFragment(_) => Err(format!(
                    "Metal ({}) mma_step does not accept OpaqueFragment for {label}; pass SmemTile or DeviceTensorTile",
                    s.version.version_str()
                )),
            }
        };

        let (a_trans, a_space, a_extents) =
            describe_operand(a, spec.a, a_elem_bytes, spec.m, spec.k, "A")?;
        let (b_trans, b_space, b_extents) =
            describe_operand(b, spec.b, b_elem_bytes, spec.k, spec.n, "B")?;

        match (s.version, acc) {
            (MslVersion::Metal3_1 | MslVersion::Metal3_2, MslMmaAcc::Simdgroup8x8 { id, .. }) => {
                let emit_sg_load = |s: &mut MslState,
                                    var_name: &str,
                                    ty: &str,
                                    elem_bytes: u32,
                                    op: &MmaOperand<Self>| {
                    s.emit(&format!("simdgroup_matrix<{ty}, 8, 8> {var_name};"));
                    match op {
                        MmaOperand::SmemTile {
                            offset,
                            row_stride_bytes,
                            transpose,
                            ..
                        } => {
                            let ptr = s.smem_byte_ptr_expr(*offset);
                            let stride_elems = *row_stride_bytes / elem_bytes;
                            s.emit(&format!(
                                "simdgroup_load({var_name}, reinterpret_cast<threadgroup const {ty}*>({ptr}), {stride_elems}ul, ulong2(0), {transpose});"
                            ));
                        }
                        MmaOperand::DeviceTensorTile {
                            base,
                            byte_offset,
                            row_stride_elems,
                            transpose,
                            ..
                        } => {
                            let ptr = s.global_byte_ptr_u64_expr(*base, *byte_offset);
                            s.emit(&format!(
                                "simdgroup_load({var_name}, reinterpret_cast<device const {ty}*>({ptr}), ulong(u32_{}), ulong2(0), {transpose});",
                                row_stride_elems.0
                            ));
                        }
                        MmaOperand::OpaqueFragment(_) => unreachable!("rejected above"),
                    }
                };
                emit_sg_load(&mut s, &format!("sg_a_{step_id}"), a_ty, a_elem_bytes, a);
                emit_sg_load(&mut s, &format!("sg_b_{step_id}"), b_ty, b_elem_bytes, b);
                s.emit(&format!(
                    "simdgroup_multiply_accumulate(sg_acc_{id}, sg_a_{step_id}, sg_b_{step_id}, sg_acc_{id});"
                ));
                Ok(MslMmaAcc::Simdgroup8x8 { spec, id })
            }
            (MslVersion::Metal4_0, MslMmaAcc::NaxMatmul2d { id, .. }) => {
                if let Some(decl) = s.nax_descs.iter_mut().find(|d| d.id == id) {
                    if decl.finalized
                        && (decl.a_trans != a_trans
                            || decl.b_trans != b_trans
                            || decl.a_space != a_space
                            || decl.b_space != b_space
                            || decl.a_extents != a_extents
                            || decl.b_extents != b_extents)
                    {
                        return Err(format!(
                            "inconsistent NAX operand descriptor for accumulator {id}: \
                             expected (trans=({}, {}), space=({:?}, {:?}), extents=({:?}, {:?})), \
                             got (trans=({a_trans}, {b_trans}), space=({a_space:?}, {b_space:?}), extents=({a_extents:?}, {b_extents:?}))",
                            decl.a_trans,
                            decl.b_trans,
                            decl.a_space,
                            decl.b_space,
                            decl.a_extents,
                            decl.b_extents
                        ));
                    }
                    decl.a_trans = a_trans;
                    decl.b_trans = b_trans;
                    decl.a_space = a_space;
                    decl.b_space = b_space;
                    decl.a_extents = a_extents;
                    decl.b_extents = b_extents;
                    decl.finalized = true;
                }
                let (a_d0, a_d1) = if a_trans { (spec.m, spec.k) } else { (spec.k, spec.m) };
                let (b_d0, b_d1) = if b_trans { (spec.k, spec.n) } else { (spec.n, spec.k) };

                let emit_nax_tensor = |s: &mut MslState,
                                       prefix: &str,
                                       type_alias: &str,
                                       ext_alias: &str,
                                       ty: &str,
                                       elem_bytes: u32,
                                       d0: u32,
                                       d1: u32,
                                       op: &MmaOperand<Self>| {
                    match op {
                        MmaOperand::SmemTile {
                            offset,
                            row_stride_bytes,
                            ..
                        } => {
                            let ptr = s.smem_byte_ptr_expr(*offset);
                            let stride_elems = *row_stride_bytes / elem_bytes;
                            if stride_elems == d0 {
                                s.emit(&format!(
                                    "{type_alias} {prefix}_{step_id}(reinterpret_cast<threadgroup {ty}*>({ptr}), {ext_alias}());"
                                ));
                            } else {
                                s.emit(&format!(
                                    "{type_alias} {prefix}_full_{step_id}(reinterpret_cast<threadgroup {ty}*>({ptr}), {ext_alias}());"
                                ));
                                s.emit(&format!(
                                    "auto {prefix}_{step_id} = {prefix}_full_{step_id}.slice<{d0}, {d1}>(0, 0);"
                                ));
                            }
                        }
                        MmaOperand::DeviceTensorTile {
                            base,
                            byte_offset,
                            rows,
                            row_stride_elems,
                            ..
                        } => {
                            let ptr = s.global_byte_ptr_u64_expr(*base, *byte_offset);
                            s.emit(&format!(
                                "{type_alias} {prefix}_full_{step_id}(const_cast<device {ty}*>(reinterpret_cast<device const {ty}*>({ptr})), metal::dextents<int32_t, 2>(int32_t(u32_{}), int32_t(u32_{})));",
                                row_stride_elems.0, rows.0
                            ));
                            s.emit(&format!(
                                "auto {prefix}_{step_id} = {prefix}_full_{step_id}.slice<{d0}, {d1}>(0, 0);"
                            ));
                        }
                        MmaOperand::OpaqueFragment(_) => unreachable!("rejected above"),
                    }
                };

                emit_nax_tensor(
                    &mut s,
                    "nax_ta",
                    &format!("nax_ta_t_{id}"),
                    &format!("nax_ta_ext_{id}"),
                    a_ty,
                    a_elem_bytes,
                    a_d0,
                    a_d1,
                    a,
                );
                emit_nax_tensor(
                    &mut s,
                    "nax_tb",
                    &format!("nax_tb_t_{id}"),
                    &format!("nax_tb_ext_{id}"),
                    b_ty,
                    b_elem_bytes,
                    b_d0,
                    b_d1,
                    b,
                );
                s.emit(&format!(
                    "nax_op_{id}.run(nax_ta_{step_id}, nax_tb_{step_id}, nax_acc_{id});"
                ));
                Ok(MslMmaAcc::NaxMatmul2d { spec, id })
            }
            _ => Err(format!("mismatched Metal MMA accumulator for spec {spec:?}")),
        }
    }

    fn mma_fold_s32_to_f32(
        &self,
        s32_spec: MmaSpec,
        f32_spec: MmaSpec,
        acc_s32: &mut Self::MmaAcc,
        acc_f32: &mut Self::MmaAcc,
        scales: crate::MmaFoldScales<Self>,
    ) -> Result<(), String> {
        {
            let s = self.state.borrow();
            if s.version != MslVersion::Metal4_0 {
                return Err(
                    "mma_fold_s32_to_f32 requires Metal 4.0 NAX cooperative_tensor accumulators"
                        .to_string(),
                );
            }
            validate_mma_spec(s.version, s32_spec)?;
            validate_mma_spec(s.version, f32_spec)?;
        }
        if s32_spec.acc != MmaElem::S32 || f32_spec.acc != MmaElem::F32 {
            return Err(format!(
                "mma_fold_s32_to_f32 requires (S32, F32) accumulators, got ({:?}, {:?})",
                s32_spec.acc, f32_spec.acc
            ));
        }
        if s32_spec.m != f32_spec.m || s32_spec.n != f32_spec.n {
            return Err(format!(
                "mma_fold_s32_to_f32 shape mismatch: {}x{} vs {}x{}",
                s32_spec.m, s32_spec.n, f32_spec.m, f32_spec.n
            ));
        }
        match (acc_s32, acc_f32) {
            (
                MslMmaAcc::NaxMatmul2d { id: s32_id, .. },
                MslMmaAcc::NaxMatmul2d { id: f32_id, .. },
            ) => {
                // Astra mwvp53 #1: synchronize the F32 destination descriptor's
                // `(m, n, k, a_trans, b_trans, a_space, b_space, extents, simdgroups)`
                // with the finalized S32 descriptor so both `cooperative_tensor`
                // accumulators share identical `matmul2d_descriptor` geometry and
                // local element slot mapping.
                {
                    let mut s = self.state.borrow_mut();
                    if let Some(s32_decl) = s.nax_descs.iter().find(|d| d.id == *s32_id).cloned() {
                        if let Some(f32_decl) = s.nax_descs.iter_mut().find(|d| d.id == *f32_id) {
                            if !f32_decl.finalized {
                                f32_decl.spec.m = s32_decl.spec.m;
                                f32_decl.spec.n = s32_decl.spec.n;
                                f32_decl.spec.k = s32_decl.spec.k;
                                f32_decl.a_trans = s32_decl.a_trans;
                                f32_decl.b_trans = s32_decl.b_trans;
                                f32_decl.a_space = s32_decl.a_space;
                                f32_decl.b_space = s32_decl.b_space;
                                f32_decl.a_extents = s32_decl.a_extents;
                                f32_decl.b_extents = s32_decl.b_extents;
                                f32_decl.simdgroups = s32_decl.simdgroups;
                                f32_decl.finalized = true;
                            }
                        }
                    }
                }
                match scales {
                crate::MmaFoldScales::Uniform {
                    scale_a,
                    scale_b,
                    bias,
                } => {
                    let scale = self.mul_f32(scale_a, scale_b);
                    let mut s = self.state.borrow_mut();
                    let tmp = s.fresh_tmp();
                    let fold_expr = match bias {
                        Some(bias) => format!(
                            "fma(float(nax_acc_{s32_id}[nax_fi_{tmp}]), f32_{}, nax_acc_{f32_id}[nax_fi_{tmp}]) + f32_{}",
                            scale.0, bias.0
                        ),
                        None => format!(
                            "fma(float(nax_acc_{s32_id}[nax_fi_{tmp}]), f32_{}, nax_acc_{f32_id}[nax_fi_{tmp}])",
                            scale.0
                        ),
                    };
                    s.emit("#pragma unroll");
                    s.emit(&format!(
                        "for (uint16_t nax_fi_{tmp} = 0; nax_fi_{tmp} < nax_acc_{s32_id}.get_capacity(); ++nax_fi_{tmp}) {{ if (nax_acc_{s32_id}.is_valid_element(nax_fi_{tmp})) {{ nax_acc_{f32_id}[nax_fi_{tmp}] = {fold_expr}; nax_acc_{s32_id}[nax_fi_{tmp}] = 0; }} }}"
                    ));
                    Ok(())
                }
                crate::MmaFoldScales::PerRowColGlobal {
                    scale_a_base,
                    scale_a_byte_off,
                    scale_b_base,
                    scale_b_byte_off,
                    bias,
                } => {
                    let sa_off64 = self.cvt_u32_to_u64(scale_a_byte_off);
                    let sb_off64 = self.cvt_u32_to_u64(scale_b_byte_off);
                    let bias64 = bias.map(|(b_base, b_off, b_stride)| {
                        (b_base, self.cvt_u32_to_u64(b_off), b_stride)
                    });
                    let mut s = self.state.borrow_mut();
                    let tmp = s.fresh_tmp();
                    let sa_ptr = s.global_byte_ptr_u64_expr(scale_a_base, sa_off64);
                    let sb_ptr = s.global_byte_ptr_u64_expr(scale_b_base, sb_off64);
                    let bias_expr = bias64
                        .map(|(b_base, b_off64, b_stride)| {
                            let bp = s.global_byte_ptr_u64_expr(b_base, b_off64);
                            format!(
                                " + *reinterpret_cast<device const float*>({bp} + (ulong(nax_r_{tmp}) * ulong(u32_{}) + ulong(nax_c_{tmp})) * 4ul)",
                                b_stride.0
                            )
                        })
                        .unwrap_or_default();
                    s.emit("#pragma unroll");
                    s.emit(&format!(
                        "for (uint16_t nax_fi_{tmp} = 0; nax_fi_{tmp} < nax_acc_{s32_id}.get_capacity(); ++nax_fi_{tmp}) {{ if (nax_acc_{s32_id}.is_valid_element(nax_fi_{tmp})) {{ auto nax_ix_{tmp} = nax_acc_{s32_id}.get_multidimensional_index(nax_fi_{tmp}); const uint nax_c_{tmp} = uint(nax_ix_{tmp}[0]); const uint nax_r_{tmp} = uint(nax_ix_{tmp}[1]); const float nax_sa_{tmp} = *reinterpret_cast<device const float*>({sa_ptr} + ulong(nax_r_{tmp}) * 4ul); const float nax_sb_{tmp} = *reinterpret_cast<device const float*>({sb_ptr} + ulong(nax_c_{tmp}) * 4ul); nax_acc_{f32_id}[nax_fi_{tmp}] = fma(float(nax_acc_{s32_id}[nax_fi_{tmp}]), nax_sa_{tmp} * nax_sb_{tmp}, nax_acc_{f32_id}[nax_fi_{tmp}]){bias_expr}; nax_acc_{s32_id}[nax_fi_{tmp}] = 0; }} }}"
                    ));
                    Ok(())
                }
                crate::MmaFoldScales::PerRowColShared {
                    scale_a_smem_off,
                    scale_b_smem_off,
                    min_bias,
                } => {
                    let mut s = self.state.borrow_mut();
                    let tmp = s.fresh_tmp();
                    let sa_ptr = s.smem_byte_ptr_expr(scale_a_smem_off);
                    let sb_ptr = s.smem_byte_ptr_expr(scale_b_smem_off);
                    let fold_rhs = match min_bias {
                        Some((sum_a_off, bias_b_off)) => {
                            let sum_a_ptr = s.smem_byte_ptr_expr(sum_a_off);
                            let bias_b_ptr = s.smem_byte_ptr_expr(bias_b_off);
                            format!(
                                "fma(*reinterpret_cast<threadgroup const float*>({bias_b_ptr} + nax_c_{tmp} * 4u), *reinterpret_cast<threadgroup const float*>({sum_a_ptr} + nax_r_{tmp} * 4u), fma(float(nax_acc_{s32_id}[nax_fi_{tmp}]), nax_sa_{tmp} * nax_sb_{tmp}, nax_acc_{f32_id}[nax_fi_{tmp}]))"
                            )
                        }
                        None => format!(
                            "fma(float(nax_acc_{s32_id}[nax_fi_{tmp}]), nax_sa_{tmp} * nax_sb_{tmp}, nax_acc_{f32_id}[nax_fi_{tmp}])"
                        ),
                    };
                    s.emit("#pragma unroll");
                    s.emit(&format!(
                        "for (uint16_t nax_fi_{tmp} = 0; nax_fi_{tmp} < nax_acc_{s32_id}.get_capacity(); ++nax_fi_{tmp}) {{ if (nax_acc_{s32_id}.is_valid_element(nax_fi_{tmp})) {{ auto nax_ix_{tmp} = nax_acc_{s32_id}.get_multidimensional_index(nax_fi_{tmp}); const uint nax_c_{tmp} = uint(nax_ix_{tmp}[0]); const uint nax_r_{tmp} = uint(nax_ix_{tmp}[1]); const float nax_sa_{tmp} = *reinterpret_cast<threadgroup const float*>({sa_ptr} + nax_r_{tmp} * 4u); const float nax_sb_{tmp} = *reinterpret_cast<threadgroup const float*>({sb_ptr} + nax_c_{tmp} * 4u); nax_acc_{f32_id}[nax_fi_{tmp}] = {fold_rhs}; nax_acc_{s32_id}[nax_fi_{tmp}] = 0; }} }}"
                    ));
                    Ok(())
                }
                crate::MmaFoldScales::Fragment2x2 { .. } => Err(
                    "mma_fold_s32_to_f32 Fragment2x2 is PTX-specific; use Uniform, PerRowColGlobal, or PerRowColShared on Metal 4 NAX cooperative_tensor".to_string(),
                ),
            }
            }
            _ => Err(
                "mma_fold_s32_to_f32 requires Metal 4.0 NAX cooperative_tensor accumulators"
                    .to_string(),
            ),
        }
    }

    fn mma_store_shared(
        &self,
        spec: MmaSpec,
        acc: &Self::MmaAcc,
        smem_offset: Self::U32,
        row_stride_bytes: Self::U32,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        validate_mma_spec(s.version, spec)?;
        let ptr = s.smem_byte_ptr_expr(smem_offset);
        match acc {
            MslMmaAcc::Simdgroup8x8 { id, .. } => {
                s.emit(&format!(
                    "simdgroup_store(sg_acc_{id}, reinterpret_cast<threadgroup float*>({ptr}), ulong(u32_{} / 4u));",
                    row_stride_bytes.0
                ));
                Ok(())
            }
            MslMmaAcc::NaxMatmul2d { id, .. } => {
                let acc_ty = msl_elem_type(spec.acc)?;
                let tmp = s.fresh_tmp();
                s.emit(&format!(
                    "auto nax_smem_full_{tmp} = metal::tensor<threadgroup {acc_ty}, metal::dextents<int32_t, 2>, metal::tensor_inline>(reinterpret_cast<threadgroup {acc_ty}*>({ptr}), metal::dextents<int32_t, 2>(int32_t(u32_{} / 4u), {}));",
                    row_stride_bytes.0, spec.m
                ));
                s.emit(&format!(
                    "auto nax_smem_dst_{tmp} = nax_smem_full_{tmp}.slice<{}, {}>(0, 0);",
                    spec.n, spec.m
                ));
                s.emit(&format!("nax_acc_{id}.store(nax_smem_dst_{tmp});"));
                Ok(())
            }
        }
    }

    fn mma_store_global_masked(
        &self,
        spec: MmaSpec,
        acc: &Self::MmaAcc,
        dst_base: Self::U64,
        dst_byte_offset: Self::U32,
        row_stride_bytes: Self::U64,
        valid_m: Self::U32,
        valid_n: Self::U32,
    ) -> Result<(), String> {
        let version = self.state.borrow().version;
        validate_mma_spec(version, spec)?;

        // Metal 4.0 NAX: zero-TG-SRAM, zero-barrier register-resident cooperative_tensor store.
        if let MslMmaAcc::NaxMatmul2d { id, .. } = *acc {
            let acc_ty = msl_elem_type(spec.acc)?;
            let mut s = self.state.borrow_mut();
            s.mark_buf_written(dst_base);
            let dst_ptr = s.global_byte_ptr_expr(dst_base, dst_byte_offset);
            let stride_expr = s.base_expr(row_stride_bytes);
            let store_qual = s.global_store_qual(dst_base);
            let is_sys_coherent = s.base_coherence(dst_base).is_system_coherent();
            let epi = s.fresh_tmp();
            if !is_sys_coherent {
                s.emit(&format!(
                    "if (u32_{} >= {}u && u32_{} >= {}u && ({stride_expr} / 4ul) <= 2147483647ul) {{",
                    valid_m.0, spec.m, valid_n.0, spec.n
                ));
                s.indent += 1;
                s.emit(&format!(
                    "auto nax_full_{epi} = metal::tensor<device {acc_ty}, metal::dextents<int32_t, 2>, metal::tensor_inline>(reinterpret_cast<device {acc_ty}*>({dst_ptr}), metal::dextents<int32_t, 2>(int32_t({stride_expr} / 4ul), {}));",
                    spec.m
                ));
                s.emit(&format!(
                    "auto nax_dst_{epi} = nax_full_{epi}.slice<{}, {}>(0, 0);",
                    spec.n, spec.m
                ));
                s.emit(&format!("nax_acc_{id}.store(nax_dst_{epi});"));
                s.indent -= 1;
                s.emit("} else {");
                s.indent += 1;
            }
            s.emit("#pragma unroll");
            s.emit(&format!(
                "for (uint16_t epi_i_{epi} = 0; epi_i_{epi} < nax_acc_{id}.get_capacity(); ++epi_i_{epi}) {{"
            ));
            s.indent += 1;
            s.emit(&format!("if (nax_acc_{id}.is_valid_element(epi_i_{epi})) {{"));
            s.indent += 1;
            s.emit(&format!(
                "auto epi_ix_{epi} = nax_acc_{id}.get_multidimensional_index(epi_i_{epi});"
            ));
            s.emit(&format!("const uint epi_c_{epi} = uint(epi_ix_{epi}[0]);"));
            s.emit(&format!("const uint epi_r_{epi} = uint(epi_ix_{epi}[1]);"));
            s.emit(&format!(
                "if (epi_r_{epi} < u32_{} && epi_c_{epi} < u32_{}) {{",
                valid_m.0, valid_n.0
            ));
            s.indent += 1;
            s.emit(&format!(
                "const ulong epi_off_{epi} = ulong(epi_r_{epi}) * {stride_expr} + ulong(epi_c_{epi}) * 4ul;"
            ));
            s.emit(&format!(
                "*reinterpret_cast<{store_qual} {acc_ty}*>({dst_ptr} + epi_off_{epi}) = nax_acc_{id}[epi_i_{epi}];"
            ));
            s.indent -= 1;
            s.emit("}");
            s.indent -= 1;
            s.emit("}");
            s.indent -= 1;
            s.emit("}");
            if !is_sys_coherent {
                s.indent -= 1;
                s.emit("}");
            }
            return Ok(());
        }

        // Metal 3.2 simdgroup_matrix: direct store on full interior tiles,
        // reused per-simdgroup staging + simdgroup_barrier on boundary tails
        // (zero inter-simdgroup races and zero threadgroup barrier divergence).
        let MslMmaAcc::Simdgroup8x8 { id, .. } = *acc else {
            return Err(format!("mismatched Metal MMA accumulator for spec {spec:?}"));
        };
        let tile_elems = spec.m * spec.n;
        let per_sg_bytes = tile_elems * 4;
        let num_sgs = self
            .state
            .borrow()
            .meta
            .map(|m| m.block_threads.div_ceil(32))
            .unwrap_or(1)
            .max(1);
        let stage_off = {
            let existing = self.state.borrow().mma_epilogue_stage;
            match existing {
                Some((off, bytes)) if bytes >= per_sg_bytes => off,
                _ => {
                    let off = self.shared_alloc("mma_epilogue_stage", 16, num_sgs * per_sg_bytes);
                    self.state.borrow_mut().mma_epilogue_stage = Some((off, per_sg_bytes));
                    off
                }
            }
        };

        let mut s = self.state.borrow_mut();
        s.mark_buf_written(dst_base);
        s.uses_simd_lane = true;
        if num_sgs > 1 {
            s.uses_simdgroup_id = true;
        }
        let dst_ptr = s.global_byte_ptr_expr(dst_base, dst_byte_offset);
        let stride_expr = s.base_expr(row_stride_bytes);
        let stage_base_ptr = s.smem_byte_ptr_expr(stage_off);
        let store_qual = s.global_store_qual(dst_base);
        let is_sys_coherent = s.base_coherence(dst_base).is_system_coherent();
        let epi = s.fresh_tmp();
        if !is_sys_coherent {
            s.emit(&format!(
                "if (u32_{} >= {}u && u32_{} >= {}u) {{",
                valid_m.0, spec.m, valid_n.0, spec.n
            ));
            s.indent += 1;
            s.emit(&format!(
                "simdgroup_store(sg_acc_{id}, reinterpret_cast<device float*>({dst_ptr}), {stride_expr} / 4ul);"
            ));
            s.indent -= 1;
            s.emit("} else {");
            s.indent += 1;
        }
        if num_sgs > 1 {
            s.emit(&format!(
                "threadgroup float* epi_sg_{epi} = reinterpret_cast<threadgroup float*>({stage_base_ptr} + simd_id * {per_sg_bytes}u);"
            ));
        } else {
            s.emit(&format!(
                "threadgroup float* epi_sg_{epi} = reinterpret_cast<threadgroup float*>({stage_base_ptr});"
            ));
        }
        s.emit(&format!(
            "simdgroup_store(sg_acc_{id}, epi_sg_{epi}, {}ul);",
            spec.n
        ));
        s.emit("simdgroup_barrier(mem_flags::mem_threadgroup);");
        s.emit(&format!(
            "for (uint epi_i_{epi} = simd_lane; epi_i_{epi} < {tile_elems}u; epi_i_{epi} += 32u) {{"
        ));
        s.indent += 1;
        s.emit(&format!("const uint epi_r_{epi} = epi_i_{epi} / {}u;", spec.n));
        s.emit(&format!("const uint epi_c_{epi} = epi_i_{epi} % {}u;", spec.n));
        s.emit(&format!(
            "if (epi_r_{epi} < u32_{} && epi_c_{epi} < u32_{}) {{",
            valid_m.0, valid_n.0
        ));
        s.indent += 1;
        s.emit(&format!(
            "const ulong epi_off_{epi} = ulong(epi_r_{epi}) * {stride_expr} + ulong(epi_c_{epi}) * 4ul;"
        ));
        s.emit(&format!(
            "*reinterpret_cast<{store_qual} float*>({dst_ptr} + epi_off_{epi}) = epi_sg_{epi}[epi_i_{epi}];"
        ));
        s.indent -= 1;
        s.emit("}");
        s.indent -= 1;
        s.emit("}");
        s.emit("simdgroup_barrier(mem_flags::mem_threadgroup);");
        if !is_sys_coherent {
            s.indent -= 1;
            s.emit("}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_atomics_use_valid_msl32_seq_cst_coherent_device_and_strong_cas() {
        let e = MslEmitter::new(
            MslVersion::Metal3_2,
            "rt5_msl32_atomics",
            DirectLaunchAbi::new(1, 0),
        );
        let base = e.load_buf_base(0);
        let off = e.const_u32(0);

        let loaded = e
            .load_acquire_u64(MemScope::Device, base, off)
            .expect("device load_acquire_u64");
        e.store_release_u64(MemScope::Device, base, off, loaded)
            .expect("device store_release_u64");
        let cmp = e.const_u32(1);
        let val = e.const_u32(2);
        let _old = e
            .atomic_rmw_u32(AtomicRmw::CasU32, MemScope::Device, base, off, val, Some(cmp))
            .expect("device CasU32");

        let msl = e.try_finish().expect("try_finish");

        // Device-scope atomics must not emit system-scope casts or unsupported
        // 64-bit `atomic_ulong` load/store calls.
        assert!(
            !msl.contains("static_cast<thread_scope>"),
            "device-scope MSL must not emit static_cast<thread_scope>:\n{msl}"
        );
        assert!(
            !msl.contains("coherent(system)"),
            "device-scope MSL must not emit coherent(system):\n{msl}"
        );
        assert!(
            !msl.contains("atomic_ulong"),
            "MSL 3.2 rejects atomic_load/store_explicit on atomic_ulong:\n{msl}"
        );

        // Must emit volatile coherent(device) device ulong* acquire/release paired
        // with seq_cst device fence and coherent(device) buffer qualification.
        assert!(
            msl.contains("#pragma METAL internals : enable"),
            "expected METAL internals pragma for coherent(device) + seq_cst:\n{msl}"
        );
        assert!(
            msl.contains("coherent(device) device uint8_t* buf_0 [[buffer(0)]]"),
            "expected coherent(device) buffer qualification:\n{msl}"
        );
        assert!(
            msl.contains("*reinterpret_cast<const volatile coherent(device) device ulong*>(buf_0)"),
            "expected volatile coherent(device) device ulong* acquire load:\n{msl}"
        );
        assert!(
            msl.contains("*reinterpret_cast<volatile coherent(device) device ulong*>(buf_0) = u64_0;"),
            "expected volatile coherent(device) device ulong* release store:\n{msl}"
        );
        assert!(
            msl.contains("atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);"),
            "expected seq_cst device-scope atomic_thread_fence:\n{msl}"
        );

        // Strong CAS retry loop on top of atomic_compare_exchange_weak_explicit.
        assert!(
            msl.contains("while (!atomic_compare_exchange_weak_explicit(reinterpret_cast<device atomic_uint*>(buf_0), &u32_"),
            "expected strong-CAS retry loop around atomic_compare_exchange_weak_explicit:\n{msl}"
        );
        assert!(
            msl.contains("== u32_1) {}"),
            "expected strong-CAS loop to retry only on spurious failure (old == expected):\n{msl}"
        );
    }

    #[test]
    fn system_scope_atomics_emit_coherent_system_and_air_scope_3() {
        let e = MslEmitter::new(
            MslVersion::Metal3_2,
            "as22_system_scope",
            DirectLaunchAbi::new(2, 0),
        );
        let base = e.load_buf_base(0);
        let off = e.const_u32(0);
        let v32 = e.const_u32(7);

        let loaded = e
            .load_acquire_u64(MemScope::System, base, off)
            .expect("MemScope::System load_acquire_u64");
        e.store_release_u64(MemScope::System, base, off, loaded)
            .expect("MemScope::System store_release_u64");
        let _old = e
            .atomic_rmw_u32(AtomicRmw::AddU32, MemScope::System, base, off, v32, None)
            .expect("MemScope::System atomic_rmw_u32");

        // A buffer touched by both Device and System scopes must promote to coherent(system).
        let mixed = e.load_buf_base(1);
        let _ = e
            .load_acquire_u64(MemScope::Device, mixed, off)
            .expect("Device load on mixed buf");
        let _ = e
            .atomic_rmw_u32(AtomicRmw::ExchU32, MemScope::System, mixed, off, v32, None)
            .expect("System RMW on mixed buf");

        let msl = e.try_finish().expect("try_finish");
        assert!(
            msl.contains("#pragma METAL internals : enable"),
            "expected METAL internals pragma for coherent(system):\n{msl}"
        );
        assert!(
            msl.contains("coherent(system) device uint8_t* buf_0 [[buffer(0)]]"),
            "expected coherent(system) parameter qualification on buf_0:\n{msl}"
        );
        assert!(
            msl.contains("coherent(system) device uint8_t* buf_1 [[buffer(1)]]"),
            "expected mixed Device+System buffer buf_1 to promote to coherent(system):\n{msl}"
        );
        assert!(
            msl.contains("*reinterpret_cast<const volatile coherent(system) device ulong*>(buf_0)"),
            "expected volatile coherent(system) device ulong* acquire load:\n{msl}"
        );
        assert!(
            msl.contains("*reinterpret_cast<volatile coherent(system) device ulong*>(buf_0) = u64_0;"),
            "expected volatile coherent(system) device ulong* release store:\n{msl}"
        );
        assert!(
            msl.contains("atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));"),
            "expected seq_cst AIR scope 3 atomic_thread_fence:\n{msl}"
        );
        assert!(
            !msl.contains("atomic_ulong"),
            "MSL 3.2 rejects atomic_load/store_explicit on atomic_ulong:\n{msl}"
        );
    }

    #[test]
    fn abi_ceilings_fail_closed_for_threadgroup_memory_and_buffer_slots() {
        // Exact 32 KiB succeeds.
        let ok_smem = MslEmitter::new(
            MslVersion::Metal3_2,
            "smem_exact_32k",
            DirectLaunchAbi::new(0, 0),
        );
        let _ = ok_smem.shared_alloc("tile", 16, METAL_MAX_THREADGROUP_MEMORY_BYTES);
        assert!(ok_smem.try_finish().is_ok());

        // > 32 KiB fails closed.
        let over_smem = MslEmitter::new(
            MslVersion::Metal3_2,
            "smem_over_32k",
            DirectLaunchAbi::new(0, 0),
        );
        let _ = over_smem.shared_alloc("tile", 16, METAL_MAX_THREADGROUP_MEMORY_BYTES + 16);
        let err = over_smem
            .try_finish()
            .expect_err("threadgroup memory > 32 KiB must fail closed");
        assert!(err.contains("32768") || err.contains("32 KiB"), "unexpected error: {err}");

        // Exact 31 buffer slots succeeds.
        let ok_bufs = MslEmitter::new(
            MslVersion::Metal3_2,
            "bufs_exact_31",
            DirectLaunchAbi::new(METAL_MAX_BUFFER_SLOTS, 0),
        );
        for i in 0..METAL_MAX_BUFFER_SLOTS {
            let _ = ok_bufs.load_buf_base(i);
        }
        assert!(ok_bufs.try_finish().is_ok());

        // 32 buffer slots fails closed.
        let over_bufs = MslEmitter::new(
            MslVersion::Metal3_2,
            "bufs_over_31",
            DirectLaunchAbi::new(METAL_MAX_BUFFER_SLOTS + 1, 0),
        );
        let err = over_bufs
            .try_finish()
            .expect_err("buffer slots > 31 must fail closed");
        assert!(err.contains("31"), "unexpected error: {err}");

        // 31 buffers + seismic_words = 32 slots fails closed.
        let over_direct = MslEmitter::new(
            MslVersion::Metal3_2,
            "direct_over_31",
            DirectLaunchAbi {
                buffer_count: 31,
                word_count: 1,
            },
        );
        let err_direct = over_direct
            .try_finish()
            .expect_err("DirectLaunchAbi > 31 slots must fail closed");
        assert!(err_direct.contains("31"), "unexpected error: {err_direct}");
    }

    #[test]
    fn nested_block_ssa_declarations_hoist_to_function_scope_and_shifts_mask_mod_32() {
        let e = MslEmitter::new(
            MslVersion::Metal3_2,
            "rt11_msl_scope_and_shifts",
            DirectLaunchAbi::new(1, 1),
        );
        let base = e.load_buf_base(0);
        let z = e.const_u32(0);
        let cond = e.cmp_u32(SimtCmp::Eq, e.tid_x(), z);
        let mut escaped_f32 = None;
        let mut escaped_ptr = None;
        e.if_else(
            cond,
            |b| {
                let ptr = b.add_base_u64(base, b.const_u64(4));
                let val = b.ld_global_f32(ptr, z);
                let shifted = b.shl_u32(b.const_u32(1), b.load_param_u32(0));
                let unshifted = b.shr_u32(shifted, b.load_param_u32(0));
                b.st_global_u32(base, z, unshifted);
                escaped_f32 = Some(val);
                escaped_ptr = Some(ptr);
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("if_else");
        let out_val = escaped_f32.expect("escaped f32");
        let out_ptr = escaped_ptr.expect("escaped ptr");
        e.st_global_f32(out_ptr, z, out_val);

        let msl = e.try_finish().expect("try_finish");
        assert!(
            msl.contains("    float f32_0 = 0.0f;\n"),
            "f32 declared inside if_else must be hoisted to function scope:\n{msl}"
        );
        assert!(
            msl.contains("    device uint8_t* ptr_0 = nullptr;\n"),
            "ptr declared inside if_else must be hoisted with finalized qualifier:\n{msl}"
        );
        assert!(
            msl.contains("        f32_0 = *reinterpret_cast<device const float*>(ptr_0);\n"),
            "nested assignment must not redeclare `const float f32_0`:\n{msl}"
        );
        assert!(
            msl.contains("<< (u32_") && msl.contains("& 31u)") && msl.contains(">> (u32_"),
            "MSL shl_u32/shr_u32 must mask shift count with `& 31u`:\n{msl}"
        );
    }

    #[test]
    fn as49_msl_system_coherent_emits_directly_before_release_fence() {
        let e = MslEmitter::new(
            MslVersion::Metal3_2,
            "as49_direct_coherent",
            DirectLaunchAbi::new(2, 0),
        );
        e.set_buffer_coherence(0, StorageCoherence::Awaited);
        e.set_buffer_coherence(1, StorageCoherence::Awaited);
        let payload = e.load_buf_base(0);
        let slot = e.load_buf_base(1);
        let z = e.const_u32(0);
        // Emit payload load & store BEFORE any MemScope::System atomic.
        let v = e.ld_global_u32(payload, z, false);
        e.st_global_u32(payload, z, v);
        e.store_release_u64(MemScope::System, slot, z, e.const_u64(7))
            .expect("store_release_u64");
        let msl = e.try_finish().expect("try_finish");
        assert!(
            msl.contains("*reinterpret_cast<const volatile coherent(system) device uint*>("),
            "AS-49: load before release fence must be emitted directly with const volatile coherent(system):\n{msl}"
        );
        assert!(
            msl.contains("*reinterpret_cast<volatile coherent(system) device uint*>("),
            "AS-49: store before release fence must be emitted directly with volatile coherent(system):\n{msl}"
        );
        assert!(
            msl.contains("coherent(system) device uint8_t*"),
            "AS-49: buffer parameter must be qualified coherent(system):\n{msl}"
        );
    }

    #[test]
    fn per_storage_coherence_keeps_device_local_buffers_cached_alongside_awaited() {
        let e = MslEmitter::new(
            MslVersion::Metal3_2,
            "per_storage_coherence",
            DirectLaunchAbi::new(3, 0),
        );
        e.set_buffer_coherence(0, StorageCoherence::Awaited);
        e.set_buffer_coherence(1, StorageCoherence::DeviceLocal);
        e.set_buffer_coherence(2, StorageCoherence::HostVisible);

        let awaited_buf = e.load_buf_base(0);
        let weights_buf = e.load_buf_base(1);
        let host_buf = e.load_buf_base(2);
        let z = e.const_u32(0);

        let _slot = e.load_acquire_u64(MemScope::System, awaited_buf, z).unwrap();
        let _w = e.ld_global_v4_u32(Window16B::verified(weights_buf, z, "msl_test"), true);
        let _h = e.ld_global_u32(host_buf, z, false);
        let msl = e.try_finish().expect("try_finish");

        // Awaited buffer 0 gets coherent(system) device uint8_t*.
        assert!(
            msl.contains("coherent(system) device uint8_t* buf_0 [[buffer(0)]]"),
            "awaited buf_0 must be coherent(system):\n{msl}"
        );
        // DeviceLocal weight buffer 1 MUST stay plain cached `device const uint8_t*`!
        assert!(
            msl.contains("device const uint8_t* buf_1 [[buffer(1)]]"),
            "DeviceLocal buf_1 must remain cached device const:\n{msl}"
        );
        assert!(
            !msl.contains("coherent(system) device const uint8_t* buf_1")
                && !msl.contains("coherent(system) device uint8_t* buf_1"),
            "DeviceLocal buf_1 must NOT be downgraded to coherent(system):\n{msl}"
        );
        // Load from DeviceLocal buf_1 must be plain cached `device const uint4*` (no volatile/coherent).
        assert!(
            msl.contains("*reinterpret_cast<device const uint4*>(buf_1)"),
            "DeviceLocal load from buf_1 must stay cached device const:\n{msl}"
        );
        // HostVisible read-only buffer 2 gets `coherent(system) device const uint8_t*` and non-volatile coherent load.
        assert!(
            msl.contains("coherent(system) device const uint8_t* buf_2 [[buffer(2)]]"),
            "HostVisible read-only buf_2 must be coherent(system) device const:\n{msl}"
        );
        assert!(
            msl.contains("*reinterpret_cast<const coherent(system) device uint*>(buf_2)"),
            "HostVisible load from buf_2 must be const coherent(system) device:\n{msl}"
        );
    }

    #[test]
    fn msl_barrier_explicit_emits_exact_single_scoped_barriers() {
        let e = MslEmitter::new(
            MslVersion::Metal3_2,
            "msl_barrier_explicit",
            DirectLaunchAbi::new(0, 0),
        );
        e.barrier_explicit(
            ExecScope::Workgroup,
            MemScope::Workgroup,
            MemOrder::AcqRel,
            MemDomain::Shared,
        );
        e.barrier_explicit(
            ExecScope::Workgroup,
            MemScope::Workgroup,
            MemOrder::AcqRel,
            MemDomain::Device,
        );
        e.barrier_explicit(
            ExecScope::Workgroup,
            MemScope::Workgroup,
            MemOrder::AcqRel,
            MemDomain::SharedAndDevice,
        );
        e.barrier_explicit(
            ExecScope::Subgroup,
            MemScope::Workgroup,
            MemOrder::AcqRel,
            MemDomain::Shared,
        );
        e.barrier_explicit(
            ExecScope::Subgroup,
            MemScope::Workgroup,
            MemOrder::AcqRel,
            MemDomain::SharedAndDevice,
        );
        let msl = e.try_finish().expect("try_finish");
        assert!(msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"), "{msl}");
        assert!(msl.contains("threadgroup_barrier(mem_flags::mem_device);"), "{msl}");
        assert!(
            msl.contains("threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);"),
            "SharedAndDevice must emit a single combined barrier:\n{msl}"
        );
        assert!(msl.contains("simdgroup_barrier(mem_flags::mem_threadgroup);"), "{msl}");
        assert!(
            msl.contains("simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);"),
            "Subgroup SharedAndDevice must emit a single combined barrier:\n{msl}"
        );
    }

    #[test]
    fn msl_scalar_coherence_propagates_across_select_u64_and_distinguishes_host_visible_vs_awaited() {
        let e = MslEmitter::new(
            MslVersion::Metal3_2,
            "msl_select_u64_coherence",
            DirectLaunchAbi::new(3, 1),
        );
        e.set_buffer_coherence(0, StorageCoherence::DeviceLocal);
        e.set_buffer_coherence(1, StorageCoherence::HostVisible);
        e.set_buffer_coherence(2, StorageCoherence::Awaited);

        let b_dev = e.load_buf_base(0);
        let b_host = e.load_buf_base(1);
        let b_wait = e.load_buf_base(2);
        let pred = e.cmp_u32(SimtCmp::Eq, e.const_u32(1), e.const_u32(1));
        let z = e.const_u32(0);

        // 1. select_u64 pattern (alloc_u64 + if_else assign_u64) between DeviceLocal and HostVisible:
        //    must promote to HostVisible (`const coherent(system) device uint*`), NOT volatile!
        let sel_host = e.alloc_u64(b_dev);
        e.if_else(
            pred,
            |b| {
                b.assign_u64(sel_host, b_host);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        assert!(e.is_base_system_coherent(sel_host));
        let v_host = e.ld_global_u32(sel_host, z, false);

        // 2. select_u64 pattern on a dynamically loaded scalar pointer marked via mark_ptr_system_coherent:
        //    must promote to Awaited (`const volatile coherent(system) device uint*`).
        let raw_ptr = e.load_param_u64(0);
        e.mark_ptr_system_coherent(raw_ptr);
        let sel_scalar = e.alloc_u64(e.const_u64(0));
        e.if_else(
            pred,
            |b| {
                b.assign_u64(sel_scalar, raw_ptr);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        assert!(e.is_base_system_coherent(sel_scalar));
        let v_scalar = e.ld_global_u32(sel_scalar, z, false);

        // 3. Awaited buffer carried through alloc_u64 stays Awaited (`volatile coherent(system)`).
        let carried_wait = e.alloc_u64(b_wait);
        assert!(e.is_base_system_coherent(carried_wait));
        let v_wait = e.ld_global_u32(carried_wait, z, false);

        let sum = e.add_u32(e.add_u32(v_host, v_scalar), v_wait);
        e.st_global_u32(b_dev, z, sum);

        let msl = e.try_finish().expect("try_finish");
        assert!(
            msl.contains("*reinterpret_cast<const coherent(system) device uint*>(ptr_0)"),
            "HostVisible select_u64 pointer must emit non-volatile coherent(system):\n{msl}"
        );
        assert!(
            msl.contains("*reinterpret_cast<const volatile coherent(system) device uint*>(u64_2)"),
            "Awaited scalar select_u64 pointer must emit volatile coherent(system):\n{msl}"
        );
        assert!(
            msl.contains("*reinterpret_cast<const volatile coherent(system) device uint*>(ptr_1)"),
            "Awaited carried buffer pointer must emit volatile coherent(system):\n{msl}"
        );
    }

    #[test]
    fn set_exact_math_toggles_metal_precise_transcendentals() {
        let emit_with = |exact: bool| -> String {
            let e = MslEmitter::new(
                MslVersion::Metal3_2,
                "exact_math_msl",
                DirectLaunchAbi::new(1, 0),
            );
            e.set_exact_math(exact);
            let out = e.load_buf_base(0);
            let x = e.const_f32(1.5);
            let a = e.exp_f32(x);
            let b = e.exp2_f32(a);
            let c = e.log_f32(b);
            let d = e.cos_f32(c);
            let f = e.sin_f32(d);
            let g = e.rsqrt_f32(f);
            let h = e.sqrt_f32(g);
            e.st_global_f32(out, e.const_u32(0), h);
            e.try_finish().expect("try_finish")
        };

        let fast = emit_with(false);
        assert!(
            !fast.contains("metal::precise::"),
            "Standard mode must NOT emit metal::precise:: transcendentals:\n{fast}"
        );
        assert!(fast.contains("exp(f32_"), "fast exp missing:\n{fast}");
        assert!(fast.contains("exp2(f32_"), "fast exp2 missing:\n{fast}");
        assert!(fast.contains("rsqrt(f32_"), "fast rsqrt missing:\n{fast}");

        let exact = emit_with(true);
        for name in [
            "metal::precise::exp(",
            "metal::precise::exp2(",
            "metal::precise::log(",
            "metal::precise::cos(",
            "metal::precise::sin(",
            "metal::precise::rsqrt(",
            "metal::precise::sqrt(",
        ] {
            assert!(
                exact.contains(name),
                "Exact mode must emit {name}:\n{exact}"
            );
        }
    }

    #[test]
    fn msl_constant_shift_bfloat2_pack_and_nax_static_padded_extents() {
        let e = MslEmitter::new(
            MslVersion::Metal4_0,
            "isa_wins_msl",
            DirectLaunchAbi::new(1, 0),
        );
        let base = e.load_buf_base(0);
        let z = e.const_u32(0);
        let x = e.ld_global_u32(base, z, false);
        let s1 = e.shl_u32(x, e.const_u32(4));
        let s2 = e.shr_u32(s1, e.const_u32(35)); // folds mod 32 -> 3
        let s3 = e.shr_i32(s2, e.const_u32(8));
        let dyn_s = e.shr_u32(s3, e.tid_x());
        let packed_bf16 = e
            .pack_f32x2_to_bf16x2_u32(e.const_f32(1.0), e.const_f32(-2.0))
            .expect("pack bf16");
        e.st_global_u32(base, z, e.xor_u32(dyn_s, packed_bf16));

        // Padded 32x32x32 BF16 SMEM tiles (64B + 16B = 80B = 40 elems) must use static extents, not dextents.
        let spec = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let smem_a = e.shared_alloc("a_pad", 16, 32 * 80);
        let smem_b = e.shared_alloc("b_pad", 16, 32 * 80);
        let acc = e.mma_zero(spec).expect("mma_zero");
        let a_op = MmaOperand::SmemTile {
            offset: smem_a,
            row_stride_bytes: 80,
            transpose: false,
            elem_dtype: MmaElem::BF16,
        };
        let b_op = MmaOperand::SmemTile {
            offset: smem_b,
            row_stride_bytes: 80,
            transpose: true,
            elem_dtype: MmaElem::BF16,
        };
        let _acc = e.mma_step(spec, &a_op, &b_op, acc, None).expect("mma_step");

        let msl = e.try_finish().expect("try_finish");
        assert!(msl.contains("<< 4u;"), "expected immediate << 4u:\n{msl}");
        assert!(msl.contains(">> 3u;"), "expected folded >> 3u:\n{msl}");
        assert!(msl.contains(">> 8u)"), "expected immediate signed >> 8u:\n{msl}");
        assert_eq!(
            msl.matches("& 31u").count(),
            1,
            "only the dynamic shift should emit & 31u:\n{msl}"
        );
        assert!(
            msl.contains("as_type<uint>(bfloat2(bfloat("),
            "pack_f32x2_to_bf16x2_u32 must emit bfloat2 vector pack:\n{msl}"
        );
        assert!(
            msl.contains("metal::extents<int32_t, 40, 32>"),
            "padded SMEM NAX tile must use static metal::extents<int32_t, 40, 32>:\n{msl}"
        );
        assert!(
            !msl.contains("metal::dextents"),
            "padded SMEM NAX tile must not degrade to runtime dextents:\n{msl}"
        );
    }

    #[test]
    fn msl_nax_mma_fold_s32_to_f32_folds_in_cooperative_tensor_without_tg_sram_or_barriers() {
        let e = MslEmitter::new(
            MslVersion::Metal4_0,
            "nax_fold_s32",
            DirectLaunchAbi::new(1, 0),
        );
        let s32_spec = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let f32_spec = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let smem_a = e.shared_alloc("a_s8", 16, 32 * 32);
        let smem_b = e.shared_alloc("b_s8", 16, 32 * 32);
        let acc_s32 = e.mma_zero(s32_spec).expect("s32 zero");
        let acc_f32 = e.mma_zero(f32_spec).expect("f32 zero");
        let a_op = MmaOperand::SmemTile {
            offset: smem_a,
            row_stride_bytes: 32,
            transpose: false,
            elem_dtype: MmaElem::S8,
        };
        let b_op = MmaOperand::SmemTile {
            offset: smem_b,
            row_stride_bytes: 32,
            transpose: true,
            elem_dtype: MmaElem::S8,
        };
        let mut acc_s32 = e
            .mma_step(s32_spec, &a_op, &b_op, acc_s32, None)
            .expect("nax s8 step");
        let mut acc_f32 = acc_f32;
        e.mma_fold_s32_to_f32(
            s32_spec,
            f32_spec,
            &mut acc_s32,
            &mut acc_f32,
            crate::MmaFoldScales::Uniform {
                scale_a: e.const_f32(0.25),
                scale_b: e.const_f32(0.5),
                bias: Some(e.const_f32(-0.125)),
            },
        )
        .expect("mma_fold_s32_to_f32");
        let msl = e.try_finish().expect("try_finish");
        assert!(
            msl.contains("fma(float(nax_acc_0[nax_fi_"),
            "expected in-register cooperative_tensor fma fold:\n{msl}"
        );
        assert!(
            msl.contains("nax_acc_0[nax_fi_") && msl.contains("] = 0;"),
            "expected in-register s32 accumulator zeroing:\n{msl}"
        );
        assert!(
            !msl.contains("threadgroup_barrier") && !msl.contains(".store("),
            "mma_fold_s32_to_f32 must emit 0 TG-SRAM stores and 0 barriers:\n{msl}"
        );
    }

    #[test]
    fn msl_nax_mma_fold_s32_to_f32_per_row_col_uses_multidimensional_index_and_rejects_fragment2x2() {
        let e = MslEmitter::new(
            MslVersion::Metal4_0,
            "nax_fold_row_col",
            DirectLaunchAbi::new(2, 0),
        );
        let s32_spec = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let f32_spec = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let mut acc_s32 = e.mma_zero(s32_spec).expect("s32 zero");
        let mut acc_f32 = e.mma_zero(f32_spec).expect("f32 zero");
        let sa_base = e.load_buf_base(0);
        let sb_base = e.load_buf_base(1);
        e.mma_fold_s32_to_f32(
            s32_spec,
            f32_spec,
            &mut acc_s32,
            &mut acc_f32,
            crate::MmaFoldScales::PerRowColGlobal {
                scale_a_base: sa_base,
                scale_a_byte_off: e.const_u32(0),
                scale_b_base: sb_base,
                scale_b_byte_off: e.const_u32(0),
                bias: None,
            },
        )
        .expect("PerRowColGlobal fold");
        // Fragment2x2 must fail closed on opaque NAX cooperative_tensor.
        let err = e
            .mma_fold_s32_to_f32(
                s32_spec,
                f32_spec,
                &mut acc_s32,
                &mut acc_f32,
                crate::MmaFoldScales::Fragment2x2 {
                    a_scales: [e.const_f32(1.0), e.const_f32(2.0)],
                    b_scales: [e.const_f32(1.0), e.const_f32(3.0)],
                    biases: None,
                },
            )
            .expect_err("Fragment2x2 must be rejected on Metal NAX");
        assert!(err.contains("Fragment2x2"), "unexpected error: {err}");
        let msl = e.try_finish().expect("try_finish");
        assert!(
            msl.contains("get_multidimensional_index"),
            "PerRowColGlobal must query cooperative_tensor coordinates:\n{msl}"
        );
        assert!(
            msl.contains("nax_sa_") && msl.contains("nax_sb_"),
            "PerRowColGlobal must load distinct per-row and per-col scales:\n{msl}"
        );
    }
}
