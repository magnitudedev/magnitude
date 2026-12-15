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
//! - The typed SIMT adapter delegates leaf operations to the emission state.
//!   Structured control flow releases each borrow before calling the body.
//! - `16,384`-byte page alignment helpers for zero-copy UMA `MTLBuffer`s.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::lower::reference::WordFunctions;
use seismic_lang::reference_math::ReferenceRecipe;

use seismic_operand::{
    DeviceSpec, DialectVersionFloor, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
    MatrixLayoutTransparency, MatrixScaleSupport,
};

use crate::verify::{EmissionVerifier, RegClass, Uniformity, ValueKey, VerifyError};
use crate::{
    AtomicRmw, DirectLaunchAbi, ExecScope, KernelMeta, MemDomain, MemOrder, MemScope, MmaFragRole,
    MmaOperand, MmaScaleOperand, SimtBuilder, SimtCmp, StorageCoherence, Window16B,
};

mod abi;
mod address;
mod atomics;
mod builder;
mod control;
mod emitter;
mod float;
mod integer;
mod memory;
mod mma;
mod packed;
mod parameters;
mod registers;
mod ssa;
mod subgroup;
#[cfg(test)]
mod tests;

pub use abi::{
    METAL_MAX_BUFFER_SLOTS, METAL_MAX_THREADGROUP_MEMORY_BYTES, METAL_MAX_WORD_BYTES,
    METAL_UMA_PAGE_ALIGN_BYTES, MslFeature, MslVersion, align_up_uma_page, check_uma_page_aligned,
    is_uma_page_aligned,
};
pub use emitter::MslModule;
use mma::NaxDescDecl;
pub use mma::{MslMmaAcc, MslMmaFrag, validate_matrix_atom};
pub use registers::{MslBF16x2, MslF16x2, MslF32, MslPred, MslS32, MslU16, MslU32, MslU64};

/// Thin Apple Metal 3.2 / 4.0 MSL emitter implementing [`SimtBuilder`].
pub struct MslEmitter<'d> {
    state: RefCell<MslState>,
    matrix_support: crate::MatrixSupport<'d>,
    word_functions: RefCell<WordFunctions<(String, String)>>,
}

enum BodyStmt {
    Raw {
        indent: usize,
        line: String,
    },
    SsaDecl {
        indent: usize,
        ty: &'static str,
        zero: &'static str,
        name: String,
        expr: String,
        is_const: bool,
    },
    PtrDecl {
        indent: usize,
        id: u32,
        buf_ordinal: usize,
        expr: String,
    },
}

struct MslState {
    version: MslVersion,
    abi: DirectLaunchAbi,
    kernel_name: String,
    meta: Option<KernelMeta>,
    buf_written: HashSet<usize>,
    buf_coherent: HashSet<usize>,
    buf_coherence: Vec<StorageCoherence>,
    scalar_coherence: Vec<StorageCoherence>,
    ptr_coherence: Vec<StorageCoherence>,
    uses_metal_internals: bool,
    uses_e2m1_f32_lut: bool,
    uses_e2m1_f16_lut: bool,
    uses_tid_x: bool,
    uses_ctaid: bool,
    uses_simd_lane: bool,
    uses_simdgroup_id: bool,
    uses_nax_headers: bool,
    smem_total_bytes: u32,
    max_smem_align: u32,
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
    /// Planned per-simdgroup threadgroup staging buffer `(base_offset, total_bytes)`
    /// bound from [`PlannedSmemArena`] for Metal 3.x `simdgroup_matrix` masked
    /// boundary-tail stores.
    mma_epilogue_stage: Option<(MslU32, u32)>,
    prolog: String,
    body_stmts: Vec<BodyStmt>,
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
            buf_coherence: vec![StorageCoherence::DeviceLocal; abi.buffer_count],
            scalar_coherence: Vec::new(),
            ptr_coherence: Vec::new(),
            uses_metal_internals: false,
            uses_e2m1_f32_lut: false,
            uses_e2m1_f16_lut: false,
            uses_tid_x: false,
            uses_ctaid: false,
            uses_simd_lane: false,
            uses_simdgroup_id: false,
            uses_nax_headers: false,
            smem_total_bytes: 0,
            max_smem_align: 16,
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
            prolog: String::with_capacity(512),
            body_stmts: Vec::with_capacity(128),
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
}
