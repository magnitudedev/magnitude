//! Typed register handles and verifier-backed allocation.

use super::*;
use std::fmt;

/// Register IDs are private to the Metal emitter. Format handles via `Display`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MslU16(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MslU32(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MslS32(pub(super) u32);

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
pub struct MslF32(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MslF16x2(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MslBF16x2(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MslPred(pub(super) u32);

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

impl MslState {
    /// Disjoint verifier [`ValueKey`] encoding for [`MslU64`] so `Scalar(id)`
    /// and `Ptr { id, .. }` never collide in `EmissionVerifier`.
    pub(super) fn u64_value_key(v: MslU64) -> Option<ValueKey> {
        match v {
            MslU64::Buf(_) => None,
            MslU64::Scalar(id) => Some(ValueKey::new(RegClass::U64, id << 1)),
            MslU64::Ptr { id, .. } => Some(ValueKey::new(RegClass::U64, (id << 1) | 1)),
        }
    }

    pub(super) fn use_u64(&mut self, v: MslU64) -> Uniformity {
        match Self::u64_value_key(v) {
            None => Uniformity::Workgroup,
            Some(key) => self.verifier.use_val(key),
        }
    }

    pub(super) fn fresh_u16(&mut self, uniformity: Uniformity) -> MslU16 {
        let id = self.u16_cnt;
        self.u16_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::U16, id), uniformity);
        MslU16(id)
    }

    pub(super) fn fresh_u32(&mut self, uniformity: Uniformity) -> MslU32 {
        let id = self.u32_cnt;
        self.u32_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::U32, id), uniformity);
        MslU32(id)
    }

    pub(super) fn fresh_u32_entry(&mut self, uniformity: Uniformity) -> MslU32 {
        let id = self.u32_cnt;
        self.u32_cnt += 1;
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::U32, id), uniformity);
        MslU32(id)
    }

    pub(super) fn fresh_u32_mut(&mut self, init_uniformity: Uniformity) -> MslU32 {
        let id = self.u32_cnt;
        self.u32_cnt += 1;
        self.verifier
            .define_mutable(ValueKey::new(RegClass::U32, id), init_uniformity);
        MslU32(id)
    }

    pub(super) fn fresh_s32(&mut self, uniformity: Uniformity) -> MslS32 {
        let id = self.s32_cnt;
        self.s32_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::S32, id), uniformity);
        MslS32(id)
    }

    pub(super) fn fresh_s32_entry(&mut self, uniformity: Uniformity) -> MslS32 {
        let id = self.s32_cnt;
        self.s32_cnt += 1;
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::S32, id), uniformity);
        MslS32(id)
    }

    fn alloc_scalar_u64(&mut self, coherence: StorageCoherence) -> u32 {
        let id = self.u64_cnt;
        self.u64_cnt += 1;
        debug_assert_eq!(self.scalar_coherence.len(), id as usize);
        self.scalar_coherence.push(coherence);
        id
    }

    pub(super) fn fresh_u64_scalar(
        &mut self,
        uniformity: Uniformity,
        coherence: StorageCoherence,
    ) -> MslU64 {
        let id = self.alloc_scalar_u64(coherence);
        self.verifier
            .define(ValueKey::new(RegClass::U64, id << 1), uniformity);
        MslU64::Scalar(id)
    }

    pub(super) fn fresh_u64_scalar_entry(
        &mut self,
        uniformity: Uniformity,
        coherence: StorageCoherence,
    ) -> MslU64 {
        let id = self.alloc_scalar_u64(coherence);
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::U64, id << 1), uniformity);
        MslU64::Scalar(id)
    }

    pub(super) fn fresh_u64_scalar_mut(
        &mut self,
        init_uniformity: Uniformity,
        coherence: StorageCoherence,
    ) -> MslU64 {
        let id = self.alloc_scalar_u64(coherence);
        self.verifier
            .define_mutable(ValueKey::new(RegClass::U64, id << 1), init_uniformity);
        MslU64::Scalar(id)
    }

    fn alloc_ptr_slot(&mut self, coherence: StorageCoherence) -> u32 {
        let id = self.ptr_cnt;
        self.ptr_cnt += 1;
        debug_assert_eq!(self.ptr_coherence.len(), id as usize);
        self.ptr_coherence.push(coherence);
        id
    }

    pub(super) fn fresh_ptr(
        &mut self,
        buf_ordinal: usize,
        uniformity: Uniformity,
        coherence: StorageCoherence,
    ) -> MslU64 {
        let id = self.alloc_ptr_slot(coherence);
        self.verifier
            .define(ValueKey::new(RegClass::U64, (id << 1) | 1), uniformity);
        MslU64::Ptr { id, buf_ordinal }
    }

    pub(super) fn fresh_ptr_mut(
        &mut self,
        buf_ordinal: usize,
        init_uniformity: Uniformity,
        coherence: StorageCoherence,
    ) -> MslU64 {
        let id = self.alloc_ptr_slot(coherence);
        self.verifier.define_mutable(
            ValueKey::new(RegClass::U64, (id << 1) | 1),
            init_uniformity,
        );
        MslU64::Ptr { id, buf_ordinal }
    }

    pub(super) fn fresh_f32(&mut self, uniformity: Uniformity) -> MslF32 {
        let id = self.f32_cnt;
        self.f32_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::F32, id), uniformity);
        MslF32(id)
    }

    pub(super) fn fresh_f32_entry(&mut self, uniformity: Uniformity) -> MslF32 {
        let id = self.f32_cnt;
        self.f32_cnt += 1;
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::F32, id), uniformity);
        MslF32(id)
    }

    pub(super) fn fresh_f32_mut(&mut self, init_uniformity: Uniformity) -> MslF32 {
        let id = self.f32_cnt;
        self.f32_cnt += 1;
        self.verifier
            .define_mutable(ValueKey::new(RegClass::F32, id), init_uniformity);
        MslF32(id)
    }

    pub(super) fn fresh_f16x2(&mut self, uniformity: Uniformity) -> MslF16x2 {
        let id = self.f16x2_cnt;
        self.f16x2_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::F16x2, id), uniformity);
        MslF16x2(id)
    }

    pub(super) fn fresh_f16x2_mut(&mut self, init_uniformity: Uniformity) -> MslF16x2 {
        let id = self.f16x2_cnt;
        self.f16x2_cnt += 1;
        self.verifier
            .define_mutable(ValueKey::new(RegClass::F16x2, id), init_uniformity);
        MslF16x2(id)
    }

    pub(super) fn fresh_bf16x2(&mut self, uniformity: Uniformity) -> MslBF16x2 {
        let id = self.bf16x2_cnt;
        self.bf16x2_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::BF16x2, id), uniformity);
        MslBF16x2(id)
    }

    pub(super) fn fresh_pred(&mut self, uniformity: Uniformity) -> MslPred {
        let id = self.pred_cnt;
        self.pred_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::Pred, id), uniformity);
        MslPred(id)
    }

    pub(super) fn fresh_pred_entry(&mut self, uniformity: Uniformity) -> MslPred {
        let id = self.pred_cnt;
        self.pred_cnt += 1;
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::Pred, id), uniformity);
        MslPred(id)
    }

    pub(super) fn fresh_mma(&mut self) -> u32 {
        let id = self.mma_cnt;
        self.mma_cnt += 1;
        id
    }

    pub(super) fn fresh_tmp(&mut self) -> u32 {
        let id = self.tmp_cnt;
        self.tmp_cnt += 1;
        id
    }
}
