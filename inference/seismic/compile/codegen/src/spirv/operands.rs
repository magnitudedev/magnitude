//! Typed scalar and packed register handles shared by the emitter and its callers.

/// Either an immutable SSA ID or a `Function`-storage-class `OpVariable` pointer ID
/// (for mutable loop-carried cells and loop induction variables).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpirvRef {
    Ssa(u32),
    Var(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvU16(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvU32(pub SpirvRef);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvS32(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvU64(pub SpirvRef);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvF32(pub SpirvRef);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvF16x2(pub SpirvRef);

/// Packed 2×BF16 stored in a 32-bit unsigned integer SSA register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvBF16x2(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvPred(pub u32);
