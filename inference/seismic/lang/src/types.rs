//! Scalar types shared by Seismic programs and execution.

use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DType {
    F32,
    BF16,
    F16,
    I32,
    U32,
    Bool,
    /// An unsigned 64-bit word: wrapping arithmetic and bitwise operations
    /// modulo 2^64 (hashes over token ids, wide row indices).
    U64,
}

impl DType {
    pub const ALL: [DType; 7] = [
        DType::F32,
        DType::BF16,
        DType::F16,
        DType::I32,
        DType::U32,
        DType::Bool,
        DType::U64,
    ];

    pub fn from_name(name: &str) -> Option<DType> {
        Some(match name {
            "f32" => DType::F32,
            "bf16" => DType::BF16,
            "f16" => DType::F16,
            "i32" => DType::I32,
            "u32" => DType::U32,
            "bool" => DType::Bool,
            "u64" => DType::U64,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::BF16 => "bf16",
            DType::F16 => "f16",
            DType::I32 => "i32",
            DType::U32 => "u32",
            DType::Bool => "bool",
            DType::U64 => "u64",
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, DType::F32 | DType::BF16 | DType::F16)
    }

    pub fn is_int(self) -> bool {
        matches!(self, DType::I32 | DType::U32 | DType::U64)
    }

    /// Inclusive mathematical range of an integer word dtype; `None` for
    /// non-integer dtypes.
    pub fn integer_bounds(self) -> Option<(i128, i128)> {
        Some(match self {
            DType::I32 => (i128::from(i32::MIN), i128::from(i32::MAX)),
            DType::U32 => (0, i128::from(u32::MAX)),
            DType::U64 => (0, i128::from(u64::MAX)),
            DType::F32 | DType::BF16 | DType::F16 | DType::Bool => return None,
        })
    }

    pub fn is_numeric(self) -> bool {
        self.is_float() || self.is_int()
    }

    pub const fn bytes(self) -> u32 {
        match self {
            DType::U64 => 8,
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::BF16 | DType::F16 => 2,
            DType::Bool => 1,
        }
    }

    /// Widening for arithmetic between two dtypes: exact for the narrow
    /// floats, none across kinds.
    pub fn promote(a: DType, b: DType) -> Option<DType> {
        if a == b {
            return Some(a);
        }
        if a.is_float() && b.is_float() {
            return Some(DType::F32);
        }
        None
    }

    /// Wire ordinal, stable across builds.
    pub(crate) fn ordinal(self) -> u8 {
        match self {
            DType::F32 => 0,
            DType::BF16 => 1,
            DType::F16 => 2,
            DType::I32 => 3,
            DType::U32 => 4,
            DType::Bool => 5,
            DType::U64 => 6,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
