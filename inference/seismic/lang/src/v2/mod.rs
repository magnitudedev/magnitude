//! Seismic v2 language frontend, contracts, and types.
//!
//! Additive module for parallel Lanes A–D (Gate 0 interface lock).
//! Precision policy reuses [`crate::precision::PrecisionContract`] directly
//! (zero competing precision enums).

pub mod ast;
pub mod channel;
pub mod check;
pub mod contract;
pub mod lexer;
pub mod monomorph;
pub mod parser;
pub mod types;

#[cfg(test)]
mod tests;

pub use crate::precision::{
    DeclaredProvenance, FidelityMargin, Finite, Limit, NonEmptyBounds, ObservableTarget,
    PrecisionBound, PrecisionContract as PrecisionPolicyV2,
};

pub use channel::*;
pub use check::{check_module, CheckError, CheckedEntryV2, CheckedModuleV2};
pub use contract::*;
pub use monomorph::{monomorphize_entry, MonomorphError, MonomorphizedEntryV2};
pub use parser::{parse_module, ParseError};
pub use types::*;
