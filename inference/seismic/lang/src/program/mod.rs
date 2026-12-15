//! Seismic source, checked programs and their specialization contracts.

pub mod ast;
pub mod channel;
pub mod check;
mod constants;
pub mod contract;
pub mod lexer;
pub mod monomorph;
pub mod native;
pub mod parser;
pub mod repr_lower;
pub mod types;

#[cfg(test)]
mod tests;

pub use crate::precision::{
    DeclaredProvenance, FidelityMargin, Finite, Limit, NonEmptyBounds, ObservableTarget,
    PrecisionBound, PrecisionContract as NumericalPolicy,
};

pub use ast::{
    BitRouteExpr, BitRouteSegment, GridSignsAst, PackedElemType, PlaneScope, ReprDecl, ReprGridAst,
    ReprLayoutKind, ReprLutAst, ReprOperandKind, ReprPlaneAst, ReprWireAst, SpannedIdent,
    WireGridPlanesAst, WireRouteAst,
};
pub use channel::*;
pub use check::{check_module, CheckError, CheckedKernelEntry, CheckedProgram};
pub use constants::{integer_literal, signed_minimum};
pub use contract::*;
pub use monomorph::{monomorphize_entry, MonomorphError, MonomorphizedKernelEntry};
pub use parser::{parse_module, ParseError};
pub use types::*;
