//! Seismic source, program semantics and physical representation registry.
//!
//! The program checker owns entry contracts. Source sets and bundles feed
//! the same parser and checker, including native kernel declarations.

#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]
#![cfg_attr(
    test,
    allow(
        clippy::large_stack_frames,
        reason = "libtest's generated main holds a description of each of the crate's tests in its one frame"
    )
)]

pub mod backend;
pub mod bundle;
pub mod cancellation;
pub mod capabilities;
pub mod cpu;
pub mod device;
pub mod entry;
pub mod expr;
pub mod external_tables;
pub mod forms;
pub mod ids;
pub mod interp;
pub mod intrinsics;
pub mod lattice;
pub mod narrow_float;
pub mod native_name;
pub mod native_source;
pub mod precision;
pub mod producer_decl;
pub mod producers;
pub mod program;
pub mod record_table;
pub mod reference_math;
pub mod registry;
pub mod repack;
pub(crate) mod repr;
pub mod rht;
pub mod size;
pub mod source;
pub mod span;
pub mod syntax;
pub mod test_device;
pub mod types;

pub use span::Span;
