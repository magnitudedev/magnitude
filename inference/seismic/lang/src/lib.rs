//! The Seismic language: parser, type/effect checker, the opaque
//! `CheckedModule`, the checked-bundle boundary, `LogicalEntry`/`CallSchema`,
//! typed registry identities, and the one symbolic expression arena.
//!
//! Public checked semantics are the opaque `checked`/`bundle` boundary and
//! the read-only `entry` graph. Primitive enums remain in `intrinsics`; the
//! string-keyed intrinsic and representation tables are private registry
//! construction details. The semantic oracle is a validation consumer of the
//! same entry graph, never a production execution path.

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

pub mod analysis;
pub mod bundle;
pub mod cancellation;
pub mod checked;
pub mod cpu;
pub mod device;
pub mod entry;
pub mod expr;
pub mod failure;
pub mod forms;
pub mod ids;
pub mod registry;
pub mod repack;
pub mod size;

mod check;
pub mod external_tables;
pub mod initialization;
pub mod intrinsics;
pub mod lattice;
pub mod native_name;
pub mod native_parameter;
pub mod producers;
pub mod producer_decl;
pub mod native_source;
pub mod precision;
mod projection;
pub mod reference_math;
pub(crate) mod repr;
pub mod span;
pub mod syntax;
pub mod types;
mod wire;

pub mod interp;

pub use span::Span;

pub mod source;
pub mod v2;
