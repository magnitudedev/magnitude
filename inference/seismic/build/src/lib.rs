//! Typed Rust bindings generated from the same checked Seismic programs used
//! by runtime compilation and inspection. Each source is a closed module.
//!
//! A build script passes files or directories to [`bindings::BindingBuild`].
//! Include the resulting `<module>.rs` inside a Rust module. The generated
//! entry types carry the source and checked argument and result schema.
//! The opened device determines the executable plan.

pub mod bindings;
