//! Validate selected launches with offline GPU toolchains.
//!
//! A [Validator] accepts only the ordered inspection of a prepared program.
//! Its evidence belongs to that toolchain and image. It gives no authority
//! to submit work or to load a program on a device.

pub use seismic_runtime::formation::coverage::{Validation, Validator};
