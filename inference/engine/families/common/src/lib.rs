//! What every model family does the same way when it interprets a header:
//! strict metadata reading, strict tensor binding, rotary tables in the
//! engine's pairing, and text-only input. A family crate keeps only what
//! varies between families: which keys and tensors mean what.

pub mod binders;
pub mod dialect;
mod error;
#[cfg(feature = "catalog-headers")]
pub mod headers;
mod inputs;
mod metadata;
mod projector;
pub mod rotary;
mod tensors;

pub use error::{CompanionForm, HeaderError};
pub use inputs::TextInput;
pub(crate) use metadata::OperandRecipes;
pub use metadata::{
    INPUT_BASIS_BLOCK_SIZE, InputBasisSpec, Metadata, architecture_keys, array_elements,
    parse_input_basis,
};
pub use projector::{ProjectorIdentityError, ProjectorMetadata, projector_type};
pub use tensors::{Tensors, is_companion_scale};
