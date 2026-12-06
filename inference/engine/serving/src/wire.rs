//! Serde helpers for wire-format compatibility: OpenAI and Anthropic clients
//! (especially Go and typed SDKs) routinely serialize omitted optional fields
//! as explicit `null` rather than omitting the key.

use serde::{Deserialize, Deserializer};

pub(crate) const fn one() -> u32 {
    1
}

pub(crate) const fn default_true() -> bool {
    true
}

/// Deserializes `null` as `T::default()`, while still rejecting wrong types.
pub(crate) fn null_as_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// Deserializes `null` as `1`.
pub(crate) fn null_as_one<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<u32>::deserialize(deserializer)?.unwrap_or(1))
}

/// Deserializes `null` as `true`.
pub(crate) fn null_as_true<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<bool>::deserialize(deserializer)?.unwrap_or(true))
}
