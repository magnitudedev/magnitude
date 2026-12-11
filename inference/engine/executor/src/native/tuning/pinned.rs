//! Compatibility stub for development tuning pin API.
//!
//! Scheduling is compiler-owned (zero legacy empirical auto-tuning), so
//! `tunes_nothing()` is always `true`.

use std::collections::BTreeMap;

/// The configuration chosen for one entry at one set of bindings and static values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinnedConfiguration {
    pub entry: String,
    pub bindings: String,
    pub statics: BTreeMap<String, u64>,
    pub params: BTreeMap<String, u64>,
    pub launch_params: BTreeMap<(usize, String), u64>,
}

pub enum TuningPin {
    Record(Vec<PinnedConfiguration>),
    Replay(Vec<PinnedConfiguration>),
    Defaults,
}

pub fn install(_pin: TuningPin) {}

pub fn recorded() -> Vec<PinnedConfiguration> {
    Vec::new()
}

/// Scheduling is compiler-owned, so no empirical tuning search is required.
pub fn tunes_nothing() -> bool {
    true
}
