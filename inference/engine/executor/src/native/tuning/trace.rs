//! Compatibility stub for tuning trace reporting.

use super::{ResolvedNumericalProfile, TunedEntry, TuningEvent, TuningSettings};
use std::path::Path;

pub const TRACE_SCHEMA: &str = "tuning-trace/3";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TracedWork {
    Search,
    Load,
}

pub struct TuningTrace;

impl TuningTrace {
    pub fn begin(
        _path: &Path,
        _work: TracedWork,
        _settings: TuningSettings,
        _profile: &ResolvedNumericalProfile,
        _device: &seismic::device::DeviceProperties,
    ) -> Result<Self, String> {
        Ok(Self)
    }

    pub fn event(&self, _event: &TuningEvent) {}

    pub fn abandon(self) -> Result<(), String> {
        Ok(())
    }

    pub fn conclude(&self, _tuned: &[TunedEntry]) -> Result<(), String> {
        Ok(())
    }
}
