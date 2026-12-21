//! No-op fallback for OpenTelemetry export when compiled without `telemetry`.

use magnitude_chat::conformance::Conformance;

/// No-op telemetry handle when compiled without the `telemetry` feature.
pub struct Telemetry;

impl Telemetry {
    pub fn open(_endpoint: &str) -> Telemetry {
        Telemetry
    }

    pub fn flush(&self) {}
}

pub fn span_grammar(_report: &magnitude_grammar::CompileReport) {}

pub fn span_relaxations(_relaxations: &[magnitude_chat::Relaxation]) {}

pub fn span_nonconforming_output(_subject: &str, _conformance: &Conformance) {}

pub fn span_import(_weight: &str, _encoding: &str, _elements: u64, _seconds: f64) {}
