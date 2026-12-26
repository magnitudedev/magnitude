//! No-op fallback for `telemetry` when compiled without the `telemetry` feature.

use std::time::Instant;

#[derive(Clone, Debug)]
pub(crate) struct KeyValue;

pub(crate) fn key_u64(_: &'static str, _: u64) -> KeyValue {
    KeyValue
}

pub(crate) fn key_str(_: &'static str, _: impl Into<String>) -> KeyValue {
    KeyValue
}

pub(crate) fn key_bool(_: &'static str, _: bool) -> KeyValue {
    KeyValue
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) struct Timed(Instant);

impl Timed {
    pub(crate) fn start(_: &'static str, _: Vec<KeyValue>) -> Self {
        Self(Instant::now())
    }

    pub(crate) fn attribute(&mut self, _: KeyValue) {}

    pub(crate) fn elapsed_ms(&self) -> f64 {
        self.0.elapsed().as_secs_f64() * 1e3
    }
}

pub(crate) fn record_preparation(_: f64, _: &[KeyValue]) {}

pub(crate) fn record_call(_: f64, _: u64, _: &[KeyValue]) {}
