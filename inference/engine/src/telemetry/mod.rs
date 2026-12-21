//! Engine telemetry: logging setup and OpenTelemetry spans exported over OTLP-HTTP.
//!
//! `Telemetry::open` installs the process-global tracer provider (default
//! endpoint: the local Motel collector's standard `/v1/traces` path). Every
//! engine-owned phase then records spans through the global tracer. Seismic
//! itself owns preparation, variant selection, allocation, and launch spans;
//! the engine records only model-level work such as weight import. With no
//! provider installed (or when compiled without the `telemetry` feature) spans
//! are no-ops, so telemetry never breaks execution; export failures are ignored.

#[cfg_attr(not(feature = "telemetry"), path = "noop.rs")]
mod otel;

pub use otel::*;

/// The level `RUST_LOG` sets, `info` where it is unset or empty: every
/// Magnitude process's log filter. A `RUST_LOG` that is no filter is refused.
pub fn log_filter() -> Result<tracing_subscriber::EnvFilter, String> {
    tracing_subscriber::EnvFilter::builder()
        .with_default_directive(tracing_subscriber::filter::LevelFilter::INFO.into())
        .from_env()
        .map_err(|error| format!("RUST_LOG is not a log filter: {error}"))
}

/// Whether log lines written to standard error carry ANSI colour: only when
/// it is a terminal, so a redirected log holds plain text.
pub fn stderr_ansi() -> bool {
    std::io::IsTerminal::is_terminal(&std::io::stderr())
}

/// Write this process's events to standard error, at [`log_filter`]'s level:
/// the subscriber of a process that has no owner of its own for them.
pub fn log_to_stderr() -> Result<(), String> {
    let filter = log_filter()?;
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(stderr_ansi())
        .with_env_filter(filter)
        .init();
    Ok(())
}

/// The default OTLP-HTTP traces endpoint (the local Motel collector).
pub const DEFAULT_TRACES_ENDPOINT: &str = "http://127.0.0.1:27686/v1/traces";
