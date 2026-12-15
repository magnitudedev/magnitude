//! Compiled graph composition and target submission policy.

pub(crate) mod attention;
pub(crate) mod draft;
pub(crate) mod readout;
pub(crate) mod routed;
pub(crate) mod weights;

use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    Invalid(String),
}

impl GraphError {
    pub(crate) fn context(self, context: impl fmt::Display) -> Self {
        Self::Invalid(format!("{context}: {self}"))
    }
}

impl fmt::Display for GraphError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self::Invalid(message) = self;
        formatter.write_str(message)
    }
}

impl std::error::Error for GraphError {}

impl From<String> for GraphError {
    fn from(message: String) -> Self {
        Self::Invalid(message)
    }
}

impl From<&str> for GraphError {
    fn from(message: &str) -> Self {
        Self::Invalid(message.to_owned())
    }
}

/// Minimum target-prefill launch row count redirected from CUDA graph capture
/// and replay to direct stream submission on devices that prefer direct prefill
/// (`sm_121` / GB10 unified memory).
///
/// Decoupled from [`magnitude_batching::PREFILL_QUANTUM_LIMIT`] so changing the
/// batching quantum ceiling does not shift the verified `512`-row cutoff.
pub(crate) const DIRECT_PREFILL_MIN_ROWS: u64 = 512;

/// Target-prefill graph submission policy stored on [`crate::ModelLoadPlan`]
/// and shared by planner certification and runtime sealing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrefillSubmission {
    /// Every target-prefill row class records and replays CUDA graphs.
    #[default]
    Graphed,
    /// Redirect target-prefill launches of at least `min_rows` (strictly above
    /// `limits.max_selected_rows`) to direct stream launches, while keeping
    /// decode, verify, short prompts, and `Stage::Once` passes graphed.
    DirectFrom { min_rows: u64 },
}

/// Concrete submission mode for a target graph plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmissionMode {
    Graphed,
    Direct,
}

impl PrefillSubmission {
    /// Derive the policy once from device graph replay policy.
    pub const fn for_device(policy: seismic::GraphReplayPolicy) -> Self {
        match policy {
            seismic::GraphReplayPolicy::DirectBulkLaunch => Self::DirectFrom {
                min_rows: DIRECT_PREFILL_MIN_ROWS,
            },
            seismic::GraphReplayPolicy::AlwaysGraphed => Self::Graphed,
        }
    }

    /// Resolve how a target-prefill launch of `rows` rows submits under
    /// `limits`: `Direct` only at or above `min_rows` and strictly above the
    /// row class covering `limits.max_selected_rows`, so concurrent decode and
    /// verify launches always remain graphed.
    pub const fn mode_for_target_prefill(
        self,
        rows: u64,
        limits: crate::ResourceLimits,
    ) -> SubmissionMode {
        match self {
            Self::Graphed => SubmissionMode::Graphed,
            Self::DirectFrom { min_rows } => {
                let selected_class_rows =
                    match magnitude_batching::row_class(limits.max_selected_rows) {
                        Some(class_rows) => class_rows as u64,
                        None => limits.max_selected_rows as u64,
                    };
                if rows >= min_rows && rows > selected_class_rows {
                    SubmissionMode::Direct
                } else {
                    SubmissionMode::Graphed
                }
            }
        }
    }
}
