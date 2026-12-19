//! Graph construction shared by every operator: the draft abstraction over
//! prepared and checked entries, the readout, and the draft taps. Each
//! operator's own block fragment lives with the operator
//! (`operators::<op>::graph`).

pub(crate) mod draft;
pub(crate) mod facts;
pub(crate) mod readout;
pub(crate) mod sizing;
pub(crate) mod tap;

use crate::operators::{attention, gated_delta, routed};
use seismic::{KernelDomainViolation, NativeGraphMetadataError};
use std::fmt;

/// Why a graph could not be built, certified or sealed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    /// A kernel call at statics outside its kernel's domain on this backend:
    /// the model's shapes are beyond what the engine's kernels execute.
    KernelDomain(Box<KernelDomainViolation>),
    /// Any other failure: an engine defect.
    Invalid(String),
}

impl GraphError {
    /// The error within `context`. A domain violation names its own call.
    pub(crate) fn context(self, context: impl fmt::Display) -> Self {
        match self {
            Self::KernelDomain(violation) => Self::KernelDomain(violation),
            Self::Invalid(message) => Self::Invalid(format!("{context}: {message}")),
        }
    }
}

impl fmt::Display for GraphError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::KernelDomain(violation) => violation.fmt(formatter),
            Self::Invalid(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for GraphError {}

impl From<NativeGraphMetadataError> for GraphError {
    fn from(error: NativeGraphMetadataError) -> Self {
        match error {
            NativeGraphMetadataError::Inadmissible(violation) => Self::KernelDomain(Box::new(violation)),
            error => Self::Invalid(error.to_string()),
        }
    }
}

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

/// The `name`d family of `graphs`' plans, each launch one run of one of
/// them, those a decode step's launch runs (`decodes`) leading: its census
/// is within what the planner charged for it (`planned`, of the same graphs
/// through `seismic::LaunchGraphs::of_serial`), which an exceeding one violates.
pub(crate) fn serial_family(
    name: &str,
    graphs: impl IntoIterator<Item = (bool, seismic::NativeGraphPlan)>,
    planned: &seismic::LaunchGraphs,
) -> Result<seismic::NativeGraphFamily, seismic::WorkflowError> {
    let (decode, rest): (Vec<_>, Vec<_>) = graphs.into_iter().partition(|(decodes, _)| *decodes);
    let decodes = decode.len();
    let plans = decode.into_iter().chain(rest).map(|(_, plan)| plan).collect::<Vec<_>>();
    let family = seismic::NativeGraphFamily::new(&plans, decodes)?;
    assert!(
        family.graphs().within(planned),
        "invariant violated: the {name} family's sealed graphs, {:?}, exceed what the planner charged, {planned:?}",
        family.graphs()
    );
    Ok(family)
}

/// Assert exact equality of a sealed `NativeGraphFamily`'s storage bytes
/// against the certified storage bytes (`NativeGraphStorageBytes`).
pub(crate) fn assert_storage_eq(
    name: &str,
    family: &seismic::NativeGraphFamily,
    charged: seismic::NativeGraphStorageBytes,
) {
    assert_eq!(
        family.workspace_bytes(),
        charged.workspace,
        "invariant violated: {name} family workspace bytes differ from certified storage",
    );
    assert_eq!(
        family.sync_bytes(),
        charged.sync,
        "invariant violated: {name} family sync bytes differ from certified storage",
    );
    assert_eq!(
        family.output_bytes(),
        charged.output,
        "invariant violated: {name} family output bytes differ from certified storage",
    );
    assert_eq!(
        family.upload_bytes(),
        charged.upload,
        "invariant violated: {name} family upload bytes differ from certified storage",
    );
}

/// The structural form a row class selects in every row-dependent branch of
/// graph construction. The topology code branches on these same predicates,
/// so classes of equal form share node order, edges and exports, and one
/// certified layout can serve all of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct RowForm {
    attention_decode: bool,
    attention_prepared_append: bool,
    recurrent_chunked: bool,
    routed_decode: bool,
}

impl RowForm {
    pub(crate) fn of(rows: u64) -> Self {
        Self {
            attention_decode: attention::graph::decodes(rows),
            attention_prepared_append: rows > 1 && attention::graph::decodes(rows),
            recurrent_chunked: gated_delta::graph::chunked(&seismic::Dim::from(rows)),
            routed_decode: routed::fused_graph::decodes(rows),
        }
    }

    /// Whether this row form is a decode launch (`rows <= VERIFY_ROWS`).
    pub(crate) fn is_decode(self) -> bool {
        self.attention_decode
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
    /// Derive the policy once from device capability.
    pub const fn for_device(prefers_direct_prefill: bool) -> Self {
        if prefers_direct_prefill {
            Self::DirectFrom {
                min_rows: DIRECT_PREFILL_MIN_ROWS,
            }
        } else {
            Self::Graphed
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

/// Seal `graph` as a graphed plan or as a direct stream-launched plan
/// (`seismic::NativeGraph::seal_launched`) according to `mode`.
pub(crate) fn seal_plan_with_mode(
    graph: seismic::NativeGraph,
    mode: SubmissionMode,
) -> Result<seismic::NativeGraphPlan, seismic::CallError> {
    match mode {
        SubmissionMode::Graphed => graph.seal(),
        SubmissionMode::Direct => graph.seal_launched(),
    }
}
