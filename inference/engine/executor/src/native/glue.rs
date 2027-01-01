use magnitude_kernels::{
    conditioning_overlay, copy_rows, draft_top_k, feature_copy, sample_rows, selection_logprobs,
    selection_notice, shape_rows, token_confidence,
};
use seismic::NativeKernel;

/// Immutable state, shaping, sampling, and conditioning handles.
#[derive(Debug)]
pub struct GlueKernels {
    pub(super) feature_copy: Option<NativeKernel<feature_copy::Entry>>,
    pub(super) shape_rows: Option<NativeKernel<shape_rows::Entry>>,
    pub(super) sample_rows: Option<NativeKernel<sample_rows::Entry>>,
    pub(super) logprobs: Option<LogprobsKernels>,
    /// Each proposal's probability under the readout logits it was selected
    /// from, of a load that drafts: one entry for every drafter's selections.
    pub(super) token_confidence: Option<NativeKernel<token_confidence::Entry>>,
    /// The copy of a step's token rows, of a load that copies them
    /// (`ProgramPlan::copies_token_rows`).
    pub(super) selection_notice: Option<NativeKernel<selection_notice::Entry>>,
    pub(super) conditioning_overlay: Option<NativeKernel<conditioning_overlay::Entry>>,
    pub(super) copy_rows_f32: Option<NativeKernel<copy_rows::Entry>>,
    pub(super) copy_rows_f16: Option<NativeKernel<copy_rows::Entry>>,
    pub(super) copy_rows_bf16: Option<NativeKernel<copy_rows::Entry>>,
    pub(super) copy_rows_u32: Option<NativeKernel<copy_rows::Entry>>,
    pub(super) copy_rows_i32: Option<NativeKernel<copy_rows::Entry>>,
}

#[derive(Clone, Debug)]
pub(crate) struct LogprobsKernels {
    pub top: NativeKernel<draft_top_k::Entry>,
    pub logprobs: NativeKernel<selection_logprobs::Entry>,
    pub copy: NativeKernel<feature_copy::Entry>,
}
