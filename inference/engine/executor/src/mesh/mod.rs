//! Unified `P >= 1` multi-device execution foundation:
//! - [`DeviceGroup`] (`P == 1` collapses to `CollectiveGroup::Local`)
//! - [`AxisSlice`] and zero-requantization GGUF/FP8-grid slicing
//! - [`MeshShardPlan`] / [`RankShardPlan`] derived from `PlacementPlan`
//! - Vocab-sharded readout and exact online-softmax / top-k reduction

pub mod compact;
pub mod group;
pub mod plan;
pub mod readout;
pub mod sharded;
pub mod slice;

pub use group::{DeviceGroup, DeviceHostStagedEndpoint};
pub use plan::{
    AttentionScopeKey, AttentionShard, ExpertShard, FfnShard, LayerAttentionShard, MeshShardPlan,
    RankShardPlan, RecurrentShard, VocabShard,
};
pub use readout::{GlobalLogitReduction, LocalLogitSummary, LogitCandidate};
pub use sharded::{
    default_sharded_limits, default_sharded_limits_for_method,
    default_sharded_limits_for_method_and_chain, definition_for_readout_prepare,
    definition_for_readout_prepare_with_owned, plan_sharded_state, plan_sharded_state_with_method,
    plan_sharded_state_with_method_and_allocations, plan_sharded_state_with_method_and_chain,
    resolve_readout_vocab, shard_model_definition,
    sharded_mesh_unsupported_feature, sharded_mesh_unsupported_output_form_for, ConditioningOverlay, CopyEnginePrefillSchedule,
    LayerRouterCapture, MeshStepOutput, MeshStepTiming, MeshVerifyOutput, PipelinedPrefillFault,
    RankReadoutVocab, RankRouterCapture, RouterForceMask, RouterProbeConfig, ShardedDrafterRuntime,
    ShardedMeshExecutor, ShardedRank, ShardedRankInit, ShardedVisionRuntime,
    MAX_RETAINED_ROW_CLASSES,
};
pub use slice::{
    block_geometry, gcd, k_align_for, lcm, n_align_for, slice_grid_bytes,
    slice_planar_upload_bytes, slice_raw_bytes, slice_stored_upload_bytes, validate_slice,
    AxisSlice, BASE_N_ALIGN, UNIVERSAL_K_ALIGN,
};

#[cfg(test)]
mod tests;
