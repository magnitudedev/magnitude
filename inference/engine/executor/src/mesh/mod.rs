//! Unified `P >= 1` multi-device execution foundation:
//! - [`DeviceGroup`] and [`MeshSubmitter`] (`P == 1` inline, zero threads,
//!   `CollectiveGroup::Local`)
//! - [`AxisSlice`] and zero-requantization GGUF/FP8-grid slicing
//! - [`MeshShardPlan`] / [`RankShardPlan`] derived from `PlacementPlan`
//! - Astra #3 `K`-split row-parallel numerical contract
//! - Vocab-sharded readout, grammar bitmask slicing, and certified progressive
//!   readout merge

pub mod group;
pub mod ksplit;
pub mod plan;
pub mod readout;
pub mod sharded;
pub mod slice;

pub use group::{DeviceGroup, MeshSubmitter};
pub use ksplit::{
    apply_epilogue_once, execute_ksplit_row_parallel, global_row_int8_scales,
    local_partial_matmul_f32, quantize_shard_with_global_scales, ActivationQuantMode,
    PostAllReduceEpilogue,
};
pub use plan::{AttentionShard, ExpertShard, FfnShard, MeshShardPlan, RankShardPlan, VocabShard};
pub use readout::{
    merge_certified_progressive, GlobalLogitReduction, GrammarMaskSlice, LocalLogitSummary,
    LogitCandidate, ProgressiveShardCertification,
};
pub use sharded::{
    default_sharded_limits, definition_for_readout_prepare, plan_sharded_state,
    resolve_readout_vocab, shard_model_definition, CopyEnginePrefillSchedule, MeshStepOutput,
    MeshStepTiming, PipelinedPrefillFault, RankReadoutVocab, ShardedMeshExecutor, ShardedRank,
    ShardedRankInit, MAX_RETAINED_ROW_CLASSES,
};
pub use slice::{
    block_geometry, gcd, k_align_for, lcm, n_align_for, slice_grid_bytes, slice_raw_bytes,
    slice_stored_upload_bytes, validate_slice, AxisSlice, BASE_N_ALIGN, UNIVERSAL_K_ALIGN,
};

#[cfg(test)]
mod tests;
