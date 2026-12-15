//! Unified `P >= 1` multi-device execution foundation:
//! - [`DeviceGroup`] (`P == 1` needs no collective)
//! - [`AxisSlice`] and zero-requantization GGUF/FP8-grid slicing
//! - [`MeshShardPlan`] / [`RankShardPlan`] derived from `PlacementPlan`
//! - Vocab-sharded readout and exact online-softmax / top-k reduction

mod launch;
mod measurement;
pub mod plan;
pub mod readout;
pub mod sharded;
pub mod slice;

pub use seismic::group::DeviceGroup;
pub use plan::{
    AttentionScopeKey, AttentionShard, ExpertShard, FfnShard, LayerAttentionShard, MeshShardPlan,
    RankShardPlan, RecurrentShard, VocabShard,
};
pub use readout::{GlobalLogitReduction, LocalLogitSummary, LogitCandidate};
pub use sharded::{
    default_sharded_limits,
    default_sharded_limits_for_method, definition_for_readout_prepare,
    definition_for_readout_prepare_with_owned, plan_sharded_state, plan_sharded_state_with_method,
    resolve_group_link_curve, resolve_group_link_curve_bound, resolve_readout_vocab,
    shard_model_definition,
    sharded_mesh_unsupported_feature, sharded_mesh_unsupported_output_form,
    sharded_mesh_unsupported_output_form_for, ConditioningOverlay, CopyEnginePrefillSchedule, PrefillDecision,
    LayerRouterCapture, MeshStepOutput, MeshStepTiming, MeshVerifyOutput, PipelinedPrefillFault,
    RankReadoutVocab, RankRouterCapture, RouterForceMask, RouterProbeConfig,
    ShardedDrafterRuntime, ShardedMeshExecutor,
    ShardedRank, ShardedRankInit, ShardedVisionRuntime, MAX_RETAINED_ROW_CLASSES,
};
pub use slice::{
    block_geometry, gcd, k_align_for, lcm, n_align_for, slice_grid_bytes,
    slice_planar_upload_bytes, slice_raw_bytes, slice_stored_upload_bytes,
    slice_stored_upload_bytes_with_readers, validate_slice,
    AxisSlice, BoundSourceReader, NoSourceReaders, SourceReaderMap, SourceReaders, BASE_N_ALIGN,
    UNIVERSAL_K_ALIGN,
};
pub(crate) use slice::{read_file_range, resolve_reader_for};

/// Missing proof for a rank-local fold. The physical plan can still be sized.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum UnprovenExpertFold {
    Latent,
    Normalized,
}

impl UnprovenExpertFold {
    pub(crate) fn of(routed: &magnitude_family_contracts::RoutedFfn) -> Option<Self> {
        if routed.latent.is_some() {
            Some(Self::Latent)
        } else if routed.expert_output_norm.is_some() {
            Some(Self::Normalized)
        } else {
            None
        }
    }

    pub(crate) fn reason(self) -> &'static str {
        match self {
            Self::Latent => "LatentExpertsRequireFoldBeforeActivationRounding",
            Self::Normalized => "NormalizedExpertsRequireOrderedChoicesOrComposedErrorBound",
        }
    }
}

/// Live fold eligibility for the proposed rank layout. Replicated ranks
/// compute their original ordered projection independently.
pub fn unsupported_decoder_fold(
    definition: &magnitude_family_contracts::ModelDefinition,
    plan: &magnitude_cost_model::PlacementPlan,
) -> Option<&'static str> {
    if plan.is_single_device() {
        return None;
    }
    if matches!(definition.decoder.residual, magnitude_family_contracts::ResidualForm::BlockAttention { .. }) {
        // Nominal Q ranges may still be disjoint when full overlap is
        // funded. Use the same effective rank views as the weight slicer.
        let Ok(shards) = MeshShardPlan::from_definition_for_streamed(
            definition, plan, plan.is_streamed_experts(),
        ) else {
            return Some("BlockAttentionNeedsValidRankOwnership");
        };
        return (0..shards.rank_count()).find_map(|rank| {
            sharded::RankShardingFlags::for_rank(rank, &shards)
                .unsupported_stack_fold(&definition.decoder)
        });
    }
    if !plan.is_streamed_experts()
        && plan
            .resident_expert_placement()
            .is_some_and(magnitude_cost_model::ExpertPlacement::is_replicated)
    {
        return None;
    }
    definition.decoder.sublayers().find_map(|(_, sublayer)| {
        let routed = crate::operators::routed::routed_ffn(&sublayer.op)?;
        UnprovenExpertFold::of(routed).map(UnprovenExpertFold::reason)
    })
}

#[cfg(test)]
mod tests;
