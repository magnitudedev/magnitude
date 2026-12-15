//! Physical scratch for register split-KV. Each role owns its own address
//! space. Compile-time tile guards select the work, never the arena size.
use super::{
    DerivedFence, DerivedFenceScope, LocalTempRequest, ParticipantKind, ValueReplicationScope,
};
use crate::{OnlineSoftmaxDecodePlan, OnlineSoftmaxSplitRole};
use seismic_loop_ir::compute::to_loop_ir::{
    lower_computation_to_loop_ir_with_plan, LoweringPlan, ReduceLoweringDecision,
    RegisterDecodeLoops, StatementLoweringDecision,
};
use seismic_loop_ir::compute::{Computation, EntryInstanceId, SoftmaxHomomorphism, SourceOrigin};
use seismic_loop_ir::SymExpr;

/// Counts are independent of the physical width and number of heads in a tile.
/// Actual scratch identities remain attached to the selected loop evidence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegisterSplitScratch {
    pub aux_pro: usize,
    pub aux_kv: usize,
    pub epi: usize,
    pub distinct_v: bool,
}

impl From<&RegisterDecodeLoops> for RegisterSplitScratch {
    fn from(loops: &RegisterDecodeLoops) -> Self {
        Self {
            aux_pro: loops.prologue_scratches.len(),
            aux_kv: loops.token_scratches.len(),
            epi: loops.epilogue_local_scratches.len(),
            distinct_v: loops.fast_dot.k_vec_tensor != loops.fast_dot.v_vec_tensor,
        }
    }
}

impl RegisterSplitScratch {
    /// The split count changes global partitioning only. All splits (>1)
    /// share the same typed partial and merge bodies. Ask the loop lowerer
    /// once for this origin, independently of the physical candidate count.
    /// Lowering addresses the statement in this program. The same source
    /// statement may occur several times with distinct composed IDs.
    pub(crate) fn for_statement(
        program: &Computation,
        stmt_id: seismic_loop_ir::StmtId,
        homomorphism: SoftmaxHomomorphism,
        has_sink: bool,
    ) -> Result<Option<Self>, String> {
        let origin = SourceOrigin {
            entry_instance: EntryInstanceId(program.source_hash),
            stmt_id,
        };
        let mut plan = LoweringPlan::default();
        plan.decisions.insert(
            origin,
            StatementLoweringDecision::Reduce(ReduceLoweringDecision::SplitKvReduce {
                split_count: 2,
                homomorphism,
                has_sink,
            }),
        );
        let lowered = lower_computation_to_loop_ir_with_plan(program, origin.entry_instance, &plan)
            .map_err(|error| format!("split scratch for {origin:?}: {error:?}"))?;
        Ok(lowered
            .planned_online_softmax
            .iter()
            .find(|meta| meta.source_origin == origin)
            .and_then(|meta| meta.register_loops.as_ref())
            .map(Self::from))
    }

    fn tile_bytes_for_width(w: u32) -> u32 {
        (4 * w).next_multiple_of(16)
    }

    pub fn tile_bytes(plan: &OnlineSoftmaxDecodePlan) -> u32 {
        Self::tile_bytes_for_width(plan.w_cap)
    }

    /// The partial's prologue and wide fallback use the ordinary CTA reducer.
    /// Both its partial words and the auxiliary tiles coexist with ad_k, so
    /// reserve them before choosing the cross-subgroup merge chunk.
    pub fn partial_budget_bytes(
        &self,
        w: u32,
        block_threads: u32,
        subgroup_width: u32,
        budget: u32,
    ) -> Option<u32> {
        let count = u32::try_from(self.aux_pro).ok()?;
        let partials = crate::planner::cta_coop_reduce_smem_bytes(block_threads, subgroup_width);
        budget.checked_sub(partials)?.checked_sub(count.checked_mul(Self::tile_bytes_for_width(w))?)
    }

    pub fn requests(
        &self,
        plan: &OnlineSoftmaxDecodePlan,
        role: OnlineSoftmaxSplitRole,
    ) -> Vec<LocalTempRequest> {
        let tile = Self::tile_bytes(plan);
        let mut slots = Vec::new();
        let mut add = |id: String, bytes: u32, live_interval| {
            slots.push(LocalTempRequest {
                id,
                owner_origin: match role {
                    OnlineSoftmaxSplitRole::Partial => "split_kv_decode_partial",
                    OnlineSoftmaxSplitRole::Merge => "split_kv_decode_merge",
                }
                .into(),
                scope: ValueReplicationScope::Cta,
                elem_bytes: 4,
                extents: vec![SymExpr::Const(i64::from(bytes / 4))],
                align_bytes: 16,
                live_interval,
                participant: ParticipantKind::CrossLaneCollective,
                phase_deps: Vec::new(),
            })
        };
        match role {
            OnlineSoftmaxSplitRole::Partial => {
                // The outer head loop can return to any of these slots.
                // K holds the query first and then the cross-warp accumulator.
                let live = (0, 5);
                add("ad_k".into(), plan.k_smem_bytes(), live);
                if !plan.direct_kv_regs && self.distinct_v {
                    add("ad_v".into(), plan.num_sg * tile, live);
                }
                for i in 0..self.aux_pro {
                    add(format!("ad_paux{i}"), tile, live);
                }
                for i in 0..self.aux_kv {
                    add(format!("ad_kaux{i}"), plan.num_sg * tile, live);
                }
                if plan.num_sg > 1 {
                    add(
                        "ad_wml".into(),
                        (plan.num_sg * 8).next_multiple_of(16),
                        live,
                    );
                }
            }
            OnlineSoftmaxSplitRole::Merge => {
                add("adm_m".into(), 16, (0, 1));
                add("adm_l".into(), 16, (0, 1));
                add("adm_acc".into(), tile, (0, 1));
                for i in 0..self.epi {
                    add(format!("adm_epi{i}"), tile, (0, 1));
                }
            }
        }
        if role == OnlineSoftmaxSplitRole::Partial {
            slots.extend(super::cta_reduce_request(
                "split_kv_decode_partial",
                plan.num_sg * plan.sg_width,
                plan.sg_width,
            ));
        }
        slots
    }

    pub fn fences(
        plan: &OnlineSoftmaxDecodePlan,
        role: OnlineSoftmaxSplitRole,
    ) -> Vec<DerivedFence> {
        use RegisterSplitFence::*;
        let mut edges = match role {
            OnlineSoftmaxSplitRole::Partial => vec![QueryPublish, QueryRelease],
            OnlineSoftmaxSplitRole::Merge => vec![HeadPublish],
        };
        if role == OnlineSoftmaxSplitRole::Partial {
            if !plan.direct_kv_regs {
                edges.extend([TokenPublish, TokenRelease]);
            }
            if plan.num_sg > 1 {
                edges.extend([TokenRejoin, AccumulatorPublish, AccumulatorRelease]);
            }
        }
        edges
            .into_iter()
            .map(|kind| {
                let (after_phase, before_phase, scope) = kind.edge();
                DerivedFence {
                    after_phase,
                    before_phase,
                    scope,
                    reason: format!("register split {kind:?}"),
                }
            })
            .collect()
    }
}

/// A fence belongs to a physical launch. Repeated head and merge loops
/// revisit their edges. Unequal token counts require subgroup-local edges.
#[derive(Debug, Clone, Copy)]
pub enum RegisterSplitFence {
    QueryPublish,
    QueryRelease,
    TokenPublish,
    TokenRelease,
    TokenRejoin,
    AccumulatorPublish,
    AccumulatorRelease,
    HeadPublish,
}

impl RegisterSplitFence {
    pub fn edge(self) -> (u32, u32, DerivedFenceScope) {
        use DerivedFenceScope::{Subgroup, Threadgroup};
        match self {
            Self::QueryPublish | Self::HeadPublish => (0, 1, Threadgroup),
            Self::QueryRelease => (1, 0, Threadgroup),
            Self::TokenPublish => (2, 3, Subgroup),
            Self::TokenRelease => (3, 2, Subgroup),
            Self::TokenRejoin => (3, 4, Threadgroup),
            Self::AccumulatorPublish => (4, 5, Threadgroup),
            Self::AccumulatorRelease => (5, 4, Threadgroup),
        }
    }
}
