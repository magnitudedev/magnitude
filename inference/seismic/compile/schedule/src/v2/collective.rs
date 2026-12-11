//! Seismic v2 physics-derived multi-GPU collective scheduler (`StmtV2::Collective` ->
//! `ScheduledCollectiveV2`).
//!
//! Selects `(CollectiveAlgorithm, CollectiveTransport)` strictly by minimizing analytical
//! transfer time across measured [`LinkCurve`] [`TransportCurve`]s — ZERO hardcoded
//! `decode`/`prefill` labels and ZERO hardcoded `128 KiB` crossover thresholds.
//!
//! Precision & determinism:
//! - When `exact_floor` is set (or `PrecisionContract::Exact` / `ExactFloorSet` covers
//!   the collective target), non-deterministic reduction orders are rejected and a
//!   fixed-order reduction tree (`RecursiveHalvingDoubling` or `Ring`) is pinned.

use serde::{Deserialize, Serialize};

pub use seismic_collectives::links::{
    CollectiveAlgorithm, LinkCurve, LinkCurveSelectError, LinkTransportKind as CollectiveTransport,
    TransportCurve,
};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::v2::{CollectiveOp, ExactFloorSet, MemoryScope, RankId};
use seismic_loop_ir::v2::StmtV2;
use seismic_loop_ir::{SymExpr, TensorId};

/// Scheduled multi-GPU collective produced from [`StmtV2::Collective`] + [`LinkCurve`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScheduledCollectiveV2 {
    pub op: CollectiveOp,
    pub src: TensorId,
    pub dst: TensorId,
    pub payload_bytes: u64,
    pub world_size: u32,
    pub ranks: Vec<RankId>,
    pub memory_scope: MemoryScope,
    pub algorithm: CollectiveAlgorithm,
    pub transport: CollectiveTransport,
    pub deterministic_order: bool,
    pub predicted_us: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CollectiveScheduleErrorV2 {
    NotACollectiveStmt,
    InvalidLinkCurve(String),
    WorldSizeExceedsLink {
        world_size: u32,
        max_world_size: u32,
    },
    UnknownPayloadBytes,
    NoAdmissibleTransport {
        require_deterministic: bool,
    },
}

impl From<LinkCurveSelectError> for CollectiveScheduleErrorV2 {
    fn from(err: LinkCurveSelectError) -> Self {
        match err {
            LinkCurveSelectError::InvalidLinkCurve(msg) => Self::InvalidLinkCurve(msg),
            LinkCurveSelectError::WorldSizeExceedsLink {
                world_size,
                max_world_size,
            } => Self::WorldSizeExceedsLink {
                world_size,
                max_world_size,
            },
            LinkCurveSelectError::NoAdmissibleTransport {
                require_deterministic,
            } => Self::NoAdmissibleTransport {
                require_deterministic,
            },
        }
    }
}

/// Schedule a [`StmtV2::Collective`] directly from [`LinkCurve`] physics and precision contracts.
pub fn schedule_collective_v2(
    stmt: &StmtV2,
    link_curve: &LinkCurve,
    world_size: u32,
    payload_bytes_override: Option<u64>,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
) -> Result<ScheduledCollectiveV2, CollectiveScheduleErrorV2> {
    let StmtV2::Collective {
        op,
        src,
        dst,
        elem_count,
        dtype,
        ranks,
        memory_scope,
        exact_floor,
        precision_target,
        ..
    } = stmt
    else {
        return Err(CollectiveScheduleErrorV2::NotACollectiveStmt);
    };

    let payload_bytes = match payload_bytes_override {
        Some(b) => b,
        None => match elem_count {
            SymExpr::Const(n) if *n >= 0 => (*n as u64).saturating_mul(dtype.bytes() as u64),
            _ => return Err(CollectiveScheduleErrorV2::UnknownPayloadBytes),
        },
    };

    let target_is_exact = exact_floors.whole_entry
        || precision_target
            .as_ref()
            .is_some_and(|t| exact_floors.exact_targets.contains(t));
    let require_deterministic =
        *exact_floor || matches!(precision, PrecisionContract::Exact) || target_is_exact;

    let effective_world_size = if ranks.is_empty() {
        world_size
    } else {
        ranks.len() as u32
    };

    let (algorithm, transport, predicted_us) = link_curve.select_best(
        *op,
        payload_bytes,
        effective_world_size,
        require_deterministic,
    )?;

    Ok(ScheduledCollectiveV2 {
        op: *op,
        src: *src,
        dst: *dst,
        payload_bytes,
        world_size: effective_world_size,
        ranks: ranks.clone(),
        memory_scope: *memory_scope,
        algorithm,
        transport,
        deterministic_order: require_deterministic,
        predicted_us,
    })
}
