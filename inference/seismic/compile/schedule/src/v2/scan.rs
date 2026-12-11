//! Seismic v2 direct recurrence / prefix-scan scheduling (`StmtV2::Scan(RecurrenceLaw)`).
//!
//! Zero AST reverse-engineering: directly selects `SerialScan` (under `Exact`, `ExactFloorSet`,
//! non-factorizable `OrderedStep`, short static sequence, or insufficient CTA SMEM) vs
//! `WyChunkedScan` (`Rank1Affine` in `f32`) vs `SsdChunkedScan` (`DiagonalAffine`),
//! preserving `TapeOutputDesc` and `CheckpointDesc` verbatim.

use seismic_lang::precision::{DeclaredProvenance, PrecisionContract};
use seismic_lang::types::DType;
use seismic_lang::v2::ExactFloorSet;
use seismic_loop_ir::v2::{
    CheckpointDesc, IterationDomain, RecurrenceLaw, StmtV2, TapeOutputDesc,
};
use seismic_loop_ir::{SymExpr, WorkDomainId};
use seismic_operand::v2::is_exact_floor_active;

use crate::TargetContext;

/// Reason a scan was scheduled serially instead of chunked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SerialScanReason {
    ExactPrecision,
    NonFactorizableLaw,
    ShortSequence,
    NonF32State,
    InsufficientSmem,
}

/// Which WY-chunkable recurrence law is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WyLawKind {
    ScalarDecayRank1Affine,
    PerChannelDecayRank1Affine,
}

/// Execution strategy selected for a `StmtV2::Scan`.
#[derive(Clone, Debug, PartialEq)]
pub enum ScanScheduleKindV2 {
    SerialScan {
        reason: SerialScanReason,
        has_segment_reset: bool,
        tape_outputs: Vec<TapeOutputDesc>,
        checkpoints: Vec<CheckpointDesc>,
    },
    WyChunkedScan {
        chunk_size: u32,
        law_kind: WyLawKind,
        smem_bytes: u32,
        has_segment_reset: bool,
        tape_outputs: Vec<TapeOutputDesc>,
        checkpoints: Vec<CheckpointDesc>,
    },
    SsdChunkedScan {
        chunk_size: u32,
        state_dtype: DType,
        has_segment_reset: bool,
        tape_outputs: Vec<TapeOutputDesc>,
        checkpoints: Vec<CheckpointDesc>,
    },
}

/// Directly scheduled v2 scan metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledScanV2 {
    pub domain: WorkDomainId,
    pub iter_domain: IterationDomain,
    pub kind: ScanScheduleKindV2,
    pub exact_required: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanScheduleErrorV2 {
    ExpectedScanStmt,
}

fn static_sym_u32(expr: &SymExpr) -> Option<u32> {
    match expr.simplify() {
        SymExpr::Const(v) if v > 0 => u32::try_from(v).ok(),
        _ => None,
    }
}

fn static_iter_len(iter_domain: &IterationDomain) -> Option<u32> {
    match iter_domain {
        IterationDomain::Range {
            start, end, step, ..
        } => match (start.simplify(), end.simplify(), step.simplify()) {
            (SymExpr::Const(s), SymExpr::Const(e), SymExpr::Const(st)) if e >= s && st > 0 => {
                u32::try_from((e - s + st - 1) / st).ok()
            }
            _ => None,
        },
        _ => None,
    }
}

/// Directly schedule a `StmtV2::Scan` into [`ScheduledScanV2`] from target hardware
/// capabilities (`target.max_smem_bytes_per_cta`), precision contract, and IR extents.
pub fn schedule_scan_v2(
    stmt: &StmtV2,
    target: &TargetContext,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    provenance: &DeclaredProvenance,
) -> Result<ScheduledScanV2, ScanScheduleErrorV2> {
    let StmtV2::Scan {
        domain,
        iter_domain,
        law,
        segment_reset,
        tape_outputs,
        checkpoints,
        exact_floor,
        state_precision_target,
        ..
    } = stmt
    else {
        return Err(ScanScheduleErrorV2::ExpectedScanStmt);
    };

    let has_segment_reset = segment_reset.is_some();
    let floor_active = is_exact_floor_active(
        exact_floors,
        *exact_floor,
        state_precision_target.as_ref(),
    );
    let contract_exact = precision.is_exact()
        || state_precision_target.as_ref().is_some_and(|obs| {
            precision
                .effective_bounds_for(obs, provenance)
                .iter()
                .any(|b| b.is_exact())
        });
    let exact_required = floor_active || contract_exact;

    let make_serial = |reason: SerialScanReason| ScanScheduleKindV2::SerialScan {
        reason,
        has_segment_reset,
        tape_outputs: tape_outputs.clone(),
        checkpoints: checkpoints.clone(),
    };

    let static_len = static_iter_len(iter_domain);

    let kind = if exact_required {
        make_serial(SerialScanReason::ExactPrecision)
    } else if matches!(static_len, Some(len) if len <= 1) {
        make_serial(SerialScanReason::ShortSequence)
    } else {
        match law {
            RecurrenceLaw::OrderedStep { .. } => {
                make_serial(SerialScanReason::NonFactorizableLaw)
            }
            RecurrenceLaw::Rank1Affine {
                key_dim,
                value_dim,
                state_dtype,
                per_channel_decay,
                ..
            } => {
                if *state_dtype != DType::F32 {
                    make_serial(SerialScanReason::NonF32State)
                } else if target.max_smem_bytes_per_cta == 0 {
                    // Targets with 0 CTA shared memory (e.g. CPU) cannot stage WY SMEM chunks.
                    make_serial(SerialScanReason::InsufficientSmem)
                } else {
                    let law_kind = if *per_channel_decay {
                        WyLawKind::PerChannelDecayRank1Affine
                    } else {
                        WyLawKind::ScalarDecayRank1Affine
                    };
                    let kd = static_sym_u32(key_dim).unwrap_or(128);
                    let vd = static_sym_u32(value_dim).unwrap_or(128);
                    let mut chosen: Option<(u32, u32)> = None;
                    for chunk in [64u32, 32, 16] {
                        if let Some(len) = static_len {
                            if chunk > len && chunk > 16 {
                                continue;
                            }
                        }
                        // WY chunk workspace in f32: lower-triangular A[C, C] + K[C, Dk] + V[C, Dv]
                        let elems = chunk
                            .saturating_mul(chunk)
                            .saturating_add(chunk.saturating_mul(kd))
                            .saturating_add(chunk.saturating_mul(vd));
                        let bytes = elems.saturating_mul(4);
                        if bytes <= target.max_smem_bytes_per_cta {
                            chosen = Some((chunk, bytes));
                            break;
                        }
                    }
                    match chosen {
                        Some((chunk_size, smem_bytes)) => ScanScheduleKindV2::WyChunkedScan {
                            chunk_size,
                            law_kind,
                            smem_bytes,
                            has_segment_reset,
                            tape_outputs: tape_outputs.clone(),
                            checkpoints: checkpoints.clone(),
                        },
                        None => make_serial(SerialScanReason::InsufficientSmem),
                    }
                }
            }
            RecurrenceLaw::DiagonalAffine { state_dtype, .. } => {
                let chunk_size = match static_len {
                    Some(len) if len < 64 => 32,
                    _ => 64,
                };
                ScanScheduleKindV2::SsdChunkedScan {
                    chunk_size,
                    state_dtype: *state_dtype,
                    has_segment_reset,
                    tape_outputs: tape_outputs.clone(),
                    checkpoints: checkpoints.clone(),
                }
            }
        }
    };

    Ok(ScheduledScanV2 {
        domain: *domain,
        iter_domain: iter_domain.clone(),
        kind,
        exact_required,
    })
}
