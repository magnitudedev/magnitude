//! Seismic direct recurrence / prefix-scan scheduling (`Statement::Scan(RecurrenceLaw)`).
//!
//! Zero AST reverse-engineering: directly selects `SerialScan` (under `Exact`, `ExactFloorSet`,
//! non-factorizable `OrderedStep`, short static sequence, or insufficient CTA SMEM) vs
//! `WyChunkedScan` (`Rank1Affine` in `f32`) vs `SsdChunkedScan` (`DiagonalAffine`),
//! preserving `TapeOutputDesc` and `CheckpointDesc` verbatim.

use seismic_lang::precision::{DeclaredProvenance, PrecisionContract};
use seismic_lang::types::DType;
use seismic_lang::program::ExactFloorSet;
use seismic_loop_ir::compute::{
    CheckpointDesc, IterationDomain, RecurrenceLaw, Statement, TapeOutputDesc,
};
use seismic_loop_ir::{SymExpr, WorkDomainId};
use seismic_operand::DeviceSpec;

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

/// Execution strategy selected for a `Statement::Scan`.
#[derive(Clone, Debug, PartialEq)]
pub enum ScanScheduleKind {
    SerialScan {
        reason: SerialScanReason,
        has_segment_reset: bool,
        tape_outputs: Vec<TapeOutputDesc>,
        checkpoints: Vec<CheckpointDesc>,
    },
    WyChunkedScan {
        law_kind: WyLawKind,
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

/// Directly scheduled scan metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledScan {
    pub domain: WorkDomainId,
    pub iter_domain: IterationDomain,
    pub kind: ScanScheduleKind,
    pub exact_required: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanScheduleError {
    ExpectedScanStmt,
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

/// Directly schedule a `Statement::Scan` into [`ScheduledScan`] from [`DeviceSpec`]
/// hard limits (`device.limits().max_smem_bytes_per_cta`), precision contract, and IR extents.
pub fn schedule_scan_for_device_spec(
    stmt: &Statement,
    device: &DeviceSpec,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    provenance: &DeclaredProvenance,
) -> Result<ScheduledScan, ScanScheduleError> {
    let max_smem_bytes_per_cta = device
        .limits()
        .max_smem_bytes_per_cta
        .saturating_sub(device.limits().reserved_smem_bytes_per_cta);
    let Statement::Scan {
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
        return Err(ScanScheduleError::ExpectedScanStmt);
    };

    let has_segment_reset = segment_reset.is_some();
    // State, tape and published checkpoints all depend on this scan's
    // arithmetic. Reordering must preserve the strictest affected output.
    let mut targets = state_precision_target.iter()
        .chain(tape_outputs.iter().filter_map(|out| out.precision_target.as_ref()))
        .chain(checkpoints.iter().map(|checkpoint| &checkpoint.target))
        .peekable();
    let exact_required = *exact_floor || if targets.peek().is_some() {
        targets.any(|target| exact_floors.requires_exact(precision, false, Some(target), provenance))
    } else {
        exact_floors.requires_exact(precision, false, None, provenance)
    };

    let make_serial = |reason: SerialScanReason| ScanScheduleKind::SerialScan {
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
                state_dtype,
                per_channel_decay,
                ..
            } => {
                if *state_dtype != DType::F32 {
                    make_serial(SerialScanReason::NonF32State)
                } else if max_smem_bytes_per_cta == 0 {
                    // Targets with 0 CTA shared memory (e.g. CPU) cannot stage WY SMEM chunks.
                    make_serial(SerialScanReason::InsufficientSmem)
                } else {
                    let law_kind = if *per_channel_decay {
                        WyLawKind::PerChannelDecayRank1Affine
                    } else {
                        WyLawKind::ScalarDecayRank1Affine
                    };
                    // Only classify the recurrence here. The WY provider owns
                    // tile selection, physical strides and the scratch solve.
                    ScanScheduleKind::WyChunkedScan {
                        law_kind,
                        has_segment_reset,
                        tape_outputs: tape_outputs.clone(),
                        checkpoints: checkpoints.clone(),
                    }
                }
            }
            RecurrenceLaw::DiagonalAffine { state_dtype, .. } => {
                let chunk_size = match static_len {
                    Some(len) if len < 64 => 32,
                    _ => 64,
                };
                ScanScheduleKind::SsdChunkedScan {
                    chunk_size,
                    state_dtype: *state_dtype,
                    has_segment_reset,
                    tape_outputs: tape_outputs.clone(),
                    checkpoints: checkpoints.clone(),
                }
            }
        }
    };

    Ok(ScheduledScan {
        domain: *domain,
        iter_domain: iter_domain.clone(),
        kind,
        exact_required,
    })
}
