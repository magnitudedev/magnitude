//! Specialization inputs shared by region scheduling and runtime binding.

use seismic_loop_ir::TensorId;
use seismic_operand::DeviceSpec;
use std::fmt;

use crate::SlotRingLayout;
use crate::physics::device_num_sms;

/// Failure to form a legal execution for a region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScheduleError {
    /// Active row / token batch size `M` must be `>= 1`.
    InvalidBatchSize { batch_m: u32 },
    /// Program contains no work domains to schedule.
    EmptyProgram,
    /// Invalid option passed in [`ScheduleProgramOptions`].
    InvalidOption { detail: String },
    /// A tensor's representation could not be resolved in `seismic-operand`.
    UnsupportedOperandFormat {
        tensor: TensorId,
        repr: String,
        detail: String,
    },
    /// No target-supported [`ExecutableOperandRecipe`] exists for a contraction operand.
    NoSupportedOperandRecipe { tensor: TensorId, repr: String },
    /// Contraction strategy selection failed for `(batch_m, format, target)`.
    ContractionStrategy { detail: String },
    /// Kernel resource budget exceeded [`DeviceSpec`] or microarchitecture caps.
    ResourceBudget { detail: String },
    /// Structural fusion partitioning failed.
    Fusion { detail: String },
    /// Protocol / host-device wait step could not be constructed cleanly.
    Protocol { detail: String },
    /// Transactional [`PlanBuilder`] validation or finalization failed.
    PlanBuild { detail: String },
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBatchSize { batch_m } => {
                write!(f, "invalid batch size M={batch_m} (must be >= 1)")
            }
            Self::EmptyProgram => write!(f, "LoopProgram has zero work domains"),
            Self::InvalidOption { detail } => write!(f, "invalid schedule option: {detail}"),
            Self::UnsupportedOperandFormat {
                tensor,
                repr,
                detail,
            } => write!(
                f,
                "unsupported operand format '{repr}' on tensor {tensor:?}: {detail}"
            ),
            Self::NoSupportedOperandRecipe { tensor, repr } => write!(
                f,
                "no target-supported ExecutableOperandRecipe for tensor {tensor:?} (repr '{repr}')"
            ),
            Self::ContractionStrategy { detail } => {
                write!(f, "contraction strategy selection failed: {detail}")
            }
            Self::ResourceBudget { detail } => {
                write!(f, "kernel resource budget rejected: {detail}")
            }
            Self::Fusion { detail } => write!(f, "fusion partitioning failed: {detail}"),
            Self::Protocol { detail } => write!(f, "protocol scheduling failed: {detail}"),
            Self::PlanBuild { detail } => write!(f, "PlanBuilder validation failed: {detail}"),
        }
    }
}

impl std::error::Error for ScheduleError {}

/// Runtime row-count range served by a compiled kernel.
///
/// Owned by `seismic-schedule` so callers (such as the engine's ranged
/// specializer) forward their exact served row range without duplicating
/// scheduling heuristics outside the compiler.
///
/// - `min_rows`: inclusive lower bound (`>= 1`).
/// - `max_rows`: optional inclusive upper bound (`Some(max)` with
///   `max >= min_rows`, or `None` when the served range is open-ended,
///   e.g. `1..` or `9..`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ServedRowRange {
    pub min_rows: u64,
    pub max_rows: Option<u64>,
}

impl ServedRowRange {
    /// Construct a [`ServedRowRange`] from a half-open range `lo..hi_excl`.
    ///
    /// Returns `None` if the range is empty (`lo >= hi_excl`).
    /// `hi_excl == u64::MAX` is interpreted as an open-ended upper bound
    /// (`max_rows: None`).
    pub fn from_half_open(rows: std::ops::Range<u64>) -> Option<Self> {
        if rows.start >= rows.end {
            return None;
        }
        let max_rows = if rows.end == u64::MAX {
            None
        } else {
            Some(rows.end - 1)
        };
        Some(Self {
            min_rows: rows.start,
            max_rows,
        })
    }

    /// Convert this [`ServedRowRange`] into a half-open `lo..hi_excl` range
    /// (`max_rows: None` maps to `u64::MAX`).
    pub fn to_half_open(self) -> std::ops::Range<u64> {
        let end = self.max_rows.map_or(u64::MAX, |m| m.saturating_add(1));
        self.min_rows..end
    }

    /// Validate structural invariants (`min_rows >= 1`, and if bounded,
    /// `max_rows >= min_rows`).
    pub fn validate(self) -> Result<(), String> {
        if self.min_rows == 0 {
            return Err("ServedRowRange::min_rows must be >= 1".to_string());
        }
        if let Some(max_rows) = self.max_rows {
            if max_rows < self.min_rows {
                return Err(format!(
                    "ServedRowRange::max_rows ({max_rows}) must be >= min_rows ({})",
                    self.min_rows
                ));
            }
        }
        Ok(())
    }

    /// Representative batch size `M` chosen by `seismic-schedule` for this
    /// served row range:
    /// - Bounded range `min_rows..=max_rows`: `max_rows` (clamped to `1..=u32::MAX`).
    /// - Open-ended range (`max_rows: None`): `min_rows` (clamped to `1..=u32::MAX`).
    pub fn representative_batch_m(self) -> u32 {
        let representative = match self.max_rows {
            Some(max_rows) => max_rows.max(self.min_rows),
            None => self.min_rows,
        };
        u32::try_from(representative).unwrap_or(u32::MAX).max(1)
    }
}

/// Physical specialization constraints and precision admission.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduleProgramOptions {
    /// Minimum resident CTAs per SM enforced during occupancy budgeting.
    pub min_ctas_per_sm: u32,
    /// Optional multi-slot ring layout for in-dispatch host-device waits.
    pub slot_ring_layout: Option<SlotRingLayout>,
    /// Lookahead depth for split-phase `RequestPages`/`AwaitPages` prefetch when
    /// `StorageAccess::Slab` tensors are paired with an awaited protocol slot.
    pub page_lookahead_depth: u32,
    /// Optional runtime row-count range served by this compiled kernel.
    ///
    /// When present, `seismic-schedule` derives the effective scheduling batch
    /// size via [`Self::effective_batch_m`] instead of relying on caller-side
    /// range-to-scalar heuristics.
    pub row_range: Option<ServedRowRange>,
    /// Deprecated compatibility flag retained for cross-crate call sites.
    /// Activation i8 quantization legality is owned solely by `PrecisionContract`
    /// + `DeviceSpec`, and selection is owned solely by `DevicePhysics`.
    pub admit_quantized_act_i8: bool,
    /// Single-owner precision contract governing recipe derivation, algebraic
    /// reassociation, and lossy narrowing across `seismic-schedule`.
    pub precision: seismic_lang::precision::PrecisionContract,
    /// Optional proven attention head-dimension `W = 2*P + S` (NEVER `q.last` when
    /// interleaved gates are present) for register-budgeted decode & SMEM specialization.
    pub known_head_dim_w: Option<u32>,
    /// Optional proven attention query-heads-per-KV-group `G` for register-budgeted
    /// decode specialization.
    pub known_group_heads_g: Option<u32>,
}

impl ScheduleProgramOptions {
    /// Construct [`ScheduleProgramOptions`] for an uncalibrated [`DeviceSpec`]
    /// (minimum single-page lookahead; zero fabricated empirical bandwidth).
    pub fn for_device(_device: &DeviceSpec) -> Self {
        Self {
            min_ctas_per_sm: 1,
            slot_ring_layout: None,
            page_lookahead_depth: 1,
            row_range: None,
            admit_quantized_act_i8: true,
            precision: seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
            known_head_dim_w: None,
            known_group_heads_g: None,
        }
    }

    /// Construct [`ScheduleProgramOptions`] calibrated with [`seismic_operand::DevicePhysics`],
    /// deriving `page_lookahead_depth` from the measured bandwidth-delay product when available.
    pub fn for_physics(physics: &seismic_operand::DevicePhysics) -> Self {
        let graph = crate::physics::ResourceGraph::from_physics(physics);
        let page_lookahead_depth = graph
            .stream_window_per_worker(device_num_sms(physics.spec()))
            .map_or(1, |bytes| (bytes / 4096.0).ceil().max(1.0) as u32);
        Self {
            page_lookahead_depth,
            ..Self::for_device(physics.spec())
        }
    }

    /// Test-only convenience constructor with deterministic reference defaults.
    pub fn for_tests() -> Self {
        Self {
            min_ctas_per_sm: 1,
            slot_ring_layout: None,
            page_lookahead_depth: 2,
            row_range: None,
            admit_quantized_act_i8: true,
            precision: seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
            known_head_dim_w: None,
            known_group_heads_g: None,
        }
    }
    /// Attach an explicit [`PrecisionContract`](seismic_lang::precision::PrecisionContract)
    /// to these schedule options.
    pub fn with_precision(mut self, precision: seismic_lang::precision::PrecisionContract) -> Self {
        self.admit_quantized_act_i8 = !precision.is_exact();
        self.precision = precision;
        self
    }

    /// Permit search to consider lossy int8 activation quantization.
    pub const fn with_admit_quantized_act_i8(mut self, admit: bool) -> Self {
        self.admit_quantized_act_i8 = admit;
        self
    }
    /// Attach a half-open served row range `lo..hi_excl` to these schedule
    /// options. Empty ranges (`lo >= hi_excl`) leave `row_range` as `None`.
    pub fn with_row_range(mut self, rows: std::ops::Range<u64>) -> Self {
        self.row_range = ServedRowRange::from_half_open(rows);
        self
    }

    /// Attach a proven attention head-dimension `W = 2*P + S` (never `q.last`
    /// when interleaved gates are present).
    pub const fn with_known_head_dim_w(mut self, w: u32) -> Self {
        self.known_head_dim_w = if w > 0 { Some(w) } else { None };
        self
    }

    /// Attach a proven attention query-heads-per-KV-group `G`.
    pub const fn with_known_group_heads_g(mut self, g: u32) -> Self {
        self.known_group_heads_g = if g > 0 { Some(g) } else { None };
        self
    }

    /// Resolve the effective scheduling batch size `M` for these options.
    ///
    /// When `row_range` is `Some`, `seismic-schedule` derives the
    /// representative `batch_m` from `row_range`; otherwise returns
    /// `fallback_batch_m` (e.g. `TargetCapabilities::batch_m` or a statically
    /// fixed `"M"`).
    pub fn effective_batch_m(&self, fallback_batch_m: u32) -> u32 {
        match self.row_range {
            Some(range) => range.representative_batch_m(),
            None => fallback_batch_m,
        }
    }
}
