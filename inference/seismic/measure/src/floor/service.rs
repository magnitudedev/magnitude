//! Conditional finite-horizon bounds. Work and timing refer to one
//! declared problem. The service law must hold for all its allowed
//! initial states. Neither an achieved benchmark nor a long-run rate
//! establishes this property.
//!
//! The caller supplies the physical assumptions. A comparison quantifies
//! their consequences for this service only. It cannot establish optimality
//! over other algorithms, initial conditions, services or machines.

use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::num::NonZeroU64;

#[cfg(test)]
mod tests;

/// Measurement timing boundary for conditional comparison.
///
/// A service time bound $L$ and a measured execution time $U$ can only be
/// compared when they share the exact same [`TimingBoundary`]; dividing
/// device-busy $U$ by a wall-clock $L$ (or vice versa) fails closed with
/// [`FloorComparison::UnknownGap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum TimingBoundary {
    /// Device-active execution time (e.g. GPU kernel busy interval between device timestamps).
    DeviceBusy,
    /// End-to-end host wall-clock time (includes dispatch/queue/synchronization overhead).
    WallClock,
}

/// Cache/memory residency boundary under which a compulsory floor and measured
/// execution time are valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ResidencyScope {
    /// Cold DRAM/HBM residency (operands must cross DRAM; cold compulsory bytes apply).
    ColdDram,
    /// Warm on-chip cache residency (operands already resident in cache; cold DRAM bytes do not apply).
    WarmCache,
}

/// Identities of the allowed initial states and completion predicate.
/// Distinguish e.g. a ready port from a partially spent burst, or submission
/// from completed delivery. The caller establishes their physical meaning.
#[derive(Clone, Copy, Debug)]
pub struct ServiceWindow<'a> {
    pub initial_state: &'a str,
    pub completion: &'a str,
}

/// Exact device/problem/precision/residency/timing/concurrency scope
/// binding [`ProblemIdentity`], [`ServiceDemand`],
/// [`ServiceTimeBound`], and [`MeasuredExecutionTime`] to the exact
/// same declared resource problem and boundary.
///
/// Any mismatch across `device_identity`, `precision_tag`, `residency`,
/// `timing_boundary`, `concurrency`, or `problem_fingerprint` fails closed to
/// [`FloorComparison::UnknownGap`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct ComparisonScope {
    device_identity: String,
    precision_tag: String,
    residency: ResidencyScope,
    timing_boundary: TimingBoundary,
    concurrency: u32,
    initial_state: String,
    completion: String,
    #[serde(skip)]
    problem_facts_digest: [u8; 32],
    problem_fingerprint: [u8; 32],
}

impl ComparisonScope {
    fn compute_fingerprint(
        problem_facts_digest: &[u8; 32],
        device_identity: &str,
        precision_tag: &str,
        initial_state: &str,
        completion: &str,
        residency: ResidencyScope,
        timing_boundary: TimingBoundary,
        concurrency: u32,
    ) -> [u8; 32] {
        let mut buf = Vec::with_capacity(
            32 + device_identity.len()
                + precision_tag.len()
                + initial_state.len()
                + completion.len()
                + 40,
        );
        buf.extend_from_slice(problem_facts_digest);
        push_len_prefixed_str(&mut buf, device_identity);
        push_len_prefixed_str(&mut buf, precision_tag);
        push_len_prefixed_str(&mut buf, initial_state);
        push_len_prefixed_str(&mut buf, completion);
        buf.push(match residency {
            ResidencyScope::ColdDram => 0,
            ResidencyScope::WarmCache => 1,
        });
        buf.push(match timing_boundary {
            TimingBoundary::DeviceBusy => 0,
            TimingBoundary::WallClock => 1,
        });
        buf.extend_from_slice(&concurrency.to_le_bytes());
        Sha256::digest(buf).into()
    }

    fn recompute_fingerprint(&mut self) {
        self.problem_fingerprint = Self::compute_fingerprint(
            &self.problem_facts_digest,
            &self.device_identity,
            &self.precision_tag,
            &self.initial_state,
            &self.completion,
            self.residency,
            self.timing_boundary,
            self.concurrency,
        );
    }

    fn try_new(
        device_identity: impl Into<String>,
        precision_tag: impl Into<String>,
        residency: ResidencyScope,
        timing_boundary: TimingBoundary,
        concurrency: u32,
        window: ServiceWindow<'_>,
        facts: Vec<u8>,
    ) -> Result<Self, String> {
        let device_identity = device_identity.into();
        let precision_tag = precision_tag.into();
        if device_identity.trim().is_empty() {
            return Err("ComparisonScope::device_identity must be non-empty".to_string());
        }
        if precision_tag.trim().is_empty() {
            return Err("ComparisonScope::precision_tag must be non-empty".to_string());
        }
        if concurrency == 0 {
            return Err("ComparisonScope::concurrency must be > 0".to_string());
        }
        if window.initial_state.trim().is_empty() || window.completion.trim().is_empty() {
            return Err(
                "service window needs initial states and a completion predicate".to_string(),
            );
        }
        let problem_facts_digest: [u8; 32] = Sha256::digest(&facts).into();
        let problem_fingerprint = Self::compute_fingerprint(
            &problem_facts_digest,
            &device_identity,
            &precision_tag,
            window.initial_state,
            window.completion,
            residency,
            timing_boundary,
            concurrency,
        );
        Ok(Self {
            device_identity,
            precision_tag,
            residency,
            timing_boundary,
            concurrency,
            initial_state: window.initial_state.into(),
            completion: window.completion.into(),
            problem_facts_digest,
            problem_fingerprint,
        })
    }

    pub fn with_timing_boundary(&self, timing_boundary: TimingBoundary) -> Self {
        let mut next = self.clone();
        next.timing_boundary = timing_boundary;
        next.recompute_fingerprint();
        next
    }

    pub fn with_residency(&self, residency: ResidencyScope) -> Self {
        let mut next = self.clone();
        next.residency = residency;
        next.recompute_fingerprint();
        next
    }

    pub fn with_precision_tag(&self, precision_tag: impl Into<String>) -> Result<Self, String> {
        let precision_tag = precision_tag.into();
        if precision_tag.trim().is_empty() {
            return Err("ComparisonScope::precision_tag must be non-empty".to_string());
        }
        let mut next = self.clone();
        next.precision_tag = precision_tag;
        next.recompute_fingerprint();
        Ok(next)
    }

    pub fn with_device_identity(&self, device_identity: impl Into<String>) -> Result<Self, String> {
        let device_identity = device_identity.into();
        if device_identity.trim().is_empty() {
            return Err("ComparisonScope::device_identity must be non-empty".to_string());
        }
        let mut next = self.clone();
        next.device_identity = device_identity;
        next.recompute_fingerprint();
        Ok(next)
    }

    pub fn with_concurrency(&self, concurrency: u32) -> Result<Self, String> {
        if concurrency == 0 {
            return Err("ComparisonScope::concurrency must be > 0".to_string());
        }
        let mut next = self.clone();
        next.concurrency = concurrency;
        next.recompute_fingerprint();
        Ok(next)
    }

    pub fn window(&self) -> ServiceWindow<'_> {
        ServiceWindow {
            initial_state: &self.initial_state,
            completion: &self.completion,
        }
    }

    pub fn device_identity(&self) -> &str {
        &self.device_identity
    }

    pub fn precision_tag(&self) -> &str {
        &self.precision_tag
    }

    pub const fn residency(&self) -> ResidencyScope {
        self.residency
    }

    pub const fn timing_boundary(&self) -> TimingBoundary {
        self.timing_boundary
    }

    pub const fn concurrency(&self) -> u32 {
        self.concurrency
    }

    pub const fn problem_fingerprint(&self) -> &[u8; 32] {
        &self.problem_fingerprint
    }
}

/// Explicit physical backing slice `(backing_id, byte_offset, byte_len)` for a
/// tensor operand or output.
///
/// Overlapping or identical views on the same `backing_id` are merged by
/// interval union before summing compulsory DRAM bytes so aliased views are
/// **never** counted twice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct PhysicalTensorSlice {
    pub backing_id: u64,
    pub byte_offset: u64,
    pub byte_len: u64,
}

impl PhysicalTensorSlice {
    pub fn from_elements(
        backing_id: u64,
        byte_offset: u64,
        elements: u64,
        elem_bytes: u8,
    ) -> Result<Self, String> {
        if elements == 0 || elem_bytes == 0 {
            return Err("PhysicalTensorSlice requires elements > 0 and elem_bytes > 0".to_string());
        }
        let byte_len = elements
            .checked_mul(elem_bytes as u64)
            .ok_or_else(|| "PhysicalTensorSlice byte_len overflow".to_string())?;
        byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| "PhysicalTensorSlice byte_offset + byte_len overflow".to_string())?;
        Ok(Self {
            backing_id,
            byte_offset,
            byte_len,
        })
    }
}

/// Deduplicate overlapping/aliased physical backing ranges by `(backing_id, byte_range)`
/// interval union, returning the sorted merged intervals and their exact byte sum.
fn dedup_physical_backing_slices(
    slices: &[PhysicalTensorSlice],
) -> Result<(Vec<(u64, u64, u64)>, u128), String> {
    if slices.is_empty() {
        return Err("at least one physical tensor slice is required".to_string());
    }
    let mut ranges: Vec<(u64, u64, u64)> = Vec::with_capacity(slices.len());
    for s in slices {
        if s.byte_len == 0 {
            return Err("PhysicalTensorSlice byte_len must be > 0".to_string());
        }
        let end = s
            .byte_offset
            .checked_add(s.byte_len)
            .ok_or_else(|| "PhysicalTensorSlice byte range overflow".to_string())?;
        ranges.push((s.backing_id, s.byte_offset, end));
    }
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64, u64)> = Vec::with_capacity(ranges.len());
    for (id, start, end) in ranges {
        if let Some(last) = merged.last_mut() {
            if last.0 == id && start <= last.2 {
                last.2 = last.2.max(end);
                continue;
            }
        }
        merged.push((id, start, end));
    }
    let mut total_bytes: u128 = 0;
    for &(_, start, end) in &merged {
        total_bytes = total_bytes
            .checked_add((end - start) as u128)
            .ok_or_else(|| "deduplicated physical byte footprint overflow".to_string())?;
    }
    Ok((merged, total_bytes))
}

/// Arithmetic counting convention for compute operations (`1` op/MAC vs `2` FLOPs/MAC).
///
/// Prevents silently dividing a 1-op/MAC compulsory count by a 2-FLOP/MAC
/// architectural ceiling (which would fabricate an artificially low 2× floor).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum ComputeOpConvention {
    /// Multiply-accumulate count (`M * N * K`, 1 op per MAC).
    Macs,
    /// Fused multiply-add FLOP count (`2 * M * N * K`, 2 FLOPs per MAC).
    Flops,
}

impl ComputeOpConvention {
    pub const fn ops_per_mac(self) -> u8 {
        match self {
            Self::Macs => 1,
            Self::Flops => 2,
        }
    }
}

/// Compute hardware service axis admissible for problem-derived compulsory
/// arithmetic work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum ComputeServiceAxis {
    MatrixCompute,
    VectorCompute,
    PackedIntDotCompute,
}

/// Kind of mathematical problem bound to a [`ProblemIdentity`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
enum ProblemKind {
    Contraction {
        m: u64,
        n: u64,
        k: u64,
        compulsory_dram_bytes: u128,
        output_materialized_to_dram: bool,
    },
    Streaming {
        compulsory_dram_bytes: u128,
        output_materialized_to_dram: bool,
    },
}

fn push_len_prefixed_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_slice(buf: &mut Vec<u8>, s: &PhysicalTensorSlice) {
    buf.extend_from_slice(&s.backing_id.to_le_bytes());
    buf.extend_from_slice(&s.byte_offset.to_le_bytes());
    buf.extend_from_slice(&s.byte_len.to_le_bytes());
}

/// Identity of the declared service problem. Layout, dimensions and boundary
/// facts are shared between memory and compute demand for the same comparison.
/// A streaming footprint alone cannot identify a program or prove its semantics.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct ProblemIdentity {
    scope: ComparisonScope,
    kind: ProblemKind,
}

impl ProblemIdentity {
    /// Mint a single [`ProblemIdentity`] for contraction `C[m, n] = A[m, k] * B[k, n]`
    /// from its full mathematical, physical-layout, and measurement boundary facts.
    #[allow(clippy::too_many_arguments)]
    pub fn for_contraction(
        m: u64,
        n: u64,
        k: u64,
        a_backing: PhysicalTensorSlice,
        b_backing: PhysicalTensorSlice,
        out_backing: PhysicalTensorSlice,
        output_materialized_to_dram: bool,
        device_identity: impl Into<String>,
        precision_tag: impl Into<String>,
        residency: ResidencyScope,
        timing_boundary: TimingBoundary,
        concurrency: u32,
        window: ServiceWindow<'_>,
    ) -> Result<Self, String> {
        if m == 0 || n == 0 || k == 0 {
            return Err("contraction dimensions m, n, k must all be > 0".to_string());
        }
        let mut active = vec![a_backing, b_backing];
        if output_materialized_to_dram {
            active.push(out_backing);
        }
        let (merged, compulsory_dram_bytes) = dedup_physical_backing_slices(&active)?;
        if compulsory_dram_bytes == 0 {
            return Err("derived compulsory bytes must be > 0".to_string());
        }

        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(b"seismic:problem_identity:contraction");
        buf.extend_from_slice(&m.to_le_bytes());
        buf.extend_from_slice(&n.to_le_bytes());
        buf.extend_from_slice(&k.to_le_bytes());
        buf.push(u8::from(output_materialized_to_dram));
        // Hash active operand physical slices (preserving per-operand layout/offset/aliasing)
        // as well as the canonical deduplicated interval union.
        push_slice(&mut buf, &a_backing);
        push_slice(&mut buf, &b_backing);
        if output_materialized_to_dram {
            push_slice(&mut buf, &out_backing);
        }
        buf.extend_from_slice(&(merged.len() as u64).to_le_bytes());
        for (id, start, end) in &merged {
            buf.extend_from_slice(&id.to_le_bytes());
            buf.extend_from_slice(&start.to_le_bytes());
            buf.extend_from_slice(&end.to_le_bytes());
        }
        let scope = ComparisonScope::try_new(
            device_identity,
            precision_tag,
            residency,
            timing_boundary,
            concurrency,
            window,
            buf,
        )?;
        Ok(Self {
            scope,
            kind: ProblemKind::Contraction {
                m,
                n,
                k,
                compulsory_dram_bytes,
                output_materialized_to_dram,
            },
        })
    }

    /// Mint a single [`ProblemIdentity`] for a streaming problem from its explicit
    /// physical backing slices and measurement boundary facts.
    #[allow(clippy::too_many_arguments)]
    pub fn for_streaming(
        live_inputs: &[PhysicalTensorSlice],
        live_outputs: &[PhysicalTensorSlice],
        output_materialized_to_dram: bool,
        device_identity: impl Into<String>,
        precision_tag: impl Into<String>,
        residency: ResidencyScope,
        timing_boundary: TimingBoundary,
        concurrency: u32,
        window: ServiceWindow<'_>,
    ) -> Result<Self, String> {
        let mut active = Vec::with_capacity(live_inputs.len() + live_outputs.len());
        active.extend_from_slice(live_inputs);
        if output_materialized_to_dram {
            active.extend_from_slice(live_outputs);
        }
        let (merged, compulsory_dram_bytes) = dedup_physical_backing_slices(&active)?;
        if compulsory_dram_bytes == 0 {
            return Err("derived compulsory bytes must be > 0".to_string());
        }

        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(b"seismic:problem_identity:streaming");
        buf.push(u8::from(output_materialized_to_dram));
        buf.extend_from_slice(&(live_inputs.len() as u64).to_le_bytes());
        for s in live_inputs {
            push_slice(&mut buf, s);
        }
        if output_materialized_to_dram {
            buf.extend_from_slice(&(live_outputs.len() as u64).to_le_bytes());
            for s in live_outputs {
                push_slice(&mut buf, s);
            }
        }
        buf.extend_from_slice(&(merged.len() as u64).to_le_bytes());
        for (id, start, end) in &merged {
            buf.extend_from_slice(&id.to_le_bytes());
            buf.extend_from_slice(&start.to_le_bytes());
            buf.extend_from_slice(&end.to_le_bytes());
        }
        let scope = ComparisonScope::try_new(
            device_identity,
            precision_tag,
            residency,
            timing_boundary,
            concurrency,
            window,
            buf,
        )?;
        Ok(Self {
            scope,
            kind: ProblemKind::Streaming {
                compulsory_dram_bytes,
                output_materialized_to_dram,
            },
        })
    }

    pub fn scope(&self) -> &ComparisonScope {
        &self.scope
    }

    pub const fn problem_fingerprint(&self) -> &[u8; 32] {
        self.scope.problem_fingerprint()
    }

    pub const fn compulsory_dram_bytes(&self) -> u128 {
        match self.kind {
            ProblemKind::Contraction {
                compulsory_dram_bytes,
                ..
            }
            | ProblemKind::Streaming {
                compulsory_dram_bytes,
                ..
            } => compulsory_dram_bytes,
        }
    }

    pub const fn output_materialized_to_dram(&self) -> bool {
        match self.kind {
            ProblemKind::Contraction {
                output_materialized_to_dram,
                ..
            }
            | ProblemKind::Streaming {
                output_materialized_to_dram,
                ..
            } => output_materialized_to_dram,
        }
    }

    pub const fn contraction_dims(&self) -> Option<(u64, u64, u64)> {
        match self.kind {
            ProblemKind::Contraction { m, n, k, .. } => Some((m, n, k)),
            ProblemKind::Streaming { .. } => None,
        }
    }
}

/// The units are part of the service. A compute envelope cannot omit
/// its counting convention or be used as a byte envelope.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum Service {
    /// Every identified live byte is needed and must cross cold DRAM.
    ColdDramBytes,
    /// The specified implementation performs every product on this axis.
    /// A different algorithm or split across services needs its own proof.
    StandardContraction(ComputeServiceAxis, ComputeOpConvention),
}

/// Integer work for a specified service and problem.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ServiceDemand {
    service: Service,
    operation: String,
    amount: u128,
    scope: ComparisonScope,
}

impl ServiceDemand {
    pub fn cold_dram(problem: &ProblemIdentity, operation: &str) -> Result<Self, UnknownGapReason> {
        if problem.scope.residency != ResidencyScope::ColdDram {
            return Err(UnknownGapReason::ResidencyMismatch {
                floor_residency: ResidencyScope::ColdDram,
                measured_residency: problem.scope.residency,
            });
        }
        Self::new(
            problem,
            Service::ColdDramBytes,
            operation,
            problem.compulsory_dram_bytes(),
        )
    }

    pub fn from_contraction_compute_ops(
        problem: &ProblemIdentity,
        operation: &str,
        convention: ComputeOpConvention,
        axis: ComputeServiceAxis,
    ) -> Result<Self, UnknownGapReason> {
        let (m, n, k) = problem
            .contraction_dims()
            .ok_or(UnknownGapReason::UnprovenDemand)?;
        let amount = (m as u128)
            .checked_mul(n as u128)
            .and_then(|v| v.checked_mul(k as u128))
            .and_then(|v| v.checked_mul(convention.ops_per_mac() as u128))
            .ok_or(UnknownGapReason::ArithmeticOverflow)?;
        Self::new(
            problem,
            Service::StandardContraction(axis, convention),
            operation,
            amount,
        )
    }

    fn new(
        problem: &ProblemIdentity,
        service: Service,
        operation: &str,
        amount: u128,
    ) -> Result<Self, UnknownGapReason> {
        if amount == 0 || operation.trim().is_empty() {
            return Err(UnknownGapReason::UnprovenDemand);
        }
        Ok(Self {
            scope: problem.scope.clone(),
            service,
            operation: operation.into(),
            amount,
        })
    }

    pub fn scope(&self) -> &ComparisonScope {
        &self.scope
    }
    pub const fn service(&self) -> Service {
        self.service
    }
    pub fn operation(&self) -> &str {
        &self.operation
    }
    pub const fn amount(&self) -> u128 {
        self.amount
    }
}

/// An upper envelope on completed units at every elapsed time t, measured
/// from the declared boundary. The two forms differ precisely at startup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
enum Delivery {
    /// S(t) <= units * t / interval_ns for every prefix, including the first.
    EveryPrefix {
        units: NonZeroU64,
        interval_ns: NonZeroU64,
    },
    /// No units before first_ns. At most one quantum at that instant
    /// and one additional quantum every period_ns afterwards.
    Bursts {
        units: NonZeroU64,
        first_ns: u64,
        period_ns: NonZeroU64,
    },
}

/// Conditional physical premise, including how the port can start.
/// Only explicit finite-interval claims can be used. There is no constructor
/// from a sustained rate, a calibration sample, or a serialized assertion.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ServiceEnvelope {
    scope: ComparisonScope,
    service: Service,
    operation: String,
    delivery: Delivery,
    assumption: String,
}

impl ServiceEnvelope {
    /// Use only when the bound holds from time zero even over arbitrarily
    /// short prefixes. The interval and units express an exact rational rate.
    pub fn every_prefix(
        problem: &ProblemIdentity,
        service: Service,
        operation: &str,
        units: u64,
        interval_ns: u64,
        assumption: &str,
    ) -> Result<Self, UnknownGapReason> {
        let delivery = Delivery::EveryPrefix {
            units: NonZeroU64::new(units).ok_or(UnknownGapReason::InvalidEnvelope)?,
            interval_ns: NonZeroU64::new(interval_ns).ok_or(UnknownGapReason::InvalidEnvelope)?,
        };
        Self::new(problem, service, operation, delivery, assumption)
    }

    /// The earliest first quantum includes any initial credits or in-flight
    /// work. Zero is valid and may give no positive time bound.
    pub fn bursts(
        problem: &ProblemIdentity,
        service: Service,
        operation: &str,
        units: u64,
        first_ns: u64,
        period_ns: u64,
        assumption: &str,
    ) -> Result<Self, UnknownGapReason> {
        let delivery = Delivery::Bursts {
            units: NonZeroU64::new(units).ok_or(UnknownGapReason::InvalidEnvelope)?,
            first_ns,
            period_ns: NonZeroU64::new(period_ns).ok_or(UnknownGapReason::InvalidEnvelope)?,
        };
        Self::new(problem, service, operation, delivery, assumption)
    }

    fn new(
        problem: &ProblemIdentity,
        service: Service,
        operation: &str,
        delivery: Delivery,
        assumption: &str,
    ) -> Result<Self, UnknownGapReason> {
        if operation.trim().is_empty() || assumption.trim().is_empty() {
            return Err(UnknownGapReason::InvalidEnvelope);
        }
        Ok(Self {
            scope: problem.scope.clone(),
            service,
            operation: operation.into(),
            delivery,
            assumption: assumption.into(),
        })
    }

    pub fn assumption(&self) -> &str {
        &self.assumption
    }

    /// Generalized inverse: first instant at which the upper envelope can
    /// cover all demanded units. A partial last quantum still needs its slot.
    fn earliest(&self, amount: u128) -> Result<ExactTime, UnknownGapReason> {
        let (numerator, denominator) = match self.delivery {
            Delivery::EveryPrefix { units, interval_ns } => {
                (amount.checked_mul(u128::from(interval_ns.get())), units)
            }
            Delivery::Bursts {
                units,
                first_ns,
                period_ns,
            } => (
                ((amount - 1) / u128::from(units.get()))
                    .checked_mul(u128::from(period_ns.get()))
                    .and_then(|elapsed| elapsed.checked_add(u128::from(first_ns))),
                NonZeroU64::MIN,
            ),
        };
        let numerator = numerator.ok_or(UnknownGapReason::ArithmeticOverflow)?;
        if numerator == 0 {
            return Err(UnknownGapReason::NoPositiveBound);
        }
        Ok(ExactTime {
            numerator,
            denominator,
        })
    }
}

/// Nanoseconds as an exact fraction. Compare whole parts first to avoid
/// overflow. Remainders and denominators are each smaller than 2^64.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
struct ExactTime {
    numerator: u128,
    denominator: NonZeroU64,
}

impl ExactTime {
    fn cmp_value(self, other: Self) -> Ordering {
        let (a, b) = (self.numerator, u128::from(self.denominator.get()));
        let (c, d) = (other.numerator, u128::from(other.denominator.get()));
        (a / b)
            .cmp(&(c / d))
            .then_with(|| ((a % b) * d).cmp(&((c % d) * b)))
    }

    /// Enclose a positive integer even at u128::MAX where a cast back from
    /// 2^128 saturates. An exactly representable integer needs no widening.
    fn enclose(n: u128) -> (f64, f64) {
        let f = n as f64;
        if f >= 2.0_f64.powi(128) || f as u128 > n {
            (f.next_down(), f)
        } else if (f as u128) < n {
            (f, f.next_up())
        } else {
            (f, f)
        }
    }

    fn interval_ns(self) -> (f64, f64) {
        let d = u128::from(self.denominator.get());
        if self.numerator.is_multiple_of(d) {
            return Self::enclose(self.numerator / d);
        }
        let (lo, hi) = Self::enclose(self.numerator);
        let (d_lo, d_hi) = Self::enclose(d);
        (ratio_bounds(lo, d_hi).0, ratio_bounds(hi, d_lo).1)
    }
}

/// Reason a resource comparison could not be made.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum UnknownGapReason {
    /// Two methods of evaluating the same contraction can substitute for one another.
    AlternativeComputeServices,
    /// The observation and the independent lower bound cannot both be true.
    MeasurementBelowBound,
    /// The represented endpoints overlap the bound only because of rounding.
    UnresolvedRounding,
    /// A size estimate or an unscoped sample cannot establish compulsory work.
    UnprovenDemand,
    /// The conservative ratio cannot be represented in the available units.
    UnrepresentableRatio,

    /// No finite-interval service law was supplied.
    MissingEnvelope,
    /// An operation, initial-state assumption or positive capacity is missing.
    InvalidEnvelope,
    /// Even immediate completion is consistent with the service envelope.
    NoPositiveBound,
    /// Exact integer demand or time exceeds the represented range.
    ArithmeticOverflow,
    /// Compulsory compute work and service envelope disagree on
    /// MAC vs FLOP counting convention (e.g. 1-op/MAC work vs 2-FLOP/MAC rate).
    OpConventionMismatch {
        work_convention: ComputeOpConvention,
        envelope_convention: ComputeOpConvention,
    },
    /// Compulsory work and service envelope refer to different
    /// hardware service axes.
    ServiceMismatch {
        work_service: Service,
        envelope_service: Service,
    },
    /// Compulsory work and service envelope
    /// refer to different operations (e.g. `"fp16_mma"` vs `"f32_vec"` on the
    /// same service).
    OperationMismatch {
        expected_operation: String,
        actual_operation: String,
    },
    /// Service bound device identity and measured execution device identity disagree.
    DeviceIdentityMismatch {
        floor_device: String,
        measured_device: String,
    },
    /// Service bound timing boundary and measured execution boundary disagree
    /// (e.g. `DeviceBusy` vs `WallClock`).
    TimingBoundaryMismatch {
        floor_boundary: TimingBoundary,
        measured_boundary: TimingBoundary,
    },
    /// Service bound residency boundary and measured execution residency
    /// disagree (e.g. `ColdDram` bound paired with `WarmCache` timing).
    ResidencyMismatch {
        floor_residency: ResidencyScope,
        measured_residency: ResidencyScope,
    },
    /// Service bound precision tag and measured execution precision tag disagree.
    PrecisionMismatch {
        floor_precision: String,
        measured_precision: String,
    },
    /// Service bound concurrency and measured execution concurrency disagree.
    ConcurrencyMismatch {
        floor_concurrency: u32,
        measured_concurrency: u32,
    },
    /// Service bound problem fingerprint and measured execution problem
    /// fingerprint disagree (e.g. `4096²` floor paired with `128²` timing).
    ProblemFingerprintMismatch {
        floor_fingerprint: [u8; 32],
        measured_fingerprint: [u8; 32],
    },
}

/// The result applies only to executions satisfying the demand and the
/// stated service premise in the exact same problem and initial conditions.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ServiceTimeBound {
    work: ServiceDemand,
    envelope: ServiceEnvelope,
    earliest: ExactTime,
}

impl ServiceTimeBound {
    pub fn try_new(
        work: ServiceDemand,
        envelope: &ServiceEnvelope,
    ) -> Result<Self, UnknownGapReason> {
        check_scope_match(work.scope(), &envelope.scope)?;
        if work.operation != envelope.operation {
            return Err(UnknownGapReason::OperationMismatch {
                expected_operation: work.operation.clone(),
                actual_operation: envelope.operation.clone(),
            });
        }
        if let (
            Service::StandardContraction(a, work_convention),
            Service::StandardContraction(b, envelope_convention),
        ) = (work.service, envelope.service)
        {
            if a == b && work_convention != envelope_convention {
                return Err(UnknownGapReason::OpConventionMismatch {
                    work_convention,
                    envelope_convention,
                });
            }
        }
        if work.service != envelope.service {
            return Err(UnknownGapReason::ServiceMismatch {
                work_service: work.service,
                envelope_service: envelope.service,
            });
        }
        let earliest = envelope.earliest(work.amount)?;
        Ok(Self {
            work,
            envelope: envelope.clone(),
            earliest,
        })
    }

    /// If both demands are compulsory, either independently bounds the
    /// program. Return the stronger term, retaining its premise. Alternative
    /// compute paths cannot be declared compulsory by combining them here.
    pub fn roofline_max(a: &Self, b: &Self) -> Result<Self, UnknownGapReason> {
        check_scope_match(a.scope(), b.scope())?;
        if let (Service::StandardContraction(x, _), Service::StandardContraction(y, _)) =
            (a.work.service, b.work.service)
        {
            if x != y || a.work.operation != b.work.operation {
                return Err(UnknownGapReason::AlternativeComputeServices);
            }
        }
        Ok(if b.earliest.cmp_value(a.earliest).is_gt() {
            b.clone()
        } else {
            a.clone()
        })
    }

    pub fn work(&self) -> &ServiceDemand {
        &self.work
    }
    pub fn envelope(&self) -> &ServiceEnvelope {
        &self.envelope
    }
    pub fn scope(&self) -> &ComparisonScope {
        self.work.scope()
    }
    pub const fn timing_boundary(&self) -> TimingBoundary {
        self.work.scope.timing_boundary
    }
    pub const fn residency(&self) -> ResidencyScope {
        self.work.scope.residency
    }
    pub fn exact_ns(&self) -> (u128, u64) {
        (self.earliest.numerator, self.earliest.denominator.get())
    }
    pub fn lower_bound_ns(&self) -> f64 {
        self.earliest.interval_ns().0
    }
}

pub fn check_scope_match(
    floor_scope: &ComparisonScope,
    measured_scope: &ComparisonScope,
) -> Result<(), UnknownGapReason> {
    if floor_scope.device_identity() != measured_scope.device_identity() {
        return Err(UnknownGapReason::DeviceIdentityMismatch {
            floor_device: floor_scope.device_identity().to_string(),
            measured_device: measured_scope.device_identity().to_string(),
        });
    }
    if floor_scope.timing_boundary() != measured_scope.timing_boundary() {
        return Err(UnknownGapReason::TimingBoundaryMismatch {
            floor_boundary: floor_scope.timing_boundary(),
            measured_boundary: measured_scope.timing_boundary(),
        });
    }
    if floor_scope.residency() != measured_scope.residency() {
        return Err(UnknownGapReason::ResidencyMismatch {
            floor_residency: floor_scope.residency(),
            measured_residency: measured_scope.residency(),
        });
    }
    if floor_scope.precision_tag() != measured_scope.precision_tag() {
        return Err(UnknownGapReason::PrecisionMismatch {
            floor_precision: floor_scope.precision_tag().to_string(),
            measured_precision: measured_scope.precision_tag().to_string(),
        });
    }
    if floor_scope.concurrency() != measured_scope.concurrency() {
        return Err(UnknownGapReason::ConcurrencyMismatch {
            floor_concurrency: floor_scope.concurrency(),
            measured_concurrency: measured_scope.concurrency(),
        });
    }
    if floor_scope.problem_fingerprint() != measured_scope.problem_fingerprint() {
        return Err(UnknownGapReason::ProblemFingerprintMismatch {
            floor_fingerprint: *floor_scope.problem_fingerprint(),
            measured_fingerprint: *measured_scope.problem_fingerprint(),
        });
    }
    Ok(())
}

/// TwoSum retains the error of the rounded sum. This keeps exact endpoints
/// exact, and widens only the side that would otherwise exclude the truth.
fn sum_bounds(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let t = s - a;
    let residual = (a - (s - t)) + (b - t);
    enclose_residual(s, residual)
}

fn enclose_residual(value: f64, residual: f64) -> (f64, f64) {
    if residual < 0.0 {
        (value.next_down(), value)
    } else if residual > 0.0 {
        (value, value.next_up())
    } else {
        (value, value)
    }
}

/// The denominator lies in `[2^-64, 2^128]`. For numerators >= 1, the
/// product's least significant bit is well above the subnormal range,
/// so the fused residual has the correct sign even for exact division.
fn ratio_bounds(n: f64, d: f64) -> (f64, f64) {
    let q = n / d;
    if n >= 1.0 && q.is_finite() {
        enclose_residual(q, (-q).mul_add(d, n))
    } else {
        (q.next_down().max(0.0), q.next_up())
    }
}

/// Validated untraced execution time measurement `median_ns ± delta_ns` bound
/// to its exact [`ComparisonScope`].
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct MeasuredExecutionTime {
    median_ns: f64,
    delta_ns: f64,
    scope: ComparisonScope,
}

impl MeasuredExecutionTime {
    pub fn try_new(median_ns: f64, delta_ns: f64, scope: ComparisonScope) -> Result<Self, String> {
        if !median_ns.is_finite() || median_ns <= 0.0 {
            return Err("measured_median_ns must be finite and > 0".to_string());
        }
        if !delta_ns.is_finite()
            || delta_ns < 0.0
            || delta_ns >= median_ns
            || !(median_ns + delta_ns).is_finite()
        {
            return Err(
                "measured_delta_ns must be finite and in [0, measured_median_ns)".to_string(),
            );
        }
        Ok(Self {
            median_ns,
            delta_ns,
            scope,
        })
    }

    pub const fn median_ns(&self) -> f64 {
        self.median_ns
    }

    pub const fn delta_ns(&self) -> f64 {
        self.delta_ns
    }

    pub fn lo_ns(&self) -> f64 {
        sum_bounds(self.median_ns, -self.delta_ns).0
    }

    pub fn hi_ns(&self) -> f64 {
        sum_bounds(self.median_ns, self.delta_ns).1
    }

    pub fn scope(&self) -> &ComparisonScope {
        &self.scope
    }

    pub const fn timing_boundary(&self) -> TimingBoundary {
        self.scope.timing_boundary
    }

    pub const fn residency(&self) -> ResidencyScope {
        self.scope.residency
    }
}

/// A numerical comparison is conditional on the declared problem, service
/// and timing scope. Even equality supplies no proof that every legal plan
/// needs this service or that the measured execution solved the problem.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub enum FloorComparison {
    Conditional(Box<ServiceRatio>),
    UnknownGap {
        measured_ns: f64,
        reason: UnknownGapReason,
    },
}

impl FloorComparison {
    pub fn conditional(&self) -> Option<&ServiceRatio> {
        match self {
            Self::Conditional(bounds) => Some(bounds),
            Self::UnknownGap { .. } => None,
        }
    }

    pub const fn is_unknown_gap(&self) -> bool {
        matches!(self, Self::UnknownGap { .. })
    }
}

/// Ratio to one declared service bound, retaining its assumptions.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct ServiceRatio {
    /// Optimistic ratio `(U - delta_U) / L`.
    ratio_lo: f64,
    /// Point ratio `U / L`.
    ratio_nominal: f64,
    /// Upper endpoint of the ratio `(U + delta_U) / L`.
    ratio_hi: f64,
    bound: ServiceTimeBound,
}

impl ServiceRatio {
    /// Assume the supplied measurement interval is valid. Its endpoints
    /// and the ratio endpoints are rounded outwards. The nominal ratio is
    /// for display only and never decides equality or a margin.
    pub fn compute(floor: &ServiceTimeBound, measured: &MeasuredExecutionTime) -> FloorComparison {
        let unknown = |reason| FloorComparison::UnknownGap {
            measured_ns: measured.median_ns(),
            reason,
        };
        if let Err(reason) = check_scope_match(floor.scope(), measured.scope()) {
            return unknown(reason);
        }
        let (l_lo, l_hi) = floor.earliest.interval_ns();
        let u_lo = measured.lo_ns();
        let (hi_lo, u_hi) = sum_bounds(measured.median_ns, measured.delta_ns);
        if u_hi < l_lo {
            return unknown(UnknownGapReason::MeasurementBelowBound);
        }
        if hi_lo < l_hi {
            return unknown(UnknownGapReason::UnresolvedRounding);
        }
        let ratio_hi = ratio_bounds(u_hi, l_lo).1;
        if !ratio_hi.is_finite() {
            return unknown(UnknownGapReason::UnrepresentableRatio);
        }
        FloorComparison::Conditional(Box::new(Self {
            ratio_lo: ratio_bounds(u_lo, l_hi).0,
            ratio_nominal: measured.median_ns() / l_lo,
            ratio_hi,
            bound: floor.clone(),
        }))
    }

    pub const fn ratio_lo(&self) -> f64 {
        self.ratio_lo
    }

    pub const fn ratio_nominal(&self) -> f64 {
        self.ratio_nominal
    }

    pub const fn ratio_hi(&self) -> f64 {
        self.ratio_hi
    }

    pub fn bound(&self) -> &ServiceTimeBound {
        &self.bound
    }

    pub fn floor_lower_bound_ns(&self) -> f64 {
        self.bound.lower_bound_ns()
    }

    pub fn scope(&self) -> &ComparisonScope {
        self.bound.scope()
    }

    pub const fn timing_boundary(&self) -> TimingBoundary {
        self.bound.timing_boundary()
    }

    pub const fn residency(&self) -> ResidencyScope {
        self.bound.residency()
    }

    /// Only positive margins can be supported by an inexact observation.
    pub fn within_service_margin(&self, epsilon: f64) -> bool {
        epsilon.is_finite() && epsilon > 0.0 && self.ratio_hi <= sum_bounds(1.0, epsilon).0
    }
}
