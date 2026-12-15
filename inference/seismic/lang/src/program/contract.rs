//! Seismic Contract 3 POD types owned once in `seismic-lang` and re-exported
//! by `seismic-loop-ir`, `seismic-runtime`, and `seismic` (EP2: zero circular
//! crate dependencies, single owner).

use serde::{Deserialize, Serialize};

use crate::expr::NatExpr;
use crate::ids::{ParameterId, RepresentationId};

/// Bind-time invariant emitted by `seismic-lang` (in `LogicalKernelEntry::schema.bind_obligations`)
/// and discharged ONCE by `seismic-runtime` BEFORE kernel dispatch, allowing zero runtime
/// bounds checks inside GPU code.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum BindObligation {
    /// Every element `x` of `param` satisfies `0 <= x < bound` (or `x == absent_sentinel`).
    IndexBounds {
        param: ParameterId,
        bound: NatExpr,
        absent_sentinel: Option<u64>,
    },
    /// Every `(start, end)` pair in `param` satisfies `0 <= start <= end <= bound`.
    RangeBounds {
        param: ParameterId,
        bound: NatExpr,
    },
    /// Every non-empty `(start, end)` range in `param` is pairwise disjoint across slots
    /// (certifies race-free parallel row writes such as `out[row, vh, c]` in `gated_delta`).
    SegmentDisjoint {
        param: ParameterId,
        bound: NatExpr,
    },
    /// Every non-absent element in `param` is pairwise distinct (certifies lock-free scatter writes).
    UniqueIndex {
        param: ParameterId,
        bound: NatExpr,
        ignore_absent_sentinel: Option<u64>,
    },
    /// Value-set disjointness between two index views (replaces broken byte-disjointness):
    /// certifies `rhs[i] != lhs[j]` for all `i != j` (when `allow_same_index == true`, e.g.
    /// `previous_bank` vs `following_bank` in `gated_delta`) or for all `(i, j)` (`false`).
    IndexValueDisjoint {
        lhs: ParameterId,
        rhs: ParameterId,
        allow_same_index: bool,
    },
    /// Physical storage byte-disjointness at `granule_bytes` alignment (for raw memory aliasing ONLY,
    /// never a substitute for `IndexValueDisjoint`).
    BufferByteDisjoint {
        params: [ParameterId; 2],
        granule_bytes: u32,
    },
    /// Scalar parameter must be strictly positive (`> 0`, e.g. `block_rows > 0` in `attention_k8v4`).
    ScalarPositive {
        param: ParameterId,
    },
    /// Certifies block-sparse selection bitmap has enough bits for every chained span row:
    /// `ceil_div(sum_spans(row), block_rows) <= bitmap_bits`.
    SelectionCapacity {
        span_params: Vec<ParameterId>,
        block_rows_param: ParameterId,
        bitmap_bits: NatExpr,
    },
    /// Every element of a niche-packed enum buffer falls within one of the declared valid ranges.
    NicheEnumValid {
        param: ParameterId,
        /// Inclusive `(lo, hi)` ranges in storage bit-space (symbolic upper bounds resolved at bind).
        valid_ranges: Vec<(NatExpr, NatExpr)>,
    },
}

/// Checked write-map coverage proof for a GPU producer certifying an index/range/enum output.
/// Rules out partial or colliding writes (e.g. two writes to element 0 leaving element 1 stale).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WriteCoverageProof {
    /// Direct dense indexing covering every logical element of the output view domain.
    FullDenseRange,
    /// Certified injective write map whose domain length equals the full output view extent.
    FullInjectiveMap { domain_len: u64 },
}

/// Monotonic non-zero identity of a pooled, lent, aliased, or table-remapped
/// slab lease (`SlabHold` / `Slots::table_lease`).
///
/// Kept strictly distinct from physical [`ViewGeometryKey::allocation_id`]: a
/// backing `PoolBlock` retains one physical `allocation_id` (and `AccessGroup`,
/// write generation, alias exclusion, and hazard pins) for its entire lifetime,
/// while each slab lease carved from its granules or table remap receives a
/// fresh, strictly monotonic `SlabLeaseId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct SlabLeaseId(std::num::NonZeroU64);

impl SlabLeaseId {
    /// Construct a typed slab lease ID from a non-zero raw counter value.
    #[inline]
    pub const fn new(raw: u64) -> Option<Self> {
        match std::num::NonZeroU64::new(raw) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Construct directly from a [`std::num::NonZeroU64`].
    #[inline]
    pub const fn from_non_zero(raw: std::num::NonZeroU64) -> Self {
        Self(raw)
    }

    /// Underlying non-zero `u64` lease identifier.
    #[inline]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl std::fmt::Display for SlabLeaseId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Exact view geometry & representation fingerprint verified by `BufferCert` and `ValidatedIndexCache`.
/// Prevents reinterpreting a validated byte slice under a different shape, stride, repr, or recycled slab lease.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ViewGeometryKey {
    pub allocation_id: u64,
    /// Typed monotonic slab lease identity when this view belongs to a slab
    /// (`SlabHold`) or slabbed logical table snapshot (`Slots::table_lease`);
    /// `None` for non-slabbed plain allocations.
    pub slab_lease: Option<SlabLeaseId>,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub repr: RepresentationId,
    pub shape: Vec<usize>,
    pub strides: Vec<isize>,
}

/// Certified envelope for -log(-log(u)), with u clamped to
/// [2^-24, 1 - 2^-24]. The mathematical maximum is below 16.64.
/// The binary32 + FTZ profile certifies 16.75, or a looser finite bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub struct GumbelNoiseBits(u32);

impl GumbelNoiseBits {
    pub const CERTIFIED: Self = Self(16.75f32.to_bits());

    pub fn value(self) -> f32 {
        f32::from_bits(self.0)
    }

    /// Shared by source checking and specialization, so a staged constant
    /// cannot invalidate a certificate after the source was checked.
    pub fn for_clause(
        law: &super::ast::LawExpr,
        clause: &super::ast::PruneClause,
        constants: &std::collections::BTreeMap<String, super::ConstValue>,
    ) -> Result<Self, &'static str> {
        use super::ast::{ExprKind, LawExpr};
        if clause.rule_name != "GumbelPhiloxUpperBound" {
            return Err("unknown pruning certificate");
        }
        let valid_law = matches!(law, LawExpr::Product { fields, .. }
            if matches!(fields.as_slice(), [
                (_, LawExpr::Named { name: first, args: a, .. }),
                (_, LawExpr::Named { name: second, args: b, .. }),
            ] if first == "Or" && a.is_empty() && second == "ArgMaxTieLowest" && b.is_empty()));
        if !valid_law {
            return Err("Gumbel pruning requires the product (Or, ArgMaxTieLowest)");
        }
        let [arg] = clause.args.as_slice() else {
            return Err("Gumbel pruning requires one binary32 upper bound");
        };
        let bits = match &arg.kind {
            ExprKind::FloatLit(s, _) =>
                s.parse::<f32>().map_err(|_| "invalid binary32 upper bound")?.to_bits(),
            ExprKind::Ident(name) => match constants.get(name) {
                Some(super::ConstValue::F32Bits(bits)) => *bits,
                _ => return Err("prune bound must be a binary32 constant"),
            },
            _ => return Err("prune bound must be a binary32 constant"),
        };
        Self::try_from(bits)
    }
}

impl TryFrom<u32> for GumbelNoiseBits {
    type Error = &'static str;

    fn try_from(bits: u32) -> Result<Self, Self::Error> {
        let value = f32::from_bits(bits);
        if value.is_finite() && value >= Self::CERTIFIED.value() {
            Ok(Self(bits))
        } else {
            Err("Gumbel upper bound must be finite and at least 16.75")
        }
    }
}

impl From<GumbelNoiseBits> for u32 {
    fn from(bound: GumbelNoiseBits) -> u32 {
        bound.0
    }
}

/// Closed typed pruning rule for `Statement::Reduce`, parameterized by the operand value ID type `V`
/// (`u32` at the language/POD boundary, `seismic_loop_ir::ValId` in `seismic-loop-ir`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PruneRule<V = u32> {
    /// Coordinate-keyed Philox4x32-10 Gumbel upper bound: `Gumbel(u) <= max_noise_bits.value()`
    /// (16.75f32 under binary32 + FTZ). Bound directly to the certified library candidate producer
    /// `gumbel_candidate(logit, seed, step, token)` via typed `(base_value, bounded_score)` operands
    /// so arbitrary post-score mutations (e.g. `gumbel(...) + 100.0`) are statically rejected at typecheck.
    /// Skips RNG iff `incumbent_component` is `Some` and finite, candidate is admitted (`!is_bad`),
    /// and `base_value + max_noise < incumbent.score`.
    GumbelPhiloxUpperBound {
        max_noise_bits: GumbelNoiseBits,
        incumbent_component: usize,
        /// Structural base logit operand produced before Philox noise (`cand.base_value`).
        base_value: V,
        /// Structural score operand produced directly by `gumbel_candidate` (`cand.bounded_score`).
        bounded_score: V,
    },
}

/// Numerical precision profile under which a `PruneRule` upper bound is mathematically sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrunePrecisionProfile {
    Ieee754Binary32WithFtz,
}
