//! Seismic v2 Contract 3 POD types owned once in `seismic-lang` and re-exported
//! by `seismic-loop-ir`, `seismic-runtime`, and `seismic` (EP2: zero circular
//! crate dependencies, single owner).

use serde::{Deserialize, Serialize};

use crate::expr::NatExpr;
use crate::ids::{ParameterId, RepresentationId};

/// Bind-time invariant emitted by `seismic-lang` (in `LogicalEntryV2::schema.bind_obligations`)
/// and discharged ONCE by `seismic-runtime` BEFORE kernel dispatch, allowing zero runtime
/// bounds checks inside GPU code.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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

/// Exact view geometry & representation fingerprint verified by `BufferCert` and `ValidatedIndexCache`.
/// Prevents reinterpreting a validated byte slice under a different shape, stride, or repr.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ViewGeometryKey {
    pub allocation_id: u64,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub repr: RepresentationId,
    pub shape: Vec<usize>,
    pub strides: Vec<isize>,
}

/// Closed typed pruning rule for `StmtV2::Reduce`, parameterized by the operand value ID type `V`
/// (`u32` at the language/POD boundary, `seismic_loop_ir::ValId` in `seismic-loop-ir`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PruneRule<V = u32> {
    /// Coordinate-keyed Philox4x32-10 Gumbel upper bound: `Gumbel(u) <= f32::from_bits(max_noise_bits)`
    /// (16.75f32 under binary32 + FTZ). Bound directly to the certified library candidate producer
    /// `gumbel_candidate(logit, seed, step, token)` via typed `(base_value, bounded_score)` operands
    /// so arbitrary post-score mutations (e.g. `gumbel(...) + 100.0`) are statically rejected at typecheck.
    /// Skips RNG iff `incumbent_component` is `Some` and finite, candidate is admitted (`!is_bad`),
    /// and `base_value + max_noise < incumbent.score`.
    GumbelPhiloxUpperBound {
        max_noise_bits: u32,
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
