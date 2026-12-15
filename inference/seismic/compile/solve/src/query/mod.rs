//! Factored query engines (`Qualify`, `AxisProjection`, `Formation`, `Optimize`).

pub mod formation;
pub mod optimize;
pub mod projection;
pub mod qualify;

pub use formation::{
    ContinuationContext, FormationExclusionCertificate, FormationQuery, FormationStep,
    ProvedIncumbent,
};
pub use optimize::{AxisIntervals, OptimizeOutcome, OptimizeQuery};
pub use projection::{
    can_subsume, compare_projected_cost, compare_projected_cost_masked, project_axis_cached,
    project_axis_cached_for_mode, project_axis_cached_with_visibility, project_axis_uncached,
    project_axis_uncached_for_mode, service_load_components, AxisProjection, ChannelRateKey,
    ChoicePricer, CurveRelation, FormationGeometry, HardwareLaunchPricer, HingeCurve, HingeTerm,
    LowerBoundVector, PointwiseCostRelation, ProjectedChoice, ProjectedCost, ProjectionCache,
    ProjectionCacheKey, ProjectionQueryMode, SharedWorldDemand, SubsumptionDecision, TwinWitness,
    WorldPointCost, ALL_SERVICE_AXES_MASK, SERVICE_COUNT,
};
pub use qualify::{
    validate_region_dag_acyclic, QualifiedBoundaryWitness, QualifyOutcome, QualifyQuery,
};
