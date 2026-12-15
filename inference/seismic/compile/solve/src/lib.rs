//! `seismic-solve`: Standalone factored decision algebra, Residual-Domain
//! Coverage contract, monotone scoped [`EvidenceStore`], and exact query engine.
//!
//! Architectural ownership boundary:
//! - Exclusively owns feasible-set representation (`SpanTemplate`,
//!   `SpanOccurrence`, `FactoredSpace`, `ResidualDomain`, `ChoiceCoord`),
//!   scoped monotone evidence (`EvidenceStore`), and exact factored queries
//!   (`QualifyQuery`, `AxisProjection`, `FormationQuery`, `OptimizeQuery`).
//! - Depends ONLY on `seismic-schedule` and core IR/operand/physics crates —
//!   ZERO dependency on `seismic-codegen` or `seismic-runtime`.

pub mod evidence;
pub mod query;
pub mod space;
pub mod step_bridge;
pub mod template;

pub use evidence::{
    DriverObservation, EvidenceEnvironment, EvidenceEpochKey, EvidenceStore, FormationRequest,
    LoweringObservation, LoweringScopeKey, VerifiedGeometry,
};
pub use query::{
    can_subsume, compare_projected_cost, compare_projected_cost_masked, project_axis_cached,
    project_axis_cached_for_mode, project_axis_cached_with_visibility, project_axis_uncached,
    project_axis_uncached_for_mode, service_load_components, validate_region_dag_acyclic,
    AxisIntervals, AxisProjection, ChannelRateKey, ChoicePricer, ContinuationContext,
    CurveRelation, FormationExclusionCertificate, FormationGeometry, FormationQuery, FormationStep,
    HardwareLaunchPricer, HingeCurve, HingeTerm, LowerBoundVector, OptimizeOutcome, OptimizeQuery,
    PointwiseCostRelation, ProjectedChoice, ProjectedCost, ProjectionCache, ProjectionCacheKey,
    ProjectionQueryMode, ProvedIncumbent, QualifiedBoundaryWitness, QualifyOutcome, QualifyQuery,
    SharedWorldDemand, SubsumptionDecision, TwinWitness, WorldPointCost, ALL_SERVICE_AXES_MASK,
    SERVICE_COUNT,
};
pub use space::{
    ChoiceCoord, CoupledChoiceTuple, CoupledRefusalKey, CouplingConstraint, FactoredSpace,
    ResidualAxisDomain, ResidualDomain,
};
pub use step_bridge::{
    BoundaryFrontOutcome, FactoredSpanSession, ProjectedRegionWitness, ResidualLowerBound,
    SpanSolver, StepFormationOutcome, StepSpanFormationInput,
};
pub use template::{
    AxisFamily, CollectiveHops, GroupAxis, OccurrenceBindings, RealizationTopology, SpanOccurrence,
    SpanTemplate, TemplateId,
};
