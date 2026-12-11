//! Native multi-device collectives (`CollectiveGroup`) and link curve
//! measurement (`LinkCurve`, `PairwiseLinks`, `measure_links`) for Seismic.
//!
//! Disjoint from kernel emission and `seismic-runtime/src/native` so multi-device
//! collectives evolve cleanly with zero external collective library dependencies
//! (no NCCL).

pub mod dtype;
pub mod group;
pub mod kernels;
pub mod links;
pub mod ring;
pub mod vulkan;

pub use dtype::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits_rn, f32_to_f16_bits_rn,
    reduce_allreduce_sum_into, reference_allreduce_sum, CollectiveDType,
};
pub use group::{
    CollectiveError, CollectiveGraph, CollectiveGroup, CollectiveTransport,
    CollectiveWirePrecision, CudaCollectiveConfig, CudaCollectiveGraph, CudaCollectiveGroup,
    FailedRankDisposition, FlightTicket, HostSyncMode, PipelinedAllReduceDagOps,
    PipelinedRxChunkOp, PipelinedTxChunkOp, ReduceRounding, ReduceWriteMode,
    StreamCollectiveTicket, StreamPhaseProfiler, WholeStepGate, DEFAULT_LOW_LATENCY_THRESHOLD_BYTES,
    PREFILL_PIPE_CHUNKS,
};
pub use links::{
    measure_links, CollectiveAlgorithm, DirectedLinkKey, GroupScheduleKey, LinkCurve,
    LinkCurveSelectError, LinkMeasureError, LinkParticipant, LinkRecordKey, LinkRegime,
    LinkTransportKind, MeasureLinksOptions, PairwiseLinks, TransportCurve,
    DEFAULT_PROBE_PAYLOADS, LINK_REGIME_CROSSOVER_BYTES,
};
pub use seismic_topology::InterconnectKind;
pub use ring::{
    cyclic_geq, CollectiveRing, CommittedFlight, FlightLayout, RingError, StagedFlight,
    DEFAULT_RING_SLOTS,
};
pub use vulkan::{
    CudaHostStagedEndpoint, HostStagedCollectiveGraph, HostStagedCollectiveGroup, HostStagedConfig,
    HostStagedEndpoint, HostStagedParticipantInfo, VulkanHostStagedBridge, VulkanSubmitError,
    VulkanTimelineEndpoint,
};
