//! Measurement sessions over opened devices, their evidence and pricing inputs.
use super::CallError;
use seismic_topology::PhysicalIdentity;

pub use seismic_measure::{
    Attempt, Deadline, Gauge, HeldClocks, HeldStore, InvalidLine, JsonFileStore, Line, LineState,
    MEDIAN_TOLERANCE, Measure, MeasuredImplementation, MeasuredPoint, MemoryHierarchyProbe, Outcome, Pending, PipeKind,
    PipeThroughputProbe, Reason, Record, RecordStore, Shuffle, Stop, StoreError, Stored, Sums,
    Terms, Timing, Unformed, Work, fewest_bounding, measure, measure_all,
};

pub mod links {
    pub use seismic_measure::links::{
        CudaExchange, GroupLinkCurveBound, GroupLinkResolveError, LINK_REGIME_CROSSOVER_BYTES,
        LinkCalibrationSource, LinkCurve, LinkRegime, LinkTransportKind, PairwiseLinks,
        ResolvedGroupLinkCurve, TransportCurve,
    };
}

pub mod pricing {
    pub use seismic_measure::pricing::{
        Bytes, CallSeconds, CallTerm, DepthLadder, DevicePrice, ExpertRead, Figures, Flops, Format,
        HistoryFigure, HistoryLine, HistoryRead, HistoryTraversal, LaunchSeconds, Layout,
        MissingServiceRates, ObservedHistory, PriceError, Pricing, Rates, RecurrentScanVisits,
        RoutedSlabs, RowSlopeLine, SelectedEstimate, Storage, Work, call_seconds, calls_seconds,
        compose, decode_call_seconds, expert_union,
    };
}

/// The sustained clocks a caller holds across the devices it measures on,
/// one per physical device, each established by the first measurement there
/// and raised by every later one ([`HeldClocks`]).
pub struct Measurer {
    clocks: HeldClocks<PhysicalIdentity, CallError>,
}

impl Measurer {
    /// No clock held yet; clocks are established with readings of
    /// `reading_seconds` of device time and the evidence a lead takes at
    /// `error_rate`.
    pub fn new(error_rate: f64, reading_seconds: f64) -> Self {
        Self {
            clocks: HeldClocks::new(error_rate, reading_seconds),
        }
    }

    /// Measure the points `store` holds no record of, each formed only once
    /// `attempting` lets it proceed, none begun once `deadline` has passed
    /// and each begun timed to its end, and record each but one not formed
    /// now, whose timing failed or that was not begun
    /// ([`seismic_measure::measure_all`], the one writer of records).
    pub fn measure_all<K, W, G, F>(
        &mut self,
        points: Vec<(K, F)>,
        how: &Measure,
        deadline: seismic_measure::Deadline,
        store: &dyn RecordStore<K>,
        attempting: &mut dyn FnMut(&K) -> Attempt,
    ) -> Vec<(K, Outcome<CallError, G>)>
    where
        W: Work<Error = CallError, Clock = PhysicalIdentity>,
        G: std::fmt::Display,
        F: FnOnce() -> Result<W, seismic_measure::Unformed<G>>,
    {
        seismic_measure::measure_all(points, how, deadline, &mut self.clocks, store, attempting)
    }
}
