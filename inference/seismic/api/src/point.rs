//! Measured workloads reuse the same ordered dispatches as execution.
use crate::kernel::DispatchError;
use crate::measure::{Gauge, Pending, Work};
use crate::{BackendName, CallError, Charges, ExecutionError, PhysicalIdentity, TensorError};
use seismic_runtime::execution::dispatch::{DispatchBatch, ReplayBatch};
use std::cell::LazyCell;
use std::num::NonZeroUsize;
use std::time::Instant;

/// How to time repeated passes over a prepared batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GraphTiming {
    /// Encode the passes together and read the device's submission timestamps.
    Device,
    /// Wait for each pass before submitting the next one. Measure host time.
    Waited,
    /// Submit every pass before waiting for any of them. Measure host time.
    Queued,
}

/// One replayable workload. A pass is the complete batch, including any
/// rotation of inputs the caller bound to reduce cache reuse.
pub struct Point {
    replay: ReplayBatch,
    charges: Charges,
    timing: GraphTiming,
    calls: NonZeroUsize,
}

/// The same sample can be waited on and read repeatedly. Resolve its timing
/// and release the execution pins only once.
pub struct PointPending(
    LazyCell<Result<f64, CallError>, Box<dyn FnOnce() -> Result<f64, CallError>>>,
);

impl Pending<CallError> for PointPending {
    fn seconds(&self) -> Result<f64, CallError> {
        LazyCell::force(&self.0).clone()
    }

    fn wait(&self) -> Result<(), CallError> {
        self.seconds().map(drop)
    }
}

pub(crate) fn dispatch_error(error: DispatchError) -> CallError {
    CallError::Execution(match error {
        DispatchError::Execution(error)
        | DispatchError::ResultAllocation {
            error: TensorError::Execution(error),
            ..
        } => error,
        other => ExecutionError::SubmissionFailed(other.to_string()),
    })
}

impl Point {
    pub(crate) fn new(
        batch: DispatchBatch,
        charges: &Charges,
        timing: GraphTiming,
        calls_per_pass: usize,
    ) -> Result<Self, CallError> {
        let replay = batch.into_replay(charges.inner()).map_err(dispatch_error)?;
        Self::from_replay(replay, charges, timing, calls_per_pass)
    }

    pub(crate) fn from_replay(
        replay: ReplayBatch,
        charges: &Charges,
        timing: GraphTiming,
        calls_per_pass: usize,
    ) -> Result<Self, CallError> {
        let calls = NonZeroUsize::new(calls_per_pass).ok_or_else(|| {
            CallError::Execution(ExecutionError::SubmissionFailed(
                "a measured pass must include at least one call".into(),
            ))
        })?;
        Ok(Self {
            replay,
            charges: charges.share(),
            timing,
            calls,
        })
    }

    /// Time one checked pass of the bound member of a paired challenge.
    /// This observation applies only to this resident workload and opening.
    pub fn observe_candidate<E: crate::kernel::DirectEntry>(
        &self,
        challenge: &crate::kernel::KernelChallenge<E>,
        index: usize,
        expected: &[u8],
    ) -> Result<seismic_runtime::operational::ReplayObservation, String> {
        if self.timing != GraphTiming::Device || self.calls.get() != 1 {
            return Err("a candidate must be timed as one complete device entry".into());
        }
        let member = challenge.candidates().get(index)
            .and_then(|c| c.kernel.formed()).ok_or("missing formed challenge member")?;
        self.replay.observe_candidate(challenge, index, expected, member)
    }

    fn host_seconds(&self, passes: usize) -> Result<f64, CallError> {
        let queued = self.timing == GraphTiming::Queued;
        let mut pending = Vec::with_capacity(if queued { passes } else { 0 });
        let start = Instant::now();
        for _ in 0..passes {
            let dispatch = self.replay.submit(1).map_err(dispatch_error)?;
            if queued {
                pending.push(dispatch);
            } else {
                dispatch.wait().map_err(dispatch_error)?;
            }
        }
        for dispatch in pending {
            dispatch.wait().map_err(dispatch_error)?;
        }
        Ok(start.elapsed().as_secs_f64())
    }
}

fn device_sample(batch: &ReplayBatch, passes: usize) -> Result<PointPending, CallError> {
    let (pending, timing) = batch.submit_measured(passes).map_err(dispatch_error)?;
    Ok(PointPending(LazyCell::new(Box::new(move || {
        pending.wait().map_err(dispatch_error)?;
        timing.device_seconds()
    }))))
}

struct ClockGauge(ReplayBatch);

impl Gauge<CallError> for ClockGauge {
    fn submit(&self, passes: usize) -> Result<Box<dyn Pending<CallError>>, CallError> {
        Ok(Box::new(device_sample(&self.0, passes)?))
    }
}

impl Work for Point {
    type Error = CallError;
    type Pending = PointPending;
    type Clock = PhysicalIdentity;

    fn measured_implementations(&self) -> &[crate::measure::MeasuredImplementation] {
        self.replay.measured_implementations()
    }

    fn submit(&self, passes: usize) -> Result<PointPending, CallError> {
        match self.timing {
            GraphTiming::Device => device_sample(&self.replay, passes),
            GraphTiming::Waited | GraphTiming::Queued => {
                let seconds = self.host_seconds(passes)?;
                Ok(PointPending(LazyCell::new(Box::new(move || Ok(seconds)))))
            }
        }
    }

    fn calls_per_pass(&self) -> usize {
        self.calls.get()
    }

    fn submit_cold(&self, passes: usize) -> Result<PointPending, CallError> {
        self.submit(passes)
    }

    fn cold_calls_per_pass(&self) -> usize {
        self.calls.get()
    }

    fn clock(&self) -> Option<PhysicalIdentity> {
        let device = self.charges.device();
        (device.backend() != BackendName::Cpu).then(|| {
            device
                .topology()
                .physical_device(device.info().physical())
                .expect("opened device belongs to its topology")
                .identity()
                .clone()
        })
    }

    fn gauge(&self) -> Result<Box<dyn Gauge<CallError>>, CallError> {
        let replay = self
            .replay
            .fresh(self.charges.inner())
            .map_err(dispatch_error)?;
        Ok(Box::new(ClockGauge(replay)))
    }
}
