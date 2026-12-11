//! Host memory allocation and worker-pool execution for the direct native CPU route.

use crate::buffer::{Buffer, WritableBuffer};
use crate::workers::{LaunchFailure, NativeSteps, SharedWorkers};
use seismic_memory::entry::Entry;
use seismic_native_target::errors::ExecutionError;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default)]
pub struct Device;

impl Device {
    /// Host memory, the backend's one kind.
    pub fn allocate(
        &self,
        kind: u32,
        bytes: u64,
        alignment: u64,
        entry: &Arc<dyn Entry>,
    ) -> Result<WritableBuffer, ExecutionError> {
        assert_eq!(
            kind,
            crate::topology::kind().id,
            "invariant violated: a CPU allocation of kind {kind}"
        );
        WritableBuffer::new(bytes, alignment, entry)
    }

    /// One granule pool block of `bytes` in `kind`, the backend's one kind:
    /// host pages of its own at the page, whatever its size, backed and
    /// zero, charged exactly to `entry` ([`WritableBuffer::pages`]): the
    /// pool lays granules from the block's base at its granule alignment.
    pub fn allocate_block(
        &self,
        kind: u32,
        bytes: u64,
        entry: &Arc<dyn Entry>,
        _fill: seismic_memory::SlabFill,
    ) -> Result<WritableBuffer, ExecutionError> {
        assert_eq!(
            kind,
            crate::topology::kind().id,
            "invariant violated: a CPU block of kind {kind}"
        );
        WritableBuffer::pages(bytes, entry)
    }

    pub fn write(
        &self,
        buffer: &WritableBuffer,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), ExecutionError> {
        buffer.write(offset, bytes);
        Ok(())
    }

    pub fn read(
        &self,
        buffer: &Buffer,
        offset: u64,
        into: &mut [u8],
    ) -> Result<(), ExecutionError> {
        buffer.read(offset, into);
        Ok(())
    }

    pub fn buffer_len(&self, buffer: &Buffer) -> u64 {
        buffer.len()
    }

    pub fn host_address(&self, buffer: &WritableBuffer) -> Option<std::ptr::NonNull<u8>> {
        std::ptr::NonNull::new(buffer.data_pointer_mut())
    }
}

pub struct Executor {
    /// Shared by every CPU device of the process (`open_host`).
    workers: Arc<SharedWorkers>,
    /// The device's own entry of the host store, which the pool's scratch
    /// this device's launches grow is charged to.
    own: Arc<dyn Entry>,
    /// The device's properties (`seismic_lang::device::cpu`): its units are
    /// the pool's physical-core participants, the submitting thread included.
    properties: seismic_lang::device::cpu::Properties,
    /// Total participants including SMT siblings, when present on the host.
    smt_participants: usize,
}

/// The sources of a CPU device's properties: its worker pool.
struct Pool {
    participants: usize,
}

impl seismic_lang::device::cpu::Queries for Pool {
    fn worker_cores(&self) -> Option<u64> {
        Some(self.participants as u64)
    }

    fn bf16_tiles(&self) -> Option<bool> {
        Some(seismic_lang::cpu::host_bf16_tiles())
    }
}

impl Executor {
    /// The device's properties.
    pub fn properties(&self) -> &seismic_lang::device::cpu::Properties {
        &self.properties
    }

    /// Physical-core participants of the worker pool, the submitting thread
    /// included: the device's units.
    pub fn workers(&self) -> usize {
        self.properties.units.get() as usize
    }

    /// Total participants including SMT siblings, when present on the host.
    pub fn smt_workers(&self) -> usize {
        self.smt_participants
    }

    /// Run a sequence of authored native launches as one pool job and
    /// return after all complete (see [`NativeSteps`]), with the interval
    /// the job ran on `clock`. The pool is shared by the process's CPU
    /// devices, so the interval starts once this job holds it.
    pub fn run_native(
        &self,
        steps: &dyn NativeSteps,
        clock: fn() -> f64,
    ) -> (Result<(), ExecutionError>, (f64, f64)) {
        let mut workers = self.workers.lock();
        let started = clock();
        let outcome = workers.run_native(&self.own, steps).map_err(launch_error);
        (outcome, (started, clock()))
    }

    pub(crate) fn from_workers(workers: Arc<SharedWorkers>, own: Arc<dyn Entry>) -> Self {
        let (participants, smt_participants) = {
            let guard = workers.lock();
            (guard.count(), guard.smt_count())
        };
        Self {
            workers,
            own,
            properties: seismic_lang::device::cpu::describe(
                &Pool { participants },
                &Default::default(),
            )
            .expect("a worker pool answers its participants"),
            smt_participants,
        }
    }
}

fn launch_error(error: LaunchFailure) -> ExecutionError {
    match error {
        LaunchFailure::Scratch(error) => error,
    }
}
