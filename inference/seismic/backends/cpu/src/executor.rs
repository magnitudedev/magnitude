//! Host memory allocation and worker-pool execution for the direct native CPU route.

use crate::buffer::{Buffer, WritableBuffer};
use crate::workers::{LaunchFailure, NativeSteps};
use crate::open::HostPool;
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
    pub(crate) pool: Arc<HostPool>,
    /// The device's own entry of the host store, which the pool's scratch
    /// this device's launches grow is charged to.
    own: Arc<dyn Entry>,
}

impl Executor {
    /// The device's properties.
    pub fn properties(&self) -> &seismic_lang::device::cpu::Properties {
        &self.pool.host.properties
    }

    /// Physical-core participants of the worker pool, the submitting thread
    /// included: the device's units.
    pub fn workers(&self) -> usize {
        self.properties().units.get() as usize
    }

    /// Total participants including SMT siblings, when present on the host.
    pub fn smt_workers(&self) -> usize {
        self.workers() + self.pool.siblings.len()
    }

    /// Physical-core participant for each additional opened worker.
    pub fn sibling_owners(&self) -> &[u32] {
        &self.pool.siblings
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
        let mut workers = self.pool.workers.lock();
        let started = clock();
        let outcome = workers.run_native(&self.own, steps).map_err(launch_error);
        (outcome, (started, clock()))
    }

    /// SIMD extensions and OS tile permissions of this pool.
    pub fn instructions(&self) -> crate::Instructions {
        self.pool.instructions
    }

    pub fn tuning_identity(&self) -> String {
        self.pool.host.tuning_identity(&self.pool.siblings)
    }

    pub(crate) fn from_pool(pool: Arc<HostPool>, own: Arc<dyn Entry>) -> Self {
        Self { pool, own }
    }
}

fn launch_error(error: LaunchFailure) -> ExecutionError {
    match error {
        LaunchFailure::Scratch(error) => error,
    }
}
