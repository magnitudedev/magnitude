//! A diagnostic record for each device and rank a preparation or load uses.
//! Keep wall time separate from summed toolchain time and counts. A live
//! executable can be selected without any new toolchain calls.

use super::{internal, ExecutionManifest, LoadError};
use magnitude_executor::FormationReport;
use seismic::{device::DeviceProperties, Device, FormationTrace, FormedPrograms, KernelStatistics};
use serde::{Deserialize, Serialize};
use std::{io::Write, path::Path, time::Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FormationWork {
    Prepare,
    Load,
    Deferred,
}

impl From<FormationReport> for FormationWork {
    fn from(report: FormationReport) -> Self {
        match report {
            FormationReport::Formed { .. } => Self::Prepare,
            FormationReport::Deferred => Self::Deferred,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct FormationRecord {
    pub work: FormationWork,
    pub rank: usize,
    pub device: String,
    pub backend: seismic::BackendName,
    pub registers_per_thread: Option<u64>,
    pub registers_per_group: Option<u64>,
    pub seconds: f64,
    pub toolchain_seconds: f64,
    pub programs: usize,
    pub compiles: u64,
    pub load_misses: u64,
    pub kernels: Vec<KernelStatistics>,
}

pub(super) struct FormationScope<'a>(Option<Recording<'a>>);

struct Recording<'a> {
    path: &'a Path,
    rank: usize,
    device: &'a Device,
    trace: FormationTrace<'a>,
    before: FormedPrograms,
    start: Instant,
}

impl<'a> FormationScope<'a> {
    pub(super) fn start(
        manifest: &'a ExecutionManifest,
        device: &'a Device,
        rank: usize,
    ) -> Result<Self, LoadError> {
        let Some(path) = manifest.tuning_trace.as_deref() else {
            return Ok(Self(None));
        };
        Ok(Self(Some(Recording {
            path,
            rank,
            device,
            trace: device.trace_formation().map_err(internal)?,
            before: device.programs_formed(),
            start: Instant::now(),
        })))
    }

    pub(super) fn finish(self, work: FormationWork) -> Result<(), LoadError> {
        let Some(Recording {
            path,
            rank,
            device,
            trace,
            before,
            start,
        }) = self.0
        else {
            return Ok(());
        };
        let seconds = start.elapsed().as_secs_f64();
        let after = device.programs_formed();
        let kernels = trace.collect();
        let (registers_per_thread, registers_per_group) = match device.properties() {
            DeviceProperties::Cuda(p) => (
                Some(p.registers_per_thread.get()),
                Some(p.registers_per_group.get()),
            ),
            DeviceProperties::Vulkan(p) => {
                (p.registers_per_thread.get(), p.registers_per_group.get())
            }
            DeviceProperties::Cpu(_) | DeviceProperties::Metal(_) => (None, None),
        };
        let record = FormationRecord {
            work,
            rank,
            device: device.info().name().to_owned(),
            backend: device.info().backend(),
            registers_per_thread,
            registers_per_group,
            seconds,
            toolchain_seconds: after.seconds - before.seconds,
            programs: after.programs - before.programs,
            compiles: after.compiles - before.compiles,
            load_misses: after.load_misses - before.load_misses,
            kernels,
        };
        record
            .append(path)
            .map_err(|error| internal(format!("formation trace {}: {error}", path.display())))
    }
}

impl FormationRecord {
    fn append(&self, path: &Path) -> std::io::Result<()> {
        let mut line = serde_json::to_vec(self)?;
        line.push(b'\n');
        // A trace may span several processes and concurrent ranks. Serialize
        // before taking the file lock and hold it across any partial writes.
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(path)?;
        file.lock()?;
        file.write_all(&line)
    }
}
