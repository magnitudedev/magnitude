//! Optional diagnostics at program formation. Compilers working on behalf
//! of one opened device share this scope, including compiler pool threads.
//! No replay or dispatch path touches the collector.

use super::FormedCompiledKernel;
use crate::api::device::DeviceInner;
use seismic_lang::program::types::StagedBindings;
use seismic_native_target::LaunchProgram;
use std::sync::{Mutex, OnceLock};

/// One selected executable, with its driver's measured launch properties.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct KernelStatistics {
    pub entry: String,
    pub bindings: StagedBindings,
    /// A diagnostic description. Scoped precision maps can have structured
    /// keys and are not representable as JSON objects.
    pub precision: String,
    pub artifact: String,
    pub launches: Vec<LaunchProgram>,
}

#[derive(Default)]
pub(crate) struct FormationSink(OnceLock<Mutex<Option<Vec<KernelStatistics>>>>);

impl FormationSink {
    fn start(&self) -> Result<FormationTrace<'_>, &'static str> {
        let sink = self.0.get_or_init(Default::default);
        let mut active = sink.lock().expect("formation trace lock poisoned");
        if active.is_some() {
            return Err("a formation trace is already active on this device");
        }
        *active = Some(Vec::new());
        Ok(FormationTrace { sink })
    }

    pub(crate) fn record(&self, kernel: &FormedCompiledKernel) {
        let Some(sink) = self.0.get() else { return };
        let mut active = sink.lock().expect("formation trace lock poisoned");
        let Some(records) = active.as_mut() else {
            return;
        };
        let prepared = kernel.prepared();
        let launches = prepared
            .lowered_kernels()
            .iter()
            .enumerate()
            .map(|(i, lowered)| LaunchProgram {
                threads: lowered
                    .source
                    .entries
                    .first()
                    .and_then(|entry| entry.group_size)
                    .map(|size| size.into_iter().map(u64::from).product()),
                statistics: kernel.launch_stats().get(i).cloned().unwrap_or_default(),
            })
            .collect();
        records.push(KernelStatistics {
            entry: prepared.entry_name().to_owned(),
            bindings: prepared.bindings().clone(),
            precision: format!("{:?}", prepared.precision()),
            artifact: kernel.artifact_identity().0.clone(),
            launches,
        });
    }
}

impl DeviceInner {
    pub fn trace_formation(&self) -> Result<FormationTrace<'_>, &'static str> {
        self.formation_trace.start()
    }
}

/// Exclusive scope on one opened device. An early error or unwind discards
/// the incomplete trace and permits the next scope to start.
#[must_use]
pub struct FormationTrace<'a> {
    sink: &'a Mutex<Option<Vec<KernelStatistics>>>,
}

impl FormationTrace<'_> {
    pub fn collect(self) -> Vec<KernelStatistics> {
        let mut active = self.sink.lock().expect("formation trace lock poisoned");
        std::mem::take(active.as_mut().expect("trace owns its slot"))
    }
}

impl Drop for FormationTrace<'_> {
    fn drop(&mut self) {
        let discarded = self
            .sink
            .lock()
            .expect("formation trace lock poisoned")
            .take();
        drop(discarded);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formation_trace_excludes_overlap_and_releases_on_error_or_collection() {
        let sink = FormationSink::default();
        let scope = sink.start().unwrap();
        assert!(sink.start().is_err());
        drop(scope);
        assert!(sink.start().unwrap().collect().is_empty());
        assert!(sink.start().is_ok());
    }
}
