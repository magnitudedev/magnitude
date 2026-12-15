//! Shared engine formation records. Wall time and aggregate toolchain time
//! measure distinct things when several compiles run concurrently.

use magnitude_engine::{FormationRecord, FormationWork};
use seismic::{BackendName, LaunchProgram, StatisticValue};
use serde_json::{Value, json};
use std::path::Path;

pub const TRACE: &str = "tuning.jsonl";

pub struct Trace {
    pub records: Vec<FormationRecord>,
}

impl Trace {
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(error) => return Err(format!("formation trace {}: {error}", path.display())),
        };
        Self::parse(&text).map_err(|error| format!("formation trace {}: {error}", path.display()))
    }

    fn parse(text: &str) -> Result<Self, String> {
        let records = text
            .lines()
            .enumerate()
            .map(|(index, line)| {
                serde_json::from_str(line).map_err(|error| format!("line {}: {error}", index + 1))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { records })
    }

    /// Keep large launch statistics in the trace. The run summary contains
    /// a row per rank with actual new toolchain work and all selected kernels.
    pub fn measurement(&self, budget_seconds: f64, fresh: bool) -> Value {
        let loads: Vec<_> = self
            .records
            .iter()
            .map(|record| {
                json!({
                    "work": record.work,
                    "rank": record.rank,
                    "device": record.device,
                    "backend": record.backend,
                    "kernels": record.kernels.len(),
                    "programs": record.programs,
                    "compiles": record.compiles,
                    "load_misses": record.load_misses,
                    "seconds": record.seconds,
                    "toolchain_seconds": record.toolchain_seconds,
                })
            })
            .collect();
        json!({"budget_seconds": budget_seconds, "fresh": fresh, "outcome": { "loads": loads }})
    }

    /// Diagnose pressure at the register ceiling. CUDA local bytes may also
    /// include stack arrays. Vulkan drivers lack a reliable spill-byte count,
    /// so saturation is a warning there. Never treat missing statistics or an
    /// unobserved launch as evidence of spill-free execution.
    pub fn default_spills(&self) -> Result<Vec<String>, String> {
        let mut spills = Vec::new();
        let mut checked = 0;
        for record in &self.records {
            if record.work == FormationWork::Deferred {
                return Err(format!("rank {} preparation was deferred", record.rank));
            }
            if !matches!(record.backend, BackendName::Cuda | BackendName::Vulkan) {
                continue;
            }
            let (Some(ceiling), Some(file)) =
                (record.registers_per_thread, record.registers_per_group)
            else {
                return Err(format!(
                    "rank {} register limits unavailable, run device probes",
                    record.rank
                ));
            };
            if record.kernels.is_empty() {
                return Err(format!("rank {} has no formed kernels", record.rank));
            }
            for kernel in &record.kernels {
                let unit = format!(
                    "rank {} {} [{}]",
                    record.rank, kernel.entry, kernel.artifact
                );
                if kernel.launches.is_empty() {
                    return Err(format!("{unit} has no formed launch"));
                }
                for (ordinal, launch) in kernel.launches.iter().enumerate() {
                    let read = |name| {
                        statistic(launch, name)
                            .ok_or_else(|| format!("{unit} launch {ordinal} missing {name}"))
                    };
                    let (registers, threads, local) = match record.backend {
                        BackendName::Cuda => (
                            read("registers")?,
                            read("max threads per block")?,
                            Some(read("local bytes")?),
                        ),
                        BackendName::Vulkan => (
                            read("Register Count")?,
                            launch.threads.ok_or_else(|| {
                                format!("{unit} launch {ordinal} missing workgroup size")
                            })?,
                            None,
                        ),
                        _ => unreachable!("backend filtered above"),
                    };
                    checked += 1;
                    let limited = registers >= ceiling || threads.saturating_mul(registers) >= file;
                    if limited && local != Some(0) {
                        let detail = local
                            .map(|bytes| format!(", {bytes} local bytes"))
                            .unwrap_or_default();
                        spills.push(format!("{unit} launch {ordinal}: {registers} registers for {threads} threads{detail}"));
                    }
                }
            }
        }
        if checked == 0 {
            return Err("no formed CUDA or Vulkan launch was checked".into());
        }
        Ok(spills)
    }
}

fn statistic(launch: &LaunchProgram, name: &str) -> Option<u64> {
    match launch
        .statistics
        .iter()
        .find(|stat| stat.name == name)?
        .value
    {
        StatisticValue::Uint(v) => Some(v),
        StatisticValue::Int(v) => v.try_into().ok(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> FormationRecord {
        FormationRecord {
            work: FormationWork::Load,
            rank: 1,
            device: "gpu".into(),
            backend: BackendName::Vulkan,
            registers_per_thread: Some(255),
            registers_per_group: Some(65536),
            seconds: 1.0,
            toolchain_seconds: 1.25,
            programs: 4,
            compiles: 2,
            load_misses: 1,
            kernels: vec![seismic::KernelStatistics {
                entry: "rope".into(),
                artifact: "a".into(),
                bindings: Default::default(),
                precision: "Exact".into(),
                launches: vec![LaunchProgram {
                    threads: Some(512),
                    statistics: vec![seismic::ProgramStatistic {
                        name: "Register Count".into(),
                        description: String::new(),
                        value: StatisticValue::Uint(128),
                    }],
                }],
            }],
        }
    }

    #[test]
    fn measurement_uses_rank_deltas_and_identifies_deferred_work() {
        let mut second = record();
        second.work = FormationWork::Deferred;
        let rows = [record(), second]
            .map(|r| serde_json::to_string(&r).unwrap())
            .join("\n");
        let trace = Trace::parse(&rows).unwrap();
        let measurement = trace.measurement(60.0, true);
        let loads = &measurement["outcome"]["loads"];
        assert_eq!(loads[0]["programs"], 4);
        assert_eq!(loads[0]["kernels"], 1);
        assert_eq!(loads[0]["load_misses"], 1);
        assert_eq!(loads[0]["toolchain_seconds"], 1.25);
        assert_eq!(loads[1]["work"], "deferred");
        assert!(trace.default_spills().is_err());
        assert!(Trace::parse("{}").is_err());
    }

    #[test]
    fn spill_checks_require_real_cuda_and_vulkan_statistics() {
        let mut trace = Trace {
            records: vec![record()],
        };
        assert_eq!(trace.default_spills().unwrap().len(), 1);
        trace.records[0].kernels[0].launches[0].threads = Some(32);
        assert!(trace.default_spills().unwrap().is_empty());
        trace.records[0].kernels[0].launches[0].threads = None;
        assert!(trace.default_spills().is_err());
        trace.records[0].backend = BackendName::Cuda;
        assert!(trace.default_spills().is_err());
        let stats = |local| {
            [
                ("registers", 255),
                ("max threads per block", 64),
                ("local bytes", local),
            ]
            .into_iter()
            .map(|(name, value)| seismic::ProgramStatistic {
                name: name.to_owned(),
                description: String::new(),
                value: StatisticValue::Uint(value),
            })
            .collect()
        };
        trace.records[0].kernels[0].launches[0].statistics = stats(0);
        assert!(trace.default_spills().unwrap().is_empty());
        trace.records[0].kernels[0].launches[0].statistics = stats(16);
        assert_eq!(trace.default_spills().unwrap().len(), 1);
    }
}
