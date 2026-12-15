//! Compiler artifact references for repeatable harness runs.

use crate::{selection::Selections, tuning::Trace};
use std::path::PathBuf;

#[derive(clap::Args, Clone, Debug)]
pub struct PinArgs {
    /// Write the set of compiler artifacts formed by this run to FILE.
    #[arg(long, value_name = "FILE",
          conflicts_with_all = ["tuning_replay", "tuning_defaults", "tuning_select"])]
    tuning_record: Option<PathBuf>,
    /// Require this run to form exactly the compiler artifacts in FILE.
    #[arg(long, value_name = "FILE", conflicts_with_all = ["tuning_defaults", "tuning_select"])]
    tuning_replay: Option<PathBuf>,
    /// Use the compiler's normal choices without an external reference.
    #[arg(long, conflicts_with = "tuning_select")]
    tuning_defaults: bool,
    /// Require the selected artifacts from TRACE to be present in this run.
    #[arg(long, value_name = "TRACE")]
    tuning_select: Option<PathBuf>,
    /// Which device formation record (1-based).
    #[arg(long, default_value_t = 1, requires = "tuning_select")]
    tuning_select_load: usize,
    /// Limit the required artifacts to entries matching this substring.
    #[arg(long, requires = "tuning_select")]
    tuning_select_unit: Option<String>,
}

impl PinArgs {
    pub fn check(&self, trace: &Trace, summary: &std::path::Path) -> Result<(), String> {
        if let Some(path) = &self.tuning_record {
            let observations = Selections::observed(trace)?;
            let text = serde_json::to_vec_pretty(&observations).map_err(|e| e.to_string())?;
            std::fs::write(path, text).map_err(|e| format!("writing {}: {e}", path.display()))?;
        } else if let Some(path) = &self.tuning_replay {
            let data =
                std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
            let expected: Selections =
                serde_json::from_slice(&data).map_err(|e| format!("{}: {e}", path.display()))?;
            expected.verify(&Selections::observed(trace)?, true)?;
        } else if let Some(path) = &self.tuning_select {
            let expected = Selections::select(
                path,
                self.tuning_select_load,
                self.tuning_select_unit.as_deref(),
            )?;
            expected.verify(&Selections::observed(trace)?, false)?;
            let text = serde_json::to_vec_pretty(&expected).map_err(|e| e.to_string())?;
            std::fs::write(summary, text)
                .map_err(|e| format!("writing {}: {e}", summary.display()))?;
        }
        Ok(())
    }
}
