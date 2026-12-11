//! Compatibility stub for the development `tuning-survey` feature.

use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct TuningSurvey {
    pub directory: PathBuf,
    pub samples: usize,
    pub entries: Vec<String>,
    pub domains: BTreeMap<String, BTreeMap<String, Vec<u64>>>,
}

pub fn install(_survey: TuningSurvey) {}

pub fn replay_report(_directory: &std::path::Path) -> Result<String, String> {
    Err("empirical auto-tuner has been removed; tuning surveys are no longer supported".to_owned())
}
