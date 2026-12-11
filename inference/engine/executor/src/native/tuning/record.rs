//! Compatibility receipt type for the public `TunedEntry` API.

use seismic::TuningResult;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub struct Receipt;

impl Receipt {
    pub fn read(&self) -> Result<Arc<TuningResult>, String> {
        Err("empirical auto-tuner has been removed; no tuning receipt exists".to_owned())
    }
}
