//! Only successful offline toolchain checks are reusable.

use crate::ledger::{Established, Ledger};
use seismic::DeviceSpec;
use seismic::formation::Validator;
use seismic::inspection::Launch;
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct Ledgered<'a> {
    ledger: &'a Ledger,
    validator: Validator,
    formed: AtomicUsize,
    recalled: AtomicUsize,
}

impl<'a> Ledgered<'a> {
    pub fn open(ledger: &'a Ledger, device: &DeviceSpec) -> anyhow::Result<Self> {
        Ok(Self {
            ledger,
            validator: Validator::open(device).map_err(anyhow::Error::msg)?,
            formed: AtomicUsize::new(0),
            recalled: AtomicUsize::new(0),
        })
    }

    pub fn form(&self, launch: Launch<'_>) -> Result<(), String> {
        let validation = self.validator.prepare(launch)?;
        if self.ledger.verdict(validation.key()) == Some(Established::Formed) {
            self.recalled.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        match validation.validate() {
            Ok(key) => {
                self.ledger.record(key, Established::Formed);
                self.formed.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(error) => {
                self.ledger.record(validation.key(), Established::Rejected);
                Err(format!("{}: {error}", validation.key().as_str()))
            }
        }
    }

    pub fn activity(&self) -> String {
        format!(
            "{} formed, {} known from the ledger",
            self.formed.load(Ordering::Relaxed),
            self.recalled.load(Ordering::Relaxed),
        )
    }
}
