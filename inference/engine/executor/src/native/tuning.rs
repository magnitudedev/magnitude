//! Model preparation policy and inputs. The compiler owns kernel search.
//! The executor supplies the numerical profile, shapes, weights and budget
//! and reports only work the opened device performed.

use super::precision::ResolvedNumericalProfile;
use crate::{ArtifactComponent, ArtifactComponentKind, Stored, WeightPlan};
use magnitude_artifacts::{gguf::GgufArtifact, Package};
use magnitude_family_contracts::ModelDefinition;
use seismic::Device;
use std::time::Duration;

pub const STANDARD_TUNING_BUDGET: Duration = Duration::from_secs(60);
pub const MEASUREMENT_ERROR_RATE: f64 = 0.05;
pub const MIN_SAMPLE_SECONDS: f64 = 0.0002;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum UnpreparedUnits {
    /// Return before opening a device if the preparation marker is missing.
    Report,
    /// Form missing programs during this load and qualify them normally.
    ServeDefaults,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TuningSettings {
    pub budget: Duration,
    pub fresh: bool,
}

impl TuningSettings {
    pub const STANDARD: Self = Self {
        budget: STANDARD_TUNING_BUDGET,
        fresh: false,
    };
}

/// Original artifact bytes for checks against the stored representation.
/// Read before upload conversions, which can change the element width.
pub trait TuningWeightSource {
    fn source_bytes(&self, weight: &WeightPlan, leading: bool) -> Result<Vec<u8>, String>;
}

impl TuningWeightSource for Package {
    fn source_bytes(&self, weight: &WeightPlan, leading: bool) -> Result<Vec<u8>, String> {
        let artifact = package_artifact(self, weight.component)?;
        let stored =
            Stored::of_plan(artifact, weight, leading).map_err(|error| error.to_string())?;
        crate::programs::native_import::stored_source_bytes(&stored)
            .map_err(|error| error.to_string())
    }
}

fn package_artifact(
    package: &Package,
    component: ArtifactComponent,
) -> Result<&GgufArtifact, String> {
    let artifact = match component.kind {
        ArtifactComponentKind::Target => package.target(),
        ArtifactComponentKind::Projector => package
            .projector()
            .ok_or("the package has no projector artifact")?,
        ArtifactComponentKind::Draft => {
            package.draft().ok_or("the package has no draft artifact")?
        }
    };
    if artifact.identity() != component.identity {
        return Err("the package artifact differs from the planned component".into());
    }
    Ok(artifact)
}

pub struct ZeroTuningWeights;

impl TuningWeightSource for ZeroTuningWeights {
    fn source_bytes(&self, weight: &WeightPlan, _leading: bool) -> Result<Vec<u8>, String> {
        let count = crate::planning::elements(&weight.shape)
            .ok_or_else(|| "weight element count overflows".to_owned())?;
        let bytes = weight
            .source
            .canonical_byte_len(&[count])
            .map_err(|error| error.to_string())?;
        Ok(vec![
            0;
            usize::try_from(bytes)
                .map_err(|_| "weight bytes exceed usize")?
        ])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormationReport {
    Formed { programs: usize, elapsed: Duration },
    Deferred,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TuningEvent {
    Compiling { completed: usize, total: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoomNow {
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub host_shared: bool,
}

pub trait TuningRoom {
    fn now(&self, device: &Device) -> RoomNow;
}

pub trait TuningObserver {
    fn event(&self, event: &TuningEvent);
}

pub struct UnreportedTuning;

impl TuningObserver for UnreportedTuning {
    fn event(&self, _event: &TuningEvent) {}
}

#[derive(Clone, Copy)]
pub struct TuningContext<'a> {
    pub definition: &'a ModelDefinition,
    pub weights: &'a dyn TuningWeightSource,
    pub observer: &'a dyn TuningObserver,
    pub cache: Option<&'a crate::kernel_cache::KernelCache>,
    pub numerical_profile: &'a ResolvedNumericalProfile,
}
