//! A load's typed specializations and production step, before opening the target device.

use std::collections::HashSet;
use std::hash::{Hash, Hasher};

use magnitude_family_contracts::ModelDefinition;
use seismic::inspection::Launch;
use seismic::kernel::{
    KernelEntry, PreparedCompiledKernel, RegionEntrySourceSpec, RowRegime, StagedBindings,
    compile_for_device_with_regime,
};
use seismic::{DeviceSpec, PrecisionContract};

use crate::offline_verify::{OfflineBackendTarget, OfflineHost};
use crate::{AssessmentGraphResourceBounds, BackendPlan, GraphError, StateResourcePlan};

/// The inputs to one entry preparation. The device is a property of the entire
/// inventory. Each typed call supplies its own precision, bindings and regime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelSpecialization {
    source: &'static str,
    entry: String,
    bindings: StagedBindings,
    precision: PrecisionContract,
    regime: RowRegime,
}

impl Hash for KernelSpecialization {
    fn hash<H: Hasher>(&self, hash: &mut H) {
        // Entry names are unique in the generated catalog. Avoid hashing an
        // entire module on every call while still comparing sources on Eq.
        self.entry.hash(hash);
        self.bindings.hash(hash);
        self.precision.hash(hash);
        self.regime.hash(hash);
    }
}

impl KernelSpecialization {
    pub(crate) fn of<E: KernelEntry>(spec: &E::Spec, regime: RowRegime) -> Self {
        Self {
            source: E::SOURCE_MODULE,
            entry: E::ENTRY_NAME.to_owned(),
            bindings: E::encode_spec(spec),
            precision: E::spec_precision(spec).clone(),
            regime,
        }
    }

    /// Scope a completed numerical probe to the bound dimensions and image
    /// that actually ran. A preparation key alone may cover many shapes.
    pub(crate) fn observation<E: KernelEntry>(
        device: &seismic::Device,
        formed: &seismic::kernel::FormedCompiledKernel,
        encoded: &seismic::kernel::DispatchEncoder<'_>,
        regime: RowRegime,
    ) -> Result<(Self, [u8; 32]), seismic::kernel::DispatchError> {
        let selected = formed.prepared();
        // Qualification openings also execute symbolic images. Record the
        // actual invocation extents even when the image itself is generic.
        let bindings = if device.is_qualification() {
            device.resolve_entry_bindings(
                E::SOURCE_MODULE,
                selected.entry_name(),
                selected.bindings(),
                selected.precision(),
                encoded,
            )?
        } else {
            selected.bindings().clone()
        };
        let specialization = Self {
            source: E::SOURCE_MODULE,
            entry: selected.entry_name().to_owned(),
            bindings,
            precision: selected.precision().clone(),
            regime,
        };
        Ok((specialization, seismic::step::decoder::kernel_code_digest(formed)))
    }

    pub(crate) fn from_region(region: RegionEntrySourceSpec, regime: RowRegime) -> Self {
        Self {
            source: region.source,
            entry: region.entry_name,
            bindings: region.bindings,
            precision: region.precision,
            regime,
        }
    }

    pub fn entry(&self) -> &str {
        &self.entry
    }

    pub fn bindings(&self) -> &StagedBindings {
        &self.bindings
    }

    pub fn regime(&self) -> RowRegime {
        self.regime
    }

    #[cfg(test)]
    pub(crate) fn audit_key(&self, backend: seismic::BackendName) -> String {
        use sha2::{Digest, Sha256};
        let mut digest = Sha256::new();
        digest.update(b"magnitude.family-audit.v1");
        digest.update(Sha256::digest(self.source.as_bytes()));
        digest.update(Sha256::digest(self.entry.as_bytes()));
        digest.update(self.bindings.stable_digest());
        digest.update(self.precision.stable_digest());
        digest.update(format!("{:?}", self.regime).as_bytes());
        use std::fmt::Write;
        let mut key = format!("{backend:?}-");
        for byte in digest.finalize().as_slice() {
            write!(key, "{byte:02x}").unwrap();
        }
        key
    }

    #[cfg(test)]
    pub(crate) fn audit_formation(
        &self,
        audit: &mut seismic::fixtures::FormationAudit,
        device: &DeviceSpec,
    ) -> Result<usize, String> {
        audit.inspect(self.source, &self.entry, &self.bindings, &self.precision, device, self.regime)
            .map_err(|e| e.to_string())
    }

    fn compile(&self, device: &DeviceSpec) -> Result<PreparedCompiledKernel, String> {
        compile_for_device_with_regime(
            self.source,
            &self.entry,
            &self.bindings,
            self.precision.clone(),
            device,
            self.regime,
        )
        .map_err(|error| {
            format!(
                "{} {:?} {:?}: {error}",
                self.entry, self.regime, self.bindings
            )
        })
    }

    /// Count dispatched steps, including repeated uses of a compiled image.
    pub(crate) fn launch_count(&self, device: &DeviceSpec) -> Result<u64, String> {
        let prepared = self.compile(device)?;
        let count = prepared.launches().len();
        if count == 0 {
            return Err(format!("{} has no kernel launches", self.entry));
        }
        Ok(count as u64)
    }

    /// Emit with the same monomorphization, row regime and precision as preparation.
    pub fn inspect(
        &self,
        device: &DeviceSpec,
        mut inspect: impl FnMut(Launch<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        let prepared = self.compile(device)?;
        let launches = prepared.launches();
        if launches.len() == 0 {
            return Err(format!("{} emitted no kernels", self.entry));
        }
        let mut failures = Vec::new();
        for kernel in launches {
            let index = kernel.ordinal();
            if let Err(error) = inspect(kernel) {
                failures.push(format!("launch {index}: {error}"));
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "{} {:?} {:?}: {}",
                self.entry,
                self.regime,
                self.bindings,
                failures.join("\n")
            ))
        }
    }
}

/// Share the header projection only when every input consumed by the
/// decoder and RegionWeights::Planned is unchanged. Placement can move a
/// table or introduce a scale without changing the logical model.
#[derive(Debug, PartialEq)]
pub struct TargetKernelCache {
    decoder: magnitude_family_contracts::Decoder,
    plan: crate::TargetProgramPlan,
    operands: Vec<(
        magnitude_family_contracts::WeightRole,
        seismic::Element,
        bool,
        bool,
    )>,
    precision: PrecisionContract,
    pub(crate) kernels: std::sync::Arc<HashSet<KernelSpecialization>>,
}

impl TargetKernelCache {
    pub(crate) fn for_plan(
        decoder: &magnitude_family_contracts::Decoder,
        load: &crate::ModelLoadPlan,
        plan: &crate::TargetProgramPlan,
        precision: PrecisionContract,
        prior: Option<&std::sync::Arc<Self>>,
    ) -> Result<std::sync::Arc<Self>, GraphError> {
        let operands = load
            .target()
            .iter()
            .map(|w| {
                (
                    w.role,
                    w.resident,
                    w.scale.is_some(),
                    w.streamed()
                        .is_some_and(|r| matches!(r.fill, crate::planning::TableFill::Stored)),
                )
            })
            .collect::<Vec<_>>();
        if let Some(hit) = prior.filter(|p| {
            p.precision == precision
                && &p.plan == plan
                && p.operands == operands
                && &p.decoder == decoder
        }) {
            return Ok(std::sync::Arc::clone(hit));
        }
        let kernels = crate::native::target_specializations(decoder, load, plan, precision.clone())
            .map_err(GraphError::Invalid)?;
        Ok(std::sync::Arc::new(Self {
            decoder: decoder.clone(),
            operands,
            plan: plan.clone(),
            precision,
            kernels: std::sync::Arc::new(kernels),
        }))
    }
}

/// One admitted plan, retaining exactly the state geometry used by the sizing pass.
pub struct PlannedKernels {
    definition: ModelDefinition,
    plan: BackendPlan,
    specializations: HashSet<KernelSpecialization>,
}

impl PlannedKernels {
    pub fn specializations(&self) -> &HashSet<KernelSpecialization> {
        &self.specializations
    }

    /// Verify the actual composed step as well as its individual typed entries.
    pub fn inspect_step(
        &self,
        host: &OfflineHost,
        name: &str,
        target: &OfflineBackendTarget,
        mut inspect: impl FnMut(&str, Launch<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        if target.backend != self.plan.backend() {
            return Err("offline target differs from the planned backend".into());
        }
        let policy = self.plan.policy();
        let state = crate::offline_verify::offline_state_plan(
            &self.definition,
            self.plan.load(),
            policy.method(),
            policy.codec(),
            policy.limits(),
            &target.device_spec,
        )?;
        crate::offline_verify::verify_plan(
            host,
            name,
            &self.definition,
            &self.plan,
            &state,
            target,
            &mut inspect,
        )
    }
}

pub fn kernel_inventory(
    definition: &ModelDefinition,
    plan: BackendPlan,
) -> Result<PlannedKernels, GraphError> {
    let policy = plan.policy();
    let default_spec = crate::offline_verify::default_device_spec_for_backend(plan.backend());
    let state = crate::offline_verify::offline_state_plan(
        definition,
        plan.load(),
        policy.method(),
        policy.codec(),
        policy.limits(),
        &default_spec,
    )?;
    let (graph, _) = AssessmentGraphResourceBounds::derive_with_cache(
        definition,
        plan.load(),
        plan.programs(),
        &state,
        policy.method(),
        policy.limits(),
        plan.backend(),
        None,
    )?;
    let specializations = graph.specializations(plan.programs());
    Ok(PlannedKernels {
        definition: definition.clone(),
        plan,
        specializations,
    })
}
