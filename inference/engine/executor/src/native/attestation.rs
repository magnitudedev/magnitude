//! Prepare a single typed catalog for each admitted device. Mesh ranks take
//! the same catalog as an ordinary decoder. Auxiliary programs keep their
//! handles across target import and component reload.

use super::{
    AttestedImport, CatalogError, CatalogFailure, FormationReport, ImportKernels,
    QualificationCase, QualificationReport, TargetCatalog, TuningContext, TuningEvent, TuningRoom,
    preparation::warm_target, qualification::qualify_target,
};
use crate::{
    ExecutionPath, ExecutionPlanDraft, ImportProgramSlot,
    ProgramPlan, TargetProgramPlan,
    experts::{BankSite, assess_sites},
    programs::{
        decoder::DecoderProgram,
        native_state::StateKernels,
    },
};
use seismic::{BackendName, Device, Element, Tensor};
use std::{cell::RefCell, fmt, sync::Arc, time::Instant};

struct PreparedDecoder {
    catalog: TargetCatalog,
    plan: TargetProgramPlan,
    state: Option<crate::StateResourcePlan>,
}

pub struct AttestedPrograms {
    backend: BackendName,
    owner: Tensor,
    report: QualificationReport,
    imports: RefCell<Vec<(ImportProgramSlot, AttestedImport)>>,
    drafter_graphs: Option<crate::PreparedDrafterGraphs>,
    vision_graphs: Option<Arc<crate::PreparedVisionGraphs>>,
    // Rank-zero vision can bind after the decoder has taken its catalog.
    precision: seismic::PrecisionContract,
    state: StatePreparation,
    decoder: RefCell<Option<PreparedDecoder>>,
    bank_sites: Vec<Option<BankSite>>,
}

enum StatePreparation {
    Qualified(StateKernels),
    Ready(Arc<crate::PreparedStateCopies>),
}

fn preparation(entry: &'static str, error: impl fmt::Display) -> CatalogFailure {
    CatalogFailure::Preparation {
        entry,
        bindings: "compiled program".to_owned(),
        outcome: error.to_string(),
    }
}

fn missing(entry: &'static str, binding: impl fmt::Debug) -> CatalogFailure {
    CatalogFailure::Qualification {
        entry,
        bindings: format!("{binding:?}"),
        outcome: "ordered program slot was not prepared".into(),
    }
}

/// The source values of a planned role stored as F32 or BF16, as F32 (a
/// BF16 value widens exactly), read through the tuning weight source.
fn source_f32s(
    load: &crate::ModelLoadPlan,
    tuning: TuningContext<'_>,
    role: magnitude_family_contracts::WeightRole,
) -> Result<Vec<f32>, String> {
    let plan = load
        .weights()
        .find(|weight| weight.role == role)
        .ok_or_else(|| format!("{role:?} is not planned"))?;
    let bytes = tuning.weights.source_bytes(plan, false)?;
    let (width, value): (usize, fn(&[u8]) -> f32) = if plan.source == seismic::Element::f32() {
        (4, |chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
    } else if plan.source == seismic::Element::bf16() {
        (2, |chunk| f32::from_bits(u32::from(u16::from_le_bytes([chunk[0], chunk[1]])) << 16))
    } else {
        return Err(format!("{role:?} is stored as {}, not f32 or bf16", plan.source.name()));
    };
    if bytes.len() % width != 0 {
        return Err(format!("{role:?} holds {} bytes", bytes.len()));
    }
    Ok(bytes.chunks_exact(width).map(value).collect())
}

/// Reject an artifact whose stored rotary divisors (`rope_freqs`) do not
/// reproduce the rotary tables the family derived from its headers.
fn check_rotary_divisors(
    load: &crate::ModelLoadPlan,
    tuning: TuningContext<'_>,
) -> Result<(), CatalogFailure> {
    for (index, sublayer) in tuning.definition.decoder.sublayers() {
        let magnitude_family_contracts::Operator::Attention(attention) = &sublayer.op else {
            continue;
        };
        let magnitude_family_contracts::Rotary::Table {
            pairs,
            divisors: Some(divisors),
            ..
        } = &attention.rotary
        else {
            continue;
        };
        let role = magnitude_family_contracts::WeightRole {
            scope: magnitude_family_contracts::WeightScope::TargetSublayer(index),
            kind: magnitude_family_contracts::WeightKind::RotaryDivisors,
        };
        source_f32s(load, tuning, role)
            .and_then(|stored| {
                crate::operators::attention::check_rotary_divisors(pairs, &divisors.bases, &stored)
            })
            .map_err(|outcome| CatalogFailure::Preparation {
                entry: "attention_decode",
                bindings: format!("rotary divisors of {index:?}"),
                outcome,
            })?;
    }
    Ok(())
}

impl AttestedPrograms {
    pub const DEVICE_BYTES: u64 = std::mem::size_of::<u32>() as u64;

    /// The prepared programs' device identity owner, retained with every
    /// prepared group: the one word [`Self::DEVICE_BYTES`] charges.
    pub(super) fn owner(charges: &seismic::Charges) -> Result<Tensor, CatalogFailure> {
        Tensor::zeros(charges, Element::u32(), &[1]).map_err(|error| CatalogFailure::Preparation {
            entry: "catalog_owner",
            bindings: "A=u32".into(),
            outcome: error.to_string(),
        })
    }

    pub fn warm_draft(
        plan: ExecutionPlanDraft,
        programs_charges: &seismic::Charges,
        qualification_charges: &seismic::Charges,
        tuning: TuningContext<'_>,
        room: Option<&dyn TuningRoom>,
        cutoff: Option<Instant>,
    ) -> Result<FormationReport, CatalogError> {
        let started = Instant::now();
        let device = programs_charges.device();
        let expired = || cutoff.is_some_and(|deadline| Instant::now() >= deadline);
        if expired() {
            return Ok(FormationReport::Deferred);
        }
        if let Some(room) = room {
            let now = room.now(&device);
            let demand = Self::qualification_demand_for_programs(
                plan.load(),
                plan.programs(),
                device.info(),
            )
            .map_err(|e| CatalogError::native(device.backend(), preparation("qualification", e)))?;
            if demand.device.saturating_add(Self::DEVICE_BYTES) > now.device_bytes
                || demand.host > now.host_bytes
            {
                return Ok(FormationReport::Deferred);
            }
        }
        let (_, formed) = Self::prepare_draft_with_qualification(
            plan,
            programs_charges,
            qualification_charges,
            tuning,
        )?;
        if expired() {
            return Ok(FormationReport::Deferred);
        }
        let decoder = formed
            .decoder
            .into_inner()
            .expect("fresh catalog was not consumed");
        Ok(FormationReport::Formed {
            programs: decoder.catalog.regions.len(),
            elapsed: started.elapsed(),
        })
    }

    pub fn prepare_draft(
        plan: ExecutionPlanDraft,
        charges: &seismic::Charges,
        tuning: TuningContext<'_>,
    ) -> Result<(ExecutionPlanDraft, Self), CatalogError> {
        Self::prepare_draft_with_qualification(plan, charges, charges, tuning)
    }

    pub fn prepare_draft_with_qualification(
        plan: ExecutionPlanDraft,
        programs_charges: &seismic::Charges,
        qualification_charges: &seismic::Charges,
        tuning: TuningContext<'_>,
    ) -> Result<(ExecutionPlanDraft, Self), CatalogError> {
        let device = programs_charges.device();
        let backend = device.backend();
        let prepare = || -> Result<_, CatalogFailure> {
            let owner = Self::owner(programs_charges)?;
            if plan.device().selector() != device.info().selector()
                || !owner.belongs_to(&qualification_charges.device())
            {
                return Err(preparation("programs", "planned and opened devices differ"));
            }
            check_rotary_divisors(plan.load(), tuning)?;
            // Site decisions change the target ports. Bind them before deriving
            // any specialization and return this same draft for admission.
            let (sites, bank_sites) = assess_sites(&plan, tuning.numerical_profile, tuning.cache)
                .map_err(|e| preparation("expert sites", e))?;
            let plan = plan.finalize_sites(sites).map_err(|e| preparation("expert sites", e))?;
            let programs = plan.programs();
            let precision = tuning.numerical_profile.contract();
            let imports = ImportKernels::prepare(&device, programs)?;
            let state = StateKernels::prepare(&device, programs.state().copies().iter().copied())
                .map_err(|e| preparation("state", e))?;
            let mut catalog = TargetCatalog::with_precision(device.clone(), precision)
                .map_err(|e| preparation("decoder", e))?;
            let specs = warm_target(programs_charges, &tuning.definition.decoder, &plan, &mut catalog)
                .map_err(|e| preparation("decoder", e))?;
            let count = catalog.regions.len();
            if count != 0 {
                tuning.observer.event(&TuningEvent::Compiling {
                    completed: count,
                    total: count,
                });
            }
            let mut report = qualify_target(qualification_charges, programs, &catalog, &specs)?;
            for (slot, import) in &imports {
                report.storage_probes.push(import.qualify(qualification_charges, *slot)?);
            }
            if !imports.is_empty() {
                report.cases.push(QualificationCase::Import);
            }
            if !programs.state().copies().is_empty() {
                report.storage_probes.extend(state.qualify(qualification_charges).map_err(|e| {
                    CatalogFailure::Qualification {
                        entry: "copy_rows",
                        bindings: "state planes".into(),
                        outcome: e.to_string(),
                    }
                })?);
                report.cases.push(QualificationCase::State);
            }
            if let Some(vision) = tuning
                .definition
                .vision
                .as_deref()
                .filter(|_| programs.vision().is_some())
            {
                report.vision_probes = crate::programs::native_vision::qualify_vision(
                    qualification_charges,
                    plan.load(),
                    vision,
                    catalog.precision(),
                )
                .map_err(|outcome| CatalogFailure::Qualification {
                    entry: "vision",
                    bindings: "projection".into(),
                    outcome,
                })?;
                report.cases.push(QualificationCase::Vision);
            }
            let prepared = Self {
                backend,
                owner,
                report,
                imports: RefCell::new(imports),
                state: StatePreparation::Qualified(state),
                precision: catalog.precision().clone(),
                decoder: RefCell::new(Some(PreparedDecoder {
                    catalog,
                    plan: programs.target().clone(),
                    state: None,
                })),
                drafter_graphs: None,
                vision_graphs: None,
                bank_sites,
            };
            Ok((plan, prepared))
        };
        prepare().map_err(|failure| CatalogError::native(backend, failure))
    }

    pub(crate) fn expert_bank_sites(
        &self,
        plan: &crate::ExpertBankPlan,
    ) -> Result<Vec<Option<BankSite>>, String> {
        if self.bank_sites.len() != plan.layers().len() {
            return Err("site admission and bank layers disagree".into());
        }
        Ok(self
            .bank_sites
            .iter()
            .enumerate()
            .map(|(layer, site)| if plan.sited(layer) { *site } else { None })
            .collect())
    }

    pub fn state_copies(&self) -> Option<&Arc<crate::PreparedStateCopies>> {
        match &self.state {
            StatePreparation::Qualified(_) => None,
            StatePreparation::Ready(copies) => Some(copies),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_auxiliary_graphs(
        &mut self,
        device: &Device,
        load: &crate::ModelLoadPlan,
        definition: &magnitude_family_contracts::ModelDefinition,
        programs: &ProgramPlan,
        state: &crate::StateResourcePlan,
        limits: crate::ResourceLimits,
        method: crate::PlannedMethod,
    ) -> Result<(), String> {
        let vision_plan = programs.vision();
        let (target_state, head_state) = (state.target_state(), state.head_state());
        let row_classes = magnitude_batching::row_classes(limits.max_launch_rows)
            .into_iter()
            .map(|rows| rows as u64)
            .collect::<Vec<_>>();
        if row_classes.is_empty() {
            return Err(format!(
                "launch row bound {} has no row class",
                limits.max_launch_rows
            ));
        }
        if vision_plan.is_some() != definition.vision.is_some() {
            return Err("attested vision, program plan and model definition disagree".into());
        }
        self.prepare_drafter_graphs(device, load, definition, programs, state, limits, method)?;
        if vision_plan.is_some() {
            self.prepare_vision_graphs(device, load, definition, limits.max_image_cells)?;
        }
        let state_classes = crate::programs::native_state::state_copy_classes(
            target_state,
            head_state,
            &row_classes,
        )?;
        let StatePreparation::Qualified(kernels) = &mut self.state else {
            return Err("state copies already bound".into());
        };
        let copies = kernels
            .bind(&state_classes)
            .map_err(|error| error.to_string())?;
        // The very same state geometry defines the decoder and its copy operations.
        self.decoder.get_mut().as_mut().expect("prepared target before sealing").state = Some(state.clone());
        self.state = StatePreparation::Ready(Arc::new(copies));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_drafter_graphs(
        &mut self,
        device: &Device,
        load: &crate::ModelLoadPlan,
        definition: &magnitude_family_contracts::ModelDefinition,
        programs: &ProgramPlan,
        state: &crate::StateResourcePlan,
        limits: crate::ResourceLimits,
        method: crate::PlannedMethod,
    ) -> Result<(), String> {
        if !self.belongs_to(device) {
            return Err("drafter and catalog devices differ".into());
        }
        let decoder = self
            .decoder
            .get_mut()
            .as_mut()
            .ok_or("catalog already bound")?;
        self.drafter_graphs = crate::PreparedDrafterGraphs::prepare(
            &mut decoder.catalog,
            load,
            definition,
            programs,
            state,
            limits,
            method,
        )?;
        Ok(())
    }

    /// Backing for the classes prepared on this rank. Vision executes
    /// uncaptured. The decoder forms lazily, and a collective makes its
    /// step uncapturable. Optional kernel-only recordings own a GraphHold
    /// when built and can fall back to direct submission before issue.
    pub fn sharded_recorded_graph_demand(&self, device: &Device) -> Result<crate::memory::ClaimDemand, String> {
        if !self.belongs_to(device) {
            return Err("rank graph census belongs to a different device".into());
        }
        let recordings = match self.drafter_graphs() {
            None => return Ok(Default::default()),
            Some(crate::PreparedDrafterGraphs::Head(head)) => head.recordings()?,
            Some(crate::PreparedDrafterGraphs::Draft(draft)) => draft.recordings()?,
            Some(crate::PreparedDrafterGraphs::SharedHead(_)) => {
                return Err("a shared head requires unsharded target KV".into());
            }
        };
        let demand = crate::planning::graph_demand(device.graph_cost(), Default::default(), recordings)?;
        demand.checked_bytes().ok_or("rank graph backing overflows")?;
        Ok(demand)
    }

    pub fn drafter_graphs(&self) -> Option<&crate::PreparedDrafterGraphs> {
        self.drafter_graphs.as_ref()
    }

    pub fn vision_graphs(
        &self,
    ) -> Option<&Arc<crate::programs::native_vision::PreparedVisionGraphs>> {
        self.vision_graphs.as_ref()
    }

    /// Prepare the vision step plans for `definition.vision`
    /// across the cell-class ladder up to `max_image_cells`. Used by both
    /// single-device [`Self::prepare_auxiliary_graphs`] and sharded rank-0 vision loading.
    pub fn prepare_vision_graphs(
        &mut self,
        device: &Device,
        load: &crate::ModelLoadPlan,
        definition: &magnitude_family_contracts::ModelDefinition,
        max_image_cells: usize,
    ) -> Result<(), String> {
        if let Some(vision) = definition.vision.as_deref() {
            let patch_rows =
                crate::programs::native_vision::image_patch_classes(max_image_cells, vision)?;
            self.vision_graphs = Some(Arc::new(
                crate::programs::native_vision::PreparedVisionGraphs::prepare_classes(
                    device, load, vision, patch_rows, &self.precision,
                )
                .map_err(|error| error.to_string())?,
            ));
        }
        Ok(())
    }

    fn take_decoder(&self) -> Result<PreparedDecoder, String> {
        self.decoder.borrow_mut().take().ok_or_else(|| "target catalog already consumed".into())
    }

    pub(crate) fn take_target(&self) -> Result<(TargetCatalog, TargetProgramPlan), String> {
        let pending = self.take_decoder()?;
        Ok((pending.catalog, pending.plan))
    }

    pub(crate) fn bind_target(
        &self,
        charges: &seismic::Charges,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        model: &crate::ResidentTarget,
        geometry: magnitude_family_contracts::Decoder,
    ) -> Result<Box<crate::programs::decoder::DecoderProgram>, CatalogError> {
        let bind = || -> Result<_, CatalogFailure> {
            if !self.belongs_to(&charges.device()) || model.blocks != geometry.blocks.len() {
                return Err(missing("target", "resident device or topology"));
            }
            let PreparedDecoder { catalog, plan, state } =
                self.take_decoder().map_err(|e| preparation("target", e))?;
            let state = state.ok_or_else(|| missing("target", "state plan"))?;
            let program = DecoderProgram::new(
                charges,
                ledgers,
                catalog,
                model,
                geometry,
                plan,
                state,
                seismic::DeviceId(0),
            )
            .map_err(|e| preparation("target", e))?;
            Ok(Box::new(program))
        };
        bind().map_err(|failure| CatalogError::native(self.backend, failure))
    }

    pub(crate) fn bind_head(
        &self,
        charges: &seismic::Charges,
        resident: crate::ResidentHead,
        bank: Option<std::sync::Arc<crate::experts::ExpertBank>>,
        definition: &magnitude_family_contracts::ModelDefinition,
    ) -> Result<crate::programs::native_drafter::NativeDrafterProgram, CatalogError> {
        let graphs = self
            .drafter_graphs
            .as_ref()
            .ok_or_else(|| CatalogError::native(self.backend, missing("head", "drafter graphs")))?;
        graphs
            .bind(charges, definition, resident, bank)
            .map_err(|e| CatalogError::native(self.backend, preparation("head", e)))
    }

    pub(crate) fn bind_vision(
        &self,
        charges: &seismic::Charges,
        resident: crate::ResidentVision,
        definition: &magnitude_family_contracts::ModelDefinition,
    ) -> Result<crate::programs::native_vision::NativeVisionProgram, CatalogError> {
        (|| -> Result<crate::programs::native_vision::NativeVisionProgram, CatalogFailure> {
            let description = definition
                .vision
                .as_ref()
                .ok_or_else(|| missing("vision", "description"))?;
            if let Some((role, _)) = description
                .weights()
                .into_iter()
                .find(|(role, _)| resident.weights.get(*role).is_err())
            {
                return Err(missing("vision", format!("resident {role:?}")));
            }
            let graphs = self
                .vision_graphs
                .as_ref()
                .ok_or_else(|| missing("vision", "prepared native graphs"))?
                .clone()
                .bind_weights(charges, &resident)
                .map_err(|error| missing("vision", error))?;
            Ok(crate::programs::native_vision::NativeVisionProgram::new(
                graphs,
            ))
        })()
        .map_err(|failure| CatalogError::native(self.backend, failure))
    }
    pub(crate) fn bind_state(
        &self,
        device: &Device,
    ) -> crate::programs::native_state::NativeStateProgram {
        crate::programs::native_state::NativeStateProgram::new(
            self.state_copies()
                .expect("state graphs prepared before binding")
                .clone(),
            device,
        )
    }
    /// The import entry that converts `weight`'s uploaded rows into its
    /// resident storage.
    pub(crate) fn import_entry(
        &self,
        weight: &crate::WeightPlan,
    ) -> Result<AttestedImport, CatalogError> {
        let requested = ImportProgramSlot::of(weight);
        self.imports
            .borrow()
            .iter()
            .find(|(slot, _)| *slot == requested)
            .map(|(_, handle)| handle.clone())
            .ok_or_else(|| CatalogError::native(self.backend, missing("weight_import", requested)))
    }

    /// Release load-time tuning receipts and qualification metadata once graph
    /// sealing completes and nothing further reads them.
    pub fn release_preparation_metadata(&mut self) {
        self.report.clear();
    }

    /// Release import-only kernels (`import_dense`, `repack_weight`,
    /// `packing_bound`) no longer needed after target weight import completes.
    /// Retains the exact import slots required by any component declared in
    /// `reloadable` (e.g. an evictable drafter or vision encoder) so future
    /// unload/reload cycles cannot lose their prepared import programs.
    pub fn release_target_imports(
        &self,
        load: &crate::ModelLoadPlan,
        reloadable: ReloadableComponents,
    ) {
        let mut imports = self.imports.borrow_mut();
        if !reloadable.any() {
            *imports = Vec::new();
            return;
        }
        let head_weights = if reloadable.drafter {
            load.head().unwrap_or(&[])
        } else {
            &[]
        };
        let vision_weights = if reloadable.vision {
            load.vision().unwrap_or(&[])
        } else {
            &[]
        };
        let needed: std::collections::HashSet<ImportProgramSlot> = head_weights
            .iter()
            .chain(vision_weights.iter())
            .filter_map(ImportProgramSlot::required_for)
            .collect();
        imports.retain(|(slot, _)| needed.contains(slot));
        if imports.is_empty() {
            *imports = Vec::new();
        } else {
            imports.shrink_to_fit();
        }
    }

    /// Bind one already planned semantic weight to its exact import entry.
    /// This happens during loader construction, never during a numerical call.
    pub(crate) fn bind_import(
        &self,
        weight: &crate::WeightPlan,
    ) -> Result<crate::programs::native_import::NativeImportProgram, CatalogError> {
        Ok(crate::programs::native_import::NativeImportProgram::new(
            weight.storage_identity(),
            self.import_entry(weight)?,
        ))
    }
    /// The device storage the prepared programs hold, as charged: their
    /// owner's ([`Self::DEVICE_BYTES`]).
    pub(crate) fn device_storage_bytes(&self) -> u64 {
        self.owner.storage_bytes()
    }
    pub fn qualification(&self) -> &QualificationReport {
        &self.report
    }
    pub fn belongs_to(&self, device: &Device) -> bool {
        self.owner.belongs_to(device)
    }
    pub const fn path(&self) -> ExecutionPath {
        ExecutionPath::Native
    }
    /// The backend of the device these programs were prepared for.
    pub const fn backend(&self) -> BackendName {
        self.backend
    }
    /// The startup claim covers one qualification at a time. Target witnesses
    /// use fixed packet-width rows, import tests exercise at most two packets
    /// per row, and state copies use two slabs. They share one bounded fixture
    /// allowance for allocations, temporary buffers and slab granularity.
    ///
    /// Vision uses actual projector shapes, so price one cell with the same
    /// tensor bindings as the numerical check. No witness imports the model
    /// weights or allocates a host expert bank.
    pub fn qualification_demand_for_programs(
        load: &crate::ModelLoadPlan,
        programs: &ProgramPlan,
        executor: &seismic::Executor,
    ) -> Result<crate::memory::ClaimDemand, String> {
        let vision = match programs.vision() {
            Some(ops) => crate::programs::native_vision::qualification_bytes(load, ops, executor)?,
            None => 0,
        };
        Ok(crate::memory::ClaimDemand {
            device: super::qualification::fixture_bytes(programs, executor.limits().allocations())?.max(vision),
            ..Default::default()
        })
    }
}

/// Optional model components whose weights may be evicted and reloaded over
/// the lifetime of a load (`CacheKind::Drafter` / `CacheKind::Vision`).
///
/// Passing this typed value to [`AttestedPrograms::release_target_imports`]
/// retains import program slots for any declared reloadable component via
/// [`ImportProgramSlot::required_for`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReloadableComponents {
    /// Draft head or standalone drafter component (`CacheKind::Drafter`).
    pub drafter: bool,
    /// Vision projector component (`CacheKind::Vision`).
    pub vision: bool,
}

impl ReloadableComponents {
    /// No reloadable components: all import program slots may be released.
    pub const NONE: Self = Self {
        drafter: false,
        vision: false,
    };

    /// Whether any reloadable component requires retaining its import slots.
    pub const fn any(self) -> bool {
        self.drafter || self.vision
    }
}
