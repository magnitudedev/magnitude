//! The drafter a load runs in the head lane: an embedded draft head (MTP),
//! a draft head reading target history (MTP from a separate file) or a
//! separate draft (DFlash, DSpark). Each runs one head transaction per
//! submission and publishes step-major selections.

use super::graph::draft::DraftCensus;
use super::native_draft::{NativeDraftProgram, PreparedDraftGraphs};
use super::native_head::{NativeHeadProgram, PreparedHeadGraphs};
use super::native_shared_head::{NativeSharedHeadProgram, PreparedSharedHeadGraphs};
use super::{DeviceSubmission, HeadOutput, HeadProgram};
use super::{native_draft, native_head, native_shared_head};
use crate::native::TargetCatalog;
use crate::{
    DrafterProgramPlan, ModelLoadPlan, PlannedMethod, ProgramPlan, ProgramStorage, ResourceLimits,
    StateResourcePlan,
};
use crate::{HeadLaunchCore, SubmitError, ValidatedHeadLaunch, WorkspaceLease};
use magnitude_family_contracts::ModelDefinition;
use std::sync::Arc;

pub enum PreparedDrafterGraphs {
    Head(Arc<PreparedHeadGraphs>),
    SharedHead(Arc<PreparedSharedHeadGraphs>),
    Draft(Arc<PreparedDraftGraphs>),
}

/// Plan the exact same classes for admission and live formation. The two
/// consumers differ only in whether their catalog opens device kernels.
enum Classes<'a> {
    Head(
        &'a crate::HeadProgramPlan,
        crate::operators::CausalHeadBlock<'a>,
        Vec<native_head::HeadGraphClass>,
    ),
    Shared(
        native_shared_head::SharedHeadGeometry<'a>,
        Vec<native_shared_head::SharedHeadGraphClass>,
    ),
    Draft(
        &'a crate::DraftProgramPlan,
        native_draft::DraftGeometry<'a>,
        Vec<native_draft::DraftGraphClass>,
    ),
}

fn classes<'a>(
    load: &ModelLoadPlan,
    definition: &'a ModelDefinition,
    programs: &'a ProgramPlan,
    state: &'a StateResourcePlan,
    limits: ResourceLimits,
    method: PlannedMethod,
) -> Result<Option<Classes<'a>>, String> {
    let proposals = method.draft_rows();
    Ok(Some(match programs.drafter() {
        None => return Ok(None),
        Some(DrafterProgramPlan::SharedHead(plan)) => Classes::Shared(
            native_shared_head::SharedHeadGeometry::new(definition, state, plan)?,
            native_shared_head::shared_head_graph_classes(limits, proposals)?,
        ),
        Some(DrafterProgramPlan::Head(plan)) => {
            let Some(state) = state.head_state() else {
                return Ok(None);
            };
            let head = definition.head.as_ref().ok_or("missing head definition")?;
            let block = head.blocks.first().ok_or("missing draft head block")?;
            Classes::Head(
                plan,
                crate::operators::CausalHeadBlock::of(head, block).map_err(|e| e.to_string())?,
                native_head::head_graph_classes(
                    limits,
                    state.head_geometry()?,
                    proposals,
                    load.chains_front(),
                    plan.has_bank(),
                )?,
            )
        }
        Some(DrafterProgramPlan::Draft(plan)) => {
            let Some(state) = state.head_state() else {
                return Ok(None);
            };
            let geometry = native_draft::DraftGeometry::new(definition, state)?;
            let classes = native_draft::draft_graph_classes(
                limits,
                proposals,
                &method.block_widths(),
                geometry.draft,
                plan.has_bank(),
            )?;
            Classes::Draft(plan, geometry, classes)
        }
    }))
}

pub(crate) fn drafter_resources(
    load: &ModelLoadPlan,
    definition: &ModelDefinition,
    programs: &ProgramPlan,
    state: &StateResourcePlan,
    limits: ResourceLimits,
    method: PlannedMethod,
    precision: seismic::PrecisionContract,
    backend: seismic::BackendName,
) -> Result<(ProgramStorage, seismic::LaunchGraphs, DraftCensus, Vec<u64>), String> {
    let mut catalog = DraftCensus::for_backend(precision, backend);
    let mut constants = Vec::new();
    let (storage, _) = match classes(load, definition, programs, state, limits, method)? {
        None => {
            return Ok((
                ProgramStorage::default(),
                seismic::LaunchGraphs::default(),
                catalog,
                constants,
            ));
        }
        Some(Classes::Head(plan, block, classes)) => PreparedHeadGraphs::census(
            &mut catalog,
            plan,
            load,
            &definition.decoder,
            block,
            classes,
        ),
        Some(Classes::Shared(geometry, classes)) => {
            constants = geometry.constant_allocations()?;
            PreparedSharedHeadGraphs::census(&mut catalog, load, &geometry, classes)
        }
        Some(Classes::Draft(plan, geometry, classes)) => {
            if native_draft::is_rnn_dspark(geometry.draft) {
                constants = super::native_draft_rnn::RnnDraftBudget::of(
                    geometry.draft,
                    definition.decoder.hidden,
                )
                .allocations();
            }
            PreparedDraftGraphs::census(&mut catalog, load, plan, &geometry, classes)
        }
    }
    .map_err(|e| e.to_string())?;
    let launches = seismic::LaunchGraphs::of_serial(catalog.graphs.iter().copied())
        .ok_or("draft graph census overflow")?;
    Ok((storage, launches, catalog, constants))
}

impl PreparedDrafterGraphs {
    pub(crate) fn prepare(
        catalog: &mut TargetCatalog,
        load: &ModelLoadPlan,
        definition: &ModelDefinition,
        programs: &ProgramPlan,
        state: &StateResourcePlan,
        limits: ResourceLimits,
        method: PlannedMethod,
    ) -> Result<Option<Self>, String> {
        let graphs = match classes(load, definition, programs, state, limits, method)? {
            None => return Ok(None),
            Some(Classes::Head(plan, block, classes)) => PreparedHeadGraphs::prepare(
                catalog,
                plan,
                load,
                &definition.decoder,
                block,
                classes,
            )
            .map(Arc::new)
            .map(Self::Head),
            Some(Classes::Shared(geometry, classes)) => {
                PreparedSharedHeadGraphs::prepare(catalog, load, &geometry, classes)
                    .map(Arc::new)
                    .map(Self::SharedHead)
            }
            Some(Classes::Draft(plan, geometry, classes)) => {
                PreparedDraftGraphs::prepare(catalog, load, plan, &geometry, classes)
                    .map(Arc::new)
                    .map(Self::Draft)
            }
        };
        graphs.map(Some).map_err(|e| e.to_string())
    }

    pub(crate) fn bind(
        &self,
        charges: &seismic::Charges,
        definition: &ModelDefinition,
        resident: crate::ResidentHead,
        bank: Option<Arc<crate::experts::ExpertBank>>,
    ) -> Result<NativeDrafterProgram, String> {
        let depth = match self {
            Self::Draft(_) => definition
                .draft
                .as_ref()
                .ok_or("missing draft definition")?
                .blocks
                .len(),
            Self::Head(_) | Self::SharedHead(_) => 1,
        };
        if resident.depth != depth {
            return Err("resident draft depth disagrees with its plan".into());
        }
        match self {
            Self::Head(graphs) => graphs
                .bind_weights(charges, &resident, bank.as_deref())
                .and_then(|graphs| NativeHeadProgram::new(graphs, bank))
                .map(Box::new)
                .map(NativeDrafterProgram::Head),
            Self::SharedHead(graphs) => graphs
                .bind_weights(charges, &resident)
                .and_then(|graphs| NativeSharedHeadProgram::new(definition.decoder.clone(), graphs))
                .map(Box::new)
                .map(NativeDrafterProgram::SharedHead),
            Self::Draft(graphs) => graphs
                .bind_weights(charges, &resident, bank.as_deref())
                .and_then(|graphs| NativeDraftProgram::new(definition.clone(), graphs, bank))
                .map(Box::new)
                .map(NativeDrafterProgram::Draft),
        }
        .map_err(|e| e.to_string())
    }

    pub fn storage(&self) -> ProgramStorage {
        match self {
            Self::Head(graphs) => graphs.storage(),
            Self::SharedHead(graphs) => graphs.storage(),
            Self::Draft(graphs) => graphs.storage(),
        }
    }

    pub fn binding_constant_allocations(&self) -> Result<Vec<u64>, String> {
        match self {
            Self::Head(graphs) => graphs.binding_constant_allocations(),
            Self::SharedHead(graphs) => graphs.binding_constant_allocations(),
            Self::Draft(graphs) => graphs.binding_constant_allocations(),
        }
    }

    pub fn binding_constant_bytes(&self) -> Result<u64, String> {
        match self {
            Self::Head(graphs) => graphs.binding_constant_bytes(),
            Self::SharedHead(graphs) => graphs.binding_constant_bytes(),
            Self::Draft(graphs) => graphs.binding_constant_bytes(),
        }
    }

    pub fn class_count(&self) -> usize {
        match self {
            Self::Head(graphs) => graphs.class_count(),
            Self::SharedHead(graphs) => graphs.class_count(),
            Self::Draft(graphs) => graphs.class_count(),
        }
    }
}

/// Boxed variants keep `NativeDrafterProgram` small on the stack across
/// load, bind, and step frames (`seismic_threads::FRAME_BYTES`).
pub enum NativeDrafterProgram {
    Head(Box<NativeHeadProgram>),
    SharedHead(Box<NativeSharedHeadProgram>),
    Draft(Box<NativeDraftProgram>),
}

impl NativeDrafterProgram {
    pub(crate) fn constant_bytes(&self) -> Result<u64, &'static str> {
        match self {
            Self::Head(program) => program.constant_bytes(),
            Self::SharedHead(program) => program.constant_bytes(),
            Self::Draft(program) => program.constant_bytes(),
        }
    }
}

impl HeadProgram for NativeDrafterProgram {
    type Submission =
        DeviceSubmission<HeadLaunchCore, (WorkspaceLease, crate::OutputLease), HeadOutput>;

    fn submit(
        &mut self,
        launch: ValidatedHeadLaunch,
    ) -> Result<Self::Submission, (SubmitError, ValidatedHeadLaunch)> {
        match self {
            Self::Head(program) => program.submit(launch),
            Self::SharedHead(program) => program.submit(launch),
            Self::Draft(program) => program.submit(launch),
        }
    }
}
