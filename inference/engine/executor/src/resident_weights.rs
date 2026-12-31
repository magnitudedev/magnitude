//! Family-neutral materialization of a validated model definition.
//!
//! The family adapter names semantic roles in [`ModelDefinition`]. This module
//! applies the planned resident representation to those roles and imports every
//! weight through [`ResidencyStore`]. It deliberately contains no model-name,
//! tensor-name, or family-specific branching.

use crate::operators;
use crate::{ResidencyStore, ResidentWeight, WeightImportError};
use magnitude_artifacts::{Package, gguf::GgufArtifact};
use magnitude_family_contracts::{
    ActivationDType, ExitNorm, HeadComponent, LayerNorm, RmsNorm, ModelDefinition, ProgressivePlane, VisionDescription,
    WeightKind, WeightRole, WeightScope,
};
use seismic::DType;
use std::collections::HashMap;
use std::{error, fmt};

#[derive(Debug)]
pub enum ResidencyError {
    Invalid(String),
    Import(WeightImportError),
}

impl fmt::Display for ResidencyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => formatter.write_str(message),
            Self::Import(error) => write!(formatter, "model residency: {error}"),
        }
    }
}

impl error::Error for ResidencyError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Import(error) => Some(error),
            Self::Invalid(_) => None,
        }
    }
}

impl From<WeightImportError> for ResidencyError {
    fn from(error: WeightImportError) -> Self {
        Self::Import(error)
    }
}

fn invalid(message: impl Into<String>) -> ResidencyError {
    ResidencyError::Invalid(message.into())
}

/// Resident sublayer weights keyed by their semantic role. Prepared stages
/// bind a weight by the role their graph fragment named it with.
#[derive(Clone, Default)]
pub struct ResidentRoles(HashMap<WeightRole, ResidentWeight>);

impl ResidentRoles {
    pub fn get(&self, role: WeightRole) -> Result<&ResidentWeight, String> {
        self.0
            .get(&role)
            .ok_or_else(|| format!("resident weight {role:?} is absent"))
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (&WeightRole, &ResidentWeight)> {
        self.0.iter()
    }

    fn values(&self) -> impl Iterator<Item = &ResidentWeight> {
        self.0.values()
    }

    /// The stored tables (`TableFill::Stored`) among the weights, by their
    /// roles.
    pub(crate) fn stored_tables(
        &self,
    ) -> impl Iterator<Item = (WeightRole, &std::sync::Arc<crate::stored_table::StoredTable>)> {
        self.0
            .iter()
            .filter_map(|(role, weight)| weight.table().stored().map(|table| (*role, table)))
    }

    /// The stored tables by the target block whose n-gram input reads each.
    pub(crate) fn stored_blocks(
        &self,
    ) -> Result<std::collections::BTreeMap<usize, std::sync::Arc<crate::stored_table::StoredTable>>, String> {
        self.stored_tables()
            .map(|(role, table)| match role.scope {
                WeightScope::TargetSublayer(index) => Ok((index.block as usize, table.clone())),
                scope => Err(format!("a stored table of scope {scope:?}")),
            })
            .collect()
    }

    fn import(
        weights: Vec<(WeightRole, &magnitude_family_contracts::WeightDescriptor)>,
        residency: &mut ResidencyStore,
        charges: &seismic::Charges,
        artifact: &GgufArtifact,
        activation: DType,
    ) -> Result<Self, ResidencyError> {
        let mut roles = HashMap::with_capacity(weights.len());
        for (role, descriptor) in weights {
            // A banked expert stack is its bank's (`ResidentTarget::bank`).
            if residency
                .planned(role)
                .is_some_and(|plan| plan.banked().is_some())
            {
                continue;
            }
            let narrowed = residency
                .planned(role)
                .filter(|plan| plan.descriptor.is_draft_q4_0() || plan.descriptor.is_draft_q8_0())
                .map(|plan| plan.descriptor.clone());
            let descriptor = narrowed.as_ref().unwrap_or(descriptor);
            let weight = residency.import_gguf(
                charges,
                artifact,
                descriptor,
                operators::resident_dtype_for(role.kind, descriptor, activation),
            )?;
            if roles.insert(role, weight).is_some() {
                return Err(invalid(format!("weight role {role:?} is bound twice")));
            }
            if role.kind == WeightKind::Output {
                let planes = ProgressivePlane::ALL
                    .map(|plane| {
                        let role = WeightRole {
                            scope: role.scope,
                            kind: WeightKind::OutputPlane(plane),
                        };
                        residency
                            .planned(role)
                            .map(|plan| (role, plan.descriptor.clone()))
                    })
                    .into_iter()
                    .collect::<Option<Vec<_>>>();
                if let Some(planes) = planes {
                    for (role, descriptor) in planes {
                        let weight = residency.import_progressive(charges, artifact, &descriptor)?;
                        if roles.insert(role, weight).is_some() {
                            return Err(invalid(format!("weight role {role:?} is bound twice")));
                        }
                    }
                }
            }
        }
        Ok(Self(roles))
    }
}

#[derive(Clone)]
pub struct ResidentHead {
    /// Target-shared or separately owned embedding from the sole ResidencyStore cache.
    pub embedding: ResidentWeight,
    /// Head blocks, whose weights are in `weights`.
    pub depth: usize,
    pub weights: ResidentRoles,
    /// Target-shared or separately owned vocabulary projection from the residency cache.
    pub output: ResidentOutput,
}

/// Every projector weight, keyed by its vision role.
#[derive(Clone)]
pub struct ResidentVision {
    pub weights: ResidentRoles,
}

/// All immutable weights needed by the always-resident target decoder. Stored
/// tensors keep their semantic roles so prepared stages do not need to
/// rediscover or reinterpret artifact names. Optional components have
/// explicit demand-driven import paths below.
#[derive(Clone)]
pub struct ResidentTarget {
    pub embedding: ResidentWeight,
    /// Decoder blocks, whose weights are in `sublayers`.
    pub blocks: usize,
    pub sublayers: ResidentRoles,
    /// The readout's exit norm; absent for a hyper-connection exit site,
    /// whose roles are in `sublayers`.
    pub output_norm: Option<ResidentWeight>,
    pub output: ResidentOutput,
    /// A separate draft's fusion of the target taps, which the target
    /// readout applies; imported from the draft component.
    pub fusion: Option<ResidentFusion>,
    /// The per-layer entry, when the model has per-layer inputs.
    pub per_layer: Option<ResidentPerLayer>,
    /// The expert bank of a load that streams its routed experts: it holds
    /// the banked expert stacks, which `sublayers` does not.
    pub(crate) bank: Option<std::sync::Arc<crate::experts::ExpertBank>>,
    /// Device ledgers of the residency store that imported this target,
    /// retained unconditionally so executors always acquire thread ownership
    /// (`Changes::own`), reconcile memory readings, and manage deferred
    /// host-tier backing on both banked and non-banked targets.
    pub(crate) ledgers: crate::memory::ledger::DeviceLedgers,
    /// Sharded growing KV/recurrent pools opened via `LoadPools::open_sharded_at`
    /// so `MeshStateStore` reuses the rank's single pool pair instead of opening
    /// duplicate pools (`None` on single-device `LoadPools::open_at`).
    pub(crate) sharded_state_pools: Option<magnitude_state::StatePools>,
    /// The residency cache that imported the target: its target imports'
    /// bytes, as imported, are the target's resident imports' (a streamed
    /// table's stagings at the floor's class; those it holds beyond it for
    /// a group's class are the group's, `DeviceTable::hold_places`).
    imports: crate::residency::Imports,
}

/// The target's vocabulary projection, as its plan places it.
#[derive(Clone)]
pub enum ResidentOutput {
    /// The output projection in its resident representation.
    Packed(ResidentWeight),
    /// The cost-qualified planes of a scope stored as them: every reader of
    /// the projection reads these.
    Progressive(ResidentPlanes),
}

/// The planes of a progressive head (`ProgressivePlane`).
#[derive(Clone)]
pub struct ResidentPlanes {
    pub top: ResidentWeight,
    pub bit3: ResidentWeight,
    pub rest: ResidentWeight,
    pub scales: ResidentWeight,
    pub radius: ResidentWeight,
}

impl ResidentPlanes {
    pub(crate) fn plane(&self, plane: ProgressivePlane) -> &ResidentWeight {
        match plane {
            ProgressivePlane::Top => &self.top,
            ProgressivePlane::Next => &self.bit3,
            ProgressivePlane::Rest => &self.rest,
            ProgressivePlane::Scales => &self.scales,
            ProgressivePlane::Radius => &self.radius,
        }
    }
}

/// The per-layer entry's device weights and its host-resident table,
/// streamed through its row cache.
#[derive(Clone)]
pub struct ResidentPerLayer {
    pub projection: ResidentWeight,
    pub norm: ResidentWeight,
    pub table: std::rc::Rc<crate::streamed_table::StreamedTable>,
}

/// The draft's fusion projection of the concatenated taps, and the norm the
/// draft applies to the fused rows at injection.
#[derive(Clone)]
pub struct ResidentFusion {
    pub projection: ResidentWeight,
    pub norm: ResidentWeight,
}

impl ResidentTarget {
    /// Visit the materialized target weights, including tied roles. Callers
    /// that count physical storage must deduplicate shared allocations.
    pub(crate) fn visit_weights<'a>(&'a self, mut visit: impl FnMut(&'a ResidentWeight)) {
        visit(&self.embedding);
        self.sublayers.values().for_each(&mut visit);
        self.output_norm.iter().for_each(&mut visit);
        match &self.output {
            ResidentOutput::Packed(output) => visit(output),
            ResidentOutput::Progressive(progressive) => ProgressivePlane::ALL
                .into_iter()
                .for_each(|plane| visit(progressive.plane(plane))),
        }
        if let Some(fusion) = &self.fusion {
            visit(&fusion.projection);
            visit(&fusion.norm);
        }
        if let Some(per_layer) = &self.per_layer {
            visit(&per_layer.projection);
            visit(&per_layer.norm);
        }
    }

    /// Host lines of this target's streamed expert bank, if any.
    pub fn expert_bank_lines(&self) -> Option<std::sync::Arc<[crate::assessment::BankLines]>> {
        self.bank.as_ref().map(|bank| bank.lines())
    }

    /// Apply a [`crate::LoadMeasures`] snapshot (`tier_copy`, `price`,
    /// `device_convert`) to this target's streamed expert bank, if any.
    pub fn apply_expert_bank_measures(&self, measures: &crate::LoadMeasures) -> Result<(), String> {
        if let Some(bank) = &self.bank {
            bank.apply_measures(measures)?;
        }
        Ok(())
    }

    /// Every allocation the target holds: its expert bank's and its
    /// resident imports' ([`Self::imports`]).
    pub(crate) fn storage_bytes(&self) -> Result<u64, &'static str> {
        let bank = self.bank.as_ref().map_or(Ok(0), |bank| bank.storage_bytes())?;
        let imported = self.imports.bytes(crate::residency::Importer::Target)?;
        bank.checked_add(imported).ok_or("resident target charge overflows")
    }

    /// The tensor a graph's bank port binds (`BankPort`): the bank's.
    pub(crate) fn bank_part(
        &self,
        port: crate::programs::native_target_graph::BankPort,
    ) -> Result<&seismic::Tensor, String> {
        self.bank
            .as_ref()
            .ok_or_else(|| format!("bank port {port:?} of a load whose experts are held whole"))?
            .part(port.scope, port.part)
    }

    /// The tensor a graph's weight port of `role`'s `part` binds: a banked
    /// expert stack's values, home records and scale from the bank, any
    /// other from its resident weight.
    pub(crate) fn bound(
        &self,
        role: WeightRole,
        part: crate::programs::native_target_graph::WeightPart,
    ) -> Result<&seismic::Tensor, String> {
        use crate::programs::native_target_graph::WeightPart;
        match (&self.bank, part) {
            (Some(bank), WeightPart::Values) if bank.holds(role) => bank.records(role),
            (Some(bank), WeightPart::Home) if bank.holds(role) => bank.home(role),
            (Some(bank), WeightPart::Scale) if bank.holds(role) => bank.expert_scale(role),
            (_, part) => part.of(self.sublayers.get(role)?),
        }
    }
}

/// The target `definition` names, imported through `residency`; its host
/// tables' row caches charged to `host_tables`, the load's claim of them.
pub(crate) fn import_target(
    definition: &ModelDefinition,
    package: &Package,
    residency: &mut ResidencyStore,
    charges: &seismic::Charges,
    host_tables: &crate::memory::ledger::Held,
    open_bank: bool,
    place_process: bool,
) -> Result<ResidentTarget, ResidencyError> {
    let decoder = &definition.decoder;
    let activation = activation_dtype(decoder.activation_dtype);
    let target = package.target();
    let embedding = residency.import_gguf(charges, target, &decoder.entry.embedding, activation)?;
    // A low-rank hyper-connection exit site is the last block's mix site:
    // its roles are resident beside the sublayers'. Every exit norm (a
    // previous-site exit's among them) is the readout's.
    let (exit_roles, output_norm) = match &decoder.exit.norm {
        ExitNorm::HyperConnectionHead(exit) => (
            operators::exit_weights(decoder)
                .into_iter()
                .filter(|(role, _)| role.kind != magnitude_family_contracts::WeightKind::OutputNorm)
                .collect(),
            exit.norm.as_ref().map(|norm| residency.import_gguf(charges, target, &norm.weight, activation)).transpose()?,
        ),
        ExitNorm::BlockAttention { norm, .. } => (
            operators::exit_weights(decoder)
                .into_iter()
                .filter(|(role, _)| role.kind != magnitude_family_contracts::WeightKind::OutputNorm)
                .collect(),
            Some(residency.import_gguf(charges, target, &norm.weight, activation)?),
        ),
        ExitNorm::Rms(RmsNorm { weight, .. }) | ExitNorm::Layer(LayerNorm { weight, .. }) => (
            Vec::new(),
            Some(residency.import_gguf(charges, target, weight, activation)?),
        ),
    };
    let entry_roles = match &decoder.entry.norm {
        Some(magnitude_family_contracts::EntryNorm::Rms { norm, .. }) => vec![(
            WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::EntryNorm,
            },
            &norm.weight,
        )],
        _ => Vec::new(),
    };
    let sublayers = ResidentRoles::import(
        entry_roles
            .into_iter()
            .chain(operators::decoder_weights(decoder))
            .chain(exit_roles)
            .collect(),
        residency,
        charges,
        target,
        activation,
    )?;
    let exit_output = operators::exit_output_descriptor(decoder)
        .map_err(|error| invalid(error.to_string()))?;
    let output = import_output(
        exit_output.as_ref(),
        WeightScope::Target,
        target,
        residency,
        charges,
        activation,
    )?;
    let fusion = definition
        .draft
        .as_ref()
        .map(|draft| {
            let artifact = package
                .draft()
                .expect("validated: a bound draft has its component");
            let mut import = |kind, descriptor: &magnitude_family_contracts::WeightDescriptor| {
                let role = WeightRole {
                    scope: WeightScope::Draft,
                    kind,
                };
                let narrowed = residency
                    .planned(role)
                    .filter(|plan| plan.descriptor.is_draft_q8_0())
                    .map(|plan| plan.descriptor.clone());
                let descriptor = narrowed.as_ref().unwrap_or(descriptor);
                residency.import_gguf(
                    charges,
                    artifact,
                    descriptor,
                    operators::resident_dtype_for(kind, descriptor, activation),
                )
            };
            match &draft.fusion {
                magnitude_family_contracts::DraftFusion::Linear { projection, norm } => {
                    Ok::<_, ResidencyError>(ResidentFusion {
                        projection: import(WeightKind::DraftFusion, projection)?,
                        norm: import(WeightKind::DraftFusionNorm, &norm.weight)?,
                    })
                }
                magnitude_family_contracts::DraftFusion::SoftmaxMix { weights, norms } => {
                    let first_norm = norms
                        .first()
                        .ok_or_else(|| invalid("softmax-mix draft fusion has no norms"))?;
                    Ok::<_, ResidencyError>(ResidentFusion {
                        projection: import(WeightKind::DraftFusion, weights)?,
                        norm: import(WeightKind::DraftFusionNorm, &first_norm.weight)?,
                    })
                }
            }
        })
        .transpose()?;
    let per_layer = decoder
        .entry
        .per_layer
        .as_ref()
        .map(|entry| {
            let stored = crate::residency::Stored::from_gguf(target, &entry.table)
                .map_err(|error| invalid(error.to_string()))?;
            Ok::<_, ResidencyError>(ResidentPerLayer {
                projection: residency.import_gguf(charges, target, &entry.projection, activation)?,
                norm: residency.import_gguf(
                    charges,
                    target,
                    &entry.projection_norm.weight,
                    operators::resident_dtype(WeightKind::PerLayerProjectionNorm, activation),
                )?,
                table: std::rc::Rc::new(row_cached(&stored, residency.host_table(&entry.table), host_tables)?),
            })
        })
        .transpose()?;
    Ok(ResidentTarget {
        embedding,
        blocks: decoder.blocks.len(),
        sublayers,
        output_norm,
        output,
        fusion,
        per_layer,
        bank: if open_bank {
            residency.open_expert_bank_with_placement(charges, target, package.draft(), place_process)?
        } else {
            None
        },
        ledgers: residency.ledgers().clone(),
        sharded_state_pools: residency.sharded_state_pools(),
        imports: residency.imports(),
    })
}

/// The host table `stored`, which `plan` plans, streamed through a row
/// cache charged to the load's host-tables claim, which claims it in the
/// one store host memory lies in.
///
/// # Panics
/// Where `host_tables` claims other than one store: a plan with a host
/// table claims its row cache.
fn row_cached(
    stored: &crate::residency::Stored,
    plan: &crate::HostTablePlan,
    host_tables: &crate::memory::ledger::Held,
) -> Result<crate::streamed_table::StreamedTable, ResidencyError> {
    let step_rows = usize::try_from(plan.step_rows).map_err(|_| invalid("a step's host table rows exceed the host range"))?;
    let [claim] = host_tables.claims() else {
        panic!(
            "invariant violated: a host table's row cache is claimed in {} stores, not one",
            host_tables.claims().len()
        );
    };
    use crate::host_tables::{HostTable, HostTableError};
    HostTable::open(stored)
        .and_then(|table| crate::streamed_table::StreamedTable::new(table, step_rows, &claim.entry()))
        .map_err(|error| match error {
            // The ledger's refusal of the cache is a refusal of memory in the
            // store a host-tables claim lies in: the shared contract's
            // (`DeviceLedgers::claim`).
            HostTableError::Refused(seismic::memory::Refused { required, available }) => {
                ResidencyError::Import(WeightImportError::Refused {
                    contract: seismic::Contract::Shared,
                    required,
                    available,
                    reason: format!("host table ledger refused {required} bytes ({available} available)"),
                })
            }
            error => invalid(error.to_string()),
        })
}

/// Import `scope`'s projection in the one form the finalized plan stores it
/// in: its planes when the plan qualifies progressive classes of the scope,
/// the canonical projection, once through the residency cache, otherwise.
fn import_output(
    descriptor: &magnitude_family_contracts::WeightDescriptor,
    scope: WeightScope,
    target: &GgufArtifact,
    residency: &mut ResidencyStore,
    charges: &seismic::Charges,
    activation: DType,
) -> Result<ResidentOutput, ResidencyError> {
    let planes = ProgressivePlane::ALL
        .into_iter()
        .map(|plane| {
            residency
                .planned(WeightRole {
                    scope,
                    kind: WeightKind::OutputPlane(plane),
                })
                .map(|weight| weight.descriptor.clone())
        })
        .collect::<Option<Vec<_>>>();
    Ok(match planes {
        Some(planes) => {
            let [top, bit3, rest, scales, radius] = planes
                .iter()
                .map(|plane| residency.import_progressive(charges, target, plane))
                .collect::<Result<Vec<_>, _>>()?
                .try_into()
                .map_err(|_| invalid("a progressive head has five planes"))?;
            ResidentOutput::Progressive(ResidentPlanes {
                top,
                bit3,
                rest,
                scales,
                radius,
            })
        }
        None => ResidentOutput::Packed(residency.import_gguf(charges, target, descriptor, activation)?),
    })
}

pub(crate) fn import_optional_head(
    definition: &ModelDefinition,
    package: &Package,
    residency: &mut ResidencyStore,
    charges: &seismic::Charges,
) -> Result<Option<ResidentHead>, ResidencyError> {
    let decoder = &definition.decoder;
    let activation = activation_dtype(decoder.activation_dtype);
    if let Some(draft) = &definition.draft {
        return import_draft(definition, draft, package, residency, charges).map(Some);
    }
    definition
        .head
        .as_ref()
        .map(|head| {
            let embedding =
                residency.import_gguf(charges, package.target(), &decoder.entry.embedding, activation)?;
            let exit_output = operators::exit_output_descriptor(decoder)
                .map_err(|error| invalid(error.to_string()))?;
            let output = import_output(
                exit_output.as_ref(),
                WeightScope::Target,
                package.target(),
                residency,
                charges,
                activation,
            )?;
            let weights =
                operators::head_weights(head).map_err(|error| invalid(error.to_string()))?;
            // The head's own weights are the target artifact's, or those of
            // the draft component a separate head is stored in.
            let artifact = match head.component {
                HeadComponent::Target => package.target(),
                HeadComponent::Draft => package
                    .draft()
                    .ok_or_else(|| invalid("a separate draft head has no draft component"))?,
            };
            let mut resident_weights =
                ResidentRoles::import(weights, residency, charges, artifact, activation)?;
            let shortlist_role = WeightRole {
                scope: WeightScope::HeadBlock(0),
                kind: WeightKind::DraftOutput,
            };
            if let Some(plan) = residency.planned(shortlist_role) {
                let descriptor = plan.descriptor.clone();
                let weight = residency.import_gguf(
                    charges,
                    package.target(),
                    &descriptor,
                    operators::resident_dtype(shortlist_role.kind, activation),
                )?;
                if resident_weights.0.insert(shortlist_role, weight).is_some() {
                    return Err(invalid(format!("weight role {shortlist_role:?} is bound twice")));
                }
            }
            Ok(ResidentHead {
                embedding,
                depth: head.depth(),
                weights: resident_weights,
                output,
            })
        })
        .transpose()
}

/// A separate draft's drafter weights, as the head lane binds them: the
/// block's embedding table (the target's or the draft's own), the draft
/// layers' and heads' weights, the fusion norm its injection reads (shared
/// with the target's import), and the target's vocabulary projection.
fn import_draft(
    definition: &ModelDefinition,
    draft: &magnitude_family_contracts::DraftDefinition,
    package: &Package,
    residency: &mut ResidencyStore,
    charges: &seismic::Charges,
) -> Result<ResidentHead, ResidencyError> {
    let decoder = &definition.decoder;
    let activation = activation_dtype(decoder.activation_dtype);
    let target = package.target();
    let artifact = package
        .draft()
        .expect("validated: a bound draft has its component");
    let embedding = match &draft.embedding {
        magnitude_family_contracts::DraftEmbedding::Target => {
            residency.import_gguf(charges, target, &decoder.entry.embedding, activation)?
        }
        magnitude_family_contracts::DraftEmbedding::Own(table) => residency.import_gguf(
            charges,
            artifact,
            table,
            operators::resident_dtype(WeightKind::Embedding, activation),
        )?,
    };
    let output = match &draft.output {
        Some(output) => import_output(output, WeightScope::Draft, artifact, residency, charges, activation)?,
        None => {
            let exit_output = operators::exit_output_descriptor(decoder)
                .map_err(|error| invalid(error.to_string()))?;
            import_output(
                exit_output.as_ref(),
                WeightScope::Target,
                target,
                residency,
                charges,
                activation,
            )?
        }
    };
    let mut weights =
        operators::draft::draft_weights(draft).map_err(|error| invalid(error.to_string()))?;
    // These are bound as named resident fields, not by role.
    weights.retain(|(role, _)| !matches!(role.kind, WeightKind::Embedding | WeightKind::Output));
    // Include fusion weights: `DraftFusion::Linear` runs on the target lane
    // (skip its projection), whereas `DraftFusion::SoftmaxMix` runs inside
    // `BoundRnnDraft` and reads `Draft::DraftFusion` from `ResidentHead::weights`.
    let fusion = operators::draft::fusion_weights(draft);
    let skip = usize::from(matches!(
        draft.fusion,
        magnitude_family_contracts::DraftFusion::Linear { .. }
    ));
    weights.extend(fusion.into_iter().skip(skip));
    let mut resident_weights =
        ResidentRoles::import(weights, residency, charges, artifact, activation)?;
    let shortlist_role = WeightRole {
        scope: WeightScope::Draft,
        kind: WeightKind::DraftOutput,
    };
    if let Some(plan) = residency.planned(shortlist_role) {
        let descriptor = plan.descriptor.clone();
        let weight = residency.import_gguf(
            charges,
            target,
            &descriptor,
            operators::resident_dtype(shortlist_role.kind, activation),
        )?;
        if resident_weights.0.insert(shortlist_role, weight).is_some() {
            return Err(invalid(format!("weight role {shortlist_role:?} is bound twice")));
        }
    }
    if matches!(
        draft.embedding,
        magnitude_family_contracts::DraftEmbedding::Target
    ) {
        if let Some(magnitude_family_contracts::EntryNorm::Rms { norm, .. }) = &decoder.entry.norm {
            let role = WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::EntryNorm,
            };
            let weight = residency.import_gguf(
                charges,
                target,
                &norm.weight,
                operators::resident_dtype_for(WeightKind::EntryNorm, &norm.weight, activation),
            )?;
            if resident_weights.0.insert(role, weight).is_some() {
                return Err(invalid(format!("weight role {role:?} is bound twice")));
            }
        }
    }
    Ok(ResidentHead {
        embedding,
        depth: draft.blocks.len(),
        weights: resident_weights,
        output,
    })
}

pub(crate) fn import_optional_vision(
    definition: &ModelDefinition,
    package: &Package,
    residency: &mut ResidencyStore,
    charges: &seismic::Charges,
) -> Result<Option<ResidentVision>, ResidencyError> {
    definition
        .vision
        .as_ref()
        .zip(package.projector())
        .map(|(vision, projector)| materialize_vision(residency, charges, projector, vision))
        .transpose()
}

pub(crate) fn validate_definition_package(
    definition: &ModelDefinition,
    package: &Package,
) -> Result<(), ResidencyError> {
    validate_definition_package_for_owned(definition, package, None)
}

pub(crate) fn validate_definition_package_for_owned(
    definition: &ModelDefinition,
    package: &Package,
    owned_experts: Option<u64>,
) -> Result<(), ResidencyError> {
    crate::mesh::plan::validate_sharded_definition(definition, owned_experts)
        .map_err(|error| invalid(format!("invalid model definition: {error}")))?;
    validate_projector_binding(definition.vision.is_some(), package.projector().is_some())?;
    // A package may carry a draft the definition leaves unselected; a bound
    // draft needs its component.
    let separate_head = definition
        .head
        .as_ref()
        .is_some_and(|head| head.component == HeadComponent::Draft);
    if (definition.draft.is_some() || separate_head) && package.draft().is_none() {
        return Err(invalid(
            "model definition binds a draft, but the package has no draft component",
        ));
    }
    if definition.artifact_identity != package.identity() {
        return Err(invalid(format!(
            "model definition identifies package {}, but opened package is {}",
            definition.artifact_identity,
            package.identity()
        )));
    }
    Ok(())
}

fn validate_projector_binding(
    definition_has_vision: bool,
    package_has_projector: bool,
) -> Result<(), ResidencyError> {
    if definition_has_vision && !package_has_projector {
        return Err(invalid(
            "model definition requires a projector component, but the package has none",
        ));
    }
    Ok(())
}

pub(crate) fn activation_dtype(dtype: ActivationDType) -> DType {
    match dtype {
        ActivationDType::F16 => DType::F16,
        ActivationDType::BF16 => DType::BF16,
    }
}

// Projector weights are imported into the element their admitted plan chose
// (packed for quantized linear weights, dense otherwise).
fn materialize_vision(
    residency: &mut ResidencyStore,
    charges: &seismic::Charges,
    artifact: &GgufArtifact,
    vision: &VisionDescription,
) -> Result<ResidentVision, ResidencyError> {
    let mut roles = HashMap::new();
    for (role, descriptor) in vision.weights() {
        let weight = residency.import_gguf_planned(charges, artifact, descriptor)?;
        if roles.insert(role, weight).is_some() {
            return Err(invalid(format!("weight role {role:?} is bound twice")));
        }
    }
    Ok(ResidentVision {
        weights: ResidentRoles(roles),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_contains_no_family_or_tensor_name_policy() {
        let source = include_str!("resident_weights.rs");
        let source = source.split("#[cfg(test)]").next().unwrap();
        for forbidden in ["qwen", "Qwen", "ssm_", "attn_"] {
            assert!(
                !source.contains(forbidden),
                "family detail leaked: {forbidden}"
            );
        }
    }

    #[test]
    fn a_vision_definition_requires_its_projector_and_an_unbound_projector_stays_out() {
        assert!(validate_projector_binding(false, false).is_ok());
        assert!(validate_projector_binding(true, true).is_ok());
        assert!(validate_projector_binding(false, true).is_ok());
        assert_eq!(
            validate_projector_binding(true, false)
                .unwrap_err()
                .to_string(),
            "model definition requires a projector component, but the package has none"
        );
    }

    #[test]
    fn load_target_without_bank_for_owned_experts_validates_and_imports_expert_owned() {
        use std::rc::Rc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        use magnitude_artifacts::gguf::Encoding;
        use magnitude_cost_model::{
            solve_placement, DeviceCapability, ExpertPlacement, IndexRange, InterconnectKind,
            LinkCurve, ModelGeometry, PlacementInput, WorkloadPrior,
        };
        use magnitude_state::KvCodec;
        use seismic::{BackendName, Charges, Devices, Grid};

        use crate::memory::ledger::{CommittedKind, DeviceLedgers, Ledgers, LoadShape};
        use crate::memory::ClaimDemand;
        use crate::mesh::{plan_sharded_state, shard_model_definition, MeshShardPlan};
        use crate::planning::fixtures::{
            fixture_manifest, routed_fixture_definition, RoutedShape,
        };
        use crate::planning::{ComponentSelection, ExecutionPlanner, PlannedMethod, ResourcePlanner};
        use crate::platform::{DeviceRequest, ReleaseRate};
        use crate::{
            AttestedPrograms, DeviceReader, ExecutionPath, LoadPools, MachineReading,
            ResolvedNumericalProfile, ResourceDomainId, TuningContext, TuningSettings,
            UnpreparedUnits, UnreportedTuning,
        };

        let (dir, definition, package) = crate::domain::fixtures::loaded::fixture_with(
            "expert_owned_import",
            routed_fixture_definition(RoutedShape {
                layers: 1,
                experts: 4,
                selected: 2,
                hidden: 64,
                intermediate: 64,
            }),
            fixture_manifest,
        );

        let catalog = Devices::discover(&[]).expect("discover devices");
        let release = ReleaseRate::of_machine(None);
        let selected_cpu = crate::platform::select_device(
            &catalog,
            ExecutionPath::Native,
            DeviceRequest::Backend(BackendName::Cpu),
            &release,
        )
        .expect("select CPU device");
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu)
            .expect("open CPU backend");

        // Build a 2-rank ExpertOwned placement: rank 0 owns experts [0, 2), rank 1 owns [2, 4).
        const GIB: u64 = 1024 * 1024 * 1024;
        let link = LinkCurve::single_regime(InterconnectKind::PcieP2p, 10e-6, 24e9, 12e-6);
        let gpu = DeviceCapability::measured(1792e9, 419e12, 30 * GIB, 10e-6);
        let mut geom = ModelGeometry::dense(
            definition.decoder.hidden,
            64,
            1,
            8,
            2,
            definition.decoder.vocabulary,
            0.5625,
            32,
        );
        geom.head_dim = Some(128);
        let input = PlacementInput::two_device(
            [gpu.clone(), gpu],
            link,
            geom,
            256 << 20,
            WorkloadPrior::default(),
        );
        let mut placement = solve_placement(&input).expect("solve 2-rank placement");
        placement.active_devices = vec![0, 1];
        placement.decode_active_devices = vec![0, 1];
        placement.prefill_active_devices = vec![0, 1];
        if placement.sublayers.ffn.residency.len() < 2 {
            let tmpl = placement.sublayers.ffn.residency[0];
            placement.sublayers.ffn.residency = vec![tmpl; 2];
            for d in &mut placement.sublayers.ffn.dispatch_by_row_class {
                let mid = 32;
                d.ranges = vec![IndexRange::new(0, mid), IndexRange::new(mid, 64)];
                d.cuts = vec![mid];
            }
        }
        placement.sublayers.attention.q_head_ranges =
            vec![IndexRange::new(0, 4), IndexRange::new(4, 8)];
        placement.sublayers.attention.kv_head_ranges =
            vec![IndexRange::new(0, 1), IndexRange::new(1, 2)];
        placement.sublayers.attention.kv_replicated = false;
        let vocab = definition.decoder.vocabulary;
        placement.sublayers.vocab.ranges = vec![
            IndexRange::new(0, vocab),
            IndexRange::new(0, vocab),
        ];
        placement.expert_placement = ExpertPlacement::ExpertOwned {
            expert_ranges: vec![IndexRange::new(0, 2), IndexRange::new(2, 4)],
            shared_owner: None,
        };

        let shard_plan =
            MeshShardPlan::from_definition(&definition, &placement).expect("ExpertOwned plan");
        let sharded_def =
            shard_model_definition(&definition, &shard_plan, 0).expect("shard_model_definition");

        let limits = crate::domain::fixtures::loaded::limits(16, false, 1, 1);
        let base_draft = ExecutionPlanner::prepare(
            &selected_cpu,
            &package.manifest(),
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
        )
        .expect("prepare base draft");
        let target_artifact = package.target();
        let resolve_encoding =
            |w: &crate::WeightPlan| -> Result<(Encoding, Option<Grid>), crate::PlanError> {
                let info = target_artifact
                    .tensor(&w.descriptor.name)
                    .map_err(|e| crate::PlanError::ResourcePlanning(e.to_string()))?;
                Ok((info.encoding, None))
            };
        let sharded_load = base_draft
            .load()
            .sliced_for_rank(&shard_plan, 0, &resolve_encoding)
            .expect("sliced_for_rank");
        let state_plan =
            plan_sharded_state(&sharded_def, &sharded_load, KvCodec::Dense, 32, 1u64 << 30)
                .expect("plan_sharded_state");
        let draft = base_draft
            .with_sharded_load(&sharded_def, sharded_load)
            .expect("with_sharded_load");
        let charges = Charges::tally(&device);
        let numerical_profile = ResolvedNumericalProfile::standard();
        let attested = AttestedPrograms::prepare_draft(
            &draft,
            &charges,
            TuningContext {
                definition: &sharded_def,
                weights: package.as_ref(),
                observer: &UnreportedTuning,
                cache: None,
                numerical_profile: &numerical_profile,
                settings: TuningSettings::STANDARD,
            },
            UnpreparedUnits::ServeDefaults,
        )
        .expect("prepare_draft");
        let resources = ResourcePlanner::plan_sharded(state_plan).expect("plan_sharded");
        let execution_plan = draft.admit(resources).expect("admit");

        let reader = DeviceReader::open(
            Rc::new(MachineReading::new(Rc::new(
                Devices::discover(&[]).expect("discover"),
            ))),
            ReleaseRate::of_machine(None),
            Rc::new(device.clone()),
        )
        .expect("DeviceReader");
        let ledgers_scope = Ledgers::new();
        let (ledgers, reading) = reader.read_opened(DeviceLedgers::open_in_rank(
            &ledgers_scope,
            &device,
            Arc::new(LoadShape { stores: Vec::new() }),
            0,
        ));
        let _owner = ledgers.changes().own();
        let pools =
            LoadPools::open_at(&device, &ledgers, Some(&reading), &execution_plan).expect("pools");
        let host_tables = ledgers
            .changes()
            .back(|claiming| {
                ledgers.claim_at(
                    &claiming,
                    &reading,
                    &device,
                    CommittedKind::Component,
                    ClaimDemand::default(),
                )
            })
            .expect("host_tables");
        let mut store = ResidencyStore::for_target_without_bank(
            Rc::new(device.clone()),
            Rc::new(attested),
            execution_plan,
            ResourceDomainId::new("test-expert-owned-rank-0").expect("domain_id"),
            &ledgers,
            pools,
        )
        .expect("ResidencyStore");

        // 1. `None` must be rejected by validation before import starts.
        let observer_called = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&observer_called);
        let err_none = store
            .load_target_without_bank_for_owned_experts(
                &charges,
                &sharded_def,
                package.as_ref(),
                &host_tables,
                Box::new(move |_, _| flag.store(true, Ordering::SeqCst)),
                None,
            )
            .err()
            .expect("ExpertOwned definition must be rejected when owned_experts is None");
        assert!(
            matches!(err_none, ResidencyError::Invalid(_)),
            "expected ResidencyError::Invalid, got {err_none:?}"
        );
        assert!(
            !observer_called.load(Ordering::SeqCst),
            "rejected None load must fail before import starts"
        );

        // 2. `Some(wrong_len)` must be rejected by validation before import starts.
        let flag = Arc::clone(&observer_called);
        let err_wrong = store
            .load_target_without_bank_for_owned_experts(
                &charges,
                &sharded_def,
                package.as_ref(),
                &host_tables,
                Box::new(move |_, _| flag.store(true, Ordering::SeqCst)),
                Some(3),
            )
            .err()
            .expect("ExpertOwned definition must be rejected when owned_experts mismatches");
        assert!(
            matches!(err_wrong, ResidencyError::Invalid(_)),
            "expected ResidencyError::Invalid, got {err_wrong:?}"
        );
        assert!(
            !observer_called.load(Ordering::SeqCst),
            "rejected mismatched load must fail before import starts"
        );

        // 3. `Some(owned_len)` (2) passes validation and imports through `import_target`.
        let flag = Arc::clone(&observer_called);
        let target = store
            .load_target_without_bank_for_owned_experts(
                &charges,
                &sharded_def,
                package.as_ref(),
                &host_tables,
                Box::new(move |_, _| flag.store(true, Ordering::SeqCst)),
                Some(2),
            )
            .expect("matching owned_experts must pass validation and import");
        assert!(
            observer_called.load(Ordering::SeqCst),
            "accepted load must reach import"
        );
        assert!(target.bank.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
