//! Pricing uses the exact proposal classes admitted by the typed drafter.
//! Each slot class carries the entry sequence used for device formation.

use super::{
    add, add_f32_rows, add_stream_rows, add_weight, add_weight_read, demand_error, format_of,
    product, AssessmentError, AssessmentGraphResourceBounds, Bytes, Call, DecodeDemand, Element,
    Flops, Kernel, KvCodec, ModelDefinition, ModelLoadPlan, PlannedMethod, QuoteTarget,
    ResourceCapacity, ResourceLimits, ResourcePlanner, Work,
};
use crate::assessment::launches::DraftQuotes;
use crate::programs::graph::draft::DraftCensus as GraphCensus;
use magnitude_cost_model::{DraftCensus, DraftMethod, DraftWidthCensus};
use magnitude_family_contracts::{Operator, WeightKind, WeightRole, WeightScope};
use magnitude_kernels::entries;
use seismic::kernel::KernelEntry;
use std::collections::BTreeMap;
use std::ops::Range;

/// One candidate draft width's decode demand.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftWidthDemand {
    pub proposals: u8,
    pub rows_per_sequence: u64,
    pub demand: DecodeDemand,
}

/// Demand of a load's drafter across its certified proposal widths.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftDemand {
    pub method: DraftMethod,
    pub widths: Vec<DraftWidthDemand>,
    pub max_proposals: u8,
    pub banked: bool,
}

struct ProposalClasses {
    rows_per_sequence: u64,
    /// Padded slots multiplied by the row count of one proposal block.
    by_rows: BTreeMap<u64, Range<usize>>,
}

impl DraftDemand {
    pub fn census(&self) -> DraftCensus {
        DraftCensus {
            method: self.method,
            widths: self
                .widths
                .iter()
                .map(|w| DraftWidthCensus {
                    proposals: w.proposals,
                    rows_per_sequence: w.rows_per_sequence,
                    census: w.demand.census(),
                })
                .collect(),
            max_proposals: self.max_proposals,
            banked: self.banked,
        }
    }

    pub(crate) fn from_census(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        method: PlannedMethod,
        graph: &AssessmentGraphResourceBounds,
        executor: &seismic::Executor,
    ) -> Result<Option<Self>, AssessmentError> {
        let Some(census) = &graph.draft_census else {
            return Ok(None);
        };
        Self::from_graph(definition, load, method, census, executor.into())
    }

    fn from_graph(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        method: PlannedMethod,
        graph: &GraphCensus,
        target: QuoteTarget,
    ) -> Result<Option<Self>, AssessmentError> {
        let draft_method = match method {
            PlannedMethod::Plain => return Ok(None),
            PlannedMethod::Mtp { .. } => DraftMethod::Mtp,
            PlannedMethod::DFlash { .. } => DraftMethod::Block,
        };
        if graph.proposals.is_empty() {
            return Ok(None);
        }
        let mut groups = BTreeMap::new();
        for &(proposals, rows_per_sequence, slots, ref calls) in &graph.proposals {
            let rows = product(slots, rows_per_sequence, "draft class rows")?;
            let group = groups.entry(proposals).or_insert_with(|| ProposalClasses {
                rows_per_sequence,
                by_rows: BTreeMap::new(),
            });
            if rows == 0
                || proposals == 0
                || calls.is_empty()
                || group.rows_per_sequence != rows_per_sequence
                || group.by_rows.insert(rows, calls.clone()).is_some()
            {
                return Err(demand_error(format!(
                    "invalid draft class for {proposals} proposals, {slots} slots and {rows_per_sequence} rows per sequence"
                )));
            }
        }

        let mut quotes = DraftQuotes::new(target);
        let mut widths = Vec::with_capacity(groups.len());
        for (proposals, group) in groups {
            // Work is per sequence/row. The single-slot invocation already
            // includes every chained step and every repeated layer read.
            let range = group.by_rows.get(&group.rows_per_sequence).ok_or_else(|| {
                demand_error(format!(
                    "no single-slot draft class for {proposals} proposals"
                ))
            })?;
            let boundaries = graph.boundaries_for(range.clone());
            let calls = range
                .clone()
                .map(|index| {
                    let (kernel, dimensions) = &graph.calls[index];
                    let work = call_work(
                        definition,
                        load,
                        kernel.entry(),
                        dimensions,
                        &graph.weights[index],
                    )?;
                    Ok(Call {
                        kernel: Kernel::named(kernel.entry()),
                        work,
                        // Drafter bank misses are charged in speculative pricing.
                        layer: None,
                    })
                })
                .collect::<Result<Vec<_>, AssessmentError>>()?;
            let classes = group
                .by_rows
                .into_iter()
                .map(|(rows, range)| {
                    let kernels = graph.calls[range]
                        .iter()
                        .map(|(kernel, _)| kernel)
                        .collect();
                    (rows, kernels)
                })
                .collect();
            widths.push(DraftWidthDemand {
                proposals,
                rows_per_sequence: group.rows_per_sequence,
                demand: DecodeDemand {
                    calls,
                    launches: quotes.launches(classes),
                    boundaries,
                },
            });
        }
        let banked = load
            .expert_bank()
            .is_some_and(|bank| bank.layers().iter().any(|layer| layer.is_draft()));
        Ok(Some(Self {
            method: draft_method,
            widths,
            max_proposals: method.widest(),
            banked,
        }))
    }
}

fn routed_counts(
    model: &ModelDefinition,
    role: WeightRole,
) -> Result<Option<(u64, u64)>, AssessmentError> {
    if !matches!(
        role.kind,
        WeightKind::ExpertGate
            | WeightKind::ExpertUp
            | WeightKind::ExpertDown
            | WeightKind::ExpertOutputNorm
            | WeightKind::ExpertScale
    ) {
        return Ok(None);
    }
    let op = match role.scope {
        WeightScope::HeadSublayer(index)
        | WeightScope::HeadBranch {
            sublayer: index, ..
        } => model
            .head
            .as_ref()
            .and_then(|head| {
                head.blocks
                    .iter()
                    .flat_map(|head| &head.blocks)
                    .nth(index.block as usize)
            })
            .and_then(|block| block.sublayers.get(index.sublayer as usize)),
        WeightScope::DraftSublayer(index) => model
            .draft
            .as_ref()
            .and_then(|draft| draft.blocks.get(index.block as usize))
            .and_then(|block| block.sublayers.get(index.sublayer as usize)),
        _ => None,
    };
    let routed = op
        .and_then(|sublayer| {
            let op = match (&sublayer.op, role.scope) {
                (Operator::Parallel(branches), WeightScope::HeadBranch { branch, .. }) => {
                    &branches.get(branch as usize)?.op
                }
                (_, WeightScope::HeadBranch { .. }) => return None,
                (op, _) => op,
            };
            crate::operators::routed::routed_ffn(op)
        })
        .ok_or_else(|| demand_error(format!("no routed geometry for draft weight {role:?}")))?;
    Ok(Some((routed.experts, routed.selected)))
}

/// The named dimensions are those bound by the actual typed draft call.
fn call_work(
    model: &ModelDefinition,
    load: &ModelLoadPlan,
    entry: &str,
    dimensions: &[(&str, u64)],
    weights: &[WeightRole],
) -> Result<Work, AssessmentError> {
    let dim = |name: &str| {
        dimensions
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, value)| *value)
            .ok_or_else(|| demand_error(format!("draft {entry} missing dimension {name}")))
    };
    let mut work = Work::default();
    for &role in weights {
        let weight = match role.kind {
            WeightKind::Output => load.planned_output(role.scope),
            _ => load.weight_by_role(role),
        }
        .ok_or_else(|| demand_error(format!("missing draft weight {role:?} for {entry}")))?;
        let charge_view = |work: &mut Work, shape: &[u64]| {
            let bytes = weight
                .resident
                .canonical_byte_len(shape)
                .map_err(|error| demand_error(format!("draft projection {role:?}: {error}")))?;
            add_weight_read(work, weight, shape, bytes)
        };
        match entry {
            // Shortlists read S rows of the backing vocabulary table.
            entries::readout_project_rows::Entry::ENTRY_NAME => {
                charge_view(&mut work, &[dim("S")?, dim("D")?])?;
            }
            entries::project_rows::Entry::ENTRY_NAME => {
                charge_view(&mut work, &[dim("G")?, dim("N")?, dim("K")?])?;
            }
            // DSpark splits a single stored Markov matrix into four BF16
            // operands. Each projection reads its own slice and F32 bias.
            entries::vision_linear::Entry::ENTRY_NAME => match role.kind {
                WeightKind::MarkovRnnWeight | WeightKind::MarkovHiddenOutWeight => {
                    let elements = product(dim("N")?, dim("K")?, "Markov projection")?;
                    let format = format_of(Element::bf16());
                    add(
                        &mut work.weights,
                        Bytes {
                            format,
                            bytes: product(2, elements, "Markov BF16 bytes")?,
                        },
                    )?;
                    add(
                        &mut work.row_flops,
                        Flops {
                            format,
                            flops: product(2, elements, "Markov FLOPs")?,
                        },
                    )?;
                }
                WeightKind::MarkovRnnBias | WeightKind::MarkovHiddenOutBias => {
                    add(
                        &mut work.weights,
                        Bytes {
                            format: format_of(Element::f32()),
                            bytes: product(4, dim("N")?, "Markov bias bytes")?,
                        },
                    )?;
                }
                _ => add_weight(&mut work, weight, routed_counts(model, role)?)?,
            },
            _ => add_weight(&mut work, weight, routed_counts(model, role)?)?,
        }
    }
    match entry {
        entries::conditioning_overlay::Entry::ENTRY_NAME => add_f32_rows(&mut work, dim("D")?),
        entries::sample_rows::Entry::ENTRY_NAME => add_f32_rows(&mut work, dim("V")?),
        entries::stream_collapse::Entry::ENTRY_NAME => {
            add_stream_rows(&mut work, dim("S")?, dim("H")?, false)
        }
        entries::stream_join::Entry::ENTRY_NAME => {
            add_stream_rows(&mut work, dim("SN")?, dim("H")?, true)
        }
        _ => Ok(()),
    }?;
    Ok(work)
}

/// Build just the drafter family when no shared graph assessment is available.
pub(crate) fn draft_demand_direct(
    definition: &ModelDefinition,
    load: &ModelLoadPlan,
    codec: KvCodec,
    method: PlannedMethod,
    limits: ResourceLimits,
    capacity: ResourceCapacity,
    device: impl Into<QuoteTarget>,
) -> Result<Option<DraftDemand>, AssessmentError> {
    if !method.drafts() {
        return Ok(None);
    }
    let target = device.into();
    let plan = AssessmentGraphResourceBounds::program_plan(definition, load, method, codec)
        .map_err(AssessmentError::Graph)?;
    let state = ResourcePlanner::state_plan(definition, load, method, codec, limits, capacity)
        .map_err(AssessmentError::Plan)?;
    let Some(census) = AssessmentGraphResourceBounds::drafter_census_direct(
        definition,
        load,
        &plan,
        &state,
        method,
        limits,
        target.backend(),
        target.precision().clone(),
    )
    .map_err(AssessmentError::Graph)?
    else {
        return Ok(None);
    };
    DraftDemand::from_graph(definition, load, method, &census, target)
}
