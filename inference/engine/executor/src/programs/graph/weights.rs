//! Stable borrowed weight ports in a draft transaction. A repeated use of
//! the same role and plane names the same binding throughout the graph.
use super::draft::{Arg::*, DraftBindings, DraftGraph, DraftRun, Port};
use crate::completion::{CompletionWaiter, DeviceCompletion};
use crate::{
    EmbeddingBinding, InvariantError, ModelLoadPlan, ResidentHead, ResidentOutput, ResidentWeight,
    SubmitError,
};
use magnitude_family_contracts::{
    Decoder, EmbeddingScale, EntryNorm, ProgressivePlane, WeightKind, WeightRole, WeightScope,
};
use seismic::{Element, Tensor};
use std::collections::HashMap;
use std::sync::Arc;

fn invalid(detail: impl Into<String>) -> SubmitError {
    SubmitError::Invariant(InvariantError {
        context: "draft weight binding",
        detail: detail.into(),
    })
}

pub(crate) fn resident_weight(
    resident: &ResidentHead,
    role: WeightRole,
) -> Result<&ResidentWeight, SubmitError> {
    match (role.scope, role.kind) {
        (WeightScope::Target | WeightScope::Draft, WeightKind::Embedding) => {
            Ok(&resident.embedding)
        }
        (WeightScope::Target | WeightScope::Draft, WeightKind::Output) => match &resident.output {
            ResidentOutput::Packed(weight) => Ok(weight),
            ResidentOutput::Progressive(_) => Err(invalid(
                "the draft reads the packed projection of a load that stores its planes",
            )),
        },
        (WeightScope::Target | WeightScope::Draft, WeightKind::OutputPlane(plane)) => {
            match &resident.output {
                ResidentOutput::Progressive(planes) => Ok(planes.plane(plane)),
                ResidentOutput::Packed(_) => Err(invalid(
                    "the draft reads the planes of a load that stores its packed projection",
                )),
            }
        }
        _ => resident.weights.get(role).map_err(invalid),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Plane {
    Values,
    Scale,
    Bound,
}

#[derive(Default)]
pub(crate) struct WeightPorts {
    pub(crate) landings: Vec<super::routed::Landing>,
    ports: HashMap<(WeightRole, Plane), Port>,
}

impl WeightPorts {
    /// Only a graph with streamed expert weights needs a live landing
    /// service. Its completion owns the service and its snapshot until
    /// device retirement, including when the submitter leaves early.
    pub(crate) fn submit(
        &self,
        run: &mut DraftRun,
        bindings: DraftBindings,
        waiter: &CompletionWaiter,
        bank: Option<&Arc<crate::experts::ExpertBank>>,
        charges: &seismic::Charges,
    ) -> Result<DeviceCompletion, SubmitError> {
        if self.landings.is_empty() {
            let step = run.submit_with_leases(bindings, &[], || {})
                .map_err(crate::completion::step_error)
                .map_err(SubmitError::Device)?;
            return Ok(waiter.completion(vec![step]));
        }
        let flight = super::routed::submit(run, bindings, self, bank, charges)
            .map_err(SubmitError::Device)?;
        Ok(waiter.wait_for(move || flight.wait()))
    }

    pub(crate) fn weight(&mut self, g: &mut DraftGraph, role: WeightRole) -> Port {
        *self
            .ports
            .entry((role, Plane::Values))
            .or_insert_with(|| g.weight(role))
    }

    pub(crate) fn scale(&mut self, g: &mut DraftGraph, role: WeightRole) -> Port {
        *self
            .ports
            .entry((role, Plane::Scale))
            .or_insert_with(|| g.external())
    }

    pub(crate) fn bound(&mut self, g: &mut DraftGraph, role: WeightRole) -> Port {
        *self
            .ports
            .entry((role, Plane::Bound))
            .or_insert_with(|| g.external())
    }

    /// Resolve immutable inputs once per class. A submission installs the
    /// retained handles without consulting the model or the bank again.
    pub(crate) fn resolve(
        &self,
        resident: &ResidentHead,
        bank: Option<&crate::experts::ExpertBank>,
    ) -> Result<Vec<(Port, Tensor)>, SubmitError> {
        self.ports
            .iter()
            .map(|(&(role, plane), &port)| {
                let bank = bank.filter(|bank| bank.holds(role));
                let tensor = match (plane, bank) {
                    (Plane::Values, Some(bank)) if bank.is_resident_whole() => {
                        bank.home(role).map_err(invalid)?
                    }
                    (Plane::Values, Some(bank)) => bank.records(role).map_err(invalid)?,
                    (Plane::Scale, Some(bank)) => bank.expert_scale(role).map_err(invalid)?,
                    (Plane::Values, None) => resident_weight(resident, role)?.tensor(),
                    (Plane::Scale, None) => resident_weight(resident, role)?
                        .scale()
                        .ok_or_else(|| invalid(format!("missing scale {role:?}")))?,
                    (Plane::Bound, _) => resident_weight(resident, role)?
                        .bound()
                        .ok_or_else(|| invalid(format!("missing packing bound {role:?}")))?,
                };
                Ok((port, tensor.clone()))
            })
            .collect()
    }
}

/// Only a transformed plane carries the progressive code depth. The
/// packed matrix in the load's unplaced outputs has no such transform.
/// All readers bind the active vocabulary prefix of the same stored planes.
pub(crate) fn progressive_planes(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    load: &ModelLoadPlan,
    scope: WeightScope,
    v: u64,
    d: u64,
) -> Result<super::readout::Planes, String> {
    let role = |p| WeightRole {
        scope,
        kind: WeightKind::OutputPlane(p),
    };
    let depth = load
        .weight_by_role(role(ProgressivePlane::Rest))
        .and_then(crate::WeightPlan::progressive_depth)
        .ok_or("qualified readout missing progressive planes")?;
    let mut plane = |p: ProgressivePlane| {
        let port = weights.weight(g, role(p));
        g.view(
            port,
            crate::progressive::element(p),
            &p.shape(v, d, depth),
            0,
        )
    };
    Ok(super::readout::Planes {
        top: plane(ProgressivePlane::Top),
        bit3: plane(ProgressivePlane::Next),
        rest: plane(ProgressivePlane::Rest),
        scales: plane(ProgressivePlane::Scales),
        depth: u64::from(depth.rest_planes()),
    })
}

/// Host-selected tokens already contain physical slots. Device-selected
/// chains have a whole table by construction (ModelLoadPlan).
pub(crate) fn embed(
    g: &mut DraftGraph<'_>,
    weights: &mut WeightPorts,
    role: WeightRole,
    load: &ModelLoadPlan,
    decoder: &Decoder,
    binding: &EmbeddingBinding,
    tokens: Port,
    m: u64,
    selected: bool,
) -> Result<(Port, Port), String> {
    let weight = load
        .weight_by_role(role)
        .ok_or_else(|| format!("missing embedding {role:?}"))?;
    if selected && weight.streamed().is_some() {
        return Err("chained draft selections require the resident embedding table".into());
    }
    let table = weights.weight(g, role);
    let scale = match decoder.entry.scale {
        EmbeddingScale::Unit => 1.0,
        EmbeddingScale::SqrtHidden => (decoder.hidden as f32).sqrt(),
    };
    let eps = match &decoder.entry.norm {
        Some(EntryNorm::Unweighted(norm)) => Some(norm.epsilon as f32),
        _ => None,
    };
    gather(
        g,
        table,
        binding,
        tokens,
        m,
        weight.table_slots(),
        decoder.hidden,
        scale,
        eps,
    )
}

pub(crate) fn gather(
    g: &mut DraftGraph<'_>,
    table: Port,
    binding: &EmbeddingBinding,
    tokens: Port,
    m: u64,
    v: u64,
    d: u64,
    scale: f32,
    eps: Option<f32>,
) -> Result<(Port, Port), String> {
    let widened = g.local(Element::f32(), &[m, d]);
    let embedded = gather_into(g, table, binding, tokens, m, v, d, scale, eps, widened)?;
    Ok((embedded, widened))
}

pub(crate) fn gather_into(
    g: &mut DraftGraph<'_>,
    table: Port,
    binding: &EmbeddingBinding,
    tokens: Port,
    m: u64,
    v: u64,
    d: u64,
    scale: f32,
    eps: Option<f32>,
    widened: Port,
) -> Result<Port, String> {
    let embedded = g.local(binding.activation, &[m, d]);
    let spec = crate::operators::compiled::embedding_rows_spec(
        binding,
        eps.is_some(),
        false,
        g.precision(),
    );
    g.call::<magnitude_kernels::entries::embedding_rows::Entry>(
        &spec,
        &[
            ("M", Dim(m)),
            ("V", Dim(v)),
            ("X", Dim(v)),
            ("D", Dim(d)),
            ("R", Dim(0)),
            ("F", Dim(1)),
            ("table", Read(table)),
            ("tokens", Read(tokens)),
            ("directory", Absent),
            ("scale", F32(scale)),
            ("eps", F32(eps.unwrap_or(0.0))),
            ("embedded", Write(embedded)),
            ("widened", Write(widened)),
        ],
    )?;
    Ok(embedded)
}
