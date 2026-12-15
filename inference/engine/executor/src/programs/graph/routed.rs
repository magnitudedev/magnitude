//! Typed routing for auxiliary decoder passes. Selection and expansion keep
//! logical expert indices distinct from physical bank and host tier slots.
//! File misses use the decoder's pinned placement snapshot and ring service.

use super::attention::{self, StreamResidual};
use super::draft::{Arg, Arg::*, DraftBindings, DraftGraph, DraftRun, Port};
use super::weights::WeightPorts;
use crate::experts::{
    stream_ring::RingKind,
    transport::FileLandingPlanes,
    ExpertBank,
};
use crate::operators::{compiled as ops, routed::GeneralRoutedBinding};
use crate::planning::{BankedFeedForward, RecordTensor, RecordTensors, RoutedTensor};
use crate::programs::decoder::bind::{LiveBankPlacement, LiveRingSignal, StepRingGuard};
use crate::{
    BankBinding, DenseBinding, DenseScales, DeviceError, FeedForwardProgramSlot, RoutedBinding,
    SublayerTail,
};
use magnitude_family_contracts::{RoutedInputBasis, WeightKind, WeightRole, WeightScope};
use magnitude_kernels::entries;
use seismic::{kernel::StepCompletion, Charges, Element};
use std::sync::Arc;

fn read(port: Option<Port>) -> Arg {
    port.map_or(Absent, Read)
}

fn experts(
    g: &mut DraftGraph,
    w: &mut WeightPorts,
    scope: WeightScope,
    gated: bool,
) -> RecordTensors<Port> {
    let mut weight = |kind| w.weight(g, WeightRole { scope, kind });
    RecordTensors {
        gate: gated.then(|| weight(WeightKind::ExpertGate)),
        up: weight(WeightKind::ExpertUp),
        down: weight(WeightKind::ExpertDown),
    }
}

/// The host service and device consumer share these exact views of an
/// output lease. Neither can alias the next pass before completion.
pub(crate) struct Landing {
    scope: WeightScope,
    experts: u64,
    ring: Port,
    flight: Port,
    records: Port,
    slot: Port,
    epoch: Port,
    ticket: Port,
    placement: Port,
    routes: Port,
    sources: Port,
    bank_up: Port,
    tier: Option<RecordTensors<Port>>,
    staging: RecordTensors<Port>,
    record: RecordTensors<RecordTensor>,
    metadata: Port,
    landed: Port,
    capacity: u64,
}

impl Landing {
    fn new(
        g: &mut DraftGraph,
        scope: WeightScope,
        bank: BankBinding,
        stack: RecordTensors<Port>,
        m: u64,
        k: u64,
        routes: Port,
        previous: &[Landing],
    ) -> Result<Self, String> {
        let [f, h] = bank.record.up.matrix;
        let capacity = m
            .checked_mul(k)
            .ok_or("draft landing capacity overflows")?
            .min(bank.experts);
        // The graph orders every later selector after the previous landing.
        // The host writes these large planes only on that selector's signal.
        // Reuse storage across visits, keeping their tickets and routes distinct.
        let reusable = previous
            .iter()
            .rev()
            .find(|p| p.capacity == capacity && p.record == bank.record);
        let staging = reusable.map_or_else(
            || RecordTensors {
                gate: bank
                    .record
                    .gate
                    .map(|record| g.output(record.source, &[capacity, f, h])),
                up: g.output(bank.record.up.source, &[capacity, f, h]),
                down: g.output(bank.record.down.source, &[capacity, h, f]),
            },
            |p| p.staging,
        );
        Ok(Self {
            scope,
            experts: bank.experts,
            ring: g.scalar(),
            flight: g.scalar(),
            records: g.scalar(),
            slot: g.scalar(),
            epoch: g.scalar(),
            ticket: g.scalar(),
            placement: g.input(Element::i32(), &[bank.experts]),
            routes,
            sources: g.output(Element::i32(), &[m, k]),
            bank_up: stack.up,
            tier: (bank.tier > 0).then(|| RecordTensors {
                gate: stack.gate.map(|_| g.external()),
                up: g.external(),
                down: g.external(),
            }),
            staging,
            record: bank.record,
            metadata: g.output(Element::i32(), &[capacity, 2]),
            landed: g.output(Element::i32(), &[m, k]),
            capacity,
        })
    }

    fn route_args(
        &self,
        args: &mut Vec<(&'static str, Arg)>,
        bank: BankBinding,
    ) -> Result<(), String> {
        let end = u32::try_from(self.experts).map_err(|_| "expert count exceeds u32")?;
        args.extend([
            ("S", DimBinding(self.records)),
            ("TR", Dim(bank.tier)),
            ("FLIGHT", DimBinding(self.flight)),
            ("LANES", Dim(1)),
            ("L", Dim(self.capacity)),
            ("V", Dim(self.capacity)),
            ("F", Dim(bank.features())),
            ("e_start", U32(0)),
            ("e_end", U32(end)),
            ("forced_routes", Absent),
            ("placement", Read(self.placement)),
            ("file_ring", Ring(self.ring)),
            ("slot", U32Binding(self.slot)),
            ("lane", U32(0)),
            ("epoch", U64Binding(self.epoch)),
            ("sources", Write(self.sources)),
        ]);
        Ok(())
    }

    fn consume(
        &self,
        g: &mut DraftGraph,
        bank: BankBinding,
        stack: RecordTensors<Port>,
    ) -> Result<(), String> {
        let record = bank.record;
        g.call::<entries::routed_land::Entry>(
            &entries::routed_land::Spec {
                sg: record.gate.unwrap_or(record.up).source,
                su: record.up.source,
                sd: record.down.source,
                ug: record.gate.unwrap_or(record.up).resident,
                uu: record.up.resident,
                ud: record.down.resident,
                has_file_ticket: true,
                has_gate_dst: stack.gate.is_some(),
                precision: g.precision(),
            },
            &[
                ("L", Dim(self.capacity)),
                ("V", Dim(self.capacity)),
                ("TR", Dim(bank.tier)),
                ("file_ticket", RingLease(self.ticket)),
                ("gate_dst", stack.gate.map_or(Absent, Update)),
                ("up_dst", Update(stack.up)),
                ("down_dst", Update(stack.down)),
                ("sources", Update(self.sources)),
            ],
        )
    }
}

pub(crate) struct RoutedCompletion {
    flight: Option<(StepCompletion, StepRingGuard)>,
}

impl RoutedCompletion {
    fn finish(&mut self) -> Result<(), DeviceError> {
        let (step, guard) = self.flight.take().expect("active routed submission");
        let result = crate::completion::wait_steps([step]);
        guard.finish(result)
    }

    pub(crate) fn wait(mut self) -> Result<(), DeviceError> {
        self.finish()
    }
}

impl Drop for RoutedCompletion {
    fn drop(&mut self) {
        if self.flight.is_some() {
            let _ = self.finish();
        }
    }
}

/// Reserve the entire pass chain on one snapshot. The service starts only
/// after validation and immediately before the first device action can issue.
pub(crate) fn submit(
    run: &mut DraftRun,
    mut bindings: DraftBindings,
    weights: &WeightPorts,
    bank: Option<&Arc<ExpertBank>>,
    charges: &Charges,
) -> Result<RoutedCompletion, DeviceError> {
    let bank = bank.ok_or_else(|| DeviceError::Execution("streamed draft step requires an expert bank".into()))?;
    let ring = bank.stream_rings().ring(RingKind::FileLanding);
    seismic::kernel::ensure_ring_header_buffer(&ring, charges).map_err(DeviceError::Execution)?;
    let mut placements = Vec::with_capacity(weights.landings.len());
    let mut signals = Vec::with_capacity(weights.landings.len());
    for landing in &weights.landings {
        let records = bindings.tensor(landing.bank_up).extents()[0];
        let tier_limit = if let Some(tier) = landing.tier {
            let part = |kind| bank.tier_tensor(landing.scope, kind).map_err(DeviceError::Execution);
            if let Some(gate) = tier.gate {
                bindings.set(gate, part(RoutedTensor::Gate)?);
            }
            bindings.set(tier.up, part(RoutedTensor::Up)?);
            let down = part(RoutedTensor::Down)?;
            bindings.set(tier.down, down);
            Some(down.extents()[0])
        } else {
            None
        };
        bindings.set_ring(landing.ring, &ring);
        bindings.set_u64(landing.flight, ring.record_count().into());
        bindings.set_u64(landing.records, records);
        placements.push(LiveBankPlacement::new(
            bank,
            landing.scope,
            landing.experts,
            records,
            tier_limit,
            landing.placement,
        ));
        let tensor = |port| bindings.tensor(port).clone();
        let planes = FileLandingPlanes {
            staging_gate: landing.staging.gate.map(tensor),
            staging_up: tensor(landing.staging.up),
            staging_down: tensor(landing.staging.down),
            landing_meta: tensor(landing.metadata),
            landed_slots: tensor(landing.landed),
        };
        signals.push(LiveRingSignal::for_file(
            ring.clone(),
            Arc::clone(bank),
            landing.scope,
            planes,
            tensor(landing.routes),
            tensor(landing.sources),
        ));
    }
    // Placements share the upload lease with other inputs. Queue their
    // shadows with those inputs so they all use the final write generation.
    let guard = StepRingGuard::reserve(&placements, &signals, |port, bytes| {
        bindings
            .write(*port, bytes)
            .map_err(seismic::kernel::StepGraphError::DispatchFailed)
    })
    .map_err(crate::completion::step_error)?;
    let leases = weights
        .landings
        .iter()
        .enumerate()
        .map(|(index, landing)| {
            let lease = guard.lease(index);
            bindings.set_u32(landing.slot, lease.key().physical_record);
            bindings.set_u64(landing.epoch, lease.key().epoch);
            (landing.ticket, lease)
        })
        .collect::<Vec<_>>();
    match run.submit_with_leases(bindings, &leases, || guard.begin_submission()) {
        Ok(step) => Ok(RoutedCompletion { flight: Some((step, guard)) }),
        Err(error) => Err(guard.finish(Err(crate::completion::step_error(error))).unwrap_err()),
    }
}

pub(crate) fn input_basis(op: crate::operators::FeedForward<'_>) -> Option<RoutedInputBasis> {
    use crate::operators::FeedForward::*;
    match op {
        Dense(_) => None,
        Routed(r) | GeneralRouted(r) => r.input_basis,
        Parallel(branches) => branches.routed.input_basis,
    }
}

// Rotate expert inputs before the up projection and each choice's product
// before its own down projection. The shared expert is in the original basis.
fn rotate(
    g: &mut DraftGraph,
    basis: Option<RoutedInputBasis>,
    role: u32,
    input: Port,
    rows: u64,
    width: u64,
    activation: Element,
) -> Result<Port, String> {
    let Some(RoutedInputBasis::Rht256 { seed, layer }) = basis else {
        return Ok(input);
    };
    let result = g.local(activation, &[rows, width]);
    g.call::<entries::block_fwht_256::Entry>(
        &entries::block_fwht_256::Spec {
            a: activation,
            precision: g.precision(),
        },
        &[
            ("R", Dim(rows)),
            ("W", Dim(width)),
            ("input", Read(input)),
            ("seed", U64(seed)),
            ("layer", U32(layer)),
            ("role", U32(role)),
            ("block_offset", U32(0)),
            ("result", Write(result)),
        ],
    )?;
    Ok(result)
}

fn rotate_product(
    g: &mut DraftGraph,
    basis: Option<RoutedInputBasis>,
    product: Port,
    m: u64,
    k: u64,
    f: u64,
    activation: Element,
) -> Result<Port, String> {
    if basis.is_none() {
        return Ok(product);
    }
    let rows = m.checked_mul(k).ok_or("draft route count overflow")?;
    let input = g.reshape(product, &[rows, f]);
    let output = rotate(g, basis, 1, input, rows, f, activation)?;
    Ok(g.reshape(output, &[m, k, f]))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn routed(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    scope: WeightScope,
    binding: &FeedForwardProgramSlot,
    bank: Option<(BankedFeedForward, BankBinding)>,
    hidden: Port,
    m: u64,
    d: u64,
    eps: f32,
    tail_eps: f32,
    output_scale: Option<Port>,
    streams: Option<StreamResidual>,
    basis: Option<RoutedInputBasis>,
) -> Result<Port, String> {
    let bank = match bank {
        Some((slot, _)) if slot.slot() != *binding => {
            return Err("draft expert bank differs from its layer".into())
        }
        Some((_, bank)) if !bank.resident => Some(bank),
        _ => None,
    };
    match binding {
        FeedForwardProgramSlot::Routed(b) => fused(
            g, weights, scope, b, bank, hidden, m, d, eps, streams, basis,
        ),
        FeedForwardProgramSlot::GeneralRouted(b) => general(
            g,
            weights,
            scope,
            b,
            bank,
            hidden,
            m,
            d,
            eps,
            tail_eps,
            output_scale,
            streams,
            basis,
        ),
        _ => Err("expected a routed feed-forward layer".into()),
    }
}

fn zeros(g: &mut DraftGraph, m: u64, d: u64) -> Result<Port, String> {
    let count = m
        .checked_mul(d)
        .and_then(|n| n.checked_mul(4))
        .and_then(|n| usize::try_from(n).ok())
        .ok_or("draft residual storage overflow")?;
    Ok(g.constant(Element::f32(), &[m, d], vec![0; count]))
}

fn scale(
    g: &mut DraftGraph,
    w: &mut WeightPorts,
    scope: WeightScope,
    kind: WeightKind,
    extent: u64,
) -> Option<Port> {
    (extent > 0).then(|| w.scale(g, WeightRole { scope, kind }))
}

struct Choices {
    routes: Port,
    sources: Port,
    normalized: Port,
    scores: Port,
    landing: Option<Landing>,
}

impl Choices {
    #[allow(clippy::too_many_arguments)]
    fn new(
        g: &mut DraftGraph,
        w: &WeightPorts,
        scope: WeightScope,
        bank: Option<BankBinding>,
        stack: RecordTensors<Port>,
        a: Element,
        m: u64,
        h: u64,
        k: u64,
    ) -> Result<Self, String> {
        let routes = if bank.is_some() {
            g.output(Element::u32(), &[m, k])
        } else {
            g.local(Element::u32(), &[m, k])
        };
        let landing = bank
            .map(|bank| Landing::new(g, scope, bank, stack, m, k, routes, &w.landings))
            .transpose()?;
        // Resident Index<E> and ExpertSlot::Bank(e) share their bits, but
        // the slot representation also carries negative tier/absence tags.
        let sources = landing
            .as_ref()
            .map_or_else(|| g.view(routes, Element::i32(), &[m, k], 0), |l| l.sources);
        Ok(Self {
            routes,
            sources,
            normalized: g.local(a, &[m, h]),
            scores: g.local(Element::f32(), &[m, k]),
            landing,
        })
    }

    fn tier(&self) -> Option<RecordTensors<Port>> {
        self.landing.as_ref().and_then(|l| l.tier)
    }

    fn records(&self, resident: u64) -> Arg {
        self.landing
            .as_ref()
            .map_or(Dim(resident), |l| DimBinding(l.records))
    }

    #[allow(clippy::too_many_arguments)]
    fn expand(
        &self,
        g: &mut DraftGraph,
        w: &mut WeightPorts,
        scope: WeightScope,
        stack: RecordTensors<Port>,
        m: u64,
        h: u64,
        e: u64,
        k: u64,
        f: u64,
        tr: u64,
        scales: crate::ExpertScales,
        general: Option<&GeneralRoutedBinding>,
        gate_spec: Option<entries::routed_gate_up::Spec>,
        product: Port,
    ) -> Result<(), String> {
        let tier = self.tier();
        let mut args = vec![
            ("M", Dim(m)),
            ("H", Dim(h)),
            ("E", Dim(e)),
            ("R", self.records(e)),
            ("K", Dim(k)),
            ("F", Dim(f)),
            ("TR", Dim(tr)),
            ("normalized", Read(self.normalized)),
            ("routes", Read(self.routes)),
            ("sources", Read(self.sources)),
            ("expert_up", Read(stack.up)),
            ("tier_up", read(tier.map(|t| t.up))),
            (
                "up_scale",
                read(scale(g, w, scope, WeightKind::ExpertUp, scales.up)),
            ),
            ("product", Write(product)),
        ];
        match (stack.gate, gate_spec) {
            (Some(gate), Some(spec)) => {
                args.extend([
                    ("expert_gate", Read(gate)),
                    ("tier_gate", read(tier.and_then(|t| t.gate))),
                    (
                        "gate_scale",
                        read(scale(g, w, scope, WeightKind::ExpertGate, scales.gate)),
                    ),
                ]);
                g.call::<entries::routed_gate_up::Entry>(&spec, &args)
            }
            (None, None) => {
                let spec = ops::routed_up_spec(
                    general.expect("up-only experts have a general binding"),
                    tier.is_some(),
                    g.precision(),
                );
                g.call::<entries::routed_up::Entry>(&spec, &args)
            }
            _ => unreachable!("expert gate and expansion spec must agree"),
        }
    }

    fn finish(self, w: &mut WeightPorts) {
        if let Some(landing) = self.landing {
            w.landings.push(landing);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fused(
    g: &mut DraftGraph,
    w: &mut WeightPorts,
    scope: WeightScope,
    b: &RoutedBinding,
    bank: Option<BankBinding>,
    hidden: Port,
    m: u64,
    d: u64,
    eps: f32,
    streams: Option<StreamResidual>,
    basis: Option<RoutedInputBasis>,
) -> Result<Port, String> {
    let role = |kind| WeightRole { scope, kind };
    let (e, k, f, s) = (b.experts, b.selected, b.features, b.shared);
    let norm = streams
        .is_none()
        .then(|| w.weight(g, role(WeightKind::InputNorm)));
    let stack = experts(g, w, scope, true);
    let mut choices = Choices::new(g, w, scope, bank, stack, b.activation, m, d, k)?;
    let coefficient = g.local(Element::f32(), &[m]);
    let mut args = vec![
        ("M", Dim(m)),
        ("H", Dim(d)),
        ("E", Dim(e)),
        ("residual", Read(hidden)),
        ("norm", read(norm)),
        ("router", Read(w.weight(g, role(WeightKind::Router)))),
        (
            "shared_router",
            Read(w.weight(g, role(WeightKind::SharedRouter))),
        ),
        (
            "expert_scale",
            read(scale(g, w, scope, WeightKind::ExpertDown, b.scales.down)),
        ),
        ("eps", F32(eps)),
        ("normalized", Write(choices.normalized)),
        ("routes", Write(choices.routes)),
        ("scores", Write(choices.scores)),
        ("coefficient", Write(coefficient)),
    ];
    let product = g.local(b.activation, &[m, k, f]);
    if let Some(bank) = bank {
        let landing = choices.landing.as_ref().expect("streamed choices");
        landing.route_args(&mut args, bank)?;
        let mut spec = ops::routed_route_streamed_spec(b, norm.is_some(), g.precision());
        spec.sg = bank.record.gate.unwrap_or(bank.record.up).source;
        spec.su = bank.record.up.source;
        spec.sd = bank.record.down.source;
        g.call::<entries::routed_route_streamed::Entry>(&spec, &args)?;
    } else {
        g.call::<entries::routed_route::Entry>(
            &ops::routed_route_spec(b, norm.is_some(), g.precision()),
            &args,
        )?;
    }
    let tr = bank.map_or(0, |b| b.tier);
    let shared = if bank.is_some() || basis.is_some() {
        let shared = DenseBinding {
            features: s,
            norm: b.norm,
            gate: Some(b.shared_gate),
            up: b.shared_up,
            down: b.shared_down,
            activation: b.activation,
            function: 0,
            limit: None,
            tail: SublayerTail::Residual,
            scales: DenseScales::default(),
        };
        let (shared, _) = attention::dense_product(
            g,
            w,
            scope,
            attention::DenseWeights::Shared,
            &shared,
            norm,
            hidden,
            m,
            d,
            eps,
            [None; 2],
        )?;
        choices.normalized = rotate(g, basis, 0, choices.normalized, m, d, b.activation)?;
        if let Some(bank) = bank {
            choices
                .landing
                .as_ref()
                .expect("streamed choices")
                .consume(g, bank, stack)?;
        }
        let spec = entries::routed_gate_up::Spec {
            act: entries::routed_gate_up::GluActivation::Silu,
            glu_limit: None,
            gate_cap: None,
            up_cap: None,
            a: b.activation,
            egw: b.expert_gate,
            euw: b.expert_up,
            has_tier_gate: tr > 0,
            has_tier_up: tr > 0,
            has_gate_scale: b.scales.gate > 0,
            has_up_scale: b.scales.up > 0,
            precision: g.precision(),
        };
        choices.expand(
            g,
            w,
            scope,
            stack,
            m,
            d,
            e,
            k,
            f,
            tr,
            b.scales,
            None,
            Some(spec),
            product,
        )?;
        shared
    } else {
        let shared = g.local(b.activation, &[m, s]);
        let args = [
            ("M", Dim(m)),
            ("H", Dim(d)),
            ("E", Dim(e)),
            ("K", Dim(k)),
            ("F", Dim(f)),
            ("S", Dim(s)),
            ("normalized", Read(choices.normalized)),
            ("routes", Read(choices.routes)),
            ("expert_gate", Read(stack.gate.expect("gated experts"))),
            ("expert_up", Read(stack.up)),
            (
                "shared_gate",
                Read(w.weight(g, role(WeightKind::SharedGate))),
            ),
            ("shared_up", Read(w.weight(g, role(WeightKind::SharedUp)))),
            (
                "gate_scale",
                read(scale(g, w, scope, WeightKind::ExpertGate, b.scales.gate)),
            ),
            (
                "up_scale",
                read(scale(g, w, scope, WeightKind::ExpertUp, b.scales.up)),
            ),
            ("expert_product", Write(product)),
            ("shared_product", Write(shared)),
        ];
        g.call::<entries::routed_expand::Entry>(&ops::routed_expand_spec(b, g.precision()), &args)?;
        shared
    };
    let (sn, residual, inject) = match streams {
        Some(streams) if streams.comb.is_none() => {
            (streams.count, streams.streams, Some(streams.inject))
        }
        Some(_) => {
            let empty = zeros(g, m, d)?;
            (1, g.reshape(empty, &[m, 1, d]), None)
        }
        None => (1, g.reshape(hidden, &[m, 1, d]), None),
    };
    let out = g.local(Element::f32(), &[m, sn, d]);
    let shared_down = w.weight(g, role(WeightKind::SharedDown));
    let product = rotate_product(g, basis, product, m, k, f, b.activation)?;
    g.call::<entries::routed_output::Entry>(
        &ops::routed_output_spec(
            b.activation,
            b.expert_down,
            b.shared_down,
            inject.is_some(),
            tr > 0,
            g.precision(),
        ),
        &[
            ("M", Dim(m)),
            ("H", Dim(d)),
            ("SN", Dim(sn)),
            ("E", choices.records(e)),
            ("K", Dim(k)),
            ("F", Dim(f)),
            ("S", Dim(s)),
            ("TR", Dim(tr)),
            ("residual", Read(residual)),
            ("inject", read(inject)),
            ("expert_product", Read(product)),
            ("shared_product", Read(shared)),
            ("sources", Read(choices.sources)),
            ("scores", Read(choices.scores)),
            ("coefficient", Read(coefficient)),
            ("expert_down", Read(stack.down)),
            ("tier_down", read(choices.tier().map(|t| t.down))),
            ("shared_down", Read(shared_down)),
            ("out", Write(out)),
        ],
    )?;
    choices.finish(w);
    match streams {
        Some(streams) if streams.comb.is_some() => {
            let projected = g.reshape(out, &[m, d]);
            attention::stream_join(g, streams, projected, m, d)
        }
        Some(_) => Ok(out),
        None => Ok(g.reshape(out, &[m, d])),
    }
}

/// A shared expert is not a top-k choice. It joins the residual once, with
/// its own optional RMS normalisation, independently of the selected paths.
#[allow(clippy::too_many_arguments)]
fn shared_base(
    g: &mut DraftGraph,
    w: &mut WeightPorts,
    scope: WeightScope,
    b: &GeneralRoutedBinding,
    base: Port,
    norm: Option<Port>,
    hidden: Port,
    m: u64,
    d: u64,
    eps: f32,
) -> Result<Port, String> {
    let Some((gate, up, down)) = b.shared else {
        return Ok(base);
    };
    let (features, exp) = b.shape.shared.expect("shared expert has a shape");
    let shared = DenseBinding {
        features,
        norm: b.norm,
        gate,
        up,
        down,
        activation: b.activation,
        function: exp.activation,
        limit: exp.limit,
        tail: SublayerTail::Residual,
        scales: b.scales.shared,
    };
    let (product, rows) = attention::dense_product(
        g,
        w,
        scope,
        attention::DenseWeights::Shared,
        &shared,
        norm,
        hidden,
        m,
        d,
        eps,
        [None; 2],
    )?;
    let weight = w.weight(
        g,
        WeightRole {
            scope,
            kind: WeightKind::SharedDown,
        },
    );
    let down_scale = scale(g, w, scope, WeightKind::SharedDown, shared.scales.down);
    let Some(nw) = b.shared_output_norm else {
        return attention::dense_output(
            g,
            base,
            product,
            rows,
            weight,
            down_scale,
            None,
            m,
            d,
            features,
            b.activation,
            down,
            None,
        );
    };
    let projected = attention::project(
        g,
        product,
        weight,
        down_scale,
        m,
        1,
        features,
        d,
        b.activation,
        down,
        Element::f32(),
    )?;
    let norm = w.weight(
        g,
        WeightRole {
            scope,
            kind: WeightKind::SharedOutputNorm,
        },
    );
    let out = g.local(Element::f32(), &[m, d]);
    let epsilon = f32::from_bits(
        b.shape
            .shared_output_norm_epsilon
            .expect("shared norm has an epsilon"),
    );
    g.call::<entries::post_norm_residual::Entry>(
        &ops::post_norm_residual_spec(nw, g.precision()),
        &[
            ("M", Dim(m)),
            ("O", Dim(m)),
            ("D", Dim(d)),
            ("residual", Read(base)),
            ("projected", Read(projected)),
            ("norm", Read(norm)),
            ("out_rows", Read(rows)),
            ("eps", F32(epsilon)),
            ("scale", F32(1.)),
            ("out", Write(out)),
        ],
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn general(
    g: &mut DraftGraph,
    w: &mut WeightPorts,
    scope: WeightScope,
    b: &GeneralRoutedBinding,
    bank: Option<BankBinding>,
    hidden: Port,
    m: u64,
    d: u64,
    eps: f32,
    tail_eps: f32,
    output_scale: Option<Port>,
    streams: Option<StreamResidual>,
    basis: Option<RoutedInputBasis>,
) -> Result<Port, String> {
    let shape = b.shape;
    let (e, k, f, h) = (
        shape.experts,
        shape.selected,
        shape.intermediate,
        shape.expert_hidden,
    );
    if shape.input_basis != basis.is_some() {
        return Err("expert input basis and routed shape differ".into());
    }
    let role = |kind| WeightRole { scope, kind };
    let stack = experts(g, w, scope, b.expert_gate.is_some());
    let mut choices = Choices::new(g, w, scope, bank, stack, b.activation, m, d, k)?;
    let norm = (!b.plain_input).then(|| w.weight(g, role(WeightKind::InputNorm)));
    let router_norm = if shape.router_norm {
        Some(w.weight(g, role(WeightKind::RouterInputNorm)))
    } else {
        norm
    };
    let bias = shape
        .bias
        .then(|| w.weight(g, role(WeightKind::RouterSelectionBias)));
    let expert_scale = if shape.expert_scale {
        Some(w.weight(g, role(WeightKind::ExpertScale)))
    } else {
        scale(g, w, scope, WeightKind::ExpertDown, b.scales.experts.down)
    };
    let mut args = vec![
        ("M", Dim(m)),
        ("H", Dim(d)),
        ("E", Dim(e)),
        ("residual", Read(hidden)),
        ("norm", read(norm)),
        ("router_norm", read(router_norm)),
        ("router", Read(w.weight(g, role(WeightKind::Router)))),
        ("bias", read(bias)),
        ("expert_scale", read(expert_scale)),
        ("eps", F32(eps)),
        ("norm_eps", F32(f32::from_bits(shape.normalization_epsilon))),
        ("scale", F32(f32::from_bits(shape.scale))),
        ("normalized", Write(choices.normalized)),
        ("routes", Write(choices.routes)),
        ("weights", Write(choices.scores)),
    ];
    if let Some(bank) = bank {
        choices
            .landing
            .as_ref()
            .expect("streamed choices")
            .route_args(&mut args, bank)?;
        args.push(("EH", Dim(h)));
        let mut spec = ops::routed_select_streamed_spec(b, g.precision());
        spec.sg = bank.record.gate.unwrap_or(bank.record.up).source;
        spec.su = bank.record.up.source;
        spec.sd = bank.record.down.source;
        g.call::<entries::routed_select_streamed::Entry>(&spec, &args)?;
    } else {
        g.call::<entries::routed_select::Entry>(&ops::routed_select_spec(b, g.precision()), &args)?;
    }

    // Keep the landing window open across all work independent of the
    // selected stack. Only the expert path projects into latent space.
    if let Some((down, _)) = b.latent {
        let weight = w.weight(g, role(WeightKind::LatentDown));
        let down_scale = scale(g, w, scope, WeightKind::LatentDown, b.scales.latent.0);
        choices.normalized = attention::project(
            g,
            choices.normalized,
            weight,
            down_scale,
            m,
            1,
            d,
            h,
            b.activation,
            down,
            b.activation,
        )?;
    }
    choices.normalized = rotate(g, basis, 0, choices.normalized, m, h, b.activation)?;
    let base = if b.tail == SublayerTail::Residual && streams.is_none() {
        hidden
    } else {
        zeros(g, m, d)?
    };
    let base = shared_base(g, w, scope, b, base, norm, hidden, m, d, eps)?;
    if let Some(bank) = bank {
        choices
            .landing
            .as_ref()
            .expect("streamed choices")
            .consume(g, bank, stack)?;
    }
    let tr = bank.map_or(0, |b| b.tier);
    let product = g.local(b.activation, &[m, k, f]);
    let gate_spec = b
        .expert_gate
        .map(|_| ops::routed_gate_up_spec(b, tr > 0, g.precision()));
    choices.expand(
        g,
        w,
        scope,
        stack,
        m,
        h,
        e,
        k,
        f,
        tr,
        b.scales.experts,
        Some(b),
        gate_spec,
        product,
    )?;
    let product = rotate_product(g, basis, product, m, k, f, b.activation)?;

    let (onto, residual) = if b.latent.is_some() {
        (zeros(g, m, h)?, b.activation)
    } else {
        (base, Element::f32())
    };
    let out = g.local(residual, &[m, h]);
    let mut args = vec![
        ("M", Dim(m)),
        ("H", Dim(h)),
        ("E", choices.records(e)),
        ("K", Dim(k)),
        ("F", Dim(f)),
        ("TR", Dim(tr)),
        ("product", Read(product)),
        ("sources", Read(choices.sources)),
        ("expert_down", Read(stack.down)),
        ("tier_down", read(choices.tier().map(|t| t.down))),
    ];
    if let Some(nw) = b.expert_output_norm {
        // Normalize each projected expert before the weighted reduction.
        let published = g.local(b.activation, &[m, k, h]);
        args.extend([
            ("initial_sources", Read(choices.sources)),
            ("published", Write(published)),
        ]);
        let pass = entries::routed_down_project::DecodePass::Full;
        g.call::<entries::routed_down_project::Entry>(
            &ops::routed_down_project_spec(b, pass, tr > 0, g.precision()),
            &args,
        )?;
        let norm = w.weight(g, role(WeightKind::ExpertOutputNorm));
        let epsilon = f32::from_bits(
            shape
                .expert_output_norm_epsilon
                .expect("expert norm has an epsilon"),
        );
        g.call::<entries::routed_down_norm_combine::Entry>(
            &ops::routed_down_norm_combine_spec(b, residual, nw, g.precision()),
            &[
                ("M", Dim(m)),
                ("H", Dim(h)),
                ("K", Dim(k)),
                ("E", Dim(e)),
                ("S", choices.records(e)),
                ("TR", Dim(tr)),
                ("base", Read(onto)),
                ("published", Read(published)),
                ("routes", Read(choices.routes)),
                ("sources", Read(choices.sources)),
                ("weights", Read(choices.scores)),
                ("norm", Read(norm)),
                ("eps", F32(epsilon)),
                ("out", Write(out)),
            ],
        )?;
    } else {
        args.extend([
            ("base", Read(onto)),
            ("weights", Read(choices.scores)),
            ("out", Write(out)),
        ]);
        g.call::<entries::routed_down::Entry>(
            &ops::routed_down_spec(b, residual, tr > 0, g.precision()),
            &args,
        )?;
    }
    choices.finish(w);
    let projected = if let Some((_, up)) = b.latent {
        let weight = w.weight(g, role(WeightKind::LatentUp));
        let up_scale = scale(g, w, scope, WeightKind::LatentUp, b.scales.latent.1);
        let rows = attention::identity(g, m);
        attention::dense_output(
            g,
            base,
            out,
            rows,
            weight,
            up_scale,
            None,
            m,
            d,
            h,
            b.activation,
            up,
            None,
        )?
    } else {
        out
    };
    if let Some(streams) = streams {
        attention::stream_join(g, streams, projected, m, d)
    } else if b.tail == SublayerTail::Residual {
        Ok(projected)
    } else {
        attention::residual_tail(
            g,
            w,
            scope,
            b.tail,
            hidden,
            projected,
            m,
            d,
            tail_eps,
            output_scale,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::{Placer, RegionWords};
    use crate::programs::graph::draft::DraftCensus;
    use magnitude_family_contracts::SublayerIndex;
    use seismic::PrecisionContract;

    #[test]
    fn streamed_visits_share_staging_but_own_independent_signals() {
        let a = Element::f16();
        let mut census = DraftCensus::new(PrecisionContract::Exact);
        let mut g = DraftGraph::new(&mut census);
        let mut weights = WeightPorts::default();
        let mut x = g.input(Element::f32(), &[1, 256]);
        let op = FeedForwardProgramSlot::Routed(RoutedBinding {
            hidden: 256,
            experts: 32,
            local_experts: 32,
            selected: 2,
            features: 128,
            shared: 256,
            normalize_selected: true,
            norm: a,
            router: a,
            expert_gate: a,
            expert_up: a,
            expert_down: a,
            shared_gate: a,
            shared_up: a,
            shared_down: a,
            activation: a,
            scales: Default::default(),
        });
        let up = RecordTensor {
            source: a,
            resident: a,
            matrix: [128, 256],
        };
        let down = RecordTensor {
            source: a,
            resident: a,
            matrix: [256, 128],
        };
        let bank = BankBinding {
            record: RecordTensors {
                gate: Some(up),
                up,
                down,
            },
            records: 4,
            experts: 32,
            selected: 2,
            staging: 2,
            round_records: 2,
            widest: 32,
            window_slots: 1,
            window_rounds: 1,
            conveyor: 2,
            cpu_site: false,
            tier: 8,
            resident: false,
            placer: Placer::Tier,
            words: RegionWords {
                choices: 2,
                rounds: 1,
                flight: 2,
                sites: 1,
            },
        };
        for block in 0..2 {
            let scope = WeightScope::DraftSublayer(SublayerIndex { block, sublayer: 1 });
            x = routed(
                &mut g,
                &mut weights,
                scope,
                &op,
                Some((op.banked().unwrap(), bank)),
                x,
                1,
                256,
                1e-6,
                1e-6,
                None,
                None,
                None,
            )
            .unwrap();
        }
        let storage = g.storage().unwrap();
        let [first, second] = weights.landings.as_slice() else {
            panic!("one lease per visit")
        };
        assert_eq!(first.staging, second.staging);
        assert_ne!(first.ticket, second.ticket);
        assert_ne!(first.routes, second.routes);
        assert_ne!(first.placement, second.placement);
        let stage_bytes: u64 = 2 * 3 * 128 * 256 * 2;
        assert!((stage_bytes..2 * stage_bytes).contains(&storage.output));
        let expected = [
            "routed_route_streamed",
            "dense_expand",
            "routed_land",
            "routed_gate_up",
            "routed_output",
        ];
        let calls: Vec<_> = census.calls.iter().map(|(op, _)| op.entry()).collect();
        assert_eq!(calls, expected.repeat(2));
    }

    #[test]
    fn plain_latent_input_rotates_only_the_expert_path_before_each_projection() {
        let f = Element::f32();
        let expansion = crate::Expansion {
            gated: false,
            activation: 1,
            limit: None,
        };
        let shape = crate::GeneralRoutedShape {
            hidden: 512,
            experts: 8,
            local_experts: 8,
            selected: 2,
            intermediate: 256,
            expert_hidden: 256,
            latent: true,
            experts_expansion: expansion,
            shared: Some((256, expansion)),
            score: 0,
            normalization: 1,
            normalization_epsilon: 0,
            scale: 1f32.to_bits(),
            bias: false,
            media_bias: false,
            expert_scale: false,
            router_norm: false,
            shared_output_norm_epsilon: None,
            expert_output_norm_epsilon: Some(1e-5f32.to_bits()),
            input_basis: true,
        };
        let op = FeedForwardProgramSlot::GeneralRouted(GeneralRoutedBinding {
            shape,
            norm: f,
            plain_input: true,
            router_norm: f,
            router: f,
            expert_gate: None,
            expert_up: f,
            expert_down: f,
            latent: Some((f, f)),
            shared: Some((None, f, f)),
            shared_output_norm: None,
            expert_output_norm: Some(f),
            tail: SublayerTail::Residual,
            activation: f,
            scales: Default::default(),
        });
        for sinkhorn in [false, true] {
            let mut census = DraftCensus::new(PrecisionContract::Exact);
            let mut g = DraftGraph::new(&mut census);
            let mut weights = WeightPorts::default();
            let input = g.input(f, &[1, 512]);
            let carry = StreamResidual {
                streams: g.input(f, &[1, 2, 512]),
                count: 2,
                inject: g.input(f, &[1, 2]),
                comb: sinkhorn.then(|| g.input(f, &[1, 2, 2])),
            };
            routed(
                &mut g,
                &mut weights,
                WeightScope::Draft,
                &op,
                None,
                input,
                1,
                512,
                1e-5,
                1e-5,
                None,
                Some(carry),
                Some(RoutedInputBasis::Rht256 {
                    seed: 123,
                    layer: 7,
                }),
            )
            .unwrap();
            assert_eq!(g.storage().unwrap().output, 0);
            assert!(weights.landings.is_empty());
            let calls: Vec<_> = census.calls.iter().map(|(op, _)| op.entry()).collect();
            assert_eq!(
                calls,
                [
                    "routed_select",
                    "project_rows",
                    "block_fwht_256",
                    "dense_up",
                    "dense_output",
                    "routed_up",
                    "block_fwht_256",
                    "routed_down_project",
                    "routed_down_norm_combine",
                    "dense_output",
                    "stream_join"
                ]
            );
            let ports = &census.calls[0].0.bindings().optional_ports;
            assert_eq!(ports.get("norm"), Some(&false));
            assert_eq!(ports.get("router_norm"), Some(&false));
            assert_eq!(
                census.calls[3].0.bindings().optional_ports.get("norm"),
                Some(&false)
            );
            assert_eq!(
                census
                    .calls
                    .last()
                    .unwrap()
                    .0
                    .bindings()
                    .optional_ports
                    .get("comb"),
                Some(&sinkhorn)
            );
        }
    }
}
