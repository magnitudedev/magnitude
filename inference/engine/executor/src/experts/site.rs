//! The CPU site:
//! a streamed decode layer's misses the route assigned to the CPU, each
//! computed whole on the host's cores from its tier record, in the device's
//! resident form where the host addresses it.
//!
//! The GPU releases the shared choices, scores and input rows through a
//! typed site ring. Its service acquires the epoch, validates the choices
//! and queues work on the bank's existing workers. Each tier record is
//! projected once over all rows that name it. The last worker hands the
//! completed output back to the service for release publication. Host-only
//! measurement and admission use the same work scheduler with local inputs.
//!
//! - **Stages.** Every share of a record is fixed by the record and the
//!   pool's size alone, never by the request around it ([`expands`],
//!   [`share`]), and a worker claims its own share first. Seismic plans
//!   execute on these same workers over leased CPU record views. Gather
//!   and optional rotation precede expansion. Each split expansion joins
//!   its partials in share order before activation. The down projection
//!   contributes in expert order, after optional per-expert RMSNorm.
//!   Only F32 activations cross the worker boundaries.
//! - **Admission.** The arithmetic is admitted at the bank's qualification
//!   against the reference, f32 math over the stored weights
//!   (`admission`).

const FAILED: u64 = 1 << 63;
use super::source::Records;
use magnitude_family_contracts::{ActivationFunction, GluLimit};
use seismic::cpu::quant;
use seismic::cpu::{Weights, math};
use seismic::rht;
use std::cell::UnsafeCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

mod admission;
mod bank;
mod measure;
mod ring;
mod program;
pub(crate) use ring::CpuSiteJob;
pub(super) use ring::SiteCompletion;

use super::{ComputeThreads, Machine, measure_site};
pub(crate) use admission::admit_site;
pub(crate) use bank::{BankSite, SiteForm, assess_sites, site_lines};
pub(crate) use measure::measure_cpu_site;

/// The tier's records of one routed tensor of a group, read by the site in
/// place: its records (`source::Records`), each `[rows, columns]` in the
/// bank's resident form, as the CPU's components read it on this host's
/// instruction tier (`Element::cpu_operand`, resolved once: a registry
/// lookup, which no request repeats).
#[derive(Clone)]
pub(crate) struct SiteRecords {
    pub records: Records,
    pub rows: usize,
    pub columns: usize,
    element: seismic::Element,
    operand: seismic::cpu::WeightOperand,
}

// SAFETY: the records are host memory the bank holds for the load's life,
// which the site only reads while a request that names them is served.
unsafe impl Sync for SiteRecords {}

pub(crate) fn supported(form: &crate::assessment::CpuForm) -> bool {
    crate::operators::routed::supports_cpu_site(
        false,
        form.input_basis,
        form.expert_output_norm.is_some(),
        false,
    ) && seismic::cpu::Tier::detected().is_some_and(|tier| {
        form.record
            .iter()
            .all(|(_, record)| record.resident.cpu_operand(tier).is_some())
    })
}

impl SiteRecords {
    /// `records`, each `[rows, columns]` of `element`; an error where this
    /// host's CPU reads no rows of it.
    pub(crate) fn new(
        records: Records,
        rows: usize,
        columns: usize,
        element: seismic::Element,
    ) -> Result<Self, String> {
        let tier =
            seismic::cpu::Tier::detected().ok_or("no CPU instruction tier serves the site")?;
        let operand = element
            .cpu_operand(tier)
            .ok_or_else(|| format!("the CPU reads no {} rows", element.name()))?;
        let canonical = element
            .canonical_byte_len(&[rows as u64, columns as u64])
            .map_err(|e| e.to_string())?;
        if canonical > records.bytes() {
            return Err(format!(
                "CPU site record holds {} bytes for {canonical} bytes of weights",
                records.bytes()
            ));
        }
        Ok(Self {
            records,
            rows,
            columns,
            element,
            operand,
        })
    }

    pub(crate) fn count(&self) -> usize {
        self.records.count() as usize
    }

    fn weights(&self, record: usize) -> HeldWeights {
        assert!(
            record < self.count(),
            "a site entry names tier record {record} of {}",
            self.count()
        );
        self.records.hold(record as u64)
    }

    /// Record `record`'s values, `[rows, columns]` in row order, as the
    /// CPU's components decode them: exactly the registry's decode of every
    /// element a row conversion writes (`seismic-native-cpu`'s
    /// `every_row_conversion_decodes_as_the_registry`). Read while nothing
    /// writes the record.
    pub(crate) fn values(&self, record: usize) -> Vec<f32> {
        let hold = self.weights(record);
        // SAFETY: qualification holds this complete, immutable record until
        // its independent decoded reference has been read.
        let weights = unsafe {
            Weights::from_tensor(
                hold.as_ptr(),
                &[self.rows as u64, self.columns as u64],
                &[self.columns as u64, 1],
                self.operand,
            )
        };
        let mut values = vec![0.0; self.rows * self.columns];
        for (row, out) in values.chunks_exact_mut(self.columns).enumerate() {
            weights.decode_row(row, out);
        }
        values
    }
}

/// A layer's tier tensors as the site reads them: its group's records of
/// gate (where gated), up and down, which a resize of the tier re-addresses
/// between flights ([`Site::address`]).
#[derive(Clone)]
pub(crate) struct SiteTensors {
    pub gate: Option<SiteRecords>,
    pub up: SiteRecords,
    pub down: SiteRecords,
}

impl SiteTensors {
    fn address(&mut self, views: &[Records], displaced: &mut Vec<Records>) {
        let tensors = self.gate.iter_mut().chain([&mut self.up, &mut self.down]);
        for (tensor, records) in tensors.zip(views) {
            displaced.push(std::mem::replace(&mut tensor.records, records.clone()));
        }
    }
}

/// A layer's per-expert second-level scales (NVFP4 `.scale`) of its gate
/// and its up, each where its stack has one (none: the stack is unscaled,
/// as the device's `gate_scale`/`up_scale` of extent 0), indexed by an
/// entry's expert (`REQUEST_EXPERT`): one a layer's expert, which
/// [`SiteLayer::over`] admits.
#[derive(Clone)]
pub(crate) struct SiteScales {
    pub gate: Option<Arc<[f32]>>,
    pub up: Option<Arc<[f32]>>,
    /// Per-expert output RMSNorm weights `[E, H]` as F32, present iff
    /// [`SiteShape::expert_output_norm`] is `Some`.
    pub output_norm: Option<Arc<[f32]>>,
}

impl SiteScales {
    /// The gate's and the up's scale of `expert`, a layer's expert.
    fn of(&self, expert: usize) -> (f32, f32) {
        let scale = |scales: &Option<Arc<[f32]>>| scales.as_ref().map_or(1.0, |scales| scales[expert]);
        (scale(&self.gate), scale(&self.up))
    }
}

/// A layer's site extents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SiteShape {
    /// Concurrent requests the worker pool can process for this layer.
    flight: usize,
    /// Rows a slot, `VERIFY_ROWS`.
    pub rows: usize,
    /// Choices a row, `K`: a request holds at most `rows * choices` entries.
    pub choices: usize,
    /// The layer's experts, `E`: what an entry's expert names.
    pub experts: usize,
    pub hidden: usize,
    pub features: usize,
    /// The activation of the gate, or of the up projection for a plain expert.
    pub function: ActivationFunction,
    /// The gate and up projections' bound, if any.
    pub limit: Option<GluLimit>,
    /// Per-expert output RMSNorm epsilon as F32 bits, when present.
    pub expert_output_norm: Option<u32>,
    /// Online `rht256` input-basis rotation `(seed, layer)`, when present.
    pub input_basis: Option<(u64, u32)>,
}

impl SiteShape {
    /// The extents of a site of form `form`, with per-layer `input_basis`
    /// `(seed, layer)` parameters matching `form.input_basis`.
    pub(crate) fn of(
        form: &crate::assessment::CpuForm,
        input_basis: Option<(u64, u32)>,
    ) -> Result<Self, String> {
        if form.input_basis != input_basis.is_some() {
            return Err("site form input_basis disagrees with layer input_basis".to_owned());
        }
        let to = |value: u64| usize::try_from(value).map_err(|_| "site extents exceed the host".to_owned());
        let flight = to(form.flight)?;
        let hidden = to(form.record.down.matrix[0])?;
        let features = to(form.record.up.matrix[0])?;
        if flight == 0 { return Err("site requires at least one worker cell".into()); }
        if form.input_basis && !(hidden.is_multiple_of(rht::BLOCK_SIZE) && features.is_multiple_of(rht::BLOCK_SIZE)) {
            return Err(format!("rotated CPU site requires whole RHT blocks, got H={hidden}, F={features}"));
        }
        Ok(Self {
            flight,
            rows: to(magnitude_kernels::entries::constants::VERIFY_ROWS)?,
            choices: to(form.choices)?,
            experts: to(form.experts)?,
            hidden,
            features,
            function: site_activation(form.function, form.limit)?,
            limit: form.limit,
            expert_output_norm: form.expert_output_norm,
            input_basis,
        })
    }

    /// Its slots, `FLIGHT`.
    pub(crate) fn flight(&self) -> usize {
        self.flight
    }

    /// The slot step `step` requests in: `step` mod the flight.
    pub(crate) fn slot(&self, step: u64) -> usize {
        (step % self.flight as u64) as usize
    }
}

/// Decode the measured CPU form once, before the workers receive a request.
fn site_activation(code: i32, limit: Option<GluLimit>) -> Result<ActivationFunction, String> {
    match (code, limit) {
        (0, _) => Ok(ActivationFunction::Silu),
        (_, Some(GluLimit::Softcap { .. })) => Err("SITU requires SiLU".to_owned()),
        (1, _) => Ok(ActivationFunction::GeluTanh),
        (2, _) => Ok(ActivationFunction::ReluSquared),
        _ => Err(format!("invalid expert activation {code} with limit {limit:?}")),
    }
}

/// The CPU site keeps its activation operands and products in f32.
#[inline]
fn activate(function: ActivationFunction, x: f32) -> f32 {
    match function {
        ActivationFunction::Silu => math::silu(x),
        ActivationFunction::GeluTanh => {
            // Match the Seismic expression even in the negative tail where
            // adding one to tanh(u) rounds to zero.
            let u = 0.797_884_6 * (x + 0.044715 * (x * x * x));
            x / (1.0 + (-2.0 * u).exp())
        }
        ActivationFunction::ReluSquared => {
            let r = x.max(0.0);
            r * r
        }
    }
}

/// Prepare the two F32 softcaps once. SITU takes the sigmoid of the original gate.
#[inline]
fn gated(function: ActivationFunction, limit: Option<GluLimit>) -> impl Fn(f32, f32) -> f32 + Copy {
    let caps = GluLimit::softcap_words(limit)
        .map(|(g, u)| (f32::from_bits(g as u32), f32::from_bits(u as u32)));
    move |gate, up| {
        if let Some((gate_cap, up_cap)) = caps {
            let cap = |x: f32, c: f32| c * (x / c).tanh();
            cap(gate, gate_cap) * math::sigmoid(gate) * cap(up, up_cap)
        } else if let Some(GluLimit::Clamp(bound)) = limit {
            let bound = f64::from(bound) as f32;
            // A comparison, unlike min(), preserves a NaN gate.
            let gate = if gate > bound { bound } else { gate };
            activate(function, gate) * up.clamp(-bound, bound)
        } else {
            activate(function, gate) * up
        }
    }
}

/// F32 values of a host-shared tensor the site reads or writes in place.
struct Floats(seismic::Tensor);

impl Floats {
    fn new(tensor: seismic::Tensor, len: usize) -> Result<Self, String> {
        tensor.shared_address().ok_or("site storage the host does not address")?;
        if tensor.byte_len() < (len * 4) as u64 {
            return Err(format!("site storage of {} bytes for {len} values", tensor.byte_len()));
        }
        Ok(Self(tensor))
    }

    fn as_ptr(&self) -> *mut f32 {
        self.0.shared_address().expect("host-addressed since it was made").as_ptr().cast()
    }

    /// Read a completed plane with the registry's NaN canonicalization.
    unsafe fn read_out(from: *const f32, len: usize) -> Vec<f32> {
        let mut values = unsafe { std::slice::from_raw_parts(from, len) }.to_vec();
        // SAFETY: `f32` values are initialized 4-byte elements.
        let bytes = unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), values.len() * 4) };
        seismic::Element::f32().canonicalize_in_place(bytes);
        values
    }
}

/// Measurements supply the same task planes as the graph. A serving
/// layer owns no separate input, output or device request storage.
struct SampleSlot {
    rows: Floats,
    output: Floats,
    reply: Arc<ring::Reply>,
}

pub(crate) struct SiteLayer {
    device: seismic::Device,
    inbox: ring::Inbox,
    samples: Vec<SampleSlot>,
    #[cfg(test)]
    answers: Mutex<Vec<Option<(u64, Answered)>>>,
    layer: usize,
    /// Its group (the bank's index), whose tier records it reads.
    group: usize,
    /// Its tier tensors, re-addressed only between flights.
    tensors: RwLock<SiteTensors>,
    scales: SiteScales,
    pub shape: SiteShape,
}

impl SiteLayer {
    pub(crate) fn over(
        device: seismic::Device,
        layer: usize,
        group: usize,
        tensors: SiteTensors,
        scales: SiteScales,
        shape: SiteShape,
    ) -> Result<Self, String> {
        for (stack, scales) in [("gate", &scales.gate), ("up", &scales.up)] {
            if let Some(scales) = scales.as_ref().filter(|scales| scales.len() != shape.experts) {
                return Err(format!("{} {stack} scales of a layer of {} experts", scales.len(), shape.experts));
            }
        }
        match (shape.expert_output_norm, &scales.output_norm) {
            (Some(_), Some(weights)) => {
                let expected = shape.experts * shape.hidden;
                if weights.len() != expected {
                    return Err(format!(
                        "{} output_norm weights of a layer of {} experts x {} hidden",
                        weights.len(),
                        shape.experts,
                        shape.hidden
                    ));
                }
            }
            (None, None) => {}
            (Some(_), None) => return Err("site shape has expert_output_norm without weights".to_owned()),
            (None, Some(_)) => return Err("site has output_norm weights without expert_output_norm epsilon".to_owned()),
        }
        Ok(Self {
            device,
            inbox: ring::Inbox::default(),
            samples: Vec::new(),
            #[cfg(test)]
            answers: Mutex::new(vec![None; shape.flight()]),
            layer,
            group,
            tensors: RwLock::new(tensors),
            scales,
            shape,
        })
    }

    /// A local producer for measurement, qualification and tests.
    pub(crate) fn owned(charges: &seismic::Charges, tensors: SiteTensors, scales: SiteScales, shape: SiteShape) -> Result<Self, String> {
        let mut layer = Self::over(charges.device(), 0, 0, tensors, scales, shape)?;
        let plane = || {
            let tensor = seismic::Tensor::shared(charges, seismic::Element::f32(), &[shape.rows as u64, shape.hidden as u64])
                .map_err(|error| format!("site storage: {error}"))?;
            Floats::new(tensor, shape.rows * shape.hidden)
        };
        for _ in 0..shape.flight() {
            layer.samples.push(SampleSlot {
                rows: plane()?,
                output: plane()?,
                reply: Arc::default(),
            });
        }
        Ok(layer)
    }

    pub(crate) fn request(&self, step: u64, entries: &[(usize, usize, f32, usize)], rows: &[f32]) {
        let _ = self.inbox.push(self.payload(step, entries, rows));
    }

    fn payload(&self, step: u64, entries: &[(usize, usize, f32, usize)], rows: &[f32]) -> ring::Task {
        let shape = self.shape;
        let sample = &self.samples[shape.slot(step)];
        assert!(entries.len() <= shape.rows * shape.choices && rows.len() == shape.rows * shape.hidden);
        let requested = entries.iter().map(|&(row, record, weight, expert)| {
            assert!(row < shape.rows, "a site entry of row {row}");
            assert!(expert < shape.experts, "a site entry of expert {expert}");
            Requested { row, record, weight, expert }
        }).collect::<Vec<_>>();
        // SAFETY: measurements reuse a slot only after its previous answer.
        unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr(), sample.rows.as_ptr(), rows.len()) };
        ring::Task::new(
            step,
            sample.rows.0.clone(),
            sample.output.0.clone(),
            requested,
            Arc::clone(&sample.reply),
        )
    }

    pub(super) fn layer(&self) -> usize { self.layer }

    pub(crate) fn output(&self, slot: usize) -> Vec<f32> {
        // SAFETY: the measurement owns this slot after acquiring the reply.
        unsafe { Floats::read_out(self.samples[slot].output.as_ptr(), self.shape.rows * self.shape.hidden) }
    }

    pub(crate) fn ready(&self, slot: usize) -> u64 { self.samples[slot].reply.stamp() }

    /// Capture both live and measured replies before a subsequent graph
    /// node can reuse either shared plane. Test evidence only.
    #[cfg(test)]
    fn record_answer(&self, task: &ring::Task, requested: &[Requested]) {
        let entries = requested.iter().copied()
            .map(|Requested { row, weight, expert, .. }| Entry { row, weight, expert, scales: self.scales.of(expert) })
            .collect();
        let len = task.rows() * self.shape.hidden;
        // SAFETY: all worker stores are complete, before the reply publishes.
        let (rows, output) = unsafe {
            (Floats::read_out(task.input(), len), Floats::read_out(task.output(), len))
        };
        self.answers.lock().unwrap()[self.shape.slot(task.step)] = Some((task.step, Answered { entries, rows, output }));
    }

    #[cfg(test)]
    pub(crate) fn answered(&self, step: u64) -> Option<Answered> {
        self.answers.lock().unwrap()[self.shape.slot(step)]
            .as_ref().filter(|(stamp, _)| *stamp == step).map(|(_, answer)| answer.clone())
    }

    /// Group entries by tier record and expert in first-use order.
    fn prepare(&self, mut task: ring::Task, work: &mut Work) {
        let _ = work.error.take();
        work.step = task.step;
        work.shape.rows = task.rows();
        work.input = task.input();
        work.experts.clear();
        work.entry_rows.clear();
        std::mem::swap(&mut work.requested, &mut task.requested);
        work.task = Some(task);
        if work.requested.is_empty() { return; }
        let tensors = self.tensors.read().expect("site tensors");
        for &Requested { record, expert, .. } in &work.requested {
            match work.experts.iter_mut().find(|named| (named.record, named.expert) == (record, expert)) {
                Some(named) => named.rows += 1,
                None => work.experts.push(Expert {
                    record,
                    expert,
                    scales: self.scales.of(expert),
                    gate: tensors.gate.as_ref().map(|records| records.weights(record)),
                    up: tensors.up.weights(record),
                    down: tensors.down.weights(record),
                    at: 0,
                    rows: 1,
                }),
            }
        }
        drop(tensors);
        let mut named = 0;
        for expert in &mut work.experts {
            expert.at = named;
            named += expert.rows;
            expert.rows = 0;
        }
        work.entry_rows.resize(named, (0, 0.0));
        for &Requested { row, record, weight, expert } in &work.requested {
            let entry = work.experts.iter_mut()
                .find(|named| (named.record, named.expert) == (record, expert))
                .expect("expert added in first pass");
            work.entry_rows[entry.at + entry.rows] = (row, weight);
            entry.rows += 1;
        }
        work.ensure_buffers();
    }
}

/// One entry of a site request as the device wrote it: a row's choice of
/// the expert its tier record holds, at its routing weight.
#[derive(Clone, Copy)]
struct Requested {
    row: usize,
    record: usize,
    weight: f32,
    expert: usize,
}

/// What a site layer answered of one step ([`SiteLayer::answered`]): its
/// request's entries, its rows `[rows, H]` and its output `[rows, H]`.
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct Answered {
    pub entries: Vec<Entry>,
    pub rows: Vec<f32>,
    pub output: Vec<f32>,
}

/// One entry of a request: a row's choice of the layer's expert `expert`
/// at its routing weight, with the expert's gate and up scales.
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct Entry {
    pub row: usize,
    pub weight: f32,
    pub expert: usize,
    pub scales: (f32, f32),
}

/// One expert's stored values, as the reference reads them: its gate's
/// (where gated) and its up's rows `[F, H]`, its down's `[H, F]`, and its
/// gate's and up's scales.
#[cfg(test)]
pub(crate) struct ExpertValues<'v> {
    pub gate: Option<&'v [f32]>,
    pub up: &'v [f32],
    pub down: &'v [f32],
    pub scales: (f32, f32),
}

/// Half a q8 step, in steps: a value's rounding to its code, and the f32
/// inverse of the step it is multiplied by (at most 127 codes, each off by
/// under 2^-22 of one).
#[cfg(test)]
const HALF_STEP: f32 = 0.5 + 1.0 / 32768.0;

/// The bound of f32 rounding over a computation of `terms` terms, relative
/// to the sum of their magnitudes: every accumulation order, every scale
/// and conversion, and the activation's evaluation, with room to spare.
#[cfg(test)]
fn rounding(terms: usize) -> f32 {
    (terms as f32 + 16.0) * f32::EPSILON
}

/// Each of `values`' departure bound under the site's q8 quantization
/// (`quant::quantize`): half the step of its sub-block of `quant::Q8_GROUP`
/// values, the sub-block's largest magnitude over 127. `magnitudes` bound the
/// quantized values' magnitudes (the values themselves, or what may depart
/// from them before quantization).
#[cfg(test)]
fn q8_departures(magnitudes: &[f32]) -> Vec<f32> {
    magnitudes
        .chunks(quant::Q8_GROUP)
        .flat_map(|group| {
            let step = group.iter().fold(0.0f32, |most, value| most.max(value.abs())) / 127.0;
            std::iter::repeat_n(step * HALF_STEP, group.len())
        })
        .collect()
}

/// A bound of `function`'s slope over `[z - radius, z + radius]`.
#[cfg(test)]
fn slope(function: ActivationFunction, z: f32, radius: f32) -> f32 {
    match function {
        // SiLU's slope is at most 1.0998 anywhere, GELU-tanh's 1.1289.
        ActivationFunction::Silu => 1.1,
        ActivationFunction::GeluTanh => 1.13,
        ActivationFunction::ReluSquared => 2.0 * (z.abs() + radius),
    }
}

/// The site's answer to one row `x` (`[H]`) of `experts`, each at its
/// routing weight, as the reference computes it (f64 dots of the stored
/// values, the activation in f32, as admission's reference does), and, for
/// each channel, the bound of the site's departure from it that its
/// arithmetic admits, the one owner of that bound:
///
/// - the row's activations are q8 per block (`q8_departures`): a gate or up
///   sum departs by at most `Σ |w_i| u_i` (`u_i` the activation's half
///   step), plus f32 rounding;
/// - its products depart through the activation by at most
///   `L e_g (|up| + e_u) + |act(gate)| e_u` (`L` the activation's slope,
///   `e` the sums' departures), or `L e_u` up-only, with `gate` and `up`
///   clamped at `limit` ([`gated`]), which moves neither departure
///   further;
/// - the products are q8 per block in turn, their blocks' steps from the
///   products' magnitudes plus their departures, and the down sum departs
///   by at most `Σ |d_f| (e_f + u_f)`, plus f32 rounding;
/// - the row's output is each expert's weighted down sum.
///
/// An expert of another layer's values departs by its whole size, far past
/// the bound.
#[cfg(test)]
pub(crate) fn reference(function: i32, limit: Option<GluLimit>, x: &[f32], experts: &[(f32, ExpertValues<'_>)]) -> (Vec<f32>, Vec<f32>) {
    let function = site_activation(function, limit).expect("the reference requires a known activation");
    let glu = gated(function, limit);
    let clamp = match limit {
        Some(GluLimit::Clamp(bound)) => f64::from(bound) as f32,
        _ => f32::INFINITY,
    };
    let hidden = x.len();
    let activations = q8_departures(x);
    // A dot over `x`: its value, and its departure under the site's q8 rows.
    let sum = |weights: &[f32], scale: f32| {
        let value = weights.iter().zip(x).map(|(w, x)| f64::from(*w) * f64::from(*x)).sum::<f64>() as f32 * scale;
        let quantized = weights.iter().zip(&activations).map(|(w, u)| w.abs() * u).sum::<f32>();
        let magnitude = weights.iter().zip(x).zip(&activations).map(|((w, x), u)| w.abs() * (x.abs() + u)).sum::<f32>();
        (value, scale.abs() * (quantized + rounding(hidden) * magnitude))
    };
    let (mut value, mut bound) = (vec![0.0f32; hidden], vec![0.0f32; hidden]);
    for (weight, expert) in experts {
        let features = expert.up.len() / hidden;
        let (gate_scale, up_scale) = expert.scales;
        let (products, departures): (Vec<f32>, Vec<f32>) = (0..features)
            .map(|feature| {
                let at = feature * hidden..(feature + 1) * hidden;
                let (up, e_up) = sum(&expert.up[at.clone()], up_scale);
                match expert.gate {
                    Some(gate) => {
                        let (gate, e_gate) = sum(&gate[at], gate_scale);
                        let product = glu(gate, up);
                        let (gate, up) = (gate.min(clamp), up.clamp(-clamp, clamp));
                        let activated = activate(function, gate);
                        let moved = slope(function, gate, e_gate) * e_gate;
                        let departure = moved * (up.abs() + e_up) + activated.abs() * e_up;
                        (product, departure + rounding(0) * (activated.abs() + moved) * (up.abs() + e_up))
                    }
                    None => {
                        let product = activate(function, up);
                        let moved = slope(function, up, e_up) * e_up;
                        (product, moved + rounding(0) * (product.abs() + moved))
                    }
                }
            })
            .unzip();
        let magnitudes = products.iter().zip(&departures).map(|(p, e)| p.abs() + e).collect::<Vec<_>>();
        let quantized = q8_departures(&magnitudes);
        for channel in 0..hidden {
            let down = &expert.down[channel * features..(channel + 1) * features];
            let y = down.iter().zip(&products).map(|(d, p)| f64::from(*d) * f64::from(*p)).sum::<f64>() as f32;
            let departs = down.iter().zip(departures.iter().zip(&quantized)).map(|(d, (e, u))| d.abs() * (e + u)).sum::<f32>();
            let magnitude = down.iter().zip(magnitudes.iter().zip(&quantized)).map(|(d, (m, u))| d.abs() * (m + u)).sum::<f32>();
            value[channel] += weight * y;
            bound[channel] += weight.abs() * (departs + rounding(features) * magnitude + rounding(experts.len()) * (y.abs() + departs));
        }
    }
    (value, bound)
}

type HeldWeights = crate::experts::source::HeldRecord;

struct Expert {
    /// Its tier record, which fixes each worker's share of it.
    record: usize,
    /// The layer's expert it is, whose scales it applies.
    expert: usize,
    /// Its gate's and up's second-level scales.
    scales: (f32, f32),
    gate: Option<HeldWeights>,
    up: HeldWeights,
    down: HeldWeights,
    /// Its first row among the request's experts' rows, expert after expert:
    /// where its rows' entries, activations and products
    /// lie in the request's ([`Work`]).
    at: usize,
    /// How many rows of the request name it.
    rows: usize,
}

/// A request's stages, in order (module docs): gather, expand, join, project,
/// then optional per-expert RMSNorm + weighted combine (`NORM_COMBINE`, 0 units
/// when `expert_output_norm` is `None`).
const GATHER: usize = 0;
const EXPAND: usize = 1;
const JOIN: usize = 2;
const PROJECT: usize = 3;
const NORM_COMBINE: usize = 4;
const STAGES: usize = 5;

/// The low bits of a cell's `progress` that count its stages finished.
const STAGE_BITS: u32 = 3;

const _: () = assert!(STAGES < 1 << STAGE_BITS, "a request's stages and its finish fit their bits");

/// Issue `issue` with `stages` stages finished, as a cell's `progress`.
fn progress(issue: u64, stages: usize) -> u64 {
    issue << STAGE_BITS | stages as u64
}

/// A cell's `progress` as its issue and its stages finished ([`progress`]).
fn progressed(word: u64) -> (u64, usize) {
    (word >> STAGE_BITS, (word & ((1 << STAGE_BITS) - 1)) as usize)
}

/// The low bits of a share's word that count its units ([`Share`]); the
/// rest are the issue the count is of.
const COUNT_BITS: u32 = 20;

/// `count` units of issue `issue`, as a share's word holds them.
fn tagged(issue: u64, count: usize) -> u64 {
    issue << COUNT_BITS | count as u64
}

/// One worker's share of each stage of a cell's request: the units of it
/// claimed and completed, each word tagged with the issue it counts
/// (`tagged`). A word of an earlier issue counts none of this one's, so a
/// request's issue resets nothing; a word of a later one means the request
/// is answered. Its own pair of lines (an x86 core prefetches a line's
/// pair), written by its worker alone while no other steals from it: a
/// claim or a completion moves no line another worker writes.
#[repr(align(128))]
struct Share {
    claimed: [AtomicU64; STAGES],
    done: [AtomicU64; STAGES],
}

impl Share {
    fn new() -> Self {
        Self { claimed: std::array::from_fn(|_| AtomicU64::new(0)), done: std::array::from_fn(|_| AtomicU64::new(0)) }
    }

    /// The units of issue `issue` share word `word` counts: none counted of
    /// an earlier issue's word, no count at all (the request is answered) of
    /// a later one's.
    fn count(word: u64, issue: u64) -> Option<usize> {
        match (word >> COUNT_BITS).cmp(&issue) {
            std::cmp::Ordering::Less => Some(0),
            std::cmp::Ordering::Equal => Some((word & ((1 << COUNT_BITS) - 1)) as usize),
            std::cmp::Ordering::Greater => None,
        }
    }

    /// Claim the next of its `len` units of `stage` of issue `issue`: its
    /// index within the share, none where every one is claimed.
    fn claim(&self, issue: u64, stage: usize, len: usize) -> Option<usize> {
        let word = &self.claimed[stage];
        let mut held = word.load(Ordering::Relaxed);
        loop {
            let next = Self::count(held, issue).filter(|&next| next < len)?;
            match word.compare_exchange_weak(held, tagged(issue, next + 1), Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return Some(next),
                Err(now) => held = now,
            }
        }
    }

    /// Complete a claimed unit of `stage` of issue `issue`, releasing its
    /// writes.
    fn complete(&self, issue: u64, stage: usize) {
        let word = &self.done[stage];
        let mut held = word.load(Ordering::Relaxed);
        loop {
            let done = Self::count(held, issue).expect("a claimed unit's request is not answered");
            match word.compare_exchange_weak(held, tagged(issue, done + 1), Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return,
                Err(now) => held = now,
            }
        }
    }

    /// Whether its `len` units of `stage` of issue `issue` are complete
    /// (acquiring their writes); a word of a later issue is complete.
    fn finished(&self, issue: u64, stage: usize, len: usize) -> bool {
        len == 0 || Self::count(self.done[stage].load(Ordering::Acquire), issue).is_none_or(|done| done == len)
    }
}

/// The request of one slot of one site layer the pool serves: the cell's
/// state, which the noticing worker ([`Site::take`]) writes as it issues a
/// request and every worker reads. The request's stages are cut into the
/// pool's shares ([`share`]), each claimed by its worker first ([`Share`]);
/// `progress` counts the stages finished, which the worker that first sees
/// a stage's every share complete advances, and the one that advances it
/// past the last publishes.
struct Cell {
    /// Its site layer.
    layer: usize,
    /// The latest step taken from the slot (by the noticing worker alone).
    taken: AtomicU64,
    /// The latest step taken whose request is out of the cell, as its
    /// answer is written: the cell takes the slot's next request only once
    /// this is `taken`. The device requests a slot again only after its answer,
    /// but a wait that ended on its pulse (`exchange::Pulse`) let its step
    /// run on, and a later step may request the slot while the pool still
    /// serves the earlier one; that request waits here for the cell.
    answered: AtomicU64,
    /// The issue its request is and its stages finished ([`progress`]; all
    /// of them: answered or being answered), as a sequence lock over `units`
    /// and `work`: zero while they are rewritten.
    progress: AtomicU64,
    /// Each stage's units of the request.
    units: [AtomicUsize; STAGES],
    /// The request's step, for the watchdog.
    step: AtomicU64,
    /// The request and its reusable buffers, which only a worker holding a
    /// claimed unit of it (or its publisher) reads, and only the noticing
    /// worker (after `answered == taken`) or publisher (before `answered`)
    /// mutates.
    work: UnsafeCell<Work>,
    shares: Box<[Share]>,
    /// When its current request reached each point of its path
    /// (`NOTICED`..`MARKS`), in nanoseconds since the site began: each
    /// written once per issue, before the next point's.
    marks: [AtomicU64; MARKS],
    /// The experts its latest request served, their rows (each row that
    /// names one) and its path's time (ns, taken to answered): none until
    /// it is answered whole, its answer's store after these.
    served: AtomicU64,
    rows: AtomicU64,
    took: AtomicU64,
}

// SAFETY: `work` is mutated only by the noticing worker as it prepares a
// request into a cell whose last request was answered, or by its publisher
// before storing `answered`, and read only under a claimed unit (`Cell::work`).
unsafe impl Sync for Cell {}

impl Cell {
    fn new(layer: usize, shape: SiteShape, output_norm: Option<Arc<[f32]>>, workers: usize) -> Self {
        Self {
            layer,
            taken: AtomicU64::new(0),
            answered: AtomicU64::new(0),
            progress: AtomicU64::new(0),
            units: std::array::from_fn(|_| AtomicUsize::new(0)),
            step: AtomicU64::new(0),
            work: UnsafeCell::new(Work::empty(shape, output_norm, workers)),
            shares: (0..workers).map(|_| Share::new()).collect(),
            marks: std::array::from_fn(|_| AtomicU64::new(0)),
            served: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            took: AtomicU64::new(0),
        }
    }

    /// Its request, issue `issue`.
    ///
    /// # Safety
    /// The caller holds a claimed unit of issue `issue` it has not
    /// completed, or is its issuer/publisher while no unit is in flight.
    unsafe fn work(&self) -> &Work {
        // SAFETY: the caller's contract.
        unsafe { &*self.work.get() }
    }

    /// The stage of issue `issue` not yet finished, and its units, read
    /// consistently (`progress` as a sequence lock); none where the cell
    /// holds another issue or every stage is finished.
    fn stage(&self, issue: u64) -> Option<(usize, usize)> {
        let (held, stage) = progressed(self.progress.load(Ordering::Acquire));
        if held != issue || stage == STAGES {
            return None;
        }
        let units = self.units[stage].load(Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Acquire);
        (progressed(self.progress.load(Ordering::Relaxed)).0 == issue).then_some((stage, units))
    }
}

/// A request's path at the site, in order: the noticing worker took it
/// (`NOTICED`), issued it to the pool (`ISSUED`), and each stage finished
/// (`STAGE_ENDS + stage`), the last stage's end being its answer's
/// publication's start.
const NOTICED: usize = 0;
const ISSUED: usize = 1;
const STAGE_ENDS: usize = 2;
const MARKS: usize = STAGE_ENDS + STAGES;

/// What the site's answered requests took, summed since the load
/// ([`Site::served`]): the requests, and the time of each term of their
/// path: issue (taken to issued), each stage
/// (gather, expand, join, project: from the end of the term before), and
/// publish (the last stage's end to the answer written). What the device
/// waited beyond these is the request's notice and the answer's return.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SiteServed {
    pub requests: u64,
    pub experts: u64,
    pub terms: [std::time::Duration; SITE_TERMS],
}

/// The terms of [`SiteServed`]: issue, gather, expand, join, project, norm,
/// publish.
pub const SITE_TERMS: usize = MARKS;

/// Each term's name, as [`SiteServed::terms`] orders them.
pub const SITE_TERM_NAMES: [&str; SITE_TERMS] = ["issue", "gather", "expand", "join", "project", "norm", "publish"];

impl SiteServed {
    /// What was served since `before`, an earlier reading of the same site.
    pub fn since(&self, before: &Self) -> Self {
        Self {
            requests: self.requests - before.requests,
            experts: self.experts - before.experts,
            terms: std::array::from_fn(|term| self.terms[term] - before.terms[term]),
        }
    }
}

/// The site's running sums of [`SiteServed`], in nanoseconds.
struct ServedSums {
    requests: AtomicU64,
    experts: AtomicU64,
    terms: [AtomicU64; SITE_TERMS],
}

/// What a worker did for the site's requests ([`Site::serve`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WorkerTurn {
    /// It ran a unit, or saw a stage finished.
    Ran,
    /// A request it may serve has units in progress elsewhere and none to
    /// claim.
    Waiting,
    /// No request is issued with units to claim or in progress.
    Idle,
}

/// A request served by the pool, its units claimed by any worker (each
/// worker its own shares first), stage by stage. All buffer capacities are
/// retained on the cell across requests so steady-state decode allocates
/// nothing on the hot path.
struct Work {
    task: Option<ring::Task>,
    step: u64,
    /// Borrowed from the active request, exactly `[M,H]` rows.
    input: *const f32,
    /// Active choices grouped by the tiers they read.
    requested: Vec<Requested>,
    experts: Vec<Expert>,
    /// Every expert's `(row, routing_weight)` entries laid out contiguously
    /// (`Expert::at..Expert::at + Expert::rows`).
    entry_rows: Vec<(usize, f32)>,
    error: std::sync::OnceLock<String>,
    /// Input rows grouped in the order consumed by each projection.
    x: Vec<UnsafeCell<f32>>,
    /// Every expert's rows' products `[rows, F]`, expert after expert
    /// (`Expert::at`): each whole tile's written by its expand unit, each
    /// split tile's by the join unit of its block.
    products: Vec<UnsafeCell<f32>>,
    /// Each expert's tiles an expand share computed part of (`[experts,
    /// workers, 2]`, its first and its last): their partial gate and up
    /// sums, which the join joins.
    partials: Vec<UnsafeCell<Partial>>,
    /// Whole groups avoid the separate partial-sum join.
    no_k_split: bool,
    /// Per-expert output RMSNorm weights `[E, H]`, cloned once from
    /// [`SiteLayer`] when `shape.expert_output_norm.is_some()`.
    output_norm: Option<Arc<[f32]>>,
    /// Per-entry unnormalized `down` outputs `[entry_rows.len(), H]` written in
    /// `PROJECT` and read in `NORM_COMBINE`; empty when `expert_output_norm` is `None`.
    down_out: Vec<UnsafeCell<f32>>,
    /// Per-worker partial sum-of-squares `[workers, entry_rows.len()]` written
    /// in `PROJECT` and reduced in `NORM_COMBINE`; empty when `expert_output_norm` is `None`.
    norm_sum_sq: Vec<UnsafeCell<f32>>,
    workers: usize,
    shape: SiteShape,
}

#[derive(Default)]
pub(super) struct WorkerScratch {
    launch: Vec<u8>,
    values: StageBuffers,
}

/// Temporary worker values are never shared between stages.
#[derive(Default)]
struct StageBuffers {
    /// Expand: whole-tile gate sums; Project: output channel sums.
    a: Vec<f32>,
    /// Expand: whole-tile up sums; Project: expert down dots.
    b: Vec<f32>,
    /// Expand partial tile: packed input activations over the column window.
    values: Vec<f32>,
}

/// A tile's partial sums over some of its columns' storage groups, for
/// each of an expert's rows (activation-major, `[rows, tile rows]`): of the
/// gate (zero where ungated) and the up of each of the tile's rows.
#[derive(Default)]
struct Partial {
    /// The tile, or none.
    tile: Option<usize>,
    gate: Vec<f32>,
    up: Vec<f32>,
}

const TILE: usize = 16;
const TILES_PER_BLOCK: usize = quant::Q8_BLOCK / TILE;
const _: () = assert!(quant::Q8_BLOCK % TILE == 0 && quant::Q8_GROUP % TILE == 0);

fn split_k(shape: SiteShape, experts: usize, workers: usize) -> bool {
    shape.input_basis.is_some() || experts * shape.features.div_ceil(quant::Q8_GROUP) < 2 * workers
}

fn columns(units: &std::ops::Range<usize>, tile: usize, hidden: usize) -> std::ops::Range<usize> {
    let groups = quant::blocks(hidden);
    let base = tile * groups;
    let first = units.start.max(base) - base;
    let last = units.end.min(base + groups) - base;
    first * quant::Q8_BLOCK..(last * quant::Q8_BLOCK).min(hidden)
}

fn channel_range(worker: usize, workers: usize, hidden: usize) -> std::ops::Range<usize> {
    let tiles = share(worker, workers, hidden.div_ceil(TILE));
    (tiles.start * TILE).min(hidden)..(tiles.end * TILE).min(hidden)
}

// SAFETY: each unit writes cells no other unit writes (a gather unit its
// row's activations, an expand share its whole tiles, its own scratch and
// its own partials, a join unit its block's split tiles,
// a project share its channels of the output), and a
// stage reads the cells of the stages before it only once they are finished,
// which their completions release.
unsafe impl Sync for Work {}
unsafe impl Send for Work {}

/// `cells` as the values they hold.
///
/// # Safety
/// No write to them is in flight.
unsafe fn values<T>(cells: &[UnsafeCell<T>]) -> &[T] {
    // SAFETY: `UnsafeCell<T>` has `T`'s layout; the caller's contract.
    unsafe { std::slice::from_raw_parts(UnsafeCell::raw_get(cells.as_ptr()), cells.len()) }
}

/// `cells` as values the caller alone writes.
///
/// # Safety
/// Nothing else reads or writes them while the slice lives.
#[allow(clippy::mut_from_ref)]
unsafe fn writable<T>(cells: &[UnsafeCell<T>]) -> &mut [T] {
    // SAFETY: `UnsafeCell<T>` has `T`'s layout; the caller's contract.
    unsafe { std::slice::from_raw_parts_mut(UnsafeCell::raw_get(cells.as_ptr()), cells.len()) }
}

impl Work {
    fn empty(shape: SiteShape, output_norm: Option<Arc<[f32]>>, workers: usize) -> Self {
        Self {
            task: None,
            step: 0,
            input: std::ptr::null(),
            requested: Vec::new(),
            experts: Vec::new(),
            entry_rows: Vec::new(),
            error: Default::default(),
            x: Vec::new(),
            products: Vec::new(),
            partials: Vec::new(),
            no_k_split: false,
            output_norm,
            down_out: Vec::new(),
            norm_sum_sq: Vec::new(),
            workers,
            shape,
        }
    }

    /// Grow reusable buffers to fit the current request and reset active
    /// partial markers without freeing any buffer capacities.
    fn ensure_buffers(&mut self) {
        let rows = self.entry_rows.len();
        let shape = self.shape;
        self.no_k_split = !split_k(shape, self.experts.len(), self.workers);

        let x_len = rows * shape.hidden;
        if self.x.len() < x_len {
            self.x.resize_with(x_len, || UnsafeCell::new(0.0));
        }
        if !self.no_k_split {
            let partials_len = self.experts.len() * self.workers * 2;
            if self.partials.len() < partials_len {
                self.partials.resize_with(partials_len, UnsafeCell::default);
            }
            for partial in &mut self.partials[..partials_len] {
                partial.get_mut().tile = None;
            }
        }

        let products_len = rows * shape.features;
        if self.products.len() < products_len {
            self.products.resize_with(products_len, || UnsafeCell::new(0.0));
        }
        if self.shape.expert_output_norm.is_some() {
            let down_len = rows * shape.hidden;
            if self.down_out.len() < down_len {
                self.down_out.resize_with(down_len, || UnsafeCell::new(0.0));
            }
            let sum_sq_len = self.workers * rows;
            if self.norm_sum_sq.len() < sum_sq_len {
                self.norm_sum_sq.resize_with(sum_sq_len, || UnsafeCell::new(0.0));
            }
            for cell in &mut self.norm_sum_sq[..sum_sq_len] {
                *cell.get_mut() = 0.0;
            }
        }
    }

    /// Drop pinned [`HeldWeights`] handles while retaining all buffer
    /// capacities for the next request.
    fn release_weights(&mut self) {
        self.experts.clear();
    }

    /// Each stage's units: an expert's row of gather, a share a worker of
    /// expand and project, a q8 block of an expert's products of join (or 0
    /// when `no_k_split` evaluates whole groups), and a share a worker of
    /// norm_combine (or 0 when `expert_output_norm` is `None`).
    fn units(&self) -> [usize; STAGES] {
        let join_units = if self.no_k_split { 0 } else { self.experts.len() * quant::blocks(self.shape.features) };
        let norm_units = if self.shape.expert_output_norm.is_some() { self.workers } else { 0 };
        [self.entry_rows.len(), self.workers, join_units, self.workers, norm_units]
    }

    /// # Safety
    /// The caller holds this unit exclusively. All preceding stages have retired.
    unsafe fn run(
        &self,
        stage: usize,
        unit: usize,
        output: *mut f32,
        p: &mut program::Worker<'_>,
        scratch: &mut StageBuffers,
    ) -> Result<(), String> {
        match stage {
            GATHER => self.gather(unit, p),
            EXPAND => self.expand(unit, p, scratch),
            JOIN => {
                let blocks = quant::blocks(self.shape.features);
                self.join(unit / blocks, unit % blocks, p)
            }
            // SAFETY: the caller owns this channel range and all inputs are settled.
            PROJECT | NORM_COMBINE => unsafe {
                self.project(unit, output, stage == NORM_COMBINE, p, scratch)
            },
            _ => unreachable!("unknown site stage"),
        }
    }

    fn gather(&self, named: usize, p: &mut program::Worker<'_>) -> Result<(), String> {
        let hidden = self.shape.hidden;
        let (row, _) = self.entry_rows[named];
        // SAFETY: input remains immutable and only this unit writes the gathered row.
        let input = unsafe { std::slice::from_raw_parts(self.input.add(row * hidden), hidden) };
        let x = unsafe { writable(&self.x[named * hidden..][..hidden]) };
        if let Some((seed, layer)) = self.shape.input_basis {
            for (block, (from, to)) in input
                .chunks_exact(rht::BLOCK_SIZE)
                .zip(x.chunks_exact_mut(rht::BLOCK_SIZE))
                .enumerate()
            {
                p.rotate(from, seed, layer, rht::Role::Up, block, to)?;
            }
        } else {
            x.copy_from_slice(input);
        }
        Ok(())
    }

    /// The rotated worker partition is unchanged for K splits. Otherwise
    /// assign whole groups across all experts, eliminating the join stage.
    fn expand(
        &self,
        worker: usize,
        p: &mut program::Worker<'_>,
        scratch: &mut StageBuffers,
    ) -> Result<(), String> {
        let (f, h) = (self.shape.features, self.shape.hidden);
        let groups = quant::blocks(h);
        let per = f.div_ceil(quant::Q8_GROUP);
        let whole_groups = share(worker, self.workers, self.experts.len() * per);
        for (index, expert) in self.experts.iter().enumerate() {
            let (whole, partial) = if self.no_k_split {
                let base = index * per;
                let from = whole_groups.start.max(base);
                let end = whole_groups.end.min(base + per);
                if from >= end {
                    continue;
                }
                (
                    (from - base) * quant::Q8_GROUP..((end - base) * quant::Q8_GROUP).min(f),
                    None,
                )
            } else {
                let units = expands(
                    worker,
                    self.workers,
                    expert.record,
                    f.div_ceil(TILE) * groups,
                );
                if units.is_empty() {
                    continue;
                }
                let first = units.start.div_ceil(groups) * TILE;
                let end = (units.end / groups * TILE).min(f);
                (first..end, Some(units))
            };
            // SAFETY: all gathered activations are immutable after GATHER.
            let x = unsafe { values(&self.x[expert.at * h..(expert.at + expert.rows) * h]) };
            if !whole.is_empty() {
                let width = whole.len();
                let len = expert.rows * width;
                scratch.a.resize(len, 0.0);
                scratch.b.resize(len, 0.0);
                p.expand(expert, whole.start, 0..h, x, &mut scratch.a, &mut scratch.b)?;
                for row in 0..expert.rows {
                    // SAFETY: only this share owns the complete tiles in whole.
                    let at = (expert.at + row) * f + whole.start;
                    let products = unsafe { writable(&self.products[at..at + width]) };
                    for (i, out) in products.chunks_mut(TILE).enumerate() {
                        let off = row * width + i * TILE;
                        p.activate(
                            expert,
                            &scratch.a[off..off + out.len()],
                            &scratch.b[off..off + out.len()],
                            out,
                        )?;
                    }
                }
            }
            let Some(units) = partial else { continue };
            let first = units.start / groups;
            let last = (units.end - 1) / groups;
            for (side, tile) in [first, last].into_iter().enumerate() {
                if side == 1 && last == first {
                    break;
                }
                let cols = columns(&units, tile, h);
                if cols.len() == h {
                    continue;
                }
                let width = TILE.min(f - tile * TILE);
                scratch.values.clear();
                for row in x.chunks_exact(h) {
                    scratch.values.extend_from_slice(&row[cols.clone()]);
                }
                // SAFETY: each worker owns both ends of its share.
                let part = unsafe {
                    &mut *self.partials[(index * self.workers + worker) * 2 + side].get()
                };
                part.tile = Some(tile);
                part.gate.resize(expert.rows * width, 0.0);
                part.up.resize(expert.rows * width, 0.0);
                p.expand(
                    expert,
                    tile * TILE,
                    cols,
                    &scratch.values,
                    &mut part.gate,
                    &mut part.up,
                )?;
            }
        }
        Ok(())
    }

    fn join(&self, index: usize, block: usize, p: &mut program::Worker<'_>) -> Result<(), String> {
        let expert = &self.experts[index];
        let f = self.shape.features;
        let start = block * quant::Q8_BLOCK;
        let len = quant::Q8_BLOCK.min(f - start);
        // SAFETY: EXPAND finished. Each JOIN unit owns its expert's block.
        let parts = unsafe {
            values(&self.partials[index * self.workers * 2..(index + 1) * self.workers * 2])
        };
        for row in 0..expert.rows {
            let at = (expert.at + row) * f + start;
            let products = unsafe { writable(&self.products[at..at + len]) };
            for (offset, out) in products.chunks_mut(TILE).enumerate() {
                let tile = block * TILES_PER_BLOCK + offset;
                let width = out.len();
                let mut gate = [0.; TILE];
                let mut up = [0.; TILE];
                let mut split = false;
                for partial in parts.iter().filter(|part| part.tile == Some(tile)) {
                    split = true;
                    let range = row * width..(row + 1) * width;
                    if expert.gate.is_some() {
                        p.join(&partial.gate[range.clone()], &mut gate[..width])?;
                    }
                    p.join(&partial.up[range], &mut up[..width])?;
                }
                if split {
                    p.activate(expert, &gate[..width], &up[..width], out)?;
                }
            }
            if let Some((seed, layer)) = self.shape.input_basis {
                let mut rotated = [0.; rht::BLOCK_SIZE];
                p.rotate(products, seed, layer, rht::Role::Down, block, &mut rotated)?;
                products.copy_from_slice(&rotated);
            }
        }
        Ok(())
    }

    unsafe fn project(
        &self,
        worker: usize,
        output: *mut f32,
        combine: bool,
        p: &mut program::Worker<'_>,
        scratch: &mut StageBuffers,
    ) -> Result<(), String> {
        let (h, f) = (self.shape.hidden, self.shape.features);
        let channels = channel_range(worker, self.workers, h);
        if channels.is_empty() {
            return Ok(());
        }
        let width = channels.len();
        let count = self.entry_rows.len();
        let normalizing = self.shape.expert_output_norm.is_some() && !combine;
        if !normalizing {
            scratch.a.clear();
            scratch.a.resize(self.shape.rows * width, 0.0);
        }
        if combine {
            let eps = f32::from_bits(self.shape.expert_output_norm.unwrap());
            let norm = self.output_norm.as_deref().unwrap();
            // SAFETY: PROJECT has completed on every share.
            let sums = unsafe { values(&self.norm_sum_sq[..self.workers * count]) };
            let down = unsafe { values(&self.down_out[..count * h]) };
            scratch.values.resize(self.workers, 0.);
            for expert in &self.experts {
                let scale = &norm[expert.expert * h + channels.start..][..width];
                for i in expert.at..expert.at + expert.rows {
                    let (row, weight) = self.entry_rows[i];
                    for (w, v) in scratch.values.iter_mut().enumerate() {
                        *v = sums[w * count + i];
                    }
                    let mut inv = 0.;
                    p.inverse(&scratch.values, 1. / h as f32, eps, &mut inv)?;
                    p.accumulate(
                        &down[i * h + channels.start..][..width],
                        weight,
                        Some(scale),
                        inv,
                        &mut scratch.a[row * width..][..width],
                    )?;
                }
            }
        } else {
            for expert in &self.experts {
                // SAFETY: every preceding product write completed.
                let x =
                    unsafe { values(&self.products[expert.at * f..(expert.at + expert.rows) * f]) };
                scratch.b.resize(expert.rows * width, 0.);
                p.down(expert, channels.start, x, &mut scratch.b)?;
                for (local, dots) in scratch.b.chunks_exact(width).enumerate() {
                    let i = expert.at + local;
                    if normalizing {
                        // SAFETY: disjoint worker channel and partial-sum intervals.
                        let dst =
                            unsafe { writable(&self.down_out[i * h + channels.start..][..width]) };
                        dst.copy_from_slice(dots);
                        let sum = unsafe { &mut *self.norm_sum_sq[worker * count + i].get() };
                        p.squares(dots, sum)?;
                    } else {
                        let (row, weight) = self.entry_rows[i];
                        p.accumulate(
                            dots,
                            weight,
                            None,
                            1.,
                            &mut scratch.a[row * width..][..width],
                        )?;
                    }
                }
            }
            if normalizing {
                return Ok(());
            }
        }
        for (row, values) in scratch.a.chunks_exact(width).enumerate() {
            // SAFETY: only this share writes these channels before publication.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(output.add(row * h + channels.start), width)
            };
            dst.copy_from_slice(values);
        }
        Ok(())
    }

    /// The rows its entries name.
    fn rows_named(&self) -> BTreeSet<usize> {
        self.entry_rows.iter().map(|&(row, _)| row).collect()
    }
}

/// Worker `worker` of `workers`' expand units of record `record`'s
/// `units` (tiles by their columns' storage groups): contiguous, dealt from
/// a rotation of the record's own. Every worker's count is within one of
/// every other's whatever the request.
fn expands(worker: usize, workers: usize, record: usize, units: usize) -> std::ops::Range<usize> {
    share((worker + workers - record % workers) % workers, workers, units)
}

/// Worker `worker`'s units of `units`, shared by `workers` in contiguous
/// runs: the project stage's channel tiles, the same for every request.
fn share(worker: usize, workers: usize, units: usize) -> std::ops::Range<usize> {
    worker * units / workers..(worker + 1) * units / workers
}

/// What the site failed of one step: by each layer a request failed at,
/// the rows it names (its request's own rows, which the step's window at
/// that layer places in the batch, `Steps::batch_rows`), and why each
/// failed.
#[derive(Debug)]
pub(crate) struct SiteFailure {
    pub rows: BTreeMap<usize, BTreeSet<usize>>,
    pub reasons: Vec<String>,
}

/// The site's state on the executor (`compute::HostCompute`): its layers,
/// a cell of each slot of each, and the requests issued to the pool.
///
/// One worker at a time notices requests ([`Self::notice`]): it alone reads
/// the slots, takes a request and issues it into its cell, then announces
/// it by `issued`, the one word every other worker polls; none of them
/// reads a slot or writes a shared word to learn of it.
pub(super) struct Site {
    programs: Vec<Arc<program::Programs>>,
    layers: Vec<SiteLayer>,
    /// `cells[layer offset + slot]`.
    cells: Box<[Cell]>,
    /// The worker noticing requests, or none ([`Self::notice`]).
    noticer: AtomicUsize,
    /// The requests issued so far, each numbered by its issue from one:
    /// written by the noticing worker alone.
    issued: AtomicU64,
    /// `order[issue mod cells]`: the cell of each recent issue. An issue
    /// older than the cells' count is answered (each cell holds one
    /// unanswered request at most), so its entry is never needed.
    order: Box<[AtomicUsize]>,
    /// Whether issuing has closed ([`Self::close`]).
    closed: AtomicBool,
    /// The requests issued and not yet answered: what keeps a worker
    /// serving.
    open: AtomicUsize,
    /// The pool's workers, by which each record's shares are cut.
    workers: usize,
    /// Each worker's order over the shares of a stage: its own, then its
    /// memory node's, then the others' (a stolen unit's lines move within
    /// the node where they can).
    orders: Box<[Box<[usize]>]>,
    /// Each step the site failed a request of, until the step takes it.
    failures: Mutex<BTreeMap<u64, SiteFailure>>,
    /// When the site began, which its requests' marks count from.
    began: std::time::Instant,
    /// What its answered requests took ([`Self::served`]).
    served: ServedSums,
}

impl Site {
    /// The site over `layers`, served by the workers of `threads`, in their
    /// order.
    pub(super) fn new(layers: Vec<SiteLayer>, threads: &super::ComputeThreads) -> Result<Self, String> {
        for layer in &layers {
            let units = layer.shape.rows * layer.shape.choices * quant::blocks(layer.shape.features);
            if units >> COUNT_BITS != 0 {
                return Err(format!("a site layer of {units} join units, beyond a share's count"));
            }
        }
        let workers = threads.count();
        if workers == 0 && !layers.is_empty() {
            return Err("a serving CPU site requires at least one worker".to_owned());
        }
        let programs = program::prepare(&layers, workers)?;
        let nodes = threads.nodes.iter().enumerate().flat_map(|(node, cpus)| cpus.iter().map(move |_| node)).collect::<Vec<_>>();
        let orders = (0..workers)
            .map(|worker| {
                let mut order = (0..workers).map(|offset| (worker + offset) % workers).collect::<Vec<_>>();
                order.sort_by_key(|&share| (share != worker, nodes[share] != nodes[worker]));
                order.into()
            })
            .collect();
        let cells = layers
            .iter()
            .enumerate()
            .flat_map(|(index, layer)| {
                (0..layer.shape.flight()).map(move |_| (index, layer.shape, layer.scales.output_norm.clone()))
            })
            .collect::<Vec<_>>();
        Ok(Self {
            programs,
            cells: cells.iter().map(|(layer, shape, norm)| Cell::new(*layer, *shape, norm.clone(), workers)).collect(),
            order: cells.iter().map(|_| AtomicUsize::new(0)).collect(),
            layers,
            noticer: AtomicUsize::new(usize::MAX),
            issued: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            open: AtomicUsize::new(0),
            workers,
            orders,
            failures: Mutex::new(BTreeMap::new()),
            began: std::time::Instant::now(),
            served: ServedSums {
                requests: AtomicU64::new(0),
                experts: AtomicU64::new(0),
                terms: std::array::from_fn(|_| AtomicU64::new(0)),
            },
        })
    }

    pub(super) fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    pub(super) fn layers(&self) -> &[SiteLayer] {
        &self.layers
    }

    /// Whether a request is issued and not yet answered.
    pub(super) fn busy(&self) -> bool {
        self.open.load(Ordering::Acquire) > 0
    }

    /// Issue no request from now: one taken after is failed at once (one
    /// taken as it closes may still be issued, and its noticing worker then
    /// serves it before it exits). The executor closes it before it stops
    /// its workers, which serve every request issued before they exit
    /// (`compute::work`).
    pub(super) fn close(&self) {
        self.closed.store(true, Ordering::Release);
        for layer in &self.layers {
            layer.inbox.close();
        }
    }

    /// Whether worker `worker` notices requests ([`Self::take`]): it does
    /// already, or no worker does and it now will. One worker notices at a
    /// time, so no slot is read by more than one, and no take races
    /// another.
    pub(super) fn notice(&self, worker: usize) -> bool {
        match self.noticer.load(Ordering::Relaxed) {
            noticer if noticer == worker => true,
            usize::MAX => self.noticer.compare_exchange(usize::MAX, worker, Ordering::Acquire, Ordering::Relaxed).is_ok(),
            _ => false,
        }
    }

    /// Worker `worker` notices requests no more, where it did: before it
    /// enters a job's piece or parks, so a request is noticed by whichever
    /// worker is free.
    pub(super) fn release(&self, worker: usize) {
        if self.noticer.load(Ordering::Relaxed) == worker {
            self.noticer.store(usize::MAX, Ordering::Release);
        }
    }

    /// Whether some worker currently holds the noticing role.
    pub(super) fn has_noticer(&self) -> bool {
        self.noticer.load(Ordering::Acquire) != usize::MAX
    }

    /// Record that the site failed step `step`'s request at streamed layer
    /// `layer` for `why`, naming its request's `rows`: the one record of a
    /// failure, which [`Self::take_failure`] takes.
    pub(super) fn failed(&self, step: u64, layer: usize, rows: BTreeSet<usize>, why: &str) {
        let mut failures = self.failures.lock().expect("site failures");
        let failure = failures.entry(step).or_insert_with(|| SiteFailure { rows: BTreeMap::new(), reasons: Vec::new() });
        failure.rows.entry(layer).or_default().extend(rows);
        failure.reasons.push(format!("layer {layer}: {why}"));
    }

    /// What the site failed of step `step`, taken: none where it failed none
    /// of its requests.
    pub(super) fn take_failure(&self, step: u64) -> Option<SiteFailure> {
        self.failures.lock().expect("site failures").remove(&step)
    }

    /// Each group's tier records `views` address from now (between flights,
    /// or a growth's joined slot, which leaves every record a request names
    /// where it is), for every layer of the group. Returns the displaced
    /// `Records` so the caller can drop them outside `layer.tensors.write()`
    /// and any no-blocking-allocation scope.
    pub(super) fn address(&self, views: &[Vec<Records>]) -> Vec<Records> {
        let mut displaced = Vec::new();
        for layer in &self.layers {
            layer.tensors.write().expect("site tensors").address(&views[layer.group], &mut displaced);
        }
        displaced
    }

    /// Only the noticing worker dequeues requests. A worker cell is
    /// available once the previous task has released its held weights.
    pub(super) fn take(&self) -> bool {
        let mut took = false;
        for (cell, index, slot) in self.slots() {
            let layer = &self.layers[index];
            let cell_ref = &self.cells[cell];
            if cell_ref.answered.load(Ordering::Acquire) != cell_ref.taken.load(Ordering::Relaxed) {
                continue;
            }
            let Some(task) = layer.inbox.take(slot, layer.shape) else { continue };
            let step = task.step;
            // A step can visit the same cell more than once. Mark it busy
            // even when this request has the same step as the last one.
            assert_ne!(step, 0);
            cell_ref.answered.store(0, Ordering::Relaxed);
            self.mark(&self.cells[cell], NOTICED);
            // It serves none until answered whole ([`Self::publish`]).
            self.cells[cell].served.store(0, Ordering::Relaxed);
            self.cells[cell].rows.store(0, Ordering::Relaxed);
            self.cells[cell].took.store(0, Ordering::Relaxed);
            self.cells[cell].taken.store(step, Ordering::Release);
            took = true;
            // SAFETY: the acquire above verified `cell.answered == taken`, so no
            // worker holds a unit of this cell, and only the noticing worker
            // calls `take`.
            let work = unsafe { &mut *self.cells[cell].work.get() };
            layer.prepare(task, work);
            if work.experts.is_empty() {
                let task = work.task.take().expect("prepared site request");
                // SAFETY: this task was never issued. The producer owns
                // this entire [M,H] output until its reply.
                unsafe { std::ptr::write_bytes(task.output(), 0, task.rows() * layer.shape.hidden) };
                #[cfg(test)]
                layer.record_answer(&task, &work.requested);
                cell_ref.answered.store(step, Ordering::Release);
                task.finish(false);
            } else if self.closed.load(Ordering::Acquire) {
                self.failed(step, layer.layer, work.rows_named(), "the executor stopped serving");
                work.release_weights();
                let task = work.task.take().expect("prepared site request");
                cell_ref.answered.store(step, Ordering::Release);
                task.finish(true);
            } else {
                self.issue(cell);
            }
        }
        took
    }

    /// Each slot as (its cell, its site layer, its slot).
    fn slots(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let slots = self.layers.iter().enumerate().flat_map(|(index, layer)| (0..layer.shape.flight()).map(move |slot| (index, slot)));
        slots.enumerate().map(|(cell, (index, slot))| (cell, index, slot))
    }

    /// Issue the request already prepared in cell `index`, whose last request
    /// was answered (its slot was requested again), then announce it to every
    /// worker.
    fn issue(&self, index: usize) {
        let cell = &self.cells[index];
        let issue = self.issued.load(Ordering::Relaxed) + 1;
        // SAFETY: the cell's last request was answered (`Cell::answered`), and
        // `take` prepared `cell.work` before calling `issue`; no worker reads
        // it before claiming a unit of this issue, published below.
        let work = unsafe { cell.work() };
        // A sequence lock's write: no worker reads the cell's units as of
        // another issue.
        cell.progress.store(0, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        for (units, count) in cell.units.iter().zip(work.units()) {
            units.store(count, Ordering::Relaxed);
        }
        cell.step.store(work.step, Ordering::Relaxed);
        cell.progress.store(progress(issue, 0), Ordering::Release);
        self.mark(cell, ISSUED);
        self.order[(issue % self.cells.len() as u64) as usize].store(index, Ordering::Relaxed);
        self.open.fetch_add(1, Ordering::AcqRel);
        self.issued.store(issue, Ordering::Release);
    }

    /// Private launch storage follows the physical worker across stolen shares.
    pub(super) fn launch_scratch(&self) -> WorkerScratch {
        let bytes = self
            .programs
            .iter()
            .map(|p| p.scratch)
            .max()
            .unwrap_or_default();
        WorkerScratch {
            launch: vec![0; bytes],
            values: Default::default(),
        }
    }

    /// Serve as worker `worker`, which has finished with every issue up to
    /// `seen`: for each issue after it in order, claim a unit of its stage
    /// in progress ([`Self::advance`]) and run it. With no request open it
    /// reads two words, and while every request it may serve waits on units
    /// elsewhere it reads only the lines of their shares.
    pub(super) fn serve(
        &self,
        worker: usize,
        seen: &mut u64,
        scratch: &mut WorkerScratch,
    ) -> WorkerTurn {
        let issued = self.issued.load(Ordering::Acquire);
        // Every issue up to `issued` was counted open before it was
        // announced: none open, all of them are answered.
        if self.open.load(Ordering::Acquire) == 0 {
            *seen = issued;
            return WorkerTurn::Idle;
        }
        let mut served = WorkerTurn::Idle;
        for issue in *seen + 1..=issued {
            let cell =
                self.order[(issue % self.cells.len() as u64) as usize].load(Ordering::Relaxed);
            match self.advance(cell, issue, worker, scratch) {
                None if issue == *seen + 1 => *seen = issue,
                None => {}
                Some(WorkerTurn::Ran) => return WorkerTurn::Ran,
                Some(_) => served = WorkerTurn::Waiting,
            }
        }
        served
    }

    /// Worker `worker`'s part in issue `issue` of cell `cell`, none once it
    /// has none (the cell holds a later issue, or every stage is finished):
    /// a unit of its stage in progress claimed and run, its own share's
    /// first ([`Self::orders`]); else, once every share of the stage is
    /// complete, the stage finished, and past the last, the request
    /// answered; else waiting on units in progress elsewhere.
    fn advance(
        &self,
        cell: usize,
        issue: u64,
        worker: usize,
        scratch: &mut WorkerScratch,
    ) -> Option<WorkerTurn> {
        let cell = &self.cells[cell];
        let (stage, units) = cell.stage(issue)?;
        let lens = |share: usize| self::share(share, self.workers, units);
        for &share in &self.orders[worker] {
            let Some(at) = cell.shares[share].claim(issue, stage, lens(share).len()) else {
                continue;
            };
            // SAFETY: a unit of the issue is claimed, so it is not answered
            // before the unit completes.
            let work = unsafe { cell.work() };
            let output = work.task.as_ref().expect("issued site request").output();
            if work.error.get().is_none() {
                let mut program = self.programs[cell.layer].worker(&mut scratch.launch);
                // SAFETY: a stage starts only after every preceding unit has completed.
                if let Err(error) = unsafe {
                    work.run(
                        stage,
                        lens(share).start + at,
                        output,
                        &mut program,
                        &mut scratch.values,
                    )
                } {
                    let _ = work.error.set(error);
                }
            }
            cell.shares[share].complete(issue, stage);
            return Some(WorkerTurn::Ran);
        }
        if !self.orders[worker]
            .iter()
            .all(|&share| cell.shares[share].finished(issue, stage, lens(share).len()))
        {
            return Some(WorkerTurn::Waiting);
        }
        // Every worker that sees the stage finished may advance it; only one
        // whose read finds it not yet advanced writes the word. Skip any
        // subsequent empty stages (e.g. `JOIN` when `no_k_split` is set) so
        // no extra barrier round-trip is taken.
        let at = progress(issue, stage);
        let mut next = stage + 1;
        while next < STAGES && cell.units[next].load(Ordering::Relaxed) == 0 {
            next += 1;
        }
        if cell.progress.load(Ordering::Relaxed) == at
            && cell
                .progress
                .compare_exchange(
                    at,
                    progress(issue, next),
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
        {
            let now = self.began.elapsed().as_nanos() as u64;
            for finished in stage..next {
                cell.marks[STAGE_ENDS + finished].store(now, Ordering::Relaxed);
            }
            if next == STAGES {
                self.publish(cell);
            }
        }
        Some(WorkerTurn::Ran)
    }

    /// Answer `cell`'s request, every stage of it finished, as its one
    /// publisher: every output is written.
    fn publish(&self, cell: &Cell) {
        // SAFETY: its publisher, before the answer: no worker holds a unit of
        // it, and the noticing worker will not rewrite the cell before
        // `cell.answered` is stored below.
        let work = unsafe { &mut *cell.work.get() };
        let step = work.step;
        let failed = work.error.get().is_some();
        let experts = if failed { 0 } else { work.experts.len() as u64 };
        let rows = if failed { 0 } else { work.entry_rows.len() as u64 };
        if let Some(reason) = work.error.get() {
            self.failed(step, self.layers[cell.layer].layer, work.rows_named(), reason);
        }
        // Drop `HeldWeights` so slab views are unpinned before the cell is
        // released, while retaining all heap buffer capacities for reuse.
        work.release_weights();
        // Its path's terms, read before the answer lets the slot be
        // requested again (which rewrites the marks), counted as the answer
        // is written.
        let marks = cell.marks.each_ref().map(|mark| mark.load(Ordering::Relaxed));
        // The experts it served, which its step's completion counts: the
        // slot is not requested again before then.
        cell.served.store(experts, Ordering::Relaxed);
        cell.rows.store(rows, Ordering::Relaxed);
        cell.took.store((self.began.elapsed().as_nanos() as u64).saturating_sub(marks[NOTICED]), Ordering::Relaxed);
        // Nothing of the request is read once it is answered: the device may
        // then request the slot again, which rewrites the cell.
        // Out of the cell, the request frees it for the slot's next, which
        // the device makes only after the answer below.
        let task = work.task.take().expect("issued site request");
        #[cfg(test)]
        if !failed { self.layers[cell.layer].record_answer(&task, &work.requested); }
        cell.answered.store(step, Ordering::Release);
        task.finish(failed);
        if !failed { self.count(marks, experts); }
        self.open.fetch_sub(1, Ordering::AcqRel);
    }

    /// Mark `cell`'s request at point `point` of its path, now.
    fn mark(&self, cell: &Cell, point: usize) {
        cell.marks[point].store(self.began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Count an answered request whose path reached its points at `marks`,
    /// its answer written now.
    fn count(&self, marks: [u64; MARKS], experts: u64) {
        let now = self.began.elapsed().as_nanos() as u64;
        let ends = marks.iter().skip(1).copied().chain([now]);
        for (term, (start, end)) in marks.iter().zip(ends).enumerate() {
            self.served.terms[term].fetch_add(end.saturating_sub(*start), Ordering::Relaxed);
        }
        self.served.experts.fetch_add(experts, Ordering::Relaxed);
        self.served.requests.fetch_add(1, Ordering::Relaxed);
    }

    /// The experts site layer `index`'s request of step `step` served, their
    /// rows and its path's time, once the step has completed (the slot is
    /// not requested again before); none where the step requested none
    /// there.
    pub(super) fn sited(&self, index: usize, step: u64) -> (u64, u64, std::time::Duration) {
        let base = self.layers[..index].iter().map(|layer| layer.shape.flight()).sum::<usize>();
        let cell = &self.cells[base + (step % self.layers[index].shape.flight() as u64) as usize];
        match cell.taken.load(Ordering::Acquire) == step {
            true => (
                cell.served.load(Ordering::Acquire),
                cell.rows.load(Ordering::Relaxed),
                std::time::Duration::from_nanos(cell.took.load(Ordering::Relaxed)),
            ),
            false => (0, 0, std::time::Duration::ZERO),
        }
    }

    /// What its answered requests took since the load ([`SiteServed`]): a
    /// reading taken while requests are answered may count a request's
    /// terms before its count, which the next reading settles.
    pub(super) fn served(&self) -> SiteServed {
        SiteServed {
            requests: self.served.requests.load(Ordering::Relaxed),
            experts: self.served.experts.load(Ordering::Relaxed),
            terms: std::array::from_fn(|term| std::time::Duration::from_nanos(self.served.terms[term].load(Ordering::Relaxed))),
        }
    }

    /// Each request issued and not yet answered, as (site layer, step, each
    /// stage's units completed of its units): what the exchange's watchdog
    /// reports of the site (`Compute::report`).
    pub(super) fn progress(&self) -> Vec<(usize, u64, [(usize, usize); STAGES])> {
        let open = self.cells.iter().filter_map(|cell| {
            let (issue, stages) = progressed(cell.progress.load(Ordering::Acquire));
            let units = |stage: usize| cell.units[stage].load(Ordering::Relaxed);
            let done = |stage: usize| cell.shares.iter().map(|share| Share::count(share.done[stage].load(Ordering::Acquire), issue).unwrap_or(0)).sum();
            (issue > 0 && stages < STAGES).then(|| (cell.layer, cell.step.load(Ordering::Relaxed), std::array::from_fn(|stage| (done(stage), units(stage)))))
        });
        open.collect()
    }
}

/// The seconds the executor on `threads` takes to answer each of
/// `requests`, `(experts, rows each)`: `experts` distinct tier records of
/// `layer`, each named by `rows each` rows, from its sequence's store to its
/// answer, sampled ([`Sample::of`]) over every set of records no sample of
/// the request read before, as many as the tier's records hold (a request
/// of no entries as many times as one expert's), after one request whose
/// time is discarded (the pool's first pays its warm-up). A request of no entries (no experts,
/// or no rows) is the handshake alone: a request noticed and answered,
/// which has no stage work ([`Site::take`]). It runs on an executor of its
/// own over the layer alone (`SiteLayer::owned`), sized as the load's: the
/// cost function's CPU lines.
pub(crate) fn measure(
    layer: SiteLayer,
    threads: &super::ComputeThreads,
    requests: &[(usize, usize)],
) -> Result<Vec<magnitude_cost_model::Sample>, String> {
    let shape = layer.shape;
    let records = layer.tensors.read().expect("site tensors").up.count();
    for &(experts, rows) in requests {
        if experts > records.min(shape.choices) || rows > shape.rows {
            return Err(format!("a site measurement of {experts} experts by {rows} rows beyond the layer's"));
        }
    }
    let compute = super::HostCompute::start(vec![layer], threads)?;
    let handle = compute.handle();
    let _flight = handle.flight().expect("a site of one layer");
    let layer = &handle.layers()[0];
    let values = vec![0.5f32; shape.rows * shape.hidden];
    let mut step = 0u64;
    let warm_up = requests.first().map(|&request| (request, true));
    let measured = requests.iter().map(|&request| (request, false));
    warm_up
        .into_iter()
        .chain(measured)
        .map(|((experts, rows), discarded)| {
            let samples = match discarded {
                true => 1,
                false => records / experts.max(1),
            };
            let mut times = Vec::with_capacity(samples);
            for repeat in 0..samples {
                step += 1;
                let slot = shape.slot(step);
                let records = (0..experts).map(|expert| (repeat * experts + expert) % records).collect::<Vec<_>>();
                let entries = (0..experts * rows)
                    .map(|entry| (entry % rows, records[entry / rows], 1.0, records[entry / rows] % shape.experts))
                    .collect::<Vec<_>>();
                let task = layer.payload(step, &entries, &values);
                let began = std::time::Instant::now();
                layer.inbox.push(task).map_err(|_| "CPU site closed during measurement".to_owned())?;
                wait_site_ready(
                    || layer.ready(slot),
                    step,
                    || handle.is_stopped(),
                    std::time::Duration::from_secs(30),
                    || format!("the site measurement of {experts} experts by {rows} rows"),
                )?;
                times.push(began.elapsed().as_secs_f64());
            }
            Ok::<_, String>((discarded, times))
        })
        .filter(|measured| !matches!(measured, Ok((true, _))))
        .map(|measured| {
            let (_, times) = measured?;
            magnitude_cost_model::Sample::of(&times).ok_or_else(|| format!("a site measurement of {} samples has no resolution", times.len()))
        })
        .collect()
}

/// Wait for a site measurement slot to report `step` (ready) or `step | FAILED`,
/// bounded by `stopped()` and `timeout` so a stopped or stalled compute pool
/// can never wedge the caller in an unbounded spin loop.
fn wait_site_ready(
    mut ready: impl FnMut() -> u64,
    step: u64,
    mut stopped: impl FnMut() -> bool,
    timeout: std::time::Duration,
    context: impl FnOnce() -> String,
) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    const SPIN_BEFORE_YIELD: u32 = 0;
    #[cfg(not(target_os = "macos"))]
    const SPIN_BEFORE_YIELD: u32 = 1024;
    let began = std::time::Instant::now();
    let mut spins: u32 = 0;
    loop {
        match ready() {
            value if value == step => return Ok(()),
            value if value == step | FAILED => {
                return Err(format!("{} failed", context()));
            }
            _ => {}
        }
        if stopped() {
            return Err(format!("{} aborted: compute pool stopped", context()));
        }
        if began.elapsed() >= timeout {
            return Err(format!("{} timed out after {:?}", context(), timeout));
        }
        #[cfg(target_os = "macos")]
        {
            let _ = &mut spins;
            let _ = SPIN_BEFORE_YIELD;
            std::thread::sleep(std::time::Duration::from_micros(20));
        }
        #[cfg(not(target_os = "macos"))]
        {
            if spins < SPIN_BEFORE_YIELD {
                spins += 1;
                std::hint::spin_loop();
            } else {
                spins = 0;
                std::thread::yield_now();
            }
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod situ_precision_tests {
    use super::*;

    #[test]
    fn situ_uses_f32_caps_and_the_uncapped_sigmoid() {
        let (gate_cap, up_cap) = (1.003_f64, 1.005_f64);
        let limit = Some(GluLimit::softcap(gate_cap, up_cap).unwrap());
        let function = site_activation(0, limit).unwrap();
        assert_eq!(function, ActivationFunction::Silu);
        assert!(site_activation(3, None).is_err());
        assert!(site_activation(1, limit).is_err());
        let product = gated(function, limit);
        for (g, u) in [(-2.5_f64, 1.7_f64), (0.0, 0.0), (1.25, -0.75), (4.0, 3.0)] {
            let expected = gate_cap * (g / gate_cap).tanh() / (1.0 + (-g).exp())
                * (up_cap * (u / up_cap).tanh());
            let actual = f64::from(product(g as f32, u as f32));
            assert!((actual - expected).abs() < 2e-6, "{g}, {u}: {actual} vs {expected}");
        }
    }
}
