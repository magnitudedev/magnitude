//! Exact sampling readout of the sharded vocabulary.
use super::readout::better_logit;
use crate::programs::native_target_graph::block_attn_res::prepare_kernel;
use magnitude_kernels::{draft_top_k, sample_rows};
use seismic::{
    BoundNativeGraphPlan, Charges, Element, NativeGraphOutputs, NativeGraphSequence,
    NativeGraphSlot, NativeKernel, NativePort, Tensor,
};

/// These lengths only affect the amount of information returned. They
/// never cap the model's requested top-k. A failed proof reads all scores.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SampleLayout {
    Shortlist,
    Ordered,
}

impl SampleLayout {
    /// Number of leading scores per active rank in the short layout.
    pub const SHORTLIST_LEN: u32 = 32;

    /// Entries with individual token IDs in the ordered layout. The rest
    /// of the 512 scores supply bounds on the mass of the tail.
    pub const ORDERED_HEAD_LEN: u32 = 64;

    pub(super) fn index(self) -> usize {
        match self {
            Self::Shortlist => 0,
            Self::Ordered => 1,
        }
    }

    pub(super) fn keep(self) -> u64 {
        match self {
            Self::Shortlist => u64::from(Self::SHORTLIST_LEN),
            Self::Ordered => 512,
        }
    }
}

/// Shared by every row class of a vocabulary shard. Bind both entries
/// while the loader still owns the checked module and the compiler pool.
pub(super) struct SampleKernels {
    width: u64,
    top: NativeKernel<draft_top_k::Entry>,
    validation: NativeKernel<sample_rows::Entry>,
}

impl SampleKernels {
    pub(super) fn prepare(device: &seismic::Device, width: u64) -> Result<Self, String> {
        if width < SampleLayout::Shortlist.keep() || width > i32::MAX as u64 {
            return Err("unsupported sample shard width".into());
        }
        Ok(Self {
            width,
            top: prepare_kernel(device, draft_top_k::native_entry(), &[])?,
            validation: prepare_kernel(device, sample_rows::native_entry(), &[("V", width)])?,
        })
    }
}

/// An inclusive interval for a known number of omitted scores. Includes
/// zero-mass tokens (minus infinity) when their ranks are unknown.
#[derive(Clone, Copy, Debug)]
pub struct Bin {
    pub low: f32,
    pub high: f32,
    pub count: u32,
}

pub struct CompactRow {
    pub candidates: Vec<(u32, f32)>,
    pub omitted: f32,
    pub missing: usize,
    /// If present, these intervals bound every finite omission.
    pub tail: Option<Vec<Bin>>,
}

impl Default for CompactRow {
    fn default() -> Self {
        Self {
            candidates: Vec::new(),
            omitted: f32::NEG_INFINITY,
            missing: 0,
            tail: None,
        }
    }
}

/// What the caller needs from the score tensors. The existing bool entry
/// points keep their argmax/full semantics. Only the serving sampler can
/// accept a smaller result, before these tensors are recycled.
pub enum LogitRequest<'a> {
    Argmax,
    Scores,
    Full,
    Sample(&'a mut dyn Consumer),
}

impl From<bool> for LogitRequest<'_> {
    fn from(collect_full_logits: bool) -> Self {
        if collect_full_logits {
            Self::Full
        } else {
            Self::Argmax
        }
    }
}

/// Only a successful consumption of all rows permits eliding full readback.
/// The original score tensors remain live until this callback returns.
pub trait Consumer {
    fn layout(&self) -> SampleLayout;
    fn choose(&mut self, rows: &[CompactRow]) -> bool;
}

impl CompactRow {
    fn winner(&self) -> Option<u32> {
        let mut best = (u32::MAX, f32::NEG_INFINITY);
        for &(id, v) in &self.candidates {
            if better_logit(v, id, best.1, best.0) {
                best = (id, v);
            }
        }
        (best.1 > self.omitted).then_some(best.0)
    }
}

/// A small optional graph belongs to the same row class as its readout.
/// Seismic owns the scratch allocations, host mapping and completion.
pub(super) struct SampleGraph {
    logits: NativePort,
    bound: BoundNativeGraphPlan,
    slot: NativeGraphSlot,
    outputs: Option<NativeGraphOutputs>,
    width: usize,
    ids: Tensor,
    values: Tensor,
    status: Tensor,
    layout: SampleLayout,
}

impl SampleGraph {
    pub(super) const MAX_ROWS: u64 = 8;
    // At most two CUDA passes for draft_top_k (one for narrow shards)
    // followed by the partition and merge passes of sample_rows.
    pub(super) const MAX_LAUNCHES: u64 = 4;

    /// A failed allocation on any rank drops only this attempt's new graphs.
    /// Pre-existing entries stay live and a later step can retry after reclaim.
    pub(super) fn prepare_missing<'a>(
        rows: u64,
        layout: SampleLayout,
        shards: impl Iterator<Item = (&'a mut Option<Self>, &'a Charges, &'a SampleKernels)>,
    ) -> Result<(), String> {
        let mut pending = Vec::new();
        for (slot, charges, kernels) in shards {
            if slot.is_none() {
                pending.push((slot, Self::new(charges, rows, layout, kernels)?));
            }
        }
        for (slot, graph) in pending {
            *slot = Some(graph);
        }
        Ok(())
    }

    fn new(
        charges: &Charges,
        rows: u64,
        layout: SampleLayout,
        kernels: &SampleKernels,
    ) -> Result<Self, String> {
        let width = kernels.width;
        let keep = layout.keep();
        if width < keep {
            return Err("unsupported sample shard width".into());
        }
        let mut graph = charges.device().native_graph();
        let logits = graph
            .port(Element::f32(), &[rows, width])
            .map_err(|e| e.to_string())?;
        let mut fixed = Vec::new();
        let mut add = |tensor: &Tensor| -> Result<NativePort, String> {
            let port = graph
                .port(tensor.element(), tensor.extents())
                .map_err(|e| e.to_string())?;
            fixed.push((port.clone(), tensor.clone()));
            Ok(port)
        };
        let ids = Tensor::shared(charges, Element::i32(), &[rows * keep, 2])
            .map_err(|e| e.to_string())?;
        let values =
            Tensor::shared(charges, Element::f32(), &[rows, keep]).map_err(|e| e.to_string())?;
        let status =
            Tensor::shared(charges, Element::i32(), &[rows, 2]).map_err(|e| e.to_string())?;
        let mut tokens = add(&ids)?;
        let mut scores = add(&values)?;
        let mut result = add(&status)?;
        let mask = add(
            &Tensor::zeros(charges, Element::u32(), &[rows, width.div_ceil(32)])
                .map_err(|e| e.to_string())?,
        )?;
        let flags =
            add(&Tensor::zeros(charges, Element::i32(), &[rows]).map_err(|e| e.to_string())?)?;
        let draws =
            add(&Tensor::zeros(charges, Element::u32(), &[rows, 6]).map_err(|e| e.to_string())?)?;
        graph
            .enqueue(
                &kernels.top,
                draft_top_k::WorkflowArgs {
                    logits: logits.tensor().into(),
                    candidates: tokens.tensor_mut().into(),
                    unary: scores.tensor_mut().into(),
                },
            )
            .map_err(|e| e.to_string())?;
        // draft_top_k deliberately ignores NaNs. The existing noiseless
        // sampler checks *every* logit, including masked or omitted ones.
        graph
            .enqueue(
                &kernels.validation,
                sample_rows::WorkflowArgs {
                    logits: logits.tensor().into(),
                    mask: mask.tensor().into(),
                    constrained: flags.tensor().into(),
                    draws: draws.tensor().into(),
                    result: result.tensor_mut().into(),
                },
            )
            .map_err(|e| e.to_string())?;
        // A launched-only node makes the entire combined decode graph
        // ineligible for replay. This plan has fixed shapes for the row
        // class and can be captured like the readout it follows.
        let plan = graph.seal().map_err(|e| e.to_string())?;
        let bindings: Vec<_> = fixed.iter().map(|(p, t)| (p, t)).collect();
        let bound = plan
            .bind_static(charges, &bindings)
            .map_err(|e| e.to_string())?;
        let slot = plan.new_slot(charges).map_err(|e| e.to_string())?;
        let outputs = Some(plan.new_outputs(charges).map_err(|e| e.to_string())?);
        Ok(Self {
            logits,
            bound,
            slot,
            outputs,
            width: width as usize,
            ids,
            values,
            status,
            layout,
        })
    }

    pub(super) fn queue(
        &mut self,
        charges: &Charges,
        logits: &Tensor,
        sequence: &mut NativeGraphSequence,
    ) -> Result<(), String> {
        let mut bindings = self.bound.bindings();
        bindings
            .set(charges, &self.logits, logits)
            .map_err(|e| e.to_string())?;
        let outputs = self.outputs.take().ok_or("missing sample graph outputs")?;
        let attached = self
            .slot
            .attach(bindings, outputs)
            .map_err(|e| e.to_string())?;
        self.outputs = Some(attached.queue(sequence).map_err(|e| e.to_string())?);
        Ok(())
    }

    pub(super) fn recycle(&mut self) -> Result<(), String> {
        let outputs = self.outputs.take().ok_or("missing sample graph outputs")?;
        self.outputs = Some(outputs.reuse().map_err(|e| e.to_string())?);
        Ok(())
    }

    fn append(&self, start: usize, rows: &mut [CompactRow]) -> Option<()> {
        let ids = self.ids.read_to_host().ok()?;
        let vals = self.values.read_to_host().ok()?;
        let status = self.status.read_to_host().ok()?;
        let word = |bytes: &[u8], i: usize| -> u32 {
            u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
        };
        let k = self.layout.keep() as usize;
        if vals.len() != rows.len() * k * 4 {
            return None;
        }
        let single = rows.len() == 1;
        for (i, row) in rows.iter_mut().enumerate() {
            match word(&status, 2 * i + 1) {
                0 => (),
                1 if !single => {
                    row.missing += self.width;
                    continue;
                }
                _ => return None,
            }
            let mut size = 0;
            let head = if self.layout == SampleLayout::Ordered {
                SampleLayout::ORDERED_HEAD_LEN as usize
            } else {
                k
            };
            for j in i * k..i * k + head {
                let score = f32::from_bits(word(&vals, j));
                if score == f32::NEG_INFINITY {
                    break;
                }
                let local = word(&ids, 2 * j) as usize;
                if !score.is_finite() || local >= self.width {
                    return None;
                }
                if size == 0 && word(&status, 2 * i) as usize != local {
                    return None;
                }
                row.candidates.push(((start + local) as u32, score));
                size += 1;
            }
            if size == 0 {
                return None;
            }
            row.missing += self.width - size;
            if size == head && self.width > head {
                let ceiling = row.candidates.last()?.1;
                row.omitted = row.omitted.max(ceiling);
                if self.layout == SampleLayout::Ordered {
                    // draft_top_k sorts the returned prefix. The two endpoints of
                    // a group bound every member, with the final cutoff bounding
                    // all unreported tokens. Minus infinity carries zero mass.
                    let tail = row.tail.get_or_insert_with(Vec::new);
                    let value = |j| f32::from_bits(word(&vals, i * k + j));
                    for first in (head..k).step_by(16) {
                        let high = value(first);
                        if high == f32::NEG_INFINITY {
                            break;
                        }
                        let end = (first + 16).min(k);
                        let low = value(end - 1);
                        if !(low <= high && high <= ceiling) {
                            return None;
                        }
                        tail.push(Bin {
                            low,
                            high,
                            count: (end - first) as u32,
                        });
                    }
                    let high = value(k - 1);
                    if self.width > k && high.is_finite() {
                        tail.push(Bin {
                            low: f32::NEG_INFINITY,
                            high,
                            count: (self.width - k) as u32,
                        });
                    }
                }
            }
        }
        Some(())
    }
}

/// Merge all rank prefixes in vocabulary order. The terminals remain alive
/// so a declined proof can use the original full logits on this same step.
pub(super) fn consume(
    vocab: usize,
    rows: usize,
    mut parts: Vec<(usize, &SampleGraph)>,
    consumer: &mut dyn Consumer,
) -> Option<Vec<u32>> {
    let mut compact: Vec<_> = (0..rows).map(|_| CompactRow::default()).collect();
    parts.sort_unstable_by_key(|p| p.0);
    let mut next = 0;
    for (start, graph) in parts {
        if start != next {
            return None;
        }
        next += graph.width;
        graph.append(start, &mut compact)?;
    }
    if next != vocab {
        return None;
    }
    let winners: Vec<_> = compact
        .iter()
        .map(CompactRow::winner)
        .collect::<Option<_>>()?;
    consumer.choose(&compact).then_some(winners)
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic::{BackendName, NativeQueue};

    #[test]
    fn native_shortlist_keeps_global_ids_cutoff_and_invalid_status_across_replay() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu).unwrap();
        let charges = Charges::tally(&device);
        assert!(SampleKernels::prepare(&device, 31).is_err());
        let kernels = SampleKernels::prepare(&device, 73).unwrap();
        assert!(SampleGraph::new(&charges, 2, SampleLayout::Ordered, &kernels).is_err());
        let mut graph = SampleGraph::new(&charges, 2, SampleLayout::Shortlist, &kernels).unwrap();
        let mut inputs = vec![f32::NEG_INFINITY; 146];
        for (i, v) in inputs[..73].iter_mut().enumerate() {
            *v = i as f32;
        }
        inputs[73 + 2] = 9.;
        inputs[73 + 3] = 9.;
        for bad in [None, Some(f32::NAN), Some(f32::INFINITY), None] {
            inputs[0] = bad.unwrap_or(0.);
            let raw = inputs
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>();
            let logits = Tensor::from_host(&charges, Element::f32(), &[2, 73], &raw).unwrap();
            let mut queue = device.native_sequence(NativeQueue::Compute);
            graph.queue(&charges, &logits, &mut queue).unwrap();
            queue.submit().unwrap().wait().unwrap();
            let mut rows = vec![CompactRow::default(), CompactRow::default()];
            let result = graph.append(111, &mut rows);
            graph.recycle().unwrap();
            if bad.is_some() {
                assert!(
                    result.is_none(),
                    "must not lose a nonfinite score outside the shortlist"
                );
                continue;
            }
            assert!(result.is_some());
            assert_eq!(rows[0].winner(), Some(183));
            assert_eq!(rows[1].winner(), Some(113));
            assert_eq!(rows[1].omitted, f32::NEG_INFINITY);
            assert_eq!(rows[1].candidates.len(), 2);
            let kept = rows[0].candidates.len();
            assert_eq!(kept, SampleLayout::Shortlist.keep() as usize);
            assert_eq!(rows[0].missing, 73 - kept);
            assert!(rows[0].omitted >= (72 - kept) as f32);
            assert!(rows[0].omitted < 53.0);
        }
    }

    #[test]
    fn native_ordered_groups_bound_every_unread_score_after_reuse() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu).unwrap();
        let charges = Charges::tally(&device);
        const WIDTH: usize = 1027;
        let planning = seismic::PlanningSession::begin();
        let kernels = SampleKernels::prepare(&device, WIDTH as u64).unwrap();
        device.release_formation_cache();
        let _ = planning.finish();
        for m in [1, 3] {
            let mut graph = SampleGraph::new(&charges, m, SampleLayout::Ordered, &kernels).unwrap();
            for len in [WIDTH, 78, 64, 1] {
                let ranked: Vec<_> = (0..WIDTH)
                    .map(|i| {
                        if i >= len {
                            f32::NEG_INFINITY
                        } else {
                            -((i / 3) as f32)
                        }
                    })
                    .collect();
                let mut values = ranked.clone();
                values.rotate_right(201);
                let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                let input = Tensor::from_host(
                    &charges,
                    Element::f32(),
                    &[m, WIDTH as u64],
                    &bytes.repeat(m as usize),
                )
                .unwrap();
                let mut seq = device.native_sequence(NativeQueue::Compute);
                graph.queue(&charges, &input, &mut seq).unwrap();
                seq.submit().unwrap().wait().unwrap();
                let mut out: Vec<_> = (0..m).map(|_| CompactRow::default()).collect();
                graph.append(17, &mut out).unwrap();
                graph.recycle().unwrap();
                for row in out {
                    assert_eq!(row.winner(), Some(218));
                    let head = row.candidates.len();
                    assert_eq!(head, 64.min(len));
                    assert_eq!(row.missing, WIDTH - head);
                    let mut at = head;
                    for bin in row.tail.unwrap_or_default() {
                        let end = at + bin.count as usize;
                        for &score in &ranked[at..end] {
                            assert!(
                                bin.low <= score && score <= bin.high && bin.high <= row.omitted
                            );
                        }
                        at = end;
                    }
                    assert!(ranked[at..].iter().all(|v| *v == f32::NEG_INFINITY));
                }
            }
        }
    }

    #[test]
    fn sample_graphs_publish_together_and_retry_after_a_late_failure() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu).unwrap();
        let charges = Charges::tally(&device);
        let wide = SampleKernels::prepare(&device, 513).unwrap();
        let narrow = SampleKernels::prepare(&device, 73).unwrap();
        let layout = SampleLayout::Ordered;
        let existing = SampleGraph::new(&charges, 1, layout, &wide).unwrap();
        let mut slots = [Some(existing), None, None];
        let first = slots[0].as_ref().unwrap().values.device_address();
        // Fail construction on the final shard after one successful allocation.
        let result = SampleGraph::prepare_missing(
            1,
            layout,
            slots
                .iter_mut()
                .zip([&wide, &wide, &narrow])
                .map(|(slot, kernels)| (slot, &charges, kernels)),
        );
        assert!(result.is_err());
        assert!(slots[1..].iter().all(Option::is_none));
        SampleGraph::prepare_missing(
            1,
            layout,
            slots.iter_mut().map(|slot| (slot, &charges, &wide)),
        )
        .unwrap();
        assert!(slots.iter().all(Option::is_some));
        assert_eq!(slots[0].as_ref().unwrap().values.device_address(), first);
    }

    #[test]
    fn cuda_sample_graph_is_recordable_in_whole_steps() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        if !crate::test_support::available(&catalog, BackendName::Cuda) {
            return;
        }
        let device = crate::test_support::open_backend(&catalog, BackendName::Cuda).unwrap();
        let charges = Charges::tally(&device);
        let planning = seismic::PlanningSession::begin();
        let width = 8195;
        let kernels = SampleKernels::prepare(&device, width).unwrap();
        device.release_formation_cache();
        let _ = planning.finish();
        let hold = device
            .hold_whole_step_graph(SampleGraph::MAX_LAUNCHES, 2)
            .unwrap();
        let mut live = Vec::new();
        for (layout, rows) in [
            (SampleLayout::Shortlist, 1),
            (SampleLayout::Ordered, SampleGraph::MAX_ROWS),
        ] {
            // Use a width that exercises both the parts and merge passes.
            let logits = (0..rows * width)
                .flat_map(|i| ((i % width) as f32).to_le_bytes())
                .collect::<Vec<_>>();
            let scores =
                Tensor::from_host(&charges, Element::f32(), &[rows, width], &logits).unwrap();
            let mut graph = SampleGraph::new(&charges, rows, layout, &kernels).unwrap();
            let mut queue = device.native_sequence(NativeQueue::Compute);
            graph.queue(&charges, &scores, &mut queue).unwrap();
            // A launched-only graph makes the incorporating sequence
            // ineligible. Catch that before submitting any rank barriers.
            let census = queue.whole_step_census().expect("cannot capture selection");
            assert_eq!(census.launches, SampleGraph::MAX_LAUNCHES);
            let compiled = queue.compile_whole_step(Some(&hold)).unwrap().ok().unwrap();
            // Keep both reservations alive on the same hold before replay.
            live.push((compiled, graph, rows, scores));
        }
        for (compiled, mut graph, rows, _scores) in live {
            for _ in 0..2 {
                compiled.launch().unwrap().wait().unwrap();
                let mut out: Vec<_> = (0..rows).map(|_| CompactRow::default()).collect();
                graph.append(17, &mut out).unwrap();
                for row in out {
                    assert_eq!(row.winner(), Some(17 + width as u32 - 1));
                }
            }
            drop(compiled);
            graph.recycle().unwrap();
        }
    }
}
