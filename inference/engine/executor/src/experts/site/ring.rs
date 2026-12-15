//! A site request borrows the graph's shared, contiguous planes until the
//! executor has produced all rows. The ring publishes them as one payload.
use super::{Requested, SiteShape};
use crate::experts::{ExpertBank, compute::Flight, transport};
use magnitude_family_contracts::WeightScope;
use seismic::{Element, Tensor, kernel};
use std::collections::VecDeque;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::task::Poll;

#[derive(Clone)]
pub(crate) struct CpuSiteJob {
    pub(crate) bank: Arc<ExpertBank>,
    layer: usize,
    rows: Tensor,
    assignments: Tensor,
    routes: Tensor,
    scores: Tensor,
    output: Tensor,
}

fn check_plane(
    name: &str,
    tensor: &Tensor,
    elements: &[Element],
    shape: [u64; 2],
) -> Result<(), String> {
    if !elements.contains(&tensor.element())
        || tensor.extents() != shape
        || tensor.strides() != [shape[1], 1]
        || tensor
            .shared_address()
            .is_none_or(|p| !p.as_ptr().cast::<u32>().is_aligned())
    {
        return Err(format!(
            "CPU site {name} requires a contiguous aligned shared {shape:?} plane, got {} {:?}",
            tensor.element().name(),
            tensor.extents()
        ));
    }
    Ok(())
}

impl CpuSiteJob {
    pub(crate) fn new(
        bank: Arc<ExpertBank>,
        scope: WeightScope,
        rows: Tensor,
        assignments: Tensor,
        routes: Tensor,
        scores: Tensor,
        output: Tensor,
    ) -> Result<Self, String> {
        let visit = bank.streamed_layer(scope)?;
        let layer = bank
            .site_compute()
            .layers()
            .iter()
            .position(|site| site.layer() == visit)
            .ok_or_else(|| format!("no admitted CPU site for {scope:?}"))?;
        let shape = bank.site_compute().layers()[layer].shape;
        let Some(&m) = rows
            .extents()
            .first()
            .filter(|&&m| m > 0 && m <= shape.rows as u64)
        else {
            return Err(format!(
                "CPU site {scope:?} rows outside measured range 1..={}",
                shape.rows
            ));
        };
        let row_shape = [m, shape.hidden as u64];
        let choices = [m, shape.choices as u64];
        let indices = &[Element::i32(), Element::u32()];
        check_plane("rows", &rows, &[Element::f32()], row_shape)?;
        check_plane("output", &output, &[Element::f32()], row_shape)?;
        check_plane("assignments", &assignments, indices, choices)?;
        check_plane("routes", &routes, indices, choices)?;
        check_plane("scores", &scores, &[Element::f32()], choices)?;
        Ok(Self {
            bank,
            layer,
            rows,
            assignments,
            routes,
            scores,
            output,
        })
    }

    pub(crate) fn reserve_and_bind(
        &self,
        ring: &kernel::RingHandle,
    ) -> Result<(kernel::LeaseHandle, Arc<kernel::CompletionOwner>), String> {
        transport::reserve_payload(ring, vec![("site_output".to_owned(), &self.output)])
    }

    /// Called only after the device has signalled this epoch. The step guard
    /// holds the placement and planes until the service has joined.
    pub(crate) fn submit(self, step: u64) -> Result<SiteCompletion, String> {
        let compute = self.bank.site_compute();
        let layer = &compute.layers()[self.layer];
        let count = self.rows.extents()[0] as usize * layer.shape.choices;
        let records = layer.tensors.read().expect("site tensors").up.count();
        // SAFETY: all three planes were validated together at bind time. The
        // ring acquire makes the device writes visible and this step's lease
        // excludes reuse until we publish the answer.
        let requested = unsafe {
            requests(
                words(&self.assignments, count),
                words(&self.routes, count),
                words(&self.scores, count),
                layer.shape,
                records,
            )?
        };
        if requested.is_empty() {
            // SAFETY: exclusive host-written output until Ready, including
            // when every choice was assigned to the device.
            unsafe {
                std::ptr::write_bytes(
                    output_ptr(&self.output),
                    0,
                    self.rows.extents()[0] as usize * layer.shape.hidden,
                );
            }
            return Ok(SiteCompletion::Empty);
        }
        let flight = compute.flight().ok_or("CPU site has no workers")?;
        let answer = Arc::new(Reply::default());
        layer
            .inbox
            .push(Task::new(step, self.rows, self.output, requested, Arc::clone(&answer)))
            .map_err(|_| "CPU site is closed".to_owned())?;
        compute.wake_noticer();
        Ok(SiteCompletion::Computing {
            answer,
            _flight: flight,
            _bank: self.bank,
        })
    }
}

unsafe fn words(tensor: &Tensor, count: usize) -> &[u32] {
    // SAFETY: the caller holds the signalled lease for a validated plane.
    unsafe { std::slice::from_raw_parts(tensor.shared_address().unwrap().as_ptr().cast(), count) }
}

fn output_ptr(tensor: &Tensor) -> *mut f32 {
    tensor
        .shared_address()
        .expect("validated site plane")
        .as_ptr()
        .cast()
}

fn requests(
    assignments: &[u32],
    routes: &[u32],
    scores: &[u32],
    shape: SiteShape,
    records: usize,
) -> Result<Vec<Requested>, String> {
    let mut entries = Vec::new();
    for (choice, &record) in assignments.iter().enumerate() {
        if record == u32::MAX {
            continue;
        }
        let (record, expert) = (record as usize, routes[choice] as usize);
        if record >= records || expert >= shape.experts {
            return Err(format!(
                "CPU choice {choice} names tier record {record}/{records}, expert {expert}/{}",
                shape.experts
            ));
        }
        entries.push(Requested {
            row: choice / shape.choices,
            record,
            weight: f32::from_bits(scores[choice]),
            expert,
        });
    }
    Ok(entries)
}

/// The worker publishes only after its final store. This is a local
/// completion word, never a second device-visible request channel.
#[derive(Default)]
pub(crate) struct Reply(AtomicU64);

impl Reply {
    pub(super) fn stamp(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }

    pub(super) fn publish(&self, step: u64, failed: bool) {
        let value = step | if failed { super::FAILED } else { 0 };
        let _ = self
            .0
            .fetch_update(Ordering::Release, Ordering::Relaxed, |prior| {
                ((prior & !super::FAILED) < step).then_some(value)
            });
    }
}

pub(crate) enum SiteCompletion {
    Empty,
    Computing {
        answer: Arc<Reply>,
        _flight: Flight,
        _bank: Arc<ExpertBank>,
    },
}

impl SiteCompletion {
    pub(crate) fn poll(&self) -> Poll<Result<(), String>> {
        let Self::Computing { answer, .. } = self else {
            return Poll::Ready(Ok(()));
        };
        match answer.stamp() {
            0 => Poll::Pending,
            stamp if stamp & super::FAILED != 0 => {
                Poll::Ready(Err("CPU site stopped before publishing a result".to_owned()))
            }
            _ => Poll::Ready(Ok(())),
        }
    }
}

impl Drop for SiteCompletion {
    fn drop(&mut self) {
        // A service unwind cannot leave a writer behind while the parent
        // releases the tier snapshot and recycles the output.
        while self.poll().is_pending() {
            std::thread::yield_now();
        }
    }
}

pub(super) struct Task {
    pub(super) step: u64,
    pub(super) rows: Tensor,
    pub(super) output: Tensor,
    pub(super) requested: Vec<Requested>,
    pub(super) answer: Arc<Reply>,
    published: bool,
}

impl Task {
    pub(super) fn new(
        step: u64,
        rows: Tensor,
        output: Tensor,
        requested: Vec<Requested>,
        answer: Arc<Reply>,
    ) -> Self {
        Self {
            step,
            rows,
            output,
            requested,
            answer,
            published: false,
        }
    }
    pub(super) fn rows(&self) -> usize {
        self.rows.extents()[0] as usize
    }
    pub(super) fn input(&self) -> *const f32 {
        output_ptr(&self.rows)
    }
    pub(super) fn output(&self) -> *mut f32 {
        output_ptr(&self.output)
    }
    pub(super) fn finish(mut self, failed: bool) {
        self.answer.publish(self.step, failed);
        self.published = true;
    }
}

impl Drop for Task {
    fn drop(&mut self) {
        if !self.published {
            self.answer.publish(self.step, true);
        }
    }
}

#[derive(Default)]
struct InboxState {
    closed: bool,
    queue: VecDeque<Task>,
}

#[derive(Default)]
pub(super) struct Inbox {
    pending: AtomicBool,
    state: Mutex<InboxState>,
}

impl Inbox {
    pub(super) fn push(&self, task: Task) -> Result<(), Task> {
        let mut state = self.state.lock().expect("CPU site inbox");
        if state.closed {
            return Err(task);
        }
        state.queue.push_back(task);
        self.pending.store(true, Ordering::Release);
        Ok(())
    }

    pub(super) fn close(&self) {
        let drained: Vec<Task> = {
            let mut state = self.state.lock().expect("CPU site inbox");
            state.closed = true;
            self.pending.store(false, Ordering::Release);
            state.queue.drain(..).collect()
        };
        for task in drained {
            task.finish(true);
        }
    }

    pub(super) fn take(&self, slot: usize, shape: SiteShape) -> Option<Task> {
        if !self.pending.load(Ordering::Acquire) {
            return None;
        }
        let mut state = self.state.lock().expect("CPU site inbox");
        let index = state
            .queue
            .iter()
            .position(|task| shape.slot(task.step) == slot)?;
        let task = state.queue.remove(index);
        self.pending.store(!state.queue.is_empty(), Ordering::Release);
        task
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> SiteShape {
        SiteShape {
            flight: 2,
            rows: 2,
            choices: 2,
            experts: 8,
            hidden: 64,
            features: 128,
            function: magnitude_family_contracts::ActivationFunction::Silu,
            limit: None,
            expert_output_norm: None,
            input_basis: None,
        }
    }

    #[test]
    fn request_preserves_choice_coordinates_and_skips_unassigned_experts() {
        let scores = [0.5f32, -1., 0.25, 0.75].map(f32::to_bits);
        let entries = requests(&[2, u32::MAX, 1, 2], &[7, 3, 4, 7], &scores, shape(), 3).unwrap();
        assert_eq!(
            entries
                .into_iter()
                .map(|e| (e.row, e.expert, e.record, e.weight))
                .collect::<Vec<_>>(),
            [(0, 7, 2, 0.5), (1, 4, 1, 0.25), (1, 7, 2, 0.75)],
        );
        assert!(
            requests(&[u32::MAX; 4], &[0; 4], &scores, shape(), 0)
                .unwrap()
                .is_empty()
        );
        assert!(requests(&[u32::MAX - 1], &[0], &scores, shape(), 3).is_err());
        assert!(requests(&[3], &[0], &scores, shape(), 3).is_err());
        assert!(requests(&[0], &[8], &scores, shape(), 3).is_err());
    }
}
