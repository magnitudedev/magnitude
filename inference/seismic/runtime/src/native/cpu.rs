//! The CPU native ABI. CPU native implementations are Rust compiled into the
//! binary; `seismic-build` wraps each entry's source in a typed context over
//! [`CpuInvocation`] and registers, per launch, one function per
//! instruction-set tier and dense element binding. Tuning parameters are
//! runtime values; weight operands reach kernels as components resolved for
//! the device's tier and the operand's representation.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use seismic_compiler::errors::ExecutionError;
use seismic_cpu::{NativeStep, NativeSteps};
use seismic_native_cpu::{Tier, WeightOperand};

use super::trace::host_seconds;
use super::timeline::{TimelineAction, TimelineKind};
use super::{Dispatch, DispatchList, LaunchGeometry, NativeRoute};
use crate::backends::CpuOpened;
use crate::driver::typed_buffer;

pub use seismic_native_cpu::abi::{
    CpuInvocation, CpuKernelFn, CpuLaunchVariants, CpuNativeKernels, CpuVariant,
};

/// A variant of every tier ([`Tier::EVERY`]) whose function never runs:
/// the launches of a test kernel that is formed, never run.
#[cfg(test)]
pub(crate) static UNRUN_VARIANTS: [CpuVariant; Tier::EVERY.len()] = {
    unsafe fn unused(_: &CpuInvocation<'_>, _: [u64; 3], _: &mut [u8]) {}
    const UNRUN: CpuVariant = CpuVariant {
        tier: Tier::X86V2,
        elements: &[],
        function: unused,
    };
    let mut variants = [UNRUN; Tier::EVERY.len()];
    let mut index = 0;
    while index < variants.len() {
        variants[index].tier = Tier::EVERY[index];
        index += 1;
    }
    variants
};

/// The CPU route of one prepared implementation.
#[derive(Clone)]
pub(crate) struct CpuRoute {
    pub(crate) opened: Arc<CpuOpened>,
    pub(crate) tier: Tier,
    /// One function per launch, for the route's tier and element binding.
    pub(crate) launches: Vec<CpuKernelFn>,
    /// Participants per launch; `0` is every participant.
    pub(crate) workers: Vec<usize>,
    /// For each launch, the `dispatch.words` index of logical row count `M` if
    /// the launch is a prepared packed-weight projection compute launch eligible
    /// for SMT sibling scaling when `M == 1`; `None` for staging, auxiliary, or
    /// non-projection launches.
    pub(crate) smt_single_row_dim: Vec<Option<usize>>,
    /// Values of the declared tuning parameters.
    pub(crate) params: Vec<u64>,
}

/// One active launch of a submission as the pool runs it.
struct Step<'a> {
    function: CpuKernelFn,
    invocation: CpuInvocation<'a>,
    items: u64,
    /// The three 32-bit group counts an earlier launch wrote, read when the
    /// step runs (`NativeLaunch::grid`); `items` is then their bound.
    grid: Option<*const u32>,
    shared_bytes: u64,
    workers: usize,
}

// Work items only read the grid, which the steps before them wrote.
unsafe impl Sync for Step<'_> {}

impl Step<'_> {
    /// The groups the step runs on each axis.
    fn groups(&self) -> [u64; 3] {
        match self.grid {
            // SAFETY: the grid is a live binding of three aligned words,
            // which the step only reads; the steps before it, which wrote
            // them, completed.
            Some(grid) => std::array::from_fn(|axis| u64::from(unsafe { grid.add(axis).read() })),
            None => self.invocation.groups(),
        }
    }
}

/// The active launches of one pass over a submission's calls, repeated.
struct Steps<'a> {
    steps: Vec<Step<'a>>,
    repetitions: usize,
}

impl NativeSteps for Steps<'_> {
    fn count(&self) -> usize {
        self.steps.len() * self.repetitions
    }

    fn step(&self, index: usize) -> NativeStep {
        let step = &self.steps[index % self.steps.len()];
        NativeStep {
            items: step.items,
            shared_bytes: step.shared_bytes,
            workers: step.workers,
        }
    }

    fn items(&self, index: usize) -> u64 {
        let step = &self.steps[index % self.steps.len()];
        step.groups().iter().product()
    }

    fn run(&self, index: usize, item: u64, shared: &mut [u8]) {
        let step = &self.steps[index % self.steps.len()];
        let [x, y, _] = step.groups();
        // SAFETY: the route selected the function for a tier the device has
        // (`CpuRoute::tier`, validated at preparation).
        unsafe {
            (step.function)(
                &step.invocation,
                [item % x, (item / x) % y, item / (x * y)],
                shared,
            )
        };
    }
}

/// Runs `repetitions` passes over `list`: as one pool job (one wake of the
/// pool, a barrier between consecutive launches), split into a job at each
/// timeline boundary where it has any, and at launch detail (`per_launch`)
/// into a job per launch, so a launch's interval is the device time of that
/// launch alone. Returns the outcome, the interval the run took and, at
/// launch detail, each launch's interval in encode order (`None` for a
/// launch it does not run, [`launched`]), on the [`host_seconds`] clock.
pub(super) fn run(
    opened: &Arc<CpuOpened>,
    list: &impl DispatchList,
    repetitions: usize,
    per_launch: bool,
) -> (Result<(), ExecutionError>, (f64, f64), Option<Vec<Option<(f64, f64)>>>) {
    let executor = opened.executor();
    let capacity = list.count().saturating_mul(8);
    let mut pointers = Vec::with_capacity(capacity);
    let mut storages = Vec::with_capacity(capacity);
    let mut weights = Vec::with_capacity(capacity);
    let mut encoded = Vec::with_capacity(list.count().saturating_mul(2));
    let calls = calls(list, &mut pointers, &mut storages, &mut weights, &mut encoded);
    let tables = Tables {
        pointers: &pointers,
        storages: &storages,
        weights: &weights,
        encoded: &encoded,
    };
    let now = host_seconds();
    if !per_launch && !list.has_timelines() {
        let (outcome, interval) = match steps(&calls, tables, executor.workers(), executor.smt_workers()) {
            Ok(steps) if steps.is_empty() => (Ok(()), (now, now)),
            Ok(steps) => executor.run_native(&Steps { steps, repetitions }, host_seconds),
            Err(error) => (Err(error), (now, now)),
        };
        return (outcome, interval, None);
    }
    let job = |steps| {
        executor.run_native(
            &Steps {
                steps,
                repetitions: 1,
            },
            host_seconds,
        )
    };
    // The calls between job boundaries run as pool jobs of their own; at a
    // timeline boundary this thread waits for, or signals, its timelines.
    let mut launches = per_launch.then(Vec::new);
    let mut end = now;
    for _ in 0..repetitions {
        let mut first = 0;
        for boundary in 0..=calls.len() {
            let operations = list.timelines(boundary);
            if operations.is_empty() && boundary < calls.len() && !per_launch {
                continue;
            }
            let run = &calls[first..boundary];
            first = boundary;
            let steps = match steps(run, tables, executor.workers(), executor.smt_workers()) {
                Ok(steps) => steps,
                Err(error) => return (Err(error), (now, end), launches),
            };
            match &mut launches {
                None if steps.is_empty() => {}
                None => {
                    let (outcome, (_, finished)) = job(steps);
                    end = finished;
                    if outcome.is_err() {
                        return (outcome, (now, end), None);
                    }
                }
                Some(intervals) => {
                    let mut steps = steps.into_iter();
                    for launch in run.iter().flat_map(|call| launched(call, tables.encoded)) {
                        if launch.is_none() {
                            intervals.push(None);
                            continue;
                        }
                        let step = steps.next().expect("every active launch forms a step");
                        let (outcome, interval) = job(vec![step]);
                        intervals.push(Some(interval));
                        end = interval.1;
                        if outcome.is_err() {
                            return (outcome, (now, end), launches);
                        }
                    }
                }
            }
            for operation in operations {
                let TimelineKind::Cpu(timeline) = operation.timeline.kind() else {
                    unreachable!("a run binds timelines of its own device");
                };
                match operation.action {
                    TimelineAction::Wait => timeline.wait_unbounded(operation.value),
                    TimelineAction::Signal => timeline.signal(operation.value),
                }
            }
        }
    }
    (Ok(()), (now, end), launches)
}

/// One call of a submission: its dispatch, the range of its buffers in the
/// [`Tables`], its scalar-result storage, and the range of its launch-encoded
/// flags in [`Tables::encoded`] ([`DispatchList::encodes`]).
type Call<'l> = (Dispatch<'l>, std::ops::Range<usize>, *mut u64, std::ops::Range<usize>);

/// Each launch of `call` by ordinal where the submission runs it: active,
/// and every launch condition it carries holding as the host holds its
/// words now; else `None`.
fn launched<'a>(call: &'a Call<'_>, encoded: &'a [bool]) -> impl Iterator<Item = Option<&'a LaunchGeometry>> {
    let (dispatch, _, _, range) = call;
    dispatch
        .launches
        .iter()
        .zip(&encoded[range.clone()])
        .map(|(launch, &encoded)| launch.as_ref().filter(|_| encoded))
}

/// The per-buffer tables of a submission's calls.
#[derive(Clone, Copy)]
struct Tables<'a> {
    pointers: &'a [*mut u8],
    /// Each buffer's storage name (`registry::storage_of`): what the CPU
    /// components and conversions read, the same for every operand recipe.
    storages: &'a [&'static str],
    weights: &'a [Option<WeightOperand>],
    encoded: &'a [bool],
}

/// Precomputed `(storage_name, WeightOperand)` table for `tier`, built once
/// from the static representation registry so `calls` never linearly scans the
/// registry or re-resolves weight components on every submission.
fn representation_table(
    tier: Tier,
) -> &'static HashMap<&'static str, (&'static str, Option<WeightOperand>)> {
    static TABLES: OnceLock<Vec<(Tier, HashMap<&'static str, (&'static str, Option<WeightOperand>)>)>> =
        OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        Tier::EVERY
            .iter()
            .copied()
            .map(|tier| {
                let map = seismic_lang::registry::representations()
                    .iter()
                    .map(|info| {
                        let storage = seismic_lang::registry::representation_info(
                            seismic_lang::registry::storage_of(info.id),
                        )
                        .name;
                        let weight = WeightOperand::of(tier, info.id);
                        (info.name, (storage, weight))
                    })
                    .collect();
                (tier, map)
            })
            .collect()
    });
    &tables
        .iter()
        .find(|(candidate, _)| *candidate == tier)
        .expect("every CPU tier is in Tier::EVERY")
        .1
}

#[inline(always)]
fn resolve_representation(
    table: &HashMap<&'static str, (&'static str, Option<WeightOperand>)>,
    name: &'static str,
) -> (&'static str, Option<WeightOperand>) {
    if name == "bytes" {
        return ("bytes", None);
    }
    table.get(name).copied().unwrap_or((name, None))
}

/// Every call of `list`, appending the calls' buffer addresses to
/// `pointers`, their storage names to `storages` and their resolved weight
/// components to `weights`.
fn calls<'l>(
    list: &'l impl DispatchList,
    pointers: &mut Vec<*mut u8>,
    storages: &mut Vec<&'static str>,
    weights: &mut Vec<Option<WeightOperand>>,
    encoded: &mut Vec<bool>,
) -> Vec<Call<'l>> {
    type Cpu = seismic_cpu::Cpu;
    type Executor = seismic_cpu::Executor;
    let mut buffers = Vec::with_capacity(16);
    let mut calls = Vec::with_capacity(list.count());
    for index in 0..list.count() {
        buffers.clear();
        let dispatch = list.dispatch(index, &mut buffers);
        let NativeRoute::Cpu(route) = &dispatch.kernel.route else {
            unreachable!("one device has one native route");
        };
        let first = pointers.len();
        pointers.extend(buffers.iter().map(|(allocation, offset)| {
            let base = typed_buffer::<Cpu, Executor>(allocation).data_pointer();
            // SAFETY: tensor views and scratch placements lie inside their
            // allocations (checked when the views were formed).
            unsafe { base.add(*offset as usize) }
        }));
        let table = representation_table(route.tier);
        for representation in dispatch.representations {
            let (storage, weight) = resolve_representation(table, representation);
            storages.push(storage);
            weights.push(weight);
        }
        // An entry without scalar results is passed no slots.
        let scalars = dispatch.kernel.scalar_slots().map_or(std::ptr::null_mut(), |slots| {
            typed_buffer::<Cpu, Executor>(slots).data_pointer().cast::<u64>()
        });
        let encoded_first = encoded.len();
        encoded.extend((0..dispatch.launches.len()).map(|ordinal| list.encodes(index, ordinal)));
        calls.push((dispatch, first..pointers.len(), scalars, encoded_first..encoded.len()));
    }
    calls
}

/// Resolves the worker count for one CPU native launch: uses `declared_workers`
/// when explicitly pinned (`> 0`), scales to `smt_participants` only for a
/// prepared packed-weight projection compute launch at logical `M == 1` with
/// enough work items, and otherwise stays on `participants` physical cores.
pub(super) fn smt_step_workers(
    participants: usize,
    smt_participants: usize,
    declared_workers: usize,
    smt_row_dim: Option<usize>,
    words: &[u64],
    items: u64,
) -> usize {
    if declared_workers > 0 {
        return declared_workers;
    }
    if smt_participants > participants
        && smt_row_dim.is_some_and(|dim| words.get(dim).copied() == Some(1))
        && items >= smt_participants as u64
    {
        smt_participants
    } else {
        participants
    }
}

/// The launches of `calls` the submission runs ([`launched`]) on a pool of
/// `participants` physical cores (and up to `smt_participants` including SMT
/// siblings for prepared single-row packed-weight projection compute launches).
fn steps<'a>(
    calls: &'a [Call<'_>],
    tables: Tables<'a>,
    participants: usize,
    smt_participants: usize,
) -> Result<Vec<Step<'a>>, ExecutionError> {
    let mut steps = Vec::with_capacity(calls.len().saturating_mul(2));
    for call in calls {
        let (dispatch, range, scalars, _) = call;
        let NativeRoute::Cpu(route) = &dispatch.kernel.route else {
            unreachable!("one device has one native route");
        };
        for (((function, workers), smt_row_dim), launch) in route
            .launches
            .iter()
            .zip(&route.workers)
            .zip(&route.smt_single_row_dim)
            .zip(launched(call, tables.encoded))
        {
            let Some(launch) = launch else { continue };
            let items = launch.groups[0]
                .checked_mul(launch.groups[1])
                .and_then(|items| items.checked_mul(launch.groups[2]))
                .ok_or_else(|| {
                    ExecutionError::SubmissionFailed("native CPU grid overflows".into())
                })?;
            // SAFETY: every bound allocation and scalar-slot buffer outlives
            // this synchronous launch, scalar_results is sized to the checked
            // schema, and work items write disjoint regions.
            let invocation = unsafe {
                CpuInvocation::new(
                    &tables.pointers[range.clone()],
                    &tables.storages[range.clone()],
                    &tables.weights[range.clone()],
                    dispatch.words,
                    &route.params,
                    *scalars,
                    launch.groups,
                    launch.threads.map(u64::from),
                )
            };
            steps.push(Step {
                function: *function,
                invocation,
                items,
                grid: launch.grid.map(|buffer| {
                    tables.pointers[range.start + dispatch.kernel.argument(usize::from(buffer))].cast_const().cast()
                }),
                shared_bytes: u64::from(launch.shared_bytes),
                workers: smt_step_workers(
                    participants,
                    smt_participants,
                    *workers,
                    *smt_row_dim,
                    dispatch.words,
                    items,
                ),
            });
        }
    }
    Ok(steps)
}

#[cfg(test)]
mod tests {
    use super::{representation_table, resolve_representation, smt_step_workers};
    use seismic_native_cpu::{Tier, WeightOperand};

    #[test]
    fn resolve_representation_matches_registry_and_weight_operand() {
        let tier = Tier::detected().unwrap_or(Tier::X86V2);
        let table = representation_table(tier);
        for name in ["bytes", "f32", "bf16", "q4k@rows8", "unregistered"] {
            let expected_element = seismic_lang::registry::representation(name);
            let expected_storage = expected_element.map_or(name, |element| {
                seismic_lang::registry::representation_info(
                    seismic_lang::registry::storage_of(element),
                )
                .name
            });
            let expected_weight = expected_element.and_then(|element| WeightOperand::of(tier, element));
            let (storage, weight) = resolve_representation(table, name);
            assert_eq!(storage, expected_storage, "storage mismatch for {name}");
            assert_eq!(weight.is_some(), expected_weight.is_some(), "weight presence mismatch for {name}");
        }
    }

    #[test]
    fn smt_worker_selection_gates_on_prepared_single_row_projection() {
        // Eligible prepared packed projection compute launch at M == 1.
        assert_eq!(smt_step_workers(8, 16, 0, Some(0), &[1, 2560], 64), 16);
        // Multi-row prefill/verify (M > 1) stays on physical cores.
        assert_eq!(smt_step_workers(8, 16, 0, Some(0), &[2, 2560], 64), 8);
        assert_eq!(smt_step_workers(8, 16, 0, Some(0), &[847, 2560], 96), 8);
        // Ineligible staging / setup / auxiliary launch (`smt_row_dim == None`) stays physical.
        assert_eq!(smt_step_workers(8, 16, 0, None, &[1, 2560], 64), 8);
        // Explicitly pinned workers are respected unchanged.
        assert_eq!(smt_step_workers(8, 16, 4, Some(0), &[1, 2560], 64), 4);
        // Too few work items stays on physical cores.
        assert_eq!(smt_step_workers(8, 16, 0, Some(0), &[1, 2560], 8), 8);
    }
}
