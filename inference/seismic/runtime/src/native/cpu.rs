//! The CPU native ABI. CPU native implementations are Rust compiled into the
//! binary; `seismic-build` wraps each entry's source in a typed context over
//! [`CpuInvocation`] and registers, per launch, one function per
//! instruction-set tier and dense element binding. Tuning parameters are
//! runtime values; weight operands reach kernels as components resolved for
//! the device's tier and the operand's representation.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use seismic_native_target::errors::ExecutionError;
use seismic_cpu::{NativeStep, NativeSteps};
use seismic_native_cpu::{Tier, WeightOperand};

use super::trace::host_seconds;
use super::timeline::{TimelineAction, TimelineKind};
use super::{Dispatch, DispatchList, LaunchGeometry, NativeRoute};
use crate::backends::CpuOpened;
use crate::backends::cpu_buffer;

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

/// The route-specific execution payload of one active CPU step.
enum StepKind<'a> {
    Legacy {
        function: CpuKernelFn,
        invocation: CpuInvocation<'a>,
    },
    Compiled {
        kernel: &'a seismic_codegen::cpu::CompiledCpuKernel,
        bufs: &'a [u64],
        words: &'a [u64],
        groups: [u32; 3],
        block_x: u32,
    },
}

/// One active launch of a submission as the pool runs it.
struct Step<'a> {
    kind: StepKind<'a>,
    items: u64,
    /// The three 32-bit group counts an earlier launch wrote, read when the
    /// step runs (`NativeLaunch::grid`); `items` is then their bound.
    grid: Option<*const u32>,
    shared_bytes: u64,
    workers: usize,
}

// Work items only read the grid and bound buffers, which remain live across
// synchronous execution, and operate on disjoint output tiles.
unsafe impl Sync for Step<'_> {}

impl Step<'_> {
    /// The groups the step runs on each axis.
    fn groups(&self) -> [u64; 3] {
        match self.grid {
            // SAFETY: the grid is a live binding of three aligned words,
            // which the step only reads; the steps before it, which wrote
            // them, completed.
            Some(grid) => std::array::from_fn(|axis| u64::from(unsafe { grid.add(axis).read() })),
            None => match &self.kind {
                StepKind::Legacy { invocation, .. } => invocation.groups(),
                StepKind::Compiled { groups, .. } => groups.map(u64::from),
            },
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
        let [x, y, z] = step.groups();
        if matches!(step.kind, StepKind::Compiled { .. })
            && y > 1
            && x.saturating_mul(z) >= step.workers as u64
        {
            // Claim whole `(cx, cz)` columns atomically and sweep all `cy` locally
            // on one core so `W[cx]` stays 100% resident in private L2 across all M-tiles.
            x.saturating_mul(z)
        } else {
            x.saturating_mul(y).saturating_mul(z)
        }
    }

    fn run(&self, index: usize, item: u64, shared: &mut [u8]) {
        let step = &self.steps[index % self.steps.len()];
        let [x, y, z] = step.groups();
        if x == 0 || y == 0 || z == 0 {
            return;
        }
        match &step.kind {
            StepKind::Legacy {
                function,
                invocation,
            } => {
                // SAFETY: the route selected the function for a tier the device has
                // (`CpuRoute::tier`, validated at preparation).
                unsafe {
                    function(
                        invocation,
                        [item % x, (item / x) % y, item / (x * y)],
                        shared,
                    )
                };
            }
            StepKind::Compiled {
                kernel,
                bufs,
                words,
                block_x,
                ..
            } => {
                if y > 1 && x.saturating_mul(z) >= step.workers as u64 {
                    let cx = u32::try_from(item % x).expect("compiled CPU grid.x fits u32");
                    let cz = u32::try_from(item / x).expect("compiled CPU grid.z fits u32");
                    let y_end = u32::try_from(y).expect("compiled CPU grid.y fits u32");
                    for cy in 0..y_end {
                        // SAFETY: all bound buffers and words remain live across
                        // `executor.run_native`, and distinct CTAs operate on disjoint
                        // output tiles.
                        unsafe {
                            kernel.call(bufs, words, [cx, cy, cz], *block_x);
                        }
                    }
                } else {
                    let cy = u32::try_from(item % y).expect("compiled CPU grid.y fits u32");
                    let cx = u32::try_from((item / y) % x).expect("compiled CPU grid.x fits u32");
                    let cz = u32::try_from(item / (x * y)).expect("compiled CPU grid.z fits u32");
                    // SAFETY: all bound buffers and words remain live across
                    // `executor.run_native`, and distinct CTAs operate on disjoint
                    // output tiles.
                    unsafe {
                        kernel.call(bufs, words, [cx, cy, cz], *block_x);
                    }
                }
            }
        }
    }
}

/// Runs `repetitions` passes over `list`: as one pool job (one wake of the
/// pool, a barrier between consecutive launches), split into a job at each
/// timeline boundary where it has any, and at launch detail (`per_launch`)
/// into a job per launch, so a launch's interval is the device time of that
/// launch alone. Dispatches both hand-authored (`NativeRoute::Cpu`) and
/// 4-layer compiled (`NativeRoute::CompiledCpu`) launches seamlessly through
/// the same boundary walker. Returns the outcome, the interval the run took
/// and, at launch detail, each launch's interval in encode order (`None` for a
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
    let mut addresses = Vec::new();
    let mut encoded = Vec::with_capacity(list.count().saturating_mul(2));
    let calls = calls(
        list,
        &mut pointers,
        &mut storages,
        &mut weights,
        &mut addresses,
        &mut encoded,
    );
    let tables = Tables {
        pointers: &pointers,
        storages: &storages,
        weights: &weights,
        addresses: &addresses,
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
                    for (_, launch) in run.iter().flat_map(|call| launched(call, tables.encoded)) {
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

/// Route-specific buffer bindings for one call in [`Tables`].
enum CallBuffers {
    Legacy {
        range: std::ops::Range<usize>,
        scalars: *mut u64,
    },
    Compiled {
        range: std::ops::Range<usize>,
    },
}

/// One call of a submission: its dispatch, its buffer bindings in [`Tables`],
/// and the range of its launch-encoded flags in [`Tables::encoded`]
/// ([`DispatchList::encodes`]).
struct Call<'l> {
    dispatch: Dispatch<'l>,
    buffers: CallBuffers,
    encoded: std::ops::Range<usize>,
}

/// Each launch of `call` in `dispatch_order(rounds)` where the submission runs
/// it: active, and every launch condition it carries holding as the host holds
/// its words now; else `None`.
fn launched<'a>(
    call: &'a Call<'_>,
    encoded: &'a [bool],
) -> impl Iterator<Item = (usize, Option<&'a LaunchGeometry>)> + 'a {
    let call_encoded = &encoded[call.encoded.clone()];
    call.dispatch
        .kernel
        .abi
        .dispatch_order(call.dispatch.rounds)
        .map(|ordinal| {
            let launch = call.dispatch.launches[ordinal]
                .as_ref()
                .filter(|_| call_encoded[ordinal]);
            (ordinal, launch)
        })
}

/// The per-buffer tables of a submission's calls.
#[derive(Clone, Copy)]
struct Tables<'a> {
    pointers: &'a [*mut u8],
    /// Each buffer's storage name (`registry::storage_of`): what the CPU
    /// components and conversions read, the same for every operand recipe.
    storages: &'a [&'static str],
    weights: &'a [Option<WeightOperand>],
    /// Raw buffer addresses for `NativeRoute::CompiledCpu` dispatches.
    addresses: &'a [u64],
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

/// Every call of `list`, appending legacy calls' buffer addresses, storage
/// names and resolved weight components to `pointers`/`storages`/`weights`,
/// and compiled calls' raw buffer addresses to `addresses`.
fn calls<'l>(
    list: &'l impl DispatchList,
    pointers: &mut Vec<*mut u8>,
    storages: &mut Vec<&'static str>,
    weights: &mut Vec<Option<WeightOperand>>,
    addresses: &mut Vec<u64>,
    encoded: &mut Vec<bool>,
) -> Vec<Call<'l>> {
    let mut buffers = Vec::with_capacity(16);
    let mut calls = Vec::with_capacity(list.count());
    for index in 0..list.count() {
        buffers.clear();
        let dispatch = list.dispatch(index, &mut buffers);
        let call_buffers = match &dispatch.kernel.route {
            NativeRoute::Cpu(route) => {
                let first = pointers.len();
                pointers.extend(buffers.iter().map(|(allocation, offset)| {
                    let base = cpu_buffer(allocation).data_pointer().cast_mut();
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
                    cpu_buffer(slots).data_pointer().cast_mut().cast::<u64>()
                });
                CallBuffers::Legacy {
                    range: first..pointers.len(),
                    scalars,
                }
            }
            NativeRoute::CompiledCpu { .. } => {
                let first = addresses.len();
                addresses.extend(buffers.iter().map(|(allocation, offset)| {
                    let base = cpu_buffer(allocation).data_pointer();
                    // SAFETY: tensor views and scratch placements lie inside their
                    // allocations (checked when the views were formed).
                    unsafe { base.add(*offset as usize) as u64 }
                }));
                CallBuffers::Compiled {
                    range: first..addresses.len(),
                }
            }
            _ => unreachable!("CPU dispatch list only contains CPU routes"),
        };
        let encoded_first = encoded.len();
        encoded.extend((0..dispatch.launches.len()).map(|ordinal| list.encodes(index, ordinal)));
        calls.push(Call {
            dispatch,
            buffers: call_buffers,
            encoded: encoded_first..encoded.len(),
        });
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

/// Validate that a compiled CPU launch's static grid dimensions fit `u32`
/// without silent truncation. Indirect grids (`launch.grid.is_some()`) read
/// three `u32` words from device memory at run time and return `[0, 0, 0]`.
fn checked_compiled_groups(launch: &LaunchGeometry) -> Result<[u32; 3], ExecutionError> {
    if launch.grid.is_some() {
        return Ok([0, 0, 0]);
    }
    Ok([
        u32::try_from(launch.groups[0]).map_err(|_| {
            ExecutionError::SubmissionFailed("4-layer compiled CPU grid.x exceeds u32::MAX".into())
        })?,
        u32::try_from(launch.groups[1]).map_err(|_| {
            ExecutionError::SubmissionFailed("4-layer compiled CPU grid.y exceeds u32::MAX".into())
        })?,
        u32::try_from(launch.groups[2]).map_err(|_| {
            ExecutionError::SubmissionFailed("4-layer compiled CPU grid.z exceeds u32::MAX".into())
        })?,
    ])
}

/// Validate that a compiled CPU launch's total threadgroup size fits `u32`
/// without silent truncation or overflow.
fn checked_compiled_block_x(threads: [u64; 3]) -> Result<u32, ExecutionError> {
    threads[0]
        .checked_mul(threads[1])
        .and_then(|t| t.checked_mul(threads[2]))
        .map(|t| t.max(1))
        .and_then(|t| u32::try_from(t).ok())
        .ok_or_else(|| {
            ExecutionError::SubmissionFailed("4-layer compiled CPU block size exceeds u32::MAX".into())
        })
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
        match (&call.dispatch.kernel.route, &call.buffers) {
            (NativeRoute::Cpu(route), CallBuffers::Legacy { range, scalars }) => {
                for (ordinal, launch) in launched(call, tables.encoded) {
                    let Some(launch) = launch else { continue };
                    let function = &route.launches[ordinal];
                    let workers = &route.workers[ordinal];
                    let smt_row_dim = &route.smt_single_row_dim[ordinal];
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
                            call.dispatch.words,
                            &route.params,
                            *scalars,
                            launch.groups,
                            launch.threads,
                        )
                    };
                    steps.push(Step {
                        kind: StepKind::Legacy {
                            function: *function,
                            invocation,
                        },
                        items,
                        grid: launch.grid.map(|buffer| {
                            tables.pointers[range.start + call.dispatch.kernel.argument(buffer)]
                                .cast_const()
                                .cast()
                        }),
                        shared_bytes: launch.shared_bytes,
                        workers: smt_step_workers(
                            participants,
                            smt_participants,
                            *workers,
                            *smt_row_dim,
                            call.dispatch.words,
                            items,
                        ),
                    });
                }
            }
            (
                NativeRoute::CompiledCpu { launches, .. },
                CallBuffers::Compiled { range },
            ) => {
                let bufs = &tables.addresses[range.clone()];
                for (ordinal, launch) in launched(call, tables.encoded) {
                    let Some(launch) = launch else { continue };
                    let kernel = &launches[ordinal];
                    let items = launch.groups[0]
                        .checked_mul(launch.groups[1])
                        .and_then(|items| items.checked_mul(launch.groups[2]))
                        .ok_or_else(|| {
                            ExecutionError::SubmissionFailed(
                                "4-layer compiled CPU grid overflows".into(),
                            )
                        })?;
                    let groups = checked_compiled_groups(launch)?;
                    let block_x = checked_compiled_block_x(launch.threads)?;
                    // Memory-bound single-row decode (`groups[1] == 1`) with enough CTAs
                    // benefits from SMT sibling threads to double outstanding DRAM fills.
                    let step_workers = if launch.groups[1] == 1
                        && launch.grid.is_none()
                        && smt_participants > participants
                        && items >= (smt_participants as u64).saturating_mul(2)
                    {
                        smt_participants
                    } else {
                        participants
                    };
                    steps.push(Step {
                        kind: StepKind::Compiled {
                            kernel,
                            bufs,
                            words: call.dispatch.words,
                            groups,
                            block_x,
                        },
                        items,
                        grid: launch.grid.map(|buffer| {
                            bufs[call.dispatch.kernel.argument(buffer)] as *const u32
                        }),
                        shared_bytes: 0,
                        workers: step_workers,
                    });
                }
            }
            _ => unreachable!("CallBuffers matches NativeRoute by construction"),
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

    static ADD_TEN_VARIANTS: [super::CpuVariant; Tier::EVERY.len()] = {
        unsafe fn add_ten(inv: &super::CpuInvocation<'_>, _group: [u64; 3], _shared: &mut [u8]) {
            let n = inv.word(0) as usize;
            // SAFETY: test binds two disjoint `f32` buffers of length `n`.
            let src = unsafe { std::slice::from_raw_parts(inv.buffer(0).cast::<f32>(), n) };
            let dst = unsafe { std::slice::from_raw_parts_mut(inv.buffer(1).cast::<f32>(), n) };
            for i in 0..n {
                dst[i] = src[i] + 10.0;
            }
        }
        const TEMPLATE: super::CpuVariant = super::CpuVariant {
            tier: Tier::X86V2,
            elements: &[],
            function: add_ten,
        };
        let mut variants = [TEMPLATE; Tier::EVERY.len()];
        let mut i = 0;
        while i < variants.len() {
            variants[i].tier = Tier::EVERY[i];
            i += 1;
        }
        variants
    };

    static ADD_TEN_KERNELS: super::CpuNativeKernels = super::CpuNativeKernels {
        digest: "cpu-mixed-add-ten-test",
        elements: &[],
        launches: &[super::CpuLaunchVariants {
            kernel: "add_ten",
            variants: &ADD_TEN_VARIANTS,
        }],
    };

    fn prepare_legacy_add_ten(
        device: &std::sync::Arc<crate::api::device::DeviceInner>,
    ) -> std::sync::Arc<crate::api::kernel::NativePreparedAny> {
        use seismic_lang::checked::{
            NativeImplementation, SourceFile, SourceSet, check_source_with,
        };
        let src = "\
fn add_ten[N](x: &tensor[N] f32, out: &mut tensor[N] f32):
    return

native add_ten for cpu from \"add_ten.rs\":
    launch add_ten:
        threadgroups (1, 1, 1)
        threads_per_threadgroup (1, 1, 1)
";
        let module = check_source_with(
            SourceSet::new(vec![SourceFile {
                path: "add_ten.seismic".into(),
                text: src.into(),
            }]),
            &mut |_entry: &str, _native: &NativeImplementation| {
                Ok::<_, std::convert::Infallible>(Some(std::borrow::Cow::Borrowed("")))
            },
        )
        .expect("add_ten source checks");
        let entry = module.entry_named("add_ten").expect("add_ten entry");
        std::sync::Arc::new(crate::api::kernel::NativePreparedAny {
            inner: crate::native::NativePrepared::prepare(
                device,
                &module,
                entry,
                seismic_lang::entry::ElementBindings::default(),
                crate::native::NativeSpecialization::new(),
                Some(&ADD_TEN_KERNELS),
            )
            .expect("add_ten prepares"),
        })
    }

    fn prepare_compiled_scale_add(
        device: &std::sync::Arc<crate::api::device::DeviceInner>,
    ) -> std::sync::Arc<crate::api::kernel::NativePreparedAny> {
        use seismic_codegen::lower::LoweringContext;
        use seismic_lang::checked::{SourceFile, SourceSet, check_source};
        use seismic_lang::entry::ElementBindings;
        use seismic_loop_ir::AdmitContract;
        use seismic_schedule::ScheduleProgramOptions;
        let src = "\
fn cpu_scale_add[N](x: &tensor[N] f32, out: &mut tensor[N] f32, alpha: f32, beta: f32):
    parallel for i in 0..N:
        out[i] = x[i] * alpha + beta
";
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "cpu_scale_add.seismic".into(),
            text: src.into(),
        }]))
        .expect("cpu_scale_add checks");
        let info = module
            .entries()
            .iter()
            .find(|e| e.name == "cpu_scale_add")
            .expect("cpu_scale_add entry");
        let logical = module
            .entry(info.id, &ElementBindings::new())
            .expect("instantiate cpu_scale_add");
        let (prepared, _artifact) = crate::api::kernel::prepare_from_logical_entry(
            device,
            &module,
            info.id,
            &logical,
            AdmitContract::Standard,
            1,
            &ScheduleProgramOptions::for_tests(),
            &LoweringContext::default(),
        )
        .expect("prepare compiled CPU kernel");
        std::sync::Arc::new(prepared)
    }

    fn open_test_cpu_device() -> std::sync::Arc<crate::api::device::DeviceInner> {
        let store = std::sync::Arc::new(crate::artifacts::ProgramStore::new(
            std::sync::Arc::new(crate::artifacts::MemoryStore::default()),
        ));
        crate::devices::Devices::discover(&[])
            .expect("device discovery")
            .open_backend_with(
                seismic_lang::registry::BackendName::Cpu,
                crate::artifacts::DeviceOptions {
                    artifacts: Some(store),
                    graph_cost: None,
                },
            )
            .expect("open CPU device")
    }

    fn read_f32s(tensor: &crate::api::tensor::TensorInner) -> Vec<f32> {
        tensor
            .read_to_host()
            .expect("read tensor")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn compiled_cpu_honors_wait_and_terminal_signal_timelines() {
        use std::sync::Arc;
        use std::time::Duration;
        use crate::api::kernel::{EncodedScalar, EncodedWorkflowArgs};
        use crate::api::tensor::TensorInner;
        use crate::memory::Charges;
        use crate::native::graph::NativeGraphDraft;
        use crate::native::timeline::{Gate, Reached, Signal, TimelineHost, Wait};

        let device = open_test_cpu_device();
        let compiled = prepare_compiled_scale_add(&device);
        let f32s = seismic_lang::registry::dense(seismic_lang::types::DType::F32);
        let n = 16usize;

        let mut draft = NativeGraphDraft::new(&device);
        let dims = [("N", n as u64)];
        let x_port = draft.port_for(&compiled, "x", &dims).unwrap();
        let out_port = draft.port_for(&compiled, "out", &dims).unwrap();

        let wait_port = draft.timeline(Wait);
        let mut args = EncodedWorkflowArgs::new();
        args.push_result_tensor(x_port.reference());
        args.push_result_tensor(out_port.reference());
        args.push_scalar(EncodedScalar::from_f32(2.0));
        args.push_scalar(EncodedScalar::from_f32(1.0));
        draft.enqueue(&compiled, args).unwrap();
        let done_port = draft.timeline(Signal);

        let plan = Arc::new(draft.seal().expect("seal compiled CPU timeline graph"));
        let charges = Charges::tally(&device);

        let x_vals: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let x_bytes: Vec<u8> = x_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_dev = Arc::new(TensorInner::from_host(&charges, f32s, &[n as u64], &x_bytes).unwrap());
        let out_dev = Arc::new(TensorInner::zeros(&charges, f32s, &[n as u64]).unwrap());

        let gate = TimelineHost::<Gate>::new(&device).unwrap();
        let done = TimelineHost::<Reached>::new(&device).unwrap();

        let mut bindings = plan.bindings();
        bindings.set(&charges, x_port, x_dev).unwrap();
        bindings.set(&charges, out_port, out_dev.clone()).unwrap();
        bindings.set_timeline(wait_port, &gate, 1).unwrap();
        bindings.set_timeline(done_port, &done, 1).unwrap();

        let mut slot = plan.new_slot(&charges).unwrap();
        let outputs = plan.new_outputs(&charges).unwrap();

        let handle = std::thread::spawn(move || {
            let ready = slot.attach(bindings, outputs).unwrap();
            let (_outputs, completion) = ready.submit().expect("submit compiled CPU graph");
            completion.wait().expect("compiled CPU completion");
        });

        // Before `gate` is signalled, the wait timeline must block the launch
        // and the terminal signal must NOT have fired.
        assert!(
            !done.wait(1, Duration::from_millis(30)).unwrap(),
            "terminal signal must not fire before wait timeline is signalled"
        );

        gate.signal(1).unwrap();

        assert!(
            done.wait(1, Duration::from_secs(5)).unwrap(),
            "terminal signal must fire after compiled CPU launch completes"
        );
        handle.join().expect("worker thread joins cleanly");

        let got = read_f32s(&out_dev);
        let expected: Vec<f32> = x_vals.iter().map(|&v| v * 2.0 + 1.0).collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn mixed_legacy_and_compiled_cpu_command_lists_execute_in_order() {
        use std::sync::Arc;
        use std::time::Duration;
        use crate::api::kernel::{EncodedScalar, EncodedWorkflowArgs};
        use crate::api::tensor::TensorInner;
        use crate::memory::Charges;
        use crate::native::graph::NativeGraphDraft;
        use crate::native::timeline::{Reached, Signal, TimelineHost};

        let device = open_test_cpu_device();
        let legacy = prepare_legacy_add_ten(&device);
        let compiled = prepare_compiled_scale_add(&device);
        let f32s = seismic_lang::registry::dense(seismic_lang::types::DType::F32);
        let n = 16usize;
        let dims = [("N", n as u64)];
        let charges = Charges::tally(&device);

        let x_vals: Vec<f32> = (0..n).map(|i| (i as f32) + 1.0).collect();
        let x_bytes: Vec<u8> = x_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_dev = Arc::new(TensorInner::from_host(&charges, f32s, &[n as u64], &x_bytes).unwrap());

        // 1) Legacy-first: [Legacy (+10), Compiled (*2)] -> (x + 10) * 2
        {
            let mut draft = NativeGraphDraft::new(&device);
            let x_port = draft.port_for(&legacy, "x", &dims).unwrap();
            let mid = draft.local_for(&legacy, "out", &dims).unwrap();
            let out_port = draft.port_for(&compiled, "out", &dims).unwrap();

            let mut legacy_args = EncodedWorkflowArgs::new();
            legacy_args.push_result_tensor(x_port.reference());
            legacy_args.push_result_tensor(mid.reference());
            draft.enqueue(&legacy, legacy_args).unwrap();

            let mut compiled_args = EncodedWorkflowArgs::new();
            compiled_args.push_result_tensor(mid.reference());
            compiled_args.push_result_tensor(out_port.reference());
            compiled_args.push_scalar(EncodedScalar::from_f32(2.0));
            compiled_args.push_scalar(EncodedScalar::from_f32(0.0));
            draft.enqueue(&compiled, compiled_args).unwrap();

            let plan = Arc::new(draft.seal().expect("seal legacy-first mixed graph"));
            let out_dev = Arc::new(TensorInner::zeros(&charges, f32s, &[n as u64]).unwrap());
            let mut bindings = plan.bindings();
            bindings.set(&charges, x_port, x_dev.clone()).unwrap();
            bindings.set(&charges, out_port, out_dev.clone()).unwrap();

            let mut slot = plan.new_slot(&charges).unwrap();
            let outputs = plan.new_outputs(&charges).unwrap();
            let (_outputs, completion) = slot.attach(bindings, outputs).unwrap().submit().unwrap();
            completion.wait().unwrap();

            let got = read_f32s(&out_dev);
            let expected: Vec<f32> = x_vals.iter().map(|&v| (v + 10.0) * 2.0).collect();
            assert_eq!(got, expected);
        }

        // 2) Compiled-first with interior + terminal timelines: [Compiled (*2), Signal(1), Legacy (+10), Signal(2)]
        {
            let mut draft = NativeGraphDraft::new(&device);
            let x_port = draft.port_for(&compiled, "x", &dims).unwrap();
            let mid = draft.local_for(&compiled, "out", &dims).unwrap();
            let out_port = draft.port_for(&legacy, "out", &dims).unwrap();

            let mut compiled_args = EncodedWorkflowArgs::new();
            compiled_args.push_result_tensor(x_port.reference());
            compiled_args.push_result_tensor(mid.reference());
            compiled_args.push_scalar(EncodedScalar::from_f32(2.0));
            compiled_args.push_scalar(EncodedScalar::from_f32(0.0));
            draft.enqueue(&compiled, compiled_args).unwrap();
            let mid_signal = draft.timeline(Signal);

            let mut legacy_args = EncodedWorkflowArgs::new();
            legacy_args.push_result_tensor(mid.reference());
            legacy_args.push_result_tensor(out_port.reference());
            draft.enqueue(&legacy, legacy_args).unwrap();
            let end_signal = draft.timeline(Signal);

            let plan = Arc::new(draft.seal().expect("seal compiled-first mixed graph"));
            let out_dev = Arc::new(TensorInner::zeros(&charges, f32s, &[n as u64]).unwrap());
            let progress = TimelineHost::<Reached>::new(&device).unwrap();

            let mut bindings = plan.bindings();
            bindings.set(&charges, x_port, x_dev).unwrap();
            bindings.set(&charges, out_port, out_dev.clone()).unwrap();
            bindings.set_timeline(mid_signal, &progress, 1).unwrap();
            bindings.set_timeline(end_signal, &progress, 2).unwrap();

            let mut slot = plan.new_slot(&charges).unwrap();
            let outputs = plan.new_outputs(&charges).unwrap();
            let (_outputs, completion) = slot.attach(bindings, outputs).unwrap().submit().unwrap();
            completion.wait().unwrap();

            assert!(progress.wait(2, Duration::from_secs(1)).unwrap());
            let got = read_f32s(&out_dev);
            let expected: Vec<f32> = x_vals.iter().map(|&v| v * 2.0 + 10.0).collect();
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn checked_compiled_dimensions_reject_u32_overflow() {
        let make_launch = |groups: [u64; 3], threads: [u64; 3], grid: Option<usize>| super::LaunchGeometry {
            groups,
            threads,
            shared_bytes: 0,
            grid,
            barrier: None,
        };
        assert_eq!(
            super::checked_compiled_groups(&make_launch([u32::MAX as u64, 1, 2], [1, 1, 1], None)).unwrap(),
            [u32::MAX, 1, 2]
        );
        assert!(super::checked_compiled_groups(&make_launch([u32::MAX as u64 + 1, 1, 1], [1, 1, 1], None)).is_err());
        assert!(super::checked_compiled_groups(&make_launch([1, u32::MAX as u64 + 1, 1], [1, 1, 1], None)).is_err());
        assert!(super::checked_compiled_groups(&make_launch([1, 1, u32::MAX as u64 + 1], [1, 1, 1], None)).is_err());
        // Indirect grid reads u32 words at run time, so static bound does not need to fit u32.
        assert_eq!(
            super::checked_compiled_groups(&make_launch([u64::MAX, 1, 1], [1, 1, 1], Some(0))).unwrap(),
            [0, 0, 0]
        );

        assert_eq!(super::checked_compiled_block_x([256, 4, 1]).unwrap(), 1024);
        assert_eq!(super::checked_compiled_block_x([0, 0, 0]).unwrap(), 1);
        assert!(super::checked_compiled_block_x([u32::MAX as u64 + 1, 1, 1]).is_err());
        assert!(super::checked_compiled_block_x([1 << 20, 1 << 20, 1]).is_err());
    }

    static INC_ROUND_VARIANTS: [super::CpuVariant; Tier::EVERY.len()] = {
        unsafe fn inc_round(inv: &super::CpuInvocation<'_>, _group: [u64; 3], _shared: &mut [u8]) {
            let dst = unsafe { std::slice::from_raw_parts_mut(inv.buffer(0).cast::<u32>(), 1) };
            dst[0] += 1;
        }
        const TEMPLATE: super::CpuVariant = super::CpuVariant {
            tier: Tier::X86V2,
            elements: &[],
            function: inc_round,
        };
        let mut variants = [TEMPLATE; Tier::EVERY.len()];
        let mut i = 0;
        while i < variants.len() {
            variants[i].tier = Tier::EVERY[i];
            i += 1;
        }
        variants
    };

    static INC_ROUND_KERNELS: super::CpuNativeKernels = super::CpuNativeKernels {
        digest: "cpu-repeat-rounds-test",
        elements: &[],
        launches: &[super::CpuLaunchVariants {
            kernel: "inc_round",
            variants: &INC_ROUND_VARIANTS,
        }],
    };

    #[test]
    fn cpu_dispatch_executes_all_repeat_rounds() {
        use seismic_lang::checked::{
            NativeImplementation, SourceFile, SourceSet, check_source_with,
        };
        use crate::api::kernel::EncodedWorkflowArgs;
        use crate::api::tensor::TensorInner;
        use crate::memory::Charges;
        use crate::native::graph::NativeGraphDraft;

        let device = open_test_cpu_device();
        let src = "\
fn repeat_inc[N](out: &mut tensor[N] u32):
    return

native repeat_inc for cpu from \"repeat_inc.rs\":
    launch inc_round:
        threadgroups (1, 1, 1)
        threads_per_threadgroup (1, 1, 1)
";
        let module = check_source_with(
            SourceSet::new(vec![SourceFile {
                path: "repeat_inc.seismic".into(),
                text: src.into(),
            }]),
            &mut |_entry: &str, _native: &NativeImplementation| {
                Ok::<_, std::convert::Infallible>(Some(std::borrow::Cow::Borrowed("")))
            },
        )
        .expect("repeat_inc source checks");
        let entry = module.entry_named("repeat_inc").expect("repeat_inc entry");
        let mut inner = crate::native::NativePrepared::prepare(
            &device,
            &module,
            entry,
            seismic_lang::entry::ElementBindings::default(),
            crate::native::NativeSpecialization::new(),
            Some(&INC_ROUND_KERNELS),
        )
        .expect("repeat_inc prepares");
        std::sync::Arc::get_mut(&mut inner)
            .expect("unique prepared kernel")
            .abi
            .repeat = Some(seismic_lang::checked::NativeRepeat {
            first: 0,
            launches: 1,
            count: seismic_lang::checked::NativeNatExpr::Constant(5),
        });
        let kernel = std::sync::Arc::new(crate::api::kernel::NativePreparedAny { inner });

        let u32s = seismic_lang::registry::dense(seismic_lang::types::DType::U32);
        let charges = Charges::tally(&device);
        let out = std::sync::Arc::new(TensorInner::zeros(&charges, u32s, &[1]).unwrap());

        let mut draft = NativeGraphDraft::new(&device);
        let out_port = draft.port_for(&kernel, "out", &[("N", 1)]).unwrap();
        let mut args = EncodedWorkflowArgs::new();
        args.push_result_tensor(out_port.reference());
        draft.enqueue(&kernel, args).unwrap();
        let plan = std::sync::Arc::new(draft.seal().expect("seal repeat_inc"));

        let mut bindings = plan.bindings();
        bindings.set(&charges, out_port, out.clone()).unwrap();
        let mut slot = plan.new_slot(&charges).unwrap();
        let outputs = plan.new_outputs(&charges).unwrap();
        let (_outputs, completion) = slot.attach(bindings, outputs).unwrap().submit().unwrap();
        completion.wait().unwrap();

        let bytes = out.read_to_host().unwrap();
        let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        assert_eq!(count, 5, "CPU dispatch must execute all 5 repeat rounds");
    }
}
