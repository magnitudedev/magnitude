//! Live step graph tests. Keep input and output allocations alive across
//! replays so changing either the input bytes or a scalar exercises rebinding.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use seismic::kernel::{
    BindingGenerations, CompiledStepPlan, ComposedStepGraphBuilder, DispatchEncoder,
    FormedCompiledKernel, NodeWorkloadMetrics, RowRegime, StepCompletion, StepExecutionMode,
    StepGraphError, StepLaunchNode, StepNodeAction, StepNodeId, StepNodeKind,
};
use seismic::memory::{Change, Entry, Refused, Store, Tally, Wiring};
use seismic::{
    BackendName, Charges, Device, Devices, Element, GraphCost, PrecisionContract, StoreIdentity,
    Tensor,
};
use seismic_lang::program::{DeviceId, StagedBindings};
use seismic_native_tests::{every_device, fresh_device, ROUTE_SOURCE};

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn tensor(charges: &Charges, shape: &[u64], values: &[f32]) -> Tensor {
    Tensor::from_host(charges, Element::f32(), shape, &bytes(values)).unwrap()
}

fn form(device: &Device, entry: &str) -> Arc<FormedCompiledKernel> {
    device
        .form_entry(
            ROUTE_SOURCE,
            entry,
            &StagedBindings::default(),
            PrecisionContract::Exact,
            RowRegime::General,
        )
        .unwrap()
}

fn arguments<'a>(x: &'a Tensor, out: &'a Tensor, factor: Option<f32>) -> DispatchEncoder<'a> {
    let mut args = DispatchEncoder::with_capacity(3, 0);
    args.push_tensor("x", x, false);
    if let Some(value) = factor {
        args.push_scalar_f32("factor", value);
    }
    args.push_tensor("out", out, true);
    args
}

fn launch_plan(
    charges: &Charges,
    kernel: &FormedCompiledKernel,
    nodes: u32,
    capture: bool,
) -> CompiledStepPlan {
    let prepared = kernel.prepared();
    let mut graph = ComposedStepGraphBuilder::new();
    graph.set_graph_captured(capture);
    for i in 0..nodes {
        graph
            .add_node(StepLaunchNode {
                id: StepNodeId(i),
                name: format!("{}_{i}", prepared.entry_name()),
                device: DeviceId(0),
                predecessors: i.checked_sub(1).map(StepNodeId).into_iter().collect(),
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads: vec![],
                    scratch_writes: vec![],
                    external_writes: vec![],
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .unwrap();
    }
    seismic::step::compile(graph.finalize().unwrap(), charges).expect("compile step on its owning device")
}

fn actions<'a>(
    calls: impl IntoIterator<Item = (&'a FormedCompiledKernel, DispatchEncoder<'a>)>,
) -> HashMap<StepNodeId, StepNodeAction<'a>> {
    calls
        .into_iter()
        .enumerate()
        .map(|(id, (formed, args))| {
            (
                StepNodeId(u32::try_from(id).unwrap()),
                seismic::step::action(formed, args, None),
            )
        })
        .collect()
}

fn submit<'a>(
    plan: &mut CompiledStepPlan,
    calls: impl IntoIterator<Item = (&'a FormedCompiledKernel, DispatchEncoder<'a>)>,
) -> StepCompletion {
    let generations =
        BindingGenerations::from_graph(plan.graph(), plan.index_cache(), plan.replay_count() + 1);
    let run = plan
        .rebind_and_revalidate(None, generations, &HashMap::new(), None)
        .unwrap();
    plan.execute_revalidated_async(run, actions(calls), None)
        .unwrap()
}

fn expected_mode(backend: BackendName, first: bool) -> StepExecutionMode {
    match backend {
        BackendName::Cuda | BackendName::Vulkan if first => StepExecutionMode::RecordedAndLaunched,
        BackendName::Cuda | BackendName::Vulkan => StepExecutionMode::UpdatedAndReplayed,
        BackendName::Cpu | BackendName::Metal => StepExecutionMode::Direct,
    }
}

#[test]
fn interleaved_shapes_replay_into_exact_bound_rows_and_feed_the_next_launch() {
    const N: usize = 8;
    for device in every_device() {
        let charges = Charges::tally(&device);
        let kernel = form(&device, "scale_rows");
        let mut captured = launch_plan(&charges, &kernel, 2, true);
        let mut direct = launch_plan(&charges, &kernel, 2, false);
        let mut classes = [1, 2, 4].map(|m: usize| {
            let shape = [m as u64, N as u64];
            let source = tensor(&charges, &shape, &vec![0.; m * N]);
            let whole = tensor(&charges, &[m as u64 + 2, N as u64], &vec![-1.; (m + 2) * N]);
            let landing = whole.slice_leading(1, m as u64 + 1).unwrap();
            assert!(landing.shares_allocation(&whole));
            let result = tensor(&charges, &shape, &vec![0.; m * N]);
            (m, source, whole, landing, result)
        });
        let mut digests = HashMap::new();
        // Alternate direct and captured submissions for the same shapes.
        // First change only the payload, then also change the scalar word.
        for (round, factor) in [2., 2., -4.].into_iter().enumerate() {
            for (m, source, whole, landing, result) in &mut classes {
                let m = *m;
                for step in 0..3 {
                    let plan = if step == 1 {
                        &mut captured
                    } else {
                        &mut direct
                    };
                    let values = (0..m * N)
                        .map(|i| (round * 1000 + step * 100 + i + 1) as f32)
                        .collect::<Vec<_>>();
                    source.write_from_host(&bytes(&values)).unwrap();
                    let completion = submit(
                        plan,
                        [
                            (kernel.as_ref(), arguments(source, landing, Some(factor))),
                            (kernel.as_ref(), arguments(landing, result, Some(3.))),
                        ],
                    );
                    let receipt = completion.wait().unwrap();
                    assert_eq!(receipt.batch_submissions, 1);
                    assert_eq!(receipt.topology_key, plan.topology_key());
                    assert_eq!(receipt.generations.step_generation, plan.replay_count());
                    assert_eq!(
                        receipt.mode,
                        if step == 1 {
                            expected_mode(device.backend(), round == 0)
                        } else {
                            StepExecutionMode::Direct
                        }
                    );
                    assert_eq!(
                        plan.has_cached_graph(),
                        receipt.mode != StepExecutionMode::Direct
                    );
                    assert!(receipt.submitted_sync.all_planned_hazards_satisfied);
                    let first_digest = digests
                        .entry((m, step == 1))
                        .or_insert(receipt.graph_compat_digest);
                    assert_eq!(*first_digest, receipt.graph_compat_digest);
                    let scaled = values.iter().map(|v| v * factor).collect::<Vec<_>>();
                    let mut expected = vec![-1.; (m + 2) * N];
                    expected[N..(m + 1) * N].copy_from_slice(&scaled);
                    assert_eq!(
                        whole.read_to_host().unwrap(),
                        bytes(&expected),
                        "only the bound rows are written"
                    );
                    let final_values = scaled.iter().map(|v| v * 3.).collect::<Vec<_>>();
                    assert_eq!(
                        result.read_to_host().unwrap(),
                        bytes(&final_values),
                        "the consumer sees this run's store"
                    );
                }
            }
        }
        assert_eq!(captured.graph().scratch_arena_bytes(), 0);
        assert_eq!(captured.memory_layout().unwrap().workspace_bytes(), 0);
    }
}

#[test]
fn reduction_replay_alternates_extents_and_observes_new_payloads() {
    for device in every_device() {
        let charges = Charges::tally(&device);
        let kernel = form(&device, "split_sum");
        let mut plan = launch_plan(&charges, &kernel, 1, true);
        let mut slots = [32u64, 128].map(|n| {
            (
                n,
                tensor(&charges, &[n], &vec![0.; n as usize]),
                tensor(&charges, &[1], &[0.]),
            )
        });
        for round in 0..4 {
            for (n, input, output) in &mut slots {
                let values = (0..*n).map(|i| (round * 7 + i) as f32).collect::<Vec<_>>();
                input.write_from_host(&bytes(&values)).unwrap();
                let receipt = submit(
                    &mut plan,
                    [(kernel.as_ref(), arguments(input, output, None))],
                )
                .wait()
                .unwrap();
                assert_eq!(receipt.mode, expected_mode(device.backend(), round == 0));
                assert_eq!(
                    output.read_to_host().unwrap(),
                    bytes(&[values.iter().sum()])
                );
            }
        }
    }
}

#[test]
fn direct_and_captured_steps_retain_distinct_inputs_until_each_wait() {
    for device in every_device() {
        let charges = Charges::tally(&device);
        let kernel = form(&device, "scale_rows");
        let mut captured = launch_plan(&charges, &kernel, 1, true);
        let mut direct = launch_plan(&charges, &kernel, 1, false);
        let mut pending = Vec::new();
        for (step, m) in [1u64, 3, 7, 1, 64, 3].into_iter().enumerate() {
            let values = (0..m * 8)
                .map(|i| (step * 100 + i as usize) as f32)
                .collect::<Vec<_>>();
            let input = tensor(&charges, &[m, 8], &values);
            let output = tensor(&charges, &[m, 8], &vec![0.; values.len()]);
            let storage = input.observe_storage();
            let charged = input.charged_bytes();
            let plan = if step % 2 == 0 {
                &mut captured
            } else {
                &mut direct
            };
            let completion = submit(
                plan,
                [(kernel.as_ref(), arguments(&input, &output, Some(2.)))],
            );
            assert_eq!(completion.retained_tensor_owner_count(), 2);
            assert_eq!(
                completion.mode(),
                if step % 2 == 0 {
                    expected_mode(device.backend(), true)
                } else {
                    StepExecutionMode::Direct
                }
            );
            drop(input);
            assert_eq!(storage.charged_bytes(), Some(charged));
            pending.push((completion, storage, charged, output, values));
        }
        for (completion, storage, charged, output, values) in pending.into_iter().rev() {
            assert_eq!(storage.charged_bytes(), Some(charged));
            completion.wait().unwrap();
            assert_eq!(storage.charged_bytes(), None);
            let expected = values.iter().map(|v| v * 2.).collect::<Vec<_>>();
            assert_eq!(output.read_to_host().unwrap(), bytes(&expected));
        }
    }
}

#[test]
fn mismatched_graph_device_shape_or_destination_is_rejected_before_submission() {
    for device in every_device() {
        let charges = Charges::tally(&device);
        let kernel = form(&device, "scale_rows");
        let mut plan = launch_plan(&charges, &kernel, 1, true);
        let different = launch_plan(&charges, &kernel, 2, true);
        let rejection = plan.rebind_and_revalidate(
            Some(different.graph()),
            BindingGenerations::new(1),
            &HashMap::new(),
            None,
        );
        assert!(matches!(
            rejection,
            Err(StepGraphError::TopologyMismatch { .. })
        ));

        let x = tensor(&charges, &[2, 8], &[1.; 16]);
        let valid = tensor(&charges, &[2, 8], &[-1.; 16]);
        let short = tensor(&charges, &[2, 4], &[-1.; 8]);
        let other_device = fresh_device(device.backend()).unwrap();
        let foreign = tensor(&Charges::tally(&other_device), &[2, 8], &[-1.; 16]);
        let mut also_exported = arguments(&x, &valid, Some(2.));
        also_exported.push_output("out", &valid);
        let mut second_store = arguments(&x, &valid, Some(2.));
        second_store.push_tensor("out", &x, true);
        for invalid in [
            arguments(&x, &short, Some(2.)),
            arguments(&x, &foreign, Some(2.)),
            also_exported,
            second_store,
        ] {
            assert!(matches!(
                plan.prepare(actions([(kernel.as_ref(), invalid)])),
                Err(StepGraphError::DispatchFailed(_))
            ));
        }
        assert_eq!(plan.replay_count(), 0);
        assert!(!plan.has_cached_graph());
        assert_eq!(valid.read_to_host().unwrap(), bytes(&[-1.; 16]));
        submit(
            &mut plan,
            [(kernel.as_ref(), arguments(&x, &valid, Some(2.)))],
        )
        .wait()
        .unwrap();
        assert_eq!(valid.read_to_host().unwrap(), bytes(&[2.; 16]));
    }
}

/// An entry counting, besides what it holds, every byte ever charged to
/// it ([`Entry::take`], [`Entry::took`]): which entry a charge lands on,
/// even one carved from a block the same entry already holds (CUDA's).
struct Counted {
    tally: Tally,
    charged: AtomicU64,
}

impl Counted {
    fn new(identity: StoreIdentity) -> Arc<Self> {
        Arc::new(Self {
            tally: Tally::unbounded(identity),
            charged: AtomicU64::new(0),
        })
    }

    fn charged(&self) -> u64 {
        self.charged.load(Ordering::SeqCst)
    }
}

impl Entry for Counted {
    fn store(&self) -> &StoreIdentity {
        Entry::store(&self.tally)
    }

    fn change(&self) -> Change {
        self.tally.change()
    }

    fn on_close(&self, closed: Box<dyn FnOnce() + Send>) {
        self.tally.on_close(closed);
    }

    fn closed(&self) -> bool {
        self.tally.closed()
    }

    fn take(&self, change: &Change, bytes: u64, wiring: Wiring) -> Result<(), Refused> {
        self.tally.take(change, bytes, wiring)?;
        self.charged.fetch_add(bytes, Ordering::SeqCst);
        Ok(())
    }

    fn took(&self, change: &Change, bytes: u64, wiring: Wiring) {
        self.tally.took(change, bytes, wiring);
        self.charged.fetch_add(bytes, Ordering::SeqCst);
    }

    fn freed(&self, change: &Change, bytes: u64, wiring: Wiring) {
        self.tally.freed(change, bytes, wiring);
    }
}

/// The embedder counts the device and the tensor owner separately.
/// Opening in this ledger also catches attempts to charge a default tally.
struct Ledger {
    identity: StoreIdentity,
    own: Arc<Counted>,
    holder: Arc<Counted>,
}

impl Ledger {
    fn new(identity: StoreIdentity) -> Self {
        Self {
            own: Counted::new(identity.clone()),
            holder: Counted::new(identity.clone()),
            identity,
        }
    }
}

impl Store for Ledger {
    fn identity(&self) -> &StoreIdentity {
        &self.identity
    }

    fn allocated(&self) -> u64 {
        self.own.tally.held() + self.holder.tally.held()
    }

    fn room(&self) -> u64 {
        u64::MAX - self.allocated()
    }

    fn high_water(&self) -> u64 {
        Store::high_water(&self.own.tally).max(Store::high_water(&self.holder.tally))
    }

    fn restart_high_water(&self) {
        Store::restart_high_water(&self.own.tally);
        Store::restart_high_water(&self.holder.tally);
    }

    fn own(&self) -> Arc<dyn Entry> {
        self.own.clone()
    }
}

#[test]
fn recording_and_replaying_do_not_charge_the_tensor_owner() {
    let devices = Devices::discover(&[]).expect("test device discovery");
    let Some(id) = seismic::testing::selected(&devices.topology(), BackendName::Cuda)
        .map(|executor| executor.id())
    else {
        eprintln!("this accounting test requires CUDA");
        return;
    };
    let ledgers = devices
        .reached_stores(id)
        .into_iter()
        .map(|identity| Arc::new(Ledger::new(identity)))
        .collect::<Vec<_>>();
    let stores = ledgers
        .iter()
        .map(|ledger| ledger.clone() as Arc<dyn Store>)
        .collect();
    let device = devices
        .open_in(id, Default::default(), stores)
        .expect("the CUDA device opens in the embedder's ledger");
    let ledger_of = |identity: &StoreIdentity| {
        ledgers
            .iter()
            .find(|ledger| ledger.identity == *identity)
            .expect("a ledger of every store the device reaches")
    };
    let holders = || {
        ledgers
            .iter()
            .map(|ledger| ledger.holder.tally.held())
            .sum::<u64>()
    };
    let holders_charged = || {
        ledgers
            .iter()
            .map(|ledger| ledger.holder.charged())
            .sum::<u64>()
    };
    let charges = device.charges(|id| ledger_of(id).holder.clone() as Arc<dyn Entry>);
    let kernel = form(&device, "scale_rows");
    let mut plan = launch_plan(&charges, &kernel, 1, true);
    let input = tensor(&charges, &[2, 8], &[2.; 16]);
    let output = tensor(&charges, &[2, 8], &[0.; 16]);
    let before = (holders_charged(), holders());
    assert!(before.1 > 0);
    for (round, factor) in [2., 3.].into_iter().enumerate() {
        let receipt = submit(
            &mut plan,
            [(kernel.as_ref(), arguments(&input, &output, Some(factor)))],
        )
        .wait()
        .unwrap();
        assert_eq!(receipt.mode, expected_mode(BackendName::Cuda, round == 0));
        assert_eq!(
            (holders_charged(), holders()),
            before,
            "capture and replay must not allocate against caller entries"
        );
        assert_eq!(output.read_to_host().unwrap(), bytes(&[2. * factor; 16]));
    }
    drop((input, output));
    assert_eq!(
        holders(),
        0,
        "the cached graph must not pin caller allocations"
    );
}

#[test]
fn the_device_states_its_graph_cost() {
    for device in every_device() {
        let cost = device.graph_cost();
        match device.backend() {
            BackendName::Cuda => assert!(matches!(cost, GraphCost::Pooled { .. }), "{cost:?}"),
            BackendName::Vulkan => assert!(matches!(cost, GraphCost::Chunked { .. }), "{cost:?}"),
            BackendName::Metal | BackendName::Cpu => assert_eq!(cost, GraphCost::None),
        }
    }
}

#[test]
#[ignore = "host-time micro-benchmark"]
fn host_time_per_run_of_a_300_node_graph() {
    const NODES: usize = 300;
    const WARM: usize = 20;
    const RUNS: usize = 200;
    for device in every_device() {
        let charges = Charges::tally(&device);
        let kernel = form(&device, "scale_rows");
        let mut plan = launch_plan(&charges, &kernel, NODES as u32, true);
        let inputs = [1., 2.].map(|v| tensor(&charges, &[1, 8], &[v; 8]));
        let outputs = (0..NODES)
            .map(|_| tensor(&charges, &[1, 8], &[0.; 8]))
            .collect::<Vec<_>>();
        let mut timings = Vec::with_capacity(RUNS);
        let mut pending = Vec::with_capacity(WARM + RUNS);
        for run in 0..(WARM + RUNS) {
            let started = Instant::now();
            let calls = outputs.iter().enumerate().map(|(i, output)| {
                let input = if i == 0 {
                    &inputs[run % 2]
                } else {
                    &outputs[i - 1]
                };
                (kernel.as_ref(), arguments(input, output, Some(1.)))
            });
            let completion = submit(&mut plan, calls);
            let elapsed = started.elapsed();
            pending.push(completion);
            if run >= WARM {
                timings.push(elapsed);
            }
        }
        for completion in pending {
            completion.wait().unwrap();
        }
        assert_eq!(
            outputs.last().unwrap().read_to_host().unwrap(),
            bytes(&[2.; 8])
        );
        timings.sort_unstable();
        let median_us = timings[RUNS / 2].as_secs_f64() * 1e6;
        eprintln!(
            "{:?} 300-node bind and submit median {median_us:.1} us per run, {:.2} us per node",
            device.backend(),
            median_us / NODES as f64
        );
    }
}
