#![allow(clippy::disallowed_methods, reason = "a test starts threads of its own")]

use seismic::{BackendName, Element, NativeQueue, NativeSpecialization, Tensor, Timeline, Transfer};
use seismic_native_tests::scale_rows;
use std::sync::mpsc;
use std::time::Duration;

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

fn read_f32(tensor: &Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

#[test]
fn a_transfer_run_completes_beside_a_compute_submission_larger_than_the_drivers_queue() {
    const RUNS: usize = 128;
    const LAUNCHES: usize = 64;
    let (m, n) = (1u64, 8u64);
    for device in
        seismic_native_tests::every_device().into_iter().filter(|device| device.backend() == BackendName::Cuda)
    {
        let charges = seismic::Charges::tally(&device);
        let kernel =
            scale_rows::native_for_device(&device, &NativeSpecialization::new().with_param("ROWS", 1)).unwrap();
        let chain = |gated: bool, launches: usize| {
            let mut graph = device.native_graph();
            let input = graph.port(Element::f32(), &[m, n]).unwrap();
            let gate = gated.then(|| graph.timeline(seismic::timeline::Wait));
            let mut value = graph
                .enqueue(&kernel, scale_rows::WorkflowArgs { x: input.tensor().into(), factor: seismic::Argument::from(2.0) })
                .unwrap()
                .value;
            for _ in 1..launches {
                value = graph
                    .enqueue(&kernel, scale_rows::WorkflowArgs { x: (&value).into(), factor: seismic::Argument::from(1.0) })
                    .unwrap()
                    .value;
            }
            graph.export(&value).unwrap();
            (graph.seal_launched().unwrap(), input, gate, value)
        };
        let values = (0..n).map(|value| value as f32).collect::<Vec<_>>();
        let doubled = values.iter().map(|value| 2.0 * value).collect::<Vec<_>>();
        let rows = Tensor::from_host(&charges, Element::f32(), &[m, n], &f32_bytes(&values)).unwrap();
        let beside_rows = Tensor::from_host(&charges, Element::f32(), &[m, n], &f32_bytes(&values)).unwrap();
        let opened = Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let transfer = Transfer::new(&device).unwrap();
        let (held, held_input, gate, held_value) = chain(true, 1);
        let (step, step_input, _, step_value) = chain(false, LAUNCHES);
        let (beside, beside_input, _, beside_value) = chain(false, 1);
        std::thread::scope(|scope| {
            let (issuing, issued) = mpsc::channel();
            let compute = scope.spawn({
                let (device, charges, rows, opened) = (&device, &charges, &rows, &opened);
                move || {
                    let mut sequence = device.native_sequence(NativeQueue::Compute);
                    let mut slots = std::iter::once(&held)
                        .chain(std::iter::repeat_n(&step, RUNS))
                        .map(|plan| plan.new_slot(charges).unwrap())
                        .collect::<Vec<_>>();
                    let mut exported = Vec::new();
                    for (place, slot) in slots.iter_mut().enumerate() {
                        let (plan, input, value) = match place {
                            0 => (&held, &held_input, &held_value),
                            _ => (&step, &step_input, &step_value),
                        };
                        let mut bindings = plan.bindings();
                        bindings.set(charges, input, rows).unwrap();
                        if place == 0 {
                            bindings.set_timeline(gate.unwrap(), opened, 1).unwrap();
                        }
                        let outputs = slot
                            .attach(bindings, plan.new_outputs(charges).unwrap())
                            .unwrap()
                            .queue(&mut sequence)
                            .unwrap();
                        exported.push(outputs.exported(value).unwrap());
                    }
                    issuing.send(()).unwrap();
                    sequence.submit().unwrap().wait().unwrap();
                    exported.iter().map(read_f32).collect::<Vec<_>>()
                }
            });
            issued.recv().unwrap();
            std::thread::sleep(Duration::from_millis(300));
            let (finishing, finished) = mpsc::channel();
            scope.spawn({
                let (device, charges, beside_rows, transfer) = (&device, &charges, &beside_rows, &transfer);
                move || {
                    let mut slot = beside.new_slot(charges).unwrap();
                    let mut bindings = beside.bindings();
                    bindings.set(charges, &beside_input, beside_rows).unwrap();
                    let mut sequence = device.native_sequence(NativeQueue::Fill);
                    let outputs = slot
                        .attach(bindings, beside.new_outputs(charges).unwrap())
                        .unwrap()
                        .queue(&mut sequence)
                        .unwrap();
                    let (value, _sync) = sequence.submit_on_transfer(transfer).unwrap();
                    assert!(transfer.wait(value, Duration::from_secs(5)).unwrap());
                    finishing.send(read_f32(&outputs.exported(&beside_value).unwrap())).unwrap();
                }
            });
            let beside = finished.recv_timeout(Duration::from_secs(10));
            opened.signal(1).unwrap();
            for exported in compute.join().unwrap() {
                assert_eq!(exported, doubled, "the compute submission");
            }
            assert_eq!(beside, Ok(doubled.clone()), "the transfer run before the gate opened");
        });
    }
}
