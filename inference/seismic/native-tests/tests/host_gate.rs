//! Host publication and queue ordering on real device timelines.

#![allow(
    clippy::disallowed_methods,
    reason = "a host signals the gate on another thread"
)]

use seismic::timeline::{Gate, Reached};
use seismic::{
    BackendName, Element, PrecisionContract, Tensor, Timeline, Transfer, TransferItem, TransferRun,
};
use seismic_native_tests::{every_device, scale_rows};
use std::time::Duration;

fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

const LIMIT: Duration = Duration::from_secs(10);

#[test]
fn a_gate_holds_the_work_after_it_until_the_host_opens_it() {
    let shape = [1, 8];
    for device in every_device() {
        let charges = seismic::Charges::tally(&device);
        let kernel = device
            .prepare_kernel::<scale_rows::Entry>(&scale_rows::Spec {
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let shared = Tensor::shared(&charges, Element::f32(), &shape).unwrap();
        let mut before = Tensor::zeros(&charges, Element::f32(), &shape).unwrap();
        let mut after = Tensor::zeros(&charges, Element::f32(), &shape).unwrap();
        let arrived = Timeline::<Reached>::new(&device).unwrap();
        let mut open = Timeline::<Gate>::new(&device).unwrap();
        let done = Timeline::<Reached>::new(&device).unwrap();
        for step in 1..=2 {
            let first: Vec<_> = (0..8).map(|i| (step * 10 + i) as f32).collect();
            let second: Vec<_> = first.iter().map(|v| v + 100.).collect();
            // SAFETY: both reads of the previous round have finished.
            unsafe { shared.write_shared(0, &bytes(&first)) }.unwrap();
            let mut batch = device.batch();
            batch.enqueue(&kernel, &scale_rows::Args {
                x: &shared, factor: 1., out: &mut before,
            }, &Default::default()).unwrap();
            batch.timeline(arrived.record_at(step)).unwrap();
            batch.timeline(open.wait_at(step)).unwrap();
            batch.enqueue(&kernel, &scale_rows::Args {
                x: &shared, factor: 2., out: &mut after,
            }, &Default::default()).unwrap();
            batch.timeline(done.record_at(step)).unwrap();
            // Move the only host gate handle into the scope body. On any
            // error it drops and wakes the worker before scope joins it.
            open = std::thread::scope(|scope| {
                let worker = scope.spawn(move || batch.submit().unwrap().wait().unwrap());
                let reached = arrived.wait(step, LIMIT).unwrap();
                let early = done.wait(step, Duration::from_millis(20)).unwrap();
                let closed = !open.signalled(step).unwrap();
                if reached && !early && closed {
                    // SAFETY: the first read completed and the second is gated.
                    unsafe { shared.write_shared(0, &bytes(&second)) }.unwrap();
                }
                open.signal(step).unwrap();
                assert!(reached && !early && closed);
                assert!(done.wait(step, LIMIT).unwrap());
                worker.join().unwrap();
                open
            });
            assert_eq!(before.read_to_host().unwrap(), bytes(&first));
            assert_eq!(
                after.read_to_host().unwrap(),
                bytes(&second.iter().map(|v| v * 2.).collect::<Vec<_>>())
            );
            assert!(done.covers(done.current().unwrap(), step));
        }
    }
}

#[test]
fn an_open_gate_lets_the_run_through() {
    for device in every_device() {
        let gate = Timeline::<Gate>::new(&device).unwrap();
        gate.signal(7).unwrap();
        gate.signal(2).unwrap();
        assert!(gate.wait_signalled(7, Duration::ZERO).unwrap());
        assert!(!gate.wait_signalled(8, Duration::ZERO).unwrap());
    }
}

#[test]
fn cuda_fill_observes_upload_and_signals_the_downstream_copy_without_a_host_wait() {
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Cuda) else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let kernel = device
        .prepare_kernel::<scale_rows::Entry>(&scale_rows::Spec {
            precision: PrecisionContract::Exact,
        })
        .unwrap();
    let transfer = Transfer::new(&device).unwrap();
    let shape = [1024, 1024];
    let values: Vec<_> = (0..shape[0] * shape[1]).map(|i| (i % 97) as f32).collect();
    let mut upload = Tensor::shared(&charges, Element::f32(), &shape).unwrap();
    upload.write_from_host(&bytes(&values)).unwrap();
    let input = Tensor::zeros(&charges, Element::f32(), &shape).unwrap();
    let mut out = Tensor::zeros(&charges, Element::f32(), &shape).unwrap();
    let copied = Tensor::shared(&charges, Element::f32(), &shape).unwrap();
    let size = (values.len() * 4) as u64;
    let (_, ready) = transfer
        .copy_synced(&[TransferItem::Run(TransferRun {
            source: &upload,
            destination: &input,
            source_offset: 0,
            destination_offset: 0,
            bytes: size,
        })])
        .unwrap();
    let mut batch = device.batch();
    batch
        .enqueue(
            &kernel,
            &scale_rows::Args {
                x: &input,
                factor: 3.,
                out: &mut out,
            },
            &Default::default(),
        )
        .unwrap();
    let (pending, filled) = batch.submit_on_fill(&charges, Some(&ready)).unwrap();
    let (ticket, download) = transfer
        .copy_after(
            &[TransferItem::Run(TransferRun {
                source: &out,
                destination: &copied,
                source_offset: 0,
                destination_offset: 0,
                bytes: size,
            })],
            &[&filled],
        )
        .unwrap();
    let gate = Timeline::<Gate>::new(&device).unwrap();
    transfer.signal_gate_after(&gate, 1, &[&download]).unwrap();
    assert!(gate.wait_signalled(1, LIMIT).unwrap());
    assert!(transfer.completed(ticket).unwrap());
    pending.wait().unwrap();
    assert_eq!(
        copied.read_to_host().unwrap(),
        bytes(&values.iter().map(|v| v * 3.).collect::<Vec<_>>())
    );
}
