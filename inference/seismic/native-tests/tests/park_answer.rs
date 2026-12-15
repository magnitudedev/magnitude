//! A running shader publishes its arrival, then waits for an answer in host
//! memory. Answering must work independently of the driver's submission lock.

#![allow(
    clippy::disallowed_methods,
    reason = "submission contention requires concurrent callers"
)]

use seismic::{
    BackendName, Device, Element, PrecisionContract, Tensor, Transfer, TransferItem, TransferRun,
};
use seismic_native_tests::{parked_scale, scale_rows};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const N: u64 = 1024;
const LIMIT: Duration = Duration::from_secs(10);
// One test deliberately fills the same device queue used by the other.
static SERIALIZE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

struct Answer<'a>(&'a Tensor);

impl Drop for Answer<'_> {
    fn drop(&mut self) {
        // A panic before the answer must still release the busy threads.
        self.0.store_release(0, 2).expect("publish host answer");
    }
}

fn exchange(device: &Device, before_answer: impl FnOnce()) {
    let charges = seismic::Charges::tally(device);
    let kernel = device
        .prepare_native_kernel::<parked_scale::Entry>(&parked_scale::Spec {
            precision: PrecisionContract::default(),
        })
        .unwrap();
    let second = device
        .prepare_kernel::<scale_rows::Entry>(&scale_rows::Spec {
            precision: PrecisionContract::Exact,
        })
        .unwrap();
    let data = Tensor::shared(&charges, Element::f32(), &[N]).unwrap();
    let word = Tensor::shared(&charges, Element::i32(), &[1]).unwrap();
    let mut arrival = Tensor::shared(&charges, Element::i32(), &[1]).unwrap();
    let mut out = Tensor::zeros(&charges, Element::f32(), &[N]).unwrap();
    let mut result = Tensor::zeros(&charges, Element::f32(), &[1, N]).unwrap();
    let values: Vec<_> = (0..N).map(|i| (i + 1) as f32).collect();
    // SAFETY: this allocation is not in use.
    unsafe { data.write_shared(0, &vec![0; 4 * N as usize]) }.unwrap();
    word.store_release(0, 0).unwrap();
    arrival.store_release(0, 0).unwrap();
    let mut batch = device.batch();
    batch
        .enqueue(
            &kernel,
            &parked_scale::Args {
                answer: &word,
                arrival: &mut arrival,
                x: &data,
                out: &mut out,
            },
            &Default::default(),
        )
        .unwrap();
    let rows = out.reshape(&[1, N]).unwrap();
    batch
        .enqueue(
            &second,
            &scale_rows::Args {
                x: &rows,
                factor: 2.,
                out: &mut result,
            },
            &Default::default(),
        )
        .unwrap();
    let pending = batch.submit().unwrap();
    let release = Answer(&word);
    let start = Instant::now();
    while arrival.load_acquire(0).unwrap() == 0 {
        assert!(start.elapsed() < LIMIT, "the kernel did not arrive");
        std::thread::yield_now();
    }
    assert!(!pending.is_completed().unwrap());
    before_answer();
    // SAFETY: the shader reads data only after a nonzero answer, paired with
    // a system-scope acquire. On timeout the shader does not read it at all.
    unsafe { data.write_shared(0, &bytes(&values)) }.unwrap();
    drop(release);
    let answered = Instant::now();
    while !pending.is_completed().unwrap() {
        assert!(
            answered.elapsed() < LIMIT,
            "the parked call did not finish after the answer"
        );
        std::thread::yield_now();
    }
    pending.wait().unwrap();
    assert_eq!(
        result.read_to_host().unwrap(),
        bytes(&values.iter().map(|x| x * 4.).collect::<Vec<_>>())
    );
}

#[test]
fn a_wait_answered_by_host_words_alone_ends_while_other_threads_are_stuck_in_the_driver() {
    let _turn = SERIALIZE.lock().unwrap_or_else(|e| e.into_inner());
    for device in seismic_native_tests::devices(&[BackendName::Metal, BackendName::Cuda]) {
        let submitted = AtomicU64::new(0);
        std::thread::scope(|scope| {
            exchange(&device, || {
                let barrier = std::sync::Arc::new(std::sync::Barrier::new(3));
                for count in [1, 1 << 14] {
                    let barrier = barrier.clone();
                    let device = &device;
                    let submitted = &submitted;
                    scope.spawn(move || {
                        barrier.wait();
                        let kernel = device
                            .prepare_kernel::<scale_rows::Entry>(&scale_rows::Spec {
                                precision: PrecisionContract::Exact,
                            })
                            .unwrap();
                        let charges = seismic::Charges::tally(device);
                        let input = Tensor::zeros(&charges, Element::f32(), &[1, 4]).unwrap();
                        let mut result = Tensor::zeros(&charges, Element::f32(), &[1, 4]).unwrap();
                        let mut pending = Vec::new();
                        for _ in 0..count {
                            let mut batch = device.batch();
                            for _ in 0..16 {
                                batch
                                    .enqueue(
                                        &kernel,
                                        &scale_rows::Args {
                                            x: &input,
                                            factor: 1.,
                                            out: &mut result,
                                        },
                                        &Default::default(),
                                    )
                                    .unwrap();
                            }
                            pending.push(batch.submit().unwrap());
                            submitted.fetch_add(1, Ordering::Release);
                            if pending[0].is_completed().unwrap() {
                                break;
                            }
                        }
                        for work in pending {
                            work.wait().unwrap();
                        }
                    });
                }
                barrier.wait();
                let start = Instant::now();
                while start.elapsed() < Duration::from_millis(50)
                    && submitted.load(Ordering::Acquire) < 1 << 14
                {
                    std::thread::yield_now();
                }
            });
        });
        assert!(submitted.load(Ordering::Acquire) >= 2);
    }
}

#[test]
fn a_wait_for_a_transfer_returns_as_it_lands_beside_a_parked_call() {
    let _turn = SERIALIZE.lock().unwrap_or_else(|e| e.into_inner());
    const RECORDS: u64 = 20;
    const RECORD: u64 = 1_900_544;
    const TIMEOUT: Duration = Duration::from_secs(5);
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Cuda) else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let shape = [RECORDS, RECORD];
    let mut tier = Tensor::shared(&charges, Element::bool(), &shape).unwrap();
    tier.write_from_host(&vec![1; (RECORDS * RECORD) as usize])
        .unwrap();
    let into = Tensor::zeros(&charges, Element::bool(), &shape).unwrap();
    let transfer = Transfer::new(&device).unwrap();
    let runs: Vec<_> = (0..RECORDS)
        .map(|record| {
            TransferItem::Run(TransferRun {
                source: &tier,
                source_offset: record * RECORD,
                destination: &into,
                destination_offset: record * RECORD,
                bytes: RECORD,
            })
        })
        .collect();
    exchange(&device, || {
        let began = Instant::now();
        let ticket = transfer.copy(&runs).unwrap();
        assert!(transfer.wait(ticket, TIMEOUT).unwrap());
        assert!(
            began.elapsed() < TIMEOUT / 2,
            "the transfer waited for the parked compute queue"
        );
    });
    assert_eq!(into.read_to_host().unwrap(), tier.read_to_host().unwrap());
}
