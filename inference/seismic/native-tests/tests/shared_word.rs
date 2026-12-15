//! Host-shared words (`Tensor::load_acquire`, `Tensor::store_release`): the
//! host and a running Metal kernel exchange a word both ways through a
//! `Tensor::shared` view, each seeing what the other wrote before publishing.

#[cfg(target_os = "macos")]
#[test]
fn a_running_kernel_and_the_host_exchange_words() {
    use seismic::{BackendName, Element, PrecisionContract, Tensor};
    use seismic_native_tests::word_exchange;
    use std::time::{Duration, Instant};

    let Some(device) = seismic_native_tests::fresh_device(BackendName::Metal) else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    assert!(
        device
            .prepare_native_kernel::<word_exchange::Entry>(&word_exchange::Spec {
                precision: PrecisionContract::Exact
            })
            .is_err(),
        "opaque shader bodies cannot certify an exact contract"
    );
    let kernel = device
        .prepare_native_kernel::<word_exchange::Entry>(&word_exchange::Spec {
            precision: PrecisionContract::default(),
        })
        .unwrap();
    let mut words = Tensor::shared(&charges, Element::i32(), &[4]).unwrap();
    // SAFETY: no device work uses the tensor yet.
    unsafe { words.write_shared(0, &[0; 16]).unwrap() };
    let completion = kernel
        .enqueue(
            &word_exchange::Args {
                exchange: &mut words,
            },
            &Default::default(),
        )
        .unwrap();

    // Device to host: once word 0 is published, what the kernel wrote
    // before it (word 3) is visible.
    let deadline = Instant::now() + Duration::from_secs(10);
    while words.load_acquire(0).unwrap() != 1 {
        assert!(
            Instant::now() < deadline,
            "the kernel never published word 0"
        );
        std::hint::spin_loop();
    }
    assert_eq!(words.load_acquire(12).unwrap(), 42);

    // Host to device: the parked kernel sees the host's word 1 and echoes it.
    words.store_release(4, 7).unwrap();
    completion.wait().unwrap();
    assert_eq!(words.load_acquire(8).unwrap(), 7);
}
