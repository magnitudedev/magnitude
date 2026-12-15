//! Device-time spans obtained from a single ordered batch. Keep the launch
//! sequence identical for timed and untimed runs.

use seismic::{BackendName, Element, PrecisionContract, Tensor, TraceDetail};
use seismic_native_tests::scale_rows;

#[test]
fn a_sampled_run_reads_the_device_time_between_its_marks() {
    let shape = [1, 1u64 << 20];
    let (first, second) = (8usize, 16usize);
    for device in seismic_native_tests::devices(&[BackendName::Cuda, BackendName::Vulkan]) {
        let backend = device.backend();
        let charges = seismic::Charges::tally(&device);
        let kernel = device
            .prepare_kernel::<scale_rows::Entry>(&scale_rows::Spec {
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let x = Tensor::zeros(&charges, Element::f32(), &shape).unwrap();
        let mut out = Tensor::zeros(&charges, Element::f32(), &shape).unwrap();
        let mut run = || {
            let mut batch = device.batch();
            for _ in 0..first + second {
                batch
                    .enqueue(
                        &kernel,
                        &scale_rows::Args {
                            x: &x,
                            factor: 1.,
                            out: &mut out,
                        },
                        &Default::default(),
                    )
                    .unwrap();
            }
            batch.submit().unwrap().wait().unwrap();
        };
        run();
        run();
        for round in 0..2 {
            let trace = device.trace_submissions(TraceDetail::Launches).unwrap();
            run();
            let submissions = trace.collect().unwrap();
            assert_eq!(submissions.len(), 1);
            let launches = &submissions[0].launches;
            assert_eq!(launches.len(), first + second);
            let seconds = |range: std::ops::Range<usize>| -> f64 {
                launches[range]
                    .iter()
                    .map(|launch| {
                        let (begin, end) = launch.device.expect("timed launch");
                        assert!(end >= begin);
                        end - begin
                    })
                    .sum()
            };
            let (part, rest, whole) = (
                seconds(0..first),
                seconds(first..first + second),
                seconds(0..first + second),
            );
            eprintln!("{backend:?} round {round}: {first} calls {:.1} µs, {second} calls {:.1} µs, both {:.1} µs", part * 1e6, rest * 1e6, whole * 1e6);
            assert!(part > 0. && rest > 0., "{backend:?}: {part} {rest}");
            assert!((whole - (part + rest)).abs() <= 1e-6 + 1e-3 * whole);
            let ratio = rest / part;
            assert!(
                (1.7..2.3).contains(&ratio),
                "{backend:?}: twice the calls read {ratio} times the time"
            );
            run();
        }
    }
}
