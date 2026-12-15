//! Each phase reads a reversed view of the previous phase's writes.
use seismic::{Element, PrecisionContract, Tensor};
use seismic_native_tests::reverse_phases;

#[test]
fn phase_boundaries_order_cross_worker_reads_launch_after_launch() {
    for device in seismic_native_tests::every_device() {
        let charges = seismic::Charges::tally(&device);
        let kernel = device
            .prepare_kernel::<reverse_phases::Entry>(&reverse_phases::Spec {
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let read = |tensor: &Tensor| {
            tensor
                .read_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        for n in [1u64, 64, 1000, 1 << 20, 1 << 20] {
            let zeros = vec![0u8; 4 * n as usize];
            let mut x = Tensor::from_host(&charges, Element::f32(), &[n], &zeros).unwrap();
            let mut y = Tensor::from_host(&charges, Element::f32(), &[n], &zeros).unwrap();
            kernel
                .dispatch_in_place(&reverse_phases::Args {
                    x: &mut x,
                    y: &mut y,
                })
                .unwrap_or_else(|error| panic!("N {n}: {error}"));
            let (x, y) = (read(&x), read(&y));
            for i in 0..n as usize {
                assert_eq!(y[i], 2.0 * (n as usize - i) as f32, "N {n}: y[{i}]");
                assert_eq!(x[i], 2.0 * (i + 1) as f32 + 1.0, "N {n}: x[{i}]");
            }
        }
    }
}
