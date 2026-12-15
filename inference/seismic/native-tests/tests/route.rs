//! End-to-end checks of the compiler's generated call API. Preparation owns
//! the specialization. Each call binds extents, validates storage and then
//! submits through the same backend as the engine.

use seismic::kernel::{DispatchError, KernelEntry};
use seismic::{BackendName, Element, PrecisionContract, Tensor, TraceDetail};
use seismic_native_tests::{double_values, every_device, scale_rows, slab_scale, split_sum};

fn f32_tensor(charges: &seismic::Charges, extents: &[u64], values: &[f32]) -> Tensor {
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    Tensor::from_host(charges, Element::f32(), extents, &bytes).expect("host tensor")
}

fn read_f32(tensor: &Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .expect("host read")
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().expect("f32 word")))
        .collect()
}

/// Values whose every partial sum is exact in f32, so all configurations
/// agree bit for bit with the ordered reference.
fn exact_values(n: usize) -> Vec<f32> {
    (0..n)
        .map(|index| ((index % 7) as f32 - 3.0) * 0.25)
        .collect()
}

/// The factor of node `node` of a scale chain: exact in f32.
fn chain_factor(node: usize) -> f32 {
    match node {
        0 => 1.0,
        _ if node % 2 == 0 => 0.5,
        _ => 2.0,
    }
}

/// `values` as a scale chain of `nodes` nodes computes them.
fn chained(values: &[f32], nodes: usize) -> Vec<f32> {
    values
        .iter()
        .map(|value| (0..nodes).fold(*value, |value, node| value * chain_factor(node)))
        .collect()
}

#[test]
fn one_prepared_reduction_handles_boundary_shapes_and_keeps_results_disjoint() {
    for device in every_device() {
        let charges = seismic::Charges::tally(&device);
        let spec = split_sum::Spec {
            precision: PrecisionContract::Exact,
        };
        let kernel = device.prepare_kernel::<split_sum::Entry>(&spec).unwrap();
        assert!(kernel.formed().is_none(), "the workload has not been bound");
        let mut pending = Vec::new();
        for n in [1, 2, 10, 31, 32, 33, 63, 64, 65, 200, 1000, 131072] {
            let values = exact_values(n);
            let expected: f32 = values.iter().sum();
            let x = f32_tensor(&charges, &[n as u64], &values);
            let mut out = f32_tensor(&charges, &[1], &[f32::NAN]);
            let work = kernel
                .enqueue(
                    &split_sum::Args {
                        x: &x,
                        out: &mut out,
                    },
                    &Default::default(),
                )
                .unwrap();
            let selected = &work.selections()[0];
            assert!(!selected.launch_keys().is_empty());
            assert_eq!(selected.prepared().bindings().known_dims["N"], n as u32);
            pending.push((n, work, out, expected));
        }
        let (last_n, last, ..) = pending.last().unwrap();
        let (last_n, keys) = (*last_n, last.selections()[0].launch_keys().to_vec());
        // The user input handles have all gone away and the last dispatch
        // can be observed first. No call shares the result of another.
        for (n, work, out, expected) in pending.into_iter().rev() {
            work.wait().unwrap();
            assert_eq!(
                read_f32(&out),
                [expected],
                "{:?} at N={n}",
                device.backend()
            );
        }
        let before = device.programs_formed();
        let again = device.prepare_kernel::<split_sum::Entry>(&spec).unwrap();
        let x = f32_tensor(&charges, &[last_n as u64], &exact_values(last_n));
        let mut out = f32_tensor(&charges, &[1], &[f32::NAN]);
        let args = split_sum::Args { x: &x, out: &mut out };
        let outputs = Default::default();
        let (_, selected, _) = again.encode(&args, Some(&outputs), &[]).unwrap();
        assert_eq!(keys, selected.launch_keys());
        assert_eq!(before.compiles, device.programs_formed().compiles);
    }
}

#[test]
fn bad_specializations_and_bindings_are_rejected_before_issue() {
    for device in every_device() {
        let charges = seismic::Charges::tally(&device);
        let kernel = device
            .prepare_kernel::<scale_rows::Entry>(&scale_rows::Spec {
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        assert!(device
            .prepare_kernel::<seismic_native_tests::owner_publish::Entry>(
                &seismic_native_tests::owner_publish::Spec {
                    e: Element::i32(),
                    precision: PrecisionContract::Exact
                }
            )
            .is_err());
        let mut out = f32_tensor(&charges, &[4, 5], &[9.; 20]);
        let x = f32_tensor(&charges, &[4, 5], &[2.; 20]);
        let wrong_rank = x.reshape(&[20]).unwrap();
        let wrong_extent = x.reshape(&[2, 10]).unwrap();
        let wrong_dtype = Tensor::zeros(&charges, Element::i32(), &[4, 5]).unwrap();
        for bad in [&wrong_rank, &wrong_extent, &wrong_dtype] {
            let args = scale_rows::Args {
                x: bad,
                factor: 2.,
                out: &mut out,
            };
            let mut batch = device.batch();
            assert!(batch.enqueue(&kernel, &args, &Default::default()).is_err());
        }
        let args = scale_rows::Args {
            x: &x,
            factor: 2.,
            out: &mut out,
        };
        for m in [4, 5] {
            let mut encoded = scale_rows::Entry::bind_args(&args, None);
            encoded.push_dim("M", m);
            let attempt = kernel.bind_encoded(&encoded)
                .and_then(|selected| device.batch().enqueue_encoded(&selected, &encoded));
            if m == 4 {
                attempt.expect("a matching row count must be accepted");
            } else {
                assert!(matches!(
                    attempt,
                    Err(DispatchError::DimensionMismatch {
                        expected: 4,
                        actual: 5,
                        ..
                    })
                ));
            }
        }
        // Both views agree with each other at [2, 10]. They cannot reuse
        // an executable authorized for [4, 5], even on the same backing.
        let encoded = scale_rows::Entry::bind_args(&args, None);
        let selected = kernel.bind_encoded(&encoded).unwrap();
        let mut changed_out = out.reshape(&[2, 10]).unwrap();
        let changed = scale_rows::Args {
            x: &wrong_extent,
            factor: 2.,
            out: &mut changed_out,
        };
        let changed = scale_rows::Entry::bind_args(&changed, None);
        let mut batch = device.batch();
        assert!(matches!(
            batch.enqueue_encoded(&selected, &changed),
            Err(DispatchError::DimensionMismatch { .. })
        ));
        assert_eq!(batch.launches().count(), 0);
        assert_eq!(read_f32(&out), [9.; 20]);
    }
}

#[test]
fn overlapping_output_views_are_refused_and_disjoint_neighbors_are_legal() {
    for device in every_device() {
        let charges = seismic::Charges::tally(&device);
        let kernel = device
            .prepare_kernel::<scale_rows::Entry>(&scale_rows::Spec {
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let values = exact_values(4 * 64);
        let backing = f32_tensor(&charges, &[4, 64], &values);
        let x = backing.slice_leading(0, 2).unwrap();
        for start in [0, 1] {
            let mut overlapping = backing.slice_leading(start, start + 2).unwrap();
            let args = scale_rows::Args {
                x: &x,
                factor: 3.,
                out: &mut overlapping,
            };
            let mut batch = device.batch();
            assert!(
                batch.enqueue(&kernel, &args, &Default::default()).is_err(),
                "{:?} admitted a write overlapping a live input at row {start}",
                device.backend()
            );
        }
        let mut disjoint = backing.slice_leading(2, 4).unwrap();
        kernel
            .dispatch_in_place(&scale_rows::Args {
                x: &x,
                factor: 3.,
                out: &mut disjoint,
            })
            .unwrap();
        assert_eq!(
            read_f32(&disjoint),
            values[..128].iter().map(|v| v * 3.).collect::<Vec<_>>()
        );
        assert_eq!(read_f32(&x), values[..128]);
    }
}

#[test]
fn a_batch_preserves_launch_order_inputs_and_trace_detail() {
    for device in every_device() {
        let charges = seismic::Charges::tally(&device);
        let kernel = device
            .prepare_kernel::<scale_rows::Entry>(&scale_rows::Spec {
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let [m, n] = [3, 50];
        let shape = [m, n];
        let mut left = Tensor::zeros(&charges, Element::f32(), &shape).unwrap();
        let mut right = Tensor::zeros(&charges, Element::f32(), &shape).unwrap();
        let nodes = 8;
        for run in 0..4 {
            let values = (0..m * n)
                .map(|i| (i + run * 100) as f32 * 0.25)
                .collect::<Vec<_>>();
            left.write_from_host(&f32_bytes(&values)).unwrap();
            let detail = if run % 2 == 0 {
                TraceDetail::Submissions
            } else {
                TraceDetail::Launches
            };
            let trace = device.trace_submissions(detail).unwrap();
            let mut batch = device.batch();
            for node in 0..nodes {
                let (x, out) = if node % 2 == 0 {
                    (&left, &mut right)
                } else {
                    (&right, &mut left)
                };
                batch
                    .enqueue(
                        &kernel,
                        &scale_rows::Args {
                            x,
                            factor: chain_factor(node),
                            out,
                        },
                        &Default::default(),
                    )
                    .unwrap();
            }
            let pending = batch.submit().unwrap();
            // Reading before explicitly waiting must acquire the final write.
            assert_eq!(read_f32(&left), chained(&values, nodes));
            pending.wait().unwrap();
            let trace = trace.collect().unwrap();
            assert_eq!(
                trace.len(),
                1,
                "{:?}: one submission per batch",
                device.backend()
            );
            assert!(trace[0].device.1 >= trace[0].device.0);
            if run % 2 == 0 {
                assert!(trace[0].launches.is_empty());
            } else {
                assert_eq!(trace[0].launches.len(), nodes);
                assert!(trace[0]
                    .launches
                    .iter()
                    .all(|l| l.device.is_some() && l.geometry.is_some()));
            }
        }
    }
}

#[test]
fn runtime_owned_and_caller_owned_results_have_identical_bytes() {
    for device in every_device() {
        let charges = seismic::Charges::tally(&device);
        let kernel = device
            .prepare_kernel::<double_values::Entry>(&double_values::Spec {
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let values = exact_values(1025);
        let x = f32_tensor(&charges, &[1025], &values);
        let mut out = f32_tensor(&charges, &[1025], &[f32::NAN; 1025]);
        let pending = kernel
            .enqueue_call(&charges, double_values::Args { x: &x })
            .unwrap();
        kernel
            .dispatch(
                &double_values::Args { x: &x },
                &double_values::OutputArgs { value: &mut out },
            )
            .unwrap();
        let allocated = pending.wait().unwrap().value;
        assert_eq!(
            read_f32(&allocated),
            values.iter().map(|v| v * 2.).collect::<Vec<_>>()
        );
        assert_eq!(
            out.read_to_host().unwrap(),
            allocated.read_to_host().unwrap()
        );
    }
}

#[test]
fn pooled_records_read_through_one_table_across_reallocation() {
    let (records, n) = (4u64, 256u64);
    let values = |record: u64| {
        (0..n)
            .map(|index| (record * n + index) as f32 + 1.0)
            .collect::<Vec<_>>()
    };
    let record_ports = seismic_native_tests::every_device()
        .into_iter()
        .filter(|device| matches!(device.backend(), BackendName::Metal | BackendName::Vulkan));
    for device in record_ports {
        let charges = seismic::Charges::tally(&device);
        let backend = device.backend();
        let store = seismic::SlabTensor::in_pool(
            &charges,
            &seismic_native_tests::pool(&device),
            1,
            records,
            &[seismic::SlabRegion {
                element: Element::f32(),
                row_shape: vec![n],
            }],
        )
        .unwrap();
        let write = |record: u64| {
            store
                .region_rows(0, record, 1)
                .unwrap()
                .write_from_host(&f32_bytes(&values(record)))
                .unwrap()
        };
        for record in 0..2 {
            assert_eq!(
                store.add_slab(seismic::SlabFill::Unwritten).unwrap(),
                record as usize
            );
            write(record);
        }
        let view = store.logical_region(0).unwrap();
        let scale = device
            .prepare_kernel::<slab_scale::Entry>(&slab_scale::Spec {
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let run = |backed: &[u64], step: &str| {
            let output = scale
                .call(
                    &charges,
                    slab_scale::Args {
                        x: &view,
                        slab_rows: 1,
                        factor: 3.0,
                    },
                )
                .unwrap();
            let read = read_f32(&output.value);
            for &record in backed {
                let at = (record * n) as usize..((record + 1) * n) as usize;
                let expected = values(record)
                    .iter()
                    .map(|value| value * 3.0)
                    .collect::<Vec<_>>();
                assert_eq!(
                    read[at],
                    expected[..],
                    "{backend:?}: record {record} after {step}"
                );
            }
        };
        run(&[0, 1], "binding");
        for record in 2..records {
            assert_eq!(
                store.add_slab(seismic::SlabFill::Unwritten).unwrap(),
                record as usize
            );
            write(record);
        }
        run(&[0, 1, 2, 3], "adding slabs");
        assert!(store.free_slab(1).unwrap());
        run(&[0, 2, 3], "freeing a slab");
        assert_eq!(store.add_slab(seismic::SlabFill::Unwritten).unwrap(), 1);
        write(1);
        run(&[0, 1, 2, 3], "backing the freed slot again");
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}
