//! Stored results (`NativeGraph::store`): a node's result written into the
//! tensor a run binds to an external port, in place of graph storage, which
//! later nodes of the run then read through that port. Run on every
//! available device.

use seismic::{
    BackendName, Element, NativeGraphFamily,
    NativeGraphMetadata, NativeSpecialization, Tensor,
};
use seismic_native_tests::scale_rows;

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

/// The stored result lands in the rows of a larger tensor the run binds,
/// and a node after it reads them through the port; the graph places no
/// storage for it.
#[test]
fn a_stored_result_is_written_into_the_bound_tensor() {
    let (m, n) = (2u64, 8u64);
    for device in seismic_native_tests::every_device() {
        let backend = device.backend();
        let charges = seismic::Charges::tally(&device);
        let kernel =
            scale_rows::native_for_device(&device, &NativeSpecialization::new().with_param("ROWS", 1))
                .unwrap();
        let mut graph = device.native_graph();
        let input = graph.port(Element::f32(), &[m, n]).unwrap();
        let landing = graph.port(Element::f32(), &[m, n]).unwrap();
        let scaled = graph
            .enqueue(
                &kernel,
                scale_rows::WorkflowArgs {
                    x: input.tensor().into(),
                    factor: seismic::Argument::from(2.0),
                },
            )
            .unwrap()
            .value;
        graph.store(&scaled, &landing).unwrap();
        let after = graph
            .enqueue(
                &kernel,
                scale_rows::WorkflowArgs {
                    x: landing.tensor().into(),
                    factor: seismic::Argument::from(3.0),
                },
            )
            .unwrap()
            .value;
        graph.export(&after).unwrap();
        let plan = graph.seal().unwrap();
        // Only the exported result has storage of its own.
        assert_eq!(plan.output_bytes(), m * n * 4, "{backend:?}");
        let family = NativeGraphFamily::new(&[plan.clone()], 1).unwrap();
        let mut slot = family.new_slot(&charges, &[family.upload_bytes()]).unwrap();

        let values = (0..m * n).map(|value| value as f32).collect::<Vec<_>>();
        let source = Tensor::from_host(&charges, Element::f32(), &[m, n], &f32_bytes(&values))
            .unwrap();
        // The bound rows are rows 1 and 2 of four; the others are untouched.
        let whole = Tensor::from_host(
            &charges,
            Element::f32(),
            &[4, n],
            &f32_bytes(&vec![-1.0; 4 * n as usize]),
        )
        .unwrap();
        let outputs = family.new_output_slot(&charges).unwrap().activate(&plan).unwrap();
        let mut bindings = plan.bindings();
        bindings.set(&charges, &input, &source).unwrap();
        bindings
            .set(&charges, &landing, &whole.slice_leading(1, 3).unwrap())
            .unwrap();
        let mut active = slot.activate(&plan).unwrap();
        let (outputs, completion) = active.attach(bindings, outputs).unwrap().submit().unwrap();
        completion.wait().unwrap();
        let doubled = values.iter().map(|value| 2.0 * value).collect::<Vec<_>>();
        let untouched = vec![-1.0; n as usize];
        assert_eq!(
            read_f32(&whole),
            [untouched.clone(), doubled.clone(), untouched].concat(),
            "{backend:?}: the stored rows"
        );
        assert_eq!(
            read_f32(&outputs.exported(&after).unwrap()),
            doubled.iter().map(|value| 3.0 * value).collect::<Vec<_>>(),
            "{backend:?}: read after the store"
        );
    }
}

/// Every class of one template seals into its layout with the template's
/// store: each class is a draft of its own, and the store is the same edge
/// in each.
#[test]
fn a_templates_classes_seal_their_store_into_its_layout() {
    let n = 8u64;
    for device in seismic_native_tests::every_device() {
        let backend = device.backend();
        let charges = seismic::Charges::tally(&device);
        let layout = NativeGraphMetadata::certify_group([2u64, 4].into_iter().map(|m| {
            let mut draft = device.native_graph_metadata();
            let input = draft.port(Element::f32(), &[m, n]).unwrap();
            let landing = draft.port(Element::f32(), &[m, n]).unwrap();
            let scaled = draft
                .enqueue::<scale_rows::Entry>(
                    &[],
                    &[("M", m), ("N", n)],
                    scale_rows::WorkflowArgs {
                        x: input.tensor().into(),
                        factor: seismic::Argument::from(2.0),
                    },
                )
                .unwrap()
                .value;
            draft.store(&scaled, &landing).unwrap();
            draft
        }))
        .unwrap();
        let kernel =
            scale_rows::native_for_device(&device, &NativeSpecialization::new().with_param("ROWS", 1))
                .unwrap();
        for m in [2u64, 4] {
            let mut graph = device.native_graph_with_layout(&layout);
            let input = graph.port(Element::f32(), &[m, n]).unwrap();
            let landing = graph.port(Element::f32(), &[m, n]).unwrap();
            let scaled = graph
                .enqueue(
                    &kernel,
                    scale_rows::WorkflowArgs {
                        x: input.tensor().into(),
                        factor: seismic::Argument::from(2.0),
                    },
                )
                .unwrap()
                .value;
            graph.store(&scaled, &landing).unwrap();
            let plan = graph
                .seal()
                .unwrap_or_else(|error| panic!("{backend:?} M = {m}: {error:?}"));
            let values = (0..m * n).map(|value| value as f32).collect::<Vec<_>>();
            let source =
                Tensor::from_host(&charges, Element::f32(), &[m, n], &f32_bytes(&values)).unwrap();
            let stored = Tensor::zeros(&charges, Element::f32(), &[m, n]).unwrap();
            let mut bindings = plan.bindings();
            bindings.set(&charges, &input, &source).unwrap();
            bindings.set(&charges, &landing, &stored).unwrap();
            let mut slot = plan.new_slot(&charges).unwrap();
            let (_, completion) = slot
                .attach(bindings, plan.new_outputs(&charges).unwrap())
                .unwrap()
                .submit()
                .unwrap();
            completion.wait().unwrap();
            assert_eq!(
                read_f32(&stored),
                values.iter().map(|value| 2.0 * value).collect::<Vec<_>>(),
                "{backend:?} M = {m}"
            );
        }
    }
}

/// A result is stored only into an external port that describes it
/// exactly, once, and is then not exported.
#[test]
fn a_store_takes_one_exact_external_port() {
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Cpu) else { return };
    let kernel =
        scale_rows::native_for_device(&device, &NativeSpecialization::new().with_param("ROWS", 1))
            .unwrap();
    let draft = |extents: &[u64], export: bool, twice: bool| {
        let mut graph = device.native_graph();
        let input = graph.port(Element::f32(), &[2, 8]).unwrap();
        let landing = graph.port(Element::f32(), extents).unwrap();
        let value = graph
            .enqueue(
                &kernel,
                scale_rows::WorkflowArgs {
                    x: input.tensor().into(),
                    factor: seismic::Argument::from(2.0),
                },
            )
            .unwrap()
            .value;
        let stored = graph.store(&value, &landing).is_ok()
            && (!twice || graph.store(&value, &landing).is_ok());
        if export {
            graph.export(&value).unwrap();
        }
        stored && graph.seal().is_ok()
    };
    assert!(draft(&[2, 8], false, false));
    assert!(!draft(&[2, 4], false, false), "a port of another shape");
    assert!(!draft(&[2, 8], true, false), "an exported result");
    assert!(!draft(&[2, 8], false, true), "a second store");
}

/// `NativeGraph::store_slice` writes each chunk's result directly into an
/// external port or a graph-local workspace port (`NativeGraph::local`) at its
/// leading-row offset, zero-copy, and downstream nodes read the assembled
/// full-M local port seamlessly on every available backend.
#[test]
fn store_slice_writes_external_and_local_ports_across_every_device() {
    let (m, chunk_m, n) = (64u64, 32u64, 8u64);
    for device in seismic_native_tests::every_device() {
        let backend = device.backend();
        let charges = seismic::Charges::tally(&device);
        let kernel =
            scale_rows::native_for_device(&device, &NativeSpecialization::new().with_param("ROWS", 1))
                .unwrap();
        let mut graph = device.native_graph();
        let input = graph.port(Element::f32(), &[m, n]).unwrap();
        let landing = graph.port(Element::f32(), &[m, n]).unwrap();
        let mid = graph.local(Element::f32(), &[m, n]).unwrap();

        for start in (0..m).step_by(chunk_m as usize) {
            let end = start + chunk_m;
            let chunk_in = input.tensor().slice_leading(start, end);
            let doubled = graph
                .enqueue(
                    &kernel,
                    scale_rows::WorkflowArgs {
                        x: (&chunk_in).into(),
                        factor: seismic::Argument::from(2.0),
                    },
                )
                .unwrap()
                .value;
            graph.store_slice(&doubled, &landing, start).unwrap();
            let scaled = graph
                .enqueue(
                    &kernel,
                    scale_rows::WorkflowArgs {
                        x: (&chunk_in).into(),
                        factor: seismic::Argument::from(5.0),
                    },
                )
                .unwrap()
                .value;
            graph.store_slice(&scaled, &mid, start).unwrap();
        }
        let after = graph
            .enqueue(
                &kernel,
                scale_rows::WorkflowArgs {
                    x: mid.tensor().into(),
                    factor: seismic::Argument::from(3.0),
                },
            )
            .unwrap()
            .value;
        graph.export(&after).unwrap();
        let plan = graph.seal().unwrap();
        // Only the local port `mid` lives in workspace (the two chunk results
        // write directly into `landing` and `mid` with zero extra scratch).
        assert_eq!(plan.workspace_bytes(), m * n * 4, "{backend:?}: workspace holds only local port");
        assert_eq!(plan.output_bytes(), m * n * 4, "{backend:?}: output holds only exported result");

        let values = (0..m * n).map(|v| (v as f32) * 0.25 + 1.0).collect::<Vec<_>>();
        let source =
            Tensor::from_host(&charges, Element::f32(), &[m, n], &f32_bytes(&values)).unwrap();
        let stored = Tensor::zeros(&charges, Element::f32(), &[m, n]).unwrap();
        let mut bindings = plan.bindings();
        bindings.set(&charges, &input, &source).unwrap();
        bindings.set(&charges, &landing, &stored).unwrap();
        let mut slot = plan.new_slot(&charges).unwrap();
        let (outputs, completion) = slot
            .attach(bindings, plan.new_outputs(&charges).unwrap())
            .unwrap()
            .submit()
            .unwrap();
        completion.wait().unwrap();

        assert_eq!(
            read_f32(&stored),
            values.iter().map(|v| 2.0 * v).collect::<Vec<_>>(),
            "{backend:?}: external store_slice rows"
        );
        assert_eq!(
            read_f32(&outputs.exported(&after).unwrap()),
            values.iter().map(|v| 15.0 * v).collect::<Vec<_>>(),
            "{backend:?}: local store_slice read by downstream node"
        );
    }
}

/// One certified `NativeGraphLayout` seals concrete `store_slice` plans whose
/// trailing extent varies across plans (changing each chunk's concrete byte
/// offset while keeping the layout's `StoragePlacement` invariant).
#[test]
fn store_slice_layout_seals_across_varying_trailing_widths() {
    let (m, chunk_m) = (64u64, 32u64);
    let widths = [6u64, 10u64]; // 32 * 6 * 4 = 768 B and 32 * 10 * 4 = 1280 B (both % 256 == 0)
    for device in seismic_native_tests::every_device() {
        let backend = device.backend();
        let charges = seismic::Charges::tally(&device);
        let layout = NativeGraphMetadata::certify_group(widths.into_iter().map(|n| {
            let mut draft = device.native_graph_metadata();
            let input = draft.port(Element::f32(), &[m, n]).unwrap();
            let landing = draft.port(Element::f32(), &[m, n]).unwrap();
            for start in (0..m).step_by(chunk_m as usize) {
                let end = start + chunk_m;
                let chunk_in = input.tensor().slice_leading(start, end);
                let scaled = draft
                    .enqueue::<scale_rows::Entry>(
                        &[],
                        &[("M", chunk_m), ("N", n)],
                        scale_rows::WorkflowArgs {
                            x: (&chunk_in).into(),
                            factor: seismic::Argument::from(2.0),
                        },
                    )
                    .unwrap()
                    .value;
                draft.store_slice(&scaled, &landing, start).unwrap();
            }
            draft
        }))
        .unwrap();
        let kernel =
            scale_rows::native_for_device(&device, &NativeSpecialization::new().with_param("ROWS", 1))
                .unwrap();
        for n in widths {
            let mut graph = device.native_graph_with_layout(&layout);
            let input = graph.port(Element::f32(), &[m, n]).unwrap();
            let landing = graph.port(Element::f32(), &[m, n]).unwrap();
            for start in (0..m).step_by(chunk_m as usize) {
                let end = start + chunk_m;
                let chunk_in = input.tensor().slice_leading(start, end);
                let scaled = graph
                    .enqueue(
                        &kernel,
                        scale_rows::WorkflowArgs {
                            x: (&chunk_in).into(),
                            factor: seismic::Argument::from(2.0),
                        },
                    )
                    .unwrap()
                    .value;
                graph.store_slice(&scaled, &landing, start).unwrap();
            }
            let plan = graph
                .seal()
                .unwrap_or_else(|e| panic!("{backend:?} n={n}: {e:?}"));
            let values = (0..m * n).map(|v| v as f32).collect::<Vec<_>>();
            let source =
                Tensor::from_host(&charges, Element::f32(), &[m, n], &f32_bytes(&values)).unwrap();
            let stored = Tensor::zeros(&charges, Element::f32(), &[m, n]).unwrap();
            let mut bindings = plan.bindings();
            bindings.set(&charges, &input, &source).unwrap();
            bindings.set(&charges, &landing, &stored).unwrap();
            let mut slot = plan.new_slot(&charges).unwrap();
            let (_, completion) = slot
                .attach(bindings, plan.new_outputs(&charges).unwrap())
                .unwrap()
                .submit()
                .unwrap();
            completion.wait().unwrap();
            assert_eq!(
                read_f32(&stored),
                values.iter().map(|v| 2.0 * v).collect::<Vec<_>>(),
                "{backend:?} n={n}"
            );
        }
    }
}

/// `store_slice` enforces alignment (`BUFFER_ALIGNMENT = 256 B`), bounds,
/// pairwise slice disjointness, and non-exported results by construction.
#[test]
fn store_slice_validates_alignment_bounds_and_disjointness() {
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Cpu) else { return };
    let kernel =
        scale_rows::native_for_device(&device, &NativeSpecialization::new().with_param("ROWS", 1))
            .unwrap();
    let check = |m: u64, n: u64, slices: &[(u64, u64)], export_first: bool| -> bool {
        let mut graph = device.native_graph();
        let input = graph.port(Element::f32(), &[m, n]).unwrap();
        let landing = graph.port(Element::f32(), &[m, n]).unwrap();
        for (idx, &(start, len)) in slices.iter().enumerate() {
            let chunk = input.tensor().slice_leading(0, len);
            let value = graph
                .enqueue(
                    &kernel,
                    scale_rows::WorkflowArgs {
                        x: (&chunk).into(),
                        factor: seismic::Argument::from(2.0),
                    },
                )
                .unwrap()
                .value;
            if graph.store_slice(&value, &landing, start).is_err() {
                return false;
            }
            if export_first && idx == 0 {
                graph.export(&value).unwrap();
            }
        }
        graph.seal().is_ok()
    };

    // Valid aligned disjoint slices: 16 * 16 * 4 = 1024 B (% 256 == 0).
    assert!(check(32, 16, &[(0, 16), (16, 16)], false));
    // Misaligned offset: 1 * 8 * 4 = 32 B (% 256 != 0).
    assert!(!check(16, 8, &[(1, 8)], false), "misaligned leading_offset");
    // Out-of-bounds slice: 16 + 20 > 32.
    assert!(!check(32, 16, &[(16, 20)], false), "out-of-bounds slice");
    // Overlapping slices: [0..24) and [16..32) both aligned (16 * 16 * 4 = 1024 B).
    assert!(!check(32, 16, &[(0, 24), (16, 16)], false), "overlapping slices");
    // Exported stored slice.
    assert!(!check(32, 16, &[(0, 16), (16, 16)], true), "exported stored slice");
}
