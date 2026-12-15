use seismic::kernel::{
    BindingGenerations, CompiledKernel, ComposedStepGraphBuilder, KernelEntry, NodeWorkloadMetrics,
    ScratchSlotId, ScratchSlotSpec, ScratchWriteSpec, StepLaunchNode, StepNodeId, StepNodeKind,
};
use seismic::step::{ViewGeometryKey, WriteCoverageProof};
use seismic::{BackendName, Charges, Device, Devices, Element, Tensor};
use seismic_lang::program::DeviceId;
use std::collections::HashMap;

mod kernels {
    include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
}
use kernels::{add_f32, add_owned_f32, read_first, scale_f32, silu_f32};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn matrix(charges: &Charges, values: &[f32]) -> Result<Tensor> {
    let rows = u64::try_from(values.len() / 2)?;
    Ok(Tensor::from_host(
        charges,
        Element::f32(),
        &[rows, 2],
        &bytes(values),
    )?)
}

fn verify_polymorphic_native(device: &Device, charges: &Charges) -> Result<()> {
    for (e, data, expected) in [
        (Element::f16(), 0x4200_u16.to_le_bytes().to_vec(), 3.0),
        (Element::bf16(), 0x40c0_u16.to_le_bytes().to_vec(), 6.0),
        (Element::f32(), bytes(&[-1.5]), -1.5),
    ] {
        let x = Tensor::from_host(charges, e, &[1], &data)?;
        let mut result = Tensor::zeros(charges, Element::f32(), &[1])?;
        let kernel = device.prepare_native_kernel::<read_first::Entry>(&read_first::Spec {
            e,
            precision: Default::default(),
        })?;
        kernel.call(
            charges,
            read_first::Args {
                x: &x,
                result: &mut result,
            },
        )?;
        assert_eq!(result.read_to_host()?, bytes(&[expected]));
    }
    Ok(())
}

// This graph binds two launches of one compiled entry. The generated bindings
// supply the actual writable views, including allocation identity and offsets.
fn scale_destination(args: &scale_f32::Args<'_>) -> ViewGeometryKey {
    scale_f32::Entry::bind_args(args, None)
        .writable_geometry()
        .next()
        .expect("scale has one writable parameter")
}

fn verify_replay(charges: &Charges, scale: &CompiledKernel<scale_f32::Entry>) -> Result<()> {
    let input = matrix(charges, &[1.0, 2.0])?;
    let mut scratch = Tensor::zeros(charges, Element::f32(), input.extents())?;
    let intermediate = scratch.reshape(input.extents())?;
    let mut output = Tensor::zeros(charges, Element::f32(), input.extents())?;
    let mut first = scale_f32::Args {
        x: &input,
        result: &mut scratch,
        factor: 2.0,
    };
    let mut second = scale_f32::Args {
        x: &intermediate,
        result: &mut output,
        factor: 3.0,
    };
    let temp = scale_destination(&first);
    let destination = scale_destination(&second);
    let slot = ScratchSlotId(0);
    let mut graph = ComposedStepGraphBuilder::new();
    graph.set_graph_captured(true);
    graph
        .add_scratch_slot(ScratchSlotSpec {
            id: slot,
            byte_len: temp.byte_len,
            align_bytes: 4,
            geometry: temp,
        })
        .expect("register intermediate");
    for (id, predecessors, scratch_reads, scratch_writes, external_writes) in [
        (
            StepNodeId(0),
            vec![],
            vec![],
            vec![ScratchWriteSpec {
                slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            }],
            vec![],
        ),
        (
            StepNodeId(1),
            vec![StepNodeId(0)],
            vec![slot],
            vec![],
            vec![destination],
        ),
    ] {
        graph
            .add_node(StepLaunchNode {
                id,
                name: scale_f32::Entry::NAME.into(),
                device: DeviceId(0),
                predecessors,
                pdl_eligible: false,
                kind: StepNodeKind::KernelLaunch {
                    scratch_reads,
                    scratch_writes,
                    external_writes,
                    cascade_groups: vec![],
                    cert_inputs: vec![],
                    lease_transitions: vec![],
                    indirect_grid: None,
                },
                workload: NodeWorkloadMetrics::default(),
            })
            .expect("add scale stage");
    }
    let graph = graph.finalize().expect("verify scale graph");
    assert_eq!(
        graph.scratch_arena_bytes(),
        seismic::sizing::aligned(intermediate.byte_len())
    );
    let mut plan = seismic::step::compile(graph, charges).expect("compile step on its owning device");
    let formed = scale.formed().expect("prepared on an opened device");
    let mut allocations = None;
    for (generation, a, b, expected) in [(1, 2.0, 3.0, [6.0, 12.0]), (2, 4.0, 5.0, [20.0, 40.0])] {
        first.factor = a;
        second.factor = b;
        let actions = [&first, &second]
            .into_iter()
            .enumerate()
            .map(|(i, args)| {
                (
                    StepNodeId(i as u32),
                    seismic::step::action(formed, scale_f32::Entry::bind_args(args, None), None),
                )
            })
            .collect();
        let bindings = BindingGenerations::from_graph(plan.graph(), plan.index_cache(), generation);
        plan.rebind_and_execute(None, bindings, &HashMap::new(), actions, None)
            .map_err(|e| format!("execute scale graph: {e:?}"))?;
        assert_eq!(second.result.read_to_host()?, bytes(&expected));
        let current = plan.scratch_arena().allocation_count();
        assert_eq!(*allocations.get_or_insert(current), current);
    }
    Ok(())
}

fn verify_views(charges: &Charges, scale: &CompiledKernel<scale_f32::Entry>) -> Result<()> {
    // Two shapes can use the same allocation. A retained alias pins it.
    let input = matrix(charges, &[2.0, 3.0, 4.0, 5.0])?;
    let mut output = Tensor::zeros(charges, Element::f32(), input.extents())?;
    scale.dispatch_in_place(&scale_f32::Args {
        x: &input,
        factor: 2.0,
        result: &mut output,
    })?;
    assert_eq!(output.read_to_host()?, bytes(&[4.0, 6.0, 8.0, 10.0]));
    let small = matrix(charges, &[3.0, 7.0])?;
    let mut row = output.slice_leading(0, 1)?;
    scale.dispatch_in_place(&scale_f32::Args {
        x: &small,
        factor: 4.0,
        result: &mut row,
    })?;
    assert_eq!(Tensor::reclaimable_bytes([&output])?, 0);
    drop(output);
    assert_eq!(row.read_to_host()?, bytes(&[12.0, 28.0]));

    // Host-prewritten storage stays alive across unrelated work.
    let mut local = Tensor::zeros(charges, Element::f32(), &[1, 2])?;
    local.write_from_host(&bytes(&[2.0, 5.0]))?;
    let prewritten = local.reshape(&[1, 2])?;
    let unrelated = matrix(charges, &[100.0, 100.0])?;
    scale.dispatch_in_place(&scale_f32::Args {
        x: &unrelated,
        factor: 10.0,
        result: &mut row,
    })?;
    scale.dispatch_in_place(&scale_f32::Args {
        x: &prewritten,
        factor: 3.0,
        result: &mut row,
    })?;
    assert_eq!(row.read_to_host()?, bytes(&[6.0, 15.0]));
    assert_eq!(local.read_to_host()?, bytes(&[2.0, 5.0]));
    assert_eq!(Tensor::reclaimable_bytes([&local])?, 0);
    drop(prewritten);
    assert_eq!(Tensor::reclaimable_bytes([&local])?, local.storage_bytes());

    // Bind disjoint slices of a reserved result. The untouched row must survive.
    let source = matrix(charges, &[1.0, 2.0, 3.0, 4.0, 0.0, 0.0])?;
    let entry = matrix(charges, &[0.0, 0.0, 0.0, 0.0, 9.0, 10.0])?;
    let mut destination = Tensor::zeros(charges, Element::f32(), entry.extents())?;
    scale.dispatch_in_place(&scale_f32::Args {
        x: &entry,
        factor: 1.0,
        result: &mut destination,
    })?;
    for (i, factor) in [(0, 10.0), (1, 100.0)] {
        scale.dispatch_in_place(&scale_f32::Args {
            x: &source.slice_leading(i, i + 1)?,
            factor,
            result: &mut destination.slice_leading(i, i + 1)?,
        })?;
    }
    assert_eq!(
        destination.read_to_host()?,
        bytes(&[10.0, 20.0, 300.0, 400.0, 9.0, 10.0])
    );
    Ok(())
}

fn main() -> Result<()> {
    let device = Devices::discover(&[])?.open_backend(BackendName::Metal)?;
    let charges = Charges::tally(&device);
    let x = matrix(&charges, &[1.0, 2.0, 3.0, 4.0])?;
    let y = matrix(&charges, &[10.0, 20.0, 30.0, 40.0])?;
    let mut result = Tensor::zeros(&charges, Element::f32(), x.extents())?;
    let mut wrong = Tensor::zeros(&charges, Element::f32(), &[4])?;
    let spec = add_f32::Spec {
        precision: Default::default(),
    };
    let add = device.prepare_native_kernel::<add_f32::Entry>(&spec)?;
    assert!(add
        .call(
            &charges,
            add_f32::Args {
                x: &x,
                y: &y,
                result: &mut wrong
            }
        )
        .is_err());
    assert_eq!(wrong.read_to_host()?, bytes(&[0.0; 4]));
    let portable = device.prepare_kernel::<add_f32::Entry>(&spec)?;
    for kernel in [&portable, &add] {
        result.write_from_host(&bytes(&[0.0; 4]))?;
        kernel.call(
            &charges,
            add_f32::Args {
                x: &x,
                y: &y,
                result: &mut result,
            },
        )?;
        assert_eq!(result.read_to_host()?, bytes(&[11.0, 22.0, 33.0, 44.0]));
    }

    let owned = device.prepare_native_kernel::<add_owned_f32::Entry>(&add_owned_f32::Spec {
        precision: Default::default(),
    })?;
    assert!(owned
        .call(&charges, add_owned_f32::Args { x: &x, y: &wrong })
        .is_err());
    let sum = owned
        .enqueue_call(&charges, add_owned_f32::Args { x: &x, y: &y })?
        .wait()?
        .value;
    assert_eq!(sum.read_to_host()?, bytes(&[11.0, 22.0, 33.0, 44.0]));
    owned
        .enqueue(
            &add_owned_f32::Args { x: &sum, y: &y },
            &add_owned_f32::OutputArgs { value: &mut result },
        )?
        .wait()?;
    assert_eq!(result.read_to_host()?, bytes(&[21.0, 42.0, 63.0, 84.0]));

    let scale = device.prepare_native_kernel::<scale_f32::Entry>(&scale_f32::Spec {
        precision: Default::default(),
    })?;
    scale.dispatch_in_place(&scale_f32::Args {
        x: &x,
        factor: 2.5,
        result: &mut result,
    })?;
    assert_eq!(result.read_to_host()?, bytes(&[2.5, 5.0, 7.5, 10.0]));

    let mut scaled = result.reshape(&[1, 4])?;
    scale.dispatch_in_place(&scale_f32::Args {
        x: &sum.reshape(&[1, 4])?,
        factor: 3.0,
        result: &mut scaled,
    })?;
    let final_sum = owned.call(
        &charges,
        add_owned_f32::Args {
            x: &scaled,
            y: &x.reshape(&[1, 4])?,
        },
    )?;
    assert_eq!(
        final_sum.value.read_to_host()?,
        bytes(&[34.0, 68.0, 102.0, 136.0])
    );

    let silu = device.prepare_native_kernel::<silu_f32::Entry>(&silu_f32::Spec {
        precision: Default::default(),
    })?;
    silu.dispatch_in_place(&silu_f32::Args {
        x: &x,
        result: &mut result,
    })?;
    for (i, chunk) in result.read_to_host()?.chunks_exact(4).enumerate() {
        let input = (i + 1) as f32;
        let expected = input / (1.0 + (-input).exp());
        let actual = f32::from_le_bytes(chunk.try_into()?);
        assert!((actual - expected).abs() < 1e-5);
    }

    verify_polymorphic_native(&device, &charges)?;
    verify_replay(&charges, &scale)?;
    verify_views(&charges, &scale)?;
    println!(
        "Typed Metal kernels and step replay passed on {}",
        device.info().name()
    );
    Ok(())
}
