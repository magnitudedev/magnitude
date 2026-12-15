//! Routed expert readiness is expressed by typed rings and leases. The compiler
//! must preserve their protocol and the runtime must enforce the same authority
//! and index bounds when binding a direct call or a composed step.

use std::collections::HashMap;
use std::sync::Arc;

use seismic_lang::ids::StableEntryId;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{DeviceId, StagedBindings};
use seismic_lang::registry::{representation, BackendName};
use seismic_runtime::api::tensor::TensorInner;
use seismic_runtime::artifacts::{DeviceOptions, MemoryStore, ProgramStore};
use seismic_runtime::compile_bridge::cuda_device_spec_from_props;
use seismic_runtime::devices::Devices;
use seismic_runtime::execution::dispatch::{
    bind_lease_payload_planes, tensor_geometry, DispatchScalarSource, RingProjection, ScalarRefinement,
};
use seismic_runtime::execution::{
    compile_for_device, enqueue_formed, form_for_device, prepare_launch, BindingGenerations,
    BoundArg, CertValidationError, CompiledStepPlan, ComposedStepGraphBuilder, DeviceReaper,
    DispatchArgs, DispatchError, DispatchTensorSource, NodeWorkloadMetrics,
    RingHandle, ScalarArg, StepGraphError, StepLaunchNode, StepNodeAction, StepNodeId,
    StepNodeKind, CHANNEL_ABI_VERSION, CHANNEL_HEADER_ALIGN_BYTES,
};
use seismic_runtime::memory::Charges;
use seismic_schedule::planning::ProtocolOp;

const ROUTED: &str = include_str!("../../../engine/kernels/computations/routed.seismic");
const FLIGHT: u32 = 4;
const LANES: u32 = 65;

#[test]
fn routed_ready_paths_preserve_channels_and_protocol_in_ptx() {
    let device = cuda_device_spec_from_props(None, Some((12, 0)));
    let cases: [(&str, &[&str], bool); 6] = [
        ("routed_down_sited", &["A", "R"], false),
        ("routed_output_sited", &["A"], false),
        ("routed_output_streamed", &["A", "EDW", "SDW"], false),
        ("routed_land", &["SG", "SU", "SD", "UG", "UU", "UD"], false),
        ("routed_round", &["SG", "SU", "SD", "U"], false),
        ("routed_round", &["SG", "SU", "SD", "U"], true),
    ];
    for (entry, elements, specialized) in cases {
        let mut spec = StagedBindings::default();
        for &param in elements {
            let repr = match param {
                "SG" | "SU" | "SD" => "gguf_nvfp4",
                "UG" | "UU" | "UD" | "EDW" | "SDW" => "nvfp4g16@rows32",
                "R" => "f32",
                _ => "bf16",
            };
            spec.reprs.insert(
                param.into(),
                representation(repr).expect("routed representation"),
            );
        }
        if specialized {
            spec.known_dims.insert("FLIGHT".into(), FLIGHT);
            spec.known_dims.insert("LANES".into(), LANES);
        }

        let prepared = compile_for_device(ROUTED, entry, &spec, PrecisionContract::Exact, &device)
            .unwrap_or_else(|e| panic!("{entry} ({spec:?}): {e}"));
        assert!(!prepared.lowered_kernels().is_empty(), "{entry}");
        for kernel in prepared.lowered_kernels() {
            assert!(kernel.source.text.contains(".entry"), "{entry}");
        }
        let layout = prepared.dispatch_layout();
        let ops = &prepared.protocol_graph().nodes;
        let stream = matches!(entry, "routed_land" | "routed_round");
        let ring = ops
            .iter()
            .find_map(|node| match &node.op {
                ProtocolOp::RingStream { ring, .. } if stream => Some(*ring),
                ProtocolOp::RingAwait { ring, .. } if !stream => Some(*ring),
                _ => None,
            })
            .unwrap_or_else(|| panic!("{entry} lost its readiness operation"));

        assert!(
            layout.tensor_params.iter().any(|p| match &p.source {
                DispatchTensorSource::Ring {
                    ring: id,
                    projection,
                    ..
                } if *id == ring => {
                    if entry == "routed_round" {
                        matches!(projection, RingProjection::SignalPlane { .. })
                    } else {
                        matches!(projection, RingProjection::LeasePlane(_))
                    }
                }
                _ => false,
            }),
            "{entry} lost the payload projection for its ready record"
        );

        let (_, abi) = prepared
            .channel_abis()
            .iter()
            .find(|(id, _)| *id == ring)
            .unwrap_or_else(|| panic!("{entry} lost its channel ABI"));
        assert_eq!(abi.version, CHANNEL_ABI_VERSION);
        assert!(
            abi.origin_align_bytes >= CHANNEL_HEADER_ALIGN_BYTES
                && abi.origin_align_bytes.is_power_of_two()
        );
        assert!(
            abi.header_stride_bytes >= CHANNEL_HEADER_ALIGN_BYTES
                && abi
                    .header_stride_bytes
                    .is_multiple_of(CHANNEL_HEADER_ALIGN_BYTES)
        );
        assert!(
            ops.iter().any(|node| matches!(node.op,
            ProtocolOp::RingDrain {ring: r, single_record_epoch: true, ..} if r == ring)),
            "{entry} lost its per-record drain"
        );
        if entry == "routed_round" {
            for name in ["slot", "round_lane"] {
                assert!(layout.scalar_params.iter().any(|slot| slot.name == name && matches!(
                    slot.source, DispatchScalarSource::Refined(ScalarRefinement::Index, _))),
                    "{entry} lost the {name} index bound");
            }
        }
    }
}

#[test]
fn direct_and_composed_binds_agree_on_ring_authority_shape_and_lane_bounds() {
    let device = Devices::discover(&[])
        .expect("discover devices")
        .open_backend_with(
            BackendName::Cpu,
            DeviceOptions {
                artifacts: Some(Arc::new(ProgramStore::new(
                    Arc::new(MemoryStore::default()),
                ))),
                graph_cost: None,
            },
        )
        .expect("open CPU device");
    let charges = Charges::tally(&device);
    let mut spec = StagedBindings::default();
    spec.known_dims.insert("FLIGHT".into(), FLIGHT);
    spec.known_dims.insert("LANES".into(), LANES);
    let entry = "routed_scratch_grids";
    let kernel = form_for_device(&device, ROUTED, entry, &spec, PrecisionContract::Exact)
        .expect("form the nonblocking ring peek");
    let abi = &kernel.prepared().channel_abis()[0].1;
    let ring = RingHandle::new(FLIGHT * LANES, abi.clone(), Arc::new(DeviceReaper::new()))
        .expect("create the runtime-owned ring");

    let short = RingHandle::new(1, abi.clone(), Arc::new(DeviceReaper::new())).unwrap();
    let mut widened = abi.clone();
    widened.header_stride_bytes *= 2;
    let wrong_stride =
        RingHandle::new(FLIGHT * LANES / 2, widened, Arc::new(DeviceReaper::new())).unwrap();

    // Even if a caller bypasses generated bindings, a tensor subview at byte
    // offset 4 cannot substitute for the aligned runtime-owned header buffer.
    let storage = TensorInner::zeros(&charges, representation("i32").unwrap(), &[10]).unwrap();
    let shifted = Arc::new(storage.slice_leading(1, 9).unwrap());
    assert_eq!(tensor_geometry(&shifted).byte_offset, 4);
    let grids =
        Arc::new(TensorInner::zeros(&charges, representation("u32").unwrap(), &[1, 3]).unwrap());

    #[derive(Clone, Copy, Debug)]
    enum Input {
        Correct,
        Forged,
        Short,
        WrongStride,
    }
    let args = |input: Input, lane: u32| DispatchArgs {
        params: vec![
            (
                "ring",
                match input {
                    Input::Correct => BoundArg::Ring(&ring),
                    Input::Forged => BoundArg::Tensor {
                        tensor: &shifted,
                        cert: None,
                        mutable: true,
                    },
                    Input::Short => BoundArg::Ring(&short),
                    Input::WrongStride => BoundArg::Ring(&wrong_stride),
                },
            ),
            ("FLIGHT", BoundArg::Dim(u64::from(FLIGHT))),
            ("LANES", BoundArg::Dim(u64::from(LANES))),
            ("slot", BoundArg::Scalar(ScalarArg::U32(FLIGHT - 1))),
            ("window_base", BoundArg::Scalar(ScalarArg::U32(lane))),
            ("epoch", BoundArg::Scalar(ScalarArg::U64(1))),
            ("round_records", BoundArg::Scalar(ScalarArg::U32(1))),
            (
                "grids",
                BoundArg::Tensor {
                    tensor: &grids,
                    cert: None,
                    mutable: true,
                },
            ),
        ],
        outputs: Vec::new(),
    };
    prepare_launch(&device, &kernel, &args(Input::Correct, LANES - 1), None)
        .expect("last legal record must bind");

    let mut builder = ComposedStepGraphBuilder::new();
    let id = StepNodeId(0);
    builder
        .add_node(StepLaunchNode {
            id,
            name: entry.into(),
            device: DeviceId(0),
            predecessors: vec![],
            pdl_eligible: false,
            kind: StepNodeKind::KernelLaunch {
                scratch_reads: vec![],
                scratch_writes: vec![],
                external_writes: vec![tensor_geometry(&grids)],
                cascade_groups: vec![],
                cert_inputs: vec![],
                lease_transitions: vec![],
                indirect_grid: None,
            },
            workload: NodeWorkloadMetrics::default(),
        })
        .expect("add peek");
    let graph = builder.finalize().expect("finalize step");
    let producer = StableEntryId::from_step_digest(graph.graph_compat_digest().0);
    let mut plan =
        CompiledStepPlan::compile_with_charges(graph, Arc::clone(&device), producer, charges);

    for (generation, input, lane) in [
        (1, Input::Forged, 0),
        (2, Input::Correct, LANES),
        (3, Input::Short, 0),
        (4, Input::WrongStride, 0),
    ] {
        let direct = enqueue_formed(&device, &kernel, &args(input, lane))
            .err()
            .expect("reject invalid direct ring binding");
        let rejected_as_expected = match (&direct, input) {
            (
                DispatchError::UnexpectedArgKind {
                    param,
                    expected: "ring handle",
                },
                Input::Forged,
            ) => param == "ring",
            (
                DispatchError::CertValidation {
                    param,
                    error: CertValidationError::IndexOutOfBounds { value, bound, .. },
                    ..
                },
                Input::Correct,
            ) => param == "window_base" && *value == u64::from(LANES) && *bound == u64::from(LANES),
            (DispatchError::SymEval(message), Input::Short) => message.contains("tensor extent"),
            (DispatchError::SymEval(message), Input::WrongStride) => {
                message.contains("header stride")
            }
            _ => false,
        };
        assert!(rejected_as_expected, "{input:?}: {direct}");
        let action = StepNodeAction::FormedKernel {
            formed: &kernel,
            args: args(input, lane),
            indirect_count_tensor: None,
        };
        let graph_error = plan
            .rebind_and_execute(
                None,
                BindingGenerations::new(generation),
                &HashMap::new(),
                HashMap::from([(id, action)]),
                None,
            )
            .err()
            .expect("reject invalid composed ring binding");
        assert_eq!(
            graph_error,
            StepGraphError::DispatchFailed(direct.to_string())
        );
    }

    // Registration cannot redirect a record to a different ring or replace
    // its planes under an existing consumer.
    let (lease, observer) = ring.instance().reserve_device_signal(Vec::new()).unwrap();
    let bind = |handle: &RingHandle| {
        bind_lease_payload_planes(&lease, handle, &device, [("grid".into(), grids.clone())])
    };
    assert!(bind(&short).unwrap_err().contains("invalid lease"));
    assert!(!observer.has_payload());
    bind(&ring).expect("bind the reserved record");
    for _ in 0..2 {
        assert!(bind(&ring).unwrap_err().contains("already bound"));
    }
    assert!(observer.has_payload());
    let reader = observer.try_acquire_projection().expect("projection");
    assert_eq!(ring.instance().abort_device_signal(lease), 0);
    assert!(observer.has_payload());
    drop(reader);
    assert_eq!(ring.poll_reclaim(), 1);
    assert!(!observer.has_payload());
}
