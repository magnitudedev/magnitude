//! Stage 1 Lane 1C End-to-End Ragged-Step Acceptance Test.
//!
//! Exercises the complete Seismic ragged step lifecycle on real compiled
//! `computations` entries on CPU:
//!   `form_for_device` (prepare_kernel)
//!   → `StepQuote::analyze` (pure analytical, zero shadow ledger)
//!   → `ComposedStepGraph` (real compute kernel + Transfer edge + Collective edge
//!      + conditional/indirect routed group + standalone LeaseOp + EventFence)
//!   → `CompiledStepPlan::compile_with_charges` + `rebind_and_revalidate` + `execute_revalidated`
//!   → numerical verification + `BufferCert` / `ExecutionHazardPin` / real `Charges` release
//!   → replay on the SAME plan with changed `BindingGenerations` (new page generation)
//!      and `used[0] == 0` indirect skip
//!   → pre-execution, post-revalidation, and mid-execution cancellation paths
//!      verifying ZERO leaked `ExecutionHazardPin`s or `Charges` bytes.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use seismic_lang::ids::StableEntryId;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry::{representation, BackendName};
use seismic_lang::program::{CollectiveOp, DeviceId, LeaseState, MemoryScope, RankId, ReduceOp, StagedBindings};
use seismic_runtime::api::tensor::TensorInner;
use seismic_runtime::artifacts::{DeviceOptions, MemoryStore, ProgramStore};
use seismic_runtime::devices::Devices;
use seismic_runtime::memory::{Charges, Tally};
use seismic_runtime::execution::{
    form_for_device, BindingGenerations, BoundArg, CertInputEdge, CompiledStepPlan,
    ComposedStepGraph, ComposedStepGraphBuilder, DeviceLeaseSlotId, DeviceLeaseTransition,
    DispatchArgs, EventOpKind, IndirectGridSpec, NodeExecutionOutcome, NodeWorkloadMetrics,
    PrefixMaskKind, PrivateSuffixSpan, ResolvedObligation, ScalarArg, ScratchSlotId,
    ScratchSlotSpec, ScratchWriteSpec, SharedPrefixGroup, StepCancellationToken,
    StepExecutionMode, StepGraphError, StepLaunchNode, StepNodeAction, StepNodeId, StepNodeKind,
    StepQuote, TransferDirection, ViewGeometryKey, WriteCoverageProof,
};

const RESIDUAL_SOURCE: &str =
    include_str!("../../../engine/kernels/computations/residual.seismic");

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32(t: &TensorInner) -> Vec<f32> {
    t.read_to_host()
        .expect("read f32 tensor to host")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn dummy_entry_id(byte: u8) -> StableEntryId {
    let raw = [byte; 32];
    let encoded = postcard::to_stdvec(&raw).expect("encode StableEntryId");
    postcard::from_bytes(&encoded).expect("decode StableEntryId")
}

fn scratch_geom(alloc_id: u64, elems: u64) -> ViewGeometryKey {
    ViewGeometryKey {
        allocation_id: alloc_id,
        slab_lease: None,
        byte_offset: 0,
        byte_len: elems * 4,
        repr: representation("f32").expect("f32 repr"),
        shape: vec![elems as usize],
        strides: vec![1],
    }
}

fn build_ragged_step_graph(
    slot0_alloc_id: u64,
    slot1_alloc_id: u64,
    prefix_generation: u64,
    shared_page_ids: Vec<u32>,
    private_page_ids: Vec<u32>,
    transfer_bytes: u64,
    o_rows: u32,
) -> ComposedStepGraph {
    let mut b = ComposedStepGraphBuilder::new();
    b.set_graph_captured(true);

    let slot0 = ScratchSlotId(0);
    let slot1 = ScratchSlotId(1);
    b.add_scratch_slot(ScratchSlotSpec {
        id: slot0,
        byte_len: transfer_bytes.max(256),
        align_bytes: 256,
        geometry: scratch_geom(slot0_alloc_id, (transfer_bytes.max(256)) / 4),
    })
    .expect("add scratch slot 0");
    b.add_scratch_slot(ScratchSlotSpec {
        id: slot1,
        byte_len: transfer_bytes.max(256),
        align_bytes: 256,
        geometry: scratch_geom(slot1_alloc_id, (transfer_bytes.max(256)) / 4),
    })
    .expect("add scratch slot 1");

    let published_ob = ResolvedObligation::IndexBounds {
        bound: 64,
        absent_sentinel: None,
    };
    let lease_slot = DeviceLeaseSlotId(0);

    // Node 0: real `post_norm_residual` kernel, publishes BufferCert on slot0,
    // produces device-side Option<Lease>, carries SharedPrefixGroup cascade descriptor.
    b.add_node(StepLaunchNode {
        id: StepNodeId(0),
        name: "post_norm_residual".into(),
        device: DeviceId(0),
        predecessors: vec![],
        pdl_eligible: false,
        kind: StepNodeKind::KernelLaunch {
            scratch_reads: vec![],
            scratch_writes: vec![ScratchWriteSpec {
                slot: slot0,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: Some(published_ob.clone()),
            }],
            external_writes: vec![],
            cascade_groups: vec![SharedPrefixGroup {
                group_id: 1,
                shared_page_ids,
                generation: prefix_generation,
                shared_token_len: 128,
                mask_kind: PrefixMaskKind::Causal,
                suffixes: vec![PrivateSuffixSpan {
                    query_row_start: 0,
                    query_row_end: o_rows,
                    private_page_ids,
                    private_token_len: 16,
                }],
            }],
            cert_inputs: vec![],
            lease_transitions: vec![DeviceLeaseTransition::Produce {
                slot: lease_slot,
                ring_instance_id: 11,
                initial_state: LeaseState::InFlight,
                optional: true,
            }],
            indirect_grid: None,
        },
        workload: NodeWorkloadMetrics {
            compute: seismic_schedule::planner::ComputeDemand::vector_fp32(4_096.0),
            dram_bytes: 16_384,
            l2_bytes: 4_096,
            ..NodeWorkloadMetrics::default()
        },
    })
    .expect("add node 0");

    // Node 1: non-kernel Transfer edge (DeviceToDevice copy from post_norm_residual output).
    b.add_node(StepLaunchNode {
        id: StepNodeId(1),
        name: "d2d_transfer_routed_input".into(),
        device: DeviceId(0),
        predecessors: vec![StepNodeId(0)],
        pdl_eligible: false,
        kind: StepNodeKind::Transfer {
            direction: TransferDirection::DeviceToDevice,
            byte_len: transfer_bytes,
            src_scratch: Some(slot0.at(0)),
            dst_scratch: None,
        },
        workload: NodeWorkloadMetrics::default(),
    })
    .expect("add node 1");

    // Node 2: non-kernel Collective edge (single-rank AllReduce identity/copy).
    b.add_node(StepLaunchNode {
        id: StepNodeId(2),
        name: "single_rank_allreduce".into(),
        device: DeviceId(0),
        predecessors: vec![StepNodeId(1)],
        pdl_eligible: false,
        kind: StepNodeKind::Collective {
            realization: None,
            op: CollectiveOp::AllReduce(ReduceOp::Sum),
            ranks: vec![RankId(0)],
            payload_bytes: transfer_bytes,
            memory_scope: MemoryScope::Device,
            exact_floor: true,
            src_scratch: None,
            dst_scratch: None,
        },
        workload: NodeWorkloadMetrics::default(),
    })
    .expect("add node 2");

    // Node 3: conditional / ragged routed `moe_tail` gated by device indirect `used[0]`,
    // consuming cross-launch BufferCert handoff from Node 0 and transitioning lease -> Ready.
    b.add_node(StepLaunchNode {
        id: StepNodeId(3),
        name: "indirect_moe_tail".into(),
        device: DeviceId(0),
        predecessors: vec![StepNodeId(2)],
        pdl_eligible: true,
        kind: StepNodeKind::KernelLaunch {
            scratch_reads: vec![slot0],
            scratch_writes: vec![ScratchWriteSpec {
                slot: slot1,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            }],
            external_writes: vec![],
            cascade_groups: vec![],
            cert_inputs: vec![CertInputEdge::CrossLaunchHandoff {
                producer: StepNodeId(0),
                published_slot: slot0,
                required_obligation: published_ob,
            }],
            lease_transitions: vec![DeviceLeaseTransition::Transition {
                slot: lease_slot,
                expected_from: LeaseState::InFlight,
                next_state: LeaseState::Ready,
            }],
            indirect_grid: Some(IndirectGridSpec {
                command_slot: None,
                command_param: Some("used_cta_count".into()),
                max_grid: [o_rows, 1, 1],
                producer: None, // the host supplies indirect_cmd on each replay
            }),
        },
        workload: NodeWorkloadMetrics {
            compute: seismic_schedule::planner::ComputeDemand::vector_fp32(8_192.0),
            dram_bytes: 32_768,
            l2_bytes: 8_192,
            ..NodeWorkloadMetrics::default()
        },
    })
    .expect("add node 3");

    // Node 4: standalone non-kernel LeaseOp linearly retiring device lease.
    b.add_node(StepLaunchNode {
        id: StepNodeId(4),
        name: "retire_device_lease".into(),
        device: DeviceId(0),
        predecessors: vec![StepNodeId(3)],
        pdl_eligible: false,
        kind: StepNodeKind::LeaseOp {
            transitions: vec![DeviceLeaseTransition::Retire { slot: lease_slot }],
        },
        workload: NodeWorkloadMetrics::default(),
    })
    .expect("add node 4");

    // Node 5: standalone non-kernel EventFence barrier.
    b.add_node(StepLaunchNode {
        id: StepNodeId(5),
        name: "step_end_barrier".into(),
        device: DeviceId(0),
        predecessors: vec![StepNodeId(4)],
        pdl_eligible: false,
        kind: StepNodeKind::EventFence {
            event_id: 42,
            kind: EventOpKind::Barrier,
        },
        workload: NodeWorkloadMetrics::default(),
    })
    .expect("add node 5");

    b.finalize().expect("valid ragged step graph")
}

fn reference_post_norm_residual(
    residual: &[f32],
    projected: &[f32],
    norm: &[f32],
    out_rows: &[u32],
    d: usize,
    eps: f32,
    scale: f32,
) -> Vec<f32> {
    let o = out_rows.len();
    let mut out = vec![0.0f32; o * d];
    for row in 0..o {
        let sq: f32 = (0..d)
            .map(|c| {
                let p = projected[row * d + c];
                p * p
            })
            .sum();
        let inv = 1.0f32 / (sq / (d as f32) + eps).sqrt();
        let src_row = out_rows[row] as usize;
        for c in 0..d {
            out[row * d + c] =
                (residual[src_row * d + c] + projected[row * d + c] * inv * norm[c]) * scale;
        }
    }
    out
}

fn reference_moe_tail(
    residual: &[f32],
    dense: &[f32],
    routed: &[f32],
    dense_norm: &[f32],
    routed_norm: &[f32],
    norm: &[f32],
    m: usize,
    d: usize,
    eps: f32,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * d];
    for row in 0..m {
        let d_sq: f32 = (0..d)
            .map(|c| {
                let v = dense[row * d + c];
                v * v
            })
            .sum();
        let r_sq: f32 = (0..d)
            .map(|c| {
                let v = routed[row * d + c];
                v * v
            })
            .sum();
        let d_inv = 1.0f32 / (d_sq / (d as f32) + eps).sqrt();
        let r_inv = 1.0f32 / (r_sq / (d as f32) + eps).sqrt();
        let combined: Vec<f32> = (0..d)
            .map(|c| {
                dense[row * d + c] * d_inv * dense_norm[c]
                    + routed[row * d + c] * r_inv * routed_norm[c]
            })
            .collect();
        let c_sq: f32 = combined.iter().map(|v| v * v).sum();
        let c_inv = 1.0f32 / (c_sq / (d as f32) + eps).sqrt();
        for c in 0..d {
            out[row * d + c] = (residual[row * d + c] + combined[c] * c_inv * norm[c]) * scale;
        }
    }
    out
}

#[test]
fn ragged_step_full_lifecycle_execute_replay_and_zero_leak_cancellation() {
    // 1. Open real CPU device and compile + form two real `computations` entries.
    let devices = Devices::discover(&[]).expect("discover devices");
    let store = Arc::new(ProgramStore::new(Arc::new(MemoryStore::default())));
    let device = devices
        .open_backend_with(
            BackendName::Cpu,
            DeviceOptions {
                artifacts: Some(store),
                graph_cost: None,
            },
        )
        .expect("open CPU backend");
    let charges = Charges::tally(&device);

    let f32_repr = representation("f32").expect("f32 repr");
    let u32_repr = representation("u32").expect("u32 repr");

    let mut spec_bindings = StagedBindings::default();
    spec_bindings.reprs.insert("NW".to_owned(), f32_repr);

    let post_norm_kernel = form_for_device(
        &device,
        RESIDUAL_SOURCE,
        "post_norm_residual",
        &spec_bindings,
        PrecisionContract::Exact,
    )
    .expect("form post_norm_residual on CPU");
    assert!(
        !post_norm_kernel.prepared().bind_obligations().is_empty(),
        "post_norm_residual must carry IndexBounds BindObligation for out_rows"
    );

    let moe_tail_kernel = form_for_device(
        &device,
        RESIDUAL_SOURCE,
        "moe_tail",
        &spec_bindings,
        PrecisionContract::Exact,
    )
    .expect("form moe_tail on CPU");

    // 2. Allocate tensors for M = 3 residual rows, O = 2 ragged output rows, D = 8 cols.
    let (m, o, d) = (3usize, 2usize, 8usize);
    let transfer_bytes = (o * d * 4) as u64;
    let eps = 1.0e-5f32;
    let scale = 1.25f32;

    let residual_v1: Vec<f32> = (0..m * d).map(|i| (i as f32) * 0.25 - 1.0).collect();
    let projected_v1: Vec<f32> = (0..o * d).map(|i| ((i % 5) as f32) * 0.5 + 0.5).collect();
    let norm_data: Vec<f32> = (0..d).map(|c| 0.75 + (c as f32) * 0.1).collect();
    let dense_norm_data: Vec<f32> = (0..d).map(|c| 0.5 + (c as f32) * 0.05).collect();
    let routed_norm_data: Vec<f32> = (0..d).map(|c| 1.0 - (c as f32) * 0.04).collect();
    let out_rows_data: Vec<u32> = vec![2, 0];
    let moe_res_data: Vec<f32> = (0..o * d).map(|i| (i as f32) * 0.1 + 0.2).collect();
    let moe_routed_data: Vec<f32> = (0..o * d).map(|i| ((i % 7) as f32) * 0.3 - 0.5).collect();

    let residual = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[m as u64, d as u64], &f32_bytes(&residual_v1))
            .expect("residual"),
    );
    let projected = Arc::new(
        TensorInner::from_host(
            &charges,
            f32_repr,
            &[o as u64, d as u64],
            &f32_bytes(&projected_v1),
        )
        .expect("projected"),
    );
    let norm = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[d as u64], &f32_bytes(&norm_data))
            .expect("norm"),
    );
    let dense_norm = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[d as u64], &f32_bytes(&dense_norm_data))
            .expect("dense_norm"),
    );
    let routed_norm = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[d as u64], &f32_bytes(&routed_norm_data))
            .expect("routed_norm"),
    );
    let out_rows = Arc::new(
        TensorInner::from_host(&charges, u32_repr, &[o as u64], &u32_bytes(&out_rows_data))
            .expect("out_rows"),
    );
    let post_norm_out = Arc::new(
        TensorInner::from_host(
            &charges,
            f32_repr,
            &[o as u64, d as u64],
            &f32_bytes(&vec![0.0f32; o * d]),
        )
        .expect("post_norm_out"),
    );
    let transferred_buf = Arc::new(
        TensorInner::from_host(
            &charges,
            f32_repr,
            &[o as u64, d as u64],
            &f32_bytes(&vec![0.0f32; o * d]),
        )
        .expect("transferred_buf"),
    );
    let collective_buf = Arc::new(
        TensorInner::from_host(
            &charges,
            f32_repr,
            &[o as u64, d as u64],
            &f32_bytes(&vec![0.0f32; o * d]),
        )
        .expect("collective_buf"),
    );
    let moe_residual = Arc::new(
        TensorInner::from_host(
            &charges,
            f32_repr,
            &[o as u64, d as u64],
            &f32_bytes(&moe_res_data),
        )
        .expect("moe_residual"),
    );
    let moe_routed = Arc::new(
        TensorInner::from_host(
            &charges,
            f32_repr,
            &[o as u64, d as u64],
            &f32_bytes(&moe_routed_data),
        )
        .expect("moe_routed"),
    );
    let moe_out = Arc::new(
        TensorInner::from_host(
            &charges,
            f32_repr,
            &[o as u64, d as u64],
            &f32_bytes(&vec![0.0f32; o * d]),
        )
        .expect("moe_out"),
    );
    // Indirect command buffer holding [used[0], 1, 1] = [2, 1, 1] active CTAs.
    let indirect_cmd = Arc::new(
        TensorInner::from_host(&charges, u32_repr, &[3], &u32_bytes(&[o as u32, 1, 1]))
            .expect("indirect_cmd"),
    );

    // 3. Build ComposedStepGraph (gen 1) and run pure analytical StepQuote (< 5 ms).
    let slot0_alloc = 7001u64;
    let slot1_alloc = 7002u64;
    let graph_gen1 = build_ragged_step_graph(
        slot0_alloc,
        slot1_alloc,
        1,
        vec![10, 11, 12],
        vec![20, 21],
        transfer_bytes,
        o as u32,
    );
    assert_eq!(graph_gen1.topo_order().len(), 6);

    let t0 = Instant::now();
    let quote = StepQuote::analyze(
        DeviceId(0),
        device.device_physics(),
        &graph_gen1,
        1024 * 1024, // 1 MiB resident weights
        512 * 1024,  // 512 KiB KV slab
        64 * 1024,   // 64 KiB activations
        o as u32,
        None,
    )
    .expect("analytical StepQuote must succeed");
    assert!(
        t0.elapsed() < Duration::from_millis(5),
        "StepQuote::analyze must be sub-5ms"
    );
    assert!(quote.peak_vram_bytes > 0);

    // 4. Compile reusable CompiledStepPlan onto opened CPU device with caller Charges.
    let mut plan = CompiledStepPlan::compile_with_charges(
        graph_gen1.clone(),
        Arc::clone(&device),
        dummy_entry_id(1),
        charges.clone(),
    );
    let cache = Arc::clone(plan.index_cache());

    // Helper closure to construct per-node runtime actions using the exact same formed kernels.
    let make_actions = || {
        let mut post_norm_args = DispatchArgs::with_capacity(7, 0);
        post_norm_args.params.push((
            "residual",
            BoundArg::Tensor {
                tensor: &residual,
                cert: None,
                mutable: false,
            },
        ));
        post_norm_args.params.push((
            "projected",
            BoundArg::Tensor {
                tensor: &projected,
                cert: None,
                mutable: false,
            },
        ));
        post_norm_args.params.push((
            "norm",
            BoundArg::Tensor {
                tensor: &norm,
                cert: None,
                mutable: false,
            },
        ));
        post_norm_args.params.push((
            "out_rows",
            BoundArg::Tensor {
                tensor: &out_rows,
                cert: None,
                mutable: false,
            },
        ));
        post_norm_args
            .params
            .push(("eps", BoundArg::Scalar(ScalarArg::F32(eps))));
        post_norm_args
            .params
            .push(("scale", BoundArg::Scalar(ScalarArg::F32(scale))));
        post_norm_args.params.push((
            "out",
            BoundArg::Tensor {
                tensor: &post_norm_out,
                cert: None,
                mutable: true,
            },
        ));

        let mut moe_args = DispatchArgs::with_capacity(9, 0);
        moe_args.params.push((
            "residual",
            BoundArg::Tensor {
                tensor: &moe_residual,
                cert: None,
                mutable: false,
            },
        ));
        moe_args.params.push((
            "dense",
            BoundArg::Tensor {
                tensor: &collective_buf,
                cert: None,
                mutable: false,
            },
        ));
        moe_args.params.push((
            "routed",
            BoundArg::Tensor {
                tensor: &moe_routed,
                cert: None,
                mutable: false,
            },
        ));
        moe_args.params.push((
            "dense_norm",
            BoundArg::Tensor {
                tensor: &dense_norm,
                cert: None,
                mutable: false,
            },
        ));
        moe_args.params.push((
            "routed_norm",
            BoundArg::Tensor {
                tensor: &routed_norm,
                cert: None,
                mutable: false,
            },
        ));
        moe_args.params.push((
            "norm",
            BoundArg::Tensor {
                tensor: &norm,
                cert: None,
                mutable: false,
            },
        ));
        moe_args
            .params
            .push(("eps", BoundArg::Scalar(ScalarArg::F32(eps))));
        moe_args
            .params
            .push(("scale", BoundArg::Scalar(ScalarArg::F32(scale))));
        moe_args.params.push((
            "out",
            BoundArg::Tensor {
                tensor: &moe_out,
                cert: None,
                mutable: true,
            },
        ));

        let mut actions: HashMap<StepNodeId, StepNodeAction<'_>> = HashMap::new();
        actions.insert(
            StepNodeId(0),
            StepNodeAction::FormedKernel {
                formed: &post_norm_kernel,
                args: post_norm_args,
                indirect_count_tensor: None,
            },
        );
        actions.insert(
            StepNodeId(1),
            StepNodeAction::TensorCopy {
                src: &post_norm_out,
                dst: &transferred_buf,
            },
        );
        actions.insert(
            StepNodeId(2),
            StepNodeAction::CollectiveCopy {
                src: Some(&transferred_buf),
                dst: Some(&collective_buf),
            },
        );
        actions.insert(
            StepNodeId(3),
            StepNodeAction::FormedKernel {
                formed: &moe_tail_kernel,
                args: moe_args,
                indirect_count_tensor: Some(&indirect_cmd),
            },
        );
        actions.insert(StepNodeId(4), StepNodeAction::ControlOp);
        actions.insert(StepNodeId(5), StepNodeAction::ControlOp);
        actions
    };

    // -------------------------------------------------------------------------
    // RUN 1: Initial execution with active indirect group (`used[0] = 2`).
    // -------------------------------------------------------------------------
    let bg_v1 = BindingGenerations::from_graph(&graph_gen1, &cache, 1)
        .with_extent("ragged_rows", o as u64);
    let no_failures = HashMap::new();

    let run1 = plan
        .rebind_and_revalidate(None, bg_v1.clone(), &no_failures, None)
        .expect("rebind_and_revalidate for run 1 must succeed");
    assert_eq!(cache.active_pins(slot0_alloc), 1);
    assert_eq!(run1.published_certs().len(), 1);
    assert_eq!(run1.mode(), StepExecutionMode::Direct);

    let receipt1 = plan
        .execute_revalidated(run1, make_actions(), None)
        .expect("run 1 execution must succeed");
    assert_eq!(receipt1.execution_index, 1);
    assert_eq!(receipt1.node_outcomes.len(), 6);
    assert!(receipt1
        .node_outcomes
        .iter()
        .all(|(_, o)| *o == NodeExecutionOutcome::Executed));

    // Verify zero leaked ExecutionHazardPins.
    assert_eq!(
        cache.active_pins(slot0_alloc),
        0,
        "ExecutionHazardPin must be released after execution"
    );

    // Verify numerical outputs of BOTH post_norm_residual (after Transfer + Collective) and moe_tail!
    let expected_pnr_v1 = reference_post_norm_residual(
        &residual_v1,
        &projected_v1,
        &norm_data,
        &out_rows_data,
        d,
        eps,
        scale,
    );
    let actual_collective_v1 = read_f32(&collective_buf);
    for (idx, (&got, &exp)) in actual_collective_v1
        .iter()
        .zip(expected_pnr_v1.iter())
        .enumerate()
    {
        assert!(
            (got - exp).abs() <= 1.0e-5,
            "run 1 post_norm_residual+transfer+collective mismatch at {idx}: got {got}, expected {exp}"
        );
    }

    let expected_moe_v1 = reference_moe_tail(
        &moe_res_data,
        &expected_pnr_v1,
        &moe_routed_data,
        &dense_norm_data,
        &routed_norm_data,
        &norm_data,
        o,
        d,
        eps,
        scale,
    );
    let actual_moe_v1 = read_f32(&moe_out);
    for (idx, (&got, &exp)) in actual_moe_v1.iter().zip(expected_moe_v1.iter()).enumerate() {
        assert!(
            (got - exp).abs() <= 1.0e-5,
            "run 1 indirect moe_tail mismatch at {idx}: got {got}, expected {exp}"
        );
    }

    // -------------------------------------------------------------------------
    // RUN 2: Replay SAME compiled plan with changed bindings (new KV/prefix page
    //        generation = 2, new input values, AND `used[0] = 0` indirect skip).
    // -------------------------------------------------------------------------
    let graph_gen2 = build_ragged_step_graph(
        9001, // different allocation_id
        9002,
        2,              // bumped prefix page generation
        vec![80, 81, 82],
        vec![90, 91],
        transfer_bytes,
        o as u32,
    );
    assert_eq!(
        graph_gen2.graph_compat_digest(),
        plan.graph_compat_digest(),
        "new page generation and allocation IDs must preserve reusable GraphCompatDigest"
    );

    let bg = BindingGenerations::from_graph(&graph_gen2, &cache, 2)
        .with_extent("ragged_rows", o as u64);
    assert_ne!(
        bg.digest(),
        bg_v1.digest(),
        "BindingGenerations digest must reflect changed page generation"
    );

    // Mutate input tensors for step 2 and set indirect `used[0] = 0` so Node 3 skips cleanly.
    let replay_residual: Vec<f32> = (0..m * d).map(|i| (i as f32) * 0.5 + 0.25).collect();
    residual
        .write_from_host(&f32_bytes(&replay_residual))
        .expect("update residual for replay");
    indirect_cmd
        .write_from_host(&u32_bytes(&[0, 1, 1]))
        .expect("set indirect used[0] = 0");
    let sentinel = vec![-999.0f32; o * d];
    moe_out
        .write_from_host(&f32_bytes(&sentinel))
        .expect("write sentinel to moe_out");

    let receipt2 = plan
        .rebind_and_execute(
            Some(&graph_gen2),
            bg,
            &no_failures,
            make_actions(),
            None,
        )
        .expect("replay with updated BindingGenerations must succeed");
    assert_eq!(receipt2.execution_index, 2);
    assert_eq!(
        receipt2.mode,
        StepExecutionMode::Direct,
        "CPU execution never captures a CUDA graph and must report StepExecutionMode::Direct"
    );
    assert!(
        !plan.has_cached_cuda_graph(),
        "CPU execution must never claim a cached CUDA graph"
    );
    assert_eq!(
        receipt2.node_outcomes[3],
        (StepNodeId(3), NodeExecutionOutcome::SkippedZeroGrid),
        "indirect group with used[0] == 0 must skip cleanly"
    );
    assert_eq!(cache.active_pins(slot0_alloc), 0);

    // Verify Node 0+1+2 computed step-2 values while skipped Node 3 left `moe_out` untouched.
    let expected_pnr = reference_post_norm_residual(
        &replay_residual,
        &projected_v1,
        &norm_data,
        &out_rows_data,
        d,
        eps,
        scale,
    );
    let actual_collective = read_f32(&collective_buf);
    for (idx, (&got, &exp)) in actual_collective
        .iter()
        .zip(expected_pnr.iter())
        .enumerate()
    {
        assert!(
            (got - exp).abs() <= 1.0e-5,
            "replay step-2 mismatch at {idx}: got {got}, expected {exp}"
        );
    }
    assert_eq!(
        read_f32(&moe_out),
        sentinel,
        "skipped indirect group must not modify moe_out"
    );

    // -------------------------------------------------------------------------
    // RUN 3: Cancellation paths — pre-rebind, post-rebind, and mid-execution
    //        MUST release 100% of ExecutionHazardPins.
    // -------------------------------------------------------------------------
    // 3a. Cancelled before rebind_and_revalidate.
    let cancel_pre = StepCancellationToken::new();
    cancel_pre.cancel();
    let err_pre = match plan.rebind_and_revalidate(
        Some(&graph_gen2),
        BindingGenerations::new(3),
        &no_failures,
        Some(&cancel_pre),
    ) {
        Err(e) => e,
        Ok(_) => panic!("cancelled pre-rebind must return Cancelled"),
    };
    assert_eq!(err_pre, StepGraphError::Cancelled);
    assert_eq!(cache.active_pins(slot0_alloc), 0);

    // 3b. Cancelled right after rebind_and_revalidate (while holding pins).
    let run_cancel_after_rebind = plan
        .rebind_and_revalidate(
            Some(&graph_gen2),
            BindingGenerations::new(4),
            &no_failures,
            None,
        )
        .expect("rebind succeeds before explicit cancel");
    assert_eq!(cache.active_pins(slot0_alloc), 1);
    run_cancel_after_rebind.cancel();
    assert_eq!(
        cache.active_pins(slot0_alloc),
        0,
        "cancel after rebind must release ExecutionHazardPin"
    );

    // 3c. Cancelled during execute_revalidated (before executing nodes).
    let cancel_mid = StepCancellationToken::new();
    let run_mid = plan
        .rebind_and_revalidate(
            Some(&graph_gen2),
            BindingGenerations::new(5),
            &no_failures,
            Some(&cancel_mid),
        )
        .expect("rebind succeeds before mid-step cancel");
    assert_eq!(cache.active_pins(slot0_alloc), 1);
    cancel_mid.cancel();
    let err_mid = plan
        .execute_revalidated(run_mid, make_actions(), Some(&cancel_mid))
        .expect_err("mid-step cancel must abort execution");
    assert_eq!(err_mid, StepGraphError::Cancelled);
    assert_eq!(
        cache.active_pins(slot0_alloc),
        0,
        "mid-step cancel must release ExecutionHazardPin with zero leak"
    );
}

#[test]
fn pure_kernel_step_batches_single_submission_reuses_scratch_arena_and_supports_async_completion() {
    let devices = Devices::discover(&[]).expect("discover devices");
    let store = Arc::new(ProgramStore::new(Arc::new(MemoryStore::default())));
    let device = devices
        .open_backend_with(
            BackendName::Cpu,
            DeviceOptions {
                artifacts: Some(store),
                graph_cost: None,
            },
        )
        .expect("open CPU backend");
    let charges = Charges::tally(&device);

    let f32_repr = representation("f32").expect("f32 repr");
    let u32_repr = representation("u32").expect("u32 repr");

    let mut spec_bindings = StagedBindings::default();
    spec_bindings.reprs.insert("NW".to_owned(), f32_repr);

    let post_norm_kernel = form_for_device(
        &device,
        RESIDUAL_SOURCE,
        "post_norm_residual",
        &spec_bindings,
        PrecisionContract::Exact,
    )
    .expect("form post_norm_residual on CPU");
    let moe_tail_kernel = form_for_device(
        &device,
        RESIDUAL_SOURCE,
        "moe_tail",
        &spec_bindings,
        PrecisionContract::Exact,
    )
    .expect("form moe_tail on CPU");

    // 1. Build a 2-node pure-kernel ComposedStepGraph (post_norm_residual -> moe_tail).
    let (m, o, d) = (3usize, 2usize, 8usize);
    let slot0_alloc = 8101u64;
    let slot0 = ScratchSlotId(0);
    let published_ob = ResolvedObligation::IndexBounds {
        bound: 64,
        absent_sentinel: None,
    };

    let mut b = ComposedStepGraphBuilder::new();
    b.set_graph_captured(true);
    b.add_scratch_slot(ScratchSlotSpec {
        id: slot0,
        byte_len: (o * d * 4).max(256) as u64,
        align_bytes: 256,
        geometry: scratch_geom(slot0_alloc, ((o * d * 4).max(256) / 4) as u64),
    })
    .unwrap();
    b.add_node(StepLaunchNode {
        id: StepNodeId(0),
        name: "post_norm_residual".into(),
        device: DeviceId(0),
        predecessors: vec![],
        pdl_eligible: false,
        kind: StepNodeKind::KernelLaunch {
            scratch_reads: vec![],
            scratch_writes: vec![ScratchWriteSpec {
                slot: slot0,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: Some(published_ob.clone()),
            }],
            external_writes: vec![],
            cascade_groups: vec![],
            cert_inputs: vec![],
            lease_transitions: vec![],
            indirect_grid: None,
        },
        workload: NodeWorkloadMetrics::default(),
    })
    .unwrap();
    b.add_node(StepLaunchNode {
        id: StepNodeId(1),
        name: "moe_tail".into(),
        device: DeviceId(0),
        predecessors: vec![StepNodeId(0)],
        pdl_eligible: true,
        kind: StepNodeKind::KernelLaunch {
            scratch_reads: vec![slot0],
            scratch_writes: vec![],
            external_writes: vec![],
            cascade_groups: vec![],
            cert_inputs: vec![CertInputEdge::CrossLaunchHandoff {
                producer: StepNodeId(0),
                published_slot: slot0,
                required_obligation: published_ob,
            }],
            lease_transitions: vec![],
            indirect_grid: None,
        },
        workload: NodeWorkloadMetrics::default(),
    })
    .unwrap();
    let graph = b.finalize().expect("pure-kernel step graph");

    let _quote = StepQuote::analyze(
        DeviceId(0),
        device.device_physics(),
        &graph,
        1024 * 1024,
        512 * 1024,
        64 * 1024,
        o as u32,
        None,
    )
    .expect("quote");

    let mut plan = CompiledStepPlan::compile_with_charges(
        graph.clone(),
        Arc::clone(&device),
        dummy_entry_id(9),
        charges.clone(),
    );
    let cache = Arc::clone(plan.index_cache());

    let eps = 1.0e-5f32;
    let scale = 1.25f32;
    let residual_data: Vec<f32> = (0..m * d).map(|i| (i as f32) * 0.25 - 1.0).collect();
    let projected_data: Vec<f32> = (0..o * d).map(|i| ((i % 5) as f32) * 0.5 + 0.5).collect();
    let norm_data: Vec<f32> = (0..d).map(|c| 0.75 + (c as f32) * 0.1).collect();
    let dense_norm_data: Vec<f32> = (0..d).map(|c| 0.5 + (c as f32) * 0.05).collect();
    let routed_norm_data: Vec<f32> = (0..d).map(|c| 1.0 - (c as f32) * 0.04).collect();
    let out_rows_data: Vec<u32> = vec![2, 0];
    let moe_res_data: Vec<f32> = (0..o * d).map(|i| (i as f32) * 0.1 + 0.2).collect();
    let moe_routed_data: Vec<f32> = (0..o * d).map(|i| ((i % 7) as f32) * 0.3 - 0.5).collect();

    let residual = Arc::new(TensorInner::from_host(&charges, f32_repr, &[m as u64, d as u64], &f32_bytes(&residual_data)).unwrap());
    let projected = Arc::new(TensorInner::from_host(&charges, f32_repr, &[o as u64, d as u64], &f32_bytes(&projected_data)).unwrap());
    let norm = Arc::new(TensorInner::from_host(&charges, f32_repr, &[d as u64], &f32_bytes(&norm_data)).unwrap());
    let dense_norm = Arc::new(TensorInner::from_host(&charges, f32_repr, &[d as u64], &f32_bytes(&dense_norm_data)).unwrap());
    let routed_norm = Arc::new(TensorInner::from_host(&charges, f32_repr, &[d as u64], &f32_bytes(&routed_norm_data)).unwrap());
    let out_rows = Arc::new(TensorInner::from_host(&charges, u32_repr, &[o as u64], &u32_bytes(&out_rows_data)).unwrap());
    let post_norm_out = Arc::new(TensorInner::from_host(&charges, f32_repr, &[o as u64, d as u64], &f32_bytes(&vec![0.0f32; o * d])).unwrap());
    let moe_residual = Arc::new(TensorInner::from_host(&charges, f32_repr, &[o as u64, d as u64], &f32_bytes(&moe_res_data)).unwrap());
    let moe_routed = Arc::new(TensorInner::from_host(&charges, f32_repr, &[o as u64, d as u64], &f32_bytes(&moe_routed_data)).unwrap());
    let moe_out_sync = Arc::new(TensorInner::from_host(&charges, f32_repr, &[o as u64, d as u64], &f32_bytes(&vec![0.0f32; o * d])).unwrap());
    let moe_out_async = Arc::new(TensorInner::from_host(&charges, f32_repr, &[o as u64, d as u64], &f32_bytes(&vec![0.0f32; o * d])).unwrap());

    let make_pure_actions = |use_async_out: bool| {
        let target_out = if use_async_out {
            &moe_out_async
        } else {
            &moe_out_sync
        };
        let mut pnr = DispatchArgs::with_capacity(7, 0);
        pnr.params.push(("residual", BoundArg::Tensor { tensor: &residual, cert: None, mutable: false }));
        pnr.params.push(("projected", BoundArg::Tensor { tensor: &projected, cert: None, mutable: false }));
        pnr.params.push(("norm", BoundArg::Tensor { tensor: &norm, cert: None, mutable: false }));
        pnr.params.push(("out_rows", BoundArg::Tensor { tensor: &out_rows, cert: None, mutable: false }));
        pnr.params.push(("eps", BoundArg::Scalar(ScalarArg::F32(eps))));
        pnr.params.push(("scale", BoundArg::Scalar(ScalarArg::F32(scale))));
        pnr.params.push(("out", BoundArg::Tensor { tensor: &post_norm_out, cert: None, mutable: true }));

        let mut moe = DispatchArgs::with_capacity(9, 0);
        moe.params.push(("residual", BoundArg::Tensor { tensor: &moe_residual, cert: None, mutable: false }));
        moe.params.push(("dense", BoundArg::Tensor { tensor: &post_norm_out, cert: None, mutable: false }));
        moe.params.push(("routed", BoundArg::Tensor { tensor: &moe_routed, cert: None, mutable: false }));
        moe.params.push(("dense_norm", BoundArg::Tensor { tensor: &dense_norm, cert: None, mutable: false }));
        moe.params.push(("routed_norm", BoundArg::Tensor { tensor: &routed_norm, cert: None, mutable: false }));
        moe.params.push(("norm", BoundArg::Tensor { tensor: &norm, cert: None, mutable: false }));
        moe.params.push(("eps", BoundArg::Scalar(ScalarArg::F32(eps))));
        moe.params.push(("scale", BoundArg::Scalar(ScalarArg::F32(scale))));
        moe.params.push(("out", BoundArg::Tensor { tensor: target_out, cert: None, mutable: true }));

        let mut actions = HashMap::new();
        actions.insert(StepNodeId(0), StepNodeAction::FormedKernel {
            formed: &post_norm_kernel,
            args: pnr,
            indirect_count_tensor: None,
        });
        actions.insert(StepNodeId(1), StepNodeAction::FormedKernel {
            formed: &moe_tail_kernel,
            args: moe,
            indirect_count_tensor: None,
        });
        actions
    };

    let no_failures = HashMap::new();

    // 3. Synchronous execution: verify single batch submission (batch_submissions == 1).
    let run_sync = plan
        .rebind_and_revalidate(None, BindingGenerations::from_graph(&graph, &cache, 1), &no_failures, None)
        .expect("rebind sync");
    let receipt_sync = plan
        .execute_revalidated(run_sync, make_pure_actions(false), None)
        .expect("sync execute");
    assert_eq!(
        receipt_sync.batch_submissions, 1,
        "multi-node pure-kernel step must execute in exactly 1 batch submission"
    );
    let arena_allocs_after_step1 = plan.scratch_arena().allocation_count();
    assert_eq!(cache.active_pins(slot0_alloc), 0);

    // 4. Async execution + wait: holds hazard pins until wait(), releases cleanly,
    //    reuses scratch arena with zero new allocations, and matches sync output bit-for-bit.
    let run_async = plan
        .rebind_and_revalidate(None, BindingGenerations::from_graph(&graph, &cache, 2), &no_failures, None)
        .expect("rebind async");
    let completion = plan
        .execute_revalidated_async(run_async, make_pure_actions(true), None)
        .expect("async execute");
    assert_eq!(completion.batch_submissions(), 1);
    assert!(completion.is_completed().expect("poll completed"));
    assert_eq!(
        cache.active_pins(slot0_alloc),
        1,
        "StepCompletion must retain ExecutionHazardPin until wait/drop"
    );
    assert_eq!(
        plan.scratch_arena().allocation_count(),
        arena_allocs_after_step1,
        "plan scratch arena must reuse pre-allocated backing with zero per-step allocations"
    );

    let receipt_async = completion.wait().expect("completion wait");
    assert_eq!(receipt_async.batch_submissions, 1);
    assert_eq!(cache.active_pins(slot0_alloc), 0, "wait() must release ExecutionHazardPin");
    assert_eq!(
        read_f32(&moe_out_async),
        read_f32(&moe_out_sync),
        "execute_revalidated_async must produce identical numerical output to execute_revalidated"
    );

    // 5. Dropping StepCompletion without calling wait() must still release 100% of pins.
    let run_drop = plan
        .rebind_and_revalidate(None, BindingGenerations::from_graph(&graph, &cache, 3), &no_failures, None)
        .expect("rebind drop");
    let completion_drop = plan
        .execute_revalidated_async(run_drop, make_pure_actions(true), None)
        .expect("async execute for drop");
    assert_eq!(cache.active_pins(slot0_alloc), 1);
    drop(completion_drop);
    assert_eq!(cache.active_pins(slot0_alloc), 0, "Drop on StepCompletion must release ExecutionHazardPin");
    assert_eq!(plan.scratch_arena().allocation_count(), arena_allocs_after_step1);
}

#[test]
fn honest_replay_mode_scratch_retention_and_no_post_issue_retry() {
    use seismic_runtime::execution::step_graph::{
        resolve_cuda_graph_submission, CudaGraphSubmitError,
    };

    // -------------------------------------------------------------------------
    // (a) Honest replay mode reporting on CPU / non-captured runs, AND
    // (b) In-flight backing Arc<Allocation> retention across delayed completion,
    //     overlapping step submission, and Drop.
    // -------------------------------------------------------------------------
    let devices = Devices::discover(&[]).expect("discover devices");
    let store = Arc::new(ProgramStore::new(Arc::new(MemoryStore::default())));
    let device = devices
        .open_backend_with(
            BackendName::Cpu,
            DeviceOptions {
                artifacts: Some(store),
                graph_cost: None,
            },
        )
        .expect("open CPU backend");
    let charges = Charges::tally(&device);
    let f32_repr = representation("f32").expect("f32 repr");
    let u32_repr = representation("u32").expect("u32 repr");

    let m = 2usize;
    let d = 8usize;
    let o = 2usize;
    let eps = 1e-5f32;
    let scale = 1.0f32;

    let mut spec_bindings = StagedBindings::default();
    spec_bindings.reprs.insert("NW".to_owned(), f32_repr);
    let post_norm_kernel = form_for_device(
        &device,
        RESIDUAL_SOURCE,
        "post_norm_residual",
        &spec_bindings,
        PrecisionContract::Exact,
    )
    .expect("form post_norm_residual");

    let slot0_alloc = 5501u64;
    let mut b = ComposedStepGraphBuilder::new();
    b.set_graph_captured(true);
    b.add_scratch_slot(ScratchSlotSpec {
        id: ScratchSlotId(0),
        byte_len: 4096,
        align_bytes: 256,
        geometry: scratch_geom(slot0_alloc, 1024),
    })
    .unwrap();
    b.add_node(StepLaunchNode {
        id: StepNodeId(0),
        name: "pnr".into(),
        device: DeviceId(0),
        predecessors: Vec::new(),
        pdl_eligible: false,
        kind: StepNodeKind::KernelLaunch {
            scratch_reads: Vec::new(),
            scratch_writes: vec![ScratchWriteSpec {
                slot: ScratchSlotId(0),
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            }],
            external_writes: Vec::new(),
            cascade_groups: Vec::new(),
            cert_inputs: Vec::new(),
            lease_transitions: Vec::new(),
            indirect_grid: None,
        },
        workload: NodeWorkloadMetrics {
            compute: seismic_schedule::planner::ComputeDemand::vector_fp32((m * d * 4) as f64),
            dram_bytes: (m * d * 12) as u64,
            l2_bytes: (m * d * 8) as u64,
            ..NodeWorkloadMetrics::default()
        },
    })
    .unwrap();
    let graph = b.finalize().expect("finalize single-node graph");

    let _quote = StepQuote::analyze(
        DeviceId(0),
        device.device_physics(),
        &graph,
        0,
        0,
        4096,
        m as u32,
        None,
    )
    .expect("quote");

    // Wire StepScratchArena through an explicit caller Tally Charges entry so we
    // prove primary + standby scratch backings are charged directly to caller
    // `Charges` (never `own_entry`) and released to 0 on drop.
    let arena_tally = Tally::unbounded(seismic_topology::StoreIdentity::HostRam);
    let arena_charges = device.charges(|_| Arc::new(arena_tally.clone()));
    {
        let mut charged_arena = seismic_runtime::execution::StepScratchArena::with_charges(
            &graph.scratch_plan().slot_offsets,
            graph.scratch_arena_bytes(),
            arena_charges.clone(),
        );
        charged_arena
            .reset_for_step(&device)
            .expect("reset_for_step allocates primary backing through caller Charges");
        assert!(
            arena_tally.held() >= graph.scratch_arena_bytes(),
            "StepScratchArena backing must be charged directly to caller Charges (held={}, expected>={})",
            arena_tally.held(),
            graph.scratch_arena_bytes()
        );
        drop(charged_arena);
        assert_eq!(
            arena_tally.held(),
            0,
            "dropping StepScratchArena must release 100% of caller Charges"
        );
    }

    let mut plan = CompiledStepPlan::compile_with_charges(
        graph.clone(),
        Arc::clone(&device),
        dummy_entry_id(11),
        arena_charges,
    );
    let cache = Arc::clone(plan.index_cache());

    let residual = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[m as u64, d as u64], &f32_bytes(&vec![1.0f32; m * d]))
            .unwrap(),
    );
    let projected = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[o as u64, d as u64], &f32_bytes(&vec![0.5f32; o * d]))
            .unwrap(),
    );
    let norm = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[d as u64], &f32_bytes(&vec![1.0f32; d]))
            .unwrap(),
    );
    let out_rows = Arc::new(
        TensorInner::from_host(&charges, u32_repr, &[o as u64], &u32_bytes(&[0, 1]))
            .unwrap(),
    );
    let out1 = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[o as u64, d as u64], &f32_bytes(&vec![0.0f32; o * d]))
            .unwrap(),
    );
    let out2 = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[o as u64, d as u64], &f32_bytes(&vec![0.0f32; o * d]))
            .unwrap(),
    );

    let make_actions = |use_out2: bool| {
        let target = if use_out2 { &out2 } else { &out1 };
        let mut pnr = DispatchArgs::with_capacity(7, 0);
        pnr.params.push(("residual", BoundArg::Tensor { tensor: &residual, cert: None, mutable: false }));
        pnr.params.push(("projected", BoundArg::Tensor { tensor: &projected, cert: None, mutable: false }));
        pnr.params.push(("norm", BoundArg::Tensor { tensor: &norm, cert: None, mutable: false }));
        pnr.params.push(("out_rows", BoundArg::Tensor { tensor: &out_rows, cert: None, mutable: false }));
        pnr.params.push(("eps", BoundArg::Scalar(ScalarArg::F32(eps))));
        pnr.params.push(("scale", BoundArg::Scalar(ScalarArg::F32(scale))));
        pnr.params.push(("out", BoundArg::Tensor { tensor: target, cert: None, mutable: true }));
        let mut actions = HashMap::new();
        actions.insert(
            StepNodeId(0),
            StepNodeAction::FormedKernel {
                formed: &post_norm_kernel,
                args: pnr,
                indirect_count_tensor: None,
            },
        );
        actions
    };

    let no_failures = HashMap::new();

    // Issue Step 1 asynchronously and HOLD completion1 (simulating in-flight GPU work).
    let run1 = plan
        .rebind_and_revalidate(
            None,
            BindingGenerations::from_graph(&graph, &cache, 1),
            &no_failures,
            None,
        )
        .expect("rebind 1");
    assert_eq!(run1.mode(), StepExecutionMode::Direct);
    let completion1 = plan
        .execute_revalidated_async(run1, make_actions(false), None)
        .expect("async step 1");

    // (a) Honest mode: even though graph is capture-eligible, CPU must report Direct.
    assert_eq!(completion1.mode(), StepExecutionMode::Direct);
    assert!(!plan.has_cached_cuda_graph());

    // (b) `post_norm_residual` requires zero internal kernel workspace, so
    //     CompiledStepPlan avoids dead pre-allocation (0 arena bytes charged).
    assert_eq!(
        arena_tally.held(),
        0,
        "CompiledStepPlan must not pre-allocate dead scratch arena bytes for workspace-free kernels"
    );
    assert!(plan.scratch_arena().backing_identity().is_none());

    // Issue overlapping Step 2 while completion1 is STILL in flight.
    let run2 = plan
        .rebind_and_revalidate(
            None,
            BindingGenerations::from_graph(&graph, &cache, 2),
            &no_failures,
            None,
        )
        .expect("rebind 2");
    let completion2 = plan
        .execute_revalidated_async(run2, make_actions(true), None)
        .expect("async step 2");
    assert_eq!(
        completion2.mode(),
        StepExecutionMode::Direct,
        "second CPU run must still honestly report Direct (never false CapturedReplay)"
    );

    // Drop completion1 and wait completion2: both release cleanly and arena is no longer in flight.
    drop(completion1);
    let receipt2 = completion2.wait().expect("wait step 2");
    assert_eq!(receipt2.mode, StepExecutionMode::Direct);
    assert!(
        !plan.scratch_arena().is_backing_in_flight(),
        "backing must no longer be in-flight after all completions finish/drop"
    );
    // Dropping the plan leaves caller Charges cleanly at 0 bytes.
    drop(plan);
    assert_eq!(
        arena_tally.held(),
        0,
        "dropping CompiledStepPlan must release 100% of StepScratchArena caller Charges"
    );

    // -------------------------------------------------------------------------
    // (c) Pre-issue vs post-issue CUDA Graph submission policy:
    //     NEVER recapture or fall back after PostIssueUncertain!
    // -------------------------------------------------------------------------
    // 1. Cached replay succeeds -> UpdatedAndReplayed, zero capture/fallback calls.
    let mut cached = Some("graph_v1");
    let mut capture_calls = 0usize;
    let mut fallback_calls = 0usize;
    let (val, mode) = resolve_cuda_graph_submission(
        &mut cached,
        |_entry| Ok(Some("replayed")),
        || {
            capture_calls += 1;
            Ok(("graph", "captured"))
        },
        || {
            fallback_calls += 1;
            Ok("fallback")
        },
    )
    .expect("cached replay succeeds");
    assert_eq!(val, "replayed");
    assert_eq!(mode, StepExecutionMode::UpdatedAndReplayed);
    assert_eq!(cached, Some("graph_v1"));
    assert_eq!(capture_calls, 0);
    assert_eq!(fallback_calls, 0);

    // 2. Cache miss + capture/launch succeeds -> RecordedAndLaunched, zero fallback calls.
    let mut cached: Option<&str> = None;
    let mut fallback_calls = 0usize;
    let (val, mode) = resolve_cuda_graph_submission(
        &mut cached,
        |_entry| unreachable!("no cached graph"),
        || Ok(("graph_v1", "recorded")),
        || {
            fallback_calls += 1;
            Ok("fallback")
        },
    )
    .expect("fresh capture succeeds");
    assert_eq!(val, "recorded");
    assert_eq!(mode, StepExecutionMode::RecordedAndLaunched);
    assert_eq!(cached, Some("graph_v1"));
    assert_eq!(fallback_calls, 0);

    // 3. Pre-issue rejection on both rebind and capture -> evict + clean Fallback.
    let mut cached = Some("graph_v1");
    let mut capture_calls = 0usize;
    let mut fallback_calls = 0usize;
    let (val, mode) = resolve_cuda_graph_submission(
        &mut cached,
        |_entry| Err(CudaGraphSubmitError::PreIssue("rebind rejected".into())),
        || {
            capture_calls += 1;
            Err(CudaGraphSubmitError::PreIssue("capture rejected".into()))
        },
        || {
            fallback_calls += 1;
            Ok("fallback")
        },
    )
    .expect("pre-issue rejection must cleanly fall back");
    assert_eq!(val, "fallback");
    assert_eq!(mode, StepExecutionMode::Fallback);
    assert_eq!(cached, None);
    assert_eq!(capture_calls, 1);
    assert_eq!(fallback_calls, 1);

    // 4. Post-issue error during cached replay -> evict, return Err, ZERO recapture, ZERO fallback!
    let mut cached = Some("graph_v1");
    let mut capture_calls = 0usize;
    let mut fallback_calls = 0usize;
    let err = resolve_cuda_graph_submission::<&str, &str>(
        &mut cached,
        |_entry| Err(CudaGraphSubmitError::PostIssueUncertain("cuGraphLaunch uncertain".into())),
        || {
            capture_calls += 1;
            Ok(("graph", "must not recapture"))
        },
        || {
            fallback_calls += 1;
            Ok("must not fallback")
        },
    )
    .expect_err("post-issue replay error must NEVER retry or fall back");
    assert!(matches!(err, StepGraphError::DispatchFailed(_)));
    assert_eq!(cached, None);
    assert_eq!(capture_calls, 0, "must NOT recapture after post-issue replay error");
    assert_eq!(fallback_calls, 0, "must NOT fall back after post-issue replay error");

    // 5. Post-issue error during fresh capture launch -> return Err, ZERO fallback!
    let mut cached: Option<&str> = None;
    let mut fallback_calls = 0usize;
    let err = resolve_cuda_graph_submission::<&str, &str>(
        &mut cached,
        |_entry| unreachable!("no cached graph"),
        || Err(CudaGraphSubmitError::PostIssueUncertain("commit uncertain".into())),
        || {
            fallback_calls += 1;
            Ok("must not fallback")
        },
    )
    .expect_err("post-issue launch error must NEVER fall back");
    assert!(matches!(err, StepGraphError::DispatchFailed(_)));
    assert_eq!(cached, None);
    assert_eq!(fallback_calls, 0, "must NOT fall back after post-issue launch error");
}
