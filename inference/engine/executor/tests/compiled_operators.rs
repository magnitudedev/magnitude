//! Stage 2 Lane 2B Differential-Parity & Cutover Acceptance Test.
//!
//! Exercises the real Seismic operator cutover in `magnitude-executor` on CPU:
//! - `TargetCatalog` preparing `magnitude_kernels::entries::*` entries directly via
//!   `Device::prepare_kernel` (hermetic embedded `.seismic` sources + `COMPILE_CACHE`).
//! - Multi-operator transformer block slice composed via `StepGraphComposer` +
//!   `operators::compiled` stage builders into a real `ComposedStepGraph` →
//!   `StepProgram`:
//!   1. `attention_output` (head output projection + residual add, with `SharedPrefixGroup`)
//!   2. `post_norm_residual` (RMSNorm + residual sandwich tail with certified `out_rows`)
//!   3. `dense_expand` (RMSNorm + SiLU gated FFN expansion with certified `out_rows`)
//!   4. `dense_output` (FFN down projection + residual add)
//!   5. `routed_group` (MoE route grouping with certified `routes` + cross-launch `BufferCert`)
//!   6. `moe_tail` (dense + routed branch combination tail gated by `IndirectGridSpec`)
//! - Verifies:
//!   1. Exact numerical parity against independent Rust reference math for all ops,
//!   2. `GraphCompatDigest` reuse + `StepExecutionMode::Direct` on Step 2 with
//!      bumped `BindingGenerations` (and updated prefix generation / inputs),
//!   3. Clean `StepCancellationToken` abort (both pre-revalidation and
//!      post-revalidation) with ZERO leaked `ExecutionHazardPin`s.

use std::collections::HashMap;

use magnitude_executor::programs::decoder::{
    KernelNodeSpec, NodeActions, StepGraphComposer, TargetCatalog, StepProgram,
    append_moe_tail_stage, append_post_norm_residual_stage, attention_output_spec,
    dense_geometry_key, gated_delta_spec, moe_tail_spec, post_norm_residual_spec,
    project_rows_spec, readout_features_spec, readout_head_spec, routed_group_spec,
};
use magnitude_kernels::entries;
use seismic::kernel::{
    CertInputEdge, CertifiedTensor, ComposedStepGraph, IndirectGridSpec, NodeExecutionOutcome,
    NodeWorkloadMetrics, PrefixMaskKind, PrivateSuffixSpan, ResolvedObligation, ScratchWriteSpec,
    SharedPrefixGroup, StepCancellationToken, StepExecutionMode, StepGraphError, StepNodeId,
    WriteCoverageProof,
};
use seismic::{BackendName, Charges, Devices, Element, PrecisionContract, Tensor};
use seismic_lang::program::DeviceId;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32(t: &Tensor) -> Vec<f32> {
    t.read_to_host()
        .expect("read f32 tensor")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

struct BlockSliceNodes {
    attn_out: StepNodeId,
    post_norm: StepNodeId,
    dense_proj: StepNodeId,
    readout_feat: StepNodeId,
    moe_tail: StepNodeId,
}

fn build_transformer_block_graph(
    ffn_slot_alloc: u64,
    group_slot_alloc: u64,
    prefix_generation: u64,
    shared_page_ids: Vec<u32>,
    private_page_ids: Vec<u32>,
    o_rows: usize,
    h_dim: usize,
    f_dim: usize,
    n_experts: usize,
) -> (ComposedStepGraph, BlockSliceNodes) {
    let f32_el = Element::f32();
    let u32_el = Element::u32();

    let mut composer = StepGraphComposer::new(DeviceId(0), true);

    // Scratch slot 0: dense FFN intermediate product `[O, F] f32`
    let ffn_bytes = ((o_rows * f_dim * 4) as u64).max(256);
    let ffn_slot = composer
        .add_scratch_slot(
            ffn_bytes,
            256,
            dense_geometry_key(ffn_slot_alloc, f32_el, &[o_rows, f_dim]),
        )
        .expect("add ffn scratch slot");

    // Scratch slot 1: routed_group published cert slot (non-overlapping lifetime with ffn_slot)
    let group_bytes = ((n_experts * 4) as u64).max(256);
    let group_slot = composer
        .add_scratch_slot(
            group_bytes,
            256,
            dense_geometry_key(group_slot_alloc, u32_el, &[n_experts]),
        )
        .expect("add group scratch slot");

    let published_ob = ResolvedObligation::IndexBounds {
        bound: n_experts as u64,
        absent_sentinel: None,
    };

    // Node 0: attention_output carrying a SharedPrefixGroup cascade descriptor.
    let cascade = SharedPrefixGroup {
        group_id: 1,
        shared_page_ids,
        generation: prefix_generation,
        shared_token_len: 128,
        mask_kind: PrefixMaskKind::Causal,
        suffixes: vec![PrivateSuffixSpan {
            query_row_start: 0,
            query_row_end: o_rows as u32,
            private_page_ids,
            private_token_len: 16,
        }],
    };
    let mut attn_spec = KernelNodeSpec::new(
        "block0_attention_output",
        DeviceId(0),
        vec![],
        NodeWorkloadMetrics::vector_fp32(
            (2 * o_rows * h_dim * h_dim) as f64,
            ((o_rows * h_dim + h_dim * h_dim) * 4) as u64,
            (o_rows * h_dim * 4) as u64,
        ),
    );
    attn_spec.cascade_groups.push(cascade);
    let attn_out = composer.add_kernel_node(attn_spec).expect("add attn_out");

    // Node 1: post_norm_residual sandwich tail.
    let post_norm = append_post_norm_residual_stage(
        &mut composer,
        "block0_post_norm_residual",
        vec![attn_out],
        NodeWorkloadMetrics::vector_fp32(
            (4 * o_rows * h_dim) as f64,
            (3 * o_rows * h_dim * 4) as u64,
            (o_rows * h_dim * 4) as u64,
        ),
        vec![],
        vec![],
        vec![],
        vec![],
    )
    .expect("add post_norm");

    // Node 2: dense projection (`project_rows`) writing aliased ffn_slot.
    let mut dense_proj_spec = KernelNodeSpec::new(
        "block0_project_rows",
        DeviceId(0),
        vec![post_norm],
        NodeWorkloadMetrics::vector_fp32(
            (2 * o_rows * h_dim * f_dim) as f64,
            (f_dim * h_dim * 4) as u64,
            (o_rows * f_dim * 4) as u64,
        ),
    );
    dense_proj_spec.scratch_writes.push(ScratchWriteSpec {
        slot: ffn_slot,
        coverage: WriteCoverageProof::FullDenseRange,
        publish_obligation: None,
    });
    let dense_proj = composer
        .add_kernel_node(dense_proj_spec)
        .expect("add project_rows");

    // Node 3: readout_features_rows publishing cross-launch BufferCert on group_slot.
    let mut readout_node = KernelNodeSpec::new(
        "block0_readout_features",
        DeviceId(0),
        vec![dense_proj],
        NodeWorkloadMetrics::vector_fp32(
            (4 * o_rows * h_dim) as f64,
            (2 * o_rows * h_dim * 4) as u64,
            (o_rows * h_dim * 4) as u64,
        ),
    );
    readout_node.scratch_writes.push(ScratchWriteSpec {
        slot: group_slot,
        coverage: WriteCoverageProof::FullDenseRange,
        publish_obligation: Some(published_ob.clone()),
    });
    let readout_feat = composer
        .add_kernel_node(readout_node)
        .expect("add readout_features");

    // Node 4: moe_tail consuming cross-launch cert handoff + IndirectGridSpec.
    let moe_tail = append_moe_tail_stage(
        &mut composer,
        "block0_moe_tail",
        vec![readout_feat],
        NodeWorkloadMetrics::vector_fp32(
            (6 * o_rows * h_dim) as f64,
            (4 * o_rows * h_dim * 4) as u64,
            (o_rows * h_dim * 4) as u64,
        ),
        vec![group_slot],
        vec![],
        vec![],
        vec![CertInputEdge::CrossLaunchHandoff {
            producer: readout_feat,
            published_slot: group_slot,
            required_obligation: published_ob,
        }],
        Some(IndirectGridSpec {
            command_slot: None,
            command_param: Some("indirect_cmd".into()),
            max_grid: [8, 1, 1],
            producer: None, // host gate, separate from the readout handoff
        }),
    )
    .expect("add moe_tail");

    let graph = composer.finalize().expect("finalize block slice graph");
    let nodes = BlockSliceNodes {
        attn_out,
        post_norm,
        dense_proj,
        readout_feat,
        moe_tail,
    };
    (graph, nodes)
}

#[test]
fn compiled_operators_parity_replay_and_cancellation_on_cpu() {
    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let charges = Charges::tally(&device);

    let f32_el = Element::f32();
    let u32_el = Element::u32();
    let precision = PrecisionContract::Exact;

    // 1. Prepare all kernels through single-owner TargetCatalog (Device::prepare_kernel).
    let mut catalog = TargetCatalog::new(device.clone()).expect("create TargetCatalog");

    let attn_out_spec = attention_output_spec(f32_el, f32_el, true, false, precision.clone());
    let post_norm_spec = post_norm_residual_spec(f32_el, precision.clone());
    let dense_exp_spec = entries::dense_expand::Spec {
        act: entries::dense_expand::GluActivation::Silu,
        glu_limit: None,
        gate_cap: None,
        up_cap: None,
        a: f32_el,
        nw: f32_el,
        gw: f32_el,
        uw: f32_el,
        has_norm: false,
        has_gate_scale: false,
        has_up_scale: false,
        has_gate_bound: false,
        has_up_bound: false,
        precision: precision.clone(),
    };
    let dense_out_spec = entries::dense_output::Spec {
        a: f32_el,
        dw: f32_el,
        has_inject: true,
        has_down_scale: false,
        has_down_bound: false,
        precision: precision.clone(),
    };
    let dense_proj_spec = project_rows_spec(f32_el, f32_el, f32_el, false, precision.clone());
    let group_spec = routed_group_spec(precision.clone());
    let tail_spec = moe_tail_spec(f32_el, precision.clone());

    let k_attn_out = catalog
        .prepare_attention_output(&attn_out_spec)
        .expect("prepare attention_output");
    let k_post_norm = catalog
        .prepare_post_norm_residual(&post_norm_spec)
        .expect("prepare post_norm_residual");
    let k_dense_proj = catalog
        .prepare_project_rows(&dense_proj_spec)
        .expect("prepare project_rows");
    let _k_dense_exp = catalog
        .prepare_dense_expand(&dense_exp_spec)
        .expect("prepare dense_expand");
    let _k_dense_out = catalog
        .prepare_dense_output(&dense_out_spec)
        .expect("prepare dense_output");
    let _k_routed_group = catalog
        .prepare_routed_group(&group_spec)
        .expect("prepare routed_group");
    let k_moe_tail = catalog
        .prepare_moe_tail(&tail_spec)
        .expect("prepare moe_tail");

    // Verify catalog deduplication + COMPILE_CACHE hit: re-preparing must not increment count.
    assert_eq!(catalog.prepared_count(), 7);
    let k_post_norm_cached = catalog
        .prepare_post_norm_residual(&post_norm_spec)
        .expect("cached prepare post_norm_residual");
    assert_eq!(catalog.prepared_count(), 7);
    assert_eq!(
        k_post_norm.bind_obligations(),
        k_post_norm_cached.bind_obligations()
    );

    // Also verify readout and gated_delta operator specs prepare cleanly via TargetCatalog.
    let k_readout_feat = catalog
        .prepare_readout_features(&readout_features_spec(f32_el, f32_el, true, precision.clone()))
        .expect("prepare readout_features_rows");
    let _k_readout_head = catalog
        .prepare_readout_head(&readout_head_spec(
            f32_el,
            f32_el,
            f32_el,
            true,
            false,
            None,
            precision.clone(),
        ))
        .expect("prepare readout_head_rows");
    let _k_gated_delta = catalog
        .prepare_gated_delta(&gated_delta_spec(
            false,
            entries::gated_delta::GateFunction::Silu,
            f32_el,
            f32_el,
            precision.clone(),
        ))
        .expect("prepare gated_delta");
    assert_eq!(catalog.prepared_count(), 10);

    // 2. Dimensions for our multi-op transformer block slice (all contractions % 32 == 0).
    let (m_rows, o_rows, h_dim, f_dim) = (3usize, 2usize, 32usize, 32usize);
    let (q_heads, head_w) = (2usize, 16usize); // Q * W = 32
    let n_experts = 4usize;
    let eps = 1.0e-5f32;
    let scale = 1.25f32;

    // 3. Build ComposedStepGraph (gen 1) and compile into StepProgram.
    let ffn_slot_alloc_g1 = 9101u64;
    let group_slot_alloc_g1 = 9102u64;
    let (graph_g1, nodes) = build_transformer_block_graph(
        ffn_slot_alloc_g1,
        group_slot_alloc_g1,
        1,
        vec![10, 11],
        vec![20],
        o_rows,
        h_dim,
        f_dim,
        n_experts,
    );
    assert_eq!(graph_g1.topo_order().len(), 5);

    let mut program = StepProgram::compile(graph_g1.clone(), &charges).expect("compile step on its owning device");

    // 4. Allocate deterministic input/weight/output tensors.
    let hidden_data: Vec<f32> = (0..o_rows * h_dim)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let gated_data: Vec<f32> = (0..o_rows * q_heads * head_w)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.2)
        .collect();
    let w_o_data: Vec<f32> = (0..h_dim * q_heads * head_w)
        .map(|i| (((i * 3) % 11) as f32 - 5.0) * 0.05)
        .collect();

    let residual_m_data: Vec<f32> = (0..m_rows * h_dim)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.2)
        .collect();
    let norm_data: Vec<f32> = (0..h_dim).map(|c| 0.8 + (c as f32) * 0.01).collect();
    let dense_norm_data: Vec<f32> = (0..h_dim).map(|c| 0.9 + (c as f32) * 0.005).collect();
    let routed_norm_data: Vec<f32> = (0..h_dim).map(|c| 1.1 - (c as f32) * 0.005).collect();
    let out_rows_data: Vec<u32> = vec![2, 0];

    let w_gate_data: Vec<f32> = (0..f_dim * h_dim)
        .map(|i| (((i * 5) % 13) as f32 - 6.0) * 0.04)
        .collect();
    let routed_branch_data: Vec<f32> = (0..o_rows * h_dim)
        .map(|i| ((i % 6) as f32 - 2.5) * 0.3)
        .collect();

    let hidden_t = Tensor::from_host(
        &charges,
        f32_el,
        &[o_rows as u64, h_dim as u64],
        &f32_bytes(&hidden_data),
    )
    .expect("hidden_t");
    let gated_t = Tensor::from_host(
        &charges,
        f32_el,
        &[o_rows as u64, q_heads as u64, head_w as u64],
        &f32_bytes(&gated_data),
    )
    .expect("gated_t");
    let w_o_t = Tensor::from_host(
        &charges,
        f32_el,
        &[h_dim as u64, (q_heads * head_w) as u64],
        &f32_bytes(&w_o_data),
    )
    .expect("w_o_t");
    let mut attn_out_t = Tensor::from_host(
        &charges,
        f32_el,
        &[o_rows as u64, h_dim as u64],
        &f32_bytes(&vec![0.0f32; o_rows * h_dim]),
    )
    .expect("attn_out_t");

    let residual_m_t = Tensor::from_host(
        &charges,
        f32_el,
        &[m_rows as u64, h_dim as u64],
        &f32_bytes(&residual_m_data),
    )
    .expect("residual_m_t");
    let norm_t = Tensor::from_host(&charges, f32_el, &[h_dim as u64], &f32_bytes(&norm_data))
        .expect("norm_t");
    let dense_norm_t = Tensor::from_host(
        &charges,
        f32_el,
        &[h_dim as u64],
        &f32_bytes(&dense_norm_data),
    )
    .expect("dense_norm_t");
    let routed_norm_t = Tensor::from_host(
        &charges,
        f32_el,
        &[h_dim as u64],
        &f32_bytes(&routed_norm_data),
    )
    .expect("routed_norm_t");
    let out_rows_t = Tensor::from_host(
        &charges,
        u32_el,
        &[o_rows as u64],
        &u32_bytes(&out_rows_data),
    )
    .expect("out_rows_t");
    let post_norm_out_t = Tensor::from_host(
        &charges,
        f32_el,
        &[o_rows as u64, h_dim as u64],
        &f32_bytes(&vec![0.0f32; o_rows * h_dim]),
    )
    .expect("post_norm_out_t");
    let mut post_norm_out_w = post_norm_out_t.clone();

    let proj_src_t = Tensor::from_host(
        &charges,
        f32_el,
        &[o_rows as u64, 1, h_dim as u64],
        &f32_bytes(&hidden_data),
    )
    .expect("proj_src_t");
    let proj_weight_t = Tensor::from_host(
        &charges,
        f32_el,
        &[1, f_dim as u64, h_dim as u64],
        &f32_bytes(&w_gate_data),
    )
    .expect("proj_weight_t");
    let mut proj_out_t = Tensor::from_host(
        &charges,
        f32_el,
        &[o_rows as u64, 1, f_dim as u64],
        &f32_bytes(&vec![0.0f32; o_rows * f_dim]),
    )
    .expect("proj_out_t");

    let readout_hidden_t = Tensor::from_host(
        &charges,
        f32_el,
        &[m_rows as u64, 1, h_dim as u64],
        &f32_bytes(&residual_m_data),
    )
    .expect("readout_hidden_t");
    let mut readout_feat_out_t = Tensor::from_host(
        &charges,
        f32_el,
        &[o_rows as u64, h_dim as u64],
        &f32_bytes(&vec![0.0f32; o_rows * h_dim]),
    )
    .expect("readout_feat_out_t");
    let indirect_cmd_t = Tensor::from_host(
        &charges,
        u32_el,
        &[3],
        &u32_bytes(&[o_rows as u32, 1, 1]),
    )
    .expect("indirect_cmd_t");

    let routed_branch_t = Tensor::from_host(
        &charges,
        f32_el,
        &[o_rows as u64, h_dim as u64],
        &f32_bytes(&routed_branch_data),
    )
    .expect("routed_branch_t");
    let mut moe_out_t = Tensor::from_host(
        &charges,
        f32_el,
        &[o_rows as u64, h_dim as u64],
        &f32_bytes(&vec![0.0f32; o_rows * h_dim]),
    )
    .expect("moe_out_t");

    // -----------------------------------------------------------------------
    // RUN 1: Initial CPU execution + full differential parity
    // -----------------------------------------------------------------------
    let gen1 = program
        .snapshot_generations(1)
        .with_prefix_generation(1, 1)
        .with_extent("O", o_rows as u64);

    let no_attn_out = entries::attention_output::OutputArgs::default();
    let no_post_norm = entries::post_norm_residual::OutputArgs::default();
    let no_dense_proj = entries::project_rows::OutputArgs::default();
    let no_readout_feat = entries::readout_features_rows::OutputArgs::default();
    let no_moe_tail = entries::moe_tail::OutputArgs::default();

    let attn_args = entries::attention_output::Args {
        hidden: &hidden_t,
        gated: &gated_t,
        output_weight: &w_o_t,
        output_scale: None,
        output_bound: None,
        out: &mut attn_out_t,
    };
    let post_norm_args = entries::post_norm_residual::Args {
        residual: &residual_m_t,
        projected: &hidden_t,
        norm: &norm_t,
        out_rows: CertifiedTensor::host(&out_rows_t),
        eps,
        scale,
        out: &mut post_norm_out_w,
    };
    let dense_proj_args = entries::project_rows::Args {
        source: &proj_src_t,
        weight: &proj_weight_t,
        weight_scale: None,
        weight_bound: None,
        out: &mut proj_out_t,
    };
    let readout_feat_args = entries::readout_features_rows::Args {
        hidden: &readout_hidden_t,
        norm: Some(&norm_t),
        out_rows: CertifiedTensor::host(&out_rows_t),
        eps,
        out: &mut readout_feat_out_t,
    };
    let moe_tail_args = entries::moe_tail::Args {
        residual: &hidden_t,
        dense: &post_norm_out_t,
        routed: &routed_branch_t,
        dense_norm: &dense_norm_t,
        routed_norm: &routed_norm_t,
        norm: &norm_t,
        eps,
        scale,
        out: &mut moe_out_t,
    };

    let mut actions = NodeActions::new();
    actions
        .bind_kernel(nodes.attn_out, &k_attn_out, &attn_args, &no_attn_out, None)
        .expect("bind attn_out")
        .bind_kernel(
            nodes.post_norm,
            &k_post_norm,
            &post_norm_args,
            &no_post_norm,
            None,
        )
        .expect("bind post_norm")
        .bind_kernel(
            nodes.dense_proj,
            &k_dense_proj,
            &dense_proj_args,
            &no_dense_proj,
            None,
        )
        .expect("bind project_rows")
        .bind_kernel(
            nodes.readout_feat,
            &k_readout_feat,
            &readout_feat_args,
            &no_readout_feat,
            None,
        )
        .expect("bind readout_features_rows")
        .bind_kernel(
            nodes.moe_tail,
            &k_moe_tail,
            &moe_tail_args,
            &no_moe_tail,
            Some(&indirect_cmd_t),
        )
        .expect("bind moe_tail");

    let receipt1 = program
        .execute(Some(&graph_g1), gen1, &HashMap::new(), actions, None)
        .expect("Step 1 execution must succeed on CPU");

    assert_eq!(receipt1.mode, StepExecutionMode::Direct);
    assert_eq!(receipt1.execution_index, 1);
    assert_eq!(receipt1.node_outcomes.len(), 5);
    for (_, outcome) in &receipt1.node_outcomes {
        assert_eq!(*outcome, NodeExecutionOutcome::Executed);
    }
    assert_eq!(
        program.index_cache().active_pins(group_slot_alloc_g1),
        0,
        "ExecutionHazardPins must be 100% released after Step 1"
    );

    // Release mutable borrows held by Args structs so we can inspect outputs.
    drop((
        attn_args,
        post_norm_args,
        dense_proj_args,
        readout_feat_args,
        moe_tail_args,
    ));

    // --- Differential parity checks against independent Rust reference math ---

    // (a) attention_output
    let actual_attn = read_f32(&attn_out_t);
    for r in 0..o_rows {
        for c in 0..h_dim {
            let mut dot = 0.0f32;
            for k in 0..(q_heads * head_w) {
                dot += gated_data[r * (q_heads * head_w) + k] * w_o_data[c * (q_heads * head_w) + k];
            }
            let expected = hidden_data[r * h_dim + c] + dot;
            let got = actual_attn[r * h_dim + c];
            assert!(
                (got - expected).abs() <= 1.0e-4,
                "attention_output mismatch at ({r}, {c}): got {got}, expected {expected}"
            );
        }
    }

    // (b) post_norm_residual
    let actual_post_norm = read_f32(&post_norm_out_t);
    let mut ref_post_norm = vec![0.0f32; o_rows * h_dim];
    for r in 0..o_rows {
        let sq: f32 = (0..h_dim).map(|c| hidden_data[r * h_dim + c].powi(2)).sum();
        let inv = 1.0 / (sq / (h_dim as f32) + eps).sqrt();
        let src_row = out_rows_data[r] as usize;
        for c in 0..h_dim {
            let expected = (residual_m_data[src_row * h_dim + c]
                + hidden_data[r * h_dim + c] * inv * norm_data[c])
                * scale;
            ref_post_norm[r * h_dim + c] = expected;
            let got = actual_post_norm[r * h_dim + c];
            assert!(
                (got - expected).abs() <= 1.0e-4,
                "post_norm_residual mismatch at ({r}, {c}): got {got}, expected {expected}"
            );
        }
    }

    // (c) project_rows (dense projection)
    let actual_proj = read_f32(&proj_out_t);
    for r in 0..o_rows {
        for f in 0..f_dim {
            let expected: f32 = (0..h_dim)
                .map(|k| hidden_data[r * h_dim + k] * w_gate_data[f * h_dim + k])
                .sum();
            let got = actual_proj[r * f_dim + f];
            assert!(
                (got - expected).abs() <= 1.0e-4,
                "project_rows mismatch at ({r}, {f}): got {got}, expected {expected}"
            );
        }
    }

    // (d) readout_features_rows (RMSNorm gather over out_rows)
    let actual_readout = read_f32(&readout_feat_out_t);
    for r in 0..o_rows {
        let src_row = out_rows_data[r] as usize;
        let sq: f32 = (0..h_dim)
            .map(|c| residual_m_data[src_row * h_dim + c].powi(2))
            .sum();
        let inv = 1.0 / (sq / (h_dim as f32) + eps).sqrt();
        for c in 0..h_dim {
            let expected = residual_m_data[src_row * h_dim + c] * inv * norm_data[c];
            let got = actual_readout[r * h_dim + c];
            assert!(
                (got - expected).abs() <= 1.0e-4,
                "readout_features_rows mismatch at ({r}, {c}): got {got}, expected {expected}"
            );
        }
    }

    // (f) moe_tail
    let actual_moe = read_f32(&moe_out_t);
    for r in 0..o_rows {
        let d_sq: f32 = (0..h_dim)
            .map(|c| ref_post_norm[r * h_dim + c].powi(2))
            .sum();
        let r_sq: f32 = (0..h_dim)
            .map(|c| routed_branch_data[r * h_dim + c].powi(2))
            .sum();
        let d_inv = 1.0 / (d_sq / (h_dim as f32) + eps).sqrt();
        let r_inv = 1.0 / (r_sq / (h_dim as f32) + eps).sqrt();
        let combined: Vec<f32> = (0..h_dim)
            .map(|c| {
                ref_post_norm[r * h_dim + c] * d_inv * dense_norm_data[c]
                    + routed_branch_data[r * h_dim + c] * r_inv * routed_norm_data[c]
            })
            .collect();
        let c_sq: f32 = combined.iter().map(|v| v * v).sum();
        let c_inv = 1.0 / (c_sq / (h_dim as f32) + eps).sqrt();
        for c in 0..h_dim {
            let expected = (hidden_data[r * h_dim + c] + combined[c] * c_inv * norm_data[c]) * scale;
            let got = actual_moe[r * h_dim + c];
            assert!(
                (got - expected).abs() <= 1.0e-4,
                "moe_tail mismatch at ({r}, {c}): got {got}, expected {expected}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // RUN 2: GraphCompatDigest reuse on CPU with bumped BindingGenerations
    // -----------------------------------------------------------------------
    let (graph_g2, _) = build_transformer_block_graph(
        9201, // new mutable allocation ID
        9202, // new mutable allocation ID
        2,    // bumped prefix generation
        vec![30, 31],
        vec![40],
        o_rows,
        h_dim,
        f_dim,
        n_experts,
    );
    assert_eq!(
        graph_g2.graph_compat_digest(),
        program.graph_compat_digest(),
        "mutable allocation IDs and prefix page generations must reuse the exact same GraphCompatDigest"
    );

    let gen2 = program
        .snapshot_generations(2)
        .with_prefix_generation(1, 2)
        .with_extent("O", o_rows as u64);

    let attn_args2 = entries::attention_output::Args {
        hidden: &hidden_t,
        gated: &gated_t,
        output_weight: &w_o_t,
        output_scale: None,
        output_bound: None,
        out: &mut attn_out_t,
    };
    let post_norm_args2 = entries::post_norm_residual::Args {
        residual: &residual_m_t,
        projected: &hidden_t,
        norm: &norm_t,
        out_rows: CertifiedTensor::host(&out_rows_t),
        eps,
        scale,
        out: &mut post_norm_out_w,
    };
    let dense_proj_args2 = entries::project_rows::Args {
        source: &proj_src_t,
        weight: &proj_weight_t,
        weight_scale: None,
        weight_bound: None,
        out: &mut proj_out_t,
    };
    let readout_feat_args2 = entries::readout_features_rows::Args {
        hidden: &readout_hidden_t,
        norm: Some(&norm_t),
        out_rows: CertifiedTensor::host(&out_rows_t),
        eps,
        out: &mut readout_feat_out_t,
    };
    let moe_tail_args2 = entries::moe_tail::Args {
        residual: &hidden_t,
        dense: &post_norm_out_t,
        routed: &routed_branch_t,
        dense_norm: &dense_norm_t,
        routed_norm: &routed_norm_t,
        norm: &norm_t,
        eps,
        scale,
        out: &mut moe_out_t,
    };

    let mut actions2 = NodeActions::new();
    actions2
        .bind_kernel(nodes.attn_out, &k_attn_out, &attn_args2, &no_attn_out, None)
        .expect("bind attn_out 2")
        .bind_kernel(
            nodes.post_norm,
            &k_post_norm,
            &post_norm_args2,
            &no_post_norm,
            None,
        )
        .expect("bind post_norm 2")
        .bind_kernel(
            nodes.dense_proj,
            &k_dense_proj,
            &dense_proj_args2,
            &no_dense_proj,
            None,
        )
        .expect("bind project_rows 2")
        .bind_kernel(
            nodes.readout_feat,
            &k_readout_feat,
            &readout_feat_args2,
            &no_readout_feat,
            None,
        )
        .expect("bind readout_features_rows 2")
        .bind_kernel(
            nodes.moe_tail,
            &k_moe_tail,
            &moe_tail_args2,
            &no_moe_tail,
            Some(&indirect_cmd_t),
        )
        .expect("bind moe_tail 2");

    let receipt2 = program
        .execute(Some(&graph_g2), gen2, &HashMap::new(), actions2, None)
        .expect("Step 2 execution must succeed on CPU");

    assert_eq!(
        receipt2.mode,
        StepExecutionMode::Direct,
        "matching CPU steps reuse the plan and submit directly"
    );
    assert_eq!(receipt2.execution_index, 2);
    assert_eq!(program.replay_count(), 2);
    assert_eq!(receipt2.topology_key, program.graph_compat_digest());
    assert_eq!(program.index_cache().active_pins(group_slot_alloc_g1), 0);

    drop((
        attn_args2,
        post_norm_args2,
        dense_proj_args2,
        readout_feat_args2,
        moe_tail_args2,
    ));

    // -----------------------------------------------------------------------
    // RUN 3: Cooperative StepCancellationToken abort (zero leaked pins)
    // -----------------------------------------------------------------------
    let pre_cancel = StepCancellationToken::new();
    pre_cancel.cancel();
    let pre_err = program
        .rebind_and_revalidate(
            Some(&graph_g2),
            program.snapshot_generations(3),
            &HashMap::new(),
            Some(&pre_cancel),
        )
        .err()
        .expect("pre-cancelled token must abort rebind_and_revalidate");
    assert!(matches!(pre_err, StepGraphError::Cancelled));
    assert_eq!(program.index_cache().active_pins(group_slot_alloc_g1), 0);

    // Post-revalidation / pre-execution cancellation: verify resources ARE held
    // while RevalidatedStepRun is live, then 100% released upon cancellation.
    let mid_cancel = StepCancellationToken::new();
    let run = program
        .rebind_and_revalidate(
            Some(&graph_g2),
            program.snapshot_generations(4),
            &HashMap::new(),
            Some(&mid_cancel),
        )
        .expect("rebind_and_revalidate must succeed before cancel");
    assert_eq!(run.mode(), StepExecutionMode::Direct);
    assert!(
        run.active_hazard_pin_count() > 0,
        "revalidated run must hold ExecutionHazardPin for published scratch slot"
    );
    assert!(program.index_cache().active_pins(group_slot_alloc_g1) > 0);

    mid_cancel.cancel();
    let mid_err = program
        .execute_revalidated(run, NodeActions::new(), Some(&mid_cancel))
        .expect_err("cancelled token must abort execute_revalidated cleanly");
    assert!(matches!(mid_err, StepGraphError::Cancelled));
    assert_eq!(
        program.index_cache().active_pins(group_slot_alloc_g1),
        0,
        "ExecutionHazardPins must be 100% released on mid-step cancellation"
    );
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_u32(t: &Tensor) -> Vec<u32> {
    t.read_to_host()
        .expect("read u32 tensor")
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i32(t: &Tensor) -> Vec<i32> {
    t.read_to_host()
        .expect("read i32 tensor")
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn dense_expand_dense_output_and_routed_group_cpu_parity() {
    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let charges = Charges::tally(&device);

    let f32_el = Element::f32();
    let u32_el = Element::u32();
    let i32_el = Element::i32();
    let precision = PrecisionContract::Exact;

    // -----------------------------------------------------------------------
    // 1. dense_output (has_inject: false -> elided `dim IN` must resolve to 0)
    // -----------------------------------------------------------------------
    let dense_out_spec = entries::dense_output::Spec {
        a: f32_el,
        dw: f32_el,
        has_inject: false,
        has_down_scale: false,
        has_down_bound: false,
        precision: precision.clone(),
    };
    let k_dense_out = device
        .prepare_kernel::<entries::dense_output::Entry>(&dense_out_spec)
        .expect("prepare dense_output (has_inject=false)");

    let (m_rows, o_rows, sn, h_dim, f_dim) = (3usize, 2usize, 1usize, 8usize, 32usize);
    let res_data: Vec<f32> = (0..m_rows * sn * h_dim)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let prod_data: Vec<f32> = (0..o_rows * f_dim)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.2)
        .collect();
    let dw_data: Vec<f32> = (0..h_dim * f_dim)
        .map(|i| (((i * 3) % 11) as f32 - 5.0) * 0.05)
        .collect();
    let out_rows_data: Vec<u32> = vec![2, 0];

    let res_t = Tensor::from_host(
        &charges,
        f32_el,
        &[m_rows as u64, sn as u64, h_dim as u64],
        &f32_bytes(&res_data),
    )
    .unwrap();
    let prod_t = Tensor::from_host(
        &charges,
        f32_el,
        &[o_rows as u64, f_dim as u64],
        &f32_bytes(&prod_data),
    )
    .unwrap();
    let dw_t = Tensor::from_host(
        &charges,
        f32_el,
        &[h_dim as u64, f_dim as u64],
        &f32_bytes(&dw_data),
    )
    .unwrap();
    let out_rows_t = Tensor::from_host(
        &charges,
        u32_el,
        &[o_rows as u64],
        &u32_bytes(&out_rows_data),
    )
    .unwrap();
    let mut dense_out_t = Tensor::from_host(
        &charges,
        f32_el,
        &[o_rows as u64, sn as u64, h_dim as u64],
        &f32_bytes(&vec![0.0f32; o_rows * sn * h_dim]),
    )
    .unwrap();

    k_dense_out
        .dispatch(
            &entries::dense_output::Args {
                residual: &res_t,
                inject: None,
                product: &prod_t,
                down_weight: &dw_t,
                out_rows: CertifiedTensor::host(&out_rows_t),
                down_scale: None,
                down_bound: None,
                out: &mut dense_out_t,
            },
            &entries::dense_output::OutputArgs::default(),
        )
        .expect("dispatch dense_output (has_inject=false) must succeed");

    let got_dense_out = read_f32(&dense_out_t);
    for r in 0..o_rows {
        let src_row = out_rows_data[r] as usize;
        for c in 0..h_dim {
            let dot: f32 = (0..f_dim)
                .map(|k| prod_data[r * f_dim + k] * dw_data[c * f_dim + k])
                .sum();
            let expected = res_data[src_row * h_dim + c] + dot;
            let got = got_dense_out[r * h_dim + c];
            assert!(
                (got - expected).abs() <= 1.0e-4,
                "dense_output mismatch at ({r}, {c}): got {got}, expected {expected}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // 2. routed_group (reduce_by_index(Sum) with guarded Option<Index<E>>)
    // -----------------------------------------------------------------------
    let group_spec = routed_group_spec(precision.clone());
    let k_routed_group = device
        .prepare_kernel::<entries::routed_group::Entry>(&group_spec)
        .expect("prepare routed_group");

    let (rg_m, rg_k, rg_e, rg_b, rg_t) = (2usize, 2usize, 4usize, 4usize, 2usize);
    // routes = [[Some(0), Some(1)], [Some(2), Some(2)]]
    let routes_data: Vec<i32> = vec![0, 1, 2, 2];
    let routes_t = Tensor::from_host(
        &charges,
        i32_el,
        &[rg_m as u64, rg_k as u64],
        &i32_bytes(&routes_data),
    )
    .unwrap();
    let mut counts_t = Tensor::from_host(
        &charges,
        u32_el,
        &[rg_e as u64],
        &u32_bytes(&vec![99u32; rg_e]),
    )
    .unwrap();
    let mut order_t = Tensor::from_host(
        &charges,
        i32_el,
        &[rg_b as u64, rg_t as u64],
        &i32_bytes(&vec![777i32; rg_b * rg_t]),
    )
    .unwrap();
    let mut inverse_t = Tensor::from_host(
        &charges,
        i32_el,
        &[rg_m as u64, rg_k as u64],
        &i32_bytes(&vec![888i32; rg_m * rg_k]),
    )
    .unwrap();
    let mut blocks_t = Tensor::from_host(
        &charges,
        i32_el,
        &[rg_b as u64],
        &i32_bytes(&vec![666i32; rg_b]),
    )
    .unwrap();
    let mut used_t = Tensor::from_host(&charges, u32_el, &[1], &u32_bytes(&[555u32])).unwrap();

    k_routed_group
        .dispatch(
            &entries::routed_group::Args {
                first: 0,
                active_rows: rg_m as u32,
                routes: CertifiedTensor::host(&routes_t),
                counts: &mut counts_t,
                order: &mut order_t,
                inverse: &mut inverse_t,
                blocks: &mut blocks_t,
                used: &mut used_t,
            },
            &entries::routed_group::OutputArgs::default(),
        )
        .expect("dispatch routed_group must succeed");

    let got_counts = read_u32(&counts_t);
    let got_order = read_i32(&order_t);
    let got_inverse = read_i32(&inverse_t);
    let got_blocks = read_i32(&blocks_t);
    let got_used = read_u32(&used_t);

    assert_eq!(got_counts, vec![1, 1, 2, 0], "routed_group counts mismatch");
    assert_eq!(got_used, vec![3], "routed_group used[0] mismatch");
    assert_eq!(
        &got_blocks[..3],
        &[0, 1, 2],
        "routed_group active blocks mismatch"
    );
    // Block 0 (e=0): [0, -1], Block 1 (e=1): [0, -1], Block 2 (e=2): [1, 1], Block 3 (unused): [-1, -1]
    assert_eq!(
        got_order,
        vec![0, -1, 0, -1, 1, 1, -1, -1],
        "routed_group order mismatch"
    );
    // (0,0)->slot 0, (0,1)->slot 2, (1,0)->slot 4, (1,1)->slot 5
    assert_eq!(
        got_inverse,
        vec![0, 2, 4, 5],
        "routed_group inverse mismatch"
    );

    // -----------------------------------------------------------------------
    // 3. dense_expand (dual contract + SiLU GLU parity on CPU)
    //    Test small (H=8, F=8), larger tiled (H=32, F=32), has_norm=false/true,
    //    and non-identity out_rows.
    // -----------------------------------------------------------------------
    for &(has_norm, de_m, de_o, de_h, de_f, ref de_out_rows_data) in &[
        (false, 2usize, 2usize, 8usize, 8usize, vec![0u32, 1]),
        (true, 2usize, 2usize, 8usize, 8usize, vec![0u32, 1]),
        (false, 3usize, 2usize, 32usize, 32usize, vec![2u32, 0]),
        (true, 3usize, 2usize, 32usize, 32usize, vec![2u32, 0]),
    ] {
        let dense_exp_spec = entries::dense_expand::Spec {
            act: entries::dense_expand::GluActivation::Silu,
            glu_limit: None,
            gate_cap: None,
            up_cap: None,
            a: f32_el,
            nw: f32_el,
            gw: f32_el,
            uw: f32_el,
            has_norm,
            has_gate_scale: false,
            has_up_scale: false,
            has_gate_bound: false,
            has_up_bound: false,
            precision: precision.clone(),
        };
        let k_dense_exp = device
            .prepare_kernel::<entries::dense_expand::Entry>(&dense_exp_spec)
            .expect("prepare dense_expand");

        let de_res_data: Vec<f32> = (0..de_m * de_h)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
            .collect();
        let de_norm_data: Vec<f32> = (0..de_h).map(|c| 0.8 + (c as f32) * 0.01).collect();
        let de_gw_data: Vec<f32> = (0..de_f * de_h)
            .map(|i| (((i * 3) % 11) as f32 - 5.0) * 0.05)
            .collect();
        let de_uw_data: Vec<f32> = (0..de_f * de_h)
            .map(|i| (((i * 5) % 13) as f32 - 6.0) * 0.04)
            .collect();
        let eps = 1.0e-5f32;

        let de_res_t = Tensor::from_host(
            &charges,
            f32_el,
            &[de_m as u64, de_h as u64],
            &f32_bytes(&de_res_data),
        )
        .unwrap();
        let de_norm_t = Tensor::from_host(
            &charges,
            f32_el,
            &[de_h as u64],
            &f32_bytes(&de_norm_data),
        )
        .unwrap();
        let de_gw_t = Tensor::from_host(
            &charges,
            f32_el,
            &[de_f as u64, de_h as u64],
            &f32_bytes(&de_gw_data),
        )
        .unwrap();
        let de_uw_t = Tensor::from_host(
            &charges,
            f32_el,
            &[de_f as u64, de_h as u64],
            &f32_bytes(&de_uw_data),
        )
        .unwrap();
        let de_out_rows_t = Tensor::from_host(
            &charges,
            u32_el,
            &[de_o as u64],
            &u32_bytes(de_out_rows_data),
        )
        .unwrap();
        let mut de_out_t = Tensor::from_host(
            &charges,
            f32_el,
            &[de_o as u64, de_f as u64],
            &f32_bytes(&vec![0.0f32; de_o * de_f]),
        )
        .unwrap();

        k_dense_exp
            .dispatch(
                &entries::dense_expand::Args {
                    residual: &de_res_t,
                    norm: has_norm.then_some(&de_norm_t),
                    gate_weight: &de_gw_t,
                    up_weight: &de_uw_t,
                    out_rows: CertifiedTensor::host(&de_out_rows_t),
                    gate_scale: None,
                    up_scale: None,
                    gate_bound: None,
                    up_bound: None,
                    eps,
                    out: &mut de_out_t,
                },
                &entries::dense_expand::OutputArgs::default(),
            )
            .expect("dispatch dense_expand must succeed");

        let got_de = read_f32(&de_out_t);
        for r in 0..de_o {
            let src_row = de_out_rows_data[r] as usize;
            let x_row: Vec<f32> = if has_norm {
                let sq: f32 = (0..de_h)
                    .map(|k| de_res_data[src_row * de_h + k].powi(2))
                    .sum();
                let inv = 1.0 / (sq / (de_h as f32) + eps).sqrt();
                (0..de_h)
                    .map(|k| de_res_data[src_row * de_h + k] * inv * de_norm_data[k])
                    .collect()
            } else {
                (0..de_h)
                    .map(|k| de_res_data[src_row * de_h + k])
                    .collect()
            };
            for f in 0..de_f {
                let g: f32 = (0..de_h)
                    .map(|k| x_row[k] * de_gw_data[f * de_h + k])
                    .sum();
                let u: f32 = (0..de_h)
                    .map(|k| x_row[k] * de_uw_data[f * de_h + k])
                    .sum();
                let expected = (g / (1.0 + (-g).exp())) * u;
                let got = got_de[r * de_f + f];
                assert!(
                    (got - expected).abs() <= 1.0e-4,
                    "dense_expand(has_norm={has_norm}, M={de_m}, O={de_o}, H={de_h}, F={de_f}) mismatch at ({r}, {f}): got {got}, expected {expected} (g={g}, u={u})"
                );
            }
        }
    }
}

#[test]
fn wave1_wave2_wave3_catalog_prepare_and_wave1_cpu_dispatch() {
    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let charges = Charges::tally(&device);

    let f32_el = Element::f32();
    let u32_el = Element::u32();
    let i32_el = Element::i32();
    let precision = PrecisionContract::Exact;

    let mut catalog = TargetCatalog::new(device).expect("create TargetCatalog");

    // --- Wave 1: Entry, ShortConv, Attention, Dense FFN, Readout, Sample ---
    let k_emb = catalog
        .prepare_embedding_rows(&entries::embedding_rows::Spec {
            normalize: false,
            a: f32_el,
            ew: f32_el,
            has_directory: false,
            precision: precision.clone(),
        })
        .expect("prepare embedding_rows");
    let k_cond = catalog
        .prepare_conditioning_overlay(&entries::conditioning_overlay::Spec {
            precision: precision.clone(),
        })
        .expect("prepare conditioning_overlay");
    let k_sc_proj = catalog
        .prepare_short_conv_project(&entries::short_conv_project::Spec {
            a: f32_el,
            nw: f32_el,
            bw: f32_el,
            cw: f32_el,
            xw: f32_el,
            has_b_scale: false,
            has_c_scale: false,
            has_x_scale: false,
            precision: precision.clone(),
        })
        .expect("prepare short_conv_project");
    let _k_sc_rows = catalog
        .prepare_short_conv_rows(&entries::short_conv_rows::Spec {
            a: f32_el,
            precision: precision.clone(),
        })
        .expect("prepare short_conv_rows");
    let k_attn_proj = catalog
        .prepare_attention_project(&entries::attention_project::Spec {
            mode: entries::attention_project::ProjectMode::Full,
            a: f32_el,
            nw: f32_el,
            y: f32_el,
            iy: f32_el,
            qw: f32_el,
            gw: f32_el,
            kw: f32_el,
            vw: f32_el,
            iqw: f32_el,
            ikw: f32_el,
            has_input_norm: true,
            has_query_weight: true,
            has_gate_weight: false,
            has_key_weight: true,
            has_value_weight: true,
            has_indexer_query_weight: false,
            has_indexer_key_weight: false,
            has_query_scale: false,
            has_gate_scale: false,
            has_key_scale: false,
            has_value_scale: false,
            has_query_bound: false,
            has_gate_bound: false,
            has_key_bound: false,
            has_value_bound: false,
            has_query_out: true,
            has_gate_out: false,
            has_key_out: true,
            has_value_out: true,
            has_indexer_query_out: false,
            has_indexer_key_out: false,
            precision: precision.clone(),
        })
        .expect("prepare attention_project");
    let _k_attn_append = catalog
        .prepare_attention_append(&entries::attention_append::Spec {
            rotary_layout: entries::attention_append::RotaryLayout::HalfSplit,
            rotary_placement: entries::attention_append::RotaryPlacement::Leading,
            stored_key_value: false,
            key_rounding: false,
            a: f32_el,
            k: f32_el,
            v: f32_el,
            has_fresh_v: true,
            has_key_norm: false,
            has_value_norm: false,
            has_history_v: true,
            precision: precision.clone(),
        })
        .expect("prepare attention_append");
    let _k_attn_kv = catalog
        .prepare_attention_kv(&entries::attention_kv::Spec {
            rotary_layout: entries::attention_kv::RotaryLayout::HalfSplit,
            rotary_placement: entries::attention_kv::RotaryPlacement::Leading,
            output_rotary: false,
            stored_key_value: false,
            key_rounding: false,
            gate_fn: entries::attention_kv::GateFunction::Sigmoid,
            interleaved_gate: false,
            a: f32_el,
            k: f32_el,
            v: f32_el,
            has_gate: false,
            has_fresh_k: true,
            has_fresh_v: true,
            has_query_norm: true,
            has_key_norm: true,
            has_value_norm: false,
            has_sinks: false,
            has_selection: false,
            has_selected_rows: false,
            has_selected: false,
            has_history_v: true,
            precision: precision.clone(),
        })
        .expect("prepare attention_kv");
    let k_readout_head = catalog
        .prepare_readout_head(&readout_head_spec(
            f32_el,
            f32_el,
            f32_el,
            true,
            false,
            None,
            precision.clone(),
        ))
        .expect("prepare readout_head_rows");
    let k_sample = catalog
        .prepare_sample_rows(&entries::sample_rows::Spec {
            has_mask: false,
            precision: precision.clone(),
        })
        .expect("prepare sample_rows");

    // --- Wave 2: Recurrent / GatedDelta ---
    let _k_gd_proj = catalog
        .prepare_gated_delta_project(&entries::gated_delta_project::Spec {
            a: f32_el,
            nw: f32_el,
            qw: f32_el,
            gw: f32_el,
            aw: f32_el,
            bw: f32_el,
            has_input_norm: true,
            has_qkv_bound: false,
            has_gate_bound: false,
            precision: precision.clone(),
        })
        .expect("prepare gated_delta_project");
    let _k_gd = catalog
        .prepare_gated_delta(&gated_delta_spec(
            false,
            entries::gated_delta::GateFunction::Silu,
            f32_el,
            f32_el,
            precision.clone(),
        ))
        .expect("prepare gated_delta");
    let _k_gated_tail = catalog
        .prepare_gated_post_norm_residual(&entries::gated_post_norm_residual::Spec {
            nw: f32_el,
            gw: f32_el,
            precision: precision.clone(),
        })
        .expect("prepare gated_post_norm_residual");

    // --- Wave 3: Routed MoE, NGram, Streams (entries currently supported by CPU LoopIR) ---
    let _k_r_gate_up = catalog
        .prepare_routed_gate_up(&entries::routed_gate_up::Spec {
            act: entries::routed_gate_up::GluActivation::Silu,
            glu_limit: None,
            gate_cap: None,
            up_cap: None,
            a: f32_el,
            egw: f32_el,
            euw: f32_el,
            has_tier_gate: false,
            has_tier_up: false,
            has_gate_scale: false,
            has_up_scale: false,
            precision: precision.clone(),
        })
        .expect("prepare routed_gate_up");
    let _k_r_down = catalog
        .prepare_routed_down(&entries::routed_down::Spec {
            a: f32_el,
            r: f32_el,
            edw: f32_el,
            has_tier_down: false,
            precision: precision.clone(),
        })
        .expect("prepare routed_down");
    let _k_ngram_rows = catalog
        .prepare_ngram_rows(&entries::ngram_rows::Spec {
            has_map: false,
            has_media_mask: false,
            precision: precision.clone(),
        })
        .expect("prepare ngram_rows");
    let _k_ngram_add = catalog
        .prepare_ngram_add(&entries::ngram_add::Spec {
            precision: precision.clone(),
        })
        .expect("prepare ngram_add");
    let _k_repeat = catalog
        .prepare_repeat_rows(&entries::repeat_rows::Spec {
            precision: precision.clone(),
        })
        .expect("prepare repeat_rows");
    let _k_collapse = catalog
        .prepare_stream_collapse(&entries::stream_collapse::Spec {
            has_pre: false,
            precision: precision.clone(),
        })
        .expect("prepare stream_collapse");

    let count_after_all = catalog.prepared_count();
    assert_eq!(count_after_all, 18);

    // --- CPU Numerical Dispatch Verification for Wave 1 Operators ---
    let (m, d, v) = (2usize, 32usize, 8usize);
    let eps = 1.0e-5f32;

    // 1. embedding_rows
    let table_data: Vec<f32> = (0..v * d).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let tok_ids: Vec<i32> = vec![3, 1];
    let tok_bytes: Vec<u8> = tok_ids.iter().flat_map(|x| x.to_le_bytes()).collect();
    let table_t = Tensor::from_host(&charges, f32_el, &[v as u64, d as u64], &f32_bytes(&table_data)).unwrap();
    let tok_t = Tensor::from_host(&charges, i32_el, &[m as u64], &tok_bytes).unwrap();
    let mut emb_t = Tensor::from_host(&charges, f32_el, &[m as u64, d as u64], &f32_bytes(&vec![0.0; m * d])).unwrap();
    let mut wide_t = Tensor::from_host(&charges, f32_el, &[m as u64, d as u64], &f32_bytes(&vec![0.0; m * d])).unwrap();
    k_emb
        .dispatch_with_dims(
            &entries::embedding_rows::Args {
                table: &table_t,
                tokens: CertifiedTensor::host(&tok_t),
                directory: None,
                scale: 2.0,
                eps,
                embedded: &mut emb_t,
                widened: &mut wide_t,
            },
            &entries::embedding_rows::OutputArgs::default(),
            &[("X", v as u64)],
        )
        .expect("dispatch embedding_rows");
    let got_wide = read_f32(&wide_t);
    for r in 0..m {
        let t = tok_ids[r] as usize;
        for c in 0..d {
            let expected = table_data[t * d + c] * 2.0;
            assert!((got_wide[r * d + c] - expected).abs() <= 1.0e-5);
        }
    }

    // 2. conditioning_overlay
    let mut cond_out = Tensor::from_host(&charges, f32_el, &[m as u64, d as u64], &f32_bytes(&vec![0.0; m * d])).unwrap();
    k_cond
        .dispatch(
            &entries::conditioning_overlay::Args {
                input: &wide_t,
                out: &mut cond_out,
            },
            &entries::conditioning_overlay::OutputArgs::default(),
        )
        .expect("dispatch conditioning_overlay");
    assert_eq!(read_f32(&cond_out), got_wide);

    // 3. short_conv_project
    let norm_data: Vec<f32> = (0..d).map(|c| 0.9 + (c as f32) * 0.005).collect();
    let w_b: Vec<f32> = (0..d * d).map(|i| (((i * 3) % 7) as f32 - 3.0) * 0.05).collect();
    let w_c: Vec<f32> = (0..d * d).map(|i| (((i * 5) % 9) as f32 - 4.0) * 0.04).collect();
    let w_x: Vec<f32> = (0..d * d).map(|i| (((i * 7) % 11) as f32 - 5.0) * 0.03).collect();
    let norm_t = Tensor::from_host(&charges, f32_el, &[d as u64], &f32_bytes(&norm_data)).unwrap();
    let wb_t = Tensor::from_host(&charges, f32_el, &[d as u64, d as u64], &f32_bytes(&w_b)).unwrap();
    let wc_t = Tensor::from_host(&charges, f32_el, &[d as u64, d as u64], &f32_bytes(&w_c)).unwrap();
    let wx_t = Tensor::from_host(&charges, f32_el, &[d as u64, d as u64], &f32_bytes(&w_x)).unwrap();
    let mut sc_out = Tensor::from_host(&charges, f32_el, &[m as u64, (2 * d) as u64], &f32_bytes(&vec![0.0; m * 2 * d])).unwrap();
    k_sc_proj
        .dispatch(
            &entries::short_conv_project::Args {
                residual: &cond_out,
                norm: &norm_t,
                b_weight: &wb_t,
                c_weight: &wc_t,
                x_weight: &wx_t,
                b_scale: None,
                c_scale: None,
                x_scale: None,
                eps,
                out: &mut sc_out,
            },
            &entries::short_conv_project::OutputArgs::default(),
        )
        .expect("dispatch short_conv_project");
    let got_sc = read_f32(&sc_out);
    for r in 0..m {
        let sq: f32 = (0..d).map(|k| got_wide[r * d + k].powi(2)).sum();
        let inv = 1.0 / (sq / (d as f32) + eps).sqrt();
        let x_norm: Vec<f32> = (0..d).map(|k| got_wide[r * d + k] * inv * norm_data[k]).collect();
        for ch in 0..d {
            let b: f32 = (0..d).map(|k| x_norm[k] * w_b[ch * d + k]).sum();
            let c: f32 = (0..d).map(|k| x_norm[k] * w_c[ch * d + k]).sum();
            let x: f32 = (0..d).map(|k| x_norm[k] * w_x[ch * d + k]).sum();
            assert!((got_sc[r * 2 * d + ch] - b * x).abs() <= 1.0e-4);
            assert!((got_sc[r * 2 * d + d + ch] - c).abs() <= 1.0e-4);
        }
    }

    // 4. attention_project (Q, K, V with RMSNorm prologue)
    let mut q_out = Tensor::from_host(&charges, f32_el, &[m as u64, d as u64], &f32_bytes(&vec![0.0; m * d])).unwrap();
    let mut k_out = Tensor::from_host(&charges, f32_el, &[m as u64, d as u64], &f32_bytes(&vec![0.0; m * d])).unwrap();
    let mut v_out = Tensor::from_host(&charges, f32_el, &[m as u64, d as u64], &f32_bytes(&vec![0.0; m * d])).unwrap();
    k_attn_proj
        .dispatch(
            &entries::attention_project::Args {
                hidden: &cond_out,
                input_norm: Some(&norm_t),
                query_weight: Some(&wb_t),
                gate_weight: None,
                key_weight: Some(&wc_t),
                value_weight: Some(&wx_t),
                indexer_query_weight: None,
                indexer_key_weight: None,
                query_scale: None,
                gate_scale: None,
                key_scale: None,
                value_scale: None,
                query_bound: None,
                gate_bound: None,
                key_bound: None,
                value_bound: None,
                eps,
                query_out: Some(&mut q_out),
                gate_out: None,
                key_out: Some(&mut k_out),
                value_out: Some(&mut v_out),
                indexer_query_out: None,
                indexer_key_out: None,
            },
            &entries::attention_project::OutputArgs::default(),
        )
        .expect("dispatch attention_project");
    let got_q = read_f32(&q_out);
    for r in 0..m {
        let sq: f32 = (0..d).map(|k| got_wide[r * d + k].powi(2)).sum();
        let inv = 1.0 / (sq / (d as f32) + eps).sqrt();
        let x_norm: Vec<f32> = (0..d).map(|k| got_wide[r * d + k] * inv * norm_data[k]).collect();
        for ch in 0..d {
            let expected_q: f32 = (0..d).map(|k| x_norm[k] * w_b[ch * d + k]).sum();
            assert!((got_q[r * d + ch] - expected_q).abs() <= 1.0e-4);
        }
    }

    // 5. readout_head_rows (numerical parity) + sample_rows (dispatch smoke)
    let hidden_3d = Tensor::from_host(&charges, f32_el, &[m as u64, 1, d as u64], &f32_bytes(&got_wide)).unwrap();
    let out_rows_t = Tensor::from_host(&charges, u32_el, &[m as u64], &u32_bytes(&[0, 1])).unwrap();
    let mut logits_t = Tensor::from_host(&charges, f32_el, &[m as u64, v as u64], &f32_bytes(&vec![0.0; m * v])).unwrap();
    k_readout_head
        .dispatch(
            &entries::readout_head_rows::Args {
                hidden: &hidden_3d,
                norm: Some(&norm_t),
                weight: &table_t,
                weight_scale: None,
                out_rows: CertifiedTensor::host(&out_rows_t),
                eps,
                out: &mut logits_t,
            },
            &entries::readout_head_rows::OutputArgs::default(),
        )
        .expect("dispatch readout_head_rows");
    let got_logits = read_f32(&logits_t);
    for r in 0..m {
        let sq: f32 = (0..d).map(|k| got_wide[r * d + k].powi(2)).sum();
        let inv = 1.0 / (sq / (d as f32) + eps).sqrt();
        let x_norm: Vec<f32> = (0..d).map(|k| got_wide[r * d + k] * inv * norm_data[k]).collect();
        for tok in 0..v {
            let expected: f32 = (0..d).map(|k| x_norm[k] * table_data[tok * d + k]).sum();
            let got = got_logits[r * v + tok];
            assert!(
                (got - expected).abs() <= 1.0e-4,
                "readout_head_rows mismatch at ({r}, {tok}): got {got}, expected {expected}"
            );
        }
    }

    let draws_t = Tensor::from_host(&charges, u32_el, &[m as u64, 6], &u32_bytes(&vec![0u32; m * 6])).unwrap();
    let mut sampled_toks = Tensor::from_host(&charges, i32_el, &[m as u64], &vec![0u8; m * 4]).unwrap();
    let mut sampled_status = Tensor::from_host(&charges, u32_el, &[m as u64], &vec![0u8; m * 4]).unwrap();
    k_sample
        .dispatch(
            &entries::sample_rows::Args {
                logits: &logits_t,
                mask: None,
                draws: &draws_t,
                tokens: &mut sampled_toks,
                status: &mut sampled_status,
            },
            &entries::sample_rows::OutputArgs::default(),
        )
        .expect("dispatch sample_rows");
}
