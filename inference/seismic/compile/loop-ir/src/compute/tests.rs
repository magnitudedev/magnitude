//! Comprehensive structural verification and exact CPU reference interpreter
//! tests for Seismic (`W1`–`W6` witnesses + negative verifier tests).

use seismic_lang::expr::ExprArena;
use seismic_lang::precision::{ObservableTarget, PrecisionContract};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry;
use seismic_lang::syntax::ast::UnaryOp;
use seismic_lang::types::DType;
use seismic_lang::program::channel::{
    ChannelAbi, PeekStatus, CHANNEL_ABI_VERSION, CHANNEL_HEADER_ALIGN_BYTES,
};
use seismic_lang::program::contract::{PrunePrecisionProfile, PruneRule as LangPruneRule};
use seismic_lang::program::{
    ExactFloorSet, NanPolicy, StorageBacking, TieBreakLaw, ViewBacking, ViewDomain, ViewElem,
    ViewType, WriteGranularity,
};

use crate::interp::{InterpArg, InterpTensor, InterpValue};
use crate::{
    PureBinaryOp, PureExpr, PureMathOp, RegionParam, RegionValue, StorageAccess, SymExpr,
    TensorRole, WorkDomainKind,
};

use super::interp::{
    decode_peek_status, eval_computation, eval_computation_with_rings, MockRingKey, MockRingOutcome,
    MockRingState,
};
use super::lift::ComputationBuilder;
use super::verify::{verify_computation, VerifyError};
use super::{
    CertifiedLaw, CheckpointDesc, ContractAxis, ContractOperand, ContractSpec, InputTransform,
    InputTransformProfile, IterationDomain, MemoryEffect, PruneCert, PublishScope, PvContractDesc,
    RecurrenceLaw, ReduceOutput, RingDecl, RingDrainingArm, RingReadyArm, ScatterMonoidOp,
    SoftmaxHomomorphism, SoftmaxSummaryKind, Statement, TapeOutputDesc,
};

fn dummy_ring_type() -> RingDecl {
    RingDecl {
        record_count: SymExpr::Const(4),
        payload_bundle: Vec::new(),
        abi: ChannelAbi {
            version: CHANNEL_ABI_VERSION,
            header_stride_bytes: CHANNEL_HEADER_ALIGN_BYTES,
            origin_align_bytes: CHANNEL_HEADER_ALIGN_BYTES,
            streaming_items: true,
            payload_planes: Vec::new(),
        },
    }
}

fn dummy_view_type(dtype: DType, len: u64) -> ViewType {
    let mut arena = ExprArena::new();
    ViewType {
        domain: ViewDomain::Rectangular(vec![arena.nat(len)]),
        layout: None,
        elem: ViewElem::Scalar(dtype),
        granularity: WriteGranularity {
            data_word_elems: 1,
            data_word_bytes: 4,
            scale_block_elems: None,
            scale_block_bytes: None,
            packed_axis: None,
        },
        backing: ViewBacking::Storage(StorageBacking {
            access: seismic_lang::entry::TensorAccess::Mutable,
            slab: None,
            record_addressed: false,
            aux_plane_params: Vec::new(),
        }),
    }
}

fn f32_const(v: f32) -> PureExpr {
    PureExpr::Const(ReferenceScalar::F32(v.to_bits()))
}

fn i32_const(v: i32) -> PureExpr {
    PureExpr::Const(ReferenceScalar::I32(v))
}

fn u64_const(v: u64) -> PureExpr {
    PureExpr::Const(ReferenceScalar::U64(v))
}

fn f32_data(t: &InterpTensor) -> Vec<f32> {
    t.data
        .iter()
        .map(|s| match *s {
            ReferenceScalar::F32(bits) => f32::from_bits(bits),
            other => panic!("expected F32, got {other:?}"),
        })
        .collect()
}

fn i32_data(t: &InterpTensor) -> Vec<i32> {
    t.data
        .iter()
        .map(|s| match *s {
            ReferenceScalar::I32(v) => v,
            other => panic!("expected I32, got {other:?}"),
        })
        .collect()
}

fn u32_data(t: &InterpTensor) -> Vec<u32> {
    t.data
        .iter()
        .map(|s| match *s {
            ReferenceScalar::U32(v) => v,
            other => panic!("expected U32, got {other:?}"),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Structural Verifier Negative Tests
// ---------------------------------------------------------------------------

#[test]
fn verify_rejects_ready_view_escaping_to_timeout_arm() {
    let mut b = ComputationBuilder::new();
    let dom = b.add_work_domain(WorkDomainKind::StraightLine, true);
    let ring = b.add_ring(dummy_ring_type());
    let mut root = b.new_block(dom);

    let lease_in = b.fresh_lease();
    b.push_scoped(&mut root, |scope| Statement::RingSignal {
            scope,
            ring,
            record: i32_const(0),
            lane: i32_const(0),
            epoch: u64_const(1),
            payload_tensors: Vec::new(),
            lease_out: lease_in,
        },
    );

    let ready_view = b.fresh_tensor();
    let ready_lease = b.fresh_lease();
    let mut ready_body = b.new_block(dom);
    b.push_scoped(&mut ready_body, |scope| Statement::RingRetire {
            scope,
            ring,
            lease_in: ready_lease,
        },
    );

    // Malformed: `timed_out_arm` tries to Load from `ready_view`!
    let to_lease = b.fresh_lease();
    let mut to_body = b.new_block(dom);
    let leaked_val = b.fresh_val();
    b.push_scoped(&mut to_body, |scope| Statement::Load {
            scope,
            dst: leaked_val,
            tensor: ready_view,
            indices: vec![i32_const(0)],
            dtype: DType::F32,
            component: None,
        },
    );
    b.push_scoped(&mut to_body, |scope| Statement::RingDrain {
            scope,
            ring,
            lease_in: to_lease,
        },
    );

    let cancel_lease = b.fresh_lease();
    let mut cancel_body = b.new_block(dom);
    b.push_scoped(&mut cancel_body, |scope| Statement::RingDrain {
            scope,
            ring,
            lease_in: cancel_lease,
        },
    );

    b.push_scoped(&mut root, |scope| Statement::RingAwait {
            scope,
            ring,
            lease_in,
            timeout_cycles: None,
            ready_arm: RingReadyArm {
                lease_out: ready_lease,
                ready_views: vec![ready_view],
                body: ready_body,
            },
            timed_out_arm: RingDrainingArm {
                lease_out: to_lease,
                body: to_body,
            },
            cancelled_arm: RingDrainingArm {
                lease_out: cancel_lease,
                body: cancel_body,
            },
            joins: Vec::new(),
        },
    );

    let prog = b.build(root, RegionValue::Scalar(i32_const(0), DType::I32));
    let errs = verify_computation(&prog).expect_err("ready_view escape must be rejected");
    assert!(
        errs.iter()
            .any(|e| matches!(e, VerifyError::ReadyViewEscaped { tensor, .. } if *tensor == ready_view)),
        "expected ReadyViewEscaped, got {errs:?}"
    );
}

#[test]
fn verify_rejects_unconsumed_draining_lease_and_empty_contract_outputs() {
    let mut b = ComputationBuilder::new();
    let dom = b.add_work_domain(WorkDomainKind::StraightLine, true);
    let ring = b.add_ring(dummy_ring_type());
    let a = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(4)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let mut root = b.new_block(dom);

    // 1. Empty ContractSpec.outputs
    let k_ax = b.fresh_axis();
    b.push_stmt(
        &mut root,
        Statement::Contract(ContractSpec {
            domain: dom,
            batch_axes: Vec::new(),
            m_axes: Vec::new(),
            n_axes: Vec::new(),
            k_axes: vec![ContractAxis {
                axis: k_ax,
                extent: SymExpr::Const(4),
            }],
            lhs: ContractOperand {
                tensor: a,
                access_map: vec![PureExpr::Axis(k_ax)],
                use_repr: registry::dense(DType::F32),
                input_transform: None,
                exact_floor: false,
                aux_planes: Vec::new(),
            },
            rhs: ContractOperand {
                tensor: a,
                access_map: vec![PureExpr::Axis(k_ax)],
                use_repr: registry::dense(DType::F32),
                input_transform: None,
                exact_floor: false,
                aux_planes: Vec::new(),
            },
            accum_dtype: DType::F32,
            outputs: Vec::new(), // INVALID!
            epilogue: None,
            exact_floor: false,
            precision_target: Some(ObservableTarget::result(0)),
        }),
    );

    // 2. Unconsumed Draining lease in timed_out_arm
    let lease_in = b.fresh_lease();
    b.push_scoped(&mut root, |scope| Statement::RingSignal {
            scope,
            ring,
            record: i32_const(0),
            lane: i32_const(0),
            epoch: u64_const(1),
            payload_tensors: Vec::new(),
            lease_out: lease_in,
        },
    );
    let r_lease = b.fresh_lease();
    let mut r_body = b.new_block(dom);
    b.push_scoped(&mut r_body, |scope| Statement::RingRetire {
            scope,
            ring,
            lease_in: r_lease,
        },
    );
    let to_lease = b.fresh_lease();
    let to_body = b.new_block(dom); // Missing RingDrain!
    let c_lease = b.fresh_lease();
    let mut c_body = b.new_block(dom);
    b.push_scoped(&mut c_body, |scope| Statement::RingDrain {
            scope,
            ring,
            lease_in: c_lease,
        },
    );
    b.push_scoped(&mut root, |scope| Statement::RingAwait {
            scope,
            ring,
            lease_in,
            timeout_cycles: None,
            ready_arm: RingReadyArm {
                lease_out: r_lease,
                ready_views: Vec::new(),
                body: r_body,
            },
            timed_out_arm: RingDrainingArm {
                lease_out: to_lease,
                body: to_body,
            },
            cancelled_arm: RingDrainingArm {
                lease_out: c_lease,
                body: c_body,
            },
            joins: Vec::new(),
        },
    );

    // 3. Invalid ExactFloorSet target
    let prog = b
        .with_exact_floors(ExactFloorSet {
            whole_entry: false,
            exact_targets: vec![ObservableTarget::MutableParam(99)],
        })
        .build(root, RegionValue::Scalar(i32_const(0), DType::I32));

    let errs = verify_computation(&prog).expect_err("malformed IR must be rejected");
    assert!(errs
        .iter()
        .any(|e| matches!(e, VerifyError::ContractEmptyOutputs { .. })));
    assert!(errs
        .iter()
        .any(|e| matches!(e, VerifyError::UnconsumedDrainingLease { lease, .. } if *lease == to_lease)));
    assert!(errs
        .iter()
        .any(|e| matches!(e, VerifyError::InvalidExactFloorTarget { .. })));
}

#[test]
fn verify_rejects_prune_without_pre_prune_or_uncovered_component() {
    let mut b = ComputationBuilder::new();
    let dom = b.add_work_domain(WorkDomainKind::AssociativeReduce, false);
    let logits = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(4)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let mut root = b.new_block(dom);
    let tok_ax = b.fresh_axis();
    let mut elem = b.new_block(dom);
    let v = b.fresh_val();
    b.push_scoped(&mut elem, |scope| Statement::Load {
            scope,
            dst: v,
            tensor: logits,
            indices: vec![PureExpr::Axis(tok_ax)],
            dtype: DType::F32,
            component: None,
        },
    );
    elem.yields = vec![
        RegionValue::Scalar(PureExpr::Val(v), DType::F32),
        RegionValue::Scalar(PureExpr::Axis(tok_ax), DType::I32),
    ];

    let out_bad = b.fresh_val();
    let out_val = b.fresh_val();
    let out_idx = b.fresh_val();
    b.push_stmt(
        &mut root,
        Statement::Reduce {
            domain: dom,
            iter_domain: IterationDomain::Range {
                axis: tok_ax,
                start: SymExpr::Const(0),
                end: SymExpr::Const(4),
                step: SymExpr::Const(1),
            },
            law: CertifiedLaw::ProductMonoid {
                components: vec![
                    CertifiedLaw::BitOr { dtype: DType::Bool },
                    CertifiedLaw::ArgMax {
                        val_dtype: DType::F32,
                        idx_dtype: DType::I32,
                        tie: TieBreakLaw::LowestIndex,
                        nan: NanPolicy::Ignore,
                    },
                ],
            },
            pre_prune_body: None, // INVALID!
            prune: Some(PruneCert {
                rule: LangPruneRule::GumbelPhiloxUpperBound {
                    max_noise_bits: seismic_lang::program::contract::GumbelNoiseBits::CERTIFIED,
                    incumbent_component: 1,
                    base_value: v,
                    bounded_score: v,
                },
                profile: PrunePrecisionProfile::Ieee754Binary32WithFtz,
                pre_prune_components: vec![], // Component 0 uncovered!
                identity_pruned_components: vec![1],
            }),
            element_body: elem,
            outputs: vec![
                ReduceOutput::Scalar {
                    dst: out_bad,
                    dtype: DType::Bool,
                },
                ReduceOutput::Scalar {
                    dst: out_val,
                    dtype: DType::F32,
                },
                ReduceOutput::Scalar {
                    dst: out_idx,
                    dtype: DType::I32,
                },
            ],
            exact_floor: true,
            precision_target: None,
        },
    );

    let prog = b.build(root, RegionValue::Scalar(i32_const(0), DType::I32));
    let errs = verify_computation(&prog).expect_err("invalid PruneCert must be rejected");
    assert!(
        errs.iter()
            .filter(|e| matches!(e, VerifyError::ReduceInvalidPrune { .. }))
            .count()
            >= 2,
        "expected multiple ReduceInvalidPrune errors, got {errs:?}"
    );
}

// ---------------------------------------------------------------------------
// W1 (`dense_expand`): paired g/u contractions -> shared GLU epilogue + f16 cast
// ---------------------------------------------------------------------------

#[test]
fn witness_w1_dense_expand_paired_contractions_glu_and_f16_cast() {
    let o_dim = 2i64;
    let f_dim = 2i64;
    let h_dim = 4i64;

    let mut b = ComputationBuilder::new().with_precision(PrecisionContract::Exact);
    let par_dom = b.add_work_domain(WorkDomainKind::Parallel, true);
    let con_dom = b.add_work_domain(WorkDomainKind::Contraction, false);

    let x = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(o_dim), SymExpr::Const(h_dim)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let w_gate = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(f_dim), SymExpr::Const(h_dim)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let w_up = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(f_dim), SymExpr::Const(h_dim)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let out = b.add_physical_param(
        registry::dense(DType::F16),
        vec![SymExpr::Const(o_dim), SymExpr::Const(f_dim)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Output,
    );

    let mut root = b.new_block(par_dom);
    let row_ax = b.fresh_axis();
    let col_ax = b.fresh_axis();
    let mut par_body = b.new_block(par_dom);

    let shared_x_transform = Some(InputTransform {
        profile: InputTransformProfile::PreQuantizeActI8Symmetric,
        source_view: x,
        source_version: 0,
        group_size: 4,
    });

    // Contraction 1: g_raw = sum_k x[row, k] * w_gate[col, k]
    let k1 = b.fresh_axis();
    let g_raw = b.fresh_val();
    b.push_stmt(
        &mut par_body,
        Statement::Contract(ContractSpec {
            domain: con_dom,
            batch_axes: Vec::new(),
            m_axes: Vec::new(),
            n_axes: Vec::new(),
            k_axes: vec![ContractAxis {
                axis: k1,
                extent: SymExpr::Const(h_dim),
            }],
            lhs: ContractOperand {
                tensor: x,
                access_map: vec![PureExpr::Axis(row_ax), PureExpr::Axis(k1)],
                use_repr: registry::dense(DType::F32),
                input_transform: shared_x_transform,
                exact_floor: false,
                aux_planes: Vec::new(),
            },
            rhs: ContractOperand {
                tensor: w_gate,
                access_map: vec![PureExpr::Axis(col_ax), PureExpr::Axis(k1)],
                use_repr: registry::dense(DType::F32),
                input_transform: None,
                exact_floor: false,
                aux_planes: Vec::new(),
            },
            accum_dtype: DType::F32,
            outputs: vec![(g_raw, DType::F32)],
            epilogue: None,
            exact_floor: false,
            precision_target: Some(ObservableTarget::result(0)),
        }),
    );

    // Contraction 2: u_raw = sum_k x[row, k] * w_up[col, k]
    let k2 = b.fresh_axis();
    let u_raw = b.fresh_val();
    b.push_stmt(
        &mut par_body,
        Statement::Contract(ContractSpec {
            domain: con_dom,
            batch_axes: Vec::new(),
            m_axes: Vec::new(),
            n_axes: Vec::new(),
            k_axes: vec![ContractAxis {
                axis: k2,
                extent: SymExpr::Const(h_dim),
            }],
            lhs: ContractOperand {
                tensor: x,
                access_map: vec![PureExpr::Axis(row_ax), PureExpr::Axis(k2)],
                use_repr: registry::dense(DType::F32),
                input_transform: shared_x_transform,
                exact_floor: false,
                aux_planes: Vec::new(),
            },
            rhs: ContractOperand {
                tensor: w_up,
                access_map: vec![PureExpr::Axis(col_ax), PureExpr::Axis(k2)],
                use_repr: registry::dense(DType::F32),
                input_transform: None,
                exact_floor: false,
                aux_planes: Vec::new(),
            },
            accum_dtype: DType::F32,
            outputs: vec![(u_raw, DType::F32)],
            epilogue: None,
            exact_floor: false,
            precision_target: Some(ObservableTarget::result(0)),
        }),
    );

    // Shared GLU epilogue with explicit semantic f16 cast boundaries (never elided):
    // g = f32(f16(g_raw)), u = f32(f16(u_raw))
    // silu(g) = g / (1.0 + exp(-g))
    // out[row, col] = f16(silu(g) * u)
    let g_f16 = b.fresh_val();
    b.push_stmt(
        &mut par_body,
        Statement::Let {
            dst: g_f16,
            dtype: DType::F32,
            expr: PureExpr::Cast {
                arg: Box::new(PureExpr::Cast {
                    arg: Box::new(PureExpr::Val(g_raw)),
                    from: DType::F32,
                    to: DType::F16,
                }),
                from: DType::F16,
                to: DType::F32,
            },
        },
    );
    let u_f16 = b.fresh_val();
    b.push_stmt(
        &mut par_body,
        Statement::Let {
            dst: u_f16,
            dtype: DType::F32,
            expr: PureExpr::Cast {
                arg: Box::new(PureExpr::Cast {
                    arg: Box::new(PureExpr::Val(u_raw)),
                    from: DType::F32,
                    to: DType::F16,
                }),
                from: DType::F16,
                to: DType::F32,
            },
        },
    );
    let denom = b.fresh_val();
    b.push_stmt(
        &mut par_body,
        Statement::Let {
            dst: denom,
            dtype: DType::F32,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(f32_const(1.0)),
                rhs: Box::new(PureExpr::Math {
                    op: PureMathOp::Exp,
                    args: vec![PureExpr::Unary {
                        op: UnaryOp::Neg,
                        arg: Box::new(PureExpr::Val(g_f16)),
                        dtype: DType::F32,
                    }],
                    dtype: DType::F32,
                }),
                dtype: DType::F32,
            },
        },
    );
    let silu_g = b.fresh_val();
    b.push_stmt(
        &mut par_body,
        Statement::DivRem {
            dst: silu_g,
            is_rem: false,
            lhs: PureExpr::Val(g_f16),
            rhs: PureExpr::Val(denom),
            dtype: DType::F32,
        },
    );
    let prod = b.fresh_val();
    b.push_stmt(
        &mut par_body,
        Statement::Let {
            dst: prod,
            dtype: DType::F16,
            expr: PureExpr::Cast {
                arg: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Val(silu_g)),
                    rhs: Box::new(PureExpr::Val(u_f16)),
                    dtype: DType::F32,
                }),
                from: DType::F32,
                to: DType::F16,
            },
        },
    );
    b.push_scoped(&mut par_body, |scope| Statement::Store {
            scope,
            tensor: out,
            indices: vec![PureExpr::Axis(row_ax), PureExpr::Axis(col_ax)],
            value: PureExpr::Val(prod),
        },
    );

    b.push_stmt(
        &mut root,
        Statement::ParFor {
            domain: par_dom,
            axes: vec![
                IterationDomain::Range {
                    axis: row_ax,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(o_dim),
                    step: SymExpr::Const(1),
                },
                IterationDomain::Range {
                    axis: col_ax,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(f_dim),
                    step: SymExpr::Const(1),
                },
            ],
            body: par_body,
        },
    );

    let prog = b.build(root, RegionValue::Tensor(out));
    verify_computation(&prog).expect("W1 must verify");

    // Input values chosen so f32 -> f16 rounding is observable (1.0001 != 1.0 in f32, rounds to 1.0 in f16).
    let x_t = InterpTensor::from_f32(vec![2, 4], &[1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0]);
    let wg_t = InterpTensor::from_f32(vec![2, 4], &[1.0001, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0]);
    let wu_t = InterpTensor::from_f32(vec![2, 4], &[2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0]);
    let out_t = InterpTensor::zeros(registry::dense(DType::F16), vec![2, 2]);

    let res = eval_computation(
        &prog,
        &[
            InterpArg::Tensor(x_t),
            InterpArg::Tensor(wg_t),
            InterpArg::Tensor(wu_t),
            InterpArg::Tensor(out_t),
        ],
    );
    let out_tensor = &res.tensors[&out];
    assert_eq!(out_tensor.dtype, DType::F16);
    // Row 0, Col 0: g_f16 = f16(1.0001) = 1.0, u_f16 = 2.0 -> silu(1.0) * 2.0 = 1.4621172 -> f16
    let expected_00 = 1.0f32 / (1.0 + (-1.0f32).exp()) * 2.0;
    let got_00 = match out_tensor.read(&[0, 0]) {
        ReferenceScalar::F16(bits) => {
            let recipe = seismic_lang::reference_math::scalar_recipe(
                seismic_lang::reference_math::ScalarOp::Cast(DType::F32),
                &[DType::F16],
            );
            match seismic_lang::reference_math::evaluate(&recipe, &[ReferenceScalar::F16(bits)])
                .unwrap()
            {
                ReferenceScalar::F32(b) => f32::from_bits(b),
                _ => unreachable!(),
            }
        }
        other => panic!("expected F16, got {other:?}"),
    };
    assert!((got_00 - expected_00).abs() < 2e-3, "got={got_00}, expected={expected_00}");
    // Row 0, Col 1: g = 0.0 -> silu(0.0) * 0.0 = 0.0
    assert_eq!(out_tensor.read(&[0, 1]), ReferenceScalar::F16(0));
}

// ---------------------------------------------------------------------------
// W2 (`attention_k8v4`): empty span (ok=false -> 0.0), all-NaN logits,
//     multi-span Chained + softmax_sink
// ---------------------------------------------------------------------------

fn build_w2_attention(nan_policy: NanPolicy, with_sink: bool) -> (super::Computation, crate::TensorId, crate::TensorId) {
    let mut b = ComputationBuilder::new().with_precision(PrecisionContract::Exact);
    let red_dom = b.add_work_domain(WorkDomainKind::AssociativeReduce, true);

    // Each visible range is one word, matching a tensor of Range<N>.
    let visible = b.add_physical_param(
        registry::dense(DType::U64),
        vec![SymExpr::Const(2)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let fresh_lo = b.add_scalar_param(DType::I32);
    let fresh_hi = b.add_scalar_param(DType::I32);
    let hist_logits = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(6)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let fresh_logits = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(4)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let v_table = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(6), SymExpr::Const(2)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let sink_val = b.add_scalar_param(DType::F32);
    let out = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(2)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Output,
    );

    let mut root = b.new_block(red_dom);
    let span_ax = b.fresh_axis();
    let fresh_ax = b.fresh_axis();
    let ord_ax = b.fresh_axis();
    let elem_ax = b.fresh_axis();
    let src_tag = b.fresh_val();

    let mut elem_body = b.new_block(red_dom);
    let is_hist = b.fresh_val();
    b.push_stmt(
        &mut elem_body,
        Statement::Let {
            dst: is_hist,
            dtype: DType::Bool,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Eq,
                lhs: Box::new(PureExpr::Val(src_tag)),
                rhs: Box::new(PureExpr::Const(IterationDomain::source_tag(0))),
                dtype: DType::Bool,
            },
        },
    );
    let logit_join = b.fresh_val();
    let mut then_b = b.new_block(red_dom);
    let l_hist = b.fresh_val();
    b.push_scoped(&mut then_b, |scope| Statement::Load {
            scope,
            dst: l_hist,
            tensor: hist_logits,
            indices: vec![PureExpr::Axis(elem_ax)],
            dtype: DType::F32,
            component: None,
        },
    );
    let mut else_b = b.new_block(red_dom);
    let l_fresh = b.fresh_val();
    b.push_scoped(&mut else_b, |scope| Statement::Load {
            scope,
            dst: l_fresh,
            tensor: fresh_logits,
            indices: vec![PureExpr::Axis(elem_ax)],
            dtype: DType::F32,
            component: None,
        },
    );
    b.push_stmt(
        &mut elem_body,
        Statement::If {
            cond: PureExpr::Val(is_hist),
            then_block: then_b,
            else_block: else_b,
            joins: vec![(
                RegionParam::Scalar(logit_join, DType::F32),
                RegionValue::Scalar(PureExpr::Val(l_hist), DType::F32),
                RegionValue::Scalar(PureExpr::Val(l_fresh), DType::F32),
            )],
        },
    );
    elem_body.yields = vec![RegionValue::Scalar(PureExpr::Val(logit_join), DType::F32)];

    let acc_t = b.add_physical_view_decl(
        registry::dense(DType::F32),
        vec![SymExpr::Const(2)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Scratch,
    );
    let m_out = b.fresh_val();
    let l_out = b.fresh_val();
    let ok_out = b.fresh_val();

    b.push_stmt(
        &mut root,
        Statement::Reduce {
            domain: red_dom,
            iter_domain: IterationDomain::Chained {
                ordinal_axis: ord_ax,
                elem_axis: elem_ax,
                source_tag_val: src_tag,
                segments: vec![
                    IterationDomain::SpanList {
                        axis: span_ax,
                        ranges_tensor: visible,
                        outer_indices: Vec::new(),
                        span_count: SymExpr::Const(2),
                    },
                    IterationDomain::RaggedRange {
                        axis: fresh_ax,
                        start: PureExpr::Val(fresh_lo),
                        end: PureExpr::Val(fresh_hi),
                    },
                ],
            },
            law: CertifiedLaw::OnlineSoftmaxMerge {
                pivot_dtype: DType::F32,
                accum_dtype: DType::F32,
                homomorphism: SoftmaxHomomorphism::Exp,
                value_extents: vec![SymExpr::Const(2)],
                pv_value_map: Some(PvContractDesc {
                    history_kv: None,
                    value_tensor: v_table,
                    aux_planes: Vec::new(),
                    value_access_map: vec![PureExpr::Axis(elem_ax)],
                    head_dim: SymExpr::Const(2),
                }),
                summary_maps: vec![
                    SoftmaxSummaryKind::MaxScore,
                    SoftmaxSummaryKind::SumExp,
                    SoftmaxSummaryKind::ValidBit,
                ],
                sink: with_sink.then_some(PureExpr::Val(sink_val)),
                nan: nan_policy,
            },
            pre_prune_body: None,
            prune: None,
            element_body: elem_body,
            outputs: vec![
                ReduceOutput::Tensor {
                    dst: acc_t,
                    view: dummy_view_type(DType::F32, 2),
                },
                ReduceOutput::Scalar {
                    dst: m_out,
                    dtype: DType::F32,
                },
                ReduceOutput::Scalar {
                    dst: l_out,
                    dtype: DType::F32,
                },
                ReduceOutput::Scalar {
                    dst: ok_out,
                    dtype: DType::Bool,
                },
            ],
            exact_floor: true,
            precision_target: None,
        },
    );

    // Normalize: if ok { acc[c] / l } else { 0.0 }
    let c_ax = b.fresh_axis();
    let mut norm_body = b.new_block(red_dom);
    let a_c = b.fresh_val();
    b.push_scoped(&mut norm_body, |scope| Statement::Load {
            scope,
            dst: a_c,
            tensor: acc_t,
            indices: vec![PureExpr::Axis(c_ax)],
            dtype: DType::F32,
            component: None,
        },
    );
    let mut then_norm = b.new_block(red_dom);
    let quot = b.fresh_val();
    b.push_stmt(
        &mut then_norm,
        Statement::DivRem {
            dst: quot,
            is_rem: false,
            lhs: PureExpr::Val(a_c),
            rhs: PureExpr::Val(l_out),
            dtype: DType::F32,
        },
    );
    b.push_scoped(&mut then_norm, |scope| Statement::Store {
            scope,
            tensor: out,
            indices: vec![PureExpr::Axis(c_ax)],
            value: PureExpr::Val(quot),
        },
    );
    let mut else_norm = b.new_block(red_dom);
    b.push_scoped(&mut else_norm, |scope| Statement::Store {
            scope,
            tensor: out,
            indices: vec![PureExpr::Axis(c_ax)],
            value: f32_const(0.0),
        },
    );
    b.push_stmt(
        &mut norm_body,
        Statement::If {
            cond: PureExpr::Val(ok_out),
            then_block: then_norm,
            else_block: else_norm,
            joins: Vec::new(),
        },
    );
    b.push_stmt(
        &mut root,
        Statement::SeqFor {
            domain: red_dom,
            axes: vec![IterationDomain::Range {
                axis: c_ax,
                start: SymExpr::Const(0),
                end: SymExpr::Const(2),
                step: SymExpr::Const(1),
            }],
            body: norm_body,
        },
    );

    let prog = b.build(root, RegionValue::Scalar(PureExpr::Val(ok_out), DType::Bool));
    verify_computation(&prog).expect("W2 must verify");
    (prog, out, acc_t)
}

#[test]
fn witness_w2_attention_empty_span_all_nan_and_chained_with_sink() {
    let visible = |spans: [(u32, u32); 2]| {
        InterpTensor::from_scalars(
            registry::dense(DType::U64),
            vec![2],
            spans.into_iter()
                .map(|(lo, hi)| ReferenceScalar::U64(u64::from(lo) | (u64::from(hi) << 32)))
                .collect(),
        )
    };
    let v_t = InterpTensor::from_f32(
        vec![6, 2],
        &[
            1.0, 2.0, // idx 0
            3.0, 4.0, // idx 1
            5.0, 6.0, // idx 2
            7.0, 8.0, // idx 3
            9.0, 10.0, // idx 4
            11.0, 12.0, // idx 5
        ],
    );

    // Case A: Empty span (visible = [(0,0), (0,0)], fresh = 0..0) -> ok=false -> exact 0.0!
    let (prog_empty, out_id, _) = build_w2_attention(NanPolicy::Propagate, true);
    let res_empty = eval_computation(
        &prog_empty,
        &[
            InterpArg::Tensor(visible([(0, 0), (0, 0)])),
            InterpArg::Scalar(ReferenceScalar::I32(0)),
            InterpArg::Scalar(ReferenceScalar::I32(0)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![6], &[0.0; 6])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![4], &[0.0; 4])),
            InterpArg::Tensor(v_t.clone()),
            InterpArg::Scalar(ReferenceScalar::F32(1.0f32.to_bits())),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[99.0, 99.0])),
        ],
    );
    assert_eq!(res_empty.result, InterpValue::Scalar(ReferenceScalar::Bool(false)));
    assert_eq!(f32_data(&res_empty.tensors[&out_id]), vec![0.0, 0.0]);

    // Case B: All-NaN logits under NanPolicy::Propagate -> NaN preserved!
    let (prog_nan, out_nan, _) = build_w2_attention(NanPolicy::Propagate, false);
    let res_nan = eval_computation(
        &prog_nan,
        &[
            InterpArg::Tensor(visible([(0, 2), (0, 0)])),
            InterpArg::Scalar(ReferenceScalar::I32(0)),
            InterpArg::Scalar(ReferenceScalar::I32(0)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![6], &[f32::NAN; 6])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![4], &[f32::NAN; 4])),
            InterpArg::Tensor(v_t.clone()),
            InterpArg::Scalar(ReferenceScalar::F32(0.0f32.to_bits())),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[0.0, 0.0])),
        ],
    );
    let nan_out = f32_data(&res_nan.tensors[&out_nan]);
    assert!(nan_out[0].is_nan() && nan_out[1].is_nan());

    // Case C: Multi-span Chained (hist [0..2] + [4..5] + fresh [0..1]) + softmax_sink = 2.0
    let (prog_chain, out_chain, _) = build_w2_attention(NanPolicy::Propagate, true);
    let hist_l = [1.0f32, 2.0, 0.0, 0.0, 0.5, 0.0];
    let fresh_l = [1.5f32, 0.0, 0.0, 0.0];
    let sink = 2.0f32;
    let res_chain = eval_computation(
        &prog_chain,
        &[
            InterpArg::Tensor(visible([(0, 2), (4, 5)])),
            InterpArg::Scalar(ReferenceScalar::I32(0)),
            InterpArg::Scalar(ReferenceScalar::I32(1)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![6], &hist_l)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![4], &fresh_l)),
            InterpArg::Tensor(v_t),
            InterpArg::Scalar(ReferenceScalar::F32(sink.to_bits())),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[0.0, 0.0])),
        ],
    );
    assert_eq!(res_chain.result, InterpValue::Scalar(ReferenceScalar::Bool(true)));
    // Hand reference:
    // elements: (logit=1.0, v=[1,2]), (logit=2.0, v=[3,4]), (logit=0.5, v=[9,10]), (logit=1.5, v=[1,2]), sink=2.0
    let m = 2.0f32;
    let w0 = (1.0 - m).exp();
    let w1 = (2.0 - m).exp();
    let w4 = (0.5 - m).exp();
    let wf = (1.5 - m).exp();
    let ws = (sink - m).exp();
    let denom = w0 + w1 + w4 + wf + ws;
    let exp0 = (w0 * 1.0 + w1 * 3.0 + w4 * 9.0 + wf * 1.0) / denom;
    let exp1 = (w0 * 2.0 + w1 * 4.0 + w4 * 10.0 + wf * 2.0) / denom;
    let got = f32_data(&res_chain.tensors[&out_chain]);
    assert!((got[0] - exp0).abs() < 1e-5, "got={} exp={}", got[0], exp0);
    assert!((got[1] - exp1).abs() < 1e-5, "got={} exp={}", got[1], exp1);
}

// ---------------------------------------------------------------------------
// W3 (`gated_delta`): HouseholderDelta prefix + sequential tape suffix + checkpoint
// ---------------------------------------------------------------------------

#[test]
fn indexed_rank_one_replay_reads_selected_plane_even_without_steps() {
    for (steps, expected) in [(0, [2., 4., 6., 8.]), (1, [7., -1., 13., -1.])] {
        let mut b = ComputationBuilder::new().with_precision(PrecisionContract::Exact);
        let domain = b.add_work_domain(WorkDomainKind::SequentialCarry, true);
        let mut input = |dims: &[i64]| b.add_physical_param(
            registry::dense(DType::F32), dims.iter().copied().map(SymExpr::Const).collect(),
            StorageAccess::DeviceRead, TensorRole::Input,
        );
        let seed = input(&[2, 1, 2, 2]);
        let k = input(&[1, 2]);
        let innovation = input(&[1, 2]);
        let decay = input(&[1]);
        let result = b.add_physical_param(
            registry::dense(DType::F32), vec![SymExpr::Const(2); 2],
            StorageAccess::DeviceReadWrite, TensorRole::Output,
        );
        let mut body = b.new_block(domain);
        let axis = b.fresh_axis();
        let index = |n| RegionValue::Scalar(PureExpr::Const(ReferenceScalar::U32(n)), DType::U32);
        b.push_stmt(&mut body, Statement::Scan {
            domain,
            iter_domain: IterationDomain::Range {
                axis, start: SymExpr::Const(0), end: SymExpr::Const(steps), step: SymExpr::Const(1),
            },
            law: RecurrenceLaw::Rank1Affine {
                key_dim: SymExpr::Const(2), value_dim: SymExpr::Const(2),
                state_dtype: DType::F32, per_channel_decay: false,
                q: k, k, v: innovation, decay, beta: decay,
            },
            segment_reset: None,
            state_in: vec![RegionValue::Tensor(seed), index(1), index(0)],
            state_out: vec![RegionParam::Tensor(result)],
            tape_outputs: vec![],
            checkpoints: vec![],
            exact_floor: true,
            state_precision_target: None,
        });
        let program = b.build(body, RegionValue::Tensor(result));
        verify_computation(&program).unwrap();
        let args = [
            InterpArg::Tensor(InterpTensor::from_f32(vec![2, 1, 2, 2], &[99., 99., 99., 99., 2., 4., 6., 8.])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![1, 2], &[2., -1.])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![1, 2], &[3., 5.])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[0.5])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2, 2], &[0.; 4])),
        ];
        let direct = eval_computation(&program, &args);
        let lowered = super::to_loop_ir::lower_computation_to_loop_ir(&program).unwrap();
        let actual = crate::interp::eval_program(&lowered, &args);
        assert_eq!(f32_data(&direct.tensors[&result]), expected);
        assert_eq!(f32_data(&actual.tensors[result.0 as usize]), expected);
    }
}

#[test]
fn witness_w3_gated_delta_prefix_suffix_tape_and_checkpoint() {
    let mut b = ComputationBuilder::new().with_precision(PrecisionContract::Exact);
    let scan_dom = b.add_work_domain(WorkDomainKind::SequentialCarry, true);

    let q = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(3), SymExpr::Const(2)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let k = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(3), SymExpr::Const(2)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let v = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(3), SymExpr::Const(2)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let gamma = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(3)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let beta = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(3)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let state_init = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(2), SymExpr::Const(2)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let state_pub = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(2), SymExpr::Const(2)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Output,
    );
    let state_final = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(2), SymExpr::Const(2)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Output,
    );
    let y_tape = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(3), SymExpr::Const(2)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Output,
    );
    let u_tape = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(3), SymExpr::Const(2)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Output,
    );
    let cp_tensor = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(2), SymExpr::Const(2)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Output,
    );

    let mut root = b.new_block(scan_dom);
    let prefix_ax = b.fresh_axis();
    let suffix_ax = b.fresh_axis();

    // Prefix scan: t in 0..2 -> writes state_pub & checkpoint(0) & y_tape[0..2]
    b.push_stmt(
        &mut root,
        Statement::Scan {
            domain: scan_dom,
            iter_domain: IterationDomain::Range {
                axis: prefix_ax,
                start: SymExpr::Const(0),
                end: SymExpr::Const(2),
                step: SymExpr::Const(1),
            },
            law: RecurrenceLaw::Rank1Affine {
                key_dim: SymExpr::Const(2),
                value_dim: SymExpr::Const(2),
                state_dtype: DType::F32,
                per_channel_decay: false,
                q,
                k,
                v,
                decay: gamma,
                beta,
            },
            segment_reset: None,
            state_in: vec![RegionValue::Tensor(state_init)],
            state_out: vec![RegionParam::Tensor(state_pub)],
            tape_outputs: vec![TapeOutputDesc {
                tensor: y_tape,
                indices: vec![PureExpr::Axis(prefix_ax)],
                dtype: DType::F32,
                precision_target: None,
            }],
            checkpoints: vec![CheckpointDesc {
                tensor: cp_tensor,
                stride_steps: None,
                target: ObservableTarget::Checkpoint(0),
            }],
            exact_floor: false,
            state_precision_target: None,
        },
    );

    // Suffix scan: t in 2..3 initialized from state_pub -> writes y_tape[2] & u_tape[2] & state_final
    b.push_stmt(
        &mut root,
        Statement::Scan {
            domain: scan_dom,
            iter_domain: IterationDomain::Range {
                axis: suffix_ax,
                start: SymExpr::Const(2),
                end: SymExpr::Const(3),
                step: SymExpr::Const(1),
            },
            law: RecurrenceLaw::Rank1Affine {
                key_dim: SymExpr::Const(2),
                value_dim: SymExpr::Const(2),
                state_dtype: DType::F32,
                per_channel_decay: false,
                q,
                k,
                v,
                decay: gamma,
                beta,
            },
            segment_reset: None,
            state_in: vec![RegionValue::Tensor(state_pub)],
            state_out: vec![RegionParam::Tensor(state_final)],
            tape_outputs: vec![
                TapeOutputDesc {
                    tensor: y_tape,
                    indices: vec![PureExpr::Axis(suffix_ax)],
                    dtype: DType::F32,
                    precision_target: None,
                },
                TapeOutputDesc {
                    tensor: u_tape,
                    indices: vec![PureExpr::Axis(suffix_ax)],
                    dtype: DType::F32,
                    precision_target: None,
                },
            ],
            checkpoints: Vec::new(),
            exact_floor: true,
            state_precision_target: None,
        },
    );

    let prog = b
        .with_exact_floors(ExactFloorSet {
            whole_entry: false,
            exact_targets: vec![ObservableTarget::Checkpoint(0)],
        })
        .build(root, RegionValue::Tensor(state_final));
    verify_computation(&prog).expect("W3 must verify");

    let q_t = InterpTensor::from_f32(vec![3, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let k_t = InterpTensor::from_f32(vec![3, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0]);
    let v_t = InterpTensor::from_f32(vec![3, 2], &[2.0, 4.0, 6.0, 8.0, 10.0, 12.0]);
    let g_t = InterpTensor::from_f32(vec![3], &[0.5, 0.5, 1.0]);
    let b_t = InterpTensor::from_f32(vec![3], &[1.0, 1.0, 0.5]);
    let s0_t = InterpTensor::from_f32(vec![2, 2], &[0.0, 0.0, 0.0, 0.0]);

    let res = eval_computation(
        &prog,
        &[
            InterpArg::Tensor(q_t),
            InterpArg::Tensor(k_t),
            InterpArg::Tensor(v_t),
            InterpArg::Tensor(g_t),
            InterpArg::Tensor(b_t),
            InterpArg::Tensor(s0_t),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2, 2], &[0.0; 4])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2, 2], &[0.0; 4])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![3, 2], &[0.0; 6])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![3, 2], &[0.0; 6])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2, 2], &[0.0; 4])),
        ],
    );

    // Step 0: S0=0, k=[1,0], v=[2,4], g=0.5, b=1 -> u=[2,4], S1=[[2,0],[4,0]], y0=S1*q0=[2,4]
    // Step 1: g=0.5, k=[0,1], v=[6,8], b=1 -> g*S1=[[1,0],[2,0]], sk=[0,0], u=[6,8], S2=[[1,6],[2,8]], y1=S2*[0,1]=[6,8]
    assert_eq!(f32_data(&res.tensors[&state_pub]), vec![1.0, 6.0, 2.0, 8.0]);
    assert_eq!(f32_data(&res.tensors[&cp_tensor]), vec![1.0, 6.0, 2.0, 8.0]);
    // Step 2: g=1.0, k=[1,0], v=[10,12], b=0.5 -> sk=[1,2], u=[4.5, 5.0], S3=[[5.5,6],[7,8]], y2=[11.5, 15.0]
    assert_eq!(f32_data(&res.tensors[&state_final]), vec![5.5, 6.0, 7.0, 8.0]);
    assert_eq!(
        f32_data(&res.tensors[&y_tape]),
        vec![2.0, 4.0, 6.0, 8.0, 11.5, 15.0]
    );
    assert_eq!(
        f32_data(&res.tensors[&u_tape]),
        vec![0.0, 0.0, 0.0, 0.0, 4.5, 5.0]
    );
}

// ---------------------------------------------------------------------------
// W4 (`routed_round`): RingStream + RingPeek (complete=true,followed=false vs
//     followed=true) + TimedOut -> RingDrain (one lease) + ReduceByIndex
// ---------------------------------------------------------------------------

#[test]
fn witness_w4_routed_round_stream_peek_and_timeout_drain() {
    let mut b = ComputationBuilder::new()
        .with_precision(PrecisionContract::Exact)
        .with_exact_floors(ExactFloorSet {
            whole_entry: true,
            exact_targets: Vec::new(),
        });
    let dom = b.add_work_domain(WorkDomainKind::StraightLine, true);
    let ring = b.add_ring(dummy_ring_type());

    let record_p = b.add_scalar_param(DType::I32);
    let epoch_p = b.add_scalar_param(DType::U64);
    let dst_buf = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(2)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Output,
    );
    let routes = b.add_physical_param(
        registry::dense(DType::I32),
        vec![SymExpr::Const(4)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let flags = b.add_physical_param(
        registry::dense(DType::U32),
        vec![SymExpr::Const(4)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Output,
    );

    let mut root = b.new_block(dom);

    // 1. ReduceByIndex counting routed experts into `flags` (skips -1 absent)
    let r_ax = b.fresh_axis();
    let mut rbi_body = b.new_block(dom);
    let e_val = b.fresh_val();
    b.push_scoped(&mut rbi_body, |scope| Statement::Load {
            scope,
            dst: e_val,
            tensor: routes,
            indices: vec![PureExpr::Axis(r_ax)],
            dtype: DType::I32,
            component: None,
        },
    );
    let valid_e = b.fresh_val();
    b.push_stmt(
        &mut rbi_body,
        Statement::Let {
            dst: valid_e,
            dtype: DType::Bool,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Ge,
                lhs: Box::new(PureExpr::Val(e_val)),
                rhs: Box::new(i32_const(0)),
                dtype: DType::Bool,
            },
        },
    );
    rbi_body.yields = vec![
        RegionValue::Scalar(PureExpr::Val(valid_e), DType::Bool),
        RegionValue::Scalar(PureExpr::Val(e_val), DType::I32),
        RegionValue::Scalar(PureExpr::Const(ReferenceScalar::U32(1)), DType::U32),
    ];
    b.push_stmt(
        &mut root,
        Statement::ReduceByIndex {
            domain: dom,
            iter_domain: IterationDomain::Range {
                axis: r_ax,
                start: SymExpr::Const(0),
                end: SymExpr::Const(4),
                step: SymExpr::Const(1),
            },
            op: ScatterMonoidOp::Add,
            dst: flags,
            dtype: DType::U32,
            index_certified_unique: false,
            body: rbi_body,
        },
    );

    // 2. Nonblocking RingPeek (MemoryEffect::AcquireRead!)
    let peek_val = b.fresh_val();
    let peek_stmt = Statement::RingPeek {
        scope: root.scope,
        ring,
        record: PureExpr::Val(record_p),
        lane: i32_const(0),
        epoch: PureExpr::Val(epoch_p),
        status_out: peek_val,
    };
    assert_eq!(peek_stmt.side_effect(), MemoryEffect::AcquireRead);
    b.push_stmt(&mut root, peek_stmt);

    // 3. Signal + RingStream + exhaustive Ready / TimedOut / Cancelled
    let ticket = b.fresh_lease();
    b.push_scoped(&mut root, |scope| Statement::RingSignal {
            scope,
            ring,
            record: PureExpr::Val(record_p),
            lane: i32_const(0),
            epoch: PureExpr::Val(epoch_p),
            payload_tensors: Vec::new(),
            lease_out: ticket,
        },
    );

    let item_ax = b.fresh_axis();
    let item_view = b.fresh_tensor();
    let mut item_body = b.new_block(dom);
    let iv = b.fresh_val();
    b.push_scoped(&mut item_body, |scope| Statement::Load {
            scope,
            dst: iv,
            tensor: item_view,
            indices: vec![i32_const(0)],
            dtype: DType::F32,
            component: None,
        },
    );
    b.push_scoped(&mut item_body, |scope| Statement::Store {
            scope,
            tensor: dst_buf,
            indices: vec![PureExpr::Axis(item_ax)],
            value: PureExpr::Val(iv),
        },
    );

    let ready_lease = b.fresh_lease();
    let ready_view = b.fresh_tensor();
    let mut ready_body = b.new_block(dom);
    b.push_scoped(&mut ready_body, |scope| Statement::RingRetire {
            scope,
            ring,
            lease_in: ready_lease,
        },
    );

    let to_lease = b.fresh_lease();
    let mut to_body = b.new_block(dom);
    b.push_scoped(&mut to_body, |scope| Statement::RingDrain {
            scope,
            ring,
            lease_in: to_lease,
        },
    );

    let cancel_lease = b.fresh_lease();
    let mut cancel_body = b.new_block(dom);
    b.push_scoped(&mut cancel_body, |scope| Statement::RingDrain {
            scope,
            ring,
            lease_in: cancel_lease,
        },
    );

    let outcome_code = b.fresh_val();
    b.push_scoped(&mut root, |scope| Statement::RingStream {
        domain: dom,
        scope,
            ring,
            lease_in: ticket,
            item_axis: item_ax,
            item_count: SymExpr::Const(2),
            item_views: vec![item_view],
            item_body,
            ready_arm: RingReadyArm {
                lease_out: ready_lease,
                ready_views: vec![ready_view],
                body: ready_body,
            },
            timed_out_arm: RingDrainingArm {
                lease_out: to_lease,
                body: to_body,
            },
            cancelled_arm: RingDrainingArm {
                lease_out: cancel_lease,
                body: cancel_body,
            },
            joins: vec![(
                RegionParam::Scalar(outcome_code, DType::I32),
                RegionValue::Scalar(i32_const(1), DType::I32),
                RegionValue::Scalar(i32_const(2), DType::I32),
                RegionValue::Scalar(i32_const(3), DType::I32),
            )],
        },
    );

    let prog = b.build(
        root,
        RegionValue::Tuple(vec![
            RegionValue::Scalar(PureExpr::Val(peek_val), DType::U64),
            RegionValue::Scalar(PureExpr::Val(outcome_code), DType::I32),
        ]),
    );
    verify_computation(&prog).expect("W4 must verify");

    // Scenario 1: Ready with complete=true, followed=false (final window!)
    let mut rings = MockRingState::new();
    rings.insert(
        ring,
        0,
        10,
        MockRingOutcome::Ready {
            items: vec![
                vec![InterpTensor::from_f32(vec![1], &[42.0])],
                vec![InterpTensor::from_f32(vec![1], &[99.0])],
            ],
            ready_views: vec![InterpTensor::from_f32(vec![1], &[7.0])],
            staged: 2,
            followed: false,
            complete: true,
        },
    );
    // Scenario 2: Ready with complete=true, followed=true (non-final window!)
    rings.insert(
        ring,
        1,
        10,
        MockRingOutcome::Ready {
            items: vec![vec![InterpTensor::from_f32(vec![1], &[11.0])]],
            ready_views: vec![InterpTensor::from_f32(vec![1], &[8.0])],
            staged: 1,
            followed: true,
            complete: true,
        },
    );
    // Scenario 3: TimedOut on record 2, epoch 11 -> drains ONLY (ring, 2, 11)
    rings.insert(
        ring,
        2,
        11,
        MockRingOutcome::TimedOut {
            items_before_timeout: vec![vec![InterpTensor::from_f32(vec![1], &[5.0])]],
        },
    );

    let r1 = eval_computation_with_rings(
        &prog,
        &[
            InterpArg::Scalar(ReferenceScalar::I32(0)),
            InterpArg::Scalar(ReferenceScalar::U64(10)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[0.0, 0.0])),
            InterpArg::Tensor(InterpTensor::from_i32(vec![4], &[1, -1, 1, 3])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![4], &[0, 0, 0, 0])),
        ],
        &mut rings,
    );
    assert_eq!(u32_data(&r1.tensors[&flags]), vec![0, 2, 0, 1]);
    assert_eq!(f32_data(&r1.tensors[&dst_buf]), vec![42.0, 99.0]);
    if let InterpValue::Tuple(items) = &r1.result {
        let peek_word = match items[0] {
            InterpValue::Scalar(ReferenceScalar::U64(w)) => w,
            _ => panic!("expected U64 peek word"),
        };
        assert_eq!(
            decode_peek_status(peek_word),
            PeekStatus::Answered {
                staged: 2,
                followed: false
            }
        );
        assert_eq!(items[1], InterpValue::Scalar(ReferenceScalar::I32(1)));
    }
    // Confirm `ready_view` is NOT present in post-execution tensors (strictly scoped to Ready arm).
    assert!(!r1.tensors.contains_key(&ready_view));

    let r2 = eval_computation_with_rings(
        &prog,
        &[
            InterpArg::Scalar(ReferenceScalar::I32(1)),
            InterpArg::Scalar(ReferenceScalar::U64(10)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[0.0, 0.0])),
            InterpArg::Tensor(InterpTensor::from_i32(vec![4], &[0, 0, 0, 0])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![4], &[0, 0, 0, 0])),
        ],
        &mut rings,
    );
    if let InterpValue::Tuple(items) = &r2.result {
        let peek_word = match items[0] {
            InterpValue::Scalar(ReferenceScalar::U64(w)) => w,
            _ => panic!("expected U64 peek word"),
        };
        assert_eq!(
            decode_peek_status(peek_word),
            PeekStatus::Answered {
                staged: 1,
                followed: true
            }
        );
    }

    let r3 = eval_computation_with_rings(
        &prog,
        &[
            InterpArg::Scalar(ReferenceScalar::I32(2)),
            InterpArg::Scalar(ReferenceScalar::U64(11)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[0.0, 0.0])),
            InterpArg::Tensor(InterpTensor::from_i32(vec![4], &[0, 0, 0, 0])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![4], &[0, 0, 0, 0])),
        ],
        &mut rings,
    );
    if let InterpValue::Tuple(items) = &r3.result {
        let peek_word = match items[0] {
            InterpValue::Scalar(ReferenceScalar::U64(w)) => w,
            _ => panic!("expected U64 peek word"),
        };
        assert_eq!(decode_peek_status(peek_word), PeekStatus::Failed);
        assert_eq!(items[1], InterpValue::Scalar(ReferenceScalar::I32(2)));
    }
    // Only the timed-out `(ring, 2, 11)` lease was drained; records 0 and 1 were retired!
    assert_eq!(
        rings.drained,
        vec![MockRingKey {
            ring,
            record: 2,
            epoch: 11
        }]
    );
    assert_eq!(rings.retired.len(), 2);
}

// ---------------------------------------------------------------------------
// W5 (`draft_top_k` + `sample_rows`):
//   - TopK with all-NaN, mixed -0.0/+0.0, and -inf + sparse valid
//   - ProductMonoid (bad: BitOr, best: ArgMaxTieLowest) + pre_prune_body + GumbelPhiloxUpperBound
// ---------------------------------------------------------------------------

fn topk_witness(k: u32, v: i64) -> (super::Computation, crate::TensorId, crate::TensorId) {
    let mut b = ComputationBuilder::new()
        .with_precision(PrecisionContract::Exact)
        .with_exact_floors(ExactFloorSet {
            whole_entry: true,
            exact_targets: Vec::new(),
        });
    let red_dom = b.add_work_domain(WorkDomainKind::AssociativeReduce, true);

    let logits = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(v)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let out_vals = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(k as i64)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Output,
    );
    let out_idxs = b.add_physical_param(
        registry::dense(DType::I32),
        vec![SymExpr::Const(k as i64)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Output,
    );

    let mut root = b.new_block(red_dom);
    let tok_ax = b.fresh_axis();
    let mut elem = b.new_block(red_dom);
    let lv = b.fresh_val();
    b.push_scoped(&mut elem, |scope| Statement::Load {
            scope,
            dst: lv,
            tensor: logits,
            indices: vec![PureExpr::Axis(tok_ax)],
            dtype: DType::F32,
            component: None,
        },
    );
    elem.yields = vec![
        RegionValue::Scalar(PureExpr::Val(lv), DType::F32),
        RegionValue::Scalar(PureExpr::Axis(tok_ax), DType::I32),
    ];

    b.push_stmt(
        &mut root,
        Statement::Reduce {
            domain: red_dom,
            iter_domain: IterationDomain::Range {
                axis: tok_ax,
                start: SymExpr::Const(0),
                end: SymExpr::Const(v),
                step: SymExpr::Const(1),
            },
            law: CertifiedLaw::TopK {
                k,
                val_dtype: DType::F32,
                idx_dtype: DType::I32,
                tie: TieBreakLaw::LowestIndex,
                nan: NanPolicy::Ignore,
            },
            pre_prune_body: None,
            prune: None,
            element_body: elem,
            outputs: vec![
                ReduceOutput::Tensor {
                    dst: out_vals,
                    view: dummy_view_type(DType::F32, u64::from(k)),
                },
                ReduceOutput::Tensor {
                    dst: out_idxs,
                    view: dummy_view_type(DType::I32, u64::from(k)),
                },
            ],
            exact_floor: true,
            precision_target: None,
        },
    );

    let prog = b.build(root, RegionValue::Tensor(out_idxs));
    verify_computation(&prog).expect("W5 draft_top_k must verify");

    (prog, out_vals, out_idxs)
}

#[test]
fn topk_lowered_heap_matches_reference_and_has_constant_structure() {
    use super::to_loop_ir::lower_computation_to_loop_ir;
    struct Count(usize);
    impl crate::analysis::IrVisitor for Count {
        fn visit_stmt(&mut self, id: crate::StmtId, stmt: &crate::Stmt) {
            self.0 += 1;
            crate::analysis::walk_stmt(self, id, stmt);
        }
    }
    // Ignore emits one extra NaN eligibility predicate. Compare K
    // specializations under an identical candidate policy.
    let mut shapes = [None, None];
    for k in [1, 2, 3, 4, 7, 16, 2048] {
        let mut scores = vec![f32::NAN, -0., 0., f32::NEG_INFINITY, 4., 4., -1., 2.];
        scores.extend((0..49).map(|n| ((n * 13) % 19) as f32 - 11.));
        let (mut prog, vals, idxs) = topk_witness(k, scores.len() as i64);
        let args = [
            InterpArg::Tensor(InterpTensor::from_f32(vec![scores.len()], &scores)),
            InterpArg::Tensor(InterpTensor::zeros(registry::dense(DType::F32), vec![k as usize])),
            InterpArg::Tensor(InterpTensor::zeros(registry::dense(DType::I32), vec![k as usize])),
        ];
        for law in [TieBreakLaw::LowestIndex, TieBreakLaw::HighestIndex] {
            for policy in [NanPolicy::Ignore, NanPolicy::Propagate] {
                let Statement::Reduce { law: CertifiedLaw::TopK { tie, nan, .. }, .. } =
                    &mut prog.body.stmts[0].1 else { unreachable!() };
                *tie = law;
                *nan = policy;
                let expected = eval_computation(&prog, &args);
                let lowered = lower_computation_to_loop_ir(&prog).unwrap();
                if k > 1 {
                    let mut count = Count(0);
                    crate::analysis::walk_block(&mut count, &lowered.body);
                    let structure = (count.0, lowered.work_domains.len());
                    let shape = &mut shapes[usize::from(policy == NanPolicy::Ignore)];
                    assert_eq!(*shape.get_or_insert(structure), structure);
                }
                let check = |actual: crate::interp::InterpOutcome| {
                    for id in [vals, idxs] {
                        assert_eq!(actual.tensors[id.0 as usize].data, expected.tensors[&id].data,
                            "k={k}, {law:?}, {policy:?}, {id:?}");
                    }
                };
                check(crate::interp::eval_program(&lowered, &args));
                let mut local = prog.clone();
                local.params.truncate(1);
                for view in &mut local.views {
                    let super::ViewDecl::Physical { id, role, .. } = view;
                    if [vals, idxs].contains(id) {
                        *role = TensorRole::Scratch;
                        local.body.local_scratches.push(*id);
                    }
                }
                let lowered = lower_computation_to_loop_ir(&local).unwrap();
                assert_eq!(lowered.tensors.len(), local.views.len());
                check(crate::interp::eval_program(&lowered, &args[..1]));
            }
        }
    }
}

#[test]
fn witness_w5_draft_top_k_edge_cases_all_nan_neg_zero_and_neg_inf() {
    let (prog, out_vals, out_idxs) = topk_witness(3, 6);

    // 1. All-NaN -> all indices -1 (None), all values -inf!
    let r_nan = eval_computation(
        &prog,
        &[
            InterpArg::Tensor(InterpTensor::from_f32(vec![6], &[f32::NAN; 6])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![3], &[0.0; 3])),
            InterpArg::Tensor(InterpTensor::from_i32(vec![3], &[0; 3])),
        ],
    );
    assert_eq!(i32_data(&r_nan.tensors[&out_idxs]), vec![-1, -1, -1]);
    assert_eq!(
        f32_data(&r_nan.tensors[&out_vals]),
        vec![f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY]
    );

    // 2. Mixed -0.0 / +0.0 ties -> canonical +0.0 (0x0000_0000), lowest index wins!
    let r_zero = eval_computation(
        &prog,
        &[
            InterpArg::Tensor(InterpTensor::from_f32(
                vec![6],
                &[-1.0, -0.0, 0.0, -0.0, 0.0, -2.0],
            )),
            InterpArg::Tensor(InterpTensor::from_f32(vec![3], &[0.0; 3])),
            InterpArg::Tensor(InterpTensor::from_i32(vec![3], &[0; 3])),
        ],
    );
    assert_eq!(i32_data(&r_zero.tensors[&out_idxs]), vec![1, 2, 3]);
    let zero_bits: Vec<u32> = r_zero.tensors[&out_vals]
        .data
        .iter()
        .map(|s| s.bits() as u32)
        .collect();
    assert_eq!(zero_bits, vec![0x0000_0000, 0x0000_0000, 0x0000_0000]);

    // 3. -inf & sparse valid (< K non-NaN): -inf populates Some(idx) + -inf, NaN tail yields -1 + -inf!
    let r_inf = eval_computation(
        &prog,
        &[
            InterpArg::Tensor(InterpTensor::from_f32(
                vec![6],
                &[f32::NAN, f32::NEG_INFINITY, f32::NAN, 1.5, f32::NAN, f32::NAN],
            )),
            InterpArg::Tensor(InterpTensor::from_f32(vec![3], &[0.0; 3])),
            InterpArg::Tensor(InterpTensor::from_i32(vec![3], &[0; 3])),
        ],
    );
    assert_eq!(i32_data(&r_inf.tensors[&out_idxs]), vec![3, 1, -1]);
    assert_eq!(
        f32_data(&r_inf.tensors[&out_vals]),
        vec![1.5, f32::NEG_INFINITY, f32::NEG_INFINITY]
    );
}

#[test]
fn gumbel_prune_tracks_the_yielded_base_past_a_decoy() {
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
    let src = r#"
        exact fn sample<dim V>(logits: &[V] f32, enabled: bool, out: &mut [1] bool) {
            let (bad, best) = reduce(
                (bad: Or, best: ArgMaxTieLowest),
                prune_when(GumbelPhiloxUpperBound(16.75f32))
            ) for token in 0..V {
                let decoy = -100.0f32;
                let value = logits[token];
                let is_bad = value != value;
                let item = if !is_bad {
                    let cand = if enabled {
                        gumbel_candidate(value, 1u32, 2u32, token)
                    } else {
                        exact_candidate(value)
                    };
                    Some((cand.bounded_score, token))
                } else { None };
                (is_bad, item)
            };
            out[0] = bad;
        }
    "#;
    let lift = |src: &str| {
        let ast = parse_module(src).unwrap();
        let checked = check_module(src, &ast).unwrap();
        let mono = monomorphize_entry(&checked, "sample", StagedBindings::default(),
            PrecisionContract::Exact).unwrap();
        super::lift_ast::lift_monomorphized_entry(&mono)
    };
    let mut program = lift(src).unwrap().program;
    verify_computation(&program).unwrap();
    let Statement::Reduce { pre_prune_body: Some(pre), prune: Some(cert), .. } =
        program.body.stmts.iter_mut().map(|(_, s)| s)
            .find(|s| matches!(s, Statement::Reduce { .. })).unwrap()
    else { panic!("expected certified reduction") };
    let decoy = pre.stmts.iter().find_map(|(_, s)| match s {
        Statement::Let { dst, dtype: DType::F32, .. } => Some(*dst),
        _ => None,
    }).unwrap();
    let LangPruneRule::GumbelPhiloxUpperBound { base_value, .. } = &mut cert.rule;
    assert_ne!(*base_value, decoy);
    *base_value = decoy;
    assert!(verify_computation(&program).is_err());
    assert!(lift(&src.replace("exact_candidate(value)", "exact_candidate(decoy)")).is_err());
}

#[test]
fn witness_w5_sample_rows_product_monoid_pre_prune_and_gumbel_bound() {
    let v = 5i64;
    let mut b = ComputationBuilder::new()
        .with_precision(PrecisionContract::Exact)
        .with_exact_floors(ExactFloorSet {
            whole_entry: true,
            exact_targets: Vec::new(),
        });
    let red_dom = b.add_work_domain(WorkDomainKind::AssociativeReduce, true);

    let logits = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(v)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let hashes = b.add_physical_param(
        registry::dense(DType::U32),
        vec![SymExpr::Const(v)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );

    let mut root = b.new_block(red_dom);
    let tok_ax = b.fresh_axis();

    // pre_prune_body: loads `value`, checks `is_bad = (value != value) || (value == +inf)`, yields `is_bad`
    let mut pre = b.new_block(red_dom);
    let base_val = b.fresh_val();
    b.push_scoped(&mut pre, |scope| Statement::Load {
            scope,
            dst: base_val,
            tensor: logits,
            indices: vec![PureExpr::Axis(tok_ax)],
            dtype: DType::F32,
            component: None,
        },
    );
    let is_nan = b.fresh_val();
    b.push_stmt(
        &mut pre,
        Statement::Let {
            dst: is_nan,
            dtype: DType::Bool,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Ne,
                lhs: Box::new(PureExpr::Val(base_val)),
                rhs: Box::new(PureExpr::Val(base_val)),
                dtype: DType::Bool,
            },
        },
    );
    let is_pos_inf = b.fresh_val();
    b.push_stmt(
        &mut pre,
        Statement::Let {
            dst: is_pos_inf,
            dtype: DType::Bool,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Eq,
                lhs: Box::new(PureExpr::Val(base_val)),
                rhs: Box::new(f32_const(f32::INFINITY)),
                dtype: DType::Bool,
            },
        },
    );
    let is_bad = b.fresh_val();
    b.push_stmt(
        &mut pre,
        Statement::Let {
            dst: is_bad,
            dtype: DType::Bool,
            expr: PureExpr::Binary {
                op: PureBinaryOp::LogicalOr,
                lhs: Box::new(PureExpr::Val(is_nan)),
                rhs: Box::new(PureExpr::Val(is_pos_inf)),
                dtype: DType::Bool,
            },
        },
    );
    pre.yields = vec![RegionValue::Scalar(PureExpr::Val(is_bad), DType::Bool)];

    // element_body: adds Gumbel noise to base_val (only executed if NOT pruned!)
    let mut elem = b.new_block(red_dom);
    let hash = b.fresh_val();
    b.push_scoped(&mut elem, |scope| Statement::Load {
            scope,
            dst: hash,
            tensor: hashes,
            indices: vec![PureExpr::Axis(tok_ax)],
            dtype: DType::U32,
            component: None,
        },
    );
    let uniform = b.fresh_val();
    b.push_stmt(
        &mut elem,
        Statement::Let {
            dst: uniform,
            dtype: DType::F32,
            expr: super::prune::uniform(PureExpr::Val(hash)),
        },
    );
    let bounded_score = b.fresh_val();
    b.push_stmt(
        &mut elem,
        Statement::Let {
            dst: bounded_score,
            dtype: DType::F32,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Val(base_val)),
                rhs: Box::new(super::prune::gumbel(PureExpr::Val(uniform))),
                dtype: DType::F32,
            },
        },
    );
    let admitted = b.fresh_val();
    b.push_stmt(
        &mut elem,
        Statement::Let {
            dst: admitted,
            dtype: DType::Bool,
            expr: PureExpr::Binary {
                op: PureBinaryOp::LogicalAnd,
                lhs: Box::new(PureExpr::Unary {
                    op: UnaryOp::Not,
                    arg: Box::new(PureExpr::Val(is_bad)),
                    dtype: DType::Bool,
                }),
                rhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Gt,
                    lhs: Box::new(PureExpr::Val(base_val)),
                    rhs: Box::new(f32_const(f32::NEG_INFINITY)),
                    dtype: DType::Bool,
                }),
                dtype: DType::Bool,
            },
        },
    );
    elem.yields = vec![
        RegionValue::Scalar(PureExpr::Val(bounded_score), DType::F32),
        RegionValue::Scalar(PureExpr::Axis(tok_ax), DType::I32),
        RegionValue::Scalar(PureExpr::Val(admitted), DType::Bool),
    ];

    let out_bad = b.fresh_val();
    let out_score = b.fresh_val();
    let out_tok = b.fresh_val();
    let out_has = b.fresh_val();

    b.push_stmt(
        &mut root,
        Statement::Reduce {
            domain: red_dom,
            iter_domain: IterationDomain::Range {
                axis: tok_ax,
                start: SymExpr::Const(0),
                end: SymExpr::Const(v),
                step: SymExpr::Const(1),
            },
            law: CertifiedLaw::ProductMonoid {
                components: vec![
                    CertifiedLaw::BitOr { dtype: DType::Bool },
                    CertifiedLaw::ArgMax {
                        val_dtype: DType::F32,
                        idx_dtype: DType::I32,
                        tie: TieBreakLaw::LowestIndex,
                        nan: NanPolicy::Ignore,
                    },
                ],
            },
            pre_prune_body: Some(pre),
            prune: Some(PruneCert {
                rule: LangPruneRule::GumbelPhiloxUpperBound {
                    max_noise_bits: seismic_lang::program::contract::GumbelNoiseBits::CERTIFIED,
                    incumbent_component: 1,
                    base_value: base_val,
                    bounded_score,
                },
                profile: PrunePrecisionProfile::Ieee754Binary32WithFtz,
                pre_prune_components: vec![0],
                identity_pruned_components: vec![1],
            }),
            element_body: elem,
            outputs: vec![
                ReduceOutput::Scalar {
                    dst: out_bad,
                    dtype: DType::Bool,
                },
                ReduceOutput::Scalar {
                    dst: out_score,
                    dtype: DType::F32,
                },
                ReduceOutput::Scalar {
                    dst: out_tok,
                    dtype: DType::I32,
                },
                ReduceOutput::Scalar {
                    dst: out_has,
                    dtype: DType::Bool,
                },
            ],
            exact_floor: true,
            precision_target: None,
        },
    );

    let prog = b.build(
        root,
        RegionValue::Tuple(vec![
            RegionValue::Scalar(PureExpr::Val(out_bad), DType::Bool),
            RegionValue::Scalar(PureExpr::Val(out_tok), DType::I32),
            RegionValue::Scalar(PureExpr::Val(out_has), DType::Bool),
        ]),
    );
    verify_computation(&prog).expect("W5 sample_rows must verify");

    // Hash 0x90000000 maps to u ≈ 0.5625. Token 0 scores about 20.55,
    // so even the full certified noise cannot rescue tokens 1, 2 or 3.
    let r_ok = eval_computation(
        &prog,
        &[
            InterpArg::Tensor(InterpTensor::from_f32(vec![5], &[20.0, 0.0, -5.0, 1.0, 15.0])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![5], &[0x90000000, 0, 0, 0, 0xff800000])),
        ],
    );
    assert_eq!(r_ok.prune_stats.pre_prune_runs, 5);
    assert_eq!(r_ok.prune_stats.pruned, 3);
    assert_eq!(r_ok.prune_stats.evaluated, 2);
    // Token 4 maps to u ≈ 0.998, scoring about 21.24 and winning.
    assert_eq!(
        r_ok.result,
        InterpValue::Tuple(vec![
            InterpValue::Scalar(ReferenceScalar::Bool(false)),
            InterpValue::Scalar(ReferenceScalar::I32(4)),
            InterpValue::Scalar(ReferenceScalar::Bool(true)),
        ])
    );

    // Case 2: Late NaN at token 4 MUST still set `bad = true` because `pre_prune_body` runs unconditionally!
    let r_nan = eval_computation(
        &prog,
        &[
            InterpArg::Tensor(InterpTensor::from_f32(vec![5], &[20.0, 0.0, 0.0, 0.0, f32::NAN])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![5], &[0x90000000; 5])),
        ],
    );
    assert_eq!(r_nan.prune_stats.pre_prune_runs, 5);
    assert_eq!(
        r_nan.result,
        InterpValue::Tuple(vec![
            InterpValue::Scalar(ReferenceScalar::Bool(true)),
            InterpValue::Scalar(ReferenceScalar::I32(0)),
            InterpValue::Scalar(ReferenceScalar::Bool(true)),
        ])
    );
}

// ---------------------------------------------------------------------------
// W6 (`pool_rows`): SeqFor duplicate destinations (last-writer-wins) +
//     Publish + RATE=2 incomplete group -> zeros
// ---------------------------------------------------------------------------

#[test]
fn witness_w6_pool_rows_seqfor_last_writer_wins_and_incomplete_group_zeros() {
    let m = 3i64;
    let tw = 2i64;
    let tb = 2i64;
    let w = 2i64;

    let mut b = ComputationBuilder::new().with_precision(PrecisionContract::Exact);
    let seq_dom = b.add_work_domain(WorkDomainKind::SequentialCarry, true);
    let par_dom = b.add_work_domain(WorkDomainKind::Parallel, true);

    let u = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(m), SymExpr::Const(w)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let win_dst = b.add_physical_param(
        registry::dense(DType::I32),
        vec![SymExpr::Const(m)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let blk_dst = b.add_physical_param(
        registry::dense(DType::I32),
        vec![SymExpr::Const(m)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    // window_visible_len[row]: number of history members available (RATE=2 needs >= 1)
    let win_vis_len = b.add_physical_param(
        registry::dense(DType::I32),
        vec![SymExpr::Const(m)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    // window_member[row]: index of last history member (valid when win_vis_len[row] >= 1)
    let win_member = b.add_physical_param(
        registry::dense(DType::I32),
        vec![SymExpr::Const(m)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let window_rows = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(tw), SymExpr::Const(w)],
        StorageAccess::DeviceReadWrite,
        TensorRole::InOut,
    );
    let latent = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(m), SymExpr::Const(w)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Output,
    );
    let latent_rows = b.add_physical_param(
        registry::dense(DType::I32),
        vec![SymExpr::Const(m)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Output,
    );
    let _tb = tb;

    let mut root = b.new_block(seq_dom);

    // 1. SeqFor window append: duplicate `win_dst` -> deterministic last-writer-wins!
    let row_s = b.fresh_axis();
    let mut seq_body = b.new_block(seq_dom);
    let dst_v = b.fresh_val();
    b.push_scoped(&mut seq_body, |scope| Statement::Load {
            scope,
            dst: dst_v,
            tensor: win_dst,
            indices: vec![PureExpr::Axis(row_s)],
            dtype: DType::I32,
            component: None,
        },
    );
    let mut write_win = b.new_block(seq_dom);
    let c_s = b.fresh_axis();
    let mut copy_body = b.new_block(seq_dom);
    let u_val = b.fresh_val();
    b.push_scoped(&mut copy_body, |scope| Statement::Load {
            scope,
            dst: u_val,
            tensor: u,
            indices: vec![PureExpr::Axis(row_s), PureExpr::Axis(c_s)],
            dtype: DType::F32,
            component: None,
        },
    );
    b.push_scoped(&mut copy_body, |scope| Statement::Store {
            scope,
            tensor: window_rows,
            indices: vec![PureExpr::Val(dst_v), PureExpr::Axis(c_s)],
            value: PureExpr::Val(u_val),
        },
    );
    b.push_stmt(
        &mut write_win,
        Statement::SeqFor {
            domain: seq_dom,
            axes: vec![IterationDomain::Range {
                axis: c_s,
                start: SymExpr::Const(0),
                end: SymExpr::Const(w),
                step: SymExpr::Const(1),
            }],
            body: copy_body,
        },
    );
    let empty_else = b.new_block(seq_dom);
    b.push_stmt(
        &mut seq_body,
        Statement::If {
            cond: PureExpr::Binary {
                op: PureBinaryOp::Ge,
                lhs: Box::new(PureExpr::Val(dst_v)),
                rhs: Box::new(i32_const(0)),
                dtype: DType::Bool,
            },
            then_block: write_win,
            else_block: empty_else,
            joins: Vec::new(),
        },
    );
    b.push_stmt(
        &mut root,
        Statement::SeqFor {
            domain: seq_dom,
            axes: vec![IterationDomain::Range {
                axis: row_s,
                start: SymExpr::Const(0),
                end: SymExpr::Const(m),
                step: SymExpr::Const(1),
            }],
            body: seq_body,
        },
    );

    // 2. Publish(window_rows)
    b.push_scoped(&mut root, |scope| Statement::Publish {
            scope,
            tensors: vec![window_rows],
            publish_scope: PublishScope::BatchLocal,
        },
    );

    // 3. ParFor complete groups (RATE=2): requires blk_dst >= 0 AND win_vis_len >= 1; else zeros + -1!
    let row_p = b.fresh_axis();
    let mut par_body = b.new_block(par_dom);
    let bd = b.fresh_val();
    let vl = b.fresh_val();
    b.push_scoped(&mut par_body, |scope| Statement::Load {
            scope,
            dst: bd,
            tensor: blk_dst,
            indices: vec![PureExpr::Axis(row_p)],
            dtype: DType::I32,
            component: None,
        },
    );
    b.push_scoped(&mut par_body, |scope| Statement::Load {
            scope,
            dst: vl,
            tensor: win_vis_len,
            indices: vec![PureExpr::Axis(row_p)],
            dtype: DType::I32,
            component: None,
        },
    );
    let complete_cond = PureExpr::Binary {
        op: PureBinaryOp::LogicalAnd,
        lhs: Box::new(PureExpr::Binary {
            op: PureBinaryOp::Ge,
            lhs: Box::new(PureExpr::Val(bd)),
            rhs: Box::new(i32_const(0)),
            dtype: DType::Bool,
        }),
        rhs: Box::new(PureExpr::Binary {
            op: PureBinaryOp::Ge,
            lhs: Box::new(PureExpr::Val(vl)),
            rhs: Box::new(i32_const(1)),
            dtype: DType::Bool,
        }),
        dtype: DType::Bool,
    };

    let mut then_complete = b.new_block(par_dom);
    let mem_idx = b.fresh_val();
    b.push_scoped(&mut then_complete, |scope| Statement::Load {
            scope,
            dst: mem_idx,
            tensor: win_member,
            indices: vec![PureExpr::Axis(row_p)],
            dtype: DType::I32,
            component: None,
        },
    );
    let c_p = b.fresh_axis();
    let mut pool_body = b.new_block(par_dom);
    let hist_v = b.fresh_val();
    let cur_v = b.fresh_val();
    b.push_scoped(&mut pool_body, |scope| Statement::Load {
            scope,
            dst: hist_v,
            tensor: window_rows,
            indices: vec![PureExpr::Val(mem_idx), PureExpr::Axis(c_p)],
            dtype: DType::F32,
            component: None,
        },
    );
    b.push_scoped(&mut pool_body, |scope| Statement::Load {
            scope,
            dst: cur_v,
            tensor: u,
            indices: vec![PureExpr::Axis(row_p), PureExpr::Axis(c_p)],
            dtype: DType::F32,
            component: None,
        },
    );
    let avg = b.fresh_val();
    b.push_stmt(
        &mut pool_body,
        Statement::DivRem {
            dst: avg,
            is_rem: false,
            lhs: PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Val(hist_v)),
                rhs: Box::new(PureExpr::Val(cur_v)),
                dtype: DType::F32,
            },
            rhs: f32_const(2.0),
            dtype: DType::F32,
        },
    );
    b.push_scoped(&mut pool_body, |scope| Statement::Store {
            scope,
            tensor: latent,
            indices: vec![PureExpr::Axis(row_p), PureExpr::Axis(c_p)],
            value: PureExpr::Val(avg),
        },
    );
    b.push_stmt(
        &mut then_complete,
        Statement::ParFor {
            domain: par_dom,
            axes: vec![IterationDomain::Range {
                axis: c_p,
                start: SymExpr::Const(0),
                end: SymExpr::Const(w),
                step: SymExpr::Const(1),
            }],
            body: pool_body,
        },
    );
    b.push_scoped(&mut then_complete, |scope| Statement::Store {
            scope,
            tensor: latent_rows,
            indices: vec![PureExpr::Axis(row_p)],
            value: PureExpr::Val(bd),
        },
    );

    let mut else_incomplete = b.new_block(par_dom);
    let c_z = b.fresh_axis();
    let mut zero_body = b.new_block(par_dom);
    b.push_scoped(&mut zero_body, |scope| Statement::Store {
            scope,
            tensor: latent,
            indices: vec![PureExpr::Axis(row_p), PureExpr::Axis(c_z)],
            value: f32_const(0.0),
        },
    );
    b.push_stmt(
        &mut else_incomplete,
        Statement::ParFor {
            domain: par_dom,
            axes: vec![IterationDomain::Range {
                axis: c_z,
                start: SymExpr::Const(0),
                end: SymExpr::Const(w),
                step: SymExpr::Const(1),
            }],
            body: zero_body,
        },
    );
    b.push_scoped(&mut else_incomplete, |scope| Statement::Store {
            scope,
            tensor: latent_rows,
            indices: vec![PureExpr::Axis(row_p)],
            value: i32_const(-1),
        },
    );

    b.push_stmt(
        &mut par_body,
        Statement::If {
            cond: complete_cond,
            then_block: then_complete,
            else_block: else_incomplete,
            joins: Vec::new(),
        },
    );
    b.push_stmt(
        &mut root,
        Statement::ParFor {
            domain: par_dom,
            axes: vec![IterationDomain::Range {
                axis: row_p,
                start: SymExpr::Const(0),
                end: SymExpr::Const(m),
                step: SymExpr::Const(1),
            }],
            body: par_body,
        },
    );

    let prog = b.build(root, RegionValue::Tensor(latent_rows));
    verify_computation(&prog).expect("W6 must verify");

    // Rows 0 and 1 BOTH write to window_dst = 0 -> row 1 ([10.0, 20.0]) MUST win (last-writer-wins)!
    // Row 0 has blk_dst = 0 but win_vis_len = 0 (RATE=2 incomplete group!) -> zeros + -1!
    // Row 2 has blk_dst = 1 and win_vis_len = 1, member = 0 -> averages [10, 20] with [30, 40] -> [20, 30] + 1!
    let res = eval_computation(
        &prog,
        &[
            InterpArg::Tensor(InterpTensor::from_f32(
                vec![3, 2],
                &[1.0, 2.0, 10.0, 20.0, 30.0, 40.0],
            )),
            InterpArg::Tensor(InterpTensor::from_i32(vec![3], &[0, 0, -1])),
            InterpArg::Tensor(InterpTensor::from_i32(vec![3], &[0, -1, 1])),
            InterpArg::Tensor(InterpTensor::from_i32(vec![3], &[0, 0, 1])),
            InterpArg::Tensor(InterpTensor::from_i32(vec![3], &[0, 0, 0])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2, 2], &[0.0; 4])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![3, 2], &[99.0; 6])),
            InterpArg::Tensor(InterpTensor::from_i32(vec![3], &[9, 9, 9])),
        ],
    );

    assert_eq!(res.published_events, vec![(vec![window_rows], PublishScope::BatchLocal)]);
    // Last-writer-wins on window_rows[0]: row 1 overwrote row 0!
    assert_eq!(
        f32_data(&res.tensors[&window_rows]),
        vec![10.0, 20.0, 0.0, 0.0]
    );
    // Row 0 (incomplete group) -> zeros & -1; Row 1 (no blk_dst) -> zeros & -1; Row 2 -> [20, 30] & 1
    assert_eq!(i32_data(&res.tensors[&latent_rows]), vec![-1, -1, 1]);
    assert_eq!(
        f32_data(&res.tensors[&latent]),
        vec![0.0, 0.0, 0.0, 0.0, 20.0, 30.0]
    );
}

#[test]
fn lift_ast_multi_axis_tuple_reduce_and_reduce_by_index_verify() {
    use seismic_lang::precision::PrecisionContract;
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};

    let src = r#"
    fn multi_axis_reduces<dim A, dim B, dim E>(
        x: &[A, B] f32,
        idx: &[A, B] Index<E>,
        counts: &mut [E] u32,
        out: &mut [1] f32,
    ) {
        let total: f32 = reduce(Sum) for (a, b) in (0..A, 0..B) {
            x[a, b]
        };
        out[0] = total;

        reduce_by_index(Sum) for (a, b) in (0..A, 0..B) {
            let e = idx[a, b];
            1u32 into counts[e];
        }
    }
    "#;

    let ast = parse_module(src).expect("parse multi_axis_reduces");
    let checked = check_module(src, &ast).expect("check multi_axis_reduces");
    let mono = monomorphize_entry(
        &checked,
        "multi_axis_reduces",
        StagedBindings::default(),
        PrecisionContract::Exact,
    )
    .expect("monomorphize multi_axis_reduces");
    let lifted = super::lift_ast::lift_monomorphized_entry(&mono)
        .expect("lift multi_axis_reduces");
    verify_computation(&lifted.program)
        .expect("multi-axis tuple reduce and reduce_by_index must verify with zero UnknownAxis");
}

#[test]
fn lift_ast_cross_launch_lease_without_ring_and_expr_signal() {
    use seismic_lang::precision::PrecisionContract;
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};

    fn has_stmt(block: &super::ComputationBlock, pred: &impl Fn(&Statement) -> bool) -> bool {
        for (_, stmt) in &block.stmts {
            if pred(stmt) {
                return true;
            }
            match stmt {
                Statement::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if has_stmt(then_block, pred) || has_stmt(else_block, pred) {
                        return true;
                    }
                }
                Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => {
                    if has_stmt(body, pred) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    let src = r#"
    struct SitePayload<dim M> {
        site_output: &[M] f32,
    }

    exact fn producer_expr_signal<dim M, dim FLIGHT, dim LANES>(
        ring: &Ring<FLIGHT, LANES, SitePayload<M>>,
        slot: Index<FLIGHT>,
        lane: Index<LANES>,
        epoch: u64,
        send: bool,
    ) -> Option<Lease<SitePayload<M>, InFlight>> {
        if send {
            Some(ring.signal(slot, lane, epoch))
        } else {
            None
        }
    }

    exact fn consumer_no_ring<dim M>(
        site_ticket: Option<Lease<SitePayload<M>, InFlight>>,
        out: &mut [M] f32,
    ) {
        if let Some(st) = site_ticket {
            match st.await() {
                Ready(r) => {
                    par for i in 0..M {
                        out[i] = r.view().site_output[i];
                    }
                    r.retire();
                }
                TimedOut(d) => {
                    d.drain_and_retire();
                }
                Cancelled(d) => {
                    d.drain_and_retire();
                }
            }
        }
    }
    "#;

    let ast = parse_module(src).expect("parse cross_launch_lease");
    let checked = check_module(src, &ast).expect("check cross_launch_lease");

    // 1. Expression-position `Some(ring.signal(...))` must emit `Statement::RingSignal`.
    let mono_prod = monomorphize_entry(
        &checked,
        "producer_expr_signal",
        StagedBindings::default(),
        PrecisionContract::Exact,
    )
    .expect("monomorphize producer");
    let lifted_prod =
        super::lift_ast::lift_monomorphized_entry(&mono_prod).expect("lift producer");
    verify_computation(&lifted_prod.program).expect("verify producer");
    assert!(
        has_stmt(&lifted_prod.program.body, &|s| matches!(
            s,
            Statement::RingSignal { .. }
        )),
        "expression-position Some(ring.signal(...)) must emit Statement::RingSignal"
    );

    // 2. Cross-launch `Option<Lease<P, InFlight>>` without `&Ring` must emit `Statement::RingAwait`.
    let mut b_cons = StagedBindings::default();
    b_cons.optional_ports.insert("site_ticket".into(), true);
    let mono_cons = monomorphize_entry(
        &checked,
        "consumer_no_ring",
        b_cons,
        PrecisionContract::Exact,
    )
    .expect("monomorphize consumer");
    let lifted_cons =
        super::lift_ast::lift_monomorphized_entry(&mono_cons).expect("lift consumer");
    verify_computation(&lifted_cons.program).expect("verify consumer");
    assert_eq!(lifted_cons.program.lease_params.len(), 1);
    assert!(
        has_stmt(&lifted_cons.program.body, &|s| matches!(
            s,
            Statement::RingAwait { .. }
        )),
        "cross-launch Option<Lease<P, InFlight>> without &Ring must emit Statement::RingAwait"
    );
}

// ---------------------------------------------------------------------------
// Adversarial Pass 3A Tests (P0 #9–#20)
// ---------------------------------------------------------------------------

#[test]
fn scalar_option_unwrap_preserves_float_payloads_and_aliases() {
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings};
    let src = r#"
        exact fn payload<const X: Option<f32>>(out: &mut [5] f32) {
            let local = Some(-1.0f32);
            let alias = local;
            out[0] = X.unwrap();
            out[1] = alias.unwrap();
            out[2] = Some(0.0f32).unwrap();
            out[3] = if let Some(x) = alias { x } else { 99.0 };
            out[4] = match alias { Some(x) => x, None => 99.0 };
        }
    "#;
    let ast = parse_module(src).unwrap();
    let checked = check_module(src, &ast).unwrap();
    let mut bindings = StagedBindings::default();
    bindings.consts.insert("X".into(), ConstValue::from_f32(3.25));
    let mono = monomorphize_entry(&checked, "payload", bindings, PrecisionContract::Exact).unwrap();
    let lifted = super::lift_ast::lift_monomorphized_entry(&mono).unwrap();
    let result = eval_computation(
        &lifted.program,
        &[InterpArg::Tensor(InterpTensor::from_f32(vec![5], &[99.0; 5]))],
    );
    let output = *lifted.param_tensors.values().next().unwrap();
    assert_eq!(f32_data(&result.tensors[&output]), [3.25, -1.0, 0.0, -1.0, -1.0]);
}

#[test]
fn adv_lifted_if_let_and_multi_arm_match_execute_accurately() {
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};

    let src = r#"
    enum Mode {
        Zero,
        One,
        Two,
    }

    exact fn test_if_let<dim N>(
        opt_idx: &[N] Option<Index<N>>,
        vals:    &[N] f32,
        out:     &mut [N] f32,
    ) {
        par for i in 0..N {
            if let Some(idx) = opt_idx[i] {
                out[i] = vals[idx] + 10.0;
            } else {
                out[i] = -1.0;
            }
        }
    }

    exact fn test_match<dim N>(
        tags: &[N] u32,
        out:  &mut [N] f32,
    ) {
        par for i in 0..N {
            let v: f32 = match tags[i] {
                Mode::Zero => 100.0,
                Mode::One  => 200.0,
                Mode::Two  => 300.0,
            };
            out[i] = v;
        }
    }
    "#;

    let ast = parse_module(src).expect("parse");
    let checked = check_module(src, &ast).expect("check");

    // 1. Test lifted `if let`: exercises BOTH Some and None arms!
    let mono_if = monomorphize_entry(
        &checked,
        "test_if_let",
        StagedBindings::default(),
        PrecisionContract::Exact,
    )
    .expect("monomorphize test_if_let");
    let lifted_if = super::lift_ast::lift_monomorphized_entry(&mono_if).expect("lift test_if_let");
    verify_computation(&lifted_if.program).expect("verify test_if_let");

    let n = 4usize;
    let opt_idx = InterpTensor::from_u32(vec![n], &[2, u32::MAX, 0, u32::MAX]);
    let vals = InterpTensor::from_f32(vec![n], &[1.0, 2.0, 3.0, 4.0]);
    let out_init = InterpTensor::from_f32(vec![n], &[0.0; 4]);
    let res_if = eval_computation(
        &lifted_if.program,
        &[
            InterpArg::Scalar(ReferenceScalar::I32(n as i32)),
            InterpArg::Tensor(opt_idx),
            InterpArg::Tensor(vals),
            InterpArg::Tensor(out_init),
        ],
    );
    let out_tid = *lifted_if.param_tensors.values().last().unwrap();
    let got_if = f32_data(&res_if.tensors[&out_tid]);
    assert_eq!(got_if, vec![13.0, -1.0, 11.0, -1.0]);

    // 2. Test lifted multi-arm `match`: exercises arms 0, 1, and 2!
    let mono_m = monomorphize_entry(
        &checked,
        "test_match",
        StagedBindings::default(),
        PrecisionContract::Exact,
    )
    .expect("monomorphize test_match");
    let lifted_m = super::lift_ast::lift_monomorphized_entry(&mono_m).expect("lift test_match");
    verify_computation(&lifted_m.program).expect("verify test_match");

    let tags = InterpTensor::from_u32(vec![3], &[0, 1, 2]);
    let out_m = InterpTensor::from_f32(vec![3], &[0.0; 3]);
    let res_m = eval_computation(
        &lifted_m.program,
        &[
            InterpArg::Scalar(ReferenceScalar::I32(3)),
            InterpArg::Tensor(tags),
            InterpArg::Tensor(out_m),
        ],
    );
    let out_m_tid = *lifted_m.param_tensors.values().last().unwrap();
    let got_m = f32_data(&res_m.tensors[&out_m_tid]);
    assert_eq!(got_m, vec![100.0, 200.0, 300.0]);
}

#[test]
fn adv_online_softmax_merge_two_neg_inf_scores_produces_no_nan() {
    let mut b = ComputationBuilder::new();
    let dom = b.add_work_domain(WorkDomainKind::StraightLine, false);
    let red_dom = b.add_work_domain(WorkDomainKind::AssociativeReduce, false);
    let mut root = b.new_block(dom);

    let scores = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(2)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let vals = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(2), SymExpr::Const(2)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let acc_out = b.add_physical_view_decl(
        registry::dense(DType::F32),
        vec![SymExpr::Const(2)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Scratch,
    );
    root.local_scratches.push(acc_out);

    let ax = b.fresh_axis();
    let mut elem_body = b.new_block(red_dom);
    let s_val = b.fresh_val();
    b.push_scoped(&mut elem_body, |scope| Statement::Load {
        scope,
        dst: s_val,
        tensor: scores,
        indices: vec![PureExpr::Axis(ax)],
        dtype: DType::F32,
        component: None,
    });
    elem_body
        .yields
        .push(RegionValue::Scalar(PureExpr::Val(s_val), DType::F32));

    let m_out = b.fresh_val();
    let l_out = b.fresh_val();
    let ok_out = b.fresh_val();
    b.push_stmt(
        &mut root,
        Statement::Reduce {
            domain: red_dom,
            iter_domain: IterationDomain::Range {
                axis: ax,
                start: SymExpr::Const(0),
                end: SymExpr::Const(2),
                step: SymExpr::Const(1),
            },
            law: CertifiedLaw::OnlineSoftmaxMerge {
                pivot_dtype: DType::F32,
                accum_dtype: DType::F32,
                homomorphism: SoftmaxHomomorphism::Exp,
                value_extents: vec![SymExpr::Const(2)],
                pv_value_map: Some(PvContractDesc {
                    history_kv: None,
                    value_tensor: vals,
                    aux_planes: Vec::new(),
                    value_access_map: vec![PureExpr::Axis(ax)],
                    head_dim: SymExpr::Const(2),
                }),
                summary_maps: vec![
                    SoftmaxSummaryKind::MaxScore,
                    SoftmaxSummaryKind::SumExp,
                    SoftmaxSummaryKind::ValidBit,
                ],
                sink: None,
                nan: NanPolicy::Propagate,
            },
            pre_prune_body: None,
            prune: None,
            element_body: elem_body,
            outputs: vec![
                ReduceOutput::Scalar {
                    dst: m_out,
                    dtype: DType::F32,
                },
                ReduceOutput::Scalar {
                    dst: l_out,
                    dtype: DType::F32,
                },
                ReduceOutput::Tensor {
                    dst: acc_out,
                    view: dummy_view_type(DType::F32, 2),
                },
                ReduceOutput::Scalar {
                    dst: ok_out,
                    dtype: DType::Bool,
                },
            ],
            exact_floor: true,
            precision_target: None,
        },
    );

    let prog = b.build(
        root,
        RegionValue::Tuple(vec![
            RegionValue::Scalar(PureExpr::Val(m_out), DType::F32),
            RegionValue::Scalar(PureExpr::Val(l_out), DType::F32),
            RegionValue::Scalar(PureExpr::Val(ok_out), DType::Bool),
        ]),
    );
    verify_computation(&prog).expect("verify online softmax");

    let score_t = InterpTensor::from_f32(vec![2], &[f32::NEG_INFINITY, f32::NEG_INFINITY]);
    let val_t = InterpTensor::from_f32(vec![2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let outcome = eval_computation(
        &prog,
        &[InterpArg::Tensor(score_t), InterpArg::Tensor(val_t)],
    );
    let InterpValue::Tuple(items) = outcome.result else {
        panic!("expected tuple result");
    };
    let InterpValue::Scalar(ReferenceScalar::F32(m_bits)) = items[0] else {
        panic!("expected m f32");
    };
    let InterpValue::Scalar(ReferenceScalar::F32(l_bits)) = items[1] else {
        panic!("expected l f32");
    };
    assert_eq!(f32::from_bits(m_bits), f32::NEG_INFINITY);
    assert_eq!(f32::from_bits(l_bits), 0.0);
    assert!(matches!(items[2], InterpValue::Scalar(ReferenceScalar::Bool(false))));
    assert_eq!(f32_data(&outcome.tensors[&acc_out]), vec![0.0, 0.0]);
}

#[test]
fn adv_cross_launch_lease_params_bind_and_execute_in_interp() {
    let mut b = ComputationBuilder::new();
    let dom = b.add_work_domain(WorkDomainKind::StraightLine, true);
    let ring = b.add_ring(dummy_ring_type());
    let lease_param = b.add_lease_param(ring, seismic_lang::program::LeaseState::InFlight);
    let out_t = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(1)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Output,
    );
    let mut root = b.new_block(dom);

    let r_lease = b.fresh_lease();
    let mut r_body = b.new_block(dom);
    b.push_scoped(&mut r_body, |scope| Statement::Store {
        scope,
        tensor: out_t,
        indices: vec![i32_const(0)],
        value: f32_const(42.0),
    });
    b.push_scoped(&mut r_body, |scope| Statement::RingRetire {
        scope,
        ring,
        lease_in: r_lease,
    });

    let to_lease = b.fresh_lease();
    let mut to_body = b.new_block(dom);
    b.push_scoped(&mut to_body, |scope| Statement::RingDrain {
        scope,
        ring,
        lease_in: to_lease,
    });

    let c_lease = b.fresh_lease();
    let mut c_body = b.new_block(dom);
    b.push_scoped(&mut c_body, |scope| Statement::RingDrain {
        scope,
        ring,
        lease_in: c_lease,
    });

    b.push_scoped(&mut root, |scope| Statement::RingAwait {
        scope,
        ring,
        lease_in: lease_param,
        timeout_cycles: None,
        ready_arm: RingReadyArm {
            lease_out: r_lease,
            ready_views: Vec::new(),
            body: r_body,
        },
        timed_out_arm: RingDrainingArm {
            lease_out: to_lease,
            body: to_body,
        },
        cancelled_arm: RingDrainingArm {
            lease_out: c_lease,
            body: c_body,
        },
        joins: Vec::new(),
    });

    let prog = b.build(root, RegionValue::Scalar(i32_const(0), DType::I32));
    verify_computation(&prog).expect("verify cross-launch lease");

    let mut rings = MockRingState::new();
    rings.bind_lease(lease_param, ring, 3, 99);
    rings.insert(
        ring,
        3,
        99,
        MockRingOutcome::Ready {
            items: Vec::new(),
            ready_views: Vec::new(),
            staged: 1,
            followed: false,
            complete: true,
        },
    );
    let outcome = eval_computation_with_rings(
        &prog,
        &[InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[0.0]))],
        &mut rings,
    );
    assert_eq!(f32_data(&outcome.tensors[&out_t]), vec![42.0]);
    assert_eq!(
        rings.retired,
        vec![MockRingKey {
            ring,
            record: 3,
            epoch: 99,
        }]
    );
}

#[test]
fn adv_verify_rejects_lease_leak_loop_consume_readonly_store_and_local_scratches_bypass() {
    // 1. Unconsumed InFlight lease_param
    {
        let mut b = ComputationBuilder::new();
        let dom = b.add_work_domain(WorkDomainKind::StraightLine, true);
        let ring = b.add_ring(dummy_ring_type());
        let _leaked = b.add_lease_param(ring, seismic_lang::program::LeaseState::InFlight);
        let root = b.new_block(dom);
        let prog = b.build(root, RegionValue::Scalar(i32_const(0), DType::I32));
        let errs = verify_computation(&prog).expect_err("must reject unconsumed lease_param");
        assert!(errs
            .iter()
            .any(|e| matches!(e, VerifyError::UnconsumedLease { .. })));
    }

    // 2. Consuming an outer lease inside a loop (`LeaseConsumedInLoop`)
    {
        let mut b = ComputationBuilder::new();
        let dom = b.add_work_domain(WorkDomainKind::StraightLine, true);
        let loop_dom = b.add_work_domain(WorkDomainKind::SequentialCarry, true);
        let ring = b.add_ring(dummy_ring_type());
        let outer_lease = b.add_lease_param(ring, seismic_lang::program::LeaseState::Ready);
        let mut root = b.new_block(dom);
        let ax = b.fresh_axis();
        let mut loop_body = b.new_block(loop_dom);
        b.push_scoped(&mut loop_body, |scope| Statement::RingRetire {
            scope,
            ring,
            lease_in: outer_lease,
        });
        b.push_stmt(
            &mut root,
            Statement::SeqFor {
                domain: loop_dom,
                axes: vec![IterationDomain::Range {
                    axis: ax,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(4),
                    step: SymExpr::Const(1),
                }],
                body: loop_body,
            },
        );
        let prog = b.build(root, RegionValue::Scalar(i32_const(0), DType::I32));
        let errs = verify_computation(&prog).expect_err("must reject loop double-consume");
        assert!(errs
            .iter()
            .any(|e| matches!(e, VerifyError::LeaseConsumedInLoop { .. })));
    }

    // 3. Store into `DeviceRead` tensor (`WriteToReadOnlyView`)
    {
        let mut b = ComputationBuilder::new();
        let dom = b.add_work_domain(WorkDomainKind::StraightLine, true);
        let ro = b.add_physical_param(
            registry::dense(DType::F32),
            vec![SymExpr::Const(4)],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let mut root = b.new_block(dom);
        b.push_scoped(&mut root, |scope| Statement::Store {
            scope,
            tensor: ro,
            indices: vec![i32_const(0)],
            value: f32_const(1.0),
        });
        let prog = b.build(root, RegionValue::Scalar(i32_const(0), DType::I32));
        let errs = verify_computation(&prog).expect_err("must reject Store to DeviceRead");
        assert!(errs
            .iter()
            .any(|e| matches!(e, VerifyError::WriteToReadOnlyView { .. })));
    }

    // 4. `ReadyViewEscaped` via `local_scratches` bypass!
    {
        let mut b = ComputationBuilder::new();
        let dom = b.add_work_domain(WorkDomainKind::StraightLine, true);
        let ring = b.add_ring(dummy_ring_type());
        let lease_in = b.add_lease_param(ring, seismic_lang::program::LeaseState::InFlight);
        let ready_view = b.add_physical_view_decl(
            registry::dense(DType::F32),
            vec![SymExpr::Const(4)],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let mut root = b.new_block(dom);
        let r_lease = b.fresh_lease();
        let mut r_body = b.new_block(dom);
        b.push_scoped(&mut r_body, |scope| Statement::RingRetire {
            scope,
            ring,
            lease_in: r_lease,
        });
        let to_lease = b.fresh_lease();
        let mut to_body = b.new_block(dom);
        // Bypass attempt: smuggle `ready_view` into `to_body.local_scratches`!
        to_body.local_scratches.push(ready_view);
        b.push_scoped(&mut to_body, |scope| Statement::RingDrain {
            scope,
            ring,
            lease_in: to_lease,
        });
        let c_lease = b.fresh_lease();
        let mut c_body = b.new_block(dom);
        b.push_scoped(&mut c_body, |scope| Statement::RingDrain {
            scope,
            ring,
            lease_in: c_lease,
        });
        b.push_scoped(&mut root, |scope| Statement::RingAwait {
            scope,
            ring,
            lease_in,
            timeout_cycles: None,
            ready_arm: RingReadyArm {
                lease_out: r_lease,
                ready_views: vec![ready_view],
                body: r_body,
            },
            timed_out_arm: RingDrainingArm {
                lease_out: to_lease,
                body: to_body,
            },
            cancelled_arm: RingDrainingArm {
                lease_out: c_lease,
                body: c_body,
            },
            joins: Vec::new(),
        });
        let prog = b.build(root, RegionValue::Scalar(i32_const(0), DType::I32));
        let errs = verify_computation(&prog)
            .expect_err("must reject ReadyViewEscaped via local_scratches");
        assert!(errs
            .iter()
            .any(|e| matches!(e, VerifyError::ReadyViewEscaped { .. })));
    }
}

#[test]
fn collective_stmt_lifts_verifies_interprets_and_lowers_to_loop_ir() {
    use super::to_loop_ir::lower_computation_to_loop_ir;
    use super::{CollectiveOp, MemoryScope, RankId, ReduceOp};

    let mut b = ComputationBuilder::new();
    let dom = b.add_work_domain(WorkDomainKind::StraightLine, true);
    let src = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(4)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let dst = b.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(4)],
        StorageAccess::DeviceReadWrite,
        TensorRole::Output,
    );
    let mut root = b.new_block(dom);
    b.push_scoped(&mut root, |scope| Statement::Collective {
        scope,
        op: CollectiveOp::AllReduce(ReduceOp::Sum),
        src,
        dst,
        elem_count: SymExpr::Const(4),
        dtype: DType::F32,
        ranks: vec![RankId(0), RankId(1), RankId(2), RankId(3)],
        peer_rank: None,
        memory_scope: MemoryScope::MultiGpu,
        exact_floor: true,
        precision_target: None,
    });
    let prog = b.build(root, RegionValue::Scalar(i32_const(0), DType::I32));
    verify_computation(&prog).expect("valid AllReduce collective must verify");

    // Reference interpreter executes identity copy and records CollectiveEvent.
    let src_t = InterpTensor::from_f32(vec![4], &[1.5, -2.0, 3.25, 4.0]);
    let dst_t = InterpTensor::from_f32(vec![4], &[0.0; 4]);
    let outcome = eval_computation(
        &prog,
        &[InterpArg::Tensor(src_t.clone()), InterpArg::Tensor(dst_t)],
    );
    assert_eq!(outcome.collective_events.len(), 1);
    assert_eq!(
        outcome.collective_events[0].op,
        CollectiveOp::AllReduce(ReduceOp::Sum)
    );
    assert_eq!(
        outcome.collective_events[0].memory_scope,
        MemoryScope::MultiGpu
    );
    assert!(outcome.collective_events[0].exact_floor);
    assert_eq!(f32_data(&outcome.tensors[&dst]), vec![1.5, -2.0, 3.25, 4.0]);

    // Lowers cleanly into production LoopProgram preserving dataflow.
    let lowered =
        lower_computation_to_loop_ir(&prog).expect("Collective must lower to LoopProgram");
    assert!(!lowered.body.stmts.is_empty());

    // Reject invalid collectives in verify_computation:
    let mut b_ro = ComputationBuilder::new();
    let dom_ro = b_ro.add_work_domain(WorkDomainKind::StraightLine, true);
    let s_ro = b_ro.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(4)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let d_ro = b_ro.add_physical_param(
        registry::dense(DType::F32),
        vec![SymExpr::Const(4)],
        StorageAccess::DeviceRead,
        TensorRole::Input,
    );
    let mut r_ro = b_ro.new_block(dom_ro);
    b_ro.push_scoped(&mut r_ro, |scope| Statement::Collective {
        scope,
        op: CollectiveOp::AllGather,
        src: s_ro,
        dst: d_ro,
        elem_count: SymExpr::Const(4),
        dtype: DType::F32,
        ranks: vec![RankId(0), RankId(0)], // also duplicate rank!
        peer_rank: Some(i32_const(1)),     // also extraneous peer_rank!
        memory_scope: MemoryScope::MultiGpu,
        exact_floor: false,
        precision_target: None,
    });
    let bad_prog = b_ro.build(r_ro, RegionValue::Scalar(i32_const(0), DType::I32));
    let errs = verify_computation(&bad_prog).expect_err("must reject invalid collective");
    assert!(errs
        .iter()
        .any(|e| matches!(e, VerifyError::WriteToReadOnlyView { .. })));
    assert!(errs
        .iter()
        .any(|e| matches!(e, VerifyError::InvalidCollective { .. })));
}

// ---------------------------------------------------------------------------
// Step 1 Lane A — Adversarial Totality Tests (Zero Stubs, Zero Fake Lowerings)
// ---------------------------------------------------------------------------

#[test]
fn adv_module_fn_inlining_executes_real_body_and_rejects_recursion() {
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};

    let src = r#"
        fn double_add(x: f32, y: f32) -> f32 {
            let doubled = x * 2.0;
            doubled + y
        }

        fn caller<dim N>(
            a:   &[N] f32,
            b:   &[N] f32,
            out: &mut [N] f32,
        ) {
            par for i in 0..N {
                let doubled = 999.0;
                out[i] = double_add(a[i], b[i]) + (doubled - 999.0);
            }
        }
    "#;

    let module = parse_module(src).expect("parse module_fn test");
    let checked = check_module(src, &module).expect("check module_fn test");
    let mono = monomorphize_entry(
        &checked,
        "caller",
        StagedBindings::default(),
        PrecisionContract::Exact,
    )
    .expect("monomorphize caller");
    let lifted = super::lift_ast::lift_monomorphized_entry(&mono).expect("lift caller");
    verify_computation(&lifted.program).expect("verify caller");

    let a = InterpTensor::from_f32(vec![4], &[1.5, -2.0, 3.0, 0.25]);
    let b = InterpTensor::from_f32(vec![4], &[10.0, 5.0, -1.0, 0.5]);
    let out = InterpTensor::from_f32(vec![4], &[0.0; 4]);
    let outcome = eval_computation(
        &lifted.program,
        &[
            InterpArg::Scalar(ReferenceScalar::I32(4)),
            InterpArg::Tensor(a),
            InterpArg::Tensor(b),
            InterpArg::Tensor(out),
        ],
    );
    let out_tid = lifted.program.params.iter().filter_map(|p| match p {
        RegionParam::Tensor(tid) => Some(*tid),
        _ => None,
    }).last().unwrap();
    // 2*x + y: [13.0, 1.0, 5.0, 1.0] (NOT [1.5, -2.0, 3.0, 0.25]!)
    assert_eq!(f32_data(&outcome.tensors[&out_tid]), vec![13.0, 1.0, 5.0, 1.0]);

    // Recursion must fail closed with LiftError::UnsupportedCall.
    let rec_src = r#"
        fn self_rec(x: f32) -> f32 {
            self_rec(x + 1.0)
        }
        fn run_rec<dim N>(x: &[N] f32, out: &mut [N] f32) {
            par for i in 0..N {
                out[i] = self_rec(x[i]);
            }
        }
    "#;
    let rec_mod = parse_module(rec_src).expect("parse recursive test");
    if let Ok(rec_checked) = check_module(rec_src, &rec_mod) {
        let rec_mono = monomorphize_entry(
            &rec_checked,
            "run_rec",
            StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("monomorphize run_rec");
        let err = super::lift_ast::lift_monomorphized_entry(&rec_mono)
            .expect_err("recursive module_fn must fail closed");
        assert!(matches!(err, super::lift::LiftError::UnsupportedCall { .. }));
    }
}

#[test]
fn adv_ieee754_is_finite_and_is_inf_exact_on_zero_inf_neg_inf_nan() {
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};

    let src = r#"
        fn classify<dim N>(
            x:          &[N] f32,
            out_finite: &mut [N] i32,
            out_inf:    &mut [N] i32,
            out_nan:    &mut [N] i32,
        ) {
            par for i in 0..N {
                out_finite[i] = if is_finite(x[i]) { 1 } else { 0 };
                out_inf[i]    = if is_inf(x[i])    { 1 } else { 0 };
                out_nan[i]    = if is_nan(x[i])    { 1 } else { 0 };
            }
        }
    "#;

    let module = parse_module(src).expect("parse classify");
    let checked = check_module(src, &module).expect("check classify");
    let mono = monomorphize_entry(
        &checked,
        "classify",
        StagedBindings::default(),
        PrecisionContract::Exact,
    )
    .expect("monomorphize classify");
    let lifted = super::lift_ast::lift_monomorphized_entry(&mono).expect("lift classify");
    verify_computation(&lifted.program).expect("verify classify");

    let inputs = [0.0f32, -0.0f32, 42.5f32, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let n = inputs.len();
    let x = InterpTensor::from_f32(vec![n], &inputs);
    let out_fin = InterpTensor::from_i32(vec![n], &vec![-1; n]);
    let out_inf = InterpTensor::from_i32(vec![n], &vec![-1; n]);
    let out_nan = InterpTensor::from_i32(vec![n], &vec![-1; n]);

    let outcome = eval_computation(
        &lifted.program,
        &[
            InterpArg::Scalar(ReferenceScalar::I32(n as i32)),
            InterpArg::Tensor(x),
            InterpArg::Tensor(out_fin),
            InterpArg::Tensor(out_inf),
            InterpArg::Tensor(out_nan),
        ],
    );
    let tids: Vec<_> = lifted
        .program
        .params
        .iter()
        .filter_map(|p| match p {
            RegionParam::Tensor(tid) => Some(*tid),
            _ => None,
        })
        .collect();
    // [0.0, -0.0, 42.5, +inf, -inf, NaN]
    assert_eq!(i32_data(&outcome.tensors[&tids[1]]), vec![1, 1, 1, 0, 0, 0]);
    assert_eq!(i32_data(&outcome.tensors[&tids[2]]), vec![0, 0, 0, 1, 1, 0]);
    assert_eq!(i32_data(&outcome.tensors[&tids[3]]), vec![0, 0, 0, 0, 0, 1]);
}

#[test]
fn adv_math_activations_bitcast_and_bitops_exact_in_interp() {
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};

    let src = r#"
        fn math_and_bits<dim N>(
            xf:        &[N] f32,
            xu:        &[N] u32,
            out_silu:  &mut [N] f32,
            out_sig:   &mut [N] f32,
            out_gelu:  &mut [N] f32,
            out_bcu:   &mut [N] u32,
            out_bcf:   &mut [N] f32,
            out_clz:   &mut [N] u32,
            out_ctz:   &mut [N] u32,
            out_pop:   &mut [N] u32,
        ) {
            par for i in 0..N {
                out_silu[i] = silu_f32(xf[i]);
                out_sig[i]  = sigmoid_f32(xf[i]);
                out_gelu[i] = gelu_f32(xf[i]);
                out_bcu[i]  = bitcast_u32(xf[i]);
                out_bcf[i]  = bitcast_f32(bitcast_u32(xf[i]));
                out_clz[i]  = clz(xu[i]);
                out_ctz[i]  = ctz(xu[i]);
                out_pop[i]  = popcnt(xu[i]);
            }
        }
    "#;

    let module = parse_module(src).expect("parse math_and_bits");
    let checked = check_module(src, &module).expect("check math_and_bits");
    let mono = monomorphize_entry(
        &checked,
        "math_and_bits",
        StagedBindings::default(),
        PrecisionContract::Exact,
    )
    .expect("monomorphize math_and_bits");
    let lifted = super::lift_ast::lift_monomorphized_entry(&mono).expect("lift math_and_bits");
    verify_computation(&lifted.program).expect("verify math_and_bits");

    let xf_vals = [0.0f32, 1.0f32, -2.0f32, 3.5f32];
    let xu_vals = [0u32, 1u32, 0x0010_0008u32, 0xFFFF_FFFFu32];
    let n = xf_vals.len();

    let outcome = eval_computation(
        &lifted.program,
        &[
            InterpArg::Scalar(ReferenceScalar::I32(n as i32)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![n], &xf_vals)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![n], &xu_vals)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![n], &[0.0; 4])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![n], &[0.0; 4])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![n], &[0.0; 4])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![n], &[0; 4])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![n], &[0.0; 4])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![n], &[0; 4])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![n], &[0; 4])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![n], &[0; 4])),
        ],
    );
    let tids: Vec<_> = lifted
        .program
        .params
        .iter()
        .filter_map(|p| match p {
            RegionParam::Tensor(tid) => Some(*tid),
            _ => None,
        })
        .collect();

    let got_silu = f32_data(&outcome.tensors[&tids[2]]);
    let got_sig = f32_data(&outcome.tensors[&tids[3]]);
    let got_gelu = f32_data(&outcome.tensors[&tids[4]]);
    let got_bcu = u32_data(&outcome.tensors[&tids[5]]);
    let got_bcf = f32_data(&outcome.tensors[&tids[6]]);
    let got_clz = u32_data(&outcome.tensors[&tids[7]]);
    let got_ctz = u32_data(&outcome.tensors[&tids[8]]);
    let got_pop = u32_data(&outcome.tensors[&tids[9]]);

    for i in 0..n {
        let x = xf_vals[i];
        let exp_sig = 1.0f32 / (1.0f32 + (-x).exp());
        let exp_silu = x * exp_sig;
        let exp_gelu = 0.5f32 * x * (1.0f32 + (0.797_884_56f32 * (x + 0.044_715f32 * x * x * x)).tanh());
        assert!((got_silu[i] - exp_silu).abs() < 1e-5, "silu({x}): got {} expected {exp_silu}", got_silu[i]);
        assert!((got_sig[i] - exp_sig).abs() < 1e-5, "sigmoid({x}): got {} expected {exp_sig}", got_sig[i]);
        assert!((got_gelu[i] - exp_gelu).abs() < 1e-5, "gelu({x}): got {} expected {exp_gelu}", got_gelu[i]);
        assert_eq!(got_bcu[i], x.to_bits(), "bitcast_u32({x})");
        assert_eq!(got_bcf[i].to_bits(), x.to_bits(), "bitcast_f32(bitcast_u32({x}))");
        assert_eq!(got_clz[i], xu_vals[i].leading_zeros(), "clz({:#x})", xu_vals[i]);
        assert_eq!(got_ctz[i], xu_vals[i].trailing_zeros(), "ctz({:#x})", xu_vals[i]);
        assert_eq!(got_pop[i], xu_vals[i].count_ones(), "popcnt({:#x})", xu_vals[i]);
    }
}

#[test]
fn adv_option_presence_and_unwrap_projection_are_real() {
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};

    let src = r#"
        fn opt_proj<dim N>(
            bias: Option<&[N] f32>,
            out:  &mut [N] f32,
        ) {
            par for i in 0..N {
                let present = bias.is_some();
                let absent  = bias.is_none();
                out[i] = if present && !absent {
                    let b = bias.unwrap();
                    b[i]
                } else {
                    -7.0
                };
            }
        }
    "#;

    let module = parse_module(src).expect("parse opt_proj");
    let checked = check_module(src, &module).expect("check opt_proj");

    // Case 1: bias present -> returns bias[i]
    let mut b_present = StagedBindings::default();
    b_present.optional_ports.insert("bias".into(), true);
    let mono_p = monomorphize_entry(&checked, "opt_proj", b_present, PrecisionContract::Exact)
        .expect("monomorphize present");
    let lifted_p = super::lift_ast::lift_monomorphized_entry(&mono_p).expect("lift present");
    verify_computation(&lifted_p.program).expect("verify present");
    let res_p = eval_computation(
        &lifted_p.program,
        &[
            InterpArg::Scalar(ReferenceScalar::I32(3)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![3], &[1.0, 2.0, 3.0])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![3], &[0.0; 3])),
        ],
    );
    let out_p = lifted_p.program.params.iter().filter_map(|p| match p {
        RegionParam::Tensor(tid) => Some(*tid),
        _ => None,
    }).last().unwrap();
    assert_eq!(f32_data(&res_p.tensors[&out_p]), vec![1.0, 2.0, 3.0]);

    // Case 2: bias absent -> `is_some()` is false, `is_none()` is true, returns -7.0
    let mut b_absent = StagedBindings::default();
    b_absent.optional_ports.insert("bias".into(), false);
    let mono_a = monomorphize_entry(&checked, "opt_proj", b_absent, PrecisionContract::Exact)
        .expect("monomorphize absent");
    let lifted_a = super::lift_ast::lift_monomorphized_entry(&mono_a).expect("lift absent");
    verify_computation(&lifted_a.program).expect("verify absent");
    let res_a = eval_computation(
        &lifted_a.program,
        &[
            InterpArg::Scalar(ReferenceScalar::I32(3)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![3], &[0.0; 3])),
        ],
    );
    let out_a = lifted_a.program.params.iter().filter_map(|p| match p {
        RegionParam::Tensor(tid) => Some(*tid),
        _ => None,
    }).last().unwrap();
    assert_eq!(f32_data(&res_a.tensors[&out_a]), vec![-7.0, -7.0, -7.0]);
}

mod corpus {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/corpus.rs"));
}

mod computations {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../lang/tests/support/computations.rs"));
}

#[test]
fn all_computations_parse_check_monomorph_lift_and_verify() {
    use seismic_lang::program::monomorphize_entry;

    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../engine/kernels/computations");
    let mut total_fns = 0usize;
    let mut failures = Vec::new();
    for (file_name, module) in computations::checked(dir) {
        let checked = module.program;
        for entry in checked.entries().values() {
            let fn_decl = entry.decl();
            total_fns += 1;
            let bindings = corpus::bindings(fn_decl, "f16", corpus::OptionalPorts { values: true, leases: false });
            let mono = match monomorphize_entry(
                &checked,
                &fn_decl.name,
                bindings,
                PrecisionContract::Exact,
            ) {
                Ok(m) => m,
                Err(e) => {
                    failures.push(format!("{file_name}::{}: monomorph failed: {e}", fn_decl.name));
                    continue;
                }
            };
            match super::lift_ast::lift_monomorphized_entry(&mono) {
                Ok(lifted) => {
                    if let Err(errs) = verify_computation(&lifted.program) {
                        failures.push(format!(
                            "{file_name}::{}: verify failed: {errs:?}",
                            fn_decl.name
                        ));
                    }
                }
                Err(e) => {
                    failures.push(format!("{file_name}::{}: lift failed: {e}", fn_decl.name));
                }
            }
        }
    }

    assert!(
        failures.is_empty(),
        "computations lift/verify failures ({}/{}):\n{}",
        failures.len(),
        total_fns,
        failures.join("\n")
    );
}

#[test]
fn mutable_scalar_reassignment_in_if_if_let_and_seq_for_executes_exact_in_interp() {
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};

    // Exercises the full class of mutable-scalar reassignments:
    // 1. `if stored == 0u32 { cut = true; }` (one-sided `if` mutating outer `bool`)
    // 2. `if let Some(b) = boundary { if stored == u32(b) + 1u32 { cut = true; } }` (nested `if let` + `if`)
    // 3. `if !cut { ... map[stored - 1u32] ... } else { u64(fill) }` (must NOT constant-fold `cut == false`)
    // 4. `for d in 0..C { ... acc = acc * 10u64 + val; ... }` (loop-carried `cut` and `acc` read after loop)
    // 5. Inner `let acc = 999u64;` shadowing outer `acc` without clobbering it.
    let src = r#"
        exact fn guarded_walk<dim B, dim C, dim V>(
            win:      &[B, C] u32,
            map:      &[V] u32,
            boundary: Option<Index<V>>,
            fill:     u32,
            out_acc:  &mut [B] u64,
            out_cut:  &mut [B] u32,
        ) {
            par for row in 0..B {
                let acc = 42u64;
                let cut = false;
                for d in 0..C {
                    let stored = win[row, d];
                    if stored == 0u32 {
                        cut = true;
                    }
                    if let Some(b) = boundary {
                        if stored == u32(b) + 1u32 {
                            cut = true;
                        }
                    }
                    if stored == 4u32 {
                        let acc = 999u64;
                        let cut = true;
                    }
                    let pred = if !cut {
                        let prev = stored - 1u32;
                        u64(map[prev])
                    } else {
                        u64(fill)
                    };
                    acc = acc * 10u64 + pred;
                }
                out_acc[row] = acc;
                out_cut[row] = if cut { 1u32 } else { 0u32 };
            }
        }
    "#;

    let module = parse_module(src).expect("parse guarded_walk");
    let checked = check_module(src, &module).expect("check guarded_walk");
    let mut bindings = StagedBindings::default();
    bindings.optional_ports.insert("boundary".into(), true);
    let mono = monomorphize_entry(
        &checked,
        "guarded_walk",
        bindings,
        PrecisionContract::Exact,
    )
    .expect("monomorphize guarded_walk");
    let lifted = super::lift_ast::lift_monomorphized_entry(&mono).expect("lift guarded_walk");
    verify_computation(&lifted.program).expect("verify guarded_walk");

    let tensor_params: Vec<crate::TensorId> = lifted
        .program
        .params
        .iter()
        .filter_map(|p| match p {
            RegionParam::Tensor(tid) => Some(*tid),
            _ => None,
        })
        .collect();
    let acc_tid = tensor_params[tensor_params.len() - 2];
    let cut_tid = tensor_params[tensor_params.len() - 1];

    // `init_builder_from_logical_entry` registers plain `Scalar` params first (`fill`),
    // then `dim` params (`B`, `C`, `V`), then remaining params in declaration order
    // (`win`, `map`, `boundary` [Refined], `out_acc`, `out_cut`).
    let build_args = |b_dim: i32,
                      c_dim: i32,
                      v_dim: i32,
                      boundary_val: i32,
                      fill_val: u32,
                      win: InterpTensor,
                      map: InterpTensor,
                      out_acc: InterpTensor,
                      out_cut: InterpTensor| {
        vec![
            InterpArg::Scalar(ReferenceScalar::U32(fill_val)),
            InterpArg::Scalar(ReferenceScalar::I32(b_dim)),
            InterpArg::Scalar(ReferenceScalar::I32(c_dim)),
            InterpArg::Scalar(ReferenceScalar::I32(v_dim)),
            InterpArg::Tensor(win),
            InterpArg::Tensor(map),
            InterpArg::Scalar(ReferenceScalar::I32(boundary_val)),
            InterpArg::Tensor(out_acc),
            InterpArg::Tensor(out_cut),
        ]
    };

    // Case 1: Non-empty loop (C = 3), map = [1, 2, 3, 4], boundary = Some(2) (stored == 3 triggers cut), fill = 9:
    // Row 0: win = [0, 1, 2] -> d=0: stored=0 -> cut=true -> pred=9; d=1,2: cut stays true -> acc = (((42*10+9)*10+9)*10+9) = 42999, cut = 1
    //        (if `cut = true` were dropped, d=0 would index `map[0u32 - 1u32]` = OOB!)
    // Row 1: win = [1, 3, 2] -> d=0: map[0]=1; d=1: stored=3 == b+1 -> cut=true -> pred=9; d=2: pred=9 => acc = 42199, cut = 1
    // Row 2: win = [1, 2, 4] -> d=2 has stored=4 triggering inner shadowing `let acc = 999u64; let cut = true;`
    //        which MUST NOT overwrite outer `acc` or `cut`! => d=0: 1, d=1: 2, d=2: 4 => acc = 42124, cut = 0
    let args = build_args(
        3,
        3,
        4,
        2,
        9,
        InterpTensor::from_u32(vec![3, 3], &[0, 1, 2, 1, 3, 2, 1, 2, 4]),
        InterpTensor::from_u32(vec![4], &[1, 2, 3, 4]),
        InterpTensor::from_scalars(
            registry::dense(DType::U64),
            vec![3],
            vec![ReferenceScalar::U64(0); 3],
        ),
        InterpTensor::from_u32(vec![3], &[0; 3]),
    );
    let outcome = eval_computation(&lifted.program, &args);
    let acc_vals: Vec<u64> = outcome.tensors[&acc_tid]
        .data
        .iter()
        .map(|s| s.bits())
        .collect();
    let cut_vals: Vec<u32> = outcome.tensors[&cut_tid]
        .data
        .iter()
        .map(|s| s.bits() as u32)
        .collect();
    assert_eq!(acc_vals, vec![42999, 42199, 42124]);
    assert_eq!(cut_vals, vec![1, 1, 0]);

    // Case 2: Zero-trip loop (C = 0): outer scalars MUST keep their pre-loop values (`acc = 42`, `cut = 0`).
    let args_empty = build_args(
        2,
        0,
        4,
        2,
        9,
        InterpTensor::from_u32(vec![2, 0], &[]),
        InterpTensor::from_u32(vec![4], &[1, 2, 3, 4]),
        InterpTensor::from_scalars(
            registry::dense(DType::U64),
            vec![2],
            vec![ReferenceScalar::U64(0); 2],
        ),
        InterpTensor::from_u32(vec![2], &[99; 2]),
    );
    let outcome_empty = eval_computation(&lifted.program, &args_empty);
    let acc_empty_vals: Vec<u64> = outcome_empty.tensors[&acc_tid]
        .data
        .iter()
        .map(|s| s.bits())
        .collect();
    let cut_empty_vals: Vec<u32> = outcome_empty.tensors[&cut_tid]
        .data
        .iter()
        .map(|s| s.bits() as u32)
        .collect();
    assert_eq!(acc_empty_vals, vec![42, 42]);
    assert_eq!(cut_empty_vals, vec![0, 0]);
}

#[test]
fn real_kernels_ngram_sampling_target_guess_dflash_carry_mutable_scalars() {
    use seismic_lang::program::ast::{ConstTypeAst, StagedParamAst, TypeExpr};
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings};

    fn collect_while_and_if_stats(
        block: &super::ComputationBlock,
        max_while_carries: &mut usize,
        bool_if_joins: &mut usize,
    ) {
        for (_, stmt) in &block.stmts {
            match stmt {
                Statement::While {
                    cond_block,
                    carries,
                    body,
                    ..
                } => {
                    *max_while_carries = (*max_while_carries).max(carries.len());
                    collect_while_and_if_stats(cond_block, max_while_carries, bool_if_joins);
                    collect_while_and_if_stats(body, max_while_carries, bool_if_joins);
                }
                Statement::If {
                    then_block,
                    else_block,
                    joins,
                    ..
                } => {
                    for (rp, _, _) in joins {
                        if matches!(rp, RegionParam::Scalar(_, DType::Bool)) {
                            *bool_if_joins += 1;
                        }
                    }
                    collect_while_and_if_stats(then_block, max_while_carries, bool_if_joins);
                    collect_while_and_if_stats(else_block, max_while_carries, bool_if_joins);
                }
                Statement::ParFor { body, .. }
                | Statement::SeqFor { body, .. }
                | Statement::ReduceByIndex { body, .. } => {
                    collect_while_and_if_stats(body, max_while_carries, bool_if_joins);
                }
                Statement::Reduce {
                    pre_prune_body,
                    element_body,
                    ..
                } => {
                    if let Some(pb) = pre_prune_body {
                        collect_while_and_if_stats(pb, max_while_carries, bool_if_joins);
                    }
                    collect_while_and_if_stats(element_body, max_while_carries, bool_if_joins);
                }
                _ => {}
            }
        }
    }

    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let kernels_dir = manifest_dir.join("../../../engine/kernels/computations");
    let bf16 = registry::representation("bf16").expect("bf16");

    let cases: &[(&str, &str, usize, usize)] = &[
        // (file, entry, min_while_carries, min_bool_if_joins)
        // ngram_rows: d_idx carries [d_idx, cut, mixed] (3), plus Bool joins for `cut`
        ("ngram.seismic", "ngram_rows", 3, 2),
        // count_boundary: step carries [step, high, low] (3)
        ("sampling.seismic", "count_boundary", 3, 0),
        // gathered_row: probe carries [probe, bucket, found, searching] (4)
        ("target.seismic", "gathered_row", 4, 1),
        // guess_chain: d carries [d, going, last] (3), plus Bool joins for `going` / `stands`
        ("guess.seismic", "guess_chain", 3, 2),
        // draft_select_chain: step carries [step, prev] (2)
        ("dflash.seismic", "draft_select_chain", 2, 0),
    ];

    for &(file, entry, min_carries, min_bool_joins) in cases {
        let src = std::fs::read_to_string(kernels_dir.join(file)).expect("read kernel");
        let parsed = parse_module(&src).expect("parse");
        let checked = check_module(&src, &parsed).expect("check");
        let decl = checked.entries()[entry].decl();
        let mut b = StagedBindings::default();
        for sp in &decl.staged_params {
            match sp {
                StagedParamAst::Dim { .. } => {}
                StagedParamAst::Repr { name, bound, .. } => {
                    let _ = bound;
                    b.reprs.insert(name.clone(), bf16);
                }
                StagedParamAst::Const { name, ty, .. } => {
                    let v = match ty {
                        ConstTypeAst::Bool => ConstValue::Bool(false),
                        ConstTypeAst::I32 => ConstValue::I32(1),
                        ConstTypeAst::U32 => ConstValue::U32(4),
                        ConstTypeAst::U64 => ConstValue::U64(4),
                        ConstTypeAst::F32 => ConstValue::F32Bits(1.0f32.to_bits()),
                        ConstTypeAst::Named(e) => ConstValue::EnumVariant {
                            enum_name: e.clone(),
                            ordinal: 0,
                        },
                        ConstTypeAst::Option(_) => ConstValue::Bool(false),
                    };
                    b.consts.insert(name.clone(), v);
                }
            }
        }
        for p in &decl.params {
            if matches!(p.ty, TypeExpr::Option(_)) {
                b.optional_ports.insert(p.name.clone(), true);
            }
        }
        let mono = monomorphize_entry(&checked, entry, b, PrecisionContract::Exact)
            .unwrap_or_else(|e| panic!("monomorph {file}::{entry}: {e}"));
        let lifted = super::lift_ast::lift_monomorphized_entry(&mono)
            .unwrap_or_else(|e| panic!("lift {file}::{entry}: {e}"));
        verify_computation(&lifted.program)
            .unwrap_or_else(|e| panic!("verify {file}::{entry}: {e:?}"));

        let mut max_carries = 0usize;
        let mut bool_joins = 0usize;
        collect_while_and_if_stats(&lifted.program.body, &mut max_carries, &mut bool_joins);
        assert!(
            max_carries >= min_carries,
            "{file}::{entry}: expected While with >= {min_carries} carries, got {max_carries}"
        );
        assert!(
            bool_joins >= min_bool_joins,
            "{file}::{entry}: expected >= {min_bool_joins} Bool If joins, got {bool_joins}"
        );
    }
}
