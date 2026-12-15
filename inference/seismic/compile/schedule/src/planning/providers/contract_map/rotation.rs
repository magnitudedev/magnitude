//! Witness the dense, single-block rotation directly from loop IR.
//! Each pair of sibling stores shares both loads. Charge each store one
//! source word, one result word and its own flop per 128 pairs.
use super::{ElementWork, MovementWork, ScheduledMap, ValEquiv};
use crate::planning::partition::{find_physical_view, physical_view_participant_dims_injective};
use crate::planning::plan_graph::ControlGuard;
use seismic_lang::{
    reference_math::ReferenceScalar as S,
    rht::{BLOCK_SIZE, STRIDES},
    types::DType,
};
use seismic_loop_ir::compute::{
    access::{analyze_access, AccessDomain, AccessEffect, AxisRole, DomainAxis, LexicalScope},
    Computation, ComputationBlock, IterationDomain, Statement as St,
};
use seismic_loop_ir::{AxisId, PureBinaryOp as Op, PureExpr as E, RegionParam, SymExpr, TensorId};

fn axis(facts: &ValEquiv, domain: &IterationDomain, n: usize) -> Option<AxisId> {
    let IterationDomain::Range {
        axis,
        start: SymExpr::Const(0),
        end,
        step: SymExpr::Const(1),
    } = domain
    else {
        return None;
    };
    (super::Extent::from_sym_expr(end, facts).exact() == Some(n as u64)).then_some(*axis)
}

fn dense(
    program: &Computation,
    facts: &ValEquiv,
    tensor: TensorId,
    expected: &[usize],
) -> Option<()> {
    let v = find_physical_view(program, tensor)?;
    (v.decoded_dtype == DType::F32
        && v.repr == seismic_lang::registry::dense(DType::F32)
        && v.extents.len() == expected.len()
        && v.extents
            .iter()
            .zip(expected)
            .all(|(e, &n)| facts.sym_equal(e, &SymExpr::Const(n as i64)))
        && physical_view_participant_dims_injective(v, &vec![true; expected.len()]))
    .then_some(())
}

fn butterfly(
    program: &Computation,
    facts: &ValEquiv,
    axes: &[IterationDomain],
    body: &ComputationBlock,
) -> Option<MovementWork> {
    let [g, l] = axes else { return None };
    let stride = STRIDES
        .into_iter()
        .find(|&stride| axis(facts, l, stride).is_some())?;
    let group = axis(facts, g, BLOCK_SIZE / (2 * stride))?;
    let lane = axis(facts, l, stride)?;
    let [(
        _,
        St::Load {
            dst: a,
            tensor: src,
            indices: ia,
            dtype: DType::F32,
            component: None,
            ..
        },
    ), (
        _,
        St::Load {
            dst: b,
            tensor: other,
            indices: ib,
            dtype: DType::F32,
            component: None,
            ..
        },
    ), (
        _,
        St::Store {
            tensor: dst,
            indices: oa,
            value: sum,
            ..
        },
    ), (
        _,
        St::Store {
            tensor: out,
            indices: ob,
            value: diff,
            ..
        },
    )] = body.stmts.as_slice()
    else {
        return None;
    };
    dense(program, facts, *src, &[BLOCK_SIZE])?;
    dense(program, facts, *dst, &[BLOCK_SIZE])?;
    let (left, right) =
        seismic_loop_ir::compute::lift_ast::fwht_butterfly_indices(group, lane, stride as i32);
    if src != other
        || dst != out
        || ia != oa
        || ib != ob
        || oa.as_slice() != [left]
        || ob.as_slice() != [right]
        || *sum != binary(Op::Add, E::Val(*a), E::Val(*b), DType::F32)
        || *diff != binary(Op::Sub, E::Val(*a), E::Val(*b), DType::F32)
    {
        return None;
    }
    Some(MovementWork {
        nested: true,
        active_prefix: Some((BLOCK_SIZE / 2) as u64),
        stream_bytes: 8,
        element: ElementWork {
            flops: 1,
            ..Default::default()
        },
        ..Default::default()
    })
}

fn cast(arg: E, from: DType, to: DType) -> E {
    E::Cast {
        arg: Box::new(arg),
        from,
        to,
    }
}
fn binary(op: Op, lhs: E, rhs: E, dtype: DType) -> E {
    E::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        dtype,
    }
}

/// The two scratch planes live inside one block. They are indexed by
/// lane, never by an independent root work item.
pub(super) fn checked(
    program: &Computation,
    facts: &ValEquiv,
    op: &ScheduledMap,
) -> Option<MovementWork> {
    let [target] = op.stmt_ids.as_slice() else {
        return None;
    };
    let [ControlGuard::ParFor { stmt_id: r, .. }, ControlGuard::ParFor { stmt_id: b, .. }, ControlGuard::ParFor { stmt_id: step, .. }] =
        op.guards.as_slice()
    else {
        return None;
    };
    let [(row_id, St::ParFor { axes, body, .. })] = program.body.stmts.as_slice() else {
        return None;
    };
    let [rd] = axes.as_slice() else { return None };
    let row = axis(facts, rd, 1)?;
    let [aliases @ .., (block_id, St::ParFor { axes, body, .. })] = body.stmts.as_slice() else {
        return None;
    };
    if row_id != r || block_id != b || aliases.len() != 4 {
        return None;
    }
    let [bd] = axes.as_slice() else { return None };
    let block = axis(facts, bd, 1)?;
    let [(
        _,
        St::Let {
            dst: block_idx,
            expr,
            dtype: DType::U32,
        },
    ), steps @ ..] = body.stmts.as_slice()
    else {
        return None;
    };
    if steps.len() != STRIDES.len() + 2 {
        return None;
    }
    let [signed, transformed] = body.local_scratches.as_slice() else {
        return None;
    };
    let mut args = Vec::new();
    for ((_, stmt), ty) in aliases
        .iter()
        .zip([DType::U64, DType::U32, DType::U32, DType::U32])
    {
        let St::Let {
            dst,
            expr: E::Val(v),
            dtype,
        } = stmt
        else {
            return None;
        };
        if *dtype != ty || !program.params.contains(&RegionParam::Scalar(*v, ty)) {
            return None;
        }
        args.push(E::Val(*dst));
    }
    if *expr
        != binary(
            Op::Add,
            args[3].clone(),
            cast(E::Axis(block), DType::I32, DType::U32),
            DType::U32,
        )
    {
        return None;
    }
    let (at, (_, St::ParFor { axes, body, .. })) =
        steps.iter().enumerate().find(|(_, (id, _))| id == step)?
    else {
        return None;
    };
    if !body
        .stmts
        .iter()
        .any(|(id, stmt)| id == target && matches!(stmt, St::Store { .. }))
    {
        return None;
    }
    if at > 0 && at <= STRIDES.len() {
        let src = if at == 1 { signed } else { transformed };
        let [_, ld, _, st] = body.stmts.as_slice() else {
            return None;
        };
        if !matches!(&ld.1,St::Load{tensor,..}if tensor==src)
            || !matches!(&st.1,St::Store{tensor,..}if tensor==transformed)
        {
            return None;
        }
        return butterfly(program, facts, axes, body);
    }
    let [lane] = axes.as_slice() else { return None };
    let lane = axis(facts, lane, BLOCK_SIZE)?;
    let [(
        _,
        St::Load {
            dst: input,
            tensor: src,
            indices: ix,
            dtype: DType::F32,
            component: None,
            ..
        },
    ), defs @ .., (
        _,
        St::Store {
            tensor: dst,
            indices: ox,
            value,
            ..
        },
    )] = body.stmts.as_slice()
    else {
        return None;
    };
    let step_domain = AccessDomain {
        axes: vec![
            DomainAxis {
                axis: row,
                role: AxisRole::ParallelOuter,
                extent_sym: SymExpr::Const(1),
                extent: Some(1),
                upper: Some(1),
            },
            DomainAxis {
                axis: block,
                role: AxisRole::ParallelOuter,
                extent_sym: SymExpr::Const(1),
                extent: Some(1),
                upper: Some(1),
            },
            DomainAxis {
                axis: lane,
                role: AxisRole::ParallelInner,
                extent_sym: SymExpr::Const(BLOCK_SIZE as i64),
                extent: Some(BLOCK_SIZE as u64),
                upper: Some(BLOCK_SIZE as u64),
            },
        ],
        scopes: vec![LexicalScope {
            stmts: defs,
            active_axes: 3,
        }],
        guarded: false,
    };
    let in_rel = analyze_access(program, &step_domain, facts, *src, ix, AccessEffect::Read)?;
    let out_rel = analyze_access(program, &step_domain, facts, *dst, ox, AccessEffect::Write)?;
    let mut element = ElementWork::default();
    if at == 0 {
        if dst != signed
            || in_rel.full_surjection_over(&step_domain, &[0, 1, 2]).is_none()
            || out_rel.full_surjection_over(&step_domain, &[2]).is_none()
        {
            return None;
        }
        dense(program, facts, *src, &[1, BLOCK_SIZE])?;
        dense(program, facts, *dst, &[BLOCK_SIZE])?;
        let wide = |e| cast(e, DType::U32, DType::U64);
        let mut defs = defs.iter();
        let mut matched = true;
        let sign = seismic_loop_ir::compute::lift_ast::rht_sign_expression(
            args[0].clone(),
            wide(args[1].clone()),
            wide(args[2].clone()),
            wide(E::Val(*block_idx)),
            wide(cast(E::Axis(lane), DType::I32, DType::U32)),
            |expected| {
                if let Some((
                    _,
                    St::Let {
                        dst,
                        expr,
                        dtype: DType::U64,
                    },
                )) = defs.next()
                {
                    matched &= *expr == expected;
                    return E::Val(*dst);
                }
                matched = false;
                E::Const(S::U64(0))
            },
        );
        if !matched
            || defs.next().is_some()
            || *value
                != binary(
                    Op::Mul,
                    cast(E::Val(*input), DType::F32, DType::F32),
                    sign,
                    DType::F32,
                )
        {
            return None;
        }
        element = ElementWork::scalar(seismic_operand::CpuScalarOp::RhtSign);
    } else {
        if !defs.is_empty()
            || src != transformed
            || in_rel.full_surjection_over(&step_domain, &[2]).is_none()
            || out_rel.full_surjection_over(&step_domain, &[0, 1, 2]).is_none()
        {
            return None;
        }
        dense(program, facts, *src, &[BLOCK_SIZE])?;
        dense(program, facts, *dst, &[1, BLOCK_SIZE])?;
        let E::RoundTo {
            arg,
            repr,
            dtype: DType::F32,
        } = value
        else {
            return None;
        };
        if *repr != seismic_lang::registry::dense(DType::F32)
            || **arg
                != binary(
                    Op::Mul,
                    E::Val(*input),
                    E::Const(S::F32(0.0625f32.to_bits())),
                    DType::F32,
                )
        {
            return None;
        }
    }
    element.flops = 1;
    Some(MovementWork {
        nested: true,
        stream_bytes: 8,
        element,
        ..Default::default()
    })
}
