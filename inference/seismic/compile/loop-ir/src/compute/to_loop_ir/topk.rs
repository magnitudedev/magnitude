//! A bounded min-heap over TopK's paired scratch views. The root is the worst
//! retained entry; extracting to the tail therefore publishes best-first order.
use super::*;
use PureBinaryOp::*;

type Pair = [PureExpr; 2];

pub(super) struct TopK {
    pub(super) types: [DType; 2],
    pub(super) empty: Pair,
    pub(super) tie: TieBreakLaw,
    pub(super) nan: seismic_lang::program::NanPolicy,
}

fn u(n: u32) -> PureExpr {
    PureExpr::Const(ReferenceScalar::U32(n))
}

fn op(op: PureBinaryOp, a: PureExpr, b: PureExpr) -> PureExpr {
    PureExpr::Binary {
        op,
        lhs: Box::new(a),
        rhs: Box::new(b),
        dtype: match op {
            Add | Sub | Mul | Shr => DType::U32,
            _ => DType::Bool,
        },
    }
}

fn choose(cond: PureExpr, a: PureExpr, b: PureExpr, dtype: DType) -> PureExpr {
    PureExpr::Select {
        cond: Box::new(cond),
        then_val: Box::new(a),
        else_val: Box::new(b),
        dtype,
    }
}

impl TopK {
    pub(super) fn better(&self, [a, i]: Pair, [b, j]: Pair) -> PureExpr {
        let tie = op(
            match self.tie {
                TieBreakLaw::HighestIndex => Gt,
                TieBreakLaw::LowestIndex | TieBreakLaw::AnyTyingIndex => Lt,
            },
            i.clone(),
            j.clone(),
        );
        let mut wins = op(Gt, a.clone(), b.clone());
        let mut equal = op(Eq, a.clone(), b.clone());
        if self.types[0].is_float() && self.nan == seismic_lang::program::NanPolicy::Propagate {
            let a_nan = op(Ne, a.clone(), a);
            let b_nan = op(Ne, b.clone(), b.clone());
            wins = op(
                LogicalOr,
                wins,
                op(LogicalAnd, a_nan.clone(), op(Eq, b.clone(), b)),
            );
            equal = op(LogicalOr, equal, op(LogicalAnd, a_nan, b_nan));
        }
        // Empty entries can themselves move during extraction. They must
        // always lose to a real -inf, independently of signedness and tie law.
        op(
            LogicalAnd,
            op(Ne, i, self.empty[1].clone()),
            op(
                LogicalOr,
                op(Eq, j, self.empty[1].clone()),
                op(LogicalOr, wins, op(LogicalAnd, equal, tie)),
            ),
        )
    }
}

struct Heap<'a> {
    lower: &'a mut Lowerer,
    order: TopK,
    tensors: [TensorId; 2],
}

impl Heap<'_> {
    fn block(&mut self) -> ComputationBlock {
        ComputationBlock {
            scope: self.lower.fresh_scope(),
            domain: self.lower.fresh_domain(WorkDomainKind::StraightLine, false),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: vec![],
        }
    }

    fn push(&mut self, body: &mut ComputationBlock, stmt: Statement) {
        let effect = match &stmt {
            Statement::Load { .. } => OriginEffect::ScratchRead,
            Statement::Store { tensor, .. } => self.lower.tensor_write_effect(*tensor),
            Statement::Let { .. } => OriginEffect::Pure,
            _ => OriginEffect::ControlFlow,
        };
        let origin = *self.lower.origin_stack.last().expect("TopK reduction");
        let sid = self
            .lower
            .fresh_synthetic_stmt(LoweredStmtOrigin { effect, ..origin });
        body.stmts.push((sid, stmt));
    }

    fn bind(&mut self, body: &mut ComputationBlock, expr: PureExpr, dtype: DType) -> PureExpr {
        let dst = self.lower.fresh_val();
        self.push(body, Statement::Let { dst, expr, dtype });
        PureExpr::Val(dst)
    }

    fn read(&mut self, body: &mut ComputationBlock, rank: PureExpr) -> Pair {
        std::array::from_fn(|n| {
            let dst = self.lower.fresh_val();
            self.push(
                body,
                Statement::Load {
                    scope: body.scope,
                    tensor: self.tensors[n],
                    indices: vec![rank.clone()],
                    dtype: self.order.types[n],
                    dst,
                    component: None,
                },
            );
            PureExpr::Val(dst)
        })
    }

    fn write(
        &mut self,
        body: &mut ComputationBlock,
        tensors: [TensorId; 2],
        rank: PureExpr,
        pair: Pair,
    ) {
        for (tensor, value) in tensors.into_iter().zip(pair) {
            self.push(
                body,
                Statement::Store {
                    scope: body.scope,
                    tensor,
                    indices: vec![rank.clone()],
                    value,
                },
            );
        }
    }

    fn sift(&mut self, parent: &mut ComputationBlock, len: PureExpr, candidate: Pair) {
        let mut body = self.block();
        let hole = self.lower.fresh_val();
        let pos = PureExpr::Val(hole);
        // Only form addresses in [0,len). Even a leaf's speculative loads
        // must be in bounds. Guard before doubling so u32 cannot wrap a leaf
        // into an apparently valid child.
        let internal = self.bind(
            &mut body,
            op(Lt, pos.clone(), op(Shr, len.clone(), u(1))),
            DType::Bool,
        );
        let left = self.bind(
            &mut body,
            choose(
                internal.clone(),
                op(Add, op(Mul, pos.clone(), u(2)), u(1)),
                pos.clone(),
                DType::U32,
            ),
            DType::U32,
        );
        let next = op(Add, left.clone(), u(1));
        let right = self.bind(
            &mut body,
            choose(
                op(Lt, next.clone(), len.clone()),
                next,
                left.clone(),
                DType::U32,
            ),
            DType::U32,
        );
        let l = self.read(&mut body, left.clone());
        let r = self.read(&mut body, right.clone());
        let pick_r = self.bind(
            &mut body,
            self.order.better(l.clone(), r.clone()),
            DType::Bool,
        );
        let worse: Pair = std::array::from_fn(|n| {
            let dtype = self.order.types[n];
            self.bind(
                &mut body,
                choose(pick_r.clone(), r[n].clone(), l[n].clone(), dtype),
                dtype,
            )
        });
        let descend = self.bind(
            &mut body,
            op(
                LogicalAnd,
                internal,
                self.order.better(candidate.clone(), worse.clone()),
            ),
            DType::Bool,
        );
        let moved = std::array::from_fn(|n| {
            choose(
                descend.clone(),
                worse[n].clone(),
                candidate[n].clone(),
                self.order.types[n],
            )
        });
        self.write(&mut body, self.tensors, pos.clone(), moved);
        let update = choose(
            descend,
            choose(pick_r, right, left, DType::U32),
            len.clone(),
            DType::U32,
        );
        let cond_block = self.block();
        let domain = self.lower.fresh_domain(WorkDomainKind::ControlLoop, true);
        self.push(
            parent,
            Statement::While {
                domain,
                cond_block,
                cond: op(Lt, pos, len),
                carries: vec![(hole, DType::U32, u(0), update)],
                body,
            },
        );
    }

    fn ranks(
        &mut self,
        count: u32,
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
        f: impl FnOnce(&mut Self, &mut ComputationBlock, PureExpr),
    ) -> Result<(), LowerComputationError> {
        let axis = self.lower.fresh_axis();
        let mut body = self.block();
        f(
            self,
            &mut body,
            PureExpr::Cast {
                arg: Box::new(PureExpr::Axis(axis)),
                from: DType::I32,
                to: DType::U32,
            },
        );
        let domain = self.lower.fresh_domain(WorkDomainKind::ControlLoop, true);
        self.lower.lower_single_domain(
            domain,
            &IterationDomain::Range {
                axis,
                start: SymExpr::Const(0),
                end: SymExpr::Const(i64::from(count)),
                step: SymExpr::Const(1),
            },
            false,
            &body,
            scope,
            out,
        )
    }
}

impl Lowerer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn heap_topk(
        &mut self,
        order: TopK,
        k: u32,
        domain: WorkDomainId,
        iter: &IterationDomain,
        body: &mut ComputationBlock,
        candidate: Pair,
        valid: Option<ValId>,
        outputs: &[ReduceOutput],
        scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LowerComputationError> {
        let result = self.normalize_topk_outputs(&order, outputs)?;
        // Lifted TopK owns fresh lexical scratch views. For external outputs
        // defer publication until all candidate reads have completed.
        let mut uses = HashSet::new();
        collect_block_tensors(body, &mut uses);
        let private = result.iter().zip(order.types).all(|(&id, dt)| {
            !uses.contains(&id)
                && self.tensors.iter().any(|t| {
                    t.id == id
                        && t.role == TensorRole::Scratch
                        && t.view.repr == seismic_lang::registry::dense(dt)
                        && t.view.extents.last() == Some(&SymExpr::Const(i64::from(k)))
                        && self
                            .tensors
                            .iter()
                            .all(|v| v.id == id || v.view.storage != t.view.storage)
                })
        });
        let tensors = if private && result[0] != result[1] {
            result
        } else {
            let axes = self
                .active_parallel_axes
                .iter()
                .map(|(a, e)| e.clone().map(|e| (*a, e)))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| {
                    LowerComputationError::UnsupportedReductionLaw(
                        "TopK needs disjoint parallel scratch".into(),
                    )
                })?;
            order.types.map(|dt| {
                let id = self.accumulator_tensor(dt, vec![SymExpr::Const(i64::from(k))]);
                self.promote_local_scratch(id, &axes);
                id
            })
        };
        self.set_domain_kind(domain, WorkDomainKind::ControlLoop);
        let mut heap = Heap {
            lower: self,
            order,
            tensors,
        };
        heap.ranks(k, scope, out, |h, b, r| {
            h.write(b, tensors, r, h.order.empty.clone())
        })?;
        let worst = heap.read(body, u(0));
        let beats = heap.order.better(candidate.clone(), worst);
        let cond = match valid {
            Some(v) => op(LogicalAnd, PureExpr::Val(v), beats),
            None => beats,
        };
        let mut then_block = heap.block();
        heap.sift(&mut then_block, u(k), candidate);
        let else_block = heap.block();
        heap.push(
            body,
            Statement::If {
                cond,
                then_block,
                else_block,
                joins: vec![],
            },
        );
        heap.lower
            .lower_single_domain(domain, iter, false, body, scope, out)?;
        heap.ranks(k - 1, scope, out, |h, b, pass| {
            let end = h.bind(b, op(Sub, u(k - 1), pass), DType::U32);
            let last = h.read(b, end.clone());
            let worst = h.read(b, u(0));
            h.write(b, tensors, end.clone(), worst);
            h.sift(b, end, last);
        })?;
        if tensors != result {
            heap.ranks(k, scope, out, |h, b, r| {
                let pair = h.read(b, r.clone());
                h.write(b, result, r, pair);
            })?;
        }
        Ok(())
    }
}
