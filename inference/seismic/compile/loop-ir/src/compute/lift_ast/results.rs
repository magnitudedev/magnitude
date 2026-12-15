//! Lower the checked return tree to the same physical views and stores as explicit
//! output arguments. A helper's results stay as SSA values or local tensors until
//! the enclosing entry actually exports them.
use super::*;
use crate::compute::lift::lower_nat_expr;
use seismic_lang::expr::SymbolId;
use seismic_lang::precision::ObservableTarget;
use seismic_lang::program::{LogicalKernelEntry, ResultKind, ValueTreeShape};
use std::collections::HashMap;

struct Outputs<'a> {
    entry: &'a LogicalKernelEntry,
    symbols: &'a HashMap<SymbolId, SymExpr>,
    tensors: Vec<TensorId>,
}

enum Source<'a> {
    Expr(&'a Expr),
    Value(RegionValue),
}

fn invalid(reason: impl Into<String>) -> LiftError {
    LiftError::UnsupportedExpr {
        context: "function result".into(),
        kind: reason.into(),
    }
}

impl AstLifter<'_> {
    /// A top-level return and an implicit tail have identical value semantics.
    /// In particular the remainder of the block is unreachable after a return.
    pub(super) fn function_tail<'e>(
        &mut self,
        block: &'e Block,
        out: &mut ComputationBlock,
    ) -> Result<Option<&'e Expr>, LiftError> {
        for stmt in &block.stmts {
            if let Stmt::Return { value, .. } = stmt {
                return Ok(value.as_ref());
            }
            self.lift_stmt(stmt, out)?;
        }
        Ok(block.tail.as_deref())
    }

    pub(super) fn lift_entry_results(
        &mut self,
        mono: &MonomorphizedKernelEntry,
        symbols: &HashMap<SymbolId, SymExpr>,
        out: &mut ComputationBlock,
    ) -> Result<(RegionValue, Vec<TensorId>), LiftError> {
        let entry = &mono.entry;
        let tail = self.function_tail(&mono.specialized_body, out)?;
        if entry.schema.result_tree == ValueTreeShape::Unit {
            if let Some(expr) = tail {
                self.lift_expr(expr, out)?;
            }
            return Ok((RegionValue::Tuple(Vec::new()), Vec::new()));
        }
        let expr = tail.ok_or_else(|| invalid("missing value"))?;
        let mut outputs = Outputs {
            entry,
            symbols,
            tensors: Vec::with_capacity(entry.schema.results.len()),
        };
        let result = self.export_value(
            Source::Expr(expr),
            &entry.schema.result_tree,
            &mut outputs,
            out,
        )?;
        Ok((result, outputs.tensors))
    }

    pub(super) fn aggregate_call(
        &mut self,
        expr: &Expr,
        out: &mut ComputationBlock,
    ) -> Result<Option<RegionValue>, LiftError> {
        use seismic_lang::program::ast::ReturnSpec;
        if let ExprKind::MethodCall {
            receiver,
            method,
            args,
        } = &expr.kind
        {
            if let ("split_at", [offset]) = (method.as_str(), args.as_slice()) {
                return self.split_range(receiver, offset, out).map(Some);
            }
        }
        let ExprKind::Call {
            callee,
            type_args,
            args,
        } = &expr.kind
        else {
            return Ok(None);
        };
        let ExprKind::Ident(name) = &callee.kind else {
            return Ok(None);
        };
        let Some(decl) = self.module_fn_decls.get(name) else {
            return Ok(None);
        };
        let Some(
            spec @ (ReturnSpec::Tuple(_)
            | ReturnSpec::Single {
                ty: TypeExpr::Shaped { .. },
                ..
            }),
        ) = &decl.return_spec
        else {
            return Ok(None);
        };
        self.inline_module_fn(name, decl, type_args, args, out, |this, tail, out| {
            let expr = tail.ok_or_else(|| invalid(format!("{name} missing result")))?;
            match spec {
                ReturnSpec::Tuple(fields) => {
                    this.helper_tuple(expr, fields.iter().map(|(exact, ty)| (*exact, ty)), out)
                }
                ReturnSpec::Single { ty, is_exact } => this.helper_field(expr, ty, *is_exact, out),
            }
            .map(Some)
        })
    }

    fn helper_tuple<'a>(
        &mut self,
        expr: &Expr,
        fields: impl ExactSizeIterator<Item = (bool, &'a TypeExpr)>,
        out: &mut ComputationBlock,
    ) -> Result<RegionValue, LiftError> {
        if let ExprKind::Tuple(items) = &expr.kind {
            if fields.len() != items.len() {
                return Err(invalid("helper tuple arity differs from declaration"));
            }
            let values = items
                .iter()
                .zip(fields)
                .map(|(item, (exact, ty))| self.helper_field(item, ty, exact, out))
                .collect::<Result<_, _>>()?;
            return Ok(RegionValue::Tuple(values));
        }
        let mut parts = match self.tuple_value(expr, out)? {
            Some(parts) => parts,
            None => match self.aggregate_call(expr, out)? {
                Some(RegionValue::Tuple(parts)) => parts,
                _ => return Err(invalid("expected helper tuple")),
            },
        };
        if fields.len() != parts.len() {
            return Err(invalid("helper tuple arity differs from declaration"));
        }
        for (part, (exact, ty)) in parts.iter_mut().zip(fields) {
            self.refine_value(ty, part, out)?;
            let outer = self.builder.in_exact_scope;
            self.builder.in_exact_scope |= exact;
            if self.builder.in_exact_scope {
                self.preserve_exact_alias(part, out);
            }
            self.builder.in_exact_scope = outer;
        }
        Ok(RegionValue::Tuple(parts))
    }

    fn helper_field(
        &mut self,
        expr: &Expr,
        ty: &TypeExpr,
        exact: bool,
        out: &mut ComputationBlock,
    ) -> Result<RegionValue, LiftError> {
        let prev_exact = self.builder.in_exact_scope;
        self.builder.in_exact_scope |= exact;
        let result = match ty {
            TypeExpr::Shaped { shape, elem } => {
                let (repr, dtype) = self.resolve_type_repr_dtype(elem)?;
                let extents = shape
                    .iter()
                    .map(|s| self.eval_sym_expr(s))
                    .collect::<Result<Vec<_>, _>>()?;
                if repr != registry::dense(dtype) {
                    return Err(invalid("packed helper result"));
                }
                let source = self
                    .aggregate_call(expr, out)?
                    .map_or(Source::Expr(expr), Source::Value);
                let refinement = self.refinement(elem)?;
                let tensor = self.returned_tensor(source, dtype, extents, refinement, out)?;
                if self.builder.in_exact_scope {
                    self.builder.require_exact_tensor(tensor);
                }
                RegionValue::Tensor(tensor)
            }
            TypeExpr::Tuple(fields) => {
                self.helper_tuple(expr, fields.iter().map(|ty| (false, ty)), out)?
            }
            _ => {
                let (value, dtype) = self.lift_scope_result(expr, out)?;
                let mut field = RegionValue::Scalar(value, dtype);
                self.refine_value(ty, &mut field, out)?;
                field
            }
        };
        self.builder.in_exact_scope = prev_exact;
        Ok(result)
    }

    fn export_value(
        &mut self,
        source: Source<'_>,
        shape: &ValueTreeShape,
        outputs: &mut Outputs<'_>,
        out: &mut ComputationBlock,
    ) -> Result<RegionValue, LiftError> {
        let span = match &source {
            Source::Expr(expr) => expr.span,
            Source::Value(_) => self.source_span,
        };
        self.at_source(span, |this| this.export_at_site(source, shape, outputs, out))
    }

    fn export_at_site(
        &mut self,
        source: Source<'_>,
        shape: &ValueTreeShape,
        outputs: &mut Outputs<'_>,
        out: &mut ComputationBlock,
    ) -> Result<RegionValue, LiftError> {
        let source = match source {
            Source::Expr(expr) => match self.aggregate_call(expr, out)? {
                Some(value) => Source::Value(value),
                None => Source::Expr(expr),
            },
            other => other,
        };
        let ValueTreeShape::Leaf(index) = *shape else {
            let fields = match shape {
                ValueTreeShape::Tuple(fields) => fields.as_slice(),
                ValueTreeShape::Unit => &[],
                ValueTreeShape::Leaf(_) => unreachable!(),
            };
            let values: Vec<_> = match source {
                Source::Expr(Expr {
                    kind: ExprKind::Tuple(items),
                    ..
                }) => items.iter().map(Source::Expr).collect(),
                Source::Expr(Expr {
                    kind: ExprKind::Ident(name),
                    ..
                }) => self
                    .tuples
                    .get(name)
                    .ok_or_else(|| invalid(format!("unknown tuple {name}")))?
                    .iter()
                    .cloned()
                    .map(Source::Value)
                    .collect(),
                Source::Value(RegionValue::Tuple(items)) => {
                    items.into_iter().map(Source::Value).collect()
                }
                _ => return Err(invalid("expected tuple")),
            };
            if fields.len() != values.len() {
                return Err(invalid("tuple arity differs from schema"));
            }
            return values
                .into_iter()
                .zip(fields)
                .map(|(value, field)| self.export_value(value, field, outputs, out))
                .collect::<Result<_, _>>()
                .map(RegionValue::Tuple);
        };
        let leaf = &outputs.entry.schema.results[index];
        if matches!(leaf.kind, ResultKind::Lease { .. }) {
            if outputs.entry.schema.results.len() != 1 {
                return Err(invalid("mixing protocol and data results"));
            }
            let (value, dtype) = self.scalar_result(source, out)?;
            return Ok(RegionValue::Scalar(value, dtype));
        }
        assert_eq!(
            index,
            outputs.tensors.len(),
            "non-canonical schema result order"
        );
        let prev_exact = self.builder.in_exact_scope;
        self.builder.in_exact_scope |= outputs.entry.exact_floors.applies_to(
            Some(&ObservableTarget::ResultLeaf(leaf.path.clone())),
            &outputs.entry.provenance,
        );
        let tensor = match &leaf.kind {
            ResultKind::Tensor { axes, .. } | ResultKind::RefinedTensor { axes, .. } => {
                let dtype = match &leaf.kind {
                    ResultKind::Tensor { representation, .. } => {
                        match registry::representation_info(*representation).kind {
                            RepresentationKind::Dense(dt) => dt,
                            _ => {
                                return Err(invalid(
                                    "packed tensor result requires a physical write plan",
                                ))
                            }
                        }
                    }
                    ResultKind::RefinedTensor { element, .. } => element.storage_dtype(),
                    _ => unreachable!(),
                };
                let extents = axes
                    .iter()
                    .map(|&axis| {
                        lower_nat_expr(axis, &outputs.entry.arena, outputs.symbols)
                            .map(|expr| expr.simplify())
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let refinement = match &leaf.kind {
                    ResultKind::RefinedTensor { element, .. } => {
                        Refinement::from_schema(element, outputs.entry, outputs.symbols)?
                    }
                    _ => None,
                };
                let tensor = self.returned_tensor(source, dtype, extents, refinement, out)?;
                if self.builder.export_scratch(tensor, out) {
                    tensor
                } else {
                    // Returning an input or the same value twice needs distinct storage.
                    self.copy_result(tensor, dtype, out)?
                }
            }
            ResultKind::Range { bound } => {
                let (packed, dtype) = self.scalar_result(source, out)?;
                let expected = Refinement::Range(lower_nat_expr(
                    *bound,
                    &outputs.entry.arena,
                    outputs.symbols,
                )?);
                let packed = self.refine(&expected, packed, dtype, out)?;
                self.store_cells(range::bounds(packed), DType::U32, out)
            }
            ResultKind::Index { bound } | ResultKind::OptIndex { bound } => {
                let (value, from) = self.scalar_result(source, out)?;
                let limit = lower_nat_expr(*bound, &outputs.entry.arena, outputs.symbols)?;
                let expected = if matches!(leaf.kind, ResultKind::OptIndex { .. }) {
                    Refinement::Optional(limit)
                } else {
                    Refinement::Index(limit)
                };
                let checked = self.refine(&expected, value, from, out)?;
                let word = cast_pure_if_needed(checked, expected.storage(), DType::U32);
                self.store_cells([word], DType::U32, out)
            }
            ResultKind::Scalar(dtype) => {
                let (value, from) = self.scalar_result(source, out)?;
                self.store_cells([cast_pure_if_needed(value, from, *dtype)], *dtype, out)
            }
            ResultKind::Lease { .. } => unreachable!(),
        };
        self.builder.in_exact_scope = prev_exact;
        outputs.tensors.push(tensor);
        Ok(RegionValue::Tensor(tensor))
    }

    fn scalar_result(
        &mut self,
        source: Source<'_>,
        out: &mut ComputationBlock,
    ) -> Result<(PureExpr, DType), LiftError> {
        match source {
            Source::Expr(expr)
                if self.tensor_ident(expr).is_none()
                    && !matches!(expr.kind, ExprKind::Tuple(_)) =>
            {
                self.lift_expr(expr, out)
            }
            Source::Value(RegionValue::Scalar(expr, dt)) => Ok((expr, dt)),
            _ => Err(invalid("expected scalar")),
        }
    }

    fn store_cells<const N: usize>(
        &mut self,
        values: [PureExpr; N],
        dtype: DType,
        out: &mut ComputationBlock,
    ) -> TensorId {
        let tensor = self.builder.add_physical_param(
            registry::dense(dtype),
            vec![SymExpr::Const(N as i64)],
            StorageAccess::DeviceReadWrite,
            TensorRole::Output,
        );
        self.builder.set_work_domain_observable(out.domain, true);
        for (index, value) in values.into_iter().enumerate() {
            self.builder.push_scoped(out, |scope| Statement::Store {
                scope,
                tensor,
                indices: vec![PureExpr::Const(ReferenceScalar::U32(index as u32))],
                value,
            });
        }
        tensor
    }

    fn returned_tensor(
        &mut self,
        source: Source<'_>,
        dtype: DType,
        extents: Vec<SymExpr>,
        refinement: Option<Refinement>,
        out: &mut ComputationBlock,
    ) -> Result<TensorId, LiftError> {
        let id = match source {
            Source::Expr(expr) => {
                if let Some(parallel) = self.parallel_value(expr) {
                    let id = self.alloc_local_scratch(extents, dtype, out);
                    if let Some(expected) = refinement {
                        self.refinements.tensors.insert(id, expected);
                    }
                    self.lift_par_for_into_tensor(id, dtype, Vec::new(), parallel, out)?;
                    return Ok(id);
                }
                if let Some(id) = self.tensor_ident(expr) {
                    id
                } else if extents.len() == 1 {
                    let slice = self
                        .try_lift_vector_expr(expr, out)?
                        .ok_or_else(|| invalid("expected vector"))?;
                    if slice.prefix.is_empty() && slice.start_offset.is_none() {
                        slice.tid
                    } else {
                        if slice.extent.simplify() != extents[0] {
                            return Err(invalid("vector length mismatch"));
                        }
                        let id = self.alloc_local_scratch(extents, dtype, out);
                        if let Some(expected) = refinement {
                            self.refinements.tensors.insert(id, expected);
                        }
                        self.emit_copy_vec_slice(&slice, id, dtype, out)?;
                        return Ok(id);
                    }
                } else {
                    return Err(invalid("expected tensor"));
                }
            }
            Source::Value(RegionValue::Tensor(id)) => id,
            _ => return Err(invalid("expected tensor")),
        };
        let view = self
            .builder
            .physical_view(id)
            .ok_or_else(|| invalid("expected physical tensor"))?;
        let from = view.decoded_dtype;
        let index_conversion = matches!(refinement, Some(Refinement::Index(_))) && from.is_int();
        if view.repr != registry::dense(from)
            || (from != dtype && !index_conversion)
            || !view
                .extents
                .iter()
                .cloned()
                .map(|expr| expr.simplify())
                .eq(extents.iter().cloned())
        {
            return Err(invalid(format!(
                "expected tensor {extents:?} {dtype:?}, found {:?} {:?}",
                view.extents, view.decoded_dtype
            )));
        }
        if let Some(expected) = refinement {
            if !self.certified_tensor(id, &expected) {
                return self.convert_tensor(id, expected, out);
            }
        }
        Ok(id)
    }

    fn copy_result(
        &mut self,
        src: TensorId,
        dtype: DType,
        out: &mut ComputationBlock,
    ) -> Result<TensorId, LiftError> {
        let extents = self
            .builder
            .physical_view(src)
            .expect("checked physical source")
            .extents
            .clone();
        let dst = self.builder.add_physical_param(
            registry::dense(dtype),
            extents,
            StorageAccess::DeviceReadWrite,
            TensorRole::Output,
        );
        self.copy_tensor(src, dst, dtype, dtype, out)?;
        Ok(dst)
    }

    pub(super) fn copy_tensor(
        &mut self,
        src: TensorId,
        dst: TensorId,
        from: DType,
        dtype: DType,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        self.copy_elements(src, dst, from, out, |lifter, value, body| {
            lifter.loaded_value(src, value, from, body)?;
            lifter.store_value(dst, PureExpr::Val(value), from, dtype, body)
        })
    }

    /// A snapshot and its commit move the same storage representation.
    /// The original body owns all semantic reads and refinement checks.
    pub(super) fn copy_storage(
        &mut self,
        src: TensorId,
        dst: TensorId,
        dtype: DType,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        self.copy_elements(src, dst, dtype, out, |_, value, _| Ok(PureExpr::Val(value)))
    }

    fn copy_elements(
        &mut self,
        src: TensorId,
        dst: TensorId,
        from: DType,
        out: &mut ComputationBlock,
        convert: impl FnOnce(&mut Self, ValId, &mut ComputationBlock) -> Result<PureExpr, LiftError>,
    ) -> Result<(), LiftError> {
        let extents = self
            .builder
            .physical_view(src)
            .expect("checked physical source")
            .extents
            .clone();
        let domain = self.builder.add_work_domain(WorkDomainKind::Parallel, true);
        let mut body = self.builder.new_block(domain);
        let mut indices = Vec::with_capacity(extents.len());
        let axes = extents
            .into_iter()
            .map(|end| {
                let axis = self.builder.fresh_axis();
                indices.push(PureExpr::Axis(axis));
                IterationDomain::Range {
                    axis,
                    start: SymExpr::Const(0),
                    end,
                    step: SymExpr::Const(1),
                }
            })
            .collect();
        let value = self.builder.fresh_val();
        self.builder
            .push_scoped(&mut body, |scope| Statement::Load {
                scope,
                dst: value,
                tensor: src,
                indices: indices.clone(),
                dtype: from,
                component: None,
            });
        let value = convert(self, value, &mut body)?;
        self.builder
            .push_scoped(&mut body, |scope| Statement::Store {
                scope,
                tensor: dst,
                indices,
                value,
            });
        self.builder
            .push_stmt(out, Statement::ParFor { domain, axes, body });
        Ok(())
    }
}
