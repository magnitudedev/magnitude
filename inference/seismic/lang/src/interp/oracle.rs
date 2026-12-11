use super::scalar;
use super::tensor::{read_bits, write_bits};
use super::value::{Backing, TensorValue, Value, row_major};
use super::{Arg, EvalError, Interpreter, OracleError, TensorData};
use crate::entry::{
    Candidate, LoopKind, NumericalRole, ParameterKind, RegionKind, ScalarRef, SemanticFunction,
    SemanticNodeView, SemanticType, TensorStorage, ViewTransform,
};
use crate::expr::{
    Assignment, ExprArena, PartialAssignment, SymbolId, SymbolKind, SymbolSort, SymbolValue,
    compiled::InvocationValues,
};
use crate::failure::{SourceFailure, SourceFailureCause};
use crate::ids::{FamilyId, RepresentationConversionId, SemanticValueId};
use crate::intrinsics::{
    AtomicOp, CombineLaw, PrimitiveId, ReduceIdentity, ReduceOp, reduce_schema,
};
use crate::reference_math::ReferenceScalar;
use crate::registry::{
    self, ConversionLayout, PlaneRepackRecipe, RepackExpr, RepresentationConversion,
    RepresentationKind,
};
use crate::types::DType;
use num_bigint::BigInt;
use num_traits::{Euclid, ToPrimitive, Zero};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

type Environment = BTreeMap<SemanticValueId, Value>;

/// The `RuntimeValue` symbol of every semantic value that has one. The entry
/// graph mints at most one per value, retaining its quantity or scalar sort.
pub(super) type RuntimeSymbols = Rc<HashMap<SemanticValueId, (SymbolId, SymbolSort)>>;

pub(super) fn runtime_symbols(arena: &ExprArena) -> RuntimeSymbols {
    let mut symbols = HashMap::new();
    for symbol in arena.symbols() {
        if let SymbolKind::RuntimeValue(value) = arena.symbol_kind(symbol) {
            assert!(
                symbols
                    .insert(value, (symbol, arena.symbol_sort(symbol)))
                    .is_none(),
                "semantic value has conflicting runtime symbol interpretations"
            );
        }
    }
    Rc::new(symbols)
}

/// The values and symbol assignment of one executing function body. Every
/// value enters through [`Frame::bind`], which also binds the value's
/// `RuntimeValue` symbol, so extents and symbolic expressions of this body
/// evaluate against exactly the values reached in it.
///
/// A nested region (a branch, a loop iteration) runs in a scope of the same
/// frame ([`Frame::scoped`]): it sees every value bound before it, and what
/// it binds is undone when it ends, so no region copies its enclosing values.
struct Frame {
    environment: Environment,
    assignment: Assignment,
    runtime_symbols: RuntimeSymbols,
    /// What the open scopes bound, latest last, each with what it replaced.
    undo: Vec<Undo>,
    /// Open scopes; bindings outside any are never undone, so not recorded.
    scopes: usize,
}

/// One binding of a scope and what it replaced ([`Frame::scoped`]).
enum Undo {
    Value(SemanticValueId, Option<Value>),
    Symbol(SymbolId, Option<(usize, SymbolValue)>),
}

impl Frame {
    fn new(runtime_symbols: RuntimeSymbols, assignment: Assignment) -> Self {
        Self {
            environment: Environment::new(),
            assignment,
            runtime_symbols,
            undo: Vec::new(),
            scopes: 0,
        }
    }

    /// `body` in a scope of this frame: the frame as `body` leaves it while
    /// it runs, and as it was before once it returns.
    fn scoped<T>(&mut self, body: impl FnOnce(&mut Self) -> T) -> T {
        let mark = self.undo.len();
        self.scopes += 1;
        let result = body(self);
        self.scopes -= 1;
        for undo in self.undo.drain(mark..).rev() {
            match undo {
                Undo::Value(id, Some(previous)) => {
                    self.environment.insert(id, previous);
                }
                Undo::Value(id, None) => {
                    self.environment.remove(&id);
                }
                Undo::Symbol(symbol, previous) => self.assignment.restore(symbol, previous),
            }
        }
        result
    }

    fn bind_symbol(&mut self, symbol: SymbolId, value: SymbolValue) {
        let previous = self.assignment.replace(symbol, value);
        if self.scopes > 0 {
            self.undo.push(Undo::Symbol(symbol, previous));
        }
    }

    fn bind(&mut self, id: SemanticValueId, value: Value) {
        if let Some((symbol, sort)) = self.runtime_symbols.get(&id) {
            let published = match sort {
                SymbolSort::Int => SymbolValue::Int(value.as_integer()),
                SymbolSort::Nat => SymbolValue::Nat(value.as_nat()),
                SymbolSort::Scalar(dtype) => {
                    let scalar = value.as_scalar();
                    assert_eq!(
                        scalar.dtype(),
                        *dtype,
                        "runtime scalar publication changed dtype"
                    );
                    scalar_symbol(scalar)
                }
            };
            self.bind_symbol(*symbol, published);
        }
        let previous = self.environment.insert(id, value);
        if self.scopes > 0 {
            self.undo.push(Undo::Value(id, previous));
        }
    }

    fn value(&self, id: SemanticValueId) -> &Value {
        self.environment
            .get(&id)
            .unwrap_or_else(|| unreachable!("semantic value was used before definition"))
    }
}

impl Interpreter<'_> {
    fn bind_arguments(
        &mut self,
        arguments: &[Arg],
    ) -> Result<(Vec<Value>, Assignment), OracleError> {
        if arguments.len() != self.entry.schema().parameters().len() {
            return Err(OracleError::InvalidInvocation(format!(
                "entry expects {} flattened arguments, got {}",
                self.entry.schema().parameters().len(),
                arguments.len()
            )));
        }
        for alias in self.entry.schema().aliases() {
            if let crate::entry::AliasRule::Disjoint(left, right) = alias {
                let left = &arguments[self.entry.schema().parameter_ordinal(*left)];
                let right = &arguments[self.entry.schema().parameter_ordinal(*right)];
                if let (Arg::Tensor(a), Arg::Tensor(b)) = (left, right) {
                    if a == b && self.tensors[*a].storage_bytes() != 0 {
                        return Err(OracleError::InvalidInvocation(
                            "disjoint tensor parameters share storage".into(),
                        ));
                    }
                }
            }
        }
        let mut assignment = Assignment::new();
        let mut values = Vec::with_capacity(arguments.len());
        for (parameter, argument) in self.entry.schema().parameters().iter().zip(arguments) {
            let value = match (&parameter.kind, argument) {
                (ParameterKind::Tensor { representation, .. }, Arg::Tensor(index)) => {
                    let tensor = &self.tensors[*index];
                    if tensor.representation() != *representation {
                        return Err(OracleError::InvalidInvocation(format!(
                            "tensor argument `{}` has representation `{}`, expected `{}`",
                            parameter.name,
                            registry::representation_info(tensor.representation()).name,
                            registry::representation_info(*representation).name
                        )));
                    }
                    self.charge_tensor(tensor.shape())?;
                    Value::Tensor(TensorValue::argument(
                        *index,
                        *representation,
                        tensor.shape(),
                        self.reserve_tensor_value(*representation, tensor.shape(), false)?,
                    ))
                }
                (ParameterKind::Scalar { dtype, symbol }, Arg::Scalar(value)) => {
                    if *dtype != value.dtype() {
                        return Err(OracleError::InvalidInvocation(format!(
                            "scalar argument `{}` has the wrong dtype",
                            parameter.name
                        )));
                    }
                    assignment.bind(*symbol, scalar_symbol(*value));
                    Value::Scalar(*value)
                }
                (ParameterKind::Index { symbol, .. }, Arg::Index(value)) => {
                    assignment.bind(*symbol, SymbolValue::Nat(value.clone()));
                    Value::Index(value.clone())
                }
                (ParameterKind::Range { start, end, .. }, Arg::Range(first, last)) => {
                    assignment.bind(*start, SymbolValue::Nat(first.clone()));
                    assignment.bind(*end, SymbolValue::Nat(last.clone()));
                    Value::Range(first.clone(), last.clone())
                }
                _ => {
                    return Err(OracleError::InvalidInvocation(format!(
                        "argument kind mismatch for `{}`",
                        parameter.name
                    )));
                }
            };
            values.push(value);
        }
        let mut observations = Vec::new();
        for (parameter, argument) in self.entry.schema().parameters().iter().zip(arguments) {
            let ParameterKind::Tensor { axes, .. } = &parameter.kind else {
                continue;
            };
            let Arg::Tensor(index) = argument else {
                unreachable!("checked tensor parameter is not a tensor oracle argument")
            };
            let shape = self.tensors[*index].shape();
            if shape.len() != axes.len() {
                return Err(OracleError::InvalidInvocation(format!(
                    "tensor argument `{}` has the wrong rank",
                    parameter.name
                )));
            }
            observations.extend(shape.iter().map(|extent| *extent as u64));
        }
        let inference = self
            .entry
            .schema()
            .compile_dimension_inference(self.entry.arena(), &PartialAssignment::new());
        let mut inferred = InvocationValues::new();
        inference
            .infer(&observations, &mut inferred)
            .map_err(|failure| {
                OracleError::InvalidInvocation(format!(
                    "tensor-axis observation {} does not admit the entry's exact dimension solution",
                    failure.observation()
                ))
            })?;
        for dimension in self.entry.schema().dimensions() {
            let value = inferred
                .get(dimension.symbol)
                .unwrap_or_else(|| unreachable!("sealed inference plan omitted a call dimension"));
            assignment.bind(dimension.symbol, value);
        }
        if !self
            .entry
            .arena()
            .eval_bool(self.entry.domain().predicate().node(), &assignment)
            .map_err(|error| {
                OracleError::InterpreterDefect(format!("entry-domain evaluation failed: {error:?}"))
            })?
        {
            return Err(OracleError::InvalidInvocation(
                "invocation is outside the entry domain".into(),
            ));
        }

        Ok((values, assignment))
    }

    pub(super) fn run_reference(&mut self, arguments: &[Arg]) -> Result<Vec<Value>, EvalError> {
        let (values, assignment) = self.bind_arguments(arguments)?;
        let root = self.entry.program().root();
        let results = self.call_reference(root, values, assignment)?;
        if results.len() != self.entry.schema().results().len() {
            unreachable!("checked root reference result arity differs from its call schema")
        }
        Ok(results)
    }

    fn reference<'a>(
        entry: crate::entry::LogicalEntryView<'a>,
        family: FamilyId,
    ) -> (&'a Candidate, &'a SemanticFunction) {
        let candidate = entry
            .program()
            .family(family)
            .candidates()
            .iter()
            .find(|candidate| candidate.numerical == NumericalRole::Reference)
            .unwrap_or_else(|| unreachable!("checked family has no reference candidate"));
        (candidate, entry.program().function(candidate.function))
    }

    /// Executes the reference body of `family` in a fresh frame. `assignment`
    /// holds the invocation symbols for the entry root; a callee body mentions
    /// only its own values and binders, so its frame starts empty.
    fn call_reference(
        &mut self,
        family: FamilyId,
        arguments: Vec<Value>,
        assignment: Assignment,
    ) -> Result<Vec<Value>, EvalError> {
        // Copy the external entry reference before mutably borrowing the
        // oracle's tensor table; semantic arenas are immutable throughout an
        // execution.
        let entry = self.entry;
        let (_, function) = Self::reference(entry, family);
        if function.parameters().len() != arguments.len() {
            unreachable!("checked call arity differs from its family contract")
        }
        let mut frame = Frame::new(self.runtime_symbols.clone(), assignment);
        for (parameter, value) in function.parameters().iter().zip(arguments) {
            frame.bind(parameter.value, value);
        }
        self.execute_region(function, function.root(), &mut frame)?;
        Ok(function
            .results()
            .iter()
            .map(|result| frame.value(*result).clone())
            .collect())
    }

    fn execute_region(
        &mut self,
        function: &SemanticFunction,
        region: crate::ids::RegionId,
        frame: &mut Frame,
    ) -> Result<(), EvalError> {
        for (node_id, node) in function.nodes(region) {
            self.charge_work(1)?;
            for event in node.events() {
                if let crate::entry::NumericalOutcome::AllowedAssociation(outcome) =
                    event.numerical_outcome()
                {
                    self.record_association(node_id, *outcome)?;
                }
            }
            if let SemanticNodeView::Reduce {
                op,
                unordered: true,
                input,
                ..
            } = node.view()
            {
                let dtype = match &function.value(input).ty {
                    SemanticType::Tensor(t) => {
                        registry::representation_info(t.representation).decoded
                    }
                    SemanticType::Scalar(dtype) => *dtype,
                    _ => unreachable!("checked reduction requires numeric input"),
                };
                let schema = reduce_schema(op, dtype);
                if schema.combine == CombineLaw::AssociativeCommutative
                    && schema.accumulator.is_float()
                {
                    self.record_association(
                        node_id,
                        crate::entry::AssociationOutcome::Reassociated {
                            accumulator: schema.accumulator,
                        },
                    )?;
                }
            }
            let result: Result<(), EvalError> = (|| {
                match node.view() {
                    SemanticNodeView::Primitive {
                        primitive,
                        inputs,
                        output,
                    } => {
                        let result =
                            self.eval_primitive(function, primitive, inputs, output, frame)?;
                        frame.bind(output, result);
                    }
                    SemanticNodeView::Elementwise {
                        primitive,
                        inputs,
                        output,
                    } => {
                        let result =
                            self.eval_elementwise(function, primitive, inputs, output, frame)?;
                        frame.bind(output, result);
                    }
                    SemanticNodeView::Reduce {
                        op,
                        axis,
                        input,
                        output,
                        ..
                    } => {
                        let result = self.eval_reduce(function, op, axis, input, output, frame)?;
                        frame.bind(output, result);
                    }
                    SemanticNodeView::Call {
                        family,
                        inputs,
                        outputs,
                    } => {
                        let arguments = inputs
                            .iter()
                            .map(|input| frame.value(*input).clone())
                            .collect();
                        let results = self.call_reference(family, arguments, Assignment::new())?;
                        if results.len() != outputs.len() {
                            unreachable!("checked semantic call result arity mismatch")
                        }
                        for (output, value) in outputs.iter().zip(results) {
                            frame.bind(*output, value);
                        }
                    }
                    SemanticNodeView::Alloc { extents, output } => {
                        let SemanticType::Tensor(tensor) = &function.value(output).ty else {
                            unreachable!("checked allocation has a non-tensor result")
                        };
                        let representation = tensor.representation;
                        // An extent beyond the address width is a real
                        // resource refusal, not a defect.
                        let shape = extents
                            .iter()
                            .map(|extent| {
                                frame
                                    .value(*extent)
                                    .as_nat()
                                    .to_usize()
                                    .ok_or_else(|| self.memory_size_overflow())
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        self.charge_tensor(&shape)?;
                        let memory = self.reserve_tensor_value(representation, &shape, true)?;
                        frame.bind(
                            output,
                            Value::Tensor(TensorValue::owned(
                                TensorData::uninitialized(representation, shape),
                                memory,
                            )),
                        );
                    }
                    SemanticNodeView::Fill {
                        value,
                        like,
                        output,
                    } => {
                        let SemanticType::Tensor(tensor) = &function.value(output).ty else {
                            unreachable!("checked fill has a non-tensor result")
                        };
                        let representation = tensor.representation;
                        let shape = frame.value(like).as_tensor().shape().to_vec();
                        self.charge_tensor(&shape)?;
                        let RepresentationKind::Dense(dtype) =
                            &registry::representation_info(representation).kind
                        else {
                            unreachable!("checked fill target is not writable dense storage")
                        };
                        let count = shape.iter().product();
                        let memory = self.reserve_tensor_value(representation, &shape, true)?;
                        let mut data = TensorData::uninitialized(representation, shape);
                        for index in 0..count {
                            data.write(
                                index,
                                crate::reference_math::integer_literal(
                                    *dtype,
                                    value.value() as i128,
                                ),
                            );
                        }
                        frame.bind(output, Value::Tensor(TensorValue::owned(data, memory)));
                    }
                    SemanticNodeView::Copy { input, output } => {
                        let source = frame.value(input).as_tensor().clone();
                        let result = self.copy_tensor(function, output, &source, frame)?;
                        frame.bind(output, Value::Tensor(result));
                    }
                    SemanticNodeView::RepresentationConvert {
                        conversion,
                        input,
                        lead,
                        output,
                    } => {
                        let source = frame.value(input).as_tensor().clone();
                        let lead_bytes = match lead {
                            Some(id) => match frame.value(id).as_scalar() {
                                ReferenceScalar::I32(v) => usize::try_from(v).map_err(|_| {
                                    EvalError::from(OracleError::InterpreterDefect(format!(
                                        "negative repack lead byte offset: {v}"
                                    )))
                                })?,
                                ReferenceScalar::U32(v) => v as usize,
                                ReferenceScalar::U64(v) => usize::try_from(v).map_err(|_| {
                                    EvalError::from(OracleError::InterpreterDefect(format!(
                                        "repack lead byte offset exceeds address width: {v}"
                                    )))
                                })?,
                                other => {
                                    unreachable!("checked repack lead is not an integer: {other:?}")
                                }
                            },
                            None => 0,
                        };
                        let result = self.convert_representation(conversion, &source, lead_bytes)?;
                        frame.bind(output, Value::Tensor(result));
                    }
                    SemanticNodeView::View {
                        base,
                        extents,
                        transform,
                        output,
                    } => {
                        let base = frame.value(base).as_tensor().clone();
                        let view = self.apply_view(transform, extents, base, frame)?;
                        frame.bind(output, Value::Tensor(view));
                    }
                    SemanticNodeView::ElementRead {
                        place,
                        indices,
                        output,
                    } => {
                        let tensor = frame.value(place).as_tensor();
                        let index = self.element_index(tensor, indices, frame)?;
                        let value = self.read_tensor(tensor, index)?;
                        let dtype = scalar_dtype(&function.value(output).ty);
                        frame.bind(output, Value::Scalar(scalar::cast(dtype, value)));
                    }
                    SemanticNodeView::ElementWrite {
                        place,
                        indices,
                        value,
                        output,
                    } => {
                        let tensor = frame.value(place).as_tensor().clone();
                        let index = self.element_index(&tensor, indices, frame)?;
                        let value = frame.value(value).as_scalar();
                        self.write_tensor(&tensor, index, value)?;
                        frame.bind(output, Value::Tensor(tensor));
                    }
                    SemanticNodeView::Store {
                        destination,
                        value,
                        output,
                    } => {
                        let destination_id = destination;
                        let destination = frame.value(destination_id).as_tensor().clone();
                        let source = frame.value(value).clone();
                        self.store_tensor(&destination, &source)?;
                        let SemanticType::Tensor(tensor) = &function.value(destination_id).ty
                        else {
                            unreachable!("checked store destination is a tensor")
                        };
                        let TensorStorage::View { base, .. } = tensor.storage else {
                            unreachable!("checked store destination is an explicit view")
                        };
                        let base = frame.value(base).as_tensor().clone();
                        assert!(
                            same_backing(&base, &destination),
                            "store view lost its actual backing"
                        );
                        frame.bind(output, Value::Tensor(base));
                    }
                    SemanticNodeView::Atomic {
                        op,
                        place,
                        arguments,
                        output,
                    } => {
                        let tensor = frame.value(place).as_tensor().clone();
                        match op {
                            AtomicOp::LoadAcquireU64 => {
                                let (lo_idx, hi_idx) =
                                    self.word_pair_u64_indices(function, node_id, &tensor, arguments, frame)?;
                                let lo = self.read_tensor(&tensor, lo_idx)?.bits() as u64;
                                let hi = self.read_tensor(&tensor, hi_idx)?.bits() as u64;
                                let combined = (hi << 32) | (lo & 0xffff_ffff);
                                frame.bind(output, Value::Scalar(ReferenceScalar::U64(combined)));
                            }
                            AtomicOp::AwaitSlot => {
                                let (q_val, indices) = arguments
                                    .split_last()
                                    .unwrap_or_else(|| unreachable!("checked await_slot has no step sequence"));
                                let q = frame.value(*q_val).as_scalar().bits();
                                let (req_lo_idx, req_hi_idx) =
                                    self.word_pair_u64_indices(function, node_id, &tensor, indices, frame)?;
                                let last_index = *indices
                                    .last()
                                    .unwrap_or_else(|| unreachable!("checked await_slot has no last axis"));
                                let last = frame.value(last_index).as_nat_usize();
                                let last_extent = *tensor
                                    .shape
                                    .last()
                                    .unwrap_or_else(|| unreachable!("checked await_slot tensor has no last axis"));
                                if last + 3 >= last_extent {
                                    return Err(EvalError::Source(SourceFailure::at(
                                        function,
                                        node_id,
                                        SourceFailureCause::Check(crate::entry::CheckReason::IndexBound),
                                    )));
                                }
                                let req_lo = self.read_tensor(&tensor, req_lo_idx)?.bits() as u64;
                                let req_hi = self.read_tensor(&tensor, req_hi_idx)?.bits() as u64;
                                let req = (req_hi << 32) | (req_lo & 0xffff_ffff);
                                let ans_lo = self.read_tensor(&tensor, req_lo_idx + 2)?.bits() as u64;
                                let ans_hi = self.read_tensor(&tensor, req_lo_idx + 3)?.bits() as u64;
                                let ans = (ans_hi << 32) | (ans_lo & 0xffff_ffff);
                                frame.bind(output, Value::Scalar(ReferenceScalar::Bool(req == q && ans == q)));
                            }
                            AtomicOp::StoreReleaseU64 => {
                                let (value, indices) = arguments
                                    .split_last()
                                    .unwrap_or_else(|| unreachable!("checked store_release_u64 has no value"));
                                let (lo_idx, hi_idx) =
                                    self.word_pair_u64_indices(function, node_id, &tensor, indices, frame)?;
                                let word = frame.value(*value).as_scalar().bits();
                                let lo = ReferenceScalar::I32((word & 0xffff_ffff) as u32 as i32);
                                let hi = ReferenceScalar::I32((word >> 32) as u32 as i32);
                                self.write_tensor(&tensor, lo_idx, lo)?;
                                self.write_tensor(&tensor, hi_idx, hi)?;
                                frame.bind(output, Value::Tensor(tensor));
                            }
                            AtomicOp::Add | AtomicOp::Max | AtomicOp::Min => {
                                let (value, indices) = arguments
                                    .split_last()
                                    .unwrap_or_else(|| unreachable!("checked atomic has no value"));
                                let index = self.element_index(&tensor, indices, frame)?;
                                let current = self.read_tensor(&tensor, index)?;
                                let value = frame.value(*value).as_scalar();
                                let dtype = registry::representation_info(tensor.representation).decoded;
                                let next = match op {
                                    AtomicOp::Add => scalar::binary(
                                        crate::syntax::ast::BinaryOp::Add,
                                        current,
                                        value,
                                        Some(dtype),
                                    )?,
                                    AtomicOp::Max => {
                                        scalar::math(crate::intrinsics::MathOp::Max, &[current, value])?
                                    }
                                    AtomicOp::Min => {
                                        scalar::math(crate::intrinsics::MathOp::Min, &[current, value])?
                                    }
                                    AtomicOp::LoadAcquireU64
                                    | AtomicOp::StoreReleaseU64
                                    | AtomicOp::AwaitSlot => unreachable!(),
                                };
                                self.write_tensor(&tensor, index, next)?;
                                frame.bind(output, Value::Tensor(tensor));
                            }
                        }
                    }
                    SemanticNodeView::If {
                        condition,
                        captures,
                        outputs,
                        then,
                        otherwise,
                    } => {
                        let condition = frame.value(condition).as_scalar().bits() != 0;
                        let child = if condition { then } else { otherwise };
                        let results = function.region(child).results();
                        if results.len() != outputs.len() {
                            unreachable!("checked if branch result arity mismatch")
                        }
                        let values = frame.scoped(|frame| {
                            bind_region_parameters(function, child, captures, frame);
                            self.execute_region(function, child, frame)?;
                            Ok::<_, EvalError>(
                                results
                                    .iter()
                                    .map(|result| frame.value(*result).clone())
                                    .collect::<Vec<_>>(),
                            )
                        })?;
                        for (output, value) in outputs.iter().zip(values) {
                            frame.bind(*output, value);
                        }
                    }
                    SemanticNodeView::Loop {
                        kind,
                        start,
                        end,
                        captures,
                        outputs,
                        body,
                        carries,
                    } => {
                        let start = frame.value(start).as_nat();
                        let end = frame.value(end).as_nat();
                        let RegionKind::LoopBody { binder_symbol, .. } =
                            function.region(body).kind()
                        else {
                            unreachable!("checked loop body has the wrong region kind")
                        };
                        let mut current = captures
                            .iter()
                            .map(|capture| frame.value(*capture).clone())
                            .collect::<Vec<_>>();
                        if matches!(kind, LoopKind::Parallel) && start < end {
                            self.record_parallel(node_id)?;
                        }
                        let parameters = function.region(body).parameters();
                        let mut coordinate = start;
                        while coordinate < end {
                            self.charge_work(1)?;
                            let yielded = frame.scoped(|frame| {
                                frame.bind(parameters[0], Value::Index(coordinate.clone()));
                                for (parameter, value) in parameters[1..].iter().zip(&current) {
                                    frame.bind(*parameter, value.clone());
                                }
                                frame.bind_symbol(
                                    *binder_symbol,
                                    SymbolValue::Nat(coordinate.clone()),
                                );
                                self.execute_region(function, body, frame)?;
                                Ok::<_, EvalError>(
                                    carries
                                        .iter()
                                        .map(|carry| frame.value(carry.yielded).clone())
                                        .collect::<Vec<_>>(),
                                )
                            })?;
                            for (carry, value) in carries.iter().zip(yielded) {
                                let parameter = parameters[1..]
                                    .iter()
                                    .position(|parameter| *parameter == carry.parameter)
                                    .unwrap_or_else(|| {
                                        unreachable!(
                                            "checked carry parameter is not a loop capture"
                                        )
                                    });
                                current[parameter] = value;
                            }
                            coordinate += 1u8;
                        }
                        if matches!(kind, LoopKind::Parallel) && !carries.is_empty() {
                            unreachable!("checked parallel loop carries reassigned state")
                        }
                        for (output, carry) in outputs.iter().zip(carries) {
                            let parameter = parameters[1..]
                                .iter()
                                .position(|parameter| *parameter == carry.parameter)
                                .unwrap_or_else(|| {
                                    unreachable!("checked carry parameter is not captured")
                                });
                            frame.bind(*output, current[parameter].clone());
                        }
                    }
                    SemanticNodeView::Check { condition, reason } => {
                        if frame.value(condition).as_scalar().bits() == 0 {
                            return Err(EvalError::Source(SourceFailure::at(
                                function,
                                node_id,
                                SourceFailureCause::Check(reason.clone()),
                            )));
                        }
                    }
                    SemanticNodeView::TuplePack { inputs, output } => {
                        let items = inputs
                            .iter()
                            .map(|input| frame.value(*input).clone())
                            .collect();
                        frame.bind(output, Value::Tuple(items));
                    }
                    SemanticNodeView::TupleGet {
                        tuple,
                        index,
                        output,
                    } => {
                        let Value::Tuple(items) = frame.value(tuple) else {
                            unreachable!("checked tuple projection input is not a tuple")
                        };
                        let item = items[index as usize].clone();
                        frame.bind(output, item);
                    }
                    SemanticNodeView::Extent {
                        tensor,
                        axis,
                        output,
                    } => {
                        let extent = frame.value(tensor).as_tensor().shape[axis as usize];
                        let value = match function.value(output).ty {
                            SemanticType::Integer => Value::Integer(extent.into()),
                            // Authored `extent(t, axis)` is the `i32` word of
                            // the mathematical extent (its two's-complement
                            // projection), as the checker types it.
                            SemanticType::Scalar(dtype) => {
                                Value::Scalar(word_literal(dtype, &BigInt::from(extent)))
                            }
                            _ => Value::Index(extent.into()),
                        };
                        frame.bind(output, value);
                    }
                    SemanticNodeView::Intrinsic { .. } => {
                        unreachable!("backend intrinsic occurs in a sealed portable reference body")
                    }
                }
                Ok(())
            })();
            result.map_err(|error| error.at(function, node_id))?;
        }
        Ok(())
    }

    fn eval_primitive(
        &self,
        function: &SemanticFunction,
        primitive: &PrimitiveId,
        inputs: &[SemanticValueId],
        output: SemanticValueId,
        frame: &Frame,
    ) -> Result<Value, EvalError> {
        match primitive {
            PrimitiveId::QuantizedComponentRead { component, .. } => {
                let tensor = frame.value(inputs[0]).as_tensor();
                let logical = self.element_index(tensor, &inputs[1..], frame)?;
                self.charge_work(1)?;
                let info = registry::representation_info(tensor.representation);
                let recipe = registry::decode_recipe(tensor.representation, info.decoded)
                    .expect("checked packed component");
                let _decode = self.reserve_elements::<ReferenceScalar>(recipe.temporary_count())?;
                let flat = tensor.positions[logical];
                Ok(Value::Scalar(match &tensor.backing {
                    Backing::Argument(index) => {
                        self.tensors[*index].read_component(flat, *component)
                    }
                    Backing::Owned(data) => data.borrow().read_component(flat, *component),
                }))
            }

            PrimitiveId::RangeMake => Ok(Value::Range(
                frame.value(inputs[0]).as_nat(),
                frame.value(inputs[1]).as_nat(),
            )),
            PrimitiveId::RangeStart | PrimitiveId::RangeEnd => {
                let Value::Range(start, end) = frame.value(inputs[0]) else {
                    unreachable!("checked range projection input is not a range")
                };
                Ok(Value::Index(
                    if matches!(primitive, PrimitiveId::RangeStart) {
                        start.clone()
                    } else {
                        end.clone()
                    },
                ))
            }
            PrimitiveId::Symbolic(expression) => {
                let value = self
                    .entry
                    .arena()
                    .eval_int(*expression, &frame.assignment)
                    .unwrap_or_else(|error| {
                        unreachable!("checked symbolic expression failed over its frame: {error:?}")
                    });
                Ok(match function.value(output).ty {
                    SemanticType::Integer => Value::Integer(value),
                    SemanticType::Index { .. } => {
                        Value::Index(value.to_biguint().unwrap_or_else(|| {
                            unreachable!("checked natural expression has a negative result")
                        }))
                    }
                    SemanticType::Scalar(dtype) => Value::Scalar(word_literal(dtype, &value)),
                    _ => unreachable!("symbolic integer output"),
                })
            }
            PrimitiveId::Constant(constant) => {
                let dtype = scalar_dtype(&function.value(output).ty);
                assert_eq!(
                    constant.dtype(),
                    dtype,
                    "checked constant type differs from its payload"
                );
                Ok(Value::Scalar(*constant))
            }
            PrimitiveId::Unary(operation) => {
                let input = frame.value(inputs[0]);
                if matches!(function.value(output).ty, SemanticType::Integer) {
                    assert_eq!(
                        *operation,
                        crate::syntax::ast::UnaryOp::Neg,
                        "checked mathematical integer unary operation is not negation"
                    );
                    Ok(Value::Integer(-input.as_integer()))
                } else {
                    Ok(Value::scalar(scalar::unary(*operation, input.as_scalar())?))
                }
            }
            PrimitiveId::Binary(operation) => {
                let left = frame.value(inputs[0]);
                let right = frame.value(inputs[1]);
                if matches!(left, Value::Integer(_) | Value::Index(_))
                    || matches!(right, Value::Integer(_) | Value::Index(_))
                {
                    use crate::syntax::ast::BinaryOp;
                    let (a, b) = (left.as_integer(), right.as_integer());
                    if let SemanticType::Integer | SemanticType::Index { .. } =
                        function.value(output).ty
                    {
                        let result = match operation {
                            BinaryOp::Add => a + b,
                            BinaryOp::Sub => a - b,
                            BinaryOp::Mul => a * b,
                            BinaryOp::Div | BinaryOp::Rem => {
                                if b.is_zero() {
                                    return Err(
                                        crate::reference_math::ScalarFailure::IntegerDivisionByZero
                                            .into(),
                                    );
                                }
                                if *operation == BinaryOp::Div {
                                    a.div_euclid(&b)
                                } else {
                                    a.rem_euclid(&b)
                                }
                            }
                            _ => {
                                unreachable!("checked mathematical integer operation {operation:?}")
                            }
                        };
                        return Ok(Value::Integer(result));
                    }
                    let comparison = match operation {
                        BinaryOp::Eq => Some(a == b),
                        BinaryOp::Ne => Some(a != b),
                        BinaryOp::Lt => Some(a < b),
                        BinaryOp::Le => Some(a <= b),
                        BinaryOp::Gt => Some(a > b),
                        BinaryOp::Ge => Some(a >= b),
                        _ => None,
                    };
                    if let Some(result) = comparison {
                        Ok(Value::Scalar(ReferenceScalar::Bool(result)))
                    } else {
                        // Authored arithmetic on an index has the checker's
                        // ordinary scalar result dtype; cross that boundary
                        // explicitly instead of turning source I32 into Nat64.
                        let SemanticType::Scalar(dtype) = function.value(output).ty else {
                            unreachable!("checked source index arithmetic has no scalar dtype")
                        };
                        let left = word_literal(dtype, &a);
                        let right = word_literal(dtype, &b);
                        Ok(Value::Scalar(scalar::binary(
                            *operation,
                            left,
                            right,
                            Some(dtype),
                        )?))
                    }
                } else {
                    Ok(Value::scalar(scalar::binary(
                        *operation,
                        left.as_scalar(),
                        right.as_scalar(),
                        Some(scalar_dtype(&function.value(output).ty)),
                    )?))
                }
            }
            PrimitiveId::Cast(dtype) => {
                let value = frame.value(inputs[0]);
                Ok(Value::Scalar(match value {
                    // C1-19: a quantity converts to a float by one exact
                    // RNE rounding of the mathematical integer, and to a
                    // word by its two's-complement projection.
                    Value::Integer(_) | Value::Index(_) if dtype.is_float() => {
                        crate::reference_math::integer_to_float(*dtype, &value.as_integer())
                    }
                    Value::Integer(_) | Value::Index(_) => {
                        word_literal(*dtype, &value.as_integer())
                    }
                    _ => scalar::cast(*dtype, value.as_scalar()),
                }))
            }
            PrimitiveId::Bitcast(dtype) => Ok(Value::Scalar(ReferenceScalar::from_bits(
                *dtype,
                frame.value(inputs[0]).as_scalar().bits(),
            ))),
            PrimitiveId::Math(operation) => {
                let arguments = inputs
                    .iter()
                    .map(|input| frame.value(*input).as_scalar())
                    .collect::<Vec<_>>();
                Ok(Value::scalar(scalar::math(*operation, &arguments)?))
            }
            PrimitiveId::Select => {
                let condition = frame.value(inputs[0]).as_scalar().bits() != 0;
                Ok(frame.value(inputs[if condition { 1 } else { 2 }]).clone())
            }
            PrimitiveId::TuplePack | PrimitiveId::TupleGet(_) => {
                unreachable!("tuple primitive survived semantic canonicalization")
            }
            PrimitiveId::TensorAlloc
            | PrimitiveId::Fill(_)
            | PrimitiveId::Copy
            | PrimitiveId::RepresentationConvert(_)
            | PrimitiveId::Transpose
            | PrimitiveId::Reshape
            | PrimitiveId::SliceView { .. }
            | PrimitiveId::ElementRead { .. }
            | PrimitiveId::Extent { .. }
            | PrimitiveId::Operands
            | PrimitiveId::Atomic { .. }
            | PrimitiveId::Reduce { .. } => {
                unreachable!("structural primitive survived semantic canonicalization")
            }
        }
    }

    fn eval_elementwise(
        &self,
        function: &SemanticFunction,
        primitive: &PrimitiveId,
        inputs: &[SemanticValueId],
        output: SemanticValueId,
        frame: &Frame,
    ) -> Result<Value, EvalError> {
        let (representation, shape) = self.tensor_type(function, output, frame)?;
        self.charge_tensor(&shape)?;
        let RepresentationKind::Dense(dtype) = &registry::representation_info(representation).kind
        else {
            unreachable!("computed elementwise result is not dense")
        };
        let count = shape.iter().product();
        let memory = self.reserve_tensor_value(representation, &shape, true)?;
        let _scalars = self.reserve_elements::<ReferenceScalar>(inputs.len())?;
        let mut data = TensorData::uninitialized(representation, shape);
        for index in 0..count {
            let mut scalar_inputs = Vec::with_capacity(inputs.len());
            for input in inputs {
                scalar_inputs.push(match frame.value(*input) {
                    Value::Scalar(value) => *value,
                    Value::Tensor(tensor) => self.read_tensor(tensor, index)?,
                    _ => unreachable!("checked elementwise operand is not numerical"),
                });
            }
            data.write(
                index,
                apply_scalar_primitive(primitive, &scalar_inputs, *dtype)?,
            );
        }
        Ok(Value::Tensor(TensorValue::owned(data, memory)))
    }

    /// Folds one axis in ascending coordinate order exactly as
    /// [`reduce_schema`] defines: the fold starts from its identity or the
    /// first element and combines in the schema's accumulator dtype. The
    /// entry graph checks a `FirstElement*` axis nonempty before this node.
    fn eval_reduce(
        &self,
        function: &SemanticFunction,
        operation: ReduceOp,
        axis: u32,
        input: SemanticValueId,
        output: SemanticValueId,
        frame: &Frame,
    ) -> Result<Value, EvalError> {
        let input = frame.value(input).as_tensor();
        let axis = axis as usize;
        let extent = input.shape[axis];
        let tensor_output = matches!(function.value(output).ty, SemanticType::Tensor(_));
        let output_shape = if tensor_output {
            self.tensor_type(function, output, frame)?.1
        } else {
            Vec::new()
        };
        let schema = reduce_schema(
            operation,
            registry::representation_info(input.representation).decoded,
        );
        self.charge_tensor(&output_shape)?;
        let output_count: usize = output_shape.iter().product();
        let memory = if tensor_output {
            Some(self.reserve_tensor_value(registry::dense(schema.result), &output_shape, true)?)
        } else {
            None
        };
        // The reduction's decoded working results coexist with typed output
        // storage during publication; both payloads belong in the live budget.
        let _results = self.reserve_elements::<ReferenceScalar>(output_count.max(1))?;
        let _coordinates =
            self.reserve_elements::<usize>(input.shape.len() * 2 + output_shape.len() * 2)?;
        let input_strides = row_major(&input.shape);
        let output_strides = row_major(&output_shape);
        let mut results = Vec::with_capacity(output_count.max(1));
        for output_flat in 0..output_count.max(1) {
            let mut remainder = output_flat;
            let mut output_coordinate = vec![0; output_shape.len()];
            for (coordinate, stride) in output_coordinate.iter_mut().zip(&output_strides) {
                *coordinate = remainder / stride;
                remainder %= stride;
            }
            let element = |coordinate: usize| {
                let logical = output_coordinate[..axis]
                    .iter()
                    .chain(std::iter::once(&coordinate))
                    .chain(&output_coordinate[axis..])
                    .zip(&input_strides)
                    .map(|(coordinate, stride)| coordinate * stride)
                    .sum();
                self.read_tensor(input, logical)
                    .map(|value| scalar::cast(schema.accumulator, value))
            };
            let first = match schema.identity {
                ReduceIdentity::Zero => 0,
                ReduceIdentity::FirstElement | ReduceIdentity::FirstElementNonEmpty => {
                    assert!(extent > 0, "checked nonempty reduction axis is empty");
                    1
                }
            };
            let mut accumulator = match schema.identity {
                ReduceIdentity::Zero => super::tensor::scalar_from_number(schema.accumulator, 0.0),
                ReduceIdentity::FirstElement | ReduceIdentity::FirstElementNonEmpty => element(0)?,
            };
            let mut best_index = 0usize;
            for coordinate in first..extent {
                let value = element(coordinate)?;
                match operation {
                    ReduceOp::Sum => {
                        accumulator = scalar::binary(
                            crate::syntax::ast::BinaryOp::Add,
                            accumulator,
                            value,
                            Some(schema.accumulator),
                        )?
                    }
                    ReduceOp::Max => {
                        accumulator =
                            scalar::math(crate::intrinsics::MathOp::Max, &[accumulator, value])?
                    }
                    ReduceOp::Min => {
                        accumulator =
                            scalar::math(crate::intrinsics::MathOp::Min, &[accumulator, value])?
                    }
                    ReduceOp::Argmax => {
                        // Strictly greater: ties keep the smaller coordinate
                        // (`TieRule::SmallerCoordinateIndex`).
                        if scalar::binary(
                            crate::syntax::ast::BinaryOp::Gt,
                            value,
                            accumulator,
                            None,
                        )?
                        .bits()
                            != 0
                        {
                            accumulator = value;
                            best_index = coordinate;
                        }
                    }
                }
            }
            results.push(if matches!(operation, ReduceOp::Argmax) {
                ReferenceScalar::I32(
                    i32::try_from(best_index)
                        .unwrap_or_else(|_| unreachable!("argmax coordinate exceeds i32")),
                )
            } else {
                scalar::cast(schema.result, accumulator)
            });
        }
        if let Some(memory) = memory {
            let mut data = TensorData::uninitialized(registry::dense(schema.result), output_shape);
            for (index, value) in results.into_iter().enumerate() {
                data.write(index, value);
            }
            Ok(Value::Tensor(TensorValue::owned(data, memory)))
        } else {
            Ok(Value::Scalar(results[0]))
        }
    }

    fn tensor_type(
        &self,
        function: &SemanticFunction,
        value: SemanticValueId,
        frame: &Frame,
    ) -> Result<(crate::ids::RepresentationId, Vec<usize>), EvalError> {
        let SemanticType::Tensor(tensor) = &function.value(value).ty else {
            unreachable!("checked tensor operation has non-tensor output")
        };
        let _shape = self.reserve_elements::<usize>(tensor.axes.len())?;
        let shape = tensor
            .axes
            .iter()
            .map(|axis| {
                let extent = self
                    .entry
                    .arena()
                    .eval_nat(*axis, &frame.assignment)
                    .unwrap_or_else(|error| {
                        unreachable!("checked tensor extent failed over its frame: {error:?}")
                    });
                extent.to_usize().unwrap_or_else(|| {
                    unreachable!("extent of a materialized operand exceeds the address width")
                })
            })
            .collect();
        Ok((tensor.representation, shape))
    }

    fn read_tensor(
        &self,
        tensor: &TensorValue,
        logical: usize,
    ) -> Result<ReferenceScalar, EvalError> {
        self.charge_work(1)?;
        let flat = tensor.positions[logical];
        let info = registry::representation_info(tensor.representation);
        let _decode = self.reserve_elements::<ReferenceScalar>(
            registry::decode_recipe(tensor.representation, info.decoded)
                .map(|recipe| recipe.temporary_count())
                .unwrap_or(0),
        )?;
        Ok(match &tensor.backing {
            Backing::Argument(index) => self.tensors[*index].read_scalar(flat),
            Backing::Owned(data) => data.borrow().read_scalar(flat),
        })
    }

    fn write_tensor(
        &mut self,
        tensor: &TensorValue,
        logical: usize,
        value: ReferenceScalar,
    ) -> Result<(), EvalError> {
        self.charge_work(1)?;
        let flat = tensor.positions[logical];
        match &tensor.backing {
            Backing::Argument(index) => self.tensors[*index].write(flat, value),
            Backing::Owned(data) => data.borrow_mut().write(flat, value),
        }
        Ok(())
    }

    /// A store into encoded storage: whole trailing matrices of the same
    /// representation, copied as their encoded bytes (the checker admits no
    /// other store into packed storage, `registry::record_writable`).
    fn store_records(&mut self, destination: &TensorValue, source: &TensorValue) -> Result<(), EvalError> {
        let defect = |detail: &str| -> EvalError {
            OracleError::InterpreterDefect(format!("packed record store: {detail}")).into()
        };
        if source.representation != destination.representation || source.shape != destination.shape {
            return Err(defect("the value is not the selection's representation and shape"));
        }
        // The records a view selects: contiguous whole trailing matrices of
        // its backing.
        let records = |value: &TensorValue, data: &TensorData| -> Option<std::ops::Range<usize>> {
            let shape = data.shape();
            let leading = shape.len().checked_sub(2)?;
            let matrix: usize = shape[leading..].iter().product();
            let first = *value.positions.first()?;
            let count = value.positions.len();
            (value.shape.len() >= 2
                && value.shape[value.shape.len() - 2..] == shape[leading..]
                && first % matrix == 0
                && count % matrix == 0
                && value.positions.iter().copied().eq(first..first + count))
            .then(|| first / matrix..(first + count) / matrix)
        };
        let read = |value: &TensorValue, data: &mut TensorData| -> Option<Vec<u8>> {
            let range = records(value, data)?;
            data.record_bytes(range).map(|bytes| bytes.to_vec())
        };
        let bytes = match &source.backing {
            Backing::Argument(index) => read(source, &mut self.tensors[*index]),
            Backing::Owned(data) => read(source, &mut data.borrow_mut()),
        }
        .ok_or_else(|| defect("the value is not whole records"))?;
        self.charge_work(bytes.len() as u64)?;
        let write = |data: &mut TensorData| {
            let range = records(destination, data)?;
            let target = data.record_bytes(range)?;
            (target.len() == bytes.len()).then(|| target.copy_from_slice(&bytes))
        };
        match &destination.backing {
            Backing::Argument(index) => write(&mut self.tensors[*index]),
            Backing::Owned(data) => write(&mut data.borrow_mut()),
        }
        .ok_or_else(|| defect("the selection is not whole records"))
    }

    fn store_tensor(&mut self, destination: &TensorValue, source: &Value) -> Result<(), EvalError> {
        match registry::store_rule(destination.representation) {
            registry::StoreRule::Any => {}
            registry::StoreRule::Records(_) => {
                let Value::Tensor(source) = source else {
                    return Err(OracleError::InterpreterDefect("packed record store of a scalar".into()).into());
                };
                return self.store_records(destination, source);
            }
            registry::StoreRule::Refused(_) => {
                return Err(OracleError::InterpreterDefect("store into storage that takes none".into()).into());
            }
        }
        self.charge_tensor(&destination.shape)?;
        let _snapshot = self.reserve_elements::<ReferenceScalar>(destination.element_count())?;
        let values = match source {
            Value::Scalar(value) => vec![*value; destination.element_count()],
            Value::Tensor(source) => {
                assert_eq!(
                    source.shape, destination.shape,
                    "checked tensor store changes shape"
                );
                let mut values = Vec::with_capacity(source.element_count());
                for index in 0..source.element_count() {
                    values.push(self.read_tensor(source, index)?);
                }
                values
            }
            _ => unreachable!("checked tensor store source is not numerical"),
        };
        for (index, value) in values.into_iter().enumerate() {
            self.write_tensor(destination, index, value)?;
        }
        Ok(())
    }

    /// Every index was either proved in bounds by the checker or checked by
    /// the entry graph before this access.
    fn word_pair_u64_indices(
        &self,
        function: &SemanticFunction,
        node_id: crate::ids::NodeId,
        tensor: &TensorValue,
        indices: &[SemanticValueId],
        frame: &Frame,
    ) -> Result<(usize, usize), EvalError> {
        let Some((&last_index, &last_extent)) = indices.last().zip(tensor.shape.last()) else {
            unreachable!("checked aligned u64 word-pair access has no last axis")
        };
        let last = frame.value(last_index).as_nat_usize();
        if last % 2 != 0 {
            return Err(EvalError::Source(SourceFailure::at(
                function,
                node_id,
                SourceFailureCause::Check(crate::entry::CheckReason::Custom(
                    "aligned 64-bit word access requires an even last-axis index".into(),
                )),
            )));
        }
        if last + 1 >= last_extent {
            return Err(EvalError::Source(SourceFailure::at(
                function,
                node_id,
                SourceFailureCause::Check(crate::entry::CheckReason::IndexBound),
            )));
        }
        let lo = self.element_index(tensor, indices, frame)?;
        Ok((lo, lo + 1))
    }

    fn element_index(
        &self,
        tensor: &TensorValue,
        indices: &[SemanticValueId],
        frame: &Frame,
    ) -> Result<usize, EvalError> {
        if indices.len() != tensor.shape.len() {
            unreachable!("checked point access index arity differs from tensor rank")
        }
        let _strides = self.reserve_elements::<usize>(tensor.shape.len())?;
        let strides = row_major(&tensor.shape);
        let mut flat = 0usize;
        for ((index, extent), stride) in indices.iter().zip(tensor.shape.iter()).zip(strides) {
            let index = frame.value(*index).as_nat_usize();
            assert!(index < *extent, "checked point index lies outside its axis");
            flat += index * stride;
        }
        Ok(flat)
    }

    fn copy_tensor(
        &self,
        function: &SemanticFunction,
        output: SemanticValueId,
        source: &TensorValue,
        frame: &Frame,
    ) -> Result<TensorValue, EvalError> {
        let (representation, shape) = self.tensor_type(function, output, frame)?;
        self.charge_tensor(&shape)?;
        let memory = self.reserve_tensor_value(representation, &shape, true)?;
        if representation == source.representation
            && source
                .positions
                .iter()
                .copied()
                .eq(0..source.element_count())
        {
            // A prefix view can also have indices 0..len. It is an identity
            // of its backing only when the backing geometry matches the copy.
            // Check before cloning so a small view never copies a huge backing.
            let copy = |data: &TensorData| (data.shape() == shape).then(|| data.clone());
            let data = match &source.backing {
                Backing::Argument(index) => copy(&self.tensors[*index]),
                Backing::Owned(data) => copy(&data.borrow()),
            };
            if let Some(data) = data {
                return Ok(TensorValue::owned(data, memory));
            }
        }
        let RepresentationKind::Dense(dtype) = &registry::representation_info(representation).kind
        else {
            return Err(OracleError::InterpreterDefect(
                "non-dense view copy requires a complete identity packet view".into(),
            )
            .into());
        };
        if representation == source.representation {
            let mut bytes = Vec::with_capacity(source.element_count() * dtype.bytes() as usize);
            for flat in source.positions.iter().copied() {
                self.charge_work(1)?;
                match &source.backing {
                    Backing::Argument(index) => {
                        bytes.extend_from_slice(self.tensors[*index].dense_element_bytes(flat))
                    }
                    Backing::Owned(data) => {
                        bytes.extend_from_slice(data.borrow().dense_element_bytes(flat))
                    }
                }
            }
            return Ok(TensorValue::owned(
                TensorData::dense_from_bytes(*dtype, shape, bytes)
                    .expect("copied dense elements fill the view geometry"),
                memory,
            ));
        }
        let mut data = TensorData::uninitialized(representation, shape);
        for index in 0..source.element_count() {
            data.write(
                index,
                scalar::cast(*dtype, self.read_tensor(source, index)?),
            );
        }
        Ok(TensorValue::owned(data, memory))
    }

    fn apply_view(
        &self,
        transform: &ViewTransform,
        extents: &[SemanticValueId],
        mut base: TensorValue,
        frame: &Frame,
    ) -> Result<TensorValue, EvalError> {
        match transform {
            ViewTransform::Identity => Ok(base),
            ViewTransform::Plane { .. } => Err(OracleError::InterpreterDefect(
                "raw packed planes have no portable reference value".into(),
            )
            .into()),
            ViewTransform::Reshape { axes } => {
                assert_eq!(
                    axes.len(),
                    extents.len(),
                    "checked reshape extent arity changed"
                );
                let memory = Rc::new(self.reserve_elements::<usize>(axes.len())?);
                let shape = extents
                    .iter()
                    .map(|extent| frame.value(*extent).as_nat_usize())
                    .collect::<Vec<_>>();
                if shape.iter().product::<usize>() != base.element_count() {
                    unreachable!("checked reshape changes element count")
                }
                base.shape = Rc::new(shape);
                base.memory.shape = memory;
                Ok(base)
            }
            ViewTransform::Transpose { permutation } => {
                self.charge_tensor(&base.shape)?;
                let shape_memory = Rc::new(self.reserve_elements::<usize>(base.shape.len())?);
                let positions_memory =
                    Rc::new(self.reserve_elements::<usize>(base.element_count())?);
                let _coordinates = self.reserve_elements::<usize>(base.shape.len() * 4)?;
                let old_shape = base.shape.clone();
                let old_strides = row_major(&old_shape);
                let new_shape = permutation
                    .iter()
                    .map(|axis| old_shape[*axis as usize])
                    .collect::<Vec<_>>();
                let new_strides = row_major(&new_shape);
                let mut positions = Vec::with_capacity(base.element_count());
                for flat in 0..base.element_count() {
                    let mut remainder = flat;
                    let mut new_coordinate = vec![0; new_shape.len()];
                    for (coordinate, stride) in new_coordinate.iter_mut().zip(&new_strides) {
                        *coordinate = remainder / stride;
                        remainder %= stride;
                    }
                    let mut old_coordinate = vec![0; old_shape.len()];
                    for (new_axis, old_axis) in permutation.iter().enumerate() {
                        old_coordinate[*old_axis as usize] = new_coordinate[new_axis];
                    }
                    let old_flat = old_coordinate
                        .iter()
                        .zip(&old_strides)
                        .map(|(a, b)| a * b)
                        .sum::<usize>();
                    positions.push(base.positions[old_flat]);
                }
                base.shape = Rc::new(new_shape);
                base.positions = Rc::new(positions);
                base.memory.shape = shape_memory;
                base.memory.positions = positions_memory;
                Ok(base)
            }
            ViewTransform::Slice { axes } => {
                let _choices = self.reserve_elements::<std::ops::Range<usize>>(base.shape.len())?;
                let _coordinates = self.reserve_elements::<usize>(base.shape.len() * 2)?;
                let shape_memory = Rc::new(self.reserve_elements::<usize>(base.shape.len())?);
                let old_shape = base.shape.clone();
                let old_strides = row_major(&old_shape);
                let mut choices = Vec::with_capacity(old_shape.len());
                let mut output_shape = Vec::with_capacity(old_shape.len());
                for (axis, transform) in axes.iter().enumerate() {
                    let extent = old_shape[axis];
                    match transform {
                        crate::entry::SliceAxis::Full => {
                            self.charge_work(extent as u64)?;
                            choices.push(0..extent);
                            output_shape.push(extent);
                        }
                        crate::entry::SliceAxis::Point { value, .. } => {
                            let value = self.scalar_ref(value, frame);
                            choices.push(value..value + 1);
                        }
                        crate::entry::SliceAxis::Range { start, end, .. } => {
                            let start = start
                                .as_ref()
                                .map(|value| self.scalar_ref(value, frame))
                                .unwrap_or(0);
                            let end = end
                                .as_ref()
                                .map(|value| self.scalar_ref(value, frame))
                                .unwrap_or(extent);
                            self.charge_work(end.saturating_sub(start) as u64)?;
                            choices.push(start..end);
                            output_shape.push(end - start);
                        }
                    }
                }
                for extent in &old_shape[axes.len()..] {
                    self.charge_work(*extent as u64)?;
                    choices.push(0..*extent);
                    output_shape.push(*extent);
                }
                self.charge_tensor(&output_shape)?;
                let positions_memory =
                    Rc::new(self.reserve_elements::<usize>(output_shape.iter().product())?);
                let mut positions = Vec::with_capacity(output_shape.iter().product());
                enumerate_coordinates(
                    &choices,
                    0,
                    &mut Vec::with_capacity(old_shape.len()),
                    &mut |coordinate| {
                        let old_flat = coordinate
                            .iter()
                            .zip(&old_strides)
                            .map(|(a, b)| a * b)
                            .sum::<usize>();
                        positions.push(base.positions[old_flat]);
                    },
                );
                base.shape = Rc::new(output_shape);
                base.positions = Rc::new(positions);
                base.memory.shape = shape_memory;
                base.memory.positions = positions_memory;
                Ok(base)
            }
        }
    }

    /// A slice endpoint. The entry graph checks endpoints against the axis
    /// extent, so every endpoint is an address.
    fn scalar_ref(&self, value: &ScalarRef, frame: &Frame) -> usize {
        match value {
            ScalarRef::Static(value) => self
                .entry
                .arena()
                .eval_nat(*value, &frame.assignment)
                .unwrap_or_else(|error| {
                    unreachable!("checked slice bound failed over its frame: {error:?}")
                })
                .to_usize()
                .unwrap_or_else(|| unreachable!("checked slice bound exceeds the address width")),
            ScalarRef::Value(value) => frame.value(*value).as_nat_usize(),
        }
    }

    fn convert_representation(
        &self,
        conversion: RepresentationConversionId,
        source: &TensorValue,
        lead_bytes: usize,
    ) -> Result<TensorValue, EvalError> {
        let conversion = registry::representation_conversion_info(conversion);
        if source.representation != conversion.source {
            unreachable!("checked representation conversion source mismatch")
        }
        if !source
            .positions
            .iter()
            .copied()
            .eq(0..source.element_count())
        {
            unreachable!("representation conversion source is not a complete tensor")
        }
        let memory = self.reserve_tensor_value(conversion.destination, &source.shape, true)?;
        match &source.backing {
            Backing::Argument(index) => convert_owned_encoded(
                conversion.id,
                source.shape.to_vec(),
                &self.tensors[*index],
                lead_bytes,
                memory,
            ),
            Backing::Owned(data) => convert_owned_encoded(
                conversion.id,
                source.shape.to_vec(),
                &data.borrow(),
                lead_bytes,
                memory,
            ),
        }
    }
}

/// Binds `region`'s parameters in `frame`, a scope of the frame that holds
/// `captures`, to the captured values.
fn bind_region_parameters(
    function: &SemanticFunction,
    region: crate::ids::RegionId,
    captures: &[SemanticValueId],
    frame: &mut Frame,
) {
    let parameters = function.region(region).parameters();
    if parameters.len() != captures.len() {
        unreachable!("checked region capture arity mismatch")
    }
    let values = captures
        .iter()
        .map(|capture| frame.value(*capture).clone())
        .collect::<Vec<_>>();
    for (parameter, value) in parameters.iter().zip(values) {
        frame.bind(*parameter, value);
    }
}

fn convert_owned_encoded(
    conversion: RepresentationConversionId,
    shape: Vec<usize>,
    source: &TensorData,
    lead_bytes: usize,
    memory: super::value::TensorMemory,
) -> Result<TensorValue, EvalError> {
    let (representation, _, source_bytes) = source
        .encoded_parts()
        .unwrap_or_else(|| unreachable!("representation conversion source is not encoded"));
    let conversion = registry::representation_conversion_info(conversion);
    if representation != conversion.source {
        unreachable!("checked representation conversion source mismatch")
    }
    let expected = TensorData::encoded_byte_len(conversion.source, &shape).map_err(|detail| {
        EvalError::from(OracleError::InterpreterDefect(format!(
            "repack source byte length: {detail}"
        )))
    })?;
    let end = lead_bytes.checked_add(expected).ok_or_else(|| {
        EvalError::from(OracleError::InterpreterDefect(format!(
            "repack lead byte offset overflow: lead={lead_bytes}, expected={expected}"
        )))
    })?;
    let payload = source_bytes.get(lead_bytes..end).ok_or_else(|| {
        EvalError::from(OracleError::InterpreterDefect(format!(
            "repack lead byte offset out of bounds: lead={lead_bytes}, expected={expected}, len={}",
            source_bytes.len()
        )))
    })?;
    let destination = repack_bytes(conversion.id, &shape, payload);
    Ok(TensorValue::owned(
        TensorData::encoded(conversion.destination, shape, destination)
            .expect("registered conversion fills the destination storage"),
        memory,
    ))
}

/// The canonical destination bytes of registered conversion `conversion`
/// applied to the canonical source bytes of a tensor of `shape`: every source
/// packet through the recipe into the destination representation's packet
/// form ([`packet_forms`]), then placed by the destination layout.
pub(crate) fn repack_bytes(
    conversion: RepresentationConversionId,
    shape: &[usize],
    source_bytes: &[u8],
) -> Vec<u8> {
    let conversion = registry::representation_conversion_info(conversion);
    let extents = shape
        .iter()
        .map(|extent| *extent as u64)
        .collect::<Vec<_>>();
    let forms = packet_forms(conversion, &extents, source_bytes);
    place_forms(conversion, &extents, forms)
}

/// `forms`, the packet forms of a tensor of `extents` one after another,
/// placed by `conversion`'s destination layout.
pub(crate) fn place_forms(
    conversion: &RepresentationConversion,
    extents: &[u64],
    forms: Vec<u8>,
) -> Vec<u8> {
    match conversion.destination_layout {
        ConversionLayout::Rows(layout) => layout.place(extents, &forms),
        ConversionLayout::Packet(_) => forms,
    }
}

/// The packet forms through `conversion`'s recipe of the packets of
/// `source_bytes`, the bytes of a source tensor of `extents`, one after
/// another: each packet's bytes where the source lays them
/// (`SourceMatrices::packets`).
pub(crate) fn packet_forms(
    conversion: &RepresentationConversion,
    extents: &[u64],
    source_bytes: &[u8],
) -> Vec<u8> {
    let packets = conversion
        .source_layout
        .matrices(extents)
        .expect("a source tensor's extents")
        .packets(source_bytes);
    forms_of_packets(conversion, &packets)
}

/// The packet forms through `conversion`'s recipe of `source_bytes`, whole
/// source packets one after another, each its bytes in order.
pub(crate) fn forms_of_packets(conversion: &RepresentationConversion, source_bytes: &[u8]) -> Vec<u8> {
    let source_layout = conversion.source_layout;
    let destination_layout = conversion.destination_layout.packet();
    let packet_count = source_bytes.len() / source_layout.packet_size as usize;
    let mut destination = vec![0u8; packet_count * destination_layout.packet_size as usize];
    for packet in 0..packet_count {
        let source_packet = &source_bytes[packet * source_layout.packet_size as usize
            ..(packet + 1) * source_layout.packet_size as usize];
        let destination_packet = &mut destination[packet * destination_layout.packet_size as usize
            ..(packet + 1) * destination_layout.packet_size as usize];
        for (plane, recipe) in destination_layout
            .planes
            .iter()
            .zip(&conversion.recipe.planes)
        {
            let plane_bytes = &mut destination_packet
                [plane.offset as usize..plane.offset as usize + plane.bytes_per_group as usize];
            match recipe {
                PlaneRepackRecipe::BitRoutes(routes) => {
                    for (destination_bit, source_bit) in routes.iter().enumerate() {
                        let bit = source_bit.map_or(0, |source_bit| {
                            read_bits(source_packet, source_bit as usize, 1)
                        });
                        write_bits(plane_bytes, destination_bit, 1, bit);
                    }
                }
                PlaneRepackRecipe::DenseValues(expressions) => {
                    for (index, expression) in expressions.iter().enumerate() {
                        let value = eval_repack(expression, source_packet);
                        let width = plane.storage_dtype.bytes() as usize;
                        let bytes = &mut plane_bytes[index * width..(index + 1) * width];
                        let value = scalar::cast(plane.storage_dtype, value);
                        bytes.copy_from_slice(&value.bits().to_le_bytes()[..width]);
                    }
                }
                PlaneRepackRecipe::PackedEntries(expressions) => {
                    let bits = plane.entry_bits;
                    for (entry, expression) in expressions.iter().enumerate() {
                        let value =
                            scalar::cast(DType::I32, eval_repack(expression, source_packet));
                        write_bits(plane_bytes, entry * bits as usize, bits, value.bits() as u32);
                    }
                }
            }
        }
    }
    destination
}

fn eval_repack(expression: &RepackExpr, source: &[u8]) -> ReferenceScalar {
    use crate::syntax::ast::BinaryOp;
    match expression {
        RepackExpr::SourceBits { bit, width } => {
            ReferenceScalar::U32(read_bits(source, *bit as usize, u32::from(*width)))
        }
        RepackExpr::F16ToF32(value) => scalar::cast(
            DType::F32,
            ReferenceScalar::F16(eval_repack(value, source).bits() as u16),
        ),
        RepackExpr::ScaleF32 { value, exponent } => scalar::binary(
            BinaryOp::Mul,
            eval_repack(value, source),
            ReferenceScalar::F32(2f32.powi(i32::from(*exponent)).to_bits()),
            Some(DType::F32),
        )
        .unwrap(),
        RepackExpr::Lookup { index, table } => {
            let index = scalar::cast(DType::I32, eval_repack(index, source)).bits();
            ReferenceScalar::I32(table.values()[index as usize])
        }
    }
}

fn same_backing(left: &TensorValue, right: &TensorValue) -> bool {
    match (&left.backing, &right.backing) {
        (Backing::Argument(left), Backing::Argument(right)) => left == right,
        (Backing::Owned(left), Backing::Owned(right)) => std::rc::Rc::ptr_eq(left, right),
        _ => false,
    }
}

fn scalar_dtype(ty: &SemanticType) -> DType {
    match ty {
        SemanticType::Scalar(dtype) => *dtype,
        SemanticType::Index { .. } => DType::I32,
        _ => unreachable!("checked scalar operation has non-scalar type"),
    }
}

fn scalar_symbol(value: ReferenceScalar) -> SymbolValue {
    match value {
        ReferenceScalar::F32(bits) => SymbolValue::F32(f32::from_bits(bits)),
        ReferenceScalar::F16(bits) => SymbolValue::F16(bits),
        ReferenceScalar::BF16(bits) => SymbolValue::BF16(bits),
        ReferenceScalar::I32(value) => SymbolValue::I32(value),
        ReferenceScalar::U32(value) => SymbolValue::U32(value),
        ReferenceScalar::U64(value) => SymbolValue::U64(value),
        ReferenceScalar::Bool(value) => SymbolValue::Bool(value),
    }
}

#[cfg(test)]
mod runtime_symbol_tests {
    use super::*;
    use crate::ids::{FunctionId, ProgramId};

    #[test]
    fn runtime_publications_preserve_scalar_payloads_and_quantity_versions() {
        let mut arena = ExprArena::new();
        let function = FunctionId::new(ProgramId::fresh(), 0);
        let scalars = [
            ReferenceScalar::F32(0x8000_0000),
            ReferenceScalar::F32(0x7fc0_1234),
            ReferenceScalar::F16(0xfe12),
            ReferenceScalar::BF16(0xffc1),
            ReferenceScalar::Bool(true),
            ReferenceScalar::I32(i32::MIN),
            ReferenceScalar::U32(u32::MAX),
            ReferenceScalar::U64(u64::MAX - 1),
        ];
        let publications: Vec<_> = scalars
            .iter()
            .enumerate()
            .map(|(index, scalar)| {
                let id = SemanticValueId::new(function, u32::try_from(index).unwrap());
                let (symbol, _) = arena.runtime_scalar_value(id, scalar.dtype());
                (id, symbol, *scalar)
            })
            .collect();
        let quantity_id = SemanticValueId::new(function, u32::try_from(scalars.len()).unwrap());
        let (quantity_symbol, quantity) = arena.runtime_value(quantity_id);
        let mut frame = Frame::new(runtime_symbols(&arena), Assignment::new());
        for (id, symbol, scalar) in publications {
            frame.bind(id, Value::Scalar(scalar));
            assert_eq!(
                frame.assignment.get(symbol).unwrap().try_word64().unwrap(),
                scalar_symbol(scalar).try_word64().unwrap()
            );
            assert!(matches!(frame.value(id), Value::Scalar(actual) if *actual == scalar));
        }
        let large = BigInt::from(1u32) << 96usize;
        frame.bind(quantity_id, Value::Integer(large.clone()));
        assert_eq!(arena.eval_int(quantity, &frame.assignment).unwrap(), large);
        // Reached loop values replace the previous publication in this frame.
        frame.bind(quantity_id, Value::Index(7u32.into()));
        assert_eq!(
            frame.assignment.get(quantity_symbol),
            Some(SymbolValue::Int(7u32.into()))
        );
        assert_eq!(
            arena.eval_int(quantity, &frame.assignment).unwrap(),
            BigInt::from(7u32)
        );
    }
}

fn word_literal(dtype: DType, value: &BigInt) -> ReferenceScalar {
    assert!(
        dtype.is_int(),
        "checked quantity conversion targets a non-word dtype"
    );
    let mask = BigInt::from(u64::MAX >> (64 - 8 * dtype.bytes()));
    let bits = (value & mask)
        .to_u64()
        .expect("masked mathematical integer fits one word");
    ReferenceScalar::from_bits(dtype, bits)
}

fn apply_scalar_primitive(
    primitive: &PrimitiveId,
    arguments: &[ReferenceScalar],
    output: DType,
) -> Result<ReferenceScalar, EvalError> {
    match primitive {
        PrimitiveId::Constant(value) => {
            assert_eq!(
                value.dtype(),
                output,
                "checked constant type differs from its payload"
            );
            Ok(*value)
        }
        PrimitiveId::Unary(operation) => {
            scalar::unary(*operation, arguments[0]).map_err(Into::into)
        }
        PrimitiveId::Binary(operation) => {
            scalar::binary(*operation, arguments[0], arguments[1], Some(output)).map_err(Into::into)
        }
        PrimitiveId::Cast(dtype) => Ok(scalar::cast(*dtype, arguments[0])),
        PrimitiveId::Bitcast(dtype) => Ok(ReferenceScalar::from_bits(*dtype, arguments[0].bits())),
        PrimitiveId::Math(operation) => scalar::math(*operation, arguments).map_err(Into::into),
        PrimitiveId::Select => Ok(if arguments[0].bits() != 0 {
            arguments[1]
        } else {
            arguments[2]
        }),
        PrimitiveId::Symbolic(_)
        | PrimitiveId::TuplePack
        | PrimitiveId::TupleGet(_)
        | PrimitiveId::RangeMake
        | PrimitiveId::RangeStart
        | PrimitiveId::RangeEnd
        | PrimitiveId::TensorAlloc
        | PrimitiveId::Fill(_)
        | PrimitiveId::Copy
        | PrimitiveId::RepresentationConvert(_)
        | PrimitiveId::Transpose
        | PrimitiveId::Reshape
        | PrimitiveId::SliceView { .. }
        | PrimitiveId::QuantizedComponentRead { .. }
        | PrimitiveId::ElementRead { .. }
        | PrimitiveId::Extent { .. }
        | PrimitiveId::Operands
        | PrimitiveId::Atomic { .. }
        | PrimitiveId::Reduce { .. } => {
            unreachable!("non-scalar primitive occurs in a checked elementwise node")
        }
    }
}

fn enumerate_coordinates(
    choices: &[std::ops::Range<usize>],
    axis: usize,
    coordinate: &mut Vec<usize>,
    visit: &mut dyn FnMut(&[usize]),
) {
    if axis == choices.len() {
        visit(coordinate);
        return;
    }
    for value in choices[axis].clone() {
        coordinate.push(value);
        enumerate_coordinates(choices, axis + 1, coordinate, visit);
        coordinate.pop();
    }
}
