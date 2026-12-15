use super::*;

/// Identity for move semantics. All slices of a pending leaf borrow the same
/// owner. External handles stay alive in the node arguments until run or close.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum TensorSource {
    External(usize),
    Pending(usize, usize),
}

#[derive(Clone)]
pub struct Pending {
    workflow: usize,
    node: usize,
    leaf: usize,
    ty: SignatureType,
    slice: Option<(u64, u64)>,
}

impl Pending {
    pub fn signature(&self) -> &SignatureType {
        &self.ty
    }

    pub fn slice(&self, start: u64, end: u64) -> Result<Self, Error> {
        if !matches!(self.ty, SignatureType::Tensor { rank, .. } if rank > 0)
            || end < start
            || self.slice.is_some()
        {
            return Err(Error::new(
                "TypeError",
                "pending slices require a rank-positive tensor and explicit nonnegative bounds; nested slices are unsupported",
            ));
        }
        let mut result = self.clone();
        result.slice = Some((start, end));
        Ok(result)
    }
}

#[derive(Clone)]
pub enum WorkflowValue {
    External(Value),
    Pending(Pending),
    Move(Pending),
    Tuple(Vec<WorkflowValue>),
    Unit,
}

struct Node {
    kernel: Arc<Kernel>,
    args: Vec<WorkflowValue>,
}

/// Checked dynamic workflow composing compiled Seismic kernels with explicit
/// `Pending` dataflow edges, leading slices, and move-ownership tracking.
pub struct Workflow {
    id: usize,
    /// What its runs allocate through.
    charges: super::super::Charges,
    nodes: Vec<Node>,
    closed: bool,
    moved: BTreeSet<TensorSource>,
}

impl Workflow {
    pub fn new(charges: &super::super::Charges) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(1);
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            charges: charges.share(),
            nodes: Vec::new(),
            closed: false,
            moved: BTreeSet::new(),
        }
    }

    pub fn close(&mut self) {
        self.closed = true;
        self.nodes.clear();
    }

    pub fn enqueue(
        &mut self,
        kernel: Arc<Kernel>,
        args: Vec<WorkflowValue>,
    ) -> Result<WorkflowValue, Error> {
        if self.closed {
            return Err(Error::new("WorkflowError", "workflow is closed"));
        }
        if kernel.is_native() || !kernel.device().same_device(&self.charges.device()) {
            return Err(Error::new(
                "WorkflowError",
                "workflow requires compiled kernels on its opened device",
            ));
        }
        if args.len() != kernel.function.parameters().len() {
            return Err(Error::new("TypeError", "wrong argument count"));
        }
        let mut uses = BTreeMap::new();
        for ((_, ty), v) in kernel.function.parameters().iter().zip(&args) {
            validate(self, &kernel, ty, v, &mut uses)?;
        }
        let node = self.nodes.len();
        let mut leaf = 0;
        let result = pending_tree(
            kernel.function.result_type(),
            kernel.formed.prepared().bindings(),
            self.id,
            node,
            &mut leaf,
        );
        self.nodes.push(Node { kernel, args });
        self.moved.extend(
            uses.into_iter()
                .filter_map(|(source, access)| (access == TensorAccess::Owned).then_some(source)),
        );
        Ok(result)
    }

    fn record_use(
        &self,
        source: TensorSource,
        access: TensorAccess,
        uses: &mut BTreeMap<TensorSource, TensorAccess>,
    ) -> Result<(), Error> {
        if self.moved.contains(&source) {
            return Err(Error::new(
                "WorkflowError",
                "tensor was already moved in this workflow",
            ));
        }
        // An owned argument must be the sole use of its owner in this call,
        // independently of the order of parameters and tuple leaves.
        if uses
            .insert(source, access)
            .is_some_and(|prior| prior == TensorAccess::Owned || access == TensorAccess::Owned)
        {
            return Err(Error::new(
                "WorkflowError",
                "cannot move a tensor used by another argument",
            ));
        }
        Ok(())
    }

    /// Run once in enqueue order. Before issuing any work, recheck external
    /// bindings and ownership across the graph under their storage gates.
    /// Each dispatch commits its own moves at issue. A later failure leaves
    /// previously issued work and its moves in effect.
    pub fn run(&mut self, outputs: WorkflowValue) -> Result<WorkflowValue, Error> {
        if std::mem::replace(&mut self.closed, true) {
            return Err(Error::new("WorkflowError", "workflow is closed"));
        }
        let nodes = std::mem::take(&mut self.nodes);
        validate_outputs(self, &outputs)?;

        let mut tensors = Vec::new();
        for node in &nodes {
            for v in &node.args {
                collect_external_tensors(v, &mut tensors);
            }
        }
        with_locked_storages(tensors, || self.run_locked(&nodes, &outputs))
    }

    fn run_locked(&self, nodes: &[Node], outputs: &WorkflowValue) -> Result<WorkflowValue, Error> {
        // Recheck the entire graph before issuing anything. The same binder as
        // Kernel::call sees all external arguments of a node, including aliases
        // across separate tuples. Pending edges resolve only after their producer.
        for node in nodes {
            let mut bound = BoundInputs::default();
            for ((name, ty), v) in node.kernel.function.parameters().iter().zip(&node.args) {
                v.bind_external(&node.kernel, ty, &mut bound)
                    .map_err(|mut e| {
                        e.message = format!(
                            "{} argument {name}: {}",
                            node.kernel.function.name(),
                            e.message
                        );
                        e
                    })?;
            }
            // With every leaf present, the runtime can also bind the shape
            // equations and size the launch without allocating its outputs.
            if bound.leaves.len() == node.kernel.function.entry().parameters().len() {
                execution::dispatch::launch_requirements(
                    self.charges.device().inner(),
                    &node.kernel.formed,
                    &bound.dispatch(&node.kernel.function),
                )?;
            }
        }

        let mut produced = Vec::with_capacity(nodes.len());
        for node in nodes {
            let args = node
                .args
                .iter()
                .map(|arg| arg.resolve_input(&produced))
                .collect::<Result<Vec<_>, _>>()?;
            let result = node.kernel.invoke_locked(&args, &self.charges)?;
            let mut leaves = Vec::new();
            flatten_owned(result, &mut leaves);
            produced.push(leaves);
        }

        let mut cache = BTreeMap::new();
        resolve_outputs(outputs, &produced, &mut cache)
    }
}

fn pending_tree(
    ty: &SignatureType,
    elements: &StagedBindings,
    workflow: usize,
    node: usize,
    leaf: &mut usize,
) -> WorkflowValue {
    match ty {
        SignatureType::Unit => WorkflowValue::Unit,
        SignatureType::Tuple(items) => WorkflowValue::Tuple(
            items
                .iter()
                .map(|t| pending_tree(t, elements, workflow, node, leaf))
                .collect(),
        ),
        other => {
            let idx = *leaf;
            *leaf += 1;
            let resolved = resolve_signature_elements(other, elements);
            WorkflowValue::Pending(Pending {
                workflow,
                node,
                leaf: idx,
                ty: resolved,
                slice: None,
            })
        }
    }
}

fn resolve_signature_elements(ty: &SignatureType, elements: &StagedBindings) -> SignatureType {
    match ty {
        SignatureType::Tensor {
            access,
            rank,
            element: ElementSummary::Parameter(name),
        } => SignatureType::Tensor {
            access: *access,
            rank: *rank,
            element: ElementSummary::Fixed(
                Element::from_id(elements.reprs[name]).name().to_owned(),
            ),
        },
        other => other.clone(),
    }
}

fn validate(
    workflow: &Workflow,
    kernel: &Kernel,
    ty: &SignatureType,
    v: &WorkflowValue,
    uses: &mut BTreeMap<TensorSource, TensorAccess>,
) -> Result<(), Error> {
    match (ty, v) {
        (SignatureType::Unit, WorkflowValue::Unit)
        | (SignatureType::Unit, WorkflowValue::External(Value::Unit)) => Ok(()),
        (SignatureType::Tuple(types), WorkflowValue::Tuple(values))
            if types.len() == values.len() =>
        {
            for (t, v) in types.iter().zip(values) {
                validate(workflow, kernel, t, v, uses)?;
            }
            Ok(())
        }
        (SignatureType::Tuple(types), WorkflowValue::External(Value::Tuple(values)))
            if types.len() == values.len() =>
        {
            for (t, v) in types.iter().zip(values) {
                validate(
                    workflow,
                    kernel,
                    t,
                    &WorkflowValue::External(v.clone()),
                    uses,
                )?;
            }
            Ok(())
        }
        (
            SignatureType::Tensor {
                access,
                rank,
                element,
            },
            WorkflowValue::Pending(p) | WorkflowValue::Move(p),
        ) => {
            if p.workflow != workflow.id {
                return Err(Error::new(
                    "WorkflowError",
                    "pending value belongs to another workflow",
                ));
            }
            workflow.record_use(TensorSource::Pending(p.node, p.leaf), *access, uses)?;
            let owned = *access == TensorAccess::Owned;
            if owned != matches!(v, WorkflowValue::Move(_)) {
                return Err(Error::new(
                    "TypeError",
                    if owned {
                        "owned tensor requires move(pending)"
                    } else {
                        "borrowed tensor cannot accept a move"
                    },
                ));
            }
            if owned && p.slice.is_some() {
                return Err(Error::new(
                    "InvocationError",
                    "cannot move a sliced pending tensor",
                ));
            }
            let SignatureType::Tensor {
                rank: p_rank,
                element: ElementSummary::Fixed(p_elem),
                ..
            } = &p.ty
            else {
                return Err(Error::new("TypeError", "pending value is not a tensor"));
            };
            let expected = kernel.resolve_element(element)?;
            if p_rank != rank || p_elem != expected.name() {
                return Err(Error::new(
                    "InvocationError",
                    format!(
                        "expected rank {rank} {}, got rank {p_rank} {p_elem}",
                        expected.name()
                    ),
                ));
            }
            Ok(())
        }
        (ty, WorkflowValue::Pending(p)) => {
            if p.workflow != workflow.id {
                return Err(Error::new(
                    "WorkflowError",
                    "pending value belongs to another workflow",
                ));
            }
            if &p.ty != ty {
                return Err(Error::new(
                    "TypeError",
                    "pending value does not match parameter type",
                ));
            }
            Ok(())
        }
        (_, WorkflowValue::Move(_)) => Err(Error::new(
            "TypeError",
            "move is only valid for owned tensor parameters",
        )),
        (
            SignatureType::Tensor { access, .. },
            WorkflowValue::External(ext @ (Value::Tensor(t) | Value::Move(t))),
        ) => {
            let source = TensorSource::External(Arc::as_ptr(&t.0) as usize);
            workflow.record_use(source, *access, uses)?;
            kernel.tensor_arg(ty, ext)?;
            Ok(())
        }
        (ty, WorkflowValue::External(Value::Scalar(s))) if s.matches(ty) => Ok(()),
        _ => Err(Error::new(
            "TypeError",
            "workflow argument does not match the checked signature",
        )),
    }
}

fn validate_outputs(workflow: &Workflow, outputs: &WorkflowValue) -> Result<(), Error> {
    match outputs {
        WorkflowValue::Unit => Ok(()),
        WorkflowValue::Tuple(items) => {
            for item in items {
                validate_outputs(workflow, item)?;
            }
            Ok(())
        }
        WorkflowValue::Pending(p) => {
            if p.workflow != workflow.id {
                return Err(Error::new(
                    "WorkflowError",
                    "output pending value belongs to another workflow",
                ));
            }
            if workflow
                .moved
                .contains(&TensorSource::Pending(p.node, p.leaf))
            {
                return Err(Error::new(
                    "WorkflowError",
                    "cannot output a pending value that was moved",
                ));
            }
            Ok(())
        }
        _ => Err(Error::new(
            "TypeError",
            "workflow run outputs must be pending values",
        )),
    }
}

fn collect_external_tensors<'a>(v: &'a WorkflowValue, out: &mut Vec<&'a Tensor>) {
    match v {
        WorkflowValue::External(val) => collect_tensors(val, out),
        WorkflowValue::Tuple(items) => {
            for item in items {
                collect_external_tensors(item, out);
            }
        }
        WorkflowValue::Pending(_) | WorkflowValue::Move(_) | WorkflowValue::Unit => {}
    }
}

impl WorkflowValue {
    fn bind_external(
        &self,
        kernel: &Kernel,
        ty: &SignatureType,
        bound: &mut BoundInputs,
    ) -> Result<(), Error> {
        match self {
            Self::External(v) => kernel.bind_input(ty, v, bound),
            Self::Tuple(values) => {
                let SignatureType::Tuple(types) = ty else {
                    unreachable!("tuple argument checked at enqueue")
                };
                for (ty, value) in types.iter().zip(values) {
                    value.bind_external(kernel, ty, bound)?;
                }
                Ok(())
            }
            Self::Unit | Self::Pending(_) | Self::Move(_) => Ok(()),
        }
    }

    fn resolve_input(&self, produced: &[Vec<Value>]) -> Result<Value, Error> {
        match self {
            Self::Unit => Ok(Value::Unit),
            Self::External(v) => Ok(v.clone()),
            Self::Tuple(items) => items
                .iter()
                .map(|item| item.resolve_input(produced))
                .collect::<Result<_, _>>()
                .map(Value::Tuple),
            Self::Pending(p) => p.resolve(produced),
            Self::Move(p) => {
                let Value::Tensor(tensor) = p.resolve(produced)? else {
                    unreachable!("only tensor leaves can be moved")
                };
                Ok(Value::Move(tensor))
            }
        }
    }
}

impl Pending {
    fn resolve(&self, produced: &[Vec<Value>]) -> Result<Value, Error> {
        // Pending identities are private and only accepted within their
        // producing workflow. Every edge points to an earlier node.
        let value = &produced[self.node][self.leaf];
        let Some((start, end)) = self.slice else {
            return Ok(value.clone());
        };
        let Value::Tensor(tensor) = value else {
            unreachable!("only tensor leaves can be sliced")
        };
        Ok(Value::Tensor(tensor.slice_locked(start, end)?))
    }
}

fn flatten_owned(v: Value, out: &mut Vec<Value>) {
    match v {
        Value::Unit => {}
        Value::Tuple(items) => {
            for item in items {
                flatten_owned(item, out);
            }
        }
        other => out.push(other),
    }
}

fn resolve_outputs(
    outputs: &WorkflowValue,
    produced: &[Vec<Value>],
    cache: &mut BTreeMap<(usize, usize, Option<(u64, u64)>), Value>,
) -> Result<WorkflowValue, Error> {
    match outputs {
        WorkflowValue::Unit => Ok(WorkflowValue::Unit),
        WorkflowValue::Tuple(items) => Ok(WorkflowValue::Tuple(
            items
                .iter()
                .map(|item| resolve_outputs(item, produced, cache))
                .collect::<Result<_, _>>()?,
        )),
        WorkflowValue::Pending(p) => {
            let key = (p.node, p.leaf, p.slice);
            if let Some(cached) = cache.get(&key) {
                return Ok(WorkflowValue::External(cached.clone()));
            }
            let resolved = p.resolve(produced)?;
            cache.insert(key, resolved.clone());
            Ok(WorkflowValue::External(resolved))
        }
        _ => Err(Error::new(
            "TypeError",
            "workflow run outputs must be pending values",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_pending_edges_reorder_and_reuse_result_leaves() {
        let signature = SignatureType::Tuple(vec![
            SignatureType::Unit,
            SignatureType::Tuple(vec![SignatureType::Scalar(DType::I32), SignatureType::Unit]),
            SignatureType::Scalar(DType::U32),
        ]);
        let mut leaf_count = 0;
        let WorkflowValue::Tuple(outer) = pending_tree(
            &signature,
            &StagedBindings::default(),
            1,
            0,
            &mut leaf_count,
        ) else {
            panic!("expected tuple")
        };
        let WorkflowValue::Tuple(inner) = &outer[1] else {
            panic!("expected nested tuple")
        };
        assert_eq!(leaf_count, 2);

        let mut leaves = Vec::new();
        flatten_owned(
            Value::Tuple(vec![
                Value::Unit,
                Value::Tuple(vec![Value::Scalar(Scalar::I32(-3)), Value::Unit]),
                Value::Scalar(Scalar::U32(8)),
            ]),
            &mut leaves,
        );
        let args = WorkflowValue::Tuple(vec![
            outer[2].clone(),
            WorkflowValue::Tuple(vec![inner[0].clone(), outer[0].clone()]),
            outer[2].clone(),
        ]);
        let Value::Tuple(values) = args.resolve_input(&[leaves]).unwrap() else {
            panic!("expected tuple")
        };
        assert!(matches!(values.as_slice(), [
            Value::Scalar(Scalar::U32(8)),
            Value::Tuple(pair),
            Value::Scalar(Scalar::U32(8))
        ] if matches!(pair.as_slice(), [Value::Scalar(Scalar::I32(-3)), Value::Unit])));
    }
}
