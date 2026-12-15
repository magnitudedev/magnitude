//! Backward precision demand from schema leaves to the arithmetic producing them.
//! Shared computation inherits both demands without aliasing its outputs.
use super::*;
use crate::analysis::{self, IrVisitor};
use seismic_lang::precision::Finite;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Value {
    Tensor(TensorId),
    // One read can observe multiple writes. A write to a wider view does
    // not itself read the rest of that view.
    Read(TensorId),
    Scalar(ValId),
    Control(StmtId),
    State(StmtId, usize),
    Lease(LeaseValId),
}

impl Value {
    fn param(param: &RegionParam) -> Self {
        match param {
            RegionParam::Scalar(v, _) => Self::Scalar(*v),
            RegionParam::Tensor(t) => Self::Tensor(*t),
        }
    }
}

/// Direct dependencies only. A subtree read set would make every write in a
/// branch depend on the data of every other write, including independent ones.
#[derive(Clone, Default)]
struct Inputs(Vec<Value>);

impl IrVisitor for Inputs {
    fn visit_pure_expr(&mut self, expr: &PureExpr) {
        if let PureExpr::Val(v) = expr {
            self.0.push(Value::Scalar(*v));
        }
        analysis::walk_pure_expr(self, expr);
    }

    fn visit_sym_expr(&mut self, expr: &SymExpr) {
        if let SymExpr::Param(v) = expr {
            self.0.push(Value::Scalar(*v));
        }
        analysis::walk_sym_expr(self, expr);
    }

    fn visit_region_value(&mut self, value: &RegionValue) {
        if let RegionValue::Tensor(t) = value {
            self.0.push(Value::Tensor(*t));
        }
        analysis::walk_region_value(self, value);
    }
}

impl Inputs {
    fn expressions<'a>(&mut self, values: impl IntoIterator<Item = &'a PureExpr>) {
        for value in values {
            self.visit_pure_expr(value);
        }
    }

    fn regions<'a>(&mut self, values: impl IntoIterator<Item = &'a RegionValue>) {
        for value in values {
            self.visit_region_value(value);
        }
    }

    fn domain(&mut self, domain: &IterationDomain) {
        match domain {
            IterationDomain::Range {
                start, end, step, ..
            } => {
                for expr in [start, end, step] {
                    self.visit_sym_expr(expr);
                }
            }
            IterationDomain::RaggedRange { start, end, .. } => self.expressions([start, end]),
            IterationDomain::SpanList {
                ranges_tensor,
                outer_indices,
                span_count,
                ..
            } => {
                self.0.push(Value::Tensor(*ranges_tensor));
                self.expressions(outer_indices);
                self.visit_sym_expr(span_count);
            }
            IterationDomain::Chained { segments, .. } => {
                for segment in segments {
                    self.domain(segment);
                }
            }
        }
    }

    fn reduction(&mut self, law: &CertifiedLaw, outputs: &mut Vec<Value>) {
        match law {
            CertifiedLaw::ScatterReduce { dst, indices, .. } => {
                outputs.push(Value::Tensor(*dst));
                self.expressions(indices);
            }
            CertifiedLaw::OnlineSoftmaxMerge {
                value_extents,
                pv_value_map,
                sink,
                ..
            } => {
                self.expressions(sink);
                for extent in value_extents {
                    self.visit_sym_expr(extent);
                }
                if let Some(map) = pv_value_map {
                    self.0.push(Value::Tensor(map.value_tensor));
                    self.0
                        .extend(map.aux_planes.iter().copied().map(Value::Tensor));
                    self.expressions(&map.value_access_map);
                    self.visit_sym_expr(&map.head_dim);
                }
            }
            CertifiedLaw::ProductMonoid { components } => {
                for component in components {
                    self.reduction(component, outputs);
                }
            }
            CertifiedLaw::Sum { .. }
            | CertifiedLaw::Prod { .. }
            | CertifiedLaw::Max { .. }
            | CertifiedLaw::Min { .. }
            | CertifiedLaw::BitAnd { .. }
            | CertifiedLaw::BitOr { .. }
            | CertifiedLaw::BitXor { .. }
            | CertifiedLaw::ArgMax { .. }
            | CertifiedLaw::ArgMin { .. }
            | CertifiedLaw::FirstMatch { .. }
            | CertifiedLaw::TopK { .. } => {}
        }
    }
}

#[derive(Default)]
struct Flow {
    inputs: HashMap<Value, Vec<Value>>,
    outputs: HashMap<StmtId, Vec<Value>>,
    demands: HashMap<Value, BTreeSet<ObservableTarget>>,
    // A source floor requires exactness even if its consumer is relaxed.
    // It is not a public result and never creates an observation obligation.
    strict: HashSet<Value>,
    weights: Vec<(StmtId, TensorId)>,
}

fn visit(
    block: &mut ComputationBlock,
    parent: Option<StmtId>,
    f: &mut impl FnMut(StmtId, &mut Statement, Option<StmtId>),
) {
    use Statement::*;
    for (id, stmt) in &mut block.stmts {
        f(*id, stmt, parent);
        match stmt {
            ParFor { body, .. } | SeqFor { body, .. } | ReduceByIndex { body, .. } => {
                visit(body, Some(*id), f)
            }
            While {
                cond_block, body, ..
            } => {
                visit(cond_block, Some(*id), f);
                visit(body, Some(*id), f);
            }
            If {
                then_block,
                else_block,
                ..
            } => {
                visit(then_block, Some(*id), f);
                visit(else_block, Some(*id), f);
            }
            Contract(spec) => {
                if let Some(ep) = &mut spec.epilogue {
                    visit(&mut ep.body, Some(*id), f);
                }
            }
            Reduce {
                element_body,
                pre_prune_body,
                ..
            } => {
                if let Some(pre) = pre_prune_body {
                    visit(pre, Some(*id), f);
                }
                visit(element_body, Some(*id), f);
            }
            Scan {
                law: RecurrenceLaw::OrderedStep { step_body, .. },
                ..
            } => visit(step_body, Some(*id), f),
            RingAwait {
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                ..
            }
            | RingStream {
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                ..
            } => {
                visit(&mut ready_arm.body, Some(*id), f);
                visit(&mut timed_out_arm.body, Some(*id), f);
                visit(&mut cancelled_arm.body, Some(*id), f);
                if let RingStream { item_body, .. } = stmt {
                    visit(item_body, Some(*id), f);
                }
            }
            _ => {}
        }
    }
}

impl Computation {
    /// Record the full return schema before composition removes local returns.
    /// Both tensor and scalar dependencies must refer to the same SSA namespace
    /// as the statements being analyzed.
    pub fn record_result_observables(
        result: &RegionValue,
        entry: Option<EntryInstanceId>,
        provenance: &mut DeclaredProvenance,
    ) {
        fn visit_result(
            value: &RegionValue,
            path: &mut Vec<u32>,
            entry: Option<EntryInstanceId>,
            provenance: &mut DeclaredProvenance,
        ) {
            let target = || {
                let leaf = if path.is_empty() {
                    ObservableTarget::result(0)
                } else {
                    ObservableTarget::ResultLeaf(path.clone())
                };
                match entry {
                    Some(id) => ObservableTarget::scoped(id.0, Some(&leaf)),
                    None => leaf,
                }
            };
            match value {
                RegionValue::Tensor(t) => provenance.record_tensor_write(t.0, target()),
                RegionValue::Scalar(expr, _) => {
                    let mut reads = Inputs::default();
                    reads.visit_pure_expr(expr);
                    let vals = reads.0.into_iter().map(|input| {
                        let Value::Scalar(v) = input else {
                            unreachable!("pure SSA operand")
                        };
                        v.0
                    });
                    provenance.scalar_results.insert(target(), vals.collect());
                }
                RegionValue::Tuple(items) => {
                    for (i, field) in items.iter().enumerate() {
                        path.push(i as u32);
                        visit_result(field, path, entry, provenance);
                        path.pop();
                    }
                }
            }
        }
        visit_result(result, &mut Vec::new(), entry, provenance);
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BitFootprint {
    start: u128,
    end: u128,
    origin: u128,
    unit_bits: u128,
    /// GCD of all nonzero axis step sizes in bits (`0` when only a single
    /// decoding granule is addressed or granule expansion covers the hull).
    stride_gcd_bits: u128,
}

impl BitFootprint {
    fn may_overlap(&self, other: &Self) -> bool {
        if self.end <= other.start || other.end <= self.start {
            return false;
        }
        let period = gcd_u128(self.stride_gcd_bits, other.stride_gcd_bits);
        if period == 0 {
            return true;
        }
        let rem = ((self.origin % period) + period - (other.origin % period)) % period;
        rem < other.unit_bits || period - rem < self.unit_bits
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodingFootprint {
    /// Zero-element view: accesses no storage bits and never overlaps any view.
    Empty,
    /// Concrete bit hull with exact decoding granule and strided residue lattice.
    Bounded(BitFootprint),
    /// Symbolic extent/stride/offset, indirect slab, or arithmetic overflow:
    /// conservatively overlaps every non-empty view of the same storage without
    /// certifying that disjoint realizations are illegal.
    Unbounded,
}

impl DecodingFootprint {
    fn from_view(view: &PhysicalView, granularity: Option<WriteGranularity>) -> Self {
        use seismic_lang::registry::{concrete_storage_units, units_bytes};
        let constant = |expr: &SymExpr| match expr {
            SymExpr::Const(value) => Some(*value),
            _ => None,
        };
        if view.extents.contains(&SymExpr::Const(0)) {
            return Self::Empty;
        }
        if view.slab.is_some() {
            return Self::Unbounded;
        }
        let Some(extents) = view
            .extents
            .iter()
            .map(|e| u64::try_from(constant(e)?).ok())
            .collect::<Option<Vec<_>>>()
        else {
            return Self::Unbounded;
        };
        let Some((units, width)) = concrete_storage_units(view.repr, &extents) else {
            return Self::Unbounded;
        };
        let Some(origin_bytes) = constant(&view.byte_offset).and_then(|v| u64::try_from(v).ok())
        else {
            return Self::Unbounded;
        };
        let mut start = origin_bytes;
        let mut end = origin_bytes;
        let mut stride_gcd_bytes = 0u128;
        if view.strides.is_empty() {
            let Some(total) = units_bytes(&units, width) else {
                return Self::Unbounded;
            };
            let Some(next_end) = end.checked_add(total) else {
                return Self::Unbounded;
            };
            end = next_end;
            if total > width {
                stride_gcd_bytes = u128::from(width);
            }
        } else {
            if units.len() != view.strides.len() {
                return Self::Unbounded;
            }
            for (count, stride) in units.into_iter().zip(&view.strides) {
                let Some(stride) = constant(stride) else {
                    return Self::Unbounded;
                };
                let Some(steps) = count.checked_sub(1) else {
                    return Self::Unbounded;
                };
                let Some(step_bytes) = stride.unsigned_abs().checked_mul(width) else {
                    return Self::Unbounded;
                };
                let Some(span) = steps.checked_mul(step_bytes) else {
                    return Self::Unbounded;
                };
                if steps > 0 && step_bytes > 0 {
                    stride_gcd_bytes = gcd_u128(stride_gcd_bytes, u128::from(step_bytes));
                }
                if stride < 0 {
                    let Some(next_start) = start.checked_sub(span) else {
                        return Self::Unbounded;
                    };
                    start = next_start;
                } else {
                    let Some(next_end) = end.checked_add(span) else {
                        return Self::Unbounded;
                    };
                    end = next_end;
                }
            }
            let Some(next_end) = end.checked_add(width) else {
                return Self::Unbounded;
            };
            end = next_end;
        }
        // Expand sub-packet views to cover any enclosing shared packed data word
        // or scale block declared by `WriteGranularity`.
        let granule_bytes = match granularity {
            Some(g) => {
                let mut bytes = width;
                if g.data_word_elems > 1 {
                    bytes = bytes.max(u64::from(g.data_word_bytes));
                }
                if let Some(scale_bytes) = g.scale_block_bytes {
                    bytes = bytes.max(u64::from(scale_bytes));
                }
                bytes
            }
            None => width,
        };
        if granule_bytes > width {
            // `PhysicalView` carries the sub-element's own `byte_offset`, not
            // the enclosing packet's storage origin (a packed tensor may start
            // at any shifted base offset, e.g. byte 8 rather than byte 0).
            // Rounding against storage zero would split a shifted packet across
            // an arbitrary boundary. Expanding by `slack = granule_bytes - width`
            // on each side gives the exact phase-invariant union of every
            // `granule_bytes` packet that can contain any `[x, x + width)` unit
            // of this view.
            let slack = granule_bytes - width;
            let expanded_start = start.saturating_sub(slack);
            let Some(expanded_end) = end.checked_add(slack) else {
                return Self::Unbounded;
            };
            let start_bits = u128::from(expanded_start) * 8;
            let end_bits = u128::from(expanded_end) * 8;
            return Self::Bounded(BitFootprint {
                start: start_bits,
                end: end_bits,
                origin: start_bits,
                unit_bits: end_bits - start_bits,
                stride_gcd_bits: 0,
            });
        }
        let Some(stride_gcd_bits) = stride_gcd_bytes.checked_mul(8) else {
            return Self::Unbounded;
        };
        Self::Bounded(BitFootprint {
            start: u128::from(start) * 8,
            end: u128::from(end) * 8,
            origin: u128::from(origin_bytes) * 8,
            unit_bits: u128::from(width) * 8,
            stride_gcd_bits,
        })
    }

    #[cfg(test)]
    fn bit_range(self) -> Option<std::ops::Range<u128>> {
        match self {
            Self::Empty => Some(0..0),
            Self::Bounded(fp) => Some(fp.start..fp.end),
            Self::Unbounded => None,
        }
    }
}

/// Half-open hull of the bits needed to decode a physical view. A packet
/// contributes its entire storage unit, including shared coefficients.
/// Symbolic addresses, indirect slabs and overflow cannot prove separation.
#[cfg(test)]
fn decoding_window(view: &PhysicalView) -> Option<std::ops::Range<u128>> {
    DecodingFootprint::from_view(view, None).bit_range()
}

struct StorageViewEntry {
    id: TensorId,
    generation: u64,
    can_write: bool,
}

impl Flow {
    fn link_overlapping_views(
        a: &StorageViewEntry,
        b: &StorageViewEntry,
        readers: &mut HashMap<TensorId, Vec<Value>>,
        provenance: &mut DeclaredProvenance,
    ) {
        match a.generation.cmp(&b.generation) {
            std::cmp::Ordering::Equal => {
                if a.can_write || b.can_write {
                    readers.entry(a.id).or_default().push(Value::Tensor(b.id));
                    readers.entry(b.id).or_default().push(Value::Tensor(a.id));
                }
                if let (Some(left), Some(right)) = (
                    provenance.tensor_writes.get(&a.id.0),
                    provenance.tensor_writes.get(&b.id.0),
                ) {
                    provenance.add_alias_group(left.iter().chain(right).cloned().collect());
                }
            }
            // Earlier generation bytes may survive into a later generation
            // unless a complete overwrite is proved, so the later read still
            // depends on the earlier version. A later overwrite never affects
            // an earlier observed version.
            std::cmp::Ordering::Less => {
                readers.entry(b.id).or_default().push(Value::Tensor(a.id));
            }
            std::cmp::Ordering::Greater => {
                readers.entry(a.id).or_default().push(Value::Tensor(b.id));
            }
        }
    }

    /// Link only reads to overlapping writers. Direct overlap is non-transitive
    /// and respects exact bit hulls, strided residue separation, shared decode
    /// granules, and monotonic storage generations.
    fn storage_aliases(&mut self, views: &[ViewDecl], provenance: &mut DeclaredProvenance) {
        let mut storage = BTreeMap::new();
        for decl in views {
            let ViewDecl::Physical {
                id,
                view,
                granularity,
                role,
                ..
            } = decl;
            if let Some(writes) = provenance.tensor_writes.get(&id.0) {
                provenance.add_alias_group(writes.clone());
            }
            let can_write =
                *role != TensorRole::Input || self.inputs.contains_key(&Value::Tensor(*id));
            let footprint = DecodingFootprint::from_view(view, Some(*granularity));
            storage.entry(view.storage.0).or_insert_with(Vec::new).push((
                footprint,
                StorageViewEntry {
                    id: *id,
                    generation: view.generation,
                    can_write,
                },
            ));
        }
        let mut readers = HashMap::<TensorId, Vec<Value>>::new();
        for group in storage.into_values().filter(|group| group.len() > 1) {
            let mut bounded = Vec::new();
            let mut unbounded = Vec::new();
            for (footprint, entry) in group {
                match footprint {
                    DecodingFootprint::Empty => {}
                    DecodingFootprint::Bounded(fp) => bounded.push((fp, entry)),
                    DecodingFootprint::Unbounded => unbounded.push(entry),
                }
            }
            bounded.sort_by_key(|(fp, _)| fp.start);
            for (index, (fp_a, a)) in bounded.iter().enumerate() {
                for (fp_b, b) in &bounded[index + 1..] {
                    if fp_b.start >= fp_a.end {
                        break;
                    }
                    if fp_a.may_overlap(fp_b) {
                        Self::link_overlapping_views(a, b, &mut readers, provenance);
                    }
                }
            }
            for (index, a) in unbounded.iter().enumerate() {
                for b in &unbounded[index + 1..] {
                    Self::link_overlapping_views(a, b, &mut readers, provenance);
                }
                for (_, b) in &bounded {
                    Self::link_overlapping_views(a, b, &mut readers, provenance);
                }
            }
        }
        if readers.is_empty() {
            return;
        }
        for input in self.inputs.values_mut().flatten() {
            if let Value::Tensor(id) = *input {
                if readers.contains_key(&id) {
                    *input = Value::Read(id);
                }
            }
        }
        for (id, mut writers) in readers {
            let read = Value::Read(id);
            let tensor = Value::Tensor(id);
            writers.push(tensor);
            self.inputs.insert(read, writers);
            if let Some(targets) = self.demands.remove(&tensor) {
                self.demands.insert(read, targets);
            }
            if self.strict.contains(&tensor) {
                self.strict.insert(read);
            }
        }
    }

    fn link(&mut self, output: Value, inputs: &Inputs) {
        self.inputs
            .entry(output)
            .or_default()
            .extend_from_slice(&inputs.0);
    }

    // Every child definition and effect points to its immediate control. Only
    // the predicate is shared. Joins and carries have their own data edges.
    fn control(&mut self, id: StmtId, inputs: Inputs) -> Inputs {
        let control = Value::Control(id);
        self.link(control, &inputs);
        Inputs(vec![control])
    }

    // A state's initial value and update feed the next step, the final
    // result and any periodic or boundary snapshot. A cycle is intentional.
    fn recurrence(
        &mut self,
        id: StmtId,
        law: &RecurrenceLaw,
        state_in: &[RegionValue],
        control: &Inputs,
    ) -> Vec<Value> {
        use Value::Tensor;
        let mut state = Vec::new();
        match law {
            RecurrenceLaw::OrderedStep {
                step_body,
                state_dtypes,
            } => {
                for i in 0..state_dtypes.len() {
                    let mut deps = control.clone();
                    deps.regions(state_in.get(i));
                    deps.regions(step_body.yields.get(i));
                    let component = Value::State(id, i);
                    self.link(component, &deps);
                    if let Some(param) = step_body.params.get(i) {
                        self.link(Value::param(param), &Inputs(vec![component]));
                    }
                    state.push(component);
                }
            }
            RecurrenceLaw::Rank1Affine {
                key_dim,
                value_dim,
                k,
                v,
                decay,
                beta,
                ..
            } => {
                let mut deps = control.clone();
                deps.regions(state_in);
                deps.visit_sym_expr(key_dim);
                deps.visit_sym_expr(value_dim);
                deps.0.extend([*k, *v, *decay, *beta].map(Tensor));
                let matrix = Value::State(id, 0);
                self.link(matrix, &deps);
                state.push(matrix);
            }
            RecurrenceLaw::DiagonalAffine {
                state_dim,
                channel_dim,
                decay,
                input_proj,
                input,
                ..
            } => {
                let mut deps = control.clone();
                deps.regions(state_in);
                deps.visit_sym_expr(state_dim);
                deps.visit_sym_expr(channel_dim);
                deps.0.extend([*decay, *input_proj, *input].map(Tensor));
                let matrix = Value::State(id, 0);
                self.link(matrix, &deps);
                state.push(matrix);
            }
        }
        state
    }

    fn statement(&mut self, id: StmtId, stmt: &Statement, parent: Option<StmtId>) {
        use Statement::*;
        use Value::{Scalar, Tensor};
        let mut inputs = Inputs::default();
        inputs.0.extend(parent.map(Value::Control));
        let mut outputs = Vec::new();
        match stmt {
            Let { dst, expr, .. } => {
                inputs.visit_pure_expr(expr);
                outputs.push(Scalar(*dst));
            }
            DivRem { dst, lhs, rhs, .. } => {
                inputs.expressions([lhs, rhs]);
                outputs.push(Scalar(*dst));
            }
            Load {
                dst,
                tensor,
                indices,
                ..
            } => {
                inputs.0.push(Tensor(*tensor));
                inputs.expressions(indices);
                outputs.push(Scalar(*dst));
            }
            Store {
                tensor,
                indices,
                value,
                ..
            } => {
                inputs.expressions(indices);
                inputs.visit_pure_expr(value);
                outputs.push(Tensor(*tensor));
            }
            Repack {
                src,
                dst,
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                inputs.0.push(Tensor(*src));
                inputs.expressions(src_batch_indices);
                inputs.expressions(src_byte_offset);
                inputs.expressions(dst_batch_indices);
                inputs.expressions(row_unit);
                inputs.visit_pure_expr(k_unit);
                outputs.push(Tensor(*dst));
            }
            If { cond, joins, .. } => {
                inputs.visit_pure_expr(cond);
                let control = self.control(id, inputs);
                for (param, left, right) in joins {
                    let mut deps = control.clone();
                    deps.regions([left, right]);
                    self.link(Value::param(param), &deps);
                    outputs.push(Value::param(param));
                }
                outputs.push(Value::Control(id));
                self.outputs.insert(id, outputs);
                return;
            }
            While { cond, carries, .. } => {
                inputs.visit_pure_expr(cond);
                let control = self.control(id, inputs);
                for (dst, _, init, next) in carries {
                    let mut deps = control.clone();
                    deps.expressions([init, next]);
                    self.link(Scalar(*dst), &deps);
                    outputs.push(Scalar(*dst));
                }
                outputs.push(Value::Control(id));
                self.outputs.insert(id, outputs);
                return;
            }
            ParFor { axes, .. } | SeqFor { axes, .. } => {
                for domain in axes {
                    inputs.domain(domain);
                }
                self.control(id, inputs);
                // A ragged bound can contain inline scalar arithmetic even
                // when there is no separate `Let` producing that bound.
                if axes
                    .iter()
                    .any(|d| !matches!(d, IterationDomain::Range { .. }))
                {
                    self.outputs.insert(id, vec![Value::Control(id)]);
                }
                return;
            }
            ReduceByIndex {
                dst,
                iter_domain,
                body,
                ..
            } => {
                inputs.domain(iter_domain);
                inputs = self.control(id, inputs);
                // Optional guard, address, contribution.
                inputs.regions(&body.yields);
                outputs.push(Tensor(*dst));
            }
            Reduce {
                iter_domain,
                law,
                pre_prune_body,
                prune,
                element_body,
                outputs: results,
                ..
            } => {
                inputs.domain(iter_domain);
                inputs = self.control(id, inputs);
                if let Some(pre) = pre_prune_body {
                    inputs.regions(&pre.yields);
                }
                if let Some(cert) = prune {
                    let PruneRule::GumbelPhiloxUpperBound {
                        base_value,
                        bounded_score,
                        ..
                    } = &cert.rule;
                    inputs
                        .0
                        .extend([Scalar(*base_value), Scalar(*bounded_score)]);
                }
                inputs.regions(&element_body.yields);
                inputs.reduction(law, &mut outputs);
                outputs.extend(results.iter().map(|o| match o {
                    ReduceOutput::Scalar { dst, .. } => Scalar(*dst),
                    ReduceOutput::Tensor { dst, .. } => Tensor(*dst),
                }));
            }
            Contract(spec) => {
                self.weights.push((id, spec.rhs.tensor));
                for axis in spec.materialized_axes().chain(&spec.k_axes) {
                    inputs.visit_sym_expr(&axis.extent);
                }
                inputs = self.control(id, inputs);
                for operand in [&spec.lhs, &spec.rhs] {
                    inputs.0.push(Tensor(operand.tensor));
                    inputs
                        .0
                        .extend(operand.aux_planes.iter().copied().map(Tensor));
                    inputs.expressions(&operand.access_map);
                    if let Some(transform) = operand.input_transform {
                        inputs.0.push(Tensor(transform.source_view));
                    }
                }
                if let Some(ep) = &spec.epilogue {
                    outputs.push(Scalar(ep.accum_val));
                }
                for (index, (dst, _)) in spec.outputs.iter().enumerate() {
                    if let Some(ep) = &spec.epilogue {
                        if ep.body.yields.len() == spec.outputs.len() {
                            let mut deps = Inputs(vec![Value::Control(id)]);
                            deps.visit_region_value(&ep.body.yields[index]);
                            self.link(Scalar(*dst), &deps);
                            continue;
                        }
                        if *dst == ep.accum_val {
                            continue;
                        }
                    }
                    outputs.push(Scalar(*dst));
                }
            }
            Scan {
                iter_domain,
                law,
                segment_reset,
                state_in,
                state_out,
                tape_outputs,
                checkpoints,
                ..
            } => {
                inputs.domain(iter_domain);
                inputs.expressions(segment_reset);
                let control = self.control(id, inputs);
                let state = self.recurrence(id, law, state_in, &control);
                for (param, component) in state_out.iter().zip(&state) {
                    self.link(Value::param(param), &Inputs(vec![*component]));
                }
                for (i, tape) in tape_outputs.iter().enumerate() {
                    let mut deps = control.clone();
                    deps.expressions(&tape.indices);
                    match law {
                        RecurrenceLaw::OrderedStep { .. } => deps.0.extend(state.get(i).copied()),
                        RecurrenceLaw::Rank1Affine { q, .. } => {
                            deps.0.extend_from_slice(&state);
                            if i == 0 {
                                deps.0.push(Tensor(*q));
                            }
                        }
                        RecurrenceLaw::DiagonalAffine { output_proj, .. } => {
                            deps.0.extend_from_slice(&state);
                            deps.0.push(Tensor(*output_proj));
                        }
                    }
                    self.link(Tensor(tape.tensor), &deps);
                    outputs.push(Tensor(tape.tensor));
                }
                for cp in checkpoints {
                    let mut deps = control.clone();
                    deps.0.extend_from_slice(&state);
                    if let Some(stride) = &cp.stride_steps {
                        deps.visit_sym_expr(stride);
                    }
                    self.link(Tensor(cp.tensor), &deps);
                    self.demands
                        .entry(Tensor(cp.tensor))
                        .or_default()
                        .insert(cp.target.clone());
                    outputs.push(Tensor(cp.tensor));
                }
                outputs.extend(state);
                self.outputs.insert(id, outputs);
                return;
            }
            Collective {
                src,
                dst,
                elem_count,
                peer_rank,
                ..
            } => {
                inputs.0.push(Tensor(*src));
                inputs.visit_sym_expr(elem_count);
                inputs.expressions(peer_rank);
                outputs.push(Tensor(*dst));
            }
            Publish { tensors, .. } => outputs.extend(tensors.iter().copied().map(Tensor)),
            RingSignal {
                record,
                lane,
                epoch,
                payload_tensors,
                lease_out,
                ..
            } => {
                inputs.expressions([record, lane, epoch]);
                for tensor in payload_tensors {
                    self.link(Tensor(*tensor), &inputs);
                }
                inputs.0.extend(payload_tensors.iter().copied().map(Tensor));
                outputs.push(Value::Lease(*lease_out));
            }
            RingPeek {
                record,
                lane,
                epoch,
                status_out,
                ..
            } => {
                inputs.expressions([record, lane, epoch]);
                outputs.push(Scalar(*status_out));
            }
            RingAwait {
                lease_in, joins, ..
            }
            | RingStream {
                lease_in, joins, ..
            } => {
                inputs.0.push(Value::Lease(*lease_in));
                if let RingAwait { timeout_cycles, .. } = stmt {
                    inputs.expressions(timeout_cycles);
                }
                if let RingStream { item_count, .. } = stmt {
                    inputs.visit_sym_expr(item_count);
                }
                let control = self.control(id, inputs);
                for (param, ready, timeout, cancelled) in joins {
                    let mut deps = control.clone();
                    deps.regions([ready, timeout, cancelled]);
                    self.link(Value::param(param), &deps);
                    outputs.push(Value::param(param));
                }
                outputs.push(Value::Control(id));
                self.outputs.insert(id, outputs);
                return;
            }
            Check { cond, .. } => {
                // Both whether the check is reached and its verdict are exact,
                // including when no successful return depends on this value.
                inputs.visit_pure_expr(cond);
                self.strict.insert(Value::Control(id));
                outputs.push(Value::Control(id));
            }
            RingDrain { .. } | RingRetire { .. } | Return { .. } => return,
        }
        for output in &outputs {
            self.link(*output, &inputs);
        }
        self.outputs.insert(id, outputs);
    }

    fn propagate(&mut self) {
        let mut pending: VecDeque<_> = self.demands.keys().chain(&self.strict).copied().collect();
        while let Some(value) = pending.pop_front() {
            let Some(inputs) = self.inputs.get(&value) else {
                continue;
            };
            let targets = self.demands.get(&value).cloned();
            let strict = self.strict.contains(&value);
            for input in inputs {
                let mut changed = strict && self.strict.insert(*input);
                if let Some(targets) = &targets {
                    let upstream = self.demands.entry(*input).or_default();
                    let old = upstream.len();
                    upstream.extend(targets.iter().cloned());
                    changed |= upstream.len() > old;
                }
                if changed {
                    pending.push_back(*input);
                }
            }
        }
    }

    fn targets(&self, id: StmtId) -> BTreeSet<ObservableTarget> {
        self.outputs[&id]
            .iter()
            .filter_map(|value| self.demands.get(value))
            .flatten()
            .cloned()
            .collect()
    }
}

fn demand_for(targets: &BTreeSet<ObservableTarget>) -> Option<ObservableTarget> {
    let mut iter = targets.iter().cloned();
    let first = iter.next()?;
    Some(if iter.len() == 0 {
        first
    } else {
        ObservableTarget::Shared(Box::new(first), iter.collect())
    })
}

impl Computation {
    /// Statement IDs belong to this computation's own namespace. Composition
    /// remaps lexical requirements and resolves producer demands again.
    pub fn requires_exact_arithmetic(&self, id: StmtId) -> bool {
        self.exact_floors.whole_entry
            || self.precision.is_exact()
            || self.provenance.exact_arithmetic.contains(&id.0)
    }

    /// Re-evaluate affected outputs after lifting and after composing wires.
    pub fn resolve_observables(&mut self) {
        Self::record_result_observables(&self.result, None, &mut self.provenance);
        let mut flow = Flow::default();
        for (&tensor, targets) in &self.provenance.tensor_writes {
            flow.demands
                .entry(Value::Tensor(TensorId(tensor)))
                .or_default()
                .extend(targets.iter().cloned());
        }
        for (target, values) in &self.provenance.scalar_results {
            for &val in values {
                flow.demands
                    .entry(Value::Scalar(ValId(val)))
                    .or_default()
                    .insert(target.clone());
            }
        }
        for edge in &self.use_edges {
            if edge.exact_required {
                flow.strict.insert(Value::Scalar(edge.val));
            }
        }
        for &id in &self.provenance.lexical_exact_tensors {
            flow.strict.insert(Value::Tensor(TensorId(id)));
        }
        let lexical = &self.provenance.lexical_exact;
        visit(&mut self.body, None, &mut |id, stmt, parent| {
            flow.statement(id, stmt, parent);
            let explicit = match stmt {
                Statement::Contract(c) => c.exact_floor || c.lhs.exact_floor || c.rhs.exact_floor,
                Statement::Scan { exact_floor, .. }
                | Statement::Reduce { exact_floor, .. }
                | Statement::Collective { exact_floor, .. } => *exact_floor,
                _ => false,
            };
            if explicit || lexical.contains(&id.0) {
                flow.strict
                    .extend(flow.outputs.get(&id).into_iter().flatten().copied());
            }
        });
        flow.storage_aliases(&self.views, &mut self.provenance);
        flow.propagate();
        for &(id, tensor) in &flow.weights {
            let Some(repr) = self.views.iter().find_map(|view| match view {
                ViewDecl::Physical {
                    id,
                    view,
                    role: TensorRole::Input,
                    ..
                } if *id == tensor => Some(view.repr),
                _ => None,
            }) else {
                continue;
            };
            let Some(noise) = seismic_lang::registry::representation_info(repr)
                .relative_rounding_noise()
                .and_then(|n| Finite::new(n).ok())
            else {
                continue;
            };
            for target in flow.targets(id) {
                self.provenance
                    .weight_noise_by_target
                    .entry(target)
                    .and_modify(|n| {
                        if noise.get() < n.get() {
                            *n = noise;
                        }
                    })
                    .or_insert(noise);
            }
        }
        self.provenance.tensor_demands = flow
            .demands
            .iter()
            .filter_map(|(value, targets)| {
                let Value::Tensor(id) = value else {
                    return None;
                };
                Some((id.0, targets.iter().cloned().collect()))
            })
            .collect();
        let provenance = &self.provenance;
        let floors = &self.exact_floors;
        let mut arithmetic = BTreeSet::new();
        visit(&mut self.body, None, &mut |id, stmt, _| {
            if !flow.outputs.contains_key(&id) {
                return;
            }
            // Recompute even a missing demand. Composition or elimination can
            // remove a consumer, so an old target must never confer permission.
            let demand = demand_for(&flow.targets(id));
            let exact = flow.outputs[&id]
                .iter()
                .any(|value| flow.strict.contains(value))
                || (demand.is_some() && floors.applies_to(demand.as_ref(), provenance));
            if exact
                || demand
                    .as_ref()
                    .is_some_and(|target| self.precision.exact_for(target, provenance))
            {
                arithmetic.insert(id.0);
            }
            match stmt {
                Statement::Contract(c) => {
                    c.exact_floor |= exact;
                    c.precision_target = demand;
                }
                Statement::Collective {
                    precision_target,
                    exact_floor,
                    ..
                }
                | Statement::Reduce {
                    precision_target,
                    exact_floor,
                    ..
                } => {
                    *exact_floor |= exact;
                    *precision_target = demand;
                }
                Statement::Scan {
                    state_precision_target,
                    tape_outputs,
                    exact_floor,
                    ..
                } => {
                    *exact_floor |= exact;
                    *state_precision_target = demand;
                    for tape in tape_outputs {
                        tape.precision_target = flow
                            .demands
                            .get(&Value::Tensor(tape.tensor))
                            .and_then(demand_for);
                    }
                }
                _ => {}
            }
        });
        self.provenance.exact_arithmetic = arithmetic;
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod n1_tests {
    use super::*;
    use crate::{StorageAccess, StorageId};
    use seismic_lang::registry::dense;

    fn physical_decl(
        id: u32,
        dtype: DType,
        offset: i64,
        extent: i64,
        stride: i64,
        generation: u64,
        role: TensorRole,
        granularity: WriteGranularity,
    ) -> ViewDecl {
        ViewDecl::Physical {
            id: TensorId(id),
            view: PhysicalView {
                storage: StorageId(0),
                repr: dense(dtype),
                decoded_dtype: dtype,
                extents: vec![SymExpr::Const(extent)],
                strides: vec![SymExpr::Const(stride)],
                byte_offset: SymExpr::Const(offset),
                generation,
                access: match role {
                    TensorRole::Input => StorageAccess::DeviceRead,
                    _ => StorageAccess::DeviceReadWrite,
                },
                slab: None,
            },
            role,
            layout: TractableLayout {
                modes: Vec::new(),
                is_canonical_contiguous: false,
                min_origin_align_bytes: 4,
            },
            granularity,
        }
    }

    fn unit_granularity(bytes: u32) -> WriteGranularity {
        WriteGranularity {
            data_word_elems: 1,
            data_word_bytes: bytes,
            scale_block_elems: None,
            scale_block_bytes: None,
            packed_axis: None,
        }
    }

    #[test]
    fn later_generation_overwrite_does_not_inherit_earlier_observation_or_strict_floor() {
        let g4 = unit_granularity(4);
        let views = vec![
            // gen 0 reversed left [0..64) bits, observed exact
            physical_decl(0, DType::F32, 4, 2, -1, 0, TensorRole::Output, g4),
            // gen 0 right [64..128) bits, disjoint from left
            physical_decl(1, DType::F32, 8, 2, 1, 0, TensorRole::Output, g4),
            // gen 0 whole [0..128) bits
            physical_decl(2, DType::F32, 0, 4, 1, 0, TensorRole::Output, g4),
            // gen 1 later overwrite of [0..32) bits
            physical_decl(3, DType::F32, 0, 1, 1, 1, TensorRole::Output, g4),
        ];
        let mut prov = DeclaredProvenance::default();
        let mut flow = Flow::default();
        for i in 0..4u32 {
            let target = ObservableTarget::result(i);
            prov.record_tensor_write(i, target.clone());
            flow.demands
                .entry(Value::Tensor(TensorId(i)))
                .or_default()
                .insert(target);
        }
        flow.strict.insert(Value::Tensor(TensorId(0)));
        flow.storage_aliases(&views, &mut prov);
        flow.propagate();

        let [l, r, w, n] = [0, 1, 2, 3].map(ObservableTarget::result);
        // Earlier version feeds later version unless complete overwrite is proved:
        assert_eq!(flow.demands[&Value::Tensor(TensorId(0))], BTreeSet::from([l.clone(), w.clone(), n.clone()]));
        assert_eq!(flow.demands[&Value::Tensor(TensorId(1))], BTreeSet::from([r, w.clone()]));
        assert_eq!(flow.demands[&Value::Tensor(TensorId(2))], BTreeSet::from([l, ObservableTarget::result(1), w, n.clone()]));
        // Later overwrite (gen 1) NEVER inherits earlier version's demand or strict floor:
        assert_eq!(flow.demands[&Value::Tensor(TensorId(3))], BTreeSet::from([n]));
        assert!(flow.strict.contains(&Value::Tensor(TensorId(0))));
        assert!(flow.strict.contains(&Value::Tensor(TensorId(2))));
        assert!(!flow.strict.contains(&Value::Tensor(TensorId(1))));
        assert!(!flow.strict.contains(&Value::Tensor(TensorId(3))));
    }

    #[test]
    fn strided_even_and_odd_slices_are_disjoint_despite_overlapping_hulls() {
        let g4 = unit_granularity(4);
        let views = vec![
            // Even F32 elements: [0..4), [8..12), [16..20), [24..28) bytes
            physical_decl(0, DType::F32, 0, 4, 2, 0, TensorRole::Output, g4),
            // Odd F32 elements: [4..8), [12..16), [20..24), [28..32) bytes
            physical_decl(1, DType::F32, 4, 4, 2, 0, TensorRole::Output, g4),
            // Whole F32 array: [0..32) bytes (overlaps both without transitivity)
            physical_decl(2, DType::F32, 0, 8, 1, 0, TensorRole::Output, g4),
        ];
        let mut prov = DeclaredProvenance::default();
        let mut flow = Flow::default();
        for i in 0..3u32 {
            let target = ObservableTarget::result(i);
            prov.record_tensor_write(i, target.clone());
            flow.demands
                .entry(Value::Tensor(TensorId(i)))
                .or_default()
                .insert(target);
        }
        flow.strict.insert(Value::Tensor(TensorId(0)));
        flow.storage_aliases(&views, &mut prov);
        flow.propagate();

        let [even, odd, whole] = [0, 1, 2].map(ObservableTarget::result);
        assert_eq!(prov.aliased_targets(&even), vec![even.clone(), whole.clone()]);
        assert_eq!(prov.aliased_targets(&odd), vec![odd.clone(), whole.clone()]);
        assert!(!flow.demands[&Value::Tensor(TensorId(0))].contains(&odd));
        assert!(!flow.demands[&Value::Tensor(TensorId(1))].contains(&even));
        assert!(flow.strict.contains(&Value::Tensor(TensorId(2))));
        assert!(!flow.strict.contains(&Value::Tensor(TensorId(1))));
    }

    #[test]
    fn shared_scale_block_granularity_couples_scale_and_code_within_block_only() {
        let scale_gran = WriteGranularity {
            data_word_elems: 1,
            data_word_bytes: 2,
            scale_block_elems: Some(7),
            scale_block_bytes: Some(16),
            packed_axis: Some(0),
        };
        let views = vec![
            // Scale header at byte 0 of block 0 ([0..2) bytes)
            physical_decl(0, DType::F16, 0, 1, 1, 0, TensorRole::Output, unit_granularity(2)),
            // Single F16 code at byte 4 inside the 16-byte scale block (phase-invariant envelope [0..20))
            physical_decl(1, DType::F16, 4, 1, 1, 0, TensorRole::Output, scale_gran),
            // Scale header at byte 20 ([20..22)) — distance 22 - 4 = 18 > 16, cannot share any 16-byte packet with code 0
            physical_decl(2, DType::F16, 20, 1, 1, 0, TensorRole::Output, unit_granularity(2)),
        ];
        let mut prov = DeclaredProvenance::default();
        let mut flow = Flow::default();
        for i in 0..3u32 {
            let target = ObservableTarget::result(i);
            prov.record_tensor_write(i, target.clone());
            flow.demands
                .entry(Value::Tensor(TensorId(i)))
                .or_default()
                .insert(target);
        }
        flow.strict.insert(Value::Tensor(TensorId(1)));
        flow.storage_aliases(&views, &mut prov);
        flow.propagate();

        let [scale0, code0, scale1] = [0, 1, 2].map(ObservableTarget::result);
        // Scale 0 and Code 0 can share a 16-byte scale block; Scale 1 is beyond every possible 16-byte block containing Code 0.
        assert_eq!(prov.aliased_targets(&code0), vec![scale0.clone(), code0.clone()]);
        assert_eq!(prov.aliased_targets(&scale1), vec![scale1.clone()]);
        assert!(flow.strict.contains(&Value::Tensor(TensorId(0))));
        assert!(!flow.strict.contains(&Value::Tensor(TensorId(2))));
        assert!(!flow.demands[&Value::Tensor(TensorId(0))].contains(&scale1));
    }

    #[test]
    fn shifted_base_packet_couples_header_and_code_across_zero_aligned_boundary() {
        // Exact shifted-base counterexample: a 16-byte packet starting at byte 8 ([8..24))
        // has its scale header at byte 8 ([8..10)) and an F16 code at byte 20 ([20..22)).
        // Zero-based rounding would split them into [0..16) vs [16..32) and miss the shared packet!
        let scale_gran = WriteGranularity {
            data_word_elems: 1,
            data_word_bytes: 2,
            scale_block_elems: Some(7),
            scale_block_bytes: Some(16),
            packed_axis: Some(0),
        };
        let views = vec![
            // Header of shifted 16-byte packet [8..24): bytes [8..10)
            physical_decl(0, DType::F16, 8, 1, 1, 0, TensorRole::Output, unit_granularity(2)),
            // Code inside the SAME shifted packet [8..24): bytes [20..22) (crosses byte 16 from header!)
            physical_decl(1, DType::F16, 20, 1, 1, 0, TensorRole::Output, scale_gran),
            // Code in the NEXT shifted packet [24..40): bytes [24..26) — distance 26 - 8 = 18 > 16 from header 0
            physical_decl(2, DType::F16, 24, 1, 1, 0, TensorRole::Output, scale_gran),
            // Header before shifted packet: bytes [0..2) — distance 22 - 0 = 22 > 16 from code 1
            physical_decl(3, DType::F16, 0, 1, 1, 0, TensorRole::Output, unit_granularity(2)),
        ];
        let mut prov = DeclaredProvenance::default();
        let mut flow = Flow::default();
        for i in 0..4u32 {
            let target = ObservableTarget::result(i);
            prov.record_tensor_write(i, target.clone());
            flow.demands
                .entry(Value::Tensor(TensorId(i)))
                .or_default()
                .insert(target);
        }
        flow.strict.insert(Value::Tensor(TensorId(1)));
        flow.storage_aliases(&views, &mut prov);
        flow.propagate();

        let [header8, code20, code24, header0] = [0, 1, 2, 3].map(ObservableTarget::result);
        // Positive control: header at byte 8 and code at byte 20 MUST be coupled as sharing packet [8..24)!
        assert!(prov.aliased_targets(&header8).contains(&code20));
        assert!(prov.aliased_targets(&code20).contains(&header8));
        assert!(flow.strict.contains(&Value::Tensor(TensorId(0))));
        assert!(flow.demands[&Value::Tensor(TensorId(0))].contains(&code20));

        // Negative controls: no 16-byte packet at any shift can cover header0 ([0..2)) + code20 ([20..22))
        // OR header8 ([8..10)) + code24 ([24..26)).
        assert!(!prov.aliased_targets(&header0).contains(&code20));
        assert!(!flow.strict.contains(&Value::Tensor(TensorId(3))));
        assert!(!prov.aliased_targets(&header8).contains(&code24));
        assert!(!flow.demands[&Value::Tensor(TensorId(0))].contains(&code24));
    }

    #[test]
    fn readonly_input_views_do_not_conflate_demands_and_empty_never_overlaps_unbounded() {
        let g4 = unit_granularity(4);
        let views = vec![
            physical_decl(0, DType::F32, 0, 4, 1, 0, TensorRole::Input, g4),
            physical_decl(1, DType::F32, 0, 4, 1, 0, TensorRole::Input, g4),
            // Empty view on same storage
            physical_decl(2, DType::F32, 0, 0, 1, 0, TensorRole::Output, g4),
            // Symbolic (Unbounded) view on same storage
            ViewDecl::Physical {
                id: TensorId(3),
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: dense(DType::F32),
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Param(ValId(0))],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 1,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role: TensorRole::Output,
                layout: TractableLayout {
                    modes: Vec::new(),
                    is_canonical_contiguous: false,
                    min_origin_align_bytes: 4,
                },
                granularity: g4,
            },
        ];
        let mut prov = DeclaredProvenance::default();
        let mut flow = Flow::default();
        for i in 0..4u32 {
            flow.demands
                .entry(Value::Tensor(TensorId(i)))
                .or_default()
                .insert(ObservableTarget::result(i));
        }
        flow.strict.insert(Value::Tensor(TensorId(0)));
        flow.storage_aliases(&views, &mut prov);
        flow.propagate();

        let [in0, in1, empty, sym] = [0, 1, 2, 3].map(ObservableTarget::result);
        // Read-only inputs at gen 0 do NOT cross-pollute each other:
        assert!(!flow.demands[&Value::Tensor(TensorId(0))].contains(&in1));
        assert!(!flow.demands[&Value::Tensor(TensorId(1))].contains(&in0));
        assert!(!flow.strict.contains(&Value::Tensor(TensorId(1))));
        // Later gen 1 symbolic view conservatively depends on gen 0 inputs, never empty:
        assert!(flow.demands[&Value::Tensor(TensorId(0))].contains(&sym));
        assert!(flow.demands[&Value::Tensor(TensorId(1))].contains(&sym));
        assert_eq!(flow.demands[&Value::Tensor(TensorId(2))], BTreeSet::from([empty]));
        // Later gen 1 symbolic view does NOT inherit gen 0 strict floor:
        assert!(!flow.strict.contains(&Value::Tensor(TensorId(3))));
        assert_eq!(flow.demands[&Value::Tensor(TensorId(3))], BTreeSet::from([sym]));
    }
}
