//! A lane can stop at a check. No peer may depend on its further progress.
//! The host decides whether to issue successors after the status is visible.
use super::*;
use seismic_loop_ir::compute::{PublishScope, to_loop_ir::LoweredPublishMeta};
use seismic_loop_ir::{IrVisitor, StorageAccess};
use seismic_schedule::StepEdgeKind;
use seismic_schedule::planning::providers::OrderedProtocolPayload;
use seismic_schedule::planning::providers::ordered_protocol::ProtocolExecutionMode;

#[derive(Default)]
pub(super) struct Effects {
    order: Vec<StmtId>,
    checked: bool,
    roots: Vec<StmtId>,
    parallel: Vec<u32>,
    participants: Vec<u32>,
    synchronizes: bool,
}

impl IrVisitor for Effects {
    fn visit_stmt(&mut self, id: StmtId, stmt: &Stmt) {
        match stmt {
            Stmt::Check { .. } => {
                self.checked = true;
                self.order.push(id);
            }
            Stmt::Store { .. } => self.order.push(id),
            Stmt::Atomic { .. } | Stmt::Repack { .. } => {
                self.synchronizes = true;
                self.order.push(id);
            }
            Stmt::If { .. } | Stmt::While { .. } | Stmt::For { .. } => {
                if let Stmt::For {
                    axis,
                    parallel: true,
                    ..
                } = stmt
                {
                    self.parallel.push(axis.0);
                }
                seismic_loop_ir::analysis::walk_stmt(self, id, stmt);
            }
            Stmt::Load { .. } | Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Return { .. } => {}
        }
    }

    fn visit_pure_expr(&mut self, _: &PureExpr) {}
    fn visit_sym_expr(&mut self, _: &SymExpr) {}
}

fn reject(reason: &str) -> LaunchRealizationError {
    LaunchRealizationError::Infeasible(format!("checked launch: {reason}"))
}

// A pure scalar join can be shared by separated output maps. Its loads
// have already passed the global rematerialization test in the slicer.
// Also require immutable storage across the entire checked parent.
fn rematerialize(
    child: &mut (StmtId, Stmt),
    scope: &LaunchScopeMemory,
    fresh: &mut impl FnMut(StmtId) -> Result<StmtId, LaunchRealizationError>,
) -> Result<(), LaunchRealizationError> {
    match &mut child.1 {
        Stmt::If {
            then_block,
            else_block,
            joins,
            ..
        } if !joins.is_empty() => {
            for stmt in then_block.stmts.iter_mut().chain(&mut else_block.stmts) {
                rematerialize(stmt, scope, fresh)?;
            }
        }
        Stmt::For {
            parallel: false,
            carries,
            body,
            ..
        } if !carries.is_empty() => {
            for stmt in &mut body.stmts {
                rematerialize(stmt, scope, fresh)?;
            }
        }
        stmt if stmt_is_pure_launch_setup_in_scope(stmt, scope) => {}
        _ => return Err(reject("repeated non-rematerializable checked statement")),
    }
    child.0 = fresh(child.0)?;
    Ok(())
}

// Control shells and validated setup may occur in several projections.
// Effects retain their original identity and must be owned exactly once.
fn bind_projection(
    (id, stmt): &mut (StmtId, Stmt),
    seen: &mut HashSet<StmtId>,
    fresh: &mut impl FnMut(StmtId) -> Result<StmtId, LaunchRealizationError>,
) -> Result<(), LaunchRealizationError> {
    if !seen.insert(*id) {
        match stmt {
            Stmt::Store { .. } | Stmt::Atomic { .. } | Stmt::Check { .. } | Stmt::Repack { .. } =>
                return Err(LaunchRealizationError::Infeasible(format!(
                    "launch fission repeated effect {id:?}"
                ))),
            _ => *id = fresh(*id)?,
        }
    }
    let visit = |child: &mut (StmtId, Stmt)| bind_projection(child, seen, fresh);
    match stmt {
        Stmt::For { body, .. } => body.stmts.iter_mut().try_for_each(visit),
        Stmt::If { then_block, else_block, .. } =>
            then_block.stmts.iter_mut().chain(&mut else_block.stmts).try_for_each(visit),
        Stmt::While { cond_block, body, .. } =>
            cond_block.stmts.iter_mut().chain(&mut body.stmts).try_for_each(visit),
        _ => Ok(()),
    }
}

/// By-ID scheduled nodes and scratch analysis must see exactly the body whose
/// effects were checked. Give each fissioned parallel root an identity in the
/// launch family's executable program, without changing the cached source.
pub(super) fn bind_slices(
    source: &Arc<LoweredBody>,
    plans: &mut [SlicedLaunchPlan],
) -> Result<Arc<LoweredBody>, LaunchRealizationError> {
    if plans.len() < 2 {
        return Ok(Arc::clone(source));
    }
    let roots = &source.program.body.stmts;
    let mut bound = Arc::clone(source);
    let mut ids = Vec::new();
    for (id, stmt) in roots {
        collect_all_stmt_ids_in_stmt(*id, stmt, &mut ids);
    }
    let mut next = ids
        .iter()
        .chain(source.origins.stmt_origins.keys())
        .map(|s| s.0)
        .max()
        .unwrap_or(0);
    for original in roots {
        let (id, stmt) = original;
        if !plans
            .iter()
            .flat_map(|p| &p.stmts)
            .any(|(sid, s)| sid == id && s != stmt)
        {
            continue;
        }
        let target = Arc::make_mut(&mut bound);
        let mut fresh = |sid: StmtId| -> Result<StmtId, LaunchRealizationError> {
            let info = source
                .origins
                .stmt_origin(sid)
                .ok_or_else(|| reject("missing split root correspondence"))?;
            next = next
                .checked_add(1)
                .ok_or_else(|| reject("exhausted statement IDs"))?;
            let key = StmtId(next);
            target.origins.record_stmt(key, info);
            Ok(key)
        };
        let effects = Effects::of(std::slice::from_ref(original));
        let pieces = if effects.checked {
            let Stmt::For {
                parallel: true,
                carries,
                body,
                ..
            } = stmt
            else {
                return Err(reject("split inside a checked branch or sequential loop"));
            };
            if !carries.is_empty() || !body.yields.is_empty() || block_has_local_scratch(body) {
                return Err(reject("checked fission would split loop state"));
            }
            let scope = LaunchScopeMemory::build(&source.program.tensors, roots);
            let root = std::slice::from_ref(original);
            let entry = ParallelLaunchEntry {
                stmts: root.to_vec(),
                chain: extract_parallel_axis_chain(stmt),
                summary: StmtMemorySummary::from_stmts(root, &scope),
            };
            // Moving an entire iteration's prefix before all suffixes is legal
            // only if no RAW, WAR or WAW dependency crosses the outer axis.
            if !parallel_entries_dependency_compatible(&entry, &entry, 1, false) {
                return Err(reject("checked fission could cross participant ownership"));
            }
            let mut pieces = Vec::new();
            let mut seen = HashSet::new();
            for (sid, piece) in plans
                .iter_mut()
                .flat_map(|p| &mut p.stmts)
                .filter(|(sid, _)| *sid == *id)
            {
                let mut shell = piece.clone();
                let Stmt::For { body: header, .. } = &mut shell else {
                    return Err(reject("lost checked loop"));
                };
                header.stmts.clone_from(&body.stmts);
                if shell != *stmt {
                    return Err(reject("fission changed checked loop bounds or bindings"));
                }
                let Stmt::For { body: slice, .. } = piece else {
                    return Err(reject("lost checked loop"));
                };
                // The slicer copies every enclosing loop field. Only whole
                // children of this root may be selected; nested guards, checks
                // and sequential recurrences stay byte-for-byte intact.
                let mut all = body.stmts.iter();
                for child in &mut slice.stmts {
                    if !all.any(|s| s == child) {
                        return Err(reject("split or reordered nested checked control"));
                    }
                    if !seen.insert(child.0) {
                        rematerialize(child, &scope, &mut fresh)?;
                    }
                }
                if !pieces.is_empty() {
                    *sid = fresh(*id)?;
                }
                pieces.push((*sid, piece.clone()));
            }
            pieces
        } else {
            // The ordinary slicer has already validated sequential scope
            // ownership and rematerialized loads against intervening writes.
            // Preserve its exact nested control, including multi-axis maps.
            let mut seen = HashSet::new();
            let mut pieces = Vec::new();
            for piece in plans.iter_mut().flat_map(|p| &mut p.stmts)
                .filter(|(sid, _)| sid == id)
            {
                bind_projection(piece, &mut seen, &mut fresh)?;
                pieces.push(piece.clone());
            }
            if let Some(missing) = effects.order.iter().find(|effect| !seen.contains(*effect)) {
                return Err(LaunchRealizationError::Infeasible(format!(
                    "launch fission lost effect {missing:?} under {id:?}"
                )));
            }
            pieces
        };
        let stmts = &mut target.program.body.stmts;
        let pos = stmts
            .iter()
            .position(|(key, _)| key == id)
            .expect("original launch root");
        stmts.splice(pos..=pos, pieces);
    }
    if source.origins.has_checks() && !Arc::ptr_eq(source, &bound)
        && Effects::of(roots).order != Effects::of(&bound.program.body.stmts).order
    {
        return Err(reject("fission changed checked effects"));
    }
    Ok(bound)
}

impl Effects {
    pub(super) fn of(stmts: &[(StmtId, Stmt)]) -> Self {
        let mut effects = Self::default();
        for (sid, stmt) in stmts {
            effects.roots.push(*sid);
            // The scheduler binds only the contiguous parallel prefix.
            // Additional loops inside the root execute within that lane.
            effects.participants.extend(
                extract_parallel_axis_chain(stmt)
                    .into_iter()
                    .map(|(axis, _)| axis.0),
            );
            effects.visit_stmt(*sid, stmt);
        }
        effects
    }

    // Batch-local publish lowers to a release on compiler-owned storage. It
    // has no waiter outside this region. Keep that release in its own ordered
    // launch, so the host can suppress both it and all its readers on failure.
    fn local_release(
        &self,
        payload: &TypedOpExecutionPayload,
        pubs: &[LoweredPublishMeta],
    ) -> bool {
        !self.checked
            && matches!(
                payload,
                TypedOpExecutionPayload::OrderedProtocol(OrderedProtocolPayload::Protocol {
                    mode: ProtocolExecutionMode::DevicePublish,
                    ..
                })
            )
            && pubs.iter().any(|p| {
                p.publish_scope == PublishScope::BatchLocal && self.order.contains(&p.stmt_id)
            })
    }

    /// The code generator follows by-ID parallel roots in this family’s program.
    /// Keep checked roots intact, including their predicates and ordered effects.
    pub(super) fn for_slices(
        lowered: &seismic_loop_ir::compute::to_loop_ir::LoweredComputation,
        plans: &[SlicedLaunchPlan],
        candidate: &WinningRegionExecution,
    ) -> Result<Option<Vec<Self>>, LaunchRealizationError> {
        if !lowered.origins.has_checks() {
            return Ok(None);
        }
        if !lowered.ring_tensors.is_empty()
            || lowered
                .publications
                .iter()
                .any(|p| p.publish_scope != PublishScope::BatchLocal)
            || !lowered.collectives.is_empty()
            || lowered
                .program
                .tensors
                .iter()
                .any(|t| t.view.access == StorageAccess::Awaited)
        {
            return Err(reject(
                "a suppressed issue could leave a protocol peer waiting",
            ));
        }
        let body = &lowered.program.body;
        let original = Self::of(&body.stmts);
        assert!(original.checked, "lowering reported a check without a site");
        if plans.len() == 1 {
            // The single slice owns the original body in full.
            return Ok(Some(vec![original]));
        }
        let mut scopes = Vec::with_capacity(plans.len());
        for plan in plans {
            for (id, stmt) in &plan.stmts {
                let root = body
                    .stmts
                    .iter()
                    .find(|(sid, _)| sid == id)
                    .expect("sliced launch references a lowered root");
                if stmt != &root.1 && Self::of(std::slice::from_ref(root)).checked {
                    return Err(reject("split inside a checked control scope"));
                }
            }
            scopes.push(Self::of(&plan.stmts));
        }
        if !scopes.iter().flat_map(|s| &s.order).eq(&original.order) {
            return Err(reject(
                "slicing lost, duplicated or reordered a check or effect",
            ));
        }
        // Independent launches need an explicit edge as well. Without one,
        // topological issue can run later effects before the verdict.
        for i in 1..plans.len() {
            if !candidate
                .launch_edges
                .iter()
                .any(|e| e.from == i - 1 && e.to == i)
            {
                return Err(reject("missing ordered launch dependency across a check"));
            }
        }
        // Multiple slices are produced only from explicit launch units.
        let payload = |i: usize| &candidate.launch_units[plans[i].launch_unit_idx].payload;
        let local = |i: usize| scopes[i].local_release(payload(i), &lowered.publications);
        for i in 0..plans.len() {
            if matches!(
                payload(i),
                TypedOpExecutionPayload::OrderedProtocol(
                    OrderedProtocolPayload::Protocol { .. }
                        | OrderedProtocolPayload::Collective { .. }
                )
            ) && !local(i)
            {
                return Err(reject("a checked launch cannot suppress a protocol peer"));
            }
        }
        for (from, to, kind) in derive_winning_launch_edges(candidate) {
            match kind {
                StepEdgeKind::Data => {}
                StepEdgeKind::PublishToWait if local(from) || local(to) => {}
                // Ordered loops also derive a strict device visibility edge.
                // A protocol split, unlike a loop fence, can require host progress.
                StepEdgeKind::SplitAtPublication
                    if matches!(
                        payload(from),
                        TypedOpExecutionPayload::OrderedProtocol(
                            OrderedProtocolPayload::OrderedRegion { .. }
                        )
                    ) => {}
                _ => return Err(reject("overlap or protocol dependency across a check")),
            }
        }
        Ok(Some(scopes))
    }

    pub(super) fn admit(
        &self,
        resolved: &mut ResolvedLaunchPayload,
        graph: &ScheduledGraph,
        ordered_reduce: bool,
    ) -> Result<(), LaunchRealizationError> {
        if !self.checked {
            return Ok(());
        }
        if self.synchronizes
            || !resolved.derived_fences.is_empty()
            || resolved.budget.smem_bytes != 0
            || resolved
                .launch_payload
                .physical_spec
                .dynamic_barriers_per_cta
                != seismic_schedule::planner::EventDemand::Exact(0)
            || resolved.tile_pipeline.is_some()
            || resolved.multi_row_warp_mapping.is_some()
            || resolved.online_softmax_split.is_some()
            || resolved.split_reduce.is_some()
            || resolved.flash_attention_mma.is_some()
        {
            return Err(reject("peer progress or specialized execution"));
        }
        let [node] = graph.nodes.as_slice() else {
            return Err(reject(
                "a failed lane cannot participate in a node boundary",
            ));
        };
        match &node.kind {
            ScheduledNodeKind::ControlOrScalar { block }
                if self.parallel.is_empty() && Self::of(&block.stmts).order == self.order =>
            {
                // Solve the actual single-participant geometry before pricing.
                let width = match &mut resolved.alternative.payload {
                    TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::Map {
                            vectorized: false,
                            block_threads,
                            ..
                        }
                        | ContractMapPayload::IndexedAccess {
                            vectorized: false,
                            block_threads,
                            ..
                        },
                    )
                    | TypedOpExecutionPayload::OrderedProtocol(
                        OrderedProtocolPayload::OrderedRegion { block_threads, .. },
                    ) => block_threads,
                    // The initial provider reserves a hardware subgroup
                    // even for an exact reduction. A single ordered source
                    // loop needs one participant and no partial merge.
                    TypedOpExecutionPayload::ReduceAttention(
                        ReduceAttentionPayload::PartitionedReduce(real),
                    ) if ordered_reduce
                        && real.split_reduce.is_none()
                        && real.merge.partitions.simplify() == SymExpr::Const(1) =>
                    {
                        real.subgroup_width = 1;
                        &mut real.block_threads
                    }
                    _ => return Err(reject("scalar control needs a scalar implementation")),
                };
                *width = 1;
                resolved.block = [1; 3];
                resolved.budget.required_subgroup_size = None;
                for spec in [
                    &mut resolved.alternative.physical_spec,
                    &mut resolved.launch_payload.physical_spec,
                ] {
                    spec.block_threads = 1;
                    spec.subgroup_width = 1;
                }
            }
            ScheduledNodeKind::ExactOrderedParallelOut {
                stmts,
                parallel_output_axes,
            } if stmts == &self.roots && parallel_output_axes == &self.participants => {}
            _ => {
                return Err(reject(
                    "execution does not preserve checked statement roots and axes",
                ));
            }
        }
        resolved.require_check_completion();
        Ok(())
    }
}

// Equal coordinates drawn from the same certified half-open interval imply
// equal table slots. This is an implication for pairs of accesses, never
// an assertion that the row number equals its slot.
struct SegmentRows<'a> {
    tables: &'a std::collections::BTreeSet<TensorId>,
    ranges: HashMap<ValId, seismic_loop_ir::AxisId>,
    rows: HashMap<ValId, seismic_loop_ir::AxisId>,
}

fn segment_cursor(
    cond: &PureExpr,
    carries: &[(ValId, DType, PureExpr, PureExpr)],
) -> Option<(ValId, ValId)> {
    use seismic_lang::reference_math::ReferenceScalar::U32;
    use seismic_loop_ir::PureBinaryOp::{Add, Lt};
    let PureExpr::Binary {
        op: Lt,
        lhs,
        rhs,
        dtype: DType::Bool,
    } = cond
    else {
        return None;
    };
    let PureExpr::Val(row) = **lhs else {
        return None;
    };
    let (_, DType::U32, init, next) = carries.iter().find(|(v, ..)| *v == row)? else {
        return None;
    };
    let range = seismic_loop_ir::compute::lift_ast::packed_range_value(init, rhs)?;
    let PureExpr::Binary {
        op: Add,
        lhs,
        rhs,
        dtype: DType::U32,
    } = next
    else {
        return None;
    };
    // The strict unsigned bound makes row + 1 representable, even at MAX.
    (**lhs == PureExpr::Val(row) && **rhs == PureExpr::Const(U32(1))).then_some((row, range))
}

impl IrVisitor for SegmentRows<'_> {
    fn visit_stmt(&mut self, id: StmtId, stmt: &Stmt) {
        match stmt {
            Stmt::Load {
                tensor,
                dst,
                indices,
                dtype: DType::U64,
                component: None,
                ..
            } if self.tables.contains(tensor) => {
                if let [PureExpr::Axis(slot)] = indices.as_slice() {
                    self.ranges.insert(*dst, *slot);
                }
            }
            Stmt::Let {
                dst,
                expr: PureExpr::Val(src),
                dtype: DType::U64,
            } => {
                if let Some(&slot) = self.ranges.get(src) {
                    self.ranges.insert(*dst, slot);
                }
            }
            Stmt::While {
                cond_block,
                cond,
                carries,
                ..
            } if cond_block.stmts.is_empty() => {
                seismic_loop_ir::analysis::walk_stmt(self, id, stmt);
                if let Some((row, table)) = segment_cursor(cond, carries) {
                    if let Some(&slot) = self.ranges.get(&table) {
                        self.rows.insert(row, slot);
                    }
                }
                return;
            }
            _ => {}
        }
        seismic_loop_ir::analysis::walk_stmt(self, id, stmt);
    }

    fn visit_pure_expr(&mut self, expr: &PureExpr) {
        // After the loop a cursor can equal the exclusive end. Adjacent
        // intervals share that endpoint, so revoke its ownership proof.
        if let PureExpr::Val(v) = expr {
            self.rows.remove(v);
        }
        seismic_loop_ir::analysis::walk_pure_expr(self, expr);
    }

    fn visit_sym_expr(&mut self, _: &SymExpr) {}
}

pub(super) fn participant_local(entry: &ParallelLaunchEntry, lowered: &LoweredBody) -> bool {
    use seismic_schedule::planning::partition::accesses_proven_participant_local;
    if parallel_entries_dependency_compatible(entry, entry, entry.chain.len(), false) {
        return true;
    }
    if lowered.disjoint_segments.is_empty() {
        return false;
    }
    let mut proof = SegmentRows {
        tables: &lowered.disjoint_segments,
        ranges: HashMap::new(),
        rows: HashMap::new(),
    };
    for (id, stmt) in &entry.stmts {
        proof.visit_stmt(*id, stmt);
    }
    let axes: Vec<_> = entry.chain.iter().map(|(axis, _)| *axis).collect();
    let summary = &entry.summary;
    summary.writes.iter().all(|write| {
        summary.writes.iter().chain(&summary.reads).all(|other| {
            let mut aliases = summary.let_axis_aliases.clone();
            if let (Some(a), Some(b)) = (&write.indices, &other.indices) {
                for (left, right) in a.iter().zip(b) {
                    if let PureExpr::Val(row) = left {
                        if left == right && a.iter().zip(b).all(|(x, y)| (x == left) == (y == left))
                        {
                            if let Some(&slot) = proof.rows.get(row) {
                                aliases.insert(*row, slot);
                            }
                        }
                    }
                }
            }
            accesses_proven_participant_local(write, other, &axes, &axes, &aliases, &aliases)
        })
    })
}

pub(super) fn independent(
    entry: &ParallelLaunchEntry,
    scope: &LaunchScopeMemory,
    lowered: &LoweredBody,
) -> Result<(), LaunchRealizationError> {
    if !participant_local(entry, lowered) {
        return Err(reject("parallel accesses are not proven participant-local"));
    }
    let tensors = &lowered.program.tensors;
    for decl in tensors {
        if scope.written_storages.contains(&decl.view.storage)
            && (!matches!(decl.role, TensorRole::Scratch | TensorRole::Output)
                || decl.view.access != StorageAccess::DeviceReadWrite)
        {
            return Err(reject(&format!(
                "unordered writes require private storage on failure: {:?} aliases {:?} ({:?}, {:?}), participant writes {:?}",
                decl.id,
                decl.view.storage,
                decl.role,
                decl.view.access,
                entry
                    .summary
                    .writes
                    .iter()
                    .map(|w| w.tensor)
                    .collect::<Vec<_>>(),
            )));
        }
    }
    Ok(())
}

#[test]
fn checked_launch_requires_an_owned_local_release_without_waiters() {
    use ProtocolExecutionMode::{DevicePublish, InDispatchHostPoll, SubmissionBoundarySplit};
    use seismic_loop_ir::ControlScopeId;

    let mut effects = Effects {
        order: vec![StmtId(4)],
        synchronizes: true,
        ..Effects::default()
    };
    let mut publication = LoweredPublishMeta {
        source_origin: SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(3),
        },
        stmt_id: StmtId(4),
        scope: ControlScopeId(0),
        tensors: vec![TensorId(1)],
        publish_scope: PublishScope::BatchLocal,
    };
    let admits = |effects: &Effects, mode, publication: &LoweredPublishMeta| {
        let payload = TypedOpExecutionPayload::OrderedProtocol(OrderedProtocolPayload::Protocol {
            mode,
            topo_order: Vec::new(),
        });
        effects.local_release(&payload, std::slice::from_ref(publication))
    };

    assert!(admits(&effects, DevicePublish, &publication));
    assert!(!admits(&effects, InDispatchHostPoll, &publication));
    assert!(!admits(&effects, SubmissionBoundarySplit, &publication));
    publication.publish_scope = PublishScope::CrossStep;
    assert!(!admits(&effects, DevicePublish, &publication));
    publication.publish_scope = PublishScope::BatchLocal;
    effects.checked = true;
    assert!(!admits(&effects, DevicePublish, &publication));
    effects.checked = false;
    effects.order.clear();
    assert!(!admits(&effects, DevicePublish, &publication));
}

#[test]
fn checked_segment_ownership_requires_the_live_interval() {
    let source = "fn probe(segments: &[4] Range<8>, dst: &mut [8] i32, d: i32)
        where disjoint_segments(segments) {
            par for slot in 0..4 {
                let seg = segments[slot];
                for row in seg { dst[row] = 42 / d; }
            }
        }";
    let checked = check_module(source, &parse_module(source).unwrap()).unwrap();
    let mono = monomorphize_entry(
        &checked,
        "probe",
        StagedBindings::default(),
        PrecisionContract::Exact,
    )
    .unwrap();
    let program = lift_monomorphized_entry(&mono).unwrap().program;
    let mut lowered =
        seismic_loop_ir::compute::to_loop_ir::lower_computation_to_loop_ir_with_meta(&program)
            .unwrap();
    let scope = LaunchScopeMemory::build(&lowered.program.tensors, &lowered.program.body.stmts);
    let mut entry = lowered
        .program
        .body
        .stmts
        .iter()
        .find_map(|root| {
            let stmts = std::slice::from_ref(root);
            let summary = StmtMemorySummary::from_stmts(stmts, &scope);
            summary.has_checks.then(|| ParallelLaunchEntry {
                stmts: stmts.to_vec(),
                chain: extract_parallel_axis_chain(&root.1),
                summary,
            })
        })
        .unwrap();
    assert!(participant_local(&entry, &lowered));
    let facts = std::mem::take(&mut lowered.disjoint_segments);
    assert!(!participant_local(&entry, &lowered));
    lowered.disjoint_segments = facts;

    let Stmt::For { body, .. } = &mut entry.stmts[0].1 else {
        panic!("parallel root")
    };
    let cursor = body
        .stmts
        .iter()
        .find_map(|(_, stmt)| match stmt {
            Stmt::While { cond, carries, .. } => segment_cursor(cond, carries),
            _ => None,
        })
        .unwrap()
        .0;
    body.stmts.push((
        StmtId(u32::MAX),
        Stmt::Let {
            dst: ValId(u32::MAX),
            dtype: DType::U32,
            expr: PureExpr::Val(cursor),
        },
    ));
    entry.summary = StmtMemorySummary::from_stmts(&entry.stmts, &scope);
    assert!(!participant_local(&entry, &lowered));
}
