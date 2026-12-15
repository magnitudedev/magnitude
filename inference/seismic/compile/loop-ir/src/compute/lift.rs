//! Schema and typed IR construction for [`lift_monomorphized_entry`].

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::analysis::{IrVisitor, walk_pure_expr};
use std::fmt;

use seismic_lang::entry::TensorAccess;
use seismic_lang::expr::{
    AnyExpr, BinaryOp as ExprBinaryOp, ExprArena, NatExpr, NodeView, SymbolId,
    UnaryOp as ExprUnaryOp,
};
use seismic_lang::ids::{ParameterId, RepresentationId};
use seismic_lang::precision::{DeclaredProvenance, PrecisionContract};
#[cfg(test)]
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry;
use seismic_lang::types::DType;
use seismic_lang::program::{
    BindObligation, ChannelAbi, ConstValue, ExactFloorSet, LayoutMode, LeaseState,
    LogicalKernelEntry, ParameterKind, StagedParam, TractableLayout, ValueTreeShape, ViewBacking,
    ViewDomain, ViewElem, ViewType, WriteGranularity, CHANNEL_ABI_VERSION,
    CHANNEL_HEADER_ALIGN_BYTES,
};

use crate::{
    AxisId, ControlScopeId, PhysicalView, PureExpr, RegionParam, RegionValue, SlabBacking, StmtId,
    StorageAccess, StorageId, SymExpr, TensorId, TensorRole, UseEdge, ValId, WorkDomainId,
    WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};

use super::{ComputationBlock, EntryValFacts, LeaseValId, Computation, RingDecl, RingId, Statement, ViewDecl};

pub use super::lift_ast::lift_monomorphized_entry;

/// Error returned by [`lift_monomorphized_entry`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LiftError {
    /// A `NatExpr` in a `ViewDomain` or `TractableLayout` referenced an unbound symbol.
    UnboundSymbol(SymbolId),
    /// A `NatExpr` node kind is not supported in symbolic extents.
    UnsupportedNatExpr(String),
    /// A `ViewType` with `ViewBacking::Storage` had no layout and non-rectangular domain.
    MissingStorageLayout { param: String },
    /// An identifier referenced in the AST body was not bound in scope.
    UnboundIdent(String),
    /// A tensor name referenced in the AST body was not declared.
    UnknownTensor(String),
    /// An expression form is not supported in the requested context.
    UnsupportedExpr { context: String, kind: String },
    /// A call target is not a known builtin, cast, representation, or intrinsic.
    UnsupportedCall { callee: String },
    /// A scan recurrence law could not be lifted with its required operands.
    UnsupportedScan { recurrence: String, reason: String },
    /// A prune clause was malformed or missing required arguments.
    InvalidPrune { reason: String },
    /// A slice index expression was used in an unsupported context.
    InvalidSlice { reason: String },
    /// A multi-plane quantized view violated its projection invariants (e.g. rank or group divisibility).
    InvalidMultiPlaneLayout { param: String, reason: String },
    /// A ring operation was malformed or referenced an unknown ring/lease.
    InvalidRingOp { reason: String },
}

impl fmt::Display for LiftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LiftError {}

/// Result of lifting a [`LogicalKernelEntry`]: the lowered [`Computation`] paired
/// with preserved [`BindObligation`]s and parameter-to-IR ID maps.
#[derive(Clone, Debug)]
pub struct LiftedKernelEntry {
    /// Indexed by the source statement in the instance-qualified lowering origin.
    pub check_sites: BTreeMap<StmtId, seismic_lang::Span>,
    /// Exact bindings used to lower dimensions, view extents, and channel counts.
    pub symbols: HashMap<SymbolId, SymExpr>,
    pub program: Computation,
    /// Physical outputs in schema leaf order. Protocol leases use lease_returns.
    pub result_tensors: Vec<TensorId>,
    pub bind_obligations: Vec<BindObligation>,
    pub param_tensors: BTreeMap<ParameterId, TensorId>,
    pub param_scalars: BTreeMap<ParameterId, ValId>,
    pub param_rings: BTreeMap<ParameterId, RingId>,
    pub param_leases: BTreeMap<ParameterId, LeaseValId>,
}

/// Ergonomic builder for constructing well-formed [`Computation`] instances.
#[derive(Clone, Debug)]
pub struct ComputationBuilder {
    // ValIds are fresh across lexical blocks. Preserve the axes of a
    // scalar index when a nested contraction consumes its outer definition.
    scalar_axes: BTreeMap<ValId, BTreeSet<AxisId>>,
    next_val: u32,
    next_tensor: u32,
    next_storage: u32,
    next_axis: u32,
    next_domain: u32,
    next_scope: u32,
    next_stmt: u32,
    pub(super) in_exact_scope: bool,
    next_ring: u32,
    next_lease: u32,

    source_hash: u64,
    dim_facts: EntryValFacts,
    extent_bounds: Vec<(SymExpr, u64)>,
    params: Vec<RegionParam>,
    views: Vec<ViewDecl>,
    rings: Vec<(RingId, RingDecl)>,
    lease_params: Vec<(LeaseValId, RingId, LeaseState)>,
    lease_returns: Vec<LeaseValId>,
    use_edges: Vec<UseEdge>,
    precision: PrecisionContract,
    exact_floors: ExactFloorSet,
    provenance: DeclaredProvenance,
    work_domains: Vec<WorkDomainRecord>,
}

pub(super) struct SymbolicLift<'a> {
    pub builder: &'a mut ComputationBuilder,
    pub block: &'a mut ComputationBlock,
    pub locals: &'a BTreeMap<String, (ValId, DType)>,
}

impl super::symbolic::Context for SymbolicLift<'_> {
    fn parameter(&self, id: ValId) -> Option<(DType, bool)> {
        if let Some(dt) = self.builder.scalar_parameter(id) {
            return Some((dt, true));
        }
        self.locals.values().find_map(|(v, dt)| (*v == id).then_some((*dt, false)))
    }

    fn bound(&mut self, expr: SymExpr, cap: u64) -> Result<(), String> {
        self.builder.extent_bounds.push((expr, cap));
        Ok(())
    }

    fn divrem(
        &mut self,
        lhs: PureExpr,
        rhs: PureExpr,
        dtype: DType,
        is_rem: bool,
    ) -> Result<ValId, String> {
        let dst = self.builder.fresh_val();
        self.builder.push_stmt(
            self.block,
            Statement::DivRem { dst, is_rem, lhs, rhs, dtype },
        );
        Ok(dst)
    }
}

impl Default for ComputationBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ComputationBuilder {
    pub fn new() -> Self {
        Self {
            scalar_axes: BTreeMap::new(),
            next_val: 0,
            next_tensor: 0,
            next_storage: 0,
            next_axis: 0,
            next_domain: 0,
            next_scope: 0,
            next_stmt: 0,
            in_exact_scope: false,
            next_ring: 0,
            next_lease: 0,
            source_hash: 0,
            dim_facts: EntryValFacts::default(),
            extent_bounds: Vec::new(),
            params: Vec::new(),
            views: Vec::new(),
            rings: Vec::new(),
            lease_params: Vec::new(),
            lease_returns: Vec::new(),
            use_edges: Vec::new(),
            precision: PrecisionContract::Exact,
            exact_floors: ExactFloorSet::default(),
            provenance: DeclaredProvenance::default(),
            work_domains: Vec::new(),
        }
    }

    pub fn with_source_hash(mut self, hash: u64) -> Self {
        self.source_hash = hash;
        self
    }

    pub fn with_precision(mut self, precision: PrecisionContract) -> Self {
        self.precision = precision;
        self
    }

    pub fn with_exact_floors(mut self, exact_floors: ExactFloorSet) -> Self {
        self.exact_floors = exact_floors;
        self
    }

    pub fn with_provenance(mut self, provenance: DeclaredProvenance) -> Self {
        self.provenance = provenance;
        self
    }

    pub fn fresh_val(&mut self) -> ValId {
        let id = ValId(self.next_val);
        self.next_val += 1;
        id
    }

    pub fn fresh_tensor(&mut self) -> TensorId {
        let id = TensorId(self.next_tensor);
        self.next_tensor += 1;
        id
    }

    pub fn fresh_storage(&mut self) -> StorageId {
        let id = StorageId(self.next_storage);
        self.next_storage += 1;
        id
    }

    pub fn fresh_axis(&mut self) -> AxisId {
        let id = AxisId(self.next_axis);
        self.next_axis += 1;
        id
    }

    pub fn fresh_scope(&mut self) -> ControlScopeId {
        let id = ControlScopeId(self.next_scope);
        self.next_scope += 1;
        id
    }

    pub(super) fn require_exact_tensor(&mut self, tensor: TensorId) {
        self.provenance.lexical_exact_tensors.insert(tensor.0);
    }

    /// A folded definition leaves its lexical obligation on its surviving producer.
    pub(super) fn fold_lexical_floor(&mut self, removed: StmtId, producer: StmtId) {
        let exact = &mut self.provenance.lexical_exact;
        if exact.remove(&removed.0) {
            exact.insert(producer.0);
        }
    }

    pub fn fresh_stmt(&mut self) -> StmtId {
        let id = StmtId(self.next_stmt);
        if self.in_exact_scope {
            self.provenance.lexical_exact.insert(id.0);
        }
        self.next_stmt += 1;
        id
    }

    pub fn fresh_lease(&mut self) -> LeaseValId {
        let id = LeaseValId(self.next_lease);
        self.next_lease += 1;
        id
    }

    pub fn view_granularity(&self, tensor: TensorId) -> Option<&WriteGranularity> {
        self.views.iter().find_map(|decl| match decl {
            ViewDecl::Physical {
                id, granularity, ..
            } if *id == tensor => Some(granularity),
            _ => None,
        })
    }

    pub(crate) fn physical_view(&self, tensor: TensorId) -> Option<&PhysicalView> {
        self.views.iter().find_map(|decl| match decl {
            ViewDecl::Physical { id, view, .. } if *id == tensor => Some(view),
            _ => None,
        })
    }

    /// Only device-private mutable ports with a single physical view
    /// admit a dense provisional version. The entry alias contract keeps
    /// independently declared mutable ports disjoint at binding.
    pub(super) fn isolated_mutable(&self, tensor: TensorId) -> Option<&PhysicalView> {
        let view = self.views.iter().find_map(|decl| match decl {
            ViewDecl::Physical { id, view, role: TensorRole::InOut, .. }
                if *id == tensor && view.access == StorageAccess::DeviceReadWrite
                    && view.slab.is_none() && !view.extents.is_empty()
                    && view.repr == registry::dense(view.decoded_dtype) => Some(view),
            _ => None,
        })?;
        (!self.views.iter().any(|decl| matches!(decl,
            ViewDecl::Physical { id, view: other, .. } if *id != tensor && other.storage == view.storage
        ))).then_some(view)
    }

    pub(crate) fn set_work_domain_observable(&mut self, id: WorkDomainId, observable: bool) {
        if let Some(rec) = self.work_domains.iter_mut().find(|r| r.id == id) {
            rec.has_observable_side_effect = observable;
        }
    }

    #[cfg(test)]
    pub(crate) fn add_physical_view_with_storage(
        &mut self,
        storage: StorageId,
        repr: RepresentationId,
        extents: Vec<SymExpr>,
        access: StorageAccess,
        role: TensorRole,
    ) -> TensorId {
        let tid = self.fresh_tensor();
        let decoded_dtype = registry::representation_info(repr).decoded;
        let strides = super::canonical_row_major_strides(&extents);
        let elem_bytes = decoded_dtype.bytes();
        let view = PhysicalView {
            storage,
            repr,
            decoded_dtype,
            extents,
            strides,
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access,
            slab: None,
        };
        let layout = TractableLayout {
            modes: Vec::new(),
            is_canonical_contiguous: true,
            min_origin_align_bytes: elem_bytes.max(4),
        };
        let granularity = WriteGranularity {
            data_word_elems: 1,
            data_word_bytes: elem_bytes,
            scale_block_elems: None,
            scale_block_bytes: None,
            packed_axis: None,
        };
        self.views.push(ViewDecl::Physical {
            id: tid,
            view,
            layout,
            granularity,
            role,
        });
        tid
    }

    pub fn add_work_domain(
        &mut self,
        kind: WorkDomainKind,
        has_observable_side_effect: bool,
    ) -> WorkDomainId {
        let id = WorkDomainId(self.next_domain);
        self.next_domain += 1;
        self.work_domains.push(WorkDomainRecord {
            id,
            kind,
            has_observable_side_effect,
            status: WorkDomainStatus::Unassigned,
        });
        id
    }

    fn scalar_parameter(&self, id: ValId) -> Option<DType> {
        self.params.iter().find_map(|param| match param {
            RegionParam::Scalar(v, dt) if *v == id => Some(*dt),
            _ => None,
        })
    }

    pub fn add_scalar_param(&mut self, dtype: DType) -> ValId {
        let val = self.fresh_val();
        self.params.push(RegionParam::Scalar(val, dtype));
        val
    }

    /// Add a dense physical view tensor and register it as a `program.params` entry.
    pub fn add_physical_param(
        &mut self,
        repr: RepresentationId,
        extents: Vec<SymExpr>,
        access: StorageAccess,
        role: TensorRole,
    ) -> TensorId {
        let tid = self.add_physical_view_decl(repr, extents, access, role);
        self.params.push(RegionParam::Tensor(tid));
        tid
    }

    /// Give a returned root-local tensor its final storage at the call boundary.
    /// All producer and consumer references keep the same tensor and storage IDs.
    pub(crate) fn export_scratch(&mut self, tensor: TensorId, root: &mut ComputationBlock) -> bool {
        let Some(index) = root.local_scratches.iter().position(|id| *id == tensor) else {
            return false;
        };
        let role = self.views.iter_mut().find_map(|decl| match decl {
            ViewDecl::Physical { id, role, .. } if *id == tensor => Some(role),
            _ => None,
        }).expect("root scratch must have a physical view");
        assert_eq!(*role, TensorRole::Scratch);
        *role = TensorRole::Output;
        root.local_scratches.remove(index);
        self.params.push(RegionParam::Tensor(tensor));
        true
    }

    /// Add a dense physical view declaration (without adding to `program.params`, e.g., for local scratches).
    pub fn add_physical_view_decl(
        &mut self,
        repr: RepresentationId,
        extents: Vec<SymExpr>,
        access: StorageAccess,
        role: TensorRole,
    ) -> TensorId {
        let tid = self.fresh_tensor();
        let storage = self.fresh_storage();
        let decoded_dtype = registry::representation_info(repr).decoded;
        let strides = super::canonical_row_major_strides(&extents);
        let elem_bytes = decoded_dtype.bytes();
        let view = PhysicalView {
            storage,
            repr,
            decoded_dtype,
            extents,
            strides,
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access,
            slab: None,
        };
        let layout = TractableLayout {
            modes: Vec::new(),
            is_canonical_contiguous: true,
            min_origin_align_bytes: elem_bytes.max(4),
        };
        let granularity = WriteGranularity {
            data_word_elems: 1,
            data_word_bytes: elem_bytes,
            scale_block_elems: None,
            scale_block_bytes: None,
            packed_axis: None,
        };
        self.views.push(ViewDecl::Physical {
            id: tid,
            view,
            layout,
            granularity,
            role,
        });
        tid
    }

    /// Add a `&Ring` declaration.
    pub fn add_ring(&mut self, ring_decl: RingDecl) -> RingId {
        let id = RingId(self.next_ring);
        self.next_ring += 1;
        self.rings.push((id, ring_decl));
        id
    }

    /// Record a projected payload plane name on `ring`'s `ChannelAbi` in lockstep
    /// with `item_views` / `ready_views` declaration order.
    pub(crate) fn record_ring_payload_plane(&mut self, ring: RingId, name: String) {
        if let Some((_, decl)) = self.rings.iter_mut().find(|(rid, _)| *rid == ring) {
            decl.abi.payload_planes.push(seismic_lang::program::ChannelPlaneAbi {
                name,
                record_align_bytes: seismic_lang::program::CHANNEL_HEADER_ALIGN_BYTES,
                host_written: true,
            });
        }
    }

    /// Add an incoming cross-launch `Lease<P, State>` parameter bound to `ring`.
    pub fn add_lease_param(&mut self, ring: RingId, state: LeaseState) -> LeaseValId {
        let id = self.fresh_lease();
        self.lease_params.push((id, ring, state));
        id
    }

    /// Register an outgoing cross-launch `InFlight` or `Ready` lease returned by this program.
    pub fn add_lease_return(&mut self, lease: LeaseValId) {
        self.lease_returns.push(lease);
    }

    pub(super) fn returns_lease(&self, lease: LeaseValId) -> bool {
        self.lease_returns.contains(&lease)
    }

    pub fn add_use_edge(&mut self, edge: UseEdge) {
        self.use_edges.push(edge);
    }

    pub fn new_block(&mut self, domain: WorkDomainId) -> ComputationBlock {
        let scope = self.fresh_scope();
        ComputationBlock {
            scope,
            domain,
            params: Vec::new(),
            stmts: Vec::new(),
            yields: Vec::new(),
            local_scratches: Vec::new(),
        }
    }

    pub(super) fn access_axes<'e>(
        &self,
        indices: impl IntoIterator<Item = &'e PureExpr>,
    ) -> BTreeSet<AxisId> {
        struct Axes<'a> {
            known: &'a BTreeMap<ValId, BTreeSet<AxisId>>,
            found: BTreeSet<AxisId>,
        }

        impl IrVisitor for Axes<'_> {
            fn visit_pure_expr(&mut self, expr: &PureExpr) {
                match expr {
                    PureExpr::Axis(axis) => { self.found.insert(*axis); }
                    PureExpr::Val(value) => {
                        if let Some(axes) = self.known.get(value) {
                            self.found.extend(axes);
                        }
                    }
                    _ => walk_pure_expr(self, expr),
                }
            }
        }

        let mut axes = Axes { known: &self.scalar_axes, found: BTreeSet::new() };
        for index in indices {
            axes.visit_pure_expr(index);
        }
        axes.found
    }

    fn index_dependencies<'e>(
        &mut self,
        dst: ValId,
        operands: impl IntoIterator<Item = &'e PureExpr>,
    ) {
        let axes = self.access_axes(operands);
        if !axes.is_empty() {
            self.scalar_axes.insert(dst, axes);
        }
    }

    pub fn push_stmt(&mut self, block: &mut ComputationBlock, stmt: Statement) -> StmtId {
        match &stmt {
            Statement::Let { dst, expr, .. } => self.index_dependencies(*dst, [expr]),
            Statement::DivRem { dst, lhs, rhs, .. } => self.index_dependencies(*dst, [lhs, rhs]),
            Statement::Load { dst, indices, .. } => self.index_dependencies(*dst, indices),
            Statement::If { cond, joins, .. } => {
                for (param, yes, no) in joins {
                    if let (RegionParam::Scalar(dst, _), RegionValue::Scalar(y, _), RegionValue::Scalar(n, _)) =
                        (param, yes, no)
                    {
                        self.index_dependencies(*dst, [cond, y, n]);
                    }
                }
            }
            _ => {}
        }
        let id = self.fresh_stmt();
        block.stmts.push((id, stmt));
        id
    }

    pub fn push_scoped(
        &mut self,
        block: &mut ComputationBlock,
        make: impl FnOnce(ControlScopeId) -> Statement,
    ) -> StmtId {
        let stmt = make(block.scope);
        self.push_stmt(block, stmt)
    }

    pub fn build(self, body: ComputationBlock, result: RegionValue) -> Computation {
        Computation {
            source_hash: self.source_hash,
            dim_facts: self.dim_facts,
            extent_bounds: self.extent_bounds,
            params: self.params,
            views: self.views,
            rings: self.rings,
            lease_params: self.lease_params,
            lease_returns: self.lease_returns,
            body,
            result,
            use_edges: self.use_edges,
            precision: self.precision,
            exact_floors: self.exact_floors,
            provenance: self.provenance,
            work_domains: self.work_domains,
        }
    }
}

/// Multi-plane quantized view metadata lowered at IR lift time into two dense
/// physical SoA views (`codes` primary `TensorId` + `coeffs` `coeffs_tid`),
/// driven directly by the representation's typed [`registry::MultiPlaneReprProjection`].
#[derive(Clone, Debug)]
pub(crate) struct KvMultiPlaneMeta {
    pub coeffs_tid: TensorId,
    pub proj: registry::MultiPlaneReprProjection,
}

/// Single-source-of-truth initialized builder and symbol tables derived from a [`LogicalKernelEntry`].
pub(crate) struct InitializedKernelEntry {
    pub symbols: HashMap<SymbolId, SymExpr>,
    pub builder: ComputationBuilder,
    pub dim_map: BTreeMap<String, SymExpr>,
    pub scalar_vars: BTreeMap<String, (ValId, DType)>,
    pub tensor_vars: BTreeMap<String, TensorId>,
    pub tuple_vars: BTreeMap<String, Vec<RegionValue>>,
    pub tensor_reprs: BTreeMap<TensorId, RepresentationId>,
    pub tensor_dtypes: BTreeMap<TensorId, DType>,
    pub tensor_extents: BTreeMap<TensorId, Vec<SymExpr>>,
    pub tensor_aux_planes: BTreeMap<TensorId, Vec<TensorId>>,
    pub tensor_kv_multi_plane: BTreeMap<TensorId, KvMultiPlaneMeta>,
    pub ring_vars: BTreeMap<String, RingId>,
    pub ring_lanes: BTreeMap<RingId, SymExpr>,
    pub ring_record_counts: BTreeMap<RingId, SymExpr>,
    pub lease_vars: BTreeMap<String, (LeaseValId, RingId)>,
    pub param_tensors: BTreeMap<ParameterId, TensorId>,
    pub param_scalars: BTreeMap<ParameterId, ValId>,
    pub param_rings: BTreeMap<ParameterId, RingId>,
    pub param_leases: BTreeMap<ParameterId, LeaseValId>,
}

pub(crate) fn init_builder_from_logical_entry(
    entry: &LogicalKernelEntry,
) -> Result<InitializedKernelEntry, LiftError> {
    let mut builder = ComputationBuilder::new()
        .with_source_hash(hash_entry_identity(entry))
        .with_precision(entry.precision.clone())
        .with_exact_floors(entry.exact_floors.clone())
        .with_provenance(entry.provenance.clone());

    let mut sym_map: HashMap<SymbolId, SymExpr> = HashMap::new();
    let mut dim_map: BTreeMap<String, SymExpr> = BTreeMap::new();
    let mut scalar_vars: BTreeMap<String, (ValId, DType)> = BTreeMap::new();
    let mut tensor_vars: BTreeMap<String, TensorId> = BTreeMap::new();
    let mut tensor_reprs: BTreeMap<TensorId, RepresentationId> = BTreeMap::new();
    let mut tensor_dtypes: BTreeMap<TensorId, DType> = BTreeMap::new();
    let mut tensor_extents: BTreeMap<TensorId, Vec<SymExpr>> = BTreeMap::new();
    let mut tensor_aux_planes: BTreeMap<TensorId, Vec<TensorId>> = BTreeMap::new();
    let mut tensor_kv_multi_plane: BTreeMap<TensorId, KvMultiPlaneMeta> = BTreeMap::new();
    let mut ring_vars: BTreeMap<String, RingId> = BTreeMap::new();
    let mut ring_lanes = BTreeMap::new();
    let mut ring_record_counts: BTreeMap<RingId, SymExpr> = BTreeMap::new();
    let mut lease_vars: BTreeMap<String, (LeaseValId, RingId)> = BTreeMap::new();
    let mut param_tensors = BTreeMap::new();
    let mut param_scalars = BTreeMap::new();
    let mut param_rings = BTreeMap::new();
    let mut param_leases = BTreeMap::new();

    // Register scalar parameters first so symbolic expressions can reference them.
    for param in &entry.schema.parameters {
        if !param.present {
            continue;
        }
        if let ParameterKind::Scalar { dtype, symbol } = param.kind {
            let val = builder.add_scalar_param(dtype);
            param_scalars.insert(param.id, val);
            scalar_vars.insert(param.name.clone(), (val, dtype));
            sym_map.insert(symbol, SymExpr::Param(val));
        }
    }

    // Bind declared symbolic dimensions as scalar dimension params if not already bound.
    for dim in &entry.schema.dimensions {
        let sym = dim.symbol;
        let sexpr = sym_map
            .entry(sym)
            .or_insert_with(|| {
                let val = builder.add_scalar_param(DType::I32);
                scalar_vars.insert(dim.name.clone(), (val, DType::I32));
                SymExpr::Param(val)
            })
            .clone();
        if let Some(&value) = entry.bindings.known_dims.get(&dim.name) {
            let SymExpr::Param(id) = sexpr else { unreachable!("dimension must have a scalar binding") };
            builder.dim_facts.known_consts.insert(id, value);
        }
        dim_map.insert(dim.name.clone(), sexpr);
    }

    // Only witnesses entailed by the specialized domain survive monomorphization.
    // Never derive a divisor from an optional or disjunctive predicate here.
    for witness in &entry.witnesses {
        if let seismic_lang::program::types::WitnessKind::Divisor { dim, divisor } = &witness.kind {
            if let Some(SymExpr::Param(id)) = dim_map.get(dim) {
                builder.dim_facts.divisibility.push((*id, *divisor));
            }
        }
    }

    // Staged integers have already been fixed by monomorphization. Resolving
    // these symbols once also specializes every use in layouts, results and
    // bind obligations. A symbol without a declared binding must remain an
    // error at its use, never an extra anonymous argument to the kernel.
    for param in &entry.schema.staged_params {
        let StagedParam::Const { name, dimension_symbol: Some(symbol), .. } = param else {
            continue;
        };
        let value = match entry.bindings.consts.get(name) {
            Some(ConstValue::U32(n)) => i64::from(*n),
            Some(ConstValue::U64(n)) => {
                // A body-only integer retains the full u64 range. Only
                // representable extents have a symbolic shape binding.
                // lower_nat_expr rejects a referenced unbound symbol.
                let Ok(extent) = i64::try_from(*n) else { continue };
                extent
            }
            Some(ConstValue::I32(n)) => i64::from(*n),
            _ => return Err(LiftError::UnboundSymbol(*symbol)),
        };
        sym_map.insert(*symbol, SymExpr::Const(value));
    }

    // Lift all remaining present parameters.
    for (ordinal, param) in entry.schema.parameters.iter().enumerate() {
        if !param.present {
            continue;
        }
        match &param.kind {
            ParameterKind::Scalar { .. } => {}
            ParameterKind::Refined(refined) => {
                let dtype = refined.storage_dtype();
                let val = builder.add_scalar_param(dtype);
                param_scalars.insert(param.id, val);
                scalar_vars.insert(param.name.clone(), (val, dtype));
            }
            ParameterKind::View(view_ty) => {
                let lifted_view =
                    lift_view_param(&mut builder, view_ty, &entry.arena, &sym_map, &param.name)?;
                let tid = lifted_view.primary;
                if matches!(&view_ty.backing, ViewBacking::Storage(backing)
                    if backing.access.writer().is_some())
                {
                    for tensor in std::iter::once(&tid).chain(&lifted_view.aux_planes) {
                        builder.provenance.record_tensor_write(tensor.0,
                            seismic_lang::precision::ObservableTarget::MutableParam(ordinal as u32));
                    }
                }
                param_tensors.insert(param.id, tid);
                tensor_vars.insert(param.name.clone(), tid);
                tensor_reprs.insert(tid, lifted_view.repr);
                tensor_dtypes.insert(tid, lifted_view.decoded_dtype);
                tensor_extents.insert(tid, lifted_view.extents);
                if !lifted_view.aux_planes.is_empty() {
                    tensor_aux_planes.insert(tid, lifted_view.aux_planes);
                }
                if let Some(kv_meta) = lifted_view.kv_multi_plane {
                    tensor_kv_multi_plane.insert(tid, kv_meta);
                }
                builder.params.push(RegionParam::Tensor(tid));
            }
            ParameterKind::Ring(ring_ty) => {
                let rec_count = lower_nat_expr(ring_ty.record_count, &entry.arena, &sym_map)?;
                // The checked ABI lists all fields. The lifted ABI lists only
                // projected planes, in the same order as their actual views.
                let mut abi = ring_ty.abi.clone();
                abi.payload_planes.clear();
                let rid = builder.add_ring(RingDecl {
                    record_count: rec_count.clone(),
                    payload_bundle: ring_ty.payload_bundle.clone(),
                    abi,
                });
                ring_lanes.insert(rid, lower_nat_expr(ring_ty.lanes, &entry.arena, &sym_map)?);
                ring_record_counts.insert(rid, rec_count);
                param_rings.insert(param.id, rid);
                ring_vars.insert(param.name.clone(), rid);
            }
            ParameterKind::Lease(_) => {}
        }
    }

    // Lift present cross-launch lease parameters after all `&Ring` parameters are registered.
    for param in &entry.schema.parameters {
        if !param.present {
            continue;
        }
        if let ParameterKind::Lease(lease_ty) = &param.kind {
            let rid = match param_rings.get(&lease_ty.ring_param).copied() {
                Some(r) => r,
                None => {
                    let rec_count = SymExpr::Const(1);
                    let r = builder.add_ring(RingDecl {
                        record_count: rec_count.clone(),
                        payload_bundle: Vec::new(),
                        abi: ChannelAbi {
                            version: CHANNEL_ABI_VERSION,
                            header_stride_bytes: CHANNEL_HEADER_ALIGN_BYTES,
                            origin_align_bytes: CHANNEL_HEADER_ALIGN_BYTES,
                            streaming_items: true,
                            payload_planes: Vec::new(),
                        },
                    });
                    ring_record_counts.insert(r, rec_count);
                    r
                }
            };
            let lid = builder.add_lease_param(rid, lease_ty.state);
            param_leases.insert(param.id, lid);
            lease_vars.insert(param.name.clone(), (lid, rid));
        }
    }

    // The ABI owns flat leaf IDs. Move the bindings under their source names
    // so a tuple has neither a synthetic scalar slot nor dotted local aliases.
    fn tuple_parts(
        fields: &[ValueTreeShape],
        entry: &LogicalKernelEntry,
        scalars: &mut BTreeMap<String, (ValId, DType)>,
        tensors: &mut BTreeMap<String, TensorId>,
    ) -> Result<Vec<RegionValue>, LiftError> {
        let mut parts = Vec::with_capacity(fields.len());
        for field in fields {
            parts.push(match field {
                ValueTreeShape::Unit => RegionValue::Tuple(Vec::new()),
                ValueTreeShape::Tuple(children) => {
                    RegionValue::Tuple(tuple_parts(children, entry, scalars, tensors)?)
                }
                ValueTreeShape::Leaf(i) => {
                    let name = &entry.schema.parameters[*i].name;
                    if let Some((id, dtype)) = scalars.remove(name) {
                        RegionValue::Scalar(PureExpr::Val(id), dtype)
                    } else if let Some(id) = tensors.remove(name) {
                        RegionValue::Tensor(id)
                    } else {
                        return Err(LiftError::UnsupportedExpr {
                            context: "tuple parameter".into(),
                            kind: format!("leaf `{name}` has no scalar or tensor value"),
                        });
                    }
                }
            });
        }
        Ok(parts)
    }
    let mut tuple_vars = BTreeMap::new();
    for group in &entry.schema.parameter_groups {
        let parts = match &group.tree {
            ValueTreeShape::Leaf(_) => continue,
            ValueTreeShape::Unit => Vec::new(),
            ValueTreeShape::Tuple(fields) => {
                tuple_parts(fields, entry, &mut scalar_vars, &mut tensor_vars)?
            }
        };
        tuple_vars.insert(group.name.clone(), parts);
    }

    for obligation in &entry.schema.bind_obligations {
        if let BindObligation::IndexBounds { param, absent_sentinel: Some(n), .. } = obligation {
            if *n != u64::from(seismic_lang::program::types::ABSENT_INDEX) { continue; }
            let Some(&table) = param_tensors.get(param) else { continue };
            let Some(p) = entry.schema.parameters.iter().find(|p| p.id == *param) else { continue };
            if let Some(&count) = entry.bindings.present_indices.get(&p.name) {
                builder.dim_facts.present_indices.insert(table, count);
            }
        }
        if let BindObligation::SegmentDisjoint { param, .. } = obligation {
            if let Some(&table) = param_tensors.get(param) {
                builder.dim_facts.disjoint_segments.insert(table);
            }
        }
        if let BindObligation::UniqueIndex { param, .. } = obligation {
            if let Some(&table) = param_tensors.get(param) {
                builder.dim_facts.unique_indices.insert(table);
            }
        }
    }
    Ok(InitializedKernelEntry {
        symbols: sym_map,
        builder,
        dim_map,
        scalar_vars,
        tensor_vars,
        tuple_vars,
        tensor_reprs,
        tensor_dtypes,
        tensor_extents,
        tensor_aux_planes,
        tensor_kv_multi_plane,
        ring_vars,
        ring_lanes,
        ring_record_counts,
        lease_vars,
        param_tensors,
        param_scalars,
        param_rings,
        param_leases,
    })
}

struct LiftedViewParam {
    primary: TensorId,
    repr: RepresentationId,
    decoded_dtype: DType,
    extents: Vec<SymExpr>,
    aux_planes: Vec<TensorId>,
    kv_multi_plane: Option<KvMultiPlaneMeta>,
}

fn lift_view_param(
    builder: &mut ComputationBuilder,
    view_ty: &ViewType,
    arena: &ExprArena,
    sym_map: &HashMap<SymbolId, SymExpr>,
    param_name: &str,
) -> Result<LiftedViewParam, LiftError> {
    let tid = builder.fresh_tensor();
    let (repr, decoded_dtype) = view_elem_repr_and_dtype(&view_ty.elem);
    match &view_ty.backing {
        ViewBacking::Storage(storage_backing) => {
            let extents = lower_view_domain_extents(&view_ty.domain, arena, sym_map)?;
            let (access, role) =
                tensor_access_to_storage(storage_backing.access, storage_backing.slab.is_some());
            let layout = match &view_ty.layout {
                Some(l) => l.clone(),
                None => {
                    if !matches!(view_ty.domain, ViewDomain::Rectangular(_)) {
                        return Err(LiftError::MissingStorageLayout {
                            param: param_name.to_string(),
                        });
                    }
                    TractableLayout {
                        modes: Vec::new(),
                        is_canonical_contiguous: true,
                        min_origin_align_bytes: decoded_dtype.bytes().max(4),
                    }
                }
            };

            // Lower writable multi-plane packed views directly into their two dense
            // physical SoA planes (`codes` primary + `coeffs` aux) via the typed
            // `MultiPlaneReprProjection` owned by `seismic-lang::registry`.
            if let Some(proj) = registry::multi_plane_projection(repr) {
                let last_ext = extents.last().ok_or_else(|| {
                    LiftError::InvalidMultiPlaneLayout {
                        param: param_name.to_string(),
                        reason: "multi-plane quantized view requires rank >= 1".into(),
                    }
                })?;
                if let SymExpr::Const(n) = last_ext.simplify() {
                    if n < 0 {
                        return Err(LiftError::InvalidMultiPlaneLayout {
                            param: param_name.to_string(),
                            reason: format!("negative trailing extent {n} for multi-plane view"),
                        });
                    }
                    proj.validate_logical_last_extent(n as u64).map_err(|reason| {
                        LiftError::InvalidMultiPlaneLayout {
                            param: param_name.to_string(),
                            reason,
                        }
                    })?;
                }

                let word_bytes = proj.word_bytes();
                let mut codes_extents = extents.clone();
                if let Some(last) = codes_extents.last_mut() {
                    *last = SymExpr::FloorDiv(
                        Box::new(last.clone()),
                        Box::new(SymExpr::Const(i64::from(proj.elems_per_word))),
                    )
                    .simplify();
                }
                let codes_strides = super::canonical_row_major_strides(&codes_extents);
                let codes_slab = storage_backing.slab.map(|_| {
                    let inner_elems = codes_extents
                        .iter()
                        .skip(1)
                        .cloned()
                        .fold(SymExpr::Const(1), |acc, e| {
                            SymExpr::Mul(Box::new(acc), Box::new(e)).simplify()
                        });
                    let page_bytes = SymExpr::Mul(
                        Box::new(inner_elems),
                        Box::new(SymExpr::Const(i64::from(word_bytes))),
                    )
                    .simplify();
                    SlabBacking {
                        table_storage: builder.fresh_storage(),
                        page_bytes,
                        writable: access.is_mutable(),
                    }
                });
                let codes_view = PhysicalView {
                    storage: builder.fresh_storage(),
                    repr: registry::dense(proj.word_dtype),
                    decoded_dtype: proj.word_dtype,
                    extents: codes_extents,
                    strides: codes_strides,
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access,
                    slab: codes_slab,
                };
                builder.views.push(ViewDecl::Physical {
                    id: tid,
                    view: codes_view,
                    layout: layout.clone(),
                    granularity: WriteGranularity {
                        data_word_elems: 1,
                        data_word_bytes: word_bytes,
                        scale_block_elems: None,
                        scale_block_bytes: None,
                        packed_axis: None,
                    },
                    role,
                });

                let coeff_bytes = proj.coeff_bytes();
                let coeffs_tid = builder.fresh_tensor();
                let mut coeffs_extents = extents.clone();
                if let Some(last) = coeffs_extents.last_mut() {
                    let groups = SymExpr::FloorDiv(
                        Box::new(last.clone()),
                        Box::new(SymExpr::Const(i64::from(proj.group))),
                    )
                    .simplify();
                    *last = SymExpr::Mul(
                        Box::new(groups),
                        Box::new(SymExpr::Const(i64::from(proj.coeffs_per_group))),
                    )
                    .simplify();
                }
                let coeffs_strides = super::canonical_row_major_strides(&coeffs_extents);
                let coeffs_slab = storage_backing.slab.map(|_| {
                    let inner_elems = coeffs_extents
                        .iter()
                        .skip(1)
                        .cloned()
                        .fold(SymExpr::Const(1), |acc, e| {
                            SymExpr::Mul(Box::new(acc), Box::new(e)).simplify()
                        });
                    let page_bytes = SymExpr::Mul(
                        Box::new(inner_elems),
                        Box::new(SymExpr::Const(i64::from(coeff_bytes))),
                    )
                    .simplify();
                    SlabBacking {
                        table_storage: builder.fresh_storage(),
                        page_bytes,
                        writable: access.is_mutable(),
                    }
                });
                let coeffs_view = PhysicalView {
                    storage: builder.fresh_storage(),
                    repr: registry::dense(proj.coeff_dtype),
                    decoded_dtype: proj.coeff_dtype,
                    extents: coeffs_extents,
                    strides: coeffs_strides,
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access,
                    slab: coeffs_slab,
                };
                builder.views.push(ViewDecl::Physical {
                    id: coeffs_tid,
                    view: coeffs_view,
                    layout,
                    granularity: WriteGranularity {
                        data_word_elems: 1,
                        data_word_bytes: coeff_bytes,
                        scale_block_elems: None,
                        scale_block_bytes: None,
                        packed_axis: None,
                    },
                    role,
                });

                return Ok(LiftedViewParam {
                    primary: tid,
                    repr,
                    decoded_dtype: proj.decoded_dtype,
                    extents,
                    aux_planes: vec![coeffs_tid],
                    kv_multi_plane: Some(KvMultiPlaneMeta { coeffs_tid, proj }),
                });
            }

            let strides = super::canonical_row_major_strides(&extents);
            let storage = builder.fresh_storage();
            let elem_bytes = i64::from(decoded_dtype.bytes());
            let slab = storage_backing.slab.map(|_| {
                // Compute non-zero page byte size from inner page extents (all axes after page index 0).
                let inner_elems = extents
                    .iter()
                    .skip(1)
                    .cloned()
                    .fold(SymExpr::Const(1), |acc, e| {
                        SymExpr::Mul(Box::new(acc), Box::new(e)).simplify()
                    });
                let page_bytes =
                    SymExpr::Mul(Box::new(inner_elems), Box::new(SymExpr::Const(elem_bytes)))
                        .simplify();
                SlabBacking {
                    table_storage: builder.fresh_storage(),
                    page_bytes,
                    writable: access.is_mutable(),
                }
            });
            let view = PhysicalView {
                storage,
                repr,
                decoded_dtype,
                extents: extents.clone(),
                strides,
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access,
                slab,
            };
            builder.views.push(ViewDecl::Physical {
                id: tid,
                view,
                layout: layout.clone(),
                granularity: view_ty.granularity,
                role,
            });

            // Preserve MultiPlane auxiliary planes (`planes[1..]`) as dedicated physical views.
            let mut aux_planes = Vec::new();
            if let ViewElem::MultiPlane(mp) = &view_ty.elem {
                for plane in mp.planes.iter().skip(1) {
                    let aux_tid = builder.fresh_tensor();
                    let aux_storage = builder.fresh_storage();
                    let aux_decoded = registry::representation_info(plane.repr).decoded;
                    let aux_strides = super::canonical_row_major_strides(&extents);
                    let aux_view = PhysicalView {
                        storage: aux_storage,
                        repr: plane.repr,
                        decoded_dtype: aux_decoded,
                        extents: extents.clone(),
                        strides: aux_strides,
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access,
                        slab: None,
                    };
                    builder.views.push(ViewDecl::Physical {
                        id: aux_tid,
                        view: aux_view,
                        layout: layout.clone(),
                        granularity: view_ty.granularity,
                        role,
                    });
                    aux_planes.push(aux_tid);
                }
            }

            Ok(LiftedViewParam {
                primary: tid,
                repr,
                decoded_dtype,
                extents,
                aux_planes,
                kv_multi_plane: None,
            })
        }
    }
}

/// Logical view extents before the selected backing splits packed planes.
pub fn lower_view_domain_extents(
    domain: &ViewDomain,
    arena: &ExprArena,
    sym_map: &HashMap<SymbolId, SymExpr>,
) -> Result<Vec<SymExpr>, LiftError> {
    match domain {
        ViewDomain::Rectangular(dims) => dims
            .iter()
            .map(|&d| lower_nat_expr(d, arena, sym_map))
            .collect(),
        ViewDomain::Segmented {
            outer, inner_bound, ..
        } => {
            let mut out = Vec::with_capacity(outer.len() + 1);
            for &d in outer {
                out.push(lower_nat_expr(d, arena, sym_map)?);
            }
            out.push(lower_nat_expr(*inner_bound, arena, sym_map)?);
            Ok(out)
        }
        ViewDomain::Chained { segments } => {
            let mut seg_extents: Vec<Vec<SymExpr>> = Vec::with_capacity(segments.len());
            for seg in segments {
                seg_extents.push(lower_view_domain_extents(seg, arena, sym_map)?);
            }
            let Some(mut combined) = seg_extents.first().cloned() else {
                return Ok(Vec::new());
            };
            for ext in seg_extents.iter().skip(1) {
                if let (Some(c_last), Some(e_last)) = (combined.last_mut(), ext.last()) {
                    *c_last = SymExpr::Add(Box::new(c_last.clone()), Box::new(e_last.clone()))
                        .simplify();
                }
            }
            Ok(combined)
        }
    }
}

/// Translate a `seismic_lang::expr::NatExpr` in `arena` into a simplified [`SymExpr`].
pub fn lower_nat_expr(
    expr: NatExpr,
    arena: &ExprArena,
    sym_map: &HashMap<SymbolId, SymExpr>,
) -> Result<SymExpr, LiftError> {
    Ok(lower_any_expr(AnyExpr::Nat(expr), arena, sym_map)?.simplify())
}

fn lower_any_expr(
    expr: AnyExpr,
    arena: &ExprArena,
    sym_map: &HashMap<SymbolId, SymExpr>,
) -> Result<SymExpr, LiftError> {
    match arena.view(expr) {
        NodeView::NatConst(v) => Ok(SymExpr::Const(
            i64::try_from(v).map_err(|_| LiftError::UnsupportedNatExpr(format!("NatConst overflow: {v}")))?,
        )),
        NodeView::IntConst(v) => Ok(SymExpr::Const(v)),
        NodeView::BoolConst(b) => Ok(SymExpr::Const(i64::from(b))),
        NodeView::ScalarConst { dtype, bits } if dtype.is_int() => Ok(SymExpr::Const(bits as i64)),
        NodeView::Symbol(sym) => sym_map
            .get(&sym)
            .cloned()
            .ok_or(LiftError::UnboundSymbol(sym)),
        NodeView::Unary { op, operand } => match op {
            ExprUnaryOp::IntFromNat | ExprUnaryOp::NatFromInt | ExprUnaryOp::IntFromScalar => {
                lower_any_expr(operand, arena, sym_map)
            }
            other => Err(LiftError::UnsupportedNatExpr(format!("unary {other:?}"))),
        },
        NodeView::Binary { op, lhs, rhs } => {
            let l = lower_any_expr(lhs, arena, sym_map)?;
            let r = lower_any_expr(rhs, arena, sym_map)?;
            match op {
                ExprBinaryOp::Add => Ok(SymExpr::Add(Box::new(l), Box::new(r))),
                ExprBinaryOp::Sub => Ok(SymExpr::Sub(Box::new(l), Box::new(r))),
                ExprBinaryOp::Mul => Ok(SymExpr::Mul(Box::new(l), Box::new(r))),
                ExprBinaryOp::Div => Ok(SymExpr::FloorDiv(Box::new(l), Box::new(r))),
                ExprBinaryOp::CeilDiv => Ok(SymExpr::CeilDiv(Box::new(l), Box::new(r))),
                ExprBinaryOp::Max => Ok(SymExpr::Max(Box::new(l), Box::new(r))),
                ExprBinaryOp::Min => Ok(SymExpr::Min(Box::new(l), Box::new(r))),
                ExprBinaryOp::AlignUp => Ok(SymExpr::Mul(
                    Box::new(SymExpr::CeilDiv(Box::new(l), Box::new(r.clone()))),
                    Box::new(r),
                )),
                other => Err(LiftError::UnsupportedNatExpr(format!("binary {other:?}"))),
            }
        }
        other => Err(LiftError::UnsupportedNatExpr(format!("{other:?}"))),
    }
}

fn view_elem_repr_and_dtype(elem: &ViewElem) -> (RepresentationId, DType) {
    match elem {
        ViewElem::Scalar(dt) => (registry::dense(*dt), *dt),
        ViewElem::Refined(r) => {
            let dt = r.storage_dtype();
            (registry::dense(dt), dt)
        }
        ViewElem::Packed(repr) => (*repr, registry::representation_info(*repr).decoded),
        ViewElem::MultiPlane(mp) => {
            let repr = mp
                .planes
                .first()
                .map(|p| p.repr)
                .unwrap_or_else(|| registry::dense(mp.decoded_dtype));
            (repr, mp.decoded_dtype)
        }
    }
}

fn tensor_access_to_storage(access: TensorAccess, is_slab: bool) -> (StorageAccess, TensorRole) {
    let writable = access.writer().is_some();
    let storage_access = if is_slab {
        StorageAccess::Slab { writable }
    } else {
        match access {
            TensorAccess::Shared => StorageAccess::DeviceRead,
            TensorAccess::Owned | TensorAccess::Mutable => StorageAccess::DeviceReadWrite,
            TensorAccess::Host { write: false } => StorageAccess::HostRead,
            TensorAccess::Host { write: true } => StorageAccess::HostWrite,
        }
    };
    let role = if writable { TensorRole::InOut } else { TensorRole::Input };
    (storage_access, role)
}

fn hash_entry_identity(entry: &LogicalKernelEntry) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in entry.bindings.stable_digest() {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Helper to build a simple contiguous `TractableLayout` from `NatExpr` extents/strides.
pub fn tractable_layout_from_modes(modes: Vec<LayoutMode>, align_bytes: u32) -> TractableLayout {
    TractableLayout {
        modes,
        is_canonical_contiguous: true,
        min_origin_align_bytes: align_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::{InterpArg, InterpTensor};
    use crate::compute::interp::eval_computation;
    use crate::compute::lift_ast::lift_monomorphized_entry;
    use crate::compute::verify::verify_computation;
    use seismic_lang::precision::PrecisionContract;
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};

    #[test]
    fn lift_tuple_input_keeps_original_scalar_and_owned_tensor_bindings() {
        use seismic_lang::precision::ObservableTarget;
        let src = r#"
fn combine(pair: (f32, i32)) -> f32 {
    let (a, b) = pair;
    a + f32(b)
}
fn apply<dim N>(inputs: ((f32, i32), [N] f32), out: &mut [N] f32) {
    let alias = inputs;
    let (pair, x) = alias;
    let bias = combine(pair);
    par for i in 0..N {
        x[i] = x[i] + bias;
        out[i] = x[i];
    }
}
"#;
        let ast = parse_module(src).unwrap();
        let checked = check_module(src, &ast).unwrap();
        let mono = monomorphize_entry(
            &checked, "apply", StagedBindings::default(), PrecisionContract::Exact,
        ).unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        verify_computation(&lifted.program).unwrap();
        let params = &mono.entry.schema.parameters;
        let x = lifted.param_tensors[&params[2].id];
        let out = lifted.param_tensors[&params[3].id];
        assert_eq!(lifted.param_scalars.len(), 2);
        assert_eq!(lifted.param_tensors.len(), 2);
        for (id, ordinal) in [(x, 2), (out, 3)] {
            assert!(lifted.program.views.iter().any(|decl| matches!(
                decl, ViewDecl::Physical { id: view_id, view, role: TensorRole::InOut, .. }
                    if *view_id == id && view.access == StorageAccess::DeviceReadWrite
            )));
            assert_eq!(
                lifted.program.provenance.tensor_writes[&id.0],
                vec![ObservableTarget::MutableParam(ordinal)],
            );
        }
        let result = eval_computation(&lifted.program, &[
            InterpArg::Scalar(ReferenceScalar::F32(1.5f32.to_bits())),
            InterpArg::Scalar(ReferenceScalar::I32(-7)),
            InterpArg::Scalar(ReferenceScalar::I32(2)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[2.0, 4.0])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[0.0; 2])),
        ]);
        assert_eq!(result.tensors[&x].data, result.tensors[&out].data);
        assert_eq!(result.tensors[&out].data, vec![
            ReferenceScalar::F32((-3.5f32).to_bits()),
            ReferenceScalar::F32((-1.5f32).to_bits()),
        ]);
    }

    #[test]
    fn lift_owned_input_through_nested_tensor_calls_preserves_extent() {
        let src = r#"
fn keep<dim M>(x: [M] f32) -> [M] f32 { x }
fn last<dim D>(x: [D] f32) -> f32 { x[D - 1] }
fn consume<dim N>(x: [N] f32, out: &mut [1] f32) {
    out[0] = last(keep(x));
}
"#;
        let ast = parse_module(src).unwrap();
        let checked = check_module(src, &ast).unwrap();
        let mono = monomorphize_entry(
            &checked, "consume", StagedBindings::default(), PrecisionContract::Exact,
        ).unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        let out = lifted.param_tensors[&mono.entry.schema.parameters[1].id];
        let result = eval_computation(&lifted.program, &[
            InterpArg::Scalar(ReferenceScalar::I32(3)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![3], &[1.0, 3.0, 8.0])),
            InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[0.0])),
        ]);
        assert_eq!(result.tensors[&out].data, vec![ReferenceScalar::F32(8.0f32.to_bits())]);
    }

    #[test]
    fn lift_offset_input_keeps_mutable_helper_writes_on_original_tensor() {
        let src = r#"
fn update<dim W>(row: &mut [W] f32) -> f32 {
    row[W - 1] = row[0] + 1.0;
    row[W - 1]
}
fn apply(x: &mut [2, 4] f32, out: &mut [1] f32) {
    let row = x[1, 1..3];
    out[0] = update(row);
}
"#;
        let ast = parse_module(src).unwrap();
        let checked = check_module(src, &ast).unwrap();
        let mono = monomorphize_entry(
            &checked, "apply", StagedBindings::default(), PrecisionContract::Exact,
        ).unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        let x = lifted.param_tensors[&mono.entry.schema.parameters[0].id];
        let out = lifted.param_tensors[&mono.entry.schema.parameters[1].id];
        let result = eval_computation(&lifted.program, &[
            InterpArg::Tensor(InterpTensor::from_f32(
                vec![2, 4], &[0., 1., 2., 3., 4., 5., 99., 7.],
            )),
            InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[0.])),
        ]);
        assert_eq!(result.tensors[&out].data, vec![ReferenceScalar::F32(6.0f32.to_bits())]);
        assert_eq!(result.tensors[&x].data, InterpTensor::from_f32(
            vec![2, 4], &[0., 1., 2., 3., 4., 5., 6., 7.],
        ).data);
    }

    #[test]
    fn unsigned_operands_contextualize_literals_dimensions_and_loop_indices() {
        let src = r#"
fn compare<dim N>(x: u32, wide: u64, out: &mut [N] u32) {
    par for i in 0..N {
        if x != 0 && x < N && 4294967296 < wide && i < x && wide > i {
            out[i] = (1 + x) / 2;
        }
    }
}
"#;
        let checked = check_module(src, &parse_module(src).unwrap()).unwrap();
        let mono = monomorphize_entry(&checked, "compare", StagedBindings::default(), PrecisionContract::Exact).unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        let out = lifted.param_tensors[&mono.entry.schema.parameters[2].id];
        for (x, wide, expected) in [(1, 4294967297, 1), (0, 4294967297, 0), (1, 4294967296, 0), (2, 4294967297, 0)] {
            let result = eval_computation(&lifted.program, &[
                InterpArg::Scalar(ReferenceScalar::U32(x)),
                InterpArg::Scalar(ReferenceScalar::U64(wide)),
                InterpArg::Scalar(ReferenceScalar::I32(2)),
                InterpArg::Tensor(InterpTensor::from_u32(vec![2], &[0, 0])),
            ]);
            assert_eq!(result.tensors[&out].data, InterpTensor::from_u32(vec![2], &[expected, 0]).data);
        }
    }

    #[test]
    fn staged_integers_bind_shapes_without_anonymous_arguments() {
        // One integer shapes the output, another is used only in the body.
        // Neither may occupy a slot in the invocation ABI.
        let src = r#"
fn fill<dim M, const K: u32, const VALUE: u32>(out: &mut [M, K + 1] u32) {
    par for (i, j) in (0..M, 0..(K + 1)) {
        out[i, j] = VALUE;
    }
}
"#;
        let checked = check_module(src, &parse_module(src).unwrap()).unwrap();
        for k in [1u32, 5] {
            let bindings = StagedBindings {
                consts: [
                    ("K".into(), ConstValue::U32(k)),
                    ("VALUE".into(), ConstValue::U32(19)),
                ].into(),
                ..Default::default()
            };
            let mono = monomorphize_entry(&checked, "fill", bindings, PrecisionContract::Exact).unwrap();
            let lifted = lift_monomorphized_entry(&mono).unwrap();
            let out = lifted.param_tensors[&mono.entry.schema.parameters[0].id];
            assert_eq!(lifted.program.params.len(), 2);
            let view = lifted.program.views.iter().find_map(|v| match v {
                ViewDecl::Physical { id, view, .. } if *id == out => Some(view),
                _ => None,
            }).unwrap();
            assert_eq!(view.extents[1], SymExpr::Const(i64::from(k) + 1));
            let width = k as usize + 1;
            let result = eval_computation(&lifted.program, &[
                InterpArg::Scalar(ReferenceScalar::I32(2)),
                InterpArg::Tensor(InterpTensor::from_u32(vec![2, width], &vec![0; 2 * width])),
            ]);
            assert_eq!(result.tensors[&out].data, vec![ReferenceScalar::U32(19); 2 * width]);
        }
    }

    #[test]
    fn full_range_staged_u64_is_a_value_but_cannot_wrap_into_an_extent() {
        let src = r#"
fn write<const VALUE: u64>(out: &mut [1] u64) {
    out[0] = VALUE;
}
fn shaped<const VALUE: u64>(out: &mut [VALUE] u64) {
    out[0] = 1u64;
}
"#;
        let checked = check_module(src, &parse_module(src).unwrap()).unwrap();
        let bindings = StagedBindings {
            consts: [("VALUE".into(), ConstValue::U64(u64::MAX))].into(),
            ..Default::default()
        };
        let mono = monomorphize_entry(&checked, "write", bindings.clone(), PrecisionContract::Exact).unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        let out = lifted.param_tensors[&mono.entry.schema.parameters[0].id];
        assert_eq!(lifted.program.params.len(), 1);
        let result = eval_computation(&lifted.program, &[InterpArg::Tensor(InterpTensor::zeros(
            registry::dense(DType::U64), vec![1],
        ))]);
        assert_eq!(result.tensors[&out].data, vec![ReferenceScalar::U64(u64::MAX)]);
        let mono = monomorphize_entry(&checked, "shaped", bindings, PrecisionContract::Exact).unwrap();
        assert!(matches!(lift_monomorphized_entry(&mono), Err(LiftError::UnboundSymbol(_))));
    }

    #[test]
    fn lift_preserves_bound_symbols_and_guarded_rounding() {
        // The unselected branch reads past the last element. The fused product
        // differs from multiplying and rounding to f32 before the addition.
        let src = r#"
fn compute<dim N>(c: f32, x: &[N] f32, out: &mut [N] f32) {
    par for i in 0..N {
        let y = if i + 1 < N { x[i + 1] } else { 1.0 };
        out[i] = fma(x[i], y, c) - (x[i] * y + c);
    }
}
"#;
        for name in ["compute", "renamed"] {
            let src = src.replace("compute", name);
            let ast = parse_module(&src).unwrap();
            let checked = check_module(&src, &ast).unwrap();
            let mono = monomorphize_entry(&checked, name, StagedBindings::default(), PrecisionContract::Exact).unwrap();
            let lifted = lift_monomorphized_entry(&mono).unwrap();
            verify_computation(&lifted.program).unwrap();

            let schema = &mono.entry.schema;
            let ParameterKind::Scalar { symbol, .. } = schema.parameters[0].kind else {
                panic!("expected scalar c");
            };
            let c = lifted.param_scalars[&schema.parameters[0].id];
            assert_eq!(lifted.symbols[&symbol], SymExpr::Param(c));
            let extent = &lifted.symbols[&schema.dimensions[0].symbol];
            let out = lifted.param_tensors[&schema.parameters[2].id];
            let view = lifted.program.views.iter().find_map(|v| match v {
                ViewDecl::Physical { id, view, .. } if *id == out => Some(view),
                _ => None,
            }).unwrap();
            assert_eq!(&view.extents[0], extent);

            let x = 1.0 + f32::EPSILON;
            let y = 1.0 - f32::EPSILON;
            let result = eval_computation(&lifted.program, &[
                InterpArg::Scalar(ReferenceScalar::F32((-1.0f32).to_bits())),
                InterpArg::Scalar(ReferenceScalar::I32(2)),
                InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[x, y])),
                InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[0.0; 2])),
            ]);
            assert_eq!(result.tensors[&out].data, vec![
                ReferenceScalar::F32(x.mul_add(y, -1.0).to_bits()),
                ReferenceScalar::F32(0),
            ]);
        }
    }

    #[test]
    fn lift_multi_plane_kv_encode_decode_interp_matches_projection_golden_bytes() {
        let src = r#"
fn kv_roundtrip<dim D, K: Numeric>(
    src: &[1, D] f32,
    kv:  &mut [1, D] K,
    out: &mut [1, D] f32,
) {
    kv[0, ..] = encode<K>(src[0, ..]);
    par for col in 0..D {
        out[0, col] = f32(kv[0, col]);
    }
}
"#;
        let ast = parse_module(src).expect("parse kv_roundtrip");
        let checked = check_module(src, &ast).expect("check kv_roundtrip");

        // Group 0: constant group (-3.5); Group 1: rounding ties + extremes [0.0 .. 15.0].
        let mut input = vec![-3.5f32; 64];
        for i in 0..15 {
            input[32 + i] = i as f32 + 0.5;
        }
        input[32 + 15] = 15.0;
        for i in 16..32 {
            input[32 + i] = 0.0;
        }

        for repr_name in ["AffineK8", "AffineV4"] {
            let repr_id = registry::representation(repr_name).expect(repr_name);
            let proj = registry::multi_plane_projection(repr_id).expect("projection");

            let mut bindings = StagedBindings::default();
            bindings.reprs.insert("K".into(), repr_id);
            let mono = monomorphize_entry(
                &checked,
                "kv_roundtrip",
                bindings,
                PrecisionContract::default_fidelity_margin(),
            )
            .expect("monomorphize");
            let lifted = lift_monomorphized_entry(&mono).expect("lift");
            verify_computation(&lifted.program).expect("verify");

            // Locate the physical `codes` and `coeffs` views generated for `kv`.
            let kv_codes_tid = lifted.param_tensors[&mono.entry.schema.parameters[1].id];
            let kv_coeffs_tid = TensorId(kv_codes_tid.0 + 1);
            let out_tid = lifted.param_tensors[&mono.entry.schema.parameters[2].id];

            let codes_len = proj.codes_last_extent(64).unwrap() as usize;
            let coeffs_len = proj.coeffs_last_extent(64).unwrap() as usize;

            let src_t = InterpTensor::from_f32(vec![1, 64], &input);
            let kv_codes_t = InterpTensor::zeros(registry::dense(proj.word_dtype), vec![1, codes_len]);
            let kv_coeffs_t =
                InterpTensor::zeros(registry::dense(proj.coeff_dtype), vec![1, coeffs_len]);
            let out_t = InterpTensor::zeros(registry::dense(DType::F32), vec![1, 64]);

            // Bind `kv_coeffs_tid` directly as an extra tensor in the interpreter environment.
            let mut prog = lifted.program.clone();
            prog.params.push(RegionParam::Tensor(kv_coeffs_tid));

            let res = eval_computation(
                &prog,
                &[
                    InterpArg::Scalar(ReferenceScalar::I32(64)),
                    InterpArg::Tensor(src_t),
                    InterpArg::Tensor(kv_codes_t),
                    InterpArg::Tensor(out_t),
                    InterpArg::Tensor(kv_coeffs_t),
                ],
            );

            let (expected_words, expected_coeff_bytes) = proj.encode_slice(&input).unwrap();
            let expected_decoded = proj
                .decode_slice(&expected_words, &expected_coeff_bytes)
                .unwrap();

            // Verify bit-exact parity on the `codes` plane (`u32` words).
            let got_codes = &res.tensors[&kv_codes_tid];
            for (w, &want_word) in expected_words.iter().enumerate() {
                assert_eq!(
                    got_codes.read(&[0, w as i64]),
                    ReferenceScalar::U32(want_word),
                    "{repr_name} code word mismatch at {w}"
                );
            }

            // Verify bit-exact parity on the `coeffs` plane (`f16` bytes).
            let got_coeffs = &res.tensors[&kv_coeffs_tid];
            for c in 0..coeffs_len {
                let want_bits = u16::from_le_bytes([
                    expected_coeff_bytes[c * 2],
                    expected_coeff_bytes[c * 2 + 1],
                ]);
                assert_eq!(
                    got_coeffs.read(&[0, c as i64]),
                    ReferenceScalar::F16(want_bits),
                    "{repr_name} coeff mismatch at {c}"
                );
            }

            // Verify bit-exact parity on decoded `f32` values.
            let got_out = &res.tensors[&out_tid];
            for (i, &want_f) in expected_decoded.iter().enumerate() {
                assert_eq!(
                    got_out.read(&[0, i as i64]),
                    ReferenceScalar::F32(want_f.to_bits()),
                    "{repr_name} decoded output mismatch at {i}"
                );
            }
        }
    }

    #[test]
    fn lift_multi_plane_kv_rejects_non_divisible_constant_extent() {
        let src = r#"
fn bad_kv<K: Numeric>(
    kv: &mut [1, 24] K,
    out: &mut [1, 24] f32,
) {
    par for col in 0..24 {
        out[0, col] = f32(kv[0, col]);
    }
}
"#;
        let ast = parse_module(src).expect("parse bad_kv");
        let checked = check_module(src, &ast).expect("check bad_kv");
        let mut bindings = StagedBindings::default();
        bindings
            .reprs
            .insert("K".into(), registry::representation("AffineK8").expect("AffineK8"));
        let mono = monomorphize_entry(
            &checked,
            "bad_kv",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize");
        let err = lift_monomorphized_entry(&mono).expect_err("non-multiple of 32 must fail");
        assert!(
            matches!(err, LiftError::InvalidMultiPlaneLayout { .. }),
            "expected InvalidMultiPlaneLayout, got {err:?}"
        );
    }
}
