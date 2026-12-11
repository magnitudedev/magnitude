//! Builder and direct metadata lift from [`LogicalEntryV2`] into [`LoopProgramV2`].
//!
//! Provides:
//! - [`LoopProgramV2Builder`]: clean, deterministic builder for constructing
//!   well-formed [`LoopProgramV2`] instances with automatic ID allocation,
//!   canonical [`TractableLayout`] / [`WriteGranularity`] defaults, and work-domain
//!   tracking.
//! - [`lift_logical_entry_v2`]: translates [`LogicalEntryV2`] schema metadata
//!   (`ViewDeclV2`, `RingType`, `ExactFloorSet`, `BindObligation`, `PrecisionContract`,
//!   and `ExprArena` `NatExpr`s) into a [`LiftedEntryV2`] scaffolding.

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use seismic_lang::entry::TensorAccess;
use seismic_lang::expr::{
    AnyExpr, BinaryOp as ExprBinaryOp, ExprArena, NatExpr, NodeView, SymbolId,
    UnaryOp as ExprUnaryOp,
};
use seismic_lang::ids::{ParameterId, RepresentationId};
use seismic_lang::precision::{DeclaredProvenance, PrecisionContract};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry;
use seismic_lang::types::DType;
use seismic_lang::v2::{
    BindObligation, ChannelAbiV2, ExactFloorSet, LazyTableDesc, LazyTableKind, LayoutMode,
    LeaseState, LogicalEntryV2, ParameterKindV2, RefinedIndexTy, TractableLayout, ViewBacking,
    ViewDomain, ViewElem, ViewType, WriteGranularity, CHANNEL_ABI_VERSION,
    CHANNEL_HEADER_ALIGN_BYTES,
};

use crate::{
    AxisId, ControlScopeId, PhysicalView, PureExpr, RegionParam, RegionValue, SlabBacking, StmtId,
    StorageAccess, StorageId, SymExpr, TensorId, TensorRole, UseEdge, ValId, WorkDomainId,
    WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};

use super::{BlockV2, LeaseValId, LoopProgramV2, RingDeclV2, RingId, StmtV2, ViewDeclV2};

pub use super::lift_ast::lift_monomorphized_entry_v2;

/// Error returned by [`lift_logical_entry_v2`] and [`lift_monomorphized_entry_v2`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LiftV2Error {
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
    /// A ring operation was malformed or referenced an unknown ring/lease.
    InvalidRingOp { reason: String },
}

impl fmt::Display for LiftV2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LiftV2Error {}

/// Result of lifting a [`LogicalEntryV2`]: the lowered [`LoopProgramV2`] paired
/// with preserved [`BindObligation`]s and parameter-to-IR ID maps.
#[derive(Clone, Debug)]
pub struct LiftedEntryV2 {
    pub program: LoopProgramV2,
    pub bind_obligations: Vec<BindObligation>,
    pub param_tensors: BTreeMap<ParameterId, TensorId>,
    pub param_scalars: BTreeMap<ParameterId, ValId>,
    pub param_rings: BTreeMap<ParameterId, RingId>,
    pub param_leases: BTreeMap<ParameterId, LeaseValId>,
}

/// Ergonomic builder for constructing well-formed [`LoopProgramV2`] instances.
#[derive(Clone, Debug)]
pub struct LoopProgramV2Builder {
    next_val: u32,
    next_tensor: u32,
    next_storage: u32,
    next_axis: u32,
    next_domain: u32,
    next_scope: u32,
    next_stmt: u32,
    next_ring: u32,
    next_lease: u32,

    source_hash: u64,
    params: Vec<RegionParam>,
    views: Vec<ViewDeclV2>,
    rings: Vec<(RingId, RingDeclV2)>,
    lease_params: Vec<(LeaseValId, RingId, LeaseState)>,
    lease_returns: Vec<LeaseValId>,
    use_edges: Vec<UseEdge>,
    precision: PrecisionContract,
    exact_floors: ExactFloorSet,
    provenance: DeclaredProvenance,
    work_domains: Vec<WorkDomainRecord>,
}

impl Default for LoopProgramV2Builder {
    fn default() -> Self {
        Self::new()
    }
}

impl LoopProgramV2Builder {
    pub fn new() -> Self {
        Self {
            next_val: 0,
            next_tensor: 0,
            next_storage: 0,
            next_axis: 0,
            next_domain: 0,
            next_scope: 0,
            next_stmt: 0,
            next_ring: 0,
            next_lease: 0,
            source_hash: 0,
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

    pub fn fresh_stmt(&mut self) -> StmtId {
        let id = StmtId(self.next_stmt);
        self.next_stmt += 1;
        id
    }

    pub fn fresh_lease(&mut self) -> LeaseValId {
        let id = LeaseValId(self.next_lease);
        self.next_lease += 1;
        id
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
        let strides = canonical_row_major_strides(&extents);
        let elem_bytes = dtype_bytes(decoded_dtype);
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
        self.views.push(ViewDeclV2::Physical {
            id: tid,
            view,
            layout,
            granularity,
            role,
        });
        tid
    }

    /// Add a `ViewDeclV2::LazyTable` declaration.
    pub fn add_lazy_table(&mut self, name: impl Into<String>, kind: LazyTableKind) -> TensorId {
        let tid = self.fresh_tensor();
        let desc = LazyTableDesc {
            table_id: tid.0,
            name: name.into(),
            kind,
        };
        self.views.push(ViewDeclV2::LazyTable { id: tid, desc });
        tid
    }

    /// Add a `&Ring` declaration.
    pub fn add_ring(&mut self, ring_decl: RingDeclV2) -> RingId {
        let id = RingId(self.next_ring);
        self.next_ring += 1;
        self.rings.push((id, ring_decl));
        id
    }

    /// Add an incoming cross-launch `Lease<P, State>` parameter bound to `ring`.
    pub fn add_lease_param(&mut self, ring: RingId, state: LeaseState) -> LeaseValId {
        let id = self.fresh_lease();
        self.lease_params.push((id, ring, state));
        id
    }

    /// Register an outgoing cross-launch `InFlight` lease returned by this program.
    pub fn add_lease_return(&mut self, lease: LeaseValId) {
        self.lease_returns.push(lease);
    }

    pub fn add_use_edge(&mut self, edge: UseEdge) {
        self.use_edges.push(edge);
    }

    pub fn new_block(&mut self, domain: WorkDomainId) -> BlockV2 {
        let scope = self.fresh_scope();
        BlockV2 {
            scope,
            domain,
            params: Vec::new(),
            stmts: Vec::new(),
            yields: Vec::new(),
            local_scratches: Vec::new(),
        }
    }

    pub fn push_stmt(&mut self, block: &mut BlockV2, stmt: StmtV2) -> StmtId {
        let id = self.fresh_stmt();
        block.stmts.push((id, stmt));
        id
    }

    pub fn push_scoped(
        &mut self,
        block: &mut BlockV2,
        make: impl FnOnce(ControlScopeId) -> StmtV2,
    ) -> StmtId {
        let stmt = make(block.scope);
        self.push_stmt(block, stmt)
    }

    pub fn build(self, body: BlockV2, result: RegionValue) -> LoopProgramV2 {
        LoopProgramV2 {
            source_hash: self.source_hash,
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

/// Single-source-of-truth initialized builder and symbol tables derived from a [`LogicalEntryV2`].
/// Shared between [`lift_logical_entry_v2`] and [`lift_monomorphized_entry_v2`] so view layouts,
/// slab backings, lazy tables, host access, write granularities, multi-plane aux views, rings,
/// and cross-launch leases are never duplicated or degraded.
pub(crate) struct InitializedEntryV2 {
    pub builder: LoopProgramV2Builder,
    pub dim_map: BTreeMap<String, SymExpr>,
    pub scalar_vars: BTreeMap<String, (ValId, DType)>,
    pub tensor_vars: BTreeMap<String, TensorId>,
    pub tensor_reprs: BTreeMap<TensorId, RepresentationId>,
    pub tensor_dtypes: BTreeMap<TensorId, DType>,
    pub tensor_extents: BTreeMap<TensorId, Vec<SymExpr>>,
    pub tensor_aux_planes: BTreeMap<TensorId, Vec<TensorId>>,
    pub ring_vars: BTreeMap<String, RingId>,
    pub ring_record_counts: BTreeMap<RingId, SymExpr>,
    pub lease_vars: BTreeMap<String, (LeaseValId, RingId)>,
    pub param_tensors: BTreeMap<ParameterId, TensorId>,
    pub param_scalars: BTreeMap<ParameterId, ValId>,
    pub param_rings: BTreeMap<ParameterId, RingId>,
    pub param_leases: BTreeMap<ParameterId, LeaseValId>,
}

pub(crate) fn init_builder_from_logical_entry(
    entry: &LogicalEntryV2,
) -> Result<InitializedEntryV2, LiftV2Error> {
    let mut builder = LoopProgramV2Builder::new()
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
    let mut ring_vars: BTreeMap<String, RingId> = BTreeMap::new();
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
        if let ParameterKindV2::Scalar { dtype, symbol } = param.kind {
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
        dim_map.insert(dim.name.clone(), sexpr);
    }

    // Bind any remaining arena symbols (e.g. staged `const` params used in shape expressions
    // such as `&[RATE, W] f32` in `pool_rows`).
    for sym in entry.arena.symbols() {
        sym_map
            .entry(sym)
            .or_insert_with(|| SymExpr::Param(builder.add_scalar_param(DType::I32)));
    }

    // Lift all remaining present parameters.
    for param in &entry.schema.parameters {
        if !param.present {
            continue;
        }
        match &param.kind {
            ParameterKindV2::Scalar { .. } => {}
            ParameterKindV2::Refined(refined) => {
                let dtype = refined_storage_dtype(refined);
                let val = builder.add_scalar_param(dtype);
                param_scalars.insert(param.id, val);
                scalar_vars.insert(param.name.clone(), (val, dtype));
            }
            ParameterKindV2::View(view_ty) => {
                let lifted_view =
                    lift_view_param(&mut builder, view_ty, &entry.arena, &sym_map, &param.name)?;
                let tid = lifted_view.primary;
                param_tensors.insert(param.id, tid);
                tensor_vars.insert(param.name.clone(), tid);
                tensor_reprs.insert(tid, lifted_view.repr);
                tensor_dtypes.insert(tid, lifted_view.decoded_dtype);
                tensor_extents.insert(tid, lifted_view.extents);
                if !lifted_view.aux_planes.is_empty() {
                    tensor_aux_planes.insert(tid, lifted_view.aux_planes);
                }
                builder.params.push(RegionParam::Tensor(tid));
            }
            ParameterKindV2::Ring(ring_ty) => {
                let rec_count = lower_nat_expr(ring_ty.record_count, &entry.arena, &sym_map)?;
                let rid = builder.add_ring(RingDeclV2 {
                    record_count: rec_count.clone(),
                    payload_bundle: ring_ty.payload_bundle.clone(),
                    abi: ring_ty.abi.clone(),
                });
                ring_record_counts.insert(rid, rec_count);
                param_rings.insert(param.id, rid);
                ring_vars.insert(param.name.clone(), rid);
            }
            ParameterKindV2::Lease(_) => {}
        }
    }

    // Lift present cross-launch lease parameters after all `&Ring` parameters are registered.
    for param in &entry.schema.parameters {
        if !param.present {
            continue;
        }
        if let ParameterKindV2::Lease(lease_ty) = &param.kind {
            let rid = match param_rings.get(&lease_ty.ring_param).copied() {
                Some(r) => r,
                None => {
                    let rec_count = SymExpr::Const(1);
                    let r = builder.add_ring(RingDeclV2 {
                        record_count: rec_count.clone(),
                        payload_bundle: Vec::new(),
                        abi: ChannelAbiV2 {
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

    Ok(InitializedEntryV2 {
        builder,
        dim_map,
        scalar_vars,
        tensor_vars,
        tensor_reprs,
        tensor_dtypes,
        tensor_extents,
        tensor_aux_planes,
        ring_vars,
        ring_record_counts,
        lease_vars,
        param_tensors,
        param_scalars,
        param_rings,
        param_leases,
    })
}

/// Direct metadata lift from a monomorphized [`LogicalEntryV2`] into a [`LiftedEntryV2`].
///
/// Translates:
/// - `schema.dimensions` -> symbolic dimension map for `NatExpr -> SymExpr`
/// - `schema.parameters` -> `ViewDeclV2` (skipping dead-code-eliminated absent optional ports),
///   scalar `RegionParam`s, `RingId`s, and `LeaseValId`s
/// - `precision`, `exact_floors`, `provenance`, and `schema.bind_obligations`
pub fn lift_logical_entry_v2(entry: &LogicalEntryV2) -> Result<LiftedEntryV2, LiftV2Error> {
    let mut init = init_builder_from_logical_entry(entry)?;
    let root_domain = init
        .builder
        .add_work_domain(WorkDomainKind::StraightLine, false);
    let body = init.builder.new_block(root_domain);
    let result = RegionValue::Scalar(PureExpr::Const(ReferenceScalar::I32(0)), DType::I32);
    let program = init.builder.build(body, result);

    Ok(LiftedEntryV2 {
        program,
        bind_obligations: entry.schema.bind_obligations.clone(),
        param_tensors: init.param_tensors,
        param_scalars: init.param_scalars,
        param_rings: init.param_rings,
        param_leases: init.param_leases,
    })
}

struct LiftedViewParam {
    primary: TensorId,
    repr: RepresentationId,
    decoded_dtype: DType,
    extents: Vec<SymExpr>,
    aux_planes: Vec<TensorId>,
}

fn lift_view_param(
    builder: &mut LoopProgramV2Builder,
    view_ty: &ViewType,
    arena: &ExprArena,
    sym_map: &HashMap<SymbolId, SymExpr>,
    param_name: &str,
) -> Result<LiftedViewParam, LiftV2Error> {
    let tid = builder.fresh_tensor();
    let (repr, decoded_dtype) = view_elem_repr_and_dtype(&view_ty.elem);
    match &view_ty.backing {
        ViewBacking::LazyTable(desc) => {
            let extents = lower_view_domain_extents(&view_ty.domain, arena, sym_map)?;
            builder.views.push(ViewDeclV2::LazyTable {
                id: tid,
                desc: desc.clone(),
            });
            Ok(LiftedViewParam {
                primary: tid,
                repr,
                decoded_dtype,
                extents,
                aux_planes: Vec::new(),
            })
        }
        ViewBacking::Storage(storage_backing) => {
            let extents = lower_view_domain_extents(&view_ty.domain, arena, sym_map)?;
            let strides = canonical_row_major_strides(&extents);
            let (access, role) =
                tensor_access_to_storage(storage_backing.access, storage_backing.slab.is_some());
            let storage = builder.fresh_storage();
            let elem_bytes = i64::from(dtype_bytes(decoded_dtype));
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
            let layout = match &view_ty.layout {
                Some(l) => l.clone(),
                None => {
                    if !matches!(view_ty.domain, ViewDomain::Rectangular(_)) {
                        return Err(LiftV2Error::MissingStorageLayout {
                            param: param_name.to_string(),
                        });
                    }
                    TractableLayout {
                        modes: Vec::new(),
                        is_canonical_contiguous: true,
                        min_origin_align_bytes: dtype_bytes(decoded_dtype).max(4),
                    }
                }
            };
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
            builder.views.push(ViewDeclV2::Physical {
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
                    let aux_strides = canonical_row_major_strides(&extents);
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
                    builder.views.push(ViewDeclV2::Physical {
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
            })
        }
    }
}

fn lower_view_domain_extents(
    domain: &ViewDomain,
    arena: &ExprArena,
    sym_map: &HashMap<SymbolId, SymExpr>,
) -> Result<Vec<SymExpr>, LiftV2Error> {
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
) -> Result<SymExpr, LiftV2Error> {
    Ok(lower_any_expr(AnyExpr::Nat(expr), arena, sym_map)?.simplify())
}

fn lower_any_expr(
    expr: AnyExpr,
    arena: &ExprArena,
    sym_map: &HashMap<SymbolId, SymExpr>,
) -> Result<SymExpr, LiftV2Error> {
    match arena.view(expr) {
        NodeView::NatConst(v) => Ok(SymExpr::Const(
            i64::try_from(v).map_err(|_| LiftV2Error::UnsupportedNatExpr(format!("NatConst overflow: {v}")))?,
        )),
        NodeView::IntConst(v) => Ok(SymExpr::Const(v)),
        NodeView::BoolConst(b) => Ok(SymExpr::Const(i64::from(b))),
        NodeView::ScalarConst { dtype, bits } if dtype.is_int() => Ok(SymExpr::Const(bits as i64)),
        NodeView::Symbol(sym) => sym_map
            .get(&sym)
            .cloned()
            .ok_or(LiftV2Error::UnboundSymbol(sym)),
        NodeView::Unary { op, operand } => match op {
            ExprUnaryOp::IntFromNat | ExprUnaryOp::NatFromInt | ExprUnaryOp::IntFromScalar => {
                lower_any_expr(operand, arena, sym_map)
            }
            other => Err(LiftV2Error::UnsupportedNatExpr(format!("unary {other:?}"))),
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
                other => Err(LiftV2Error::UnsupportedNatExpr(format!("binary {other:?}"))),
            }
        }
        other => Err(LiftV2Error::UnsupportedNatExpr(format!("{other:?}"))),
    }
}

fn view_elem_repr_and_dtype(elem: &ViewElem) -> (RepresentationId, DType) {
    match elem {
        ViewElem::Scalar(dt) => (registry::dense(*dt), *dt),
        ViewElem::Refined(r) => {
            let dt = refined_storage_dtype(r);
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

fn refined_storage_dtype(r: &RefinedIndexTy) -> DType {
    match r {
        RefinedIndexTy::Index { storage, .. }
        | RefinedIndexTy::Range { storage, .. }
        | RefinedIndexTy::OptIndex { storage, .. } => *storage,
        RefinedIndexTy::NicheEnum(e) => e.storage,
    }
}

fn tensor_access_to_storage(access: TensorAccess, is_slab: bool) -> (StorageAccess, TensorRole) {
    let mutable = matches!(
        access,
        TensorAccess::Mutable | TensorAccess::Host { write: true }
    );
    let storage_access = if is_slab {
        StorageAccess::Slab { writable: mutable }
    } else {
        match access {
            TensorAccess::Owned | TensorAccess::Shared => StorageAccess::DeviceRead,
            TensorAccess::Mutable => StorageAccess::DeviceReadWrite,
            TensorAccess::Host { write: false } => StorageAccess::HostRead,
            TensorAccess::Host { write: true } => StorageAccess::HostWrite,
        }
    };
    let role = match access {
        TensorAccess::Owned | TensorAccess::Shared | TensorAccess::Host { write: false } => {
            TensorRole::Input
        }
        TensorAccess::Mutable | TensorAccess::Host { write: true } => TensorRole::InOut,
    };
    (storage_access, role)
}

fn canonical_row_major_strides(extents: &[SymExpr]) -> Vec<SymExpr> {
    let mut strides = vec![SymExpr::Const(1); extents.len()];
    for i in (0..extents.len().saturating_sub(1)).rev() {
        strides[i] = SymExpr::Mul(
            Box::new(strides[i + 1].clone()),
            Box::new(extents[i + 1].clone()),
        )
        .simplify();
    }
    strides
}

fn dtype_bytes(dtype: DType) -> u32 {
    match dtype {
        DType::Bool => 1,
        DType::F16 | DType::BF16 => 2,
        DType::F32 | DType::I32 | DType::U32 => 4,
        DType::U64 => 8,
    }
}

fn hash_entry_identity(entry: &LogicalEntryV2) -> u64 {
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
