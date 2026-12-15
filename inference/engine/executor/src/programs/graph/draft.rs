//! A drafter declares its tensors and typed entry calls once per shape.
//! The same declaration supplies the device-free census and the live step.
//! Seismic places scratch from the actual reads and writes. A submitted step
//! owns the runtime's index proofs, hazards, and device completion.

use crate::{
    device_table::ResidentTable,
    inventory::KernelSpecialization,
    native::{dense_geometry_key, KernelNodeSpec, NodeActions, StepGraphComposer, TargetCatalog},
    OutputLease, ProgramStorage, WorkspaceLease,
};
use magnitude_family_contracts::WeightRole;
use seismic::{
    kernel::{
        align_up_256, record_host_tensor_shadow, BindingGenerations, CompiledStepPlan,
        CompiledKernel, ComposedStepGraph, DispatchEncoder,
        KernelEntry, LeaseHandle, RingHandle, RowRegime, ScratchSlotId, ScratchWriteSpec,
        StepCompletion, StepGraphError, StepNodeId, WriteCoverageProof, ARENA_ALIGN_BYTES,
    },
    BackendName, Charges, DeviceId, Element, GraphCensus, LaunchedGraph, PrecisionContract,
    Tensor,
};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Port(usize);

#[derive(Clone, Debug)]
pub(crate) enum Arg {
    Read(Port),
    Write(Port),
    /// The launch consumes the previous contents before updating the port.
    /// Its encoder binds a single mutable tensor and its graph sees both effects.
    Update(Port),
    Planes(Vec<Port>, bool),
    Absent,
    Dim(u64),
    DimBinding(Port),
    F32(f32),
    F32Binding(Port),
    U32(u32),
    U32Binding(Port),
    U64Binding(Port),
    Ring(Port),
    RingLease(Port),
    I32(i32),
    U64(u64),
    Bool(bool),
}

impl Arg {
    fn tensors(&self) -> (&[Port], bool) {
        match self {
            Self::Read(p) => (std::slice::from_ref(p), false),
            Self::Write(p) | Self::Update(p) => (std::slice::from_ref(p), true),
            Self::Planes(ports, mutable) => (ports, *mutable),
            _ => (&[], false),
        }
    }
}

type Arguments = [(&'static str, Arg)];
type Dimensions = Vec<(&'static str, u64)>;

/// The set deduplicates formation work. The ordered sequence preserves
/// multiplicity and concrete dimensions for per-invocation demand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DraftCensus {
    retained: u128,
    boundaries: Vec<usize>,
    precision: PrecisionContract,
    backend: BackendName,
    pub kernels: HashSet<KernelSpecialization>,
    pub calls: Vec<(KernelSpecialization, Dimensions)>,
    pub graphs: Vec<LaunchedGraph>,
    pub proposals: Vec<(u8, u64, u64, std::ops::Range<usize>)>,
    pub weights: Vec<Vec<WeightRole>>,
}

impl DraftCensus {
    /// Start a demand quote with an already formed pass. A transaction that
    /// reuses the pass still executes its calls and crosses a submission
    /// boundary, while its graph and retained storage are charged once.
    pub(crate) fn begin_after(&mut self, pass: std::ops::Range<usize>) -> usize {
        let start = self.calls.len();
        assert!(!pass.is_empty() && pass.end <= start);
        self.calls.extend_from_within(pass.clone());
        self.weights.extend_from_within(pass.clone());
        for index in 0..self.boundaries.len() {
            let at = self.boundaries[index];
            if pass.start < at && at < pass.end {
                self.boundaries.push(start + (at - pass.start));
            }
        }
        self.boundaries.push(self.calls.len());
        start
    }

    pub(crate) fn boundaries_for(&self, calls: std::ops::Range<usize>) -> u64 {
        self.boundaries
            .iter()
            .filter(|&&at| calls.start < at && at < calls.end)
            .count() as u64
    }

    /// Host storage retained by the declared classes. Kernel binaries and
    /// backend capture memory have separate owners in the device assessment.
    pub(crate) fn host_bytes(&self) -> Result<u64, String> {
        u64::try_from(self.retained).map_err(|_| "draft host bytes overflow".into())
    }

    /// Vulkan stores the argument block. Its estimate covers all backends
    /// when the caller is only selecting a candidate device.
    pub(crate) fn new(precision: PrecisionContract) -> Self {
        Self::for_backend(precision, BackendName::Vulkan)
    }

    pub(crate) fn for_backend(precision: PrecisionContract, backend: BackendName) -> Self {
        Self {
            precision,
            backend,
            retained: 0,
            boundaries: Vec::new(),
            kernels: HashSet::new(),
            calls: Vec::new(),
            graphs: Vec::new(),
            proposals: Vec::new(),
            weights: Vec::new(),
        }
    }
}

pub(crate) enum DraftCatalog<'a> {
    Live(&'a mut TargetCatalog),
    Census(&'a mut DraftCensus),
}

impl<'a> From<&'a mut TargetCatalog> for DraftCatalog<'a> {
    fn from(value: &'a mut TargetCatalog) -> Self {
        Self::Live(value)
    }
}

impl<'a> From<&'a mut DraftCensus> for DraftCatalog<'a> {
    fn from(value: &'a mut DraftCensus) -> Self {
        Self::Census(value)
    }
}

impl<'a> From<&'a mut DraftCatalog<'_>> for DraftCatalog<'a> {
    fn from(value: &'a mut DraftCatalog<'_>) -> Self {
        match value {
            DraftCatalog::Live(live) => Self::Live(live),
            DraftCatalog::Census(census) => Self::Census(census),
        }
    }
}

#[derive(Debug)]
struct Shape {
    element: Element,
    extents: Box<[u64]>,
    bytes: u64,
}

impl Shape {
    fn new(element: Element, extents: &[u64]) -> Self {
        Self {
            element,
            extents: extents.into(),
            bytes: element
                .canonical_byte_len(extents)
                .expect("valid draft tensor geometry"),
        }
    }
}

enum Decl {
    External,
    Weight(WeightRole),
    Scalar,
    Local(Shape),
    Input(Shape),
    Constant(Shape, Vec<u8>),
    Output(Shape),
    View {
        root: Port,
        shape: Shape,
        offset: u64,
    },
}

impl Decl {
    fn shape(&self) -> &Shape {
        match self {
            Self::Local(s)
            | Self::Input(s)
            | Self::Output(s)
            | Self::Constant(s, _)
            | Self::View { shape: s, .. } => s,
            Self::External | Self::Weight(_) | Self::Scalar => {
                panic!("an unshaped binding needs an explicit view")
            }
        }
    }
}

/// Preserve the typed entry contract across heterogeneous draft calls.
/// Tensor views and scalar dimensions become concrete only at submission.
trait DraftEntry: Send + Sync {
    fn bind<'a>(
        &self,
        node: StepNodeId,
        encoded: DispatchEncoder<'a>,
        actions: &mut NodeActions<'a>,
    ) -> Result<(), StepGraphError>;
}

impl<E: KernelEntry + Send + Sync> DraftEntry for CompiledKernel<E>
where
    E::Spec: Send + Sync,
{
    fn bind<'a>(
        &self,
        node: StepNodeId,
        encoded: DispatchEncoder<'a>,
        actions: &mut NodeActions<'a>,
    ) -> Result<(), StepGraphError> {
        actions.bind_encoded(node, self, encoded, None)?;
        Ok(())
    }
}

struct Call {
    node: StepNodeId,
    kernel: Arc<dyn DraftEntry>,
    args: Box<Arguments>,
}

/// A streamed table must learn the selected IDs before it can ensure
/// residency. This is the only host boundary in a draft transaction.
struct Landing {
    after: usize,
    role: WeightRole,
    ids: Port,
    slots: Port,
}

pub(crate) struct DraftGraph<'a> {
    landings: Vec<Landing>,
    catalog: DraftCatalog<'a>,
    composer: StepGraphComposer,
    declarations: Vec<Decl>,
    locals: HashMap<Port, Local>,
    calls: Vec<Call>,
    census: GraphCensus,
}

/// Only a whole first write licenses reuse of a Seismic scratch slot.
/// A buffer assembled from several writes to slices must keep those slices
/// contiguous. Reserve that buffer together in the caller's workspace.
enum Local {
    Placed(ScratchSlotId),
    Assembled(Vec<std::ops::Range<u64>>),
}

impl<'a> DraftGraph<'a> {
    pub(crate) fn new(catalog: impl Into<DraftCatalog<'a>>) -> Self {
        Self {
            catalog: catalog.into(),
            landings: Vec::new(),
            composer: StepGraphComposer::new(DeviceId(0), true),
            declarations: Vec::new(),
            locals: HashMap::new(),
            calls: Vec::new(),
            census: GraphCensus::default(),
        }
    }

    pub(crate) fn precision(&self) -> PrecisionContract {
        match &self.catalog {
            DraftCatalog::Live(catalog) => catalog.precision().clone(),
            DraftCatalog::Census(census) => census.precision.clone(),
        }
    }

    pub(crate) fn launches(&self) -> usize {
        self.census.launches as usize
    }

    fn declare(&mut self, decl: Decl) -> Port {
        let id = Port(self.declarations.len());
        self.declarations.push(decl);
        id
    }

    pub(crate) fn land_device_rows(
        &mut self,
        role: WeightRole,
        ids: Port,
        count: u64,
    ) -> Result<Port, String> {
        let after = self.launches();
        if after == 0 || self.landings.last().is_some_and(|l| l.after == after) {
            return Err("a device-selected table requires a preceding producer".into());
        }
        let shape = self.declarations[ids.0].shape();
        if shape.element != Element::i32() || Some(shape.bytes) != count.checked_mul(4) {
            return Err("device-selected rows require one optional index per token".into());
        }
        let slots = self.input(Element::i32(), &[count]);
        self.landings.push(Landing {
            after,
            role,
            ids,
            slots,
        });
        Ok(slots)
    }

    pub(crate) fn external(&mut self) -> Port {
        self.declare(Decl::External)
    }

    pub(crate) fn weight(&mut self, role: WeightRole) -> Port {
        self.declare(Decl::Weight(role))
    }

    pub(crate) fn scalar(&mut self) -> Port {
        self.declare(Decl::Scalar)
    }

    pub(crate) fn local(&mut self, element: Element, extents: &[u64]) -> Port {
        self.declare(Decl::Local(Shape::new(element, extents)))
    }

    pub(crate) fn input(&mut self, element: Element, extents: &[u64]) -> Port {
        self.declare(Decl::Input(Shape::new(element, extents)))
    }

    pub(crate) fn output(&mut self, element: Element, extents: &[u64]) -> Port {
        self.declare(Decl::Output(Shape::new(element, extents)))
    }

    pub(crate) fn constant(&mut self, element: Element, extents: &[u64], bytes: Vec<u8>) -> Port {
        if let Some(i) = self.declarations.iter().position(|d| {
            matches!(d, Decl::Constant(s, data)
                if s.element == element && &*s.extents == extents && data == &bytes)
        }) {
            return Port(i);
        }
        let shape = Shape::new(element, extents);
        assert_eq!(shape.bytes, bytes.len() as u64, "draft constant shape");
        self.declare(Decl::Constant(shape, bytes))
    }

    fn root(&self, p: Port) -> (Port, u64) {
        match self.declarations[p.0] {
            Decl::View { root, offset, .. } => (root, offset),
            _ => (p, 0),
        }
    }

    pub(crate) fn view(
        &mut self,
        p: Port,
        element: Element,
        extents: &[u64],
        byte_offset: u64,
    ) -> Port {
        let shape = Shape::new(element, extents);
        let base = &self.declarations[p.0];
        if !matches!(base, Decl::External | Decl::Weight(_)) {
            assert!(
                byte_offset
                    .checked_add(shape.bytes)
                    .is_some_and(|end| end <= base.shape().bytes),
                "draft view exceeds its parent"
            );
        }
        let (root, parent_offset) = self.root(p);
        let offset = parent_offset
            .checked_add(byte_offset)
            .expect("draft view offset");
        self.declare(Decl::View {
            root,
            shape,
            offset,
        })
    }

    pub(crate) fn reshape(&mut self, p: Port, extents: &[u64]) -> Port {
        let shape = self.declarations[p.0].shape();
        assert_eq!(
            shape.element.canonical_byte_len(extents).unwrap(),
            shape.bytes,
            "draft reshape"
        );
        self.view(p, shape.element, extents, 0)
    }

    pub(crate) fn slice_leading(&mut self, p: Port, start: u64, end: u64) -> Port {
        let shape = self.declarations[p.0].shape();
        assert!(
            shape.element.can_slice_leading(&shape.extents, start, end),
            "draft slice"
        );
        let mut extents = shape.extents.clone();
        let offset = (shape.bytes / extents[0]) * start;
        extents[0] = end - start;
        self.view(p, shape.element, &extents, offset)
    }

    fn access(&mut self, node: &mut KernelNodeSpec, p: Port, write: bool) -> Result<(), String> {
        let (root, offset) = self.root(p);
        let shape = match &self.declarations[root.0] {
            Decl::Local(s) => s,
            Decl::Scalar => return Err(format!("{} binds a scalar as a tensor", node.name)),
            Decl::Input(_) | Decl::Constant(..) if write => {
                return Err(format!("{} writes an upload tensor", node.name));
            }
            _ => return Ok(()),
        };
        let end = offset + self.declarations[p.0].shape().bytes;
        let whole = offset == 0 && end == shape.bytes;
        if let std::collections::hash_map::Entry::Vacant(entry) = self.locals.entry(root) {
            if !write {
                return Err(format!(
                    "{} reads uninitialized scratch {root:?}",
                    node.name
                ));
            }
            let local = if whole {
                let dims = shape
                    .extents
                    .iter()
                    .map(|&n| n as usize)
                    .collect::<Vec<_>>();
                let geometry = dense_geometry_key(root.0 as u64, shape.element, &dims);
                Local::Placed(
                    self.composer
                        .add_scratch_slot(shape.bytes, ARENA_ALIGN_BYTES, geometry)
                        .map_err(|e| format!("{} scratch: {e:?}", node.name))?,
                )
            } else {
                Local::Assembled(Vec::new())
            };
            entry.insert(local);
        }
        match self.locals.get_mut(&root).expect("registered scratch") {
            Local::Placed(slot) if write && whole => {
                node.scratch_writes.push(ScratchWriteSpec {
                    slot: *slot,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                });
            }
            Local::Placed(slot) => {
                // A patch of a previously initialized value keeps the rest alive.
                node.scratch_reads.push(*slot);
            }
            Local::Assembled(spans) if write => {
                let mut merged = offset..end;
                spans.retain(|span| {
                    if span.end < merged.start || span.start > merged.end {
                        return true;
                    }
                    merged.start = merged.start.min(span.start);
                    merged.end = merged.end.max(span.end);
                    false
                });
                spans.push(merged);
            }
            Local::Assembled(spans) => {
                if !spans
                    .iter()
                    .any(|span| span.start <= offset && span.end >= end)
                {
                    return Err(format!("{} reads unwritten bytes of {root:?}", node.name));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn call<E>(&mut self, spec: &E::Spec, args: &Arguments) -> Result<(), String>
    where
        E: KernelEntry + Send + Sync,
        E::Spec: Send + Sync + 'static,
    {
        let bindings = E::encode_spec(spec);
        for (name, present) in &bindings.optional_ports {
            let bound = args
                .iter()
                .any(|(n, arg)| *n == name.as_str() && !matches!(arg, Arg::Absent));
            if bound != *present {
                return Err(format!(
                    "{} optional parameter {name} differs from its specialization",
                    E::ENTRY_NAME
                ));
            }
        }
        let mut node = KernelNodeSpec::new(
            E::ENTRY_NAME,
            self.composer.device_id(),
            self.composer.last_node().into_iter().collect(),
            Default::default(),
        );
        if let Some(landing) = self.landings.last().filter(|l| l.after == self.launches()) {
            // Keep its source live through the host read.
            self.access(&mut node, landing.ids, false)?;
        }
        let mut buffers = 0;
        let mut words = 0;
        for (index, (name, arg)) in args.iter().enumerate() {
            if args[..index].iter().any(|(prev, _)| name == prev) {
                return Err(format!("{} binds {name} twice", E::ENTRY_NAME));
            }
            let (ports, write) = arg.tensors();
            for &port in ports {
                if matches!(arg, Arg::Update(_)) {
                    self.access(&mut node, port, false)?;
                }
                self.access(&mut node, port, write)?;
                buffers += 1;
            }
            words += match arg {
                Arg::Ring(_) => {
                    buffers += 1;
                    0
                }
                Arg::Dim(_) | Arg::DimBinding(_) | Arg::U64(_) | Arg::U64Binding(_) => 8,
                Arg::RingLease(_) => 12,
                Arg::U32Binding(_) => 4,
                Arg::U32(_) | Arg::I32(_) | Arg::F32(_) | Arg::F32Binding(_) | Arg::Bool(_) => 4,
                _ => 0,
            };
        }
        let node = self
            .composer
            .add_kernel_node(node)
            .map_err(|e| format!("{}: {e:?}", E::ENTRY_NAME))?;
        let regime = RowRegime::General;
        let backend = match &mut self.catalog {
            DraftCatalog::Live(catalog) => {
                let kernel = catalog
                    .prepare_with_regime::<E>(spec, regime)
                    .map_err(|e| e.to_string())?;
                self.calls.push(Call {
                    node,
                    kernel,
                    args: args.into(),
                });
                catalog.device().backend()
            }
            DraftCatalog::Census(census) => {
                let specialization = KernelSpecialization::of::<E>(spec, regime);
                let dimensions = args
                    .iter()
                    .filter_map(|(name, arg)| match arg {
                        Arg::Dim(value) => Some((*name, *value)),
                        _ => None,
                    })
                    .collect();
                census.retained += std::mem::size_of::<Call>() as u128
                    + std::mem::size_of_val(args) as u128
                    + args
                        .iter()
                        .map(|(_, a)| match a {
                            Arg::Planes(v, _) => std::mem::size_of_val(&v[..]) as u128,
                            _ => 0,
                        })
                        .sum::<u128>();
                census.kernels.insert(specialization.clone());
                census.calls.push((specialization, dimensions));
                let weights = args
                    .iter()
                    .flat_map(|(_, arg)| {
                        let (ports, write) = arg.tensors();
                        if write && !matches!(arg, Arg::Update(_)) {
                            &[][..]
                        } else {
                            ports
                        }
                    })
                    .filter_map(|&p| {
                        let root = match self.declarations[p.0] {
                            Decl::View { root, .. } => root,
                            _ => p,
                        };
                        match self.declarations[root.0] {
                            Decl::Weight(role) => Some(role),
                            _ => None,
                        }
                    })
                    .collect();
                census.weights.push(weights);
                census.backend
            }
        };
        let bytes = seismic::graph_argument_bytes(backend, buffers, words);
        self.census = self
            .census
            .plus(GraphCensus::launch(bytes))
            .ok_or("draft census overflow")?;
        Ok(())
    }

    /// The exact same layout is used to reserve and to bind a class.
    fn layout(self) -> Result<(Layout, Vec<ComposedStepGraph>, Vec<Call>), String> {
        if self
            .landings
            .last()
            .is_some_and(|l| l.after == self.launches())
        {
            return Err("streamed table has no consumer".into());
        }
        let graph = self
            .composer
            .finalize()
            .map_err(|e| format!("draft graph: {e:?}"))?;
        let placement = graph.workspace_placement();
        let mut storage = ProgramStorage {
            workspace: placement.total_bytes,
            ..Default::default()
        };
        let reserve = |cursor: &mut u64, shape: &Shape| -> Result<u64, String> {
            let offset = align_up_256(*cursor);
            *cursor = offset
                .checked_add(shape.bytes)
                .ok_or("draft storage overflow")?;
            Ok(offset)
        };
        let mut offsets = Vec::with_capacity(self.declarations.len());
        for (index, decl) in self.declarations.iter().enumerate() {
            let offset = match decl {
                Decl::Local(shape) => match self.locals.get(&Port(index)) {
                    Some(Local::Placed(slot)) => placement.slot_offsets[slot],
                    Some(Local::Assembled(_)) => reserve(&mut storage.workspace, shape)?,
                    None => return Err(format!("unused draft local {index}")),
                },
                Decl::Input(shape) | Decl::Constant(shape, _) => {
                    reserve(&mut storage.upload, shape)?
                }
                Decl::Output(shape) => reserve(&mut storage.output, shape)?,
                Decl::External | Decl::Weight(_) | Decl::Scalar | Decl::View { .. } => 0,
            };
            offsets.push(offset);
        }
        // Each streamed landing ends one submission. The final step
        // owns the last submission in both the quote and the live class.
        let mut recorded = self.census;
        recorded.graphs = self.landings.len() as u64;
        let recorded = GraphCensus::graph(recorded).ok_or("draft graph count overflow")?;
        if let DraftCatalog::Census(census) = self.catalog {
            let start = census.calls.len() - graph.nodes().len();
            census
                .boundaries
                .extend(self.landings.iter().map(|l| start + l.after));
            census.graphs.push(LaunchedGraph {
                graph: recorded,
                pinned_runs: 1,
                runs: 1,
            });
            census.retained += std::mem::size_of::<Prepared>() as u128
                + std::mem::size_of_val(&offsets[..]) as u128
                + std::mem::size_of_val(&self.declarations[..]) as u128
                + std::mem::size_of_val(&self.landings[..]) as u128
                + (1 + self.landings.len() as u128)
                    * (std::mem::size_of::<ComposedStepGraph>() as u128
                        + std::mem::size_of::<CompiledStepPlan>() as u128)
                + 2 * std::mem::size_of_val(graph.nodes()) as u128;
            for decl in &self.declarations {
                if !matches!(decl, Decl::External | Decl::Scalar | Decl::Weight(_)) {
                    census.retained += std::mem::size_of_val(&decl.shape().extents[..]) as u128;
                }
                if let Decl::Constant(_, data) = decl {
                    census.retained += data.len() as u128;
                }
            }
        }
        // Place once across the full declaration. A landing partitions
        // submission only. All phases bind the same caller-owned regions.
        let graphs = graph
            .into_submissions(self.landings.iter().map(|landing| landing.after))
            .map_err(|e| format!("draft step: {e:?}"))?;
        Ok((
            Layout {
                recorded,
                storage,
                landings: self.landings,
                declarations: self.declarations,
                offsets,
            },
            graphs,
            self.calls,
        ))
    }

    pub(crate) fn storage(self) -> Result<ProgramStorage, String> {
        Ok(self.layout()?.0.storage)
    }

    pub(crate) fn finish(self) -> Result<DraftPlan, String> {
        if matches!(self.catalog, DraftCatalog::Census(_)) {
            return Err("a device-free draft census cannot submit a step".into());
        }
        let (layout, graphs, calls) = self.layout()?;
        Ok(DraftPlan(Arc::new(Prepared {
            layout,
            graphs,
            calls,
        })))
    }
}

struct Layout {
    recorded: GraphCensus,
    landings: Vec<Landing>,
    storage: ProgramStorage,
    declarations: Vec<Decl>,
    offsets: Vec<u64>,
}

struct Prepared {
    layout: Layout,
    graphs: Vec<ComposedStepGraph>,
    calls: Vec<Call>,
}

#[derive(Clone)]
pub(crate) struct DraftPlan(Arc<Prepared>);

impl DraftPlan {
    /// One binding of every distinct prepared class in the rank's serial slot.
    pub(crate) fn recordings<'a>(plans: impl IntoIterator<Item = &'a Self>) -> Result<GraphCensus, String> {
        plans.into_iter().try_fold(GraphCensus::default(), |total, plan| {
            total.plus(plan.0.layout.recorded).ok_or_else(|| "draft graph census overflow".into())
        })
    }

    pub(crate) fn storage(&self) -> ProgramStorage {
        self.0.layout.storage
    }

    pub(crate) fn bind(&self, charges: &Charges) -> DraftRun {
        let compiled = self
            .0
            .graphs
            .iter()
            .cloned()
            .map(|graph| {
                seismic::step::compile(graph, charges)
                    .expect("draft declarations are independent of an opening")
            })
            .collect();
        DraftRun {
            plan: self.clone(),
            compiled,
            generation: 0,
        }
    }
}

/// One physical step plan and replay cache per bound class.
pub(crate) struct DraftRun {
    plan: DraftPlan,
    compiled: Vec<CompiledStepPlan>,
    generation: u64,
}

enum Bound {
    Empty,
    PendingUpload(Tensor),
    Tensor(Tensor),
    Ring(RingHandle),
    F32(f32),
    U32(u32),
    U64(u64),
}

pub(crate) struct DraftBindings {
    plan: DraftPlan,
    ports: Vec<Bound>,
    tables: HashMap<WeightRole, ResidentTable>,
    // A write advances the entire backing's generation. Publish host metadata
    // only after the last sibling upload so the cache sees the final generation.
    metadata: Vec<(Port, Vec<u8>)>,
}

impl DraftBindings {
    pub(crate) fn set_table(&mut self, role: WeightRole, table: &ResidentTable) {
        self.tables.insert(role, table.clone());
    }

    fn land(&mut self, landing: &Landing) -> Result<(), String> {
        let table = self
            .tables
            .get(&landing.role)
            .ok_or_else(|| format!("missing draft table {:?}", landing.role))?;
        let ids = self
            .get(landing.ids)?
            .read_to_host()
            .map_err(|e| e.to_string())?;
        let ids: Vec<_> = ids
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let physical = table.indices(&ids)?;
        let bytes: Vec<_> = physical.into_iter().flat_map(i32::to_le_bytes).collect();
        self.write(landing.slots, &bytes)
    }

    pub(crate) fn set(&mut self, p: Port, tensor: &Tensor) {
        assert!(
            matches!(
                self.plan.0.layout.declarations[p.0],
                Decl::External | Decl::Weight(_)
            ),
            "only external draft tensors accept a binding"
        );
        self.ports[p.0] = Bound::Tensor(tensor.clone());
    }

    pub(crate) fn set_f32(&mut self, p: Port, value: f32) {
        self.set_scalar(p, Bound::F32(value));
    }

    pub(crate) fn set_u32(&mut self, p: Port, value: u32) {
        self.set_scalar(p, Bound::U32(value));
    }

    pub(crate) fn set_u64(&mut self, p: Port, value: u64) {
        self.set_scalar(p, Bound::U64(value));
    }

    pub(crate) fn set_ring(&mut self, p: Port, value: &RingHandle) {
        self.set_scalar(p, Bound::Ring(value.clone()));
    }

    fn set_scalar(&mut self, p: Port, value: Bound) {
        assert!(matches!(self.plan.0.layout.declarations[p.0], Decl::Scalar));
        self.ports[p.0] = value;
    }

    pub(crate) fn tensor(&self, p: Port) -> &Tensor {
        self.get(p).expect("bound draft tensor")
    }

    fn get(&self, p: Port) -> Result<&Tensor, String> {
        if let Decl::View { root, .. } = self.plan.0.layout.declarations[p.0] {
            if matches!(self.ports[root.0], Bound::PendingUpload(_)) {
                return Err(format!("draft view {p:?} reads missing upload {root:?}"));
            }
        }
        match &self.ports[p.0] {
            Bound::Tensor(tensor) => Ok(tensor),
            _ => Err(format!("unbound draft tensor {p:?}")),
        }
    }

    pub(crate) fn write(&mut self, p: Port, bytes: &[u8]) -> Result<(), String> {
        if !matches!(
            self.plan.0.layout.declarations[p.0],
            Decl::Input(_) | Decl::Output(_)
        ) {
            return Err(format!(
                "draft upload requires an input or output root, got {p:?}"
            ));
        }
        let mut tensor = match std::mem::replace(&mut self.ports[p.0], Bound::Empty) {
            Bound::PendingUpload(tensor) | Bound::Tensor(tensor) => tensor,
            _ => return Err(format!("unbound draft upload {p:?}")),
        };
        tensor.write_from_host(bytes).map_err(|e| e.to_string())?;
        if matches!(self.plan.0.layout.declarations[p.0], Decl::Input(_))
            && tensor.element().dtype().is_some_and(|t| t.is_int())
        {
            self.metadata.retain(|(port, _)| *port != p);
            self.metadata.push((p, bytes.to_vec()));
        }
        self.ports[p.0] = Bound::Tensor(tensor);
        Ok(())
    }

    fn materialize_views(&mut self) -> Result<(), String> {
        for (index, decl) in self.plan.0.layout.declarations.iter().enumerate() {
            let Decl::View {
                root,
                shape,
                offset,
            } = decl
            else {
                continue;
            };
            if !matches!(self.ports[index], Bound::Empty) {
                continue;
            }
            let tensor = self
                .get(*root)?
                .region(shape.element, &shape.extents, *offset)
                .map_err(|e| format!("external draft view {index}: {e}"))?;
            self.ports[index] = Bound::Tensor(tensor);
        }
        Ok(())
    }

    fn encode<'a>(
        &'a self,
        args: &Arguments,
        leases: &[(Port, &'a LeaseHandle)],
    ) -> Result<DispatchEncoder<'a>, String> {
        let mut enc = DispatchEncoder::with_capacity(args.len(), 0);
        for &(name, ref arg) in args {
            match *arg {
                Arg::Read(port) => enc.push_tensor(name, self.get(port)?, false),
                Arg::Write(port) | Arg::Update(port) => {
                    enc.push_tensor(name, self.get(port)?, true)
                }
                Arg::Planes(ref planes, mutable) => {
                    let tensors = planes
                        .iter()
                        .map(|&p| self.get(p))
                        .collect::<Result<Vec<_>, _>>()?;
                    enc.push_multi_plane_tensor(name, &tensors, mutable);
                }
                Arg::Absent => enc.push_opt_tensor(name, None, false),
                Arg::Dim(value) => enc.push_dim(name, value),
                Arg::DimBinding(p) => {
                    let Bound::U64(v) = self.ports[p.0] else {
                        return Err(format!("missing dimension {name}"));
                    };
                    enc.push_dim(name, v);
                }
                Arg::F32(value) => enc.push_scalar_f32(name, value),
                Arg::I32(value) => enc.push_scalar_i32(name, value),
                Arg::U32(value) => enc.push_scalar_u32(name, value),
                Arg::U64(value) => enc.push_scalar_u64(name, value),
                Arg::Bool(value) => enc.push_scalar_bool(name, value),
                Arg::F32Binding(p) => {
                    let Bound::F32(v) = self.ports[p.0] else {
                        return Err(format!("missing f32 {name}"));
                    };
                    enc.push_scalar_f32(name, v);
                }
                Arg::U32Binding(p) => {
                    let Bound::U32(v) = self.ports[p.0] else {
                        return Err(format!("missing u32 {name}"));
                    };
                    enc.push_scalar_u32(name, v);
                }
                Arg::U64Binding(p) => {
                    let Bound::U64(v) = self.ports[p.0] else {
                        return Err(format!("missing u64 {name}"));
                    };
                    enc.push_scalar_u64(name, v);
                }
                Arg::Ring(p) => {
                    let Bound::Ring(ref v) = self.ports[p.0] else {
                        return Err(format!("missing ring {name}"));
                    };
                    enc.push_ring(name, v);
                }
                Arg::RingLease(p) => {
                    let lease = leases
                        .iter()
                        .find_map(|(slot, lease)| (*slot == p).then_some(*lease))
                        .ok_or_else(|| format!("missing lease {name}"))?;
                    enc.push_lease(name, lease);
                }
            }
        }
        Ok(enc)
    }
}

impl DraftRun {
    pub(crate) fn storage(&self) -> ProgramStorage {
        self.plan.storage()
    }

    pub(crate) fn bind(
        &self,
        workspace: &WorkspaceLease,
        output: &OutputLease,
    ) -> Result<DraftBindings, String> {
        let layout = &self.plan.0.layout;
        let mut ports = Vec::with_capacity(layout.declarations.len());
        for (index, decl) in layout.declarations.iter().enumerate() {
            let offset = layout.offsets[index];
            let tensor = match decl {
                Decl::Local(s) => workspace.region(s.element, &s.extents, offset),
                Decl::Input(s) | Decl::Constant(s, _) => {
                    workspace.upload(s.element, &s.extents, offset)
                }
                Decl::Output(s) => output.region(s.element, &s.extents, offset),
                Decl::View {
                    root,
                    shape,
                    offset,
                } => {
                    let base = layout.offsets[root.0]
                        .checked_add(*offset)
                        .ok_or("draft view offset overflow")?;
                    match layout.declarations[root.0] {
                        Decl::Local(_) => workspace.region(shape.element, &shape.extents, base),
                        Decl::Input(_) | Decl::Constant(..) => {
                            workspace.upload(shape.element, &shape.extents, base)
                        }
                        Decl::Output(_) => output.region(shape.element, &shape.extents, base),
                        Decl::External | Decl::Weight(_) => {
                            ports.push(Bound::Empty);
                            continue;
                        }
                        _ => unreachable!("a view is rooted in a tensor"),
                    }
                }
                Decl::External | Decl::Weight(_) | Decl::Scalar => {
                    ports.push(Bound::Empty);
                    continue;
                }
            };
            let mut tensor = tensor.map_err(|e| format!("draft tensor {index}: {e}"))?;
            if let Decl::Constant(_, data) = decl {
                tensor.write_from_host(data).map_err(|e| e.to_string())?;
            }
            ports.push(if matches!(decl, Decl::Input(_)) {
                Bound::PendingUpload(tensor)
            } else {
                Bound::Tensor(tensor)
            });
        }
        Ok(DraftBindings {
            plan: self.plan.clone(),
            ports,
            tables: HashMap::new(),
            metadata: Vec::new(),
        })
    }

    pub(crate) fn submit(&mut self, bindings: DraftBindings) -> Result<StepCompletion, String> {
        self.submit_with_leases(bindings, &[], || {})
            .map_err(|error| format!("draft submission: {error:?}"))
    }

    pub(super) fn submit_with_leases(
        &mut self,
        mut bindings: DraftBindings,
        leases: &[(Port, &LeaseHandle)],
        begin_submission: impl FnOnce(),
    ) -> Result<StepCompletion, StepGraphError> {
        let mut begin = Some(begin_submission);
        if !Arc::ptr_eq(&self.plan.0, &bindings.plan.0) {
            return Err(StepGraphError::DispatchFailed("draft bindings belong to another class".into()));
        }
        bindings.materialize_views().map_err(StepGraphError::DispatchFailed)?;
        let mut start = 0;
        let landings = &self.plan.0.layout.landings;
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or_else(|| StepGraphError::DispatchFailed("draft generation overflow".into()))?;
        for (index, compiled) in self.compiled.iter_mut().enumerate() {
            let landing = landings.get(index);
            let end = landing.map_or(self.plan.0.calls.len(), |l| l.after);
            for (port, bytes) in &bindings.metadata {
                record_host_tensor_shadow(bindings.tensor(*port), bytes);
            }
            for (i, decl) in self.plan.0.layout.declarations.iter().enumerate() {
                if let Decl::Constant(shape, bytes) = decl {
                    if shape.element.dtype().is_some_and(|t| t.is_int()) {
                        record_host_tensor_shadow(bindings.tensor(Port(i)), bytes);
                    }
                }
            }
            let mut actions = NodeActions::new();
            for call in &self.plan.0.calls[start..end] {
                let encoded = bindings.encode(&call.args, leases).map_err(StepGraphError::DispatchFailed)?;
                call.kernel.bind(call.node, encoded, &mut actions)?;
            }
            let generations = BindingGenerations::from_graph(
                compiled.graph(),
                compiled.index_cache(),
                self.generation,
            );
            let run = compiled
                .rebind_and_revalidate(None, generations, &HashMap::new(), None)?;
            if let Some(start_service) = begin.take() {
                start_service();
            }
            let step = compiled
                .execute_revalidated_async(run, actions.into_inner(), None)?;
            let Some(landing) = landing else {
                return Ok(step);
            };
            step.wait()?;
            bindings.land(landing).map_err(StepGraphError::DispatchFailed)?;
            start = end;
        }
        unreachable!("each draft has a final step")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_kernels::entries::feature_copy;

    fn copy(g: &mut DraftGraph<'_>, src: Port, dst: Port, rows: u64) -> Result<(), String> {
        g.call::<feature_copy::Entry>(
            &feature_copy::Spec {
                a: Element::f32(),
                precision: g.precision(),
            },
            &[
                ("M", Arg::Dim(rows)),
                ("D", Arg::Dim(128)),
                ("input", Arg::Read(src)),
                ("out", Arg::Write(dst)),
            ],
        )
    }

    #[test]
    fn census_preserves_call_order_and_reuses_only_dead_intermediates() {
        let mut census = DraftCensus::new(PrecisionContract::Exact);
        let mut g = DraftGraph::new(&mut census);
        let src = g.input(Element::f32(), &[1, 128]);
        let x = g.local(Element::f32(), &[1, 128]);
        let y = g.local(Element::f32(), &[1, 128]);
        let z = g.local(Element::f32(), &[1, 128]);
        let dst = g.output(Element::f32(), &[1, 128]);
        copy(&mut g, src, x, 1).unwrap();
        copy(&mut g, x, y, 1).unwrap();
        copy(&mut g, y, z, 1).unwrap();
        copy(&mut g, z, dst, 1).unwrap();
        let (layout, _, _) = g.layout().unwrap();
        assert_eq!(layout.offsets[x.0], layout.offsets[z.0]);
        assert_ne!(layout.offsets[x.0], layout.offsets[y.0]);
        assert_eq!(layout.storage.output, 512);
        assert_eq!(layout.storage.upload, 512);
        assert_eq!(census.kernels.len(), 1);
        assert_eq!(census.calls.len(), 4);
        assert_eq!(census.graphs[0].graph.launches, 4);
        assert_eq!(layout.recorded, census.graphs[0].graph);
        assert_eq!(census.boundaries_for(0..4), 0);
    }

    #[test]
    fn reused_entry_is_quoted_for_each_transaction_but_formed_once() {
        let mut census = DraftCensus::new(PrecisionContract::Exact);
        let record = |census: &mut DraftCensus, rows| {
            let mut g = DraftGraph::new(census);
            let src = g.input(Element::f32(), &[rows, 128]);
            let dst = g.output(Element::f32(), &[rows, 128]);
            copy(&mut g, src, dst, rows).unwrap();
            g.storage().unwrap();
        };
        record(&mut census, 1);
        for rows in [2, 4] {
            let start = census.begin_after(0..1);
            record(&mut census, rows);
            let calls = start..census.calls.len();
            assert_eq!(calls.len(), 2);
            assert_eq!(census.calls[start], census.calls[0]);
            assert_ne!(census.calls[start + 1], census.calls[0]);
            assert_eq!(census.boundaries_for(calls), 1);
        }
        assert_eq!(census.calls.len(), census.weights.len());
        assert_eq!(census.graphs.len(), 3);
    }

    #[test]
    fn assembling_adjacent_rows_requires_every_read_byte_to_have_a_producer() {
        for complete in [false, true] {
            let mut census = DraftCensus::new(PrecisionContract::Exact);
            let mut g = DraftGraph::new(&mut census);
            let src = g.input(Element::f32(), &[1, 128]);
            let joined = g.local(Element::f32(), &[2, 128]);
            let first = g.slice_leading(joined, 0, 1);
            let last = g.slice_leading(joined, 1, 2);
            let dst = g.output(Element::f32(), &[2, 128]);
            copy(&mut g, src, first, 1).unwrap();
            if complete {
                copy(&mut g, src, last, 1).unwrap();
            }
            let result = copy(&mut g, joined, dst, 2);
            if complete {
                result.unwrap();
                assert_eq!(g.storage().unwrap().workspace, 1024);
            } else {
                assert!(result.unwrap_err().contains("unwritten"));
            }
        }
    }
}
