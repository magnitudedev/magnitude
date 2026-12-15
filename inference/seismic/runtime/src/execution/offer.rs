//! Logical step composition and lowering of the selected partition to launch
//! and publication nodes. Only the selected exchange may create a collective.

mod decoder;

pub use seismic_schedule::planning::{
    EntryResourceEstimate, OpBarrierFlags, ParallelDomainSummary, PartitionCutReason, RegionValueId,
};

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{DeviceId, MemoryScope};
use seismic_schedule::planning::collective::CollectiveRealization;
use crate::api::device::DeviceInner;
use super::{
    CertInputEdge, ComposedStepGraph, ComposedStepGraphBuilder, DeviceLeaseTransition,
    EventOpKind, FormedRegionCompileCache, FormedRegionStepPlan, IndirectGridSpec,
    NodeWorkloadMetrics, RegionEntrySourceSpec, RowRegime, ScratchEndpoint, ScratchSlotId,
    ScratchSlotSpec, ScratchWriteSpec, SharedPrefixGroup, StepGraphError, StepLaunchNode,
    StepNodeId, StepNodeKind, TransferDirection, ViewGeometryKey,
};
use super::step_graph::builder::{build_formed_regions_for_device_with_context, ComposedSearchContext};

/// Configuration for one compute kernel node added to [`StepGraphComposer`].
#[derive(Clone, Debug)]
pub struct KernelNodeSpec {
    pub name: String,
    pub device: DeviceId,
    pub predecessors: Vec<StepNodeId>,
    pub scratch_reads: Vec<ScratchSlotId>,
    pub scratch_writes: Vec<ScratchWriteSpec>,
    pub external_writes: Vec<ViewGeometryKey>,
    pub cascade_groups: Vec<SharedPrefixGroup>,
    pub cert_inputs: Vec<CertInputEdge>,
    pub lease_transitions: Vec<DeviceLeaseTransition>,
    pub indirect_grid: Option<IndirectGridSpec>,
    pub workload: NodeWorkloadMetrics,
}

impl KernelNodeSpec {
    /// Minimal kernel node specification on `device` with `predecessors`.
    pub fn new(
        name: impl Into<String>,
        device: DeviceId,
        predecessors: Vec<StepNodeId>,
        workload: NodeWorkloadMetrics,
    ) -> Self {
        Self {
            name: name.into(),
            device,
            predecessors,
            scratch_reads: Vec::new(),
            scratch_writes: Vec::new(),
            external_writes: Vec::new(),
            cascade_groups: Vec::new(),
            cert_inputs: Vec::new(),
            lease_transitions: Vec::new(),
            indirect_grid: None,
            workload,
        }
    }
}

/// Fluent single-owner composer over [`ComposedStepGraphBuilder`] that assigns
/// deterministic sequential [`StepNodeId`]s and [`ScratchSlotId`]s and
/// finalizes into a verified [`ComposedStepGraph`].
pub struct StepGraphComposer {
    builder: ComposedStepGraphBuilder,
    scratch_specs: Vec<ScratchSlotSpec>,
    next_node_id: u32,
    next_scratch_slot: u32,
    last_node: Option<StepNodeId>,
    device: DeviceId,
}

impl StepGraphComposer {
    /// Create a new step graph composer for `device`.
    ///
    /// `graph_captured` enables [`super::step_graph::StepExecutionMode::CapturedReplay`]
    /// on subsequent matching-topology runs after the initial capture pass.
    pub fn new(device: DeviceId, graph_captured: bool) -> Self {
        let mut builder = ComposedStepGraphBuilder::new();
        builder.set_graph_captured(graph_captured);
        Self {
            builder,
            scratch_specs: Vec::new(),
            next_node_id: 0,
            next_scratch_slot: 0,
            last_node: None,
            device,
        }
    }

    /// Primary device ID for nodes added to this composer.
    pub fn device_id(&self) -> DeviceId {
        self.device
    }

    /// Most recently added [`StepNodeId`], if any.
    pub fn last_node(&self) -> Option<StepNodeId> {
        self.last_node
    }

    /// Register a logical scratch slot with full geometry and alignment.
    pub fn add_scratch_slot(
        &mut self,
        byte_len: u64,
        align_bytes: u64,
        geometry: ViewGeometryKey,
    ) -> Result<ScratchSlotId, StepGraphError> {
        let id = ScratchSlotId(self.next_scratch_slot);
        self.next_scratch_slot = self.next_scratch_slot.checked_add(1).expect("scratch slot overflow");
        let spec = ScratchSlotSpec {
            id,
            byte_len,
            align_bytes,
            geometry,
        };
        self.scratch_specs.push(spec.clone());
        self.builder.add_scratch_slot(spec)?;
        Ok(id)
    }

    /// Add a compute kernel launch node with explicit dependencies and metadata.
    pub fn add_kernel_node(
        &mut self,
        spec: KernelNodeSpec,
    ) -> Result<StepNodeId, StepGraphError> {
        self.add_kernel(spec, None)
    }

    fn add_kernel(
        &mut self,
        spec: KernelNodeSpec,
        sync: Option<seismic_schedule::KernelSyncProtocol>,
    ) -> Result<StepNodeId, StepGraphError> {
        let id = StepNodeId(self.next_node_id);
        self.next_node_id = self.next_node_id.checked_add(1).expect("step node overflow");
        let node = StepLaunchNode {
            id,
            name: spec.name,
            device: spec.device,
            predecessors: spec.predecessors,
            pdl_eligible: false,
            kind: StepNodeKind::KernelLaunch {
                scratch_reads: spec.scratch_reads,
                scratch_writes: spec.scratch_writes,
                external_writes: spec.external_writes,
                cascade_groups: spec.cascade_groups,
                cert_inputs: spec.cert_inputs,
                lease_transitions: spec.lease_transitions,
                indirect_grid: spec.indirect_grid,
            },
            workload: spec.workload,
        };
        if let Some(sync) = sync {
            self.builder.add_node_with_sync_protocol(node, sync)?;
        } else {
            self.builder.add_node(node)?;
        }
        self.last_node = Some(id);
        Ok(id)
    }

    /// Add a compute kernel launch node chained sequentially after [`Self::last_node`].
    pub fn chain_kernel(
        &mut self,
        name: impl Into<String>,
        workload: NodeWorkloadMetrics,
    ) -> Result<StepNodeId, StepGraphError> {
        let preds = self.last_node.into_iter().collect();
        self.add_kernel_node(KernelNodeSpec::new(name, self.device, preds, workload))
    }

    /// Add a non-kernel data transfer node.
    pub fn add_transfer_node(
        &mut self,
        name: impl Into<String>,
        predecessors: Vec<StepNodeId>,
        direction: TransferDirection,
        byte_len: u64,
        src_scratch: Option<ScratchEndpoint>,
        dst_scratch: Option<ScratchEndpoint>,
    ) -> Result<StepNodeId, StepGraphError> {
        let id = StepNodeId(self.next_node_id);
        self.next_node_id = self.next_node_id.checked_add(1).expect("step node overflow");
        self.builder.add_node(StepLaunchNode {
            id,
            name: name.into(),
            device: self.device,
            predecessors,
            pdl_eligible: false,
            kind: StepNodeKind::Transfer {
                direction,
                byte_len,
                src_scratch,
                dst_scratch,
            },
            workload: NodeWorkloadMetrics {
                dram_bytes: byte_len,
                ..NodeWorkloadMetrics::default()
            },
        })?;
        self.last_node = Some(id);
        Ok(id)
    }

    /// Project the selected exchange. The planner owns its membership,
    /// precision, payload, transport and protocol.
    fn add_collective_node(
        &mut self,
        name: impl Into<String>,
        predecessors: Vec<StepNodeId>,
        route: &CollectiveRealization,
    ) -> Result<StepNodeId, StepGraphError> {
        let id = StepNodeId(self.next_node_id);
        self.next_node_id = self.next_node_id.checked_add(1).expect("step node overflow");
        self.builder.add_node(StepLaunchNode {
            id,
            name: name.into(),
            device: self.device,
            predecessors,
            pdl_eligible: false,
            kind: StepNodeKind::Collective {
                realization: Some(route.clone()),
                op: route.op(),
                memory_scope: MemoryScope::MultiGpu,
                ranks: route.ranks().to_vec(),
                payload_bytes: route.payload_bytes(),
                exact_floor: route.exact(),
                src_scratch: None,
                dst_scratch: None,
            },
            workload: NodeWorkloadMetrics::default(),
        })?;
        self.last_node = Some(id);
        Ok(id)
    }

    /// Add a non-kernel device lease transition node.
    pub fn add_lease_node(
        &mut self,
        name: impl Into<String>,
        predecessors: Vec<StepNodeId>,
        transitions: Vec<DeviceLeaseTransition>,
    ) -> Result<StepNodeId, StepGraphError> {
        let id = StepNodeId(self.next_node_id);
        self.next_node_id = self.next_node_id.checked_add(1).expect("step node overflow");
        self.builder.add_node(StepLaunchNode {
            id,
            name: name.into(),
            device: self.device,
            predecessors,
            pdl_eligible: false,
            kind: StepNodeKind::LeaseOp { transitions },
            workload: NodeWorkloadMetrics::default(),
        })?;
        self.last_node = Some(id);
        Ok(id)
    }

    /// Add a non-kernel event/fence synchronization node.
    pub fn add_event_fence_node(
        &mut self,
        name: impl Into<String>,
        predecessors: Vec<StepNodeId>,
        event_id: u64,
        kind: EventOpKind,
    ) -> Result<StepNodeId, StepGraphError> {
        let id = StepNodeId(self.next_node_id);
        self.next_node_id = self.next_node_id.checked_add(1).expect("step node overflow");
        self.builder.add_node(StepLaunchNode {
            id,
            name: name.into(),
            device: self.device,
            predecessors,
            pdl_eligible: false,
            kind: StepNodeKind::EventFence { event_id, kind },
            workload: NodeWorkloadMetrics::default(),
        })?;
        self.last_node = Some(id);
        Ok(id)
    }

    /// Finalize and verify all DAG, aliasing, write-coverage, `BufferCert`,
    /// device-lease, and `SharedPrefixGroup` invariants into a sealed
    /// [`ComposedStepGraph`].
    pub fn finalize(self) -> Result<ComposedStepGraph, StepGraphError> {
        self.builder.finalize()
    }

    /// Finalize into a sealed [`ComposedStepGraph`] while returning the exact
    /// [`ScratchSlotSpec`]s registered during composition (used by Option C
    /// post-partition region graph lowering).
    pub fn finalize_with_specs(
        self,
    ) -> Result<(ComposedStepGraph, Vec<ScratchSlotSpec>), StepGraphError> {
        let specs = self.scratch_specs;
        let graph = self.builder.finalize()?;
        Ok((graph, specs))
    }
}

/// Result of routing a step graph's operators through Option C
/// (`partition_step_dag` -> `compose_region` -> `form_composed_region_for_device`)
/// and collapsing each partitioned region into one `StepLaunchNode`.
pub struct FusedStepPlan {
    graph: ComposedStepGraph,
    region_plan: FormedRegionStepPlan,
    /// Maps each partitioned `region_idx` -> its `StepNodeId` in `graph`.
    region_step_nodes: Vec<StepNodeId>,
    /// Every inter-rank output is published after its producing kernel.
    reduction_nodes: HashMap<StepNodeId, StepNodeId>,
    /// Number of logical operator nodes before region partitioning.
    unfused_operator_count: usize,
}

impl FusedStepPlan {
    /// Process-unique storage opening that owns this selection.
    pub fn graph(&self) -> &ComposedStepGraph {
        &self.graph
    }

    pub fn region_plan(&self) -> &FormedRegionStepPlan {
        &self.region_plan
    }

    pub fn region_step_nodes(&self) -> &[StepNodeId] {
        &self.region_step_nodes
    }

    pub fn reduction_nodes(&self) -> &HashMap<StepNodeId, StepNodeId> {
        &self.reduction_nodes
    }

    pub fn unfused_operator_count(&self) -> usize {
        self.unfused_operator_count
    }

    /// For each original step-graph node index covered by a winning
    /// `DecodeSplitKv` realization, return its selected `split_count` (`>= 1`).
    pub fn decode_split_counts_by_node(&self) -> std::collections::BTreeMap<usize, u32> {
        use seismic_schedule::planning::providers::{
            ReduceAttentionPayload, TypedOpExecutionPayload,
        };
        let mut out = std::collections::BTreeMap::new();
        for group in &self.region_plan.partition_plan().regions {
            let winner = self
                .region_plan
                .search_result
                .winning_region_alternative(group.region_idx);
            let mut max_split = None::<u32>;
            let record = |payload: &TypedOpExecutionPayload, acc: &mut Option<u32>| {
                if let TypedOpExecutionPayload::ReduceAttention(
                    ReduceAttentionPayload::DecodeSplitKv(cfg),
                ) = payload
                {
                    *acc = Some(acc.map_or(cfg.split_count, |prev| prev.max(cfg.split_count)));
                }
            };
            record(&winner.alternative.payload, &mut max_split);
            for sub in &winner.origin_sub_dags {
                record(&sub.alternative.payload, &mut max_split);
            }
            for unit in &winner.launch_units {
                record(&unit.payload, &mut max_split);
            }
            if let Some(split_count) = max_split {
                for &node_idx in &group.node_indices {
                    out.insert(node_idx, split_count);
                }
            }
        }
        out
    }
}

/// Form one launch node per selected region, omitting elided scratch.
/// Resolve device capabilities from the opened device unless the caller
/// supplies a cold device profile. Collectives require authorized links.
#[allow(clippy::too_many_arguments)]
pub fn fuse_step_graph_with_regions(
    device_inner: &Arc<DeviceInner>,
    unfused_graph: &ComposedStepGraph,
    scratch_specs: &[ScratchSlotSpec],
    entry_specs: &[RegionEntrySourceSpec],
    wire_to_scratch_slot: &HashMap<RegionValueId, ScratchSlotId>,
    regime: RowRegime,
    batch_m: u32,
    precision: &PrecisionContract,
    search_ctx: ComposedSearchContext<'_>,
    cache: &mut FormedRegionCompileCache,
) -> Result<FusedStepPlan, StepGraphError> {
    let unfused_nodes = unfused_graph.nodes();
    if unfused_nodes.len() != entry_specs.len() {
        return Err(StepGraphError::DispatchFailed(format!(
            "fuse_step_graph_with_regions: node count ({}) != entry_specs count ({})",
            unfused_nodes.len(),
            entry_specs.len()
        )));
    }

    let region_plan = build_formed_regions_for_device_with_context(
        device_inner,
        entry_specs,
        regime,
        batch_m,
        precision,
        search_ctx,
        cache,
        Some(unfused_graph),
    )
    .map_err(|e| StepGraphError::DispatchFailed(format!("region fusion build failed: {e}")))?;

    let partition = region_plan.partition_plan();
    let elided_scratch_slots = partition.fully_elided_backings(wire_to_scratch_slot);

    // Map each original `StepNodeId` -> its owning `region_idx`.
    let mut node_to_region: HashMap<StepNodeId, usize> = HashMap::with_capacity(unfused_nodes.len());
    for region in &partition.regions {
        for &orig_idx in &region.node_indices {
            node_to_region.insert(unfused_nodes[orig_idx].id, region.region_idx);
        }
    }

    // Reconstruct the fused `ComposedStepGraph` with 1 `StepLaunchNode` per region,
    // omitting any `ScratchSlotId` that was completely elided inside regions.
    let device = unfused_nodes
        .first()
        .map_or(DeviceId(0), |n| n.device);
    let mut composer = StepGraphComposer::new(device, unfused_graph.is_graph_captured());

    let mut slot_remap: HashMap<ScratchSlotId, ScratchSlotId> = HashMap::new();
    for spec in scratch_specs {
        if elided_scratch_slots.contains(&spec.id) {
            continue;
        }
        let new_id = composer.add_scratch_slot(
            spec.byte_len,
            spec.align_bytes,
            spec.geometry.clone(),
        )?;
        slot_remap.insert(spec.id, new_id);
    }

    let mut region_step_nodes: Vec<StepNodeId> = Vec::with_capacity(region_plan.regions.len());
    let mut published = Vec::with_capacity(region_plan.regions.len());
    let mut reduction_nodes: HashMap<StepNodeId, StepNodeId> = HashMap::with_capacity(region_plan.search_result.winning_dag.exchanges.len());
    let mut last_reduction = None;
    let mut last_producer = None;
    for region in &partition.regions {
        let mut scratch_reads: Vec<ScratchSlotId> = Vec::new();
        let mut scratch_reads_seen: HashSet<ScratchSlotId> = HashSet::new();
        let mut scratch_writes: Vec<ScratchWriteSpec> = Vec::new();
        let mut scratch_writes_seen: HashSet<ScratchSlotId> = HashSet::new();
        let mut external_writes: Vec<ViewGeometryKey> = Vec::new();
        let mut cascade_groups: Vec<SharedPrefixGroup> = Vec::new();
        let mut cert_inputs: Vec<CertInputEdge> = Vec::new();
        let mut lease_transitions: Vec<DeviceLeaseTransition> = Vec::new();
        let mut indirect_grid: Option<IndirectGridSpec> = None;
        let mut workload: Option<NodeWorkloadMetrics> = None;

        for &orig_idx in &region.node_indices {
            let orig = &unfused_nodes[orig_idx];
            workload = Some(match workload {
                None => orig.workload.clone(),
                Some(acc) => acc.fuse(&orig.workload),
            });

            if let StepNodeKind::KernelLaunch {
                scratch_reads: sr,
                scratch_writes: sw,
                external_writes: ew,
                cascade_groups: cg,
                cert_inputs: ci,
                lease_transitions: lt,
                indirect_grid: ig,
            } = &orig.kind
            {
                for &slot in sr {
                    if let Some(&mapped) = slot_remap.get(&slot) {
                        if scratch_reads_seen.insert(mapped) {
                            scratch_reads.push(mapped);
                        }
                    }
                }
                for write in sw {
                    if let Some(&mapped) = slot_remap.get(&write.slot) {
                        if scratch_writes_seen.insert(mapped) {
                            scratch_writes.push(ScratchWriteSpec {
                                slot: mapped,
                                coverage: write.coverage.clone(),
                                publish_obligation: write.publish_obligation.clone(),
                            });
                        }
                    }
                }
                external_writes.extend(ew.iter().cloned());
                cascade_groups.extend(cg.iter().cloned());
                for edge in ci {
                    match edge {
                        CertInputEdge::HostCertified { .. } => {
                            cert_inputs.push(edge.clone());
                        }
                        CertInputEdge::CrossLaunchHandoff {
                            producer,
                            published_slot,
                            required_obligation,
                        } => {
                            let Some(&mapped_slot) = slot_remap.get(published_slot) else {
                                continue;
                            };
                            let Some(&prod_reg) = node_to_region.get(producer) else {
                                continue;
                            };
                            if prod_reg == region.region_idx {
                                continue;
                            }
                            cert_inputs.push(CertInputEdge::CrossLaunchHandoff {
                                producer: region_step_nodes[prod_reg],
                                published_slot: mapped_slot,
                                required_obligation: required_obligation.clone(),
                            });
                        }
                    }
                }
                lease_transitions.extend(lt.iter().cloned());
                if let Some(grid) = ig {
                    assert_eq!(region.node_indices.len(), 1, "indirect dispatch is a singleton");
                    indirect_grid = Some(IndirectGridSpec {
                        command_slot: grid.command_slot.map(|slot| slot_remap[&slot]),
                        command_param: grid.command_param.clone(),
                        max_grid: grid.max_grid,
                        producer: grid.producer.map(|id| region_step_nodes[node_to_region[&id]]),
                    });
                }
            }
        }

        // Each edge was considered in the selected schedule. Consumers
        // depend on publication, including a producer's collective, while
        // explicit certificate ports above still name the producing kernel.
        let predecessors: Vec<StepNodeId> = region.predecessors
            .iter()
            .map(|&pr| published[pr])
            .collect();
        let name = if region.node_indices.len() == 1 {
            unfused_nodes[region.node_indices[0]].name.clone()
        } else {
            format!(
                "region_{}_{}",
                region.region_idx,
                region_plan.regions[region.region_idx].entry_names.join("__")
            )
        };
        // A logical operator cannot promise programmatic overlap. Both
        // endpoints must carry the protocol of the actual emitted launch.
        // A multi-launch body has no single protocol for its entire region.
        let prepared = region_plan.regions[region.region_idx].formed.prepared();
        let sync = match prepared.artifact().step_graph().nodes() {
            [seismic_schedule::StepNode::Kernel(kernel)] => Some(kernel.sync_protocol().clone()),
            _ => None,
        };
        let workload = workload.unwrap_or_default();
        let node_id = composer.add_kernel(KernelNodeSpec {
            name,
            device,
            predecessors,
            scratch_reads,
            scratch_writes,
            external_writes,
            cascade_groups,
            cert_inputs,
            lease_transitions,
            indirect_grid,
            workload,
        }, sync)?;
        region_step_nodes.push(node_id);
        let winner = region_plan.search_result.winning_region_alternative(region.region_idx);
        let terminal = if let Some(route) = &winner.exchange {
            let &[op] = region.node_indices.as_slice() else {
                unreachable!("exchange must terminate a singleton producer region");
            };
            let producer = unfused_nodes[op].id;
            assert!(last_producer.is_none_or(|previous: StepNodeId| previous.0 < producer.0),
                "rank reduction order changed during formation");
            let publication = composer.add_collective_node(
                format!("{}_all_reduce", unfused_nodes[op].name),
                std::iter::once(node_id).chain(last_reduction).collect(),
                route,
            )?;
            last_producer = Some(producer);
            last_reduction = Some(publication);
            reduction_nodes.insert(producer, publication);
            publication
        } else {
            node_id
        };
        published.push(terminal);
    }

    assert_eq!(region_step_nodes.len(), region_plan.regions.len());
    let graph = composer.finalize()?.select(
        device_inner.device_id(),
        region_step_nodes.iter().copied().zip(region_plan.regions.iter().map(|r| &r.formed)),
    );
    Ok(FusedStepPlan {
        graph,
        region_plan,
        region_step_nodes,
        reduction_nodes,
        unfused_operator_count: unfused_nodes.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuse_step_graph_with_regions_wires_collective_links_and_rejects_unauthorized() {
        use seismic_lang::program::types::StagedBindings;
        use seismic_schedule::planning::collective::{
            AuthorizedDirectedPath, CollectiveTransport, EndpointPeerOps, PairwiseLinks,
            TransportCurve,
        };
        use seismic_topology::{
            BackendName as TopoBackendName, ContentionDomainId, HostNode, Identity,
            PhysicalIdentity,
        };

        const COLLECTIVE_SOURCE: &str = r#"
fn tp_allreduce<dim N>(partial: &[N] f32, out: &mut [N] f32) {
    collective all_reduce(sum, partial, out, scope = multi_gpu);
}
"#;

        let device_inner = crate::devices::Devices::discover(&[])
            .expect("discover devices for step collective link test")
            .open_backend(seismic_topology::BackendName::Cpu)
            .expect("open CPU device for step collective link test");

        let mut composer = StepGraphComposer::new(DeviceId(0), false);
        let _node = composer
            .add_kernel_node(KernelNodeSpec::new(
                "tp_allreduce",
                DeviceId(0),
                Vec::new(),
                NodeWorkloadMetrics::default(),
            ))
            .expect("add collective kernel node");
        let (unfused_graph, scratch_specs) = composer
            .finalize_with_specs()
            .expect("finalize unfused step graph");

        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("N".to_owned(), 1024);
        let entry_specs = vec![RegionEntrySourceSpec {
            source: COLLECTIVE_SOURCE,
            entry_name: "tp_allreduce".to_owned(),
            bindings,
            precision: PrecisionContract::default_fidelity_margin(),
            parallel_domain: ParallelDomainSummary::default(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate::default(),
            shared_input_key: None,
            port_wires: Vec::new(),
        }];
        let wire_to_scratch_slot = HashMap::new();

        // A plan without authorized links cannot admit a multi-GPU collective.
        let mut cache_unauth = FormedRegionCompileCache::new();
        let err = fuse_step_graph_with_regions(
            &device_inner,
            &unfused_graph,
            &scratch_specs,
            &entry_specs,
            &wire_to_scratch_slot,
            RowRegime::Decode,
            1,
            &PrecisionContract::default_fidelity_margin(),
            ComposedSearchContext::default(),
            &mut cache_unauth,
        )
        .err()
        .expect("multi-GPU collective without authorized collective_links must fail closed");
        let msg = format!("{err:?}");
        assert!(
            msg.contains("NoAdmissibleTransport") || msg.contains("infeasible") || msg.contains("region fusion build failed"),
            "unexpected error for unauthorized collective: {msg}"
        );

        // 2. Passing explicit authorized `PairwiseLinks` + `ordered_ranks` through
        //    `fuse_step_graph_with_regions` MUST succeed.
        let id0 = Identity {
            physical: PhysicalIdentity::Uuid([0x31; 16]),
            backend: TopoBackendName::Cuda,
            driver: "cuda 12080".into(),
        };
        let id1 = Identity {
            physical: PhysicalIdentity::Uuid([0x32; 16]),
            backend: TopoBackendName::Cuda,
            driver: "cuda 12080".into(),
        };
        let ordered_ranks = vec![id0.clone(), id1.clone()];
        let root0 = ContentionDomainId::PcieRootComplex(HostNode::Node(0));
        let p2p_tc = TransportCurve {
            mechanism: CollectiveTransport::DirectP2p,
            latency_us: 4.0,
            bandwidth_gb_s: 24.0,
            deterministic_order: true,
        };
        let mut links = PairwiseLinks::empty();
        for (src, dst) in [(&id0, &id1), (&id1, &id0)] {
            links.insert_authorized_path(AuthorizedDirectedPath {
                from: src.clone(),
                to: dst.clone(),
                ops: EndpointPeerOps {
                    peer_copy: true,
                    remote_load_store: true,
                    atomics: Vec::new(),
                },
                contention_domains: vec![root0.clone()],
                peer_transports: vec![p2p_tc.into()],
                host_staged: None,
            });
        }

        let mut cache_auth = FormedRegionCompileCache::new();
        let fused = fuse_step_graph_with_regions(
            &device_inner,
            &unfused_graph,
            &scratch_specs,
            &entry_specs,
            &wire_to_scratch_slot,
            RowRegime::Decode,
            1,
            &PrecisionContract::default_fidelity_margin(),
            ComposedSearchContext {
                history_tokens: None,
                scan_visits: None,
                inspection_target: Some(crate::execution::step_graph::builder::InspectionTarget::Optimize(device_inner.device_physics())),
                collective_links: Some(crate::execution::step_graph::builder::CollectivePlacement::Inspection(
                    &links, &ordered_ranks,
                )),
            },
            &mut cache_auth,
        )
        .expect("inspection with explicit directed links must succeed");
        assert_eq!(fused.unfused_operator_count, 1);
        assert_eq!(fused.region_step_nodes.len(), 1);

        // A cloned selection carries its opening and exact handle. Rebuilding
        // the original logical graph cannot admit the selected image.
        let copied = fused.graph().clone();
        let opening = device_inner.device_id();
        assert!(copied.producer_for(opening.wrapping_add(1)).is_err());
        assert_eq!(
            copied.producer_for(opening).unwrap(),
            seismic_lang::ids::StableEntryId::from_step_digest(copied.producer_digest())
        );
        let formed = &fused.region_plan.regions[0].formed;
        let node = fused.region_step_nodes[0];
        assert_eq!(copied.producer_digest(),
            copied.compiled_code_digest([(node, formed.as_ref())], copied.is_graph_captured()));
        assert_ne!(copied.producer_digest(), copied.graph_compat_digest().0);
        assert!(copied.permits_kernel(node, formed));
        assert!(!unfused_graph.permits_kernel(node, formed));
        assert!(copied.into_submissions([1]).is_err());
    }
}
