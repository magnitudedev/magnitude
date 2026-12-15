//! Physical ontology of the machine's data-movement fabric: memory/storage
//! domains, directed links with measured performance curves, shared contention
//! buses, connected-component [`CoupledSetSpec`] partitioning, and multi-hop
//! [`RoutePlan`] construction (including conditional 1-hop UMA collapse).

use std::collections::{HashMap, HashSet};
use std::fmt;

/// Storage volume identifier (maps 1:1 to a physical block volume).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VolumeId(pub u64);

/// Host NUMA node identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NumaNodeId(pub u32);

/// Compute device identifier (GPU, accelerator, or CPU device).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DeviceId(pub u64);

/// PCIe root complex identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RootComplexId(pub u32);

/// Unified-memory SoC fabric identifier (e.g., Apple Silicon, GB10).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SocId(pub u32);

/// Ordered producer queue identifier scoped to one [`DeviceId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ProducerId(pub u64);

/// Unique identifier of a directed physical [`LinkSpec`] within a [`Fabric`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LinkId(pub u32);

/// Unique identifier of a connected component of links sharing at least one
/// [`SharedBusId`]. Each coupled set has one atomic admission owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CoupledSetId(pub u32);

/// Opaque data representation identifier (quantization format / memory layout).
/// `seismic-io` never interprets quantization formats; it compares
/// [`RepresentationId`]s for exact equality (join-in-flight & UMA collapse) and
/// delegates mismatches to executor-supplied [`crate::plane::TransformTask`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RepresentationId(pub u32);

/// A physical memory or storage domain where bytes reside.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DomainId {
    Storage(VolumeId),
    HostRam(NumaNodeId),
    DeviceVram(DeviceId),
    /// Physically unified host+device memory (Apple Silicon, GB10, iGPUs).
    Unified(DeviceId),
}

/// Physical mechanism moving bytes along a directed edge `src -> dst`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LinkKind {
    /// Direct uncached block I/O (`O_DIRECT` / `F_NOCACHE` / `FILE_FLAG_NO_BUFFERING` / `io_uring`).
    NvmeDirect,
    /// 1-hop collapse on UMA where storage DMA lands directly into GPU-visible unified pages.
    UnifiedDirect,
    /// Hardware async DMA copy engine (CUDA async memcpy, Vulkan transfer queue).
    CopyEngineH2D,
    CopyEngineD2H,
    CopyEngineD2D,
    /// GPU SMs reading pinned host RAM directly over PCIe (modeled for quoting & bus debit).
    SmZeroCopy,
    /// Host CPU memory copy (e.g. staging unpack or NUMA migration; debits `HostDdr` 2x).
    HostMemcpy,
    /// Direct storage-to-VRAM DMA (future extension, zero schema change).
    GpuDirectStorage,
    /// Peer RDMA across nodes/devices (future extension, zero schema change).
    PeerRdma,
}

/// Physical contention bottleneck shared across multiple Links and non-IO compute.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SharedBusId {
    HostDdr(NumaNodeId),
    PcieRoot(RootComplexId),
    UnifiedFabric(SocId),
}

/// Direction of traffic placed on a [`SharedBusId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BusDirection {
    Read,
    Write,
    FullDuplexH2D,
    FullDuplexD2H,
    Bidirectional,
}

/// Coupling between a physical Link and one [`SharedBusId`] it loads.
///
/// Example: `HostMemcpy` couples to `HostDdr` with `weight = 2.0` (read + write).
/// Example: `CopyEngineH2D` couples to `HostDdr(Read, 1.0)` + `PcieRoot(FullDuplexH2D, 1.0)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BusCoupling {
    pub bus: SharedBusId,
    pub direction: BusDirection,
    pub weight: f32,
}

/// Measured specification of a [`SharedBusId`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SharedBusSpec {
    pub id: SharedBusId,
    /// Asymptotic aggregate bandwidth of the bus (bytes/sec).
    pub peak_bps: f64,
    /// Relative measurement spread (e.g., 0.05 for 5%).
    pub uncertainty_rel: f64,
}

/// Measured performance curve of a physical Link (pushed by Discovery/Assessment).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkCurve {
    /// Fixed per-submission latency `λ` (seconds).
    pub latency_s: f64,
    /// Asymptotic line rate `P_peak` (bytes/sec).
    pub peak_bps: f64,
    /// Narrowest in-flight window reaching `peak_bps` within noise.
    pub knee_bytes: u64,
    /// Window holding a full `Blocking`/`Streaming` demand burst.
    pub due_depth_bytes: u64,
    /// Hardware queue depth / OS worker ceiling derived from the probed curve.
    pub max_in_flight_ops: u32,
    /// Required offset/buffer alignment (e.g., 4096 for `O_DIRECT`).
    pub alignment_bytes: u64,
    /// Measurement spread / relative uncertainty.
    pub uncertainty_rel: f64,
}

impl LinkCurve {
    /// Residual speculative service-time bound `τ_hol = max(2λ, min_quantum_s)`.
    /// Ensures an arriving `Blocking` miss is never delayed by more than one
    /// bounded speculative quantum regardless of expert size or link speed.
    pub fn tau_hol_s(&self, min_quantum_s: f64) -> f64 {
        (2.0 * self.latency_s).max(min_quantum_s)
    }
}

/// Specification of one directed physical Link in a [`FabricSpec`].
#[derive(Clone, Debug, PartialEq)]
pub struct LinkSpec {
    pub id: LinkId,
    pub kind: LinkKind,
    pub src: DomainId,
    pub dst: DomainId,
    pub curve: LinkCurve,
    pub couplings: Vec<BusCoupling>,
}

/// Immutable topology & curve snapshot pushed by Topology & Discovery.
#[derive(Clone, Debug, PartialEq)]
pub struct FabricSpec {
    pub revision: u64,
    pub buses: Vec<SharedBusSpec>,
    pub links: Vec<LinkSpec>,
}

/// One connected component of links that share at least one [`SharedBusId`],
/// governed by a single atomic admission owner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoupledSetSpec {
    pub id: CoupledSetId,
    pub links: Vec<LinkId>,
    pub buses: Vec<SharedBusId>,
}

/// A single stage of a multi-hop [`RoutePlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteStage {
    /// Physical transfer across `link` (`src -> dst`).
    Transfer {
        link: LinkId,
        kind: LinkKind,
        src: DomainId,
        dst: DomainId,
    },
    /// Opaque CPU transform stage (`src_repr -> dst_repr`) executing in `domain`
    /// and debiting `host_bus` at `weight = 2.0` (read + write).
    Transform {
        domain: DomainId,
        src_repr: RepresentationId,
        dst_repr: RepresentationId,
        host_bus: SharedBusId,
    },
}

/// Physical pipeline plan constructed by [`Fabric::routes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoutePlan {
    pub stages: Vec<RouteStage>,
    /// True iff `Storage -> Unified` collapsed into a single zero-copy `UnifiedDirect` hop.
    pub uma_collapsed: bool,
}

/// Why a [`FabricSpec`] or [`Fabric::routes`] call is invalid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FabricError {
    DuplicateBus(SharedBusId),
    DuplicateLink(LinkId),
    UnknownBus { link: LinkId, bus: SharedBusId },
    InvalidBusSpec { bus: SharedBusId, reason: &'static str },
    InvalidLinkCurve { link: LinkId, reason: &'static str },
    InvalidCouplingWeight { link: LinkId, bus: SharedBusId },
    NoRoute { src: DomainId, dst: DomainId },
}

impl fmt::Display for FabricError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateBus(bus) => write!(f, "duplicate shared bus {bus:?}"),
            Self::DuplicateLink(link) => write!(f, "duplicate link {link:?}"),
            Self::UnknownBus { link, bus } => write!(f, "link {link:?} references unknown bus {bus:?}"),
            Self::InvalidBusSpec { bus, reason } => write!(f, "invalid spec for bus {bus:?}: {reason}"),
            Self::InvalidLinkCurve { link, reason } => write!(f, "invalid curve for link {link:?}: {reason}"),
            Self::InvalidCouplingWeight { link, bus } => {
                write!(f, "link {link:?} coupling to {bus:?} must have finite positive weight")
            }
            Self::NoRoute { src, dst } => write!(f, "no fabric route from {src:?} to {dst:?}"),
        }
    }
}

impl std::error::Error for FabricError {}

/// Immutable, revisioned data-movement fabric graph with pre-computed
/// [`CoupledSetSpec`] connected components.
#[derive(Clone, Debug)]
pub struct Fabric {
    revision: u64,
    buses: Vec<SharedBusSpec>,
    bus_index: HashMap<SharedBusId, usize>,
    links: Vec<LinkSpec>,
    link_index: HashMap<LinkId, usize>,
    coupled_sets: Vec<CoupledSetSpec>,
    link_to_set: HashMap<LinkId, CoupledSetId>,
    bus_to_set: HashMap<SharedBusId, CoupledSetId>,
}

impl Fabric {
    /// Validate `spec` and partition its links into connected [`CoupledSetSpec`]s
    /// by shared [`SharedBusId`]s.
    pub fn build(spec: FabricSpec) -> Result<Self, FabricError> {
        let mut bus_index = HashMap::with_capacity(spec.buses.len());
        for (idx, bus) in spec.buses.iter().enumerate() {
            validate_bus_spec(bus.id, bus.peak_bps, bus.uncertainty_rel)?;
            if bus_index.insert(bus.id, idx).is_some() {
                return Err(FabricError::DuplicateBus(bus.id));
            }
        }

        let mut link_index = HashMap::with_capacity(spec.links.len());
        for (idx, link) in spec.links.iter().enumerate() {
            validate_curve(link.id, &link.curve)?;
            if link_index.insert(link.id, idx).is_some() {
                return Err(FabricError::DuplicateLink(link.id));
            }
            for coupling in &link.couplings {
                if !bus_index.contains_key(&coupling.bus) {
                    return Err(FabricError::UnknownBus {
                        link: link.id,
                        bus: coupling.bus,
                    });
                }
                if !coupling.weight.is_finite() || coupling.weight <= 0.0 {
                    return Err(FabricError::InvalidCouplingWeight {
                        link: link.id,
                        bus: coupling.bus,
                    });
                }
            }
        }

        // Partition links into connected components via union-find over shared buses.
        let n = spec.links.len();
        let mut parent: Vec<usize> = (0..n).collect();
        let mut bus_first_link: HashMap<SharedBusId, usize> = HashMap::new();
        for (idx, link) in spec.links.iter().enumerate() {
            for coupling in &link.couplings {
                if let Some(&first) = bus_first_link.get(&coupling.bus) {
                    uf_union(&mut parent, first, idx);
                } else {
                    bus_first_link.insert(coupling.bus, idx);
                }
            }
        }

        // Group links by root representative in deterministic order.
        let mut root_to_set: HashMap<usize, usize> = HashMap::new();
        let mut coupled_sets: Vec<CoupledSetSpec> = Vec::new();
        let mut set_bus_seen: Vec<HashSet<SharedBusId>> = Vec::new();
        let mut link_to_set = HashMap::with_capacity(n);
        let mut bus_to_set = HashMap::with_capacity(spec.buses.len());

        for (idx, link) in spec.links.iter().enumerate() {
            let root = uf_find(&mut parent, idx);
            let set_idx = match root_to_set.get(&root) {
                Some(&existing) => existing,
                None => {
                    let id = CoupledSetId(coupled_sets.len() as u32);
                    let pos = coupled_sets.len();
                    root_to_set.insert(root, pos);
                    coupled_sets.push(CoupledSetSpec {
                        id,
                        links: Vec::new(),
                        buses: Vec::new(),
                    });
                    set_bus_seen.push(HashSet::new());
                    pos
                }
            };
            let set_id = coupled_sets[set_idx].id;
            coupled_sets[set_idx].links.push(link.id);
            link_to_set.insert(link.id, set_id);
            for coupling in &link.couplings {
                if set_bus_seen[set_idx].insert(coupling.bus) {
                    coupled_sets[set_idx].buses.push(coupling.bus);
                    bus_to_set.insert(coupling.bus, set_id);
                }
            }
        }

        // Any shared bus not yet coupled to any link gets its own bus-only set so
        // non-IO `BusReservation`s on that bus still have a single admission owner.
        for bus in &spec.buses {
            bus_to_set.entry(bus.id).or_insert_with(|| {
                let id = CoupledSetId(coupled_sets.len() as u32);
                coupled_sets.push(CoupledSetSpec {
                    id,
                    links: Vec::new(),
                    buses: vec![bus.id],
                });
                id
            });
        }

        Ok(Self {
            revision: spec.revision,
            buses: spec.buses,
            bus_index,
            links: spec.links,
            link_index,
            coupled_sets,
            link_to_set,
            bus_to_set,
        })
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn buses(&self) -> &[SharedBusSpec] {
        &self.buses
    }

    pub fn bus(&self, id: SharedBusId) -> Option<&SharedBusSpec> {
        self.bus_index.get(&id).map(|&idx| &self.buses[idx])
    }

    pub fn bus_index(&self, id: SharedBusId) -> Option<usize> {
        self.bus_index.get(&id).copied()
    }

    pub fn links(&self) -> &[LinkSpec] {
        &self.links
    }

    pub fn link(&self, id: LinkId) -> Option<&LinkSpec> {
        self.link_index.get(&id).map(|&idx| &self.links[idx])
    }

    pub fn link_index(&self, id: LinkId) -> Option<usize> {
        self.link_index.get(&id).copied()
    }

    pub fn coupled_sets(&self) -> &[CoupledSetSpec] {
        &self.coupled_sets
    }

    pub fn coupled_set_of_link(&self, link: LinkId) -> Option<CoupledSetId> {
        self.link_to_set.get(&link).copied()
    }

    pub fn coupled_set_of_bus(&self, bus: SharedBusId) -> Option<CoupledSetId> {
        self.bus_to_set.get(&bus).copied()
    }

    /// Enumerate simple transfer paths and every host-visible conversion
    /// position. A peak rate cannot order these without byte counts, live
    /// contention, staging capacity and executor-specific conversion costs.
    /// Results are alternatives, with no preference implied by their order.
    pub fn routes(
        &self,
        src: DomainId,
        dst: DomainId,
        src_repr: RepresentationId,
        dst_repr: RepresentationId,
        uma_direct_ok: bool,
    ) -> Result<Vec<RoutePlan>, FabricError> {
        let mut outgoing: HashMap<DomainId, Vec<&LinkSpec>> = HashMap::new();
        for link in &self.links {
            // SM reads do not materialize a copy in the destination domain.
            if link.kind != LinkKind::SmZeroCopy {
                outgoing.entry(link.src).or_default().push(link);
            }
        }
        let mut plans = Vec::new();
        let mut pending = vec![(src, Vec::<&LinkSpec>::new())];
        while let Some((domain, path)) = pending.pop() {
            for &link in outgoing.get(&domain).into_iter().flatten() {
                if link.dst != dst {
                    if link.dst != domain && !path.iter().any(|hop| hop.src == link.dst) {
                        let mut next = path.clone();
                        next.push(link);
                        pending.push((link.dst, next));
                    }
                    continue;
                }
                let stages: Vec<_> = path.iter().copied().chain([link]).map(|hop| {
                    RouteStage::Transfer {
                        link: hop.id,
                        kind: hop.kind,
                        src: hop.src,
                        dst: hop.dst,
                    }
                }).collect();
                if src_repr == dst_repr {
                    let uma_collapsed = uma_direct_ok && path.is_empty()
                        && link.kind == LinkKind::UnifiedDirect
                        && matches!((src, dst), (DomainId::Storage(_), DomainId::Unified(_)));
                    plans.push(RoutePlan { stages, uma_collapsed });
                    continue;
                }
                let domains = path.iter().map(|hop| hop.src).chain([domain, dst]);
                for (index, placement) in domains.enumerate() {
                    let Some(host_bus) = self.transform_bus(placement) else { continue };
                    let mut converted = stages.clone();
                    converted.insert(index, RouteStage::Transform {
                        domain: placement,
                        src_repr,
                        dst_repr,
                        host_bus,
                    });
                    plans.push(RoutePlan { stages: converted, uma_collapsed: false });
                }
            }
        }
        if plans.is_empty() {
            Err(FabricError::NoRoute { src, dst })
        } else {
            Ok(plans)
        }
    }

    fn transform_bus(&self, domain: DomainId) -> Option<SharedBusId> {
        match domain {
            DomainId::HostRam(node) => self.bus(SharedBusId::HostDdr(node)).map(|b| b.id),
            DomainId::Unified(_) => {
                // Device and SoC ids have distinct namespaces. Only a unique
                // observed coupling identifies the unified memory bus.
                let mut buses = self.links.iter()
                    .filter(|link| link.src == domain || link.dst == domain)
                    .flat_map(|link| &link.couplings)
                    .map(|coupling| coupling.bus)
                    .filter(|bus| matches!(bus, SharedBusId::UnifiedFabric(_)));
                let bus = buses.next()?;
                buses.all(|other| other == bus).then_some(bus)
            }
            _ => None,
        }
    }
}

pub(crate) fn validate_bus_spec(
    bus: SharedBusId,
    peak_bps: f64,
    uncertainty_rel: f64,
) -> Result<(), FabricError> {
    if !peak_bps.is_finite() || peak_bps <= 0.0 {
        return Err(FabricError::InvalidBusSpec {
            bus,
            reason: "peak_bps must be finite and > 0",
        });
    }
    if !uncertainty_rel.is_finite() || uncertainty_rel < 0.0 {
        return Err(FabricError::InvalidBusSpec {
            bus,
            reason: "uncertainty_rel must be finite and >= 0",
        });
    }
    Ok(())
}

pub(crate) fn validate_curve(link: LinkId, curve: &LinkCurve) -> Result<(), FabricError> {
    if !curve.latency_s.is_finite() || curve.latency_s < 0.0 {
        return Err(FabricError::InvalidLinkCurve {
            link,
            reason: "latency_s must be finite and >= 0",
        });
    }
    if !curve.peak_bps.is_finite() || curve.peak_bps <= 0.0 {
        return Err(FabricError::InvalidLinkCurve {
            link,
            reason: "peak_bps must be finite and > 0",
        });
    }
    if curve.knee_bytes == 0 {
        return Err(FabricError::InvalidLinkCurve {
            link,
            reason: "knee_bytes must be > 0",
        });
    }
    if curve.due_depth_bytes == 0 {
        return Err(FabricError::InvalidLinkCurve {
            link,
            reason: "due_depth_bytes must be > 0",
        });
    }
    if curve.max_in_flight_ops == 0 {
        return Err(FabricError::InvalidLinkCurve {
            link,
            reason: "max_in_flight_ops must be > 0",
        });
    }
    if !curve.uncertainty_rel.is_finite() || curve.uncertainty_rel < 0.0 {
        return Err(FabricError::InvalidLinkCurve {
            link,
            reason: "uncertainty_rel must be finite and >= 0",
        });
    }
    Ok(())
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        parent[rb] = ra;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(peak_gbps: f64) -> LinkCurve {
        LinkCurve {
            latency_s: 5e-6,
            peak_bps: peak_gbps * 1e9,
            knee_bytes: 4 * 1024 * 1024,
            due_depth_bytes: 16 * 1024 * 1024,
            max_in_flight_ops: 8,
            alignment_bytes: 4096,
            uncertainty_rel: 0.05,
        }
    }

    #[test]
    fn coupled_sets_partition_by_shared_bus_connected_components() {
        let ddr0 = SharedBusId::HostDdr(NumaNodeId(0));
        let pcie0 = SharedBusId::PcieRoot(RootComplexId(0));
        let ddr1 = SharedBusId::HostDdr(NumaNodeId(1));

        let spec = FabricSpec {
            revision: 1,
            buses: vec![
                SharedBusSpec { id: ddr0, peak_bps: 60e9, uncertainty_rel: 0.03 },
                SharedBusSpec { id: pcie0, peak_bps: 32e9, uncertainty_rel: 0.03 },
                SharedBusSpec { id: ddr1, peak_bps: 60e9, uncertainty_rel: 0.03 },
            ],
            links: vec![
                // Link 0: NVMe -> HostRam(0), coupled to ddr0 + pcie0
                LinkSpec {
                    id: LinkId(0),
                    kind: LinkKind::NvmeDirect,
                    src: DomainId::Storage(VolumeId(0)),
                    dst: DomainId::HostRam(NumaNodeId(0)),
                    curve: curve(6.0),
                    couplings: vec![
                        BusCoupling { bus: ddr0, direction: BusDirection::Write, weight: 1.0 },
                        BusCoupling { bus: pcie0, direction: BusDirection::FullDuplexD2H, weight: 1.0 },
                    ],
                },
                // Link 1: HostRam(0) -> GPU(0), coupled to ddr0 + pcie0 (same component as Link 0)
                LinkSpec {
                    id: LinkId(1),
                    kind: LinkKind::CopyEngineH2D,
                    src: DomainId::HostRam(NumaNodeId(0)),
                    dst: DomainId::DeviceVram(DeviceId(0)),
                    curve: curve(26.0),
                    couplings: vec![
                        BusCoupling { bus: ddr0, direction: BusDirection::Read, weight: 1.0 },
                        BusCoupling { bus: pcie0, direction: BusDirection::FullDuplexH2D, weight: 1.0 },
                    ],
                },
                // Link 2: HostMemcpy on NUMA node 1 (independent component)
                LinkSpec {
                    id: LinkId(2),
                    kind: LinkKind::HostMemcpy,
                    src: DomainId::HostRam(NumaNodeId(1)),
                    dst: DomainId::HostRam(NumaNodeId(1)),
                    curve: curve(40.0),
                    couplings: vec![BusCoupling {
                        bus: ddr1,
                        direction: BusDirection::Bidirectional,
                        weight: 2.0,
                    }],
                },
            ],
        };

        let fabric = Fabric::build(spec).expect("valid fabric");
        assert_eq!(fabric.coupled_sets().len(), 2);
        assert_eq!(
            fabric.coupled_set_of_link(LinkId(0)),
            fabric.coupled_set_of_link(LinkId(1)),
            "NVMe and H2D sharing HostDdr(0)/PcieRoot(0) must share one CoupledSet"
        );
        assert_ne!(
            fabric.coupled_set_of_link(LinkId(0)),
            fabric.coupled_set_of_link(LinkId(2)),
            "NUMA node 1 link must live in a disjoint CoupledSet"
        );
    }

    #[test]
    fn routes_keep_competing_paths_and_all_charged_transform_positions() {
        let src = DomainId::Storage(VolumeId(0));
        let dst = DomainId::DeviceVram(DeviceId(0));
        let host = DomainId::HostRam(NumaNodeId(0));
        let uma = DomainId::Unified(DeviceId(1));
        let ddr = SharedBusId::HostDdr(NumaNodeId(0));
        let soc = SharedBusId::UnifiedFabric(SocId(4));
        let unrelated = SharedBusId::UnifiedFabric(SocId(1));
        let link = |id, kind, src, dst, bus, peak| LinkSpec {
            id: LinkId(id), src, dst, kind, curve: curve(peak),
            couplings: vec![BusCoupling { bus, direction: BusDirection::Read, weight: 1.0 }],
        };
        let mut links = vec![
            link(0, LinkKind::GpuDirectStorage, src, dst, ddr, 100.0),
            link(1, LinkKind::GpuDirectStorage, src, dst, ddr, 10.0),
            link(2, LinkKind::NvmeDirect, src, host, ddr, 40.0),
            link(3, LinkKind::CopyEngineH2D, host, dst, ddr, 20.0),
            link(4, LinkKind::HostMemcpy, host, uma, soc, 24.0),
            link(5, LinkKind::CopyEngineH2D, uma, dst, soc, 20.0),
            link(6, LinkKind::HostMemcpy, uma, host, soc, 24.0),
            link(7, LinkKind::SmZeroCopy, host, dst, ddr, 40.0),
        ];
        links[0].curve.latency_s = 20e-6;
        links[1].curve.latency_s = 1e-6;
        for _ in 0..2 {
            let fabric = Fabric::build(FabricSpec {
                revision: 1,
                buses: [unrelated, soc, ddr].map(|id| SharedBusSpec {
                    id, peak_bps: 100e9, uncertainty_rel: 0.01,
                }).to_vec(),
                links: links.clone(),
            }).unwrap();
            let repr = RepresentationId(1);
            let paths = fabric.routes(src, dst, repr, repr, false).unwrap();
            let mut ids: Vec<Vec<_>> = paths.iter().map(|p| p.stages.iter().map(|s| match s {
                RouteStage::Transfer { link, .. } => link.0,
                _ => panic!("unchanged representation"),
            }).collect()).collect();
            ids.sort();
            assert_eq!(ids, [vec![0], vec![1], vec![2, 3], vec![2, 4, 5]]);
            let converted = fabric.routes(src, dst, repr, RepresentationId(2), false).unwrap();
            let mut charges: Vec<_> = converted.iter().flat_map(|p| p.stages.iter())
                .filter_map(|stage| match stage {
                    RouteStage::Transform { host_bus, .. } => Some(*host_bus),
                    _ => None,
                }).collect();
            charges.sort();
            assert_eq!(charges, [ddr, ddr, soc]);
            links.reverse();
        }
    }

    #[test]
    fn route_handles_discrete_multihop_and_conditional_uma_collapse() {
        let soc = SharedBusId::UnifiedFabric(SocId(0));
        let ddr = SharedBusId::HostDdr(NumaNodeId(0));
        let pcie = SharedBusId::PcieRoot(RootComplexId(0));

        // UMA fabric
        let uma = Fabric::build(FabricSpec {
            revision: 1,
            buses: vec![SharedBusSpec { id: soc, peak_bps: 273e9, uncertainty_rel: 0.02 }],
            links: vec![LinkSpec {
                id: LinkId(10),
                kind: LinkKind::UnifiedDirect,
                src: DomainId::Storage(VolumeId(1)),
                dst: DomainId::Unified(DeviceId(1)),
                curve: curve(4.6),
                couplings: vec![BusCoupling { bus: soc, direction: BusDirection::Write, weight: 1.0 }],
            }],
        })
        .unwrap();

        let r0 = RepresentationId(0);
        let r1 = RepresentationId(1);
        let [collapsed]: [RoutePlan; 1] = uma
            .routes(DomainId::Storage(VolumeId(1)), DomainId::Unified(DeviceId(1)), r0, r0, true)
            .unwrap().try_into().unwrap();
        assert!(collapsed.uma_collapsed);
        assert_eq!(collapsed.stages.len(), 1);

        let [not_collapsed]: [RoutePlan; 1] = uma
            .routes(DomainId::Storage(VolumeId(1)), DomainId::Unified(DeviceId(1)), r0, r0, false)
            .unwrap().try_into().unwrap();
        assert!(!not_collapsed.uma_collapsed);

        let [repack_uma]: [RoutePlan; 1] = uma
            .routes(DomainId::Storage(VolumeId(1)), DomainId::Unified(DeviceId(1)), r0, r1, true)
            .unwrap().try_into().unwrap();
        assert!(!repack_uma.uma_collapsed);
        assert_eq!(repack_uma.stages.len(), 2);
        assert!(matches!(repack_uma.stages[1], RouteStage::Transform { .. }));

        // Discrete GPU fabric
        let discrete = Fabric::build(FabricSpec {
            revision: 2,
            buses: vec![
                SharedBusSpec { id: ddr, peak_bps: 60e9, uncertainty_rel: 0.03 },
                SharedBusSpec { id: pcie, peak_bps: 48e9, uncertainty_rel: 0.03 },
            ],
            links: vec![
                LinkSpec {
                    id: LinkId(0),
                    kind: LinkKind::NvmeDirect,
                    src: DomainId::Storage(VolumeId(0)),
                    dst: DomainId::HostRam(NumaNodeId(0)),
                    curve: curve(6.0),
                    couplings: vec![BusCoupling { bus: ddr, direction: BusDirection::Write, weight: 1.0 }],
                },
                LinkSpec {
                    id: LinkId(1),
                    kind: LinkKind::CopyEngineH2D,
                    src: DomainId::HostRam(NumaNodeId(0)),
                    dst: DomainId::DeviceVram(DeviceId(0)),
                    curve: curve(48.0),
                    couplings: vec![
                        BusCoupling { bus: ddr, direction: BusDirection::Read, weight: 1.0 },
                        BusCoupling { bus: pcie, direction: BusDirection::FullDuplexH2D, weight: 1.0 },
                    ],
                },
            ],
        })
        .unwrap();

        let [raw]: [RoutePlan; 1] = discrete
            .routes(DomainId::Storage(VolumeId(0)), DomainId::DeviceVram(DeviceId(0)), r0, r0, false)
            .unwrap().try_into().unwrap();
        assert_eq!(raw.stages.len(), 2);

        let [repacked]: [RoutePlan; 1] = discrete
            .routes(DomainId::Storage(VolumeId(0)), DomainId::DeviceVram(DeviceId(0)), r0, r1, false)
            .unwrap().try_into().unwrap();
        assert_eq!(repacked.stages.len(), 3);
        assert!(matches!(repacked.stages[1], RouteStage::Transform { .. }));
    }
}
