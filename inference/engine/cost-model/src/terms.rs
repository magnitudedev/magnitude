//! A token's terms: the one statement of what each resource a streamed
//! decode token uses is busy for, on any memory topology
//! (streamed-moe-decode-dynamics.md §1, §3, §6).
//!
//! At decode's rows every resource is a bandwidth, so a token is the busy
//! seconds of each:
//!
//! - **compute** (`C(1 + k)`): the GPU's pass over the memory it computes
//!   from, its exact and front rows;
//! - **paths**, each the experts that cross it times one's time on it:
//!   **drive** (the reads its misses needed, read ahead or on demand) and,
//!   beside a host tier, the host-to-device **link** (the experts the GPU
//!   read over it in place, and the moves, promotions, that copied experts
//!   into its memory);
//! - **in-place tiers**, each the work a slower tier's own processor does
//!   from its memory: the **cpu** (the experts its site computed from host
//!   memory), and host **memory** itself, which the CPU's reads, the link's
//!   reads and the drive's landings all share. On unified memory the CPU
//!   and the GPU read one memory, whose bandwidth `C` already counts: there
//!   is no link and no second memory, and those terms are none.
//!
//! With every miss named early enough the terms overlap and the slowest
//! sets the pace, `T = max(C(1 + k), every path, every in-place tier)`
//! ([`Terms::time`]); a term the token waited on in series shows in the
//! pass's own time. Every price of a streamed decode reads these terms:
//! the regime's depth weighs the GPU's term against every other one
//! ([`Terms::each_path`], `crate::Regime`).

/// Physical GPU-to-GPU interconnect reported by topology discovery.
pub use seismic_topology::InterconnectKind;

/// Whether collectives on this interconnect share each device's PCIe / host
/// `link[g]` contention domain.
#[inline]
const fn interconnect_shares_device_link(kind: InterconnectKind) -> bool {
    match kind {
        InterconnectKind::NvLink => false,
        InterconnectKind::PcieP2p | InterconnectKind::HostStaged => true,
    }
}

/// Whether collectives on this interconnect share the host RAM (`host_memory`
/// / DDR5) contention domain.
#[inline]
const fn interconnect_shares_host_memory(kind: InterconnectKind) -> bool {
    match kind {
        InterconnectKind::NvLink | InterconnectKind::PcieP2p => false,
        InterconnectKind::HostStaged => true,
    }
}

/// A physical bandwidth or execution contention domain shared across tiers and
/// paths on a machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContentionDomain {
    Compute,
    Drive,
    Link,
    HostMemory,
    Cpu,
}

/// A physical contention domain on a `P >= 1` multi-device mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeshContentionDomain {
    /// Device `g`'s local compute / HBM pass.
    Compute(usize),
    /// Device `g`'s PCIe / host-to-device link (plus `collective` when
    /// `interconnect.shares_device_link()`).
    Link(usize),
    /// The inter-device collective fabric itself (independent on `NvLink`).
    Collective,
    /// Shared storage read path.
    Drive,
    /// Shared host RAM / DDR5 (plus `collective` when
    /// `interconnect.shares_host_memory()`).
    HostMemory,
    /// Shared host CPU execution.
    Cpu,
}

/// Which physical streaming path an admission or scheduling decision governs:
/// - `Drive`: storage -> host RAM (or unified memory bank);
/// - `Link`: host RAM / peer -> device VRAM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PathKind {
    #[default]
    Drive,
    Link,
}

impl PathKind {
    /// The transport contention domain owned by this path.
    pub const fn transport_domain(self) -> ContentionDomain {
        match self {
            Self::Drive => ContentionDomain::Drive,
            Self::Link => ContentionDomain::Link,
        }
    }

    /// Physical contention domains shared with other paths or in-place compute
    /// (e.g. Host DDR5 on discrete hosts, whose term is `0.0` on unified memory).
    pub const fn shared_domains(self) -> &'static [ContentionDomain] {
        match self {
            Self::Drive | Self::Link => &[ContentionDomain::HostMemory],
        }
    }
}

/// One token's terms: each resource's busy seconds a token
/// (module documentation). On unified memory `link`, `cpu` and `memory` are
/// none.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Terms {
    pub compute: f64,
    pub drive: f64,
    pub link: f64,
    pub cpu: f64,
    pub memory: f64,
}

/// Alias naming [`Terms`] as a token's per-domain resource busy seconds.
pub type ResourceTerms = Terms;

impl Terms {
    /// Busy seconds of physical contention domain `domain`.
    pub fn domain(&self, domain: ContentionDomain) -> f64 {
        match domain {
            ContentionDomain::Compute => self.compute,
            ContentionDomain::Drive => self.drive,
            ContentionDomain::Link => self.link,
            ContentionDomain::HostMemory => self.memory,
            ContentionDomain::Cpu => self.cpu,
        }
    }

    /// The slowest term among `path`'s own transport domain and any shared
    /// physical contention domains (e.g. Host DDR5).
    pub fn path_term(&self, path: PathKind) -> f64 {
        let own = self.domain(path.transport_domain());
        path.shared_domains().iter().fold(own, |acc, &d| acc.max(self.domain(d)))
    }

    /// Whether `path` (via its own transport domain or a shared contention
    /// domain such as Host DDR5) is a binding resource:
    /// `path_term > 0 && path_term >= time()`.
    pub fn binds_path(&self, path: PathKind) -> bool {
        let peak = self.time();
        peak > 0.0 && self.path_term(path) >= peak
    }

    /// Every term besides the GPU's pass, each path and in-place tier, the
    /// drive's first: what the GPU's pass overlaps with foresight.
    pub fn each_path(&self) -> [f64; 4] {
        [self.drive, self.link, self.cpu, self.memory]
    }

    /// The busiest term besides the GPU's pass ([`Self::each_path`]).
    pub fn paths(&self) -> f64 {
        self.each_path().into_iter().fold(0., f64::max)
    }

    /// `T`: the token's time with every term overlapped, the slowest.
    pub fn time(&self) -> f64 {
        self.compute.max(self.paths())
    }

    /// Duration of the non-drive portions of the pass (`compute`, `link`,
    /// `cpu`, `memory`) that run concurrently with `PathKind::Drive` I/O.
    /// Equals `self.compute` on unified memory where `link`, `cpu` and
    /// `memory` are zero, and includes RAM -> VRAM DMA on discrete hosts.
    pub fn non_drive_time(&self) -> f64 {
        self.compute.max(self.link).max(self.cpu).max(self.memory)
    }

    /// `self + sign · terms`, term by term.
    pub fn add(&mut self, terms: &Self, sign: f64) {
        self.compute += sign * terms.compute;
        self.drive += sign * terms.drive;
        self.link += sign * terms.link;
        self.cpu += sign * terms.cpu;
        self.memory += sign * terms.memory;
    }

    /// Every term over `count`: a mean of `count` tokens' sums.
    pub fn over(&self, count: f64) -> Self {
        Self { compute: self.compute / count, drive: self.drive / count, link: self.link / count, cpu: self.cpu / count, memory: self.memory / count }
    }
}

/// Multi-device resource contention terms for a `P >= 1` device mesh:
/// per-device `compute[g]` and host↔device `link[g]`, inter-device `collective`
/// governed by `interconnect`, and shared `drive`, `cpu`, and `host_memory`.
///
/// Contention domain charging:
/// - `InterconnectKind::NvLink`: `collective` is isolated on its own fabric;
///   `effective_link(g) = link[g]` and `effective_host_memory() = host_memory`.
/// - `InterconnectKind::PcieP2p`: `collective` shares each device's PCIe link;
///   `effective_link(g) = link[g] + collective` and
///   `effective_host_memory() = host_memory`.
/// - `InterconnectKind::HostStaged`: `collective` traverses both PCIe and host
///   DDR5; `effective_link(g) = link[g] + collective` and
///   `effective_host_memory() = host_memory + collective`.
///
/// On `P = 1` (`collective == 0.0`), [`MeshTerms::from_single`] and
/// [`MeshTerms::to_single_device`] preserve exact parity with [`Terms`].
#[derive(Clone, Debug, PartialEq)]
pub struct MeshTerms {
    /// Per-device local compute / HBM busy seconds (`len == P`).
    pub compute: Vec<f64>,
    /// Per-device host↔device / PCIe link busy seconds (`len == P`).
    pub link: Vec<f64>,
    /// Inter-device collective busy seconds on `interconnect`.
    pub collective: f64,
    /// Physical interconnect governing which domains `collective` contends with.
    pub interconnect: InterconnectKind,
    /// Shared storage read busy seconds.
    pub drive: f64,
    /// Shared host CPU execution busy seconds.
    pub cpu: f64,
    /// Shared host RAM / DDR5 busy seconds (excluding `collective`, which is
    /// added in [`Self::effective_host_memory`] when `interconnect.shares_host_memory()`).
    pub host_memory: f64,
}

impl MeshTerms {
    /// Construct zero-initialized terms for `devices` GPUs (`devices >= 1`)
    /// connected by `interconnect`.
    pub fn zeros(devices: usize, interconnect: InterconnectKind) -> Self {
        assert!(devices >= 1, "invariant violated: MeshTerms requires at least 1 device");
        Self {
            compute: vec![0.0; devices],
            link: vec![0.0; devices],
            collective: 0.0,
            interconnect,
            drive: 0.0,
            cpu: 0.0,
            host_memory: 0.0,
        }
    }

    /// Lift single-device [`Terms`] into a `P = 1` [`MeshTerms`] with zero
    /// collective traffic.
    pub fn from_single(terms: Terms) -> Self {
        Self {
            compute: vec![terms.compute],
            link: vec![terms.link],
            collective: 0.0,
            interconnect: InterconnectKind::NvLink,
            drive: terms.drive,
            cpu: terms.cpu,
            host_memory: terms.memory,
        }
    }

    /// Collapse into a single-device summary [`Terms`] using peak compute, peak
    /// effective link (including `collective`), and effective host memory.
    /// Exact identity for `P = 1` with `collective == 0.0`.
    pub fn to_single_device(&self) -> Terms {
        Terms {
            compute: self.max_compute(),
            drive: self.drive,
            link: self.max_effective_link().max(self.collective),
            cpu: self.cpu,
            memory: self.effective_host_memory(),
        }
    }

    /// Number of devices in this mesh.
    pub fn devices(&self) -> usize {
        assert_eq!(
            self.compute.len(),
            self.link.len(),
            "invariant violated: MeshTerms compute and link device counts must match"
        );
        self.compute.len()
    }

    /// Effective PCIe / host-link busy seconds on device `device`, charging
    /// `collective` when `interconnect_shares_device_link(self.interconnect)`.
    pub fn effective_link(&self, device: usize) -> f64 {
        let base = self.link[device];
        if interconnect_shares_device_link(self.interconnect) {
            base + self.collective
        } else {
            base
        }
    }

    /// Effective shared host memory (DDR5) busy seconds, charging `collective`
    /// when `interconnect_shares_host_memory(self.interconnect)` (`HostStaged`).
    pub fn effective_host_memory(&self) -> f64 {
        if interconnect_shares_host_memory(self.interconnect) {
            self.host_memory + self.collective
        } else {
            self.host_memory
        }
    }

    /// Busy seconds of physical contention domain `domain`.
    pub fn domain(&self, domain: MeshContentionDomain) -> f64 {
        match domain {
            MeshContentionDomain::Compute(g) => self.compute[g],
            MeshContentionDomain::Link(g) => self.effective_link(g),
            MeshContentionDomain::Collective => self.collective,
            MeshContentionDomain::Drive => self.drive,
            MeshContentionDomain::HostMemory => self.effective_host_memory(),
            MeshContentionDomain::Cpu => self.cpu,
        }
    }

    /// Slowest device compute term across the mesh.
    pub fn max_compute(&self) -> f64 {
        self.compute.iter().copied().fold(0.0, f64::max)
    }

    /// Slowest effective device link term across the mesh.
    pub fn max_effective_link(&self) -> f64 {
        (0..self.devices())
            .map(|g| self.effective_link(g))
            .fold(0.0, f64::max)
    }

    /// Busiest non-compute term across drive, per-device effective links,
    /// collective fabric, CPU, and effective host memory.
    pub fn paths(&self) -> f64 {
        self.drive
            .max(self.max_effective_link())
            .max(self.collective)
            .max(self.cpu)
            .max(self.effective_host_memory())
    }

    /// `T`: the token's wall-clock time with all independent domains overlapped.
    pub fn time(&self) -> f64 {
        self.max_compute().max(self.paths())
    }

    /// Duration of the non-drive portions of the pass that overlap with
    /// `PathKind::Drive` storage I/O.
    pub fn non_drive_time(&self) -> f64 {
        self.max_compute()
            .max(self.max_effective_link())
            .max(self.collective)
            .max(self.cpu)
            .max(self.effective_host_memory())
    }

    /// `self + sign · other`, term by term across matching device meshes.
    pub fn add(&mut self, other: &Self, sign: f64) {
        let n = self.devices();
        assert_eq!(n, other.devices(), "invariant violated: MeshTerms::add device count mismatch");
        assert_eq!(
            self.interconnect, other.interconnect,
            "invariant violated: MeshTerms::add interconnect mismatch"
        );
        for g in 0..n {
            self.compute[g] += sign * other.compute[g];
            self.link[g] += sign * other.link[g];
        }
        self.collective += sign * other.collective;
        self.drive += sign * other.drive;
        self.cpu += sign * other.cpu;
        self.host_memory += sign * other.host_memory;
    }

    /// Every term divided by `count`.
    pub fn over(&self, count: f64) -> Self {
        Self {
            compute: self.compute.iter().map(|&v| v / count).collect(),
            link: self.link.iter().map(|&v| v / count).collect(),
            collective: self.collective / count,
            interconnect: self.interconnect,
            drive: self.drive / count,
            cpu: self.cpu / count,
            host_memory: self.host_memory / count,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The three regimes a topology can be in, each its binding term. On
    /// unified memory the drive or the GPU binds; on a discrete host whose
    /// RAM holds the model the drive is idle and the link, the CPU or the
    /// GPU binds; with RAM short of the model the drive binds again. The
    /// GPU's pass is overlapped by the rest exactly where it is the
    /// slowest.
    #[test]
    fn the_slowest_term_sets_the_pace_on_every_topology() {
        let unified = Terms { compute: 0.033, drive: 0.150, ..Terms::default() };
        assert_eq!((unified.paths(), unified.time()), (0.150, 0.150));
        let resident = Terms { drive: 0.0015, ..unified };
        assert_eq!(resident.time(), 0.033, "a drive under the pass is hidden");
        let fits = Terms { compute: 0.020, drive: 0., link: 0.045, cpu: 0.030, memory: 0.012 };
        assert_eq!(fits.time(), 0.045, "RAM holds the model: the link binds");
        let short = Terms { drive: 0.090, ..fits };
        assert_eq!(short.time(), 0.090, "RAM short of the model: the drive binds");
        // The regime's depth follows the binding term: every term a miss's
        // share of it (one miss a step), the misses falling a 40th each
        // depth foreseen, against code's pass (C(1..8)): the most front rows
        // whose pass the busiest other term outweighs.
        const CODE: [f64; 8] = [0.0334, 0.0356, 0.0375, 0.0396, 0.0419, 0.0445, 0.0475, 0.0508];
        let depth = |terms: Terms| {
            let paths = terms
                .each_path()
                .map(|seconds| crate::PathTerm {
                    seconds,
                    wasted: crate::Waste {
                        front: vec![crate::LiveObservation::unobserved(crate::NonNegativeF64::ZERO); 8],
                        verify: vec![crate::LiveObservation::unobserved(crate::NonNegativeF64::ZERO); 8],
                    },
                })
                .to_vec();
            crate::Regime {
                resident: CODE.to_vec(),
                verify_resident: CODE.to_vec(),
                needed: crate::NeededByForm::both((0..8).map(|k| crate::Needed::Executed(1. - k as f64 / 40.)).collect()),
                stand: crate::LiveObservation::unobserved(crate::UnitRate::ONE),
                accepts: vec![crate::StandObservation::UnobservedCarryPrior; 7],
                stall: crate::StallObservation::Unobserved,
                front_stall: Vec::new(),
                verify_stall: Vec::new(),
                overhead: crate::LiveObservation::unobserved(crate::VerifyOverhead::ZERO),
                paths,
                routes: crate::VerifyRoutes::default(),
            }
            .depth()
        };
        assert_eq!((depth(unified), depth(resident)), (7, 0), "unified: the drive, else the GPU");
        assert_eq!((depth(fits), depth(short)), (3, 7), "discrete: the link, else the drive");
        let mut sum = Terms::default();
        sum.add(&fits, 1.);
        sum.add(&short, 1.);
        sum.add(&fits, -1.);
        assert_eq!(sum.over(1.), short);
    }

    /// `MeshTerms` preserves exact `P = 1` parity with `Terms` and accurately
    /// models interconnect contention: `NvLink` isolated from `link[g]` and
    /// `host_memory`, `PcieP2p` sharing `link[g]`, and `HostStaged` sharing
    /// both `link[g]` and `host_memory` (DDR5).
    #[test]
    fn mesh_terms_interconnect_contention_and_single_device_parity() {
        let single = Terms {
            compute: 0.020,
            drive: 0.015,
            link: 0.012,
            cpu: 0.010,
            memory: 0.014,
        };
        let lifted = MeshTerms::from_single(single);
        assert_eq!(lifted.devices(), 1);
        assert_eq!(lifted.time(), single.time());
        assert_eq!(lifted.paths(), single.paths());
        assert_eq!(lifted.non_drive_time(), single.non_drive_time());
        assert_eq!(lifted.to_single_device(), single);

        let base = |interconnect| MeshTerms {
            compute: vec![0.012, 0.011],
            link: vec![0.010, 0.008],
            collective: 0.007,
            interconnect,
            drive: 0.005,
            cpu: 0.006,
            host_memory: 0.014,
        };

        // NvLink: collective runs on isolated fabric -> link[0]=0.010, host_memory=0.014, collective=0.007.
        let nvlink = base(InterconnectKind::NvLink);
        assert!((nvlink.effective_link(0) - 0.010).abs() < 1e-12);
        assert!((nvlink.effective_host_memory() - 0.014).abs() < 1e-12);
        assert!((nvlink.time() - 0.014).abs() < 1e-12);

        // PcieP2p: collective contends on link[g] (0.010 + 0.007 = 0.017) but NOT host_memory (0.014).
        let p2p = base(InterconnectKind::PcieP2p);
        assert!((p2p.effective_link(0) - 0.017).abs() < 1e-12);
        assert!((p2p.effective_link(1) - 0.015).abs() < 1e-12);
        assert!((p2p.effective_host_memory() - 0.014).abs() < 1e-12);
        assert!((p2p.time() - 0.017).abs() < 1e-12);

        // HostStaged: collective contends on BOTH link[g] (0.017) AND host_memory DDR5 (0.014 + 0.007 = 0.021).
        let staged = base(InterconnectKind::HostStaged);
        assert!((staged.effective_link(0) - 0.017).abs() < 1e-12);
        assert!((staged.effective_host_memory() - 0.021).abs() < 1e-12);
        assert!((staged.domain(MeshContentionDomain::HostMemory) - 0.021).abs() < 1e-12);
        assert!((staged.time() - 0.021).abs() < 1e-12);

        // Arithmetic round-trip on MeshTerms.
        let mut acc = MeshTerms::zeros(2, InterconnectKind::HostStaged);
        acc.add(&staged, 2.0);
        assert_eq!(acc.over(2.0), staged);
    }
}
