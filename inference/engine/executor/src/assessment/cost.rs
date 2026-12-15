//! The executor's side of the cost function of where a missed expert is
//! computed ([`magnitude_cost_model::ExpertLines`]): a bank's lines from its
//! plan ([`BankLines::of_bank`], [`host_lines`]), the lines a load's
//! measured host lines and its kernels' costs price ([`expert_lines`]), the
//! CPU sites a load read from the records ([`StoredCpuSite`]), and what a
//! host tier's copy costs against the reads it saves ([`copy_hits`]).

use super::priced::Priced;
use crate::planning::ExpertBankPlan;
use magnitude_cost_model::{
    CpuLines, CpuOffload, DiscreteHost, ExpertLines, ExpertPass, HostLines, HostStorageAccess,
    LineError, Nanoseconds, PolicyLayout,
};
use magnitude_cost_model::expert_lines::{ZERO_FILE_LINE, ZERO_RECORD_LINE};
use magnitude_kernels::entries::constants;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::num::NonZeroU64;
use std::sync::Arc;

/// Where the route's policy words lie, as the kernels' sources declare them
/// (`routed.seismic`): what the cost function writes the lines at
/// ([`ExpertLines::policy`]).
pub const POLICY_LAYOUT: PolicyLayout = PolicyLayout {
    words: constants::POLICY_WORDS as usize,
    cpu: constants::POLICY_CPU_NS as usize,
    cpu_row: constants::POLICY_CPU_ROW_NS as usize,
    handshake: constants::POLICY_HANDSHAKE_NS as usize,
    link: constants::POLICY_LINK_NS as usize,
    link_contended: constants::POLICY_LINK_CONTENDED_NS as usize,
    link_row: constants::POLICY_LINK_ROW_NS as usize,
    link_busy: constants::POLICY_LINK_BUSY_NS as usize,
    hit: constants::POLICY_HIT_NS as usize,
    hit_row: constants::POLICY_HIT_ROW_NS as usize,
    priced: constants::POLICY_PRICED as usize,
};

/// What a load read of its CPU sites from the records (`CpuCosts`): the
/// workers the job sized its pool to, and the lines of each streamed layer
/// that has them stored.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StoredCpuSite {
    pub costs: std::collections::BTreeMap<usize, super::CpuCosts>,
}

/// What the bank holds of a streamed layer's lines on the host's side: its
/// CPU pool's lines, none without a CPU site (unified memory, where the GPU
/// reads host memory at full speed); and one expert's stored bytes, what a
/// file miss reads.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BankLines {
    pub cpu: Option<CpuLines>,
    /// Worker count fixed at pool opening, even before timing arrives.
    #[serde(default)]
    cpu_workers: Option<usize>,
    pub record_bytes: u64,
}

impl BankLines {
    /// Bind to the pool actually opened. Later measurements can update
    /// the price, never the width already fixed by the readers' budget.
    pub(crate) fn bind_cpu_pool(&mut self, workers: usize, costs: Option<&super::CpuCosts>) {
        self.cpu_workers = Some(workers);
        self.reprice_cpu(costs);
    }

    pub fn reprice_cpu(&mut self, costs: Option<&super::CpuCosts>) {
        self.cpu = self.cpu_workers.and_then(|width| costs?.lines.get(&width).copied());
    }

    /// Each streamed layer's lines as the bank opens, by its group
    /// (`plan`'s): one expert's stored bytes. The CPU's lines are measured
    /// where their pool is built.
    pub fn of_bank(plan: &ExpertBankPlan) -> Result<Arc<[Self]>, HostLinesError> {
        let groups = plan
            .groups()
            .iter()
            .enumerate()
            .map(|(group, members)| {
                let record_bytes = members
                    .record
                    .iter()
                    .map(|(_, tensor)| tensor.stored_bytes())
                    .sum::<Result<u64, _>>()
                    .map_err(|reason| HostLinesError::Record { group, reason })?;
                Ok(Self { cpu: None, cpu_workers: None, record_bytes })
            })
            .collect::<Result<Vec<_>, HostLinesError>>()?;
        Ok(plan.layers().iter().map(|layer| groups[layer.group]).collect())
    }
}

/// Why a bank group's host lines could not be had.
#[derive(Clone, Debug, PartialEq)]
pub enum HostLinesError {
    /// A routed tensor's stored or resident record bytes of group `group`.
    Record { group: usize, reason: String },
    /// Group `group`'s record read from host memory past a policy word.
    Line { group: usize, cause: LineError },
}

impl fmt::Display for HostLinesError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Record { group, reason } => write!(formatter, "bank group {group}'s record: {reason}"),
            Self::Line { group, cause } => write!(formatter, "bank group {group}'s record read from host memory: {cause}"),
        }
    }
}

impl std::error::Error for HostLinesError {}

/// Each streamed layer's host lines: the bank's (`bank`, in decoder order)
/// beside, where `plan`'s bank has a host tier, one tier record's read from
/// host memory at `byte_seconds` (`MemoryCosts`), which only a bank with a
/// tier has.
pub fn host_lines(plan: &ExpertBankPlan, bank: &[BankLines], byte_seconds: Option<f64>) -> Result<Arc<[HostLines]>, HostLinesError> {
    assert_eq!(
        byte_seconds.is_some(),
        plan.tiered(),
        "a host memory line prices exactly a bank with a host tier"
    );
    let memory = plan
        .groups()
        .iter()
        .enumerate()
        .map(|(group, members)| {
            byte_seconds
                .map(|byte_seconds| {
                    let bytes = members
                        .record
                        .iter()
                        .map(|(_, tensor)| tensor.record_bytes())
                        .sum::<Result<u64, _>>()
                        .map_err(|reason| HostLinesError::Record { group, reason })?;
                    Nanoseconds::of(bytes as f64 * byte_seconds).map_err(|cause| HostLinesError::Line { group, cause })
                })
                .transpose()
        })
        .collect::<Result<Vec<_>, HostLinesError>>()?;
    let zero_ns = Nanoseconds::try_from(0).expect("zero nanoseconds fits policy word");
    plan.layers()
        .iter()
        .zip(bank)
        .map(|(layer, bank)| {
            let record_bytes = NonZeroU64::new(bank.record_bytes).ok_or_else(|| HostLinesError::Record {
                group: layer.group,
                reason: "bank group has zero record bytes".into(),
            })?;
            Ok(match memory[layer.group] {
                Some(mem) => {
                    let cpu = match bank.cpu {
                        Some(cpu) => CpuOffload::Enabled(cpu),
                        None => CpuOffload::Disabled,
                    };
                    HostLines::discrete(
                        DiscreteHost::uncontended(cpu, mem, zero_ns, ZERO_FILE_LINE),
                        record_bytes,
                    )
                }
                None => HostLines::unified(ZERO_RECORD_LINE, record_bytes),
            })
        })
        .collect()
}

/// Each streamed layer's lines: the host's the load measured (`host`, in
/// decoder order) and the GPU's its kernels' costs price (`pass`). A host
/// tier's link line is host storage's routes of the costs, which nothing
/// else stands in for: unavailable where host storage is unobtainable or a
/// GPU line is past a policy word.
pub fn expert_lines(host: &[HostLines], pass: &ExpertPass) -> Priced<Arc<[ExpertLines]>> {
    let mut lines = Vec::with_capacity(host.len());
    for (layer, &host) in host.iter().enumerate() {
        match pass.lines(layer) {
            Ok(HostStorageAccess::Unified(gpu) | HostStorageAccess::Discrete(gpu)) => {
                lines.push(ExpertLines { host, gpu });
            }
            Ok(HostStorageAccess::Unobtainable(unread)) => {
                return Priced::Unavailable(format!(
                    "the executor's costs cannot read host storage, the link line's: {unread}"
                ));
            }
            Err(error) => return Priced::Unavailable(format!("a GPU line: {error}")),
        }
    }
    Priced::Measured(lines.into())
}

/// The shares of the decode's time a promotion's copy runs beside, each the
/// busy seconds of a resource the copy shares over the decode passes'
/// seconds (`watcher::passes::Passes::beside`): the CPU site's (`cpu`),
/// which reads host memory as the copy does, and the link's reads in place
/// (`link`), which cross the link as the copy does.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Beside {
    pub cpu: f64,
    pub link: f64,
}

/// The reads a promotion of a layer of `lines` must save to earn its copy:
/// what its copy costs ([`copy_nanoseconds`]) over what a read of it then
/// saves, a miss's one expert at the site it ends soonest on, less a hit.
/// None where a hit saves nothing (the lines the load fits can price a miss
/// at or below a hit): no read earns the copy.
pub fn copy_hits(lines: &ExpertLines, copy: &super::TierCopyCosts, beside: Beside) -> Option<f64> {
    let cpu = lines
        .host
        .as_discrete()
        .and_then(|d| d.cpu.lines())
        .map_or(f64::INFINITY, |cpu| cpu.expert.nanoseconds(1.));
    let saved = cpu.min(lines.gpu.link.nanoseconds(1.)) - lines.gpu.resident.nanoseconds(1.);
    (saved > 0.).then(|| copy_nanoseconds(lines, copy, beside) / saved)
}

/// What one record's copy of a layer of `lines` on the transfer queue costs
/// the steps beside it, on every resource it shares: its bytes at the
/// transfer queue's rate (`copy.transfer`, its latency hidden by the
/// batches kept in flight); the device's time it takes from the work beside
/// it meanwhile (`copy`'s stall share); the link's time it takes from the
/// reads in place, its own transfer for the share of the time they cross
/// the link (`beside.link`), as a read in place runs no faster than the link
/// the copy holds too; and, where a CPU site serves, the host memory's time
/// its read takes from the site (one record's read at the memory's rate,
/// [`HostLines::memory`]) for the share of the time the site reads
/// (`beside.cpu`), as a memory-bound site runs no faster than the memory
/// the copy reads too.
pub fn copy_nanoseconds(lines: &ExpertLines, copy: &super::TierCopyCosts, beside: Beside) -> f64 {
    let link = copy.transfer.transfer_seconds(lines.host.record_bytes() as f64) * 1e9;
    for share in [beside.cpu, beside.link] {
        assert!((0. ..=1.).contains(&share), "a share of the time: {share}");
    }
    let memory = match lines.host.as_discrete() {
        Some(discrete) if matches!(discrete.cpu, CpuOffload::Enabled(_)) => discrete.memory.get() * beside.cpu,
        _ => 0.,
    };
    link + copy.stall(link) + link * beside.link + memory
}

/// Price expert reads in place using the measured route bandwidth and
/// interference from concurrent host transfers. The watcher and the load
/// planner must use the same costs when choosing a CPU site.
pub fn tier_read_lines(mut lines: ExpertLines, copy: Option<&super::TierCopyCosts>) -> ExpertLines {
    let Some(copy) = copy else {
        return lines;
    };
    let record_bytes = lines.host.record_bytes() as f64;
    let seconds = |rate: Option<f64>| {
        rate.map(|per_byte| record_bytes * per_byte)
            .filter(|value| value.is_finite() && *value > 0.0)
    };
    if let Some(zero_copy) = seconds(copy.routed_zerocopy_byte_seconds) {
        lines.gpu.link.weights = lines.gpu.link.weights.max(Nanoseconds::saturating(zero_copy));
    }
    if let Some(discrete) = lines.host.as_discrete_mut() {
        if let Some(joint) = seconds(copy.concurrent_host_byte_seconds) {
            discrete.joint_memory = discrete.memory.max(Nanoseconds::saturating(joint));
        }
        if let Some(contended) = seconds(copy.concurrent_dma_byte_seconds) {
            let transfer = copy.transfer.transfer_seconds(record_bytes);
            let penalty = (contended - transfer).max(0.0);
            discrete.contended_link = Nanoseconds::saturating(lines.gpu.link.weights.get() * 1e-9 + penalty);
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_cost_model::{GpuLines, PassLine, ReadLine};

    fn lines() -> ExpertLines {
        ExpertLines::reference(ExpertLines::REFERENCE_RECORD)
    }

    #[test]
    fn reprice_uses_the_pool_left_by_readers() {
        let topology = seismic::fixtures::recorded::rtx3090();
        let processors = &topology.host().processors;
        let budget = processors.quota().get();
        let pool = crate::experts::Machine::of(processors, budget, budget - 1, seismic::HostNode::Any);
        let worker = lines().host.as_discrete().unwrap().cpu.lines().unwrap();
        let mut wide = worker;
        wide.handshake = Nanoseconds::saturating(worker.handshake.get() + 1.);
        let costs = super::super::CpuCosts {
            workers: 2,
            lines: Arc::new([(1, worker), (2, wide)].into()),
        };
        let threads = pool.site_pool(Some(costs.workers)).unwrap();
        assert_eq!(threads.count(), 1);
        let mut held = BankLines { record_bytes: 64, cpu: None, cpu_workers: None };
        held.bind_cpu_pool(threads.count(), None);
        assert_eq!(held.cpu, None);
        held.reprice_cpu(Some(&costs));
        assert_eq!(held.cpu, Some(worker));
        held.bind_cpu_pool(3, Some(&costs));
        assert_eq!(held.cpu, None);
    }

    /// A copy is priced in the reads it must save: its record over the
    /// link, the device time it stalls beside it, the link's time it takes
    /// from the reads in place for the share of the time they cross it,
    /// and, where a site serves, the host memory's time its read takes for
    /// the share of the time the site reads, over what a read then saves,
    /// the cheaper of the miss's sites less a hit.
    #[test]
    fn a_copy_is_worth_the_hits_its_costs_buy() {
        let lines = lines();
        let (records, bytes) = super::super::streaming_costs::TIER_COPY_PROBE;
        // The link's in-place rate is not what a copy takes: the transfer
        // queue's is.
        let transfer = ReadLine::new(5e-6, 1e-10).unwrap();
        let copy = super::super::TierCopyCosts { blocks: 1, whole_seconds: (records * bytes) as f64 * 3e-10, stall_share: 0.5, transfer, back: transfer, concurrent_host_byte_seconds: None, concurrent_dma_byte_seconds: None, routed_zerocopy_byte_seconds: None };
        let discrete = lines.host.as_discrete().unwrap();
        let saved = discrete.cpu.lines().unwrap().expert.nanoseconds(1.).min(lines.gpu.link.nanoseconds(1.)) - lines.gpu.resident.nanoseconds(1.);
        let link = lines.host.record_bytes() as f64 * 1e-10 * 1e9;
        let memory = discrete.memory.get();
        let close = |got: f64, want: f64| assert!((got - want).abs() <= want * 1e-12, "{got} against {want}");
        let idle = Beside::default();
        close(copy_hits(&lines, &copy, idle).unwrap(), link * 1.5 / saved);
        close(copy_hits(&lines, &copy, Beside { cpu: 0.25, link: 0. }).unwrap(), (link * 1.5 + memory * 0.25) / saved);
        close(copy_hits(&lines, &copy, Beside { cpu: 0.25, link: 0.4 }).unwrap(), (link * 1.9 + memory * 0.25) / saved);
        let unsited_host = HostLines::discrete(
            DiscreteHost { cpu: CpuOffload::Disabled, ..*discrete },
            lines.host.record_bytes,
        );
        let unsited = ExpertLines { host: unsited_host, ..lines };
        close(copy_nanoseconds(&unsited, &copy, Beside { cpu: 1., link: 0. }), link * 1.5);
        // A miss that costs no more than a hit saves nothing: no read
        // earns a copy, at a link at or below the resident line.
        let flat = ExpertLines { host: unsited_host, gpu: GpuLines { link: lines.gpu.resident, ..lines.gpu } };
        assert_eq!(copy_hits(&flat, &copy, idle), None);
        let cheaper = PassLine { weights: Nanoseconds::saturating(lines.gpu.resident.nanoseconds(1.) * 1e-9 / 2.), ..lines.gpu.resident };
        let under = ExpertLines { gpu: GpuLines { link: cheaper, ..flat.gpu }, ..flat };
        assert_eq!(copy_hits(&under, &copy, idle), None);
    }


    mod route {
        //! Compare the actual typed request producer with the cost model.
        //! A rank owns only its local tier misses. An absent expert is not
        //! eligible for a host assignment on this rank.
        use super::super::*;
        use crate::experts::{ExpertTransportRings, RingKind};
        use magnitude_cost_model::{GpuLines, Hits, Miss, Moves, Pass, PassLine, RowCost, RowLine, Site, SiteLines};
        use magnitude_kernels::entries::routed_site_request as request;
        use seismic::kernel::{CertifiedTensor, KernelEntry, ensure_ring_header_buffer};
        use seismic::{Charges, Element, Tensor};

        /// A small deterministic generator (xorshift).
        struct Draw(u64);

        impl Draw {
            fn below(&mut self, bound: u64) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0 % bound
            }
        }

        #[test]
        #[ignore = "requires hardware device discovery"]
        fn the_routes_assignment_is_the_cost_functions() {
            let device = seismic::Devices::discover(&[]).unwrap().open_backend(seismic::BackendName::Cpu).unwrap();
            let charges = Charges::tally(&device);
            let ring = ExpertTransportRings::new(2).ring(RingKind::CpuSite);
            ensure_ring_header_buffer(&ring, &charges).unwrap();
            // The same request spans one-row and multi-row cases.
            let kernel = device.prepare_kernel::<request::Entry>(
                &request::Spec { a: Element::f32(), precision: seismic::PrecisionContract::default() },
            ).unwrap();
            let tensor = |el, shape: &[u64], values: &[i32]| {
                let bytes = values.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>();
                Tensor::from_host(&charges, el, shape, &bytes).unwrap()
            };
            let shared = |el, shape: &[u64]| Tensor::shared(&charges, el, shape).unwrap();
            let read = |t: &Tensor| {
                t.read_to_host().unwrap().chunks_exact(4)
                    .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap())).collect::<Vec<_>>()
            };
            let (k, experts) = (4usize, 12i32);
            let mut draw = Draw(0x9e37_79b9_7f4a_7c15);
            for case in 0..200 {
                let m = 1 + draw.below(4) as usize;
                // Each row's K distinct experts.
                let mut routes = Vec::with_capacity(m * k);
                for _ in 0..m {
                    let mut row = Vec::with_capacity(k);
                    while row.len() < k {
                        let expert = draw.below(experts as u64) as i32;
                        if !row.contains(&expert) {
                            row.push(expert);
                        }
                    }
                    routes.extend(row);
                }
                // Each expert a hit, a tier miss or absent.
                let state = (0..experts).map(|_| draw.below(3)).collect::<Vec<_>>();
                let records = routes
                    .iter()
                    .map(|&expert| match state[expert as usize] {
                        0 => 100 + expert,
                        1 => -2 - (50 + expert),
                        _ => -1,
                    })
                    .collect::<Vec<_>>();
                let ns = |low: u64, high: u64| Nanoseconds::try_from((low + draw.below(high - low)) as u32).unwrap();
                let mut ns = ns;
                let zero_ns = Nanoseconds::try_from(0).unwrap();
                let link = PassLine { weights: ns(20_000, 150_000), row: ns(0, 60_000) };
                let resident = PassLine { weights: ns(1_000, 10_000), row: ns(0, 5_000) };
                let cpu = CpuLines {
                    expert: RowLine { one: ns(20_000, 90_000), row: RowCost::Measured(ns(0, 20_000)) },
                    handshake: ns(0, 10_000),
                };
                let (memory, joint_memory) = match case % 3 {
                    0 => (zero_ns, zero_ns),
                    1 => {
                        let m = ns(10_000, 160_000);
                        (m, m)
                    }
                    _ => {
                        let m = ns(10_000, 120_000);
                        (m, m.max(ns(15_000, 160_000)))
                    }
                };
                let contended_link = match case % 2 {
                    0 => link.weights,
                    _ => ns(20_000, 260_000),
                };
                let lines = ExpertLines {
                    host: HostLines::discrete(
                        DiscreteHost::new(
                            CpuOffload::Enabled(cpu),
                            memory,
                            joint_memory,
                            contended_link,
                            ZERO_FILE_LINE,
                        )
                        .unwrap(),
                        NonZeroU64::new(1).unwrap(),
                    ),
                    gpu: GpuLines {
                        moves: Moves { link: ns(0, 300_000), records: 0. },
                        ..GpuLines::new(link, resident)
                    },
                };
                let mut policy = vec![0; constants::POLICY_WORDS as usize];
                for (word, value) in lines.policy(&POLICY_LAYOUT, SiteLines::Measured(&cpu)) {
                    policy[word] = value;
                }
                let shape = [m as u64, k as u64];
                let input = Tensor::zeros(&charges, Element::f32(), &shape).unwrap();
                let ids = tensor(Element::u32(), &shape, &routes);
                let mut sources = tensor(Element::i32(), &shape, &records);
                let words = tensor(Element::i32(), &[constants::POLICY_WORDS], &policy);
                let mut rows_out = shared(Element::f32(), &shape);
                let mut assignments = shared(Element::i32(), &shape);
                let mut routes_out = shared(Element::i32(), &shape);
                let mut scores_out = shared(Element::f32(), &shape);
                let (lease, _) = ring.instance().reserve_device_signal(Vec::new()).unwrap();
                let key = lease.key();
                let args = request::Args {
                    normalized: &input,
                    routes: CertifiedTensor::host(&ids),
                    scores: &input,
                    sources: &mut sources,
                    policy: &words,
                    site_rows: &mut rows_out,
                    site_assignments: &mut assignments,
                    site_routes: &mut routes_out,
                    site_scores: &mut scores_out,
                    site_ring: &ring,
                    slot: u64::from(key.physical_record),
                    lane: 0,
                    epoch: key.epoch,
                };
                let mut encoded = request::Entry::bind_args(&args, None);
                for (dim, size) in [("E", experts as u64), ("S", 112), ("TR", 62), ("FLIGHT", 2), ("LANES", 1)] {
                    encoded.push_dim(dim, size);
                }
                let mut batch = device.batch();
                let selected = kernel.bind_encoded(&encoded).unwrap();
                batch.enqueue_encoded(&selected, &encoded).unwrap();
                batch.submit().unwrap().wait().unwrap();
                let gpu = read(&sources);
                let cpu = read(&assignments);
                assert_eq!(read(&routes_out), routes);
                ring.instance().publish_prefix(key, 1, false, true).unwrap();
                ring.instance().complete_device_signal(lease);
                // The host function over the same step: each distinct
                // expert in first-choice order, its rows its choices.
                let mut distinct = Vec::<i32>::new();
                for &expert in &routes {
                    if !distinct.contains(&expert) {
                        distinct.push(expert);
                    }
                }
                let rows = |expert: i32| routes.iter().filter(|&&chosen| chosen == expert).count() as f64;
                let hit = distinct.iter().filter(|&&expert| state[expert as usize] == 0).map(|&expert| Hits { experts: 1., rows: rows(expert) }).collect::<Vec<_>>();
                let missed = distinct.iter().copied().filter(|&expert| state[expert as usize] == 1).collect::<Vec<_>>();
                let misses = missed.iter().map(|&expert| Miss { rows: rows(expert), ready_seconds: 0. }).collect::<Vec<_>>();
                let served = lines.serve(Pass::Decode, &hit, &misses);
                for (choice, &expert) in routes.iter().enumerate() {
                    let (record, site) = (gpu[choice], cpu[choice]);
                    let expected = match missed.iter().position(|&miss| miss == expert).map(|at| served.sites[at]) {
                        Some(Site::Cpu) => (-1, 50 + expert),
                        _ => (records[choice], -1),
                    };
                    assert_eq!((record, site), expected, "case {case}: choice {choice} (expert {expert}) of {routes:?}, {served:?}");
                }
            }
        }
    }
}
