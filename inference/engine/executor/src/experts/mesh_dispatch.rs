//! Deterministic within-step overlap balancer and multi-GPU + CPU miss
//! dispatcher (`ExpertLines::serve` under [`MeshTerms`]).
//!
//! Because every peer GPU rank observes the identical router picks (`M` rows ×
//! `top_k`) and identical residency masks, [`balance_step_picks`] assigns every
//! exclusive expert to its owner rank and every picked **overlap expert**
//! deterministically to the resident rank minimizing projected step load
//! (`(assigned_load[g] + work) / rate[g](M)`), requiring **zero** cross-GPU
//! communication.
//!
//! For experts that miss Tier-0 across all `P` GPUs, [`serve_mesh_misses`]
//! integrates [`ExpertLines::serve`] across `{GPU 0, GPU 1, …, CPU}` under
//! [`MeshTerms`], charging `compute[g]`, `link[g]`, `collective`, `drive`,
//! `cpu`, and shared `host_memory` (including `InterconnectKind::HostStaged`
//! DDR5 contention).

use super::mesh_bank::{LayerResidencyView, MAX_MESH_RANKS};
use magnitude_cost_model::{ExpertLines, Hits, InterconnectKind, MeshTerms, Miss, Pass, Site};

/// One routed expert choice for a single `(row, pick)` slot in a layer's step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RoutedPick {
    pub row: u32,
    pub pick: u32,
    pub expert: u32,
}

impl RoutedPick {
    #[inline]
    pub const fn new(row: u32, expert: u32) -> Self {
        Self { row, pick: 0, expert }
    }

    #[inline]
    pub const fn with_pick(row: u32, pick: u32, expert: u32) -> Self {
        Self { row, pick, expert }
    }
}

/// Assignment of one distinct resident expert in a step to a peer GPU rank.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BalancedExpert {
    pub expert: u32,
    pub row_count: u32,
    pub work: f64,
    pub assigned_rank: u8,
    pub was_overlap: bool,
}

/// Output of deterministic within-step overlap balancing for one MoE layer.
#[derive(Clone, Debug, PartialEq)]
pub struct StepBalance {
    /// Distinct resident experts assigned to peer GPU ranks.
    pub assigned: Vec<BalancedExpert>,
    /// Distinct experts that missed Tier-0 across all `P` GPUs (`(expert, row_count)`).
    pub misses: Vec<(u32, u32)>,
    /// Total assigned work per GPU rank (`len == P`).
    pub assigned_load: Vec<f64>,
    /// Per-rank service time `assigned_load[g] / rate[g](M)` (`len == P`).
    pub rank_times: Vec<f64>,
    /// Actual makespan `max_g rank_times[g]`.
    pub makespan: f64,
    /// Ideal balanced time `(Σ assigned_load) / (Σ rate[g](M))`.
    pub ideal_time: f64,
}

impl StepBalance {
    /// Routing imbalance `(makespan - ideal_time) / ideal_time` (`0.0` when
    /// perfectly balanced or when no resident experts were picked).
    #[inline]
    pub fn imbalance_ratio(&self) -> f64 {
        if self.ideal_time <= 0.0 {
            0.0
        } else {
            ((self.makespan - self.ideal_time) / self.ideal_time).max(0.0)
        }
    }

    /// Look up the assigned rank for `expert` if it was a Tier-0 hit.
    pub fn rank_of(&self, expert: u32) -> Option<u8> {
        self.assigned
            .iter()
            .find(|entry| entry.expert == expert)
            .map(|entry| entry.assigned_rank)
    }
}

/// Deterministically balance one step's routed expert picks (`M` rows × `top_k`)
/// across `P >= 1` peer GPUs with service rates `rates` (`rate[g](M)`).
///
/// - `residency_masks[e]` gives expert `e`'s concrete per-rank residency mask.
/// - `row_cost_ratio` models the marginal per-extra-row cost relative to one
///   expert's weight read (`0.0` for pure bandwidth-bound decode/small-verify,
///   or `PassLine::row / PassLine::weights` when measured).
/// - On `P == 1`, takes a zero-overhead fast path assigning every resident
///   expert directly to rank `0`.
pub fn balance_step_picks(
    picks: &[RoutedPick],
    residency_masks: LayerResidencyView<'_>,
    rates: &[f64],
    row_cost_ratio: f64,
) -> StepBalance {
    let num_ranks = rates.len();
    assert!(
        (1..=MAX_MESH_RANKS).contains(&num_ranks),
        "invariant violated: balance_step_picks requires 1..={MAX_MESH_RANKS} ranks, got {num_ranks}"
    );
    assert!(
        rates.iter().all(|&r| r.is_finite() && r > 0.0),
        "invariant violated: device service rates must be finite and positive: {rates:?}"
    );
    assert!(
        row_cost_ratio.is_finite() && row_cost_ratio >= 0.0,
        "invariant violated: row_cost_ratio must be finite and >= 0: {row_cost_ratio}"
    );

    // Aggregate row counts per distinct picked expert in deterministic ascending
    // expert order so all ranks produce bit-identical schedules regardless of
    // input pick ordering.
    let mut distinct: Vec<(u32, u32)> = Vec::with_capacity(picks.len());
    for &pick in picks {
        assert!(
            (pick.expert as usize) < residency_masks.len(),
            "invariant violated: picked expert {} out of bounds ({})",
            pick.expert,
            residency_masks.len()
        );
        distinct.push((pick.expert, 1));
    }
    distinct.sort_unstable_by_key(|&(expert, _)| expert);
    let mut coalesced: Vec<(u32, u32)> = Vec::with_capacity(distinct.len());
    for (expert, count) in distinct {
        if let Some(last) = coalesced.last_mut().filter(|last| last.0 == expert) {
            last.1 += count;
        } else {
            coalesced.push((expert, count));
        }
    }

    let mut assigned = Vec::with_capacity(coalesced.len());
    let mut misses = Vec::new();
    let mut assigned_load = vec![0.0f64; num_ranks];

    // P == 1 zero-overhead fast path.
    if num_ranks == 1 {
        for (expert, row_count) in coalesced {
            if residency_masks.has_rank(expert as usize, 0) {
                let work = 1.0 + row_cost_ratio * f64::from(row_count.saturating_sub(1));
                assigned_load[0] += work;
                assigned.push(BalancedExpert {
                    expert,
                    row_count,
                    work,
                    assigned_rank: 0,
                    was_overlap: false,
                });
            } else {
                misses.push((expert, row_count));
            }
        }
        let rank_time = assigned_load[0] / rates[0];
        return StepBalance {
            assigned,
            misses,
            assigned_load,
            rank_times: vec![rank_time],
            makespan: rank_time,
            ideal_time: rank_time,
        };
    }

    // Pass 1: assign exclusive experts immediately to their unique owner rank,
    // collect overlap experts for deterministic greedy load balancing, and
    // record Tier-0 misses.
    let mut overlap_queue: Vec<(u32, u32, f64, u64)> = Vec::new();
    for (expert, row_count) in coalesced {
        let mask = residency_masks.resident_mask(expert as usize);
        let work = 1.0 + row_cost_ratio * f64::from(row_count.saturating_sub(1));
        match mask.count_ones() {
            0 => misses.push((expert, row_count)),
            1 => {
                let owner = mask.trailing_zeros() as usize;
                assert!(
                    owner < num_ranks,
                    "invariant violated: resident bit {owner} >= num_ranks ({num_ranks})"
                );
                assigned_load[owner] += work;
                assigned.push(BalancedExpert {
                    expert,
                    row_count,
                    work,
                    assigned_rank: owner as u8,
                    was_overlap: false,
                });
            }
            _ => overlap_queue.push((expert, row_count, work, mask)),
        }
    }

    // Pass 2: assign overlap experts heaviest-work-first (LPT) to the resident
    // rank minimizing projected finish time `(assigned_load[g] + work) / rate[g]`,
    // breaking ties by higher `rate[g]`, then lower rank `g`.
    overlap_queue.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    for (expert, row_count, work, mask) in overlap_queue {
        let mut best_rank = None;
        let mut best_projected = f64::INFINITY;
        let mut bits = mask;
        while bits != 0 {
            let rank = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            assert!(
                rank < num_ranks,
                "invariant violated: overlap bit {rank} >= num_ranks ({num_ranks})"
            );
            let projected = (assigned_load[rank] + work) / rates[rank];
            let better = match best_rank {
                None => true,
                Some(prev_rank) => {
                    projected < best_projected
                        || (projected == best_projected && rates[rank] > rates[prev_rank])
                }
            };
            if better {
                best_rank = Some(rank);
                best_projected = projected;
            }
        }
        let chosen = best_rank.expect("overlap expert has >= 2 resident bits");
        assigned_load[chosen] += work;
        assigned.push(BalancedExpert {
            expert,
            row_count,
            work,
            assigned_rank: chosen as u8,
            was_overlap: true,
        });
    }

    // Canonical order by expert ID for deterministic consumers.
    assigned.sort_unstable_by_key(|entry| entry.expert);

    let rank_times: Vec<f64> = assigned_load
        .iter()
        .zip(rates)
        .map(|(&load, &rate)| load / rate)
        .collect();
    let makespan = rank_times.iter().copied().fold(0.0f64, f64::max);
    let total_work: f64 = assigned_load.iter().sum();
    let total_rate: f64 = rates.iter().sum();
    let ideal_time = total_work / total_rate;

    StepBalance { assigned, misses, assigned_load, rank_times, makespan, ideal_time }
}

/// Execution site chosen for a missed expert across `{GPU 0, …, GPU P-1, CPU}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeshSite {
    /// Miss served over GPU `rank`'s PCIe/host link in place (decode).
    GpuLink { rank: usize },
    /// Miss copied into GPU `rank`'s VRAM scratch and computed there (group/prefill).
    GpuCopy { rank: usize },
    /// Miss computed in place on the shared host CPU.
    Cpu,
}

/// Result of serving Tier-0 misses across `{GPU 0, …, GPU P-1, CPU}` under
/// [`MeshTerms`].
#[derive(Clone, Debug, PartialEq)]
pub struct MeshServedMisses {
    /// Site chosen for each input miss (same order as `misses`).
    pub sites: Vec<MeshSite>,
    /// Final vectorized contention-domain terms across all GPUs, links,
    /// collective fabric, drive, CPU, and shared host memory.
    pub terms: MeshTerms,
    /// Wall-clock step completion time `terms.time()` (seconds).
    pub end_seconds: f64,
}

/// Serve a layer's Tier-0 misses across `{GPU 0, …, GPU P-1, CPU}` priced under
/// [`MeshTerms`].
///
/// - On `P == 1` with `collective_seconds == 0.0`, delegates directly to
///   [`ExpertLines::serve`] so single-GPU behavior is bit-identical.
/// - On `P >= 1`, accounts for per-GPU `compute[g]` and `link[g]`, shared
///   `drive`, shared `cpu` (with handshake), and shared `host_memory` (including
///   `InterconnectKind::HostStaged` DDR5 contention with `collective_seconds`).
pub fn serve_mesh_misses(
    gpu_lines: &[ExpertLines],
    interconnect: InterconnectKind,
    collective_seconds: f64,
    pass: Pass,
    per_gpu_hits: &[Vec<Hits>],
    misses: &[Miss],
) -> MeshServedMisses {
    let num_ranks = gpu_lines.len();
    assert!(
        (1..=MAX_MESH_RANKS).contains(&num_ranks),
        "invariant violated: serve_mesh_misses requires 1..={MAX_MESH_RANKS} GPUs"
    );
    assert_eq!(
        per_gpu_hits.len(),
        num_ranks,
        "invariant violated: per_gpu_hits length ({}) != num_ranks ({num_ranks})",
        per_gpu_hits.len()
    );
    assert!(
        collective_seconds.is_finite() && collective_seconds >= 0.0,
        "invariant violated: collective_seconds must be finite and >= 0: {collective_seconds}"
    );

    // P == 1 exact delegation to single-device ExpertLines::serve when no
    // collective traffic is present.
    if num_ranks == 1 && collective_seconds == 0.0 {
        let served = gpu_lines[0].serve(pass, &per_gpu_hits[0], misses);
        let sites: Vec<MeshSite> = served
            .sites
            .into_iter()
            .map(|site| match site {
                Site::Link => MeshSite::GpuLink { rank: 0 },
                Site::Copy => MeshSite::GpuCopy { rank: 0 },
                Site::Cpu => MeshSite::Cpu,
            })
            .collect();
        let mut terms = MeshTerms::zeros(1, interconnect);
        let hit_sec: f64 = per_gpu_hits[0]
            .iter()
            .map(|h| h.experts * gpu_lines[0].gpu.resident.nanoseconds(h.rows) * 1e-9)
            .sum();
        terms.compute[0] = hit_sec + served.exposed.gpu_seconds;
        terms.cpu = served.exposed.cpu_seconds + served.exposed.handshake_seconds;
        let end_seconds = served.end_seconds;
        return MeshServedMisses { sites, terms, end_seconds };
    }

    // Base per-GPU hit compute time and shared drive ready time.
    let mut base_terms = MeshTerms::zeros(num_ranks, interconnect);
    base_terms.collective = collective_seconds;
    for g in 0..num_ranks {
        let hit_ns: f64 = per_gpu_hits[g]
            .iter()
            .map(|h| h.experts * gpu_lines[g].gpu.resident.nanoseconds(h.rows))
            .sum();
        base_terms.compute[g] = hit_ns * 1e-9;
        base_terms.link[g] = gpu_lines[g].gpu.moves.link.get() * 1e-9;
    }
    base_terms.drive = misses
        .iter()
        .map(|m| m.ready_seconds)
        .fold(0.0f64, f64::max);

    if misses.is_empty() {
        let end_seconds = base_terms.time();
        return MeshServedMisses { sites: Vec::new(), terms: base_terms, end_seconds };
    }

    if pass == Pass::Group {
        /// Apply one `Pass::Group` miss onto rank `g`, carrying the causal
        /// `transfer -> compute` dependency (`compute` cannot start until
        /// `copy_done = link[g].max(ready) + move_sec`).
        fn apply_group_miss(terms: &mut MeshTerms, g: usize, lines: &ExpertLines, miss: Miss) {
            let move_sec = if lines.host.memory.is_some() {
                lines.gpu.link.weights.get() * 1e-9
            } else {
                0.0
            };
            let mem_sec = lines.host.memory.map_or(0.0, |m| m.get() * 1e-9);
            let compute_sec = lines.gpu.resident.nanoseconds(miss.rows) * 1e-9;
            let copy_done = terms.link[g].max(miss.ready_seconds) + move_sec;
            terms.link[g] = copy_done;
            terms.host_memory += mem_sec;
            terms.compute[g] = terms.compute[g].max(copy_done) + compute_sec;
        }

        let mut terms = base_terms;
        let mut sites = vec![MeshSite::GpuCopy { rank: 0 }; misses.len()];
        let mut order: Vec<usize> = (0..misses.len()).collect();
        order.sort_by(|&a, &b| misses[a].ready_seconds.total_cmp(&misses[b].ready_seconds));
        for idx in order {
            let miss = misses[idx];
            let mut best_rank = 0usize;
            let mut best_time = f64::INFINITY;
            for (g, lines) in gpu_lines.iter().enumerate() {
                let prev = (terms.link[g], terms.compute[g], terms.host_memory);
                apply_group_miss(&mut terms, g, lines, miss);
                let t = terms.time();
                (terms.link[g], terms.compute[g], terms.host_memory) = prev;
                if t < best_time {
                    best_time = t;
                    best_rank = g;
                }
            }
            apply_group_miss(&mut terms, best_rank, &gpu_lines[best_rank], miss);
            sites[idx] = MeshSite::GpuCopy { rank: best_rank };
        }
        let end_seconds = terms.time();
        return MeshServedMisses { sites, terms, end_seconds };
    }

    // Pass::Decode: order misses fewest-rows-first (exact same rule as
    // `ExpertLines::serve_decode`), sweep CPU offload count `c in 0..=N`,
    // and greedily place remaining misses on the GPU rank minimizing
    // `MeshTerms::time()` (charging shared DDR5 `host_memory` and `HostStaged`
    // collective contention).
    let mut order: Vec<usize> = (0..misses.len()).collect();
    order.sort_by(|&a, &b| misses[a].rows.total_cmp(&misses[b].rows));

    let cpu_lines = gpu_lines[0].effective_cpu();
    let max_cpu = if cpu_lines.is_some() { misses.len() } else { 0 };

    let mut best_terms = base_terms.clone();
    let mut best_sites = vec![MeshSite::GpuLink { rank: 0 }; misses.len()];
    let mut best_time = f64::INFINITY;

    for c in 0..=max_cpu {
        let mut terms = base_terms.clone();
        let mut sites = vec![MeshSite::GpuLink { rank: 0 }; misses.len()];
        let cpu_active = c > 0;

        // First `c` fewest-row misses go to the shared host CPU.
        if let Some(cpu) = cpu_lines {
            for (pos, &orig_idx) in order[..c].iter().enumerate() {
                let miss = misses[orig_idx];
                let handshake = if pos == 0 { cpu.handshake.get() * 1e-9 } else { 0.0 };
                let expert_sec = cpu.expert.nanoseconds(miss.rows) * 1e-9;
                let mem_sec = gpu_lines[0].host.memory.map_or(0.0, |m| m.get() * 1e-9);
                terms.cpu = terms.cpu.max(miss.ready_seconds) + expert_sec + handshake;
                terms.host_memory += mem_sec;
                sites[orig_idx] = MeshSite::Cpu;
            }
        }

        // Remaining `N - c` misses go to whichever GPU rank minimizes `MeshTerms::time()`.
        for &orig_idx in &order[c..] {
            let miss = misses[orig_idx];
            let mut chosen_rank = 0usize;
            let mut chosen_time = f64::INFINITY;
            for (g, lines) in gpu_lines.iter().enumerate() {
                let link_line = if cpu_active {
                    lines.gpu.contended_link_line()
                } else {
                    lines.gpu.link
                };
                let link_sec = link_line.nanoseconds(miss.rows) * 1e-9;
                let mem_sec = lines.host.memory.map_or(0.0, |m| m.get() * 1e-9);
                let prev = (terms.link[g], terms.compute[g], terms.host_memory);
                terms.link[g] = terms.link[g].max(miss.ready_seconds) + link_sec;
                terms.compute[g] = terms.compute[g].max(miss.ready_seconds) + link_sec;
                terms.host_memory += mem_sec;
                let t = terms.time();
                (terms.link[g], terms.compute[g], terms.host_memory) = prev;
                if t < chosen_time {
                    chosen_time = t;
                    chosen_rank = g;
                }
            }
            let lines = &gpu_lines[chosen_rank];
            let link_line = if cpu_active {
                lines.gpu.contended_link_line()
            } else {
                lines.gpu.link
            };
            let link_sec = link_line.nanoseconds(miss.rows) * 1e-9;
            let mem_sec = lines.host.memory.map_or(0.0, |m| m.get() * 1e-9);
            terms.link[chosen_rank] = terms.link[chosen_rank].max(miss.ready_seconds) + link_sec;
            terms.compute[chosen_rank] =
                terms.compute[chosen_rank].max(miss.ready_seconds) + link_sec;
            terms.host_memory += mem_sec;
            sites[orig_idx] = MeshSite::GpuLink { rank: chosen_rank };
        }

        let total_time = terms.time();
        // Ties break to smaller `c` (matching `ExpertLines::serve_decode`).
        if total_time < best_time {
            best_time = total_time;
            best_terms = terms;
            best_sites = sites;
        }
    }

    MeshServedMisses { sites: best_sites, terms: best_terms, end_seconds: best_time }
}
