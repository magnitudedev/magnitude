//! Unit and simulation tests for multi-GPU peer Tier-0 `MeshExpertBank`,
//! deterministic within-step overlap balancing, multi-GPU + CPU
//! `ExpertLines::serve` under `MeshTerms`, single-publisher `MeshWatcher`, and
//! rank-0 draft-window prefetch scheduling.

use super::directory::RoutedRead;
use super::horizon::Tokens;
use super::mesh_bank::{AdmitOutcome, ExpertKey, MeshExpertBank};
use super::mesh_dispatch::{balance_step_picks, serve_mesh_misses, MeshSite, RoutedPick};
use super::mesh_watcher::{
    schedule_draft_window_prefetch, DraftPrefetchWindow, MeshRouteRequest, MeshWatcher,
    PrefetchCandidate, PrefetchSource, ReadError, ResolvedLocation, PUBLISHER_RANK,
};
use super::reuse::{Evidence, Rows, ShadowFeed, Shadows};
use magnitude_cost_model::{
    CpuLines, ExpertLines, GpuLines, Hits, HostLines, InterconnectKind, Miss, Moves, Nanoseconds,
    Pass, PassLine, RowCost, RowLine, Site,
};
use std::sync::Arc;

/// Deterministic xorshift64* PRNG for reproducible Zipf routing simulations.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

/// Precomputed Zipf(`s`) CDF over `0..n` (expert 0 hottest, `n - 1` coldest).
struct Zipf {
    cdf: Vec<f64>,
    probs: Vec<f64>,
}

impl Zipf {
    fn new(n: usize, s: f64) -> Self {
        let weights: Vec<f64> = (1..=n).map(|k| (k as f64).powf(-s)).collect();
        let sum: f64 = weights.iter().sum();
        let probs: Vec<f64> = weights.iter().map(|&w| w / sum).collect();
        let mut cdf = Vec::with_capacity(n);
        let mut acc = 0.0;
        for &p in &probs {
            acc += p;
            cdf.push(acc);
        }
        *cdf.last_mut().expect("non-empty Zipf") = 1.0;
        Self { cdf, probs }
    }

    /// Sample `top_k` distinct experts without replacement for one row.
    fn sample_row(&self, rng: &mut Rng, top_k: usize) -> Vec<u32> {
        let mut picked = Vec::with_capacity(top_k);
        while picked.len() < top_k {
            let u = rng.next_f64();
            let idx = self.cdf.partition_point(|&c| c < u).min(self.cdf.len() - 1) as u32;
            if !picked.contains(&idx) {
                picked.push(idx);
            }
        }
        picked
    }
}

fn make_expert_lines(
    resident_ns: f64,
    link_ns: f64,
    host_mem_ns: Option<f64>,
    cpu_ns: Option<(f64, f64)>,
) -> ExpertLines {
    let ns = |v: f64| Nanoseconds::of(v * 1e-9).unwrap();
    ExpertLines {
        gpu: GpuLines {
            resident: PassLine { weights: ns(resident_ns), row: ns(resident_ns * 0.05) },
            link: PassLine { weights: ns(link_ns), row: ns(link_ns * 0.05) },
            moves: Moves::NONE,
            baseline_dma: None,
            contended_link: None,
        },
        host: HostLines {
            memory: host_mem_ns.map(ns),
            joint_memory: None,
            landing: None,
            record_bytes: 3 * 1024 * 1024,
            cpu: cpu_ns.map(|(expert_ns, handshake_ns)| CpuLines {
                expert: RowLine {
                    one: ns(expert_ns),
                    row: RowCost::Measured(ns(expert_ns * 0.25)),
                },
                handshake: ns(handshake_ns),
            }),
        },
    }
}

/// 1. `P = 1` exact parity with single-GPU `ExpertBank` and `ExpertLines::serve`.
#[test]
fn single_gpu_p1_zero_overhead_and_exact_parity() {
    let slot_bytes = 3 * 1024 * 1024;
    let mut bank = MeshExpertBank::single_device(2, 16, slot_bytes, 8);
    assert_eq!(bank.num_ranks(), 1);
    assert!(bank.is_single_device());
    assert_eq!(bank.total_unique_capacity(), 8);
    assert_eq!(bank.total_overlap_slots(), 0);
    assert_eq!(bank.overlap_vram_fraction(), 0.0);

    for e in 0..8u32 {
        let key = ExpertKey::new(0, e);
        let outcome = bank.admit_unique_pooled(key, |k| -(k.expert as f64));
        assert!(matches!(outcome, AdmitOutcome::MissPlaced { location, evicted: None } if location.rank == 0));
        assert_eq!(bank.resident_mask(key), 1);
    }

    // Even when GPU-bound with plenty of spare VRAM, P = 1 funds zero overlap.
    let mut spare = [1024 * 1024 * 1024u64];
    let hot = vec![(ExpertKey::new(0, 0), 0.005), (ExpertKey::new(0, 1), 0.004)];
    assert_eq!(bank.fund_hot_overlap(true, &mut spare, &hot), 0);
    assert_eq!(bank.total_overlap_slots(), 0);
    assert_eq!(spare[0], 1024 * 1024 * 1024);

    // Deterministic balancer fast path on P = 1: zero imbalance, all hits on rank 0.
    let picks = vec![
        RoutedPick::new(0, 0),
        RoutedPick::new(0, 3),
        RoutedPick::new(0, 12), // miss
    ];
    let bal = balance_step_picks(&picks, bank.layer_residency(0), &[1.0], 0.0);
    assert_eq!(bal.imbalance_ratio(), 0.0);
    assert_eq!(bal.assigned.len(), 2);
    assert!(bal.assigned.iter().all(|a| a.assigned_rank == 0 && !a.was_overlap));
    assert_eq!(bal.misses, vec![(12, 1)]);

    // `serve_mesh_misses` on P = 1 delegates identically to `ExpertLines::serve`.
    let lines = make_expert_lines(20_000.0, 120_000.0, Some(60_000.0), Some((80_000.0, 10_000.0)));
    let hits = vec![Hits { experts: 6.0, rows: 1.0 }];
    let misses = vec![
        Miss { rows: 1.0, ready_seconds: 0.0 },
        Miss { rows: 1.0, ready_seconds: 0.0 },
        Miss { rows: 2.0, ready_seconds: 0.0 },
    ];
    for pass in [Pass::Decode, Pass::Group] {
        let single = lines.serve(pass, &hits, &misses);
        let mesh = serve_mesh_misses(
            std::slice::from_ref(&lines),
            InterconnectKind::NvLink,
            0.0,
            pass,
            std::slice::from_ref(&hits),
            &misses,
        );
        assert_eq!(mesh.end_seconds, single.end_seconds, "exact end_seconds parity for {pass:?}");
        let mapped: Vec<MeshSite> = single
            .sites
            .into_iter()
            .map(|s| match s {
                Site::Link => MeshSite::GpuLink { rank: 0 },
                Site::Copy => MeshSite::GpuCopy { rank: 0 },
                Site::Cpu => MeshSite::Cpu,
            })
            .collect();
        assert_eq!(mesh.sites, mapped, "exact site assignment parity for {pass:?}");
    }
}

/// 2. Combined Tier-0 VRAM pools across `P` GPUs slash misses `U_i` matching
///    `Reuse::shadows` at combined capacity `Σ K_{0,g}`.
#[test]
fn combined_tier0_vram_matches_reuse_shadows_miss_reduction() {
    let experts = 32usize;
    let k0_per_gpu = 8usize;
    let slot_bytes = 3 * 1024 * 1024;
    let zipf = Zipf::new(experts, 0.8);
    let mut rng = Rng::new(42);

    // Generate a 400-step decode trace (1 expert per step for clean 1:1 shadow comparison).
    let steps: Vec<usize> = (0..400)
        .map(|_| zipf.sample_row(&mut rng, 1)[0] as usize)
        .collect();

    // Feed the exact same trace into `Reuse::shadows` at capacity K_0 (single GPU)
    // and 2 * K_0 (pooled 2-GPU Tier-0).
    let mut shadows_1gpu = Shadows::new(&[experts], &[0], &[k0_per_gpu]);
    let mut shadows_2gpu = Shadows::new(&[experts], &[0], &[2 * k0_per_gpu]);

    let make_feed = |trace: &[usize]| -> Vec<ShadowFeed> {
        trace
            .iter()
            .enumerate()
            .map(|(i, &e)| {
                let mut scores = vec![0.0f32; experts];
                scores[e] = 1.0;
                ShadowFeed::Read {
                    read: RoutedRead {
                        sequence: (i + 1) as u64,
                        layer: 0,
                        experts: vec![e],
                        choices: 1,
                    },
                    rows: Some(Arc::new(Rows::of(1, &[0], &scores))),
                    evidence: Evidence::Decode,
                    clock: Tokens::new(i as f64),
                }
            })
            .collect()
    };
    shadows_1gpu.read_log(make_feed(&steps));
    shadows_2gpu.read_log(make_feed(&steps));

    let u_shadow_1 = shadows_1gpu.misses()[0].expect("1-GPU shadow measured");
    let u_shadow_2 = shadows_2gpu.misses()[0].expect("2-GPU shadow measured");
    assert!(
        u_shadow_2 < u_shadow_1 * 0.85,
        "doubling Tier-0 VRAM must materially cut Reuse::shadows misses: 1-GPU={u_shadow_1:.3}, 2-GPU={u_shadow_2:.3}"
    );

    // Run `MeshExpertBank` on the same trace with 1 GPU (K_0) vs 2 GPUs ([K_0, K_0])
    // using live frequency-based expected-use ranking.
    let mut bank_1 = MeshExpertBank::single_device(1, experts, slot_bytes, k0_per_gpu);
    let mut bank_2 = MeshExpertBank::new(
        1,
        experts,
        slot_bytes,
        &[k0_per_gpu, k0_per_gpu],
        &[0.5, 0.5],
    );
    let mut counts = vec![0u64; experts];
    for (idx, &e) in steps.iter().enumerate() {
        counts[e] += 1;
        let key = ExpertKey::new(0, e as u32);
        // Warmup first 80 steps, then measure steady-state misses.
        if idx == 80 {
            bank_1.reset_stats();
            bank_2.reset_stats();
        }
        let _ = bank_1.admit_unique_pooled(key, |k| counts[k.expert as usize] as f64);
        let _ = bank_2.admit_unique_pooled(key, |k| counts[k.expert as usize] as f64);
    }

    let u_bank_1 = bank_1.miss_rate();
    let u_bank_2 = bank_2.miss_rate();
    assert!(
        u_bank_2 < u_bank_1 * 0.85,
        "2-GPU pooled MeshExpertBank must slash misses vs 1-GPU: 1-GPU={u_bank_1:.3}, 2-GPU={u_bank_2:.3}"
    );
    // Pooled 2-GPU MeshExpertBank matches Reuse::shadows at combined capacity 2*K_0 within 10% absolute.
    assert!(
        (u_bank_2 - u_shadow_2).abs() < 0.10,
        "2-GPU pooled MeshExpertBank ({u_bank_2:.3}) should track Reuse::shadows at 2*K_0 ({u_shadow_2:.3})"
    );
    assert_eq!(bank_2.total_unique_used(), 2 * k0_per_gpu);
}

/// Helper to run the Zipf(`s = 0.8`, `E = 128`, `top_k = 8`) imbalance
/// simulation on a 2-GPU setup with service-rate weights `rates` (e.g.
/// `[0.34, 0.66]` for 3090 + 5090, or `[0.50, 0.50]` for 2x 5090).
fn run_zipf_overlap_simulation(label: &str, rates: [f64; 2]) {
    let experts = 128usize;
    let top_k = 8usize;
    let slot_bytes = 3 * 1024 * 1024;
    let zipf = Zipf::new(experts, 0.8);

    // Split unique capacity across the 2 GPUs in proportion to bandwidth share.
    let cap0 = (experts as f64 * rates[0]).round() as usize;
    let cap1 = experts - cap0;
    let mut bank = MeshExpertBank::new(1, experts, slot_bytes, &[cap0, cap1], &rates);

    // Place all 128 unique experts disjointly across ranks 0 and 1 using
    // proportional interleaved placement (the natural result of `admit_unique_pooled`).
    for e in 0..experts as u32 {
        let outcome = bank.admit_unique_pooled(ExpertKey::new(0, e), |_| 0.0);
        assert!(matches!(outcome, AdmitOutcome::MissPlaced { evicted: None, .. }));
    }
    assert_eq!(bank.total_unique_used(), experts);
    assert_eq!(bank.total_overlap_slots(), 0);

    let measure_imbalance = |bank: &MeshExpertBank, m_rows: usize, seed: u64| -> f64 {
        let mut rng = Rng::new(seed);
        let steps = 2000usize;
        let mut sum_imb = 0.0;
        let masks = bank.layer_residency(0);
        for _ in 0..steps {
            let mut picks = Vec::with_capacity(m_rows * top_k);
            for row in 0..m_rows as u32 {
                for expert in zipf.sample_row(&mut rng, top_k) {
                    picks.push(RoutedPick::new(row, expert));
                }
            }
            let bal = balance_step_picks(&picks, masks, &rates, 0.0);
            assert!(bal.misses.is_empty(), "all 128 experts are resident in Tier-0");
            sum_imb += bal.imbalance_ratio();
        }
        sum_imb / steps as f64
    };

    // Baseline: 0% overlap (disjoint unique residency only).
    let m1_no_overlap = measure_imbalance(&bank, 1, 1001);
    let m4_no_overlap = measure_imbalance(&bank, 4, 2002);

    // Path-bound check: must NOT fund overlap when path-bound.
    let overlap_budget_slots = 13usize; // ~10.15% of 128 unique slots
    let mut spare = [
        (overlap_budget_slots as u64) * slot_bytes,
        (overlap_budget_slots as u64) * slot_bytes,
    ];
    let hot_candidates: Vec<(ExpertKey, f64)> = (0..overlap_budget_slots as u32)
        .map(|e| (ExpertKey::new(0, e), zipf.probs[e as usize] * 0.01))
        .collect();
    assert_eq!(
        bank.fund_hot_overlap(false, &mut spare, &hot_candidates),
        0,
        "{label}: path-bound workload must fund zero overlap"
    );

    // GPU-bound: fund ~10% hot-expert shadow overlap via SpareVramOrder.
    let installed = bank.fund_hot_overlap(true, &mut spare, &hot_candidates);
    assert_eq!(installed, overlap_budget_slots);
    let overlap_frac = bank.overlap_vram_fraction();
    assert!(
        (0.08..=0.12).contains(&overlap_frac),
        "{label}: expected ~10% overlap, got {:.2}%",
        overlap_frac * 100.0
    );

    let m1_with_overlap = measure_imbalance(&bank, 1, 1001);
    let m4_with_overlap = measure_imbalance(&bank, 4, 2002);

    assert!(
        m1_with_overlap <= m1_no_overlap * 0.5,
        "{label}: ~10% overlap must cut M=1 imbalance in half (no_overlap={:.3}, with_overlap={:.3})",
        m1_no_overlap,
        m1_with_overlap
    );
    assert!(
        m4_with_overlap <= 0.05,
        "{label}: ~10% overlap must keep M=4 verify routing imbalance <= 5% (got {:.3}, baseline {:.3})",
        m4_with_overlap,
        m4_no_overlap
    );

    // Partial KV pressure on rank 0 evicts lowest-value overlap first, never touching unique experts.
    let initial_spare_total = 2 * (overlap_budget_slots as u64) * slot_bytes;
    let reclaimed_r0 = bank.evict_overlap_on_rank(0, 2 * slot_bytes, &mut spare);
    assert!(reclaimed_r0 <= 2 * slot_bytes || reclaimed_r0 == 0);
    assert_eq!(bank.total_unique_used(), experts, "{label}: unique experts untouched by overlap eviction");

    // Full KV / unique-expert pressure evicts overlap cleanly down to 0%.
    let _ = bank.evict_all_overlap(&mut spare);
    assert_eq!(bank.total_overlap_slots(), 0, "{label}: overlap must evict cleanly to 0 slots");
    assert_eq!(bank.overlap_vram_fraction(), 0.0, "{label}: overlap fraction must reach 0%");
    assert_eq!(bank.spare_order().funded_bytes(), 0);
    assert_eq!(spare[0] + spare[1], initial_spare_total, "{label}: all spare VRAM restored");
    assert_eq!(bank.total_unique_used(), experts, "{label}: all 128 unique experts remain intact");
}

/// 3a. Zipf (`s = 0.8`, `E = 128`, `top_k = 8`) on asymmetric RTX 3090 + RTX 5090 (`34/66`).
#[test]
fn zipf_overlap_asymmetric_3090_5090() {
    run_zipf_overlap_simulation("3090+5090 (34/66)", [0.34, 0.66]);
}

/// 3b. Zipf (`s = 0.8`, `E = 128`, `top_k = 8`) on symmetric 2x RTX 5090 (`50/50`).
#[test]
fn zipf_overlap_symmetric_2x5090() {
    run_zipf_overlap_simulation("2x 5090 (50/50)", [0.50, 0.50]);
}

/// 4. Single-publisher `MeshWatcher` round-trip and draft-window prefetch `D(g)`.
#[test]
fn single_publisher_watcher_round_trip_and_draft_prefetch() {
    let slot_bytes = 3 * 1024 * 1024;
    let mut bank = MeshExpertBank::new(2, 16, slot_bytes, &[4, 6], &[0.34, 0.66]);
    // Place experts 0..10 in Tier-0 across ranks 0 and 1; leave 10..16 out of Tier-0.
    for e in 0..10u32 {
        let _ = bank.admit_unique_pooled(ExpertKey::new(0, e), |_| 0.0);
    }
    let mut spare = [2 * slot_bytes, 2 * slot_bytes];
    let _ = bank.fund_hot_overlap(true, &mut spare, &[(ExpertKey::new(0, 0), 0.01)]);

    let watcher = MeshWatcher::new(2, 4, 64);
    // Only rank 0 can claim the exclusive publisher; rank 1 cannot, and a
    // second rank-0 claim is rejected until the active publisher is dropped.
    assert!(watcher.publisher(1).is_none());
    let publisher = watcher.publisher(PUBLISHER_RANK).expect("rank 0 is exclusive publisher");
    assert!(
        watcher.publisher(PUBLISHER_RANK).is_none(),
        "second concurrent rank-0 publisher must be rejected"
    );
    let req = MeshRouteRequest {
        step: 1,
        layer: 0,
        rows: 2,
        picks: vec![
            RoutedPick::new(0, 0),  // overlap Tier-0 hit
            RoutedPick::new(0, 1),  // exclusive Tier-0 hit
            RoutedPick::new(0, 11), // host-tier CPU-sited
            RoutedPick::new(1, 12), // host-tier GPU-link
            RoutedPick::new(1, 15), // file miss (absent)
        ],
    };

    let summary = publisher.resolve_and_publish(
        &req,
        &bank,
        &[0.34, 0.66],
        0.0,
        |key| match key.expert {
            11 => Some(7),
            12 => Some(8),
            _ => None,
        },
        |key| key.expert == 11,
    );

    assert_eq!(watcher.requests_published(), 1, "host work happens once, not P times");
    assert_eq!(watcher.requests_resolved(), 1);
    assert_eq!(summary.tier0_hits, 2);
    assert_eq!(summary.cpu_sited, 1);
    assert_eq!(summary.host_tier_hits, 1);
    assert_eq!(summary.file_misses, 1);

    // Both ranks read the exact same shared resolved table.
    let r0 = watcher.reader(0);
    let r1 = watcher.reader(1);
    let (l0, entries0) = r0.read_step(1).expect("step 1 published");
    let (l1, entries1) = r1.read_step(1).expect("step 1 published");
    assert_eq!(l0, 0);
    assert_eq!(l1, 0);
    assert_eq!(entries0, entries1);
    assert_eq!(entries0[2], ResolvedLocation::CpuSite { tier_slot: 7 });
    assert_eq!(entries0[3], ResolvedLocation::HostTier { tier_slot: 8 });
    assert_eq!(entries0[4], ResolvedLocation::FileTier);

    // Local Tier-0 picks partition the 2 Tier-0 hits cleanly with zero duplication.
    let local0 = r0.read_local_tier0_picks(1).unwrap();
    let local1 = r1.read_local_tier0_picks(1).unwrap();
    assert_eq!(local0.len() + local1.len(), 2);

    // Rank-0 draft window D(g) prefetch scheduling into idle peer GPU links + SSD.
    let window = DraftPrefetchWindow {
        window_seconds: 0.0020, // 2.0 ms drafting window on rank 0
        min_admission_prob: 0.25,
        drive_expert_seconds: 0.0007,      // 0.7 ms per SSD read (fits 2 SSD reads)
        host_memory_expert_seconds: 0.0002, // 0.2 ms DDR5 per expert
        link_expert_seconds: vec![0.00025, 0.00015], // PCIe4 (rank 0) vs PCIe5 (rank 1)
        rank0_link_busy_seconds: 0.0018,   // rank 0 link mostly busy; rank 1 idle!
    };
    let candidates = vec![
        PrefetchCandidate {
            key: ExpertKey::new(0, 0), // already resident -> skipped
            probability: 0.99,
            source: PrefetchSource::HostTier,
            preferred_rank: None,
        },
        PrefetchCandidate {
            key: ExpertKey::new(0, 11),
            probability: 0.85,
            source: PrefetchSource::HostTier,
            preferred_rank: None,
        },
        PrefetchCandidate {
            key: ExpertKey::new(0, 12),
            probability: 0.75,
            source: PrefetchSource::Drive,
            preferred_rank: None,
        },
        PrefetchCandidate {
            key: ExpertKey::new(0, 13),
            probability: 0.60,
            source: PrefetchSource::Drive,
            preferred_rank: None,
        },
        PrefetchCandidate {
            key: ExpertKey::new(0, 14),
            probability: 0.50,
            source: PrefetchSource::Drive, // 3rd SSD read exceeds 2.0 ms drive budget (2.1 ms)
            preferred_rank: None,
        },
        PrefetchCandidate {
            key: ExpertKey::new(0, 15),
            probability: 0.10, // below min_admission_prob -> rejected
            source: PrefetchSource::HostTier,
            preferred_rank: None,
        },
    ];
    let sched = schedule_draft_window_prefetch(&window, &bank, &candidates);
    assert_eq!(sched.items.len(), 3, "should stage 1 host-tier + 2 drive experts within 2.0 ms");
    assert!(sched.items.iter().all(|item| item.target_rank == 1), "idle peer rank 1 absorbs staging");
    assert!(sched.drive_used_seconds <= window.window_seconds + 1e-12);
    assert!(sched.host_memory_used_seconds <= window.window_seconds + 1e-12);
    assert!(sched.per_rank_link_used_seconds[1] <= window.window_seconds + 1e-12);
    assert!((sched.expected_misses_saved - (0.85 + 0.75 + 0.60)).abs() < 1e-9);
}

/// 5. Multi-GPU + CPU `ExpertLines::serve` load balancing under `HostStaged`
///    DDR5 contention vs `NvLink`.
#[test]
fn multi_gpu_cpu_serve_under_host_staged_ddr5_contention() {
    // RTX 3090 (rank 0: slower HBM & PCIe4) + RTX 5090 (rank 1: faster HBM & PCIe5),
    // sharing host DDR5 and CPU site.
    let gpu0 = make_expert_lines(25_000.0, 140_000.0, Some(60_000.0), Some((90_000.0, 12_000.0)));
    let gpu1 = make_expert_lines(15_000.0, 75_000.0, Some(60_000.0), Some((90_000.0, 12_000.0)));
    let lines = [gpu0, gpu1];
    let per_gpu_hits = vec![
        vec![Hits { experts: 3.0, rows: 1.0 }],
        vec![Hits { experts: 5.0, rows: 1.0 }],
    ];
    let misses = vec![
        Miss { rows: 1.0, ready_seconds: 0.0 },
        Miss { rows: 1.0, ready_seconds: 0.0 },
        Miss { rows: 1.0, ready_seconds: 0.0 },
        Miss { rows: 1.0, ready_seconds: 0.0 },
        Miss { rows: 2.0, ready_seconds: 0.0 },
        Miss { rows: 2.0, ready_seconds: 0.0 },
    ];

    let collective = 0.000_180; // 180 µs collective traffic
    let nvlink = serve_mesh_misses(
        &lines,
        InterconnectKind::NvLink,
        collective,
        Pass::Decode,
        &per_gpu_hits,
        &misses,
    );
    let host_staged = serve_mesh_misses(
        &lines,
        InterconnectKind::HostStaged,
        collective,
        Pass::Decode,
        &per_gpu_hits,
        &misses,
    );

    // Under NvLink, collective does not contend with DDR5 or PCIe; under
    // HostStaged, collective contends with both PCIe links and DDR5.
    assert_eq!(nvlink.terms.effective_host_memory(), nvlink.terms.host_memory);
    assert!(
        (host_staged.terms.effective_host_memory() - (host_staged.terms.host_memory + collective))
            .abs()
            < 1e-12
    );
    assert!(
        host_staged.end_seconds > nvlink.end_seconds,
        "HostStaged DDR5/link contention must raise step time: nvlink={:.6}s, host_staged={:.6}s",
        nvlink.end_seconds,
        host_staged.end_seconds
    );

    // Verify work is genuinely balanced across GPUs and CPU (not dumped on rank 0).
    let cpu_count = nvlink.sites.iter().filter(|&&s| s == MeshSite::Cpu).count();
    let gpu1_count = nvlink
        .sites
        .iter()
        .filter(|&&s| s == MeshSite::GpuLink { rank: 1 })
        .count();
    assert!(cpu_count >= 1, "shared host CPU should absorb fewest-row misses: {:?}", nvlink.sites);
    assert!(gpu1_count >= 1, "faster rank 1 GPU should absorb misses: {:?}", nvlink.sites);

    // Group (prefill) pass balances copy misses across both GPUs.
    let group = serve_mesh_misses(
        &lines,
        InterconnectKind::HostStaged,
        collective,
        Pass::Group,
        &per_gpu_hits,
        &misses,
    );
    assert!(group.sites.iter().all(|s| matches!(s, MeshSite::GpuCopy { .. })));
    assert!(group.sites.contains(&MeshSite::GpuCopy { rank: 0 }));
    assert!(group.sites.contains(&MeshSite::GpuCopy { rank: 1 }));
}

/// 6. Astra blocker #1 witness: exclusive rank-0 publisher + coherent seqlock
///    snapshot on modulo-slot wraparound (never returns step-2 entries under
///    step 1).
#[test]
fn watcher_exclusive_publisher_and_coherent_snapshot_on_slot_wrap() {
    let slot_bytes = 3 * 1024 * 1024;
    let mut bank = MeshExpertBank::new(1, 8, slot_bytes, &[4, 4], &[0.5, 0.5]);
    for e in 0..8u32 {
        let _ = bank.admit_unique_pooled(ExpertKey::new(0, e), |_| 0.0);
    }

    // Flight = 1 so step 1 and step 2 map to the exact same modulo slot (0).
    let watcher = MeshWatcher::new(2, 1, 16);
    assert!(watcher.publisher(1).is_none(), "non-rank-0 publisher rejected");
    let pub0 = watcher.publisher(PUBLISHER_RANK).expect("first rank-0 publisher succeeds");
    assert!(
        watcher.publisher(PUBLISHER_RANK).is_none(),
        "second concurrent rank-0 publisher rejected while first is live"
    );

    // Step 1: picks expert 0.
    let req1 = MeshRouteRequest {
        step: 1,
        layer: 0,
        rows: 1,
        picks: vec![RoutedPick::new(0, 0)],
    };
    let _ = pub0.resolve_and_publish(&req1, &bank, &[0.5, 0.5], 0.0, |_| None, |_| false);

    // Step 2: wraps the same modulo slot (flight == 1) with different expert 5.
    let req2 = MeshRouteRequest {
        step: 2,
        layer: 0,
        rows: 1,
        picks: vec![RoutedPick::new(0, 5)],
    };

    // Pause reader right after tag acquisition for step 1, overwrite the slot
    // with step 2, then resume reader: must return explicit `ReadError::Expired`,
    // NEVER step 2's entries under step 1.
    let res = watcher.table().read_with_hook(1, || {
        let _ = pub0.resolve_and_publish(&req2, &bank, &[0.5, 0.5], 0.0, |_| None, |_| false);
    });
    assert_eq!(
        res,
        Err(ReadError::Expired),
        "paused reader whose modulo slot wrapped must observe Expired, never torn/newer entries"
    );

    // Step 2 itself reads back cleanly and coherently.
    let (layer, entries2) = watcher.reader(1).read_step(2).expect("step 2 snapshot coherent");
    assert_eq!(layer, 0);
    assert_eq!(entries2.len(), 1);
    let expected_rank = bank.residency(ExpertKey::new(0, 5)).primary_rank.unwrap();
    let expected_slot = bank.location_on(ExpertKey::new(0, 5), expected_rank as usize).unwrap();
    assert_eq!(
        entries2[0],
        ResolvedLocation::Tier0 { owner_rank: expected_rank, slot_id: expected_slot }
    );

    // Dropping the exclusive publisher allows rank 0 to re-acquire it cleanly.
    drop(pub0);
    assert!(watcher.publisher(PUBLISHER_RANK).is_some(), "publisher re-acquirable after drop");
}

/// 6b. Astra (`mescrz`) regression: odd-seq in-progress write for `step <= requested`
///     returns retryable `ReadError::InProgress`, whereas an overwrite by a newer
///     step (`published_step > requested` or wrapped) returns `ReadError::Expired`.
#[test]
fn watcher_odd_seq_in_progress_vs_slot_wrap_expired() {
    let watcher = MeshWatcher::new(2, 1, 8);
    let table = watcher.table();
    let step1_entries = [ResolvedLocation::Tier0 { owner_rank: 0, slot_id: 3 }];
    let step2_entries = [ResolvedLocation::Tier0 { owner_rank: 1, slot_id: 7 }];

    // Mid-write of step 1 (odd seq, published_step == 1):
    // - reading step 1 (published_step == requested) -> InProgress (retryable!)
    // - reading step 2 (published_step < requested) -> InProgress (retryable!)
    table.publish_with_hook(1, 0, &step1_entries, || {
        assert_eq!(
            table.read(1),
            Err(ReadError::InProgress),
            "odd seq while publishing requested step must return retryable InProgress"
        );
        assert_eq!(
            table.read(2),
            Err(ReadError::InProgress),
            "odd seq while publishing earlier step must return retryable InProgress"
        );
    });

    // Once step 1 finishes (even seq), retrying step 1 succeeds cleanly.
    assert_eq!(table.read(1), Ok((0, step1_entries.to_vec())));

    // Mid-write of step 2 wrapping the same modulo slot (odd seq, published_step == 2):
    // - reading step 1 (published_step > requested) -> Expired!
    // - reading step 2 (published_step == requested) -> InProgress!
    table.publish_with_hook(2, 0, &step2_entries, || {
        assert_eq!(
            table.read(1),
            Err(ReadError::Expired),
            "odd seq after newer step overwrote modulo slot must return Expired"
        );
        assert_eq!(
            table.read(2),
            Err(ReadError::InProgress),
            "odd seq while publishing step 2 must return retryable InProgress"
        );
    });

    // After step 2 completes, step 1 stays Expired and step 2 reads cleanly.
    assert_eq!(table.read(1), Err(ReadError::Expired));
    assert_eq!(table.read(2), Ok((0, step2_entries.to_vec())));
}

/// 7. Astra blocker #2 regression: causal transfer -> compute dependency in
///    `Pass::Group`. 1 miss ready at 10 ms, 2 ms transfer, 3 ms dependent
///    compute, idle devices, no collective => earliest finish MUST be 15 ms.
#[test]
fn group_pass_preserves_causal_transfer_to_compute_dependency() {
    let gpu = make_expert_lines(
        3_000_000.0,       // 3 ms dependent compute
        2_000_000.0,       // 2 ms host->device transfer
        Some(1_000_000.0), // 1 ms DDR5 read (non-binding)
        None,
    );
    let lines = [gpu, gpu];
    let per_gpu_hits = vec![vec![], vec![]];
    let misses = vec![Miss { rows: 1.0, ready_seconds: 0.010 }]; // ready at 10 ms

    let served = serve_mesh_misses(
        &lines,
        InterconnectKind::NvLink,
        0.0,
        Pass::Group,
        &per_gpu_hits,
        &misses,
    );
    assert!(
        (served.end_seconds - 0.015).abs() < 1e-9,
        "10 ms ready + 2 ms transfer + 3 ms dependent compute must finish at 15 ms, got {:.6} s",
        served.end_seconds
    );
    let assigned_rank = match served.sites[0] {
        MeshSite::GpuCopy { rank } => rank,
        other => panic!("expected GpuCopy, got {other:?}"),
    };
    assert!((served.terms.link[assigned_rank] - 0.012).abs() < 1e-9);
    assert!((served.terms.compute[assigned_rank] - 0.015).abs() < 1e-9);
}

/// Astra `mj3z3c`: `MeshWatcher::resolve_and_publish` consumes the zero-copy
/// masked `LayerResidencyView` from `MeshExpertBank::layer_residency` so
/// `balance_step_picks` and `location_on` never disagree while a rank is
/// pending Tier-0 resync:
/// 1. Sole stale copy on pending rank 1 -> takes host/file fallback (no panic!).
/// 2. Valid copy on rank 0 + stale copy on pending rank 1 -> routes to rank 0.
/// 3. After settled publication on rank 1 -> rank 1 is eligible again.
#[test]
fn watcher_resolve_respects_pending_resync_rank_without_panic_and_restores_on_settle() {
    let mut bank = MeshExpertBank::new(1, 16, 1024, &[8, 8], &[1.0, 1.0]);
    // Expert 3: sole copy on rank 1 (slot 2).
    // Expert 5: valid copy on rank 0 (slot 1) + copy on rank 1 (slot 4).
    // Expert 7: sole copy on rank 1 (slot 6), no host copy -> FileTier fallback.
    bank.reconcile_rank_tier0_snapshot(0, &[(0, 0, 5, 1)], 1);
    bank.reconcile_rank_tier0_snapshot(1, &[(0, 0, 3, 2), (0, 0, 5, 4), (0, 0, 7, 6)], 1);

    // Mark rank 1 pending resync (without advancing watermark).
    bank.mark_rank_resync_pending(1);

    let watcher = MeshWatcher::new(2, 8, 16);
    let publisher = watcher
        .publisher(PUBLISHER_RANK)
        .expect("rank 0 is exclusive publisher");
    let reader = watcher.reader(1);
    let rates = [1.0, 10.0]; // Strongly favor rank 1 if it were erroneously eligible!

    let req1 = MeshRouteRequest {
        step: 1,
        layer: 0,
        rows: 1,
        picks: vec![
            RoutedPick::new(0, 3),
            RoutedPick::new(0, 5),
            RoutedPick::new(0, 7),
        ],
    };
    let summary1 = publisher.resolve_and_publish(
        &req1,
        &bank,
        &rates,
        0.0,
        |key| (key.expert == 3).then_some(42),
        |_| false,
    );
    assert_eq!(summary1.tier0_hits, 1, "only rank 0's valid copy of expert 5 hits Tier-0");
    assert_eq!(summary1.host_tier_hits, 1, "sole stale expert 3 falls back to HostTier");
    assert_eq!(summary1.file_misses, 1, "sole stale expert 7 falls back to FileTier");

    let (layer1, entries1) = reader.read_step(1).expect("step 1 published");
    assert_eq!(layer1, 0);
    assert_eq!(
        entries1[0],
        ResolvedLocation::HostTier { tier_slot: 42 },
        "sole stale copy on pending rank 1 must fall back to HostTier"
    );
    assert_eq!(
        entries1[1],
        ResolvedLocation::Tier0 {
            owner_rank: 0,
            slot_id: 1,
        },
        "valid copy on rank 0 + stale copy on pending rank 1 must route to rank 0"
    );
    assert_eq!(
        entries1[2],
        ResolvedLocation::FileTier,
        "sole stale copy on pending rank 1 with no host slot must fall back to FileTier"
    );

    // Now settle rank 1 with expert 3 at slot 2 and expert 5 at slot 4 (gen 2).
    bank.reconcile_rank_tier0_snapshot(1, &[(0, 0, 3, 2), (0, 0, 5, 4)], 2);
    assert!(!bank.has_pending_resync());

    let req2 = MeshRouteRequest {
        step: 2,
        layer: 0,
        rows: 1,
        picks: vec![RoutedPick::new(0, 3), RoutedPick::new(0, 5)],
    };
    let summary2 = publisher.resolve_and_publish(
        &req2,
        &bank,
        &rates,
        0.0,
        |key| (key.expert == 3).then_some(42),
        |_| false,
    );
    assert_eq!(summary2.tier0_hits, 2);
    let (layer2, entries2) = reader.read_step(2).expect("step 2 published");
    assert_eq!(layer2, 0);
    assert_eq!(
        entries2[0],
        ResolvedLocation::Tier0 {
            owner_rank: 1,
            slot_id: 2,
        },
        "after settled publication, rank 1 must be eligible again for expert 3"
    );
    assert_eq!(
        entries2[1],
        ResolvedLocation::Tier0 {
            owner_rank: 1,
            slot_id: 4,
        },
        "after settled publication, faster rank 1 (rate 10x) is eligible again for overlap expert 5"
    );
}
