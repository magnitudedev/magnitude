//! Cross-crate `H1` Enumeration-Order, Physical Unit-Scaling & Explicit Prior
//! Exhaustive Oracle for `magnitude-cost-model`.
//!
//! Covers the production optimization / pricing modules:
//! 1. `miss_model` (`RoutingScenario::IndependentUniformTopK`)
//! 2. `bank` (`BankPrices`, `WorkloadRates`, `Prior`, `PassLayers`)
//! 3. `streamed` (`StreamedLayers`)
//! 4. `regime` (`Regime::selection`, `Regime::time`, `Regime::verify_time`)
//! 5. `placement` (`solve_placement`, `RoutingAssumption`, `WorkloadMix`)
//!
//! Proves:
//! - Exhaustive permutation / enumeration-order invariance across all `n!`
//!   device lists, path lists, and layer orders,
//!   cross-checked against independent brute-force oracles.
//! - Exact physical time-unit scaling invariance (`c` in `{1e-3, 0.125, 7.5, 1e3}`):
//!   scaling all durations by `c` and all rates by `1/c` leaves every optimal
//!   choice, regime boundary, placement cut, and tie set bit-for-bit identical.
//! - Explicit prior sensitivity: declared `RoutingScenario`, `WorkloadMix`,
//!   and `LiveDecode` control outcomes cleanly with zero hidden
//!   `LOCALITY_EXPONENT` / `50/50` magic fallbacks.

use magnitude_cost_model::census::RoutedKind;
use magnitude_cost_model::expert_lines::{
    ExpertLines, GpuLines, HostLines, PassLine, ZERO_RECORD_LINE,
};
use magnitude_cost_model::terms::InterconnectKind;
use magnitude_cost_model::*;
use seismic_measure::pricing::{Bytes as PricingBytes, Flops as PricingFlops, Format, Rates, Storage};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::sync::Arc;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

fn all_permutations(n: usize) -> Vec<Vec<usize>> {
    fn heap(k: usize, arr: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if k == 1 {
            out.push(arr.clone());
            return;
        }
        heap(k - 1, arr, out);
        for i in 0..k - 1 {
            if k % 2 == 0 {
                arr.swap(i, k - 1);
            } else {
                arr.swap(0, k - 1);
            }
            heap(k - 1, arr, out);
        }
    }
    let mut arr: Vec<usize> = (0..n).collect();
    let mut out = Vec::new();
    heap(n, &mut arr, &mut out);
    out
}

fn rel_close(a: f64, b: f64, tol: f64) -> bool {
    if a == b {
        return true;
    }
    let denom = a.abs().max(b.abs()).max(1e-30);
    ((a - b) / denom).abs() <= tol
}

// ===========================================================================
// 1. `miss_model`: Independent exhaustive subset oracle + relabeling invariance
// ===========================================================================

#[test]
fn h1_miss_model_exhaustive_subset_oracle_and_relabeling_invariance() {
    for experts in 2u32..=6 {
        for choices in 1..=experts {
            let model =
                RoutingScenario::IndependentUniformTopK.misses(experts.into(), choices.into());
            let subsets: Vec<u32> = (1u32..(1u32 << experts))
                .filter(|mask| mask.count_ones() == choices)
                .collect();
            for held_mask in 0u32..(1u32 << experts) {
                let h = held_mask.count_ones();
                let share = h as f64 / experts as f64;
                let req_oracle = subsets
                    .iter()
                    .filter(|&&s| (s & !held_mask) != 0)
                    .count() as f64
                    / subsets.len() as f64;
                let mut total_union = 0u64;
                let mut total_missed = 0u64;
                for &a in &subsets {
                    for &b in &subsets {
                        let u = a | b;
                        total_union += u64::from(u.count_ones());
                        total_missed += u64::from((u & !held_mask).count_ones());
                    }
                }
                let n2 = (subsets.len() * subsets.len()) as f64;
                let routed2_oracle = total_union as f64 / n2;
                let miss2_oracle = total_missed as f64 / total_union as f64;

                assert!(
                    (model.requests(share) - req_oracle).abs() < 1e-12,
                    "requests mismatch E={experts} k={choices} h={h}"
                );
                assert!(
                    (model.routed(2.0) - routed2_oracle).abs() < 1e-12,
                    "routed(2) mismatch E={experts} k={choices}"
                );
                assert!(
                    (model.misses_for(share, 2.0) - miss2_oracle).abs() < 1e-12,
                    "misses_for(2) mismatch E={experts} k={choices} h={h}"
                );
            }
        }
    }
}

// ===========================================================================
// 2. `bank`: Layer-order permutation & exact time-unit scaling invariance
// ===========================================================================

fn make_scaled_bank_prices(time_scale: f64, layer_order: &[usize]) -> BankPrices {
    let rate_scale = 1.0 / time_scale;
    let f16 = Format("f16");
    let q4 = Format("q4");
    let q8 = Format("q8");
    let rates = Rates {
        activation: f16,
        weights: vec![
            (Storage::Device, f16, 400e9 * rate_scale),
            (Storage::Device, q4, 300e9 * rate_scale),
            (Storage::Device, q8, 350e9 * rate_scale),
            (Storage::Host, f16, 40e9 * rate_scale),
            (Storage::Host, q4, 35e9 * rate_scale),
            (Storage::Host, q8, 38e9 * rate_scale),
            (Storage::Upload, f16, 30e9 * rate_scale),
            (Storage::Upload, q4, 30e9 * rate_scale),
            (Storage::Upload, q8, 30e9 * rate_scale),
        ],
        flops: vec![
            (f16, 200e12 * rate_scale),
            (q4, 180e12 * rate_scale),
            (q8, 190e12 * rate_scale),
        ],
        history: Vec::new(),
        launch: 5e-6 * time_scale,
        decode: None,
    };

    let base_specs = [
        (
            StreamedLayer {
                experts: 16,
                choices: 2,
                draft: false,
            },
            ExpertLines {
                gpu: GpuLines::new(
                    PassLine::of(1.5e-4 * time_scale, 0.0).unwrap(),
                    PassLine::of(2.0e-5 * time_scale, 0.0).unwrap(),
                ),
                host: HostLines::unified(ZERO_RECORD_LINE, NonZeroU64::new(4 * MIB).unwrap()),
            },
            (
                RoutedKind(0),
                vec![PricingBytes { format: q4, bytes: 4 * MIB }],
                vec![PricingFlops { format: q4, flops: 8_000_000 }],
            ),
        ),
        (
            StreamedLayer {
                experts: 32,
                choices: 2,
                draft: false,
            },
            ExpertLines {
                gpu: GpuLines::new(
                    PassLine::of(2.2e-4 * time_scale, 0.0).unwrap(),
                    PassLine::of(3.0e-5 * time_scale, 0.0).unwrap(),
                ),
                host: HostLines::unified(ZERO_RECORD_LINE, NonZeroU64::new(6 * MIB).unwrap()),
            },
            (
                RoutedKind(1),
                vec![PricingBytes { format: q8, bytes: 6 * MIB }],
                vec![PricingFlops { format: q8, flops: 12_000_000 }],
            ),
        ),
        (
            StreamedLayer {
                experts: 24,
                choices: 2,
                draft: false,
            },
            ExpertLines {
                gpu: GpuLines::new(
                    PassLine::of(1.8e-4 * time_scale, 0.0).unwrap(),
                    PassLine::of(2.5e-5 * time_scale, 0.0).unwrap(),
                ),
                host: HostLines::unified(ZERO_RECORD_LINE, NonZeroU64::new(5 * MIB).unwrap()),
            },
            (
                RoutedKind(2),
                vec![PricingBytes { format: f16, bytes: 5 * MIB }],
                vec![PricingFlops { format: f16, flops: 10_000_000 }],
            ),
        ),
    ];

    let ordered_specs: Vec<StreamedLayer> = layer_order.iter().map(|&i| base_specs[i].0).collect();
    let ordered_lines: Vec<ExpertLines> = layer_order.iter().map(|&i| base_specs[i].1).collect();
    let ordered_kinds: Vec<(RoutedKind, Vec<PricingBytes>, Vec<PricingFlops>)> =
        layer_order.iter().map(|&i| base_specs[i].2.clone()).collect();

    let pass = ExpertPass::new(rates, ordered_kinds, HostReads::Unified).unwrap();
    let routed = PassLayers::of(&pass, ordered_specs.iter().map(|l| l.experts), 2);
    let layers = StreamedLayers::of_layers(
        RoutingScenario::IndependentUniformTopK,
        ordered_specs,
        Arc::from(ordered_lines),
    );
    let read = ReadLine::new(250e-6 * time_scale, (1.0 / 6e9) * time_scale).unwrap();
    let compute = FormSeconds {
        resident: 0.008 * time_scale,
        streamed: 0.011 * time_scale,
    };
    let prior = Prior::full_prompt(256, 64, 32).unwrap();
    let workload_rates = prior
        .rates(0.010 * time_scale, |rows, depth| {
            Ok::<_, ()>((rows as f64 * 1e-4 + depth as f64 * 1e-5) * time_scale)
        })
        .unwrap();

    BankPrices::new(
        layers,
        pass,
        routed,
        1,
        read,
        compute,
        workload_rates,
        32,
        256,
        4,
    )
}

#[test]
fn h1_bank_prices_layer_permutation_and_time_unit_scaling_invariance() {
    let base_order = [0usize, 1, 2];
    let base_bank = make_scaled_bank_prices(1.0, &base_order);
    let base_held_per_layer = [(4usize, 10usize), (12, 20), (8, 16)];
    let base_held = HeldSlots::per_layer(base_held_per_layer.to_vec());

    let base_step = base_bank.step_seconds(&base_held);
    let base_prompt = base_bank.prompt_seconds(2, &base_held);
    let base_floor = base_bank.streamed_lower_bound();
    let base_resident_prompt = base_bank.resident_routed_prompt_seconds();

    // 1. All 3! = 6 permutations of heterogeneous layer order preserve step & prompt prices.
    for perm in all_permutations(3) {
        let bank_p = make_scaled_bank_prices(1.0, &perm);
        let held_p = HeldSlots::per_layer(perm.iter().map(|&i| base_held_per_layer[i]).collect());
        assert!(
            rel_close(bank_p.step_seconds(&held_p), base_step, 1e-12),
            "bank step_seconds changed under layer permutation {perm:?}"
        );
        assert!(
            rel_close(bank_p.prompt_seconds(2, &held_p), base_prompt, 1e-12),
            "bank prompt_seconds changed under layer permutation {perm:?}"
        );
        assert!(
            rel_close(bank_p.streamed_lower_bound(), base_floor, 1e-12),
            "bank streamed_lower_bound changed under layer permutation {perm:?}"
        );
        assert!(
            rel_close(
                bank_p.resident_routed_prompt_seconds(),
                base_resident_prompt,
                1e-12
            ),
            "bank resident_routed_prompt_seconds changed under layer permutation {perm:?}"
        );
    }

    // 2. Exact physical time-unit scaling invariance across c in {1e-3, 0.125, 7.5, 1e3}.
    let candidate_slots = [0usize, 4, 8, 12, 16, 24, 32];
    let best_slots = |bank: &BankPrices| -> usize {
        let rates = bank.rates();
        candidate_slots
            .iter()
            .copied()
            .min_by(|&a, &b| {
                let score = |s: usize| {
                    let h = HeldSlots::bank(s);
                    bank.step_seconds(&h) * rates.decode_steps_per_s
                        + bank.prompt_seconds(2, &h) * rates.requests_per_s
                };
                score(a).total_cmp(&score(b))
            })
            .unwrap()
    };
    let base_winner = best_slots(&base_bank);

    for &c in &[1e-3, 0.125, 7.5, 1e3] {
        let bank_c = make_scaled_bank_prices(c, &base_order);
        assert!(
            rel_close(bank_c.step_seconds(&base_held), base_step * c, 1e-12),
            "bank step_seconds broke time-unit scaling at c={c}"
        );
        assert!(
            rel_close(bank_c.prompt_seconds(2, &base_held), base_prompt * c, 1e-12),
            "bank prompt_seconds broke time-unit scaling at c={c}"
        );
        assert!(
            rel_close(
                bank_c.resident_routed_prompt_seconds(),
                base_resident_prompt * c,
                1e-12
            ),
            "bank resident prompt broke time-unit scaling at c={c}"
        );
        assert!(
            rel_close(
                bank_c.rates().decode_steps_per_s,
                base_bank.rates().decode_steps_per_s / c,
                1e-12
            ),
            "WorkloadRates decode_steps_per_s broke time-unit scaling at c={c}"
        );
        assert_eq!(
            best_slots(&bank_c),
            base_winner,
            "optimal bank holding flipped under time-unit scale c={c}"
        );
    }
}

// ===========================================================================
// 3. `streamed`: Layer permutation, time-unit scaling & prior vs live sensitivity
// ===========================================================================

#[test]
fn h1_streamed_layers_permutation_unit_scaling_and_prior_vs_live_sensitivity() {
    let make_streamed_fixture = |time_scale: f64, order: &[usize]| {
        let specs = [
            StreamedLayer {
                experts: 32,
                choices: 4,
                draft: false,
            },
            StreamedLayer {
                experts: 16,
                choices: 2,
                draft: false,
            },
            StreamedLayer {
                experts: 24,
                choices: 2,
                draft: false,
            },
        ];
        let lines = [
            ExpertLines {
                gpu: GpuLines::new(
                    PassLine::of(1.2e-4 * time_scale, 0.0).unwrap(),
                    PassLine::of(1.5e-5 * time_scale, 0.0).unwrap(),
                ),
                host: HostLines::unified(ZERO_RECORD_LINE, NonZeroU64::new(4 * MIB).unwrap()),
            },
            ExpertLines {
                gpu: GpuLines::new(
                    PassLine::of(2.5e-4 * time_scale, 0.0).unwrap(),
                    PassLine::of(2.0e-5 * time_scale, 0.0).unwrap(),
                ),
                host: HostLines::unified(ZERO_RECORD_LINE, NonZeroU64::new(2 * MIB).unwrap()),
            },
            ExpertLines {
                gpu: GpuLines::new(
                    PassLine::of(1.8e-4 * time_scale, 0.0).unwrap(),
                    PassLine::of(1.0e-5 * time_scale, 0.0).unwrap(),
                ),
                host: HostLines::unified(ZERO_RECORD_LINE, NonZeroU64::new(3 * MIB).unwrap()),
            },
        ];
        let ordered_specs: Vec<_> = order.iter().map(|&i| specs[i]).collect();
        let ordered_lines: Vec<_> = order.iter().map(|&i| lines[i]).collect();
        let layers = StreamedLayers::of_layers(
            RoutingScenario::IndependentUniformTopK,
            ordered_specs,
            Arc::from(ordered_lines),
        );
        let read = ReadLine::new(300e-6 * time_scale, (1.0 / 4e9) * time_scale).unwrap();
        let compute = FormSeconds {
            resident: 0.008 * time_scale,
            streamed: 0.012 * time_scale,
        };
        (layers, read, compute)
    };

    let live_layers_base = [
        LayerReads::of_depths(&[500, 400, 10, 5, 5], &[100, 90, 5, 3, 2]),
        LayerReads::of_depths(&[300, 200, 5, 2, 1], &[100, 80, 4, 2, 1]),
        LayerReads::of_depths(&[400, 300, 8, 4, 2], &[100, 85, 4, 2, 1]),
    ];

    let held_base = [(4usize, 8usize), (2, 6), (6, 12)];
    let (layers_1, read_1, compute_1) = make_streamed_fixture(1.0, &[0, 1, 2]);
    let live_1 = LiveDecode {
        layers: live_layers_base.to_vec(),
        steps: 100,
        rows: 1.0,
        depth: 512,
    };
    let prior_step_1 = layers_1
        .step_seconds(
            RoutingModel::GenericPrior,
            read_1,
            &HeldSlots::per_layer(held_base.to_vec()),
            1.0,
            compute_1,
        )
        .total_seconds;
    let live_step_1 = layers_1
        .step_seconds(
            RoutingModel::LiveObserved(&live_1),
            read_1,
            &HeldSlots::per_layer(held_base.to_vec()),
            1.0,
            compute_1,
        )
        .total_seconds;

    assert!(
        live_step_1 < prior_step_1,
        "concentrated LiveDecode ({live_step_1}) must strictly beat GenericPrior ({prior_step_1})"
    );

    // 1. All 3! = 6 layer-order permutations preserve both prior and live total step seconds.
    for perm in all_permutations(3) {
        let (layers_p, read_p, compute_p) = make_streamed_fixture(1.0, &perm);
        let held_p = HeldSlots::per_layer(perm.iter().map(|&i| held_base[i]).collect());
        let live_p = LiveDecode {
            layers: perm.iter().map(|&i| live_layers_base[i].clone()).collect(),
            steps: 100,
            rows: 1.0,
            depth: 512,
        };
        let p_step = layers_p
            .step_seconds(RoutingModel::GenericPrior, read_p, &held_p, 1.0, compute_p)
            .total_seconds;
        let l_step = layers_p
            .step_seconds(
                RoutingModel::LiveObserved(&live_p),
                read_p,
                &held_p,
                1.0,
                compute_p,
            )
            .total_seconds;
        assert!(rel_close(p_step, prior_step_1, 1e-12));
        assert!(rel_close(l_step, live_step_1, 1e-12));
    }

    // 2. Time-unit scaling invariance on `StreamedLayers::step_seconds`.
    for &c in &[1e-3, 0.125, 7.5, 1e3] {
        let (layers_c, read_c, compute_c) = make_streamed_fixture(c, &[0, 1, 2]);
        let held = HeldSlots::per_layer(held_base.to_vec());
        let p_c = layers_c
            .step_seconds(RoutingModel::GenericPrior, read_c, &held, 1.0, compute_c)
            .total_seconds;
        let l_c = layers_c
            .step_seconds(
                RoutingModel::LiveObserved(&live_1),
                read_c,
                &held,
                1.0,
                compute_c,
            )
            .total_seconds;
        assert!(
            rel_close(p_c, prior_step_1 * c, 1e-12),
            "StreamedLayers GenericPrior step_seconds broke time-unit scaling at c={c}"
        );
        assert!(
            rel_close(l_c, live_step_1 * c, 1e-12),
            "StreamedLayers LiveObserved step_seconds broke time-unit scaling at c={c}"
        );
    }
}

// ===========================================================================
// 4. `regime`: Exhaustive oracle, PathTerm permutation & exact time scaling
// ===========================================================================

fn make_scaled_regime(time_scale: f64, path_order: &[usize], stand_prob: f64) -> Regime {
    let base_paths = [
        PathTerm {
            seconds: 0.004 * time_scale,
            wasted: Waste {
                front: vec![
                    LiveObservation::observed(NonNegativeF64::new(0.0005 * time_scale).unwrap()),
                    LiveObservation::observed(NonNegativeF64::new(0.0010 * time_scale).unwrap()),
                    LiveObservation::observed(NonNegativeF64::new(0.0015 * time_scale).unwrap()),
                ],
                verify: vec![
                    LiveObservation::observed(NonNegativeF64::new(0.0002 * time_scale).unwrap()),
                    LiveObservation::observed(NonNegativeF64::new(0.0004 * time_scale).unwrap()),
                    LiveObservation::observed(NonNegativeF64::new(0.0008 * time_scale).unwrap()),
                ],
            },
        },
        PathTerm {
            seconds: 0.006 * time_scale,
            wasted: Waste {
                front: vec![
                    LiveObservation::observed(NonNegativeF64::new(0.0003 * time_scale).unwrap()),
                    LiveObservation::observed(NonNegativeF64::new(0.0009 * time_scale).unwrap()),
                    LiveObservation::observed(NonNegativeF64::new(0.0012 * time_scale).unwrap()),
                ],
                verify: vec![
                    LiveObservation::observed(NonNegativeF64::new(0.0001 * time_scale).unwrap()),
                    LiveObservation::observed(NonNegativeF64::new(0.0005 * time_scale).unwrap()),
                    LiveObservation::observed(NonNegativeF64::new(0.0007 * time_scale).unwrap()),
                ],
            },
        },
        PathTerm {
            seconds: 0.0025 * time_scale,
            wasted: Waste {
                front: vec![
                    LiveObservation::observed(NonNegativeF64::new(0.0001 * time_scale).unwrap()),
                    LiveObservation::observed(NonNegativeF64::new(0.0002 * time_scale).unwrap()),
                    LiveObservation::observed(NonNegativeF64::new(0.0003 * time_scale).unwrap()),
                ],
                verify: vec![
                    LiveObservation::observed(NonNegativeF64::new(0.0001 * time_scale).unwrap()),
                    LiveObservation::observed(NonNegativeF64::new(0.0002 * time_scale).unwrap()),
                    LiveObservation::observed(NonNegativeF64::new(0.0003 * time_scale).unwrap()),
                ],
            },
        },
    ];
    let paths: Vec<PathTerm> = path_order.iter().map(|&i| base_paths[i].clone()).collect();
    let sigma = UnitRate::new(stand_prob).unwrap();
    Regime {
        resident: vec![0.018 * time_scale, 0.022 * time_scale, 0.029 * time_scale],
        verify_resident: vec![0.018 * time_scale, 0.024 * time_scale, 0.031 * time_scale],
        needed: NeededByForm {
            front: vec![
                Needed::Executed(4.0),
                Needed::Executed(3.2),
                Needed::Executed(2.8),
            ],
            verify: vec![
                Needed::Executed(4.0),
                Needed::Executed(3.0),
                Needed::Executed(2.6),
            ],
        },
        stand: LiveObservation::observed(sigma),
        accepts: vec![
            StandObservation::Observed(sigma),
            StandObservation::Observed(sigma),
        ],
        stall: StallObservation::Observed(NonNegativeF64::new(0.005 * time_scale).unwrap()),
        front_stall: vec![
            StallObservation::Observed(NonNegativeF64::new(0.002 * time_scale).unwrap()),
            StallObservation::Observed(NonNegativeF64::new(0.0015 * time_scale).unwrap()),
        ],
        verify_stall: vec![
            StallObservation::Observed(NonNegativeF64::new(0.0005 * time_scale).unwrap()),
            StallObservation::Observed(NonNegativeF64::new(0.0005 * time_scale).unwrap()),
        ],
        overhead: LiveObservation::observed(VerifyOverhead {
            fixed: 0.002 * time_scale,
            per_step: 0.0005 * time_scale,
        }),
        paths,
        routes: VerifyRoutes::default(),
    }
}

fn regime_independent_oracle(regime: &Regime) -> (f64, BTreeSet<Form>) {
    let mut best = f64::INFINITY;
    let mut winners = BTreeSet::new();
    let mut consider = |form: Form, t: f64| {
        if t < best {
            best = t;
            winners.clear();
            winners.insert(form);
        } else if t == best {
            winners.insert(form);
        }
    };
    for k in 0..regime.resident.len() {
        consider(Form::Front(k), regime.time(k));
    }
    for k in 1..=regime.accepts.len() {
        consider(Form::Verify(k), regime.verify_time(k));
    }
    (best, winners)
}

#[test]
fn h1_regime_selection_exhaustive_oracle_path_permutation_and_unit_scaling() {
    let mut seen_forms = BTreeSet::new();
    for stand_pct in [10u32, 35, 60, 85, 95] {
        let sigma = stand_pct as f64 / 100.0;
        let base_regime = make_scaled_regime(1.0, &[0, 1, 2], sigma);
        let (oracle_best, oracle_winners) = regime_independent_oracle(&base_regime);
        let selected_pair = base_regime
            .selection()
            .expect("fully observed regime must resolve");
        let selected = selected_pair.1;
        assert_eq!(oracle_winners.len(), 1);
        assert_eq!(selected, *oracle_winners.iter().next().unwrap());
        seen_forms.insert(selected);

        for perm in all_permutations(3) {
            let r_p = make_scaled_regime(1.0, &perm, sigma);
            assert_eq!(r_p.selection(), Ok(selected_pair));
            for k in 0..base_regime.resident.len() {
                assert_eq!(r_p.time(k).to_bits(), base_regime.time(k).to_bits());
            }
            for k in 1..=base_regime.accepts.len() {
                assert_eq!(
                    r_p.verify_time(k).to_bits(),
                    base_regime.verify_time(k).to_bits()
                );
            }
        }

        for &c in &[1e-3, 0.125, 7.5, 1e3] {
            let r_c = make_scaled_regime(c, &[0, 1, 2], sigma);
            assert_eq!(
                r_c.selection(),
                Ok(selected_pair),
                "Regime::selection flipped at sigma={sigma}, time_scale={c}"
            );
            let (best_c, _) = regime_independent_oracle(&r_c);
            assert!(
                rel_close(best_c, oracle_best * c, 1e-12),
                "Regime optimum did not scale linearly at c={c}"
            );
        }
    }
    assert!(
        seen_forms.len() >= 2,
        "explicit acceptance prior must cross at least one regime boundary, saw only {seen_forms:?}"
    );

    // Exact EqualCost tie must be preserved (never arbitrarily tie-broken by enum order).
    let mut tied = make_scaled_regime(1.0, &[0, 1, 2], 0.5);
    tied.resident = vec![0.05, 0.05, 0.09];
    tied.verify_resident = vec![0.05, 0.09, 0.09];
    tied.needed = NeededByForm::both(vec![
        Needed::Executed(0.0),
        Needed::Executed(0.0),
        Needed::Executed(0.0),
    ]);
    tied.paths.clear();
    let tie_err = tied.selection().unwrap_err();
    assert!(
        tie_err.contains(&RegimeObligation {
            form: Form::Front(1),
            missing: RegimeEvidence::EqualCost(Form::Front(0)),
        }) || tie_err.contains(&RegimeObligation {
            form: Form::Front(0),
            missing: RegimeEvidence::EqualCost(Form::Front(1)),
        }),
        "expected EqualCost tie obligation between Front(0) and Front(1), got {tie_err:?}"
    );
}

// ===========================================================================
// 5. `placement`: Device permutation, trace permutation, unit scaling & priors
// ===========================================================================

fn small_moe_model(routed_experts: u64, selected_experts: u64) -> ModelGeometry {
    let mut model = ModelGeometry::dense(512, 0, 4, 8, 4, 1024, 1.0, 32);
    let mut moe = MoeGeometry::resident(
        routed_experts,
        selected_experts,
        512,
        4096,
        PositiveF64::new(1.0).unwrap(),
    );
    moe.feature_split_fidelity_excluded = true;
    model.moe = MoeArch::Routed(moe);
    model
}

fn permute_placement_input(base: &PlacementInput, perm: &[usize]) -> PlacementInput {
    let mut inv = vec![0usize; perm.len()];
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        inv[old_idx] = new_idx;
    }
    let devices: Vec<DeviceCapability> = perm.iter().map(|&old| base.devices[old].clone()).collect();
    let mut group_links = BTreeMap::new();
    for (group, link) in &base.group_links {
        let mapped: Vec<usize> = group.iter().map(|&old| inv[old]).collect();
        group_links.insert(mapped, link.clone());
    }
    PlacementInput {
        devices,
        group_links,
        model: base.model.clone(),
        target_kv_budget_bytes: base.target_kv_budget_bytes,
        workload: base.workload,
    }
}

fn scale_placement_time(base: &PlacementInput, time_scale: f64) -> PlacementInput {
    let rate_scale = 1.0 / time_scale;
    let devices = base
        .devices
        .iter()
        .map(|d| match d {
            DeviceCapability::Calibrated(cal) => DeviceCapability::measured(
                cal.rates.bandwidth_bytes_per_sec.get() * rate_scale,
                cal.rates.compute_flops_per_sec.get() * rate_scale,
                cal.vram_available_bytes,
                cal.rates.launch_overhead_seconds.get() * time_scale,
            ),
            DeviceCapability::Discovery(disc) => DeviceCapability::Discovery(*disc),
        })
        .collect();
    let group_links = base
        .group_links
        .iter()
        .map(|(g, curve)| {
            let scaled = LinkCurve::single_regime(
                curve.interconnect,
                curve.decode_regime.latency_seconds * time_scale,
                curve.decode_regime.bandwidth_bytes_per_sec * rate_scale,
                curve.additional_submit_seconds() * time_scale,
            );
            (g.clone(), scaled)
        })
        .collect();
    PlacementInput {
        devices,
        group_links,
        model: base.model.clone(),
        target_kv_budget_bytes: base.target_kv_budget_bytes,
        workload: base.workload,
    }
}

#[test]
fn h1_placement_device_permutation_trace_permutation_unit_scaling_and_prior_sensitivity() {
    // --- Part A: 3-device heterogeneous dense model: 3! = 6 device permutations + time scaling ---
    let dense = ModelGeometry::dense(4096, 11008, 8, 32, 24, 32_768, 0.5625, 256);
    let devices = vec![
        DeviceCapability::measured(900e9, 250e12, 16 * GIB, 8e-6),
        DeviceCapability::measured(1800e9, 500e12, 24 * GIB, 5e-6),
        DeviceCapability::measured(600e9, 150e12, 12 * GIB, 12e-6),
    ];
    let fast_link = LinkCurve::single_regime(InterconnectKind::NvLink, 2e-6, 300e9, 2e-6);
    let slow_link = LinkCurve::single_regime(InterconnectKind::HostStaged, 15e-6, 16e9, 10e-6);
    // 1. Symmetric unordered pairs ([0, 1] and [1, 0] with identical link curves) MUST preserve
    //    their exact EqualCost tie set across all 3! = 6 device permutations and time-unit scales!
    let mut symmetric_links = BTreeMap::new();
    for &(a, b, l) in &[
        (0, 1, &fast_link),
        (1, 0, &fast_link),
        (1, 2, &slow_link),
        (2, 1, &slow_link),
        (0, 2, &slow_link),
        (2, 0, &slow_link),
    ] {
        symmetric_links.insert(vec![a, b], l.clone());
    }
    let sym_input = PlacementInput {
        devices: devices.clone(),
        group_links: symmetric_links,
        model: dense.clone(),
        target_kv_budget_bytes: 2 * GIB,
        workload: WorkloadPrior::weighted(0.8, 0.2, 512),
    };
    let extract_tied_phys_groups = |err: PlacementError, perm: &[usize]| -> BTreeSet<Vec<usize>> {
        match err {
            PlacementError::Unresolved { obligations } => obligations
                .into_iter()
                .flat_map(|ob| match ob {
                    PlacementObligation::EqualCost { placements } => placements,
                    _ => Vec::new(),
                })
                .map(|(g, _)| g.into_iter().map(|idx| perm[idx]).collect())
                .collect(),
            other => panic!("expected Unresolved EqualCost tie, got {other:?}"),
        }
    };
    let base_tie_set = extract_tied_phys_groups(solve_placement(&sym_input).unwrap_err(), &[0, 1, 2]);
    assert_eq!(base_tie_set, BTreeSet::from([vec![0, 1], vec![1, 0]]));
    for perm in all_permutations(3) {
        let permuted = permute_placement_input(&sym_input, &perm);
        let tie_set_p = extract_tied_phys_groups(solve_placement(&permuted).unwrap_err(), &perm);
        assert_eq!(
            tie_set_p, base_tie_set,
            "EqualCost physical tie set changed under device permutation {perm:?}"
        );
    }
    for &c in &[1e-3, 0.125, 7.5, 1e3] {
        let scaled = scale_placement_time(&sym_input, c);
        let tie_set_c = extract_tied_phys_groups(solve_placement(&scaled).unwrap_err(), &[0, 1, 2]);
        assert_eq!(
            tie_set_c, base_tie_set,
            "EqualCost physical tie set changed under time-unit scale {c}"
        );
    }

    // 2. Speed-ordered group links ([fast, slow] per pair, matching PlacementInput::two_device):
    //    unique winning PlacementPlan must be bit-for-bit invariant under all 3! = 6 device
    //    permutations and all physical time-unit scales!
    let mut group_links = BTreeMap::new();
    // Device speeds: dev 1 (1800 GB/s) > dev 0 (900 GB/s) > dev 2 (600 GB/s).
    group_links.insert(vec![1, 0], fast_link.clone());
    group_links.insert(vec![1, 2], slow_link.clone());
    group_links.insert(vec![0, 2], slow_link.clone());
    group_links.insert(vec![1, 0, 2], slow_link);

    let base_dense_input = PlacementInput {
        devices,
        group_links,
        model: dense,
        target_kv_budget_bytes: 2 * GIB,
        workload: WorkloadPrior::weighted(0.8, 0.2, 512),
    };
    let base_plan = solve_placement(&base_dense_input).expect("dense 3-device placement solves");
    let base_phys_group: Vec<usize> = base_plan.active_devices.clone();
    let base_be = base_plan.break_even.compared().expect("calibrated break-even");

    // All 3! = 6 device list permutations must select the exact same physical devices and cuts!
    for perm in all_permutations(3) {
        let permuted = permute_placement_input(&base_dense_input, &perm);
        let plan_p = solve_placement(&permuted).expect("permuted placement must solve");
        let phys_group_p: Vec<usize> = plan_p.active_devices.iter().map(|&idx| perm[idx]).collect();
        assert_eq!(
            phys_group_p, base_phys_group,
            "winning physical device group changed under device permutation {perm:?}"
        );
        let mut norm_sublayers = plan_p.sublayers.clone();
        for res in &mut norm_sublayers.ffn.residency {
            res.device_index = perm[res.device_index];
        }
        assert_eq!(norm_sublayers, base_plan.sublayers);
        assert_eq!(plan_p.device_weight_bytes, base_plan.device_weight_bytes);
        assert_eq!(plan_p.device_kv_bytes, base_plan.device_kv_bytes);
        let be_p = plan_p.break_even.compared().unwrap();
        assert!(rel_close(
            be_p.multi_gpu_decode_seconds,
            base_be.multi_gpu_decode_seconds,
            1e-12
        ));
        assert!(rel_close(
            be_p.multi_gpu_prefill_seconds,
            base_be.multi_gpu_prefill_seconds,
            1e-12
        ));
    }

    // Exact physical time-unit scaling invariance across c in {1e-3, 0.125, 7.5, 1e3}.
    for &c in &[1e-3, 0.125, 7.5, 1e3] {
        let scaled = scale_placement_time(&base_dense_input, c);
        let plan_c = solve_placement(&scaled).expect("time-scaled placement must solve");
        assert_eq!(
            plan_c.active_devices, base_plan.active_devices,
            "placement active_devices flipped under time-unit scale {c}"
        );
        assert_eq!(plan_c.decode_active_devices, base_plan.decode_active_devices);
        assert_eq!(
            plan_c.prefill_active_devices,
            base_plan.prefill_active_devices
        );
        assert_eq!(plan_c.sublayers, base_plan.sublayers);
        assert_eq!(plan_c.expert_ownership, base_plan.expert_ownership);
        assert_eq!(plan_c.device_weight_bytes, base_plan.device_weight_bytes);
        let be_c = plan_c.break_even.compared().unwrap();
        assert!(rel_close(
            be_c.multi_gpu_decode_seconds,
            base_be.multi_gpu_decode_seconds * c,
            1e-12
        ));
        assert!(rel_close(
            be_c.multi_gpu_prefill_seconds,
            base_be.multi_gpu_prefill_seconds * c,
            1e-12
        ));
    }

    // --- Part B: Explicit prior sensitivity (zero hidden LOCALITY_EXPONENT or 50/50 fallback) ---
    let moe_model = small_moe_model(6, 2);
    let per_exp =
        moe_model.moe_routed_weight_layers() * moe_model.moe.as_ref().unwrap().expert_bytes;
    let mut moe_links = BTreeMap::new();
    moe_links.insert(vec![0, 1], fast_link);
    let unspecified_routing = PlacementInput {
        devices: vec![
            DeviceCapability::measured(1200e9, 400e12, 16 * MIB + 4 * per_exp, 2e-6),
            DeviceCapability::measured(600e9, 200e12, 16 * MIB + 4 * per_exp, 2e-6),
        ],
        group_links: moe_links,
        model: moe_model,
        target_kv_budget_bytes: MIB,
        workload: WorkloadPrior {
            routing: RoutingAssumption::Unspecified,
            mix: WorkloadMix::decode_only(),
            prefill_rows: 64,
        },
    };
    let err = solve_placement(&unspecified_routing).unwrap_err();
    match err {
        PlacementError::Unresolved { obligations } => {
            assert!(
                obligations
                    .iter()
                    .any(|o| matches!(o, PlacementObligation::RoutedWorkload { .. })),
                "MoE placement without RoutingScenario must emit RoutedWorkload obligation, got {obligations:?}"
            );
        }
        other => panic!("expected Unresolved RoutedWorkload obligation, got {other:?}"),
    }

    // Two singletons where Device 0 wins decode (higher BW, lower FLOPs) and Device 1 wins prefill
    // (lower BW, higher FLOPs): DominanceOverBothPhases MUST refuse (no hidden 50/50 blend),
    // while explicit decode_only() and prefill_only() cleanly pick Device 0 and Device 1!
    let split_phase_model = ModelGeometry::dense(4096, 11008, 8, 32, 16, 32_768, 0.5625, 256);
    let make_phase_input = |mix: WorkloadMix| PlacementInput {
        devices: vec![
            DeviceCapability::measured(2000e9, 100e12, 24 * GIB, 5e-6),
            DeviceCapability::measured(600e9, 800e12, 24 * GIB, 5e-6),
        ],
        group_links: BTreeMap::new(),
        model: split_phase_model.clone(),
        target_kv_budget_bytes: 2 * GIB,
        workload: WorkloadPrior {
            routing: RoutingAssumption::Unspecified,
            mix,
            prefill_rows: 1024,
        },
    };
    let dec_plan = solve_placement(&make_phase_input(WorkloadMix::decode_only())).unwrap();
    let pre_plan = solve_placement(&make_phase_input(WorkloadMix::prefill_only())).unwrap();
    assert_eq!(dec_plan.active_devices, vec![0]);
    assert_eq!(pre_plan.active_devices, vec![1]);

    let dom_err = solve_placement(&make_phase_input(WorkloadMix::DominanceOverBothPhases))
        .unwrap_err();
    match dom_err {
        PlacementError::Unresolved { obligations } => {
            assert!(
                obligations
                    .iter()
                    .any(|o| matches!(o, PlacementObligation::WorkloadMix { .. })),
                "conflicting decode/prefill optima must emit WorkloadMix obligation (no 50/50 fallback), got {obligations:?}"
            );
        }
        other => panic!("expected Unresolved WorkloadMix obligation, got {other:?}"),
    }
}
