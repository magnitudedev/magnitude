//! The cost model's interface: launch prices as main priced them call by
//! call, in each form, and the step model's two evaluations agreeing.

use crate::bank::{routed_padded_choices, routed_prompt_seconds};
use crate::compute::launch_terms;
use crate::*;
use seismic_measure::pricing::{self, Bytes, DepthLadder, Figures, Flops, Format, HistoryFigure, HistoryRead, Layout, PriceError, Pricing, Rates, RoutedSlabs, Storage, Work};

const BF16: Format = Format("bf16");
const Q4K: Format = Format("q4k");
const DENSE: Layout = Layout("dense");
const ROTATED: Layout = Layout("rotated_k4_uniform_v4");

/// `actual` is `expected` to a relative 1e-12: the same sums in another
/// order.
fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-12 * expected.abs().max(f64::MIN_POSITIVE), "{actual} against {expected}");
}

/// Rates of a GPU's order: bf16 at 300 GB/s, q4k at 200, upload at 20 and
/// host at 25; 20 and 10 TFLOP/s; a dense history ladder and a layout no
/// entry reads.
fn figures() -> Figures {
    let rates = Rates {
        activation: BF16,
        weights: Storage::ALL
            .iter()
            .flat_map(|&storage| {
                let scale = match storage {
                    Storage::Device => 1.,
                    Storage::Upload => 20. / 300.,
                    Storage::Host => 25. / 300.,
                };
                [(storage, BF16, 300e9 * scale), (storage, Q4K, 200e9 * scale)]
            })
            .collect(),
        flops: vec![(BF16, 20e12), (Q4K, 10e12)],
        history: vec![
            (DENSE, Ok(HistoryFigure { ladder: DepthLadder::new(1024, [(1024, 10e-6), (4096, 30e-6), (16384, 90e-6)]).unwrap(), slowdown: 1.5 })),
            (ROTATED, Err(PriceError::History("no native attention entry reads rotated history".into()))),
        ],
        launch: 5e-6,
        decode: Some(pricing::RowSlopeLine { fixed: 0., row: 1. / 20e12 }),
    };
    Figures { rates, composition: Ok(1.2), step_pipelined: 50e-6, step_round_trip: 150e-6 }
}

/// Launch counts of one launch below 4 rows and two from 4, of 8 decode
/// rows.
fn projection() -> Work {
    Work { weights: vec![Bytes { format: Q4K, bytes: 30_000_000 }], row_flops: vec![Flops { format: Q4K, flops: 60_000_000 }], row_bytes: 8192, ..Work::default() }
}

fn attention() -> Work {
    Work {
        history: Some(HistoryRead::dense(DENSE, 2048, 8192, None)),
        sequence_bytes: 4096,
        ..Work::default()
    }
}

fn routed() -> Work {
    Work {
        experts: Some(RoutedSlabs {
            experts: 128,
            selected: 8,
            slab_bytes: vec![Bytes { format: Q4K, bytes: 3_000_000 }],
            slab_flops: vec![Flops { format: Q4K, flops: 6_000_000 }],
        }),
        upload_row_bytes: 64,
        ..Work::default()
    }
}

/// A model's calls in decoder order: twelve layers of attention, a
/// projection and a routed call, the head's projection last.
fn calls() -> Vec<Work> {
    let mut calls = Vec::new();
    for _ in 0..12 {
        calls.extend([attention(), projection(), routed()]);
    }
    calls.push(projection());
    calls
}

/// `calls`' census.
fn census(calls: &[Work]) -> Census {
    let n = calls.len() as u64;
    let launches = Launches::for_classes(8, [3, 8, u64::MAX], move |class| {
        Ok(StepLaunches { total: if class == 8 { 2 * n } else { n }, routed: Default::default() })
    });
    Census::new(calls.iter().cloned().map(|work| (work, None)), 3, launches)
}

/// Main's launch price: every call in order, its own launches, summed and
/// composed.
fn main_launch(calls: &[Work], figures: &Figures, lookahead: bool, sequences: u64, rows: u64, depth: u32) -> f64 {
    let rates = &figures.rates;
    let sum = calls
        .iter()
        .map(|work| {
            let launches = if rows <= 8 { if rows < 4 { 1 } else { 2 } } else { 1 };
            pricing::call_seconds(work, rates, rows, sequences, depth).unwrap().total() + launches as f64 * rates.launch
        })
        .sum::<f64>();
    figures.composition.clone().unwrap() * sum + figures.step_seconds(lookahead) + 3. * figures.step_round_trip
}

/// A census's launches are main's call-by-call sums, kind by kind: at
/// decode rows, a verification's rows over fewer sequences, and a prefill
/// launch's beyond them.
#[test]
fn a_census_prices_its_launches_as_main_priced_them_call_by_call() {
    let (calls, figures) = (calls(), figures());
    let census = census(&calls);
    assert_eq!(census.kinds().len(), 3, "a layer's calls are three kinds and the head's projection one of them");
    let pricing = Pricing { figures: &figures, lookahead: true };
    for (sequences, rows, depth) in [(1, 1, 1), (1, 1, 3000), (4, 4, 9000), (2, 6, 100), (1, 512, 2000)] {
        let launch = launch_terms(&census, &pricing, sequences, rows, depth).unwrap();
        close(launch.total(), main_launch(&calls, &figures, true, sequences, rows, depth));
    }
    close(step_seconds(&census, &pricing, 4, 500).unwrap().total(), main_launch(&calls, &figures, true, 4, 4, 500));
    close(LaunchPrices::new(TargetCensus::Resident(census.clone()), figures.clone(), true).launch(300, 500).unwrap().resident, main_launch(&calls, &figures, true, 1, 300, 500));
    assert!(matches!(step_seconds(&census, &pricing, 9, 1), Err(PriceError::DecodeRows { rows: 9, decode_rows: 8 })));
}

/// A load's launches are main's in each form, a launch of rows as it runs
/// them (a decode step of a row a sequence, a prefill launch of one
/// sequence beyond the decode rows) at the exact depth, and none of no
/// rows; a load holding its experts whole decodes one form.
#[test]
fn a_loads_launches_are_mains_in_each_form() {
    let calls = calls();
    let streamed_calls = [calls.clone(), vec![projection(); 4]].concat();
    let figures = figures();
    let target = TargetCensus::banked(census(&calls), census(&streamed_calls));
    assert_eq!(target.censuses().len(), 2);
    let banked = LaunchPrices::new(target, figures.clone(), true);
    let main = |calls: &[Work], sequences, rows, depth| main_launch(calls, &figures, true, sequences, rows, depth);
    for (rows, sequences, depth) in [(1, 1, 100), (4, 4, 500), (300, 1, 500)] {
        let launch = banked.launch(rows, depth).unwrap();
        close(launch.resident, main(&calls, sequences, rows.into(), depth));
        close(launch.streamed, main(&streamed_calls, sequences, rows.into(), depth));
        assert_eq!(banked.launch(rows, depth), Ok(launch), "a launch priced again is what it priced");
    }
    assert_eq!(banked.launch(0, 100), Err(PriceError::DecodeRows { rows: 0, decode_rows: 8 }));
    let resident = LaunchPrices::new(TargetCensus::resident(census(&calls)), figures.clone(), true).launch(3, 700).unwrap();
    assert_eq!(resident.resident, resident.streamed);
    close(resident.resident, main(&calls, 3, 3, 700));
}

/// Main's routed prompt seconds, layer by layer, are the per-kind sum's.
#[test]
fn a_prompts_routed_seconds_are_main_per_layer_sum() {
    let rates = figures().rates;
    let expert = |bytes| (vec![Bytes { format: Q4K, bytes }], vec![Flops { format: Q4K, flops: 2 * bytes }]);
    let experts = [128u64, 128, 64, 128, 64];
    let kinds = RoutedKind::number(experts);
    let layers = kinds.iter().map(|&kind| {
        let (bytes, flops) = expert(if kind == RoutedKind(0) { 3_000_000 } else { 2_000_000 });
        (kind, bytes, flops)
    });
    let pass = ExpertPass::new(rates, layers.collect(), HostReads::Read).unwrap();
    let routed = PassLayers::of(&pass, experts, 8);
    assert_eq!(routed.len(), 2);
    let reads = |rows: u64| rows as f64 * 1e-6;
    let main = |pass_rows: u64, prompt: u64| {
        let one = |rows: u64| {
            experts
                .iter()
                .enumerate()
                .map(|(layer, &experts)| {
                    let active = pricing::expert_union(experts, 8, rows) / 2.;
                    2. * pass.seconds(layer, active, routed_padded_choices(experts, 8, rows) / 2.)
                })
                .sum::<f64>()
                + reads(rows)
        };
        (prompt / pass_rows) as f64 * one(pass_rows) + if !prompt.is_multiple_of(pass_rows) { one(prompt % pass_rows) } else { 0. }
    };
    for launches in [1, 2, 4] {
        close(routed_prompt_seconds(&pass, &routed, 2, 256, 10_000, launches, &reads), main(256 * launches, 10_000));
    }
}

#[test]
fn routed_tile_padding_follows_expert_counts() {
    // Deterministic occupancy covers both sides of a tile boundary.
    for rows in [0, 1, 15, 16, 17, 31, 32, 33, 1024] {
        let tile = crate::ROUTED_TILE_ROWS;
        assert_eq!(routed_padded_choices(4, 4, rows), (4 * rows.div_ceil(tile) * tile) as f64);
    }
    // Two experts, one pick. Exhaust every route string just over a tile,
    // and compare with the actual sum of per-expert rounded counts.
    let rows = crate::ROUTED_TILE_ROWS + 1;
    let routes = 1u64 << rows;
    let total = (0..routes).map(|choices| {
        let a = u64::from(choices.count_ones());
        let tile = crate::ROUTED_TILE_ROWS;
        (a.div_ceil(tile) + (rows - a).div_ceil(tile)) * tile
    }).sum::<u64>();
    close(routed_padded_choices(2, 1, rows), total as f64 / routes as f64);
}

/// The step model's run-length evaluation is its positional one over the
/// same layers, the queued case among them: host-tier layers whose hits
/// outlast their compute share, so each layer's file reads queue behind
/// the last's.
#[test]
fn a_run_by_run_step_is_the_layer_by_layer_step() {
    let read = ReadLine::new(4e-4, 1. / 2e9).unwrap();
    let tiered = ExpertLines::reference(ExpertLines::REFERENCE_RECORD);
    let unified = ExpertLines {
        host: HostLines::unified(
            expert_lines::ZERO_RECORD_LINE,
            std::num::NonZeroU64::new(2_000_000).unwrap(),
        ),
        ..tiered
    };
    let load = |tier, file| LayerLoad { routed: 64., rows: 1., tier, file, recall: 0. };
    let laid = [(&tiered, load(1, 2), 7), (&unified, load(0, 0), 3), (&unified, load(0, 3), 5), (&tiered, load(2, 0), 4), (&tiered, load(0, 1), 6)];
    let runs = laid.map(|(_, load, layers)| LayerRun { load, layers });
    let lines = laid.iter().flat_map(|&(lines, _, layers)| std::iter::repeat_n(*lines, layers)).collect::<Vec<_>>();
    let loads = runs.iter().flat_map(|run| std::iter::repeat_n(run.load, run.layers)).collect::<Vec<_>>();
    // 25 layers in 0.5 ms: 20 µs a layer against 62 hits of 5 µs each.
    for compute in [5e-4, 0.25] {
        let inputs = StepInputs { compute, head: 0., overlap: 1., read, sustained: read.seconds_per_byte(), ahead: ReadAhead::NONE, lines: &lines };
        let (positional, served, bytes, link) = inputs.one(&loads, &mut vec![0.; loads.len()]);
        let run_length = inputs.run([(&runs[..], 1)]);
        close(run_length.scheduled, positional);
        close(run_length.served, served);
        close(run_length.bytes, bytes);
        close(run_length.link, link);
    }
}

/// Qwen3.8-Flash-Next UD-Q4_K_XL's streamed decode pass on an M4 Pro, as
/// multi-front-cost.md derives it (§2, §3): its dense projections (q8,
/// 1.0625 bytes a weight, at 253.6 GB/s: their measured one-row time) and
/// readout (a 4-bit plane, 0.5625, at 240 GB/s), each at the decode row
/// line of `dense_output`'s measured slope; 48 routed layers of 512
/// experts choosing 10, each expert 3.09 MB at 249.2 GB/s (routed_output's
/// measured 4.0 µs a MB); every call one launch of 12.3 µs; and the rest of
/// the pass, whose rows cost nothing more, at what brings one row to its
/// measured 33.4 ms. The rows' other per-row work (≈ 0.28 ms a row,
/// unmeasured) is not priced.
mod front_pass {
    use super::*;

    const Q8: Format = Format("q8g32s");
    const Q4: Format = Format("q4_plane");
    const EXPERT: Format = Format("ud_q4_k_xl");

    fn figures() -> Figures {
        let formats = [(BF16, 250e9), (Q8, 253.6e9), (Q4, 240e9), (EXPERT, 249.2e9)];
        let rates = Rates {
            activation: BF16,
            weights: Storage::ALL.iter().flat_map(|&storage| formats.map(|(format, rate)| (storage, format, rate))).collect(),
            flops: formats.map(|(format, _)| (format, 20e12)).to_vec(),
            history: Vec::new(),
            launch: 12.3e-6,
            decode: Some(pricing::RowSlopeLine { fixed: 0.25e-12, row: 0.31e-12 }),
        };
        Figures { rates, composition: Ok(1.), step_pipelined: 0., step_round_trip: 0. }
    }

    /// A projection of `millions` million weights in `format` of
    /// `bytes` bytes a weight.
    fn projection(format: Format, millions: f64, bytes: f64) -> Work {
        let weights = (millions * 1e6) as u64;
        Work { weights: vec![Bytes { format, bytes: (weights as f64 * bytes) as u64 }], row_flops: vec![Flops { format, flops: 2 * weights }], ..Work::default() }
    }

    fn census() -> Census {
        let dense = [(36, 43.), (48, 15.8), (97, 3.35), (24, 17.), (97, 3.4)];
        let routed = Work {
            experts: Some(RoutedSlabs {
                experts: 512,
                selected: 10,
                slab_bytes: vec![Bytes { format: EXPERT, bytes: 3_090_000 }],
                slab_flops: vec![Flops { format: EXPERT, flops: 11_000_000 }],
            }),
            ..Work::default()
        };
        let rest = Work { weights: vec![Bytes { format: BF16, bytes: 1_881_150_000 }], ..Work::default() };
        let calls = dense
            .into_iter()
            .flat_map(|(calls, millions)| std::iter::repeat_n(projection(Q8, millions, 1.0625), calls))
            .chain([projection(Q4, 636., 0.5625), rest])
            .chain(std::iter::repeat_n(routed, 48))
            .collect::<Vec<_>>();
        let total = calls.len() as u64;
        let launches = Launches::for_classes(8, [u64::MAX], move |_| {
            Ok(StepLaunches { total, routed: Default::default() })
        });
        Census::new(calls.into_iter().map(|work| (work, None)), 0, launches)
    }

    fn prices() -> LaunchPrices {
        LaunchPrices::new(TargetCensus::banked(census(), census()), figures(), true)
    }

    /// Each pass of one request's exact row and 0..=7 front rows, in ms,
    /// in the streamed form, against `table`'s C(1..8) within 10%.
    fn within(routes: &FrontRoutes, table: [f64; 8]) {
        let prices = prices();
        for (ahead, expected) in table.into_iter().enumerate() {
            let fronted = u32::from(ahead > 0);
            let priced = prices.front(1, fronted, ahead as u32, 0, routes).unwrap().streamed * 1e3;
            assert!((priced / expected - 1.).abs() <= 0.10, "{ahead} front rows: {priced:.2} ms against {expected} ms");
        }
    }

    /// Code (§3: measured overlap by lag, the bank holding a third of the
    /// fresh picks) prices C(1..8) within 10% of the derived table, a pass
    /// of seven front rows about 15 ms over one of none.
    #[test]
    fn code_prices_its_derived_pass_at_every_depth() {
        let code = FrontRoutes::observed(vec![8.18, 7.16, 6.56, 6.09, 5.71, 5.37, 5.10, 4.85], 0.33).unwrap();
        within(&code, [33.4, 35.6, 37.5, 39.6, 41.9, 44.5, 47.5, 50.8]);
    }

    /// Prose at prose-continue's overlap and every pick held, and any text
    /// before its routes are measured (independent routing, every pick
    /// held), price the derived table's two ends.
    #[test]
    fn prose_and_unmeasured_routes_price_the_derived_ends() {
        let prose = FrontRoutes::observed(vec![3.10, 1.73, 1.33, 1.07, 0.91, 0.80, 0.71, 0.65], 1.).unwrap();
        within(&prose, [33.4, 35.5, 37.0, 38.5, 40.3, 42.5, 45.0, 47.9]);
        within(&FrontRoutes::default(), [33.4, 39.5, 45.7, 52.0, 58.6, 65.6, 73.0, 80.6]);
    }

    /// Held whole, a front row reads every fresh expert: the resident form
    /// prices code's pass as the unheld bank does.
    #[test]
    fn a_whole_bank_reads_every_fresh_expert() {
        let code = FrontRoutes::observed(vec![8.18, 7.16], 0.33).unwrap();
        let whole = FrontRoutes::observed(vec![8.18, 7.16], 1.).unwrap();
        let prices = prices();
        let (held, all) = (prices.front(1, 1, 2, 0, &code).unwrap(), prices.front(1, 1, 2, 0, &whole).unwrap());
        close(held.resident, all.streamed);
        close(held.resident, all.resident);
        assert!(held.streamed < held.resident);
    }

    /// At the code and prose operating points, on these prices: code's
    /// measured run (245.3 misses of 1 ms a step plain, 214.6 at seven
    /// rows, 115.5 unused a pass, about 16 a depth) runs none, its rows
    /// wasting more than they keep placed; with its waste cut to a tenth it
    /// runs seven; prose (1.3 misses) runs none.
    #[test]
    fn the_regime_prices_code_and_prose_at_their_operating_points() {
        let prices = prices();
        let passes = |routes: &FrontRoutes| (0..8).map(|ahead| prices.front(1, u32::from(ahead > 0), ahead, 0, routes).unwrap().streamed).collect::<Vec<_>>();
        let code = FrontRoutes::observed(vec![8.18, 7.16, 6.56, 6.09, 5.71, 5.37, 5.10, 4.85], 0.33).unwrap();
        let prose = FrontRoutes::observed(vec![3.10, 1.73, 1.33, 1.07, 0.91, 0.80, 0.71, 0.65], 1.).unwrap();
        let regime = |routes: &FrontRoutes, plain: f64, deepest: f64, unused: f64| {
            let resident = passes(routes);
            let wasted = (0..8)
                .map(|depth| {
                    LiveObservation::Observed(
                        NonNegativeF64::try_new(if depth == 0 { 0. } else { unused * 1e-3 }).unwrap(),
                    )
                })
                .collect();
            let needed = crate::NeededByForm::both((0..8).map(|k| crate::Needed::Executed(plain - (plain - deepest) * k as f64 / 7.)).collect());
            Regime {
                resident: resident.clone(),
                verify_resident: resident,
                needed,
                stand: LiveObservation::Observed(UnitRate::try_new(0.997).unwrap()),
                accepts: vec![StandObservation::UnobservedCarryPrior; 7],
                stall: StallObservation::Unobserved,
                front_stall: vec![StallObservation::Unobserved; 7],
                verify_stall: vec![StallObservation::Unobserved; 7],
                overhead: LiveObservation::unobserved(VerifyOverhead::ZERO),
                paths: vec![PathTerm {
                    seconds: 1e-3,
                    wasted: crate::Waste {
                        front: wasted,
                        verify: vec![LiveObservation::unobserved(NonNegativeF64::ZERO); 8],
                    },
                }],
                routes: crate::VerifyRoutes::default(),
            }
        };
        assert_eq!(regime(&code, 245.3, 214.6, 16.).depth(), 0);
        assert_eq!(regime(&code, 245.3, 214.6, 1.6).depth(), 7);
        assert_eq!(regime(&prose, 1.3, 1.3, 0.).depth(), 0);
    }
}

/// A path's records are its rate times a move's read plus demand queue wait
/// and its victim's release: 1 MiB moves at 100 µs latency and 2 GB/s
/// (524.3 µs a transfer) hold ⌈624.3/524.3⌉ = 2 in flight with no queue,
/// ⌈5624.3/524.3⌉ = 11 with a 5 ms hint-window queue, and a release of
/// 10 ms beside them makes ⌈10624.3/524.3⌉ = 21 free (never below `ahead`).
#[test]
fn a_paths_records_are_its_rate_times_a_moves_read_and_release() {
    let line = ReadLine::new(100e-6, 1. / 2e9).unwrap();
    assert_eq!(PathRecords::of(line, 1 << 20, 0., 10e-3), Some(PathRecords { ahead: 2, reserve: 21 }));
    assert_eq!(PathRecords::of(line, 1 << 20, 5e-3, 10e-3), Some(PathRecords { ahead: 11, reserve: 21 }));
    // When queue exceeds release, reserve is at least ahead so every in-flight
    // read ahead finds a free bank/tier record to land into.
    assert_eq!(PathRecords::of(line, 1 << 20, 10e-3, 2e-3), Some(PathRecords { ahead: 21, reserve: 21 }));
    assert_eq!(PathRecords::of(line, 1 << 20, 0., 20e-3).map(|paths| paths.reserve), Some(40));
    // Latency alone in flight: a free path's move holds its record once.
    assert_eq!(PathRecords::of(ReadLine::new(0., 1. / 2e9).unwrap(), 1 << 20, 0., 0.), Some(PathRecords { ahead: 1, reserve: 1 }));
    // A line without a bandwidth term gives no rate.
    assert_eq!(PathRecords::of(ReadLine::new(100e-6, 0.).unwrap(), 1 << 20, 0., 10e-3), None);
}

/// A victim waits, on the mean, half the step its moves' reads leave: a
/// 100 ms step reading 60 ms waits 20 ms; a step its reads fill, none; a
/// step reading nothing (every expert held), half of it.
#[test]
fn a_victims_release_is_half_the_step_its_reads_leave() {
    assert!((PathRecords::release(0.1, 0.06) - 0.02).abs() < 1e-15);
    assert_eq!(PathRecords::release(0.1, 0.1), 0.);
    assert_eq!(PathRecords::release(0.1, 0.12), 0.);
    assert_eq!(PathRecords::release(0.1, 0.), 0.05);
}

/// `BankPrices::step_seconds` credits the host tier when `HeldSlots { slots, host }`
/// is passed (unlike `HeldSlots::bank(slots)` which drops the host tier), and
/// `BankPrices::prompt_seconds` prices cold misses via `Pass::Group`
/// (`ExpertLines::group_stage`) without double-counting compute.
#[test]
fn bank_prices_step_accounts_for_host_tier_and_prompt_uses_group_stage() {
    let read = ReadLine::new(4e-4, 1. / 2e9).unwrap();
    let lines = ExpertLines::reference(ExpertLines::REFERENCE_RECORD);
    let experts = vec![32u64, 32];
    let layers = StreamedLayers::uniform_top_k(experts.clone(), 4, std::sync::Arc::from([lines, lines]));
    let pass = ExpertPass::new(
        figures().rates,
        vec![
            (RoutedKind(0), vec![Bytes { format: Q4K, bytes: ExpertLines::REFERENCE_RECORD }], vec![Flops { format: Q4K, flops: 2 * ExpertLines::REFERENCE_RECORD }]),
            (RoutedKind(0), vec![Bytes { format: Q4K, bytes: ExpertLines::REFERENCE_RECORD }], vec![Flops { format: Q4K, flops: 2 * ExpertLines::REFERENCE_RECORD }]),
        ],
        HostReads::Read,
    ).unwrap();
    let routed = PassLayers::of(&pass, experts, 4);
    let compute = FormSeconds { resident: 0.010, streamed: 0.012 };
    let rates = WorkloadRates::prior(0.012, 100., 512., 0.1);
    let prices = BankPrices::new(layers, pass, routed, 1, read, compute, rates, 256, 512, 8);

    // Host tier holds all 24 remaining experts (disjoint from the 8 in VRAM):
    // decode step is strictly faster with host tier credited than with
    // `HeldSlots::bank(8)` (file misses).
    let with_host = HeldSlots::tiered(8, 24);
    let without_host = HeldSlots::bank(8);
    assert!(
        prices.step_seconds(&with_host) < prices.step_seconds(&without_host),
        "host tier must reduce decode step time: {} vs {}",
        prices.step_seconds(&with_host),
        prices.step_seconds(&without_host)
    );

    // Prompt seconds at 2 launches (512 rows, 1 pass) equals routed compute
    // (the whole-bank prompt seconds) plus `Pass::Group` staging of the 24
    // host-tier misses per layer.
    let whole_prompt = prices.prompt_seconds(2, &HeldSlots::bank(32));
    let tiered_prompt = prices.prompt_seconds(2, &with_host);
    let expected_stage = 2. * lines.group_stage(&read, 24, 0);
    close(tiered_prompt - whole_prompt, expected_stage);
}

/// `BankPrices::resident_routed_prompt_seconds` prices the unwindowed resident
/// form (`windows = 1`, `launches = 1`, zero misses) rather than inheriting
/// `windows > 1` from a windowed streamed bank.
#[test]
fn resident_routed_prompt_seconds_ignores_streamed_bank_windows() {
    let read = ReadLine::new(4e-4, 1. / 2e9).unwrap();
    let lines = ExpertLines::reference(ExpertLines::REFERENCE_RECORD);
    let experts = vec![32u64, 32];
    let layers = StreamedLayers::uniform_top_k(experts.clone(), 4, std::sync::Arc::from([lines, lines]));
    let pass_spec = || {
        let mut rates = figures().rates;
        rates.launch = 1e-5;
        ExpertPass::new(
            rates,
            vec![
                (RoutedKind(0), vec![Bytes { format: Q4K, bytes: ExpertLines::REFERENCE_RECORD }], vec![Flops { format: Q4K, flops: 2 * ExpertLines::REFERENCE_RECORD }]),
                (RoutedKind(0), vec![Bytes { format: Q4K, bytes: ExpertLines::REFERENCE_RECORD }], vec![Flops { format: Q4K, flops: 2 * ExpertLines::REFERENCE_RECORD }]),
            ],
            HostReads::Read,
        ).unwrap()
    };
    let pass = pass_spec();
    let routed = PassLayers::of(&pass, experts, 4);
    let compute = FormSeconds { resident: 0.010, streamed: 0.012 };
    let rates = WorkloadRates::prior(0.012, 100., 512., 0.1);
    let windowed = BankPrices::new(layers, pass, routed, 4, read, compute, rates, 256, 512, 8);

    // Independently compute unwindowed resident routed seconds for 2 launches
    // of 256 rows across 2 layers (E=32, k=4, windows=1, zero misses).
    let ref_pass = pass_spec();
    let union = seismic_measure::pricing::expert_union(32, 4, 256);
    let padded = routed_padded_choices(32, 4, 256);
    let independent_resident = 2.0 * 2.0 * ref_pass.kind_seconds(RoutedKind(0), union, padded);

    let unwindowed = BankPrices::new(
        StreamedLayers::uniform_top_k(vec![32u64, 32], 4, std::sync::Arc::from([lines, lines])),
        pass_spec(),
        PassLayers::of(&pass_spec(), vec![32u64, 32], 4),
        1,
        read,
        compute,
        rates,
        256,
        512,
        8,
    );
    let resident_routed = windowed.resident_routed_prompt_seconds();
    close(resident_routed, independent_resident);
    close(resident_routed, unwindowed.resident_routed_prompt_seconds());
}

/// `StreamedLayers::path_records` scales `ahead` staging records with
/// `decode_rows` so multi-row verify bursts do not starve cross-layer hints,
/// while preserving `reserve` from the single-row release wait when it already
/// dominates `ahead`.
#[test]
fn path_records_scales_ahead_for_multi_row_verify_without_inflating_reserve() {
    let read = ReadLine::new(3e-4, 1. / 4.6e9).unwrap();
    let record_bytes = 1_800_000u64;
    let lines = ExpertLines::reference(record_bytes);
    let num_layers = 48usize;
    let layers = StreamedLayers::uniform_top_k(
        vec![512u64; num_layers],
        10,
        std::sync::Arc::from(vec![lines; num_layers]),
    );
    let compute = FormSeconds { resident: 0.032, streamed: 0.035 };
    let held = HeldSlots::bank(355);

    let saturation_bytes = 32 * 1024 * 1024u64;
    let single = layers.path_records(read, compute, record_bytes, &held, num_layers as u64, 1, saturation_bytes).unwrap();
    let verify = layers.path_records(read, compute, record_bytes, &held, num_layers as u64, 8, saturation_bytes).unwrap();

    let expected_knee = saturation_bytes.div_ceil(record_bytes);
    assert!(
        single.ahead >= expected_knee,
        "single-row decode must also size ahead >= volume storage saturation knee ({expected_knee}): single={single:?}"
    );
    assert!(
        verify.ahead >= expected_knee,
        "multi-row verify must size ahead >= volume storage saturation knee ({expected_knee}): verify={verify:?}"
    );
    assert!(
        verify.ahead >= single.ahead,
        "multi-row verify must size at least as many ahead staging records as M=1: verify={verify:?} single={single:?}"
    );
    assert!(
        verify.reserve >= verify.ahead,
        "reserve must always cover ahead: verify={verify:?}"
    );
    assert_eq!(
        verify.reserve,
        single.reserve.max(verify.ahead),
        "reserve should not inflate beyond max(single-row release, verify.ahead): verify={verify:?} single={single:?}"
    );
}

/// `PathRecords::release_load` scales victim release wait by the step's actual
/// move rate (`reads / step`) so high-hit-rate / compute-dominated steps never
/// inflate `reserve` past the step's actual miss count (e.g. M5 Pro DS4 at
/// `slots = 66` does not demand `reserve = 41` for a handful of misses).
#[test]
fn release_load_bounds_reserve_by_actual_step_misses() {
    assert_eq!(PathRecords::release_load(0.1, 0.0), 0.0);
    assert_eq!(PathRecords::release_load(0.1, 0.1), 0.0);
    assert_eq!(PathRecords::release_load(0.1, 0.12), 0.0);
    assert!((PathRecords::release_load(0.1, 0.05) - 0.025).abs() < 1e-15);
    assert!((PathRecords::release_load(0.065, 0.005) - (0.005 * 0.060 / 0.065)).abs() < 1e-15);

    // M5 Pro DS4-like regime: 40 layers, 384 experts, K=8, slots=66,
    // high compute (60 ms) and fast SSD (~4.5 GB/s, ~3.4 MB record -> 0.75 ms).
    // With the old full-rate `release = (step - reads)/2`, reserve blew up to
    // ~41 records; with `release_load`, reserve stays bounded by actual misses.
    let read = ReadLine::new(2e-4, 1. / 4.5e9).unwrap();
    let record_bytes = 3_400_000u64;
    let lines = ExpertLines::reference(record_bytes);
    let num_layers = 40usize;
    let layers = StreamedLayers::uniform_top_k(
        vec![384u64; num_layers],
        8,
        std::sync::Arc::from(vec![lines; num_layers]),
    );
    let compute = FormSeconds { resident: 0.060, streamed: 0.065 };
    let held = HeldSlots::bank(66);
    let saturation_bytes = 32 * 1024 * 1024u64;
    let single = layers.path_records(read, compute, record_bytes, &held, num_layers as u64, 1, saturation_bytes).unwrap();
    let verify = layers.path_records(read, compute, record_bytes, &held, num_layers as u64, 4, saturation_bytes).unwrap();
    // Old formula on compute=65ms, transfer=0.75ms gave reserve >= 40;
    // release_load keeps single.reserve strictly bounded by actual step misses.
    assert!(
        single.reserve < 25,
        "M5 Pro DS4-like single-row reserve must not inflate to ~41: single={single:?}"
    );
    assert!(
        verify.reserve == single.reserve.max(verify.ahead),
        "verify reserve must stay max(single.reserve, verify.ahead): verify={verify:?} single={single:?}"
    );
}

/// Widening a fitting pass reduces expert reads on both tiered and disk-backed banks.
#[test]
fn prompt_seconds_price_the_executable_device_pass() {
    use crate::expert_lines::{GpuLines, HostLines, PassLine};

    let device_bps = 168e9;
    let pcie_bps = 10e9;
    let nvfp4 = Format("nvfp4");
    let discrete_rates = Rates {
        activation: BF16,
        weights: vec![
            (Storage::Device, BF16, device_bps),
            (Storage::Host, BF16, pcie_bps),
            (Storage::Device, nvfp4, device_bps),
            (Storage::Host, nvfp4, pcie_bps),
        ],
        flops: vec![(BF16, 30e12), (nvfp4, 30e12)],
        history: Vec::new(),
        launch: 5e-6,
        decode: None,
    };

    // 1) Qwen4-35B-A3B NVFP4 on RTX 3050 6 GB (62 GB RAM -> full HostTier cover).
    let expert_bytes = 1_770_000u64;
    let expert_flops = 2 * 3 * 2048 * 512u64;
    let num_layers = 40usize;
    let pass = ExpertPass::new(
        discrete_rates.clone(),
        vec![
            (
                RoutedKind(0),
                vec![Bytes { format: nvfp4, bytes: expert_bytes }],
                vec![Flops { format: nvfp4, flops: expert_flops }],
            );
            num_layers
        ],
        HostReads::Read,
    ).unwrap();
    let link_pass = PassLine::of(expert_bytes as f64 / pcie_bps, expert_flops as f64 / 30e12).unwrap();
    let res_pass = PassLine::of(expert_bytes as f64 / device_bps, expert_flops as f64 / 30e12).unwrap();
    let gpu = GpuLines::new(link_pass, res_pass);
    let mem = Nanoseconds::try_from((expert_bytes as f64 / 40e9 * 1e9) as u32).unwrap();
    let host = HostLines::discrete(
        DiscreteHost::uncontended(
            CpuOffload::Disabled,
            mem,
            link_pass.weights,
            expert_lines::ZERO_FILE_LINE,
        ),
        std::num::NonZeroU64::new(expert_bytes).unwrap(),
    );
    let line = ExpertLines { gpu, host };
    let layers = StreamedLayers::uniform_top_k(
        vec![256u64; num_layers],
        8,
        std::sync::Arc::from(vec![line; num_layers]),
    );
    let routed = PassLayers::of(&pass, vec![256; num_layers], 8);
    let read = ReadLine::new(2e-4, 1.0 / 5e9).unwrap();
    let compute = FormSeconds { resident: 0.010, streamed: 0.012 };
    let workload = WorkloadRates::prior(0.012, 16_384.0, 16_384.0, 20.0);
    let prices = BankPrices::new(layers, pass, routed, 1, read, compute, workload, 512, 32_768, 1);

    let held = HeldSlots::tiered(33, 256);
    let pass8_device = prices.prompt_seconds(8, &held);
    let pass16_device = prices.prompt_seconds(16, &held);
    assert!(pass16_device < pass8_device, "{pass16_device} vs {pass8_device}");

    // A grouped pass stores its merged activations on device. Changing
    // the host activation bandwidth cannot change that work.
    let mut uma_rates = discrete_rates.clone();
    uma_rates.weights = vec![
        (Storage::Device, BF16, device_bps),
        (Storage::Host, BF16, device_bps),
        (Storage::Device, nvfp4, device_bps),
        (Storage::Host, nvfp4, pcie_bps),
    ];
    let uma_pass = ExpertPass::new(
        uma_rates,
        vec![
            (
                RoutedKind(0),
                vec![Bytes { format: nvfp4, bytes: expert_bytes }],
                vec![Flops { format: nvfp4, flops: expert_flops }],
            );
            num_layers
        ],
        HostReads::Read,
    ).unwrap();
    let uma_routed = PassLayers::of(&uma_pass, vec![256; num_layers], 8);
    let uma_layers = StreamedLayers::uniform_top_k(
        vec![256u64; num_layers],
        8,
        std::sync::Arc::from(vec![line; num_layers]),
    );
    let uma_prices = BankPrices::new(uma_layers, uma_pass, uma_routed, 1, read, compute, workload, 512, 32_768, 1);
    close(uma_prices.prompt_seconds(8, &held), pass8_device);

    // 384 experts, 10.6 MB each, 5 GB/s NVMe, 5,120 prompt rows.
    let big_bytes = 10_600_000u64;
    let big_flops = 2 * 3 * 4096 * 1536u64;
    let big_pass = ExpertPass::new(
        discrete_rates,
        vec![
            (
                RoutedKind(0),
                vec![Bytes { format: nvfp4, bytes: big_bytes }],
                vec![Flops { format: nvfp4, flops: big_flops }],
            );
            num_layers
        ],
        HostReads::Read,
    ).unwrap();
    let big_link = PassLine::of(big_bytes as f64 / pcie_bps, big_flops as f64 / 30e12).unwrap();
    let big_res = PassLine::of(big_bytes as f64 / device_bps, big_flops as f64 / 30e12).unwrap();
    let big_gpu = GpuLines::new(big_link, big_res);
    let big_mem = Nanoseconds::try_from((big_bytes as f64 / 40e9 * 1e9) as u32).unwrap();
    let big_host = HostLines::discrete(
        DiscreteHost::uncontended(
            CpuOffload::Disabled,
            big_mem,
            big_link.weights,
            expert_lines::ZERO_FILE_LINE,
        ),
        std::num::NonZeroU64::new(big_bytes).unwrap(),
    );
    let big_line = ExpertLines { gpu: big_gpu, host: big_host };
    let big_layers = StreamedLayers::uniform_top_k(
        vec![384u64; num_layers],
        8,
        std::sync::Arc::from(vec![big_line; num_layers]),
    );
    let big_routed = PassLayers::of(&big_pass, vec![384; num_layers], 8);
    let big_prices = BankPrices::new(big_layers, big_pass, big_routed, 1, read, compute, workload, 512, 5_120, 1);
    let big_held = HeldSlots::bank(32);
    let pass4 = big_prices.prompt_seconds(4, &big_held);
    let pass8 = big_prices.prompt_seconds(8, &big_held);
    assert!(pass8 < pass4, "NVMe-backed pass 8 ({pass8:.3}s) vs pass 4 ({pass4:.3}s)");
}

#[test]
fn depth_quotes_share_only_the_same_visible_history_in_one_row_class() {
    use std::sync::{Arc, Mutex};

    let lookups = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&lookups);
    let launches = Launches::for_workloads(
        4,
        [1, 4],
        HistoryDomain::ContextWindow { max_history: 128 },
        move |rows, depth| {
            seen.lock().unwrap().push((rows, depth));
            Ok(ClassQuote::Forecast(StepLaunches { total: 1, routed: Default::default() }))
        },
    );
    let unknown = launches.at(1).unwrap();
    let empty = launches.at_depth(1, HistoryDepth::At(0)).unwrap();
    assert!(!Arc::ptr_eq(&unknown, &empty));
    assert!(Arc::ptr_eq(&empty, &launches.at_depth(1, HistoryDepth::At(0)).unwrap()));
    let census = Census::new([(attention(), None)], 0, launches);
    let figures = figures();
    let pricing = Pricing { figures: &figures, lookahead: true };
    for (rows, depth) in [(1, 0), (1, 64), (2, 64), (3, 64), (4, 128), (2, 1_024)] {
        step_seconds(&census, &pricing, rows, depth).unwrap();
    }
    assert_eq!(
        *lookups.lock().unwrap(),
        vec![
            (1, HistoryDepth::Isolated),
            (1, HistoryDepth::At(0)),
            (1, HistoryDepth::At(64)),
            (4, HistoryDepth::At(64)),
            (4, HistoryDepth::At(128)),
        ]
    );

    let zero_window = Launches::for_workloads(
        1,
        [1],
        HistoryDomain::ContextWindow { max_history: 0 },
        |_, depth| {
            assert_eq!(depth, HistoryDepth::At(0));
            Ok(ClassQuote::Forecast(StepLaunches { total: 1, routed: Default::default() }))
        },
    );
    let empty = zero_window.at_depth(1, HistoryDepth::At(0)).unwrap();
    assert!(Arc::ptr_eq(&empty, &zero_window.at_depth(1, HistoryDepth::At(512)).unwrap()));
}

#[test]
fn selected_device_estimate_is_scoped_to_canonical_sequences_and_not_front_routes() {
    let offers = Launches::for_workloads(
        8,
        [4, 8, 16],
        HistoryDomain::ContextWindow { max_history: u32::MAX },
        |class, depth| {
            Ok(ClassQuote::Selected {
                estimate: std::sync::Arc::new(pricing::SelectedEstimate {
                    plan_id: "ordinary".into(),
                    target: seismic_topology::PhysicalIdentity::Host { machine: "fixture".into() },
                    precision_digest: [42; 32],
                    class_rows: class as u32,
                    history_tokens: depth
                        .tokens()
                        .into_iter()
                        .map(|tokens| (0, pricing::ObservedHistory::from(tokens)))
                        .collect(),
                    scan_visits: Default::default(),
                    launches: 1,
                    dram_bytes: 1_000_000,
                    l2_bytes: 0,
                    working_set_bytes: 0,
                    extrapolated_working_set: false,
                    critical_path_us: 200.,
                    capacity_us: 100.,
                    exchange_service_us: 0.,
                    wall_us: 200.,
                    unresolved: Vec::new(),
                }),
                routed: Default::default(),
            })
        },
    );
    let make_census = |launches| Census::new([(attention(), None), (routed(), None)], 0, launches);
    let selected = make_census(offers);
    let inventory = make_census(Launches::for_classes(8, [4, 8, 16], |_| {
        Ok(StepLaunches { total: 1, routed: Default::default() })
    }));
    let figures = figures();
    let pricing = Pricing { figures: &figures, lookahead: true };
    let price = |census: &Census, sequences, rows| launch_terms(census, &pricing, sequences, rows, 4096).unwrap();

    for (sequences, rows) in [(4, 4), (1, 16)] {
        let terms = price(&selected, sequences, rows);
        let quote = selected.quote(rows, 4096).unwrap();
        let ClassQuote::Selected { estimate, .. } = quote.as_ref() else { unreachable!() };
        let pricing::DevicePrice::Selected(actual) = &terms.device else { panic!("missing selected estimate") };
        assert!(std::sync::Arc::ptr_eq(estimate, actual));
        close(terms.total(), 200e-6 + figures.step_seconds(true));
        let mut no_forecast = figures.clone();
        no_forecast.composition = Err(PriceError::Composition("no call forecast".into()));
        no_forecast.rates.launch = 1.;
        let no_forecast = Pricing { figures: &no_forecast, lookahead: true };
        assert_eq!(launch_terms(&selected, &no_forecast, sequences, rows, 4096).unwrap(), terms);
    }
    for (sequences, rows) in [(1, 4), (2, 4), (2, 16)] {
        let terms = price(&selected, sequences, rows);
        assert!(matches!(terms.device, pricing::DevicePrice::Forecast { .. }));
        close(terms.total(), price(&inventory, sequences, rows).total());
    }
    assert!(price(&selected, 2, 4).total() > price(&selected, 1, 4).total());

    let missing = pricing::MissingServiceRates::DRAM;
    let unpriced = make_census(Launches::for_workloads(
        8,
        [4, 8, 16],
        HistoryDomain::Stateless,
        move |_, _| {
            Ok(ClassQuote::Unpriced {
                counts: StepLaunches { total: 1, routed: Default::default() },
                missing,
            })
        },
    ));
    assert_eq!(unpriced.launches(4).unwrap().launches(), 1);
    assert_eq!(launch_terms(&unpriced, &pricing, 4, 4, 4096), Err(PriceError::MissingRates(missing)));
    assert_eq!(price(&unpriced, 2, 4), price(&inventory, 2, 4));

    let prices = LaunchPrices::new(TargetCensus::banked(selected.clone(), selected), figures, true);
    let front = |fresh, held| {
        prices
            .front(
                1,
                1,
                3,
                4096,
                &FrontRoutes::observed(vec![fresh; 3], held).unwrap(),
            )
            .unwrap()
    };
    let absent = front(5., 0.);
    let held = front(5., 1.);
    assert!(absent.streamed < held.streamed);
    assert!(front(2., 1.).streamed < held.streamed);
    close(absent.resident, held.resident);
    close(held.resident, held.streamed);
}

#[test]
fn launch_price_prerequisite_preserves_explicit_inspection_failures() {
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = calls.clone();
    let offers = Launches::for_workloads(4, [1, 4], HistoryDomain::Stateless, move |_, _| {
        seen.fetch_add(1, Ordering::Relaxed);
        Err("no admissible provider".into())
    }).with_missing_launch_observation();
    let census = Census::new([(projection(), None)], 0, offers);
    let figures = figures();
    let pricing = Pricing { figures: &figures, lookahead: true };
    let price = || launch_terms(&census, &pricing, 1, 1, 100);
    assert_eq!(price(), Err(PriceError::Uninspected { missing: pricing::MissingServiceRates::LAUNCH }));
    assert!(matches!(launch_terms(&census, &pricing, 1, 8, 100), Err(PriceError::Launches(_))));
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    let failure = PriceError::Launches("no admissible provider".into());
    assert_eq!(census.launches(1).unwrap_err(), failure);
    assert_eq!(price(), Err(failure.clone()));
    // Off-class forecasts require actual launch inventory.
    assert_eq!(launch_terms(&census, &pricing, 2, 4, 100), Err(failure));
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

#[test]
fn composed_step_charges_selected_dispatches_once_and_shares_row_quotes() {
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

    let lookups = Arc::new(AtomicUsize::new(0));
    let seen = lookups.clone();
    let launches = Launches::for_classes(4, [1, 2, 4, 8], move |class| {
        seen.fetch_add(1, Ordering::Relaxed);
        match class {
            1 => Ok(StepLaunches { total: 1, routed: Default::default() }),
            2 => Err("unavailable for two rows".to_owned()),
            4 => Ok(StepLaunches { total: 3, routed: Default::default() }),
            8 => Ok(StepLaunches { total: 5, routed: Default::default() }),
            _ => unreachable!(),
        }
    });
    let census = Census::new([(projection(), None), (projection(), None)], 0, launches);
    let figures = figures();
    let pricing = Pricing { figures: &figures, lookahead: true };
    assert_eq!(lookups.load(Ordering::Relaxed), 0);
    for (rows, count) in [(1, 1), (3, 3), (4, 3)] {
        let step = launch_terms(&census, &pricing, rows, rows, 1).unwrap();
        let seismic_measure::pricing::DevicePrice::Forecast { calls, launches, dispatch_seconds, composition } = &step.device else {
            panic!("uncomposed calls must remain a forecast");
        };
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].multiplicity, 2);
        assert_eq!(*launches, count);
        close(*dispatch_seconds, count as f64 * figures.rates.launch);
        let per_call = calls[0].seconds;
        let work = per_call.bytes.max(per_call.compute) + per_call.fixed;
        close(step.total(), composition * (2.0 * work + *dispatch_seconds) + step.step);
    }
    assert_eq!(lookups.load(Ordering::Relaxed), 2);
    let clone = census.clone();
    assert!(matches!(clone.launches(2), Err(PriceError::Launches(_))));
    assert!(matches!(census.launches(2), Err(PriceError::Launches(_))));
    assert_eq!(lookups.load(Ordering::Relaxed), 3);
    assert!(matches!(clone.launches(0), Err(PriceError::DecodeRows { .. })));
    let prefill = launch_terms(&clone, &pricing, 1, 5, 1).unwrap();
    let seismic_measure::pricing::DevicePrice::Forecast { launches, dispatch_seconds, .. } = prefill.device else {
        panic!("prefill must remain a forecast");
    };
    assert_eq!(launches, 5);
    close(dispatch_seconds, 5.0 * figures.rates.launch);
    assert!(matches!(clone.launches(9), Err(PriceError::Launches(_))));
}

/// Every point in a holding box is a rival, including exact ties. Use
/// ordinary <= so a bound even one representable value too high fails.
#[test]
fn grouped_residency_bounds_cover_every_smaller_holding() {
    let bytes = ExpertLines::REFERENCE_RECORD;
    let read = ReadLine::new(4e-4, 1. / 2e8).unwrap();
    let line = ExpertLines::reference(bytes);
    let pass = |kind| (
        RoutedKind(kind),
        vec![Bytes { format: Q4K, bytes }],
        vec![Flops { format: Q4K, flops: 2 * bytes }],
    );
    for e in [4, 5] {
        let experts = vec![4, e];
        let mut other = line;
        if e == 5 {
            other.host = HostLines::unified(expert_lines::ZERO_RECORD_LINE, other.host.record_bytes);
        }
        let layers = StreamedLayers::uniform_top_k(experts.clone(), 2, std::sync::Arc::from([line, other]));
        let pass = ExpertPass::new(figures().rates, vec![pass(0), pass(1)], HostReads::Read).unwrap();
        let routed = PassLayers::of(&pass, experts, 2);
        let compute = FormSeconds { resident: 0.010, streamed: 0.012 };
        let rates = WorkloadRates::prior(0.012, 100., 512., 0.1);
        let prices = BankPrices::new(layers, pass, routed, 1, read, compute, rates, 3, 11, 2);
        let bounds = prices.residency_bounds(2);
        let mut checked = 0;
        let pairs = |n: usize| (0..=n).flat_map(move |v| (0..=n-v).map(move |h| (v,h)));
        for (a, b) in pairs(4) {
            for (c, d) in pairs(e as usize) {
                let held = HeldSlots::per_layer(vec![(a,b), (c,d)]);
                let step = prices.step_seconds(&held);
                let prompt = prices.prompt_seconds(2, &held);
                assert_eq!(bounds.step_quote(&held).to_bits(), step.to_bits());
                assert_eq!(bounds.prompt_quote(&held).to_bits(), prompt.to_bits());
                let covered = a+b == 4 && c+d == e as usize;
                if a < 4 || c < e as usize {
                    assert!(prices.streamed_lower_bound() <= step);
                }
                for v in a..=4 {
                    for w in c..=e as usize {
                        for host in [[b,d], [4,e as usize]] {
                            let upper = HeldSlots::per_layer(vec![(v,host[0]), (w,host[1])]);
                            assert!(bounds.step_seconds(&upper, false) <= step, "{upper:?} vs {held:?}");
                            assert!(bounds.prompt_seconds(&upper) <= prompt, "{upper:?} vs {held:?}");
                            if covered {
                                assert!(bounds.step_seconds(&upper, true) <= step);
                            }
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 2 * 55 * if e == 4 { 55 } else { 91 });
        let whole = HeldSlots::per_layer(vec![(4,0), (e as usize,0)]);
        assert_eq!(bounds.step_seconds(&whole, true), compute.resident);
        let empty = HeldSlots::per_layer(vec![(0,0), (0,0)]);
        assert!(bounds.prompt_seconds(&empty) > prices.prompt_seconds(2, &whole));
        assert!(bounds.step_seconds(&empty, false) > compute.streamed);
    }
}

/// Nine target groups of four layers apiece and a four-layer draft.
/// Unequal group capacities, variable coalescing and a partial final pass.
#[test]
fn grouped_residency_bounds_match_mixed_target_and_draft() {
    let mut layers = Vec::new();
    let mut lines = Vec::new();
    let mut kinds = Vec::new();
    for group in 0..10 {
        let draft = group == 9;
        let experts = if draft { 128 } else { 384 };
        let bytes = ExpertLines::REFERENCE_RECORD + 4096 * (group / 2);
        for _ in 0..4 {
            layers.push(StreamedLayer { experts, choices: 6, draft });
            lines.push(ExpertLines::reference(bytes));
            kinds.push((
                RoutedKind(group as u32),
                vec![Bytes { format: Q4K, bytes }],
                vec![Flops { format: Q4K, flops: 2 * bytes }],
            ));
        }
    }
    let pass = ExpertPass::new(figures().rates, kinds, HostReads::Read).unwrap();
    let routed = PassLayers::of(&pass, layers.iter().map(|l| l.experts), 6);
    let streamed = StreamedLayers::of_layers(crate::RoutingScenario::IndependentUniformTopK, layers.clone(), lines.into());
    let prices = BankPrices::new(
        streamed, pass, routed, 3, ReadLine::new(4e-4, 1. / 2e9).unwrap(),
        FormSeconds { resident: 0.010, streamed: 0.012 },
        WorkloadRates::prior(0.012, 100., 512., 0.1), 64, 513, 8,
    ).with_tier_transfer(TierTransfer::DiscreteDma(ReadLine::new(1e-5, 1. / 25e9).unwrap()));
    let bounds = prices.residency_bounds(4);
    for host in [0usize, 53, 384] {
        let held = HeldSlots::per_layer(layers.iter().enumerate().map(|(i, layer)| {
            let v = [49, 49, 23, 31, 0, 384, 128, 383, 150, 47][i / 4];
            (v, host.min(layer.experts as usize - v))
        }).collect());
        let step = prices.step_seconds(&held);
        let prompt = prices.prompt_seconds(4, &held);
        assert_eq!(step.to_bits(), bounds.step_quote(&held).to_bits());
        assert_eq!(prompt.to_bits(), bounds.prompt_quote(&held).to_bits());
        assert!(bounds.step_seconds(&held, host == 384) <= step);
        assert!(bounds.prompt_seconds(&held) <= prompt);
    }
}
