//! The controller over synthetic token streams, against every fixed width.
//!
//! A stream gives each position the true number of proposals a block drafted
//! there gets right, drawn from a per-depth curve that changes by segment.
//! Launch costs are a table. The controller and each fixed width decode the
//! same stream, so their total times compare directly.

use super::{DraftController, DraftLoad, DraftRegimeId, RoundChoice, RoundCosts, TargetRegimeId, TimedLaunch};
use crate::TargetTimingKey;
use magnitude_executor::{LaunchDuration, StreamedVerifyPrior, TokenId};
use std::{sync::Arc, time::Duration};

/// `duration`, measured with no cover read beside it.
fn settled(duration: Duration) -> Option<LaunchDuration> {
    Some(LaunchDuration::settled(duration))
}

const WIDEST: usize = 15;

/// How often a block is right through each depth, repeating a passage and
/// continuing one (Qwen 3.5 9B with its drafter, measured).
const PREDICTABLE: [f64; WIDEST] = [
    1.0, 1.0, 1.0, 0.99, 0.98, 0.97, 0.95, 0.90, 0.75, 0.65, 0.60, 0.50, 0.50, 0.30, 0.25,
];
const UNPREDICTABLE: [f64; WIDEST] = [
    0.58, 0.25, 0.07, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];
const PERFECT: [f64; WIDEST] = [1.0; WIDEST];

/// Launch milliseconds.
#[derive(Clone, Copy)]
struct Costs {
    draft: fn(usize) -> f64,
    verify: fn(usize) -> f64,
}

/// At 64k context (measured round times, split).
const LONG: Costs = Costs {
    draft: |generated| match generated {
        0 => 0.0,
        1 => 21.0,
        2..=3 => 21.7,
        4..=7 => 22.0,
        _ => 32.0,
    },
    verify: |rows| match rows {
        1 => 29.6,
        2 => 29.9,
        3..=4 => 39.3,
        5..=8 => 57.3,
        _ => 117.8,
    },
};

/// At 4k context (measured).
const SHORT: Costs = Costs {
    draft: |generated| match generated {
        0 => 0.0,
        1..=7 => 14.0,
        _ => 27.0,
    },
    verify: |rows| match rows {
        1 => 24.8,
        2 => 25.5,
        3..=4 => 31.7,
        5..=8 => 34.8,
        _ => 62.0,
    },
};

/// The 64k launches with a 16-row verification on the trend of the others.
const EVEN: Costs = Costs {
    draft: LONG.draft,
    verify: |rows| match rows {
        9.. => 93.0,
        rows => (LONG.verify)(rows),
    },
};

/// The drafter's confidence in a proposal, from a uniform draw and whether
/// the proposal is right.
type Confidence = fn(f64, bool) -> f32;

#[derive(Clone)]
struct Stream {
    /// Segment lengths in tokens with their curves.
    segments: Vec<(usize, [f64; WIDEST])>,
    seed: u64,
    confidence: Option<Confidence>,
}

impl Stream {
    fn of(segments: &[(usize, [f64; WIDEST])]) -> Self {
        Self {
            segments: segments.to_vec(),
            seed: 0x9e37_79b9_7f4a_7c15,
            confidence: None,
        }
    }

    /// This stream with a drafter that gives its confidence in each
    /// proposal.
    fn confident(self, confidence: Confidence) -> Self {
        Self {
            confidence: Some(confidence),
            ..self
        }
    }

    /// A uniform draw in [0, 1) for `position` and `salt`.
    fn draw(&self, position: usize, salt: u64) -> f64 {
        let mut state = self.seed ^ salt ^ (position as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        state ^= state >> 30;
        state = state.wrapping_mul(0x94d0_49bb_1331_11eb);
        state ^= state >> 31;
        (state >> 11) as f64 / (1u64 << 53) as f64
    }

    fn len(&self) -> usize {
        self.segments.iter().map(|(tokens, _)| tokens).sum()
    }

    fn token(position: usize) -> TokenId {
        TokenId(position as u32)
    }

    /// Proposals a block anchored at `position` gets right.
    fn right(&self, position: usize) -> usize {
        let mut start = 0;
        let curve = self
            .segments
            .iter()
            .find_map(|(tokens, curve)| {
                start += tokens;
                (position < start).then_some(curve)
            })
            .unwrap_or(&self.segments.last().unwrap().1);
        let draw = self.draw(position, 0);
        curve.iter().take_while(|right| draw < **right).count()
    }

    fn block(&self, position: usize, generated: usize) -> Vec<TokenId> {
        let right = self.right(position);
        (1..=generated)
            .map(|depth| {
                if depth <= right {
                    Self::token(position + depth)
                } else {
                    TokenId(u32::MAX - depth as u32)
                }
            })
            .collect()
    }

    /// The drafter's confidence in each proposal of the block anchored at
    /// `position`, when it gives one.
    fn confidence(&self, position: usize, generated: usize) -> Option<Vec<f32>> {
        let confidence = self.confidence?;
        let right = self.right(position);
        Some(
            (1..=generated)
                .map(|depth| confidence(self.draw(position, depth as u64), depth <= right))
                .collect(),
        )
    }
}

#[derive(Default)]
struct Run {
    milliseconds: f64,
    /// Each round's choice and the tokens it committed.
    rounds: Vec<(RoundChoice, usize)>,
}

impl Run {
    /// Rounds starting in `tokens`.
    fn within(
        &self,
        tokens: std::ops::Range<usize>,
    ) -> impl Iterator<Item = &(RoundChoice, usize)> + '_ {
        let mut position = 0;
        self.rounds.iter().filter(move |(_, committed)| {
            let inside = tokens.contains(&position);
            position += committed;
            inside
        })
    }

    /// The share of the rounds starting in `tokens` that verify `verified`.
    fn share(&self, verified: usize, tokens: std::ops::Range<usize>) -> f64 {
        let rounds = self.within(tokens.clone()).count();
        let verifying = self
            .within(tokens)
            .filter(|(choice, _)| choice.verified == verified)
            .count();
        verifying as f64 / rounds as f64
    }

    fn looks(&self) -> usize {
        self.rounds.iter().filter(|(choice, _)| choice.look).count()
    }

    /// Every round as `generated/verified/committed`, a look marked `*`.
    fn rounds(&self) -> String {
        self.rounds
            .iter()
            .map(|(choice, committed)| {
                format!(
                    "{}/{}/{}{}",
                    choice.generated,
                    choice.verified,
                    committed,
                    if choice.look { "*" } else { "" }
                )
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

const CONTEXT: usize = 60_000;

/// One request over `stream` under the controller, after a prompt of
/// `context` tokens.
fn adaptive_at(stream: &Stream, costs: Costs, load: &Arc<DraftLoad>, context: usize) -> Run {
    adaptive_on(stream, costs, load, context, |_| 1.0)
}

/// One request over `stream` on a machine whose launches in a round anchored
/// at context position `p` take `slowdown(p)` times their cost. The run's
/// time counts the launches' own costs, so it compares the controller's
/// choices alone.
fn adaptive_on(
    stream: &Stream,
    costs: Costs,
    load: &Arc<DraftLoad>,
    context: usize,
    slowdown: impl Fn(usize) -> f64,
) -> Run {
    let mut controller = DraftController::new(WIDEST, load.clone());
    let mut run = Run::default();
    let mut position = 0;
    while position < stream.len() {
        let slowdown = slowdown(context + position);
        let limit = (stream.len() - position - 1).min(WIDEST);
        let generated = controller.generate(limit, context + position, true);
        let mut verified = 0;
        if generated > 0 {
            let seconds = (costs.draft)(generated) / 1000.0;
            run.milliseconds += seconds * 1000.0;
            controller.timed(
                TimedLaunch::Draft,
                settled(Duration::from_secs_f64(seconds * slowdown)),
                1,
                generated + 1,
            );
            let block = stream.block(position, generated);
            let confidence = stream.confidence(position, generated);
            controller.drafted(generated, &block, confidence.as_deref());
            verified = controller.verify(limit);
        }
        let seconds = (costs.verify)(verified + 1) / 1000.0;
        run.milliseconds += seconds * 1000.0;
        controller.timed(
            TimedLaunch::Target,
            settled(Duration::from_secs_f64(seconds * slowdown)),
            1,
            verified + 1,
        );
        let accepted = stream.right(position).min(verified);
        let committed = (position + 1..=position + accepted + 1)
            .map(Stream::token)
            .collect::<Vec<_>>();
        controller.committed(&committed);
        run.rounds.push((controller.choice(), accepted + 1));
        position += accepted + 1;
    }
    run
}

fn adaptive(stream: &Stream, costs: Costs, load: &Arc<DraftLoad>) -> Run {
    adaptive_at(stream, costs, load, CONTEXT)
}

/// One request over `stream` at a fixed width, drafting its whole width or
/// nothing as a fixed budget does.
fn fixed(stream: &Stream, costs: Costs, width: usize) -> f64 {
    let mut milliseconds = 0.0;
    let mut position = 0;
    while position < stream.len() {
        let limit = stream.len() - position - 1;
        let width = if width <= limit { width } else { 0 };
        milliseconds += (costs.draft)(width) + (costs.verify)(width + 1);
        position += stream.right(position).min(width) + 1;
    }
    milliseconds
}

const FIXED: [usize; 5] = [0, 1, 3, 7, 15];

fn fastest_fixed(stream: &Stream, costs: Costs) -> (usize, f64) {
    FIXED
        .into_iter()
        .map(|width| (width, fixed(stream, costs, width)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
}

/// A load whose launches a request over `stream` has measured.
fn warmed(stream: &Stream, costs: Costs) -> Arc<DraftLoad> {
    let load = Arc::new(DraftLoad::default());
    adaptive(stream, costs, &load);
    load
}

/// `run` took at most `share` longer than the fastest fixed width over
/// `stream`, which is `width`.
#[track_caller]
fn within_of_fixed(run: &Run, stream: &Stream, costs: Costs, width: usize, share: f64) {
    let (fastest, milliseconds) = fastest_fixed(stream, costs);
    assert_eq!(fastest, width, "the fastest fixed width");
    assert!(
        run.milliseconds <= milliseconds * (1.0 + share),
        "adaptive {:.0} ms, fixed {width} {milliseconds:.0} ms ({:+.1}%), {} looks: {}",
        run.milliseconds,
        (run.milliseconds / milliseconds - 1.0) * 100.0,
        run.looks(),
        run.rounds()
    );
}

#[test]
fn steady_text_decodes_as_fast_as_its_best_fixed_width() {
    // Everything the controller spends on looks is its share of the time.
    for (curve, costs, width) in [
        (PREDICTABLE, LONG, 7),
        (UNPREDICTABLE, LONG, 0),
        (PREDICTABLE, SHORT, 7),
        (PERFECT, EVEN, 15),
        (PERFECT, LONG, 15),
    ] {
        let stream = Stream::of(&[(3_000, curve)]);
        let run = adaptive(&stream, costs, &warmed(&stream, costs));
        within_of_fixed(&run, &stream, costs, width, 0.02);
    }
}

#[test]
fn a_loads_first_request_pays_only_for_measuring_its_launches() {
    let stream = Stream::of(&[(2_000, PREDICTABLE)]);
    let run = adaptive(&stream, LONG, &Arc::new(DraftLoad::default()));
    assert_eq!(run.rounds[0].0.verified, WIDEST);
    within_of_fixed(&run, &stream, LONG, 7, 0.03);
}

/// The benchmark's shape: a short request at a short context, then one
/// 256-token request at a long one.
#[test]
fn a_short_request_at_a_new_context_stays_close_to_its_best_fixed_width() {
    let load = Arc::new(DraftLoad::default());
    adaptive_at(&Stream::of(&[(256, PREDICTABLE)]), SHORT, &load, 758);
    let stream = Stream::of(&[(256, PREDICTABLE)]);
    let run = adaptive(&stream, LONG, &load);
    within_of_fixed(&run, &stream, LONG, 7, 0.05);
}

#[test]
fn a_change_of_text_beats_every_fixed_width() {
    let stream = Stream::of(&[(700, PREDICTABLE), (500, UNPREDICTABLE), (700, PREDICTABLE)]);
    let load = warmed(&Stream::of(&[(500, PREDICTABLE)]), LONG);
    let run = adaptive(&stream, LONG, &load);
    for width in FIXED {
        let fixed = fixed(&stream, LONG, width);
        assert!(
            run.milliseconds < fixed,
            "adaptive {:.0} ms, fixed {width} {fixed:.0} ms",
            run.milliseconds
        );
    }
    // Each segment at its own best fixed width.
    let oracle = fixed(&Stream::of(&[(700, PREDICTABLE)]), LONG, 7) * 2.0
        + fixed(&Stream::of(&[(500, UNPREDICTABLE)]), LONG, 0);
    assert!(
        run.milliseconds <= oracle * 1.05,
        "adaptive {:.0} ms, oracle {oracle:.0} ms ({:+.1}%): {}",
        run.milliseconds,
        (run.milliseconds / oracle - 1.0) * 100.0,
        run.rounds()
    );
    // It follows the text: 7 while predictable, nothing while not, and 7
    // again, each within a few rounds of the change.
    assert!(run.share(7, 0..700) >= 0.9, "{}", run.rounds());
    assert!(run.share(7, 760..1_200) <= 0.05, "{}", run.rounds());
    assert!(run.share(7, 1_300..1_900) >= 0.9, "{}", run.rounds());
}

/// Predictable text broken by short stretches that are not.
#[test]
fn short_unpredictable_stretches_cost_little_more_than_they_must() {
    let segments = (0..10)
        .flat_map(|_| [(200, PREDICTABLE), (30, UNPREDICTABLE)])
        .collect::<Vec<_>>();
    let stream = Stream::of(&segments);
    let run = adaptive(
        &stream,
        LONG,
        &warmed(&Stream::of(&[(500, PREDICTABLE)]), LONG),
    );
    for width in FIXED {
        let fixed = fixed(&stream, LONG, width);
        assert!(
            run.milliseconds < fixed * 1.02,
            "adaptive {:.0} ms, fixed {width} {fixed:.0} ms ({:+.1}%): {}",
            run.milliseconds,
            (run.milliseconds / fixed - 1.0) * 100.0,
            run.rounds()
        );
    }
}

#[test]
fn text_that_becomes_perfect_is_verified_wider() {
    let stream = Stream::of(&[(1_000, PREDICTABLE), (2_000, PERFECT)]);
    let load = warmed(&Stream::of(&[(500, PREDICTABLE)]), EVEN);
    let run = adaptive(&stream, EVEN, &load);
    assert!(run.share(15, 1_500..2_980) >= 0.9, "{}", run.rounds());
}

/// At 4k context on a mixture-of-experts target whose every verified row
/// reads its own experts (Qwen3.6 35B-A3B with DFlash, measured to 4 rows).
const ROWS: Costs = Costs {
    draft: |generated| match generated {
        0 => 0.0,
        1..=3 => 4.9,
        4..=7 => 6.0,
        _ => 9.0,
    },
    verify: |rows| match rows {
        1 => 14.5,
        2 => 17.3,
        3..=4 => 23.1,
        5..=8 => 34.4,
        _ => 57.0,
    },
};

/// Mostly rejected proposals (the drafter's right proposals and wrong ones
/// told apart by confidence, with some overlap).
const REJECTED: [f64; WIDEST] = [
    0.55, 0.30, 0.15, 0.07, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

fn telling(draw: f64, right: bool) -> f32 {
    if right {
        (0.5 + 0.5 * draw) as f32
    } else {
        (0.6 * draw) as f32
    }
}

#[test]
fn a_round_verifies_only_the_proposals_its_drafters_confidence_makes_worth_their_rows() {
    let blind = Stream::of(&[(3_000, REJECTED)]);
    let confident = blind.clone().confident(telling);
    let without = adaptive(&blind, ROWS, &warmed(&blind, ROWS));
    let with = adaptive(&confident, ROWS, &warmed(&confident, ROWS));
    // The same tokens commit (each round commits the target's own), in
    // less time than without the confidences or at any fixed width.
    let (width, fixed) = fastest_fixed(&blind, ROWS);
    assert!(
        with.milliseconds < without.milliseconds * 0.97 && with.milliseconds < fixed * 0.97,
        "with confidence {:.0} ms, without {:.0} ms, fixed {width} {fixed:.0} ms: {}",
        with.milliseconds,
        without.milliseconds,
        with.rounds()
    );
    // Drafting rounds verify fewer of their proposals: the rest are in no
    // verification.
    let declining = with
        .rounds
        .iter()
        .filter(|(choice, _)| choice.generated > 0 && choice.verified < choice.generated)
        .count();
    assert!(declining * 4 >= with.rounds.len(), "{}", with.rounds());
}

#[test]
fn confidence_leaves_text_whose_proposals_are_all_right_verified_at_full_width() {
    let blind = Stream::of(&[(3_000, PERFECT)]);
    // Every proposal is right, whatever the drafter's confidence in it.
    let confident = blind.clone().confident(|draw, _| draw as f32);
    let without = adaptive(&blind, EVEN, &warmed(&blind, EVEN));
    let with = adaptive(&confident, EVEN, &warmed(&confident, EVEN));
    assert!(with.share(15, 0..2_980) >= 0.9, "{}", with.rounds());
    assert!(
        with.milliseconds <= without.milliseconds * 1.005,
        "with confidence {:.0} ms, without {:.0} ms: {}",
        with.milliseconds,
        without.milliseconds,
        with.rounds()
    );
}

/// A streamed load's launches, priced by what they take on it: a verified
/// row's cost is mostly its experts' reads, so rows cost far more than on a
/// resident load. Flash Next q4 at a 227-slot bank (M4 Max, replayed): plain
/// 28.0 ms, a 4-row verification 1.66 times that.
const STREAMED: Costs = Costs {
    draft: |generated| match generated {
        0 => 0.0,
        1 => 2.0,
        2..=3 => 4.5,
        4..=7 => 9.0,
        _ => 18.0,
    },
    verify: |rows| match rows {
        1 => 28.0,
        2 => 36.4,
        3..=4 => 46.5,
        5..=8 => 70.0,
        _ => 120.0,
    },
};

/// A streamed load whose rows cost more than drafting can earn: Qwen3.6
/// 35B-A3B q4 at a 6 GiB cap (M4 Pro, measured settled), a 4-row
/// verification 3.45 times a plain step.
const STARVED: Costs = Costs {
    draft: |generated| match generated {
        0 => 0.0,
        1..=3 => 5.1,
        4..=7 => 6.5,
        _ => 10.0,
    },
    verify: |rows| match rows {
        1 => 37.9,
        2 => 84.0,
        3..=4 => 130.6,
        5..=8 => 230.0,
        _ => 450.0,
    },
};

/// Flash Next's MTP head on prose that continues a passage (measured: 62.5%
/// of first proposals right, then 50% and 60% of those reaching the next).
const CONTINUED: [f64; WIDEST] = [
    0.625, 0.3125, 0.1875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// The verify rule prices a row by the launches measured on the load, so on
/// a streamed load it weighs a row by its reads: low-acceptance text drafts
/// where that pays, verifying only the proposals its head is confident in,
/// faster than plain decoding and than any fixed width.
#[test]
fn a_streamed_load_verifies_only_the_rows_worth_their_reads() {
    let blind = Stream::of(&[(3_000, CONTINUED)]);
    let confident = blind.clone().confident(telling);
    let without = adaptive(&blind, STREAMED, &warmed(&blind, STREAMED));
    let with = adaptive(&confident, STREAMED, &warmed(&confident, STREAMED));
    let plain = fixed(&blind, STREAMED, 0);
    let (width, best) = fastest_fixed(&blind, STREAMED);
    assert!(
        with.milliseconds < best * 0.97
            && with.milliseconds < without.milliseconds * 0.97
            && with.milliseconds < plain * 0.85,
        "with confidence {:.0} ms, without {:.0} ms, fixed {width} {best:.0} ms, plain {plain:.0} ms: {}",
        with.milliseconds,
        without.milliseconds,
        with.rounds()
    );
    let declining = with
        .rounds
        .iter()
        .filter(|(choice, _)| choice.generated > 0 && choice.verified < choice.generated)
        .count();
    assert!(declining * 4 >= with.rounds.len(), "{}", with.rounds());
}

/// Where a streamed row's reads cost more than its expected tokens at any
/// confidence, the rule verifies nothing and the load decodes plain, but for
/// its looks.
#[test]
fn a_streamed_load_whose_rows_cost_more_than_they_earn_decodes_plain() {
    let confident = Stream::of(&[(3_000, REJECTED)]).confident(telling);
    let run = adaptive(&confident, STARVED, &warmed(&confident, STARVED));
    let plain = fixed(&confident, STARVED, 0);
    assert!(
        run.milliseconds <= plain * 1.03,
        "adaptive {:.0} ms, plain {plain:.0} ms: {}",
        run.milliseconds,
        run.rounds()
    );
    assert!(run.share(0, 0..2_980) >= 0.9, "{}", run.rounds());
}

/// Flash Next q4's MTP head streamed at a 28 GB cap on an M4 Pro (served,
/// traced): a plain decode settles at 50 ms, a round drafting three and
/// verifying them takes about 147 ms.
const FLASH: Costs = Costs {
    draft: |generated| match generated {
        0 => 0.0,
        1 => 30.0,
        2..=3 => 45.0,
        4..=7 => 60.0,
        _ => 75.0,
    },
    verify: |rows| match rows {
        1 => 50.0,
        2 => 80.0,
        3..=4 => 102.0,
        5..=8 => 150.0,
        _ => 250.0,
    },
};

/// The same load with a plain decode as slow as on its cold expert bank, so
/// that drafting wins.
const FLASH_SLOW_PLAIN: Costs = Costs {
    draft: FLASH.draft,
    verify: |rows| if rows == 1 { 92.0 } else { (FLASH.verify)(rows) },
};

/// Served (Flash Next q4 MTP, prose-continue): the plain decode was measured
/// only right after prefill, on a cold expert bank (90-95 ms), at a shorter
/// context. The next request, at a new context class, priced its plain
/// decode by that and drafted every round at about 67 ms a token, while a
/// plain decode had settled at 50 ms: no round measured it again. That price
/// bounds the plain decode at the new class only as long as any price lasts;
/// past that a plain look measures it.
#[test]
fn a_plain_decode_measured_cold_is_measured_again_once_drafting_runs_on_its_price() {
    use super::{Durations, TargetCosts};
    let stream = Stream::of(&[(3_000, CONTINUED)]);
    let (width, plain) = fastest_fixed(&stream, FLASH);
    assert_eq!(width, 0, "plain decoding is the fastest");
    let load = Arc::new(DraftLoad::default());
    {
        let mut cold = TargetCosts::default();
        cold.insert_pure(1, Durations::settled(&[(1, 0.090), (2, 0.095), (3, 0.092)]));
        let mut state = load.lock();
        state
            .target_costs.insert((TargetRegimeId(None), (CONTEXT / 2).next_power_of_two(), 1), cold);
        state.rounds = 3;
    }
    let run = adaptive(&stream, FLASH, &load);
    // The cold price is re-probed once the look share of drafting rounds pays
    // for a plain probe; Page-Hinkley drift detection immediately drops the
    // cold samples and switches to plain decoding.
    const SWITCHED: usize = 160;
    let after = &run.rounds[SWITCHED..];
    let plain_rounds = after.iter().filter(|(choice, _)| choice.generated == 0).count();
    assert!(
        plain_rounds * 10 >= after.len() * 9,
        "plain from round {SWITCHED} on: {}",
        run.rounds()
    );
    assert!(
        run.milliseconds <= plain * 1.05,
        "adaptive {:.0} ms, plain {plain:.0} ms ({:+.1}%): {}",
        run.milliseconds,
        (run.milliseconds / plain - 1.0) * 100.0,
        run.rounds()
    );
}

/// Where drafting wins and the plain decode's cost holds, the plain decode
/// is taken again only to prove its price and once that price is stale, and
/// drafting goes on.
#[test]
fn drafting_that_wins_pays_only_for_its_looks_at_the_plain_decode() {
    let stream = Stream::of(&[(3_000, CONTINUED)]);
    let (width, best) = fastest_fixed(&stream, FLASH_SLOW_PLAIN);
    assert!(width > 0, "drafting pays");
    let run = adaptive(&stream, FLASH_SLOW_PLAIN, &warmed(&stream, FLASH_SLOW_PLAIN));
    let plain = run.rounds.iter().filter(|(choice, _)| choice.generated == 0).count();
    let looks = run
        .rounds
        .iter()
        .filter(|(choice, _)| choice.generated == 0 && choice.look)
        .count();
    assert!(looks > 0, "the plain decode is measured again: {}", run.rounds());
    assert!(plain * 10 <= run.rounds.len(), "drafting goes on: {}", run.rounds());
    assert!(
        run.milliseconds <= best * (1.0 + 2.0 * super::LOOK_SHARE),
        "adaptive {:.0} ms, fixed {width} {best:.0} ms ({:+.1}%): {}",
        run.milliseconds,
        (run.milliseconds / best - 1.0) * 100.0,
        run.rounds()
    );
}

#[test]
fn the_last_tokens_of_a_request_are_still_drafted() {
    let stream = Stream::of(&[(256, PERFECT)]);
    let run = adaptive(&stream, LONG, &warmed(&stream, LONG));
    let undrafted = run
        .rounds
        .iter()
        .filter(|(choice, _)| choice.generated == 0)
        .count();
    assert!(undrafted <= 2, "{}", run.rounds());
}

#[test]
fn a_launch_that_proves_slow_is_not_taken_again() {
    // A 16-row verification ten times the others: Round 1 observes a single
    // (`len == 1`) 600 ms sample. Full upfront reservation against the shared
    // 1% (`LOOK_SHARE`) budget guarantees no second 600 ms hit inside this
    // 3,000-token stream.
    let costs = Costs {
        draft: LONG.draft,
        verify: |rows| if rows > 8 { 600.0 } else { (LONG.verify)(rows) },
    };
    let stream = Stream::of(&[(3_000, PERFECT)]);
    let run = adaptive(&stream, costs, &Arc::new(DraftLoad::default()));
    let wide = run
        .rounds
        .iter()
        .filter(|(choice, _)| choice.verified == 15)
        .count();
    assert_eq!(wide, 1, "{}", run.rounds());
}

#[test]
fn a_launch_not_measured_here_costs_no_more_than_a_larger_one_proven_here() {
    use super::{Durations, RoundCosts};
    let load = DraftLoad::default();
    {
        let mut state = load.lock();
        // A held-up first duration of width 3 at a short context.
        state
            .draft_costs.entry((DraftRegimeId(None), 512, 1))
            .or_default()
            .insert(3, Durations::settled(&[(1, 0.0795)]));
        // Width 7 proven at the request's context.
        state
            .draft_costs.entry((DraftRegimeId(None), 4096, 1))
            .or_default()
            .insert(7, Durations::settled(&[(2, 0.0099), (3, 0.0099), (4, 0.0099)]));
    }
    let state = load.lock();
    let costs = RoundCosts::of(&state, 4096, 1, None);
    assert_eq!(costs.draft(3), 0.0099);
}

#[test]
fn a_launch_that_recorded_its_graph_prices_nothing() {
    let drafted = |duration: Option<Duration>| {
        let mut controller = DraftController::new(7, Arc::new(DraftLoad::default()));
        let generated = controller.generate(7, CONTEXT, true);
        assert!(generated > 0);
        controller.timed(TimedLaunch::Draft, duration.map(LaunchDuration::settled), 1, generated + 1);
        controller.measured().draft.contains_key(&generated)
    };
    // A drafter launch that recorded its graph measured that recording; one
    // that replayed it measured itself.
    assert!(!drafted(None));
    assert!(drafted(Some(Duration::from_millis(9))));
}

/// A round the expert bank's cover read beside prices its launches until a
/// launch with no cover read beside it shows the cover ended: then they are
/// unmeasured again, and the rounds measure them anew. (Regression: a
/// streamed load's first verifies, beside the reads filling its host tier,
/// cost 1-2 s against 60 ms settled, and the controller drafted nothing for
/// the rest of the answer.)
#[test]
fn launches_measured_beside_a_cover_price_only_until_it_ends() {
    let covering =
        |milliseconds| Some(LaunchDuration { duration: Duration::from_millis(milliseconds), covering: true });
    let mut controller = DraftController::new(7, Arc::new(DraftLoad::default()));
    let generated = controller.generate(7, CONTEXT, true);
    assert!(generated > 0);
    controller.timed(TimedLaunch::Draft, covering(40), 1, generated + 1);
    controller.drafted(generated, &vec![TokenId(1); generated], None);
    let verified = controller.verify(7);
    assert!(verified > 0, "an unscored load verifies what it drafts");
    controller.timed(TimedLaunch::Target, covering(2_000), 1, verified + 1);
    let measured = controller.measured();
    assert!(
        measured.draft.contains_key(&generated) && measured.pure_verify_seconds(verified + 1).is_some(),
        "the cover's round prices while it reads"
    );
    // A plain decode with no cover read beside it: the cover ended.
    assert_eq!(controller.generate(0, CONTEXT, true), 0);
    controller.timed(TimedLaunch::Target, settled(Duration::from_millis(60)), 1, 1);
    let measured = controller.measured();
    assert!(!measured.draft.contains_key(&generated), "the drafter's launch is unmeasured again");
    assert!(!measured.pure_verify_seconds(verified + 1).is_some(), "the verify is unmeasured again");
    assert!(measured.pure_verify_seconds(1).is_some(), "the settled decode prices");
}

#[test]
fn requests_sharing_a_launch_give_its_rows_to_the_proposals_most_often_right() {
    let load = Arc::new(DraftLoad::default());
    let stream = Stream::of(&[(64, PERFECT), (64, UNPREDICTABLE)]);
    // The launches two requests share, as rounds measured them.
    let mut measuring = DraftController::new(7, load.clone());
    for rows in [2, 4, 8, 16] {
        assert_eq!(measuring.generate(0, CONTEXT, true), 0);
        let seconds = (LONG.verify)(rows) / 1000.0;
        measuring.timed(
            TimedLaunch::Target,
            settled(Duration::from_secs_f64(seconds)),
            2,
            rows,
        );
    }
    // One request whose blocks have been right, one whose blocks have not.
    let outlook = |position: usize| {
        let mut controller = DraftController::new(7, Arc::new(DraftLoad::default()));
        for round in 0..4 {
            let anchor = position + 8 * round;
            controller.drafted(7, &stream.block(anchor, 7), None);
            let committed = (anchor + 1..=anchor + 8)
                .map(Stream::token)
                .collect::<Vec<_>>();
            controller.committed(&committed);
        }
        let mut controller = DraftController {
            load: load.clone(),
            ..controller
        };
        controller.generate(0, CONTEXT, true);
        controller.drafted(7, &stream.block(position + 32, 7), None);
        controller.outlook().unwrap()
    };
    let (right, wrong) = (outlook(0), outlook(64));
    // Eight rows: the two anchors and six of the proposals that are right.
    assert_eq!(
        super::share_rows(&[right.clone(), wrong.clone()], 16),
        Some(vec![7, 1])
    );
    assert_eq!(
        super::share_rows(&[wrong, right.clone()], 16),
        Some(vec![1, 7])
    );
    // Two requests alike share alike, in the class committing the most per
    // second: eight rows here, a 16-row launch costing over twice as much.
    assert_eq!(
        super::share_rows(&[right.clone(), right.clone()], 16),
        Some(vec![4, 4])
    );
    // One request decides for itself.
    assert_eq!(super::share_rows(&[right], 16), None);
}

#[test]
fn scoring_counts_what_a_full_verification_would_accept() {
    let stream = Stream::of(&[(400, PREDICTABLE), (400, UNPREDICTABLE)]);
    for position in (0..780).step_by(7) {
        let mut controller = DraftController::new(WIDEST, Arc::new(DraftLoad::default()));
        controller.drafted(WIDEST, &stream.block(position, WIDEST), None);
        let committed = (position + 1..=position + WIDEST + 1)
            .map(Stream::token)
            .collect::<Vec<_>>();
        // Committed a token at a time, as plain rounds would.
        for token in &committed {
            controller.committed(std::slice::from_ref(token));
        }
        let right = stream.right(position);
        let expected = (1..=WIDEST)
            .map(|depth| f64::from(u8::from(depth <= right)))
            .collect::<Vec<_>>();
        assert_eq!(controller.right(), expected);
    }
}

/// A chained head at 64k context (Gemma 4 E2B with its assistant, measured):
/// every proposal is another head pass, and every verified row another pass
/// of attention over the history.
const CHAINED: Costs = Costs {
    draft: |generated| 1.15 * generated as f64,
    verify: |rows| match rows {
        1 => 15.2,
        2 => 19.2,
        3..=4 => 27.1,
        5..=8 => 43.0,
        _ => 75.0,
    },
};

#[test]
fn a_chained_head_widens_again_when_the_text_turns_predictable() {
    // New prose, then a passage repeated: as one 256-token request ends.
    let stream = Stream::of(&[(400, UNPREDICTABLE), (400, PERFECT)]);
    let run = adaptive(&stream, CHAINED, &warmed(&stream, CHAINED));
    let narrow = run
        .within(400..800)
        .take_while(|(choice, _)| choice.verified < 3)
        .count();
    let rounds = run
        .within(400..800)
        .map(|(choice, committed)| {
            format!("{}/{}/{}", choice.generated, choice.verified, committed)
        })
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        narrow <= 16,
        "{narrow} rounds of perfect text before three proposals are verified: {rounds}"
    );
}

/// A CPU: the drafter's launch costs little next to the target's, whose
/// rows each cost a share of a plain decode, so drafting pays only on
/// predictable text.
const CPU: Costs = Costs {
    draft: |generated| if generated == 0 { 0.0 } else { 20.0 },
    verify: |rows| 50.0 + 10.0 * (rows - 1) as f64,
};

/// Drafting that measured slower stops, but never for good: the time set
/// aside for looks carries from request to request, so a load of short
/// requests, none long enough to earn a look by itself, still looks, and
/// drafts again once the text turns predictable.
#[test]
fn looks_carry_across_short_requests_so_drafting_that_stopped_can_resume() {
    let load = warmed(&Stream::of(&[(400, UNPREDICTABLE)]), CPU);
    let off = adaptive(&Stream::of(&[(30, UNPREDICTABLE)]), CPU, &load);
    assert!(
        off.rounds
            .iter()
            .filter(|(choice, _)| choice.generated > 0)
            .count()
            * 4
            <= off.rounds.len(),
        "drafting that doesn't pay is mostly off: {}",
        off.rounds()
    );
    let predictable = Stream::of(&[(30, PREDICTABLE)]);
    let resumed = (0..20)
        .map(|_| adaptive(&predictable, CPU, &load))
        .position(|run| {
            run.rounds
                .iter()
                .any(|(choice, _)| !choice.look && choice.verified > 0)
        });
    assert!(
        resumed.is_some(),
        "short requests over predictable text draft again"
    );
}

/// The CPU while another process holds most of it: every launch takes
/// longer, the drafter's most.
const CONTENDED_CPU: Costs = Costs {
    draft: |generated| if generated == 0 { 0.0 } else { 90.0 },
    verify: |rows| 110.0 + 40.0 * (rows - 1) as f64,
};

/// QA (linux-arch, round 3c): on a CPU shared with another long run,
/// drafting stopped after two requests and never came back. Launches that
/// stop being taken keep the cost they measured, so once the machine is free
/// again the plain decode got faster while the drafted rounds stayed priced
/// as on the busy machine, and no look was ever worth taking. Drafting that
/// stopped resumes when the text turns predictable on the freed machine.
#[test]
fn drafting_stopped_on_a_busy_cpu_resumes_once_it_is_free() {
    let load = warmed(&Stream::of(&[(400, UNPREDICTABLE)]), CONTENDED_CPU);
    let off = adaptive(&Stream::of(&[(60, UNPREDICTABLE)]), CONTENDED_CPU, &load);
    assert!(
        off.rounds
            .iter()
            .filter(|(choice, _)| choice.generated > 0)
            .count()
            * 4
            <= off.rounds.len(),
        "drafting that doesn't pay is mostly off: {}",
        off.rounds()
    );
    let predictable = Stream::of(&[(30, PREDICTABLE)]);
    let resumed = (0..20)
        .map(|_| adaptive(&predictable, CPU, &load))
        .position(|run| {
            run.rounds
                .iter()
                .any(|(choice, _)| !choice.look && choice.verified > 0)
        });
    assert!(
        resumed.is_some(),
        "short requests over predictable text on the freed CPU draft again"
    );
}

/// A mixture-of-experts target with about a billion active parameters on a
/// GPU (LFM2.5 8B-A1B with its DSpark drafter on an M4 Max, measured): every
/// verified row reaches more experts, so verification costs much more than
/// a plain decode, and a drafter launch costs half of one.
const SPARSE: Costs = Costs {
    draft: |generated| match generated {
        0 => 0.0,
        1 => 2.3,
        2..=3 => 2.6,
        4..=7 => 4.4,
        _ => 6.5,
    },
    verify: |rows| match rows {
        1 => 4.7,
        2 => 6.3,
        3..=4 => 9.0,
        5..=8 => 16.5,
        _ => 23.5,
    },
};

/// Its acceptance on reasoning prose (measured).
const PROSE: [f64; WIDEST] = [
    0.55, 0.30, 0.17, 0.13, 0.10, 0.07, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// QA (mac-r4-12): on a loaded M4 Max the drafter made decoding 25 % slower
/// than plain at 45 % acceptance. In a context class where only plain
/// decodes had been measured, one was held up by another process (traced:
/// 12.3 ms against 4.8 ms; 15 ms plain costs stuck for whole requests in
/// another run, here five times its cost); the verification
/// launches, first measured there afterwards, were not, so drafting looked
/// faster, the plain launch was no longer taken, and its cost stayed raised
/// for the rest of the request. A launch held up once moves no launch's
/// cost relative to another's, so drafting that does not pay stays off.
#[test]
fn a_launch_held_up_once_does_not_make_drafting_that_loses_look_faster() {
    let stream = Stream::of(&[(3_000, PROSE)]);
    let (width, plain) = fastest_fixed(&stream, SPARSE);
    assert_eq!(width, 0, "plain decoding is the fastest");
    // A load that measured its launches at a shorter context, then decodes
    // at a new class where a plain decode is held up once.
    let load = warmed(&Stream::of(&[(500, PROSE)]), SPARSE);
    let class = (4 * CONTEXT).next_power_of_two();
    let context = class - 50;
    let held_up = std::cell::Cell::new(false);
    let run = adaptive_on(&stream, SPARSE, &load, context, |position| {
        if position >= class + 20 && !held_up.replace(true) {
            5.0
        } else {
            1.0
        }
    });
    assert!(
        run.milliseconds <= plain * 1.02,
        "adaptive {:.0} ms, plain {plain:.0} ms ({:+.1}%): {}",
        run.milliseconds,
        (run.milliseconds / plain - 1.0) * 100.0,
        run.rounds()
    );
}

/// QA (mac-r4, Qwen3.5 4B with its DFlash drafter on a loaded M4 Max): a
/// width's drafter launch in a context class was held up by another process
/// (100 ms against 7 ms) on the only time it was measured there, and that
/// priced it for good: a width is measured again only when it is taken, and
/// a price that high is never taken, so drafting that pays stopped for the
/// rest of the load. A launch measured fewer times than its price needs costs
/// no more than the same launch proven over a shorter history, scaled by the
/// longer history, so it is taken, and measured, again.
#[test]
fn a_width_held_up_on_its_first_launch_is_taken_again() {
    let stream = Stream::of(&[(3_000, PREDICTABLE)]);
    assert_eq!(fastest_fixed(&stream, SHORT).0, 7, "drafting pays");
    let warm = warmed(&Stream::of(&[(500, PREDICTABLE)]), SHORT);
    let class = (4 * CONTEXT).next_power_of_two();
    for held in 0..12 {
        let load = Arc::new(DraftLoad {
            state: std::sync::Mutex::new(warm.lock().clone()),
        });
        let round = std::cell::Cell::new(0usize);
        let run = adaptive_on(&stream, SHORT, &load, class - 50, |position| {
            if position < class {
                return 1.0;
            }
            round.set(round.get() + 1);
            if round.get() == held + 1 { 15.0 } else { 1.0 }
        });
        within_of_fixed(&run, &stream, SHORT, 7, 0.05);
    }
}

/// A GPU on which a round that drafts nothing is a decode pipelined behind
/// its predecessor, so changing between drafting and not costs time beyond
/// either round's launches.
#[derive(Clone, Copy)]
struct Pipelined {
    costs: Costs,
    resume: f64,
    discard: f64,
    catch_up: fn(usize) -> f64,
    /// What publishing a target launch's feature adds to it, where it costs
    /// the step (a separate draft's fused taps): there a round drafting
    /// nothing publishes none, so drafting begins with a preparing round,
    /// the decode queued behind the choosing round, and no pairs are held to
    /// catch up.
    fused: Option<f64>,
}

/// How the controller sees a round that changes between drafting and not:
/// whole (the decode it discarded in its drafter's launch, the drafter's
/// catch-up as an entry of the round, the restarted decode in its target's
/// launch), or as round 4e's controller saw it, with no switch in any
/// launch (its executor charged the discarded decode and the catch-up to no
/// launch, and the restarted decode to a plain decode the median dropped).
#[derive(Clone, Copy, PartialEq)]
enum Reported {
    Whole,
    WithoutSwitch,
}

/// One request over `stream` on `machine`, drafting at most `widest`, under
/// the controller. The run's time is what the rounds took: a one-row target
/// launch is a decode pipelined behind its predecessor, a plain round after
/// a drafting one adds `resume` (nothing was queued behind it), and a
/// drafting round after a plain one adds `discard` (the decode queued behind
/// that round finishes before its drafter runs) and the drafter's catch-up
/// of the pairs held since.
fn pipelined(
    stream: &Stream,
    machine: Pipelined,
    widest: usize,
    load: &Arc<DraftLoad>,
    reported: Reported,
) -> Run {
    let mut controller = DraftController::new(widest, load.clone());
    let mut run = Run::default();
    let mut position = 0;
    let mut drafted_before = None;
    let mut held = 0;
    // The prompt's last feature anchors the first round.
    let mut anchored = true;
    let ms = |milliseconds: f64| Duration::from_secs_f64(milliseconds / 1000.0);
    while position < stream.len() {
        let limit = (stream.len() - position - 1).min(widest);
        let generated = controller.generate(limit, CONTEXT + position, anchored);
        let preparing = controller.preparing();
        let mut verified = 0;
        if generated > 0 {
            let mut draft = (machine.costs.draft)(generated);
            let mut entry = 0.0;
            if drafted_before == Some(false) {
                draft += machine.discard;
                entry = (machine.catch_up)(held);
            }
            run.milliseconds += draft + entry;
            match reported {
                Reported::Whole => {
                    if entry > 0.0 {
                        controller.timed(TimedLaunch::Entry, settled(ms(entry)), 1, held);
                    }
                    controller.timed(TimedLaunch::Draft, settled(ms(draft)), 1, generated + 1);
                }
                Reported::WithoutSwitch => {
                    let launch = (machine.costs.draft)(generated);
                    controller.timed(TimedLaunch::Draft, settled(ms(launch)), 1, generated + 1);
                }
            }
            held = 0;
            let block = stream.block(position, generated);
            controller.drafted(generated, &block, None);
            verified = controller.verify(limit);
        } else if machine.fused.is_none() {
            held = (held + 1).min(64);
        }
        let publishes = machine.fused.is_none() || generated > 0 || preparing;
        let launch = (machine.costs.verify)(verified + 1) + if publishes { machine.fused.unwrap_or(0.0) } else { 0.0 };
        let mut target = launch;
        if generated == 0 && !preparing && drafted_before == Some(true) {
            target += machine.resume;
        }
        run.milliseconds += target;
        if reported == Reported::WithoutSwitch {
            target = launch;
        }
        controller.timed(TimedLaunch::Target, settled(ms(target)), 1, verified + 1);
        drafted_before = Some(generated > 0 || preparing);
        anchored = machine.fused.is_none() || generated > 0 || preparing;
        let accepted = stream.right(position).min(verified);
        let committed = (position + 1..=position + accepted + 1)
            .map(Stream::token)
            .collect::<Vec<_>>();
        controller.committed(&committed);
        run.rounds.push((controller.choice(), accepted + 1));
        position += accepted + 1;
    }
    run
}

/// One request over `stream` on `machine` at a fixed width, drafting its
/// whole width or nothing as a fixed budget does. It switches only at the
/// request's last tokens, which this leaves out.
fn pipelined_fixed(stream: &Stream, machine: Pipelined, width: usize) -> f64 {
    let mut milliseconds = 0.0;
    let mut position = 0;
    while position < stream.len() {
        let limit = stream.len() - position - 1;
        let width = if width <= limit { width } else { 0 };
        let publishes = if width > 0 { machine.fused.unwrap_or(0.0) } else { 0.0 };
        milliseconds += (machine.costs.draft)(width) + (machine.costs.verify)(width + 1) + publishes;
        position += stream.right(position).min(width) + 1;
    }
    milliseconds
}

/// Qwen3.5 2B's chained heads on a Radeon PRO V710 under Vulkan (round 4e,
/// traced): each proposal is another head pass, a verification costs a
/// third more than the plain decode it replaces, and that decode is
/// pipelined. Switching costs as an M4 Max traced them.
const V710_HEADS: Pipelined = Pipelined {
    costs: Costs {
        draft: |generated| match generated {
            0 => 0.0,
            1 => 1.8,
            2..=3 => 4.7,
            4..=7 => 10.9,
            _ => 12.4,
        },
        verify: |rows| match rows {
            1 => 6.1,
            2 => 8.4,
            3..=4 => 10.9,
            5..=8 => 11.2,
            _ => 16.0,
        },
    },
    resume: 1.7,
    discard: 4.5,
    fused: None,
    catch_up: |held| {
        if held > 1 {
            0.6 + 0.02 * held as f64
        } else {
            0.0
        }
    },
};

/// The heads' acceptance on prose and on code (measured at width 1 on an M4
/// Max, deeper depths from the controller's scores there).
const HEADS_PROSE: [f64; WIDEST] = [
    0.64, 0.40, 0.24, 0.15, 0.09, 0.05, 0.03, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];
const HEADS_CODE: [f64; WIDEST] = [
    0.82, 0.64, 0.48, 0.36, 0.27, 0.20, 0.15, 0.11, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];
const HEADS: usize = 8;

/// Many texts of `segments`, as a benchmark sends them.
fn texts(segments: &[(usize, [f64; WIDEST])]) -> Vec<Stream> {
    (0..24u64)
        .map(|seed| Stream {
            segments: segments.to_vec(),
            seed: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x51,
            confidence: None,
        })
        .collect()
}

/// The milliseconds of `streams` on `machine`: each a request on a load of
/// its own after a warming request over the same kind of text under the
/// controller (`Some`), or at a fixed `width` (`None`).
fn served(streams: &[Stream], machine: Pipelined, reported: Option<Reported>, width: usize) -> f64 {
    streams
        .iter()
        .map(|stream| match reported {
            None => pipelined_fixed(stream, machine, width),
            Some(reported) => {
                let load = Arc::new(DraftLoad::default());
                let warming = Stream {
                    seed: !stream.seed,
                    ..stream.clone()
                };
                pipelined(&warming, machine, HEADS, &load, reported);
                pipelined(stream, machine, HEADS, &load, reported).milliseconds
            }
        })
        .sum::<f64>()
}

/// The fastest fixed width over `streams` on `machine`, with its time.
fn fastest_served(streams: &[Stream], machine: Pipelined) -> (usize, f64) {
    [0, 1, 3, 7, 8]
        .into_iter()
        .map(|width| (width, served(streams, machine, None, width)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
}

/// QA (linux-vulkan-13): with Qwen3.5 2B's heads on Vulkan, decoding with
/// them came out 3-5 % slower than plain on prose. The heads barely pay
/// there (a verification costs a third more than the pipelined decode it
/// replaces), and every change between drafting and not cost a discarded
/// decode and the drafter's catch-up, which no launch was charged with: a
/// round entering drafting looked as cheap as one continuing it, so the
/// controller kept changing on noise in its acceptance and paid for every
/// change. Charged to the round that switches, and priced into a round that
/// would, a switch is taken only where it pays.
#[test]
fn switching_between_drafting_and_plain_decoding_is_priced() {
    // Many texts, each a short request after a warming one, as a benchmark
    // sends them.
    let total = |streams: &[Stream], reported: Option<Reported>, width: usize| {
        served(streams, V710_HEADS, reported, width)
    };
    let texts = |segments: Vec<(usize, [f64; WIDEST])>| texts(&segments);
    let mixed = vec![
        (100, HEADS_CODE),
        (100, HEADS_PROSE),
        (100, HEADS_CODE),
        (100, HEADS_PROSE),
    ];
    for (segments, name, width) in [
        (vec![(400, HEADS_PROSE)], "prose", 0),
        (vec![(400, HEADS_CODE)], "code", 3),
        (mixed, "mixed", 1),
    ] {
        let streams = texts(segments);
        let (fastest, best) = fastest_served(&streams, V710_HEADS);
        assert_eq!(fastest, width, "the fastest fixed width on {name}");
        let plain = total(&streams, None, 0);
        let priced = total(&streams, Some(Reported::Whole), HEADS);
        let unpriced = total(&streams, Some(Reported::WithoutSwitch), HEADS);
        let report = format!(
            "{name}: fixed {width} {best:.0} ms, plain {plain:.0} ms, priced {priced:.0} ms ({:+.1}%), as round 4e saw it {unpriced:.0} ms ({:+.1}%)",
            (priced / best - 1.0) * 100.0,
            (unpriced / best - 1.0) * 100.0,
        );
        eprintln!("{report}");
        assert!(priced < unpriced, "{report}");
        assert!(
            name != "code" || priced < plain,
            "drafting that pays goes on: {report}"
        );
        assert!(
            width != 0 || priced <= best * 1.015,
            "within the looks of plain decoding: {report}"
        );
    }
}

/// A switch is measured apart from the launches of the round that makes it:
/// what entering drafting costs (the discarded decode and the catch-up) and
/// what leaving it costs (the restarted decode), while the launches keep
/// the prices of rounds that do not switch.
#[test]
fn a_switch_is_measured_apart_from_its_rounds_launches() {
    let load = Arc::new(DraftLoad::default());
    let segments = (0..6)
        .flat_map(|_| [(150, HEADS_CODE), (150, HEADS_PROSE)])
        .collect::<Vec<_>>();
    let run = pipelined(
        &Stream::of(&segments),
        V710_HEADS,
        HEADS,
        &load,
        Reported::Whole,
    );
    let switches = run
        .rounds
        .windows(2)
        .filter(|pair| (pair[0].0.generated > 0) != (pair[1].0.generated > 0))
        .count();
    assert!(switches >= 4, "the run switches: {}", run.rounds());
    let state = load.lock();
    let ctx = (CONTEXT + 1).next_power_of_two();
    let measured_target = &state.target_costs[&(TargetRegimeId(None), ctx, 1)];
    let measured_draft = &state.draft_costs[&(DraftRegimeId(None), ctx, 1)];
    let ms = |durations: &super::Durations| durations.cost() * 1000.0;
    let enter = ms(&measured_target.enter);
    let catch_up = (V710_HEADS.catch_up)(64);
    assert!(
        enter >= V710_HEADS.discard * 0.99 && enter <= (V710_HEADS.discard + catch_up) * 1.01,
        "entering costs the discarded decode and the catch-up: {enter} ms"
    );
    assert!((ms(&measured_target.leave) - V710_HEADS.resume).abs() < 0.01);
    assert!((ms(&measured_target.pure_verify(1).unwrap()) - (V710_HEADS.costs.verify)(1)).abs() < 0.01);
    // A catch-up's length varies with the pairs held, so a drafter launch
    // that pays for one is off by at most that variation. A launch first
    // measured in a switching round, before the switch had a price, keeps
    // that duration until it is measured again, so only launches measured
    // their full share of times are checked.
    for (generated, durations) in measured_draft
        .iter()
        .filter(|(_, durations)| durations.proven())
    {
        assert!(
            (ms(durations) - (V710_HEADS.costs.draft)(*generated)).abs() <= catch_up,
            "{generated} proposals: {} ms",
            ms(durations)
        );
    }
}

/// Qwen3.5 2B's chained heads on an M4 under Metal at 4k context (QA r4,
/// traced): each proposal is another head pass of 4.5 ms, a verification
/// costs little more than the plain decode it replaces, and entering
/// drafting waits for the queued decode it discards, about a plain decode.
const M4_HEADS: Pipelined = Pipelined {
    costs: Costs {
        draft: |generated| 4.5 * generated as f64,
        verify: |rows| match rows {
            1 => 14.6,
            2 => 15.5,
            3..=4 => 17.8,
            5..=8 => 18.0,
            _ => 29.7,
        },
    },
    resume: 0.8,
    discard: 13.5,
    catch_up: V710_HEADS.catch_up,
    fused: None,
};

/// A stretch the heads get wrong: a quoted table of numbers, say.
const HEADS_WRONG: [f64; WIDEST] = [
    0.15, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// QA r4 (Qwen3.5 2B with its heads on an M4 under Metal): decoding under
/// the controller was 5-15 % slower than at a fixed width of 1. Acceptance is
/// observed only while drafting, so after a stretch of wrong blocks stopped
/// drafting its estimates stayed where the stretch left them (0.14-0.7, the
/// first depth's real acceptance 0.82: rounds right after the plain stretches
/// accepted 0.90), and the load stayed plain until a look, which on this
/// machine costs a discarded decode, came. Every drafting round measured
/// only as it entered drafting also kept the discarded decode in its price.
/// An estimate not scored returns to the load's usual acceptance, so drafting
/// comes back once the stretch has passed.
#[test]
fn drafting_that_pays_comes_back_after_a_stretch_of_wrong_blocks() {
    let streams = texts(&[(100, HEADS_CODE), (30, HEADS_WRONG), (126, HEADS_CODE)]);
    let (width, best) = fastest_served(&streams, M4_HEADS);
    assert!(width > 0, "drafting pays");
    let plain = served(&streams, M4_HEADS, None, 0);
    let adaptive = served(&streams, M4_HEADS, Some(Reported::Whole), HEADS);
    let report = format!(
        "fixed {width} {best:.0} ms, plain {plain:.0} ms, adaptive {adaptive:.0} ms ({:+.1}%)",
        (adaptive / best - 1.0) * 100.0
    );
    eprintln!("{report}");
    assert!(adaptive <= best * 1.05, "{report}");
}

/// Text whose acceptance does not change still brings runs of wrong blocks:
/// two in a row at 0.82 come every thirty rounds. Over a few blocks the
/// current text's mean falls below what drafting needs, but those departures
/// are what the binomial noise of so few blocks gives, so the estimate stays
/// with the load's usual acceptance and drafting that pays goes on.
#[test]
fn runs_of_wrong_blocks_on_steady_text_do_not_stop_drafting() {
    for machine in [V710_HEADS, M4_HEADS] {
        let streams = texts(&[(400, HEADS_CODE)]);
        let (width, best) = fastest_served(&streams, machine);
        let adaptive = served(&streams, machine, Some(Reported::Whole), HEADS);
        let report = format!(
            "fixed {width} {best:.0} ms, adaptive {adaptive:.0} ms ({:+.1}%)",
            (adaptive / best - 1.0) * 100.0
        );
        eprintln!("{report}");
        assert!(adaptive <= best * 1.03, "{report}");
    }
}

/// Qwen3.6-35B-A3B q4 with its DFlash drafter on an M4 Pro, as measured:
/// a block draft of about 3.8 ms at any width, a verification of two rows
/// 2 ms over the 13.7 ms plain decode, and the fused taps 0.19 ms on any
/// launch publishing its feature. A preparing round is the decode queued
/// behind the round before, so entering drafting discards none (`discard`
/// goes unused).
const M4_DFLASH: Pipelined = Pipelined {
    costs: Costs {
        draft: |generated| if generated == 0 { 0.0 } else { 3.8 },
        verify: |rows| match rows {
            1 => 13.7,
            2 => 15.7,
            3..=4 => 17.5,
            5..=8 => 18.9,
            _ => 27.0,
        },
    },
    resume: 0.6,
    discard: 13.7,
    catch_up: |_| 0.0,
    fused: Some(0.19),
};

/// The DFlash drafter's acceptance on prose it cannot predict
/// (prose-continue, against a float32 reference: 14 of 32 at the first
/// depth).
const DFLASH_PROSE: [f64; WIDEST] = [
    0.44, 0.15, 0.05, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// A drafter whose feature costs the step publishes none from a round
/// drafting nothing, so on prose it barely predicts a load serves no slower
/// than plain decoding beyond its looks' share, and within the margin of
/// its best fixed width; one whose drafting pays prepares, drafts, and
/// goes on drafting. A preparing round pays the switch, measured as the
/// taps it publishes: it is the decode queued behind the round that chose
/// to draft, and discards nothing.
#[test]
fn a_fused_drafter_declining_decodes_at_the_plain_pace() {
    let prose = texts(&[(400, DFLASH_PROSE)]);
    let (width, best) = fastest_served(&prose, M4_DFLASH);
    let plain = served(&prose, M4_DFLASH, None, 0);
    let adaptive = served(&prose, M4_DFLASH, Some(Reported::Whole), HEADS);
    let report = format!(
        "plain {plain:.0} ms, fixed {width} {best:.0} ms, adaptive {adaptive:.0} ms ({:+.1}% on plain)",
        (adaptive / plain - 1.0) * 100.0
    );
    eprintln!("{report}");
    assert!(adaptive <= plain * (1.0 + 1.5 * super::LOOK_SHARE) && adaptive <= best * 1.05, "{report}");
    let code = texts(&[(400, HEADS_CODE)]);
    let (width, best) = fastest_served(&code, M4_DFLASH);
    assert!(width > 0, "drafting pays on code");
    let adaptive = served(&code, M4_DFLASH, Some(Reported::Whole), HEADS);
    assert!(adaptive <= best * 1.05, "adaptive {adaptive:.0} ms, fixed {width} {best:.0} ms");
    let load = Arc::new(DraftLoad::default());
    pipelined(&Stream::of(&[(150, HEADS_CODE), (150, DFLASH_PROSE), (150, HEADS_CODE)]), M4_DFLASH, HEADS, &load, Reported::Whole);
    let state = load.lock();
    let enter = state.target_costs[&(TargetRegimeId(None), (CONTEXT + 1).next_power_of_two(), 1)].enter.cost() * 1000.0;
    assert!((enter - 0.19).abs() < 0.01, "entering costs the taps alone: {enter} ms");
}

#[test]
fn concurrent_controllers_share_look_seconds_without_lost_updates_or_stale_overwrites() {
    let stream = Stream::of(&[(3_000, UNPREDICTABLE)]);
    let load = warmed(&stream, LONG);
    load.lock().look_seconds = 0.0;

    let mut first = DraftController::new(WIDEST, load.clone());
    let mut second = DraftController::new(WIDEST, load.clone());

    assert_eq!(first.generate(WIDEST, CONTEXT, true), 0);
    let after_first = load.lock().look_seconds;
    assert!(after_first > 0.0, "first controller accrues look time");

    assert_eq!(second.generate(WIDEST, CONTEXT, true), 0);
    let after_second = load.lock().look_seconds;
    assert!(
        (after_second - 2.0 * after_first).abs() < 1e-12,
        "second controller accrues on top of first ({after_second} vs 2 * {after_first})"
    );

    // A round with no wider look candidate (`limit == 0`) must not touch `look_seconds`.
    assert_eq!(first.generate(0, CONTEXT, true), 0);
    assert_eq!(
        load.lock().look_seconds,
        after_second,
        "a round without a look candidate leaves look_seconds untouched"
    );

    // Alternating both controllers accrues until one triggers the look and resets to 0.0.
    let mut triggered_by_first = None;
    for step in 0..500 {
        let is_first = step % 2 == 0;
        let controller = if is_first { &mut first } else { &mut second };
        let generated = controller.generate(WIDEST, CONTEXT, true);
        if generated > 0 {
            assert!(controller.choice().look);
            assert_eq!(load.lock().look_seconds, 0.0);
            triggered_by_first = Some(is_first);
            break;
        }
    }
    let triggered_by_first = triggered_by_first.expect("shared accrual triggers a look");

    // The peer controller must not overwrite the reset with any stale value.
    let peer = if triggered_by_first { &mut second } else { &mut first };
    assert_eq!(peer.generate(0, CONTEXT, true), 0);
    assert_eq!(load.lock().look_seconds, 0.0);
    assert_eq!(peer.generate(WIDEST, CONTEXT, true), 0);
    let after_reset = load.lock().look_seconds;
    assert!(
        (after_reset - after_first).abs() < 1e-12,
        "peer accrues from 0.0 after reset ({after_reset} vs {after_first})"
    );
}

#[test]
fn draft_load_costs_stays_bounded_across_many_context_and_sequence_buckets() {
    let load = Arc::new(DraftLoad::default());
    let mut controller = DraftController::new(8, load.clone());
    // Sweep 200 distinct (context_class, sequences) pairs across simulated sessions.
    for context_pow in 0..10u32 {
        let position = 1usize << context_pow;
        for sequences in 1..=20usize {
            let _ = controller.generate(0, position, true);
            controller.timed(
                TimedLaunch::Target,
                Some(LaunchDuration { duration: std::time::Duration::from_millis(10), covering: false }),
                sequences,
                sequences,
            );
            controller.committed(&[TokenId(0)]);
        }
    }
    let buckets = load.lock().target_costs.len();
    assert_eq!(
        buckets,
        super::MAX_COST_BUCKETS,
        "DraftLoad::target_costs should populate and cap at MAX_COST_BUCKETS ({})",
        super::MAX_COST_BUCKETS
    );
    // Most recently measured bucket is still retained.
    assert!(load.lock().target_costs.contains_key(&(TargetRegimeId(None), 1 << 9, 20)));
}

#[test]
fn streamed_verify_prior_avoids_blind_widest_first_probing_and_larger_clamp() {
    // Without a streamed prior, cold-start picks the widest width.
    let unbanked = Arc::new(DraftLoad::default());
    let mut plain_ctrl = DraftController::new(WIDEST, unbanked);
    assert_eq!(plain_ctrl.generate(WIDEST, CONTEXT, true), WIDEST);

    // Under a steep streamed verify prior (plain 50ms = 20 tok/s; k=1 120ms = 16.7 tok/s;
    // k=3 280ms = 14.3 tok/s; wider linearly extrapolated at +80ms/row), cold-start
    // chooses plain decode (0) rather than blindly probing WIDEST.
    let steep = Arc::new(DraftLoad::default());
    steep.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.050, 0.120, 0.200, 0.280],
        ..Default::default()
    }));
    let mut steep_ctrl = DraftController::new(WIDEST, steep.clone());
    assert_eq!(steep_ctrl.generate(WIDEST, CONTEXT, true), 0);

    // Linear extrapolation beyond the prior's table uses the last two points' slope.
    let ctx = CONTEXT.max(1).next_power_of_two();
    {
        let state = steep.lock();
        let costs = RoundCosts::of(&state, ctx, 1, None);
        assert!((costs.verify(1) - 0.050).abs() < 1e-12);
        assert!((costs.verify(4) - 0.280).abs() < 1e-12);
        // k = 7 => 0.280 + (7 - 3) * (0.280 - 0.200) = 0.600
        assert!((costs.verify(8) - 0.600).abs() < 1e-12);
    }

    // Once a width (rows = 8 at 70ms) is measured live, unmeasured widths
    // (rows = 4) anchor the prior's ratio to that live measurement
    // (`0.070 * 0.280 / 0.600`) instead of mixing raw cold prior scale (280ms)
    // against live durations (70ms).
    {
        let mut state = steep.lock();
        let bucket = state.target_costs.entry((TargetRegimeId(Some(1)), ctx, 1)).or_default();
        bucket.insert_pure(8, super::Durations::settled(&[(1, 0.070), (2, 0.070), (3, 0.070)]));
        state.rounds = 3;
    }
    {
        let state = steep.lock();
        let costs = RoundCosts::of(&state, ctx, 1, None);
        assert!((costs.verify(8) - 0.070).abs() < 1e-12, "proven width uses its measurement");
        let expected_4 = 0.070 * (0.280 / 0.600);
        assert!(
            (costs.verify(4) - expected_4).abs() < 1e-12,
            "unmeasured width anchors prior ratio to live measurement: {} vs {}",
            costs.verify(4),
            expected_4,
        );
    }

    // Under a moderate prior where k=1 (80ms -> 25 tok/s) beats plain (50ms -> 20 tok/s)
    // and deeper widths (k=2 200ms -> 15 tok/s), cold-start selects width 1, not WIDEST.
    let moderate = Arc::new(DraftLoad::default());
    moderate.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.050, 0.080, 0.200, 0.320],
        ..Default::default()
    }));
    let mut mod_ctrl = DraftController::new(WIDEST, moderate);
    assert_eq!(mod_ctrl.generate(WIDEST, CONTEXT, true), 1);
}

#[test]
fn observe_streamed_invalidates_target_costs_on_regime_epoch_change_preserving_draft() {
    use magnitude_cost_model::{
        Census, DraftCensus, DraftMethod, DraftWidthCensus, Kind, LaunchCounts, LaunchPrices,
        LayerCall, RoutedCall, RoutedKind, TargetCensus,
    };
    use seismic_measure::pricing::{Bytes, Figures, Flops, Format, Rates, Storage, Work};

    const BF16: Format = Format("bf16");

    let load = Arc::new(DraftLoad::default());
    let prior_e1 = StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.050, 0.100],
        ..Default::default()
    };
    load.observe_streamed(Some(prior_e1.clone()));

    let ctx_a = 1024usize;
    let ctx_b = 2048usize;
    {
        let mut state = load.lock();
        state
            .draft_costs.entry((DraftRegimeId(None), ctx_a, 1))
            .or_default()
            .insert(4, super::Durations::settled(&[(1, 0.240)]));
        let a = state.target_costs.entry((TargetRegimeId(Some(1)), ctx_a, 1)).or_default();
        a.insert_pure(2, super::Durations::settled(&[(1, 0.090)]));
        a.enter = super::Durations::settled(&[(1, 0.002)]);
        a.leave = super::Durations::settled(&[(1, 0.003)]);

        let b = state.target_costs.entry((TargetRegimeId(Some(1)), ctx_b, 1)).or_default();
        b.insert_pure(1, super::Durations::settled(&[(1, 0.045)]));
    }

    // Same regime leaves every measured duration untouched.
    load.observe_streamed(Some(prior_e1));
    {
        let state = load.lock();
        assert!(state.target_costs[&(TargetRegimeId(Some(1)), ctx_a, 1)].contains_pure(2));
        assert!(state.draft_costs[&(DraftRegimeId(None), ctx_a, 1)].contains_key(&4));
        assert!(state.target_costs[&(TargetRegimeId(Some(1)), ctx_a, 1)].enter.measured());
        assert!(state.target_costs[&(TargetRegimeId(Some(1)), ctx_a, 1)].leave.measured());
        assert!(state.target_costs.contains_key(&(TargetRegimeId(Some(1)), ctx_b, 1)));
    }

    // Target-only discontinuous knee/tier change (`vram_knee_rows: None -> Some(0)`)
    // invalidates prior-regime target_costs while preserving valid resident
    // drafter draft_costs.
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 2,
        verify_seconds: vec![0.080, 0.150],
        vram_knee_rows: Some(0),
        ..Default::default()
    }));
    {
        let state = load.lock();
        assert!(
            state.draft_costs[&(DraftRegimeId(None), ctx_a, 1)].contains_key(&4),
            "resident drafter draft_costs must survive target-only regime_epoch change"
        );
        assert!(
            state.target_costs.is_empty(),
            "prior-regime target costs must not survive shrink/degradation regime_epoch change"
        );
    }
    {
        let state = load.lock();
        let costs = RoundCosts::of(&state, ctx_a, 1, None);
        assert!(
            (costs.verify(2) - 0.150).abs() < 1e-12,
            "new regime prior takes effect immediately"
        );
        assert!(
            (costs.draft(4) - 0.240).abs() < 1e-12,
            "preserved resident draft cost stays live across target bank resize"
        );
    }

    // Conversely, when the drafter itself is banked/streamed (`is_draft_banked()`),
    // regime_epoch changes invalidate BOTH target_costs AND draft_costs.
    let rates = Rates {
        activation: BF16,
        weights: Storage::ALL
            .iter()
            .map(|&storage| (storage, BF16, 300e9))
            .collect(),
        flops: vec![(BF16, 60e12)],
        history: Vec::new(),
        launch: 5e-6,
        decode: None,
    };
    let figures = Figures {
        rates,
        composition: Ok(1.0),
        step_pipelined: 50e-6,
        step_round_trip: 200e-6,
    };
    let work = Work {
        weights: vec![Bytes { format: BF16, bytes: 1_000_000 }],
        row_flops: vec![Flops { format: BF16, flops: 2_000_000 }],
        ..Work::default()
    };
    let kind = Kind {
        work,
        launches: LaunchCounts::new(vec![Ok(1); 8]),
    };
    let target_census = Census::new(vec![(kind.clone(), None)], 0, 8);
    let banked_draft_census = Census::new(
        vec![(
            kind,
            Some(LayerCall::Routed(RoutedCall {
                kind: RoutedKind(0),
                layer: 0,
            })),
        )],
        0,
        8,
    );
    let banked_draft_prices = LaunchPrices::with_draft(
        TargetCensus::Resident(target_census),
        Some(DraftCensus {
            method: DraftMethod::Block,
            widths: vec![DraftWidthCensus {
                proposals: 4,
                rows_per_sequence: 5,
                census: banked_draft_census,
            }],
            max_proposals: 4,
            banked: false,
        }),
        figures,
        false,
    );
    assert!(banked_draft_prices.is_draft_banked());

    let banked_load = Arc::new(DraftLoad::default());
    banked_load.observe_launch_prices(Some(banked_draft_prices));
    banked_load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.050, 0.100],
        ..Default::default()
    }));
    {
        let mut state = banked_load.lock();
        state
            .draft_costs.entry((DraftRegimeId(Some(1)), ctx_a, 1))
            .or_default()
            .insert(4, super::Durations::settled(&[(1, 0.240)]));
        state
            .target_costs.entry((TargetRegimeId(Some(1)), ctx_a, 1))
            .or_default()
            .insert_pure(2, super::Durations::settled(&[(1, 0.090)]));
    }
    banked_load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 2,
        verify_seconds: vec![0.080, 0.150],
        vram_knee_rows: Some(0),
        ..Default::default()
    }));
    let state = banked_load.lock();
    assert!(
        state.draft_costs.is_empty(),
        "banked drafter draft_costs must be invalidated on shrink/degradation regime_epoch change"
    );
    assert!(
        state.target_costs.is_empty(),
        "target_costs must be invalidated on shrink/degradation regime_epoch change"
    );
}

#[test]
fn monotonic_bank_growth_carries_forward_target_costs_without_cold_plain_probe() {
    // Reproduces M5 Pro `21b688` b1 r01 (`V: 88 -> 96` bank growth bumping
    // `regime_epoch` 1 -> 2): carrying forward rescaled `target_costs` (and
    // preserving `draft_costs`) avoids wiping `outcomes` to `{}` and prevents
    // the 6 wasted `g=0/v=0/1` cold re-measurement passes.
    let load = Arc::new(DraftLoad::default());
    let prior_v88 = StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.120, 0.165, 0.210, 0.255, 0.300, 0.345, 0.390, 0.435],
        ..Default::default()
    };
    load.observe_streamed(Some(prior_v88));
    let tokens: Vec<TokenId> = (1..=7).map(TokenId).collect();
    {
        let mut state = load.lock();
        let draft_key = (DraftRegimeId(None), 4096, 1);
        let target_key = (TargetRegimeId(Some(1)), 4096, 1);
        let drafts = state.draft_costs.entry(draft_key).or_default();
        for g in 1..=7 {
            let s = 0.0025 * g as f64;
            drafts.insert(g, super::Durations::settled(&[(1, s), (2, s), (3, s)]));
        }
        let target = state.target_costs.entry(target_key).or_default();
        target.insert_pure(1, super::Durations::settled(&[(10, 0.115), (11, 0.125), (12, 0.120)]));
        target.insert_pure(6, super::Durations::settled(&[(10, 0.330), (11, 0.345), (12, 0.340)]));
        target.insert_pure(8, super::Durations::settled(&[(10, 0.420), (11, 0.440), (12, 0.430)]));
        state.rounds = 12;
    }
    let mut ctrl = DraftController::new(7, load.clone());
    for _ in 0..4 {
        ctrl.drafted(7, &tokens, None);
        ctrl.committed(&[
            TokenId(1),
            TokenId(2),
            TokenId(3),
            TokenId(4),
            TokenId(5),
            TokenId(6),
            TokenId(999),
        ]);
    }
    ctrl.accepted_run = 0;

    // Elastic bank grows `V: 88 -> 96` (~10% fewer misses): regime_epoch advances 1 -> 2.
    let prior_v96 = StreamedVerifyPrior {
        regime_epoch: 2,
        verify_seconds: vec![0.108, 0.148, 0.189, 0.229, 0.270, 0.310, 0.351, 0.391],
        ..Default::default()
    };
    load.observe_streamed(Some(prior_v96));

    {
        let state = load.lock();
        assert!(
            state.draft_costs[&(DraftRegimeId(None), 4096, 1)].contains_key(&7),
            "resident draft_costs must survive monotonic bank growth"
        );
        let carried = state
            .target_costs
            .get(&(TargetRegimeId(Some(2)), 4096, 1))
            .expect("target_costs must carry forward to regime_epoch 2 on monotonic growth");
        let p6 = carried.pure_verify(6).expect("comp=6 carried forward");
        assert!(
            p6.cost() < 0.340 && p6.cost() > 0.290,
            "carried comp=6 must rescale by next/prev prior ratio (~0.90x), got {}",
            p6.cost()
        );
    }

    // Subsequent rounds immediately after growth must stay wide (`v >= 5`)
    // with ZERO `g=0/v=0` cold re-measurement passes.
    for step in 0..6 {
        let g = ctrl.generate(7, 3868 + step * 6, true);
        assert!(
            g >= 5,
            "monotonic bank growth must not drop to g=0/v=0 cold re-measurement (step {step}, got g={g})"
        );
        ctrl.timed(TimedLaunch::Draft, settled(Duration::from_millis(15)), 1, g);
        ctrl.drafted(g, &tokens[..g], None);
        let v = ctrl.verify(g);
        assert!(
            v >= 5,
            "monotonic bank growth must keep wide verify width (step {step}, got v={v})"
        );
        ctrl.timed(TimedLaunch::Target, settled(Duration::from_millis(310)), 1, 1 + v);
        ctrl.committed(&[
            TokenId(1),
            TokenId(2),
            TokenId(3),
            TokenId(4),
            TokenId(5),
            TokenId(6),
            TokenId(999),
        ]);
    }
}

#[test]
fn smooth_kv_driven_bank_shrink_rescales_target_costs_conservatively_without_cold_storm() {
    // Reproduces long-context KV growth evicting 1-2 bank slots (`V: 96 -> 95`):
    // `next_prior > prev_prior` on the same VRAM knee must carry forward
    // `target_costs` scaled conservatively upward (`> 1.0`, zero optimism)
    // without wiping `outcomes` or triggering `g=0/v=0` cold storms, whereas a
    // discontinuous `vram_knee_rows` change still hard-resets `target_costs`.
    let load = Arc::new(DraftLoad::default());
    let prior_v96 = StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.108, 0.148, 0.189, 0.229, 0.270, 0.310, 0.351, 0.391],
        ..Default::default()
    };
    load.observe_streamed(Some(prior_v96));
    let tokens: Vec<TokenId> = (1..=7).map(TokenId).collect();
    {
        let mut state = load.lock();
        let draft_key = (DraftRegimeId(None), 16384, 1);
        let target_key = (TargetRegimeId(Some(1)), 16384, 1);
        let drafts = state.draft_costs.entry(draft_key).or_default();
        for g in 1..=7 {
            let s = 0.0025 * g as f64;
            drafts.insert(g, super::Durations::settled(&[(1, s), (2, s), (3, s)]));
        }
        let target = state.target_costs.entry(target_key).or_default();
        target.insert_pure(1, super::Durations::settled(&[(10, 0.105), (11, 0.112), (12, 0.108)]));
        target.insert_pure(6, super::Durations::settled(&[(10, 0.305), (11, 0.315), (12, 0.310)]));
        target.insert_pure(8, super::Durations::settled(&[(10, 0.385), (11, 0.395), (12, 0.390)]));
        state.rounds = 12;
    }
    let mut ctrl = DraftController::new(7, load.clone());
    for _ in 0..4 {
        ctrl.drafted(7, &tokens, None);
        ctrl.committed(&[
            TokenId(1),
            TokenId(2),
            TokenId(3),
            TokenId(4),
            TokenId(5),
            TokenId(6),
            TokenId(999),
        ]);
    }
    ctrl.accepted_run = 0;

    // Zero-observation `A -> B -> A` shrink/grow round-trip MUST restore every
    // eligible width price identically (zero drift) and preserve sample count & age.
    let prices_a_before: Vec<f64> = {
        let state = load.lock();
        let costs = RoundCosts::of(&state, 16384, 1, None);
        (1..=8).map(|r| costs.verify(r)).collect()
    };
    let prior_v95 = StreamedVerifyPrior {
        regime_epoch: 2,
        verify_seconds: vec![0.111, 0.152, 0.195, 0.236, 0.278, 0.320, 0.362, 0.403],
        ..Default::default()
    };
    load.observe_streamed(Some(prior_v95.clone()));
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 3,
        verify_seconds: vec![0.108, 0.148, 0.189, 0.229, 0.270, 0.310, 0.351, 0.391],
        ..Default::default()
    }));
    {
        let state = load.lock();
        let costs = RoundCosts::of(&state, 16384, 1, None);
        for (idx, &before) in prices_a_before.iter().enumerate() {
            let r = idx + 1;
            let after = costs.verify(r);
            assert!(
                (after - before).abs() < 1e-12,
                "zero-observation A->B->A round-trip must restore exact price for rows={r}: before={before}, after={after}"
            );
        }
        let carried = state
            .target_costs
            .get(&(TargetRegimeId(Some(3)), 16384, 1))
            .expect("target_costs carried through A->B->A");
        let p6 = carried.pure_verify(6).expect("comp=6 preserved");
        assert!(p6.proven() && p6.as_slice().len() == 3);
        assert_eq!(p6.as_slice()[2].round, 12, "sample age must stay intact");
    }

    // Smooth KV-driven 1-slot bank shrink (`V: 96 -> 95`, ~3% slower): regime_epoch 3 -> 4.
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 4,
        ..prior_v95
    }));

    {
        let state = load.lock();
        let carried = state
            .target_costs
            .get(&(TargetRegimeId(Some(4)), 16384, 1))
            .expect("smooth KV-driven shrink must carry forward target_costs to regime_epoch 4");
        let p6 = carried.pure_verify(6).expect("comp=6 carried forward");
        assert!(
            p6.cost() > 0.310 && p6.cost() < 0.330,
            "carried comp=6 must rescale conservatively upward (>1.0x), got {}",
            p6.cost()
        );
    }

    // Immediate decode after smooth shrink stays wide (`v >= 5`, ZERO `g=0/v=0` cold passes).
    for step in 0..4 {
        let g = ctrl.generate(7, 16000 + step * 6, true);
        assert!(g >= 5, "smooth KV shrink must not trigger g=0/v=0 cold storm (step {step}, got g={g})");
        ctrl.timed(TimedLaunch::Draft, settled(Duration::from_millis(15)), 1, g);
        ctrl.drafted(g, &tokens[..g], None);
        let v = ctrl.verify(g);
        assert!(v >= 5, "smooth KV shrink must keep wide verify width (step {step}, got v={v})");
        ctrl.timed(TimedLaunch::Target, settled(Duration::from_millis(320)), 1, 1 + v);
        ctrl.committed(&[
            TokenId(1),
            TokenId(2),
            TokenId(3),
            TokenId(4),
            TokenId(5),
            TokenId(6),
            TokenId(999),
        ]);
    }

    // Per-width VRAM knee crossing (`vram_knee_rows: None -> Some(4)`): below-knee
    // width `comp=1` stays on the same side and carries forward, while above-knee
    // widths (`comp=6, comp=8`) crossed the knee and MUST be pruned.
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 5,
        verify_seconds: vec![0.115, 0.160, 0.205, 0.250, 0.380, 0.450, 0.520, 0.590],
        vram_knee_rows: Some(4),
        ..Default::default()
    }));
    {
        let state = load.lock();
        let entry = state
            .target_costs
            .get(&(TargetRegimeId(Some(5)), 16384, 1))
            .expect("below-knee comp=1 must survive vram_knee_rows=Some(4)");
        assert!(entry.pure_verify(1).is_some(), "below-knee comp=1 must carry forward");
        assert!(entry.pure_verify(6).is_none(), "above-knee comp=6 must be pruned");
        assert!(entry.pure_verify(8).is_none(), "above-knee comp=8 must be pruned");
    }

    // Same `vram_knee_rows` (`Some(4)`) + changed `structural_epoch` (e.g.
    // link staging / policy / tier service-path switch in `horizon.rs`) MUST
    // hard-reset `target_costs` even when `verify_seconds[0]` changes smoothly,
    // while preserving resident `draft_costs`.
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 6,
        structural_epoch: 1,
        verify_seconds: vec![0.118, 0.164, 0.210, 0.256, 0.390, 0.460, 0.530, 0.600],
        vram_knee_rows: Some(4),
        ..Default::default()
    }));
    {
        let state = load.lock();
        assert!(
            state.target_costs.is_empty(),
            "same knee + different structural_epoch (service path change) must hard-reset target_costs"
        );
        assert!(
            !state.draft_costs.is_empty(),
            "resident draft_costs must survive target structural_epoch reset"
        );
    }
}

/// `LaunchPrices` supplies analytical priors for both unmeasured `D(g)` and
/// `V(v+1)` launches and `sigma_prior` for unscored depths; first live
/// observations via `Durations` and `DepthMeans` replace each prior cleanly.
#[test]
fn launch_prices_supplies_draft_and_verify_priors_replaced_on_first_observation() {
    use magnitude_cost_model::{
        Census, DraftCensus, DraftMethod, DraftWidthCensus, Kind, LaunchCounts,
        LaunchPrices, TargetCensus,
    };
    use seismic_measure::pricing::{Bytes, Figures, Flops, Format, Rates, Storage, Work};

    const BF16: Format = Format("bf16");
    const Q4K: Format = Format("q4k");

    let make_prices = |target_bytes: u64, draft_bytes: u64, method: DraftMethod| {
        let rates = Rates {
            activation: BF16,
            weights: Storage::ALL
                .iter()
                .flat_map(|&storage| [(storage, BF16, 300e9), (storage, Q4K, 300e9)])
                .collect(),
            flops: vec![(BF16, 60e12), (Q4K, 60e12)],
            history: Vec::new(),
            launch: 5e-6,
            decode: None,
        };
        let figures = Figures {
            rates,
            composition: Ok(1.0),
            step_pipelined: 50e-6,
            step_round_trip: 200e-6,
        };
        let census_of = |bytes: u64| {
            let launches = LaunchCounts::new((1..=8).map(|_| Ok(1)).collect());
            let work = Work {
                weights: vec![Bytes { format: Q4K, bytes }],
                row_flops: vec![Flops { format: Q4K, flops: bytes * 2 }],
                ..Work::default()
            };
            Census::new(vec![(Kind { work, launches }, None)], 0, 8)
        };
        let target = TargetCensus::Resident(census_of(target_bytes));
        let draft_c = census_of(draft_bytes);
        let draft = DraftCensus {
            method,
            widths: vec![
                DraftWidthCensus { proposals: 1, rows_per_sequence: 2, census: draft_c.clone() },
                DraftWidthCensus { proposals: 3, rows_per_sequence: 4, census: draft_c.clone() },
                DraftWidthCensus { proposals: 7, rows_per_sequence: 8, census: draft_c },
            ],
            max_proposals: 7,
            banked: false,
        };
        LaunchPrices::with_draft(target, Some(draft), figures, true)
    };

    // 1. Expensive drafter vs small target: LaunchPrices prior avoids drafting immediately.
    let expensive_load = Arc::new(DraftLoad::default());
    expensive_load.observe_launch_prices(Some(make_prices(
        100_000_000,
        1_000_000_000,
        DraftMethod::Block,
    )));
    let mut expensive_ctrl = DraftController::new(7, expensive_load);
    assert_eq!(
        expensive_ctrl.generate(7, 1024, true),
        0,
        "LaunchPrices prior should choose plain decode when drafting does not pay"
    );

    // 2. Fast drafter vs large target: LaunchPrices supplies D(g), V(v+1), and sigma_prior;
    //    live measurements replace each prior on first observation.
    let fast_prices = make_prices(9_000_000_000, 900_000_000, DraftMethod::Block);
    let expected_d7 = fast_prices.draft_seconds(1, 7, 1024).unwrap().unwrap();
    let expected_v8 = fast_prices.verify_seconds(1, 8, 1024).unwrap().resident;
    let expected_plain = fast_prices.plain_seconds(1, 1024).unwrap().resident;

    let fast_load = Arc::new(DraftLoad::default());
    fast_load.observe_launch_prices(Some(fast_prices));
    let mut ctrl = DraftController::new(7, fast_load.clone());

    // Unscored depths stay optimistic (1.0) so high-acceptance workloads explore deeper widths
    // rather than getting trapped at shallow widths by a pessimistic offline prior.
    let prior_right = ctrl.right();
    assert!((prior_right[0] - 1.0).abs() < 1e-12);
    assert!((prior_right[1] - 1.0).abs() < 1e-12);

    // Unmeasured launches return LaunchPrices priors directly.
    {
        let state = fast_load.lock();
        let costs = RoundCosts::of(&state, 1024, 1, None);
        assert!((costs.draft(7) - expected_d7).abs() < 1e-12);
        assert!((costs.verify(8) - expected_v8).abs() < 1e-12);
        assert!((costs.verify(1) - expected_plain).abs() < 1e-12);
    }

    // First round chooses drafting width 7.
    let generated = ctrl.generate(7, 1024, true);
    assert_eq!(generated, 7);

    // Record live draft and verify observations: live Durations replace priors immediately.
    ctrl.timed(TimedLaunch::Draft, Some(LaunchDuration::settled(std::time::Duration::from_millis(11))), 1, 7);
    ctrl.drafted(
        7,
        &[
            TokenId(10),
            TokenId(20),
            TokenId(30),
            TokenId(40),
            TokenId(50),
            TokenId(60),
            TokenId(70),
        ],
        None,
    );
    let verified = ctrl.verify(7);
    assert_eq!(verified, 7);
    ctrl.timed(TimedLaunch::Target, Some(LaunchDuration::settled(std::time::Duration::from_millis(42))), 1, 8);
    ctrl.committed(&[TokenId(10), TokenId(99)]); // depth 1 right, depths 2..=7 wrong

    // Live observations replaced both D(7), V(8), and DepthMeans[0..7].
    {
        let state = fast_load.lock();
        let costs = RoundCosts::of(&state, 1024, 1, None);
        assert!((costs.draft(7) - 0.011).abs() < 1e-12);
        assert!((costs.verify(8) - 0.042).abs() < 1e-12);
        // Unmeasured width 3 still uses LaunchPrices prior.
        assert!(costs.draft(3) > 0.0);
    }
    let live_right = ctrl.right();
    assert!((live_right[0] - 1.0).abs() < 1e-12);
    assert!((live_right[1] - 0.0).abs() < 1e-12);
}

/// On cold start for a banked MoE target without a `StreamedVerifyPrior`
/// (`verify_prior == None`), `RoundCosts::verify(1)` filters out `is_banked()`
/// `LaunchPrices` and falls back to `0.0`. `RoundCosts::draft(g)` must match
/// that gate so a non-zero analytical `draft(g)` prior is not pitted against
/// `0.0` `verify(1)` (which would make `round(0, 0) = 1e-9` beat every
/// `round(g, v)` and collapse `draft_n` to `0`).
#[test]
fn cold_start_banked_moe_without_verify_prior_does_not_pit_draft_prior_against_zero_verify() {
    use magnitude_cost_model::{
        Census, DraftCensus, DraftMethod, DraftWidthCensus, Kind, LaunchCounts,
        LaunchPrices, TargetCensus,
    };
    use seismic_measure::pricing::{Bytes, Figures, Flops, Format, Rates, Storage, Work};

    const BF16: Format = Format("bf16");
    const Q4K: Format = Format("q4k");

    let rates = Rates {
        activation: BF16,
        weights: Storage::ALL
            .iter()
            .flat_map(|&storage| [(storage, BF16, 300e9), (storage, Q4K, 300e9)])
            .collect(),
        flops: vec![(BF16, 60e12), (Q4K, 60e12)],
        history: Vec::new(),
        launch: 5e-6,
        decode: None,
    };
    let figures = Figures {
        rates,
        composition: Ok(1.0),
        step_pipelined: 50e-6,
        step_round_trip: 200e-6,
    };
    let census_of = |bytes: u64| {
        let launches = LaunchCounts::new((1..=8).map(|_| Ok(1)).collect());
        let work = Work {
            weights: vec![Bytes { format: Q4K, bytes }],
            row_flops: vec![Flops { format: Q4K, flops: bytes * 2 }],
            ..Work::default()
        };
        Census::new(vec![(Kind { work, launches }, None)], 0, 8)
    };
    let target = TargetCensus::Banked {
        resident: census_of(9_000_000_000),
        streamed: census_of(2_000_000_000),
    };
    let draft_c = census_of(900_000_000);
    let draft = DraftCensus {
        method: DraftMethod::Block,
        widths: vec![
            DraftWidthCensus { proposals: 1, rows_per_sequence: 2, census: draft_c.clone() },
            DraftWidthCensus { proposals: 3, rows_per_sequence: 4, census: draft_c.clone() },
            DraftWidthCensus { proposals: 7, rows_per_sequence: 8, census: draft_c },
        ],
        max_proposals: 7,
        banked: false,
    };
    let banked_prices = LaunchPrices::with_draft(target, Some(draft), figures, true);
    assert!(banked_prices.is_banked());

    let load = Arc::new(DraftLoad::default());
    load.observe_launch_prices(Some(banked_prices));
    let is_streamed = {
        let state = load.lock();
        let costs = RoundCosts::of(&state, 1024, 1, None);
        assert!(
            costs.is_streamed(),
            "banked MoE without verify_prior must still be classified as streamed"
        );
        assert_eq!(costs.verify(1), 0.0);
        assert_eq!(
            costs.draft(7),
            0.0,
            "banked MoE without verify_prior must not pit non-zero draft prior against 0.0 verify"
        );
        costs.is_streamed()
    };
    let ctrl7 = DraftController::with_lookahead_tail(5, 7, Arc::clone(&load));
    assert_eq!(
        ctrl7.verify_widths(7, is_streamed),
        vec![0, 1, 3, 5, 6, 7],
        "banked UMA G=7 without verify_prior must retain intermediate widths [5, 6, 7]"
    );
    let mut ctrl = DraftController::new(7, load.clone());
    assert!(
        ctrl.generate(7, 1024, true) > 0,
        "cold-start banked MoE without verify_prior must draft instead of collapsing to draft_n = 0"
    );

    // Once a StreamedVerifyPrior is observed, draft(g) uses the LaunchPrices prior again.
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.050, 0.055, 0.060, 0.065, 0.070, 0.075, 0.080, 0.085],
        ..Default::default()
    }));
    {
        let state = load.lock();
        let costs = RoundCosts::of(&state, 1024, 1, None);
        assert!(costs.verify(1) > 0.0);
        assert!(costs.draft(7) > 0.0);
    }
}

/// Reproduces `d273df` (`v710-sc` Vulkan DFlash): live `verify(4)` measured
/// ~79 ms while a cold `StreamedVerifyPrior` predicted `verify(4) = 150 ms`
/// and `verify(8) = 240 ms` (1.60× ratio). Anchoring the prior's ratio to
/// live `verify(4)` prices `verify(8)` at `79 * 1.60 = 126 ms`, so at 96.3%
/// acceptance (`tokens(7)/tokens(3) = 1.75× > 1.60×`), `DraftController`
/// immediately widens to `verified = 7` instead of staying trapped at `3`.
#[test]
fn anchored_streamed_verify_prior_widens_when_measured_narrow_beats_cold_prior() {
    let load = Arc::new(DraftLoad::default());
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.070, 0.100, 0.125, 0.150, 0.175, 0.200, 0.220, 0.240],
        ..Default::default()
    }));
    let ctx = CONTEXT.max(1).next_power_of_two();
    {
        let mut state = load.lock();
        state
            .draft_costs.entry((DraftRegimeId(None), ctx, 1))
            .or_default()
            .insert(7, super::Durations::settled(&[(1, 0.014), (2, 0.014), (3, 0.014)]));
        state
            .target_costs.entry((TargetRegimeId(Some(1)), ctx, 1))
            .or_default()
            .insert_pure(4, super::Durations::settled(&[(1, 0.079), (2, 0.079), (3, 0.079)]));
        state.rounds = 3;
    }

    let mut ctrl = DraftController::new(7, load.clone());
    // Feed high acceptance (~96% per step) matching `d273df`.
    for _ in 0..8 {
        let g = ctrl.generate(7, CONTEXT, true);
        let block: Vec<TokenId> = (1..=g as u32).map(TokenId).collect();
        ctrl.drafted(g, &block, None);
        let v = ctrl.verify(7);
        assert_eq!(v, 7, "anchored verify(8) must beat verify(4) at high acceptance (got {v})");
        let mut committed = block;
        committed.push(TokenId(99));
        ctrl.committed(&committed);
    }
}

/// Within a single physical regime, a non-plain verify width (`rows > 1`)
/// whose measurement is older than `STALE_ROUNDS` expires on read so a
/// transient stall cannot permanently trap `DraftController` at narrow width.
#[test]
fn stale_slow_wide_verify_expires_on_read_past_stale_rounds() {
    let load = Arc::new(DraftLoad::default());
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.040, 0.050, 0.060, 0.070, 0.080, 0.090, 0.100, 0.110],
        ..Default::default()
    }));
    let ctx = CONTEXT.max(1).next_power_of_two();
    {
        let mut state = load.lock();
        let target = state.target_costs.entry((TargetRegimeId(Some(1)), ctx, 1)).or_default();
        // Round 1: verify(8) hit a transient 500 ms stall.
        target
            .insert_pure(8, super::Durations::settled(&[(1, 0.500), (2, 0.500), (3, 0.500)]));
        // Recent rounds: verify(4) runs at 50 ms.
        target
            .insert_pure(4, super::Durations::settled(&[(102, 0.050), (103, 0.050), (104, 0.050)]));
        state.rounds = 104; // 104 - 3 = 101 >= STALE_ROUNDS (100)
    }
    let state = load.lock();
    let costs = RoundCosts::of(&state, ctx, 1, None);
    let expected = 0.050 * (0.110 / 0.070);
    assert!(
        (costs.verify(8) - expected).abs() < 1e-12,
        "stale 500 ms verify(8) must expire on read to anchored prior {expected}, got {}",
        costs.verify(8)
    );
}

/// Reproduces `53f185` (`v710-sc` DFlash): after a `RegimeEpoch` advance (e.g.
/// `LinkMover` activation) clears `plain`, `plain_look` uses the current
/// regime's derived plain prior (`37 ms` = 27 tok/s) as its floor instead of
/// assuming `gain = 1.0`, so drafting at ~55 tok/s burns ZERO width-0 plain
/// bursts mid-request.
#[test]
fn regime_epoch_change_with_derived_plain_prior_does_not_burn_plain_look_bursts() {
    let load = Arc::new(DraftLoad::default());
    // Regime 1 -> Regime 2 transition clears target_costs (including plain).
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.037, 0.055, 0.070, 0.080, 0.090, 0.100, 0.108, 0.116],
        ..Default::default()
    }));
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 2,
        verify_seconds: vec![0.037, 0.055, 0.070, 0.080, 0.090, 0.100, 0.108, 0.116],
        ..Default::default()
    }));

    let mut ctrl = DraftController::new(7, load.clone());
    let mut plain_rounds = 0usize;
    for _ in 0..40 {
        let g = ctrl.generate(7, CONTEXT, true);
        if g == 0 {
            plain_rounds += 1;
            ctrl.timed(TimedLaunch::Target, Some(LaunchDuration::settled(Duration::from_millis(37))), 1, 1);
            ctrl.committed(&[TokenId(1)]);
            continue;
        }
        ctrl.timed(TimedLaunch::Draft, Some(LaunchDuration::settled(Duration::from_millis(15))), 1, g);
        let block: Vec<TokenId> = (1..=g as u32).map(TokenId).collect();
        ctrl.drafted(g, &block, None);
        let v = ctrl.verify(7);
        ctrl.timed(TimedLaunch::Target, Some(LaunchDuration::settled(Duration::from_millis(116))), 1, v + 1);
        let mut committed = block[..v].to_vec();
        committed.push(TokenId(99));
        ctrl.committed(&committed);
    }
    assert_eq!(
        plain_rounds, 0,
        "derived plain prior (37 ms = 27 tok/s) is far slower than drafting (~61 tok/s), so plain_look must burn 0 width-0 bursts"
    );
}

/// Reproduces `471c62` (`rtx3090-64g-gen4` DS4+DSpark): during steady wide
/// 95%-acceptance drafting, two small mid-request elastic bank grows
/// (`297 -> 325 -> 331`, +6..11% slots, preserving `regime_epoch` while
/// repricing `StreamedVerifyPrior`) must keep proven wide verify/draft costs
/// intact and burn ZERO `generated = 0` (`M = 1`) probe rounds.
#[test]
fn mid_request_small_elastic_bank_growth_keeps_k5_drafting_without_m1_probes() {
    let load = Arc::new(DraftLoad::default());
    // Cold/pessimistic prior (V(8) = 1.05 s vs V(1) = 180 ms -> 5.8x ratio) that
    // would collapse to M = 1 if target_costs were wiped, while live measured
    // V(8) = 320 ms and D(7) = 20 ms deliver ~22 tok/s >> 5.5 tok/s plain.
    let prior_297 = StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.180, 0.360, 0.560, 0.750, 0.850, 0.930, 0.990, 1.050],
        ..Default::default()
    };
    load.observe_streamed(Some(prior_297));

    let ctx = CONTEXT.max(1).next_power_of_two();
    {
        let mut state = load.lock();
        let drafts = state.draft_costs.entry((DraftRegimeId(None), ctx, 1)).or_default();
        drafts.insert(1, super::Durations::settled(&[(1, 0.012), (2, 0.012), (3, 0.012)]));
        drafts.insert(3, super::Durations::settled(&[(1, 0.016), (2, 0.016), (3, 0.016)]));
        drafts.insert(7, super::Durations::settled(&[(1, 0.020), (2, 0.020), (3, 0.020)]));
        state
            .target_costs.entry((TargetRegimeId(Some(1)), ctx, 1))
            .or_default()
            .insert_pure(8, super::Durations::settled(&[(1, 0.320), (2, 0.320), (3, 0.320)]));
        state.rounds = 3;
    }

    let mut ctrl = DraftController::new(7, load.clone());
    let mut plain_rounds = 0usize;
    for r in 0..30usize {
        if r == 10 {
            // Elastic grow 297 -> 325 (+9.4%): same regime_epoch, slightly faster prior.
            load.observe_streamed(Some(StreamedVerifyPrior {
                regime_epoch: 1,
                verify_seconds: vec![0.172, 0.345, 0.535, 0.720, 0.815, 0.890, 0.950, 1.005],
                ..Default::default()
            }));
        } else if r == 20 {
            // Elastic grow 325 -> 331 (+1.8%): same regime_epoch, slightly faster prior.
            load.observe_streamed(Some(StreamedVerifyPrior {
                regime_epoch: 1,
                verify_seconds: vec![0.170, 0.340, 0.528, 0.710, 0.805, 0.880, 0.938, 0.992],
                ..Default::default()
            }));
        }
        let g = ctrl.generate(7, CONTEXT, true);
        if g == 0 {
            plain_rounds += 1;
            ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_millis(180))),
                1,
                1,
            );
            ctrl.committed(&[TokenId(1)]);
            continue;
        }
        assert_eq!(g, 7, "round {r}: must stay at wide drafting across small elastic bank growth");
        ctrl.timed(
            TimedLaunch::Draft,
            Some(LaunchDuration::settled(Duration::from_millis(20))),
            1,
            g,
        );
        let block: Vec<TokenId> = (1..=g as u32).map(TokenId).collect();
        ctrl.drafted(g, &block, None);
        let v = ctrl.verify(7);
        assert_eq!(v, 7, "round {r}: must verify all 7 proposals");
        ctrl.timed(
            TimedLaunch::Target,
            Some(LaunchDuration::settled(Duration::from_millis(310))),
            1,
            v + 1,
        );
        // ~95% per-token acceptance (accept 7/7 on 3 of 4 rounds, 5/7 on 1 of 4).
        let accepted = if r % 4 == 3 { 5 } else { 7 };
        let mut committed = block[..accepted].to_vec();
        committed.push(TokenId(99));
        ctrl.committed(&committed);
    }
    assert_eq!(
        plain_rounds, 0,
        "small mid-request elastic bank grows must burn ZERO M = 1 (generated = 0) probe rounds"
    );
}

/// Reproduces `b927c8` (M4 Pro GLM-5.3, 79.6% acceptance) and `675f0d` (5090
/// GLM-5.3, 73.4% acceptance): a streamed MoE with ~75% draft acceptance and
/// noisy SSD-exposed verify latencies (periodic 2.5x spikes + a lucky 0.5x
/// low-miss plain round) must sustain wide bursts (`M >= 4`) instead of
/// collapsing to `M = 1`.
#[test]
fn streamed_moe_high_acceptance_with_noisy_verify_does_not_collapse_to_plain() {
    let load = Arc::new(DraftLoad::default());
    // Sub-linear streamed verify prior matching ~40% expert dedup at M = 8:
    // V(1) = 250 ms (4.0 tok/s), V(4) = 550 ms, V(8) = 850 ms (3.4x).
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.250, 0.360, 0.460, 0.550, 0.630, 0.710, 0.780, 0.850],
        ..Default::default()
    }));

    let mut ctrl = DraftController::new(7, load.clone());
    let mut plain_rounds = 0usize;
    let mut total_verified = 0usize;
    let rounds = 40usize;
    for r in 0..rounds {
        let g = ctrl.generate(7, CONTEXT, true);
        if g == 0 {
            plain_rounds += 1;
            // Even a lucky low-miss plain round (120 ms) must not poison verify(M).
            ctrl.timed(TimedLaunch::Target, Some(LaunchDuration::settled(Duration::from_millis(120))), 1, 1);
            ctrl.committed(&[TokenId(1)]);
            continue;
        }
        ctrl.timed(TimedLaunch::Draft, Some(LaunchDuration::settled(Duration::from_millis(15))), 1, g);
        let block: Vec<TokenId> = (1..=g as u32).map(TokenId).collect();
        ctrl.drafted(g, &block, None);
        let v = ctrl.verify(7);
        total_verified += v;
        // Noisy verify timing: periodic 2.5x SSD spike on round 0 and every 7th round!
        let base_ms = match v {
            0 => 250,
            1 => 360,
            2 => 460,
            3 => 550,
            4 => 630,
            5 => 710,
            6 => 780,
            _ => 850,
        };
        let dur_ms = if r % 7 == 0 { base_ms * 5 / 2 } else { base_ms };
        ctrl.timed(TimedLaunch::Target, Some(LaunchDuration::settled(Duration::from_millis(dur_ms))), 1, v + 1);
        // ~75% per-token acceptance (deterministic pattern: accept 3, 4, 2, 0 -> ~75% token match).
        let accepted = match r % 4 {
            0 => v.min(3),
            1 => v.min(4),
            2 => v.min(2),
            _ => v.min(4),
        };
        let mut committed = block[..accepted].to_vec();
        committed.push(TokenId(999));
        ctrl.committed(&committed);
    }
    let avg_verified = total_verified as f64 / rounds as f64;
    assert_eq!(plain_rounds, 0, "high-acceptance streamed MoE must not collapse to M = 1 plain rounds");
    assert!(
        avg_verified >= 3.0,
        "high-acceptance streamed MoE must sustain wide bursts (avg verified >= 3.0 / M >= 4), got {avg_verified:.2}"
    );
}

/// Reproduces `42ca76` (`rtx5090-64g-gen5` GLM-5.3, 90% acceptance): cold
/// Request 1 recorded slow `verify(8) = 400 ms` at rounds 1..3 while residency
/// was still warming up; by round 22, warm `verify(4)` runs at `80 ms`.
/// Warmup-drift expiry must expire the stale `400 ms` `verify(8)` measurement
/// and widen immediately to `K = 7` (`M = 8`) instead of staying locked at
/// `K = 3` (`M = 4`) for 100 rounds.
#[test]
fn cold_wide_verify_expires_when_narrow_residency_warms_up() {
    let load = Arc::new(DraftLoad::default());
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.050, 0.070, 0.085, 0.100, 0.115, 0.130, 0.145, 0.160],
        ..Default::default()
    }));
    let ctx = CONTEXT.max(1).next_power_of_two();
    {
        let mut state = load.lock();
        state
            .draft_costs.entry((DraftRegimeId(None), ctx, 1))
            .or_default()
            .insert(7, super::Durations::settled(&[(1, 0.015), (2, 0.015), (3, 0.015)]));
        let target = state.target_costs.entry((TargetRegimeId(Some(1)), ctx, 1)).or_default();
        // Cold Request 1 measured slow verify(8) = 400 ms at rounds 1..3.
        target
            .insert_pure(8, super::Durations::settled(&[(1, 0.400), (2, 0.400), (3, 0.400)]));
        // Warm Request 2 measured fast verify(4) = 80 ms at rounds 20..22.
        target
            .insert_pure(4, super::Durations::settled(&[(20, 0.080), (21, 0.080), (22, 0.080)]));
        state.rounds = 22;
    }

    let mut ctrl = DraftController::new(7, load.clone());
    // High ~90% acceptance: DraftController must widen to K = 7 (M = 8) right away.
    let g = ctrl.generate(7, CONTEXT, true);
    assert_eq!(g, 7, "stale cold verify(8) must expire when warm verify(4) drops >1.5x, widening to K = 7 (got {g})");
}

/// Reproduces `752567` (`5090-128g` DS4): cold warmup `verify(4) = 243 ms` at
/// rounds 39..41 while warm `verify(2) = 100 ms` runs through round 57 with
/// `prior(4)/prior(2) = 1.75` (`anchored = 175 ms < 243 ms`, only a 28% drop).
/// Verify that:
/// 1. At round 57 (`57 - 41 >= WARMUP_DRIFT_ROUNDS`), `verify(4)` expires to
///    its anchored prior and widens to `K = 3` (`rows = 4`).
/// 2. When the re-probe measures warm `178.9 ms < 243 ms`, stale cold samples
///    are cleared so round 58 does NOT snap back to `243 ms`, proving `178.9 ms`.
/// 3. Conversely, when a re-probe confirms `verify(4)` is still slow
///    (`245 ms >= 243 ms`), it stays proven at `243 ms` and backs off
///    exponentially (`reprobe_interval` doubles from 16 to 32) without thrashing.
#[test]
fn stale_warmup_verify_reprobes_without_magic_ratio_and_clears_cold_median() {
    let load = Arc::new(DraftLoad::default());
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.070, 0.100, 0.140, 0.175],
        ..Default::default()
    }));
    let ctx = CONTEXT.max(1).next_power_of_two();
    {
        let mut state = load.lock();
        let drafts = state.draft_costs.entry((DraftRegimeId(None), ctx, 1)).or_default();
        drafts.insert(1, super::Durations::settled(&[(39, 0.004), (40, 0.004), (41, 0.004)]));
        drafts.insert(3, super::Durations::settled(&[(39, 0.010), (40, 0.010), (41, 0.010)]));
        let target = state.target_costs.entry((TargetRegimeId(Some(1)), ctx, 1)).or_default();
        target
            .insert_pure(4, super::Durations::settled(&[(39, 0.243), (40, 0.243), (41, 0.243)]));
        target
            .insert_pure(2, super::Durations::settled(&[(55, 0.100), (56, 0.100), (57, 0.100)]));
        state.rounds = 57;
    }

    // 1 + 2: Warmup confirmed -> widens to K = 3 and stays at K = 3 across rounds 58..60.
    let mut ctrl = DraftController::new(3, load.clone());
    for r in 0..4 {
        let g = ctrl.generate(3, CONTEXT, true);
        assert_eq!(g, 3, "round {r}: must widen to K = 3 after stale warmup verify(4)");
        ctrl.timed(TimedLaunch::Draft, settled(Duration::from_millis(10)), 1, g);
        let block = [TokenId(1), TokenId(2), TokenId(3)];
        ctrl.drafted(g, &block, None);
        let v = ctrl.verify(3);
        assert_eq!(v, 3, "round {r}: must verify 3 proposals (rows = 4), got {v}");
        ctrl.timed(TimedLaunch::Target, settled(Duration::from_micros(178_900)), 1, v + 1);
        ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4)]);
    }
    {
        let state = load.lock();
        let v4 = &state.target_costs[&(TargetRegimeId(Some(1)), ctx, 1)].pure_verify(4).unwrap();
        assert!(v4.proven(), "warm verify(4) must be proven after 3 warm samples");
        assert!(
            (v4.cost() - 0.1789).abs() < 1e-6,
            "warm verify(4) median must be 178.9 ms, got {:.4} s",
            v4.cost()
        );
    }

    // 3: Still-slow re-probe -> stays proven at 243 ms and backs off exponentially (16 -> 32).
    let slow_load = Arc::new(DraftLoad::default());
    slow_load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.070, 0.100, 0.140, 0.175],
        ..Default::default()
    }));
    {
        let mut state = slow_load.lock();
        let drafts = state.draft_costs.entry((DraftRegimeId(None), ctx, 1)).or_default();
        drafts.insert(1, super::Durations::settled(&[(39, 0.004), (40, 0.004), (41, 0.004)]));
        drafts.insert(3, super::Durations::settled(&[(39, 0.010), (40, 0.010), (41, 0.010)]));
        let target = state.target_costs.entry((TargetRegimeId(Some(1)), ctx, 1)).or_default();
        target
            .insert_pure(4, super::Durations::settled(&[(39, 0.243), (40, 0.243), (41, 0.243)]));
        target
            .insert_pure(2, super::Durations::settled(&[(55, 0.100), (56, 0.100), (57, 0.100)]));
        state.rounds = 57;
    }
    let mut slow_ctrl = DraftController::new(3, slow_load.clone());
    let g = slow_ctrl.generate(3, CONTEXT, true);
    assert_eq!(g, 3);
    slow_ctrl.timed(TimedLaunch::Draft, settled(Duration::from_millis(10)), 1, g);
    slow_ctrl.drafted(g, &[TokenId(1), TokenId(2), TokenId(3)], None);
    let v = slow_ctrl.verify(3);
    assert_eq!(v, 3);
    slow_ctrl.timed(TimedLaunch::Target, settled(Duration::from_millis(245)), 1, v + 1);
    slow_ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4)]);
    {
        let state = slow_load.lock();
        let v4 = &state.target_costs[&(TargetRegimeId(Some(1)), ctx, 1)].pure_verify(4).unwrap();
        assert!(v4.proven(), "confirmed-slow verify(4) must remain proven");
        assert!((v4.cost() - 0.243).abs() < 1e-6);
        assert!(
            v4.confirmed_against_round >= 57,
            "confirmed-slow verify(4) must record confirmation round against verify(2) to avoid redundant re-probes"
        );
    }
}

/// Cold-start `G = 5` (`rows = 6`) measured on a cold bank during rounds 1..3
/// (`0.729 s`) must NOT lock out `G = 5` for 16+ rounds once `G = 3` (`rows = 4`)
/// proves the bank has warmed (`0.250 s`, predicting `verify(6) ≈ 0.325 s`):
/// at round 7 (`7 - 3 >= WARMUP_DRIFT_ROUNDS = 4`), `verify(6)` re-probes
/// immediately, clears its cold samples, and unlocks `G = 5`.
#[test]
fn cold_start_wide_verify_reprobes_rapidly_once_narrower_width_warms() {
    let load = Arc::new(DraftLoad::default());
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.120, 0.160, 0.200, 0.250, 0.290, 0.325],
        ..Default::default()
    }));
    let ctx = CONTEXT.max(1).next_power_of_two();
    {
        let mut state = load.lock();
        let drafts = state.draft_costs.entry((DraftRegimeId(None), ctx, 1)).or_default();
        drafts.insert(1, super::Durations::settled(&[(1, 0.004), (2, 0.004), (3, 0.004)]));
        drafts.insert(3, super::Durations::settled(&[(1, 0.010), (2, 0.010), (3, 0.010)]));
        drafts.insert(5, super::Durations::settled(&[(1, 0.016), (2, 0.016), (3, 0.016)]));
        let target = state.target_costs.entry((TargetRegimeId(Some(1)), ctx, 1)).or_default();
        // Cold-bank verify(6) recorded on rounds 1..3.
        target
            .insert_pure(6, super::Durations::settled(&[(1, 0.729), (2, 0.729), (3, 0.729)]));
        // Warm-bank verify(4) proven on rounds 4..6.
        target
            .insert_pure(4, super::Durations::settled(&[(4, 0.250), (5, 0.250), (6, 0.250)]));
        state.rounds = 7;
    }

    let mut ctrl = DraftController::new(5, load.clone());
    let g = ctrl.generate(5, CONTEXT, true);
    assert_eq!(g, 5, "round 7 must immediately re-probe G = 5 once verify(4) proves warm");
    ctrl.timed(TimedLaunch::Draft, settled(Duration::from_millis(16)), 1, g);
    ctrl.drafted(g, &[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5)], None);
    let v = ctrl.verify(5);
    assert_eq!(v, 5, "must verify all 5 proposals (rows = 6) on warm re-probe");
    ctrl.timed(TimedLaunch::Target, settled(Duration::from_millis(330)), 1, v + 1);
    ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5), TokenId(6)]);

    let state = load.lock();
    let v6 = &state.target_costs[&(TargetRegimeId(Some(1)), ctx, 1)].pure_verify(6).unwrap();
    assert!(
        (v6.cost() - 0.330).abs() < 1e-6,
        "warm re-probe must clear cold 0.729 s samples immediately, got {:.4} s",
        v6.cost()
    );
}

/// Gate #5: Zero-toggle live cost function `T(K, F)` for trailing front rows
/// behind `K` acceptable verify rows:
/// - Resident / GPU-bound (`verify_prior = None` or `io_seconds <= compute_seconds`):
///   `F* == 0` automatically.
/// - Low acceptance / high waste (`W(F) >= ΔS(F)`): `F* == 0` automatically.
/// - High acceptance + path-bound (`io_seconds > compute_seconds`, `ΔS(F) > W(F) + ΔC + ΔT_draft`):
///   `F* = argmin T(K, F)` picks `F* > 0` dynamically.
#[test]
fn front_rows_cost_function_zero_in_gpu_bound_and_positive_in_high_acceptance_path_bound() {
    use crate::{AcceptanceProfile, DecodePassScorer, HorizonLimits, PassCostModel, PassId};
    use magnitude_executor::RequestId;

    let score_f = |costs: &PassCostModel, acceptance: &AcceptanceProfile| {
        DecodePassScorer::seal_plan_on_widths(
            PassId {
                request: RequestId(1),
                generation: 0,
                pass: 0,
            },
            6,
            0.0,
            7,
            std::iter::once(3),
            acceptance,
            HorizonLimits::UNBOUNDED,
            costs,
        )
        .unwrap()
        .front
    };

    let high_acc = AcceptanceProfile::Conditional(vec![0.98; 6]);
    let low_acc = AcceptanceProfile::Conditional(vec![0.05; 6]);

    // 1a. Unbanked / resident (no streamed prior) -> F* == 0.
    assert_eq!(
        score_f(&PassCostModel::unit_compute(7), &high_acc),
        0,
        "unbanked resident load must choose F* == 0"
    );

    // 1b. Banked GPU-bound with exposed stall below compute step (`saved <= ΔC`) -> F* == 0.
    let gpu_bound = PassCostModel::from_streamed_prior(&StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.010, 0.012, 0.014, 0.016, 0.018, 0.020, 0.022],
        compute_seconds: vec![0.010, 0.012, 0.014, 0.016, 0.018, 0.020, 0.022],
        io_seconds: vec![0.001, 0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004],
        front_stall_saved_per_row: 0.001,
        front_waste_per_row: vec![0.002; 6],
        ..Default::default()
    });
    assert_eq!(
        score_f(&gpu_bound, &high_acc),
        0,
        "GPU-bound regime (exposed stall < ΔC) must choose F* == 0"
    );

    // 2. High-acceptance + slack-bearing exposed-stall UMA (`0 < I/O < C`,
    //    saved stall > ΔC + waste) -> F* > 0.
    let slack_exposed = PassCostModel::from_streamed_prior(&StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.080, 0.083, 0.086, 0.089, 0.092, 0.095, 0.098],
        compute_seconds: vec![0.080, 0.083, 0.086, 0.089, 0.092, 0.095, 0.098],
        io_seconds: vec![0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050],
        front_stall_saved_per_row: 0.020,
        front_waste_per_row: vec![0.002; 6],
        ..Default::default()
    });
    let f_high = score_f(&slack_exposed, &high_acc);
    assert!(
        f_high > 0,
        "high-acceptance slack-bearing exposed-stall regime must choose F* > 0 (got {f_high})"
    );

    // 3. Low acceptance on the SAME prior -> waste dominates saved stall -> F* == 0.
    let f_low = score_f(&slack_exposed, &low_acc);
    assert_eq!(
        f_low, 0,
        "low-acceptance regime must drop back to F* == 0 (got {f_low})"
    );

    // 4. Saturated path (`I/O >> C`, e.g. M5/M4 Pro NVMe) -> conservation of
    //    bytes forces F* == 0 even at high acceptance.
    let saturated_path = PassCostModel::from_streamed_prior(&StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.040, 0.050, 0.060, 0.070, 0.080, 0.090, 0.100],
        compute_seconds: vec![0.008, 0.009, 0.010, 0.011, 0.012, 0.013, 0.014],
        io_seconds: vec![0.040, 0.050, 0.060, 0.070, 0.080, 0.090, 0.100],
        front_stall_saved_per_row: 0.018,
        front_waste_per_row: vec![0.004; 6],
        ..Default::default()
    });
    assert_eq!(
        score_f(&saturated_path, &high_acc),
        0,
        "saturated-path regime (`I/O >> C`) must choose F* == 0 by conservation of bytes"
    );
}

/// Reproduces DS4 (`5090-128g`, telemetry `748172`) VRAM working-set thrashing:
/// - Part A: When `rows=6` (`K=5`, `254 ms`) is measured first and `rows=4`
///   (`K=3`) has 0 samples, a VRAM-aware `StreamedVerifyPrior` (from
///   `vram_slots = 37`, `total_experts = 256`, `selected = 8`) prices
///   `prior(4) / prior(6)` low enough that `DraftController` immediately picks
///   `K = 3` (`rows = 4`) instead of staying trapped on thrashing `K = 5`.
/// - Part B: Even if the prior ratio alone still favors `K = 5` (e.g. `u`
///   inflated by `rows=6`'s own thrashing), `vram_knee_rows = Some(5)` triggers
///   a below-knee probe of `K = 3` (`rows = 4`); once `rows = 4` proves its
///   real `157 ms`, `DraftController` locks onto `K = 3` (`rows = 4`).
/// - Part C: On Qwen3.8 (`vram_slots = 344 >> distinct(16)`, `vram_knee_rows = None`),
///   no thrashing penalty or narrow probe occurs and wide `K = 15` is preserved.
#[test]
fn ds4_vram_thrashing_prefers_and_probes_rows4_over_thrashing_rows6() {
    use magnitude_cost_model::{Needed, NeededByForm, PathTerm, Regime, VerifyOverhead, VerifyRoutes, VramWorkingSet, Waste};

    // --- Part A: VRAM-aware prior alone flips unmeasured rows=4 over measured rows=6 ---
    let ds4_vram = VramWorkingSet {
        vram_slots: 37.0,
        total_experts: 256.0,
        selected: 8.0,
    };
    let ds4_regime = Regime {
        resident: vec![0.020; 6],
        verify_resident: Vec::new(),
        needed: NeededByForm::both(vec![Needed::Shadow(40.0 * 3.0); 6]),
        stand: Some(0.82),
        accepts: vec![Some(0.82); 5],
        stall: Some(2.5e-4),
        front_stall: Vec::new(),
        verify_stall: Vec::new(),
        overhead: Some(VerifyOverhead::fixed(0.0)),
        paths: vec![PathTerm {
            seconds: 2.5e-4,
            wasted: Waste {
                front: vec![Some(0.0); 6],
                verify: vec![Some(0.0); 6],
            },
        }],
        routes: VerifyRoutes {
            layers: 40,
            fresh: vec![6.0, 5.5, 5.0, 7.0, 6.5],
        },
    };
    let vram_prior = ds4_regime.verify_prior_in_vram(5, Some(ds4_vram));
    let vram_knee = ds4_regime.vram_knee_rows(5, ds4_vram);
    assert_eq!(vram_knee, Some(4));

    let load_a = Arc::new(DraftLoad::default());
    load_a.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vram_prior,
        vram_knee_rows: None, // Isolate Part A: prior ratio alone without knee probe.
        ..Default::default()
    }));
    let mut ctrl_a = DraftController::new(5, load_a.clone());
    // Seed proven measurements ONLY for K=5 (rows=6, 254 ms) and draft(5)=12 ms, draft(3)=8 ms.
    let ctx = CONTEXT.max(1).next_power_of_two();
    {
        let mut state = load_a.lock();
        let entry = state.target_costs.entry((TargetRegimeId(Some(1)), ctx, 1)).or_default();
        for r in 0..3 {
            entry.outcomes.entry(TargetTimingKey::pure(6)).or_default().record(r, 0.254, false);
        }
        let draft = state.draft_costs.entry((DraftRegimeId(None), ctx, 1)).or_default();
        for r in 0..3 {
            draft.entry(5).or_default().record(r, 0.012, false);
            draft.entry(3).or_default().record(r, 0.008, false);
            draft.entry(1).or_default().record(r, 0.004, false);
        }
        state.rounds = 3;
    }
    // High acceptance (4/5 stand -> ~4.0 tok at K=5 vs ~3.2 tok at K=3).
    for _ in 0..5 {
        ctrl_a.drafted(5, &[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5)], None);
        let _ = ctrl_a.verify(5);
        ctrl_a.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(99)]);
    }
    let chosen_a = ctrl_a.generate(5, CONTEXT, true);
    assert_eq!(
        chosen_a, 3,
        "VRAM-aware prior must select K=3 (rows=4) over thrashing measured K=5 (rows=6), got K={chosen_a}"
    );

    // --- Part B: Below-knee probe rescues K=3 (rows=4) even when prior is inflated ---
    let load_b = Arc::new(DraftLoad::default());
    // Flat/inflated prior where prior(4)/prior(6) = 0.72 (as in unfixed telemetry 748172).
    load_b.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.070, 0.110, 0.145, 0.183, 0.220, 0.254],
        vram_knee_rows: Some(5),
        ..Default::default()
    }));
    let mut ctrl_b = DraftController::new(5, load_b.clone());
    {
        let mut state = load_b.lock();
        let entry = state.target_costs.entry((TargetRegimeId(Some(1)), ctx, 1)).or_default();
        for r in 0..3 {
            entry.outcomes.entry(TargetTimingKey::pure(6)).or_default().record(r, 0.254, false);
        }
        let draft = state.draft_costs.entry((DraftRegimeId(None), ctx, 1)).or_default();
        for r in 0..3 {
            draft.entry(5).or_default().record(r, 0.012, false);
            draft.entry(3).or_default().record(r, 0.008, false);
            draft.entry(1).or_default().record(r, 0.004, false);
        }
        state.rounds = 3;
    }
    // Very high acceptance (all 5 tokens stand) so inflated prior(4)=183 ms would NOT beat 254 ms.
    for _ in 0..6 {
        ctrl_b.drafted(5, &[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5)], None);
        let _ = ctrl_b.verify(5);
        ctrl_b.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5), TokenId(6)]);
    }
    // Below-knee probe MUST fire for K=3 (rows=4) while rows=4 is unproven.
    for sample in 0..3u64 {
        let g = ctrl_b.generate(5, CONTEXT, true);
        assert_eq!(
            g, 3,
            "below-knee probe must measure K=3 (rows=4) on sample {sample}, got K={g}"
        );
        // Simulate real DS4 measurement: rows=4 takes 157 ms (fits in VRAM).
        let mut state = load_b.lock();
        state
            .target_costs.entry((TargetRegimeId(Some(1)), ctx, 1))
            .or_default()
            .outcomes.entry(TargetTimingKey::pure(4))
            .or_default()
            .record(4 + sample, 0.157, false);
        state.rounds = 4 + sample;
    }
    // Now rows=4 (157 ms) is proven (4.0 tok / 165 ms = 24.2 tok/s vs
    // 6.0 tok / 266 ms = 22.6 tok/s): DraftController immediately locks onto K=3!
    let steady_b = ctrl_b.generate(5, CONTEXT, true);
    assert_eq!(
        steady_b, 3,
        "after proving rows=4 at 157 ms vs rows=6 at 254 ms, DraftController must stay on K=3, got K={steady_b}"
    );

    // --- Part C: Qwen3.8 (344 VRAM slots >> distinct(16)) preserves wide K=15 ---
    let load_c = Arc::new(DraftLoad::default());
    load_c.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: (0..=15).map(|k| 0.015 + 0.002 * k as f64).collect(),
        vram_knee_rows: None, // All widths up to K=15 fit in 344 VRAM slots.
        ..Default::default()
    }));
    let mut ctrl_c = DraftController::new(15, load_c.clone());
    {
        let mut state = load_c.lock();
        let entry = state.target_costs.entry((TargetRegimeId(Some(1)), ctx, 1)).or_default();
        for r in 0..3 {
            entry.outcomes.entry(TargetTimingKey::pure(16)).or_default().record(r, 0.045, false);
        }
        let draft = state.draft_costs.entry((DraftRegimeId(None), ctx, 1)).or_default();
        for r in 0..3 {
            draft.entry(15).or_default().record(r, 0.006, false);
            draft.entry(7).or_default().record(r, 0.004, false);
            draft.entry(3).or_default().record(r, 0.003, false);
            draft.entry(1).or_default().record(r, 0.002, false);
        }
        state.rounds = 3;
    }
    let toks: Vec<TokenId> = (1..=15).map(TokenId).collect();
    let mut committed = toks.clone();
    committed.push(TokenId(16));
    for _ in 0..6 {
        ctrl_c.drafted(15, &toks, None);
        let _ = ctrl_c.verify(15);
        ctrl_c.committed(&committed);
    }
    let chosen_c = ctrl_c.generate(15, CONTEXT, true);
    assert_eq!(
        chosen_c, 15,
        "Qwen3.8 with vram_slots >> distinct(16) must preserve wide K=15, got K={chosen_c}"
    );
}

/// Reproduces live telemetry `694668` (`rtx5090-128g-gen5b` DS4 with `dspark`
/// block drafter whose generation ladder is `{1, 5}` — `3` is NOT a generation
/// width — and single-step `D(5) = 36 <= 37` while two-step `W_2(5) > 37`):
/// - `Regime::vram_knee_rows` uses two-step `W_2(k) <= vram_slots`, returning
///   `Some(4)` even when single-step `D(5) <= 37`.
/// - `DraftController` generates `g = 5` (valid `dspark` block width, never
///   downgrading to `g = 1`) and `verify()` probes `v = 3` (`rows = 4`) until
///   `rows = 4` has `COST_SAMPLES` proven measurements (`143.6 ms` vs `274.6 ms`
///   for `rows = 6`), then locks onto `(g = 5, v = 3)` (`rows = 4`, `26.5 tok/s`).
#[test]
fn dspark_block_drafter_probes_verified_rows4_below_two_step_vram_knee() {
    use magnitude_cost_model::{Needed, NeededByForm, PathTerm, Regime, VerifyRoutes, VramWorkingSet, Waste};

    let ds4_vram = VramWorkingSet {
        vram_slots: 37.0,
        total_experts: 256.0,
        selected: 8.0,
    };
    let ds4_regime = Regime {
        resident: vec![0.020; 6],
        verify_resident: Vec::new(),
        needed: NeededByForm::both(vec![Needed::Shadow(40.0 * 3.0); 6]),
        stand: Some(0.85),
        accepts: vec![Some(0.85); 5],
        stall: Some(2.5e-4),
        front_stall: Vec::new(),
        verify_stall: Vec::new(),
        overhead: None,
        paths: vec![PathTerm {
            seconds: 2.5e-4,
            wasted: Waste {
                front: vec![Some(0.0); 6],
                verify: vec![Some(0.0); 6],
            },
        }],
        routes: VerifyRoutes {
            layers: 40,
            // Single-step D(5) = 8 + 6 + 5.5 + 5 + 5.8 + 5.7 = 36.0 <= 37,
            // while two-step W_2(3) = 35.75 <= 37 and W_2(5) = 53.0 > 37!
            fresh: vec![6.0, 5.5, 5.0, 5.8, 5.7],
        },
    };
    let knee_rows = ds4_regime.vram_knee_rows(5, ds4_vram);
    assert_eq!(
        knee_rows,
        Some(4),
        "two-step W_2(k) <= 37 knee must be Some(4) even when single-step D(5) = 36 <= 37"
    );

    let load = Arc::new(DraftLoad::default());
    // Inflated prior where prior(4)/prior(6) = 0.72 so without the verify-side
    // knee probe, high acceptance would stay trapped on rows=6 (274.6 ms).
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.075, 0.120, 0.160, 0.198, 0.236, 0.2746],
        vram_knee_rows: knee_rows,
        ..Default::default()
    }));

    let mut ctrl = DraftController::new(5, load.clone());
    // `dspark` block drafter: generation widths are `{1, 5}` (`3` is NOT a generation width).
    ctrl.ladder = vec![1, 5];

    let ctx = CONTEXT.max(1).next_power_of_two();
    {
        let mut state = load.lock();
        let entry = state.target_costs.entry((TargetRegimeId(Some(1)), ctx, 1)).or_default();
        for r in 0..3 {
            entry.outcomes.entry(TargetTimingKey::pure(6)).or_default().record(r, 0.2746, false);
        }
        let draft = state.draft_costs.entry((DraftRegimeId(None), ctx, 1)).or_default();
        for r in 0..3 {
            draft.entry(5).or_default().record(r, 0.012, false);
            draft.entry(1).or_default().record(r, 0.004, false);
        }
        state.rounds = 3;
    }

    let block5 = [TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5)];
    // High acceptance (all 5 stand) so inflated prior(4)=198 ms alone would NOT beat rows=6 (274.6 ms).
    for _ in 0..6 {
        ctrl.drafted(5, &block5, None);
        let _ = ctrl.verify(5);
        ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5), TokenId(6)]);
    }

    // For 3 probe rounds, `dspark` must generate `g = 5` (never downgrading to `g = 1`)
    // and `verify()` must probe `v = 3` (`rows = 4`) until proven.
    for sample in 0..3u64 {
        let g = ctrl.generate(5, CONTEXT, true);
        assert_eq!(
            g, 5,
            "dspark (ladder={{1, 5}}) must generate g=5 to supply v=3 on probe sample {sample}, got g={g}"
        );
        ctrl.drafted(g, &block5, None);
        let v = ctrl.verify(5);
        assert_eq!(
            v, 3,
            "verify() must probe below-knee v=3 (rows=4) on sample {sample}, got v={v}"
        );
        // Live 694668 measurement: rows=4 takes 143.6 ms (26.5 tok/s!).
        let mut state = load.lock();
        state
            .target_costs.entry((TargetRegimeId(Some(1)), ctx, 1))
            .or_default()
            .outcomes.entry(TargetTimingKey::pure(4))
            .or_default()
            .record(4 + sample, 0.1436, false);
        state.rounds = 4 + sample;
    }

    // Once rows=4 (143.6 ms) is proven, dspark locks onto (g=5, v=3) (`rows=4`, `26.5 tok/s`)!
    let g_steady = ctrl.generate(5, CONTEXT, true);
    assert_eq!(g_steady, 5);
    ctrl.drafted(g_steady, &block5, None);
    let v_steady = ctrl.verify(5);
    assert_eq!(
        v_steady, 3,
        "after proving rows=4 at 143.6 ms vs rows=6 at 274.6 ms, dspark must lock onto v=3 (rows=4), got v={v_steady}"
    );
}

/// Reproduces `b97f26` (`rtx5090-128g-gen5b` DS4, `vram_slots=38`, `total_experts=384`):
/// when thrashing at `rows=6` (`275 ms`) inflates `p_0 ≈ 0.80`, two-step
/// `W_2(3) > 38` pushes `vram_knee_rows` down to `Some(3)` (below `rows=4`).
/// Even if `rows=2` (`v=1`) is already proven and `rows=4` (`v=3`) is stuck at
/// `len = 2` (`138.7 ms`, `133.5 ms`), `knee_probe_verify` MUST step down from
/// `v = 5` to the immediate narrower verify width `v = 3` (`rows = 4`) rather
/// than skipping `v = 3` to `v = 1`, proving `rows = 4` on the very next round
/// and switching to `v = 3` (`28.5+ tok/s`).
#[test]
fn b97f26_inflated_p0_knee_below_4_still_probes_rows4_to_proven() {
    use magnitude_cost_model::{Needed, NeededByForm, PathTerm, Regime, VerifyRoutes, VramWorkingSet, Waste};

    // Unequal draft/target bank: draft layers hold 129 slots, target layers hold 38 slots of 384 experts.
    let target_vram = VramWorkingSet {
        vram_slots: 38.0,
        total_experts: 384.0,
        selected: 8.0,
    };
    let regime = Regime {
        resident: vec![0.020; 6],
        verify_resident: Vec::new(),
        // Inflated single-token misses u_l = 4.8 (p_0 = 4.8 / 6.0 = 0.80) from rows=6 thrashing.
        needed: NeededByForm::both(vec![Needed::Shadow(40.0 * 4.8); 6]),
        stand: Some(0.85),
        accepts: vec![Some(0.85); 5],
        stall: Some(2.5e-4),
        front_stall: Vec::new(),
        verify_stall: Vec::new(),
        overhead: None,
        paths: vec![PathTerm {
            seconds: 2.5e-4,
            wasted: Waste {
                front: vec![Some(0.0); 6],
                verify: vec![Some(0.0); 6],
            },
        }],
        routes: VerifyRoutes {
            layers: 40,
            fresh: vec![6.0, 5.5, 5.0, 5.8, 5.7],
        },
    };
    let knee_rows = regime.vram_knee_rows(5, target_vram);
    assert_eq!(
        knee_rows,
        Some(3),
        "inflated p_0=0.80 with target vram_slots=38 pushes two-step knee to Some(3)"
    );

    let load = Arc::new(DraftLoad::default());
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.075, 0.120, 0.160, 0.198, 0.236, 0.275],
        vram_knee_rows: knee_rows,
        ..Default::default()
    }));

    let mut ctrl = DraftController::new(5, load.clone());
    ctrl.ladder = vec![1, 5];

    let ctx = CONTEXT.max(1).next_power_of_two();
    {
        let mut state = load.lock();
        let entry = state.target_costs.entry((TargetRegimeId(Some(1)), ctx, 1)).or_default();
        // rows=6 (275 ms) and rows=2 (110 ms) are already proven; rows=4 is stuck at len=2!
        for r in 0..3 {
            entry.outcomes.entry(TargetTimingKey::pure(6)).or_default().record(r, 0.275, false);
            entry.outcomes.entry(TargetTimingKey::pure(2)).or_default().record(r, 0.110, false);
        }
        entry.outcomes.entry(TargetTimingKey::pure(4)).or_default().record(1, 0.1387, false);
        entry.outcomes.entry(TargetTimingKey::pure(4)).or_default().record(2, 0.1335, false);
        let draft = state.draft_costs.entry((DraftRegimeId(None), ctx, 1)).or_default();
        for r in 0..3 {
            draft.entry(5).or_default().record(r, 0.012, false);
            draft.entry(1).or_default().record(r, 0.004, false);
        }
        state.rounds = 3;
    }

    let block5 = [TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5)];
    for _ in 0..6 {
        ctrl.drafted(5, &block5, None);
        let _ = ctrl.verify(5);
        ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5), TokenId(6)]);
    }

    // Even with knee_rows = Some(3) and rows=2 already proven, verify() MUST step down
    // from v=5 to v=3 (rows=4) on the very next round!
    let g = ctrl.generate(5, CONTEXT, true);
    assert_eq!(g, 5);
    ctrl.drafted(g, &block5, None);
    let v = ctrl.verify(5);
    assert_eq!(
        v, 3,
        "knee_probe_verify must step down from v=5 to unproven v=3 (rows=4) even when knee_rows=Some(3) and rows=2 is proven, got v={v}"
    );

    // Record the 3rd sample (136 ms) -> rows=4 is now proven and wins permanently!
    {
        let mut state = load.lock();
        state
            .target_costs.entry((TargetRegimeId(Some(1)), ctx, 1))
            .or_default()
            .outcomes.entry(TargetTimingKey::pure(4))
            .or_default()
            .record(4, 0.136, false);
        state.rounds = 4;
    }
    let g2 = ctrl.generate(5, CONTEXT, true);
    assert_eq!(g2, 5);
    ctrl.drafted(g2, &block5, None);
    let v2 = ctrl.verify(5);
    assert_eq!(
        v2, 3,
        "once rows=4 reaches 3 proven samples (~136 ms), dspark must lock onto v=3 (rows=4), got v={v2}"
    );
}

/// End-to-end `DraftController` + `DFlash` (`DrafterState::propose`) activation
/// of `F > 0` front rows for separate drafters (DSpark / DFlash):
/// - Banked streamed prior with exposed stall where `F >= 1` strictly beats
///   `F == 0`: `DraftController::generate` picks `G >= K + F`, `verify()`
///   seals `plan.verify >= 1 && plan.front >= 1`, `DrafterState::propose`
///   emits non-empty `front` tokens, and `plan.build_rows` + `RoundState::pass`
///   + `into_operation` passes `Operation::validate` with `front_rows() > 0`.
/// - Resident (`verify_prior == None`): stays at `F == 0` with empty `front`.
/// - Banked streamed prior where `F` does not pay (`front_stall_saved_per_row == 0.0`
///   or waste > saved stall): stays at `F == 0` with empty `front`.
#[test]
fn separate_drafter_emits_front_rows_when_exposed_stall_pays_and_zero_otherwise() {
    use crate::{DFlash, Method, RoundState};
    use magnitude_executor::{Demand, GuessKind, Outcome, RequestId, SelectSpec, Selected};

    // Slack-bearing exposed-stall UMA prior (`0 < io < compute` for K <= 4,
    // with a VRAM working-set cliff at K = 5): idle path slack `compute - io`
    // hides front-row reads while eliminating next-round exposed stall.
    let slack_exposed_prior = StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.127, 0.133, 0.139, 0.145, 0.151, 0.220],
        compute_seconds: vec![0.127, 0.133, 0.139, 0.145, 0.151, 0.157],
        io_seconds: vec![0.037, 0.044, 0.051, 0.058, 0.065, 0.220],
        front_stall_saved_per_row: 0.037,
        front_waste_per_row: vec![0.003; 5],
        verify_host_overhead_seconds: 0.002,
        verify_host_overhead_per_step_seconds: 0.0,
        ..Default::default()
    };

    // 1. Slack-bearing banked load where F >= 1 strictly beats F == 0.
    let load = Arc::new(DraftLoad::default());
    load.observe_streamed(Some(slack_exposed_prior.clone()));
    let mut ctrl = DraftController::new(5, load.clone());
    ctrl.ladder = vec![1, 5];
    let block5 = [TokenId(10), TokenId(11), TokenId(12), TokenId(13), TokenId(14)];
    let g = ctrl.generate(5, 64, true);
    assert!(g >= 2, "path-bound prior with front credit must draft wide enough for K + F, got G={g}");
    ctrl.drafted(g, &block5[..g], None);
    let k = ctrl.verify(5);
    let plan = ctrl.sealed_plan().expect("verify must seal DecodePassPlan");
    assert!(k >= 1, "unchained verify pass with F > 0 requires K >= 1, got K={k}");
    assert!(
        plan.front >= 1,
        "exposed stall where F >= 1 strictly beats F == 0 must seal F >= 1, got {plan:?}"
    );
    assert!(plan.verify + plan.front <= g);

    // Verify `DFlash::adaptive()` (`DrafterState::propose`) emits non-empty `front`
    // and builds a valid `WorkKind::Verify` operation with `front_rows() > 0`.
    struct StubReader;
    impl magnitude_executor::FeatureReader for StubReader {
        fn read(
            &mut self,
            span: &magnitude_executor::FeatureSpan,
        ) -> Result<magnitude_executor::FeatureRows, String> {
            magnitude_executor::FeatureRows::new(vec![0u8; span.count * 4].into(), span.count)
                .map_err(|e| e.to_string())
        }
    }
    let dflash = DFlash::new("dspark-test", 5).unwrap().adaptive();
    dflash.observe_streamed_prior(Some(slack_exposed_prior));
    let mut state = dflash.create(None).unwrap();
    let feat = magnitude_executor::FeatureRef::logical(
        magnitude_executor::ResourceDomainId::new("dspark-test-feat").unwrap(),
        8,
        4,
    )
    .unwrap();
    let mut reader = StubReader;
    let effects = state
        .prime(
            RequestId(1),
            &[TokenId(1)],
            Some(TokenId(2)),
            Some(feat),
            1,
            None,
            &mut reader,
        )
        .unwrap();
    assert!(effects.operations.is_empty());
    let selects: Vec<SelectSpec> = (0..5)
        .map(|i| SelectSpec {
            sampling: magnitude_executor::Sampling::Greedy,
            seed: 0,
            position: 1 + i,
            domain: 0,
            mask: None,
            shaping: magnitude_executor::Shaping::default(),
            history: None,
        })
        .collect();
    let pending = state.propose(RequestId(1), &selects);
    let ops = match pending {
        crate::Propose::Pending(ops) => ops,
        other => panic!("expected Propose::Pending to launch draft head, got {other:?}"),
    };
    assert_eq!(ops.len(), 1);
    let draft_outcome = Outcome::Head {
        proposals: block5.iter().copied().map(Selected::Token).collect(),
        confidence: None,
    };
    state.reconcile(&ops[0], draft_outcome).unwrap();
    let proposed = state.propose(RequestId(1), &selects);
    let (acceptable, front) = match proposed {
        crate::Propose::Tokens { acceptable, front } => (acceptable, front),
        other => panic!("expected Propose::Tokens after draft head outcome, got {other:?}"),
    };
    let sealed = state.pass_plan().expect("adaptive DFlash must expose sealed DecodePassPlan");
    assert!(sealed.verify >= 1, "expected K >= 1, got {sealed:?}");
    assert!(sealed.front >= 1, "expected F >= 1, got {sealed:?}");
    assert_eq!(acceptable.len(), sealed.verify);
    assert_eq!(front.len(), sealed.front);
    assert!(!front.is_empty(), "DFlash propose must emit non-empty front guesses");
    let mut all_tokens = acceptable.clone();
    all_tokens.extend(front.iter().map(|g| g.token));
    let rows = sealed.build_rows(&all_tokens, GuessKind::Chained).unwrap();
    assert_eq!(rows.acceptable().len(), sealed.verify);
    assert_eq!(rows.front_rows(), sealed.front);
    let round = RoundState::pass(
        TokenId(2),
        rows,
        1,
        &[TokenId(2)],
        None,
        magnitude_executor::Sampling::Greedy,
        magnitude_executor::Shaping::default(),
        0,
        Demand::FEATURES,
        None,
    )
    .unwrap();
    let op = round
        .forward()
        .clone()
        .into_operation(RequestId(1), 1, None)
        .expect("DSpark verify pass with F > 0 must pass Operation::validate");
    assert_eq!(op.front_rows(), sealed.front);

    // 2. Resident load (`verify_prior == None`) must stay at F == 0.
    let resident_load = Arc::new(DraftLoad::default());
    let mut resident_ctrl = DraftController::new(5, resident_load);
    resident_ctrl.ladder = vec![1, 5];
    let rg = resident_ctrl.generate(5, 64, true);
    resident_ctrl.drafted(rg, &block5[..rg], None);
    let _ = resident_ctrl.verify(5);
    let resident_plan = resident_ctrl.sealed_plan().unwrap();
    assert_eq!(resident_plan.front, 0, "resident load must stay at F == 0: {resident_plan:?}");

    // 3. Banked load where F does not pay (`front_stall_saved_per_row == 0.0`) must stay at F == 0.
    let zero_stall_load = Arc::new(DraftLoad::default());
    zero_stall_load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.040, 0.055, 0.070, 0.120, 0.170, 0.220],
        compute_seconds: vec![0.008, 0.009, 0.010, 0.011, 0.012, 0.013],
        io_seconds: vec![0.040, 0.055, 0.070, 0.120, 0.170, 0.220],
        front_stall_saved_per_row: 0.0,
        front_waste_per_row: vec![0.004; 5],
        ..Default::default()
    }));
    let mut zero_ctrl = DraftController::new(5, zero_stall_load);
    zero_ctrl.ladder = vec![1, 5];
    let zg = zero_ctrl.generate(5, 64, true);
    zero_ctrl.drafted(zg, &block5[..zg], None);
    let _ = zero_ctrl.verify(5);
    let zero_plan = zero_ctrl.sealed_plan().unwrap();
    assert_eq!(
        zero_plan.front, 0,
        "banked load where F does not pay must stay at F == 0: {zero_plan:?}"
    );

    // 4. Saturated-path banked load (`io >> compute`, e.g. M5/M4 Pro NVMe) must
    // stay at F == 0 by conservation of bytes even when `front_stall_saved_per_row`
    // is large: useful front reads occupy the saturated drive during Round t and
    // cancel `front_credit` identically, leaving only net waste.
    let saturated_load = Arc::new(DraftLoad::default());
    saturated_load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.098, 0.140, 0.180, 0.220, 0.260, 0.300],
        compute_seconds: vec![0.020, 0.022, 0.024, 0.026, 0.028, 0.030],
        io_seconds: vec![0.098, 0.140, 0.180, 0.220, 0.260, 0.300],
        front_stall_saved_per_row: 0.098,
        front_waste_per_row: vec![0.010; 5],
        verify_host_overhead_seconds: 0.002,
        ..Default::default()
    }));
    let mut sat_ctrl = DraftController::new(5, saturated_load);
    sat_ctrl.ladder = vec![1, 5];
    let sg = sat_ctrl.generate(5, 64, true);
    sat_ctrl.drafted(sg, &block5[..sg], None);
    let _ = sat_ctrl.verify(5);
    let sat_plan = sat_ctrl.sealed_plan().unwrap();
    assert_eq!(
        sat_plan.front, 0,
        "saturated-path load (`io >> compute`) must seal F == 0 by conservation of bytes: {sat_plan:?}"
    );
}

#[test]
fn fronts_enabled_widest_5_evaluates_k4_f1_candidate() {
    let load = Arc::new(DraftLoad::default());
    // Slack-bearing streamed verify prior (`0 < io < compute`, e.g. Sparky GB10)
    // where K=4 + F=1 hides front I/O in idle path slack and saves substantial
    // next-round stall (~37 ms) with low waste (2 ms), beating both (K=5, F=0)
    // and (K=3, F=2).
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.127, 0.133, 0.139, 0.145, 0.151, 0.220],
        compute_seconds: vec![0.127, 0.133, 0.139, 0.145, 0.151, 0.157],
        io_seconds: vec![0.037, 0.044, 0.051, 0.058, 0.065, 0.220],
        front_stall_saved_per_row: 0.037,
        front_waste_per_row: vec![0.002; 5],
        ..Default::default()
    }));
    let mut ctrl = DraftController::new(5, load);
    ctrl.ladder = vec![1, 5];
    assert_eq!(ctrl.verify_widths(5, false), vec![0, 1, 3, 5]);
    assert_eq!(ctrl.verify_widths(5, true), vec![0, 1, 3, 5]);

    let block5 = [TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5)];
    let g = ctrl.generate(5, 64, true);
    assert_eq!(g, 5);
    ctrl.drafted(g, &block5, None);
    let _ = ctrl.verify(5);
    let plan = ctrl.sealed_plan().unwrap();
    assert_eq!(
        (plan.verify, plan.front),
        (4, 1),
        "when fronts_target is enabled at widest=5, (K=4, F=1) must be selectable: {plan:?}"
    );
}

/// Regression for the RTX 3060 `M = 1` trap:
/// - A cold burst poisons wide verify (`rows = 4` at `450 ms`) while plain
///   `M = 1` runs at `85 ms`, collapsing `DraftController` to `M = 1`.
/// - When the regime subsequently warms up (`rows = 4` drops to `160 ms`,
///   beating `M = 1` at 75% acceptance), bounded neighboring-width trials exit
///   `M = 1` within `WARMUP_DRIFT_ROUNDS = 4` rounds instead of staying stuck
///   for 100+ rounds.
/// - Conversely, when wider widths remain genuinely slower (`450 ms`), `M = 1`
///   continues to win with exponential backoff (`4 -> 8 -> 16 ...`).
#[test]
fn draft_controller_leaves_m1_when_regime_improves_and_keeps_m1_when_slower() {
    let dur = |ms: u64| Some(LaunchDuration { duration: Duration::from_millis(ms), covering: false });
    let prior = StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.085, 0.140, 0.195, 0.250],
        compute_seconds: vec![0.025, 0.032, 0.040, 0.048],
        io_seconds: vec![0.085, 0.140, 0.195, 0.250],
        accepts: vec![Some(0.75), Some(0.56), Some(0.42)],
        stand: Some(0.75),
        ..Default::default()
    };

    // Part A: Cold burst collapses to M=1, then regime warms up -> exits M=1 promptly.
    let load = Arc::new(DraftLoad::default());
    load.observe_streamed(Some(prior.clone()));
    let mut ctrl = DraftController::new(3, Arc::clone(&load));
    ctrl.ladder = vec![1, 3];
    let block3 = [TokenId(10), TokenId(11), TokenId(12)];

    // Seed 75% acceptance and cold slow wide verify (`450 ms` for rows=4) + fast plain (`85 ms`).
    for _ in 0..super::COST_SAMPLES {
        let g = ctrl.generate(3, 4096, true);
        if g > 0 {
            ctrl.drafted(g, &block3[..g], None);
            ctrl.timed(TimedLaunch::Draft, dur(8), 1, g);
            let v = ctrl.verify(3);
            ctrl.timed(TimedLaunch::Target, dur(450), 1, 1 + v);
            ctrl.committed(&[TokenId(10), TokenId(11), TokenId(12), TokenId(13)][..=v]);
        } else {
            ctrl.timed(TimedLaunch::Target, dur(85), 1, 1);
            ctrl.committed(&[TokenId(10)]);
        }
    }
    // Measure plain M=1 (85 ms) so M=1 beats cold 450 ms wide verify.
    for _ in 0..super::COST_SAMPLES {
        let g = ctrl.generate(0, 4096, true);
        assert_eq!(g, 0);
        ctrl.timed(TimedLaunch::Target, dur(85), 1, 1);
        ctrl.committed(&[TokenId(10)]);
    }

    // Now regime warms up: wider verify takes 140 ms (3+ tokens in 148 ms >> 11.8 tok/s).
    // Within 6 rounds, a bounded trial must probe wider and immediately exit M=1.
    let mut exited_m1 = false;
    for _ in 0..8 {
        let g = ctrl.generate(3, 4096, true);
        if g > 0 {
            ctrl.drafted(g, &block3[..g], None);
            ctrl.timed(TimedLaunch::Draft, dur(8), 1, g);
            let v = ctrl.verify(3);
            ctrl.timed(TimedLaunch::Target, dur(140), 1, 1 + v);
            ctrl.committed(&[TokenId(10), TokenId(11), TokenId(12), TokenId(13)][..=v]);
            // Verify subsequent round stays out of M=1.
            let next_g = ctrl.generate(3, 4096, true);
            if next_g > 0 {
                exited_m1 = true;
                break;
            }
            ctrl.timed(TimedLaunch::Target, dur(85), 1, 1);
            ctrl.committed(&[TokenId(10)]);
        } else {
            ctrl.timed(TimedLaunch::Target, dur(85), 1, 1);
            ctrl.committed(&[TokenId(10)]);
        }
    }
    assert!(exited_m1, "DraftController must exit M=1 within a few rounds once wider verify warms up");

    // Part B: When wider verify remains genuinely slow (450 ms vs 85 ms plain),
    // M=1 stays dominant and trials back off exponentially.
    let slow_load = Arc::new(DraftLoad::default());
    slow_load.observe_streamed(Some(prior));
    // Seed slow wider verify at BOTH ladder widths (rows=2 and rows=4 at 450 ms)
    // and fast plain M=1 (85 ms) so M=1 is genuinely faster across all widths.
    let mut slow_ctrl = DraftController::new(3, Arc::clone(&slow_load));
    slow_ctrl.ladder = vec![1, 3];
    for limit in [1usize, 3usize] {
        for _ in 0..super::COST_SAMPLES {
            let g = slow_ctrl.generate(limit, 4096, true);
            if g > 0 {
                slow_ctrl.drafted(g, &block3[..g], None);
                slow_ctrl.timed(TimedLaunch::Draft, dur(8), 1, g);
                let v = slow_ctrl.verify(limit);
                slow_ctrl.timed(TimedLaunch::Target, dur(450), 1, 1 + v);
                slow_ctrl.committed(&[TokenId(10), TokenId(11), TokenId(12), TokenId(13)][..=v]);
            } else {
                slow_ctrl.timed(TimedLaunch::Target, dur(85), 1, 1);
                slow_ctrl.committed(&[TokenId(10)]);
            }
        }
    }
    for _ in 0..super::COST_SAMPLES {
        let _ = slow_ctrl.generate(0, 4096, true);
        slow_ctrl.timed(TimedLaunch::Target, dur(85), 1, 1);
        slow_ctrl.committed(&[TokenId(10)]);
    }
    let mut plain_rounds = 0usize;
    let mut trial_rounds = 0usize;
    for _ in 0..30 {
        let g = slow_ctrl.generate(3, 4096, true);
        if g > 0 {
            trial_rounds += 1;
            slow_ctrl.drafted(g, &block3[..g], None);
            slow_ctrl.timed(TimedLaunch::Draft, dur(8), 1, g);
            let v = slow_ctrl.verify(3);
            slow_ctrl.timed(TimedLaunch::Target, dur(450), 1, 1 + v);
            slow_ctrl.committed(&[TokenId(10), TokenId(11), TokenId(12), TokenId(13)][..=v]);
        } else {
            plain_rounds += 1;
            slow_ctrl.timed(TimedLaunch::Target, dur(85), 1, 1);
            slow_ctrl.committed(&[TokenId(10)]);
        }
    }
    assert!(
        plain_rounds >= 24 && trial_rounds <= 6,
        "M=1 must dominate with exponential backoff when wider verify stays slow (plain={plain_rounds}, trials={trial_rounds})"
    );
}

/// Regression for Sparky `185534`: cold single-sample (`len = 1`) warmup spikes on
/// rounds 1..3 (`verify[6] = 0.6319 s`, `verify[4] = 0.5591 s`, `verify[2] = 0.2392 s`)
/// with `verify[1]` settling warm at `0.049 s` on round 4+ and `right = [1.0; 5]`
/// must NOT permanently lock `DraftController` into `generated = 0` (`M = 1`):
/// once `verify[1]` is proven and `WARMUP_DRIFT_ROUNDS` elapse, unproven cold
/// samples expire for re-probe so `DraftController` escapes `M = 1` within a few
/// rounds and proves warm `verify[6]`.
#[test]
fn sparky_185534_cold_single_sample_verify_escapes_m1_lockout() {
    let dur_us = |us: u64| Some(LaunchDuration { duration: Duration::from_micros(us), covering: false });
    let block5 = [TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5)];
    let commit6 = [TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5), TokenId(6)];

    let load = Arc::new(DraftLoad::default());
    let mut ctrl = DraftController::new(5, load.clone());
    ctrl.ladder = vec![1, 5];

    // Round 1: cold verify[6] = 631.9 ms, cold draft[5] = 218.7 ms (100% accepted).
    let g = ctrl.generate(5, 64, true);
    assert_eq!(g, 5);
    ctrl.timed(TimedLaunch::Draft, dur_us(218_700), 1, g);
    ctrl.drafted(g, &block5, None);
    let v = ctrl.verify(5);
    assert_eq!(v, 5);
    ctrl.timed(TimedLaunch::Target, dur_us(631_900), 1, 1 + v);
    ctrl.committed(&commit6);

    // Round 2: cold verify[4] = 559.1 ms, draft[5] = 94.7 ms (100% accepted).
    let g = ctrl.generate(5, 70, true);
    assert_eq!(g, 5);
    ctrl.timed(TimedLaunch::Draft, dur_us(94_700), 1, g);
    ctrl.drafted(g, &block5, None);
    let v = ctrl.verify(5);
    assert_eq!(v, 3);
    ctrl.timed(TimedLaunch::Target, dur_us(559_100), 1, 1 + v);
    ctrl.committed(&commit6[..=v]);

    // Round 3: cold verify[2] = 239.2 ms, draft[1] = 37.6 ms (100% accepted).
    let g = ctrl.generate(5, 74, true);
    assert_eq!(g, 1);
    ctrl.timed(TimedLaunch::Draft, dur_us(37_600), 1, g);
    ctrl.drafted(g, &block5[..1], None);
    let v = ctrl.verify(5);
    assert_eq!(v, 1);
    ctrl.timed(TimedLaunch::Target, dur_us(239_200), 1, 1 + v);
    ctrl.committed(&commit6[..=v]);

    // Rounds 4+: target is warm (`verify[1] = 49 ms`, `verify[6] = 110 ms`, `draft[5] = 15 ms`).
    // Even if `DraftController` briefly drops to `generated = 0` while `verify[1]` proves warm,
    // it MUST re-probe and escape back to `generated = 5, verified = 5` within a few rounds.
    let mut escaped_at: Option<usize> = None;
    let mut wide_rounds = 0usize;
    for r in 4..=20 {
        let pos = 74 + r;
        let g = ctrl.generate(5, pos, true);
        if g > 0 {
            ctrl.timed(TimedLaunch::Draft, dur_us(if g == 5 { 15_000 } else { 8_000 }), 1, g);
            ctrl.drafted(g, &block5[..g], None);
            let v = ctrl.verify(5);
            let target_us = match v {
                5 => 110_000,
                3 => 90_000,
                1 => 65_000,
                _ => 49_000,
            };
            ctrl.timed(TimedLaunch::Target, dur_us(target_us), 1, 1 + v);
            ctrl.committed(&commit6[..=v]);
            if g == 5 && v == 5 {
                escaped_at.get_or_insert(r);
                wide_rounds += 1;
            }
        } else {
            ctrl.timed(TimedLaunch::Target, dur_us(49_000), 1, 1);
            ctrl.committed(&[TokenId(99)]);
        }
    }
    assert!(
        escaped_at.is_some_and(|r| r <= 12),
        "DraftController must escape M=1 cold-warmup lockout within a few rounds (escaped_at={escaped_at:?}, wide_rounds={wide_rounds})"
    );
    assert!(
        wide_rounds >= 8,
        "after warm re-probe confirms verify[6]=110 ms, DraftController must stay at (G=5, V=5) (wide_rounds={wide_rounds})"
    );
}

#[test]
fn page_hinkley_drift_detector_drops_cold_samples_immediately_on_regime_shift() {
    let mut d = super::Durations::default();
    // Establish a cold 90 ms baseline (3 samples).
    d.record(1, 0.090, false);
    d.record(2, 0.092, false);
    d.record(3, 0.091, false);
    assert!(d.proven());
    assert!((d.cost() - 0.091).abs() < 1e-9);
    // A genuine warm 15 ms sample triggers Page-Hinkley drift detection and
    // immediately drops the stale 90 ms samples (no 100-round wait).
    d.record(4, 0.015, false);
    assert!(
        (d.cost() - 0.015).abs() < 1e-9,
        "expected immediate shift to 15 ms, got {}",
        d.cost()
    );
    assert!(!d.proven(), "post-drift width re-proves cleanly from the new regime");
}

/// Regression for RTX 5090 `7caf09`: a single lucky low-miss MoE token
/// (25-40% faster than the 3-sample baseline) must NOT trigger false downward
/// drift or drop the proven 3-sample median; only a sustained shift (>= 2
/// consecutive faster samples) or a >2.5x cold-to-warm cliff resets.
#[test]
fn single_lucky_low_miss_moe_token_does_not_trigger_false_downward_drift() {
    let mut d = super::Durations::default();
    d.record(1, 0.156, false);
    d.record(2, 0.160, false);
    d.record(3, 0.152, false);
    assert!(d.proven());
    assert!((d.cost() - 0.156).abs() < 1e-9);

    // One lucky low-miss token (100 ms, 36% below 156 ms) must preserve the
    // proven 3-sample median without resetting.
    d.record(4, 0.100, false);
    assert!(d.proven(), "single low-miss token must not drop proven 3-sample window");
    assert!(
        (d.cost() - 0.152).abs() < 1e-9,
        "median must remain 152 ms after one lucky token, got {}",
        d.cost()
    );

    // A second consecutive 100 ms sample confirms a sustained regime speedup
    // and triggers Page-Hinkley downward drift.
    d.record(5, 0.100, false);
    assert!(
        (d.cost() - 0.100).abs() < 1e-9,
        "sustained 2-sample speedup must shift immediately to 100 ms, got {}",
        d.cost()
    );
}

/// Regression test for Sparky `799cfd` Block 0 lockout:
/// When every measured non-plain width is unproven and strictly predates a
/// fresh proven `plain` (`verify[1] = 50.2 ms` at r13..15 vs `verify[6] = 229.1 ms`
/// at r1 and `draft[5] = [101.4, 43.9] ms` at r0..1) while another unproven
/// width (`verify[2] = 147 ms`) shows super-linear cold inflation, the cold
/// unproven samples are structurally superseded so `DraftController` re-probes
/// warm `M = 6` instead of locking on `M = 1`.
#[test]
fn sparky_799cfd_b0_unproven_cold_entries_do_not_lock_out_drafting() {
    use std::collections::BTreeMap;
    let mut target_costs = BTreeMap::new();
    let mut tc = super::TargetCosts::default();
    tc.insert_pure(1, super::Durations::settled(&[(13, 0.0516), (14, 0.0502), (15, 0.0499)]));
    tc.insert_pure(2, super::Durations::settled(&[(3, 0.1470)]));
    tc.insert_pure(4, super::Durations::settled(&[(2, 0.2159)]));
    tc.insert_pure(6, super::Durations::settled(&[(1, 0.2291)]));
    target_costs.insert((TargetRegimeId(None), 4096, 1), tc);

    let mut draft_costs = BTreeMap::new();
    let mut dc = BTreeMap::new();
    dc.insert(1, super::Durations::settled(&[(2, 0.0199), (3, 0.0184)]));
    dc.insert(5, super::Durations::settled(&[(0, 0.1014), (1, 0.0439)]));
    draft_costs.insert((DraftRegimeId(None), 4096, 1), dc);

    let costs = super::RoundCosts::from_parts(&draft_costs, &target_costs, None, None, false, 15, 4096, 1, Some(false));
    assert!(
        (costs.verify(6) - 0.0502).abs() < 1e-9,
        "unproven cold verify[6] must be superseded under warm plain (got {})",
        costs.verify(6)
    );
    assert!(
        costs.draft(5) < 1e-9,
        "unproven cold draft[5] must be superseded under warm plain (got {})",
        costs.draft(5)
    );
}

#[test]
fn verify_widths_retains_native_and_tail_widths_in_top_row_class() {
    let ctrl7 = DraftController::with_lookahead_tail(5, 7, Arc::new(DraftLoad::default()));
    assert_eq!(ctrl7.verify_widths(7, true), vec![0, 1, 3, 5, 6, 7]);
    assert_eq!(ctrl7.verify_widths(7, false), vec![0, 1, 3, 7]);
    let ctrl5 = DraftController::with_lookahead_tail(5, 5, Arc::new(DraftLoad::default()));
    assert_eq!(ctrl5.verify_widths(5, true), vec![0, 1, 3, 5]);
    let ctrl15 = DraftController::new(15, Arc::new(DraftLoad::default()));
    assert_eq!(ctrl15.verify_widths(15, true), vec![0, 1, 3, 7, 15]);
}

/// Regression for Sparky `25bbb4` B1: when `choose()` triggers a `look` at
/// `generated = 7` while `verify(8)` is still unproven (e.g. only 1 cold sample
/// at round 1) and a pessimistic prior makes `v = 3` look faster, `verify()`
/// must still verify `max_v = 7` on that look round so `verify(8)` actually
/// collects live measurements instead of staying locked at `v = 3` forever.
#[test]
fn look_round_verifies_unproven_wider_width_instead_of_downgrading() {
    let load = Arc::new(DraftLoad::default());
    {
        let mut state = load.lock();
        state.rounds = 50;
        let mut tc = super::TargetCosts::default();
        tc.insert_pure(4, super::Durations::settled(&[(47, 0.088), (48, 0.089), (49, 0.088)]));
        tc.insert_pure(8, super::Durations::settled(&[(1, 0.208)]));
        state.target_costs.insert((TargetRegimeId(None), 4096, 1), tc);
        let mut dc = std::collections::BTreeMap::new();
        dc.insert(3, super::Durations::settled(&[(47, 0.010), (48, 0.010), (49, 0.010)]));
        dc.insert(7, super::Durations::settled(&[(32, 0.012), (39, 0.012), (44, 0.012)]));
        state.draft_costs.insert((DraftRegimeId(None), 4096, 1), dc);
        // Pessimistic prior for M=8 relative to M=4 so scorer prefers v=3.
        let mut prior = StreamedVerifyPrior::default();
        prior.verify_seconds = vec![0.050, 0.065, 0.078, 0.090, 0.115, 0.140, 0.165, 0.190];
        prior.compute_seconds = prior.verify_seconds.clone();
        state.verify_prior = Some(prior);
    }
    let mut ctrl = DraftController::new(7, load);
    ctrl.context_class = 4096;
    ctrl.choice = super::RoundChoice { generated: 7, verified: 0, look: true };
    ctrl.drafted = Some(vec![0.96, 0.90, 0.85, 0.50, 0.40, 0.40, 0.30]);
    let verified = ctrl.verify(7);
    assert_eq!(
        verified, 7,
        "look round with unproven verify(8) must verify max_v=7 to measure it"
    );
}

/// Owner #3 acceptance test:
/// 1. Mixed `F = 0` (`K=7, F=0, padded=8`) and `F > 0` (`K=5, F=2, padded=8`)
///    passes on the SAME padded width (`8`) record into strictly isolated
///    `TargetTimingKey` buckets — `F > 0` never contaminates pure `verify(8)`!
/// 2. Budget/stop truncation shortens `PassShape` BEFORE forming the final
///    `TargetTimingKey` (a planned `(K=5, F=2)` truncated to `4` logical rows
///    records under `(compulsory=4, front=0, padded=4)` instead of `(6, 2, 8)`).
/// 3. Separate `TargetRegimeId` vs `DraftRegimeId` ensures a minor target bank
///    resize (`TargetRegimeId(Some(1)) -> TargetRegimeId(Some(2))`) invalidates
///    old target timings while preserving resident-drafter `DraftRegimeId(None)`
///    measurements.
#[test]
fn owner3_mixed_f0_and_f_gt_0_on_same_padded_width_and_truncation_isolate_timing_keys() {
    use std::time::Duration;
    let load = Arc::new(DraftLoad::default());
    let mut prior1 = StreamedVerifyPrior::default();
    prior1.regime_epoch = 1;
    prior1.verify_seconds = vec![0.050, 0.065, 0.078, 0.090, 0.105, 0.115, 0.125, 0.135];
    prior1.compute_seconds = prior1.verify_seconds.clone();
    load.observe_streamed(Some(prior1));

    let mut ctrl = DraftController::new(7, load.clone());
    ctrl.context_class = 4096;

    // Record a resident draft(7) sample (`DraftRegimeId(None)`).
    ctrl.choice = RoundChoice { generated: 7, verified: 7, look: false };
    ctrl.timing.expected = super::ExpectedLaunch::Draft(7);
    ctrl.timed(
        TimedLaunch::Draft,
        Some(LaunchDuration::settled(Duration::from_millis(12))),
        1,
        7,
    );

    // 1. Pure verify pass (`K=7, F=0, padded=8`) at 130 ms.
    let pure_plan = crate::DecodePassPlan {
        pass_id: crate::PassId { request: magnitude_executor::RequestId(1), generation: 0, pass: 1 },
        generated: 7,
        verify: 7,
        front: 0,
        idle_front: 0,
        reserved_capacity: 8,
        pricing: crate::PassPricing {
            draft_seconds: 0.012,
            compute_seconds: 0.130,
            compulsory_io_seconds: 0.0,
            speculative_traffic_seconds: 0.0,
            displacement_seconds: 0.0,
            ddr_contention_seconds: 0.0,
            host_overhead_seconds: 0.0,
            front_credit_seconds: 0.0,
            total_round_seconds: 0.142,
            expected_tokens: 6.0,
            rate_tps: 42.0,
        },
    };
    ctrl.sealed_plan = Some(pure_plan);
    ctrl.timing.expected = super::ExpectedLaunch::Target;
    ctrl.timed(
        TimedLaunch::Target,
        Some(LaunchDuration::settled(Duration::from_millis(130))),
        1,
        8,
    );

    // 2. Mixed pass (`K=5, F=2, padded=8` — SAME padded class 8!) at 95 ms.
    let mixed_plan = crate::DecodePassPlan {
        verify: 5,
        front: 2,
        ..pure_plan
    };
    ctrl.sealed_plan = Some(mixed_plan);
    ctrl.choice = RoundChoice { generated: 7, verified: 5, look: false };
    ctrl.timing.expected = super::ExpectedLaunch::Target;
    ctrl.timed(
        TimedLaunch::Target,
        Some(LaunchDuration::settled(Duration::from_millis(95))),
        1,
        8,
    );

    // 3. Budget-truncated pass: planned `(K=5, F=2, logical=8)`, actually
    //    issued with `rows = 4` -> truncated to `(compulsory=4, front=0, padded=4)`
    //    BEFORE forming the timing key!
    ctrl.sealed_plan = Some(mixed_plan);
    ctrl.timing.expected = super::ExpectedLaunch::Target;
    ctrl.timed(
        TimedLaunch::Target,
        Some(LaunchDuration::settled(Duration::from_millis(82))),
        1,
        4,
    );

    let measured = ctrl.measured();
    let pure8 = TargetTimingKey::pure(8);
    let mixed8 = TargetTimingKey::new(6, 2, 8);
    let trunc4 = TargetTimingKey::pure(4);
    assert!(
        (measured.outcome_seconds(pure8).unwrap() - 0.130).abs() < 1e-6,
        "pure (K=7, F=0, padded=8) must stay 130ms, uncontaminated by mixed F=2"
    );
    assert!(
        (measured.outcome_seconds(mixed8).unwrap() - 0.095).abs() < 1e-6,
        "mixed (K=5, F=2, padded=8) must record in its own isolated TargetTimingKey bucket"
    );
    assert!(
        (measured.outcome_seconds(trunc4).unwrap() - 0.082).abs() < 1e-6,
        "truncated pass must record under its post-truncation pure(4) key"
    );
    assert_eq!(pure8.physical_padded_class, mixed8.physical_padded_class);
    assert_ne!(pure8, mixed8);

    // 4. Target bank resize (`TargetRegimeId(Some(1)) -> TargetRegimeId(Some(2))`)
    //    invalidates old target timings while preserving resident-draft `DraftRegimeId(None)`.
    let mut prior2 = StreamedVerifyPrior::default();
    prior2.regime_epoch = 2;
    prior2.verify_seconds = vec![0.050, 0.065, 0.078, 0.090, 0.105, 0.115, 0.125, 0.135];
    prior2.compute_seconds = prior2.verify_seconds.clone();
    load.observe_streamed(Some(prior2));

    let after_resize = ctrl.measured();
    assert!(after_resize.outcome_seconds(pure8).is_none());
    assert!(after_resize.outcome_seconds(mixed8).is_none());
    assert!(
        after_resize.draft.contains_key(&7),
        "resident draft_costs under DraftRegimeId(None) must survive target bank resize"
    );
}

/// Reproduces `795c09` B0 on Sparky: a single cold first-launch `draft(7)`
/// spike (`180 ms`) followed by a warm `42.8 ms` (`4.2x` faster) must trigger
/// `cold_to_warm_cliff` immediately at `count == 1` and evict the `180 ms`
/// outlier instead of averaging `(180 + 42.8)/2 = 111.4 ms` and permanently
/// locking out drafting at `M = 1`.
#[test]
fn cold_first_draft_spike_evicted_immediately_on_warm_cliff() {
    let mut d = super::Durations::default();
    d.record(0, 0.180, false);
    assert!((d.cost() - 0.180).abs() < 1e-6);
    d.record(1, 0.0428, false);
    assert_eq!(d.len, 1, "4.2x cold-to-warm cliff must evict the cold 180 ms first sample immediately");
    assert!(
        (d.cost() - 0.0428).abs() < 1e-6,
        "cost after cold-to-warm cliff must be 42.8 ms, not the 111.4 ms mean: got {}",
        d.cost()
    );
}



/// Regression for `#321`: cold banked DSpark rounds (`draft_costs` proven slow
/// at ~680-813 ms while plain `M = 1` settles warm at ~84 ms) previously left
/// `look == None`, disabling `plain_escape_trial` while `draft_costs` never
/// expired past `STALE_ROUNDS` — locking drafting off for 2,018+ steps in that
/// context class.
///
/// With the fix:
/// 1. `plain_escape_trial` still probes the narrowest legal width with
///    exponential backoff when `look == None` due to cold draft/verify prices,
///    and immediately exits `M = 1` once the banked drafter warms up.
/// 2. `draft_costs` and `switch` durations expire past `STALE_ROUNDS` on read
///    just like non-plain `verify` durations.
/// 3. `DraftCensus { banked: true, .. }` makes `LaunchPrices::is_draft_banked()`
///    true so bank `regime_epoch` changes prune `draft_costs`.
#[test]
fn cold_banked_draft_costs_do_not_permanently_lock_out_drafting() {
    use magnitude_cost_model::{
        Census, DraftCensus, DraftMethod, DraftWidthCensus, Kind, LaunchCounts,
        LaunchPrices, TargetCensus,
    };
    use seismic_measure::pricing::{Bytes, Figures, Flops, Format, Rates, Storage, Work};

    const BF16: Format = Format("bf16");
    let dur = |ms: u64| Some(LaunchDuration { duration: Duration::from_millis(ms), covering: false });

    let rates = Rates {
        activation: BF16,
        weights: Storage::ALL
            .iter()
            .map(|&storage| (storage, BF16, 300e9))
            .collect(),
        flops: vec![(BF16, 60e12)],
        history: Vec::new(),
        launch: 5e-6,
        decode: None,
    };
    let figures = Figures {
        rates,
        composition: Ok(1.0),
        step_pipelined: 50e-6,
        step_round_trip: 200e-6,
    };
    let census_of = |bytes: u64| {
        let work = Work {
            weights: vec![Bytes { format: BF16, bytes }],
            row_flops: vec![Flops { format: BF16, flops: bytes * 2 }],
            ..Work::default()
        };
        Census::new(vec![(Kind { work, launches: LaunchCounts::new(vec![Ok(1); 8]) }, None)], 0, 8)
    };
    let banked_prices = LaunchPrices::with_draft(
        TargetCensus::Banked {
            resident: census_of(9_000_000_000),
            streamed: census_of(2_000_000_000),
        },
        Some(DraftCensus {
            method: DraftMethod::Block,
            widths: vec![
                DraftWidthCensus { proposals: 1, rows_per_sequence: 2, census: census_of(900_000_000) },
                DraftWidthCensus { proposals: 3, rows_per_sequence: 4, census: census_of(900_000_000) },
            ],
            max_proposals: 3,
            banked: true,
        }),
        figures,
        false,
    );
    assert!(
        banked_prices.is_draft_banked(),
        "DraftCensus::banked == true must mark LaunchPrices::is_draft_banked()"
    );

    let prior = StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.084, 0.120, 0.160, 0.200],
        compute_seconds: vec![0.020, 0.025, 0.030, 0.035],
        io_seconds: vec![0.084, 0.120, 0.160, 0.200],
        accepts: vec![Some(0.75), Some(0.56), Some(0.42)],
        stand: Some(0.75),
        ..Default::default()
    };

    let load = Arc::new(DraftLoad::default());
    load.observe_launch_prices(Some(banked_prices));
    load.observe_streamed(Some(prior.clone()));

    let mut ctrl = DraftController::new(3, Arc::clone(&load));
    ctrl.ladder = vec![1, 3];
    let block3 = [TokenId(10), TokenId(11), TokenId(12)];
    let commit4 = [TokenId(10), TokenId(11), TokenId(12), TokenId(13)];
    let pos = 14_010; // context class 16384

    // Poison BOTH draft_costs[1] and draft_costs[3] to COST_SAMPLES=3 with slow cold
    // banked DSpark durations (680-813 ms) while plain M=1 runs warm at 84 ms.
    for limit in [1usize, 3usize] {
        for ms in [813u64, 720, 681] {
            let g = ctrl.generate(limit, pos, true);
            if g > 0 {
                ctrl.timed(TimedLaunch::Draft, dur(ms), 1, g);
                ctrl.drafted(g, &block3[..g], None);
                let v = ctrl.verify(limit);
                ctrl.timed(TimedLaunch::Target, dur(140), 1, 1 + v);
                ctrl.committed(&commit4[..=v]);
            } else {
                ctrl.timed(TimedLaunch::Target, dur(84), 1, 1);
                ctrl.committed(&[TokenId(10)]);
            }
        }
    }
    for _ in 0..super::COST_SAMPLES {
        let g = ctrl.generate(0, pos, true);
        assert_eq!(g, 0);
        ctrl.timed(TimedLaunch::Target, dur(84), 1, 1);
        ctrl.committed(&[TokenId(10)]);
    }

    // Now the bank warms up: DSpark drops to 25 ms and verify to 120-160 ms.
    // Even with cold proven draft_costs in class 16384, drafting MUST resume
    // promptly (within 15 rounds, not locked out for 2,018 steps).
    let mut resumed_rounds = 0usize;
    for step in 0..25 {
        let g = ctrl.generate(3, pos + step, true);
        if g > 0 {
            resumed_rounds += 1;
            ctrl.timed(TimedLaunch::Draft, dur(25), 1, g);
            ctrl.drafted(g, &block3[..g], None);
            let v = ctrl.verify(3);
            ctrl.timed(TimedLaunch::Target, dur(if v >= 3 { 160 } else { 120 }), 1, 1 + v);
            ctrl.committed(&commit4[..=v]);
        } else {
            ctrl.timed(TimedLaunch::Target, dur(84), 1, 1);
            ctrl.committed(&[TokenId(10)]);
        }
    }
    assert!(
        resumed_rounds >= 10,
        "DraftController must escape cold-draft lockout once banked drafter warms up (resumed_rounds={resumed_rounds})"
    );

    // Also verify regime_epoch transition prunes draft_costs when DraftCensus::banked == true.
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 2,
        ..prior
    }));
    assert!(
        load.lock().draft_costs.is_empty(),
        "regime_epoch change must prune draft_costs when DraftCensus::banked == true"
    );

    // Also verify stale proven draft_costs expire past STALE_ROUNDS on read.
    {
        let mut state = load.lock();
        state.rounds = 200;
        state
            .draft_costs
            .entry((super::DraftRegimeId(Some(2)), 16384, 1))
            .or_default()
            .insert(3, super::Durations::settled(&[(1, 0.800), (2, 0.750), (3, 0.700)]));
        let costs = RoundCosts::of(&state, 16384, 1, None);
        assert!(
            costs.draft(3) < 0.100,
            "stale proven draft_costs (> STALE_ROUNDS old) must expire to prior, got {}",
            costs.draft(3)
        );
    }
}

/// Reproduces the `c02ec0` block-0 `ver=3` lock on DGX Spark GB10:
/// - Early rounds observe `generated=7` with 1-2 misses at depths 4..7 (leaving
///   depth 7 at `0.00` — an absorbing zero under multiplicative scaling).
/// - Subsequent steady-state rounds run `generated=3` with high acceptance
///   (`~0.90, 0.80, 0.72`) so `active_usual` catches up to `active_est`.
/// - `right()` must smoothly decay stale unscored depths 4..7 toward the live
///   prefix's geometric survival continuation (`active_est * p^(d - active_depth)`)
///   so depth 7 escapes `0.00` and wider widths re-open, while a low-acceptance
///   prefix stays narrow.
#[test]
fn stale_unscored_deeper_depths_decay_toward_live_prefix_geometric_continuation() {
    let run_round = |ctrl: &mut DraftController, width: usize, accepted: usize| {
        let drafted: Vec<TokenId> = (1..=width).map(|i| TokenId(i as u32)).collect();
        ctrl.drafted(width, &drafted, None);
        ctrl.verify(width);
        let mut committed = drafted[..accepted].to_vec();
        committed.push(TokenId(999)); // bonus / mismatch token
        ctrl.committed(&committed);
    };

    // Shared realistic load where wider drafts pay off when deeper acceptance
    // is high, and lose when deeper depths fail (0% acceptance).
    let seed_load = |load: &Arc<DraftLoad>| {
        load.observe_streamed(Some(StreamedVerifyPrior {
            regime_epoch: 1,
            verify_seconds: vec![0.050, 0.055, 0.060, 0.065, 0.070, 0.075, 0.080, 0.085],
            ..Default::default()
        }));
        let mut state = load.lock();
        let draft_map = state.draft_costs.entry((DraftRegimeId(None), 1024, 1)).or_default();
        for w in 1..=7 {
            draft_map.insert(w, super::Durations::settled(&[(1, 0.005 * w as f64)]));
        }
        let target_map = state.target_costs.entry((TargetRegimeId(Some(1)), 1024, 1)).or_default();
        for rows in 1..=8 {
            target_map.insert_pure(rows, super::Durations::settled(&[(1, 0.050 + 0.005 * (rows - 1) as f64)]));
        }
    };
    let make_load = || {
        let load = Arc::new(DraftLoad::default());
        seed_load(&load);
        load
    };

    // History A (sparse failing tail: blocks = 2 < COST_SAMPLES):
    // Two early g=7 rounds accept 3 and 0 -> depth 7 starts at 0.00.
    // After 30 steady-state g=3 rounds accepting 3/3, stale unproven depths
    // 4..7 recover toward geometric survival and the width chooser re-opens > 3.
    let sparse_load = make_load();
    let mut sparse = DraftController::new(7, Arc::clone(&sparse_load));
    run_round(&mut sparse, 7, 3);
    run_round(&mut sparse, 7, 0);
    assert_eq!(sparse.right()[6], 0.0, "depth 7 starts at 0.0 after early misses");
    for _ in 0..29 {
        run_round(&mut sparse, 3, 3);
    }
    run_round(&mut sparse, 3, 2);
    let r = sparse.right();
    assert!(r[2] > 0.80, "active prefix depth 3 should be high, got {}", r[2]);
    assert!(
        r[6] > 0.50,
        "sparse unproven depth 7 must recover toward live geometric continuation, got {r:?}"
    );
    assert!(r[3] >= r[4] && r[4] >= r[5] && r[5] >= r[6], "monotone survival curve: {r:?}");
    let sparse_width = sparse.generate(7, 1024, true);
    assert!(
        sparse_width > 3 && !sparse.choice().look,
        "steady-state width chooser must re-open wider drafts after sparse early tail miss (got gen={sparse_width}, look={})",
        sparse.choice().look
    );
    // A fresh rejection at the re-opened wider depth spends the probe (`blocks`
    // reaches `COST_SAMPLES` and `unscored_rounds` resets to 0), dropping depth
    // 4..7 back to 0.0 and immediately stopping wider verification (and dropping
    // generation back to <= 3 once the 1-round `kept` hysteresis expires).
    run_round(&mut sparse, sparse_width, 3);
    seed_load(&sparse_load); // preserve synthetic step costs (test round took ~1us wall time)
    assert_eq!(
        sparse.right()[6],
        0.0,
        "fresh rejection at re-opened wider depth must spend the probe"
    );
    let _ = sparse.generate(7, 1024, true);
    assert!(
        sparse.choice().verified <= 3 && !sparse.choice().look,
        "fresh rejection must immediately stop wider verification (got choice={:?}, right={:?})",
        sparse.choice(),
        sparse.right()
    );
    let next_ver = sparse.choice().verified;
    run_round(&mut sparse, next_ver, next_ver);
    seed_load(&sparse_load);
    let after_kept = sparse.generate(7, 1024, true);
    assert!(
        after_kept <= 3 && sparse.choice().verified <= 3 && !sparse.choice().look,
        "steady-state generation and verification must stay <= 3 after probe rejection (got gen={after_kept}, choice={:?})",
        sparse.choice()
    );

    // History C (observed positive sparse tail: `est > 0.0`, `blocks = 2 < COST_SAMPLES`):
    // One accept + one reject at depth 6/7 leaves a positive measured estimate
    // (~0.25..0.50). When the active prefix stays at steady state (no upward
    // regime shift), the positive tail MUST NOT be inflated toward optimistic
    // prefix geometric survival (preventing M5 Pro d6/d7 over-probing).
    let mut pos_tail = DraftController::new(7, make_load());
    run_round(&mut pos_tail, 7, 7);
    run_round(&mut pos_tail, 7, 3);
    let initial_d7 = pos_tail.right()[6];
    assert!(
        initial_d7 > 0.0 && initial_d7 < 0.6,
        "positive sparse tail should start at measured positive estimate, got {initial_d7}"
    );
    for _ in 0..30 {
        run_round(&mut pos_tail, 3, 3);
    }
    // Lower active prefix slightly so `active_est <= active_usual` (no upward shift).
    run_round(&mut pos_tail, 3, 2);
    let r_pos = pos_tail.right();
    assert!(
        r_pos[6] <= initial_d7 + 1e-9,
        "observed positive sparse tail must NOT be inflated upward by geometric continuation: initial={initial_d7}, after={}",
        r_pos[6]
    );

    // History B (well-observed failing tail: blocks = 100 >= COST_SAMPLES):
    // 100 g=7 rounds accepting 3/7 prove depths 4..7 conditionally fail (0.00).
    // Even after the exact same 30 width-3 prefix rounds as History A,
    // well-observed depth 4 must NOT be lifted to prefix geometric survival and
    // the steady-state width chooser must stay suppressed at <= 3 (unlike History A).
    let mut proven = DraftController::new(7, make_load());
    for _ in 0..100 {
        run_round(&mut proven, 7, 3);
    }
    for _ in 0..29 {
        run_round(&mut proven, 3, 3);
    }
    run_round(&mut proven, 3, 2);
    let rp = proven.right();
    assert!(rp[2] > 0.80, "active prefix depth 3 should be high, got {}", rp[2]);
    assert!(
        rp[3] < 0.01,
        "well-observed 100-failure depth 4 must stay suppressed near 0, got {rp:?}"
    );
    let mut proven_width = proven.generate(7, 1024, true);
    if proven.choice().look {
        // Consume the single periodic look (`look_seconds >= lost`); the
        // immediate next steady-state choice (`look == false`) must stay <= 3.
        run_round(&mut proven, proven_width, 3);
        proven_width = proven.generate(7, 1024, true);
    }
    assert!(
        proven_width <= 3 && !proven.choice().look,
        "steady-state width chooser must stay <= 3 when depth 4 is a well-observed 100-failure tail (got gen={proven_width}, look={})",
        proven.choice().look
    );

    // Conversely, on a low-acceptance prefix (0/3 accepted for 30 rounds), stale
    // deeper depths must NOT be inflated.
    let mut low = DraftController::new(7, make_load());
    run_round(&mut low, 7, 7);
    for _ in 0..30 {
        run_round(&mut low, 3, 0);
    }
    let rl = low.right();
    assert!(rl[2] < 0.15, "low-acceptance prefix depth 3 should be low, got {}", rl[2]);
    assert!(rl[6] < 0.05, "low-acceptance prefix must keep stale depth 7 near 0, got {rl:?}");
}

/// Whole-bank resident MoE loads (`launch_prices.is_banked() == true` while
/// `verify_prior == None`, because `serving_heap::streamed_verify_prior` returns
/// `None` when all routed experts fit in RAM, e.g. Qwen4 35B-A3B on 64 GB / 128 GB)
/// must still settle `plain` (`COST_SAMPLES = 3`) after a single cold `V(1)` spike
/// and adapt dynamically in both directions:
/// - When disk-backed n-gram table misses make wide verify slower (`V(16) = 95 ms`,
///   `D(15) = 15 ms`, ~1.71 committed tokens -> ~15.5..23.6 tok/s) than steady
///   `V(1) = 26 ms` (~38.5 tok/s), the controller settles `V(1)` and disables
///   drafting (`generated == 0`), even if the first `V(1)` probe hit a cold 120 ms fault.
/// - On a host with fast RAM-cached / high-IOPS lookups (`V(16) = 32 ms`, `D(15) = 8 ms`
///   -> ~43..75 tok/s > `V(1) = 26 ms`), the exact same controller keeps drafting enabled.
#[test]
fn whole_bank_resident_moe_without_verify_prior_settles_plain_and_adapts_on_any_hardware() {
    use magnitude_cost_model::{
        Census, DraftCensus, DraftMethod, DraftWidthCensus, Kind, LaunchCounts, LaunchPrices,
        TargetCensus,
    };
    use seismic_measure::pricing::{Bytes, Figures, Flops, Format, Rates, Storage, Work};

    const BF16: Format = Format("bf16");
    const Q4K: Format = Format("q4k");

    let make_banked_prices = || {
        let rates = Rates {
            activation: BF16,
            weights: Storage::ALL
                .iter()
                .flat_map(|&storage| [(storage, BF16, 300e9), (storage, Q4K, 300e9)])
                .collect(),
            flops: vec![(BF16, 60e12), (Q4K, 60e12)],
            history: Vec::new(),
            launch: 5e-6,
            decode: None,
        };
        let figures = Figures {
            rates,
            composition: Ok(1.0),
            step_pipelined: 50e-6,
            step_round_trip: 200e-6,
        };
        let census_of = |bytes: u64| {
            let launches = LaunchCounts::new((1..=16).map(|_| Ok(1)).collect());
            let work = Work {
                weights: vec![Bytes { format: Q4K, bytes }],
                row_flops: vec![Flops { format: Q4K, flops: bytes * 2 }],
                ..Work::default()
            };
            Census::new(vec![(Kind { work, launches }, None)], 0, 16)
        };
        let target = TargetCensus::Banked {
            resident: census_of(2_000_000_000),
            streamed: census_of(500_000_000),
        };
        let draft_c = census_of(300_000_000);
        let draft = DraftCensus {
            method: DraftMethod::Block,
            widths: vec![DraftWidthCensus {
                proposals: 15,
                rows_per_sequence: 16,
                census: draft_c,
            }],
            max_proposals: 15,
            banked: false,
        };
        let prices = LaunchPrices::with_draft(target, Some(draft), figures, true);
        assert!(prices.is_banked());
        prices
    };

    // Case A: Disk-bound lookup host (e.g. 64 GB M1 Max with 21.9 GB n-gram table).
    // First V(1) sample hits a cold 120 ms fault; steady V(1) is 26 ms (38.5 tok/s),
    // while drafted rounds accept 1 of 15 proposals in 15 ms + 95 ms = 110 ms (18.2 tok/s).
    let slow_disk_load = Arc::new(DraftLoad::default());
    slow_disk_load.observe_launch_prices(Some(make_banked_prices()));
    let mut slow_ctrl = DraftController::new(15, Arc::clone(&slow_disk_load));
    let mut plain_samples = 0usize;
    for _ in 0..160 {
        let g = slow_ctrl.generate(15, CONTEXT, true);
        if g == 0 {
            let ms = if plain_samples == 0 { 120 } else { 26 };
            plain_samples += 1;
            slow_ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_millis(ms))),
                1,
                1,
            );
            slow_ctrl.committed(&[TokenId(1)]);
        } else {
            slow_ctrl.timed(
                TimedLaunch::Draft,
                Some(LaunchDuration::settled(Duration::from_millis(15))),
                1,
                g,
            );
            let block: Vec<TokenId> = (1..=g as u32).map(TokenId).collect();
            slow_ctrl.drafted(g, &block, None);
            let v = slow_ctrl.verify(15);
            let verify_ms = 26 + 5 * v as u64;
            slow_ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_millis(verify_ms))),
                1,
                v + 1,
            );
            let accepted = usize::from(v >= 1);
            let mut committed = block[..accepted].to_vec();
            committed.push(TokenId(99));
            slow_ctrl.committed(&committed);
        }
    }
    assert!(
        plain_samples >= 3,
        "whole-bank MoE without verify_prior must settle plain past the initial cold sample (got {plain_samples} samples)"
    );
    let steady_slow = slow_ctrl.generate(15, CONTEXT, true);
    if !slow_ctrl.choice().look {
        assert_eq!(
            steady_slow, 0,
            "controller must switch to plain decode (g=0) when disk-backed lookups make drafting slower"
        );
    }

    // Case B: RAM-cached / high-IOPS host (e.g. 128 GB Mac or Linux PCIe Gen5 io_uring).
    // Steady V(1) is 26 ms (38.5 tok/s), while drafted rounds accept 3 proposals (4 tokens)
    // in 8 ms + 32 ms = 40 ms (100 tok/s >> 38.5 tok/s): controller keeps drafting enabled.
    let fast_load = Arc::new(DraftLoad::default());
    fast_load.observe_launch_prices(Some(make_banked_prices()));
    let mut fast_ctrl = DraftController::new(15, Arc::clone(&fast_load));
    for _ in 0..80 {
        let g = fast_ctrl.generate(15, CONTEXT, true);
        if g == 0 {
            fast_ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_millis(26))),
                1,
                1,
            );
            fast_ctrl.committed(&[TokenId(1)]);
        } else {
            fast_ctrl.timed(
                TimedLaunch::Draft,
                Some(LaunchDuration::settled(Duration::from_millis(8))),
                1,
                g,
            );
            let block: Vec<TokenId> = (1..=g as u32).map(TokenId).collect();
            fast_ctrl.drafted(g, &block, None);
            let v = fast_ctrl.verify(15);
            fast_ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_millis(32))),
                1,
                v + 1,
            );
            let accepted = v.min(3);
            let mut committed = block[..accepted].to_vec();
            committed.push(TokenId(99));
            fast_ctrl.committed(&committed);
        }
    }
    let mut steady_fast = fast_ctrl.generate(15, CONTEXT, true);
    if fast_ctrl.choice().look && steady_fast == 0 {
        fast_ctrl.timed(
            TimedLaunch::Target,
            Some(LaunchDuration::settled(Duration::from_millis(26))),
            1,
            1,
        );
        fast_ctrl.committed(&[TokenId(1)]);
        steady_fast = fast_ctrl.generate(15, CONTEXT, true);
    }
    assert!(
        steady_fast > 0,
        "controller must keep drafting enabled on RAM-cached / high-IOPS hosts where drafting is faster"
    );
}

/// Regression for Fix 1: on a streamed MoE (`verify_prior.is_some()`), thrashing
/// wider verify passes (`V(k > 1)` = 3x prior) must NEVER inflate unmeasured
/// `V(1)` above `prior(1)` via `alpha` cancellation, and periodic backed-off
/// `plain_look` calibration must measure live `V(1)` and switch to plain decode
/// when thrashing drafting is slower than plain.
#[test]
fn streamed_plain_not_poisoned_by_thrashing_verify_and_calibrates_live_plain() {
    let load = Arc::new(DraftLoad::default());
    // Analytical prior says V(1) = 40 ms and V(16) = 75 ms.
    let mut verify_seconds = Vec::with_capacity(16);
    for k in 0..=15 {
        verify_seconds.push(0.040 + (0.035 * k as f64 / 15.0));
    }
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds,
        vram_knee_rows: None,
        ..Default::default()
    }));
    let mut ctrl = DraftController::new(15, Arc::clone(&load));

    // Seed 3 thrashing wider verify measurements (210 ms vs 75 ms prior = 2.8x)
    // with NO V(1) measurements yet.
    let ctx = CONTEXT.next_power_of_two();
    {
        let mut state = load.lock();
        let entry = state.target_costs.entry((TargetRegimeId(Some(1)), ctx, 1)).or_default();
        for r in 0..3 {
            entry.outcomes.entry(TargetTimingKey::pure(16)).or_default().record(r, 0.210, false);
        }
        state.rounds = 3;
        let costs = RoundCosts::from_parts(
            &state.draft_costs,
            &state.target_costs,
            state.verify_prior.as_ref(),
            state.launch_prices.as_ref(),
            state.whole_bank_resident,
            state.rounds,
            ctx,
            1,
            Some(true),
        );
        let v1_est = costs.verify(1);
        assert!(
            v1_est <= 0.040 + 1e-6,
            "unmeasured streamed V(1) must not be inflated above prior(1)=40ms by thrashing V(16)=210ms, got {v1_est:.4}s"
        );
    }

    // Run 80 rounds where real plain V(1) = 38 ms (26.3 tok/s) and drafting
    // thrashes SSD (draft = 13 ms, verify = 185 ms, accepted = 1.5 -> 2.5 / 198 ms = 12.6 tok/s).
    // Backed-off streamed plain calibration must measure real V(1) and switch to plain.
    let mut plain_rounds = 0usize;
    for _ in 0..80 {
        let g = ctrl.generate(15, CONTEXT, true);
        if g == 0 {
            plain_rounds += 1;
            ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_millis(38))),
                1,
                1,
            );
            ctrl.committed(&[TokenId(1)]);
        } else {
            ctrl.timed(
                TimedLaunch::Draft,
                Some(LaunchDuration::settled(Duration::from_millis(13))),
                1,
                g,
            );
            let block: Vec<TokenId> = (1..=g as u32).map(TokenId).collect();
            ctrl.drafted(g, &block, None);
            let v = ctrl.verify(15);
            ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_millis(185))),
                1,
                v + 1,
            );
            let mut committed = block[..v.min(1)].to_vec();
            committed.push(TokenId(99));
            ctrl.committed(&committed);
        }
    }
    assert!(
        plain_rounds >= 10,
        "streamed DraftController must calibrate live V(1) and switch to plain on SSD thrash, got only {plain_rounds} plain rounds"
    );
    let steady = ctrl.generate(15, CONTEXT, true);
    if !ctrl.choice().look {
        assert_eq!(steady, 0, "steady state must stay plain when drafting thrashes SSD");
    }
}

/// Regression for Fix 2: when the executor runtime-yields the drafter back to
/// the expert bank (`DraftLoad::set_drafter_yielded(true)`), `DraftController`
/// emits `DraftDecision::Plain` for neural drafting (zero head ops) while
/// still permitting zero-cost `PLD` suffix verification when profitable.
#[test]
fn runtime_yielded_drafter_suppresses_neural_drafting_while_allowing_pld() {
    let load = Arc::new(DraftLoad::default());
    let mut ctrl = DraftController::new(5, Arc::clone(&load));

    // Train PLD acceptance high and fast verify cost so PLD beats plain.
    let ctx = CONTEXT.next_power_of_two();
    {
        let mut state = load.lock();
        let entry = state.target_costs.entry((TargetRegimeId(None), ctx, 1)).or_default();
        for r in 0..3 {
            entry.outcomes.entry(TargetTimingKey::pure(1)).or_default().record(r, 0.030, false);
            entry.outcomes.entry(TargetTimingKey::pure(4)).or_default().record(r, 0.035, false);
        }
        state.rounds = 3;
    }

    load.set_drafter_yielded(true);
    assert!(load.drafter_yielded());
    assert_eq!(
        ctrl.generate_with_pld(5, CONTEXT, true, 0),
        super::DraftDecision::Plain,
        "yielded drafter with no PLD match must choose Plain"
    );
    let pld_decision = ctrl.generate_with_pld(5, CONTEXT, true, 3);
    assert!(
        matches!(pld_decision, super::DraftDecision::Pld { verified, .. } if verified > 0),
        "yielded drafter must still allow profitable zero-cost PLD, got {pld_decision:?}"
    );
}

/// Regression for unpipelined `Switch::Leave` poisoning `pure_verify(1)` on
/// non-fronting drafters (e.g. DFlash2): when a plain probe starts from active
/// drafting (`after_drafting == Some(true)`), Pass 1 pays the unpipelined
/// `Switch::Leave` transition (e.g. 10.5 ms vs 6.5 ms pipelined) and must NEVER
/// pollute `pure_verify(1)`; Pass 2 (`plain_probe_followup`) pipelines right
/// behind Pass 1 (`switch == None`) to record the true steady-state `V(1)`.
#[test]
fn switch_leave_unpipelined_plain_probe_never_poisons_pure_verify_1() {
    let load = Arc::new(DraftLoad::default());
    let mut ctrl = DraftController::new(5, Arc::clone(&load));
    let ctx = CONTEXT.next_power_of_two();

    // Run several drafting rounds so `after_drafting == Some(true)` and
    // `verify(4)` / `draft(3)` are measured at `ctx`, while `pure_verify(1)`
    // is still unmeasured in `ctx`.
    for _ in 0..8 {
        let g = ctrl.generate(5, CONTEXT, true);
        if g > 0 {
            ctrl.timed(
                TimedLaunch::Draft,
                Some(LaunchDuration::settled(Duration::from_micros(2000))),
                1,
                g,
            );
            let block: Vec<_> = (0..g).map(|i| TokenId(10 + i as u32)).collect();
            ctrl.drafted(g, &block, None);
            let v = ctrl.verify(5);
            ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_micros(12000))),
                1,
                v + 1,
            );
            // Accept 1 token per round (~2.0 / 14.0ms = 143 tok/s, slower than
            // 6.5ms = 154 tok/s plain, but faster than poisoned 10.5ms = 95 tok/s!).
            let mut committed = block[..v.min(1)].to_vec();
            committed.push(TokenId(99));
            ctrl.committed(&committed);
        } else {
            // Pass 1 (Switch::Leave, unpipelined) takes 10.5ms; steady-state
            // pipelined plain takes 6.5ms.
            let was_drafting = ctrl.after_drafting == Some(true);
            let dur = if was_drafting { Duration::from_micros(10500) } else { Duration::from_micros(6500) };
            ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(dur)),
                1,
                1,
            );
            ctrl.committed(&[TokenId(77)]);
        }
    }

    // Continue running rounds until `pure_verify(1)` has been measured.
    for _ in 0..60 {
        let g = ctrl.generate(5, CONTEXT, true);
        if g > 0 {
            ctrl.timed(
                TimedLaunch::Draft,
                Some(LaunchDuration::settled(Duration::from_micros(2000))),
                1,
                g,
            );
            let block: Vec<_> = (0..g).map(|i| TokenId(10 + i as u32)).collect();
            ctrl.drafted(g, &block, None);
            let v = ctrl.verify(5);
            ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_micros(12000))),
                1,
                v + 1,
            );
            let mut committed = block[..v.min(1)].to_vec();
            committed.push(TokenId(99));
            ctrl.committed(&committed);
        } else {
            let was_drafting = ctrl.after_drafting == Some(true);
            let dur = if was_drafting { Duration::from_micros(10500) } else { Duration::from_micros(6500) };
            ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(dur)),
                1,
                1,
            );
            ctrl.committed(&[TokenId(77)]);
        }
    }

    let state = load.lock();
    let plain = state
        .target_costs
        .get(&(TargetRegimeId(None), ctx, 1))
        .and_then(|t| t.pure_verify(1))
        .expect("2-pass plain probe must measure pure_verify(1)");
    assert!(plain.proven(), "pure_verify(1) must settle to proven");
    assert!(
        (plain.cost() - 0.0065).abs() < 1e-6,
        "pure_verify(1) must record true pipelined 6.5ms without Switch::Leave 10.5ms contamination, got {:.4}ms",
        plain.cost() * 1000.0
    );
}

#[test]
fn cover_reading_defers_neural_verify_and_never_poisons_steady_plain() {
    use crate::DraftDecision;

    let load = Arc::new(DraftLoad::default());
    load.observe_cover_reading(true);
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        structural_epoch: 1,
        verify_seconds: vec![0.010, 0.015, 0.020, 0.025],
        ..Default::default()
    }));
    let mut ctrl = DraftController::new(5, Arc::clone(&load));
    let ctx = CONTEXT.next_power_of_two();

    // 1. While `cover_reading == true`, `generate_with_pld` runs single-row
    //    plain decode (never amplifying cold SSD misses with multi-row verify),
    //    records `cover_plain_rounds`, and cold 32.5 ms stalls never pollute
    //    `target_costs`.
    for _ in 0..4 {
        assert_eq!(
            ctrl.generate_with_pld(5, CONTEXT, true, 0),
            DraftDecision::Plain
        );
        ctrl.timed(
            TimedLaunch::Target,
            Some(LaunchDuration::settled(Duration::from_micros(32_500))),
            1,
            1,
        );
        ctrl.committed(&[TokenId(42)]);
    }
    assert_eq!(ctrl.summary().cover_plain_rounds, 4);
    assert!(
        load.lock().target_costs.get(&(TargetRegimeId(Some(1)), ctx, 1)).is_none(),
        "cold cover_reading stalls must never pollute target_costs"
    );

    // 2. Once `cover_reading` flips `true -> false`, `DraftController` resets
    //    cleanly and immediately enables neural drafting on the warm bank.
    load.observe_cover_reading(false);
    assert!(
        matches!(
            ctrl.generate_with_pld(5, CONTEXT, true, 0),
            DraftDecision::Neural(g) if g > 0
        ),
        "neural drafting must resume immediately once cover_reading finishes"
    );
}

/// Regression for FIX-3b: `cover_reading` is tracked independently of
/// `Option<StreamedVerifyPrior>` so:
/// 1. Cold startup defers multi-row verify while `cover_reading == true` even
///    before `streamed_verify_prior()` has returned `Some(...)`;
/// 2. When cover finishes (`observe_cover_reading(false)`) while a partial
///    bank's `streamed_verify_prior()` is transiently `None` (so `owner.rs`
///    preserves the existing `verify_prior` without calling
///    `observe_streamed_prior`), `cover_reading` clears immediately and
///    neural drafting / PLD / Trigger A resume without ever locking out.
#[test]
fn cover_reading_clears_across_transient_none_prior_on_partial_bank() {
    use crate::DraftDecision;

    let load = Arc::new(DraftLoad::default());
    let mut ctrl = DraftController::new(5, Arc::clone(&load));

    // 1. Cold start: `verify_prior` is still `None`, but `cover_reading == true`
    //    already defers neural/PLD verify immediately.
    load.observe_cover_reading(true);
    assert_eq!(
        ctrl.generate_with_pld(5, CONTEXT, true, 4),
        DraftDecision::Plain,
        "cover_reading must defer both neural and PLD verify even before first StreamedVerifyPrior"
    );
    ctrl.timed(
        TimedLaunch::Target,
        Some(LaunchDuration::settled(Duration::from_micros(30_000))),
        1,
        1,
    );
    ctrl.committed(&[TokenId(1)]);
    assert_eq!(ctrl.summary().cover_plain_rounds, 1);

    // 2. Request 2 observes a streamed prior while cover is still running.
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        structural_epoch: 1,
        verify_seconds: vec![0.010, 0.015, 0.020, 0.025],
        ..Default::default()
    }));
    assert_eq!(
        ctrl.generate_with_pld(5, CONTEXT, true, 4),
        DraftDecision::Plain
    );
    ctrl.committed(&[TokenId(2)]);
    assert_eq!(ctrl.summary().cover_plain_rounds, 2);

    // 3. Cover finishes (`observe_cover_reading(false)`) while
    //    `streamed_verify_prior()` returns `None` on a partial bank (so
    //    `observe_streamed` is NOT called at all!). Drafting must resume
    //    immediately on the very next decode round.
    load.observe_cover_reading(false);
    assert!(!load.cover_reading());
    assert!(
        matches!(
            ctrl.generate_with_pld(5, CONTEXT, true, 0),
            DraftDecision::Neural(g) if g > 0
        ),
        "neural drafting must resume immediately when cover_reading clears even without a new StreamedVerifyPrior"
    );
}

#[test]
fn dflash_adaptive_keeps_taps_on_plain_rounds_and_suppresses_when_yielded() {
    use crate::{DFlash, Method};

    let dflash = DFlash::new("dflash-taps-test", 5).unwrap().adaptive();
    // Force plain rounds via cover_reading while drafter is still live in VRAM.
    dflash.observe_cover_reading(true);
    dflash.observe_streamed_prior(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        structural_epoch: 1,
        verify_seconds: vec![0.010, 0.015, 0.020, 0.025],
        ..Default::default()
    }));
    let state = dflash.create(None).unwrap();
    assert!(
        state.taps(),
        "live DFlash must keep taps enabled on plain rounds to prevent skipped-token KV blindness"
    );

    dflash.observe_drafter_yielded(true);
    assert!(
        !state.taps(),
        "runtime-yielded DFlash must suppress taps completely"
    );
}

#[test]
fn new_request_resets_plain_and_neural_streaks() {
    let load = Arc::new(DraftLoad::default());
    {
        let mut state = load.lock();
        state.plain_streak = 28;
        state.neural_streak = 0;
    }
    assert_eq!(load.runtime_stats().plain_streak, 28);

    let _next_req = DraftController::new(15, load.clone());
    let stats = load.runtime_stats();
    assert_eq!(
        stats.plain_streak, 0,
        "a new request must not inherit the previous request's plain_streak"
    );
    assert_eq!(
        stats.neural_streak, 0,
        "a new request must not inherit the previous request's neural_streak"
    );
}

/// Regression for #649: on SSD-streamed MoE (RTX Spark N1X + DeepSeek-V4.1-Flash + DSpark),
/// when `DecodePassScorer` seals mixed `F > 0` verify passes that take ~532 ms while live
/// plain decode takes ~84 ms (and `avg_acc ~ 1.5`), `DraftController` must:
/// 1. Observe the mixed `F > 0` verify outcomes without contaminating `TargetTimingKey::pure`
///    buckets (no `F > 0` timing black hole);
/// 2. Rapidly calibrate live `V(1)` when unmeasured `V(1)` coincides with slow verify
///    exceeding `StreamedVerifyPrior`, and switch to plain decode (`generated == 0`);
/// 3. Carry over proven same-regime timings across power-of-2 `context_class` crossings
///    (`510 -> 520`, `512 -> 1024`) instead of regressing back into 532 ms drafting.
#[test]
fn issue_649_mixed_f_gt_0_slow_ssd_verify_calibrates_v1_and_switches_to_plain() {
    let load = Arc::new(DraftLoad::default());
    // Optimistic analytical prior with positive `front_stall_saved_by_row` so
    // `DecodePassScorer` seals mixed `F > 0` passes on drafting rounds.
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.085, 0.110, 0.130, 0.145, 0.155, 0.165, 0.175, 0.185],
        compute_seconds: vec![0.025, 0.032, 0.038, 0.044, 0.050, 0.056, 0.062, 0.068],
        io_seconds: vec![0.085, 0.110, 0.130, 0.145, 0.155, 0.165, 0.175, 0.185],
        front_waste_per_row: vec![0.005; 7],
        front_stall_saved_by_row: vec![0.060, 0.040, 0.025, 0.015, 0.010, 0.005, 0.002],
        vram_knee_rows: None,
        ..Default::default()
    }));

    let mut ctrl = DraftController::new(7, Arc::clone(&load));
    let mut mixed_seen = false;
    let mut plain_rounds = 0usize;
    let mut position = 490usize;

    // Run 30 rounds crossing the 512 -> 1024 context-class boundary mid-stream:
    // plain decode = 84 ms (11.9 tok/s), DSpark draft = 20 ms + verify = 532 ms,
    // accepted = 1.5 tokens on average (~4.5 tok/s, 2.6x slower than plain).
    for step in 0..30usize {
        let g = ctrl.generate(7, position, true);
        if g == 0 {
            plain_rounds += 1;
            ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_millis(84))),
                1,
                1,
            );
            ctrl.committed(&[TokenId(1)]);
            position += 1;
        } else {
            ctrl.timed(
                TimedLaunch::Draft,
                Some(LaunchDuration::settled(Duration::from_millis(20))),
                1,
                g,
            );
            let block: Vec<TokenId> = (1..=g as u32).map(TokenId).collect();
            ctrl.drafted(g, &block, None);
            let v = ctrl.verify(7);
            let total_rows = ctrl
                .sealed_plan()
                .map_or(v + 1, |plan| {
                    if plan.front > 0 {
                        mixed_seen = true;
                    }
                    plan.total_rows()
                });
            ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_millis(532))),
                1,
                total_rows,
            );
            let acc = if step % 2 == 0 { 1 } else { 2 }.min(v);
            let mut committed = block[..acc].to_vec();
            committed.push(TokenId(99));
            ctrl.committed(&committed);
            position += committed.len();
        }
    }

    assert!(
        mixed_seen,
        "test must exercise mixed F > 0 sealed verify passes"
    );
    assert!(
        plain_rounds >= 15,
        "controller must observe 532ms mixed F > 0 verify, rapidly calibrate live V(1)=84ms, and switch to plain decode (got only {plain_rounds}/30 plain rounds)"
    );

    // Crossing into a fresh power-of-2 context class (position 1025 -> ctx 2048)
    // in the same regime must carry over proven timings and stay plain (at most
    // an isolated periodic LOOK_SHARE probe, never sustained 532ms drafting).
    let mut post_crossing_plain = 0usize;
    let mut pos_after = 1025usize;
    for step in 0..10usize {
        let g = ctrl.generate(7, pos_after, true);
        if g == 0 {
            post_crossing_plain += 1;
            ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_millis(84))),
                1,
                1,
            );
            ctrl.committed(&[TokenId(1)]);
            pos_after += 1;
        } else {
            assert!(
                ctrl.choice().look,
                "post-crossing drafting at step {step} must only be an isolated periodic look, not steady drafting"
            );
            ctrl.timed(
                TimedLaunch::Draft,
                Some(LaunchDuration::settled(Duration::from_millis(20))),
                1,
                g,
            );
            let block: Vec<TokenId> = (1..=g as u32).map(TokenId).collect();
            ctrl.drafted(g, &block, None);
            let v = ctrl.verify(7);
            let total_rows = ctrl.sealed_plan().map_or(v + 1, |plan| plan.total_rows());
            ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_millis(532))),
                1,
                total_rows,
            );
            ctrl.committed(&[TokenId(1), TokenId(99)]);
            pos_after += 2;
        }
    }
    assert!(
        post_crossing_plain >= 8,
        "crossing into a new context_class in the same streamed regime must stay plain instead of regressing to 532ms drafting (got {post_crossing_plain}/10 plain rounds)"
    );
}

/// Regression for FIX-3 (T5 on RTX 3060 12 GB + 32 GB RAM, Qwen4-35B NVFP4 + DFlash2):
/// When short cold-start requests record proven cold-SSD verify latency (~150 ms)
/// while HostTier is still warming (`plain_ms ~ 95-115 ms`), and HostTier then
/// warms up (`plain_ms ~ 19-20 ms`, warm `verify_ms ~ 36-38 ms`) within the SAME
/// `regime_epoch`, DFlash MUST recover and never permanently lock out in:
/// 1. The same short context class (`ctx = 128`);
/// 2. Larger context classes (`code:4k` `ctx = 4096`, `21.6K` `ctx = 32768`);
/// 3. Returning to the short context class (`ctx = 128`) after `4K` warmed up;
/// 4. Both `vram_knee_rows = None` and `vram_knee_rows = Some(2)`.
#[test]
fn t5_cold_ssd_short_context_recovers_after_host_tier_warms_across_same_and_larger_contexts() {
    for vram_knee_rows in [None, Some(2)] {
        let prior = StreamedVerifyPrior {
            regime_epoch: 1,
            verify_seconds: vec![0.020, 0.024, 0.028, 0.031, 0.034, 0.037, 0.040, 0.043],
            vram_knee_rows,
            ..Default::default()
        };

        // --- Subcase A: Recovery inside the SAME short context class (`ctx = 128`) ---
        {
            let load = Arc::new(DraftLoad::default());
            load.observe_streamed(Some(prior.clone()));
            {
                let mut state = load.lock();
                let drafts = state.draft_costs.entry((DraftRegimeId(None), 128, 1)).or_default();
                for g in [1usize, 3, 7] {
                    drafts.insert(g, super::Durations::settled(&[(1, 0.003), (2, 0.003), (3, 0.003)]));
                }
                let short_tc = state.target_costs.entry((TargetRegimeId(Some(1)), 128, 1)).or_default();
                // Cold-SSD proven verify(8) = 152 ms and cold plain(1) = 105 ms.
                short_tc.insert_pure(
                    8,
                    super::Durations::settled(&[(1, 0.148), (2, 0.161), (3, 0.152)]),
                );
                short_tc.insert_pure(
                    1,
                    super::Durations::settled(&[(4, 0.115), (5, 0.105), (6, 0.095)]),
                );
                state.rounds = 6;
            }
            // HostTier warms: plain decode drops from ~105 ms -> 19-20 ms.
            let mut ctrl = DraftController::new(7, Arc::clone(&load));
            // Seed realistic 4/7 acceptance.
            let block7: Vec<TokenId> = (1..=7).map(TokenId).collect();
            for _ in 0..4 {
                ctrl.drafted(7, &block7, None);
                ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(99)]);
            }
            // Feed 3 warm plain samples (19-20 ms) triggering cold_to_warm_cliff on V(1).
            for _ in 0..3 {
                let g = ctrl.generate(0, 100, true);
                assert_eq!(g, 0);
                ctrl.timed(
                    TimedLaunch::Target,
                    Some(LaunchDuration::settled(Duration::from_millis(19))),
                    1,
                    1,
                );
                ctrl.committed(&[TokenId(1)]);
            }
            // Now allow drafting in the SAME short context (`ctx = 128`): DFlash must
            // recover immediately and sustain neural drafting on warm 36 ms verify!
            let mut neural_rounds = 0usize;
            for _ in 0..12 {
                let g = ctrl.generate(7, 100, true);
                if g == 0 {
                    ctrl.timed(
                        TimedLaunch::Target,
                        Some(LaunchDuration::settled(Duration::from_millis(19))),
                        1,
                        1,
                    );
                    ctrl.committed(&[TokenId(1)]);
                } else {
                    neural_rounds += 1;
                    ctrl.timed(
                        TimedLaunch::Draft,
                        Some(LaunchDuration::settled(Duration::from_millis(3))),
                        1,
                        g,
                    );
                    ctrl.drafted(g, &block7[..g], None);
                    let v = ctrl.verify(7);
                    ctrl.timed(
                        TimedLaunch::Target,
                        Some(LaunchDuration::settled(Duration::from_millis(36))),
                        1,
                        v + 1,
                    );
                    let mut committed = block7[..v.min(4)].to_vec();
                    committed.push(TokenId(99));
                    ctrl.committed(&committed);
                }
            }
            assert!(
                neural_rounds >= 10,
                "same short context must recover DFlash once HostTier warms (knee={vram_knee_rows:?}, got {neural_rounds}/12 neural rounds)"
            );
        }

        // --- Subcase B: Cold short ctx (128) -> warm 4K (4096) -> warm 21.6K (32768) -> back to short ctx (128) ---
        {
            let load = Arc::new(DraftLoad::default());
            load.observe_streamed(Some(prior.clone()));
            {
                let mut state = load.lock();
                let drafts = state.draft_costs.entry((DraftRegimeId(None), 128, 1)).or_default();
                for g in [1usize, 3, 7] {
                    drafts.insert(g, super::Durations::settled(&[(1, 0.003), (2, 0.003), (3, 0.003)]));
                }
                let short_tc = state.target_costs.entry((TargetRegimeId(Some(1)), 128, 1)).or_default();
                // Req 1-2 short context recorded cold-SSD verify(8) = 155 ms and cold plain(1) = 105 ms.
                short_tc.insert_pure(
                    8,
                    super::Durations::settled(&[(1, 0.148), (2, 0.161), (3, 0.155)]),
                );
                short_tc.insert_pure(
                    1,
                    super::Durations::settled(&[(4, 0.110), (5, 0.105), (6, 0.098)]),
                );
                state.rounds = 6;
            }
            let block7: Vec<TokenId> = (1..=7).map(TokenId).collect();

            // Request 3: `code:4k` (`pos = 4000`, `ctx = 4096`) after HostTier warmed during prefill.
            let mut ctrl_4k = DraftController::new(7, Arc::clone(&load));
            for _ in 0..4 {
                ctrl_4k.drafted(7, &block7, None);
                ctrl_4k.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(99)]);
            }
            // Simulate 3 initial warm plain rounds in `ctx = 4096` (e.g. if plain ran first at 19 ms)
            // so `own_target()` holds warm V(1) = 19 ms while `tc_128` holds cold V(8) = 155 ms.
            for _ in 0..3 {
                let g = ctrl_4k.generate(0, 4000, true);
                assert_eq!(g, 0);
                ctrl_4k.timed(
                    TimedLaunch::Target,
                    Some(LaunchDuration::settled(Duration::from_millis(19))),
                    1,
                    1,
                );
                ctrl_4k.committed(&[TokenId(1)]);
            }
            let mut neural_4k = 0usize;
            for step in 0..20 {
                let g = ctrl_4k.generate(7, 4000 + step, true);
                if g == 0 {
                    ctrl_4k.timed(
                        TimedLaunch::Target,
                        Some(LaunchDuration::settled(Duration::from_millis(19))),
                        1,
                        1,
                    );
                    ctrl_4k.committed(&[TokenId(1)]);
                } else {
                    neural_4k += 1;
                    ctrl_4k.timed(
                        TimedLaunch::Draft,
                        Some(LaunchDuration::settled(Duration::from_millis(3))),
                        1,
                        g,
                    );
                    ctrl_4k.drafted(g, &block7[..g], None);
                    let v = ctrl_4k.verify(7);
                    ctrl_4k.timed(
                        TimedLaunch::Target,
                        Some(LaunchDuration::settled(Duration::from_millis(38))),
                        1,
                        v + 1,
                    );
                    let mut committed = block7[..v.min(4)].to_vec();
                    committed.push(TokenId(99));
                    ctrl_4k.committed(&committed);
                }
            }
            assert!(
                neural_4k >= 16,
                "code:4k must invalidate carried-over cold short-context verify(8)=155ms once 4K plain warms to 19ms (knee={vram_knee_rows:?}, got {neural_4k}/20 neural rounds)"
            );

            // Request 4: `21.6K` (`pos = 22000`, `ctx = 32768`) must inherit warm 4K timings immediately.
            let mut ctrl_21k = DraftController::new(7, Arc::clone(&load));
            let mut neural_21k = 0usize;
            for step in 0..12 {
                let g = ctrl_21k.generate(7, 22_000 + step, true);
                if g == 0 {
                    ctrl_21k.timed(
                        TimedLaunch::Target,
                        Some(LaunchDuration::settled(Duration::from_millis(21))),
                        1,
                        1,
                    );
                    ctrl_21k.committed(&[TokenId(1)]);
                } else {
                    neural_21k += 1;
                    ctrl_21k.timed(
                        TimedLaunch::Draft,
                        Some(LaunchDuration::settled(Duration::from_millis(3))),
                        1,
                        g,
                    );
                    ctrl_21k.drafted(g, &block7[..g], None);
                    let v = ctrl_21k.verify(7);
                    ctrl_21k.timed(
                        TimedLaunch::Target,
                        Some(LaunchDuration::settled(Duration::from_millis(42))),
                        1,
                        v + 1,
                    );
                    let mut committed = block7[..v.min(4)].to_vec();
                    committed.push(TokenId(99));
                    ctrl_21k.committed(&committed);
                }
            }
            assert!(
                neural_21k >= 10,
                "21.6K request must draft actively using warm 4K timings (knee={vram_knee_rows:?}, got {neural_21k}/12 neural rounds)"
            );

            // Request 5: Returning to short context (`pos = 100`, `ctx = 128`) must immediately
            // see that longer context (`4K`) proved verify(8) much faster (38 ms vs 155 ms)
            // and draft on round 1 without getting stuck on cold 155 ms!
            let mut ctrl_short = DraftController::new(7, Arc::clone(&load));
            let g_short = ctrl_short.generate(7, 100, true);
            assert!(
                g_short > 0,
                "returning to short ctx=128 after 4K proved warm 38ms must draft immediately (knee={vram_knee_rows:?}, got g={g_short})"
            );
        }
    }
}

/// Regression for FIX-3 (already-warm V(1) + background HostTier warming in the
/// `gain == 0` absorbing-state lockout):
/// Even when `V(1)` is ALREADY warm (`20 ms` = 50 tok/s, never drifting down)
/// and cold-SSD verify (`130-165 ms`) makes `best(all_right) = 8 / 168 ms = 47.6 < 50 tok/s`
/// (`gain == 0`, so `LOOK_SHARE` is permanently `None`!), AND cold verify was even
/// confirmed slow once at round 7 while HostTier was still half-cold:
/// bounded staleness re-probe (`VERIFY_REPROBE_BASE_ROUNDS = 64`) MUST:
/// 1. Allow `plain_streak >= 32` uninterrupted (preserving Trigger A);
/// 2. Fire a `look = true` re-probe at age 64;
/// 3. Clear the stale `165 ms` median immediately on a warm `72 ms` sample
///    (`0.44x` — NOT `< 0.4x` `cold_to_warm_cliff`, proving `corroborated_warmup`
///    works on staleness re-probes!) in both the SAME context and `code:4k`.
#[test]
fn t5_cold_ssd_verify_with_already_warm_plain_recovers_via_bounded_reprobe() {
    for target_pos in [100usize, 4000usize] {
        let load = Arc::new(DraftLoad::default());
        load.observe_streamed(Some(StreamedVerifyPrior {
            regime_epoch: 1,
            verify_seconds: vec![0.020, 0.028, 0.036, 0.044, 0.052, 0.060, 0.068, 0.075],
            vram_knee_rows: Some(2),
            ..Default::default()
        }));
        {
            let mut state = load.lock();
            let drafts = state.draft_costs.entry((DraftRegimeId(None), 128, 1)).or_default();
            for g in [1usize, 3, 7] {
                drafts.insert(g, super::Durations::settled(&[(1, 0.003), (2, 0.003), (3, 0.003)]));
            }
            let short_tc = state.target_costs.entry((TargetRegimeId(Some(1)), 128, 1)).or_default();
            // V(1) is ALREADY warm at 20 ms (50 tok/s, never drifts down!), while cold-SSD
            // multi-row verify (130-165 ms) makes even 100% acceptance lose to plain (gain == 0)
            // and was confirmed slow at round 7 while HostTier was still warming.
            for (rows, cold_s, confirm_s) in [(2usize, 0.130, 0.132), (4, 0.148, 0.150), (8, 0.165, 0.168)] {
                let mut d = super::Durations::settled(&[(1, cold_s), (2, cold_s), (3, cold_s)]);
                d.record(7, confirm_s, false);
                short_tc.insert_pure(rows, d);
            }
            short_tc.insert_pure(
                1,
                super::Durations::settled(&[(4, 0.020), (5, 0.020), (6, 0.020)]),
            );
            state.rounds = 7;
        }

        let block7: Vec<TokenId> = (1..=7).map(TokenId).collect();
        let mut ctrl = DraftController::new(7, Arc::clone(&load));
        // Seed 4/7 acceptance (5.0 tokens/round):
        // - Cold 165 ms: 5.0 / 168 ms = 29.8 tok/s << 50 tok/s (and even all_right = 47.6 < 50!).
        // - Warm 72 ms (0.44x of 165 ms): 5.0 / 75 ms = 66.7 tok/s >> 50 tok/s!
        for _ in 0..4 {
            ctrl.drafted(7, &block7, None);
            ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(99)]);
        }

        let mut first_reprobe_step = None;
        let mut neural_after_recovery = 0usize;
        let mut max_plain_streak = 0u64;
        for step in 0..90usize {
            let g = ctrl.generate(7, target_pos + step, true);
            max_plain_streak = max_plain_streak.max(ctrl.runtime_stats().plain_streak);
            if g == 0 {
                ctrl.timed(
                    TimedLaunch::Target,
                    Some(LaunchDuration::settled(Duration::from_millis(20))),
                    1,
                    1,
                );
                ctrl.committed(&[TokenId(1)]);
            } else {
                if first_reprobe_step.is_none() {
                    assert!(
                        ctrl.choice().look,
                        "first staleness re-probe at pos={target_pos} step={step} must be marked look=true"
                    );
                    first_reprobe_step = Some(step);
                }
                if step >= 70 {
                    neural_after_recovery += 1;
                }
                ctrl.timed(
                    TimedLaunch::Draft,
                    Some(LaunchDuration::settled(Duration::from_millis(3))),
                    1,
                    g,
                );
                ctrl.drafted(g, &block7[..g], None);
                let v = ctrl.verify(7);
                ctrl.timed(
                    TimedLaunch::Target,
                    Some(LaunchDuration::settled(Duration::from_millis(72))),
                    1,
                    v + 1,
                );
                let mut committed = block7[..v.min(4)].to_vec();
                committed.push(TokenId(99));
                ctrl.committed(&committed);
            }
        }
        assert!(
            max_plain_streak >= 32,
            "pos={target_pos}: must allow uninterrupted plain_streak >= 32 before bounded re-probe (got {max_plain_streak})"
        );
        assert!(
            first_reprobe_step.is_some_and(|s| (60..=68).contains(&s)),
            "pos={target_pos}: bounded staleness re-probe must fire around round 64 (got {first_reprobe_step:?})"
        );
        assert!(
            neural_after_recovery >= 16,
            "pos={target_pos}: once warm 72ms verify is observed, DFlash must permanently recover (got {neural_after_recovery}/20 neural rounds)"
        );
    }
}

/// Verifies that FIX-3 preserves `#649` Trigger A runtime drafter yield on genuinely
/// losing streamed drafters:
/// 1. `plain_streak` cleanly reaches `>= 32` uninterrupted (Trigger A fires cleanly);
/// 2. Without yield, staleness re-probes back off exponentially (`64 -> 128 -> 256`),
///    staying `>= 97%` plain and marking every periodic re-probe `choice.look == true`;
/// 3. After Trigger A yields for 512 decode steps and restores (`set_drafter_yielded(false)`),
///    the restored drafter actually runs a live re-probe instead of staying stuck on
///    512-round-old timings, and recovers if latency warmed during the yield.
#[test]
fn genuinely_losing_streamed_drafter_preserves_trigger_a_streak_backs_off_and_reprobes_after_yield() {
    let load = Arc::new(DraftLoad::default());
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.084, 0.110, 0.130, 0.145, 0.155, 0.165, 0.175, 0.185],
        vram_knee_rows: None,
        ..Default::default()
    }));
    {
        let mut state = load.lock();
        let drafts = state.draft_costs.entry((DraftRegimeId(None), 1024, 1)).or_default();
        for g in [1usize, 3, 7] {
            drafts.insert(g, super::Durations::settled(&[(1, 0.020), (2, 0.020), (3, 0.020)]));
        }
        let tc = state.target_costs.entry((TargetRegimeId(Some(1)), 1024, 1)).or_default();
        tc.insert_pure(
            1,
            super::Durations::settled(&[(1, 0.084), (2, 0.084), (3, 0.084)]),
        );
        // Genuinely slow SSD verify (680 ms so even 100% acceptance 8/700ms = 11.4 < 11.9 plain,
        // isolating the exact 64 -> 128 -> 256 bounded staleness re-probe cadence).
        for rows in [2usize, 4, 8] {
            tc.insert_pure(
                rows,
                super::Durations::settled(&[(4, 0.680), (5, 0.680), (6, 0.680)]),
            );
        }
        state.rounds = 6;
    }

    let block7: Vec<TokenId> = (1..=7).map(TokenId).collect();
    let mut ctrl = DraftController::new(7, Arc::clone(&load));
    for step in 0..4 {
        ctrl.drafted(7, &block7, None);
        let acc = if step % 2 == 0 { 1 } else { 2 };
        let mut c = block7[..acc].to_vec();
        c.push(TokenId(99));
        ctrl.committed(&c);
    }

    // Phase 1: 300 unyielded rounds on a genuinely losing drafter (532 ms vs 84 ms plain).
    let mut plain_rounds = 0usize;
    let mut probe_steps = Vec::new();
    let mut max_plain_streak = 0u64;
    for step in 0..300usize {
        let g = ctrl.generate(7, 900, true);
        max_plain_streak = max_plain_streak.max(ctrl.runtime_stats().plain_streak);
        if g == 0 {
            plain_rounds += 1;
            ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_millis(84))),
                1,
                1,
            );
            ctrl.committed(&[TokenId(1)]);
        } else {
            assert!(
                ctrl.choice().look,
                "periodic re-probe on genuinely losing drafter at step {step} must set look=true"
            );
            probe_steps.push(step);
            ctrl.timed(
                TimedLaunch::Draft,
                Some(LaunchDuration::settled(Duration::from_millis(20))),
                1,
                g,
            );
            ctrl.drafted(g, &block7[..g], None);
            let v = ctrl.verify(7);
            ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_millis(680))),
                1,
                v + 1,
            );
            ctrl.committed(&[TokenId(1), TokenId(99)]);
        }
    }
    assert!(
        max_plain_streak >= 32,
        "genuinely losing drafter must reach Trigger A plain_streak >= 32 cleanly (got {max_plain_streak})"
    );
    assert!(
        plain_rounds >= 292,
        "exponential backoff (64 -> 128 -> 256) must keep genuinely losing drafter >= 97% plain (got {plain_rounds}/300, probes={probe_steps:?})"
    );
    assert!(
        probe_steps.len() <= 3,
        "300 rounds with 64 -> 128 -> 256 backoff must take at most 3 probes (got {probe_steps:?})"
    );

    // Phase 2: Trigger A yields for 512 plain decode steps, then restores (`set_drafter_yielded(false)`).
    load.set_drafter_yielded(true);
    for _ in 0..512 {
        let g = ctrl.generate(7, 900, true);
        assert_eq!(g, 0);
        ctrl.timed(
            TimedLaunch::Target,
            Some(LaunchDuration::settled(Duration::from_millis(84))),
            1,
            1,
        );
        ctrl.committed(&[TokenId(1)]);
    }
    load.set_drafter_yielded(false);

    // Restored drafter must immediately run a live re-probe (`look = true`) instead of
    // silently reusing 512-round-old 532 ms timings, and recover when warm verify = 110 ms!
    let g_reprobe = ctrl.generate(7, 900, true);
    assert!(
        g_reprobe > 0 && ctrl.choice().look,
        "Trigger A restore after 512 steps must immediately run a live re-probe (got g={g_reprobe}, look={})",
        ctrl.choice().look
    );
    ctrl.timed(
        TimedLaunch::Draft,
        Some(LaunchDuration::settled(Duration::from_millis(20))),
        1,
        g_reprobe,
    );
    ctrl.drafted(g_reprobe, &block7[..g_reprobe], None);
    let v = ctrl.verify(7);
    ctrl.timed(
        TimedLaunch::Target,
        Some(LaunchDuration::settled(Duration::from_millis(110))),
        1,
        v + 1,
    );
    ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(99)]);

    let g_after = ctrl.generate(7, 900, true);
    assert!(
        g_after > 0,
        "warm post-yield re-probe (110 ms vs stale 532 ms) must clear stale timings and resume drafting (got g={g_after})"
    );
}

/// Whole-bank resident MoE (`128/128` experts resident, `launch_prices.is_banked() == true`,
/// `whole_bank_resident == true`, `verify_prior == None`, e.g. Inkling-2-Mini on 36 GB UMA)
/// must use `LaunchPrices` `.resident` for both cold start and anchored unmeasured widths
/// so it sees the physical `~1.74x` `M = 8` unique-expert DRAM cliff immediately and chooses
/// a narrower optimal verify width (`K <= 3`, `M <= 4`) instead of blindly probing `K = 7`
/// (`M = 8`), while shrinking back to a partial bank disables `.resident` prior cleanly.
#[test]
fn whole_bank_resident_moe_uses_launch_prices_verify_prior_and_avoids_blind_m8_cliff() {
    use magnitude_cost_model::{
        Census, DraftCensus, DraftMethod, DraftWidthCensus, Kind, LaunchCounts, LaunchPrices,
        TargetCensus,
    };
    use seismic_measure::pricing::{Bytes, Experts, Figures, Flops, Format, Rates, Storage, Work};

    const BF16: Format = Format("bf16");
    const Q4K: Format = Format("q4k");

    // 150 GB/s memory bandwidth (M3 Pro UMA class), 128-expert top-8 MoE where:
    // - Shared dense weights: ~5.27 GB => ~35.1 ms baseline
    // - Routed experts: 128 experts, top-8 active, 125 MB per expert across layers
    //   - M=1: 8 unique experts => 1.00 GB => ~6.7 ms -> plain ~41.8 ms
    //   - M=4: ~28.6 unique experts => 3.57 GB => ~23.8 ms -> verify(4) ~58.9 ms (~1.41x)
    //   - M=8: ~51.5 unique experts => 6.44 GB => ~42.9 ms -> verify(8) ~78.0 ms (~1.87x)
    // Tuned so M=8 / M=1 is ~1.74x (plain ~41.8ms, verify(8) ~72.7ms).
    let rates = Rates {
        activation: BF16,
        weights: Storage::ALL
            .iter()
            .flat_map(|&storage| [(storage, BF16, 150e9), (storage, Q4K, 150e9)])
            .collect(),
        flops: vec![(BF16, 60e12), (Q4K, 60e12)],
        history: Vec::new(),
        launch: 5e-6,
        decode: None,
    };
    let figures = Figures {
        rates,
        composition: Ok(1.0),
        step_pipelined: 50e-6,
        step_round_trip: 200e-6,
    };
    let make_moe_census = || {
        let launches = LaunchCounts::new((1..=8).map(|_| Ok(1)).collect());
        let shared = Work {
            weights: vec![Bytes {
                format: Q4K,
                bytes: 5_400_000_000,
            }],
            row_flops: vec![Flops {
                format: Q4K,
                flops: 5_400_000_000 * 2,
            }],
            ..Work::default()
        };
        let routed = Work {
            experts: Some(Experts {
                experts: 128,
                selected: 8,
                slab_bytes: vec![Bytes {
                    format: Q4K,
                    bytes: 106_000_000,
                }],
                slab_flops: vec![Flops {
                    format: Q4K,
                    flops: 106_000_000 * 2,
                }],
            }),
            ..Work::default()
        };
        Census::new(
            vec![
                (Kind { work: shared, launches: launches.clone() }, None),
                (Kind { work: routed, launches }, None),
            ],
            0,
            8,
        )
    };
    let draft_census = {
        let launches = LaunchCounts::new((1..=8).map(|_| Ok(1)).collect());
        let work = Work {
            weights: vec![Bytes {
                format: Q4K,
                bytes: 450_000_000,
            }],
            row_flops: vec![Flops {
                format: Q4K,
                flops: 450_000_000 * 2,
            }],
            ..Work::default()
        };
        Census::new(vec![(Kind { work, launches }, None)], 0, 8)
    };
    let target = TargetCensus::Banked {
        resident: make_moe_census(),
        streamed: make_moe_census(),
    };
    let draft = DraftCensus {
        method: DraftMethod::Block,
        widths: vec![
            DraftWidthCensus { proposals: 1, rows_per_sequence: 2, census: draft_census.clone() },
            DraftWidthCensus { proposals: 3, rows_per_sequence: 4, census: draft_census.clone() },
            DraftWidthCensus { proposals: 7, rows_per_sequence: 8, census: draft_census },
        ],
        max_proposals: 7,
        banked: false,
    };
    let prices = LaunchPrices::with_draft(target, Some(draft), figures, true);
    assert!(prices.is_banked());

    let p1 = prices.plain_seconds(1, 1024).unwrap().resident;
    let p4 = prices.verify_seconds(1, 4, 1024).unwrap().resident;
    let p8 = prices.verify_seconds(1, 8, 1024).unwrap().resident;
    let ratio = p8 / p1;
    assert!(
        (1.65..=1.85).contains(&ratio),
        "test MoE census should model ~1.74x M=8 cliff, got {ratio:.3}x (p1={:.1}ms, p4={:.1}ms, p8={:.1}ms)",
        p1 * 1e3,
        p4 * 1e3,
        p8 * 1e3
    );

    // 1. Whole-bank resident MoE (`observe_streamed(None)` when `!partial_bank`):
    //    `RoundCosts` uses LaunchPrices `.resident` for verify(1..=8) and draft(g).
    let load = Arc::new(DraftLoad::default());
    load.observe_streamed(None);
    load.observe_launch_prices(Some(prices.clone()));
    {
        let state = load.lock();
        let costs = RoundCosts::of(&state, 1024, 1, None);
        assert!((costs.verify(1) - p1).abs() < 1e-12);
        assert!((costs.verify(4) - p4).abs() < 1e-12);
        assert!((costs.verify(8) - p8).abs() < 1e-12);
        assert!(costs.draft(3) > 0.0);
        assert!(costs.draft(7) > 0.0);
        assert_eq!(costs.derived_plain_prior(), Some(p1));
    }

    // 2. With realistic moderate acceptance (~60%/token, typical for Inkling-2-Mini:
    //    E[tokens] at K=1: 1.60, K=3: 2.18, K=7: 2.48 -> K=3 beats K=7 under 1.74x cliff),
    //    a fresh controller entering a new context class (cold `own_target`) immediately
    //    selects narrower optimal width K=3 (`M=4`) instead of blind K=7 (`M=8`).
    // Seed realistic acceptance (~0.60^d) without seeding target timings at context 1024:
    {
        let mut state = load.lock();
        state.depths = (1..=7)
            .map(|d| {
                let p = 0.60f64.powi(d as i32);
                (
                    super::DepthMeans {
                        current: p,
                        usual: p,
                        spread: 0.0,
                        blocks: 16,
                        unscored_rounds: 0,
                    },
                    super::Calibration::EMPTY,
                )
            })
            .collect();
    }
    let mut ctrl = DraftController::new(7, Arc::clone(&load));
    let cold_g = ctrl.generate(7, 1024, true);
    assert!(cold_g > 0, "whole-bank resident MoE must still draft when K=3 beats plain");
    let block: Vec<TokenId> = (1..=cold_g as u32).map(TokenId).collect();
    ctrl.drafted(cold_g, &block, None);
    let cold_v = ctrl.verify(7);
    assert!(
        cold_v > 0 && cold_v <= 3,
        "whole-bank resident MoE with 1.74x M=8 LaunchPrices cliff must verify narrow (V<=3, M<=4) instead of blind M=8, got V={cold_v} (G={cold_g})"
    );

    // 3. After measuring live M=cold_v+1 at 1.25x analytical scale, unmeasured M=8 and M=1
    //    anchor cleanly by ratio `alpha = 1.25` (preserving the 1.74x M=8 cliff and
    //    never dropping M=1 to 0.0 or flattening M=8 to M=cold_v+1).
    let measured_rows = cold_v + 1;
    let p_measured = prices.verify_seconds(1, measured_rows as u32, 1024).unwrap().resident;
    ctrl.timed(
        TimedLaunch::Target,
        Some(LaunchDuration::settled(Duration::from_secs_f64(p_measured * 1.25))),
        1,
        measured_rows,
    );
    {
        let state = load.lock();
        let costs = RoundCosts::of(&state, 1024, 1, None);
        assert!((costs.verify(measured_rows) - p_measured * 1.25).abs() < 1e-9);
        assert!(
            (costs.verify(8) - p8 * 1.25).abs() < 1e-9,
            "anchored unmeasured M=8 must preserve 1.74x ratio at 1.25x live scale: got {:.4}s vs {:.4}s",
            costs.verify(8),
            p8 * 1.25
        );
        assert!(
            (costs.verify(1) - p1 * 1.25).abs() < 1e-9,
            "anchored unmeasured M=1 must stay scaled to live hardware instead of dropping to 0.0: got {:.4}s",
            costs.verify(1)
        );
    }

    // 3b. With a drafter whose generation cost scales with proposals (e.g. MTP where
    //     draft(7) > draft(3)), cold-start `generate()` ALSO stays narrow (G <= 3).
    let draft_scaled_census = |bytes: u64| {
        let launches = LaunchCounts::new((1..=8).map(|_| Ok(1)).collect());
        let work = Work {
            weights: vec![Bytes { format: Q4K, bytes }],
            row_flops: vec![Flops { format: Q4K, flops: bytes * 2 }],
            ..Work::default()
        };
        Census::new(vec![(Kind { work, launches }, None)], 0, 8)
    };
    let mtp_draft = DraftCensus {
        method: DraftMethod::Block,
        widths: vec![
            DraftWidthCensus { proposals: 1, rows_per_sequence: 1, census: draft_scaled_census(300_000_000) },
            DraftWidthCensus { proposals: 3, rows_per_sequence: 1, census: draft_scaled_census(900_000_000) },
            DraftWidthCensus { proposals: 7, rows_per_sequence: 1, census: draft_scaled_census(2_100_000_000) },
        ],
        max_proposals: 7,
        banked: false,
    };
    let mtp_prices = LaunchPrices::with_draft(
        TargetCensus::Banked {
            resident: make_moe_census(),
            streamed: make_moe_census(),
        },
        Some(mtp_draft),
        Figures {
            rates: Rates {
                activation: BF16,
                weights: Storage::ALL
                    .iter()
                    .flat_map(|&storage| [(storage, BF16, 150e9), (storage, Q4K, 150e9)])
                    .collect(),
                flops: vec![(BF16, 60e12), (Q4K, 60e12)],
                history: Vec::new(),
                launch: 5e-6,
                decode: None,
            },
            composition: Ok(1.0),
            step_pipelined: 50e-6,
            step_round_trip: 200e-6,
        },
        true,
    );
    let mtp_load = Arc::new(DraftLoad::default());
    mtp_load.observe_streamed(None);
    mtp_load.observe_launch_prices(Some(mtp_prices));
    {
        let mut state = mtp_load.lock();
        state.depths = (1..=7)
            .map(|d| {
                let p = 0.60f64.powi(d as i32);
                (
                    super::DepthMeans {
                        current: p,
                        usual: p,
                        spread: 0.0,
                        blocks: 16,
                        unscored_rounds: 0,
                    },
                    super::Calibration::EMPTY,
                )
            })
            .collect();
    }
    let mut mtp_ctrl = DraftController::new(7, Arc::clone(&mtp_load));
    let mtp_g = mtp_ctrl.generate(7, 1024, true);
    assert!(
        mtp_g > 0 && mtp_g <= 3,
        "whole-bank resident MoE with scaling draft cost and 1.74x M=8 cliff must generate narrow (G<=3), got G={mtp_g}"
    );

    // 4. A partially-streamed bank before `StreamedVerifyPrior` arrives (never
    //    observed resident via `observe_streamed(None)`) keeps GPU-only `.resident`
    //    priors disabled so SSD misses are never omitted; once a `StreamedVerifyPrior`
    //    arrives, `whole_bank_resident` clears cleanly.
    let partial_load = Arc::new(DraftLoad::default());
    partial_load.observe_launch_prices(Some(prices.clone()));
    {
        let state = partial_load.lock();
        let costs = RoundCosts::of(&state, 1024, 1, None);
        assert_eq!(costs.verify(1), 0.0);
        assert_eq!(costs.draft(7), 0.0);
    }
    load.observe_streamed(Some(StreamedVerifyPrior {
        regime_epoch: 2,
        verify_seconds: vec![0.050, 0.080, 0.110, 0.140, 0.170, 0.200, 0.230, 0.260],
        ..Default::default()
    }));
    {
        let state = load.lock();
        assert!(!state.whole_bank_resident);
        let costs = RoundCosts::of(&state, 1024, 1, None);
        assert!((costs.verify(1) - 0.050).abs() < 1e-12);
    }
}

/// Verifies that a resident -> partially-streamed (with cover reads) -> resident
/// bank shrink/regrow cleanly transitions `LaunchPrices` -> `StreamedVerifyPrior` ->
/// `LaunchPrices` alongside FIX-3b's decoupled `cover_reading`:
/// - Phase 1 (whole-bank resident): uses `LaunchPrices` `.resident` and anchors unmeasured
///   widths after live `M=4` measurement.
/// - Phase 2 (shrink to partial bank + cover reads): `observe_cover_reading(true)` defers
///   neural drafting without recording cold SSD cover timings; `observe_cover_reading(false)`
///   unlocks DFlash cleanly (never frozen `true`), and `StreamedVerifyPrior` governs verify
///   while slow streamed SSD timings (`250 ms`) accumulate under `TargetRegimeId(Some(1))`.
/// - Phase 3 (regrow back to whole-bank resident): `observe_streamed(None)` wipes old
///   streamed `TargetRegimeId(Some(1))` timings so `250 ms` SSD history never poisons
///   `anchored_launch_price_verify`, `cover_reading` remains `false`, and DFlash immediately
///   resumes at narrow optimal verify width (`V <= 3`, `M <= 4`) under `LaunchPrices`.
#[test]
fn resident_to_streamed_to_resident_transitions_cleanly_without_freezing_cover_or_poisoning_anchor() {
    use magnitude_cost_model::{
        Census, DraftCensus, DraftMethod, DraftWidthCensus, Kind, LaunchCounts, LaunchPrices,
        TargetCensus,
    };
    use seismic_measure::pricing::{Bytes, Experts, Figures, Flops, Format, Rates, Storage, Work};

    const BF16: Format = Format("bf16");
    const Q4K: Format = Format("q4k");

    let rates = Rates {
        activation: BF16,
        weights: Storage::ALL
            .iter()
            .flat_map(|&storage| [(storage, BF16, 150e9), (storage, Q4K, 150e9)])
            .collect(),
        flops: vec![(BF16, 60e12), (Q4K, 60e12)],
        history: Vec::new(),
        launch: 5e-6,
        decode: None,
    };
    let figures = Figures {
        rates,
        composition: Ok(1.0),
        step_pipelined: 50e-6,
        step_round_trip: 200e-6,
    };
    let make_moe_census = || {
        let launches = LaunchCounts::new((1..=8).map(|_| Ok(1)).collect());
        let shared = Work {
            weights: vec![Bytes {
                format: Q4K,
                bytes: 5_400_000_000,
            }],
            row_flops: vec![Flops {
                format: Q4K,
                flops: 5_400_000_000 * 2,
            }],
            ..Work::default()
        };
        let routed = Work {
            experts: Some(Experts {
                experts: 128,
                selected: 8,
                slab_bytes: vec![Bytes {
                    format: Q4K,
                    bytes: 106_000_000,
                }],
                slab_flops: vec![Flops {
                    format: Q4K,
                    flops: 106_000_000 * 2,
                }],
            }),
            ..Work::default()
        };
        Census::new(
            vec![
                (Kind { work: shared, launches: launches.clone() }, None),
                (Kind { work: routed, launches }, None),
            ],
            0,
            8,
        )
    };
    let draft_census = {
        let launches = LaunchCounts::new((1..=8).map(|_| Ok(1)).collect());
        let work = Work {
            weights: vec![Bytes {
                format: Q4K,
                bytes: 450_000_000,
            }],
            row_flops: vec![Flops {
                format: Q4K,
                flops: 450_000_000 * 2,
            }],
            ..Work::default()
        };
        Census::new(vec![(Kind { work, launches }, None)], 0, 8)
    };
    let prices = LaunchPrices::with_draft(
        TargetCensus::Banked {
            resident: make_moe_census(),
            streamed: make_moe_census(),
        },
        Some(DraftCensus {
            method: DraftMethod::Block,
            widths: vec![
                DraftWidthCensus { proposals: 1, rows_per_sequence: 2, census: draft_census.clone() },
                DraftWidthCensus { proposals: 3, rows_per_sequence: 4, census: draft_census.clone() },
                DraftWidthCensus { proposals: 7, rows_per_sequence: 8, census: draft_census },
            ],
            max_proposals: 7,
            banked: false,
        }),
        figures,
        true,
    );
    let p1 = prices.plain_seconds(1, 1024).unwrap().resident;
    let p4 = prices.verify_seconds(1, 4, 1024).unwrap().resident;
    let p8 = prices.verify_seconds(1, 8, 1024).unwrap().resident;

    let load = Arc::new(DraftLoad::default());
    // Seed moderate acceptance (~0.60^d) so K=3 beats K=7 under the 1.74x M=8 cliff.
    {
        let mut state = load.lock();
        state.depths = (1..=7)
            .map(|d| {
                let p = 0.60f64.powi(d as i32);
                (
                    super::DepthMeans {
                        current: p,
                        usual: p,
                        spread: 0.0,
                        blocks: 16,
                        unscored_rounds: 0,
                    },
                    super::Calibration::EMPTY,
                )
            })
            .collect();
    }

    // --- Phase 1: Whole-bank resident (128/128) ---
    load.observe_cover_reading(false);
    load.observe_streamed(None);
    load.observe_launch_prices(Some(prices.clone()));
    let mut ctrl = DraftController::new(7, Arc::clone(&load));
    let g1 = ctrl.generate(7, 1024, true);
    assert!(g1 > 0, "Phase 1 resident MoE must draft");
    ctrl.timed(
        TimedLaunch::Draft,
        Some(LaunchDuration::settled(Duration::from_millis(3))),
        1,
        g1,
    );
    let block1: Vec<TokenId> = (1..=g1 as u32).map(TokenId).collect();
    ctrl.drafted(g1, &block1, None);
    let v1 = ctrl.verify(7);
    assert!(v1 > 0 && v1 <= 3, "Phase 1 resident MoE must verify narrow (V<=3), got V={v1}");
    let p_v1 = prices.verify_seconds(1, (v1 + 1) as u32, 1024).unwrap().resident;
    ctrl.timed(
        TimedLaunch::Target,
        Some(LaunchDuration::settled(Duration::from_secs_f64(p_v1))),
        1,
        v1 + 1,
    );
    ctrl.committed(&[TokenId(1), TokenId(2), TokenId(99)]);

    // --- Phase 2: Shrink to partially-streamed bank (64/128) with active cover reads ---
    let streamed_prior = StreamedVerifyPrior {
        regime_epoch: 1,
        verify_seconds: vec![0.080, 0.110, 0.140, 0.170, 0.200, 0.230, 0.260, 0.290],
        ..Default::default()
    };
    load.observe_cover_reading(true);
    load.observe_streamed(Some(streamed_prior));
    assert!(load.cover_reading());
    assert!(!load.lock().whole_bank_resident);

    // While cover reads run, neural drafting defers to plain and cold cover timing is not recorded.
    assert_eq!(ctrl.generate(7, 1024, true), 0);
    ctrl.timed(
        TimedLaunch::Target,
        Some(LaunchDuration::settled(Duration::from_millis(400))),
        1,
        1,
    );
    ctrl.committed(&[TokenId(1)]);
    assert!(
        load.lock().target_costs.is_empty(),
        "cold cover-read timings must never pollute target_costs"
    );

    // Cover reads finish (decoupled from StreamedVerifyPrior): drafting resumes under StreamedVerifyPrior.
    load.observe_cover_reading(false);
    assert!(!load.cover_reading(), "cover_reading must never freeze true");
    {
        let state = load.lock();
        let costs = RoundCosts::of(&state, 1024, 1, None);
        assert!(
            (costs.verify(1) - 0.080).abs() < 1e-12,
            "Phase 2 streamed bank must price V(1) from StreamedVerifyPrior, got {}",
            costs.verify(1)
        );
    }
    // Run 3 real streamed rounds recording slow SSD verify timings (250 ms) under TargetRegimeId(Some(1)).
    for _ in 0..3 {
        let g2 = ctrl.generate(7, 1024, true);
        if g2 == 0 {
            ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_millis(90))),
                1,
                1,
            );
            ctrl.committed(&[TokenId(1)]);
        } else {
            ctrl.timed(
                TimedLaunch::Draft,
                Some(LaunchDuration::settled(Duration::from_millis(3))),
                1,
                g2,
            );
            let block2: Vec<TokenId> = (1..=g2 as u32).map(TokenId).collect();
            ctrl.drafted(g2, &block2, None);
            let v2 = ctrl.verify(7);
            ctrl.timed(
                TimedLaunch::Target,
                Some(LaunchDuration::settled(Duration::from_millis(250))),
                1,
                v2 + 1,
            );
            ctrl.committed(&[TokenId(1), TokenId(2), TokenId(99)]);
        }
    }
    assert!(
        !load.lock().target_costs.is_empty(),
        "Phase 2 streamed rounds must have recorded TargetRegimeId(Some(1)) timings"
    );

    // --- Phase 3: Regrow back to whole-bank resident (128/128) ---
    load.observe_cover_reading(false);
    load.observe_streamed(None);
    {
        let state = load.lock();
        assert!(state.whole_bank_resident);
        assert!(!state.cover_reading);
        assert!(
            state.target_costs.is_empty(),
            "regrow to resident must prune stale TargetRegimeId(Some(1)) SSD timings"
        );
        let costs = RoundCosts::of(&state, 1024, 1, None);
        assert!(
            (costs.verify(1) - p1).abs() < 1e-12
                && (costs.verify(4) - p4).abs() < 1e-12
                && (costs.verify(8) - p8).abs() < 1e-12,
            "Phase 3 regrown resident MoE must immediately restore unpoisoned LaunchPrices curve"
        );
    }
    let g3 = ctrl.generate(7, 1024, true);
    assert!(g3 > 0, "Phase 3 regrown resident MoE must draft (DFlash not locked out)");
    ctrl.timed(
        TimedLaunch::Draft,
        Some(LaunchDuration::settled(Duration::from_millis(3))),
        1,
        g3,
    );
    let block3: Vec<TokenId> = (1..=g3 as u32).map(TokenId).collect();
    ctrl.drafted(g3, &block3, None);
    let v3 = ctrl.verify(7);
    assert!(
        v3 > 0 && v3 <= 3,
        "Phase 3 regrown resident MoE must choose narrow optimal verify width (V<=3), got V={v3}"
    );
    // Live resident measurement anchors cleanly at 1.0x without any 250ms SSD carryover.
    let p_v3 = prices.verify_seconds(1, (v3 + 1) as u32, 1024).unwrap().resident;
    ctrl.timed(
        TimedLaunch::Target,
        Some(LaunchDuration::settled(Duration::from_secs_f64(p_v3))),
        1,
        v3 + 1,
    );
    {
        let state = load.lock();
        let costs = RoundCosts::of(&state, 1024, 1, None);
        assert!(
            (costs.verify(8) - p8).abs() < 1e-9,
            "anchored_launch_price_verify must reflect live resident timing without 250ms SSD poisoning: got {:.4}s vs {:.4}s",
            costs.verify(8),
            p8
        );
    }
}

/// Regression test: one-time prompt-KV priming or any non-switching
/// `TimedLaunch::Entry` (including graph-recording `Entry(None)`) on Round 1
/// (`after_drafting == None`) must NEVER contaminate `draft_costs[7]` or drop
/// a settled `Draft(7)` measurement, which previously locked DFlash2 to
/// `generated = 3` on fast GPUs (RTX 5090).
#[test]
fn non_switching_entry_does_not_contaminate_draft_costs() {
    let load = Arc::new(DraftLoad::default());
    let mut ctrl = DraftController::with_lookahead_tail(5, 7, load.clone());
    let ctx = 4096usize;
    let settled_us = |us: u64| Some(LaunchDuration::settled(Duration::from_micros(us)));

    // Pre-round priming entry (expected == None) must be ignored.
    ctrl.timed(TimedLaunch::Entry, settled_us(15_000), 1, 512);

    // Round 1 (after_drafting == None): choose generated = 7.
    let g1 = ctrl.generate(7, ctx, true);
    assert_eq!(g1, 7, "initial DFlash2 round should start at max width 7");

    // Simulate multi-batch prompt-KV priming (18 ms total) arriving between
    // generate() and Draft(7), plus a graph-recording entry (None).
    ctrl.timed(TimedLaunch::Entry, settled_us(11_000), 1, 512);
    ctrl.timed(TimedLaunch::Entry, settled_us(7_000), 1, 512);
    ctrl.timed(TimedLaunch::Entry, None, 1, 512);

    // Actual Draft(7) launch completes in 1.2 ms.
    ctrl.timed(TimedLaunch::Draft, settled_us(1_200), 1, 8);
    let block = [TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5), TokenId(6), TokenId(7)];
    ctrl.drafted(7, &block, None);
    let v1 = ctrl.verify(7);
    assert_eq!(v1, 7);
    ctrl.timed(TimedLaunch::Target, settled_us(5_800), 1, 8);
    ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5), TokenId(99)]);

    {
        let state = load.lock();
        let costs = RoundCosts::of(&state, ctx, 1, Some(true));
        let d7 = costs.draft(7);
        assert!(
            (d7 - 0.0012).abs() < 1e-6,
            "draft_costs[7] must record pure 1.2 ms draft time, not 19.2 ms priming: got {:.4} ms",
            d7 * 1000.0
        );
    }

    // Subsequent rounds with high acceptance must stay on generated = 7 (not clamp to 3).
    let g2 = ctrl.generate(7, ctx + 6, true);
    assert_eq!(g2, 7, "DFlash2 must remain at generated = 7 without priming poisoning");

    // Request 2 sharing the same DraftLoad also starts with after_drafting == None:
    // its prompt priming must not re-poison draft_costs[g_req2].
    let mut ctrl2 = DraftController::with_lookahead_tail(5, 7, load.clone());
    let g_req2 = ctrl2.generate(7, ctx, true);
    assert!(g_req2 > 0);
    ctrl2.timed(TimedLaunch::Entry, settled_us(18_000), 1, 512);
    ctrl2.timed(TimedLaunch::Draft, settled_us(1_200), 1, g_req2 + 1);
    {
        let state = load.lock();
        let costs = RoundCosts::of(&state, ctx, 1, Some(true));
        let dg = costs.draft(g_req2);
        assert!(
            (dg - 0.0012).abs() < 1e-6,
            "Request 2 Round 1 entry must not re-poison draft_costs[{g_req2}]: got {:.4} ms",
            dg * 1000.0
        );
    }
}

/// Catch-up `TimedLaunch::Entry` after zero-cost PLD rounds (`after_drafting == Some(true)`,
/// `switch == None`) must NOT be folded into steady-state `draft_costs[generated]`.
#[test]
fn pld_catchup_entry_does_not_contaminate_draft_costs() {
    let load = Arc::new(DraftLoad::default());
    let mut ctrl = DraftController::with_lookahead_tail(5, 7, load.clone());
    let ctx = 4096usize;
    let settled_us = |us: u64| Some(LaunchDuration::settled(Duration::from_micros(us)));

    // Round 1: establish a live non-zero neural draft cost (2.0 ms) so zero-cost
    // PLD strictly beats neural drafting when a suffix match appears.
    let g1 = ctrl.generate(7, ctx, true);
    assert_eq!(g1, 7);
    ctrl.timed(TimedLaunch::Draft, settled_us(2_000), 1, 8);
    let block1 = [TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5), TokenId(6), TokenId(7)];
    ctrl.drafted(7, &block1, None);
    let _ = ctrl.verify(7);
    ctrl.timed(TimedLaunch::Target, settled_us(5_800), 1, 8);
    ctrl.committed(&[TokenId(1), TokenId(99)]);

    // Round 2: zero-cost PLD round sets after_drafting = Some(true) without running drafter.
    let decision = ctrl.generate_with_pld(7, ctx + 2, true, 7);
    assert!(
        matches!(decision, super::DraftDecision::Pld { .. }),
        "expected PLD decision when suffix match is available, got {decision:?}"
    );
    let pld_block = [TokenId(10), TokenId(11), TokenId(12), TokenId(13), TokenId(14), TokenId(15), TokenId(16)];
    ctrl.drafted_pld(&pld_block);
    ctrl.timed(TimedLaunch::Target, settled_us(5_800), 1, 8);
    ctrl.committed(&[TokenId(10), TokenId(11), TokenId(12), TokenId(13), TokenId(14), TokenId(15), TokenId(99)]);

    // Round 3: neural draft with no PLD match; switch == None (after_drafting == Some(true)),
    // preceded by an 8 ms catch-up Entry of rows accumulated during PLD.
    let decision3 = ctrl.generate_with_pld(7, ctx + 9, true, 0);
    let super::DraftDecision::Neural(g3) = decision3 else {
        panic!("expected Neural draft on Round 3, got {decision3:?}");
    };
    ctrl.timed(TimedLaunch::Entry, settled_us(8_000), 1, 24);
    ctrl.timed(TimedLaunch::Draft, settled_us(1_100), 1, g3 + 1);
    {
        let state = load.lock();
        let costs = RoundCosts::of(&state, ctx + 9, 1, Some(true));
        let dg = costs.draft(g3);
        assert!(
            dg <= 0.0020 + 1e-6,
            "PLD catch-up entry must not inflate draft_costs[{g3}] to ~9 ms: got {:.4} ms",
            dg * 1000.0
        );
    }
}

/// Seed a resident load at 4k context where `verify(8)` (`14 ms`) and drafts
/// are proven, while `verify(16)` holds a single spiked `len == 1` observation.
fn resident_spiked_singleton_load(spiked_v16_s: f64) -> Arc<DraftLoad> {
    let load = Arc::new(DraftLoad::default());
    {
        let mut state = load.lock();
        let ctx = 4096usize;
        let drafts = state
            .draft_costs
            .entry((DraftRegimeId(None), ctx, 1))
            .or_default();
        drafts.insert(7, super::Durations::settled(&[(1, 0.0025), (2, 0.0025), (3, 0.0025)]));
        drafts.insert(15, super::Durations::settled(&[(1, 0.0037), (2, 0.0037), (3, 0.0037)]));
        let target = state
            .target_costs
            .entry((TargetRegimeId(None), ctx, 1))
            .or_default();
        target.outcomes.insert(
            super::TargetTimingKey::pure(1),
            super::Durations::settled(&[(1, 0.0124), (2, 0.0124), (3, 0.0124)]),
        );
        target.outcomes.insert(
            super::TargetTimingKey::pure(8),
            super::Durations::settled(&[(2, 0.0140), (3, 0.0140), (4, 0.0140)]),
        );
        target.outcomes.insert(
            super::TargetTimingKey::pure(16),
            super::Durations::settled(&[(1, spiked_v16_s)]),
        );
        state.rounds = 5;
    }
    load
}

#[test]
fn singleton_confirmation_recovers_from_transient_verify_spike_and_drift_reset() {
    // 60 ms -> 21.5 ms (>2.5x cold-to-warm cliff reset) recovers via the shared
    // 1% (`LOOK_SHARE`) `look_seconds` budget once full `modeled_loss` (~30.7 ms)
    // is earned (~190 rounds at 16.5 ms/round), then stays at (G=15, V=15).
    let load = resident_spiked_singleton_load(0.060);
    let mut ctrl = DraftController::new(15, Arc::clone(&load));
    let tokens: Vec<TokenId> = (1..=15).map(TokenId).collect();
    let mut pos = 2100usize;
    let mut recovered_at = None;
    for step in 0..260 {
        let g = ctrl.generate(15, pos, true);
        assert!(g > 0, "step {step} should draft");
        let draft_ms = if g == 15 { 3_700 } else { 2_500 };
        ctrl.timed(TimedLaunch::Draft, Some(LaunchDuration::settled(Duration::from_micros(draft_ms))), 1, g);
        ctrl.drafted(g, &tokens[..g], None);
        let v = ctrl.verify(15);
        let verify_us = if v == 15 { 21_500 } else { 14_000 };
        ctrl.timed(TimedLaunch::Target, Some(LaunchDuration::settled(Duration::from_micros(verify_us))), 1, 1 + v);
        let mut committed = tokens[..v].to_vec();
        committed.push(TokenId(999));
        ctrl.committed(&committed);
        pos += committed.len();
        if v == 15 {
            recovered_at = Some(step);
            break;
        }
    }
    let step = recovered_at.expect("singleton confirmation probe must recover verify(16) under 1% budget");
    assert!(step >= 100 && step <= 230, "probe should wait for full modeled_loss under 1% budget, got step {step}");
    // Subsequent rounds must immediately stay at (G=15, V=15) without re-probing.
    for _ in 0..5 {
        let g = ctrl.generate(15, pos, true);
        assert_eq!(g, 15);
        assert!(!ctrl.choice().look);
        ctrl.timed(TimedLaunch::Draft, Some(LaunchDuration::settled(Duration::from_micros(3_700))), 1, 15);
        ctrl.drafted(15, &tokens, None);
        let v = ctrl.verify(15);
        assert_eq!(v, 15);
        ctrl.timed(TimedLaunch::Target, Some(LaunchDuration::settled(Duration::from_micros(21_500))), 1, 16);
        let mut committed = tokens.clone();
        committed.push(TokenId(999));
        ctrl.committed(&committed);
        pos += committed.len();
    }
    assert!(load.lock().active_singleton_probe.is_none());
}

#[test]
fn singleton_confirmation_handles_mismatches_without_lockout_or_free_retry() {
    let tokens: Vec<TokenId> = (1..=15).map(TokenId).collect();
    // Case A: Cheap merged batch (`sequences = 2`, 10 ms) releases reservation
    // with ZERO refund even though elapsed < E[tokens]/rate, preventing free retries.
    {
        let load = resident_spiked_singleton_load(0.060);
        load.lock().look_seconds = 0.035; // pre-funded full modeled_loss (~30.7 ms)
        let mut ctrl = DraftController::new(15, Arc::clone(&load));
        let g = ctrl.generate(15, 3800, true);
        assert_eq!(g, 15);
        assert!(load.lock().active_singleton_probe.is_some());
        let after_reserve = load.lock().look_seconds;
        assert!(after_reserve < 0.010, "full modeled_loss must be debited upfront");
        ctrl.timed(TimedLaunch::Draft, Some(LaunchDuration::settled(Duration::from_micros(3_700))), 1, 15);
        ctrl.drafted(15, &tokens, None);
        let v = ctrl.verify(15);
        assert_eq!(v, 15);
        // Cheap merged batch (2 sequences, 24 rows, only 10 ms): must NOT refund!
        ctrl.timed(TimedLaunch::Target, Some(LaunchDuration::settled(Duration::from_millis(10))), 2, 24);
        let mut committed = tokens.clone();
        committed.push(TokenId(999));
        ctrl.committed(&committed);
        let state = load.lock();
        assert!(state.active_singleton_probe.is_none(), "merged batch must release active reservation");
        assert!(
            (state.look_seconds - after_reserve).abs() < 1e-9,
            "cheap merged batch must settle as SpentMismatch with zero refund: before={after_reserve}, after={}",
            state.look_seconds
        );
        drop(state);
        ctrl.sequences = 1;
        let g_next = ctrl.generate(15, 3816, true);
        assert_eq!(g_next, 7, "must not freely retry immediately after spent merged mismatch");
    }
    // Case B: Budget-truncated launch (`rows = 2` instead of `16`, fast 12 ms)
    // settles as SpentMismatch with zero refund.
    {
        let load = resident_spiked_singleton_load(0.060);
        load.lock().look_seconds = 0.035;
        let mut ctrl = DraftController::new(15, Arc::clone(&load));
        assert_eq!(ctrl.generate(15, 3800, true), 15);
        let after_reserve = load.lock().look_seconds;
        ctrl.timed(TimedLaunch::Draft, Some(LaunchDuration::settled(Duration::from_micros(3_700))), 1, 15);
        ctrl.drafted(15, &tokens, None);
        assert_eq!(ctrl.verify(15), 15);
        ctrl.timed(TimedLaunch::Target, Some(LaunchDuration::settled(Duration::from_millis(12))), 1, 2);
        let state = load.lock();
        assert!(state.active_singleton_probe.is_none());
        assert!((state.look_seconds - after_reserve).abs() < 1e-9, "truncated launch must not refund");
    }
    // Case C: Untimed draft (`None` duration) + fast matching target settles as
    // SpentMismatch with zero refund.
    {
        let load = resident_spiked_singleton_load(0.060);
        load.lock().look_seconds = 0.035;
        let mut ctrl = DraftController::new(15, Arc::clone(&load));
        assert_eq!(ctrl.generate(15, 3800, true), 15);
        let after_reserve = load.lock().look_seconds;
        ctrl.timed(TimedLaunch::Draft, None, 1, 15);
        ctrl.drafted(15, &tokens, None);
        assert_eq!(ctrl.verify(15), 15);
        ctrl.timed(TimedLaunch::Target, Some(LaunchDuration::settled(Duration::from_micros(21_500))), 1, 16);
        let state = load.lock();
        assert!(state.active_singleton_probe.is_none());
        assert!((state.look_seconds - after_reserve).abs() < 1e-9, "untimed draft must not refund");
    }
    // Case D: Untimed target (`None` duration) settles as SpentMismatch with zero refund.
    {
        let load = resident_spiked_singleton_load(0.060);
        load.lock().look_seconds = 0.035;
        let mut ctrl = DraftController::new(15, Arc::clone(&load));
        assert_eq!(ctrl.generate(15, 3800, true), 15);
        let after_reserve = load.lock().look_seconds;
        ctrl.timed(TimedLaunch::Draft, Some(LaunchDuration::settled(Duration::from_micros(3_700))), 1, 15);
        ctrl.drafted(15, &tokens, None);
        assert_eq!(ctrl.verify(15), 15);
        ctrl.timed(TimedLaunch::Target, None, 1, 16);
        let state = load.lock();
        assert!(state.active_singleton_probe.is_none());
        assert!((state.look_seconds - after_reserve).abs() < 1e-9, "untimed target must not refund");
    }
}

#[test]
fn singleton_confirmation_drop_unsealed_refunds_and_sealed_keeps_debit() {
    let tokens: Vec<TokenId> = (1..=15).map(TokenId).collect();
    // Unsubmitted drop (queued behind an unanchored round before any Draft is
    // dispatched) refunds reserved credit to the shared look budget.
    {
        let load = resident_spiked_singleton_load(0.060);
        load.lock().look_seconds = 0.035;
        {
            let mut ctrl = DraftController::new(15, Arc::clone(&load));
            let g = ctrl.generate(15, 3800, false);
            assert_eq!(g, 0, "unanchored round queues behind before dispatching Draft");
            assert!(load.lock().active_singleton_probe.is_some());
            assert!(load.lock().look_seconds < 0.010);
        }
        let state = load.lock();
        assert!(state.active_singleton_probe.is_none());
        assert!(
            (state.look_seconds - 0.035).abs() < 1e-3,
            "drop before Draft submission must refund look_seconds"
        );
    }
    // Drop AFTER `generate` dispatched `DraftDecision::Neural(15)` (even before
    // `timed(Draft)`, matching scheduler cancellation of a completed Head flight)
    // keeps debit so no spent work is refunded.
    {
        let load = resident_spiked_singleton_load(0.060);
        load.lock().look_seconds = 0.035;
        let after_reserve;
        {
            let mut ctrl = DraftController::new(15, Arc::clone(&load));
            assert_eq!(ctrl.generate(15, 3800, true), 15);
            after_reserve = load.lock().look_seconds;
        }
        let state = load.lock();
        assert!(state.active_singleton_probe.is_none());
        assert!(
            (state.look_seconds - after_reserve).abs() < 1e-9,
            "drop after Neural dispatch must keep debit even before timed(Draft)"
        );
    }
    // Sealed drop (aborted mid-flight after `verify()`) releases reservation without refund.
    {
        let load = resident_spiked_singleton_load(0.060);
        load.lock().look_seconds = 0.035;
        let after_reserve;
        {
            let mut ctrl = DraftController::new(15, Arc::clone(&load));
            assert_eq!(ctrl.generate(15, 3800, true), 15);
            after_reserve = load.lock().look_seconds;
            ctrl.timed(TimedLaunch::Draft, Some(LaunchDuration::settled(Duration::from_micros(3_700))), 1, 15);
            ctrl.drafted(15, &tokens, None);
            assert_eq!(ctrl.verify(15), 15);
        }
        let state = load.lock();
        assert!(state.active_singleton_probe.is_none());
        assert!((state.look_seconds - after_reserve).abs() < 1e-9, "sealed drop must keep debit");
    }
}

#[test]
fn singleton_confirmation_pld_source_flip_proven_wider_and_shorter_context_cap() {
    // Case A: PLD confirms spiked singleton `verify(16)` with zero neural draft cost,
    // EVEN when the spike caused PLD to temporarily lose to neural (source flip!).
    {
        let load = resident_spiked_singleton_load(0.060);
        {
            let mut state = load.lock();
            state.look_seconds = 0.035;
        }
        let mut ctrl = DraftController::new(15, Arc::clone(&load));
        // Seed PLD depth 7 with lower acceptance (0.5) while neural depths are 1.0:
        // at V(8), neural (8 / 16.5ms = 485 tok/s) beats PLD (~6.5 / 14ms = 464 tok/s),
        // so NEURAL is the live incumbent! Yet if V(16) drops from 60ms -> 14ms anchor,
        // PLD (0ms draft) or neural beats the incumbent and confirms V(16).
        for _ in 0..4 {
            ctrl.drafted_pld(&(1..=15).map(TokenId).collect::<Vec<_>>());
            ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5), TokenId(999)]);
        }
        // First confirm with full-acceptance PLD (PLD incumbent confirming its own spiked V(16)):
        let load_pld = resident_spiked_singleton_load(0.060);
        load_pld.lock().look_seconds = 0.035;
        let mut ctrl_pld = DraftController::new(15, Arc::clone(&load_pld));
        let decision = ctrl_pld.generate_with_pld(15, 3800, true, 15);
        assert_eq!(
            decision,
            super::DraftDecision::Pld { verified: 15, front: 0 },
            "PLD must confirm spiked singleton V=15 once budget is ready"
        );
        assert!(ctrl_pld.choice().look);
        let pld_tokens: Vec<TokenId> = (1..=15).map(TokenId).collect();
        ctrl_pld.drafted_pld(&pld_tokens);
        ctrl_pld.timed(TimedLaunch::Target, Some(LaunchDuration::settled(Duration::from_micros(21_500))), 1, 16);
        let mut committed = pld_tokens.clone();
        committed.push(TokenId(999));
        ctrl_pld.committed(&committed);
        let next = ctrl_pld.generate_with_pld(15, 3816, true, 15);
        assert_eq!(next, super::DraftDecision::Pld { verified: 15, front: 0 });
        assert!(!ctrl_pld.choice().look);
    }
    // Case B: Proven wider V(16)=40ms must NOT suppress confirming singleton V(8)=100ms
    // when limit=7 makes V(16) unreachable (`dominated_by_proven_wider` removed).
    {
        let load = Arc::new(DraftLoad::default());
        {
            let mut state = load.lock();
            let ctx = 4096usize;
            let drafts = state.draft_costs.entry((DraftRegimeId(None), ctx, 1)).or_default();
            drafts.insert(1, super::Durations::settled(&[(1, 0.0020), (2, 0.0020), (3, 0.0020)]));
            drafts.insert(3, super::Durations::settled(&[(1, 0.0020), (2, 0.0020), (3, 0.0020)]));
            drafts.insert(7, super::Durations::settled(&[(1, 0.0025), (2, 0.0025), (3, 0.0025)]));
            let target = state.target_costs.entry((TargetRegimeId(None), ctx, 1)).or_default();
            target.outcomes.insert(
                super::TargetTimingKey::pure(1),
                super::Durations::settled(&[(1, 0.010), (2, 0.010), (3, 0.010)]),
            );
            target.outcomes.insert(
                super::TargetTimingKey::pure(2),
                super::Durations::settled(&[(1, 0.010), (2, 0.010), (3, 0.010)]),
            );
            target.outcomes.insert(
                super::TargetTimingKey::pure(4),
                super::Durations::settled(&[(1, 0.010), (2, 0.010), (3, 0.010)]),
            );
            target.outcomes.insert(
                super::TargetTimingKey::pure(8),
                super::Durations::settled(&[(2, 0.100)]), // singleton spike (true 12 ms)
            );
            target.outcomes.insert(
                super::TargetTimingKey::pure(16),
                super::Durations::settled(&[(1, 0.040), (2, 0.040), (3, 0.040)]),
            );
            state.rounds = 5;
            state.look_seconds = 0.050; // enough for effective V(8) capped to 40 ms
        }
        let mut ctrl = DraftController::new(15, Arc::clone(&load));
        let g = ctrl.generate(7, 3800, true);
        assert_eq!(g, 7, "V(8) must confirm despite proven V(16)=40ms when limit=7");
        assert!(ctrl.choice().look);
        let tokens: Vec<TokenId> = (1..=7).map(TokenId).collect();
        ctrl.timed(TimedLaunch::Draft, Some(LaunchDuration::settled(Duration::from_micros(2_500))), 1, 7);
        ctrl.drafted(7, &tokens, None);
        assert_eq!(ctrl.verify(7), 7);
    }
    // Case C: Shorter-context cap (`200ms` raw singleton capped to `30ms` effective by
    // proven shorter context) must NOT subtract raw `200ms` to fabricate a `1ns` round.
    {
        let load = Arc::new(DraftLoad::default());
        {
            let mut state = load.lock();
            let drafts = state.draft_costs.entry((DraftRegimeId(None), 4096, 1)).or_default();
            drafts.insert(7, super::Durations::settled(&[(1, 0.0025), (2, 0.0025), (3, 0.0025)]));
            drafts.insert(15, super::Durations::settled(&[(1, 0.0037), (2, 0.0037), (3, 0.0037)]));
            // Shorter context 2048 proves V(16)=15ms -> scaled 2x = 30ms cap at 4096.
            let short = state.target_costs.entry((TargetRegimeId(None), 2048, 1)).or_default();
            short.outcomes.insert(
                super::TargetTimingKey::pure(16),
                super::Durations::settled(&[(1, 0.015), (2, 0.015), (3, 0.015)]),
            );
            let target = state.target_costs.entry((TargetRegimeId(None), 4096, 1)).or_default();
            target.outcomes.insert(
                super::TargetTimingKey::pure(8),
                super::Durations::settled(&[(1, 0.014), (2, 0.014), (3, 0.014)]),
            );
            target.outcomes.insert(
                super::TargetTimingKey::pure(16),
                super::Durations::settled(&[(2, 0.200)]), // raw 200ms, capped to 30ms effective!
            );
            state.rounds = 5;
        }
        let state = load.lock();
        let costs = RoundCosts::of(&state, 4096, 1, None);
        let pass_costs = costs.pass_cost_model(15, 15);
        let right = vec![1.0; 15];
        let (live, optimistic) =
            DraftController::score_singleton_probe(0.0037, 15, &right, &pass_costs, 0.014)
                .expect("30ms effective > 14ms anchor");
        assert!(
            (live.total_round_seconds - 0.0337).abs() < 1e-6,
            "live round must use 30ms effective cap, got {}",
            live.total_round_seconds
        );
        assert!(
            (optimistic.total_round_seconds - 0.0177).abs() < 1e-6,
            "optimistic round must reprice to 14ms anchor (17.7ms total), NOT 1ns: got {}",
            optimistic.total_round_seconds
        );
    }
    // Case D: Flat equal draft (`D7 == D15`), imperfect sustained prefix,
    // positive tail, fixed context, starting at `look_seconds == 0.0`: generic
    // zero-loss looks must NOT reset or starve `look_seconds` while saving for
    // singleton `V(16)` confirmation.
    {
        let load = resident_spiked_singleton_load(0.048);
        {
            let mut state = load.lock();
            let drafts = state
                .draft_costs
                .entry((DraftRegimeId(None), 4096, 1))
                .or_default();
            drafts.insert(7, super::Durations::settled(&[(1, 0.0037), (2, 0.0037), (3, 0.0037)]));
            drafts.insert(15, super::Durations::settled(&[(1, 0.0037), (2, 0.0037), (3, 0.0037)]));
            state.look_seconds = 0.0;
        }
        let mut ctrl = DraftController::new(15, Arc::clone(&load));
        // Real token stream with imperfect sustained prefix (~75% accept through
        // depth 12, positive tail past depth 7) so blocks drafted at G=15 and
        // verified at V=7 genuinely score depths 8..12 as matching across rounds!
        let mut cursor = 0usize;
        let mut confirmed = false;
        for step in 0..800 {
            let g = ctrl.generate(15, 3800, true);
            assert!(g > 0, "step {step} should draft");
            ctrl.timed(TimedLaunch::Draft, Some(LaunchDuration::settled(Duration::from_micros(3_700))), 1, g);
            // Predict stream tokens, with a miss every 16th stream token (imperfect
            // prefix + positive tail past depth 7).
            let proposals: Vec<TokenId> = (0..g)
                .map(|i| {
                    let pos = cursor + i;
                    if pos % 16 == 15 {
                        TokenId(999_999)
                    } else {
                        TokenId((pos + 1) as u32)
                    }
                })
                .collect();
            ctrl.drafted(g, &proposals, None);
            let v = ctrl.verify(15);
            let verify_us = if v == 15 { 21_500 } else { 14_000 };
            ctrl.timed(TimedLaunch::Target, Some(LaunchDuration::settled(Duration::from_micros(verify_us))), 1, 1 + v);
            let mut committed = Vec::new();
            for (i, &tok) in proposals[..v].iter().enumerate() {
                let truth = TokenId((cursor + i + 1) as u32);
                committed.push(truth);
                if tok != truth {
                    break;
                }
                if i + 1 == v {
                    committed.push(TokenId((cursor + v + 1) as u32));
                }
            }
            cursor += committed.len();
            ctrl.committed(&committed);
            if v == 15 {
                confirmed = true;
                break;
            }
        }
        assert!(confirmed, "flat D7==D15 with imperfect prefix and positive tail starting at zero must confirm V(16) without starvation");
    }
    // Case E: Yielded resident load where spiked singleton V(2)=19ms makes PLD
    // lose to proven plain V(1)=10ms (`plain=100 tok/s`, live `PLD=94.74`,
    // optimistic `PLD=180`): unfunded round accrues `look_seconds` and falls
    // back to Plain, then funded round probes PLD and recovers!
    {
        let load = Arc::new(DraftLoad::default());
        {
            let mut state = load.lock();
            state.drafter_yielded = true;
            let target = state
                .target_costs
                .entry((TargetRegimeId(None), 4096, 1))
                .or_default();
            target.outcomes.insert(
                super::TargetTimingKey::pure(1),
                super::Durations::settled(&[(1, 0.010), (2, 0.010), (3, 0.010)]),
            );
            target.outcomes.insert(
                super::TargetTimingKey::pure(2),
                super::Durations::settled(&[(2, 0.019)]),
            );
            state.rounds = 4;
            state.look_seconds = 0.0;
        }
        let mut ctrl = DraftController::new(15, Arc::clone(&load));
        // Seed pld_right[0] = 0.8 (4 hits, 1 miss).
        for i in 0..5 {
            ctrl.drafted_pld(&[TokenId(1)]);
            let committed = if i == 4 { vec![TokenId(999)] } else { vec![TokenId(1), TokenId(999)] };
            ctrl.committed(&committed);
        }
        // Unfunded round: falls back to Plain AND accrues positive look_seconds.
        let d_unfunded = ctrl.generate_with_pld(15, 3800, true, 1);
        assert_eq!(d_unfunded, super::DraftDecision::Plain, "unfunded yielded plain-wins must fall back to Plain");
        assert!(load.lock().look_seconds > 0.0, "unfunded yielded round must accrue look_seconds toward PLD confirmation");
        // Funded round (2ms balance >= ~1ms modeled loss): probes PLD V=1!
        load.lock().look_seconds = 0.002;
        let d_funded = ctrl.generate_with_pld(15, 3801, true, 1);
        assert_eq!(
            d_funded,
            super::DraftDecision::Pld { verified: 1, front: 0 },
            "funded yielded plain-wins must probe spiked PLD V=1"
        );
        assert!(ctrl.choice().look);
    }
}

/// Regression for Qwen 4 block-0 cold-sample poisoning: when an unproven verify
/// bucket (`count < COST_SAMPLES`) observes a cold first-ever round (19.76 ms)
/// followed by a warm round (8.17 ms, ratio 0.413 — just above the proven 0.40
/// threshold), the cold sample must be evicted immediately so a single transient
/// graph-record blip (11.90 ms) cannot seal `proven() = true` at an inflated
/// median and permanently cap `verified` below 7.
#[test]
fn unproven_verify_bucket_evicts_cold_first_sample_on_warm_drop() {
    // 1. Direct `Durations` unit check on the exact Qwen 4 block-0 sequence:
    //    Round 1: 19.76 ms (cold first-ever CUDA graph capture)
    //    Round 2:  8.17 ms (ratio 0.413 < 0.65 unproven cliff -> evicts 19.76 ms!)
    //    Round 6: 11.90 ms (single graph-record blip -> len == 2, unproven, cost == 8.17 ms)
    //    Round 7:  8.20 ms (proves at median 8.20 ms, NOT 11.90 ms)
    let mut d = super::Durations::default();
    d.record(1, 0.01976, false);
    assert!(!d.proven());
    d.record(2, 0.00817, false);
    assert!(!d.proven());
    assert!(
        (d.cost() - 0.00817).abs() < 1e-6,
        "warm 8.17 ms must evict cold 19.76 ms; got {:.2} ms",
        d.cost() * 1000.0
    );
    d.record(6, 0.01190, false);
    assert!(
        !d.proven(),
        "after evicting cold 19.76 ms, a single 11.90 ms blip must leave len == 2 (unproven)"
    );
    assert!(
        (d.cost() - 0.00817).abs() < 1e-6,
        "2-sample lower median must stay at 8.17 ms, got {:.2} ms",
        d.cost() * 1000.0
    );
    d.record(7, 0.00820, false);
    assert!(d.proven());
    assert!(
        (d.cost() - 0.00820).abs() < 1e-6,
        "proven verify{{8}} median must converge to 8.20 ms, got {:.2} ms",
        d.cost() * 1000.0
    );

    // 2. End-to-end `DraftController` check: once proven at 8.20 ms (vs verify{6}
    //    at 7.60 ms), strong code acceptance keeps `verified = 7` instead of capping at 5.
    let load = Arc::new(DraftLoad::default());
    let mut ctrl = DraftController::with_lookahead_tail(5, 7, load.clone());
    let ctx = 4096usize;
    let settled_us = |us: u64| Some(LaunchDuration::settled(Duration::from_micros(us)));
    let block = [TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5), TokenId(6), TokenId(7)];
    let accept_all = [
        TokenId(1), TokenId(2), TokenId(3), TokenId(4),
        TokenId(5), TokenId(6), TokenId(7), TokenId(99),
    ];
    // Establish warm verify{6} (7.60 ms) and strong acceptance, plus the
    // cold->warm->blip->warm verify{8} sequence in the same `DraftLoad`.
    {
        let mut state = load.lock();
        let target = state
            .target_costs
            .entry((TargetRegimeId(None), 4096, 1))
            .or_default();
        target.outcomes.insert(
            TargetTimingKey::pure(6),
            super::Durations::settled(&[(1, 0.00760), (2, 0.00760), (3, 0.00760)]),
        );
        target.outcomes.insert(TargetTimingKey::pure(8), d);
        let drafts = state
            .draft_costs
            .entry((DraftRegimeId(None), 4096, 1))
            .or_default();
        drafts.insert(5, super::Durations::settled(&[(1, 0.00110), (2, 0.00110), (3, 0.00110)]));
        drafts.insert(7, super::Durations::settled(&[(1, 0.00110), (2, 0.00110), (3, 0.00110)]));
        state.rounds = 10;
    }
    let mut pos = ctx;
    for _ in 0..8 {
        let g = ctrl.generate(7, pos, true);
        if g == 0 {
            ctrl.timed(TimedLaunch::Target, settled_us(5_800), 1, 1);
            ctrl.committed(&[TokenId(99)]);
            pos += 1;
            continue;
        }
        ctrl.timed(TimedLaunch::Draft, settled_us(1_100), 1, g + 1);
        ctrl.drafted(g, &block[..g], None);
        let v = ctrl.verify(g);
        let rows = v + 1;
        let us = if rows == 8 { 8_200 } else { 7_600 };
        ctrl.timed(TimedLaunch::Target, settled_us(us), 1, rows);
        ctrl.committed(&accept_all[..=v]);
        pos += v + 1;
    }
    let g_final = ctrl.generate(7, pos, true);
    assert_eq!(g_final, 7, "unpoisoned controller must generate 7 proposals");
    ctrl.timed(TimedLaunch::Draft, settled_us(1_100), 1, 8);
    ctrl.drafted(7, &block, None);
    assert_eq!(ctrl.verify(7), 7, "unpoisoned controller must verify 7 proposals (not capped at 5)");
}

#[test]
fn unmeasured_non_pow2_verify_prices_from_live_padded_class() {
    let load = Arc::new(DraftLoad::default());
    {
        let mut state = load.lock();
        let target = state
            .target_costs
            .entry((TargetRegimeId(None), 4096, 1))
            .or_default();
        target.outcomes.insert(
            super::TargetTimingKey::pure(1),
            super::Durations::settled(&[(1, 0.027), (2, 0.027), (3, 0.027)]),
        );
        target.outcomes.insert(
            super::TargetTimingKey::pure(8),
            super::Durations::settled(&[(1, 0.031), (2, 0.031), (3, 0.031)]),
        );
        target.outcomes.insert(
            super::TargetTimingKey::pure(16),
            super::Durations::settled(&[(1, 0.060)]),
        );
        let drafts = state
            .draft_costs
            .entry((DraftRegimeId(None), 4096, 1))
            .or_default();
        drafts.insert(7, super::Durations::settled(&[(1, 0.006), (2, 0.006), (3, 0.006)]));
        state.rounds = 4;
    }
    let mut ctrl = DraftController::new(15, Arc::clone(&load));
    // Verify(10) is unmeasured and shares physical row class 16 (60ms vs 31ms):
    // a 2-token PLD leaf-graft onto a 7-token neural spine must NOT verify 9
    // tokens (10 rows) by treating crossing 8 -> 10 as free.
    {
        let state = load.lock();
        let costs = RoundCosts::of(&state, 4096, 1, Some(true));
        let v10 = costs.verify(10);
        assert!(
            (v10 - 0.060).abs() < 1e-6,
            "unmeasured verify(10) must inherit live same-class verify(16)=60ms, got {:.4}ms",
            v10 * 1000.0
        );
    }
    let g = ctrl.generate(15, 3800, true);
    assert!(g >= 7);
    let neural: Vec<TokenId> = (1..=7).map(TokenId).collect();
    let graft = [TokenId(100), TokenId(101)];
    ctrl.drafted_with_graft(7, &neural, None, &graft);
    let v = ctrl.verify(15);
    assert_eq!(
        v, 7,
        "2-token PLD leaf-graft crossing 8->10 padded cliff (31ms->60ms) must stay at v=7, got v={v}"
    );
    // Proven same-class outcome MUST override an unproven singleton in the
    // same class: V(8)=31, V(12)=35 proven, V(16)=100 singleton -> V(13)=35!
    // And larger batch rows follow batching::row_class (129 -> 192, not 256).
    {
        let mut state = load.lock();
        let target = state
            .target_costs
            .entry((TargetRegimeId(None), 4096, 1))
            .or_default();
        target.outcomes.insert(
            super::TargetTimingKey::pure(12),
            super::Durations::settled(&[(2, 0.035), (3, 0.035), (4, 0.035)]),
        );
        target.outcomes.insert(
            super::TargetTimingKey::pure(16),
            super::Durations::settled(&[(4, 0.100)]),
        );
        target.outcomes.insert(
            super::TargetTimingKey::pure(192),
            super::Durations::settled(&[(2, 0.180), (3, 0.180), (4, 0.180)]),
        );
        target.outcomes.insert(
            super::TargetTimingKey::pure(256),
            super::Durations::settled(&[(4, 0.400)]),
        );
        let costs = RoundCosts::of(&state, 4096, 1, Some(true));
        let v13 = costs.verify(13);
        assert!(
            (v13 - 0.035).abs() < 1e-6,
            "proven same-class V(12)=35ms must override singleton V(16)=100ms for V(13): got {:.4}ms",
            v13 * 1000.0
        );
        let v129 = costs.verify(129);
        assert!(
            (v129 - 0.180).abs() < 1e-6,
            "129 rows belongs to batching::row_class 192 (180ms), not 256 (400ms): got {:.4}ms",
            v129 * 1000.0
        );
    }
    // Reverse singleton side (no wider proven): proven V(8)=31, singleton
    // V(10)=100, proven V(12)=35 -> querying V(13) MUST still return 35ms
    // (same-class singleton V(10)=100 must NOT enter narrower_class_floor).
    {
        let load2 = Arc::new(DraftLoad::default());
        {
            let mut state = load2.lock();
            let target = state
                .target_costs
                .entry((TargetRegimeId(None), 4096, 1))
                .or_default();
            target.outcomes.insert(
                super::TargetTimingKey::pure(8),
                super::Durations::settled(&[(1, 0.031), (2, 0.031), (3, 0.031)]),
            );
            target.outcomes.insert(
                super::TargetTimingKey::pure(10),
                super::Durations::settled(&[(2, 0.100)]),
            );
            target.outcomes.insert(
                super::TargetTimingKey::pure(12),
                super::Durations::settled(&[(2, 0.035), (3, 0.035), (4, 0.035)]),
            );
            state.rounds = 5;
        }
        let state = load2.lock();
        let costs = RoundCosts::of(&state, 4096, 1, Some(true));
        let v13 = costs.verify(13);
        assert!(
            (v13 - 0.035).abs() < 1e-6,
            "same-class singleton V(10)=100ms must not raise lower floor above proven V(12)=35ms for V(13): got {:.4}ms",
            v13 * 1000.0
        );
    }

    // Cross-context P2 case: singleton V(10)=100ms in ctx=2048 must NOT enter
    // `narrower_class_floor` and override proven V(12)=35ms in ctx=4096 when
    // querying V(13) at ctx=4096.
    {
        let load3 = Arc::new(DraftLoad::default());
        {
            let mut state = load3.lock();
            let t2048 = state
                .target_costs
                .entry((TargetRegimeId(None), 2048, 1))
                .or_default();
            t2048.outcomes.insert(
                super::TargetTimingKey::pure(10),
                super::Durations::settled(&[(2, 0.100)]),
            );
            let t4096 = state
                .target_costs
                .entry((TargetRegimeId(None), 4096, 1))
                .or_default();
            t4096.outcomes.insert(
                super::TargetTimingKey::pure(8),
                super::Durations::settled(&[(1, 0.031), (2, 0.031), (3, 0.031)]),
            );
            t4096.outcomes.insert(
                super::TargetTimingKey::pure(12),
                super::Durations::settled(&[(2, 0.035), (3, 0.035), (4, 0.035)]),
            );
            state.rounds = 5;
        }
        let state = load3.lock();
        let costs = RoundCosts::of(&state, 4096, 1, Some(true));
        let v13 = costs.verify(13);
        assert!(
            (v13 - 0.035).abs() < 1e-6,
            "cross-context same-class singleton V(10)=100ms in ctx2048 must not override proven V(12)=35ms in ctx4096: got {:.4}ms",
            v13 * 1000.0
        );
    }
}

#[test]
fn pld_catchup_next_action_outcomes_flip_decision_at_identical_acceptance() {
    let load = Arc::new(DraftLoad::default());
    let ctx = 4096usize;
    let settled_us = |us: u64| Some(LaunchDuration::settled(Duration::from_micros(us)));
    let seed_equal_acceptance = |state: &mut super::DraftLoadState| {
        // Identical 80% full-block acceptance on BOTH neural and PLD (exact same yield!).
        state.depths = (0..7)
            .map(|_| {
                let mut m = super::DepthMeans::UNSCORED;
                for r in 0..10 {
                    m.score(r < 8);
                }
                (m, super::Calibration::EMPTY)
            })
            .collect();
        state.pld_depths = (0..7)
            .map(|_| {
                let mut m = super::DepthMeans::UNSCORED;
                for r in 0..10 {
                    m.score(r < 8);
                }
                m
            })
            .collect();
    };
    {
        let mut state = load.lock();
        let target = state
            .target_costs
            .entry((TargetRegimeId(None), ctx, 1))
            .or_default();
        target.outcomes.insert(
            super::TargetTimingKey::pure(1),
            super::Durations::settled(&[(1, 0.027), (2, 0.027), (3, 0.027)]),
        );
        target.outcomes.insert(
            super::TargetTimingKey::pure(8),
            super::Durations::settled(&[(1, 0.031), (2, 0.031), (3, 0.031)]),
        );
        let drafts = state
            .draft_costs
            .entry((DraftRegimeId(None), ctx, 1))
            .or_default();
        drafts.insert(7, super::Durations::settled(&[(1, 0.006), (2, 0.006), (3, 0.006)]));
        seed_equal_acceptance(&mut state);
        state.rounds = 4;
    }

    // Case A: 1-round PLD blip -> Neural(Entry=25ms). With identical neural &
    // PLD acceptance, decision flips purely from the observed 25ms catch-up cost
    // (31+25=56ms vs 31+6=37ms) once neural is active (`chosen == Some(true)`).
    {
        let mut ctrl = DraftController::new(7, Arc::clone(&load));
        // Before catch-up is measured, PLD wins (31ms < 37ms).
        let d1 = ctrl.generate_with_pld(7, ctx, true, 7);
        assert!(matches!(d1, super::DraftDecision::Pld { verified: 7, .. }));
        ctrl.drafted_pld(&(10..=16).map(TokenId).collect::<Vec<_>>());
        ctrl.timed(TimedLaunch::Target, settled_us(31_000), 1, 8);
        ctrl.committed(&(10..=17).map(TokenId).collect::<Vec<_>>());

        // Next round has no suffix match -> returns to Neural, paying 25ms Entry.
        let d2 = ctrl.generate_with_pld(7, ctx, true, 0);
        assert!(matches!(d2, super::DraftDecision::Neural(7)));
        ctrl.timed(TimedLaunch::Entry, settled_us(25_000), 1, 8);
        ctrl.timed(TimedLaunch::Draft, settled_us(6_000), 1, 7);
        ctrl.drafted(7, &(20..=26).map(TokenId).collect::<Vec<_>>(), None);
        let _ = ctrl.verify(7);
        ctrl.timed(TimedLaunch::Target, settled_us(31_000), 1, 8);
        ctrl.committed(&(20..=27).map(TokenId).collect::<Vec<_>>());

        // Re-equalize acceptance so ONLY the catch-up cost differs.
        seed_equal_acceptance(&mut load.lock());
        // Unanchored (`anchored == false`): neural cannot draft this round -> PLD still allowed!
        let mut ctrl_unanchored = DraftController::new(7, Arc::clone(&load));
        assert!(
            matches!(
                ctrl_unanchored.generate_with_pld(7, ctx, false, 7),
                super::DraftDecision::Pld { .. }
            ),
            "unanchored round must not be charged neural interruption cost"
        );
        // After Plain (`chosen == Some(false)`): returning to neural already pays Switch::Enter -> PLD allowed!
        let mut ctrl_after_plain = DraftController::new(7, Arc::clone(&load));
        ctrl_after_plain.chosen = Some(false);
        assert!(
            matches!(
                ctrl_after_plain.generate_with_pld(7, ctx, true, 7),
                super::DraftDecision::Pld { .. }
            ),
            "after-plain round (chosen == Some(false)) must not be charged neural interruption cost"
        );
        // Primed new request (`chosen == None`, `anchored == true`) and active
        // neural request (`chosen == Some(true)`, `anchored == true`): identical
        // acceptance, observed 25ms blip catch-up > 6ms draft -> flips to Neural!
        let mut ctrl_primed_new = DraftController::new(7, Arc::clone(&load));
        assert!(
            matches!(
                ctrl_primed_new.generate_with_pld(7, ctx, true, 7),
                super::DraftDecision::Neural(7)
            ),
            "anchored new request on warm load with 25ms PLD->Neural catch-up must pick Neural"
        );
        let mut ctrl_active = DraftController::new(7, Arc::clone(&load));
        let g = ctrl_active.generate(7, ctx, true);
        ctrl_active.timed(TimedLaunch::Draft, settled_us(6_000), 1, g);
        ctrl_active.drafted(7, &(30..=36).map(TokenId).collect::<Vec<_>>(), None);
        let _ = ctrl_active.verify(7);
        ctrl_active.timed(TimedLaunch::Target, settled_us(31_000), 1, 8);
        ctrl_active.committed(&(30..=37).map(TokenId).collect::<Vec<_>>());
        seed_equal_acceptance(&mut load.lock());
        let d_flip = ctrl_active.generate_with_pld(7, ctx, true, 7);
        assert!(
            matches!(d_flip, super::DraftDecision::Neural(7)),
            "at identical acceptance, 25ms observed PLD->Neural catch-up must flip active neural round to Neural, got {d_flip:?}"
        );
        // Steady draft_costs[7] remains uncontaminated (~6ms).
        let state = load.lock();
        let costs = RoundCosts::of(&state, ctx, 1, Some(true));
        assert!((costs.draft(7) - 0.006).abs() < 1e-6);
    }

    // Case B (SAME DraftLoad A -> B recovery!): keep `load` directly after Case A's
    // 25ms exit (`P(exit) = 1.0`, proven `C_entry = 25ms`), proven V1=27 V8=31 D7=6,
    // both sources perfect (100%), limit=match=7, anchored.
    // Round 1 declines PLD (8/56 < 8/37), and declined-match continuation evidence
    // across Rounds 1..4 drives `P(exit)` down `[1, 0, 0, 0, 0] = 0.20` (5.0ms < 6.0ms),
    // flipping Round 5 automatically back to PLD on the EXACT SAME DraftLoad!
    {
        {
            let mut state = load.lock();
            // Prove `C_entry = 25ms` (3 samples) so recovery on Rounds 1..5 is driven
            // purely by declined-match continuation evidence (no unproven-entry probe).
            state.record_pld_entry((DraftRegimeId(None), ctx, 1), 2, 0.025, false);
            state.record_pld_entry((DraftRegimeId(None), ctx, 1), 3, 0.025, false);
            state.depths = (0..7)
                .map(|_| {
                    let mut m = super::DepthMeans::UNSCORED;
                    for _ in 0..10 {
                        m.score(true);
                    }
                    (m, super::Calibration::EMPTY)
                })
                .collect();
            state.pld_depths = (0..7)
                .map(|_| {
                    let mut m = super::DepthMeans::UNSCORED;
                    for _ in 0..10 {
                        m.score(true);
                    }
                    m
                })
                .collect();
        }
        let mut ctrl = DraftController::new(7, Arc::clone(&load));
        // Rounds 1..4: PLD is initially priced at 25ms, 12.5ms, 8.33ms, 6.25ms (> 6ms),
        // so Neural wins, executes, and commits 8 tokens (>= 7) while matching continues.
        for step in 0..4u32 {
            let d = ctrl.generate_with_pld(7, ctx, true, 7);
            assert!(
                matches!(d, super::DraftDecision::Neural(7)),
                "round {} should still prefer Neural while P(exit)*25ms > 6ms, got {d:?}",
                step + 1
            );
            let base = 100 + step * 10;
            ctrl.timed(TimedLaunch::Draft, settled_us(6_000), 1, 7);
            ctrl.drafted(7, &(base..base + 7).map(TokenId).collect::<Vec<_>>(), None);
            let _ = ctrl.verify(7);
            ctrl.timed(TimedLaunch::Target, settled_us(31_000), 1, 8);
            ctrl.committed(&(base..base + 8).map(TokenId).collect::<Vec<_>>());
        }
        // Round 5: Round 4's continuation settles -> P(exit) = 1/5 = 0.20 -> 5.0ms < 6.0ms -> PLD wins!
        let d_recover = ctrl.generate_with_pld(7, ctx, true, 7);
        assert!(
            matches!(d_recover, super::DraftDecision::Pld { verified: 7, .. }),
            "same-load A->B shift must recover PLD once continuation evidence drops catch-up below 6ms, got {d_recover:?}"
        );
        let (mean_before_drop, _) = load.lock().pld_catchup_estimate(ctx, 1);
        assert!(
            (mean_before_drop - 0.005).abs() < 1e-6,
            "expected 5.0ms catch-up estimate on Round 5 recovery, got {:.4}ms",
            mean_before_drop * 1000.0
        );

        // Dropping an unexecuted controller (before `timed(Target)`) or an
        // intermediate clone must NOT record a terminal observation.
        let cloned = ctrl.clone();
        drop(cloned);
        let (mean_after_clone_drop, _) = load.lock().pld_catchup_estimate(ctx, 1);
        assert!(
            (mean_after_clone_drop - 0.005).abs() < 1e-6,
            "dropping intermediate clone must not alter catch-up estimate (5.0ms), got {:.4}ms",
            mean_after_clone_drop * 1000.0
        );
        // Execute Round 5's target, then drop `ctrl`: terminal executed PLD span records exit=0.0!
        ctrl.drafted_pld(&(200..207).map(TokenId).collect::<Vec<_>>());
        ctrl.timed(TimedLaunch::Target, settled_us(31_000), 1, 8);
        ctrl.committed(&(200..208).map(TokenId).collect::<Vec<_>>());
        drop(ctrl);
        let (mean_after_terminal, _) = load.lock().pld_catchup_estimate(ctx, 1);
        assert!(
            mean_after_terminal < 0.0045,
            "executed terminal PLD Drop must record exit=0.0 (25ms/6 = 4.17ms), got {:.4}ms",
            mean_after_terminal * 1000.0
        );

        // Verify never-executed PLD decision dropped before `timed(Target)` records NOTHING.
        let mut ctrl_aborted = DraftController::new(7, Arc::clone(&load));
        let d_abort = ctrl_aborted.generate_with_pld(7, ctx, true, 7);
        assert!(matches!(d_abort, super::DraftDecision::Pld { verified: 7, .. }));
        drop(ctrl_aborted);
        let (mean_after_aborted, _) = load.lock().pld_catchup_estimate(ctx, 1);
        assert!(
            (mean_after_aborted - mean_after_terminal).abs() < 1e-9,
            "unexecuted PLD Drop (no timed(Target)) must not record an observation: before={:.6}, after={:.6}",
            mean_after_terminal,
            mean_after_aborted
        );
    }

    // Case C: 1-token-per-round creep through a short 5-token blip must NOT
    // count intermediate sub-stride rounds as multi-round continuations.
    {
        let load_creep = Arc::new(DraftLoad::default());
        {
            let mut state = load_creep.lock();
            let target = state
                .target_costs
                .entry((TargetRegimeId(None), ctx, 1))
                .or_default();
            target.outcomes.insert(
                super::TargetTimingKey::pure(1),
                super::Durations::settled(&[(1, 0.027), (2, 0.027), (3, 0.027)]),
            );
            target.outcomes.insert(
                super::TargetTimingKey::pure(6),
                super::Durations::settled(&[(1, 0.031), (2, 0.031), (3, 0.031)]),
            );
            target.outcomes.insert(
                super::TargetTimingKey::pure(8),
                super::Durations::settled(&[(1, 0.031), (2, 0.031), (3, 0.031)]),
            );
            let drafts = state
                .draft_costs
                .entry((DraftRegimeId(None), ctx, 1))
                .or_default();
            drafts.insert(7, super::Durations::settled(&[(1, 0.006), (2, 0.006), (3, 0.006)]));
            seed_equal_acceptance(&mut state);
            state.record_pld_entry((DraftRegimeId(None), ctx, 1), 1, 0.025, false);
            state.pld_exit_rate.record(true, false);
            state.rounds = 4;
        }
        let mut ctrl = DraftController::new(7, Arc::clone(&load_creep));
        // 5-token blip declined by Neural committing only 1 token per round.
        for step in 0..5u32 {
            let rem = (5 - step) as usize;
            let d = ctrl.generate_with_pld(7, ctx, true, rem);
            assert!(matches!(d, super::DraftDecision::Neural(7)));
            ctrl.timed(TimedLaunch::Draft, settled_us(6_000), 1, 7);
            ctrl.drafted(7, &(300..307).map(TokenId).collect::<Vec<_>>(), None);
            let _ = ctrl.verify(7);
            ctrl.timed(TimedLaunch::Target, settled_us(31_000), 1, 8);
            ctrl.committed(&[TokenId(999)]);
        }
        // Round 6: match ended (0) after 5 tokens committed -> exit_rate stays 1.0!
        let _ = ctrl.generate_with_pld(7, ctx, true, 0);
        let (est, _) = load_creep.lock().pld_catchup_estimate(ctx, 1);
        assert!(
            (est - 0.025).abs() < 1e-6,
            "1-token creep across a 5-token blip must settle as exit=1.0 (25ms), got {:.4}ms",
            est * 1000.0
        );
    }

    // Case D: DraftRegimeId migration/invalidation applies one policy to both
    // `draft_costs` and `pld_entry_costs`, and pending outcomes across a regime
    // switch never land under the new regime.
    {
        let load_reg = Arc::new(DraftLoad::default());
        // Directly verify `transition_draft_regime` continuous carry-over and
        // discontinuous invalidation (`None -> Some(1) -> None` never resurrects).
        {
            let mut state = load_reg.lock();
            state
                .draft_costs
                .entry((DraftRegimeId(None), ctx, 1))
                .or_default()
                .insert(7, super::Durations::settled(&[(1, 0.006)]));
            state.record_pld_entry((DraftRegimeId(None), ctx, 1), 1, 0.025, false);
            // Continuous carry-over `None -> Some(1)` migrates both tables.
            state.transition_draft_regime(DraftRegimeId(None), DraftRegimeId(Some(1)), true);
            assert!(state.draft_costs.contains_key(&(DraftRegimeId(Some(1)), ctx, 1)));
            assert!(state.pld_entry_costs.contains_key(&(DraftRegimeId(Some(1)), ctx, 1)));
            assert!(!state.pld_entry_costs.contains_key(&(DraftRegimeId(None), ctx, 1)));
            // Discontinuous transition `Some(1) -> None` clears old samples;
            // returning to `None` never resurrects stale `pld_entry_costs`.
            state.transition_draft_regime(DraftRegimeId(Some(1)), DraftRegimeId(None), false);
            assert!(state.draft_costs.is_empty());
            assert!(state.pld_entry_costs.is_empty());
        }
        // Pending PLD outcome armed under `DraftRegimeId(Some(1))` dropped after
        // transitioning to `DraftRegimeId(None)` must NOT record into `pld_exit_rate`.
        let pending = super::PldPendingOutcome::new(
            &load_reg,
            (DraftRegimeId(Some(1)), ctx, 1),
            true,
            0,
        );
        pending.mark_executed();
        drop(pending);
        assert_eq!(
            load_reg.lock().pld_exit_rate.samples,
            0,
            "pending PLD outcome from superseded DraftRegimeId must not record under active regime"
        );
    }

    // Case E (m8ea8k P1): Wider neural look candidate (`limit=15`, `g=15` look
    // always Some with 2ms loss vs `g=7` incumbent) must NOT starve unproven
    // `C_entry=20ms` confirmation on alternating 7 / 0 blips. Exercise full
    // recovery through observed `Entry=3ms` until `C_entry` proves and PLD wins
    // normally (`look == false`, 8/34 > 8/37).
    {
        let load_cold = Arc::new(DraftLoad::default());
        {
            let mut state = load_cold.lock();
            let target = state
                .target_costs
                .entry((TargetRegimeId(None), ctx, 1))
                .or_default();
            target.outcomes.insert(
                super::TargetTimingKey::pure(1),
                super::Durations::settled(&[(1, 0.027), (2, 0.027), (3, 0.027)]),
            );
            target.outcomes.insert(
                super::TargetTimingKey::pure(8),
                super::Durations::settled(&[(1, 0.031), (2, 0.031), (3, 0.031)]),
            );
            target.outcomes.insert(
                super::TargetTimingKey::pure(16),
                super::Durations::settled(&[(1, 0.054), (2, 0.054), (3, 0.054)]),
            );
            let drafts = state
                .draft_costs
                .entry((DraftRegimeId(None), ctx, 1))
                .or_default();
            drafts.insert(7, super::Durations::settled(&[(1, 0.006), (2, 0.006), (3, 0.006)]));
            drafts.insert(15, super::Durations::settled(&[(1, 0.008), (2, 0.008), (3, 0.008)]));
            // Both sources perfect through depth 7; neural fails at depth 8..15.
            state.depths = (0..15)
                .map(|i| {
                    let mut m = super::DepthMeans::UNSCORED;
                    for _ in 0..10 {
                        m.score(i < 7);
                    }
                    (m, super::Calibration::EMPTY)
                })
                .collect();
            state.pld_depths = (0..15)
                .map(|i| {
                    let mut m = super::DepthMeans::UNSCORED;
                    for _ in 0..10 {
                        m.score(i < 7);
                    }
                    m
                })
                .collect();
            state.record_pld_entry((DraftRegimeId(None), ctx, 1), 1, 0.020, false);
            state.pld_exit_rate.record(true, false);
            state.rounds = 4;
        }
        let mut ctrl = DraftController::new(15, Arc::clone(&load_cold));
        let mut normal_pld_win = false;
        let mut prev_was_pld = false;
        for step in 0..1800u32 {
            let mlen = if step % 2 == 0 { 7 } else { 0 };
            let d = ctrl.generate_with_pld(15, ctx, true, mlen);
            match d {
                super::DraftDecision::Pld { verified, .. } => {
                    if !ctrl.choice.look {
                        normal_pld_win = true;
                        break;
                    }
                    let base = 400 + step * 20;
                    ctrl.drafted_pld(&(base..base + verified as u32).map(TokenId).collect::<Vec<_>>());
                    ctrl.timed(TimedLaunch::Target, settled_us(31_000), 1, 1 + verified);
                    ctrl.committed(&(base..base + verified as u32 + 1).map(TokenId).collect::<Vec<_>>());
                    prev_was_pld = true;
                }
                super::DraftDecision::Neural(g) => {
                    let base = 400 + step * 20;
                    if prev_was_pld {
                        // Real Entry catch-up is 3ms (not the 20ms cold spike!).
                        ctrl.timed(TimedLaunch::Entry, settled_us(3_000), 1, 8);
                        prev_was_pld = false;
                    }
                    let d_us = if g == 15 { 8_000 } else { 6_000 };
                    ctrl.timed(TimedLaunch::Draft, settled_us(d_us), 1, g);
                    ctrl.drafted(g, &(base..base + g as u32).map(TokenId).collect::<Vec<_>>(), None);
                    let v = ctrl.verify(15);
                    let t_us = if v <= 7 { 31_000 } else { 54_000 };
                    ctrl.timed(TimedLaunch::Target, settled_us(t_us), 1, 1 + v);
                    // Accept 7 tokens (fail at depth 8 so g=15 stays a look candidate, not winner).
                    let mut comm: Vec<TokenId> = (base..base + 7).map(TokenId).collect();
                    comm.push(TokenId(999_999));
                    ctrl.committed(&comm);
                }
                super::DraftDecision::Plain => {
                    prev_was_pld = false;
                    ctrl.timed(TimedLaunch::Target, settled_us(27_000), 1, 1);
                    ctrl.committed(&[TokenId(1)]);
                }
            }
        }
        assert!(
            normal_pld_win,
            "unproven cold 20ms C_entry must confirm real 3ms Entry despite wider g=15 look candidate and then win normally"
        );
        let (final_est, _) = load_cold.lock().pld_catchup_estimate(ctx, 1);
        assert!(
            (final_est - 0.003).abs() < 1e-6,
            "expected 3ms catch-up estimate after recovery, got est={:.4}ms",
            final_est * 1000.0
        );
    }

    // Case F (m8ea8k P2 + successor viability):
    // 1. Same-width probe budgeting: with V4=15, V8=31, Entry=20, incumbent=8/37,
    //    opt width V4 (4/15 > 8/31) has priced loss 35 - 18.5 = 16.5ms (NOT V8's
    //    14ms), so 15ms prepaid must NOT issue V4 prematurely.
    // 2. Non-viable 1-token successor (V2=15ms, 2/15 << 8/37) after a declined
    //    7-token match must settle as `exited = true` (1.0), NOT a continuation.
    {
        let load_f = Arc::new(DraftLoad::default());
        {
            let mut state = load_f.lock();
            let target = state
                .target_costs
                .entry((TargetRegimeId(None), ctx, 1))
                .or_default();
            target.outcomes.insert(
                super::TargetTimingKey::pure(1),
                super::Durations::settled(&[(1, 0.015), (2, 0.015), (3, 0.015)]),
            );
            target.outcomes.insert(
                super::TargetTimingKey::pure(2),
                super::Durations::settled(&[(1, 0.015), (2, 0.015), (3, 0.015)]),
            );
            target.outcomes.insert(
                super::TargetTimingKey::pure(4),
                super::Durations::settled(&[(1, 0.015), (2, 0.015), (3, 0.015)]),
            );
            target.outcomes.insert(
                super::TargetTimingKey::pure(8),
                super::Durations::settled(&[(1, 0.031), (2, 0.031), (3, 0.031)]),
            );
            let drafts = state
                .draft_costs
                .entry((DraftRegimeId(None), ctx, 1))
                .or_default();
            drafts.insert(1, super::Durations::settled(&[(1, 0.006), (2, 0.006), (3, 0.006)]));
            drafts.insert(3, super::Durations::settled(&[(1, 0.006), (2, 0.006), (3, 0.006)]));
            drafts.insert(7, super::Durations::settled(&[(1, 0.006), (2, 0.006), (3, 0.006)]));
            state.depths = (0..7)
                .map(|_| {
                    let mut m = super::DepthMeans::UNSCORED;
                    for _ in 0..10 {
                        m.score(true);
                    }
                    (m, super::Calibration::EMPTY)
                })
                .collect();
            state.pld_depths = (0..7)
                .map(|_| {
                    let mut m = super::DepthMeans::UNSCORED;
                    for _ in 0..10 {
                        m.score(true);
                    }
                    m
                })
                .collect();
            state.record_pld_entry((DraftRegimeId(None), ctx, 1), 1, 0.020, false);
            state.pld_exit_rate.record(true, false);
            // Prepay 15ms: enough for V8's 14ms loss (if V8 were chosen), NOT enough
            // for V4's 16.5ms loss (`35 - 4 / (8/37) = 16.5ms`), where V4 has higher
            // worth than V8 (`0.233 / 0.0165 = 14.14 > 0.1935 / 0.014 = 13.82`).
            state.pld_entry_look_seconds = 0.015;
            state.rounds = 4;
        }
        let mut ctrl = DraftController::new(7, Arc::clone(&load_f));
        let d_check = ctrl.generate_with_pld(7, ctx, true, 7);
        assert!(
            matches!(d_check, super::DraftDecision::Neural(7)),
            "15ms prepaid must not under-charge and prematurely issue V4 (16.5ms true priced loss), got {d_check:?}"
        );
        // Execute Round 1 (declined 7-token match, commits 8 tokens).
        ctrl.timed(TimedLaunch::Draft, settled_us(6_000), 1, 7);
        ctrl.drafted(7, &(500..507).map(TokenId).collect::<Vec<_>>(), None);
        let _ = ctrl.verify(7);
        ctrl.timed(TimedLaunch::Target, settled_us(31_000), 1, 8);
        ctrl.committed(&(500..508).map(TokenId).collect::<Vec<_>>());
        // Round 2 has only a non-viable 1-token suffix (`2/15 << 8/37`):
        // must settle Round 1 as `exited = true` so `pld_exit_rate` remains 1.0!
        let _ = ctrl.generate_with_pld(7, ctx, true, 1);
        let exit_rate = load_f.lock().pld_exit_rate.rate();
        assert!(
            (exit_rate - 1.0).abs() < 1e-6,
            "non-viable 1-token suffix must not count as continuation; expected exit_rate=1.0, got {exit_rate:.4}"
        );
    }

    // Case G (mrwu6w P2 streamed `(K, F)` split): with positive front credit,
    // free PLD optimum chooses `(K=6, F=1)` (`7/27 > 8/31`) while priced PLD
    // chooses `(K=7, F=0)` (`8/51 > 7/47`). Direct repricing of `(6, 1)` via
    // `DecodePassScorer::score_candidate` budgets its exact `14.625ms` loss
    // (`47 - 7/(8/37)`) rather than `(7, 0)`'s `14.0ms`, so `14.2ms` prepaid
    // does not fire prematurely while `14.7ms` issues `(verified=6, front=1)`.
    {
        let load_g = Arc::new(DraftLoad::default());
        load_g.observe_streamed(Some(StreamedVerifyPrior {
            regime_epoch: 1,
            structural_epoch: 1,
            verify_seconds: vec![0.027, 0.027, 0.027, 0.027, 0.027, 0.027, 0.027, 0.031],
            compute_seconds: vec![0.027; 8],
            io_seconds: vec![0.015, 0.015, 0.015, 0.015, 0.015, 0.015, 0.015, 0.031],
            front_stall_saved_per_row: 0.004,
            front_stall_saved_by_row: vec![0.004, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ..Default::default()
        }));
        {
            let mut state = load_g.lock();
            let drafts = state
                .draft_costs
                .entry((DraftRegimeId(None), ctx, 1))
                .or_default();
            drafts.insert(1, super::Durations::settled(&[(1, 0.006), (2, 0.006), (3, 0.006)]));
            drafts.insert(3, super::Durations::settled(&[(1, 0.006), (2, 0.006), (3, 0.006)]));
            drafts.insert(7, super::Durations::settled(&[(1, 0.006), (2, 0.006), (3, 0.006)]));
            state.depths = (0..7)
                .map(|_| {
                    let mut m = super::DepthMeans::UNSCORED;
                    for _ in 0..10 {
                        m.score(true);
                    }
                    (m, super::Calibration::EMPTY)
                })
                .collect();
            state.pld_depths = (0..7)
                .map(|_| {
                    let mut m = super::DepthMeans::UNSCORED;
                    for _ in 0..10 {
                        m.score(true);
                    }
                    m
                })
                .collect();
            state.record_pld_entry((DraftRegimeId(None), ctx, 1), 1, 0.020, false);
            state.pld_exit_rate.record(true, false);
            state.pld_entry_look_seconds = 0.0142;
            state.rounds = 4;
        }
        let mut ctrl = DraftController::new(7, Arc::clone(&load_g));
        let d_wait = ctrl.generate_with_pld(7, ctx, true, 7);
        assert!(
            matches!(d_wait, super::DraftDecision::Neural(7)),
            "14.2ms prepaid must not prematurely issue streamed (K=6, F=1) whose true priced loss is 14.625ms, got {d_wait:?}"
        );
        load_g.lock().pld_entry_look_seconds = 0.0147;
        let d_fire = ctrl.generate_with_pld(7, ctx, true, 7);
        assert!(
            matches!(d_fire, super::DraftDecision::Pld { verified: 6, front: 1 }),
            "14.7ms prepaid must issue exact streamed opt_plan (K=6, F=1), got {d_fire:?}"
        );
    }
}

#[test]
fn open_run_look_block_suppresses_back_to_back_overlapping_run_looks() {
    let load = Arc::new(DraftLoad::default());
    let ctx = 4096usize;
    let settled_us = |us: u64| Some(LaunchDuration::settled(Duration::from_micros(us)));
    {
        let mut state = load.lock();
        let target = state
            .target_costs
            .entry((TargetRegimeId(None), ctx, 1))
            .or_default();
        target.outcomes.insert(
            super::TargetTimingKey::pure(1),
            super::Durations::settled(&[(1, 0.012), (2, 0.012), (3, 0.012)]),
        );
        target.outcomes.insert(
            super::TargetTimingKey::pure(8),
            super::Durations::settled(&[(1, 0.014), (2, 0.014), (3, 0.014)]),
        );
        target.outcomes.insert(
            super::TargetTimingKey::pure(16),
            super::Durations::settled(&[(1, 0.022), (2, 0.022), (3, 0.022)]),
        );
        let drafts = state
            .draft_costs
            .entry((DraftRegimeId(None), ctx, 1))
            .or_default();
        drafts.insert(7, super::Durations::settled(&[(1, 0.0028), (2, 0.0028), (3, 0.0028)]));
        drafts.insert(15, super::Durations::settled(&[(1, 0.0038), (2, 0.0038), (3, 0.0038)]));
        state.rounds = 10;
        // Seed depths so v=7 wins over v=15 (low tail 0.15, strong prefix 0.85).
        state.depths = (0..15)
            .map(|i| {
                let mut m = super::DepthMeans::UNSCORED;
                for r in 0..12 {
                    m.score(if i < 7 { r < 10 } else { r < 2 });
                }
                (m, super::Calibration::EMPTY)
            })
            .collect();
        state.look_run = 1;
    }
    let mut ctrl = DraftController::new(15, Arc::clone(&load));
    // Round 1: v=7 commits all 8 tokens -> accepted_run = 1 >= look_run(1).
    let g1 = ctrl.generate(15, ctx, true);
    assert_eq!(g1, 7);
    ctrl.timed(TimedLaunch::Draft, settled_us(2_800), 1, 7);
    let b1: Vec<TokenId> = (1..=7).map(TokenId).collect();
    ctrl.drafted(7, &b1, None);
    assert_eq!(ctrl.verify(15), 7);
    ctrl.timed(TimedLaunch::Target, settled_us(14_000), 1, 8);
    ctrl.committed(&(1..=8).map(TokenId).collect::<Vec<_>>());

    // Round 2: run_look fires (g=15) with a 2-token PLD graft tail; verify
    // clamps to v=7 and commits 8 matching tokens so b2 stays open at matched=8<15.
    let g2 = ctrl.generate(15, ctx, true);
    assert_eq!(g2, 15, "first run_look should fire after accepted_run >= look_run");
    ctrl.timed(TimedLaunch::Draft, settled_us(3_800), 1, 15);
    let b2: Vec<TokenId> = (100..115).map(TokenId).collect();
    let graft2 = [TokenId(115), TokenId(116)];
    ctrl.drafted_with_graft(15, &b2, None, &graft2);
    assert_eq!(ctrl.verify(15), 7);
    ctrl.timed(TimedLaunch::Target, settled_us(14_000), 1, 8);
    ctrl.committed(&(100..108).map(TokenId).collect::<Vec<_>>());

    // Round 3: while b2's primary 15 tokens are still unscored (matched=8<15),
    // must NOT stack another g=15 run_look.
    let g3 = ctrl.generate(15, ctx, true);
    assert_eq!(
        g3, 7,
        "must not stack overlapping g=15 run_look while previous run_look primary block is still open"
    );
    ctrl.timed(TimedLaunch::Draft, settled_us(2_800), 1, 7);
    let b3: Vec<TokenId> = (108..115).map(TokenId).collect();
    ctrl.drafted(7, &b3, None);
    assert_eq!(ctrl.verify(15), 7);
    ctrl.timed(TimedLaunch::Target, settled_us(14_000), 1, 8);
    // Commit 8 tokens matching b2[8..15] + graft2[0]: b2's primary 15 tokens
    // are now settled (matched=16 of 15+2), even though b2 stays retained for
    // graft2[1]. It must NOT block the next run_look!
    ctrl.committed(&(108..116).map(TokenId).collect::<Vec<_>>());
    let g4 = ctrl.generate(15, ctx, true);
    assert_eq!(
        g4, 15,
        "settled primary run_look block retained only for PLD graft must not block next run_look"
    );
}

#[test]
fn transient_upward_outlier_preserves_median_and_sustained_contention_clears_drifted_down() {
    let mut d = super::Durations::default();
    // 1. Transient single upward OS stall after mild jitter must NOT wipe a
    // proven 6.2ms 3-sample median.
    d.record(1, 0.0061, false);
    d.record(2, 0.0062, false);
    d.record(3, 0.0062, false);
    d.record(4, 0.0072, false);
    d.record(5, 0.0062, false);
    d.record(6, 0.01625, false);
    assert!(d.proven(), "transient upward stall must not wipe proven 3-sample window");
    assert!(
        d.cost() < 0.008,
        "single 16.25ms upward stall must not replace 6.2ms median, got {:.4}ms",
        d.cost() * 1000.0
    );
    // 1a. Transient single upward OS stall followed by a NORMAL 6.2ms sample
    // must NOT wipe the proven window or trigger a false downward cliff reset!
    {
        let mut d_normal = d;
        d_normal.record(7, 0.0062, false);
        assert!(
            d_normal.proven(),
            "normal 6.2ms after transient 16.25ms stall must keep proven 3-sample window"
        );
        assert!(
            (d_normal.cost() - 0.0062).abs() < 1e-6,
            "median must remain 6.2ms after normal recovery, got {:.4}ms",
            d_normal.cost() * 1000.0
        );
        assert!(
            !d_normal.drift.drifted_down(),
            "normal 6.2ms after transient 16.25ms stall must NOT trigger false drifted_down"
        );
    }
    // 1b. A 2nd consecutive 16.25ms sample (sustained slowdown) moves the median.
    d.record(7, 0.01625, false);
    assert!(
        (d.cost() - 0.01625).abs() < 1e-6,
        "2 consecutive 16.25ms samples must update 3-sample median immediately, got {:.4}ms",
        d.cost() * 1000.0
    );

    // 2. Warm -> contended -> partial recovery: sustained upward contention
    // (100 -> 10 -> 10 -> 10 -> 30 -> 30 -> 30 ms) MUST clear stale
    // `drifted_down()` and rebaseline Welford so a later tiny dip (30 -> 28ms)
    // does not falsely authorize invalidating a newer proven above-knee width.
    let mut d2 = super::Durations::default();
    d2.record(1, 0.100, false);
    d2.record(2, 0.010, false);
    assert!(d2.drift.drifted_down(), "cold 100ms -> warm 10ms must set drifted_down");
    d2.record(3, 0.010, false);
    d2.record(4, 0.010, false);
    assert!(d2.proven());
    assert!(d2.drift.drifted_down());
    d2.record(5, 0.030, false);
    d2.record(6, 0.030, false);
    d2.record(7, 0.030, false);
    assert!(d2.proven(), "contended 30ms window stays proven");
    assert!((d2.cost() - 0.030).abs() < 1e-6);
    assert!(
        !d2.drift.drifted_down(),
        "confirmed upward contention (10ms -> 30ms) must clear stale drifted_down flag"
    );
    // Partial recovery (28ms) advances settled_round on small median dip,
    // still with drifted_down == false.
    d2.record(8, 0.028, false);
    d2.record(9, 0.028, false);
    assert!(
        !d2.drift.drifted_down(),
        "partial recovery 30ms -> 28ms must not resurrect stale cold->warm drifted_down flag"
    );
}

#[test]
fn pld_from_plain_never_poisons_switch_enter_or_after_drafting() {
    let load = Arc::new(DraftLoad::default());
    let ctx = 1024usize;
    let settled_us = |us: u64| Some(LaunchDuration::settled(Duration::from_micros(us)));
    let mut ctrl = DraftController::new(15, Arc::clone(&load));

    // Seed steady-state plain (3.0 ms), draft(7) (1.3 ms), and verify(16) (6.0 ms).
    {
        let mut state = load.lock();
        let target = state
            .target_costs
            .entry((TargetRegimeId(None), ctx, 1))
            .or_default();
        target.insert_pure(1, super::Durations::settled(&[(1, 0.003), (2, 0.003), (3, 0.003)]));
        target.insert_pure(16, super::Durations::settled(&[(1, 0.006), (2, 0.006), (3, 0.006)]));
        let drafts = state
            .draft_costs
            .entry((DraftRegimeId(None), ctx, 1))
            .or_default();
        drafts.insert(7, super::Durations::settled(&[(1, 0.0013), (2, 0.0013), (3, 0.0013)]));
    }

    // Put controller into plain decode (`after_drafting == Some(false)`).
    ctrl.after_drafting = Some(false);
    ctrl.chosen = Some(false);

    // Run a zero-cost PLD round from plain decode whose 16-row verify takes 9.5 ms
    // (+3.5 ms over steady verify(16)). It must NOT record Switch::Enter or flip
    // `after_drafting` to `Some(true)`.
    let dec = ctrl.generate_with_pld(15, ctx, true, 15);
    assert!(matches!(dec, super::DraftDecision::Pld { .. }), "got {dec:?}");
    let block: Vec<TokenId> = (10..25).map(TokenId).collect();
    ctrl.drafted_pld(&block);
    ctrl.timed(TimedLaunch::Target, settled_us(9_500), 1, 16);
    ctrl.committed(&[TokenId(10), TokenId(99)]);

    let state = load.lock();
    let measured_target = &state.target_costs[&(TargetRegimeId(None), ctx, 1)];
    assert!(
        !measured_target.enter.measured(),
        "plain -> PLD must never record Switch::Enter: {:?}",
        measured_target.enter
    );
    assert_eq!(
        ctrl.after_drafting,
        Some(false),
        "plain -> PLD must keep after_drafting == Some(false)"
    );
}

#[test]
fn switch_enter_catchup_never_inflates_steady_draft_costs() {
    let load = Arc::new(DraftLoad::default());
    let ctx = 2048usize;
    let settled_us = |us: u64| Some(LaunchDuration::settled(Duration::from_micros(us)));
    let mut ctrl = DraftController::new(7, Arc::clone(&load));

    // Seed a small prior Switch::Enter (0.3 ms) at a smaller context class.
    {
        let mut state = load.lock();
        let target = state
            .target_costs
            .entry((TargetRegimeId(None), 1024, 1))
            .or_default();
        target.enter = super::Durations::settled(&[(1, 0.0003), (2, 0.0003), (3, 0.0003)]);
    }

    // Enter neural drafting from plain after a long plain streak: Entry catch-up
    // takes 5.0 ms while the actual Draft launch takes 1.15 ms. Steady-state
    // draft_costs must remain bounded by the raw Draft duration (1.15 ms).
    ctrl.after_drafting = Some(false);
    let g = ctrl.generate(7, ctx, true);
    assert!(g > 0);
    ctrl.timed(TimedLaunch::Entry, settled_us(5_000), 1, 60);
    ctrl.timed(TimedLaunch::Draft, settled_us(1_150), 1, g + 1);

    let state = load.lock();
    let dg = state.draft_costs[&(DraftRegimeId(None), ctx, 1)][&g].cost();
    assert!(
        dg <= 0.00115 + 1e-6,
        "Entry catch-up residual must never inflate draft_costs[{g}] above raw Draft launch: got {:.4} ms",
        dg * 1000.0
    );
}

/// Issue #793 (0.3.60 regression on unbanked / fully-resident Mistral 5 Nano
/// 95B IQ3_XXS, M4 Pro 64 GB):
/// - Plain decode (`V(1)`) = 26.66 ms (`37.51 tok/s`).
/// - Steady-state `D(1) = 1.5 ms`, `V(2) = 38.2 ms` at ~68% acceptance
///   (`1.68 / 39.7 ms = 42.3 tok/s`, +12.8% over plain), while wider MoE
///   verify widths (`V(4) = 70 ms`, `V(8) = 110 ms`) are genuinely slower.
/// - If warm-up proves `V(2)` slow (both severe cold `55 ms` where `gain == 0`
///   AND modest warm-up `44.5 ms` below a `-3σ` cliff), stock adaptive on an
///   unbanked model (`verify_prior == None`, `!is_streamed()`) previously
///   NEVER re-probed `V(2)` across 4 × 3,072 tokens.
/// - With bounded periodic re-probing enabled on resident targets, the
///   controller recovers `V(2)` and stays in active `g = 1` neural drafting.
#[test]
fn issue_793_unbanked_resident_mtp_recovers_from_warmup_verify_poisoning() {
    let settled_us = |us: u64| Some(LaunchDuration::settled(Duration::from_micros(us)));
    let tokens: Vec<TokenId> = (1..=15).map(TokenId).collect();

    // Test both severe cold warm-up (55 ms: even 100% acceptance loses, gain == 0)
    // and modest warm-up (44.5 ms: only 14% slower than 38.2 ms, below `-3σ` cliff).
    for warmup_v2_ms in [55.0_f64, 44.5_f64] {
        let load = Arc::new(DraftLoad::default());
        {
            let mut state = load.lock();
            let ctx = 2048usize;
            let drafts = state
                .draft_costs
                .entry((DraftRegimeId(None), ctx, 1))
                .or_default();
            for (g, ms) in [(1usize, 1.5), (3, 4.5), (7, 10.5), (15, 22.5)] {
                let s = ms / 1000.0;
                drafts.insert(g, super::Durations::settled(&[(1, s), (2, s), (3, s)]));
            }
            let target = state
                .target_costs
                .entry((TargetRegimeId(None), ctx, 1))
                .or_default();
            target.insert_pure(
                1,
                super::Durations::settled(&[(4, 0.02666), (5, 0.02666), (6, 0.02666)]),
            );
            let v2_s = warmup_v2_ms / 1000.0;
            target.insert_pure(
                2,
                super::Durations::settled(&[(1, v2_s), (2, v2_s), (3, v2_s)]),
            );
            // Wider MoE widths genuinely slow due to unique-expert DRAM traffic.
            target.insert_pure(
                4,
                super::Durations::settled(&[(1, 0.070), (2, 0.070), (3, 0.070)]),
            );
            target.insert_pure(
                8,
                super::Durations::settled(&[(1, 0.110), (2, 0.110), (3, 0.110)]),
            );
            target.insert_pure(
                16,
                super::Durations::settled(&[(1, 0.180), (2, 0.180), (3, 0.180)]),
            );
            state.rounds = 6;
        }

        let mut ctrl = DraftController::new(15, Arc::clone(&load));
        // Seed ~68% depth-1 acceptance (7/10 right) and realistic decay at deeper depths.
        for i in 0..10 {
            ctrl.drafted(15, &tokens[..15], None);
            if i % 3 != 0 {
                ctrl.committed(&[TokenId(1), TokenId(99)]);
            } else {
                ctrl.committed(&[TokenId(99)]);
            }
        }

        let mut first_v2_reprobe_step = None;
        let mut neural_rounds_after_recovery = 0usize;
        let mut max_plain_streak = 0u64;
        for step in 0..120usize {
            let g = ctrl.generate(15, 1500 + step, true);
            max_plain_streak = max_plain_streak.max(ctrl.runtime_stats().plain_streak);
            if g == 0 {
                ctrl.timed(TimedLaunch::Target, settled_us(26_660), 1, 1);
                ctrl.committed(&[TokenId(99)]);
            } else {
                let draft_us = (g as u64) * 1_500;
                ctrl.timed(TimedLaunch::Draft, settled_us(draft_us), 1, g);
                ctrl.drafted(g, &tokens[..g], None);
                let v = ctrl.verify(15);
                if g == 1 && v == 1 && first_v2_reprobe_step.is_none() {
                    assert!(
                        ctrl.choice().look,
                        "warmup_v2={warmup_v2_ms}ms: initial V(2) recovery re-probe at step {step} must set look=true"
                    );
                    first_v2_reprobe_step = Some(step);
                }
                if step >= 75 {
                    neural_rounds_after_recovery += 1;
                }
                let verify_us = match v + 1 {
                    1 => 26_660,
                    2 => 38_200,
                    4 => 70_000,
                    8 => 110_000,
                    _ => 180_000,
                };
                ctrl.timed(TimedLaunch::Target, settled_us(verify_us), 1, v + 1);
                // ~67% acceptance at depth 1 (matches Craig's 68.1% Fixed(1) measurement).
                if v >= 1 && step % 3 != 0 {
                    ctrl.committed(&[TokenId(1), TokenId(99)]);
                } else {
                    ctrl.committed(&[TokenId(99)]);
                }
            }
        }
        assert!(
            max_plain_streak >= 32,
            "warmup_v2={warmup_v2_ms}ms: must preserve uninterrupted plain_streak >= 32 before re-probe (got {max_plain_streak})"
        );
        assert!(
            first_v2_reprobe_step.is_some_and(|s| (58..=68).contains(&s)),
            "warmup_v2={warmup_v2_ms}ms: resident V(2) verify re-probe must fire around round 64 (got {first_v2_reprobe_step:?})"
        );
        assert!(
            neural_rounds_after_recovery >= 40,
            "warmup_v2={warmup_v2_ms}ms: once steady-state 38.2ms V(2) is observed, resident MTP must stay in neural drafting (got {neural_rounds_after_recovery}/45)"
        );
    }
}

/// Issue #793: on an unbanked MoE model where wider widths (`V(4)`, `V(8)`)
/// prove slow during warm-up while `V(2)` is still unproven (e.g. 2 slow
/// warm-up samples), proven wider widths must NOT suppress settling narrower
/// `g = 1` (`V(2)`).
#[test]
fn issue_793_proven_slow_wider_moe_widths_do_not_suppress_unproven_v2() {
    let settled_us = |us: u64| Some(LaunchDuration::settled(Duration::from_micros(us)));
    let tokens: Vec<TokenId> = (1..=15).map(TokenId).collect();
    let load = Arc::new(DraftLoad::default());
    {
        let mut state = load.lock();
        let ctx = 2048usize;
        let drafts = state
            .draft_costs
            .entry((DraftRegimeId(None), ctx, 1))
            .or_default();
        for (g, ms) in [(1usize, 1.5), (3, 4.5), (7, 10.5)] {
            let s = ms / 1000.0;
            drafts.insert(g, super::Durations::settled(&[(1, s), (2, s), (3, s)]));
        }
        let target = state
            .target_costs
            .entry((TargetRegimeId(None), ctx, 1))
            .or_default();
        target.insert_pure(
            1,
            super::Durations::settled(&[(4, 0.02666), (5, 0.02666), (6, 0.02666)]),
        );
        // `V(2)` only has 2 slow warm-up samples (unproven, `len == 2`, invisible to singleton probe).
        target.insert_pure(2, super::Durations::settled(&[(1, 0.052), (2, 0.052)]));
        // `V(4)` and `V(8)` are already proven slow at 70 ms / 110 ms.
        target.insert_pure(
            4,
            super::Durations::settled(&[(4, 0.070), (5, 0.070), (6, 0.070)]),
        );
        target.insert_pure(
            8,
            super::Durations::settled(&[(4, 0.110), (5, 0.110), (6, 0.110)]),
        );
        state.rounds = 6;
    }

    let mut ctrl = DraftController::new(15, Arc::clone(&load));
    for i in 0..10 {
        ctrl.drafted(15, &tokens[..15], None);
        if i % 3 != 0 {
            ctrl.committed(&[TokenId(1), TokenId(99)]);
        } else {
            ctrl.committed(&[TokenId(99)]);
        }
    }

    // Once plain decode persists past a brief transient dip (`plain_streak >= 8`,
    // well below Trigger A's 32-round yield threshold), must settle unproven
    // narrower `g = 1` (`V(2)`) rather than being suppressed by proven-slow `V(4)` / `V(8)`.
    let mut settled_v2 = false;
    for step in 0..16usize {
        let g = ctrl.generate(15, 1600 + step, true);
        if g == 0 {
            ctrl.timed(TimedLaunch::Target, settled_us(26_660), 1, 1);
            ctrl.committed(&[TokenId(99)]);
        } else {
            assert_eq!(g, 1, "unproven V(2) must be settled despite proven-slow V(4)/V(8)");
            assert!(ctrl.choice().look);
            ctrl.timed(TimedLaunch::Draft, settled_us(1_500), 1, 1);
            ctrl.drafted(1, &tokens[..1], None);
            assert_eq!(ctrl.verify(15), 1);
            // Warm steady-state 38.2 ms sample arrives on sample #3; even though
            // `[52, 52, 38.2]` initially leaves median at 52 ms (proven), bounded
            // re-probing at round +64 then clears it to 38.2 ms and locks into g=1.
            ctrl.timed(TimedLaunch::Target, settled_us(38_200), 1, 2);
            ctrl.committed(&[TokenId(1), TokenId(99)]);
            settled_v2 = true;
            break;
        }
    }
    assert!(settled_v2, "unproven V(2) must be settled promptly once plain decode persists");

    let mut neural_late = 0usize;
    for step in 0..90usize {
        let g = ctrl.generate(15, 1602 + step, true);
        if g == 0 {
            ctrl.timed(TimedLaunch::Target, settled_us(26_660), 1, 1);
            ctrl.committed(&[TokenId(99)]);
        } else {
            if step >= 70 {
                neural_late += 1;
            }
            ctrl.timed(TimedLaunch::Draft, settled_us((g as u64) * 1_500), 1, g);
            ctrl.drafted(g, &tokens[..g], None);
            let v = ctrl.verify(15);
            let verify_us = if v == 1 { 38_200 } else { 70_000 };
            ctrl.timed(TimedLaunch::Target, settled_us(verify_us), 1, v + 1);
            if v >= 1 && step % 3 != 0 {
                ctrl.committed(&[TokenId(1), TokenId(99)]);
            } else {
                ctrl.committed(&[TokenId(99)]);
            }
        }
    }
    assert!(
        neural_late >= 16,
        "after settling warm V(2), controller must stay in neural drafting (got {neural_late}/20)"
    );
}

/// Issue #793: on an unbanked / resident model:
/// 1. Cold-poisoned `D(1)` (`20 ms -> 1.5 ms`) recovers via bounded re-probe
///    instead of locking out `wider_unsettled` permanently;
/// 2. Trigger A yield + restore (`set_drafter_yielded(true)` -> `false`)
///    immediately re-probes on the restored request even when `state.rounds`
///    did not advance during the yield (as happens for `Mtp` with
///    `fuses_taps() == false`);
/// 3. A genuinely slow resident drafter stays >= 97% plain with exponential
///    backoff (`64 -> 128 -> 256 -> 512`, `<= 3` probes in 300 rounds).
#[test]
fn issue_793_resident_draft_cost_reprobe_yield_restore_and_slow_drafter_backoff() {
    let settled_us = |us: u64| Some(LaunchDuration::settled(Duration::from_micros(us)));
    let tokens: Vec<TokenId> = (1..=7).map(TokenId).collect();

    // Part 1: Cold-poisoned D(1) = 20 ms (breaks `expected / (D(1) + V(1)) > rate`)
    // recovers via bounded re-probe when steady-state D(1) = 1.5 ms.
    {
        let load = Arc::new(DraftLoad::default());
        {
            let mut state = load.lock();
            let ctx = 2048usize;
            state
                .draft_costs
                .entry((DraftRegimeId(None), ctx, 1))
                .or_default()
                .insert(1, super::Durations::settled(&[(1, 0.020), (2, 0.020), (3, 0.020)]));
            let target = state
                .target_costs
                .entry((TargetRegimeId(None), ctx, 1))
                .or_default();
            target.insert_pure(
                1,
                super::Durations::settled(&[(4, 0.02666), (5, 0.02666), (6, 0.02666)]),
            );
            target.insert_pure(
                2,
                super::Durations::settled(&[(1, 0.0382), (2, 0.0382), (3, 0.0382)]),
            );
            state.rounds = 6;
        }
        let mut ctrl = DraftController::new(1, Arc::clone(&load));
        for i in 0..10 {
            ctrl.drafted(1, &tokens[..1], None);
            if i % 3 != 0 {
                ctrl.committed(&[TokenId(1), TokenId(99)]);
            } else {
                ctrl.committed(&[TokenId(99)]);
            }
        }
        let mut neural_late = 0usize;
        for step in 0..90usize {
            let g = ctrl.generate(1, 1500 + step, true);
            if g == 0 {
                ctrl.timed(TimedLaunch::Target, settled_us(26_660), 1, 1);
                ctrl.committed(&[TokenId(99)]);
            } else {
                if step >= 70 {
                    neural_late += 1;
                }
                ctrl.timed(TimedLaunch::Draft, settled_us(1_500), 1, 1);
                ctrl.drafted(1, &tokens[..1], None);
                let v = ctrl.verify(1);
                ctrl.timed(TimedLaunch::Target, settled_us(38_200), 1, v + 1);
                if v >= 1 && step % 3 != 0 {
                    ctrl.committed(&[TokenId(1), TokenId(99)]);
                } else {
                    ctrl.committed(&[TokenId(99)]);
                }
            }
        }
        assert!(
            neural_late >= 16,
            "warm D(1)=1.5ms must clear poisoned 20ms D(1) via bounded re-probe (got {neural_late}/20)"
        );
    }

    // Part 2: Trigger A yield -> restore without advancing `state.rounds`
    // (non-fusing MTP) immediately re-probes on the restored request.
    {
        let load = Arc::new(DraftLoad::default());
        {
            let mut state = load.lock();
            let ctx = 2048usize;
            state
                .draft_costs
                .entry((DraftRegimeId(None), ctx, 1))
                .or_default()
                .insert(1, super::Durations::settled(&[(1, 0.0015), (2, 0.0015), (3, 0.0015)]));
            let target = state
                .target_costs
                .entry((TargetRegimeId(None), ctx, 1))
                .or_default();
            target.insert_pure(
                1,
                super::Durations::settled(&[(4, 0.02666), (5, 0.02666), (6, 0.02666)]),
            );
            target.insert_pure(
                2,
                super::Durations::settled(&[(1, 0.055), (2, 0.055), (3, 0.055)]),
            );
            state.rounds = 6;
        }
        // Yield and restore without calling `generate`/`timed` in between (as
        // happens on `Mtp` with `fuses_taps() == false` while yielded).
        load.set_drafter_yielded(true);
        load.set_drafter_yielded(false);

        let mut ctrl = DraftController::new(1, Arc::clone(&load));
        let g = ctrl.generate(1, 1500, true);
        assert_eq!(g, 1, "restored resident MTP must immediately re-probe after yield");
        assert!(ctrl.choice().look);
        ctrl.timed(TimedLaunch::Draft, settled_us(1_500), 1, 1);
        ctrl.drafted(1, &tokens[..1], None);
        assert_eq!(ctrl.verify(1), 1);
        ctrl.timed(TimedLaunch::Target, settled_us(38_200), 1, 2);
        ctrl.committed(&[TokenId(1), TokenId(99)]);

        let g_after = ctrl.generate(1, 1502, true);
        assert_eq!(g_after, 1, "warm post-restore probe must keep drafting active");
        assert!(!ctrl.choice().look);
    }

    // Part 3: Genuinely slow resident drafter stays >= 97% plain with bounded
    // exponential backoff (64 -> 128 -> 256 -> 512) and reaches plain_streak >= 32.
    {
        let load = Arc::new(DraftLoad::default());
        {
            let mut state = load.lock();
            let ctx = 2048usize;
            let drafts = state
                .draft_costs
                .entry((DraftRegimeId(None), ctx, 1))
                .or_default();
            for g in [1usize, 3, 7] {
                drafts.insert(g, super::Durations::settled(&[(1, 0.010), (2, 0.010), (3, 0.010)]));
            }
            let target = state
                .target_costs
                .entry((TargetRegimeId(None), ctx, 1))
                .or_default();
            target.insert_pure(
                1,
                super::Durations::settled(&[(1, 0.025), (2, 0.025), (3, 0.025)]),
            );
            for rows in [2usize, 4, 8] {
                target.insert_pure(
                    rows,
                    super::Durations::settled(&[(4, 0.250), (5, 0.250), (6, 0.250)]),
                );
            }
            state.rounds = 6;
        }
        let mut ctrl = DraftController::new(7, Arc::clone(&load));
        for _ in 0..4 {
            ctrl.drafted(7, &tokens, None);
            ctrl.committed(&[TokenId(1), TokenId(99)]);
        }
        let mut plain_rounds = 0usize;
        let mut probe_steps = Vec::new();
        let mut max_plain_streak = 0u64;
        for step in 0..300usize {
            let g = ctrl.generate(7, 1500, true);
            max_plain_streak = max_plain_streak.max(ctrl.runtime_stats().plain_streak);
            if g == 0 {
                plain_rounds += 1;
                ctrl.timed(TimedLaunch::Target, settled_us(25_000), 1, 1);
                ctrl.committed(&[TokenId(99)]);
            } else {
                assert!(ctrl.choice().look);
                probe_steps.push(step);
                ctrl.timed(TimedLaunch::Draft, settled_us(10_000), 1, g);
                ctrl.drafted(g, &tokens[..g], None);
                let v = ctrl.verify(7);
                ctrl.timed(TimedLaunch::Target, settled_us(250_000), 1, v + 1);
                ctrl.committed(&[TokenId(1), TokenId(99)]);
            }
        }
        assert!(
            max_plain_streak >= 32,
            "genuinely slow resident drafter must reach plain_streak >= 32 cleanly (got {max_plain_streak})"
        );
        assert!(
            plain_rounds >= 292,
            "genuinely slow resident drafter must stay >= 97% plain (got {plain_rounds}/300, probes={probe_steps:?})"
        );
        assert!(
            probe_steps.len() <= 3,
            "300 rounds with 64 -> 128 -> 256 backoff must take at most 3 probes (got {probe_steps:?})"
        );
    }
}

/// Blocker #3 Defect A (resident `plain_look` after `round >= 64`):
/// A single `plain_look` faster than `before * 0.95` after `>= 64` rounds must
/// NEVER unprove `TargetTimingKey::pure(1)` to `len = 2` or trigger
/// `TargetCosts::record_plain` to rescale warm wide verify/draft widths down.
#[test]
fn plain_look_after_64_rounds_never_unproves_plain_or_rescales_warm_wide_widths() {
    let settled_us = |us: u64| Some(LaunchDuration::settled(Duration::from_micros(us)));
    let tokens: Vec<TokenId> = (1..=15).map(TokenId).collect();
    let load = Arc::new(DraftLoad::default());
    let ctx = 2048usize;
    {
        let mut state = load.lock();
        let drafts = state
            .draft_costs
            .entry((DraftRegimeId(None), ctx, 1))
            .or_default();
        for (g, ms) in [(1usize, 2.0), (3, 4.0), (7, 6.0), (15, 10.0)] {
            let s = ms / 1000.0;
            drafts.insert(g, super::Durations::settled(&[(1, s), (2, s), (3, s)]));
        }
        let target = state
            .target_costs
            .entry((TargetRegimeId(None), ctx, 1))
            .or_default();
        target.insert_pure(
            1,
            super::Durations::settled(&[(1, 0.025), (2, 0.025), (3, 0.025)]),
        );
        target.insert_pure(
            2,
            super::Durations::settled(&[(1, 0.038), (2, 0.038), (3, 0.038)]),
        );
        target.insert_pure(
            4,
            super::Durations::settled(&[(65, 0.044), (66, 0.044), (67, 0.044)]),
        );
        target.insert_pure(
            8,
            super::Durations::settled(&[(1, 0.092), (2, 0.092), (3, 0.092)]),
        );
        target.insert_pure(
            16,
            super::Durations::settled(&[(1, 0.170), (2, 0.170), (3, 0.170)]),
        );
        state.rounds = 70;
        // Arm `plain_seconds` so the next `generate` takes a `plain_look`.
        state.plain_seconds = 1.0;
    }

    let mut ctrl = DraftController::new(15, Arc::clone(&load));
    // Seed realistic acceptance so `g = 3` (`V(4) = 44 ms`) is strictly fastest.
    for _ in 0..8 {
        ctrl.drafted(15, &tokens, None);
        ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(99)]);
    }

    // Trigger `plain_look` after >= 64 rounds since `pure(1)` was last measured.
    let g_look = ctrl.generate(15, 1500, true);
    assert_eq!(g_look, 0, "armed plain_seconds must schedule a plain_look");
    // Single 8% faster plain sample (23.0 ms < 25.0 ms * 0.95).
    ctrl.timed(TimedLaunch::Target, settled_us(23_000), 1, 1);
    ctrl.committed(&[TokenId(99)]);

    {
        let state = load.lock();
        let target = &state.target_costs[&(TargetRegimeId(None), ctx, 1)];
        let plain = target.pure_verify(1).expect("plain bucket");
        assert!(
            plain.proven(),
            "plain_look after 64 rounds must NOT unprove pure(1) (len={})",
            plain.len
        );
        assert!(
            (plain.cost() - 0.025).abs() < 1e-6,
            "single 8% faster plain_look must keep 3-sample median at 25 ms (got {:.4}s)",
            plain.cost()
        );
        let v8 = target.pure_verify(8).expect("V(8) bucket");
        assert!(
            (v8.cost() - 0.092).abs() < 1e-6,
            "warm V(8) must NOT be rescaled down by a single plain_look (got {:.4}s)",
            v8.cost()
        );
        let v16 = target.pure_verify(16).expect("V(16) bucket");
        assert!(
            (v16.cost() - 0.170).abs() < 1e-6,
            "warm V(16) must NOT be rescaled down by a single plain_look (got {:.4}s)",
            v16.cost()
        );
        let d7 = &state.draft_costs[&(DraftRegimeId(None), ctx, 1)][&7];
        assert!(
            (d7.cost() - 0.006).abs() < 1e-6,
            "warm D(7) must NOT be rescaled down by a single plain_look (got {:.4}s)",
            d7.cost()
        );
    }

    // Next round must NOT hijack into `plain_unsettled` and must stay at `g = 3`.
    let g_next = ctrl.generate(15, 1502, true);
    assert_eq!(
        g_next, 3,
        "after non-unproving plain_look, controller must stay at optimal g = 3 (got {g_next})"
    );
}

/// Blocker #3 Defect A (active-drafting `look` after `round >= 64`):
/// When `fastest > 0` (`g = 3` winning) and an active-drafting `look` probes a
/// wider width (`g = 7`, `V(8)`) after `>= 64` rounds, a single faster sample
/// must NEVER wipe the 3-sample proven `V(8)` or `D(7)` median down to `len = 1`
/// or `len = 2`.
#[test]
fn active_drafting_look_after_64_rounds_never_wipes_proven_wide_width_median() {
    let settled_us = |us: u64| Some(LaunchDuration::settled(Duration::from_micros(us)));
    let tokens: Vec<TokenId> = (1..=7).map(TokenId).collect();
    let load = Arc::new(DraftLoad::default());
    let ctx = 2048usize;
    {
        let mut state = load.lock();
        let drafts = state
            .draft_costs
            .entry((DraftRegimeId(None), ctx, 1))
            .or_default();
        drafts.insert(1, super::Durations::settled(&[(65, 0.002), (66, 0.002), (67, 0.002)]));
        drafts.insert(3, super::Durations::settled(&[(65, 0.005), (66, 0.005), (67, 0.005)]));
        drafts.insert(7, super::Durations::settled(&[(1, 0.025), (2, 0.025), (3, 0.025)]));
        let target = state
            .target_costs
            .entry((TargetRegimeId(None), ctx, 1))
            .or_default();
        target.insert_pure(
            1,
            super::Durations::settled(&[(65, 0.032), (66, 0.032), (67, 0.032)]),
        );
        target.insert_pure(
            2,
            super::Durations::settled(&[(65, 0.038), (66, 0.038), (67, 0.038)]),
        );
        target.insert_pure(
            4,
            super::Durations::settled(&[(65, 0.044), (66, 0.044), (67, 0.044)]),
        );
        target.insert_pure(
            8,
            super::Durations::settled(&[(1, 0.060), (2, 0.060), (3, 0.060)]),
        );
        state.rounds = 70;
        // Arm `look_seconds` so the active-drafting controller takes a wide look to `g = 7`.
        state.look_seconds = 10.0;
    }

    let mut ctrl = DraftController::new(7, Arc::clone(&load));
    // Seed acceptance ~5.5 tokens at g = 7 (100% through depth 4, 50% at depth 5, 0% deeper):
    // - `g = 3`: 4.0 / (5 + 44 ms) = 81.6 tok/s (strictly fastest -> `fastest == 3 > 0`).
    // - `g = 7`: 5.5 / (25 + 60 ms) = 64.7 tok/s (`all_right = 8.0 / 85 ms = 94.1 > 81.6`, valid look).
    // - Once `D(7) = 25 ms` is paid, `verify(7)` seals `v = 7` (`5.5 / 85 ms = 64.7 > 4.0 / 69 ms = 58.0`).
    for i in 0..8 {
        ctrl.drafted(7, &tokens, None);
        if i % 2 == 0 {
            ctrl.committed(&[
                TokenId(1),
                TokenId(2),
                TokenId(3),
                TokenId(4),
                TokenId(5),
                TokenId(99),
            ]);
        } else {
            ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(99)]);
        }
    }

    let g_look = ctrl.generate(7, 1500, true);
    assert_eq!(g_look, 7, "armed look_seconds while fastest=3 must probe g = 7");
    assert!(ctrl.choice().look);
    // Single lucky faster sample on BOTH D(7) (20 ms < 25 ms * 0.95) and V(8) (48 ms < 60 ms * 0.95,
    // which is also -4σ against zero-variance 60 ms if `corroborated_warmup` were erroneously set).
    ctrl.timed(TimedLaunch::Draft, settled_us(20_000), 1, 7);
    ctrl.drafted(7, &tokens, None);
    let v = ctrl.verify(7);
    assert_eq!(v, 7, "active-drafting look at g = 7 must seal v = 7 (rows = 8)");
    ctrl.timed(TimedLaunch::Target, settled_us(48_000), 1, 8);
    ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(99)]);

    {
        let state = load.lock();
        let target = &state.target_costs[&(TargetRegimeId(None), ctx, 1)];
        let v8 = target.pure_verify(8).expect("V(8) bucket");
        assert!(
            v8.proven(),
            "active-drafting look after 64 rounds must NOT wipe proven V(8) (len={})",
            v8.len
        );
        assert!(
            (v8.cost() - 0.060).abs() < 1e-6,
            "proven V(8) median must stay 60 ms after single noisy look sample (got {:.4}s)",
            v8.cost()
        );
        let d7 = &state.draft_costs[&(DraftRegimeId(None), ctx, 1)][&7];
        assert!(
            d7.proven(),
            "active-drafting look after 64 rounds must NOT wipe proven D(7) (len={})",
            d7.len
        );
        assert!(
            (d7.cost() - 0.025).abs() < 1e-6,
            "proven D(7) median must stay 25 ms after single noisy look sample (got {:.4}s)",
            d7.cost()
        );
    }

    let g_next = ctrl.generate(7, 1505, true);
    assert_eq!(
        g_next, 3,
        "controller must stay at optimal g = 3 after noisy wide look (got {g_next})"
    );
}

/// Blocker #3 Defect B (PLD + MoE starvation of resident narrow widths):
/// 1. Periodic PLD verify rounds at `v = 6..7` (`rows = 7..8`) every 12 rounds
///    must NOT reset `last_neural_verify_round` or starve Phase 2 neural
///    re-probing of `V(2)` / `V(4)`.
/// 2. Already-backed-off slow `V(8)` (`stale_probes = 3`) must NOT back off
///    un-backed-off `V(2)` / `V(4)`.
/// 3. Phase 2 must probe narrowest widths (`g = 1` / `g = 3`) first instead of
///    expensive `g = 7`, recovering active neural drafting cleanly.
#[test]
fn pld_rounds_at_v7_never_starve_resident_neural_reprobe_of_v2_or_v4() {
    let settled_us = |us: u64| Some(LaunchDuration::settled(Duration::from_micros(us)));
    let tokens: Vec<TokenId> = (1..=7).map(TokenId).collect();
    let pld_tokens: Vec<TokenId> = (101..=107).map(TokenId).collect();
    let load = Arc::new(DraftLoad::default());
    let ctx = 4096usize;
    {
        let mut state = load.lock();
        let drafts = state
            .draft_costs
            .entry((DraftRegimeId(None), ctx, 1))
            .or_default();
        for (g, ms) in [(1usize, 2.0), (3, 4.0), (7, 6.0)] {
            let s = ms / 1000.0;
            drafts.insert(g, super::Durations::settled(&[(1, s), (2, s), (3, s)]));
        }
        let target = state
            .target_costs
            .entry((TargetRegimeId(None), ctx, 1))
            .or_default();
        // Plain decode = 23.6 ms (42.4 tok/s).
        target.insert_pure(
            1,
            super::Durations::settled(&[(4, 0.0236), (5, 0.0236), (6, 0.0236)]),
        );
        // Warm-up poisoned V(2) = 55 ms and V(4) = 85 ms (both lose to plain),
        // while V(8) is genuinely slow at 92 ms with `stale_probes = 3` (maxed backoff).
        target.insert_pure(
            2,
            super::Durations::settled(&[(1, 0.055), (2, 0.055), (3, 0.055)]),
        );
        target.insert_pure(
            4,
            super::Durations::settled(&[(1, 0.085), (2, 0.085), (3, 0.085)]),
        );
        let mut slow_v8 = super::Durations::settled(&[(1, 0.092), (2, 0.092), (3, 0.092)]);
        slow_v8.stale_probes = 3;
        target.insert_pure(8, slow_v8);
        state.rounds = 6;
        state.last_neural_verify_round = 3;
    }

    let mut ctrl = DraftController::new(7, Arc::clone(&load));
    // Seed realistic Qwen4 + DFlash2 acceptance (~2.75 tokens at g = 3):
    // steady-state V(4) = 44 ms -> ~57 tok/s >> 42.4 tok/s plain, while
    // steady-state V(2) = 38 ms (`1.75 / 40 ms = 43.8 tok/s` > plain) and
    // steady-state V(8) = 92 ms (`3.1 / 98 ms = 31.6 tok/s` < plain).
    for i in 0..8 {
        ctrl.drafted(7, &tokens, None);
        if i % 4 == 0 {
            ctrl.committed(&[TokenId(99)]);
        } else {
            ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(99)]);
        }
    }

    let mut pld_rounds = 0usize;
    let mut first_neural_reprobe = None;
    let mut neural_rounds_late = 0usize;
    for step in 0..100usize {
        // Every 12 steps a 7-token PLD match hits and verifies at v = 6..7 (rows = 7..8).
        let pld_len = if step % 12 == 5 { 7 } else { 0 };
        match ctrl.generate_with_pld(7, 3800 + step, true, pld_len) {
            super::DraftDecision::Plain => {
                ctrl.timed(TimedLaunch::Target, settled_us(23_600), 1, 1);
                ctrl.committed(&[TokenId(99)]);
            }
            super::DraftDecision::Pld { verified, .. } => {
                pld_rounds += 1;
                ctrl.drafted_pld(&pld_tokens[..verified.min(pld_tokens.len())]);
                ctrl.timed(TimedLaunch::Target, settled_us(92_000), 1, verified + 1);
                ctrl.committed(&[
                    TokenId(101),
                    TokenId(102),
                    TokenId(103),
                    TokenId(104),
                    TokenId(105),
                    TokenId(106),
                    TokenId(99),
                ]);
            }
            super::DraftDecision::Neural(g) => {
                if first_neural_reprobe.is_none() {
                    first_neural_reprobe = Some((step, g));
                }
                if step >= 75 {
                    neural_rounds_late += 1;
                }
                let draft_us = match g {
                    1 => 2_000,
                    3 => 4_000,
                    _ => 6_000,
                };
                ctrl.timed(TimedLaunch::Draft, settled_us(draft_us), 1, g);
                ctrl.drafted(g, &tokens[..g], None);
                let v = ctrl.verify(7);
                let verify_us = match v + 1 {
                    2 => 42_000,
                    4 => 44_000,
                    _ => 92_000,
                };
                ctrl.timed(TimedLaunch::Target, settled_us(verify_us), 1, v + 1);
                if step % 4 == 0 {
                    ctrl.committed(&[TokenId(99)]);
                } else {
                    let mut c = tokens[..v.min(3)].to_vec();
                    c.push(TokenId(99));
                    ctrl.committed(&c);
                }
            }
        }
    }

    assert!(
        pld_rounds >= 3,
        "test must exercise periodic PLD rounds at v = 6..7 (got {pld_rounds})"
    );
    let (reprobe_step, reprobe_g) = first_neural_reprobe
        .expect("PLD rounds and slow V(8) backoff must NOT starve neural re-probing");
    assert!(
        (55..=68).contains(&reprobe_step),
        "Phase 2 neural re-probe must fire around round 64 despite periodic PLD rounds (got step {reprobe_step})"
    );
    assert!(
        reprobe_g <= 3,
        "Phase 2 must probe narrowest g = 1 or g = 3 before expensive g = 7 (got g = {reprobe_g})"
    );
    assert!(
        neural_rounds_late >= 18,
        "once narrow warm verify is observed, controller must recover active neural drafting (got {neural_rounds_late}/25)"
    );
}
