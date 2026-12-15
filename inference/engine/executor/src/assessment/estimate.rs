//! Decode estimates are conditional on the proposed placement, precision,
//! visible history and class. A composed graph pays the winning schedule's
//! wall time, including its traffic, launches, overlap and exchanges. Only
//! submission boundaries and the host step remain outside that quote.
//!
//! Independently prepared drafter calls have no composed graph. Their
//! workload forecast uses measured format and history rates, composition
//! and dispatch costs. Neither price is a guarantee of realized latency.

use super::demand::format_of;
use super::executor_costs::ExecutorCosts;
use super::AssessmentError;
use magnitude_cost_model::{Census, DraftCensus, ExpertPass, RoutedKind, SpeculativePrice};
use seismic::measure::pricing::{Bytes, Flops, Pricing};

/// The decode speed at one depth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerformanceEstimate {
    /// The depth: tokens of history each conversation's step reads.
    pub context_tokens: u32,
    /// Tokens per second per conversation.
    pub tokens_per_second: f64,
}

/// The depths to estimate: requested depths above the context limit are
/// dropped, duplicates removed, the limit itself always included; ascending.
pub fn performance_depths(context_limit: u32, requested: &[u32]) -> Vec<u32> {
    let mut depths = requested
        .iter()
        .copied()
        .filter(|depth| *depth > 0 && *depth < context_limit)
        .collect::<Vec<_>>();
    depths.push(context_limit);
    depths.sort_unstable();
    depths.dedup();
    depths
}

/// The passes of `bank`'s streamed layers on the executor `costs` price
/// ([`ExpertPass`]): each streamed layer's routed kind
/// (`ExpertBankPlan::routed_kinds`) and expert, one record of its bank
/// group's tensors as resident, its bytes and its FLOPs a choice.
pub fn expert_pass(bank: &crate::planning::ExpertBankPlan, costs: &ExecutorCosts) -> Result<super::Priced<ExpertPass>, AssessmentError> {
    let host = match costs.host_reads() {
        super::Priced::Measured(host) => host,
        super::Priced::Pending(pending) => return Ok(super::Priced::Pending(pending)),
        super::Priced::Unavailable(reason) => return Ok(super::Priced::Unavailable(reason)),
    };
    let layers = bank
        .layers()
        .iter()
        .zip(bank.routed_kinds())
        .map(|(layer, kind)| {
            let records = &bank.groups()[layer.group].record;
            let bytes = records
                .iter()
                .map(|(_, record)| {
                    let bytes = record.record_bytes().map_err(AssessmentError::Plan)?;
                    Ok(Bytes { format: format_of(record.resident), bytes })
                })
                .collect::<Result<Vec<_>, AssessmentError>>()?;
            let flops = records
                .iter()
                .map(|(_, record)| Flops { format: format_of(record.resident), flops: 2 * record.matrix[0] * record.matrix[1] })
                .collect();
            Ok((kind, bytes, flops))
        })
        .collect::<Result<Vec<(RoutedKind, Vec<Bytes>, Vec<Flops>)>, AssessmentError>>()?;
    let formats = layers.iter().flat_map(|(_, bytes, _)| bytes.iter().map(|bytes| bytes.format)).collect::<Vec<_>>();
    let rates = costs.rates(&formats, &[]);
    ExpertPass::new(rates, layers, host)
        .map(super::Priced::Measured)
        .map_err(AssessmentError::from)
}

/// One estimate per depth: tokens per second per conversation, of
/// `census`'s plain decode at `sequences` sequences.
pub fn estimate_decode(census: &Census, pricing: &Pricing<'_>, sequences: u64, depths: &[u32]) -> Result<Vec<PerformanceEstimate>, AssessmentError> {
    estimate_decode_speculative(census, None, pricing, sequences, depths)
}

/// One estimate per depth: tokens per second per conversation, of
/// `census`'s decode at `sequences` sequences, priced through
/// [`SpeculativePrice::resident`] when `draft` is present.
pub fn estimate_decode_speculative(
    census: &Census,
    draft: Option<&DraftCensus>,
    pricing: &Pricing<'_>,
    sequences: u64,
    depths: &[u32],
) -> Result<Vec<PerformanceEstimate>, AssessmentError> {
    depths
        .iter()
        .map(|&depth| {
            let tokens_per_second = match draft {
                Some(draft) => SpeculativePrice::resident(census, draft, pricing, sequences, depth)?.tokens_per_second,
                None => 1.0 / magnitude_cost_model::step_seconds(census, pricing, sequences, depth)?.total(),
            };
            Ok(PerformanceEstimate {
                context_tokens: depth,
                tokens_per_second,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assessment::demand::{layout_of, Call};
    use crate::assessment::executor_costs::{
        MeasuredCost, Placement, RouteCosts, WeightRate,
    };
    use crate::assessment::launches::{Kernel, Launches};
    use magnitude_state::KvCodec;
    use crate::assessment::fixtures::kind;
    use crate::assessment::DecodeDemand;
    use seismic::measure::pricing::{CallSeconds, HistoryRead, LaunchSeconds, PriceError, RoutedSlabs, Work};
    use seismic::Element;

    /// `demand`'s decode step of `sequences` sequences at `depth` on
    /// `costs`' figures, under `lookahead`.
    fn step(demand: &DecodeDemand, costs: &ExecutorCosts, lookahead: bool, sequences: u64, depth: u32) -> Result<LaunchSeconds, PriceError> {
        let census = demand.census();
        let figures = costs.figures(&[&census]);
        magnitude_cost_model::step_seconds(&census, &Pricing { figures: &figures, lookahead }, sequences, depth)
    }

    /// `demand`'s launch of `rows` rows at `depth`, with lookahead, as a load
    /// holding its experts whole prices it
    /// (`magnitude_cost_model::LaunchPrices::launch`).
    fn launch(demand: &DecodeDemand, costs: &ExecutorCosts, rows: u32, depth: u32) -> Result<f64, PriceError> {
        let census = demand.census();
        let figures = costs.figures(&[&census]);
        let prices = magnitude_cost_model::LaunchPrices::new(magnitude_cost_model::TargetCensus::resident(census), figures, true);
        prices.launch(rows, depth).map(|forms| forms.resident)
    }

    /// The one call of `demand`'s prefill launch of `rows` rows of one
    /// sequence at `depth`, one launch of it, which is what a load's launch
    /// of those rows prices, composed.
    fn prefill(demand: &DecodeDemand, costs: &ExecutorCosts, rows: u64, depth: u32) -> CallSeconds {
        let census = demand.census();
        let figures = costs.figures(&[&census]);
        let [kind] = census.kinds() else {
            panic!("one call");
        };
        let call = seismic::measure::pricing::call_seconds(kind, &figures.rates, rows, 1, depth).unwrap();
        let composed = figures.composition.clone().unwrap() * (call.total() + figures.rates.launch) + figures.step_seconds(true) + census.boundaries() as f64 * figures.step_round_trip;
        close(launch(demand, costs, rows.try_into().unwrap(), depth).unwrap(), composed);
        call
    }

    /// A work-only pricing fixture with one selected dispatch per step.
    fn call(work: Work) -> DecodeDemand {
        let launches = Launches::for_classes(magnitude_kernels::entries::constants::VERIFY_ROWS, [u64::MAX], |_| {
            Ok(magnitude_cost_model::census::StepLaunches { total: 1, routed: Default::default() })
        });
        DecodeDemand {
            calls: vec![Call { kernel: Kernel::named("dense_expand"), work, layer: None }],
            launches,
            boundaries: 0,
        }
    }

    /// The format the fixture's costs measure at 20 TFLOP/s.
    fn format() -> seismic::measure::pricing::Format {
        format_of(Element::bf16())
    }

    /// A 4 GB, 8 GFLOP-per-row projection: bandwidth-bound at one row.
    fn projection() -> Work {
        Work {
            weights: vec![Bytes {
                format: format(),
                bytes: 4_000_000_000,
            }],
            row_flops: vec![Flops {
                format: format(),
                flops: 8_000_000_000,
            }],
            ..Work::default()
        }
    }

    fn only(step: LaunchSeconds) -> CallSeconds {
        let seismic::measure::pricing::DevicePrice::Forecast { calls, .. } = step.device else {
            panic!("uncomposed call fixture");
        };
        let [call] = calls[..] else {
            panic!("one call");
        };
        assert_eq!(call.multiplicity, 1);
        call.seconds
    }

    /// `actual` is `expected` to rounding: a history line is derived from
    /// its ladder's rungs.
    fn close(actual: f64, expected: f64) {
        assert!(
            (actual / expected - 1.).abs() < 1e-12,
            "{actual} is not {expected}"
        );
    }

    #[test]
    fn depths_keep_the_limit_and_drop_what_exceeds_it() {
        assert_eq!(
            performance_depths(60_000, &[25_000, 50_000, 75_000, 50_000]),
            vec![25_000, 50_000, 60_000]
        );
        assert_eq!(performance_depths(1_000, &[]), vec![1_000]);
    }

    #[test]
    fn a_decode_of_one_row_is_bandwidth_bound() {
        let costs = crate::assessment::fixtures::costs();
        let demand = call(projection());
        let step = step(&demand, &costs, true, 1, 1_000).unwrap();
        let call = only(step.clone());
        assert!(!call.compute_bound());
        assert_eq!(call.bytes, 4e9 / 300e9);
        assert_eq!(call.compute, 8e9 / 20e12);
        assert_eq!(
            step.total(),
            1.2 * (4e9 / 300e9 + demand.launches.at(1).unwrap().launches() as f64 * 5e-6) + 50e-6
        );
    }

    /// On an executor of 2 TFLOP/s (a CPU's order) the projection that one
    /// row reads in 13 ms computes eight rows in 32 ms.
    #[test]
    fn a_decode_of_many_rows_is_compute_bound() {
        let mut costs = crate::assessment::fixtures::costs();
        costs.activation_matrix.as_mut().unwrap().flops.value = 2e12;
        let demand = call(projection());
                assert!(!only(step(&demand, &costs, true, 1, 1_000).unwrap()).compute_bound());
        // Eight sequences, a row each.
        let call = only(step(&demand, &costs, true, 8, 1_000).unwrap());
        assert!(call.compute_bound());
        assert_eq!(call.compute, 8.0 * 8e9 / 2e12);
        assert_eq!(call.total(), call.compute);
        assert!(step(&demand, &costs, true, magnitude_kernels::entries::constants::VERIFY_ROWS + 1, 1_000).is_err());
        assert!(step(&demand, &costs, true, 0, 1_000).is_err());
    }

    /// A launch beyond the decode row classes is a prefill launch of one
    /// sequence: its weights read once and its arithmetic per row, each call
    /// one launch, and its history read once for the sequence while every
    /// row computes over it.
    #[test]
    fn a_launch_beyond_the_decode_rows_is_one_sequences_prefill() {
        let costs = crate::assessment::fixtures::costs();
        let projection = call(projection());
        let projected = prefill(&projection, &costs, 512, 1_000);
        assert_eq!(projected.bytes, 4e9 / 300e9);
        assert_eq!(projected.compute, 512.0 * 8e9 / 20e12);
        assert_eq!(projection.launches.at(512).unwrap().launches(), 1);
        assert_eq!(launch(&projection, &costs, 8, 1_000).unwrap(), step(&projection, &costs, true, 8, 1_000).unwrap().total());
        let attention = call(Work {
            history: Some(HistoryRead::dense(layout_of(KvCodec::Dense), 1024, 4096, None)),
            ..Work::default()
        });
        let attended = prefill(&attention, &costs, 512, 1_000);
        close(attended.bytes, 1_000.0 * 1024.0 / 200e9);
        assert_eq!(attended.compute, (489.0 + 1_000.0) * 256.0 * 4096.0 / 20e12);
    }

    /// Each byte class is priced at its own rate: weights and rows at the
    /// slowest weight rate of their storage's placement paths (upload
    /// storage at device storage's where its placement is the same route),
    /// history at its layout's rate beyond its fixed cost, scaled down by a
    /// slower route of its placement; and the step at the policy's step
    /// cost.
    #[test]
    fn each_byte_class_takes_its_own_rate() {
        let rate = |value| MeasuredCost {
            value,
            interval: None,
            samples: 1,
        };
        let mut costs = crate::assessment::fixtures::costs();
        let work = Work {
            weights: vec![Bytes {
                format: format(),
                bytes: 3_000_000,
            }],
            upload_row_bytes: 2_000_000,
            history: Some(HistoryRead::dense(layout_of(KvCodec::Dense), 1_000_000, 0, None)),
            ..Work::default()
        };
        let demand = call(work);
        let bytes =
            |costs: &ExecutorCosts| only(step(&demand, costs, true, 1, 1_000).unwrap());
        // Upload storage on device storage's route.
        let same = bytes(&costs);
        close(same.bytes, 5e6 / 300e9 + 1e9 / 200e9);
        close(same.fixed, 10e-6);
        // Upload storage on a route of its own (a discrete GPU's pinned host
        // RAM).
        let route = |route, value| RouteCosts {
            route,
            activation: Some(WeightRate {
                bytes_per_second: rate(value),
                features: 16384,
            }),
            formats: Vec::new(),
        };
        costs.routes.push(route(kind(1), 20e9));
        costs.placements.upload = Placement::along(kind(1));
        close(bytes(&costs).bytes, 3e6 / 300e9 + 2e6 / 20e9 + 1e9 / 200e9);
        // Device storage spanning a second, slower route (an integrated
        // GPU's own memory, then a heap of host RAM): weights at the slower
        // rate, history at its layout's rate scaled by the same ratio.
        let mut spanning = costs.clone();
        spanning
            .routes
            .push(route(kind(2), 100e9));
        spanning
            .placements
            .device
            .rest
            .push(kind(2));
        close(
            bytes(&spanning).bytes,
            3e6 / 100e9 + 2e6 / 20e9 + 1e9 / (200e9 * (100e9 / 300e9)),
        );
        let cost = |lookahead| step(&demand, &costs, lookahead, 1, 1).unwrap().step;
        assert_eq!((cost(true), cost(false)), (50e-6, 150e-6));
    }

    /// Rows choosing experts independently read the expected union of
    /// their choices; arithmetic follows the chosen experts of every row.
    #[test]
    fn routed_calls_read_the_union_of_their_rows_choices() {
        let costs = crate::assessment::fixtures::costs();
        let demand = call(Work {
            experts: Some(RoutedSlabs {
                experts: 256,
                selected: 8,
                slab_bytes: vec![Bytes {
                    format: format(),
                    bytes: 3_000_000,
                }],
                slab_flops: vec![Flops {
                    format: format(),
                    flops: 6_000_000,
                }],
            }),
            ..Work::default()
        });
        let decode = costs.decode_line.expect("the fixture populates decode_line");
        let at = |rows| only(step(&demand, &costs, true, rows, 1).unwrap());
        assert_eq!(at(1).bytes, 8.0 * 3e6 / 300e9);
        let union = 256.0 * (1.0 - (1.0 - 8.0 / 256.0f64).powf(4.0));
        assert_eq!(at(4).bytes, union * 3e6 / 300e9);
        assert!(union < 4.0 * 8.0 && union > 8.0);
        assert_eq!(
            at(4).compute,
            (4.0_f64 * 8.0 * 6e6 / 20e12).max(6e6 * (union * decode.fixed + 4.0 * 8.0 * decode.row))
        );
    }

    /// History is read per sequence up to its window, at its layout's rate
    /// beyond its fixed cost, and attention's arithmetic per row and token
    /// read.
    #[test]
    fn windowed_history_stops_growing_at_its_window() {
        let costs = crate::assessment::fixtures::costs();
        let demand = call(Work {
            history: Some(HistoryRead::dense(layout_of(KvCodec::Dense), 1024, 4096, Some(4_096))),
            ..Work::default()
        });
                let at =
            |sequences, depth| only(step(&demand, &costs, true, sequences, depth).unwrap());
        close(at(1, 1_000).bytes, 1_000.0 * 1024.0 / 200e9);
        close(at(1, 1_000).fixed, 10e-6);
        assert_eq!(at(1, 4_096).bytes, at(1, 100_000).bytes);
        close(at(2, 100_000).bytes, 2.0 * 4_096.0 * 1024.0 / 200e9);
        assert_eq!(at(2, 100_000).compute, 2.0 * 4_096.0 * 4096.0 / 20e12);
        let census = demand.census();
        let figures = costs.figures(&[&census]);
        let estimates = estimate_decode(&census, &Pricing { figures: &figures, lookahead: true }, 1, &[1_000, 4_096, 100_000]).unwrap();
        assert!(estimates[0].tokens_per_second > estimates[1].tokens_per_second);
        assert_eq!(
            estimates[1].tokens_per_second,
            estimates[2].tokens_per_second
        );
    }

    /// Each format's weight bytes are priced at its own weight rate.
    #[test]
    fn each_format_streams_at_its_own_rate() {
        let mut costs = crate::assessment::fixtures::costs();
        for (format, rates) in &mut costs.first.formats {
            if *format == Element::f32() {
                rates
                    .streamed
                    .as_mut()
                    .expect("the fixture streams every format")
                    .bytes_per_second
                    .value = 100e9;
            }
        }
        let demand = call(Work {
            weights: vec![
                Bytes {
                    format: format(),
                    bytes: 3_000_000,
                },
                Bytes {
                    format: format_of(Element::f32()),
                    bytes: 2_000_000,
                },
            ],
            ..Work::default()
        });
        let call = only(step(&demand, &costs, true, 1, 1).unwrap());
        assert_eq!(call.bytes, 3e6 / 300e9 + 2e6 / 100e9);
    }

    /// A recurrent call's state is per sequence: N sequences move N states.
    #[test]
    fn recurrent_state_is_moved_per_sequence() {
        let costs = crate::assessment::fixtures::costs();
        let demand = call(Work {
            sequence_bytes: 3_000_000,
            ..Work::default()
        });
        let bytes =
            |sequences| only(step(&demand, &costs, true, sequences, 1).unwrap()).bytes;
        assert_eq!(bytes(4), 4.0 * 3e6 / 300e9);
        assert_eq!(bytes(1), 3e6 / 300e9);
    }

    #[test]
    fn a_pilot_cannot_replace_a_sustained_read_or_matrix_measurement() {
        let mut costs = crate::assessment::fixtures::costs();
        let format = format_of(Element::f32());
        let demand = call(Work {
            weights: vec![Bytes { format, bytes: 3_000_000 }],
            row_flops: vec![Flops { format, flops: 4_000_000 }],
            ..Work::default()
        });
        let measured = step(&demand, &costs, true, 1, 1).unwrap();
        let index = costs.first.formats.iter().position(|(read, _)| *read == Element::f32()).unwrap();
        let stream = costs.first.formats[index].1.streamed.take().unwrap();
        assert!(matches!(step(&demand, &costs, true, 1, 1),
            Err(PriceError::WeightRate { format: missing, .. }) if missing == format));
        costs.first.formats[index].1.streamed = Some(stream);
        let matrix = costs.matrices.iter().position(|(read, _)| *read == Element::f32()).unwrap();
        let rate = costs.matrices.remove(matrix);
        assert!(matches!(step(&demand, &costs, true, 1, 1),
            Err(PriceError::MatrixRate(missing)) if missing == format));
        costs.matrices.push(rate);
        assert_eq!(step(&demand, &costs, true, 1, 1).unwrap(), measured);
    }

    #[test]
    fn missing_decode_slope_affects_only_multirow_arithmetic() {
        let mut costs = crate::assessment::fixtures::costs();
        costs.decode_line = None;
        let demand = call(Work {
            row_flops: vec![Flops { format: format(), flops: 1_000_000 }],
            ..Work::default()
        });
        assert!(step(&demand, &costs, true, 1, 1).is_ok());
        assert_eq!(step(&demand, &costs, true, 2, 1), Err(PriceError::DecodeLine));
    }

    /// History no native attention entry reads is no load's: its demand
    /// cannot be priced.
    #[test]
    fn history_no_entry_reads_is_a_demand_failure() {
        let costs = crate::assessment::fixtures::costs();
        let rotated = Work {
            history: Some(HistoryRead::dense(layout_of(KvCodec::RotatedK4V4), 1, 0, None)),
            ..Work::default()
        };
        assert!(matches!(
            step(&call(rotated), &costs, true, 1, 1),
            Err(PriceError::History(_))
        ));
    }
}
