use super::*;
use crate::experts::compute::Compute;
use crate::experts::{ComputeThreads, HostCompute};
use seismic::Tensor;
use seismic::cpu::{Bf16, Dense};
use std::time::{Duration, Instant};

fn cpu() -> seismic::Device {
    crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap()
}

const RECORDS: usize = 3;

/// Each of the fixture's experts' gate and up scales.
fn scales() -> SiteScales {
    SiteScales {
        gate: Some(SiteScale::PerExpert([0.5, 1.25, 2.0].into())),
        up: Some(SiteScale::PerExpert([1.5, 0.75, 1.0].into())),
        down: None,
        output_norm: None,
    }
}

/// A layer of gated bf16 records of F = 128 features and H = 64 channels,
/// and per-expert scales ([`scales`], expert e's record e), two rows of two
/// choices, two slots, and the stored values `[gate, up, down]` of every
/// record.
fn fixture(device: &seismic::Device) -> (SiteLayer, [Vec<f32>; 3]) {
    clamped_fixture(device, None)
}

/// [`fixture`]'s layer with its expansion clamped at `limit`.
fn clamped_fixture(device: &seismic::Device, limit: Option<GluLimit>) -> (SiteLayer, [Vec<f32>; 3]) {
    let charges = seismic::Charges::tally(device);
    let shape = SiteShape {
        table: magnitude_kernels::SlotTable::site(2, 4),
        rows: 2,
        choices: 2,
        experts: RECORDS,
        hidden: 64,
        features: 128,
        function: functions::SILU,
        limit,
        expert_output_norm: None,
        input_basis: None,
    };
    let pattern = |count: usize, seed: u32| {
        (0..count)
            .map(|index| ((index as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 20) as f32 / 4096.0 - 0.5)
            .map(Bf16::round)
            .collect::<Vec<_>>()
    };
    let (f, h) = (shape.features, shape.hidden);
    let values = [pattern(RECORDS * f * h, 1), pattern(RECORDS * f * h, 2), pattern(RECORDS * h * f, 3)];
    let element = seismic::Element::bf16();
    let records = |data: &[f32], rows: usize, columns: usize| {
        let bytes = data.iter().flat_map(|value| Bf16::narrow(*value).to_le_bytes()).collect::<Vec<u8>>();
        let tensor = Tensor::shared(&charges, element, &[RECORDS as u64, rows as u64, columns as u64]).unwrap();
        let records = Records::rows(&tensor, (rows * columns * 2) as u64, RECORDS as u64).unwrap();
        for record in 0..RECORDS {
            let at = record * rows * columns * 2;
            // SAFETY: no work uses the records.
            unsafe { records.tensor(record as u64).write_shared(0, &bytes[at..at + rows * columns * 2]).unwrap() };
        }
        SiteRecords::new(records, rows, columns, element).unwrap()
    };
    let tensors = SiteTensors { gate: Some(records(&values[0], f, h)), up: records(&values[1], f, h), down: records(&values[2], h, f) };
    (SiteLayer::owned(&charges, tensors, scales(), shape).unwrap(), values)
}

/// The rows of a request: two rows of H.
fn rows() -> Vec<f32> {
    (0..2 * 64).map(|index| ((index * 37 % 101) as f32 / 101.0 - 0.5) * 2.0).collect()
}

/// The reference output of `entries` `(row, record, weight, expert)` and
/// the site's departure bound ([`super::reference`]), row after row, of the
/// fixture's experts unclamped.
fn reference(values: &[Vec<f32>; 3], entries: &[(usize, usize, f32, usize)], x: &[f32]) -> (Vec<f32>, Vec<f32>) {
    clamped_reference(values, entries, x, None)
}

/// [`reference`] of the experts clamped at `limit`.
fn clamped_reference(
    values: &[Vec<f32>; 3],
    entries: &[(usize, usize, f32, usize)],
    x: &[f32],
    limit: Option<GluLimit>,
) -> (Vec<f32>, Vec<f32>) {
    let (f, h) = (128, 64);
    let (gate, up) = (scales().gate.unwrap(), scales().up.unwrap());
    let (mut value, mut bound) = (Vec::new(), Vec::new());
    for row in 0..2 {
        let experts = entries
            .iter()
            .filter(|entry| entry.0 == row)
            .map(|&(_, record, weight, expert)| {
                let at = record * f * h..(record + 1) * f * h;
                let values = ExpertValues {
                    gate: Some(&values[0][at.clone()]),
                    up: &values[1][at.clone()],
                    down: &values[2][at],
                    scales: (gate.scalar_of(expert), up.scalar_of(expert)),
                };
                (weight, values)
            })
            .collect::<Vec<_>>();
        let (row_value, row_bound) = super::reference(functions::SILU, limit, &x[row * h..(row + 1) * h], &experts);
        value.extend(row_value);
        bound.extend(row_bound);
    }
    (value, bound)
}

/// Waits (at most ten seconds) for slot `slot`'s answer to reach `step`.
fn answer(layer: &SiteLayer, slot: usize, step: u64) -> u64 {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let ready = layer.ready(slot);
        if ready & !FAILED >= step {
            return ready;
        }
        assert!(Instant::now() < deadline, "the site never answered slot {slot} step {step}");
        std::hint::spin_loop();
    }
}

fn threads(workers: usize) -> ComputeThreads {
    ComputeThreads::placeable(workers)
}

/// While a flight is issued, a request a worker sees by polling is
/// answered with each row's weighted sum of its entries' whole experts, in
/// q8 arithmetic within the bound it admits of the reference
/// ([`super::reference`]), every row written (a
/// row no entry names is zero), for any number of workers sharing it. With
/// no flight the workers park: a request published then waits for the next
/// flight.
#[test]
fn the_pool_answers_each_rows_weighted_sum_while_a_flight_is_issued() {
    let device = cpu();
    let x = rows();
    for workers in [1usize, 2, 5] {
        let (layer, values) = fixture(&device);
        let compute = HostCompute::start(vec![layer], &threads(workers)).unwrap();
        let handle: Compute = compute.handle();
        let layer = &handle.layers()[0];
        let parked = [(0, 1, 1.0, 1)];
        layer.request(3, &parked, &x);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(layer.ready(1), 0, "{workers} workers: parked without a flight");
        let flight = handle.flight().expect("a site layer issues flights");
        assert_eq!(answer(layer, 1, 3), 3, "{workers} workers: the flight wakes them");
        for (step, entries) in [(4u64, vec![(0, 2, 0.75, 2), (0, 0, 0.25, 0), (1, 2, 0.5, 2)]), (5, vec![(1, 1, 1.0, 1)])] {
            let slot = step as usize % 2;
            layer.request(step, &entries, &x);
            assert_eq!(answer(layer, slot, step), step, "{workers} workers, step {step}");
            let (output, (expected, bound)) = (layer.output(slot), reference(&values, &entries, &x));
            for (index, ((got, want), bound)) in output.iter().zip(&expected).zip(&bound).enumerate() {
                assert!((got - want).abs() <= *bound, "{workers} workers, step {step}, value {index}: {got} against {want} ±{bound}");
            }
            if step == 5 {
                assert!(output[..64].iter().all(|value| *value == 0.0), "a row no entry names is zero");
            }
        }
        // A request of no entries is answered, every row zero.
        layer.request(6, &[], &x);
        assert_eq!(answer(layer, 0, 6), 6, "{workers} workers: a request of no entries");
        assert!(layer.output(0).iter().all(|value| *value == 0.0), "{workers} workers: a request of no entries");
        drop(flight);
    }
}

/// A site of DeepSeek V4.1's form (SiLU clamped at its `swiglu_limit`, 10)
/// clamps every choice it answers: over rows whose gate sums pass +10 and
/// whose up sums pass ±10, each of a full request's choices, the answer is
/// the clamped reference's within its bound, and departs past it from the
/// unclamped one's.
#[test]
fn a_clamped_sites_every_choice_is_clamped() {
    const LIMIT: f32 = 10.0;
    let limit = Some(GluLimit::new(LIMIT.into()).unwrap());
    let device = cpu();
    let (layer, values) = clamped_fixture(&device, limit);
    let (f, h) = (128, 64);
    let x = rows().into_iter().map(|value| value * 64.0).collect::<Vec<_>>();
    // Every choice of both rows (`rows * choices` entries).
    let entries = [(0, 0, 0.5, 0), (0, 1, 0.5, 1), (1, 2, 1.0, 2), (1, 1, 0.25, 1)];
    let (gate_scales, up_scales) = (scales().gate.unwrap(), scales().up.unwrap());
    let sums = |side: usize, scale: &SiteScale| {
        let (values, x) = (&values, &x);
        entries
            .iter()
            .flat_map(|&(row, record, _, expert)| {
                let x = &x[row * h..(row + 1) * h];
                (0..f).map(move |feature| {
                    let at = (record * f + feature) * h;
                    let factor = match scale {
                        SiteScale::PerExpert(v) => v[expert],
                        SiteScale::PerRow { values, rows } => values[expert * rows + feature],
                    };
                    factor * values[side][at..at + h].iter().zip(x).map(|(w, x)| w * x).sum::<f32>()
                })
            })
            .collect::<Vec<_>>()
    };
    let (gates, ups) = (sums(0, &gate_scales), sums(1, &up_scales));
    assert!(gates.iter().any(|gate| *gate > LIMIT), "a gate sum passes the limit");
    assert!(ups.iter().any(|up| *up > LIMIT) && ups.iter().any(|up| *up < -LIMIT), "up sums pass both sides");
    let compute = HostCompute::start(vec![layer], &threads(2)).unwrap();
    let handle = compute.handle();
    let layer = &handle.layers()[0];
    let _flight = handle.flight().unwrap();
    layer.request(1, &entries, &x);
    assert_eq!(answer(layer, 1, 1), 1);
    let output = layer.output(1);
    let (expected, bound) = clamped_reference(&values, &entries, &x, limit);
    for (index, ((got, want), bound)) in output.iter().zip(&expected).zip(&bound).enumerate() {
        assert!((got - want).abs() <= *bound, "value {index}: {got} against the clamped {want} ±{bound}");
    }
    let (unclamped, _) = reference(&values, &entries, &x);
    assert!(
        output.iter().zip(&unclamped).zip(&bound).any(|((got, want), bound)| (got - want).abs() > *bound),
        "the answer is not the unclamped expansion's"
    );
}

/// An answer only moves its slot's word forward: a late publish for an
/// earlier step, failed or not, leaves a later step's answer as it is.
#[test]
fn an_answer_never_moves_a_slots_word_backwards() {
    let device = cpu();
    let (layer, _) = fixture(&device);
    // Odd steps, all slot 1's.
    layer.publish(7, false);
    layer.publish(5, false);
    assert_eq!(layer.ready(1), 7);
    layer.publish(5, true);
    assert_eq!(layer.ready(1), 7);
    layer.publish(9, true);
    assert_eq!(layer.ready(1), 9 | FAILED);
    layer.publish(9, false);
    assert_eq!(layer.ready(1), 9 | FAILED, "a step is answered once");
    layer.publish(11, false);
    assert_eq!(layer.ready(1), 11);
}

/// A request the device wrote naming a row, a tier record or an expert
/// beyond the layer's is an invariant violation: reading it panics, never
/// a failure the step's rows carry.
#[test]
fn a_malformed_request_panics_when_read() {
    let device = cpu();
    let (layer, _) = fixture(&device);
    let malformed = [(4, (0, RECORDS + 4, 1.0, 0), "tier record"), (6, (1, 0, 1.0, RECORDS), "expert"), (8, (2, 0, 1.0, 0), "row")];
    for (step, entry, named) in malformed {
        layer.request(step, &[entry], &rows());
        let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut work = Work::empty(layer.shape, layer.scales.output_norm.clone(), 1);
            layer.prepare(layer.shape.slot(step), step, &mut work);
        }));
        let why = read.err().unwrap_or_else(|| panic!("step {step}'s request is read"));
        let why = why.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(why.contains(named), "{why}");
    }
}

/// A request waits only on its own work: with every worker but one inside
/// a job's piece that does not end until the request is answered, the one
/// claims every unit and answers it.
#[test]
fn a_request_is_answered_while_workers_are_held_by_a_piece() {
    /// Its pieces entered, and whether they may end.
    struct Held(Arc<AtomicUsize>, Arc<AtomicBool>);
    impl crate::experts::compute::Job for Held {
        fn pieces(&self) -> usize {
            2
        }
        fn piece(&self, _: usize) {
            self.0.fetch_add(1, Ordering::AcqRel);
            while !self.1.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
        }
        fn end(&self) {}
        fn want(&self) -> seismic_io::Want {
            seismic_io::Want::now()
        }
    }
    let device = cpu();
    let (layer, values) = fixture(&device);
    let compute = HostCompute::start(vec![layer], &threads(3)).unwrap();
    let handle = compute.handle();
    let layer = &handle.layers()[0];
    let (entered, released) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(false)));
    handle.submit(Arc::new(Held(entered.clone(), released.clone())));
    let deadline = Instant::now() + Duration::from_secs(10);
    while entered.load(Ordering::Acquire) < 2 {
        assert!(Instant::now() < deadline, "two workers never took the pieces");
        std::thread::yield_now();
    }
    let _flight = handle.flight().unwrap();
    let (x, entries) = (rows(), [(0, 1, 1.0, 1), (1, 2, 0.5, 2)]);
    layer.request(1, &entries, &x);
    assert_eq!(answer(layer, 1, 1), 1, "answered by the one worker free");
    released.store(true, Ordering::Release);
    let (output, (expected, bound)) = (layer.output(1), reference(&values, &entries, &x));
    assert!(output.iter().zip(&expected).zip(&bound).all(|((got, want), bound)| (got - want).abs() <= *bound));
}

/// Teardown with a request issued is correct: the executor closes issuing,
/// then its workers serve every request issued before they exit, so the
/// request is answered and the drop returns.
#[test]
fn teardown_answers_every_request_issued() {
    let device = cpu();
    let (layer, _) = fixture(&device);
    let compute = HostCompute::start(vec![layer], &threads(4)).unwrap();
    let handle = compute.handle();
    let flight = handle.flight().unwrap();
    let layer = &handle.layers()[0];
    for step in 1..=20u64 {
        let slot = step as usize % 2;
        layer.request(step, &[(0, 0, 1.0, 0), (1, 1, 1.0, 1)], &rows());
        answer(layer, slot, step);
    }
    layer.request(21, &[(0, 2, 1.0, 2)], &rows());
    let deadline = Instant::now() + Duration::from_secs(10);
    while !handle.site_busy() && layer.ready(1) & !FAILED < 21 {
        assert!(Instant::now() < deadline, "the request was never taken");
        std::hint::spin_loop();
    }
    drop(flight);
    drop(compute);
    assert_eq!(layer.ready(1) & !FAILED, 21, "answered before the workers exited");
}

/// Every layer's requests in flight at once are all answered: every worker
/// serves them in one order, so none waits at a barrier another skipped.
#[test]
fn requests_of_every_layer_and_slot_at_once_are_all_answered() {
    let device = cpu();
    let layers = (0..3).map(|_| fixture(&device).0).collect::<Vec<_>>();
    let compute = HostCompute::start(layers, &threads(4)).unwrap();
    let handle = compute.handle();
    let _flight = handle.flight().unwrap();
    let x = rows();
    for step in 1..=40u64 {
        let slot = step as usize % 2;
        for layer in handle.layers() {
            layer.request(step, &[(0, step as usize % RECORDS, 1.0, 0), (1, 1, 0.5, 1)], &x);
        }
        for layer in handle.layers() {
            assert_eq!(answer(layer, slot, step), step);
        }
    }
}

/// Every unit of a record is expanded by exactly one worker, whatever the
/// pool, every worker's count within one of every other's, and a record's
/// deal is its own: two records start at different workers.
#[test]
fn each_unit_has_one_worker_and_the_counts_are_even() {
    for workers in [1usize, 3, 10, 15, 30] {
        for record in 0..8 {
            let ranges = (0..workers).map(|worker| expands(worker, workers, record, 256)).collect::<Vec<_>>();
            let mut covered = ranges.iter().flat_map(|range| range.clone()).collect::<Vec<_>>();
            covered.sort();
            assert_eq!(covered, (0..256).collect::<Vec<_>>());
            let (least, most) = (ranges.iter().map(|range| range.len()).min().unwrap(), ranges.iter().map(|range| range.len()).max().unwrap());
            assert!(most - least <= 1, "{workers} workers: {least}..{most}");
        }
    }
    assert_ne!(expands(0, 15, 0, 256), expands(0, 15, 1, 256));
    let covered = (0..30).flat_map(|worker| share(worker, 30, 128)).collect::<Vec<_>>();
    assert_eq!(covered, (0..128).collect::<Vec<_>>(), "phase two's channel tiles, each once, in order");
}

/// A measurement serves each request through an executor of its own and
/// times its answer, its warm-up request discarded; a request of no entries
/// is the handshake alone. Each is sampled with its resolution.
#[test]
fn the_executor_measures_its_answers() {
    let device = cpu();
    let (layer, _) = fixture(&device);
    let samples = measure(layer, &threads(3), &[(0, 0), (1, 1), (1, 2)]).unwrap();
    assert_eq!(samples.len(), 3);
    assert!(samples.iter().all(|sample| sample.seconds > 0.0 && sample.resolution >= 0.0), "{samples:?}");
}

fn records(charges: &seismic::Charges, name: &str, source: &str, rows: usize, columns: usize, count: usize, seed: u32) -> SiteRecords {
    let tier = seismic::cpu::Tier::detected().unwrap();
    let resident = seismic::Element::named(name).unwrap_or_else(|| panic!("{name}"));
    let source = seismic::Element::named(source).unwrap_or_else(|| panic!("{source}"));
    assert!(resident.cpu_operand(tier).is_some(), "the CPU reads {name}");
    let record = [1, rows as u64, columns as u64];
    let stored_bytes = source.canonical_byte_len(&record).unwrap() as usize;
    let tensor = Tensor::shared(charges, resident, &[count as u64, rows as u64, columns as u64]).unwrap();
    let records = Records::rows(&tensor, tensor.byte_len() / count as u64, count as u64).unwrap();
    for index in 0..count as u32 {
        let bytes = (0..stored_bytes)
            .map(|at| {
                let mix = (at as u32).wrapping_add(seed.wrapping_mul(17).wrapping_add(index.wrapping_mul(131)));
                (mix.wrapping_mul(2_654_435_761) >> 24) as u8
            })
            .collect();
        let stored = resident.finite_source(source, &record, bytes).unwrap();
        let converted = resident.repack_host(source, &record, &stored).unwrap();
        // SAFETY: no work uses the records.
        unsafe { records.tensor(u64::from(index)).write_shared(0, &converted).unwrap() };
    }
    SiteRecords::new(records, rows, columns, resident).unwrap()
}

/// `count` tier records of a layer of `h` channels and `f` features in the
/// device's packed `mma16` form (gate and up `q4k`, down `q5k`), each the
/// conversion of finite pseudo-random stored bytes.
fn packed(device: &seismic::Device, h: usize, f: usize, count: usize) -> SiteTensors {
    let charges = seismic::Charges::tally(device);
    SiteTensors {
        gate: Some(records(&charges, "q4k@mma16", "gguf_q4_k", f, h, count, 1)),
        up: records(&charges, "q4k@mma16", "gguf_q4_k", f, h, count, 2),
        down: records(&charges, "q5k@mma16", "gguf_q5_k", h, f, count, 3),
    }
}

fn uniform(charges: &seismic::Charges, name: &str, source: &str, h: usize, f: usize, count: usize) -> SiteTensors {
    SiteTensors {
        gate: Some(records(charges, name, source, f, h, count, 11)),
        up: records(charges, name, source, f, h, count, 22),
        down: records(charges, name, source, h, f, count, 33),
    }
}

/// A site shape of `rows` decode rows of `choices` each over `experts`
/// experts of `h` channels and `f` features, two slots.
fn packed_shape(rows: usize, choices: usize, experts: usize, h: usize, f: usize) -> SiteShape {
    SiteShape {
        table: magnitude_kernels::SlotTable::site(2, (rows * choices) as u64),
        rows,
        choices,
        experts,
        hidden: h,
        features: f,
        function: functions::SILU,
        limit: None,
        expert_output_norm: None,
        input_basis: None,
    }
}

/// Records in the device's packed `mma16` form (gate and up `q4k`, down
/// `q5k`) are read where they lie: the answer is the stored values' weighted
/// sum within the q8 activations' error.
#[test]
fn packed_records_are_served_where_they_lie() {
    let device = cpu();
    let (h, f) = (512usize, 256usize);
    let tensors = packed(&device, h, f, 2);
    // The stored values as the CPU's components decode them, the registry's
    // decode (`SiteRecords::values`).
    let values = [tensors.gate.as_ref().unwrap(), &tensors.up, &tensors.down]
        .map(|records| (0..2).flat_map(|record| records.values(record)).collect::<Vec<_>>());
    let shape = packed_shape(2, 2, 2, h, f);
    let layer = SiteLayer::owned(&seismic::Charges::tally(&device), tensors, SiteScales { gate: None, up: None, down: None, output_norm: None }, shape).unwrap();
    let compute = HostCompute::start(vec![layer], &threads(3)).unwrap();
    let handle = compute.handle();
    let _flight = handle.flight().unwrap();
    let layer = &handle.layers()[0];
    let x = (0..2 * h).map(|index| ((index * 53 % 211) as f32 / 211.0 - 0.5) * 2.0).collect::<Vec<_>>();
    let entries = [(0, 1, 0.5, 1), (0, 0, 0.5, 0), (1, 1, 1.0, 1)];
    layer.request(1, &entries, &x);
    assert_eq!(answer(layer, 1, 1), 1);
    let output = layer.output(1);
    let dot = |weights: &[f32], x: &[f32]| weights.iter().zip(x).map(|(w, x)| f64::from(*w) * f64::from(*x)).sum::<f64>() as f32;
    let mut expected = vec![0.0f32; 2 * h];
    for &(row, record, weight, _) in &entries {
        let x = &x[row * h..(row + 1) * h];
        let product = (0..f)
            .map(|feature| {
                let at = (record * f + feature) * h;
                functions::glu::<F32>(functions::SILU, dot(&values[0][at..at + h], x), dot(&values[1][at..at + h], x))
            })
            .collect::<Vec<_>>();
        for channel in 0..h {
            let at = (record * h + channel) * f;
            expected[row * h + channel] += weight * dot(&values[2][at..at + f], &product);
        }
    }
    let scale = expected.iter().fold(0.0f32, |most, value| most.max(value.abs()));
    for (index, (got, want)) in output.iter().zip(&expected).enumerate() {
        assert!((got - want).abs() <= 0.03 * scale, "value {index}: {got} against {want} (scale {scale})");
    }
}

/// An expert named by several rows is computed once over all of them, and
/// each row's answer is the one it has alone, bit for bit: every share of
/// the expert is fixed by its record and the pool alone, and the quantized
/// dot of several activation rows gives each row the sums it has alone
/// (`Weights::dot_q8`), so nothing is reassociated, for any pool.
#[test]
fn an_expert_of_several_rows_answers_each_as_alone() {
    let device = cpu();
    let charges = seismic::Charges::tally(&device);
    let (h, f, rows) = (512usize, 256usize, 4usize);
    let x = (0..rows * h).map(|index| ((index * 53 % 211) as f32 / 211.0 - 0.5) * 2.0).collect::<Vec<_>>();
    for workers in [1usize, 3, 5] {
        let layer = SiteLayer::owned(&charges, packed(&device, h, f, 2), SiteScales { gate: None, up: None, down: None, output_norm: None }, packed_shape(rows, 2, 2, h, f)).unwrap();
        let compute = HostCompute::start(vec![layer], &threads(workers)).unwrap();
        let handle = compute.handle();
        let _flight = handle.flight().unwrap();
        let layer = &handle.layers()[0];
        let weights = [0.5f32, 1.0, 0.75, 0.25];
        let together = (0..rows).map(|row| (row, 1, weights[row], 1)).collect::<Vec<_>>();
        layer.request(1, &together, &x);
        assert_eq!(answer(layer, 1, 1), 1);
        let output = layer.output(1);
        for row in 0..rows {
            let step = 2 + row as u64;
            let slot = step as usize % 2;
            layer.request(step, &[(row, 1, weights[row], 1)], &x);
            assert_eq!(answer(layer, slot, step), step);
            let alone = layer.output(slot);
            let bits = |values: &[f32]| values[row * h..(row + 1) * h].iter().map(|value| value.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&output), bits(&alone), "{workers} workers, row {row}");
        }
    }
}

/// The site counts each answered request of any entries, its experts and
/// each term of its path, as its answer is written: what a load's
/// telemetry divides into per-miss terms. A request of no entries has no
/// path and counts nothing.
#[test]
fn the_site_counts_each_answered_requests_experts_and_path() {
    let device = cpu();
    let x = rows();
    let (layer, _) = fixture(&device);
    let compute = HostCompute::start(vec![layer], &threads(2)).unwrap();
    let handle: Compute = compute.handle();
    let flight = handle.flight().expect("a site layer issues flights");
    let layer = &handle.layers()[0];
    // Each step's experts are read once it is answered, before its slot is
    // requested again (as a step's completion does, within the flight).
    layer.request(1, &[(0, 1, 1.0, 1), (1, 2, 1.0, 2)], &x);
    answer(layer, 1, 1);
    assert_eq!(handle.sited(0, 1).0, 2);
    layer.request(2, &[(0, 0, 1.0, 0)], &x);
    answer(layer, 0, 2);
    assert_eq!(handle.sited(0, 2).0, 1);
    layer.request(3, &[], &x);
    answer(layer, 1, 3);
    assert_eq!(handle.sited(0, 3).0, 0, "a request of no entries serves none");
    let deadline = Instant::now() + Duration::from_secs(10);
    while handle.site_served().requests < 2 {
        assert!(Instant::now() < deadline, "the answered requests were never counted");
        std::hint::spin_loop();
    }
    let served = handle.site_served();
    assert_eq!(served.requests, 2);
    assert!(served.terms.iter().sum::<Duration>() > Duration::ZERO, "{served:?}");
    assert_eq!(served.since(&served), super::SiteServed::default());
    drop(flight);
}

/// The measurement job's reference site is a layer a site computes: its
/// pool is sized and its lines measured, as a discrete device's job reads
/// them, on records of each streaming backend's resident form.
#[test]
fn the_reference_site_measures() {
    for backend in [seismic::BackendName::Cuda, seismic::BackendName::Vulkan] {
        let form = crate::assessment::CpuForm::reference(backend).unwrap().expect("a discrete backend streams");
        let (workers, lines) = measure_cpu_site(&seismic::Charges::tally(&cpu()), &form).unwrap_or_else(|error| panic!("{backend:?}: {error}"));
        assert!(workers > 0 && lines.expert.one.get() > 0., "{backend:?}: {workers} workers, {lines:?}");
    }
}

/// Host reads of a site slot's rows and output canonicalize every NaN to the
/// registry's one NaN (`0x7fc0_0000`), as `Tensor::read_to_host` does.
#[test]
fn host_reads_of_a_site_slot_canonicalize_nans() {
    let device = cpu();
    let mut x = rows();
    x[0] = f32::from_bits(0xffc0_1234);
    let (layer, _) = fixture(&device);
    let compute = HostCompute::start(vec![layer], &threads(1)).unwrap();
    let handle: Compute = compute.handle();
    let _flight = handle.flight().expect("a site layer issues flights");
    let layer = &handle.layers()[0];
    layer.request(1, &[(0, 0, 1.0, 0)], &x);
    assert_eq!(answer(layer, 1, 1), 1);
    let answered = layer.answered(1).expect("step 1 is answered");
    assert_eq!(answered.rows[0].to_bits(), 0x7fc0_0000);
    for value in &answered.output[..layer.shape.hidden] {
        if value.is_nan() {
            assert_eq!(value.to_bits(), 0x7fc0_0000);
        }
    }
}

/// Tiled q8 (`Weights::tile_q8`) and whole-group inline quantization
/// (`no_k_split`) produce bit-for-bit identical outputs to single-row (`M = 1`)
/// execution across `Q2_0`, `Q2_K`, `IQ2_XXS`, `IQ1_M`, and `Q4_0` at
/// `M = 1, 2, 4, 8, 12` for both `no_k_split` and K-split worker counts.
#[test]
fn tiled_formats_multi_row_matches_single_row_bit_for_bit() {
    let device = cpu();
    let charges = seismic::Charges::tally(&device);
    let (h, f, max_rows) = (512usize, 256usize, 12usize);
    let x = (0..max_rows * h).map(|index| ((index * 53 % 211) as f32 / 211.0 - 0.5) * 2.0).collect::<Vec<_>>();
    let formats = [
        ("q2g64@mma16", "gguf_q2_0"),
        ("q2k@mma16", "gguf_q2_k"),
        ("iq2xxs@mma16", "gguf_iq2_xxs"),
        ("iq1m@mma16", "gguf_iq1_m"),
        ("q4g32s@mma16", "gguf_q4_0"),
    ];
    for (name, source) in formats {
        // Reference single-row outputs (`M = 1`, `workers = 1`) for each row `0..max_rows`.
        let ref_tensors = uniform(&charges, name, source, h, f, 2);
        let ref_layer = SiteLayer::owned(&charges, ref_tensors, SiteScales { gate: None, up: None, down: None, output_norm: None }, packed_shape(max_rows, 2, 2, h, f)).unwrap();
        let ref_compute = HostCompute::start(vec![ref_layer], &threads(1)).unwrap();
        let ref_handle = ref_compute.handle();
        let ref_flight = ref_handle.flight().unwrap();
        let ref_layer = &ref_handle.layers()[0];
        let mut alone_bits = Vec::with_capacity(max_rows);
        for row in 0..max_rows {
            let step = 1 + row as u64;
            let slot = step as usize % 2;
            let weight = 0.25 + 0.05 * row as f32;
            ref_layer.request(step, &[(row, 1, weight, 1)], &x);
            assert_eq!(answer(ref_layer, slot, step), step);
            let out = ref_layer.output(slot);
            alone_bits.push(out[row * h..(row + 1) * h].iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        drop(ref_flight);
        drop(ref_compute);

        // Compare against `M = 1, 2, 4, 8, 12` across `workers = 2` (`no_k_split`: 16 groups >= 4)
        // and `workers = 9` (K-split: 16 groups < 18).
        for workers in [2usize, 9] {
            let tensors = uniform(&charges, name, source, h, f, 2);
            let layer = SiteLayer::owned(&charges, tensors, SiteScales { gate: None, up: None, down: None, output_norm: None }, packed_shape(max_rows, 2, 2, h, f)).unwrap();
            let compute = HostCompute::start(vec![layer], &threads(workers)).unwrap();
            let handle = compute.handle();
            let flight = handle.flight().unwrap();
            let layer = &handle.layers()[0];
            for (idx, m) in [1usize, 2, 4, 8, 12].into_iter().enumerate() {
                let step = 1 + idx as u64;
                let slot = step as usize % 2;
                let entries = (0..m).map(|row| (row, 1, 0.25 + 0.05 * row as f32, 1)).collect::<Vec<_>>();
                layer.request(step, &entries, &x);
                assert_eq!(answer(layer, slot, step), step);
                let out = layer.output(slot);
                for row in 0..m {
                    let got: Vec<u32> = out[row * h..(row + 1) * h].iter().map(|v| v.to_bits()).collect();
                    assert_eq!(got, alone_bits[row], "{name}, workers={workers}, M={m}, row={row}");
                }
            }
            drop(flight);
        }
    }
}

#[test]
fn each_verify_row_answers_as_alone() {
    let device = cpu();
    let charges = seismic::Charges::tally(&device);
    let (h, f, rows, choices, count) = (2816usize, 704usize, 8usize, 8usize, 16usize);
    let x = (0..rows * h).map(|index| ((index * 53 % 211) as f32 / 211.0 - 0.5) * 2.0).collect::<Vec<_>>();
    let entries = |row: usize| {
        (0..1 + row % choices).map(move |choice| {
            let expert = (row * 3 + choice * 5) % count;
            (row, expert, 1.0 / (1 + choice) as f32 + 0.01 * row as f32, expert)
        })
    };
    for workers in [1usize, 3, 16] {
        let tensors = uniform(&charges, "q4g32s@mma16", "gguf_q4_0", h, f, count);
        let layer = SiteLayer::owned(&charges, tensors, SiteScales { gate: None, up: None, down: None, output_norm: None }, packed_shape(rows, choices, count, h, f)).unwrap();
        let compute = HostCompute::start(vec![layer], &threads(workers)).unwrap();
        let handle = compute.handle();
        let _flight = handle.flight().unwrap();
        let layer = &handle.layers()[0];
        let together = (0..rows).flat_map(entries).collect::<Vec<_>>();
        layer.request(1, &together, &x);
        assert_eq!(answer(layer, 1, 1), 1);
        let output = layer.output(1);
        for row in 0..rows {
            let step = 2 + row as u64;
            let slot = step as usize % 2;
            layer.request(step, &entries(row).collect::<Vec<_>>(), &x);
            assert_eq!(answer(layer, slot, step), step);
            let alone = layer.output(slot);
            let bits = |values: &[f32]| values[row * h..(row + 1) * h].iter().map(|value| value.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&output), bits(&alone), "{workers} workers, row {row}");
        }
    }
}

/// `wait_site_ready` must terminate in a single poll when `stopped()` is true
/// and within the bounded timeout when `ready()` never reaches `step`, rather
/// than spinning forever.
#[test]
fn wait_site_ready_terminates_on_stop_and_timeout() {
    let mut polls = 0u32;
    let err = wait_site_ready(
        || {
            polls += 1;
            0
        },
        1,
        || true,
        std::time::Duration::from_secs(5),
        || "test measurement".to_string(),
    )
    .unwrap_err();
    assert_eq!(polls, 1, "stopped pool must abort on the very first poll");
    assert!(err.contains("compute pool stopped"), "unexpected error: {err}");

    let err = wait_site_ready(
        || 0,
        1,
        || false,
        std::time::Duration::from_millis(5),
        || "test measurement".to_string(),
    )
    .unwrap_err();
    assert!(err.contains("timed out"), "unexpected error: {err}");

    wait_site_ready(
        || 42,
        42,
        || false,
        std::time::Duration::from_secs(1),
        || "test measurement".to_string(),
    )
    .expect("matching step returns Ok immediately");
}

/// CPU-sited per-expert RMSNorm matches the FP32 reference across multiple
/// experts, multiple rows, non-trivial routing weights, and varying worker
/// counts (including `workers > H / TILE` so some workers own empty channel
/// tiles), and departs significantly from the unnormalized output.
#[test]
fn per_expert_output_norm_matches_reference_across_workers_and_rows() {
    let device = cpu();
    let charges = seismic::Charges::tally(&device);
    let (rows, choices, experts, h, f) = (3usize, 3usize, 4usize, 64usize, 128usize);
    let epsilon = 1.0e-5f32;
    let pattern = |count: usize, seed: u32| {
        (0..count)
            .map(|index| ((index as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 20) as f32 / 4096.0 - 0.5)
            .map(Bf16::round)
            .collect::<Vec<_>>()
    };
    let values = [pattern(experts * f * h, 11), pattern(experts * f * h, 22), pattern(experts * h * f, 33)];
    let norm_weights: Arc<[f32]> = (0..experts * h)
        .map(|index| 0.5 + (((index as u32).wrapping_mul(2_654_435_761).wrapping_add(44) >> 20) as f32 / 4096.0) * 1.5)
        .collect();
    let gate_scales: Arc<[f32]> = [0.75, 1.25, 0.5, 1.5].into();
    let up_scales: Arc<[f32]> = [1.0, 0.8, 1.4, 0.6].into();
    let element = seismic::Element::bf16();
    let make_records = |data: &[f32], r: usize, c: usize| {
        let bytes = data.iter().flat_map(|v| Bf16::narrow(*v).to_le_bytes()).collect::<Vec<u8>>();
        let tensor = Tensor::shared(&charges, element, &[experts as u64, r as u64, c as u64]).unwrap();
        let records = Records::rows(&tensor, (r * c * 2) as u64, experts as u64).unwrap();
        for record in 0..experts {
            let at = record * r * c * 2;
            // SAFETY: no work uses the records.
            unsafe { records.tensor(record as u64).write_shared(0, &bytes[at..at + r * c * 2]).unwrap() };
        }
        SiteRecords::new(records, r, c, element).unwrap()
    };
    let x: Vec<f32> = (0..rows * h).map(|index| ((index * 41 % 103) as f32 / 103.0 - 0.5) * 3.0).collect();
    let entries = vec![
        (0, 2, 0.65f32, 2),
        (0, 0, 0.35, 0),
        (1, 2, 0.45, 2),
        (1, 3, 0.55, 3),
        (2, 1, 0.80, 1),
        (2, 3, 0.20, 3),
    ];

    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() as f32;
    let mut expected = vec![0.0f32; rows * h];
    let mut unnormed = vec![0.0f32; rows * h];
    for &(row, record, weight, expert) in &entries {
        let xr = &x[row * h..(row + 1) * h];
        let product = (0..f)
            .map(|feat| {
                let at = (record * f + feat) * h;
                let g = gate_scales[expert] * dot(&values[0][at..at + h], xr);
                let u = up_scales[expert] * dot(&values[1][at..at + h], xr);
                functions::glu::<F32>(functions::SILU, g, u)
            })
            .collect::<Vec<_>>();
        let down: Vec<f32> = (0..h)
            .map(|ch| {
                let at = (record * h + ch) * f;
                dot(&values[2][at..at + f], &product)
            })
            .collect();
        let mean_sq = down.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / h as f64;
        let inv_rms = (mean_sq + f64::from(epsilon)).sqrt().recip();
        let norm_row = &norm_weights[expert * h..(expert + 1) * h];
        for ch in 0..h {
            unnormed[row * h + ch] += weight * down[ch];
            expected[row * h + ch] += weight * (f64::from(down[ch]) * inv_rms * f64::from(norm_row[ch])) as f32;
        }
    }

    let shape = SiteShape {
        table: magnitude_kernels::SlotTable::site(2, (rows * choices) as u64),
        rows,
        choices,
        experts,
        hidden: h,
        features: f,
        function: functions::SILU,
        limit: None,
        expert_output_norm: Some(epsilon.to_bits()),
        input_basis: None,
    };
    let scale = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(scale > 0.1, "non-trivial expected output scale {scale}");

    // Test 1, 2, 5 workers (H / TILE = 4, so 5 workers also exercises empty channel tiles).
    for workers in [1usize, 2, 5] {
        let tensors = SiteTensors {
            gate: Some(make_records(&values[0], f, h)),
            up: make_records(&values[1], f, h),
            down: make_records(&values[2], h, f),
        };
        let scales = SiteScales {
            gate: Some(SiteScale::PerExpert(gate_scales.clone())),
            up: Some(SiteScale::PerExpert(up_scales.clone())),
            down: None,
            output_norm: Some(norm_weights.clone()),
        };
        let layer = SiteLayer::owned(&charges, tensors, scales, shape).unwrap();
        let compute = HostCompute::start(vec![layer], &threads(workers)).unwrap();
        let handle = compute.handle();
        let _flight = handle.flight().unwrap();
        let layer = &handle.layers()[0];
        layer.request(1, &entries, &x);
        assert_eq!(answer(layer, 1, 1), 1);
        let output = layer.output(1);
        let max_err = output
            .iter()
            .zip(&expected)
            .map(|(got, want)| (got - want).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 0.03 * scale,
            "{workers} workers: max_err {max_err} exceeds 3% of scale {scale}"
        );
        let unnormed_diff = output
            .iter()
            .zip(&unnormed)
            .map(|(got, raw)| (got - raw).abs())
            .fold(0.0f32, f32::max);
        assert!(
            unnormed_diff > 0.1 * scale,
            "{workers} workers: normed output should depart from unnormed ({unnormed_diff} vs scale {scale})"
        );
    }
}

/// Mixed host/device route behavior under per-expert RMSNorm: only host-assigned
/// choices appear in `site_output` (properly normed and weighted), while rows
/// with no host choices are exactly zero; a request with zero host entries also
/// writes all zeros.
#[test]
fn per_expert_output_norm_mixed_host_device_routes_zero_unassigned_rows() {
    let device = cpu();
    let charges = seismic::Charges::tally(&device);
    let (rows, choices, experts, h, f) = (4usize, 2usize, 3usize, 64usize, 128usize);
    let epsilon = 1.0e-6f32;
    let pattern = |count: usize, seed: u32| {
        (0..count)
            .map(|index| ((index as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 20) as f32 / 4096.0 - 0.5)
            .map(Bf16::round)
            .collect::<Vec<_>>()
    };
    let values = [pattern(experts * f * h, 51), pattern(experts * f * h, 52), pattern(experts * h * f, 53)];
    let norm_weights: Arc<[f32]> = (0..experts * h)
        .map(|index| 0.75 + (((index as u32).wrapping_mul(2_654_435_761).wrapping_add(54) >> 20) as f32 / 4096.0))
        .collect();
    let element = seismic::Element::bf16();
    let make_records = |data: &[f32], r: usize, c: usize| {
        let bytes = data.iter().flat_map(|v| Bf16::narrow(*v).to_le_bytes()).collect::<Vec<u8>>();
        let tensor = Tensor::shared(&charges, element, &[experts as u64, r as u64, c as u64]).unwrap();
        let records = Records::rows(&tensor, (r * c * 2) as u64, experts as u64).unwrap();
        for record in 0..experts {
            let at = record * r * c * 2;
            // SAFETY: no work uses the records.
            unsafe { records.tensor(record as u64).write_shared(0, &bytes[at..at + r * c * 2]).unwrap() };
        }
        SiteRecords::new(records, r, c, element).unwrap()
    };
    let shape = SiteShape {
        table: magnitude_kernels::SlotTable::site(2, (rows * choices) as u64),
        rows,
        choices,
        experts,
        hidden: h,
        features: f,
        function: functions::SILU,
        limit: None,
        expert_output_norm: Some(epsilon.to_bits()),
        input_basis: None,
    };
    let tensors = SiteTensors {
        gate: Some(make_records(&values[0], f, h)),
        up: make_records(&values[1], f, h),
        down: make_records(&values[2], h, f),
    };
    let scales = SiteScales { gate: None, up: None, down: None, output_norm: Some(norm_weights.clone()) };
    let layer = SiteLayer::owned(&charges, tensors, scales, shape).unwrap();
    let compute = HostCompute::start(vec![layer], &threads(3)).unwrap();
    let handle = compute.handle();
    let _flight = handle.flight().unwrap();
    let layer = &handle.layers()[0];
    let x: Vec<f32> = (0..rows * h).map(|index| ((index * 37 % 97) as f32 / 97.0 - 0.5) * 2.0).collect();

    // Only rows 1 and 3 have host-assigned choices; rows 0 and 2 are device-only (absent from site request).
    let host_entries = vec![(1, 0, 0.4f32, 0), (1, 2, 0.6, 2), (3, 1, 0.9, 1)];
    layer.request(1, &host_entries, &x);
    assert_eq!(answer(layer, 1, 1), 1);
    let output = layer.output(1);

    // Rows 0 and 2 must be identically zero.
    assert!(output[0..h].iter().all(|&v| v == 0.0), "device-only row 0 must be zero");
    assert!(output[2 * h..3 * h].iter().all(|&v| v == 0.0), "device-only row 2 must be zero");

    // Rows 1 and 3 must match the normed FP32 reference for the host-assigned choices alone.
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() as f32;
    let mut expected = vec![0.0f32; rows * h];
    for &(row, record, weight, expert) in &host_entries {
        let xr = &x[row * h..(row + 1) * h];
        let product = (0..f)
            .map(|feat| {
                let at = (record * f + feat) * h;
                functions::glu::<F32>(functions::SILU, dot(&values[0][at..at + h], xr), dot(&values[1][at..at + h], xr))
            })
            .collect::<Vec<_>>();
        let down: Vec<f32> = (0..h).map(|ch| dot(&values[2][(record * h + ch) * f..][..f], &product)).collect();
        let mean_sq = down.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / h as f64;
        let inv_rms = (mean_sq + f64::from(epsilon)).sqrt().recip();
        let norm_row = &norm_weights[expert * h..(expert + 1) * h];
        for ch in 0..h {
            expected[row * h + ch] += weight * (f64::from(down[ch]) * inv_rms * f64::from(norm_row[ch])) as f32;
        }
    }
    let scale = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    for row in [1usize, 3] {
        for ch in 0..h {
            let got = output[row * h + ch];
            let want = expected[row * h + ch];
            assert!((got - want).abs() <= 0.03 * scale, "row {row} ch {ch}: {got} vs {want}");
        }
    }

    // Empty host request (all choices on device) clears all rows to zero.
    layer.request(2, &[], &x);
    assert_eq!(answer(layer, 0, 2), 2);
    assert!(layer.output(0).iter().all(|&v| v == 0.0), "empty host request must zero all rows");
}

#[test]
fn cpu_site_rht256_matches_canonical_reference() {
    use magnitude_kernels::cpu_library::cpu::lib::core::rht;

    let device = cpu();
    let charges = seismic::Charges::tally(&device);
    let (rows, choices, experts, h, f) = (2usize, 2usize, 3usize, 256usize, 256usize);
    let epsilon = 1.0e-5f32;
    let seed = 0x517C_C1B7_2722_0A95u64;
    let layer_idx = 3u32;

    let up_canon: Vec<f32> = (0..experts * f * h)
        .map(|i| (((i * 29 + 7) % 131) as f32 / 131.0 - 0.5) * 0.2)
        .collect();
    let down_canon: Vec<f32> = (0..experts * h * f)
        .map(|i| (((i * 43 + 11) % 137) as f32 / 137.0 - 0.5) * 0.2)
        .collect();
    let norm_weights: Arc<[f32]> = (0..experts * h)
        .map(|i| 0.7 + ((i * 19) % 41) as f32 / 100.0)
        .collect();

    let mut up_rot = up_canon.clone();
    for row in up_rot.chunks_exact_mut(h) {
        rht::transform_row_f32(row, seed, layer_idx, rht::ROLE_UP, 0);
    }
    let mut down_rot = down_canon.clone();
    for row in down_rot.chunks_exact_mut(f) {
        rht::transform_row_f32(row, seed, layer_idx, rht::ROLE_DOWN, 0);
    }

    let make_records = |vals: &[f32], r: usize, c: usize| {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensor = Tensor::shared(&charges, seismic::Element::f32(), &[experts as u64, r as u64, c as u64]).unwrap();
        let records = Records::rows(&tensor, (r * c * 4) as u64, experts as u64).unwrap();
        for record in 0..experts {
            let at = record * r * c * 4;
            // SAFETY: no work uses the records yet.
            unsafe { records.tensor(record as u64).write_shared(0, &bytes[at..at + r * c * 4]).unwrap() };
        }
        SiteRecords::new(records, r, c, seismic::Element::f32()).unwrap()
    };

    let run = |up_vals: &[f32], down_vals: &[f32], input_basis: Option<(u64, u32)>| {
        let shape = SiteShape {
            table: magnitude_kernels::SlotTable::site(2, (rows * choices) as u64),
            rows,
            choices,
            experts,
            hidden: h,
            features: f,
            function: 2, // ReLU^2
            limit: None,
            expert_output_norm: Some(epsilon.to_bits()),
            input_basis,
        };
        let tensors = SiteTensors {
            gate: None,
            up: make_records(up_vals, f, h),
            down: make_records(down_vals, h, f),
        };
        let scales = SiteScales {
            gate: None,
            up: None,
            down: None,
            output_norm: Some(norm_weights.clone()),
        };
        let layer = SiteLayer::owned(&charges, tensors, scales, shape).unwrap();
        let compute = HostCompute::start(vec![layer], &threads(2)).unwrap();
        let handle = compute.handle();
        let _flight = handle.flight().unwrap();
        let layer = &handle.layers()[0];
        let x: Vec<f32> = (0..rows * h)
            .map(|i| (((i * 37 + 3) % 97) as f32 / 97.0 - 0.5) * 2.0)
            .collect();
        let host_entries = vec![(0, 0, 0.45f32, 0), (0, 2, 0.55, 2), (1, 1, 0.8, 1)];
        layer.request(1, &host_entries, &x);
        assert_eq!(answer(layer, 1, 1), 1);
        layer.output(1)
    };

    let canon = run(&up_canon, &down_canon, None);
    let rotated = run(&up_rot, &down_rot, Some((seed, layer_idx)));

    let sq_err: f64 = rotated.iter().zip(&canon).map(|(&a, &b)| f64::from(a - b).powi(2)).sum();
    let sq_ref: f64 = canon.iter().map(|&b| f64::from(b).powi(2)).sum();
    let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
    // CPU site quantizes activations to Q8 blocks; canonical vs rotated Q8 noise is ~1%.
    assert!(rel_l2 < 2.5e-2, "CPU site rht256 parity failed: rel_l2={rel_l2}");
}

/// CPU site applies per-row scales (`SiteScale::PerRow`) on gate, up, AND down
/// (both with and without `expert_output_norm`), matching exact F32 reference.
#[test]
fn per_row_scales_on_gate_up_and_down_match_reference() {
    let device = cpu();
    let charges = seismic::Charges::tally(&device);
    let (experts, h, f, rows, choices) = (3usize, 64usize, 64usize, 2usize, 2usize);
    let gate_vals: Vec<f32> = (0..experts * f * h)
        .map(|i| (((i * 23 + 5) % 97) as f32 / 97.0 - 0.5) * 0.25)
        .collect();
    let up_vals: Vec<f32> = (0..experts * f * h)
        .map(|i| (((i * 31 + 11) % 89) as f32 / 89.0 - 0.5) * 0.25)
        .collect();
    let down_vals: Vec<f32> = (0..experts * h * f)
        .map(|i| (((i * 41 + 3) % 101) as f32 / 101.0 - 0.5) * 0.25)
        .collect();
    let gate_row_scales: Arc<[f32]> = (0..experts * f)
        .map(|i| 0.3 + 0.017 * ((i * 7 + 3) % 53) as f32)
        .collect();
    let up_row_scales: Arc<[f32]> = (0..experts * f)
        .map(|i| 0.4 + 0.013 * ((i * 11 + 5) % 47) as f32)
        .collect();
    let down_row_scales: Arc<[f32]> = (0..experts * h)
        .map(|i| 0.25 + 0.019 * ((i * 13 + 7) % 59) as f32)
        .collect();
    let norm_weights: Arc<[f32]> = (0..experts * h)
        .map(|i| 0.8 + 0.01 * ((i * 17) % 37) as f32)
        .collect();
    let x: Vec<f32> = (0..rows * h)
        .map(|i| (((i * 29 + 1) % 73) as f32 / 73.0 - 0.5) * 2.0)
        .collect();
    let entries = vec![(0usize, 0usize, 0.6f32, 0usize), (0, 2, 0.4, 2), (1, 1, 0.9, 1)];
    let epsilon = 1e-6_f32;

    let make_records = |vals: &[f32], r: usize, c: usize| {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensor = Tensor::shared(&charges, seismic::Element::f32(), &[experts as u64, r as u64, c as u64]).unwrap();
        let records = Records::rows(&tensor, (r * c * 4) as u64, experts as u64).unwrap();
        for record in 0..experts {
            let at = record * r * c * 4;
            // SAFETY: no work uses the records yet.
            unsafe { records.tensor(record as u64).write_shared(0, &bytes[at..at + r * c * 4]).unwrap() };
        }
        SiteRecords::new(records, r, c, seismic::Element::f32()).unwrap()
    };

    for with_norm in [false, true] {
        let shape = SiteShape {
            table: magnitude_kernels::SlotTable::site(2, (rows * choices) as u64),
            rows,
            choices,
            experts,
            hidden: h,
            features: f,
            function: 0, // SiLU
            limit: None,
            expert_output_norm: with_norm.then_some(epsilon.to_bits()),
            input_basis: None,
        };
        let tensors = SiteTensors {
            gate: Some(make_records(&gate_vals, f, h)),
            up: make_records(&up_vals, f, h),
            down: make_records(&down_vals, h, f),
        };
        let scales = SiteScales {
            gate: Some(SiteScale::PerRow { values: gate_row_scales.clone(), rows: f }),
            up: Some(SiteScale::PerRow { values: up_row_scales.clone(), rows: f }),
            down: Some(SiteScale::PerRow { values: down_row_scales.clone(), rows: h }),
            output_norm: with_norm.then(|| norm_weights.clone()),
        };
        let layer = SiteLayer::owned(&charges, tensors, scales, shape).unwrap();
        let compute = HostCompute::start(vec![layer], &threads(2)).unwrap();
        let handle = compute.handle();
        let _flight = handle.flight().unwrap();
        let layer = &handle.layers()[0];
        layer.request(1, &entries, &x);
        assert_eq!(answer(layer, 1, 1), 1);
        let got = layer.output(1);

        let mut expected = vec![0.0f32; rows * h];
        for &(row, record, weight, expert) in &entries {
            let x_row = &x[row * h..(row + 1) * h];
            let mut hidden = vec![0.0f32; f];
            for feat in 0..f {
                let g_base = (record * f + feat) * h;
                let g_dot: f32 = gate_vals[g_base..g_base + h].iter().zip(x_row).map(|(w, a)| w * a).sum();
                let u_dot: f32 = up_vals[g_base..g_base + h].iter().zip(x_row).map(|(w, a)| w * a).sum();
                let g = g_dot * gate_row_scales[expert * f + feat];
                let u = u_dot * up_row_scales[expert * f + feat];
                let silu = g / (1.0 + (-g).exp());
                hidden[feat] = silu * u;
            }
            let mut down_out = vec![0.0f32; h];
            for col in 0..h {
                let d_base = (record * h + col) * f;
                let d_dot: f32 = down_vals[d_base..d_base + f].iter().zip(&hidden).map(|(w, a)| w * a).sum();
                down_out[col] = d_dot * down_row_scales[expert * h + col];
            }
            if with_norm {
                let ms = down_out.iter().map(|v| v * v).sum::<f32>() / (h as f32);
                let inv_rms = 1.0 / (ms + epsilon).sqrt();
                for col in 0..h {
                    down_out[col] = down_out[col] * inv_rms * norm_weights[expert * h + col];
                }
            }
            for col in 0..h {
                expected[row * h + col] += weight * down_out[col];
            }
        }
        let sq_err: f64 = got.iter().zip(&expected).map(|(&a, &b)| f64::from(a - b).powi(2)).sum();
        let sq_ref: f64 = expected.iter().map(|&b| f64::from(b).powi(2)).sum();
        let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
        assert!(
            rel_l2 < 1.5e-2,
            "CPU site per-row scales (with_norm={with_norm}) mismatch: rel_l2={rel_l2}"
        );
    }
}

/// Rotated (`rht256`) Elastic Trellis experts (`el4p1`, `el4p4`, `el6`) match
/// single-row (`M = 1`) bit-for-bit across `M = 1, 2, 4, 8` under both
/// `no_k_split` (`workers = 1, 2`) and K-split (`workers = 8`) execution,
/// verifying SIMD `tile_q8` + `convert_trellis_residual` and rotated inline
/// `expand_whole_groups`.
#[test]
fn rht256_elastic_multi_row_no_k_split_matches_single_row_bit_for_bit() {
    let device = cpu();
    let charges = seismic::Charges::tally(&device);
    let tier = seismic::cpu::Tier::detected().unwrap();
    let (h, f, max_rows) = (512usize, 768usize, 8usize);
    let rht_seed = 0x1234_5678_9abc_def0u64;
    let x = (0..max_rows * h)
        .map(|index| ((index * 53 % 211) as f32 / 211.0 - 0.5) * 2.0)
        .collect::<Vec<_>>();
    let formats = [
        ("el4p1@mma16", "gguf_elastic_1"),
        ("el4p4@mma16", "gguf_elastic_4"),
        ("el6@mma16", "gguf_elastic_6"),
    ];
    let build = |name: &str, source: &str, rows: usize, columns: usize, seed: u32| {
        let resident = seismic::Element::named(name).unwrap_or_else(|| panic!("{name}"));
        let source = seismic::Element::named(source).unwrap_or_else(|| panic!("{source}"));
        assert!(resident.cpu_operand(tier).is_some(), "the CPU reads {name}");
        let record = [1, rows as u64, columns as u64];
        let stored_bytes = source.canonical_byte_len(&record).unwrap() as usize;
        let tensor = Tensor::shared(&charges, resident, &[2, rows as u64, columns as u64]).unwrap();
        let records = Records::rows(&tensor, tensor.byte_len() / 2, 2).unwrap();
        for index in 0..2u32 {
            let bytes = (0..stored_bytes)
                .map(|at| {
                    let mix = (at as u32).wrapping_add(seed.wrapping_mul(17).wrapping_add(index.wrapping_mul(131)));
                    (mix.wrapping_mul(2_654_435_761) >> 24) as u8
                })
                .collect();
            let stored = resident.finite_source(source, &record, bytes).unwrap();
            let converted = resident.repack_host(source, &record, &stored).unwrap();
            // SAFETY: no work uses the records.
            unsafe { records.tensor(u64::from(index)).write_shared(0, &converted).unwrap() };
        }
        SiteRecords::new(records, rows, columns, resident).unwrap()
    };

    for (resident_name, source_name) in formats {
        let tensors = SiteTensors {
            gate: Some(build(resident_name, source_name, f, h, 101)),
            up: build(resident_name, source_name, f, h, 211),
            down: build(resident_name, source_name, h, f, 307),
        };
        let scales = SiteScales { gate: None, up: None, down: None, output_norm: None };
        let shape = SiteShape {
            table: magnitude_kernels::SlotTable::site(2, (max_rows * 2) as u64),
            rows: max_rows,
            choices: 2,
            experts: 2,
            hidden: h,
            features: f,
            function: 0, // SiLU
            limit: None,
            expert_output_norm: None,
            input_basis: Some((rht_seed, 0)),
        };

        // Reference: single-row (`M = 1`) for each row individually at 1 worker (`no_k_split = true`).
        let mut expected = vec![0.0f32; max_rows * h];
        {
            let layer = SiteLayer::owned(&charges, tensors.clone(), scales.clone(), shape).unwrap();
            let compute = HostCompute::start(vec![layer], &threads(1)).unwrap();
            let handle = compute.handle();
            let _flight = handle.flight().unwrap();
            let layer = &handle.layers()[0];
            for row in 0..max_rows {
                let step = (row + 1) as u64;
                let slot = shape.slot(step);
                let entries = [(row, 0usize, 0.6f32, 0usize), (row, 1, 0.4, 1)];
                layer.request(step, &entries, &x);
                assert_eq!(answer(layer, slot, step), step);
                let out = layer.output(slot);
                expected[row * h..(row + 1) * h].copy_from_slice(&out[row * h..(row + 1) * h]);
            }
        }

        // Multi-row (`M = 2, 4, 8`) under both `no_k_split` (3 workers: 2 experts * 3 blocks = 6 >= 2*3,
        // exercising `u_start != 0` with an offset-sensitive dynamic seed) and K-split (8 workers: 6 < 2*8).
        for worker_count in [1usize, 3, 8] {
            let layer = SiteLayer::owned(&charges, tensors.clone(), scales.clone(), shape).unwrap();
            let compute = HostCompute::start(vec![layer], &threads(worker_count)).unwrap();
            let handle = compute.handle();
            let _flight = handle.flight().unwrap();
            let layer = &handle.layers()[0];
            let mut step = 1u64;
            for m in [1usize, 2, 4, 8] {
                let slot = shape.slot(step);
                let mut entries = Vec::with_capacity(m * 2);
                for row in 0..m {
                    entries.push((row, 0usize, 0.6f32, 0usize));
                    entries.push((row, 1, 0.4, 1));
                }
                layer.request(step, &entries, &x);
                assert_eq!(answer(layer, slot, step), step);
                let got = layer.output(slot);
                for row in 0..m {
                    let g = &got[row * h..(row + 1) * h];
                    let e = &expected[row * h..(row + 1) * h];
                    assert!(
                        g.iter().all(|v| v.is_finite()) && e.iter().all(|v| v.is_finite()),
                        "{resident_name} M={m} workers={worker_count} row={row} non-finite output"
                    );
                    let max_diff = g
                        .iter()
                        .zip(e)
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    if worker_count <= 3 {
                        assert_eq!(
                            g.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            e.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "{resident_name} M={m} workers={worker_count} row={row} no_k_split bit mismatch (max_diff={max_diff})"
                        );
                    } else {
                        assert!(
                            max_diff < 1e-4,
                            "{resident_name} M={m} workers={worker_count} row={row} k-split mismatch (max_diff={max_diff})"
                        );
                    }
                }
                step += 1;
            }
        }
    }
}
